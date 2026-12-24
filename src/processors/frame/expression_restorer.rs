use anyhow::Result;
use ort::{session::Session, value::Tensor};
use std::sync::{Arc, LazyLock, Mutex};

use super::core::FrameProcessor;
use crate::core::update_status;
use crate::cv::{blend, gaussian_blur, get_region, invert_affine_transform, warp_affine, warp_frame};
use crate::face_analyser::get_many_faces;
use crate::face_masker::{self, mask_occlusions};
use crate::globals;
use crate::insightface::{GPU_LOCK, create_session, face_align::estimate_norm};
use crate::typing::{Face, Frame};
use crate::utilities::{conditional_download, is_image, is_video, resolve_relative_path};

static EXPRESSION_RESTORER: Mutex<Option<Arc<LivePortrait>>> = Mutex::new(None);
static FACE_MASK: LazyLock<Vec<f32>> = LazyLock::new(create_face_mask);
const NAME: &str = "ROOP.EXPRESSION-RESTORER";
const FACE_SIZE: usize = 512;
const INPUT_SIZE: usize = 256;
const FACE_EDGE: usize = 38;
const FACE_BLUR: usize = 125;
const EXPRESSION_FACTOR: f32 = 0.8;
const POINTS: usize = 21;
// these points move the head instead of the expression
const HEAD_POINTS: [usize; 5] = [0, 4, 5, 8, 9];
#[rustfmt::skip]
const EXPRESSION_MIN: [[f32; 3]; 21] = [
    [-0.0288067, -0.0812731, -0.00170541],
    [-0.0488599, -0.0332197, -0.000167431],
    [-0.0675425, -0.0428682, -0.000198951],
    [-0.0723104, -0.0328503, -0.000731325],
    [-0.0387074, -0.0601546, -0.00055027],
    [-0.0638049, -0.223841, -0.000713262],
    [-0.0302711, -0.0393195, -0.00000824],
    [-0.02958, -0.0539319, -0.00017422],
    [-0.029236, -0.0153051, -0.00006305],
    [-0.00556494, -0.0234345, -0.000126858],
    [-0.0437593, -0.0277768, -0.0270504],
    [-0.0176927, -0.0191677, -0.000115091],
    [-0.00834268, -0.00399776, -0.00003275],
    [-0.0340163, -0.0281869, -0.00019668],
    [-0.0291855, -0.0397511, -0.00002812],
    [-0.0150396, -0.0249495, -0.00009426],
    [-0.0167939, -0.0200954, -0.000400751],
    [-0.0186436, -0.0248535, -0.0274416],
    [-0.00461211, -0.0121661, -0.000293173],
    [-0.0410017, -0.0743824, -0.0442763],
    [-0.0190371, -0.0374363, -0.013474],
];
#[rustfmt::skip]
const EXPRESSION_MAX: [[f32; 3]; 21] = [
    [0.0446683, 0.0708773, 0.000408344],
    [0.0214308, 0.0615895, 0.00004853],
    [0.0302364, 0.0445043, 0.00001283],
    [0.030587, 0.0379812, 0.00065704],
    [0.0445671, 0.0397259, 0.000710967],
    [0.0943699, 0.0985926, 0.000202552],
    [0.0161131, 0.0292906, 0.00000345],
    [0.0523826, 0.107065, 0.000661511],
    [0.00285719, 0.0083232, 0.000239315],
    [0.0257947, 0.0160936, 0.00002419],
    [0.0490833, 0.0343903, 0.0322353],
    [0.0144766, 0.0339249, 0.000142291],
    [0.000875749, 0.00682213, 0.00002761],
    [0.0186958, 0.0384016, 0.00007331],
    [0.0201714, 0.0490544, 0.00002340],
    [0.0246518, 0.0329151, 0.00003486],
    [0.0222458, 0.0121797, 0.000156397],
    [0.017211, 0.0301627, 0.0136557],
    [0.018346, 0.0161142, 0.00028744],
    [0.0357594, 0.180555, 0.0275554],
    [0.0217451, 0.0866811, 0.0334242],
];

type Points = [[f32; 3]; POINTS];

pub struct ExpressionRestorer;

struct LivePortrait {
    feature_extractor: Mutex<Session>,
    motion_extractor: Mutex<Session>,
    generator: Mutex<Session>,
}

struct Motion {
    rotation: [[f32; 3]; 3],
    scale: f32,
    translation: [f32; 3],
    expression: Points,
    points: Points,
}

fn get_expression_restorer() -> Result<Arc<LivePortrait>> {
    let mut expression_restorer = EXPRESSION_RESTORER.lock().unwrap();
    if expression_restorer.is_none() {
        let execution_providers = globals::get().execution_providers.clone();
        let load = |name: &str| Ok::<_, anyhow::Error>(Mutex::new(create_session(&resolve_relative_path(&format!("models/live_portrait_{name}.onnx")), &execution_providers)?));
        *expression_restorer = Some(Arc::new(LivePortrait {
            feature_extractor: load("feature_extractor")?,
            motion_extractor: load("motion_extractor")?,
            generator: load("generator")?,
        }));
    }
    Ok(expression_restorer.clone().unwrap())
}

fn create_face_mask() -> Vec<f32> {
    let inside = FACE_EDGE..FACE_SIZE - FACE_EDGE;
    let mask: Vec<f32> = (0..FACE_SIZE * FACE_SIZE).map(|i| if inside.contains(&(i % FACE_SIZE)) && inside.contains(&(i / FACE_SIZE)) { 1.0 } else { 0.0 }).collect();
    gaussian_blur(&mask, FACE_SIZE, FACE_SIZE, FACE_BLUR)
}

fn create_rotation(pitch: f32, yaw: f32, roll: f32) -> [[f32; 3]; 3] {
    let [(sx, cx), (sy, cy), (sz, cz)] = [pitch, yaw, roll].map(|angle| angle.to_radians().sin_cos());
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

fn to_points(values: &[f32]) -> Points {
    std::array::from_fn(|i| std::array::from_fn(|axis| values[i * 3 + axis]))
}

// the models read half of the face size
fn prepare_face(face: &[u8]) -> Vec<f32> {
    let mut input = vec![0f32; INPUT_SIZE * INPUT_SIZE * 3];
    for (c, plane) in input.chunks_exact_mut(INPUT_SIZE * INPUT_SIZE).enumerate() {
        for (i, value) in plane.iter_mut().enumerate() {
            let start = (i / INPUT_SIZE * 2 * FACE_SIZE + i % INPUT_SIZE * 2) * 3 + c;
            let total: f32 = [start, start + 3, start + FACE_SIZE * 3, start + FACE_SIZE * 3 + 3].iter().map(|index| face[*index] as f32).sum();
            *value = total / 4.0 / 255.0;
        }
    }
    input
}

impl LivePortrait {
    fn extract_motion(&self, input: &[f32]) -> Result<Motion> {
        let input = Tensor::from_array(([1, 3, INPUT_SIZE, INPUT_SIZE], input.to_vec()))?;
        let mut motion_extractor = self.motion_extractor.lock().unwrap();
        let _gpu = GPU_LOCK.read().unwrap();
        let outputs = motion_extractor.run(ort::inputs![input])?;
        let mut values = Vec::new();
        for index in 0..7 {
            values.push(outputs[index].try_extract_tensor::<f32>()?.1);
        }
        Ok(Motion {
            rotation: create_rotation(values[0][0], values[1][0], values[2][0]),
            scale: values[3][0],
            translation: std::array::from_fn(|axis| values[4][axis]),
            expression: to_points(values[5]),
            points: to_points(values[6]),
        })
    }

    fn generate(&self, input: Vec<f32>, target_points: &Points, temp_points: &Points) -> Result<Vec<f32>> {
        let input = Tensor::from_array(([1, 3, INPUT_SIZE, INPUT_SIZE], input))?;
        let (shape, feature_volume) = {
            let mut feature_extractor = self.feature_extractor.lock().unwrap();
            let _gpu = GPU_LOCK.read().unwrap();
            let outputs = feature_extractor.run(ort::inputs![input])?;
            let (shape, feature_volume) = outputs[0].try_extract_tensor::<f32>()?;
            (shape.to_vec(), feature_volume.to_vec())
        };
        let feature_volume = Tensor::from_array((shape, feature_volume))?;
        let source = Tensor::from_array(([1, POINTS, 3], target_points.concat()))?;
        let target = Tensor::from_array(([1, POINTS, 3], temp_points.concat()))?;
        let mut face = vec![0f32; FACE_SIZE * FACE_SIZE * 3];
        let mut generator = self.generator.lock().unwrap();
        let _gpu = GPU_LOCK.write().unwrap();
        let outputs = generator.run(ort::inputs!["feature_volume" => feature_volume, "source" => source, "target" => target])?;
        let (_, output) = outputs[0].try_extract_tensor::<f32>()?;
        for (c, plane) in output.chunks_exact(FACE_SIZE * FACE_SIZE).enumerate() {
            for (pixel, value) in face.chunks_exact_mut(3).zip(plane) {
                pixel[c] = value.clamp(0.0, 1.0) * 255.0;
            }
        }
        Ok(face)
    }
}

impl Motion {
    fn get_points(&self, expression: &Points) -> Points {
        std::array::from_fn(|i| {
            std::array::from_fn(|axis| {
                let point: f32 = (0..3).map(|k| self.points[i][k] * self.rotation[axis][k]).sum();
                self.scale * (point + expression[i][axis]) + self.translation[axis]
            })
        })
    }
}

fn restore_expression(target_face: &Face, original: &Frame, temp_frame: &mut Frame) -> Result<()> {
    let expression_restorer = get_expression_restorer()?;
    let matrix = estimate_norm(&target_face.kps, FACE_SIZE);
    let target_input = prepare_face(&warp_frame(original, &matrix, FACE_SIZE, [0; 3]));
    let temp_input = prepare_face(&warp_frame(temp_frame, &matrix, FACE_SIZE, [0; 3]));
    let target_expression = expression_restorer.extract_motion(&target_input)?.expression;
    let motion = expression_restorer.extract_motion(&temp_input)?;
    let mut expression = motion.expression;
    for i in (0..POINTS).filter(|i| !HEAD_POINTS.contains(i)) {
        for axis in 0..3 {
            let value = target_expression[i][axis] * EXPRESSION_FACTOR + expression[i][axis] * (1.0 - EXPRESSION_FACTOR);
            expression[i][axis] = value.clamp(EXPRESSION_MIN[i][axis], EXPRESSION_MAX[i][axis]);
        }
    }
    let restored_face = expression_restorer.generate(temp_input, &motion.get_points(&expression), &motion.get_points(&motion.expression))?;
    let inverse_matrix = invert_affine_transform(&matrix);
    let Some(region) = get_region(&inverse_matrix, FACE_SIZE, temp_frame) else { return Ok(()) };
    let mut mask = warp_affine::<1>(&FACE_MASK, FACE_SIZE, FACE_SIZE, &inverse_matrix, region);
    mask_occlusions(original, target_face, &mut mask, region)?;
    let restored_face = warp_affine::<3>(&restored_face, FACE_SIZE, FACE_SIZE, &inverse_matrix, region);
    blend(temp_frame, &restored_face, &mask, region);
    Ok(())
}

impl FrameProcessor for ExpressionRestorer {
    fn name(&self) -> &'static str {
        NAME
    }

    fn pre_check(&self) -> Result<()> {
        face_masker::pre_check()?;
        let download_directory_path = resolve_relative_path("models");
        let urls = ["feature_extractor", "motion_extractor", "generator"].map(|name| format!("https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/live_portrait_{name}.onnx"));
        conditional_download(&download_directory_path, &urls.each_ref().map(String::as_str))
    }

    fn pre_start(&self) -> Result<bool> {
        let target_path = globals::get().target_path.clone().unwrap_or_default();
        if !is_image(&target_path) && !is_video(&target_path) {
            update_status("Select an image or video for target path.", NAME);
            return Ok(false);
        }
        Ok(true)
    }

    fn process_frame(&self, _source_face: &Face, _reference_face: Option<&Face>, temp_frame: &mut Frame) -> Result<()> {
        let Some(original) = temp_frame.original.clone() else { return Ok(()) };
        let target_faces = if globals::get().many_faces { get_many_faces(temp_frame)? } else { temp_frame.target_face.get().cloned().flatten().into_iter().collect() };
        for target_face in target_faces {
            restore_expression(&target_face, &original, temp_frame)?;
        }
        Ok(())
    }

    fn post_process(&self) {}
}
