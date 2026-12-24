use anyhow::{Result, bail};
use ort::{session::Session, value::Tensor};
use std::sync::{Arc, LazyLock, Mutex};

use super::core::FrameProcessor;
use crate::core::update_status;
use crate::cv::{blend, gaussian_blur, get_region, invert_affine_transform, warp_affine, warp_frame};
use crate::face_analyser::get_many_faces;
use crate::face_masker::{self, mask_occlusions};
use crate::globals;
use crate::insightface::{GPU_LOCK, blob_from_image, create_session, face_align::estimate_transform};
use crate::typing::{Face, Frame};
use crate::utilities::{conditional_download, is_image, is_video, resolve_relative_path};

static FACE_ENHANCER: Mutex<Option<(String, Arc<Mutex<Session>>)>> = Mutex::new(None);
static FACE_MASK: LazyLock<Vec<f32>> = LazyLock::new(create_face_mask);
pub const FACE_ENHANCER_MODELS: [&str; 2] = ["gfpgan_1.4", "codeformer"];
const NAME: &str = "ROOP.FACE-ENHANCER";
const FACE_SIZE: usize = 512;
pub const FACE_TEMPLATE: [[f64; 2]; 5] = [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]];
const FACE_EDGE: usize = 25;
const BORDER_COLOR: [u8; 3] = [132, 133, 135];
const MIN_EYE_DISTANCE: f32 = 5.0;

pub struct FaceEnhancer;

fn get_face_enhancer() -> Result<(String, Arc<Mutex<Session>>)> {
    let (model, execution_providers) = {
        let globals = globals::get();
        (globals.face_enhancer_model.clone(), globals.execution_providers.clone())
    };
    let mut face_enhancer = FACE_ENHANCER.lock().unwrap();
    if face_enhancer.as_ref().is_none_or(|(name, _)| *name != model) {
        let model_path = resolve_relative_path(&format!("models/{model}.onnx"));
        *face_enhancer = Some((model, Arc::new(Mutex::new(create_session(&model_path, &execution_providers)?))));
    }
    Ok(face_enhancer.clone().unwrap())
}

fn create_face_mask() -> Vec<f32> {
    let inside = FACE_EDGE..FACE_SIZE - FACE_EDGE;
    let mask: Vec<f32> = (0..FACE_SIZE * FACE_SIZE).map(|i| if inside.contains(&(i % FACE_SIZE)) && inside.contains(&(i / FACE_SIZE)) { 1.0 } else { 0.0 }).collect();
    gaussian_blur(&mask, FACE_SIZE, FACE_SIZE, FACE_EDGE * 2 + 1)
}

fn enhance_face(target_face: &Face, temp_frame: &mut Frame) -> Result<()> {
    let [left_eye, right_eye, ..] = target_face.kps;
    if (left_eye[0] - right_eye[0]).hypot(left_eye[1] - right_eye[1]) < MIN_EYE_DISTANCE {
        return Ok(());
    }
    let matrix = estimate_transform(&target_face.kps, &FACE_TEMPLATE);
    let temp_face = warp_frame(temp_frame, &matrix, FACE_SIZE, BORDER_COLOR);
    let input = Tensor::from_array(([1, 3, FACE_SIZE, FACE_SIZE], blob_from_image(&temp_face, 127.5, 127.5)))?;
    let (model, face_enhancer) = get_face_enhancer()?;
    let mut enhanced_face = vec![0f32; FACE_SIZE * FACE_SIZE * 3];
    {
        let mut face_enhancer = face_enhancer.lock().unwrap();
        let _gpu = GPU_LOCK.read().unwrap();
        let outputs = if model == "codeformer" {
            let weight = Tensor::from_array(([1usize], vec![globals::get().face_enhancer_weight]))?;
            face_enhancer.run(ort::inputs!["input" => input, "weight" => weight])?
        } else {
            face_enhancer.run(ort::inputs![input])?
        };
        let (_, output) = outputs[0].try_extract_tensor::<f32>()?;
        for (c, plane) in output.chunks_exact(FACE_SIZE * FACE_SIZE).enumerate() {
            for (pixel, value) in enhanced_face.chunks_exact_mut(3).zip(plane) {
                pixel[c] = ((value.clamp(-1.0, 1.0) + 1.0) * 127.5).round();
            }
        }
    }
    let inverse_matrix = invert_affine_transform(&matrix);
    let Some(region) = get_region(&inverse_matrix, FACE_SIZE, temp_frame) else { return Ok(()) };
    let mut mask = warp_affine::<1>(&FACE_MASK, FACE_SIZE, FACE_SIZE, &inverse_matrix, region);
    mask_occlusions(temp_frame, target_face, &mut mask, region)?;
    let enhanced_face = warp_affine::<3>(&enhanced_face, FACE_SIZE, FACE_SIZE, &inverse_matrix, region);
    blend(temp_frame, &enhanced_face, &mask, region);
    Ok(())
}

impl FrameProcessor for FaceEnhancer {
    fn name(&self) -> &'static str {
        NAME
    }

    fn pre_check(&self) -> Result<()> {
        let model = globals::get().face_enhancer_model.clone();
        if !FACE_ENHANCER_MODELS.contains(&model.as_str()) {
            bail!("Face enhancer model {model} not found.");
        }
        face_masker::pre_check()?;
        let download_directory_path = resolve_relative_path("models");
        conditional_download(&download_directory_path, &[&format!("https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/{model}.onnx")])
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
        let mut many_faces = get_many_faces(temp_frame)?;
        if let Some(Some(target_face)) = temp_frame.target_face.get() {
            many_faces.retain(|face| face.bbox != target_face.bbox);
            many_faces.push(target_face.clone());
        }
        for target_face in many_faces {
            enhance_face(&target_face, temp_frame)?;
        }
        Ok(())
    }

    fn post_process(&self) {}
}
