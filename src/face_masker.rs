use anyhow::Result;
use ort::{session::Session, value::Tensor};
use std::sync::{Arc, Mutex};

use crate::cv::{Region, gaussian_blur, invert_affine_transform, warp_affine, warp_frame};
use crate::globals;
use crate::insightface::{GPU_LOCK, create_session, face_align::estimate_transform};
use crate::processors::frame::face_enhancer::FACE_TEMPLATE;
use crate::typing::{Face, Frame};
use crate::utilities::{conditional_download, resolve_relative_path};

static FACE_OCCLUDER: Mutex<Option<Arc<Mutex<Session>>>> = Mutex::new(None);
const MASK_SIZE: usize = 256;
const MASK_BLUR: usize = 13;
const TURN_START: f32 = 35.0;
const TURN_END: f32 = 55.0;
const NOSE_RATIO: f32 = 0.45;
const EYES_RATIO: f32 = 0.96;

pub fn pre_check() -> Result<()> {
    let download_directory_path = resolve_relative_path("models");
    conditional_download(&download_directory_path, &["https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/xseg_1.onnx"])
}

fn get_face_occluder() -> Result<Arc<Mutex<Session>>> {
    let mut face_occluder = FACE_OCCLUDER.lock().unwrap();
    if face_occluder.is_none() {
        let execution_providers = globals::get().execution_providers.clone();
        *face_occluder = Some(Arc::new(Mutex::new(create_session(&resolve_relative_path("models/xseg_1.onnx"), &execution_providers)?)));
    }
    Ok(face_occluder.clone().unwrap())
}

fn create_occlusion_mask(frame: &Frame, face: &Face) -> Result<Vec<f32>> {
    let image = warp_frame(frame, &estimate_transform(&face.kps, &get_mask_template()), MASK_SIZE, [0; 3]);
    // the model expects bgr
    let input: Vec<f32> = image.chunks_exact(3).flat_map(|pixel| [pixel[2], pixel[1], pixel[0]]).map(|value| value as f32 / 255.0).collect();
    let input = Tensor::from_array(([1, MASK_SIZE, MASK_SIZE, 3], input))?;
    let face_occluder = get_face_occluder()?;
    let mask: Vec<f32> = {
        let mut face_occluder = face_occluder.lock().unwrap();
        let _gpu = GPU_LOCK.read().unwrap();
        let outputs = face_occluder.run(ort::inputs![input])?;
        outputs[0].try_extract_tensor::<f32>()?.1.iter().map(|value| value.clamp(0.0, 1.0)).collect()
    };
    let mask = gaussian_blur(&mask, MASK_SIZE, MASK_SIZE, MASK_BLUR);
    Ok(mask.iter().map(|value| (value.clamp(0.5, 1.0) - 0.5) * 2.0).collect())
}

fn get_mask_template() -> [[f64; 2]; 5] {
    FACE_TEMPLATE.map(|point| point.map(|value| value * MASK_SIZE as f64 / 512.0))
}

// position of the nose and distance of the eyes compared to the height of the face
pub fn get_turn_angle(face: &Face) -> f32 {
    let [left_eye, right_eye, nose, left_mouth, right_mouth] = face.kps;
    let middle = |a: [f32; 2], b: [f32; 2]| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let (eyes, mouth) = (middle(left_eye, right_eye), middle(left_mouth, right_mouth));
    let distance = (right_eye[0] - left_eye[0]).hypot(right_eye[1] - left_eye[1]).max(f32::EPSILON);
    let axis = [(right_eye[0] - left_eye[0]) / distance, (right_eye[1] - left_eye[1]) / distance];
    let down = [mouth[0] - eyes[0], mouth[1] - eyes[1]];
    let height = (axis[0] * down[1] - axis[1] * down[0]).abs().max(f32::EPSILON);
    let nose = [nose[0] - eyes[0], nose[1] - eyes[1]];
    let position = (nose[0] * down[0] + nose[1] * down[1]) / (down[0] * down[0] + down[1] * down[1]).max(f32::EPSILON);
    let offset = (nose[0] - down[0] * position) * axis[0] + (nose[1] - down[1] * position) * axis[1];
    (offset.abs() / height / NOSE_RATIO).atan2(distance / height / EYES_RATIO).to_degrees()
}

pub fn mask_occlusions(frame: &Frame, face: &Face, mask: &mut [f32], region: Region) -> Result<()> {
    // the swapped face does not fit the outline of a turned face
    let weight = if globals::get().mask_occlusions { 1.0 } else { ((get_turn_angle(face) - TURN_START) / (TURN_END - TURN_START)).clamp(0.0, 1.0) };
    if weight == 0.0 {
        return Ok(());
    }
    if face.occlusion_mask.get().is_none() {
        let _ = face.occlusion_mask.set(create_occlusion_mask(frame, face)?);
    }
    let matrix = invert_affine_transform(&estimate_transform(&face.kps, &get_mask_template()));
    let occlusion_mask = warp_affine::<1>(face.occlusion_mask.get().unwrap(), MASK_SIZE, MASK_SIZE, &matrix, region);
    mask.iter_mut().zip(occlusion_mask).for_each(|(value, occlusion)| *value *= 1.0 - weight * (1.0 - occlusion));
    Ok(())
}
