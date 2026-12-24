use anyhow::Result;
use std::sync::{Arc, Mutex};

use super::core::FrameProcessor;
use crate::core::update_status;
use crate::face_analyser::{find_similar_face, get_many_faces, get_one_face};
use crate::face_reference::clear_face_reference;
use crate::face_masker;
use crate::globals;
use crate::insightface::inswapper::INSwapper;
use crate::typing::{Face, Frame};
use crate::utilities::{conditional_download, is_image, is_video, read_image, resolve_relative_path};

static FACE_SWAPPER: Mutex<Option<Arc<INSwapper>>> = Mutex::new(None);
const NAME: &str = "ROOP.FACE-SWAPPER";

pub struct FaceSwapper;

// half precision is faster on the gpu
fn get_model_name() -> &'static str {
    if globals::get().execution_providers.iter().any(|provider| provider == "dml") { "inswapper_128_fp16" } else { "inswapper_128" }
}

fn get_face_swapper() -> Result<Arc<INSwapper>> {
    let mut face_swapper = FACE_SWAPPER.lock().unwrap();
    if face_swapper.is_none() {
        let model_path = resolve_relative_path(&format!("models/{}.onnx", get_model_name()));
        let execution_providers = globals::get().execution_providers.clone();
        *face_swapper = Some(Arc::new(INSwapper::new(&model_path, &execution_providers)?));
    }
    Ok(face_swapper.clone().unwrap())
}

fn swap_face(source_face: &Face, target_face: &Face, temp_frame: &mut Frame) -> Result<()> {
    get_face_swapper()?.get(temp_frame, target_face, source_face)
}

impl FrameProcessor for FaceSwapper {
    fn name(&self) -> &'static str {
        NAME
    }

    fn pre_check(&self) -> Result<()> {
        face_masker::pre_check()?;
        let download_directory_path = resolve_relative_path("models");
        conditional_download(&download_directory_path, &[&format!("https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/{}.onnx", get_model_name())])
    }

    fn pre_start(&self) -> Result<bool> {
        let (source_path, target_path) = {
            let globals = globals::get();
            (globals.source_path.clone().unwrap_or_default(), globals.target_path.clone().unwrap_or_default())
        };
        if !is_image(&source_path) {
            update_status("Select an image for source path.", NAME);
            return Ok(false);
        } else if get_one_face(&read_image(&source_path)?, 0)?.is_none() {
            update_status("No face in source path detected.", NAME);
            return Ok(false);
        }
        if !is_image(&target_path) && !is_video(&target_path) {
            update_status("Select an image or video for target path.", NAME);
            return Ok(false);
        }
        Ok(true)
    }

    fn process_frame(&self, source_face: &Face, reference_face: Option<&Face>, temp_frame: &mut Frame) -> Result<()> {
        if globals::get().many_faces {
            for target_face in get_many_faces(temp_frame)? {
                swap_face(source_face, &target_face, temp_frame)?;
            }
        } else if let Some(reference_face) = reference_face
            && let Some(target_face) = match temp_frame.target_face.get() {
                Some(target_face) => target_face.clone(),
                None => find_similar_face(temp_frame, reference_face)?,
            }
        {
            swap_face(source_face, &target_face, temp_frame)?;
        }
        Ok(())
    }

    fn post_process(&self) {
        clear_face_reference();
    }
}
