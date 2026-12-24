use anyhow::Result;
use std::sync::{Arc, Mutex};

use super::core::FrameProcessor;
use crate::core::update_status;
use crate::face_analyser::{find_similar_face, get_many_faces};
use crate::face_reference::clear_face_reference;
use crate::face_masker;
use crate::face_source::get_source_face;
use crate::globals;
use crate::insightface::inswapper::INSwapper;
use crate::typing::{Face, Frame};
use crate::utilities::{conditional_download, is_image, is_video, resolve_relative_path};

static FACE_SWAPPER: Mutex<Option<(String, Arc<INSwapper>)>> = Mutex::new(None);
pub const FACE_SWAPPER_MODELS: [&str; 2] = ["inswapper_128", "hyperswap_1a_256"];
const NAME: &str = "ROOP.FACE-SWAPPER";

pub struct FaceSwapper;

fn get_model_name() -> String {
    let globals = globals::get();
    // half precision is faster on the gpu
    if globals.face_swapper_model == "inswapper_128" && globals.execution_providers.iter().any(|provider| provider == "dml") { "inswapper_128_fp16".into() } else { globals.face_swapper_model.clone() }
}

fn get_face_swapper() -> Result<Arc<INSwapper>> {
    let model = get_model_name();
    let mut face_swapper = FACE_SWAPPER.lock().unwrap();
    if face_swapper.as_ref().is_none_or(|(name, _)| *name != model) {
        let model_path = resolve_relative_path(&format!("models/{model}.onnx"));
        let execution_providers = globals::get().execution_providers.clone();
        *face_swapper = Some((model, Arc::new(INSwapper::new(&model_path, &execution_providers)?)));
    }
    Ok(face_swapper.as_ref().unwrap().1.clone())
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
        let model = get_model_name();
        let release = if model.starts_with("hyperswap") { "models-3.3.0" } else { "models-3.0.0" };
        conditional_download(&download_directory_path, &[&format!("https://github.com/facefusion/facefusion-assets/releases/download/{release}/{model}.onnx")])
    }

    fn pre_start(&self) -> Result<bool> {
        let (source_paths, target_path) = {
            let globals = globals::get();
            (globals.source_paths.clone(), globals.target_path.clone().unwrap_or_default())
        };
        if source_paths.is_empty() || !source_paths.iter().all(|source_path| is_image(source_path) || is_video(source_path)) {
            update_status("Select an image or video for source path.", NAME);
            return Ok(false);
        } else if get_source_face(&source_paths)?.is_none() {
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
        } else if let Some(reference_face) = reference_face {
            // the tracker already selected the face in videos
            if temp_frame.target_face.get().is_none() {
                let target_face = find_similar_face(temp_frame, reference_face)?;
                let _ = temp_frame.target_face.set(target_face);
            }
            if let Some(Some(target_face)) = temp_frame.target_face.get().cloned() {
                swap_face(source_face, &target_face, temp_frame)?;
            }
        }
        Ok(())
    }

    fn post_process(&self) {
        clear_face_reference();
    }
}
