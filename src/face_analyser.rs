use anyhow::Result;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::globals;
use crate::insightface::{arcface::ArcFace, retinaface::RetinaFace};
use crate::typing::{Face, Frame};
use crate::utilities::conditional_download;

static FACE_ANALYSER: Mutex<Option<Arc<FaceAnalysis>>> = Mutex::new(None);

pub struct FaceAnalysis {
    detection: RetinaFace,
    recognition: ArcFace,
}

fn get_model_directory_path() -> PathBuf {
    std::env::home_dir().unwrap_or_default().join(".insightface").join("models").join("buffalo_l")
}

pub fn pre_check() -> Result<()> {
    let download_directory_path = get_model_directory_path();
    if !download_directory_path.join("det_10g.onnx").is_file() || !download_directory_path.join("w600k_r50.onnx").is_file() {
        conditional_download(&download_directory_path, &["https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"])?;
        crate::utilities::extract_archive(&download_directory_path.join("buffalo_l.zip"))?;
    }
    Ok(())
}

pub fn get_face_analyser() -> Result<Arc<FaceAnalysis>> {
    let mut face_analyser = FACE_ANALYSER.lock().unwrap();
    if face_analyser.is_none() {
        let model_directory_path = get_model_directory_path();
        let execution_providers = globals::get().execution_providers.clone();
        *face_analyser = Some(Arc::new(FaceAnalysis {
            detection: RetinaFace::new(&model_directory_path.join("det_10g.onnx"), &execution_providers)?,
            recognition: ArcFace::new(&model_directory_path.join("w600k_r50.onnx"), &execution_providers)?,
        }));
    }
    Ok(face_analyser.clone().unwrap())
}

pub fn get_one_face(frame: &Frame, position: i32) -> Result<Option<Face>> {
    let mut many_faces = get_many_faces(frame)?;
    if many_faces.is_empty() {
        return Ok(None);
    }
    let total = many_faces.len() as i32;
    let index = if position < 0 { position + total } else { position };
    let index = if (0..total).contains(&index) { index } else { total - 1 };
    let mut face = many_faces.swap_remove(index as usize);
    get_face_analyser()?.recognition.get(frame, &mut face)?;
    Ok(Some(face))
}

pub fn get_many_faces(frame: &Frame) -> Result<Vec<Face>> {
    // processors keep the position of the faces
    if let Some(many_faces) = frame.faces.get() {
        return Ok(many_faces.clone());
    }
    let many_faces = get_face_analyser()?.detection.detect(frame)?;
    Ok(frame.faces.get_or_init(|| many_faces).clone())
}

pub fn find_similar_face(frame: &Frame, reference_face: &Face) -> Result<Option<Face>> {
    let face_analyser = get_face_analyser()?;
    for mut face in get_many_faces(frame)? {
        face_analyser.recognition.get(frame, &mut face)?;
        if let (Some(embedding), Some(reference_embedding)) = (&face.normed_embedding, &reference_face.normed_embedding) {
            let distance: f32 = embedding.iter().zip(reference_embedding).map(|(a, b)| (a - b).powi(2)).sum();
            if distance < globals::get().similar_face_distance {
                return Ok(Some(face));
            }
        }
    }
    Ok(None)
}
