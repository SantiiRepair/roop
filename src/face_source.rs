use anyhow::Result;
use rayon::prelude::*;
use std::fs;
use std::sync::Mutex;
use std::time::SystemTime;

use crate::capturer::{Capture, get_video_frame_total};
use crate::face_analyser::{get_face_distance, get_many_faces, get_one_face, recognize_face};
use crate::insightface::normalize;
use crate::typing::{Face, Frame};
use crate::utilities::{detect_fps, is_image, read_image};

type SourceKey = Vec<(String, Option<SystemTime>)>;

static FACE_SOURCE: Mutex<Option<(SourceKey, Option<Face>)>> = Mutex::new(None);
const SOURCE_FRAMES: usize = 40;
const SOURCE_DISTANCE: f32 = 1.2;

pub fn get_source_face(source_paths: &[String]) -> Result<Option<Face>> {
    let key: SourceKey = source_paths.iter().map(|path| (path.clone(), fs::metadata(path).and_then(|metadata| metadata.modified()).ok())).collect();
    let mut face_source = FACE_SOURCE.lock().unwrap();
    if let Some((source_key, face)) = face_source.as_ref()
        && *source_key == key
    {
        return Ok(face.clone());
    }
    let face = match source_paths {
        [source_path] if is_image(source_path) => get_one_face(&read_image(source_path)?, 0)?,
        _ => {
            let mut faces = Vec::new();
            for source_path in source_paths {
                faces.extend(if is_image(source_path) { get_recognized_faces(&read_image(source_path)?)? } else { get_video_faces(source_path)? });
            }
            average_face(&faces)
        }
    };
    *face_source = Some((key, face.clone()));
    Ok(face)
}

fn get_recognized_faces(frame: &Frame) -> Result<Vec<Face>> {
    let mut faces = get_many_faces(frame)?;
    for face in &mut faces {
        recognize_face(frame, face)?;
    }
    Ok(faces)
}

fn get_video_faces(video_path: &str) -> Result<Vec<Face>> {
    let video_frame_total = get_video_frame_total(video_path);
    let fps = detect_fps(video_path);
    let total = video_frame_total.clamp(1, SOURCE_FRAMES);
    let step = video_frame_total as f64 / fps / total as f64;
    let faces: Result<Vec<Vec<Face>>> = (0..total)
        .into_par_iter()
        // limit the number of ffmpeg processes
        .with_min_len(SOURCE_FRAMES / 8)
        .map(|index| match Capture::new(video_path, index as f64 * step, None)?.read()? {
            Some(frame) => get_recognized_faces(&frame),
            None => Ok(Vec::new()),
        })
        .collect();
    Ok(faces?.into_iter().flatten().collect())
}

// the person that appears the most is used, the first one if there is a tie
fn average_face(faces: &[Face]) -> Option<Face> {
    let get_similar_faces = |face: &Face| -> Vec<&Face> { faces.iter().filter(|other| get_face_distance(face, other) < SOURCE_DISTANCE).collect() };
    let (face, similar_faces) = faces.iter().map(|face| (face, get_similar_faces(face))).rev().max_by_key(|(_, similar_faces)| similar_faces.len())?;
    println!("[ROOP.FACE-SOURCE] Using {} of {} faces found in the source", similar_faces.len(), faces.len());
    let mut embedding = vec![0f32; face.normed_embedding.as_ref()?.len()];
    for similar_embedding in similar_faces.iter().filter_map(|face| face.normed_embedding.as_ref()) {
        embedding.iter_mut().zip(similar_embedding).for_each(|(value, similar_value)| *value += similar_value);
    }
    normalize(&mut embedding);
    Some(Face { normed_embedding: Some(embedding), ..face.clone() })
}
