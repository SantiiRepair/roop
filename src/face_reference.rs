use anyhow::Result;
use std::sync::Mutex;

use crate::capturer::Capture;
use crate::face_analyser::get_one_face;
use crate::face_masker::get_turn_angle;
use crate::face_tracker::{TRACK_OVERLAP, get_overlap};
use crate::typing::Face;

const SEARCH_FILTER: &str = "fps=5";
const SEARCH_FRAMES: usize = 10;

static FACE_REFERENCE: Mutex<Option<Face>> = Mutex::new(None);

pub fn get_face_reference() -> Option<Face> {
    FACE_REFERENCE.lock().unwrap().clone()
}

pub fn set_face_reference(face: Option<Face>) {
    *FACE_REFERENCE.lock().unwrap() = face;
}

pub fn clear_face_reference() {
    *FACE_REFERENCE.lock().unwrap() = None;
}

// the face may appear later in the video
pub fn find_face_reference(video_path: &str, seek: f64, position: i32, is_cancelled: impl Fn() -> bool) -> Result<Option<Face>> {
    let mut capture = Capture::new(video_path, seek, Some(SEARCH_FILTER))?;
    let mut faces: Vec<Face> = Vec::new();
    while faces.len() < SEARCH_FRAMES
        && !is_cancelled()
        && let Some(frame) = capture.read()?
    {
        match (get_one_face(&frame, position)?, faces.last()) {
            (Some(face), None) => faces.push(face),
            (Some(face), Some(last_face)) if get_overlap(&face.bbox, &last_face.bbox) > TRACK_OVERLAP => faces.push(face),
            (None, None) => {}
            _ => break,
        }
    }
    // a face is often turned or cut off when it appears
    Ok(faces.into_iter().min_by(|a, b| get_turn_angle(a).total_cmp(&get_turn_angle(b))))
}
