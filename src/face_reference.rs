use std::sync::Mutex;

use crate::typing::Face;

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
