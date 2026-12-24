use anyhow::{Result, bail};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use crate::face_analyser::{get_face_candidates, get_face_distance, recognize_face};
use crate::globals;
use crate::typing::{Face, Frame};

const TRACK_DISTANCE: f32 = 0.85;
pub const TRACK_OVERLAP: f32 = 0.3;
const TRACK_FRAMES: usize = 15;
const SMOOTH_WEIGHT: f32 = 0.3;
const SMOOTH_SPEED: f32 = 3.5;

#[derive(Default)]
struct Track {
    next: usize,
    last_index: usize,
    last_face: Option<Face>,
}

#[derive(Default)]
pub struct FaceTracker {
    track: Mutex<Track>,
    turn: Condvar,
}

pub fn get_overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let area = |bbox: &[f32; 4]| (bbox[2] - bbox[0]).max(0.0) * (bbox[3] - bbox[1]).max(0.0);
    let inter = area(&[a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]);
    inter / (area(a) + area(b) - inter).max(1.0)
}

fn select_face(faces: &[Face], reference_face: &Face, last_face: Option<&Face>, similar_face_distance: f32) -> Option<Face> {
    let similar_face = faces.iter().find(|face| get_face_distance(face, reference_face) < similar_face_distance);
    // a turned face is still similar to the previous frame
    let tracked_face = || {
        let last_face = last_face?;
        let overlap = |face: &&Face| get_overlap(&face.bbox, &last_face.bbox);
        let faces = faces.iter().filter(|face| overlap(face) > TRACK_OVERLAP && get_face_distance(face, last_face) < TRACK_DISTANCE);
        faces.max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
    };
    similar_face.or_else(tracked_face).cloned()
}

// follow fast movements, but keep a still face from shaking
fn smooth_landmark(kps: &[[f32; 2]; 5], last_kps: &[[f32; 2]; 5]) -> [[f32; 2]; 5] {
    let mean = |points: &[[f32; 2]; 5]| [0, 1].map(|axis| points.iter().map(|point| point[axis]).sum::<f32>() / 5.0);
    let (center, last_center) = (mean(kps), mean(last_kps));
    let (mut turn, mut zoom, mut variance) = (0.0, 0.0, 0.0);
    for (point, last_point) in kps.iter().zip(last_kps) {
        let (x, y) = (last_point[0] - last_center[0], last_point[1] - last_center[1]);
        let (u, v) = (point[0] - center[0] - x, point[1] - center[1] - y);
        zoom += x * u + y * v;
        turn += x * v - y * u;
        variance += x * x + y * y;
    }
    let variance = variance.max(1.0);
    let move_speed = (center[0] - last_center[0]).hypot(center[1] - last_center[1]) / (variance / 5.0).sqrt();
    let turn_speed = zoom.hypot(turn) / variance;
    let weight = (SMOOTH_WEIGHT + SMOOTH_SPEED * (move_speed + turn_speed)).min(1.0);
    std::array::from_fn(|i| [0, 1].map(|axis| last_kps[i][axis] + weight * (kps[i][axis] - last_kps[i][axis])))
}

impl FaceTracker {
    pub fn track_face(&self, index: usize, frame: &Frame, reference_face: &Face, stop: &AtomicBool) -> Result<Option<Face>> {
        let mut faces = get_face_candidates(frame)?;
        for face in &mut faces {
            recognize_face(frame, face)?;
        }
        let similar_face_distance = globals::get().similar_face_distance;
        let mut track = self.track.lock().unwrap();
        // frames are detected in parallel but tracked in order
        while track.next != index {
            if stop.load(Ordering::Relaxed) {
                bail!("Cancelled.");
            }
            track = self.turn.wait_timeout(track, Duration::from_millis(20)).unwrap().0;
        }
        if index - track.last_index > TRACK_FRAMES {
            track.last_face = None;
        }
        let mut target_face = select_face(&faces, reference_face, track.last_face.as_ref(), similar_face_distance);
        if let Some(target_face) = &mut target_face {
            if let Some(last_face) = &track.last_face
                && track.last_index + 1 == index
                && get_overlap(&target_face.bbox, &last_face.bbox) > TRACK_OVERLAP
            {
                target_face.kps = smooth_landmark(&target_face.kps, &last_face.kps);
            }
            track.last_index = index;
            track.last_face = Some(target_face.clone());
        }
        track.next += 1;
        self.turn.notify_all();
        Ok(target_face)
    }
}
