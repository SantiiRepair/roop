use anyhow::Result;
use ort::{session::Session, value::Tensor};
use std::path::Path;
use std::sync::Mutex;

use super::{blob_from_image, create_session};
use crate::cv::resize;
use crate::typing::{Face, Frame};

const INPUT_SIZE: usize = 640;
const INPUT_MEAN: f32 = 127.5;
const INPUT_STD: f32 = 128.0;
const NMS_THRESH: f32 = 0.4;
const DET_THRESH: f32 = 0.5;
const FEAT_STRIDE_FPN: [usize; 3] = [8, 16, 32];
const NUM_ANCHORS: usize = 2;

pub struct RetinaFace {
    session: Mutex<Session>,
}

impl RetinaFace {
    pub fn new(model_path: &Path, execution_providers: &[String]) -> Result<Self> {
        Ok(Self { session: Mutex::new(create_session(model_path, execution_providers)?) })
    }

    pub fn detect(&self, frame: &Frame) -> Result<Vec<Face>> {
        let ratio = frame.height as f64 / frame.width as f64;
        let (width, height) = if ratio > 1.0 { ((INPUT_SIZE as f64 / ratio) as usize, INPUT_SIZE) } else { (INPUT_SIZE, (INPUT_SIZE as f64 * ratio) as usize) };
        let (width, height) = (width.max(1), height.max(1));
        let scale = height as f32 / frame.height as f32;
        let resized = resize(frame, width, height);
        let mut image = vec![0u8; INPUT_SIZE * INPUT_SIZE * 3];
        for (line, source) in image.chunks_exact_mut(INPUT_SIZE * 3).zip(resized.data.chunks_exact(width * 3)) {
            line[..width * 3].copy_from_slice(source);
        }
        let blob = blob_from_image(&image, INPUT_MEAN, INPUT_STD);
        let input = Tensor::from_array(([1, 3, INPUT_SIZE, INPUT_SIZE], blob))?;

        let mut faces = Vec::new();
        {
            let mut session = self.session.lock().unwrap();
            let outputs = session.run(ort::inputs![input])?;
            for (index, stride) in FEAT_STRIDE_FPN.into_iter().enumerate() {
                let (_, scores) = outputs[index].try_extract_tensor::<f32>()?;
                let (_, bboxes) = outputs[index + 3].try_extract_tensor::<f32>()?;
                let (_, kpss) = outputs[index + 6].try_extract_tensor::<f32>()?;
                let columns = INPUT_SIZE / stride;
                for (i, &score) in scores.iter().enumerate().filter(|(_, score)| **score >= DET_THRESH) {
                    let anchor = i / NUM_ANCHORS;
                    let (x, y) = ((anchor % columns * stride) as f32, (anchor / columns * stride) as f32);
                    let stride = stride as f32;
                    let bbox = &bboxes[i * 4..][..4];
                    let kps = &kpss[i * 10..][..10];
                    faces.push(Face {
                        bbox: [x - bbox[0] * stride, y - bbox[1] * stride, x + bbox[2] * stride, y + bbox[3] * stride].map(|value| value / scale),
                        kps: std::array::from_fn(|p| [(x + kps[p * 2] * stride) / scale, (y + kps[p * 2 + 1] * stride) / scale]),
                        det_score: score,
                        normed_embedding: None,
                    });
                }
            }
        }
        faces.sort_by(|a, b| b.det_score.total_cmp(&a.det_score));
        Ok(nms(faces))
    }
}

fn nms(faces: Vec<Face>) -> Vec<Face> {
    let area = |b: &[f32; 4]| (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0);
    let mut keep: Vec<Face> = Vec::new();
    for face in faces {
        let overlaps = keep.iter().any(|other| {
            let (a, b) = (&other.bbox, &face.bbox);
            let width = (a[2].min(b[2]) - a[0].max(b[0]) + 1.0).max(0.0);
            let height = (a[3].min(b[3]) - a[1].max(b[1]) + 1.0).max(0.0);
            let inter = width * height;
            inter / (area(a) + area(b) - inter) > NMS_THRESH
        });
        if !overlaps {
            keep.push(face);
        }
    }
    keep
}
