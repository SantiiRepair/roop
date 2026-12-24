use anyhow::Result;
use ort::{session::Session, value::Tensor};
use std::path::Path;
use std::sync::Mutex;

use super::{GPU_LOCK, blob_from_image, create_session, face_align::norm_crop, normalize};
use crate::typing::{Face, Frame};

const INPUT_SIZE: usize = 112;
const INPUT_MEAN: f32 = 127.5;
const INPUT_STD: f32 = 127.5;

pub struct ArcFace {
    session: Mutex<Session>,
}

impl ArcFace {
    pub fn new(model_path: &Path, execution_providers: &[String]) -> Result<Self> {
        Ok(Self { session: Mutex::new(create_session(model_path, execution_providers)?) })
    }

    pub fn get(&self, frame: &Frame, face: &mut Face) -> Result<()> {
        let (image, _) = norm_crop(frame, &face.kps, INPUT_SIZE);
        let input = Tensor::from_array(([1, 3, INPUT_SIZE, INPUT_SIZE], blob_from_image(&image, INPUT_MEAN, INPUT_STD)))?;
        let mut session = self.session.lock().unwrap();
        let _gpu = GPU_LOCK.read().unwrap();
        let outputs = session.run(ort::inputs![input])?;
        let mut embedding = outputs[0].try_extract_tensor::<f32>()?.1.to_vec();
        normalize(&mut embedding);
        face.normed_embedding = Some(embedding);
        Ok(())
    }
}
