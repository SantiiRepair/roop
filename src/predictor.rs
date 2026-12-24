use anyhow::{Context, Result};
use image::{DynamicImage, RgbImage, codecs::jpeg::JpegEncoder, imageops::FilterType};
use ort::{session::Session, value::Tensor};
use std::sync::Mutex;

use crate::globals;
use crate::insightface::{GPU_LOCK, create_session};
use crate::typing::Frame;
use crate::utilities::{conditional_download, read_image, resolve_relative_path};

static PREDICTOR: Mutex<Option<Session>> = Mutex::new(None);
const MAX_PROBABILITY: f32 = 0.85;
const VGG_MEAN: [f32; 3] = [104.0, 117.0, 123.0];

pub fn pre_check() -> Result<()> {
    let download_directory_path = resolve_relative_path("models");
    conditional_download(&download_directory_path, &["https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/open_nsfw.onnx"])
}

pub fn clear_predictor() {
    *PREDICTOR.lock().unwrap() = None;
}

fn preprocess_image(frame: &Frame) -> Result<Vec<f32>> {
    let image = RgbImage::from_raw(frame.width as u32, frame.height as u32, frame.data.clone()).context("invalid frame")?;
    let image = image::imageops::resize(&image, 256, 256, FilterType::Triangle);
    // the model was trained on jpeg images
    let mut buffer = Vec::new();
    DynamicImage::ImageRgb8(image).write_with_encoder(JpegEncoder::new_with_quality(&mut buffer, 75))?;
    let image = image::load_from_memory(&buffer)?.to_rgb8();
    let mut output = Vec::with_capacity(224 * 224 * 3);
    for y in 16..240 {
        for x in 16..240 {
            let [r, g, b] = image.get_pixel(x, y).0;
            output.extend([b as f32 - VGG_MEAN[0], g as f32 - VGG_MEAN[1], r as f32 - VGG_MEAN[2]]);
        }
    }
    Ok(output)
}

pub fn predict_probability(frame: &Frame) -> Result<f32> {
    let input = Tensor::from_array(([1usize, 224, 224, 3], preprocess_image(frame)?))?;
    let mut predictor = PREDICTOR.lock().unwrap();
    if predictor.is_none() {
        let execution_providers = globals::get().execution_providers.clone();
        *predictor = Some(create_session(&resolve_relative_path("models/open_nsfw.onnx"), &execution_providers)?);
    }
    let _gpu = GPU_LOCK.read().unwrap();
    let outputs = predictor.as_mut().unwrap().run(ort::inputs![input])?;
    Ok(outputs[0].try_extract_tensor::<f32>()?.1[1])
}

pub fn predict_frame(target_frame: &Frame) -> Result<bool> {
    Ok(predict_probability(target_frame)? > MAX_PROBABILITY)
}

pub fn predict_image(target_path: &str) -> Result<bool> {
    predict_frame(&read_image(target_path)?)
}
