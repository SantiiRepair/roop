pub mod arcface;
pub mod face_align;
pub mod inswapper;
pub mod onnx;
pub mod retinaface;

use anyhow::{Result, anyhow};
use ort::{ep, environment::Environment, session::Session};
use std::path::Path;
use std::sync::{OnceLock, RwLock};

// directml corrupts the output of some models if others run at the same time
pub static GPU_LOCK: RwLock<()> = RwLock::new(());
static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();

pub fn create_session(model_path: &Path, execution_providers: &[String]) -> Result<Session> {
    let _gpu = GPU_LOCK.read().unwrap();
    if ENVIRONMENT.get().is_none() {
        let _ = ENVIRONMENT.set(ort::init().build()?);
    }
    let mut builder = Session::builder(ENVIRONMENT.get().unwrap())?;
    if execution_providers.iter().any(|provider| provider == "dml") {
        let provider = ep::DirectML::default()
            .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
            .with_device_filter(ep::directml::DeviceFilter::Gpu)
            .build()
            .error_on_failure();
        // memory pattern is not supported by directml
        builder = builder.with_memory_pattern(false).map_err(|error| anyhow!("{error}"))?;
        builder = builder.with_execution_providers([provider]).map_err(|error| anyhow!("{error}"))?;
    }
    if model_path.to_string_lossy().contains("hyperswap") {
        let model = onnx::cast_instance_normalization(&std::fs::read(model_path)?)?;
        return Ok(builder.commit_from_memory(&model)?);
    }
    Ok(builder.commit_from_file(model_path)?)
}

pub fn blob_from_image(data: &[u8], mean: f32, std: f32) -> Vec<f32> {
    let size = data.len() / 3;
    let mut blob = vec![0f32; data.len()];
    for (c, plane) in blob.chunks_exact_mut(size).enumerate() {
        for (value, pixel) in plane.iter_mut().zip(data.chunks_exact(3)) {
            *value = (pixel[c] as f32 - mean) / std;
        }
    }
    blob
}

pub fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    vector.iter_mut().for_each(|value| *value /= norm);
}
