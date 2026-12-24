use anyhow::{Result, bail, ensure};
use ort::{session::Session, value::Tensor};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;
use std::sync::Mutex;

use super::{GPU_LOCK, blob_from_image, create_session, face_align::norm_crop, normalize};
use crate::cv::{Matrix, blend, erode, gaussian_blur, get_region, invert_affine_transform, warp_affine};
use crate::face_masker::mask_occlusions;
use crate::typing::{Face, Frame};

const LATENT_SIZE: usize = 512;

pub struct INSwapper {
    session: Mutex<Session>,
    input_size: usize,
    // hyperswap uses the embedding of the face as it is
    emap: Option<Vec<f32>>,
}

impl INSwapper {
    pub fn new(model_path: &Path, execution_providers: &[String]) -> Result<Self> {
        let is_hyperswap = model_path.to_string_lossy().contains("hyperswap");
        Ok(Self {
            session: Mutex::new(create_session(model_path, execution_providers)?),
            input_size: if is_hyperswap { 256 } else { 128 },
            emap: if is_hyperswap { None } else { Some(read_emap(model_path)?) },
        })
    }

    pub fn get(&self, frame: &mut Frame, target_face: &Face, source_face: &Face) -> Result<()> {
        let Some(embedding) = &source_face.normed_embedding else { bail!("source face has no embedding") };
        let input_size = self.input_size;
        let (image, matrix) = norm_crop(frame, &target_face.kps, input_size);
        let latent = match &self.emap {
            Some(emap) => {
                let mut latent = vec![0f32; LATENT_SIZE];
                for (value, row) in embedding.iter().zip(emap.chunks_exact(LATENT_SIZE)) {
                    latent.iter_mut().zip(row).for_each(|(latent, weight)| *latent += value * weight);
                }
                normalize(&mut latent);
                latent
            }
            None => embedding.clone(),
        };
        let (mean, std) = if self.emap.is_some() { (0.0, 255.0) } else { (127.5, 127.5) };
        let target = Tensor::from_array(([1, 3, input_size, input_size], blob_from_image(&image, mean, std)))?;
        let source = Tensor::from_array(([1, LATENT_SIZE], latent))?;
        let mut fake = vec![0f32; input_size * input_size * 3];
        {
            let mut session = self.session.lock().unwrap();
            let _gpu = GPU_LOCK.read().unwrap();
            let outputs = session.run(ort::inputs!["target" => target, "source" => source])?;
            let (_, prediction) = outputs[0].try_extract_tensor::<f32>()?;
            for (c, plane) in prediction.chunks_exact(input_size * input_size).enumerate() {
                for (pixel, value) in fake.chunks_exact_mut(3).zip(plane) {
                    pixel[c] = (value * std + mean).clamp(0.0, 255.0).trunc();
                }
            }
        }
        paste_back(frame, target_face, &fake, input_size, &invert_affine_transform(&matrix))
    }
}

fn paste_back(frame: &mut Frame, target_face: &Face, fake: &[f32], input_size: usize, matrix: &Matrix) -> Result<()> {
    let Some(region) = get_region(matrix, input_size, frame) else { return Ok(()) };
    let (width, height) = (region.width, region.height);
    let white = vec![255f32; input_size * input_size];
    let mut mask = warp_affine::<1>(&white, input_size, input_size, matrix, region);
    mask.iter_mut().filter(|value| **value > 20.0).for_each(|value| *value = 255.0);
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (usize::MAX, 0, usize::MAX, 0);
    for (i, _) in mask.iter().enumerate().filter(|(_, value)| **value == 255.0) {
        let (x, y) = (i % width, i / width);
        (min_x, max_x, min_y, max_y) = (min_x.min(x), max_x.max(x), min_y.min(y), max_y.max(y));
    }
    if min_x == usize::MAX {
        return Ok(());
    }
    let mask_size = (((max_x - min_x) * (max_y - min_y)) as f64).sqrt() as usize;
    let mask = erode(&mask, width, height, (mask_size / 10).max(10));
    let mut mask = gaussian_blur(&mask, width, height, 2 * (mask_size / 20).max(5) + 1);
    mask.iter_mut().for_each(|value| *value /= 255.0);
    mask_occlusions(frame, target_face, &mut mask, region)?;
    let fake = warp_affine::<3>(fake, input_size, input_size, matrix, region);
    blend(frame, &fake, &mask, region);
    Ok(())
}

// emap is the last initializer of the onnx graph
fn read_emap(model_path: &Path) -> Result<Vec<f32>> {
    const GRAPH: u64 = 7;
    const INITIALIZER: u64 = 5;
    const FLOAT_DATA: u64 = 4;
    const RAW_DATA: u64 = 9;
    let mut file = BufReader::new(File::open(model_path)?);
    let length = file.get_ref().metadata()?.len();
    let (start, end) = find_field(&mut file, 0, length, GRAPH)?;
    let (start, end) = find_field(&mut file, start, end, INITIALIZER)?;
    let (start, end) = find_field(&mut file, start, end, RAW_DATA).or_else(|_| find_field(&mut file, start, end, FLOAT_DATA))?;
    ensure!((end - start) as usize == LATENT_SIZE * LATENT_SIZE * 4, "unexpected embedding map in {}", model_path.display());
    file.seek(std::io::SeekFrom::Start(start))?;
    let mut data = vec![0u8; (end - start) as usize];
    file.read_exact(&mut data)?;
    Ok(data.chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect())
}

fn find_field(file: &mut BufReader<File>, start: u64, end: u64, number: u64) -> Result<(u64, u64)> {
    fn varint(file: &mut BufReader<File>) -> Result<u64> {
        let (mut value, mut byte) = (0u64, [0u8]);
        for shift in (0..64).step_by(7) {
            file.read_exact(&mut byte)?;
            value |= ((byte[0] & 127) as u64) << shift;
            if byte[0] < 128 {
                return Ok(value);
            }
        }
        bail!("invalid protobuf")
    }
    file.seek(std::io::SeekFrom::Start(start))?;
    let mut found = None;
    while file.stream_position()? < end {
        let tag = varint(file)?;
        match tag & 7 {
            0 => drop(varint(file)?),
            1 => file.seek_relative(8)?,
            2 => {
                let length = varint(file)?;
                let position = file.stream_position()?;
                if tag >> 3 == number {
                    found = Some((position, position + length));
                }
                file.seek_relative(length as i64)?;
            }
            5 => file.seek_relative(4)?,
            _ => bail!("invalid protobuf"),
        }
    }
    found.ok_or_else(|| anyhow::anyhow!("protobuf field {number} not found"))
}
