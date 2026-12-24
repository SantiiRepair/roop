use rayon::prelude::*;

use crate::cv::{Region, gaussian_blur};
use crate::typing::Frame;

const DETAIL_BLUR: usize = 5;
const STRENGTH_BLUR: usize = 37;
const DETAIL_LIMIT: f32 = 10.0;

fn get_changed_region(original: &Frame, frame: &Frame) -> Option<Region> {
    let stride = frame.width * 3;
    let bounds = original.data.par_chunks(stride).zip(frame.data.par_chunks(stride)).enumerate().filter_map(|(y, (a, b))| {
        let first = a.iter().zip(b).position(|(a, b)| a != b)?;
        let last = a.iter().zip(b).rposition(|(a, b)| a != b)?;
        Some((first / 3, last / 3, y, y))
    });
    let (min_x, max_x, min_y, max_y) = bounds.reduce_with(|a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)))?;
    Some(Region { x: min_x, y: min_y, width: max_x - min_x + 1, height: max_y - min_y + 1 })
}

fn get_detail(frame: &Frame, region: Region) -> Vec<f32> {
    let Region { x, y, width, height } = region;
    let gray: Vec<f32> = (y..y + height)
        .flat_map(|row| frame.data[(row * frame.width + x) * 3..][..width * 3].chunks_exact(3))
        .map(|pixel| pixel.iter().map(|value| *value as f32).sum::<f32>() / 3.0)
        .collect();
    let blurred = gaussian_blur(&gray, width, height, DETAIL_BLUR);
    gray.iter().zip(blurred).map(|(value, blurred)| value - blurred).collect()
}

fn get_strength(detail: &[f32], region: Region) -> Vec<f32> {
    let power: Vec<f32> = detail.iter().map(|value| (value * value).min(DETAIL_LIMIT * DETAIL_LIMIT)).collect();
    gaussian_blur(&power, region.width, region.height, STRENGTH_BLUR)
}

// bring back pores and grain of the original skin where they got lost
pub fn restore_texture(frame: &mut Frame) {
    let Some(original) = frame.original.clone() else { return };
    let Some(region) = get_changed_region(&original, frame) else { return };
    let mut detail = get_detail(&original, region);
    // strong edges belong to the replaced face
    detail.iter_mut().filter(|value| value.abs() > DETAIL_LIMIT).for_each(|value| *value = value.signum() * (2.0 * DETAIL_LIMIT - value.abs()).max(0.0));
    let strength = get_strength(&detail, region);
    let frame_strength = get_strength(&get_detail(frame, region), region);
    let stride = frame.width * 3;
    frame.data.par_chunks_mut(stride).skip(region.y).take(region.height).enumerate().for_each(|(row, line)| {
        for (column, pixel) in line[region.x * 3..][..region.width * 3].chunks_exact_mut(3).enumerate() {
            let i = row * region.width + column;
            let weight = ((strength[i] - frame_strength[i]) / (strength[i] + 0.05)).clamp(0.0, 1.0).sqrt();
            pixel.iter_mut().for_each(|value| *value = (*value as f32 + weight * detail[i]).round() as u8);
        }
    });
}
