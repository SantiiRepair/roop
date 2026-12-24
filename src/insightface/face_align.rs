use crate::cv::{Matrix, warp_frame};
use crate::typing::Frame;

const ARCFACE_DST: [[f64; 2]; 5] = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

pub fn estimate_norm(landmark: &[[f32; 2]; 5], image_size: usize) -> Matrix {
    let (ratio, diff_x) = if image_size.is_multiple_of(112) {
        (image_size as f64 / 112.0, 0.0)
    } else {
        let ratio = image_size as f64 / 128.0;
        (ratio, 8.0 * ratio)
    };
    estimate_transform(landmark, &ARCFACE_DST.map(|point| [point[0] * ratio + diff_x, point[1] * ratio]))
}

pub fn estimate_transform(landmark: &[[f32; 2]; 5], target: &[[f64; 2]; 5]) -> Matrix {
    let source = landmark.map(|point| point.map(f64::from));
    let mean = |points: &[[f64; 2]; 5]| [0, 1].map(|axis| points.iter().map(|point| point[axis]).sum::<f64>() / 5.0);
    let (source_mean, target_mean) = (mean(&source), mean(target));
    let (mut a, mut b, mut variance) = (0.0, 0.0, 0.0);
    for (s, t) in source.iter().zip(target) {
        let (x, y) = (s[0] - source_mean[0], s[1] - source_mean[1]);
        let (u, v) = (t[0] - target_mean[0], t[1] - target_mean[1]);
        a += x * u + y * v;
        b += x * v - y * u;
        variance += x * x + y * y;
    }
    let (a, b) = (a / variance, b / variance);
    [
        [a, -b, target_mean[0] - a * source_mean[0] + b * source_mean[1]],
        [b, a, target_mean[1] - b * source_mean[0] - a * source_mean[1]],
    ]
}

pub fn norm_crop(frame: &Frame, landmark: &[[f32; 2]; 5], image_size: usize) -> (Vec<u8>, Matrix) {
    let matrix = estimate_norm(landmark, image_size);
    (warp_frame(frame, &matrix, image_size, [0; 3]), matrix)
}
