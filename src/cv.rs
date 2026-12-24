use rayon::prelude::*;

use crate::typing::Frame;

pub type Matrix = [[f64; 3]; 2];

pub fn invert_affine_transform(m: &Matrix) -> Matrix {
    let d = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a11, a22, a12, a21) = (m[1][1] * d, m[0][0] * d, -m[0][1] * d, -m[1][0] * d);
    [[a11, a12, -a11 * m[0][2] - a12 * m[1][2]], [a21, a22, -a21 * m[0][2] - a22 * m[1][2]]]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

// opencv rounds coordinates to 1/32 pixel
pub fn warp_affine<const C: usize>(source: &[f32], width: usize, height: usize, m: &Matrix, region: Region) -> Vec<f32> {
    let inverse = invert_affine_transform(m);
    let mut output = vec![0f32; region.width * region.height * C];
    let pixel = |x: i64, y: i64, c: usize| {
        if x >= 0 && y >= 0 && x < width as i64 && y < height as i64 { source[(y as usize * width + x as usize) * C + c] } else { 0.0 }
    };
    output.par_chunks_mut(region.width * C).enumerate().for_each(|(row, line)| {
        let y = (row + region.y) as f64;
        let x0 = ((inverse[0][1] * y + inverse[0][2]) * 1024.0).round_ties_even() as i64 + 16;
        let y0 = ((inverse[1][1] * y + inverse[1][2]) * 1024.0).round_ties_even() as i64 + 16;
        for (column, value) in line.chunks_exact_mut(C).enumerate() {
            let x = (column + region.x) as f64;
            let sx = (x0 + (inverse[0][0] * x * 1024.0).round_ties_even() as i64) >> 5;
            let sy = (y0 + (inverse[1][0] * x * 1024.0).round_ties_even() as i64) >> 5;
            let (fx, fy) = ((sx & 31) as f32 / 32.0, (sy & 31) as f32 / 32.0);
            let (sx, sy) = (sx >> 5, sy >> 5);
            if sx < -1 || sy < -1 || sx >= width as i64 || sy >= height as i64 {
                continue;
            }
            for (c, value) in value.iter_mut().enumerate() {
                *value = (pixel(sx, sy, c) * (1.0 - fx) + pixel(sx + 1, sy, c) * fx) * (1.0 - fy)
                    + (pixel(sx, sy + 1, c) * (1.0 - fx) + pixel(sx + 1, sy + 1, c) * fx) * fy;
            }
        }
    });
    output
}

pub fn warp_frame(frame: &Frame, m: &Matrix, size: usize, border: [u8; 3]) -> Vec<u8> {
    let inverse = invert_affine_transform(m);
    let mut output = vec![0u8; size * size * 3];
    let (width, height) = (frame.width as i64, frame.height as i64);
    let pixel = |x: i64, y: i64, c: usize| {
        if x >= 0 && y >= 0 && x < width && y < height { frame.data[(y * width + x) as usize * 3 + c] as f32 } else { border[c] as f32 }
    };
    for (row, line) in output.chunks_exact_mut(size * 3).enumerate() {
        let y = row as f64;
        let x0 = ((inverse[0][1] * y + inverse[0][2]) * 1024.0).round_ties_even() as i64 + 16;
        let y0 = ((inverse[1][1] * y + inverse[1][2]) * 1024.0).round_ties_even() as i64 + 16;
        for (column, value) in line.chunks_exact_mut(3).enumerate() {
            let x = column as f64;
            let sx = (x0 + (inverse[0][0] * x * 1024.0).round_ties_even() as i64) >> 5;
            let sy = (y0 + (inverse[1][0] * x * 1024.0).round_ties_even() as i64) >> 5;
            let (fx, fy) = ((sx & 31) as f32 / 32.0, (sy & 31) as f32 / 32.0);
            let (sx, sy) = (sx >> 5, sy >> 5);
            for (c, value) in value.iter_mut().enumerate() {
                *value = ((pixel(sx, sy, c) * (1.0 - fx) + pixel(sx + 1, sy, c) * fx) * (1.0 - fy)
                    + (pixel(sx, sy + 1, c) * (1.0 - fx) + pixel(sx + 1, sy + 1, c) * fx) * fy
                    + 0.5) as u8;
            }
        }
    }
    output
}

pub fn resize(frame: &Frame, width: usize, height: usize) -> Frame {
    if (width, height) == (frame.width, frame.height) {
        return frame.clone();
    }
    let axis = |target: usize, source: usize| -> Vec<(usize, usize, f32)> {
        let scale = source as f64 / target as f64;
        (0..target)
            .map(|i| {
                let position = ((i as f64 + 0.5) * scale - 0.5) as f32;
                let floor = position.floor();
                if floor < 0.0 {
                    return (0, 0, 0.0);
                }
                let index = floor as usize;
                if index >= source - 1 { (source - 1, source - 1, 0.0) } else { (index, index + 1, position - floor) }
            })
            .collect()
    };
    let (columns, rows) = (axis(width, frame.width), axis(height, frame.height));
    let mut output = Frame::new(width, height);
    output.data.par_chunks_mut(width * 3).zip(rows.par_iter()).for_each(|(line, &(y0, y1, fy))| {
        let top = &frame.data[y0 * frame.width * 3..][..frame.width * 3];
        let bottom = &frame.data[y1 * frame.width * 3..][..frame.width * 3];
        for (value, &(x0, x1, fx)) in line.chunks_exact_mut(3).zip(&columns) {
            for c in 0..3 {
                let a = top[x0 * 3 + c] as f32 * (1.0 - fx) + top[x1 * 3 + c] as f32 * fx;
                let b = bottom[x0 * 3 + c] as f32 * (1.0 - fx) + bottom[x1 * 3 + c] as f32 * fx;
                value[c] = (a * (1.0 - fy) + b * fy + 0.5) as u8;
            }
        }
    });
    output
}

pub fn get_region(m: &Matrix, size: usize, frame: &Frame) -> Option<Region> {
    let size = size as f64;
    let corners = [[-1.0, -1.0], [size, -1.0], [-1.0, size], [size, size]].map(|[x, y]| m.map(|row| row[0] * x + row[1] * y + row[2]));
    let bounds = |axis: usize, limit: usize| {
        let low = corners.iter().map(|corner| corner[axis]).fold(f64::MAX, f64::min) - 4.0;
        let high = corners.iter().map(|corner| corner[axis]).fold(f64::MIN, f64::max) + 5.0;
        let low = low.floor().clamp(0.0, limit as f64) as usize;
        (low, high.ceil().clamp(low as f64, limit as f64) as usize - low)
    };
    let ((x, width), (y, height)) = (bounds(0, frame.width), bounds(1, frame.height));
    (width > 0 && height > 0).then_some(Region { x, y, width, height })
}

pub fn blend(frame: &mut Frame, image: &[f32], mask: &[f32], region: Region) {
    let Region { x, y, width, height } = region;
    let stride = frame.width * 3;
    frame.data.par_chunks_mut(stride).skip(y).take(height).enumerate().for_each(|(row, line)| {
        let line = &mut line[x * 3..][..width * 3];
        let (mask, image) = (&mask[row * width..][..width], &image[row * width * 3..][..width * 3]);
        for ((pixel, image), mask) in line.chunks_exact_mut(3).zip(image.chunks_exact(3)).zip(mask) {
            for c in 0..3 {
                pixel[c] = (mask * image[c].round() + (1.0 - mask) * pixel[c] as f32) as u8;
            }
        }
    });
}

fn transpose(source: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut output = vec![0f32; source.len()];
    output.par_chunks_mut(height).enumerate().for_each(|(x, line)| {
        for (y, value) in line.iter_mut().enumerate() {
            *value = source[y * width + x];
        }
    });
    output
}

pub fn erode(source: &[f32], width: usize, height: usize, k: usize) -> Vec<f32> {
    let rows = |source: &[f32], width: usize| {
        let mut output = vec![0f32; source.len()];
        output.par_chunks_mut(width).zip(source.par_chunks(width)).for_each(|(line, source)| {
            let anchor = k / 2;
            let mut queue = std::collections::VecDeque::with_capacity(k + 1);
            let mut next = 0;
            for (x, value) in line.iter_mut().enumerate() {
                while next < (x + k - anchor).min(width) {
                    while queue.back().is_some_and(|&i: &usize| source[i] >= source[next]) {
                        queue.pop_back();
                    }
                    queue.push_back(next);
                    next += 1;
                }
                while queue.front().is_some_and(|&i| i + anchor < x) {
                    queue.pop_front();
                }
                *value = source[queue[0]];
            }
        });
        output
    };
    let horizontal = transpose(&rows(source, width), width, height);
    transpose(&rows(&horizontal, height), height, width)
}

pub fn gaussian_blur(source: &[f32], width: usize, height: usize, size: usize) -> Vec<f32> {
    let sigma = 0.3 * ((size as f64 - 1.0) * 0.5 - 1.0) + 0.8;
    let radius = size / 2;
    let kernel: Vec<f64> = (0..size).map(|i| (-(i as f64 - radius as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = kernel.iter().sum();
    let kernel: Vec<f32> = kernel.iter().map(|value| (value / sum) as f32).collect();
    let rows = |source: &[f32], width: usize| {
        let mut output = vec![0f32; source.len()];
        output.par_chunks_mut(width).zip(source.par_chunks(width)).for_each(|(line, source)| {
            let reflect = |i: i64| {
                let last = width as i64 - 1;
                if last == 0 {
                    return 0;
                }
                let i = i.rem_euclid(2 * last);
                (if i > last { 2 * last - i } else { i }) as usize
            };
            let padded: Vec<f32> = (0..(width + 2 * radius) as i64).map(|i| source[reflect(i - radius as i64)]).collect();
            for (weight, offset) in kernel.iter().zip(0..) {
                for (value, source) in line.iter_mut().zip(&padded[offset..]) {
                    *value += weight * source;
                }
            }
        });
        output
    };
    let horizontal = transpose(&rows(source, width), width, height);
    transpose(&rows(&horizontal, height), height, width)
}
