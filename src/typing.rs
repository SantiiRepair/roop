use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
    pub faces: OnceLock<Vec<Face>>,
}

impl Frame {
    pub fn new(width: usize, height: usize) -> Self {
        Self::from_data(width, height, vec![0; width * height * 3])
    }

    pub fn from_data(width: usize, height: usize, data: Vec<u8>) -> Self {
        Self { width, height, data, faces: OnceLock::new() }
    }
}

#[derive(Clone, Debug)]
pub struct Face {
    pub bbox: [f32; 4],
    pub kps: [[f32; 2]; 5],
    pub det_score: f32,
    pub normed_embedding: Option<Vec<f32>>,
}
