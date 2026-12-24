use std::sync::{LazyLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

#[derive(Clone, Debug, Default)]
pub struct Globals {
    pub source_paths: Vec<String>,
    pub target_path: Option<String>,
    pub output_path: Option<String>,
    pub headless: bool,
    pub frame_processors: Vec<String>,
    pub face_swapper_model: String,
    pub face_enhancer_model: String,
    pub face_enhancer_weight: f64,
    pub keep_fps: bool,
    pub keep_frames: bool,
    pub skip_audio: bool,
    pub many_faces: bool,
    pub mask_occlusions: bool,
    pub keep_texture: bool,
    pub reference_face_position: i32,
    pub reference_frame_number: usize,
    pub similar_face_distance: f32,
    pub temp_frame_format: String,
    pub temp_frame_quality: u32,
    pub output_video_encoder: String,
    pub output_video_quality: u32,
    pub max_memory: Option<usize>,
    pub execution_providers: Vec<String>,
    pub execution_threads: usize,
    pub log_level: String,
}

static GLOBALS: LazyLock<RwLock<Globals>> = LazyLock::new(|| RwLock::new(Globals { log_level: "error".into(), ..Default::default() }));

pub fn get() -> RwLockReadGuard<'static, Globals> {
    GLOBALS.read().unwrap()
}

pub fn set() -> RwLockWriteGuard<'static, Globals> {
    GLOBALS.write().unwrap()
}
