use std::fs;
use std::path::PathBuf;

use crate::globals;
use crate::processors::frame::face_enhancer::FACE_ENHANCER_MODELS;
use crate::processors::frame::face_swapper::FACE_SWAPPER_MODELS;

fn get_settings_path() -> Option<PathBuf> {
    let directory_path = std::env::var_os("APPDATA").or_else(|| std::env::var_os("XDG_CONFIG_HOME"))?;
    Some(PathBuf::from(directory_path).join("roop").join("settings.txt"))
}

pub fn get_settings() -> String {
    let globals = globals::get();
    let enhance_face = globals.frame_processors.iter().any(|frame_processor| frame_processor == "face_enhancer");
    let restore_expression = globals.frame_processors.iter().any(|frame_processor| frame_processor == "expression_restorer");
    format!(
        "keep_fps={}\nkeep_frames={}\nskip_audio={}\nmany_faces={}\nmask_occlusions={}\nkeep_texture={}\nrestore_expression={}\nenhance_face={}\nface_swapper_model={}\nface_enhancer_model={}\nface_enhancer_weight={:.2}\n",
        globals.keep_fps, globals.keep_frames, globals.skip_audio, globals.many_faces, globals.mask_occlusions, globals.keep_texture, restore_expression, enhance_face, globals.face_swapper_model, globals.face_enhancer_model, globals.face_enhancer_weight
    )
}

pub fn load_settings() {
    let Some(settings) = get_settings_path().and_then(|settings_path| fs::read_to_string(settings_path).ok()) else { return };
    let mut globals = globals::set();
    for (name, value) in settings.lines().filter_map(|line| line.split_once('=')) {
        let enabled = value == "true";
        match name {
            "keep_fps" => globals.keep_fps = enabled,
            "keep_frames" => globals.keep_frames = enabled,
            "skip_audio" => globals.skip_audio = enabled,
            "many_faces" => globals.many_faces = enabled,
            "mask_occlusions" => globals.mask_occlusions = enabled,
            "keep_texture" => globals.keep_texture = enabled,
            "restore_expression" if enabled => globals.frame_processors = vec!["face_swapper".into(), "expression_restorer".into()],
            "enhance_face" if enabled => globals.frame_processors.push("face_enhancer".into()),
            "face_swapper_model" if FACE_SWAPPER_MODELS.contains(&value) => globals.face_swapper_model = value.into(),
            "face_enhancer_model" if FACE_ENHANCER_MODELS.contains(&value) => globals.face_enhancer_model = value.into(),
            "face_enhancer_weight" => {
                if let Some(weight) = value.parse::<f64>().ok().filter(|weight| (0.0..=1.0).contains(weight)) {
                    globals.face_enhancer_weight = weight;
                }
            }
            _ => {}
        }
    }
}

pub fn save_settings(settings: &str) {
    if let Some(settings_path) = get_settings_path() {
        let _ = settings_path.parent().map(fs::create_dir_all);
        let _ = fs::write(settings_path, settings);
    }
}
