use anyhow::{Context, Result, bail};
use clap::Parser;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::capturer::{Capture, get_video_frame_total};
use crate::face_analyser::{self, get_one_face};
use crate::face_reference::{find_face_reference, get_face_reference, set_face_reference};
use crate::face_source::get_source_face;
use crate::face_texture::restore_texture;
use crate::face_tracker::FaceTracker;
use crate::globals;
use crate::metadata;
use crate::predictor::{self, predict_frame, predict_image};
use crate::processors::frame::core::{Progress, get_frame_processors_modules, multi_process_frame};
use crate::processors::frame::face_enhancer::FACE_ENHANCER_MODELS;
use crate::processors::frame::face_swapper::FACE_SWAPPER_MODELS;
use crate::ui;
use crate::utilities::*;

pub static CANCEL: AtomicBool = AtomicBool::new(false);
const PREDICT_INTERVAL: usize = 100;

#[derive(Parser)]
#[command(name = metadata::NAME, version = metadata::VERSION, disable_version_flag = true)]
struct Args {
    #[arg(help = "select source images or a video", short, long = "source", num_args = 1..)]
    source_path: Vec<String>,
    #[arg(help = "select an target image or video", short, long = "target")]
    target_path: Option<String>,
    #[arg(help = "select output file or directory", short, long = "output")]
    output_path: Option<String>,
    #[arg(help = "frame processors (choices: face_swapper, expression_restorer, face_enhancer, ...)", long, num_args = 1.., default_value = "face_swapper")]
    frame_processor: Vec<String>,
    #[arg(help = "model used by the face swapper", long, default_value = "inswapper_128", value_parser = FACE_SWAPPER_MODELS)]
    face_swapper_model: String,
    #[arg(help = "model used by the face enhancer", long, default_value = "gfpgan_1.4", value_parser = FACE_ENHANCER_MODELS)]
    face_enhancer_model: String,
    #[arg(help = "fidelity of the codeformer model, lower values change more", long, default_value_t = 0.5, value_name = "0-1")]
    face_enhancer_weight: f64,
    #[arg(help = "keep target fps", long)]
    keep_fps: bool,
    #[arg(help = "keep temporary frames", long)]
    keep_frames: bool,
    #[arg(help = "skip target audio", long)]
    skip_audio: bool,
    #[arg(help = "process every face", long)]
    many_faces: bool,
    #[arg(help = "keep objects in front of the face", long)]
    mask_occlusions: bool,
    #[arg(help = "keep pores and grain of the original skin", long)]
    keep_texture: bool,
    #[arg(help = "position of the reference face", long, default_value_t = 0, allow_negative_numbers = true)]
    reference_face_position: i32,
    #[arg(help = "number of the reference frame", long, default_value_t = 0)]
    reference_frame_number: usize,
    #[arg(help = "face distance used for recognition", long, default_value_t = 0.85)]
    similar_face_distance: f32,
    #[arg(help = "image format used for kept frames", long, default_value = "png", value_parser = ["jpg", "png"])]
    temp_frame_format: String,
    #[arg(help = "accepted for compatibility, frames are no longer compressed", long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=100), value_name = "0-100")]
    temp_frame_quality: u32,
    #[arg(help = "encoder used for the output video [default: h264_nvenc if available, otherwise libx264]", long, value_parser = ["libx264", "libx265", "libvpx-vp9", "h264_nvenc", "hevc_nvenc"])]
    output_video_encoder: Option<String>,
    #[arg(help = "quality used for the output video", long, default_value_t = 35, value_parser = clap::value_parser!(u32).range(0..=100), value_name = "0-100")]
    output_video_quality: u32,
    #[arg(help = "maximum amount of RAM in GB", long)]
    max_memory: Option<usize>,
    #[arg(help = "available execution provider", long, num_args = 1.., default_value = "dml", value_parser = ["dml", "cpu"])]
    execution_provider: Vec<String>,
    #[arg(help = "number of execution threads", long, default_value_t = suggest_execution_threads())]
    execution_threads: usize,
    #[arg(help = "show program's version number and exit", short, long, action = clap::ArgAction::Version)]
    version: (),
}

fn parse_args() {
    let args = Args::parse();
    let output_path = normalize_output_path(args.source_path.first().map(String::as_str), args.target_path.as_deref(), args.output_path.as_deref());
    let mut globals = globals::set();
    globals.headless = !args.source_path.is_empty() && args.target_path.is_some() && output_path.is_some();
    globals.source_paths = args.source_path;
    globals.target_path = args.target_path;
    globals.output_path = output_path;
    globals.frame_processors = args.frame_processor;
    globals.face_swapper_model = args.face_swapper_model;
    globals.face_enhancer_model = args.face_enhancer_model;
    globals.face_enhancer_weight = args.face_enhancer_weight.clamp(0.0, 1.0);
    globals.keep_fps = args.keep_fps;
    globals.keep_frames = args.keep_frames;
    globals.skip_audio = args.skip_audio;
    globals.many_faces = args.many_faces;
    globals.mask_occlusions = args.mask_occlusions;
    globals.keep_texture = args.keep_texture;
    globals.reference_face_position = args.reference_face_position;
    globals.reference_frame_number = args.reference_frame_number;
    globals.similar_face_distance = args.similar_face_distance;
    globals.temp_frame_format = args.temp_frame_format;
    globals.temp_frame_quality = args.temp_frame_quality;
    globals.output_video_encoder = args.output_video_encoder.unwrap_or_default();
    globals.output_video_quality = args.output_video_quality;
    globals.max_memory = args.max_memory;
    globals.execution_providers = args.execution_provider;
    globals.execution_threads = args.execution_threads;
}

fn suggest_execution_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8))
}

fn suggest_output_video_encoder() -> String {
    if has_video_encoder("h264_nvenc") { "h264_nvenc".into() } else { "libx264".into() }
}

fn limit_resources() {
    // limit memory usage
    #[cfg(windows)]
    if let Some(max_memory) = globals::get().max_memory {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessWorkingSetSize(process: isize, minimum: usize, maximum: usize) -> i32;
        }
        let memory = max_memory * 1024 * 1024 * 1024;
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), memory, memory) };
    }
}

fn pre_check() -> bool {
    for program in ["ffmpeg", "ffprobe"] {
        if create_command(program).arg("-version").output().is_err() {
            update_status(&format!("{program} is not installed."), "ROOP.CORE");
            return false;
        }
    }
    if let Err(error) = predictor::pre_check().and_then(|_| face_analyser::pre_check()) {
        update_status(&format!("{error:#}"), "ROOP.CORE");
        return false;
    }
    true
}

pub fn update_status(message: &str, scope: &str) {
    println!("[{scope}] {message}");
    if !globals::get().headless {
        ui::update_status(message);
    }
}

fn update_progress(progress: Progress) {
    static LAST: AtomicUsize = AtomicUsize::new(0);
    ui::update_progress(Some(progress));
    let percent = progress.current * 100 / progress.total.max(1);
    if LAST.swap(percent, Ordering::Relaxed) != percent {
        println!("Processing: {percent}% | {}/{} [{:.2}frame/s]", progress.current, progress.total, progress.rate);
    }
}

pub fn start() -> bool {
    CANCEL.store(false, Ordering::Relaxed);
    let result = process();
    ui::update_progress(None);
    // clean temp
    if let Some(target_path) = globals::get().target_path.clone() {
        clean_temp(&target_path);
    }
    match result {
        Ok(done) => done,
        Err(error) => {
            update_status(&format!("{error:#}"), "ROOP.CORE");
            false
        }
    }
}

fn process() -> Result<bool> {
    let globals = globals::get().clone();
    let frame_processors = get_frame_processors_modules(&globals.frame_processors)?;
    for frame_processor in &frame_processors {
        frame_processor.pre_check()?;
        if !frame_processor.pre_start()? {
            return Ok(false);
        }
    }
    let target_path = globals.target_path.context("Select an image or video for target path.")?;
    let output_path = globals.output_path.context("Select an output path.")?;
    let source_face = get_source_face(&globals.source_paths)?.context("No face in source path detected.")?;
    // process image to image
    if is_image(&target_path) {
        if predict_image(&target_path)? {
            bail!("Target is not allowed: inappropriate content detected.");
        }
        let mut temp_frame = read_image(&target_path)?;
        let reference_face = if globals.many_faces { None } else { get_one_face(&temp_frame, globals.reference_face_position)? };
        temp_frame.keep_original();
        // process frame
        for frame_processor in &frame_processors {
            update_status("Progressing...", frame_processor.name());
            frame_processor.process_frame(&source_face, reference_face.as_ref(), &mut temp_frame)?;
            frame_processor.post_process();
        }
        if globals.keep_texture {
            restore_texture(&mut temp_frame);
        }
        write_image(&output_path, &temp_frame)?;
        // validate image
        if !is_image(&output_path) {
            bail!("Processing to image failed!");
        }
        update_status("Processing to image succeed!", "ROOP.CORE");
        return Ok(true);
    }
    // process image to videos
    let target_fps = detect_fps(&target_path);
    let fps = if globals.keep_fps { target_fps } else { 30.0 };
    let filter = format!("fps={fps}");
    if !globals.many_faces && get_face_reference().is_none() {
        let seek = globals.reference_frame_number as f64 / fps;
        let reference_frame = Capture::new(&target_path, seek, Some(&filter))?.read()?.context("Reference frame not found.")?;
        let mut reference_face = get_one_face(&reference_frame, globals.reference_face_position)?;
        if reference_face.is_none() {
            update_status("Searching for a face...", "ROOP.CORE");
            reference_face = find_face_reference(&target_path, seek, globals.reference_face_position, || CANCEL.load(Ordering::Relaxed))?;
        }
        if CANCEL.load(Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        set_face_reference(reference_face);
    }
    let reference_face = get_face_reference();
    if !globals.many_faces && reference_face.is_none() {
        bail!("No face in target path detected.");
    }
    update_status("Creating temporary resources...", "ROOP.CORE");
    create_temp(&target_path)?;
    // extract frames
    update_status(&format!("Processing video with {fps:.2} FPS..."), "ROOP.CORE");
    let mut capture = Capture::new(&target_path, 0.0, Some(&filter))?;
    let total = (get_video_frame_total(&target_path) as f64 / target_fps * fps).round() as usize;
    let temp_directory_path = get_temp_directory_path(&target_path);
    // process frame
    let face_tracker = FaceTracker::default();
    let mut video = None;
    let frames = multi_process_frame(
        globals.execution_threads,
        total,
        &CANCEL,
        || capture.read(),
        |index, mut temp_frame, stop| {
            if let Some(reference_face) = &reference_face
                && !globals.many_faces
            {
                temp_frame.target_face = face_tracker.track_face(index, &temp_frame, reference_face, stop)?.into();
            }
            if index % PREDICT_INTERVAL == 0 && predict_frame(&temp_frame)? {
                bail!("Target is not allowed: inappropriate content detected.");
            }
            temp_frame.keep_original();
            for frame_processor in &frame_processors {
                frame_processor.process_frame(&source_face, reference_face.as_ref(), &mut temp_frame)?;
            }
            if globals.keep_texture {
                restore_texture(&mut temp_frame);
            }
            if globals.keep_frames {
                let temp_frame_path = temp_directory_path.join(format!("{:04}.{}", index + 1, globals.temp_frame_format));
                write_image(&temp_frame_path.to_string_lossy(), &temp_frame)?;
            }
            Ok(temp_frame)
        },
        |_, temp_frame| {
            // create video
            if video.is_none() {
                video = Some(create_video(&target_path, fps, temp_frame.width, temp_frame.height)?);
            }
            video.as_mut().unwrap().write(&temp_frame)
        },
        update_progress,
    )?;
    if frames == 0 {
        bail!("Frames not found...");
    }
    video.context("Frames not found...")?.finish()?;
    for frame_processor in &frame_processors {
        frame_processor.post_process();
    }
    // handle audio
    if globals.skip_audio {
        move_temp(&target_path, &output_path)?;
        update_status("Skipping audio...", "ROOP.CORE");
    } else {
        if globals.keep_fps || (target_fps - fps).abs() < 0.01 {
            update_status("Restoring audio...", "ROOP.CORE");
        } else {
            update_status("Restoring audio might cause issues as fps are not kept...", "ROOP.CORE");
        }
        restore_audio(&target_path, &output_path)?;
    }
    // validate video
    if !is_video(&output_path) {
        bail!("Processing to video failed!");
    }
    update_status("Processing to video succeed!", "ROOP.CORE");
    Ok(true)
}

pub fn run() {
    parse_args();
    if !pre_check() {
        std::process::exit(1);
    }
    let frame_processors = globals::get().frame_processors.clone();
    let checked = get_frame_processors_modules(&frame_processors).and_then(|modules| modules.iter().try_for_each(|module| module.pre_check()));
    if let Err(error) = checked {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
    limit_resources();
    if globals::get().output_video_encoder.is_empty() {
        let output_video_encoder = suggest_output_video_encoder();
        globals::set().output_video_encoder = output_video_encoder;
    }
    if globals::get().headless {
        std::process::exit(if start() { 0 } else { 1 });
    }
    if let Err(error) = ui::init() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
