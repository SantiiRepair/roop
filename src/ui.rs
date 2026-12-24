use anyhow::{Context as _, Result, bail};
use eframe::egui::{self, Align2, Color32, FontId, Key, Pos2, Rect, Sense, TextureHandle, Ui, Vec2, ViewportBuilder, ViewportId};
use image::{RgbImage, imageops::FilterType};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};

use crate::capturer::{get_video_frame, get_video_frame_total};
use crate::core::{CANCEL, start};
use crate::face_analyser::get_one_face;
use crate::face_reference::{clear_face_reference, find_face_reference, get_face_reference, set_face_reference};
use crate::face_source::get_source_face;
use crate::face_texture::restore_texture;
use crate::globals;
use crate::metadata;
use crate::predictor::{clear_predictor, predict_frame};
use crate::processors::frame::core::{Progress, get_frame_processors_modules};
use crate::processors::frame::face_enhancer::FACE_ENHANCER_MODELS;
use crate::processors::frame::face_swapper::FACE_SWAPPER_MODELS;
use crate::settings::{get_settings, load_settings, save_settings};
use crate::typing::Frame;
use crate::utilities::{detect_fps, is_image, is_video, read_image};

const ROOT_HEIGHT: f32 = 700.0;
const ROOT_WIDTH: f32 = 600.0;

const PREVIEW_MAX_HEIGHT: u32 = 700;
const PREVIEW_MAX_WIDTH: u32 = 1200;

static ROOT: OnceLock<egui::Context> = OnceLock::new();
static STATUS: Mutex<String> = Mutex::new(String::new());
static PROGRESS: Mutex<Option<Progress>> = Mutex::new(None);
static PROCESSING: AtomicBool = AtomicBool::new(false);

enum Event {
    Source(Vec<String>, Option<RgbImage>),
    Target(String, Option<RgbImage>, usize),
    Preview(Result<(RgbImage, RgbImage)>),
}

struct Theme {
    window: Color32,
    drop_area: Color32,
    button: Color32,
    button_hover: Color32,
    button_text: Color32,
    text: Color32,
    switch: Color32,
    switch_button: Color32,
    donate: Color32,
}

fn get_theme(ui: &Ui) -> Theme {
    let blue = |r, g, b| Color32::from_rgb(r, g, b);
    if ui.visuals().dark_mode {
        Theme {
            window: Color32::from_gray(26),
            drop_area: Color32::from_gray(33),
            button: blue(0x1f, 0x53, 0x8d),
            button_hover: blue(0x14, 0x37, 0x5e),
            button_text: blue(0xdc, 0xe4, 0xee),
            text: Color32::from_gray(214),
            switch: blue(0x4a, 0x4d, 0x50),
            switch_button: blue(0xd5, 0xd9, 0xde),
            donate: Color32::from_gray(153),
        }
    } else {
        Theme {
            window: Color32::from_gray(242),
            drop_area: Color32::from_gray(229),
            button: blue(0x3a, 0x7e, 0xbf),
            button_hover: blue(0x32, 0x58, 0x82),
            button_text: blue(0xdc, 0xe4, 0xee),
            text: Color32::from_gray(36),
            switch: blue(0x93, 0x9b, 0xa2),
            switch_button: Color32::from_gray(92),
            donate: blue(0x3a, 0x7e, 0xbf),
        }
    }
}

struct Root {
    sender: mpsc::Sender<Event>,
    receiver: mpsc::Receiver<Event>,
    source_label: Option<TextureHandle>,
    target_label: Option<TextureHandle>,
    preview: bool,
    preview_label: Option<(TextureHandle, TextureHandle)>,
    preview_slider: usize,
    preview_busy: bool,
    preview_pending: bool,
    preview_original: bool,
    video_frame_total: usize,
    settings: String,
}

pub fn init() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default().with_inner_size([ROOT_WIDTH, ROOT_HEIGHT]).with_min_inner_size([ROOT_WIDTH, ROOT_HEIGHT]),
        ..Default::default()
    };
    hide_console();
    let title = format!("{} {}", metadata::NAME, metadata::VERSION);
    eframe::run_native(&title, options, Box::new(|context| Ok(Box::new(create_root(&context.egui_ctx)))))
}

fn create_root(context: &egui::Context) -> Root {
    let _ = ROOT.set(context.clone());
    context.set_theme(egui::ThemePreference::System);
    if let Ok(font) = std::fs::read("C:/Windows/Fonts/corbel.ttf") {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert("Corbel".into(), std::sync::Arc::new(egui::FontData::from_owned(font).tweak(egui::FontTweak { y_offset_factor: 0.12, ..Default::default() })));
        fonts.families.get_mut(&egui::FontFamily::Proportional).unwrap().insert(0, "Corbel".into());
        context.set_fonts(fonts);
    }
    // arguments have priority over the last settings
    if std::env::args().len() == 1 {
        load_settings();
    }
    let (sender, receiver) = mpsc::channel();
    let mut root = Root {
        sender,
        receiver,
        source_label: None,
        target_label: None,
        preview: false,
        preview_label: None,
        preview_slider: 0,
        preview_busy: false,
        preview_pending: false,
        preview_original: false,
        video_frame_total: 0,
        settings: get_settings(),
    };
    let (source_paths, target_path) = {
        let globals = globals::get();
        (globals.source_paths.clone(), globals.target_path.clone())
    };
    if !source_paths.is_empty() {
        root.select_source_paths(source_paths);
    }
    if let Some(target_path) = target_path {
        root.select_target_path(target_path);
    }
    root
}

// only when the console was opened by a double click
fn hide_console() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetConsoleProcessList(processes: *mut u32, count: u32) -> u32;
        }
        #[link(name = "user32")]
        unsafe extern "system" {
            fn ShowWindow(window: isize, command: i32) -> i32;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetConsoleWindow() -> isize;
        }
        let mut processes = [0u32; 2];
        unsafe {
            if GetConsoleProcessList(processes.as_mut_ptr(), 2) == 1 {
                ShowWindow(GetConsoleWindow(), 0);
            }
        }
    }
}

fn request_repaint() {
    if let Some(root) = ROOT.get() {
        root.request_repaint();
        root.request_repaint_of(ViewportId::from_hash_of("preview"));
    }
}

pub fn update_status(text: &str) {
    *STATUS.lock().unwrap() = text.to_string();
    request_repaint();
}

pub fn update_progress(progress: Option<Progress>) {
    *PROGRESS.lock().unwrap() = progress;
    request_repaint();
}

fn to_image(frame: Frame) -> Result<RgbImage> {
    RgbImage::from_raw(frame.width as u32, frame.height as u32, frame.data).context("invalid frame")
}

fn fit(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let scale = (width as f32 / image.width() as f32).max(height as f32 / image.height() as f32);
    let (crop_width, crop_height) = (((width as f32 / scale) as u32).max(1), ((height as f32 / scale) as u32).max(1));
    let (x, y) = ((image.width().saturating_sub(crop_width)) / 2, (image.height().saturating_sub(crop_height)) / 2);
    image::imageops::resize(&*image::imageops::crop_imm(image, x, y, crop_width, crop_height), width, height, FilterType::Lanczos3)
}

fn contain(image: RgbImage, width: u32, height: u32) -> RgbImage {
    let scale = (width as f32 / image.width() as f32).min(height as f32 / image.height() as f32);
    if scale >= 1.0 {
        return image;
    }
    let (width, height) = ((image.width() as f32 * scale) as u32, (image.height() as f32 * scale) as u32);
    image::imageops::resize(&image, width.max(1), height.max(1), FilterType::Triangle)
}

fn render_image_preview(image_path: &str) -> Result<RgbImage> {
    Ok(fit(&to_image(read_image(image_path)?)?, 360, 350))
}

fn render_video_preview(video_path: &str) -> Result<RgbImage> {
    Ok(fit(&to_image(get_video_frame(video_path, 0)?.context("Frames not found...")?)?, 360, 350))
}

fn load_texture(context: &egui::Context, name: &str, image: &RgbImage) -> TextureHandle {
    let image = egui::ColorImage::from_rgb([image.width() as usize, image.height() as usize], image.as_raw());
    context.load_texture(name, image, egui::TextureOptions::LINEAR)
}

fn render_preview(frame_number: usize) -> Result<(RgbImage, RgbImage)> {
    let globals = globals::get().clone();
    let Some(target_path) = globals.target_path else { bail!("Select a face and a target.") };
    let mut temp_frame = get_video_frame(&target_path, frame_number)?.context("Frames not found...")?;
    let original = temp_frame.clone();
    temp_frame.keep_original();
    if predict_frame(&temp_frame)? {
        bail!("Target is not allowed: inappropriate content detected.");
    }
    let source_face = get_source_face(&globals.source_paths)?.context("No face in source path detected.")?;
    if !globals.many_faces && get_face_reference().is_none() {
        let reference_frame = get_video_frame(&target_path, globals.reference_frame_number)?.context("Reference frame not found.")?;
        let mut reference_face = get_one_face(&reference_frame, globals.reference_face_position)?;
        if reference_face.is_none() && is_video(&target_path) {
            let seek = globals.reference_frame_number as f64 / detect_fps(&target_path);
            reference_face = find_face_reference(&target_path, seek, globals.reference_face_position, || false)?;
        }
        set_face_reference(reference_face);
    }
    let reference_face = get_face_reference();
    for frame_processor in get_frame_processors_modules(&globals.frame_processors)? {
        frame_processor.pre_check()?;
        frame_processor.process_frame(&source_face, reference_face.as_ref(), &mut temp_frame)?;
    }
    if globals.keep_texture {
        restore_texture(&mut temp_frame);
    }
    let render = |frame| Ok::<_, anyhow::Error>(contain(to_image(frame)?, PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT));
    Ok((render(original)?, render(temp_frame)?))
}

fn recent_directory(path: &Option<String>) -> Option<String> {
    Some(Path::new(path.as_ref()?).parent()?.to_string_lossy().into_owned())
}

fn create_dialog(title: &str, path: Option<String>) -> rfd::FileDialog {
    let mut dialog = rfd::FileDialog::new().set_title(title).add_filter("media", &[&IMAGE_EXTENSIONS[..], &VIDEO_EXTENSIONS].concat());
    if let Some(directory) = recent_directory(&path) {
        dialog = dialog.set_directory(directory);
    }
    dialog
}

const IMAGE_EXTENSIONS: [&str; 5] = ["png", "jpg", "jpeg", "webp", "bmp"];
const VIDEO_EXTENSIONS: [&str; 7] = ["mp4", "mov", "mkv", "avi", "webm", "m4v", "wmv"];

impl Root {
    fn send(&self, task: impl FnOnce() -> Event + Send + 'static) {
        let sender = self.sender.clone();
        std::thread::spawn(move || {
            let _ = sender.send(task());
            request_repaint();
        });
    }

    fn select_source_paths(&mut self, mut source_paths: Vec<String>) {
        self.preview = false;
        self.send(move || {
            source_paths.retain(|source_path| is_image(source_path) || is_video(source_path));
            let image = source_paths.first().and_then(|source_path| if is_image(source_path) { render_image_preview(source_path) } else { render_video_preview(source_path) }.ok());
            Event::Source(source_paths, image)
        });
    }

    fn select_target_path(&mut self, target_path: String) {
        self.preview = false;
        clear_face_reference();
        self.send(move || {
            if is_image(&target_path) {
                let image = render_image_preview(&target_path).ok();
                Event::Target(target_path, image, 0)
            } else if is_video(&target_path) {
                let (image, video_frame_total) = (render_video_preview(&target_path).ok(), get_video_frame_total(&target_path));
                Event::Target(target_path, image, video_frame_total)
            } else {
                Event::Target(target_path, None, 0)
            }
        });
    }

    fn select_output_path(&mut self) {
        let (target_path, output_path) = {
            let globals = globals::get();
            (globals.target_path.clone().unwrap_or_default(), globals.output_path.clone())
        };
        let mut dialog = rfd::FileDialog::new();
        if let Some(directory) = recent_directory(&output_path) {
            dialog = dialog.set_directory(directory);
        }
        let output_path = if is_image(&target_path) {
            dialog.set_title("save image output file").set_file_name("output.png").add_filter("image", &["png", "jpg", "webp"]).save_file()
        } else if is_video(&target_path) {
            dialog.set_title("save video output file").set_file_name("output.mp4").add_filter("video", &["mp4", "mkv", "mov"]).save_file()
        } else {
            update_status("Select an image or video for target path.");
            None
        };
        if let Some(output_path) = output_path {
            globals::set().output_path = Some(output_path.to_string_lossy().into_owned());
            self.preview = false;
            PROCESSING.store(true, Ordering::Relaxed);
            std::thread::spawn(|| {
                start();
                PROCESSING.store(false, Ordering::Relaxed);
                request_repaint();
            });
        }
    }

    fn receive(&mut self, context: &egui::Context) {
        while let Ok(event) = self.receiver.try_recv() {
            match event {
                Event::Source(source_paths, image) => {
                    if source_paths.len() > 1 {
                        update_status(&format!("{} source files selected.", source_paths.len()));
                    }
                    globals::set().source_paths = if image.is_some() { source_paths } else { Vec::new() };
                    self.source_label = image.map(|image| load_texture(context, "source", &image));
                }
                Event::Target(target_path, image, video_frame_total) => {
                    {
                        let mut globals = globals::set();
                        globals.target_path = image.is_some().then_some(target_path);
                        globals.reference_frame_number = globals.reference_frame_number.min(video_frame_total);
                    }
                    self.target_label = image.map(|image| load_texture(context, "target", &image));
                    self.video_frame_total = video_frame_total;
                }
                Event::Preview(result) => {
                    self.preview_busy = false;
                    match result {
                        Ok((original, image)) => self.preview_label = Some((load_texture(context, "original", &original), load_texture(context, "preview", &image))),
                        Err(error) => {
                            self.preview = false;
                            self.preview_pending = false;
                            update_status(&format!("{error:#}"));
                        }
                    }
                    if std::mem::take(&mut self.preview_pending) && self.preview {
                        self.update_preview();
                    }
                }
            }
        }
    }

    fn toggle_preview(&mut self) {
        if self.preview {
            self.preview = false;
            clear_predictor();
            return;
        }
        let ready = {
            let globals = globals::get();
            self.preview_slider = globals.reference_frame_number;
            !globals.source_paths.is_empty() && globals.target_path.is_some()
        };
        if ready {
            self.preview = true;
            self.preview_label = None;
            self.update_preview();
        } else {
            update_status("Select a face and a target.");
        }
    }

    fn update_preview(&mut self) {
        if self.preview_busy {
            self.preview_pending = true;
            return;
        }
        self.preview_busy = true;
        let frame_number = self.preview_slider;
        self.send(move || Event::Preview(render_preview(frame_number)));
    }

    fn update_face_reference(&mut self, steps: i32) {
        clear_face_reference();
        {
            let mut globals = globals::set();
            globals.reference_face_position += steps;
            globals.reference_frame_number = self.preview_slider;
        }
        self.update_preview();
    }

    fn update_frame(&mut self, steps: i64) {
        self.preview_slider = (self.preview_slider as i64 + steps).clamp(0, self.video_frame_total as i64) as usize;
        self.update_preview();
    }

    fn create_preview(&mut self, context: &egui::Context) {
        let title = if self.video_frame_total > 0 { "Preview [ ↕ Reference face ] [ ↔ Frame number ]" } else { "Preview [ ↕ Reference face ]" };
        let size = self.preview_label.as_ref().map_or(Vec2::new(480.0, 270.0), |(_, image)| image.size_vec2());
        let slider_height = if self.video_frame_total > 0 { 60.0 } else { 30.0 };
        let builder = ViewportBuilder::default().with_title(title).with_inner_size(size + Vec2::new(0.0, slider_height)).with_resizable(false);
        context.show_viewport_immediate(ViewportId::from_hash_of("preview"), builder, |ui, _| {
            let theme = get_theme(ui);
            let rect = ui.max_rect();
            ui.painter().rect_filled(rect, 0.0, theme.window);
            let image_rect = Rect::from_min_size(rect.min, size);
            match &self.preview_label {
                Some((original, image)) => {
                    let texture = if self.preview_original { original } else { image };
                    ui.painter().image(texture.id(), image_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                }
                None => {
                    ui.put(image_rect, egui::Spinner::new().size(32.0));
                }
            }
            let mut controls = Rect::from_min_size(image_rect.left_bottom(), Vec2::new(size.x, 30.0)).shrink2(Vec2::new(10.0, 4.0));
            if self.video_frame_total > 0 {
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(controls));
                child.spacing_mut().slider_width = controls.width() - 70.0;
                let slider = child.add(egui::Slider::new(&mut self.preview_slider, 0..=self.video_frame_total));
                if slider.changed() {
                    self.update_preview();
                }
                controls = controls.translate(Vec2::new(0.0, 30.0));
            }
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(controls).layout(egui::Layout::left_to_right(egui::Align::Center)));
            self.preview_original = child.button("Hold to compare").is_pointer_button_down_on();
            if self.preview_busy {
                child.spinner();
            }
            let pressed = |key| ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, key));
            let (up, down, right, left) = (pressed(Key::ArrowUp), pressed(Key::ArrowDown), pressed(Key::ArrowRight), pressed(Key::ArrowLeft));
            if up {
                self.update_face_reference(1);
            }
            if down {
                self.update_face_reference(-1);
            }
            if self.video_frame_total > 0 && (right || left) {
                let steps = (self.video_frame_total as i64 / 20).max(1);
                self.update_frame(if right { steps } else { -steps });
            }
            if ui.input(|input| input.viewport().close_requested()) {
                self.preview = false;
            }
        });
    }

    fn drop_files(&mut self, ui: &Ui, area: Rect) {
        let mut paths: Vec<String> = ui.input(|input| input.raw.dropped_files.iter().filter_map(|file| Some(file.path.as_ref()?.to_string_lossy().into_owned())).collect());
        if paths.is_empty() {
            return;
        }
        if get_cursor_position(ui).is_some_and(|position| position.x < area.center().x) {
            self.select_source_paths(paths);
        } else {
            self.select_target_path(paths.swap_remove(0));
        }
    }
}

// the pointer is not updated while a file is dragged
fn get_cursor_position(ui: &Ui) -> Option<Pos2> {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetCursorPos(point: *mut [i32; 2]) -> i32;
        }
        let mut point = [0i32; 2];
        let origin = ui.input(|input| input.viewport().inner_rect)?.min;
        if unsafe { GetCursorPos(&mut point) } != 0 {
            let scale = ui.pixels_per_point();
            return Some(Pos2::new(point[0] as f32 / scale - origin.x, point[1] as f32 / scale - origin.y));
        }
    }
    ui.input(|input| input.pointer.latest_pos())
}

fn place(area: Rect, x: f32, y: f32, width: f32, height: f32) -> Rect {
    Rect::from_min_size(area.min + Vec2::new(x, y) * area.size(), Vec2::new(width, height) * area.size())
}

fn button(ui: &mut Ui, theme: &Theme, rect: Rect, text: &str, enabled: bool) -> bool {
    let response = ui.allocate_rect(rect, if enabled { Sense::click() } else { Sense::hover() });
    let color = if enabled && response.hovered() { theme.button_hover } else { theme.button };
    let color = if enabled { color } else { color.gamma_multiply(0.5) };
    ui.painter().rect_filled(rect, 6.0, color);
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(14.0), theme.button_text);
    enabled && response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

fn switch(ui: &mut Ui, theme: &Theme, position: Pos2, text: &str, value: bool, enabled: bool) -> bool {
    let galley = ui.painter().layout_no_wrap(text.into(), FontId::proportional(14.0), theme.text);
    let rect = Rect::from_min_size(position, Vec2::new(44.0 + galley.size().x, 24.0));
    let response = ui.allocate_rect(rect, if enabled { Sense::click() } else { Sense::hover() });
    let progress = ui.ctx().animate_bool(response.id, value);
    let track = Rect::from_min_size(position + Vec2::new(0.0, 3.0), Vec2::new(36.0, 18.0));
    ui.painter().rect_filled(track, 9.0, if value { theme.button } else { theme.switch });
    ui.painter().circle_filled(Pos2::new(egui::lerp(track.left() + 9.0..=track.right() - 9.0, progress), track.center().y), 7.0, theme.switch_button);
    ui.painter().galley(Pos2::new(track.right() + 8.0, track.center().y - galley.size().y / 2.0), galley, theme.text);
    enabled && response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

fn combo(ui: &mut Ui, rect: Rect, id: &str, value: &mut String, names: &[&str], enabled: bool) -> bool {
    let mut changed = false;
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    child.add_enabled_ui(enabled, |ui| {
        egui::ComboBox::from_id_salt(id).width(rect.width()).selected_text(value.clone()).show_ui(ui, |ui| {
            for name in names {
                changed |= ui.selectable_value(value, name.to_string(), *name).changed();
            }
        });
    });
    changed
}

fn drop_area(ui: &mut Ui, theme: &Theme, rect: Rect, texture: &Option<TextureHandle>) {
    ui.painter().rect_filled(rect, 0.0, theme.drop_area);
    if let Some(texture) = texture {
        let (size, target) = (texture.size_vec2(), rect.size());
        let scale = (target / size).max_elem();
        let margin = (Vec2::splat(1.0) - target / (size * scale)) / 2.0;
        ui.painter().image(texture.id(), rect, Rect::from_min_max(margin.to_pos2(), (Vec2::splat(1.0) - margin).to_pos2()), Color32::WHITE);
    }
}

impl eframe::App for Root {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let context = ui.ctx().clone();
        self.receive(&context);
        let theme = get_theme(ui);
        let area = context.content_rect();
        let idle = !PROCESSING.load(Ordering::Relaxed);
        ui.painter().rect_filled(area, 0.0, theme.window);

        drop_area(ui, &theme, place(area, 0.1, 0.1, 0.3, 0.25), &self.source_label);
        drop_area(ui, &theme, place(area, 0.6, 0.1, 0.3, 0.25), &self.target_label);
        if idle {
            self.drop_files(ui, area);
        }

        if button(ui, &theme, place(area, 0.1, 0.4, 0.3, 0.1), "Select a face", idle) {
            let source_path = globals::get().source_paths.first().cloned();
            if let Some(source_paths) = create_dialog("select source images or a video", source_path).pick_files() {
                self.select_source_paths(source_paths.iter().map(|path| path.to_string_lossy().into_owned()).collect());
            }
        }
        if button(ui, &theme, place(area, 0.6, 0.4, 0.3, 0.1), "Select a target", idle) {
            let target_path = globals::get().target_path.clone();
            if let Some(target_path) = create_dialog("select an target image or video", target_path).pick_file() {
                self.select_target_path(target_path.to_string_lossy().into_owned());
            }
        }

        let position = |x, y| place(area, x, y, 0.0, 0.0).min;
        for (x, text) in [(0.05, "Face"), (0.36, "Enhancer"), (0.65, "Output")] {
            ui.painter().text(position(x, 0.54), Align2::LEFT_CENTER, text, FontId::proportional(16.0), theme.text);
        }
        let mut changed = false;

        // face
        let (mut swapper_model, many_faces, mask_occlusions, keep_texture) = {
            let globals = globals::get();
            (globals.face_swapper_model.clone(), globals.many_faces, globals.mask_occlusions, globals.keep_texture)
        };
        if combo(ui, place(area, 0.05, 0.562, 0.27, 0.035), "face_swapper_model", &mut swapper_model, &FACE_SWAPPER_MODELS, idle) {
            globals::set().face_swapper_model = swapper_model;
            changed = true;
        }
        if switch(ui, &theme, position(0.05, 0.602), "Many faces", many_faces, idle) {
            globals::set().many_faces = !many_faces;
            changed = true;
        }
        if switch(ui, &theme, position(0.05, 0.638), "Mask occlusions", mask_occlusions, idle) {
            globals::set().mask_occlusions = !mask_occlusions;
            changed = true;
        }
        if switch(ui, &theme, position(0.05, 0.674), "Keep skin texture", keep_texture, idle) {
            globals::set().keep_texture = !keep_texture;
            changed = true;
        }
        let restore = globals::get().frame_processors.iter().any(|frame_processor| frame_processor == "expression_restorer");
        if switch(ui, &theme, position(0.05, 0.71), "Restore expression", restore, idle) {
            let mut globals = globals::set();
            globals.frame_processors.retain(|frame_processor| frame_processor != "expression_restorer");
            if !restore {
                // the face is enhanced afterwards
                globals.frame_processors.insert(1, "expression_restorer".into());
            }
            changed = true;
        }

        // enhancer
        let (mut enhancer_model, mut weight) = {
            let globals = globals::get();
            (globals.face_enhancer_model.clone(), globals.face_enhancer_weight)
        };
        let enhance = globals::get().frame_processors.iter().any(|frame_processor| frame_processor == "face_enhancer");
        if switch(ui, &theme, position(0.36, 0.566), "Enhance face", enhance, idle) {
            let mut globals = globals::set();
            globals.frame_processors.retain(|frame_processor| frame_processor != "face_enhancer");
            if !enhance {
                globals.frame_processors.push("face_enhancer".into());
            }
            changed = true;
        }
        let adjustable = enhance && enhancer_model == "codeformer";
        if combo(ui, place(area, 0.36, 0.602, 0.25, 0.035), "face_enhancer_model", &mut enhancer_model, &FACE_ENHANCER_MODELS, idle && enhance) {
            globals::set().face_enhancer_model = enhancer_model;
            changed = true;
        }
        let color = if adjustable { theme.text } else { theme.text.gamma_multiply(0.5) };
        ui.painter().text(position(0.36, 0.657), Align2::LEFT_CENTER, "Fidelity", FontId::proportional(14.0), color);
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(place(area, 0.36, 0.674, 0.25, 0.035)));
        child.spacing_mut().slider_width = area.width() * 0.25 - 50.0;
        if child.add_enabled(idle && adjustable, egui::Slider::new(&mut weight, 0.0..=1.0).fixed_decimals(2)).changed() {
            globals::set().face_enhancer_weight = weight;
            changed = true;
        }

        // output
        let (keep_fps, skip_audio, keep_frames) = {
            let globals = globals::get();
            (globals.keep_fps, globals.skip_audio, globals.keep_frames)
        };
        if switch(ui, &theme, position(0.65, 0.566), "Keep target fps", keep_fps, idle) {
            globals::set().keep_fps = !keep_fps;
        }
        if switch(ui, &theme, position(0.65, 0.602), "Skip target audio", skip_audio, idle) {
            globals::set().skip_audio = !skip_audio;
        }
        if switch(ui, &theme, position(0.65, 0.638), "Keep temporary frames", keep_frames, idle) {
            globals::set().keep_frames = !keep_frames;
        }

        if changed && self.preview {
            self.update_preview();
        }

        let settings = get_settings();
        if settings != self.settings && !context.input(|input| input.pointer.any_down()) {
            save_settings(&settings);
            self.settings = settings;
        }

        if button(ui, &theme, place(area, 0.15, 0.775, 0.2, 0.05), "Start", idle) {
            self.select_output_path();
        }
        if button(ui, &theme, place(area, 0.4, 0.775, 0.2, 0.05), if idle { "Destroy" } else { "Cancel" }, true) {
            if idle {
                context.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                CANCEL.store(true, Ordering::Relaxed);
            }
        }
        if button(ui, &theme, place(area, 0.65, 0.775, 0.2, 0.05), "Preview", idle) {
            self.toggle_preview();
        }

        let mut status = STATUS.lock().unwrap().clone();
        if let Some(progress) = *PROGRESS.lock().unwrap() {
            let bar = place(area, 0.1, 0.855, 0.8, 0.01);
            let ratio = progress.current as f32 / progress.total.max(1) as f32;
            ui.painter().rect_filled(bar, 4.0, theme.switch);
            ui.painter().rect_filled(Rect::from_min_size(bar.min, Vec2::new(bar.width() * ratio, bar.height())), 4.0, theme.button);
            let remaining = ((progress.total - progress.current) as f64 / progress.rate.max(0.01)) as u64;
            status = format!("{}/{} [{:02}:{:02} remaining, {:.1} frames/s]", progress.current, progress.total, remaining / 60, remaining % 60, progress.rate);
        }
        ui.painter().text(place(area, 0.5, 0.915, 0.0, 0.0).min, Align2::CENTER_CENTER, status, FontId::proportional(14.0), theme.text);

        let donate_label = ui.allocate_rect(place(area, 0.1, 0.95, 0.8, 0.035), Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand);
        ui.painter().text(donate_label.rect.center(), Align2::CENTER_CENTER, "^_^ Donate to project ^_^", FontId::proportional(14.0), theme.donate);
        if donate_label.clicked() {
            context.open_url(egui::OpenUrl::new_tab("https://github.com/sponsors/s0md3v"));
        }

        if self.preview {
            self.create_preview(&context);
        }
        // finish the cleanup before the window closes
        if !idle && context.input(|input| input.viewport().close_requested()) {
            CANCEL.store(true, Ordering::Relaxed);
            context.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
    }
}
