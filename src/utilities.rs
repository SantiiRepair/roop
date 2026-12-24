use anyhow::{Context, Result, bail, ensure};
use image::{DynamicImage, ImageDecoder, ImageEncoder, ImageReader, RgbImage, codecs};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::globals;
use crate::typing::Frame;

const TEMP_DIRECTORY: &str = "temp";
const TEMP_VIDEO_FILE: &str = "temp.mp4";
const DOWNLOAD_ATTEMPTS: u64 = 10;
const DISCLOSURE: &str = "AI-generated: face replaced with roop";

pub fn create_command(program: &str) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x08000000);
    command
}

pub fn run_ffmpeg(args: &[&str]) -> bool {
    let log_level = globals::get().log_level.clone();
    let output = create_command("ffmpeg").args(["-hide_banner", "-nostdin", "-loglevel", &log_level]).args(args).output();
    output.is_ok_and(|output| output.status.success())
}

pub fn detect_fps(target_path: &str) -> f64 {
    let output = create_command("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", target_path])
        .output();
    let Ok(output) = output else { return 30.0 };
    let output = String::from_utf8_lossy(&output.stdout);
    let Some((numerator, denominator)) = output.lines().next().unwrap_or_default().trim().split_once('/') else { return 30.0 };
    match (numerator.parse::<f64>(), denominator.parse::<f64>()) {
        (Ok(numerator), Ok(denominator)) if numerator > 0.0 && denominator > 0.0 => numerator / denominator,
        _ => 30.0,
    }
}

pub struct VideoWriter {
    process: Child,
    size: (usize, usize),
}

pub fn create_video(target_path: &str, fps: f64, width: usize, height: usize) -> Result<VideoWriter> {
    let temp_output_path = get_temp_output_path(target_path);
    let (encoder, quality) = {
        let globals = globals::get();
        (globals.output_video_encoder.clone(), ((globals.output_video_quality + 1) * 51 / 100).to_string())
    };
    let mut command = create_command("ffmpeg");
    command.args(["-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{width}x{height}"), "-r", &fps.to_string(), "-i", "-", "-c:v", &encoder]);
    match encoder.as_str() {
        "libx264" | "libx265" => command.args(["-crf", &quality]),
        "libvpx-vp9" => command.args(["-crf", &quality, "-b:v", "0"]),
        _ => command.args(["-cq", &quality]),
    };
    // yuv420p needs even dimensions
    let filter = "crop=trunc(iw/2)*2:trunc(ih/2)*2,colorspace=bt709:iall=bt601-6-625:fast=1";
    command.args(["-pix_fmt", "yuv420p", "-vf", filter, "-metadata", &format!("comment={DISCLOSURE}"), "-y"]).arg(&temp_output_path);
    let process = command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().context("ffmpeg failed")?;
    Ok(VideoWriter { process, size: (width, height) })
}

impl VideoWriter {
    pub fn write(&mut self, frame: &Frame) -> Result<()> {
        ensure!((frame.width, frame.height) == self.size, "video dimensions changed");
        if self.process.stdin.as_mut().unwrap().write_all(&frame.data).is_err() {
            self.finish()?;
            bail!("ffmpeg stopped unexpectedly");
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        drop(self.process.stdin.take());
        let mut message = String::new();
        if let Some(mut stderr) = self.process.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut message);
        }
        ensure!(self.process.wait()?.success(), "ffmpeg: {}", message.trim().lines().next().unwrap_or("unknown error"));
        Ok(())
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

pub fn has_video_encoder(encoder: &str) -> bool {
    run_ffmpeg(&["-f", "lavfi", "-i", "color=black:s=256x256:r=30", "-frames:v", "1", "-c:v", encoder, "-f", "null", "-"])
}

pub fn restore_audio(target_path: &str, output_path: &str) -> Result<()> {
    let temp_output_path = get_temp_output_path(target_path);
    let done = run_ffmpeg(&["-i", &temp_output_path.to_string_lossy(), "-i", target_path, "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "0", "-y", output_path]);
    if !done {
        move_temp(target_path, output_path)?;
    }
    Ok(())
}

pub fn get_temp_directory_path(target_path: &str) -> PathBuf {
    let target_path = Path::new(target_path);
    target_path.with_file_name(TEMP_DIRECTORY).join(target_path.file_stem().unwrap_or_default())
}

pub fn get_temp_output_path(target_path: &str) -> PathBuf {
    get_temp_directory_path(target_path).join(TEMP_VIDEO_FILE)
}

pub fn normalize_output_path(source_path: Option<&str>, target_path: Option<&str>, output_path: Option<&str>) -> Option<String> {
    if let (Some(source_path), Some(target_path), Some(output_path)) = (source_path, target_path, output_path)
        && Path::new(output_path).is_dir()
    {
        let source_name = Path::new(source_path).file_stem().unwrap_or_default().to_string_lossy();
        let target_name = Path::new(target_path).file_name().unwrap_or_default().to_string_lossy();
        return Some(Path::new(output_path).join(format!("{source_name}-{target_name}")).to_string_lossy().into_owned());
    }
    output_path.map(str::to_string)
}

pub fn create_temp(target_path: &str) -> Result<()> {
    Ok(fs::create_dir_all(get_temp_directory_path(target_path))?)
}

pub fn move_temp(target_path: &str, output_path: &str) -> Result<()> {
    let temp_output_path = get_temp_output_path(target_path);
    if temp_output_path.is_file() {
        // rename does not work across drives
        if fs::rename(&temp_output_path, output_path).is_err() {
            fs::copy(&temp_output_path, output_path)?;
            fs::remove_file(&temp_output_path)?;
        }
    }
    Ok(())
}

pub fn clean_temp(target_path: &str) {
    let temp_directory_path = get_temp_directory_path(target_path);
    let _ = fs::remove_file(get_temp_output_path(target_path));
    let _ = fs::remove_dir(&temp_directory_path);
    let _ = temp_directory_path.parent().map(fs::remove_dir);
}

fn has_extension(path: &str, extensions: &[&str]) -> bool {
    Path::new(path).extension().is_some_and(|extension| extensions.contains(&extension.to_string_lossy().to_lowercase().as_str()))
}

pub fn is_image(image_path: &str) -> bool {
    Path::new(image_path).is_file() && has_extension(image_path, &["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"])
}

pub fn is_video(video_path: &str) -> bool {
    Path::new(video_path).is_file() && has_extension(video_path, &["mp4", "mov", "mkv", "avi", "webm", "m4v", "mpg", "mpeg", "wmv", "flv", "ts"])
}

pub fn read_image(image_path: &str) -> Result<Frame> {
    let mut decoder = ImageReader::open(image_path)?.with_guessed_format()?.into_decoder().with_context(|| format!("can not read {image_path}"))?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let image = image.into_rgb8();
    Ok(Frame::from_data(image.width() as usize, image.height() as usize, image.into_raw()))
}

fn create_disclosure() -> Vec<u8> {
    let (description, software) = (format!("{DISCLOSURE}\0"), "roop\0\0\0\0");
    let mut exif = b"II*\0\x08\0\0\0\x02\0".to_vec();
    let mut offset = 8 + 2 + 2 * 12 + 4;
    for (tag, value) in [(0x010eu16, description.as_str()), (0x0131, software)] {
        exif.extend(tag.to_le_bytes());
        exif.extend(2u16.to_le_bytes());
        exif.extend((value.len() as u32).to_le_bytes());
        exif.extend((offset as u32).to_le_bytes());
        offset += value.len();
    }
    exif.extend([0; 4]);
    exif.extend(description.as_bytes());
    exif.extend(software.as_bytes());
    exif
}

pub fn write_image(image_path: &str, frame: &Frame) -> Result<()> {
    fn encode(mut encoder: impl ImageEncoder, image: &RgbImage) -> Result<()> {
        encoder.set_exif_metadata(create_disclosure())?;
        Ok(encoder.write_image(image, image.width(), image.height(), image::ExtendedColorType::Rgb8)?)
    }
    let image = RgbImage::from_raw(frame.width as u32, frame.height as u32, frame.data.clone()).context("invalid frame")?;
    let extension = Path::new(image_path).extension().unwrap_or_default().to_string_lossy().to_lowercase();
    if !["png", "jpg", "jpeg", "webp"].contains(&extension.as_str()) {
        bail!("output images can be png, jpg or webp");
    }
    let mut file = BufWriter::new(fs::File::create(image_path)?);
    match extension.as_str() {
        "png" => encode(codecs::png::PngEncoder::new(&mut file), &image)?,
        "webp" => encode(codecs::webp::WebPEncoder::new_lossless(&mut file), &image)?,
        _ => encode(codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 95), &image)?,
    }
    Ok(file.flush()?)
}

pub fn conditional_download(download_directory_path: &Path, urls: &[&str]) -> Result<()> {
    fs::create_dir_all(download_directory_path)?;
    for url in urls {
        let download_file_path = download_directory_path.join(url.rsplit('/').next().unwrap());
        if !download_file_path.exists() {
            println!("Downloading {url}");
            let part_file_path = download_file_path.with_added_extension("part");
            // resume after connection errors
            let done = (0..DOWNLOAD_ATTEMPTS).any(|attempt| {
                std::thread::sleep(std::time::Duration::from_secs(attempt.min(5)));
                let status = Command::new("curl")
                    .args(["-fL", "-C", "-", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30", "--progress-bar", "-o"])
                    .arg(&part_file_path)
                    .arg(url)
                    .status();
                status.is_ok_and(|status| status.success())
            });
            ensure!(done, "download failed: {url}");
            fs::rename(part_file_path, download_file_path)?;
        }
    }
    Ok(())
}

pub fn extract_archive(archive_path: &Path) -> Result<()> {
    let tar = std::env::var("SystemRoot").map(|root| format!("{root}/System32/tar.exe")).unwrap_or("tar".into());
    let status = create_command(&tar).arg("-xf").arg(archive_path).arg("-C").arg(archive_path.parent().unwrap()).status()?;
    ensure!(status.success(), "can not extract {}", archive_path.display());
    Ok(fs::remove_file(archive_path)?)
}

pub fn resolve_relative_path(path: &str) -> PathBuf {
    let executable_path = std::env::current_exe().ok().and_then(|path| Some(path.parent()?.to_path_buf())).unwrap_or_default().join(path);
    let project_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    if !executable_path.exists() && project_path.exists() { project_path } else { executable_path }
}
