use anyhow::{Context, Result, bail};
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, ChildStdout, Stdio};

use crate::typing::Frame;
use crate::utilities::{create_command, detect_fps, is_image, read_image};

pub struct Capture {
    process: Child,
    reader: BufReader<ChildStdout>,
}

impl Capture {
    pub fn new(video_path: &str, seek: f64, filter: Option<&str>) -> Result<Self> {
        let mut command = create_command("ffmpeg");
        command.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        // starting the hardware decoder is slower than reading a single frame
        if filter.is_some() {
            command.args(["-hwaccel", "auto"]);
        }
        if seek > 0.0 {
            command.args(["-ss", &format!("{seek:.6}")]);
        }
        command.args(["-i", video_path, "-map", "0:v:0"]);
        match filter {
            Some(filter) => command.args(["-vf", filter]),
            None => command.args(["-fps_mode", "passthrough"]),
        };
        command.args(["-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "-"]);
        let mut process = command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().context("ffmpeg failed")?;
        let reader = BufReader::with_capacity(1 << 20, process.stdout.take().unwrap());
        Ok(Self { process, reader })
    }

    pub fn read(&mut self) -> Result<Option<Frame>> {
        let mut header = Vec::new();
        while header.iter().filter(|byte| **byte == b'\n').count() < 3 {
            if self.reader.read_until(b'\n', &mut header)? == 0 {
                if header.is_empty() {
                    return Ok(None);
                }
                bail!("unexpected end of video");
            }
        }
        let header = String::from_utf8(header)?;
        let values: Vec<&str> = header.split_ascii_whitespace().collect();
        let ["P6", width, height, "255"] = values[..] else { bail!("unexpected video frame") };
        let mut frame = Frame::new(width.parse()?, height.parse()?);
        self.reader.read_exact(&mut frame.data)?;
        Ok(Some(frame))
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

pub fn get_video_frame(video_path: &str, frame_number: usize) -> Result<Option<Frame>> {
    if is_image(video_path) {
        return Ok(Some(read_image(video_path)?));
    }
    let frame_total = get_video_frame_total(video_path);
    let frame_index = frame_number.saturating_sub(1).min(frame_total.saturating_sub(1));
    // aim between two frames to be safe from rounding
    let seek = (frame_index as f64 - 0.5) / detect_fps(video_path);
    Capture::new(video_path, seek, None)?.read()
}

pub fn get_video_frame_total(video_path: &str) -> usize {
    let probe = |arguments: &[&str]| {
        let output = create_command("ffprobe").args(["-v", "error", "-select_streams", "v:0"]).args(arguments).args(["-of", "default=noprint_wrappers=1:nokey=1", video_path]).output().ok()?;
        String::from_utf8_lossy(&output.stdout).lines().next()?.trim().parse::<f64>().ok()
    };
    probe(&["-show_entries", "stream=nb_frames"])
        .or_else(|| probe(&["-show_entries", "format=duration"]).map(|duration| duration * detect_fps(video_path)))
        .unwrap_or(0.0) as usize
}
