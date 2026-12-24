use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use crate::typing::{Face, Frame};

pub trait FrameProcessor: Send + Sync {
    fn name(&self) -> &'static str;
    fn pre_check(&self) -> Result<()>;
    fn pre_start(&self) -> Result<bool>;
    fn process_frame(&self, source_face: &Face, reference_face: Option<&Face>, temp_frame: &mut Frame) -> Result<()>;
    fn post_process(&self);
}

pub fn load_frame_processor_module(frame_processor: &str) -> Result<&'static dyn FrameProcessor> {
    match frame_processor {
        "face_swapper" => Ok(&super::face_swapper::FaceSwapper),
        "expression_restorer" => Ok(&super::expression_restorer::ExpressionRestorer),
        "face_enhancer" => Ok(&super::face_enhancer::FaceEnhancer),
        _ => bail!("Frame processor {frame_processor} not found."),
    }
}

pub fn get_frame_processors_modules(frame_processors: &[String]) -> Result<Vec<&'static dyn FrameProcessor>> {
    frame_processors.iter().map(|frame_processor| load_frame_processor_module(frame_processor)).collect()
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub current: usize,
    pub total: usize,
    pub rate: f64,
}

pub fn multi_process_frame(
    execution_threads: usize,
    total: usize,
    cancel: &AtomicBool,
    mut read: impl FnMut() -> Result<Option<Frame>> + Send,
    process: impl Fn(usize, Frame, &AtomicBool) -> Result<Frame> + Sync,
    mut write: impl FnMut(usize, Frame) -> Result<()>,
    mut update: impl FnMut(Progress),
) -> Result<usize> {
    let execution_threads = execution_threads.max(1);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (frame_sender, frame_receiver) = mpsc::sync_channel::<(usize, Frame)>(execution_threads);
        let (result_sender, result_receiver) = mpsc::sync_channel::<Result<(usize, Frame)>>(execution_threads);
        let frame_receiver = std::sync::Arc::new(Mutex::new(frame_receiver));
        let (stop, process) = (&stop, &process);
        let reader_sender = result_sender.clone();
        scope.spawn(move || {
            for index in 0.. {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                match read() {
                    Ok(Some(frame)) => {
                        if frame_sender.send((index, frame)).is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(error) => {
                        let _ = reader_sender.send(Err(error));
                        break;
                    }
                }
            }
        });
        for _ in 0..execution_threads {
            let (frame_receiver, result_sender) = (frame_receiver.clone(), result_sender.clone());
            scope.spawn(move || {
                loop {
                    let received = frame_receiver.lock().unwrap().recv();
                    let Ok((index, frame)) = received else { break };
                    if stop.load(Ordering::Relaxed) || result_sender.send(process(index, frame, stop).map(|frame| (index, frame))).is_err() {
                        break;
                    }
                }
            });
        }
        drop((frame_receiver, result_sender));

        let mut run = || -> Result<usize> {
            let (mut pending, mut current, start) = (BTreeMap::new(), 0, Instant::now());
            for result in &result_receiver {
                if cancel.load(Ordering::Relaxed) {
                    bail!("Cancelled.");
                }
                let (index, frame) = result?;
                pending.insert(index, frame);
                while let Some(frame) = pending.remove(&current) {
                    write(current, frame)?;
                    current += 1;
                    update(Progress { current, total: total.max(current), rate: current as f64 / start.elapsed().as_secs_f64() });
                }
            }
            Ok(current)
        };
        let result = run();
        stop.store(true, Ordering::Relaxed);
        drop(result_receiver);
        result
    })
}
