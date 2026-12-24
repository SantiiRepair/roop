# Roop

> Take a video and replace the face in it with a face of your choice. You only need one image of the desired face. No dataset, no training.

This is a Rust port of [s0md3v/roop](https://github.com/s0md3v/roop), which is no longer maintained. It follows the structure and behavior of the original, all credit for the idea and the design goes to its authors.


## Benchmark

Swapping one face in a 1080p video with 300 frames, average of 3 runs for this port and 2 runs for the original:

|                  | Original (Python) | This port (Rust) |
|------------------|-------------------|------------------|
| Total time       | 46.0s             | **10.5s**        |
| Frame processing | 14.6 frames/s     | **39.9 frames/s** |

Measured on Windows 11 with an RTX 4060 Laptop and an i7-13700HX. Both use their default settings on the GPU: CUDA, the full precision model and `libx264` for the original, DirectML, the half precision model and `h264_nvenc` for this port.

Using the face enhancer on a similar video, this port processed around 12 frames/s with GFPGAN and 5 frames/s with CodeFormer.


## Installation

Be aware, the installation needs technical skills and is not for beginners.

1. Install [Rust](https://rustup.rs) and [FFmpeg](https://ffmpeg.org), `ffmpeg` and `ffprobe` have to be in your `PATH`
2. Create `models/open_nsfw.onnx` using the Python environment of the original with `tf2onnx` installed:

```
python tools/export_open_nsfw.py models/open_nsfw.onnx
```

3. Build the program:

```
cargo build --release
```

The other models are downloaded on the first start. Only Windows has been tested, using DirectML there is no need to install CUDA.


## Usage

Start the program with arguments:

```
roop.exe [options]

-h, --help                                                                 show this help message and exit
-s SOURCE_PATH, --source SOURCE_PATH                                       select an source image
-t TARGET_PATH, --target TARGET_PATH                                       select an target image or video
-o OUTPUT_PATH, --output OUTPUT_PATH                                       select output file or directory
--frame-processor FRAME_PROCESSOR [FRAME_PROCESSOR ...]                    frame processors (choices: face_swapper, face_enhancer, ...)
--face-enhancer-model {gfpgan_1.4,codeformer}                              model used by the face enhancer
--face-enhancer-weight [0-1]                                               fidelity of the codeformer model, lower values change more
--keep-fps                                                                 keep target fps
--keep-frames                                                              keep temporary frames
--skip-audio                                                               skip target audio
--many-faces                                                               process every face
--reference-face-position REFERENCE_FACE_POSITION                          position of the reference face
--reference-frame-number REFERENCE_FRAME_NUMBER                            number of the reference frame
--similar-face-distance SIMILAR_FACE_DISTANCE                              face distance used for recognition
--temp-frame-format {jpg,png}                                              image format used for kept frames
--temp-frame-quality [0-100]                                               accepted for compatibility, frames are no longer compressed
--output-video-encoder {libx264,libx265,libvpx-vp9,h264_nvenc,hevc_nvenc}  encoder used for the output video
--output-video-quality [0-100]                                             quality used for the output video
--max-memory MAX_MEMORY                                                    maximum amount of RAM in GB
--execution-provider {dml,cpu} [{dml,cpu} ...]                             available execution provider
--execution-threads EXECUTION_THREADS                                      number of execution threads
-v, --version                                                              show program's version number and exit
```


Without arguments the interface is started.


### Headless

Using the `-s/--source`, `-t/--target` and `-o/--output` argument will run the program in headless mode.


## Differences

- Frames are piped through memory instead of being written to the disk
- The interface stays responsive while processing, shows the progress and can cancel
- The GPU and `h264_nvenc` are used by default if available
- Outputs contain metadata that marks them as AI-generated
- The interface remembers the last settings, they are ignored when the program is started with arguments
- `face_enhancer` uses GFPGAN by default and CodeFormer as an alternative


## Disclaimer

This software is designed to contribute positively to the AI-generated media industry, assisting artists with tasks like character animation and models for clothing.

We are aware of the potential ethical issues and have implemented measures to prevent the software from being used for inappropriate content, such as nudity.

Users are expected to follow local laws and use the software responsibly. If using real faces, get consent and clearly label deepfakes when sharing. The developers aren't liable for user actions.


## Licenses

This port is released under the [GPL-3.0](LICENSE), the license of the original.

Our software uses a lot of third party libraries as well pre-trained models. The users should keep in mind that these third party components have their own license and terms, therefore our license is not being applied.

- [insightface](https://github.com/deepinsight/insightface#license) models are for non-commercial research purposes only
- [CodeFormer](https://github.com/sczhou/CodeFormer/blob/master/LICENSE) is for non-commercial use only
- [GFPGAN](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE) is licensed under Apache 2.0, except for its third party components


## Credits

- [s0md3v](https://github.com/s0md3v), [henryruhs](https://github.com/henryruhs) and all contributors of the original [roop](https://github.com/s0md3v/roop)
- [deepinsight](https://github.com/deepinsight) for their [insightface](https://github.com/deepinsight/insightface) project which provided a well-made library and models.
- [facefusion](https://github.com/facefusion/facefusion-assets) for the converted models
- all developers behind the libraries used in this project
