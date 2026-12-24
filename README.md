# Roop

> Take a video and replace the face in it with a face of your choice. You only need one image of the desired face. No dataset, no training.

This is a Rust port of [s0md3v/roop](https://github.com/s0md3v/roop), which is no longer maintained. It follows the structure and behavior of the original, all credit for the idea and the design goes to its authors.


## Example

| Source | Target | Output |
| :---: | :---: | :---: |
| <img src=".github/example-source.jpg" alt="Source face: Sam Altman speaking at TED" width="256"> | <img src=".github/example-target.webp" alt="Original target video" width="256"> | <img src=".github/example-output.webp" alt="AI-generated face swap output video" width="256"> |

<sub>AI-generated example: face replaced with roop. Source photo: <em>Sam Altman speaking at TED (cropped)</em> by Steve Jurvetson (<a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a>), via Wikimedia Commons; modified by cropping and face swapping.</sub>


## Benchmark

Swapping one face in a 1080p video with 300 frames, average of 3 runs for this port and 2 runs for the original:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/benchmark-dark.svg">
  <img src=".github/benchmark-light.svg" alt="Total time: original 46.0 s, this port 10.5 s. Frame processing: original 14.6 frames/s, this port 39.9 frames/s.">
</picture>

Measured on Windows 11 with an RTX 4060 Laptop and an i7-13700HX. Both use their default settings on the GPU: CUDA, the full precision model and `libx264` for the original, DirectML, the half precision model and `h264_nvenc` for this port.

Using the face enhancer on a similar video, this port processed around 12 frames/s with GFPGAN and 5 frames/s with CodeFormer.

With `--mask-occlusions` the benchmark video ran at 29.3 frames/s instead of 39.9, in a single run. Using `expression_restorer` it ran at around 4 frames/s.


## Installation

Be aware, the installation needs technical skills and is not for beginners.

1. Install [Rust](https://rustup.rs) and [FFmpeg](https://ffmpeg.org), `ffmpeg` and `ffprobe` have to be in your `PATH`
2. Build the program:

```
cargo build --release
```

The models are downloaded on the first start. Only Windows has been tested, using DirectML there is no need to install CUDA.


## Usage

Start the program with arguments:

```
roop.exe [options]

-h, --help                                                                 show this help message and exit
-s SOURCE_PATH [SOURCE_PATH ...], --source SOURCE_PATH [SOURCE_PATH ...]   select source images or a video
-t TARGET_PATH, --target TARGET_PATH                                       select an target image or video
-o OUTPUT_PATH, --output OUTPUT_PATH                                       select output file or directory
--frame-processor FRAME_PROCESSOR [FRAME_PROCESSOR ...]                    frame processors (choices: face_swapper, expression_restorer, face_enhancer, ...)
--face-swapper-model {inswapper_128,hyperswap_1a_256}                      model used by the face swapper
--face-enhancer-model {gfpgan_1.4,codeformer}                              model used by the face enhancer
--face-enhancer-weight [0-1]                                               fidelity of the codeformer model, lower values change more
--keep-fps                                                                 keep target fps
--keep-frames                                                              keep temporary frames
--skip-audio                                                               skip target audio
--many-faces                                                               process every face
--mask-occlusions                                                          keep objects in front of the face
--keep-texture                                                             keep pores and grain of the original skin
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

<img src=".github/screenshot.webp" alt="Interface with the source and target on top, the face, enhancer and output options below" width="450">

<sub>The faces in the screenshot are AI-generated.</sub>


### Headless

Using the `-s/--source`, `-t/--target` and `-o/--output` argument will run the program in headless mode.


## Differences

- Frames are piped through memory instead of being written to the disk
- The interface stays responsive while processing, shows the progress and can cancel
- The GPU and `h264_nvenc` are used by default if available
- Outputs contain metadata that marks them as AI-generated
- The interface remembers the last settings, they are ignored when the program is started with arguments
- `face_enhancer` uses GFPGAN by default and CodeFormer as an alternative
- The face does not have to be visible in the reference frame, the video is searched until it appears
- The face is tracked between frames, so it is not lost as easily when it turns away
- Tilted faces are detected again upright and the movement of the face is smoothed, which reduces distortion and flickering
- The source can be several images or a video of the same person, the face is averaged to get a better likeness than from a single bad image
- Objects in front of the face can be kept using `--mask-occlusions`
- The same mask is used for faces turned to the side, so the swapped face keeps their outline
- `face_swapper` can use HyperSwap instead of inswapper, which is sharper and follows the expression better, but the likeness is lower
- Pores and grain of the original skin can be kept using `--keep-texture`, which looks less like plastic
- `expression_restorer` follows the expression of the target more closely, but it is slow and the likeness is a bit lower


## Disclaimer

This software is designed to contribute positively to the AI-generated media industry, assisting artists with tasks like character animation and models for clothing.

We are aware of the potential ethical issues and have implemented measures to prevent the software from being used for inappropriate content, such as nudity.

Users are expected to follow local laws and use the software responsibly. If using real faces, get consent and clearly label deepfakes when sharing. The developers aren't liable for user actions.


## Licenses

This port is released under the [GPL-3.0](LICENSE), the license of the original.

Our software uses a lot of third party libraries as well pre-trained models. The users should keep in mind that these third party components have their own license and terms, therefore our license is not being applied.

- [insightface](https://github.com/deepinsight/insightface#license) models are for non-commercial research purposes only
- [HyperSwap](https://huggingface.co/facefusion/models-3.3.0) is licensed under ResearchRAIL
- [CodeFormer](https://github.com/sczhou/CodeFormer/blob/master/LICENSE) is for non-commercial use only
- [open_nsfw](https://github.com/yahoo/open_nsfw/blob/master/LICENSE.md) is licensed under BSD-2-Clause
- [GFPGAN](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE) is licensed under Apache 2.0, except for its third party components
- [XSeg](https://github.com/iperov/DeepFaceLab) from DeepFaceLab is licensed under GPL-3.0
- [LivePortrait](https://github.com/KwaiVGI/LivePortrait/blob/main/LICENSE) is licensed under MIT


## Credits

- [s0md3v](https://github.com/s0md3v), [henryruhs](https://github.com/henryruhs) and all contributors of the original [roop](https://github.com/s0md3v/roop)
- [deepinsight](https://github.com/deepinsight) for their [insightface](https://github.com/deepinsight/insightface) project which provided a well-made library and models.
- [facefusion](https://github.com/facefusion/facefusion-assets) for the converted models
- all developers behind the libraries used in this project
