# Multi-object tracking in video: SORT with a Kalman filter

[![CI](https://github.com/taylanates24/object_detection_and_tracking/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/taylanates24/object_detection_and_tracking/actions/workflows/ci.yml)
[![coverage](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftaylanates24%2Fobject_detection_and_tracking%2Fmain%2Fpyproject.toml&query=%24.tool.coverage.report.fail_under&label=coverage&prefix=%E2%89%A5%20&suffix=%25&color=brightgreen)](pyproject.toml)

Follows the objects of a video from frame to frame and gives each one an id. The tracker takes the boxes of any detector, predicts every track with a constant velocity Kalman filter and matches by overlap (IoU) with the Hungarian algorithm. It is written for this project from the papers, needs only NumPy, and runs on the CPU.

Fixing the bugs of the first version (2023) took the total HOTA on 13 synthetic scenes from 64.1 to 88.9, and the new design to 90.1. The scenes catch regressions; they do not measure accuracy on real video.

**Status.** The tracker, the video program and their checks run on Python 3.12 and are tested in CI, with stand-in detectors. The program runs D-FINE-S or YOLOX-x with TensorRT 11 on an NVIDIA GPU. CI has no GPU, so the engine has [tests](#checks) that are run by hand. The program of 2023 is described under [The first version](#the-first-version-2023).

## Results on the synthetic scenes

The [synthetic scenes](#accuracy-gate) catch regressions; they do not measure accuracy on real video.

| All 13 scenes, summed | HOTA | IDF1 | MOTA |
|---|---|---|---|
| First version | 64.1 | 66.7 | 71.9 |
| First version with its bugs fixed | 88.9 | 95.3 | 93.5 |
| This version | 90.1 | 96.2 | 94.0 |

The first version stops with an error in two of the scenes, and nothing is counted as reported from that frame on; its row includes this. Against the fixed first version, the total is up and three scenes are worse:

- `false_boxes` (MOTA 94.4 → 86.4): a track now waits a second for its next detection, so a second false box can confirm it, and the lower threshold lets one do so more easily.
- `jitter` (IDF1 97.5 → 94.5): a track whose object has left waits long enough, and matches loosely enough, to be taken over by a new object. MOTA counts no identity switch for this, IDF1 does. Either old value alone avoids it.
- `missed`, slightly (IDF1 94.1 → 92.9): the lower threshold.

## Quick start

With Python 3.12; no GPU is needed:

```bash
git clone https://github.com/taylanates24/object_detection_and_tracking.git
cd object_detection_and_tracking
pip install -r requirements.txt -c constraints.txt
python -m evaluation.runner
```

The last command runs the tracker on the synthetic scenes and prints HOTA, IDF1 and MOTA for each of them, their mean and their total.

### Install the package

The tracker and the program are the package `motkit`. It is not on PyPI yet, so install it from a checkout:

```bash
pip install .                       # the tracker; needs only NumPy
pip install ".[program]"            # and the program, with your own detector
pip install ".[program,tensorrt]"   # and the detector of this project, for an NVIDIA GPU
motkit run --infer_cfg inference.yaml
```

`motkit run` is `python inference.py`. The definition files in `models/` are not part of the package, and neither is a trained model. `requirements.txt` has the exact versions that CI tests; only with them is the output video promised to be the one of the C++ version, byte by byte.

- To work on this code, do not install the package, above all not with `pip install -e` into an environment that several checkouts share: a command run in one of them, such as `python -m scripts.bench_program`, should use its own files.
- The `program` extra brings `opencv-python-headless`. Next to `opencv-python` it writes the same module, so keep only one of them.

## Use it

### The tracker on its own

`motkit.tracking.Tracker` takes the detections of one frame at a time. Boxes are `y1, x1, y2, x2`:

```python
from motkit.tracking import Detections, Tracker

tracker = Tracker()
tracks = tracker.update(Detections(boxes, scores, labels), dt=1 / fps)
shown = tracks.visible(keep_lost=0.1)  # shown.ids, shown.boxes, shown.labels
```

`None` in place of the detections means that the detector did not run on the frame.

### With your own detector

A detector is anything with the names of its classes and a `detect` method, the `Detector` protocol of `motkit/program.py`. `run` calls the function you give it with the `detector` section of the config file, once the files are checked. This example finds nothing; replace the body of `detect` with your model:

```python
import numpy as np

from motkit.config import read_config
from motkit.program import run
from motkit.tracking import Detections


class MyDetector:
    class_names: tuple[str, ...] = ("person", "car")  # the name of every label

    def detect(self, image: np.ndarray) -> Detections:
        # image: one frame as OpenCV reads it, height x width x 3, blue first
        boxes = np.zeros((0, 4))  # y1, x1, y2, x2 in pixels
        scores = np.zeros(0)  # leave out what is below your threshold
        labels = np.zeros(0, dtype=int)  # indices into class_names
        return Detections(boxes, scores, labels)


run(read_config("inference.yaml"), lambda section: MyDetector())
```

A detector that can work on a frame while the program tracks and draws the one before it may also have the methods `start` and `wait` of `EarlyDetector`, in the same file. The program then uses them, and the tracks stay the same.

The three keys of the `detector` section, `model`, `engine` and `score_thr`, must be in the file even if your detector does not use them.

### The tracker in C++

The tracker is also a C++ library, [`cpp/tracker`](cpp/tracker), which needs only the C++ standard library. Its one header, [`motkit/tracker.h`](cpp/tracker/include/motkit/tracker.h), takes and returns boxes as x1, y1, x2, y2, not in the order of the Python code above. [`cpp/examples/track_boxes.cpp`](cpp/examples/track_boxes.cpp) is a whole program; this is its loop:

```cpp
motkit::Tracker tracker(30);  // frames per second
for (int frame = 0; frame < kFrames; ++frame) {
    const std::vector<motkit::Track> tracks =
        frame == 8 ? tracker.skip() : tracker.update(detect(frame));
    for (const motkit::Track& track : tracks) {
        std::printf("frame %d: id %lld at %.1f %.1f %.1f %.1f%s\n", frame,
                    static_cast<long long>(track.id), track.box[0], track.box[1],
                    track.box[2], track.box[3], track.lost ? ", lost" : "");
    }
}
```

`update` takes the detections of a frame, each with a box, a score and a label; `skip` is for a frame on which the detector did not run. Both return the tracks to show: by default a new object appears with its second detection, and a lost one stays for 0.1 seconds. `motkit::Options` holds `iou_threshold`, `min_hits`, `max_age` and `keep_lost`, which mean what they mean in [How it works](#how-it-works) and have the same defaults. Both also take `dt`, the seconds since the frame before, for frames that are not evenly spaced.

To use it in a CMake project, either add the folder with `add_subdirectory(cpp/tracker)`, or install it and find it; both ways give the target `motkit::tracker`:

```bash
cmake -S cpp/tracker -B build -DCMAKE_INSTALL_PREFIX=~/motkit && cmake --build build && cmake --install build
# in the project: find_package(motkit REQUIRED), configured with -DCMAKE_PREFIX_PATH=~/motkit
```

It needs CMake 3.28 and a C++20 compiler. It gives the same numbers as the Python tracker, to the last bit; this is checked with GCC on x86-64, and other compilers and processors are untried. The library turns off the contraction of `a * b + c` for its own code, and refuses to build with `-ffast-math` and the like.

### The program

`inference.py` reads `inference.yaml`, detects and tracks the objects of the input video and, with `save_video: true`, writes a video of the same size and frame rate. Every box is drawn with its class, the id of its track and its score; the colour follows the id, so an object that changes its id changes its colour (ten colours, then they start over). Sound is not copied. The output is MPEG-4 Part 2 (`mp4v`), which is the default of `save_video_encoder`; `nvenc` is only in the [C++ version](#the-c-version).

The video is decoded and the output encoded in two threads beside the program, so neither waits for the other, nor for the detector and the tracker. One frame at most waits between each of them and the program, as more would only add latency. No frame is dropped: a step that is slower than the others holds them up.

The program stops with a message before it loads the model if a key of the config file is unknown, missing or of the wrong type, if the input video cannot be opened, or if the output could not be written: the folder is not there, there is no right to write, or the output is the input video. At the end it logs how many frames it read and how many it finished a second, with reading and writing, and it warns about detections that the tracker could not use and about a video that ended before the number of frames its header states.

Run as a script, the program uses TensorRT:

```bash
pip install -r requirements-tensorrt.txt -c constraints.txt
python inference.py --infer_cfg inference.yaml
```

It needs an engine, built on the machine that runs it from the exported model: [D-FINE-S](#d-fine), the model that `inference.yaml` names, or [YOLOX-x](#export-the-model-to-onnx). For a model that was trained with Pillow and takes the whole picture stretched to its input, as D-FINE, the input is [prepared on the GPU](#input-prepared-on-the-gpu). In the `detector` section of `inference.yaml`, `model` names the file that says what the model takes and gives, `models/dfine_s_1280x736.yaml` as the file comes, `engine` the engine file, and `score_thr` the least score of a detection. Set them and the path of the video; a relative path is taken from the folder you run the program in.

### Export the model to ONNX

`export/yolox.py` is the YOLOX network, written for this project; it loads a checkpoint of mmdetection, such as [the one of the first version](#the-first-version-2023), and no code of mmdetection is needed. With Python 3.12, on the CPU:

```bash
pip install -r requirements-export.txt -c constraints.txt
python -m export.to_onnx --checkpoint model.pth --output model.onnx
python -m export.to_fp16 --input model.onnx --output model_fp16.onnx \
    --model models/yolox_x.yaml --image frame.jpg
```

The exported model takes `images` (1, 3, height, width) and returns `boxes` (1, n, 4), `x1, y1, x2, y2` in input pixels, and `scores` (1, n, classes).

The second command writes an FP16 copy for TensorRT 11, which takes the precision from the model. What computes coordinates stays FP32: the decoding of the boxes and, in a transformer, the places where it samples the features. The image is a picture like those the model will see: the converter runs the model on it to find the values that FP16 cannot hold.

### D-FINE

The detector also takes [D-FINE](https://arxiv.org/abs/2410.13842), a detection transformer. Two files describe the S size trained on the ten classes of BDD100K. They differ in the size of the input, which is fixed in the exported model, so each file goes with its own model:

| Definition file | Input, width x height | Model |
|---|---|---|
| `models/dfine_s_1280x736.yaml`, the one in `inference.yaml` | 1280x736 | `dfine_s_1280x736.onnx` of [release v2.2.0](https://github.com/taylanates24/object_detection_and_tracking/releases/tag/v2.2.0) |
| `models/dfine_s.yaml` | 640x640 | `dfine_s_640.onnx` of [release v2.2.0](https://github.com/taylanates24/object_detection_and_tracking/releases/tag/v2.2.0) |

The ONNX export of D-FINE takes a second input and returns the best pairs of a box and a class. `export/adapt_dfine.py` turns it into the inputs and outputs above, without any code of D-FINE. With your own export for 1280x736:

```bash
python -m export.adapt_dfine --input dfine.onnx --output dfine_s_1280x736.onnx \
    --model models/dfine_s_1280x736.yaml
python -m export.to_fp16 --input dfine_s_1280x736.onnx \
    --output dfine_s_1280x736_fp16.onnx \
    --model models/dfine_s_1280x736.yaml --image frame.jpg
python -m export.build_engine --input dfine_s_1280x736_fp16.onnx \
    --output dfine_s_1280x736.engine
```

The last command, which needs the GPU, is explained [below](#run-it-with-tensorrt); `dfine_s_1280x736.engine` is the name in `inference.yaml`.

The models of the release have these inputs and outputs already, so they need no `adapt_dfine`. For the 1280x736 one, run the last two commands above; `inference.yaml` names it already. Build the engine of the 640x640 one in the same way, with `models/dfine_s.yaml`, and set `model` and `engine` in `inference.yaml` to the two files:

```bash
python -m export.to_fp16 --input dfine_s_640.onnx --output dfine_s_640_fp16.onnx \
    --model models/dfine_s.yaml --image frame.jpg
python -m export.build_engine --input dfine_s_640_fp16.onnx --output dfine_s_640.engine
```

The weights of both models were trained with code whose licence does not allow commercial use.

### The detector of an exported model

`motkit.detection.detector.ModelDetector` is the detector for such a model: it prepares the image, runs the model and turns the outputs into detections. What a model takes and gives is written in a file: `models/yolox_x.yaml` for YOLOX, `models/dfine_s_1280x736.yaml` and `models/dfine_s.yaml` for D-FINE. It also names the library whose bilinear resize the model was trained with, OpenCV or Pillow, because the two give different pixels when an image is made smaller.

### Run it with TensorRT

With an NVIDIA GPU and Python 3.12, tried with TensorRT 11.5 under WSL2:

```bash
pip install -r requirements-tensorrt.txt -c constraints.txt
python -m export.build_engine --input model.onnx --output model.engine
```

```python
from motkit.detection.detector import ModelDetector
from motkit.detection.model import read_model
from motkit.detection.trt_engine import TrtEngine

model = read_model("models/yolox_x.yaml")
detector = ModelDetector(model, TrtEngine("model.engine"), score_thr=0.4)
```

An engine runs only with the version of TensorRT that built it and on the kind of GPU it was built on, so build it on the machine that runs it, and load only engines you built yourself. The precision comes from the model: the FP16 copy gives an FP16 engine. TF32, which TensorRT allows for FP32 layers by default, is turned off so that an FP32 engine computes what the FP32 model says; `--tf32` leaves it on.

### Input prepared on the GPU

For a model whose file says `resampling: pil` and `resize: stretch`, as both files of D-FINE, the program copies the picture to the GPU as it is and resizes it there, on the stream of the engine. The input is the one that the CPU makes, bit by bit: the kernel in `motkit/detection/resize.cu` repeats the integer sums of the resize of Pillow 13.0.0, and `tests/test_cuda_preprocess.py` compares the two. So the detections and the output video are the same as with the input made on the CPU. There is nothing to set.

From the second picture of a size on, the copy to the GPU, the resize, the engine and the copy of its outputs back are one [CUDA graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), which the program launches in one call; a picture of another size is run step by step, and the graph is captured again if the next one has its size. If the work cannot be captured, the program says so once and queues it step by step, with the same outputs.

The kernel is compiled when the program starts, with NVRTC, the compiler of CUDA; `requirements-tensorrt.txt` installs it. The engine has to take float32 images, as the engines of the exported models do, the FP16 ones too. Other models, such as YOLOX-x, which was trained with the resize of OpenCV, have their input prepared on the CPU.

### Average precision

`evaluation/detection_ap.py` measures an exported model on images whose labels are in the COCO format, with pycocotools and the classes matched by their names:

```bash
python -m evaluation.detection_ap --model models/yolox_x.yaml --onnx model.onnx \
    --labels labels.json --images images
```

A box is a detection of its best class, as in the program. With `--several-classes` it is one of every class whose score is above the threshold, at most as many detections as the model has boxes; detection transformers are measured this way.

AP and AP50 are averages over the classes that have a label, and the number of these classes is printed next to them. `--without train` adds the AP without that class, for a class with so few labels that its AP is mostly chance; it may be given more than once.

It refuses the official validation split unless `--official-val` is given. With `--onnx` it runs the model with ONNX Runtime on the CPU, which is slow on large sets; with `--engine model.engine` in its place it runs [a TensorRT engine](#run-it-with-tensorrt) on the GPU.

### Speed

`scripts/bench_detector.py` times the engines on a folder of pictures, stage by stage (decoding, preparing, inference with the copies to and from the GPU, postprocessing), and reports p50 and p95 for each stage and for the whole frame. The engines take turns for a few rounds, each after a warm-up, and the frames a second are measured in a pass of their own. It does not start while the GPU is in use.

```bash
python -m scripts.bench_detector --run models/yolox_x.yaml fp32.engine \
    --run models/yolox_x.yaml fp16.engine --images folder --output result.json
```

With `--model-only` the model alone is timed: one picture stays on the GPU and the engine is run on it back to back, without the copies and without work on the CPU between the runs. Non maximum suppression is timed on its own, on the outputs for real pictures, and added to give the time of a frame. In both modes the GPU clock is sampled while frames are timed.

YOLOX-x, milliseconds a frame as p50 / p95:

| The model alone | Engine | Non maximum suppression | Total | Frames a second |
|---|---|---|---|---|
| FP32 | 10.45 / 10.53 | 0.49 / 0.82 | 10.95 / 11.28 | 91 |
| FP16 | 3.42 / 3.55 | 0.45 / 0.77 | 3.89 / 4.28 | 254 |

| With the stages of the program | Whole frame, p50 | Frames a second |
|---|---|---|
| FP32 | 14.72 | 68 |
| FP16 | 7.36 | 135 |

Measured on an RTX 4080 and an i9-13900K under WSL2 with TensorRT 11.5, batch 1, a 640x640 model input and 1280x720 pictures; medians of five rounds.

- The model alone is run back to back on one picture, without the copies. The suppression, with the score threshold of 0.4, is timed on the outputs of 1000 pictures. The frames a second come from the mean time of a run and its suppression. In the program the suppression takes about 0.15 to 0.2 ms more.
- A whole frame is JPEG decoding, preparing, inference with the copies and postprocessing; tracking, drawing and writing a video are not in it. Its frames a second come from a pass without timers around the stages.

## How it works

The papers and repositories behind this code are listed under [Credits](#credits).

The detector of `inference.py` is a TensorRT engine of D-FINE-S, or of YOLOX-x with non maximum suppression on the CPU. For every frame, `motkit.tracking.Tracker`:

1. predicts where every track is now, with a constant velocity Kalman filter;
2. matches the detections with the predicted boxes by intersection over union (IoU), with the Hungarian algorithm; a pair below `iou_threshold` is not a match;
3. corrects the matched tracks;
4. removes the tracks that have had no detection for more than `max_age` seconds;
5. starts a track for every detection that is left.

The settings are in the `tracker` section of `inference.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `iou_threshold` | 0.2 | least overlap of a detection with the predicted box of its track |
| `min_hits` | 2 | detections a track needs before it is drawn, the first one included |
| `max_age` | 1.0 | seconds without a detection until a track is removed |
| `keep_lost` | 0.1 | seconds for which the box of a track that was not detected is still drawn |
| `skip_frame` | 0 | frames without detection after each one with it, to save time |

The frame rate is read from the video, and a video without one is refused. Times are counted in whole frames; a time that ends half way between two frames counts the shorter way, so at 5 frames per second the default `keep_lost` of 0.1 seconds draws no lost box. A config file of the first version is refused with a message, because the same names count in other units.

### Design

The tracker was designed and written for this project. "First version" is the code at the [`v0-legacy`](https://github.com/taylanates24/object_detection_and_tracking/tree/v0-legacy) tag.

| Choice | Papers | First version | This version | Why |
|---|---|---|---|---|
| State | SORT: centre, area, aspect ratio and three velocities. BoT-SORT: centre, width, height and their velocities | the four box edges and their velocities | centre, height, width and their velocities | follows BoT-SORT; height and width can be kept at 1 pixel or more. On its own the new state changes nothing: with the same constant noise on every part, a filter on the edges gives the same boxes |
| Time | per frame | per frame | seconds | `max_age` and `keep_lost` are durations, whatever the frame rate |
| Noise | BoT-SORT: relative to the box width and height | constant, in pixels | constant: three settings, as multiples of the measurement noise | noise that follows the box size, as in BoT-SORT, was tried and not taken: it made no difference to the total scores on the synthetic scenes. Only these three ratios change a box. They were chosen on labelled paths of road users |
| Matching | SORT: Hungarian algorithm on IoU with the predicted boxes, minimum overlap | IoU with the box of the last frame, pixels counted inclusively, threshold 0.3 | IoU with the predicted box, continuous coordinates, threshold 0.2 | a fast object, or a low frame rate, moves a box far from where it was |
| Confirming | SORT: a probation period | one match after the first detection | two detections | the same behaviour, counted more plainly |
| Removing | SORT: after T_Lost frames without a detection (1 in its experiments) | after more than 3 frames, though a bug kept dead tracks | after 1 second, only when the detector ran | longer occlusions; skipped frames no longer count against a track |
| Lost boxes | not covered | drawn until the track is removed | drawn for 0.1 seconds | how long to remember a track and how long to show a guess are different questions |
| Class | not covered | of the last detection | weighted majority of all detections | a detector changes its mind from frame to frame |

## Checks

Every pull request and every push to `main` runs lint, format, type and test checks ([workflow](.github/workflows/ci.yml)). A pull request may change the golden files in `tests/golden/data` only if its title is a `fix`, `feat` or `test` one. A [closed pull request](https://github.com/taylanates24/object_detection_and_tracking/pull/14) shows each check failing on purpose. The tests that need PyTorch run in a second job, `export`.

The coverage badge is not a measured value. It is the minimum that CI enforces for the package, `motkit/`: the tracker core, the detector and the program. The files that need a CUDA device are left out.

The title rule of the golden files also covers the accuracy baseline, `evaluation/baseline.json`.

To run the checks locally, with Python 3.12:

```bash
pip install -r requirements-dev.txt -c constraints.txt
pre-commit run --all-files   # lint, format and types
coverage run -m pytest       # tests
coverage report              # threshold of the tracker and the program
```

The tests of the TensorRT engine need a GPU, so CI does not run them. With `requirements-export.txt` and `requirements-tensorrt.txt` installed, `python -m pytest -m gpu -rs` runs them; [`tests/test_trt_engine.py`](tests/test_trt_engine.py) names the files the tests of the trained model need.

### The C++ version

A C++ version of the program is in `cpp/`. It runs the models that the Python program prepares on the GPU (D-FINE-S), with the same config file, the same definition files and the same engine file; `inference.py` runs the others. The frames are read and written in threads of their own, so the program does not wait for the codec; as in `inference.py`, one frame at most waits between each of them and the program, more only before the program with an engine of a batch. It gives the same numbers as the Python code, to the last bit, and on the same detections its `mp4v` output is the same video, byte by byte. `tests/cpp/` checks this: it runs small C++ programs, and the program itself with a GPU that is not there, and compares what they write with the golden files and with the Python code. It also compiles the GPU kernel of the resize, `motkit/detection/resize.cu`, for the CPU and compares its result with Pillow.

With `save_video_encoder: nvenc` in the config file, which may be left out otherwise, the C++ program writes H.264 with NVENC, the video encoder of NVIDIA GPUs, at half a bit per pixel and frame and with preset p4. The encoder gets the pixels that `mp4v` gets, converted with BT.601, and the file says so. It needs an NVIDIA GPU with NVENC and a driver of version 610 or newer, but no CUDA toolkit; without them the program stops with a message and does not fall back to `mp4v`. The Python program writes no such file, so `tests/cpp/test_nvenc.py`, which needs a GPU, compares the frames instead.

The C++ program can also run the model on several frames at once. The engine file says how many, so there is nothing to set in the config file. Set a fixed batch in the model, after making the FP16 copy if there is one, and build an engine of it:

```bash
python -m export.set_batch --input model.onnx --output model_b4.onnx --batch 4
python -m export.build_engine --input model_b4.onnx --output model_b4.engine
```

The program then takes that many frames, runs the model on them once, and tracks, draws and writes them in their order. A frame of a live source waits for the rest of its batch. A batch that is not full, at the end of a video or before a frame of another size, is run all the same. A frame in a given place of a batch gets the same outputs whatever the other frames are, but not quite the same in another place, or as from an engine of one image, so a box near the score threshold may differ. With FP16 the difference is larger than with FP32, and in a crowded scene the tracks and their ids can differ in many frames. `skip_frame` must be 0 with such an engine. The Python program, and the scripts that measure accuracy, run engines of one image only.

Use an engine of a batch only for a video file that is processed without an output video. Of the cases measured, only such a job got faster, and not at every resolution. Each frame also takes longer from its reading to its result, with a live source much longer.

Building it needs CMake 3.28, Ninja and a C++20 compiler. CMake downloads yaml-cpp 0.9.0. OpenCV 5.1.0, with the FFmpeg of the Python package, and GoogleTest 1.18.0 are built once by a script, which also needs make, nasm and pkg-config; CMake finds FFmpeg with pkg-config too. The script adds NVENC to FFmpeg, for which it downloads the headers of [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers) (MIT):

```bash
cpp/libraries.sh ~/sort-libraries   # takes a while
export SORT_LIBRARIES=~/sort-libraries
cd cpp && cmake --preset cpu && cmake --build --preset cpu && cd ..
ctest --test-dir cpp/build/cpu      # the threads
python -m pytest tests/cpp          # skipped if nothing is built
```

`-DSORT_VIDEO=OFF` leaves out the program and what else needs these libraries.

CI also runs these tests with AddressSanitizer and UndefinedBehaviorSanitizer (`--preset cpu-sanitize`) and those of the threads with ThreadSanitizer (`--preset cpu-tsan`), and checks the code with clang-format and clang-tidy 18.

The program itself needs the preset `gpu`, with the headers and libraries of CUDA 13 and NVRTC, the headers of TensorRT and the library of its Python package; [`cpp/gpu.cmake`](cpp/gpu.cmake) names the three folders.

```bash
cpp/build/gpu/inference --infer_cfg inference.yaml
```

For measurements it also takes `--record times.json`, which writes when every stage of every frame started and ended, `--real-time` and `--no-overlap`; `scripts/bench_program.py` passes them.

### Accuracy gate

CI runs the tracker on small synthetic scenes and compares HOTA, IDF1 and MOTA with the recorded values. Objects move on simple paths and the detector errors are random, so the scores cannot be compared with published benchmarks.

- A test fails if a score is not the recorded one, higher or lower. `python -m evaluation.update` records the new values and prints them next to the old ones.
- A pull request that records a lower score, in any scene, in the total or in the mean, needs a line `Accuracy drop: <reason>` in its description.

A [closed pull request](https://github.com/taylanates24/object_detection_and_tracking/pull/19) shows the gate stopping a change that lowers the accuracy: the first run fails the accuracy test; the second one, with the new values recorded, fails because no reason is given.

The metrics are implemented in `evaluation/metrics.py` and compared with [TrackEval](https://github.com/JonathonLuiten/TrackEval). The `trackeval` package on PyPI is a release of the [kovalp/TrackEval](https://github.com/kovalp/TrackEval) fork, not of the original author; it is not a dependency, and `tests/test_metrics.py` says how to run the comparison with it.

`scripts/bench_program.py` times the program itself on a video: it runs `inference.py` as it is and notes, from outside, when every stage of every frame started and ended, from decoding to encoding the output video. "read" and "write" are the times in which the program waits for a decoded frame and hands one over to be encoded. CUDA events split the work of the GPU into the copy to the GPU, the kernel that prepares the input if the program uses one, the model and the copy back. It reports p50 and p95 of each stage and of the latency of a frame, the frames a second, the part of the time that no stage explains, and the memory, CPU and GPU use of the run. It runs on Linux and waits until the GPU and the CPUs are free.

```bash
python -m scripts.bench_program --run models/dfine_s.yaml dfine_s_fp16.engine \
    --video video.mp4 --rounds 5 --output result.json
```

With `--compare-cpu` every case also takes turns with the input prepared on the CPU, and with `--compare-no-overlap` with each frame finished before the next one is read. With `--cost` the unchanged program runs beside the measured one, which tells what the measurement costs and checks that both write the same video.

With `--cpp cpp/build/gpu/inference` every case also takes turns with the C++ program, which notes the same stages on the same clock; no CUDA events are queued for either program then. With an engine of a batch the C++ program notes the stages of a run once, and each of its frames gets an equal part of that time. With `--real-time` the frames are taken at the rate of the video, as a live source gives them, without overlap, and the latency of a frame counts from the moment at which it is due.

## Project structure

```
motkit/                the package
  tracking/            the tracker: Kalman filter, matching, the life of the tracks
  detection/           the detector for exported models
  program.py           the program: detect, track and draw frame by frame
  config.py, video.py, drawing.py    its config file, its video files and its drawing
  video_threads.py     the threads that decode and encode
  config_checks.py     the checks of the keys and values of a YAML file
  cli.py               the command `motkit`
inference.py           runs the program
export/                the YOLOX network, its export to ONNX, the D-FINE graph change, the FP16 copy and the engine build
models/                what each model takes and gives
cpp/                   the C++ version of the program
  tracker/             the tracker as a library of its own
  examples/            a program that uses it
evaluation/            accuracy: synthetic scenes, metrics, recorded values, BDD100K evaluation, detector AP
tests/                 golden files, regression tests of old bugs, unit and end-to-end tests
inference.yaml         settings of the tracker, the detector and the video
scripts/               speed measurement of the tracker part, of the engines and of the program; the checks of the wheel
docs/                  the measured state of the first version
```

## The first version (2023)

The code of 2023 is at the [`v0-legacy`](https://github.com/taylanates24/object_detection_and_tracking/tree/v0-legacy) tag, with its own README and Dockerfile. The image was not built during the rewrite, and the default paths in that code expect the repository at `/workspaces/detection_and_tracking`, while the `docker run` command of its README mounts it at `/workspace`.

Its detector is a YOLOX-x, pre-trained on COCO and fine-tuned on BDD100K:

- [the trained checkpoint](https://drive.google.com/file/d/1_7Uu-Z1CWztFx4oymd6gypXsmJQemnN8/view?usp=share_link)
- [the input video, `tokyo_1.mp4`](https://drive.google.com/file/d/14MHmg6zaMcg3eqfgvhjzrYSWGczjMwIN/view?usp=share_link)

The resulting video, made with the first version:

[![Tokyo](https://img.youtube.com/vi/_3Grxz8vKVs/0.jpg)](https://www.youtube.com/watch?v=_3Grxz8vKVs)

If you want a more detailed explanation of Kalman Filter, TensorRT, SORT algorithm, Hungarian algorithm and how to fine-tune an mmdetection model on BDD100K dataset, you can read my blog posts on Medium. You can find example codes and reading lists as well. They describe the first version.

1) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 1 Training the Model](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-1-a353143187aa)

2) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 2 Converting The Model to TensorRT and Inference](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-2-b3c02379d38a)

3) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 3 Kalman Filter and SORT Algorithm](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-3-433d810ebc44)

## Credits

This project builds on the following work.

Papers:

1) [Optimized Object Tracking Technique Using Kalman Filter](https://arxiv.org/abs/2103.05467)

2) [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)

3) [BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651)

4) [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430), the network in `export/yolox.py`

5) [D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement](https://arxiv.org/abs/2410.13842), the model of `models/dfine_s_1280x736.yaml` and `models/dfine_s.yaml`

Repositories:

The first version of this project (`v0-legacy`) adapted code from these repositories. The tracker in `motkit/tracking/` was designed and written for this project from the papers above.

1) [kcg2015/Vehicle-Detection-and-Tracking](https://github.com/kcg2015/Vehicle-Detection-and-Tracking): parts of the tracking code of the first version (`tracker.py`, `process.py` and the `process_frame` function in `inference.py`) were adapted from this repository.

2) [abewley/sort](https://github.com/abewley/sort) (GPL-3.0): the SORT implementation by the authors of the paper. The function in `process.py` of the first version that assigned detections to trackers closely followed the structure of the one there.

3) [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection/tree/v2.28.1) (Apache-2.0): the model configs and the handling of the model output of the first version were copied or adapted from version 2.28.1. `export/yolox.py` was written for this project. Its layer names and structure follow the YOLOX of mmdetection, so that the checkpoints of mmdetection load into it; it contains no code of mmdetection.

4) [grimoire/mmdetection-to-tensorrt](https://github.com/grimoire/mmdetection-to-tensorrt) (Apache-2.0): the Dockerfile of the first version was partly adapted from theirs.
