# Real-Time Object Detection and Tracking with SORT Algorithm, Kalman Filter and TensorRT

[![CI](https://github.com/taylanates24/object_detection_and_tracking/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/taylanates24/object_detection_and_tracking/actions/workflows/ci.yml)
[![coverage](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftaylanates24%2Fobject_detection_and_tracking%2Fmain%2Fpyproject.toml&query=%24.tool.coverage.report.fail_under&label=coverage&prefix=%E2%89%A5%20&suffix=%25&color=brightgreen)](pyproject.toml)

> **Note:** This project is being rewritten step by step. The original 2023 version is available at the [`v0-legacy`](https://github.com/taylanates24/object_detection_and_tracking/tree/v0-legacy) tag.

In this repository, a COCO pre-trained YOLOX-x model is finetuned on BDD100K dataset. You can fine-tune any model that can be converted to tensorrt using the mmdetection-to-tensorrt repository. You can find a detailed expalanation about how to fine-tune an mmdetection model on a custom dataset in my medium blogpost:

[Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 1 Training the Model](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-1-a353143187aa)

The resulting video, made with the first version:

[![Tokyo](https://img.youtube.com/vi/_3Grxz8vKVs/0.jpg)](https://www.youtube.com/watch?v=_3Grxz8vKVs)



## Project Structure
```bash

object_detection_and_tracking/
├── README.md
├── .github/workflows/ci.yml
├── configs/
│   ├── LICENSE
│   ├── _base_/
│   │    ├── schedules/
│   │    │   └── schedule_1x.py
│   │    └── default_runtime.py
│   ├── yolox_s_8x8_300e_coco.py
│   └── yolox_x_8x8_300e_coco.py
├── docker/
│   └── Dockerfile
├── docs/
│   └── baseline.md
├── evaluation/
│   ├── baseline.json
│   ├── bdd100k.py
│   ├── bdd100k_eval.py
│   ├── bootstrap.py
│   ├── drops.py
│   ├── metrics.py
│   ├── replay.py
│   ├── runner.py
│   ├── scenes.py
│   └── update.py
├── scripts/
│   └── bench_tracker.py
├── tests/
│   ├── golden/
│   ├── regression/
│   └── test_*.py
├── tracking/
│   ├── kalman.py
│   ├── matching.py
│   └── tracker.py
├── LICENSE
├── config.py            # reads and checks inference.yaml
├── constraints.txt
├── convert_tensorrt.py
├── detector.py          # the TensorRT model of YOLOX
├── drawing.py           # boxes, track ids and texts
├── inference.py         # the program: detect, track and draw frame by frame
├── inference.yaml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-legacy.txt
└── video.py             # reads and writes video files
```

## Getting Started
To get started, follow these steps:

1- Clone this repository to your local machine.

```
git clone https://github.com/taylanates24/object_detection_and_tracking.git
```
> **Note:** The Docker image is for the [`v0-legacy`](https://github.com/taylanates24/object_detection_and_tracking/tree/v0-legacy) tag only.

2 - Build a docker image and create a container from docker image  (recommended)

```
docker build -t track:v1 -f docker/Dockerfile .
```

```
docker run -v $(pwd):/workspace -it --rm --ipc host track:v1
```

3 - Download my trained YOLOX-x model on BDD100K dataset (32.7 box-AP) in the following link:

[YOLOX-x 32.7 box-AP](https://drive.google.com/file/d/1_7Uu-Z1CWztFx4oymd6gypXsmJQemnN8/view?usp=share_link)

4 - Download the input video in the following link:

[tokyo.mp4](https://drive.google.com/file/d/14MHmg6zaMcg3eqfgvhjzrYSWGczjMwIN/view?usp=share_link)

5 - Convert the trained mmdetection model to TensorRT:

```
python3 convert_tensorrt.py --config configs/yolox_x_8x8_300e_coco.py --checkpoint /path/to/checkpoint_file --save_path /save/path --device 'cuda:0' --fp16 True

```

6 - Modify the configuration file inference.yaml to match your hyperparameters and input paths. A relative path is taken from the folder you run the program in.


7 - Start inference by running the following code :

```
python3 inference.py --infer_cfg inference.yaml
```

## The program

`inference.py` reads `inference.yaml`, detects and tracks the objects of the input video and, with `save_video: true`, writes a video of the same size and frame rate. Every box is drawn with its class, the id of its track and its score; the colour follows the id, so an object that changes its id changes its colour (ten colours, then they start over). Sound is not copied.

The program stops with a message before it loads the model if a key of the config file is unknown, missing or of the wrong type, if the input video cannot be opened, or if the output could not be written: the folder is not there, there is no right to write, or the output is the input video. At the end it logs how many frames it read and the mean time to detect, track and draw one, and it warns about detections that the tracker could not use and about a video that ended before the number of frames its header states.

### Using your own detector

A detector is anything with the names of its classes and a `detect` method, the `Detector` protocol of `inference.py`. `run` calls the function you give it with the `detector` section of the config file, once the files are checked. This example finds nothing; replace the body of `detect` with your model:

```python
import numpy as np

from config import read_config
from inference import run
from tracking import Detections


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

The three keys of the `detector` section must be in the file even if your detector does not use them.

## The Algorithm

The papers and repositories behind this code are listed under [Credits](#credits).

The detector is a TensorRT module of YOLOX-x. For every frame, `tracking.Tracker`:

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

The tracker can be used on its own. Boxes are `y1, x1, y2, x2`:

```python
from tracking import Detections, Tracker

tracker = Tracker()
tracks = tracker.update(Detections(boxes, scores, labels), dt=1 / fps)
shown = tracks.visible(keep_lost=0.1)  # shown.ids, shown.boxes, shown.labels
```

`None` in place of the detections means that the detector did not run on the frame.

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

### Results on the synthetic scenes

The [synthetic scenes](#accuracy-gate) catch regressions; they do not measure accuracy on real video.

| All 13 scenes, summed | HOTA | IDF1 | MOTA |
|---|---|---|---|
| First version | 64.1 | 66.7 | 71.9 |
| First version with its bugs fixed | 88.9 | 95.3 | 93.5 |
| This version | 90.1 | 96.2 | 94.0 |

The first version stops with an error in two of the scenes. Against the fixed first version, the total is up and three scenes are worse:

- `false_boxes` (MOTA 94.4 → 86.4): a track now waits a second for its next detection, so a second false box can confirm it, and the lower threshold lets one do so more easily.
- `jitter` (IDF1 97.5 → 94.5): a track whose object has left waits long enough, and matches loosely enough, to be taken over by a new object. MOTA counts no identity switch for this, IDF1 does. Either old value alone avoids it.
- `missed`, slightly (IDF1 94.1 → 92.9): the lower threshold.

If you want a more detailed explanation of Kalman Filter, TensorRT, SORT algorithm, Hungarian algorithm and how to fine-tune an mmdetection model on BDD100K dataset, you can read my blog posts on Medium. You can find example codes and reading lists as well. They describe the first version.

1) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 1 Training the Model](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-1-a353143187aa)

2) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 2 Converting The Model to TensorRT and Inference](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-2-b3c02379d38a)

3) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 3 Kalman Filter and SORT Algorithm](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-3-433d810ebc44)

## Checks

Every pull request and every push to `main` runs lint, format, type and test checks ([workflow](.github/workflows/ci.yml)). A pull request may change the golden files in `tests/golden/data` only if its title is a `fix`, `feat` or `test` one. A [closed pull request](https://github.com/taylanates24/object_detection_and_tracking/pull/14) shows each check failing on purpose.

The coverage badge is not a measured value. It is the minimum that CI enforces for the tracker core, the `tracking/` package, and for the program: `config.py`, `drawing.py`, `inference.py` and `video.py`.

The title rule of the golden files also covers the accuracy baseline, `evaluation/baseline.json`.

To run the checks locally, with Python 3.12:

```bash
pip install -r requirements-dev.txt -c constraints.txt
pre-commit run --all-files   # lint, format and types
coverage run -m pytest       # tests
coverage report              # threshold of the tracker and the program
```

### Accuracy gate

CI runs the tracker on small synthetic scenes and compares HOTA, IDF1 and MOTA with the recorded values. The scenes catch regressions; they do not measure accuracy on real video. Objects move on simple paths and the detector errors are random, so the scores cannot be compared with published benchmarks.

- A test fails if a score is not the recorded one, higher or lower. `python -m evaluation.update` records the new values and prints them next to the old ones.
- A pull request that records a lower score, in any scene, in the total or in the mean, needs a line `Accuracy drop: <reason>` in its description.

A [closed pull request](https://github.com/taylanates24/object_detection_and_tracking/pull/19) shows the gate stopping a change that lowers the accuracy: the first run fails the accuracy test; the second one, with the new values recorded, fails because no reason is given.

The metrics are implemented in `evaluation/metrics.py` and compared with [TrackEval](https://github.com/JonathonLuiten/TrackEval). The `trackeval` package on PyPI is a release of the [kovalp/TrackEval](https://github.com/kovalp/TrackEval) fork, not of the original author; it is not a dependency, and `tests/test_metrics.py` says how to run the comparison with it.

## Credits

This project builds on the following work.

Papers:

1) [Optimized Object Tracking Technique Using Kalman Filter](https://arxiv.org/abs/2103.05467)

2) [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)

3) [BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651)

Repositories:

The first version of this project (`v0-legacy`) adapted code from these repositories. The tracker in `tracking/` was designed and written for this project from the papers above.

1) [kcg2015/Vehicle-Detection-and-Tracking](https://github.com/kcg2015/Vehicle-Detection-and-Tracking): parts of the tracking code of the first version (`tracker.py`, `process.py` and the `process_frame` function in `inference.py`) were adapted from this repository.

2) [abewley/sort](https://github.com/abewley/sort) (GPL-3.0): the SORT implementation by the authors of the paper. The function in `process.py` of the first version that assigned detections to trackers closely followed the structure of the one there.

The program still uses code from [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection/tree/v2.28.1) (Apache-2.0): the model configs in `configs/` and the handling of the model output in `detector.py` are copied or adapted from version 2.28.1. The licence text is in [configs/LICENSE](configs/LICENSE).

`docker/Dockerfile` is partly adapted from the one in [grimoire/mmdetection-to-tensorrt](https://github.com/grimoire/mmdetection-to-tensorrt) (Apache-2.0). The licence file of that project, with its own copyright line, is in [docker/LICENSE](docker/LICENSE).
