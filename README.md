# Real-Time Object Detection and Tracking with SORT Algorithm, Kalman Filter and TensorRT

[![CI](https://github.com/taylanates24/object_detection_and_tracking/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/taylanates24/object_detection_and_tracking/actions/workflows/ci.yml)
[![core coverage](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftaylanates24%2Fobject_detection_and_tracking%2Fmain%2Fpyproject.toml&query=%24.tool.coverage.report.fail_under&label=core%20coverage&prefix=%E2%89%A5%20&suffix=%25&color=brightgreen)](pyproject.toml)

> **Note:** This project is being rewritten step by step. The original 2023 version is available at the [`v0-legacy`](https://github.com/taylanates24/object_detection_and_tracking/tree/v0-legacy) tag.

In this repository, a COCO pre-trained YOLOX-x model is finetuned on BDD100K dataset. You can fine-tune any model that can be converted to tensorrt using the mmdetection-to-tensorrt repository. You can find a detailed expalanation about how to fine-tune an mmdetection model on a custom dataset in my medium blogpost:

[Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 1 Training the Model](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-1-a353143187aa)

The resulting video:

[![Tokyo](https://img.youtube.com/vi/_3Grxz8vKVs/0.jpg)](https://www.youtube.com/watch?v=_3Grxz8vKVs)



## Project Structure
```bash

object_detection_and_tracking/
├── README.md
├── .github/workflows/ci.yml
├── configs/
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
├── LICENSE
├── constraints.txt
├── convert_tensorrt.py
├── detector.py
├── inference.py
├── inference.yaml
├── process.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-legacy.txt
├── tracker.py
└── utils.py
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

6 - Modify the configuration file inference.yaml to match your hyperparameters and input paths.


7 - Start inference by running the following code :

```
python3 inference.py --infer_cfg inference.yaml
```

## The Algorithm

The papers and repositories behind this code are listed under [Credits](#credits).

The overall algorithm is as follows:

![overall algorithm](pics/SORT.jpg)

In this flowchart:
    
`Association` is the Hungarian algorithm which matches detectors and trackers using an intersection over union (IOU) matrix.

`Detection` is a TensorRT module of YOLOX-x model.

`min_hits` is how many times a track has to be matched with a detection before its box is drawn. A track is created for every unmatched detection at once; the frame that creates it does not count, and the matches do not have to be in consecutive frames. The aim is to hide false positives. It can be changed in `inference.yaml`.

`max_age` is the number of consecutive frames that a tracked object cannot be detected. That means the object may go out of frame. After `max_age`, the tracker is deleted.

You can also skip the detection part with `skip_frame`. This is the number of frames that passes to tracker without detection in order to decrease inference time. Skipped frames count towards `max_age`, so `skip_frame` must not be larger than `max_age`; `inference.py` stops with a message if it is.

If you want a more detailed explanation of Kalman Filter, TensorRT, SORT algorithm, Hungarian algorithm and how to fine-tune an mmdetection model on BDD100K dataset, you can read my blog posts on Medium. You can find example codes and reading lists as well.

1) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 1 Training the Model](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-1-a353143187aa)

2) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 2 Converting The Model to TensorRT and Inference](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-2-b3c02379d38a)

3) [Real-Time Object Detection And Tracking With TensorRT, Kalman Filter, and SORT Algorithm: Part 3 Kalman Filter and SORT Algorithm](https://medium.com/@taylan.ates417311/real-time-object-detection-and-tracking-with-tensorrt-kalman-filter-and-sort-algorithm-part-3-433d810ebc44)

## Checks

Every pull request and every push to `main` runs lint, format, type and test checks ([workflow](.github/workflows/ci.yml)). A pull request may change the golden files in `tests/golden/data` only if its title is a `fix`, `feat` or `test` one. A [closed pull request](https://github.com/taylanates24/object_detection_and_tracking/pull/14) shows each check failing on purpose.

The coverage badge is not a measured value. It is the minimum that CI enforces for the tracker core: `tracker.py`, `process.py` and `utils.py`.

The title rule of the golden files also covers the accuracy baseline, `evaluation/baseline.json`.

To run the checks locally, with Python 3.12:

```bash
pip install -r requirements-dev.txt -c constraints.txt
pre-commit run --all-files   # lint, format and types
coverage run -m pytest       # tests
coverage report              # threshold of the tracker core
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

Repositories:

1) [kcg2015/Vehicle-Detection-and-Tracking](https://github.com/kcg2015/Vehicle-Detection-and-Tracking): parts of the tracking code (`tracker.py`, `process.py` and the `process_frame` function in `inference.py`) are adapted from this repository.

2) [abewley/sort](https://github.com/abewley/sort) (GPL-3.0): the SORT implementation by the authors of the paper. The function in `process.py` that assigns detections to trackers closely follows the structure of the one there.

3) [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection/tree/v2.28.1) (Apache-2.0): the model configs in `configs/` and the handling of the model output in `detector.py` are copied or adapted from version 2.28.1. The licence text is in [configs/LICENSE](configs/LICENSE).

4) [grimoire/mmdetection-to-tensorrt](https://github.com/grimoire/mmdetection-to-tensorrt) (Apache-2.0): parts of `docker/Dockerfile` are adapted from the Dockerfile in this repository. Its licence file, with its own copyright line, is in [docker/LICENSE](docker/LICENSE).
