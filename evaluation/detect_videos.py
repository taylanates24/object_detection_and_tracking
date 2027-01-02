"""Run the detector once on the frames of labelled videos and keep what it finds.

    python -m evaluation.detect_videos --frames DIR --labels DIR --videos LIST \\
        --model models/dfine_s.yaml --engine dfine_s.engine \\
        --built-from dfine_s.onnx --out DIR

`--frames` holds one folder of JPEG images per video and `--labels` one label file
per video, which names the frames of it in their order. `--videos` lists the videos,
one name per line. The detector is that of the program: with a `.engine` file
TensorRT on the GPU, with a `.onnx` file ONNX Runtime on the CPU. `--out` gets one
file per video (see `detection_files`) with every detection above `--score-thr`, so
that trackers can be compared without running the detector again.

A run that is started again skips the videos that are done.
"""

import argparse
import datetime
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

from evaluation.bdd100k import check_split
from evaluation.detection_files import (
    DATE,
    commit,
    file_sha256,
    read_video,
    video_path,
    write_meta,
    write_video,
)
from motkit.config import DetectorConfig
from motkit.detection.model import read_model
from motkit.program import Finder, load_detector
from motkit.tracking import Detections

log = logging.getLogger(__name__)


def video_names(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text().splitlines()]
    return [name for name in names if name]


def frame_names(label_file: Path) -> list[str]:
    """Return the names of the frames of a video, in their order."""
    content = json.loads(label_file.read_text())
    if [frame["frameIndex"] for frame in content] != list(range(len(content))):
        raise ValueError(f"{label_file.name}: the frames are not numbered 0, 1, 2, ...")
    return [frame["name"] for frame in content]


def frame_paths(folder: Path, names: list[str]) -> list[Path]:
    """Return the images of a video; the folder must hold exactly the named ones."""
    found = {path.name for path in folder.glob("*.jpg")}
    if found != set(names):
        raise SystemExit(
            f"{folder}: {len(set(names) - found)} of the {len(names)} labelled frames "
            f"are missing and {len(found - set(names))} images have no label."
        )
    return [folder / name for name in names]


def load_finder(model: str, engine: str, score_thr: float) -> Finder:
    """Return the detector of the program, or the same one on the CPU for ONNX."""
    if not engine.endswith(".onnx"):
        return load_detector(DetectorConfig(model, engine, score_thr))
    from export.onnx_engine import OnnxEngine  # needs ONNX Runtime
    from motkit.detection.detector import ModelDetector

    return ModelDetector(read_model(model), OnnxEngine(engine), score_thr)


def _detect(finder: Finder, paths: list[Path]) -> list[Detections]:
    found = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"cannot read the image {path}")
        found.append(finder.detect(image))
    return found


def _named(path: str | None) -> dict[str, str] | None:
    if path is None:
        return None
    return {"file": Path(path).name, "sha256": file_sha256(Path(path))}


def _tensorrt_version(engine: str) -> str | None:
    if engine.endswith(".onnx"):
        return None
    import tensorrt

    return str(tensorrt.__version__)


def _meta(args: argparse.Namespace) -> dict[str, Any]:
    """What made the detections of a run."""
    return {
        "model": _named(args.model),
        "engine": _named(args.engine),
        "built_from": _named(args.built_from),
        "tensorrt": _tensorrt_version(args.engine),
        "score_thr": args.score_thr,
        "classes_per_box": 1,
        "commit": commit(),
        DATE: datetime.date.today().isoformat(),
    }


def _is_done(out: Path, name: str, frames: int) -> bool:
    return video_path(out, name).is_file() and len(read_video(out, name)) == frames


def run(args: argparse.Namespace) -> None:
    check_split(args.labels, args.official_val)
    videos = video_names(args.videos)
    if not videos:
        raise SystemExit(f"{args.videos} names no video")
    args.out.mkdir(parents=True, exist_ok=True)
    write_meta(args.out, _meta(args))
    finder = load_finder(args.model, args.engine, args.score_thr)
    for number, name in enumerate(videos, start=1):
        names = frame_names(args.labels / f"{name}.json")
        if not _is_done(args.out, name, len(names)):
            paths = frame_paths(args.frames / name, names)
            write_video(args.out, name, _detect(finder, paths))
        log.info("%d of %d videos", number, len(videos))


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the detection with the arguments of the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=Path, required=True, help="folder per video")
    parser.add_argument("--labels", type=Path, required=True, help="folder of a split")
    parser.add_argument("--videos", type=Path, required=True, help="list of names")
    parser.add_argument("--model", required=True, help="the definition file of it")
    parser.add_argument("--engine", required=True, help="a .engine or a .onnx file")
    parser.add_argument("--built-from", help="the ONNX file of the engine, recorded")
    parser.add_argument("--out", type=Path, required=True, help="folder to write")
    parser.add_argument(
        "--score-thr", type=float, default=0.01, help="least score of a detection"
    )
    parser.add_argument(
        "--official-val", action="store_true", help="allow a val folder"
    )
    args = parser.parse_args(arguments)
    logging.basicConfig(format="%(levelname)s: %(message)s")
    log.setLevel(logging.INFO)
    run(args)


if __name__ == "__main__":
    main()
