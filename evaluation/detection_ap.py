"""The average precision of a detector on images with labels in the COCO format.

python -m evaluation.detection_ap --model models/yolox_x.yaml --onnx model.onnx \
    --labels labels.json --images folder

The classes of the labels and of the model are matched by their names. pycocotools
computes the average precision. `--onnx` runs the exported model with ONNX Runtime on
the CPU; `--engine` runs a TensorRT engine of it on the GPU instead. A box is a
detection of its best class, as in the program; --several-classes makes it one of
every class above the threshold, at most as many detections as the model has boxes.

An average over classes is printed with the number of classes in it: a class without a
label is not one of them. --without gives the average without some classes too, such as
one with so few labels that its AP is mostly chance.
"""

import argparse
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from motkit.detection.detector import Engine, ModelDetector
from motkit.detection.model import read_model
from motkit.program import Detector

log = logging.getLogger(__name__)


def check_labels(path: Path, labels: COCO, official_val: bool) -> None:
    """Stop before the official validation labels are used by accident."""
    source = labels.dataset.get("info", {}).get("source")
    named = "val" in path.resolve().parts or "val" in path.stem.split("_")
    if (source == "val" or named) and not official_val:
        raise SystemExit(
            f"{path} looks like the official validation split. Run it only when "
            "everything is final, with --official-val."
        )


def category_ids(labels: COCO, class_names: Sequence[str]) -> list[int]:
    """Return the category id of every class of the model, found by its name."""
    by_name = {one["name"]: one["id"] for one in labels.dataset["categories"]}
    missing = [name for name in class_names if name not in by_name]
    if missing:
        raise SystemExit(
            f"The labels have no category {', '.join(missing)}. They have "
            f"{', '.join(by_name)}."
        )
    return [by_name[name] for name in class_names]


def find_objects(
    detector: Detector, labels: COCO, folder: Path, ids: list[int]
) -> list[dict[str, Any]]:
    """Run the detector on every image of the labels.

    Returns the detections in the result format of COCO.
    """
    results: list[dict[str, Any]] = []
    images = labels.dataset["images"]
    for number, image in enumerate(images, start=1):
        path = folder / image["file_name"]
        frame = cv2.imread(str(path))
        if frame is None:
            raise SystemExit(f"cannot read the image {path}")
        found = detector.detect(frame)
        for box, score, label in zip(*found, strict=True):
            y1, x1, y2, x2 = box.tolist()
            results.append(
                {
                    "image_id": image["id"],
                    "category_id": ids[label],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                }
            )
        if number % 100 == 0:
            log.info("%d of %d images", number, len(images))
    return results


def average_precision(
    labels: COCO, results: list[dict[str, Any]], ids: list[int], names: Sequence[str]
) -> dict[str, float]:
    """Return the COCO average precision of the results.

    "AP" is the mean over IoU 0.50 to 0.95 and "AP50" at IoU 0.50, both over the
    classes that have a label; then the AP of each class, NaN without a label.
    """
    if not results:
        raise SystemExit("The detector found nothing in any image.")
    evaluation = COCOeval(labels, labels.loadRes(results), "bbox")
    evaluation.params.catIds = ids
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    # precision: IoU thresholds x recall points x classes x areas x detection limits
    precision = evaluation.eval["precision"][:, :, :, 0, -1]
    scores = {"AP": float(evaluation.stats[0]), "AP50": float(evaluation.stats[1])}
    for index, category in enumerate(ids):
        of_class = precision[:, :, evaluation.params.catIds.index(category)]
        valid = of_class[of_class > -1]
        scores[names[index]] = float(valid.mean()) if valid.size else float("nan")
    return scores


def _count(names: Sequence[str]) -> str:
    return f"({len(names)} {'class' if len(names) == 1 else 'classes'})"


def report(
    scores: dict[str, float], names: Sequence[str], without: Sequence[str]
) -> list[str]:
    """Return the lines to print for what `average_precision` gave.

    The averages say how many classes are in them. With `without`, the AP over the
    other classes follows.
    """
    labelled = [name for name in names if not math.isnan(scores[name])]
    lines = [
        f"{name:>16}: {100 * value:.2f}"
        + ("" if name in names else f" {_count(labelled)}")
        for name, value in scores.items()
    ]
    if without:
        kept = [name for name in labelled if name not in without]
        mean = (
            math.fsum(scores[name] for name in kept) / len(kept) if kept else math.nan
        )
        title = f"AP without {', '.join(without)}"
        lines.append(f"{title:>16}: {100 * mean:.2f} {_count(kept)}")
    return lines


def check_without(without: Sequence[str], names: Sequence[str]) -> None:
    """Stop if a class to leave out is not one of the model."""
    unknown = [name for name in without if name not in names]
    if unknown:
        raise SystemExit(
            f"The model has no class {', '.join(unknown)}. It has {', '.join(names)}."
        )


def load_engine(onnx: str | None, engine: str | None) -> Engine:
    """Return what runs the model: ONNX Runtime for `onnx`, else TensorRT."""
    # imported here, so that each way needs only its own packages
    if onnx is not None:
        from export.onnx_engine import OnnxEngine

        return OnnxEngine(onnx)
    from motkit.detection.trt_engine import TrtEngine

    assert engine is not None  # the command takes one of the two
    return TrtEngine(engine)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the measurement with the arguments of the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="the definition file of it")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", help="the exported model")
    source.add_argument("--engine", help="a TensorRT engine of it")
    parser.add_argument("--labels", type=Path, required=True, help="COCO JSON file")
    parser.add_argument("--images", type=Path, required=True, help="their folder")
    parser.add_argument(
        "--score-thr", type=float, default=0.001, help="least score of a detection"
    )
    parser.add_argument(
        "--several-classes",
        action="store_true",
        help="a box may be a detection of more than one class",
    )
    parser.add_argument(
        "--without",
        action="append",
        default=[],
        metavar="CLASS",
        help="give the AP without this class too; may be repeated",
    )
    parser.add_argument(
        "--official-val", action="store_true", help="allow the validation split"
    )
    options = parser.parse_args(arguments)
    logging.basicConfig(format="%(levelname)s: %(message)s")
    log.setLevel(logging.INFO)

    labels = COCO(str(options.labels))
    check_labels(options.labels, labels, options.official_val)
    model = read_model(options.model)
    check_without(options.without, model.classes)
    ids = category_ids(labels, model.classes)
    engine = load_engine(options.onnx, options.engine)
    detector = ModelDetector(model, engine, options.score_thr, options.several_classes)
    results = find_objects(detector, labels, options.images, ids)
    scores = average_precision(labels, results, ids, model.classes)
    print("\n".join(report(scores, model.classes, options.without)))


if __name__ == "__main__":
    main()
