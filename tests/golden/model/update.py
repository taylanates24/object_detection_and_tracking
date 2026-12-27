"""Rewrite the golden files of the model. Run it only when a change is intended.

    python -m tests.golden.model.update --model dfine_s_640.onnx --picture night.jpg
    python -m tests.golden.model.update --model dfine_s_640.onnx --sequence
    python -m tests.golden.model.update --model dfine_s_640.onnx --all

It prints how many lines were added and removed in each file; explain those changes
in the pull request.
"""

import argparse
import os
import sys
from pathlib import Path

from tests.golden.model import harness
from tests.golden.model.compare import SCORE_TOLERANCE, Record
from tests.golden.model.records import (
    PICTURES_CSV,
    SEQUENCE_CSV,
    lines_of,
    read_record,
)
from tests.golden.update import added_and_removed


def _write(path: Path, record: Record) -> None:
    old = path.read_text().splitlines() if path.exists() else []
    new = lines_of(record)
    with path.open("w", newline="\n") as file:
        file.writelines(line + "\n" for line in new)
    added, removed = added_and_removed(old, new)
    print(f"{path.name}: {added} lines added, {removed} removed")


def _write_pictures(model: str, names: list[str]) -> None:
    detector = harness.load_detector(model)
    record = read_record(PICTURES_CSV) if PICTURES_CSV.exists() else {}
    for name in names:
        record[name] = harness.record_picture(detector, name)
    kept = harness.picture_names()  # a removed picture leaves the file
    _write(PICTURES_CSV, {name: record[name] for name in kept if name in record})


def _check_scores(model: str) -> None:
    """Refuse a sequence with a score too near the threshold.

    Another CPU could put it on the other side, and the track would differ.
    """
    low = harness.load_detector(model, harness.SCORE_THR - SCORE_TOLERANCE)
    highest = harness.SCORE_THR + SCORE_TOLERANCE
    for number, frame in enumerate(harness.frames()):
        for score in low.detect(frame).scores:
            if score <= highest:
                raise SystemExit(
                    f"Frame {number} of the sequence has a score of {score:.5f}, too "
                    f"near the threshold of {harness.SCORE_THR}: change the sequence."
                )


def _write_sequence(model: str) -> None:
    _check_scores(model)
    _write(SEQUENCE_CSV, harness.record_sequence(harness.load_detector(model)))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rewrite golden files of the model.")
    parser.add_argument(
        "--model",
        default=os.environ.get(harness.MODEL_VARIABLE),
        help=f"the ONNX file; the default is {harness.MODEL_VARIABLE}",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--picture",
        action="append",
        choices=harness.picture_names(),
        help="repeatable",
    )
    target.add_argument("--sequence", action="store_true", help="the tracked sequence")
    target.add_argument("--all", action="store_true", help="every record")
    options = parser.parse_args(argv)
    if not options.model:
        parser.error(f"--model or {harness.MODEL_VARIABLE} must name the model file")
    return options


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if "CI" in os.environ:
        print("Refusing to rewrite golden files in CI.", file=sys.stderr)
        return 1
    if args.picture or args.all:
        _write_pictures(args.model, args.picture or harness.picture_names())
    if args.sequence or args.all:
        _write_sequence(args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
