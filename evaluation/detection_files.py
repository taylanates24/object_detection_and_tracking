"""The detections of a video in a file, so that a detector runs once, trackers often.

One `.npz` per video:

    boxes    float32 (n, 4)  y1, x1, y2, x2 in pixels of the image
    scores   float32 (n,)
    labels   uint8   (n,)
    offsets  int32   (frames + 1,); frame i has the rows offsets[i]:offsets[i + 1]

`meta.json` next to them says what made them. The files are made from the images of a
data set: keep them out of the repository.
"""

import hashlib
import json
import os
import subprocess
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from motkit.tracking import Detections

ROOT = Path(__file__).resolve().parents[1]
META = "meta.json"
DATE = "date"  # of `meta.json`: the one entry that two parts of a run may differ in
TYPES = {
    "boxes": np.float32,
    "scores": np.float32,
    "labels": np.uint8,
    "offsets": np.int32,
}


def commit() -> str:
    """Return the commit of this tree, with "+changes" if it is not clean."""

    def git(*command: str) -> str:
        return subprocess.run(
            ["git", *command], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()

    head = git("rev-parse", "--verify", "--quiet", "HEAD") or "unknown"
    return head + ("+changes" if git("status", "--porcelain") else "")


def file_sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def video_path(folder: Path, name: str) -> Path:
    return folder / f"{name}.npz"


def _joined(frames: Sequence[Detections]) -> dict[str, Any]:
    counts = [len(frame.scores) for frame in frames]
    labels = np.concatenate([np.zeros(0, dtype=int), *(f.labels for f in frames)])
    if labels.size and not (labels.min() >= 0 and labels.max() <= 255):
        raise ValueError("a label does not fit in a byte")
    boxes = np.concatenate([np.zeros((0, 4)), *(f.boxes for f in frames)])
    scores = np.concatenate([np.zeros(0), *(f.scores for f in frames)])
    columns = {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "offsets": np.cumsum([0, *counts]),
    }
    return {name: value.astype(TYPES[name]) for name, value in columns.items()}


def write_video(folder: Path, name: str, frames: Sequence[Detections]) -> None:
    """Write the detections of every frame of a video.

    The file appears under its name only when it is complete.
    """
    part = folder / f"{name}.part"
    with open(part, "wb") as file:
        np.savez(file, **_joined(frames))
    os.replace(part, video_path(folder, name))


def _load(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path) as data:
            return {name: data[name] for name in data.files}
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"{path}: cannot read the detections: {error}") from None


def _is_sound(columns: dict[str, np.ndarray]) -> bool:
    """Whether the arrays have the types and the shapes of the format."""
    if set(columns) != set(TYPES):
        return False
    if any(columns[name].dtype != kind for name, kind in TYPES.items()):
        return False
    boxes, scores = columns["boxes"], columns["scores"]
    labels, offsets = columns["labels"], columns["offsets"]
    if scores.ndim != 1 or offsets.ndim != 1 or not len(offsets):
        return False
    rows = len(scores)
    if boxes.shape != (rows, 4) or labels.shape != (rows,):
        return False
    ends = offsets[0] == 0 and offsets[-1] == rows
    return bool(ends and (np.diff(offsets) >= 0).all())


def read_video(folder: Path, name: str) -> list[Detections]:
    """Return the detections of every frame; a file that is not sound stops."""
    path = video_path(folder, name)
    columns = _load(path)
    if not _is_sound(columns):
        raise SystemExit(f"{path}: not a detection file of this format")
    boxes, scores, labels, offsets = (columns[name] for name in TYPES)
    spans = [
        slice(start, end) for start, end in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    return [
        Detections(boxes[span], scores[span], labels[span].astype(int))
        for span in spans
    ]


def read_meta(folder: Path) -> dict[str, Any]:
    path = folder / META
    if not path.is_file():
        raise SystemExit(f"{folder}: there is no {META}; not a folder of detections")
    meta: dict[str, Any] = json.loads(path.read_text())
    return meta


def write_meta(folder: Path, meta: dict[str, Any]) -> None:
    """Write `meta.json`, or stop if the folder holds the detections of another run.

    A run that is started again goes on in its folder only with the same model,
    engine, threshold and code.
    """
    if not (folder / META).is_file():
        (folder / META).write_text(json.dumps(meta, indent=1) + "\n")
        return
    before = read_meta(folder)
    other = sorted(
        key for key in {*before, *meta} - {DATE} if before.get(key) != meta.get(key)
    )
    if other:
        raise SystemExit(
            f"{folder} holds detections of another run: {', '.join(other)} differ. "
            "Give another folder."
        )


def digest(folder: Path, names: Sequence[str]) -> str:
    """A SHA-256 over the detections of the videos, whatever their file looks like."""
    sha = hashlib.sha256()
    for name in names:
        sha.update(name.encode())
        for frame in read_video(folder, name):
            sha.update(len(frame.scores).to_bytes(4, "little"))
            for column, kind in zip(frame, TYPES.values(), strict=False):
                sha.update(column.astype(kind).tobytes())
    return sha.hexdigest()
