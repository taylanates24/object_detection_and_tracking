"""Read and write the recorded boxes, CSV lines without a header.

    key,id,label,score,y1,x1,y2,x2

The key names a picture or a frame. The id is that of the track, and 0 for the
detections of a picture.
"""

from pathlib import Path

import numpy as np

from tests.golden.model.compare import Boxes, Record

DATA_DIR = Path(__file__).parents[1] / "data" / "model"
PICTURES_CSV = DATA_DIR / "pictures.csv"
SEQUENCE_CSV = DATA_DIR / "sequence.csv"


def lines_of(record: Record) -> list[str]:
    lines = []
    for key, found in record.items():
        for number, label, score, box in zip(*found, strict=True):
            edges = ",".join(f"{value:.4f}" for value in box)
            lines.append(f"{key},{number},{label},{score:.6f},{edges}")
    return lines


def _boxes_of(rows: list[list[str]]) -> Boxes:
    return Boxes(
        np.array([int(row[0]) for row in rows]),
        np.array([int(row[1]) for row in rows]),
        np.array([float(row[2]) for row in rows]),
        np.array([[float(value) for value in row[3:]] for row in rows]),
    )


def record_of(lines: list[str]) -> Record:
    rows: dict[str, list[list[str]]] = {}
    for line in lines:
        key, *fields = line.split(",")
        rows.setdefault(key, []).append(fields)
    return {key: _boxes_of(of_key) for key, of_key in rows.items()}


def read_record(path: Path) -> Record:
    return record_of(path.read_text().splitlines())
