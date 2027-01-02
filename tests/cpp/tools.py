"""The programs of `cpp/tools`, called from Python.

They only print results; what is right is decided here, by the same golden files and
the Python code. `SORT_CPP_TOOLS` names the directory of the built programs, and
`SORT_CPP_GPU_TOOLS` that of those that need a GPU. Without them the tests of this
directory are skipped where nothing is built.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from motkit.tracking import Detections, TrackerConfig, Tracks

BUILD_DIR = Path(__file__).parents[2] / "cpp" / "build"
KEEP_LOST = 0.1  # seconds


def _built(name: str, variable: str, usual: Path) -> str:
    """Return the path of a program in the directory that the variable names."""
    named = os.environ.get(variable)
    path = Path(named or usual) / name
    if not path.is_file():
        if named:  # it was asked for, so a missing program is an error
            pytest.fail(f"{path} is not built")
        pytest.skip("the C++ version is not built")
    return str(path)


def tool(name: str) -> str:
    """Return the path of a built program."""
    return _built(name, "SORT_CPP_TOOLS", BUILD_DIR / "cpu")


def gpu_tool(name: str) -> str:
    """Return the path of a built program that needs a GPU."""
    return _built(name, "SORT_CPP_GPU_TOOLS", BUILD_DIR / "gpu")


def run_tool(name: str, *arguments: object, data: bytes = b"") -> bytes:
    """Run a program with `data` as its input and return what it writes."""
    command = [tool(name), *(str(argument) for argument in arguments)]
    done = subprocess.run(command, input=data, capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode()
    return done.stdout


def _lines(detections: Detections | None, dt: float) -> str:
    if detections is None:
        return f"{float(dt)!r} -1\n"
    lines = [f"{float(dt)!r} {len(detections.boxes)}"]
    for box, score, label in zip(*detections, strict=True):
        sides = " ".join(repr(float(side)) for side in box)
        lines.append(f"{sides} {int(label)} {float(score)!r}")
    return "\n".join(lines) + "\n"


class CppTracker:
    """The C++ tracker with the interface of `tracking.Tracker`.

    It runs in a process of its own, which gets one frame at a time.
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.dropped_detections = 0
        self.shown = np.zeros(0, dtype=bool)  # what `visible(KEEP_LOST)` returned
        limits = self.config.iou_threshold, self.config.min_hits, self.config.max_age
        self._process = subprocess.Popen(
            [tool("track"), *(str(value) for value in (*limits, KEEP_LOST))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def __enter__(self) -> "CppTracker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> int:
        """End the process and return its exit code."""
        self._process.communicate()
        return self._process.returncode

    def update(self, detections: Detections | None, dt: float) -> Tracks:
        """Advance by one frame, as `Tracker.update` does."""
        assert self._process.stdin and self._process.stdout
        self._process.stdin.write(_lines(detections, dt))
        self._process.stdin.flush()
        first = self._process.stdout.readline().split()
        assert first, "the C++ tracker ended"
        count, self.dropped_detections = (int(word) for word in first)
        rows = [self._process.stdout.readline().split() for _ in range(count)]
        table = np.array(rows, dtype=object).reshape(count, 11)
        self.shown = table[:, 10].astype(int).astype(bool)
        return Tracks(
            ids=table[:, 0].astype(int),
            boxes=table[:, 1:5].astype(float),
            scores=table[:, 6].astype(float),
            labels=table[:, 5].astype(int),
            confirmed=table[:, 7].astype(int).astype(bool),
            lost=table[:, 8].astype(int).astype(bool),
            age=table[:, 9].astype(float),
            dt=dt,
        )
