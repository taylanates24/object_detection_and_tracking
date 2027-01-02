"""The C++ tracker is a library that builds, installs and is used on its own.

The tests build it and its example as a user does, with the flags of CMake and not
those of the tests.
"""

import platform
import re
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from motkit.config import KEEP_LOST
from motkit.tracking import Detections, Tracker
from tests.cpp.tools import tool

REPO = Path(__file__).parents[2]
LIBRARY = REPO / "cpp" / "tracker"
EXAMPLES = REPO / "cpp" / "examples"
STANDARD = ("linux-vdso", "libstdc++", "libm.", "libgcc_s", "libc.", "ld-linux")


def _run(*command: object) -> str:
    words = [str(word) for word in command]
    done = subprocess.run(words, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def _build(source: Path, build: Path, *settings: str) -> None:
    strict = "-DCMAKE_COMPILE_WARNING_AS_ERROR=ON"
    _run("cmake", "-S", source, "-B", build, "-G", "Ninja", strict, *settings)
    _run("cmake", "--build", build)


@pytest.fixture(scope="module")
def installed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The library, built from its folder alone and installed."""
    tool("track_boxes")  # skip if the C++ version is not built
    work = tmp_path_factory.mktemp("motkit")
    prefix = work / "installed"
    _build(LIBRARY, work / "build", f"-DCMAKE_INSTALL_PREFIX={prefix}")
    _run("cmake", "--install", work / "build")
    return prefix


def _example_output() -> str:
    """What `cpp/examples/track_boxes.cpp` does, with the Python tracker."""
    tracker = Tracker()
    lines = []
    for frame in range(12):
        moved = 6.0 * frame
        boxes = [[100, 100 + moved, 180, 160 + moved]]  # y1, x1, y2, x2
        scores, labels = [0.9], [2]
        if frame not in (5, 6):
            boxes.append([300, 400 - moved, 420, 450 - moved])
            scores, labels = [*scores, 0.8], [*labels, 0]
        found = Detections(np.array(boxes), np.array(scores), np.array(labels))
        tracks = tracker.update(None if frame == 8 else found, 1 / 30)
        shown = tracks.visible(KEEP_LOST)
        for number, (y1, x1, y2, x2), lost in zip(
            shown.ids, shown.boxes, shown.lost, strict=True
        ):
            sides = f"{x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f}"
            state = ", lost" if lost else ""
            lines.append(f"frame {frame}: id {number} at {sides}{state}\n")
    return "".join(lines)


def test_the_example_of_the_tests_does_what_python_does() -> None:
    assert _run(tool("track_boxes")) == _example_output()
    assert ", lost" in _example_output()


@pytest.mark.parametrize("way", ["find_package", "add_subdirectory"])
def test_the_example_builds_both_ways_and_needs_no_other_library(
    installed: Path, tmp_path: Path, way: str
) -> None:
    setting = {
        "find_package": f"-DCMAKE_PREFIX_PATH={installed}",
        "add_subdirectory": f"-DMOTKIT_SOURCE={LIBRARY}",
    }[way]

    _build(EXAMPLES, tmp_path, setting)

    program = tmp_path / "track_boxes"
    assert _run(program) == _example_output()
    linked = [Path(line.split()[0]).name for line in _run("ldd", program).splitlines()]
    assert [name for name in linked if not name.startswith(STANDARD)] == []


def test_only_the_public_header_is_installed(installed: Path) -> None:
    headers = [path.relative_to(installed) for path in installed.rglob("*.h")]

    assert headers == [Path("include/motkit/tracker.h")]


def test_every_symbol_of_the_library_is_in_its_namespace(installed: Path) -> None:
    """Names of a user such as `iou` or `Tracker` do not clash with those inside."""
    (library,) = installed.rglob("libmotkit_tracker.a")
    symbols = _run("nm", "-C", "--defined-only", "--extern-only", library)
    found = re.findall(r"^[0-9a-f]+ (\S) (.+)$", symbols, re.MULTILINE)

    ours = [name for kind, name in found if "motkit::" in name]
    assert any("motkit::Tracker::update" in name for name in ours)
    # Weak ones are the templates of the standard library that the compiler made.
    others = [
        name
        for kind, name in found
        if "motkit::" not in name
        and not (kind in "WVu" and ("std::" in name or name.startswith("DW.ref.")))
    ]
    assert others == []


@pytest.mark.parametrize(
    "flag", ["-ffast-math", "-funsafe-math-optimizations", "-ffinite-math-only"]
)
def test_flags_that_change_the_numbers_stop_the_build(
    tmp_path: Path, flag: str
) -> None:
    tool("track_boxes")  # skip if the C++ version is not built
    flags = f"-DCMAKE_CXX_FLAGS={flag}"
    _run("cmake", "-S", LIBRARY, "-B", tmp_path, "-G", "Ninja", flags)

    build = ["cmake", "--build", str(tmp_path)]
    done = subprocess.run(build, capture_output=True, text=True, timeout=600)

    assert done.returncode != 0
    assert "motkit must be built without -ffast-math" in done.stdout + done.stderr


def test_a_user_who_compiles_for_fma_gets_no_fused_operations(tmp_path: Path) -> None:
    """A fused a * b + c rounds once, and so gives other numbers than Python."""
    tool("track_boxes")  # skip if the C++ version is not built
    if platform.machine() != "x86_64":
        pytest.skip("the flag is one of x86-64")

    _build(LIBRARY, tmp_path, "-DCMAKE_CXX_FLAGS=-march=haswell")

    (library,) = tmp_path.rglob("libmotkit_tracker.a")
    code = _run("objdump", "-d", "--no-show-raw-insn", library)
    assert "vmulsd" in code  # it is compiled for such a processor
    assert re.findall(r"\bvfn?m(?:add|sub)\w*", code) == []


def test_the_code_of_the_readme_is_part_of_the_example() -> None:
    readme = (REPO / "README.md").read_text()
    blocks = re.findall(r"^```cpp\n(.*?)^```", readme, re.MULTILINE | re.DOTALL)
    example = (EXAMPLES / "track_boxes.cpp").read_text()

    assert blocks
    for block in blocks:
        assert textwrap.indent(block, "    ") in example
