"""`scripts/check_wheel.py` on archives made here."""

import zipfile
from pathlib import Path

import pytest

from scripts import check_wheel

INFO = "motkit-1.0.dist-info"


def _wheel(folder: Path, names: set[str]) -> Path:
    path = folder / "motkit-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, "")
    return path


def test_the_kernel_and_the_type_marker_are_files_of_the_package() -> None:
    tracked = check_wheel.tracked_files()

    assert {"motkit/py.typed", "motkit/detection/resize.cu"} <= tracked


def test_the_files_of_the_package_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    about = {f"{INFO}/{name}" for name in check_wheel.ABOUT}

    check_wheel.main([str(_wheel(tmp_path, check_wheel.tracked_files() | about))])

    assert "no other" in capsys.readouterr().out


def test_a_missing_file_and_one_too_many_are_named(tmp_path: Path) -> None:
    about = {f"{INFO}/{name}" for name in check_wheel.ABOUT - {"licenses/LICENSE"}}
    kernel = "motkit/detection/resize.cu"
    files = check_wheel.tracked_files() - {kernel} | about | {"tests/model.onnx"}

    with pytest.raises(SystemExit) as stopped:
        check_wheel.main([str(_wheel(tmp_path, files))])

    assert str(stopped.value).splitlines()[1:] == [
        f"missing: {INFO}/licenses/LICENSE",
        f"missing: {kernel}",
        "not expected: tests/model.onnx",
    ]
