"""Check that a wheel holds the files of the package, and no other file.

python -m scripts.check_wheel motkit-3.0.0-py3-none-any.whl

A file that `pyproject.toml` forgets is missing from the wheel without an error, and the
kernel of the GPU would only be missed on a computer with a GPU. The files are those
that Git tracks in `motkit/`.
"""

import argparse
import subprocess
import zipfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ABOUT = {  # in the folder *.dist-info
    "METADATA",
    "RECORD",
    "WHEEL",
    "entry_points.txt",
    "licenses/LICENSE",
    "top_level.txt",
}


def tracked_files() -> set[str]:
    """Return the files of the package in the repository."""
    listed = subprocess.run(
        ["git", "ls-files", "motkit"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return set(listed.stdout.split())


def differences(wheel: Path, expected: set[str]) -> list[str]:
    """Return a line for every file that is missing from the wheel or should not be."""
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    about = "-".join(wheel.name.split("-")[:2]) + ".dist-info"
    expected = expected | {f"{about}/{name}" for name in ABOUT}
    missing = [f"missing: {name}" for name in sorted(expected - names)]
    return missing + [f"not expected: {name}" for name in sorted(names - expected)]


def main(arguments: Sequence[str] | None = None) -> None:
    """Check the wheel named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheel", type=Path)
    wheel = parser.parse_args(arguments).wheel
    found = differences(wheel, tracked_files())
    if found:
        raise SystemExit(f"{wheel.name}:\n" + "\n".join(found))
    print(f"{wheel.name} holds the files of motkit/ and no other.")


if __name__ == "__main__":
    main()
