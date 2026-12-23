"""Rewrite the golden files. Run it only when a change of behaviour is intended.

    python -m tests.golden.update --scene long_loss
    python -m tests.golden.update --all

It prints how many lines were added and removed in each file; explain those changes
in the pull request.
"""

import argparse
import difflib
import os
import sys
from pathlib import Path

from tests.golden import harness
from tests.golden.scenes import SCENES


def added_and_removed(old: list[str], new: list[str]) -> tuple[int, int]:
    opcodes = difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
    changes = [codes for codes in opcodes if codes[0] != "equal"]
    added = sum(j2 - j1 for _, _, _, j1, j2 in changes)
    removed = sum(i2 - i1 for _, i1, i2, _, _ in changes)
    return added, removed


def _write(path: Path, lines: list[str]) -> None:
    old = harness.read_lines(path) if path.exists() else []
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="\n") as file:
        file.writelines(line + "\n" for line in lines)
    added, removed = added_and_removed(old, lines)
    print(f"{path.name}: {added} lines added, {removed} removed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rewrite golden files.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--scene", action="append", choices=sorted(SCENES), help="repeatable"
    )
    target.add_argument("--all", action="store_true", help="every scene")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if "CI" in os.environ:
        print("Refusing to rewrite golden files in CI.", file=sys.stderr)
        return 1
    for name in sorted(SCENES) if args.all else args.scene:
        _write(harness.input_path(name), harness.input_lines(SCENES[name]))
        _write(harness.golden_path(name), harness.record_scene(name))
        _write(harness.tracks_path(name), harness.record_scene_tracks(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
