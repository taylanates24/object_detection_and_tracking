"""Compare two accuracy reports, as `evaluation/baseline.json` holds them.

    BODY="<pull request description>" python -m evaluation.drops OLD.json NEW.json

This fails if a recorded score went down and the description has no line
`Accuracy drop: <reason>`. CI compares the file of the base branch with the one of
the pull request. Only the standard library is used.
"""

import json
import os
import re
import sys
from pathlib import Path

FRACTIONS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")  # shown in percent
TOLERANCE = 1e-6  # for the way a float is written; the tracker is deterministic
GATED = ("HOTA", "IDF1", "MOTA")  # a lower one needs a reason
REASON = re.compile(r"^Accuracy drop:[ \t]*(\S.*)$", re.MULTILINE)


def shown(key: str, value: object) -> str:
    if key in FRACTIONS and value is not None:
        return f"{100 * value:.4f}"
    return str(value)


def rows(report: dict) -> dict[str, dict]:
    """Return the scenes of a report, followed by its total and its mean."""
    return {**report["scenes"], "total": report["total"], "mean": report["mean"]}


def _differ(old: object, new: object) -> bool:
    if isinstance(old, float) and isinstance(new, float):
        return abs(old - new) > TOLERANCE
    return old != new


def _row_differences(name: str, old: dict, new: dict) -> list[str]:
    return [
        f"{name} {key}: {shown(key, old.get(key))} -> {shown(key, new.get(key))}"
        for key in {**old, **new}
        if _differ(old.get(key), new.get(key))
    ]


def differences(recorded: dict, measured: dict) -> list[str]:
    """Return one line for every value that is not the recorded one."""
    lines = _row_differences("settings", recorded["settings"], measured["settings"])
    old, new = rows(recorded), rows(measured)
    for name in {**old, **new}:
        if name not in new:
            lines.append(f"{name}: recorded, but not measured any more")
        elif name not in old:
            lines.append(f"{name}: measured, but not recorded yet")
        else:
            lines += _row_differences(name, old[name], new[name])
    return lines


def _lower(name: str, old: dict, new: dict) -> list[str]:
    return [
        f"{name} {key}: {shown(key, old[key])} -> {shown(key, new[key])}"
        for key in GATED
        if new[key] < old[key] - TOLERANCE
    ]


def drops(old: dict, new: dict) -> list[str]:
    """Return one line for everything that counts as a lower accuracy.

    A scene that was removed counts, and one with a different input, because its
    scores cannot be compared. The total and the mean are compared only if both
    reports have the same scenes.
    """
    lines = []
    for name, scene in old["scenes"].items():
        other = new["scenes"].get(name)
        if other is None:
            lines.append(f"{name}: the scene was removed")
        elif other["input_sha256"] != scene["input_sha256"]:
            lines.append(f"{name}: the input changed, its scores cannot be compared")
        else:
            lines += _lower(name, scene, other)
    if old["scenes"].keys() == new["scenes"].keys():
        lines += _lower("total", old["total"], new["total"])
        lines += _lower("mean", old["mean"], new["mean"])
    return lines


def reason_in(description: str) -> str | None:
    found = REASON.search(description.replace("\r", ""))
    return found[1] if found else None


def main(paths: list[str]) -> int:
    old, new = (json.loads(Path(path).read_text()) for path in paths)
    added = sorted(new["scenes"].keys() - old["scenes"].keys())
    if added:
        print(f"Scenes were added ({', '.join(added)}): total and mean not compared.")
    lines = drops(old, new)
    if not lines:
        print("No recorded score went down.")
        return 0
    print("\n".join(lines))
    reason = reason_in(os.environ.get("BODY", ""))
    if reason:
        print(f"Reason given: {reason}")
        return 0
    print(
        "::error::The accuracy went down. Give the reason in the description of the "
        "pull request, on a line of its own: 'Accuracy drop: <reason>'."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
