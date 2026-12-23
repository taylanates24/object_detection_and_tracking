"""Record the accuracy again, after an intended change.

    python -m evaluation.update

It rewrites `evaluation/baseline.json` and prints the scores before and after, to be
pasted into the description of the pull request.
"""

import json
import os
import sys
from pathlib import Path

from evaluation.drops import TOLERANCE, differences, rows
from evaluation.runner import measure

BASELINE = Path(__file__).with_name("baseline.json")
COLUMNS = ("HOTA", "IDF1", "MOTA")


def _cell(old: float | None, new: float) -> str:
    if old is None or abs(old - new) <= TOLERANCE:
        return f"{100 * new:.2f}"
    digits = 2 if f"{100 * old:.2f}" != f"{100 * new:.2f}" else 4
    return f"{100 * old:.{digits}f} → {100 * new:.{digits}f}"


def comparison(old: dict, new: dict) -> str:
    """Return a Markdown table of the new scores, and the old ones that differ."""
    lines = ["| Scene | HOTA | IDF1 | MOTA |", "|---|---|---|---|"]
    before = rows(old) if old else {}
    for name, row in rows(new).items():
        cells = [_cell(before.get(name, {}).get(key), row[key]) for key in COLUMNS]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> int:
    if "CI" in os.environ:
        print("Refusing to rewrite the accuracy baseline in CI.", file=sys.stderr)
        return 1
    old = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    new = measure()
    with BASELINE.open("w", newline="\n") as file:
        file.write(json.dumps(new, indent=2) + "\n")
    print(comparison(old, new))
    changed = differences(old, new) if old else ["no baseline before"]
    print("\nChanged:\n" + "\n".join(changed) if changed else "\nNothing changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
