"""Compare two accuracy reports, as `evaluation/baseline.json` holds them."""

FRACTIONS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")  # shown in percent
TOLERANCE = 1e-6  # for the way a float is written; the tracker is deterministic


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
