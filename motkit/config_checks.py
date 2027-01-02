"""Checks of the keys and values of a YAML file; each stops with a clear message."""

from collections.abc import Callable
from typing import Any

# for every key of a section: its types, its range and the range in words
Rule = tuple[tuple[type, ...], Callable[[Any], bool], str]
Rules = dict[str, Rule]


def check_mapping(section: object, name: str, path: str) -> dict[str, Any]:
    """Stop unless the section holds keys and values."""
    if not isinstance(section, dict):
        raise SystemExit(f"{path}: {name} must be a list of keys and values.")
    return section


def check_values(values: dict[str, Any], rules: Rules, where: str, path: str) -> None:
    """Stop at a value of the wrong type or outside its range."""
    for key, value in values.items():
        kinds, allows, expected = rules[key]
        # True is an int to Python, but `max_age: yes` is a mistake
        wrong_bool = isinstance(value, bool) and bool not in kinds
        if wrong_bool or not isinstance(value, kinds) or not allows(value):
            raise SystemExit(
                f"{path}: {where}key {key} is {value!r}; it must be {expected}."
            )


def check_keys(
    values: dict[str, Any], needed: tuple[str, ...], where: str, path: str
) -> None:
    """Stop unless the keys are exactly the needed ones."""
    unknown = [str(key) for key in values if key not in needed]
    if unknown:
        raise SystemExit(
            f"{path}: unknown {where}key {', '.join(unknown)}. The keys are "
            f"{', '.join(needed)}."
        )
    for key in needed:
        if key not in values:
            raise SystemExit(f"{path}: {where}key {key} is missing.")
