"""The C++ reader of the config file and of the definition files, against Python."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from evaluation.runner import ROOT
from motkit.config import read_config
from motkit.detection.model import read_model
from tests.cpp.tools import tool

FILE = {
    "tracker": {},
    "detector": {"model": "m.yaml", "engine": "m.engine", "score_thr": 0.5},
    "input_video": "in.mp4",
    "save_video": True,
    "save_video_path": "out.mp4",
}
MODEL = {
    "classes": ["car", "bus"],
    "height": 736,
    "width": 1280,
    "resize": "stretch",
    "pad_value": None,
    "channels": "rgb",
    "divide_by": 255,
    "nms_iou": None,
    "resampling": "pil",
}


def _run(what: str, path: str) -> tuple[int, str]:
    """Return the exit code of the C++ reader and what it says."""
    done = subprocess.run(
        [tool("read_config"), what, path], capture_output=True, text=True, timeout=60
    )
    return done.returncode, (done.stderr if done.returncode else done.stdout)[:-1]


def _python_config(path: str) -> dict[str, Any]:
    config = read_config(path)
    settings, detector = config.tracking, config.detector
    return {
        "iou_threshold": float(settings.tracker.iou_threshold),
        "min_hits": settings.tracker.min_hits,
        "max_age": float(settings.tracker.max_age),
        "keep_lost": float(settings.keep_lost),
        "skip_frame": settings.skip_frame,
        "detects_on": [settings.detects_on(number) for number in range(7)],
        **detector._asdict(),
        "score_thr": float(detector.score_thr),
        "input_video": config.input_video,
        "output_video": config.output_video,
        "encoder": config.encoder,
    }


def _python_model(path: str) -> dict[str, Any]:
    model = read_model(path)
    overlap = None if model.nms_iou is None else float(model.nms_iou)
    return {
        **model._asdict(),
        "classes": list(model.classes),
        "divide_by": float(model.divide_by),
        "nms_iou": overlap,
    }


READERS = {"config": _python_config, "model": _python_model}


def _same(what: str, path: Path | str) -> str:
    """Fail unless both take the file for the same or refuse it with the same words.

    Returns the words of the refusal, without the path, or nothing.
    """
    try:
        expected = 0, repr(READERS[what](str(path)))
    except SystemExit as refused:
        expected = 1, str(refused)
    assert _run(what, str(path)) == expected
    return expected[1].removeprefix(f"{path}: ") if expected[0] else ""


def _file(folder: Path, content: object) -> Path:
    path = folder / "file.yaml"
    path.write_text(content if isinstance(content, str) else yaml.safe_dump(content))
    return path


def test_the_files_of_the_repository_are_read_alike() -> None:
    assert not _same("config", ROOT / "inference.yaml")
    models = sorted((ROOT / "models").glob("*.yaml"))
    assert models
    for path in models:
        assert not _same("model", path)


TRACKER = {
    "iou_threshold": [0.5, 1, 1.0, 2, 0, -0.1, True, "0.2", None, float("nan")],
    "min_hits": [1, 4, 0, -1, 1.5, 2.0, True, "2", None],
    "max_age": [0, 3, 2.5, -1, "1s", None, True, float("nan"), float("inf"), 1e-5],
    "keep_lost": [0, 0.3, -1, -0.5, [1], {"a": 1}, float("-inf")],
    "skip_frame": [0, 2, -1, 0.5, False],
}
DETECTOR = {
    "model": ["a b.yaml", "", None, 5, True, ["a"]],
    "engine": ["a'b", 'a"b', "", ["a.engine", 1.5, None], {"a": "b"}],
    "score_thr": [0, 1, 0.25, 1.5, -0.1, "0.4", True, None, float("nan"), 1e20],
}
REST = {
    "tracker": [None, [], "a", {"max_gae": 1, 5: 2, None: 3}, {"iou_thr": 0.3}],
    "detector": [None, [1], {}, {"checkpoint_path": "a"}, {"config": "a"}],
    "input_video": ["a\\b\tc\n", "", 5, None, "é.mp4"],
    "save_video": [False, "no", 0, 1, None],
    "save_video_path": [None, "", 1.0, 'it\'s "it"'],
    "save_video_encoder": ["mp4v", "nvenc", "NVENC", "h264", "", None, 1, True],
}
MODEL_VALUES = {
    "classes": [[], ["car", "car"], ["car", 3], ["car", ""], "car", None, ["a b"]],
    "height": [1, 0, -5, 640.0, True, "640", None],
    "width": [31, 0, [640]],
    "resize": ["letterbox", "crop", None, 1],
    "resampling": ["cv2", "area", ""],
    "pad_value": [114, 0, 255, 256, -1, 1.0, "0", False],
    "channels": ["bgr", "gray", None],
    "divide_by": [1, 0.5, 0, -1, None, "255", float("inf"), float("nan")],
    "nms_iou": [0.65, 1, 0, 1.5, "null", True],
}


@pytest.mark.parametrize(
    ("section", "values"),
    [("tracker", TRACKER), ("detector", DETECTOR), (None, REST)],
)
def test_every_value_of_a_setting_is_read_or_refused_alike(
    tmp_path: Path, section: str | None, values: dict[str, list]
) -> None:
    refused = 0
    for key, tried in values.items():
        for value in tried:
            changed = {key: value}
            if section:
                changed = {section: {**FILE[section], key: value}}
            refused += bool(_same("config", _file(tmp_path, {**FILE, **changed})))
    assert 0 < refused < sum(len(tried) for tried in values.values())


def test_every_value_of_a_model_is_read_or_refused_alike(tmp_path: Path) -> None:
    letterbox = {**MODEL, "resize": "letterbox", "pad_value": 1}
    refused = 0
    for key, tried in MODEL_VALUES.items():
        for value in tried:
            for model in (MODEL, letterbox):
                content = {**model, key: value}
                refused += bool(_same("model", _file(tmp_path, content)))
    assert refused


@pytest.mark.parametrize("what", ["config", "model"])
def test_keys_that_are_missing_or_unknown_are_refused_alike(
    tmp_path: Path, what: str
) -> None:
    whole = FILE if what == "config" else MODEL
    for key in whole:
        rest = {name: value for name, value in whole.items() if name != key}
        assert f"key {key} is missing." in _same(what, _file(tmp_path, rest))
        more = {**rest, "hieght": 1, True: 2, 1.5: 3}
        assert "unknown key hieght, " in _same(what, _file(tmp_path, more))


def test_a_key_that_the_detector_does_not_have_is_refused(tmp_path: Path) -> None:
    content = {**FILE, "detector": {**FILE["detector"], "device": "cpu"}}

    assert "unknown detector key device." in _same("config", _file(tmp_path, content))


@pytest.mark.parametrize("content", ["", "a text", "- 1\n- 2\n", "# nothing\n", "5"])
def test_a_file_without_keys_and_values_is_refused_alike(
    tmp_path: Path, content: str
) -> None:
    for what in READERS:
        assert "the file must be" in _same(what, _file(tmp_path, content))


def test_the_first_of_two_mistakes_is_the_one_that_is_said(tmp_path: Path) -> None:
    file = "\n".join(
        [
            "save_video_path: 5",  # said after input_video, as the program names them
            "tracker: {skip_frame: -1, max_age: -1}",
            "detector: {score_thr: 2, model: 5, engine: 6}",
            "input_video: 7",
            "save_video: true",
        ]
    )
    assert "input_video is 7" in _same("config", _file(tmp_path, file))
    file = file.replace("7", "a.mp4").replace("path: 5", "path: b.mp4")
    assert "skip_frame is -1" in _same("config", _file(tmp_path, file))
    file = file.replace("-1", "1")
    assert "score_thr is 2" in _same("config", _file(tmp_path, file))


# What the types of YAML 1.1 make of a text; YAML 1.2, which most other readers follow,
# takes many of them for something else.
TEXTS = [
    *("yes", "No", "on", "OFF", "y", "n", "TRUE", "tRue", "'yes'"),
    *("null", "~", "", "NULL", "nUll", "'null'", '""'),
    *("0", "-0", "+5", "010", "-017", "08", "0o17", "0x1F", "-0xff", "0b101", "1_000"),
    *(
        "1:30",
        "-1:59:59",
        "190:20:30",
        "1:60",
        "01:30",
        "1:2:3:4",
        "0_",
        "_1",
        "+",
        "-",
    ),
    *("1.5", "5.", ".5", "-.5", "+.5", "1e5", "1.0e5", "1.0e+5", "1.e-3", "1E+3"),
    *("1.5E-7", "1:30.5", "-1:30.5", "1_0.2_5", "08.5", ".inf", "-.INF", "+.inf"),
    *(".nan", "-.nan", "inf", "nan", "1.0e+400", "1.0e-400", "4.9e-324", "0.1"),
    *("123456789012345678", "0.0001", "0.00001", "9999999999999998.0"),
    *("12345678901234567.0", "1.7976931348623157e+308", "0.30000000000000004"),
    *("a b", "a:b", "a#b", "a #b", "C:\\x", "1,5", "1.2.3", "é", "'é'", "a'b", "-x"),
    *(
        "'it''s'",
        '"a\\n\\t\\x41\\\\\\""',
        "'a\\n'",
        "'a\"b''c'",
        "|\n  x\n  y",
        ">\n  x\n  y",
    ),
    *("[1, 2.5, yes, 'a']", "{a: 1, 5: [x]}", "[a, [b, {c: ~}]]", "[]", "{}"),
    *(
        "a: b",
        "[a",
        "'a''",
        '"a\\"',
        "'a",
        '"a',
        "'a'''",
        "@a",
        "`a",
        "\t5",
        "5\t",
        "a\tb",
        "'a\tb'",
        "'a'\t# b",
        "'a''\tb'",
        '"a\\"\tb"',
        '"a" #\t"',
        "[a,'b\tc']",
        "a' \tb",
    ),
    *("=", "<<", "'='", "x # a\tb", "&a 5", "*a", "5 # 6", "a\n  b", "]"),
]


@pytest.mark.parametrize("text", TEXTS)
def test_a_text_has_the_value_that_pyyaml_gives_it(tmp_path: Path, text: str) -> None:
    path = _file(tmp_path, f"key: {text}\n")
    try:
        expected = 0, repr(yaml.safe_load(path.read_text()))
    except (yaml.YAMLError, ValueError):
        code, message = _run("yaml", str(path))
        assert code == 1 and message.startswith(f"{path}: ")
        return
    assert _run("yaml", str(path)) == expected


@pytest.mark.parametrize(
    "content",
    [
        "a: 1\nb: 2\na: 3\n",  # the last value counts
        "yes: 1\n~: 2\n1.5: 3\n5: 4\n",
        "a: &x [1, 2]\nb: *x\n",
        "\ufeffa: 'é'\r\nb: 5\r\n",
        "---\na: 1\n",
        "a: 1\n...\n",
    ],
)
def test_a_file_has_the_value_that_pyyaml_gives_it(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "file.yaml"
    path.write_bytes(content.encode())

    assert _run("yaml", str(path)) == (0, repr(yaml.safe_load(content.encode())))


# What would be read differently or not at all stops the program and is not guessed.
@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("a: 1\n---\nb: 2\n", "more than one document"),
        ("[a]: 1\n", "a key must be a single text"),
        ("a: &x\n  - *x\n", ""),  # a list that holds itself
        ("a: 'b\nc: 5\n", "line 1: a quote is not closed."),
        ("\ufeffé: 1\na: 'b\n", "line 2: a quote is not closed."),
        ("a: 1\n\tb: 2\n", "line 2: a tab is not allowed here"),
        # PyYAML reads these
        ("a: !!str 5\n", "line 1: the tag tag:yaml.org,2002:str is not supported."),
        ("a: ! 5\n", "line 1: the tag ! is not supported."),
        ("a: &x {b: 1}\nc:\n  <<: *x\n", "line 3: << needs quotes."),
        ("a: 99999999999999999999\n", "the number is too large."),
        ("a: 9999999999999999:59:59\n", "the number is too large."),
    ],
)
def test_what_is_not_read_like_pyyaml_is_refused(
    tmp_path: Path, content: str, reason: str
) -> None:
    path = tmp_path / "file.yaml"
    path.write_text(content)

    code, message = _run("yaml", str(path))

    assert code == 1 and message.startswith(f"{path}: ") and reason in message


def test_a_file_that_cannot_be_read_is_named(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.yaml")
    assert _run("config", missing) == (1, f"{missing}: No such file or directory")
    assert _run("model", str(tmp_path)) == (1, f"{tmp_path}: Is a directory")


def test_a_side_that_does_not_fit_is_refused(tmp_path: Path) -> None:
    path = _file(tmp_path, {**MODEL, "height": 2**31})

    code, message = _run("model", str(path))

    assert code == 1
    assert message == f"{path}: key height is 2147483648; that is too large."


@pytest.mark.parametrize(
    ("changed", "runs"),
    [
        ({}, True),
        ({"nms_iou": 0.65}, False),
        ({"resampling": "cv2"}, False),
        ({"resize": "letterbox", "pad_value": 114}, False),
    ],
)
def test_a_model_that_only_python_runs_is_refused(
    tmp_path: Path, changed: dict, runs: bool
) -> None:
    path = str(_file(tmp_path, {**MODEL, **changed}))

    code, said = _run("supported", path)

    if runs:
        assert (code, said) == _run("model", path)
    else:
        assert code == 1 and said.startswith(f"{path}: the C++ program only runs")
        assert said.endswith("Use inference.py for this one.")
