"""`motkit/cli.py`: the command that the package installs."""

import builtins
import sys

import pytest

import motkit
from motkit import cli, program


@pytest.mark.parametrize(
    ("arguments", "config"),
    [(["run"], "inference.yaml"), (["run", "--infer_cfg", "other.yaml"], "other.yaml")],
)
def test_run_starts_the_program_on_the_config_file(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], config: str
) -> None:
    started: list[str] = []
    monkeypatch.setattr(program, "start", started.append)

    cli.main(arguments)

    assert started == [config]


def _without(monkeypatch: pytest.MonkeyPatch, package: str) -> None:
    """Let the import of a package fail, as if it was not installed."""
    found = builtins.__import__

    def refuse(name: str, *args: object, **more: object) -> object:
        if name.partition(".")[0] == package:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return found(name, *args, **more)  # type: ignore[arg-type]

    for name in [one for one in sys.modules if one.startswith("motkit.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(motkit, "program")
    monkeypatch.setattr(builtins, "__import__", refuse)


@pytest.mark.parametrize("package", ["cv2", "yaml"])
def test_a_package_that_is_not_installed_is_named_with_its_extra(
    monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    _without(monkeypatch, package)

    with pytest.raises(SystemExit, match=rf'{package}, .* "motkit\[program\]"$'):
        cli.main(["run"])


def test_a_model_without_tensorrt_names_both_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def start(config: str) -> None:
        raise ModuleNotFoundError("No module named 'cuda'", name="cuda.bindings")

    monkeypatch.setattr(program, "start", start)

    with pytest.raises(SystemExit, match=r"motkit\[program,tensorrt\]"):
        cli.main(["run"])


def test_another_missing_module_is_an_error_of_the_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _without(monkeypatch, "numpy")

    with pytest.raises(ModuleNotFoundError, match="numpy"):
        cli.main(["run"])


def test_the_command_tells_its_version(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--version"])

    assert capsys.readouterr().out == f"motkit {motkit.__version__}\n"
