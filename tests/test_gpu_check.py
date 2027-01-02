"""`scripts/gpu_check.sh`, with a fake `gh` and `nvidia-smi` and no GPU.

The script runs in a small repository made for the test, with a few tests in the
place of those of this one. `FAKE_GPU_TEST` chooses what its GPU test does.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "gpu_check.sh"
CONTEXT = "gpu-tests (RTX 4080)"

FAKE_GH = """
import json, os, sys

arguments = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(arguments) + "\\n")
if arguments[:2] == ["pr", "list"]:
    calls = sum('"pr", "list"' in line for line in open(os.environ["FAKE_LOG"]))
    later = os.environ.get("FAKE_PRS_LATER")
    print(later if later and calls > 1 else os.environ["FAKE_PRS"])
elif "repos/{owner}/{repo}/git/ref/heads/main" in arguments:
    calls = sum("ref/heads/main" in line for line in open(os.environ["FAKE_LOG"]))
    later = os.environ.get("FAKE_MAIN_LATER")
    head = later if later and calls > 1 else os.environ.get("FAKE_MAIN", "0" * 40)
    if head == "fail":
        sys.exit(1)
    print(head)
elif "/commits/" in arguments[-1]:
    sys.exit(0 if arguments[-1].rsplit("/", 1)[1] in os.environ["FAKE_PUSHED"] else 1)
"""

FAKE_NVIDIA_SMI = """#!/usr/bin/env bash
case $1 in
--query-compute-apps=*) printf '%s' "${FAKE_GPU_PROCESSES:-}" ;;
*) echo "${FAKE_GPU_MIB:-0}" ;;
esac
"""

# Stands in for export.to_fp16: writes the output file.
FAKE_TO_FP16 = """
import os, sys

if os.environ.get("FAKE_CONVERSION") == "fail":
    sys.exit(1)
open(sys.argv[sys.argv.index("--output") + 1], "w").write("fp16")
"""

# The NVRTC compiler, which the script loads to see that it is there.
FAKE_PATHFINDER = """
import os

def load_nvidia_dynamic_lib(name):
    if name != "nvrtc" or os.environ.get("FAKE_NVRTC") == "missing":
        raise RuntimeError(f"no {name}")
"""

FAKE_GPU_TESTS = """
import os, time
import pytest

pytestmark = pytest.mark.gpu

def test_engine():
    what = os.environ.get("FAKE_GPU_TEST", "pass")
    if what == "skip":
        pytest.skip("no engine")
    if what == "sleep":
        open(os.environ["FAKE_STARTED"], "w").close()
        time.sleep(30)
    assert what != "fail"
"""

# Stands in for the build of the C++ program.
FAKE_CMAKE = """#!/usr/bin/env bash
[ "${FAKE_BUILD:-}" != fail ] || exit 1
[ "$1" != --build ] || { mkdir -p build/gpu && cd build/gpu && shift 4 && touch "$@"; }
"""

FAKE_CPP_TEST = """
import os
from pathlib import Path

import pytest

@pytest.mark.gpu
def test_program():
    assert Path(os.environ["SORT_CPP_GPU_TOOLS"], "run_model").is_file()
"""

# The script has to name the files of every engine.
FAKE_GOLDEN_TESTS = """
import os
from pathlib import Path

def test_variables():
    for name in ("SORT_GOLDEN_MODEL", "SORT_GOLDEN_MODEL_FP16", "SORT_GPU_ONNX",
                 "SORT_GPU_ONNX_FP16", "SORT_GPU_DFINE_ONNX",
                 "SORT_GPU_DFINE_ONNX_FP16", "SORT_GPU_IMAGES"):
        assert Path(os.environ[name]).is_absolute() and Path(os.environ[name]).exists()
"""

PACKAGES = ("tensorrt", "onnx", "onnxruntime", "modelopt", "torch", "pycocotools")
CPP_FILES = {
    "cpp/src/gpu/engine.cpp": "",
    "tests/cpp/test_program.py": FAKE_CPP_TEST,
}
# A later C++ version: it has a program for videos, which needs libraries of its own.
VIDEO_FILES = {
    "cpp/libraries.sh": "",
    "cpp/src/main.cpp": "",
    "tests/cpp/test_video.py": """
import os
from pathlib import Path

import pytest

@pytest.mark.gpu
def test_video():
    assert Path(os.environ["SORT_CPP_GPU_TOOLS"], "inference").is_file()
""",
}


# A still later one: its tests of NVENC run two programs that need no CUDA.
NVENC_FILES = VIDEO_FILES | {
    "cpp/tools/video_info.cpp": "",
    "tests/cpp/test_nvenc.py": """
import os
from pathlib import Path

import pytest

@pytest.mark.gpu
def test_nvenc():
    programs = Path(os.environ["SORT_CPP_GPU_TOOLS"])
    assert (programs / "fake_program").is_file()
    assert (programs / "video_info").is_file()
""",
}


def _git(repository: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    done = subprocess.run(
        ["git", *identity, *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _write(folder: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class Run(NamedTuple):
    code: int
    output: str
    statuses: list[tuple[str, str]]  # state and description, in the order posted


class Project:
    """A repository with the script, a commit pushed and its pull request open."""

    def __init__(self, folder: Path) -> None:
        self.repository = folder / "repository"
        _write(self.repository, self._files())
        shutil.copy(SCRIPT, self.repository / "scripts" / "gpu_check.sh")
        _git(self.repository, "init", "--quiet", "--initial-branch=main")
        _git(self.repository, "add", ".")
        _git(self.repository, "commit", "--quiet", "-m", "first")
        self.sha = _git(self.repository, "rev-parse", "HEAD")
        self.log = folder / "gh.log"
        self.started = folder / "started"
        self.environment = self._environment(folder)

    def _files(self) -> dict[str, str]:
        return {
            "pyproject.toml": (
                '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
                'markers = ["gpu: needs a CUDA device"]\n'
            ),
            "export/__init__.py": "",
            "export/to_fp16.py": FAKE_TO_FP16,
            "tests/test_engine.py": FAKE_GPU_TESTS,
            "tests/golden/model/test_variables.py": FAKE_GOLDEN_TESTS,
            "scripts/.keep": "",
        }

    def _environment(self, folder: Path) -> dict[str, str]:
        programs, packages = folder / "bin", folder / "packages"
        _write(programs, {"gh": f"#!{sys.executable}\n{FAKE_GH}"})
        _write(programs, {"nvidia-smi": FAKE_NVIDIA_SMI, "cmake": FAKE_CMAKE})
        _write(programs, {"ninja": "#!/usr/bin/env bash\n"})
        for program in programs.iterdir():
            program.chmod(0o755)
        _write(packages, {f"{name}.py": "" for name in PACKAGES})
        _write(packages, {"cuda/__init__.py": "", "cuda/bindings/__init__.py": ""})
        _write(packages, {"cuda/core/__init__.py": "", "tensorrt_libs/__init__.py": ""})
        _write(packages, {"cuda/pathfinder/__init__.py": FAKE_PATHFINDER})
        _write(folder, {"model.onnx": "", "yolox.onnx": "", "images/a.jpg": ""})
        clean = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("SORT_", "FAKE_", "GPU_", "PYTEST_", "GIT_"))
        }
        return clean | {
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "PYTHON": sys.executable,
            "PYTHONPATH": str(packages),
            "SORT_GOLDEN_MODEL": "../model.onnx",  # relative to the repository
            "SORT_GPU_ONNX": str(folder / "yolox.onnx"),
            "SORT_GPU_IMAGES": str(folder / "images"),
            "FAKE_LOG": str(folder / "gh.log"),
            "FAKE_STARTED": str(folder / "started"),
            "FAKE_PUSHED": self.sha,
            "FAKE_PRS": self.pull_requests(self.sha),
        }

    @staticmethod
    def pull_requests(head: str, fork: bool = False) -> str:
        return json.dumps([{"headRefOid": head, "isCrossRepository": fork}])

    def command(self, *arguments: str) -> list[str]:
        return ["bash", "scripts/gpu_check.sh", *arguments]

    def statuses(self) -> list[tuple[str, str]]:
        if not self.log.exists():
            return []
        posted = []
        for line in self.log.read_text().splitlines():
            call = json.loads(line)
            if "POST" not in call:
                continue
            assert call[call.index("POST") + 1].endswith(f"/statuses/{self.sha}")
            fields = dict(one.split("=", 1) for one in call if "=" in one)
            assert fields["context"] == CONTEXT
            posted.append((fields["state"], fields["description"]))
        return posted

    def run(self, *arguments: str, **changes: str) -> Run:
        done = subprocess.run(
            self.command(*arguments),
            cwd=self.repository,
            env=self.environment | changes,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = done.stdout + done.stderr
        assert _git(self.repository, "worktree", "list").count("\n") == 0, output
        return Run(done.returncode, output, self.statuses())

    def add_cpp(self, more: dict[str, str] | None = None) -> dict[str, str]:
        """Commit a C++ program that needs a GPU; return the folders for its build."""
        _write(self.repository, CPP_FILES | (more or {}))
        _git(self.repository, "add", ".")
        _git(self.repository, "commit", "--quiet", "-m", "C++")
        self.sha = _git(self.repository, "rev-parse", "HEAD")
        self.environment["FAKE_PUSHED"] = self.sha
        self.environment["FAKE_PRS"] = self.pull_requests(self.sha)
        folder = str(self.repository.parent)
        return {"SORT_CUDA_DIR": folder, "SORT_TENSORRT_INCLUDE": folder}


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path)


def test_passing_tests_give_success(project: Project) -> None:
    run = project.run()

    assert run.code == 0, run.output
    assert [state for state, _ in run.statuses] == ["pending", "success"]
    assert run.statuses[1][1] == (
        "gpu: 1 passed, 0 failed, 0 skipped; golden: 1 passed, 0 failed, 0 skipped"
    )


@pytest.mark.parametrize(
    "what, counts",
    [("fail", "0 passed, 1 failed, 0 skipped"), ("skip", "0 passed, 0 failed, 1 ski")],
)
def test_a_failed_or_skipped_test_gives_failure(
    project: Project, what: str, counts: str
) -> None:
    run = project.run(FAKE_GPU_TEST=what)

    assert run.code == 1, run.output
    assert [state for state, _ in run.statuses] == ["pending", "failure"]
    assert f"gpu: {counts}" in run.statuses[1][1]


def test_a_dry_run_posts_nothing(project: Project) -> None:
    run = project.run("--dry-run", FAKE_GPU_TEST="fail")

    assert run.code == 1, run.output
    assert run.statuses == []
    assert "dry run, not posted: pending" in run.output
    assert "dry run, not posted: failure" in run.output


def test_the_tests_of_the_named_commit_run(project: Project) -> None:
    broken = FAKE_GPU_TESTS.replace('what != "fail"', "False")
    _write(project.repository, {"tests/test_engine.py": broken})
    _git(project.repository, "commit", "--quiet", "-am", "later, and broken")

    run = project.run(project.sha)

    assert run.code == 0, run.output


def test_a_pull_request_that_moved_on_gives_error(project: Project) -> None:
    run = project.run(FAKE_PRS_LATER=project.pull_requests("0" * 40))

    assert run.code == 1, run.output
    assert [state for state, _ in run.statuses] == ["pending", "error"]


def test_a_run_that_breaks_off_gives_error(project: Project) -> None:
    run = project.run(FAKE_CONVERSION="fail")

    assert run.code != 0
    assert [state for state, _ in run.statuses] == ["pending", "error"]


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_stopped_run_gives_error(project: Project, number: signal.Signals) -> None:
    process = subprocess.Popen(
        project.command(),
        cwd=project.repository,
        env=project.environment | {"FAKE_GPU_TEST": "sleep"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # the signal goes to the script and its tests
    )
    for _ in range(600):
        if project.started.exists() or process.poll() is not None:
            break
        time.sleep(0.05)
    assert project.started.exists()

    os.killpg(process.pid, number)

    assert process.wait(timeout=20) != 0
    assert [state for state, _ in project.statuses()] == ["pending", "error"]


def _refused(run: Run, reason: str) -> None:
    """The script stopped before it posted anything or ran a test."""
    assert run.code == 1, run.output
    assert reason in run.output
    assert run.statuses == []
    assert "passed" not in run.output


def test_a_dirty_tree_is_refused(project: Project) -> None:
    (project.repository / "new.txt").write_text("not committed")

    _refused(project.run(), "working tree is not clean")


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"FAKE_GPU_PROCESSES": "4242"}, "in use by the processes: 4242"),
        ({"FAKE_GPU_MIB": "501"}, "501 MiB, more than 500"),
        ({"FAKE_GPU_MIB": "[N/A]"}, "gives no memory in use"),
        ({"GPU_MAX_USED_MIB": "10", "FAKE_GPU_MIB": "11"}, "more than 10"),
    ],
)
def test_a_busy_gpu_is_refused(project: Project, changes: dict, reason: str) -> None:
    _refused(project.run(**changes), reason)


def test_a_missing_compiler_of_the_kernel_is_refused(project: Project) -> None:
    _refused(project.run(FAKE_NVRTC="missing"), "lacks a package")


def test_a_lock_file_stops_the_run(project: Project) -> None:
    lock = project.repository.parent / "lock"
    lock.touch()

    _refused(project.run(GPU_LOCK_FILE=str(lock)), "lock file")


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"FAKE_PUSHED": ""}, "not on GitHub; push it first"),
        ({"FAKE_PRS": "[]"}, "not the head of main or of an open pull request"),
        ({"FAKE_MAIN": "fail"}, "cannot read the head of main"),
    ],
)
def test_a_commit_without_a_pull_request_is_refused(
    project: Project, changes: dict, reason: str
) -> None:
    _refused(project.run(**changes), reason)


def test_the_head_of_main_needs_no_pull_request(project: Project) -> None:
    run = project.run(FAKE_MAIN=project.sha, FAKE_PRS="[]")

    assert run.code == 0, run.output
    assert [state for state, _ in run.statuses] == ["pending", "success"]


def test_main_may_move_on_during_the_run(project: Project) -> None:
    run = project.run(FAKE_MAIN=project.sha, FAKE_MAIN_LATER="0" * 40, FAKE_PRS="[]")

    assert run.code == 0, run.output
    assert [state for state, _ in run.statuses] == ["pending", "success"]


def test_an_older_commit_of_main_is_refused(project: Project) -> None:
    _write(project.repository, {"later.txt": "later"})
    _git(project.repository, "add", ".")
    _git(project.repository, "commit", "--quiet", "-m", "later")
    head = _git(project.repository, "rev-parse", "HEAD")

    run = project.run(project.sha, FAKE_MAIN=head, FAKE_PRS="[]")

    _refused(run, "not the head of main or of an open pull request")


def test_a_fork_is_refused(project: Project) -> None:
    fork = project.pull_requests(project.sha, fork=True)

    _refused(project.run(FAKE_PRS=fork), "from a fork")


@pytest.mark.parametrize("name", ["SORT_GOLDEN_MODEL", "SORT_GPU_IMAGES"])
def test_a_missing_file_is_refused(project: Project, name: str) -> None:
    _refused(project.run(**{name: ""}), f"set {name}")
    _refused(project.run(**{name: "/nowhere"}), f"{name}: there is no /nowhere")


def test_the_cpp_program_is_built_for_its_tests(project: Project) -> None:
    run = project.run(**project.add_cpp())

    assert run.code == 0, run.output
    assert run.statuses[1][1].startswith("gpu: 2 passed, 0 failed, 0 skipped")


def test_a_cpp_program_that_does_not_build_gives_error(project: Project) -> None:
    run = project.run(**project.add_cpp(), FAKE_BUILD="fail")

    assert run.code != 0
    assert [state for state, _ in run.statuses] == ["pending", "error"]


@pytest.mark.parametrize("name", ["SORT_CUDA_DIR", "SORT_TENSORRT_INCLUDE"])
def test_a_cpp_program_needs_the_folders_of_nvidia(project: Project, name: str) -> None:
    folders = project.add_cpp()

    _refused(project.run(**(folders | {name: ""})), f"set {name} to a folder")


def test_the_cpp_program_for_videos_is_built_too(project: Project) -> None:
    folders = project.add_cpp(VIDEO_FILES)

    run = project.run(**folders, SORT_LIBRARIES=folders["SORT_CUDA_DIR"])

    assert run.code == 0, run.output
    assert run.statuses[1][1].startswith("gpu: 3 passed, 0 failed, 0 skipped")


def test_a_cpp_program_for_videos_needs_its_libraries(project: Project) -> None:
    folders = project.add_cpp(VIDEO_FILES)

    _refused(project.run(**folders), "set SORT_LIBRARIES to a folder")


def test_the_programs_of_the_nvenc_tests_are_built_too(project: Project) -> None:
    folders = project.add_cpp(NVENC_FILES)

    run = project.run(**folders, SORT_LIBRARIES=folders["SORT_CUDA_DIR"])

    assert run.code == 0, run.output
    assert run.statuses[1][1].startswith("gpu: 4 passed, 0 failed, 0 skipped")
