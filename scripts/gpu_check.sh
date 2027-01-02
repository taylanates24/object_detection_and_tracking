#!/usr/bin/env bash
# Run the GPU tests of a commit on this computer and post the result to the commit.
#
#   scripts/gpu_check.sh [--dry-run] [commit]
#
# CI has no GPU. The commit, HEAD if none is named, has to be the head of main on
# GitHub or of an open pull request of this repository, not of a fork. Its tests run
# in a temporary worktree, and the result is posted as the commit status
# "gpu-tests (RTX 4080)"; --dry-run prints the statuses instead. A skipped test
# counts as a failure. The code of the commit runs on this computer: read a pull
# request before checking it. To check main after a merge:
#
#   git fetch && scripts/gpu_check.sh origin/main
#
# Needs git, gh (logged in, with push rights) and nvidia-smi, the packages of
# requirements-export.txt and requirements-tensorrt.txt, and these variables:
#
#   SORT_GOLDEN_MODEL  the model of the model golden tests, see tests/golden/data/model
#   SORT_GPU_ONNX      the FP32 ONNX file of YOLOX-x
#   SORT_GPU_IMAGES    a folder of pictures to run the engines on
#   SORT_CUDA_DIR      the headers and libraries of CUDA 13 and NVRTC: include/, lib/
#   SORT_TENSORRT_INCLUDE  the folder of NvInfer.h, of the version of the Python package
#   PYTHON             the interpreter to run, python if not set
#   GPU_LOCK_FILE      if set, the script stops while this file exists
#   GPU_MAX_USED_MIB   the GPU memory in use that still counts as free, 500 if not set
#
# A commit with cpp/src/gpu also needs cmake, ninja, a C++20 compiler and the two folders
# of NVIDIA above, SORT_CUDA_DIR and SORT_TENSORRT_INCLUDE; without it they are not used.
# One with cpp/libraries.sh needs SORT_LIBRARIES too, the folder that the script built.
# The FP16 copies of both models are made with the export.to_fp16 of the commit.

set -euo pipefail

readonly CONTEXT="gpu-tests (RTX 4080)"
readonly PICTURE=tests/golden/data/model/images/traffic.jpg # for export.to_fp16
PYTHON=${PYTHON:-python}

dry_run=
commit=HEAD
sha=
on_main= # set if the commit is the head of main
work=
pending= # set once the status "pending" is posted
finished= # set once the last status is posted
failed=
has_cpp= # set if the commit has a C++ program that needs a GPU
cpp_targets=(run_model) # the programs of it that the tests run
summary=

die() {
    echo "gpu_check: $*" >&2
    exit 1
}

parse_arguments() {
    local argument
    for argument in "$@"; do
        case $argument in
        --dry-run) dry_run=yes ;;
        -*) die "usage: scripts/gpu_check.sh [--dry-run] [commit]" ;;
        *) commit=$argument ;;
        esac
    done
}

# The variables name files; make their paths absolute, the tests run elsewhere.
check_files() {
    local name
    for name in SORT_GOLDEN_MODEL SORT_GPU_ONNX SORT_GPU_IMAGES; do
        [ -n "${!name:-}" ] || die "set $name, see the top of this script"
        [ -e "${!name}" ] || die "$name: there is no ${!name}"
        export "$name=$(realpath "${!name}")"
    done
}

check_tools() {
    local tool
    for tool in git gh nvidia-smi "$PYTHON"; do
        [ -n "$(command -v "$tool")" ] || die "$tool is not installed"
    done
    PYTHON=$(command -v "$PYTHON")
    [[ $PYTHON == /* ]] || PYTHON=$PWD/$PYTHON # it is run from another folder
    "$PYTHON" -c "import tensorrt, cuda.bindings, cuda.core, onnx, onnxruntime, \
modelopt, torch, pycocotools, pytest
from cuda.pathfinder import load_nvidia_dynamic_lib
load_nvidia_dynamic_lib('nvrtc')" ||
        die "$PYTHON lacks a package that the GPU tests need"
}

check_gpu() {
    local processes used mib most=${GPU_MAX_USED_MIB:-500}
    if [ -n "${GPU_LOCK_FILE:-}" ] && [ -e "$GPU_LOCK_FILE" ]; then
        die "the lock file $GPU_LOCK_FILE exists: the GPU is taken"
    fi
    processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ||
        die "nvidia-smi failed"
    [ -z "$processes" ] || die "the GPU is in use by the processes: ${processes//$'\n'/ }"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) ||
        die "nvidia-smi failed"
    # under WSL the list of processes may miss some, so the memory is checked too
    for mib in $used; do
        [[ $mib =~ ^[0-9]+$ ]] || die "nvidia-smi gives no memory in use: $used"
        [ "$mib" -le "$most" ] || die "the GPU is in use: $mib MiB, more than $most"
    done
}

# Print "own" or "fork" if an open pull request ends at the commit, else nothing.
pull_request_of() {
    local listed
    listed=$(gh pr list --state open --limit 200 \
        --json headRefOid,isCrossRepository) || die "cannot list the pull requests"
    "$PYTHON" -c '
import json, sys

heads = [p for p in json.loads(sys.argv[1]) if p["headRefOid"] == sys.argv[2]]
if heads:
    print("fork" if any(p["isCrossRepository"] for p in heads) else "own")
' "$listed" "$1"
}

head_of_main() {
    gh api "repos/{owner}/{repo}/git/ref/heads/main" --jq .object.sha ||
        die "cannot read the head of main"
}

check_commit() {
    local head found
    sha=$(git rev-parse --verify --quiet "$commit^{commit}") ||
        die "$commit is not a commit of this clone; fetch it first"
    gh api --silent "repos/{owner}/{repo}/commits/$sha" ||
        die "$sha is not on GitHub; push it first"
    head=$(head_of_main)
    if [ "$head" = "$sha" ]; then
        on_main=yes
        return
    fi
    found=$(pull_request_of "$sha")
    [ -n "$found" ] || die "$sha is not the head of main or of an open pull request"
    [ "$found" = own ] || die "$sha is from a fork; its code does not run here"
}

post() {
    local state=$1 description=${2:0:140}
    if [ -n "$dry_run" ]; then
        echo "dry run, not posted: $state: $description"
        return
    fi
    gh api --silent -X POST "repos/{owner}/{repo}/statuses/$sha" \
        -f state="$state" -f context="$CONTEXT" -f description="$description"
}

cleanup() {
    trap '' INT TERM
    if [ -n "$pending" ] && [ -z "$finished" ]; then
        post error "the run did not finish" ||
            echo "gpu_check: the status of $sha is still pending" >&2
    fi
    if [ -n "$work" ]; then
        git worktree remove --force "$work/tree" 2>/dev/null || true
        rm -rf "$work"
    fi
}

# Run a command in the worktree of the commit.
in_tree() {
    (cd "$work/tree" && "$@")
}

convert() {
    in_tree "$PYTHON" -m export.to_fp16 --input "$1" --output "$2" \
        --model "models/$3.yaml" --image "$PICTURE"
}

make_fp16_copies() {
    convert "$SORT_GPU_ONNX" "$work/yolox_x_fp16.onnx" yolox_x
    convert "$SORT_GOLDEN_MODEL" "$work/dfine_s_fp16.onnx" dfine_s
    export SORT_GPU_ONNX_FP16="$work/yolox_x_fp16.onnx"
    export SORT_GPU_DFINE_ONNX="$SORT_GOLDEN_MODEL"
    export SORT_GPU_DFINE_ONNX_FP16="$work/dfine_s_fp16.onnx"
    export SORT_GOLDEN_MODEL_FP16="$work/dfine_s_fp16.onnx"
}

# See that the C++ program of the commit can be built, if it has one that needs a GPU.
check_cpp() {
    local name folders=(SORT_CUDA_DIR SORT_TENSORRT_INCLUDE)
    git cat-file -e "$sha:cpp/src/gpu" 2>/dev/null || return 0
    if git cat-file -e "$sha:cpp/libraries.sh" 2>/dev/null; then
        folders+=(SORT_LIBRARIES)
    fi
    for name in "${folders[@]}"; do
        [ -d "${!name:-}" ] || die "set $name to a folder, see the top of this script"
    done
    if git cat-file -e "$sha:cpp/src/main.cpp" 2>/dev/null; then
        cpp_targets+=(inference)
    fi
    if git cat-file -e "$sha:cpp/tools/video_info.cpp" 2>/dev/null; then
        cpp_targets+=(fake_program video_info) # of the tests of NVENC
    fi
    for name in cmake ninja; do
        [ -n "$(command -v "$name")" ] || die "$name is not installed"
    done
    has_cpp=yes
}

# Build the C++ program that needs a GPU, if the commit has it. Its tests are part of
# the GPU tests.
build_cpp() {
    local library
    [ -n "$has_cpp" ] || return 0
    library=$("$PYTHON" -c "import tensorrt_libs; print(tensorrt_libs.__path__[0])")
    if [ -n "${SORT_LIBRARIES:-}" ]; then
        SORT_LIBRARIES=$(realpath "$SORT_LIBRARIES")
        export SORT_LIBRARIES # CMake reads it
    fi
    (
        cd "$work/tree/cpp"
        cmake --preset gpu -DSORT_CUDA_DIR="$(realpath "$SORT_CUDA_DIR")" \
            -DSORT_TENSORRT_INCLUDE="$(realpath "$SORT_TENSORRT_INCLUDE")" \
            -DSORT_TENSORRT_LIB="$library"
        cmake --build --preset gpu --target "${cpp_targets[@]}"
    )
    export SORT_CPP_GPU_TOOLS="$work/tree/cpp/build/gpu"
}

# Run pytest with the arguments after the name; note the result in failed and summary.
run_tests() {
    local name=$1 code=0 counts
    shift
    in_tree "$PYTHON" -m pytest "$@" -rs -p no:cacheprovider \
        --junitxml="$work/$name.xml" || code=$?
    [ "$code" -le 1 ] || die "pytest stopped with code $code in the $name tests"
    counts=$("$PYTHON" -c '
import sys
from xml.etree import ElementTree

suite = ElementTree.parse(sys.argv[1]).find("testsuite")
tests, errors, failures, skipped = (
    int(suite.get(key)) for key in ("tests", "errors", "failures", "skipped")
)
passed = tests - errors - failures - skipped
print(int(passed != tests or not tests), end=" ")
print(f"{passed} passed, {failures + errors} failed, {skipped} skipped")
' "$work/$name.xml")
    if [ "$code" -ne 0 ] || [ "${counts%% *}" -ne 0 ]; then
        failed=yes
    fi
    summary+="${summary:+; }$name: ${counts#* }"
}

# A status of a pull request counts only at its head.
check_still_head() {
    local found
    found=$(pull_request_of "$sha")
    if [ "$found" != own ]; then
        post error "the pull request no longer ends at this commit"
        finished=yes
        die "the pull request moved on during the run: check its new head"
    fi
}

finish() {
    local state=success
    [ -z "$failed" ] || state=failure
    echo "gpu_check: $state: $summary"
    # A commit of main stays in it, so its result holds even if main moved on.
    [ -n "$on_main" ] || check_still_head
    post "$state" "$summary"
    finished=yes
    [ -z "$failed" ]
}

main() {
    parse_arguments "$@"
    check_files
    check_tools
    [ -z "$(git status --porcelain)" ] || die "the working tree is not clean"
    check_gpu
    check_commit
    check_cpp

    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    work=$(mktemp -d)
    git worktree add --quiet --detach "$work/tree" "$sha"
    post pending "running the GPU tests"
    pending=yes

    build_cpp
    make_fp16_copies
    run_tests gpu -m gpu
    run_tests golden -m "not gpu" tests/golden/model
    finish
}

main "$@"
