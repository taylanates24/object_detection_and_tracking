"""Check the installed package in an environment that has nothing else.

python -I scripts/check_install.py

`-I` keeps the repository out of the import path, so this runs the installed files.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

NOT_NEEDED = ("cv2", "PIL", "scipy", "yaml", "tensorrt", "torch")  # by the tracker


def check_the_tracker() -> None:
    """Follow one box that does not move for three frames."""
    import numpy as np

    from motkit.tracking import Detections, Tracker

    tracker = Tracker()
    found = Detections(np.array([[10.0, 20, 50, 80]]), np.array([0.9]), np.array([2]))
    for _ in range(3):
        tracks = tracker.update(found, dt=1 / 30)
    assert tracks.visible().ids.tolist() == [0]
    np.testing.assert_allclose(tracks.boxes, found.boxes)


def check_the_command() -> None:
    """Without the packages of the program, it says what to install."""
    command = Path(sys.executable).with_name("motkit")
    done = subprocess.run(
        [command, "run", "--infer_cfg", "none.yaml"], capture_output=True, text=True
    )
    assert done.returncode == 1, done
    assert 'pip install "motkit[program]"' in done.stderr, done.stderr
    assert "Traceback" not in done.stderr, done.stderr


def main() -> None:
    """Run the checks; an assertion stops them."""
    import motkit

    where = Path(motkit.__file__).resolve()
    assert Path(sys.prefix).resolve() in where.parents, f"{where} is not installed"
    installed = [name for name in NOT_NEEDED if importlib.util.find_spec(name)]
    assert not installed, f"this environment has {installed}"
    check_the_tracker()
    check_the_command()
    print(f"motkit {motkit.__version__} works in {sys.prefix}")


if __name__ == "__main__":
    main()
