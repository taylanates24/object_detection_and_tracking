"""The command `motkit`, which the package installs.

motkit run --infer_cfg inference.yaml
"""

import argparse
from collections.abc import Sequence

from motkit import __version__

# what each package that the program imports is installed with
EXTRAS = {
    "cv2": "program",
    "PIL": "program",
    "yaml": "program",
    "cuda": "program,tensorrt",
    "tensorrt": "program,tensorrt",
}


def run(config: str) -> None:
    """Run the program, or say what has to be installed for it."""
    try:
        from motkit import program  # the tracker alone needs none of its packages

        program.start(config)
    except ModuleNotFoundError as error:
        extra = EXTRAS.get((error.name or "").partition(".")[0])
        if extra is None:
            raise
        raise SystemExit(
            f"motkit run needs the package {error.name}, which is not installed: "
            f'pip install "motkit[{extra}]"'
        ) from None


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the command with the arguments of the command line."""
    parser = argparse.ArgumentParser(
        prog="motkit", description="Multi-object tracking in video."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    program = commands.add_parser("run", help="detect and track the objects of a video")
    program.add_argument(
        "--infer_cfg", default="inference.yaml", help="inference config file"
    )
    options = parser.parse_args(arguments)
    run(options.infer_cfg)
