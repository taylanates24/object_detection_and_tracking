"""Detect and track the objects of a video.

python inference.py --infer_cfg inference.yaml

The program is `motkit/program.py`.
"""

from motkit.program import Detector, EarlyDetector, main, run

__all__ = ["Detector", "EarlyDetector", "main", "run"]

if __name__ == "__main__":
    main()
