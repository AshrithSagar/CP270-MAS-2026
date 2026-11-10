"""Entry point: `python -m rationality.experiments [output-dir]` (default: ../Report/data)."""
# src/rationality/experiments/__main__.py

import sys
from pathlib import Path

from .catalogue import Catalogue
from .framework import ExperimentSuite

if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../Report/data")
    ExperimentSuite(Catalogue.all(), target).run()
