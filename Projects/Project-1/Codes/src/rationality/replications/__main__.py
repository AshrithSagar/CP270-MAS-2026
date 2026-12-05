"""Entry point: `python -m rationality.replications [output-dir]` (default: ../Report/data/replications)."""
# src/rationality/replications/__main__.py

import sys
from pathlib import Path

from ..experiments.framework import ExperimentSuite
from .experiments import ReplicationCatalogue

if __name__ == "__main__":
    target = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../Report/data/replications")
    )
    ExperimentSuite(ReplicationCatalogue.all(), target).run()
