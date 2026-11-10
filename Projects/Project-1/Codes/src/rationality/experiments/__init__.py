"""Experiments behind the report. Run with `python -m rationality.experiments [output-dir]`."""
# src/rationality/experiments/__init__.py

from .catalogue import Catalogue
from .framework import DataTable, Experiment, ExperimentResult, ExperimentSuite, Fact

__all__ = [
    "Catalogue",
    "DataTable",
    "Experiment",
    "ExperimentResult",
    "ExperimentSuite",
    "Fact",
]
