"""HBMToolbox.Validation -- the load cases of a validation catalogue, as data.

The OpenVT / HBM4VT catalogue ships each validation load case as LS-DYNA
master decks, test data and a notebook that evaluates the binouts with
Dynasaur. This package evaluates such cases with one general implementation;
what makes a case *one* case is its configuration file (:mod:`.config`, TOML),
shipped under ``cases/`` for the cases the library knows (Bouquet 1994 first)
or written for a new one. :mod:`.catalogue` reads what a case ships (Dynasaur
object definitions, HBM characteristics, master-deck parameters),
:class:`.LoadCase` is one setup, :func:`.run.evaluate_run` reads a run's
binout as the case file says (signals, onset, deflection levels, checks) and
:mod:`.reference` compares that with Dynasaur's evaluation of the same run. The
score is the case's own (:mod:`HBMToolbox.ObjectiveRatings.arcgen_ellipse`).

Rib-fracture risk is read the same way (:mod:`.strains`: per-part shell
strains in the run and in each level window, a risk function per age, the
count of fractures). :func:`.report.evaluate` does all of it for one run and
returns a :class:`.report.CaseReport` (JSON, figures).

>>> from HBMToolbox.Validation import builtin_cases
>>> "bouquet_1994" in builtin_cases()
True
"""

from __future__ import annotations

from .._version import __version__  # the one library version (repo-root VERSION)
from .catalogue import (
    TIME_UNIT,
    CatalogueObject,
    HbmCharacteristics,
    MasterInfo,
    read_hbm_characteristics,
    read_master,
    read_objects,
)
from .config import CaseConfig, CaseConfigError, builtin_cases, load_case, read_config
from .loadcase import ExperimentCurves, LoadCase
from .reference import SignalComparison, compare_reference
from .report import CaseReport, evaluate
from .run import Check, RunResult, evaluate_run
from .signals import Level, SignalSpec, catalogue_cfc
from .strains import RiskResult, RiskSpec, StrainSpec

__all__ = [
    "TIME_UNIT",
    "CaseConfig",
    "Check",
    "CaseConfigError",
    "CaseReport",
    "CatalogueObject",
    "ExperimentCurves",
    "HbmCharacteristics",
    "Level",
    "LoadCase",
    "MasterInfo",
    "RiskResult",
    "RiskSpec",
    "RunResult",
    "SignalComparison",
    "SignalSpec",
    "StrainSpec",
    "__version__",
    "builtin_cases",
    "catalogue_cfc",
    "compare_reference",
    "evaluate",
    "evaluate_run",
    "load_case",
    "read_config",
    "read_hbm_characteristics",
    "read_master",
    "read_objects",
]
