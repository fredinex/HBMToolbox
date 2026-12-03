"""HBMToolbox.ObjectiveRatings -- how well a simulated curve matches a measured one.

A validation report answers a question the injury criteria cannot: not *what did
the model predict* but *may the prediction be believed*. That question is settled
by comparing response curves against physical tests, and comparing them by eye is
where two engineers reading one overlay reach two conclusions. An objective
rating replaces the judgement with a number.

Implemented
-----------
* **ISO/TS 18571** (:mod:`~HBMToolbox.ObjectiveRatings.iso18571`) -- the metric a
  Euro NCAP virtual-testing dossier is graded on: a corridor score from CORA plus
  phase, magnitude and slope scores from EEARTH, weighted 0.4/0.2/0.2/0.2 into
  one rating and a verbal grade.
* **The arc-length ellipse score** of the OpenVT / HBM4VT validation catalogue
  (:mod:`~HBMToolbox.ObjectiveRatings.arcgen_ellipse`, ``method="arcgen_ellipse"``)
  -- the load case's own ``score_calculation.py`` called on the case's ARCGen
  corridor, with and without dynamic time warping.

Adding another is a module that computes a
:class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` and calls
:func:`~HBMToolbox.ObjectiveRatings.ratings.register`; :func:`rate` then reaches
it by name and :func:`methods` lists it.

Usage
-----
>>> import numpy as np
>>> from HBMToolbox import ObjectiveRatings
>>> t = np.linspace(0.0, 30.0, 301)
>>> measured = np.sin(t / 5.0) * np.exp(-t / 20.0)
>>> simulated = 1.05 * np.sin(t / 5.0 + 0.05) * np.exp(-t / 20.0)
>>> r = ObjectiveRatings.rate((t, measured), (t, simulated))
>>> r.grade
'Excellent'
>>> round(r["corridor"].value, 3) > 0.9
True

The rating carries its grounds -- the interval actually used, the sample count,
the sub-scores and their weights -- because the number alone does not say whether
it describes a good correlation or a well-chosen interval. Two warnings worth
reading before quoting a number at anyone are in
:mod:`~HBMToolbox.ObjectiveRatings.iso18571`: the standard does not define the
evaluation interval, and its warping path is under-specified.

Signals are rated as they arrive; filtering is the caller's, and ISO/TS 18571
recommends SAE J211 CFC 60 at a 10 kHz sampling rate --
:func:`HBMToolbox.InjuryExtractor.filters.cfc_filter` applies it.
"""

from __future__ import annotations

from .._version import __version__  # the one library version (repo-root VERSION)
from .arcgen_ellipse import arc_length_ellipse, cut_at, load_score_module, score_file
from .iso18571 import (
    A0,
    B0,
    DTW_BAND,
    EPS_M,
    EPS_P,
    EPS_S,
    GRADES,
    K_M,
    K_P,
    K_S,
    K_Z,
    WEIGHTS,
    corridor_score,
    grade,
    iso18571,
    magnitude_score,
    phase_score,
    slope_score,
)
from .ratings import Rating, SubScore, methods, rate, register
from .signals import Prepared, automatic_interval, prepare

__all__ = [
    "A0",
    "B0",
    "DTW_BAND",
    "EPS_M",
    "EPS_P",
    "EPS_S",
    "GRADES",
    "K_M",
    "K_P",
    "K_S",
    "K_Z",
    "Prepared",
    "Rating",
    "SubScore",
    "WEIGHTS",
    "__version__",
    "arc_length_ellipse",
    "automatic_interval",
    "corridor_score",
    "cut_at",
    "grade",
    "iso18571",
    "load_score_module",
    "magnitude_score",
    "methods",
    "phase_score",
    "prepare",
    "rate",
    "register",
    "score_file",
    "slope_score",
]
