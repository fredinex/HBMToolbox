"""The arc-length ellipse score of the OpenVT / HBM4VT validation catalogue.

The catalogue's load cases (Bouquet 1994, Viano, ...) rate a simulated curve
against the ARCGen characteristic average of the tests and its standard
deviation: every point of the simulation, resampled by normalised arc length,
scores 1 inside the 1-SD ellipse around the matching point of the average, 0
outside the 2-SD one and linearly between; the rating is the mean (``ES``), or,
with dynamic time warping along the arc length, the mean along the best path
(``DALW``).

This module does not implement that score. Each load case ships its own
``score_calculation.py`` (TU Graz, Apache-2.0), and this calls *that* file, so a
rating here is the case's own code on the case's own data -- the same numbers its
notebook gives, and a new version of the case brings its new score with it.
What it adds is the preparation the notebooks do around the call (NaN rows
dropped, curves cut at the evaluation time with an interpolated end point) and
a :class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` for the result.

Two things about the shipped code, both handled here:

* it calls ``np.row_stack``, which NumPy 2 removed; the alias is set before it
  is loaded (``np.vstack`` is the same function);
* its DTW variant needs ``dtwalign`` (optional; ``pip install dtwalign``). The
  module imports it at the top, so without it the case's code is loaded with
  placeholders and only the plain score is computed -- the rating says so in
  its notes.

The DTW score depends on a detail of ``dtwalign``: where two steps of the
warping path back from the end cost the same, it takes the vertical one.
Preferring the diagonal instead lowers the four Bouquet scores by about a tenth
(0.50 -> 0.40 for the low-speed sternum case). The reference values were made
with ``dtwalign``; anything else must reproduce that rule to agree with them.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

from .ratings import Rating, SubScore, register

#: The file every catalogue load case carries the score in, under ``data/metadata``.
SCORE_FILE = "score_calculation.py"

#: What :func:`arc_length_ellipse` reports a missing ``dtwalign`` as.
NO_DTW = "dtwalign is not installed: the DTW score (DALW) was not computed"

_loaded: dict[Path, tuple[types.ModuleType, bool]] = {}


def score_file(path) -> Path:
    """The case's ``score_calculation.py`` -- *path* itself, or found under it.

    *path* may be the file, the case's ``data/metadata`` directory or the case's
    root directory.

    Raises
    ------
    FileNotFoundError
        If there is no such file there.
    """
    path = Path(path)
    for candidate in (path, path / SCORE_FILE, path / "data" / "metadata" / SCORE_FILE):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"no {SCORE_FILE} at {path} (nor under data/metadata)")


def load_score_module(path) -> tuple[types.ModuleType, bool]:
    """Load the case's score code once; return it and whether DTW is available.

    The module is loaded under a private name, so two cases with different
    versions of the file do not replace each other, and it is not put into
    ``sys.modules``.
    """
    file = score_file(path)
    if file in _loaded:
        return _loaded[file]
    if not hasattr(np, "row_stack"):                 # removed in NumPy 2
        np.row_stack = np.vstack
    try:
        import dtwalign  # noqa: F401
        has_dtw, stubs = True, {}
    except ImportError:
        has_dtw = False
        stubs = {"dtwalign": types.ModuleType("dtwalign"),
                 "dtwalign.step_pattern": types.ModuleType("dtwalign.step_pattern"),
                 "dtwalign.window": types.ModuleType("dtwalign.window")}
        stubs["dtwalign"].dtw_low = None
        stubs["dtwalign.step_pattern"].UserStepPattern = None
        stubs["dtwalign.window"].SakoechibaWindow = None
    name = f"_hbm_arcgen_score_{len(_loaded)}"
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    absent = object()
    saved = {k: sys.modules.get(k, absent) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec.loader.exec_module(module)
    finally:                                         # leave sys.modules as it was
        for k, v in saved.items():
            if v is absent:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    if not hasattr(module, "ArcLengthEllipseScore"):
        raise ImportError(f"{file} has no ArcLengthEllipseScore")
    _loaded[file] = (module, has_dtw)
    return module, has_dtw


def cut_at(curve, t_max: float | None) -> np.ndarray:
    """*curve* ``(n, 2)`` without NaN rows, ending at *t_max* (interpolated).

    What the catalogue notebooks do before rating (``remove_nan_rows`` and
    ``cut_at_time``): rows from the first sample past *t_max* on are dropped and
    a point at *t_max* itself is added by linear interpolation, unless a sample
    already lies there. ``None`` keeps the whole curve.

    Examples
    --------
    >>> cut_at([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]], 1.5).tolist()
    [[0.0, 0.0], [1.0, 2.0], [1.5, 3.0]]
    """
    data = np.asarray(curve, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"a curve is (n, 2) time/value rows, got shape {data.shape}")
    data = data[~np.isnan(data).any(axis=1)]
    if t_max is None:
        return data
    after = np.argmax(data[:, 0] > t_max)
    if after == 0:                                   # nothing beyond (or all of it)
        return data
    if np.isclose(data[after - 1, 0], t_max):
        return data[:after]
    t0, t1 = data[after - 1, 0], data[after, 0]
    v0, v1 = data[after - 1, 1], data[after, 1]
    value = v0 + (v1 - v0) * (t_max - t0) / (t1 - t0)
    return np.vstack([data[:after], [t_max, value]])


def _curve(c) -> np.ndarray:
    if isinstance(c, tuple) and len(c) == 2:
        return np.column_stack([np.asarray(c[0], float), np.asarray(c[1], float)])
    return np.asarray(c, dtype=float)


def arc_length_ellipse(tests, cae, *, arcgen, score_code, t_max: float | None = None,
                       dtw: bool = True, inner: float = 1.0, outer: float = 2.0,
                       cut_at_arc_length: bool = False) -> Rating:
    """Rate *cae* against the tests' ARCGen corridor with the case's own score.

    Parameters
    ----------
    tests : sequence of curves
        The test curves the corridor was made from, each ``(time, value)`` or an
        ``(n, 2)`` array. They set the scaling (their mean bounding box).
    cae : curve
        The simulated curve, ``(time, value)`` or ``(n, 2)``, already aligned
        and in the tests' units.
    arcgen : str, Path or pandas.DataFrame
        The case's ARCGen result (``ARCGen_Data_<case>.csv``) or its table.
    score_code : str or Path
        The case's ``score_calculation.py``, its ``data/metadata`` directory or
        the case's root directory.
    t_max : float, optional
        Cut every curve here first, as the notebooks do (Bouquet: 57 ms for the
        sternum, 36 ms for the pelvis). ``None``: as given.
    dtw : bool
        Also compute the DTW score. Needs ``dtwalign``; without it the rating
        carries :data:`NO_DTW` in its notes.
    inner, outer : float
        Standard deviations of the inner and outer ellipse (the case's 1 and 2).
    cut_at_arc_length : bool
        The score code's own option: cut the simulation at the arc length of the
        characteristic average. The notebooks leave it off.

    Returns
    -------
    Rating
        ``value`` is the plain score ``ES``; sub-score ``"ellipse"`` is the same,
        ``"ellipse_dtw"`` the DTW score ``DALW`` (weight 0: reported beside it,
        not combined), when computed. Unrounded -- the notebooks print both to
        two decimals.
    """
    import pandas as pd

    module, has_dtw = load_score_module(score_code)
    table = arcgen if isinstance(arcgen, pd.DataFrame) else pd.read_csv(arcgen, sep=",")
    test_list = [cut_at(_curve(c), t_max) for c in tests]
    if not test_list:
        raise ValueError("no test curves")
    sim = cut_at(_curve(cae), t_max)
    notes: list[str] = []
    use_dtw = dtw and has_dtw
    if dtw and not has_dtw:
        notes.append(NO_DTW)
    score = module.ArcLengthEllipseScore(
        test_list, [sim], cut_at_arc_length, table, factor_std_dev_inner=inner,
        factor_std_dev_outer=outer, use_dtw=use_dtw)
    score.arc_length_score_for_simulation_data()
    es = float(score.scores_simulation_list[0])
    detail = {"mean_bounding_box": [float(v) for v in score.mean_bounding_box],
              "resample_points": int(score.num_resample_points),
              "score_code": str(score_file(score_code))}
    subscores = [SubScore("ellipse", es, 1.0, detail)]
    if use_dtw:
        subscores.append(SubScore("ellipse_dtw", float(score.scores_dtw_simulation_list[0]), 0.0))
    return Rating("arcgen_ellipse", es, None, tuple(subscores),
                  (float(sim[0, 0]), float(sim[-1, 0])), int(score.num_resample_points),
                  notes)


def _rate(test, cae, **kwargs) -> Rating:
    return arc_length_ellipse(test, cae, **kwargs)


register("arcgen_ellipse", _rate)
