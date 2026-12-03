"""Rate a simulation curve against a test curve (ISO/TS 18571) -- no scoring of its own.

:func:`rate_curves` takes the *shown* data of two curves (filters, transforms and
calculations applied), restricts them to the evaluation interval, puts them on common points
as the method needs and hands them to :mod:`HBMToolbox.ObjectiveRatings`, which is imported
only then (it is not part of importing this package). The method's own errors -- a gap in a
curve inside the interval, too few samples, curves that do not overlap, time that does not
increase -- are ``ValueError`` with a message that names the curve.

What the method assumes, and what is done about it here:

* **One uniform grid.** If both curves already have the same sampling points in the interval
  they are rated as they are; otherwise both are linearly interpolated onto a uniform grid of
  the finer of the two curves' mean steps (given to the method explicitly as ``dt``), and the
  rating's notes say so.
* **The interval is not part of the standard.** The default is the range both curves share;
  state it where the number matters.
* **No NaN.** The method needs finite values; a gap *inside* the interval is an error (outside
  it is ignored, because the curves are cut to the interval first).
* **Filtering is the caller's**: the standard recommends CFC 60; filter the curves first.
"""

from __future__ import annotations

import numpy as np

from .crossplot import _check_time

#: The method used.
METHOD = "iso18571"


def common_range(test_curve, sim_curve) -> tuple[float, float]:
    """The range both curves' shown x cover; ``ValueError`` if they share none."""
    tx, sx = np.asarray(test_curve.shown_x, float), np.asarray(sim_curve.shown_x, float)
    if len(tx) < 2 or len(sx) < 2:
        raise ValueError("a curve has fewer than two points")
    lo, hi = max(tx[0], sx[0]), min(tx[-1], sx[-1])
    if not hi > lo:
        raise ValueError(f"the curves have no common range: the test runs {tx[0]:g} .. "
                         f"{tx[-1]:g}, the simulation {sx[0]:g} .. {sx[-1]:g}")
    return float(lo), float(hi)


def _inside(name: str, x, y, lo: float, hi: float):
    """*x*, *y* cut to ``lo .. hi`` with the sample on each side kept (so the ends can be
    interpolated), checked for time and gaps."""
    x, y = _check_time(x, y, name)
    first = max(int(np.searchsorted(x, lo, side="right")) - 1, 0)
    last = min(int(np.searchsorted(x, hi, side="left")) + 1, len(x))
    xs, ys = x[first:last], y[first:last]
    gaps = np.flatnonzero(~np.isfinite(ys))
    if len(gaps):
        raise ValueError(f"the {name} has a gap (a value that is not a number) at x = "
                         f"{xs[gaps[0]]:g}, inside the interval; the rating needs every value")
    return xs, ys


def rate_curves(test_curve, sim_curve, interval=None, dt: float | None = None):
    """The ISO/TS 18571 :class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` of
    *sim_curve* against *test_curve* over *interval* (default: :func:`common_range`).

    Raises ``ValueError`` (with a message naming what is wrong) for anything the method or
    the preparation refuses. *dt* overrides the step the curves are resampled to when their
    points differ."""
    lo, hi = common_range(test_curve, sim_curve)
    if interval is not None:
        a, b = (float(v) for v in interval)
        if not (np.isfinite(a) and np.isfinite(b) and b > a):
            raise ValueError(f"the interval ({a:g}, {b:g}) is empty or not a number")
        lo, hi = max(lo, a), min(hi, b)
        if not hi > lo:
            raise ValueError(f"the interval ({a:g}, {b:g}) lies outside the common range "
                             f"{common_range(test_curve, sim_curve)[0]:g} .. "
                             f"{common_range(test_curve, sim_curve)[1]:g}")
    tx, ty = _inside("test curve", test_curve.shown_x, test_curve.shown_y, lo, hi)
    sx, sy = _inside("simulation curve", sim_curve.shown_x, sim_curve.shown_y, lo, hi)
    if dt is None and not (len(tx) == len(sx) and np.array_equal(tx, sx)):
        dt = min(float(np.diff(tx).mean()), float(np.diff(sx).mean()))
    from HBMToolbox import ObjectiveRatings

    try:
        return ObjectiveRatings.rate((tx, ty), (sx, sy), method=METHOD, interval=(lo, hi), dt=dt)
    except ValueError as exc:
        raise ValueError(f"ISO 18571 cannot rate these curves: {exc}") from exc


def describe(rating, test_name: str, sim_name: str) -> str:
    """The rating as text for a dialog or the clipboard: overall rating and grade, every
    sub-score with its weight, the interval, the number of samples and the step, the two
    curves, and the method's notes."""
    t0, t1 = rating.interval
    step = (t1 - t0) / max(rating.n_samples - 1, 1)
    lines = [f"ISO/TS 18571 rating: {rating.value:.4f}  ({rating.grade})",
             f"Test:        {test_name}", f"Simulation:  {sim_name}", "",
             "Sub-scores (weight):"]
    for sub in rating.subscores:
        lines.append(f"  {sub.name:<10s} {sub.value:.4f}  (w = {sub.weight:g})")
    shift = rating["phase"].detail.get("shift") if any(
        s.name == "phase" for s in rating.subscores) else None
    lines += ["", f"Interval:    {t0:g} .. {t1:g}",
              f"Samples:     {rating.n_samples}  (step {step:.6g})"]
    if shift is not None:
        lines.append(f"Phase shift: {shift} samples")
    if rating.notes:
        lines += ["", "Notes:"] + [f"  {note}" for note in rating.notes]
    return "\n".join(lines)


def short(rating) -> str:
    """For a list cell: ``0.8631 Good``."""
    return f"{rating.value:.4f} {rating.grade}" if rating.grade else f"{rating.value:.4f}"
