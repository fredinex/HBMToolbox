"""Plot one curve against another: put both on common sampling points -- numpy only.

Two curves rarely share their sampling points (two runs, a binout and a measurement), so
one cannot be plotted against the other point by point. :func:`rediscretize` interpolates
both, linearly, onto common points of the range in which both exist.

* The common range is the overlap of the two time ranges (it must have a positive
  length). Each time vector must be finite and strictly increasing; nothing is sorted.
* Identical time vectors and no *step*: the points are used as they are, nothing is
  interpolated.
* Otherwise, without a *step*: the sampling points of both curves together, within the
  overlap (its ends are points of one of them). No sample is lost, so neither curve is
  coarsened and no peak falls between two points; the points need not be evenly spaced.
  Points of the two curves closer than a millionth of the finest step are one point.
* With a *step*: a uniform grid that starts at the overlap's start and ends at the last
  point that fits; the overlap's end is a point only if it falls on the grid within
  rounding. A coarser step can miss a peak that lies between two points
  (:func:`sampling_summary` says how many samples fall between the points).
* A NaN is a gap and stays one: a grid point whose neighbouring sample in either curve
  is NaN is NaN (``numpy.interp`` would bridge or smear it). A grid point that hits a
  sample -- exactly or within a few rounding steps, far less than the distance to the next
  sample -- gets that sample's value exactly, whatever the next sample is.

:func:`rediscretize_many` does the same for any number of curves (the corridor of repeated
tests), and :func:`envelope` turns its result into the band: low, high and mean per point.
"""

from __future__ import annotations

import numpy as np

#: The most points a grid may have.
MAX_POINTS = 5_000_000


def parse_step(text: str) -> float:
    """A step typed by the user (a comma is a decimal comma): positive and finite;
    ``ValueError`` otherwise."""
    try:
        value = float(str(text).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"the step must be a positive number, not {text!r}")
    return value


def _check_time(t, v, name: str) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    if len(t) != len(v):
        raise ValueError(f"the {name} has {len(t)} times but {len(v)} values")
    if len(t) < 2:
        raise ValueError(f"the {name} has fewer than two points")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"the time of the {name} has values that are not finite")
    if not np.all(np.diff(t) > 0):
        raise ValueError(f"the time of the {name} is not strictly increasing, so it "
                         f"cannot be interpolated (nothing is sorted)")
    return t, v


def _plan(t1, t2, step):
    """``(lo, hi, grid or None)``: the overlap, and the grid (``None``: use *t1*)."""
    lo, hi = max(t1[0], t2[0]), min(t1[-1], t2[-1])
    if not hi > lo:
        raise ValueError(f"the two curves have no common range: the x curve runs "
                         f"{t1[0]:g} .. {t1[-1]:g}, the y curve {t2[0]:g} .. {t2[-1]:g}")
    if step is None and len(t1) == len(t2) and np.array_equal(t1, t2):
        return lo, hi, None
    if step is None:
        return lo, hi, _union_grid(lo, hi, [t1, t2])
    return lo, hi, _step_grid(lo, hi, step)


def _union_grid(lo: float, hi: float, ts: list[np.ndarray]) -> np.ndarray:
    """The sampling points of all *ts* within ``lo .. hi``, sorted; points closer than a
    millionth of the finest step are one (the first of them)."""
    finest = min(float(np.diff(t).min()) for t in ts)
    grid = np.sort(np.concatenate([t[(t >= lo) & (t <= hi)] for t in ts]))
    keep = np.concatenate(([True], np.diff(grid) > 1e-6 * finest))
    grid = grid[keep]
    if abs(grid[-1] - hi) <= 1e-6 * finest:
        grid[-1] = hi
    if len(grid) > MAX_POINTS:
        raise ValueError(f"{len(grid)} sampling points are too many (at most {MAX_POINTS})")
    return grid


def _step_grid(lo: float, hi: float, step: float) -> np.ndarray:
    """The grid ``lo, lo + step, ...`` up to the last point that fits (``hi`` itself only
    if it falls on the grid within rounding)."""
    step = float(step)
    if not (np.isfinite(step) and step > 0):
        raise ValueError(f"the step must be positive and finite, not {step!r}")
    ratio = (hi - lo) / step
    if ratio + 1 > MAX_POINTS:
        raise ValueError(f"{ratio + 1:.3g} sampling points are too many (at most {MAX_POINTS}):"
                         f" use a larger step")
    count = int(np.floor(ratio + 1e-9 * max(1.0, ratio)))
    grid = lo + step * np.arange(count + 1)
    if abs(grid[-1] - hi) <= 1e-9 * (hi - lo):
        grid[-1] = hi
    return grid


def _interp(t: np.ndarray, v: np.ndarray, g: np.ndarray) -> np.ndarray:
    """*v* (at the increasing times *t*) at *g*, linearly; NaN stays a gap."""
    n = len(t)
    left = np.clip(np.searchsorted(t, g, side="right") - 1, 0, n - 2)
    right = left + 1
    t0, t1, v0, v1 = t[left], t[right], v[left], v[right]
    with np.errstate(invalid="ignore"):
        out = v0 + (g - t0) / (t1 - t0) * (v1 - v0)       # NaN if either neighbour is
    # hits -- exact or within a few rounding steps (0.1 * 3 is not 0.3), never more than
    # a millionth of the interval -- are the sample itself, so a gap next to it is no gap
    near = np.minimum(8.0 * np.spacing(np.maximum(np.abs(t0), np.abs(t1))), 1e-6 * (t1 - t0))
    out = np.where(np.abs(g - t0) <= near, v0, out)
    return np.where(np.abs(g - t1) <= near, v1, out)


def _summary(lo, hi, grid, ts) -> str:
    if grid is None:
        return "identical sampling points: used as they are"
    if len(grid) < 2:
        return f"common range {lo:g} .. {hi:g}, {len(grid)} point"
    steps = np.diff(grid)
    if np.allclose(steps, steps[0], rtol=1e-9, atol=0.0):
        text = f"common range {lo:g} .. {hi:g}, {len(grid)} points, step {steps.mean():.6g}"
    else:
        text = (f"common range {lo:g} .. {hi:g}, {len(grid)} points (the samples of all "
                f"curves), step {steps.min():.6g} .. {steps.max():.6g}")
    lost = sum(_samples_between(t, lo, hi, grid) for t in ts)
    if lost:
        text += (f"; {lost} sample{'s' if lost != 1 else ''} of the curves "
                 f"fall{'' if lost != 1 else 's'} between the points (a peak there is lost)")
    return text


def _samples_between(t: np.ndarray, lo: float, hi: float, grid: np.ndarray) -> int:
    """How many samples of *t* within ``lo .. hi`` are no point of *grid* (a peak there
    is lost)."""
    inner = t[(t >= lo) & (t <= hi)]
    if not len(inner):
        return 0
    k = np.clip(np.searchsorted(grid, inner), 1, len(grid) - 1)
    gap = np.minimum(np.abs(grid[k] - inner), np.abs(grid[k - 1] - inner))
    return int(np.count_nonzero(gap > 1e-6 * float(np.diff(t).min())))


def sampling_summary(t1, t2, step: float | None = None) -> str:
    """What :func:`rediscretize` will do, in words (``ValueError`` if it cannot)."""
    t1 = np.asarray(t1, dtype=float).ravel()
    t2 = np.asarray(t2, dtype=float).ravel()
    t1, _ = _check_time(t1, t1, "x curve")
    t2, _ = _check_time(t2, t2, "y curve")
    lo, hi, grid = _plan(t1, t2, step)
    return _summary(lo, hi, grid, [t1, t2])


def rediscretize(t1, v1, t2, v2, step: float | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t, a, b)``: curve 1 (``t1``, ``v1``) and curve 2 on common sampling points *t*.

    See the module's description. ``ValueError`` for a time that is not finite or not
    strictly increasing (naming the x curve -- 1 -- or the y curve -- 2), for ranges that
    do not overlap, for a step that is not positive and finite and for more than
    :data:`MAX_POINTS` points.
    """
    t1, v1 = _check_time(t1, v1, "x curve")
    t2, v2 = _check_time(t2, v2, "y curve")
    _lo, _hi, grid = _plan(t1, t2, step)
    if grid is None:
        return t1.copy(), v1.copy(), v2.copy()
    return grid, _interp(t1, v1, grid), _interp(t2, v2, grid)


# ------------------------------------------------------------------ many curves, corridors

def _plan_many(ts: list[np.ndarray], step: float | None):
    """:func:`_plan` for any number of curves: ``(lo, hi, grid or None)``."""
    lo, hi = max(t[0] for t in ts), min(t[-1] for t in ts)
    if not hi > lo:
        runs = ", ".join(f"curve {i + 1} runs {t[0]:g} .. {t[-1]:g}" for i, t in enumerate(ts))
        raise ValueError(f"the curves have no common range: {runs}")
    if step is None and all(len(t) == len(ts[0]) and np.array_equal(t, ts[0]) for t in ts):
        return lo, hi, None
    if step is None:
        return lo, hi, _union_grid(lo, hi, ts)
    return lo, hi, _step_grid(lo, hi, step)


def _check_many(times, values) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(times) != len(values):
        raise ValueError("there are as many time vectors as value vectors")
    if len(times) < 1:
        raise ValueError("there are no curves")
    ts, vs = [], []
    for i, (t, v) in enumerate(zip(times, values, strict=True)):
        t, v = _check_time(t, v, f"curve {i + 1}")
        ts.append(t)
        vs.append(v)
    return ts, vs


def sampling_summary_many(times, step: float | None = None) -> str:
    """:func:`sampling_summary` for any number of curves."""
    ts, _ = _check_many(times, [np.asarray(t, dtype=float) for t in times])
    lo, hi, grid = _plan_many(ts, step)
    return _summary(lo, hi, grid, ts)


def rediscretize_many(times, values, step: float | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """``(t, array)``: the curves (``times[i]``, ``values[i]``) on common sampling points
    *t*; ``array`` is ``(n_points, n_curves)``.

    :func:`rediscretize` for any number of curves, with the same rules: the common range is
    the overlap of all of them, without a step the samples of all of them, identical time
    vectors are used as they are, a NaN stays a gap, and the errors are the same, naming the
    curve by its number (``curve 3``).
    """
    t, columns = common_columns(times, values, step)
    out = np.empty((len(t), len(times)))          # filled column by column: no second copy
    for i, column in enumerate(columns):
        out[:, i] = column
    return t, out


def common_columns(times, values, step: float | None = None):
    """``(t, columns)``: the common points of :func:`rediscretize_many` and an iterator
    over the curves on them, one array at a time -- for what combines them as it goes (a
    sum, a resultant, an envelope) and never needs all of them at once."""
    ts, vs = _check_many(times, values)
    _lo, _hi, grid = _plan_many(ts, step)
    if grid is None:
        return ts[0].copy(), (v for v in vs)
    return grid, (_interp(t, v, grid) for t, v in zip(ts, vs, strict=True))


def envelope_of(times, values, step: float | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(t, low, high, mean)``: :func:`envelope` of the curves on their common points
    (:func:`common_columns`), taken curve by curve -- the memory of four result arrays
    and one curve, not of a points x curves matrix."""
    t, columns = common_columns(times, values, step)
    low = np.full(len(t), np.inf)
    high = np.full(len(t), -np.inf)
    total = np.zeros(len(t))
    gap = np.zeros(len(t), dtype=bool)
    count = 0
    for column in columns:
        column = np.asarray(column, dtype=float)
        gap |= np.isnan(column)
        np.fmin(low, column, out=low)
        np.fmax(high, column, out=high)
        total += column
        count += 1
    mean = total / count
    low[gap] = high[gap] = mean[gap] = np.nan
    return t, low, high, mean


def envelope(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(low, high, mean)`` per row of *values* (``(n_points, n_curves)``): the corridor.

    A point where any curve has a gap (NaN) is a gap in all three: a band made of the
    curves that happen to have a value there would be narrower than the truth, and a
    narrower band is a claim the data do not make.
    """
    values = np.asarray(values, dtype=float)
    gap = np.isnan(values).any(axis=1)
    with np.errstate(invalid="ignore"):
        low, high, mean = values.min(axis=1), values.max(axis=1), values.mean(axis=1)
    low, high, mean = (np.where(gap, np.nan, a) for a in (low, high, mean))
    return low, high, mean
