"""Getting two curves onto one grid before either is scored.

Every metric here compares a reference (test) curve with an analysed (CAE) curve
sample by sample, which presumes something the two files rarely arrive with: a
common, uniform time grid over a common interval. This module establishes that,
and -- the part that matters -- records when it had to change anything to get
there, because a resampled curve is not the curve that was measured.

The interval is the sharper issue. ISO/TS 18571 defines only how to rate two
signals; which part of a signal to rate, and how to filter it, are outside the
document. The automatic rule in :func:`automatic_interval` is CORA's own, kept
here so a CORAplus evaluation can be reproduced -- but two conforming
implementations can return different numbers for the same pair of curves purely
by disagreeing on the interval, which is why :class:`Prepared` carries the
interval it used and :class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` reports
it. Prefer stating the interval explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Prepared:
    """Two curves on one uniform grid, and what it cost to put them there.

    Attributes
    ----------
    time : numpy.ndarray
        The shared, uniformly spaced time vector.
    test, cae : numpy.ndarray
        Reference and analysed values on :attr:`time`.
    interval : tuple of float
        ``(t_min, t_max)`` -- ``time[0]`` and ``time[-1]``, kept explicitly
        because it is the thing a reader most needs alongside a rating.
    notes : list of str
        What had to be done: an interval clipped to the shared domain, a curve
        resampled onto the other's grid. Empty means the curves were rated as
        they arrived.
    """

    time: np.ndarray
    test: np.ndarray
    cae: np.ndarray
    interval: tuple[float, float]
    notes: list[str] = field(default_factory=list)

    @property
    def dt(self) -> float:
        """The mean sample interval.

        Mean rather than first, because a measured file can carry a repeated
        timestamp or two; :attr:`notes` says so when the grid is not uniform.
        """
        return float(np.diff(self.time).mean())

    @property
    def n_intervals(self) -> int:
        """Number of sampling *intervals* (``len(time) - 1``).

        The phase score's shift limit is a fraction of this, not of the sample
        count -- one off-by-one here moves every phase score in a study.
        """
        return int(len(self.time) - 1)


def _as_curve(curve, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Split a ``(time, value)`` pair into validated float arrays."""
    try:
        t, y = curve
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a (time, value) pair") from None
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if t.size != y.size:
        raise ValueError(f"{what}: time and value differ in length "
                         f"({t.size} vs {y.size})")
    if t.size < 3:
        raise ValueError(f"{what}: need at least 3 samples, got {t.size}")
    if not np.all(np.diff(t) >= 0.0):
        raise ValueError(f"{what}: time must not run backwards")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{what}: values must all be finite")
    return t, y


def _is_uniform(t: np.ndarray, rtol: float = 1e-6) -> bool:
    """True when *t* is uniformly spaced to within *rtol* of its mean step."""
    d = np.diff(t)
    return bool(np.all(np.abs(d - d.mean()) <= rtol * abs(d.mean())))


def automatic_interval(time, value, a_thres: float = 0.03, b_thres: float = 0.075,
                       a_eval: float = 0.01, b_delta_end: float = 0.2,
                       y_norm: float | None = None) -> tuple[float, float]:
    """CORA's automatic interval of evaluation for a reference curve.

    The start is the first time ``|x| > a_thres * y_norm``, the end the last time
    ``|x| > b_thres * y_norm``; the span is then padded by ``a_eval`` of its own
    length at both ends and clipped to the curve's domain. With *b_delta_end*
    non-zero the end is first pulled back over any flat-but-oscillating tail --
    the longest run ending at the last sample whose values span no more than
    ``b_delta_end * y_norm``.

    Parameters
    ----------
    time, value : array_like
        The **reference** curve. The interval is a property of the test signal;
        the CAE curve does not get a vote.
    a_thres, b_thres, a_eval, b_delta_end : float
        CORAplus's ``A_THRES`` / ``B_THRES`` / ``A_EVAL`` / ``B_DELTA_END``.
        Defaults are the values its ISO 18571 example ships.
    y_norm : float, optional
        Normalising amplitude. Default is the reference curve's absolute
        extremum, CORAplus's ``Y_NORM extremum``.

    Returns
    -------
    tuple of float
        ``(t_min, t_max)``.

    Notes
    -----
    **This is not part of ISO/TS 18571**, which rates a given interval and says
    nothing about choosing one. It is reproduced from the CORAplus manual so a
    CORAplus run can be matched, and it is *not* covered by the verification
    fixtures -- every case in the standard's Annex A specifies its interval
    explicitly, so nothing here has been checked against a reference result.
    State the interval yourself where the answer has to be defensible.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 10.0, 101)
    >>> y = np.exp(-((t - 5.0) ** 2))
    >>> lo, hi = automatic_interval(t, y, b_delta_end=0.0)
    >>> bool(lo < 5.0 < hi)
    True
    """
    t, y = _as_curve((time, value), "reference curve")
    norm = float(np.max(np.abs(y))) if y_norm is None else float(y_norm)
    if norm <= 0.0:
        raise ValueError("reference curve is identically zero; "
                         "no interval can be derived from it")

    above_a = np.nonzero(np.abs(y) > a_thres * norm)[0]
    above_b = np.nonzero(np.abs(y) > b_thres * norm)[0]
    if above_a.size == 0 or above_b.size == 0:
        return float(t[0]), float(t[-1])
    t_a = float(t[above_a[0]])
    i_b = int(above_b[-1])

    if b_delta_end > 0.0:
        # Walk back while the tail from here to the end stays inside the
        # corridor; the first index that does is where the signal stops saying
        # anything new. cummax/cummin from the right gives it without a loop.
        band = b_delta_end * norm
        hi = np.maximum.accumulate(y[::-1])[::-1]
        lo = np.minimum.accumulate(y[::-1])[::-1]
        flat = np.nonzero((hi - lo) <= band)[0]
        if flat.size and int(flat[0]) < i_b:
            i_b = int(flat[0])
    t_b = float(t[i_b])

    pad = a_eval * (t_b - t_a)
    return max(t_a - pad, float(t[0])), min(t_b + pad, float(t[-1]))


def prepare(test, cae, interval=None, dt: float | None = None) -> Prepared:
    """Put reference and analysed curve on one uniform grid over one interval.

    Both curves are restricted to *interval*, clipped to the domain they share.
    If they already sit on the same uniform grid, those samples are used
    untouched -- resampling a curve that needs no resampling would perturb every
    score for nothing. Otherwise both are linearly interpolated onto a uniform
    grid over the interval, and the note says so.

    Parameters
    ----------
    test, cae : tuple of array_like
        ``(time, value)`` for the reference and the analysed curve.
    interval : tuple of float, optional
        ``(t_min, t_max)``. Default is the whole shared domain.
    dt : float, optional
        Sample interval to resample onto. Only consulted when resampling is
        needed; default is the finer of the two curves' mean steps.

    Returns
    -------
    Prepared

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 1.0, 11)
    >>> p = prepare((t, t), (t, 2 * t))
    >>> p.n_intervals, p.notes
    (10, [])
    >>> p2 = prepare((t, t), (t, 2 * t), interval=(0.0, 2.0))
    >>> p2.interval, len(p2.notes)
    ((0.0, 1.0), 1)
    """
    tt, yt = _as_curve(test, "test curve")
    tc, yc = _as_curve(cae, "cae curve")
    notes: list[str] = []

    lo_dom = max(float(tt[0]), float(tc[0]))
    hi_dom = min(float(tt[-1]), float(tc[-1]))
    if not hi_dom > lo_dom:
        raise ValueError("test and cae curves do not overlap in time "
                         f"([{tt[0]:g}, {tt[-1]:g}] vs [{tc[0]:g}, {tc[-1]:g}])")

    if interval is None:
        lo, hi = lo_dom, hi_dom
    else:
        lo, hi = (float(v) for v in interval)
        if not hi > lo:
            raise ValueError(f"interval is empty: ({lo:g}, {hi:g})")
        clipped_lo, clipped_hi = max(lo, lo_dom), min(hi, hi_dom)
        if not clipped_hi > clipped_lo:
            raise ValueError(
                f"interval ({lo:g}, {hi:g}) lies outside the shared domain "
                f"[{lo_dom:g}, {hi_dom:g}]")
        if (clipped_lo, clipped_hi) != (lo, hi):
            notes.append(
                f"interval clipped from ({lo:g}, {hi:g}) to the shared domain "
                f"({clipped_lo:g}, {clipped_hi:g})")
        lo, hi = clipped_lo, clipped_hi

    same_grid = (tt.size == tc.size and np.allclose(tt, tc, rtol=0.0,
                                                    atol=1e-9 * max(1.0, abs(hi - lo))))
    if same_grid and dt is None:
        # Already one grid: rate the samples as they are. Interpolating a curve
        # onto the grid it is already on would perturb every score for nothing.
        mask = (tt >= lo - 1e-12) & (tt <= hi + 1e-12)
        grid = tt[mask]
        if grid.size < 3:
            raise ValueError(f"interval ({lo:g}, {hi:g}) holds only "
                             f"{grid.size} samples")
        if not _is_uniform(grid):
            notes.append("shared grid is not uniformly spaced; a phase shift of "
                         "n samples is not a shift of n*dt")
        return Prepared(grid, yt[mask], yc[mask],
                        (float(grid[0]), float(grid[-1])), notes)

    for t_, name in ((tt, "test"), (tc, "cae")):
        if not np.all(np.diff(t_) > 0.0):
            raise ValueError(
                f"{name} curve repeats a timestamp, so it cannot be resampled "
                f"onto the other curve's grid; put both on one grid first")
    step = dt if dt is not None else min(float(np.diff(tt).mean()),
                                         float(np.diff(tc).mean()))
    n = int(np.floor((hi - lo) / step + 1e-9)) + 1
    if n < 3:
        raise ValueError(f"interval ({lo:g}, {hi:g}) holds only {n} samples "
                         f"at dt={step:g}")
    grid = lo + step * np.arange(n)
    notes.append(f"curves resampled onto a common grid at dt={step:g} "
                 f"({n} samples)")
    return Prepared(grid, np.interp(grid, tt, yt), np.interp(grid, tc, yc),
                    (float(grid[0]), float(grid[-1])), notes)
