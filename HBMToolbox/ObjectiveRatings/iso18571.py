"""ISO/TS 18571 -- objective rating metric for non-ambiguous signals.

The rating a Euro NCAP virtual-testing dossier is graded on. One number ``R`` in
0..1 for how well an analysed (CAE) curve reproduces a reference (test) curve,
combining four independently computed sub-scores::

    R = w_Z*Z + w_P*E_P + w_M*E_M + w_S*E_S      w = 0.4, 0.2, 0.2, 0.2

*Z*, the **corridor** score, is CORA's: an inner and an outer corridor of half
width ``a0*T_norm`` and ``b0*T_norm`` about the reference, scoring 1 inside the
inner, 0 outside the outer and declining with exponent ``k_Z`` between, averaged
over the interval. The other three come from EEARTH: **phase** (``E_P``) from the
sample shift that maximises the zero-normalised cross-correlation, **magnitude**
(``E_M``) from an L1 residual after dynamic time warping, and **slope** (``E_S``)
from the same residual on the smoothed derivatives.

Two things this module will not pretend about
---------------------------------------------
**The interval is not part of the standard.** ISO/TS 18571 defines the rating of
two signals over a given interval and says nothing about choosing one, nor about
filtering. Pass ``interval=`` explicitly where the answer must be defensible; see
:func:`~HBMToolbox.ObjectiveRatings.signals.automatic_interval` for CORA's rule
and why it is kept at arm's length.

**The warping path is under-specified, and this costs accuracy in E_M.** The
standard prescribes "classical DTW" with a squared local cost, which taken
literally is unconstrained. CORAplus 4.2.0 evidently constrains the path: run
unconstrained, ``E_M`` departs from its published Annex A results by up to 0.22,
and no documented step pattern or slope constraint accounts for it. A
Sakoe-Chiba band of ``0.1`` of the interval's sampling intervals reproduces those
results to within 0.011 -- close, and *fitted*, not read off a specification.
So :data:`DTW_BAND` is the default because it is the one that agrees with the
reference implementation, ``dtw_band=None`` gives the literal reading of the
standard, and neither is claimed to be exact. Every other component -- ``Z``,
``E_P``, ``E_S``, the shift and its correlation -- reproduces Annex A to better
than 5e-4.

References
----------
ISO/TS 18571:2014, *Road vehicles -- Objective rating metric for non-ambiguous
signals*; CORAplus 4.2.0 User's Manual, section 8 (PDB, 2026); Gehre, Gades and
Wernicke, *Objective rating of signals using test and simulation responses*,
ESV 2009, paper 09-0407.
"""

from __future__ import annotations

import numpy as np

from .ratings import Rating, SubScore, register
from .signals import Prepared, prepare

#: Relative half width of the inner corridor.
A0 = 0.05
#: Relative half width of the outer corridor.
B0 = 0.5
#: Exponent of the corridor decline between inner and outer corridor.
K_Z = 2
#: Maximum allowable time shift, as a fraction of the evaluation interval.
EPS_P = 0.2
#: Exponent of the phase score.
K_P = 1
#: Maximum allowable magnitude error (an L1 residual ratio).
EPS_M = 0.5
#: Exponent of the magnitude score.
K_M = 1
#: Maximum allowable slope error (an L1 residual ratio on the derivatives).
EPS_S = 2.0
#: Exponent of the slope score.
K_S = 1
#: Sub-rating weights, in the order they are combined.
WEIGHTS = {"corridor": 0.4, "phase": 0.2, "magnitude": 0.2, "slope": 0.2}
#: Sakoe-Chiba band for the warping path, as a fraction of the interval's
#: sampling intervals. Empirical -- see the module docstring.
DTW_BAND = 0.1
#: Lower bounds of the rating bands, best first.
GRADES = (("Excellent", 0.94), ("Good", 0.80), ("Fair", 0.58), ("Poor", 0.0))


def grade(value: float) -> str:
    """The ISO 18571 verbal band for a rating.

    Examples
    --------
    >>> grade(0.95), grade(0.94), grade(0.58)
    ('Excellent', 'Good', 'Poor')
    """
    for name, lower in GRADES:
        if value > lower:
            return name
    return GRADES[-1][0]


def corridor_score(test, cae, a0: float = A0, b0: float = B0, k: int = K_Z):
    """Corridor score ``Z`` and its corridor half widths.

    Returns
    -------
    tuple
        ``(Z, detail)``, *detail* carrying ``t_norm``, ``delta_inner`` and
        ``delta_outer``.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 1.0, 11)
    >>> z, d = corridor_score(np.sin(t), np.sin(t))
    >>> float(z)
    1.0
    """
    test = np.asarray(test, dtype=float)
    cae = np.asarray(cae, dtype=float)
    if not 0.0 <= a0 < b0 <= 1.0:
        raise ValueError(f"need 0 <= a0 < b0 <= 1, got a0={a0}, b0={b0}")
    t_norm = float(max(abs(test.min()), abs(test.max())))
    if t_norm <= 0.0:
        raise ValueError("reference curve is identically zero over the "
                         "evaluation interval; no corridor can be built")
    di, do = a0 * t_norm, b0 * t_norm
    dev = np.abs(cae - test)
    with np.errstate(invalid="ignore"):
        between = ((do - dev) / (do - di)) ** k
    z = float(np.where(dev < di, 1.0, np.where(dev > do, 0.0, between)).mean())
    return z, {"t_norm": t_norm, "delta_inner": di, "delta_outer": do}


def _zncc(test: np.ndarray, cae: np.ndarray, m: int) -> float:
    """Zero-normalised cross-correlation pairing ``cae[i]`` with ``test[i+m]``."""
    if m >= 0:
        a, b = cae[:cae.size - m], test[m:]
    else:
        a, b = cae[-m:], test[:test.size + m]
    if a.size < 2:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return 0.0 if den == 0.0 else float((a * b).sum() / den)


def phase_score(test, cae, eps_p: float = EPS_P, k: int = K_P):
    """Phase score ``E_P``, the best shift, and the correlation it reached.

    The CAE curve is shifted by whole samples either way, up to
    ``eps_p * n_intervals``; the shift maximising the zero-normalised
    cross-correlation is the phase error. A positive shift pairs ``cae[i]`` with
    ``test[i + m]`` -- the sign convention CORAplus reports.

    Returns
    -------
    tuple
        ``(E_P, shift, detail)``, *detail* carrying ``rho`` and ``max_shift``.
    """
    test = np.asarray(test, dtype=float)
    cae = np.asarray(cae, dtype=float)
    n_int = test.size - 1
    m_max = int(eps_p * n_int)
    if m_max < 1:
        return 1.0, 0, {"rho": _zncc(test, cae, 0), "max_shift": m_max}
    shifts = range(-m_max, m_max + 1)
    rhos = {m: _zncc(test, cae, m) for m in shifts}
    shift = max(rhos, key=lambda m: rhos[m])
    if shift == 0:
        score = 1.0
    else:
        score = max(0.0, (m_max - abs(shift)) / m_max) ** k
    return score, shift, {"rho": rhos[shift], "max_shift": m_max}


def _overlap(test: np.ndarray, cae: np.ndarray, m: int):
    """The parts of both curves that remain paired after shifting by *m*."""
    if m >= 0:
        return test[m:], cae[:cae.size - m]
    return test[:test.size + m], cae[-m:]


def _dtw_path(test: np.ndarray, cae: np.ndarray, band: int | None = None):
    """Classical DTW; returns the two curves resampled along the optimal path.

    Squared local cost ``(cae[i] - test[j])**2``, the three-way step pattern, and
    a traceback from ``(n-1, n-1)`` to ``(0, 0)`` preferring the diagonal. With
    *band* set, the path is confined to ``|i - j| <= band`` (Sakoe-Chiba).

    The forward pass runs over anti-diagonals: every cell on one depends only on
    the two before it, so each is a single vectorised step rather than a Python
    loop over n^2 cells. Only the step taken is kept (one int8 per cell), not the
    cumulative cost matrix.
    """
    n = int(test.size)
    if n * n > 2 ** 29:                        # 512 MB of int8 backpointers
        raise ValueError(
            f"{n} samples is too many to warp (the path matrix would need "
            f"{n * n / 2**20:.0f} MB); rate a shorter interval, or pass dt= to "
            f"prepare() to resample onto a coarser grid first")
    inf = np.inf
    steps = np.zeros((n, n), dtype=np.int8)    # 0 diagonal, 1 up (i-1), 2 left
    prev2 = np.full(n, inf)
    prev1 = np.full(n, inf)

    for k in range(2 * n - 1):
        i = np.arange(max(0, k - n + 1), min(n - 1, k) + 1)
        j = k - i
        if band is not None:
            keep = np.abs(i - j) <= band
            i, j = i[keep], j[keep]
        cur = np.full(n, inf)
        if i.size:
            cost = (cae[i] - test[j]) ** 2
            if k == 0:
                cur[i] = cost
            else:
                back = np.maximum(i - 1, 0)
                first = i > 0
                up = np.where(first, prev1[back], inf)
                diag = np.where(first, prev2[back], inf)
                left = prev1[i]
                best = np.minimum(np.minimum(up, left), diag)
                cur[i] = cost + best
                steps[i, j] = np.where(diag <= np.minimum(up, left), 0,
                                       np.where(up <= left, 1, 2))
        prev2, prev1 = prev1, cur

    if not np.isfinite(prev1[n - 1]):
        raise ValueError("no warping path exists within the band; "
                         "widen dtw_band or set it to None")

    i = j = n - 1
    pi, pj = [i], [j]
    while i > 0 or j > 0:
        step = steps[i, j]
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        elif step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
        pi.append(i)
        pj.append(j)
    return cae[pi[::-1]], test[pj[::-1]]


def _residual_ratio(cae: np.ndarray, test: np.ndarray) -> float:
    """``||cae - test||_1 / ||test||_1``, the error shape both EEARTH scores use."""
    den = float(np.abs(test).sum())
    if den == 0.0:
        raise ValueError("reference curve is identically zero; "
                         "no relative error can be formed")
    return float(np.abs(cae - test).sum() / den)


def _penalty(err: float, limit: float, k: int) -> float:
    """``((limit - err)/limit)**k``, clamped -- the EEARTH scoring shape."""
    if err <= 0.0:
        return 1.0
    return max(0.0, (limit - err) / limit) ** k


def magnitude_score(test, cae, eps_m: float = EPS_M, k: int = K_M,
                    band: int | None = None):
    """Magnitude score ``E_M``: the L1 residual after dynamic time warping.

    Expects the curves already truncated to their overlap after the phase shift.
    """
    test = np.asarray(test, dtype=float)
    cae = np.asarray(cae, dtype=float)
    cae_w, test_w = _dtw_path(test, cae, band)
    err = _residual_ratio(cae_w, test_w)
    return _penalty(err, eps_m, k), {"error": err, "path_length": int(cae_w.size)}


def _slope(y: np.ndarray) -> np.ndarray:
    """Central-difference slope, then a 9-point moving average.

    Forward difference at the first sample, backward at the last. The average
    shrinks symmetrically at both ends (to 7, 5, 3 and finally 1 point), so it
    never straddles the curve's edge. Unit sample spacing throughout: both slope
    curves are divided by the same dt and the score is a ratio, so it cancels.
    """
    d = np.empty_like(y)
    d[1:-1] = (y[2:] - y[:-2]) / 2.0
    d[0] = y[1] - y[0]
    d[-1] = y[-1] - y[-2]
    n = d.size
    cum = np.concatenate(([0.0], np.cumsum(d)))
    i = np.arange(n)
    half = np.minimum(np.minimum(i, n - 1 - i), 4)
    lo, hi = i - half, i + half + 1
    return (cum[hi] - cum[lo]) / (hi - lo)


def slope_score(test, cae, eps_s: float = EPS_S, k: int = K_S):
    """Slope score ``E_S``: the same L1 residual on the smoothed derivatives.

    Expects the curves already truncated to their overlap after the phase shift.
    Unlike the magnitude score this one is *not* warped -- it reads the shapes as
    they fall.
    """
    test = np.asarray(test, dtype=float)
    cae = np.asarray(cae, dtype=float)
    err = _residual_ratio(_slope(cae), _slope(test))
    return _penalty(err, eps_s, k), {"error": err}


def iso18571(test, cae, interval=None, dt: float | None = None,
             a0: float = A0, b0: float = B0, k_z: int = K_Z,
             eps_p: float = EPS_P, k_p: int = K_P,
             eps_m: float = EPS_M, k_m: int = K_M,
             eps_s: float = EPS_S, k_s: int = K_S,
             dtw_band: float | None = DTW_BAND) -> Rating:
    """Rate a CAE curve against a test curve per ISO/TS 18571.

    Parameters
    ----------
    test, cae : tuple of array_like or Prepared
        ``(time, value)`` for the reference and analysed curve, or an already
        :func:`~HBMToolbox.ObjectiveRatings.signals.prepare` d pair (pass it as
        *test* and leave *cae* ``None``).
    interval : tuple of float, optional
        ``(t_min, t_max)`` to rate over. Default is the whole shared domain --
        which is a *choice*, not a standard, so state it where it matters.
    dt : float, optional
        Grid to resample onto, if the curves do not already share one.
    a0, b0, k_z, eps_p, k_p, eps_m, k_m, eps_s, k_s : float
        The standard's constants; the defaults are its values.
    dtw_band : float or None
        Sakoe-Chiba band for the warping path, as a fraction of the interval's
        sampling intervals. ``None`` leaves the path unconstrained -- the literal
        reading of the standard. See the module docstring before changing it.

    Returns
    -------
    Rating
        With sub-scores ``corridor``, ``phase``, ``magnitude`` and ``slope``.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 30.0, 301)
    >>> y = np.sin(t / 5.0) * np.exp(-t / 20.0)
    >>> r = iso18571((t, y), (t, y))
    >>> r.value, r.grade
    (1.0, 'Excellent')
    """
    pair = test if isinstance(test, Prepared) else prepare(test, cae, interval, dt)

    z, z_detail = corridor_score(pair.test, pair.cae, a0, b0, k_z)
    e_p, shift, p_detail = phase_score(pair.test, pair.cae, eps_p, k_p)
    test_o, cae_o = _overlap(pair.test, pair.cae, shift)

    band = None
    if dtw_band is not None:
        band = max(1, int(round(dtw_band * pair.n_intervals)))
    e_m, m_detail = magnitude_score(test_o, cae_o, eps_m, k_m, band)
    e_s, s_detail = slope_score(test_o, cae_o, eps_s, k_s)

    p_detail["shift"] = shift
    m_detail["band"] = band
    value = (WEIGHTS["corridor"] * z + WEIGHTS["phase"] * e_p
             + WEIGHTS["magnitude"] * e_m + WEIGHTS["slope"] * e_s)
    return Rating(
        method="iso18571",
        value=value,
        grade=grade(value),
        subscores=(
            SubScore("corridor", z, WEIGHTS["corridor"], z_detail),
            SubScore("phase", e_p, WEIGHTS["phase"], p_detail),
            SubScore("magnitude", e_m, WEIGHTS["magnitude"], m_detail),
            SubScore("slope", e_s, WEIGHTS["slope"], s_detail),
        ),
        interval=pair.interval,
        n_samples=int(pair.time.size),
        notes=list(pair.notes),
    )


register("iso18571", iso18571)
