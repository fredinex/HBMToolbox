"""Signal filtering for injury post-processing (SAE J211 CFC filter).

``scipy`` is imported lazily and only here; CFC filtering is opt-in so the rest
of the package needs only numpy.
"""

from __future__ import annotations

import numpy as np

from .criteria import check_uniform_time


def cfc_filter(time, signal, cfc: int = 1000, time_unit: float = 1e-3,
               axis: int = -1) -> np.ndarray:
    """SAE J211 CFC (phaseless 4-pole Butterworth) filter.

    Parameters
    ----------
    time : array_like
        Uniformly sampled time vector (used only for the sample interval). It is
        checked (:func:`~HBMToolbox.InjuryExtractor.criteria.check_uniform_time`)
        rather than assumed: the whole filter is derived from one ``dt``, so a
        record whose rate changed halfway through has no single sample interval
        to derive it from, and the mean of the two is a rate neither half was
        sampled at.
    signal : array_like
        Signal to filter.
    axis : int
        Axis of ``signal`` to filter along (default the last). Pass ``axis=0`` for
        the ``(n_states, n_elem)`` element arrays, whose time axis is the first.
    cfc : int
        Channel Frequency Class (e.g. ``1000`` for head acceleration, ``60`` or
        ``180`` for angular velocity).
    time_unit : float
        Duration of one ``time`` unit in **seconds** (``1e-3`` for ms -- the
        kg-mm-ms HBM default -- ``1.0`` for s). The J211 coefficients are defined
        for a sample interval in seconds, so the raw ``dt`` from ``time`` is
        rescaled by this; getting it wrong detunes the cutoff by that factor and
        can drive the filter into a degenerate (singular) state.

    Returns
    -------
    numpy.ndarray
        The zero-phase filtered signal.

    Raises
    ------
    ValueError
        If ``time`` is not strictly increasing or not uniformly sampled, or if
        its sample interval is too coarse for ``cfc`` (the prewarp is only valid
        below Nyquist).
    ImportError
        If ``scipy`` is not installed.

    Notes
    -----
    Requires ``scipy`` (the optional ``[tools]`` extra). Applies the J211 digital
    Butterworth coefficients forward and backward (``scipy.signal.filtfilt``) so
    the response is phaseless and effectively 4-pole.

    A resultant is filtered by filtering its *components* and forming the
    resultant from them, never the other way round -- see
    :meth:`.InjuryExtractor._resultant_accel`.
    """
    try:
        from scipy.signal import filtfilt
    except ImportError as exc:  # pragma: no cover - exercised without scipy
        raise ImportError(
            "cfc_filter requires scipy; install pyHBMToolbox[tools]"
        ) from exc

    # One dt stands for the whole record below, so the record has to be one
    # that a single dt can stand for -- strictly increasing (a concatenated
    # restart is not) and evenly stepped (a changed output interval is not).
    time = check_uniform_time(time, what="time")
    signal = np.asarray(signal, dtype=float)
    dt = float(np.mean(np.diff(time))) * time_unit

    wd = 2.0 * np.pi * cfc * 2.0775
    # The bilinear prewarp tan(wd*dt/2) is only valid below Nyquist; at/above it
    # the digital filter degenerates (poles on the unit circle) and scipy's
    # filtfilt fails with an opaque "singular matrix". Catch it with a message
    # that points at the usual cause: a sample rate too low for this CFC, often a
    # time-unit mismatch (e.g. ms data filtered as if seconds).
    if not 0.0 < wd * dt / 2.0 < np.pi / 2.0:
        raise ValueError(
            f"CFC {cfc} cutoff is too high for the sample interval dt={dt:g} s "
            f"(needs dt < {1.0 / (cfc * 2.0775 * 2.0):g} s). Check 'time_unit': "
            f"kg-mm-ms decks need time_unit=1e-3, not the default for seconds."
        )
    # filtfilt pads each end by 3 * (filter order + 1) = 9 samples and needs
    # more than that to work on; below it scipy says only "padlen".
    if signal.shape[axis] <= 9:
        raise ValueError(
            f"CFC filtering needs more than 9 samples, got {signal.shape[axis]}: "
            f"the record is too short to filter (check the output interval of "
            f"the binout channel).")
    wa = np.tan(wd * dt / 2.0)
    den = 1.0 + np.sqrt(2.0) * wa + wa * wa
    a0 = wa * wa / den
    b_coef = [a0, 2.0 * a0, a0]
    a_coef = [
        1.0,
        -(-2.0 * (wa * wa - 1.0) / den),
        -((-1.0 + np.sqrt(2.0) * wa - wa * wa) / den),
    ]
    return filtfilt(b_coef, a_coef, signal, axis=axis)


def cfc_filter_up_to_erosion(time, values, cfc: int, time_unit: float = 1e-3):
    """CFC-filter each element's history up to its erosion: ``(filtered, short)``.

    *values* is a ``(n_states, n_elem)`` element array. An eroded element writes
    non-finite values from its erosion on, and :func:`cfc_filter` over the whole
    column would carry them -- forward *and* backward -- over every state, the
    ones before the erosion too: the element would read as never measured. So
    each element is filtered over its finite states before its first non-finite
    one, and is NaN from there on (as :func:`cfc_filter` cannot say what a
    deleted element did). An element with 9 or fewer such states is too short to
    filter: it is NaN throughout, and ``short`` counts those.
    """
    values = np.asarray(values, dtype=float)
    bad = ~np.isfinite(values)
    if not bad.any():
        return cfc_filter(time, values, cfc, time_unit, axis=0), 0
    n_states = values.shape[0]
    valid = np.where(bad.any(axis=0), bad.argmax(axis=0), n_states)   # per element
    out = np.full_like(values, np.nan)
    short = 0
    for n in np.unique(valid):
        cols = np.flatnonzero(valid == n)
        if n <= 9:
            short += int(len(cols)) if n else 0      # (none at all: not measured)
            continue
        out[:n, cols] = cfc_filter(np.asarray(time)[:n], values[:n, cols], cfc,
                                   time_unit, axis=0)
    return out, short

