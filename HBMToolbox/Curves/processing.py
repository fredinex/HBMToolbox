"""Time-range selection, explicit linear resampling and amplitude spectra (NumPy)."""
from __future__ import annotations

import numpy as np

from .crossplot import MAX_POINTS, _check_time, _interp, _step_grid


def check_range(interval=None, step=None):
    if interval is not None:
        if not (isinstance(interval, (list, tuple)) and len(interval) == 2
                and all(isinstance(v, (int, float)) and np.isfinite(v) for v in interval)
                and interval[0] < interval[1]):
            raise ValueError("time range must be two finite increasing numbers")
    if step is not None and not (isinstance(step, (int, float)) and np.isfinite(step) and step > 0):
        raise ValueError("resampling step must be positive and finite")


def crop(x, y, interval=None, step=None):
    """Crop in source x units, after filtering and before scale/offset.

    Boundaries are interpolated, never extrapolated. NaN gaps are preserved;
    resampling is explicit and linear, with no anti-alias filter applied.
    """
    check_range(interval, step)
    x, y = _check_time(x, y, "time curve")
    lo, hi = interval if interval is not None else (float(x[0]), float(x[-1]))
    tolerance = 1e-9 * max(abs(float(x[-1] - x[0])), np.finfo(float).tiny)
    if lo < x[0] - tolerance or hi > x[-1] + tolerance:
        raise ValueError(f"requested range {lo:g} .. {hi:g} is outside {x[0]:g} .. {x[-1]:g}")
    lo, hi = max(lo, float(x[0])), min(hi, float(x[-1]))
    if step is not None:
        grid = _step_grid(lo, hi, step)
        if len(grid) < 2:
            raise ValueError("resampling step leaves fewer than two points in the range")
    else:
        grid = np.concatenate(([lo], x[(x > lo) & (x < hi)], [hi]))
        if len(grid) > MAX_POINTS:
            raise ValueError("too many cropped sampling points")
    return grid, _interp(x, y, grid)


def check_spectrum(time_unit=1e-3, window="hann", remove_mean=True):
    if not isinstance(time_unit, (int, float)) or not np.isfinite(time_unit) or time_unit <= 0:
        raise ValueError("seconds per displayed time unit must be positive and finite")
    if window not in ("hann", "rectangular"):
        raise ValueError("FFT window must be hann or rectangular")
    if not isinstance(remove_mean, bool):
        raise ValueError("FFT mean removal must be a boolean")


def spectrum(x, y, time_unit=1e-3, window="hann", remove_mean=True):
    """One-sided amplitude spectrum in Hz and the displayed signal's units.

    Coherent-gain normalization preserves sinusoidal amplitude; DC and the
    even-length Nyquist bin are not doubled. Nonuniform samples and gaps are
    rejected rather than silently interpolated or filled.
    """
    check_spectrum(time_unit, window, remove_mean)
    x, y = _check_time(x, y, "FFT source")
    if len(x) < 4:
        raise ValueError("FFT needs at least four points")
    if len(x) > MAX_POINTS:
        raise ValueError(f"FFT supports at most {MAX_POINTS} points")
    if not np.all(np.isfinite(y)):
        raise ValueError("FFT cannot cross NaN/Inf gaps; choose a continuous time range")
    dt = float((x[-1] - x[0]) / (len(x) - 1))
    if not np.isfinite(dt * time_unit) or dt * time_unit <= 0:
        raise ValueError("FFT sample interval is not finite and positive")
    if not np.allclose(np.diff(x), dt, rtol=1e-3, atol=dt * 1e-6):
        raise ValueError("FFT needs uniform sampling (0.1% tolerance); explicitly resample first")
    values = y - y.mean() if remove_mean else y
    weights = np.hanning(len(y)) if window == "hann" else np.ones(len(y))
    amplitude = np.abs(np.fft.rfft(values * weights)) / weights.sum()
    amplitude[1:-1 if len(y) % 2 == 0 else None] *= 2
    if not np.all(np.isfinite(amplitude)):
        raise ValueError("FFT overflow; scale the signal before computing the spectrum")
    return np.fft.rfftfreq(len(y), d=dt * time_unit), amplitude
