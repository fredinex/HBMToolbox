"""Calculations on curves: resultant, sum, difference, product, derivative, integral -- numpy only.

* **Resultant** (two or more curves: the square root of the sum of squares), **sum**
  (two or more), **difference** (exactly two, the first minus the second) and **product**
  (exactly two) put their curves on common sampling points first
  (:func:`~HBMToolbox.Curves.crossplot.rediscretize_many`: the overlap of all of them,
  the samples of all of them there -- none is lost --, identical time vectors used as they
  are, a gap in any curve a gap in the result) and then combine them point by point.
* **Derivative** (one curve) is ``numpy.gradient`` over the actual x -- second-order accurate,
  also on a non-uniform grid -- and needs a strictly increasing x. A gap (NaN) is a gap at
  that point and next to it (where the difference reaches it), not an all-NaN result.
* **Integral** (one curve) is the cumulative trapezoid rule from the first point, starting at
  0. It cannot cross a gap: a NaN anywhere is a ``ValueError`` saying where, never a silent
  restart at 0.

The numbers are in the curves' own units, unconverted: a derivative of mm over ms is mm/ms,
the integral of a force over ms is force * ms, and a resultant or sum of curves in different
units is meaningless and is not checked.

A calculation is made of the *shown* data of its curves (filters and transforms included),
which is the order the injury criteria need as well: the resultant of filtered components is
not the filtered resultant, so a calculated curve takes no filter of its own.
"""

from __future__ import annotations

import numpy as np

from .crossplot import _check_time, common_columns, rediscretize_many

#: ``operation -> (fewest curves, most curves or None)``
OPERATIONS = {
    "resultant": (2, None), "sum": (2, None), "difference": (2, 2), "product": (2, 2),
    "derivative": (1, 1), "integral": (1, 1),
}

#: Operations that give the same curve whatever the order of the curves.
COMMUTATIVE = frozenset({"resultant", "sum", "product"})
#: Operations whose result is the same quantity as its curves (so a plot may label its y
#: axis with it); a product, a derivative and an integral are not.
SAME_QUANTITY = frozenset({"resultant", "sum", "difference"})


def check_count(operation: str, count: int) -> None:
    """``ValueError`` if *operation* is unknown or does not take *count* curves."""
    if operation not in OPERATIONS:
        raise ValueError(f"unknown calculation {operation!r}: one of {', '.join(OPERATIONS)}")
    low, high = OPERATIONS[operation]
    if count < low or (high is not None and count > high):
        wanted = f"{low}" if low == high else f"{low} or more" if high is None else f"{low}-{high}"
        raise ValueError(f"{operation} takes {wanted} curves, not {count}")


def name_of(operation: str, labels: list[str]) -> str:
    """The automatic name: ``resultant(a, b, c)``, ``a - b``, ``a + b``, ``a * b``,
    ``d/dx a``, ``integral a``."""
    check_count(operation, len(labels))
    if operation == "resultant":
        return f"resultant({', '.join(labels)})"
    if operation == "sum":
        return " + ".join(labels)
    if operation == "difference":
        return f"{labels[0]} - {labels[1]}"
    if operation == "product":
        return f"{labels[0]} * {labels[1]}"
    return f"d/dx {labels[0]}" if operation == "derivative" else f"integral {labels[0]}"


def derivative(x, y) -> np.ndarray:
    """``dy/dx`` by ``numpy.gradient`` over *x* (strictly increasing, at least two points)."""
    x, y = _check_time(x, y, "curve")
    out = np.gradient(y, x)
    out[~np.isfinite(y)] = np.nan             # a central difference skips its own point
    return out


def integral(x, y) -> np.ndarray:
    """The cumulative trapezoid integral of *y* over *x* from the first point (0 there).
    ``ValueError`` for a gap in *y*, naming where."""
    x, y = _check_time(x, y, "curve")
    gap = np.flatnonzero(~np.isfinite(y))
    if len(gap):
        raise ValueError(f"cannot integrate across a gap: y is not a number at x = "
                         f"{x[gap[0]]:g} ({len(gap)} such point{'s' if len(gap) != 1 else ''})")
    out = np.zeros(len(x))
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def compute(operation: str, times, values, step: float | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y)`` of *operation* on the curves (``times[i]``, ``values[i]``).

    Curves are put on common points first (:func:`rediscretize_many`; *step* as there),
    then combined. ``ValueError`` as the operations and the sampling give it.
    """
    check_count(operation, len(times))
    if operation in ("resultant", "sum"):
        # curve by curve: one result array and one curve at a time, not a matrix of all
        t, columns = common_columns(times, values, step)
        out = np.zeros(len(t))
        for column in columns:
            out += column * column if operation == "resultant" else column
        return t, (np.sqrt(out, out=out) if operation == "resultant" else out)
    t, m = rediscretize_many(times, values, step)
    if operation == "difference":
        return t, m[:, 0] - m[:, 1]
    if operation == "product":
        return t, m[:, 0] * m[:, 1]
    if operation == "derivative":
        return t, derivative(t, m[:, 0])
    return t, integral(t, m[:, 0])
