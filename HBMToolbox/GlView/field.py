"""A scalar per cell, turned into the colours a fringe is drawn in.

What a criterion view shows is not a part colour: CSDM, MPS and PVP are a
*value* per element, and the picture is that value mapped through a banded
blue-to-red table. This module is the mapping, and nothing else -- numpy in,
uint8 out, no GL and no toolkit, so the band a value lands in can be asserted
in a test rather than read off a screenshot.

**The table is VTK's.** ``vtkLookupTable`` with a linear ramp over HSV is what
the earlier VTK-based fringes were drawn through, and the numbers here were
checked against it *byte for byte* at 16, 32 and 256 bands while VTK was still
in this repository -- so a result read in the old application and in the new
one shows the same colours, and a reader comparing two screenshots is
comparing the data and not the port.

Bands rather than a continuous ramp, for the reason fringe plots have always
had them: a reader counts bands to read a value off a picture, and a smooth
gradient gives nothing to count.
"""

from __future__ import annotations

import colorsys

import numpy as np

#: How many steps the fringe has.
BANDS = 16

#: Blue at the low end, red at the high one -- the convention every
#: pre-processor in this field uses, so a fringe needs no legend to be read
#: the right way round.
HUE_RANGE = (0.667, 0.0)
SATURATION_RANGE = (0.85, 0.95)
VALUE = 0.9

#: What a cell with no value is drawn in when the caller names no base: a grey
#: that is plainly not on the ramp. A value that is missing -- an element
#: outside the selection, one that eroded -- must not be able to be misread as
#: a low one, which is exactly what clamping it to the bottom band would do.
NO_VALUE = (140, 140, 147)


def table(bands: int = BANDS) -> np.ndarray:
    """``(bands, 3)`` uint8 -- the fringe from its low end to its high one.

    >>> t = table(16)
    >>> t.shape
    (16, 3)
    >>> bool(t[0][2] > t[0][0]), bool(t[-1][0] > t[-1][2])   # blue low, red high
    (True, True)
    """
    if bands < 1:
        raise ValueError("a fringe needs at least one band")
    steps = np.zeros(bands) if bands == 1 else np.arange(bands) / (bands - 1)
    hue = HUE_RANGE[0] + steps * (HUE_RANGE[1] - HUE_RANGE[0])
    saturation = SATURATION_RANGE[0] + steps * (SATURATION_RANGE[1]
                                                - SATURATION_RANGE[0])
    rgb = [colorsys.hsv_to_rgb(h, s, VALUE) for h, s in zip(hue, saturation,
                                                            strict=True)]
    return np.rint(np.asarray(rgb) * 255).astype(np.uint8)


def colours(values, low: float, high: float, *, base=None,
            bands: int = BANDS) -> np.ndarray:
    """``(n, 3)`` uint8 for *values*, with *base* where there is none.

    A value outside ``low..high`` is drawn in the end band, which is what a
    clamped fringe means. A value that is not finite -- NaN for "this cell is
    not in the selection", or for an element that eroded -- is not on the ramp
    at all and keeps *base*: its part colour, if the caller passes one, or
    :data:`NO_VALUE`. Read out of the table rather than mapped through it, so
    that missing and low are different colours and not merely different ends.

    >>> list(colours([0.0, 1.0], 0.0, 1.0)[0]) == list(table()[0])
    True
    >>> import numpy as np
    >>> list(colours([np.nan], 0.0, 1.0)[0]) == list(NO_VALUE)
    True
    """
    values = np.asarray(values, dtype=float).ravel()
    ramp = table(bands)
    span = (high - low) or 1.0
    missing = ~np.isfinite(values)
    scaled = (np.where(missing, low, values) - low) / span
    index = np.clip((scaled * bands).astype(int), 0, bands - 1)
    out = ramp[index]
    if not missing.any():
        return out
    out = out.copy()
    if base is None:
        out[missing] = np.asarray(NO_VALUE, np.uint8)
    else:
        base = np.asarray(base, np.uint8).reshape(-1, 3)
        out[missing] = base[missing] if base.shape[0] == values.size else base[0]
    return out


def range_of(values, *, percentile: float | None = None) -> tuple[float, float]:
    """``(low, high)`` to draw *values* between, ignoring the ones that are not.

    *percentile* caps the high end there instead of at the maximum, which is
    what keeps one eroded element from flattening a whole brain into the bottom
    band. An empty or all-missing set answers ``(0.0, 1.0)`` rather than
    infinities, so a caller never has to special-case it.

    >>> range_of([0.0, 1.0, 2.0])
    (0.0, 2.0)
    >>> range_of([])
    (0.0, 1.0)
    """
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (0.0, 1.0)
    low = float(values.min())
    high = float(np.percentile(values, percentile) if percentile is not None
                 else values.max())
    return (low, high if high > low else low + 1.0)


def per_cell(model, families, cells=None) -> np.ndarray:
    """One value per cell of *model*, from values keyed by element id per family.

    *families* maps a family name as :data:`.model.FAMILY_NAME` spells it
    (``"shell"``, ``"solid"``, ...) to ``(element ids, values)`` -- what
    :class:`HBMToolbox.Tools.fields.ElementField` holds. A cell whose element
    has no value is NaN, and keeps its part colour in a fringe. *cells* (a
    mask) limits the lookup to those cells -- a comparison's working copy,
    not the original's ghost, whose element ids are the same.
    """
    from .model import FAMILY_NAME

    out = np.full(model.n_cells, np.nan)
    allowed = np.ones(model.n_cells, bool) if cells is None else np.asarray(cells, bool)
    for code, name in FAMILY_NAME.items():
        if name not in families:
            continue
        eids, values = families[name]
        eids = np.asarray(eids, np.int64)
        values = np.asarray(values, float)
        if eids.size == 0:
            continue
        mine = np.flatnonzero(allowed & (model.cell_family == code))
        order = np.argsort(eids)
        eids, values = eids[order], values[order]
        pos = np.clip(np.searchsorted(eids, model.cell_eid[mine]), 0, eids.size - 1)
        hit = eids[pos] == model.cell_eid[mine]
        out[mine[hit]] = values[pos[hit]]
    return out
