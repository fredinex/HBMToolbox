"""A run's d3plot results on its mesh: a fringe of one quantity, and the
elements the solver deleted -- without a window.

:class:`RunFringe` is one run's fringe: a
:class:`~HBMToolbox.Tools.FieldCache` (the quantity per element and which
elements are alive, every state, read ahead on a thread) and the maps from the
cache's element order onto the model's cells, made once -- so a frame is two
gathers, never a read of the file.

A run **knows its unit system** (:class:`~HBMToolbox.Results.run.Run`), so a
fringe is converted into the display units (:func:`scale_to`) and two runs in kg-mm-ms
and t-mm-s are coloured on one scale, and the legend names the unit
(:func:`unit_text`) instead of the dimension.

**Erosion** is the scene's own flag (``Scene.set_eroded``): only the cells
whose state changed since the state shown before are passed on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from HBMToolbox.Tools.units.dimension import (
    ACCELERATION,
    ENERGY,
    LENGTH,
    NONE,
    STRESS,
    VELOCITY,
    UnitSystem,
    system,
)

#: The range choices: the label and the setting.
MODES = (("Automatic, per state", "state"), ("Fixed over all states", "peak"),
         ("Own limits", "user"))
#: The percentile choices: the label and the cap (``None``: the maximum).
PERCENTILES = (("No cap", None), ("99.9th percentile", 99.9),
               ("99th percentile", 99.0), ("95th percentile", 95.0))
#: How many numbers the legend carries.
LEGEND_LINES = 6

#: A quantity's dimension (:data:`~HBMToolbox.Tools.D3PLOT_QUANTITIES`) as a
#: :class:`~HBMToolbox.Tools.units.dimension.Dimension`.
DIMENSIONS = {"": NONE, "stress": STRESS, "length": LENGTH, "velocity": VELOCITY,
              "acceleration": ACCELERATION, "energy": ENERGY}

#: What a dimension's unit is called in each named system.
SYMBOLS = {
    "kg-mm-ms": {"stress": "GPa", "length": "mm", "velocity": "m/s",
                 "acceleration": "mm/ms²", "energy": "J"},
    "t-mm-s": {"stress": "MPa", "length": "mm", "velocity": "mm/s",
               "acceleration": "mm/s²", "energy": "mJ"},
    "kg-m-s": {"stress": "Pa", "length": "m", "velocity": "m/s",
               "acceleration": "m/s²", "energy": "J"},
}

#: The quantity that is no result of a d3plot but of two: the distance between
#: the runs' nodes, per element (:meth:`RunFringe.set_quantity` with *against*).
RUN_DISTANCE = "run_distance"
EXTRA_QUANTITIES = {RUN_DISTANCE: ("Distance between the runs", "length", "node")}


def quantity_info(quantity: str) -> tuple[str, str, str]:
    """``(label, dimension, where)`` of a fringe quantity: a d3plot's
    (:data:`~HBMToolbox.Tools.D3PLOT_QUANTITIES`) or :data:`RUN_DISTANCE`."""
    from HBMToolbox.Tools import D3PLOT_QUANTITIES

    return EXTRA_QUANTITIES.get(quantity) or D3PLOT_QUANTITIES[quantity]


def dimension_unit(dimension: str, units: str | UnitSystem | None) -> str:
    """The unit of a quantity of *dimension* in *units* (``"kg-mm-ms"``, ...), or
    the dimension's name when the system is not known; ``""`` for a
    dimensionless quantity.

    >>> dimension_unit("stress", "t-mm-s"), dimension_unit("stress", None)
    ('MPa', 'stress')
    >>> dimension_unit("", "t-mm-s")
    ''
    """
    if not dimension:
        return ""
    try:
        name = "" if units is None else system(units).name
    except (KeyError, ValueError):                 # a name no system goes by
        name = ""
    return SYMBOLS.get(name, {}).get(dimension, dimension)


def unit_text(quantity: str, units: str | UnitSystem | None) -> str:
    """The unit of *quantity* in *units*: ``unit_text("von_mises", "t-mm-s")`` is
    ``"MPa"``; ``""`` for a dimensionless one (a strain)."""
    return dimension_unit(quantity_info(quantity)[1], units)


def scale_to(quantity: str, source: str | UnitSystem, target: str | UnitSystem) -> float:
    """The factor *quantity*'s values in *source* are multiplied by to be in *target*.

    >>> scale_to("von_mises", "kg-mm-ms", "t-mm-s")     # 1 GPa = 1000 MPa
    1000.0
    """
    dimension = DIMENSIONS[quantity_info(quantity)[1]]
    return float(system(source).factor(dimension, system(target)))


def title_of(quantity: str, layer: str) -> str:
    """``"von Mises stress (top)"``: what the fringe shows."""
    label, _dimension, where = quantity_info(quantity)
    layered = where == "element" and quantity != "thickness" and layer != "max"
    return f"{label} ({layer})" if layered else label


def legend_lines(low: float, high: float, unit: str = "",
                 count: int = LEGEND_LINES) -> list[str]:
    """The numbers beside the colour bar, the highest first, each with *unit*."""
    values = [high - (high - low) * n / (count - 1) for n in range(count)]
    return [f"{v:.4g} {unit}".strip() for v in values]


@dataclass
class FringeSettings:
    """What the fringe is: *quantity* (``None``: none), its *layer*, how the
    range is taken (*mode*: ``"state"``, ``"peak"`` -- fixed over all states --
    or ``"user"`` with *low* / *high* in the display units) and the
    *percentile* that caps the high end."""

    quantity: str | None = None
    layer: str = "max"
    mode: str = "state"
    low: float | None = None
    high: float | None = None
    percentile: float | None = None
    #: What this fringe is compared to (``None``: nothing) -- the caller's
    #: handle of another run, handed to :meth:`RunFringe.set_quantity`.
    against: object | None = None

    def limits(self) -> tuple[float | None, float | None]:
        """``(low, high)`` to hand the scene: the own limits, or ``(None, None)``."""
        return (self.low, self.high) if self.mode == "user" else (None, None)


class RunFringe:
    """One run's results on its model: a :class:`~HBMToolbox.Tools.FieldCache`
    and the maps from its element order onto the model's cells.

    *d3* is the run's open d3plot, *model* the GlView model built from it.
    *budget* is what its cache may keep; by default the share of one run
    drawn alone (:func:`~HBMToolbox.Results.store.cache_budget`). *cells*
    limits the maps to some of the model's cells -- a ``(start, stop)`` range
    or a boolean mask -- for a model that holds several runs' meshes, whose
    element ids repeat from one to the next. *quantity*, *layer* and *against*
    are the first :meth:`set_quantity`.
    """

    def __init__(self, d3, model, *, budget: int | None = None, cells=None,
                 quantity: str | None = None, layer: str = "max", against=None) -> None:
        from HBMToolbox.Tools import d3plot_quantities

        from .store import cache_budget

        if budget is None:
            budget = cache_budget()
        self.d3 = d3
        self.model = model
        self.n_states = int(d3.n_states)
        self._budget = budget
        if isinstance(cells, tuple):
            start, stop = cells
            cells = np.zeros(model.n_cells, dtype=bool)
            cells[start:stop] = True
        self._cells = cells
        try:
            #: The quantities the d3plot has results for.
            self.available: list[str] = d3plot_quantities(d3)
        except (AttributeError, TypeError, ValueError):
            self.available = []
        self.cache = None
        self.quantity: str | None = None
        self.layer = "max"
        #: The run compared to (``None``: none).
        self.against = None
        self.value_map: tuple[np.ndarray, np.ndarray] | None = None
        self.alive_map: tuple[np.ndarray, np.ndarray] | None = None
        #: Which of ``alive_map``'s cells are eroded in the scene now.
        self.eroded: np.ndarray | None = None
        self.set_quantity(quantity, layer, against)

    def _map(self, by_family) -> tuple[np.ndarray, np.ndarray] | None:
        from HBMToolbox.GlView import field as field_mod

        if not by_family:
            return None
        rows = field_mod.per_cell(self.model, by_family, cells=self._cells)
        cells = np.flatnonzero(np.isfinite(rows))
        return (cells, rows[cells].astype(np.intp)) if cells.size else None

    def drawn(self, quantity: str | None, against=None) -> str | None:
        """What :meth:`set_quantity` would draw of *quantity*: ``None`` for one
        the d3plot did not write (or a run distance with no other run)."""
        wanted = "displacement" if quantity == RUN_DISTANCE else quantity
        if quantity is not None and wanted not in self.available:
            return None
        if quantity == RUN_DISTANCE and against is None:
            return None
        return quantity

    def set_quantity(self, quantity: str | None, layer: str = "max", against=None) -> bool:
        """Read *quantity* (``None``: only which elements are alive); whether the
        d3plot has it. With *against* (another run's open d3plot, the same mesh)
        it is the difference to that run's, or with :data:`RUN_DISTANCE` the
        distance between the runs' nodes. The old cache stops; the alive map,
        which the mesh alone decides, is kept."""
        from HBMToolbox.Tools import FieldCache

        quantity = self.drawn(quantity, against)
        if self.cache is not None:
            self.cache.stop()
        self.quantity, self.layer, self.against = quantity, layer, against
        if quantity == RUN_DISTANCE:
            self.cache = FieldCache(self.d3, None, layer, budget=self._budget,
                                    other=against, against="distance")
        elif quantity is not None and against is not None:
            self.cache = FieldCache(self.d3, quantity, layer, budget=self._budget,
                                    other=against, against="difference")
        else:
            self.cache = FieldCache(self.d3, quantity, layer, budget=self._budget)
        if self.alive_map is None:
            self.alive_map = self._map(self.cache.alive_by_family())
        self.value_map = self._map(self.cache.values_by_family()) if quantity else None
        if self.cache.capacity:
            self.cache.start()
        return quantity is not None

    def own(self, state: int) -> int:
        """*state* in this run's count: its last when it has fewer."""
        return max(0, min(int(state), self.n_states - 1))

    def frame(self, state: int):
        """The cache's frame of *state* (clamped to the run's states); the
        reader goes on from it."""
        own = self.own(state)
        self.cache.follow(own)
        return self.cache.get(own)

    def ready(self, state: int) -> bool:
        """Whether *state* is at hand, or nothing is reading ahead that would
        bring it: playing waits for it, scrubbing does not."""
        cache = self.cache
        if cache is None or not cache.capacity:
            return True
        own = self.own(state)
        if not cache.has(own) and cache.reading:
            cache.follow(own - 1)                # it is the one wanted next
            return False
        return True

    def eroded_change(self, frame) -> tuple[np.ndarray, np.ndarray]:
        """``(cells now eroded, cells back again)`` since the frame before --
        the cells to pass to ``Scene.set_eroded``; both empty without a
        deletion table."""
        empty = np.empty(0, np.intp)
        if frame.alive is None or self.alive_map is None:
            return empty, empty
        cells, rows = self.alive_map
        gone = ~frame.alive[rows]
        before = self.eroded
        out = gone if before is None else gone & ~before
        back = np.zeros_like(gone) if before is None else before & ~gone
        self.eroded = gone
        return cells[out], cells[back]

    def release_erosion(self) -> np.ndarray:
        """The cells eroded now, forgotten: to be passed back (``set_eroded(..., False)``)."""
        eroded, self.eroded = self.eroded, None
        if eroded is None or self.alive_map is None:
            return np.empty(0, np.intp)
        return self.alive_map[0][eroded]

    def values(self, frame, scale: float = 1.0) -> np.ndarray:
        """One value per model cell (NaN where the quantity has none), times *scale*."""
        out = np.full(self.model.n_cells, np.nan)
        self.values_into(out, frame, scale)
        return out

    def values_into(self, out: np.ndarray, frame, scale: float = 1.0) -> None:
        """This run's values (times *scale*) written into *out*, one per model
        cell; the cells it has none for are left as they are."""
        if self.value_map is not None and frame.values is not None:
            cells, rows = self.value_map
            out[cells] = frame.values[rows] if scale == 1.0 else frame.values[rows] * scale

    def peak_range(self, percentile: float | None = None, stop=None) -> tuple[float, float]:
        """``(low, high)`` over every state of the run, in its own units: the
        lowest value any element takes and the highest -- with *percentile*,
        the high end capped at that percentile of the elements' peaks, so one
        element does not flatten the rest. Every state is read (through the
        cache, so they are kept for playing); *stop()* returning true breaks off.

        Raises
        ------
        ValueError
            Without a quantity, or when no state holds a value.
        InterruptedError
            When *stop* broke it off.
        """
        from HBMToolbox.GlView import field as field_mod

        if self.quantity is None:
            raise ValueError("no quantity is drawn")
        low = high = None
        for state in range(self.n_states):
            if stop is not None and stop():
                raise InterruptedError("peak range stopped")
            values = self.cache.get(state).values
            if values is None:
                continue
            values = np.asarray(values, dtype=np.float64)
            low = values.copy() if low is None else np.fmin(low, values)
            high = values.copy() if high is None else np.fmax(high, values)
        if high is None or not np.isfinite(high).any():
            raise ValueError("no state holds a value of the quantity")
        found_low = float(np.nanmin(low))
        _l, found_high = field_mod.range_of(high, percentile=percentile)
        return found_low, float(found_high)

    def grow(self) -> int:
        """Take in the states the d3plot has counted since (a run still going,
        :meth:`HBMToolbox.Tools.D3plot.refresh`); how many were added."""
        added = self.cache.grow() if self.cache is not None else 0
        self.n_states = int(self.d3.n_states)
        return added

    def close(self) -> None:
        if self.cache is not None:
            self.cache.stop()


# -- the difference of two runs ------------------------------------------------- #

def match_cells(model, other) -> np.ndarray:
    """For each cell of *model*, the cell of *other* that is the same element
    (same family, same element id), or ``-1`` -- how two runs of one mesh are
    laid over each other for a difference, whatever order their d3plots wrote
    the elements in.

    """
    def keys(m) -> np.ndarray:
        return (np.asarray(m.cell_family, np.int64) << 48) | np.asarray(m.cell_eid, np.int64)

    mine, theirs = keys(model), keys(other)
    rows = np.full(mine.size, -1, np.intp)
    if not theirs.size:
        return rows
    order = np.argsort(theirs, kind="stable")
    at = np.clip(np.searchsorted(theirs[order], mine), 0, theirs.size - 1)
    found = order[at]
    hit = theirs[found] == mine
    rows[hit] = found[hit]
    return rows


def difference(values, other_values, rows) -> np.ndarray:
    """*values* less the matching cell's of *other_values* (:func:`match_cells`);
    NaN where either has none."""
    values = np.asarray(values, np.float64)
    out = np.full(values.shape, np.nan)
    rows = np.asarray(rows)
    hit = rows >= 0
    out[hit] = values[hit] - np.asarray(other_values, np.float64)[rows[hit]]
    return out


def difference_peak(fringe, reference, rows, pairs, *, scale: float = 1.0,
                    ref_scale: float = 1.0, percentile: float | None = None,
                    stop=None) -> tuple[float, float]:
    """``(low, high)`` of a run's values less the reference's over every moment
    -- *pairs* of ``(state, reference state)`` at the same time on the shared
    time -- cell by matching element (*rows*, :func:`match_cells`), each in the
    display units (*scale*, *ref_scale*); with *percentile*, either end capped
    at that percentile of the elements' extremes. Every pair is read (through
    the caches); *stop()* returning true breaks off.

    Raises
    ------
    ValueError
        Without a quantity on either, or when no pair holds a value.
    InterruptedError
        When *stop* broke it off.
    """
    from HBMToolbox.GlView import field as field_mod

    if fringe.quantity is None or reference.quantity is None:
        raise ValueError("no quantity is drawn")
    low = high = None
    for state, ref_state in pairs:
        if stop is not None and stop():
            raise InterruptedError("difference range stopped")
        mine = fringe.values(fringe.frame(state), scale)
        theirs = reference.values(reference.frame(ref_state), ref_scale)
        if mine is None or theirs is None:
            continue
        diff = difference(mine, theirs, rows)
        low = diff.copy() if low is None else np.fmin(low, diff)
        high = diff.copy() if high is None else np.fmax(high, diff)
    if high is None or not np.isfinite(high).any():
        raise ValueError("no moment holds a value of the quantity in both runs")
    _l, found_high = field_mod.range_of(high, percentile=percentile)
    _l, found_low = field_mod.range_of(-low, percentile=percentile)
    return -float(found_low), float(found_high)


def symmetric(found) -> tuple[float, float] | None:
    """A range about zero that holds *found* ``(low, high)``: a difference reads
    from its sign, so zero sits in the middle of the colours.

    >>> symmetric((-1.0, 3.0))
    (-3.0, 3.0)
    """
    if found is None:
        return None
    reach = max(abs(found[0]), abs(found[1]))
    return (-reach, reach) if reach > 0 else (-1.0, 1.0)
