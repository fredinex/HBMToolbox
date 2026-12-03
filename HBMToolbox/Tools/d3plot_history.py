"""Time histories out of a ``d3plot``: a few nodes or elements over every state.

A fringe (:func:`~HBMToolbox.Tools.fields.d3plot_field`) is every element at one
state; a history is the transpose -- a handful of nodes or elements at every
state -- and is read that way round: only the words of the nodes or elements
asked for, gathered out of each state (:meth:`D3plot.node_history
<HBMToolbox.Tools.d3plot.D3plot.node_history>`), never a whole state block.
That is what makes "pick a node, see its curve" cheap on a whole-body model
with a hundred states.

* :func:`node_history` -- displacement (from the d3plot's reference geometry),
  velocity or acceleration of nodes, as a component or the magnitude;
* :func:`element_history` -- a quantity of :data:`~HBMToolbox.Tools.fields.D3PLOT_QUANTITIES`
  of shells or solids, through the same ``layer`` choice as a fringe;
* :func:`distance_history` -- the distance between two nodes (a chest
  deflection, a gap closing);
* :meth:`D3plot.global_history <HBMToolbox.Tools.d3plot.D3plot.global_history>`
  -- the model's kinetic, internal and total energy.

Each returns a :class:`History`: the state times and one curve per node or
element, keyed by its user id, ready for a plot or a CSV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._arrays import rows_of
from .d3plot import reader_lock

#: What :func:`node_history` reads: the d3plot's name for the nodal block.
NODE_QUANTITIES = {"displacement": "disp", "velocity": "vel", "acceleration": "accel"}

#: How a nodal vector becomes one curve.
COMPONENTS = ("magnitude", "x", "y", "z")


@dataclass
class History:
    """Curves over the states: ``times`` and ``values[:, i]`` for ``ids[i]``."""

    name: str
    unit: str
    times: np.ndarray
    ids: np.ndarray
    values: np.ndarray
    #: What the ids are: ``"node"``, ``"shell"``, ``"solid"``, or ``"pair"``
    #: for a distance (``ids`` then the first node of each pair).
    kind: str = "node"
    labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, float).ravel()
        self.ids = np.asarray(self.ids, np.int64).ravel()
        self.values = np.asarray(self.values, float).reshape(self.times.size, -1)
        if self.values.shape[1] != self.ids.size:
            raise ValueError(f"{self.values.shape[1]} curves for {self.ids.size} ids")
        if not self.labels:
            self.labels = [f"{self.kind} {i}" for i in self.ids]

    def curve(self, i: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """``(times, values)`` of the ``i``-th curve."""
        return self.times, self.values[:, i]

    def peak(self) -> list[tuple[float, float]]:
        """``(time, value)`` of each curve's largest value (NaN-blind)."""
        out = []
        for i in range(self.ids.size):
            col = self.values[:, i]
            if not np.isfinite(col).any():
                out.append((float("nan"), float("nan")))
                continue
            k = int(np.nanargmax(col))
            out.append((float(self.times[k]), float(col[k])))
        return out

    def to_csv(self, path) -> Path:
        """Write ``time`` and one column per curve; return the absolute path."""
        path = Path(path)
        unit = f" [{self.unit}]" if self.unit else ""
        head = ",".join(["time"] + [f"{label} {self.name}{unit}" for label in self.labels])
        data = np.column_stack([self.times, self.values])
        np.savetxt(path, data, delimiter=",", header=head, comments="", fmt="%.9g")
        return path.resolve()


def _node_rows(d3, node_ids) -> np.ndarray:
    """Rows of ``node_ids`` (user ids) in the d3plot's node table."""
    wanted = np.atleast_1d(np.asarray(node_ids, np.int64))
    rows, hit = rows_of(np.asarray(d3.node_ids, np.int64), wanted)
    missing = wanted[~hit]
    if missing.size:
        raise KeyError(f"node(s) not in the d3plot: {', '.join(map(str, missing[:10]))}")
    return rows


def _reduce(vec: np.ndarray, component: str) -> np.ndarray:
    """``(states, k, 3)`` -> ``(states, k)`` by ``component`` (:data:`COMPONENTS`)."""
    if component == "magnitude":
        return np.linalg.norm(vec, axis=-1)
    if component in ("x", "y", "z"):
        return vec[..., "xyz".index(component)]
    raise ValueError(f"component {component!r}: one of {COMPONENTS}")


def node_history(d3, quantity: str, node_ids, *, component: str = "magnitude") -> History:
    """``quantity`` (:data:`NODE_QUANTITIES`) of nodes over every state.

    ``node_ids`` are user ids. A displacement is measured from the d3plot's own
    reference geometry (its first-state mesh, as LS-DYNA writes it).
    """
    if quantity not in NODE_QUANTITIES:
        raise ValueError(f"unknown nodal quantity {quantity!r}; known: "
                         f"{', '.join(NODE_QUANTITIES)}")
    ids = np.atleast_1d(np.asarray(node_ids, np.int64))
    rows = _node_rows(d3, ids)
    with reader_lock(d3):
        times = d3.times
        vec = np.asarray(d3.node_history(rows, NODE_QUANTITIES[quantity]), float)
    if quantity == "displacement":
        if d3.header.has_disp:
            vec = vec - np.asarray(d3.node_coordinates, float)[rows]
        # else: no displacement written -- nothing moved, and the zeros stay
    unit = {"displacement": "length", "velocity": "velocity",
            "acceleration": "acceleration"}[quantity]
    name = quantity if component == "magnitude" else f"{component} {quantity}"
    return History(name, unit, times, ids, _reduce(vec, component), kind="node")


def distance_history(d3, first: int, second: int) -> History:
    """The distance between nodes ``first`` and ``second`` over every state."""
    rows = _node_rows(d3, [first, second])
    with reader_lock(d3):
        times = d3.times
        pos = np.asarray(d3.node_history(rows, "disp"), float)
    if not d3.header.has_disp:                     # nothing moves: the mesh's own
        pos = np.broadcast_to(np.asarray(d3.node_coordinates, float)[rows],
                              (d3.n_states, 2, d3.header.ndim))
    dist = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=-1)
    return History("distance", "length", times, [first], dist[:, None], kind="pair",
                   labels=[f"nodes {first}-{second}"])


def element_history(d3, quantity: str, kind: str, element_ids, *, layer="max",
                    engineering_shear: bool = False) -> History:
    """``quantity`` (an element one of :data:`~HBMToolbox.Tools.fields.D3PLOT_QUANTITIES`)
    of shells or solids (``kind``) over every state.

    ``element_ids`` are user ids; ``layer`` as for a fringe. A deleted element
    is NaN from the state it went. Raises :class:`~HBMToolbox.Tools.d3plot.D3plotError`
    when the d3plot did not write the quantity.
    """
    from .d3plot import D3plot, D3plotError
    from .fields import _BLOCK_OF, D3PLOT_QUANTITIES, _through

    if quantity not in D3PLOT_QUANTITIES or D3PLOT_QUANTITIES[quantity][2] != "element":
        raise ValueError(f"{quantity!r} is no element quantity")
    if kind not in ("shell", "solid"):
        raise ValueError(f"kind {kind!r}: 'shell' or 'solid'")
    label, unit, _ = D3PLOT_QUANTITIES[quantity]
    ids = np.atleast_1d(np.asarray(element_ids, np.int64))
    all_ids = np.asarray(getattr(d3, f"element_{kind}_ids"), np.int64)
    geometry_rows, hit = rows_of(all_ids, ids)
    if not hit.all():
        raise KeyError(f"{kind} {ids[~hit][0]} is not in the d3plot")
    rows = geometry_rows
    if kind == "shell":                              # rigid shells have no row
        has = d3.element_shell_has_state
        if not has[geometry_rows].all():
            raise D3plotError("a rigid shell has no results")
        rows = np.cumsum(has)[geometry_rows] - 1
    # One lock over the values, the deletion flags and the times: a refresh
    # (Follow) between them would leave them with different state counts.
    with reader_lock(d3):
        times = d3.times
        raw = np.array(d3._element_rows(kind, rows))
        alive = d3.element_alive(kind, rows=geometry_rows)
    fields = (d3._decode_shells(block=raw) if kind == "shell"
              else d3._decode_solids(block=raw))
    need = _BLOCK_OF[quantity]
    if need not in fields:
        raise D3plotError(f"{label} was not written for the {kind}s of this d3plot")
    data = np.asarray(fields[need], float)
    n_states, k = data.shape[:2]
    flat = data.reshape((n_states * k,) + data.shape[2:])
    if quantity == "von_mises":
        values = _through(D3plot.von_mises(flat), layer)
    elif quantity == "max_principal_strain":
        values = _through(D3plot.max_principal_strain(
            flat, engineering_shear=engineering_shear), layer)
    else:
        values = _through(flat, layer)
    values = np.asarray(values, float).reshape(n_states, k)
    values[~alive] = np.nan
    layered = quantity != "thickness"
    name = f"{label} ({layer})" if layered and layer != "max" else label
    return History(name, unit, times, ids, values, kind=kind)
