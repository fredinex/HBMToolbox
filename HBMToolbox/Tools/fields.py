"""HBMToolbox.Tools.fields -- a value per element, for a fringe plot.

What ``render(fringe=...)`` and ``show(fringe=...)`` draw: one number per
element, keyed by element id within its family (``"shell"``, ``"solid"``,
``"tshell"``, ``"beam"`` -- element ids are unique per keyword family in
LS-DYNA, not across them). An element without a value keeps its part's colour.

:func:`element_field` knows the quantities in :data:`QUANTITIES`;
:func:`change_field` is one of them between two versions of a deck. Anything
else a script can compute and hand over the same way::

    field = Tools.ElementField("mass per element", "t", {"solid": (eids, values)})
    print(field.save("fringe.npz"))         # the file render / show take

The file is a plain ``.npz``: ``<family>_eids`` and ``<family>_values`` per
family, and ``name`` / ``unit``.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._arrays import rows_of
from .d3plot import reader_lock

#: The families a field may name, as :mod:`HBMToolbox.GlView.model` calls them.
FAMILIES = ("shell", "solid", "tshell", "beam")

#: What :func:`element_field` computes by name, and its unit.
QUANTITIES = {"thickness": "length"}


@dataclass
class ElementField:
    """One value per element, per family (see the module docstring)."""

    name: str
    unit: str = ""
    families: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean = {}
        for family, (eids, values) in self.families.items():
            if family not in FAMILIES:
                raise ValueError(f"unknown element family {family!r}; one of {FAMILIES}")
            eids = np.asarray(eids, np.int64).ravel()
            values = np.asarray(values, float).ravel()
            if eids.shape != values.shape:
                raise ValueError(f"{family}: {eids.size} element ids for {values.size} values")
            clean[family] = (eids, values)
        self.families = clean

    def __len__(self) -> int:
        return sum(eids.size for eids, _ in self.families.values())

    def range(self) -> tuple[float, float] | None:
        """``(min, max)`` over the finite values, or ``None`` if there are none."""
        finite = [v[np.isfinite(v)] for _, v in self.families.values()]
        finite = [v for v in finite if v.size]
        if not finite:
            return None
        allv = np.concatenate(finite)
        return float(allv.min()), float(allv.max())

    def summary(self) -> str:
        span = self.range()
        unit = f" [{self.unit}]" if self.unit else ""
        counts = ", ".join(f"{eids.size} {fam}" for fam, (eids, _) in self.families.items())
        if span is None:
            return f"{self.name}{unit}: no values ({counts or 'no elements'})"
        return f"{self.name}{unit}: {span[0]:.4g} to {span[1]:.4g} over {counts} element(s)"

    def save(self, path) -> Path:
        """Write the field as ``.npz`` (see the module docstring); return the absolute path."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        arrays = {"name": np.array(self.name), "unit": np.array(self.unit)}
        for family, (eids, values) in self.families.items():
            arrays[f"{family}_eids"] = eids
            arrays[f"{family}_values"] = values
        np.savez(path, **arrays)
        return path.resolve()

    @classmethod
    def load(cls, path) -> ElementField:
        """Read a field :meth:`save` wrote (or anything laid out the same way)."""
        with np.load(Path(path), allow_pickle=False) as data:
            families = {fam: (data[f"{fam}_eids"], data[f"{fam}_values"])
                        for fam in FAMILIES if f"{fam}_eids" in data}
            return cls(str(data["name"]) if "name" in data else Path(path).stem,
                       str(data["unit"]) if "unit" in data else "", families)

    def minus(self, other: ElementField, name: str | None = None, *,
              pairs: dict | None = None) -> ElementField:
        """This field less ``other``, element by element, where both have the element.

        ``pairs``: a dict kept by the caller across calls -- a cache's states,
        which pair the same elements every time. How the ids pair up is kept
        there per family and used again while both id lists are the same (one
        comparison, no sort)."""
        out = {}
        for family, (eids, values) in self.families.items():
            if family not in other.families:
                continue
            o_eids, o_values = other.families[family]
            known = None if pairs is None else pairs.get(family)
            if (known is not None and np.array_equal(known[0], eids)
                    and np.array_equal(known[1], o_eids)):
                common, mine, theirs = known[2:]
            else:
                # Unique ids (a d3plot's always are; a deck's should be) let the
                # intersection skip np.unique, slow on ints -- told by a sort,
                # not assumed, so a deck with an id twice still pairs correctly.
                unique = _unique_ids(eids) and _unique_ids(o_eids)
                common, mine, theirs = np.intersect1d(eids, o_eids, assume_unique=unique,
                                                      return_indices=True)
                if pairs is not None:
                    pairs[family] = (np.array(eids), np.array(o_eids), common, mine, theirs)
            out[family] = (common, values[mine] - o_values[theirs])
        return ElementField(name or f"{self.name} change", self.unit, out)


def _unique_ids(ids: np.ndarray) -> bool:
    """Whether no id is there twice (one sort, no hash)."""
    flat = np.sort(np.asarray(ids), axis=None)
    return bool(flat.size < 2 or (flat[1:] != flat[:-1]).all())


def element_field(deck, quantity: str) -> ElementField:
    """The value of ``quantity`` (one of :data:`QUANTITIES`) at each element of ``deck``.

    ``"thickness"``: every shell's own thickness (:meth:`ShellThickness.of_elements
    <HBMToolbox.Tools.thickness.ShellThickness.of_elements>` -- section, element
    and node overrides, plies); solids, thick shells and beams have none.
    """
    if quantity == "thickness":
        from .thickness import ShellThickness

        eids, values = ShellThickness(deck).of_elements()
        return ElementField("shell thickness", QUANTITIES[quantity], {"shell": (eids, values)})
    raise ValueError(f"unknown quantity {quantity!r}; known: {', '.join(QUANTITIES)}")


def change_field(before, after, quantity: str) -> ElementField:
    """``quantity`` in ``after`` less in ``before``, for the elements both decks have."""
    return element_field(after, quantity).minus(element_field(before, quantity),
                                                name=f"{quantity} change")


# -- results: a quantity of one d3plot state -------------------------------------------

#: What :func:`d3plot_field` reads by name: ``(label, unit dimension, kind)``.
#: ``kind`` is ``"element"`` for a value the solver writes per element (per
#: integration point) and ``"node"`` for a nodal one, averaged onto the elements.
D3PLOT_QUANTITIES = {
    "von_mises": ("von Mises stress", "stress", "element"),
    "effective_plastic_strain": ("effective plastic strain", "", "element"),
    "max_principal_strain": ("max. principal strain", "", "element"),
    "thickness": ("shell thickness", "length", "element"),
    "displacement": ("displacement", "length", "node"),
    "velocity": ("velocity", "velocity", "node"),
    "acceleration": ("acceleration", "acceleration", "node"),
}

#: How :func:`d3plot_field` takes a value through the thickness / over the
#: integration points: the largest or smallest of them, or one by name or index.
LAYERS = ("max", "min", "bottom", "mid", "top")


def _through(values: np.ndarray, layer) -> np.ndarray:
    """``(n, points)`` -> ``(n,)`` by ``layer`` (one of :data:`LAYERS` or an index)."""
    if values.ndim == 1:
        return values
    if values.shape[1] == 0:
        return np.full(values.shape[0], np.nan)
    if layer == "max":
        return values.max(axis=1)
    if layer == "min":
        return values.min(axis=1)
    n = values.shape[1]
    idx = {"bottom": 0, "mid": n // 2, "top": n - 1}.get(layer, layer)
    if not isinstance(idx, (int, np.integer)) or not -n <= idx < n:
        raise ValueError(f"layer {layer!r}: one of {LAYERS} or an index below {n}")
    return values[:, idx]


def _element_values(d3, quantity: str, kind: str, state: int, layer,
                    engineering_shear: bool) -> np.ndarray | None:
    """One value per element of ``kind`` with results, or ``None`` if not written."""
    from .d3plot import D3plot, D3plotError

    try:
        if quantity == "von_mises":
            stress = getattr(d3, f"{kind}_stress")(state)          # (n, layers, 6)
            return _through(D3plot.von_mises(stress), layer)
        if quantity == "effective_plastic_strain":
            return _through(np.asarray(
                getattr(d3, f"{kind}_effective_plastic_strain")(state), float), layer)
        if quantity == "max_principal_strain":
            strain = getattr(d3, f"{kind}_strain")(state)          # (n, 2 | layers, 6)
            return _through(D3plot.max_principal_strain(
                strain, engineering_shear=engineering_shear), layer)
        if quantity == "thickness":
            return np.asarray(d3.shell_thickness(state), float) if kind == "shell" else None
    except D3plotError:
        return None
    raise ValueError(f"unknown quantity {quantity!r}")


def _node_values(d3, quantity: str, state: int) -> np.ndarray:
    """``(n_nodes,)`` magnitude of a nodal vector quantity at ``state``."""
    if quantity == "displacement":
        vec = d3.node_coordinates_at(state) - d3.node_coordinates
    elif quantity == "velocity":
        vec = d3.node_velocity_at(state)
    else:
        vec = d3.node_acceleration_at(state)
    return np.linalg.norm(np.asarray(vec, float), axis=1)


#: The result block (``"stress"``, ...) an element quantity is read from.
_BLOCK_OF = {"von_mises": "stress", "effective_plastic_strain": "effective_plastic_strain",
             "max_principal_strain": "strain", "thickness": "thickness"}


def d3plot_layout(d3, quantity: str) -> dict[str, np.ndarray]:
    """``{family: element ids}`` that :func:`d3plot_field` gives values for, in
    the order of its values -- worked out from the file's header and geometry,
    reading no state. Empty when the d3plot wrote the quantity for no element.
    """
    if quantity not in D3PLOT_QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; known: {', '.join(D3PLOT_QUANTITIES)}")
    if not int(d3.n_states):
        return {}
    where = D3PLOT_QUANTITIES[quantity][2]
    out: dict[str, np.ndarray] = {}
    if where == "node":
        h = d3.header
        written = {"displacement": h.has_disp, "velocity": h.has_vel,
                   "acceleration": h.has_accel}[quantity]
        if not written:
            return {}
        for kind in FAMILIES:
            conn = np.asarray(getattr(d3, f"element_{kind}_node_indexes", np.zeros((0, 0))))
            if len(conn):
                out[kind] = np.asarray(getattr(d3, f"element_{kind}_ids"))
        return out
    block = _BLOCK_OF[quantity]
    for kind in ("shell", "solid"):
        ids = np.asarray(getattr(d3, f"element_{kind}_ids"))
        if not len(ids) or (quantity == "thickness" and kind != "shell"):
            continue
        written = d3._decode_shells(0) if kind == "shell" else d3._decode_solids(0)
        if block not in written:
            continue
        if kind == "shell":                           # rigid shells have no row
            ids = ids[d3.element_shell_has_state]
        if len(ids):
            out[kind] = ids
    return out


def d3plot_quantities(d3) -> list[str]:
    """The keys of :data:`D3PLOT_QUANTITIES` this d3plot has results for -- told
    from its header, with no state read."""
    return [q for q in D3PLOT_QUANTITIES if d3plot_layout(d3, q)]


def d3plot_field(d3, quantity: str, state: int, *, layer="max",
                 engineering_shear: bool = False) -> ElementField:
    """``quantity`` (one of :data:`D3PLOT_QUANTITIES`) at each element in ``state``.

    ``d3`` is an open :class:`~HBMToolbox.Tools.D3plot`; only that state is read.
    Stress and strains are given for shells and solids, ``layer`` saying which
    integration point (:data:`LAYERS`; a shell's strain has two, inner and
    outer); a nodal quantity -- the *magnitude* of the displacement from the
    d3plot's own reference geometry, of the velocity, of the acceleration -- is
    the mean over each element's nodes, for every family. ``engineering_shear``
    is passed to :meth:`D3plot.max_principal_strain
    <HBMToolbox.Tools.D3plot.max_principal_strain>`.

    An element the solver deleted in this state is NaN, a value the fringe
    draws as no value; a family the d3plot wrote no such result for is left out.
    """
    if quantity not in D3PLOT_QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; known: {', '.join(D3PLOT_QUANTITIES)}")
    # Under the reader's own lock: a refresh (a running job's new states)
    # rebuilds the runs a state is found in, and a read-ahead thread must not
    # look for its state half way through that.
    with reader_lock(d3):
        return _d3plot_field(d3, quantity, state, layer, engineering_shear)


def _d3plot_field(d3, quantity: str, state: int, layer, engineering_shear: bool) -> ElementField:
    label, unit, where = D3PLOT_QUANTITIES[quantity]
    families: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if where == "node":
        nodal = _node_values(d3, quantity, state)
        for kind in FAMILIES:
            conn = np.asarray(getattr(d3, f"element_{kind}_node_indexes", np.zeros((0, 0))))
            if not len(conn):
                continue
            if kind == "beam":
                conn = conn[:, :2]
            values = nodal[conn].mean(axis=1)
            values[~d3.element_alive(kind, state)] = np.nan
            families[kind] = (getattr(d3, f"element_{kind}_ids"), values)
    else:
        for kind in ("shell", "solid"):
            ids = np.asarray(getattr(d3, f"element_{kind}_ids"))
            if not len(ids):
                continue
            values = _element_values(d3, quantity, kind, state, layer, engineering_shear)
            if values is None or not len(values):
                continue
            alive = d3.element_alive(kind, state)
            if kind == "shell":                       # rigid shells have no row
                rows = d3.element_shell_has_state
                ids, alive = ids[rows], alive[rows]
            values = np.array(values, float)
            values[~alive] = np.nan
            families[kind] = (ids, values)
    layered = where == "element" and quantity != "thickness"
    name = f"{label} ({layer})" if layered and layer != "max" else label
    return ElementField(name, unit, families)


def d3plot_peak_field(d3, quantity: str, states=None, *, layer="max",
                      engineering_shear: bool = False, progress=None) -> ElementField:
    """The largest value of ``quantity`` each element reaches over ``states``.

    ``states`` defaults to all of them; NaN (a deleted element) does not count,
    so an element keeps the peak it had before it went. ``progress(done, total)``
    is called after each state and may return ``False`` to stop early (the peak
    so far is returned). Otherwise as :func:`d3plot_field`.
    """
    states = range(d3.n_states) if states is None else list(states)
    total = len(states)
    peak: ElementField | None = None
    for done, state in enumerate(states, start=1):
        field_ = d3plot_field(d3, quantity, state, layer=layer,
                              engineering_shear=engineering_shear)
        if peak is None:
            peak = field_
        else:
            for kind, (eids, values) in field_.families.items():
                old = peak.families.get(kind)
                if old is None:
                    peak.families[kind] = (eids, values)
                else:
                    peak.families[kind] = (eids, np.fmax(old[1], values))
        if progress is not None and progress(done, total) is False:
            break
    if peak is None:
        label, unit, _ = D3PLOT_QUANTITIES[quantity]
        return ElementField(f"peak {label}", unit, {})
    return ElementField(f"peak {peak.name}", peak.unit, peak.families)


@dataclass
class _RunMatch:
    """How two runs of one mesh line up -- worked out once per pair, since only
    the meshes decide it: ``nodes`` = :func:`~HBMToolbox._arrays.rows_of` of the
    first run's node ids in the second's; per family the first run's
    connectivity, the common ids, and where they are in each run."""

    nodes: tuple[np.ndarray, np.ndarray]
    families: dict


_RUN_MATCHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _run_match(d3, other) -> _RunMatch:
    per_d3 = _RUN_MATCHES.setdefault(d3, weakref.WeakKeyDictionary())
    found = per_d3.get(other)
    if found is not None:
        return found
    nodes = rows_of(np.asarray(other.node_ids, np.int64), np.asarray(d3.node_ids, np.int64))
    families = {}
    for kind in FAMILIES:
        conn = np.asarray(getattr(d3, f"element_{kind}_node_indexes", np.zeros((0, 0))))
        theirs = np.asarray(getattr(other, f"element_{kind}_ids", ()))
        mine = np.asarray(getattr(d3, f"element_{kind}_ids", ()))
        if not len(conn) or not len(theirs):
            continue
        if kind == "beam":
            conn = conn[:, :2]
        common, in_a, in_b = np.intersect1d(mine, theirs, assume_unique=True,
                                            return_indices=True)
        families[kind] = (conn, common, in_a, in_b)
    found = _RunMatch(nodes, families)
    per_d3[other] = found
    return found


def d3plot_run_distance(d3, state: int, other, other_state: int | None = None) -> ElementField:
    """How far apart two runs of one mesh are, per element: the distance
    between each node's position in ``d3`` at ``state`` and in ``other`` at
    ``other_state`` (``state`` too, held at the last one when ``other`` has
    fewer), taken as the mean over the element's nodes.

    Nodes and elements are matched by id: an element is in the result when
    both runs have it, with every one of its nodes, and the solver has not
    deleted it in either state; the others are left out (a fringe draws them
    as no value). The distance is of the *positions* the d3plots write, so two
    runs that start at different places differ by that as well as by how
    they moved -- the same as :func:`d3plot_field`'s displacement is of the
    d3plot's own reference geometry. Only those two states are read. A d3plot
    written without nodal displacement has no positions: ``ValueError``.
    """
    for name, run in (("the first run", d3), ("the other run", other)):
        if not run.header.has_disp:
            raise ValueError(f"{name} wrote no nodal displacement: no positions to compare")
    if other_state is None:
        other_state = state
    other_state = max(0, min(int(other_state), int(other.n_states) - 1))
    match = _run_match(d3, other)
    # Each run read under its own lock, one after the other: never both held,
    # so two comparisons the other way round cannot wait on each other.
    with reader_lock(d3):
        xa = np.asarray(d3.node_coordinates_at(int(state)), float)
        alive_a = {kind: np.asarray(d3.element_alive(kind, int(state)), bool)
                   for kind in match.families}
    with reader_lock(other):
        xb = np.asarray(other.node_coordinates_at(other_state), float)
        alive_b = {kind: np.asarray(other.element_alive(kind, other_state), bool)
                   for kind in match.families}
    gap = np.full(len(xa), np.nan)
    rows, hit = match.nodes
    gap[hit] = np.linalg.norm(xa[hit] - xb[rows[hit]], axis=1)
    families: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for kind, (conn, ids, in_a, in_b) in match.families.items():
        values = gap[conn].mean(axis=1)[in_a]
        values[~(alive_a[kind][in_a] & alive_b[kind][in_b])] = np.nan
        families[kind] = (ids, values)
    return ElementField("distance between the runs", "length", families)
