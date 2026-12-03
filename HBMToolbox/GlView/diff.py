"""A working copy and its original in one picture: what moved, what is new, what went.

What a person looks at before a changed deck is written. :func:`compare`
takes the :class:`~.model.Model` of the original and of the working copy and
builds one model to draw: the working copy's cells first, then -- for every
part whose nodes moved, and every part that is gone -- a copy of the
original's cells, to be drawn as a ghost where the part used to be. Beside it,
a value per cell: how far the cell's nodes moved (the largest of them), which
:meth:`.scene.Scene.set_field` draws as a fringe.

Nodes are matched by id, not by position, so a node that moved is one the two
decks both have. A node only the working copy has (a part added, ids
renumbered) has no displacement; its cells are "added", not "moved".

Which parts changed in ways a picture cannot see -- a material, a section, a
thickness on a card -- is not worked out here but passed in, from the
:class:`~HBMToolbox.Tools.ChangeReport` the MCP server's ``check`` made:
``cards`` names those parts, and they are drawn in :data:`CHANGED` so the eye
finds them among the ghosted rest.

Numpy only, like :mod:`.model` and :mod:`.surface`: it runs in the viewer's
reader thread, beside the two decks it compares.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from .model import Model

#: What a part whose cards changed and whose nodes did not is drawn in: a
#: violet that is not a part colour and not on the fringe's blue-to-red ramp.
CHANGED = (150, 60, 200)

#: What a removed part is drawn in, where it used to be: a dark grey, solid --
#: a ghost of a part that is gone is too faint to be noticed missing.
REMOVED = (70, 70, 76)


@dataclass
class ChangeView:
    """One model holding both versions, and what differs between them."""

    model: Model
    #: Cells ``[0, n_after)`` are the working copy's; the rest are copies of
    #: the original's, for the parts that moved or went.
    n_after: int
    #: Per cell of :attr:`model`: the largest displacement of its nodes, NaN
    #: where nothing moved, where a node has no counterpart, and on every
    #: original's copy.
    displacement: np.ndarray
    moved: list[int] = field(default_factory=list)
    added: list[int] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)
    cards: list[int] = field(default_factory=list)       # changed but not moved
    unmatched_nodes: int = 0                             # working-copy nodes the original lacks
    max_displacement: float = 0.0

    @property
    def after_cells(self) -> np.ndarray:
        """A mask: the working copy's cells."""
        mask = np.zeros(self.model.n_cells, bool)
        mask[:self.n_after] = True
        return mask

    @property
    def before_cells(self) -> np.ndarray:
        """A mask: the original's cells, kept for the parts that moved or went."""
        return ~self.after_cells

    def cells_of(self, pids, *, after: bool = True) -> np.ndarray:
        """Indices of the cells of ``pids`` in the working copy (or the original's copy)."""
        span = self.after_cells if after else self.before_cells
        return np.flatnonzero(span & np.isin(self.model.cell_pid, np.asarray(list(pids),
                                                                             np.int64)))

    def marked_cells(self) -> np.ndarray:
        """A mask of what a picture of the change draws solid.

        The cells that moved -- not every cell of a part that moved, since a
        stretched neighbour moves at a handful of nodes and drawn whole would
        hide the part that was meant -- the cells of parts changed on their
        cards and of added parts, and the original's copy of removed parts.
        """
        after = self.after_cells
        marked = after & np.isfinite(self.displacement)
        marked |= after & np.isin(self.model.cell_pid, np.asarray(self.cards + self.added,
                                                                   np.int64))
        marked |= self.before_cells & np.isin(self.model.cell_pid,
                                              np.asarray(self.removed, np.int64))
        return marked

    @property
    def changed(self) -> list[int]:
        """Every part that differs, in the working copy's ids (removed ones in the original's)."""
        return sorted(set(self.moved) | set(self.added) | set(self.removed) | set(self.cards))

    def summary(self) -> str:
        """One paragraph for the status bar and for whoever asked for the picture."""
        bits = []
        if self.moved:
            bits.append(f"{len(self.moved)} part(s) moved, up to {self.max_displacement:.4g}")
        if self.added:
            bits.append(f"{len(self.added)} added")
        if self.removed:
            bits.append(f"{len(self.removed)} removed")
        if self.cards:
            bits.append(f"{len(self.cards)} changed on their cards only")
        if self.unmatched_nodes:
            bits.append(f"{self.unmatched_nodes} node(s) of the working copy not in the original")
        return "; ".join(bits) if bits else "no difference in the geometry"


def cell_values(model: Model, node_values: np.ndarray) -> np.ndarray:
    """The largest of ``node_values`` over each cell's nodes, NaNs skipped (NaN where all are).

    ``np.fmax.reduceat`` over the connectivity: one pass, whatever the mix of
    shapes, which on a body model is the difference between a second and a
    minute.
    """
    if model.n_cells == 0:
        return np.empty(0)
    per_corner = np.asarray(node_values, float)[model.conn]
    return np.fmax.reduceat(per_corner, model.offsets[:-1].astype(np.intp))


def compare(before: Model, after: Model, *, cards=(), tol: float = 0.0) -> ChangeView:
    """``after`` against ``before``, as one model to draw (see the module docstring).

    ``cards``: part ids the change report names for card changes (material,
    section, ...); those whose nodes did not move are listed in
    :attr:`ChangeView.cards`. ``tol``: displacements up to this are no move.
    """
    # -- nodes, by id --------------------------------------------------------------
    order = np.argsort(before.node_ids)
    sorted_ids = before.node_ids[order]
    if sorted_ids.size:
        pos = np.clip(np.searchsorted(sorted_ids, after.node_ids), 0, sorted_ids.size - 1)
        matched = sorted_ids[pos] == after.node_ids
    else:
        pos, matched = np.zeros(after.n_nodes, np.intp), np.zeros(after.n_nodes, bool)
    node_disp = np.full(after.n_nodes, np.nan)
    if matched.any():
        delta = after.points[matched] - before.points[order[pos[matched]]]
        node_disp[matched] = np.linalg.norm(delta, axis=1)
    node_disp[node_disp <= tol] = np.nan

    after_disp = cell_values(after, node_disp)
    before_pids = set(before.part_ids)
    after_pids = set(after.part_ids)
    moving = np.isfinite(after_disp)
    moved = sorted({int(p) for p in sorted_unique(after.cell_pid[moving])} & before_pids)
    added = sorted(after_pids - before_pids)
    removed = sorted(before_pids - after_pids)
    card_only = sorted({int(p) for p in cards} - set(moved) - set(added) - set(removed))

    # -- the original's cells, for the parts that moved or went --------------------
    keep = np.isin(before.cell_pid, np.asarray(moved + removed, np.int64))
    model = _append(after, before, np.flatnonzero(keep))
    displacement = np.concatenate([after_disp, np.full(int(keep.sum()), np.nan)])

    return ChangeView(model=model, n_after=after.n_cells, displacement=displacement,
                      moved=moved, added=added, removed=removed, cards=card_only,
                      unmatched_nodes=int((~matched).sum()),
                      max_displacement=float(np.nanmax(after_disp)) if moving.any() else 0.0)


def _append(after: Model, before: Model, cells: np.ndarray) -> Model:
    """``after`` with ``before``'s ``cells`` added behind its own, on points of their own."""
    if cells.size == 0:
        return after
    starts = before.offsets[cells]
    lengths = before.offsets[cells + 1] - starts
    flat = (np.repeat(starts, lengths)
            + np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths))
    old_points = before.conn[flat]
    used, conn = np.unique(old_points, return_inverse=True)

    model = Model(name=after.name, path=after.path)
    model.points = np.vstack([after.points, before.points[used]])
    model.node_ids = np.concatenate([after.node_ids, before.node_ids[used]])
    model.conn = np.concatenate([after.conn, (conn + after.n_nodes).astype(after.conn.dtype)])
    model.offsets = np.concatenate([after.offsets,
                                    after.offsets[-1] + np.cumsum(lengths)]).astype(np.int64)
    model.types = np.concatenate([after.types, before.types[cells]])
    model.cell_pid = np.concatenate([after.cell_pid, before.cell_pid[cells]])
    model.cell_eid = np.concatenate([after.cell_eid, before.cell_eid[cells]])
    model.cell_family = np.concatenate([after.cell_family, before.cell_family[cells]])
    model.part_ids = sorted(set(after.part_ids) | set(before.cell_pid[cells].tolist()))
    model.part_rgb = {**before.part_rgb, **after.part_rgb}
    model.part_name = {**before.part_name, **after.part_name}
    model.notes = list(after.notes)
    return model
