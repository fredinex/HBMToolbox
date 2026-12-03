"""What of a binout belongs to some parts: their elements and nodes by the ids of the mesh.

A binout names its entities by id: ``matsum`` by part, ``elout/solid`` by solid
element, ``nodout`` by node. The parts picked in the 3D view therefore reach
those branches only through the mesh: :class:`PartLinks` takes a
:class:`~HBMToolbox.GlView.model.Model` (the d3plot's cells, each with its part
and element id) and the part ids, and says which entities of a branch are the
parts' -- the filter of the Data box. Without a mesh only the part-keyed
branches (``matsum``) can be told.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .._arrays import in_sorted, sorted_unique

#: Branches whose entities are parts (by their path in the binout).
PART_BRANCHES = frozenset({("matsum",)})
#: The ``elout`` sub-branch of each element family of a mesh
#: (:data:`HBMToolbox.GlView.model.FAMILY_NAME`).
ELEMENT_BRANCHES = {"shell": "shell", "solid": "solid", "beam": "beam",
                    "thickshell": "tshell", "tshell": "tshell"}
NODE_BRANCH = ("nodout",)

_EMPTY = np.empty(0, np.int64)


def _nodes_of(model, cells: np.ndarray) -> np.ndarray:
    """The sorted ids of the nodes the cells (indices) stand on."""
    if not cells.size:
        return _EMPTY
    starts = model.offsets[cells]
    counts = model.offsets[cells + 1] - starts
    total = int(counts.sum())
    first = np.cumsum(counts) - counts
    flat = np.repeat(starts - first, counts) + np.arange(total)
    return sorted_unique(np.asarray(model.node_ids)[np.asarray(model.conn)[flat]])


class PartLinks:
    """The element and node ids of some parts, from one mesh.

    Parameters
    ----------
    part_ids
        The parts.
    model
        The mesh (:class:`~HBMToolbox.GlView.model.Model`), or ``None`` when it
        is not built: then :attr:`has_mesh` is ``False`` and only the parts
        themselves are known.
    """

    def __init__(self, part_ids: Iterable[int], model=None) -> None:
        self.parts = sorted_unique(np.fromiter((int(p) for p in part_ids), np.int64))
        self.has_mesh = model is not None
        #: family name -> {part id: sorted element ids}
        self._elements: dict[str, dict[int, np.ndarray]] = {}
        #: part id -> sorted node ids
        self._nodes: dict[int, np.ndarray] = {}
        self._union: dict[object, np.ndarray] = {}
        if model is not None:
            self._read(model)

    def _read(self, model) -> None:
        from ..GlView.model import FAMILY_NAME

        pid = np.asarray(model.cell_pid)
        family = np.asarray(model.cell_family)
        eid = np.asarray(model.cell_eid)
        # For many parts, scan the mesh once and group its matching cells.
        # A few parts are cheaper to find directly without sorting or copies.
        grouped = None
        if self.parts.size > 8:
            cells = np.flatnonzero(in_sorted(pid, self.parts))
            cells = cells[np.argsort(pid[cells], kind="stable")]
            bounds = np.searchsorted(pid[cells], self.parts)
            grouped = np.split(cells, bounds[1:])
        for index, part in enumerate(self.parts.tolist()):
            cells = grouped[index] if grouped is not None else np.flatnonzero(pid == part)
            self._nodes[part] = _nodes_of(model, cells)
            for code, name in FAMILY_NAME.items():
                if name in ("node", "discrete"):
                    continue
                rows = cells[family[cells] == code]
                if rows.size:
                    self._elements.setdefault(name, {})[part] = sorted_unique(eid[rows])

    def element_ids(self, family: str) -> np.ndarray:
        """The sorted element ids of the parts in *family* (``"solid"``, ``"shell"`` ...)."""
        key = ELEMENT_BRANCHES.get(family, family)
        if key not in self._union:
            blocks = list(self._elements.get(key, {}).values())
            self._union[key] = sorted_unique(np.concatenate(blocks)) if blocks else _EMPTY
        return self._union[key]

    def node_ids(self) -> np.ndarray:
        """The sorted ids of the nodes of the parts."""
        if "nodes" not in self._union:
            blocks = list(self._nodes.values())
            self._union["nodes"] = sorted_unique(np.concatenate(blocks)) if blocks else _EMPTY
        return self._union["nodes"]

    def wanted(self, path: tuple[str, ...]) -> np.ndarray | None:
        """The sorted ids a branch at *path* may show, ``None`` for a branch the
        parts say nothing about (``glstat`` ...), an empty array when the mesh
        that would tell is missing."""
        path = tuple(path)
        if path in PART_BRANCHES:
            return self.parts
        if len(path) == 2 and path[0] == "elout":
            return self.element_ids(path[1]) if self.has_mesh else _EMPTY
        if path == NODE_BRANCH:
            return self.node_ids() if self.has_mesh else _EMPTY
        return None

    def mask(self, path: tuple[str, ...], ids) -> np.ndarray:
        """Which of the entity *ids* of the branch at *path* belong to the parts."""
        ids = np.asarray(ids)
        wanted = self.wanted(path)
        if wanted is None:
            return np.zeros(ids.shape, dtype=bool)
        return in_sorted(ids, wanted)

    def parts_in(self, path: tuple[str, ...], ids) -> list[int]:
        """The parts that have an entity among *ids* of the branch at *path*."""
        path, ids = tuple(path), np.asarray(ids)
        found: list[int] = []
        if path in PART_BRANCHES:
            found = self.parts[in_sorted(self.parts, sorted_unique(ids))].tolist()
        elif len(path) == 2 and path[0] == "elout":
            members = sorted_unique(ids)
            key = ELEMENT_BRANCHES.get(path[1], path[1])
            found = [p for p, e in self._elements.get(key, {}).items()
                     if in_sorted(e, members).any()]
        elif path == NODE_BRANCH:
            members = sorted_unique(ids)
            found = [p for p, n in self._nodes.items() if in_sorted(n, members).any()]
        return sorted(found)
