"""Project node-set nodes onto a shell-part surface (perpendicular + offset).

:class:`Node2ShellProjector` projects the nodes of one or more ``*SET_NODE`` sets
onto the surface of a shell ``*PART``. The projection is **perpendicular to the
shell surface**: for every shell of the part a centre normal is computed (Newell's
method over the corner nodes), and a node is dropped onto the plane of the shell
whose perpendicular foot lands inside the element and is closest (a node whose foot
misses every element is snapped to the nearest element edge). An ``offset`` then
moves each projected node along the shell normal, on the side the original node was
on. Because the projection can distort the patch mesh, an optional smoother applies
surface-constrained Laplacian smoothing (re-projecting onto the surface each step,
so the mesh stays on the geometry while its node distribution evens out).

Fluent builder API::

    from HBMToolbox.Tools import Node2ShellProjector

    out = (Node2ShellProjector(deck)            # an already-read Deck
           .addNodeSet(100)                     # project this *SET_NODE (repeatable)
           .setProjectionPart(5, offset=1.5)    # onto this shell *PART
           .addSmoother(10, lam=0.5)            # optional smoothing
           .run())                              # -> a new Deck
    out.write("out.k")

The result Deck holds the projected nodes, the shells attached to them (every
shell whose corner nodes are all in the projected set -- the projected patch) with
their parts, and the projection surface part (its ``*PART``, shells and nodes).
Thickness cards are not carried over; shells are written as plain ``*ELEMENT_SHELL``.
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence

import numpy as np

from ..DynaParser import Deck
from ..DynaParser.core.table import TableBody
from ..DynaParser.keywords.control import EndMarker, KeywordMarker
from ..DynaParser.keywords.element import ElementShellKeyword

# A node's projection shell is among the few with the smallest perpendicular
# distance; cap the in-element search so a far node does not scan every shell.
_SEARCH_CAP = 128

ShellRow = tuple[int, int, list[int]]   # (eid, pid, corner node ids)

#: A progress wrapper: ``f(iterable, total, label) -> iterable``. Pass one (e.g.
#: :func:`stderr_progress`, or ``True`` for it) to :class:`Node2ShellProjector`.
ProgressFn = Callable[[Iterable, int, str], Iterable]


def stderr_progress(seq: Iterable, total: int, label: str) -> Iterator:
    """A simple stderr progress bar (optional; pass as ``progress=`` or ``True``).

    Draws only when stderr is a terminal, so redirected/piped output stays clean.
    Shows completed/total, a percentage and a rough ETA; redraws throttled to ~10/s.
    """
    tty = sys.stderr.isatty()
    start = last = time.perf_counter()
    width = 30
    for i, item in enumerate(seq, 1):
        yield item
        if not tty or total <= 0:
            continue
        now = time.perf_counter()
        if now - last < 0.1 and i < total:          # throttle redraws
            continue
        last = now
        frac = i / total
        bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
        elapsed = now - start
        eta = elapsed / frac - elapsed if frac > 0 else 0.0
        sys.stderr.write(f"\r  {label} [{bar}] {i}/{total} ({frac * 100:5.1f}%) "
                         f"eta {eta:4.1f}s")
        sys.stderr.flush()
    if tty and total > 0:
        sys.stderr.write("\n")
        sys.stderr.flush()


def resolve_progress(progress) -> ProgressFn:
    """Normalise a ``progress`` argument to an ``f(seq, total, label)`` wrapper.

    ``True`` selects :func:`stderr_progress`; a callable is used as given; any
    falsy value (``None`` / ``False``) yields a no-op wrapper that returns the
    sequence unchanged (no bar drawn).
    """
    if progress is True:
        return stderr_progress
    if callable(progress):
        return progress
    return lambda seq, total, label: seq


class Node2ShellProjector:
    """Project node-set nodes onto a shell-part surface (perpendicular + offset).

    Build it from a model (a :class:`~HBMToolbox.DynaParser.model.deck.Deck`),
    add the node set(s) to project and the target part, then :meth:`run` to get a
    new :class:`~HBMToolbox.DynaParser.model.deck.Deck`. The builder methods return
    ``self`` so calls can be chained. Reading the keyfile is the caller's job
    (use :func:`HBMToolbox.DynaParser.read`), which keeps the projector general --
    it operates on any in-memory model regardless of where it came from.

    Parameters
    ----------
    model : ~HBMToolbox.DynaParser.model.deck.Deck
        The in-memory model to project on.
    verbose : bool, optional
        Print a short textual summary of each step (default False).
    progress : callable or bool, optional
        Optional progress bar over the per-node projection and smoothing loops.
        ``None``/``False`` (default) shows none; ``True`` uses
        :func:`stderr_progress`; or pass any ``f(iterable, total, label)``
        wrapper (e.g. a ``tqdm`` adapter).

    Examples
    --------
    >>> from HBMToolbox.DynaParser import Deck, KeywordMarker, EndMarker
    >>> deck = Deck()
    >>> deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    >>> _ = deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0]})
    >>> p = deck.add_part(5); p.secid = 1
    >>> _ = deck.add_element_shell(1, 5, [1, 2, 3, 4])
    >>> _ = deck.add_node(10, [0.5, 0.5, 2.0])           # a node 2.0 above the shell
    >>> proj = Node2ShellProjector(deck).setProjectionPart(5).add_nodes([10])
    >>> out = proj.run()
    >>> [round(float(c), 3) for c in proj.projected[10]]   # dropped onto z = 0
    [0.5, 0.5, 0.0]
    """

    def __init__(self, model: Deck, *, verbose: bool = False,
                 progress: ProgressFn | bool | None = None) -> None:
        if not isinstance(model, Deck):
            raise TypeError(
                "Node2ShellProjector expects a Deck; read the model first "
                "(HBMToolbox.DynaParser.read(path)) and pass it in")
        self.deck = model
        self.graph = self.deck.graph
        self.geometry = self.deck.geometry
        self.verbose = verbose
        #: What the last :meth:`run` could not project, as
        #: :class:`~HBMToolbox.Tools.report.Skip` records (nodes the deck gives
        #: no coordinate) -- in the log only with ``verbose``, here always.
        self.skipped: list = []
        if progress is True:
            progress = stderr_progress
        self._progress: ProgressFn | None = progress if callable(progress) else None
        # configuration (set via the builder methods)
        self._sets: list[int] = []
        self._node_ids: list[int] = []
        self._node_id_set: set[int] = set()
        self._part: int | None = None
        self._offset: float = 0.0
        self._smooth_iters: int = 0
        self._smooth_lambda: float = 0.5
        #: ``{node id: projected [x, y, z]}`` -- populated by :meth:`run`.
        self.projected: dict[int, np.ndarray] = {}

    # -- builder API ----------------------------------------------------------
    def addNodeSet(self, sid: int) -> Node2ShellProjector:
        """Add the nodes of ``*SET_NODE`` ``sid`` to the set to project (repeatable)."""
        node_set = self.graph.node_sets.get(sid)
        if node_set is None:
            raise ValueError(
                f"*SET_NODE {sid} not found "
                f"(available: {sorted(self.graph.node_sets)[:20]})")
        self._sets.append(int(sid))
        return self.add_nodes(node_set.ids)

    def add_nodes(self, node_ids: Sequence[int]) -> Node2ShellProjector:
        """Add explicit node ids to project (alternative to :meth:`addNodeSet`)."""
        for nid in node_ids:
            nid = int(nid)
            if nid not in self._node_id_set:
                self._node_id_set.add(nid)
                self._node_ids.append(nid)
        return self

    def setProjectionPart(self, pid: int, *, offset: float = 0.0) -> Node2ShellProjector:
        """Set the shell ``*PART`` to project onto and the along-normal ``offset``."""
        self._part = int(pid)
        self._offset = float(offset)
        return self

    def addSmoother(self, iterations: int, *, lam: float = 0.5) -> Node2ShellProjector:
        """Enable surface-constrained Laplacian smoothing (``iterations`` steps)."""
        self._smooth_iters = int(iterations)
        self._smooth_lambda = float(lam)
        return self

    # -- geometry helpers (stateless) -----------------------------------------
    @staticmethod
    def _corner_nodes(connectivity_row: Sequence[int]) -> list[int]:
        """Corner node ids of a shell row (n1..n4), dropping zeros and repeats.

        A triangle stored as a degenerate quad (``n4 == n3``) yields three corners.
        Takes either a raw connectivity row or the padding-free node list of
        ``row_nodes``; the leading four entries are the corners in both.
        """
        corners: list[int] = []
        for nid in connectivity_row[:4]:
            nid = int(nid)
            if nid != 0 and (not corners or corners[-1] != nid):
                corners.append(nid)
        if len(corners) > 2 and corners[0] == corners[-1]:
            corners.pop()
        return corners

    @staticmethod
    def _newell_normal(verts: np.ndarray) -> np.ndarray:
        """Unit normal of a polygon (Newell's method): the normal at its centre."""
        nxt = np.roll(verts, -1, axis=0)
        n = np.array([
            np.sum((verts[:, 1] - nxt[:, 1]) * (verts[:, 2] + nxt[:, 2])),
            np.sum((verts[:, 2] - nxt[:, 2]) * (verts[:, 0] + nxt[:, 0])),
            np.sum((verts[:, 0] - nxt[:, 0]) * (verts[:, 1] + nxt[:, 1])),
        ])
        norm = np.linalg.norm(n)
        return n / norm if norm > 0 else n

    @staticmethod
    def _point_in_polygon(pt2: np.ndarray, poly2: np.ndarray) -> bool:
        """2D ray-casting point-in-polygon test (point and polygon already planar)."""
        x, y = pt2
        inside = False
        j = len(poly2) - 1
        for i in range(len(poly2)):
            xi, yi = poly2[i]
            xj, yj = poly2[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    # -- internals ------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _track(self, seq: Iterable, total: int, label: str) -> Iterable:
        return self._progress(seq, total, label) if self._progress else seq

    def _build_surface(self) -> set[int]:
        """Collect the target part's shells (centroid, centre normal, corners)."""
        elements = self.geometry.elements_of_part(self._part)
        if not elements:
            raise ValueError(f"part {self._part} has no shell elements")
        verts: list[np.ndarray] = []
        centroids: list[np.ndarray] = []
        normals: list[np.ndarray] = []
        node_ids: set[int] = set()
        for kw, row in elements:
            corners = self._corner_nodes(kw.row_nodes(row))
            if len(corners) < 3:
                continue
            v = np.asarray([self.graph.node_coordinates(nid) for nid in corners],
                           dtype=np.float64)
            verts.append(v)
            centroids.append(v.mean(axis=0))
            normals.append(self._newell_normal(v))
            node_ids.update(corners)
        if not verts:
            raise ValueError(f"part {self._part} has no usable shell elements")
        self._verts = verts
        self._normals = np.asarray(normals)
        self._centroids = np.asarray(centroids)
        # Boundary edges (for nodes whose perpendicular foot misses every shell).
        ea, eb, es = [], [], []
        for s, v in enumerate(verts):
            for i in range(len(v)):
                ea.append(v[i])
                eb.append(v[(i + 1) % len(v)])
                es.append(s)
        self._edge_a = np.asarray(ea, dtype=np.float64)
        self._edge_b = np.asarray(eb, dtype=np.float64)
        self._edge_shell = np.asarray(es, dtype=np.int64)
        return node_ids

    def _project_point(self, p: np.ndarray) -> np.ndarray:
        """Project ``p`` onto the surface and offset along the normal."""
        diff = p - self._centroids                      # (M, 3)
        dist = np.einsum("ij,ij->i", diff, self._normals)
        foot = p - dist[:, None] * self._normals        # (M, 3)
        absd = np.abs(dist)
        if len(absd) > _SEARCH_CAP:                     # cheapest few by |distance|
            cand = np.argpartition(absd, _SEARCH_CAP)[:_SEARCH_CAP]
            cand = cand[np.argsort(absd[cand])]
        else:
            cand = np.argsort(absd)
        for s in cand:
            n = self._normals[s]
            axis = int(np.argmax(np.abs(n)))
            keep = [i for i in (0, 1, 2) if i != axis]
            if self._point_in_polygon(foot[s][keep], self._verts[s][:, keep]):
                sign = 1.0 if dist[s] >= 0 else -1.0    # offset toward p's side
                return foot[s] + self._offset * sign * n
        # Fallback: snap to the nearest boundary edge of any shell.
        ab = self._edge_b - self._edge_a
        denom = np.einsum("ij,ij->i", ab, ab)
        t = np.where(denom > 0, np.einsum("ij,ij->i", p - self._edge_a, ab)
                     / np.where(denom > 0, denom, 1.0), 0.0)
        cp = self._edge_a + np.clip(t, 0.0, 1.0)[:, None] * ab
        e = int(np.argmin(np.linalg.norm(p - cp, axis=1)))
        n = self._normals[self._edge_shell[e]]
        sign = 1.0 if np.dot(p - cp[e], n) >= 0 else -1.0
        return cp[e] + self._offset * sign * n

    def _attached_shells(self) -> tuple[list[ShellRow], set[int]]:
        """Shells whose corner nodes are all projected (the projected patch)."""
        node_ids = set(self.projected)
        rows: list[ShellRow] = []
        pids: set[int] = set()
        for block in self.deck.filter("*ELEMENT_SHELL"):
            conn = block.connectivity
            eids = block.ids
            pid_col = block.table.column("pid")
            for i in range(len(eids)):
                corners = self._corner_nodes(conn[i])
                if corners and all(c in node_ids for c in corners):
                    rows.append((int(eids[i]), int(pid_col[i]), corners))
                    pids.add(int(pid_col[i]))
        return rows, pids

    def _smooth(self, patch_rows: list[ShellRow]) -> int:
        """Surface-constrained Laplacian smoothing of the projected patch.

        Each interior node is relaxed toward the average of its mesh neighbours
        (factor ``lam``) and re-projected onto the surface, so the mesh stays *on
        the geometry* while its in-surface distribution evens out -- undoing the
        distortion the perpendicular projection can introduce. Patch-boundary
        nodes (on an element edge used by a single element) are held fixed.
        Returns the interior-node count.
        """
        neighbours: dict[int, set[int]] = defaultdict(set)
        edge_use: dict[frozenset, int] = defaultdict(int)
        for _eid, _pid, corners in patch_rows:
            k = len(corners)
            for i in range(k):
                a, b = corners[i], corners[(i + 1) % k]
                neighbours[a].add(b)
                neighbours[b].add(a)
                edge_use[frozenset((a, b))] += 1
        boundary = {n for edge, count in edge_use.items() if count == 1 for n in edge}
        interior = [n for n in self.projected if n in neighbours and n not in boundary]
        for _ in self._track(range(self._smooth_iters), self._smooth_iters, "smoothing"):
            updated: dict[int, np.ndarray] = {}
            for n in interior:
                neigh = [self.projected[m] for m in neighbours[n] if m in self.projected]
                if not neigh:
                    continue
                target = (self.projected[n]
                          + self._smooth_lambda * (np.mean(neigh, axis=0) - self.projected[n]))
                updated[n] = self._project_point(target)   # keep it on the surface
            self.projected.update(updated)
        return len(interior)

    @staticmethod
    def _shell_block(rows: list[ShellRow]) -> ElementShellKeyword:
        """Build one ``*ELEMENT_SHELL`` block from ``(eid, pid, corners)`` rows."""
        cols: dict[str, list[int]] = {f.name: [] for f in ElementShellKeyword.FIELDS}
        for eid, pid, corners in rows:
            filled = list(corners)[:8]
            while len(filled) < 4:
                filled.append(filled[-1])          # pad a tri to the degenerate quad
            filled += [0] * (8 - len(filled))
            cols["eid"].append(eid)
            cols["pid"].append(pid)
            for i in range(1, 9):
                cols[f"n{i}"].append(filled[i - 1])
        table = TableBody.from_columns(ElementShellKeyword.FIELDS, cols)
        return ElementShellKeyword("*ELEMENT_SHELL", table)

    def _assemble(self, attached_rows: list[ShellRow], attached_pids: set[int],
                  surf_node_ids: set[int]) -> Deck:
        """Build the output deck from the projection result."""
        out = Deck()
        out.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
        out.set_title(f"projected set(s) {self._sets or sorted(self._node_id_set)[:4]} "
                     f"onto part {self._part} (offset {self._offset})")

        # Projection surface part: the *PART card, its shells and its nodes.
        out.add(self.graph.parts[self._part])
        surface_rows = [
            (int(kw.ids[row]), self._part, corners)
            for kw, row, corners in (
                (kw, row, self._corner_nodes(kw.row_nodes(row)))
                for kw, row in self.geometry.elements_of_part(self._part))
            if len(corners) >= 3
        ]
        # Parts of the attached patch (so its shells are not dangling).
        for pid in sorted(attached_pids):
            if pid != self._part and pid in self.graph.parts:
                out.add(self.graph.parts[pid])

        # Nodes: surface nodes at their original positions + the projected nodes.
        node_xyz: dict[int, list[float]] = {
            nid: [float(c) for c in self.graph.node_coordinates(nid)]
            for nid in surf_node_ids
        }
        node_xyz.update({nid: [float(c) for c in xyz]
                         for nid, xyz in self.projected.items()})
        out.add_nodes(node_xyz)
        out.add(self._shell_block(surface_rows + attached_rows))
        out.add(EndMarker.from_block("*END", "*END", []))
        return out

    # -- run ------------------------------------------------------------------
    def run(self) -> HBMToolbox.DynaParser.model.deck.Deck:  # noqa: F821 (doc xref)
        """Project (and optionally smooth) and return the assembled output Deck.

        The returned deck holds the projected nodes, the shells attached to them
        (the projected patch) with their parts, and the projection surface part.
        """
        if self._part is None:
            raise ValueError("no projection part set; call setProjectionPart(pid)")
        if not self._node_ids:
            raise ValueError("no nodes to project; call addNodeSet(sid) / add_nodes(ids)")

        surf_node_ids = self._build_surface()
        self._log(f"projecting {len(self._node_ids)} node(s) onto part {self._part} "
                  f"(offset {self._offset})")
        self._log(f"  surface: {len(self._verts)} shell(s), {len(surf_node_ids)} node(s)")

        self.projected = {}
        missing = 0
        for nid in self._track(self._node_ids, len(self._node_ids), "projecting"):
            try:
                p = self.graph.node_coordinates(nid)
            except (KeyError, IndexError):
                missing += 1
                continue
            self.projected[nid] = self._project_point(np.asarray(p, dtype=np.float64))
        self._log(f"  projected: {len(self.projected)} node(s)"
                  + (f"  ({missing} node(s) had no coordinate, skipped)" if missing else ""))
        from .report import Skip
        self.skipped = ([Skip(f"{missing} node(s)", "no coordinate in the deck, "
                              "not projected")] if missing else [])

        attached_rows, attached_pids = self._attached_shells()
        self._log(f"  attached shells: {len(attached_rows)} (parts {sorted(attached_pids)})")

        if self._smooth_iters > 0:
            moved = self._smooth(attached_rows)
            self._log(f"  smoothed: {self._smooth_iters} iteration(s), "
                      f"lambda {self._smooth_lambda}, over {moved} interior node(s)")

        return self._assemble(attached_rows, attached_pids, surf_node_ids)
