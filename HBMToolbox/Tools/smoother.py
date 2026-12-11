"""Taubin mesh smoothing for shell and solid part surfaces.

:class:`MeshSmoother` smooths the surface of LS-DYNA shell and solid ``*PART``
meshes using Taubin's two-pass λ/μ algorithm, which reduces wrinkles and mesh
distortion without the volume loss of plain Laplacian smoothing.

A **shell** part preserves no feature by default: its whole surface is smoothed and
only its border -- the nodes it shares with the rest of the model -- is held, so
nothing inside it can be pinned into a kink.  A **solid** part is different: the
free surface of a solid body is *closed*, it has no border at all, so with no
crease to hold them the body would round its own edges off.  Solids therefore keep
a default feature angle (:data:`SOLID_FEATURE_ANGLE`, 50°).  An explicit ``angle``
asks for crease preservation on both.

Where features are preserved, a *single* steep edge is not enough to hold a node
still: wrinkles and
mesh noise (exactly what smoothing is meant to remove) also raise the dihedral
angle, so pinning every node that touches one steep edge would freeze the noise in
place and smooth the mesh *around* it, leaving a kink.  A crease is therefore only
honoured where the steep edges form a coherent *line* across the surface:

* a node with two crease edges lies **on** a crease line: it is not frozen, it
  slides *along* the crease (its smoothing uses only its two crease neighbours),
  so the crease stays sharp but does not develop steps;
* a node with three or more crease edges is a crease **corner**, and an endpoint
  of a crease line is its anchor: both are held fixed;
* a steep-edge cluster that is not a line -- the star of spokes around a spike,
  two neighbouring spikes, a lone steep edge -- is *noise*, not a feature, and is
  smoothed away like the rest of the mesh (a real crease shorter than three
  edges goes with it).

Boundary edges (belonging to a single face) and non-manifold edges are always
creases, and their nodes are always fixed.

An optional *seed node* restricts smoothing to the connected smooth region
reachable from that node by growing through non-crease edges (breadth-first).
Without a seed node, all surface faces of the specified parts are considered.

For **shell parts** the element surfaces are smoothed directly.  For **solid
parts** the outer boundary faces (those shared by exactly one solid element)
form a virtual shell surface; Taubin smoothing is applied to that surface and
the resulting node coordinates are written back into the deck in-place.

The mesh *connectivity* (faces, edges, node rings, face orientation) is derived
once and cached, so repeated :meth:`run` calls on the same parts -- e.g. the
parameter search of ``scripts/smoothMesh.py --optimize``, which runs the smoother
thousands of times -- only redo the coordinate-dependent work.

**What is removed** is set by a *length*: Taubin smoothing is a low-pass filter
on the surface, and ``run(length=L)`` removes unevenness shorter than ``L`` (a node
pushed out of the surface, a kink over a few elements) while keeping shape that
varies over longer distances. The filter's pass band is derived from ``L`` and the
surface's mean edge length. Without it the pass band is the classic ``k_pb = 0.1``,
which on a curved surface slowly *grows* the long-wave shape over many iterations
(a cylinder's radius creeps outward) -- give a length for long runs.

**Distorted elements** (high skew, one node far off centre) are a different
problem: the surface is right, the nodes are badly spread over it.
``run(tangential=True)`` moves the nodes only *within* the surface -- each pass
takes the component of the Laplacian step that lies in the tangent plane -- and
finally puts them back onto the surface as it was at the start of the run, so the
shape does not change while the elements even out. Run it after an ordinary pass
has removed the spikes, since it keeps whatever surface it is given.

Usage::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import MeshSmoother

    deck = read("brain.key")
    smoother = MeshSmoother(deck, parts=[700, 701], angle=30.0)
    n_moved = smoother.run(iterations=20, lam=0.5)
    deck.write("brain_smooth.key")
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .._arrays import in_sorted, sorted_unique
from ..DynaParser.keywords.element import ElementShellKeyword, ElementSolidKeyword
from ._faces import _compact, _face_keys, _once, solid_corners

if TYPE_CHECKING:
    from ..DynaParser.model.deck import Deck

#: ``monitor(iteration, node_ids, coords)`` -- called after every Taubin λ/μ pair.
#: Returning ``False`` stops the relaxation early.
Monitor = Callable[[int, np.ndarray, np.ndarray], "bool | None"]


class _Keep:
    """Sentinel: :meth:`MeshSmoother.run` keeps the smoother's own feature angle."""


_KEEP = _Keep()

#: Feature angle used for a **solid** surface when none is given.  A shell surface
#: is bounded by its own border, so leaving its interior entirely free is safe; a
#: solid's free surface is *closed* and has no border at all, so with no crease to
#: hold it the body would round its own edges off.  Solids therefore keep a default
#: crease angle; shells default to no feature detection at all.
SOLID_FEATURE_ANGLE = 50.0

# ---------------------------------------------------------------------------
# Solid element face topology (0-based indices into the 8-node row)
# ---------------------------------------------------------------------------

# Standard LS-DYNA hex: n1..n4 bottom, n5..n8 top.
_HEX_FACES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),   # bottom
    (4, 5, 6, 7),   # top
    (0, 1, 5, 4),   # front
    (1, 2, 6, 5),   # right
    (2, 3, 7, 6),   # back
    (3, 0, 4, 7),   # left
)

# Tetrahedron (4 unique nodes a, b, c, d → by position 0..3)
_TET_FACES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2),
    (0, 1, 3),
    (0, 2, 3),
    (1, 2, 3),
)
_HEX_FACES_A = np.array(_HEX_FACES)
_TET_FACES_A = np.array(_TET_FACES)


# ---------------------------------------------------------------------------
# Surface topology (coordinate-independent -> built once, cached)
# ---------------------------------------------------------------------------

@dataclass
class _Topology:
    """The connectivity of one surface: faces, edges, node rings, orientation.

    Everything here depends only on the *connectivity* of the mesh, never on the
    nodal coordinates, so it survives any number of smoothing passes and is built
    once per (element kind, part set).
    """

    nid: np.ndarray            #: (M,) surface node ids, sorted
    face_idx: np.ndarray       #: (F, W) local node indices; short faces repeat their last
    edges: np.ndarray          #: (E, 2) local node indices, a < b
    edge_faces: np.ndarray     #: (E, 2) face indices; -1 where the edge has no 2nd face
    n_edge_faces: np.ndarray   #: (E,) how many faces share the edge
    flip: np.ndarray           #: (F,) +1/-1, orients the faces coherently
    ring_idx: np.ndarray       #: (M, R) local indices of each node's 1-ring, padded
    ring_mask: np.ndarray      #: (M, R, 1) 1.0 on real neighbours, 0.0 on padding
    ring_deg: np.ndarray       #: (M,) 1-ring size


def _padded(faces) -> np.ndarray:
    """``(F, W)`` node ids, a face shorter than ``W`` repeating its last node.

    ``faces`` is that array already, or a list of node-id lists.
    """
    if isinstance(faces, np.ndarray):
        return np.asarray(faces, dtype=np.int64)
    width = max(len(f) for f in faces)
    return np.array([list(f) + [f[-1]] * (width - len(f)) for f in faces], dtype=np.int64)


def _build_topology(faces) -> _Topology:
    """Derive the cached connectivity of a surface given as node-id faces.

    ``faces``: a list of node-id lists, or the ``(F, W)`` array of them with a short
    face repeating its last node (:func:`_padded`).
    """
    rows = _padded(faces)
    nid = sorted_unique(rows.ravel())

    # local face table; a triangle is padded by repeating its last node, which
    # Newell's formula ignores (a repeated consecutive vertex adds a zero term)
    face_idx = np.searchsorted(nid, rows)
    n_faces, width = face_idx.shape

    # edge -> faces, from the face loops (a padded loop adds only a == b steps);
    # in scan order: face by face, side by side
    a = face_idx.ravel()
    b = np.roll(face_idx, -1, axis=1).ravel()
    fi = np.repeat(np.arange(n_faces, dtype=np.int64), width)
    real = a != b
    a, b, fi = a[real], b[real], fi[real]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    forward = a < b
    order = np.lexsort((np.arange(len(lo)), hi, lo))          # by edge, then scan order
    lo, hi, fi, forward = lo[order], hi[order], fi[order], forward[order]
    scan = order                                               # each entry's scan position
    start = np.flatnonzero(np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])])
    count = np.diff(np.r_[start, len(lo)])
    edges = np.column_stack([lo[start], hi[start]]).reshape(-1, 2)
    n_edge_faces = count.astype(np.int64)
    edge_faces = np.full((len(edges), 2), -1, dtype=np.int64)
    edge_faces[:, 0] = fi[start]
    two = count >= 2
    edge_faces[two, 1] = fi[start[two] + 1]

    # node 1-ring, sorted, padded
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    by = np.lexsort((dst, src))
    src, dst = src[by], dst[by]
    ring_deg = np.bincount(src, minlength=len(nid)).astype(np.int64)
    r_width = int(ring_deg.max()) if len(ring_deg) else 0
    first = np.r_[0, np.cumsum(ring_deg)[:-1]]
    slot = np.arange(len(src)) - first[src]
    ring_idx = np.zeros((len(nid), r_width), dtype=np.int64)
    ring_mask = np.zeros((len(nid), r_width, 1), dtype=np.float64)
    ring_idx[src, slot] = dst
    ring_mask[src, slot, 0] = 1.0

    pairs = count == 2
    flip = _orient(n_faces, fi[start[pairs]], fi[start[pairs] + 1],
                   forward[start[pairs]] == forward[start[pairs] + 1],
                   np.minimum(scan[start[pairs]], scan[start[pairs] + 1]))
    return _Topology(nid=nid, face_idx=face_idx, edges=edges, edge_faces=edge_faces,
                     n_edge_faces=n_edge_faces, flip=flip,
                     ring_idx=ring_idx, ring_mask=ring_mask, ring_deg=ring_deg)


def _orient(n_faces: int, f0: np.ndarray, f1: np.ndarray, same: np.ndarray,
            seen_at: np.ndarray) -> np.ndarray:
    """Per-face ±1 that makes the face normals of each shell component agree.

    Shell decks are routinely wound inconsistently, which flips a face normal and
    makes a flat edge look folded.  A walk over the face adjacency fixes that: two
    faces sharing an edge are consistently wound exactly when they traverse that
    edge in *opposite* directions.  With a coherent field, the true dihedral angle
    -- including folds sharper than 90° -- can be measured from the signed dot
    product, instead of ``abs()``-ing the ambiguity away (which reads a 150° fold
    as a harmless 30° bend and smooths the feature off).

    ``f0`` / ``f1`` are the two faces of each manifold edge, ``same`` whether they
    run along it the same way, ``seen_at`` where the edge first came up in the scan
    of the faces: the neighbours are visited in that order.
    """
    order = np.argsort(seen_at, kind="stable")
    f0, f1, same = f0[order], f1[order], same[order]
    src = np.empty(2 * len(f0), dtype=np.int64)
    src[0::2], src[1::2] = f0, f1
    dst = np.empty_like(src)
    dst[0::2], dst[1::2] = f1, f0
    turn = np.repeat(same, 2)
    by = np.argsort(src, kind="stable")
    dst_l, turn_l = dst[by].tolist(), turn[by].tolist()
    bounds = np.searchsorted(src[by], np.arange(n_faces + 1)).tolist()

    flip = [0] * n_faces                                 # 0 = not visited yet
    for start in range(n_faces):
        if flip[start]:
            continue
        flip[start] = 1
        queue = [start]
        while queue:
            fi = queue.pop()
            for k in range(bounds[fi], bounds[fi + 1]):
                fj = dst_l[k]
                if flip[fj]:
                    continue
                # same direction on the shared edge => fj is wound against fi
                flip[fj] = -flip[fi] if turn_l[k] else flip[fi]
                queue.append(fj)
    return np.asarray(flip, dtype=np.float64)


def _face_normals(coords: np.ndarray, topo: _Topology) -> np.ndarray:
    """Coherently oriented unit face normals (Newell), vectorised over all faces."""
    v = coords[topo.face_idx]                       # (F, W, 3)
    nxt = np.roll(v, -1, axis=1)
    n = np.stack([
        ((v[..., 1] - nxt[..., 1]) * (v[..., 2] + nxt[..., 2])).sum(axis=1),
        ((v[..., 2] - nxt[..., 2]) * (v[..., 0] + nxt[..., 0])).sum(axis=1),
        ((v[..., 0] - nxt[..., 0]) * (v[..., 1] + nxt[..., 1])).sum(axis=1),
    ], axis=1)
    n *= topo.flip[:, None]
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)


def _node_normals(coords: np.ndarray, topo: _Topology) -> np.ndarray:
    """Unit node normals: the mean of the surrounding (oriented) face normals."""
    fn = _face_normals(coords, topo)
    idx = topo.face_idx
    # a padded triangle repeats its last node: count each face once per node.
    # Summed column by column, in face order (as one np.add.at per column would).
    first = np.ones(idx.shape, dtype=bool)
    first[:, 1:] = idx[:, 1:] != idx[:, :-1]
    at = idx.T[first.T]
    face = np.broadcast_to(np.arange(len(idx)), idx.T.shape)[first.T]
    acc = np.column_stack([np.bincount(at, weights=fn[face, k], minlength=len(coords))
                           for k in range(3)])
    norm = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.divide(acc, norm, out=np.zeros_like(acc), where=norm > 0)


def _row_median(values: np.ndarray) -> np.ndarray:
    """``np.nanmedian(values, axis=1)`` for rows that have a number: sorted, NaN last."""
    ordered = np.sort(values, axis=1)
    count = (~np.isnan(values)).sum(axis=1)
    rows = np.arange(len(values))
    return (ordered[rows, (count - 1) // 2] + ordered[rows, count // 2]) / 2.0


def mean_edge_length(coords: np.ndarray, topo: _Topology) -> float:
    """The mean edge length of a surface."""
    if not len(topo.edges):
        return 0.0
    return float(np.linalg.norm(coords[topo.edges[:, 1]] - coords[topo.edges[:, 0]],
                                axis=1).mean())


#: The classic Taubin pass band, used when neither ``mu``, ``passband`` nor
#: ``length`` is given.
DEFAULT_PASSBAND = 0.1


def passband_for(length: float, edge: float) -> float:
    """The Taubin pass band that keeps shape varying over more than ``length``.

    For a node chain of spacing ``edge``, a wave of length ``L`` is the umbrella
    operator's eigenvalue ``1 - cos(2 pi edge / L)``; waves shorter than ``length``
    lie above the pass band and are removed. Clipped to ``[1e-4, 0.5]``.
    """
    if length <= 0 or edge <= 0:
        raise ValueError(f"length and edge length must be positive, got {length}, {edge}")
    k = 1.0 - math.cos(2.0 * math.pi * min(edge / length, 0.5))
    return float(min(max(k, 1e-4), 0.5))


def taubin_mu(lam: float, passband: float) -> float:
    """The backward factor ``mu`` for ``lam`` and a pass band ``k_pb``:
    ``1/lam + 1/mu = k_pb``."""
    return lam / (passband * lam - 1.0)


def check_stable(lam: float, mu: float) -> None:
    """Refuse a ``(lam, mu)`` pair that amplifies the finest mesh mode.

    The umbrella operator's eigenvalues lie in ``[0, 2]``; the finest one (2) is
    the node-by-node checkerboard of a quad mesh. A Taubin pair scales it by
    ``(1 - 2 lam)(1 - 2 mu)``, and below -1 every pass makes it larger -- the
    mesh explodes (``lam = 0.9`` with the classic pass band does).
    """
    gain = (1.0 - 2.0 * lam) * (1.0 - 2.0 * mu)
    if gain < -1.0:
        raise ValueError(
            f"lam={lam:g}, mu={mu:g} is unstable: the finest mesh mode grows by "
            f"{abs(gain):.2f} per pass; use a smaller lam (0.5 is safe)")


# ---------------------------------------------------------------------------
# MeshSmoother
# ---------------------------------------------------------------------------

class MeshSmoother:
    """Taubin surface smoother for shell and solid mesh parts.

    Parameters
    ----------
    deck
        The in-memory model. Node coordinates are updated **in-place** by
        :meth:`run`.
    parts
        Part ids whose surfaces are to be smoothed (shell and/or solid).
    angle
        Feature angle in degrees.  ``None`` (the default) means: no crease detection
        on **shell** surfaces -- the whole part is smoothed, only its border is held,
        so nothing inside it can be pinned into a kink -- and :data:`SOLID_FEATURE_ANGLE`
        on **solid** surfaces, whose free surface is closed and would otherwise have
        nothing to hold its edges.  Give an angle to ask for crease preservation on
        both; see the module docstring for how a crease is told apart from mesh noise.
    seed_node
        If given, only the connected smooth region reachable from this node
        (via BFS through non-crease edges) is smoothed.
    verbose
        Print a short summary of each step to stdout.
    """

    def __init__(
        self,
        deck: Deck,
        parts: Sequence[int],
        *,
        angle: float | None = None,
        seed_node: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.deck = deck
        self.parts = [int(p) for p in parts]
        self.angle = None if angle is None else float(angle)
        self.seed_node = int(seed_node) if seed_node is not None else None
        self.verbose = verbose
        #: The :class:`~HBMToolbox.Tools.QualityReport` from the last ``run(check=True)``
        #: (``None`` until a checked run happens).
        self.quality_report = None
        #: What the last :meth:`run` was asked to smooth and did not, as
        #: :class:`~HBMToolbox.Tools.report.Skip` records -- a part made of beams
        #: or thick shells, a part the deck has no elements for.
        self.skipped: list = []
        self._topo: dict[str, _Topology | None] = {}
        #: The ``mu`` the last :meth:`run` used, per surface kind (``shell`` /
        #: ``solid``) -- derived per surface when ``length`` was given.
        self.last_mu: dict[str, float] = {}

    # -- logging ----------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _unsmoothable(self, parts) -> list:
        """A :class:`~HBMToolbox.Tools.report.Skip` per requested part left alone."""
        from ..DynaParser.keywords.element import _ElementKeyword
        from .report import Skip

        if not parts:
            return []
        wanted = set(parts)
        kinds: dict[int, set[str]] = {}
        for kw in self.deck.keywords:
            if isinstance(kw, _ElementKeyword) and len(kw.table) \
                    and "pid" in kw.table.columns:
                for pid in set(sorted_unique(kw.table.column("pid")).tolist()) & wanted:
                    kinds.setdefault(int(pid), set()).add(kw.kind)
        return [Skip(f"part {pid}",
                     f"only {', '.join(sorted(kinds[pid]))} elements, not smoothed"
                     if pid in kinds else "has no elements in the deck")
                for pid in parts]

    # -- coordinates ------------------------------------------------------------

    def _coordinates(self, nid: np.ndarray) -> np.ndarray:
        """The current ``(M, 3)`` coordinates of the surface nodes ``nid``."""
        ids, xyz = self.deck.geometry.node_coordinate_table()
        if not len(ids):
            raise ValueError("the deck has no *NODE to smooth")
        order = np.argsort(ids, kind="stable")
        ids, xyz = ids[order], xyz[order]
        # Checked, not trusted: an id the node table does not hold would otherwise
        # be given a neighbouring node's coordinates and smoothed as if it sat
        # there (or run off the end of the table).
        pos = np.clip(np.searchsorted(ids, nid), 0, len(ids) - 1)
        missing = ids[pos] != nid
        if missing.any():
            raise KeyError(
                f"{int(missing.sum())} surface node id(s) have no *NODE definition "
                f"(e.g. {int(np.asarray(nid)[missing][0])})")
        return xyz[pos]

    # -- face collection (once per part set) ------------------------------------

    def _shell_faces(self, part_set: set[int]) -> np.ndarray:
        """Shell element faces of *part_set*: ``(F, W)`` node ids, see :func:`_padded`."""
        wanted = np.array(sorted(part_set), dtype=np.int64)
        blocks = []
        for kw in self.deck.keywords:
            if not isinstance(kw, ElementShellKeyword):
                continue
            pid_col = np.asarray(kw.table.column("pid"), dtype=np.int64)
            rows = np.flatnonzero(in_sorted(pid_col, wanted))
            if len(rows):
                blocks.append(np.asarray(kw.rows_connectivity(rows), dtype=np.int64))
        width = max((b.shape[1] for b in blocks), default=0)
        if not width:
            return np.zeros((0, 3), dtype=np.int64)
        conn = np.concatenate([np.pad(b, ((0, 0), (0, width - b.shape[1])))
                               for b in blocks])
        # zeros out, the order kept; a triangle stored as a quad repeats its last node
        nonzero = conn != 0
        conn = np.take_along_axis(conn, np.argsort(~nonzero, axis=1, kind="stable"), axis=1)
        size = nonzero.sum(axis=1)
        cols = np.arange(width)
        for _ in range(width):
            last = conn[np.arange(len(conn)), np.maximum(size - 1, 0)]
            before = conn[np.arange(len(conn)), np.maximum(size - 2, 0)]
            trim = (size > 3) & (last == before)
            if not trim.any():
                break
            size = size - trim
        keep = size >= 3
        conn, size = conn[keep], size[keep]
        if not len(conn):
            return np.zeros((0, 3), dtype=np.int64)
        width = int(size.max())
        last = conn[np.arange(len(conn)), size - 1]
        return np.where(cols[None, :width] < size[:, None], conn[:, :width], last[:, None])

    def _solid_faces(self, part_set: set[int]) -> np.ndarray:
        """The free (single-owner) boundary faces of *part_set*'s solid elements.

        ``(F, W)`` node ids (see :func:`_padded`), in the order the elements give
        them; each face's nodes in the order they first appear in it.
        """
        wanted = np.array(sorted(part_set), dtype=np.int64)
        blocks = []
        for kw in self.deck.keywords:
            if not isinstance(kw, ElementSolidKeyword):
                continue
            pid_col = np.asarray(kw.table.column("pid"), dtype=np.int64)
            rows = np.flatnonzero(in_sorted(pid_col, wanted))
            if len(rows):
                blocks.append(solid_corners(kw.rows_connectivity(rows)))
        if not blocks:
            return np.zeros((0, 3), dtype=np.int64)
        conn = np.concatenate(blocks)
        # each element's distinct nodes, in the order they first appear
        first = conn != 0
        for j in range(1, 8):
            first[:, j] &= (conn[:, j:j + 1] != conn[:, :j]).all(axis=1)
        count = first.sum(axis=1)
        unique = np.take_along_axis(conn, np.argsort(~first, axis=1, kind="stable"), axis=1)
        unique, count = unique[count >= 1], count[count >= 1]
        # a hex (8) or pentahedron (6) is padded to 8 by its last node
        last = unique[np.arange(len(unique)), count - 1]
        padded = np.where(np.arange(8)[None, :] < count[:, None], unique, last[:, None])
        tet = count == 4
        faces, owner, slot = [], [], []
        for mask, defs in ((tet, _TET_FACES_A), (~tet, _HEX_FACES_A)):
            rows = np.flatnonzero(mask)
            if not len(rows):
                continue
            f = padded[rows][:, defs]                        # (n, k, w)
            f = np.pad(f, ((0, 0), (0, 0), (0, 4 - f.shape[2])), mode="edge")
            faces.append(f.reshape(-1, 4))
            owner.append(np.repeat(rows, len(defs)))
            slot.append(np.tile(np.arange(len(defs)), len(rows)))
        faces = np.concatenate(faces)
        order = np.lexsort((np.concatenate(slot), np.concatenate(owner)))
        faces = faces[order]
        # a face's distinct nodes in order; fewer than three is no face
        faces = _compact(faces)
        if not len(faces):
            return np.zeros((0, 3), dtype=np.int64)
        faces = faces[_once(_face_keys(faces))]
        if len(faces) and (faces[:, 3] == faces[:, 2]).all():
            faces = faces[:, :3]
        return faces

    def _topology(self, kind: str, part_set: set[int]) -> _Topology | None:
        """The cached surface topology of *part_set* (``kind`` is shell or solid)."""
        if kind not in self._topo:
            faces = (self._shell_faces(part_set) if kind == "shell"
                     else self._solid_faces(part_set))
            # drop faces whose nodes have no coordinates
            known = sorted_unique(self.deck.geometry.node_coordinate_table()[0])
            faces = faces[in_sorted(faces, known).all(axis=1)]
            self._topo[kind] = _build_topology(faces) if len(faces) else None
        return self._topo[kind]

    # -- crease classification --------------------------------------------------

    def _classify(
        self, topo: _Topology, coords: np.ndarray, angle_rad: float | None,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, list[int]]]:
        """Split the surface nodes into fixed / crease / free for a feature angle.

        ``angle_rad`` of ``None`` means no crease detection at all: only the border
        of the surface is held, everything inside it is free.

        Returns ``(fixed, in_patch, crease_neighbours)``: two ``(M,)`` boolean masks
        and, for every node that lies *on* a crease line, the two ring neighbours it
        may slide between.
        """
        border = topo.n_edge_faces != 2                  # free edge or non-manifold
        if angle_rad is None:
            steep = np.zeros(len(topo.edges), dtype=bool)
            crease_edges = np.zeros(0, dtype=np.int64)
        else:
            normals = _face_normals(coords, topo)
            f0, f1 = topo.edge_faces[:, 0], topo.edge_faces[:, 1]
            dot = np.einsum("ij,ij->i",
                            normals[f0], normals[np.where(border, f0, f1)])
            dihedral = np.arccos(np.clip(dot, -1.0, 1.0))
            steep = ~border & (dihedral > angle_rad)     # crease *candidates*
            # convex or concave: whether the second face bends away from the
            # first face's normal or towards it
            centre = coords[topo.face_idx].mean(axis=1)
            bend = np.einsum("ij,ij->i", normals[f0],
                             centre[np.where(border, f0, f1)] - centre[f0]) > 0

            # A crease is a line across the surface. A cluster of steep edges that
            # all radiate from one node is not a line but a spike -- the wrinkle we
            # were asked to remove -- so it must not pin anything (that is what
            # leaves kinks).
            crease_edges = self._crease_lines(topo, steep, bend)

        deg = np.zeros(len(topo.nid), dtype=np.int64)
        for a, b in topo.edges[crease_edges].tolist():
            deg[a] += 1
            deg[b] += 1

        fixed = np.zeros(len(topo.nid), dtype=bool)
        fixed[topo.edges[border].ravel()] = True        # mesh border: always fixed
        fixed |= deg == 1                               # end of a crease line: anchor
        fixed |= deg >= 3                               # crease corner
        fixed[topo.ring_deg == 0] = True

        # nodes *on* a crease line slide along it: smoothed over their 2 crease
        # neighbours only, so the crease stays sharp without stepping
        crease_nbrs: dict[int, list[int]] = defaultdict(list)
        for a, b in topo.edges[crease_edges].tolist():
            if deg[a] == 2 and not fixed[a]:
                crease_nbrs[a].append(b)
            if deg[b] == 2 and not fixed[b]:
                crease_nbrs[b].append(a)

        in_patch = self._patch(topo, steep | border)
        fixed |= ~in_patch
        return fixed, in_patch, crease_nbrs

    @staticmethod
    def _crease_lines(topo: _Topology, steep: np.ndarray,
                      bend: np.ndarray | None = None) -> np.ndarray:
        """Of the steep edges, keep only those forming a real crease *line*.

        A connected component of steep edges with fewer than two nodes on a line
        (carrying exactly two of its edges) -- a lone edge, the star of spokes
        around a spike, two neighbouring spikes -- is mesh noise, not a feature,
        and is dropped. A crease shorter than three edges is dropped with it.

        ``bend`` (True where the edge is concave) keeps convex and concave edges
        in separate clusters: a real crease bends one way along its length,
        while a node pushed up next to one pushed down makes a ridge beside a
        valley -- two stars, not a line.
        """
        idx = np.flatnonzero(steep)
        if not len(idx):
            return idx
        incident: dict[int, list[int]] = defaultdict(list)
        for ei in idx.tolist():
            a, b = topo.edges[ei].tolist()
            incident[a].append(ei)
            incident[b].append(ei)

        keep: list[int] = []
        seen: set[int] = set()
        for start in idx.tolist():
            if start in seen:
                continue
            component: list[int] = []
            queue = [start]
            seen.add(start)
            while queue:                                 # grow the steep-edge cluster
                ei = queue.pop()
                component.append(ei)
                for node in topo.edges[ei].tolist():
                    for ej in incident[node]:
                        if bend is not None and bend[ej] != bend[start]:
                            continue
                        if ej not in seen:
                            seen.add(ej)
                            queue.append(ej)
            # A line has nodes that carry exactly two of its edges. A star of
            # spokes around one spike has none, nor has a pair of neighbouring
            # spikes (two joined stars) -- both are noise.
            _, per_node = np.unique(topo.edges[component], return_counts=True)
            if int((per_node == 2).sum()) < 2:
                continue
            keep.extend(component)
        return np.array(sorted(keep), dtype=np.int64)

    def _patch(self, topo: _Topology, blocked: np.ndarray) -> np.ndarray:
        """``(M,)`` mask of the nodes reachable from the seed node, all if unseeded."""
        if self.seed_node is None:
            return np.ones(len(topo.nid), dtype=bool)

        pos = int(np.searchsorted(topo.nid, self.seed_node))
        if pos >= len(topo.nid) or topo.nid[pos] != self.seed_node:
            self._log(f"  WARNING: seed node {self.seed_node} is not on the surface of "
                      f"the specified parts — smoothing all of it")
            return np.ones(len(topo.nid), dtype=bool)

        # grow over the node ring, but never across a crease or border edge
        adjacency: dict[int, list[int]] = defaultdict(list)
        for a, b in topo.edges[~blocked].tolist():
            adjacency[a].append(b)
            adjacency[b].append(a)
        reached = np.zeros(len(topo.nid), dtype=bool)
        reached[pos] = True
        queue = [pos]
        while queue:
            i = queue.pop()
            for j in adjacency[i]:
                if not reached[j]:
                    reached[j] = True
                    queue.append(j)
        # the crease/border ring around the region is part of it, but stays fixed
        touching = reached[topo.edges].any(axis=1)
        reached[topo.edges[touching].ravel()] = True
        return reached

    # -- Taubin smoothing -------------------------------------------------------

    @staticmethod
    def _taubin(
        coords: np.ndarray,
        topo: _Topology,
        fixed: np.ndarray,
        crease_nbrs: dict[int, list[int]],
        iterations: int,
        lam: float,
        mu: float,
        monitor: Monitor | None = None,
        tangential: bool = False,
    ) -> int:
        """Apply *iterations* Taubin λ/μ passes to *coords* in place; return #moved.

        Vectorised: one padded neighbour table for the whole surface, so a relaxation
        pass is a handful of numpy ops rather than a per-node Python loop. With
        ``tangential`` each pass is a plain λ step with its normal component
        removed, and the nodes are put back onto the starting surface at the end.
        """
        free = ~fixed & (topo.ring_deg > 0)
        if not free.any():
            return 0

        nbr_idx = topo.ring_idx.copy()
        mask = topo.ring_mask.copy()
        for i, nbrs in crease_nbrs.items():              # slide along the crease
            if len(nbrs) != 2 or fixed[i]:
                continue
            nbr_idx[i] = 0
            mask[i] = 0.0
            nbr_idx[i, :2] = nbrs
            mask[i, :2, 0] = 1.0

        deg = mask[..., 0].sum(axis=1)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]

        def relax(factor: float) -> None:
            means = (coords[nbr_idx] * mask).sum(axis=1) * inv_deg
            coords[free] += factor * (means - coords)[free]

        def slide(factor: float) -> None:
            step = (coords[nbr_idx] * mask).sum(axis=1) * inv_deg - coords
            # a node on a crease line already moves along it only
            normals = _node_normals(coords, topo)
            normal = np.einsum("ij,ij->i", step, normals)
            on_crease = np.zeros(len(coords), dtype=bool)
            on_crease[[i for i, nb in crease_nbrs.items() if len(nb) == 2]] = True
            step -= np.where(on_crease[:, None], 0.0, normal[:, None] * normals)
            coords[free] += factor * step[free]

        start = coords.copy() if tangential else None
        for k in range(1, iterations + 1):
            if tangential:
                slide(lam)
            else:
                relax(lam)
                relax(mu)
            if monitor is not None and monitor(k, topo.nid, coords) is False:
                break                                    # the monitor has seen enough
        if tangential:
            MeshSmoother._reproject(coords, start, topo, free)
        return int(free.sum())

    @staticmethod
    def _reproject(coords: np.ndarray, start: np.ndarray, topo: _Topology,
                   free: np.ndarray) -> None:
        """Put the free nodes back onto the surface ``start`` describes."""
        from .closest_point import SurfaceLocator

        tris = []
        width = topo.face_idx.shape[1]
        for j in range(1, width - 1):                    # fan triangulation
            tri = topo.face_idx[:, [0, j, j + 1]]
            tri = tri[(tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 1])]
            tris.append(tri)
        triangles = np.concatenate(tris) if tris else np.zeros((0, 3), dtype=np.int64)
        if not len(triangles) or not free.any():
            return
        feet, _, _ = SurfaceLocator(start, triangles).nearest(coords[free])
        coords[free] = feet

    # -- one surface ------------------------------------------------------------

    def _smooth(self, kind: str, part_set: set[int], angle_rad: float | None,
                iterations: int, lam: float, mu: float | None,
                monitor: Monitor | None, apply: bool, *, passband: float | None = None,
                length: float | None = None, tangential: bool = False) -> int:
        topo = self._topology(kind, part_set)
        if topo is None:
            self._log(f"  no {kind} faces found")
            return 0

        coords = self._coordinates(topo.nid)
        if mu is None:
            if length is not None:
                passband = passband_for(length, mean_edge_length(coords, topo))
            mu = taubin_mu(lam, DEFAULT_PASSBAND if passband is None else passband)
        if not tangential:
            check_stable(lam, mu)
        self.last_mu[kind] = mu
        fixed, in_patch, crease_nbrs = self._classify(topo, coords, angle_rad)
        n_crease = sum(1 for i, nb in crease_nbrs.items()
                       if len(nb) == 2 and not fixed[i])
        creases = ("no feature angle" if angle_rad is None
                   else f"features ≥ {math.degrees(angle_rad):.0f}°: "
                        f"{n_crease} node(s) sliding on creases")
        self._log(f"  {kind} surface: {len(topo.face_idx)} faces, {len(topo.nid)} nodes "
                  f"({int(in_patch.sum())} in patch), {int(fixed.sum())} fixed, "
                  f"{creases}")

        n_free = self._taubin(coords, topo, fixed, crease_nbrs,
                              iterations, lam, mu, monitor, tangential)
        if n_free and apply:
            self.deck.geometry.overlay(topo.nid, coords)
        how = f"tangential, λ={lam:.3f}" if tangential else f"λ={lam:.3f}, μ={mu:.3f}"
        self._log(f"  moved {n_free} free node(s) over {iterations} iteration(s) ({how})")
        return n_free

    # -- what to smooth -----------------------------------------------------------

    def _targets(self, angle) -> list[tuple[str, set[int], float | None]]:
        """``(kind, parts, feature angle in radians)`` per surface kind to smooth.

        Sets :attr:`skipped` for the parts that are neither shell nor solid.
        """
        feature = self.angle if isinstance(angle, _Keep) else angle
        shell_rad = None if feature is None else math.radians(float(feature))
        # a solid's free surface is closed: with no crease at all, nothing holds the
        # body's own edges and it rounds them off (see SOLID_FEATURE_ANGLE)
        solid_rad = (math.radians(SOLID_FEATURE_ANGLE) if feature is None
                     else shell_rad)
        shell_parts: set[int] = set()
        solid_parts: set[int] = set()
        for kw in self.deck.keywords:
            if isinstance(kw, ElementShellKeyword):
                shell_parts.update(sorted_unique(kw.table.column("pid")).tolist())
            elif isinstance(kw, ElementSolidKeyword):
                solid_parts.update(sorted_unique(kw.table.column("pid")).tolist())
        target_shell = {p for p in self.parts if p in shell_parts}
        target_solid = {p for p in self.parts if p in solid_parts}
        unknown = [p for p in self.parts if p not in shell_parts and p not in solid_parts]
        self.skipped = self._unsmoothable(unknown)
        if unknown:
            self._log(f"  WARNING: parts {unknown} not found as shell or solid in the deck")
        return [(kind, parts, rad) for kind, parts, rad in
                (("shell", target_shell, shell_rad), ("solid", target_solid, solid_rad))
                if parts]

    def surfaces(self, angle=_KEEP):
        """Each surface to smooth, prepared: ``(kind, topology, coords, fixed, crease)``.

        ``coords`` are the current coordinates (a copy), ``fixed`` the nodes held,
        ``crease`` maps a node on a crease line to its two crease neighbours --
        what :meth:`run` works on, for a caller measuring the surface itself.
        """
        out = []
        for kind, part_set, rad in self._targets(angle):
            topo = self._topology(kind, part_set)
            if topo is None:
                continue
            coords = self._coordinates(topo.nid)
            fixed, _, crease = self._classify(topo, coords, rad)
            out.append((kind, topo, coords, fixed, crease))
        return out

    # -- spikes ---------------------------------------------------------------------

    def remove_spikes(self, threshold: float = 0.1, *, passes: int = 20,
                      angle: float | None | _Keep = _KEEP, apply: bool = True) -> int:
        """Put nodes that stand out of the surface back into it; return how many moved.

        Taubin smoothing keeps the volume, so a single node pushed out of the
        surface is not removed by it but spread into a shallow bump over its
        neighbours. This finds such nodes instead and moves only them.

        A node's *offset* is its distance from its ring's centroid along the
        surface normal. On a smooth surface, curved or not, neighbouring nodes
        have similar offsets; a spike's differs. A node is a spike when its
        offset differs from the median of its neighbours' by more than
        ``threshold`` times its mean ring edge length; it is moved along the
        normal until it matches that median -- which keeps the local curvature.
        Of neighbouring spikes only the strongest moves per round (they pull on
        each other's centroid), over up to ``passes`` rounds.

        Held nodes (the border, crease corners) and nodes on a crease line are
        left alone; give ``angle`` to keep sharp edges out of the search (they
        stand out of their ring too).
        """
        moved = 0
        for kind, part_set, rad in self._targets(angle):
            topo = self._topology(kind, part_set)
            if topo is None:
                continue
            coords = self._coordinates(topo.nid)
            touched = np.zeros(len(coords), dtype=bool)
            # Spikes side by side can look like a short crease line and hold each
            # other; once the others are gone that line is gone too, so the
            # creases are found again after every round.
            for _ in range(5):
                fixed, _, crease = self._classify(topo, coords, rad)
                before = coords.copy()
                if not self._despike(coords, topo, fixed, crease, threshold, passes):
                    break
                touched |= (coords != before).any(axis=1)
            n = int(touched.sum())
            self._log(f"  {kind} surface: {n} spike node(s) moved")
            if n and apply:
                self.deck.geometry.overlay(topo.nid, coords)
            moved += n
        return moved

    @staticmethod
    def _despike(coords, topo, fixed, crease, threshold: float, passes: int) -> int:
        on_crease = np.zeros(len(coords), dtype=bool)
        on_crease[[i for i, nb in crease.items() if len(nb) == 2]] = True
        candidate = ~fixed & ~on_crease & (topo.ring_deg > 0)
        mask = topo.ring_mask[..., 0] > 0
        deg = np.maximum(mask.sum(axis=1), 1)
        edge = (np.linalg.norm(coords[topo.ring_idx] - coords[:, None], axis=2)
                * mask).sum(axis=1) / deg
        # held and crease nodes owe their offset to the border or the fold, not to
        # the surface's own shape: they are no measure of it
        measure = mask & candidate[topo.ring_idx]
        order = np.arange(len(coords))
        moved = np.zeros(len(coords), dtype=bool)
        for _ in range(passes):
            normals = _node_normals(coords, topo)
            centroid = (coords[topo.ring_idx] * topo.ring_mask).sum(axis=1) / deg[:, None]
            offset = np.einsum("ij,ij->i", coords - centroid, normals)
            around = np.where(measure, offset[topo.ring_idx], np.nan)
            some = measure.any(axis=1)
            typical = np.zeros(len(coords))
            typical[some] = _row_median(around[some])
            excess = np.abs(offset - typical)
            flagged = candidate & some & (excess > threshold * edge)
            if not flagged.any():
                break
            # Only the strongest of neighbouring candidates moves in a pass: a
            # spike lifts its neighbours' offsets too, and two spikes side by
            # side each pull on the other's centroid -- moved together, they
            # overshoot. Ties go to the lower index.
            nb = topo.ring_idx
            rival = mask & flagged[nb]
            beats = (excess[:, None] > excess[nb]) | (
                (excess[:, None] == excess[nb]) & (order[:, None] < nb))
            spike = flagged & np.all(~rival | beats, axis=1)
            # the level to go back to is that of the neighbours that are not
            # spikes themselves -- a cluster of them would otherwise settle as a
            # bump, each matching the others
            calm = measure & ~flagged[topo.ring_idx]
            level = typical.copy()
            has = calm.any(axis=1)
            level[has] = _row_median(np.where(calm, offset[topo.ring_idx], np.nan)[has])
            coords[spike] -= (offset - level)[spike, None] * normals[spike]
            moved |= spike
        return int(moved.sum())

    # -- public API -------------------------------------------------------------

    def run(
        self,
        iterations: int = 20,
        lam: float = 0.5,
        mu: float | None = None,
        *,
        angle: float | None | _Keep = _KEEP,
        monitor: Monitor | None = None,
        apply: bool = True,
        check: bool = False,
        length: float | None = None,
        passband: float | None = None,
        tangential: bool = False,
    ) -> int:
        """Run Taubin smoothing and update node coordinates in the deck in-place.

        Parameters
        ----------
        iterations
            Number of Taubin λ/μ iteration pairs (default ``20``).
        lam
            Forward relaxation factor λ ∈ (0, 1) (default ``0.5``).
        mu
            Backward factor μ (must be negative and ``|μ| > λ``).  Defaults to
            ``-lam / (1 − k_pb·lam)`` for the pass band ``k_pb`` (see
            ``length`` / ``passband``; ``0.1`` when neither is given).
        angle
            Feature angle for this run, overriding the constructor's (degrees);
            ``None`` restores the default (no creases on shells,
            :data:`SOLID_FEATURE_ANGLE` on solids).  The cached connectivity is
            reused, so sweeping the angle is cheap.
        monitor
            Called as ``monitor(iteration, node_ids, coords)`` after every λ/μ pair,
            with the surface's node ids and their *current* coordinates.  A single
            run therefore reports the mesh at every iteration count on its way to
            the last -- so the best iteration count can be picked without rerunning
            the smoother once per candidate (see ``smoothMesh.py --optimize``).
            ``coords`` is the live working array: read it, do not modify it.
            Return ``False`` to stop iterating early (anything else continues).
        apply
            Write the smoothed coordinates back into the deck (default ``True``).
            ``False`` leaves the deck untouched, for a trial run that only reports
            through *monitor*.
        check
            After smoothing, run :class:`~HBMToolbox.Tools.MeshQuality` on the
            smoothed parts, store it in :attr:`quality_report` and print a warning
            if smoothing distorted any element (default ``False``).
        length
            Remove unevenness shorter than this (model length units), keep shape
            varying over longer distances: sets the pass band from it and each
            surface's mean edge length (:func:`passband_for`). Two or three edge
            lengths remove single-node spikes; more removes longer kinks.
        passband
            The pass band ``k_pb`` directly, instead of ``length``.
        tangential
            Move the nodes only within the surface and put them back onto it at
            the end: evens out distorted elements without changing the shape. A
            plain λ step per pass (``mu``, ``length`` and ``passband`` are unused).

        Returns
        -------
        int
            Total number of nodes that were smoothed (free, not fixed).

        Raises
        ------
        ValueError
            If *lam* or the derived/provided *mu* are out of valid range, or
            if the deck has no nodes.
        """
        if not (0.0 < lam < 1.0):
            raise ValueError(f"lam must be in (0, 1), got {lam}")
        if mu is not None and (length is not None or passband is not None):
            raise ValueError("give mu, or length / passband to derive it -- not both")
        if length is not None and passband is not None:
            raise ValueError("give length or passband, not both")
        if passband is not None and not 0.0 < passband < 1.0 / lam:
            raise ValueError(f"passband must be in (0, 1/lam), got {passband}")
        if mu is not None and mu >= 0.0:
            raise ValueError(f"mu must be negative, got {mu}")
        n_moved = 0
        for kind, part_set, rad in self._targets(angle):
            self._log(f"smoothing {len(part_set)} {kind} part(s): {sorted(part_set)}")
            n_moved += self._smooth(kind, part_set, rad, iterations, lam, mu, monitor,
                                    apply, passband=passband, length=length,
                                    tangential=tangential)

        if check:
            from .quality import MeshQuality
            self.quality_report = MeshQuality(self.deck, parts=self.parts).run()
            self.quality_report.warn()

        return n_moved
