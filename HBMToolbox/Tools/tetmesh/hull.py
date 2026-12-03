"""The shell hull of a body: read it from a deck, diagnose it, prepare it.

A tetrahedral mesher fills a volume whose skin is given by shell parts. Before
anything is filled the skin has to be a closed, consistently wound surface made
of triangles, and a skin that is not (a hole, a face twice, three faces on one
edge, a face pushed through the far wall) must be reported in terms the user
can find again: the shell and node ids of the deck. This module does that, in
three steps that are useful without a mesher too (checking a skin or organ
hull):

* :func:`read_hull` -- the connectivity of the chosen shell parts as arrays,
  with the node, shell and part ids carried along. A triangle written as a
  degenerate quad (``N3 == N4``, or ``N4 == 0``) is recognised, not
  mistaken for a quad.
* :func:`diagnose` -- everything that makes a hull unfit: missing nodes,
  degenerate and duplicate faces, open and non-manifold edges, non-manifold
  vertices, several separate shells, surfaces that cannot be wound
  consistently, and self-intersections.
* :func:`prepare` -- triangles only (each quad split along the diagonal that
  gives the larger smallest angle), wound consistently along shared edges and
  pointing outward, every triangle remembering the shell it came from.

Everything is array work: edges are found by sorting their keys, the orientation
is propagated over the triangle adjacency graph with scipy's breadth-first
search, and the self-intersection search asks a k-d tree for the triangles whose
bounding boxes meet instead of looking at every pair. Geometry is evaluated on
coordinates centred on the hull and scaled to unit size, so a hull of 1e-3 length
moved by 1e6 is judged like the same hull at the origin. scipy is imported when
a function needs it, as elsewhere in :mod:`HBMToolbox.Tools`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..._arrays import sorted_unique

__all__ = ["Finding", "Hull", "HullError", "HullReport", "PreparedHull",
           "diagnose", "prepare", "read_hull"]

#: Relative size below which a length, an area or a volume counts as zero. The
#: coordinates are unit-scaled, so this is the number of digits of a double that
#: the tests trust: rounding in the stored coordinates is far above 1e-12 but a
#: genuine flaw of a model is far above 1e-9.
_EPS = 1e-9

#: A quad whose two triangles on either diagonal differ in normal by more than
#: this (degrees) is reported as warped by :func:`prepare` -- the value
#: :mod:`HBMToolbox.Tools.quality` uses for its warpage check.
WARP_LIMIT = 20.0


# --------------------------------------------------------------------------
# result types
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    """One problem of a hull, with the ids that lead to it in the deck.

    ``kind`` is a short name (``"open_edges"``, ``"non_manifold_edges"``,
    ``"self_intersections"`` ...), ``message`` says it in a sentence, and
    ``shell_ids`` / ``node_ids`` are the original ``*ELEMENT_SHELL`` and
    ``*NODE`` ids a viewer can mark. Both are sorted and free of duplicates.
    """

    kind: str
    message: str
    shell_ids: tuple[int, ...] = ()
    node_ids: tuple[int, ...] = ()


@dataclass
class HullReport:
    """The findings of :func:`diagnose`; ``ok`` when there is none."""

    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> list[Finding]:
        """The findings of one kind (possibly none)."""
        return [f for f in self.findings if f.kind == kind]

    def kinds(self) -> set[str]:
        return {f.kind for f in self.findings}

    def text(self) -> str:
        """The report as lines of text: one line per finding, the first ids named."""
        if self.ok:
            return "hull ok"
        lines = []
        for f in self.findings:
            line = f"{f.kind}: {f.message}"
            if f.shell_ids:
                line += f" [shells {_short(f.shell_ids)}]"
            if f.node_ids:
                line += f" [nodes {_short(f.node_ids)}]"
            lines.append(line)
        return "\n".join(lines)


class HullError(ValueError):
    """The hull cannot be prepared; ``report`` says why."""

    def __init__(self, report: HullReport):
        super().__init__("hull cannot be prepared:\n" + report.text())
        self.report = report


@dataclass
class Hull:
    """The shell connectivity of some parts, as arrays.

    ``node_ids`` are the distinct node ids the shells use (sorted); ``points``
    their coordinates, NaN for a node the deck does not have. ``faces`` has one
    row per shell element with four *indices into* ``node_ids``; a triangle
    repeats its third index in the fourth column (:attr:`is_tri`). ``shell_ids``
    and ``part_ids`` hold each element's own ids.
    """

    node_ids: np.ndarray
    points: np.ndarray
    faces: np.ndarray
    shell_ids: np.ndarray
    part_ids: np.ndarray

    @property
    def is_tri(self) -> np.ndarray:
        """Which faces are triangles."""
        return self.faces[:, 2] == self.faces[:, 3]

    def __len__(self) -> int:
        return len(self.faces)


@dataclass
class PreparedHull:
    """A hull as outward-wound triangles, ready to be filled.

    ``triangles`` holds node ids, ``tri_index`` the same as indices into
    ``node_ids`` / ``points`` (the coordinates exactly as in the deck).
    ``shell_ids`` and ``part_ids`` say which shell element each triangle came
    from (two per split quad). ``labels`` numbers the separate closed shells and
    ``volumes`` holds the enclosed volume of each; ``volume`` is their sum.
    ``diagonals`` has one row ``(shell id, node id, node id)`` per quad, naming
    the diagonal it was split along, ``reoriented_shell_ids`` the shells whose
    winding was reversed, and ``warnings`` the strongly warped quads.
    """

    node_ids: np.ndarray
    points: np.ndarray
    triangles: np.ndarray
    tri_index: np.ndarray
    shell_ids: np.ndarray
    part_ids: np.ndarray
    labels: np.ndarray
    volumes: np.ndarray
    volume: float
    diagonals: np.ndarray
    reoriented_shell_ids: tuple[int, ...]
    warnings: list[Finding]

    def __len__(self) -> int:
        return len(self.triangles)

    def triangle_points(self) -> np.ndarray:
        """``(T, 3, 3)`` coordinates of the triangles' corners."""
        return self.points[self.tri_index]


def _short(ids, limit: int = 8) -> str:
    ids = list(ids)
    text = ", ".join(str(i) for i in ids[:limit])
    return text + (f", ... ({len(ids)} in all)" if len(ids) > limit else "")


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def read_hull(deck, part_ids) -> Hull:
    """Read the shell elements of ``part_ids`` from ``deck`` as one :class:`Hull`.

    The parts are taken together, since one body's skin often is several parts
    (a skin and its lid). Rows are gathered per element block through the
    deck's part index, so only the chosen parts' elements are touched. A
    triangle is stored in LS-DYNA as a quad with its last node repeated, or with
    a zero fourth node; both come out here as a triangle (``N3 == N4``).
    Nodes the deck does not define get NaN coordinates and are reported by
    :func:`diagnose`.
    """
    from ...DynaParser.keywords.element import ElementShellKeyword

    if isinstance(part_ids, (int, np.integer)):
        part_ids = [part_ids]
    wanted = list(dict.fromkeys(int(p) for p in part_ids))
    index = deck.graph._part_rows
    conn, eids, pids = [], [], []
    for pid in wanted:
        for kw, rows in index.get(pid, ()):
            if not isinstance(kw, ElementShellKeyword):
                continue
            conn.append(np.asarray(kw.rows_connectivity(rows)[:, :4], dtype=np.int64))
            eids.append(np.asarray(kw.ids)[rows].astype(np.int64))
            pids.append(np.full(len(rows), pid, dtype=np.int64))
    if not conn:
        raise ValueError(f"parts {wanted} have no shell elements")
    conn = np.concatenate(conn)
    eids = np.concatenate(eids)
    pids = np.concatenate(pids)
    if conn.shape[1] < 4:                     # a narrower block: pad as a triangle
        conn = np.column_stack([conn] + [conn[:, -1]] * (4 - conn.shape[1]))
    conn[conn[:, 3] == 0, 3] = conn[conn[:, 3] == 0, 2]
    node_ids = sorted_unique(conn.ravel())
    points, _found = deck.geometry.coordinates_of(node_ids, missing="mask")
    faces = np.searchsorted(node_ids, conn)
    return Hull(node_ids=node_ids, points=points, faces=faces,
                shell_ids=eids, part_ids=pids)


# --------------------------------------------------------------------------
# geometry helpers (arrays of triangles, unit-scaled coordinates)
# --------------------------------------------------------------------------

def _dot(a, b):
    return np.einsum("...j,...j->...", a, b)


def _norm(a):
    return np.sqrt(_dot(a, a))


def _angles(a, b, c):
    """The three angles of triangles ``(a, b, c)`` (shape ``(n, 3)``), radians."""
    out = []
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = q - p, r - p
        out.append(np.arctan2(_norm(np.cross(u, v)), _dot(u, v)))
    return np.stack(out, axis=-1)


def _collinear(x):
    """Which triangles ``x`` (``(n, 3, 3)``) have collinear corners (or two equal)."""
    e1, e2, e3 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 1], x[:, 0] - x[:, 2]
    longest = np.maximum(np.maximum(_norm(e1), _norm(e2)), _norm(e3))
    return _norm(np.cross(e1, -e3)) <= _EPS * longest ** 2


def _triangulate(pn, ids, faces, is_tri):
    """Split ``faces`` into triangles; for quads pick the better diagonal.

    A quad ``(a, b, c, d)`` is split along ``a-c`` into ``(a, b, c)`` and
    ``(a, c, d)`` or along ``b-d`` into ``(a, b, d)`` and ``(b, c, d)``. A split
    is *valid* when both triangles point the same way as the quad as a whole (a
    non-convex quad has one valid diagonal at most); among the valid ones the
    split whose smallest angle is larger wins, so slivers are avoided. When the
    two are equal (a square, a symmetric kite) the diagonal whose end nodes have
    the smaller ids wins, so the result does not depend on the order the quad
    is written in. Returns the triangles, the face each belongs to, and for
    every quad: its face, whether the ``b-d`` diagonal was taken, and its warp.
    """
    nf = len(faces)
    quad = np.flatnonzero(~is_tri)
    tri1 = faces[:, :3].copy()
    owner = np.arange(nf)
    q = faces[quad]
    a, b, c, d = (pn[q[:, k]] for k in range(4))
    with np.errstate(invalid="ignore"):
        big = np.cross(c - a, d - b)                      # the quad's area vector
        n_a1, n_a2 = np.cross(b - a, c - a), np.cross(c - a, d - a)
        n_b1, n_b2 = np.cross(b - a, d - a), np.cross(c - b, d - b)
        valid_a = (_dot(n_a1, big) > 0) & (_dot(n_a2, big) > 0)
        valid_b = (_dot(n_b1, big) > 0) & (_dot(n_b2, big) > 0)
        score_a = np.minimum(_angles(a, b, c).min(1), _angles(a, c, d).min(1))
        score_b = np.minimum(_angles(a, b, d).min(1), _angles(b, c, d).min(1))
        score_a = np.where(valid_a, score_a, -1.0)
        score_b = np.where(valid_b, score_b, -1.0)
        tie = np.abs(score_a - score_b) <= 1e-12
        qid = ids[q]
        diag_a = np.sort(qid[:, [0, 2]], axis=1)
        diag_b = np.sort(qid[:, [1, 3]], axis=1)
        b_smaller = (diag_b[:, 0] < diag_a[:, 0]) | (
            (diag_b[:, 0] == diag_a[:, 0]) & (diag_b[:, 1] < diag_a[:, 1]))
        take_b = np.where(tie, b_smaller, score_b > score_a)

        def twist(n1, n2):
            cos = _dot(n1, n2) / np.maximum(_norm(n1) * _norm(n2), 1e-300)
            return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

        warp = np.maximum(twist(n_a1, n_a2), twist(n_b1, n_b2))
    tri2 = np.empty((len(quad), 3), dtype=faces.dtype)
    first = np.where(take_b[:, None], q[:, [0, 1, 3]], q[:, [0, 1, 2]])
    second = np.where(take_b[:, None], q[:, [1, 2, 3]], q[:, [0, 2, 3]])
    tri1[quad] = first
    tri2[:] = second
    tri = np.concatenate([tri1, tri2])
    owner = np.concatenate([owner, quad])
    order = np.argsort(owner, kind="stable")
    return tri[order], owner[order], quad, take_b, warp


# --------------------------------------------------------------------------
# edge bookkeeping
# --------------------------------------------------------------------------

@dataclass
class _Topology:
    """Edge groups of a triangle list: who shares which edge, in which direction."""

    open_tri: np.ndarray        # triangles owning an open edge
    open_nodes: np.ndarray      # node indices at the ends of open edges
    nm_tri: np.ndarray          # triangles on edges with more than two faces
    nm_nodes: np.ndarray
    n_open: int
    n_nonmanifold: int
    pair_a: np.ndarray          # the two triangles of every two-face edge
    pair_b: np.ndarray
    parity: np.ndarray          # 1 where they traverse the edge the same way
    link_a: np.ndarray          # triangle adjacency incl. chains on >2-face edges
    link_b: np.ndarray
    vertex_bad: np.ndarray      # node indices whose face fan is not connected
    vertex_tri: np.ndarray


def _topology(tri, n_nodes) -> _Topology:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    t = len(tri)
    u = tri
    v = np.roll(tri, -1, axis=1)
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    key = (lo.astype(np.int64) * n_nodes + hi).ravel()
    forward = (u < v).ravel()
    order = np.argsort(key, kind="stable")
    ks = key[order]
    new = np.ones(len(ks), dtype=bool)
    new[1:] = ks[1:] != ks[:-1]
    start = np.flatnonzero(new)
    count = np.diff(np.append(start, len(ks)))
    ent_tri = order // 3

    one = start[count == 1]
    many = count > 2
    nm_entries = np.repeat(start[many], count[many]) + _ranges(count[many])
    open_e = order[one]
    open_nodes = np.concatenate([lo.ravel()[open_e], hi.ravel()[open_e]])
    nm_e = order[nm_entries]
    nm_nodes = np.concatenate([lo.ravel()[nm_e], hi.ravel()[nm_e]])

    two = start[count == 2]
    pair_a, pair_b = ent_tri[two], ent_tri[two + 1]
    parity = (forward[order[two]] == forward[order[two + 1]]).astype(np.int8)

    same = ~new[1:]                              # entry k+1 in the group of entry k
    k = np.flatnonzero(same)
    link_a, link_b = ent_tri[k], ent_tri[k + 1]

    # Vertex fans. An "incidence" is a (triangle, corner) pair; two incidences at
    # one vertex are joined when their triangles share an edge through it. A
    # vertex whose incidences fall into several groups is pinched.
    slot = order % 3
    # incidence of the smaller/larger end of each edge entry within its triangle
    inc_lo = ent_tri * 3 + np.where(forward[order], slot, (slot + 1) % 3)
    inc_hi = ent_tri * 3 + np.where(forward[order], (slot + 1) % 3, slot)
    ja = np.concatenate([inc_lo[k], inc_hi[k]])
    jb = np.concatenate([inc_lo[k + 1], inc_hi[k + 1]])
    g = coo_matrix((np.ones(len(ja), dtype=np.int8), (ja, jb)), shape=(3 * t, 3 * t))
    ncomp, lab = connected_components(g, directed=False)
    vert = tri.ravel().astype(np.int64)
    distinct = sorted_unique(vert * ncomp + lab)
    per_vertex = np.bincount(distinct // ncomp, minlength=n_nodes)
    bad = np.flatnonzero(per_vertex > 1)
    on_bad = np.isin(vert, bad)
    return _Topology(
        open_tri=ent_tri[one],
        open_nodes=sorted_unique(open_nodes) if len(open_nodes) else open_nodes,
        nm_tri=ent_tri[nm_entries],
        nm_nodes=sorted_unique(nm_nodes) if len(nm_nodes) else nm_nodes,
        n_open=len(one), n_nonmanifold=int(many.sum()),
        pair_a=pair_a, pair_b=pair_b, parity=parity,
        link_a=link_a, link_b=link_b,
        vertex_bad=bad, vertex_tri=np.flatnonzero(on_bad) // 3)


def _ranges(counts):
    """``[0..c0-1, 0..c1-1, ...]`` for an array of counts."""
    if not len(counts):
        return np.empty(0, dtype=np.int64)
    total = int(counts.sum())
    starts = np.cumsum(counts) - counts
    return np.arange(total) - np.repeat(starts, counts)


def _orientation(topo: _Topology, t: int):
    """Which triangles to flip so that shared edges are traversed oppositely.

    The two-face edges form a graph on the triangles; each edge says whether its
    two triangles already agree (``parity`` 0) or not (1). Walking a spanning
    tree of every connected piece from a root assigns each triangle the flip that
    makes it agree with its parent. An edge that still disagrees afterwards lies
    on a loop that cannot be wound consistently (a Moebius strip): those are
    returned too. Also returns the connected piece of every triangle.
    """
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    a, b, par = topo.pair_a, topo.pair_b, topo.parity
    if len(a):
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo.astype(np.int64) * t + hi
        srt = np.argsort(key, kind="stable")             # one edge per triangle pair
        first = srt[np.r_[True, key[srt][1:] != key[srt][:-1]]]
        ga, gb, gp = a[first], b[first], par[first]
    else:
        ga = gb = np.empty(0, dtype=np.int64)
        gp = np.empty(0, dtype=np.int8)
    rows = np.concatenate([ga, gb])
    cols = np.concatenate([gb, ga])
    data = np.concatenate([gp, gp]).astype(np.int8) + 1
    graph = csr_matrix(coo_matrix((data, (rows, cols)), shape=(t, t)))
    ncomp, comp = connected_components(graph, directed=False)
    flip = np.zeros(t, dtype=bool)
    if ncomp:
        by = np.argsort(comp, kind="stable")
        first_of = by[np.flatnonzero(np.r_[True, np.diff(comp[by]) != 0])]
        for root in first_of.tolist():
            seq, pred = breadth_first_order(graph, root, directed=False,
                                            return_predecessors=True)
            if len(seq) == 1:
                continue
            child = seq[1:]
            p = pred[child]
            parent_par = np.asarray(graph[p, child]).ravel() - 1
            state = {int(root): False}
            for node, pr, pp in zip(child.tolist(), p.tolist(), parent_par.tolist(),
                                    strict=True):
                state[node] = state[pr] ^ bool(pp)
            keys = np.fromiter(state.keys(), dtype=np.int64, count=len(state))
            vals = np.fromiter(state.values(), dtype=bool, count=len(state))
            flip[keys] = vals
    bad = (flip[a] ^ flip[b]) != par.astype(bool)
    return flip, bad, comp, ncomp


# --------------------------------------------------------------------------
# self-intersections
# --------------------------------------------------------------------------

def _proj(x, axes):
    """Drop, per row, the coordinate axis not in ``axes`` (``(m, 2)``)."""
    idx = axes.reshape((axes.shape[0],) + (1,) * (x.ndim - 2) + (2,))
    return np.take_along_axis(x, np.broadcast_to(idx, x.shape[:-1] + (2,)), axis=-1)


def _drop_axes(normal):
    """The two coordinate axes kept when projecting along the dominant normal axis."""
    k = np.argmax(np.abs(normal), axis=-1)
    return np.stack([(k + 1) % 3, (k + 2) % 3], axis=-1)


def _orient2(a, b, c):
    ab, ac = b - a, c - a
    return ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0]


def _seg_seg_2d(p, q, r, s, eps2, eps1):
    o1, o2 = _orient2(p, q, r), _orient2(p, q, s)
    o3, o4 = _orient2(r, s, p), _orient2(r, s, q)
    s1 = ~(((o1 > eps2) & (o2 > eps2)) | ((o1 < -eps2) & (o2 < -eps2)))
    s2 = ~(((o3 > eps2) & (o4 > eps2)) | ((o3 < -eps2) & (o4 < -eps2)))
    lo1, hi1 = np.minimum(p, q), np.maximum(p, q)
    lo2, hi2 = np.minimum(r, s), np.maximum(r, s)
    box = (np.maximum(lo1, lo2) <= np.minimum(hi1, hi2) + eps1[:, None]).all(-1)
    return s1 & s2 & box


def _pt_in_tri_2d(p, a, b, c, eps2):
    o1, o2, o3 = _orient2(a, b, p), _orient2(b, c, p), _orient2(c, a, p)
    pos = (o1 > eps2) | (o2 > eps2) | (o3 > eps2)
    neg = (o1 < -eps2) | (o2 < -eps2) | (o3 < -eps2)
    return ~(pos & neg)


def _seg_tri_2d(p, q, tri, eps2, eps1):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    hit = _pt_in_tri_2d(p, a, b, c, eps2) | _pt_in_tri_2d(q, a, b, c, eps2)
    for r, s in ((a, b), (b, c), (c, a)):
        hit |= _seg_seg_2d(p, q, r, s, eps2, eps1)
    return hit


def _tri_tri_2d(ta, tb, eps2, eps1):
    hit = _pt_in_tri_2d(ta[:, 0], tb[:, 0], tb[:, 1], tb[:, 2], eps2)
    hit |= _pt_in_tri_2d(tb[:, 0], ta[:, 0], ta[:, 1], ta[:, 2], eps2)
    for i in range(3):
        hit |= _seg_tri_2d(ta[:, i], ta[:, (i + 1) % 3], tb, eps2, eps1)
    return hit


def _seg_tri_3d(p, q, tri, axes, eps_len, eps_area, eps_vol):
    """Does segment ``p-q`` meet the closed triangle ``tri`` (``(m, 3, 3)``)?"""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    sp, sq = _dot(n, p - a), _dot(n, q - a)
    ok = ~(((sp > eps_vol) & (sq > eps_vol)) | ((sp < -eps_vol) & (sq < -eps_vol)))
    e = q - p
    w = [_dot(e, np.cross(x - p, y - p)) for x, y in ((a, b), (b, c), (c, a))]
    pos = (w[0] > eps_vol) | (w[1] > eps_vol) | (w[2] > eps_vol)
    neg = (w[0] < -eps_vol) | (w[1] < -eps_vol) | (w[2] < -eps_vol)
    hit = ok & ~(pos & neg)
    flat = (np.abs(sp) <= eps_vol) & (np.abs(sq) <= eps_vol)     # segment in the plane
    if flat.any():
        f = flat
        ax = axes[f]
        hit[f] = _seg_tri_2d(_proj(p[f], ax), _proj(q[f], ax), _proj(tri[f], ax),
                             eps_area[f], eps_len[f])
    return hit


def _wedge_overlap(u1, u2, w1, w2, eps):
    """Do the planar wedges (u1, u2) and (w1, w2) from one apex overlap in area?"""
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-300)

    u1, u2, w1, w2 = unit(u1), unit(u2), unit(w1), unit(w2)
    swap = _orient2(np.zeros_like(u1), u1, u2) < 0
    u1, u2 = np.where(swap[:, None], u2, u1), np.where(swap[:, None], u1, u2)
    swap = _orient2(np.zeros_like(w1), w1, w2) < 0
    w1, w2 = np.where(swap[:, None], w2, w1), np.where(swap[:, None], w1, w2)

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def inside(x, r1, r2):
        return (cross(r1, x) > eps) & (cross(x, r2) > eps)

    hit = (inside(u1, w1, w2) | inside(u2, w1, w2) | inside(w1, u1, u2)
           | inside(w2, u1, u2))
    return hit | inside(unit(u1 + u2), w1, w2)


def _test_pairs(P, tri, ia, ib):
    """Exact tests of triangle pairs (indices ``ia``, ``ib``); the improper hits.

    "Improper" means the triangles meet other than in the vertices or the edge
    they are meant to share: a pair sharing nothing must not touch at all, a pair
    sharing one vertex must not meet anywhere else (nor overlap in their common
    plane), a pair sharing an edge must not be folded onto each other. A pair
    sharing all three vertices is a duplicate face and left to that check.
    """
    A, B = tri[ia], tri[ib]
    eq = A[:, :, None] == B[:, None, :]
    sh_a, sh_b = eq.any(2), eq.any(1)
    s = sh_a.sum(1)
    pa = np.argsort(~sh_a, axis=1, kind="stable")
    pb = np.argsort(~sh_b, axis=1, kind="stable")
    XA = P[np.take_along_axis(A, pa, 1)]
    XB = P[np.take_along_axis(B, pb, 1)]
    edges = np.stack([_norm(XA[:, 1] - XA[:, 0]), _norm(XA[:, 2] - XA[:, 1]),
                      _norm(XA[:, 0] - XA[:, 2]), _norm(XB[:, 1] - XB[:, 0]),
                      _norm(XB[:, 2] - XB[:, 1]), _norm(XB[:, 0] - XB[:, 2])], axis=1)
    size = edges.max(1)
    eps_len, eps_area, eps_vol = _EPS * size, _EPS * size ** 2, _EPS * size ** 3
    nA = np.cross(XA[:, 1] - XA[:, 0], XA[:, 2] - XA[:, 0])
    nB = np.cross(XB[:, 1] - XB[:, 0], XB[:, 2] - XB[:, 0])
    uA = nA / np.maximum(_norm(nA), 1e-300)[:, None]
    uB = nB / np.maximum(_norm(nB), 1e-300)[:, None]
    dB = _dot(uA[:, None, :], XB - XA[:, :1])             # B's corners above plane A
    dA = _dot(uB[:, None, :], XA - XB[:, :1])
    free = np.arange(3)[None, :] >= s[:, None]            # corners not shared
    sep_b = ((dB > eps_len[:, None]) | ~free).all(1) | ((dB < -eps_len[:, None]) | ~free).all(1)
    sep_a = ((dA > eps_len[:, None]) | ~free).all(1) | ((dA < -eps_len[:, None]) | ~free).all(1)
    live = ~(sep_a | sep_b) & (s < 3)
    hit = np.zeros(len(ia), dtype=bool)

    flat_b = (np.abs(dB) <= eps_len[:, None]) | ~free
    for share in (0, 1, 2):
        m = live & (s == share)
        if not m.any():
            continue
        coplanar = flat_b[m].all(1)
        idx = np.flatnonzero(m)
        if share == 2:
            e = XA[idx, 1] - XA[idx, 0]
            side_a = _dot(np.cross(e, XA[idx, 2] - XA[idx, 0]), uA[idx])
            side_b = _dot(np.cross(e, XB[idx, 2] - XA[idx, 0]), uA[idx])
            hit[idx] = coplanar & (side_a * side_b > 0)
            continue
        axes = _drop_axes(nA[idx])
        res = np.zeros(len(idx), dtype=bool)
        cp = np.flatnonzero(coplanar)
        nc = np.flatnonzero(~coplanar)
        if len(cp):
            j = idx[cp]
            ax = axes[cp]
            if share == 0:
                res[cp] = _tri_tri_2d(_proj(XA[j], ax), _proj(XB[j], ax),
                                      eps_area[j], eps_len[j])
            else:
                apex = _proj(XA[j, 0], ax)
                res[cp] = _wedge_overlap(_proj(XA[j, 1], ax) - apex, _proj(XA[j, 2], ax) - apex,
                                         _proj(XB[j, 1], ax) - apex, _proj(XB[j, 2], ax) - apex,
                                         _EPS)
        if len(nc):
            j = idx[nc]
            ax = axes[nc]
            args = (eps_len[j], eps_area[j], eps_vol[j])
            if share == 0:
                edge_pairs_a = [(0, 1), (1, 2), (2, 0)]
            else:
                edge_pairs_a = [(1, 2)]
            r = np.zeros(len(j), dtype=bool)
            for x, y in edge_pairs_a:                     # A's edges against B
                r |= _seg_tri_3d(XA[j, x], XA[j, y], XB[j], _drop_axes(nB[j]), *args)
            for x, y in edge_pairs_a:                     # B's edges against A
                r |= _seg_tri_3d(XB[j, x], XB[j, y], XA[j], ax, *args)
            res[nc] = r
        hit[idx] = res
    return hit


def _self_intersections(P, tri, eligible):
    """Pairs of triangles (indices into ``tri``) that intersect improperly.

    Candidates come from a k-d tree over the triangles' box centres, one tree
    per size class (a class holds boxes within a factor of two of each other),
    so a few big triangles do not widen every search: a triangle asks the
    trees of its own and the larger classes for centres within its half-size
    plus the class's largest half-size, a superset of the overlapping boxes that
    an exact box test then narrows.
    """
    from scipy.spatial import cKDTree

    idx = np.flatnonzero(eligible)
    if len(idx) < 2:
        return np.empty((0, 2), dtype=np.int64)
    X = P[tri[idx]]
    lo, hi = X.min(1), X.max(1)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    hm = np.maximum(h.max(1), 1e-12)
    cls = np.floor(np.log2(hm / hm.min())).astype(np.int64)
    levels = sorted_unique(cls)
    members = [np.flatnonzero(cls == lv) for lv in levels]
    trees = [cKDTree(c[m]) for m in members]
    tol = 1e-12
    out = []
    for ci, mc in enumerate(members):
        for di in range(ci, len(members)):
            md = members[di]
            hmax = hm[md].max()
            near = trees[di].query_ball_point(c[mc], r=hm[mc] + hmax + tol, p=np.inf)
            counts = np.fromiter((len(x) for x in near), dtype=np.int64, count=len(near))
            if not counts.sum():
                continue
            j = md[np.fromiter((v for x in near for v in x), dtype=np.int64,
                               count=int(counts.sum()))]
            i = np.repeat(mc, counts)
            keep = i < j if di == ci else np.ones(len(i), dtype=bool)
            i, j = i[keep], j[keep]
            box = (np.abs(c[i] - c[j]) <= h[i] + h[j] + tol).all(1)
            out.append(np.stack([i[box], j[box]], axis=1))
    if not out:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.concatenate(out)
    found = []
    for s0 in range(0, len(pairs), 200_000):
        chunk = pairs[s0:s0 + 200_000]
        hit = _test_pairs(P, tri, idx[chunk[:, 0]], idx[chunk[:, 1]])
        found.append(chunk[hit])
    found = np.concatenate(found) if found else np.empty((0, 2), dtype=np.int64)
    return idx[found]


# --------------------------------------------------------------------------
# analysis shared by diagnose and prepare
# --------------------------------------------------------------------------

@dataclass
class _Work:
    hull: Hull
    centred: np.ndarray            # coordinates minus the centre, original scale
    unit: np.ndarray               # the same, divided by the hull's size
    missing_node: np.ndarray
    face_missing: np.ndarray
    repeated: np.ndarray
    collinear: np.ndarray
    dup_groups: list[np.ndarray]
    used: np.ndarray               # faces that enter the topology
    tri: np.ndarray
    tri_face: np.ndarray           # index into hull faces
    quad_face: np.ndarray
    take_b: np.ndarray
    warp: np.ndarray
    topo: _Topology | None = None


def _analyse(hull: Hull) -> _Work:
    faces = hull.faces
    nf = len(faces)
    is_tri = hull.is_tri
    finite = np.isfinite(hull.points).all(1)
    missing_node = ~finite
    face_missing = missing_node[faces].any(1) if nf else np.zeros(0, dtype=bool)
    f = faces
    rep = ((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
           | (~is_tri & ((f[:, 3] == f[:, 0]) | (f[:, 3] == f[:, 1]))))

    if finite.any():
        pts = hull.points[finite]
        lo, hi = pts.min(0), pts.max(0)
        centre = (lo + hi) / 2
        size = float(np.linalg.norm(hi - lo)) or 1.0
    else:
        centre, size = np.zeros(3), 1.0
    centred = hull.points - centre
    unit = centred / size

    col = np.zeros(nf, dtype=bool)
    ok = ~face_missing & ~rep
    if ok.any():
        quad_corners = [(0, 1, 2), (1, 2, 3), (2, 3, 0), (3, 0, 1)]
        for mask, triples in ((ok & is_tri, quad_corners[:1]), (ok & ~is_tri, quad_corners)):
            sel = np.flatnonzero(mask)
            for corner in triples:
                if len(sel):
                    col[sel] |= _collinear(unit[faces[sel][:, list(corner)]])

    # duplicate faces: equal sets of nodes
    dup_groups: list[np.ndarray] = []
    dup_extra = np.zeros(nf, dtype=bool)
    if nf > 1:
        srt = np.sort(faces, axis=1)
        order = np.lexsort(srt.T[::-1])
        s = srt[order]
        same = (s[1:] == s[:-1]).all(1)
        if same.any():
            new = np.ones(nf, dtype=bool)
            new[1:] = ~same
            starts = np.flatnonzero(new)
            counts = np.diff(np.append(starts, nf))
            for g in np.flatnonzero(counts > 1):
                members = order[starts[g]:starts[g] + counts[g]]
                dup_groups.append(np.sort(members))
                dup_extra[np.sort(members)[1:]] = True
    used = np.flatnonzero(~rep & ~dup_extra)
    tri, owner, quad, take_b, warp = _triangulate(
        unit, hull.node_ids, faces[used], is_tri[used])
    work = _Work(hull=hull, centred=centred, unit=unit, missing_node=missing_node,
                 face_missing=face_missing, repeated=rep, collinear=col,
                 dup_groups=dup_groups, used=used, tri=tri, tri_face=used[owner],
                 quad_face=used[quad], take_b=take_b, warp=warp)
    if len(tri):
        work.topo = _topology(tri, len(hull.node_ids))
    return work


def _finding(kind, message, hull: Hull, faces=(), nodes=()):
    faces = np.asarray(list(faces) if not isinstance(faces, np.ndarray) else faces,
                       dtype=np.int64)
    nodes = np.asarray(list(nodes) if not isinstance(nodes, np.ndarray) else nodes,
                       dtype=np.int64)
    shells = tuple(int(x) for x in sorted_unique(hull.shell_ids[faces])) if len(faces) else ()
    node_ids = tuple(int(x) for x in sorted_unique(hull.node_ids[nodes])) if len(nodes) else ()
    return Finding(kind, message, shells, node_ids)


# --------------------------------------------------------------------------
# diagnose
# --------------------------------------------------------------------------

def diagnose(hull: Hull) -> HullReport:
    """Check ``hull`` for everything that keeps it from being a solid's skin.

    Findings, in the order they are listed: ``missing_nodes``,
    ``degenerate_faces`` (a corner repeated, or the corners collinear),
    ``duplicate_faces``, ``open_edges`` (an edge of one face only),
    ``non_manifold_edges`` (an edge of more than two faces),
    ``non_manifold_vertices`` (the faces at a node fall into separate fans),
    ``several_shells`` (the surface falls apart into pieces),
    ``non_orientable`` (no consistent winding exists) and
    ``self_intersections`` (triangles that cut each other, quads taken as two
    triangles on the diagonal :func:`prepare` would choose). A finding names the
    shell and node ids concerned. Faces already flagged as having a repeated
    corner, or as copies of an earlier face, are left out of the edge checks, so
    one flaw is not reported as three.
    """
    rep = HullReport()
    if not len(hull):
        return rep
    w = _analyse(hull)
    add = rep.findings.append

    if w.missing_node.any():
        bad = np.flatnonzero(w.missing_node)
        faces = np.flatnonzero(w.face_missing)
        add(_finding("missing_nodes",
                     f"{len(bad)} node(s) used by {len(faces)} shell(s) are not in the deck",
                     hull, faces, bad))
    degenerate = w.repeated | w.collinear
    if degenerate.any():
        faces = np.flatnonzero(degenerate)
        nodes = np.unique(hull.faces[faces]) if len(faces) else []
        add(_finding("degenerate_faces",
                     f"{len(faces)} shell(s) with a repeated or collinear corner",
                     hull, faces, nodes))
    if w.dup_groups:
        faces = np.concatenate(w.dup_groups)
        add(_finding("duplicate_faces",
                     f"{len(w.dup_groups)} face(s) present more than once",
                     hull, faces, np.unique(hull.faces[faces])))
    topo = w.topo
    if topo is not None:
        if topo.n_open:
            add(_finding("open_edges", f"{topo.n_open} open edge(s): the hull has holes",
                         hull, w.tri_face[topo.open_tri], topo.open_nodes))
        if topo.n_nonmanifold:
            add(_finding("non_manifold_edges",
                         f"{topo.n_nonmanifold} edge(s) shared by more than two faces",
                         hull, w.tri_face[topo.nm_tri], topo.nm_nodes))
        if len(topo.vertex_bad):
            add(_finding("non_manifold_vertices",
                         f"{len(topo.vertex_bad)} node(s) where the faces around it do not "
                         "form one fan",
                         hull, w.tri_face[topo.vertex_tri], topo.vertex_bad))
        flip, bad, comp, ncomp = _orientation(topo, len(w.tri))
        # pieces joined only across non-manifold edges still make one shell
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        t = len(w.tri)
        la = np.concatenate([topo.pair_a, topo.link_a])
        lb = np.concatenate([topo.pair_b, topo.link_b])
        g = coo_matrix((np.ones(len(la), dtype=np.int8), (la, lb)), shape=(t, t))
        nshell, _ = connected_components(g, directed=False)
        if nshell > 1:
            add(_finding("several_shells", f"the hull falls into {nshell} separate shells",
                         hull, w.tri_face))
        if bad.any():
            a = np.concatenate([topo.pair_a[bad], topo.pair_b[bad]])
            add(_finding("non_orientable",
                         f"{int(bad.sum())} edge(s) where the winding cannot be made "
                         "consistent (a twisted or Moebius-like surface)",
                         hull, w.tri_face[a], np.unique(w.tri[a])))
        eligible = ~w.face_missing[w.tri_face] & ~w.collinear[w.tri_face]
        pairs = _self_intersections(w.unit, w.tri, eligible)
        if len(pairs):
            both = pairs.ravel()
            add(_finding("self_intersections",
                         f"{len(pairs)} pair(s) of triangles intersect each other",
                         hull, w.tri_face[both], np.unique(w.tri[both])))
    return rep


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------

#: Findings that make a hull impossible to prepare: its triangles would not have a
#: well-defined winding or volume. Self-intersections, several separate shells and
#: pinched vertices are not among them -- they are the mesher's to refuse.
_BLOCKING = ("missing_nodes", "degenerate_faces", "duplicate_faces", "open_edges",
             "non_manifold_edges", "non_orientable")


def prepare(hull: Hull, *, warp_limit: float = WARP_LIMIT) -> PreparedHull:
    """Turn a closed hull into outward-wound triangles.

    Quads are split along the better diagonal (see :func:`_triangulate`), the
    triangles are wound consistently along shared edges, and each closed shell
    is flipped as a whole when its signed volume comes out negative, so the
    normals point out of the body. Raises :class:`HullError` (with the report)
    when the hull has a missing node, a degenerate or duplicate face, an open or
    non-manifold edge, or cannot be wound consistently. Self-intersections are
    not looked for here -- :func:`diagnose` does that. Quads whose halves twist
    against each other by more than ``warp_limit`` degrees on either diagonal
    are listed in ``warnings`` with their shell ids.
    """
    if not len(hull):
        raise HullError(HullReport([Finding("empty", "the hull has no faces")]))
    w = _analyse(hull)
    problems = HullReport()
    add = problems.findings.append
    if w.missing_node.any():
        add(_finding("missing_nodes", "nodes missing from the deck", hull,
                     np.flatnonzero(w.face_missing), np.flatnonzero(w.missing_node)))
    deg = w.repeated | w.collinear
    if deg.any():
        faces = np.flatnonzero(deg)
        add(_finding("degenerate_faces", "degenerate faces", hull, faces,
                     np.unique(hull.faces[faces])))
    if w.dup_groups:
        faces = np.concatenate(w.dup_groups)
        add(_finding("duplicate_faces", "duplicate faces", hull, faces,
                     np.unique(hull.faces[faces])))
    topo = w.topo
    t = len(w.tri)
    flip = np.zeros(t, dtype=bool)
    comp = np.zeros(t, dtype=np.int64)
    ncomp = 0
    if topo is not None:
        if topo.n_open:
            add(_finding("open_edges", f"{topo.n_open} open edge(s)", hull,
                         w.tri_face[topo.open_tri], topo.open_nodes))
        if topo.n_nonmanifold:
            add(_finding("non_manifold_edges",
                         f"{topo.n_nonmanifold} non-manifold edge(s)", hull,
                         w.tri_face[topo.nm_tri], topo.nm_nodes))
        flip, bad, comp, ncomp = _orientation(topo, t)
        if bad.any():
            a = np.concatenate([topo.pair_a[bad], topo.pair_b[bad]])
            add(_finding("non_orientable", "winding cannot be made consistent", hull,
                         w.tri_face[a], np.unique(w.tri[a])))
    if problems.findings:
        raise HullError(problems)

    tri = np.where(flip[:, None], w.tri[:, [0, 2, 1]], w.tri)
    x = w.centred[tri]
    vol6 = _dot(x[:, 0], np.cross(x[:, 1], x[:, 2]))
    comp_vol = np.bincount(comp, weights=vol6, minlength=ncomp) / 6.0
    negative = comp_vol < 0
    flip_comp = negative[comp]
    tri = np.where(flip_comp[:, None], tri[:, [0, 2, 1]], tri)
    comp_vol = np.abs(comp_vol)
    flipped = flip ^ flip_comp

    # shells (faces) whose triangles were reversed, for the report
    reversed_faces = np.unique(w.tri_face[flipped])
    reoriented = tuple(int(s) for s in sorted_unique(hull.shell_ids[reversed_faces]))

    warnings: list[Finding] = []
    if len(w.quad_face):
        warped = w.warp > warp_limit
        if warped.any():
            faces = w.quad_face[warped]
            warnings.append(_finding(
                "warped_quads",
                f"{int(warped.sum())} quad(s) warped by more than {warp_limit:g} degrees "
                f"(worst {float(np.nanmax(w.warp[warped])):.1f})", hull, faces,
                np.unique(hull.faces[faces])))
    ids = hull.node_ids
    quad_ids = ids[hull.faces[w.quad_face]]
    diag = np.where(w.take_b[:, None], quad_ids[:, [1, 3]], quad_ids[:, [0, 2]]) \
        if len(w.quad_face) else np.empty((0, 2), dtype=np.int64)
    diagonals = np.column_stack([hull.shell_ids[w.quad_face], diag]) \
        if len(w.quad_face) else np.empty((0, 3), dtype=np.int64)
    return PreparedHull(
        node_ids=ids, points=hull.points, triangles=ids[tri], tri_index=tri,
        shell_ids=hull.shell_ids[w.tri_face], part_ids=hull.part_ids[w.tri_face],
        labels=comp, volumes=comp_vol, volume=float(comp_vol.sum()),
        diagonals=diagonals, reoriented_shell_ids=reoriented, warnings=warnings)
