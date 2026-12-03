"""HBMToolbox.Tools.normals -- the outward normal of a model's surface at its nodes.

:func:`surface_normals` answers, for some nodes, which way the surface they are on
faces. The surface is made of

* the **shells**, whose two sides are told apart by a rule below, and
* the **free faces of solids and thick shells**: a face used by exactly one
  solid element of the whole model. The interface of two glued solid parts is
  not surface, however the parts are split; a node that only lies inside the
  solids is *off the surface* and gets no normal.

The normal at a node is the sum of the normals of the faces around it, each
weighted by its area (the unnormalised Newell vector, twice the area), turned to
length one. A solid's face points away from the centre of its own element, so an
element written inside out still gives the outward normal.

Which side of a shell is outward
--------------------------------
A shell's own winding is not trusted: elements of a mesh are often wound both
ways. The shells are first made coherent per connected patch (shells sharing an
edge, each such edge being traversed in opposite directions by the two), and then
a patch gets one sign, by the first rule that decides:

1. the patch lies on a solid (shares nodes with its free faces): the side that
   agrees with the solid's outward normals;
2. the patch is closed (every edge has two faces): the side with the positive
   enclosed volume points out;
3. ``towards`` -- a point, say the camera -- is given: the side most of the patch
   faces to;
4. the winding of the patch's first element, as it is.

Only the elements at the asked nodes are read for the solids (a face with such a
node belongs only to such elements), but the shell patches are grown over the
whole shell parts of the asked nodes: closedness is a property of the patch.
A quad of one solid part that two triangles of the same part tile (a hexahedron
meeting two tetrahedra) is only recognised as interior when the triangles also
touch an asked node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._arrays import in_sorted, sorted_unique
from ..DynaParser.keywords.element import (
    ElementShellKeyword,
    ElementSolidKeyword,
    ElementTshellKeyword,
)
from .penetration import _compact, _face_keys, _quads_under_triangles, _solid_faces

__all__ = ["SurfaceNormals", "surface_normals"]


@dataclass(frozen=True)
class SurfaceNormals:
    """The surface normals :func:`surface_normals` found.

    ``ids`` are the sorted distinct nodes asked for that the deck has;
    ``normals`` their unit normals, zeros for the nodes that are on no surface
    (``on_surface`` False).
    """

    ids: np.ndarray
    normals: np.ndarray
    on_surface: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def of(self, node_ids) -> np.ndarray:
        """The ``(m, 3)`` normals of ``node_ids``, in the order given: zeros for a
        node that was not asked for, is not in the deck or is off the surface."""
        node_ids = np.asarray(node_ids, dtype=np.int64).ravel()
        out = np.zeros((len(node_ids), 3))
        if not len(self.ids) or not len(node_ids):
            return out
        at = np.minimum(np.searchsorted(self.ids, node_ids), len(self.ids) - 1)
        hit = self.ids[at] == node_ids
        out[hit] = self.normals[at[hit]]
        return out


def surface_normals(deck, node_ids, *, towards=None) -> SurfaceNormals:
    """The unit surface normals of ``deck`` at ``node_ids``.

    ``towards`` is a point (the camera position of a window) that decides the
    side of an open shell patch no solid and no closed volume decides; see the
    module notes for the rules. Nodes the deck does not have are left out of the
    result, nodes on no surface get a zero normal and ``on_surface`` False.
    """
    ids = sorted_unique(np.asarray(node_ids, dtype=np.int64))
    if not len(ids):
        return SurfaceNormals(ids, np.zeros((0, 3)), np.zeros(0, dtype=bool))
    graph = deck.graph
    solids, solid_pids, shells = [], [], []
    for pid in graph.parts_of_nodes(ids):
        for kw, rows in graph._part_rows.get(pid, ()):
            if isinstance(kw, (ElementSolidKeyword, ElementTshellKeyword)):
                conn = np.asarray(kw.rows_connectivity(rows), dtype=np.int64)
                conn = np.pad(conn, ((0, 0), (0, 10 - conn.shape[1])))   # 8 (tshell) .. 10 (tet10)
                near = in_sorted(conn, ids).any(axis=1)
                if near.any():
                    solids.append(conn[near])
                    solid_pids.append(np.full(int(near.sum()), pid, dtype=np.int64))
            elif isinstance(kw, ElementShellKeyword):
                shells.append(np.asarray(kw.rows_connectivity(rows)[:, :4], dtype=np.int64))
    solid_conn = (np.concatenate(solids) if solids else np.zeros((0, 10), dtype=np.int64))
    solid_pid = (np.concatenate(solid_pids) if solid_pids else np.zeros(0, dtype=np.int64))
    shell_conn = (np.concatenate(shells) if shells else np.zeros((0, 4), dtype=np.int64))

    # One lookup of every coordinate this needs, which also tells the asked nodes
    # the deck has: a body model's nodes are sorted once, not once a question
    # (each ``coordinates_of`` sorts all of them -- a twentieth of a second on two
    # million, and a pull asks at every press).
    needed = sorted_unique(np.concatenate([ids, solid_conn.ravel(), shell_conn.ravel()]))
    needed = needed[needed != 0]
    xyz, found = deck.geometry.coordinates_of(needed, missing="mask")
    known = found[np.searchsorted(needed, ids)]
    if not known.all():
        ids = ids[known]
        if len(solid_conn):                     # only elements at nodes the deck has
            near = in_sorted(solid_conn, ids).any(axis=1)
            solid_conn, solid_pid = solid_conn[near], solid_pid[near]
    total = np.zeros((len(ids), 3))
    scale = np.zeros(len(ids))
    if not len(ids):
        return SurfaceNormals(ids, total, np.zeros(0, dtype=bool))

    def at(query):
        return xyz[np.searchsorted(needed, query)]

    solid = _solid_free_faces(at, ids, solid_conn, solid_pid)
    solid_normal = np.zeros((len(ids), 3))
    if solid is not None:
        _accumulate(ids, solid[0], solid[1], solid_normal, scale)
        total += solid_normal
    if len(shell_conn):
        faces, vectors = _shell_faces(at, ids, shell_conn, solid_normal, towards)
        _accumulate(ids, faces, vectors, total, scale)

    length = np.linalg.norm(total, axis=1)
    on = length > 1e-9 * np.maximum(scale, np.finfo(float).tiny)
    normals = np.zeros_like(total)
    normals[on] = total[on] / length[on, None]
    return SurfaceNormals(ids, normals, on)


# ******************************************************************************
# Pieces

def _accumulate(ids, faces, vectors, total, scale) -> None:
    """Add each face's vector to the asked nodes ``ids`` among its corners (in
    ``total``) and its length to ``scale``, both in place."""
    for k in range(4):
        valid = np.ones(len(faces), dtype=bool) if k < 3 else faces[:, 3] != faces[:, 2]
        at = np.minimum(np.searchsorted(ids, faces[:, k]), len(ids) - 1)
        hit = valid & (ids[at] == faces[:, k])
        if not hit.any():
            continue
        for axis in range(3):
            total[:, axis] += np.bincount(at[hit], weights=vectors[hit, axis],
                                          minlength=len(ids))
        scale += np.bincount(at[hit], weights=np.linalg.norm(vectors[hit], axis=1),
                             minlength=len(ids))


def _newell(deck_xyz, faces) -> np.ndarray:
    """Twice the area vector of each four-node face (a triangle has ``n4 = n3``)."""
    p = deck_xyz(faces.ravel()).reshape(len(faces), 4, 3)
    return np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])


def _solid_free_faces(at, ids, conn, pid):
    """``(faces, outward vectors)`` of the free faces of the solids ``conn`` (the
    elements at ``ids``, of parts ``pid``) that touch ``ids``, or ``None``.
    ``at``: node ids -> coordinates."""
    if not len(conn):
        return None
    faces, owner = _solid_faces(conn, with_owner=True)
    keep, faces = _compact(faces, with_rows=True)
    owner = owner[keep]
    # Only a face at an asked node has all its elements in `conn`.
    touch = in_sorted(faces, ids).any(axis=1)
    faces, owner = faces[touch], owner[touch]
    if not len(faces):
        return None
    # Used once: a run of one among the sorted keys (lexsort -- np.unique over rows
    # sorts them as raw bytes, four times slower on a solid part).
    keys = _face_keys(faces)
    order = np.lexsort(keys.T[::-1])
    ordered = keys[order]
    new = np.ones(len(ordered), dtype=bool)
    new[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)
    group = np.cumsum(new) - 1
    free = np.empty(len(keys), dtype=bool)
    free[order] = np.bincount(group)[group] == 1
    free &= ~_quads_under_triangles(faces, pid[owner], free)
    faces, owner = faces[free], owner[free]
    if not len(faces):
        return None
    vectors = _newell(at, faces)
    # The centre of the owner element: its distinct nodes' mean.
    own = conn[owner].copy()
    tet10 = (own[:, 8:10] != 0).all(axis=1)           # a ten-node tet: its corners
    own[tet10, 4:8] = own[tet10, 3:4]
    own = own[:, :8]
    first = own != 0
    for j in range(1, 8):
        first[:, j] &= (own[:, j:j + 1] != own[:, :j]).all(axis=1)
    xyz = at(own.ravel()).reshape(len(own), 8, 3)
    centre = (xyz * first[..., None]).sum(axis=1) / first.sum(axis=1)[:, None]
    p = at(faces.ravel()).reshape(len(faces), 4, 3)
    inward = ((p.mean(axis=1) - centre) * vectors).sum(axis=1) < 0.0
    vectors[inward] *= -1.0
    return faces, vectors


def _group(keys: np.ndarray):
    """``(inverse, counts)`` of the distinct values of an int array, by sorting
    (``np.unique`` hashes integers, which is slow)."""
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    new = np.ones(len(keys), dtype=bool)
    new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    group = np.cumsum(new) - 1
    inverse = np.empty(len(keys), dtype=np.int64)
    inverse[order] = group
    return inverse, np.bincount(group)


def _shell_faces(at, ids, conn, solid_normal, towards):
    """``(faces, vectors)`` of the shells ``conn`` (those of the shell parts at
    ``ids``), the vectors coherent per patch and turned outward (module notes).
    ``at``: node ids -> coordinates."""
    faces = _compact(conn)
    if not len(faces):
        return np.zeros((0, 4), dtype=np.int64), np.zeros((0, 3))
    vectors = _newell(at, faces)
    count = len(faces)

    # Directed edges (a -> b) of every face; a triangle's n3 -> n4 is no edge.
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    owner = np.repeat(np.arange(count), 4)
    real = a != b
    a, b, owner = a[real], b[real], owner[real]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    base = int(hi.max()) + 1
    if base * base > np.iinfo(np.int64).max:
        _keys, inverse = np.unique(np.column_stack([lo, hi]), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        counts = np.bincount(inverse)
    else:
        inverse, counts = _group(lo * base + hi)
    edge_use = counts[inverse]
    # Edges with exactly two faces tie them together.
    order = np.argsort(inverse, kind="stable")
    pair = order[edge_use[order] == 2].reshape(-1, 2)
    fi, fj = owner[pair[:, 0]], owner[pair[:, 1]]
    same_way = (a[pair[:, 0]] == a[pair[:, 1]]).astype(np.int64)   # traversed alike: one is wrong
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ones = np.ones(len(fi), dtype=np.int8)
    graph = coo_matrix((ones, (fi, fj)), shape=(count, count))
    n_patch, patch = connected_components(graph, directed=False)
    # The double cover: (face, side) joined to (face', side xor same_way).
    nodes = np.arange(count)
    cover = coo_matrix(
        (np.ones(2 * len(fi), dtype=np.int8),
         (np.concatenate([fi, fi + count]),
          np.concatenate([fj + same_way * count, fj + (1 - same_way) * count]))),
        shape=(2 * count, 2 * count))
    _n, side = connected_components(cover, directed=False)
    root = np.full(n_patch, count, dtype=np.int64)
    np.minimum.at(root, patch, nodes)
    flip = side[:count] != side[root[patch]]
    vectors[flip] *= -1.0

    # Per patch, one sign.
    sign = np.zeros(n_patch)
    center = at(faces.ravel()).reshape(count, 4, 3)
    mid = np.where((faces[:, 3] != faces[:, 2])[:, None], center.mean(axis=1),
                   center[:, :3].mean(axis=1))
    # (a) the solids at the asked nodes.
    for k in range(4):
        valid = np.ones(count, dtype=bool) if k < 3 else faces[:, 3] != faces[:, 2]
        pos = np.minimum(np.searchsorted(ids, faces[:, k]), len(ids) - 1)
        hit = valid & (ids[pos] == faces[:, k]) & (np.linalg.norm(solid_normal[pos], axis=1) > 0)
        if hit.any():
            dot = (vectors[hit] * solid_normal[pos[hit]]).sum(axis=1)
            sign += np.bincount(patch[hit], weights=np.sign(dot), minlength=n_patch)
    # (b) closed patches: the enclosed volume.
    open_edge = np.bincount(patch[owner], weights=(edge_use != 2).astype(float),
                            minlength=n_patch) > 0
    volume = np.bincount(patch, weights=(mid * vectors).sum(axis=1), minlength=n_patch)
    undecided = sign == 0.0
    closed = undecided & ~open_edge & (np.abs(volume) > 0.0)
    sign[closed] = np.sign(volume[closed])
    # (c) a point to face.
    undecided = sign == 0.0
    if towards is not None and undecided.any():
        view = np.asarray(towards, dtype=float).reshape(3) - mid
        votes = np.bincount(patch, weights=np.sign((vectors * view).sum(axis=1)),
                            minlength=n_patch)
        sign[undecided] = np.sign(votes[undecided])
    # (d) the first element's winding as it is.
    sign[sign == 0.0] = 1.0
    vectors *= sign[patch][:, None]
    return faces, vectors
