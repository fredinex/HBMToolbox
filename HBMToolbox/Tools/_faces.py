"""Free faces of solid elements, shared by contact detection and kriging.

Vectorised face logic over ``(N, 8)`` / ``(N, 10)`` connectivity: a hexahedron's
six faces, the collapsed faces of pyramids and wedges, a tetrahedron's four
(written either way, and with ten nodes), and the transition where a hex quad
sits under two tet triangles. Kept apart from :mod:`.kriging` and
:mod:`.penetration` (which imports kriging) so both can use one implementation.
"""

from __future__ import annotations

import numpy as np

#: Hex faces as 0-based indices into the 8-node connectivity, wound so every
#: face normal points *out* of a positively-oriented element. Consistent
#: orientation across the whole solid surface is essential, and both callers
#: depend on it for their own reason: ``enforceContacts`` judges penetration from
#: a slave's initial side, so the closest face flipping from (say) the top to a
#: side face must not flip the distance sign; and
#: :class:`~HBMToolbox.Tools.clearance.ClearanceProjector` reads "outside" off the
#: winding itself, having no initial side to learn from -- its input is already
#: penetrating.
_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
              (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

#: The six faces of a hex as an index array (a tuple of tuples would index axes).
_FACES = np.array(_HEX_FACES)



def solid_corners(conn) -> np.ndarray:
    """``(N, 8)`` solid connectivity with a ten-node tet reduced to its corners.

    ``conn`` is ``(N, 8)`` or the two-card ``(N, 10)``. A row with N9 or N10 set is
    a ten-node tetrahedron, whose first eight are four corners and four mid-edge
    nodes: cut to eight it reads as a hexahedron (a mass, a volume, a Jacobian of
    the wrong shape). It becomes ``N1 N2 N3 N4 N4 N4 N4 N4``, the four-node tet
    LS-DYNA stores -- the straight-sided tetrahedron, exact for straight edges.
    Narrower rows are padded with 0.
    """
    conn = np.asarray(conn, dtype=np.int64)
    conn = conn.reshape(len(conn), -1)
    tet10 = (conn[:, 8:] != 0).any(axis=1) if conn.shape[1] > 8 else None
    out = conn[:, :8].copy() if conn.shape[1] >= 8 else np.pad(
        conn, ((0, 0), (0, 8 - conn.shape[1])))
    if tet10 is not None:
        out[tet10, 4:] = out[tet10, 3:4]
    return out

def _compact(conn, *, with_rows: bool = False):
    """Four-node segments with zeros and repeated nodes squeezed out.

    A collapsed face (a tet's, a wedge's) comes out as a triangle written the way
    LS-DYNA writes one -- ``n4 = n3`` -- and one with fewer than three distinct
    nodes is dropped; ``with_rows`` also returns the mask of the rows kept.
    """
    conn = np.asarray(conn, dtype=np.int64).reshape(-1, 4)
    first = conn != 0
    for j in range(1, 4):
        for i in range(j):
            first[:, j] &= conn[:, j] != conn[:, i]
    count = first.sum(axis=1)
    out = np.take_along_axis(conn, np.argsort(~first, axis=1, kind="stable"), axis=1)
    out[:, 3] = np.where(count == 3, out[:, 2], out[:, 3])
    keep = count >= 3
    return (keep, out[keep]) if with_rows else out[keep]


def _face_keys(segments) -> np.ndarray:
    """An orientation-free key per segment: its distinct node ids, sorted."""
    keys = np.sort(np.asarray(segments, dtype=np.int64), axis=1)
    repeat = np.zeros_like(keys, dtype=bool)
    repeat[:, 1:] = keys[:, 1:] == keys[:, :-1]
    keys[repeat] = np.iinfo(np.int64).max
    return np.sort(keys, axis=1)


#: A tetrahedron's faces over its four distinct nodes, wound outward for a
#: positively oriented element (N4 on the side N1-N2-N3 turns counter-clockwise to).
_TET_FACES = np.array([(0, 2, 1, 1), (0, 1, 3, 3), (1, 2, 3, 3), (2, 0, 3, 3)])


def _solid_faces(conn, *, with_owner: bool = False):
    """``(F, 4)`` faces of solid elements, a triangle with ``n4 = n3``.

    LS-DYNA writes every solid as eight nodes, and a hexahedron's six faces
    collapse to the right faces for a pyramid, a pentahedron, and a tetrahedron
    written ``N1 N2 N3 N3 N4 N4 N4 N4``. Not for the other tetrahedron layout,
    ``N1 N2 N3 N4 N4 N4 N4 N4``: there the bottom "face" is all four nodes, which
    is no face at all. A tetrahedron is therefore given its own four triangles,
    over its distinct nodes in the order they first appear.

    ``conn`` is ``(N, 8)`` or the full ``(N, 10)`` connectivity. A row whose
    columns 9 and 10 are non-zero is a ten-node tetrahedron (``*ELEMENT_SOLID`` with
    ``n9`` / ``n10``: ``n1``..``n4`` corners, ``n5``..``n10`` mid-side nodes) and
    gives the four triangles over its corners ``n1``..``n4``; the mid-side nodes are
    ignored, so the surface is that of the straight-sided tetrahedron. ``with_owner``
    also returns the row of ``conn`` each face belongs to.
    """
    conn = solid_corners(conn)
    first = conn != 0
    for j in range(1, 8):
        first[:, j] &= (conn[:, j:j + 1] != conn[:, :j]).all(axis=1)
    tet = first.sum(axis=1) == 4
    other = np.flatnonzero(~tet)
    faces = [conn[other][:, _FACES].reshape(-1, 4)]
    owner = [np.repeat(other, len(_FACES))]
    if tet.any():
        rows = np.flatnonzero(tet)
        corners = np.take_along_axis(
            conn[rows], np.argsort(~first[rows], axis=1, kind="stable"), axis=1)[:, :4]
        faces.append(corners[:, _TET_FACES].reshape(-1, 4))
        owner.append(np.repeat(rows, len(_TET_FACES)))
    faces = np.concatenate(faces)
    return (faces, np.concatenate(owner)) if with_owner else faces


def _row_keys(rows: np.ndarray) -> np.ndarray:
    """One comparable, sortable value per row of an integer array."""
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    return rows.view(np.dtype((np.void, rows.itemsize * rows.shape[1]))).ravel()


def _once(rows: np.ndarray) -> np.ndarray:
    """Mask of the rows that occur exactly once."""
    _u, inverse, counts = np.unique(_row_keys(rows), return_inverse=True,
                                    return_counts=True)
    return counts[inverse.ravel()] == 1


def _quads_under_triangles(faces, pids, free) -> np.ndarray:
    """Free faces that are really interior, at a quad-to-triangle transition.

    Where a hex meets two tets without a pyramid between them, the hex's quad
    face and the tets' two triangles cover the same patch, but no key matches: all
    three read as free, and the part's surface gains an inner double layer whose
    normals point both ways. A quad of one part that two free triangles of the
    same part tile exactly -- on either diagonal -- is interior, and so are they.
    Returns the mask of those faces, over ``faces``.
    """
    quad = free & (faces[:, 3] != faces[:, 2])
    tri = free & ~quad
    if not (quad.any() and tri.any()):
        return np.zeros(len(faces), dtype=bool)
    tri_rows = np.flatnonzero(tri)
    tri_keys = _row_keys(np.column_stack([pids[tri_rows],
                                          np.sort(faces[tri_rows, :3], axis=1)]))
    q_rows = np.flatnonzero(quad)
    a, b, c, d = (faces[q_rows, i] for i in range(4))
    p = pids[q_rows]
    hidden = np.zeros(len(faces), dtype=bool)
    for one, two in (((a, b, c), (a, c, d)), ((a, b, d), (b, c, d))):
        keys = [_row_keys(np.column_stack([p, np.sort(np.column_stack(t), axis=1)]))
                for t in (one, two)]
        covered = np.isin(keys[0], tri_keys) & np.isin(keys[1], tri_keys)
        if covered.any():
            hidden[q_rows[covered]] = True
            gone = np.concatenate([keys[0][covered], keys[1][covered]])
            hidden[tri_rows[np.isin(tri_keys, gone)]] = True
    return hidden
