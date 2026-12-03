"""Dihedral angles of tets, fast, for the refinement's inner loops.

The improvement moves ask the same question many thousands of times: what is
the smallest dihedral angle of this handful of tets (the star of a node, the
ring around an edge), or of this star with the node moved to one of a few dozen
trial positions. Asked through :func:`~.verify.dihedral_table`, every call pays
numpy's per-call overhead on arrays of a dozen rows (``np.cross``,
``np.linalg.norm`` and ``np.einsum`` cost more in bookkeeping than in
arithmetic), and that was 90 per cent of the run time of the first prototype.
Two shortcuts live here:

* :func:`tet_min_dihedral` is plain Python on four coordinate tuples, for one
  tet or a few: no array is built at all;
* :func:`dihedral_cosines` is the batched version with the cross products and
  dot products written out on columns, and no arccosine: the smallest angle is
  the one with the largest cosine, so :func:`min_dihedrals` takes the arccosine
  of one number per tet instead of six.

Both work on the unnormalised face normals, so that a flat tet (a zero-area
face) gives a cosine of 1, i.e. an angle of 0, instead of a division by zero,
and neither cares how the tet is oriented: the product of two normals does not
change when all four flip.
"""

from __future__ import annotations

import math

import numpy as np

#: Faces as local node triples, wound outward for a positive tet; the same
#: table and pair order as :mod:`.verify` (that module imports this one).
FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))
FACE_PAIRS = tuple((i, j) for i in range(4) for j in range(i + 1, 4))

_DEG = 180.0 / math.pi


def tet_min_dihedral(a, b, c, d) -> float:
    """Smallest dihedral angle (degrees) of the tet with corners ``a b c d``; scalar code.

    0 for a flat tet. The corners are coordinate tuples (or lists); the answer
    does not depend on their order or on the tet's orientation.
    """
    ax, ay, az = a
    bx, by, bz = b[0] - ax, b[1] - ay, b[2] - az
    cx, cy, cz = c[0] - ax, c[1] - ay, c[2] - az
    dx, dy, dz = d[0] - ax, d[1] - ay, d[2] - az
    ex, ey, ez = dx - bx, dy - by, dz - bz            # b -> d
    fx, fy, fz = cx - bx, cy - by, cz - bz            # b -> c
    # outward normals of the faces (0,2,1) (0,1,3) (1,2,3) (0,3,2) of a positive tet
    n0x, n0y, n0z = cy * bz - cz * by, cz * bx - cx * bz, cx * by - cy * bx
    n1x, n1y, n1z = by * dz - bz * dy, bz * dx - bx * dz, bx * dy - by * dx
    n2x, n2y, n2z = fy * ez - fz * ey, fz * ex - fx * ez, fx * ey - fy * ex
    n3x, n3y, n3z = dy * cz - dz * cy, dz * cx - dx * cz, dx * cy - dy * cx
    l0 = n0x * n0x + n0y * n0y + n0z * n0z
    l1 = n1x * n1x + n1y * n1y + n1z * n1z
    l2 = n2x * n2x + n2y * n2y + n2z * n2z
    l3 = n3x * n3x + n3y * n3y + n3z * n3z
    if l0 <= 0.0 or l1 <= 0.0 or l2 <= 0.0 or l3 <= 0.0:
        return 0.0
    # the largest cosine is the smallest angle; cos = -(n_i . n_j) / (|n_i| |n_j|)
    best = max(
        -(n0x * n1x + n0y * n1y + n0z * n1z) / math.sqrt(l0 * l1),
        -(n0x * n2x + n0y * n2y + n0z * n2z) / math.sqrt(l0 * l2),
        -(n0x * n3x + n0y * n3y + n0z * n3z) / math.sqrt(l0 * l3),
        -(n1x * n2x + n1y * n2y + n1z * n2z) / math.sqrt(l1 * l2),
        -(n1x * n3x + n1y * n3y + n1z * n3z) / math.sqrt(l1 * l3),
        -(n2x * n3x + n2y * n3y + n2z * n3z) / math.sqrt(l2 * l3))
    return _DEG * math.acos(max(-1.0, min(1.0, best)))


def dihedral_cosines(p: np.ndarray) -> np.ndarray:
    """``(n, 6)`` cosines of the dihedral angles of tets ``p`` of shape ``(n, 4, 3)``.

    Columns follow :data:`FACE_PAIRS`. The cosine of the angle between two
    faces is minus the cosine between their outward normals. A zero-area face
    gives a cosine of 1 (an angle of 0). Orientation does not matter.
    """
    x, y, z = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    nx = np.empty((len(p), 4))
    ny = np.empty((len(p), 4))
    nz = np.empty((len(p), 4))
    for f, (i, j, k) in enumerate(FACES):
        ux, uy, uz = x[:, j] - x[:, i], y[:, j] - y[:, i], z[:, j] - z[:, i]
        vx, vy, vz = x[:, k] - x[:, i], y[:, k] - y[:, i], z[:, k] - z[:, i]
        nx[:, f] = uy * vz - uz * vy
        ny[:, f] = uz * vx - ux * vz
        nz[:, f] = ux * vy - uy * vx
    # all four normals flip together for an inverted tet, so products are unaffected
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    out = np.empty((len(p), 6))
    with np.errstate(invalid="ignore", divide="ignore"):
        for col, (i, j) in enumerate(FACE_PAIRS):
            cos = -(nx[:, i] * nx[:, j] + ny[:, i] * ny[:, j] + nz[:, i] * nz[:, j]) \
                / (length[:, i] * length[:, j])
            out[:, col] = np.where(np.isnan(cos), 1.0, cos)
    return np.clip(out, -1.0, 1.0)


def min_dihedrals(coords: np.ndarray) -> np.ndarray:
    """Smallest dihedral angle (degrees) of each tet of ``coords`` ``(k, 4, 3)``."""
    return np.degrees(np.arccos(dihedral_cosines(coords).max(axis=1)))
