"""Moving point arrays with a posture -- pure numpy.

:func:`transform_by_owner` is the bulk operation: every row of an ``(n, 3)`` array
moved by the transform of the body that owns it.
"""

from __future__ import annotations

import numpy as np


def transform_by_owner(posture, owners, xyz) -> np.ndarray:
    """``xyz`` with each row moved by the transform of the body that owns it.

    ``posture`` is anything with a ``transform(label) -> (R, t)``, normally a
    :class:`~HBMToolbox.Tools.rigidbody.mechanism.Posture`.

    The obvious form -- a boolean mask per body -- reads the whole ``owners`` array
    once per body and gathers and scatters through the mask it makes. On a 240 000-node
    tree of twenty bodies that is 30 ms *per drag frame*, more than the solve inside
    it, for arithmetic that is one 3x3 multiply per point.

    Two forms that are not:

    * the ownership usually arrives in **runs** -- it is sorted by id, and a body's
      points are numbered together in every model anybody writes by hand or by mesher
      -- so each body is a contiguous slice, and a slice needs no mask, no gather and
      no scatter (2 ms on the same tree);
    * when it does not, every row's rotation is **gathered** at once and the whole
      array transformed in one ``einsum`` (10 ms), which costs the same however the
      ids are interleaved.

    The run form is taken when the runs are few enough to be worth a Python loop,
    which is what "the ids are grouped" means here; otherwise the gather.
    """
    xyz = np.asarray(xyz, dtype=float)
    owners = np.asarray(owners)
    moved = np.empty_like(xyz)
    if not len(owners):
        return moved

    edge = np.flatnonzero(owners[1:] != owners[:-1]) + 1
    labels = np.unique(owners)
    if len(edge) < 4 * len(labels):                    # grouped: contiguous slices
        start = 0
        for stop in (*edge, len(owners)):
            matrix, offset = posture.transform(int(owners[start]))
            np.matmul(xyz[start:stop], matrix.T, out=moved[start:stop])
            moved[start:stop] += offset
            start = stop
        return moved

    labels, index = np.unique(owners, return_inverse=True)
    transforms = [posture.transform(int(label)) for label in labels]
    matrices = np.stack([t[0] for t in transforms])[index]
    offsets = np.stack([t[1] for t in transforms])[index]
    np.einsum("nij,nj->ni", matrices, xyz, out=moved)
    moved += offsets
    return moved
