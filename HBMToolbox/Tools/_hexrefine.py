"""Three-refinement of a hexahedral grid with all-hexahedral transitions.

Grid nodes are marked; a cell with all eight corners marked is split into 27 (a third of the
size), and a cell with some marked takes a transition template, so that the mesh stays
conforming and has hexahedra only. A template exists for one marked corner (4 hexahedra), the
two of an edge (11) and the four of a face (22), in every orientation; a cell with any other
pattern gets the fewest marks more that make one valid (:func:`completions`; three corners
of a face get the fourth), until none is left (:func:`close_marks`).

An edge is cut a third of the way from each marked end; a face is split by the pattern of its
corners alone (whole, one corner: 3 quads, an edge: 7, all: 9), so neighbouring cells agree on
the face they share. Coordinates inside a cell are in sixths of its edge (template nodes lie on
thirds, a few on a half), so nodes of neighbouring cells meet on one integer lattice.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product

import numpy as np

#: Bit of a corner: x + 2 y + 4 z for corner offsets (x, y, z) in {0, 1}.
_OFFSET = np.array([(b & 1, b >> 1 & 1, b >> 2 & 1) for b in range(8)])
#: LS-DYNA corner order of a unit cell (as :data:`gridmesh._CORNERS`).
_HEX = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
#: Canonical patterns: corner (0,0,0); edge (0,0,0)-(1,0,0); face z = 0.
CORNER, EDGE, FACE, WHOLE = 0b1, 0b11, 0b1111, 0xFF


def _cube(x, y, z, s=2):
    return [tuple(int(v) for v in (x, y, z) + s * c) for c in _HEX]


def _corner_template():
    x = [(2, 0, 0), (6, 0, 0), (6, 6, 0), (2, 2, 0), (2, 0, 2), (6, 0, 6), (6, 6, 6), (2, 2, 2)]
    return [_cube(0, 0, 0), x, [(v[2], v[0], v[1]) for v in x],
            [(v[1], v[2], v[0]) for v in x]]


#: The quads of a face with one marked edge (y = 0 of (x, y)), above the strip of thirds.
_EDGE_UPPER = [[(0, 2), (2, 2), (2, 4), (0, 6)], [(2, 2), (4, 2), (4, 4), (2, 4)],
               [(4, 2), (6, 2), (6, 6), (4, 4)], [(2, 4), (4, 4), (6, 6), (0, 6)]]


def _edge_template():
    out = [_cube(2 * i, 0, 0) for i in range(3)]
    for q in _EDGE_UPPER:                       # the two halves either side of y = z
        out.append([(x, t, 0) for x, t in q] + [(x, t, t) for x, t in q])
        out.append([(x, 0, t) for x, t in q] + [(x, t, t) for x, t in q])
    return out


def _face_template():
    out = [_cube(2 * i, 2 * j, 0) for i in range(3) for j in range(3)]

    def top(x, y):
        side = (x in (0, 6)) + (y in (0, 6))
        return (3, 4, 6)[side]

    for i, j in product(range(3), repeat=2):
        base = [(2 * i, 2 * j), (2 * i + 2, 2 * j), (2 * i + 2, 2 * j + 2), (2 * i, 2 * j + 2)]
        out.append([(x, y, 2) for x, y in base] + [(x, y, top(x, y)) for x, y in base])
    out += [
        [(2, 0, 4), (4, 0, 4), (4, 2, 3), (2, 2, 3), (0, 0, 6), (6, 0, 6), (6, 2, 4), (0, 2, 4)],
        [(2, 6, 4), (4, 6, 4), (4, 4, 3), (2, 4, 3), (0, 6, 6), (6, 6, 6), (6, 4, 4), (0, 4, 4)],
        [(2, 2, 3), (4, 2, 3), (4, 4, 3), (2, 4, 3), (0, 2, 4), (6, 2, 4), (6, 4, 4), (0, 4, 4)],
        [(0, 2, 4), (6, 2, 4), (6, 4, 4), (0, 4, 4), (0, 0, 6), (6, 0, 6), (6, 6, 6), (0, 6, 6)],
    ]
    return out


def _whole_template():
    return [_cube(2 * i, 2 * j, 2 * k) for i, j, k in product(range(3), repeat=3)]


@lru_cache(maxsize=1)
def _symmetries():
    """The 48 symmetries of the cube: (axis permutation, flips)."""
    return [(perm, flip) for perm in permutations(range(3)) for flip in product((0, 1), repeat=3)]


def _map_pattern(pattern: int, perm, flip) -> int:
    out = 0
    for b in range(8):
        if pattern >> b & 1:
            o = _OFFSET[b]
            w = [o[perm[a]] ^ flip[a] for a in range(3)]
            out |= 1 << (w[0] + 2 * w[1] + 4 * w[2])
    return out


@lru_cache(maxsize=1)
def tables():
    """``valid`` (256,) bool: the patterns a template exists for; ``local``: per pattern the
    template's hexahedra ``(k, 8, 3)`` in sixths of the cell (``None`` for no marks)."""
    canon = {CORNER: _corner_template(), EDGE: _edge_template(), FACE: _face_template(),
             WHOLE: _whole_template()}
    valid = np.zeros(256, dtype=bool)
    valid[0] = True
    local: list[np.ndarray | None] = [None] * 256
    for pattern, hexes in canon.items():
        h = np.asarray(hexes, dtype=np.int64)
        for perm, flip in _symmetries():
            p = _map_pattern(pattern, perm, flip)
            if valid[p]:
                continue
            w = h[..., list(perm)]
            w = np.where(np.asarray(flip, dtype=bool), 6 - w, w)
            valid[p] = True
            local[p] = w
    return valid, local


@lru_cache(maxsize=1)
def completions() -> np.ndarray:
    """Per pattern the valid pattern with the fewest marks that holds it (itself if valid)."""
    valid = tables()[0]
    ok = np.flatnonzero(valid)
    count = np.array([bin(q).count("1") for q in ok])
    out = np.empty(256, dtype=np.int64)
    for p in range(256):
        holds = (ok & p) == p
        out[p] = ok[holds][count[holds].argmin()]
    return out


def patterns(marked, cells) -> np.ndarray:
    """Pattern of marked corners of ``cells`` ``(m, 3)`` (lower corner node indices) in the
    node grid ``marked``."""
    out = np.zeros(len(cells), dtype=np.int64)
    for b, o in enumerate(_OFFSET):
        c = cells + o
        out |= marked[c[:, 0], c[:, 1], c[:, 2]].astype(np.int64) << b
    return out


def close_marks(marked, cells) -> np.ndarray:
    """Give each of ``cells`` whose pattern has no template the fewest marks more that make
    one (:func:`completions`), until none is left; ``marked`` (node grid, bool) is changed in
    place and returned."""
    valid, full = tables()[0], completions()
    for _ in range(10_000):
        pats = patterns(marked, cells)
        bad = ~valid[pats]
        if not bad.any():
            return marked
        add = full[pats[bad]] & ~pats[bad]
        for b, o in enumerate(_OFFSET):
            c = cells[bad][(add >> b & 1).astype(bool)] + o
            marked[c[:, 0], c[:, 1], c[:, 2]] = True
    raise RuntimeError("the marks do not settle")                # pragma: no cover


def template_hexes(cells, pats) -> np.ndarray:
    """Hexahedra ``(k, 8, 3)`` of ``cells`` ``(m, 3)`` with the patterns ``pats`` (none may be
    whole: those are split by the caller), as node coordinates in sixths of a cell."""
    local = tables()[1]
    out = []
    for p in np.unique(pats):
        at = cells[pats == p] * 6
        if p == 0:
            out.append(at[:, None, :] + _HEX[None, :, :] * 6)
            continue
        t = local[int(p)]
        out.append((at[:, None, None, :] + t[None]).reshape(-1, 8, 3))
    return np.concatenate(out) if out else np.zeros((0, 8, 3), dtype=np.int64)
