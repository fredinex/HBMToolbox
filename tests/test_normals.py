"""Tools.normals: the surface normal at nodes of shells and of solids' free faces."""

from __future__ import annotations

import itertools

import numpy as np
from HBMToolbox import DynaParser
from HBMToolbox.Tools import surface_normals

_TAIL = ("*PART\nA\n" + f"{1:10d}{1:10d}{1:10d}\n"
         "*PART\nB\n" + f"{2:10d}{1:10d}{1:10d}\n"
         "*SECTION_SOLID\n" + f"{1:10d}{1:10d}\n"
         "*MAT_ELASTIC\n" + f"{1:10d}{7.8e-9:10.3g}{210000.0:10.6g}{0.3:10.3g}\n*END\n")


def _grid(n, size=1.0, origin=(0.0, 0.0, 0.0), first=1):
    """Node ids and coordinates of an (n+1)^3 lattice, and the id function."""
    def nid(i, j, k):
        return first + i + (n + 1) * (j + (n + 1) * k)
    nodes = {nid(i, j, k): (origin[0] + i * size, origin[1] + j * size, origin[2] + k * size)
             for k in range(n + 1) for j in range(n + 1) for i in range(n + 1)}
    return nodes, nid


def _hexes(n, nid, pid=1, first_eid=1, lo=0, hi=None):
    out, eid = [], first_eid
    for k, j, i in itertools.product(range(lo, hi or n), repeat=3):
        c = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
             nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
             nid(i, j + 1, k + 1)]
        out.append((eid, pid, c))
        eid += 1
    return out


def _deck(nodes, solids=(), shells=()) -> DynaParser.Deck:
    text = "*KEYWORD\n*NODE\n" + "".join(
        f"{n:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for n, (x, y, z) in nodes.items())
    if solids:
        text += "*ELEMENT_SOLID\n" + "".join(
            f"{e:8d}{p:8d}" + "".join(f"{v:8d}" for v in c) + "\n" for e, p, c in solids)
    if shells:
        text += "*ELEMENT_SHELL\n" + "".join(
            f"{e:8d}{p:8d}" + "".join(f"{v:8d}" for v in c) + "\n" for e, p, c in shells)
    text += _TAIL.replace("*SECTION_SOLID", "*SECTION_SHELL\n" + f"{1:10d}{2:10d}\n*SECTION_SOLID")
    return DynaParser.read_string(text)


def _unit(*v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def test_hex_block_face_edge_corner_and_inside() -> None:
    nodes, nid = _grid(2)
    deck = _deck(nodes, solids=_hexes(2, nid))
    asked = [nid(1, 1, 0), nid(1, 0, 0), nid(0, 0, 0), nid(2, 2, 2), nid(1, 1, 1)]
    result = surface_normals(deck, asked)
    assert len(result) == 5
    n = result.of
    assert np.allclose(n([nid(1, 1, 0)])[0], (0, 0, -1))
    assert np.allclose(n([nid(1, 0, 0)])[0], _unit(0, -1, -1))
    assert np.allclose(n([nid(0, 0, 0)])[0], _unit(-1, -1, -1))
    assert np.allclose(n([nid(2, 2, 2)])[0], _unit(1, 1, 1))
    assert not result.on_surface[list(result.ids).index(nid(1, 1, 1))]
    assert np.allclose(n([nid(1, 1, 1), 9999]), 0.0)


def test_inverted_elements_still_point_outward() -> None:
    nodes, nid = _grid(1)
    flipped = [(e, p, c[4:] + c[:4]) for e, p, c in _hexes(1, nid)]   # turned inside out
    deck = _deck(nodes, solids=flipped)
    assert np.allclose(surface_normals(deck, [nid(1, 1, 1)]).of([nid(1, 1, 1)])[0],
                       _unit(1, 1, 1))


def test_tet_block() -> None:
    # the cube split into five tets, written N1 N2 N3 N3 N4 N4 N4 N4
    nodes, nid = _grid(1)
    a, b, c, d = nid(0, 0, 0), nid(1, 0, 0), nid(1, 1, 0), nid(0, 1, 0)
    e, f, g, h = nid(0, 0, 1), nid(1, 0, 1), nid(1, 1, 1), nid(0, 1, 1)
    tets = [(a, b, d, e), (b, c, d, g), (b, e, f, g), (d, e, g, h), (b, d, e, g)]
    solids = [(i + 1, 1, [t[0], t[1], t[2], t[2], t[3], t[3], t[3], t[3]])
              for i, t in enumerate(tets)]
    deck = _deck(nodes, solids=solids)
    result = surface_normals(deck, list(nodes))
    assert result.on_surface.all()
    for node, xyz in nodes.items():
        assert np.dot(result.of([node])[0], np.array(xyz) - 0.5) > 0.0


def test_a_glued_interface_between_two_parts_is_not_surface() -> None:
    nodes, nid = _grid(2)
    solids = _hexes(2, nid, pid=1, lo=0, hi=2)
    for e, (eid, _p, c) in enumerate(solids):
        k = (eid - 1) // 4
        solids[e] = (eid, 1 if k == 0 else 2, c)
    deck = _deck(nodes, solids=solids)
    inside = nid(1, 1, 1)                      # on the plane between the parts, inside
    result = surface_normals(deck, [inside, nid(1, 1, 0), nid(1, 1, 2), nid(0, 1, 1)])
    assert not result.on_surface[list(result.ids).index(inside)]
    assert np.allclose(result.of([nid(1, 1, 0)])[0], (0, 0, -1))
    assert np.allclose(result.of([nid(1, 1, 2)])[0], (0, 0, 1))
    assert np.allclose(result.of([nid(0, 1, 1)])[0], (-1, 0, 0))


def _plate(n=2, z=0.0, first=1):
    nodes = {first + i + (n + 1) * j: (float(i), float(j), z)
             for j in range(n + 1) for i in range(n + 1)}
    quads = [(1 + i + n * j, 1,
              [first + i + (n + 1) * j, first + i + 1 + (n + 1) * j,
               first + i + 1 + (n + 1) * (j + 1), first + i + (n + 1) * (j + 1)])
             for j in range(n) for i in range(n)]
    return nodes, quads


def test_a_plate_with_reversed_elements_is_coherent() -> None:
    nodes, quads = _plate(3)
    for index in (1, 4, 5):                         # wound the other way
        e, p, c = quads[index]
        quads[index] = (e, p, c[::-1])
    deck = _deck(nodes, shells=quads)
    result = surface_normals(deck, list(nodes))
    assert result.on_surface.all()
    first = np.array([0, 0, 1.0])
    # the first element (counter-clockwise from +z) decides an open plate
    assert np.allclose(np.abs(result.normals), np.abs(first))
    assert np.allclose(result.normals, result.normals[0])
    assert np.allclose(result.normals[0], first)


def _box_shells(flip=()):
    nodes, nid = _grid(1)
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    # bottom corners counter-clockwise from above, then the top ones above them
    corner = [nid(i, j, k) for k in (0, 1) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
    shells = []
    for e, f in enumerate(faces, start=1):
        c = [corner[v] for v in f]
        shells.append((e, 1, c[::-1] if e in flip else c))
    return nodes, nid, shells


def test_a_closed_shell_box_points_outward_by_its_volume() -> None:
    for flip in ((), (1, 2, 3, 4, 5, 6), (2, 5)):
        nodes, nid, shells = _box_shells(flip)
        deck = _deck(nodes, shells=shells)
        result = surface_normals(deck, list(nodes))
        # all faces wound inward is the same patch, turned: the volume says outward
        for node, xyz in nodes.items():
            assert np.dot(result.of([node])[0], np.array(xyz) - 0.5) > 0.0


def test_an_open_shell_follows_towards() -> None:
    nodes, quads = _plate(2)
    deck = _deck(nodes, shells=quads)
    up = surface_normals(deck, list(nodes), towards=(1, 1, 10))
    down = surface_normals(deck, list(nodes), towards=(1, 1, -10))
    assert np.allclose(up.normals[:, 2], 1.0)
    assert np.allclose(down.normals[:, 2], -1.0)


def test_a_shell_skin_on_a_solid_agrees_with_the_solid() -> None:
    nodes, nid = _grid(1)
    solids = _hexes(1, nid)
    top = [nid(0, 0, 1), nid(1, 0, 1), nid(1, 1, 1), nid(0, 1, 1)]   # counter-clockwise: up
    for towards, wound in ((None, top), ((0.5, 0.5, -9.0), top[::-1])):
        deck = _deck(nodes, solids=solids, shells=[(1, 2, wound)])
        result = surface_normals(deck, [nid(1, 1, 1)], towards=towards)
        got = result.of([nid(1, 1, 1)])[0]       # the shell adds to the solid's top face
        assert (got > 0).all() and got[2] > got[0]
