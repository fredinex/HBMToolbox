"""HBMToolbox.Tools.KrigingInterpolator -- dual-kriging mesh morphing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
from HBMToolbox.Tools import KrigingControlPoints, KrigingInterpolator, kriging


def _grid_part(deck: Deck, pid: int, n: int, z: float, *, nid0: int, eid0: int) -> None:
    """Add an ``n x n``-quad flat shell grid at height ``z`` as part ``pid``."""
    g = {}
    nid = nid0
    for j in range(n + 1):
        for i in range(n + 1):
            g[(i, j)] = nid
            deck.add_node(nid, [float(i), float(j), z])
            nid += 1
    part = deck.add_part(pid)
    part.secid = 1
    eid = eid0
    for j in range(n):
        for i in range(n):
            deck.add_element_shell(
                eid, pid, [g[(i, j)], g[(i + 1, j)], g[(i + 1, j + 1)], g[(i, j + 1)]])
            eid += 1


def _model() -> Deck:
    """A 4x4 flat shell part 5 over [0,4]^2 at z=0."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    _grid_part(deck, 5, 4, 0.0, nid0=1, eid0=1)
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


# corners of the [0,4]^2 patch, used as control points
_CORNERS = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], dtype=float)


def test_affine_motion_reproduced_everywhere() -> None:
    # a rigid translation of the control points must be reproduced exactly by the
    # affine drift -- at the control points and anywhere in between
    deck = _model()
    cur = _CORNERS + [3.0, -1.0, 2.0]
    krig = KrigingInterpolator(deck).add_part(5).addControlPoints(_CORNERS, cur)
    assert np.allclose(krig.displacement([[2, 2, 0]])[0], [3.0, -1.0, 2.0])
    assert np.allclose(krig.displacement(_CORNERS), cur - _CORNERS)


def test_interpolates_control_points_exactly() -> None:
    # with nugget 0 the field is exact at the control points for a non-affine motion
    deck = _model()
    cur = _CORNERS.copy()
    cur[2] += [0.0, 0.0, 5.0]                    # pull one corner up in z
    krig = KrigingInterpolator(deck).add_part(5).addControlPoints(_CORNERS, cur)
    assert np.allclose(krig.displacement(_CORNERS), cur - _CORNERS, atol=1e-9)


def test_run_returns_kriged_parts_only_and_leaves_input_untouched() -> None:
    deck = _model()
    before = deck.graph.node_coordinates(1).copy()
    cur = _CORNERS + [3.0, 1.0, 0.0]
    out = KrigingInterpolator(deck).add_part(5).addControlPoints(_CORNERS, cur).run()

    assert sorted(out.graph.parts) == [5]
    assert np.allclose(out.graph.node_coordinates(1), before + [3.0, 1.0, 0.0])
    # the source deck is not modified
    assert np.allclose(deck.graph.node_coordinates(1), before)
    # the result is a valid, re-readable deck
    from HBMToolbox import DynaParser
    assert DynaParser.read_string(out.write_string()) is not None


def test_control_points_container_is_reusable() -> None:
    cp = KrigingControlPoints().add(_CORNERS, _CORNERS + [1.0, 0.0, 0.0])
    assert len(cp) == 4
    assert np.allclose(cp.displacement, [1.0, 0.0, 0.0])

    deck = _model()
    krig = KrigingInterpolator(deck, control=cp).add_part(5)
    assert np.allclose(krig.displacement([[2, 2, 0]])[0], [1.0, 0.0, 0.0])
    # extend merges a second batch
    cp.extend(KrigingControlPoints().add([[2, 2, 0]], [[2, 2, 1]]))
    assert len(cp) == 5


def test_add_control_nodes_pulls_initial_from_deck() -> None:
    deck = _model()
    cur = _CORNERS + [0.0, 0.0, 1.0]
    # corner node ids of the 4x4 grid: 1, 5, 25, 21
    krig = KrigingInterpolator(deck).add_part(5).addControlNodes([1, 5, 25, 21], cur)
    assert np.allclose(krig.control.initial, _CORNERS)
    assert np.allclose(krig.displacement([[2, 2, 0]])[0], [0.0, 0.0, 1.0])


def test_cubic_kernel_also_interpolates() -> None:
    deck = _model()
    cur = _CORNERS.copy()
    cur[1] += [0.0, 0.0, 3.0]
    krig = (KrigingInterpolator(deck).add_part(5)
            .addControlPoints(_CORNERS, cur).setCovariance("cubic"))
    assert np.allclose(krig.displacement(_CORNERS), cur - _CORNERS, atol=1e-9)


def _two_adjacent_parts() -> Deck:
    """Two quads sharing an edge: part 5 (left) and part 4 (right), shared n2,n5."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    coords = {1: (0, 0), 2: (1, 0), 3: (2, 0), 4: (0, 1), 5: (1, 1), 6: (2, 1)}
    for nid, (x, y) in coords.items():
        deck.add_node(nid, [float(x), float(y), 0.0])
    deck.add_part(5, "left").secid = 1
    deck.add_element_shell(1, 5, [1, 2, 5, 4])
    deck.add_part(4, "right").secid = 1
    deck.add_element_shell(2, 4, [2, 3, 6, 5])
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def test_add_meshed_points_finds_shared_interface() -> None:
    deck = _two_adjacent_parts()
    cp = KrigingControlPoints().addMeshedPoints(deck.graph, [5])
    # nodes 2 and 5 are shared between part 5 (kriged) and part 4 (not kriged)
    assert cp.interface_nodes == [2, 5]
    assert len(cp) == 2
    # they are pinned: zero prescribed displacement
    assert np.allclose(cp.displacement, 0.0)
    assert np.allclose(cp.initial, [[1, 0, 0], [1, 1, 0]])


def test_meshed_points_pin_boundary_during_morph() -> None:
    deck = _two_adjacent_parts()
    cp = KrigingControlPoints().addMeshedPoints(deck.graph, [5])     # pin n2, n5
    # plus a prescribed motion on the two free corners of part 5 (n1, n4 -> +z)
    cp.add([[0, 0, 0], [0, 1, 0]], [[0, 0, 1], [0, 1, 1]])
    out = KrigingInterpolator(deck, control=cp).add_part(5).run()

    assert sorted(out.graph.parts) == [5]
    # the interface nodes stayed put; the prescribed corners moved exactly
    assert np.allclose(out.graph.node_coordinates(2), [1, 0, 0])
    assert np.allclose(out.graph.node_coordinates(5), [1, 1, 0])
    assert np.allclose(out.graph.node_coordinates(1), [0, 0, 1])
    assert np.allclose(out.graph.node_coordinates(4), [0, 1, 1])


def test_add_meshed_points_current_from_target_graph() -> None:
    # the interface nodes' deformed positions are read from a target model by id
    deck = _two_adjacent_parts()
    target = _two_adjacent_parts()
    for nid in (2, 5):                               # move the shared nodes in the target
        target.geometry.translate([0.0, 0.0, 1.0], node_ids=[nid])

    cp = KrigingControlPoints().addMeshedPoints(deck.graph, [5], current=target.graph)
    assert cp.interface_nodes == [2, 5]
    assert np.allclose(cp.displacement, [0.0, 0.0, 1.0])     # initial->target motion


def test_morph_with_node_ids_moves_only_those_nodes() -> None:
    deck = _two_adjacent_parts()
    cur = np.array([[1, 0, 1], [1, 1, 1]], float)           # move n2, n5 up
    krig = (KrigingInterpolator(deck)
            .add_part(5).addControlNodes([2, 5], cur).setCovariance(drift="constant"))
    # morph a wider deck but only the kriged part's nodes (1,2,4,5)
    out = deck.reduce(parts=[5, 4])
    krig.morph(out, node_ids=deck.graph.part_mesh([5])[1])

    assert sorted(out.graph.parts) == [4, 5]
    assert np.allclose(out.graph.node_coordinates(2), [1, 0, 1])   # interface moved
    # node 3 is part 4 only and not in the filter -> stays at its initial position
    assert np.allclose(out.graph.node_coordinates(3), [2, 0, 0])


def test_underdetermined_drift_does_not_raise() -> None:
    # 2 control points with affine drift (4 terms): min-norm lstsq still interpolates
    deck = _two_adjacent_parts()
    cur = np.array([[1, 0, 2], [1, 1, 2]], float)
    krig = KrigingInterpolator(deck).add_part(5).addControlNodes([2, 5], cur)
    assert np.allclose(krig.displacement([[1, 0, 0], [1, 1, 0]]), [[0, 0, 2], [0, 0, 2]])


def test_add_meshed_points_no_neighbour_is_empty() -> None:
    deck = _model()                                  # a single part, no neighbours
    cp = KrigingControlPoints().addMeshedPoints(deck.graph, [5])
    assert cp.interface_nodes == []
    assert len(cp) == 0


_TIED_MODEL = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
      11             1.0             0.0             0.0
      12             2.0             0.0             0.0
      13             2.0             1.0             0.0
      14             1.0             1.0             0.0
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       4      11      12      13      14
*PART
left
         5         1
*PART
right
         4         1
*SECTION_SHELL
         1         2
*SET_NODE
       100
         2         3
*SET_PART
       200
         4
*CONTACT_TIED_NODES_TO_SURFACE
       100       200         4         2

*END
"""


def test_add_tied_points_uses_nearest_master_nodes() -> None:
    from HBMToolbox.DynaParser import read_string

    model = read_string(_TIED_MODEL)
    target = read_string(_TIED_MODEL)
    target.geometry.translate([0.0, 0.0, 1.0], node_ids=[11, 12, 13, 14])   # lift master

    cp = KrigingControlPoints().addTiedPoints(model, [5], target.graph)
    # slaves 2,3 (part 5) tie to master part 4; nearest master nodes are 11, 14
    assert cp.tied_nodes == [11, 14]
    assert np.allclose(cp.initial, [[1, 0, 0], [1, 1, 0]])
    assert np.allclose(cp.displacement, [[0, 0, 1], [0, 0, 1]])


def test_tied_points_morph_follows_master() -> None:
    from HBMToolbox.DynaParser import read_string

    model = read_string(_TIED_MODEL)
    target = read_string(_TIED_MODEL)
    target.geometry.translate([0.0, 0.0, 1.0], node_ids=[11, 12, 13, 14])

    cp = KrigingControlPoints().addTiedPoints(model, [5], target.graph)
    out = KrigingInterpolator(model, control=cp).add_part(5).run()
    # the tied slave nodes (coincident with the masters) follow the master motion
    assert np.allclose(out.graph.node_coordinates(2), [1, 0, 1])
    assert np.allclose(out.graph.node_coordinates(3), [1, 1, 1])


def test_add_tied_points_through_nested_node_set_add() -> None:
    # slave is a *SET_NODE_ADD wrapping the *SET_NODE of part 5's boundary nodes
    from HBMToolbox.DynaParser import read_string

    nested = _TIED_MODEL.replace(
        "*SET_NODE\n       100\n         2         3\n",
        "*SET_NODE\n       100\n         2         3\n"
        "*SET_NODE_ADD\n       101\n       100\n",
    ).replace(
        "       100       200         4         2",
        "       101       200         4         2",          # contact slave -> the ADD set
    )
    model = read_string(nested)
    target = read_string(nested)
    target.geometry.translate([0.0, 0.0, 1.0], node_ids=[11, 12, 13, 14])

    cp = KrigingControlPoints().addTiedPoints(model, [5], target.graph)
    assert cp.tied_nodes == [11, 14]                          # resolved through the ADD set
    assert np.allclose(cp.displacement, [[0, 0, 1], [0, 0, 1]])


def test_add_tied_points_no_relevant_contact_is_empty() -> None:
    from HBMToolbox.DynaParser import read_string

    model = read_string(_TIED_MODEL)
    # part 4's nodes are the master side, not a tied slave -> nothing for part 4
    cp = KrigingControlPoints().addTiedPoints(model, [4], model.graph)
    assert cp.tied_nodes == []
    assert len(cp) == 0


def _contact_model() -> str:
    """A kriged plate (part 5, z=1) above a fixed master plate (part 4, z=0).

    Returns the deck text. A ``*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE`` ties slave
    part 5 to master part 4 (both by part id, STYP=3). The master is one big quad
    spanning [-1,5]^2 so every slave node projects inside it.
    """
    def f8i(v):
        return f"{int(v):>8d}"

    def f16f(v):
        return f"{float(v):>16}"

    def f10i(v):
        return f"{int(v):>10d}"

    lines = ["*KEYWORD", "*NODE"]
    for j in range(5):                       # slave grid 1..25 at z=1 over [0,4]^2
        for i in range(5):
            nid = 1 + j * 5 + i
            lines.append(f8i(nid) + f16f(i) + f16f(j) + f16f(1.0))
    for nid, (x, y) in zip(range(101, 105), [(-1, -1), (5, -1), (5, 5), (-1, 5)],
                           strict=True):
        lines.append(f8i(nid) + f16f(x) + f16f(y) + f16f(0.0))     # master quad at z=0
    lines.append("*ELEMENT_SHELL")
    eid = 1
    for j in range(4):
        for i in range(4):
            n = 1 + j * 5 + i
            lines.append("".join(f8i(v) for v in (eid, 5, n, n + 1, n + 6, n + 5)))
            eid += 1
    lines.append("".join(f8i(v) for v in (100, 4, 101, 102, 103, 104)))
    lines += ["*SECTION_SHELL", f10i(1) + f10i(2),
              "*PART", "slave", f10i(5) + f10i(1),
              "*PART", "master", f10i(4) + f10i(1),
              "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
              f10i(5) + f10i(4) + f10i(3) + f10i(3), "",
              "*END", ""]
    return "\n".join(lines)


# control points away from the slave plate that prescribe a rigid drop of 3 in z
_DRIVERS_INIT = np.array([[-2, -2, 1], [6, -2, 1], [6, 6, 1], [-2, 6, 1]], float)
_DRIVERS_CUR = _DRIVERS_INIT + [0.0, 0.0, -3.0]


def _slave_zmin(out: Deck) -> float:
    return min(float(out.graph.node_coordinates(n)[2]) for n in range(1, 26))


def test_without_enforcement_slave_penetrates_master() -> None:
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_contact_model()))
           .add_part(5).addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR).run())
    # the unconstrained field drops the whole plate by 3 -> straight through z=0
    assert _slave_zmin(out) < -1.9


def test_enforce_contacts_keeps_slave_above_master() -> None:
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_contact_model()))
           .add_part(5).addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
           .enforceContacts(substeps=12).run())
    # the active-set projection rests the plate on the master surface (z=0)
    assert _slave_zmin(out) > -1e-2
    # and it really moved down to the surface (not left floating at z=1)
    assert _slave_zmin(out) < 0.05


def test_enforce_contacts_offset_keeps_a_gap() -> None:
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_contact_model()))
           .add_part(5).addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
           .enforceContacts(substeps=12, offset=0.1).run())
    # a positive offset maintains a gap above the master surface
    assert _slave_zmin(out) > 0.05


def _f8i(v):
    return f"{int(v):>8d}"


def _f16f(v):
    return f"{float(v):>16}"


def _f10i(v):
    return f"{int(v):>10d}"


def _slave_grid_lines(z: float):
    """A 5x5 slave node grid (ids 1..25) at height ``z`` over [0,4]^2 + its shells."""
    nodes = ["*NODE"]
    for j in range(5):
        for i in range(5):
            nodes.append(_f8i(1 + j * 5 + i) + _f16f(i) + _f16f(j) + _f16f(z))
    shells = ["*ELEMENT_SHELL"]
    eid = 1
    for j in range(4):
        for i in range(4):
            n = 1 + j * 5 + i
            shells.append("".join(_f8i(v) for v in (eid, 5, n, n + 1, n + 6, n + 5)))
            eid += 1
    return nodes, shells


def test_enforce_contacts_solid_master_free_faces() -> None:
    # the master is a solid block (part 4); its top face at z=0 must stop the plate
    from HBMToolbox.DynaParser import read_string

    nodes, shells = _slave_grid_lines(1.0)
    corners = [(-1, -1), (5, -1), (5, 5), (-1, 5)]          # block footprint [-1,5]^2
    for nid, (x, y) in zip(range(101, 105), corners, strict=True):   # bottom z=-1
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(-1.0))
    for nid, (x, y) in zip(range(105, 109), corners, strict=True):   # top face z=0
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(0.0))
    text = "\n".join(
        ["*KEYWORD", *nodes, *shells,
         "*ELEMENT_SOLID",
         "".join(_f8i(v) for v in (100, 4, 101, 102, 103, 104, 105, 106, 107, 108)),
         "*SECTION_SHELL", _f10i(1) + _f10i(2), "*SECTION_SOLID", _f10i(2) + _f10i(1),
         "*PART", "slave", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(2),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])

    init = np.array([[-2, -2, 1], [6, -2, 1], [6, 6, 1], [-2, 6, 1]], float)
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(init, init + [0, 0, -3]).enforceContacts(substeps=12).run())
    assert _slave_zmin(out) > -1e-2           # the solid free faces stopped the plate
    assert _slave_zmin(out) < 0.05            # and it really came down to rest on top


def test_enforce_contacts_initially_touching_node_moves_freely() -> None:
    # a slave that starts on the master (gap 0) takes the side it first moves to, so
    # a prescribed push downward is followed freely rather than wrongly blocked
    from HBMToolbox.DynaParser import read_string

    nodes, shells = _slave_grid_lines(0.0)                  # slave coincident with z=0
    for nid, (x, y) in zip(range(101, 105), [(-1, -1), (5, -1), (5, 5), (-1, 5)],
                           strict=True):
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(0.0))   # flat master at z=0
    text = "\n".join(
        ["*KEYWORD", *nodes, *shells,
         "".join(_f8i(v) for v in (100, 4, 101, 102, 103, 104)),
         "*SECTION_SHELL", _f10i(1) + _f10i(2),
         "*PART", "slave", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(1),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])

    init = np.array([[-2, -2, 0], [6, -2, 0], [6, 6, 0], [-2, 6, 0]], float)
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(init, init + [0, 0, -2]).enforceContacts(substeps=12).run())
    # every node followed the prescribed drop to ~ -2 (not pinned at the surface)
    assert max(float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)) < -1.9


def _plate_between_masters(masters) -> str:
    """The slave plate (part 5, z=1) with one flat shell master per z in ``masters``,
    each in its own surface-to-surface contact card, in the given order."""
    nodes, shells = _slave_grid_lines(1.0)
    parts, cons = [], []
    for k, zm in enumerate(masters):
        base, pid = 101 + 10 * k, 14 + 10 * k
        for nid, (x, y) in zip(range(base, base + 4), [(-1, -1), (5, -1), (5, 5), (-1, 5)],
                               strict=True):
            nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(zm))
        shells.append("".join(_f8i(v) for v in (100 + k, pid, base, base + 1, base + 2, base + 3)))
        parts += ["*PART", f"m{k}", _f10i(pid) + _f10i(1)]
        cons += ["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
                 _f10i(5) + _f10i(pid) + _f10i(3) + _f10i(3), ""]
    return "\n".join(["*KEYWORD", *nodes, *shells, "*SECTION_SHELL", _f10i(1) + _f10i(2),
                      "*PART", "slave", _f10i(5) + _f10i(1), *parts, *cons, "*END", ""])


_PLATE_INIT = np.array([[-2, -2, 1], [6, -2, 1], [6, 6, 1], [-2, 6, 1]], float)


@pytest.mark.parametrize("masters", [[0.0, 2.0], [2.0, 0.0]])
def test_enforce_contacts_each_contact_holds_only_its_own_penetration(masters) -> None:
    # a plate between two masters pushed down by 3 rests on the lower one, whatever
    # the order of the contact cards: the upper master must not re-target the node
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_plate_between_masters(masters)))
           .add_part(5).addControlPoints(_PLATE_INIT, _PLATE_INIT + [0, 0, -3])
           .enforceContacts(substeps=12).run())
    zs = [float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)]
    assert min(zs) > -1e-2 and max(zs) < 1e-2


@pytest.mark.parametrize("substeps", [4, 40])
def test_enforce_contacts_is_frictionless(substeps) -> None:
    # a plate moved by (+1, 0, -3) onto a flat master slides the full +1 in x, however
    # finely the motion is substepped
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_plate_between_masters([0.0])))
           .add_part(5).addControlPoints(_PLATE_INIT, _PLATE_INIT + [1, 0, -3])
           .enforceContacts(substeps=substeps).run())
    c = out.graph.node_coordinates(13)
    assert abs(float(c[0]) - 3.0) < 1e-2 and abs(float(c[2])) < 1e-2


def test_enforce_contacts_separation_releases_node() -> None:
    # a slave plate slides under a ridge (∧) master: nodes penetrate near the ridge
    # mid-transit, then the prescribed motion carries them clear -> they must release
    # and end at their free height, not stay glued on the ridge
    from HBMToolbox.DynaParser import read_string

    nodes = ["*NODE"]
    for j in range(5):                                      # slave plate at z=0.9, x in [-2,-1]
        for i in range(2):
            nodes.append(_f8i(1 + j * 2 + i) + _f16f(-2.0 + i) + _f16f(j) + _f16f(0.9))
    ridge = {201: (-2, -1, 0), 202: (0, -1, 1), 203: (2, -1, 0),
             204: (-2, 5, 0), 205: (0, 5, 1), 206: (2, 5, 0)}   # ridge at x=0, z=1
    for nid, (x, y, z) in ridge.items():
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(z))
    shells = ["*ELEMENT_SHELL"]
    for j in range(4):
        n = 1 + j * 2
        shells.append("".join(_f8i(v) for v in (j + 1, 5, n, n + 1, n + 3, n + 2)))
    shells.append("".join(_f8i(v) for v in (100, 4, 201, 202, 205, 204)))
    shells.append("".join(_f8i(v) for v in (101, 4, 202, 203, 206, 205)))
    text = "\n".join(
        ["*KEYWORD", *nodes, *shells,
         "*SECTION_SHELL", _f10i(1) + _f10i(2),
         "*PART", "slave", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(1),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])

    init = np.array([[-2, 0, 0.9], [-1, 0, 0.9], [-2, 4, 0.9], [-1, 4, 0.9]], float)
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(init, init + [3, 0, 0]).enforceContacts(substeps=20).run())
    zs = [float(out.graph.node_coordinates(n)[2]) for n in range(1, 11)]
    xs = [float(out.graph.node_coordinates(n)[0]) for n in range(1, 11)]
    assert max(xs) > 0.9                       # the plate did slide across (past the ridge)
    assert max(zs) < 0.97                       # and released: not glued up on the ridge (~1)
    assert min(zs) > 0.88                       # back to ~ its free height 0.9


def test_enforce_contacts_ignores_slaves_that_are_control_points() -> None:
    # A slave whose motion is prescribed by a control point cannot be projected: doing
    # so appended a second control row at the same initial position with a conflicting
    # target, making the dual system singular -- the min-norm fallback then blew the
    # morph up (nodes flung far past both the target and the master surface).
    from HBMToolbox.DynaParser import read_string

    text = _contact_model()
    # every slave node is a control point too, driven straight through the master
    ids = list(range(1, 26))
    init = np.array([read_string(text).graph.node_coordinates(n) for n in ids], float)
    krig = (KrigingInterpolator(read_string(text)).add_part(5)
            .addControlNodes(ids, init + [0, 0, -3]).enforceContacts(substeps=12))
    out = krig.run()

    zs = np.array([float(out.graph.node_coordinates(n)[2]) for n in ids])
    # the prescribed motion wins (it is the interface tying the part to the model),
    # and above all the field stays sane instead of exploding
    assert np.allclose(zs, -2.0, atol=1e-6)


def test_the_contact_loop_evaluates_the_field_in_bounded_blocks(monkeypatch) -> None:
    """The active-set loop evaluates the field on *every* morphed node, twice a pass.
    Unchunked that is one M x N kernel matrix per call -- 1.4 GB for a 120 000-node
    part on 1 500 control points, where the chunk holds it to 98 MB -- so it has to
    go through the blocked path, not straight at ``_eval_block``."""
    from HBMToolbox.DynaParser import read_string

    monkeypatch.setattr(kriging, "_EVAL_CHUNK", 8)
    blocks = []
    original = kriging.KrigingField._eval_block
    monkeypatch.setattr(kriging.KrigingField, "_eval_block",
                        lambda self, q: (blocks.append(len(q)), original(self, q))[1])

    out = (KrigingInterpolator(read_string(_contact_model()))
           .add_part(5).addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
           .enforceContacts(substeps=2).run())

    assert _slave_zmin(out) > -1e-2                   # it still does its job
    # the 25 slave nodes are evaluated 8 at a time, never in one 25-row block
    assert blocks and max(blocks) <= 8


def _single_surface_model() -> str:
    """Same geometry as `_contact_model`, but a single-surface self-contact over a
    ``*SET_PART_ADD`` holding both the kriged part 5 and the master part 4 (no master
    side on the contact card) -- the common HBM setup."""
    f8i = lambda v: f"{int(v):>8d}"      # noqa: E731
    f16f = lambda v: f"{float(v):>16}"   # noqa: E731
    f10i = lambda v: f"{int(v):>10d}"    # noqa: E731
    lines = ["*KEYWORD", "*NODE"]
    for j in range(5):
        for i in range(5):
            lines.append(f8i(1 + j * 5 + i) + f16f(i) + f16f(j) + f16f(1.0))
    for nid, (x, y) in zip(range(101, 105), [(-1, -1), (5, -1), (5, 5), (-1, 5)],
                           strict=True):
        lines.append(f8i(nid) + f16f(x) + f16f(y) + f16f(0.0))
    lines.append("*ELEMENT_SHELL")
    eid = 1
    for j in range(4):
        for i in range(4):
            n = 1 + j * 5 + i
            lines.append("".join(f8i(v) for v in (eid, 5, n, n + 1, n + 6, n + 5)))
            eid += 1
    lines.append("".join(f8i(v) for v in (100, 4, 101, 102, 103, 104)))
    lines += ["*SECTION_SHELL", f10i(1) + f10i(2),
              "*PART", "slave", f10i(5) + f10i(1),
              "*PART", "master", f10i(4) + f10i(1),
              # SET_PART_ADD 20 = union of part-sets 10 ({4}) and 11 ({5})
              "*SET_PART", f10i(10), f10i(4),
              "*SET_PART", f10i(11), f10i(5),
              "*SET_PART_ADD", f10i(20), f10i(10) + f10i(11),
              # single-surface contact: SURFA=20 (part set, STYP=2), no master side
              "*CONTACT_AUTOMATIC_SINGLE_SURFACE",
              f10i(20) + " " * 10 + f10i(2), "", "*END", ""]
    return "\n".join(lines)


def test_enforce_contacts_single_surface_set_part_add() -> None:
    # a single-surface contact (one SET_PART_ADD side, no master) must still stop the
    # kriged part 5 penetrating its set neighbour part 4
    from HBMToolbox.DynaParser import read_string

    text = _single_surface_model()
    init = np.array([[-2, -2, 1], [6, -2, 1], [6, 6, 1], [-2, 6, 1]], float)
    cur = init + [0, 0, -3]

    # the contact is resolved (was previously skipped for lack of a master side)
    krig = KrigingInterpolator(read_string(text)).add_part(5).addControlPoints(init, cur)
    assert len(krig._build_contact_surfaces()) == 1

    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(init, cur).enforceContacts(substeps=12).run())
    assert _slave_zmin(out) > -1e-2           # rests on the set-neighbour surface
    assert _slave_zmin(out) < 0.05


def test_master_surface_pruned_matches_brute() -> None:
    # the centroid-k-d-tree pruned closest-point search must be bit-identical to the
    # brute-force search (same xyz, signed distance and normal -- incl. tie-breaks)
    from HBMToolbox.Tools.kriging import _MasterSurface

    for seed in range(5):
        rng = np.random.default_rng(seed)
        coords = {i + 1: rng.normal(size=3) for i in range(600)}
        tris = [tuple(int(v) for v in rng.integers(1, 601, size=3)) for _ in range(2000)]
        tris = [t for t in tris if len(set(t)) == 3]      # drop collapsed triangles
        surf = _MasterSurface(tris)
        assert len(surf.tri_nids) > 256                   # exercises the pruned path
        pts = rng.normal(size=(300, 3))
        resolve = lambda nid, c=coords: c[int(nid)]       # noqa: E731
        verts = surf._vertices(resolve)
        a, b, c = verts[:, 0], verts[:, 1], verts[:, 2]
        nrm = np.cross(b - a, c - a)
        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.divide(nrm, nl, out=np.zeros_like(nrm), where=nl != 0)
        xb = surf._closest_brute(pts, a, b, c, nrm)
        xp = surf._closest_pruned(pts, a, b, c, nrm)
        assert np.array_equal(xb[0], xp[0])               # closest xyz
        assert np.array_equal(xb[1], xp[1])               # signed distance
        assert np.array_equal(xb[2], xp[2])               # normal (same facet on ties)


def test_part_triangles_keeps_element_order_and_the_fan_as_it_is() -> None:
    """The facet order decides ties in the closest-facet search, so it is contract.

    Selecting the elements of a part is vectorised; fanning them is deliberately not.
    This pins both halves of what that has to leave alone -- the order, and the fact
    that a collapsed quad still yields the degenerate second triangle it always did.
    """
    from HBMToolbox.Tools.kriging import part_triangles

    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    for nid in range(1, 8):
        deck.add_node(nid, [float(nid), 0.0, 0.0])
    deck.add_part(1).secid = 1
    deck.add_part(2).secid = 1
    deck.add_element_shell(1, 1, [1, 2, 3, 4])          # a full quad -> two triangles
    deck.add_element_shell(2, 2, [4, 5, 6, 7])          # another part: must not appear
    deck.add_element_shell(3, 1, [1, 2, 3, 3])          # collapsed quad
    deck.add(EndMarker.from_block("*END", "*END", []))
    assert part_triangles(deck, [1]) == [
        (1, 2, 3), (1, 3, 4),                           # element 1, in fan order
        (1, 2, 3), (1, 3, 3),                           # element 3, degenerate kept
    ]


def _mixed_reach_surface(rng):
    """A surface of many fine facets plus a few very coarse ones.

    This is the shape a solid obstacle actually has -- a finely meshed face that is
    being approached, and flat side and bottom faces an order of magnitude coarser --
    and it is what the reach tiering in ``_prune_tiers`` exists for. Returns
    ``(_MasterSurface, resolve)``.
    """
    from HBMToolbox.Tools.kriging import _MasterSurface

    coords, tris, nid = {}, [], 1
    for _ in range(700):                                  # fine facets, reach ~0.05
        base = rng.normal(size=3)
        ids = []
        for _ in range(3):
            coords[nid] = base + rng.normal(scale=0.05, size=3)
            ids.append(nid)
            nid += 1
        tris.append(tuple(ids))
    for _ in range(25):                                   # coarse facets, reach ~5
        ids = []
        for _ in range(3):
            coords[nid] = rng.normal(scale=5.0, size=3)
            ids.append(nid)
            nid += 1
        tris.append(tuple(ids))
    return _MasterSurface(tris), (lambda n, c=coords: c[int(n)])


def test_pruned_matches_brute_when_facet_sizes_are_wildly_mixed() -> None:
    """The reach tiering splits such a surface; it must not change a single answer."""
    from HBMToolbox.Tools.kriging import _facet_frame, _prune_tiers

    for seed in range(4):
        rng = np.random.default_rng(seed)
        surf, resolve = _mixed_reach_surface(rng)
        a, b, c, nrm = _facet_frame(surf._vertices(resolve))
        centroids = (a + b + c) / 3.0
        reach = np.sqrt(np.maximum.reduce([((a - centroids) ** 2).sum(1),
                                           ((b - centroids) ** 2).sum(1),
                                           ((c - centroids) ** 2).sum(1)]))
        assert len(_prune_tiers(centroids, reach)) == 2    # the split really happened
        pts = rng.normal(scale=2.0, size=(400, 3))
        xb = surf._closest_brute(pts, a, b, c, nrm)
        xp = surf._closest_pruned(pts, a, b, c, nrm)
        assert np.array_equal(xb[0], xp[0])               # closest xyz
        assert np.array_equal(xb[1], xp[1])               # signed distance
        assert np.array_equal(xb[2], xp[2])               # normal (same facet on ties)
        assert np.array_equal(xb[3], xp[3])               # the facet itself


def test_a_uniform_surface_is_not_split_into_tiers() -> None:
    """Tiering costs a second tree, so it only happens where it buys something."""
    from HBMToolbox.Tools.kriging import _prune_tiers

    rng = np.random.default_rng(0)
    centroids = rng.normal(size=(500, 3))
    assert len(_prune_tiers(centroids, np.ones(500))) == 1
    # a surface of degenerate (zero-reach) facets must not divide by its own quantile
    assert len(_prune_tiers(centroids, np.zeros(500))) == 1


def test_freezing_a_surface_gives_the_same_answers_as_resolving_each_time() -> None:
    """``freeze`` only removes repeated work; it must not shift a single number."""
    rng = np.random.default_rng(3)
    surf, resolve = _mixed_reach_surface(rng)
    pts = rng.normal(scale=2.0, size=(200, 3))
    live = surf.closest(pts, resolve, with_facet=True)
    frozen = surf.freeze(resolve)
    for _ in range(3):                      # and stay the same across repeat queries
        got = frozen.closest(pts, with_facet=True)
        for a, b in zip(live, got, strict=True):
            assert np.array_equal(a, b)
    assert len(frozen) == len(surf.tri_nids)


def test_the_batched_query_settles_every_point_whatever_the_batch_width(monkeypatch) -> None:
    """Batching must not let one batch overwrite a better answer from another."""
    import HBMToolbox.Tools.kriging as kr

    rng = np.random.default_rng(7)
    surf, resolve = _mixed_reach_surface(rng)
    pts = rng.normal(scale=2.0, size=(300, 3))
    a, b, c, nrm = kr._facet_frame(surf._vertices(resolve))
    reference = surf._closest_pruned(pts, a, b, c, nrm)
    monkeypatch.setattr(kr, "_QUERY_POINTS", 7)       # many query chunks ...
    monkeypatch.setattr(kr, "_PAIR_BATCH", 32)        # ... and many pair sub-batches
    for got, want in zip(surf._closest_pruned(pts, a, b, c, nrm), reference, strict=True):
        assert np.array_equal(got, want)


def _l_strip() -> tuple[Deck, dict[int, np.ndarray], int, int, int]:
    """An L-shaped one-wide shell ribbon in z=0: a horizontal arm (x=0..3, y in
    {0,1}) joined to a vertical arm (x in {2,3}, y=1..3). Returns
    ``(deck, coord, end_a, end_b, mid)`` where ``end_a``/``end_b`` are the two far
    ends -- close in straight-line distance but far along the mesh -- and ``mid`` is
    a node on the horizontal arm."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    coord: dict[int, np.ndarray] = {}
    nid = 1

    def add(x: float, y: float) -> int:
        nonlocal nid
        deck.add_node(nid, [float(x), float(y), 0.0])
        coord[nid] = np.array([x, y, 0.0], float)
        nid += 1
        return nid - 1

    h = {}
    for x in range(4):                          # horizontal arm, rows y=0 and y=1
        h[(x, 0)] = add(x, 0)
        h[(x, 1)] = add(x, 1)
    v = {}
    for y in (2, 3):                            # vertical arm at x=2,3
        v[(2, y)] = add(2, y)
        v[(3, y)] = add(3, y)
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for x in range(3):
        deck.add_element_shell(eid, 5, [h[(x, 0)], h[(x + 1, 0)], h[(x + 1, 1)], h[(x, 1)]])
        eid += 1
    rows = {1: (h[(2, 1)], h[(3, 1)]), 2: (v[(2, 2)], v[(3, 2)]), 3: (v[(2, 3)], v[(3, 3)])}
    for y in (1, 2):
        a2, a3 = rows[y]
        b2, b3 = rows[y + 1]
        deck.add_element_shell(eid, 5, [a2, a3, b3, b2])
        eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck, coord, h[(0, 0)], v[(2, 3)], h[(3, 0)]


def test_edge_graph_distance_follows_the_mesh() -> None:
    deck, coord, a, b, _ = _l_strip()
    metric = (KrigingInterpolator(deck).add_part(5)
              .setDistance("edge_graph")._build_edge_metric())
    euclid = float(np.linalg.norm(coord[a] - coord[b]))
    geo = float(metric.distance(coord[a][None], coord[b][None])[0, 0])
    assert geo > euclid + 1e-9              # the path around the corner is longer
    # 3 unit steps along the ribbon plus one quad diagonal through the corner element
    # (5.0 if the graph carried only the element edges -- see _EDGE_TEMPLATES)
    assert np.isclose(geo, 3.0 + np.sqrt(2.0))
    assert np.isclose(metric.distance(coord[a][None], coord[a][None])[0, 0], 0.0)


def test_edge_graph_kriging_interpolates_and_is_affine_exact() -> None:
    deck, coord, a, b, c = _l_strip()
    init = np.array([coord[a], coord[b], coord[c]], float)
    # affine (rigid) motion is reproduced everywhere by the drift, any metric
    cur = init + [2.0, -1.0, 0.5]
    k = (KrigingInterpolator(deck).add_part(5).setDistance("edge_graph")
         .addControlPoints(init, cur))
    assert np.allclose(k.displacement(init), cur - init, atol=1e-7)
    assert np.allclose(k.displacement([[1, 0, 0]])[0], [2.0, -1.0, 0.5], atol=1e-7)
    # a non-affine motion is still interpolated exactly at the control points
    cur2 = init.copy()
    cur2[:, 2] += [0.0, 3.0, 0.0]
    k2 = (KrigingInterpolator(deck).add_part(5).setDistance("edge_graph")
          .addControlPoints(init, cur2))
    assert np.allclose(k2.displacement(init), cur2 - init, atol=1e-7)


def test_edge_graph_morph_differs_from_euclidean() -> None:
    deck, coord, a, b, c = _l_strip()
    init = np.array([coord[a], coord[b], coord[c]], float)
    cur = init.copy()
    cur[1, 2] += 4.0                        # lift end B out of plane (non-affine)
    pts = np.array([coord[n] for n in sorted(coord)], float)
    # a constant drift forces the kernel (hence the distance metric) to carry the
    # interpolation; a full linear drift would fit these 3 points affinely on its own
    eu = (KrigingInterpolator(deck).add_part(5).setCovariance(drift="constant")
          .addControlPoints(init, cur))
    ed = (KrigingInterpolator(deck).add_part(5).setCovariance(drift="constant")
          .setDistance("edge_graph").addControlPoints(init, cur))
    # the metric actually changes the interior field...
    assert not np.allclose(eu.displacement(pts), ed.displacement(pts))
    # ...but both still hit the control points exactly
    assert np.allclose(eu.displacement(init), cur - init, atol=1e-7)
    assert np.allclose(ed.displacement(init), cur - init, atol=1e-7)


def test_set_distance_validation_and_aliases() -> None:
    deck, *_ = _l_strip()
    k = KrigingInterpolator(deck).add_part(5)
    assert k.setDistance("edge")._distance_name == "edge_graph"
    assert k.setDistance("MESH")._distance_name == "edge_graph"
    assert k.setDistance("euclidean")._distance_name == "euclidean"
    with pytest.raises(ValueError, match="unknown distance"):
        k.setDistance("manhattan")


def _two_islands() -> Deck:
    """One part, two quads sharing no node -- a mesh in two pieces."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    for nid, (x, y) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1),
                                  (9, 9), (10, 9), (10, 10), (9, 10)], start=1):
        deck.add_node(nid, [float(x), float(y), 0.0])
    part = deck.add_part(5)
    part.secid = 1
    deck.add_element_shell(1, 5, [1, 2, 3, 4])
    deck.add_element_shell(2, 5, [5, 6, 7, 8])     # disjoint island
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


_ISLAND_CONTROL = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], float)


def test_edge_graph_disconnected_mesh_raises() -> None:
    # control points on the first island, a query node on the second -> no edge path.
    # `raise` is the default, and right when the parts were chosen for a morph: a
    # disconnected kriged region is a mistake in the choice.
    k = (KrigingInterpolator(_two_islands()).add_part(5).setDistance("edge_graph")
         .addControlPoints(_ISLAND_CONTROL, _ISLAND_CONTROL + [0, 0, 1.0]))
    with pytest.raises(ValueError, match="disconnected piece"):
        k.displacement([[9, 9, 0]])


def test_a_pair_the_mesh_cannot_connect_can_fall_back_to_the_straight_line() -> None:
    """A model is rarely one piece of mesh -- flesh is tied to bone rather than
    sharing its nodes -- so over a whole model a pair in two different pieces is the
    ordinary case, not a mistake. It is measured by the straight line: what the
    default metric would have said about it anyway, never something worse."""
    k = (KrigingInterpolator(_two_islands()).add_part(5)
         .setDistance("edge_graph", disconnected="euclidean")
         .addControlPoints(_ISLAND_CONTROL, _ISLAND_CONTROL + [0, 0, 1.0]))
    assert np.isfinite(k.displacement([[9, 9, 0]])).all()
    # and it still interpolates its control points exactly, on the island it is on
    assert np.allclose(k.displacement(_ISLAND_CONTROL), [0, 0, 1.0], atol=1e-9)


def test_the_metric_says_how_much_of_the_answer_crossed_a_gap() -> None:
    """The share is the signal that decides whether the setting was worth its
    Dijkstra sweeps: near 1.0 the graph had nothing to say about this model."""
    k = (KrigingInterpolator(_two_islands()).add_part(5)
         .setDistance("edge_graph", disconnected="euclidean")
         .addControlPoints(_ISLAND_CONTROL, _ISLAND_CONTROL + [0, 0, 1.0]))
    k.displacement([[9, 9, 0]])                    # one island to the other
    metric = k._solved_metric()
    assert metric.components[0] == 2
    assert 0.0 < metric.gap_fraction <= 1.0

    # a mesh in one piece never falls back, so the share stays exactly zero
    deck, coord, end_a, end_b, mid = _l_strip()
    init = np.array([coord[end_a], coord[mid]])
    whole = (KrigingInterpolator(deck).add_part(5)
             .setDistance("edge_graph", disconnected="euclidean")
             .addControlPoints(init, init + [0, 0, 1.0]))
    whole.displacement([coord[end_b]])
    assert whole._solved_metric().components[0] == 1
    assert whole._solved_metric().gap_fraction == 0.0


def test_the_fallback_is_only_for_the_pairs_the_mesh_cannot_reach() -> None:
    """It must not quietly turn the whole metric Euclidean: a pair the graph *can*
    connect keeps its path through the mesh, which is the entire point."""
    deck, coord, end_a, end_b, _mid = _l_strip()
    metric = (KrigingInterpolator(deck).add_part(5)
              .setDistance("edge_graph", disconnected="euclidean")
              ._build_edge_metric())
    through = float(metric.distance([coord[end_a]], [coord[end_b]])[0, 0])
    assert through > np.linalg.norm(coord[end_a] - coord[end_b]) + 1e-9
    assert metric.gap_fraction == 0.0


def test_set_distance_rejects_an_unknown_disconnected_policy() -> None:
    k = KrigingInterpolator(_two_islands()).add_part(5)
    with pytest.raises(ValueError, match="unknown disconnected policy"):
        k.setDistance("edge_graph", disconnected="bridge")


def test_edge_graph_components_lists_the_pieces_largest_first() -> None:
    """What to ask before paying for the metric: it says whether the model's mesh
    is one piece, and so whether the distance can tell you anything."""
    from HBMToolbox.Tools import edge_graph_components

    pieces = edge_graph_components(_two_islands())
    assert [sorted(int(n) for n in c) for c in pieces] == [[1, 2, 3, 4], [5, 6, 7, 8]]

    deck = _l_strip()[0]
    assert len(edge_graph_components(deck, parts=[5])) == 1


def test_edge_graph_path_traces_the_mesh() -> None:
    from HBMToolbox.Tools import edge_graph_path

    deck, coord, a, b, _ = _l_strip()
    path = edge_graph_path(deck, a, b)
    assert path.nodes[0] == a and path.nodes[-1] == b
    assert np.isclose(path.distance, 3.0 + np.sqrt(2.0))
    assert path.distance > path.straight_distance     # ... longer than straight line
    assert np.isclose(path.straight_distance, float(np.linalg.norm(coord[a] - coord[b])))
    # consecutive path nodes are mesh-adjacent: unit edges, and the one quad diagonal
    # the path cuts across the corner element instead of staircasing around it
    assert sorted(np.round(path.segment_lengths, 6)) == [1.0, 1.0, 1.0, round(np.sqrt(2), 6)]
    assert len(path) == len(path.nodes) == path.coordinates.shape[0]


def test_edge_graph_shared_edges_are_not_double_counted() -> None:
    # an interior straight path over a shell grid runs along edges each shared by two
    # elements; those must weigh their true length once (a summed-duplicate CSR would
    # double them -> distance 8 instead of 4 over four unit edges)
    from HBMToolbox.Tools import edge_graph_path

    deck = _model()                                   # 4x4 unit grid, part 5
    g = {(i, j): 1 + j * 5 + i for j in range(5) for i in range(5)}
    path = edge_graph_path(deck, g[(0, 2)], g[(4, 2)])
    assert path.nodes == [g[(i, 2)] for i in range(5)]
    assert np.isclose(path.distance, 4.0)             # not 8.0


def test_edge_graph_path_smoothing_shortens_toward_straight() -> None:
    from HBMToolbox.Tools import edge_graph_path

    deck, _, a, b, _ = _l_strip()
    path = edge_graph_path(deck, a, b)
    sm = path.smoothed(iterations=30)
    # smoothing cuts the zig-zag: between the straight line and the raw path length
    assert path.straight_distance <= sm.distance < path.distance
    # the two end nodes stay put
    assert np.allclose(sm.coordinates[0], path.coordinates[0])
    assert np.allclose(sm.coordinates[-1], path.coordinates[-1])


def test_edge_graph_path_errors() -> None:
    from HBMToolbox.Tools import edge_graph_path

    deck, _, a, _b, _ = _l_strip()
    with pytest.raises(ValueError, match="not in the edge graph"):
        edge_graph_path(deck, a, 999999)               # node absent from the mesh

    # a part with two node-disjoint quads -> no edge path between the islands
    deck2 = Deck()
    deck2.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    for nid, (x, y) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1),
                                  (9, 9), (10, 9), (10, 10), (9, 10)], start=1):
        deck2.add_node(nid, [float(x), float(y), 0.0])
    part = deck2.add_part(5)
    part.secid = 1
    deck2.add_element_shell(1, 5, [1, 2, 3, 4])
    deck2.add_element_shell(2, 5, [5, 6, 7, 8])
    deck2.add(EndMarker.from_block("*END", "*END", []))
    with pytest.raises(ValueError, match="disconnected"):
        edge_graph_path(deck2, 1, 5)


def test_errors() -> None:
    deck = _model()
    with pytest.raises(ValueError, match="no parts"):
        KrigingInterpolator(deck).addControlPoints(_CORNERS, _CORNERS).run()
    with pytest.raises(ValueError, match="no control points"):
        KrigingInterpolator(deck).add_part(5).run()
    with pytest.raises(ValueError, match=r"\*PART 999 not found"):
        KrigingInterpolator(deck).add_part(999)
    with pytest.raises(TypeError, match="expects a Deck"):
        KrigingInterpolator("model.k")
    with pytest.raises(ValueError, match="must match"):
        KrigingControlPoints().add(_CORNERS, _CORNERS[:2])


def test_verbose_false_is_silent(capsys) -> None:
    deck = _model()
    cur = _CORNERS + [1.0, 0.0, 0.0]
    KrigingInterpolator(deck, verbose=False).add_part(5).addControlPoints(_CORNERS, cur).run()
    assert capsys.readouterr().out == ""


# -- shape modes: amplification and superposition ------------------------------

def _mode(deck: Deck, motion) -> kriging.KrigingField:
    """A solved field that moves the patch corners by ``motion``."""
    return (KrigingInterpolator(deck).add_part(5)
            .addControlPoints(_CORNERS, _CORNERS + motion).field())


def test_field_scaling_halves_the_motion() -> None:
    # the field is linear in the prescribed motion, so amplifying it by a factor is
    # exactly the same shape change at that intensity -- no re-solve
    deck = _model()
    field = _mode(deck, [0.0, 0.0, 4.0])
    assert np.allclose((0.5 * field).displacement(_CORNERS), [[0, 0, 2.0]] * 4)
    assert np.allclose((field * 2.0).displacement([[2, 2, 0]])[0], [0, 0, 8.0])
    # scaling must not mutate the field it came from
    assert np.allclose(field.displacement(_CORNERS), [[0, 0, 4.0]] * 4)


def test_field_superposition_adds_motions() -> None:
    # two modes solved independently combine into one field whose displacement is the
    # sum of theirs, everywhere -- the centres are simply concatenated
    deck = _model()
    up, over = _mode(deck, [0.0, 0.0, 4.0]), _mode(deck, [3.0, 0.0, 0.0])
    both = up + over
    probes = np.array([[2, 2, 0], [0, 0, 0], [1, 3, 0]], dtype=float)
    assert np.allclose(both.displacement(probes),
                       up.displacement(probes) + over.displacement(probes))
    assert len(both) == len(up) + len(over)


def test_field_superposition_of_scaled_modes() -> None:
    # the combination that motivates the feature: a weighted sweep over solved modes
    deck = _model()
    up, over = _mode(deck, [0.0, 0.0, 4.0]), _mode(deck, [3.0, 0.0, 0.0])
    blend = 0.25 * up + 0.5 * over
    assert np.allclose(blend.displacement([[2, 2, 0]])[0], [1.5, 0.0, 1.0])


def test_field_superposition_rejects_mismatched_config() -> None:
    # kernel/drift are baked into the coefficients; summing across them is meaningless
    deck = _model()
    linear = _mode(deck, [0.0, 0.0, 1.0])
    cubic = (KrigingInterpolator(deck).add_part(5)
             .setCovariance("cubic")
             .addControlPoints(_CORNERS, _CORNERS + [0.0, 0.0, 1.0]).field())
    with pytest.raises(ValueError, match="different settings"):
        _ = linear + cubic


def test_field_superposition_rejects_mismatched_distance() -> None:
    # an edge-graph field measures distance on its own mesh graph; two such graphs are
    # not interchangeable, so the sum is not a well-defined field
    deck = _model()
    euclid = _mode(deck, [0.0, 0.0, 1.0])
    geodesic = (KrigingInterpolator(deck).add_part(5)
                .setDistance("edge_graph")
                .addControlPoints(_CORNERS, _CORNERS + [0.0, 0.0, 1.0]).field())
    with pytest.raises(ValueError, match="distance differently"):
        _ = euclid + geodesic


def test_field_morphs_a_deck_like_the_interpolator() -> None:
    # KrigingField.morph is the implementation the interpolator delegates to, so both
    # paths must land on the same coordinates
    cur = _CORNERS + [1.0, -2.0, 3.0]
    deck_a = _model()
    KrigingInterpolator(deck_a).add_part(5).addControlPoints(_CORNERS, cur).morph(deck_a)

    deck_b = _model()
    field = (KrigingInterpolator(_model()).add_part(5)
             .addControlPoints(_CORNERS, cur).field())
    moved = field.morph(deck_b)

    assert moved == len(deck_b.geometry.node_coordinate_table()[0])
    assert np.allclose(deck_a.geometry.node_coordinate_table()[1],
                       deck_b.geometry.node_coordinate_table()[1])


def test_field_repr_names_its_configuration() -> None:
    field = _mode(_model(), [0.0, 0.0, 1.0])
    assert repr(field) == ("KrigingField(4 centre(s), kernel='linear', "
                           "drift='linear', distance=euclidean)")


# -- the dense-solve size warning ----------------------------------------------

def test_dense_solve_warns_above_threshold(monkeypatch) -> None:
    # the dense O(n^3) solve is the hard ceiling; past it the user must thin the
    # control set, and nothing else in the run says so
    monkeypatch.setattr(kriging, "_DENSE_SOLVE_WARN", 3)
    deck = _model()
    krig = KrigingInterpolator(deck).add_part(5).addControlPoints(_CORNERS, _CORNERS)
    with pytest.warns(UserWarning, match="thin the control set"):
        krig.displacement([[2, 2, 0]])


def test_dense_solve_warns_only_once(monkeypatch) -> None:
    # contact enforcement re-solves per substep and per active-set pass, so an
    # unguarded warning would fire dozens of times for one morph
    monkeypatch.setattr(kriging, "_DENSE_SOLVE_WARN", 3)
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(_CORNERS, _CORNERS))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(5):
            krig._solve()
    assert len([w for w in caught if "control points" in str(w.message)]) == 1


def test_no_warning_below_threshold(monkeypatch) -> None:
    monkeypatch.setattr(kriging, "_DENSE_SOLVE_WARN", 10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        KrigingInterpolator(_model()).add_part(5).addControlPoints(
            _CORNERS, _CORNERS).displacement([[2, 2, 0]])


# -- distortion: gradient, strain, volume ratio --------------------------------

def _scattered_field(motion, *, kernel: str = "linear") -> kriging.KrigingField:
    """A field solved on 12 scattered, non-coplanar control points.

    ``motion`` maps the (N, 3) initial positions to the current ones. Scattered and
    non-coplanar so the affine drift is well posed -- a flat control set drops the
    solve into its least-squares fallback and would make these assertions meaningless.
    """
    x = np.random.default_rng(0).normal(size=(12, 3)) * 2.0
    return (KrigingInterpolator(_model()).add_part(5)
            .setCovariance(kernel).addControlPoints(x, motion(x)).field())


_PROBES = np.array([[0.31, -0.42, 0.73], [1.2, 0.4, -0.9]])


def test_gradient_of_affine_motion_is_exact() -> None:
    # affine motion is carried entirely by the drift, whose gradient is a constant --
    # so the field's gradient must be that affine matrix everywhere, to machine
    # precision, not just near the control points
    a = np.array([[0.10, 0.02, -0.03], [0.00, 0.20, 0.01], [0.05, -0.01, 0.30]])
    field = _scattered_field(lambda x: x + x @ a.T)
    assert np.allclose(field.gradient(_PROBES), a, atol=1e-12)


def test_gradient_matches_finite_differences() -> None:
    # the analytic derivative must agree with the field it claims to differentiate,
    # on a motion the drift cannot represent (so the kernel term is what is tested)
    rng = np.random.default_rng(3)
    field = _scattered_field(lambda x: x + rng.normal(size=x.shape) * 0.3,
                             kernel="cubic")
    h = 1e-6
    fd = np.stack([(field.displacement(_PROBES + h * np.eye(3)[j])
                    - field.displacement(_PROBES - h * np.eye(3)[j])) / (2 * h)
                   for j in range(3)], axis=-1)          # (M, i, j)
    assert np.allclose(field.gradient(_PROBES), fd, atol=1e-6)


def test_the_linear_kernel_gradient_matches_finite_differences_too() -> None:
    # the default kernel's gradient carries a 1/r the cubic's cancels, so it is the
    # one the radial-weight table has to get right; the fd check above only ever
    # exercised the cubic
    rng = np.random.default_rng(4)
    field = _scattered_field(lambda x: x + rng.normal(size=x.shape) * 0.3)
    h = 1e-6
    fd = np.stack([(field.displacement(_PROBES + h * np.eye(3)[j])
                    - field.displacement(_PROBES - h * np.eye(3)[j])) / (2 * h)
                   for j in range(3)], axis=-1)
    assert np.allclose(field.gradient(_PROBES), fd, atol=1e-6)


def test_rigid_rotation_has_no_green_strain() -> None:
    # this is why 'green' is the default: the module reproduces rigid motion exactly,
    # and a strain measure that calls a clean repositioning "strained" would be worse
    # than none. Small strain does exactly that; Green-Lagrange does not.
    t = 0.6
    rot = np.array([[np.cos(t), -np.sin(t), 0.0],
                    [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
    field = _scattered_field(lambda x: x @ rot.T)
    assert np.allclose(field.strain(_PROBES, measure="green"), 0.0, atol=1e-12)
    assert np.abs(field.strain(_PROBES, measure="linear")).max() > 0.1


def test_volume_ratio_of_uniform_scaling_is_the_cube() -> None:
    # a uniform scaling by s changes every volume by s**3, and det(F) must say so
    field = _scattered_field(lambda x: x * 1.2)
    assert np.allclose(field.volume_ratio(_PROBES), 1.2 ** 3)
    assert np.allclose(field.deformation_gradient(_PROBES), 1.2 * np.eye(3))


def test_volume_ratio_detects_compression() -> None:
    # flattening in z compresses: det(F) < 1, and the zz strain is negative
    field = _scattered_field(lambda x: x * [1.0, 1.0, 0.5])
    assert np.allclose(field.volume_ratio(_PROBES), 0.5)
    assert (field.strain(_PROBES, measure="green")[:, 2] < 0).all()


def test_strain_rejects_an_unknown_measure() -> None:
    with pytest.raises(ValueError, match="unknown strain measure"):
        _scattered_field(lambda x: x * 1.1).strain(_PROBES, measure="cauchy")


def test_gradient_rejects_an_edge_graph_field() -> None:
    # a Dijkstra distance over mesh edges is not a differentiable function of
    # position, so there is no gradient to return -- refusing beats inventing one
    cur = _CORNERS + [0.0, 0.0, 1.0]
    field = (KrigingInterpolator(_model()).add_part(5).setDistance("edge_graph")
             .addControlPoints(_CORNERS, cur).field())
    with pytest.raises(ValueError, match="not a differentiable function"):
        field.gradient([[2, 2, 0]])
    with pytest.raises(ValueError, match="not a differentiable function"):
        field.volume_ratio([[2, 2, 0]])


# -- control-point decimation --------------------------------------------------

def _interface(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """An ``n x n`` grid of interface points with a smooth central bump.

    The shape addMeshedPoints produces on a finely meshed interface: far more points
    than the field needs to describe the motion.
    """
    g = np.linspace(0.0, 10.0, n)
    gx, gy = np.meshgrid(g, g)
    x = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    bump = 2.0 * np.exp(-((x[:, 0] - 5) ** 2 + (x[:, 1] - 5) ** 2) / 8.0)
    return x, x + np.column_stack([np.zeros(len(x)), np.zeros(len(x)), bump])


def test_decimation_keeps_every_dropped_point_within_tolerance() -> None:
    # the whole contract: tol is what a dropped control point may miss its target by,
    # so it must hold at every original point, not merely on average
    x, cur = _interface()
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(x, cur).decimateControlPoints(0.05))
    miss = np.linalg.norm(krig.field().displacement(x) - (cur - x), axis=1)
    assert miss.max() <= 0.05
    assert krig.decimation_residual <= 0.05


def test_decimation_reduces_the_control_count() -> None:
    # a redundant interface must actually shrink, or the feature does nothing
    x, cur = _interface()
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(x, cur).decimateControlPoints(0.25))
    assert len(krig.control) < len(x) // 2


def test_tighter_tolerance_keeps_more_points() -> None:
    # the tolerance has to be a dial, not a switch
    x, cur = _interface()
    kept = [len(KrigingInterpolator(_model()).add_part(5).addControlPoints(x, cur)
                .decimateControlPoints(tol).control) for tol in (0.4, 0.1, 0.02)]
    assert kept[0] < kept[1] < kept[2]


def test_decimation_of_affine_motion_keeps_only_the_seed() -> None:
    # affine motion is carried exactly by the drift, so no kernel centre beyond the
    # spread seed can improve it -- the greedy loop must recognise that and stop
    x, _ = _interface()
    a = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]])
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(x, x + x @ a.T).decimateControlPoints(1e-9))
    assert len(krig.control) == 8               # the seed size, nothing added
    assert krig.decimation_residual < 1e-9


def test_decimated_morph_stays_close_to_the_full_morph() -> None:
    # the end-to-end claim: thinning the control set moves the mesh nodes by no more
    # than the tolerance away from what the full set would have done
    x, cur = _interface()
    probes = np.array([[2.5, 3.5, 0.0], [5.0, 5.0, 0.0], [8.0, 1.0, 0.0]])
    full = KrigingInterpolator(_model()).add_part(5).addControlPoints(x, cur)
    thin = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(x, cur).decimateControlPoints(0.05))
    delta = full.displacement(probes) - thin.displacement(probes)
    assert np.linalg.norm(delta, axis=1).max() <= 0.05


def test_decimation_respects_the_point_ceiling() -> None:
    # a tolerance set too tight must not walk all the way back into the dense solve
    x, cur = _interface()
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(x, cur).decimateControlPoints(1e-12, max_points=40))
    assert len(krig.control) <= 40 + 16          # the ceiling, plus at most one batch
    assert krig.decimation_residual > 1e-12      # reports what it did not reach


def test_decimation_leaves_the_field_solved() -> None:
    # the last inner solve is already the decimated field; morphing must not redo it
    x, cur = _interface()
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(x, cur).decimateControlPoints(0.1))
    assert krig._field is not None
    assert len(krig._field.centers) == len(krig.control)


def test_decimation_errors() -> None:
    x, cur = _interface()
    with pytest.raises(ValueError, match="must be positive"):
        KrigingInterpolator(_model()).add_part(5).addControlPoints(
            x, cur).decimateControlPoints(0.0)
    with pytest.raises(ValueError, match="no control points"):
        KrigingInterpolator(_model()).add_part(5).decimateControlPoints(0.1)


def test_decimation_of_a_tiny_control_set_is_a_no_op() -> None:
    # fewer points than the seed: there is nothing to thin, and it must not raise
    krig = (KrigingInterpolator(_model()).add_part(5)
            .addControlPoints(_CORNERS, _CORNERS + [1.0, 0, 0])
            .decimateControlPoints(0.01))
    assert len(krig.control) == 4
    assert krig.decimation_residual == 0.0


def test_edge_graph_is_not_biased_by_the_mesh_direction() -> None:
    # The point of the in-element diagonals. On a flat quad patch the true surface
    # geodesic IS the straight line, so any overestimate is pure metric error -- and
    # following element edges alone it is zero along a mesh line but sqrt(2) at 45
    # degrees to it, which makes the morph depend on how the part was meshed rather
    # than on its shape. With the diagonals the worst case is the 8-connectivity
    # bound sqrt(1 + (sqrt(2) - 1)^2), and the metric measures geometry again.
    from HBMToolbox.Tools import edge_graph_path

    n = 8
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    g = {}
    nid = 1
    for j in range(n + 1):
        for i in range(n + 1):
            g[(i, j)] = nid
            deck.add_node(nid, [float(i), float(j), 0.0])
            nid += 1
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for j in range(n):
        for i in range(n):
            deck.add_element_shell(
                eid, 5, [g[(i, j)], g[(i + 1, j)], g[(i + 1, j + 1)], g[(i, j + 1)]])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))

    ratios = []
    for i in range(1, n + 1):
        for j in range(i + 1):
            path = edge_graph_path(deck, g[(0, 0)], g[(i, j)])
            ratios.append(path.distance / path.straight_distance)
    bound = np.sqrt(1.0 + (np.sqrt(2.0) - 1.0) ** 2)      # 1.0824
    assert max(ratios) <= bound + 1e-9
    assert np.isclose(ratios[0], 1.0)                      # exact along a mesh line


def test_element_diagonals_cannot_bridge_a_gap() -> None:
    # A diagonal is a chord inside one element, so it can never connect elements that
    # share no node -- the whole purpose of the metric (keeping the two lips of a slot
    # apart) has to survive adding them.
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nid = 1
    ids = {}
    for strip, y0 in ((0, 0.0), (1, 1.1)):             # a 0.1-wide slot between them
        for j, y in enumerate((y0, y0 + 1.0)):
            for i in range(3):
                ids[(strip, i, j)] = nid
                deck.add_node(nid, [float(i), y, 0.0])
                nid += 1
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for strip in (0, 1):
        for i in range(2):
            deck.add_element_shell(eid, 5, [ids[(strip, i, 0)], ids[(strip, i + 1, 0)],
                                            ids[(strip, i + 1, 1)], ids[(strip, i, 1)]])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))

    init = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    krig = (KrigingInterpolator(deck).add_part(5).setDistance("edge_graph")
            .addControlPoints(init, init + [0.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="disconnected"):
        krig.displacement([[1.0, 1.1, 0.0]])            # across the slot


# -- the edge-graph metric off the mesh nodes ----------------------------------

def _plate(n: int = 12) -> tuple[Deck, dict]:
    """An ``n x n`` unit quad grid in z=0 as part 5, with its node-id lookup."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    g = {}
    nid = 1
    for j in range(n + 1):
        for i in range(n + 1):
            g[(i, j)] = nid
            deck.add_node(nid, [float(i), float(j), 0.0])
            nid += 1
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for j in range(n):
        for i in range(n):
            deck.add_element_shell(
                eid, 5, [g[(i, j)], g[(i + 1, j)], g[(i + 1, j + 1)], g[(i, j + 1)]])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck, g


def _metric(deck: Deck) -> kriging._EdgeGraphMetric:
    return (KrigingInterpolator(deck).add_part(5)
            .setDistance("edge_graph")._build_edge_metric())


def test_off_node_distance_does_not_jump_or_go_backwards() -> None:
    # Attaching a point to the single nearest node makes the distance jump by a whole
    # edge length as the point crosses the halfway line, and then *fall* as it keeps
    # moving away from the source. Attaching it to the nearest node's neighbours too
    # keeps both entries in play across the handover.
    deck, _ = _plate(12)
    metric = _metric(deck)
    src = np.array([[0.0, 0.0, 0.0]])
    xs = np.linspace(5.0, 8.0, 1201)
    d = np.array([metric.distance(np.array([[x, 5.0, 0.0]]), src)[0, 0] for x in xs])
    step = np.diff(d)
    assert (step >= -1e-12).all()                     # never nearer by moving away
    assert np.abs(step).max() < 0.2                   # was ~1.0, a full edge length


def test_off_node_distance_to_itself_is_zero() -> None:
    # d(p, p) must be zero, or K's diagonal is not K(0) and the solve silently gains a
    # per-point nugget: routing a point into the mesh and back out again would make it
    # twice the point's offset.
    deck, _ = _plate(12)
    metric = _metric(deck)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(1, 11, 25), rng.uniform(1, 11, 25), np.zeros(25)])
    k = metric.distance(pts, pts)
    assert np.abs(np.diag(k)).max() == 0.0
    assert np.abs(k - k.T).max() < 1e-12              # symmetric: the solve assumes it
    straight = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    assert (k >= straight - 1e-9).all()               # never shorter than the chord


def test_off_node_control_points_are_still_interpolated_exactly() -> None:
    # The payoff of the zero diagonal: a tied contact's masters and the active set's
    # anchors are not mesh nodes, and with a non-zero K(p, p) the field stops passing
    # through them.
    deck, _ = _plate(10)
    init = np.array([[0.5, 0.5, 0.0], [9.5, 0.5, 0.0], [9.5, 9.5, 0.0],
                     [0.5, 9.5, 0.0], [4.5, 4.5, 0.0]])
    cur = init.copy()
    cur[4, 2] += 3.0                                  # non-affine: the kernel carries it
    krig = (KrigingInterpolator(deck).add_part(5).setCovariance(drift="constant")
            .setDistance("edge_graph").addControlPoints(init, cur))
    assert np.allclose(krig.displacement(init), cur - init, atol=1e-9)


def test_on_node_distance_is_the_plain_dijkstra_row() -> None:
    # A graph edge weighs exactly its own Euclidean length, so hopping to a neighbour
    # can never beat staying put: for points that are mesh nodes the extra candidates
    # provably cannot win, and the ordinary morph is bit-for-bit unaffected.
    from scipy.sparse.csgraph import dijkstra

    deck, g = _plate(8)
    metric = _metric(deck)
    picks = [g[(i, j)] for i in range(0, 9, 2) for j in range(0, 9, 2)]
    xyz = np.array([deck.graph.node_coordinates(n) for n in picks], float)
    idx = [metric._node_index(n) for n in picks]
    reference = dijkstra(metric._graph, directed=False, indices=idx)[:, idx].T
    assert np.array_equal(metric.distance(xyz, xyz), reference)


def test_off_node_attachment_cannot_cross_a_gap() -> None:
    # Every candidate is graph-adjacent to the nearest node, so an off-node point can
    # never be attached across a gap the mesh does not bridge -- if it could, a point
    # in the middle of a slot would tunnel to the far lip and the metric would lose
    # the one property it exists for.
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nid = 1
    ids = {}
    for strip, y0 in ((0, 0.0), (1, 1.1)):
        for j, y in enumerate((y0, y0 + 1.0)):
            for i in range(3):
                ids[(strip, i, j)] = nid
                deck.add_node(nid, [float(i), y, 0.0])
                nid += 1
    part = deck.add_part(5)
    part.secid = 1
    eid = 1
    for strip in (0, 1):
        for i in range(2):
            deck.add_element_shell(eid, 5, [ids[(strip, i, 0)], ids[(strip, i + 1, 0)],
                                            ids[(strip, i + 1, 1)], ids[(strip, i, 1)]])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    metric = _metric(deck)
    # both points sit off the nodes, 0.2 apart in space, on opposite lips
    with pytest.raises(ValueError, match="disconnected"):
        metric.distance(np.array([[0.5, 0.95, 0.0]]), np.array([[0.5, 1.15, 0.0]]))


# -- the dual system is factorised once per control geometry -----------------

def _scattered(n: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 4.0, (n, 3))


def test_the_factorisation_is_reused_for_another_motion_of_the_same_points() -> None:
    """The dual matrix is built from where the control points *are*, never from
    where they go, so a second prescribed motion over the same points is a
    back-substitution -- and has to be the same answer as solving it afresh."""
    deck = _model()
    initial = _scattered()
    krig = KrigingInterpolator(deck).add_part(5)
    krig.setControlPoints(KrigingControlPoints(initial, initial + [1.0, 0.0, 0.0]))
    first = krig.field()
    factors = krig._factor[0][3]
    assert np.allclose(first.displacement(initial), [1.0, 0.0, 0.0])

    moved = initial * 1.2 + [0.0, 2.0, -1.0]
    krig.setControlPoints(KrigingControlPoints(initial, moved))
    second = krig.field()
    assert second is not first                        # the set changed, so the field did
    assert krig._factor[0][3] is factors              # the matrix did not
    assert np.allclose(second.displacement(initial), moved - initial, atol=1e-8)

    fresh = KrigingInterpolator(deck).add_part(5)
    fresh.setControlPoints(KrigingControlPoints(initial, moved))
    assert np.allclose(second.displacement(_CORNERS),
                       fresh.field().displacement(_CORNERS))


def test_reusing_the_factorisation_does_not_rebuild_the_dual_matrix() -> None:
    """Holding the factors is only worth it if the matrix they came from is not
    reassembled anyway -- and it is the expensive half: an N x N kernel against a
    back-substitution."""
    deck = _model()
    initial = _scattered()
    krig = KrigingInterpolator(deck).add_part(5)
    krig.setControlPoints(KrigingControlPoints(initial, initial + [1.0, 0.0, 0.0]))
    krig.field()

    built = []
    original = KrigingInterpolator._dual_matrix
    krig._dual_matrix = lambda *a, **k: (built.append(1), original(krig, *a, **k))[1]
    moved = initial * 1.2 + [0.0, 2.0, -1.0]
    krig.setControlPoints(KrigingControlPoints(initial, moved))
    assert np.allclose(krig.field().displacement(initial), moved - initial, atol=1e-8)
    assert built == []                                # ... and never assembled again

    elsewhere = _scattered(seed=2)                    # a different geometry does
    krig.setControlPoints(KrigingControlPoints(elsewhere, elsewhere + [1.0, 0.0, 0.0]))
    krig.field()
    assert len(built) == 1


def test_two_control_geometries_asked_in_turn_are_both_held() -> None:
    """The contact active-set loop alternates: the base control set for the release
    test, the base plus the current anchors for the grow pass. With one cache slot
    each solve evicts the geometry the next one wants, so *both* are refactorised on
    every substep -- profiled as 8 factorisations for the 2 geometries they were on."""
    deck = _model()
    a = _scattered()
    b = np.vstack([a, _scattered(n=5, seed=7)])          # the "base + anchors" set
    krig = KrigingInterpolator(deck).add_part(5)

    built = []
    original = KrigingInterpolator._dual_matrix
    krig._dual_matrix = lambda *ar, **kw: (built.append(1), original(krig, *ar, **kw))[1]
    for points in (a, b, a, b, a, b):
        krig.setControlPoints(KrigingControlPoints(points, points + [0.0, 0.0, 1.0]))
        assert np.allclose(krig.field().displacement(points), [0.0, 0.0, 1.0],
                           atol=1e-8)
    assert len(built) == 2                    # one per geometry, not one per solve


def test_moving_the_control_points_themselves_rebuilds_the_matrix() -> None:
    deck = _model()
    krig = KrigingInterpolator(deck).add_part(5)
    initial = _scattered()
    krig.setControlPoints(KrigingControlPoints(initial, initial + [1.0, 0.0, 0.0]))
    krig.field()
    factors = krig._factor[0][3]

    elsewhere = _scattered(seed=1)                    # a different geometry entirely
    krig.setControlPoints(KrigingControlPoints(elsewhere, elsewhere + [1.0, 0.0, 0.0]))
    krig.field()
    assert krig._factor[0][3] is not factors
    assert np.allclose(krig.field().displacement(elsewhere), [1.0, 0.0, 0.0])


def test_a_singular_system_still_falls_back_to_least_squares() -> None:
    """Duplicated control points make the kernel matrix exactly singular. The old
    path raised and was caught; LU warns and hands back infinities instead, which
    is the one answer that must not be mistaken for a solution."""
    deck = _model()
    points = np.repeat(_CORNERS, 3, axis=0)           # every point three times over
    krig = KrigingInterpolator(deck).add_part(5)
    krig.setControlPoints(KrigingControlPoints(points, points + [0.0, 0.0, 1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = krig.field().displacement(points)
    assert np.isfinite(found).all()
    assert np.allclose(found, [0.0, 0.0, 1.0])


def test_a_singular_geometry_that_recurs_is_only_decomposed_once(monkeypatch) -> None:
    """A control point given twice leaves the dual system singular, so every solve
    over it is a least-squares one and there are no LU factors to hold. An active-set
    loop re-solves the same such geometry on every substep, and doing the
    decomposition again each time was the single largest cost of that loop."""
    deck = _model()
    flat = _scattered()
    flat = np.vstack([flat, flat[:2]])                # two points twice: K is singular
    krig = KrigingInterpolator(deck).add_part(5)

    from scipy import linalg
    heavy: list[str] = []
    for name in ("lstsq", "pinv"):
        original = getattr(linalg, name)

        def spy(*a, _name=name, _fn=original, **kw):
            heavy.append(_name)
            return _fn(*a, **kw)

        monkeypatch.setattr(linalg, name, spy)

    answers = []
    for k in range(1, 6):
        moved = flat + [0.0, 0.0, float(k)]
        krig.setControlPoints(KrigingControlPoints(flat, moved))
        answers.append(krig.field().displacement(flat))

    # each still interpolates its own motion exactly
    for k, found in enumerate(answers, 1):
        assert np.allclose(found, [0.0, 0.0, float(k)], atol=1e-7)
    # ... and five solves cost one direct least squares plus one pseudo-inverse,
    # not five decompositions
    assert heavy == ["lstsq", "pinv"], heavy


@pytest.mark.parametrize("kernel", ["linear", "cubic", "thin_plate", "wendland_c2"])
@pytest.mark.parametrize("origin", [0.0, 10.0, 1234.5])
def test_a_flat_control_set_translates_what_lies_off_its_plane(kernel, origin) -> None:
    """Coplanar control points say nothing about the motion across their plane. The
    drift then keeps to the plane: a flat set moved along its normal carries a point
    beside it along, wherever the global origin is. (With the plane at z = 10 the LU
    took a rounding error for a pivot and answered 1e15; the least-squares answer
    sheared the part about the origin.)"""
    g = np.linspace(-10.0, 10.0, 3)
    flat = np.array([[x, y, origin] for x in g for y in g])
    krig = KrigingInterpolator(_model()).add_part(5).setCovariance(
        kernel, **({"scale": 40.0} if kernel.startswith("wendland") else {}))
    krig.setControlPoints(KrigingControlPoints(flat, flat + [0.0, 0.0, -3.0]))
    off = np.array([[0.0, 0.0, origin - 9.5], [3.0, -4.0, origin + 2.0]])
    assert np.allclose(krig.displacement(flat), [0.0, 0.0, -3.0], atol=1e-9)
    assert np.allclose(krig.displacement(off)[:, :2], 0.0, atol=1e-9)
    if not kernel.startswith("wendland"):             # (a compact kernel fades with distance)
        assert np.allclose(krig.displacement(off), [0.0, 0.0, -3.0], atol=1e-9)


def test_a_flat_control_set_keeps_its_in_plane_gradient() -> None:
    # a flat set rotated about its own normal: the in-plane drift terms are still there
    rng = np.random.default_rng(4)
    flat = np.column_stack([rng.uniform(-5, 5, (12, 2)), np.full(12, 7.0)])
    c, s = np.cos(0.3), np.sin(0.3)
    cur = flat @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    krig = KrigingInterpolator(_model()).add_part(5)
    krig.setControlPoints(KrigingControlPoints(flat, cur))
    probe = np.array([[20.0, -10.0, 7.0]])            # in the plane, well outside the set
    want = probe @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) - probe
    assert np.allclose(krig.displacement(probe), want, atol=1e-9)


def test_colinear_control_points_translate_everything() -> None:
    line = np.outer(np.linspace(0.0, 1.0, 6), [3.0, 4.0, 5.0]) + 7.0
    krig = KrigingInterpolator(_model()).add_part(5)
    krig.setControlPoints(KrigingControlPoints(line, line + [1.0, -2.0, 0.5]))
    assert np.allclose(krig.displacement([[0.0, 0.0, 0.0], [50.0, 2.0, -8.0]]),
                       [1.0, -2.0, 0.5], atol=1e-9)


def test_edge_graph_reference_weighs_the_graph_where_the_points_are() -> None:
    """The graph must stand in the configuration the control points are measured in.

    Built from a deck that has already moved, it is weighed by the wrong lengths --
    and worse, a control point that *is* a mesh node no longer sits on its own
    vertex, so it gets attached to whichever node the moved mesh put nearest. The
    ``reference`` pair is what puts the graph back where the points are.
    """
    deck, coord, a, b, c = _l_strip()
    at_rest = (KrigingInterpolator(deck).add_part(5)
               .setDistance("edge_graph")._build_edge_metric())
    ids = np.array(sorted(coord), dtype=np.int64)
    xyz = np.array([coord[n] for n in ids], float)
    truth = at_rest.distance(xyz, xyz)

    moved = xyz * [3.0, 1.0, 1.0] + [10.0, 0.0, 0.0]   # stretched *and* translated
    deck.geometry.overlay(ids, moved)
    astray = (KrigingInterpolator(deck).add_part(5)
              .setDistance("edge_graph")._build_edge_metric())
    assert not np.allclose(astray.distance(xyz, xyz), truth)

    put_back = (KrigingInterpolator(deck).add_part(5)
                .setDistance("edge_graph", reference=(ids, xyz))._build_edge_metric())
    assert np.allclose(put_back.distance(xyz, xyz), truth)


def test_edge_graph_reference_leaves_unmentioned_nodes_to_the_deck() -> None:
    deck, coord, a, b, c = _l_strip()
    ids = np.array(sorted(coord), dtype=np.int64)
    xyz = np.array([coord[n] for n in ids], float)
    metric = (KrigingInterpolator(deck).add_part(5)
              .setDistance("edge_graph", reference=(ids[:1], xyz[:1]))
              ._build_edge_metric())
    assert np.allclose(metric.coords, xyz)            # the deck already agreed
    empty = (KrigingInterpolator(deck).add_part(5)
             .setDistance("edge_graph", reference=(np.empty(0, np.int64),
                                                   np.empty((0, 3))))
             ._build_edge_metric())
    assert np.allclose(empty.coords, xyz)


# -- offset as a minimum gap, solid orientation, tunnelling, non-convergence ----------

def _block_model(slave_z: float, bottom: float, top: float = 0.0) -> str:
    """The slave plate (part 5) at ``slave_z`` over a solid block (part 4) spanning
    z in [``bottom``, ``top``] and [-1,5]^2 in x, y."""
    nodes, shells = _slave_grid_lines(slave_z)
    corners = [(-1, -1), (5, -1), (5, 5), (-1, 5)]
    for nid, (x, y) in zip(range(101, 105), corners, strict=True):
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(bottom))
    for nid, (x, y) in zip(range(105, 109), corners, strict=True):
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(top))
    return "\n".join(
        ["*KEYWORD", *nodes, *shells,
         "*ELEMENT_SOLID",
         "".join(_f8i(v) for v in (100, 4, 101, 102, 103, 104, 105, 106, 107, 108)),
         "*SECTION_SHELL", _f10i(1) + _f10i(2), "*SECTION_SOLID", _f10i(2) + _f10i(1),
         "*PART", "slave", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(2),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])


def _ridge_text() -> str:
    """The plate under a ridge (see the separation test), as deck text."""
    nodes = ["*NODE"]
    for j in range(5):
        for i in range(2):
            nodes.append(_f8i(1 + j * 2 + i) + _f16f(-2.0 + i) + _f16f(j) + _f16f(0.9))
    ridge = {201: (-2, -1, 0), 202: (0, -1, 1), 203: (2, -1, 0),
             204: (-2, 5, 0), 205: (0, 5, 1), 206: (2, 5, 0)}
    for nid, (x, y, z) in ridge.items():
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(z))
    shells = ["*ELEMENT_SHELL"]
    for j in range(4):
        n = 1 + j * 2
        shells.append("".join(_f8i(v) for v in (j + 1, 5, n, n + 1, n + 3, n + 2)))
    shells.append("".join(_f8i(v) for v in (100, 4, 201, 202, 205, 204)))
    shells.append("".join(_f8i(v) for v in (101, 4, 202, 203, 206, 205)))
    return "\n".join(
        ["*KEYWORD", *nodes, *shells, "*SECTION_SHELL", _f10i(1) + _f10i(2),
         "*PART", "slave", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(1),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])


def test_enforce_contacts_offset_is_a_minimum_gap_on_release() -> None:
    # the plate slides under a ridge with offset 0.2; where the prescribed motion
    # alone would leave it inside the offset band it must stay at the offset, not be
    # released into the band
    from HBMToolbox.DynaParser import read_string

    init = np.array([[-2, 0, 0.9], [-1, 0, 0.9], [-2, 4, 0.9], [-1, 4, 0.9]], float)
    out = (KrigingInterpolator(read_string(_ridge_text())).add_part(5)
           .addControlPoints(init, init + [2.5, 0, 0])
           .enforceContacts(substeps=20, offset=0.2).run())
    gaps = []
    for n in (3, 5, 7):                    # the free nodes of the leading column
        x, _, z = out.graph.node_coordinates(n)
        if 0.0 < x < 1.0:                             # on the falling flank z = 1 - x/2
            gaps.append((z - (1 - x / 2)) * 2 / np.sqrt(5))
        elif x < 0.0:                                 # on the rising flank z = 1 + x/2
            gaps.append((z - (1 + x / 2)) * 2 / np.sqrt(5))
    assert gaps and min(gaps) > 0.2 - 1e-2


def test_enforce_contacts_offset_is_a_minimum_gap_on_activation() -> None:
    # a drop of 0.85 leaves the plate at gap 0.15 without crossing the master, but
    # the offset asks for 0.2
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_contact_model()))
           .add_part(5).addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [0, 0, -0.85])
           .enforceContacts(substeps=12, offset=0.2).run())
    assert _slave_zmin(out) > 0.2 - 1e-2


def test_enforce_contacts_offset_never_pushes_closer_nodes_out() -> None:
    # a plate that starts at gap 0.05 with offset 0.2 is held at 0.05, not thrown out
    from HBMToolbox.DynaParser import read_string

    text = _plate_between_masters([0.95])
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(_PLATE_INIT, _PLATE_INIT + [0, 0, -1.0])
           .enforceContacts(substeps=10, offset=0.2).run())
    zs = [float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)]
    # held at its own gap (z=1.0), neither pushed out to the offset (1.15) nor in
    assert max(zs) < 1.0 + 1e-2 and min(zs) > 1.0 - 1e-2


def test_enforce_contacts_touching_node_stays_out_of_a_solid() -> None:
    # a plate resting on the top face of a solid, pushed down, must not enter it: the
    # solid's free faces know which side is outside even where the node starts at gap 0
    from HBMToolbox.DynaParser import read_string

    init = np.array([[-2, -2, 0], [6, -2, 0], [6, 6, 0], [-2, 6, 0]], float)
    out = (KrigingInterpolator(read_string(_block_model(0.0, -1.0))).add_part(5)
           .addControlPoints(init, init + [0, 0, -0.5]).enforceContacts(substeps=10).run())
    assert _slave_zmin(out) > -1e-2


def test_enforce_contacts_does_not_tunnel_a_thin_solid() -> None:
    # a 0.05 solid is crossed in one substep (step 0.3): the end positions are all
    # "outside" again, so the path has to be tested
    from HBMToolbox.DynaParser import read_string

    out = (KrigingInterpolator(read_string(_block_model(1.0, -0.05))).add_part(5)
           .addControlPoints(_PLATE_INIT, _PLATE_INIT + [0, 0, -3.0])
           .enforceContacts(substeps=10).run())
    assert _slave_zmin(out) > -1e-2
    assert _slave_zmin(out) < 0.05


def test_enforce_contacts_non_convergence_is_resolved_and_reported() -> None:
    from HBMToolbox.DynaParser import read_string

    # Without the checker's verdict the unsettled substep is warned of; with it
    # (the default) it is counted, and the warning is left to what the checker
    # finds -- nothing here.
    krig = (KrigingInterpolator(read_string(_contact_model())).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
            .enforceContacts(substeps=1, max_iter=1, check=False))
    with pytest.warns(UserWarning, match="contact"):
        out = krig.run()
    # the last correction is applied, not dropped
    assert -1e-2 < _slave_zmin(out) < 0.05
    assert krig.contacts_unconverged == 1
    assert krig.contacts_penetrating == 0
    assert krig.contacts_change is None
    krig.enforceContacts(substeps=1, max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krig.run()
    assert krig.contacts_unconverged == 1 and krig.contacts_change.ok


def test_enforce_contacts_converged_run_is_silent() -> None:
    from HBMToolbox.DynaParser import read_string

    krig = (KrigingInterpolator(read_string(_contact_model())).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR).enforceContacts(substeps=12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krig.run()
    assert krig.contacts_unconverged == 0 and krig.contacts_penetrating == 0


@pytest.mark.parametrize("masters", [[0.0, 2.0], [2.0, 0.0]])
def test_enforce_contacts_two_masters_converge(masters) -> None:
    from HBMToolbox.DynaParser import read_string

    krig = (KrigingInterpolator(read_string(_plate_between_masters(masters)))
            .add_part(5).addControlPoints(_PLATE_INIT, _PLATE_INIT + [0, 0, -3])
            .enforceContacts(substeps=12))
    krig.run()
    assert krig.contacts_unconverged == 0 and krig.contacts_penetrating == 0


def test_enforce_contacts_side_comes_from_the_reference_coordinates() -> None:
    # the master has already moved above the slave (z=0 -> 2); measured against it the
    # slave looks like it is below; the reference coordinates say it started above
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_plate_between_masters([2.0]))
    ref_ids = np.arange(101, 105)
    ref_xyz = np.array([[-1, -1, 0], [5, -1, 0], [5, 5, 0], [-1, 5, 0]], float)
    plain = (KrigingInterpolator(deck).add_part(5)
             .addControlPoints(_PLATE_INIT, _PLATE_INIT).enforceContacts(substeps=4).run())
    assert _slave_zmin(plain) < 1.01                      # wrong side: left behind
    krig = (KrigingInterpolator(read_string(_plate_between_masters([2.0]))).add_part(5)
            .addControlPoints(_PLATE_INIT, _PLATE_INIT)
            .enforceContacts(substeps=4, reference=(ref_ids, ref_xyz)))
    out = krig.run()
    assert _slave_zmin(out) > 2.0 - 1e-2                  # pushed along by the master


# -- the RBF kernels ---------------------------------------------------------------
_SCALES = {"gaussian": 2.0, "multiquadric": 2.0, "inverse_multiquadric": 2.0,
           "inverse_quadratic": 2.0, "wendland_c0": 3.0, "wendland_c2": 3.0,
           "wendland_c4": 3.0, "wendland_c6": 3.0}
_ALL_KERNELS = sorted(kriging._KERNELS)
_COMPACT = [k for k in _ALL_KERNELS if kriging._KERNELS[k].compact]


def _krig(kernel, initial, current, *, drift="linear", scale="auto", nugget=0.0):
    if scale == "auto":
        scale = _SCALES.get(kernel)
    krig = KrigingInterpolator(_model()).add_part(5).addControlPoints(initial, current)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)         # quintic wants a quadratic drift
        return krig.setCovariance(kernel, drift=drift, nugget=nugget, scale=scale)


def _cloud(n=30, seed=1):
    return np.random.default_rng(seed).uniform(0.0, 3.0, (n, 3))


def test_the_kernel_table_has_every_documented_kernel() -> None:
    assert set(kriging._KERNELS) == {
        "linear", "cubic", "quintic", "thin_plate", "gaussian", "multiquadric",
        "inverse_multiquadric", "inverse_quadratic",
        "wendland_c0", "wendland_c2", "wendland_c4", "wendland_c6"}


@pytest.mark.parametrize("kernel", _ALL_KERNELS)
def test_every_kernel_interpolates_the_control_points(kernel) -> None:
    x = _cloud()
    cur = x + np.random.default_rng(2).normal(0.0, 0.2, x.shape)
    krig = _krig(kernel, x, cur)
    assert np.allclose(krig.displacement(x), cur - x, atol=1e-6)


@pytest.mark.parametrize("kernel", _ALL_KERNELS)
def test_every_kernel_reproduces_an_affine_motion(kernel) -> None:
    x = _cloud()
    A = np.array([[1.1, 0.2, 0.0], [-0.1, 0.9, 0.3], [0.0, 0.1, 1.2]])
    cur = x @ A.T + [1.0, -2.0, 0.5]
    krig = _krig(kernel, x, cur)
    q = np.random.default_rng(3).uniform(0.0, 3.0, (10, 3))
    assert np.allclose(krig.displacement(q), q @ A.T + [1.0, -2.0, 0.5] - q, atol=1e-6)


@pytest.mark.parametrize("kernel", _ALL_KERNELS)
def test_gradient_matches_central_differences(kernel) -> None:
    x = _cloud()
    cur = x + np.random.default_rng(4).normal(0.0, 0.2, x.shape)
    field = _krig(kernel, x, cur).field()
    q = np.random.default_rng(5).uniform(0.2, 2.8, (6, 3)) + 0.0123   # off the centres
    h = 1e-5
    fd = np.empty((len(q), 3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        fd[:, :, j] = (field.displacement(q + e) - field.displacement(q - e)) / (2 * h)
    assert np.allclose(field.gradient(q), fd, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kernel", _COMPACT)
def test_sparse_solution_equals_the_dense_reference(kernel) -> None:
    x = _cloud(40, seed=6)
    d = np.random.default_rng(7).normal(0.0, 0.3, x.shape)
    scale = 1.5
    krig = _krig(kernel, x, x + d, scale=scale)
    n = len(x)
    K = kriging._kernel_values(kernel, np.linalg.norm(x[:, None] - x[None], axis=2), scale)
    P = np.hstack([np.ones((n, 1)), x])
    M = np.block([[K, P], [P.T, np.zeros((4, 4))]])
    sol = np.linalg.solve(M, np.vstack([d, np.zeros((4, 3))]))
    q = np.random.default_rng(8).uniform(0.0, 3.0, (12, 3))
    r = np.linalg.norm(q[:, None] - x[None], axis=2)
    ref = kriging._kernel_values(kernel, r, scale) @ sol[:n] \
        + np.hstack([np.ones((len(q), 1)), q]) @ sol[n:]
    assert np.allclose(krig.displacement(q), ref, atol=1e-8)


def test_cg_path_matches_the_lu_path(monkeypatch) -> None:
    x = _cloud(60, seed=9)
    cur = x + np.random.default_rng(10).normal(0.0, 0.2, x.shape)
    q = np.random.default_rng(11).uniform(0.0, 3.0, (10, 3))
    lu = _krig("wendland_c2", x, cur, scale=1.5).displacement(q)
    monkeypatch.setattr(kriging, "_SPARSE_DIRECT", 10)
    cg = _krig("wendland_c2", x, cur, scale=1.5)
    assert np.allclose(cg.displacement(x), cur - x, atol=1e-6)
    assert np.allclose(cg.displacement(q), lu, atol=1e-6)


@pytest.mark.parametrize("kernel", ["gaussian", "wendland_c2"])
@pytest.mark.parametrize("bad", [None, 0.0, -1.0])
def test_scaled_kernels_need_a_positive_scale(kernel, bad) -> None:
    with pytest.raises(ValueError, match="scale"):
        KrigingInterpolator(_model()).setCovariance(kernel, scale=bad)


def test_unscaled_kernel_rejects_a_scale() -> None:
    with pytest.raises(ValueError, match="scale"):
        KrigingInterpolator(_model()).setCovariance("linear", scale=1.0)


def test_unknown_kernel_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown covariance"):
        KrigingInterpolator(_model()).setCovariance("nope")


def test_compact_kernel_without_drift_leaves_far_nodes_alone() -> None:
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    cur = x + [0.5, 0.2, -0.3]
    krig = _krig("wendland_c2", x, cur, drift="none", scale=2.0)
    far = np.array([[10.0, 0, 0], [0, 5.0, 5.0], [-4.0, -4.0, 0]])
    assert np.all(np.linalg.norm(far[:, None] - x[None], axis=2) > 2.0)
    assert np.array_equal(krig.displacement(far), np.zeros((3, 3)))
    assert np.abs(krig.displacement([[0.4, 0.3, 0.2]])).max() > 0.0


@pytest.mark.parametrize("kernel", _COMPACT)
def test_coplanar_control_points_still_interpolate_with_a_compact_kernel(kernel) -> None:
    rng = np.random.default_rng(12)
    x = np.column_stack([rng.uniform(0, 3, (25, 2)), np.zeros(25)])
    cur = x + rng.normal(0.0, 0.2, x.shape)
    krig = _krig(kernel, x, cur, scale=1.5)
    assert np.allclose(krig.displacement(x), cur - x, atol=1e-6)


def test_superposing_fields_of_different_scale_raises() -> None:
    x = _cloud(20, seed=13)
    cur = x + 0.1
    a = _krig("wendland_c2", x, cur, scale=1.0).field()
    b = _krig("wendland_c2", x, cur, scale=2.0).field()
    with pytest.raises(ValueError, match="different settings"):
        a + b
    assert len(a + a) == 2 * len(a)


def test_field_repr_shows_the_scale() -> None:
    x = _cloud(20, seed=14)
    assert "scale=1.5" in repr(_krig("wendland_c2", x, x + 0.1, scale=1.5).field())
    assert "scale" not in repr(_krig("linear", x, x + 0.1).field())


def test_a_field_pickles_and_deep_copies() -> None:
    import copy
    import pickle

    x = _cloud(40, seed=15)
    cur = x + np.random.default_rng(16).normal(0.0, 0.2, x.shape)
    field = _krig("wendland_c2", x, cur, scale=1.5).field()
    q = np.random.default_rng(17).uniform(0.0, 3.0, (9, 3))
    want = field.displacement(q)                       # builds the k-d tree
    for twin in (pickle.loads(pickle.dumps(field)), copy.deepcopy(field)):
        assert np.array_equal(twin.displacement(q), want)
        assert twin._tree_lock is not field._tree_lock


@pytest.mark.parametrize("failure", ["cg", "ilu"])
def test_a_failing_cg_solve_raises_linalgerror(monkeypatch, failure) -> None:
    """Duplicated control points make the kernel block singular; CG (or the ILU it
    builds) fails and says so as a LinAlgError, whatever the two size limits are."""
    x = _cloud(30, seed=18)
    x = np.vstack([x, x[:5]])
    cur = x + np.random.default_rng(19).normal(0.0, 0.2, x.shape)
    monkeypatch.setattr(kriging, "_SPARSE_DIRECT", 10)
    monkeypatch.setattr(kriging, "_DENSE_SOLVE_WARN", 100)         # CG below it: no dense path
    if failure == "ilu":
        import scipy.sparse.linalg as spl

        def boom(*a, **k):
            raise RuntimeError("Factor is exactly singular")
        monkeypatch.setattr(spl, "spilu", boom)
        monkeypatch.setattr(kriging, "_CG_PLAIN_ITER", 1)
    with pytest.raises(np.linalg.LinAlgError, match="control points"):
        _krig("wendland_c2", x, cur, scale=1.5).displacement(x[:3])


def test_a_drift_below_the_kernels_order_warns() -> None:
    interp = KrigingInterpolator(_model())
    with pytest.warns(UserWarning, match="quintic.*quadratic"):
        interp.setCovariance("quintic", drift="linear")
    with pytest.warns(UserWarning, match="cubic.*linear"):
        interp.setCovariance("cubic", drift="constant")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        interp.setCovariance("cubic", drift="linear")
        interp.setCovariance("linear", drift="constant")
        interp.setCovariance("gaussian", drift="none", scale=1.0)


def test_the_gradient_note_names_the_kinked_kernels() -> None:
    kinked = sorted(k for k, v in kriging._KERNELS.items() if not v.smooth)
    assert kinked == ["linear", "wendland_c0"]


# -- solid free faces: tetrahedra, ten-node tetrahedra ------------------------------------
def _tet_block_deck(n: int = 2) -> Deck:
    """An ``n`` x ``n`` x ``n`` block of unit hexes, each split into 6 tets written
    ``a b c d d d d d`` (the usual LS-DYNA layout), as part 1."""
    from HBMToolbox.DynaParser import read_string

    def nid(i, j, k):
        return 1 + (i * (n + 1) + j) * (n + 1) + k
    lines = ["*KEYWORD", "*NODE"]
    for i in range(n + 1):
        for j in range(n + 1):
            for k in range(n + 1):
                lines.append(f"{nid(i, j, k):8d}{i:16.6f}{j:16.6f}{k:16.6f}")
    lines.append("*ELEMENT_SOLID")
    split = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6),
             (0, 5, 1, 6)]
    eid = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                h = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                     nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
                     nid(i, j + 1, k + 1)]
                for t in split:
                    eid += 1
                    a, b, c, d = (h[q] for q in t)
                    lines.append("".join(f"{v:8d}" for v in (eid, 1, a, b, c, d, d, d, d, d)))
    lines += ["*SECTION_SOLID", "         1         1", "*PART", "block",
              "         1         1         1", "*END", ""]
    return read_string("\n".join(lines))


def test_tet_block_surface_is_only_its_exterior() -> None:
    deck = _tet_block_deck(2)
    tris, orient = kriging.part_facets(deck, [1])
    assert len(tris) == 6 * 4 * 2                         # two triangles per boundary quad
    assert orient.tolist() == [1] * len(tris)
    surface = kriging._MasterSurface(tris, orient)
    rng = np.random.default_rng(5)
    pts = rng.uniform(-0.6, 2.6, size=(400, 3))
    pts = pts[np.abs(np.minimum(pts, 2.0 - pts)).min(axis=1) > 1e-3]   # off the walls
    pts = pts[np.abs(pts - np.clip(pts, 0, 2)).max(axis=1) > 1e-3]
    _xyz, dist, _n = surface.closest(pts, deck.graph.node_coordinates)
    inside = ((pts > 0) & (pts < 2)).all(axis=1)
    assert ((dist < 0) == inside).all()


def _tet10_deck():
    from HBMToolbox.DynaParser import read_string
    return read_string("""*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             0.0             1.0             0.0
       4             0.0             0.0             1.0
       5             0.5             0.0             0.0
       6             0.5             0.5             0.0
       7             0.0             0.5             0.0
       8             0.0             0.0             0.5
       9             0.5             0.0             0.5
      10             0.0             0.5             0.5
*ELEMENT_SOLID
       1       1
       1       2       3       4       5       6       7       8       9      10
*SECTION_SOLID
         1         1
*PART
p
         1         1         1
*END
""")


def test_a_ten_node_tet_gives_the_triangles_of_its_corners() -> None:
    tris = kriging.part_triangles(_tet10_deck(), [1])
    assert sorted(sorted(t) for t in tris) == [[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]]


def test_a_hex_under_two_tets_is_not_a_surface_in_kriging_either() -> None:
    from HBMToolbox.DynaParser import read_string
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0.5, 0.5, 1.5)]
    lines = ["*KEYWORD", "*NODE"] + [f"{1 + i:8d}{x:16.6f}{y:16.6f}{z:16.6f}"
                                     for i, (x, y, z) in enumerate(corners)]
    lines += ["*ELEMENT_SOLID", "".join(f"{v:8d}" for v in (1, 1, *range(1, 9))),
              "".join(f"{v:8d}" for v in (2, 1, 5, 6, 7, 9, 9, 9, 9, 9)),
              "".join(f"{v:8d}" for v in (3, 1, 5, 7, 8, 9, 9, 9, 9, 9)),
              "*SECTION_SOLID", "         1         1", "*PART", "p",
              "         1         1         1", "*END", ""]
    tris = kriging.part_triangles(read_string("\n".join(lines)), [1])
    assert len(tris) == 5 * 2 + 4


# -- enforceContacts: the global contact forms --------------------------------------------
@pytest.mark.parametrize("contact", [
    # blank SURFA on a single surface: every part
    "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         0         0         0\n",
    # SURFATYP 5: every part
    "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         0         0         5\n",
    # SURFATYP 6: every part but those of set 30 (empty here)
    "*SET_PART\n        30\n         9\n"
    "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n        30         0         6\n",
    # part tree branch 40 holding both parts
    "*SET_PART_TREE\n        40\nbody\n        -4        -5\n"
    "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n        40         0         7\n",
    # two-sided, SURFA all parts, SURFB the master part
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         0         4         5         3\n",
])
def test_enforce_contacts_resolves_the_global_forms(contact) -> None:
    from HBMToolbox.DynaParser import read_string
    base = _contact_model()
    text = base.replace("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
                        + "".join(f"{v:>10d}" for v in (5, 4, 3, 3)) + "\n\n", contact)
    assert text != base
    init, cur = _DRIVERS_INIT, _DRIVERS_CUR
    krig = KrigingInterpolator(read_string(text)).add_part(5).addControlPoints(init, cur)
    assert len(krig._build_contact_surfaces()) >= 1 and krig.contacts_skipped == []
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(init, cur).enforceContacts(substeps=12).run())
    assert -1e-2 < _slave_zmin(out) < 0.05                # rests on the master plate


def test_a_part_tree_the_deck_does_not_define_stays_skipped() -> None:
    from HBMToolbox.DynaParser import read_string
    base = _contact_model()
    text = base.replace("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
                        + "".join(f"{v:>10d}" for v in (5, 4, 3, 3)) + "\n\n",
                        "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n        40         0         7\n")
    krig = KrigingInterpolator(read_string(text)).add_part(5)
    assert krig._build_contact_surfaces() == []
    [skip] = krig.contacts_skipped
    assert "SURFA (type 7)" in skip.why


def test_an_unresolved_surfa_parameter_is_not_every_part() -> None:
    """A blank SURFA of the single-surface form is every part; one that names a
    &parameter the deck does not define is a side not found -- skipped and said,
    not widened to the whole model."""
    from HBMToolbox.DynaParser import read_string
    base = _contact_model()
    text = base.replace("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
                        + "".join(f"{v:>10d}" for v in (5, 4, 3, 3)) + "\n\n",
                        "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n&missing           0         2\n")
    assert text != base
    krig = KrigingInterpolator(read_string(text)).add_part(5)
    assert krig._build_contact_surfaces() == [] and krig._contact_back == []
    [skip] = krig.contacts_skipped
    assert "SURFA (type 2)" in skip.why


def test_the_side_off_a_sharp_edge_is_that_of_the_facet_faced_most_squarely() -> None:
    # A 20 degree wedge: bottom z = 0 (normal -z), top through the edge x = 0
    # (z = x tan 20). Off the sharp edge a point outside is behind the plane of one
    # of the two faces; whichever facet is numbered first must not decide the side.
    tan = np.tan(np.radians(20.0))
    xyz = {1: (0, 0, 0), 2: (0, 10, 0), 3: (10, 0, 0), 4: (10, 10, 0),
           5: (10, 0, 10 * tan), 6: (10, 10, 10 * tan)}
    tris = [(1, 2, 4), (1, 4, 3),            # bottom, outward -z
            (1, 5, 6), (1, 6, 2),            # top, outward up
            (3, 4, 6), (3, 6, 5),            # back x = 10
            (1, 3, 5), (2, 6, 4)]            # the two triangular sides
    rng = np.random.default_rng(1)
    points = rng.uniform((-3, 1, -3), (9, 9, 6), (4000, 3))
    inside = (points[:, 0] > 0) & (points[:, 2] > 0) & (points[:, 2] < points[:, 0] * tan)
    for order in (tris, tris[::-1]):
        surface = kriging._MasterSurface(order, np.ones(len(order), dtype=np.int8))
        _cp, sd, normal, facet = surface.closest(
            points, lambda n: np.array(xyz[n], float), with_facet=True)
        assert ((sd < 0) == inside).all()
        # the normal returned is the deciding facet's: the point is on the side it says
        assert ((sd > 0) == (((points - _cp) * normal).sum(1) > 0)).all()


def test_a_closest_point_on_the_rim_of_an_open_surface_is_told() -> None:
    xyz = {1: (0, 0, 0), 2: (4, 0, 0), 3: (4, 4, 0), 4: (0, 4, 0)}
    surface = kriging._MasterSurface([(1, 2, 3), (1, 3, 4)])
    points = np.array([[2.0, 1.0, 1.0],      # over the surface
                       [2.0, 2.0, -1.0],     # under it, on the shared diagonal
                       [6.0, 2.0, 1.0],      # beside an edge
                       [6.0, 2.0, -1.0],
                       [-1.0, -1.0, 0.5]])   # beside a corner
    out = surface.closest(points, lambda n: np.array(xyz[n], float), with_border=True)
    assert len(out) == 4
    assert out[3].tolist() == [False, False, True, True, True]
    # a closed surface has no rim
    tet = kriging._MasterSurface([(1, 3, 2), (1, 2, 4), (2, 3, 4), (3, 1, 4)])
    corners = {1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 1, 0), 4: (0, 0, 1)}
    beside = tet.closest(np.array([[2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]]),
                         lambda n: np.array(corners[n], float), with_border=True)[3]
    assert not beside.any()


def test_enforce_contacts_lets_a_node_pass_beside_an_open_master() -> None:
    from HBMToolbox.DynaParser import read_string

    # The plate (z = 1 over [0, 4]^2) moves 20 along x and 3 down: every node
    # leaves the master's extent ([-1, 5]^2 at z = 0) before it reaches its level,
    # so nothing is crossed. The side of the rim facet's plane flips all the same.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krig = (KrigingInterpolator(read_string(_contact_model())).add_part(5)
                .addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [20.0, 0.0, -3.0])
                .enforceContacts(substeps=12))
        out = krig.run()
    z = [float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)]
    assert np.allclose(z, -2.0, atol=1e-6)
    assert krig.contacts_penetrating == 0


def test_enforce_contacts_releases_a_node_that_slides_off_the_rim() -> None:
    from HBMToolbox.DynaParser import read_string

    # 3 along x and 3 down: the plate lands on the master first (its level is
    # reached after a third of the way, over the surface) and is then carried on
    # past the rim at x = 5. What is still over the master rests on it; what has
    # left it goes where the target puts it and is not held at the master's level.
    krig = (KrigingInterpolator(read_string(_contact_model())).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [3.0, 0.0, -3.0])
            .enforceContacts(substeps=24))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = krig.run()
    xyz = np.array([out.graph.node_coordinates(n) for n in range(1, 26)])
    over = xyz[:, 0] <= 5.0
    assert over.any() and (~over).any()
    assert (xyz[over, 2] > -1e-2).all()
    assert xyz[~over, 2].min() < -0.5


def test_enforce_contacts_tells_another_sheet_of_the_surface_from_a_crossing() -> None:
    from HBMToolbox.DynaParser import read_string

    # The master has a second sheet at z = 7, wound like the first: the plate
    # (z = 1) is over the lower sheet and under the upper one, in reach of
    # neither after rising 3. Half way the upper sheet becomes the nearest and
    # the sign of the distance turns -- nothing was crossed, and the plate must
    # not be put through the upper sheet for it.
    text = _contact_model()
    upper = "".join(f"{nid:>8d}{float(x):>16}{float(y):>16}{7.0:>16}\n" for nid, (x, y)
                    in zip(range(201, 205), [(-1, -1), (5, -1), (5, 5), (-1, 5)], strict=True))
    text = text.replace("*ELEMENT_SHELL\n", upper + "*ELEMENT_SHELL\n").replace(
        "*SECTION_SHELL", "".join(f"{v:>8d}" for v in (101, 4, 201, 202, 203, 204))
        + "\n*SECTION_SHELL")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krig = (KrigingInterpolator(read_string(text)).add_part(5)
                .addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [0.0, 0.0, 3.0])
                .enforceContacts(substeps=6, offset=0.5))
        out = krig.run()
    z = [float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)]
    assert np.allclose(z, 4.0, atol=1e-6)
    assert krig.contacts_penetrating == 0
    # ... while a plate that does reach the upper sheet is held under it
    krig = (KrigingInterpolator(read_string(text)).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [0.0, 0.0, 8.0])
            .enforceContacts(substeps=16, offset=0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = krig.run()
    assert max(float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)) < 6.5 + 1e-2


def test_enforce_contacts_a_node_that_comes_round_the_rim_is_not_through() -> None:
    from HBMToolbox.DynaParser import read_string

    # In the reference the master lies under the plate (the plate on its upper
    # side). In the model it stands 10 along x and 1 above the plate's level:
    # the plate starts beside it, and the motion carries it under the master.
    # It came round the rim; holding it "above" would put it through.
    text = _contact_model()
    corners = [(-1, -1), (5, -1), (5, 5), (-1, 5)]
    for nid, (x, y) in zip(range(101, 105), corners, strict=True):
        was = f"{nid:>8d}{float(x):>16}{float(y):>16}{0.0:>16}"
        assert was in text
        text = text.replace(was, f"{nid:>8d}{float(x + 10):>16}{float(y):>16}{2.0:>16}")
    reference = (list(range(101, 105)), [(x, y, 0.0) for x, y in corners])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krig = (KrigingInterpolator(read_string(text)).add_part(5)
                .addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [10.0, 0.0, 0.0])
                .enforceContacts(substeps=20, offset=0.5, reference=reference))
        out = krig.run()
    xyz = np.array([out.graph.node_coordinates(n) for n in range(1, 26)])
    assert np.allclose(xyz[:, 2], 1.0, atol=1e-6)
    assert np.isclose(xyz[:, 0].min(), 10.0) and krig.contacts_penetrating == 0


def test_enforce_contacts_sees_past_the_facets_a_kriged_node_is_a_corner_of() -> None:
    from HBMToolbox.DynaParser import read_string

    # A strip (part 6, not kriged) hangs on the plate's edge y = 0: it shares the
    # plate's nodes 1 and 2. Both the strip and the master are the contact's other
    # side. The shared nodes are at distance 0 from the strip whatever happens --
    # the nearest facet they have -- and must be held on the master all the same.
    text = _contact_model()
    strip = "".join(f"{nid:>8d}{float(x):>16}{-1.0:>16}{1.0:>16}\n"
                    for nid, x in ((301, 0), (302, 1)))
    text = text.replace("*ELEMENT_SHELL\n", strip + "*ELEMENT_SHELL\n").replace(
        "*SECTION_SHELL", "".join(f"{v:>8d}" for v in (200, 6, 301, 302, 2, 1))
        + "\n*SECTION_SHELL").replace(
        "*PART\nmaster", "*PART\nstrip\n" + f"{6:>10d}{1:>10d}\n*PART\nmaster").replace(
        "".join(f"{v:>10d}" for v in (5, 4, 3, 3)),
        "".join(f"{v:>10d}" for v in (5, 9, 3, 2))).replace(
        "*END", "*SET_PART\n" + f"{9:>10d}\n" + f"{4:>10d}{6:>10d}\n*END")
    deck = read_string(text)
    krig = (KrigingInterpolator(deck).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR).enforceContacts(substeps=12))
    [(slaves, surf)] = krig._build_contact_surfaces()
    assert {1, 2} <= set(slaves)
    assert not ({1, 2} & set(surf.node_ids.tolist()))        # the strip's facet is out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                      # (the unanchored warning)
        out = krig.run()
    assert _slave_zmin(out) > -1e-2
    assert krig.contacts_penetrating == 0


def _junction_model() -> str:
    """The plate of :func:`_contact_model` over a master with a T-junction at
    x = 2: sheet A (x <= 2, wound to +z), sheet B (x >= 2, wound to -z) and a
    web C hanging down from their common edge. Three facets a side meet at that
    edge, so no winding is carried across it."""
    def node(nid, x, y, z):
        return f"{nid:>8d}{float(x):>16}{float(y):>16}{float(z):>16}"

    text = _contact_model()
    for nid, (x, y) in ((102, (5, -1)), (103, (5, 5))):
        assert node(nid, x, y, 0.0) in text
        text = text.replace(node(nid, x, y, 0.0), node(nid, 2, y, 0.0))
    more = "\n".join([node(105, 5, -1, 0), node(106, 5, 5, 0),
                      node(107, 2, -1, -3), node(108, 2, 5, -3)]) + "\n"
    shells = "".join("".join(f"{v:>8d}" for v in row) + "\n" for row in (
        (201, 4, 102, 103, 106, 105),          # B: the other way round
        (202, 4, 102, 107, 108, 103)))         # C: the web
    return (text.replace("*ELEMENT_SHELL\n", more + "*ELEMENT_SHELL\n")
            .replace("*SECTION_SHELL", shells + "*SECTION_SHELL"))


def test_the_sheets_of_a_surface_end_where_three_facets_meet() -> None:
    from HBMToolbox.DynaParser import read_string

    krig = KrigingInterpolator(read_string(_junction_model())).add_part(5)
    [(_slaves, surf)] = krig.enforceContacts()._build_contact_surfaces()
    sheets = surf.sheets()
    assert len(surf.tri_nids) == 6 and len(set(sheets.tolist())) == 3
    by_sheet = {}
    for tri, sheet in zip(surf.tri_nids.tolist(), sheets.tolist(), strict=True):
        by_sheet.setdefault(sheet, set()).update(tri)
    assert sorted(map(sorted, by_sheet.values())) == [
        [101, 102, 103, 104], [102, 103, 105, 106], [102, 103, 107, 108]]
    # without the web the two halves are one sheet, and wound alike
    [(_s, plain)] = (KrigingInterpolator(read_string(
        _junction_model().replace("".join(f"{v:>8d}" for v in (202, 4, 102, 107, 108, 103))
                                  + "\n", ""))).add_part(5).enforceContacts()
        ._build_contact_surfaces())
    assert len(set(plain.sheets().tolist())) == 1


def test_a_tie_at_a_junction_edge_keeps_the_sheet_of_the_point() -> None:
    from HBMToolbox.DynaParser import read_string

    # On the edge where sheets A, B and the web C meet, every facet there is at
    # the distance of rounding; the point stays on the sheet it was on. A facet
    # of another sheet that is nearer by more than the tolerance still wins.
    krig = KrigingInterpolator(read_string(_junction_model())).add_part(5)
    [(_slaves, surf)] = krig.enforceContacts()._build_contact_surfaces()
    graph = krig.graph

    def resolve(n):
        return np.asarray(graph.node_coordinates(n), dtype=float)

    sheets = surf.sheets()
    web = sheets[[i for i, t in enumerate(surf.tri_nids.tolist()) if 107 in t][0]]
    pts = np.array([[2.0 + 1e-15, 2.0, -1e-15], [2.0, 2.0, -0.5]])
    cps, sd, nrm, facet = surf.closest(pts, resolve, with_facet=True)
    for own in sorted(set(sheets.tolist()) - {web}):
        _c, sd2, _n, f2 = surf.keep_sheet(pts, resolve, np.array([own, own]), 1e-4,
                                          cps, sd, nrm, facet)
        assert sheets[f2[0]] == own and abs(sd2[0]) < 1e-12
        assert sheets[f2[1]] == web                    # half way down the web


def test_enforce_contacts_keeps_a_side_per_sheet_across_a_junction() -> None:
    from HBMToolbox.DynaParser import read_string

    # The plate comes down 3 while sliding 1.5 along x: nodes that start over
    # sheet A end over sheet B, whose normal points the other way. They are on
    # top of both; reading B with A's side held them the gap *below* it. With
    # no gap a node slides from A onto B in their plane, and must stay on top --
    # also when rounding (other CPUs: noise in the drivers here) hands it to the
    # web C for a pass on the way, where it has no side.
    noise = np.random.default_rng(0).normal(scale=1e-13, size=(2, *np.shape(_DRIVERS_INIT)))
    for offset, eps in ((0.3, 0.0), (0.0, 0.0), (0.0, noise[0]), (0.0, noise[1])):
        krig = (KrigingInterpolator(read_string(_junction_model())).add_part(5)
                .addControlPoints(_DRIVERS_INIT, _DRIVERS_INIT + [1.5, 0.0, -3.0] + eps)
                .enforceContacts(substeps=12, offset=offset))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = krig.run()
        xyz = np.array([out.graph.node_coordinates(n) for n in range(1, 26)])
        over = xyz[:, 0] <= 5.0
        assert over.sum() >= 15 and (xyz[over, 2] > offset - 2e-2).all(), offset
        assert krig.contacts_penetrating == 0


def _fold_model(slope: float = 0.3) -> str:
    """The plate of :func:`_contact_model` over a master folded along x = 2.1:
    two facets, wound alike, that rise from their common edge either side."""
    def node(nid, x, y, z):
        return f"{nid:>8d}{float(x):>16}{float(y):>16}{float(z):>16}"

    text = _contact_model()
    for nid, (x, y) in ((101, (-1, -1)), (104, (-1, 5))):
        assert node(nid, x, y, 0.0) in text
        text = text.replace(node(nid, x, y, 0.0), node(nid, x, y, round(3.1 * slope, 6)))
    for nid, (x, y) in ((102, (5, -1)), (103, (5, 5))):
        assert node(nid, x, y, 0.0) in text
        text = text.replace(node(nid, x, y, 0.0), node(nid, 2.1, y, 0.0))
    more = "\n".join([node(105, 5.2, -1, round(3.1 * slope, 6)),
                      node(106, 5.2, 5, round(3.1 * slope, 6))]) + "\n"
    shell = "".join(f"{v:>8d}" for v in (201, 4, 102, 105, 106, 103)) + "\n"
    return (text.replace("*ELEMENT_SHELL\n", more + "*ELEMENT_SHELL\n")
            .replace("*SECTION_SHELL", shell + "*SECTION_SHELL"))


def test_enforce_contacts_holds_a_node_in_a_fold_on_both_facets() -> None:
    from HBMToolbox.DynaParser import read_string

    # The plate comes down into the fold. On the plane of the facet one side a
    # node next to the edge is inside the gap of the facet the other side, so
    # its closest facet -- and its target -- turned with every pass and no
    # substep settled. Held on both it rests in the fold, the gap off each.
    slope, offset = 0.3, 0.3
    krig = (KrigingInterpolator(read_string(_fold_model(slope))).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
            .enforceContacts(substeps=6, offset=offset))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = krig.run()
    assert krig.contacts_unconverged == 0 and krig.contacts_penetrating == 0
    xyz = np.array([out.graph.node_coordinates(n) for n in range(1, 26)])
    gap = (xyz[:, 2] - slope * np.abs(xyz[:, 0] - 2.1)) / np.hypot(1.0, slope)
    assert (gap > offset - 1e-3).all()
    assert (gap < offset + 1e-3).sum() >= 10          # and it does lie on them


def test_the_morphs_node_table_is_what_node_by_node_gives() -> None:
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_contact_model())
    graph = deck.graph
    arr = np.arange(6, dtype=float).reshape(2, 3) + 50.0
    kept: dict = {}
    nodes = kriging._MovingNodes(graph, {3: 0, 101: 1}, arr, kept)
    ids = np.array([1, 3, 101, 104], dtype=np.int64)
    assert np.array_equal(nodes.many(ids), [nodes(int(n)) for n in ids])
    assert np.array_equal(nodes.many(ids)[[1, 2]], arr)
    assert not nodes.still(ids) and nodes.still(np.array([1, 2, 104], dtype=np.int64))
    # another position array over the same table: the model is not read again
    later = kriging._MovingNodes(graph, {3: 0, 101: 1}, arr + 1.0, kept)
    assert np.array_equal(later.many(ids)[[1, 2]], arr + 1.0)
    assert np.array_equal(later.many(ids)[[0, 3]], nodes.many(ids)[[0, 3]])


# -- enforceContacts(thickness=True) ----------------------------------------------
def _thick_text(thickness: float = 0.4, sast: float | None = None, sbst: float | None = None,
                slave_z: float = 1.0) -> str:
    """`_contact_model` with a shell thickness on the sections (and SAST / SBST)."""
    text = _contact_model().replace(
        "*SECTION_SHELL\n" + _f10i(1) + _f10i(2),
        "*SECTION_SHELL\n" + _f10i(1) + _f10i(2) + "\n" + "".join(
            f"{thickness:>10}" for _ in range(4)))
    if sast is not None or sbst is not None:
        card = f"{1.0:>10}{1.0:>10}{sast or 0.0:>10}{sbst or 0.0:>10}"
        text = text.replace(_f10i(5) + _f10i(4) + _f10i(3) + _f10i(3) + "\n\n",
                            _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3) + "\n\n" + card + "\n")
    return text


def _thick_run(text: str, **kw):
    from HBMToolbox.DynaParser import read_string

    deck = read_string(text)                    # morphed in place: the master stays in it
    (KrigingInterpolator(deck).add_part(5)
     .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
     .enforceContacts(substeps=12, **kw).morph(deck))
    return deck


def test_enforce_contacts_thickness_rests_at_the_contact_thickness() -> None:
    from HBMToolbox.Tools import PenetrationChecker

    text = _thick_text(0.4)
    plain = _thick_run(text, thickness=False)
    thick = _thick_run(text)
    assert abs(_slave_zmin(plain)) < 1e-2                       # mid-surfaces: z = 0
    assert abs(_slave_zmin(thick) - 0.4) < 1e-2                 # (0.4 + 0.4) / 2
    assert not PenetrationChecker(thick).run().penetrations
    assert PenetrationChecker(plain).run().penetrations


def test_enforce_contacts_thickness_adds_to_the_offset() -> None:
    out = _thick_run(_thick_text(0.4), thickness=True, offset=0.1)
    assert abs(_slave_zmin(out) - 0.5) < 1e-2


def test_enforce_contacts_thickness_uses_the_card_override() -> None:
    # SAST 0.2 for SURFA (the slave's side), SBST 0.6 for SURFB (the master facet)
    out = _thick_run(_thick_text(0.4, sast=0.2, sbst=0.6), thickness=True)
    assert abs(_slave_zmin(out) - 0.4) < 1e-2                   # (0.2 + 0.6) / 2


def test_enforce_contacts_thickness_never_pushes_a_closer_node_out() -> None:
    # the plate starts 0.3 above the master: closer than the 0.4 the thicknesses ask
    from HBMToolbox.DynaParser import read_string

    text = _thick_text(0.4).replace(_f16f(1.0), _f16f(0.3))
    init = _DRIVERS_INIT + [0, 0, -0.7]
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(init, init + [0, 0, -1.0])
           .enforceContacts(substeps=10, thickness=True).run())
    zs = [float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)]
    assert max(zs) < 0.3 + 1e-2 and min(zs) > 0.3 - 1e-2


def test_enforce_contacts_thickness_solid_master_counts_node_thickness_only() -> None:
    from HBMToolbox.DynaParser import read_string

    nodes, shells = _slave_grid_lines(1.0)
    corners = [(-1, -1), (5, -1), (5, 5), (-1, 5)]
    for nid, (x, y) in zip(range(101, 105), corners, strict=True):
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(-1.0))
    for nid, (x, y) in zip(range(105, 109), corners, strict=True):
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(0.0))
    text = "\n".join(
        ["*KEYWORD", *nodes, *shells,
         "*ELEMENT_SOLID",
         "".join(_f8i(v) for v in (100, 4, 101, 102, 103, 104, 105, 106, 107, 108)),
         "*SECTION_SHELL", _f10i(1) + _f10i(2), "".join(f"{0.4:>10}" for _ in range(4)),
         "*SECTION_SOLID", _f10i(2) + _f10i(1),
         "*PART", "slave", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(2),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])
    out = (KrigingInterpolator(read_string(text)).add_part(5)
           .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR)
           .enforceContacts(substeps=12, thickness=True).run())
    assert abs(_slave_zmin(out) - 0.2) < 1e-2                   # 0.4 / 2 + 0 / 2


# -- enforceContacts: starts inside a solid, partner nodes, edge-on ---------------------
def _inside_run(dz: float):
    """The plate starting 0.3 inside the solid block, its drivers moved by ``dz``."""
    from HBMToolbox.DynaParser import read_string

    init = _PLATE_INIT - [0.0, 0.0, _PLATE_INIT[0, 2] + 0.3]
    krig = (KrigingInterpolator(read_string(_block_model(-0.3, -1.0))).add_part(5)
            .addControlPoints(init, init + [0.0, 0.0, dz]).enforceContacts(substeps=10))
    out = krig.run()
    return krig, [float(out.graph.node_coordinates(n)[2]) for n in range(1, 26)]


def test_enforce_contacts_lets_a_node_that_starts_inside_a_solid_leave() -> None:
    # it used to count as being on "its side" inside, and was held at the face from
    # within: z = 0 instead of 1.7
    krig, zs = _inside_run(2.0)
    assert krig.contacts_initially_inside == 25
    assert np.allclose(zs, 1.7, atol=1e-6)
    assert krig.contacts_penetrating == 0


def test_enforce_contacts_holds_a_node_inside_a_solid_from_going_deeper() -> None:
    # ... and was free to sink: z = -0.6
    _krig, zs = _inside_run(-0.3)
    assert np.allclose(zs, -0.3, atol=1e-6)


def _hex_grid(first: int, n: tuple, lo: tuple, hi: tuple):
    """Node lines, connectivity rows and the ``(N, 3)`` coordinates of a hex block."""
    axes = [np.linspace(a, b, k + 1) for a, b, k in zip(lo, hi, n, strict=True)]
    nx, ny, nz = n

    def nid(i, j, k):
        return first + (i * (ny + 1) + j) * (nz + 1) + k

    xyz = np.array([[x, y, z] for x in axes[0] for y in axes[1] for z in axes[2]])
    lines = [_f8i(first + r) + "".join(_f16f(float(v)) for v in p)
             for r, p in enumerate(xyz)]
    hexes = [[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
              nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
              nid(i, j + 1, k + 1)]
             for i in range(nx) for j in range(ny) for k in range(nz)]
    return lines, hexes, xyz


def _punch_model(contact: tuple[int, int]):
    """A coarse block (part 2, 10-wide elements) over a small punch (part 1) that
    sits under the middle of one of its faces: no node of the block meets it."""
    from HBMToolbox.DynaParser import read_string

    big_n, big_h, big_xyz = _hex_grid(1, (2, 2, 2), (-10, -10, 0.5), (10, 10, 10))
    small_n, small_h, _ = _hex_grid(101, (2, 2, 1), (3.0, 3.0, -4.0), (7.0, 7.0, 0.0))
    solids = [_f8i(e + 1) + _f8i(pid) + "".join(_f8i(v) for v in row)
              for e, (pid, row) in enumerate([(2, r) for r in big_h]
                                             + [(1, r) for r in small_h])]
    text = "\n".join(
        ["*KEYWORD", "*NODE", *big_n, *small_n, "*ELEMENT_SOLID", *solids,
         "*SECTION_SOLID", _f10i(1) + _f10i(1),
         "*PART", "punch", _f10i(1) + _f10i(1), "*PART", "block", _f10i(2) + _f10i(1),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(contact[0]) + _f10i(contact[1]) + _f10i(3) + _f10i(3), "", "*END", ""])
    return read_string(text), big_xyz


@pytest.mark.parametrize("contact", [(2, 1), (1, 2)])
def test_enforce_contacts_keeps_partner_nodes_out_of_the_kriged_facets(contact) -> None:
    """A morph holds the kriged nodes off the partner's facets; the partner's nodes
    against the kriged facets is the other half. With elements coarser than the
    partner no kriged node meets it at all, and the block came down over the punch
    by the whole 2.5."""
    from HBMToolbox.Tools import PenetrationChecker

    deck, xyz = _punch_model(contact)
    top = xyz[xyz[:, 2] > 9.9]
    krig = (KrigingInterpolator(deck).add_part(2)
            .addControlPoints(top, top + [0.0, 0.0, -3.0]).enforceContacts(substeps=10))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # converged: no warning
        krig.morph(deck)
    assert krig.contacts_penetrating == 0
    # (to the 1e-4 the enforcement works to; the checker looks closer)
    assert max((p.depth for p in PenetrationChecker(deck).run().penetrations),
               default=0.0) < 1e-3
    assert np.isclose(deck.graph.node_coordinates(3)[2], 7.0)     # the top went down


def test_without_the_partner_nodes_the_block_comes_down_over_the_punch(monkeypatch) -> None:
    from HBMToolbox.Tools import PenetrationChecker

    deck, xyz = _punch_model((2, 1))
    top = xyz[xyz[:, 2] > 9.9]
    krig = (KrigingInterpolator(deck).add_part(2)
            .addControlPoints(top, top + [0.0, 0.0, -3.0]).enforceContacts(substeps=10))
    build = krig._build_contact_surfaces

    def nodes_only():
        pairs = build()
        krig._contact_back = []
        return pairs

    monkeypatch.setattr(krig, "_build_contact_surfaces", nodes_only)
    krig.morph(deck)
    assert max(p.depth for p in PenetrationChecker(deck).run().penetrations) > 2.0


@pytest.mark.parametrize("contact", [(2, 1), (1, 2)])
def test_a_corner_left_out_of_the_morph_stays_and_the_others_give_way(contact) -> None:
    """``node_ids`` without one corner of the block, far from the punch: that corner
    stays where it is, but the facets over the punch still give way. One corner not
    morphed used to switch the partner nodes off for the whole surface, and the
    block came down over the punch by 2.5 with none counted."""
    from HBMToolbox.Tools import PenetrationChecker

    deck, xyz = _punch_model(contact)
    corner = deck.graph.node_coordinates(1).copy()
    top = xyz[xyz[:, 2] > 9.9]
    krig = (KrigingInterpolator(deck).add_part(2)
            .addControlPoints(top, top + [0.0, 0.0, -3.0]).enforceContacts(substeps=10))
    krig.morph(deck, node_ids=list(range(2, 28)))
    assert krig.contacts_penetrating == 0
    assert max((p.depth for p in PenetrationChecker(deck).run().penetrations),
               default=0.0) < 1e-3
    assert np.array_equal(deck.graph.node_coordinates(1), corner)
    assert np.isclose(deck.graph.node_coordinates(3)[2], 7.0)     # the top went down


def test_a_block_that_goes_through_the_punch_in_one_substep_is_reported() -> None:
    """In one substep the coarse block goes 20 down, right through the punch, and
    ends clear of it: at the end no punch node is inside it. The path does cross
    the punch, and with the top prescribed below the punch there is no way round it
    -- that is said, not passed as converged and free of penetration."""
    deck, xyz = _punch_model((2, 1))
    top = xyz[xyz[:, 2] > 9.9]
    krig = (KrigingInterpolator(deck).add_part(2)
            .addControlPoints(top, top + [0.0, 0.0, -20.0]).enforceContacts(substeps=1))
    with pytest.warns(UserWarning, match="CONTACTS VIOLATED.*substep"):
        krig.morph(deck)
    assert krig.contacts_penetrating > 0
    assert krig.contacts_change.new and krig.contacts_change.crossed


def test_enforce_contacts_works_far_from_the_origin() -> None:
    """The plate of :func:`_contact_model` 100 000 up, control points with it: it
    rests on the master as it does at the origin. A tolerance relative to the
    coordinates (``np.allclose``) took the targets' last corrections for nothing
    there, and every node ended 0.25 inside."""
    from HBMToolbox.DynaParser import read_string
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    up = np.array([0.0, 0.0, 1e5])
    deck = read_string(_contact_model())
    for kw in deck.keywords:
        if isinstance(kw, NodeKeyword) and len(kw.table):
            kw.set_coordinates(kw.coordinates + up)
    out = (KrigingInterpolator(deck).add_part(5)
           .addControlPoints(_DRIVERS_INIT + up, _DRIVERS_CUR + up)
           .enforceContacts(substeps=12).run())
    assert -1e-2 < _slave_zmin(out) - up[2] < 0.05


def test_points_on_a_facet_are_not_beside_it() -> None:
    """A point on a facet -- within rounding of it -- does not look at it edge-on:
    the angle of a rounding-size distance is rounding too. Two thirds of such points
    counted as beside the surface, and a node held on it then took going through
    it next for coming round its rim."""
    from HBMToolbox.Tools.kriging import _MasterSurface

    xyz = {1: (0.0, 0.0, 0.0), 2: (4.0, 0.3, 1.7), 3: (0.7, 3.9, -1.1), 4: (4.2, 4.4, 0.9)}
    surf = _MasterSurface([(1, 2, 4), (1, 4, 3)])
    corners = np.array([xyz[1], xyz[2], xyz[4]], dtype=float)
    pts = np.random.default_rng(1).dirichlet([2, 2, 2], 400) @ corners
    _c, sd, _n, beside = surf.closest(pts, lambda n: np.array(xyz[n], float),
                                      with_border=True)
    assert np.abs(sd).max() < 1e-12 and not beside.any()


def test_a_point_edge_on_to_a_fold_is_beside_the_surface() -> None:
    """Past the ridge of a sharp fold a point sees both flanks edge-on, and the sign
    of its distance is rounding. It counts as beside the surface, like one past a
    free border; over a flank, or off a right-angled fold, it does not."""
    from HBMToolbox.Tools.kriging import _MasterSurface

    def fold(drop: float):
        xyz = {1: (0, 0, 1), 2: (0, 4, 1), 3: (-drop, 0, 0), 4: (-drop, 4, 0),
               5: (drop, 0, 0), 6: (drop, 4, 0)}
        return _MasterSurface([(1, 2, 4), (1, 4, 3), (2, 1, 5), (2, 5, 6)]), xyz

    sharp, xyz = fold(0.05)                               # flanks almost back to back
    *_, beside = sharp.closest(np.array([[0.02, 2.0, 3.0], [-0.02, 2.0, 3.0]]),
                               lambda n: np.array(xyz[n], float), with_border=True)
    assert beside.all()
    *_, beside = sharp.closest(np.array([[1.0, 2.0, 0.5]]),
                               lambda n: np.array(xyz[n], float), with_border=True)
    assert not beside.any()                               # squarely over a flank
    roof, xyz = fold(1.0)                                 # a right angle at the ridge
    *_, beside = roof.closest(np.array([[0.02, 2.0, 3.0], [-0.02, 2.0, 3.0]]),
                              lambda n: np.array(xyz[n], float), with_border=True)
    assert not beside.any()


def test_shell_facets_are_wound_alike() -> None:
    """A sheet numbered now clockwise, now anticlockwise would flip the sign of a
    distance under a node that only moves on to the next element."""
    from HBMToolbox.Tools.kriging import _MasterSurface, _wound_alike

    n = 6
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1) + 1
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]],
                     -1).reshape(-1, 4)
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    rng = np.random.default_rng(5)
    turn = rng.random(len(tris)) < 0.5
    turn[0] = False
    mixed = tris.copy()
    mixed[turn] = mixed[turn][:, [0, 2, 1]]
    none = np.zeros(len(tris), dtype=np.int8)
    assert _wound_alike(tris, none) is tris               # consistent: left alone

    def canon(a):
        k = a.argmin(axis=1)
        return np.take_along_axis(a, (k[:, None] + np.arange(3)) % 3, axis=1)

    assert np.array_equal(canon(_wound_alike(mixed, none)), canon(tris))
    # a solid's free faces (known side) are never turned
    assert np.array_equal(_wound_alike(mixed, np.ones(len(tris), dtype=np.int8)), mixed)
    # ... and the sign over the scrambled sheet is one sign
    xy = {int(v): (float(i), float(j), 0.0) for (i, j), v in np.ndenumerate(idx)}
    pts = np.column_stack([rng.uniform(0.2, n - 0.2, (50, 2)), np.full(50, 0.3)])
    _cp, sd, _n = _MasterSurface(mixed).closest(pts, lambda q: np.array(xy[q]))
    assert (sd > 0).all() or (sd < 0).all()


@pytest.mark.parametrize("contact", [(2, 1), (1, 2)])
def test_parts_kriged_together_are_not_checked_against_each_other(contact) -> None:
    """Block and punch kriged together move as one field: the contact between them
    is not enforced, in neither direction."""
    deck, xyz = _punch_model(contact)
    top = xyz[xyz[:, 2] > 9.9]
    krig = (KrigingInterpolator(deck).add_part(1).add_part(2)
            .addControlPoints(top, top + [0.0, 0.0, -3.0]).enforceContacts(substeps=2))
    assert krig._build_contact_surfaces() == []
    assert krig._contact_back == []


def test_enforce_contacts_warns_of_loose_interface_nodes() -> None:
    """A node part 2 shares with part 1 that no control point holds drags part 1
    along; enforceContacts says so, and an anchored interface is quiet."""
    from HBMToolbox.DynaParser import read_string

    nodes, hexes, xyz = _hex_grid(1, (1, 1, 2), (0, 0, 0), (1, 1, 2))
    solids = [_f8i(e + 1) + _f8i(e + 1) + "".join(_f8i(v) for v in row)
              for e, row in enumerate(hexes)]
    text = "\n".join(
        ["*KEYWORD", "*NODE", *nodes, "*ELEMENT_SOLID", *solids,
         "*SECTION_SOLID", _f10i(1) + _f10i(1),
         "*PART", "a", _f10i(1) + _f10i(1), "*PART", "b", _f10i(2) + _f10i(1),
         "*CONTACT_AUTOMATIC_SINGLE_SURFACE", "", "", "*END", ""])
    far = np.array([[x, y, z] for x in (-5, 6) for y in (-5, 6) for z in (-5, 7)], float)

    def morph(anchor: bool):
        deck = read_string(text)
        krig = KrigingInterpolator(deck).add_part(2)
        if anchor:
            krig.control.addMeshedPoints(deck.graph, [2])
        krig.addControlPoints(far, far + [0.0, 0.0, 0.5]).enforceContacts(substeps=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            krig.morph(deck)
        return krig, [str(w.message) for w in caught]

    krig, caught = morph(anchor=False)
    assert krig.contacts_unanchored == 4
    assert any("not held by a control point" in m for m in caught)
    krig, caught = morph(anchor=True)
    assert krig.contacts_unanchored == 0
    assert not any("not held by a control point" in m for m in caught)


def _flap_model() -> str:
    """A block (part 2, solid) with a flap (part 3, one shell) that shares one of the
    block's bottom corners and lies flat beside it, and a small sheet (part 1) under
    the flap, 1 below it, in one single-surface contact of every part."""
    nodes, hexes, _xyz = _hex_grid(1, (1, 1, 1), (0, 0, 0), (2, 2, 2))
    corner = 1 + (1 * 2 + 0) * 2 + 0                     # (2, 0, 0)
    extra = [(101, (10.0, 0.0, 0.0)), (102, (10.0, -8.0, 0.0)), (103, (2.0, -8.0, 0.0)),
             (201, (2.5, -1.5, -1.0)), (202, (3.5, -1.5, -1.0)),
             (203, (3.5, -0.5, -1.0)), (204, (2.5, -0.5, -1.0))]
    nodes += [_f8i(n) + "".join(_f16f(v) for v in xyz) for n, xyz in extra]
    solids = [_f8i(1) + _f8i(2) + "".join(_f8i(v) for v in hexes[0])]
    shells = [_f8i(11) + _f8i(3) + "".join(_f8i(v) for v in (corner, 101, 102, 103)),
              _f8i(12) + _f8i(1) + "".join(_f8i(v) for v in (201, 202, 203, 204))]
    return "\n".join(
        ["*KEYWORD", "*NODE", *nodes, "*ELEMENT_SOLID", *solids, "*ELEMENT_SHELL", *shells,
         "*SECTION_SOLID", _f10i(1) + _f10i(1),
         "*SECTION_SHELL", _f10i(2) + _f10i(2), f"{0.1:10.3f}" * 4,
         "*PART", "sheet", _f10i(1) + _f10i(2), "*PART", "block", _f10i(2) + _f10i(1),
         "*PART", "flap", _f10i(3) + _f10i(2),
         "*CONTACT_AUTOMATIC_SINGLE_SURFACE", "", "", "*END", ""])


def _flap_run(keep_partly: bool = True):
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_flap_model())
    far = np.array([[x, y, z] for x in (-5, 15) for y in (-12, 6) for z in (-6, 7)], float)
    krig = (KrigingInterpolator(deck).add_part(2)
            .addControlPoints(far, far + [0.0, 0.0, -3.0]).enforceContacts(substeps=10))
    if not keep_partly:
        build = krig._build_contact_surfaces

        def kriged_facets_only():
            pairs = build()
            krig._contact_back = [(ids, surf) for ids, surf in krig._contact_back
                                  if np.isin(surf.tri_nids, krig.graph.part_mesh([2])[1])
                                  .all()]
            return pairs

        krig._build_contact_surfaces = kriged_facets_only
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # (the loose shared corner)
        krig.morph(deck)
    return krig, deck


def _flap_clearance(deck) -> float:
    """How far the flap (its two triangles) stands above the sheet's nodes, least."""
    g = deck.graph
    corner = g.node_coordinates(5)
    a, b, c = (np.asarray(g.node_coordinates(n)) for n in (101, 102, 103))
    least = np.inf
    for n in (201, 202, 203, 204):
        y = np.asarray(g.node_coordinates(n))
        for p, q, r in ((corner, a, b), (corner, b, c)):
            m = np.array([[q[0] - p[0], r[0] - p[0]], [q[1] - p[1], r[1] - p[1]]])
            u, v = np.linalg.solve(m, y[:2] - p[:2])
            if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
                least = min(least, p[2] + u * (q[2] - p[2]) + v * (r[2] - p[2]) - y[2])
    return float(least)


def test_a_facet_the_kriged_parts_move_in_part_is_held_off_partner_nodes() -> None:
    """The flap shares a loose corner with the block: the block goes down by 3 and
    takes that corner with it, and the flap came down through the sheet under it
    -- its facet was neither a fixed master nor a kriged one, and once through,
    nothing reads as a penetration. It is held off the sheet now, at the gap the
    shell thicknesses ask (0.1), its fixed corners staying put."""
    krig, deck = _flap_run()
    assert krig.contacts_unanchored == 1
    assert krig.contacts_change is not None and krig.contacts_change.ok
    assert _flap_clearance(deck) > 0.1 - 1e-3
    g = deck.graph
    for n, xyz in ((101, (10, 0, 0)), (102, (10, -8, 0)), (103, (2, -8, 0))):
        assert np.allclose(g.node_coordinates(n), xyz)       # the flap's fixed corners
    assert g.node_coordinates(4)[2] < 1.0                    # the block went down


def test_without_the_partly_moved_facets_the_flap_goes_through_the_sheet() -> None:
    _krig, deck = _flap_run(keep_partly=False)
    assert _flap_clearance(deck) < -1.0


def _ridge_plate(seed: int = 1):
    """A coarse plate pressed down 2.5 onto a master with a sharp ridge and slid
    sideways: edges of the plate come to span the ridge, both their ends outside it.
    Returns ``(deck text, drivers before, drivers after)``."""
    rng = np.random.default_rng(seed)
    lines = ["*KEYWORD", "*NODE"]
    xs = np.linspace(0, 4, 9)
    for j, y in enumerate(xs):
        for i, x in enumerate(xs):
            lines.append(_f8i(1 + j * 9 + i) + _f16f(x) + _f16f(y) + _f16f(1.2))
    xm = np.linspace(-1.5, 5.5, 15)
    ridge = 1.5
    for j, y in enumerate(xm):
        for i, x in enumerate(xm):
            z = 0.28 * max(0.0, 1 - abs(x - ridge)) + 0.1 * np.sin(1.1 * x) * np.sin(0.9 * y)
            lines.append(_f8i(10001 + j * 15 + i) + _f16f(x) + _f16f(y) + _f16f(round(z, 6)))
    lines.append("*ELEMENT_SHELL")
    for j in range(8):
        for i in range(8):
            n = 1 + j * 9 + i
            lines.append("".join(_f8i(v) for v in (1 + j * 8 + i, 5, n, n + 1, n + 10, n + 9)))
    for j in range(14):
        for i in range(14):
            n = 10001 + j * 15 + i
            lines.append("".join(_f8i(v) for v in (50001 + j * 14 + i, 4, n, n + 1, n + 16,
                                                   n + 15)))
    lines += ["*SECTION_SHELL", _f10i(1) + _f10i(2),
              "*PART", "slave", _f10i(5) + _f10i(1),
              "*PART", "master", _f10i(4) + _f10i(1),
              "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
              _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""]
    drivers = np.array([[-2, -2, 1.2], [6, -2, 1.2], [6, 6, 1.2], [-2, 6, 1.2],
                        [2, -2, 1.2], [2, 6, 1.2]], float)
    move = np.zeros_like(drivers)
    move[:, 2] = -rng.uniform(1.5, 3.0, len(drivers))
    move[:, 0] = 0.6
    return "\n".join(lines), drivers, drivers + move


def test_the_checker_says_what_the_enforcement_does_not_see() -> None:
    """Over a sharp ridge the plate's nodes are held outside, but an edge between
    two of them cuts through the ridge: the enforcement's own count, which tests
    nodes, misses it; the checker's verdict (``contacts_change``) has it, and so
    does the warning. The input deck of :meth:`run` is left as it was."""
    from HBMToolbox.DynaParser import read_string

    text, d0, d1 = _ridge_plate()
    deck = read_string(text)
    before = deck.geometry.node_coordinate_table()[1].copy()
    krig = (KrigingInterpolator(deck).add_part(5).addControlPoints(d0, d1)
            .enforceContacts(substeps=10, offset=0.05))
    with pytest.warns(UserWarning, match="new crossed edge"):
        krig.run()
    change = krig.contacts_change
    assert change.crossed and not change.ok
    assert all(max(x.edge) < 10000 or max(x.facet) < 10000 for x in change.crossed)
    assert np.array_equal(deck.geometry.node_coordinate_table()[1], before)


def test_the_check_can_be_left_out() -> None:
    from HBMToolbox.DynaParser import read_string

    text, d0, d1 = _ridge_plate()
    krig = (KrigingInterpolator(read_string(text)).add_part(5).addControlPoints(d0, d1)
            .enforceContacts(substeps=10, offset=0.05, check=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        krig.run()
    assert krig.contacts_change is None


def test_the_check_runs_on_the_deck_morphed_in_place() -> None:
    """:meth:`morph` measures in the deck it moves; a touch within ``tol`` of the
    surface (the plate resting on the master) is not a finding."""
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_contact_model())
    krig = (KrigingInterpolator(deck).add_part(5)
            .addControlPoints(_DRIVERS_INIT, _DRIVERS_CUR).enforceContacts(substeps=12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        krig.morph(deck)
    assert krig.contacts_change is not None and krig.contacts_change.ok
    assert krig.contacts_change.after == (0, 0)
