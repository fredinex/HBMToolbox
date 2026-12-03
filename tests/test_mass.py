"""HBMToolbox.Tools.MassProperties -- mass, CoG and inertia over a deck."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, read_string
from HBMToolbox.Tools import BodyMass, MassProperties

# A unit cube (nodes 1..8) with density-2 elastic material on part 1.
_CUBE = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             0.0             0.0             1.0
       6             1.0             0.0             1.0
       7             1.0             1.0             1.0
       8             0.0             1.0             1.0
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*PART
p
         1         1         1
*SECTION_SOLID
         1         1
*MAT_ELASTIC
         1       2.0  200000.0       0.3
"""


def _cube_deck(tail: str = "") -> Deck:
    return read_string(_CUBE + tail + "*END\n")


def test_solid_mass_cog() -> None:
    r = MassProperties(_cube_deck()).run()
    assert r.complete and r.ok
    assert np.isclose(r.total.mass, 2.0)                 # rho 2 * volume 1
    assert np.allclose(r.total.cog, [0.5, 0.5, 0.5])
    assert set(r.parts) == {1}
    # a solid cube of mass m and edge a: m a^2 / 6 about every axis
    assert np.allclose(r.total.inertia, np.eye(3) * 2.0 / 6.0)


def test_shell_mass_uses_section_thickness_and_marea() -> None:
    deck = Deck()
    deck.add_nodes({1: [0, 0, 0], 2: [2, 0, 0], 3: [2, 1, 0], 4: [0, 1, 0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 4])
    p = deck.add_part(1)
    p["secid"], p["mid"] = 1, 1
    s = deck.add_shell_section(1)
    for i in range(1, 5):
        s[f"t{i}"] = 0.5
    s["marea"] = 1.0                                     # non-structural mass / area
    m = deck.add_material_elastic(1)
    m["ro"], m["e"], m["pr"] = 3.0, 2e5, 0.3
    r = MassProperties(deck).run()
    # area 2 * (rho 3 * t 0.5 + marea 1.0) = 2 * 2.5 = 5.0
    assert np.isclose(r.total.mass, 5.0)
    assert np.allclose(r.total.cog, [1.0, 0.5, 0.0])


def test_beam_mass_from_section_area() -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             3.0             0.0             0.0\n"
        "*ELEMENT_BEAM\n       1       1       1       2\n"
        "*PART\np\n         1         1         1\n"
        "*SECTION_BEAM\n         1         2\n         2.0\n"           # elform 2, A=2
        "*MAT_ELASTIC\n         1       5.0  200000.0       0.3\n*END\n")
    r = MassProperties(deck).run()
    assert np.isclose(r.total.mass, 30.0)                # L 3 * A 2 * rho 5
    assert np.allclose(r.total.cog, [1.5, 0.0, 0.0])


def test_point_mass_shifts_cog_and_gives_inertia() -> None:
    # mass 2 at cube centroid (0.5^3) + point mass 8 at node 7 (1,1,1)
    deck = _cube_deck("*ELEMENT_MASS\n       1       7             8.0       1\n")
    r = MassProperties(deck).run()
    assert np.isclose(r.total.mass, 10.0)
    assert np.allclose(r.total.cog, [0.9, 0.9, 0.9])
    # the two masses about their common CoG give [0, 1.2, 1.2]; the cube adds
    # its own 1/3 about every axis
    assert np.allclose(np.sort(r.total.principal_moments),
                       np.array([0.0, 1.2, 1.2]) + 1.0 / 3.0)


def test_element_mass_node_set_shares_over_nodes() -> None:
    # total mass 6 shared over the 3 listed nodes: 2 each
    deck = _cube_deck(
        "*ELEMENT_MASS_NODE_SET\n       1       9             6.0       1\n"
        "*SET_NODE\n         9\n       1       2       3\n")
    r = MassProperties(deck).run()
    assert np.isclose(r.total.mass, 8.0)                 # cube 2 + set 6
    # set CoG = mean of nodes 1,2,3 = (2/3, 1/3, 0)
    node_cog = np.array([2 / 3, 1 / 3, 0.0])
    expected = (2.0 * np.array([0.5, 0.5, 0.5]) + 6.0 * node_cog) / 8.0
    assert np.allclose(r.total.cog, expected)


def test_element_mass_part_addmass_and_finmass() -> None:
    add = MassProperties(_cube_deck(
        "*ELEMENT_MASS_PART\n       1             3.0\n")).run()
    assert np.isclose(add.total.mass, 5.0)               # 2 structural + 3 added
    assert np.allclose(add.total.cog, [0.5, 0.5, 0.5])   # CoG unmoved

    fin = MassProperties(_cube_deck(
        "*ELEMENT_MASS_PART\n       1                             10.0\n")).run()
    assert np.isclose(fin.total.mass, 10.0)              # FINMASS target


def test_parts_filter_scopes_the_total() -> None:
    deck = Deck()
    deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 4])           # part 1
    deck.add_element_shell(2, 2, [1, 2, 3, 4])           # part 2 (same plate)
    for pid in (1, 2):
        p = deck.add_part(pid)
        p["secid"], p["mid"] = 1, 1
    s = deck.add_shell_section(1)
    for i in range(1, 5):
        s[f"t{i}"] = 1.0
    m = deck.add_material_elastic(1)
    m["ro"], m["e"], m["pr"] = 1.0, 2e5, 0.3
    whole = MassProperties(deck).run()
    assert np.isclose(whole.total.mass, 2.0) and set(whole.parts) == {1, 2}
    just_one = MassProperties(deck, parts=[1]).run()
    assert np.isclose(just_one.total.mass, 1.0) and set(just_one.parts) == {1}


def test_undefined_node_is_skipped_not_dropped() -> None:
    deck = _cube_deck(
        "*ELEMENT_SOLID\n       2       1     100     101     102     103"
        "     104     105     106     107\n")     # nodes 100.. do not exist
    r = MassProperties(deck).run()
    assert np.isclose(r.total.mass, 2.0)                 # only the real cube counted
    assert not r.complete
    assert any("undefined node" in str(s) for s in r.skipped)


def test_missing_density_is_reported() -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
        "*PART\np\n         1         1         1\n"
        "*SECTION_SHELL\n         1         2       0.0         3\n"
        "       1.0       1.0       1.0       1.0\n*END\n")   # no *MAT -> no density
    r = MassProperties(deck).run()
    assert np.isclose(r.total.mass, 0.0) and not r.complete
    assert any("no density" in str(s) for s in r.skipped)


def test_body_inertia_about_a_point_parallel_axis() -> None:
    body = BodyMass(mass=4.0, cog=np.zeros(3), inertia=np.diag([1.0, 2.0, 3.0]))
    # a mass 4 at origin, inertia about (1,0,0): I += m*(|r|^2 I - r r^T)
    about = body.inertia_about([1.0, 0.0, 0.0])
    assert np.isclose(about[0, 0], 1.0)                  # no change along the shift axis
    assert np.isclose(about[1, 1], 2.0 + 4.0)            # + m*d^2
    assert np.isclose(about[2, 2], 3.0 + 4.0)


def test_tetra_solid_centroid_is_distinct_node_mean() -> None:
    # a tet stored as a collapsed hex (n4 repeated); centroid = mean of 4 corners
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             0.0             1.0             0.0\n"
        "       4             0.0             0.0             1.0\n"
        "*ELEMENT_SOLID\n       1       1       1       2       3       4"
        "       4       4       4       4\n"
        "*PART\np\n         1         1         1\n"
        "*SECTION_SOLID\n         1        10\n"
        "*MAT_ELASTIC\n         1       6.0  200000.0       0.3\n*END\n")
    r = MassProperties(deck).run()
    # tet volume 1/6, rho 6 -> mass 1.0; centroid = (0.25,0.25,0.25)
    assert np.isclose(r.total.mass, 1.0)
    assert np.allclose(r.total.cog, [0.25, 0.25, 0.25])


def test_a_node_set_with_an_undefined_node_reports_the_missing_share() -> None:
    # The mass is shared over every node the set names, so a node the deck does
    # not define takes its share out of the total. That is a report about the
    # deck, not a lighter model: what must never happen is the total coming up
    # short with the report still calling itself complete.
    deck = _cube_deck(
        "*ELEMENT_MASS_NODE_SET\n       1       9             6.0       1\n"
        "*SET_NODE\n         9\n       1       2      99\n")
    r = MassProperties(deck).run()
    assert not r.complete
    skip = next(s for s in r.skipped if "set 9" in s.what)
    assert "1 of 3 nodes undefined" in skip.why
    # 2 of 3 shares placed: cube 2 + 2*(6/3) = 6
    assert np.isclose(r.total.mass, 6.0)


def test_a_node_set_whose_nodes_are_all_undefined_is_reported_too() -> None:
    # The set exists, so the "undefined node set" skip above does not fire; with
    # nothing placed at all this used to leave no trace whatsoever.
    deck = _cube_deck(
        "*ELEMENT_MASS_NODE_SET\n       1       9             6.0       1\n"
        "*SET_NODE\n         9\n        98      99\n")
    r = MassProperties(deck).run()
    assert not r.complete
    assert any("2 of 2 nodes undefined" in s.why for s in r.skipped)
    assert np.isclose(r.total.mass, 2.0)                 # the cube alone


# -- inertia within each element ----------------------------------------------

def test_a_skewed_hex_matches_a_fine_subdivision_of_itself() -> None:
    # A hex far from a cube -- a sheared frustum, top face half the size of the
    # bottom one and off to the side, every face planar: the exact per-element
    # integral must agree with the same volume cut into many small hexes (where
    # a point mass per element is close). A point mass at the node mean is not:
    # it misplaces the CoG by 0.08 and has no inertia at all.
    corners = np.array([[0, 0, 0], [4, 0, 0], [4, 2, 0], [0, 2, 0],
                        [2, 0.5, 2], [4, 0.5, 2], [4, 1.5, 2], [2, 1.5, 2]], float)

    def trilinear(u, v, w):
        n = [(1-u)*(1-v)*(1-w), u*(1-v)*(1-w), u*v*(1-w), (1-u)*v*(1-w),
             (1-u)*(1-v)*w, u*(1-v)*w, u*v*w, (1-u)*v*w]
        return sum(ni * c for ni, c in zip(n, corners, strict=True))

    def deck_of(k: int) -> Deck:
        deck = Deck()
        grid = np.linspace(0.0, 1.0, k + 1)
        nid = {}
        for i, u in enumerate(grid):
            for j, v in enumerate(grid):
                for m, w in enumerate(grid):
                    nid[i, j, m] = len(nid) + 1
                    deck.add_nodes({nid[i, j, m]: trilinear(u, v, w).tolist()})
        eid = 0
        for i in range(k):
            for j in range(k):
                for m in range(k):
                    eid += 1
                    deck.add_element_solid(eid, 1, [
                        nid[i, j, m], nid[i+1, j, m], nid[i+1, j+1, m], nid[i, j+1, m],
                        nid[i, j, m+1], nid[i+1, j, m+1], nid[i+1, j+1, m+1],
                        nid[i, j+1, m+1]])
        p = deck.add_part(1)
        p["secid"], p["mid"] = 1, 1
        mat = deck.add_material_elastic(1)
        mat["ro"], mat["e"], mat["pr"] = 1.0, 2e5, 0.3
        return deck

    one = MassProperties(deck_of(1)).run().total
    fine = MassProperties(deck_of(24)).run().total
    assert np.isclose(one.mass, fine.mass, rtol=1e-6)
    assert np.allclose(one.cog, fine.cog, atol=1e-4)
    assert np.allclose(one.inertia, fine.inertia, rtol=2e-3)
    assert not np.allclose(one.cog, corners.mean(0), atol=0.05)


def test_a_shell_adds_its_membrane_spin_and_its_thickness() -> None:
    deck = Deck()
    deck.add_nodes({1: [0, 0, 0], 2: [2, 0, 0], 3: [2, 1, 0], 4: [0, 1, 0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 4])
    p = deck.add_part(1)
    p["secid"], p["mid"] = 1, 1
    s = deck.add_shell_section(1)
    for i in range(1, 5):
        s[f"t{i}"] = 0.3
    m = deck.add_material_elastic(1)
    m["ro"], m["e"], m["pr"] = 1.0, 2e5, 0.3
    body = MassProperties(deck).run().total
    mass = 2.0 * 0.3
    # a 2 x 1 x 0.3 plate: m (b^2 + c^2) / 12 about each axis
    expected = mass / 12.0 * np.array([1.0 + 0.09, 4.0 + 0.09, 4.0 + 1.0])
    assert np.allclose(np.diag(body.inertia), expected)


def test_a_beam_is_a_rod_about_its_centre() -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             3.0             0.0             0.0\n"
        "*ELEMENT_BEAM\n       1       1       1       2\n"
        "*PART\np\n         1         1         1\n"
        "*SECTION_BEAM\n         1         2\n         2.0\n"
        "*MAT_ELASTIC\n         1       5.0  200000.0       0.3\n*END\n")
    body = MassProperties(deck).run().total
    assert np.allclose(np.diag(body.inertia), [0.0, 30.0 * 9 / 12, 30.0 * 9 / 12])


# -- *ELEMENT_INERTIA -------------------------------------------------------

def _inertia_card(eid, nid, csid, tensor, mass, offset=None) -> str:
    name = "*ELEMENT_INERTIA_OFFSET" if offset else "*ELEMENT_INERTIA"
    out = f"{name}\n{eid:8d}{nid:8d}{csid:8d}\n"
    out += "".join(f"{v:10.4f}" for v in (*tensor, mass)) + "\n"
    if offset:
        out += "".join(f"{v:10.4f}" for v in offset) + "\n"
    return out


def test_element_inertia_adds_its_mass_and_tensor_to_the_total() -> None:
    deck = _cube_deck(_inertia_card(50, 7, 0, (1.0, 0.1, 0.0, 2.0, 0.0, 3.0), 2.0))
    r = MassProperties(deck).run()
    assert r.complete
    assert np.isclose(r.total.mass, 4.0)                 # cube 2 + inertia 2
    assert np.allclose(r.total.cog, [0.75, 0.75, 0.75])  # half way to node 7
    assert set(r.parts) == {1}                           # it belongs to no part
    assert np.isclose(r.discrete.mass, 2.0)
    assert np.allclose(r.discrete.inertia,
                       [[1.0, 0.1, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 3.0]])
    cube = r.parts[1]
    about = (cube.inertia_about(r.total.cog)
             + r.discrete.inertia_about(r.total.cog))
    assert np.allclose(r.total.inertia, about)


def test_element_inertia_offset_moves_the_mass_off_its_node() -> None:
    deck = _cube_deck(_inertia_card(50, 1, 0, (0.0,) * 6, 2.0, offset=(0.0, 0.0, -1.0)))
    r = MassProperties(deck).run()
    assert np.allclose(r.discrete.cog, [0.0, 0.0, -1.0])


def test_element_inertia_in_a_local_system_holds_principal_moments() -> None:
    # local X along global Y: principal (1, 2, 3) becomes global diag (2, 1, 3);
    # the off-diagonal fields are ignored under a CSID
    deck = _cube_deck(
        "*DEFINE_COORDINATE_SYSTEM\n"
        "         5       0.0       0.0       0.0       0.0       1.0       0.0\n"
        "      -1.0       0.0       0.0\n"
        + _inertia_card(50, 1, 5, (1.0, 9.0, 9.0, 2.0, 9.0, 3.0), 0.0))
    r = MassProperties(deck).run()
    assert r.complete
    assert np.allclose(r.discrete.inertia, np.diag([2.0, 1.0, 3.0]))
    assert np.isclose(r.total.mass, 2.0)                 # a massless inertia


def test_element_inertia_with_an_unresolved_system_is_reported() -> None:
    deck = _cube_deck(_inertia_card(50, 1, 77, (1.0, 0, 0, 1.0, 0, 1.0), 1.0))
    r = MassProperties(deck).run()
    assert not r.complete
    assert any("coordinate system 77" in s.why for s in r.skipped)
    assert np.isclose(r.total.mass, 2.0)


def test_a_parts_filter_leaves_element_inertia_out() -> None:
    deck = _cube_deck(_inertia_card(50, 7, 0, (1.0, 0, 0, 1.0, 0, 1.0), 2.0))
    r = MassProperties(deck, parts=[1]).run()
    assert np.isclose(r.total.mass, 2.0) and r.discrete is None


def _thickness_deck(n4: int, thic: str, misc: str = "") -> Deck:
    """One shell on area 2 (a quad, or a triangle of area 1 when ``n4`` repeats N3),
    density 1, section thickness 1.5 -- ``misc`` a THKSCL for the _MISC card."""
    return read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        f"*ELEMENT_SHELL_THICKNESS\n       1       1       1       2       3{n4:8d}\n{thic}\n"
        f"*SECTION_SHELL{'_MISC' if misc else ''}\n         1         2       0.0         3\n"
        f"       1.5       1.5       1.5       1.5\n{misc}"
        "*PART\np\n         1         1         1\n"
        "*MAT_ELASTIC\n         1       1.0  200000.0       0.3\n*END\n")


def test_a_zero_element_thickness_is_the_sections_and_thkscl_scales_the_rest() -> None:
    row = "             3.0             3.0             3.0             0.0             0.0"
    # (3 + 3 + 3 + 1.5) / 4 = 2.625 on area 2
    assert np.isclose(MassProperties(_thickness_deck(4, row)).run().total.mass, 5.25)
    # THKSCL 2: (6 + 6 + 6 + 3) / 4 = 5.25 on area 2
    assert np.isclose(MassProperties(_thickness_deck(4, row, "       2.0\n")).run().total.mass,
                      10.5)


def test_a_triangles_fourth_thickness_is_not_one() -> None:
    row = "             3.0             3.0             3.0             0.0             0.0"
    # nodes 1-2-3, area 1, thickness 3 -- not (3 + 3 + 3 + 1.5) / 4
    assert np.isclose(MassProperties(_thickness_deck(3, row)).run().total.mass, 3.0)


# -- *NODE_THICKNESS ---------------------------------------------------------

def _node_thickness_deck(shell: str, extra: str, section_thk: float = 1.5) -> Deck:
    """A 2 x 1 quad on nodes 1-4 (plus node 5 at x=4 for generate rows), density 1."""
    return read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        f"{shell}"
        f"*SECTION_SHELL\n         1         2       0.0         3\n"
        f"{section_thk:10.3f}{section_thk:10.3f}{section_thk:10.3f}{section_thk:10.3f}\n"
        "*PART\np\n         1         1         1\n"
        "*MAT_ELASTIC\n         1       1.0  200000.0       0.3\n"
        f"{extra}*END\n")


_QUAD = "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
_TRI = "*ELEMENT_SHELL\n       1       1       1       2       3       3\n"
_ROW3 = "             3.0             3.0             3.0             0.0             0.0"


def _mass(deck: Deck) -> float:
    return MassProperties(deck).run().total.mass


def test_node_thickness_on_one_node_of_a_section_quad() -> None:
    # (4 + 1.5 + 1.5 + 1.5) / 4 = 2.125 on area 2
    deck = _node_thickness_deck(_QUAD, "*NODE_THICKNESS\n         1       4.0\n")
    assert np.isclose(_mass(deck), 4.25)


def test_node_thickness_on_every_node_replaces_the_section() -> None:
    rows = "".join(f"{n:10d}       4.0\n" for n in (1, 2, 3, 4))
    deck = _node_thickness_deck(_QUAD, "*NODE_THICKNESS\n" + rows)
    assert np.isclose(_mass(deck), 8.0)


def test_node_thickness_over_an_element_thickness_row() -> None:
    shell = ("*ELEMENT_SHELL_THICKNESS\n       1       1       1       2       3       4\n"
             + _ROW3 + "\n")
    # THIC (3, 3, 3, section 1.5), node 1 -> 4: (4 + 3 + 3 + 1.5) / 4 = 2.875
    deck = _node_thickness_deck(shell, "*NODE_THICKNESS\n         1       4.0\n")
    assert np.isclose(_mass(deck), 5.75)
    # an override at the node with the zero slot replaces the section's value
    deck = _node_thickness_deck(shell, "*NODE_THICKNESS\n         4       4.0\n")
    assert np.isclose(_mass(deck), 2 * (3 + 3 + 3 + 4) / 4)


def test_node_thickness_on_a_triangle_ignores_its_fourth_corner() -> None:
    # nodes 1-2-3, area 1: (4 + 1.5 + 1.5) / 3
    deck = _node_thickness_deck(_TRI, "*NODE_THICKNESS\n         1       4.0\n")
    assert np.isclose(_mass(deck), 7.0 / 3.0)
    # node 4 is not on the triangle
    deck = _node_thickness_deck(_TRI, "*NODE_THICKNESS\n         4       9.0\n")
    assert np.isclose(_mass(deck), 1.5)


def test_node_thickness_set() -> None:
    extra = ("*SET_NODE_LIST\n       100\n         1         2\n"
             "*NODE_THICKNESS_SET\n       100       4.0\n")
    # (4 + 4 + 1.5 + 1.5) / 4 = 2.75 on area 2
    assert np.isclose(_mass(_node_thickness_deck(_QUAD, extra)), 5.5)


def test_node_thickness_generate_interpolates() -> None:
    # nodes 1 -> 4 step 1: 2 and 3 get 2 + 4 (n-1)/3 = 4.0/3+2, ... only 2, 3 matter
    extra = ("*NODE_THICKNESS_GENERATE\n         1       0.0         4         1\n"
             "*NODE_THICKNESS\n         1       2.0\n         4       5.0\n")
    t2, t3 = 3.0, 4.0
    assert np.isclose(_mass(_node_thickness_deck(_QUAD, extra)), 2 * (2 + t2 + t3 + 5) / 4)


def test_a_bad_generate_row_makes_a_note() -> None:
    deck = _node_thickness_deck(
        _QUAD, "*NODE_THICKNESS_GENERATE\n         2       0.0         4         1\n")
    report = MassProperties(deck).run()
    assert np.isclose(report.total.mass, 3.0)            # nothing applied
    assert len(report.notes) == 1 and "not applied" in report.notes[0]
    assert "note:" in report.summary()


def test_no_node_thickness_is_unchanged() -> None:
    report = MassProperties(_node_thickness_deck(_QUAD, "")).run()
    assert report.notes == [] and report.total.mass == 3.0


def test_node_thickness_scales_a_laminate_to_fit() -> None:
    shell = ("*ELEMENT_SHELL_COMPOSITE\n       1       1       1       2       3       4\n"
             "         1       0.5      45.0                   1       0.5     -45.0\n")
    # laminate 1.0 thick, density 1 -> areal mass 1 -> 2 on area 2
    assert np.isclose(_mass(_node_thickness_deck(shell, "")), 2.0)
    # node 1 -> 3: thickness (3 + 1 + 1 + 1) / 4 = 1.5, plies scaled by 1.5
    deck = _node_thickness_deck(shell, "*NODE_THICKNESS\n         1       3.0\n")
    assert np.isclose(_mass(deck), 3.0)


# -- seat belts, thick shells, element kinds that are not weighed -------------------
_BELT = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             3.0             0.0             0.0
       3             0.0             4.0             0.0
*ELEMENT_SEATBELT
       1       1       1       2
       2       2       1       3
*PART
belt
         1         1         1
*PART
belt2
         2         1         2
*SECTION_SHELL
         1
*MAT_SEATBELT
         1     0.002
*MAT_SEATBELT
         2
"""


def _belt(tail: str = "", **kw) -> MassProperties:
    return MassProperties(read_string(_BELT + tail + "*END\n"), **kw)


def test_a_seatbelt_weighs_mpul_times_its_length() -> None:
    r = _belt().run()
    # element 1: 0.002 * 3 on part 1; element 2 is on part 2, which has no MPUL
    assert np.isclose(r.total.mass, 0.006)
    assert np.allclose(r.total.cog, [1.5, 0.0, 0.0])
    # a rod of mass m and length L along x: m L^2 / 12 about y and z
    assert np.allclose(r.total.inertia, np.diag([0.0, 0.006 * 9 / 12, 0.006 * 9 / 12]))


def test_a_seatbelt_without_mpul_is_skipped() -> None:
    r = _belt().run()
    assert not r.complete
    assert [(s.what, s.why) for s in r.skipped] == [
        ("seatbelt element 2", "no mass per unit length")]


def test_a_seatbelt_honours_the_parts_filter() -> None:
    assert np.isclose(_belt(parts=[1]).run().total.mass, 0.006)
    r = _belt(parts=[2]).run()
    assert r.total.mass == 0.0 and len(r.skipped) == 1
    assert _belt(parts=[7]).run().complete


def test_a_seatbelt_on_an_undefined_node_is_skipped() -> None:
    deck = read_string(_BELT.replace("       1       1       1       2\n",
                                     "       1       1       1      99\n") + "*END\n")
    r = MassProperties(deck).run()
    assert ("seatbelt element 1", "undefined node") in [(s.what, s.why) for s in r.skipped]


def test_a_shell_belt_of_mat_seatbelt_has_no_density_and_is_skipped() -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
        "*PART\nbelt\n         1         1         1\n"
        "*SECTION_SHELL\n         1\n       0.5       0.5       0.5       0.5\n"
        "*MAT_SEATBELT_2D\n         1     0.002\n*END\n")
    r = MassProperties(deck).run()
    assert r.total.mass == 0.0
    assert [(s.what, s.why) for s in r.skipped] == [("shell element 1", "no density")]


def test_a_thick_shell_weighs_like_the_solid_of_the_same_brick() -> None:
    brick = _CUBE.split("*ELEMENT_SOLID")
    solid = MassProperties(read_string(_CUBE + "*END\n")).run()
    tshell = MassProperties(read_string(
        brick[0] + "*ELEMENT_TSHELL" + brick[1] + "*END\n")).run()
    assert tshell.complete and np.isclose(tshell.total.mass, 2.0)
    assert np.allclose(tshell.total.cog, solid.total.cog)
    assert np.allclose(tshell.total.inertia, solid.total.inertia)


def test_a_composite_thick_shell_weighs_the_proportional_mean_density() -> None:
    nodes = _CUBE.split("*ELEMENT_SOLID")[0]
    tail = ("*ELEMENT_TSHELL_COMPOSITE\n"
            "       1       1       1       2       3       4       5       6       7       8\n"
            "         1       0.5       0.0                   2       0.5       0.0\n"
            "*PART\np\n         1         1         1\n*SECTION_TSHELL\n         1\n"
            "*MAT_ELASTIC\n         1       2.0  200000.0       0.3\n"
            "*MAT_ELASTIC\n         2       4.0  200000.0       0.3\n*END\n")
    r = MassProperties(read_string(nodes + tail)).run()
    assert r.complete
    assert np.isclose(r.total.mass, 3.0)             # mean of rho 2 and 4, volume 1


def test_an_unweighed_element_kind_is_reported_discrete_elements_are_not() -> None:
    sph = "*ELEMENT_SPH\n       1       1  0.5\n"
    r = MassProperties(_cube_deck(sph)).run()
    assert np.isclose(r.total.mass, 2.0)
    assert [(s.what, s.why) for s in r.skipped] == [("*ELEMENT_SPH", "element kind not weighed")]
    massless = ("*ELEMENT_DISCRETE\n       1       1       1       2\n"
                "*ELEMENT_PLOTEL\n       2       1       2\n")
    assert MassProperties(_cube_deck(massless)).run().complete


# -- "&parameter" fields ---------------------------------------------------------
_PARAMS = {"t": "R", "scl": "R", "rho": "R", "thk": "R", "nid": "I", "area": "R", "neg": "R"}
_LITERALS = {"t": "0.5", "scl": "2.0", "rho": "3.0", "thk": "0.5", "nid": "1",
             "area": "2.0", "neg": "-4.0"}


def _parameter_deck(use: dict, drop: str = "") -> Deck:
    """Two shells (a section and an *ELEMENT_SHELL_THICKNESS one), a beam and a point
    mass, each number a ``&name`` (``use`` False -> the literal), ``drop`` undefined.

    Shells: area 2 x (rho 3 x thickness 0.5 x THKSCL 2) = 6 each; beam: L 3 x A 2 x
    rho 5 = 30; point mass: 4 (written ``-&neg``, ``neg`` = -4) -> 46 kg in all.
    """
    def tok(name: str, width: int = 10, neg: bool = False) -> str:
        if use[name]:
            return f"{('-' if neg else '') + '&' + name:>{width}}"
        return f"{'4.0' if neg else _LITERALS[name]:>{width}}"

    defs = [f"{typ}{name:<9}{_LITERALS[name]}\n" for name, typ in _PARAMS.items()
            if use[name] and name not in ("scl", "rho") and name != drop]
    exprs = []
    if use["scl"] and drop != "scl":
        exprs.append(f"R{'scl':<9}1.0+1.0\n")
    if use["rho"] and drop != "rho":
        exprs.append(f"R{'rho':<9}base*3.0\n")
        defs.append(f"R{'base':<9}1.0\n")
    return read_string(
        "*KEYWORD\n*PARAMETER\n" + "".join(defs) + "*PARAMETER_EXPRESSION\n" + "".join(exprs)
        + "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       5             0.0             0.0             5.0\n"
        "       6             3.0             0.0             5.0\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
        "*ELEMENT_SHELL_THICKNESS\n       2       2       1       2       3       4\n"
        + (tok("thk", 16) * 4) + "\n"
        "*ELEMENT_BEAM\n       3       3       5       6\n"
        "*ELEMENT_MASS\n" + f"       4{tok('nid', 8)}{tok('neg', 16, neg=True)}       1\n"
        "*PART\np1\n         1         1         1\n"
        "*PART\np2\n         2         1         1\n"
        "*PART\np3\n         3         2         2\n"
        "*SECTION_SHELL_MISC\n         1         2       0.0         3\n"
        + tok("t") * 4 + "\n" + tok("scl") + "\n"
        + f"*SECTION_BEAM\n         2         2\n{tok('area')}\n"
        "*MAT_ELASTIC\n" + f"         1{tok('rho')}  200000.0       0.3\n"
        "*MAT_ELASTIC\n         2       5.0  200000.0       0.3\n*END\n")


def test_parameters_weigh_like_the_same_deck_with_literals() -> None:
    from HBMToolbox.DynaParser.core.field import ParameterRef
    refs = _parameter_deck(dict.fromkeys(_PARAMS, True))
    kws = {type(k).__name__: k for k in refs.keywords}
    # the setup really does hand the weigher references, in every kind of place
    assert isinstance(kws["SectionShellKeyword"].get("t1"), ParameterRef)
    assert isinstance(kws["SectionShellKeyword"].get("thkscl"), ParameterRef)
    assert isinstance(kws["SectionBeamKeyword"].get("a"), ParameterRef)
    material = next(k for k in refs.keywords if k.name.startswith("*MAT_"))
    assert isinstance(material.get("ro"), ParameterRef)
    thick = next(k for k in refs.keywords if getattr(k, "thickness", None) is not None)
    assert thick.thickness.column("thic1").dtype == object
    mass = kws["ElementMassKeyword"].table.column("mass")
    assert mass.dtype == object and mass[0].sign < 0
    assert np.isclose(
        MassProperties(_parameter_deck(dict.fromkeys(_PARAMS, False))).run().total.mass, 46.0)
    r = MassProperties(refs).run()
    assert r.complete and not r.notes
    assert np.isclose(r.total.mass, 46.0)


@pytest.mark.parametrize(("drop", "mass", "skipped"), [
    ("rho", 34.0, 2), ("t", 34.0, 2), ("thk", 40.0, 1), ("area", 16.0, 1), ("neg", 42.0, 1),
    ("nid", 42.0, 1), ("scl", 34.0, 2)])
def test_an_undefined_parameter_leaves_its_elements_unmeasured(drop, mass, skipped) -> None:
    r = MassProperties(_parameter_deck(dict.fromkeys(_PARAMS, True), drop)).run()
    assert not r.complete
    assert len(r.skipped) == skipped
    assert np.isclose(r.total.mass, mass)
    assert len([n for n in r.notes if f"&{drop} " in n]) == 1


def _straight_tet10_deck():
    """A unit tet as a ten-node element, mid nodes on the edge midpoints, rho 1000."""
    pts = [np.array(p, float) for p in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]]
    mids = [0.5 * (pts[a] + pts[b]) for a, b in [(0, 1), (1, 2), (2, 0), (1, 3), (2, 3),
                                                  (0, 3)]]
    nodes = "".join(f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n"
                    for i, (x, y, z) in enumerate(pts + mids, 1))
    return read_string(
        "*KEYWORD\n*NODE\n" + nodes + "*ELEMENT_SOLID (ten nodes format)\n"
        f"{1:8d}{1:8d}\n" + "".join(f"{c:8d}" for c in range(1, 11)) + "\n"
        "*PART\np\n         1         1         1\n*SECTION_SOLID\n         1        16\n"
        "*MAT_ELASTIC\n         1    1000.0       1.0       0.3\n*END\n")


def test_a_ten_node_tet_is_weighed_on_its_corners() -> None:
    """Cut to eight ids it was a hexahedron, 104.2 instead of 166.7 (37.5% light)."""
    deck = _straight_tet10_deck()
    total = MassProperties(deck).run().total
    assert total.mass == pytest.approx(1000.0 / 6.0)
    assert total.mass == pytest.approx(deck.geometry.part_mass(1))
    assert np.allclose(total.cog, [0.25, 0.25, 0.25])


def test_a_tet_in_closed_form_is_the_collapsed_hex_integration() -> None:
    """The closed form a tet is weighed with is what integrating it face by
    face as a collapsed hex gives: volume, centroid and spread, either
    orientation."""
    rng = np.random.default_rng(3)
    p = rng.normal(size=(200, 4, 3))
    p[:100] = p[:100, [0, 2, 1, 3]]                      # inverted ones too
    q = np.ascontiguousarray(p.transpose(1, 2, 0))         # (4, 3, M)
    hex_q = np.concatenate([q, np.repeat(q[3:4], 4, axis=0)])
    ids = np.tile(np.array([1, 2, 3, 4, 4, 4, 4, 4])[:, None], (1, 200))
    for fast, slow in zip(MassProperties._tet_moments(q),
                          MassProperties._hex_moments(hex_q, ids), strict=True):
        np.testing.assert_allclose(fast, slow, atol=1e-12)


def test_tets_hexes_and_wedges_mixed_in_one_block_each_weigh_as_alone() -> None:
    """A block of tets, a hex and a wedge in two parts, interleaved: the
    tets' fast path and the rest's must land on their own rows and parts."""
    nodes = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
             (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
             (3, 0, 0), (4, 0, 0), (3, 1, 0), (3, 0, 1)]
    lines = ["*KEYWORD", "*NODE"] + [
        f"{n:8d}{x:16.1f}{y:16.1f}{z:16.1f}" for n, (x, y, z) in enumerate(nodes, 1)]

    def solid(eid, pid, conn):
        return f"{eid:8d}{pid:8d}" + "".join(f"{c:8d}" for c in conn)

    lines += ["*ELEMENT_SOLID",
              solid(1, 2, [9, 10, 11, 12, 12, 12, 12, 12]),           # tet, part 2
              solid(2, 1, [1, 2, 3, 4, 5, 6, 7, 8]),                  # hex, part 1
              solid(3, 2, [9, 11, 10, 12, 12, 12, 12, 12]),           # same tet, turned
              solid(4, 1, [1, 2, 3, 3, 5, 6, 7, 7])]                  # wedge, part 1
    lines += ["*PART", "a", "         1         1         1",
              "*PART", "b", "         2         1         1",
              "*SECTION_SOLID", "         1         1",
              "*MAT_ELASTIC", "         1       6.0  200000.0       0.3", "*END"]
    r = MassProperties(read_string("\n".join(lines) + "\n")).run()
    assert r.complete
    # part 2: two tets of volume 1/6 at rho 6 -> mass 2, centroid the corners' mean
    assert np.isclose(r.parts[2].mass, 2.0)
    assert np.allclose(r.parts[2].cog, [3.25, 0.25, 0.25])
    # part 1: the unit cube (volume 1) and the half cube under the diagonal (1/2)
    assert np.isclose(r.parts[1].mass, 6.0 * 1.5)
    tet_alone = MassProperties(read_string("\n".join(
        lines[:lines.index("*ELEMENT_SOLID") + 2] + lines[-8:]) + "\n")).run()
    np.testing.assert_allclose(tet_alone.parts[2].inertia * 2, r.parts[2].inertia)
