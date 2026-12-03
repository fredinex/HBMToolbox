"""Geometry: transforms, element volume/area/centroid, part mass, stats."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser

_CUBE = (
    "*KEYWORD\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             0.0             0.0             1.0\n"
    "       6             1.0             0.0             1.0\n"
    "       7             1.0             1.0             1.0\n"
    "       8             0.0             1.0             1.0\n"
    "*ELEMENT_SOLID\n"
    "       1       1       1       2       3       4       5       6       7       8\n"
    "*ELEMENT_SHELL\n"
    "      10       2       1       2       3       4\n"
    "*END\n"
)


def test_solid_volume_hex_and_tet() -> None:
    g = DynaParser.read_string(_CUBE).geometry
    assert g.solid_volume(1) == pytest.approx(1.0)

    tet = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             0.0             1.0             0.0\n"
        "       4             0.0             0.0             1.0\n"
        "*ELEMENT_SOLID\n"
        "       1       1       1       2       3       4       4       4       4       4\n"
        "*END\n"
    ).geometry
    assert tet.solid_volume(1) == pytest.approx(1.0 / 6.0)


def test_solid_volumes_batch_matches_scalar() -> None:
    # vectorised solid_volumes must agree with per-element solid_volume, for a
    # mix of a hex and a (degenerate) tet, in the requested order.
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       5             0.0             0.0             1.0\n"
        "       6             1.0             0.0             1.0\n"
        "       7             1.0             1.0             1.0\n"
        "       8             0.0             1.0             1.0\n"
        "       9             2.0             0.0             0.0\n"
        "*ELEMENT_SOLID\n"
        "       1       1       1       2       3       4       5       6       7       8\n"
        "       2       1       1       2       4       9       9       9       9       9\n"
        "*END\n"
    )
    g = deck.geometry
    batch = g.solid_volumes([2, 1])
    assert batch[0] == pytest.approx(g.solid_volume(2))
    assert batch[1] == pytest.approx(g.solid_volume(1))
    assert g.solid_volumes([]).tolist() == []


def test_shell_area_and_centroid() -> None:
    g = DynaParser.read_string(_CUBE).geometry
    assert g.shell_area(10) == pytest.approx(1.0)
    assert g.element_centroid(10).tolist() == [0.5, 0.5, 0.0]


def test_translate_scale_rotate() -> None:
    deck = DynaParser.read_string(_CUBE)
    deck.geometry.translate([10.0, 0.0, 0.0], node_ids=[1])
    assert deck.graph.node_coordinates(1).tolist() == [10.0, 0.0, 0.0]

    deck = DynaParser.read_string(_CUBE)
    deck.geometry.scale(2.0)
    assert deck.graph.node_coordinates(3).tolist() == [2.0, 2.0, 0.0]

    deck = DynaParser.read_string(_CUBE)
    deck.geometry.rotate(angle=np.pi / 2, axis=[0, 0, 1], node_ids=[2])
    assert np.allclose(deck.graph.node_coordinates(2), [0.0, 1.0, 0.0])


def test_deck_level_transform_shorthands() -> None:
    """deck.translate/scale/rotate/transform delegate to deck.geometry."""
    deck = DynaParser.read_string(_CUBE)
    deck.translate([10.0, 0.0, 0.0], node_ids=[1])
    assert deck.graph.node_coordinates(1).tolist() == [10.0, 0.0, 0.0]

    deck = DynaParser.read_string(_CUBE)
    deck.scale(2.0)
    assert deck.graph.node_coordinates(3).tolist() == [2.0, 2.0, 0.0]

    deck = DynaParser.read_string(_CUBE)
    deck.rotate(angle=np.pi / 2, axis=[0, 0, 1], node_ids=[2])
    assert np.allclose(deck.graph.node_coordinates(2), [0.0, 1.0, 0.0])

    deck = DynaParser.read_string(_CUBE)
    deck.transform(np.diag([3.0, 1.0, 1.0, 1.0]))
    assert deck.graph.node_coordinates(2).tolist() == [3.0, 0.0, 0.0]


_MIRROR_MESH = """*KEYWORD
*NODE
       1             1.0             0.0             0.0
       2             2.0             0.0             0.0
       3             2.0             1.0             0.0
       4             1.0             1.0             0.0
       5             1.0             0.0             1.0
       6             2.0             0.0             1.0
       7             2.0             1.0             1.0
       8             1.0             1.0             1.0
*ELEMENT_SHELL
      10       1       1       2       3       4
      11       1       1       2       3
*ELEMENT_SOLID
     100       1       1       2       3       4       5       6       7       8
*END
"""


def test_mirror_reflects_nodes_and_flips_winding() -> None:
    deck = DynaParser.read_string(_MIRROR_MESH)
    shell = deck.filter("*ELEMENT_SHELL")[0]
    solid = deck.filter("*ELEMENT_SOLID")[0]

    deck.mirror("x", plane=0.0)                       # reflect across YZ plane

    assert deck.graph.node_coordinates(1).tolist() == [-1.0, 0.0, 0.0]
    # quad winding reversed (n2<->n4); tri reversed to [n1,n3,n2]
    assert shell.connectivity.tolist() == [[1, 4, 3, 2, 0, 0, 0, 0],
                                           [1, 3, 2, 0, 0, 0, 0, 0]]
    # hex face rings reversed
    assert solid.connectivity.tolist() == [[4, 3, 2, 1, 8, 7, 6, 5]]


def test_mirror_is_its_own_inverse() -> None:
    deck = DynaParser.read_string(_MIRROR_MESH)
    deck.mirror("y", plane=0.5)
    deck.mirror("y", plane=0.5)
    assert deck.write_string() == DynaParser.read_string(_MIRROR_MESH).write_string()


def test_set_node_coordinate() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             1.0             2.0             3.0\n"
        "       2             4.0             5.0             6.0\n*END\n")
    deck.set_node_coordinate(1, z=0.0)              # only z changes
    deck.set_node_coordinate(2, 9.0, 9.0, 9.0)      # all three
    assert deck.get_nodes()[1] == [1.0, 2.0, 0.0]
    assert deck.get_nodes()[2] == [9.0, 9.0, 9.0]
    with pytest.raises(KeyError):
        deck.set_node_coordinate(99, x=1.0)


def test_mirror_keep_original_duplicates_reflected_geometry() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             1.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "       4             1.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n      10       1       1       2       3       4\n*END\n")
    deck.mirror("x", plane=0.0, keep_original=True, id_offset=1000)

    nodes = deck.get_nodes()
    assert nodes[1] == [1.0, 0.0, 0.0]                 # original kept
    assert nodes[1001] == [-1.0, 0.0, 0.0]             # reflected duplicate (+offset)
    shell = deck.filter("*ELEMENT_SHELL")[0]
    assert shell.ids.tolist() == [10, 1010]
    assert shell.connectivity.tolist() == [[1, 2, 3, 4, 0, 0, 0, 0],
                                           [1001, 1004, 1003, 1002, 0, 0, 0, 0]]


def test_mirror_keep_original_shares_on_plane_nodes() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"   # on the plane
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n      10       1       1       2       3\n*END\n")
    deck.mirror("x", plane=0.0, keep_original=True, id_offset=1000)

    # node 1 is on x=0 -> shared (no 1001); only 2,3 get duplicated
    assert sorted(deck.get_nodes()) == [1, 2, 3, 1002, 1003]
    dup = deck.filter("*ELEMENT_SHELL")[0].connectivity.tolist()[1]
    assert dup == [1, 1003, 1002, 0, 0, 0, 0, 0]       # shares node 1, flipped


def test_mirror_partial_selection_only_flips_covered_elements() -> None:
    deck = DynaParser.read_string(_MIRROR_MESH)
    shell = deck.filter("*ELEMENT_SHELL")[0]
    # only the shell nodes (1..4) are reflected; the solid (needs 5..8) is not
    deck.mirror("x", node_ids=[1, 2, 3, 4])
    assert deck.graph.node_coordinates(1).tolist() == [-1.0, 0.0, 0.0]
    assert deck.graph.node_coordinates(5).tolist() == [1.0, 0.0, 1.0]   # untouched
    assert shell.connectivity.tolist()[0] == [1, 4, 3, 2, 0, 0, 0, 0]   # flipped
    # the solid is not fully covered by the selection, so its winding is untouched
    assert deck.filter("*ELEMENT_SOLID")[0].connectivity.tolist() == [
        [1, 2, 3, 4, 5, 6, 7, 8]]


def test_mirror_flips_canonical_triangle_form() -> None:
    # a triangle stored with the repeated-node convention n4 == n3 must flip to
    # [n1,n3,n2,n2] -- not [n1,n3,n2,n3], which LS-DYNA reads as a folded quad
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             1.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       3             2.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n      10       1       1       2       3       3\n*END\n")
    deck.mirror("x")
    tri = deck.filter("*ELEMENT_SHELL")[0].connectivity.tolist()[0]
    assert tri == [1, 3, 2, 2, 0, 0, 0, 0]


_THICK_MESH = (
    "*KEYWORD\n*NODE\n"
    "       1             1.0             0.0             0.0\n"
    "       2             2.0             0.0             0.0\n"
    "       3             2.0             1.0             0.0\n"
    "       4             1.0             1.0             0.0\n"
    "*ELEMENT_SHELL_THICKNESS\n"
    "      10       1       1       2       3       4\n"
    "             1.0             2.0             3.0             4.0             9.0\n"
    "      11       1       1       2       3       3\n"
    "             1.0             2.0             3.0             3.0             9.0\n"
    "*END\n")


def test_mirror_reorders_nodal_thickness_with_winding() -> None:
    # THICi stays with node ni: quad [t1,t4,t3,t2], triangle [t1,t3,t2,t2]
    deck = DynaParser.read_string(_THICK_MESH)
    deck.mirror("x")
    shell = deck.filter("*ELEMENT_SHELL")[0]
    assert shell.connectivity.tolist() == [[1, 4, 3, 2, 0, 0, 0, 0],
                                           [1, 3, 2, 2, 0, 0, 0, 0]]
    t = shell.thickness
    assert [t.column(f"thic{i}").tolist() for i in range(1, 5)] == [
        [1.0, 1.0], [4.0, 3.0], [3.0, 2.0], [2.0, 2.0]]
    assert t.column("beta").tolist() == [9.0, 9.0]      # angle copied as-is


def test_mirror_keep_original_flips_duplicate_thickness() -> None:
    deck = DynaParser.read_string(_THICK_MESH)
    deck.mirror("x", keep_original=True, id_offset=1000)
    shell = deck.filter("*ELEMENT_SHELL")[0]
    assert shell.ids.tolist() == [10, 11, 1010, 1011]
    t = shell.thickness
    # originals untouched, duplicates permuted with the flipped winding
    assert t.column("thic2").tolist() == [2.0, 2.0, 4.0, 3.0]
    assert t.column("thic4").tolist() == [4.0, 3.0, 2.0, 2.0]
    assert t.column("beta").tolist() == [9.0, 9.0, 9.0, 9.0]


def test_overlay_coordinates_by_id() -> None:
    deck = DynaParser.read_string(_CUBE)
    # only nodes present in the mapping (and the deck) are moved; 999 is ignored
    moved = deck.geometry.overlay({1: [5.0, 5.0, 5.0], 3: [7.0, 7.0, 7.0],
                                   999: [0.0, 0.0, 0.0]})
    assert moved == 2
    assert deck.graph.node_coordinates(1).tolist() == [5.0, 5.0, 5.0]
    assert deck.graph.node_coordinates(3).tolist() == [7.0, 7.0, 7.0]
    assert deck.graph.node_coordinates(2).tolist() == [1.0, 0.0, 0.0]   # untouched

    # node_ids restricts the update further
    deck = DynaParser.read_string(_CUBE)
    moved = deck.geometry.overlay({1: [5.0, 5.0, 5.0], 3: [7.0, 7.0, 7.0]},
                                  node_ids={3})
    assert moved == 1
    assert deck.graph.node_coordinates(1).tolist() == [0.0, 0.0, 0.0]   # excluded
    assert deck.graph.node_coordinates(3).tolist() == [7.0, 7.0, 7.0]


def test_overlay_array_form_and_table_roundtrip() -> None:
    # the vectorised array form: stamp one deck's coordinates onto another by id
    src = DynaParser.read_string(_CUBE)
    src.geometry.translate([0.0, 0.0, 10.0])           # a deformed source
    ids, xyz = src.geometry.node_coordinate_table()
    assert len(ids) == 8 and xyz.shape == (8, 3)

    dst = DynaParser.read_string(_CUBE)
    moved = dst.geometry.overlay(ids, xyz)
    assert moved == 8
    assert np.allclose(dst.geometry.node_coordinate_table()[1], xyz)
    # an id not in the destination is silently ignored
    dst = DynaParser.read_string(_CUBE)
    assert dst.geometry.overlay([2, 999], [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]) == 1
    assert dst.graph.node_coordinates(2).tolist() == [1.0, 1.0, 1.0]


def test_bounding_box_and_stats() -> None:
    g = DynaParser.read_string(_CUBE).geometry
    lo, hi = g.bounding_box()
    assert lo.tolist() == [0.0, 0.0, 0.0]
    assert hi.tolist() == [1.0, 1.0, 1.0]
    assert g.stats()["nodes"] == 8
    assert g.stats()["elements"] == 2


def test_part_mass_solid() -> None:
    deck = DynaParser.read_string(
        _CUBE.replace(
            "*END\n",
            "*PART\ncube\n         1         0         3\n"
            "*MAT_ELASTIC\n         3       2.0     100.0       0.3\n*END\n",
        )
    )
    # Cube volume 1.0 * density 2.0 = 2.0.
    assert deck.geometry.part_mass(1) == pytest.approx(2.0)


def test_coordinates_of_reads_a_subset_in_the_given_order() -> None:
    # the bulk read counterpart of overlay(): one vectorised lookup, ordered as asked
    deck = DynaParser.Deck()
    deck.add_nodes({1: [0.0, 0.0, 0.0], 2: [1.0, 0.0, 0.0], 3: [1.0, 1.0, 0.0]})
    xyz = deck.geometry.coordinates_of([3, 1])
    assert xyz.tolist() == [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
    # reachable from the graph too (what the Tools call sites hold)
    assert deck.graph.node_coordinates_of([2]).tolist() == [[1.0, 0.0, 0.0]]
    # ... and agrees with the per-node lookup it replaces
    assert xyz[0].tolist() == deck.graph.node_coordinates(3).tolist()


def test_coordinates_of_takes_a_repeated_id_from_its_first_row_in_deck_order() -> None:
    # Two *NODE blocks, unsorted, one id in both and one twice in a block, and
    # repeats among the ids asked: the answer of the model's ids sorted (stable)
    # and searched -- the first row in deck order -- however it is looked up.
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       5             5.0             0.0             0.0\n"
        "       2             2.0             0.0             0.0\n"
        "       2            -2.0             0.0             0.0\n"
        "*NODE\n"
        "       7             7.0             0.0             0.0\n"
        "       5            -5.0             0.0             0.0\n"
        "*END\n")
    xyz, found = deck.geometry.coordinates_of([7, 5, 2, 9, 5], missing="mask")
    assert found.tolist() == [True, True, True, False, True]
    assert xyz[found, 0].tolist() == [7.0, 5.0, 2.0, 5.0]


def test_coordinates_of_handles_unknown_ids() -> None:
    deck = DynaParser.Deck()
    deck.add_nodes({1: [0.0, 0.0, 0.0], 2: [1.0, 0.0, 0.0]})

    with pytest.raises(KeyError, match="99"):
        deck.geometry.coordinates_of([1, 99])

    xyz = deck.geometry.coordinates_of([1, 99], missing="nan")
    assert xyz[0].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(xyz[1]).all()

    xyz, found = deck.geometry.coordinates_of([1, 99], missing="mask")
    assert found.tolist() == [True, False]
    assert xyz[found].tolist() == [[0.0, 0.0, 0.0]]

    with pytest.raises(ValueError, match="missing must be"):
        deck.geometry.coordinates_of([1], missing="ignore")


def test_solid_volumes_rejects_a_dangling_node_reference() -> None:
    # The lookup was unchecked: an element naming an undefined node was given a
    # neighbouring node's coordinates and a quietly wrong volume came back.
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART\np\n         1         1         1\n"
        "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             0.0             1.0             0.0\n"
        "*ELEMENT_SOLID\n"
        "       1       1       1       2       3     999     999     999     999     999\n"
        "*END\n")

    with pytest.raises(KeyError, match="999"):
        deck.geometry.solid_volumes([1])


def _one_solid(points, encoding):
    """A deck of *points* and one solid whose eight nodes are *encoding*
    (1-based indices into *points*)."""
    deck = DynaParser.Deck()
    deck.add_nodes({i + 1: list(map(float, p)) for i, p in enumerate(points)})
    deck.add_element_solid(1, 1, list(encoding))
    return deck.geometry


_BOX = [(0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0)]    # a 2 x 3 base


@pytest.mark.parametrize(("name", "points", "encoding", "volume"), [
    # LS-DYNA's own spellings (Vol I, *ELEMENT_SOLID) ...
    ("pyramid", _BOX + [(1, 1, 4)], [1, 2, 3, 4, 5, 5, 5, 5], 2 * 3 * 4 / 3),
    ("pentahedron", _BOX + [(0, 1.5, 4), (2, 1.5, 4)],
     [1, 2, 3, 4, 5, 5, 6, 6], 2 * 3 * 4 / 2),
    ("tetrahedron", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
     [1, 2, 3, 4, 4, 4, 4, 4], 1 / 6),
    # ... and the ones pre-processors write for the same shapes.
    ("prism", [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4), (2, 0, 4), (0, 3, 4)],
     [1, 2, 3, 3, 4, 5, 6, 6], 2 * 3 / 2 * 4),
    ("tetrahedron, collapsed hex", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
     [1, 2, 3, 3, 4, 4, 4, 4], 1 / 6),
])
def test_every_solid_shape_ls_dyna_writes_has_its_volume(name, points, encoding,
                                                         volume) -> None:
    """A lower-order solid is a hexahedron with repeated nodes. The pyramid and
    the pentahedron used to raise -- for the whole selection, so one wedge in a
    brain mesh took CSDM down -- and a tetrahedron written as
    ``N1 N2 N3 N3 N4 N4 N4 N4`` came back with a volume of zero, because only
    its first four positions were read."""
    geometry = _one_solid(points, encoding)
    assert geometry.solid_volume(1) == pytest.approx(volume, rel=1e-12)
    assert geometry.solid_volumes([1])[0] == pytest.approx(volume, rel=1e-12)


def test_a_solid_no_shape_describes_still_raises() -> None:
    """Seven distinct nodes is not a shape LS-DYNA defines: no volume is
    better than one nobody could say the meaning of."""
    geometry = _one_solid([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                           (0, 0, 1), (1, 0, 1), (1, 1, 1)],
                          [1, 2, 3, 4, 5, 6, 7, 7])
    with pytest.raises(ValueError, match="7 unique nodes"):
        geometry.solid_volumes([1])


def test_shell_areas_take_a_triangle_either_way_it_is_written() -> None:
    deck = DynaParser.Deck()
    deck.add_nodes({1: [0.0, 0.0, 0.0], 2: [2.0, 0.0, 0.0],
                    3: [2.0, 3.0, 0.0], 4: [0.0, 3.0, 0.0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 4])
    deck.add_element_shell(2, 1, [1, 2, 3, 3])
    areas = deck.geometry.shell_areas([2, 1])
    assert areas.tolist() == pytest.approx([3.0, 6.0])
    assert deck.geometry.shell_area(1) == pytest.approx(6.0)


def test_part_mass_counts_shells_and_mixed_solids() -> None:
    """In bulk now -- element by element it looked the whole node table up
    again for every one, 80 s for 3 600 solids in a million-node model --
    and it must add up to the same thing."""
    deck = DynaParser.Deck()
    deck.add_nodes({1: [0.0, 0.0, 0.0], 2: [2.0, 0.0, 0.0], 3: [2.0, 3.0, 0.0],
                    4: [0.0, 3.0, 0.0], 5: [1.0, 1.0, 4.0]})
    deck.add_element_solid(1, 1, [1, 2, 3, 4, 5, 5, 5, 5])    # pyramid, V = 8
    deck.add_element_solid(2, 1, [1, 2, 4, 5, 5, 5, 5, 5])    # tet, V = 4
    deck.add_element_shell(3, 2, [1, 2, 3, 4])                 # A = 6
    part = deck.add_part(1, "solids")
    part.values.update({"secid": 1, "mid": 1})
    shells = deck.add_part(2, "shells")
    shells.values.update({"secid": 2, "mid": 1})
    deck.add_material_elastic(1).values.update({"ro": 2.0})
    deck.add_shell_section(2).values.update({"t1": 0.5})

    assert deck.geometry.part_mass(1) == pytest.approx((8.0 + 4.0) * 2.0)
    assert deck.geometry.part_mass(2) == pytest.approx(6.0 * 0.5 * 2.0)


# -- mirror: quadratic shells, thick shells and option cards ------------------------------
def _node(i, x, y, z) -> str:
    return f"{i:>8}{float(x):>16}{float(y):>16}{float(z):>16}\n"


def test_mirror_reverses_an_eight_node_shells_mid_side_nodes_with_their_edges() -> None:
    # N5 sat on edge 1-2, which after the flip is the ring's last edge (2-1).
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + "".join(_node(i, i, i % 2, 0) for i in range(1, 9))
        + "*ELEMENT_SHELL_THICKNESS\n"
        + "      10       1       1       2       3       4       5       6       7       8\n"
        + "             1.0             2.0             3.0             4.0\n"
        + "             5.0             6.0             7.0             8.0\n*END\n")
    deck.mirror("x")
    shell = deck.filter("*ELEMENT_SHELL_THICKNESS")[0]
    assert shell.connectivity.tolist() == [[1, 4, 3, 2, 8, 7, 6, 5]]
    mid = shell.thickness_midside
    assert [mid.column(f"thic{i}")[0] for i in range(5, 9)] == [8.0, 7.0, 6.0, 5.0]


def test_mirror_keeps_a_six_node_triangles_mid_side_nodes() -> None:
    # N1, N2, N3, N3, N4, N5, N6, N6: they used to be zeroed.
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + "".join(_node(i, i, i % 2, 0) for i in range(1, 7))
        + "*ELEMENT_SHELL\n"
        + "      10       1       1       2       3       3       4       5       6       6\n"
        + "*END\n")
    deck.mirror("x")
    assert deck.filter("*ELEMENT_SHELL")[0].connectivity.tolist() == [
        [1, 3, 2, 2, 6, 5, 4, 4]]


_TSHELL_MESH = (
    "*KEYWORD\n*NODE\n"
    + "".join(_node(i, x, y, z) for i, (x, y, z) in enumerate(
        [(1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0),
         (1, 0, 1), (2, 0, 1), (2, 1, 1), (1, 1, 1)], start=1))
    + "*ELEMENT_TSHELL_BETA\n"
    + "      10       1       1       2       3       4       5       6       7       8\n"
    + f"{30.0:>80}\n*END\n")


def _tshell_orientation(deck, eid_row: int = 0) -> float:
    """Sign of the thick shell's bottom-face normal against its thickness direction."""
    kw = deck.filter("*ELEMENT_TSHELL_BETA")[0]
    p = np.array([deck.graph.node_coordinates(int(n))
                  for n in kw.connectivity[eid_row]])
    normal = np.cross(p[1] - p[0], p[3] - p[0])
    return float(np.sign(normal @ (p[4] - p[0])))


def test_mirror_flips_a_thick_shell_face_by_face() -> None:
    deck = DynaParser.read_string(_TSHELL_MESH)
    before = _tshell_orientation(deck)
    deck.mirror("x")
    kw = deck.filter("*ELEMENT_TSHELL_BETA")[0]
    assert kw.connectivity.tolist() == [[1, 4, 3, 2, 5, 8, 7, 6]]   # bottom stays bottom
    assert _tshell_orientation(deck) == before                       # not inverted
    assert kw.beta.column("beta").tolist() == [30.0]


def test_mirror_keep_original_copies_thick_shells() -> None:
    deck = DynaParser.read_string(_TSHELL_MESH)
    deck.mirror("x", keep_original=True, id_offset=100)
    kw = deck.filter("*ELEMENT_TSHELL_BETA")[0]
    assert kw.ids.tolist() == [10, 110]
    assert kw.connectivity.tolist()[1] == [101, 104, 103, 102, 105, 108, 107, 106]
    assert kw.beta.column("beta").tolist() == [30.0, 30.0]
    assert _tshell_orientation(deck, 1) == _tshell_orientation(deck, 0)
    kw.write()


_ORTHO_MESH = (
    "*KEYWORD\n*NODE\n"
    + "".join(_node(i, x, y, z) for i, (x, y, z) in enumerate(
        [(1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0),
         (1, 0, 1), (2, 0, 1), (2, 1, 1), (1, 1, 1)], start=1))
    + "*ELEMENT_SOLID_ORTHO\n"
    + "      10       1       1       2       3       4       5       6       7       8\n"
    + f"{1.0:>16}{1.0:>16}{0.0:>16}\n{0.5:>16}{0.0:>16}{1.0:>16}\n"
    + "      11       1       1       2       3       4       5       6       7       8\n"
    + f"{30.0:>16}{0.0:>16}{0.0:>16}\n{1.0:>16}{0.0:>16}{0.0:>16}\n*END\n")


def test_mirror_reflects_a_solids_ortho_vectors_but_not_its_beta() -> None:
    deck = DynaParser.read_string(_ORTHO_MESH)
    deck.mirror("x")
    ortho = deck.filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    assert ortho.column("a1").tolist() == [-1.0, 30.0]      # a vector / BETA
    assert ortho.column("a2").tolist() == [1.0, 0.0]
    assert ortho.column("d1").tolist() == [-0.5, -1.0]
    assert ortho.column("d3").tolist() == [1.0, 0.0]


def test_mirror_keep_original_copies_the_ortho_cards() -> None:
    deck = DynaParser.read_string(_ORTHO_MESH)
    deck.mirror("x", keep_original=True, id_offset=100)
    kw = deck.filter("*ELEMENT_SOLID_ORTHO")[0]
    assert kw.ids.tolist() == [10, 11, 110, 111]
    assert kw.ortho.column("a1").tolist() == [1.0, 30.0, -1.0, 30.0]
    assert kw.ortho.column("d1").tolist() == [0.5, 1.0, -0.5, -1.0]
    assert len(kw.write()) == 1 + 3 * 4


_BEAMS = (
    "*KEYWORD\n*NODE\n" + _node(1, 1, 0, 0) + _node(2, 2, 0, 0) + _node(3, 1.5, 1, 0)
    + "*ELEMENT_BEAM_OFFSET_ORIENTATION\n"
    + "       1       7       1       2\n"
    + f"{0.5:>10}{0.1:>10}{0.2:>10}{-0.5:>10}{0.1:>10}{0.2:>10}\n"
    + f"{1.0:>10}{1.0:>10}{0.0:>10}\n"
    + "*ELEMENT_BEAM_ELBOW\n       2       7       1       2\n         3\n*END\n")


def test_rotate_turns_a_solids_ortho_vectors_but_not_its_beta() -> None:
    deck = DynaParser.read_string(_ORTHO_MESH)
    deck.rotate(angle=np.pi / 2, axis=[0, 0, 1])
    ortho = deck.filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    a = np.column_stack([ortho.column(f"a{i}") for i in (1, 2, 3)])
    d = np.column_stack([ortho.column(f"d{i}") for i in (1, 2, 3)])
    np.testing.assert_allclose(a, [[-1.0, 1.0, 0.0], [30.0, 0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(d, [[0.0, 0.5, 1.0], [0.0, 1.0, 0.0]], atol=1e-12)


def test_a_vector_turned_onto_the_x_axis_does_not_become_a_beta() -> None:
    head, cards = _ORTHO_MESH.split("*ELEMENT_SOLID_ORTHO\n")
    deck = DynaParser.read_string(head + "*ELEMENT_SOLID_ORTHO\n" + cards.replace(
        f"{1.0:>16}{1.0:>16}{0.0:>16}", f"{0.0:>16}{2.0:>16}{0.0:>16}", 1))
    deck.transform(np.array([[0.0, 1, 0, 5], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    ortho = deck.filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    assert ortho.column("a1")[0] == 2.0
    assert ortho.column("a2")[0] != 0.0 and abs(ortho.column("a2")[0]) < 1e-9
    written = deck.write_string()
    again = DynaParser.read_string(written).filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    assert again.column("a2")[0] != 0.0                 # still a vector once written


def test_only_elements_whose_nodes_all_moved_turn_their_vectors() -> None:
    deck = DynaParser.read_string(_ORTHO_MESH)
    deck.rotate(angle=np.pi / 2, axis=[0, 0, 1], node_ids=[1, 2, 3, 4])
    ortho = deck.filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    assert ortho.column("a1").tolist() == [1.0, 30.0]
    assert ortho.column("d1").tolist() == [0.5, 1.0]


def test_a_parameter_in_a_vector_refuses_the_rotation_before_anything_moves() -> None:
    head, cards = _ORTHO_MESH.split("*ELEMENT_SOLID_ORTHO\n")
    deck = DynaParser.read_string(
        head.replace("*NODE\n", "*PARAMETER\nRax       1.0\n*NODE\n", 1)
        + "*ELEMENT_SOLID_ORTHO\n"
        + cards.replace(f"{1.0:>16}{1.0:>16}{0.0:>16}", f"{'&ax':>16}{1.0:>16}{0.0:>16}", 1))
    before = deck.write_string()
    with pytest.raises(ValueError, match="&ax"):
        deck.rotate(angle=np.pi / 2, axis=[0, 0, 1])
    assert deck.write_string() == before


def test_rotate_and_scale_turn_a_beams_orientation_vector() -> None:
    deck = DynaParser.read_string(_BEAMS)
    deck.rotate(angle=np.pi / 2, axis=[0, 0, 1])
    beam = deck.filter("*ELEMENT_BEAM_OFFSET_ORIENTATION")[0]
    v = [beam.orientation.column(c)[0] for c in ("vx", "vy", "vz")]
    np.testing.assert_allclose(v, [-1.0, 1.0, 0.0], atol=1e-12)
    deck.scale([2.0, 1.0, 1.0])
    v = [beam.orientation.column(c)[0] for c in ("vx", "vy", "vz")]
    np.testing.assert_allclose(v, [-2.0, 1.0, 0.0], atol=1e-12)


def test_mirror_reflects_a_beams_offset_and_orientation_vectors() -> None:
    deck = DynaParser.read_string(_BEAMS)
    deck.mirror("x")
    beam = deck.filter("*ELEMENT_BEAM_OFFSET_ORIENTATION")[0]
    assert beam.offset.column("wx1").tolist() == [-0.5]
    assert beam.offset.column("wx2").tolist() == [0.5]
    assert beam.offset.column("wy1").tolist() == [0.1]              # in-plane: kept
    assert beam.orientation.column("vx").tolist() == [-1.0]
    assert beam.orientation.column("vy").tolist() == [1.0]


def test_mirror_keep_original_copies_beam_option_cards() -> None:
    deck = DynaParser.read_string(_BEAMS)
    deck.mirror("x", keep_original=True, id_offset=100)
    beam = deck.filter("*ELEMENT_BEAM_OFFSET_ORIENTATION")[0]
    assert beam.ids.tolist() == [1, 101]
    assert beam.offset.column("wx1").tolist() == [0.5, -0.5]
    assert beam.orientation.column("vx").tolist() == [1.0, -1.0]
    elbow = deck.filter("*ELEMENT_BEAM_ELBOW")[0]
    assert elbow.elbow.column("mn").tolist() == [3, 103]            # its own middle node
    deck.write_string()


def test_mirror_keep_original_refuses_a_warpage_beam_before_changing_anything() -> None:
    src = ("*KEYWORD\n*NODE\n" + _node(1, 1, 0, 0) + _node(2, 2, 0, 0)
           + "*ELEMENT_BEAM_WARPAGE\n       1       7       1       2\n"
           + "        51        52\n*END\n")
    deck = DynaParser.read_string(src)
    with pytest.raises(ValueError, match="WARPAGE"):
        deck.mirror("x", keep_original=True, id_offset=100)
    assert deck.write_string() == DynaParser.read_string(src).write_string()


def test_mirror_keep_original_leaves_a_copied_shells_scalar_nodes_to_ls_dyna() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + "".join(_node(i, i, i % 2, 0) for i in range(1, 5))
        + "*ELEMENT_SHELL_DOF\n      10       1       1       2       3       4\n"
        + "                      51      52      53      54\n*END\n")
    deck.mirror("x", keep_original=True, id_offset=100)
    shell = deck.filter("*ELEMENT_SHELL_DOF")[0]
    assert shell.scalar_nodes.column("ns1").tolist() == [51, 0]
    deck.mirror("y")                                             # in place: kept
    assert shell.scalar_nodes.column("ns1").tolist() == [51, 0]


@pytest.mark.parametrize("axis", [[0, 0, 0], [1, 0], [np.nan, 0, 1], [np.inf, 0, 0]])
def test_a_degenerate_rotation_axis_raises_and_moves_nothing(axis) -> None:
    deck = DynaParser.read_string(_CUBE + "*END\n")
    before = deck.get_nodes()[1].copy()
    with pytest.raises(ValueError):
        deck.rotate(angle=0.5, axis=axis)
    with pytest.raises(ValueError):
        deck.rotate(angle=float("nan"), axis=[0, 0, 1])
    assert np.array_equal(deck.get_nodes()[1], before)


# -- review findings 2026-11-29 ----------------------------------------------------

_UNIT_TET = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]


def _solid_deck(points, rows: str) -> DynaParser.Deck:
    nodes = "".join(f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n"
                    for i, (x, y, z) in enumerate(points, 1))
    return DynaParser.read_string("*KEYWORD\n*NODE\n" + nodes + rows + "*END\n")


@pytest.mark.parametrize("conn", [[1, 2, 3, 4, 4, 4, 4, 4], [1, 2, 3, 3, 4, 4, 4, 4]])
def test_mirroring_a_tet_keeps_its_four_corners_and_its_volume(conn) -> None:
    """``1 2 3 3 4 4 4 4`` lost node 4 (``1 3 2 3 3 3 3 3``): position 4 was
    taken for the fourth corner, and it repeats N3."""
    deck = _solid_deck(_UNIT_TET, "*ELEMENT_SOLID\n" + f"{1:8d}{1:8d}"
                       + "".join(f"{c:8d}" for c in conn) + "\n")
    before = deck.geometry.solid_volume(1)
    deck.mirror("x")
    after = np.asarray(deck.filter("*ELEMENT_SOLID")[0].connectivity)[0]
    assert set(after.tolist()) == {1, 2, 3, 4}
    assert after.tolist() == [1, 3, 2, 4, 4, 4, 4, 4]
    assert deck.geometry.solid_volume(1) == pytest.approx(before) == pytest.approx(1 / 6)


def _tet10(mid_offset=(0.0, 0.0, 0.0)) -> DynaParser.Deck:
    pts = [np.array(p) for p in _UNIT_TET]
    edges = [(0, 1), (1, 2), (2, 0), (1, 3), (2, 3), (0, 3)]
    mids = [0.5 * (pts[a] + pts[b]) for a, b in edges]
    mids[0] = mids[0] + np.asarray(mid_offset)
    rows = ("*ELEMENT_SOLID (ten nodes format)\n" + f"{1:8d}{1:8d}\n"
            + "".join(f"{c:8d}" for c in range(1, 11)) + "\n")
    return _solid_deck([tuple(p) for p in pts + mids], rows)


def test_a_straight_ten_node_tet_has_its_corners_volume() -> None:
    """Cut to eight ids it was a hexahedron: 0.145833 instead of 1/6."""
    assert _tet10().geometry.solid_volume(1) == pytest.approx(1 / 6, rel=1e-12)


def test_a_curved_ten_node_tet_counts_its_curved_edge() -> None:
    """The 1-2 mid node pushed out of the bottom face by h bulges that face, and
    the quadratic map adds the bulge's volume to the corners'."""
    h = 0.1
    curved = _tet10((0.0, 0.0, -h)).geometry.solid_volume(1)
    # the bottom face's bulge, z = -4 h L1 L2 over the face: its volume is
    # 4 h * integral of L1 L2 over the unit triangle = 4 h / 24
    assert curved == pytest.approx(1 / 6 + 4 * h / 24, rel=1e-9)


def test_mirror_copy_refuses_an_id_that_is_taken_and_changes_nothing() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             1.0             0.0             0.0\n"
        "       2             5.0             0.0             0.0\n*END\n")
    with pytest.raises(ValueError, match="node id 2 of the copy is taken"):
        deck.mirror("x", node_ids=[1], keep_original=True, id_offset=1)
    assert deck.filter("*NODE")[0].ids.tolist() == [1, 2]
    deck.mirror("x", node_ids=[1], keep_original=True, id_offset=10)
    kw = deck.filter("*NODE")[0]
    assert kw.ids.tolist() == [1, 2, 11]
    assert kw.coordinates[-1].tolist() == [-1.0, 0.0, 0.0]


def test_mirror_copy_refuses_a_taken_element_id_before_adding_nodes() -> None:
    nodes = "".join(f"{i:8d}{x + 1:16.6f}{y:16.6f}{z:16.6f}\n"
                    for i, (x, y, z) in zip((1, 2, 3, 4, 101, 102, 103, 104),
                                            _UNIT_TET * 2, strict=True))
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + nodes + "*ELEMENT_SOLID\n"
        + f"{1:8d}{1:8d}" + "".join(f"{c:8d}" for c in (1, 2, 3, 4, 4, 4, 4, 4)) + "\n"
        + f"{5:8d}{1:8d}" + "".join(f"{c:8d}" for c in (101, 102, 103, 104, 104, 104,
                                                        104, 104)) + "\n*END\n")
    with pytest.raises(ValueError, match="element id 5 of the copy is taken"):
        deck.mirror("x", node_ids=[1, 2, 3, 4], keep_original=True, id_offset=4)
    assert len(deck.filter("*NODE")[0].table) == 8          # no node was added
