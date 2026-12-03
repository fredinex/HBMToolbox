"""Tools.orientation: the transformations, the local systems they run in, what a
selection moves, and what applying one does to a deck."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import (
    CoordinateSystem,
    compose,
    coordinate_system,
    coordinate_systems,
    fraction_of_motion,
    offset_along_normals,
    orient,
    rotation,
    rotation_about,
    scaling,
    selection_nodes,
    transition_zone,
    translation,
)
from HBMToolbox.Tools.orientation import Transition, partially_moved
from tests.test_normals import _deck, _grid, _hexes, _unit


def _apply(matrix, point):
    return (np.asarray(matrix) @ np.append(np.asarray(point, float), 1.0))[:3]


def _node(nid, x, y, z) -> str:
    return f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n"


# -- the matrices -------------------------------------------------------------------------

def test_a_translation_moves_by_the_offset() -> None:
    assert np.allclose(_apply(translation((1, 2, 3)), (1, 1, 1)), (2, 3, 4))


def test_angles_are_degrees_about_fixed_x_then_y_then_z() -> None:
    assert np.allclose(_apply(rotation((90, 0, 0)), (0, 1, 0)), (0, 0, 1))
    assert np.allclose(_apply(rotation((0, 90, 0)), (0, 0, 1)), (1, 0, 0))
    assert np.allclose(_apply(rotation((0, 0, 90)), (1, 0, 0)), (0, 1, 0))
    # X first, then Y, about the fixed axes: (0, 1, 0) -> (0, 0, 1) -> (1, 0, 0)
    assert np.allclose(_apply(rotation((90, 90, 0)), (0, 1, 0)), (1, 0, 0))
    # ... which is not the other order: (0, 1, 0) stays under Y, then X takes it to z
    assert np.allclose(_apply(compose(rotation((0, 90, 0)), rotation((90, 0, 0))),
                              (0, 1, 0)), (0, 0, 1))


def test_a_rotation_leaves_its_centre_where_it_is() -> None:
    centre = (3.0, -2.0, 5.0)
    m = rotation((10, 20, 30), centre=centre)
    assert np.allclose(_apply(m, centre), centre)
    assert np.allclose(_apply(rotation((0, 0, 90), centre=(1, 1, 0)), (2, 1, 0)), (1, 2, 0))


def test_a_rotation_about_a_vector_takes_any_length_of_axis() -> None:
    about_z = rotation_about((0, 0, 7), 90.0, centre=(1, 1, 0))
    assert np.allclose(about_z, rotation((0, 0, 90), centre=(1, 1, 0)))
    diagonal = rotation_about((1, 1, 1), 120.0)                 # permutes the axes
    assert np.allclose(_apply(diagonal, (1, 0, 0)), (0, 1, 0))
    with pytest.raises(ValueError, match="no direction"):
        rotation_about((0, 0, 0), 10.0)


def test_scaling_is_about_the_centre_and_per_axis() -> None:
    m = scaling((2, 3, 4), centre=(1, 1, 1))
    assert np.allclose(_apply(m, (2, 2, 2)), (3, 4, 5))
    assert np.allclose(_apply(m, (1, 1, 1)), (1, 1, 1))
    assert np.allclose(scaling(2.0), scaling((2, 2, 2)))


def test_compose_applies_the_first_first() -> None:
    m = compose(translation((1, 0, 0)), scaling((2, 2, 2)))
    assert np.allclose(_apply(m, (0, 0, 0)), (2, 0, 0))


def test_wrong_shapes_say_what_they_wanted() -> None:
    with pytest.raises(ValueError, match="offset takes three numbers"):
        translation((1, 2))
    with pytest.raises(ValueError, match="frame is"):
        translation((1, 0, 0), frame=np.eye(2))


# -- a local frame ------------------------------------------------------------------------

#: x of the frame along global y, y along global -x, z unchanged: a quarter turn about z.
_QUARTER = CoordinateSystem([5, 5, 5], [6, 5, 5], [5, 6, 5])


def _turned() -> CoordinateSystem:
    return CoordinateSystem([5, 5, 5], [5, 6, 5], [4, 5, 5])


def test_a_translation_runs_along_the_local_axes() -> None:
    assert np.allclose(_apply(translation((1, 0, 0), frame=_turned()), (0, 0, 0)), (0, 1, 0))
    assert np.allclose(_apply(translation((0, 1, 0), frame=_turned()), (0, 0, 0)), (-1, 0, 0))
    assert np.allclose(_apply(translation((1, 0, 0), frame=_QUARTER), (0, 0, 0)), (1, 0, 0))


def test_a_scaling_stretches_along_the_local_axes_about_a_global_centre() -> None:
    m = scaling((3, 1, 1), centre=(0, 0, 0), frame=_turned())     # local x is global y
    assert np.allclose(_apply(m, (1, 1, 0)), (1, 3, 0))
    m = scaling((3, 1, 1), centre=(0, 1, 0), frame=_turned())
    assert np.allclose(_apply(m, (1, 2, 0)), (1, 4, 0))
    assert np.allclose(_apply(m, (7, 1, 0)), (7, 1, 0))


def test_a_rotation_in_a_frame_turns_about_its_axes_through_a_global_centre() -> None:
    # about the local x axis, which is global y: (1, 0, 0) -> about y by 90 -> (0, 0, -1)
    m = rotation((90, 0, 0), centre=(0, 0, 0), frame=_turned())
    assert np.allclose(_apply(m, (1, 0, 0)), (0, 0, -1))
    # an axis entered in the frame is that frame's: local x again
    m = rotation_about((1, 0, 0), 90.0, centre=(0, 0, 0), frame=_turned())
    assert np.allclose(_apply(m, (1, 0, 0)), (0, 0, -1))


# -- reading the model's coordinate systems -----------------------------------------------

_CSYS = (
    "*KEYWORD\n*NODE\n" + _node(1, 10, 0, 0) + _node(2, 10, 1, 0) + _node(3, 9, 0, 0)
    + _node(4, 10, 0, 1)
    # origin (10, 0, 0), x point (10, 1, 0) -- ABSOLUTE points, not offsets -- and the
    # xy-plane point (9, 0, 0): a quarter turn about z
    + "*DEFINE_COORDINATE_SYSTEM\n" + f"{1:10d}{10.0:10.1f}{0.0:10.1f}{0.0:10.1f}"
    + f"{10.0:10.1f}{1.0:10.1f}{0.0:10.1f}\n{9.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n"
    # nodes 1, 2, 3 in the three conventions
    + "*DEFINE_COORDINATE_NODES\n" + f"{2:10d}{1:10d}{2:10d}{3:10d}{0:10d}{'X':>10}\n"
    + "*DEFINE_COORDINATE_NODES\n" + f"{3:10d}{1:10d}{2:10d}{3:10d}{0:10d}{'Y':>10}\n"
    + "*DEFINE_COORDINATE_NODES\n" + f"{4:10d}{1:10d}{2:10d}{3:10d}{0:10d}{'Z':>10}\n"
    + "*DEFINE_COORDINATE_VECTOR\n"
    + f"{5:10d}{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}{-1.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n"
    # a system whose three points are given in system 1
    + "*DEFINE_COORDINATE_SYSTEM\n" + f"{6:10d}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}"
    + f"{1.0:10.1f}{0.0:10.1f}{0.0:10.1f}{1:10d}\n{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}\n"
    + "*DEFINE_COORDINATE_SYSTEM\n" + f"{7:10d}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}"
    + f"{1.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n{2.0:10.1f}{0.0:10.1f}{0.0:10.1f}\n*END\n")


@pytest.fixture
def csys_deck():
    return DynaParser.read_string(_CSYS)


def test_the_global_system_is_the_identity(csys_deck) -> None:
    for cid in (0, None):
        assert np.allclose(coordinate_system(csys_deck, cid).axes(), np.eye(3))


def test_the_points_of_a_coordinate_system_are_absolute_not_offsets(csys_deck) -> None:
    """XL and XP are points, as the manual has them -- Kinematics once added the
    origin to them, which only agrees while the origin is (0, 0, 0)."""
    system = coordinate_system(csys_deck, 1)
    assert np.allclose(system.get_origin(), (10, 0, 0))
    assert np.allclose(system.get_x(), (0, 1, 0))
    assert np.allclose(system.get_y(), (-1, 0, 0))
    assert np.allclose(system.get_z(), (0, 0, 1))


def test_nodes_name_the_axis_n2_lies_on_by_dir(csys_deck) -> None:
    x = coordinate_system(csys_deck, 2)             # N2 along x, N3 in xy
    assert np.allclose(x.get_x(), (0, 1, 0)) and np.allclose(x.get_z(), (0, 0, 1))
    y = coordinate_system(csys_deck, 3)             # N2 along y, N3 in yz
    assert np.allclose(y.get_y(), (0, 1, 0))
    assert np.allclose(y.get_x(), (0, 0, 1)) and np.allclose(y.get_z(), (-1, 0, 0))
    z = coordinate_system(csys_deck, 4)             # N2 along z, N3 in zx
    assert np.allclose(z.get_z(), (0, 1, 0))
    assert np.allclose(z.get_x(), (-1, 0, 0)) and np.allclose(z.get_y(), (0, 0, 1))
    for system in (x, y, z):                        # all right-handed, whatever DIR
        assert np.allclose(np.cross(system.get_x(), system.get_y()), system.get_z())
        assert np.allclose(system.get_origin(), (10, 0, 0))


def test_a_vector_system_sits_at_the_origin(csys_deck) -> None:
    system = coordinate_system(csys_deck, 5)
    assert np.allclose(system.get_origin(), (0, 0, 0))
    assert np.allclose(system.get_x(), (0, 1, 0))
    assert np.allclose(system.get_y(), (-1, 0, 0))


def test_a_system_given_in_another_is_read_in_it(csys_deck) -> None:
    system = coordinate_system(csys_deck, 6)        # (0,0,0) (1,0,0) (0,1,0) in system 1
    assert np.allclose(system.get_origin(), (10, 0, 0))
    assert np.allclose(system.get_x(), (0, 1, 0))


def test_what_cannot_be_built_is_an_error_and_is_left_out_of_the_list(csys_deck) -> None:
    with pytest.raises(KeyError):
        coordinate_system(csys_deck, 99)
    with pytest.raises(ValueError, match="collinear"):
        coordinate_system(csys_deck, 7)
    assert set(coordinate_systems(csys_deck)) == {1, 2, 3, 4, 5, 6}


def test_a_system_defined_in_terms_of_itself_is_an_error() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_COORDINATE_SYSTEM\n" + f"{1:10d}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}"
        + f"{1.0:10.1f}{0.0:10.1f}{0.0:10.1f}{1:10d}\n{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}\n*END\n")
    with pytest.raises(ValueError, match="itself"):
        coordinate_system(deck, 1)


def test_the_new_keyword_and_field_round_trip(csys_deck) -> None:
    again = DynaParser.read_string(csys_deck.write_string())
    assert np.allclose(coordinate_system(again, 5).axes(), coordinate_system(csys_deck, 5).axes())
    assert np.allclose(coordinate_system(again, 6).axes(), coordinate_system(csys_deck, 6).axes())


# -- what a selection moves ---------------------------------------------------------------

#: Two shells side by side sharing the edge 2-5; a solid on top of shell 1's nodes.
_MESH = (
    "*KEYWORD\n*NODE\n"
    + "".join(_node(n, x, y, z) for n, (x, y, z) in enumerate(
        [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0), (2, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], start=1))
    + "*ELEMENT_SHELL\n" + "".join(f"{e:8d}{1:8d}" + "".join(f"{n:8d}" for n in nodes) + "\n"
                                  for e, nodes in ((1, (1, 2, 5, 4)), (2, (2, 3, 6, 5))))
    + "*ELEMENT_SOLID\n" + f"{7:8d}{2:8d}" + "".join(f"{n:8d}" for n in
                                                      (1, 2, 5, 4, 7, 8, 9, 10)) + "\n"
    + "*PART\nshells\n" + f"{1:10d}{1:10d}{1:10d}\n"
    + "*PART\nsolid\n" + f"{2:10d}{2:10d}{1:10d}\n"
    + "*SECTION_SHELL\n" + f"{1:10d}{2:10d}\n"
    + "*SECTION_SOLID\n" + f"{2:10d}{1:10d}\n"
    + "*MAT_ELASTIC\n" + f"{1:10d}{7.8e-9:10.3g}{210000.0:10.6g}{0.3:10.3g}\n*END\n")


@pytest.fixture
def mesh():
    return DynaParser.read_string(_MESH)


def test_a_part_moves_every_node_its_elements_use(mesh) -> None:
    chosen = selection_nodes(mesh, parts=[1])
    assert chosen.node_ids.tolist() == [1, 2, 3, 4, 5, 6]
    assert chosen.describe() == "1 part -> 6 nodes"
    assert len(chosen) == 6


def test_a_selection_with_nodes_taken_out_says_so(mesh) -> None:
    import dataclasses

    chosen = selection_nodes(mesh, parts=[1])
    less = dataclasses.replace(chosen, node_ids=chosen.node_ids[2:], excluded=2)
    assert less.describe() == "1 part, minus 2 nodes -> 4 nodes"
    one = dataclasses.replace(chosen, node_ids=chosen.node_ids[1:], excluded=1)
    assert one.describe() == "1 part, minus 1 node -> 5 nodes"


def test_elements_are_chosen_by_family_and_id(mesh) -> None:
    chosen = selection_nodes(mesh, elements={"shell": [2], "solid": [7]}, nodes=[10, 3])
    assert chosen.node_ids.tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert chosen.describe() == "1 shell, 1 solid, 2 nodes -> 10 nodes"
    # an id is only unique in its family: shell 7 and solid 7 are not one element
    with pytest.raises(ValueError, match="no shell element 7"):
        selection_nodes(mesh, elements={"shell": [7]})


def test_what_the_deck_does_not_have_is_named(mesh) -> None:
    with pytest.raises(ValueError, match=r"no such part\(s\): \[9\]"):
        selection_nodes(mesh, parts=[9])
    with pytest.raises(ValueError, match="no such node"):
        selection_nodes(mesh, nodes=[999])
    assert selection_nodes(mesh).describe() == "nothing -> 0 nodes"


# -- applying it --------------------------------------------------------------------------

def _xyz(deck, nodes):
    return deck.geometry.coordinates_of(nodes).copy()


def test_only_the_selected_nodes_move_and_by_the_matrix(mesh) -> None:
    before = _xyz(mesh, range(1, 11))
    chosen = selection_nodes(mesh, parts=[1])
    report = orient(mesh, translation((0, 0, 5)), chosen.node_ids)
    after = _xyz(mesh, range(1, 11))
    moved = np.isin(np.arange(1, 11), chosen.node_ids)
    assert np.allclose(after[moved] - before[moved], (0, 0, 5))
    assert np.array_equal(after[~moved], before[~moved])
    assert report.nodes_moved == 6


def test_the_elements_a_selection_only_half_moves_are_listed(mesh) -> None:
    """Moving the shells moves nodes 1, 2, 5 and 4 of the solid, and not 7-10."""
    report = orient(mesh, translation((0, 0, 5)), selection_nodes(mesh, parts=[1]).node_ids)
    assert report.partial == {"solid": [7]}
    assert not report.ok and report.partial_count == 1
    assert "1 element(s) only partly moved (1 solid)" in report.summary()
    whole = orient(mesh, translation((0, 0, 1)),
                   selection_nodes(mesh, parts=[1, 2]).node_ids)
    assert whole.partial == {} and whole.ok
    assert orient(mesh, translation((0, 0, 1)), [1], partial=False).partial == {}
    assert partially_moved(mesh, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == {}


def _partially_moved_by_blocks(deck, node_ids) -> dict:
    """The loop over the element blocks partially_moved used to be: the
    reference its flat table has to agree with."""
    from HBMToolbox.DynaParser.keywords.element import _ElementKeyword

    wanted = set(int(n) for n in node_ids)
    out: dict = {}
    for kw in deck.keywords:
        if not isinstance(kw, _ElementKeyword) or not len(kw.table):
            continue
        for eid, row in zip(kw.ids.tolist(), kw.connectivity.tolist(), strict=True):
            real = [n for n in row if n]
            held = [n in wanted for n in real]
            if any(held) and not all(held):
                out.setdefault(kw.kind, []).append(eid)
    return out


def test_partially_moved_agrees_with_a_loop_over_the_blocks(mesh) -> None:
    rng = np.random.default_rng(7)
    for _ in range(40):
        picked = rng.choice(np.arange(1, 11), size=rng.integers(0, 11), replace=False)
        assert partially_moved(mesh, picked) == _partially_moved_by_blocks(mesh, picked)


def test_the_element_table_is_kept_until_the_mesh_changes(mesh) -> None:
    table = mesh.graph.element_node_table()
    assert mesh.graph.element_node_table() is table          # kept
    mesh.geometry.translate((0.0, 0.0, 1.0), [1, 2])          # nodes moved: still kept
    assert mesh.graph.element_node_table() is table
    assert partially_moved(mesh, [7, 8]) == {"solid": [7]}
    # solid 7 rewired onto nodes 1-6 and 9-10: the table is built again
    mesh.set_solid_nodes(7, [1, 2, 3, 4, 5, 6, 9, 10])
    assert mesh.graph.element_node_table() is not table
    assert partially_moved(mesh, [7, 8]) == {}
    assert partially_moved(mesh, [1, 9]) == _partially_moved_by_blocks(mesh, [1, 9])


def test_sorted_unique_sorts_and_drops_repeats() -> None:
    from HBMToolbox.DynaParser.model.geometry import sorted_unique

    assert sorted_unique([5, 3, 5, 1, 3]).tolist() == [1, 3, 5]
    already = np.array([1, 2, 9], dtype=np.int64)
    assert np.shares_memory(sorted_unique(already), already)   # told apart, not copied
    assert sorted_unique([]).tolist() == []


def test_a_reflection_and_a_flattening_are_refused_and_move_nothing(mesh) -> None:
    before = _xyz(mesh, range(1, 11))
    for matrix in (scaling((-1, 1, 1)), scaling((1, 1, 0)), scaling((2, 2, -2))):
        with pytest.raises(ValueError, match="reflects or flattens"):
            orient(mesh, matrix, [1, 2])
    assert np.array_equal(_xyz(mesh, range(1, 11)), before)
    assert orient(mesh, scaling((-1, -1, 1)), [1, 2]).nodes_moved == 2   # a proper turn


def test_a_nan_or_infinite_entry_is_refused_and_moves_nothing(mesh) -> None:
    """NaN compares False with everything, so the determinant's test alone let
    it through and NaN coordinates into the deck."""
    before = _xyz(mesh, range(1, 11))
    nan, inf = float("nan"), float("inf")
    for matrix in (rotation((nan, 0, 0)), scaling((inf, 1, 1)), translation((0, inf, 0))):
        with pytest.raises(ValueError, match="NaN or infinite"):
            orient(mesh, matrix, [1, 2])
    assert np.array_equal(_xyz(mesh, range(1, 11)), before)


# -- the transition zone ------------------------------------------------------------------

def _strips() -> str:
    """Two strips of quads along x = 0..10, a unit wide, in parts 1 and 2 -- part 1
    at y = 0..1 (nodes 1-22: 2k+1 at y 0, 2k+2 at y 1), part 2 at y = 1.5..2.5
    (nodes 101-122) -- sharing no node."""
    text = "*KEYWORD\n*NODE\n"
    for base, y in ((1, 0.0), (101, 1.5)):
        for k in range(11):
            text += _node(base + 2 * k, k, y, 0.0) + _node(base + 2 * k + 1, k, y + 1.0, 0.0)
    text += "*ELEMENT_SHELL\n"
    for pid, base in ((1, 1), (2, 101)):
        for k in range(10):
            n = [base + 2 * k, base + 2 * k + 2, base + 2 * k + 3, base + 2 * k + 1]
            text += f"{pid * 100 + k:8d}{pid:8d}" + "".join(f"{v:8d}" for v in n) + "\n"
    return text + "*END\n"


@pytest.fixture
def strips():
    return DynaParser.read_string(_strips())


def _fade(s: float) -> float:
    return 1.0 - s * s * (3.0 - 2.0 * s)


def _first_four_columns() -> list[int]:
    return [1, 2, 3, 4, 5, 6, 7, 8]                      # x = 0..3 of part 1


def test_the_nodes_around_the_selection_follow_it_and_fade_to_nothing_at_the_radius(strips):
    report = orient(strips, translation((0, 0, 10)), _first_four_columns(), radius=3.0)
    z = lambda nid: float(_xyz(strips, [nid])[0, 2])     # noqa: E731
    assert [z(n) for n in _first_four_columns()] == [10.0] * 8     # the selection: the move
    assert z(9) == pytest.approx(10.0 * _fade(1 / 3))    # x = 4: a unit from the selection
    assert z(11) == pytest.approx(10.0 * _fade(2 / 3))   # x = 5
    assert z(13) == 0.0 and z(21) == 0.0                 # x = 6 is a radius away: untouched
    assert report.transition_nodes == 4 + 12             # part 1's x = 4, 5; part 2's x = 0..5
    assert report.nodes_moved == 8 and report.transition_radius == 3.0
    assert "more interpolated within 3" in report.summary()


def test_the_zone_reaches_across_parts_unless_it_is_kept_to_the_moved_nodes_part(strips):
    before = _xyz(strips, range(101, 123))
    orient(strips, translation((0, 0, 10)), _first_four_columns(), radius=3.0, same_part=True)
    assert np.array_equal(_xyz(strips, range(101, 123)), before)       # part 2: not touched
    assert _xyz(strips, [9])[0, 2] > 0.0                               # part 1: faded
    anywhere = DynaParser.read_string(_strips())
    orient(anywhere, translation((0, 0, 10)), _first_four_columns(), radius=3.0)
    assert _xyz(anywhere, [101])[0, 2] > 0.0 and _xyz(anywhere, [103])[0, 2] > 0.0


def test_a_zone_on_moved_nodes_of_two_parts_takes_both_parts(strips) -> None:
    both = [1, 2, 101, 102]
    zone = transition_zone(strips, both, 1.2, same_part=True)
    assert strips.graph.parts_of_nodes(both) == [1, 2]
    assert set(zone.ids.tolist()) <= set(range(1, 23)) | set(range(101, 123))
    assert {3, 4, 103, 104} <= set(zone.ids.tolist())                  # both parts have one


def test_on_an_interface_the_parts_can_be_named(mesh) -> None:
    """Shell part 1 (nodes 1-6) and solid part 2 share nodes 1, 2, 4, 5: the moved
    nodes of part 1 are in both, so 'the parts of the moved nodes' takes the
    solid's other nodes in -- naming part 1 does not."""
    shells = [1, 2, 3, 4, 5, 6]
    assert transition_zone(mesh, shells, 5.0).ids.tolist() == [7, 8, 9, 10]
    assert transition_zone(mesh, shells, 5.0, same_part=True).ids.tolist() == [7, 8, 9, 10]
    assert transition_zone(mesh, shells, 5.0, same_part=[1]).ids.tolist() == []
    assert transition_zone(mesh, shells, 5.0, same_part=[2]).ids.tolist() == [7, 8, 9, 10]
    assert transition_zone(mesh, shells, 5.0, same_part=[]).ids.tolist() == []


def test_undo_puts_the_zone_back_as_well(strips) -> None:
    before = _xyz(strips, range(1, 23)), _xyz(strips, range(101, 123))
    report = orient(strips, rotation((0, 0, 30), centre=(0, 0, 0)), _first_four_columns(),
                    radius=4.0)
    assert not np.array_equal(_xyz(strips, range(101, 123)), before[1])
    assert report.undo()
    assert np.array_equal(_xyz(strips, range(1, 23)), before[0])
    assert np.array_equal(_xyz(strips, range(101, 123)), before[1])


def test_a_zone_made_beforehand_gives_the_same_move(strips) -> None:
    other = DynaParser.read_string(_strips())
    matrix = rotation((10, 20, 30), centre=(1, 0, 0))
    zone = transition_zone(strips, _first_four_columns(), 2.5)
    assert isinstance(zone, Transition) and len(zone) == len(zone.ids) > 0
    orient(strips, matrix, _first_four_columns(), transition=zone)
    orient(other, matrix, _first_four_columns(), radius=2.5)
    assert np.allclose(_xyz(strips, range(1, 23)), _xyz(other, range(1, 23)))
    with pytest.raises(ValueError, match="other nodes"):
        orient(strips, matrix, [1, 2], transition=zone)


def test_a_turned_zone_keeps_its_distance_from_the_axis(strips) -> None:
    """A zone node takes part of the turn about the same axis: as far from the axis
    as it was, turned by its share of the angle -- blending the displacements cut
    the arc and pulled a node 35 % nearer the axis at a right angle."""
    centre = np.array([0.0, 0.5, 0.0])
    zone = transition_zone(strips, _first_four_columns(), 6.0)
    share = dict(zip(zone.ids.tolist(), zone.weight.tolist(), strict=True))
    before = {n: _xyz(strips, [n])[0] - centre for n in (9, 11, 13, 15)}
    orient(strips, rotation((0, 0, 90), centre=centre), _first_four_columns(), radius=6.0)
    for n, b in before.items():
        a = _xyz(strips, [n])[0] - centre
        assert np.linalg.norm(a[:2]) == pytest.approx(np.linalg.norm(b[:2]))   # not pulled in
        turned = np.degrees(np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0]))
        assert turned == pytest.approx(90.0 * share[n])                       # its share of it
        assert a[2] == pytest.approx(b[2])


@pytest.mark.parametrize("matrix", [
    translation((1, -2, 3)),
    rotation((0, 0, 90), centre=(1, 2, 0)),
    rotation((30, -40, 170), centre=(-1, 0, 2)),
    rotation((0, 180, 0)),                                  # half a turn
    scaling((2, 0.5, 1.5), centre=(1, 1, 1)),
    compose(rotation((10, 20, 30), centre=(1, 0, 0)), translation((0, 0, 5)),
            scaling((1.2, 1, 0.9), frame=np.eye(3))),
])
def test_a_share_of_the_motion_is_none_of_it_at_0_and_all_of_it_at_1(matrix) -> None:
    rng = np.random.default_rng(0)
    points = rng.uniform(-5, 5, (20, 3))
    assert np.allclose(fraction_of_motion(matrix, np.zeros(20), points), points)
    whole = points @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]
    assert np.allclose(fraction_of_motion(matrix, np.ones(20), points), whole)


def test_half_a_turn_or_a_stretch_twice_is_the_whole_of_it() -> None:
    points = np.random.default_rng(1).uniform(-3, 3, (10, 3))
    half = np.full(10, 0.5)
    for matrix in (rotation_about((1, 2, 3), 120, centre=(1, 0, 0)), scaling((4, 1, 0.25))):
        twice = fraction_of_motion(matrix, half, fraction_of_motion(matrix, half, points))
        assert np.allclose(twice, fraction_of_motion(matrix, np.ones(10), points))


def test_an_empty_zone_says_how_far_the_nearest_node_is(strips) -> None:
    """Soft-tissue meshes stand further apart than a few millimetres: a zone of
    nothing is told with the distance that would have reached a node."""
    zone = transition_zone(strips, [1], 0.5)
    assert len(zone) == 0 and zone.nearest == pytest.approx(1.0)      # nodes 2 and 3
    assert transition_zone(strips, [1], 0.5, same_part=[2]).nearest == pytest.approx(1.5)
    assert transition_zone(strips, [1], 3.0).nearest == pytest.approx(1.0)   # with nodes: inside
    assert transition_zone(strips, [1], 0.5, same_part=[]).nearest == float("inf")
    report = orient(strips, translation((0, 0, 1)), [1], radius=0.5)
    assert report.transition_nodes == 0 and report.transition_nearest == pytest.approx(1.0)
    assert "NO other node within 0.5" in report.summary()
    assert "the nearest is 1 away: raise the radius" in report.summary()
    none = orient(strips, translation((0, 0, 1)), [3], radius=0.5, same_part=[])
    assert "(there is none)" in none.summary()


def test_the_radius_has_to_be_a_positive_length(strips) -> None:
    for radius in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="radius of influence"):
            transition_zone(strips, [1, 2], radius)
    assert transition_zone(strips, [1], 0.01).ids.size == 0     # nothing that close: no zone
    before = _xyz(strips, range(1, 23))
    orient(strips, translation((0, 0, 1)), [1], radius=0.01)    # an empty zone moves only [1]
    assert np.array_equal(_xyz(strips, range(2, 23)), before[1:])


def test_nothing_selected_is_an_error(mesh) -> None:
    with pytest.raises(ValueError, match="nothing is selected"):
        orient(mesh, translation((1, 0, 0)), [])
    with pytest.raises(ValueError, match="4x4"):
        orient(mesh, np.eye(3), [1])


def test_a_scaling_in_a_local_frame_stretches_along_its_axis(mesh) -> None:
    frame = _turned()                              # local x is global y
    orient(mesh, scaling((3, 1, 1), centre=(0, 0, 0), frame=frame),
           selection_nodes(mesh, parts=[1]).node_ids)
    assert np.allclose(_xyz(mesh, [4]), (0, 3, 0))     # (0, 1, 0): y stretched
    assert np.allclose(_xyz(mesh, [2]), (1, 0, 0))     # x untouched


# -- beams and local systems that go with the nodes ---------------------------------------

def test_a_beams_offset_and_orientation_vectors_turn_with_it() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + _node(1, 1, 0, 0) + _node(2, 2, 0, 0) + _node(3, 5, 5, 5)
        + "*ELEMENT_BEAM_OFFSET_ORIENTATION\n       1       7       1       2\n"
        + f"{0.5:>10}{0.1:>10}{0.0:>10}{-0.5:>10}{0.1:>10}{0.0:>10}\n"
        + f"{1.0:>10}{0.0:>10}{0.0:>10}\n"
        + "*ELEMENT_BEAM_OFFSET_ORIENTATION\n       2       7       2       3\n"
        + f"{0.5:>10}{0.1:>10}{0.0:>10}{-0.5:>10}{0.1:>10}{0.0:>10}\n"
        + f"{1.0:>10}{0.0:>10}{0.0:>10}\n*END\n")
    # nodes 1 and 2 turn; beam 2 has node 3, which stays, so it is left as it was
    report = orient(deck, rotation((0, 0, 90)), [1, 2])
    turned, kept = deck.filter("*ELEMENT_BEAM_OFFSET_ORIENTATION")
    assert np.allclose(turned.orientation.column("vx"), 0.0)
    assert np.allclose(turned.orientation.column("vy"), 1.0)
    assert np.allclose(turned.offset.column("wx1"), -0.1)
    assert np.allclose(turned.offset.column("wy1"), 0.5)
    assert kept.orientation.column("vx").tolist() == [1.0]
    assert kept.offset.column("wx1").tolist() == [0.5]
    assert report.vector_cards == 2                       # offset and orientation of one beam
    assert report.partial == {"beam": [2]}


def test_a_translation_leaves_beam_vectors_alone() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + _node(1, 1, 0, 0) + _node(2, 2, 0, 0)
        + "*ELEMENT_BEAM_ORIENTATION\n       1       7       1       2\n"
        + f"{1.0:>10}{0.0:>10}{0.0:>10}\n*END\n")
    report = orient(deck, translation((3, 3, 3)), [1, 2])
    assert report.vector_cards == 0
    assert deck.filter("*ELEMENT_BEAM_ORIENTATION")[0].orientation.column("vx").tolist() == [1.0]


def test_a_system_defined_by_nodes_moves_with_them_and_one_by_coordinates_stays() -> None:
    deck = DynaParser.read_string(_CSYS)
    fixed = coordinate_system(deck, 1).axes()
    nodal = coordinate_system(deck, 2)
    assert np.allclose(nodal.get_origin(), (10, 0, 0))
    report = orient(deck, rotation((0, 0, 90)), [1, 2, 3, 4])
    after = coordinate_system(deck, 2)
    assert np.allclose(after.get_origin(), (0, 10, 0))             # node 1 turned about z
    assert np.allclose(after.get_x(), (-1, 0, 0))                   # (0,1,0) turned -> (-1,0,0)
    assert np.allclose(coordinate_system(deck, 1).axes(), fixed)   # coordinates: stays
    assert report.fixed_systems == 4                 # 1, 5, 6, 7: given by coordinates
    assert "4 local system(s) defined by coordinates stay where they are" in report.summary()
    assert report.complete


# -- taking a step back -------------------------------------------------------------------

def test_undo_puts_the_coordinates_back_to_the_last_bit(mesh) -> None:
    before = _xyz(mesh, range(1, 11))
    report = orient(mesh, rotation((13, 27, 41), centre=(0.3, 0.2, 0.1)),
                    selection_nodes(mesh, parts=[1]).node_ids)
    assert not np.array_equal(_xyz(mesh, range(1, 11)), before)
    assert report.undo() is True
    assert np.array_equal(_xyz(mesh, range(1, 11)), before)       # not "close": equal
    assert report.undo() is False                                  # a second call: nothing


def test_undo_takes_the_beam_vectors_back_too() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + _node(1, 1, 0, 0) + _node(2, 2, 0, 0)
        + "*ELEMENT_BEAM_ORIENTATION\n       1       7       1       2\n"
        + f"{1.0:>10}{0.0:>10}{0.0:>10}\n*END\n")
    report = orient(deck, rotation((0, 0, 90)), [1, 2])
    beam = deck.filter("*ELEMENT_BEAM_ORIENTATION")[0]
    assert np.allclose(beam.orientation.column("vy"), 1.0)
    report.undo()
    assert beam.orientation.column("vx").tolist() == [1.0]
    assert beam.orientation.column("vy").tolist() == [0.0]


def test_a_solids_ortho_vectors_turn_with_it_and_come_back_on_undo() -> None:
    hexa = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n" + "".join(_node(i, *p) for i, p in enumerate(hexa, start=1))
        + "*ELEMENT_SOLID_ORTHO\n"
        + "       1       1       1       2       3       4       5       6       7       8\n"
        + f"{1.0:>16}{1.0:>16}{0.0:>16}\n{0.0:>16}{0.0:>16}{1.0:>16}\n*END\n")
    report = orient(deck, rotation((0, 0, 90)), range(1, 9))
    ortho = deck.filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    assert np.allclose([ortho.column(c)[0] for c in ("a1", "a2", "a3")], (-1, 1, 0))
    assert np.allclose([ortho.column(c)[0] for c in ("d1", "d2", "d3")], (0, 0, 1))
    assert report.vector_cards == 1
    report.undo()
    ortho = deck.filter("*ELEMENT_SOLID_ORTHO")[0].ortho
    assert [ortho.column(c)[0] for c in ("a1", "a2", "a3")] == [1.0, 1.0, 0.0]


def test_steps_are_undone_last_first(mesh) -> None:
    start = _xyz(mesh, range(1, 11))
    nodes = selection_nodes(mesh, parts=[1, 2]).node_ids
    first = orient(mesh, translation((1, 0, 0)), nodes)
    after_first = _xyz(mesh, range(1, 11))
    second = orient(mesh, scaling((2, 2, 2)), nodes)
    second.undo()
    assert np.array_equal(_xyz(mesh, range(1, 11)), after_first)
    first.undo()
    assert np.array_equal(_xyz(mesh, range(1, 11)), start)


def test_ids_in_any_order_and_with_repeats_move_each_node_once(mesh) -> None:
    """The fast path for sorted ids is only a shortcut: the rest still works."""
    before = _xyz(mesh, range(1, 11))
    report = orient(mesh, translation((0, 0, 5)), np.array([6, 2, 2, 5, 6, 1]))
    after = _xyz(mesh, range(1, 11))
    assert report.nodes_moved == 4                           # 1, 2, 5, 6
    moved = np.isin(np.arange(1, 11), [1, 2, 5, 6])
    assert np.allclose(after[moved] - before[moved], (0, 0, 5))
    assert np.array_equal(after[~moved], before[~moved])
    assert partially_moved(mesh, [6, 2, 2, 5, 6, 1]) == report.partial


# -- the membership test the per-block passes use -----------------------------------------

@pytest.mark.parametrize("ids", [[3, 7, 100], [5], [], [10**9, 10**9 + 4]])
def test_membership_agrees_with_isin(ids) -> None:
    from HBMToolbox.DynaParser.model.geometry import membership, sorted_unique

    sorted_ids = sorted_unique(np.array(ids, dtype=np.int64))
    values = np.array([[0, 3, 5], [7, 100, 101], [-1, 10**9, 10**9 + 4]], dtype=np.int64)
    assert np.array_equal(membership(sorted_ids)(values), np.isin(values, sorted_ids))


def test_a_selection_of_many_element_blocks_is_not_slow() -> None:
    """np.isin re-sorted the selection for every block: minutes on a body model."""
    import time

    blocks = 600
    text = "*KEYWORD\n*NODE\n" + "".join(_node(n, n, 0, 0) for n in range(1, 2001))
    for b in range(blocks):
        a = 1 + (b * 3) % 1990
        text += f"*ELEMENT_SHELL\n{b + 1:8d}{1:8d}{a:8d}{a + 1:8d}{a + 2:8d}{a + 3:8d}\n"
    deck = DynaParser.read_string(text + "*END\n")
    ids = np.arange(1, 1501)
    start = time.perf_counter()
    report = orient(deck, translation((0, 1, 0)), ids)
    assert report.nodes_moved == 1500 and report.partial       # some blocks straddle 1500
    assert time.perf_counter() - start < 2.0


# -- systems=True: a whole model carries its coordinate systems and vectors -------------------

_SYSTEMS = (
    "*KEYWORD\n*NODE\n" + f"{1:8d}{0.0:16.1f}{0.0:16.1f}{0.0:16.1f}\n"
    + "*DEFINE_COORDINATE_SYSTEM\n" + f"{1:10d}{1.0:10.1f}{2.0:10.1f}{3.0:10.1f}"
    + f"{2.0:10.1f}{2.0:10.1f}{3.0:10.1f}\n{1.0:10.1f}{3.0:10.1f}{3.0:10.1f}\n"
    + "*DEFINE_COORDINATE_VECTOR\n"
    + f"{2:10d}{1.0:10.1f}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}\n"
    + "*DEFINE_VECTOR\n" + f"{3:10d}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}"
    + f"{5.0:10.1f}\n"
    + "*DEFINE_VECTOR\n" + f"{4:10d}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}"
    + f"{5.0:10.1f}{1:10d}\n*END\n")


def _fields(deck):
    return [dict(kw.values) for kw in deck.keywords if kw.keyword.startswith("*DEFINE")]


def test_systems_move_with_a_translation_and_undo_is_exact() -> None:
    deck = DynaParser.read_string(_SYSTEMS)
    was = _fields(deck)
    report = orient(deck, translation((10, 20, 30)), [1], systems=True)
    cs, cv, vec, local = [kw for kw in deck.keywords if kw.keyword.startswith("*DEFINE")]
    assert (cs.xo, cs.yo, cs.zo) == (11.0, 22.0, 33.0)
    assert (cs.xl, cs.yl, cs.zl) == (12.0, 22.0, 33.0)
    assert (cs.xp, cs.yp, cs.zp) == (11.0, 23.0, 33.0)
    assert (cv.xx, cv.yx, cv.zx, cv.xv, cv.yv, cv.zv) == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert (vec.xt, vec.yt, vec.zt, vec.xh, vec.yh, vec.zh) == (10.0, 20.0, 30.0, 10.0, 20.0, 35.0)
    assert (local.xt, local.zh) == (0.0, 5.0)                 # CID != 0: in a local system
    assert report.systems_moved == 3 and report.fixed_systems == 0
    assert "3 local system(s)/vector(s) moved" in report.summary()
    report.undo()
    assert _fields(deck) == was


def test_systems_turn_with_a_rotation() -> None:
    deck = DynaParser.read_string(_SYSTEMS)
    report = orient(deck, rotation((0, 0, 90)), [1], systems=True)
    cs, cv, vec, _local = [kw for kw in deck.keywords if kw.keyword.startswith("*DEFINE")]
    np.testing.assert_allclose([cs.xo, cs.yo, cs.zo], [-2.0, 1.0, 3.0], atol=1e-12)
    np.testing.assert_allclose([cv.xx, cv.yx, cv.zx, cv.xv, cv.yv, cv.zv],
                               [0, 1, 0, -1, 0, 0], atol=1e-12)
    np.testing.assert_allclose([vec.xh, vec.yh, vec.zh], [0, 0, 5], atol=1e-12)
    report.undo()
    assert cs.xo == 1.0 and cv.xx == 1.0


def test_without_systems_they_stay_and_are_counted() -> None:
    deck = DynaParser.read_string(_SYSTEMS)
    was = _fields(deck)
    report = orient(deck, translation((10, 0, 0)), [1])
    assert _fields(deck) == was and report.fixed_systems == 2 and report.systems_moved == 0


def test_a_parameter_in_a_system_is_refused_before_anything_moves() -> None:
    deck = DynaParser.read_string(_SYSTEMS.replace(f"{1.0:10.1f}{2.0:10.1f}{3.0:10.1f}",
                                                   f"{'&xo':>10}{2.0:10.1f}{3.0:10.1f}", 1))
    before = np.array(deck.geometry.coordinates_of([1]), copy=True)
    with pytest.raises(ValueError, match=r"DEFINE_COORDINATE_SYSTEM 1"):
        orient(deck, translation((10, 0, 0)), [1], systems=True)
    np.testing.assert_array_equal(deck.geometry.coordinates_of([1]), before)


def test_a_system_given_in_another_system_is_left_alone() -> None:
    text = _SYSTEMS.replace(f"{1.0:10.1f}{2.0:10.1f}{3.0:10.1f}{2.0:10.1f}{2.0:10.1f}{3.0:10.1f}\n",
                            f"{1.0:10.1f}{2.0:10.1f}{3.0:10.1f}{2.0:10.1f}{2.0:10.1f}{3.0:10.1f}"
                            f"{7:10d}\n", 1)
    deck = DynaParser.read_string(text)
    (cs,) = deck.filter("*DEFINE_COORDINATE_SYSTEM")
    assert cs.cidl == 7
    report = orient(deck, translation((10, 0, 0)), [1], systems=True)
    assert cs.xo == 1.0 and cs not in report.systems and report.systems_moved == 2


# -- offset_along_normals ------------------------------------------------------------------

def _block():
    nodes, nid = _grid(2)
    return _deck(nodes, solids=_hexes(2, nid)), nid


def test_surface_nodes_move_along_their_normals_and_inner_ones_stay() -> None:
    deck, nid = _block()
    asked = [nid(1, 1, 0), nid(2, 2, 2), nid(1, 1, 1)]
    was = np.array(deck.geometry.coordinates_of(asked), copy=True)
    report = offset_along_normals(deck, asked, 2.5)
    now = deck.geometry.coordinates_of(asked)
    assert np.allclose(now[0], was[0] + (0, 0, -2.5))
    assert np.allclose(now[1], was[1] + 2.5 * _unit(1, 1, 1))
    assert np.array_equal(now[2], was[2])
    assert report.nodes_moved == 2 and report.off_surface == 1 and report.distance == 2.5
    assert np.array_equal(report.matrix, np.eye(4))
    text = report.summary()
    assert "moved 2.5 along their surface normals" in text
    assert "1 node(s) off any surface stayed" in text


def test_undo_restores_every_coordinate_exactly() -> None:
    deck, nid = _block()
    every = np.array(sorted(deck.geometry.node_ids()))
    was = np.array(deck.geometry.coordinates_of(every), copy=True)
    report = offset_along_normals(deck, [nid(0, 0, 0), nid(1, 0, 0)], 0.1234567, radius=1.5)
    assert not np.array_equal(deck.geometry.coordinates_of(every), was)
    assert report.undo()
    assert np.array_equal(deck.geometry.coordinates_of(every), was)


def test_the_transition_zone_follows_the_nearest_moved_node() -> None:
    deck, nid = _block()
    far = nid(2, 0, 0)
    inner = nid(1, 0, 0)
    every = np.array(sorted(deck.geometry.node_ids()))
    was = {n: np.array(deck.geometry.coordinates_of([n])[0]) for n in every}
    moved = nid(0, 0, 0)
    report = offset_along_normals(deck, [moved], 1.0, radius=1.5)
    step = _unit(-1, -1, -1)
    assert report.transition_nodes > 0 and report.nodes_moved == 1
    assert np.allclose(deck.geometry.coordinates_of([moved])[0], was[moved] + step)
    zone = transition_zone(deck, [moved], 1.5)          # measured from where it stands now
    assert len(zone.source) == len(zone) and (zone.source == 0).all()
    at = deck.geometry.coordinates_of([inner])[0]
    assert np.linalg.norm(at - was[inner]) < 1.0 and np.allclose((at - was[inner]) @ step,
                                                                 np.linalg.norm(at - was[inner]))
    assert np.array_equal(deck.geometry.coordinates_of([far])[0], was[far])


def test_displaced_gives_the_weighted_offset_of_the_source() -> None:
    zone = Transition(np.array([5, 6]), np.array([[0.0, 0, 0], [1.0, 0, 0]]),
                      np.array([1.0, 0.5]), 2.0, np.array([1, 2]), 0.5,
                      np.array([1, 0]))
    offsets = np.array([[1.0, 0, 0], [0, 2.0, 0]])
    assert np.allclose(zone.displaced(offsets), [[0, 2.0, 0], [1.5, 0, 0]])
    assert np.allclose(zone.displaced(offsets, xyz=np.array([[9.0, 0, 0]]),
                                      where=np.array([False, True])), [[9.5, 0, 0]])
    assert len(Transition(np.array([5]), np.zeros((1, 3)), np.ones(1), 1.0,
                          np.array([1])).source) == 0


def test_offset_along_normals_refuses() -> None:
    deck, nid = _block()
    with pytest.raises(ValueError, match="finite"):
        offset_along_normals(deck, [nid(0, 0, 0)], float("nan"))
    with pytest.raises(ValueError, match="nothing"):
        offset_along_normals(deck, [], 1.0)
    with pytest.raises(ValueError, match="on a surface"):
        offset_along_normals(deck, [nid(1, 1, 1)], 1.0)
    zone = transition_zone(deck, [nid(0, 0, 0)], 1.2)
    with pytest.raises(ValueError, match="other nodes"):
        offset_along_normals(deck, [nid(2, 2, 2)], 1.0, transition=zone)
    report = offset_along_normals(deck, [nid(0, 0, 0)], 1.0, transition=zone)
    assert report.transition_nodes == len(zone)
