"""The deck-to-arrays half: shapes, node mapping, part colours."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import model as M
from HBMToolbox.GlView import surface as S

from .decks import TWO_HEXES_TWO_PARTS, deck_from

# A hexahedron, and the same eight nodes written the four degenerate ways
# LS-DYNA spells the other solid shapes.
_DEGENERATE = """\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             0.0             0.0             1.0
       6             1.0             0.0             1.0
       7             1.0             1.0             1.0
       8             0.0             1.0             1.0
*PART
hex
       1       1       1
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
       2       1       1       2       3       5       5       5       5       5
       3       1       1       2       3       4       5       5       5       5
       4       1       1       2       3       3       5       6       7       7
*END
"""


def test_a_solid_takes_its_shape_from_its_distinct_nodes():
    model = deck_from(_DEGENERATE)
    # Cells come out grouped by shape rather than in the deck's order -- one
    # block of cells per shape is what keeps the connectivity rectangular --
    # so the element ids are what says which is which.
    shape_of = dict(zip(model.cell_eid.tolist(), model.types.tolist(), strict=True))
    assert shape_of == {1: M.HEXAHEDRON, 2: M.TETRA, 3: M.PYRAMID, 4: M.WEDGE}
    assert set(model.cell_family.tolist()) == {M.SOLID}


def test_a_shell_is_a_triangle_when_n4_repeats_n3_as_well_as_when_it_is_zero():
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*PART
shells
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       4
       2       1       1       2       3       0
       3       1       1       2       3       3
*END
""")
    assert model.types.tolist() == [M.QUAD, M.TRIANGLE, M.TRIANGLE]


def test_nodes_out_of_order_are_mapped_by_id_and_not_by_position():
    # *NODE descending: the inverse permutation and the rank-to-position map
    # differ here, and using the wrong one puts the element on other
    # coordinates. Element 1 must stand on (0,0,0), (1,0,0), (1,1,0).
    model = deck_from("""\
*KEYWORD
*NODE
      30             1.0             1.0             0.0
      20             1.0             0.0             0.0
      10             0.0             0.0             0.0
*PART
p
       1       1       1
*ELEMENT_SHELL
       1       1      10      20      30       0
*END
""")
    corners = model.points[model.conn[:3]]
    assert sorted(map(tuple, corners)) == [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    assert sorted(model.node_ids.tolist()) == [10, 20, 30]


def test_an_element_on_a_node_the_deck_does_not_define_is_dropped_and_reported():
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
*PART
p
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       0
       2       1       1       2     999       0
*END
""")
    assert model.n_cells == 1
    assert model.cell_eid.tolist() == [1]
    assert any("does not define" in note for note in model.notes)


def test_nodes_no_drawn_element_stands_on_are_left_out_of_the_points():
    # Node 9 belongs to nothing this viewer draws; carrying it would stretch
    # the bounds the camera frames on.
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       9           500.0           500.0           500.0
*PART
p
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       0
*END
""")
    assert model.n_nodes == 3
    assert model.bounds()[1].tolist() == [1.0, 1.0, 0.0]


def test_primer_colours_are_read_and_uncoloured_parts_still_differ():
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
$PR_PART_COL 1 7dc25560
*PART
coloured
       1       1       1
*PART
plain
       2       1       1
*ELEMENT_SHELL
       1       1       1       2       3       0
       2       2       1       2       3       0
*END
""")
    assert model.part_rgb[1] == (64, 128, 176)
    assert model.part_rgb[2] != model.part_rgb[1]
    assert model.part_name[1] == "coloured"


def test_cell_rgb_gives_every_cell_its_part_colour():
    model = deck_from(_DEGENERATE)
    rgb = model.cell_rgb()
    assert rgb.shape == (4, 3)
    assert rgb.dtype == np.uint8
    assert {tuple(row) for row in rgb} == {model.part_rgb[1]}


#: A shell degenerated to a triangle four ways: the usual repeat of N3, a
#: zeroed N4, and the two spellings that repeat another corner instead.
_DEGENERATE_SHELLS = """\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*PART
plate
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       3
       2       1       1       2       3       0
       3       1       1       2       3       1
       4       1       1       2       3       2
       5       1       1       2       3       4
*END
"""


def test_a_shell_degenerated_on_any_corner_is_a_triangle():
    """LS-DYNA's convention is to repeat N3, and a deck that repeats another
    corner used to come through as a quadrilateral with a doubled corner --
    two triangles of which one has no area, drawn and pickable and standing
    for an element that is not in the deck."""
    model = deck_from(_DEGENERATE_SHELLS)
    kinds = dict(zip(model.cell_eid.tolist(), model.types.tolist(), strict=True))
    for eid in (1, 2, 3, 4):
        assert kinds[eid] == M.TRIANGLE, f"element {eid} is a triangle"
    assert kinds[5] == M.QUAD, "and a real quadrilateral still is one"


def test_a_part_with_no_colour_is_grey_rather_than_a_neighbour_s_colour():
    """`searchsorted` answers where a pid *would* go, so a part missing from
    the palette used to come back wearing the colour of the part next to it --
    a near-miss that reads as two parts sharing a colour, which is exactly the
    thing colouring by part is for."""
    model = M.Model()
    model.types = np.array([M.TRIANGLE, M.TRIANGLE], np.uint8)
    model.cell_pid = np.array([7, 3], np.int32)
    model.part_rgb = {3: (10, 20, 30)}

    rgb = model.cell_rgb()
    assert tuple(rgb[1]) == (10, 20, 30), "the part that has a colour keeps it"
    assert tuple(rgb[0]) == tuple(np.asarray(M.Model.UNCOLOURED, np.uint8))


def test_cells_with_no_palette_at_all_are_grey_rather_than_an_index_error():
    model = M.Model()
    model.types = np.array([M.TRIANGLE], np.uint8)
    model.cell_pid = np.array([7], np.int32)
    assert tuple(model.cell_rgb()[0]) == tuple(
        np.asarray(M.Model.UNCOLOURED, np.uint8))


def test_an_empty_deck_answers_a_unit_box_rather_than_infinities():
    empty = M.Model()
    assert empty.n_cells == 0
    assert empty.bounds().tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


@pytest.mark.parametrize("shape,corners", sorted(M.CORNERS.items()))
def test_every_shape_declares_its_corner_count(shape, corners):
    assert corners == M.CORNERS[shape]


# --------------------------------------------------------------------------- #
# Reading part of a deck
# --------------------------------------------------------------------------- #

def test_asking_for_some_parts_gives_the_same_cells_as_filtering_afterwards():
    """A criterion shows the brain, not the body. Filtering at the source has
    to answer exactly what filtering the whole model would have, or the view
    is not the same view built faster -- it is a different one."""
    whole = deck_from(TWO_HEXES_TWO_PARTS)
    part = M.build(_deck(TWO_HEXES_TWO_PARTS), part_ids=[2])

    kept = whole.cell_pid == 2
    assert part.n_cells == int(kept.sum()) == 1
    assert part.cell_eid.tolist() == whole.cell_eid[kept].tolist()
    assert part.part_ids == [2]
    assert part.missing_parts == []


def test_only_the_points_the_kept_cells_stand_on_survive():
    # Framing the camera on the whole deck's nodes would pull it back past
    # what is on screen, which is the reason build() compacts points at all.
    whole = deck_from(TWO_HEXES_TWO_PARTS)
    part = M.build(_deck(TWO_HEXES_TWO_PARTS), part_ids=[2])
    assert part.n_nodes == 8 < whole.n_nodes


def test_a_part_the_deck_does_not_have_is_reported_and_not_raised_over():
    # An include that was not loaded is a thing to say, not a thing to stop for.
    model = M.build(_deck(TWO_HEXES_TWO_PARTS), part_ids=[2, 4242])
    assert model.missing_parts == [4242]
    assert model.n_cells == 1
    assert any("4242" in note for note in model.notes)


def test_asking_for_no_parts_at_all_is_an_empty_model_rather_than_an_error():
    model = M.build(_deck(TWO_HEXES_TWO_PARTS), part_ids=[4242])
    assert model.n_cells == 0
    assert model.missing_parts == [4242]


# --------------------------------------------------------------------------- #
# Building a model from arrays
# --------------------------------------------------------------------------- #

def _deck(text):
    """The parsed deck behind *text* -- :func:`M.build` takes one, not a Model."""
    from HBMToolbox import DynaParser

    return DynaParser.read_string(text)


_CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)


def test_a_model_can_be_built_without_a_deck():
    # The door in for anything that is not a keyword deck: a d3plot, a mesh
    # another tool made, a test that wants one hexahedron and no parser.
    builder = M.Builder(_CUBE)
    builder.add(M.HEXAHEDRON, np.arange(8).reshape(1, 8), part_id=7)
    model = builder.finish(name="by hand")

    assert model.name == "by hand"
    assert model.n_cells == 1 and model.n_nodes == 8
    assert model.types.tolist() == [M.HEXAHEDRON]
    assert model.part_ids == [7]
    assert model.offsets.tolist() == [0, 8]
    from HBMToolbox.GlView import surface as S
    assert S.extract(model).n_tris == 12, "six faces, two triangles each"


def test_blocks_of_different_shapes_add_up_to_one_model():
    builder = M.Builder(_CUBE)
    builder.add(M.HEXAHEDRON, np.arange(8).reshape(1, 8), part_id=1)
    builder.add(M.QUAD, np.array([[4, 5, 6, 7]]), part_id=2, family=M.SHELL)
    model = builder.finish()

    assert model.types.tolist() == [M.HEXAHEDRON, M.QUAD]
    assert model.cell_family.tolist() == [M.SOLID, M.SHELL]
    assert model.part_ids == [1, 2]
    assert model.offsets.tolist() == [0, 8, 12]


def test_elements_are_numbered_on_across_blocks_when_no_ids_are_given():
    # A mesh with no ids of its own still has to be able to say which element
    # was picked, and two blocks must not both start at one.
    builder = M.Builder(_CUBE)
    builder.add(M.QUAD, np.array([[0, 1, 2, 3]]))
    builder.add(M.QUAD, np.array([[4, 5, 6, 7], [0, 1, 5, 4]]))
    assert builder.finish().cell_eid.tolist() == [1, 2, 3]


def test_element_ids_and_part_ids_can_be_given_per_cell():
    builder = M.Builder(_CUBE)
    builder.add(M.QUAD, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
                part_ids=[3, 9], element_ids=[100, 200])
    model = builder.finish()
    assert model.cell_pid.tolist() == [3, 9]
    assert model.cell_eid.tolist() == [100, 200]


def test_parts_with_no_colour_given_still_come_out_telling_apart():
    builder = M.Builder(_CUBE)
    builder.add(M.QUAD, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), part_ids=[1, 2])
    model = builder.finish(colors={1: (10, 20, 30)})
    assert model.part_rgb[1] == (10, 20, 30)
    assert model.part_rgb[2] != model.part_rgb[1]


def test_points_are_numbered_from_one_when_no_node_ids_are_given():
    builder = M.Builder(_CUBE)
    builder.add(M.HEXAHEDRON, np.arange(8).reshape(1, 8))
    assert builder.finish().node_ids.tolist() == list(range(1, 9))


def test_given_node_ids_are_what_a_pick_reports():
    builder = M.Builder(_CUBE, node_ids=[11, 22, 33, 44, 55, 66, 77, 88])
    builder.add(M.HEXAHEDRON, np.arange(8).reshape(1, 8))
    assert builder.finish().node_ids.tolist() == [11, 22, 33, 44, 55, 66, 77, 88]


def test_node_ids_that_do_not_match_the_points_are_refused():
    with pytest.raises(ValueError, match="node ids"):
        M.Builder(_CUBE, node_ids=[1, 2, 3])


def test_connectivity_that_points_outside_the_points_is_refused():
    # searchsorted-style silence is what the deck path goes to trouble to
    # avoid; the array path has no ids to verify against, so it checks bounds.
    builder = M.Builder(_CUBE)
    with pytest.raises(ValueError, match="outside"):
        builder.add(M.HEXAHEDRON, np.array([[0, 1, 2, 3, 4, 5, 6, 99]]))


def test_a_builder_with_nothing_added_says_so():
    model = M.Builder(_CUBE).finish()
    assert model.n_cells == 0
    assert any("no cells" in note for note in model.notes)


# --------------------------------------------------------------------------- #
# Beams
# --------------------------------------------------------------------------- #

def test_a_beam_is_a_line_on_its_own_two_end_nodes():
    # N3 is the orientation node, not a corner -- drawing to it would stretch
    # the line off the element's own ends.
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             0.0             1.0             0.0
*PART
strut
       1       1       1
*ELEMENT_BEAM
       1       1       1       2       3
*END
""")
    assert model.types.tolist() == [M.LINE]
    assert model.cell_family.tolist() == [M.BEAM]
    assert model.n_nodes == 2, "the orientation node stands on no drawn cell"


def test_shells_and_beams_in_one_deck_both_come_through():
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*PART
plate
       1       1       1
*PART
edge
       2       1       1
*ELEMENT_SHELL
       1       1       1       2       3       4
*ELEMENT_BEAM
       2       2       1       2       0
*END
""")
    kinds = dict(zip(model.cell_eid.tolist(), model.types.tolist(), strict=True))
    families = dict(zip(model.cell_eid.tolist(), model.cell_family.tolist(), strict=True))
    assert kinds == {1: M.QUAD, 2: M.LINE}
    assert families == {1: M.SHELL, 2: M.BEAM}


def test_a_discrete_element_is_a_spring_not_a_beam():
    # Same two nodes a beam stands on, but its own shape and family: what
    # lets the view draw it as a spring and a pick tell the two apart.
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
*PART
spring
       1       1       1
*ELEMENT_DISCRETE
       7       1       1       2       0             1.0       0             0.0
*END
""")
    assert model.types.tolist() == [M.SPRING]
    assert model.cell_family.tolist() == [M.DISCRETE]
    assert model.cell_eid.tolist() == [7]
    assert M.FAMILY_NAME[M.DISCRETE] == "discrete"
    surface = S.extract(model)
    assert surface.lines.tolist() == [[0, 1]]


def test_a_deck_of_nothing_but_beams_still_frames_on_its_own_nodes():
    model = deck_from("""\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
*PART
strut
       1       1       1
*ELEMENT_BEAM
       1       1       1       2       0
*END
""")
    assert model.n_cells == 1
    assert model.bounds().tolist() == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def test_a_vertex_cloud_is_built_the_same_way_as_any_other_block():
    # The door a viewer's node cloud (a d3plot with no mesh) walks
    # through: no deck, one point per cell.
    builder = M.Builder(_CUBE, node_ids=[10, 20, 30, 40, 50, 60, 70, 80])
    builder.add(M.VERTEX, np.arange(8).reshape(8, 1), part_id=9, family=M.NODE)
    model = builder.finish(name="nodes")

    assert model.n_cells == 8
    assert set(model.types.tolist()) == {M.VERTEX}
    assert set(model.cell_family.tolist()) == {M.NODE}
    assert model.node_ids[model.conn.ravel()].tolist() == \
        [10, 20, 30, 40, 50, 60, 70, 80]


@pytest.mark.parametrize("family, nodes, expected", [
    ("shell", [1, 2, 3, 4], (M.QUAD, [1, 2, 3, 4])),
    ("shell", [1, 2, 3, 3], (M.TRIANGLE, [1, 2, 3])),        # N3 repeated
    ("shell", [1, 2, 3, 0], (M.TRIANGLE, [1, 2, 3])),        # N4 left out
    ("shell", [1, 2, 3, 1], (M.TRIANGLE, [1, 2, 3])),        # another corner repeated
    ("solid", [1, 2, 3, 4, 5, 6, 7, 8], (M.HEXAHEDRON, [1, 2, 3, 4, 5, 6, 7, 8])),
    ("solid", [1, 2, 3, 4, 4, 4, 4, 4], (M.TETRA, [1, 2, 3, 4])),
    ("solid", [1, 2, 3, 3, 5, 6, 7, 7], (M.WEDGE, [1, 2, 3, 5, 6, 7])),
    ("solid", [1, 2, 3, 4, 5, 5, 6, 6], (M.WEDGE, [1, 2, 5, 4, 3, 6])),  # LS-DYNA's
    ("solid", [1, 2, 3, 4, 5, 6, 5, 6], None),                # 6 nodes, no wedge
    ("beam", [1, 2, 9], (M.LINE, [1, 2])),
    ("discrete", [1, 2], (M.SPRING, [1, 2])),
])
def test_one_row_is_read_the_way_the_block_is(family, nodes, expected):
    assert M.row_corners(family, nodes) == expected


def test_colouring_one_part_leaves_the_fallback_colours_of_the_others():
    """The fallback colour goes by a part's place among all parts: giving one
    part a $PR_PART_COL (the viewer's part menu does) moves no other colour."""
    from HBMToolbox import DynaParser
    from HBMToolbox.GlView.model import part_colors
    from HBMToolbox.Tools.primer_color import rgb_to_primer_color

    text = "*KEYWORD\n" + "".join(
        f"*PART\np{pid}\n{pid:10d}{1:10d}{1:10d}\n" for pid in (1, 2, 3, 4)) + "*END\n"
    deck = DynaParser.read_string(text)
    before, _ = part_colors(deck)
    deck.part(2).color = rgb_to_primer_color(208, 48, 48)
    after, _ = part_colors(deck)
    assert after[2] == (208, 48, 48)
    assert {p: after[p] for p in (1, 3, 4)} == {p: before[p] for p in (1, 3, 4)}


def test_the_fallback_colours_are_those_of_parts_with_no_code():
    """fallback_colors gives every *PART the colour part_colors gives it with
    no $PR_PART_COL -- also for a part that has one."""
    from HBMToolbox import DynaParser
    from HBMToolbox.GlView.model import fallback_colors, part_colors
    from HBMToolbox.Tools.primer_color import rgb_to_primer_color

    text = "*KEYWORD\n" + "".join(
        f"*PART\np{pid}\n{pid:10d}{1:10d}{1:10d}\n" for pid in (5, 2, 9)) + "*END\n"
    deck = DynaParser.read_string(text)
    plain, _ = part_colors(deck)
    deck.part(2).color = rgb_to_primer_color(208, 48, 48)
    assert fallback_colors(deck) == plain


# Four quads in a row, two per part: 1 | 2 || 3 | 4.
_STRIP = """\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             2.0             0.0             0.0
       4             3.0             0.0             0.0
       5             4.0             0.0             0.0
       6             0.0             1.0             0.0
       7             1.0             1.0             0.0
       8             2.0             1.0             0.0
       9             3.0             1.0             0.0
      10             4.0             1.0             0.0
*PART
left
       1       1       1
*PART
right
       2       1       1
*ELEMENT_SHELL
       1       1       1       2       7       6
       2       1       2       3       8       7
       3       2       3       4       9       8
       4       2       4       5      10       9
*END
"""


def test_adjacent_cells_are_one_ring_of_node_neighbours():
    model = deck_from(_STRIP)
    cell = {int(e): i for i, e in enumerate(model.cell_eid)}
    eids = lambda mask: sorted(int(e) for e in model.cell_eid[mask])  # noqa: E731
    assert eids(model.adjacent_cells([cell[1]])) == [2]
    both = np.zeros(model.n_cells, bool)
    both[[cell[1], cell[2]]] = True
    assert eids(model.adjacent_cells(both)) == [3]          # across the part boundary
    assert eids(model.adjacent_cells([cell[3]])) == [2, 4]
    assert not model.adjacent_cells(np.zeros(model.n_cells, bool)).any()


def test_adjacent_cells_reach_across_links():
    """A link (a tied contact's node and a corner it is tied to) counts as a
    shared node, either way round."""
    model = deck_from(_STRIP)
    cell = {int(e): i for i, e in enumerate(model.cell_eid)}
    row = {int(n): i for i, n in enumerate(model.node_ids)}
    eids = lambda mask: sorted(int(e) for e in model.cell_eid[mask])  # noqa: E731
    links = np.array([[row[5], row[1]]])               # the strip's two far ends
    assert eids(model.adjacent_cells([cell[1]], links)) == [2, 4]
    assert eids(model.adjacent_cells([cell[4]], links)) == [1, 3]
    assert eids(model.adjacent_cells([cell[2]], links)) == [1, 3]   # not reached
    assert eids(model.adjacent_cells([cell[1]], np.empty((0, 2), int))) == [2]
    new, through = model.adjacent_cells([cell[1]], links, split=True)
    assert eids(new) == [2, 4] and eids(through) == [4]     # 4 only by the link
    new, through = model.adjacent_cells([cell[1]], None, split=True)
    assert eids(new) == [2] and not through.any()


def test_adjacent_cells_of_nothing_is_nothing():
    model = deck_from(_STRIP)
    assert not model.adjacent_cells([]).any()


def test_concat_puts_two_models_side_by_side_with_their_own_points():
    one = deck_from(TWO_HEXES_TWO_PARTS)
    two = deck_from(TWO_HEXES_TWO_PARTS)
    two.points = two.points + 10.0
    # The second deck's part 1 gets another number; its part 2 keeps its own.
    both = M.concat([one, two], part_keys=[{}, {1: -1}])
    assert both.n_nodes == one.n_nodes + two.n_nodes
    assert both.n_cells == one.n_cells + two.n_cells
    np.testing.assert_array_equal(both.node_ids[one.n_nodes:], two.node_ids)
    # The second model's cells stand on the second model's points.
    first = both.offsets[one.n_cells]
    assert both.conn[first:].min() >= one.n_nodes
    np.testing.assert_allclose(both.points[both.conn[first:]], two.points[two.conn])
    np.testing.assert_array_equal(both.cell_eid, np.concatenate([one.cell_eid, two.cell_eid]))
    tail = both.cell_pid[one.n_cells:]
    np.testing.assert_array_equal(tail, np.where(two.cell_pid == 1, -1, two.cell_pid))
    assert both.part_ids == sorted({-1, *one.part_ids})
    assert both.part_rgb[-1] == two.part_rgb[1] and both.part_name[-1] == two.part_name[1]
    # Drawable: the surface of both is the surfaces of each.
    assert S.extract(both).tris.shape[0] == 2 * S.extract(one).tris.shape[0]


def test_concat_of_one_model_is_that_model():
    one = deck_from(TWO_HEXES_TWO_PARTS)
    same = M.concat([one])
    for name in ("node_ids", "points", "offsets", "conn", "types", "cell_pid", "cell_eid"):
        np.testing.assert_array_equal(getattr(same, name), getattr(one, name))
    assert same.part_ids == one.part_ids and same.part_rgb == one.part_rgb


def test_concat_wants_a_key_map_per_model():
    one = deck_from(TWO_HEXES_TWO_PARTS)
    with pytest.raises(ValueError):
        M.concat([one, one], part_keys=[{}])


def test_part_ids_and_materials_written_as_parameters_are_resolved():
    """A *PART whose PID and MID are &parameters is coloured and grouped by
    material under the ids they stand for."""
    from HBMToolbox import DynaParser
    from HBMToolbox.GlView.model import part_colors, part_materials

    text = ("*KEYWORD\n*PARAMETER\nI pa      1\nI ma      5\n"
            "*PART\na\n       &pa         1       &ma\n"
            "*PART\nb\n         2         1         5\n*END\n")
    deck = DynaParser.read_string(text)
    colours, names = part_colors(deck)
    assert set(colours) == {1, 2} and names[1] == "a"
    assert part_materials(deck) == {1: 5, 2: 5}
