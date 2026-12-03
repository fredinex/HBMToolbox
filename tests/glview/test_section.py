"""The cross section's cut, worked out without a GL context.

Read off areas and lengths: a plane through a unit cube leaves a unit square
whichever way it is turned, and that is what the triangles have to add up to.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import model as M
from HBMToolbox.GlView.section import Cutter, cut

from .decks import TWO_HEXES, deck_from

CUBE = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], float)


def one(shape: int, points, conn=None, family: int = M.SOLID) -> M.Model:
    builder = M.Builder(points)
    builder.add(shape, conn if conn is not None else np.arange(len(points)), family=family)
    return builder.finish()


def area(section) -> float:
    tris = section.tris.reshape(-1, 3, 3)
    return float(0.5 * np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("offset", [0.1, 0.5, 0.9])
def test_a_cube_cut_anywhere_leaves_a_unit_square(axis, offset):
    section = cut(one(M.HEXAHEDRON, CUBE), axis, offset)
    assert area(section) == pytest.approx(1.0)
    assert np.allclose(section.tris[:, axis], offset)
    assert set(section.tri_cell) == {0}
    assert section.cells.tolist() == [0]
    # The outline is the square's four sides.
    seg = section.outline.reshape(-1, 2, 3)
    assert len(seg) == 4
    assert np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).sum() == pytest.approx(4.0)


def test_a_slanted_cut_through_a_tetrahedron():
    tet = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
    # z = 0.5 cuts the right triangle of legs 0.5: area 1/8.
    assert area(cut(one(M.TETRA, tet), 2, 0.5)) == pytest.approx(0.125)


def test_a_wedge_and_a_pyramid():
    wedge = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0),
                      (0, 0, 1), (1, 0, 1), (0, 1, 1)], float)
    assert area(cut(one(M.WEDGE, wedge), 2, 0.3)) == pytest.approx(0.5)
    # Across the triangles: x = 0.5 meets a 0.5 x 1 rectangle.
    assert area(cut(one(M.WEDGE, wedge), 0, 0.5)) == pytest.approx(0.5)
    pyramid = np.array([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 1, 2)], float)
    # Halfway up a square of side 2 is a square of side 1.
    assert area(cut(one(M.PYRAMID, pyramid), 2, 1.0)) == pytest.approx(1.0)


def test_a_shell_is_cut_to_a_segment():
    quad = np.array([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)], float)
    section = cut(one(M.QUAD, quad, family=M.SHELL), 0, 0.5)
    assert section.tris.size == 0
    seg = section.segments.reshape(-1, 2, 3)
    assert len(seg) == 1
    assert np.linalg.norm(seg[0, 1] - seg[0, 0]) == pytest.approx(1.0)
    assert section.segment_cell.tolist() == [0]


def test_what_the_plane_misses_is_not_cut():
    model = one(M.HEXAHEDRON, CUBE)
    for offset in (-0.5, 1.5):
        section = cut(model, 0, offset)
        assert section.empty and section.cells.size == 0


def test_a_plane_through_a_face_cuts_the_cell_on_its_far_side_once():
    model = deck_from(TWO_HEXES)          # stacked in z, sharing the face z = 1
    section = cut(model, 2, 1.0)
    assert section.cells.size == 1        # the upper one: on the plane is "+"
    assert area(section) == pytest.approx(1.0)
    assert len(section.tris) == 6         # a square, two triangles: no repeats


def test_the_cut_follows_the_nodes():
    model = one(M.HEXAHEDRON, CUBE)
    cutter = Cutter(model)
    assert area(cutter.cut(0, 0.5)) == pytest.approx(1.0)
    model.points = model.points * 2.0
    cutter.moved()
    assert area(cutter.cut(0, 0.5)) == pytest.approx(4.0)


def test_an_axis_is_x_y_or_z():
    with pytest.raises(ValueError):
        cut(one(M.HEXAHEDRON, CUBE), 3, 0.5)


@pytest.mark.parametrize("shift", [0.004, 0.3, 5.0])
def test_moved_nodes_cut_as_a_fresh_cutter_would(shift):
    """A small drift is tested against the widened extents, a large one makes
    them measured again: either way the cells cut are the ones a new cutter finds."""
    model = deck_from(TWO_HEXES)
    cutter = Cutter(model)
    cutter.cut(2, 1.5)
    model.points = model.points + [0.0, 0.0, shift]
    again = cutter.cut(2, 1.5)
    fresh = cut(model, 2, 1.5)
    assert sorted(again.cells) == sorted(fresh.cells)
    assert area(again) == pytest.approx(area(fresh))


def _states_of(model, n=6):
    """The model's points lifted by 0.25 a state along z."""
    return [model.points + [0.0, 0.0, 0.25 * s] for s in range(n)]


def test_cuts_worked_out_ahead_are_the_cuts_made_on_the_spot():
    from HBMToolbox.GlView.section import SectionFrames

    model = deck_from(TWO_HEXES)
    states = _states_of(model)
    frames = SectionFrames(Cutter(model), lambda s: states[s].copy(), len(states), 2, 1.5)
    frames.start()
    assert frames.wait(10) and frames.kept == len(states) and frames.error is None
    for s, points in enumerate(states):
        ahead, fresh = frames.get(s), Cutter(model).cut(2, 1.5, points)
        assert ahead.tris.dtype == np.float32
        assert sorted(ahead.cells) == sorted(fresh.cells)
        assert area(ahead) == pytest.approx(area(fresh), rel=1e-6)
    assert frames.get(None) is None and frames.get(99) is None


def test_a_scene_takes_the_cut_worked_out_for_its_state():
    from HBMToolbox.GlView.scene import Scene

    model = deck_from(TWO_HEXES)
    states = _states_of(model)
    scene = Scene(picking=False)
    scene.set_model(model)
    scene.set_section(2, 1.5)
    frames = scene.section_frames_for(lambda s: states[s].copy(), len(states))
    assert frames.wait(10)
    scene.set_points(states[3], key=3)
    assert scene.section is frames.get(3)
    scene.set_points(states[3] + 0.01)                 # points nobody cut ahead
    assert scene.section is not frames.get(3)
    scene.set_section(2, 1.0)                          # another plane: not those cuts
    assert scene.section_frames_for(lambda s: states[s].copy(), len(states)) is not frames
    scene.clear_section()
    assert scene._frames is None


def test_corner_extremes_are_the_rows_min_and_max():
    from HBMToolbox.GlView.section import _corner_extremes

    rng = np.random.default_rng(1)
    coord = rng.normal(size=50)
    for n in (3, 4, 6, 8):
        corners = rng.integers(0, 50, size=(40, n))
        low, high = _corner_extremes(coord, corners)
        np.testing.assert_array_equal(low, coord[corners].min(axis=1))
        np.testing.assert_array_equal(high, coord[corners].max(axis=1))
    low, high = _corner_extremes(coord, np.empty((0, 8), np.int64))
    assert low.size == high.size == 0


def test_a_player_waits_for_a_cut_still_being_worked_out():
    """With a section, a state's cut is the other half of it: a player asks
    section_ready and waits rather than cutting on its own thread -- and the
    one asked for is cut next."""
    import threading

    from HBMToolbox.GlView.scene import Scene

    model = deck_from(TWO_HEXES)
    states = _states_of(model)
    gate = threading.Event()

    def frame_of(s):
        if s != 0:
            gate.wait(10)
        return states[s].copy()

    scene = Scene(picking=False)
    scene.set_model(model)
    assert scene.section_ready(3), "no section: nothing to wait for"
    scene.set_section(2, 1.5)
    assert scene.section_ready(3), "no animation: nothing being cut ahead"
    frames = scene.section_frames_for(frame_of, len(states))
    assert frames.working
    assert not scene.section_ready(4)
    assert frames._cursor == 4, "the one asked for is the one cut next"
    assert scene.section_ready(None), "points nobody cut ahead"
    gate.set()
    assert frames.wait(10) and not frames.working
    assert all(scene.section_ready(s) for s in range(len(states)))
    scene.set_section(2, 1.0)                    # another plane: not waited for
    assert scene.section_ready(4)


# -- bound to the mesh (Lagrange) -------------------------------------------- #

@pytest.mark.parametrize("axis, offset", [(0, 0.5), (1, 0.25), (2, 1.5), (2, 0.7)])
def test_a_bound_cut_where_it_was_placed_is_the_fixed_one(axis, offset):
    model = deck_from(TWO_HEXES)
    cutter = Cutter(model)
    bound, fixed = cutter.lagrange(axis, offset), cutter.cut(axis, offset)
    here = bound.at(model.points)
    for name in ("tris", "outline", "segments"):
        np.testing.assert_allclose(getattr(here, name), getattr(fixed, name))
    for name in ("tri_cell", "outline_cell", "segment_cell", "cells"):
        np.testing.assert_array_equal(getattr(here, name), getattr(fixed, name))
    assert (here.axis, here.offset) == (axis, offset)


def test_a_bound_cut_moves_with_the_nodes_and_cuts_the_same_cells():
    model = deck_from(TWO_HEXES)
    bound = Cutter(model).lagrange(2, 0.7)
    shifted = bound.at(model.points + [3.0, -1.0, 2.0])
    np.testing.assert_allclose(shifted.tris[:, 2], 2.7)
    assert area(shifted) == pytest.approx(area(cut(model, 2, 0.7)))
    # Stretched along the axis the cut is no longer at the same height, but at
    # the same share of the same edges.
    stretched = model.points * [1.0, 1.0, 2.0]
    np.testing.assert_allclose(bound.at(stretched).tris[:, 2], 1.4)
    np.testing.assert_array_equal(bound.at(stretched).cells, bound.cells)


def test_a_bound_cut_is_placed_in_a_reference_of_its_own():
    model = one(M.HEXAHEDRON, CUBE)
    lifted = CUBE + [0.0, 0.0, 10.0]
    bound = Cutter(model).lagrange(2, 10.25, lifted)       # the cube where it was
    assert bound.cells.tolist() == [0]
    np.testing.assert_allclose(bound.at(model.points).tris[:, 2], 0.25)
    assert Cutter(model).lagrange(2, 0.25, lifted).empty   # it missed the lifted one


def test_a_bound_cut_of_a_warped_shell_stays_on_its_edges():
    quad = np.array([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)], float)
    model = one(M.QUAD, quad, family=M.SHELL)
    bound = Cutter(model).lagrange(0, 0.5)
    warped = quad.copy()
    warped[1:3, 0] = 4.0                                   # the far side pulled out
    seg = bound.at(warped).segments
    np.testing.assert_allclose(sorted(seg[:, 0]), [1.0, 1.0])  # a quarter along still


def test_a_scene_keeps_a_bound_cut_on_the_moving_nodes():
    from HBMToolbox.GlView.scene import Scene

    model = deck_from(TWO_HEXES)
    reference = model.points.copy()
    scene = Scene(picking=False)
    scene.set_model(model)
    scene.set_section(2, 0.7, reference=reference)
    assert scene.section_bound
    assert scene.section_frames_for(lambda s: reference, 4) is None   # none needed
    assert scene.section_ready(2)
    scene.set_points(reference + [0.0, 0.0, 5.0], key=1)
    np.testing.assert_allclose(scene.section.tris[:, 2], 5.7)
    assert scene._side_values is not None
    side = scene._side_values
    np.testing.assert_allclose(side, reference[:, 2] - scene._origin[2], atol=1e-6)
    scene._dirty.clear()
    scene.set_section(2, 0.9, reference=reference)        # moved: nothing to send
    assert scene._side_values is side and "side" not in scene._dirty
    scene.set_section(0, 0.9, reference=reference)        # another axis: sent anew
    assert "side" in scene._dirty
    scene.set_section(2, 0.7, reference=reference)
    scene.set_section(2, 0.7)                              # fixed in space again
    assert not scene.section_bound and scene._side_values is None
    assert scene.section.empty                             # the body moved past it
    with pytest.raises(ValueError):
        scene.set_section(2, 0.7, reference=reference[:-1])
    scene.set_section(2, 0.7, reference=reference)
    scene.clear_section()
    assert not scene.section_bound and scene._side_values is None
