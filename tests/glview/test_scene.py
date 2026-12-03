"""The renderer and the picker, through a real GL context.

Offscreen, so this runs in a plain ``pytest`` with no display -- but it is the
actual driver, the actual shaders and the actual framebuffer. Every assertion
below is read off rendered pixels or off a pick the GPU answered, and not off
what the scene believes it did.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import offscreen
from HBMToolbox.GlView import scene as scene_mod
from HBMToolbox.GlView import surface as surface_mod
from HBMToolbox.GlView.picking import Picker

from .decks import TWO_HEXES, TWO_HEXES_TWO_PARTS, deck_from, nodes

WIDTH, HEIGHT = 240, 180


@pytest.fixture
def context():
    try:
        with offscreen.OffscreenContext(WIDTH, HEIGHT) as ctx:
            yield ctx
    except offscreen.OffscreenError as exc:
        pytest.skip(f"no offscreen GL here: {exc}")


def built(context, deck_text: str, view: str = "top"):
    """A scene showing *deck_text*, framed, drawn once."""
    model = deck_from(deck_text)
    scene = scene_mod.Scene()
    scene.initialise()
    scene.set_model(model, surface_mod.extract(model))
    scene.camera.set_standard_view(view)
    scene.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
    scene.axes.visible = False              # it would sit in the corner reading
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    return scene, model


def centre_pixel(context) -> np.ndarray:
    return context.read()[HEIGHT // 2, WIDTH // 2].astype(int)


def is_white(pixel) -> bool:
    return bool(np.min(pixel) >= 250)


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def test_the_ground_is_white_and_the_model_is_not(context):
    scene, _ = built(context, TWO_HEXES)
    image = context.read()
    assert is_white(image[2, 2]), "the corner should be background"
    assert not is_white(centre_pixel(context)), "the model should be in the middle"


def test_a_part_is_drawn_in_the_colour_the_deck_gives_it(context):
    scene, model = built(context, TWO_HEXES)
    base = np.array(model.part_rgb[1], float)
    lit = centre_pixel(context).astype(float)
    # Lit, so darker than the part colour, but the same hue: the ratios
    # between the channels survive a multiply by one number.
    scale = lit.sum() / max(base.sum(), 1e-9)
    assert 0.2 < scale < 1.05
    assert lit == pytest.approx(base * scale, abs=6)


def test_an_empty_scene_still_draws_a_white_field(context):
    scene = scene_mod.Scene()
    scene.initialise()
    scene.axes.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert is_white(centre_pixel(context))


def test_the_triad_is_drawn_in_the_corner_and_goes_away_when_told(context):
    scene, _ = built(context, TWO_HEXES)
    without = context.read().copy()             # the fixture drew with it off
    scene.axes.visible = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    with_triad = context.read()

    changed = np.argwhere((without != with_triad).any(axis=2))
    assert len(changed) > 100, "turning the triad on should change the picture"
    # And change it only in its own corner: bottom left, within a square of
    # the declared size plus its margin.
    from HBMToolbox.GlView.axes import MARGIN, SIZE

    assert changed[:, 0].min() >= HEIGHT - SIZE - MARGIN
    assert changed[:, 1].max() <= SIZE + MARGIN

    # Red, green and blue arrows: each channel dominates somewhere in there.
    corner = with_triad[HEIGHT - SIZE - MARGIN:, :SIZE + MARGIN]
    coloured = corner[~np.all(corner >= 250, axis=2)].astype(int)
    for channel in range(3):
        others = [c for c in range(3) if c != channel]
        assert (coloured[:, channel] > coloured[:, others].max(axis=1) + 40).any(), \
            f"no arrow is mainly channel {channel}"


def test_the_triad_draws_its_arrows_whatever_blending_it_finds(context):
    """The arrows go through a framebuffer of their own and are laid over the
    picture by the alpha they leave there -- so a blend state someone else left
    on (a host's own drawing) must not keep that alpha from being written."""
    from HBMToolbox.GlView.axes import MARGIN, SIZE
    from OpenGL import GL

    scene, _ = built(context, TWO_HEXES)
    scene.axes.visible = True
    scene.axes.set_labels(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    clean = context.read().copy()
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFuncSeparate(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
    scene.draw(WIDTH, HEIGHT)
    GL.glDisable(GL.GL_BLEND)
    corner = slice(HEIGHT - SIZE - MARGIN, None), slice(None, SIZE + MARGIN)
    assert np.array_equal(context.read()[corner], clean[corner])


def test_the_triad_names_its_arrows_without_a_host_drawing_the_letters(context):
    """X, Y and Z come with the scene (the built-in font), so a host that never
    calls ``axes.set_labels`` still has a labelled triad."""
    from HBMToolbox.GlView.axes import COLOURS, MARGIN, SIZE, axis_labels

    atlas = axis_labels()
    cell = atlas.shape[0]
    assert atlas.shape == (cell, 3 * cell, 4)
    for axis, colour in enumerate(COLOURS):
        ink = atlas[:, axis * cell:(axis + 1) * cell]
        drawn = ink[ink[..., 3] == 255, :3]
        assert len(drawn), f"cell {axis} is blank"
        assert (drawn == [round(255 * c) for c in colour]).all()

    scene, _ = built(context, TWO_HEXES)
    scene.axes.visible = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    labelled = context.read().copy()
    scene.axes.set_labels(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    bare = context.read()
    changed = np.argwhere((labelled != bare).any(axis=2))
    assert len(changed) > 20, "the letters should show on the triad"
    assert changed[:, 0].min() >= HEIGHT - SIZE - MARGIN
    assert changed[:, 1].max() <= SIZE + MARGIN


# --------------------------------------------------------------------------- #
# Picking
# --------------------------------------------------------------------------- #

def test_a_pick_names_the_element_the_deck_has_at_that_spot(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    hit = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert hit is not None
    # Looking down +z at a stack of two: the upper hexahedron is element 2,
    # and it is part 2.
    assert hit.element_id == 2
    assert hit.part_id == 2
    assert hit.family_name == "solid"


def test_a_pick_on_the_background_finds_nothing(context):
    scene, _ = built(context, TWO_HEXES)
    picker = Picker(scene)
    assert picker.at(3, 3, WIDTH, HEIGHT, radius=0) is None


def test_the_node_a_pick_reports_is_the_nearest_corner_of_what_was_hit(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    # Aim at the projected position of one particular node of the top face,
    # and ask for the node there.
    top_face = [8, 9, 10, 11]                       # point indices of z = 2
    for point in top_face:
        x, y, _ = scene.camera.project(model.points[point:point + 1], WIDTH, HEIGHT)
        # A pixel inwards, so the read lands on the model and not just off it.
        towards = np.array([WIDTH / 2 - x[0], HEIGHT / 2 - y[0]])
        towards /= max(np.linalg.norm(towards), 1e-9)
        at = (int(round(x[0] + towards[0] * 3)), int(round(y[0] + towards[1] * 3)))
        hit = picker.at(at[0], at[1], WIDTH, HEIGHT)
        assert hit is not None
        assert hit.node_id == int(model.node_ids[point]), f"at point {point}"


def test_a_box_pick_reaches_through_the_model(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    # The whole viewport: both hexahedra are in it, though only one of them
    # is visible from here. A rubber band must catch what is behind.
    cells = picker.cells_in_box((0, 0, WIDTH, HEIGHT), WIDTH, HEIGHT)
    assert sorted(model.cell_eid[cells].tolist()) == [1, 2]
    assert sorted(picker.parts_in_box((0, 0, WIDTH, HEIGHT), WIDTH, HEIGHT)) == [1, 2]


def test_a_box_over_nothing_picks_nothing(context):
    scene, _ = built(context, TWO_HEXES)
    picker = Picker(scene)
    assert picker.cells_in_box((0, 0, 2, 2), WIDTH, HEIGHT).size == 0


# --------------------------------------------------------------------------- #
# Hiding
# --------------------------------------------------------------------------- #

def test_hiding_the_near_part_shows_the_one_behind_it(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    near = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert near.part_id == 2

    scene.set_visible(scene.cells_of_part(2), False)
    context.bind()
    scene.draw(WIDTH, HEIGHT)

    assert not is_white(centre_pixel(context)), "the lower part should show now"
    behind = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert behind is not None and behind.part_id == 1


def test_hiding_an_element_inside_a_part_leaves_a_closed_surface(context):
    """The reason the surface is re-extracted rather than merely masked.

    Two hexahedra of *one* part share a face, which is interior and is not
    drawn. Hide one of them and that face is on the outside: without the
    re-extraction the survivor would be a shell open at the top, and one
    could see straight through it.
    """
    scene, model = built(context, TWO_HEXES, view="top")
    assert scene.surface.n_tris == 20            # ten quadrilaterals, no lid

    scene.set_visible(np.array([1]), False)      # the upper hexahedron
    assert scene.surface.n_tris == 12            # six faces, closed again

    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not is_white(centre_pixel(context)), "the new top face should be there"


def test_showing_everything_again_puts_the_model_back(context):
    scene, model = built(context, TWO_HEXES)
    before = scene.surface.n_tris
    scene.set_visible(np.array([0, 1]), False)
    assert scene.surface.n_tris == 0
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert is_white(centre_pixel(context))

    scene.show_all()
    assert scene.surface.n_tris == before
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not is_white(centre_pixel(context))


def test_a_hidden_cell_cannot_be_picked(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    scene.set_visible(scene.cells_of_part(2), False)
    box = (0, 0, WIDTH, HEIGHT)
    assert sorted(picker.parts_in_box(box, WIDTH, HEIGHT).tolist()) == [1]


def test_the_element_mesh_is_off_until_it_is_asked_for(context):
    scene, _ = built(context, TWO_HEXES)
    assert scene.show_edges is False
    plain = context.read().copy()

    scene.show_edges = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    meshed = context.read()
    assert not np.array_equal(plain, meshed), "the mesh should show"

    scene.show_edges = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(context.read(), plain), "and go away again"


def test_the_mesh_draws_dark_lines_over_the_surface_and_not_through_it(context):
    # Looking down at a stack of two hexahedra: the line across the middle of
    # the top face is the shared edge of the two elements, and it has to be
    # visible *on* the face rather than buried in it.
    scene, model = built(context, TWO_HEXES, view="top")
    scene.show_edges = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    image = context.read().astype(int)

    from HBMToolbox.GlView.scene import EDGE_COLOUR

    wanted = np.array(EDGE_COLOUR) * 255
    close = (np.abs(image - wanted).max(axis=2) < 30)
    assert close.sum() > 50, "no dark lines were drawn"
    # And they are inside the picture, not a border round the outside.
    rows, cols = np.nonzero(close)
    assert rows.min() > 2 and cols.min() > 2


def test_hiding_an_element_takes_its_lines_with_it(context):
    # Isometric, not from the top: seen straight down, the lower element's
    # top face lands on exactly the same pixels as the upper one's, so the
    # picture would be identical however right the answer was.
    scene, _ = built(context, TWO_HEXES, view="iso")
    scene.show_edges = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    before = context.read().copy()

    scene.set_visible(np.array([1]), False)
    assert scene.surface.n_edges == 12, "one hexahedron, twelve edges"
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not np.array_equal(before, context.read())


# --------------------------------------------------------------------------- #
# Hiding a whole part, apart from what is blanked inside it
# --------------------------------------------------------------------------- #

def test_hiding_a_part_shows_what_is_behind_it_without_reextracting(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    before = scene.surface.n_tris
    picker = Picker(scene)
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2

    scene.set_part_visible([2], False)
    assert scene.surface.n_tris == before, "no re-extraction for a hidden part"
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not is_white(centre_pixel(context)), "the lower part should show now"
    behind = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert behind is not None and behind.part_id == 1


def test_drawn_differs_from_visible_for_a_hidden_part(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS)
    cells = scene.cells_of_part(2)
    scene.set_part_visible([2], False)
    assert scene.visible()[cells].all(), "blanking is untouched"
    assert not scene.drawn()[cells].any(), "but nothing of it is drawn"


def test_hiding_a_part_keeps_its_own_blanking_intact_when_shown_again(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS)
    part2 = scene.cells_of_part(2)
    scene.set_visible(part2[:1], False)           # blank one element of part 2
    blanked_tris = scene.surface.n_tris

    scene.set_part_visible([2], False)
    assert scene.surface.n_tris == blanked_tris, "hiding the part re-extracts nothing"
    scene.set_part_visible([2], True)
    assert scene.surface.n_tris == blanked_tris, "and showing it again re-extracts nothing"
    assert not scene.visible()[part2[:1]].any(), "the element blanked earlier still is"


def test_a_hidden_part_cannot_be_clicked(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    scene.set_part_visible([2], False)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    hit = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert hit is not None and hit.part_id == 1, "the id pass discards it too"


def test_a_hidden_part_is_left_out_of_a_box_pick(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    box = (0, 0, WIDTH, HEIGHT)
    scene.set_part_visible([2], False)
    assert sorted(picker.parts_in_box(box, WIDTH, HEIGHT).tolist()) == [1]
    assert sorted(model.cell_pid[picker.cells_in_box(box, WIDTH, HEIGHT)]
                 .tolist()) == [1]


def test_a_hidden_part_s_nodes_are_left_out_of_a_box_pick(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    box = (0, 0, WIDTH, HEIGHT)
    with_both = set(picker.nodes_in_box(box, WIDTH, HEIGHT).tolist())

    scene.set_part_visible([2], False)
    only_one = set(picker.nodes_in_box(box, WIDTH, HEIGHT).tolist())
    assert only_one < with_both, "the hidden part's own nodes should drop out"


def test_showing_a_part_that_was_never_hidden_changes_nothing(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS)
    before = scene.flags.copy()
    scene.set_part_visible([1], True)
    assert scene.flags.tolist() == before.tolist()


def test_hiding_a_part_that_is_not_in_the_model_is_a_quiet_no_op(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS)
    before = scene.flags.copy()
    scene.set_part_visible([4242], False)
    assert scene.flags.tolist() == before.tolist()


def test_set_part_visible_on_an_empty_scene_does_not_raise(context):
    scene = scene_mod.Scene()
    scene.initialise()
    scene.set_part_visible([1], False)             # no model at all


# --------------------------------------------------------------------------- #
# Beams and bare nodes
# --------------------------------------------------------------------------- #

def _beam_deck(y1=1.0):
    from .decks import nodes

    # Along y, not x: the "front" view looks down -x, and a beam along the
    # line of sight would project onto a single point instead of a line.
    return f"""\
*KEYWORD
{nodes((0.0, 0.0, 0.0), (0.0, y1, 0.0))}
*PART
strut
       1       1       1
*ELEMENT_BEAM
       1       1       1       2       0
*END
"""


def test_a_beam_only_model_is_drawn_in_its_part_colour(context):
    scene, model = built(context, _beam_deck(), view="front")
    image = context.read().astype(int)
    base = np.array(model.part_rgb[1])
    close = (np.abs(image - base).max(axis=2) < 10)
    assert close.sum() > 0, "no beam pixel found"


def test_hiding_a_beam_makes_it_go_away(context):
    scene, _ = built(context, _beam_deck(), view="front")
    shown = context.read().copy()
    assert not is_white(shown), "the beam must have been drawn first"

    scene.set_visible(np.array([0]), False)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert is_white(context.read())

    scene.show_all()
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(shown, context.read()), "back exactly as it was"


def test_a_scene_with_only_beams_is_not_taken_for_an_empty_one(context):
    # `draw()`'s "nothing to show" branch is keyed off triangles; a model of
    # nothing but lines must not fall into it and skip drawing them.
    scene, _ = built(context, _beam_deck(), view="front")
    assert scene.surface.n_tris == 0 and scene.surface.n_lines == 1
    assert not is_white(context.read()), "the beam should be somewhere in the picture"


def test_a_vertex_cloud_is_drawn_as_points(context):
    from HBMToolbox.GlView import model as M
    from HBMToolbox.GlView import surface as S

    builder = M.Builder(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                                  [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
    builder.add(M.VERTEX, np.arange(4).reshape(4, 1), part_id=1, family=M.NODE)
    model = builder.finish(colors={1: (60, 110, 190)})

    scene = scene_mod.Scene()
    scene.initialise()
    scene.set_model(model, S.extract(model))
    scene.camera.set_standard_view("front")
    scene.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
    scene.axes.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)

    image = context.read().astype(int)
    wanted = np.array([60, 110, 190])
    hit = (np.abs(image - wanted).max(axis=2) < 10)
    assert hit.sum() > 0, "no node dot was drawn"


def test_the_rubber_band_is_drawn_where_it_was_put(context):
    scene, _ = built(context, TWO_HEXES)
    without = context.read().copy()

    scene.band.set((40, 30, 120, 90))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    with_band = context.read()

    changed = np.argwhere((without != with_band).any(axis=2))
    assert len(changed) > 100, "the band should be visible"
    # Inside the rectangle it was given, give or take the outline's width.
    from HBMToolbox.GlView.overlay import THICKNESS

    assert changed[:, 1].min() >= 40 - THICKNESS
    assert changed[:, 1].max() <= 40 + 120 + THICKNESS
    assert changed[:, 0].min() >= 30 - THICKNESS
    assert changed[:, 0].max() <= 30 + 90 + THICKNESS

    # The outline is solid and the middle is only tinted, so the edge differs
    # from the background by much more than the fill does.
    edge = with_band[30 + THICKNESS // 2, 100].astype(int)
    middle = with_band[75, 100].astype(int)
    plain = without[75, 100].astype(int)
    assert np.abs(edge - without[30, 100].astype(int)).max() > 80
    assert 0 < np.abs(middle - plain).max() < 80

    scene.band.set(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(context.read(), without)


def test_a_band_of_no_width_draws_nothing(context):
    scene, _ = built(context, TWO_HEXES)
    without = context.read().copy()
    scene.band.set((40, 30, 0, 0))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(context.read(), without)


def test_the_highlight_changes_what_is_drawn_without_moving_anything(context):
    scene, _ = built(context, TWO_HEXES)
    plain = centre_pixel(context)
    scene.set_highlight(np.array([1]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    marked = centre_pixel(context)
    assert not np.array_equal(plain, marked)
    assert scene.surface.n_tris == 20             # the geometry did not change


def test_the_hover_tint_is_told_apart_from_the_highlight(context):
    scene, _ = built(context, TWO_HEXES)
    plain = centre_pixel(context)

    scene.set_highlight(np.array([1]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    highlighted = centre_pixel(context)

    scene.set_highlight(None)
    scene.set_hover(np.array([1]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    hovered = centre_pixel(context)

    assert not np.array_equal(plain, hovered)
    assert not np.array_equal(highlighted, hovered), \
        "hover and highlight must not read as the same thing"


def test_hovering_something_already_highlighted_still_shows(context):
    scene, _ = built(context, TWO_HEXES)
    scene.set_highlight(np.array([1]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    highlighted_only = centre_pixel(context)

    scene.set_hover(np.array([1]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    both = centre_pixel(context)
    assert not np.array_equal(highlighted_only, both)


def test_clearing_the_hover_gives_the_picture_back(context):
    scene, _ = built(context, TWO_HEXES)
    plain = centre_pixel(context)
    scene.set_hover(np.array([1]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    scene.set_hover(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(plain, centre_pixel(context))


def test_setting_the_hover_does_not_cost_the_id_image_its_cache(context):
    # This is the one thing that makes predictive hover affordable: it is set
    # on every mouse-move, and must never be the reason the id pass redraws.
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    picker = Picker(scene)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)   # draws the id image once

    passes = _counting_passes(scene)
    scene.set_hover(np.array([0]))
    scene.set_hover(np.array([1]))
    scene.set_hover(None)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert passes == [], "hover must never redraw the id pass"


def test_a_new_hover_clears_the_last_one_alone(context):
    """The next hover clears the cells the last one tinted, and only those:
    a body model has millions of cells, and a hover is a mouse move away."""
    scene, _ = built(context, TWO_HEXES_TWO_PARTS)
    hover = np.uint8(scene_mod.HOVER)
    scene.set_hover(np.array([0]))
    assert (scene._flags & hover).tolist() == [hover, 0]
    scene.set_hover(np.array([True, False])[::-1])         # a mask works too
    assert (scene._flags & hover).tolist() == [0, hover]
    scene._flags[0] |= hover                               # someone else's bit
    scene.set_hover(np.array([1]))
    assert scene._flags[0] & hover, "only the cells this hover tinted are cleared"
    scene.set_hover(None)
    assert (scene._flags[1] & hover) == 0


def test_whether_anything_is_ghosted_is_known_without_a_look(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS)
    assert not scene._any_ghost
    scene.set_ghost(model.cell_pid == 1)
    assert scene._any_ghost
    scene.set_ghost(np.zeros(model.n_cells, bool))
    assert not scene._any_ghost
    scene.set_ghost(None)
    assert not scene._any_ghost


def test_setting_the_highlight_does_not_cost_the_id_image_its_cache(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    picker = Picker(scene)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)

    passes = _counting_passes(scene)
    scene.set_highlight(np.array([0]))
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert passes == [], "a colour that is not read by the pick shader " \
                         "must not invalidate it"


# --------------------------------------------------------------------------- #
# Moving the model
# --------------------------------------------------------------------------- #

def test_moving_the_points_moves_the_picture(context):
    scene, model = built(context, TWO_HEXES, view="top")
    before = context.read().copy()

    moved = model.points.copy()
    moved[:, 2] += 5.0                    # slide the whole stack along z
    scene.set_points(moved)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not np.array_equal(before, context.read())


def test_moving_the_points_touches_no_topology(context):
    scene, model = built(context, TWO_HEXES)
    tris_before = scene.surface.tris.copy()
    n_tris_before = scene.surface.n_tris

    scene.set_points(model.points + 1.0)
    assert scene.surface.n_tris == n_tris_before
    assert np.array_equal(scene.surface.tris, tris_before)


def test_moving_the_points_updates_the_model_in_place(context):
    scene, model = built(context, TWO_HEXES)
    top_before = model.bounds()[1, 2]
    moved = model.points + np.array([0.0, 0.0, 3.0])
    scene.set_points(moved)
    assert scene.model.points is moved
    assert scene.model.bounds()[1, 2] == pytest.approx(top_before + 3.0)


def test_moving_the_points_does_not_reframe_the_camera(context):
    scene, model = built(context, TWO_HEXES)
    position = scene.camera.position.copy()
    scale = scene.camera.parallel_scale
    scene.set_points(model.points * 10.0)          # a much bigger model now
    assert scene.camera.position == pytest.approx(position)
    assert scene.camera.parallel_scale == pytest.approx(scale)


def test_a_pick_after_moving_the_points_sees_the_new_positions(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    at_first = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert at_first.part_id == 2                  # the upper hexahedron, seen from above

    # Swap the two hexahedra's heights: the lower part rises to where the
    # upper one was, and the stale id image must not still answer "part 2".
    swapped = model.points.copy()
    swapped[model.node_ids <= 4, 2] += 2.0         # the lower block's 4 nodes
    swapped[model.node_ids > 8, 2] -= 2.0          # the upper block's 4 nodes
    scene.set_points(swapped)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    at_second = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert at_second.part_id == 1


def test_set_points_refuses_the_wrong_shape(context):
    scene, model = built(context, TWO_HEXES)
    with pytest.raises(ValueError, match="points"):
        scene.set_points(model.points[:-1])


def test_set_points_on_an_empty_scene_is_a_quiet_no_op(context):
    scene = scene_mod.Scene()
    scene.initialise()
    scene.set_points(np.zeros((3, 3)))             # nothing to move; must not raise


def test_set_points_before_a_context_exists_still_updates_the_model():
    # A worker thread building the next animation frame has no GL context;
    # the model is still the one thing this call must always update.
    model = deck_from(TWO_HEXES)
    scene = scene_mod.Scene()
    scene.set_model(model, surface_mod.extract(model))
    original = model.points.copy()
    scene.set_points(original + 1.0)
    assert scene.model.points.tolist() == (original + 1.0).tolist()

def _counting_passes(scene):
    """Count the id passes a scene draws, without changing what it draws."""
    passes = []
    real = scene._draw_ids

    def counted(width, height):
        passes.append(1)
        real(width, height)

    scene._draw_ids = counted
    return passes


def test_a_second_pick_at_the_same_view_draws_no_second_pass(context):
    # The id image covers the whole window, so once it is drawn every later
    # question about the same camera and the same flags is a read of it. This
    # is what makes hover affordable on a body model; without it the pointer
    # redraws every triangle in the deck a hundred times a second.
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    picker = Picker(scene)
    first = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)

    passes = _counting_passes(scene)
    for at in ((WIDTH // 2, HEIGHT // 2), (WIDTH // 2 + 4, HEIGHT // 2),
               (WIDTH // 2, HEIGHT // 2 + 4)):
        picker.at(at[0], at[1], WIDTH, HEIGHT)
    assert passes == [], "the id image was redrawn although nothing moved"
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).cell == first.cell


def test_moving_the_camera_draws_the_id_image_again(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    picker = Picker(scene)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)

    passes = _counting_passes(scene)
    scene.camera.orbit(40, 25)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert len(passes) == 1, "a turned camera must not be answered from the old pass"


def test_hiding_a_part_is_answered_by_a_new_id_image(context):
    # The reading that would break first if the cache were kept too long: the
    # near part is hidden, and the pick at the same pixel has to find the one
    # behind it rather than the one that is no longer drawn.
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    picker = Picker(scene)
    near = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)

    passes = _counting_passes(scene)
    scene.set_visible(scene.cells_of_part(near.part_id), False)
    behind = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert len(passes) == 1
    assert behind is None or behind.part_id != near.part_id


def test_a_resized_window_is_not_answered_from_the_old_id_image(context):
    scene, _ = built(context, TWO_HEXES, view="iso")
    picker = Picker(scene)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)

    passes = _counting_passes(scene)
    picker.at(WIDTH // 4, HEIGHT // 4, WIDTH // 2, HEIGHT // 2)
    assert len(passes) == 1, "a different viewport needs its own pass"


# --------------------------------------------------------------------------- #
# A pick at the edge of the viewport
# --------------------------------------------------------------------------- #

class _RecordingScene:
    """A scene that answers a made-up id image and says what was asked of it.

    No GL: the question here is the arithmetic between a cursor and the box
    read for it, and a real pass would only make the answer depend on where a
    driver happens to put a facet.
    """

    def __init__(self, model, surface, hit_at, decoy_at=None):
        self.model = model
        self.surface = surface
        self.camera = scene_mod.Camera()
        self.camera.set_standard_view("top")
        self.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
        self.boxes = []
        self._hit_at = hit_at            # window (x, y) carrying triangle 0
        self._decoy_at = decoy_at        # window (x, y) carrying triangle 1

    def triangle_ids(self, width, height, box=None):
        self.boxes.append(box)
        # Clamped exactly as the real scene clamps, because that is the half
        # of the bug: it slides a box that starts off the viewport rather
        # than shrinking it, and the caller has to allow for that.
        x, y, w, h = box
        x, w = max(0, int(x)), max(1, int(w))
        y, h = max(0, int(y)), max(1, int(h))
        w, h = min(w, width - x), min(h, height - y)
        if w <= 0 or h <= 0:
            return np.full((0, 0), -1, np.int64)
        ids = np.full((h, w), -1, np.int64)
        for triangle, at in enumerate((self._hit_at, self._decoy_at)):
            if at is None:
                continue
            row, column = at[1] - y, at[0] - x
            if 0 <= row < h and 0 <= column < w:
                ids[row, column] = triangle
        return ids


def test_a_pick_at_the_edge_clips_its_box_instead_of_sliding_it():
    # The scene clamps a box that starts off the viewport by moving its left
    # edge to zero and keeping its width, which reads seven columns starting
    # at zero for a cursor that is at one. The picker therefore clips it
    # here, where the cursor's place in the result is still known.
    model = deck_from(TWO_HEXES)
    surface = surface_mod.extract(model)
    scene = _RecordingScene(model, surface, hit_at=(1, 40))
    Picker(scene).at(1, 40, WIDTH, HEIGHT, radius=3)
    assert scene.boxes == [(0, 37, 5, 7)], "x from 0 to 1 + 3, not seven wide"


def test_the_pixel_under_the_cursor_wins_over_one_nearer_the_box_s_middle():
    # What the sliding box actually cost: at x = 1 the read ran from column 0
    # to column 6 while "nearest to the cursor" was measured from column 3,
    # so a triangle three pixels to the right of the cursor beat the one
    # under it.
    model = deck_from(TWO_HEXES)
    surface = surface_mod.extract(model)
    scene = _RecordingScene(model, surface, hit_at=(1, 40), decoy_at=(3, 40))
    hit = Picker(scene).at(1, 40, WIDTH, HEIGHT, radius=3)
    assert hit is not None and hit.primitive == 0


def test_a_pick_wholly_off_the_viewport_finds_nothing():
    model = deck_from(TWO_HEXES)
    surface = surface_mod.extract(model)
    scene = _RecordingScene(model, surface, hit_at=(1, 40))
    assert Picker(scene).at(-20, 40, WIDTH, HEIGHT, radius=3) is None
    assert Picker(scene).at(WIDTH + 20, 40, WIDTH, HEIGHT, radius=3) is None
    assert scene.boxes == [], "nothing should have been read at all"


# --------------------------------------------------------------------------- #
# Spin, read off the picture
# --------------------------------------------------------------------------- #

def test_a_half_turn_spin_draws_the_picture_upside_down(context):
    """The gesture read off pixels rather than off the camera: a spin has to
    turn the *picture* in its own plane, which is a thing a matrix can be
    right about and a render still get wrong.

    Two parts in two colours, because a two-hexahedron stack is very nearly
    symmetric under half a turn and its silhouette alone cannot tell a spin
    from doing nothing at all."""
    model = deck_from(TWO_HEXES_TWO_PARTS)
    scene = scene_mod.Scene()
    scene.initialise()
    scene.set_model(model, surface_mod.extract(model))
    scene.camera.set_standard_view("iso")
    # Square, so half a turn of the picture is exactly `np.rot90` twice.
    side = min(WIDTH, HEIGHT)
    scene.camera.frame(model.bounds(), aspect=1.0)
    scene.axes.visible = False
    context.bind()
    scene.draw(side, side)
    before = context.read()[:side, :side].copy()

    # Due right of the centre to due left of it: half a turn of the hand.
    scene.camera.spin(side / 2 + 60, side / 2, side / 2 - 60, side / 2 + 1e-6,
                      side, side)
    context.bind()
    scene.draw(side, side)
    after = context.read()[:side, :side].copy()

    def ink(image):
        return image.min(axis=2) < 250

    def agreement(one, other):
        shared = ink(one) & ink(other)
        assert shared.sum() > 500, "the model should be on screen in both"
        return (np.abs(one.astype(int) - other.astype(int)).max(axis=2)[shared]
                < 40).mean()

    turned = np.rot90(before, 2)
    assert agreement(after, turned) > 0.95, "the picture did not turn over"
    assert agreement(after, before) < 0.5, "the picture did not turn at all"


# --------------------------------------------------------------------------- #
# A value per cell, drawn as a fringe
# --------------------------------------------------------------------------- #

def test_a_field_repaints_the_model_without_touching_its_geometry(context):
    # The point of the whole arrangement: a field is an attribute beside the
    # mesh, so showing one is a write of four bytes a cell -- no re-extraction,
    # no re-upload, and the same triangles as before.
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    before_tris = scene.surface.tris.copy()
    parts = context.read().copy()

    low, high = scene.set_field(np.array([0.0, 1.0]))
    assert (low, high) == (0.0, 1.0)
    assert scene.field_range == (0.0, 1.0)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    fringe = context.read().copy()

    assert not np.array_equal(parts, fringe), "the model should be repainted"
    assert np.array_equal(scene.surface.tris, before_tris), "geometry untouched"


def test_the_two_ends_of_a_field_are_drawn_blue_and_red(context):
    # The convention every pre-processor in this field uses, so a fringe needs
    # no legend to be read the right way round. Asserted on the rendered
    # pixels: the shading means no band is on screen at full strength, but
    # which side of the ramp a cell is on survives being lit.
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    scene.legend.visible = False              # the bar would answer for itself
    scene.set_field(np.array([0.0, 1.0]), 0.0, 1.0)
    context.bind()
    scene.draw(WIDTH, HEIGHT)

    drawn = context.read().reshape(-1, 3)
    drawn = drawn[drawn.min(axis=1) < 250].astype(int)
    assert len(drawn) > 200, "the model should be on screen"
    assert (drawn[:, 2] > drawn[:, 0]).sum() > 50, "the low cell is blue"
    assert (drawn[:, 0] > drawn[:, 2]).sum() > 50, "the high cell is red"


def test_a_cell_with_no_value_keeps_its_part_colour(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    # The legend stays off on both sides: a field with no values in it still
    # puts a bar on the screen, and this test is about the cells.
    scene.legend.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    parts = context.read().copy()
    scene.set_field(np.array([np.nan, np.nan]), 0.0, 1.0)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(parts, context.read())


def test_clearing_a_field_gives_the_part_colours_back(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    parts = context.read().copy()
    scene.set_field(np.array([0.0, 1.0]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not np.array_equal(parts, context.read())

    scene.clear_field()
    assert scene.field_range is None
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(parts, context.read())


def test_a_field_of_the_wrong_length_is_refused(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS)
    with pytest.raises(ValueError, match="values for"):
        scene.set_field(np.array([1.0, 2.0, 3.0]))


def test_a_field_takes_its_range_from_the_values_when_none_is_given(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS)
    assert scene.set_field(np.array([3.0, 7.0])) == (3.0, 7.0)


def test_setting_a_field_puts_its_ramp_on_the_legend(context):
    from HBMToolbox.GlView import field

    scene, _ = built(context, TWO_HEXES_TWO_PARTS)
    assert scene.legend.table is None, "nothing to read against until there is a field"
    scene.set_field(np.array([0.0, 1.0]))
    assert np.array_equal(scene.legend.table, field.table())
    scene.clear_field()
    assert scene.legend.table is None


def test_the_legend_is_drawn_down_the_right_hand_side(context):
    from HBMToolbox.GlView import field

    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    scene.set_field(np.array([0.0, 1.0]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    image = context.read()

    # The bar is drawn flat, not lit, so its bands are on screen exactly.
    band = field.table()[0]
    hit = (np.abs(image.astype(int) - band).max(axis=2) == 0)
    assert hit.any(), "the lowest band of the bar is not on screen"
    columns = np.where(hit.any(axis=0))[0]
    assert columns.min() > WIDTH * 0.8, "the bar belongs on the right"
    assert columns.max() < WIDTH


def test_the_legend_can_be_switched_off(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    scene.set_field(np.array([0.0, 1.0]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    with_bar = context.read().copy()

    scene.legend.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not np.array_equal(with_bar, context.read())


# --------------------------------------------------------------------------- #
# Picking is optional
# --------------------------------------------------------------------------- #

def test_a_scene_built_without_picking_draws_but_answers_nothing(context):
    # A page that only shows a mesh should not pay for a second shader program
    # and a framebuffer the size of the window -- eight bytes a pixel.
    model = deck_from(TWO_HEXES_TWO_PARTS)
    scene = scene_mod.Scene(picking=False)
    scene.initialise()
    scene.set_model(model, surface_mod.extract(model))
    scene.camera.set_standard_view("iso")
    scene.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
    scene.axes.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)

    assert not is_white(centre_pixel(context)), "it still draws the model"
    assert scene.triangle_ids(WIDTH, HEIGHT).size == 0
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT) is None


def test_a_scene_without_picking_makes_no_pick_framebuffer(context):
    model = deck_from(TWO_HEXES)
    scene = scene_mod.Scene(picking=False)
    scene.initialise()
    scene.set_model(model, surface_mod.extract(model))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    scene.triangle_ids(WIDTH, HEIGHT)
    assert scene._pick_fbo == 0
    assert scene._pick_program == 0


def test_picking_is_on_unless_it_is_turned_off(context):
    scene, _ = built(context, TWO_HEXES)
    assert scene.picking
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT) is not None


# --------------------------------------------------------------------------- #
# A subset solid, the rest a shell
# --------------------------------------------------------------------------- #

def _ink(image):
    return image.min(axis=2) < 250


def _saturation(image, mask):
    """How far the drawn pixels are from white, on average."""
    return float((255 - image[mask].astype(int).min(axis=1)).mean())


#: A skin over a volume, the way a body model has one: a solid (part 1) and a
#: shell on its top face in a part of its own (part 2), on the same four
#: nodes -- numbered from another corner, which is what used to split the two
#: quadrilaterals along different diagonals and have them fight for the depth.
#: The face is warped (one corner raised), as a body's curved skin is: on a
#: flat face both diagonals lie in one plane and there is nothing to fight over.
SKIN_OVER_FLESH = f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
       (0, 0, 1), (1, 0, 1), (1, 1, 1.3), (0, 1, 1))}
*PART
flesh
         1         1         1
*PART
skin
         2         2         2
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
      11       2       6       7       8       5
*END
"""

RED, GREY = (208, 48, 48), (150, 150, 150)


def _skin_from_above(context, alpha: float):
    """The top of SKIN_OVER_FLESH, the skin red at *alpha* over grey flesh:
    the drawn pixels."""
    scene, model = built(context, SKIN_OVER_FLESH)
    skin = np.flatnonzero(model.cell_pid == 2)
    scene.set_colour(np.flatnonzero(model.cell_pid == 1), GREY)
    scene.set_colour(skin, RED)
    scene.set_alpha(skin, alpha)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    image = context.read().astype(int)
    return scene, image[_ink(image)]


def test_a_skin_on_a_solid_face_is_seen_whole_not_in_patches(context):
    _scene, drawn = _skin_from_above(context, 1.0)
    assert drawn.size
    # Every pixel the skin's, red -- none of the flesh's grey showing through.
    assert (drawn[:, 0] > drawn[:, 1] + 60).all()


def test_a_translucent_skin_blends_over_the_face_it_lies_on_evenly(context):
    _scene, drawn = _skin_from_above(context, 0.5)
    # Over all of it, not dropped where it ties with the solid face's depth:
    # one colour, half way between the skin's red and the flesh under it.
    red_over_green = drawn[:, 0] - drawn[:, 1]
    assert (red_over_green > 40).all(), "the skin's red is there, everywhere"
    assert (drawn[:, 1] > 60).all(), "and so is the grey under it"
    assert red_over_green.max() - red_over_green.min() <= 12, "evenly"


def test_a_translucent_pass_leaves_the_window_opaque(context):
    """Colour is blended, the framebuffer's alpha is not: a compositor that
    takes the window's alpha at its word (GNOME on Wayland) showed the desktop
    through a transparent skin, and the bones under it went with it."""
    from OpenGL import GL

    _skin_from_above(context, 0.3)
    rgba = np.frombuffer(GL.glReadPixels(0, 0, WIDTH, HEIGHT, GL.GL_RGBA,
                                         GL.GL_UNSIGNED_BYTE), np.uint8)
    assert (rgba.reshape(HEIGHT, WIDTH, 4)[..., 3] == 255).all()


def test_a_click_on_a_skin_takes_the_skin_and_not_the_solid_under_it(context):
    scene, _drawn = _skin_from_above(context, 0.5)
    picker = Picker(scene)
    for x in range(WIDTH // 2 - 20, WIDTH // 2 + 21, 5):
        hit = picker.at(x, HEIGHT // 2, WIDTH, HEIGHT, radius=0)
        assert hit is not None and hit.part_id == 2, x


def test_ghosting_keeps_the_shape_and_takes_the_colour_out_of_it(context):
    # What "show only these elements" has to mean in a view that still has to
    # say where in the body they are. Hiding the rest would answer a different
    # question: bright elements floating in nothing, with no way to tell a rib
    # from a vertebra.
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    solid = context.read().copy()

    scene.set_ghost(model.cell_pid == 1)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    ghosted = context.read().copy()

    assert _ink(ghosted).sum() == _ink(solid).sum(), "the silhouette stays"
    assert _saturation(ghosted, _ink(ghosted)) < _saturation(solid, _ink(solid))


def test_bringing_the_ghosts_back_gives_the_solid_picture_exactly(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    solid = context.read().copy()
    scene.set_ghost(model.cell_pid == 1)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not np.array_equal(solid, context.read())

    scene.set_ghost(None)
    assert not scene.ghosted().any()
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(solid, context.read())


def test_a_ghosted_cell_takes_its_own_mesh_lines_with_it(context):
    # Without this a faded shell keeps a full-strength wireframe over an
    # eight-per-cent surface, which reads as the mesh being the thing there.
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    scene.show_edges = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    lines = int((context.read().max(axis=2) < 90).sum())
    assert lines > 0, "the mesh should be drawn at all"

    scene.set_ghost(model.cell_pid == 1)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert int((context.read().max(axis=2) < 90).sum()) < lines


def test_a_ghost_is_still_a_cell_that_can_be_picked(context):
    # It is faded, not gone: still picked, still counted, still re-skinned.
    scene, model = built(context, TWO_HEXES, view="iso")
    scene.set_ghost(np.ones(model.n_cells, bool))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT) is not None


def test_ghosting_everything_still_shows_the_body(context):
    scene, model = built(context, TWO_HEXES, view="iso")
    scene.set_ghost(np.ones(model.n_cells, bool))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert _ink(context.read()).sum() > 100


def test_a_field_and_a_ghost_do_not_undo_each_other(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    scene.set_ghost(model.cell_pid == 1)
    ghosted = scene.ghosted().copy()
    scene.set_field(np.array([0.0, 1.0]))
    assert np.array_equal(scene.ghosted(), ghosted), "a fringe writes colour, not alpha"


# --------------------------------------------------------------------------- #
# A shape over the model that is not made of its elements
# --------------------------------------------------------------------------- #

def _plane_across(model, axis: int = 0):
    """A square cutting plane through the middle, square to *axis*."""
    centre = model.bounds().mean(axis=0)
    span = float((model.bounds()[1] - model.bounds()[0]).max())
    other = [n for n in range(3) if n != axis]
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        point = centre.copy()
        point[other[0]] += sx * span
        point[other[1]] += sy * span
        corners.append(point)
    return np.array(corners)


def test_a_cutting_plane_is_drawn_over_the_model(context):
    scene, model = built(context, TWO_HEXES, view="front")
    plain = context.read().copy()

    scene.marker.set(_plane_across(model, axis=0), "polygon")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    marked = context.read()
    assert not np.array_equal(plain, marked)

    # In the colour it says it draws in, blended over the white ground.
    from HBMToolbox.GlView.marker import POLYGON_FILL

    alpha = POLYGON_FILL[3]
    over_white = np.rint((np.array(POLYGON_FILL[:3]) * alpha
                          + (1.0 - alpha)) * 255).astype(int)
    assert (np.abs(marked.astype(int) - over_white).max(axis=2) <= 6).sum() > 500


def test_a_plane_seen_edge_on_is_a_line_and_not_a_face(context):
    # The reading that says the plane is really in the world and not painted
    # on the screen: turn the camera a quarter turn and it stands on its edge.
    scene, model = built(context, TWO_HEXES, view="front")
    scene.marker.set(_plane_across(model, axis=0), "polygon")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    face = context.read().copy()

    scene.marker.set(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    plain_side = None
    scene.camera.set_standard_view("right")
    scene.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    plain_side = context.read().copy()

    scene.marker.set(_plane_across(model, axis=0), "polygon")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    edge_on = context.read()

    changed = np.where((edge_on != plain_side).any(axis=2).any(axis=0))[0]
    assert changed.size, "the plane should still be visible edge-on"
    assert changed.max() - changed.min() < WIDTH // 8, "and only a few columns wide"
    assert _ink(face).sum() > _ink(edge_on).sum()


def test_measured_nodes_are_drawn_as_points(context):
    from HBMToolbox.GlView.marker import POINT_COLOUR

    scene, model = built(context, TWO_HEXES, view="front")
    scene.marker.set(model.points[:4], "points")
    context.bind()
    scene.draw(WIDTH, HEIGHT)

    wanted = np.rint(np.array(POINT_COLOUR[:3]) * 255).astype(int)
    hit = (np.abs(context.read().astype(int) - wanted).max(axis=2) <= 2)
    assert hit.sum() > 0, "no node was drawn"
    assert hit.sum() <= 4 * 25 + 4, "four points at five pixels, and no more"


def test_taking_the_marker_away_gives_the_picture_back(context):
    scene, model = built(context, TWO_HEXES, view="front")
    plain = context.read().copy()
    scene.marker.set(_plane_across(model, axis=0), "polygon")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not np.array_equal(plain, context.read())

    scene.marker.set(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(plain, context.read())


def test_a_section_with_no_model_around_it_is_still_drawn(context):
    # A section whose parts the deck does not have is still worth looking at,
    # and it is then the only thing in the scene.
    model = deck_from(TWO_HEXES)
    scene = scene_mod.Scene(picking=False)
    scene.initialise()
    scene.axes.visible = False
    plane = _plane_across(model, axis=0)
    scene.marker.set(plane, "polygon")
    scene.camera.set_standard_view("front")
    scene.camera.frame(scene.marker.bounds(), aspect=WIDTH / HEIGHT)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert _ink(context.read()).sum() > 500


def test_a_marker_that_is_not_finite_is_dropped_rather_than_drawn(context):
    # `coordinates_of(..., missing="nan")` is how a deck answers for a node it
    # does not have, and a NaN corner would take the whole polygon with it.
    scene, model = built(context, TWO_HEXES, view="front")
    points = np.vstack([model.points[:3], [np.nan, np.nan, np.nan]])
    scene.marker.set(points, "points")
    assert scene.marker.points.shape == (3, 3)
    context.bind()
    scene.draw(WIDTH, HEIGHT)          # must not raise


def test_round_points_cut_the_squares_corners(context):
    scene, model = built(context, TWO_HEXES, view="front")
    layer = scene.overlay("dots")
    layer.point_colour, layer.point_size, layer.on_top = (1.0, 0.0, 1.0, 1.0), 15.0, True
    layer.set(model.points[:1], "points")

    def magenta() -> int:
        context.bind()
        scene.draw(WIDTH, HEIGHT)
        image = context.read().astype(int)
        return int(((image[..., 0] > 200) & (image[..., 1] < 60) & (image[..., 2] > 200)).sum())

    square = magenta()
    layer.round_points = True
    round_ = magenta()
    assert 0 < round_ < square
    assert round_ == pytest.approx(square * np.pi / 4, rel=0.25)


def test_lit_marker_faces_are_shaded_by_how_they_face_the_eye(context):
    # A selected solid drawn see-through over the model: its faces lit like
    # the model's, so the cube reads as a cube and not a flat patch -- and the
    # flat fill is unchanged with no lighting set.
    scene, model = built(context, TWO_HEXES, view="iso")
    tris, _segments, _nodes = surface_mod.element_mesh(model, [0])
    layer = scene.overlay("faces")
    layer.fill, layer.on_top = (1.0, 0.5, 0.0, 1.0), True
    layer.set(model.points[tris].reshape(-1, 3), "triangles")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    flat = {tuple(c) for c in context.read().reshape(-1, 3).tolist()
            if c[0] > 200 and c[2] < 60}
    layer.lighting = (scene_mod.FILL_DIRECTION, scene_mod.AMBIENT,
                      scene_mod.HEADLIGHT, scene_mod.FILL)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    lit = {tuple(c) for c in context.read().reshape(-1, 3).tolist()
           if c[2] < 60 and c[0] > 60 and c[0] > c[2] + 40}
    assert len(flat) == 1, "unlit: one colour"
    assert len(lit) >= 3, "lit: the three faces turned to the eye differ"


def test_a_marker_of_nothing_at_all_is_no_marker(context):
    scene, _ = built(context, TWO_HEXES)
    scene.marker.set(np.empty((0, 3)), "points")
    assert scene.marker.points is None


# --------------------------------------------------------------------------- #
# Several overlay layers at once
# --------------------------------------------------------------------------- #

def test_two_named_layers_are_drawn_at_once_and_independently_of_the_marker(context):
    from HBMToolbox.GlView.marker import POINT_COLOUR

    scene, model = built(context, TWO_HEXES, view="front")
    plain = context.read().copy()

    scene.overlay("pivot").set(model.points[:1], "points")
    scene.overlay("selection").set(model.points[4:5], "points")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    marked = context.read()
    assert not np.array_equal(plain, marked)

    wanted = np.rint(np.array(POINT_COLOUR[:3]) * 255).astype(int)
    hit = (np.abs(marked.astype(int) - wanted).max(axis=2) <= 2)
    assert hit.sum() > 0, "neither layer was drawn"
    # scene.marker itself was never touched -- the two layers are their own.
    assert scene.marker.points is None


def test_the_same_name_always_answers_the_same_layer(context):
    scene = scene_mod.Scene()
    scene.initialise()
    assert scene.overlay("hover") is scene.overlay("hover")


def test_clearing_one_layer_leaves_the_other_alone(context):
    scene, model = built(context, TWO_HEXES, view="front")
    scene.overlay("a").set(model.points[:1], "points")
    scene.overlay("b").set(model.points[4:5], "points")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    both = context.read().copy()

    scene.clear_overlay("a")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    just_b = context.read()
    assert not np.array_equal(both, just_b)
    assert scene.overlay("b").points is not None


def test_clearing_a_layer_that_was_never_set_does_not_raise(context):
    scene, _ = built(context, TWO_HEXES)
    scene.clear_overlay("nothing here")            # no such layer at all


def test_a_layer_made_before_initialise_still_ends_up_ready(context):
    scene = scene_mod.Scene()
    layer = scene.overlay("early")                 # asked for before initialise()
    scene.initialise()
    assert layer.ready


def test_an_overlay_layer_keeps_the_view_from_clipping_it_away(context):
    # The same reasoning `marker.bounds()` feeds `camera.cover()` for: a point
    # placed outside the model's own framed depth must not be clipped by the
    # far plane before it ever reaches the fragment shader.
    scene, model = built(context, TWO_HEXES, view="front")
    far = model.bounds()[1] + (model.bounds()[1] - model.bounds()[0]) * 5
    scene.overlay("far").set(far.reshape(1, 3), "points")
    context.bind()
    scene.draw(WIDTH, HEIGHT)          # must not raise, and should be visible
    assert not is_white(context.read())


def test_deleting_the_scene_deletes_its_overlay_layers_too(context):
    scene, model = built(context, TWO_HEXES)
    layer = scene.overlay("pivot")
    layer.set(model.points[:1], "points")
    scene.delete()
    assert not layer.ready


# --------------------------------------------------------------------------- #
# A third marking state, and a pick that passes through what it is not after
# --------------------------------------------------------------------------- #

def test_a_selected_cell_is_tinted_green(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    before = centre_pixel(context)
    top = Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).cell
    scene.set_selected(np.array([top]))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    after = centre_pixel(context)
    assert after[1] > before[1] + 20, "green should come up"
    assert after[1] > after[0] and after[1] > after[2], "and be the strongest"

    scene.set_selected(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(centre_pixel(context), before)


def test_selecting_does_not_cost_the_id_image_its_cache(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="iso")
    picker = Picker(scene)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    passes = _counting_passes(scene)
    scene.set_selected(np.array([0]))
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert passes == []


def test_an_unpickable_part_is_clicked_through_but_still_drawn(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    shown = context.read().copy()
    picker = Picker(scene)
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2

    scene.set_pickable(scene.cells_of_part(1))
    behind = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert behind is not None and behind.part_id == 1
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(context.read(), shown), "the picture must not change"

    scene.set_pickable(None)
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2


def test_asking_for_the_filter_already_in_place_keeps_the_cache(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    scene.set_pickable(scene.cells_of_part(1))
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    passes = _counting_passes(scene)
    scene.set_pickable(scene.cells_of_part(1))
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert passes == [], "the same filter is not a change"
    scene.set_pickable(None)
    picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert len(passes) == 1, "a different one is"


def test_a_painted_part_is_drawn_in_its_new_colour_and_can_go_back(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    before = centre_pixel(context)
    scene.set_colour(scene.cells_of_part(2), (255, 0, 0))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    red = centre_pixel(context)
    assert red[0] > 100 and red[1] < 20 and red[2] < 20

    scene.set_colour(scene.cells_of_part(2))
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert np.array_equal(centre_pixel(context), before)


def test_a_painted_colour_waits_under_a_fringe(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    scene.set_field(np.arange(model.n_cells, dtype=float))
    fringe = scene._colours.copy()
    scene.set_colour(scene.cells_of_part(2), (255, 0, 0))
    assert np.array_equal(scene._colours, fringe), "the fringe stays on screen"
    scene.clear_field()
    assert scene._colours[scene.cells_of_part(2), :3].tolist() == [[255, 0, 0]]


def test_showing_elements_of_a_hidden_part_leaves_the_part_hidden(context):
    # The ordering 3c left to be proven: blank inside a part, hide the part,
    # then bring the elements back -- they come back *into a hidden part*,
    # and must not be drawn until the part itself is shown again.
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    part2 = scene.cells_of_part(2)
    scene.set_visible(part2, False)
    scene.set_part_visible([2], False)
    scene.set_visible(part2, True)
    assert scene.visible()[part2].all()
    assert not scene.drawn()[part2].any(), "the part is still hidden"
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 1

    scene.set_part_visible([2], True)
    assert scene.drawn()[part2].all()
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2


# --------------------------------------------------------------------------- #
# Beams and bare nodes are picked the same as a face
# --------------------------------------------------------------------------- #

def _first_pixel_of(context, rgb) -> tuple[int, int]:
    image = context.read().astype(int)
    found = np.argwhere(np.abs(image - np.array(rgb)).max(axis=2) < 10)
    assert found.size, "nothing of that colour was drawn"
    row, col = found[len(found) // 2]
    return int(col), int(row)


def test_a_beam_can_be_picked(context):
    from HBMToolbox.GlView import model as M

    scene, model = built(context, _beam_deck(), view="front")
    x, y = _first_pixel_of(context, model.part_rgb[1])
    hit = Picker(scene).at(x, y, WIDTH, HEIGHT)
    assert hit is not None
    assert (hit.family, hit.element_id, hit.part_id) == (M.BEAM, 1, 1)
    assert hit.node_id in (1, 2)


def _rows_drawn_in(context, rgb) -> int:
    image = context.read().astype(int)
    found = np.argwhere(np.abs(image - np.array(rgb)).max(axis=2) < 10)
    assert found.size, "nothing of that colour was drawn"
    return int(np.ptp(found[:, 0])) + 1


def test_a_discrete_element_is_drawn_as_a_spring_and_picked_on_its_coils(context):
    from HBMToolbox.GlView import model as M

    # The beam deck with the beam swapped for a discrete element: the same
    # two nodes, along y, seen from the front -- a beam is a level line a
    # pixel or two high, a spring zigzags well above and below it.
    beam_scene, beam_model = built(context, _beam_deck(), view="front")
    beam_rows = _rows_drawn_in(context, beam_model.part_rgb[1])
    deck = _beam_deck().replace(
        "*ELEMENT_BEAM\n       1       1       1       2       0",
        "*ELEMENT_DISCRETE\n       1       1       1       2       0"
        "             1.0       0             0.0")
    scene, model = built(context, deck, view="front")
    scene.spring_size = 0.2                        # the element is 1 long
    scene.draw(WIDTH, HEIGHT)
    spring_rows = _rows_drawn_in(context, model.part_rgb[1])
    assert beam_rows <= 3
    assert spring_rows > 3 * beam_rows

    x, y = _first_pixel_of(context, model.part_rgb[1])
    hit = Picker(scene).at(x, y, WIDTH, HEIGHT)
    assert hit is not None
    assert (hit.family, hit.element_id, hit.part_id) == (M.DISCRETE, 1, 1)


def test_a_spring_is_as_wide_as_the_size_says_however_long_it_is(context):
    from .decks import nodes

    # Two springs along y, one three times as long as the other, one above
    # the other in z -- the front view looks down -x, z up. One size for
    # both: the same height on screen, and twice the size twice the height.
    deck = f"""\
*KEYWORD
{nodes((0.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0), (0.0, 6.0, 3.0))}
*PART
short
       1       1       1
*PART
long
       2       1       1
*ELEMENT_DISCRETE
       1       1       1       2       0             1.0       0             0.0
       2       2       3       4       0             1.0       0             0.0
*END
"""
    scene, model = built(context, deck, view="front")

    def heights():
        scene.draw(WIDTH, HEIGHT)
        return [_rows_drawn_in(context, model.part_rgb[pid]) for pid in (1, 2)]

    scene.spring_size = 0.4
    short, long = heights()
    assert abs(short - long) <= 2
    scene.spring_size = 0.8
    short2, long2 = heights()
    assert abs(short2 - long2) <= 2
    assert short2 == pytest.approx(2 * short, abs=3)
    with pytest.raises(ValueError):
        scene.spring_size = 0.0


def test_a_spring_between_coincident_nodes_draws_nothing_and_breaks_nothing(context):
    # A joint's spring often has both nodes in one place: no axis to coil
    # along, and nothing -- no stray line from a NaN corner -- may be drawn.
    deck = _beam_deck(y1=0.0).replace(
        "*ELEMENT_BEAM\n       1       1       1       2       0",
        "*ELEMENT_DISCRETE\n       1       1       1       2       0"
        "             1.0       0             0.0")
    scene, model = built(context, deck, view="front")
    image = context.read().astype(int)
    assert (image >= 250).all(), "a spring of no length drew something"


def test_a_bare_node_can_be_picked(context):
    from HBMToolbox.GlView import model as M
    from HBMToolbox.GlView import surface as S

    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    builder = M.Builder(coords, node_ids=np.array([11, 12, 13]))
    builder.add(M.VERTEX, np.arange(3).reshape(3, 1), part_id=5, family=M.NODE)
    model = builder.finish(colors={5: (60, 110, 190)})
    scene = scene_mod.Scene()
    scene.initialise()
    scene.set_model(model, S.extract(model))
    scene.camera.set_standard_view("left")
    scene.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
    scene.axes.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)

    px, py, _ = scene.camera.project(coords, WIDTH, HEIGHT)
    for index, node in enumerate((11, 12, 13)):
        hit = Picker(scene).at(int(round(px[index])), int(round(py[index])),
                               WIDTH, HEIGHT)
        assert hit is not None and hit.node_id == node
        assert (hit.family, hit.part_id) == (M.NODE, 5)


def test_a_beam_s_nodes_are_caught_by_a_box(context):
    scene, _ = built(context, _beam_deck(), view="front")
    nodes = Picker(scene).nodes_in_box((0, 0, WIDTH, HEIGHT), WIDTH, HEIGHT)
    assert sorted(nodes.tolist()) == [1, 2]


def test_a_hidden_beam_cannot_be_picked(context):
    scene, model = built(context, _beam_deck(), view="front")
    x, y = _first_pixel_of(context, model.part_rgb[1])
    scene.set_part_visible([1], False)
    assert Picker(scene).at(x, y, WIDTH, HEIGHT) is None


# --------------------------------------------------------------------------- #
# The card is written at the next frame, not by whoever changed something
# --------------------------------------------------------------------------- #

def _recording_writes(scene):
    """Wrap the scene's buffers so every write to the card is written down."""
    writes = []
    for name in ("_points", "_indices", "_cell_flags", "_cell_colour"):
        buffer = getattr(scene, name)
        for method in ("set", "update"):
            real = getattr(buffer, method)

            def recorded(*args, _real=real, _what=f"{name}.{method}", **kwargs):
                writes.append(_what)
                return _real(*args, **kwargs)

            setattr(buffer, method, recorded)
    return writes


def test_a_change_touches_no_gl_until_the_next_frame(context):
    # A toolkit promises a current context in its paint callback and nowhere
    # else -- a checkbox handler that wrote a buffer would be writing into
    # whichever context happened to be current, or none.
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    writes = _recording_writes(scene)
    scene.set_visible(np.array([0]), False)
    scene.set_part_visible([2], False)
    scene.set_points(model.points + 0.5)
    scene.set_highlight(np.array([1]))
    scene.set_colour(scene.cells_of_part(1), (255, 0, 0))
    assert writes == [], "nothing may reach the card outside a frame"

    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert sorted(writes) == ["_cell_colour.update", "_cell_flags.update",
                              "_indices.set", "_points.update"]


def test_many_changes_in_a_row_cost_one_upload(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    writes = _recording_writes(scene)
    for _ in range(50):
        scene.set_part_visible([1], False)
        scene.set_part_visible([1], True)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert writes == ["_cell_flags.update"]


def test_a_pick_sends_what_changed_before_it_reads(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2
    scene.set_part_visible([2], False)             # no frame in between
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 1


def test_a_marker_on_top_shows_a_point_the_model_hides(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    covered = model.points.mean(axis=0)[None, :]    # inside the stack, under its top
    layer = scene.overlay("dot")
    layer.set(covered, style="points")
    layer.point_colour = (1.0, 0.0, 0.0, 1.0)
    layer.point_size = 9.0
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    hidden = centre_pixel(context)
    assert not (hidden[0] > 200 and hidden[1] < 40), "under the model: not seen"

    layer.on_top = True
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    shown = centre_pixel(context)
    assert shown[0] > 200 and shown[1] < 40 and shown[2] < 40


def test_a_batch_extracts_the_surface_once_for_many_changes(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    calls = []
    real = scene.surface.rebuild
    scene.surface.rebuild = lambda *a: (calls.append(a[2]), real(*a))[1]
    with scene.batch():
        scene.set_visible(scene.cells_of_part(1)[:1], False)
        scene.set_visible(scene.cells_of_part(2)[:1], False)
        scene.set_visible(scene.cells_of_part(1)[:1], True)
        assert calls == [], "nothing is extracted inside the block"
        assert not scene.visible()[scene.cells_of_part(2)[:1]].any()   # flags are
    assert len(calls) == 1 and sorted(calls[0].tolist()) == [1, 2]


def test_a_batch_ends_with_the_same_surface_as_one_change_at_a_time(context):
    one, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    many, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    for cells in (one.cells_of_part(1)[:1], one.cells_of_part(2)):
        one.set_visible(cells, False)
    with many.batch():
        for cells in (many.cells_of_part(1)[:1], many.cells_of_part(2)):
            many.set_visible(cells, False)
    assert np.array_equal(one.surface.tris, many.surface.tris)
    assert np.array_equal(one.surface.tri_cell, many.surface.tri_cell)


def test_geometry_that_comes_back_after_an_empty_first_upload_is_drawn(context):
    # A scene whose every cell was blanked before its first frame puts nothing
    # on the card; showing the cells again must still reach it.
    model = deck_from(TWO_HEXES_TWO_PARTS)
    scene = scene_mod.Scene()
    scene.set_model(model, surface_mod.extract(model))
    scene.set_visible(np.arange(model.n_cells), False)
    scene.initialise()
    scene.camera.set_standard_view("top")
    scene.camera.frame(model.bounds(), aspect=WIDTH / HEIGHT)
    scene.axes.visible = False
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert is_white(centre_pixel(context))

    scene.show_all()
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not is_white(centre_pixel(context)), "the model should be back"


def test_a_pick_inside_a_batch_does_not_read_a_stale_id_image(context):
    scene, _ = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    assert picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2
    with scene.batch():
        scene.set_visible(scene.cells_of_part(2), False)
        hit = picker.at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
        assert hit is None or hit.part_id != 2, "a blanked cell was picked"


# -- a badge: the application's picture of text, at a pixel --------------------

def test_a_badge_is_drawn_one_texel_to_one_pixel_where_it_was_placed(context):
    from HBMToolbox.GlView.overlay import Badge

    scene, _ = built(context, TWO_HEXES)
    without = context.read().copy()
    image = np.zeros((10, 30, 4), np.uint8)
    image[..., :3] = (200, 30, 40)
    image[..., 3] = 255
    image[:, :5, 3] = 0                       # a transparent strip on the left
    badge = Badge()
    badge.set_image(image)
    badge.place(50, 20)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    badge.draw(WIDTH, HEIGHT)
    drawn = context.read()

    changed = np.argwhere((without != drawn).any(axis=2))
    assert changed[:, 0].min() == 20 and changed[:, 0].max() == 29
    assert changed[:, 1].min() == 55 and changed[:, 1].max() == 79
    assert tuple(drawn[25, 60, :3]) == (200, 30, 40)
    assert np.array_equal(drawn[25, 52], without[25, 52])    # the strip shows through

    badge.set_image(None)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    badge.draw(WIDTH, HEIGHT)
    assert np.array_equal(context.read(), without)
    badge.delete()


def test_a_badge_refuses_an_image_that_is_not_rgba():
    from HBMToolbox.GlView.overlay import Badge

    with pytest.raises(ValueError, match="RGBA"):
        Badge().set_image(np.zeros((4, 4, 3), np.uint8))


def _points_on_card(scene) -> np.ndarray:
    from OpenGL import GL

    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, scene._points.handle)
    size = scene.model.points.size * 4
    raw = GL.glGetBufferSubData(GL.GL_ARRAY_BUFFER, 0, size)
    return np.frombuffer(bytes(raw), dtype=np.float32).reshape(-1, 3)


def test_moved_rows_send_the_card_their_span_and_nothing_else(context):
    """A drag of part of a model: only the rows from the first moved to the
    last moved are converted and written; what lands on the card is right."""
    scene, model = built(context, TWO_HEXES)
    sent = []
    update = scene._points.update

    def spy(data, offset=0):
        sent.append((offset, len(data)))
        update(data, offset)

    scene._points.update = spy
    points = model.points.copy()
    rows = np.array([5, 2, 3])
    points[rows] += (0.5, 0.25, -0.125)
    scene.set_points(points, rows=rows)
    scene.set_points(points, rows=np.array([4]))        # within the span: no wider
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert sent == [(2 * 3 * 4, 4)]
    assert np.allclose(_points_on_card(scene), points - scene._origin, atol=1e-6)
    sent.clear()
    points[0] += 1.0
    scene.set_points(points)                            # no rows: all of them
    scene.set_points(points, rows=np.array([1]))        # all already pending
    scene.draw(WIDTH, HEIGHT)
    assert sent == [(0, len(points))]
    assert np.allclose(_points_on_card(scene), points - scene._origin, atol=1e-6)


# --------------------------------------------------------------------------- #
# A cross section
# --------------------------------------------------------------------------- #

def _hue_of(pixel, rgb) -> bool:
    """Whether *pixel* is *rgb* lit by some single factor."""
    base, lit = np.array(rgb, float), np.asarray(pixel, float)
    scale = lit.sum() / max(base.sum(), 1e-9)
    return bool(0.2 < scale < 1.1 and np.allclose(lit, base * scale, atol=8))


def _sectioned(context, axis, offset, keep):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    scene.section_outline.visible = False   # it would cross the middle
    section = scene.set_section(axis, offset, keep)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    return scene, model, section


def test_keeping_the_side_behind_the_plane_shows_its_cut_face(context):
    # Looking down z at the stack: part 2 on top, unless the plane at z = 0.5
    # takes away everything above it.
    scene, model, section = _sectioned(context, 2, 0.5, "-")
    assert section.cells.tolist() == [0]
    assert _hue_of(centre_pixel(context), model.part_rgb[1])
    hit = Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert hit is not None and hit.part_id == 1


def test_a_kept_side_with_nothing_on_it_leaves_the_view_empty(context):
    scene, _model, section = _sectioned(context, 2, 5.0, "+")
    assert section.empty
    assert is_white(centre_pixel(context))
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT) is None


def test_the_section_alone_is_its_cut_faces_and_cannot_be_clicked(context):
    scene, model, _section = _sectioned(context, 2, 0.5, None)
    assert _hue_of(centre_pixel(context), model.part_rgb[1])
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT) is None
    # A hidden part's cut goes with it, without a new cut.
    scene.set_part_visible([1], False)
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert is_white(centre_pixel(context))


def test_clearing_the_section_puts_the_whole_model_back(context):
    scene, model, _section = _sectioned(context, 2, 0.5, "-")
    scene.clear_section()
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert scene.section is None
    assert Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT).part_id == 2


def test_the_section_follows_the_nodes(context):
    scene, model, _section = _sectioned(context, 2, 0.5, None)
    scene.set_points(model.points + [0.0, 0.0, 10.0])
    assert scene.section.empty
    with pytest.raises(ValueError):
        scene.set_section(2, 0.5, keep="front")


def test_a_bound_section_keeps_the_side_its_nodes_were_on(context):
    # Bound at z = 0.5 where the stack stood, then lifted by 0.6: a plane fixed
    # in space at z = 0.5 would keep nothing below it, the bound one keeps the
    # lower half of part 1 and its cut face.
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    scene.section_outline.visible = False
    reference = model.points.copy()
    section = scene.set_section(2, 0.5, "-", reference=reference)
    assert section.cells.tolist() == [0]
    assert scene.section_outline.points is None             # not flat once it moves
    scene.set_points(reference + [0.0, 0.0, 0.6])
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert _hue_of(centre_pixel(context), model.part_rgb[1])
    hit = Picker(scene).at(WIDTH // 2, HEIGHT // 2, WIDTH, HEIGHT)
    assert hit is not None and hit.part_id == 1
    # Moved along the same reference (a drag): the card keeps each point's
    # side, the plane's offset alone moves -- into part 2, whose cut is on top
    # (at z = 1.8 now: inside the box the camera was framed on).
    scene._dirty.discard("side")
    scene.set_section(2, 1.2, "-", reference=reference)
    assert "side" not in scene._dirty
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert _hue_of(centre_pixel(context), model.part_rgb[2])
    scene.set_section(2, 0.5, "-")                       # fixed in space: nothing left
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert is_white(centre_pixel(context))


# --------------------------------------------------------------------------- #
# A wide line
# --------------------------------------------------------------------------- #

def test_a_marker_line_is_drawn_as_wide_as_asked(context):
    scene = scene_mod.Scene()
    scene.initialise()
    scene.axes.visible = False
    scene.camera.set_standard_view("top")
    scene.camera.frame(np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
                       aspect=WIDTH / HEIGHT)
    layer = scene.overlay("ruler")
    layer.edge = (0.0, 0.0, 0.0, 1.0)
    layer.on_top = True

    def dark_rows() -> int:
        context.bind()
        scene.draw(WIDTH, HEIGHT)
        column = context.read()[:, WIDTH // 2].astype(int)
        return int((column.max(axis=1) < 80).sum())

    # Along the screen's horizontal, through the middle (top view: x is up).
    layer.set([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]], style="lines")
    thin = dark_rows()
    layer.line_width = 5.0
    wide = dark_rows()
    assert 1 <= thin <= 2
    assert 4 <= wide <= 6


# --------------------------------------------------------------------------- #
# The wire view
# --------------------------------------------------------------------------- #

#: A large shell at z = 1 over a small one at z = 0, seen from the top: in the
#: shaded view the small one is behind the large one, out of reach.
COVERED_SHELL = f"""\
*KEYWORD
{nodes((0, 0, 1), (4, 0, 1), (4, 4, 1), (0, 4, 1),
       (1, 1, 0), (2, 1, 0), (2, 2, 0), (1, 2, 0))}
*PART
front
       1       1       1
*PART
back
       2       1       1
*ELEMENT_SHELL
       1       1       1       2       3       4
       2       2       5       6       7       8
*END
"""


def _pixel_of(scene, model, point, towards, step=3):
    """Where *point* is on screen, *step* pixels on towards point *towards*."""
    x, y, _ = scene.camera.project(model.points[[point, towards]], WIDTH, HEIGHT)
    d = np.array([x[1] - x[0], y[1] - y[0]])
    d /= max(np.linalg.norm(d), 1e-9)
    return int(round(x[0] + d[0] * step)), int(round(y[0] + d[1] * step))


def test_the_wire_view_draws_no_faces(context):
    scene, model = built(context, COVERED_SHELL)
    # Inside the large shell, clear of every edge: a face, then nothing.
    x, y, _ = scene.camera.project(np.array([[3.3, 3.3, 1.0]]), WIDTH, HEIGHT)
    at = (int(round(y[0])), int(round(x[0])))
    assert not is_white(context.read()[at])
    scene.wireframe = True
    scene.draw(WIDTH, HEIGHT)
    assert is_white(context.read()[at])
    # ... but the edges, in the part's colour, are there.
    x, y, _ = scene.camera.project(np.array([[0.0, 2.0, 1.0]]), WIDTH, HEIGHT)
    image = context.read()
    near = image[int(round(y[0])) - 2:int(round(y[0])) + 3,
                 max(int(round(x[0])) - 2, 0):int(round(x[0])) + 3].reshape(-1, 3)
    assert any(not is_white(p) for p in near)


def test_the_wire_view_picks_a_node_behind_a_face(context):
    """Shaded, the click on the small shell's corner lands on the large shell
    in front of it; in the wire view, on the small shell's edge and its node."""
    scene, model = built(context, COVERED_SHELL)
    picker = Picker(scene)
    at = _pixel_of(scene, model, 4, 5)              # node 5, along the edge to 6
    hit = picker.at(*at, WIDTH, HEIGHT)
    assert hit is not None and hit.part_id == 1
    scene.wireframe = True
    hit = picker.at(*at, WIDTH, HEIGHT)
    assert hit is not None and hit.part_id == 2 and hit.node_id == 5
    scene.wireframe = False
    assert picker.at(*at, WIDTH, HEIGHT).part_id == 1   # a new id image each way


# --------------------------------------------------------------------------- #
# A smooth patch of the surface
# --------------------------------------------------------------------------- #

def _slab_deck() -> str:
    """3 x 3 x 1 hexahedra: a flat top of 4 x 4 nodes at z = 1."""
    coords, ids = [], {}
    for k in range(2):
        for j in range(4):
            for i in range(4):
                ids[(i, j, k)] = len(coords) + 1
                coords.append((i, j, k))
    lines = ["*KEYWORD", nodes(*coords), "*PART", "slab", "       1       1       1",
             "*ELEMENT_SOLID"]
    eid = 1
    for j in range(3):
        for i in range(3):
            c = [ids[(i, j, 0)], ids[(i + 1, j, 0)], ids[(i + 1, j + 1, 0)], ids[(i, j + 1, 0)],
                 ids[(i, j, 1)], ids[(i + 1, j, 1)], ids[(i + 1, j + 1, 1)], ids[(i, j + 1, 1)]]
            lines.append(f"{eid:8d}{1:8d}" + "".join(f"{n:8d}" for n in c))
            eid += 1
    return "\n".join(lines + ["*END"]) + "\n"


def _bent_strip_deck(step: float = 10.0, quads: int = 6) -> str:
    """Shells along an arc, each turned *step* degrees from the one before."""
    coords = []
    for q in range(quads + 1):
        a = np.radians(step * q)
        for y in (0.0, 1.0):
            coords.append((5.0 * np.sin(a), y, 5.0 * (1.0 - np.cos(a))))
    lines = ["*KEYWORD", nodes(*coords), "*PART", "strip", "       1       1       1",
             "*ELEMENT_SHELL"]
    for q in range(quads):
        c = (2 * q + 1, 2 * q + 3, 2 * q + 4, 2 * q + 2)
        lines.append(f"{q + 1:8d}{1:8d}" + "".join(f"{n:8d}" for n in c))
    return "\n".join(lines + ["*END"]) + "\n"


def _hit_on(scene, model, picker, xyz):
    x, y, _ = scene.camera.project(np.array([xyz], float), WIDTH, HEIGHT)
    hit = picker.at(int(round(x[0])), int(round(y[0])), WIDTH, HEIGHT)
    assert hit is not None
    return hit


def test_a_surface_patch_stops_at_the_edges_of_the_face(context):
    scene, model = built(context, _slab_deck(), view="top")
    picker = Picker(scene)
    hit = _hit_on(scene, model, picker, (1.5, 1.5, 1.0))
    patch = picker.surface_patch(hit, 20.0)
    assert np.all(model.points[patch][:, 2] == 1.0) and len(patch) == 16
    # Past a right angle, the sides and the bottom join in: the whole skin.
    assert len(picker.surface_patch(hit, 100.0)) == 32


def _outward(model, corners) -> np.ndarray:
    p = model.points[corners]
    return np.cross(p[1] - p[0], p[2] - p[0])


def test_a_click_on_a_solid_names_its_face_outward_or_the_patch(context):
    scene, model = built(context, _slab_deck(), view="top")
    picker = Picker(scene)
    hit = _hit_on(scene, model, picker, (1.5, 1.5, 1.0))
    faces = picker.faces_at(hit)
    assert len(faces) == 1
    cell, corners = faces[0]
    assert len(corners) == 4 and np.all(model.points[corners][:, 2] == 1.0)
    assert _outward(model, corners)[2] > 0                 # up, out of the slab
    # Edge detection: the top up to its rim, nine quads.
    patch = picker.faces_at(hit, 20.0)
    assert len(patch) == 9 and all(_outward(model, c)[2] > 0 for _cell, c in patch)
    assert len(picker.faces_at(hit, 100.0)) == 9 + 9 + 12    # the whole skin


def test_edge_detection_works_on_the_hit_part_alone(context):
    # Kept to the part (the default), the neighbours are worked out for that
    # part's run of triangles only, and the answer is the same as over all.
    scene, model = built(context, _slab_deck(), view="top")
    picker = Picker(scene)
    hit = _hit_on(scene, model, picker, (1.5, 1.5, 1.0))
    part = picker.patch_triangles(hit, 20.0)
    every = picker.patch_triangles(hit, 20.0, same_part=False)
    assert np.array_equal(part, every) and part.sum() == 18


def test_edge_detection_of_one_part_looks_at_its_triangles_only(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="top")
    picker = Picker(scene)
    hit = _hit_on(scene, model, picker, (0.5, 0.5, 2.0))
    reached = picker.patch_triangles(hit, 100.0)
    lo, hi = scene.surface.part_range[hit.part_id]
    assert reached[lo:hi].all() and not reached[:lo].any() and not reached[hi:].any()
    assert (lo, hi) in picker._adjacency[2] and (lo, hi) != (0, scene.surface.n_tris)


def test_a_box_takes_the_solid_faces_turned_to_the_eye(context):
    scene, model = built(context, _slab_deck(), view="top")
    picker = Picker(scene)
    faces = picker.faces_in_box((0, 0, WIDTH, HEIGHT), WIDTH, HEIGHT)
    assert len(faces) == 9                                   # not the bottom, not the sides
    assert all(_outward(model, c)[2] > 0 for _cell, c in faces)


def test_solid_faces_skip_a_shells_triangle_and_turn_out(context):
    model = deck_from(_slab_deck())
    surface = surface_mod.extract(model)
    faces = surface_mod.solid_faces(model, surface.tris, surface.tri_cell)
    assert len(faces) == 9 + 9 + 12
    middle = model.points.mean(axis=0)
    for _cell, corners in faces:
        p = model.points[corners]
        assert _outward(model, corners) @ (p.mean(axis=0) - middle) > 0


def test_a_surface_patch_follows_a_gentle_bend_or_keeps_to_the_hit_face(context):
    scene, model = built(context, _bent_strip_deck(), view="top")
    picker = Picker(scene)
    first = np.radians(5.0)
    hit = _hit_on(scene, model, picker, (5.0 * np.sin(first), 0.5, 5.0 * (1 - np.cos(first))))
    # Neighbour to neighbour 10 degrees: the whole strip, at 15 degrees.
    assert len(picker.surface_patch(hit, 15.0)) == 14
    # Against the hit face: the faces within 15 degrees of it -- two quads.
    assert len(picker.surface_patch(hit, 15.0, from_seed=True)) == 6
    # Under the step, not even the neighbour.
    assert len(picker.surface_patch(hit, 5.0)) == 4


def test_a_surface_patch_leaves_out_hidden_parts_and_works_in_the_wire_view(context):
    scene, model = built(context, TWO_HEXES_TWO_PARTS, view="front")
    picker = Picker(scene)
    hit = _hit_on(scene, model, picker, (1.0, 0.5, 0.5))      # the lower hex's front
    lower = picker.surface_patch(hit, 20.0)
    assert set(model.points[lower][:, 0]) == {1.0} and len(lower) == 4   # its face only
    assert len(picker.surface_patch(hit, 20.0, same_part=False)) == 6     # and the upper's
    scene.wireframe = True
    hit = _hit_on(scene, model, picker, (1.0, 0.0, 0.5))      # on an edge of it
    assert len(picker.surface_patch(hit, 20.0)) >= 4


# -- eroded elements: the results', apart from the user's blanking -------------------

def test_an_eroded_element_leaves_the_surface_and_comes_back(context):
    scene, model = built(context, TWO_HEXES, view="top")
    scene.set_eroded(np.array([1]))                 # the upper hexahedron
    assert scene.surface.n_tris == 12               # closed again, as blanking does
    assert scene.eroded()[1] and not scene.eroded()[0]
    assert scene.visible().all(), "blanking is not touched"
    assert not scene.drawn()[1] and scene.drawn()[0]
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    assert not is_white(centre_pixel(context))
    scene.set_eroded(np.array([1]), False)
    assert scene.surface.n_tris == 20 and scene.drawn().all()


def test_showing_everything_does_not_bring_an_eroded_element_back(context):
    scene, model = built(context, TWO_HEXES)
    scene.set_visible(np.array([0]), False)         # blanked by hand
    scene.set_eroded(np.array([1]))
    scene.show_all()
    assert scene.visible().all()
    assert scene.eroded().tolist() == [False, True]
    assert scene.surface.n_tris == 12, "the eroded one is still out of the surface"
    scene.set_eroded(np.array([1]), False)
    assert scene.surface.n_tris == 20


def test_the_outside_as_it_was_counts_the_eroded_elements_in(context):
    scene, model = built(context, TWO_HEXES)
    assert len(scene.drawn_triangles(with_eroded=True)) == 20   # nothing eroded: the scene's
    scene.set_eroded(np.array([1]))
    assert len(scene.drawn_triangles()) == 12
    assert len(scene.drawn_triangles(with_eroded=True)) == 20, "the model as it was"
    scene.set_visible(np.array([1]), False)                     # blanked as well: left out
    assert len(scene.drawn_triangles(with_eroded=True)) == 12
    scene.set_visible(np.array([1]), True)
    first = scene.drawn_triangles(with_eroded=True)
    from HBMToolbox.GlView import surface as surface_mod
    calls = []
    real = surface_mod.extract
    surface_mod.extract = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    try:
        scene.set_part_visible([model.cell_pid[0]], False)       # hiding a part: no extraction
        scene.set_part_visible([model.cell_pid[0]], True)
        np.testing.assert_array_equal(scene.drawn_triangles(with_eroded=True), first)
        assert calls == []
    finally:
        surface_mod.extract = real


def test_a_blanked_element_stays_blanked_when_it_erodes_and_comes_back(context):
    scene, model = built(context, TWO_HEXES)
    scene.set_visible(np.array([1]), False)
    scene.set_eroded(np.array([1]))
    scene.set_eroded(np.array([1]), False)          # the state before it eroded
    assert not scene.visible()[1] and scene.surface.n_tris == 12


def test_a_two_coloured_marker_shows_which_side_is_seen(context):
    # Faces drawn over the model's own, front (right-hand normal to the eye)
    # in one colour and back in the other; pulled forward, they win the depth
    # test against the model faces they lie on.
    scene, model = built(context, TWO_HEXES, view="top")
    surface = scene.surface
    oriented, _c, _n, _s = surface_mod.face_normals(model, surface.tris, surface.tri_cell)
    layer = scene.overlay("sides")
    layer.fill, layer.back_fill, layer.pull_forward = (0, 0, 1, 1), (1, 0, 0, 1), True
    layer.set(model.points[oriented].reshape(-1, 3), "triangles")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    pixel = centre_pixel(context)
    assert pixel[2] > 200 and pixel[0] < 40, "the top's outward normal faces the eye"
    layer.set(model.points[oriented[:, ::-1]].reshape(-1, 3), "triangles")
    context.bind()
    scene.draw(WIDTH, HEIGHT)
    pixel = centre_pixel(context)
    assert pixel[0] > 200 and pixel[2] < 40, "turned round: the back is seen"
