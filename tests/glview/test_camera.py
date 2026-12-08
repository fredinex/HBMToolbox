"""The camera: that it frames, turns and projects as a camera has to.

Stated as properties -- a point at the focal point lands in the middle, a full
turn comes back, a pan moves by the pixels it was given, a spin follows the
hand -- rather than against another library's camera.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView.camera import PLANE_VIEWS, STANDARD_VIEWS, Camera

BOX = np.array([[0.0, 0.0, 0.0], [100.0, 40.0, 180.0]])


def fitted(width: int = 800, height: int = 600) -> Camera:
    camera = Camera()
    camera.set_standard_view("iso")
    camera.frame(BOX, aspect=width / height)
    return camera


def test_the_focal_point_lands_in_the_middle_of_the_viewport():
    camera = fitted()
    x, y, _ = camera.project(camera.focal_point.reshape(1, 3), 800, 600)
    assert x[0] == pytest.approx(400.0, abs=0.5)
    assert y[0] == pytest.approx(300.0, abs=0.5)


def test_framing_puts_the_whole_model_inside_the_viewport():
    camera = fitted()
    corners = np.array(np.meshgrid(*BOX.T)).reshape(3, -1).T
    x, y, depth = camera.project(corners, 800, 600)
    assert x.min() >= 0 and x.max() <= 800
    assert y.min() >= 0 and y.max() <= 600
    assert np.abs(depth).max() <= 1.0


def test_framing_keeps_the_direction_the_camera_was_already_looking_from():
    # Re-framing after a resize, or after something is hidden, must not undo
    # a rotation the reader made.
    camera = fitted()
    camera.orbit(37, -11)
    before = camera.direction.copy()
    camera.frame(BOX, aspect=4 / 3)
    assert camera.direction == pytest.approx(before, abs=1e-12)


def test_a_narrow_window_widens_the_scale_so_the_model_still_fits():
    wide, tall = fitted(800, 400), fitted(400, 800)
    assert tall.parallel_scale > wide.parallel_scale


def test_a_full_turn_comes_back_where_it_started():
    camera = fitted()
    start = camera.position.copy()
    for _ in range(8):
        camera.azimuth(45.0)
    assert camera.position == pytest.approx(start, abs=1e-9)


def test_zooming_out_and_back_in_is_exact():
    camera = fitted()
    scale = camera.parallel_scale
    camera.zoom(3)
    assert camera.parallel_scale < scale
    camera.zoom(-3)
    assert camera.parallel_scale == pytest.approx(scale)


def test_panning_moves_the_model_by_the_pixels_it_was_given():
    camera = fitted()
    point = camera.focal_point.reshape(1, 3)
    before = camera.project(point, 800, 600)
    camera.pan(30, -20, 800, 600)
    after = camera.project(point, 800, 600)
    assert after[0][0] - before[0][0] == pytest.approx(30.0, abs=0.5)
    assert after[1][0] - before[1][0] == pytest.approx(-20.0, abs=0.5)


def test_the_up_vector_stays_square_to_the_view_after_many_drags():
    camera = fitted()
    for _ in range(200):
        camera.orbit(13, 7)
    assert float(np.dot(camera.view_up, camera.forward)) == pytest.approx(0.0, abs=1e-9)
    assert float(np.linalg.norm(camera.view_up)) == pytest.approx(1.0)


@pytest.mark.parametrize("name", sorted(STANDARD_VIEWS))
def test_each_standard_view_looks_from_where_it_says(name):
    direction, _ = STANDARD_VIEWS[name]
    camera = Camera()
    camera.set_standard_view(name)
    camera.frame(BOX)
    wanted = np.asarray(direction, float)
    wanted /= np.linalg.norm(wanted)
    assert camera.direction == pytest.approx(wanted, abs=1e-12)


def test_the_top_view_puts_the_front_of_the_model_at_the_top_of_the_picture():
    # "top" looks down +z with +x up, so a point further along +x must come
    # out higher in the window (which counts y downwards).
    camera = Camera()
    camera.set_standard_view("top")
    camera.frame(BOX)
    points = np.array([[0.0, 20.0, 90.0], [100.0, 20.0, 90.0]])
    _, y, _ = camera.project(points, 800, 600)
    assert y[1] < y[0]


@pytest.mark.parametrize("name", PLANE_VIEWS)
def test_a_plane_view_has_its_first_axis_to_the_right_and_its_second_up(name):
    """'+xy': x to the right, y up, seen from +z; '-xy' from -z, y still up
    -- and x then to the left."""
    sign = 1.0 if name[0] == "+" else -1.0
    right, up = ("xyz".index(name[1]), "xyz".index(name[2]))
    camera = Camera()
    camera.set_standard_view(name)
    camera.frame(BOX)
    centre = BOX.mean(axis=0)
    along_right, along_up = centre.copy(), centre.copy()
    along_right[right] += 10.0
    along_up[up] += 10.0
    x, y, _ = camera.project(np.array([centre, along_right, along_up]), 800, 600)
    assert np.sign(x[1] - x[0]) == sign and abs(y[1] - y[0]) < 1e-6
    assert y[2] < y[0] and abs(x[2] - x[0]) < 1e-6


# --------------------------------------------------------------------------- #
# How much depth the projection admits
# --------------------------------------------------------------------------- #

def test_framing_puts_the_depth_range_around_the_model():
    camera = fitted()
    corners = np.array(np.meshgrid(*BOX.T)).reshape(3, -1).T
    assert np.abs(camera.project(corners, 800, 600)[2]).max() <= 1.0


def test_something_beside_the_model_is_clipped_until_the_camera_covers_it():
    # The bug this exists for: a cross section's cutting plane is cut to the
    # size of the *model*, not of the part it cuts, so seen edge-on it reaches
    # past a far plane put around the model alone -- and is clipped away
    # whole rather than drawn as the line it is.
    camera = fitted()
    span = float((BOX[1] - BOX[0]).max())
    far_off = BOX.mean(axis=0) + np.array([0.0, span, 0.0])
    assert np.abs(camera.project(far_off.reshape(1, 3), 800, 600)[2][0]) > 1.0

    camera.cover(np.array([far_off - 1.0, far_off + 1.0]))
    assert np.abs(camera.project(far_off.reshape(1, 3), 800, 600)[2][0]) <= 1.0


def test_covering_moves_nothing_that_can_be_seen():
    camera = fitted()
    before = (camera.position.copy(), camera.focal_point.copy(),
              camera.view_up.copy(), camera.parallel_scale)
    at = camera.project(BOX.mean(axis=0).reshape(1, 3), 800, 600)[:2]
    camera.cover(np.array([[-500.0, -500.0, -500.0], [500.0, 500.0, 500.0]]))
    assert camera.position == pytest.approx(before[0])
    assert camera.focal_point == pytest.approx(before[1])
    assert camera.view_up == pytest.approx(before[2])
    assert camera.parallel_scale == pytest.approx(before[3])
    # flat: pytest >= 9.2 refuses approx() of nested arrays
    assert np.ravel(camera.project(BOX.mean(axis=0).reshape(1, 3), 800, 600)[:2]) == \
        pytest.approx(np.ravel(at))


def test_covering_only_ever_widens():
    camera = fitted()
    camera.cover(np.array([[-500.0, -500.0, -500.0], [500.0, 500.0, 500.0]]))
    near, far = camera.clipping_range()
    camera.cover(BOX)                         # smaller: nothing to give back
    assert camera.clipping_range() == pytest.approx((near, far))


def test_framing_again_puts_the_range_back_around_the_model():
    # Which is why the scene asks for the cover every frame rather than once.
    camera = fitted()
    camera.cover(np.array([[-500.0, -500.0, -500.0], [500.0, 500.0, 500.0]]))
    wide = camera.clipping_range()
    camera.frame(BOX, aspect=4 / 3)
    assert camera.clipping_range()[1] - camera.clipping_range()[0] < wide[1] - wide[0]


# --------------------------------------------------------------------------- #
# The pivot -- what the model turns about
# --------------------------------------------------------------------------- #

#: A corner of the box, well off the middle, so that turning about it is
#: plainly a different thing from turning about the focal point.
NODE = np.array([90.0, 35.0, 12.0])


def _screen(camera: Camera, point, width=800, height=600):
    x, y, _ = camera.project(np.asarray(point, float).reshape(1, 3), width, height)
    return np.array([x[0], y[0]])


def test_with_no_pivot_the_camera_turns_about_the_focal_point():
    # The default is not a generalisation of what was there before -- it is
    # what was there before.
    camera = fitted()
    assert not camera.has_pivot
    assert camera.pivot == pytest.approx(camera.focal_point)
    at = _screen(camera, camera.focal_point)
    camera.orbit(33, -17)
    camera.roll(25)
    assert _screen(camera, camera.focal_point) == pytest.approx(at, abs=1e-9)


def test_a_chosen_pivot_stays_where_it_is_on_the_screen_while_the_model_turns():
    # The whole of what a centre of rotation is: the node the reader picked
    # does not move, and everything else goes round it.
    camera = fitted()
    camera.set_pivot(NODE)
    assert camera.has_pivot
    at = _screen(camera, NODE)
    for dx, dy in ((40, 0), (0, 25), (-13, -9), (7, 31), (60, -40)):
        camera.orbit(dx, dy)
        assert _screen(camera, NODE) == pytest.approx(at, abs=1e-9)
    # The control: the middle of the model, which is what the camera turns
    # about when no pivot is chosen, has left the middle of the picture. A
    # camera that ignored the pivot would have kept it there and passed
    # everything above by doing nothing.
    centre = fitted().focal_point
    assert np.linalg.norm(_screen(camera, centre) - [400.0, 300.0]) > 20.0


def test_a_spin_turns_about_the_chosen_pivot_too():
    camera = fitted()
    camera.set_pivot(NODE)
    at = _screen(camera, NODE)
    camera.spin(700, 200, 400, 120, 800, 600)
    assert _screen(camera, NODE) == pytest.approx(at, abs=1e-9)


def test_a_spin_about_a_pivot_measures_the_hand_round_the_pivot():
    # A quarter turn swept round the node's place on the screen is a quarter
    # turn of the model about it -- the same sweep round the middle of the
    # view would read as some other angle.
    camera = fitted()
    camera.set_pivot(NODE)
    px, py = _screen(camera, NODE)
    up_before = camera.view_up.copy()
    camera.spin(px + 100, py, px, py - 100, 800, 600)
    assert float(up_before @ camera.view_up) == pytest.approx(0.0, abs=1e-9)


def test_a_zoom_keeps_the_pivot_where_it_is_on_the_screen():
    camera = fitted()
    camera.set_pivot(NODE)
    at = _screen(camera, NODE)
    scale = camera.parallel_scale
    camera.zoom(3)
    assert camera.parallel_scale < scale
    assert _screen(camera, NODE) == pytest.approx(at, abs=1e-6)
    camera.zoom(-5)
    assert _screen(camera, NODE) == pytest.approx(at, abs=1e-6)
    plain = fitted()                         # no pivot: about the middle
    middle = _screen(plain, plain.focal_point)
    plain.zoom(3)
    assert _screen(plain, plain.focal_point) == pytest.approx(middle, abs=1e-9)
    assert np.linalg.norm(_screen(plain, NODE) - at) > 5.0      # the control


def test_on_axis_is_the_middle_of_the_view_at_the_depth_of_a_point():
    camera = fitted()
    camera.set_pivot(NODE)
    camera.orbit(200, 0)                     # far round: the focal point leaves the model
    point = camera.on_axis(NODE)
    assert _screen(camera, point) == pytest.approx([400.0, 300.0], abs=1e-6)
    assert float((point - NODE) @ camera.forward) == pytest.approx(0.0, abs=1e-9)


def test_a_pan_slides_the_view_over_a_model_the_pivot_stays_pinned_to():
    # A chosen pivot is a point in the world -- a node -- so panning the view
    # does not take it with it. The default pivot is the focal point and
    # therefore does pan, which is the behaviour that was there before.
    chosen, default = fitted(), fitted()
    chosen.set_pivot(NODE)
    was_chosen, was_default = chosen.pivot.copy(), default.pivot.copy()
    chosen.pan(50, -30, 800, 600)
    default.pan(50, -30, 800, 600)
    assert chosen.pivot == pytest.approx(was_chosen), "a node does not pan"
    assert np.abs(default.pivot - was_default).max() > 1.0, "the default does"


def test_giving_the_pivot_up_turns_about_the_middle_again():
    camera = fitted()
    camera.set_pivot(NODE)
    camera.orbit(20, 10)
    camera.clear_pivot()
    assert not camera.has_pivot
    assert camera.pivot == pytest.approx(camera.focal_point)
    at = _screen(camera, camera.focal_point)
    camera.orbit(25, -35)
    assert _screen(camera, camera.focal_point) == pytest.approx(at, abs=1e-9)


def test_setting_a_pivot_does_not_move_the_picture():
    # It changes the next turn and nothing else, which is why the window has
    # to say that it happened.
    camera = fitted()
    before = (camera.position.copy(), camera.focal_point.copy(),
              camera.view_up.copy(), camera.parallel_scale)
    camera.set_pivot(NODE)
    assert camera.position == pytest.approx(before[0])
    assert camera.focal_point == pytest.approx(before[1])
    assert camera.view_up == pytest.approx(before[2])
    assert camera.parallel_scale == pytest.approx(before[3])


def test_the_pivot_is_kept_from_the_caller_s_array():
    camera = fitted()
    point = NODE.copy()
    camera.set_pivot(point)
    point += 1000.0
    assert camera.pivot == pytest.approx(NODE)


# --------------------------------------------------------------------------- #
# Spin -- turning the model in the plane of the screen
# --------------------------------------------------------------------------- #

def _front_camera() -> Camera:
    """Looking from +x with +z up, so screen-up is +z and screen-right is +y."""
    camera = Camera()
    camera.focal_point = np.zeros(3)
    camera.position = np.array([10.0, 0.0, 0.0])
    camera.view_up = np.array([0.0, 0.0, 1.0])
    camera.frame(np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    return camera


def test_a_spin_turns_the_model_the_way_the_hand_went():
    # The reading that says the gesture is the right way round: sweep the
    # hand a quarter turn anticlockwise about the middle of the view, and the
    # top of the model has to end up at the left of it.
    camera = _front_camera()
    width, height = 800, 600
    top = np.array([[0.0, 0.0, 1.0]])
    x0, y0, _ = camera.project(top, width, height)
    assert y0[0] < height / 2 and x0[0] == pytest.approx(width / 2, abs=0.5)

    # From due right of the centre to due above it: 90 degrees anticlockwise.
    camera.spin(width / 2 + 100, height / 2, width / 2, height / 2 - 100,
                width, height)
    # A quarter turn anticlockwise takes it to exactly the same distance out
    # from the centre, due left. The projection is isotropic -- both axes are
    # `parallel_scale` over half the height in pixels -- so the distance is
    # preserved to the pixel and not just approximately.
    reach = height / 2 - y0[0]
    x1, y1 = camera.project(top, width, height)[:2]
    assert x1[0] == pytest.approx(width / 2 - reach, abs=0.5)
    assert y1[0] == pytest.approx(height / 2, abs=0.5)


def test_a_spin_turns_by_the_angle_swept_and_not_by_the_pixels_dragged():
    # Twice round the centre is two full turns, however far the hand went to
    # do it -- which is what makes it a spin rather than another rate.
    near, far = _front_camera(), _front_camera()
    width, height = 800, 600
    for camera, radius in ((near, 20.0), (far, 250.0)):
        angles = np.linspace(0.0, 2.0 * np.pi, 60)
        points = np.column_stack([width / 2 + radius * np.cos(angles),
                                  height / 2 - radius * np.sin(angles)])
        for (fx, fy), (tx, ty) in zip(points[:-1], points[1:], strict=True):
            camera.spin(fx, fy, tx, ty, width, height)
    assert near.view_up == pytest.approx(far.view_up, abs=1e-9)
    # A whole turn comes back where it started.
    assert near.view_up == pytest.approx(_front_camera().view_up, abs=1e-9)


def test_a_spin_across_the_cut_of_the_angle_does_not_jump_a_whole_turn():
    # `arctan2` is cut at 180 degrees, which is due left of the centre. VTK
    # measures the two angles independently and subtracts, so a step across
    # the cut reads as very nearly a whole turn the other way -- and a drag
    # along the left of the window crosses it.
    camera = _front_camera()
    width, height = 800, 600
    before = camera.view_up.copy()
    camera.spin(width / 2 - 100, height / 2 - 1,
                width / 2 - 100, height / 2 + 1, width, height)
    turned = np.degrees(np.arccos(np.clip(before @ camera.view_up, -1.0, 1.0)))
    assert turned < 2.0, f"a two-pixel step turned the model by {turned:.0f} degrees"


def test_a_spin_leaves_the_eye_and_what_it_looks_at_alone():
    camera = _front_camera()
    position, focal = camera.position.copy(), camera.focal_point.copy()
    camera.spin(500, 200, 300, 420, 800, 600)
    assert camera.position == pytest.approx(position)
    assert camera.focal_point == pytest.approx(focal)
    assert camera.view_up @ camera.forward == pytest.approx(0.0, abs=1e-12)


def test_unproject_turns_project_round():
    camera = Camera()
    camera.set_standard_view("iso")
    camera.frame(np.array([[-1.0, -2.0, 0.0], [3.0, 1.0, 5.0]]), aspect=1.5)
    points = np.array([[0.0, 0.0, 0.0], [2.5, -1.0, 4.0], [-0.7, 0.3, 1.1]])
    x, y, depth = camera.project(points, 300, 200)
    for index, point in enumerate(points):
        back = camera.unproject(x[index], y[index], depth[index], 300, 200)
        assert back == pytest.approx(point, abs=1e-9)


def test_a_new_camera_has_a_whole_view_matrix():
    """Before a model aims it: up across the line of sight, so the triad (and
    anything drawn) has three axes, not a matrix that lost a row."""
    rotation = Camera().view_matrix()[:3, :3]
    assert np.allclose(rotation @ rotation.T, np.eye(3))
    assert np.allclose(rotation[1], [0.0, 1.0, 0.0])         # y up on screen
