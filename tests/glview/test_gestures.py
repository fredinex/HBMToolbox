"""The mouse rule with no toolkit at all: :class:`~HBMToolbox.GlView.Gestures`.

A toolkit's canvas drives the same rule; this suite needs nothing but numpy.
It covers which button made a gesture, which buttons box or click, a reversed wheel, and a
display whose pixels are not its points.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import Gestures, interaction
from HBMToolbox.GlView.camera import Camera
from HBMToolbox.GlView.interaction import LEFT, MIDDLE, RIGHT, moves_the_camera

BOX = np.array([[0.0, 0.0, 0.0], [100.0, 40.0, 180.0]])


def fresh_camera() -> Camera:
    camera = Camera()
    camera.set_standard_view("iso")
    camera.frame(BOX)
    return camera


class Rig:
    """A Gestures over a fresh camera, recording everything it reports."""

    def __init__(self, scale: float = 1.0, **options):
        self.camera = fresh_camera()
        self.redraws = 0
        self.clicks, self.boxes, self.bands, self.hovers = [], [], [], []
        self.gestures = Gestures(
            self.camera, redraw=self._redraw, size=lambda: (800, 600),
            scale=lambda: scale,
            on_click=lambda *args: self.clicks.append(args),
            on_box=lambda *args: self.boxes.append(args),
            on_band=lambda *args: self.bands.append(args),
            on_hover=lambda *args: self.hovers.append(args),
            **options)

    def _redraw(self):
        self.redraws += 1

    def drag(self, button=LEFT, *, modifier=False, start=(0, 0), end=(40, 20)):
        g = self.gestures
        g.press(button, *start, modifier=modifier)
        g.motion(*end, modifier=modifier)
        g.release(*end)


@pytest.mark.parametrize("modifier,required,expected", [
    (False, True, False),
    (True, True, True),
    (False, False, True),
    (True, False, True),
])
def test_the_rule_itself(modifier, required, expected):
    assert moves_the_camera(modifier, required) is expected


def test_the_package_hands_out_the_same_class():
    assert Gestures is interaction.Gestures


# --------------------------------------------------------------------------- #
# Which button
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("button", [LEFT, RIGHT])
def test_a_click_says_which_button_made_it(button):
    rig = Rig()
    rig.gestures.press(button, 50, 60, modifier=False)
    rig.gestures.release(51, 61)
    assert rig.clicks == [(button, 51, 61)]


def test_a_box_and_its_band_say_which_button_made_them():
    rig = Rig()
    rig.drag(RIGHT, start=(10, 10), end=(60, 40))
    assert rig.boxes == [(RIGHT, 10, 10, 50, 30)]
    assert rig.bands == [(RIGHT, (10, 10, 50, 30)), (RIGHT, None)]


def test_the_middle_button_neither_clicks_nor_boxes_by_default():
    rig = Rig()
    rig.drag(MIDDLE)
    rig.gestures.press(MIDDLE, 5, 5, modifier=False)
    rig.gestures.release(5, 5)
    assert rig.clicks == [] and rig.boxes == []


def test_which_buttons_click_and_box_is_the_application_s_to_say():
    rig = Rig(click_buttons=(LEFT, MIDDLE), box_buttons=(LEFT,))
    rig.gestures.press(MIDDLE, 5, 5, modifier=False)
    rig.gestures.release(5, 5)
    assert rig.clicks == [(MIDDLE, 5, 5)]
    rig.drag(RIGHT)
    assert rig.boxes == [], "the right button was not asked to box"


def test_the_button_held_is_known_until_it_is_released():
    rig = Rig()
    g = rig.gestures
    assert g.button is None
    g.press(RIGHT, 0, 0, modifier=False)
    assert g.button == RIGHT
    g.release(0, 0)
    assert g.button is None


# --------------------------------------------------------------------------- #
# The camera
# --------------------------------------------------------------------------- #

def test_a_drag_with_the_modifier_turns_the_camera_and_redraws():
    rig = Rig()
    before = rig.camera.position.copy()
    rig.drag(modifier=True)
    assert not np.allclose(before, rig.camera.position)
    assert rig.redraws == 1
    assert rig.clicks == [] and rig.boxes == []


def test_without_the_requirement_a_bare_drag_is_the_camera_s():
    rig = Rig(require_modifier=False)
    before = rig.camera.position.copy()
    rig.drag()
    assert not np.allclose(before, rig.camera.position)
    assert rig.boxes == []


def test_a_pan_is_measured_in_drawable_pixels():
    # On a display at 2x, a drag of 10 points is 20 pixels of the picture,
    # and the model has to follow the hand rather than move half as far.
    at_one, at_two = Rig(scale=1.0), Rig(scale=2.0)
    at_one.drag(MIDDLE, modifier=True, end=(20, 0))
    at_two.drag(MIDDLE, modifier=True, end=(10, 0))
    assert at_two.camera.focal_point == pytest.approx(at_one.camera.focal_point)


def test_the_wheel_zooms_only_with_the_modifier_and_says_so():
    rig = Rig()
    before = rig.camera.parallel_scale
    assert rig.gestures.wheel(1.0, modifier=False) is False
    assert rig.camera.parallel_scale == before
    assert rig.gestures.wheel(1.0, modifier=True) is True
    assert rig.camera.parallel_scale < before


def test_a_reversed_wheel_zooms_the_other_way():
    normal, reversed_ = Rig(), Rig(wheel_sign=-1.0)
    normal.gestures.wheel(1.0, modifier=True)
    reversed_.gestures.wheel(-1.0, modifier=True)
    assert reversed_.camera.parallel_scale == pytest.approx(
        normal.camera.parallel_scale)


def test_a_wheel_turn_of_nothing_is_used_but_does_not_redraw():
    rig = Rig()
    assert rig.gestures.wheel(0.0, modifier=True) is True
    assert rig.redraws == 0


# --------------------------------------------------------------------------- #
# Hovering, leaving, and gestures that never finished
# --------------------------------------------------------------------------- #

def test_moving_with_no_button_down_is_a_hover():
    rig = Rig()
    rig.gestures.motion(12, 34, modifier=False)
    rig.gestures.leave()
    assert rig.hovers == [(12, 34), (None, None)]


def test_a_motion_the_event_says_is_not_a_drag_is_a_hover_after_all():
    # The release went missing -- let go outside a window without the capture
    # -- so a press is still on record. The event knows better.
    rig = Rig()
    rig.gestures.press(LEFT, 0, 0, modifier=False)
    rig.gestures.motion(30, 30, modifier=False, dragging=False)
    assert rig.hovers == [(30, 30)]
    assert rig.bands == []


def test_a_cancelled_gesture_takes_its_band_away_and_selects_nothing():
    rig = Rig()
    g = rig.gestures
    g.press(LEFT, 10, 10, modifier=False)
    g.motion(80, 60, modifier=False)
    g.cancel()
    assert rig.bands[-1] == (LEFT, None)
    g.release(85, 65)                      # a release with no press of its own
    assert rig.boxes == [] and rig.clicks == []
