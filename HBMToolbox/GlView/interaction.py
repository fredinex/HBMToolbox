"""What the mouse means over a 3D view, with no toolkit in it.

The rule was born in a wx canvas and lives here, apart from any toolkit: a
rule a canvas only calls into is one every canvas can use. A toolkit's canvas
translates its own mouse events into the five calls below --
:meth:`Gestures.press`, :meth:`~Gestures.motion`, :meth:`~Gestures.release`,
:meth:`~Gestures.wheel`, :meth:`~Gestures.leave` -- and
:meth:`~Gestures.cancel` when the capture is taken away. Everything that
decides *what* a gesture is -- camera or picking, click or drag, which way the
band runs -- happens here, once, and is tested without a window.

**A camera gesture is one made with Ctrl or Shift held** (see
:func:`moves_the_camera`). With a modifier: left drag orbits, middle drag
pans, right drag spins the model in the plane of the screen, the wheel zooms.
Without one, the mouse is the application's: a click names what is under it,
and a drag boxes a region -- reported as it grows to *on_band*, and once as a
rectangle to *on_box* when the button comes up.

Positions are in the window's own coordinates -- top-left origin, logical
pixels, as both Qt and wx deliver them. The camera works in drawable pixels,
which on a scaled display are more; *scale* says how many.

Buttons are named ``"left"``, ``"middle"`` and ``"right"`` (:data:`LEFT` and
friends), and every callback that reports a gesture says which button made
it, because an application's plain buttons usually mean different things.
"""

from __future__ import annotations

#: The buttons, by name. Strings rather than a toolkit's numbers, so that a
#: callback can be written once for every toolkit.
LEFT = "left"
MIDDLE = "middle"
RIGHT = "right"


def moves_the_camera(modifier: bool, require_modifier: bool = True) -> bool:
    """Whether a gesture made with *modifier* held is the camera's.

    *modifier* is "Ctrl or Shift is down", read by the caller from its own
    event. *require_modifier* is what makes the rule optional. A view that
    picks has to share the mouse and a modifier is the cheapest way to say
    which job is meant; a view that does not pick has nothing to share it
    with, and there a bare drag turning the model is what every other viewer
    in this field does.

    Either modifier does, rather than one for each gesture, because the
    gesture is already chosen by the button and the wheel. And it is taken
    from the live event, not from what was held when the button went down, so
    reaching for Ctrl in the middle of a drag starts turning the model there
    and then, and letting go of it stops.
    """
    return bool(modifier) or not require_modifier


class Gestures:
    """Mouse events in, camera moves and picking gestures out.

    A drag that moved the camera never becomes a click on release -- a viewer
    where letting go of a rotation also selects whatever ended up under the
    cursor is a viewer nobody can aim.

    *redraw* is called after every camera move. *size* answers the drawable
    size in pixels and *scale* the pixels per logical unit; both are asked on
    use, because a window is resized and moved between screens.

    The callbacks, all optional:

      ``on_click(button, x, y)``           a press and release that did not
                                           move, of a button in *click_buttons*
      ``on_box(button, x, y, w, h)``       a bare drag of a button in
                                           *box_buttons*, on release
      ``on_band(button, rect | None)``     that drag as it grows, ``(x, y, w,
                                           h)``; ``None`` takes it away
      ``on_hover(x, y)``                   the pointer moving with no button
                                           down; ``(None, None)`` on leaving
    """

    #: How far the pointer may move between press and release and still count
    #: as a click rather than a drag. Three pixels is about the shake of a
    #: hand on a mouse button.
    CLICK_SLOP = 3

    def __init__(self, camera, *, redraw, size, scale=None, on_click=None,
                 on_box=None, on_band=None, on_hover=None,
                 require_modifier: bool = True,
                 box_buttons=(LEFT, RIGHT), click_buttons=(LEFT, RIGHT),
                 wheel_sign: float = 1.0) -> None:
        self.camera = camera
        self._redraw = redraw
        self._size = size
        self._scale = scale if scale is not None else (lambda: 1.0)
        self.on_click = on_click
        self.on_box = on_box
        self.on_band = on_band
        self.on_hover = on_hover
        #: Whether a camera gesture has to be made with Ctrl or Shift held.
        self.require_modifier = bool(require_modifier)
        #: Which bare drags box a region. Left is the one a hand reaches for;
        #: right is there because the wx viewers had it first.
        self.box_buttons = frozenset(box_buttons)
        self.click_buttons = frozenset(click_buttons)
        #: +1 zooms in on a wheel turned away from the reader; -1 the other
        #: way round.
        self.wheel_sign = float(wheel_sign)
        self._from: tuple[int, int] | None = None
        self._down_at: tuple[int, int] | None = None
        self._button: str | None = None
        self._box_from: tuple[int, int] | None = None
        self._turned = False        # did this drag move the camera at all?

    # -- state ------------------------------------------------------------ #

    @property
    def button(self) -> str | None:
        """The button held down now, or ``None``."""
        return self._button

    def _camera_gesture(self, modifier: bool) -> bool:
        return moves_the_camera(modifier, self.require_modifier)

    def _band(self, rect) -> None:
        if self.on_band is not None:
            self.on_band(self._button, rect)

    @staticmethod
    def _box(start, at) -> tuple[int, int, int, int]:
        """``(x, y, w, h)`` of the rectangle between two points."""
        return (min(start[0], at[0]), min(start[1], at[1]),
                abs(at[0] - start[0]), abs(at[1] - start[1]))

    # -- the events -------------------------------------------------------- #

    def press(self, button: str, x: int, y: int, *, modifier: bool) -> None:
        """A button went down at (*x*, *y*)."""
        self._from = self._down_at = (x, y)
        self._button = button
        self._turned = False
        if (button in self.box_buttons and self.on_box is not None
                and not self._camera_gesture(modifier)):
            self._box_from = (x, y)

    def motion(self, x: int, y: int, *, modifier: bool,
               dragging: bool = True) -> None:
        """The pointer moved to (*x*, *y*).

        With no button down that is a hover; with one down, a step of a drag.
        *dragging* is the event's own word on whether a button is held, for
        the case where a release went missing -- the pointer let go outside a
        window that did not have the capture -- and a press is still on
        record that the hand is no longer making.
        """
        at = (x, y)
        if self._from is None or not dragging:
            if self.on_hover is not None:
                self.on_hover(x, y)
            return
        was, self._from = self._from, at
        dx, dy = at[0] - was[0], at[1] - was[1]
        if not self._camera_gesture(modifier):
            # No modifier: the mouse is picking's. Show the band being
            # dragged -- a selection you cannot see while you make it is one
            # you make twice. The drag is still tracked, so that pressing
            # Ctrl part-way through carries on from here rather than jumping
            # by everything the pointer did meanwhile.
            if self._box_from is not None:
                self._band(self._box(self._box_from, at))
            return
        if self._box_from is not None:
            # The modifier arrived mid-drag: this is a camera move now, and
            # the band it started as goes away rather than being left behind.
            self._box_from = None
            self._band(None)
        scale = self._scale()
        if self._button == LEFT:
            self.camera.orbit(dx, dy)
        elif self._button == MIDDLE:
            width, height = self._size()
            self.camera.pan(dx * scale, dy * scale, width, height)
        elif self._button == RIGHT:
            # Spin takes both ends of the step and not a delta: the angle it
            # turns by is measured about the middle of the view, so where the
            # step happened matters as much as how long it was. In pixels,
            # like pan, because the centre it is measured from is in pixels.
            width, height = self._size()
            self.camera.spin(was[0] * scale, was[1] * scale,
                             at[0] * scale, at[1] * scale, width, height)
        else:
            return                            # nothing is bound to the rest
        self._turned = True
        self._redraw()

    def release(self, x: int, y: int) -> None:
        """The button went up at (*x*, *y*)."""
        button = self._button
        start, box_from, turned = self._forget()
        if start is None or turned:
            # No press of its own, or a drag that turned the model: it does
            # not also select whatever the cursor happened to land on.
            return
        if self.on_band is not None:
            self.on_band(button, None)        # the band is over either way
        moved = max(abs(x - start[0]), abs(y - start[1]))
        if box_from is not None and moved > self.CLICK_SLOP:
            self.on_box(button, *self._box(box_from, (x, y)))
        elif button in self.click_buttons and moved <= self.CLICK_SLOP:
            if self.on_click is not None:
                self.on_click(button, x, y)

    def wheel(self, notches: float, *, modifier: bool, at=None) -> bool:
        """The wheel turned by *notches* (positive away from the reader).

        *at* is where the pointer is, ``(x, y)``, when the canvas knows. The
        zoom itself is about the camera's pivot (:meth:`Camera.zoom`); a
        caller that zooms about what is under the pointer reads *at* to choose
        that pivot first.

        Answers whether it was used. A bare wheel turn is nobody's here --
        zooming without being asked is how a reader loses the view they had
        set up -- and the caller hands it on to a parent.
        """
        if not self._camera_gesture(modifier):
            return False
        if notches:
            self.camera.zoom(notches * self.wheel_sign)
            self._redraw()
        return True

    def leave(self) -> None:
        """The pointer left the window."""
        if self.on_hover is not None:
            self.on_hover(None, None)

    def cancel(self) -> None:
        """The gesture is over without a release -- the capture went elsewhere.

        Not a click and not a box: the reader did not let go of the button
        here, and finishing a selection on their behalf is a selection they
        did not make. The band goes away, which is the one thing on screen
        that would otherwise be left behind.
        """
        button = self._button
        self._forget()
        if self.on_band is not None:
            self.on_band(button, None)

    def _forget(self):
        """Drop everything the press set up, and say what it was."""
        start, box_from, turned = self._down_at, self._box_from, self._turned
        self._from = self._down_at = self._box_from = None
        self._button = None
        self._turned = False
        return start, box_from, turned
