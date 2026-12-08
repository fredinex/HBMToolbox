"""A parallel camera, and the matrices it hands the shaders.

Parallel projection throughout, and not as a default anyone is expected to
change: a model being measured wants no perspective divide, because a
perspective divide makes two parts at different depths incomparable by eye.

The state is VTK's -- position, focal point, view up, parallel scale -- and so
are the gestures: azimuth and elevation about the focal point at half a degree
per pixel, ``OrthogonalizeViewUp`` after each, a scale divided by 1.1 per wheel
notch, and a spin that rolls by the angle the cursor sweeps about the middle of
the view. Those numbers are copied rather than chosen, so that the same drag
turns the same model by the same amount in every viewer built on this one, and
nobody has to re-learn a mouse when moving between them.

Nothing here touches OpenGL or wx. It is arithmetic over four numpy arrays, and
the tests state it as properties a camera has to have. (They held it against
``vtkCamera`` too, while VTK was still in this repository.)
"""

from __future__ import annotations

import numpy as np

#: Which way a named view looks from, and which way is up in it. LS-DYNA human
#: body models stand in z, so +z is up; "front" looks from +x, "side" from -y
#: (a profile facing right, the way a crash profile is drawn), "top" from +z
#: with the front of the model at the top of the picture.
STANDARD_VIEWS: dict[str, tuple[tuple, tuple]] = {
    "front": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)),
    "iso": ((1.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
    # The coordinate planes, a pre-processor's way: "+xy" has x to the right
    # and y up, which puts the eye on the side x cross y points to (+z);
    # "-xy" looks at the same plane from the other side, y still up.
    "+xy": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "-xy": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "+yz": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "-yz": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "+xz": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "-xz": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    # Isometric, looking *along* +x, +y and -z -- down onto the model from
    # above, behind and to the right -- z up: the usual Iso view.
    "+x+y-z": ((-1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
}

#: The coordinate-plane views, in the order a view bar offers them.
PLANE_VIEWS = ("+xy", "-xy", "+yz", "-yz", "+xz", "-xz")

#: The view a model is first framed in. Front, side and top at once is what
#: tells a rib cage from a flat outline before anyone has touched the mouse.
OPENING_VIEW = "iso"

#: Degrees per pixel of drag, and scale per wheel notch:
#: ``vtkInteractorStyleTrackballCamera``'s own two numbers.
DEGREES_PER_PIXEL = 0.5
ZOOM_PER_NOTCH = 1.1


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Rodrigues' rotation of *degrees* about *axis*, as a 3x3 matrix."""
    axis = _unit(np.asarray(axis, float))
    angle = np.radians(degrees)
    cross = np.array([[0.0, -axis[2], axis[1]],
                      [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]])
    return (np.eye(3) + np.sin(angle) * cross
            + (1.0 - np.cos(angle)) * (cross @ cross))


class Camera:
    """Where the eye is, what it looks at, and how much of the world fits."""

    def __init__(self) -> None:
        self.focal_point = np.zeros(3)
        self.position = np.array([0.0, 0.0, 1.0])
        # Up must not lie along the line of sight (+z here): the view matrix
        # would lose a row, and the triad its arrows, until a model aimed the
        # camera. The "+xy" view: x to the right, y up.
        self.view_up = np.array([0.0, 1.0, 0.0])
        #: Half the height of the viewport, in world units.
        self.parallel_scale = 1.0
        #: The scene, so that near and far can be put around it.
        self._bounds = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
        #: A point to turn about that is not the focal point, or ``None``.
        #: See :attr:`pivot`.
        self._pivot: np.ndarray | None = None

    def copy_from(self, other: Camera) -> None:
        """Take *other*'s state, as copies: the two cameras are independent
        afterwards, so turning one does not turn the other."""
        self.focal_point = np.array(other.focal_point, float)
        self.position = np.array(other.position, float)
        self.view_up = np.array(other.view_up, float)
        self.parallel_scale = float(other.parallel_scale)
        self._bounds = np.array(other._bounds, float)
        self._pivot = None if other._pivot is None else np.array(other._pivot, float)

    # -- where it is ------------------------------------------------------ #

    @property
    def direction(self) -> np.ndarray:
        """Unit vector from the focal point towards the eye."""
        return _unit(self.position - self.focal_point)

    @property
    def forward(self) -> np.ndarray:
        """Unit vector the eye looks along."""
        return -self.direction

    @property
    def right(self) -> np.ndarray:
        return _unit(np.cross(self.forward, self.view_up))

    @property
    def pivot(self) -> np.ndarray:
        """The point the camera turns about.

        The focal point unless one was chosen, which is what makes every
        rotation here VTK's when nobody has asked for anything else: VTK turns
        about the focal point and has no notion of a separate centre.

        A chosen pivot is a point in the *world* -- a node of the model -- so
        it stays on that node while the camera moves, and a pan slides the
        view over a model that is still pinned at the same place. The default
        pivot is the focal point itself and therefore pans with it, which is
        the behaviour that was there before there was a pivot at all.
        """
        return self.focal_point if self._pivot is None else self._pivot

    @property
    def has_pivot(self) -> bool:
        """Whether a point was chosen, rather than the focal point standing in."""
        return self._pivot is not None

    def set_pivot(self, point) -> None:
        """Turn about *point* from now on, without moving the picture.

        Nothing about the view changes here -- not the eye, not what it looks
        at, not the scale. Only the next turn is different, which is the whole
        of what choosing a centre of rotation means. Setting it is therefore
        invisible until the model is turned, and the caller is the one placed
        to say so.
        """
        self._pivot = np.asarray(point, float).reshape(3).copy()

    def clear_pivot(self) -> None:
        """Turn about the focal point again."""
        self._pivot = None

    def on_axis(self, point) -> np.ndarray:
        """The middle of the view at the depth of *point*: where the line of
        sight through the focal point crosses the plane through *point*
        parallel to the screen.

        The focal point is in the middle of the view, but its depth is where
        framing put it and every turn about a node away from the middle
        carries it further in front of or behind the model -- a quarter turn
        about a node half a model away leaves it half a model deep. Turning
        about it then swings the model round a point it is nowhere near. A
        pivot here, at the depth of the model, is the middle of the view the
        way a reader means it.
        """
        point = np.asarray(point, float).reshape(3)
        forward = self.forward
        return self.focal_point + forward * float((point - self.focal_point) @ forward)

    def _turn(self, matrix: np.ndarray) -> None:
        """Carry the whole camera round the pivot by *matrix*.

        The eye *and* what it looks at, because a rotation about a point the
        camera is not pointed at has to swing the aim as well -- otherwise the
        model would turn about the chosen node while the view kept staring
        past it. With the pivot at the focal point the second line is a
        rotation of the zero vector and the first is VTK's own, so the default
        case is not a generalisation of the old behaviour but literally it.
        """
        pivot = np.array(self.pivot, float)     # read once: both lines use it
        self.position = pivot + matrix @ (self.position - pivot)
        self.focal_point = pivot + matrix @ (self.focal_point - pivot)

    def orthogonalize_view_up(self) -> None:
        """Put the up vector back at right angles to the view direction.

        Called after every rotation, as VTK does: without it the successive
        small errors of an elevation drag tilt the horizon, and a model that
        was upright ends up leaning.
        """
        self.view_up = _unit(np.cross(self.right, self.forward))

    def look_from(self, direction, view_up) -> None:
        """Aim the camera along *direction*, keeping what it looks at."""
        distance = float(np.linalg.norm(self.position - self.focal_point)) or 1.0
        self.position = self.focal_point + _unit(np.asarray(direction, float)) * distance
        self.view_up = _unit(np.asarray(view_up, float))
        self.orthogonalize_view_up()

    def set_standard_view(self, name: str = OPENING_VIEW) -> None:
        direction, view_up = STANDARD_VIEWS.get(name, STANDARD_VIEWS[OPENING_VIEW])
        self.look_from(direction, view_up)

    def frame(self, bounds: np.ndarray, *, aspect: float = 1.0) -> None:
        """Fit *bounds* into the view without changing which way it looks.

        The direction is kept on purpose: re-framing after a window resize, or
        after a part is hidden, must not undo a rotation the reader made. Only
        opening a model aims the camera, and it does that by asking for a
        standard view first.
        """
        bounds = np.asarray(bounds, float).reshape(2, 3)
        self._bounds = bounds
        centre = bounds.mean(axis=0)
        span = bounds[1] - bounds[0]
        radius = float(np.linalg.norm(span)) * 0.5 or 1.0

        # Read before the focal point moves: `direction` is derived from the
        # two of them, so setting the focal point first and asking afterwards
        # answers about a camera that never existed.
        direction = self.direction
        self.focal_point = centre
        # Far enough out that nothing clips, near enough that the depth buffer
        # is not spread over empty space: three radii is VTK's own figure.
        self.position = centre + direction * radius * 3.0
        # The bounding sphere fits whichever way the model is turned, which is
        # what keeps a rotation from swinging a corner out of the picture. A
        # window taller than it is wide is limited by its width, so the
        # half-height has to grow to let the width reach the radius.
        self.parallel_scale = radius if aspect >= 1.0 else radius / max(aspect, 1e-6)

    def cover(self, bounds) -> None:
        """Widen the depth range to take *bounds* in, without moving anything.

        :meth:`frame` sets the near and far planes around the model, which is
        right for the model and wrong for anything drawn beside it: a cross
        section's cutting plane is cut to the size of the *model*, not of the
        part it cuts, and so reaches past the far plane and is clipped away
        entirely. Nothing about the view changes here -- not the eye, not the
        scale -- only how much depth the projection admits.

        Idempotent, and undone by the next :meth:`frame`, which is why the
        scene does it once per frame for whatever it is about to draw rather
        than once when the thing is set.
        """
        bounds = np.asarray(bounds, float).reshape(2, 3)
        self._bounds = np.array([np.minimum(self._bounds[0], bounds[0]),
                                 np.maximum(self._bounds[1], bounds[1])])

    # -- gestures --------------------------------------------------------- #

    def azimuth(self, degrees: float) -> None:
        """Turn the eye about the up axis, through the pivot."""
        self._turn(_rotation(self.view_up, degrees))

    def elevation(self, degrees: float) -> None:
        """Turn the eye about the horizontal axis, through the pivot.

        The axis is ``cross(direction, view_up)``, which is ``vtkCamera``'s own
        -- and it is the *negative* of :attr:`right`, the screen-right vector
        the view matrix is built from. Getting that backwards is not visible in
        any single frame; it shows up as a model that tips the wrong way under
        the hand, which is the sort of thing a reader feels and cannot name.
        """
        self._turn(_rotation(np.cross(self.direction, self.view_up), degrees))

    def orbit(self, dx: float, dy: float) -> None:
        """One drag of *dx*, *dy* pixels."""
        self.azimuth(-dx * DEGREES_PER_PIXEL)
        self.elevation(dy * DEGREES_PER_PIXEL)
        self.orthogonalize_view_up()

    def roll(self, degrees: float) -> None:
        """Turn the up vector about the direction the eye looks along.

        ``vtkCamera::Roll``'s own rotation -- about the direction of
        projection, which is :attr:`forward` and not :attr:`direction`.

        About the pivot, like the other two. With no pivot chosen the axis
        runs through the eye and the focal point both, so neither moves and
        only the up vector turns -- which is exactly `vtkCamera::Roll` and is
        what the test against it holds. With one chosen, the picture turns
        about that node rather than about the middle of the window, which is
        what asking for a centre of rotation asked for.
        """
        matrix = _rotation(self.forward, degrees)   # before the eye moves
        self._turn(matrix)
        self.view_up = _unit(matrix @ self.view_up)

    def spin(self, from_x: float, from_y: float, to_x: float, to_y: float,
             width: int, height: int) -> None:
        """One drag of a spin: turn the model in the plane of the screen.

        ``vtkInteractorStyleTrackballCamera::Spin``'s rule: the angle from the
        middle of the viewport out to the cursor, before and after, and the
        camera rolled by the difference. So the model turns with the hand
        rather than by a fixed rate, and a drag all the way round the centre
        is one full turn however wide the window is.

        Positions are in viewport pixels with y counting from the *top*, the
        way mouse events arrive and the way :meth:`project` answers. The flip
        to the angle's own sense happens here, so that sweeping the hand
        anticlockwise turns the model anticlockwise.

        With a pivot chosen the angles are measured about where the pivot is
        on the screen, not about the middle: the model turns about that node,
        and the hand going round it is what turns it.
        """
        centre_x, centre_y = width * 0.5, height * 0.5
        if self._pivot is not None:
            px, py, _ = self.project(self._pivot, width, height)
            if np.isfinite(px[0]) and np.isfinite(py[0]):
                centre_x, centre_y = float(px[0]), float(py[0])
        before = np.arctan2(centre_y - from_y, from_x - centre_x)
        after = np.arctan2(centre_y - to_y, to_x - centre_x)
        degrees = np.degrees(after - before)
        # `arctan2` is cut at 180 degrees, and the two angles are measured
        # independently, so a step across the cut reads as very nearly a whole
        # turn the other way. VTK subtracts them raw and jumps there; a drag
        # along the left of the window crosses it, which is too ordinary a
        # thing to let stand for parity's sake.
        degrees = (degrees + 180.0) % 360.0 - 180.0
        self.roll(float(degrees))
        self.orthogonalize_view_up()

    def pan(self, dx: float, dy: float, width: int, height: int) -> None:
        """Slide the view by *dx*, *dy* pixels, model and all.

        In world units, so the model follows the cursor exactly: a pixel of
        drag is ``2 * parallel_scale / height`` of the world, which is the
        same conversion the projection below makes in the other direction.
        """
        if height <= 0:
            return
        per_pixel = 2.0 * self.parallel_scale / height
        shift = (-dx * per_pixel) * self.right + (dy * per_pixel) * self.view_up
        self.position = self.position + shift
        self.focal_point = self.focal_point + shift

    def zoom(self, notches: float) -> None:
        """The wheel. A parallel camera has no position to dolly, so it is the
        scale that is divided -- ``vtkInteractorStyleTrackballCamera::Dolly``'s
        own branch for exactly this case.

        About the pivot, like the turns: with one chosen, the view slides so
        that the pivot stays where it is on the screen and the model grows or
        shrinks round it; with none, round the middle of the view."""
        if not notches:
            return
        old = self.parallel_scale
        self.parallel_scale = max(old / (ZOOM_PER_NOTCH ** notches), 1e-9)
        if self._pivot is None:
            return
        # The pivot's offset from the line of sight, in the plane of the
        # screen; on the screen it is that over the scale, so keeping it there
        # takes the offset scaled with the scale -- the rest is a pan.
        forward = self.forward
        offset = self._pivot - self.focal_point
        offset = offset - forward * float(offset @ forward)
        shift = offset * (1.0 - self.parallel_scale / old)
        self.position = self.position + shift
        self.focal_point = self.focal_point + shift

    # -- matrices --------------------------------------------------------- #

    def view_matrix(self) -> np.ndarray:
        """World -> eye, row-major 4x4."""
        forward = self.forward
        right = _unit(np.cross(forward, self.view_up))
        up = np.cross(right, forward)
        matrix = np.eye(4)
        matrix[0, :3], matrix[1, :3], matrix[2, :3] = right, up, -forward
        matrix[:3, 3] = -matrix[:3, :3] @ self.position
        return matrix

    def clipping_range(self) -> tuple[float, float]:
        """Near and far planes around the scene, along the view direction.

        Taken from the corners of the bounds rather than from its centre and
        radius: a long model seen end-on needs a far plane at its far end, and
        a sphere around it would put the near plane behind the eye.
        """
        corners = np.array(np.meshgrid(*self._bounds.T)).reshape(3, -1).T
        depths = (corners - self.position) @ self.forward
        near, far = float(depths.min()), float(depths.max())
        pad = max((far - near) * 0.02, 1e-6)
        # A parallel projection may have geometry behind the eye and still
        # show it, so the near plane is free to be negative -- unlike a
        # perspective one, where that would be a division by zero.
        return near - pad, far + pad

    def projection_matrix(self, width: int, height: int) -> np.ndarray:
        """Eye -> clip, row-major 4x4. Orthographic, always."""
        aspect = max(width, 1) / max(height, 1)
        top = self.parallel_scale
        right = top * aspect
        near, far = self.clipping_range()
        matrix = np.eye(4)
        matrix[0, 0] = 1.0 / right
        matrix[1, 1] = 1.0 / top
        matrix[2, 2] = -2.0 / (far - near)
        matrix[2, 3] = -(far + near) / (far - near)
        return matrix

    def composite(self, width: int, height: int) -> np.ndarray:
        """World -> clip, the one matrix a shader and a picker both want."""
        return self.projection_matrix(width, height) @ self.view_matrix()

    def project(self, points: np.ndarray, width: int, height: int):
        """``(x, y, depth)`` in pixels for ``(N, 3)`` world *points*.

        The y axis is turned over on the way out, so that the answer is in the
        coordinates mouse events arrive in -- which is what picking compares
        against, and getting it wrong picks the node mirrored about the middle
        of the window.
        """
        points = np.asarray(points, float).reshape(-1, 3)
        matrix = self.composite(width, height)
        clip = points @ matrix[:3, :3].T + matrix[:3, 3]
        w = points @ matrix[3, :3] + matrix[3, 3]
        with np.errstate(invalid="ignore", divide="ignore"):
            ndc = clip / w[:, None]
        x = (ndc[:, 0] + 1.0) * 0.5 * width
        y = (1.0 - ndc[:, 1]) * 0.5 * height
        return x, y, ndc[:, 2]

    def unproject(self, x: float, y: float, depth: float,
                  width: int, height: int) -> np.ndarray:
        """The world point at window (*x*, *y*) and *depth* -- :meth:`project`
        turned round.

        A window position alone names a ray, not a place; *depth* is what
        :meth:`project` answered for a point on it, and carrying that along is
        what makes dragging a node well defined -- it moves in the plane
        through where it was taken hold of, parallel to the screen.
        """
        ndc = np.array([2.0 * x / width - 1.0, 1.0 - 2.0 * y / height,
                        float(depth), 1.0])
        world = np.linalg.inv(self.composite(width, height)) @ ndc
        return world[:3] / world[3]
