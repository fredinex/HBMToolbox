"""One shape drawn over the model that is not made of its elements.

A cross section's cutting plane, or the nodes it is measured at: the deck says
where they are, but they are not cells of any part, so they cannot be picked
out of the mesh the way a set of damaged elements can. They are their own
geometry, in world coordinates, drawn through the same camera as the model and
over the top of it.

Four shapes -- the two a section needs, the one an edge does and the one a
found element does:

  ``polygon``  a flat, see-through fill with its outline -- a cutting plane.
               Unlit on purpose: the plane is a marker, and shading it would
               say it has a shape of its own to be read.
  ``points``   square dots of a fixed size in *pixels*, so that a handful of
               nodes stay findable however far the model is zoomed out.
  ``lines``    separate segments, the points taken two by two -- an element
               edge that passes through a surface, in the outline colour.
               :attr:`Marker.line_width` above one draws them as bands that
               many pixels wide (a measured distance): a core profile has no
               wide lines of its own, so they are made of two triangles each.
  ``triangles`` the points taken three by three, filled in :attr:`Marker.fill`
               -- the faces of elements, see-through when the fill is; lit
               like the model when :attr:`Marker.lighting` is set, so a
               selected solid still shows which way each face looks.

Colours are the caller's. The defaults are the ones the earlier VTK views drew
these in, so a view moved onto this renderer looks like the one it
replaced -- but a library that hard-coded another application's palette would
be wrong the first time a second application used it.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from . import gl

#: A cutting plane: the mark's gold, see-through, with a deeper gold outline.
POLYGON_FILL = (1.0, 0.718, 0.106, 0.55)
POLYGON_EDGE = (0.710, 0.498, 0.0, 1.0)
#: Measured nodes: the info blue, solid, at five pixels.
POINT_COLOUR = (0.102, 0.471, 0.761, 1.0)
POINT_SIZE = 5.0


_VERTEX = """\
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in float shade;
uniform mat4 view;
uniform mat4 projection;
uniform float pointSize;
out float vShade;
void main() {
    gl_Position = projection * view * vec4(position, 1.0);
    gl_PointSize = pointSize;
    vShade = shade;
}
"""

_FRAGMENT = """\
#version 330 core
uniform vec4 colour;
uniform vec4 backColour;
uniform float twoSided;
uniform float roundPoints;
in float vShade;
out vec4 fragColour;
void main() {
    // A round dot: the square point's corners cut away (gl_PointCoord runs
    // 0..1 across a point, and is not read for any other primitive).
    if (roundPoints > 0.5 && length(gl_PointCoord - vec2(0.5)) > 0.5) discard;
    // Two colours: the front (the corners run anticlockwise on screen -- the
    // side the right-hand normal points to) in one, the back in the other.
    vec4 c = (twoSided > 0.5 && !gl_FrontFacing) ? backColour : colour;
    fragColour = vec4(c.rgb * vShade, c.a);
}
"""


class Marker:
    """The one overlay shape a view has, and how it is drawn.

    One at a time, deliberately: a page has one such thing to say, and a
    second would need a legend to tell the two apart.
    """

    def __init__(self) -> None:
        self.visible = True
        self.style = "polygon"
        self.points: np.ndarray | None = None
        self.fill = POLYGON_FILL
        self.edge = POLYGON_EDGE
        self.point_colour = POINT_COLOUR
        self.point_size = POINT_SIZE
        #: ``points`` as round dots rather than squares.
        self.round_points = False
        #: ``lines`` in pixels across; one is GL's own line.
        self.line_width = 1.0
        #: Drawn over the model rather than into it. A dot marking a node sits
        #: at exactly the depth of the faces meeting there, so the depth test
        #: lets it through on one pixel and not the next; a mark whose job is
        #: to be found is drawn on top instead -- and a node picked on the far
        #: side of a body still shows where it is.
        self.on_top = False
        #: The shape stays as :meth:`set` left it for many frames (a ghost of
        #: the undeformed model): the card gets it once, not on every draw.
        self.static = False
        #: Whether the shape writes the depth buffer. Off for a see-through
        #: shape whose own faces must not hide each other.
        self.depth_write = True
        #: Drawn a little behind where it is, so that a face that lies exactly
        #: on one of the model's loses the depth test instead of flickering
        #: with it (a ghost of the undeformed model, where nothing moved).
        self.push_back = False
        #: Drawn a little in front of where it is, so that a face lying exactly
        #: on one of the model's wins the depth test (a colouring of the
        #: model's own faces).
        self.pull_forward = False
        #: ``triangles`` seen from behind -- the side their right-hand normal
        #: points away from -- in this colour instead of :attr:`fill`;
        #: ``None``: one colour for both sides.
        self.back_fill = None
        #: ``(direction, ambient, headlight, fill)`` -- the model's lights --
        #: to shade ``triangles`` face by face; ``None`` fills them flat.
        #: Two-sided: a see-through face is seen from behind as often as not.
        self.lighting = None
        self._uploaded = None
        self._bounds = None
        self._program = 0
        self._uniforms: gl.Uniforms | None = None
        self._array: gl.VertexArray | None = None
        self._buffer: gl.Buffer | None = None
        self._shades: gl.Buffer | None = None
        self._indices: gl.Buffer | None = None
        self._fan = np.empty(0, np.uint32)

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        if self._program:
            return
        self._program = gl.program(_VERTEX, _FRAGMENT, name="marker")
        self._uniforms = gl.Uniforms(self._program)
        self._array = gl.VertexArray()
        self._buffer = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        self._array.attribute(0, self._buffer, 3, GL.GL_FLOAT)
        self._shades = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        # A buffer and not a numpy pointer: a core profile has no client-side
        # arrays at all, so indices passed as a pointer are not slow -- they
        # are GL_INVALID_OPERATION, and the fan silently draws nothing.
        self._indices = gl.Buffer(GL.GL_ELEMENT_ARRAY_BUFFER,
                                  usage=GL.GL_DYNAMIC_DRAW)

    def delete(self) -> None:
        for resource in (self._array, self._buffer, self._shades, self._indices):
            if resource is not None:
                resource.delete()
        if self._program:
            GL.glDeleteProgram(self._program)
        self._program = 0
        self._uploaded = None

    def set(self, points, style: str = "polygon") -> None:
        """Show *points* -- ``(n, 3)`` world coordinates -- or clear with ``None``.

        *style* is ``"polygon"`` for a filled plane, ``"points"`` for a set
        of nodes, ``"lines"`` for segments, ``(2k, 3)`` end to end, and
        ``"triangles"`` for faces, ``(3k, 3)`` corner by corner. Which of
        the first two a cross section is is the deck's answer and not this
        module's. A segment with an end that is not finite is left out whole.
        """
        self._uploaded = None
        self._bounds = None
        if points is None:
            self.points = None
            return
        points = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
        if style in ("lines", "triangles"):
            k = 2 if style == "lines" else 3
            groups = points[: len(points) // k * k].reshape(-1, k, 3)
            points = groups[np.isfinite(groups).all(axis=(1, 2))].reshape(-1, 3)
        else:
            points = points[np.isfinite(points).all(axis=1)]
        self.points = points if points.shape[0] else None
        self.style = style
        if self.points is not None and style == "polygon":
            # A fan from the first corner. The plane a section cuts is convex
            # -- it is a rectangle clipped to the model's own box -- so a fan
            # covers it, and a general triangulation would be machinery for a
            # case that does not arise.
            n = self.points.shape[0]
            self._fan = np.array([[0, i, i + 1] for i in range(1, n - 1)],
                                 np.uint32).ravel() if n >= 3 else np.empty(0, np.uint32)

    def bounds(self) -> np.ndarray | None:
        """``(2, 3)`` around the shape, for a camera that has nothing else."""
        if self.points is None:
            return None
        if self._bounds is not None and self.static:
            return self._bounds                  # asked every frame: measured once
        box = np.array([self.points.min(axis=0), self.points.max(axis=0)])
        self._bounds = box if self.static else None
        return box

    # -- drawing ---------------------------------------------------------- #

    def draw(self, view: np.ndarray, projection: np.ndarray, origin=None) -> None:
        """Draw through the matrices the model was drawn through.

        *origin* is the offset those matrices already carry -- the scene
        uploads the model's points relative to its own centre, so that float32
        spends its precision on the model and not on how far from the origin
        somebody positioned it, and folds the offset back into the view. These
        points are in the world, so they have to be moved into the same frame
        or they are drawn a body's width away from where they belong.
        """
        if not (self.visible and self.ready) or self.points is None:
            return
        bands = self.style == "lines" and self.line_width > 1.0
        key = None if origin is None else tuple(float(v) for v in origin)
        GL.glUseProgram(self._program)
        self._uniforms.matrix("view", view)
        self._uniforms.matrix("projection", projection)
        self._array.bind()
        local = None
        if bands or not (self.static and self._uploaded == (key,)):
            local = self.points if origin is None else self.points - np.asarray(origin)
            self._buffer.set(local.astype(np.float32))
        self._uploaded = (key,) if self.static and not bands else None

        # Unshaded unless a lit fill says otherwise: with its array off, the
        # attribute reads this constant for every vertex.
        GL.glVertexAttrib1f(1, 1.0)
        gl.blend_over()
        if self.on_top:
            GL.glDisable(GL.GL_DEPTH_TEST)
        if not self.depth_write:
            GL.glDepthMask(GL.GL_FALSE)
        if self.push_back or self.pull_forward:
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(*((2.0, 4.0) if self.push_back else (-1.0, -2.0)))
        if self.style == "points":
            self._draw_points()
        elif self.style == "lines":
            self._uniforms.float("pointSize", 1.0)
            GL.glUniform4f(self._uniforms["colour"], *self.edge)
            if self.line_width > 1.0:
                self._draw_bands(local, view, projection)
            else:
                GL.glDrawArrays(GL.GL_LINES, 0, self.points.shape[0])
        elif self.style == "triangles":
            self._uniforms.float("pointSize", 1.0)
            GL.glUniform4f(self._uniforms["colour"], *self.fill)
            two = self.back_fill is not None
            if two:
                GL.glUniform4f(self._uniforms["backColour"], *self.back_fill)
                self._uniforms.float("twoSided", 1.0)
            lit = self.lighting is not None
            if lit:
                self._shades.set(self._face_shades(view))
                self._array.attribute(1, self._shades, 1, GL.GL_FLOAT)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self.points.shape[0])
            if two:
                self._uniforms.float("twoSided", 0.0)
            if lit:
                self._array.bind()
                GL.glDisableVertexAttribArray(1)
        else:
            self._draw_polygon()
        if self.push_back or self.pull_forward:
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        if not self.depth_write:
            GL.glDepthMask(GL.GL_TRUE)
        if self.on_top:
            GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(0)

    def _face_shades(self, view: np.ndarray) -> np.ndarray:
        """One brightness per corner: its triangle's facing, lit as the model
        is (ambient, a headlight and a fill), whichever side is seen."""
        direction, ambient, headlight, fill = self.lighting
        corners = self.points.reshape(-1, 3, 3)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal = normal @ np.asarray(view, float)[:3, :3].T     # into the eye's frame
        length = np.linalg.norm(normal, axis=1)
        normal /= np.where(length > 0.0, length, 1.0)[:, None]
        normal *= np.where(normal[:, 2] < 0.0, -1.0, 1.0)[:, None]   # towards the eye
        towards = np.asarray(direction, float)
        towards = towards / np.linalg.norm(towards)
        shade = (ambient + headlight * normal[:, 2]
                 + fill * np.clip(normal @ towards, 0.0, None))
        return np.repeat(np.clip(shade, 0.0, 1.0), 3).astype(np.float32)

    def _draw_bands(self, local: np.ndarray, view: np.ndarray,
                    projection: np.ndarray) -> None:
        """The segments as bands :attr:`line_width` pixels wide, square to the
        screen: each end moved half the width either side of the segment as it
        is on screen, in normalised device coordinates -- drawn through unit
        matrices, the camera's work already done here."""
        _x, _y, width, height = (int(v) for v in GL.glGetIntegerv(GL.GL_VIEWPORT))
        if width <= 0 or height <= 0:
            return
        homogeneous = np.c_[local, np.ones(len(local))] @ (projection @ view).T
        ndc = homogeneous[:, :3] / homogeneous[:, 3:4]
        a, b = ndc[0::2], ndc[1::2]
        pixels = np.array([width, height], float) / 2.0
        along = (b - a)[:, :2] * pixels
        length = np.linalg.norm(along, axis=1)
        keep = length > 1e-9
        a, b, along, length = a[keep], b[keep], along[keep], length[keep]
        if not len(a):
            return
        offset = np.zeros_like(a)
        offset[:, :2] = (np.c_[-along[:, 1], along[:, 0]] / length[:, None]
                         * (self.line_width / 2.0) / pixels)
        bands = np.stack([a + offset, a - offset, b + offset,
                          b + offset, a - offset, b - offset], axis=1).reshape(-1, 3)
        unit = np.eye(4)
        self._uniforms.matrix("view", unit)
        self._uniforms.matrix("projection", unit)
        self._buffer.set(bands.astype(np.float32))
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(bands))

    def _draw_points(self) -> None:
        # Sized in the vertex shader, which a core profile only honours with
        # this enabled -- without it every driver picks its own size and the
        # nodes come out a pixel across on one machine and five on another.
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        self._uniforms.float("pointSize", self.point_size)
        self._uniforms.float("roundPoints", 1.0 if self.round_points else 0.0)
        GL.glUniform4f(self._uniforms["colour"], *self.point_colour)
        GL.glDrawArrays(GL.GL_POINTS, 0, self.points.shape[0])
        self._uniforms.float("roundPoints", 0.0)
        GL.glDisable(GL.GL_PROGRAM_POINT_SIZE)

    def _draw_polygon(self) -> None:
        self._uniforms.float("pointSize", 1.0)
        if self._fan.size:
            # Both faces: a cutting plane is looked at from either side, and
            # culling it would make it vanish when the model is turned round.
            GL.glUniform4f(self._uniforms["colour"], *self.fill)
            self._indices.set(self._fan)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._indices.handle)
            GL.glDrawElements(GL.GL_TRIANGLES, self._fan.size,
                              GL.GL_UNSIGNED_INT, None)
        GL.glUniform4f(self._uniforms["colour"], *self.edge)
        GL.glDrawArrays(GL.GL_LINE_LOOP, 0, self.points.shape[0])
