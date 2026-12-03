"""Things drawn in the plane of the screen, over the model.

Three of them: the rubber band a selection is dragged with, the legend a
fringe is read against, and the badge -- an application's own picture of a
piece of text, put at a pixel (:class:`Badge`). They are here rather than in :mod:`.scene` because
they are a different kind of drawing -- no camera, no depth, no model,
rectangles in pixels -- and putting them in the middle of the mesh renderer
would mean the mesh renderer knowing what a selection is.

The band is drawn rather than merely computed, and that is the point of it: a
selection you cannot see while you are making it is one you make twice. The
outline is four thin quads rather than ``GL_LINE_LOOP`` with a line width,
because a core profile guarantees a line width of exactly 1.0 and nothing
more -- asking for two gives one on some drivers and two on others, which is
the sort of difference that only shows up on somebody else's machine.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from . import gl
from . import text as text_mod

#: The band's outline and its fill, RGBA. Dark enough to read on the white
#: ground, faint enough in the middle that the elements being chosen are still
#: visible through it -- which is the whole reason for a fill rather than an
#: outline alone.
OUTLINE = (0.12, 0.14, 0.18, 0.90)
FILL = (0.25, 0.45, 0.85, 0.12)

#: Outline thickness in pixels.
THICKNESS = 2


_VERTEX = """\
#version 330 core
layout(location = 0) in vec2 position;   // already in clip coordinates
void main() { gl_Position = vec4(position, 0.0, 1.0); }
"""

_FRAGMENT = """\
#version 330 core
uniform vec4 colour;
out vec4 fragColour;
void main() { fragColour = colour; }
"""


def _quad(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Two triangles covering a rectangle, in clip coordinates."""
    return np.array([[x0, y0], [x1, y0], [x1, y1],
                     [x0, y0], [x1, y1], [x0, y1]], np.float32)


class RubberBand:
    """The rectangle a reader is dragging, in window pixels."""

    def __init__(self) -> None:
        self.rect: tuple[int, int, int, int] | None = None
        self._program = 0
        self._uniforms: gl.Uniforms | None = None
        self._array: gl.VertexArray | None = None
        self._buffer: gl.Buffer | None = None

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        if self._program:
            return
        self._program = gl.program(_VERTEX, _FRAGMENT, name="rubber band")
        self._uniforms = gl.Uniforms(self._program)
        self._array = gl.VertexArray()
        self._buffer = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        self._array.attribute(0, self._buffer, 2, GL.GL_FLOAT)

    def delete(self) -> None:
        for resource in (self._array, self._buffer):
            if resource is not None:
                resource.delete()
        if self._program:
            GL.glDeleteProgram(self._program)
        self._program = 0

    def set(self, rect) -> None:
        """Show *rect* as ``(x, y, w, h)`` in window pixels, or clear it."""
        self.rect = None if rect is None else tuple(int(v) for v in rect)

    # -- drawing ---------------------------------------------------------- #

    def draw(self, width: int, height: int) -> None:
        if not (self.ready and self.rect and width > 0 and height > 0):
            return
        x, y, w, h = self.rect
        if w <= 0 or h <= 0:
            return

        def to_clip(px, py):
            # Window pixels count y downwards from the top; clip space counts
            # it upwards from the middle.
            return (2.0 * px / width - 1.0, 1.0 - 2.0 * py / height)

        x0, y0 = to_clip(x, y)
        x1, y1 = to_clip(x + w, y + h)
        t_x = 2.0 * THICKNESS / width
        t_y = 2.0 * THICKNESS / height

        fill = _quad(x0, y0, x1, y1)
        border = np.concatenate([
            _quad(x0, y0, x1, y0 - t_y),            # top
            _quad(x0, y1 + t_y, x1, y1),            # bottom
            _quad(x0, y0, x0 + t_x, y1),            # left
            _quad(x1 - t_x, y0, x1, y1),            # right
        ])

        GL.glDisable(GL.GL_DEPTH_TEST)
        gl.blend_over()
        GL.glUseProgram(self._program)
        self._array.bind()

        self._buffer.set(fill)
        GL.glUniform4f(self._uniforms["colour"], *FILL)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(fill))

        self._buffer.set(border)
        GL.glUniform4f(self._uniforms["colour"], *OUTLINE)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(border))

        GL.glUseProgram(0)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)


# --------------------------------------------------------------------------- #
# The legend a fringe is read against
# --------------------------------------------------------------------------- #

#: Where the bar sits and how big it is, in pixels at scale 1.
BAR_WIDTH = 18
BAR_HEIGHT = 200
BAR_MARGIN = 14

#: The hairline around the bar, so that the pale end of a fringe is still a
#: bar against a white ground and not an edge that fades out.
BAR_OUTLINE = (0.35, 0.37, 0.42, 1.0)

#: The label strip's own resolution, as a multiple of `BAR_HEIGHT`. It is
#: *not* the size anything is drawn at: `_draw_labels` fits the strip to the
#: bar's drawn height, so this only decides how many texture pixels there are
#: to fit. Fixed, and that is the point -- see `LABEL_SCALE`.
LABEL_SPREAD = 2

#: How far the built-in 3x5 font is blown up for the numbers beside the bar.
#:
#: **Raising this alone used to change nothing, which is the bug it was
#: reported as.** `label_range` spread the lines over `BAR_HEIGHT * scale`
#: and drew the glyphs at `scale`, so both halves of the ratio moved together
#: and the strip's aspect came out 0.095 whatever it was set to; the drawn
#: size is `bar height x aspect`, so the numbers were 5 px tall next to a
#: 200 px bar at scale 2, 3 and 4 alike. Measured. The spread is `LABEL_SPREAD`
#: now and only the glyphs follow this.
#:
#: 5 against a 200 px bar is a 12.5 px digit in a 48 px column, against the
#: 5 px it was -- reported as too small to read on the strain fringes (MPS,
#: rib fracture), which are the pages where the number beside the colour is
#: the whole point of the picture. A bitmap font grows in whole cells, so the
#: sizes either side are 10.0 and 15.0 px.
#:
#: This is the built-in face, and it stays the default for windows and
#: offscreen users. An application that wants its own is a `set_labels` call
#: away (see `label_range`), at any size and anti-aliased -- in the system's
#: GUI font, say, drawn by the toolkit.
LABEL_SCALE = 5


_LABEL_VERTEX = """\
#version 330 core
layout(location = 0) in vec2 corner;
layout(location = 1) in vec2 texel;
out vec2 uv;
void main() { uv = texel; gl_Position = vec4(corner, 0.0, 1.0); }
"""

_LABEL_FRAGMENT = """\
#version 330 core
uniform sampler2D labels;
in vec2 uv;
out vec4 fragColour;
void main() {
    vec4 texel = texture(labels, uv);
    if (texel.a < 0.02) discard;
    fragColour = texel;
}
"""


class Legend:
    """A banded colour bar down the right-hand side, and its numbers.

    The bar is the library's; **the numbers are the application's.** A core
    profile has no text, and the labels of a fringe are not three fixed glyphs
    the way the triad's are -- they change with every range -- so there is no
    atlas to bake once. Whoever has a toolkit draws the numbers into an RGBA
    image as tall as the bar and hands it over; this only puts it beside the
    bar and keeps the two aligned. That keeps the GL side free of a font stack
    and means the numbers come out in the application's own font.

    Give it :meth:`set` a table from :mod:`.field` and it draws that table's
    bands from the bottom up, so the picture matches the ramp a value was
    mapped through rather than a second ramp that has to be kept in step.
    """

    def __init__(self) -> None:
        self.visible = True
        self.table: np.ndarray | None = None
        self._program = 0
        self._uniforms: gl.Uniforms | None = None
        self._array: gl.VertexArray | None = None
        self._buffer: gl.Buffer | None = None
        self._label_program = 0
        self._label_uniforms: gl.Uniforms | None = None
        self._label_array: gl.VertexArray | None = None
        self._label_buffer: gl.Buffer | None = None
        self._labels = 0
        self._label_aspect = 0.0
        self._labels_owed = None     # the strip :meth:`draw` has yet to upload

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        if self._program:
            return
        self._program = gl.program(_VERTEX, _FRAGMENT, name="legend")
        self._uniforms = gl.Uniforms(self._program)
        self._array = gl.VertexArray()
        self._buffer = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        self._array.attribute(0, self._buffer, 2, GL.GL_FLOAT)

        self._label_program = gl.program(_LABEL_VERTEX, _LABEL_FRAGMENT,
                                         name="legend labels")
        self._label_uniforms = gl.Uniforms(self._label_program)
        self._label_array = gl.VertexArray()
        self._label_buffer = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        stride = 4 * 4
        self._label_array.attribute(0, self._label_buffer, 2, GL.GL_FLOAT,
                                    stride=stride, offset=0)
        self._label_array.attribute(1, self._label_buffer, 2, GL.GL_FLOAT,
                                    stride=stride, offset=8)

    def delete(self) -> None:
        for resource in (self._array, self._buffer,
                         self._label_array, self._label_buffer):
            if resource is not None:
                resource.delete()
        for handle in (self._program, self._label_program):
            if handle:
                GL.glDeleteProgram(handle)
        self._program = self._label_program = 0
        if self._labels:
            GL.glDeleteTextures(1, [self._labels])
            self._labels = 0

    def set(self, table) -> None:
        """Show *table* -- ``(bands, 3)`` uint8, low end first -- or nothing."""
        self.table = None if table is None else np.asarray(table, np.uint8)

    def label_range(self, low: float, high: float, *, count: int = 6,
                    fmt: str = "%.3f", scale: int = LABEL_SCALE,
                    colour=text_mod.INK) -> None:
        """Write the numbers for *low*..*high* beside the bar, in the built-in
        font.

        So that a legend is complete out of the box rather than only after an
        application has drawn its own labels. :meth:`set_labels` still takes
        any image, which is what to use where the numbers should come out in
        the application's own face.

        Six labels at ``%.3f`` is how the earlier VTK views configured
        ``vtkScalarBarActor``, so a bar moved onto this renderer says
        the same things in the same places -- including that a fringe whose
        values are all small reads as a column of zeros, which is a property
        of that format and not of this bar.

        *scale* defaults to :data:`LABEL_SCALE`; see what that says about the
        size these come out at.
        """
        lines = text_mod.labels(low, high, count, fmt)
        # LABEL_SPREAD and not *scale*: what the glyphs are measured against
        # has to hold still, or growing them grows the strip with them and
        # the drawn size never moves. See LABEL_SCALE.
        height = max(int(BAR_HEIGHT * LABEL_SPREAD), 1)
        self.set_labels(text_mod.render(lines, scale=scale, colour=colour,
                                        align="right", height=height))

    def set_labels(self, image) -> None:
        """Take an ``(h, w, 4)`` uint8 RGBA strip to draw beside the bar.

        As tall as the bar stands for, top of the image at the high end. Its
        width sets how much room it is given, in proportion to its height, so
        an application can hand over a wide strip for wide numbers without
        this module knowing anything about digits. ``None`` takes them away.

        Uploaded by the next :meth:`draw` and not here, because a draw is the
        one moment this legend's own context is sure to be current. A caller
        may well be outside a paint with another view's context current (a
        page behind a tab, a window not yet painted): the texture then went
        into that context and this legend's next frame failed on a name its
        own had never heard of.
        """
        if image is None:
            self._label_aspect = 0.0
            self._labels_owed = None
            return
        image = np.ascontiguousarray(image, np.uint8)
        self._labels_owed = image
        self._label_aspect = image.shape[1] / max(image.shape[0], 1)

    def _upload_labels(self) -> None:
        image, self._labels_owed = self._labels_owed, None
        height, width = image.shape[:2]
        if not self._labels:
            self._labels = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._labels)
        # The strip is drawn smaller than it is (2x at a 200 px bar, more on a
        # small page view) and plain GL_LINEAR averages four texels, which
        # aliases from 2x down: mipmaps are what make a minified face smooth.
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER,
                           GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER,
                           GL.GL_LINEAR)
        for name in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_CLAMP_TO_EDGE)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, width, height, 0,
                        GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, image)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)       # core since GL 3.0

    # -- drawing ---------------------------------------------------------- #

    def draw(self, width: int, height: int, scale: float = 1.0) -> None:
        """Draw the bar into the right-hand side of a *width* x *height* view."""
        if not (self.visible and self.ready and width > 0 and height > 0):
            return
        table = self.table
        if table is None or table.shape[0] == 0:
            return
        if self._labels_owed is not None:
            self._upload_labels()

        bar_w = BAR_WIDTH * scale
        bar_h = min(BAR_HEIGHT * scale, height - 2 * BAR_MARGIN * scale)
        if bar_h <= 0:
            return
        margin = BAR_MARGIN * scale
        right = width - margin
        left = right - bar_w
        bottom = height / 2 + bar_h / 2
        top = height / 2 - bar_h / 2

        def to_clip(px, py):
            return (2.0 * px / width - 1.0, 1.0 - 2.0 * py / height)

        GL.glDisable(GL.GL_DEPTH_TEST)
        gl.blend_over()
        GL.glUseProgram(self._program)
        self._array.bind()

        # One quad per band, from the bottom up: the same steps the value was
        # mapped through, drawn in the same order.
        bands = table.shape[0]
        for n in range(bands):
            y0 = bottom - bar_h * (n + 1) / bands
            y1 = bottom - bar_h * n / bands
            x0, top_y = to_clip(left, y0)
            x1, bottom_y = to_clip(right, y1)
            self._buffer.set(_quad(x0, top_y, x1, bottom_y))
            GL.glUniform4f(self._uniforms["colour"],
                           *(table[n] / 255.0), 1.0)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # The hairline, as four thin quads -- a core profile promises a line
        # width of 1.0 and nothing more (see the band above).
        x0, y0 = to_clip(left, top)
        x1, y1 = to_clip(right, bottom)
        t_x, t_y = 2.0 / width, 2.0 / height
        GL.glUniform4f(self._uniforms["colour"], *BAR_OUTLINE)
        for quad in (_quad(x0, y0, x1, y0 - t_y), _quad(x0, y1 + t_y, x1, y1),
                     _quad(x0, y0, x0 + t_x, y1), _quad(x1 - t_x, y0, x1, y1)):
            self._buffer.set(quad)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glUseProgram(0)

        self._draw_labels(left, top, bottom, bar_h, width, height, to_clip)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_labels(self, left, top, bottom, bar_h, width, height, to_clip):
        """The application's numbers, to the left of the bar and level with it."""
        if not (self._labels and self._label_aspect):
            return
        label_w = bar_h * self._label_aspect
        # Whole pixels, so that a mip level is sampled on its texel centres
        # and not half a texel off, which is what blurs it.
        px0, px1 = round(left - 4 - label_w), round(left - 4)
        py0, py1 = round(top), round(bottom)
        x0, y0 = to_clip(px0, py0)
        x1, y1 = to_clip(px1, py1)
        data = np.array([
            [x0, y0, 0.0, 0.0], [x1, y0, 1.0, 0.0], [x1, y1, 1.0, 1.0],
            [x0, y0, 0.0, 0.0], [x1, y1, 1.0, 1.0], [x0, y1, 0.0, 1.0],
        ], np.float32)
        GL.glUseProgram(self._label_program)
        self._label_buffer.set(data)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._labels)
        self._label_uniforms.int("labels", 0)
        self._label_array.bind()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glUseProgram(0)


# --------------------------------------------------------------------------- #
# A picture of text the application drew, at a pixel
# --------------------------------------------------------------------------- #

class Badge:
    """An RGBA image drawn one texel to one pixel, its top left at a pixel.

    For text over the picture that has to *be* in the picture: a
    hover print beside the pointer and the model's title in the corner. A
    toolkit's own widget over a GL canvas is not reliably on top of it -- on
    a Wayland desktop wxGTK puts the canvas on a subsurface of its own, above
    every widget of the window -- and the picture itself always is. As with
    the :class:`Legend`'s numbers, the text is the application's: it renders
    it in its own font into an image, and this only puts the image there.

    Not tied to a scene: the canvas owns its badges and draws them after the
    scene, so a new model (a new scene) leaves the title where it was. The
    image is uploaded at the next :meth:`draw`, where a context is current,
    so :meth:`set_image` and :meth:`place` can be called from anywhere.
    """

    def __init__(self) -> None:
        self.visible = True
        #: Top left corner, in drawable pixels from the top left of the view.
        self.position = (0, 0)
        self.size = (0, 0)
        self._pending: np.ndarray | None = None
        self._texture = 0
        self._program = 0
        self._uniforms: gl.Uniforms | None = None
        self._array: gl.VertexArray | None = None
        self._buffer: gl.Buffer | None = None

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        if self._program:
            return
        self._program = gl.program(_LABEL_VERTEX, _LABEL_FRAGMENT, name="badge")
        self._uniforms = gl.Uniforms(self._program)
        self._array = gl.VertexArray()
        self._buffer = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        stride = 4 * 4
        self._array.attribute(0, self._buffer, 2, GL.GL_FLOAT, stride=stride, offset=0)
        self._array.attribute(1, self._buffer, 2, GL.GL_FLOAT, stride=stride, offset=8)

    def delete(self) -> None:
        for resource in (self._array, self._buffer):
            if resource is not None:
                resource.delete()
        if self._program:
            GL.glDeleteProgram(self._program)
        self._program = 0
        if self._texture:
            GL.glDeleteTextures(1, [self._texture])
            self._texture = 0

    def set_image(self, image) -> None:
        """Show ``image`` -- ``(h, w, 4)`` uint8 RGBA, top row first -- or, with
        ``None``, nothing."""
        if image is None:
            self._pending = None
            self.size = (0, 0)
            return
        image = np.ascontiguousarray(image, np.uint8)
        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"a badge is an (h, w, 4) RGBA image, not {image.shape}")
        self._pending = image
        self.size = (int(image.shape[1]), int(image.shape[0]))

    def place(self, x: int, y: int) -> None:
        self.position = (int(x), int(y))

    # -- drawing ---------------------------------------------------------- #

    def _upload(self) -> None:
        image, self._pending = self._pending, None
        if not self._texture:
            self._texture = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
        # Nearest: one texel to one pixel, so text stays as sharp as it was drawn.
        for name in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_NEAREST)
        for name in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_CLAMP_TO_EDGE)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, image.shape[1], image.shape[0],
                        0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, image)

    def draw(self, width: int, height: int) -> None:
        """Draw the image into a *width* x *height* view (drawable pixels)."""
        if not (self.visible and width > 0 and height > 0 and self.size[0] > 0):
            return
        self.initialise()
        if self._pending is not None:
            self._upload()
        if not self._texture:
            return
        x, y = self.position
        w, h = self.size

        def to_clip(px, py):
            return (2.0 * px / width - 1.0, 1.0 - 2.0 * py / height)

        x0, y0 = to_clip(x, y)
        x1, y1 = to_clip(x + w, y + h)
        data = np.array([
            [x0, y0, 0.0, 0.0], [x1, y0, 1.0, 0.0], [x1, y1, 1.0, 1.0],
            [x0, y0, 0.0, 0.0], [x1, y1, 1.0, 1.0], [x0, y1, 0.0, 1.0],
        ], np.float32)
        GL.glDisable(GL.GL_DEPTH_TEST)
        gl.blend_over()
        GL.glUseProgram(self._program)
        self._buffer.set(data)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
        self._uniforms.int("labels", 0)
        self._array.bind()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
