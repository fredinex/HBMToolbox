"""The orientation triad in the lower left corner.

Three arrows, red X, green Y, blue Z, turning with the camera and standing
still otherwise: a small picture that answers "which way am I looking at this
from" without the reader having to recognise the model first. It is drawn into
its own corner of the viewport with its own projection, so it keeps its size
however far the model is zoomed.

The letters are the one thing here that OpenGL will not do: there is no text in
a core profile, and pulling in a font stack for three glyphs would be a poor
trade. So they are a small RGBA atlas uploaded as a texture; this module only
knows that it has three cells and where to put each one. By default the atlas
is :func:`axis_labels` -- the built-in pixel font of :mod:`.text`, each letter
in its arrow's colour -- so every host names the arrows; an application that
wants its own font draws the atlas itself and hands it to
:meth:`Axes.set_labels`, or names the function that draws it as
:attr:`Axes.label_source`, which also survives
a new GL context.

The arrows are drawn :data:`SUPERSAMPLE` times the size into a texture of
their own and shrunk into the corner through its mipmaps: the windows ask for
no multisampling, and a small shaded cone is the one thing on screen whose
stair-stepped edges show.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from . import gl
from . import text as text_mod

#: The corner square, in pixels. Big enough to read the letters, small enough
#: not to sit on the model.
SIZE = 96
MARGIN = 8

#: X, Y, Z. The convention every pre-processor in this field uses, so it needs
#: no legend.
COLOURS = ((0.85, 0.20, 0.20), (0.25, 0.65, 0.25), (0.25, 0.45, 0.85))

_SHAFT_RADIUS = 0.05
_HEAD_RADIUS = 0.13
_HEAD_LENGTH = 0.27
_SEGMENTS = 32

#: How many times finer the arrows are drawn than they are shown. A power of
#: two, so that the mipmap level the corner reads is an exact box average.
SUPERSAMPLE = 4


_ARROW_VERTEX = """\
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in float axis;
uniform mat4 rotation;      // the camera's orientation, without its position
uniform mat4 projection;
flat out int whichAxis;
out vec3 eyePosition;
void main() {
    vec4 eye = rotation * vec4(position, 1.0);
    eyePosition = eye.xyz;
    whichAxis = int(axis + 0.5);
    gl_Position = projection * eye;
}
"""

_ARROW_FRAGMENT = """\
#version 330 core
uniform vec3 colours[3];
uniform float ambient;
uniform float headlight;
flat in int whichAxis;
in vec3 eyePosition;
out vec4 fragColour;
void main() {
    vec3 normal = normalize(cross(dFdx(eyePosition), dFdy(eyePosition)));
    if (normal.z < 0.0) normal = -normal;
    float light = ambient + headlight * max(normal.z, 0.0);
    fragColour = vec4(clamp(colours[whichAxis] * light, 0.0, 1.0), 1.0);
}
"""

_LABEL_VERTEX = """\
#version 330 core
layout(location = 0) in vec2 corner;     // clip coordinates, already placed
layout(location = 1) in vec2 texel;
out vec2 uv;
void main() {
    uv = texel;
    gl_Position = vec4(corner, -1.0, 1.0);
}
"""

_LABEL_FRAGMENT = """\
#version 330 core
uniform sampler2D atlas;
in vec2 uv;
out vec4 fragColour;
void main() {
    vec4 texel = texture(atlas, uv);
    if (texel.a < 0.01) discard;         // the glyph, not the box around it
    fragColour = texel;
}
"""

_COMPOSITE_VERTEX = """\
#version 330 core
layout(location = 0) in vec2 corner;     // the corner viewport, -1..1
out vec2 uv;
void main() {
    uv = corner * 0.5 + 0.5;
    gl_Position = vec4(corner, 0.0, 1.0);
}
"""

_COMPOSITE_FRAGMENT = """\
#version 330 core
uniform sampler2D picture;               // premultiplied: cleared to 0,0,0,0
in vec2 uv;
out vec4 fragColour;
void main() {
    fragColour = texture(picture, uv);
}
"""


def _cylinder(length: float, radius: float, base: float = 0.0):
    """A tube along +x, as triangles: ``(positions, )``."""
    angles = np.linspace(0.0, 2.0 * np.pi, _SEGMENTS + 1)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius
    lower = np.column_stack([np.full(len(ring), base), ring])
    upper = np.column_stack([np.full(len(ring), base + length), ring])
    faces = []
    for i in range(_SEGMENTS):
        faces += [lower[i], lower[i + 1], upper[i + 1],
                  lower[i], upper[i + 1], upper[i]]
    return np.asarray(faces, np.float32)


def _cone(tip: float, length: float, radius: float):
    """A cone pointing along +x with its point at *tip*."""
    angles = np.linspace(0.0, 2.0 * np.pi, _SEGMENTS + 1)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius
    base = np.column_stack([np.full(len(ring), tip - length), ring])
    apex = np.array([tip, 0.0, 0.0], np.float32)
    centre = np.array([tip - length, 0.0, 0.0], np.float32)
    faces = []
    for i in range(_SEGMENTS):
        faces += [base[i], base[i + 1], apex]          # the side
        faces += [base[i + 1], base[i], centre]        # the cap
    return np.asarray(faces, np.float32)


def _arrow() -> np.ndarray:
    """One unit-length arrow along +x."""
    return np.concatenate([_cylinder(1.0 - _HEAD_LENGTH, _SHAFT_RADIUS),
                           _cone(1.0, _HEAD_LENGTH, _HEAD_RADIUS)])


def _triad() -> tuple[np.ndarray, np.ndarray]:
    """``(positions, axis index)`` for three arrows along x, y and z."""
    along_x = _arrow()
    # y is x turned a quarter turn about z; z is x turned about -y.
    to_y = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    to_z = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    parts = [along_x, along_x @ to_y.T, along_x @ to_z.T]
    positions = np.concatenate(parts).astype(np.float32)
    axis = np.concatenate([np.full(len(part), n, np.float32)
                           for n, part in enumerate(parts)])
    return positions, axis


#: The built-in letters' pixel size: 15 px tall in a 21 px cell, drawn texel
#: for pixel (times the window's scale) so the square edges stay square.
LABEL_SCALE = 3


def axis_labels(scale: int = LABEL_SCALE) -> np.ndarray:
    """The ``(h, 3 * h, 4)`` atlas :meth:`Axes.set_labels` takes: X, Y, Z in the
    built-in font, each in its arrow's colour, centred in a square cell."""
    cell = (text_mod.GLYPH_HEIGHT + 2) * scale
    atlas = np.zeros((cell, 3 * cell, 4), np.uint8)
    for axis, (letter, colour) in enumerate(zip("XYZ", COLOURS, strict=True)):
        glyph = text_mod.render([letter], scale=scale,
                                colour=tuple(round(255 * c) for c in colour))
        h, w = glyph.shape[:2]
        top, left = (cell - h) // 2, axis * cell + (cell - w) // 2
        atlas[top:top + h, left:left + w] = glyph
    return atlas


class Axes:
    """The triad, its labels, and where in the window they are drawn."""

    def __init__(self) -> None:
        self.visible = True
        self._program = 0
        self._label_program = 0
        self._uniforms: gl.Uniforms | None = None
        self._label_uniforms: gl.Uniforms | None = None
        self._array: gl.VertexArray | None = None
        self._positions: gl.Buffer | None = None
        self._axis: gl.Buffer | None = None
        self._count = 0

        self._label_array: gl.VertexArray | None = None
        self._label_buffer: gl.Buffer | None = None
        self._atlas = 0
        self._atlas_cells = 0
        #: A cell's size in pixels for an atlas drawn texel for pixel, or None:
        #: a fifth of the corner square, however big the host drew it.
        self._cell_pixels: int | None = None
        #: What draws the letters, called whenever there is a new GL context:
        #: a function returning the atlas :meth:`set_labels` takes, drawn at
        #: whatever size (it is scaled, through mipmaps). ``None``: the
        #: built-in pixel font, texel for pixel.
        self.label_source = None

        # The supersampled picture of the arrows, remade when the corner
        # changes size.
        self._composite_program = 0
        self._composite_uniforms: gl.Uniforms | None = None
        self._composite_array: gl.VertexArray | None = None
        self._composite_buffer: gl.Buffer | None = None
        self._fbo = 0
        self._fbo_colour = 0
        self._fbo_depth = 0
        self._fbo_size = 0

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        """Compile and upload. A GL context must be current."""
        if self._program:
            return
        self._program = gl.program(_ARROW_VERTEX, _ARROW_FRAGMENT, name="axes")
        self._uniforms = gl.Uniforms(self._program)
        positions, axis = _triad()
        self._array = gl.VertexArray()
        self._positions = gl.Buffer()
        self._positions.set(positions)
        self._array.attribute(0, self._positions, 3, GL.GL_FLOAT)
        self._axis = gl.Buffer()
        self._axis.set(axis)
        self._array.attribute(1, self._axis, 1, GL.GL_FLOAT)
        self._count = len(positions)

        self._label_program = gl.program(_LABEL_VERTEX, _LABEL_FRAGMENT,
                                         name="axis labels")
        self._label_uniforms = gl.Uniforms(self._label_program)
        self._label_array = gl.VertexArray()
        self._label_buffer = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        stride = 4 * 4
        self._label_array.attribute(0, self._label_buffer, 2, GL.GL_FLOAT,
                                    stride=stride, offset=0)
        self._label_array.attribute(1, self._label_buffer, 2, GL.GL_FLOAT,
                                    stride=stride, offset=8)
        self._composite_program = gl.program(_COMPOSITE_VERTEX, _COMPOSITE_FRAGMENT,
                                             name="axes composite")
        self._composite_uniforms = gl.Uniforms(self._composite_program)
        self._composite_array = gl.VertexArray()
        self._composite_buffer = gl.Buffer()
        self._composite_buffer.set(np.array(
            [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], np.float32))
        self._composite_array.attribute(0, self._composite_buffer, 2, GL.GL_FLOAT)
        if not self._atlas_cells:         # unless a host drew its own already
            if self.label_source is not None:
                self.set_labels(self.label_source())
            else:
                self.set_labels(axis_labels(), pixel_exact=True)

    def set_labels(self, atlas, *, pixel_exact: bool = False) -> None:
        """Take an ``(h, 3 * h, 4)`` uint8 RGBA atlas of the three glyphs.

        Whoever has a toolkit draws it; this module only puts it on the card.
        ``None`` takes the labels away -- the arrows still say which way is
        which by their colour; :func:`axis_labels` puts the built-in ones back.
        ``pixel_exact``: draw a texel per pixel (times the window's scale), as
        a pixel font wants, rather than scaled to a fifth of the corner.
        """
        if atlas is None:
            self._atlas_cells = 0
            return
        atlas = np.ascontiguousarray(atlas, np.uint8)
        height, width = atlas.shape[:2]
        self._cell_pixels = height if pixel_exact else None
        # A font drawn big and shown small is shrunk through its mipmaps; read
        # from the full-size image alone, most of each glyph is skipped over.
        shrink = GL.GL_NEAREST if pixel_exact else GL.GL_LINEAR_MIPMAP_LINEAR
        grow = GL.GL_NEAREST if pixel_exact else GL.GL_LINEAR
        if not self._atlas:
            self._atlas = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._atlas)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, shrink)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, grow)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, width, height, 0,
                        GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, atlas)
        if not pixel_exact:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        self._atlas_cells = 3

    def delete(self) -> None:
        for resource in (self._array, self._positions, self._axis,
                         self._label_array, self._label_buffer,
                         self._composite_array, self._composite_buffer):
            if resource is not None:
                resource.delete()
        self._composite_array = self._composite_buffer = None
        for handle in (self._program, self._label_program, self._composite_program):
            if handle:
                GL.glDeleteProgram(handle)
        self._program = self._label_program = self._composite_program = 0
        self._delete_target()
        if self._atlas:
            GL.glDeleteTextures(1, [self._atlas])
            self._atlas = 0
        self._atlas_cells = 0                 # the texture is gone with the context

    # -- drawing ---------------------------------------------------------- #

    def draw(self, camera, width: int, height: int, scale: float = 1.0) -> None:
        """Draw the triad into the corner of a *width* x *height* viewport."""
        if not (self.visible and self.ready):
            return
        size = int(SIZE * scale)
        margin = int(MARGIN * scale)
        size = min(size, max(1, width - 2 * margin), max(1, height - 2 * margin))

        rotation = self._rotation(camera)
        projection = self._projection()
        self._draw_arrows(rotation, projection, size)
        GL.glViewport(margin, margin, size, size)
        self._composite()
        self._draw_labels(rotation, projection, size, scale)
        GL.glViewport(0, 0, width, height)

    def _draw_arrows(self, rotation: np.ndarray, projection: np.ndarray,
                     size: int) -> None:
        """The arrows, into :data:`SUPERSAMPLE` times the corner's pixels.

        A framebuffer of their own also gives them a depth buffer of their
        own: the window's, which the model has filled, is not touched at all.
        """
        previous = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
        clear = GL.glGetFloatv(GL.GL_COLOR_CLEAR_VALUE)
        self._ensure_target(size * SUPERSAMPLE)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        GL.glViewport(0, 0, self._fbo_size, self._fbo_size)
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        # Opaque, whatever the scene left on: the alpha written here is what
        # _composite lays the arrows over the picture by.
        blending = GL.glIsEnabled(GL.GL_BLEND)
        GL.glDisable(GL.GL_BLEND)

        GL.glUseProgram(self._program)
        self._uniforms.matrix("rotation", rotation)
        self._uniforms.matrix("projection", projection)
        GL.glUniform3fv(self._uniforms["colours"], 3,
                        np.asarray(COLOURS, np.float32))
        self._uniforms.float("ambient", 0.45)
        self._uniforms.float("headlight", 0.55)
        self._array.bind()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._count)
        GL.glUseProgram(0)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, previous)
        GL.glClearColor(*(float(c) for c in clear))
        if blending:
            GL.glEnable(GL.GL_BLEND)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_colour)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)

    def _composite(self) -> None:
        """The supersampled arrows, shrunk into the current viewport."""
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        # Colour only: the window's alpha stays opaque. A host that composes
        # its GL picture with that alpha (Qt's QOpenGLWidget) would otherwise
        # show the half-covered edge pixels through to what lies behind.
        GL.glBlendFuncSeparate(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA,
                               GL.GL_ZERO, GL.GL_ONE)
        GL.glUseProgram(self._composite_program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_colour)
        self._composite_uniforms.int("picture", 0)
        self._composite_array.bind()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _ensure_target(self, pixels: int) -> None:
        """A square colour texture and depth buffer, *pixels* on a side."""
        if self._fbo and self._fbo_size == pixels:
            return
        self._delete_target()
        self._fbo_colour = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_colour)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER,
                           GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, pixels, pixels, 0,
                        GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        self._fbo_depth = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._fbo_depth)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24,
                                 pixels, pixels)
        previous = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
        self._fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0,
                                  GL.GL_TEXTURE_2D, self._fbo_colour, 0)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT,
                                     GL.GL_RENDERBUFFER, self._fbo_depth)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, previous)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            self._delete_target()
            raise RuntimeError(f"triad framebuffer incomplete (0x{int(status):x})")
        self._fbo_size = pixels

    def _delete_target(self) -> None:
        if self._fbo:
            GL.glDeleteFramebuffers(1, [self._fbo])
        if self._fbo_depth:
            GL.glDeleteRenderbuffers(1, [self._fbo_depth])
        if self._fbo_colour:
            GL.glDeleteTextures(1, [self._fbo_colour])
        self._fbo = self._fbo_depth = self._fbo_colour = self._fbo_size = 0

    @staticmethod
    def _rotation(camera) -> np.ndarray:
        """The camera's orientation with its position thrown away.

        The triad shows which way the model is turned, not where it is: a pan
        must not slide it out of its corner, and a zoom must not change its
        size.
        """
        rotation = camera.view_matrix().copy()
        rotation[:3, 3] = 0.0
        # Push it away from the eye so that the whole arrow is in front of the
        # near plane of the little orthographic box below.
        rotation[2, 3] = -3.0
        return rotation

    @staticmethod
    def _projection() -> np.ndarray:
        """A small orthographic box, just big enough for a turned triad."""
        half = 1.35                       # an arrow is 1 long, plus its head
        matrix = np.eye(4)
        matrix[0, 0] = matrix[1, 1] = 1.0 / half
        matrix[2, 2] = -1.0 / 5.0
        matrix[2, 3] = -0.0
        return matrix

    def _draw_labels(self, rotation: np.ndarray, projection: np.ndarray,
                     size: int, scale: float) -> None:
        """A textured quad at the tip of each arrow."""
        if not self._atlas_cells:
            return
        tips = np.array([[1.22, 0.0, 0.0], [0.0, 1.22, 0.0], [0.0, 0.0, 1.22]])
        clip = np.column_stack([tips, np.ones(3)]) @ (projection @ rotation).T
        ndc = clip[:, :3] / clip[:, 3:4]

        half = (0.20 if self._cell_pixels is None   # of the little viewport, per glyph
                else self._cell_pixels * scale / size)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]],
                           np.float32) * half
        rows = []
        for axis in range(3):
            u0, u1 = axis / 3.0, (axis + 1) / 3.0
            texels = np.array([[u0, 1], [u1, 1], [u1, 0],
                               [u0, 1], [u1, 0], [u0, 0]], np.float32)
            rows.append(np.column_stack([corners + ndc[axis, :2], texels]))
        data = np.concatenate(rows).astype(np.float32)

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA,
                               GL.GL_ZERO, GL.GL_ONE)       # alpha: see _composite
        GL.glUseProgram(self._label_program)
        self._label_buffer.set(data)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._atlas)
        self._label_uniforms.int("atlas", 0)
        self._label_array.bind()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(data))
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
