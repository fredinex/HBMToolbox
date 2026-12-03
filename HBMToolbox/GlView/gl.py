"""The thin layer between this viewer and PyOpenGL.

Shader compilation with an error that says which shader and why, and the
handful of buffer and vertex-array wrappers everything else is written in.
Nothing here knows about meshes, cameras or wx -- it is the vocabulary the
drawing modules are written in, and the only place that imports
``OpenGL.GL``'s raw names in bulk.

Core profile 3.3 throughout: no fixed-function pipeline, no client-side arrays,
a vertex array object bound before any draw. That is the floor every driver
this has to run on clears with room to spare -- Mesa on this machine answers
4.6, the NVIDIA machine that reported the black VTK windows answers 4.5 -- and
it is the last version that needs no extension for what is drawn here.
"""

from __future__ import annotations

import logging

import numpy as np
from OpenGL import GL

log = logging.getLogger(__name__)


class ShaderError(RuntimeError):
    """A shader would not compile, or a program would not link."""


def _shader(kind: int, source: str, name: str) -> int:
    handle = GL.glCreateShader(kind)
    if not handle:
        # Every GL call quietly does nothing when no context is current, and
        # this is the first call that returns something checkable -- so it is
        # where a missing context is caught, rather than fifty calls later
        # when a draw produces a black rectangle for no stated reason.
        raise ShaderError(f"could not create the {name} shader -- "
                          "is a GL context current?")
    GL.glShaderSource(handle, source)
    GL.glCompileShader(handle)
    if not GL.glGetShaderiv(handle, GL.GL_COMPILE_STATUS):
        report = GL.glGetShaderInfoLog(handle)
        GL.glDeleteShader(handle)
        raise ShaderError(f"{name} shader:\n{_decode(report)}\n\n"
                          f"{_numbered(source)}")
    return handle


def _decode(report) -> str:
    return report.decode("utf-8", "replace").strip() if isinstance(report, bytes) \
        else str(report).strip()


def _numbered(source: str) -> str:
    """The source with line numbers, because a driver reports line numbers."""
    return "\n".join(f"{n:4d} | {line}"
                     for n, line in enumerate(source.splitlines(), start=1))


def program(vertex: str, fragment: str, name: str = "program",
            geometry: str | None = None) -> int:
    """Compile and link one shader program, or raise :class:`ShaderError`.

    *geometry*, when given, is a geometry shader between the two -- core
    since GL 3.2, so within the 3.3 every machine here has."""
    handles = [_shader(GL.GL_VERTEX_SHADER, vertex, f"{name} vertex"),
               _shader(GL.GL_FRAGMENT_SHADER, fragment, f"{name} fragment")]
    if geometry is not None:
        handles.append(_shader(GL.GL_GEOMETRY_SHADER, geometry, f"{name} geometry"))
    handle = GL.glCreateProgram()
    for shader in handles:
        GL.glAttachShader(handle, shader)
    GL.glLinkProgram(handle)
    for shader in handles:
        GL.glDetachShader(handle, shader)
        GL.glDeleteShader(shader)
    if not GL.glGetProgramiv(handle, GL.GL_LINK_STATUS):
        report = _decode(GL.glGetProgramInfoLog(handle))
        GL.glDeleteProgram(handle)
        raise ShaderError(f"{name} would not link:\n{report}")
    return handle


def blend_over() -> None:
    """Blend what is drawn next over the picture -- its colour only.

    The window's alpha stays opaque: a translucent pass that wrote its own
    alpha into the framebuffer left the window translucent there, and a
    compositor that takes the window's alpha at its word -- GNOME on Wayland,
    Qt's QOpenGLWidget -- then showed the desktop through it, with whatever
    the pass was drawn over. A skin made 70 % transparent took the bones under
    it away with it. Xvfb and an offscreen read never show it: nothing there
    composes with that alpha.
    """
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA,
                           GL.GL_ZERO, GL.GL_ONE)


class Uniforms:
    """Uniform locations, looked up once and cached by name.

    A location of -1 means the driver optimised the uniform away, which is not
    an error and not worth a branch at every call site: setting it is a no-op
    in GL, so it stays one here.
    """

    def __init__(self, handle: int) -> None:
        self._handle = handle
        self._cache: dict[str, int] = {}

    def __getitem__(self, name: str) -> int:
        if name not in self._cache:
            self._cache[name] = GL.glGetUniformLocation(self._handle, name)
        return self._cache[name]

    def matrix(self, name: str, value: np.ndarray) -> None:
        """Set a 4x4 uniform from a row-major numpy matrix."""
        GL.glUniformMatrix4fv(self[name], 1, GL.GL_TRUE,
                              np.ascontiguousarray(value, np.float32))

    def vec3(self, name: str, value) -> None:
        GL.glUniform3f(self[name], *(float(v) for v in value))

    def vec2(self, name: str, value) -> None:
        GL.glUniform2f(self[name], *(float(v) for v in value))

    def float(self, name: str, value: float) -> None:
        GL.glUniform1f(self[name], float(value))

    def int(self, name: str, value: int) -> None:
        GL.glUniform1i(self[name], int(value))


class Buffer:
    """One GL buffer object, uploaded from and updated by numpy arrays."""

    def __init__(self, target=GL.GL_ARRAY_BUFFER, usage=GL.GL_STATIC_DRAW) -> None:
        self.handle = int(GL.glGenBuffers(1))
        self.target = target
        self.usage = usage
        self.nbytes = 0

    def set(self, data: np.ndarray) -> None:
        """Replace the whole buffer."""
        data = np.ascontiguousarray(data)
        GL.glBindBuffer(self.target, self.handle)
        GL.glBufferData(self.target, data.nbytes, data, self.usage)
        self.nbytes = data.nbytes

    def update(self, data: np.ndarray, offset: int = 0) -> None:
        """Overwrite part of the buffer without reallocating it.

        The path that makes a per-cell attribute cheap: hiding a part, or
        recolouring the whole model, is this call over an array of one byte or
        four per cell, with the geometry left untouched on the card.
        """
        data = np.ascontiguousarray(data)
        GL.glBindBuffer(self.target, self.handle)
        GL.glBufferSubData(self.target, offset, data.nbytes, data)

    def delete(self) -> None:
        if self.handle:
            GL.glDeleteBuffers(1, [self.handle])
            self.handle = 0


class TextureBuffer:
    """A buffer read in a shader as ``samplerBuffer`` / ``usamplerBuffer``.

    How every per-cell attribute reaches the fragment shader. The alternative
    -- an attribute per vertex -- would mean three copies of each cell's colour
    and visibility, re-uploaded on every change; this way a cell is one entry,
    the vertex carries only its cell index, and a change is a
    :meth:`Buffer.update` of a few bytes per cell.
    """

    def __init__(self, internal_format=GL.GL_RGBA8) -> None:
        self.buffer = Buffer(GL.GL_TEXTURE_BUFFER, GL.GL_DYNAMIC_DRAW)
        self.texture = int(GL.glGenTextures(1))
        self._format = internal_format

    def set(self, data: np.ndarray) -> None:
        self.buffer.set(data)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.texture)
        GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, self._format, self.buffer.handle)

    def update(self, data: np.ndarray, offset: int = 0) -> None:
        self.buffer.update(data, offset)

    def bind(self, unit: int) -> None:
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.texture)

    def delete(self) -> None:
        self.buffer.delete()
        if self.texture:
            GL.glDeleteTextures(1, [self.texture])
            self.texture = 0


class VertexArray:
    """A vertex array object. Core profile needs one bound for every draw."""

    def __init__(self) -> None:
        self.handle = int(GL.glGenVertexArrays(1))

    def bind(self) -> None:
        GL.glBindVertexArray(self.handle)

    def attribute(self, index: int, buffer: Buffer, size: int, gl_type,
                  *, integer: bool = False, stride: int = 0,
                  offset: int = 0) -> None:
        """Point attribute *index* at *buffer*.

        ``integer`` picks ``glVertexAttribIPointer``, which is not a detail:
        a cell index passed through the float path comes out of the shader
        having been through a float, and beyond 2^24 cells that stops being
        the number that went in.
        """
        self.bind()
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffer.handle)
        GL.glEnableVertexAttribArray(index)
        if integer:
            GL.glVertexAttribIPointer(index, size, gl_type, stride,
                                      GL.GLvoidp(offset))
        else:
            GL.glVertexAttribPointer(index, size, gl_type, GL.GL_FALSE, stride,
                                     GL.GLvoidp(offset))

    def delete(self) -> None:
        if self.handle:
            GL.glDeleteVertexArrays(1, [self.handle])
            self.handle = 0


def capabilities() -> dict[str, str]:
    """Vendor, renderer and versions of the context that is current now."""
    def ask(name):
        value = GL.glGetString(name)
        return value.decode("utf-8", "replace") if value else "unknown"

    return {
        "vendor": ask(GL.GL_VENDOR),
        "renderer": ask(GL.GL_RENDERER),
        "version": ask(GL.GL_VERSION),
        "glsl": ask(GL.GL_SHADING_LANGUAGE_VERSION),
    }


def read_pixels(width: int, height: int) -> np.ndarray:
    """``(height, width, 3)`` uint8 of the bound framebuffer, top row first.

    GL hands back the bottom row first; the flip here is so that everything
    above this line -- tests, snapshots, the image a report would carry --
    works in the direction pictures are written in.
    """
    GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
    raw = GL.glReadPixels(0, 0, width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
    flipped = np.frombuffer(raw, np.uint8).reshape(height, width, 3)[::-1]
    # Copied out: `frombuffer` is read-only and the flip leaves it with a
    # negative stride, so what a caller gets back is an array it cannot write
    # to and that still points into PyOpenGL's buffer. Both are traps, and a
    # frame is a megabyte -- the copy is not the expensive part of a read.
    return np.ascontiguousarray(flipped)
