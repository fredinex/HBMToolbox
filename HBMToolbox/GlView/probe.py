"""One known picture, drawn through the whole pipeline, and read back.

Small on purpose: a white field with a red triangle in the middle of it, drawn
with the same shader machinery everything else uses. It answers the question a
GL failure makes hard to answer -- *did anything reach the screen* -- and it
answers it the same way in three places: ``--check-gl``, the offscreen tests,
and a machine where the 3D view has come up black.

The picture is chosen so that a wrong answer is obvious rather than subtle. A
black frame means nothing drew. A white frame means the clear happened and the
draw did not. A frame that is red at the centre and white at the corners means
the context, the shaders, the vertex arrays, the viewport and the buffer swap
all did their job.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from . import gl

_VERTEX = """\
#version 330 core
layout(location = 0) in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }
"""

_FRAGMENT = """\
#version 330 core
out vec4 colour;
void main() { colour = vec4(0.85, 0.15, 0.15, 1.0); }
"""

#: A triangle covering the middle of the viewport, in clip coordinates.
_TRIANGLE = np.array([[-0.6, -0.5], [0.6, -0.5], [0.0, 0.6]], np.float32)


def draw(width: int, height: int) -> None:
    """Clear to white and draw the triangle. A context must be current."""
    handle = gl.program(_VERTEX, _FRAGMENT, name="probe")
    array = gl.VertexArray()
    buffer = gl.Buffer()
    buffer.set(_TRIANGLE)
    array.attribute(0, buffer, 2, GL.GL_FLOAT)

    GL.glViewport(0, 0, width, height)
    GL.glDisable(GL.GL_DEPTH_TEST)
    GL.glClearColor(1.0, 1.0, 1.0, 1.0)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
    GL.glUseProgram(handle)
    array.bind()
    GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
    GL.glUseProgram(0)
    GL.glFinish()

    array.delete()
    buffer.delete()
    GL.glDeleteProgram(handle)


def verdict(image) -> str:
    """What *image* shows: ``"drawn"``, ``"cleared"``, ``"black"`` or why not.

    Read off the picture rather than off the renderer, which is the entire
    point -- a render window can hold the triangle while the widget shows
    black, and only a reading of the widget tells the two apart.
    """
    if image is None:
        return "not read"
    image = np.asarray(image)
    if image.size == 0:
        return "empty"
    height, width = image.shape[:2]
    centre = image[height // 2, width // 2].astype(int)
    corner = image[2, 2].astype(int)

    red = centre[0] > 150 and centre[1] < 120 and centre[2] < 120
    white_corner = corner.min() > 200
    if red and white_corner:
        return "drawn"
    if white_corner:
        return "cleared but not drawn"
    if image.max() < 24:
        return "black -- nothing reached the surface"
    return (f"unexpected (centre {tuple(centre)}, corner {tuple(corner)})")
