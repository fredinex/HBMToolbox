"""A cross section's cut on the card: the GL side of :mod:`.section`.

The cut faces and the shells' cut lines carry the cell they came from, and are
coloured from the scene's own per-cell colour and flag buffers -- which is why
the layer is drawn by the scene (:meth:`.scene.Scene.set_section`) with those
bound, and not as a free overlay.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from . import gl
from .section import Section

_VERTEX = """\
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in uint cell;
uniform mat4 view;
uniform mat4 projection;
out vec3 eyePosition;
flat out uint cellIndex;
void main() {
    vec4 eye = view * vec4(position, 1.0);
    eyePosition = eye.xyz;
    cellIndex = cell;
    gl_Position = projection * eye;
}
"""

# The surface's own colouring (`.scene._SURFACE_FRAGMENT`): the same flags read
# the same way, the same tints. ``lit`` is 0 for lines -- a segment has no
# facet to light -- and ``fixedColour.a`` > 0 draws in that colour instead of
# the cell's (the element mesh on the cut).
_FRAGMENT = """\
#version 330 core
uniform samplerBuffer  cellColour;
uniform usamplerBuffer cellFlags;
uniform vec3  fillDirection;
uniform float ambient;
uniform float headlight;
uniform float fill;
uniform float lit;
uniform vec4  fixedColour;
in vec3 eyePosition;
flat in uint cellIndex;
out vec4 fragColour;
void main() {
    int cell = int(cellIndex);
    uint flags = texelFetch(cellFlags, cell).r;
    if ((flags & 1u) == 0u) discard;          // blanked
    if ((flags & 68u) != 0u) discard;         // part hidden (4) or eroded (64)
    vec4 colour = texelFetch(cellColour, cell);
    if (colour.a < 0.999) discard;            // ghosted: not cut
    if (fixedColour.a > 0.0) { fragColour = vec4(fixedColour.rgb, 1.0); return; }
    vec3 base = colour.rgb;
    if ((flags & 2u) != 0u) base = mix(base, vec3(1.0, 0.72, 0.15), 0.75);
    if ((flags & 16u) != 0u) base = mix(base, vec3(0.1, 0.85, 0.35), 0.7);
    if ((flags & 8u) != 0u) base = mix(base, vec3(0.102, 0.471, 0.761), 0.55);
    float light = 1.0;
    if (lit > 0.5) {
        vec3 normal = normalize(cross(dFdx(eyePosition), dFdy(eyePosition)));
        if (normal.z < 0.0) normal = -normal;
        light = ambient + headlight * max(normal.z, 0.0)
              + fill * max(dot(normal, normalize(fillDirection)), 0.0);
    }
    fragColour = vec4(clamp(base * light, 0.0, 1.0), 1.0);
}
"""

class SectionLayer:
    """A :class:`Section` on the card, and its pass.

    Drawn by the scene between the solid model and the ghosts, with the
    scene's cell colour and flag buffers bound -- the reason it is the scene's
    and not a free overlay (:meth:`.scene.Scene.set_section`).
    """

    def __init__(self) -> None:
        self._program = 0
        self._uniforms: gl.Uniforms | None = None
        self._array: gl.VertexArray | None = None
        self._points: gl.Buffer | None = None
        self._cells: gl.Buffer | None = None
        self._ranges = (0, 0, 0)                       # tris, outline, segments
        self._pending: tuple[Section, np.ndarray] | None = None

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        if self._program:
            return
        self._program = gl.program(_VERTEX, _FRAGMENT, name="section")
        self._uniforms = gl.Uniforms(self._program)
        self._array = gl.VertexArray()
        self._points = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        self._cells = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        self._array.attribute(0, self._points, 3, GL.GL_FLOAT)
        self._array.attribute(1, self._cells, 1, GL.GL_UNSIGNED_INT, integer=True)

    def delete(self) -> None:
        for resource in (self._array, self._points, self._cells):
            if resource is not None:
                resource.delete()
        if self._program:
            GL.glDeleteProgram(self._program)
        self._program = 0

    def set(self, section: Section | None, origin) -> None:
        """What to draw next, or nothing; sent to the card on the next draw."""
        self._pending = (section, np.asarray(origin, np.float64)) if section else None
        if section is None:
            self._ranges = (0, 0, 0)

    def _upload(self) -> None:
        if self._pending is None:
            return
        section, origin = self._pending
        self._pending = None
        points = np.concatenate([section.tris, section.outline, section.segments])
        cells = np.concatenate([np.repeat(section.tri_cell, 3),
                                np.repeat(section.outline_cell, 2),
                                np.repeat(section.segment_cell, 2)])
        self._points.set((points - origin).astype(np.float32))
        self._cells.set(cells.astype(np.uint32))
        self._ranges = (len(section.tris), len(section.outline), len(section.segments))

    def draw(self, view, projection, *, edges: bool, lighting, edge_colour,
             depth_offset: float, faces: bool = True) -> None:
        """The cut faces, their mesh when *edges*, and the shells' cuts. The
        caller has bound the cell colours to unit 1 and the flags to unit 2.

        Without *faces* (the wire view) the cut is its mesh only, in the
        cells' colours as the model's edges are then."""
        if not self.ready:
            return
        self._upload()
        n_tris, n_outline, n_segments = self._ranges
        if not (n_tris or n_segments):
            return
        GL.glUseProgram(self._program)
        u = self._uniforms
        u.matrix("view", view)
        u.matrix("projection", projection)
        u.int("cellColour", 1)
        u.int("cellFlags", 2)
        fill_direction, ambient, headlight, fill = lighting
        u.vec3("fillDirection", fill_direction)
        u.float("ambient", ambient)
        u.float("headlight", headlight)
        u.float("fill", fill)
        self._array.bind()
        GL.glUniform4f(u["fixedColour"], 0.0, 0.0, 0.0, 0.0)
        if n_tris and faces:
            u.float("lit", 1.0)
            if edges:
                GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
                GL.glPolygonOffset(depth_offset, depth_offset)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, n_tris)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        u.float("lit", 0.0)
        if n_segments:
            # One pixel, as a beam is: a wider line is not core-profile GL.
            GL.glDrawArrays(GL.GL_LINES, n_tris + n_outline, n_segments)
        if edges and n_outline:
            if faces:
                GL.glUniform4f(u["fixedColour"], *edge_colour, 1.0)
            GL.glDrawArrays(GL.GL_LINES, n_tris, n_outline)
        GL.glUseProgram(0)
