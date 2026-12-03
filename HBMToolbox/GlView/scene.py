"""The GL side: what is on the card, what the shaders do with it, and picking.

The shape of the thing, which is the whole design in four lines:

  * **The geometry is uploaded once and never touched again.** Points as they
    are in the deck, triangles as indices into them.
  * **Everything a cell *says* lives beside the geometry**, one entry per cell,
    in buffers the fragment shader reads: its colour, and a byte of flags.
  * **A triangle finds its cell through ``gl_PrimitiveID``**, so no vertex
    carries a cell index and no vertex is duplicated to hold one.
  * **Therefore hiding a part, or a thousand elements, or recolouring the
    whole model, is a write of one byte per cell** -- no re-extraction, no
    re-upload of geometry, no filter pipeline. This is what ``vtkThreshold``
    and a second actor were for, and it is the reason the rest of the viewer
    is as small as it is.

The normal is not stored either. It comes out of the derivative of the eye
position across the triangle, which gives the faceted shading a finite-element
mesh ought to have, costs no memory, and stays correct if the points ever move
(a d3plot animation would be a re-upload of the point buffer and nothing else).

Shell normals in a deck are not consistently wound, so the normal is turned to
face the viewer rather than the back faces being culled. A model must not have
holes in it because somebody meshed a patch the other way round.
"""

from __future__ import annotations

import ctypes
import logging
from contextlib import contextmanager
from string import Template

import numpy as np
from OpenGL import GL

from .._arrays import sorted_unique
from . import field as field_mod
from . import gl
from .axes import Axes
from .camera import Camera
from .marker import Marker
from .model import SPRING, Model
from .overlay import Legend, RubberBand
from .section import Cutter, LagrangeSection, Section, SectionFrames
from .section_layer import SectionLayer
from .surface import Surface

log = logging.getLogger(__name__)

#: Flag bits, one byte per cell. Written here as literals (``1u``, ``2u``,
#: ``4u``, ``8u``, ``16u``, ``32u``) into the shader sources below as well as
#: read here in numpy -- change one, change the other.
VISIBLE = 1
HIGHLIGHT = 2
#: A cell whose *part* is hidden, independent of :data:`VISIBLE`. The
#: difference is what :meth:`Scene.set_part_visible` is for: unlike blanking
#: an element, hiding a part never changes which faces are interior, so it
#: must never drive a re-extraction -- a part hidden and shown again has to
#: come back exactly as it was, blanking and all. Both bits are read by every
#: shader below the same way: either one discards the cell.
PART_HIDDEN = 4
#: The one thing under the cursor, told apart from :data:`HIGHLIGHT` by hue
#: rather than by strength, so hovering over something already selected still
#: reads as "the pointer is here" (:meth:`Scene.set_hover`). Not read by the
#: pick shader: it changes on every mouse-move, and must not cost the id
#: image its cache.
HOVER = 8
#: A cell collected into a selection that has not been handed over yet -- a
#: third state beside "marked" (:data:`HIGHLIGHT`) and "under the pointer"
#: (:data:`HOVER`), because a view that is collecting entities for a tool
#: still answers "where is element 41?" at the same time, and the two answers
#: must not be read as one. Green, so it is never taken for the gold of a
#: marked thing. Not read by the pick shader.
SELECTED = 16
#: Left out of the id pass, and nothing else: drawn exactly as before, but a
#: click goes *through* it to whatever is behind. What lets a pick restricted
#: to one family of elements reach a solid behind a shell that is in front of
#: it (:meth:`Scene.set_pickable`).
UNPICKABLE = 32
#: A cell whose element the solver has deleted (a d3plot state), apart from
#: :data:`VISIBLE`: blanking is the user's and erosion is the results', and
#: neither may undo the other -- "show hidden elements" brings back what was
#: blanked and leaves the eroded ones gone, and an element blanked by hand stays
#: so when it is the state that has it back. Discarded by every shader as
#: :data:`PART_HIDDEN` is (``68u`` in them is both bits), and left out of the
#: surface like a blanked cell (:meth:`Scene.set_eroded`).
ERODED = 64

#: How much of a ghosted cell is left:
#: enough that the shape of the body around a selection is still there, little
#: enough that the selection is plainly what is being shown.
GHOST_ALPHA = 0.08

#: A bare node's dot, in pixels -- what an earlier VTK-based viewer
#: set (``SetPointSize(3.0)``), carried over so a d3plot with no drawable mesh
#: looks the same as it always did.
NODE_POINT_SIZE = 3.0

#: A discrete element's spring: how wide it is, in the model's length units,
#: until :attr:`Scene.spring_size` says otherwise -- the same for every
#: spring, however long the element, so a short one and a long one read as
#: the same kind of thing. The coils run :data:`SPRING_LENGTH` widths along
#: the element, centred, with :data:`SPRING_PEAKS` peaks, and straight leads
#: out to the nodes; an element shorter than that is coiled end to end.
#: Made in the geometry shader below (``_SPRING_GEOMETRY``), which has the
#: last two written into its source.
SPRING_SIZE = 10.0
SPRING_LENGTH, SPRING_PEAKS = 2.0, 8

#: The ground a model stands on. White, as asked for, and as a measured
#: picture should be -- it is the one background that adds no cast of its own
#: to a colour somebody is reading off the screen.
BACKGROUND = (1.0, 1.0, 1.0)

#: Ambient, headlight and fill. A bare headlight (VTK's default) leaves every
#: silhouette black and flattens a body into a blob; the fill from the upper
#: left puts a shape back on it, and the ambient keeps the darkest facet still
#: readable against white. They sum to just under one on a facet square to the
#: eye, so a part's own colour is what comes back, not a brighter one.
AMBIENT, HEADLIGHT, FILL = 0.28, 0.54, 0.18
FILL_DIRECTION = (-0.4, 0.55, 0.73)

#: The element mesh drawn over the surface. Near-black rather than black: on
#: a dense mesh the lines merge into a field, and a field of pure black hides
#: the part colours underneath it altogether.
EDGE_COLOUR = (0.18, 0.20, 0.24)

#: How far the filled surface is pushed back so the lines sit on top of it
#: instead of fighting it for the same depth. Units of the smallest resolvable
#: depth difference, which is what glPolygonOffset counts in.
EDGE_DEPTH_OFFSET = 1.2

#: What a selected cell is mixed towards, and by how much.
HIGHLIGHT_TINT, HIGHLIGHT_MIX = (1.0, 0.72, 0.15), 0.75
#: What the cell under the cursor is mixed towards -- the same "info" blue
#: `.marker.POINT_COLOUR` marks a measured node in, so the vocabulary of "what
#: colour means what" stays the same shape whether it is a cell or a point.
#: Mixed in after the highlight, and more lightly, so hovering over a
#: selected cell still shows against its gold rather than being lost in it.
HOVER_TINT, HOVER_MIX = (0.102, 0.471, 0.761), 0.55
#: What a collected cell is mixed towards: between the two above in order, so
#: a marked cell that is also collected reads green, and the pointer resting
#: on it still shows blue over both.
SELECT_TINT, SELECT_MIX = (0.1, 0.85, 0.35), 0.7

#: What a cross section keeps of the model besides its cut: nothing, the side
#: the plane's normal (the axis) points to, or the other one.
SECTION_KEEP = (None, "+", "-")

#: How far the plane's outline reaches past the model, as a share of its size.
SECTION_MARGIN = 0.05

#: A bare node's dot in the id pass: wider than it is drawn, so that a node
#: cloud is not a field of three-pixel targets. The picker's own search
#: radius comes on top of this.
PICK_POINT_SIZE = 7.0


_SURFACE_VERTEX = """\
#version 330 core
layout(location = 0) in vec3 position;
// A section bound to the mesh: the point's distance from the plane where the
// model stood when it was placed (`Scene.set_section`'s reference).
layout(location = 1) in float side;
uniform mat4 view;          // world -> eye, with the model's own origin in it
uniform mat4 projection;    // eye -> clip
// A cross section's half space, in the same coordinates as `position`: what
// is kept has a positive distance. Read only while GL_CLIP_DISTANCE0 is on
// (`Scene.set_section`). `clipSide` weighs `side` in: 0 for a plane fixed in
// space, +-1 (and a zero plane) for one bound to the mesh.
uniform vec4 clipPlane;
uniform float clipSide;
out vec3 eyePosition;
void main() {
    vec4 eye = view * vec4(position, 1.0);
    eyePosition = eye.xyz;
    gl_ClipDistance[0] = dot(clipPlane, vec4(position, 1.0)) + clipSide * side;
    gl_Position = projection * eye;
}
"""

_SURFACE_FRAGMENT = """\
#version 330 core
uniform usamplerBuffer triangleCell;   // triangle -> cell
uniform samplerBuffer  cellColour;     // cell -> rgba, 0..1
uniform usamplerBuffer cellFlags;      // cell -> flag byte
uniform vec3  fillDirection;
uniform float ambient;
uniform float headlight;
uniform float fill;
// 1.0 draws the cells that are fully opaque, 0.0 the ones that are not. Two
// passes over one buffer: a ghosted shell has to be blended and must not
// write depth, and a solid model must do both, so they cannot be one pass.
uniform float opaquePass;
// Where this draw's triangles start in the buffer: the translucent pass draws
// it in two runs (`_draw_ghosts`), and a primitive id counts from each run's.
uniform int primitiveBase;
in vec3 eyePosition;
out vec4 fragColour;

void main() {
    int cell = int(texelFetch(triangleCell, primitiveBase + gl_PrimitiveID).r);
    uint flags = texelFetch(cellFlags, cell).r;
    if ((flags & 1u) == 0u) discard;          // blanked
    if ((flags & 68u) != 0u) discard;         // part hidden (4) or eroded (64)

    float alpha = texelFetch(cellColour, cell).a;
    if ((opaquePass > 0.5) != (alpha >= 0.999)) discard;

    // The facet normal, from how the eye position changes across this
    // triangle. In eye space the viewer is at the origin, so turning the
    // normal towards +z is turning it towards the viewer -- which is what
    // makes a back-facing shell light like a front-facing one.
    vec3 normal = normalize(cross(dFdx(eyePosition), dFdy(eyePosition)));
    if (normal.z < 0.0) normal = -normal;

    float light = ambient
                + headlight * max(normal.z, 0.0)
                + fill * max(dot(normal, normalize(fillDirection)), 0.0);

    vec3 base = texelFetch(cellColour, cell).rgb;
    // HIGHLIGHT_TINT / HIGHLIGHT_MIX, SELECT_TINT / SELECT_MIX, HOVER_TINT /
    // HOVER_MIX above -- keep these numbers each in step with the Python ones
    // they spell out.
    if ((flags & 2u) != 0u) base = mix(base, vec3(1.0, 0.72, 0.15), 0.75);
    if ((flags & 16u) != 0u) base = mix(base, vec3(0.1, 0.85, 0.35), 0.7);
    if ((flags & 8u) != 0u) base = mix(base, vec3(0.102, 0.471, 0.761), 0.55);
    fragColour = vec4(clamp(base * light, 0.0, 1.0), alpha);
}
"""

_EDGE_FRAGMENT = """\
#version 330 core
uniform usamplerBuffer edgeCell;       // line -> cell
uniform samplerBuffer  cellColour;     // cell -> rgba, 0..1
uniform usamplerBuffer cellFlags;      // cell -> flag byte
uniform vec3 colour;
// 1.0: the wire view (`Scene.wireframe`), where the edges are all there is of
// a face -- drawn in the cell's colour and tints, as a beam is, not in `colour`.
uniform float tinted;
out vec4 fragColour;
void main() {
    // A line asks what a face asks. Without this a ghosted shell keeps a
    // full-strength wireframe over an eight-per-cent surface, which reads as
    // the mesh being the thing that is there.
    int cell = int(texelFetch(edgeCell, gl_PrimitiveID).r);
    uint flags = texelFetch(cellFlags, cell).r;
    if ((flags & 1u) == 0u) discard;
    if ((flags & 68u) != 0u) discard;         // part hidden (4) or eroded (64)
    vec4 cellRgba = texelFetch(cellColour, cell);
    if (cellRgba.a < 0.999) discard;
    if (tinted < 0.5) { fragColour = vec4(colour, 1.0); return; }
    vec3 base = cellRgba.rgb;
    if ((flags & 2u) != 0u) base = mix(base, vec3(1.0, 0.72, 0.15), 0.75);
    if ((flags & 16u) != 0u) base = mix(base, vec3(0.1, 0.85, 0.35), 0.7);
    if ((flags & 8u) != 0u) base = mix(base, vec3(0.102, 0.471, 0.761), 0.55);
    fragColour = vec4(base, 1.0);
}
"""

_LINE_FRAGMENT = """\
#version 330 core
uniform usamplerBuffer lineCell;       // line -> cell
uniform samplerBuffer  cellColour;     // cell -> rgba, 0..1
uniform usamplerBuffer cellFlags;      // cell -> flag byte
out vec4 fragColour;
void main() {
    // A beam is its own cell, not a derived edge, so it is drawn in the
    // cell's own colour rather than the fixed EDGE_COLOUR the element mesh
    // uses -- a part's beams are that part's colour, the same as its faces.
    int cell = int(texelFetch(lineCell, gl_PrimitiveID).r);
    uint flags = texelFetch(cellFlags, cell).r;
    if ((flags & 1u) == 0u) discard;          // blanked
    if ((flags & 68u) != 0u) discard;         // part hidden (4) or eroded (64)
    vec4 colour = texelFetch(cellColour, cell);
    if (colour.a < 0.999) discard;            // ghosted
    vec3 base = colour.rgb;
    if ((flags & 2u) != 0u) base = mix(base, vec3(1.0, 0.72, 0.15), 0.75);
    if ((flags & 16u) != 0u) base = mix(base, vec3(0.1, 0.85, 0.35), 0.7);
    if ((flags & 8u) != 0u) base = mix(base, vec3(0.102, 0.471, 0.761), 0.55);
    fragColour = vec4(base, 1.0);
}
"""

_SPRING_GEOMETRY = """\
#version 330 core
// Beams pass through as the line they are; a discrete element's line comes
// out as a zigzag spring between the same two points, so the two are never
// taken for each other. The zigzag is laid out in eye space, across both
// the element and the line of sight, so it always faces the viewer -- a
// spring seen end-on has no length to show, and draws as its straight line.
layout(lines) in;
layout(line_strip, max_vertices = $VERTICES) out;
uniform mat4 projection;
uniform usamplerBuffer lineCell;       // line -> cell
uniform usamplerBuffer cellSpring;     // cell -> 1 for a spring
// The spring's width in model units (`Scene.spring_size`): the view matrix
// is rigid, so a length in eye space is the same length in the model.
uniform float springSize;
in vec3 eyePosition[];

void emit(vec3 eye, float t) {
    // The clip distance is linear along the element, and a coil beside the
    // axis is near enough to it to share it.
    gl_ClipDistance[0] = mix(gl_in[0].gl_ClipDistance[0],
                             gl_in[1].gl_ClipDistance[0], t);
    gl_Position = projection * vec4(eye, 1.0);
    // The fragment shaders find the cell through the primitive id, as they
    // would with no geometry shader at all.
    gl_PrimitiveID = gl_PrimitiveIDIn;
    EmitVertex();
}

void main() {
    vec3 a = eyePosition[0];
    vec3 b = eyePosition[1];
    vec3 axis = b - a;
    int cell = int(texelFetch(lineCell, gl_PrimitiveIDIn).r);
    // An orthographic projection looks down -z everywhere; a perspective one
    // along the ray to the element.
    vec3 sight = projection[3][3] > 0.5 ? vec3(0.0, 0.0, 1.0) : normalize(a + b);
    vec3 side = cross(axis, sight);
    float across = length(side);
    // `<=`, not `<`: a spring between coincident nodes has no axis, and
    // scaling by 0 / 0 below would emit NaN corners.
    if (texelFetch(cellSpring, cell).r == 0u || across <= 1e-6 * length(axis)) {
        emit(a, 0.0);
        emit(b, 1.0);
        EndPrimitive();
        return;
    }
    side *= 0.5 * springSize / across;
    // The coils' share of the element, centred: all of it when it is
    // shorter than the coils would be.
    float coiled = min(1.0, $LENGTH * springSize / length(axis));
    float lead = 0.5 * (1.0 - coiled);
    emit(a, 0.0);
    emit(a + lead * axis, lead);
    for (int k = 0; k < $PEAKS; ++k) {
        float t = lead + coiled * (float(k) + 0.5) / $PEAKS.0;
        emit(a + t * axis + ((k & 1) == 0 ? side : -side), t);
    }
    emit(b - lead * axis, 1.0 - lead);
    emit(b, 1.0);
    EndPrimitive();
}
"""
# A template rather than a format: the shader's own braces would need doubling.
_SPRING_GEOMETRY = Template(_SPRING_GEOMETRY).substitute(
    VERTICES=SPRING_PEAKS + 4, LENGTH=f"{SPRING_LENGTH:f}", PEAKS=SPRING_PEAKS)

_POINT_VERTEX = """\
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in float side;
uniform mat4 view;
uniform mat4 projection;
uniform float pointSize;
uniform vec4 clipPlane;     // as the surface's (`_SURFACE_VERTEX`)
uniform float clipSide;
void main() {
    gl_ClipDistance[0] = dot(clipPlane, vec4(position, 1.0)) + clipSide * side;
    gl_Position = projection * view * vec4(position, 1.0);
    gl_PointSize = pointSize;
}
"""

_POINT_FRAGMENT = """\
#version 330 core
uniform usamplerBuffer vertCell;       // point -> cell
uniform samplerBuffer  cellColour;     // cell -> rgba, 0..1
uniform usamplerBuffer cellFlags;      // cell -> flag byte
out vec4 fragColour;
void main() {
    int cell = int(texelFetch(vertCell, gl_PrimitiveID).r);
    uint flags = texelFetch(cellFlags, cell).r;
    if ((flags & 1u) == 0u) discard;
    if ((flags & 68u) != 0u) discard;         // part hidden (4) or eroded (64)
    vec4 colour = texelFetch(cellColour, cell);
    if (colour.a < 0.999) discard;
    vec3 base = colour.rgb;
    if ((flags & 2u) != 0u) base = mix(base, vec3(1.0, 0.72, 0.15), 0.75);
    if ((flags & 16u) != 0u) base = mix(base, vec3(0.1, 0.85, 0.35), 0.7);
    if ((flags & 8u) != 0u) base = mix(base, vec3(0.102, 0.471, 0.761), 0.55);
    fragColour = vec4(base, 1.0);
}
"""

_PICK_FRAGMENT = """\
#version 330 core
uniform usamplerBuffer primitiveCell;  // triangle / line / point -> cell
uniform usamplerBuffer cellFlags;
// Where this pass's primitives start in the one id space the three passes
// share: triangles first, then beams, then bare nodes (see `triangle_ids`).
uniform int idBase;
out uint fragId;
void main() {
    int cell = int(texelFetch(primitiveCell, gl_PrimitiveID).r);
    uint flags = texelFetch(cellFlags, cell).r;
    if ((flags & 1u) == 0u) discard;
    if ((flags & 68u) != 0u) discard;         // part hidden or eroded -- not pickable
    if ((flags & 32u) != 0u) discard;         // drawn, but clicked through
    // The *primitive*, not the cell: it knows its own nodes, which is what
    // node picking needs, and its cell is one lookup away on the CPU. Zero
    // is left meaning "nothing here".
    fragId = uint(idBase + gl_PrimitiveID) + 1u;
}
"""


class Scene:
    """Everything the card holds for one model, and the passes over it.

    Built lazily: :meth:`initialise` needs a current GL context and is called
    by whoever has one -- the canvas on its first paint, or an offscreen
    context in a test. :meth:`set_model` may be called before or after.
    """

    def __init__(self, *, picking: bool = True) -> None:
        self.camera = Camera()
        self.axes = Axes()
        self.band = RubberBand()
        #: The colour bar a fringe is read against. Empty until a field is
        #: set, and its numbers are the application's to draw (see
        #: :meth:`.overlay.Legend.set_labels`).
        self.legend = Legend()
        #: One shape drawn over the model that is not made of its elements --
        #: a cross section's cutting plane, or the nodes it is measured at.
        self.marker = Marker()
        #: Named layers of the same kind as :attr:`marker`, for a page that
        #: has several things to mark at once rather than the one -- a pivot
        #: dot, the node a hover is on, a set of nodes collected into a tool,
        #: each set, styled and cleared on its own. Made on first use, through
        #: :meth:`overlay`, so a page that wants none of this costs nothing.
        self.overlays: dict[str, Marker] = {}
        #: A cross section's cut faces (:meth:`set_section`), and the outline
        #: of its plane.
        self.section_layer = SectionLayer()
        self.section_outline = Marker()
        self._section_state: tuple[int, float, str | None] | None = None
        self._section: Section | None = None
        self._cutter: Cutter | None = None
        #: A section bound to the mesh (``set_section(reference=...)``): its
        #: cut, put on the nodes wherever they are, and each point's distance
        #: from its plane where the model stood -- for the shader to keep a
        #: side by. ``None``: a plane fixed in space, or none.
        self._lagrange: LagrangeSection | None = None
        self._bound_cutter: Cutter | None = None
        self._side_values: np.ndarray | None = None
        self._side = None
        self._recut = False
        #: Cuts of the plane worked out ahead for the states of an animation
        #: (:meth:`section_frames_for`), and the state the points now are.
        self._frames: SectionFrames | None = None
        self._points_key = None
        #: The model's points less the origin, as last sent to the card.
        self._local_points: np.ndarray | None = None
        self.model: Model | None = None
        self.surface: Surface | None = None

        #: Whether the id pass is built at all. It is a second shader program
        #: and a framebuffer the size of the window -- eight bytes a pixel,
        #: which is 16 MB on a 1920x1080 view -- and a page that only shows a
        #: mesh never asks it anything. Off, :meth:`triangle_ids` answers
        #: nothing and a :class:`~.picking.Picker` over this scene finds
        #: nothing, rather than either of them failing.
        self.picking = bool(picking)

        #: Whether the element mesh is drawn over the surface. Off to begin
        #: with, and for gui/criterion_views.py's reason: on a body-sized part
        #: the edges are dense enough to *be* the surface, and what a window
        #: opens on should be the shape.
        self.show_edges = False
        self._wireframe = False
        self._spring_size = SPRING_SIZE

        self._program = 0
        self._pick_program = 0
        self._pick_point_program = 0
        self._pick_line_program = 0
        self._edge_program = 0
        self._line_program = 0
        self._point_program = 0
        self._uniforms: gl.Uniforms | None = None
        self._pick_uniforms: gl.Uniforms | None = None
        self._pick_point_uniforms: gl.Uniforms | None = None
        self._pick_line_uniforms: gl.Uniforms | None = None
        self._edge_uniforms: gl.Uniforms | None = None
        self._line_uniforms: gl.Uniforms | None = None
        self._point_uniforms: gl.Uniforms | None = None
        self._edge_indices = None
        self._edge_cell = None
        self._n_edge_indices = 0
        #: Beam and discrete elements -- a line pass beside the edge pass (see
        #: :meth:`_draw_lines`), in the cell's own colour rather than the
        #: fixed one the element mesh uses. ``_cell_spring`` says, per cell,
        #: which lines are drawn as springs.
        self._line_indices = None
        self._line_cell = None
        self._cell_spring = None
        self._n_line_indices = 0
        #: Bare nodes -- what a d3plot with no drawable mesh is shown as, one
        #: cell per point, through ``gl_PointSize`` (:meth:`_draw_points`).
        self._point_indices = None
        self._point_cell = None
        self._n_point_indices = 0
        self._array: gl.VertexArray | None = None
        self._points = None
        #: ``[first, end)`` of the point rows changed since the last upload, when
        #: only some were (``set_points(..., rows=...)``); ``"points"`` in
        #: ``_dirty`` means all of them.
        self._point_span: tuple[int, int] | None = None
        self._indices = None
        self._tri_cell = None
        self._cell_colour = None
        self._cell_flags = None

        self._flags = np.empty(0, np.uint8)        # the CPU's copy, authoritative
        #: The cells :meth:`set_hover` tinted last, so the next hover clears
        #: them alone instead of every cell of the model; and whether any
        #: cell is ghosted, so a frame need not look through every alpha.
        self._hover_cells = None
        self._any_ghost = False
        self._colours = np.empty((0, 4), np.uint8)     # what the card is shown
        self._part_colours = np.empty((0, 3), np.uint8)  # what to go back to
        self._own_colours = np.empty((0, 3), np.uint8)   # the model's, unpainted
        self._model_colours = np.empty((0, 3), np.uint8)  # the deck's, never changed
        #: ``(low, high)`` of the fringe now drawn, or ``None`` for none. What
        #: a legend has to be told, and the one thing about a field that the
        #: per-cell colours no longer say.
        self.field_range: tuple[float, float] | None = None
        self._origin = np.zeros(3)                 # the model's own offset
        self._n_indices = 0

        self._pick_fbo = 0
        self._pick_colour = 0
        self._pick_depth = 0
        self._pick_size = (0, 0)
        #: What the id image in :attr:`_pick_fbo` was drawn for, or ``None``
        #: when it holds nothing worth keeping. See :meth:`_pick_key`.
        self._pick_drawn = None
        #: Bumped whenever the geometry or the flags change, so that the key
        #: below need not hash a million cells to notice.
        self._pick_epoch = 0
        #: Bumped whenever blanking or hiding changes which cells are drawn --
        #: and not by erosion or by moving the points -- for an overlay that
        #: stands on the drawn surface (a ghost of the undeformed model).
        self.visibility_epoch = 0
        #: What has changed on this side and not reached the card yet:
        #: ``"all"``, ``"points"``, ``"indices"``, ``"flags"``, ``"colours"``.
        #: Only :meth:`_sync` writes to the card, and only :meth:`draw` and
        #: :meth:`triangle_ids` call it -- the two places a GL context is
        #: current by contract. Everything else here is numpy, so it can be
        #: called from a checkbox, a menu or a timer, where a toolkit makes no
        #: promise about which context (if any) is current; and a thousand
        #: parts hidden in one loop cost one upload, not a thousand.
        self._dirty: set[str] = set()
        #: Open :meth:`batch` blocks, and the parts whose surface they owe.
        self._batch_depth = 0
        self._batch_pids: set[int] = set()
        #: Whether :meth:`_upload` put buffers on the card that a later,
        #: smaller write can update in place.
        self._on_card = False

    # -- setting up ------------------------------------------------------- #

    @property
    def ready(self) -> bool:
        return bool(self._program)

    def initialise(self) -> None:
        """Compile the shaders. A GL context must be current."""
        if self._program:
            return
        self._program = gl.program(_SURFACE_VERTEX, _SURFACE_FRAGMENT, name="surface")
        if self.picking:
            # Triangles and beams share the surface's vertex shader; a bare
            # node needs the point one, for its size.
            self._pick_program = gl.program(_SURFACE_VERTEX, _PICK_FRAGMENT,
                                            name="pick")
            self._pick_point_program = gl.program(_POINT_VERTEX, _PICK_FRAGMENT,
                                                  name="pick points")
            # A spring is clicked on its coils, where it is drawn.
            self._pick_line_program = gl.program(_SURFACE_VERTEX, _PICK_FRAGMENT,
                                                 name="pick lines",
                                                 geometry=_SPRING_GEOMETRY)
        # The same vertex shader: the lines run between the very points the
        # surface is drawn on, so a line can never drift off its own facet.
        self._edge_program = gl.program(_SURFACE_VERTEX, _EDGE_FRAGMENT, name="edges")
        # Beams share it too, for the same reason -- a beam's line runs
        # between the model's own points and never drifts off its element --
        # and so do the springs, coiled between those points on the card.
        self._line_program = gl.program(_SURFACE_VERTEX, _LINE_FRAGMENT, name="lines",
                                        geometry=_SPRING_GEOMETRY)
        self._point_program = gl.program(_POINT_VERTEX, _POINT_FRAGMENT, name="points")
        self._uniforms = gl.Uniforms(self._program)
        if self.picking:
            self._pick_uniforms = gl.Uniforms(self._pick_program)
            self._pick_point_uniforms = gl.Uniforms(self._pick_point_program)
            self._pick_line_uniforms = gl.Uniforms(self._pick_line_program)
        self._edge_uniforms = gl.Uniforms(self._edge_program)
        self._line_uniforms = gl.Uniforms(self._line_program)
        self._point_uniforms = gl.Uniforms(self._point_program)
        self.axes.initialise()
        self.band.initialise()
        self.legend.initialise()
        self.marker.initialise()
        for layer in self.overlays.values():
            layer.initialise()
        self.section_layer.initialise()
        self.section_outline.initialise()
        self._array = gl.VertexArray()
        # Dynamic: a d3plot's states and a live tool (the smoother, Node
        # Project) rewrite this buffer through `set_points` every frame,
        # where every other geometry buffer here is written once.
        self._points = gl.Buffer(usage=GL.GL_DYNAMIC_DRAW)
        self._side = gl.Buffer()
        self._indices = gl.Buffer(GL.GL_ELEMENT_ARRAY_BUFFER)
        self._edge_indices = gl.Buffer(GL.GL_ELEMENT_ARRAY_BUFFER)
        self._line_indices = gl.Buffer(GL.GL_ELEMENT_ARRAY_BUFFER)
        self._point_indices = gl.Buffer(GL.GL_ELEMENT_ARRAY_BUFFER)
        self._tri_cell = gl.TextureBuffer(GL.GL_R32UI)
        self._edge_cell = gl.TextureBuffer(GL.GL_R32UI)
        self._line_cell = gl.TextureBuffer(GL.GL_R32UI)
        self._cell_spring = gl.TextureBuffer(GL.GL_R8UI)
        self._point_cell = gl.TextureBuffer(GL.GL_R32UI)
        self._cell_colour = gl.TextureBuffer(GL.GL_RGBA8)
        self._cell_flags = gl.TextureBuffer(GL.GL_R8UI)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)          # shells are two-sided, see above
        if self.model is not None:
            self._upload()
        self._dirty.clear()

    def set_model(self, model: Model | None, surface: Surface | None = None, *,
                  frame_camera: bool = True) -> None:
        """Show *model*, or clear the view when it is ``None``.

        Pass ``frame_camera=False`` when the caller frames a shared camera.
        """
        from . import surface as surface_mod

        self.model = model
        # A plane through the last model means nothing in this one.
        self._drop_frames()
        self._section_state = self._section = self._cutter = None
        self._lagrange = self._side_values = self._bound_cutter = None
        self.section_layer.set(None, self._origin)
        self.section_outline.set(None)
        self.surface = (surface if surface is not None
                        else surface_mod.extract(model) if model is not None else None)
        if model is not None:
            self._flags = np.full(model.n_cells, VISIBLE, np.uint8)
            self._hover_cells = None
            self._any_ghost = False
            self._part_colours = model.cell_rgb()
            self._own_colours = self._part_colours.copy()
            self._model_colours = self._part_colours.copy()
            self._colours = np.empty((model.n_cells, 4), np.uint8)
            self._colours[:, :3] = self._part_colours
            self._colours[:, 3] = 255
            self.field_range = None
            self._origin = model.bounds().mean(axis=0)
            # A pivot is a node of the model that was on screen; a new deck
            # does not have it, and keeping the coordinates would turn the
            # next model about a point picked out of the last one.
            if frame_camera:
                self.camera.clear_pivot()
                self.camera.set_standard_view()
                self.camera.frame(model.bounds())
        else:
            self._flags = np.empty(0, np.uint8)
            self._hover_cells = None
            self._any_ghost = False
            self._colours = np.empty((0, 4), np.uint8)
            self._part_colours = np.empty((0, 3), np.uint8)
            self._own_colours = np.empty((0, 3), np.uint8)
            self._model_colours = np.empty((0, 3), np.uint8)
            self.field_range = None
            # Or a marker drawn on an empty view is offset by wherever the
            # last model happened to stand.
            self._origin = np.zeros(3)
        self._pick_epoch += 1
        self.visibility_epoch += 1
        self._dirty = {"all"}

    def _sync(self) -> None:
        """Send the card what changed since it was last told. Context current."""
        if not self._dirty or not self.ready:
            return
        dirty, self._dirty = self._dirty, set()
        span, self._point_span = self._point_span, None
        if "all" in dirty or not self._on_card:
            # Nothing on the card yet (the first upload found every cell
            # blanked) is the same case as a new model: there are no buffers
            # of the right size for a smaller write to update.
            self._upload()
            return
        if "points" in dirty and self.model is not None:
            # Into one buffer, kept: a d3plot's every state comes this way, and
            # a fresh float64 difference and its float32 copy were two arrays
            # of the model's size a frame.
            points = self.model.points
            local = self._local_points
            if local is None or local.shape != points.shape:
                local = self._local_points = np.empty(points.shape, np.float32)
            np.subtract(points, self._origin, out=local, casting="unsafe")
            self._points.update(local)
        elif span is not None and self.model is not None:
            first, end = span
            local = (self.model.points[first:end] - self._origin).astype(np.float32)
            self._points.update(local, offset=first * local.itemsize * 3)
        if "side" in dirty:
            self._upload_side()
        if "indices" in dirty:
            self._upload_indices()
        if "colours" in dirty and self._colours.size:
            self._cell_colour.update(self._colours)
        if "flags" in dirty and self._flags.size:
            self._cell_flags.update(self._flags)

    def _upload(self) -> None:
        """Put the model on the card. Geometry once; attributes are separate."""
        self._pick_epoch += 1
        surface = self.surface
        empty = (self.model is None or surface is None
                or (surface.n_tris == 0 and surface.n_lines == 0
                    and surface.n_verts == 0))
        self._on_card = not empty
        if empty:
            self._n_indices = self._n_edge_indices = 0
            self._n_line_indices = self._n_point_indices = 0
            return
        # Points relative to the model's own centre, so that float32 spends
        # its precision on the model rather than on how far from the origin
        # somebody positioned it. The offset goes back into the view matrix.
        local = (self.model.points - self._origin).astype(np.float32)
        self._points.set(local)
        self._array.attribute(0, self._points, 3, GL.GL_FLOAT)
        self._upload_side()
        self._array.bind()
        self._indices.set(surface.tris.astype(np.uint32))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._indices.handle)
        self._n_indices = int(surface.tris.size)
        self._edge_indices.set(surface.edges.astype(np.uint32))
        self._edge_cell.set(surface.edge_cell.astype(np.uint32))
        self._n_edge_indices = int(surface.edges.size)

        self._line_indices.set(surface.lines.astype(np.uint32))
        self._line_cell.set(surface.line_cell.astype(np.uint32))
        self._n_line_indices = int(surface.lines.size)

        self._point_indices.set(surface.verts.astype(np.uint32))
        self._point_cell.set(surface.vert_cell.astype(np.uint32))
        self._n_point_indices = int(surface.verts.size)

        self._tri_cell.set(surface.tri_cell.astype(np.uint32))
        self._cell_colour.set(self._colours)
        self._cell_flags.set(self._flags)
        # By shape, which never changes once a model is set: no write but this.
        self._cell_spring.set((self.model.types == SPRING).astype(np.uint8))
        log.info("uploaded %d triangles, %d beams, %d points over %d model points",
                 surface.n_tris, surface.n_lines, surface.n_verts, self.model.n_nodes)

    def _upload_side(self) -> None:
        """Each point's side of a section bound to the mesh, as attribute 1 --
        or no attribute (a constant 0) for a plane fixed in space or none."""
        if self._array is None or not self._on_card:
            return
        values = self._side_values
        if values is not None and self.model is not None and len(values) == self.model.n_nodes:
            self._side.set(values)
            self._array.attribute(1, self._side, 1, GL.GL_FLOAT)
        else:
            self._array.bind()
            GL.glDisableVertexAttribArray(1)

    def set_points(self, points, rows=None, key=None) -> None:
        """Move every node to *points*, without touching the mesh at all.

        This is the whole of what a d3plot's states are, and what the
        smoother and Node Project do to a live model: the same triangles, the
        same beams, the same surface -- extracted once and never again -- over
        coordinates that moved. *points* replaces :attr:`Model.points` in
        place, row for row: same shape, same order, same node ids, only where
        they stand is new.

        One write of the point buffer is the whole cost, where VTK's own
        arrangement was a ``SetData`` / ``Modified()`` *per part*, because
        each part held its own copy of the shared points. There is one copy
        here, so there is one write.

        The camera is not touched -- moving with the model is what makes an
        animation readable, and re-framing it on every state would fight the
        hand that is watching it play. A caller that wants the view fitted to
        the new pose asks for that itself.

        *rows*, when given, are the only rows that differ from the points drawn
        before: the card is sent the span from the first to the last of them
        instead of every point -- what a drag of part of a body model needs, whose
        whole point set is 20 ms of conversion a frame before anything is sent.

        *key* names these points -- a d3plot's state -- so that a cut worked
        out ahead for them (:meth:`section_frames_for`) is used rather than
        made again. ``None``: points nobody has cut ahead.
        """
        if self.model is None:
            return
        points = np.ascontiguousarray(points, np.float64)
        if points.shape != self.model.points.shape:
            raise ValueError(f"{points.shape} points for a model built on "
                             f"{self.model.points.shape}")
        self.model.points = points
        # The cutter reads the points afresh and copes with their drift itself.
        self._recut = self._section_state is not None
        self._points_key = key
        # Not the origin, which is deliberately never moved once a model is
        # set (see `set_model`): only the geometry the pick image and the
        # depth buffer depend on has changed.
        self._pick_epoch += 1
        rows = None if rows is None else np.asarray(rows)
        if rows is None or "points" in self._dirty:
            self._dirty.add("points")
        elif rows.size:
            first, end = int(rows.min()), int(rows.max()) + 1
            if self._point_span is not None:
                first = min(first, self._point_span[0])
                end = max(end, self._point_span[1])
            self._point_span = (first, end)
            self._dirty.add("rows")

    def delete(self) -> None:
        for resource in (self._array, self._points, self._side, self._indices,
                         self._edge_indices, self._edge_cell, self._tri_cell,
                         self._line_indices, self._line_cell, self._cell_spring,
                         self._point_indices, self._point_cell,
                         self._cell_colour,
                         self._cell_flags):
            if resource is not None:
                resource.delete()
        for handle in (self._program, self._pick_program, self._pick_point_program,
                       self._pick_line_program, self._edge_program,
                       self._line_program, self._point_program):
            if handle:
                GL.glDeleteProgram(handle)
        self._program = self._pick_program = self._pick_point_program = 0
        self._pick_line_program = 0
        self._edge_program = 0
        self._line_program = self._point_program = 0
        self.axes.delete()
        self.band.delete()
        self.legend.delete()
        self.marker.delete()
        for layer in self.overlays.values():
            layer.delete()
        self.section_layer.delete()
        self.section_outline.delete()
        self._delete_pick_target()

    # -- overlay layers ----------------------------------------------------- #

    def overlay(self, name: str) -> Marker:
        """The named overlay layer, made -- and initialised, if the scene
        already has a GL context -- on first use.

        Independent of :attr:`marker` and of every other named layer: a
        pivot dot, a hover point, a set of nodes collected into a tool can
        all be on screen together, each set, styled and cleared through its
        own :class:`Marker` without disturbing the others.
        """
        layer = self.overlays.get(name)
        if layer is None:
            layer = self.overlays[name] = Marker()
            if self.ready:
                layer.initialise()
        return layer

    def clear_overlay(self, name: str) -> None:
        """Take the named layer's shape away, if it has one. Never an error."""
        layer = self.overlays.get(name)
        if layer is not None:
            layer.set(None)

    # -- the wire view ------------------------------------------------------ #

    @property
    def spring_size(self) -> float:
        """How wide a discrete element's spring is drawn, in the model's length
        units -- one size for every spring (:data:`SPRING_SIZE` to begin with).
        A uniform: setting it re-uploads nothing."""
        return self._spring_size

    @spring_size.setter
    def spring_size(self, size: float) -> None:
        size = float(size)
        if not size > 0.0:
            raise ValueError(f"a spring size must be positive, not {size}")
        if size != self._spring_size:
            self._spring_size = size
            self._pick_epoch += 1                # the coils are clicked where drawn

    @property
    def wireframe(self) -> bool:
        """The wire view: the element edges of what is drawn, in its colours,
        and no faces -- so what lies behind a face shows through it, and can
        be clicked. The id pass draws the edges as well (:meth:`triangle_ids`):
        a click lands on the edge under the cursor, front-most, and a node
        pick on the nearest end of it, whatever face lies in front."""
        return self._wireframe

    @wireframe.setter
    def wireframe(self, on: bool) -> None:
        on = bool(on)
        if on != self._wireframe:
            self._wireframe = on
            self._pick_epoch += 1

    # -- a cross section ---------------------------------------------------- #

    def set_section(self, axis: int, offset: float, keep: str | None = None, *,
                    reference=None) -> Section:
        """Cut the model with the plane ``x[axis] = offset`` and show the cut.

        *keep* is what is drawn of the model besides the cut faces
        (:mod:`.section`): ``None`` nothing, ``"+"`` the side the axis points
        to, ``"-"`` the other -- that side as ever, the other one gone, cut
        through at the plane pixel by pixel. What is not drawn is not
        pickable either. The plane's outline is drawn round the model.

        The cut is worked out here, without the card, and answered -- what it
        met is a page's to say. It follows the nodes when they move
        (:meth:`set_points`); hiding, colouring or highlighting a part reaches
        its cut faces without a new one.

        *reference* (``(n, 3)``, the model's rows), when given, binds the
        section to the mesh -- a **Lagrange** section: the plane is placed
        through the model standing at *reference* (the undeformed model of an
        animation), and from then on it is the same material surface,
        wherever the nodes move (:class:`.section.LagrangeSection`); the side
        kept is the side each node was on there. ``None``: the plane stays
        fixed in space (an Euler section) and the nodes move through it. A
        bound section has no plane outline -- it is not flat once the model
        deforms.
        """
        if keep not in SECTION_KEEP:
            raise ValueError(f"keep={keep!r}: one of {SECTION_KEEP}")
        if self.model is None:
            raise ValueError("no model to cut")
        if self._cutter is None:
            self._cutter = Cutter(self.model)
        axis, offset = int(axis), float(offset)
        if axis not in (0, 1, 2):
            raise ValueError(f"axis {axis!r}: 0, 1 or 2 (x, y, z)")
        if reference is not None:
            reference = np.asarray(reference, np.float64)
            if reference.shape != self.model.points.shape:
                raise ValueError(f"{reference.shape} reference points for a model "
                                 f"of {self.model.points.shape}")
            self._drop_frames()                  # nothing to work out ahead
            # A cutter of its own: its extents stay those of the reference,
            # the plane's moves along it then cost no new measure.
            if self._bound_cutter is None:
                self._bound_cutter = Cutter(self.model, like=self._cutter)
            self._lagrange = self._bound_cutter.lagrange(axis, offset, reference)
            # Where each point was along the axis, less the origin as the
            # points on the card: the offset goes into the clip plane, so a
            # plane moved along the same reference sends the card nothing new
            # (a drag would otherwise upload a float per node a step).
            side = (reference[:, axis] - float(self._origin[axis])).astype(np.float32)
            known = self._side_values
            if known is None or known.shape != side.shape or not np.array_equal(known, side):
                self._side_values = side
                self._dirty.add("side")
        elif self._lagrange is not None:
            self._lagrange = self._side_values = None
            self._dirty.add("side")
        self._section_state = (axis, offset, keep)
        self._section = self._cut_now()
        self._recut = False
        self.section_layer.set(self._section, self._origin)
        self.section_outline.set(self._outline_or_none(), style="lines")
        self._pick_epoch += 1
        return self._section

    @property
    def section_bound(self) -> bool:
        """Whether the section on screen is bound to the mesh (Lagrange)."""
        return self._section_state is not None and self._lagrange is not None

    def _outline_or_none(self):
        return None if self._lagrange is not None else self._plane_outline()

    def clear_section(self) -> None:
        """The whole model again, and no cut. Never an error."""
        if self._section_state is None:
            return
        self._section_state = self._section = None
        if self._lagrange is not None:
            self._lagrange = self._side_values = None
            self._dirty.add("side")
        self._drop_frames()
        self.section_layer.set(None, self._origin)
        self.section_outline.set(None)
        self._pick_epoch += 1

    @property
    def section(self) -> Section | None:
        """The cut on screen, or ``None``."""
        if self._recut:
            self._cut_again()
        return self._section

    @property
    def section_state(self) -> tuple[int, float, str | None] | None:
        """``(axis, offset, keep)`` of the cut on screen, or ``None``."""
        return self._section_state

    def _cut_again(self) -> None:
        """The nodes moved under the plane: the same plane, cut again."""
        self._recut = False
        if self._section_state is not None and self._cutter is not None:
            self._section = self._cut_now()
            self.section_layer.set(self._section, self._origin)
            self.section_outline.set(self._outline_or_none(), style="lines")

    def _cut_now(self) -> Section:
        """The plane's cut of the points as they are: worked out ahead, when it
        was (:meth:`section_frames_for`), or here."""
        if self._lagrange is not None:
            return self._lagrange.at(self.model.points)    # cheap: no frames ahead
        axis, offset, _keep = self._section_state
        frames = self._frames
        if frames is not None and frames.matches(axis, offset):
            ahead = frames.get(self._points_key)
            if self._points_key is not None:
                frames.follow(self._points_key)
            if ahead is not None:
                return ahead
        return self._cutter.cut(axis, offset)

    def section_frames_for(self, frame_of, n_states: int) -> SectionFrames | None:
        """Cut the section's plane through every state of an animation, ahead,
        on a thread: ``frame_of(state)`` answers the model's points at a state
        (on that thread -- no shared buffer), and :meth:`set_points` with
        ``key=state`` then finds its cut ready. Started anew whenever the plane
        is not the one being cut; ``None`` with no section or no animation."""
        state = self._section_state
        if (state is None or n_states <= 0 or self._cutter is None
                or self._lagrange is not None):
            self._drop_frames()
            return None
        axis, offset, _keep = state
        if self._frames is not None and self._frames.matches(axis, offset):
            return self._frames
        self._drop_frames()
        self._frames = SectionFrames(self._cutter, frame_of, n_states, axis, offset)
        if self._points_key is not None:
            self._frames.follow(self._points_key)
        self._frames.start()
        return self._frames

    def section_ready(self, key) -> bool:
        """Whether the points named *key* (a state) can be shown without
        cutting them on this thread: their cut is worked out already, or
        nothing is working one out that would bring it.

        For a player that waits for its states rather than reading them on
        the window's thread: with a section, the cut is the other half of a
        state. Shown before it is ready, the window cuts it itself -- some
        25 ms on a body model, 180 ms where the body has moved far enough for
        every cell to be measured again -- and playing stuttered by that much,
        while the thread cut the same states beside it. Not ready, the thread
        is told this is the one wanted next.
        """
        frames = self._frames
        state = self._section_state
        if frames is None or state is None or key is None:
            return True
        if not frames.matches(state[0], state[1]):
            return True
        if frames.get(key) is not None or not frames.working:
            return True
        frames.follow(int(key) - 1)              # it is the one wanted next
        return False

    def forget_section_frames(self) -> None:
        """Drop the cuts worked out ahead: the states they were cut from are
        not the ones shown any more (another reference, say)."""
        self._drop_frames()

    def _drop_frames(self) -> None:
        frames, self._frames = getattr(self, "_frames", None), None
        if frames is not None:
            frames.stop(timeout=0.0)

    def _plane_outline(self) -> np.ndarray:
        """The rectangle the plane makes over the model's box, a little wider,
        as four segments."""
        axis, offset, _keep = self._section_state
        low, high = self.model.bounds()
        margin = (high - low).max() * SECTION_MARGIN
        u, v = [k for k in range(3) if k != axis]
        corners = np.zeros((4, 3))
        corners[:, axis] = offset
        for row, (a, b) in enumerate(((low, low), (high, low), (high, high), (low, high))):
            corners[row, u] = a[u] + (margin if a is high else -margin)
            corners[row, v] = b[v] + (margin if b is high else -margin)
        return corners[[0, 1, 1, 2, 2, 3, 3, 0]]

    def _clip_plane(self) -> tuple[float, float, float, float]:
        """The kept half space in the uploaded points' frame (the model less
        its origin), as ``(a, b, c, d)`` of ``a x + b y + c z + d >= 0``. For
        a section bound to the mesh ``a, b, c`` are zero: each point's
        ``side`` -- where it was along the axis -- stands in for where it is
        (:meth:`_clip_side`)."""
        axis, offset, keep = self._section_state
        sign = 1.0 if keep == "+" else -1.0
        plane = [0.0, 0.0, 0.0, -sign * (offset - float(self._origin[axis]))]
        if self._lagrange is None:
            plane[axis] = sign
        return tuple(plane)

    def _clip_side(self) -> float:
        """The weight of each point's ``side`` in its clip distance: the
        sign of the side kept, for a section bound to the mesh; else 0."""
        if self._lagrange is None:
            return 0.0
        return 1.0 if self._section_state[2] == "+" else -1.0

    def _clipping(self) -> bool:
        """Whether the model is cut by a plane this frame (it is not drawn at
        all with a section and nothing kept -- :meth:`_model_drawn`)."""
        return self._section_state is not None and self._section_state[2] is not None

    def _model_drawn(self) -> bool:
        return self._section_state is None or self._section_state[2] is not None

    @contextmanager
    def _clipped(self, *programs: tuple[int, gl.Uniforms]):
        """The model's passes -- *programs*, ``(handle, uniforms)`` each -- cut
        at the plane, when a section keeps a side."""
        clipping = self._clipping()
        plane = self._clip_plane() if clipping else (0.0, 0.0, 0.0, 1.0)
        side = self._clip_side() if clipping else 0.0
        for program, u in programs:
            if not program:
                continue
            GL.glUseProgram(program)
            GL.glUniform4f(u["clipPlane"], *plane)
            GL.glUniform1f(u["clipSide"], side)
        GL.glUseProgram(0)
        if clipping:
            GL.glEnable(GL.GL_CLIP_DISTANCE0)
        try:
            yield
        finally:
            if clipping:
                GL.glDisable(GL.GL_CLIP_DISTANCE0)

    # -- what is shown ---------------------------------------------------- #

    @property
    def flags(self) -> np.ndarray:
        """The per-cell flag bytes. Read freely; change through the methods."""
        return self._flags

    def visible(self) -> np.ndarray:
        return (self._flags & VISIBLE) != 0

    def set_visible(self, cells, visible: bool = True) -> None:
        """Show or hide *cells* (an index array or a boolean mask).

        The surface of every part this touches is worked out again, with the
        hidden cells left out, so that taking elements out of a solid exposes
        the faces that were behind them instead of leaving a hollow shell.
        That is the one operation here that is not free, and it is a discrete
        one -- a click or a drag, never a frame.
        """
        if self._flags.size == 0:
            return
        if visible:
            self._flags[cells] |= VISIBLE
        else:
            self._flags[cells] &= ~np.uint8(VISIBLE)
        self.visibility_epoch += 1
        self._push_flags()
        self._reskin(sorted_unique(self.model.cell_pid[cells]))

    def show_all(self) -> None:
        if self._flags.size == 0:
            return
        changed = sorted_unique(self.model.cell_pid[~self.visible()])
        self._flags |= VISIBLE
        self.visibility_epoch += 1
        self._push_flags()
        self._reskin(changed)

    def drawn_triangles(self, *, with_eroded: bool = False) -> np.ndarray:
        """``(n, 3)`` point indices of the surface's triangles of parts that are
        not hidden -- what a see-through copy of the model's outside is made
        of. The surface itself leaves out blanked and eroded cells.

        ``with_eroded``: the outside as if no element had been eroded -- the
        model as it was, for a picture of where it started. Only when cells
        are eroded is that a surface of its own, worked out here once (the
        whole model's, so seconds on a whole body); otherwise it is the
        scene's."""
        if self.model is None:
            return np.empty((0, 3), np.int32)
        surface = self.surface
        if with_eroded and self.eroded().any():
            # Kept while what is blanked stays as it is: a ghost rebuilt for
            # a hidden part (left out below, by its flag) or a moved reference
            # needs no extraction again. Keyed by the blanking mask itself.
            import hashlib

            from .surface import extract

            visible = self.visible()
            key = (id(self.model),
                   hashlib.blake2b(np.packbits(visible).tobytes(), digest_size=16).digest())
            cached = getattr(self, "_uneroded", None)
            if cached is None or cached[0] != key:
                cached = (key, extract(self.model, visible))
                self._uneroded = cached
            surface = cached[1]
        if surface is None or surface.n_tris == 0:
            return np.empty((0, 3), np.int32)
        shown = (self._flags[surface.tri_cell] & PART_HIDDEN) == 0
        return surface.tris if shown.all() else surface.tris[shown]

    def drawn(self) -> np.ndarray:
        """Which cells are actually on screen right now.

        Not the same question as :meth:`visible`, which is blanking's alone
        and is what the surface is re-extracted against -- a cell of a
        *hidden part* is still "visible" in that sense (nothing about its
        topology changed) but is not drawn, and must not be reachable by a
        box or a node pick either.
        """
        return (self._flags & (VISIBLE | PART_HIDDEN | ERODED)) == VISIBLE

    def eroded(self) -> np.ndarray:
        """Which cells are gone with an eroded element (:meth:`set_eroded`)."""
        return (self._flags & ERODED) != 0

    def set_eroded(self, cells, eroded: bool = True) -> None:
        """Take *cells* out of the picture as eroded elements, or bring them back.

        Kept apart from blanking (:meth:`set_visible`): this writes
        :data:`ERODED` only, so what the user blanked is blanked whether the
        element is there or not, and :meth:`show_all` does not bring an eroded
        element back. As blanking does, it works the surface of the parts it
        touches out again -- the faces behind an eroded solid appear -- so it
        is one step per state shown, and only the cells whose state changed
        should be passed.
        """
        if self._flags.size == 0:
            return
        if eroded:
            self._flags[cells] |= ERODED
        else:
            self._flags[cells] &= ~np.uint8(ERODED)
        self._push_flags()
        self._reskin(sorted_unique(self.model.cell_pid[cells]))

    def set_part_visible(self, pids, visible: bool = True) -> None:
        """Show or hide whole parts, apart from what is blanked inside them.

        Unlike :meth:`set_visible`, this never re-extracts anything: hiding a
        part does not remove any of its cells, so none of its faces become
        interior or exterior by it, and there is nothing for the surface to
        work out again. It is a write of :data:`PART_HIDDEN`, which every
        shader discards on exactly as it does :data:`VISIBLE` -- so showing
        the part again costs the same one write and brings back whichever of
        its elements were blanked before, because that state was never
        touched. VTK's version of this needed a second actor kept alongside
        the first, one for the part and one for its threshold; there is one
        cell array here, and hiding a part is one bit of it.
        """
        if self._flags.size == 0 or self.model is None:
            return
        cells = self._cells_of_parts(np.atleast_1d(np.asarray(pids, np.int64)))
        if cells.size == 0:
            return
        if visible:
            self._flags[cells] &= ~np.uint8(PART_HIDDEN)
        else:
            self._flags[cells] |= PART_HIDDEN
        self.visibility_epoch += 1
        # Unlike HIGHLIGHT/HOVER, PART_HIDDEN *is* read by the pick shader --
        # there is no `_reskin` here to bump this on the caller's behalf, so
        # it is done directly.
        self._pick_epoch += 1
        self._push_flags()

    def rebuild_parts(self, pids) -> None:
        """Work the surface of *pids* out again after their cells were edited.

        For a caller that rewrote :attr:`Model.conn` in place -- an element
        pointed at other nodes, same shape -- which no flag says anything
        about. Costs what blanking an element of those parts costs.
        """
        pids = sorted_unique(np.atleast_1d(np.asarray(pids, np.int64)))
        if self.surface is not None:
            self.surface.forget(pids)         # what it kept stands on the old cells
        self._reskin(pids)

    @contextmanager
    def batch(self):
        """Work out the surface once for everything blanked inside the block.

        Every :meth:`set_visible` re-extracts the parts it touched and puts
        the whole surface back together -- right for a click, and quadratic
        for a loop: hiding elements part by part across a body re-assembled
        the body's surface once per part. Inside this block the parts are
        only noted, and extracted together when the outermost block closes.
        Flags change at once as always; only :attr:`surface` lags until then.
        """
        self._batch_depth += 1
        try:
            yield self
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0 and self._batch_pids:
                pids, self._batch_pids = self._batch_pids, set()
                self._reskin(np.fromiter(sorted(pids), np.int64, len(pids)))

    def _reskin(self, pids) -> None:
        """Re-extract the named parts and put the new triangles on the card."""
        if self.surface is None or self.model is None or len(pids) == 0:
            return
        if self._batch_depth:
            self._batch_pids.update(int(p) for p in np.asarray(pids).ravel())
            # The flags changed now, and the pick shader reads them: the id
            # image is stale even while the surface waits for the block.
            self._pick_epoch += 1
            return
        self.surface.rebuild(self.model, self.visible() & ~self.eroded(), pids)
        self._pick_epoch += 1
        self._dirty.add("indices")

    def _upload_indices(self) -> None:
        """The surface's primitives again, after a re-extraction."""
        surface = self.surface
        self._indices.set(surface.tris.astype(np.uint32))
        self._tri_cell.set(surface.tri_cell.astype(np.uint32))
        self._n_indices = int(surface.tris.size)
        # The edges were worked out again with the triangles, so a cut face
        # gets its outline and a hidden element takes its own lines with it.
        self._edge_indices.set(surface.edges.astype(np.uint32))
        self._edge_cell.set(surface.edge_cell.astype(np.uint32))
        self._n_edge_indices = int(surface.edges.size)
        # A hidden beam, or a bare node hidden the same way, drops out of
        # `rebuild` exactly as an element does -- there is no re-extraction to
        # do for either, only the same list rebuilt with it left out.
        self._line_indices.set(surface.lines.astype(np.uint32))
        self._line_cell.set(surface.line_cell.astype(np.uint32))
        self._n_line_indices = int(surface.lines.size)
        self._point_indices.set(surface.verts.astype(np.uint32))
        self._point_cell.set(surface.vert_cell.astype(np.uint32))
        self._n_point_indices = int(surface.verts.size)

    def set_field(self, values, low: float | None = None,
                  high: float | None = None, *, percentile: float | None = None,
                  bands: int = field_mod.BANDS) -> tuple[float, float]:
        """Draw a value per cell as a fringe, and say what range it used.

        *values* is one number per cell, and a cell whose value is not finite
        keeps its part colour -- which is how "not in this selection" and
        "eroded" are told apart from "low" rather than being clamped into the
        bottom band with it.

        The range is worked out from the values when it is not given, with
        *percentile* capping the high end so that one outlying element cannot
        flatten a whole brain into one colour.

        Costs a write of four bytes per cell. The geometry is not touched, not
        re-extracted and not re-uploaded: a field is an attribute beside the
        mesh, which is the whole reason the renderer is built the way it is.
        """
        if self.model is None or self._colours.shape[0] == 0:
            return (0.0, 1.0)
        values = np.asarray(values, float).ravel()
        if values.size != self.model.n_cells:
            raise ValueError(f"{values.size} values for "
                             f"{self.model.n_cells} cells")
        if low is None or high is None:
            found = field_mod.range_of(values, percentile=percentile)
            low = found[0] if low is None else low
            high = found[1] if high is None else high
        self._colours[:, :3] = field_mod.colours(values, low, high,
                                                 base=self._part_colours,
                                                 bands=bands)
        self.field_range = (float(low), float(high))
        self.legend.set(field_mod.table(bands))
        # Numbered here, so that a field is readable the moment it is set. An
        # application that wants its own face calls `legend.set_labels` after.
        self.legend.label_range(float(low), float(high))
        self._push_colours()
        return self.field_range

    def set_ghost(self, cells=None, alpha: float = GHOST_ALPHA) -> None:
        """Fade *cells* to a shell, or bring everything back solid.

        What "show only these elements" means in a view that still has to say
        where in the body they are: the ones that matter stay solid and the
        rest keep their shape at a fraction of their opacity. Hiding the rest
        instead would answer a different question -- a handful of bright
        elements floating in nothing, with no way to tell a rib from a
        vertebra.

        Ghosted cells are still there: still picked, still counted, still
        re-skinned when something is hidden. Only their alpha changes, and
        that is one byte per cell.
        """
        if self._colours.shape[0] == 0:
            return
        self._colours[:, 3] = 255
        if cells is not None:
            self._colours[cells, 3] = np.clip(round(alpha * 255), 0, 254)
        self._any_ghost = bool(self.ghosted().any())
        self._push_colours()

    def ghosted(self) -> np.ndarray:
        """Which cells are drawn as a shell rather than solid."""
        return self._colours[:, 3] < 255

    def clear_field(self) -> None:
        """Back to one colour per part."""
        if self._colours.shape[0] == 0:
            self.field_range = None
            return
        self._colours[:, :3] = self._part_colours
        self.field_range = None
        self.legend.set(None)
        self._push_colours()

    def _push_colours(self) -> None:
        if self._colours.size:
            self._dirty.add("colours")

    def set_highlight(self, cells=None) -> None:
        """Pick *cells* out in gold, or clear the highlight with ``None``."""
        if self._flags.size == 0:
            return
        self._flags &= ~np.uint8(HIGHLIGHT)
        if cells is not None:
            self._flags[cells] |= HIGHLIGHT
        self._push_flags()

    def set_hover(self, cells=None) -> None:
        """Tint *cells* as the one thing under the cursor, or clear with ``None``.

        A second bit beside :data:`HIGHLIGHT`, so a hovered cell and a
        selected one read as two different things even when they are the
        same cell -- the pointer resting on something already selected still
        has to say "this is what it is on" without looking like the
        selection changed.

        Set on every predictive hover, which is a mouse-move away and not a
        click's -- unlike :meth:`set_visible`, this never touches the pick
        epoch. Neither :data:`HIGHLIGHT` nor :data:`HOVER` is read by the
        pick shader, so bumping it here would force the id image the very
        next hover reads from to be drawn again for a change that could not
        have altered what it says -- exactly the redraw
        :meth:`Scene.triangle_ids` exists to avoid.
        """
        if self._flags.size == 0:
            return
        if self._hover_cells is None:
            self._flags &= ~np.uint8(HOVER)
        else:
            self._flags[self._hover_cells] &= ~np.uint8(HOVER)
        self._hover_cells = None
        if cells is not None:
            self._flags[cells] |= HOVER
            self._hover_cells = np.array(cells, copy=True)
        self._push_flags()

    def set_selected(self, cells=None) -> None:
        """Tint *cells* as collected into a selection, or clear with ``None``.

        :data:`SELECTED`, beside :data:`HIGHLIGHT` rather than instead of it:
        see the constant. Like the highlight, not read by the pick shader, so
        the id image keeps its cache.
        """
        if self._flags.size == 0:
            return
        self._flags &= ~np.uint8(SELECTED)
        if cells is not None:
            self._flags[cells] |= SELECTED
        self._push_flags()

    def set_pickable(self, cells=None) -> None:
        """Let only *cells* be picked, or every cell again with ``None``.

        The rest are still drawn -- this is not hiding -- but a click passes
        through them to whatever is behind. A pick narrowed to shells has to
        reach the shell behind a solid rather than stop at the solid and
        answer "not a shell".

        :data:`UNPICKABLE` *is* read by the pick shader, so a change costs
        the id image its cache; asking for the filter already in place costs
        nothing, which is what lets a caller set it before every pick.
        """
        if self._flags.size == 0:
            return
        before = self._flags & UNPICKABLE
        if cells is None:
            self._flags &= ~np.uint8(UNPICKABLE)
        else:
            self._flags |= UNPICKABLE
            self._flags[cells] &= ~np.uint8(UNPICKABLE)
        if np.array_equal(before, self._flags & UNPICKABLE):
            return
        self._pick_epoch += 1
        self._push_flags()

    def set_colour(self, cells, rgb=None) -> None:
        """Paint *cells* in *rgb* (``0..255``), or give them back their part's.

        The colour a cell goes back to when a fringe is cleared, not a fringe
        of its own: what a tree does when it shows which body a part belongs
        to. While a fringe is on screen the new colour is kept for when it
        goes, and is not drawn until then.
        """
        if self.model is None or self._colours.shape[0] == 0:
            return
        if rgb is None:
            # Kept from set_model rather than asked of the model again: a tree
            # giving two thousand parts their colours back one at a time would
            # otherwise colour the whole model two thousand times.
            self._part_colours[cells] = self._own_colours[cells]
        else:
            self._part_colours[cells] = np.asarray(rgb, np.uint8)
        if self.field_range is None:
            self._colours[cells, :3] = self._part_colours[cells]
            self._push_colours()

    def set_own_colour(self, cells, rgb=None) -> None:
        """Make *rgb* (``0..255``) the colour of *cells* -- or, with ``None``,
        the colour the deck gave them again -- and paint them in it.

        Unlike :meth:`set_colour` this is the colour :meth:`set_colour` goes
        back to: a part the user painted stays painted after a tree's colours
        by assembly are switched off again.
        """
        if self.model is None or self._colours.shape[0] == 0:
            return
        self._own_colours[cells] = (self._model_colours[cells] if rgb is None
                                    else np.asarray(rgb, np.uint8))
        self.set_colour(cells, None)

    def set_alpha(self, cells, alpha: float = 1.0) -> None:
        """Draw *cells* at opacity *alpha* (``0..1``; ``1`` is solid), leaving
        every other cell's as it is -- where :meth:`set_ghost` sets the whole
        model's. Below one they are drawn in the translucent pass after the
        solid ones."""
        if self._colours.shape[0] == 0:
            return
        alpha = float(alpha)
        self._colours[cells, 3] = 255 if alpha >= 1.0 else np.clip(round(alpha * 255), 0, 254)
        self._any_ghost = bool(self.ghosted().any())
        self._push_colours()

    def _push_flags(self) -> None:
        """Send the flag bytes to the card.

        Does **not** bump the pick epoch -- :data:`HIGHLIGHT` and
        :data:`HOVER` are not read by the pick shader, and a caller changing
        one that is (:data:`VISIBLE`, :data:`PART_HIDDEN`) bumps it itself,
        because only it knows whether anything actually changed.
        """
        if self._flags.size:
            self._dirty.add("flags")

    def cells_of_part(self, pid: int) -> np.ndarray:
        return self._cells_of_parts([int(pid)])

    def _cells_of_parts(self, pids) -> np.ndarray:
        """Every cell of *pids*, from the surface's own index where it has one.

        A lookup per part rather than a pass over every cell of the model:
        hiding two thousand parts one at a time was two thousand passes.
        """
        if self.model is None:
            return np.empty(0, np.int64)
        known = self.surface.part_cells if self.surface is not None else {}
        if not known:
            return np.flatnonzero(np.isin(self.model.cell_pid, np.asarray(pids)))
        blocks = [known[int(p)] for p in pids if int(p) in known]
        if not blocks:
            return np.empty(0, np.int64)
        return np.concatenate(blocks).astype(np.int64, copy=False)

    # -- drawing ---------------------------------------------------------- #

    def _view_matrix(self) -> np.ndarray:
        """The camera's view matrix with the model's own offset folded in."""
        translate = np.eye(4)
        translate[:3, 3] = self._origin
        return self.camera.view_matrix() @ translate

    def draw(self, width: int, height: int, scale: float = 1.0, *,
             clear: bool = True, decorations: bool = True) -> None:
        """One frame into whatever framebuffer is bound.

        Several scenes can share one picture -- runs overlaid in one view, each
        a scene of its own under one camera: the first draws with *clear*, the
        others without, so they land in the colour and depth the first left
        and hide one another where they should; and only one of them draws the
        *decorations* (the triad, the legend, a band being dragged), which
        would otherwise be painted once per scene.
        """
        # Before any matrix is worked out: the camera puts its near and far
        # planes around the model, and a marker is cut to the size of the
        # model rather than of the part it marks -- so it reaches past the far
        # plane and is clipped away whole. Asked every frame because framing
        # the model resets the range, and a fit must not lose the section.
        marker_bounds = self.marker.bounds()
        if marker_bounds is not None:
            self.camera.cover(marker_bounds)
        for layer in (*self.overlays.values(), self.section_outline):
            layer_bounds = layer.bounds()
            if layer_bounds is not None:
                self.camera.cover(layer_bounds)
        if self._recut:
            self._cut_again()
        GL.glViewport(0, 0, width, height)
        if clear:
            GL.glClearColor(*BACKGROUND, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self.ready:
            return
        self._sync()
        if self._n_indices == 0 and self._n_line_indices == 0 \
                and self._n_point_indices == 0:
            # No model, but the triad still says which way the view is
            # turned, a band dragged over an empty view still shows, and a
            # section whose parts the deck has not is still worth looking at.
            empty_view = self._view_matrix()
            empty_projection = self.camera.projection_matrix(width, height)
            self.marker.draw(empty_view, empty_projection, self._origin)
            for layer in self.overlays.values():
                layer.draw(empty_view, empty_projection, self._origin)
            if decorations:
                self.axes.draw(self.camera, width, height, scale)
                self.legend.draw(width, height, scale)
                self.band.draw(width, height)
            return
        GL.glEnable(GL.GL_DEPTH_TEST)

        # Worked out once for the frame: the edge pass draws through the same
        # vertex shader and wants the very same two matrices, and asking the
        # camera twice is how the lines end up on a view a frame behind if
        # anything ever moves the camera between the passes.
        view = self._view_matrix()
        projection = self.camera.projection_matrix(width, height)

        if self._model_drawn():
            with self._clipped((self._program, self._uniforms),
                               (self._edge_program, self._edge_uniforms),
                               (self._line_program, self._line_uniforms),
                               (self._point_program, self._point_uniforms)):
                self._draw_model(view, projection)
        self._draw_section(view, projection)
        if self._model_drawn():
            with self._clipped((self._program, self._uniforms)):
                self._draw_ghosts()
        self.section_outline.draw(view, projection, self._origin)
        self.marker.draw(view, projection, self._origin)
        for layer in self.overlays.values():
            layer.draw(view, projection, self._origin)

        # Last, and in its own corner of the viewport: it must sit on top of
        # the model rather than be buried by it. The band goes after even
        # that -- it is what the hand is doing right now.
        if decorations:
            self.axes.draw(self.camera, width, height, scale)
            self.legend.draw(width, height, scale)
            self.band.draw(width, height)

    def _draw_model(self, view: np.ndarray, projection: np.ndarray) -> None:
        """The model's solid passes: the surface, its mesh, beams, nodes."""
        GL.glUseProgram(self._program)
        self._uniforms.matrix("view", view)
        self._uniforms.matrix("projection", projection)
        self._uniforms.vec3("fillDirection", FILL_DIRECTION)
        self._uniforms.float("ambient", AMBIENT)
        self._uniforms.float("headlight", HEADLIGHT)
        self._uniforms.float("fill", FILL)
        self._bind_cell_buffers(self._uniforms)
        if self.show_edges:
            # Push the filled surface back by a depth unit or so, so that the
            # lines drawn over it win the depth test along their whole length
            # rather than dashing in and out of the facets they lie on.
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(EDGE_DEPTH_OFFSET, EDGE_DEPTH_OFFSET)
        self._uniforms.float("opaquePass", 1.0)
        if not self._wireframe:               # the wire view: edges, no faces
            self._draw_triangles()
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glUseProgram(0)

        # The element mesh belongs to the solid pass: it is drawn over the
        # facets it lies on, and a ghosted shell has none worth drawing.
        self._draw_edges(view, projection)
        # Beams and bare nodes are their own cells, not derived from the
        # surface -- drawn beside it rather than as part of it, in whatever
        # colour and visibility their own cell carries.
        self._draw_lines(view, projection)
        self._draw_points(view, projection)

    def _draw_section(self, view: np.ndarray, projection: np.ndarray) -> None:
        """A cross section's cut faces, solid: after the solid model, whose
        depth they are tested against, and before the ghosts blend over both."""
        if self._section_state is None:
            return
        self._cell_colour.bind(1)
        self._cell_flags.bind(2)
        self.section_layer.draw(view, projection,
                                edges=self.show_edges or self._wireframe,
                                faces=not self._wireframe,
                                lighting=(FILL_DIRECTION, AMBIENT, HEADLIGHT, FILL),
                                edge_colour=EDGE_COLOUR,
                                depth_offset=EDGE_DEPTH_OFFSET)

    def _bind_cell_buffers(self, uniforms: gl.Uniforms) -> None:
        self._tri_cell.bind(0)
        uniforms.int("triangleCell", 0)
        self._cell_colour.bind(1)
        uniforms.int("cellColour", 1)
        self._cell_flags.bind(2)
        uniforms.int("cellFlags", 2)

    def _draw_edges(self, view: np.ndarray, projection: np.ndarray) -> None:
        """The element mesh, as lines between the points it is meshed on."""
        if not ((self.show_edges or self._wireframe) and self._n_edge_indices):
            return
        GL.glUseProgram(self._edge_program)
        self._edge_uniforms.matrix("view", view)
        self._edge_uniforms.matrix("projection", projection)
        self._edge_uniforms.vec3("colour", EDGE_COLOUR)
        self._edge_uniforms.float("tinted", 1.0 if self._wireframe else 0.0)
        self._edge_cell.bind(3)
        self._edge_uniforms.int("edgeCell", 3)
        self._cell_colour.bind(1)
        self._edge_uniforms.int("cellColour", 1)
        self._cell_flags.bind(2)
        self._edge_uniforms.int("cellFlags", 2)
        self._array.bind()
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._edge_indices.handle)
        GL.glDrawElements(GL.GL_LINES, self._n_edge_indices,
                          GL.GL_UNSIGNED_INT, None)
        GL.glUseProgram(0)

    def _draw_lines(self, view: np.ndarray, projection: np.ndarray) -> None:
        """Beam elements, and discrete ones as springs, each in its own cell's
        colour."""
        if not self._n_line_indices:
            return
        GL.glUseProgram(self._line_program)
        self._line_uniforms.matrix("view", view)
        self._line_uniforms.matrix("projection", projection)
        self._line_cell.bind(3)
        self._line_uniforms.int("lineCell", 3)
        self._cell_spring.bind(4)
        self._line_uniforms.int("cellSpring", 4)
        self._line_uniforms.float("springSize", self._spring_size)
        self._cell_colour.bind(1)
        self._line_uniforms.int("cellColour", 1)
        self._cell_flags.bind(2)
        self._line_uniforms.int("cellFlags", 2)
        self._array.bind()
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._line_indices.handle)
        GL.glDrawElements(GL.GL_LINES, self._n_line_indices,
                          GL.GL_UNSIGNED_INT, None)
        GL.glUseProgram(0)

    def _draw_points(self, view: np.ndarray, projection: np.ndarray) -> None:
        """Bare nodes -- a d3plot with no drawable mesh, as dots of a fixed size."""
        if not self._n_point_indices:
            return
        GL.glUseProgram(self._point_program)
        self._point_uniforms.matrix("view", view)
        self._point_uniforms.matrix("projection", projection)
        # Sized in the vertex shader, which a core profile only honours with
        # this enabled -- without it every driver picks its own size and the
        # nodes come out a pixel across on one machine and five on another.
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        self._point_uniforms.float("pointSize", NODE_POINT_SIZE)
        self._point_cell.bind(3)
        self._point_uniforms.int("vertCell", 3)
        self._cell_colour.bind(1)
        self._point_uniforms.int("cellColour", 1)
        self._cell_flags.bind(2)
        self._point_uniforms.int("cellFlags", 2)
        self._array.bind()
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._point_indices.handle)
        GL.glDrawElements(GL.GL_POINTS, self._n_point_indices,
                          GL.GL_UNSIGNED_INT, None)
        GL.glDisable(GL.GL_PROGRAM_POINT_SIZE)
        GL.glUseProgram(0)

    def _draw_ghosts(self) -> None:
        """The faded shell, after everything solid and through the depth it left.

        Second because a translucent surface has to be composited over what is
        behind it, and **with the depth buffer read but not written**: a shell
        is a hundred facets deep from any angle, and letting them write depth
        would have the nearest one hide the ninety-nine behind it -- which for
        eight per cent opacity is the difference between a body and a smear.

        Not sorted back to front, which is the other half of what proper
        transparency needs. At this opacity the order of two facets changes the
        result by less than a value step, and sorting a million triangles a
        frame to find that out is not a trade worth making.
        """
        if not self._any_ghost:
            return
        gl.blend_over()
        GL.glDepthMask(GL.GL_FALSE)
        # Or equal: a translucent skin lies on the solid face under it, and
        # the two are the very same triangles (see `.surface`) -- at exactly
        # the depth the solid pass left, which "less" would turn away whole.
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glUseProgram(self._program)
        self._uniforms.float("opaquePass", 0.0)
        # The parts with shells last: a skin blends over the solid face it
        # lies on, and with both translucent the skin is what is seen on top.
        split = min(3 * self.surface.shelled_tris, self._n_indices)
        self._draw_triangles(split, self._n_indices)
        self._draw_triangles(0, split)
        GL.glUseProgram(0)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

    def _draw_triangles(self, start: int = 0, stop: int | None = None) -> None:
        """The surface's triangles, or the indices ``start:stop`` of them (whole
        triangles) -- drawn through the surface program, which is told where
        the run starts so its primitive ids still find their cells."""
        stop = self._n_indices if stop is None else stop
        if stop <= start:
            return
        self._array.bind()
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._indices.handle)
        if start == 0 and stop == self._n_indices:
            GL.glDrawElements(GL.GL_TRIANGLES, self._n_indices, GL.GL_UNSIGNED_INT, None)
            return
        self._uniforms.int("primitiveBase", start // 3)
        GL.glDrawElements(GL.GL_TRIANGLES, stop - start, GL.GL_UNSIGNED_INT,
                          ctypes.c_void_p(4 * start))
        self._uniforms.int("primitiveBase", 0)

    # -- the id pass ------------------------------------------------------ #

    def _pick_target(self, width: int, height: int) -> None:
        """A framebuffer holding one unsigned integer per pixel."""
        if self._pick_size == (width, height) and self._pick_fbo:
            return
        self._delete_pick_target()
        self._pick_fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._pick_fbo)
        self._pick_colour = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._pick_colour)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_R32UI, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0,
                                     GL.GL_RENDERBUFFER, self._pick_colour)
        self._pick_depth = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._pick_depth)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24,
                                 width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT,
                                     GL.GL_RENDERBUFFER, self._pick_depth)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise gl.ShaderError(f"the pick framebuffer is incomplete ({status})")
        self._pick_size = (width, height)

    def _delete_pick_target(self) -> None:
        for name in (self._pick_colour, self._pick_depth):
            if name:
                GL.glDeleteRenderbuffers(1, [name])
        if self._pick_fbo:
            GL.glDeleteFramebuffers(1, [self._pick_fbo])
        self._pick_fbo = self._pick_colour = self._pick_depth = 0
        self._pick_size = (0, 0)
        self._pick_drawn = None

    def _pick_key(self, width: int, height: int):
        """Everything the id image depends on, cheap enough to ask every time.

        The camera by value and the rest by a counter: position, focal point,
        up and scale are twelve floats, while the flags are a byte per cell
        and the geometry is millions, so those say only *whether* they have
        changed (:attr:`_pick_epoch`) and not how.
        """
        camera = self.camera
        return (width, height, self._pick_epoch,
                camera.position.tobytes(), camera.focal_point.tobytes(),
                camera.view_up.tobytes(), float(camera.parallel_scale))

    def _draw_ids(self, width: int, height: int) -> None:
        """The id pass proper: every primitive writes where it starts, plus one.

        Cut as the picture is: what a cross section does not draw cannot be
        clicked, and with nothing of the model kept nothing of it can."""
        if not self._model_drawn():
            return
        with self._clipped((self._pick_program, self._pick_uniforms),
                           (self._pick_point_program, self._pick_point_uniforms),
                           (self._pick_line_program, self._pick_line_uniforms)):
            self._draw_id_passes(width, height)

    def _draw_id_passes(self, width: int, height: int) -> None:
        view = self._view_matrix()
        projection = self.camera.projection_matrix(width, height)
        n_tris = self._n_indices // 3
        n_lines = self._n_line_indices // 2
        self._cell_flags.bind(2)

        GL.glUseProgram(self._pick_program)
        self._pick_uniforms.matrix("view", view)
        self._pick_uniforms.matrix("projection", projection)
        self._pick_uniforms.int("cellFlags", 2)
        if self._n_indices and not self._wireframe:
            self._tri_cell.bind(0)
            self._pick_uniforms.int("primitiveCell", 0)
            self._pick_uniforms.int("idBase", 0)
            self._draw_triangles()
        if self._n_line_indices:
            GL.glUseProgram(self._pick_line_program)
            uniforms = self._pick_line_uniforms
            uniforms.matrix("view", view)
            uniforms.matrix("projection", projection)
            uniforms.int("cellFlags", 2)
            self._line_cell.bind(0)
            uniforms.int("primitiveCell", 0)
            uniforms.int("lineCell", 0)
            self._cell_spring.bind(4)
            uniforms.int("cellSpring", 4)
            uniforms.float("springSize", self._spring_size)
            uniforms.int("idBase", n_tris)
            self._array.bind()
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._line_indices.handle)
            GL.glDrawElements(GL.GL_LINES, self._n_line_indices,
                              GL.GL_UNSIGNED_INT, None)
        if self._n_point_indices:
            GL.glUseProgram(self._pick_point_program)
            uniforms = self._pick_point_uniforms
            uniforms.matrix("view", view)
            uniforms.matrix("projection", projection)
            uniforms.float("pointSize", PICK_POINT_SIZE)
            uniforms.int("cellFlags", 2)
            self._point_cell.bind(0)
            uniforms.int("primitiveCell", 0)
            uniforms.int("idBase", n_tris + n_lines)
            GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
            self._array.bind()
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._point_indices.handle)
            GL.glDrawElements(GL.GL_POINTS, self._n_point_indices,
                              GL.GL_UNSIGNED_INT, None)
            GL.glDisable(GL.GL_PROGRAM_POINT_SIZE)
        if self._wireframe and self._n_edge_indices:
            # The wire view's faces are their edges: what is clicked is the
            # edge under the cursor, after the bare nodes in the id space.
            GL.glUseProgram(self._pick_program)
            self._edge_cell.bind(0)
            self._pick_uniforms.int("primitiveCell", 0)
            self._pick_uniforms.int("idBase", n_tris + n_lines + self._n_point_indices)
            self._array.bind()
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._edge_indices.handle)
            GL.glDrawElements(GL.GL_LINES, self._n_edge_indices,
                              GL.GL_UNSIGNED_INT, None)
        GL.glUseProgram(0)

    def triangle_ids(self, width: int, height: int, box=None) -> np.ndarray:
        """Which primitive is at each pixel of *box*, or ``-1`` for none.

        ``box`` is ``(x, y, w, h)`` in *window* coordinates -- y from the top,
        the way mouse events arrive -- and defaults to the whole viewport. The
        returned array is in the same orientation, top row first.

        One id space over the three things the scene draws: the triangles
        first (``0 .. n_tris``), then the beams, then the bare nodes, each in
        the order the surface holds them -- and in the wire view
        (:attr:`wireframe`), which draws no triangles, the element edges
        after those. A beam and a node cloud are
        pickable the same as a face is, which a d3plot of nothing but nodes
        needs to be worked with at all.

        This is the whole of picking's machinery. The GPU has already worked
        out what is in front; asking it costs one pass and a read of the
        pixels that were asked about, and it answers a rubber band over a
        million elements in the same breath as a single click.

        **The pass is skipped when nothing it depends on has moved.** The id
        image covers the whole window, not the box that was asked for, so the
        one already in the framebuffer answers every later question about the
        same camera and the same flags. That is what makes hover affordable:
        the pointer crossing a body model fires a motion event every few
        milliseconds, and without this each one redrew every triangle in it
        to read forty-nine pixels.
        """
        self._sync()
        if not (self.ready and self.picking) or (
                self._n_indices == 0 and self._n_line_indices == 0
                and self._n_point_indices == 0):
            return np.full((0, 0), -1, np.int64)
        previous = GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)
        self._pick_target(width, height)      # clears _pick_drawn on a resize
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._pick_fbo)
        key = self._pick_key(width, height)
        if key != self._pick_drawn:
            GL.glViewport(0, 0, width, height)
            GL.glClearBufferuiv(GL.GL_COLOR, 0, np.zeros(4, np.uint32))
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
            GL.glEnable(GL.GL_DEPTH_TEST)
            self._draw_ids(width, height)
            self._pick_drawn = key

        x, y, w, h = box if box is not None else (0, 0, width, height)
        x, w = max(0, int(x)), max(1, int(w))
        y, h = max(0, int(y)), max(1, int(h))
        w, h = min(w, width - x), min(h, height - y)
        if w <= 0 or h <= 0:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(previous))
            return np.full((0, 0), -1, np.int64)
        # GL counts rows from the bottom; the box came in counting from the top.
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        raw = GL.glReadPixels(x, height - (y + h), w, h,
                              GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(previous))
        ids = np.frombuffer(raw, np.uint32).reshape(h, w)[::-1]
        return ids.astype(np.int64) - 1
