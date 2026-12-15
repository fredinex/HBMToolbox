"""A hexahedral mesher for free-form closed bodies: overlay grid and a pillow layer.

For a body one has as a surface (a closed set of triangles) and wants in hexahedra, as
opposed to :mod:`.blockmesh`'s bodies one can describe, and :mod:`.tetmesh`'s tets.

The method, one vectorised step after the other:

1. A regular grid of spacing ``size`` is laid over the body (its axes and origin can be
   chosen). A grid node is inside when an odd number of surface triangles lie between it and
   infinity along the grid's x axis; its distance to the surface is looked up where it is
   small. A cell is kept when all eight corners are inside and at least ``margin * size``
   from the surface.
2. The kept cells are repaired until their boundary is a manifold quad surface: no two cells
   meet only at an edge or a vertex (cells are added where the body is there to hold them,
   else the lesser one is removed), no cell hangs on by one face, enclosed voids are filled,
   and the largest connected piece is kept.
3. The pillow layer: every node of the boundary is put on the surface (the closest point; along
   the smoothed normal where the closest point is on the wrong side, a thin wall's other face),
   and one hexahedron per boundary quad joins the quad to its copy.
4. The nodes are smoothed: surface nodes slide on the surface, inner nodes go towards the
   mean of their neighbours, and nodes of poor elements are searched for a better place. A
   move is taken only when the smallest scaled Jacobian of the elements it touches does not
   fall, so an inverted element is untangled and a sound mesh is never spoiled.

The result is a :class:`~.blockmesh.SolidMesh` (LS-DYNA node order, positive volumes) with a
:class:`GridReport`; :meth:`GridMesh.apply` writes it into a deck as :func:`.blockmesh.add_mesh`
does. :func:`compute_fill` / :func:`fill_hull` take the closed shell parts of a deck as the
surface, as :mod:`.tetmesh` does.

5. Where pillow elements fold or crowd together (a thin lobe, a sharp border), outer nodes that
   lie closer than ``0.4`` sizes are merged (``wedges``): the hexahedra there become pentahedra
   (two opposite outer edges merged: LS-DYNA's ``N1 N2 N3 N4 N5 N5 N6 N6``). A merged edge
   makes the next element along it a pentahedron too, so only runs of merged edges that close
   on themselves are kept: where a run ends, an element with one merged edge would be left,
   which only pyramids or tetrahedra fill. The mesh is hexahedra and pentahedra only. The
   merge is made between smoothing stages and only where an element is below the target.

Limits. Sharp convex edges and thin rims are not followed: the outer faces cut across them, so
a box askew to the grid, a lens or a knife edge comes out with the rim short by about an
element (the volume then is short and the surface deviation up to an element; the report says
so and ``ok`` is false when the volume is off by more than 5 % or 2 % of the faces are more than
half an element from the surface: use a smaller size). Walls thinner than about
``2 * (margin + 0.5) * size`` get no core cells and the body fails to mesh; walls a few elements
thick are fine. The merges of ``wedges`` repair crowding nodes; they do not put elements into a
rim that no core cell reaches. Where elements fold depends on where the grid's nodes fall at a
sharp border or a notch of the surface, not on how fine the grid is: when some stay poor, the
body is meshed again on the grid shifted by half a cell (``retry``) and the best mesh kept. If
none is sound, the report counts the elements that are not positive (``ok`` is then false).

Examples
--------
>>> import numpy as np
>>> from HBMToolbox.Tools.gridmesh import compute_body
>>> # an octahedron of radius 10 (8 triangles) in elements of 2
>>> p = np.array([[10, 0, 0], [-10, 0, 0], [0, 10, 0], [0, -10, 0], [0, 0, 10], [0, 0, -10.]])
>>> t = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
>>> result = compute_body(p, t, 2.0)
>>> result.report.min_jacobian > 0
True
>>> result.ok  # at this size the mesh cuts too much volume off the sharp tips
False
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ._newmesh import InsertReport
from .blockmesh import SolidMesh, _volumes, add_mesh
from .closest_point import SurfaceLocator
from .tetmesh._clock import over, phase, reporting

logger = logging.getLogger(__name__)

__all__ = ["GridMesh", "GridMeshError", "GridReport", "compute_body", "compute_fill",
           "fill_hull", "suggest_size", "thickness"]

#: Scaled Jacobian the smoothing works towards (and the report counts the cells below).
TARGET_JACOBIAN = 0.3
#: In the smoothing an element with an edge shorter than this many sizes counts as worse.
FLOOR = 0.25
#: The mesh is not ok when its volume is off by more than this fraction, or 2 % of the faces
#: have their centre more than this many sizes from the surface: the size is too coarse.
MAX_VOLUME_ERROR = 0.05
MAX_DEVIATION = 0.5
#: Cells added to make a manifold must have corners at least this fraction of ``margin`` deep.
_ADD_DEPTH = 0.5
#: Grid lines of the inside test are shifted by this (cell fractions, per axis), so that no
#: line runs through a surface vertex or edge that lies on a grid plane.
_JITTER = (1.3e-6, 2.9e-6)
#: A node at an edge goes along its normal when that is at most this much farther than the
#: closest point.
_RAY_REACH = 2.0
#: A surface node slides at most this many sizes from where the smoothing found it.
_SLIDE = 1.5
#: Evening out the outer quads lets no cell fall below this scaled Jacobian.
_KEEP_JACOBIAN = 0.4
#: ... and no quad's centre gets farther off the surface than it was, or than this many sizes.
_OFF = 0.05
#: ... and a node whose closest point is on the wrong side may go this many sizes farther.
_WRONG_REACH = 1.5
#: Elements below this scaled Jacobian make the body be meshed again on a shifted grid.
_RETRY_BELOW = 0.2
#: Body the grid's core cells miss by more than this many sizes makes the cells there split.
_THIN_GAP = 1.5
#: ... and the core's depth goes from the cells' to the finer cells' over this many sizes.
_BLEND = 2.0
#: ... and the cells this many cells round them are split too.
_THIN_ROUND = 2
#: Sweeps evening out the pillow's normals where cells were split.
_NORMAL_SMOOTH = 3
#: Most nodes of the grid a third of the size (about 60 bytes each while it is looked at).
_MAX_FINE_NODES = 3e7
#: Split cells are given up after the first smoothing stage when more than this fraction of
#: the elements is still not positive: they would not untangle, only take long.
_GIVE_UP_FOLDED = 0.005
#: Sizes :func:`suggest_size` rounds to (times a power of ten).
_NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)

_CORNERS = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                     (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
#: Faces of a hexahedron, wound outward, per direction (-x, +x, -y, +y, -z, +z).
_FACES = np.array([(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2),
                   (0, 3, 2, 1), (4, 5, 6, 7)])
_DIRECTIONS = np.array([(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)])
#: Corner, and the three neighbours its scaled Jacobian is made of.
_AT = np.arange(8)
_NB = np.array([(1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2),
                (6, 4, 3)])


class GridMeshError(ValueError):
    """The surface is not a closed body, or no cell of the grid lies inside it."""


class _EmptyGrid(GridMeshError):
    """This grid position leaves no usable core for a pillow layer."""


@dataclass
class GridReport:
    """What the meshing found, in model units. ``ok``: the mesh passes
    :meth:`.blockmesh.SolidMesh.check`, so :func:`.blockmesh.add_mesh` takes it, and it follows
    the body (volume within :data:`MAX_VOLUME_ERROR`, faces within :data:`MAX_DEVIATION`
    sizes of the surface but for 2 %). ``cells`` count hexahedra, pentahedra and pyramids
    together; ``min_jacobian`` is the smallest scaled Jacobian of all of them (a pyramid's at
    its base corners, 1 for a regular one), of the hexahedra and pentahedra alone in
    ``min_jacobian_hexahedra`` / ``min_jacobian_pentahedra`` (as :mod:`.blockmesh` and
    :class:`~.quality.MeshQuality` measure them)."""

    size: float
    cells: int
    core_cells: int
    pillow_cells: int
    nodes: int
    min_jacobian: float
    median_jacobian: float
    cells_below_target: int
    negative_cells: int
    volume: float
    surface_volume: float
    max_deviation: float
    mean_deviation: float
    hexahedra: int = 0
    pentahedra: int = 0
    pyramids: int = 0
    min_jacobian_hexahedra: float = 1.0
    min_jacobian_pentahedra: float = 1.0
    #: Grid cells split into 27 where the body is too thin (``thin``).
    refined_cells: int = 0
    repairs: list[str] = field(default_factory=list)
    #: what each region of a mesh by regions became
    parts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    ok: bool = True
    sweep_layers: int = 0
    regions: int = 0

    @property
    def volume_error(self) -> float:
        """Volume of the mesh against the surface's, as a fraction (negative: short)."""
        return self.volume / self.surface_volume - 1.0 if self.surface_volume else 0.0

    def text(self) -> str:
        layout = (f"{self.regions} regions" if self.regions else
                  f"{self.sweep_layers} sweep layers" if self.sweep_layers
                  else f"{self.core_cells} core, {self.pillow_cells} pillow quads")
        lines = [
            f"{self.cells} elements: {self.hexahedra} hexahedra, {self.pentahedra} pentahedra"
            + (f", {self.pyramids} pyramids" if self.pyramids else "")
            + f" ({layout}), "
            f"{self.nodes} nodes, size {self.size:g}, {self.seconds:.1f} s",
            f"scaled Jacobian: smallest {self.min_jacobian:.2f} (hexahedra "
            f"{self.min_jacobian_hexahedra:.2f}, pentahedra {self.min_jacobian_pentahedra:.2f}), "
            f"median {self.median_jacobian:.2f}; {self.cells_below_target} below "
            f"{TARGET_JACOBIAN}, {self.negative_cells} not positive",
            f"volume {self.volume:.6g} against the surface's {self.surface_volume:.6g} "
            f"({self.volume_error * 100:+.2f} %)",
            f"surface: faces' centres off by {self.mean_deviation:.3g} on average, "
            f"{self.max_deviation:.3g} at most ({self.max_deviation / self.size:.2f} sizes)"]
        lines += self.parts
        lines += [f"repaired: {r}" for r in self.repairs]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass
class GridMesh:
    """A meshed body: the solids and what is to be known of them (``hull_parts`` and
    ``include`` when it was made from a deck)."""

    mesh: SolidMesh
    report: GridReport
    hull_parts: tuple[int, ...] | None = None
    include: object = None

    @property
    def ok(self) -> bool:
        return self.report.ok

    def text(self) -> str:
        return self.report.text()

    def scaled_jacobians(self) -> np.ndarray:
        """Each element's scaled Jacobian, as the report counts them: its worst corner, 1 for
        a cube and a prism on an equilateral triangle."""
        cells = np.asarray(self.mesh.cells)
        return _quality(np.asarray(self.mesh.points)[cells], _kinds(cells))

    def apply(self, deck, part: int | None = None, *, material: int | None = None,
              title: str | None = None, elform: int = 1, include=None,
              accept_quality: bool = False, ids_from=None) -> InsertReport:
        """Write the solids into ``deck`` (:func:`.blockmesh.add_mesh`; ``ids_from`` where the
        new ids begin); the deck as it was when that refuses. A mesh that fails its check is not
        taken even with ``accept_quality``; that only waives the target of {0} for the
        smallest scaled Jacobian."""
        if not self.report.ok:
            raise GridMeshError("the mesh does not pass its check:\n" + self.report.text())
        if not accept_quality and self.report.min_jacobian < TARGET_JACOBIAN:
            raise GridMeshError(f"the smallest scaled Jacobian is {self.report.min_jacobian:.2f}"
                                f", below {TARGET_JACOBIAN}: accept_quality=True takes it\n"
                                + self.report.text())
        return add_mesh(deck, self.mesh, part, material=material, title=title, elform=elform,
                        include=include if include is not None else self.include,
                        ids_from=ids_from)


GridMesh.apply.__doc__ = GridMesh.apply.__doc__.format(TARGET_JACOBIAN)


# ------------------------------------------------------------------------------------------
# entry points
# ------------------------------------------------------------------------------------------

def compute_body(points, triangles, size: float, *, inside=None, frame="principal", origin=None,
                 margin: float = 0.3, smooth: int = 60, wedges: bool = True, shape: int = 10,
                 thin: bool = True, retry: bool = True, sweep_ends=None, cuts=None,
                 methods=None,
                 max_seconds: float | None = None, progress=None,
                 backend: str | None = None) -> GridMesh:
    """Mesh the closed triangle surface ``points`` ``(n, 3)``, ``triangles`` ``(m, 3)`` in
    hexahedra of edge length about ``size``; change nothing else.

    Parameters
    ----------
    cuts : sequence of (point, normal), optional
        Mesh the body by regions: the planes cut it at the section loop round ``point``
        (each into two closed regions). A region between two cuts is swept, one at the end
        of the body is meshed on the overlay grid; the nodes on a cut are shared. See
        :func:`._regions.mesh_regions`.
    methods : dict, optional
        With ``cuts``: ``{region: "sweep" | "overlay"}`` to choose for regions (numbered
        from 1 in the order the cuts leave them).
    sweep_ends : pair of sequences of int, optional
        Zero-based triangle rows of the two complete planar end caps of a closed,
        unbranched body. Sweep a quadrilateral O-grid along the body between them.
        Element size controls both the section spacing and the cross-section mesh.
        Grid placement, smoothing and backend options apply to the overlay method.
    inside : callable, optional
        ``inside(points)`` for ``(k, 3)`` points in model coordinates (whatever the grid's
        ``frame``): bool (true inside) or a signed distance (negative inside), instead of
        counting the surface's crossings. The surface is still what the pillow layer is put
        on.
    frame : "principal", (3,) array, (3, 3) array or None
        The grid's axes. ``"principal"`` (default): the surface's principal axes, so a long
        body (a muscle) is meshed along its length; a body without preferred axes keeps the
        model's. A direction ``(3,)``: one grid axis along it (a fibre direction), the other
        two the principal axes of the cross-section. Three rows: the axes themselves, in
        model coordinates. None: the model's axes.
    origin : (3,) array, optional
        A grid node, in model coordinates. Default: the grid is centred on the body's box
        with the outermost nodes about ``margin + 0.5`` sizes inside it.
    margin : float
        Core cells have all corners at least ``margin * size`` inside the surface, which is
        the least thickness of the pillow layer. A thin pillow reaches thin and sharp parts
        better; below about 0.2 its elements get flat.
    smooth : int
        Sweeps of smoothing at most.
    wedges : bool
        Where pillow elements fold because the body is thin or has a sharp edge (the outer
        nodes crowd together), merge those nodes where whole rings of them can be merged: the
        hexahedra there become pentahedra (never pyramids). Default on.
    shape : int
        Maximum sweeps to even out corner angles and edge lengths of the outer quads
        after smoothing the cells (0 disables this step). Each move preserves a local
        scaled Jacobian of at least 0.4, or the previous minimum if already lower.
    thin : bool
        Where the body is too thin for cells of ``size`` (a tendon, a thin end: body more
        than 1.5 sizes from the core cells, that cells of a third of the size reach), split
        the grid cells there into 27 of a third of the size, with transitions of hexahedra
        only to the cells round them: the size is kept where it fits and made smaller where
        it does not. Where the split cells give folded elements (still more than 0.5 % after
        the first smoothing stage, or any at the end), the body is meshed in whole cells.
        Default on.
    retry : bool
        When elements stay poor (scaled Jacobian below 0.2), mesh the body again with the
        grid shifted by half a cell along one axis, then the next, and keep the best mesh:
        where an element folds depends on where the grid's nodes fall at a sharp border or a
        notch of the surface. So too when the cells split for thin parts (``thin``) folded
        and were given up, or when the volume is off by more than 5 %: on another grid they
        may not. Not with ``origin`` given. Default on.
    max_seconds : float, optional
        Time for the smoothing; the mesh at that point is returned.
    progress : callable, optional
        ``progress(text)`` is told what is being done, many times a second. What it raises
        ends the meshing (and comes out of this function): a way to cancel it.
    backend : {None, "python", "rust", "rust:strict"}
        The implementation of the smoothing (the sweeps and the shaping of the outer quads,
        where nearly all the time goes). ``None`` and ``"rust"``: the compiled one when the
        extension has it, else Python; ``"python"``: the Python one (the reference);
        ``"rust:strict"``: the compiled one or an error. Short of ``"rust:strict"`` a fault in
        the compiled code is logged and the step is done again in Python. The two follow the
        same algorithm and acceptance rules but do not give bit-identical meshes.

    Raises
    ------
    GridMeshError
        The surface is not closed (the edges that are not shared by two triangles are
        named), or no cell fits in the body at this size.
    """
    engine = _Engine(backend) if sweep_ends is None else None
    with reporting(progress):
        cuts = tuple(cuts) if cuts is not None else ()
        if cuts:
            from ._regions import mesh_regions

            if sweep_ends is not None:
                raise GridMeshError("give either sweep_ends or cuts")
            return mesh_regions(points, triangles, size, cuts, methods, smooth=smooth,
                                shape=shape, max_seconds=max_seconds, engine=engine)
        if methods:
            raise GridMeshError("region methods need cuts")
        return _body(points, triangles, size, inside, frame, origin, margin, smooth, wedges,
                     shape, thin, retry, max_seconds, engine, sweep_ends)


def _body(points, triangles, size, inside, frame, origin, margin, smooth, wedges, shape, thin,
          retry, max_seconds, engine=None, sweep_ends=None) -> GridMesh:
    t0 = time.perf_counter()
    size = float(size)
    if not np.isfinite(size) or size <= 0:
        raise GridMeshError("the size is to be positive and finite")
    points, triangles = _closed_surface(points, triangles)
    if sweep_ends is not None:
        return _sweep(points, triangles, size, sweep_ends, t0)
    rot = _frame(points, triangles, frame)
    p = points @ rot.T
    surface = float(_signed_volume(p, triangles))
    lattice = _Lattice(p, triangles, size, margin, origin @ rot.T if origin is not None else None,
                       rot)
    args = (p, triangles, inside, thin, wedges, smooth, shape, max_seconds, t0, engine)
    best = _attempt(lattice, *args)
    if retry and origin is None and not _done(best, surface):
        tried = 1
        for shift in np.eye(3) * 0.5:
            if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
                best[4].append("no other grid position tried: the time is up")
                break
            phase(f"Meshing again on a shifted grid ({tried + 1} of 4)")
            moved = _Lattice(p, triangles, size, margin, lattice.origin + shift * size, rot)
            tried += 1
            try:
                other = _attempt(moved, *args)
            except _EmptyGrid:
                continue
            if _score(other, surface) > _score(best, surface):
                why = ("elements were poor" if _rank(best[0])[1] < 0 else
                       "the volume was off" if _off(best, surface) else
                       "the cells split for thin parts folded")
                best = other
                best[4].append(f"the grid shifted by half a cell ({'xyz'[int(shift.argmax())]}"
                               f" in the grid's axes): {why} where it was")
            if _done(best, surface):
                break
        if _rank(best[0])[1] < 0:
            best[4].append(f"{tried} grid positions tried; elements stay poor in the best")
        elif _off(best, surface):
            best[4].append(f"{tried} grid positions tried; the volume is off in each")
        elif best[6] < 0:
            best[4].append(f"{tried} grid positions tried; the cells split for thin parts "
                           "folded in each")
    smoother, layers, pillow, n_core, notes, warn, refined = best
    quads = layers.outer
    if (smoother.kind != _HEX).any():
        notes.append(f"{int((smoother.kind == _WEDGE).sum())} pentahedra and "
                     f"{int((smoother.kind == _PYR).sum())} pyramids where the body is thin or "
                     "sharp (outer nodes merged)")
    q = smoother.points @ rot
    mesh = SolidMesh(q, smoother.cells)
    report = _report(mesh, smoother, pillow, quads, n_core, surface, size, notes, warn,
                     time.perf_counter() - t0)
    report.refined_cells = max(refined, 0)
    return GridMesh(mesh, report)


def _end_pair(ends):
    try:
        start, end = ends
    except (TypeError, ValueError):
        raise GridMeshError("select a start cap and an end cap for the sweep") from None
    caps = []
    for faces in (start, end):
        ids = np.atleast_1d(faces)
        if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu":
            raise GridMeshError("each sweep end needs one or more integer face IDs")
        caps.append(np.unique(ids))
    if np.intersect1d(*caps).size:
        raise GridMeshError("the two sweep end selections overlap")
    return caps


def _sweep(points, triangles, size, ends, t0, interface=False, fixed=None):
    from ._sweep_ogrid import loft
    from ._sweep_sections import sections

    start, end = _end_pair(ends)
    if any(ids.min() < 0 or ids.max() >= len(triangles) for ids in (start, end)):
        raise GridMeshError("a sweep end triangle is outside the surface triangle array")
    phase("Finding cross-sections between the sweep ends")
    # Work in body-local coordinates for small sections far from the origin.
    offset = points[triangles[0, 0]]
    local = points - offset
    contours = sections(local, triangles, start, end, size)
    phase("Building the swept hexahedra")
    fixed_in = {k: (np.asarray(nodes, float), layout) for k, (nodes, layout)
                in (fixed or {}).items()}
    fixed = {k: (nodes - offset, layout) for k, (nodes, layout) in fixed_in.items()}
    mesh = loft(contours, size, interface=interface, ends=fixed)
    phase("Checking the swept mesh")
    locator = SurfaceLocator(local, triangles)
    deviation = _distances(locator, mesh.points[mesh.skin()].mean(axis=1))
    mesh.points += offset
    mesh.sweep.frames = [(c + offset, n, a) for c, n, a in mesh.sweep.frames]
    for k, (nodes, _layout) in fixed.items():
        # the nodes taken over, bit for bit (not moved there and back by the offset)
        section = mesh.sweep.section(mesh.points, k)
        nearest = np.linalg.norm(section[:, None] - nodes[None] - offset, axis=2).argmin(axis=1)
        section[:] = fixed_in[k][0][nearest]
    cells = mesh.cells
    kind = np.full(len(cells), _HEX)
    sj = _quality(mesh.points[cells], kind)
    report = _mesh_report(mesh, sj, kind, _volumes(mesh.points, cells), deviation, size, 0, 0,
                          _signed_volume(local, triangles), size, [], [], 0.0,
                          sweep_layers=len(contours) - 1)
    report.seconds = time.perf_counter() - t0
    return GridMesh(mesh, report)


def _score(attempt, surface):
    """Which of two :func:`_attempt` results is better: fewer elements not positive, then
    the volume within :data:`MAX_VOLUME_ERROR`, then cells split for thin parts that were
    kept, then :func:`_rank`."""
    rank = _rank(attempt[0])
    return (rank[0], not _off(attempt, surface), attempt[6] >= 0, *rank[1:])


def _done(attempt, surface) -> bool:
    """Nothing to retry for: no poor element, the volume within :data:`MAX_VOLUME_ERROR`,
    and no split cells given up."""
    return (_rank(attempt[0])[1] == 0 and not _off(attempt, surface)
            and attempt[6] >= 0)


def _off(attempt, surface) -> bool:
    """Whether the mesh's volume is off the surface's by more than
    :data:`MAX_VOLUME_ERROR` -- the test the report's ``ok`` makes."""
    smoother = attempt[0]
    volume = float(_volumes(smoother.points, smoother.cells).sum())
    return bool(surface) and abs(volume / surface - 1.0) > MAX_VOLUME_ERROR


def _rank(smoother: _Smoother):
    """Which mesh is better: fewer elements not positive, then fewer poor (below
    :data:`_RETRY_BELOW`), then the higher smallest scaled Jacobian."""
    sj = smoother.cell_jacobians()
    return (-int((sj <= 0).sum()), -int((sj < _RETRY_BELOW).sum()), float(sj.min()))


def _attempt(lattice: _Lattice, p, triangles, inside, thin, wedges, smooth, shape, max_seconds,
             t0, engine=None):
    """The body meshed on ``lattice``: ``(smoother, layers, pillow, core cells, notes,
    warnings, cells split)``; -1 cells split: they were, but folded elements, so the mesh
    is of whole cells."""
    notes: list[str] = []
    warn: list[str] = []
    phase("Placing the grid in the body")
    occ = lattice.cells(inside, notes, warn)
    core = _core(lattice, occ, notes)
    pillow = _Pillow(lattice, p, triangles)
    region = _thin_region(lattice, core, inside, notes) if thin else None
    found = _refined_core(lattice, core, region, inside, notes) if region is not None else None
    phase("Smoothing the elements")
    if found is not None:
        layers = pillow.build_mesh(*found[:3])
        n_core = int(pillow.core_cells)
        done = _smoothed(layers, pillow.locator, wedges, smooth, shape, max_seconds, t0,
                         give_up=True, engine=engine)
        smoother, layers = done if done is not None else (None, layers)
        if smoother is None:
            notes.append("cells split where the body is too thin stayed folded in the first "
                         "smoothing stage: the cells kept whole")
            refined = -1
            t0 = time.perf_counter()
        elif _rank(smoother)[0] == 0:
            notes.append(f"{found[3]} grid cell(s) split into 27 where the body is too thin for "
                         "the size, with transitions of hexahedra")
            return smoother, layers, pillow, n_core, notes, warn, found[3]
        else:
            notes.append("cells split where the body is too thin gave folded elements: the "
                         "cells kept whole")
            refined = -1
            t0 = time.perf_counter()             # the time limit holds for this smoothing too
    else:
        refined = 0
    layers = pillow.build(core)
    n_core = int(pillow.core_cells)
    smoother, layers = _smoothed(layers, pillow.locator, wedges, smooth, shape, max_seconds, t0,
                                 engine=engine)
    return smoother, layers, pillow, n_core, notes, warn, refined


#: Overlay region at a cut: the core column's bottom over the cut's plane, in sizes, and the
#: grid size against the cut's core cells, tried in turn until no element is poor.
#: Also: the layers the core keeps to the cut's column, and the layers over which it may
#: then widen by a cell each.
_CUT_TRIES = ((0.3, 0.95, 4, 6), (0.3, 0.95, 5, 8), (0.4, 0.95, 4, 6), (0.2, 0.95, 4, 6),
              (0.4, 0.95, 5, 8), (0.5, 0.9, 4, 6), (0.3, 0.95, 2, 6), (0.3, 0.95, 1, 6))
#: How far a surface node of a region at a cut may slide, in sizes: further than elsewhere,
#: as the body may widen fast over the cut while the core keeps to its column.
_CUT_SLIDE = 3.0
#: Grids tried in a row without a better mesh, after which a region at a cut is left with
#: the best so far: a body none of the grids suits is not helped by the next.
_STALE_TRIES = 8


def _region_overlay(points, triangles, size, cut, normal_in, smooth, shape, max_seconds, t0,
                    engine=None):
    """The closed hull ``points``, ``triangles`` (wound outward, with the cut's cap) meshed
    on the overlay grid so that its nodes on the cut's plane are ``cut.points`` (a section
    laid out by :func:`._sweep_ogrid.interface`), bit for bit: ``(SolidMesh, kinds, notes)``.

    The grid's axes are the cut's core directions and ``normal_in`` (into the region); the
    core cells over the cut are its ``nx`` by ``ny`` core, kept a column for a few layers
    and widening by a cell per layer after that. The pillow nodes
    of the column's bottom face and of its first side layer fall on the cut's core and ring:
    they are put there and stay. Grid positions from :data:`_CUT_TRIES` are tried, each also
    on a region squared to the cut's core (:func:`_squaring`) when its cells are oblong or
    slanted, until no element is below :data:`TARGET_JACOBIAN`; the best is kept (and the
    search ends after :data:`_STALE_TRIES` grids in a row that do not better it). The column
    ends below the first layer in which its footprint leaves the body, as a body that leans or
    narrows behind the cut would have it."""
    best = None
    notes: list[str] = []
    tries = [(t, squared) for t in _CUT_TRIES for squared in (False, True)]
    stale = 0
    for n_try, ((gap, fit, column, grow), squared) in enumerate(tries):
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds and best:
            break
        if stale >= _STALE_TRIES:
            notes.append(f"stopped after {n_try} grids: none better in {stale}")
            break
        if n_try:
            phase(f"Meshing the region again on another grid ({n_try + 1} of {len(tries)})")
        try:
            got = _cut_attempt(points, triangles, size, cut, normal_in, gap, fit, column, grow,
                               smooth, shape, max_seconds, t0, engine, squared)
        except _EmptyGrid:
            continue
        if got is None:
            continue
        mesh, kind, sj = got
        rank = (-int((sj <= 0).sum()), -int((sj < TARGET_JACOBIAN).sum()), float(sj.min()))
        if best is None or rank > best[0]:
            best = (rank, mesh, kind, n_try)
            stale = 0
        else:
            stale += 1
        if rank[1] == 0:
            break
    if best is None:
        raise GridMeshError("the region at a cut could not be meshed on the overlay grid: "
                            "the body is too thin there for the size")
    if best[3]:
        notes.append(f"{best[3] + 1} grids tried at a cut")
    return best[1], best[2], notes


def _cut_attempt(points, triangles, size, cut, normal_in, gap, fit, column, grow, smooth,
                 shape, max_seconds, t0, engine, squared=False):
    from scipy import ndimage

    from ._sweep_ogrid import _topology

    nx, ny, r = cut.nx, cut.ny, cut.radial
    axis = cut.axis / np.linalg.norm(cut.axis)
    e3 = normal_in / np.linalg.norm(normal_in)
    rot = np.stack([axis, np.cross(e3, axis), e3])
    flip = float(np.dot(normal_in, cut.normal)) < 0          # the cut's j runs along -y
    p = points @ rot.T
    x = cut.points @ rot.T
    core = x[:(nx + 1) * (ny + 1)].reshape(nx + 1, ny + 1, 3)
    # ``squared``: a core of oblong or slanted cells is made one of squares by a linear map
    # of the region (across the cut only); the grid is laid there, and the mesh taken back
    square = _squaring(core) if squared else None
    if squared and square is None:
        return None                                         # square already: as unsquared
    if square is not None:
        real = (p, x)
        p, x = p @ square.T, x @ square.T
        core = x[:(nx + 1) * (ny + 1)].reshape(nx + 1, ny + 1, 3)
    wx = float(np.mean(core[-1, :, 0] - core[0, :, 0]))
    wy = float(np.mean(np.abs(core[:, -1, 1] - core[:, 0, 1])))
    h = min(size, fit * min(wx / nx, wy / ny))
    plane = float(x[:, 2].mean())
    origin = np.array([core[..., 0].mean() - nx * h / 2, core[..., 1].mean() - ny * h / 2,
                       plane + gap * h])
    lat = _Lattice(p, triangles, h, 0.3, origin, rot)
    at = -lat.shift                                         # grid node at ``origin``
    phase("Placing the grid in the region")
    score = lat.cells(None, [], [])
    occ = score >= lat.margin
    i_cells = slice(at[0] + 1, at[0] + 1 + nx)              # padded cell indices
    j_cells = slice(at[1] + 1, at[1] + 1 + ny)
    k0 = at[2] + 1
    height = max(r, column)
    if k0 + height + 1 >= occ.shape[2]:
        return None
    # the column keeps to the body: it ends below the first layer in which a cell of its
    # footprint lies outside (a body that leans or narrows behind the cut), but holds the
    # ring's layers
    outside = (score[i_cells, j_cells, k0:k0 + height] < 0).any(axis=(0, 1))
    height = int(outside.argmax()) if outside.any() else height
    if height < max(r, 1):
        return None                                         # the cut's own layers leave the body
    frozen = np.zeros_like(occ)
    frozen[:, :, :k0 + height] = True
    occ[:, :, :k0 + height] = False
    occ[i_cells, j_cells, k0:k0 + height] = True
    foot = np.zeros(occ.shape[:2], dtype=bool)
    foot[i_cells, j_cells] = True
    for m in range(1, grow + 1):
        k = k0 + height - 1 + m
        if k >= occ.shape[2]:
            break
        allowed = ndimage.binary_dilation(foot, iterations=m)
        occ[:, :, k] &= allowed
        score[:, :, k] = np.where(allowed, score[:, :, k], -1.0)
    occ = _repair_fine(occ, score, frozen, lat.margin)
    if occ is None:
        return None
    pillow = _Pillow(lat, p, triangles)
    layers = pillow.build(occ)
    # grid node -> core node, as _Pillow.build numbers them
    sx, sy, sz = lat.shape
    cell = np.argwhere(occ) - 1
    lin = (cell[:, None, :] + _CORNERS[None]) @ np.array([sy * sz, sz, 1])
    used = np.zeros(sx * sy * sz, dtype=bool)
    used[lin.ravel()] = True
    newid = np.cumsum(used) - 1
    pil = np.full(len(layers.points), -1, dtype=np.int64)
    pil[layers.inner.ravel()] = layers.outer.ravel()

    def onto(ig, jg, k):
        jl = ny - jg if flip else jg
        lin_node = ((at[0] + ig) * sy + at[1] + jl) * sz + at[2] + k
        return pil[newid[lin_node]] if used[lin_node] else -1

    ids = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    rim, _ = _topology(nx, ny, r)
    target, source = [], []
    for ig in range(nx + 1):
        for jg in range(ny + 1):
            target.append(onto(ig, jg, 0))
            source.append(ids[ig, jg])
    for t in range(1, r + 1):
        for m, node in enumerate(rim):
            ig, jg = divmod(int(node), ny + 1)
            target.append(onto(ig, jg, t))
            source.append((nx + 1) * (ny + 1) + (t - 1) * len(rim) + m)
    target, source = np.asarray(target), np.asarray(source)
    if (target < 0).any() or len(np.unique(target)) != len(target):
        return None
    layers.points[target] = x[source]
    fixed = np.zeros(len(layers.points), dtype=bool)
    fixed[target] = True
    phase("Smoothing the elements of the region")
    smoother, layers = _smoothed(layers, pillow.locator, False, smooth, shape, max_seconds,
                                 t0, engine=engine, fixed=fixed, slide=_CUT_SLIDE)
    if square is not None:
        from .closest_point import SurfaceLocator

        p, x = real
        layers.points = smoother.points @ np.linalg.inv(square).T
        layers.points[target] = x[source]
        smoother, layers = _smoothed(layers, SurfaceLocator(p, triangles), False, smooth,
                                     shape, max_seconds, t0, engine=engine, fixed=fixed,
                                     slide=_CUT_SLIDE)
    q = smoother.points @ rot
    q[target] = cut.points[source]                          # bit for bit the cut's nodes
    sj = _quality(q[smoother.cells], smoother.kind)
    return SolidMesh(q, smoother.cells), smoother.kind, sj


#: A cut's core cells whose sides differ by more than this ratio, or meet further than
#: :data:`_SQUARE_ANGLE` degrees from a right angle, are squared before the grid is laid.
_SQUARE_RATIO, _SQUARE_ANGLE = 1.06, 6.0


def _squaring(core):
    """The linear map ``(3, 3)`` in the cut's frame (z across the cut) that turns the mean
    cells of ``core`` ``(nx + 1, ny + 1, 3)`` into squares of the same area, keeping the
    directions of i and j along +-x and +-y; None when they nearly are."""
    a = (core[1:] - core[:-1]).reshape(-1, 3).mean(axis=0)[:2]
    b = (core[:, 1:] - core[:, :-1]).reshape(-1, 3).mean(axis=0)[:2]
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    cross = abs(a[0] * b[1] - a[1] * b[0])
    if not cross > 0:
        return None
    angle = np.degrees(np.arcsin(min(1.0, cross / (la * lb))))
    if max(la, lb) / min(la, lb) < _SQUARE_RATIO and angle > 90.0 - _SQUARE_ANGLE:
        return None
    c = np.sqrt(cross)
    to = np.diag([c * np.sign(a[0] or 1.0), c * np.sign(b[1] or 1.0)])
    out = np.eye(3)
    out[:2, :2] = to @ np.linalg.inv(np.stack([a, b], axis=1))
    return out


def _smoothed(layers: _Layers, locator, wedges, smooth, shape, max_seconds, t0, *,
              give_up: bool = False, engine=None, fixed=None, slide: float = _SLIDE):
    """Smooth the mesh of ``layers``, merging crowded outer nodes in between: the
    :class:`_Smoother` at the end and the layers it was made of. ``give_up``: ``None`` when
    more than :data:`_GIVE_UP_FOLDED` of the elements are not positive after the first
    stage."""
    cells, owner = layers.assemble()
    smoother = _Smoother(layers.points, cells, layers.surface, layers.edges, locator,
                         layers.size, engine, fixed, slide)
    rounds = 3 if wedges and smooth >= 10 and fixed is None else 0
    stage = max(smooth // (rounds + 1), 1) if rounds else smooth
    left = smooth
    for r in range(rounds):
        smoother.run(stage, max_seconds, t0, None if r == 0 else 2)
        left -= stage
        if give_up and r == 0 and _folded(smoother) > _GIVE_UP_FOLDED:
            return None
        merged = _collapse(smoother, layers, owner, locator)
        if merged is None:
            break
        layers = merged
        cells, owner = layers.assemble()
        smoother = _Smoother(layers.points, cells, layers.surface, layers.edges, locator,
                             layers.size, engine)
    if give_up and not rounds:
        smoother.run(min(stage, 15), max_seconds, t0, None)
        left -= min(stage, 15)
        if _folded(smoother) > _GIVE_UP_FOLDED:
            return None
    smoother.run(left, max_seconds, t0, 2 if rounds else None)
    if shape:
        smoother.shape_surface(layers.outer, shape)
        smoother.run(max(smooth // 6, 2), max_seconds, t0, 0)
    return smoother, layers


def _folded(smoother: _Smoother) -> float:
    """The fraction of the elements that is not positive."""
    return float((smoother.cell_jacobians() <= 0).mean())


def thickness(points, triangles) -> float:
    """How thick the closed surface ``points``, ``triangles`` is, typically: four times its
    volume over its area -- a cylinder's diameter (without its ends), two thirds of a
    sphere's."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(t):
        raise GridMeshError("the surface has no triangles")
    area = float(np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]),
                                axis=1).sum()) / 2.0
    if not area > 0:
        raise GridMeshError("the surface has no area")
    return 4.0 * abs(_signed_volume(p, t)) / area


def suggest_size(points, triangles, across: float = 6.0) -> float:
    """An element size for :func:`compute_body`: about ``across`` elements over the body's
    typical :func:`thickness`, rounded to 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power
    of ten. Where the body is thinner (a tendon), ``thin`` splits the cells."""
    if not across > 0:
        raise ValueError("across must be positive")
    raw = thickness(points, triangles) / across
    scale = 10.0 ** np.floor(np.log10(raw))
    nice = np.array(_NICE) * scale
    return float(nice[np.argmin(np.abs(np.log(nice / raw)))])


def compute_fill(deck, hull_parts, size: float, *, include=None, progress=None, sweep_ends=None,
                 **options) -> GridMesh:
    """Mesh the body the closed shell parts ``hull_parts`` of ``deck`` enclose, with
    :func:`compute_body`'s ``options``; change nothing. The hull is read, diagnosed and
    prepared as :mod:`.tetmesh` does: ``FillError`` naming the shells at fault when the parts
    do not close one body. For a guided sweep, ``sweep_ends=(start, end)`` lists
    the shell element IDs of the two complete end caps, including quads."""
    parts = tuple(dict.fromkeys(int(p) for p in np.atleast_1d(hull_parts)))
    prepared = _prepared(deck, parts)
    if sweep_ends is not None:
        rows = []
        for ids in _end_pair(sweep_ends):
            missing = np.setdiff1d(ids, prepared.shell_ids)
            if len(missing):
                raise GridMeshError(f"sweep end shell {missing[0]} does not belong to the hull")
            rows.append(np.flatnonzero(np.isin(prepared.shell_ids, ids)))
        options["sweep_ends"] = rows
    result = compute_body(prepared.points, prepared.tri_index, size, progress=progress,
                          **options)
    result.hull_parts, result.include = parts, include
    return result


def _prepared(deck, parts):
    from .tetmesh.fill import FillError, _closed
    from .tetmesh.hull import read_hull

    try:
        hull = read_hull(deck, parts)
    except ValueError as exc:
        raise FillError(str(exc)) from None
    prepared = _closed(hull, f"part(s) {', '.join(map(str, parts))} do not make one closed hull")
    if len(prepared.volumes) != 1:
        raise GridMeshError(f"the parts make {len(prepared.volumes)} closed shells, not one body")
    return prepared


def hull_surface(deck, hull_parts) -> tuple[np.ndarray, np.ndarray]:
    """The closed triangle surface ``(points, triangles)`` the shell parts ``hull_parts``
    of ``deck`` make, as :func:`compute_fill` meshes it (quads split in two)."""
    parts = tuple(dict.fromkeys(int(p) for p in np.atleast_1d(hull_parts)))
    prepared = _prepared(deck, parts)
    return np.asarray(prepared.points, float), np.asarray(prepared.tri_index, np.int64)


def cut_across(points, triangles, point) -> tuple[np.ndarray, np.ndarray]:
    """A cut for :func:`compute_body`'s ``cuts`` across the body at ``point`` (a picked
    surface node, say): ``(centre, normal)`` of the smallest section round the middle of
    the body there (half way along a ray from the point into the body), in any direction --
    across a branch as well as across the body's length."""
    from ._regions import across

    return across(points, triangles, point)


@dataclass(frozen=True)
class CutRegion:
    """One region the ``cuts`` of :func:`compute_body` leave (numbered from 1 in that
    order, as ``methods`` names them): the cuts it touches (numbered from 1), its closed
    hull ``points``, ``triangles`` (the caps on the cuts included) and the method it gets
    unless ``methods`` chooses (``"sweep"`` between two cuts, ``"overlay"`` otherwise; a
    default sweep that fails falls back to the overlay grid)."""

    cuts: tuple[int, ...]
    points: np.ndarray
    triangles: np.ndarray

    @property
    def default(self) -> str:
        return "sweep" if len(self.cuts) == 2 else "overlay"


def cut_regions(points, triangles, cuts) -> list[CutRegion]:
    """The regions the ``cuts`` part the closed surface ``points``, ``triangles`` into, as
    :func:`compute_body` meshes them -- to show them, or to choose ``methods`` for them,
    before meshing."""
    from ._regions import split

    points, triangles = _closed_surface(points, triangles)
    regions, _ = split(points, triangles, cuts)
    return [CutRegion(tuple(sorted(r.cuts)), r.points, r.triangles) for r in regions]


def fill_hull(deck, hull_parts, size: float, part: int | None = None, *,
              material: int | None = None, title: str | None = None, elform: int = 1,
              include=None, accept_quality: bool = False, ids_from=None,
              **options) -> InsertReport:
    """:func:`compute_fill` and :meth:`GridMesh.apply` in one; the hull's shells stay."""
    fill = compute_fill(deck, hull_parts, size, include=include, **options)
    return fill.apply(deck, part, material=material, title=title, elform=elform,
                      accept_quality=accept_quality, ids_from=ids_from)


# ------------------------------------------------------------------------------------------
# surface
# ------------------------------------------------------------------------------------------

def _signed_volume(p, t) -> float:
    """The volume the triangles ``t`` enclose, positive when wound outward. The tetrahedra
    are summed from a point among the corners, not from the origin: far from the origin
    the products of large coordinates cancel to their rounding."""
    if not len(t):
        return 0.0
    ref = p[t[0, 0]]
    a, b, c = p[t[:, 0]] - ref, p[t[:, 1]] - ref, p[t[:, 2]] - ref
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _second_moments(points, triangles):
    """``(area, centre, M)`` of the surface: its area, centroid and second moment of area
    about the centroid, ``M = integral of (x - centre)(x - centre)^T dA``, integrated
    exactly over each triangle -- so a plane face has the same moments however it is
    triangulated (the area-weighted centroids of the triangles do not)."""
    ref = points[triangles[0, 0]]
    a, b, c = (points[triangles[:, k]] - ref for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
    total = float(area.sum())
    if not total > 0:
        raise GridMeshError("the surface has no area")
    s = a + b + c
    centre = (area[:, None] * s).sum(axis=0) / (3.0 * total)
    m = sum((v.T * area) @ v for v in (a, b, c, s)) / 12.0
    return total, centre + ref, m - total * np.outer(centre, centre)


def _closed_surface(points, triangles) -> tuple[np.ndarray, np.ndarray]:
    """Validate winding and compact a closed hull for geometric calculations."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangles = _oriented(points, np.asarray(triangles, dtype=np.int64).reshape(-1, 3))
    used = np.zeros(len(points), dtype=bool)
    used[triangles] = True
    if not used.all():
        points = points[used]
        triangles = (np.cumsum(used) - 1)[triangles]
    return points, triangles


def _oriented(points, triangles) -> np.ndarray:
    """The triangles, wound outward; ``GridMeshError`` when an edge is not shared by exactly
    two, or the winding is not consistent."""
    if not len(triangles):
        raise GridMeshError("the surface has no triangles")
    if triangles.min() < 0 or triangles.max() >= len(points):
        raise GridMeshError("a triangle names a point that is not there")
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    lo, hi = directed.min(axis=1), directed.max(axis=1)
    n = int(len(points))
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    keys = key[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    counts = np.diff(starts, append=len(keys))
    invalid = counts != 2
    if invalid.any():
        bad = keys[starts[invalid][:5]]
        edges = ", ".join(f"{k // n}-{k % n}" for k in bad)
        raise GridMeshError(f"the surface is not closed: {int(invalid.sum())} edge(s) "
                            f"are not shared by two triangles (points {edges})")
    forward = directed[:, 0] < directed[:, 1]
    f = forward[order].reshape(-1, 2)
    if (f[:, 0] == f[:, 1]).any():
        raise GridMeshError("the triangles are not wound consistently")
    if _signed_volume(points, triangles) < 0:
        triangles = triangles[:, [0, 2, 1]]
    return triangles


def _frame(points, triangles, frame) -> np.ndarray:
    if frame is None:
        return np.eye(3)
    if not isinstance(frame, str) and np.asarray(frame).shape == (3,):
        axis = np.asarray(frame, dtype=float)
        if not np.linalg.norm(axis) > 0:
            raise GridMeshError("the frame's direction is a vector of some length")
        axis = axis / np.linalg.norm(axis)
        perp = np.eye(3) - np.outer(axis, axis)
        m = perp @ _second_moments(points, triangles)[2] @ perp   # the cross-section's spread
        val, vec = np.linalg.eigh(m)
        first = vec[:, 2] - axis * (vec[:, 2] @ axis)
        if val[2] - val[1] < 0.05 * val[2] or not np.linalg.norm(first) > 1e-9:
            perp = np.eye(3) - np.outer(axis, axis)          # round: the model's nearest
            first = perp[:, int(np.linalg.norm(perp, axis=0).argmax())]
        first = first / np.linalg.norm(first)
        q = np.stack([first, np.cross(axis, first), axis])
        return q
    if isinstance(frame, str):
        if frame != "principal":
            raise GridMeshError("frame is 'principal', a direction, a 3 x 3 array or None")
        val, vec = np.linalg.eigh(_second_moments(points, triangles)[2])
        val, vec = val[::-1], vec[:, ::-1]
        if val[0] - val[2] < 0.1 * val[0]:                    # no preferred axes: a cube, a ball
            vec = np.eye(3)[:, ::-1]
        elif val[0] - val[1] < 0.05 * val[0] or val[1] - val[2] < 0.05 * val[1]:
            # two equal moments: the odd axis stays, the others are the model's nearest
            odd = vec[:, 2] if val[0] - val[1] < val[1] - val[2] else vec[:, 0]
            perp = np.eye(3) - np.outer(odd, odd)
            first = perp[:, int(np.linalg.norm(perp, axis=0).argmax())]
            first = first / np.linalg.norm(first)
            vec = np.stack([first, np.cross(odd, first), odd], axis=1)
        q = vec[:, ::-1].T
    else:
        q = np.asarray(frame, dtype=float)
        if q.shape != (3, 3):
            raise GridMeshError("frame is 'principal', a direction, a 3 x 3 array or None")
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        u, _, vt = np.linalg.svd(q)
        q = u @ vt
    if np.linalg.det(q) < 0:
        q[2] = -q[2]
    return q


# ------------------------------------------------------------------------------------------
# the grid: inside nodes, kept cells
# ------------------------------------------------------------------------------------------

class _Lattice:
    """The overlay grid: node ``(i, j, k)`` at ``origin + (i, j, k) * size`` in frame
    coordinates."""

    def __init__(self, p, tri, size, margin, origin, rot=None) -> None:
        self.p, self.tri, self.h, self.margin = p, tri, size, margin
        #: frame coordinates ``x`` are model coordinates ``x @ rot``
        self.rot = np.eye(3) if rot is None else rot
        lo, hi = p.min(axis=0), p.max(axis=0)
        if origin is None:
            origin = np.empty(3)
            for a in range(3):
                origin[a] = self._centred(lo[a], hi[a])
        self.shift = np.floor((lo - origin) / size).astype(np.int64) - 1
        top = np.ceil((hi - origin) / size).astype(np.int64) + 1
        self.shape = tuple(int(x) for x in top - self.shift + 1)
        self.origin = origin + self.shift * size
        if np.prod(self.shape, dtype=float) > 3e8:
            raise GridMeshError(f"the grid of size {size:g} has {np.prod(self.shape):.2g} "
                                "nodes: use a larger size")
        self.locator = SurfaceLocator(p, tri)

    def finer(self, lo, hi, factor: int) -> _Lattice:
        """The lattice ``factor`` times finer over the cells ``lo`` to ``hi`` (excluded) of
        this one, its nodes on this one's where they meet."""
        out = object.__new__(_Lattice)
        out.p, out.tri, out.margin, out.locator = self.p, self.tri, self.margin, self.locator
        out.rot = self.rot
        out.h = self.h / factor
        out.origin = self.origin + np.asarray(lo) * self.h
        out.shift = None
        out.shape = tuple(int(x) for x in (np.asarray(hi) - lo) * factor + 1)
        return out

    def _centred(self, lo, hi) -> float:
        """Origin of an axis: nodes symmetric about the centre, those outermost
        about ``margin + 0.5`` sizes inside the box (the nearer of the two spacings)."""
        h, half, c = self.h, (hi - lo) / 2, (hi + lo) / 2
        want = (self.margin + 0.5) * h
        best = None
        for s in (0.0, 0.5):
            kmax = np.floor((half - self.margin * h) / h - s)
            gap = half - (kmax + s) * h
            if best is None or abs(gap - want) < best[0]:
                best = (abs(gap - want), s)
        return c + best[1] * h

    def coordinates(self, index) -> np.ndarray:
        return self.origin + np.asarray(index, dtype=float) * self.h

    def nodes_inside(self, inside=None) -> np.ndarray:
        nx, ny, nz = self.shape
        if inside is not None:
            ii, jj, kk = np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij")
            pts = self.coordinates(np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1))
            out = np.asarray(inside(pts @ self.rot))           # asked in model coordinates
            out = out < 0 if out.dtype != bool else out
            return out.reshape(self.shape)
        u = (self.p[self.tri] - self.origin) / self.h          # (T, 3, 3) in cell units
        uy = u[..., 1] - _JITTER[0]
        uz = u[..., 2] - _JITTER[1]
        jlo = np.clip(np.ceil(uy.min(axis=1)), 0, ny).astype(np.int64)
        jhi = np.clip(np.floor(uy.max(axis=1)) + 1, 0, ny).astype(np.int64)
        klo = np.clip(np.ceil(uz.min(axis=1)), 0, nz).astype(np.int64)
        khi = np.clip(np.floor(uz.max(axis=1)) + 1, 0, nz).astype(np.int64)
        nj, nk = np.maximum(jhi - jlo, 0), np.maximum(khi - klo, 0)
        count = nj * nk
        edge = np.cumsum(count)
        crossings = np.zeros(ny * nz * (nx + 1), dtype=np.uint8)
        start = 0
        while start < len(count):
            over(None)
            base = edge[start - 1] if start else 0
            stop = int(np.searchsorted(edge, base + 4_000_000, side="right"))
            stop = max(stop, start + 1)
            self._cast(u, uy, uz, jlo, klo, nk, count, start, stop, crossings)
            start = stop
        counts = crossings.reshape(ny, nz, nx + 1)
        np.bitwise_xor.accumulate(counts, axis=2, out=counts)
        return counts[:, :, :nx].transpose(2, 0, 1).view(bool)

    def _cast(self, u, uy, uz, jlo, klo, nk, count, start, stop, crossings) -> None:
        nx, ny, nz = self.shape
        c = count[start:stop]
        total = int(c.sum())
        if not total:
            return
        tri = np.repeat(np.arange(start, stop), c)
        local = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        width = nk[tri]
        j = jlo[tri] + local // width
        k = klo[tri] + local % width
        ay, az = uy[tri, 0], uz[tri, 0]
        by, bz = uy[tri, 1], uz[tri, 1]
        cy, cz = uy[tri, 2], uz[tri, 2]
        # Evaluate an edge about the ray so reversing its endpoints negates the
        # determinant exactly. Break ties as for an infinitesimal +y, then +z shift.
        def positive(y0, z0, y1, z1):
            det = (y0 - j) * (z1 - k) - (z0 - k) * (y1 - j)
            return (det > 0) | ((det == 0) & ((z1 < z0) | ((z1 == z0) & (y1 > y0))))

        ab = positive(ay, az, by, bz)
        hit = (ab == positive(by, bz, cy, cz)) & (ab == positive(cy, cz, ay, az))
        tri, j, k = tri[hit], j[hit], k[hit]
        a, b, cc = u[tri, 0], u[tri, 1], u[tri, 2]
        nrm = np.cross(b - a, cc - a)
        ok = np.abs(nrm[:, 0]) > 1e-14 * np.linalg.norm(nrm, axis=1)
        tri, j, k, a, nrm = tri[ok], j[ok], k[ok], a[ok], nrm[ok]
        x = a[:, 0] - (nrm[:, 1] * (j + _JITTER[0] - a[:, 1])
                       + nrm[:, 2] * (k + _JITTER[1] - a[:, 2])) / nrm[:, 0]
        first = np.clip(np.floor(x).astype(np.int64) + 1, 0, nx)
        np.bitwise_xor.at(crossings, (j * nz + k) * (nx + 1) + first, 1)

    def cells(self, inside, notes, warn) -> np.ndarray:
        """Score of every cell (cells ``(nx-1, ny-1, nz-1)``, padded by one empty layer):
        the smallest distance of its corners to the surface in sizes, -1 when one is not
        inside. A cell is a core cell from ``margin`` up."""
        ins = self.nodes_inside(inside)
        if not ins.any():
            raise _EmptyGrid("no grid node lies inside the surface (is it wound outward "
                             "and closed? is the size larger than the body?)")
        near = ~ins
        from scipy import ndimage

        reach = ndimage.binary_dilation(near, structure=np.ones((3, 3, 3), bool), iterations=2)
        want = np.flatnonzero((ins & reach).ravel())
        dist = np.full(ins.size, np.inf)
        if len(want):
            idx = np.stack(np.unravel_index(want, self.shape), axis=1)
            dist[want] = _distances(self.locator, self.coordinates(idx))
        dist = dist.reshape(self.shape) / self.h
        node = np.where(ins, dist, -1.0)
        score = np.full(tuple(n - 1 for n in self.shape), np.inf)
        for dx, dy, dz in _CORNERS:
            score = np.minimum(score, node[dx:self.shape[0] - 1 + dx, dy:self.shape[1] - 1 + dy,
                                           dz:self.shape[2] - 1 + dz])
        return np.pad(score, 1, constant_values=-1.0)


def _distances(locator, points, block: int = 20_000) -> np.ndarray:
    """How far each of ``points`` is from the surface, in blocks: between them the caller's
    ``progress`` is asked (a fine grid has millions of nodes near the surface)."""
    out = np.empty(len(points))
    for start in range(0, len(points), block):
        over(None)
        out[start:start + block] = locator.nearest(points[start:start + block])[2]
    return out


# ------------------------------------------------------------------------------------------
# repairing the kept cells
# ------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _tables():
    """For the 256 patterns of the eight cells around a grid vertex: whether the vertex is
    manifold, and the smallest sets of cells (bit masks) whose removal / addition makes it
    so."""
    def connected(mask):
        if mask in (0, 255):
            return True
        seen = mask & -mask
        while True:
            grown = seen
            for b in range(8):
                if seen >> b & 1:
                    for a in range(3):
                        grown |= 1 << (b ^ (1 << a))
            grown &= mask
            if grown == seen:
                return seen == mask
            seen = grown

    def manifold(p):
        if p in (0, 255):
            return True
        if not (connected(p) and connected(255 & ~p)):
            return False
        for a in range(3):                      # the four cells round an edge, side 0 or 1
            for s in (0, 1):
                cell = [b for b in range(8) if (b >> a & 1) == s]
                on = [bool(p >> b & 1) for b in cell]
                if sum(on) == 2:
                    one = [b for b, o in zip(cell, on, strict=True) if o]
                    if bin(one[0] ^ one[1]).count("1") == 2:      # diagonal
                        return False
        return True

    valid = np.array([manifold(p) for p in range(256)])
    k = 12
    remove = np.full((256, k), -1, dtype=np.int64)
    add = np.full((256, k), -1, dtype=np.int64)
    for p in range(256):
        if valid[p]:
            continue
        for table, pool, adding in ((remove, p, False), (add, 255 & ~p, True)):
            found = [r for r in range(1, 256)
                     if r & ~pool == 0 and valid[p | r if adding else p & ~r]]
            if found:
                least = min(bin(r).count("1") for r in found)
                keep = [r for r in found if bin(r).count("1") == least][:k]
                table[p, :len(keep)] = keep
    return valid, remove, add


_PARITY = np.array([(a, b, c) for a in range(2) for b in range(2) for c in range(2)])
_BITS = np.array([(b & 1, b >> 1 & 1, b >> 2 & 1) for b in range(8)])


def _patterns(occ) -> np.ndarray:
    """The pattern at every vertex of the (unpadded) cell grid; ``occ`` has its empty layer."""
    n = tuple(s - 1 for s in occ.shape)
    out = np.zeros(n, dtype=np.int64)
    for b, (dx, dy, dz) in enumerate(_BITS):
        out |= occ[dx:dx + n[0], dy:dy + n[1], dz:dz + n[2]].astype(np.int64) << b
    return out


def _fix(occ, score, bad, mode, depth, frozen=None) -> bool:
    """One round of changes at the bad vertices, the eight parity classes one after the
    other (their cells are disjoint). ``mode`` "add" or "remove"; True when a cell changed.
    Cells ``frozen`` (bool, as ``occ``) are left as they are."""
    valid, remove, add = _tables()
    table = add if mode == "add" else remove
    changed = False
    verts = np.argwhere(bad)
    if not len(verts):
        return False
    cls = (verts % 2) @ np.array([1, 2, 4])
    for c in range(8):
        v = verts[cls == c]
        if not len(v):
            continue
        cell = v[:, None, :] + _BITS[None, :, :]                  # (B, 8, 3) padded indices
        bits = occ[cell[..., 0], cell[..., 1], cell[..., 2]]
        pat = (bits.astype(np.int64) << np.arange(8)).sum(axis=1)
        live = ~valid[pat]
        v, cell, pat = v[live], cell[live], pat[live]
        if not len(v):
            continue
        sc = score[cell[..., 0], cell[..., 1], cell[..., 2]]       # (B, 8)
        opts = table[pat]                                          # (B, K)
        member = (np.maximum(opts, 0)[:, :, None] >> np.arange(8) & 1).astype(bool)
        member &= (opts >= 0)[:, :, None]
        if mode == "add":
            fine = ~(member & (sc < depth)[:, None, :]).any(axis=2) & (opts >= 0)
            cost = -np.where(member, sc[:, None, :], 0.0).sum(axis=2)
        else:
            fine = opts >= 0
            weights = np.maximum(sc, 0.0) + 0.01
            cost = np.where(member, weights[:, None, :], 0.0).sum(axis=2)
        if frozen is not None:
            fz = frozen[cell[..., 0], cell[..., 1], cell[..., 2]]
            fine &= ~(member & fz[:, None, :]).any(axis=2)
        cost = np.where(fine, cost, np.inf)
        best = cost.argmin(axis=1)
        # Deep core cells have infinite depth. Even when all feasible removals
        # cost infinity, choose a feasible option (including the frozen mask).
        best = np.where(fine[np.arange(len(v)), best], best, fine.argmax(axis=1))
        take = fine.any(axis=1)
        if not take.any():
            continue
        chosen = member[np.arange(len(v)), best][take]             # (B', 8)
        target = cell[take][chosen]
        occ[target[:, 0], target[:, 1], target[:, 2]] = mode == "add"
        changed = True
    return changed


def _neighbours(occ) -> np.ndarray:
    n = np.zeros(occ.shape, dtype=np.int64)
    for a in range(3):
        for s in (1, -1):
            n += np.roll(occ, s, axis=a)
    return n


def _core(lat: _Lattice, score, notes) -> np.ndarray:
    """The repaired set of kept cells: boolean, padded as ``score``."""
    from scipy import ndimage

    occ = score >= lat.margin
    kept = int(occ.sum())
    if not kept:
        raise _EmptyGrid("no cell fits inside the body at this size with this margin: "
                         "use a smaller size or margin")
    inner = tuple(s - 1 for s in occ.shape)
    # enclosed voids that are the body's own
    empty, count = ndimage.label(~occ)
    if count > 1:
        outer = empty[0, 0, 0]
        filled = 0
        for lab in range(1, count + 1):
            if lab == outer:
                continue
            void = empty == lab
            if (score[void] >= 0).all():
                occ |= void
                filled += int(void.sum())
        if filled:
            notes.append(f"{filled} cell(s) filled in enclosed voids")
    valid = _tables()[0]
    added = removed = fins = 0
    # cells only added first, as far as the body holds them
    depth = _ADD_DEPTH * lat.margin
    for _ in range(200):
        over(None)
        bad = ~valid[_patterns(occ)]
        if not bad.any():
            break
        before = int(occ.sum())
        if not _fix(occ, score, bad, "add", depth):
            break
        added += int(occ.sum()) - before
    for _ in range(500):
        over(None)
        before = int(occ.sum())
        thin = occ & (_neighbours(occ) <= 1)
        if thin.any():
            occ &= ~thin
            fins += int(thin.sum())
        bad = ~valid[_patterns(occ)]
        if bad.any():
            _fix(occ, score, bad, "remove", depth)
        if int(occ.sum()) == before:
            break
    else:                                                      # pragma: no cover
        raise GridMeshError("the cells could not be repaired")
    removed = kept - int(occ.sum()) + added - fins
    if not occ.any():
        raise _EmptyGrid("no cell is left after the repair: use a smaller size")
    parts, n = ndimage.label(occ)
    if n > 1:
        sizes = np.bincount(parts.ravel())[1:]
        big = int(sizes.argmax()) + 1
        notes.append(f"{n - 1} separate piece(s) of {int(sizes.sum() - sizes.max())} cell(s) "
                     "dropped, the largest kept")
        occ = parts == big
    for what, num in (("added", added), ("removed", removed), ("hanging on by a face or less",
                                                              fins)):
        if num > 0:
            notes.append(f"{num} cell(s) {what} to make the boundary a manifold" if what !=
                         "hanging on by a face or less" else f"{num} cell(s) {what} removed")
    del inner
    return occ


def _repair_fine(occ, score, frozen, margin):
    """:func:`_core`'s repair of the cells ``occ`` (padded), changing only cells that are not
    ``frozen``; pieces that hold no frozen cell are dropped. ``None`` when a vertex next to a
    free cell stays non-manifold."""
    from scipy import ndimage

    valid = _tables()[0]
    depth = _ADD_DEPTH * margin
    live = _patterns(~frozen) != 0
    for _ in range(200):
        over(None)
        bad = ~valid[_patterns(occ)] & live
        if not bad.any() or not _fix(occ, score, bad, "add", depth, frozen):
            break
    for _ in range(500):
        over(None)
        before = int(occ.sum())
        occ &= ~(occ & ~frozen & (_neighbours(occ) <= 1))
        bad = ~valid[_patterns(occ)] & live
        if bad.any():
            _fix(occ, score, bad, "remove", depth, frozen)
        if int(occ.sum()) == before:
            break
    if (~valid[_patterns(occ)] & live).any():
        return None
    parts, n = ndimage.label(occ)
    if n > 1:
        held = np.unique(parts[occ & frozen])
        held = held[held > 0]
        if not len(held):
            held = [int(np.bincount(parts.ravel())[1:].argmax()) + 1]
        occ = np.isin(parts, held)
    return occ


def _once(rows) -> np.ndarray:
    """Indices of the rows of ``rows`` (int, ``(n, k)``) that occur once."""
    order = np.lexsort(rows.T[::-1])
    s = rows[order]
    new = np.r_[True, (s[1:] != s[:-1]).any(axis=1)]
    start = np.flatnonzero(new)
    count = np.diff(np.r_[start, len(s)])
    return np.sort(order[start[count == 1]])


def _refined_core(lat: _Lattice, occ, region, inside, notes):
    """The core with the cells ``region`` (bool, unpadded) split into 27, the cells kept in
    them decided on the finer grid, and transition templates round them
    (:mod:`._hexrefine`): ``(points, hexahedra, size per node, cells split)``, or ``None``
    when the finer grid cannot be repaired or would be too large."""
    from . import _hexrefine as hr

    ncell = np.array(lat.shape) - 1
    at = np.argwhere(region)
    lo = np.maximum(at.min(axis=0) - 1, 0)
    hi = np.minimum(at.max(axis=0) + 2, ncell)
    fine = lat.finer(lo, hi, 3)
    phase("Splitting the cells where the body is thin")
    if np.prod(fine.shape, dtype=float) > _MAX_FINE_NODES:
        notes.append("the thin parts were not refined: the finer grid would be too large")
        return None
    try:
        score = fine.cells(inside, [], [])
    except GridMeshError:
        return None
    up = occ[tuple(slice(a, b + 2) for a, b in zip(lo, hi, strict=True))]
    for a in range(3):
        up = np.repeat(up, 3, axis=a)
    up = up[2:-2, 2:-2, 2:-2]
    split = region[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]
    for a in range(3):
        split = np.repeat(split, 3, axis=a)
    split = np.pad(split, 1)
    # next to the cells that stay whole only fine cells deeper in the body are kept (half a
    # size more), so the core's boundary does not step out where the pillow has to bridge to
    # the whole cells; over two sizes further in the depth goes down to the margin
    from scipy import ndimage

    near = ndimage.distance_transform_edt(~(up & ~split)) / (3 * _BLEND)
    depth = lat.margin + np.clip(1.0 - near, 0.0, 1.0) * 3 * 0.5
    kept = _repair_fine(np.where(split, score >= depth, up), score, ~split, lat.margin)
    if kept is None:
        return None
    # nodes marked round the split cells; templates where they meet the others
    cells_in = kept[1:-1, 1:-1, 1:-1]
    sub = np.array(cells_in.shape) // 3
    any_fine = cells_in.reshape(sub[0], 3, sub[1], 3, sub[2], 3).any(axis=(1, 3, 5))
    coarse = occ[1:-1, 1:-1, 1:-1].copy()
    box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    coarse[box] = np.where(region[box], any_fine, coarse[box])
    marked = np.zeros(lat.shape, dtype=bool)
    for o in hr._OFFSET:
        c = at + o
        marked[c[:, 0], c[:, 1], c[:, 2]] = True
    cells = np.argwhere(coarse)
    hr.close_marks(marked, cells)
    pats = hr.patterns(marked, cells)
    whole = pats == hr.WHOLE
    keys = [hr.template_hexes(cells[~whole], pats[~whole])]
    split_cells = cells[whole]
    third = np.argwhere(np.ones((3, 3, 3), dtype=bool))
    fc = (split_cells[:, None, :] * 3 + third[None]).reshape(-1, 3)
    inbox = ((fc >= 3 * lo) & (fc < 3 * hi)).all(axis=1)
    keep = np.empty(len(fc), dtype=bool)
    k = fc[inbox] - 3 * lo + 1
    keep[inbox] = kept[k[:, 0], k[:, 1], k[:, 2]]
    cc = np.repeat(split_cells, 27, axis=0)[~inbox] + 1
    keep[~inbox] = occ[cc[:, 0], cc[:, 1], cc[:, 2]]
    keys.append((fc[keep][:, None, :] + hr._HEX[None]) * 2)
    keys = np.concatenate(keys).reshape(-1, 3)
    # one node per lattice point (sixths of a cell)
    dims = (np.array(lat.shape) - 1) * 6 + 1
    packed = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    order = np.argsort(packed, kind="stable")
    first = np.r_[True, packed[order][1:] != packed[order][:-1]]
    inv = np.empty(len(packed), dtype=np.int64)
    inv[order] = np.cumsum(first) - 1
    uniq = keys[order][first]
    points = lat.coordinates(uniq / 6.0)
    hexes = inv.reshape(-1, 8)
    wrong = _volumes(points, hexes) < 0
    hexes[wrong] = hexes[wrong][:, [0, 3, 2, 1, 4, 7, 6, 5]]
    edges = np.concatenate([hexes[:, [a, b]] for a, b in
                            ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                             (0, 4), (1, 5), (2, 6), (3, 7))])
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    total = np.bincount(edges.ravel(), weights=np.repeat(length, 2), minlength=len(points))
    count = np.bincount(edges.ravel(), minlength=len(points))
    return points, hexes, total / count, int(whole.sum())


def _thin_region(lat: _Lattice, core, inside, notes):
    """Cells (bool, unpadded) where the body is too thin for the grid: cells of a third of
    the size would hold body more than :data:`_THIN_GAP` sizes from the core cells, there and
    two cells round. ``None`` where there is none (or the finer grid would be too large)."""
    from scipy import ndimage

    ncell = np.array(lat.shape) - 1
    fine = lat.finer(np.zeros(3, dtype=np.int64), ncell, 3)
    if np.prod(fine.shape, dtype=float) > _MAX_FINE_NODES:
        notes.append("thin parts were not looked for: a grid of a third of the size would be "
                     "too large (mesh the body in parts, or with a smaller size)")
        return None
    phase("Looking for parts too thin for the size")
    try:
        held = fine.cells(inside, [], []) >= lat.margin
    except GridMeshError:
        return None
    have = core[1:-1, 1:-1, 1:-1]
    for a in range(3):
        have = np.repeat(have, 3, axis=a)
    gap = ndimage.distance_transform_edt(~np.pad(have, 1))
    # only body joined to the core's (a piece of its own is not meshed), and only where it is
    # at least two finer cells thick (a sharp rim stays what the pillow makes of it)
    held = ndimage.binary_opening(held, structure=np.ones((2, 2, 2), dtype=bool))
    label, _ = ndimage.label(held)
    joined = np.unique(label[np.pad(have, 1) & held])
    held &= np.isin(label, joined[joined > 0])
    missed = held & (gap > 3 * _THIN_GAP)
    if not missed.any():
        return None
    at = (np.argwhere(missed) - 1) // 3
    region = np.zeros(tuple(ncell), dtype=bool)
    region[at[:, 0], at[:, 1], at[:, 2]] = True
    return ndimage.binary_dilation(region, structure=np.ones((3, 3, 3), dtype=bool),
                                   iterations=int(_THIN_ROUND))


# ------------------------------------------------------------------------------------------
# the mesh: grid cells and the pillow layer
# ------------------------------------------------------------------------------------------

class _Pillow:
    def __init__(self, lat: _Lattice, p, tri) -> None:
        self.lat, self.p, self.tri = lat, p, tri
        self.locator = lat.locator
        self.core_cells = 0
        self.pillow_cells = 0

    def build(self, occ) -> _Layers:
        """The layers on the grid cells ``occ`` (padded)."""
        lat = self.lat
        nx, ny, nz = lat.shape
        cell = np.argwhere(occ) - 1                                      # unpadded indices
        self.core_cells = len(cell)
        corner = cell[:, None, :] + _CORNERS[None, :, :]
        lin = (corner[..., 0] * ny + corner[..., 1]) * nz + corner[..., 2]   # (m, 8)
        used = np.zeros(nx * ny * nz, dtype=bool)
        used[lin.ravel()] = True
        newid = np.cumsum(used) - 1
        core = newid[lin]
        n_core = int(used.sum())
        node_index = np.stack(np.unravel_index(np.flatnonzero(used), lat.shape), axis=1)
        core_points = lat.coordinates(node_index)
        # boundary quads, wound outward
        quads, which = [], []
        for d, step in enumerate(_DIRECTIONS):
            far = np.roll(occ, -step, axis=(0, 1, 2))
            # a roll by -step brings the neighbour at +step to the cell
            face = occ & ~far
            at = np.argwhere(face) - 1
            if not len(at):
                continue
            at_cell = np.searchsorted(self._keys(cell), self._keys(at))
            quads.append(core[at_cell][:, _FACES[d]])
            which.append(np.full(len(at), d))
        quads = np.concatenate(quads)
        which = np.concatenate(which)
        return self._finish(core_points, core, quads, _DIRECTIONS[which].astype(float),
                            np.full(n_core, lat.h))

    def build_mesh(self, core_points, core, size) -> _Layers:
        """The layers on any hexahedral core (positive, its outer faces on grid planes) with
        a ``size`` per node."""
        faces = core[:, _FACES].reshape(-1, 4)
        quads = faces[_once(np.sort(faces, axis=1))]
        p = core_points[quads]
        normal = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        return self._finish(core_points, core, quads, normal, size)

    def _finish(self, core_points, core, quads, quad_normal, size) -> _Layers:
        n_core = len(core_points)
        self.core_cells = len(core)
        boundary = np.zeros(n_core, dtype=bool)
        boundary[quads.ravel()] = True
        pil = np.full(n_core, -1, dtype=np.int64)
        nb = int(boundary.sum())
        pil[boundary] = n_core + np.arange(nb)
        # smoothed outward normal of the boundary nodes
        normal = np.zeros((n_core, 3))
        for a in range(3):
            w = np.repeat(quad_normal[:, a], 4)
            normal[:, a] = np.bincount(quads.ravel(), weights=w, minlength=n_core)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
        # where cells were split, the staircase of the finer cells bends the normals in steps
        # of a third of the size: evened out there (and next to it) so that the pillow's nodes
        # do not cross at the transition; elsewhere they stay as they were
        e = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
        fine = boundary & (size < size.max() * 0.99)
        for _ in range(2):
            fine[e[:, 0][fine[e[:, 1]]]] = True
        if fine.any():
            for _ in range(_NORMAL_SMOOTH):
                acc = np.zeros_like(normal)
                for a in range(3):
                    acc[:, a] = np.bincount(e[:, 0], weights=normal[e[:, 1], a], minlength=n_core)
                normal = np.where(fine[:, None], normal + acc, normal)
                length = np.linalg.norm(normal, axis=1, keepdims=True)
                normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
        b_ids = np.flatnonzero(boundary)
        feet = self._project(core_points[b_ids], normal[b_ids], size[b_ids])
        points = np.concatenate([core_points, feet])
        self.pillow_cells = len(quads)
        return _Layers(points, core, quads, pil[quads], np.arange(n_core, n_core + nb),
                       np.concatenate([size, size[b_ids]]))

    @staticmethod
    def _keys(index) -> np.ndarray:
        return (index[:, 0] * 100003 + index[:, 1]) * 100019 + index[:, 2]

    def _project(self, pos, normal, h) -> np.ndarray:
        """Where the nodes go on the surface: the closest point, but along the smoothed normal
        for nodes at an edge or corner of the staircase (and for any whose closest point is
        on the wrong side: the other face of a thin wall), so that a convex edge gets nodes
        on or near it rather than on either side."""
        loc = self.locator
        foot, tri, dist = loc.nearest(pos)
        d = foot - pos
        along = np.einsum("ij,ij->i", d, normal)
        onto = np.einsum("ij,ij->i", d, loc.normals[tri])
        wrong = ~((dist < 1e-9 * h) | ((along > 0.3 * dist) & (onto > 0.1 * dist)))
        slanted = np.abs(normal).max(axis=1) < 0.99
        trace = np.flatnonzero((wrong | slanted) & (np.linalg.norm(normal, axis=1) > 0.5))
        if len(trace):
            q = pos[trace].copy()
            nrm = normal[trace]
            ht = h[trace]
            live = np.arange(len(trace))
            for _ in range(80):
                dd = loc.nearest(q[live])[2]
                q[live] += nrm[live] * dd[:, None]
                live = live[dd > 1e-4 * ht[live]]
                if not len(live):
                    break
            ray, _, off = loc.nearest(q)
            reached = off < 1e-3 * ht
            far = np.linalg.norm(ray - pos[trace], axis=1)
            take = reached & (far <= (np.where(wrong[trace], _WRONG_REACH * ht, 0.0)
                                      + _RAY_REACH * dist[trace]) + 1e-9)
            foot[trace[take]] = ray[take]
        return foot


# ------------------------------------------------------------------------------------------
# smoothing
# ------------------------------------------------------------------------------------------

def _scaled_jacobians(co, floor: float = 0.0) -> np.ndarray:
    """Smallest scaled Jacobian over the corners, of hexahedra ``co`` ``(..., 8, 3)``; with a
    ``floor`` length, a corner with an edge shorter than that counts in proportion."""
    e = co[..., _NB, :] - co[..., :, None, :]                       # (..., 8, 3, 3)
    a, b, c = e[..., 0, :], e[..., 1, :], e[..., 2, :]
    det = (a[..., 0] * (b[..., 1] * c[..., 2] - b[..., 2] * c[..., 1])
           - a[..., 1] * (b[..., 0] * c[..., 2] - b[..., 2] * c[..., 0])
           + a[..., 2] * (b[..., 0] * c[..., 1] - b[..., 1] * c[..., 0]))
    norms = np.sqrt(np.einsum("...ki,...ki->...k", e, e))
    size = norms[..., 0] * norms[..., 1] * norms[..., 2]
    sj = det / np.where(size > 0, size, 1.0)
    floor = np.asarray(floor, dtype=float)
    if floor.ndim or floor:
        sj = _floored(sj, norms.min(axis=-1), floor[..., None] if floor.ndim else floor)
    return sj.min(axis=-1)


def _floored(sj, shortest, floor):
    """``sj`` in proportion to the shortest edge where that is below ``floor`` (a length, or
    one per element; none where it is 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(floor > 0, shortest / np.where(floor > 0, floor, 1.0), 1.0)
    return np.where(sj > 0, sj * np.minimum(ratio, 1.0), sj)


#: Corner, its two neighbours in the triangle, the one across (a pentahedron in LS-DYNA's
#: layout, its distinct nodes in slots 0 1 2 3 4 6: as :mod:`.blockmesh` measures it).
_PENTA = ((0, 4, 1, 3), (1, 0, 4, 2), (4, 1, 0, 6), (3, 2, 6, 0), (2, 6, 3, 1), (6, 3, 2, 4))
_PYRAMID = ((0, 1, 3, 4), (1, 2, 0, 4), (2, 3, 1, 4), (3, 0, 2, 4))
_HEX, _WEDGE, _PYR = 0, 1, 2


def _kinds(cells) -> np.ndarray:
    """0 hexahedron, 1 pentahedron, 2 pyramid (or a tetrahedron) by the distinct nodes."""
    distinct = 1 + (np.diff(np.sort(cells, axis=1), axis=1) != 0).sum(axis=1)
    return np.where(distinct >= 8, _HEX, np.where(distinct == 6, _WEDGE, _PYR))


def _corner_measure(co, table, full, floor) -> np.ndarray:
    out = np.full(len(co), np.inf)
    for at, u, v, w in table:
        e = [co[:, k] - co[:, at] for k in (u, v, w)]
        norms = [np.linalg.norm(x, axis=1) for x in e]
        size = np.prod(norms, axis=0)
        det = np.einsum("ij,ij->i", np.cross(e[0], e[1]), e[2])
        sj = det / np.where(size > 0, size, 1.0) / full
        if np.ndim(floor) or floor:
            sj = _floored(sj, np.min(norms, axis=0), floor)
        out = np.minimum(out, sj)
    return out


def _quality(co, kind, floor: float = 0.0) -> np.ndarray:
    """Scaled Jacobian of the elements ``co`` ``(..., 8, 3)`` of the given ``kind``: the
    worst corner, 1 for a cube, a prism on an equilateral triangle and a regular pyramid."""
    shape = kind.shape
    co, kind = co.reshape(-1, 8, 3), kind.ravel()
    floor = np.asarray(floor, dtype=float)
    if floor.ndim:
        floor = np.broadcast_to(floor, shape).ravel()

    def at(rows):
        return floor[rows] if floor.ndim else floor

    out = np.empty(len(co))
    for k, table, full in ((_WEDGE, _PENTA, np.sqrt(0.75)), (_PYR, _PYRAMID, np.sqrt(0.5))):
        rows = np.flatnonzero(kind == k)
        if len(rows):
            out[rows] = _corner_measure(co[rows], table, full, at(rows))
    rows = np.flatnonzero(kind == _HEX)
    if len(rows) == len(co):
        return _scaled_jacobians(co, floor).reshape(shape)
    out[rows] = _scaled_jacobians(co[rows], at(rows))
    return out.reshape(shape)


class _Engine:
    """Which implementation smooths: the compiled extension's, or Python (``module`` None)."""

    def __init__(self, backend: str | None) -> None:
        if backend not in (None, "python", "rust", "rust:strict"):
            raise ValueError(f"unknown backend {backend!r} "
                             "(None, 'python', 'rust', 'rust:strict')")
        self.strict = backend == "rust:strict"
        self.module = None
        if backend != "python":
            try:
                from HBMToolbox.DynaParser import _dynaparser_rs as mod
            except ImportError:
                mod = None
            if mod is not None and hasattr(mod, "GridSmoother"):
                self.module = mod
            elif self.strict:
                raise RuntimeError("the compiled hexahedral smoothing is not available "
                                   "(build it with DynaParser/_rust/build.sh)")

    def fault(self, exc: BaseException) -> None:
        """A step of the compiled code failed: re-raise what is not a fault of it (a
        cancellation, or any error in a strict run); else go on in Python from here."""
        if type(exc).__name__ != "PanicException" or self.strict:
            raise exc
        logger.warning("compiled hexahedral smoothing failed (%s); smoothing in Python", exc)
        self.module = None


def _surface_of(engine: _Engine, locator):
    """The compiled closest-point structure of ``locator``'s surface (made once)."""
    surface = getattr(locator, "_rust_surface", None)
    if surface is None:
        surface = engine.module.GridSurface(
            np.ascontiguousarray(locator.vertices, dtype=np.float64),
            np.ascontiguousarray(locator.triangles, dtype=np.int64))
        locator._rust_surface = surface
    return surface


class _Smoother:
    def __init__(self, points, cells, surface, boundary_edges, locator, h, engine=None,
                 fixed=None, slide: float = _SLIDE) -> None:
        """``h``: the element size, one or one per node (where the grid is refined);
        ``fixed``: bool per node, nodes that do not move."""
        from scipy import sparse

        self.points, self.cells, self.loc = points.copy(), cells, locator
        self.engine = engine if engine is not None else _Engine("python")
        self._rs = None
        n = len(points)
        self.n = n
        self.h = np.broadcast_to(np.asarray(h, dtype=float), (n,)).copy()
        self.cell_h = self.h[cells].min(axis=1)
        #: How far a surface node may slide: by the grid's size, also where cells are split.
        self.reach = slide * float(self.h.max())
        self.is_surface = np.zeros(n, dtype=bool)
        self.is_surface[surface] = True
        self.anchor = self.points.copy()
        # incident cells of every node, padded
        self.kind = _kinds(cells)
        node = cells.ravel()
        cell = np.repeat(np.arange(len(cells)), 8)
        pair = np.unique(node * len(cells) + cell)                # a node once per cell
        node, cell = pair // len(cells), pair % len(cells)
        counts = np.bincount(node, minlength=n)
        start = np.cumsum(counts) - counts
        pos = np.arange(len(node)) - start[node]
        width = int(counts.max())
        self.inc_cell = np.full((n, width), -1, dtype=np.int64)
        self.inc_cell[node, pos] = cell
        self.valence = counts
        # edges between nodes sharing a hexahedron edge
        pairs = np.concatenate([cells[:, [a, b]] for a, b in
                                ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                 (0, 4), (1, 5), (2, 6), (3, 7))])
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        self.edges = pairs
        ones = np.ones(len(pairs))
        adj = sparse.coo_matrix((np.r_[ones, ones], (np.r_[pairs[:, 0], pairs[:, 1]],
                                                     np.r_[pairs[:, 1], pairs[:, 0]])),
                                shape=(n, n)).tocsr()
        sedge = np.unique(np.sort(boundary_edges, axis=1), axis=0)
        sedge = sedge[sedge[:, 0] != sedge[:, 1]]
        so = np.ones(len(sedge))
        sadj = sparse.coo_matrix((np.r_[so, so], (np.r_[sedge[:, 0], sedge[:, 1]],
                                                  np.r_[sedge[:, 1], sedge[:, 0]])),
                                 shape=(n, n)).tocsr()
        # nodes in groups that share no cell
        cn = sparse.coo_matrix((np.ones(len(node)), (node, cell)), shape=(n, len(cells))).tocsr()
        near = (cn @ cn.T).tocsr()
        self.groups = self._colours(near)
        if fixed is not None:
            self.groups = [g[~fixed[g]] for g in self.groups]
        self._adj, self._sadj, self.sedge = adj, sadj, sedge
        self._lap = None
        self.min_jacobian = float("nan")

    @property
    def lap(self):
        """Per group: its inner nodes and their neighbours, its surface nodes and theirs."""
        if self._lap is None:
            self._lap = []
            for g in self.groups:
                inner = g[~self.is_surface[g]]
                surf = g[self.is_surface[g]]
                self._lap.append((inner, self._adj[inner], surf, self._sadj[surf]))
        return self._lap

    def _compiled(self):
        """The compiled smoother of this mesh, or None when Python is to do the work."""
        if self.engine.module is None:
            return None
        if self._rs is None:
            sizes = np.array([len(g) for g in self.groups], dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
            flat = (np.concatenate(self.groups) if self.groups
                    else np.zeros(0)).astype(np.int64)
            self._rs = self.engine.module.GridSmoother(
                _surface_of(self.engine, self.loc),
                np.ascontiguousarray(self.cells, dtype=np.int64),
                np.ascontiguousarray(self.kind, dtype=np.int64),
                np.ascontiguousarray(self.cell_h, dtype=np.float64),
                np.ascontiguousarray(self.h, dtype=np.float64),
                np.ascontiguousarray(self.is_surface, dtype=np.bool_),
                np.ascontiguousarray(self.anchor, dtype=np.float64), float(self.reach),
                np.ascontiguousarray(self.edges, dtype=np.int64),
                np.ascontiguousarray(self.sedge, dtype=np.int64).reshape(-1, 2), flat, offsets)
        return self._rs

    @staticmethod
    def _colours(near) -> list[np.ndarray]:
        n = near.shape[0]
        rng = np.random.default_rng(12345)
        prio = rng.permutation(n)
        colour = np.full(n, -1, dtype=np.int64)
        indptr, indices = near.indptr, near.indices
        level = 0
        while (colour < 0).any():
            pr = np.where(colour < 0, prio, -1)
            nbmax = np.maximum.reduceat(pr[indices], indptr[:-1])
            pick = (colour < 0) & (prio >= nbmax)
            colour[pick] = level
            level += 1
        return [np.flatnonzero(colour == c) for c in range(level)]

    # --- quality of the cells round nodes -------------------------------------------------
    def _scores(self, nodes, trial=None):
        """(smallest scaled Jacobian, mean) over the cells of each of ``nodes`` -- with
        ``trial`` positions for them, one at a time, the others where they are."""
        few = self.valence[nodes] <= 8
        if few.all() or not few.any():
            return self._scores_of(nodes, trial, 8 if few.all() else self.inc_cell.shape[1])
        low, mean = np.empty(len(nodes)), np.empty(len(nodes))
        for part, width in ((few, 8), (~few, self.inc_cell.shape[1])):
            low[part], mean[part] = self._scores_of(
                nodes[part], None if trial is None else trial[part], width)
        return low, mean

    def _scores_of(self, nodes, trial, width):
        ids = self.inc_cell[nodes, :width]
        valid = ids >= 0
        here = np.where(valid, ids, 0)
        conn = self.cells[here]                                         # (B, M, 8)
        co = self.points[conn]                                          # (B, M, 8, 3)
        if trial is not None:
            co = np.where((conn == nodes[:, None, None])[..., None], trial[:, None, None, :], co)
        sj = _quality(co, self.kind[here], FLOOR * self.cell_h[here])
        low = np.where(valid, sj, np.inf).min(axis=1)
        mean = np.where(valid, sj, 0.0).sum(axis=1) / valid.sum(axis=1)
        return low, mean

    def cell_jacobians(self) -> np.ndarray:
        return _quality(self.points[self.cells], self.kind)

    # --- moves ----------------------------------------------------------------------------
    def _lengths(self) -> np.ndarray:
        e = self.edges
        length = np.linalg.norm(self.points[e[:, 0]] - self.points[e[:, 1]], axis=1)
        total = np.bincount(e[:, 0], weights=length, minlength=self.n) \
            + np.bincount(e[:, 1], weights=length, minlength=self.n)
        count = np.bincount(e[:, 0], minlength=self.n) + np.bincount(e[:, 1], minlength=self.n)
        return total / np.maximum(count, 1)

    def _candidates(self, nodes, surface: bool, lap_target, scale) -> list[np.ndarray]:
        """Trial positions of ``nodes`` (all inner or all surface), a list of arrays."""
        x = self.points[nodes]
        out = []
        for w in (1.0, 0.5, 0.2):
            out.append(x + w * (lap_target - x))
        if surface:
            _, tri, _ = self.loc.nearest(x)
            n = self.loc.normals[tri]
            ax = np.abs(n).argmin(axis=1)
            e = np.zeros_like(n)
            e[np.arange(len(n)), ax] = 1.0
            t1 = np.cross(n, e)
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
            t2 = np.cross(n, t1)
            dirs = (t1, -t1, t2, -t2)
        else:
            z = np.zeros_like(x)
            dirs = tuple(np.where(np.arange(3) == a, s, 0.0) + z
                         for a in range(3) for s in (1.0, -1.0))
        for frac in (0.25, 0.08):
            for d in dirs:
                out.append(x + (frac * scale)[:, None] * d)
        if surface:
            out = [self.loc.nearest(c)[0] for c in out]
        return out

    def sweep(self, optimise: bool, target: float) -> None:
        length = self._lengths()
        for inner, a_in, surf, a_sf in self.lap:
            over(None)                         # a sweep of a large mesh takes its time
            for nodes, adj, is_surf in ((inner, a_in, False), (surf, a_sf, True)):
                if not len(nodes):
                    continue
                deg = np.asarray(adj.sum(axis=1)).ravel()
                has = deg > 0
                nodes, adj, deg = nodes[has], adj[has], deg[has]
                if not len(nodes):
                    continue
                base_low, base_mean = self._scores(nodes)
                if optimise:
                    poor = base_low < target
                    if not poor.any():
                        continue
                    nodes, adj, deg = nodes[poor], adj[poor], deg[poor]
                    base_low, base_mean = base_low[poor], base_mean[poor]
                lap = (adj @ self.points) / deg[:, None]
                if is_surface := is_surf:
                    lap = self.loc.nearest(lap)[0]
                if optimise:
                    cands = self._candidates(nodes, is_surface, lap, length[nodes])
                else:
                    x = self.points[nodes]
                    cands = [x + 0.8 * (lap - x)]
                    if is_surface:
                        cands = [self.loc.nearest(cands[0])[0]]
                best = self.points[nodes].copy()
                best_low, best_f = base_low.copy(), base_low + 0.05 * base_mean
                for cand in cands:
                    low, mean = self._scores(nodes, cand)
                    f = low + 0.05 * mean
                    better = (low >= base_low - 1e-12) & (f > best_f + 1e-12)
                    if is_surface:                     # a node stays near where it started
                        better &= np.linalg.norm(cand - self.anchor[nodes], axis=1) \
                            <= self.reach
                    best[better] = cand[better]
                    best_f = np.where(better, f, best_f)
                    best_low = np.where(better, low, best_low)
                self.points[nodes] = best

    # --- the outer quads' own shape -------------------------------------------------------
    def shape_surface(self, quads, sweeps: int, keep: float = _KEEP_JACOBIAN) -> None:
        """Even out the outer quads on the surface: each surface node goes towards the place
        that makes its incident quads closer to squares, back on the surface. The two
        neighbours of a corner form a diagonal of its ideal square. Each accepted move
        improves the local quad score, keeps incident cells above ``keep`` (or their
        previous local minimum), and limits the distance of face centres to the surface."""
        if self.engine.module is not None:
            try:
                rs = self._compiled()
                self.points = rs.shape(np.ascontiguousarray(self.points),
                                       np.ascontiguousarray(quads, dtype=np.int64), int(sweeps),
                                       float(keep), lambda: over(None))
                return
            except BaseException as exc:
                self.engine.fault(exc)
        quads = quads[(quads != np.roll(quads, -1, axis=1)).all(axis=1)]
        if not len(quads) or sweeps <= 0:
            return
        node = quads.ravel()
        quad = np.repeat(np.arange(len(quads)), 4)
        corner = np.tile(np.arange(4), len(quads))
        order = np.argsort(node, kind="stable")
        node, quad, corner = node[order], quad[order], corner[order]
        counts = np.bincount(node, minlength=self.n)
        start = np.cumsum(counts) - counts
        pos = np.arange(len(node)) - start[node]
        width = int(counts.max())
        inc_q = np.full((self.n, width), -1, dtype=np.int64)
        inc_k = np.zeros((self.n, width), dtype=np.int64)
        inc_q[node, pos] = quad
        inc_k[node, pos] = corner
        groups = [g[(counts[g] > 0) & self.is_surface[g]] for g in self.groups]
        for _ in range(sweeps):
            moved = 0
            for g in groups:
                over(None)
                if not len(g):
                    continue
                q, k = inc_q[g], inc_k[g]
                valid = q >= 0
                qq = quads[np.where(valid, q, 0)]                         # (B, W, 4)
                ring = np.take_along_axis(qq, (k[..., None] + np.arange(1, 4)) % 4, axis=2)
                a, b, c = (self.points[ring[..., j]] for j in range(3))
                x = self.points[g]
                diagonal = c - a
                normal = np.cross(b - x[:, None, :], diagonal)
                norm = np.linalg.norm(normal, axis=-1, keepdims=True)
                normal /= np.where(norm > 0, norm, 1.0)
                square = (a + c + np.cross(normal, diagonal)) / 2
                target = np.where(valid[..., None], square, 0.0).sum(1) / counts[g, None]
                base_q = self._quad_score(quads, q, valid)
                base_low = self._scores(g)[0]
                base_off = np.maximum(self._quad_off(quads, q, valid), _OFF * self.h[g])
                best, best_q = x.copy(), base_q.copy()
                for w in (1.0, 0.5, 0.25):
                    cand = self.loc.nearest(x + w * (target - x))[0]
                    old = self.points[g].copy()
                    self.points[g] = cand
                    cq = self._quad_score(quads, q, valid)
                    off = self._quad_off(quads, q, valid)
                    self.points[g] = old
                    low = self._scores(g, cand)[0]
                    ok = (cq > best_q + 1e-4) & (low >= np.minimum(base_low, keep)) \
                        & (off <= base_off) \
                        & (np.linalg.norm(cand - self.anchor[g], axis=1) <= self.reach)
                    best[ok], best_q[ok] = cand[ok], cq[ok]
                take = best_q > base_q
                moved += int(take.sum())
                self.points[g] = best
            if not moved:
                break

    def _quad_off(self, quads, q, valid) -> np.ndarray:
        """Per row of ``q``: how far the farthest centre of those quads is off the surface (a
        node sliding off a sharp edge or corner cuts it)."""
        c = self.points[quads[np.where(valid, q, 0)]].mean(axis=2)          # (B, W, 3)
        d = self.loc.nearest(c.reshape(-1, 3))[2].reshape(c.shape[:2])
        return np.where(valid, d, 0.0).max(axis=1)

    def _quad_score(self, quads, q, valid) -> np.ndarray:
        """Per row of ``q`` (quads round a node): worst corner mean ratio plus half the
        average. The signed projected area penalises skew and warpage, and the sum of
        squared edge lengths penalises uneven spacing even at a right angle."""
        p = self.points[quads[np.where(valid, q, 0)]]                    # (B, W, 4, 3)
        nxt, prv = np.roll(p, -1, axis=2), np.roll(p, 1, axis=2)
        e1, e2 = nxt - p, prv - p
        normal = np.cross(p[..., 2, :] - p[..., 0, :], p[..., 3, :] - p[..., 1, :])
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-300
        cr = np.einsum("...kj,...j->...k", np.cross(e1, e2), normal)
        squared = np.einsum("...i,...i->...", e1, e1)
        denom = squared + np.roll(squared, 1, axis=2)
        ratio = 2 * cr / np.where(denom > 0, denom, 1.0)
        worst = np.where(valid, ratio.min(axis=-1), np.inf).min(axis=1)
        mean = np.where(valid, ratio.mean(axis=-1), 0.0).sum(axis=1) / valid.sum(axis=1)
        return worst + 0.5 * mean

    def run(self, sweeps: int, max_seconds, t0, laplace: int | None = None) -> None:
        if self.engine.module is not None:
            left = None if max_seconds is None else max_seconds - (time.perf_counter() - t0)
            try:
                rs = self._compiled()
                self.points, self.min_jacobian = rs.run(
                    np.ascontiguousarray(self.points), int(sweeps),
                    None if laplace is None else int(laplace), left, lambda: over(None))
                return
            except BaseException as exc:
                self.engine.fault(exc)
        prev = -np.inf
        still = 0
        for it in range(max(sweeps, 0)):
            over(None)
            if laplace is None or it < laplace:
                self.sweep(False, TARGET_JACOBIAN)
            self.sweep(True, 0.6)
            sj = self.cell_jacobians()
            score = float(sj.min()) + 0.1 * float(sj.mean())
            still = still + 1 if score < prev + 1e-5 else 0
            prev = max(prev, score)
            if still >= 4 and sj.min() > TARGET_JACOBIAN:
                break
            if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
                break
        self.min_jacobian = float(self.cell_jacobians().min())


# ------------------------------------------------------------------------------------------
# pentahedra: outer nodes that crowd together are merged
# ------------------------------------------------------------------------------------------

@dataclass
class _Layers:
    """The mesh as its parts: nodes, core cells, and per boundary quad the inner nodes (on the
    core) and the outer nodes (on the surface); the pillow element of a quad is built from
    them by :meth:`assemble`."""

    points: np.ndarray
    core: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    surface: np.ndarray
    size: np.ndarray

    def assemble(self):
        """``cells``, and for the pillow cells the index of their quad: a hexahedron where the
        outer nodes are different, a pentahedron where two opposite edges have merged, two
        pyramids where one has."""
        quad = np.arange(len(self.outer))
        pillow = np.concatenate([self.inner, self.outer], axis=1)
        eq = self.outer == np.roll(self.outer, -1, axis=1)
        n_eq = eq.sum(axis=1)
        out, owner = [self.core], []

        def take(sel, cells):
            out.append(cells)
            owner.append(quad[sel])

        for sel, cells in ((n_eq == 0, pillow[n_eq == 0]),
                           ((n_eq == 2) & eq[:, 0], pillow[(n_eq == 2) & eq[:, 0]]),
                           ((n_eq == 2) & eq[:, 1],
                            pillow[(n_eq == 2) & eq[:, 1]][:, [1, 2, 3, 0, 5, 6, 7, 4]])):
            take(sel, cells)
        one = n_eq == 1
        if one.any():
            rot = eq[one].argmax(axis=1)
            idx = (np.arange(4)[None, :] + rot[:, None]) % 4
            bottom = np.take_along_axis(self.inner[one], idx, axis=1)
            top = np.take_along_axis(self.outer[one], idx, axis=1)
            apex = top[:, 0]
            pyr = np.concatenate([
                np.stack([bottom[:, 0], bottom[:, 1], bottom[:, 2], bottom[:, 3]]
                         + [apex] * 4, axis=1),
                np.stack([bottom[:, 2], bottom[:, 3], top[:, 3], top[:, 2]] + [apex] * 4, axis=1)])
            wrong = _volumes(self.points, pyr) < 0
            pyr[wrong] = pyr[wrong][:, [0, 3, 2, 1, 4, 5, 6, 7]]
            out.append(pyr)
            owner.append(np.tile(quad[one], 2))
        return np.concatenate(out), np.concatenate(owner)

    @property
    def edges(self) -> np.ndarray:
        return np.concatenate([self.outer[:, [k, (k + 1) % 4]] for k in range(4)])


#: Outer edges of poor pillow elements shorter than this many sizes are merged ...
_SHORT_EDGE = 0.4
#: ... and the opposite edge of an element with one merged edge as well when shorter than this.
_EXTEND_EDGE = 0.65


def _allowed(r) -> bool:
    """Roots ``r`` of the four outer nodes of a pillow element: all different, one edge merged
    (becomes pyramids) or two opposite edges merged (a pentahedron); nothing else."""
    a, b, c, d = r
    if a == c or b == d:
        return False
    n = (a == b) + (b == c) + (c == d) + (d == a)
    return n < 2 or (n == 2 and ((a == b and c == d) or (b == c and d == a)))


class _Merger:
    """Union-find over nodes with the rule that every outer quad stays in one of the allowed
    patterns."""

    def __init__(self, n, quads) -> None:
        self.parent = np.arange(n)
        self.quads = quads
        order = np.argsort(quads.ravel(), kind="stable")
        self.node_quads = {}
        flat = quads.ravel()[order]
        which = order // 4
        cut = np.flatnonzero(np.diff(flat)) + 1
        for nodes, group in zip(np.split(flat, cut), np.split(which, cut), strict=True):
            self.node_quads[int(nodes[0])] = group
        self.members: dict[int, list[int]] = {}

    def find(self, x):
        p = self.parent
        while p[x] != x:
            x = p[x]
        return int(x)

    def roots(self) -> np.ndarray:
        root = self.parent.copy()
        for _ in range(64):
            up = root[root]
            if (up == root).all():
                break
            root = up
        return root

    def merge(self, u, v) -> bool:
        ru, rv = self.find(u), self.find(v)
        if ru == rv:
            return False
        mu = self.members.get(ru, [ru])
        mv = self.members.get(rv, [rv])
        self.parent[rv] = ru
        near = np.unique(np.concatenate([self.node_quads.get(x, np.zeros(0, np.int64))
                                         for x in mu + mv]))
        for q in near:
            if not _allowed([self.find(x) for x in self.quads[q]]):
                self.parent[rv] = rv
                return False
        self.members[ru] = mu + mv
        self.members.pop(rv, None)
        return True


def _pentahedra_only(n, outer, pairs):
    """The merged nodes' roots, with every run of merged edges taken back that does not close
    on itself: a pillow element with one merged outer edge would have seven nodes, which only
    pyramids (or tetrahedra) fill. ``None`` when no merge is left."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    while len(pairs):
        over(None)
        graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                  shape=(n, n))
        root = connected_components(graph, directed=False)[1]
        r = root[outer]
        eq = r == np.roll(r, -1, axis=1)
        k = eq.sum(axis=1)
        good = (k == 0) | ((k == 2) & ((eq[:, 0] & eq[:, 2]) | (eq[:, 1] & eq[:, 3])))
        if good.all():
            return root
        gone = np.unique(r[~good][eq[~good]])
        pairs = pairs[~np.isin(root[pairs[:, 0]], gone)]
    return None


def _collapse(sm: _Smoother, layers: _Layers, qof, loc):
    """Merge the outer nodes of poor pillow elements that crowd together (the body is thin or
    sharp there): hexahedra become pentahedra. Only runs of merged edges that close on
    themselves stay -- where a run would end, the element would need pyramids. ``None`` when
    nothing is to be merged; else the new :class:`_Layers` (at the
    smoother's positions)."""
    layers.points = sm.points.copy()
    pts, outer = layers.points, layers.outer
    bad = np.zeros(len(outer), dtype=bool)
    sj = sm.cell_jacobians()[len(layers.core):]
    np.logical_or.at(bad, qof, sj < TARGET_JACOBIAN)
    nxt = np.roll(outer, -1, axis=1)
    length = np.linalg.norm(pts[outer] - pts[nxt], axis=2)
    size = layers.size[outer].min(axis=1)
    poor = bad[:, None] & (length < _SHORT_EDGE * size[:, None])
    if not poor.any():
        return None
    merger = _Merger(len(pts), outer)

    pairs: list[tuple[int, int]] = []

    def run(rows, cols):
        a, b = outer[rows, cols], nxt[rows, cols]
        order = np.argsort(length[rows, cols])
        done = 0
        for u, v in zip(a[order], b[order], strict=True):
            if merger.merge(int(u), int(v)):
                pairs.append((int(u), int(v)))
                done += 1
        return done

    if not run(*np.nonzero(poor)):
        return None
    for _ in range(40):                                        # run the pentahedra on
        root = merger.roots()[outer]
        eq = root == np.roll(root, -1, axis=1)
        single = eq.sum(axis=1) == 1
        k = eq.argmax(axis=1)
        rows = np.flatnonzero(single)
        cols = (k[rows] + 2) % 4
        keep = length[rows, cols] < _EXTEND_EDGE * size[rows]
        rows, cols = rows[keep], cols[keep]
        if not len(rows) or not run(rows, cols):
            break
    root = _pentahedra_only(len(pts), outer, pairs)
    if root is None:
        return None
    used = np.zeros(len(pts), dtype=bool)
    used[root[np.concatenate([layers.core.ravel(), outer.ravel(), layers.inner.ravel()])]] = True
    new = np.cumsum(used) - 1
    count = np.bincount(root, minlength=len(pts))
    mean = np.stack([np.bincount(root, weights=pts[:, a], minlength=len(pts)) for a in range(3)],
                    axis=1) / np.maximum(count, 1)[:, None]
    moved = np.flatnonzero(used & (count > 1))
    mean[moved] = loc.nearest(mean[moved])[0]
    points = np.where((count > 1)[:, None], mean, pts)[used]
    least = np.full(len(pts), np.inf)
    np.minimum.at(least, root, layers.size)
    surface = np.unique(new[root[layers.surface]])
    return _Layers(points, new[root[layers.core]], new[root[layers.inner]],
                   new[root[outer]], surface, least[used])


# ------------------------------------------------------------------------------------------
# the report
# ------------------------------------------------------------------------------------------

def _report(mesh: SolidMesh, smoother: _Smoother, pillow: _Pillow, quads, n_core, surface, size,
            notes, warn, seconds) -> GridReport:
    sj = smoother.cell_jacobians()
    centre = smoother.points[quads].mean(axis=1)
    deviation = pillow.locator.nearest(centre)[2]
    volumes = _volumes(smoother.points, mesh.cells)
    return _mesh_report(mesh, sj, smoother.kind, volumes, deviation, smoother.h[quads].max(axis=1),
                        n_core, len(quads), surface, size, notes, warn, seconds)


def _mesh_report(mesh, sj, kind, volumes, deviation, local, n_core, n_pillow, surface, size,
                 notes, warn, seconds, sweep_layers=0, regions=0) -> GridReport:
    check = mesh.check()
    volume = float(volumes.sum())
    hexa = kind == _HEX
    below = int((sj < TARGET_JACOBIAN).sum())
    if below:
        warn.append(f"{below} element(s) are below a scaled Jacobian of {TARGET_JACOBIAN} "
                    "(sharp or thin parts of the body: a smaller size helps)")
    if not check.ok:
        warn.append("the mesh fails its check: " + "; ".join(check.findings))
    dev_max = float(deviation.max())
    error = volume / surface - 1.0 if surface else 0.0
    coarse = abs(error) > MAX_VOLUME_ERROR or float(np.quantile(deviation / local, 0.98)) > \
        MAX_DEVIATION
    if coarse:
        warn.append(f"the mesh does not follow the body (volume {error * 100:+.1f} %, faces up "
                    f"to {dev_max / size:.2f} sizes off the surface): the size is too coarse "
                    "for the body, use a smaller one")
    return GridReport(
        size=size, cells=len(mesh.cells), core_cells=n_core, pillow_cells=n_pillow,
        sweep_layers=sweep_layers, regions=regions,
        nodes=len(mesh.points), min_jacobian=float(sj.min()),
        median_jacobian=float(np.median(sj)), cells_below_target=below,
        negative_cells=int(((sj <= 0) | (volumes <= 0)).sum()),
        hexahedra=int(hexa.sum()), pentahedra=int((kind == _WEDGE).sum()),
        pyramids=int((kind == _PYR).sum()),
        min_jacobian_hexahedra=float(sj[hexa].min(initial=1.0)),
        min_jacobian_pentahedra=float(sj[kind == _WEDGE].min(initial=1.0)),
        volume=volume, surface_volume=surface,
        max_deviation=float(deviation.max()), mean_deviation=float(deviation.mean()),
        repairs=notes, warnings=warn, seconds=seconds, ok=check.ok and not coarse)
