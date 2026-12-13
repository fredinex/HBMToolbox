"""Fill a closed shell hull with tetrahedra and put them into the deck.

The mesher (:mod:`.hull`, :mod:`.remesh`, :mod:`.recover`, :mod:`.refine`) knows points and
triangles only; this module is the way from a deck to it and back. The two
halves are separate, so that a result can be looked at before it is taken:

* :func:`compute_fill` reads the hull, meshes it and checks the result. It
  changes nothing. New nodes are rounded to what a ``*NODE`` card holds *before*
  the check, so what is checked is what a solver will read.
* :meth:`TetFill.apply` writes it: new interior nodes, the tets, and -- when no
  existing part is named -- a part with a section of its own. It refuses before
  changing anything, and puts the deck back if writing fails half way.

:func:`fill_hull` does both. The hull's shells and nodes stay as they are.

Two ways to the size of the elements. Without ``size`` the tets stand on the hull's own
triangles and share its nodes, so they are as big as its shells. With ``size`` the surface
is meshed anew first, in triangles of that edge length (:mod:`.remesh`), and the body is
filled from there at the same size; the tets then have nodes of their own.
:func:`compute_body` does the second for a surface that is in no deck.

Examples
--------
>>> from HBMToolbox import DynaParser
>>> deck = DynaParser.Deck()
>>> _ = deck.add_nodes({i + 1: [10.0 * (i & 1), 10.0 * (i >> 1 & 1), 10.0 * (i >> 2)]
...                     for i in range(8)})
>>> _ = deck.add_material_elastic(1)
>>> _ = deck.add_shell_section(1)
>>> _ = deck.add_part(1, "skin", secid=1, mid=1)
>>> for i, quad in enumerate([(1, 2, 4, 3), (5, 6, 8, 7), (1, 2, 6, 5),
...                           (3, 4, 8, 7), (1, 3, 7, 5), (2, 4, 8, 6)]):
...     _ = deck.add_element_shell(i + 1, 1, quad)
>>> report = fill_hull(deck, [1], material=1, title="cube")
>>> report.part, deck.part_element_family(report.part)
(2, 'solid')
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .._newmesh import (
    InsertError,
    InsertReport,
    as_written,
    check_target,
    insert_solids,
    resolve_include,
)
from ._clock import phase, reporting
from .hull import Hull, HullError, PreparedHull, diagnose, prepare, read_hull
from .recover import RecoveryError
from .refine import RefineResult, Tuning, mesh_hull
from .remesh import SurfaceMesh, remesh_surface
from .verify import TetReport, verify_tets

__all__ = ["FillError", "TetFill", "compute_body", "compute_fill", "fill_hull"]

#: The formulation a new section gets: the one-point nodal-pressure tetrahedron.
#: The plain one (10) locks in nearly incompressible material, soft tissue above all.
ELFORM = 13

#: Spacing of the points started with inside a body meshed to a size, in sizes: the
#: edges inside then come out as long as those of the surface.
_CORE = 0.95

#: The checks of a :class:`~.verify.TetReport` that say the mesh is a mesh at all;
#: the others (size, angle) are wishes a caller may waive.
_GEOMETRIC = ("boundary", "connectivity", "geometry", "volume")


class FillError(InsertError):
    """The hull could not be filled, or the result may not go into the deck.

    ``shell_ids`` / ``node_ids``: what is to blame in the hull, where that is known.
    The deck is as it was.
    """

    def __init__(self, message: str, shell_ids=(), node_ids=()) -> None:
        super().__init__(message)
        self.shell_ids = tuple(int(i) for i in shell_ids)
        self.node_ids = tuple(int(i) for i in node_ids)


@dataclass
class TetFill:
    """A hull filled with tets, checked, not yet in the deck (see :func:`compute_fill`).

    ``points`` are the nodes of the surface that was filled (``prepared``) and then those
    inside, as a ``*NODE`` card holds them; ``tets`` index them. ``check`` is the
    independent check of exactly these numbers and ``mesh`` the mesher's own result.
    ``surface`` is the new surface mesh when a size was asked for, and ``source`` the
    hull in the deck (None for a body that is in none); without a size that is
    ``prepared`` itself, and the tets share its nodes. ``given`` is the surface before it
    was meshed anew.
    """

    hull_parts: tuple[int, ...]
    prepared: PreparedHull
    points: np.ndarray
    tets: np.ndarray
    check: TetReport
    mesh: RefineResult
    include: object = None
    surface: SurfaceMesh | None = None
    source: PreparedHull | None = None
    given: PreparedHull | None = None

    @property
    def sound(self) -> bool:
        """The tets fill exactly the hull, without gap, overlap or inverted element."""
        return all(self.check[name].passed for name in _GEOMETRIC)

    @property
    def ok(self) -> bool:
        """Sound, and the size and angle asked for are met."""
        return self.sound and self.check.ok

    @property
    def added(self) -> int:
        """How many new nodes the mesh needs."""
        return len(self.points) - len(self._shared)

    @property
    def _shared(self) -> np.ndarray:
        """Ids of the deck's nodes the tets stand on: the first of ``points``."""
        return (self.source.node_ids if self.surface is None and self.source is not None
                else np.zeros(0, dtype=np.int64))

    def edge_lengths(self) -> np.ndarray:
        """Length of every edge of the tets, each once."""
        e = np.concatenate([self.tets[:, [i, j]] for i in range(4) for j in range(i)])
        e = np.unique(np.sort(e, axis=1), axis=0)
        return np.linalg.norm(self.points[e[:, 0]] - self.points[e[:, 1]], axis=1)

    def text(self) -> str:
        c = self.check
        given = self.given or self.prepared
        name = (f"hull of part(s) {', '.join(map(str, self.hull_parts))}" if self.hull_parts
                else "given surface")
        lines = [f"{name}: {len(given)} triangles, volume {given.volume:.6g}"]
        if self.surface is not None:
            lines.append(self.surface.text())
        e = self.edge_lengths()
        lines += [f"{len(self.tets)} tets, {self.added} new nodes, edges {e.min():.3g} to "
                  f"{e.max():.3g} (median {np.median(e):.3g}), dihedral angle "
                  f"{c.min_dihedral:.1f} to {c.max_dihedral:.1f} deg, smallest height "
                  f"{c.min_length:.4g} ({self.mesh.seconds:.1f} s)"]
        forced = 0 if c.constrained is None else len(c.constrained.constrained)
        if forced:
            lines.append(f"{forced} tet(s) below the angle limit are forced by "
                         "the hull's own shape")
        if not self.ok:
            lines += [f"NOT MET -- {x.name}: {x.message}"
                      for x in c.checks.values() if not x.passed]
            lines.append(f"the mesher stopped: {self.mesh.message}")
        lines += [f"hull: {w.message}" for w in self.prepared.warnings]
        return "\n".join(lines)

    # -- into the deck ---------------------------------------------------------------

    def apply(self, deck, part: int | None = None, *, material: int | None = None,
              title: str | None = None, accept_quality: bool = False,
              elform: int = ELFORM, ids_from=None) -> InsertReport:
        """Write the tets into ``deck``; return what was added.

        Parameters
        ----------
        deck : Deck
            The deck the fill was computed from; any deck for :func:`compute_body`.
        part : int, optional
            An existing solid part the tets join. Without it a new part is made,
            with a ``*SECTION_SOLID`` of its own (``elform``, 13 by default).
        material : int, optional
            The new part's material, which must exist: the hull's is not taken for
            it, as a skin's material is rarely that of what it encloses.
        title : str, optional
            The new part's title.
        accept_quality : bool
            Take a mesh that misses the size or angle asked for. One that is not
            :attr:`sound` is never taken.
        ids_from : int or dict, optional
            Where the new node and element ids begin (one number for both, or
            ``{"node": ..., "element": ...}``): the lowest free ones from there on.

        Raises
        ------
        ValueError
            The mesh may not be taken or the hull has changed since (a
            :class:`FillError`), or the target does not fit. The deck is as it was.
        """
        if not self.sound or not (self.ok or accept_quality):
            raise FillError("the mesh did not pass its check:\n" + self.text())
        if self.source is not None:
            self._same_hull(deck)
        report = insert_solids(deck, self.points, self.tets, part, material=material,
                               title=title, elform=elform, include=self.include,
                               shared=self._shared, ids_from=ids_from,
                               beside=self.hull_parts[0] if self.hull_parts else None)
        if self.surface is not None and self.hull_parts:
            report.notes.append(
                f"the shells of part(s) {', '.join(map(str, self.hull_parts))} keep their own "
                "mesh and share no node with the tets: tie them (a contact) or delete them")
        if part is not None:
            has = deck.solid_section(deck.part(part)["secid"])["elform"]
            if has != ELFORM:
                report.notes.append(f"part {part} has ELFORM {has}; {ELFORM} is the usual "
                                    "choice for four-node tets in soft tissue")
        return report

    def _same_hull(self, deck) -> None:
        """Refuse a deck whose hull is not the one that was filled."""
        was = self.source
        try:
            now = read_hull(deck, self.hull_parts)
            same = (np.array_equal(now.node_ids, was.node_ids)
                    and np.array_equal(as_written(now.points), as_written(was.points))
                    and np.array_equal(np.sort(now.shell_ids), np.unique(was.shell_ids)))
            if same:
                same = np.array_equal(prepare(now).tri_index, was.tri_index)
        except ValueError:                        # the parts are gone, or no hull any more
            same = False
        if not same:
            raise FillError("the hull has changed since it was filled; compute the fill again")


def compute_fill(deck, hull_parts, *, size: float | None = None, include=None,
                 max_volume: float | None = None, min_dihedral: float = 10.0,
                 growth: float = 1.3, max_seconds: float | None = None, progress=None) -> TetFill:
    """Fill the closed hull the shell parts ``hull_parts`` make; change nothing.

    Parameters
    ----------
    deck : Deck
    hull_parts : list of int
        Shell parts that together close one body.
    size : float, optional
        Edge length of the elements wanted. The surface is meshed anew in triangles of
        that size first -- sharp edges kept, nodes on the given shells, smaller triangles
        where it bends tightly -- and the body filled from there. The tets then share no
        node with the shells. Without it they stand on the shells as they are.
    include : IncludeFile or str, optional
        The file the result is meant for (default: the target part's, else the
        hull's).
    max_volume : float, optional
        Largest tet wanted (length unit cubed). Without it, and without ``size``, the
        size grows inward from the hull's edge length by ``growth``.
    min_dihedral : float
        Smallest dihedral angle wanted, in degrees. Tets the hull's own shape
        forces below it are listed, not failed.
    max_seconds : float, optional
        Time for the whole meshing. Running out while the mesh is being improved leaves
        a sound mesh of lower quality; running out before there is one raises.
    progress : callable, optional
        ``progress(text)`` is told what is being done, many times a second. What it raises
        ends the meshing (a cancel); nothing is changed by that.

    Returns
    -------
    TetFill
        Also for a mesh that merely misses a quality target; its ``ok`` is false then.

    Raises
    ------
    FillError
        Naming the shells at fault, when the parts do not make one closed, clean
        hull, the surface crosses itself when meshed to ``size`` (which is then too
        coarse for a thin place), or the mesher cannot fill it.
    """
    parts = tuple(dict.fromkeys(int(p) for p in np.atleast_1d(hull_parts)))
    if include is not None:
        include = resolve_include(deck, include)
    try:
        hull = read_hull(deck, parts)
    except ValueError as exc:
        raise FillError(str(exc)) from None
    prepared = _closed(hull, f"part(s) {', '.join(map(str, parts))} do not make one closed "
                             "hull")
    with reporting(progress):
        fill = _fill(prepared, size, max_volume, min_dihedral, growth, max_seconds)
    fill.hull_parts, fill.include, fill.source = parts, include, prepared
    return fill


def compute_body(points, faces, size: float, *, include=None, max_volume: float | None = None,
                 min_dihedral: float = 10.0, growth: float = 1.3,
                 max_seconds: float | None = None, progress=None) -> TetFill:
    """Fill a closed surface that is in no deck with tets of edge length ``size``.

    ``points`` ``(n, 3)``, ``faces`` ``(m, 3)`` triangles or ``(m, 4)`` quads (a triangle
    with its last index repeated), in any winding: a body made with :mod:`..blockmesh`
    (its ``points`` and ``skin()``), or a surface read from elsewhere. First the surface
    mesh, then the tets; the rest as in :func:`compute_fill`.

    Examples
    --------
    >>> from HBMToolbox.Tools import blockmesh
    >>> block = blockmesh.extrude(blockmesh.grid([0, 20], [0, 10]), 10, 1)
    >>> fill = compute_body(block.points, block.skin(), size=5)
    >>> fill.ok, round(fill.surface.volume, 6)
    (True, 2000.0)
    """
    prepared = _closed(_hull(points, faces), "the surface is not one closed hull")
    with reporting(progress):
        fill = _fill(prepared, size, max_volume, min_dihedral, growth, max_seconds)
    fill.include = include
    return fill


def _hull(points, faces) -> Hull:
    """A surface given as arrays, as if it were shells 1, 2, ... of a deck."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] not in (3, 4) or not len(faces):
        raise FillError("faces are rows of three or four point indices")
    if faces.shape[1] == 3:
        faces = faces[:, [0, 1, 2, 2]]
    points = np.asarray(points, dtype=float)
    if faces.min() < 0 or faces.max() >= len(points):
        raise FillError("a face refers to a point outside the surface point array")
    used, faces = np.unique(faces, return_inverse=True)
    return Hull(node_ids=used + 1, points=points[used],
                faces=faces.reshape(-1, 4), shell_ids=np.arange(1, len(faces.reshape(-1, 4)) + 1),
                part_ids=np.ones(len(faces.reshape(-1, 4)), dtype=np.int64))


def _closed(hull: Hull, blame: str) -> PreparedHull:
    found = diagnose(hull)
    if not found.ok:
        raise FillError(f"{blame}:\n{found.text()}",
                        sorted({s for f in found.findings for s in f.shell_ids}),
                        sorted({n for f in found.findings for n in f.node_ids}))
    try:
        return prepare(hull)
    except HullError as exc:
        raise FillError(f"{blame}: {exc}") from None


def _fill(given: PreparedHull, size, max_volume, min_dihedral, growth, max_seconds, *,
          inner: float | None = None) -> TetFill:
    """The surface mesh, if a size is asked for, the tets, and their check. ``inner``: a
    size for the tets inside a surface that is kept as it is."""
    prepared, surface = given, None
    tuning = None if inner is None else Tuning(core=_CORE * float(inner))
    start = time.perf_counter()
    if size is not None:
        phase("Meshing the surface")
        try:
            surface = remesh_surface(given.points, given.tri_index, size,
                                     max_seconds=max_seconds)
        except (ValueError, TimeoutError) as exc:
            raise FillError(f"the surface could not be meshed: {exc}") from None
        surface.points = as_written(surface.points)
        hull = _hull(surface.points, surface.tri)
        found = diagnose(hull)
        if not found.ok:
            kinds = ", ".join(sorted(found.kinds()))
            raise FillError(f"size {size:g} is too coarse for this body: its surface, meshed "
                            f"that way, is no clean hull any more ({kinds}). "
                            "Take a size nearer to its smallest thickness")
        prepared = prepare(hull)
        tuning = Tuning(core=_CORE * float(size))
        if max_seconds is not None:
            max_seconds = max(0.0, max_seconds - (time.perf_counter() - start))
    phase("Filling the body")
    try:
        mesh = mesh_hull(prepared, max_volume=max_volume, min_dihedral=min_dihedral,
                         growth=growth, max_seconds=max_seconds, tuning=tuning)
    except (HullError, RecoveryError) as exc:
        raise FillError(f"the hull could not be filled: {exc}",
                        getattr(exc, "shell_ids", ()) if surface is None else ()) from None
    mesh.seconds = time.perf_counter() - start
    phase("Checking the mesh")
    points, tets = _used(as_written(mesh.points), mesh.tets, len(prepared.points))
    check = verify_tets(prepared.tri_index, points, tets,
                        boundary_coords=as_written(prepared.points),
                        max_volume=max_volume, min_dihedral=min_dihedral, constrained=True,
                        shell_ids=prepared.shell_ids)
    return TetFill((), prepared, points, tets, check, mesh, surface=surface, given=given)


def _used(points: np.ndarray, tets: np.ndarray, hull: int):
    """Without the new points no tet uses: the refinement takes some out of the mesh again."""
    keep = np.zeros(len(points), dtype=bool)
    keep[:hull] = True
    keep[tets] = True
    return points[keep], (np.cumsum(keep) - 1)[tets]


def fill_hull(deck, hull_parts, part: int | None = None, *, material: int | None = None,
              title: str | None = None, accept_quality: bool = False, ids_from=None,
              **options) -> InsertReport:
    """Fill a closed shell hull with tets in one step: :func:`compute_fill` (which takes
    ``options``) and :meth:`TetFill.apply`. The target is checked before the meshing."""
    hull_parts = [int(p) for p in np.atleast_1d(hull_parts)]
    check_target(deck, part, material=material, title=title, include=options.get("include"),
                 beside=hull_parts[0])
    return compute_fill(deck, hull_parts, **options).apply(
        deck, part, material=material, title=title, accept_quality=accept_quality,
        ids_from=ids_from)
