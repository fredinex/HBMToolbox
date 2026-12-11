"""Fill a closed shell hull with tetrahedra and put them into the deck.

The mesher (:mod:`.hull`, :mod:`.recover`, :mod:`.refine`) knows points and
triangles only; this module is the way from a deck to it and back. The two
halves are separate, so that a result can be looked at before it is taken:

* :func:`compute_fill` reads the hull, meshes it and checks the result. It
  changes nothing. New nodes are rounded to what a ``*NODE`` card holds *before*
  the check, so what is checked is what a solver will read.
* :meth:`TetFill.apply` writes it: new interior nodes, the tets, and -- when no
  existing part is named -- a part with a section of its own. It refuses before
  changing anything, and puts the deck back if writing fails half way.

:func:`fill_hull` does both. The hull's shells and nodes stay as they are; the
tets share the hull's nodes.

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
from .hull import HullError, PreparedHull, diagnose, prepare, read_hull
from .recover import RecoveryError
from .refine import RefineResult, mesh_hull
from .verify import TetReport, verify_tets

__all__ = ["FillError", "TetFill", "compute_fill", "fill_hull"]

#: The formulation a new section gets: the one-point nodal-pressure tetrahedron.
#: The plain one (10) locks in nearly incompressible material, soft tissue above all.
ELFORM = 13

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

    ``points`` are the hull's nodes (``prepared.node_ids``, in that order) and
    then the new ones, as a ``*NODE`` card holds them; ``tets`` index them.
    ``check`` is the independent check of exactly these numbers and ``mesh`` the
    mesher's own result.
    """

    hull_parts: tuple[int, ...]
    prepared: PreparedHull
    points: np.ndarray
    tets: np.ndarray
    check: TetReport
    mesh: RefineResult
    include: object = None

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
        """How many interior nodes the mesh needs."""
        return len(self.points) - len(self.prepared.points)

    def text(self) -> str:
        c = self.check
        lines = [f"hull of part(s) {', '.join(map(str, self.hull_parts))}: "
                 f"{len(self.prepared)} triangles, volume {self.prepared.volume:.6g}",
                 f"{len(self.tets)} tets, {self.added} new nodes, dihedral angle "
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
              title: str | None = None, accept_quality: bool = False) -> InsertReport:
        """Write the tets into ``deck``; return what was added.

        Parameters
        ----------
        deck : Deck
            The deck the fill was computed from.
        part : int, optional
            An existing solid part the tets join. Without it a new part is made,
            with a ``*SECTION_SOLID`` of its own (ELFORM 13).
        material : int, optional
            The new part's material, which must exist: the hull's is not taken for
            it, as a skin's material is rarely that of what it encloses.
        title : str, optional
            The new part's title.
        accept_quality : bool
            Take a mesh that misses the size or angle asked for. One that is not
            :attr:`sound` is never taken.

        Raises
        ------
        ValueError
            The mesh may not be taken or the hull has changed since (a
            :class:`FillError`), or the target does not fit. The deck is as it was.
        """
        if not self.sound or not (self.ok or accept_quality):
            raise FillError("the mesh did not pass its check:\n" + self.text())
        self._same_hull(deck)
        report = insert_solids(deck, self.points, self.tets, part, material=material,
                               title=title, elform=ELFORM, include=self.include,
                               shared=self.prepared.node_ids, beside=self.hull_parts[0])
        if part is not None:
            elform = deck.solid_section(deck.part(part)["secid"])["elform"]
            if elform != ELFORM:
                report.notes.append(f"part {part} has ELFORM {elform}; {ELFORM} is the usual "
                                    "choice for four-node tets in soft tissue")
        return report

    def _same_hull(self, deck) -> None:
        """Refuse a deck whose hull is not the one that was filled."""
        try:
            now = read_hull(deck, self.hull_parts)
            same = (np.array_equal(now.node_ids, self.prepared.node_ids)
                    and np.array_equal(as_written(now.points),
                                       self.points[:len(now.points)])
                    and np.array_equal(np.sort(now.shell_ids),
                                       np.unique(self.prepared.shell_ids)))
            if same:
                again = prepare(now)
                same = np.array_equal(again.tri_index, self.prepared.tri_index)
        except ValueError:                        # the parts are gone, or no hull any more
            same = False
        if not same:
            raise FillError("the hull has changed since it was filled; compute the fill again")


def compute_fill(deck, hull_parts, *, include=None, max_volume: float | None = None,
                 min_dihedral: float = 10.0, growth: float = 1.3,
                 max_seconds: float | None = None) -> TetFill:
    """Fill the closed hull the shell parts ``hull_parts`` make; change nothing.

    Parameters
    ----------
    deck : Deck
    hull_parts : list of int
        Shell parts that together close one body.
    include : IncludeFile or str, optional
        The file the result is meant for (default: the target part's, else the
        hull's).
    max_volume : float, optional
        Largest tet wanted (length unit cubed). Without it the size grows inward
        from the hull's edge length by ``growth``.
    min_dihedral : float
        Smallest dihedral angle wanted, in degrees. Tets the hull's own shape
        forces below it are listed, not failed.
    max_seconds : float, optional
        Time for the whole meshing. Running out while the mesh is being improved leaves
        a sound mesh of lower quality; running out before there is one raises.

    Returns
    -------
    TetFill
        Also for a mesh that merely misses a quality target; its ``ok`` is false then.

    Raises
    ------
    FillError
        Naming the shells at fault, when the parts do not make one closed, clean
        hull, or the mesher cannot fill it.
    """
    parts = tuple(dict.fromkeys(int(p) for p in np.atleast_1d(hull_parts)))
    if include is not None:
        include = resolve_include(deck, include)
    try:
        hull = read_hull(deck, parts)
    except ValueError as exc:
        raise FillError(str(exc)) from None
    found = diagnose(hull)
    if not found.ok:
        raise FillError(f"part(s) {', '.join(map(str, parts))} do not make one closed hull:\n"
                        + found.text(),
                        sorted({s for f in found.findings for s in f.shell_ids}),
                        sorted({n for f in found.findings for n in f.node_ids}))
    try:
        prepared = prepare(hull)
        mesh = mesh_hull(prepared, max_volume=max_volume, min_dihedral=min_dihedral,
                         growth=growth, max_seconds=max_seconds)
    except (HullError, RecoveryError) as exc:
        raise FillError(f"the hull could not be filled: {exc}",
                        getattr(exc, "shell_ids", ())) from None
    points, tets = _used(as_written(mesh.points), mesh.tets, len(prepared.points))
    check = verify_tets(prepared.tri_index, points, tets,
                        boundary_coords=points[:len(prepared.points)],
                        max_volume=max_volume, min_dihedral=min_dihedral, constrained=True,
                        shell_ids=prepared.shell_ids)
    return TetFill(parts, prepared, points, tets, check, mesh, include)


def _used(points: np.ndarray, tets: np.ndarray, hull: int):
    """Without the new points no tet uses: the refinement takes some out of the mesh again."""
    keep = np.zeros(len(points), dtype=bool)
    keep[:hull] = True
    keep[tets] = True
    return points[keep], (np.cumsum(keep) - 1)[tets]


def fill_hull(deck, hull_parts, part: int | None = None, *, material: int | None = None,
              title: str | None = None, accept_quality: bool = False,
              **options) -> InsertReport:
    """Fill a closed shell hull with tets in one step: :func:`compute_fill` (which takes
    ``options``) and :meth:`TetFill.apply`. The target is checked before the meshing."""
    hull_parts = [int(p) for p in np.atleast_1d(hull_parts)]
    check_target(deck, part, material=material, title=title, include=options.get("include"),
                 beside=hull_parts[0])
    return compute_fill(deck, hull_parts, **options).apply(
        deck, part, material=material, title=title, accept_quality=accept_quality)
