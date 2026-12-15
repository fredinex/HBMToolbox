"""HBMToolbox.Tools.mass -- mass, centre of gravity and inertia properties.

:class:`MassProperties` sums a deck's mass and where it sits: the total mass,
centre of gravity and inertia tensor of the whole model and of each part. It is
what HBM mass-scaling to a target percentile needs -- the number you are trying
to hit, and the CoG/inertia you must not move while hitting it.

What contributes
----------------
* **Solids** -- density x element volume (the signed hex volume via the
  divergence theorem, so tets/wedges stored as collapsed hexes are correct too).
  A ten-node tet is weighed on its four corners: exact for straight edges, the
  chord tetrahedron's mass, centroid and inertia for curved ones.
* **Shells** -- (density x thickness + non-structural ``MAREA``) x area. The
  thickness is the element's own ``*ELEMENT_SHELL_THICKNESS`` if present, else
  its ``*SECTION_SHELL`` (``THKSCL``-scaled) nodal mean, and a ``*NODE_THICKNESS``
  (plain, ``_SET``, ``_GENERATE``) replaces the value at its nodes before the
  mean is taken. A composite's plies are scaled to fit the overridden thickness.
* **Thick shells** -- ``*ELEMENT_TSHELL`` is the 8-node brick, weighed like a
  solid. A ``_COMPOSITE`` stack's plies are proportions of the thickness, so its
  density is their thickness-weighted mean (a ply whose material has no density
  leaves the element unmeasured).
* **Seat belts** -- a 2-node ``*ELEMENT_SEATBELT``: ``MPUL`` of the part's
  ``*MAT_SEATBELT`` x element length, a uniform rod. A belt without ``MPUL`` and a
  4-node (shell) belt, whose ``*MAT_SEATBELT_2D`` has no density, are skipped.
* **Beams / trusses** -- density x cross-section x length (+ non-structural
  ``NSM`` per length). The section area comes from ``*SECTION_BEAM``: the ``A``
  of a resultant/truss beam, ``TS x TT`` of an integrated one, or the ``VOL`` of
  a discrete beam directly.
* **Discrete point masses** -- ``*ELEMENT_MASS`` (a mass at a node),
  ``*ELEMENT_MASS_NODE_SET`` (a mass shared equally over a node set) and
  ``*ELEMENT_MASS_PART`` / ``_SET`` (mass added to a part, ``ADDMASS`` or an
  ``FINMASS`` target).
* **Discrete inertias** -- ``*ELEMENT_INERTIA`` (+ ``_OFFSET``): a tensor, and
  optionally a mass, at a node. It belongs to no part, so it is reported as
  :attr:`MassReport.discrete` and counted in the total of an unfiltered run; a
  run restricted to ``parts`` leaves it out, being outside every selection.

The model
---------
Each structural element contributes its mass at its own centroid *and* its
second moment about that centroid, both integrated exactly over the element's
geometry: a solid over the tetrahedra its faces span with a reference point, a
shell over its two triangles (plus the ``m t^2 / 12`` of its thickness about its
normal), a beam as a uniform rod along its axis. The CoG and the inertia tensor
are therefore exact for straight-edged elements of uniform density, not an
approximation that only a fine mesh makes good. ``*ELEMENT_MASS_PART`` added
mass is distributed in proportion to a part's existing mass, so it leaves the
part's CoG where it was and scales its inertia -- LS-DYNA's mass-weighted
default.

This is the continuum body. LS-DYNA itself lumps each element's mass onto its
nodes, so its own figures for a coarse mesh (a rigid body's inertia in
``d3hsp``, say) sit slightly apart from these.

Anything that cannot be measured -- an element whose nodes the deck does not
define, a part with no density, a beam whose section area is unknown -- is
recorded in the report's :attr:`~.CheckReport.skipped` list rather than dropped,
so a total is never quietly missing mass it was pointed at. So is any
``*ELEMENT_`` keyword this module does not weigh (``*ELEMENT_SPH``, ...), once
per keyword block; springs and dampers (``*ELEMENT_DISCRETE``), plot lines,
seat-belt hardware (accelerometer, sensor, retractor, pretensioner, slipring),
pulleys and lancing carry no mass and are not reported.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import MassProperties

    report = MassProperties(read("model.k")).run()
    print(report.summary())
    print(report.total.mass, report.total.cog)
    torso = report.parts[12]           # per-part BodyMass
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from ..DynaParser import Deck
from ..DynaParser.core.generic import GenericKeyword
from ..DynaParser.keywords.element import (
    ElementBeamKeyword,
    ElementInertiaKeyword,
    ElementMassKeyword,
    ElementMassNodeSetKeyword,
    ElementMassPartKeyword,
    ElementSeatbeltKeyword,
    ElementShellKeyword,
    ElementSolidKeyword,
    ElementTshellKeyword,
)
from ..DynaParser.keywords.part import PartCompositeKeyword
from ..DynaParser.keywords.section import SectionBeamKeyword, SectionShellKeyword
from ._parameters import ParameterReader
from .report import CheckReport
from .thickness import node_thickness_overrides

#: The 6 outward-wound faces of an 8-node hex (matches ``quality._HEX_FACES`` and
#: ``kriging._HEX_FACES``); the divergence-theorem volume sum relies on the winding.
_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
              (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

#: The six independent entries of a symmetric 3x3, as ``(row, column)`` pairs.
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

#: Element keywords that carry no mass of their own (springs and dampers, plot
#: lines, the seat-belt hardware, pulleys, lancing): prefixes of the keyword name.
#: Any *other* ``*ELEMENT_`` keyword this module does not weigh is reported.
_MASSLESS_ELEMENTS = (
    "*ELEMENT_DISCRETE", "*ELEMENT_PLOTEL", "*ELEMENT_BEAM_PULLEY",
    "*ELEMENT_SEATBELT_", "*ELEMENT_LANCING",
)

#: ELFORM values of ``*SECTION_BEAM`` whose card 2 carries a cross-section ``A``.
_BEAM_AREA_ELFORMS = frozenset({2, 3, 12, 13})


@dataclass(frozen=True)
class BodyMass:
    """The mass, CoG and inertia of one body (a part, or the whole model).

    Attributes
    ----------
    mass : float
        Total mass, in the model's mass unit.
    cog : numpy.ndarray
        ``(3,)`` centre of gravity.
    inertia : numpy.ndarray
        ``(3, 3)`` inertia tensor **about the CoG**, in the global axes. Use
        :meth:`inertia_about` for the tensor about another point.
    """

    mass: float
    cog: np.ndarray
    inertia: np.ndarray

    @property
    def principal_moments(self) -> np.ndarray:
        """The three principal moments of inertia (eigenvalues, ascending)."""
        return np.linalg.eigvalsh(self.inertia)

    @property
    def principal_axes(self) -> np.ndarray:
        """The principal axes as the columns of a ``(3, 3)`` matrix (eigenvectors
        of :attr:`inertia`, ordered to match :attr:`principal_moments`)."""
        return np.linalg.eigh(self.inertia)[1]

    def inertia_about(self, point) -> np.ndarray:
        """The inertia tensor about ``point`` (parallel-axis from the CoG)."""
        r = self.cog - np.asarray(point, dtype=float)
        return self.inertia + self.mass * (float(r @ r) * np.eye(3) - np.outer(r, r))

    def __str__(self) -> str:
        x, y, z = self.cog
        return (f"mass={self.mass:.6g}  cog=({x:.5g}, {y:.5g}, {z:.5g})  "
                f"principal I={np.array2string(self.principal_moments, precision=4)}")


def _triangle_moments(qi, qj, qk):
    """Raw moments of the triangles ``(qi, qj, qk)``, each a tuple of three
    contiguous ``(M,)`` coordinate arrays (component-major, which is what keeps
    this fast on a full HBM).

    Returns ``(n, s, sym)``: the cross product ``qj x qk`` (its dot with ``qi``
    is six times a tetrahedron's volume, and ``(qj - qi) x (qk - qi)`` is twice a
    triangle's vector area), the vertex sum, and ``sum of v v^T`` over the three
    vertices *and* their sum as the six entries in :data:`_SYM` order -- the
    bracket both the tetrahedron and the triangle second-moment formulas share.
    """
    s = tuple(qi[c] + qj[c] + qk[c] for c in range(3))
    sym = [qi[r] * qi[c] + qj[r] * qj[c] + qk[r] * qk[c] + s[r] * s[c]
           for r, c in _SYM]
    return s, sym


def _unpack(sym: np.ndarray) -> np.ndarray:
    """``(M, 6)`` entries in :data:`_SYM` order -> the ``(M, 3, 3)`` matrices."""
    out = np.empty((len(sym), 3, 3))
    for col, (i, j) in enumerate(_SYM):
        out[:, i, j] = out[:, j, i] = sym[:, col]
    return out


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


class _Accum:
    """Running moments for one body: mass, first and second moments.

    ``s1`` / ``trace`` / ``s2`` are the point-mass moments of each contribution
    at its own centroid; ``local`` sums each contribution's second moment *about
    that centroid* (``integral of r r^T dm``), which is what a point mass lacks.
    """

    __slots__ = ("mass", "s1", "trace", "s2", "local")

    def __init__(self) -> None:
        self.mass = 0.0
        self.s1 = np.zeros(3)          # sum m * c
        self.trace = 0.0               # sum m * (c . c)
        self.s2 = np.zeros((3, 3))     # sum m * (c outer c)
        self.local = np.zeros((3, 3))  # sum of second moments about own centroids

    def add(self, m: np.ndarray, c: np.ndarray, local: np.ndarray | None = None) -> None:
        """Add masses ``m`` (``(K,)``) at centroids ``c`` (``(K, 3)``), each with
        its second moment about its centroid ``local`` (``(K, 3, 3)``, optional)."""
        if len(m) == 0:
            return
        self.mass += float(m.sum())
        self.s1 += (m[:, None] * c).sum(0)
        self.trace += float((m * (c * c).sum(1)).sum())
        self.s2 += np.einsum("k,ki,kj->ij", m, c, c)
        if local is not None:
            self.local += local.sum(0)

    def scale(self, factor: float) -> None:
        """Scale every moment by ``factor`` (add mass co-located with the current)."""
        self.mass *= factor
        self.s1 *= factor
        self.trace *= factor
        self.s2 *= factor
        self.local *= factor

    def merge(self, other: _Accum) -> None:
        self.mass += other.mass
        self.s1 += other.s1
        self.trace += other.trace
        self.s2 += other.s2
        self.local += other.local

    def body(self) -> BodyMass:
        """Finalise to a :class:`BodyMass` (CoG + inertia about the CoG)."""
        spin = np.trace(self.local) * np.eye(3) - self.local
        if self.mass <= 0.0:
            # a massless *ELEMENT_INERTIA still has its tensor, just no CoG
            return BodyMass(0.0, np.zeros(3), spin)
        cog = self.s1 / self.mass
        inertia_origin = self.trace * np.eye(3) - self.s2
        # parallel axis: I_cog = I_origin - I(total mass at the CoG)
        inertia_cog = inertia_origin - self.mass * (
            float(cog @ cog) * np.eye(3) - np.outer(cog, cog))
        return BodyMass(self.mass, cog, inertia_cog + spin)

    @property
    def empty(self) -> bool:
        return self.mass <= 0.0 and not self.local.any()


@dataclass
class MassReport(CheckReport):
    """The result of :meth:`MassProperties.run`.

    :attr:`total` is the whole model (or the selected parts); :attr:`parts` maps
    each part id to its own :class:`BodyMass`. Elements/parts that could not be
    measured are in :attr:`~.CheckReport.skipped` (so :attr:`~.CheckReport.complete`
    is then False), never folded silently into the totals.
    """

    total: BodyMass = field(
        default_factory=lambda: BodyMass(0.0, np.zeros(3), np.zeros((3, 3))))
    parts: dict[int, BodyMass] = field(default_factory=dict)
    #: What ``*ELEMENT_INERTIA`` adds, which belongs to no part (``None`` when the
    #: deck has none, or the run was restricted to ``parts``).
    discrete: BodyMass | None = None
    #: Remarks on how the deck was read -- ``*NODE_THICKNESS_GENERATE`` rows that
    #: could not be applied.
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if any mass was found. (Not "the model is complete" -- that is
        :attr:`~.CheckReport.complete`.)"""
        return self.total.mass > 0.0

    def heaviest(self, n: int = 10) -> list[tuple[int, BodyMass]]:
        """The ``n`` heaviest parts as ``(pid, BodyMass)``, descending by mass."""
        return sorted(self.parts.items(), key=lambda kv: kv[1].mass, reverse=True)[:n]

    def summary(self) -> str:
        """A one-block textual summary of the report."""
        header = f"mass properties: {len(self.parts)} part(s), total {self.total}"
        if not self.complete:
            header += f"\n  ({self.coverage()})"
        for note in self.notes:
            header += f"\n  note: {note}"
        return header


class MassProperties:
    """Mass / CoG / inertia of a deck, per part and per model.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to weigh.
    parts : sequence of int, optional
        Restrict the calculation to these part ids; ``None`` (default) weighs the
        whole model. The report's :attr:`~MassReport.total` then covers only the
        selected parts.
    """

    def __init__(self, deck: Deck, *, parts: Sequence[int] | None = None) -> None:
        if not isinstance(deck, Deck):
            raise TypeError("MassProperties expects a Deck")
        self.deck = deck
        self.graph = deck.graph
        self._parts = None if parts is None else {int(p) for p in parts}
        # A "&parameter" in a field is resolved through this reader (the table
        # built once). One that cannot be is missing data: what needs it is left
        # unmeasured, and the report's notes name the parameter.
        self._reader = ParameterReader(deck)
        ids, xyz = deck.geometry.node_coordinate_table()
        order = np.argsort(ids, kind="stable")
        self._nid_sorted = ids[order]
        self._xyz_sorted = xyz[order]
        #: The same, one contiguous row per component: what the solids gather
        #: from, node-major (:meth:`_brick_coords`).
        self._xyz_rows = np.ascontiguousarray(self._xyz_sorted.T)
        self._shell_sections = self._shell_section_props()
        self._beam_sections = self._beam_section_props()
        self._density_cache: dict[int, float] = {}
        # *NODE_THICKNESS: sorted node ids and their thickness (empty = none)
        overrides, self._override_notes = node_thickness_overrides(deck, self._reader)
        ids = np.fromiter(overrides, np.int64, len(overrides))
        order = np.argsort(ids)
        self._ov_ids = ids[order]
        self._ov_vals = np.fromiter(overrides.values(), float, len(overrides))[order]

    # -- public ---------------------------------------------------------------
    def run(self) -> MassReport:
        """Weigh the deck and return a :class:`MassReport`."""
        report = MassReport(notes=list(self._override_notes))
        store: dict[int, _Accum] = {}
        for kw in self.deck.keywords:
            if not len(getattr(kw, "table", ())):
                continue
            if isinstance(kw, ElementSolidKeyword):
                self._add_solids(kw, store, report)
            elif isinstance(kw, ElementTshellKeyword):
                self._add_tshells(kw, store, report)
            elif isinstance(kw, ElementSeatbeltKeyword):
                self._add_seatbelts(kw, store, report)
            elif isinstance(kw, ElementShellKeyword):
                self._add_shells(kw, store, report)
            elif isinstance(kw, ElementBeamKeyword):
                self._add_beams(kw, store, report)
            elif isinstance(kw, ElementMassKeyword):
                self._add_element_mass(kw, store, report)
            elif isinstance(kw, ElementMassNodeSetKeyword):
                self._add_element_mass_node_set(kw, store, report)
        for kw in self.deck.unsupported:
            if isinstance(kw, GenericKeyword):
                self._note_unweighed(kw, report)
        # *ELEMENT_MASS_PART needs the structural totals it scales, so it runs last.
        for kw in self.deck.keywords:
            if isinstance(kw, ElementMassPartKeyword):
                self._add_element_mass_part(kw, store, report)

        report.parts = {pid: acc.body() for pid, acc in sorted(store.items())
                        if acc.mass > 0.0}
        total = _Accum()
        for acc in store.values():
            total.merge(acc)
        if self._parts is None:
            discrete = self._element_inertias(report)
            if not discrete.empty:
                report.discrete = discrete.body()
                total.merge(discrete)
        report.total = total.body()
        report.notes.extend(self._reader.notes())     # after every read above
        return report

    # -- structural elements --------------------------------------------------
    def _add_solids(self, kw, store, report) -> None:
        pids, conn, eids = self._select(kw)
        if pids is None:
            return
        # a ten-node tet on its corners: it weighed as a hexahedron (a straight
        # unit tet 37.5% light) -- exact for straight edges, the chord tet else
        from ._faces import solid_corners

        conn = solid_corners(conn)
        self._weigh_bricks(pids, conn, eids, self._densities(pids), store, report,
                           "solid element")

    def _add_tshells(self, kw, store, report) -> None:
        """Thick shells: the 8-node brick weighed like a solid.

        A ``_COMPOSITE`` stack is a set of proportions of the distance between the
        faces, so its density is the proportion-weighted mean of the plies'.
        """
        pids, conn, eids, rows = self._select(kw, want_rows=True)
        if pids is None:
            return
        if kw.is_composite and kw.plies is not None:
            areal, known = self._laminate_areal_mass(kw)
            total = self._ply_sum(kw)
            with np.errstate(invalid="ignore", divide="ignore"):
                rho = np.where(known & (total > 0.0), areal / total, np.nan)[rows]
        else:
            rho = self._densities(pids)
        self._weigh_bricks(pids, conn, eids, rho, store, report, "thick shell element")

    def _weigh_bricks(self, pids, conn, eids, rho, store, report, what) -> None:
        conn = conn[:, :8]
        # A tetrahedron (n4 repeated to n8) in closed form, from its four
        # corners; the rest -- hexes, wedges, pyramids -- face by face. Most
        # solids of a body model are tets (THUMS AM50: 1.2 of 1.7 million), and
        # integrating one as a collapsed hex was twelve tetrahedra, most of them
        # empty, over eight gathered corners, four of them the same.
        tet = (conn[:, 3] != 0) & (conn[:, 4:] == conn[:, 3:4]).all(axis=1)
        m = len(conn)
        volume, centroid, cov = np.empty(m), np.empty((m, 3)), np.empty((m, 6))
        valid = np.empty(m, dtype=bool)
        for rows, solve in ((tet, self._tet_moments), (~tet, self._hex_moments)):
            if not rows.any():
                continue
            part = conn[rows, :4] if solve is self._tet_moments else conn[rows]
            ids = np.ascontiguousarray(part.T)                 # (k, M)
            g, valid[rows] = self._brick_coords(ids)
            volume[rows], centroid[rows], cov[rows] = solve(g, ids)
        self._skip(report, eids, ~valid, what, "undefined node")
        has_rho = np.isfinite(rho)
        mass = np.where(has_rho, rho, 0.0) * volume
        measurable = valid & has_rho
        self._skip(report, eids, valid & ~measurable, what, "no density")
        self._store(store, pids, mass, centroid, measurable, cov=cov)

    def _brick_coords(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(k, 3, M)`` coordinates of node ids ``ids`` (``(k, M)``: an element
        a column), node- and component-major -- every ``g[node, axis]`` a
        contiguous row, which is what the moments read -- and whether each
        element's nodes are all defined.

        Gathered that way rather than as :meth:`_coords`' ``(M, k, 3)`` and
        transposed: on a full HBM's solids that layout was 330 MB, transposed
        twice."""
        k, m = ids.shape
        if len(self._nid_sorted) == 0:
            return np.zeros((k, 3, m)), np.zeros(m, dtype=bool)
        pos = np.searchsorted(self._nid_sorted, ids)
        np.clip(pos, 0, len(self._nid_sorted) - 1, out=pos)
        found = (ids != 0) & (self._nid_sorted[pos] == ids)
        g = np.empty((k, 3, m))
        for axis in range(3):
            g[:, axis, :] = self._xyz_rows[axis][pos]
        return g, found.all(axis=0)

    def _add_seatbelts(self, kw, store, report) -> None:
        """Two-node belt elements: ``MPUL`` of the part's ``*MAT_SEATBELT`` x length,
        a uniform rod. A four-node (shell) belt has no density to weigh."""
        pids, conn, eids = self._select(kw)
        if pids is None:
            return
        shell = (conn[:, 2] != 0) & (conn[:, 3] != 0)
        self._skip(report, eids, shell, "seatbelt shell element", "no density")
        xyz, valid = self._coords(conn[:, :2])
        self._skip(report, eids, ~shell & ~valid, "seatbelt element", "undefined node")
        axis = xyz[:, 1] - xyz[:, 0]
        length = np.linalg.norm(axis, axis=1)
        uniq, spread = np.unique(pids, return_inverse=True)
        mpul = np.array([self._part_mpul(int(p)) for p in uniq.tolist()])[spread]
        known = np.isfinite(mpul)
        self._skip(report, eids, ~shell & valid & ~known, "seatbelt element",
                   "no mass per unit length")
        mass = np.where(known, mpul, 0.0) * length
        local = (mass / 12.0)[:, None, None] * np.einsum("ki,kj->kij", axis, axis)
        self._store(store, pids, mass, 0.5 * (xyz[:, 0] + xyz[:, 1]),
                    ~shell & valid & known, local)

    def _part_mpul(self, pid: int) -> float:
        """The ``MPUL`` of a part's ``*MAT_SEATBELT``, NaN if unset or not positive."""
        mat = self.graph.material_of_part(pid) if pid in self.graph.parts else None
        if mat is not None and hasattr(mat, "get"):
            mpul = self._read(mat.get("mpul"))
            if mpul is not None and mpul > 0.0:
                return mpul
        return np.nan

    @staticmethod
    def _note_unweighed(kw, report) -> None:
        """An ``*ELEMENT_`` keyword this module cannot weigh goes in the report."""
        name = kw.name.upper()
        if not name.startswith("*ELEMENT_") or name.startswith(_MASSLESS_ELEMENTS):
            return
        if any(ln.strip() and not ln.lstrip().startswith("$") for ln in kw.body_lines):
            report.skip(kw.name, "element kind not weighed")

    def _add_shells(self, kw, store, report) -> None:
        pids, conn, eids, rows = self._select(kw, want_rows=True)
        if pids is None:
            return
        filled = self._fill_padding(conn[:, :4])
        xyz, valid = self._coords(filled)
        self._skip(report, eids, ~valid, "shell element", "undefined node")
        area, centroid, cov, normal = self._quad_moments(xyz)
        thick, marea, scale, fit = self._shell_thickness_marea(kw, pids, rows, conn)
        # an unresolved parameter in the thickness / MAREA / THKSCL: not measurable
        unknown = ~(np.isfinite(thick) & np.isfinite(marea) & np.isfinite(scale)
                    & np.isfinite(fit))
        self._skip(report, eids, valid & unknown, "shell element", "unresolved parameter")
        valid = valid & ~unknown
        thick, marea, scale, fit = (np.where(unknown, 0.0, a)
                                    for a in (thick, marea, scale, fit))
        if kw.is_composite and kw.plies is not None:
            # Each ply carries its own material, so the shell's mass per unit
            # area is the sum of thickness x density over its plies -- the
            # part's material is not the laminate's -- scaled like the plies.
            areal, has_rho = self._laminate_areal_mass(kw)
            areal, has_rho = areal[rows] * scale * fit, has_rho[rows]
            has_rho = has_rho & np.isfinite(areal)
            areal = np.where(has_rho, areal, 0.0)
        else:
            rho = self._densities(pids)
            has_rho = np.isfinite(rho)
            areal = np.where(has_rho, rho, 0.0) * thick
        mass = (areal + marea) * area
        measurable = valid & (has_rho | (marea > 0.0))
        self._skip(report, eids, valid & ~measurable, "shell element", "no density")
        # the structural mass is spread through the thickness; MAREA sits on
        # the mid-surface and adds nothing about the normal
        through = (areal * area * thick * thick / 12.0)[:, None, None]
        local = (mass[:, None, None] * cov
                 + through * np.einsum("ki,kj->kij", normal, normal))
        self._store(store, pids, mass, centroid, measurable, local)

    def _add_beams(self, kw, store, report) -> None:
        pids, conn, eids = self._select(kw)
        if pids is None:
            return
        xyz, valid = self._coords(conn[:, :2])       # end nodes n1, n2
        self._skip(report, eids, ~valid, "beam element", "undefined node")
        axis = xyz[:, 1] - xyz[:, 0]
        length = np.linalg.norm(axis, axis=1)
        centroid = 0.5 * (xyz[:, 0] + xyz[:, 1])
        rho = self._densities(pids)
        has_rho = np.isfinite(rho)
        area, vol, nsm, known = self._beam_area_vol_nsm(pids)
        struct_vol = np.where(np.isnan(vol), area * length, vol)   # rho*A*L or rho*VOL
        struct = np.where(has_rho & known, rho * struct_vol, 0.0)
        mass = struct + nsm * length
        measurable = valid & ((known & has_rho) | (nsm > 0.0))
        self._skip(report, eids, valid & ~known & ~(nsm > 0.0),
                   "beam element", "unknown section area")
        self._skip(report, eids, valid & known & ~has_rho & ~(nsm > 0.0),
                   "beam element", "no density")
        # a uniform rod: m L^2 / 12 along its axis (the section's own spin is
        # left out -- it is second order in the section size)
        local = (mass / 12.0)[:, None, None] * np.einsum("ki,kj->kij", axis, axis)
        self._store(store, pids, mass, centroid, measurable, local)

    # -- discrete masses ------------------------------------------------------
    def _add_element_mass(self, kw, store, report) -> None:
        nid = self._int_column(kw.table, "nid")
        mass = self._float_column(kw.table, "mass")
        pid = self._int_column(kw.table, "pid")
        eids = self._int_column(kw.table, kw.FIELDS[0].name)
        if self._parts is not None:
            keep = np.isin(pid, self._parts_arr())
            nid, mass, pid, eids = nid[keep], mass[keep], pid[keep], eids[keep]
        xyz, valid = self._coords(nid[:, None])
        self._skip(report, eids, ~valid, "*ELEMENT_MASS", "undefined node")
        self._skip(report, eids, valid & np.isnan(mass), "*ELEMENT_MASS",
                   "unresolved parameter")
        keep = valid & (mass > 0.0)
        self._store_points(store, pid[keep], mass[keep], xyz[keep, 0])

    def _add_element_mass_node_set(self, kw, store, report) -> None:
        nsid = self._int_column(kw.table, "nsid")
        mass = self._float_column(kw.table, "mass")
        pid = self._int_column(kw.table, "pid")
        for row in range(len(kw.table)):
            if self._parts is not None and int(pid[row]) not in self._parts:
                continue
            nset = self.graph.node_sets.get(int(nsid[row]))
            nodes = nset.ids.tolist() if nset is not None else []
            if not nodes:
                report.skip(f"*ELEMENT_MASS_NODE_SET set {int(nsid[row])}",
                            "undefined node set")
                continue
            if np.isnan(mass[row]):
                report.skip(f"*ELEMENT_MASS_NODE_SET set {int(nsid[row])}",
                            "unresolved parameter")
                continue
            if mass[row] <= 0.0:
                continue
            xyz, valid = self._coords(np.array(nodes, dtype=np.int64)[:, None])
            n = int(valid.sum())
            # The mass is shared over every node the set *names*, so a node the
            # deck never defines takes its share out of the model with it. Say so:
            # a total that has quietly come up light is indistinguishable, in the
            # number, from a model that was meant to weigh that much -- which is
            # the one answer this check must never give. Reported per set rather
            # than per node, the set being what the deck got wrong.
            if n < len(nodes):
                report.skip(f"*ELEMENT_MASS_NODE_SET set {int(nsid[row])}",
                            f"{len(nodes) - n} of {len(nodes)} nodes undefined; "
                            "their share of the mass is not in the total")
            if n == 0:
                continue
            share = float(mass[row]) / len(nodes)     # shared equally over the set
            self._store_points(store, np.full(n, int(pid[row])),
                               np.full(n, share), xyz[valid, 0])

    def _add_element_mass_part(self, kw, store, report) -> None:
        target = self._reader.integer(kw["id"]) or 0
        addmass, finmass = self._read(kw.get("addmass")), self._read(kw.get("finmass"))
        if kw.is_set:
            pset = self.graph.part_sets.get(target)
            pids = [int(p) for p in pset.ids.tolist()] if pset is not None else []
        else:
            pids = [target]
        if self._parts is not None:
            pids = [p for p in pids if p in self._parts]
        struct = sum(store[p].mass for p in pids if p in store)
        label = f"*ELEMENT_MASS_PART {'set ' if kw.is_set else ''}{target}"
        if struct <= 0.0:
            report.skip(label, "no structural mass to distribute onto")
            return
        if np.isnan(addmass or 0.0) or np.isnan(finmass or 0.0):
            report.skip(label, "unresolved parameter")
            return
        added = (addmass if addmass
                 else (finmass - struct if finmass else 0.0))
        if added <= 0.0:
            return
        factor = (struct + added) / struct
        for p in pids:
            if p in store:
                store[p].scale(factor)

    def _element_inertias(self, report) -> _Accum:
        """Every ``*ELEMENT_INERTIA`` of the deck, as one body belonging to no part.

        With ``CSID`` set the card holds *principal* moments along that system's
        axes (``IXY`` / ``IXZ`` / ``IYZ`` are then ignored, as LS-DYNA does);
        otherwise the full tensor in the global axes. The ``_OFFSET`` card is read
        as a global offset from the node.
        """
        acc = _Accum()
        systems = None
        for kw in self.deck.keywords:
            if not isinstance(kw, ElementInertiaKeyword):
                continue
            label = f"*ELEMENT_INERTIA {kw.get('eid')}"
            xyz, valid = self._coords(np.array([[self._reader.integer(kw.get("nid")) or 0]]))
            if not valid[0]:
                report.skip(label, "undefined node")
                continue
            v = {k: self._read(kw.get(k)) or 0.0
                 for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz", "mass")}
            offsets = [self._read(kw.get(k)) or 0.0 for k in ("x_off", "y_off", "z_off")]
            csid = self._reader.integer(kw.get("csid")) or 0
            if any(np.isnan(x) for x in (*v.values(), *offsets)):
                report.skip(label, "unresolved parameter")
                continue
            if csid:
                if systems is None:
                    systems = self._coordinate_systems()
                rot = systems.get(csid)
                if rot is None:
                    report.skip(label, f"coordinate system {csid} not resolved")
                    continue
                tensor = rot @ np.diag([v["ixx"], v["iyy"], v["izz"]]) @ rot.T
            else:
                tensor = np.array([[v["ixx"], v["ixy"], v["ixz"]],
                                   [v["ixy"], v["iyy"], v["iyz"]],
                                   [v["ixz"], v["iyz"], v["izz"]]])
            offset = np.array(offsets)
            # stored as a second moment: C = tr(I)/2 * 1 - I
            cov = 0.5 * np.trace(tensor) * np.eye(3) - tensor
            acc.add(np.array([v["mass"]]), xyz[0] + offset, cov[None])
        return acc

    def _coordinate_systems(self) -> dict[int, np.ndarray]:
        """``cid -> rotation`` (local axes as columns) for the systems resolvable
        here (:func:`~HBMToolbox.Tools.orientation.coordinate_systems`)."""
        from .orientation import coordinate_systems

        return {cid: cs.rotation_matrix()
                for cid, cs in coordinate_systems(self.deck).items()}

    # -- shared machinery -----------------------------------------------------
    def _parts_arr(self) -> np.ndarray:
        return np.fromiter(self._parts, dtype=np.int64)

    def _select(self, kw, *, want_rows: bool = False):
        """``(pid, connectivity, eids[, row_mask])`` for the rows in the part filter.

        Returns leading ``None``\\ s if the filter excludes the whole block. With
        ``want_rows`` the boolean mask into the *unfiltered* block is appended, so a
        caller can slice the keyword's parallel data (e.g. shell thickness cards).
        """
        pid = self._int_column(kw.table, "pid")
        eids = self._int_column(kw.table, kw.FIELDS[0].name)
        if self._parts is None:
            mask = np.ones(len(pid), dtype=bool)
        else:
            mask = np.isin(pid, self._parts_arr())
            if not mask.any():
                return (None, None, None, None) if want_rows else (None, None, None)
        out = (pid[mask], self._connectivity(kw)[mask], eids[mask])
        return (*out, mask) if want_rows else out

    def _int_column(self, table, name: str) -> np.ndarray:
        return self._reader.column(table, name, ints=True)

    def _float_column(self, table, name: str) -> np.ndarray:
        return np.asarray(self._reader.column(table, name), dtype=float)

    def _connectivity(self, kw) -> np.ndarray:
        """``kw.connectivity`` with the references of an object column resolved."""
        if not kw.NODE_FIELDS:
            return kw.connectivity
        return np.column_stack([self._int_column(kw.table, n) for n in kw.NODE_FIELDS])

    def _read(self, raw) -> float | None:
        """A field's number: ``None`` if blank, NaN if a ``&parameter`` it holds
        cannot be resolved (so the value is unknown, not zero)."""
        if raw is None:
            return None
        value = self._reader.number(raw)
        return np.nan if value is None else value

    def _ply_sum(self, owner, weights=None) -> np.ndarray:
        """``kw.ply_sum`` over the resolved ply thicknesses (NaN if one is unknown)."""
        thick = self._float_column(owner.plies, "thick")
        if weights is not None:
            thick = thick * np.asarray(weights, dtype=np.float64)
        return np.bincount(owner.ply_rows, weights=thick, minlength=len(owner.table))

    @staticmethod
    def _skip(report, eids, flag, what, why) -> None:
        for eid in eids[flag]:
            report.skip(f"{what} {int(eid)}", why)

    def _store(self, store, pids, mass, centroid, measurable, local=None, *,
               cov=None) -> None:
        keep = measurable & (mass > 0.0)
        if not keep.all():                     # usually all of it: no copies then
            pids, mass, centroid = pids[keep], mass[keep], centroid[keep]
            local = None if local is None else local[keep]
            cov = None if cov is None else cov[keep]
        self._store_points(store, pids, mass, centroid, local, cov=cov)

    @staticmethod
    def _store_points(store, pids, mass, centroid, local=None, *, cov=None) -> None:
        """Add point masses to their parts' accumulators: ``mass`` at
        ``centroid``, each with its second moment about it -- ``local``
        (``(K, 3, 3)``), or ``cov`` per unit mass as its six entries in
        :data:`_SYM` order (``(K, 6)``; ``mass * cov`` is never built: on a full
        HBM's solids it was a 120 MB array, copied three times).

        Summed per part with one ``bincount`` per moment component -- no sort,
        no per-part masks -- because a block holds thousands of parts on a
        full HBM and the per-element arrays are millions long.
        """
        if len(pids) == 0:
            return
        keys = sorted_unique(pids)
        group = np.searchsorted(keys, pids)
        n = len(keys)

        def total(weights):
            return np.bincount(group, weights=weights, minlength=n)

        mass = np.asarray(mass, float)
        weighted = mass[:, None] * centroid                       # (K, 3)
        s1 = np.stack([total(weighted[:, k]) for k in range(3)], axis=1)
        trace = total(np.einsum("ki,ki->k", weighted, centroid))
        s2 = np.empty((n, 3, 3))
        for i, j in _SYM:
            s2[:, i, j] = s2[:, j, i] = total(weighted[:, i] * centroid[:, j])
        spread = None
        if local is not None or cov is not None:
            spread = np.empty((n, 3, 3))
            for col, (i, j) in enumerate(_SYM):   # second moments: symmetric
                column = (local[:, i, j] if local is not None
                          else mass * cov[:, col])
                spread[:, i, j] = spread[:, j, i] = total(column)
        masses = total(mass)
        for g, key in enumerate(keys.tolist()):
            acc = store.setdefault(int(key), _Accum())
            acc.mass += float(masses[g])
            acc.s1 += s1[g]
            acc.trace += float(trace[g])
            acc.s2 += s2[g]
            if spread is not None:
                acc.local += spread[g]

    def _densities(self, pid_column: np.ndarray) -> np.ndarray:
        """Material density for each element (by its part), NaN where unknown."""
        uniq = sorted_unique(pid_column)          # np.unique hashes ints: slow
        vals = np.array([self._part_density(int(p)) for p in uniq.tolist()])
        return vals[np.searchsorted(uniq, pid_column)] if len(uniq) else np.empty(0)

    def _part_density(self, pid: int) -> float:
        if pid in self._density_cache:
            return self._density_cache[pid]
        rho = np.nan
        part = self.graph.parts.get(pid)
        if isinstance(part, PartCompositeKeyword):
            rho = self._laminate_density(part)
        elif part is not None:
            mat = self.graph.material_of_part(pid)
            if mat is not None and hasattr(mat, "get"):
                ro = self._read(mat.get("ro"))
                if ro is not None and ro > 0.0:
                    rho = ro
        self._density_cache[pid] = rho
        return rho

    # -- coordinate mapping (mirrors quality.MeshQuality) ---------------------
    def _coords(self, conn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map ``(M, k)`` connectivity to ``(M, k, 3)`` coords + a defined-node mask."""
        if len(self._nid_sorted) == 0:
            return (np.zeros((*conn.shape, 3)),
                    np.zeros(conn.shape[0], dtype=bool))
        flat = conn.ravel()
        pos = np.clip(np.searchsorted(self._nid_sorted, flat), 0, len(self._nid_sorted) - 1)
        found = (flat != 0) & (self._nid_sorted[pos] == flat)
        xyz = self._xyz_sorted[pos].reshape(*conn.shape, 3)
        valid = found.reshape(conn.shape).all(axis=1)
        return xyz, valid

    @staticmethod
    def _fill_padding(conn: np.ndarray) -> np.ndarray:
        """Replace trailing zero padding with the row's last real node (a tri
        ``n1 n2 n3 0`` -> ``n1 n2 n3 n3``); see ``quality.MeshQuality._fill_padding``."""
        zero = conn == 0
        if not zero.any():
            return conn
        pad = np.logical_and.accumulate(zero[:, ::-1], axis=1)[:, ::-1]
        idx = np.where(pad, 0, np.arange(conn.shape[1]))
        np.maximum.accumulate(idx, axis=1, out=idx)
        return np.take_along_axis(conn, idx, axis=1)

    @staticmethod
    def _tet_moments(q: np.ndarray, _ids=None):
        """``(volume, centroid, second moment per unit mass)`` of each
        tetrahedron, its corners ``q`` node- and component-major
        (``(4, 3, M)``; their ids are not needed); the second moment as its
        six entries in :data:`_SYM` order (``(M, 6)``).

        In closed form: the centroid is the corners' mean and the second
        moment about it ``sum d d^T / 20`` over the corners' offsets ``d`` from
        it -- what :meth:`_hex_moments` integrates to for a collapsed hex, in
        one step instead of twelve.
        """
        centroid = (q[0] + q[1] + q[2] + q[3]) * 0.25          # (3, M)
        e1, e2, e3 = q[1] - q[0], q[2] - q[0], q[3] - q[0]
        n = _cross(e2, e3)
        volume = np.abs(e1[0] * n[0] + e1[1] * n[1] + e1[2] * n[2]) / 6.0
        d = q - centroid[None]                                 # (4, 3, M)
        cov = np.empty((len(volume), 6))
        for col, (i, j) in enumerate(_SYM):
            cov[:, col] = (d[0, i] * d[0, j] + d[1, i] * d[1, j]
                           + d[2, i] * d[2, j] + d[3, i] * d[3, j]) / 20.0
        cov[volume == 0.0] = 0.0                               # as _normalise
        return volume, np.ascontiguousarray(centroid.T), cov

    @staticmethod
    def _hex_moments(g: np.ndarray, conn: np.ndarray):
        """``(volume, centroid, second moment per unit mass)`` of each hex, its
        corners ``g`` node- and component-major (``(8, 3, M)``) and its node ids
        ``conn`` the same way (``(8, M)``); the second moment as six entries in
        :data:`_SYM` order (``(M, 6)``).

        The hex is the union of the tetrahedra spanned by the mean of its
        *distinct* nodes and the two triangles of each face -- the divergence
        theorem, tetrahedron by tetrahedron, so a collapsed wedge or pyramid
        integrates exactly like its proper form. The second moment is taken
        about the true centroid and divided by the volume, ready to be scaled by
        the element's mass.
        """
        k, m = conn.shape
        # The distinct nodes' mean: the geometric centroid a collapsed shape
        # shares with its proper form (a repeated node counted once).
        ref = g[0].copy()
        count = np.ones(m)
        for j in range(1, k):
            first = (conn[j] != conn[:j]).all(axis=0)
            ref += g[j] * first
            count += first
        ref /= count
        q = g - ref[None]                                      # (8, 3, M)
        vol = np.zeros(m)
        first = np.zeros((3, m))
        second = np.zeros((6, m))
        for a, b, c, d in _HEX_FACES:
            for i, j, kk in ((a, b, c), (a, c, d)):
                qi, qj, qk = q[i], q[j], q[kk]
                n = _cross(qj, qk)
                v = (qi[0] * n[0] + qi[1] * n[1] + qi[2] * n[2]) / 6.0  # apex at ref
                s, sym = _triangle_moments(qi, qj, qk)
                vol += v
                w1, w2 = v / 4.0, v / 20.0
                for col in range(3):
                    first[col] += w1 * s[col]
                for col in range(6):
                    second[col] += w2 * sym[col]
        return MassProperties._normalise(vol, first.T, second.T, ref.T, sym=True)

    @staticmethod
    def _quad_moments(p: np.ndarray):
        """``(area, centroid, second moment per unit mass, unit normal)`` of each
        shell, as its two triangles ``(0, 1, 2)`` and ``(0, 2, 3)`` (a tri's
        repeated fourth node adds a zero-area one)."""
        ref = p[:, 0]
        q = np.ascontiguousarray((p - ref[:, None, :]).transpose(1, 2, 0))  # (4, 3, M)
        m = len(p)
        area = np.zeros(m)
        first = np.zeros((3, m))
        second = np.zeros((6, m))
        normal = np.zeros((3, m))
        for i, j, k in ((0, 1, 2), (0, 2, 3)):
            qi, qj, qk = q[i], q[j], q[k]
            n = _cross(qj - qi, qk - qi)
            a = 0.5 * np.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
            s, sym = _triangle_moments(qi, qj, qk)
            area += a
            for col in range(3):
                normal[col] += n[col]
                first[col] += (a / 3.0) * s[col]
            for col in range(6):
                second[col] += (a / 12.0) * sym[col]
        normal = normal.T
        norm = np.linalg.norm(normal, axis=1)
        normal = np.divide(normal, norm[:, None], out=np.zeros_like(normal),
                           where=norm[:, None] > 0.0)
        return (*MassProperties._normalise(area, first.T, _unpack(second.T), ref),
                normal)

    @staticmethod
    def _normalise(size, first, second, ref, *, sym: bool = False):
        """From the raw moments about ``ref``, ``(|size|, centroid, second moment
        about the centroid per unit size)``; a zero-size element keeps ``ref``.

        ``second`` is ``(M, 3, 3)``, or with ``sym`` its six entries in
        :data:`_SYM` order (``(M, 6)``) -- and the answer is in the same form."""
        has = size != 0.0
        safe = np.where(has, size, 1.0)
        d = np.where(has[:, None], first / safe[:, None], 0.0)
        if sym:
            cov = second / safe[:, None]
            for col, (i, j) in enumerate(_SYM):
                cov[:, col] -= d[:, i] * d[:, j]
            cov[~has] = 0.0
            return np.abs(size), ref + d, cov
        cov = second / safe[:, None, None] - np.einsum("ki,kj->kij", d, d)
        cov = np.where(has[:, None, None], cov, 0.0)
        return np.abs(size), ref + d, cov

    # -- section property maps ------------------------------------------------
    def _shell_section_props(self) -> dict[int, tuple[float, float, float]]:
        """``secid -> (mean THKSCL-scaled thickness, MAREA, THKSCL)`` for shell sections.

        A section with a ``&parameter`` that cannot be resolved is all NaN: its
        elements are reported unmeasured.
        """
        out: dict[int, tuple[float, float, float]] = {}
        for kw in self.deck.keywords:
            if not isinstance(kw, SectionShellKeyword):
                continue
            secid = self._reader.integer(kw["secid"])
            if secid is None:
                continue
            ts = [self._read(kw.get(f"t{i}")) for i in range(1, 5)]
            scale = self._read(kw.get("thkscl"))
            marea = self._read(kw.get("marea"))
            if any(v is not None and np.isnan(v) for v in (*ts, scale, marea)):
                out[secid] = (np.nan, np.nan, np.nan)
                continue
            ts = [t for t in ts if t is not None and t > 0.0]
            thk = float(np.mean(ts)) if ts else 0.0
            scale = scale or 1.0
            out[secid] = (thk * scale, marea or 0.0, scale)
        return out

    def _beam_section_props(self) -> dict[int, tuple[float, float, float]]:
        """``secid -> (area, volume, nsm)`` for beam sections.

        At most one of ``area`` / ``volume`` is finite (``volume`` for the discrete
        ELFORM 6 beam, ``area`` otherwise); both are NaN when the section shape is
        one this does not resolve -- or holds a ``&parameter`` that cannot be --
        so the beam is reported unmeasured.
        """
        out: dict[int, tuple[float, float, float]] = {}
        for kw in self.deck.keywords:
            if not isinstance(kw, SectionBeamKeyword):
                continue
            vals = kw.values
            secid = self._reader.integer(vals.get("secid"))
            if secid is None:
                continue
            elform = self._reader.integer(vals.get("elform"))
            if elform is None:
                elform = 1
            nsm = self._read(vals.get("nsm")) or 0.0
            if np.isnan(nsm):
                out[secid] = (np.nan, np.nan, 0.0)
                continue
            a, vol = self._read(vals.get("a")), self._read(vals.get("vol"))
            ts1, ts2 = self._read(vals.get("ts1")), self._read(vals.get("ts2"))
            tt1, tt2 = self._read(vals.get("tt1")), self._read(vals.get("tt2"))
            area, volume = np.nan, np.nan
            if elform in _BEAM_AREA_ELFORMS and a is not None:
                area = a
            elif elform == 6 and vol is not None:
                volume = vol
            elif ts1 is not None and tt1 is not None:
                area = 0.5 * (ts1 + (ts2 or ts1)) * 0.5 * (tt1 + (tt2 or tt1))
            out[secid] = (area, volume, nsm)
        return out

    def _shell_thickness_marea(self, kw, pids, rows, conn):
        """Per-element ``(thickness, MAREA, THKSCL, fit)`` for a shell block (``rows``
        is the filter mask into the unfiltered block, ``conn`` its node ids). A
        ``*PART_COMPOSITE`` part stands in for a section: its laminate's thickness
        and its own MAREA. ``*NODE_THICKNESS`` overrides replace the value at their
        corners before the element mean; ``fit`` is the overridden over the
        unoverridden thickness (1 without an override) -- the factor a laminate's
        plies are scaled by to fit."""
        uniq, spread = np.unique(pids, return_inverse=True)
        props = np.array([self._part_shell_props(int(p)) for p in uniq.tolist()],
                         dtype=float).reshape(-1, 3)[spread]
        sec_thk, marea, scale = props[:, 0], props[:, 1], props[:, 2]
        composite = kw.is_composite and kw.plies is not None
        if composite:
            # THKSCL scales "all elements of this section" -- a laminate's too.
            thick = self._ply_sum(kw)[rows] * scale
        elif kw.is_thickness and kw.thickness is not None:
            # A zero slot is the section's thickness (*ELEMENT_SHELL, remark 1), a
            # given one is THKSCL-scaled (*SECTION_SHELL, Card 4d): the element's
            # thickness is the mean of the four as LS-DYNA takes them.
            thic = np.column_stack([self._float_column(kw.thickness, f"thic{i}")
                                    for i in range(1, 5)])[rows]
            unknown = np.isnan(thic).any(axis=1)      # an unresolved &parameter
            thic = np.where(thic > 0.0, thic * scale[:, None], sec_thk[:, None])
            # A triangle (N4 = N3, or N4 blank) has three thicknesses; its THIC4
            # is not one.
            corners = np.where((conn[:, 3] == conn[:, 2]) | (conn[:, 3] == 0), 3, 4)
            thick = np.where(corners == 3, thic[:, :3].mean(axis=1), thic.mean(axis=1))
            thick = np.where(unknown, np.nan, thick)
        else:
            thick = sec_thk
        fit = np.ones(len(thick))
        if self._ov_ids.size:
            thic = np.repeat(np.asarray(thick, float)[:, None], 4, axis=1)
            if kw.is_thickness and kw.thickness is not None and not composite:
                raw = np.column_stack([self._float_column(kw.thickness, f"thic{i}")
                                       for i in range(1, 5)])[rows]
                thic = np.where(raw > 0.0, raw * scale[:, None], sec_thk[:, None])
            nodes = np.asarray(conn)[:, :4]
            pos = np.clip(np.searchsorted(self._ov_ids, nodes), 0, self._ov_ids.size - 1)
            hit = self._ov_ids[pos] == nodes
            triangle = (nodes[:, 3] == nodes[:, 2]) | (nodes[:, 3] == 0)
            hit[triangle, 3] = False
            hit &= nodes != 0
            changed = hit.any(axis=1)
            changed &= np.isfinite(np.asarray(thick, float))
            if changed.any():
                thic = np.where(hit, self._ov_vals[pos], thic)
                new = np.where(triangle, thic[:, :3].mean(axis=1), thic.mean(axis=1))
                old = np.asarray(thick, float)
                new = np.where(changed, new, old)
                if composite:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        fit = np.where((old > 0.0) & changed, new / old, 1.0)
                thick = new
        return thick, marea, scale, fit

    def _laminate_areal_mass(self, kw) -> tuple[np.ndarray, np.ndarray]:
        """Per element of a ``_COMPOSITE`` block, ``(sum thick x rho, all known)``.

        A missing ply (``MID = -1``, zero thickness) weighs nothing; a ply whose
        material has no density leaves its element unmeasured.
        """
        mids = self._int_column(kw.plies, "mid")
        thick = self._float_column(kw.plies, "thick")
        uniq, inv = np.unique(mids, return_inverse=True)
        rho = np.array([self._material_density(int(m)) for m in uniq])[inv]
        rho = np.where((mids <= 0) & (thick == 0.0), 0.0, rho)
        rows = kw.ply_rows
        unknown = np.bincount(rows, weights=~np.isfinite(rho), minlength=len(kw.table))
        areal = self._ply_sum(kw, np.where(np.isfinite(rho), rho, 0.0))
        return areal, (unknown == 0) & np.isfinite(areal)

    def _laminate_density(self, part) -> float:
        """A ``*PART_COMPOSITE``'s density as one material: sum(thick x rho) / sum(thick).

        Mass per unit area is then density x thickness as for any shell, with
        the thickness the laminate's or the element's own (the layers are
        scaled to fit it, R16 37-18). A layer of no thickness (a missing ply)
        weighs nothing; one whose material has no density leaves it unknown.
        """
        thick = self._float_column(part.plies, "thick")
        mids = self._int_column(part.plies, "mid")
        total = float(thick.sum())
        if not total > 0.0:           # none, or an unresolved parameter (NaN)
            return np.nan
        rho = np.array([self._material_density(int(m)) if t > 0.0 else 0.0
                        for m, t in zip(mids.tolist(), thick.tolist(), strict=True)])
        if not np.isfinite(rho).all():
            return np.nan
        return float((rho * thick).sum() / total)

    def _material_density(self, mid: int) -> float:
        mat = self.graph.materials.get(mid)
        if mat is not None and hasattr(mat, "get"):
            ro = self._read(mat.get("ro"))
            if ro is not None and ro > 0.0:
                return ro
        return np.nan

    def _beam_area_vol_nsm(self, pids):
        """Per-element ``(area, vol, nsm, known)`` for a beam block."""
        secids, spread = self._part_secids(pids)
        default = (np.nan, np.nan, 0.0)
        area = np.array([self._beam_sections.get(s, default)[0] for s in secids])[spread]
        vol = np.array([self._beam_sections.get(s, default)[1] for s in secids])[spread]
        nsm = np.array([self._beam_sections.get(s, default)[2] for s in secids])[spread]
        known = np.isfinite(area) | np.isfinite(vol)
        return area, vol, nsm, known

    def _part_shell_props(self, pid: int) -> tuple[float, float, float]:
        """``(thickness, MAREA, THKSCL)`` of one part's shells (see _shell_section_props)."""
        part = self.graph.parts.get(pid)
        if isinstance(part, PartCompositeKeyword):
            thk = float(self._float_column(part.plies, "thick").sum()) if len(part.plies) else 0.0
            marea = self._read(part.values.get("marea")) or 0.0
            return (thk, marea, 1.0)
        secid = self._reader.integer(part["secid"]) if part is not None else None
        return self._shell_sections.get(secid if secid is not None else -1, (0.0, 0.0, 1.0))

    def _part_secids(self, pid_column: np.ndarray) -> tuple[list[int], np.ndarray]:
        """``(secid per distinct part, spread)`` for a block's PID column.

        Indexing the per-part result with ``spread`` gives the per-element array:
        ``np.array([f(s) for s in secids])[spread]``. Resolved per *distinct*
        part because a block has thousands of times more elements than parts, and
        the ``graph.parts`` lookup plus the ``secid`` field access is otherwise
        the single largest cost in the whole mass computation.
        """
        uniq, spread = np.unique(pid_column, return_inverse=True)
        secids = []
        for pid in uniq.tolist():
            part = self.graph.parts.get(int(pid))
            secid = self._reader.integer(part["secid"]) if part is not None else None
            secids.append(secid if secid is not None else -1)       # a composite has none
        return secids, spread
