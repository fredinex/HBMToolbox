"""HBMToolbox.Tools.connections -- does every connection connect something?

``deck.validate()`` answers whether a contact, a tie or a rigid body *names*
something the deck defines. This answers what it cannot: whether what is named
connects anything. Four findings, each a way for an LS-DYNA model to read in
cleanly and then not hold together:

* **empty_surface** -- a contact side that resolves, and holds nothing: a part
  set whose parts carry no elements, a node set with no members. The contact is
  then no contact, and nothing says so.
* **loose_tie** -- a tied contact whose tracked (SURFA) nodes lie farther from
  the reference (SURFB) surface than LS-DYNA's tying distance. Such a node is
  not tied, and a warning in the messag file is the only trace. The distance is
  the R16 one (*CONTACT, General Remark 4)::

      d1 = 0.60 x (thickness of tracked node + thickness of reference segment)
      d2 = 0.05 x min(reference segment diagonals)
      d  = max(d1, d2)        -- or |d1| alone when SAST / SBST are negative

  Shell thicknesses come from :class:`~.thickness.ShellThickness`, overridden
  and scaled by SAST / SBST / SFSA / SFSB the way the contact itself does. A
  node on no shell has thickness zero, as the manual has it for solids; a
  reference segment on a solid face -- a solid part's free face, or a
  segment-set segment that is one -- takes "the element volume divided by the
  segment area". A segment on neither is not evaluated but *reported*. A
  tracked solid part contributes the nodes of its free faces, not its interior.
  The diagonals are the segment's own (``n1-n3``, ``n2-n4``; a triangle stored
  as ``n4 = n3`` has the edges to ``n3`` in their place).
* **one_sided_weld** -- a ``*CONTACT_SPOTWELD`` weld element (a beam's two
  ends, a hex's eight nodes) whose nodes all tie to the *same* reference part:
  it joins that part to itself instead of two sheets together. Judged only
  where every node of the weld tied -- a loose end is a loose tie already.
* **doubly_constrained** -- a node held by two rigid bodies that are not merged:
  two ``*CONSTRAINED_NODAL_RIGID_BODY``, one and a rigid part (``*MAT_RIGID``),
  or a ``*CONSTRAINED_EXTRA_NODES`` adding to a body a node another one already
  holds. LS-DYNA stops on it at initialisation. A merge by
  ``*CONSTRAINED_RIGID_BODIES`` makes the bodies one, and then sharing is fine.

Like the other checks it keeps the coverage contract
(:class:`~.report.CheckReport`): what could not be looked at is listed, and a
report is only clean when it is both ``ok`` and ``complete``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .._arrays import in_sorted, sorted_unique
from ..DynaParser import Deck
from ..DynaParser.core.field import ParameterRef
from ..DynaParser.keywords.constrained import (
    ConstrainedExtraNodesNodeKeyword,
    ConstrainedExtraNodesSetKeyword,
    ConstrainedNodalRigidBodyKeyword,
    ConstrainedRigidBodiesKeyword,
)
from ..DynaParser.keywords.contact import ContactKeyword
from ..DynaParser.keywords.element import (
    ElementBeamKeyword,
    ElementShellKeyword,
    ElementSolidKeyword,
)
from ..DynaParser.keywords.mat import MatRigid, MatSpotweld
from .kriging import (
    KrigingControlPoints,
    _facet_frame,
    _FrozenSurface,
    _MasterSurface,
)
from .penetration import (
    PenetrationChecker,
    _compact,
    _face_keys,
    _quads_under_triangles,
    _solid_faces,
    solid_face_owners,
)
from .report import CheckReport

_NO_NODES = np.empty(0, dtype=np.int64)

#: SURFATYP / SURFBTYP codes that name a side by the parts it takes in or leaves out
#: (see :meth:`ConnectionAudit._part_form`).
_PART_FORMS = frozenset({5, 6, 7})

#: What each finding kind means, for the summary.
KINDS = {
    "empty_surface": "contact side with nothing on it",
    "loose_tie": "tied nodes beyond the tying distance",
    "doubly_constrained": "node held by two unmerged rigid bodies",
    "one_sided_weld": "spot weld tied to one part only",
}


@dataclass(frozen=True)
class ConnectionIssue:
    """One finding: what is wrong, where, and the nodes it concerns."""

    kind: str                       # a key of :data:`KINDS`
    where: str                      # the contact / constraint, by title or name
    detail: str
    nodes: tuple[int, ...] = ()
    #: For a loose tie, the worst distance beyond the tying distance.
    value: float | None = None

    def __str__(self) -> str:
        return f"{self.where}: {self.detail}"


@dataclass
class ConnectionReport(CheckReport):
    """What :meth:`ConnectionAudit.run` found (see the module docstring)."""

    issues: list[ConnectionIssue] = field(default_factory=list)
    contacts_checked: int = 0
    ties_checked: int = 0
    rigid_bodies: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def by_kind(self, kind: str) -> list[ConnectionIssue]:
        return [issue for issue in self.issues if issue.kind == kind]

    def summary(self) -> str:
        head = (f"connections: {self.contacts_checked} contact(s), "
                f"{self.ties_checked} tie(s), {self.rigid_bodies} rigid body(ies) "
                f"checked -- {len(self.issues)} issue(s)")
        lines = [head]
        counts = defaultdict(int)
        for issue in self.issues:
            counts[issue.kind] += 1
        for kind, count in sorted(counts.items()):
            lines.append(f"    {count:5d}  {KINDS[kind]}")
        lines.extend(f"    {issue}" for issue in self.issues)
        coverage = self.coverage()
        if coverage:
            lines.append(f"    ({coverage})")
        return "\n".join(lines)


class ConnectionAudit:
    """Check contacts, ties and rigid bodies for connecting nothing (see module).

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to check.
    """

    def __init__(self, deck: Deck) -> None:
        if not isinstance(deck, Deck):
            raise TypeError("ConnectionAudit expects a Deck")
        self.deck = deck
        self.graph = deck.graph
        # The side resolution and the thickness bookkeeping are the penetration
        # check's; shared rather than rewritten.
        self._sides = PenetrationChecker(deck)
        self._carrying: set[int] | None = None

    def run(self, *, ties: bool = True) -> ConnectionReport:
        """Run the three checks; ``ties=False`` skips the (geometric) tie distance."""
        report = ConnectionReport()
        for kw in self.deck.keywords:
            if isinstance(kw, ContactKeyword):
                self._surfaces(kw, report)
                if ties and _is_tie(kw):
                    self._tie(kw, report)
        self._rigid_bodies(report)
        return report

    # -- empty surfaces -------------------------------------------------------
    def _surfaces(self, kw, report: ConnectionReport) -> None:
        name = PenetrationChecker._contact_name(kw)
        report.contacts_checked += 1
        sides = [("SURFA", kw["surfa"], kw["surfatyp"])]
        if PenetrationChecker._two_sided(kw):
            sides.append(("SURFB", kw["surfb"], kw["surfbtyp"]))
        for label, sid, styp in sides:
            code = int(self.deck.graph.value(styp) or 0)
            if isinstance(sid, ParameterRef):
                resolved = self.deck.graph.value(sid)
                if resolved is None:
                    report.skip(f"{name}: {label}", f"id {sid} is a parameter that "
                                "does not resolve")
                    continue
                sid = resolved
            if code in _PART_FORMS:
                self._part_form(name, label, sid, code, report)
                continue
            if not PenetrationChecker._defined(sid):
                continue             # blank SURFA: all parts (single surface)
            kind = KrigingControlPoints._CONTACT_SIDE.get(code)
            if kind is None:
                report.skip(f"{name}: {label}", f"side type {code} not resolved")
                continue
            if not self._exists(kind, int(sid)):
                continue             # validate() reports it as dangling
            if not len(self._side_nodes(kind, int(sid))):
                report.issues.append(ConnectionIssue(
                    "empty_surface", name,
                    f"{label} {kind.replace('_', ' ')} {int(sid)} holds no nodes"))

    def _part_form(self, name, label, sid, code, report: ConnectionReport) -> None:
        """The sides named by what they include or leave out, SURFATYP 5 to 7.

        5 is every non-spot-weld part (SURFA ignored), 6 every non-spot-weld part
        outside the exempted part set, 7 the parts of a ``*SET_PART_TREE`` branch
        and its sub-branches. Empty is judged the way it is for a part set: no
        part of the side carries an element.
        """
        graph = self.graph
        sid = int(sid or 0)
        if code == 7:
            if sid not in graph.part_trees:
                return               # validate() reports it as dangling
            pids, unresolved = graph.branch_parts(sid)
            what = f"{label} branch {sid}"
        else:
            if code == 6 and sid not in graph.part_sets:
                return               # validate() reports it as dangling
            exempt = ({int(p) for p in graph.part_sets[sid].ids} if code == 6
                      else set())
            pids = [p for p in self._carrying_parts()
                    if p not in exempt and not self._spotweld_part(p)]
            unresolved = []
            what = (f"{label} (all parts)" if code == 5
                    else f"{label} (all parts but part set {sid})")
        carrying = self._carrying_parts()
        if any(int(p) in carrying for p in pids):
            return
        if unresolved:
            report.skip(f"{name}: {what}", "empty as far as it resolves: "
                        + ", ".join(unresolved))
            return
        report.issues.append(ConnectionIssue(
            "empty_surface", name, f"{what} holds no nodes"))

    def _carrying_parts(self) -> set[int]:
        """The parts that carry at least one element."""
        if self._carrying is None:
            self._carrying = {int(p) for p, blocks in self.graph._part_rows.items()
                              if any(len(rows) for _kw, rows in blocks)}
        return self._carrying

    def _spotweld_part(self, pid: int) -> bool:
        return isinstance(self.graph.material_of_part(pid), MatSpotweld)

    def _exists(self, kind: str, sid: int) -> bool:
        index = {"node_set": self.graph.node_sets, "part": self.graph.parts,
                 "part_set": self.graph.part_sets, "shell_set": self.graph.shell_sets,
                 "segment_set": self.graph.segment_sets}[kind]
        return sid in index

    # -- ties -------------------------------------------------------------------
    def _tie(self, kw, report: ConnectionReport) -> None:
        name = PenetrationChecker._contact_name(kw)
        if not PenetrationChecker._two_sided(kw):
            report.skip(name, "tied contact without a SURFB side")
            return
        fit = self._tie_fit(kw)
        if fit is None:
            report.skip(name, "a tied side could not be resolved to nodes / facets")
            return
        report.ties_checked += 1
        tracked, distance, tolerance = fit.tracked, fit.distance, fit.tolerance
        known, loose = fit.known, fit.loose
        unknown = int(np.count_nonzero(~known))
        if unknown:
            report.skip(f"{name}: {unknown} node(s)",
                        "reference segment on neither a shell nor a solid face: "
                        "tying distance not evaluated")
        if loose.any():
            excess = distance - tolerance
            worst = int(np.argmax(np.where(loose, excess, -np.inf)))
            nodes = tuple(int(n) for n in np.asarray(tracked)[loose])
            report.issues.append(ConnectionIssue(
                "loose_tie", name,
                f"{len(nodes)} SURFA node(s) beyond the tying distance -- worst: "
                f"node {tracked[worst]}, {distance[worst]:.4g} from SURFB "
                f"against {tolerance[worst]:.4g}",
                nodes, float(excess[worst])))
        if _is_spotweld(kw):
            self._welds(name, np.asarray(tracked, dtype=np.int64),
                        np.where(known & ~loose, fit.reference.part[fit.segment], 0),
                        report)

    def _tie_fit(self, kw) -> _TieFit | None:
        """Each SURFA node of tie ``kw`` on its nearest SURFB segment, with the
        tying distance it is held to -- ``None`` when a side does not resolve
        (or there is no SURFB)."""
        if not PenetrationChecker._two_sided(kw):
            return None
        value = self.deck.graph.value
        kind = KrigingControlPoints._CONTACT_SIDE.get(int(value(kw["surfatyp"]) or 0))
        tracked = ([] if kind is None or not PenetrationChecker._defined(kw["surfa"])
                   else self._surface_nodes(kind, int(value(kw["surfa"]) or 0)).tolist())
        reference = self._reference(kw["surfb"], kw["surfbtyp"])
        if not tracked or reference is None:
            return None
        segments = reference.segments
        facets, facet_segment = PenetrationChecker._fan_block(segments)
        surface = _MasterSurface(facets)
        # Resolved once, in bulk: the resolver form looks every corner up through
        # the graph's per-node dictionary, which on THUMS is 90 MB built for this.
        verts = self.graph.node_coordinates_of(surface.node_ids)[surface._tri_idx]
        frozen = _FrozenSurface(surface, *_facet_frame(verts))
        points = self.graph.node_coordinates_of(tracked)
        _xyz, signed, _normal, row = frozen.closest(points, with_facet=True)
        segment = facet_segment[row]
        distance = np.abs(signed)

        thickness = self._sides.thickness
        sast, sbst = kw["sast"], kw["sbst"]
        # A node off the shells has thickness 0 ("for solid elements, the node
        # thickness is zero"), and SAST / SFSA are the shells' -- a positive SAST
        # does not thicken a solid's node or a spot weld's.
        node_t, on_shell = thickness.of_nodes_resolved(tracked)
        node_t = np.where(on_shell,
                          PenetrationChecker._contact_thk(node_t, sast, kw["sfsat"]), 0.0)
        # A shell segment's thickness is its corners'; a solid face's is its
        # element's volume over its own area (R16 *CONTACT, Remark 4).
        corners = segments.shape[1] - (segments[:, 3] == segments[:, 2])
        corner_t, corner_known = thickness.of_nodes_resolved(segments.ravel())
        corner_t = corner_t.reshape(segments.shape)
        corner_known = corner_known.reshape(segments.shape)
        corner_t[:, 3] = np.where(corners == 4, corner_t[:, 3], 0.0)
        on_shell = corner_known.all(axis=1)
        # SBST and SFSB are the shells' ("applies only to contact with shell
        # elements"); a solid face keeps its volume over area.
        # A segment on neither is only known through a stated SBST, which it takes.
        on_solid = np.isfinite(reference.thickness) & ~on_shell
        segment_t = np.where(on_solid, np.nan_to_num(reference.thickness),
                             PenetrationChecker._contact_thk(
                                 corner_t.sum(axis=1) / corners, sbst, kw["sfsbt"]))
        # A stated SBST replaces the segment's own thickness, so an unknown one
        # costs nothing there.
        known = (on_shell | np.isfinite(reference.thickness))[segment] \
            | ((sbst or 0.0) > 0.0)

        d1 = 0.60 * (node_t + segment_t[segment])
        if (sast or 0.0) < 0.0 or (sbst or 0.0) < 0.0:
            # "SAST and SBST can be defined as negative values, which will cause
            # the determination ... to depend only on the separation distance
            # relative to the absolute value of these thicknesses"
            d1 = 0.60 * (abs(sast or 0.0) + abs(sbst or 0.0)) * np.ones_like(distance)
            tolerance = np.abs(d1)
            known = np.ones_like(known)
        else:
            diagonal = _shorter_diagonals(self.graph.node_coordinates_of(
                segments.ravel()).reshape(*segments.shape, 3))
            tolerance = np.maximum(d1, 0.05 * diagonal[segment])
        return _TieFit(tracked, reference, segment, distance, tolerance, known,
                       known & (distance > tolerance))

    def tied_links(self, *, tiebreak: bool = True) -> np.ndarray:
        """``(k, 2)`` node ids -- what the tied contacts hold together.

        Per tie, each SURFA node that lies within the tying distance of its
        nearest SURFB segment, paired with every corner of that segment. A node
        too far away is not tied (a ``loose_tie``) and has no pair; one whose
        distance cannot be judged (a segment on neither a shell nor a solid) is
        taken as tied. ``tiebreak``: the ``..._TIEBREAK`` contacts too, held to
        the same distance -- they are tied until they fail.
        """
        pairs = []
        for kw in self.deck.keywords:
            if not isinstance(kw, ContactKeyword):
                continue
            if not (_is_tie(kw) or (tiebreak and "TIEBREAK" in kw.name.upper())):
                continue
            fit = self._tie_fit(kw)
            if fit is None:
                continue
            held = ~fit.loose
            if not held.any():
                continue
            corners = fit.reference.segments[fit.segment[held]]
            nodes = np.repeat(np.asarray(fit.tracked, np.int64)[held], corners.shape[1])
            pairs.append(np.column_stack([nodes, corners.ravel()]))
        if not pairs:
            return np.empty((0, 2), np.int64)
        return np.unique(np.concatenate(pairs), axis=0)

    def _welds(self, name, tracked, part, report: ConnectionReport) -> None:
        """Weld elements whose tied nodes all found the same reference part.

        ``tracked`` is sorted; ``part`` the reference part each tracked node tied
        to, 0 where it did not tie or the part is not known. A beam weld's two
        ends, a hex weld's eight nodes, should reach *two* sheets; ending on one
        part, the weld joins that part to itself. Only welds whose every node
        tied to a known part are judged -- a loose end is already a loose tie.
        """
        one_sided: list[int] = []
        judged = 0
        for kw in self.deck.keywords:
            if isinstance(kw, ElementBeamKeyword):
                width = 2                                   # N3 only orients
            elif isinstance(kw, ElementSolidKeyword):
                width = 8
            else:
                continue
            if not len(kw.table):
                continue
            conn = kw.connectivity[:, :width].astype(np.int64)
            pos = np.clip(np.searchsorted(tracked, conn), 0, max(len(tracked) - 1, 0))
            inside = (tracked[pos] == conn) | (conn == 0)
            weld = inside.all(axis=1) & (conn != 0).any(axis=1)
            if not weld.any():
                continue
            parts = np.where(conn[weld] == 0, -1, part[pos[weld]])
            parts = np.where(parts == -1, parts.max(axis=1, keepdims=True), parts)
            tied = (parts > 0).all(axis=1)
            judged += int(np.count_nonzero(tied))
            same = tied & (parts == parts[:, :1]).all(axis=1)
            one_sided.extend(int(e) for e in kw.ids[weld][same])
        if one_sided:
            report.issues.append(ConnectionIssue(
                "one_sided_weld", name,
                f"{len(one_sided)} of {judged} weld element(s) tie to one part only "
                f"(first: element {one_sided[0]})", tuple(one_sided)))

    def _reference(self, sid, styp) -> _Reference | None:
        """SURFB as segments: shells, solid free faces, or a segment set's segments."""
        kind = KrigingControlPoints._CONTACT_SIDE.get(int(styp or 0))
        if kind is None:
            return None
        if kind == "segment_set":
            segments = self.graph.segment_sets.get(int(sid))
            if segments is None:
                return None
            conn = np.column_stack([np.asarray(segments.segments.column(n), dtype=np.int64)
                                    for n in ("n1", "n2", "n3", "n4")])
            conn = _compact(conn)
            if not len(conn):
                return None
            # Only a segment off the shells can be a solid face that matters: the
            # search walks every solid block of the model.
            _t, on_shell = self._sides.thickness.of_nodes_resolved(conn.ravel())
            off = np.flatnonzero(~on_shell.reshape(conn.shape).all(axis=1))
            thickness = np.full(len(conn), np.nan)
            part = np.zeros(len(conn), dtype=np.int64)
            if len(off):
                thickness[off], part[off] = self._solid_face_thickness(conn[off])
            return _Reference(conn, thickness, part)
        pieces = []
        for kw, rows in self._shell_rows(kind, int(sid)):
            conn = kw.rows_connectivity(rows)[:, :4].astype(np.int64)
            pids = np.asarray(kw.table.column("pid"), dtype=np.int64)[rows]
            keep, conn = _compact(conn, with_rows=True)
            pieces.append(_Reference(conn, np.full(len(conn), np.nan), pids[keep]))
        if kind in ("part", "part_set"):
            pieces.extend(self._solid_skin(self._pids(kind, int(sid))))
        pieces = [p for p in pieces if len(p.segments)]
        if not pieces:
            return None
        return _Reference(*(np.concatenate([getattr(p, f) for p in pieces])
                            for f in ("segments", "thickness", "part")))

    def _solid_skin(self, pids) -> list[_Reference]:
        """The free faces of the parts' solids, each with its element's thickness."""
        blocks = [(kw, rows) for pid in dict.fromkeys(pids)
                  for kw, rows in self.graph._part_rows.get(pid, ())
                  if isinstance(kw, ElementSolidKeyword)]
        if not blocks:
            return []
        faces, owner_eid, owner_pid = [], [], []
        for kw, rows in blocks:
            block, owner = _solid_faces(kw.rows_connectivity(rows), with_owner=True)
            faces.append(block)
            owner_eid.append(kw.ids[rows][owner])
            owner_pid.append(np.asarray(kw.table.column("pid"), dtype=np.int64)[rows][owner])
        keep, faces = _compact(np.concatenate(faces), with_rows=True)
        owner_eid = np.concatenate(owner_eid)[keep]
        owner_pid = np.concatenate(owner_pid)[keep]
        _keys, inverse, counts = np.unique(_face_keys(faces), axis=0,
                                           return_inverse=True, return_counts=True)
        free = counts[inverse.ravel()] == 1
        free &= ~_quads_under_triangles(faces, owner_pid, free)
        faces, owner_eid, owner_pid = faces[free], owner_eid[free], owner_pid[free]
        volume = self.deck.geometry.solid_volumes(owner_eid.tolist())
        return [_Reference(faces, volume / self._areas(faces), owner_pid)]

    def _solid_face_thickness(self, segments) -> tuple[np.ndarray, np.ndarray]:
        """Per segment, volume over area of the solid it is a face of (NaN if none),
        and that solid's part (0 if none)."""
        thickness = np.full(len(segments), np.nan)
        eid, part, _face, found = solid_face_owners(self.deck, segments)
        if found.any():
            volume = self.deck.geometry.solid_volumes(eid[found].tolist())
            thickness[found] = volume / self._areas(segments[found])
        return thickness, part

    def _areas(self, segments) -> np.ndarray:
        """Area of each segment: half the cross product of its diagonals."""
        p = self.graph.node_coordinates_of(segments.ravel()).reshape(*segments.shape, 3)
        return 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)

    def _pids(self, kind: str, sid: int) -> list[int]:
        graph = self.graph
        if kind == "part":
            return [sid]
        part_set = graph.part_sets.get(sid)
        return [] if part_set is None else [int(p) for p in part_set.ids]

    # -- side resolution, by element block ------------------------------------------
    # Vectorised over the element blocks rather than element by element: the
    # per-element path goes through the graph's (family, id) dictionary, which on
    # THUMS is two million entries and half a gigabyte -- built, and then kept,
    # to answer whether a shell set is empty.
    def _side_nodes(self, kind: str, sid: int) -> np.ndarray:
        """The sorted node ids of one contact side (empty when it holds none)."""
        graph = self.graph
        if kind == "node_set":
            node_set = graph.node_sets.get(sid)
            return (sorted_unique(np.asarray(node_set.ids, dtype=np.int64))
                    if node_set is not None else _NO_NODES)
        if kind == "segment_set":
            segments = graph.segment_sets.get(sid)
            if segments is None:
                return _NO_NODES
            nodes = np.concatenate([np.asarray(segments.segments.column(n), dtype=np.int64)
                                    for n in ("n1", "n2", "n3", "n4")])
            return sorted_unique(nodes[nodes != 0])
        if kind == "shell_set":
            blocks = self._shell_rows(kind, sid)
        else:
            index = graph._part_rows
            blocks = [entry for pid in dict.fromkeys(self._pids(kind, sid))
                      for entry in index.get(pid, ())]
        if not blocks:
            return _NO_NODES
        nodes = sorted_unique(np.concatenate([_element_nodes(kw, rows).ravel()
                                          for kw, rows in blocks]))
        return nodes[nodes != 0]

    def _surface_nodes(self, kind: str, sid: int) -> np.ndarray:
        """The nodes of a side that a tie tracks: :meth:`_side_nodes`, except that a
        solid contributes the nodes of its free faces, not its interior ones."""
        if kind not in ("part", "part_set"):
            return self._side_nodes(kind, sid)
        index = self.graph._part_rows
        pids = self._pids(kind, sid)
        blocks = [(kw, rows) for pid in dict.fromkeys(pids)
                  for kw, rows in index.get(pid, ())
                  if not isinstance(kw, ElementSolidKeyword)]
        nodes = [_element_nodes(kw, rows).ravel() for kw, rows in blocks]
        nodes += [skin.segments.ravel() for skin in self._solid_skin(pids)]
        if not nodes:
            return _NO_NODES
        nodes = sorted_unique(np.concatenate(nodes))
        return nodes[nodes != 0]

    def _shell_rows(self, kind: str, sid: int) -> list[tuple]:
        """``[(shell block, rows)]`` of a part, a part set or a shell set."""
        graph = self.graph
        if kind == "shell_set":
            shell_set = graph.shell_sets.get(sid)
            if shell_set is None:
                return []
            members = sorted_unique(np.asarray(shell_set.ids, dtype=np.int64))
            out = []
            for kw in self.deck.keywords:
                if isinstance(kw, ElementShellKeyword) and len(kw.table):
                    # THUMS has thousands of shell blocks: np.isin would hash
                    # the members again for each (seconds for one shell set).
                    rows = np.flatnonzero(in_sorted(kw.ids, members))
                    if rows.size:
                        out.append((kw, rows))
            return out
        index = graph._part_rows
        return [(kw, rows) for pid in dict.fromkeys(self._pids(kind, sid))
                for kw, rows in index.get(pid, ())
                if isinstance(kw, ElementShellKeyword)]

    # -- rigid bodies -------------------------------------------------------------
    def _rigid_bodies(self, report: ConnectionReport) -> None:
        graph = self.graph
        merged = _Merges()
        holders: list[tuple[np.ndarray, int, str]] = []    # (nodes, body, source)

        for pid in graph.parts:
            if isinstance(graph.material_of_part(pid), MatRigid):
                nodes = np.asarray(graph.part_mesh([pid])[1], dtype=np.int64)
                holders.append((nodes, int(pid), f"rigid part {pid}"))
        for kw in self.deck.keywords:
            if isinstance(kw, ConstrainedNodalRigidBodyKeyword):
                pid = _plain(kw["pid"])
                nsid = _plain(kw["nsid"]) or pid           # "EQ.0: NSID = PID"
                nodes = self._node_set(nsid, report, f"nodal rigid body {pid}")
                if pid and nodes is not None:
                    holders.append((nodes, pid, f"nodal rigid body {pid}"))
            elif isinstance(kw, ConstrainedExtraNodesNodeKeyword):
                pid, nid = _plain(kw["pid"]), _plain(kw["nid"])
                if pid and nid:
                    holders.append((np.array([nid]), pid, f"extra nodes on {pid}"))
            elif isinstance(kw, ConstrainedExtraNodesSetKeyword):
                pid = _plain(kw["pid"])
                nodes = self._node_set(_plain(kw["nsid"]), report, f"extra nodes on {pid}")
                if pid and nodes is not None:
                    holders.append((nodes, pid, f"extra nodes on {pid}"))
            elif isinstance(kw, ConstrainedRigidBodiesKeyword):
                lead, other = _plain(kw["pidl"]), _plain(kw["pidc"])
                if not (lead and other):
                    continue
                if kw.is_set:
                    part_set = graph.part_sets.get(other)
                    for member in ([] if part_set is None else part_set.ids.tolist()):
                        merged.union(lead, int(member))
                else:
                    merged.union(lead, other)

        report.rigid_bodies = len({merged.find(body) for _n, body, _s in holders})
        if not holders:
            return
        node = np.concatenate([nodes for nodes, _b, _s in holders])
        body = np.concatenate([np.full(len(nodes), merged.find(b), dtype=np.int64)
                               for nodes, b, _s in holders])
        pairs = np.unique(np.stack([node, body], axis=1), axis=0)
        counts = np.bincount(np.searchsorted(sorted_unique(pairs[:, 0]), pairs[:, 0]))
        shared_nodes = sorted_unique(pairs[:, 0])[counts > 1]
        if not len(shared_nodes):
            return
        # One finding per pair of bodies, naming the nodes they share.
        sources = defaultdict(set)
        for _nodes, b, source in holders:
            sources[merged.find(b)].add(source)
        shared = pairs[np.isin(pairs[:, 0], shared_nodes)]
        by_node = defaultdict(list)
        for n, b in shared.tolist():
            by_node[n].append(b)
        by_pair = defaultdict(list)
        for n, bodies in by_node.items():
            for i, a in enumerate(bodies):
                for b in bodies[i + 1:]:
                    by_pair[(a, b)].append(n)
        for (a, b), nodes in sorted(by_pair.items()):
            where = " and ".join(sorted(sources[a]) + sorted(sources[b]))
            report.issues.append(ConnectionIssue(
                "doubly_constrained", where,
                f"{len(nodes)} node(s) in two rigid bodies that are not merged "
                f"(first: {nodes[0]})", tuple(nodes)))

    def _node_set(self, nsid, report, what) -> np.ndarray | None:
        node_set = self.graph.node_sets.get(nsid) if nsid else None
        if node_set is None:
            report.skip(what, "its node set is not in the deck")
            return None
        return np.asarray(node_set.ids, dtype=np.int64)


@dataclass
class _TieFit:
    """A tie's SURFA nodes on SURFB (:meth:`ConnectionAudit._tie_fit`): per node,
    the segment it is nearest, how far, the tying distance and whether it is
    judged (``known``) and beyond it (``loose``)."""

    tracked: list
    reference: _Reference
    segment: np.ndarray
    distance: np.ndarray
    tolerance: np.ndarray
    known: np.ndarray
    loose: np.ndarray


def tied_node_links(deck: Deck, *, tiebreak: bool = True) -> np.ndarray:
    """``(k, 2)`` node ids that the deck's tied contacts hold together: each
    tied node with the corners of the segment it is tied to
    (:meth:`ConnectionAudit.tied_links`)."""
    return ConnectionAudit(deck).tied_links(tiebreak=tiebreak)


@dataclass(frozen=True)
class _Reference:
    """A tie's reference side as segments, with what the tying distance needs."""

    segments: np.ndarray        # (S, 4) node ids; a triangle repeats n3 as n4
    thickness: np.ndarray       # (S,) a solid face's volume over area, NaN otherwise
    part: np.ndarray            # (S,) the owning part, 0 where not known


def _shorter_diagonals(points: np.ndarray) -> np.ndarray:
    """``min(reference segment diagonals)`` of ``(S, 4, 3)`` segment corners.

    Taken literally on a triangle stored as ``n4 = n3``, the two "diagonals" are
    the edges from n1 and n2 to n3 -- which is what the solver has in hand too.
    """
    return np.minimum(np.linalg.norm(points[:, 2] - points[:, 0], axis=1),
                      np.linalg.norm(points[:, 3] - points[:, 1], axis=1))


def _element_nodes(kw, rows) -> np.ndarray:
    """The nodes of element rows that belong to the element: a beam's N3 only
    orients it, and a tie tracking it would find it loose."""
    conn = kw.rows_connectivity(rows)
    return conn[:, :2] if isinstance(kw, ElementBeamKeyword) else conn


def _is_spotweld(kw) -> bool:
    return kw.name.upper().startswith("*CONTACT_SPOTWELD")


def _is_tie(kw) -> bool:
    """A tied contact with the R16 tying criterion (see the module docstring)."""
    name = kw.name.upper()
    return ((name.startswith("*CONTACT_TIED_") or name.startswith("*CONTACT_SPOTWELD"))
            and "SHELL_EDGE_TO_SOLID" not in name)


def _plain(value) -> int:
    """A card id as a plain int (0 for blank or not a plain number)."""
    return int(value) if isinstance(value, (int, np.integer)) and \
        not isinstance(value, bool) else 0


class _Merges:
    """Union-find over rigid-body part ids (``*CONSTRAINED_RIGID_BODIES``)."""

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, body: int) -> int:
        root = body
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while body != root:                                  # path compression
            self.parent[body], body = root, self.parent.get(body, body)
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra
