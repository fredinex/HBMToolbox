"""HBMToolbox.Tools.penetration -- initial (t=0) contact penetration detection.

Two shells are in contact when the gap between their reference (mid) surfaces closes
to the sum of their contact *half*-thicknesses -- LS-DYNA offsets each shell's contact
surface from the mid-plane by half its contact thickness. So an *initial penetration*
(present before the run even starts, a common cause of instant instabilities) is any
place where, for a defined ``*CONTACT``,

    mid-surface gap  <  (t_slave + t_master) / 2

:class:`PenetrationChecker` finds these, resolving the contact thickness properly:
the geometric shell thickness (:class:`~HBMToolbox.Tools.ShellThickness` -- section /
element / nodal), then the contact's own optional override (``SAST``/``SBST``) and scale
factors (``SFSAT``/``SFSBT``).

Solids and beams take part as LS-DYNA has them. A solid part's surface is the free
faces of its elements (a thick-shell part's likewise: ``*ELEMENT_TSHELL`` is read
as the eight-node solid it is to a contact), with a contact thickness of zero
("for solid elements, the node thickness is zero"), and a node is also
penetrating when it lies *inside* another solid part -- read off that part's
nearest face, whose normal points out of the element, to a depth of about one
element below the surface (an overlap deeper than that is found along its rim,
where the surfaces cross). A beam's nodes have the diameter of its contact
cylinder (:func:`beam_contact_radius`). A segment set is
a surface side too, each segment what it is a face of. The ``SAST``/``SBST`` override
is the shells' alone, as the manual says; the scale factors are the shells' and the
beams'. A single-surface contact caps the default shell thickness at 40% of the
element's shortest edge (R16 ``*CONTROL_CONTACT``, SSTHK).

Two kinds of finding, apart:

* a **penetration** (:class:`Penetration`) -- a node, or along an edge, nearer a
  surface than the contact thicknesses allow. ``*CONTACT_AUTOMATIC_GENERAL`` and
  ``*CONTACT_SINGLE_EDGE`` also look along edges (R16 theory 30.21): beams over
  their whole length, exterior shell edges (all edges with ``_INTERIOR``), as
  cylinders against each other and against the surface;
* an **edge intersection** (:class:`Intersection`) -- an edge of one surface that
  passes *through* another: the surfaces cross, whatever the thicknesses, and no
  contact would resolve it. Looked for in every contact checked.

Both two-sided and single-surface / self-contact ``*CONTACT_*`` are handled; tied
contacts are skipped (they are meant to be coincident). A blank ``SURFB`` is what
marks the single-surface form (R16 SURFB: "EQ.0: SURFB side is not applicable for
single surface contact types"). A one-way contact -- ``NODES_TO_SURFACE``,
``ONE_WAY``, ``BEAMS_TO_SURFACE`` -- checks SURFA's nodes against SURFB and not the
other way, as the solver does; any other two-sided contact checks both. For a single
surface a node is tested against every facet *except* its own topological
neighbourhood, so a smoothly continuing surface is not mis-flagged -- only a
genuinely separate piece that has come within the thickness gap (a fold, or a
distinct part of the set).

A side resolves to parts, part sets or shell sets, and also to the *global* forms --
the ones an HBM's one big contact is usually written with, which name the surface by
what they exclude rather than by a set: ``SURFATYP``/``SURFBTYP`` 5 ("include all
non-spot-weld parts") and 6 ("part set ID for exempted parts"), a ``*SET_PART_TREE``
branch (7), and a blank ``SURFA`` on a single-surface contact ("includes all parts").
"All" means every part with shells or solids, less the ``*MAT_SPOTWELD`` parts.

A non-automatic ``SURFACE_TO_SURFACE``, ``ONE_WAY_SURFACE_TO_SURFACE`` or
``NODES_TO_SURFACE`` offsets its shells by the contact thickness only when told to:
``SHLTHK`` of ``*CONTROL_CONTACT`` ("EQ.0: Thickness is not considered", the
default), or the contact's own ``THKOPT`` on optional card B, which goes first.
Without offsets the mid-surfaces are the contact surfaces: a gap below the
thicknesses is no penetration, crossed edges and nodes inside a solid still are.

Not handled: box sides, ``*PART_CONTACT`` OPTT, SOFT=2 segment thickness and its
edge treatment, Mortar contacts' own rules, and which way the segments of a
non-automatic contact face (a node is in such a contact from behind the segment's
normal). A contact whose surface side cannot
be built is listed in :attr:`PenetrationReport.skipped` -- never silently dropped,
and never reduced to a check of some other side. A contact that is measured
but has one of these rules is listed in :attr:`PenetrationReport.limited` (and
:attr:`~PenetrationReport.rules_complete` is False): its thickness gaps and crossed
edges are real findings, but the formulation's own rules were not applied, so a
clean result does not say the solver would see no penetration.

A side may also be *partly* out of scope: a node the deck gives no contact thickness
(a part whose section carries no usable thickness, a beam whose section shape gives
no radius) enters the half-gap as 0.0, and 0.0 is not a small thickness but no
answer -- the direction then needs the surfaces to be nearer than ``0.5 * t_master``
alone before it reports anything, so it under-reports, which is the expensive
direction to be wrong in. Those nodes are counted into :attr:`~.CheckReport.skipped`
too, unless an ``SAST``/``SBST`` override supplies the thickness anyway, in which case
nothing was lost.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._arrays import in_sorted, sorted_unique
from ..DynaParser import Deck
from ..DynaParser.core.field import ParameterRef
from ..DynaParser.keywords.contact import ContactKeyword
from ..DynaParser.keywords.element import (
    ElementBeamKeyword,
    ElementShellKeyword,
    ElementSolidKeyword,
    ElementTshellKeyword,
)
from ..DynaParser.keywords.mat import MatSpotweld
from ..DynaParser.keywords.section import SectionBeamKeyword
from ._faces import (  # noqa: F401 -- re-exported, tests and callers import them here
    _compact,
    _face_keys,
    _once,
    _quads_under_triangles,
    _row_keys,
    _solid_faces,
    solid_corners,
)
from .kriging import (
    KrigingControlPoints,
    _closest_point_on_triangles,
    _prune_tiers,
)
from .report import CheckReport
from .thickness import ShellThickness

#: Nodes per batch in the single-surface check -- caps the (node, facet) pair arrays
#: on a large surface without giving up the vectorised filter.
_SELF_NODE_BATCH = 20_000

#: Most (node, facet) pairs measured at once. Each costs a few hundred bytes over
#: the arrays of one batch, so this caps a batch near a gigabyte whatever the
#: search radius -- the radius, not the node count, is what sets the pairs.
_PAIR_CAP = 3_000_000

#: Nodes in the first batch, before the pairs per node are known.
_FIRST_BATCH = 2_000

#: How far below a solid's surface a node is tested for being inside it, in the
#: surface's largest facet reach (about one element). See
#: :meth:`PenetrationChecker._direction`.
_INSIDE_REACH = 2.0

#: The elements whose free faces are a contact surface of thickness zero: solids,
#: and thick shells -- eight nodes between two faces, which a contact reads as a
#: solid (R16 groups them: "for solids and thick shells"; a contact option that
#: does not "apply to solid or thick shell parts" has them "coated with null shells").
_VOLUME_ELEMENTS = (ElementSolidKeyword, ElementTshellKeyword)

#: What a node's contact thickness comes from (:meth:`PenetrationChecker._node_thickness`).
_SHELL, _BEAM, _SOLID = 0, 1, 2

#: Contact types that check SURFA's nodes against SURFB and nothing the other way.
_ONE_WAY_TYPES = ("NODES_TO_SURFACE", "ONE_WAY", "BEAMS_TO_SURFACE")


def _is_one_way(kw) -> bool:
    name = kw.name.upper()
    return any(kind in name for kind in _ONE_WAY_TYPES)


#: The contact types whose shell thickness offsets are a flag's to give (R16
#: THKOPT: "contact types 3, 5, and 10 (non-automatic surface-to-surface including
#: one-way and non-automatic nodes-to-surface)"), as the name after ``*CONTACT_``
#: begins.
_FLAGGED_OFFSET_TYPES = ("SURFACE_TO_SURFACE", "ONE_WAY_SURFACE_TO_SURFACE",
                         "NODES_TO_SURFACE")


def _offsets_by_flag(kw) -> bool:
    """Whether a contact is of a type that only offsets its shells when told to."""
    name = kw.name.upper().removeprefix("*").removeprefix("CONTACT_")
    return name.startswith(_FLAGGED_OFFSET_TYPES) and "INTERFERENCE" not in name


class _Card:
    """A contact card read with its ``&parameters`` resolved -- an HBM gives
    its contacts' SURFA, SFSAT or SAST through ``*PARAMETER`` as often as not.
    An undefined one reads as blank. Everything but ``card["field"]`` is the
    keyword's own."""

    def __init__(self, kw, graph) -> None:
        self._kw = kw
        self._graph = graph

    def __getitem__(self, name: str):
        return self._graph.value(self._kw[name])

    def __getattr__(self, name: str):
        return getattr(self._kw, name)


class _Parts(tuple):
    """A contact side given as its parts directly (:meth:`PenetrationChecker.run_parts`)
    rather than through a set id of the deck."""


class _PairCard:
    """The contact :meth:`PenetrationChecker.run_parts` checks two groups of parts
    through: an automatic surface-to-surface contact of the default kind, read as
    a :class:`_Card` is."""

    name = "CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"

    def __init__(self, a: _Parts, b: _Parts | None, thickness: float | None) -> None:
        if b is None:                  # the parts against themselves and each other
            self.name = "CONTACT_AUTOMATIC_SINGLE_SURFACE"
        t = 0.0 if thickness is None else float(thickness)
        self._values = {"surfa": a, "surfb": b, "surfatyp": None, "surfbtyp": None,
                        "sast": t, "sbst": t, "sfsat": 1.0, "sfsbt": 1.0,
                        "soft": 0, "saboxid": 0, "sbboxid": 0}

    def __getitem__(self, name: str):
        return self._values[name]


def beam_contact_radius(section, resolve=None) -> float:
    """The contact radius of a ``*SECTION_BEAM``: half its contact cylinder's diameter.

    R16 theory manual, 30.22: "The diameter of the contact cylinder is set equal to
    the square root of the area of the smallest rectangle that contains the cross
    section". So the diameter is ``sqrt(TS x TT)`` for an integrated rectangle (mean
    of the two ends), ``TS1`` for a tube (CST 1: a circle's box is its diameter
    squared), and ``sqrt(A)`` where only an area is given -- a resultant beam or a
    truss (ELFORM 2, 3, 12, 13) -- as the manual has it for a discrete beam's CA
    (ELFORM 6: "The square root of this area is used as the contact thickness").
    NaN for a section whose shape this does not resolve (CST 2, the ``SECTION``
    standard shapes, a discrete beam without CA).
    """
    values = section.values
    if resolve is not None:                         # &parameters by their values
        values = {k: resolve(v) for k, v in values.items()}
    try:
        return _beam_contact_radius(values)
    except (TypeError, ValueError):                 # a &parameter left unresolved
        return np.nan


def _beam_contact_radius(values) -> float:
    elform = int(values.get("elform") or 1)
    area = None
    if elform in (2, 3, 12, 13):
        area = values.get("a")
    elif elform == 6:
        area = values.get("ca")
    elif elform in (1, 4, 5, 9, 11) and values.get("ts1"):
        ts = 0.5 * (float(values["ts1"]) + float(values.get("ts2") or values["ts1"]))
        cst = values.get("cst") or 0
        if cst == 1:
            return 0.5 * ts
        if cst == 0 and values.get("tt1"):
            area = ts * 0.5 * (float(values["tt1"])
                               + float(values.get("tt2") or values["tt1"]))
    area = float(area) if area else 0.0
    return 0.5 * float(np.sqrt(area)) if area > 0.0 else np.nan


def _edge_mode(kw) -> str | None:
    """Which edge treatment a contact type has (R16 theory 30.21), if any:
    ``"edges only"`` for ``SINGLE_EDGE``, ``"edges"`` for ``AUTOMATIC_GENERAL``."""
    name = kw.name.upper()
    if "SINGLE_EDGE" in name:
        return "edges only"
    if "AUTOMATIC_GENERAL" in name:
        return "edges"
    return None


def _pairs_by_radius(pts, searches):
    """:meth:`PenetrationChecker._pair_batches` over ``pts`` taken smallest radius
    first, with the node indices given back in ``pts``' own order.

    A batch is queried at its largest radius, so a batch holding one long edge
    among short ones would search for all of them at the long one's reach; in
    order of radius, each batch is of a kind.
    """
    order = np.argsort(np.max([radius for _i, _t, radius in searches], axis=0),
                       kind="stable")
    ordered = [(index, tree, radius[order]) for index, tree, radius in searches]
    for node, facet, span in PenetrationChecker._pair_batches(pts[order], ordered):
        yield order[node], facet, span


def _segment_distance(p1, q1, p2, q2):
    """Closest points of two batches of segments (Ericson, 5.1.9).

    Returns ``(distance, s, t, point on 1, point on 2)``, ``s`` and ``t`` the
    parameters along each segment; a zero-length segment is a point.
    """
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = (d1 * d1).sum(1), (d2 * d2).sum(1)
    b, c, f = (d1 * d2).sum(1), (d1 * r).sum(1), (d2 * r).sum(1)
    tiny = 1e-300
    denom = a * e - b * b
    s = np.where(denom > tiny * np.maximum(a * e, tiny),
                 np.clip(np.divide(b * f - c * e, denom, out=np.zeros_like(a),
                                   where=denom != 0), 0.0, 1.0), 0.0)
    t = np.divide(b * s + f, e, out=np.zeros_like(a), where=e > tiny)
    low, high = t < 0.0, t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s = np.where(low, np.clip(np.divide(-c, a, out=np.zeros_like(a), where=a > tiny),
                              0.0, 1.0), s)
    s = np.where(high, np.clip(np.divide(b - c, a, out=np.zeros_like(a), where=a > tiny),
                               0.0, 1.0), s)
    on1, on2 = p1 + d1 * s[:, None], p2 + d2 * t[:, None]
    return np.linalg.norm(on1 - on2, axis=1), s, t, on1, on2


def _crossing(p, q, A, B, C):
    """Where each segment ``p-q`` passes through its triangle.

    Returns ``(point, through, on border)``. The ends must lie strictly on
    opposite sides of the plane -- by more than a rounding error of the segment's
    length -- so an edge that ends on the facet or runs along it is not a crossing.
    A point on the triangle's border is marked: whether that is a crossing depends
    on whether another facet shares the border (:meth:`_intersections`).
    """
    normal = np.cross(B - A, C - A)
    area2 = np.linalg.norm(normal, axis=1)
    unit = np.divide(normal, area2[:, None], out=np.zeros_like(normal),
                     where=area2[:, None] > 0)
    dp, dq = ((p - A) * unit).sum(1), ((q - A) * unit).sum(1)
    eps = 1e-9 * np.maximum(np.linalg.norm(q - p, axis=1), 1e-300)
    across = ((dp > eps) & (dq < -eps)) | ((dp < -eps) & (dq > eps))
    t = np.divide(dp, dp - dq, out=np.zeros_like(dp), where=across)
    x = p + (q - p) * t[:, None]
    # barycentric signs: inside when x is on the inner side of all three edges
    inside = np.ones(len(p), dtype=bool)
    strict = np.ones(len(p), dtype=bool)
    margin = 1e-9 * np.sqrt(np.maximum(area2, 1e-300))
    for u, v in ((A, B), (B, C), (C, A)):
        side = (np.cross(v - u, x - u) * unit).sum(1)
        tol = margin * np.linalg.norm(v - u, axis=1)
        inside &= side >= -tol
        strict &= side > tol
    through = across & inside & (area2 > 0)
    return x, through, through & ~strict


#: Directions an edge is moved along to leave a point on a facet border (see
#: :func:`_odd_crossing`): fixed, so a check gives the same answer every time, and
#: of no particular axis or diagonal, which a meshed model might be aligned with.
_NUDGES = np.array([(0.6037, 0.3721, 0.7050), (-0.2861, 0.8933, -0.3467)])


def _odd_crossing(p, q, A, B, C, reach, rows):
    """The facet of ``rows`` an edge passes through at a point on their borders,
    or ``None`` where it only touches them there.

    The segment ``p-q`` is moved sideways by a millionth of the facets' reach
    and the facets ``A, B, C`` it then crosses are counted: one (an odd number)
    where it goes through the surface, none or two where it grazes it. The
    first direction of :data:`_NUDGES` that does not run along the edge is used.
    """
    along = (q - p) / max(float(np.linalg.norm(q - p)), 1e-300)
    for nudge in _NUDGES:
        side = nudge - (nudge @ along) * along
        size = float(np.linalg.norm(side))
        if size > 0.1:
            break
    shift = side / size * 1e-6 * reach
    n = len(A)
    _x, through, _border = _crossing(np.tile(p + shift, (n, 1)),
                                     np.tile(q + shift, (n, 1)), A, B, C)
    if np.count_nonzero(through) % 2 == 0:
        return None
    return rows[int(np.flatnonzero(through)[0])]


def _segment_triangle_distance(p, q, A, B, C):
    """Distance from each segment ``p-q`` to its triangle, and where along it.

    The nearest of: either end to the triangle, the segment to each of the
    triangle's edges, and zero where the segment crosses the triangle.
    """
    if not len(p):
        return np.empty(0), np.empty(0)
    candidates, where = [], []
    for end, s in ((p, 0.0), (q, 1.0)):
        cp = _closest_point_on_triangles(end, A, B, C)
        candidates.append(np.linalg.norm(end - cp, axis=1))
        where.append(np.full(len(p), s))
    for u, v in ((A, B), (B, C), (C, A)):
        dist, s, _t, _a, _b = _segment_distance(p, q, u, v)
        candidates.append(dist)
        where.append(s)
    normal = np.cross(B - A, C - A)
    dp, dq = ((p - A) * normal).sum(1), ((q - A) * normal).sum(1)
    crossing = (dp * dq <= 0.0) & (dp != dq)
    s = np.divide(dp, dp - dq, out=np.zeros_like(dp), where=dp != dq)
    x = p + (q - p) * s[:, None]
    inside = crossing & (np.linalg.norm(
        x - _closest_point_on_triangles(x, A, B, C), axis=1) <= 1e-12 * (
            1.0 + np.linalg.norm(x, axis=1)))
    candidates.append(np.where(inside, 0.0, np.inf))
    where.append(s)
    candidates, where = np.stack(candidates), np.stack(where)
    best = np.argmin(candidates, axis=0)
    cols = np.arange(len(p))
    return candidates[best, cols], where[best, cols]


def solid_face_owners(deck, segments):
    """The solid element each segment is a face of, and that face's own winding.

    ``segments`` is ``(S, 4)`` node ids, a triangle as ``n4 = n3``. Returns
    ``(element id, part id, face, found)``: per segment the id and part of a solid
    it is a face of (0 where none), the face as that element winds it -- outward,
    whichever way the segment was written -- and the mask of the segments that
    matched. Only the solids with three or more of the segments' nodes are looked
    at, so the cost follows the segments rather than the model.
    """
    segments = np.asarray(segments, dtype=np.int64).reshape(-1, 4)
    eid = np.zeros(len(segments), dtype=np.int64)
    pid = np.zeros(len(segments), dtype=np.int64)
    face = segments.copy()
    found = np.zeros(len(segments), dtype=bool)
    if not len(segments):
        return eid, pid, face, found
    wanted = _row_keys(_face_keys(segments))
    nodes = sorted_unique(segments)
    for kw in deck.keywords:
        if not (isinstance(kw, _VOLUME_ELEMENTS) and len(kw.table)):
            continue
        conn = kw.connectivity.astype(np.int64)
        near = np.flatnonzero(in_sorted(conn, nodes).sum(axis=1) >= 3)
        if not len(near):
            continue
        faces, owner = _solid_faces(conn[near], with_owner=True)
        keep, faces = _compact(faces, with_rows=True)
        element = near[owner[keep]]
        keys = _row_keys(_face_keys(faces))
        _u, inverse = np.unique(np.concatenate([wanted, keys]), return_inverse=True)
        inverse = inverse.ravel()
        slot = np.full(len(_u), -1, dtype=np.int64)
        slot[inverse[:len(wanted)]] = np.arange(len(wanted))
        hit = slot[inverse[len(wanted):]]
        at = hit >= 0
        seg, row = hit[at], element[at]
        eid[seg] = kw.ids[row]
        pid[seg] = np.asarray(kw.table.column("pid"), dtype=np.int64)[row]
        face[seg] = faces[at]
        found[seg] = True
    return eid, pid, face, found


def _fan_codes(row) -> np.ndarray:
    """:attr:`_Surface.quad` of facets fanned from elements: ``row`` is each facet's
    element, in order, so a quad is the two facets with one."""
    code = np.zeros(len(row), dtype=np.int8)
    same = row[1:] == row[:-1]
    code[:-1][same] = 1
    code[1:][same] = 2
    return code


def _is_closed(tris) -> bool:
    """Whether triangles bound a volume: each of their edges is used an even number
    of times (twice, or more where solids meet along an edge)."""
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]),
                    axis=1)
    _u, counts = np.unique(_row_keys(edges), return_counts=True)
    return bool(len(counts)) and not (counts % 2).any()


#: Directions the rays of the containment test go along: of no particular axis or
#: diagonal, so that no edge of a meshed model is in line with them.
_RAYS = np.array([(0.4472, 0.6745, 0.5871), (-0.5127, 0.3354, 0.7907),
                  (0.7311, -0.5538, 0.3993)])
_RAYS /= np.linalg.norm(_RAYS, axis=1, keepdims=True)


def _ray_crossings(points, A, B, C, direction) -> np.ndarray:
    """How many of the triangles ``A, B, C`` each of ``points`` has ahead of it
    along ``direction``.

    The triangles and the points are projected on the plane across the direction,
    where a k-d tree (tiered by size, as elsewhere) brings the triangles near
    each point, and a point lies ahead of a triangle's crossing when its
    projection is in the triangle's. Cost follows the triangles along each ray,
    not their number.
    """
    d = direction / np.linalg.norm(direction)
    seed = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, seed)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)

    def flat(X):
        return np.column_stack([X @ u, X @ v])

    def cross2(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    P2, A2, B2, C2 = flat(points), flat(A), flat(B), flat(C)
    c2 = (A2 + B2 + C2) / 3.0
    r2 = np.sqrt(np.maximum.reduce([((V - c2) ** 2).sum(1) for V in (A2, B2, C2)]))
    normal = np.cross(B - A, C - A)
    along = normal @ d
    area = cross2(B2 - A2, C2 - A2)
    usable = np.flatnonzero((area != 0.0) & (along != 0.0))     # not edge-on to the ray
    counts = np.zeros(len(points), dtype=np.int64)
    if not len(usable):
        return counts
    searches = []
    for tier in _prune_tiers(c2[usable], r2[usable]):
        index = usable if tier.rows is None else usable[tier.rows]
        searches.append((index, tier.tree,
                         np.full(len(points), tier.reach_max * (1.0 + 1e-9) + 1e-300)))
    for pn, pf, span in PenetrationChecker._pair_batches(P2, searches):
        keep = span <= r2[pf] * (1.0 + 1e-9) + 1e-300
        pn, pf = pn[keep], pf[keep]
        p2 = P2[pn]
        sign = np.sign(area[pf])
        inside = ((cross2(B2[pf] - p2, C2[pf] - p2) * sign >= 0.0)
                  & (cross2(C2[pf] - p2, A2[pf] - p2) * sign >= 0.0)
                  & (cross2(A2[pf] - p2, B2[pf] - p2) * sign >= 0.0))
        t = ((A[pf] - points[pn]) * normal[pf]).sum(1) / along[pf]
        counts += np.bincount(pn[inside & (t > 0.0)], minlength=len(points))
    return counts


def _inside_closed(points, A, B, C) -> np.ndarray:
    """Which of ``points`` lie inside the closed surface of the triangles ``A, B, C``:
    an odd number of triangles ahead along a ray. Two rays decide; where they
    differ (a ray that ran along an edge or a corner) a third does."""
    first = _ray_crossings(points, A, B, C, _RAYS[0]) % 2 == 1
    second = _ray_crossings(points, A, B, C, _RAYS[1]) % 2 == 1
    odd = first.copy()
    split = np.flatnonzero(first != second)
    if len(split):
        third = _ray_crossings(points[split], A, B, C, _RAYS[2]) % 2 == 1
        odd[split] = third
    return odd


def _nearest_facet(points, A, B, C, centroid, reach):
    """``(distance, facet)`` from each of ``points`` to its nearest triangle.

    The nearest few centroids give a distance some triangle is within; the nearest
    triangle then has its centroid within that distance and its own reach.
    """
    n = len(points)
    best = np.full(n, np.inf)
    facet = np.full(n, -1, dtype=np.int64)
    tiers = _prune_tiers(centroid, reach)
    bound = np.full(n, np.inf)
    for tier in tiers:
        k = min(4, tier.tree.n)
        near = tier.tree.query(points, k=k)[1].reshape(n, k)
        for j in range(k):
            f = near[:, j] if tier.rows is None else tier.rows[near[:, j]]
            cp = _closest_point_on_triangles(points, A[f], B[f], C[f])
            bound = np.minimum(bound, np.linalg.norm(points - cp, axis=1))
    searches = [(np.arange(len(centroid)) if tier.rows is None else tier.rows, tier.tree,
                 bound + tier.reach_max + 1e-12) for tier in tiers]
    for pn, pf, span in PenetrationChecker._pair_batches(points, searches):
        keep = span <= bound[pn] + reach[pf] + 1e-12
        pn, pf = pn[keep], pf[keep]
        cp = _closest_point_on_triangles(points[pn], A[pf], B[pf], C[pf])
        dist = np.linalg.norm(points[pn] - cp, axis=1)
        order = np.lexsort((dist, pn))
        first = np.ones(len(order), dtype=bool)
        first[1:] = pn[order][1:] != pn[order][:-1]
        best[pn[order][first]] = dist[order][first]
        facet[pn[order][first]] = pf[order][first]
    return best, facet


@dataclass(frozen=True)
class _Surface:
    """A contact side's facets, and what each one is."""

    tris: np.ndarray            # (T, 3) node ids
    solid: np.ndarray           # (T,) a solid's free face: contact thickness 0
    part: np.ndarray            # (T,) the facet's part (0 where not known)
    #: (T,) the facet is of a solid part's *closed* skin (every edge used an even
    #: number of times), so a point can be tested for lying inside it; ``None``: none.
    closed: np.ndarray | None = None
    #: (T,) how the facet came from its element: 0 a triangle element, 1 / 2 the
    #: first / second half of a quad fanned into ``(n1, n2, n3)`` and ``(n1, n3, n4)``
    #: -- whose shared edge is the fan's diagonal; ``None``: all triangles.
    quad: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.tris)

    def quad_codes(self) -> np.ndarray:
        return (np.zeros(len(self.tris), dtype=np.int8) if self.quad is None
                else self.quad)

    def closed_mask(self) -> np.ndarray:
        return (np.zeros(len(self.tris), dtype=bool) if self.closed is None
                else self.closed)

    @classmethod
    def shells(cls, tris: np.ndarray, pid: int, quad=None) -> _Surface:
        return cls(tris, np.zeros(len(tris), dtype=bool),
                   np.full(len(tris), int(pid), dtype=np.int64), None, quad)

    @classmethod
    def of(cls, surfaces) -> _Surface:
        """Several surfaces as one."""
        surfaces = [s for s in surfaces if len(s)]
        if not surfaces:
            return _NO_SURFACE
        if len(surfaces) == 1:
            return surfaces[0]
        return cls(*(np.concatenate([getattr(s, name) for s in surfaces])
                     for name in ("tris", "solid", "part")),
                   np.concatenate([s.closed_mask() for s in surfaces]),
                   np.concatenate([s.quad_codes() for s in surfaces]))


_NO_SURFACE = _Surface(np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=bool),
                       np.empty(0, dtype=np.int64))


@dataclass(frozen=True)
class Penetration:
    """One penetrating node of a contact."""

    contact: str             # contact name (or "_ID" title / id)
    node: int                # the penetrating node id
    depth: float             # penetration depth = (t_s + t_m)/2 - gap  (> 0)
    gap: float               # mid-surface distance to the opposing surface
    slave_thickness: float   # contact thickness used on this node's side
    master_thickness: float  # contact thickness used on the opposing side
    #: For an edge finding (:meth:`PenetrationChecker._edges`), the edge's two
    #: nodes -- ``node`` is the one nearer the contact. ``None`` for a node finding.
    edge: tuple[int, int] | None = None
    #: What the node or edge struck: the facet's three nodes (a triangle of the
    #: fanned surface -- half a quad), or for an edge another edge's two.
    against: tuple[int, ...] | None = None
    #: Which contact: its ordinal among the deck's ``*CONTACT_`` keywords. Unlike
    #: ``contact``, the display name, it tells apart two contacts that are untitled
    #: and of one kind, and it is the same in a copy of the deck.
    contact_index: int = -1

    def __str__(self) -> str:
        what = (f"node {self.node}" if self.edge is None
                else f"edge {self.edge[0]}-{self.edge[1]}")
        return (f"contact {self.contact!r}: {what} penetrates by "
                f"{self.depth:.4g} (gap {self.gap:.4g} < "
                f"(t{self.slave_thickness:.3g}+t{self.master_thickness:.3g})/2)")


@dataclass(frozen=True)
class Intersection:
    """An edge that passes *through* a facet: the surfaces cross.

    Not a penetration in the contact's sense -- it does not depend on any
    thickness, and no contact thickness would resolve it: the two mid-surfaces
    themselves intersect (PRIMER calls these crossed edges). The edge is one of
    the triangulated surface's -- an element edge, a quad's diagonal, or a beam.
    """

    contact: str
    edge: tuple[int, int]
    facet: tuple[int, int, int]
    point: tuple[float, float, float]
    contact_index: int = -1      # as :attr:`Penetration.contact_index`
    #: The edge is only a diagonal of the triangulation of a quad (or a solid's
    #: quad face) and a side of no element: evidence of the crossing, not a crossed
    #: element edge. Edges of elements and beams are not.
    diagonal: bool = False

    def __str__(self) -> str:
        x, y, z = self.point
        a, b, c = self.facet
        what = "triangulation diagonal" if self.diagonal else "edge"
        return (f"contact {self.contact!r}: {what} {self.edge[0]}-{self.edge[1]} passes "
                f"through facet {a}-{b}-{c} at ({x:.4g}, {y:.4g}, {z:.4g})")


@dataclass(frozen=True)
class CoincidentSolid:
    """Two distinct solid elements that occupy the same volume."""

    contact: str
    elements: tuple[int, int]
    parts: tuple[int, int]
    nodes: tuple[tuple[int, ...], tuple[int, ...]]
    contact_index: int = -1

    def __str__(self) -> str:
        a, b = self.elements
        pa, pb = self.parts
        return (f"contact {self.contact!r}: solid {a} (part {pa}) coincides "
                f"with solid {b} (part {pb})")


@dataclass(frozen=True)
class Limited:
    """A contact that was checked geometrically, but whose formulation has rules this
    check does not apply (see :attr:`PenetrationReport.limited`)."""

    contact: str             # the display name
    contact_index: int
    reason: str

    def __str__(self) -> str:
        return f"{self.contact}: {self.reason}"


@dataclass
class PenetrationReport(CheckReport):
    """The result of :meth:`PenetrationChecker.run`.

    ``contacts_checked`` counts the contacts actually measured; one whose side this
    cannot resolve or triangulate is in :attr:`~.CheckReport.skipped` (see the module
    docstring's scope note), never dropped in silence.
    """

    penetrations: list[Penetration] = field(default_factory=list)
    #: Edges that pass through a facet (:class:`Intersection`), apart from the
    #: penetrations: the surfaces cross, whatever the thicknesses.
    intersections: list[Intersection] = field(default_factory=list)
    contacts_checked: int = 0
    #: Contacts that were measured geometrically (thickness gaps, crossed edges) but
    #: whose own rules are not fully evaluated -- a mortar contact, SOFT=2, a box on
    #: a side, ``*PART_CONTACT`` OPTT. Apart from :attr:`~.CheckReport.skipped`, which
    #: is what could not be measured at all: ``complete`` stays "every contact was
    #: measured", and :attr:`rules_complete` is the other question.
    limited: list[Limited] = field(default_factory=list)
    coincident_solids: list[CoincidentSolid] = field(default_factory=list)

    @property
    def rules_complete(self) -> bool:
        """True when no checked contact has rules this check leaves out."""
        return not self.limited

    @property
    def crossed_edges(self) -> list[Intersection]:
        """The intersections whose edge is an element's (or a beam), not only a
        diagonal of the triangulation."""
        return [x for x in self.intersections if not x.diagonal]

    @property
    def ok(self) -> bool:
        """True if there are no penetrations, crossings or coincident solids."""
        return not (self.penetrations or self.intersections or self.coincident_solids)

    def worst(self, n: int = 10) -> list[Penetration]:
        """The ``n`` deepest penetrations."""
        return sorted(self.penetrations, key=lambda p: p.depth, reverse=True)[:n]

    def summary(self) -> str:
        header = f"initial penetration: {self.contacts_checked} contact(s) checked"
        if not self.complete:
            header += f" ({self.coverage()})"
        if self.ok:
            return header + " -- none" + self._limits()
        found = []
        if self.penetrations:
            edges = sum(p.edge is not None for p in self.penetrations)
            nodes = len(self.penetrations) - edges
            found.append(f"{nodes} penetrating node(s)")
            if edges:
                found.append(f"{edges} edge(s)")
            found.append(f"deepest {max(p.depth for p in self.penetrations):.4g}")
        elements = len(self.crossed_edges)
        if elements:
            found.append(f"{elements} edge intersection(s)")
        if len(self.intersections) > elements:
            found.append(f"{len(self.intersections) - elements} more via "
                         "triangulation diagonal(s)")
        if self.coincident_solids:
            found.append(f"{len(self.coincident_solids)} coincident solid pair(s)")
        return header + " -- " + ", ".join(found) + self._limits()

    def _limits(self) -> str:
        if not self.limited:
            return ""
        return (f"; rules not fully applied in {len(self.limited)} contact(s): "
                + ", ".join(sorted({x.reason for x in self.limited})))


class PenetrationChecker:
    """Initial contact-penetration check for a deck (see the module docstring).

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to check.
    contacts : sequence of ContactKeyword, optional
        Restrict to these contacts; ``None`` (default) checks every non-tied
        ``*CONTACT_*``.
    """

    def __init__(self, deck: Deck, *, contacts: Sequence | None = None) -> None:
        if not isinstance(deck, Deck):
            raise TypeError("PenetrationChecker expects a Deck")
        self.deck = deck
        self.graph = deck.graph
        self._only = None if contacts is None else {id(c) for c in contacts}
        self.thickness = ShellThickness(deck)
        self._by_part: dict[int, np.ndarray] | None = None   # see _facets_by_part()
        self._by_part_quad: dict[int, np.ndarray] = {}
        self._skins: dict[int, _Surface] = {}                # see _solid_skins()
        self._on_solid: np.ndarray | None = None             # see _solid_nodes()
        self._on_beam: tuple | None = None                   # see _beam_nodes()
        self._radii: dict | None = None                      # see _beam_radii()
        self._caps: tuple | None = None                      # see _edge_caps()
        self._capped = False                                 # see _caps_thickness()
        self._offsets = True                                 # see _shell_offsets()

    def run(self, *, tol: float = 1e-6, rel_tol: float = 1e-3, neighbor_rings: int = 1,
            focus=None, baseline: PenetrationReport | None = None,
            progress=None) -> PenetrationReport:
        """Check every eligible contact and return a :class:`PenetrationReport`.

        A penetration is ignored when it is shallower than ``rel_tol`` times the
        contact distance of its pair -- ``(t_node + t_facet) / 2``, the gap at which
        the two just touch -- or than ``tol`` (model units), whichever is larger.
        The relative one is the default's working part: a body model is built with
        its surfaces *at* the contact distance, and a node there is a thousandth of
        a millimetre in or out by the rounding of its coordinates (on THUMS AM50
        v4.1, 2148 of 3904 findings at ``rel_tol=0``); 0.1 % of the contact
        thickness is the same in any unit system. ``tol`` is the floor where no
        thickness is involved (a node inside a solid). ``neighbor_rings`` controls the
        single-surface self-contact filter: a node is not tested against facets in
        its own ``neighbor_rings``-ring topological neighbourhood (default 1), so a
        smoothly continuing surface is not mistaken for a self-penetration.

        ``focus`` and ``baseline`` check a deck that differs from the one
        ``baseline`` was made of **only in where some nodes are**: ``focus`` is
        those nodes' coordinates, before and after (``(K, 3)``).
        The checker remeasures nearby nodes and possible occupants of a moved
        closed skin, retaining the other nodal findings from ``baseline``.
        Coincident solid pairs are recomputed from current coordinates.
        What is counted as unresolved is
        counted over every node, as in a full run. On a body model it is the
        difference between measuring the whole global contact and a patch.

        ``progress(done, total, name)``, if given, is called before each contact
        is measured (and once at the end, ``done == total``); it may raise to stop
        the check -- a window's *Cancel* -- and the exception passes through.
        """
        from scipy.spatial import cKDTree

        self._rel = max(float(rel_tol), 0.0)
        self._focus = None
        self._measured: dict[int, set] = {}
        self._hot: dict[int, np.ndarray] = {}      # see _intersections()
        self._solid_sides = []
        self._ident = -1
        if focus is not None and baseline is not None:
            focus = np.asarray(focus, dtype=float).reshape(-1, 3)
            self._focus = cKDTree(focus) if len(focus) else False
        report = PenetrationReport()
        todo = []
        ordinal = -1
        for kw in self.deck.keywords:
            if not isinstance(kw, ContactKeyword):
                continue
            ordinal += 1          # among all contacts, so a copy of the deck agrees
            if "TIED" in kw.name.upper():
                continue
            if self._only is not None and id(kw) not in self._only:
                continue
            todo.append((ordinal, kw))
        for done, (ordinal, kw) in enumerate(todo):
            name = self._contact_name(kw)
            if progress is not None:
                progress(done, len(todo), name)
            self._ident = ordinal
            self._check_contact(_Card(kw, self.graph), name, report, tol, neighbor_rings)
        self._check_coincident_solids(report)
        if progress is not None:
            progress(len(todo), len(todo), "")
        if self._focus is not None:
            # The nodes not measured here are as the baseline had them.
            # Edges are checked whole every time, so none of the baseline's is kept.
            kept = [pen for pen in baseline.penetrations
                    if pen.contact_index in self._measured
                    and pen.node not in self._measured[pen.contact_index]
                    and pen.edge is None]
            report.penetrations = kept + report.penetrations
            # A crossing none of whose nodes moved is as the baseline had it; the
            # ones a moved node takes part in were looked for again (_intersections).
            if self._focus is False:
                report.intersections = list(baseline.intersections)
            elif baseline.intersections:
                # Dropped are the crossings that were looked for again: a moved edge,
                # or a facet that shares a node with one that has a moved node (its
                # border decision may have changed; see _intersections()).
                ids = sorted_unique([n for x in baseline.intersections
                                     for n in (*x.edge, *x.facet)])
                moved = dict(zip(ids.tolist(), self._moved(
                    self.graph.node_coordinates_of(ids)).tolist(), strict=True))
                hot = self._hot

                def retested(x) -> bool:
                    if any(moved[n] for n in x.edge):
                        return True
                    near = hot.get(x.contact_index)
                    return near is not None and bool(in_sorted(x.facet, near).any())

                report.intersections = [
                    x for x in baseline.intersections if not retested(x)
                ] + report.intersections
        return report

    def run_parts(self, parts_a, parts_b=None, *, tol: float = 1e-6,
                  rel_tol: float = 1e-3, neighbor_rings: int = 1,
                  thickness: float | None = None) -> PenetrationReport:
        """Check two groups of parts against each other as if a contact joined them.

        The contact is an ``*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE`` with
        ``parts_a`` as SURFA and ``parts_b`` as SURFB, whether or not the deck has
        one: both ways, at the parts' own shell thicknesses (``thickness``, if
        given, is the SAST / SBST override of both sides), and the crossed edges of
        either side through the other. ``parts_b`` left out, or the same parts as
        ``parts_a``, is the single-surface form: the parts against themselves and
        each other. A part on both sides is in both, as in a real contact.

        It is the question "do these two touch?" asked of two parts that may share
        no contact, or of two picked out of a body model's one global contact
        without measuring the rest. ``tol``, ``rel_tol`` and ``neighbor_rings``
        are :meth:`run`'s. The findings carry the contact name ``"A <-> B"`` (the
        part ids) and ``contact_index`` -1.
        """
        a = _Parts(int(p) for p in parts_a)
        b = None if parts_b is None else _Parts(int(p) for p in parts_b)
        if not a:
            raise ValueError("run_parts needs at least one part on side A")
        missing = [p for p in (*a, *(b or ())) if p not in self.graph.parts]
        if missing:
            raise KeyError(f"no *PART {', '.join(map(str, missing))} in the deck")
        if b is not None and set(b) == set(a):
            b = None
        self._rel = max(float(rel_tol), 0.0)
        self._focus = None
        self._measured = {}
        self._hot = {}
        self._solid_sides = []
        self._ident = -1
        name = "+".join(map(str, a)) + " <-> " + "+".join(map(str, b if b else a))
        card = _PairCard(a, b, thickness)
        report = PenetrationReport()
        self._check_contact(card, name, report, tol, neighbor_rings)
        self._check_coincident_solids(report)
        return report

    def contacts_between(self, parts_a, parts_b=None) -> list[ContactKeyword]:
        """The deck's non-tied contacts that hold a part of ``parts_a`` against a
        part of ``parts_b`` -- on opposite sides of a two-sided contact, or both
        on the surface of a single-surface one (``parts_b`` left out: the parts
        of ``parts_a`` against each other or themselves, single-surface only).

        Whether the solver would see the two touch at all: a pair :meth:`run_parts`
        finds penetrating is a real problem only where such a contact exists. A
        side given by nodes or segments rather than parts is not read here.
        """
        a = {int(p) for p in parts_a}
        b = a if parts_b is None else {int(p) for p in parts_b}
        found = []
        for kw in self.deck.keywords:
            if not isinstance(kw, ContactKeyword) or "TIED" in kw.name.upper():
                continue
            card = _Card(kw, self.graph)
            if self._two_sided(card):
                if parts_b is None:
                    continue
                s = set(self._side_parts(card["surfa"], card["surfatyp"]) or ())
                m = set(self._side_parts(card["surfb"], card["surfbtyp"]) or ())
                if (a & s and b & m) or (a & m and b & s):
                    found.append(kw)
            else:
                every = not self._defined(card["surfa"])
                side = set(self._side_parts(card["surfa"], card["surfatyp"], every) or ())
                if a & side and b & side:
                    found.append(kw)
        return found

    def _check_contact(self, kw, name: str, report: PenetrationReport, tol: float,
                       neighbor_rings: int) -> None:
        """Measure one contact ``kw`` (a :class:`_Card`) into ``report``."""
        self._capped = self._caps_thickness(kw)
        self._offsets = self._shell_offsets(kw)

        # What the contact *is* comes from the card, not from what we managed to
        # triangulate: a two-sided contact stays two-sided even if a side yields no
        # facets (a solid part, a node set) -- it is then skipped, not quietly
        # re-read as a self-contact of the other side. R16 SURFB: "EQ.0: SURFB side
        # is not applicable for single surface contact types" -- a blank SURFB is
        # exactly the single-surface signature.
        if self._two_sided(kw):
            s_nodes, s_surf = self._side(kw["surfa"], kw["surfatyp"])
            m_nodes, m_surf = self._side(kw["surfb"], kw["surfbtyp"])
            if not (len(s_nodes) and len(m_nodes)):
                report.skip(name, "a side could not be resolved")
                return
            # SURFA's nodes against SURFB's surface is every contact's own
            # check; the reverse is a two-way contact's only. A one-way contact
            # (nodes, beams or ONE_WAY to a surface) never looks at SURFB's nodes.
            one_way = _is_one_way(kw)
            if not len(m_surf) or not (one_way or len(s_surf)):
                report.skip(name, "no facets on a side")
                return
            report.contacts_checked += 1
            self._note_limits(kw, name, report, (
                *(self._side_parts(kw["surfa"], kw["surfatyp"]) or ()),
                *(self._side_parts(kw["surfb"], kw["surfbtyp"]) or ())))
            # A node on both sides (a merged boundary, or SURFB of every part with
            # SURFA's among them) is still tested, but not against the facets of
            # its own neighbourhood on the other side: that is the same mesh.
            s_thk, m_thk = (kw["sast"], kw["sfsat"]), (kw["sbst"], kw["sfsbt"])
            self._direction(s_nodes, m_surf, name, s_thk, m_thk, tol, report,
                            shared_rings=neighbor_rings)
            if not one_way:
                self._direction(m_nodes, s_surf, name, m_thk, s_thk, tol, report,
                                shared_rings=neighbor_rings)
            s_parts = self._side_parts(kw["surfa"], kw["surfatyp"])
            m_parts = self._side_parts(kw["surfb"], kw["surfbtyp"])
            self._record_solid_sides(name, s_parts, m_parts)
            hot = self._hot_nodes(s_surf, m_surf)
            self._intersections(self._crossing_edges(s_surf, s_parts), m_surf,
                                name, report, hot)
            self._intersections(self._crossing_edges(m_surf, m_parts), s_surf,
                                name, report, hot)
        else:
            # Single-surface / self-contact: SURFA is the whole surface, and a node
            # may penetrate *any* facet of it -- including of its own part. A blank
            # SURFA is not "no side": R16 SURFA "EQ.0: Includes all parts in the
            # case of single surface contact types" -- the global contact.
            all_parts = not self._defined(kw["surfa"])
            nodes, surf = self._side(kw["surfa"], kw["surfatyp"], all_parts=all_parts)
            edges = _edge_mode(kw)
            if not len(nodes):
                report.skip(name, "a side could not be resolved")
                return
            if not len(surf) and edges is None:
                report.skip(name, "no facets on a side")
                return
            report.contacts_checked += 1
            parts = self._side_parts(kw["surfa"], kw["surfatyp"], all_parts)
            self._note_limits(kw, name, report, parts)
            thk = (kw["sast"], kw["sfsat"])
            if edges != "edges only":
                self._direction(nodes, surf, name, thk, thk, tol, report,
                                rings=neighbor_rings)
                self._record_solid_sides(name, parts, parts)
            self._intersections(self._crossing_edges(surf, parts), surf, name, report,
                                self._hot_nodes(surf))
            if edges is not None:
                if parts is None:
                    report.skip(name, "edges of a side not given by parts")
                else:
                    self._edges(parts, surf, name, thk, tol, report,
                                interior="INTERIOR" in kw.name.upper(),
                                edges_only=edges == "edges only",
                                rings=neighbor_rings)

    def _record_solid_sides(self, name, parts_a, parts_b) -> None:
        """Register part-based sides with solid contact facets."""
        a = {p for p in parts_a or () if len(self._skins.get(p, _NO_SURFACE))}
        b = a if parts_a is parts_b else {
            p for p in parts_b or () if len(self._skins.get(p, _NO_SURFACE))}
        if a and b:
            self._solid_sides.append((name, self._ident, a, b))

    def _check_coincident_solids(self, report: PenetrationReport) -> None:
        """Check exact element coincidence on contacts defined by parts."""
        if not self._solid_sides:
            return
        parts = sorted_unique([pid for _, _, a, b in self._solid_sides
                               for side in (a, b) for pid in side])
        conn, ids, pids = [], [], []
        for kw in self.deck.keywords:
            if not isinstance(kw, _VOLUME_ELEMENTS) or not len(kw.table):
                continue
            owner = np.asarray(kw.table.column("pid"), dtype=np.int64)
            rows = np.flatnonzero(in_sorted(owner, parts))
            if len(rows):
                conn.append(solid_corners(kw.rows_connectivity(rows)))
                ids.append(kw.ids[rows])
                pids.append(owner[rows])
        if sum(map(len, conn)) < 2:
            return
        conn, ids, pids = map(np.concatenate, (conn, ids, pids))
        nodes = sorted_unique(conn.ravel())
        xyz = self.graph.node_coordinates_of(nodes, missing="nan")

        # Equal bounds are necessary for coincident elements. Sort the bounds
        # once across the eligible parts, then compare actual faces only among
        # elements with equal bounds.
        bounds = np.empty((len(conn), 6))
        for start in range(0, len(conn), _SELF_NODE_BATCH):
            block = conn[start:start + _SELF_NODE_BATCH]
            corners = np.where(block != 0, block, block[:, :1])
            points = xyz[np.searchsorted(nodes, corners)]
            bounds[start:start + len(block), :3] = points.min(axis=1)
            bounds[start:start + len(block), 3:] = points.max(axis=1)
        order = np.lexsort(bounds.T)
        ordered = bounds[order]
        same = (ordered[1:] == ordered[:-1]).all(axis=1)
        starts = np.flatnonzero(same & ~np.r_[False, same[:-1]])
        stops = 2 + np.flatnonzero(same & ~np.r_[same[1:], False])

        for start, stop in zip(starts, stops, strict=True):
            matches = {}
            for row in order[start:stop]:
                key = self._solid_geometry_key(conn[row], nodes, xyz, bounds[row])
                if key is not None:
                    matches.setdefault(key, []).append(row)
            for rows in matches.values():
                for a, b in itertools.combinations(rows, 2):
                    for name, ordinal, side_a, side_b in self._solid_sides:
                        if pids[a] in side_a and pids[b] in side_b:
                            pair = a, b
                        elif pids[b] in side_a and pids[a] in side_b:
                            pair = b, a
                        else:
                            continue
                        report.coincident_solids.append(CoincidentSolid(
                            name, tuple(int(ids[r]) for r in pair),
                            tuple(int(pids[r]) for r in pair),
                            tuple(tuple(sorted({int(n) for n in conn[r] if n}))
                                  for r in pair), ordinal))

    @staticmethod
    def _solid_geometry_key(conn, nodes, xyz, bounds):
        """A corner-face key independent of node IDs, rotation and winding."""
        scale = np.max(bounds[3:] - bounds[:3])
        if not np.isfinite(scale) or scale <= 0.0:
            return None
        faces = _compact(_solid_faces(conn[None, :]))
        if not len(faces):
            return None
        coords = xyz[np.searchsorted(nodes, faces)]
        shifted = (coords - bounds[:3]) / scale
        a, b, c, d = shifted.transpose(1, 0, 2)
        volume6 = np.sum(a * (np.cross(b, c) + np.cross(c, d)))
        if abs(volume6) <= np.finfo(float).eps * len(faces):
            return None

        key = []
        for face, points in zip(faces, coords, strict=True):
            vertices = [tuple(p) for p in points[:3 if face[3] == face[2] else 4]]
            start = vertices.index(min(vertices))
            vertices = tuple(vertices[start:] + vertices[:start])
            key.append(min(vertices, (vertices[0], *vertices[:0:-1])))
        return tuple(sorted(key))

    def _note_limits(self, kw, name: str, report, parts) -> None:
        for reason in self._limits_of(kw, parts):
            report.limited.append(Limited(name, self._ident, reason))

    def _limits_of(self, kw, parts) -> list[str]:
        """What of this contact's formulation the check leaves out (module docstring)."""
        upper = kw.name.upper()
        reasons = []
        if "MORTAR" in upper:
            reasons.append("mortar contact rules")
        if _offsets_by_flag(kw):
            # Such a contact has a side: a node is in it from behind the segment's
            # normal. Which way a shell's segments face is not read here.
            reasons.append("segment orientation of a non-automatic contact"
                           + ("" if self._offsets else " (no shell thickness offsets)"))
        try:
            if kw["soft"] == 2:
                reasons.append("SOFT=2 segment thickness and edges")
        except KeyError:
            pass
        if any(self._number(kw[f]) > 0 for f in ("saboxid", "sbboxid")):
            reasons.append("contact box")
        for pid in dict.fromkeys(parts or ()):
            part = self.graph.parts.get(pid)
            try:
                optt = self._number(part["optt"]) if part is not None else 0.0
            except KeyError:
                optt = 0.0
            if optt > 0.0:
                reasons.append("*PART_CONTACT OPTT")
                break
        return reasons

    def _number(self, value) -> float:
        try:
            return float(self.graph.value(value) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _moved(self, xyz: np.ndarray) -> np.ndarray:
        """Which of ``xyz`` are where a moved node is now (or was): the focus holds
        both positions of every moved node, and nothing else sits exactly there."""
        dist, _ = self._focus.query(xyz, k=1)
        return dist <= 1e-9 * (1.0 + np.abs(xyz).max(axis=1))

    def _near_focus(self, pts: np.ndarray, radius) -> np.ndarray:
        """Which of ``pts`` a moved node came within ``radius`` of (all, unfocused)."""
        if self._focus is None:
            return np.ones(len(pts), dtype=bool)
        if self._focus is False:
            return np.zeros(len(pts), dtype=bool)
        dist, _ = self._focus.query(pts, k=1)
        return dist <= np.asarray(radius) * (1.0 + 1e-9) + 1e-9

    def _record(self, ids) -> None:
        if self._focus is not None:
            self._measured.setdefault(self._ident, set()).update(int(i) for i in ids)

    @classmethod
    def _two_sided(cls, kw) -> bool:
        """Whether a contact has a SURFB side: a SURFB id, or ``SURFBTYP`` 5, whose
        id "is ignored" -- all non-spot-weld parts, blank or not."""
        try:
            every = int(kw["surfbtyp"] or 0) == 5
        except (TypeError, ValueError):
            every = False
        return cls._defined(kw["surfb"]) or every

    @staticmethod
    def _defined(sid) -> bool:
        """True if a contact side names a set / part at all.

        Nothing more: a blank ``SURFB`` marks the single-surface form, but a blank
        ``SURFA`` on such a contact means *every part*, not "no side" -- so this is a
        test of the field, and what a blank means is the caller's business.
        """
        if isinstance(sid, ParameterRef):
            return True       # it names something; whether it resolves is the side's business
        if isinstance(sid, _Parts):
            return bool(sid)
        return sid is not None and int(sid) != 0

    def _side(self, sid, styp, *, all_parts: bool = False) -> tuple[np.ndarray, _Surface]:
        """The ``(sorted node ids, surface)`` of one contact side.

        A side of parts is its shells and its solids' free faces, and its nodes are
        the nodes of that surface -- a solid's interior nodes are in no contact --
        plus those of any other element on the parts (a beam, a discrete): they
        are tested, and reported where no thickness is known for them. A node or
        segment set has nodes and no surface.
        """
        parts = self._side_parts(sid, styp, all_parts)
        kind = (None if styp is None
                else KrigingControlPoints._CONTACT_SIDE.get(int(styp)))
        if parts is not None:
            surface = self._parts_surface(parts)
            nodes = [surface.tris.ravel(), self._other_element_nodes(parts)]
            return sorted_unique(np.concatenate(nodes)), surface
        if kind == "shell_set" and self._defined(sid):
            es = self.graph.shell_sets.get(int(sid))
            fans = ([] if es is None else
                    [self._fan(nodes) for nodes in self.graph.elements_nodes(es.ids, "shell")])
            tris = np.asarray([tri for fan in fans for tri in fan],
                              dtype=np.int64).reshape(-1, 3)
            quad = np.array([c for fan in fans for c in
                             ((1, 2) if len(fan) == 2 else (0,) * len(fan))], dtype=np.int8)
            return sorted_unique(tris), _Surface(tris, np.zeros(len(tris), dtype=bool),
                                                 np.zeros(len(tris), dtype=np.int64),
                                                 None, quad)
        if kind == "segment_set" and self._defined(sid):
            segments = self.graph.segment_sets.get(int(sid))
            if segments is not None:
                return self._segment_surface(np.column_stack(
                    [np.asarray(segments.segments.column(n), dtype=np.int64)
                     for n in ("n1", "n2", "n3", "n4")]))
        nodes = KrigingControlPoints._contact_side_nodes(self.graph, sid, styp)
        return np.array(sorted(nodes), dtype=np.int64), _NO_SURFACE

    def _segment_surface(self, conn) -> tuple[np.ndarray, _Surface]:
        """A segment set as a contact side: its nodes, and its segments as facets.

        A segment is what it is a face of. On shells -- every corner has a shell
        thickness -- it is a shell facet with its corners' thickness. Otherwise, if
        it is a face of a solid, it is that solid's face: thickness 0, the part the
        solid belongs to, and wound as the solid winds it, so its normal points out
        whichever way round the set lists it -- which is what the inside test reads.
        On neither, it is a facet whose thickness is not known, and is reported so.
        """
        conn = _compact(conn)
        if not len(conn):
            return np.empty(0, dtype=np.int64), _NO_SURFACE
        _t, resolved = self.thickness.of_nodes_resolved(conn.ravel())
        on_shell = resolved.reshape(conn.shape).all(axis=1)
        _eid, pid, face, found = solid_face_owners(self.deck, conn)
        solid = found & ~on_shell
        tris, row = self._fan_block(np.where(solid[:, None], face, conn))
        return sorted_unique(conn), _Surface(tris, solid[row], pid[row], None,
                                              _fan_codes(row))

    def _side_parts(self, sid, styp, all_parts: bool = False) -> list[int] | None:
        """The parts a side is made of, or ``None`` for a side not given by parts
        (a node, shell or segment set)."""
        if isinstance(sid, _Parts):
            return list(sid)
        parts = self._all_form_parts(sid, styp, all_parts=all_parts)
        if parts is not None:
            return parts
        kind = (None if styp is None
                else KrigingControlPoints._CONTACT_SIDE.get(int(styp)))
        if kind == "part" and self._defined(sid):
            return [int(sid)]
        if kind == "part_set" and self._defined(sid):
            ps = self.graph.part_sets.get(int(sid))
            return [] if ps is None else list(dict.fromkeys(int(p) for p in ps.ids))
        return None

    def _all_form_parts(self, sid, styp, *, all_parts: bool = False) -> list[int] | None:
        """The parts of an *include-all* side form, or ``None`` for an ordinary one.

        Three forms in R16 name a side by what it *excludes* rather than by a set:
        ``SURFATYP`` / ``SURFBTYP`` ``EQ.5`` ("include all non-spot-weld parts",
        SURFA ignored) and ``EQ.6`` ("part set ID for exempted parts. All
        non-exempted parts (except spot-weld parts) are included"), plus a blank
        ``SURFA`` on a single-surface contact ("includes all parts") -- which the
        caller marks with ``all_parts``, since only it knows the contact is
        single-surface.

        "All" here means every part with a surface -- shells or solids -- less the
        ``*MAT_SPOTWELD`` parts for 5 and 6. ``EQ.7`` (a ``*SET_PART_TREE``
        branch) is its parts and its sub-branches'. One that does not fully
        resolve (an undefined sub-branch) returns ``None``, so its contact is
        reported as skipped rather than read as smaller.
        """
        code = None if styp is None else int(styp)
        if all_parts:
            return self._surface_parts()
        if code in (5, 6):
            exempt = set()
            if code == 6:
                ps = self.graph.part_sets.get(int(sid or 0))
                exempt = {int(p) for p in ps.ids} if ps is not None else set()
            return [p for p in self._surface_parts()
                    if p not in exempt and not self._spotweld(p)]
        if code == 7:
            parts, unresolved = self.graph.branch_parts(int(sid or 0))
            return None if unresolved else parts
        return None

    def _spotweld(self, pid: int) -> bool:
        return isinstance(self.graph.material_of_part(pid), MatSpotweld)

    def _other_element_nodes(self, parts) -> np.ndarray:
        """Nodes of the parts' elements that are neither shells nor solids."""
        index = self.graph._part_rows
        nodes = [kw.rows_connectivity(rows)[:, :2] if isinstance(kw, ElementBeamKeyword)
                 else kw.rows_connectivity(rows)
                 for pid in dict.fromkeys(parts) for kw, rows in index.get(pid, ())
                 if not isinstance(kw, (ElementShellKeyword, *_VOLUME_ELEMENTS))]
        if not nodes:
            return np.empty(0, dtype=np.int64)
        flat = np.concatenate([n.ravel() for n in nodes]).astype(np.int64)
        return flat[flat != 0]

    def _node_thickness(self, nids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(thickness, resolved, kind)`` of each node, by what it is on.

        A shell node has its shell thickness (``kind`` :data:`_SHELL`). A node on
        no shell but a beam has the beam's contact diameter (:func:`beam_contact_radius`)
        and :data:`_BEAM`. A node on
        neither but a solid has 0, the manual's "for solid elements, the node
        thickness is zero", and :data:`_SOLID`. Any of these is resolved; a node on
        none of them, or on a beam whose section gives no radius, is not.
        """
        nids = np.asarray(nids, dtype=np.int64)
        thickness, resolved = self.thickness.of_nodes_resolved(nids)
        kind = np.full(len(nids), _SHELL, dtype=np.int8)
        if not resolved.all():
            beam_ids, beam_t = self._beam_nodes()
            if len(beam_ids):
                pos = np.clip(np.searchsorted(beam_ids, nids), 0, len(beam_ids) - 1)
                on_beam = ~resolved & (beam_ids[pos] == nids)
                kind[on_beam] = _BEAM
                known = on_beam & np.isfinite(beam_t[pos])
                thickness[known] = beam_t[pos][known]
                resolved |= known
        if not resolved.all():
            solid = self._solid_nodes()
            if len(solid):
                pos = np.clip(np.searchsorted(solid, nids), 0, len(solid) - 1)
                solid_only = ~resolved & (kind == _SHELL) & (solid[pos] == nids)
                kind[solid_only] = _SOLID
                resolved |= solid_only
        return thickness, resolved, kind

    def _beam_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """``(node ids, contact diameter)`` over every beam's end nodes, built once.

        A node on several beams takes the largest; one whose every beam's section
        gives no radius is NaN.
        """
        if self._on_beam is None:
            radius = self._beam_radii()
            nodes, diameters = [], []
            for kw in self.deck.keywords:
                if not (isinstance(kw, ElementBeamKeyword) and len(kw.table)):
                    continue
                pids = np.asarray(kw.table.column("pid"), dtype=np.int64)
                uniq, spread = np.unique(pids, return_inverse=True)
                per_part = np.array([2.0 * radius.get(self._secid(int(p)), np.nan)
                                     for p in uniq.tolist()])
                d = per_part[spread]
                conn = kw.connectivity[:, :2].astype(np.int64)
                nodes.append(conn.ravel())
                diameters.append(np.repeat(d, 2))
            if nodes:
                ids, d = np.concatenate(nodes), np.concatenate(diameters)
                order = np.lexsort((-np.nan_to_num(d, nan=-np.inf), ids))
                ids, d = ids[order], d[order]
                first = np.ones(len(ids), dtype=bool)
                first[1:] = ids[1:] != ids[:-1]
                self._on_beam = (ids[first], d[first])
            else:
                self._on_beam = (np.empty(0, dtype=np.int64), np.empty(0))
        return self._on_beam

    def _caps_thickness(self, kw) -> bool:
        """Whether this contact takes its default shell thickness capped at 40% of
        the element's shortest edge.

        R16 ``*CONTROL_CONTACT``, SSTHK: for SINGLE_SURFACE, AUTOMATIC_SINGLE_SURFACE,
        AUTOMATIC_GENERAL(_INTERIOR) and ERODING_SINGLE_SURFACE "the default contact
        thickness is taken as the smaller of two values, namely: shell thickness,
        and 40% of the minimum edge length" -- unless SSTHK = 1 or the contact is
        SOFT = 2. A stated SAST replaces the default outright, so it is not capped.
        """
        name = kw.name.upper()
        if "MORTAR" in name or "AIRBAG" in name:
            return False
        if not ("SINGLE_SURFACE" in name or "AUTOMATIC_GENERAL" in name):
            return False
        try:
            if kw["soft"] == 2:
                return False
        except KeyError:
            pass
        return not self._ssthk()

    def _ssthk(self) -> bool:
        return self._control_contact("ssthk") == 1

    def _control_contact(self, name: str) -> float:
        """A field of the deck's ``*CONTROL_CONTACT`` as a number (0 when absent)."""
        from ..DynaParser.keywords.control import ControlContact
        for kw in self.deck.keywords:
            if isinstance(kw, ControlContact):
                return self._number(kw.values.get(name))
        return 0.0

    def _shell_offsets(self, kw) -> bool:
        """Whether this contact offsets its shell surfaces by the contact thickness.

        The automatic and the single-surface types always do. A non-automatic
        ``SURFACE_TO_SURFACE``, ``ONE_WAY_SURFACE_TO_SURFACE`` or
        ``NODES_TO_SURFACE`` does only when asked to: R16 ``*CONTROL_CONTACT``
        SHLTHK, "EQ.0: Thickness is not considered", which is the default -- or
        the contact's own THKOPT on optional card B ("EQ.1: Thickness offsets are
        included. EQ.2: Thickness offsets are not included"), which goes first.
        Without offsets the mid-surfaces are the contact surfaces, and a gap
        below the thicknesses is no penetration. (SHLTHK 1 leaves rigid bodies
        out; that is not told apart here.)
        """
        if not _offsets_by_flag(kw):
            return True
        try:
            thkopt = int(self._number(kw["thkopt"]))
        except KeyError:                                  # no optional card B
            thkopt = 0
        if thkopt in (1, 2):
            return thkopt == 1
        return self._control_contact("shlthk") >= 1

    def _edge_capped(self, nids, thickness, kind) -> np.ndarray:
        """``thickness`` with each shell node's capped at 40% of the shortest edge
        of its shells, when the contact being checked asks for it
        (:meth:`_caps_thickness`). A node on several shells takes the most
        generous cap: this errs towards reporting, not towards missing."""
        if not self._capped:
            return thickness
        ids, cap = self._edge_caps()
        nids = np.asarray(nids, dtype=np.int64)
        if not len(ids):
            return thickness
        pos = np.clip(np.searchsorted(ids, nids), 0, len(ids) - 1)
        on = (ids[pos] == nids) & (np.asarray(kind) == _SHELL)
        return np.where(on, np.minimum(thickness, cap[pos]), thickness)

    def _edge_caps(self) -> tuple[np.ndarray, np.ndarray]:
        """``(node ids, 0.4 x shortest edge)``, the largest over the node's shells.

        The shortest edge as the manual takes it: "the minimum of the distances
        from N4 to N1, N1 to N2, and N2 to N3. N3 to N4 is neglected because the
        shell is possibly triangular."
        """
        if self._caps is None:
            # Every shell block's connectivity first, then one coordinate lookup:
            # a lookup walks every *NODE block, and a body model has thousands of
            # shell blocks (THUMS V7.1: 2 347 -- 15 s one by one, a second at once).
            blocks = []
            for kw in self.deck.keywords:
                if not (isinstance(kw, ElementShellKeyword) and len(kw.table)):
                    continue
                conn = kw.connectivity[:, :4].astype(np.int64)
                conn[:, 3] = np.where(conn[:, 3] == 0, conn[:, 2], conn[:, 3])
                blocks.append(conn)
            if blocks:
                conn = np.concatenate(blocks)
                flat = sorted_unique(conn)
                xyz = self.graph.node_coordinates_of(flat)[np.searchsorted(flat, conn)]
                edge = np.min([np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1)
                               for a, b in ((3, 0), (0, 1), (1, 2))], axis=0)
                ids, cap = conn.ravel(), np.repeat(0.4 * edge, 4)
                order = np.lexsort((-cap, ids))
                ids, cap = ids[order], cap[order]
                first = np.ones(len(ids), dtype=bool)
                first[1:] = ids[1:] != ids[:-1]
                self._caps = (ids[first], cap[first])
            else:
                self._caps = (np.empty(0, dtype=np.int64), np.empty(0))
        return self._caps

    def _beam_radii(self) -> dict:
        """``secid -> contact radius`` of every ``*SECTION_BEAM`` (built once)."""
        if self._radii is None:
            self._radii = {self.graph._id_key(kw.values.get("secid")):
                           beam_contact_radius(kw, self.graph.value)
                           for kw in self.deck.keywords
                           if isinstance(kw, SectionBeamKeyword)}
        return self._radii

    # -- edges ----------------------------------------------------------------
    def _edges(self, parts, surface: _Surface, name, thk, tol, report, *,
               interior: bool, edges_only: bool, rings: int) -> None:
        """Edge-to-edge and edge-to-surface penetration: what nodes cannot see.

        R16 theory 30.21: ``*CONTACT_AUTOMATIC_GENERAL`` "checks the entire length
        of the beam for penetration, not just the nodes of the beam. For shells, it
        checks for penetration along the entire length of the exterior (unshared)
        shell edges" -- the ``_INTERIOR`` option the interior (mesh-line) edges too
        -- and ``*CONTACT_SINGLE_EDGE`` "only treats edge-to-edge contact", between
        edges "whose normals point towards each other".

        An edge is a cylinder: a beam's of its contact radius, a shell edge's of
        half its contact thickness (the null beam LS-DYNA puts there). Two edges
        penetrate when their centre lines come nearer than the two radii; an edge
        and a facet when the line comes nearer than the radius and the facet's
        half-thickness -- a beam running through a shell between its nodes, which
        the node check passes. Edges and facets within ``rings`` of each other in
        the mesh are the same place, not a contact, and are skipped. Each edge is
        reported once, at its deepest, as a :class:`Penetration` with ``edge``
        set.
        """
        ends, radius, outward, known = self._side_edges(parts, thk, interior)
        unknown = int(np.count_nonzero(~known))
        if unknown and not (thk[0] or 0.0) > 0.0:
            report.skip(f"{name}: {unknown} edge(s)", "no resolved contact thickness")
        ends, radius, outward = ends[known], radius[known], outward[known]
        if not len(ends):
            return
        tri = surface.tris if not edges_only else np.empty((0, 3), dtype=np.int64)
        ids = sorted_unique(np.concatenate([ends.ravel(), tri.ravel()]))
        xyz = self.graph.node_coordinates_of(ids)
        e_row, t_row = np.searchsorted(ids, ends), np.searchsorted(ids, tri)
        near = self._patch_from_pairs(np.concatenate(
            [e_row, t_row[:, [0, 1]], t_row[:, [1, 2]], t_row[:, [2, 0]]]), len(ids),
            rings)
        P, Q = xyz[e_row[:, 0]], xyz[e_row[:, 1]]
        found = [self._edge_edge(P, Q, radius, outward, e_row, near,
                                 facing=edges_only)]
        if len(tri):
            true_t, _resolved, kind = self._node_thickness(ids)
            true_t = self._edge_capped(ids, true_t, kind)
            t_corner = np.where(kind == _SOLID, 0.0, self._contact_thk(true_t, *thk))
            t_facet = np.where(surface.solid, 0.0, t_corner[t_row].mean(axis=1))
            found.append(self._edge_facet(P, Q, radius, e_row, xyz, t_row, t_facet, near))
        edge, depth, gap, s_at, other_t, against = (
            np.concatenate(column) for column in zip(*found, strict=True))
        half = radius[edge] + 0.5 * other_t
        for j in self._deepest(edge, depth, half, tol):
            k = int(edge[j])
            a, b = (int(n) for n in ends[k])
            report.penetrations.append(Penetration(
                name, a if s_at[j] < 0.5 else b, float(depth[j]), float(gap[j]),
                float(2.0 * radius[k]), float(other_t[j]), edge=(a, b),
                against=tuple(int(n) for n in ids[against[j][against[j] >= 0]]),
                contact_index=self._ident))

    # -- crossings --------------------------------------------------------------
    def _crossing_edges(self, surface: _Surface, parts) -> tuple[np.ndarray, np.ndarray]:
        """``((E, 2) edges, (E,) diagonal)``: the edges of a side that can pass through
        a surface -- those of its triangulated surface, and its beams -- and which
        of them are only a fan's diagonal: not a side of any element of the side
        (a quad's diagonal that is also a neighbouring element's side is one)."""
        tris, quad = surface.tris, surface.quad_codes()
        edges = [tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
        diagonal = [quad == 2, np.zeros(len(tris), dtype=bool), quad == 1]
        for pid in dict.fromkeys(parts or ()):
            for kw, rows in self.graph._part_rows.get(pid, ()):
                if isinstance(kw, ElementBeamKeyword) and len(rows):
                    edges.append(kw.rows_connectivity(rows)[:, :2].astype(np.int64))
                    diagonal.append(np.zeros(len(edges[-1]), dtype=bool))
        edges = np.sort(np.concatenate(edges).astype(np.int64), axis=1)
        diagonal = np.concatenate(diagonal)
        keep = edges[:, 0] != edges[:, 1]
        edges, diagonal = edges[keep], diagonal[keep]
        if not len(edges):
            return edges.reshape(0, 2), np.zeros(0, dtype=bool)
        _u, first, inverse = np.unique(_row_keys(edges), return_index=True,
                                       return_inverse=True)
        real = np.zeros(len(first), dtype=bool)
        real[inverse.ravel()[~diagonal]] = True
        at = np.argsort(first)
        return edges[first][at], ~real[at]

    def _hot_nodes(self, *surfaces: _Surface) -> np.ndarray | None:
        """In a focused run, the nodes of every facet of ``surfaces`` that has a moved
        node, sorted (``None`` unfocused). One set per contact, for all its
        :meth:`_intersections` calls: a facet is looked at again when it has a node
        in it, and a baseline crossing whose facet has one is dropped in
        :meth:`run` -- the same condition, so none is dropped without being looked
        for again. Kept in ``self._hot`` for that."""
        if self._focus is None or self._focus is False:
            return None
        tris = np.concatenate([s.tris for s in surfaces if len(s)]
                              or [np.empty((0, 3), dtype=np.int64)])
        ids = sorted_unique(tris)
        moved = (self._moved(self.graph.node_coordinates_of(ids)) if len(ids)
                 else np.zeros(0, dtype=bool))
        hot = sorted_unique(tris[moved[np.searchsorted(ids, tris)].any(axis=1)])
        self._hot[self._ident] = hot
        return hot

    def _intersections(self, crossing, surface: _Surface, name, report,
                       hot: np.ndarray | None = None) -> None:
        """Report each of ``edges`` that passes through a facet of ``surface``.

        Through, strictly: the edge's two ends on opposite sides of the facet's
        plane and the crossing point inside the facet. An edge that ends on the
        facet, or lies in its plane, touches it -- that is for the penetration
        check. A facet the edge shares a node with is its own mesh, not a crossing.
        """
        edges, diagonal = crossing
        tri = surface.tris
        if not len(edges) or not len(tri):
            return
        ids = sorted_unique(np.concatenate([edges.ravel(), tri.ravel()]))
        xyz = self.graph.node_coordinates_of(ids)
        e_row, t_row = np.searchsorted(ids, edges), np.searchsorted(ids, tri)
        P, Q = xyz[e_row[:, 0]], xyz[e_row[:, 1]]
        A, B, C = xyz[t_row[:, 0]], xyz[t_row[:, 1]], xyz[t_row[:, 2]]
        centroid = (A + B + C) / 3.0
        reach = np.sqrt(np.maximum.reduce([((V - centroid) ** 2).sum(1)
                                           for V in (A, B, C)]))
        mid, half = 0.5 * (P + Q), 0.5 * np.linalg.norm(Q - P, axis=1)
        every_edge, every_facet = np.arange(len(edges)), np.arange(len(tri))

        def candidates(E, F):
            """(edge, facet, centroid distance) over edges E against facets F."""
            if not len(E) or not len(F):
                return
            searches = [(F if tier.rows is None else F[tier.rows], tier.tree,
                         half[E] + tier.reach_max)
                        for tier in _prune_tiers(centroid[F], reach[F])]
            for e, f, v in _pairs_by_radius(mid[E], searches):
                yield E[e], f, v

        if self._focus is None:
            pairs = candidates(every_edge, every_facet)
        else:
            # Focused: a crossing can only have changed where the edge or the facet
            # moved -- moved edges against every facet, the others against the
            # moved facets; the rest are the baseline's (see run()).
            if self._focus is False:
                return
            # Whether an edge goes *through* a facet at a point on its border depends
            # on every facet that shares the border (_odd_crossing), so a facet that
            # shares a node with a moved one is tested too: the facets of the border
            # are then the ones a full run sees.
            moved = self._moved(xyz)
            hot_edge, hot_facet = moved[e_row].any(axis=1), moved[t_row].any(axis=1)
            hot_facet = in_sorted(ids, hot)[t_row].any(axis=1)
            pairs = itertools.chain(
                candidates(every_edge[hot_edge], every_facet),
                candidates(every_edge[~hot_edge], every_facet[hot_facet]))
        normal = np.cross(B - A, C - A)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
        offset = (A * normal).sum(1)
        hit_edge, hit_facet, hit_point, hit_border = [], [], [], []
        for e, f, v in pairs:
            keep = v <= half[e] + reach[f]
            e, f = e[keep], f[keep]
            # the cheap test first: an edge whose ends are on one side of the
            # facet's plane cannot pass through it -- nearly every pair
            n = normal[f]
            dp = (P[e] * n).sum(1) - offset[f]
            dq = (Q[e] * n).sum(1) - offset[f]
            across = dp * dq < 0.0
            e, f = e[across], f[across]
            shared = ((e_row[e, :, None] == t_row[f, None, :]).any(axis=(1, 2)))
            e, f = e[~shared], f[~shared]
            if not len(e):
                continue
            point, through, border = _crossing(P[e], Q[e], A[f], B[f], C[f])
            hit_edge.append(e[through])
            hit_facet.append(f[through])
            hit_point.append(point[through])
            hit_border.append(border[through])
        if not hit_edge:
            return
        hit_edge, hit_facet = np.concatenate(hit_edge), np.concatenate(hit_facet)
        hit_point, hit_border = np.concatenate(hit_point), np.concatenate(hit_border)
        if not len(hit_edge):
            return
        # One crossing per edge and point: the hits of one edge are ordered along it
        # and a new crossing starts where the next lies farther than a millionth of
        # the facets' own size from the last -- the 2 to 4 facets meeting at one point
        # of a border agree to rounding, and a facet elsewhere sets no scale for them.
        arrival = np.arange(len(hit_edge))
        along = ((hit_point - P[hit_edge]) * (Q[hit_edge] - P[hit_edge])).sum(1) \
            / np.maximum(2.0 * half[hit_edge], 1e-300) ** 2
        order = np.lexsort((arrival, along, hit_edge))
        e_o, t_o, f_o = hit_edge[order], along[order], hit_facet[order]
        step = (t_o[1:] - t_o[:-1]) * 2.0 * half[e_o[1:]]
        size = 1e-6 * np.maximum(reach[f_o[1:]], reach[f_o[:-1]])
        new_spot = np.ones(len(order), dtype=bool)
        new_spot[1:] = (e_o[1:] != e_o[:-1]) | (step > size)
        starts = np.flatnonzero(new_spot)
        # On a facet's border a hit counts only where another facet shares that
        # border -- a quad's diagonal, a mesh line: at a free border the surface
        # ends, and that touches. A hit inside a facet counts for two.
        weight = np.where(hit_border[order], 1, 2)
        count = np.add.reduceat(weight, starts)
        borders = np.add.reduceat(hit_border[order].astype(np.int64), starts)
        first = np.minimum.reduceat(arrival[order], starts)      # first found
        ends = np.append(starts[1:], len(order))
        for g in np.flatnonzero(count >= 2):
            edge, facet, at = hit_edge[first[g]], hit_facet[first[g]], hit_point[first[g]]
            if borders[g] == count[g]:
                # On shared borders only: whether the edge passes from one side of
                # the surface to the other or only touches it there (a ridge met
                # from above, a cone's tip) is not in the hits -- every facet at
                # the point reports one either way. The edge moved off the point
                # by a hair crosses an odd number of those facets if it passes
                # through, an even number (none, or in and out) if it touches.
                rim = f_o[starts[g]:ends[g]]
                facet = _odd_crossing(P[edge], Q[edge], A[rim], B[rim], C[rim],
                                      reach[rim].max(), rim)
                if facet is None:
                    continue
            report.intersections.append(Intersection(
                name, (int(ids[e_row[edge, 0]]), int(ids[e_row[edge, 1]])),
                tuple(int(ids[n]) for n in t_row[facet]), tuple(float(c) for c in at),
                contact_index=self._ident, diagonal=bool(diagonal[edge])))

    def _side_edges(self, parts, thk, interior: bool):
        """``(ends (E, 2), radius, in-plane outward (E, 3) or 0, known)`` of a side.

        Beams are their own edges. Shell edges are those of the side's shell
        elements (not the fan's diagonals) that one element uses -- every one of
        them with ``interior``. A shell edge's outward direction lies in its
        element's plane, away from it; a beam's is zero, it has no side.
        """
        index = self.graph._part_rows
        radii = self._beam_radii()
        beams, beam_r = [], []
        shell_conn = []
        for pid in dict.fromkeys(parts):
            for kw, rows in index.get(pid, ()):
                if isinstance(kw, ElementBeamKeyword) and len(rows):
                    beams.append(kw.rows_connectivity(rows)[:, :2].astype(np.int64))
                    beam_r.append(np.full(len(rows), radii.get(self._secid(pid), np.nan)))
                elif isinstance(kw, ElementShellKeyword) and len(rows):
                    shell_conn.append(self._triangle_n4(kw.rows_connectivity(rows)[:, :4]))
        ends, radius, outward = [], [], []
        if beams:
            ends.append(np.concatenate(beams))
            # SFSAT scales a beam's contact thickness too; SAST is the shells' alone
            radius.append(self._contact_thk(np.concatenate(beam_r), None, thk[1]))
            outward.append(np.zeros((len(ends[-1]), 3)))
        if shell_conn:
            conn = np.concatenate(shell_conn)
            tri = conn[:, 3] == conn[:, 2]
            quad = np.where(tri[:, None], conn[:, [0, 1, 2, 0]], conn)
            pairs = np.stack([quad[:, [0, 1]], quad[:, [1, 2]], quad[:, [2, 3]],
                              quad[:, [3, 0]]], axis=1)                  # (M, 4, 2)
            owner = np.repeat(np.arange(len(conn)), 4)
            pairs = pairs.reshape(-1, 2)
            real = pairs[:, 0] != pairs[:, 1]                 # a triangle's 4th side
            pairs, owner = pairs[real], owner[real]
            keys = _row_keys(np.sort(pairs, axis=1))
            _u, first, inverse, counts = np.unique(keys, return_index=True,
                                                   return_inverse=True,
                                                   return_counts=True)
            inverse = inverse.ravel()
            pick = first if interior else first[counts == 1]
            pairs, owner = pairs[pick], owner[pick]
            ends.append(pairs)
            t, resolved = self.thickness.of_nodes_resolved(pairs.ravel())
            t = self._edge_capped(pairs.ravel(), t, np.where(resolved, _SHELL, -1))
            t = self._contact_thk(t, *thk).reshape(-1, 2).mean(axis=1)
            radius.append(np.where(resolved.reshape(-1, 2).all(axis=1)
                                   | ((thk[0] or 0.0) > 0.0), 0.5 * t, np.nan))
            outward.append(self._in_plane_outward(conn[owner], pairs))
        if not ends:
            empty = np.empty((0, 2), dtype=np.int64)
            return empty, np.empty(0), np.empty((0, 3)), np.empty(0, dtype=bool)
        radius = np.concatenate(radius)
        return (np.concatenate(ends), radius, np.concatenate(outward),
                np.isfinite(radius))

    @staticmethod
    def _triangle_n4(conn) -> np.ndarray:
        """Shell connectivity ``(M, 4)`` with a triangle written ``N4 = 0`` as ``N4 = N3``,
        the form the rest of the checker (and LS-DYNA) reads; no node 0 is left to
        look up coordinates of."""
        conn = np.array(conn, dtype=np.int64).reshape(-1, 4)
        conn[:, 3] = np.where(conn[:, 3] == 0, conn[:, 2], conn[:, 3])
        return conn

    def _in_plane_outward(self, elements, pairs) -> np.ndarray:
        """Per edge, the unit direction in its element's plane pointing away from it."""
        elements = self._triangle_n4(elements)
        flat = sorted_unique(np.concatenate([elements.ravel(), pairs.ravel()]))
        xyz = self.graph.node_coordinates_of(flat)
        corners = xyz[np.searchsorted(flat, elements)]
        tri = elements[:, 3] == elements[:, 2]
        centre = np.where(tri[:, None], corners[:, :3].mean(axis=1), corners.mean(axis=1))
        a, b = xyz[np.searchsorted(flat, pairs[:, 0])], xyz[np.searchsorted(flat, pairs[:, 1])]
        along = b - a
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-300)
        away = 0.5 * (a + b) - centre
        away -= (away * along).sum(1, keepdims=True) * along
        length = np.linalg.norm(away, axis=1, keepdims=True)
        return np.divide(away, length, out=np.zeros_like(away), where=length > 0)

    @staticmethod
    def _patch_from_pairs(pairs, n, rings):
        """Boolean ``(n, n)`` reach over the node graph the ``pairs`` connect."""
        from scipy.sparse import csr_matrix, identity

        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        step = csr_matrix((np.ones(2 * len(pairs), dtype=np.int8),
                           (np.concatenate([pairs[:, 0], pairs[:, 1]]),
                            np.concatenate([pairs[:, 1], pairs[:, 0]]))), shape=(n, n))
        step = (step + identity(n, dtype=np.int8, format="csr")).astype(bool)
        near = step
        for _ in range(max(1, int(rings)) - 1):
            near = (near @ step).astype(bool)
        return near.tocsr()

    @staticmethod
    def _edge_edge(P, Q, radius, outward, e_row, near, *, facing: bool):
        """Edge pairs nearer than their two radii: ``(edge, depth, gap, s, other
        thickness, against)`` columns, each pair once per edge."""

        none = (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0), np.empty(0),
                np.empty(0), np.empty((0, 3), dtype=np.int64))
        if len(P) < 2:
            return none
        mid, half = 0.5 * (P + Q), 0.5 * np.linalg.norm(Q - P, axis=1)
        searches = [(tier.rows if tier.rows is not None else np.arange(len(mid)),
                     tier.tree, half + radius + tier.reach_max + float(radius.max()))
                    for tier in _prune_tiers(mid, half)]
        kept = []                            # bounded per batch, then gathered
        for i, j, v in _pairs_by_radius(mid, searches):
            keep = (i < j) & (v <= half[i] + half[j] + radius[i] + radius[j])
            kept.append((i[keep], j[keep]))
        i = np.concatenate([a for a, _b in kept]) if kept else np.empty(0, np.int64)
        j = np.concatenate([b for _a, b in kept]) if kept else np.empty(0, np.int64)
        if len(i):
            touching = np.zeros(len(i), dtype=bool)
            for a in (0, 1):
                for b in (0, 1):
                    touching |= np.asarray(near[e_row[i, a], e_row[j, b]]).ravel()
            i, j = i[~touching], j[~touching]
        if not len(i):
            return none
        gap, s, t, ci, cj = _segment_distance(P[i], Q[i], P[j], Q[j])
        depth = radius[i] + radius[j] - gap
        if facing:
            # SINGLE_EDGE: "edges whose normals point towards each other"; a beam
            # has no normal and faces every way
            towards = cj - ci
            ok_i = (np.linalg.norm(outward[i], axis=1) == 0) | \
                ((outward[i] * towards).sum(1) > 0)
            ok_j = (np.linalg.norm(outward[j], axis=1) == 0) | \
                ((outward[j] * -towards).sum(1) > 0)
            depth = np.where(ok_i & ok_j, depth, -np.inf)
        against_i = np.column_stack([e_row[j], np.full(len(j), -1)])
        against_j = np.column_stack([e_row[i], np.full(len(i), -1)])
        return (np.concatenate([i, j]), np.concatenate([depth, depth]),
                np.concatenate([gap, gap]), np.concatenate([s, t]),
                np.concatenate([2.0 * radius[j], 2.0 * radius[i]]),
                np.concatenate([against_i, against_j]))

    @staticmethod
    def _edge_facet(P, Q, radius, e_row, xyz, t_row, t_facet, near):
        """Edges nearer a facet than their radius and its half-thickness."""

        A, B, C = xyz[t_row[:, 0]], xyz[t_row[:, 1]], xyz[t_row[:, 2]]
        centroid = (A + B + C) / 3.0
        reach = np.sqrt(np.maximum.reduce([((V - centroid) ** 2).sum(1)
                                           for V in (A, B, C)]))
        mid, half = 0.5 * (P + Q), 0.5 * np.linalg.norm(Q - P, axis=1)
        searches = [(tier.rows if tier.rows is not None else np.arange(len(centroid)),
                     tier.tree, half + radius + 0.5 * float(t_facet.max()) + tier.reach_max)
                    for tier in _prune_tiers(centroid, reach)]
        kept = []                            # bounded per batch, then gathered
        for e, f, v in _pairs_by_radius(mid, searches):
            keep = v <= half[e] + radius[e] + 0.5 * t_facet[f] + reach[f]
            kept.append((e[keep], f[keep]))
        e = np.concatenate([a for a, _b in kept]) if kept else np.empty(0, np.int64)
        f = np.concatenate([b for _a, b in kept]) if kept else np.empty(0, np.int64)
        if len(e):
            own = np.zeros(len(e), dtype=bool)
            for a in (0, 1):
                for c in range(3):
                    own |= np.asarray(near[e_row[e, a], t_row[f, c]]).ravel()
            e, f = e[~own], f[~own]
        gap, s = _segment_triangle_distance(P[e], Q[e], A[f], B[f], C[f])
        # An edge *through* the facet is an intersection (:meth:`_intersections`),
        # reported there and not here; one that only reaches it touches, and is
        # a penetration by its radius and the facet's half-thickness.
        _x, through, _border = _crossing(P[e], Q[e], A[f], B[f], C[f])
        depth = np.where(through, -np.inf, radius[e] + 0.5 * t_facet[f] - gap)
        return (e, depth, gap, s, t_facet[f], t_row[f])

    def _secid(self, pid: int):
        part = self.graph.parts.get(pid)
        try:
            return self.graph._id_key(part["secid"]) if part is not None else None
        except KeyError:                                 # a *PART_COMPOSITE
            return None

    def _solid_nodes(self) -> np.ndarray:
        """Every node a solid element uses, sorted (built once)."""
        if self._on_solid is None:
            blocks = [kw.connectivity.ravel() for kw in self.deck.keywords
                      if isinstance(kw, _VOLUME_ELEMENTS) and len(kw.table)]
            flat = (sorted_unique(np.concatenate(blocks).astype(np.int64)) if blocks
                    else np.empty(0, dtype=np.int64))
            self._on_solid = flat[flat != 0]
        return self._on_solid

    # -- one direction --------------------------------------------------------
    def _direction(self, node_ids, surface: _Surface, name, node_thk, surf_thk, tol,
                   report, *, rings: int | None = None,
                   shared_rings: int | None = None) -> None:
        """Flag ``node_ids`` penetrating ``surface``: one direction of a two-sided
        contact, or -- with ``rings`` -- a single surface against itself.

        Every (node, facet) pair near enough to matter is measured at once. On a
        shell facet, and on the outside of a solid, the node penetrates when the
        gap is under the half-thicknesses (``(t_node + t_facet) / 2``). Against a
        solid part the node is also tested for being *inside* it: the sign is read
        off that part's nearest facet, whose normal points out of a positively
        oriented element, and among facets equally near (an edge, a corner) the
        one facing the node most squarely decides. Inside, the depth is the
        half-thicknesses *plus* the distance. The test reaches
        :data:`_INSIDE_REACH` facet sizes below a solid's surface: an overlap
        deeper than that is found along its rim, where the surfaces cross.

        A single surface skips the facets in each node's own ``rings``-ring
        neighbourhood, so a smoothly continuing surface is not mis-flagged; and a
        node is not tested for being inside a part whose facets are in that
        neighbourhood -- the nearest facet of it was just skipped, and the next one
        would give the sign of the far side.

        ``shared_rings`` is the same filter for a two-sided contact, where it only
        concerns the nodes that are also on the surface (the rows of the
        neighbourhood of any other node are empty): a node on both sides is not
        tested against the facets within ``shared_rings`` rings of itself.
        """
        from scipy.spatial import cKDTree

        node_ids = np.asarray(node_ids, dtype=np.int64)
        tri = surface.tris
        if not len(node_ids) or not len(tri):
            return
        surf_nodes = np.union1d(tri.ravel(), node_ids)
        xyz = self.graph.node_coordinates_of(surf_nodes)
        tri_idx = np.searchsorted(surf_nodes, tri)                        # (F, 3)
        A, B, C = xyz[tri_idx[:, 0]], xyz[tri_idx[:, 1]], xyz[tri_idx[:, 2]]
        centroid = (A + B + C) / 3.0
        reach = np.sqrt(np.maximum.reduce([((A - centroid) ** 2).sum(1),
                                           ((B - centroid) ** 2).sum(1),
                                           ((C - centroid) ** 2).sum(1)]))
        reach_max = float(reach.max())
        normal = np.cross(B - A, C - A)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)

        true_t, resolved, kind = self._node_thickness(surf_nodes)
        true_t = self._edge_capped(surf_nodes, true_t, kind)
        nrow = np.searchsorted(surf_nodes, node_ids)
        shell = ~surface.solid
        if not self._offsets:
            # no thickness offsets (_shell_offsets): the shells' mid-surfaces are
            # the contact surfaces, and no thickness is wanted of any node
            true_t = np.where(kind == _SHELL, 0.0, true_t)
        elif rings is not None:
            self._note_unresolved(resolved, node_thk[0], name, "single surface", report)
        else:
            self._note_unresolved(resolved[nrow], node_thk[0], name, "tested side",
                                  report)
            corners = sorted_unique(tri_idx[shell])
            self._note_unresolved(resolved[corners], surf_thk[0], name,
                                  "opposing surface", report)
        # SAST / SBST are the shells' ("This option applies only to contact with
        # shell elements") and SFSAT / SFSBT the shells' and beams': a solid's face
        # and a node on no shell but a solid stay at 0, a beam's is only scaled.
        offsets = 1.0 if self._offsets else 0.0       # an SAST / SBST gives none either
        t_corner = offsets * self._contact_thk(true_t, *surf_thk)
        t_facet = np.where(shell, t_corner[tri_idx].mean(axis=1), 0.0)
        t_n = np.select([kind == _SOLID, kind == _BEAM],
                        [0.0, self._contact_thk(true_t, None, node_thk[1])],
                        offsets * self._contact_thk(true_t, *node_thk))[nrow]
        pts = xyz[nrow]

        # Two searches, because the two kinds of facet need different reaches. A
        # shell facet decides a penetration within the half-thicknesses; a solid is
        # also looked *into*, as deep as `inside_reach`, which is sized on the
        # solids' own facets -- a head contact with a few hundred solid faces must
        # not widen the search over its fifty thousand shells. The solids are
        # tiered by facet size, so a few coarse faces do not set the radius for all.
        shell, solid = np.flatnonzero(~surface.solid), np.flatnonzero(surface.solid)
        searches = []                               # (facets, tree, radius per node)
        if len(shell):
            radius = (0.5 * t_n + 0.5 * float(t_facet[shell].max())
                      + float(reach[shell].max()))
            searches.append((shell, cKDTree(centroid[shell]), radius))
        inside_reach = 0.0
        if len(solid):
            inside_reach = _INSIDE_REACH * float(np.median(reach[solid]))
            t_solid = 0.5 * float(t_facet[solid].max())
            for tier in _prune_tiers(centroid[solid], reach[solid]):
                index = solid if tier.rows is None else solid[tier.rows]
                searches.append((index, tier.tree,
                                 0.5 * t_n + t_solid + tier.reach_max + inside_reach))
        widest = np.max([radius for _i, _t, radius in searches], axis=0)
        # Focused: a node whose candidate facets no moved node reached keeps its result.
        sel = self._near_focus(pts, widest + reach_max)
        skins = []
        if len(solid):
            closed = solid[surface.closed_mask()[solid]]
            if len(closed):
                closed = closed[np.argsort(surface.part[closed], kind="stable")]
                starts = np.flatnonzero(np.diff(surface.part[closed])) + 1
                skins = np.split(closed, starts)
                if self._focus is not None and self._focus is not False:
                    self._include_moved_skins(sel, skins, tri_idx, xyz, nrow, pts)
        self._record(node_ids[sel])
        all_ids = node_ids
        if not sel.all():
            node_ids, nrow, pts, t_n = node_ids[sel], nrow[sel], pts[sel], t_n[sel]
            searches = [(index, tree, radius[sel]) for index, tree, radius in searches]
        ring = rings
        if ring is None and shared_rings is not None and in_sorted(
                all_ids, sorted_unique(tri)).any():
            ring = shared_rings                  # only then is any node on both sides
        patch = (self._patch_reach(tri_idx, len(surf_nodes), ring)
                 if ring is not None else None)
        parts, part_index = np.unique(surface.part, return_inverse=True)
        n_parts = max(len(parts), 1)

        # Batched over nodes: the tree query, the neighbourhood filter, the closest
        # point and the per-node reduction all run over whole arrays of (node, facet)
        # pairs. A per-node Python step here is what a large single surface cannot
        # afford: the global contact of an HBM has every node of the model in it.
        # Each batch is cut again so that it holds at most _PAIR_CAP pairs -- what
        # a batch costs is its pairs, and those follow the radius, not the node
        # count. Each node lands in exactly one batch, so the reduction stays exact.
        # A pair can only decide something when the facet's nearest point can be
        # within reach: the half-thicknesses, or -- for a solid -- the inside depth.
        # Its centroid distance less its own reach bounds that from below, so this
        # drops the pairs a search radius sized on the largest facet brought in.
        within = np.where(surface.solid, np.maximum(inside_reach, 0.5 * t_facet),
                          0.5 * t_facet) + reach
        first_found = len(report.penetrations)
        for pair_node, pair_facet, span in self._pair_batches(pts, searches):
            group = pair_node * n_parts + part_index[pair_facet]
            blocked = np.empty(0, dtype=np.int64)
            if patch is not None and surface.solid.any():
                # before the bound: a neighbourhood facet blocks the inside test
                # however far its centroid is
                solid_pair = np.flatnonzero(surface.solid[pair_facet])
                near = self._in_patch(patch, nrow[pair_node[solid_pair]],
                                      tri_idx[pair_facet[solid_pair]])
                blocked = sorted_unique(group[solid_pair[near]])
            keep = span <= 0.5 * t_n[pair_node] + within[pair_facet]
            pair_node, pair_facet, group = pair_node[keep], pair_facet[keep], group[keep]
            if patch is not None and len(pair_node):
                near = self._in_patch(patch, nrow[pair_node], tri_idx[pair_facet])
                pair_node, pair_facet, group = (pair_node[~near], pair_facet[~near],
                                                group[~near])
            if not len(pair_node):
                continue
            self._report_pairs(pair_node, pair_facet, group, blocked, pts, A, B, C,
                               normal, surface.solid, t_n, t_facet,
                               inside_reach, node_ids, name, tol, report, tri)
        if skins and len(node_ids):
            self._containment(skins, tri_idx, xyz, (A, B, C, centroid, reach),
                              (node_ids, nrow, pts, t_n), patch, inside_reach,
                              name, tol, report, first_found, tri)

    def _include_moved_skins(self, sel, skins, tri_idx, xyz, nrow, pts):
        """Recheck all potential occupants of a moved skin, including its old extent.

        The deep containment pass alone cannot replace a baseline finding. A
        node can be shallow, or its deepest hit can belong to another part.
        Select it before the local search so both passes see the same nodes.
        """
        moved = self._moved(xyz)
        low, high = self._focus.data.min(0), self._focus.data.max(0)
        for rows in skins:
            corners = tri_idx[rows].ravel()
            if not moved[corners].any():
                continue
            vertices = xyz[corners]
            lo = np.minimum(low, vertices.min(0))
            hi = np.maximum(high, vertices.max(0))
            on_skin = np.zeros(len(xyz), dtype=bool)
            on_skin[corners] = True
            sel |= ((pts >= lo) & (pts <= hi)).all(axis=1) & ~on_skin[nrow]

    def _containment(self, skins, tri_idx, xyz, facets, current, patch,
                     inside_reach, name, tol, report, first_found, tris) -> None:
        """Nodes inside a closed solid skin, deeper than the search of :meth:`_direction`
        looks (``inside_reach`` below the surface): reported with the depth from
        the skin's nearest facet, as the nearer ones are.

        The reach of that search is a size of facets, shared by every solid of the
        contact, so a solid of coarser facets than the typical one, or a node
        enclosed deeper than a couple of elements, was cut off from it -- whatever
        else the part held. Here each closed skin (:attr:`_Surface.closed`) is
        asked on its own, by rays (:func:`_inside_closed`) for the nodes in its
        bounding box, that are neither on the skin nor in the neighbourhood of
        its facets that a single surface skips. A skin that moved in a focused run
        is asked of every node, not only those near a moved one.
        """
        A, B, C, centroid, reach = facets
        ids, nrow, pts, t_n = current
        deepest: dict[int, tuple] = {}              # node id -> (depth, gap, facet, thickness)
        for rows in skins:
            corners = tri_idx[rows]
            low = np.minimum.reduce([A[rows].min(0), B[rows].min(0), C[rows].min(0)])
            high = np.maximum.reduce([A[rows].max(0), B[rows].max(0), C[rows].max(0)])
            on_skin = np.zeros(len(xyz), dtype=bool)
            on_skin[corners.ravel()] = True
            cand = np.flatnonzero(((pts >= low) & (pts <= high)).all(axis=1)
                                  & ~on_skin[nrow])
            if not len(cand):
                continue
            inside = cand[_inside_closed(pts[cand], A[rows], B[rows], C[rows])]
            if not len(inside):
                continue
            gap, near = _nearest_facet(pts[inside], A[rows], B[rows], C[rows],
                                       centroid[rows], reach[rows])
            deep = gap > inside_reach
            inside, gap, near = inside[deep], gap[deep], rows[near[deep]]
            if patch is not None and len(inside):
                skin_nodes = np.zeros(len(xyz), dtype=np.int32)
                skin_nodes[corners.ravel()] = 1
                inside_mask = (patch[nrow[inside]] @ skin_nodes) == 0
                inside, gap, near = inside[inside_mask], gap[inside_mask], near[inside_mask]
            for k, g, f in zip(inside.tolist(), gap.tolist(), near.tolist(), strict=True):
                key = int(ids[k])
                depth = 0.5 * float(t_n[k]) + g
                if key not in deepest or depth > deepest[key][0]:
                    deepest[key] = (depth, g, f, float(t_n[k]))
        if not deepest:
            return
        reported = {pen.node: i for i, pen in
                    enumerate(report.penetrations[first_found:], first_found)
                    if pen.edge is None}
        for node, (depth, g, f, thickness) in deepest.items():
            if depth <= max(tol, self._rel * 0.5 * thickness):
                continue
            at = reported.get(node)
            if at is not None and report.penetrations[at].depth >= depth:
                continue
            found = Penetration(name, node, depth, -g, thickness, 0.0,
                                against=tuple(int(n) for n in tris[f]),
                                contact_index=self._ident)
            if at is None:
                report.penetrations.append(found)
            else:
                report.penetrations[at] = found

    @staticmethod
    def _pair_batches(pts, searches):
        """``(pair node, pair facet, centroid distance)`` over all ``searches``, in
        batches of whole nodes of about :data:`_PAIR_CAP` pairs.

        One ``sparse_distance_matrix`` per search and batch, against a tree over
        the batch's nodes: the pairs come back as arrays, where a ball query per
        node hands back a Python list per node to be walked. The price is one
        radius per batch -- the largest of its nodes' -- and the few pairs that
        over-collects are what the caller's bound drops. A batch is sized on the
        pairs per node the previous one found, so it is the pairs, which follow
        the radius and not the node count, that stay bounded.
        """
        from scipy.spatial import cKDTree

        lo, size = 0, _FIRST_BATCH
        while lo < len(pts):
            hi = min(lo + size, len(pts))
            batch = cKDTree(pts[lo:hi])
            nodes, facets, spans = [], [], []
            for index, tree, radius in searches:
                found = tree.sparse_distance_matrix(batch, float(radius[lo:hi].max()),
                                                    output_type="ndarray")
                if len(found):
                    local = found["j"].astype(np.int64)
                    fit = found["v"] <= radius[lo + local]
                    nodes.append(lo + local[fit])
                    facets.append(index[found["i"][fit]])
                    spans.append(found["v"][fit])
            pairs = sum(len(n) for n in nodes)
            if nodes and pairs:
                yield np.concatenate(nodes), np.concatenate(facets), np.concatenate(spans)
            per_node = max(pairs / (hi - lo), 1.0)
            size = int(np.clip(_PAIR_CAP / per_node, 256, _SELF_NODE_BATCH))
            lo = hi

    @staticmethod
    def _note_unresolved(resolved: np.ndarray, override, name: str, side: str,
                         report) -> None:
        """Record nodes with no resolved contact thickness, where that costs the check.

        An ``SAST``/``SBST`` override replaces the true thickness outright (see
        :meth:`_contact_thk`), so an unresolved node only leaves a hole when there
        is no override: it then enters the half-gap as 0.0 and the direction
        under-reports. With an override the deck stated the contact thickness and
        nothing was lost, so nothing is reported -- a coverage gap that is not one
        teaches a caller to ignore the list.
        """
        if (override or 0.0) > 0.0:
            return
        unknown = int(np.count_nonzero(~resolved))
        if unknown:
            report.skip(f"{name}: {unknown} node(s), {side}",
                        "no resolved contact thickness")

    def contact_thickness(self, node_ids, card, override, scale, *,
                          as_node: bool = True) -> np.ndarray:
        """Contact thickness of ``node_ids`` under contact ``card``, as :meth:`_direction`
        reads it: the ``(override, scale)`` pair is ``(SAST, SFSAT)`` or ``(SBST, SFSBT)``.

        ``as_node`` is the thickness of a node being tested (a solid's and a beam's
        are special, see :meth:`_direction`); otherwise that of a facet corner, whose
        facet takes the mean of its three. A thickness that cannot be resolved is 0.
        Leaves :attr:`_capped` / :attr:`_offsets` set from ``card``.
        """
        self._capped = self._caps_thickness(card)
        self._offsets = self._shell_offsets(card)
        nids = np.asarray(node_ids, dtype=np.int64)
        true_t, resolved, kind = self._node_thickness(nids)
        true_t = np.where(resolved, np.nan_to_num(true_t, nan=0.0), 0.0)
        true_t = self._edge_capped(nids, true_t, kind)
        if not self._offsets:
            true_t = np.where(kind == _SHELL, 0.0, true_t)
        offsets = 1.0 if self._offsets else 0.0
        if not as_node:
            return offsets * self._contact_thk(true_t, override, scale)
        return np.select([kind == _SOLID, kind == _BEAM],
                         [0.0, self._contact_thk(true_t, None, scale)],
                         offsets * self._contact_thk(true_t, override, scale))

    @staticmethod
    def _contact_thk(true_t: np.ndarray, override, scale) -> np.ndarray:
        """Contact thickness: ``SAST``/``SBST`` override if > 0 else the true thickness,
        times the ``SFSAT``/``SFSBT`` scale factor (default 1)."""
        base = np.where((override or 0.0) > 0.0, float(override or 0.0), true_t)
        return base * (float(scale) if scale and scale > 0.0 else 1.0)

    @staticmethod
    def _patch_reach(tri_idx, n_nodes, rings):
        """Boolean ``(nodes, nodes)`` sparse reach: ``[n, m]`` is set iff node ``m``
        lies in node ``n``'s ``rings``-ring topological neighbourhood.

        One hop of "node -> its facets -> their nodes" is exactly the node adjacency
        ``inc @ inc.T`` of the node-facet incidence ``inc`` (self included, since a
        node shares its own facets); ``rings`` hops is that adjacency to the
        ``rings``-th boolean power. Built once for the whole surface, in place of
        walking each node's rings with Python sets one node at a time.
        """
        from scipy.sparse import csr_matrix

        inc = csr_matrix(
            (np.ones(tri_idx.size, dtype=np.int32),
             (tri_idx.ravel(), np.repeat(np.arange(len(tri_idx)), 3))),
            shape=(n_nodes, len(tri_idx)))
        adj = (inc @ inc.T).astype(bool)
        out = adj
        for _ in range(max(1, int(rings)) - 1):
            out = (out @ adj).astype(bool)
        return out.tocsr()

    @staticmethod
    def _in_patch(patch, rows, facet_nodes) -> np.ndarray:
        """``(K,)`` mask: does facet ``k`` touch any node in row-node ``k``'s patch?

        A facet is in the node's local neighbourhood iff *any* of its three corners
        is -- three sparse lookups over every pair at once.
        """
        hit = np.zeros(len(rows), dtype=bool)
        if not len(rows):
            return hit                       # an empty sample comes back as objects
        for c in range(3):
            hit |= np.asarray(patch[rows, facet_nodes[:, c]]).ravel()
        return hit

    def _deepest(self, entity, depth, half, tol):
        """Indices of the deepest qualifying pair per node or edge.

        Each pair has its own tolerance. A greater absolute depth against a
        thicker surface can be within tolerance and must not hide another hit.
        """
        valid = np.flatnonzero(depth > np.maximum(tol, self._rel * half))
        if not len(valid):
            return valid
        order = valid[np.lexsort((-depth[valid], entity[valid]))]
        first = np.ones(len(order), dtype=bool)
        first[1:] = entity[order[1:]] != entity[order[:-1]]
        return order[first]

    def _report_pairs(self, pair_node, pair_facet, group, blocked, pts, A, B, C, normal,
                      solid, t_n, t_facet, inside_reach, node_ids, name, tol,
                      report, tris) -> None:
        """Measure every surviving (node, facet) pair and report each node's deepest.

        ``group`` is the pair's (node, facet part); a group in ``blocked`` is not
        tested for inside (see :meth:`_direction`). ``tris`` are the facets' node
        ids, the deciding one's three given as the finding's ``against``.
        """
        diff = pts[pair_node] - _closest_point_on_triangles(
            pts[pair_node], A[pair_facet], B[pair_facet], C[pair_facet])
        gap = np.sqrt((diff * diff).sum(1))
        facing = np.divide((diff * normal[pair_facet]).sum(1), gap,
                           out=np.zeros_like(gap), where=gap > 0)
        half = 0.5 * (t_n[pair_node] + t_facet[pair_facet])
        depth = half - gap
        signed = gap.copy()

        test = np.flatnonzero(solid[pair_facet] & ~np.isin(group, blocked))
        if len(test):
            # the nearest facet of each (node, solid part), and among near-equals
            # the one facing the node most squarely
            _u, g = np.unique(group[test], return_inverse=True)
            nearest = np.full(len(_u), np.inf)
            np.minimum.at(nearest, g, gap[test])
            tie = gap[test] <= nearest[g] * (1.0 + 1e-6) + 1e-12
            order = np.lexsort((-np.abs(facing[test]), ~tie, g))
            first = np.ones(len(order), dtype=bool)
            first[1:] = g[order][1:] != g[order][:-1]
            chosen = test[order[first]]
            # Facing it as squarely from outside as from inside: the surface is
            # two-sided there (a double layer, a non-manifold seam), and says nothing.
            square = np.full(len(_u), -np.inf)
            np.maximum.at(square, g, np.where(tie, np.abs(facing[test]), -np.inf))
            top = tie & (np.abs(facing[test]) >= square[g] - 1e-9)
            outward = np.zeros(len(_u), dtype=bool)
            np.logical_or.at(outward, g, top & (facing[test] > 0.0))
            # Only as deep as the search reached: beyond it the nearest facet of the
            # part need not have been among the candidates, and its sign is unknown.
            inside = chosen[(facing[chosen] < 0.0) & (gap[chosen] <= inside_reach)
                            & ~outward[g[order[first]]]]
            depth[inside] = half[inside] + gap[inside]
            signed[inside] = -gap[inside]

        for j in self._deepest(pair_node, depth, half, tol):
            k = int(pair_node[j])
            report.penetrations.append(Penetration(
                name, int(node_ids[k]), float(depth[j]), float(signed[j]),
                float(t_n[k]), float(t_facet[pair_facet[j]]),
                against=tuple(int(n) for n in tris[pair_facet[j]]),
                contact_index=self._ident))

    # -- side -> shell triangles ---------------------------------------------
    @staticmethod
    def _fan(nodes) -> list[tuple[int, int, int]]:
        ns = [int(n) for n in nodes if int(n) != 0]
        # drop a repeated trailing node (degenerate quad = triangle)
        uniq = [n for k, n in enumerate(ns) if k == 0 or n != ns[k - 1]]
        return [(uniq[0], uniq[j], uniq[j + 1]) for j in range(1, len(uniq) - 1)]

    @classmethod
    def _fan_block(cls, conn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fan an ``(M, >=4)`` shell connectivity block into an ``(T, 3)`` triangle
        array plus the ``(T,)`` row of ``conn`` each triangle came from.

        The vectorised :meth:`_fan` -- a quad gives ``(n1,n2,n3)`` + ``(n1,n3,n4)``, a
        triangle (``n4`` repeating ``n3``, or zero) gives just the first -- emitted in
        element order, so the facet numbering matches the per-element loop it replaces.
        The row index is what carries a per-element property (the part id) through the
        fan to the facets.

        Only *well-formed* blocks take the fast path. :meth:`_fan` also collapses any
        run of repeated nodes (``[9,9,9,9]`` is no triangle at all, ``[1,2,2,3]`` is
        one), which a real deck should not contain; a block that does falls back to the
        per-element fan rather than being silently mis-triangulated.
        """
        n1, n2, n3, n4 = (conn[:, i].astype(np.int64) for i in range(4))
        quad = (n4 != 0) & (n4 != n3)
        distinct = (n1 != n2) & (n2 != n3) & (n1 != n3) & (n1 != 0) & (n2 != 0) & (n3 != 0)
        clean = distinct & np.where(quad, (n4 != n1) & (n4 != n2), True)
        if not clean.all():
            tris, rows = [], []
            for i, row in enumerate(conn):
                fan = cls._fan(row)
                tris.extend(fan)
                rows.extend([i] * len(fan))
            return (np.array(tris, dtype=np.int64).reshape(-1, 3),
                    np.array(rows, dtype=np.int64))

        count = 1 + quad                                    # facets per element
        elem = np.repeat(np.arange(len(conn)), count)       # element of each facet
        # within an element, the 2nd facet is the last of its run
        last = np.zeros(len(elem), dtype=bool)
        last[np.cumsum(count) - 1] = True
        second = last & quad[elem]
        out = np.column_stack([n1[elem], n2[elem], n3[elem]])
        out[second] = np.column_stack([n1, n3, n4])[elem[second]]
        return out, elem

    _NO_TRIS = np.empty((0, 3), dtype=np.int64)

    def _facets_by_part(self) -> dict[int, np.ndarray]:
        """``pid -> (T, 3)`` shell facets, over the deck's whole shell mesh, built once.

        Every contact side is some set of parts, so fanning the mesh once and keying
        the facets by part turns a side into a dict lookup. Done per side instead, it
        was a walk over every keyword and an ``isin`` over every ``*ELEMENT_SHELL``
        block -- twice per contact, so a deck with a large contact set paid for the
        whole shell mesh over and over.

        Cached for the checker's lifetime: :class:`PenetrationChecker` reads a deck it
        does not modify.
        """
        if self._by_part is None:
            groups: dict[int, list[np.ndarray]] = {}
            codes: dict[int, list[np.ndarray]] = {}
            for kw in self.deck.keywords:
                if not (isinstance(kw, ElementShellKeyword) and len(kw.table)):
                    continue
                tris, elem = self._fan_block(kw.connectivity)
                if not len(tris):
                    continue
                pid = np.asarray(kw.table.column("pid"), dtype=np.int64)[elem]
                quad = _fan_codes(elem)
                order = np.argsort(pid, kind="stable")      # group the block by part
                pid, tris, quad = pid[order], tris[order], quad[order]
                uniq, start = np.unique(pid, return_index=True)
                for p, chunk, q in zip(uniq, np.split(tris, start[1:]),
                                       np.split(quad, start[1:]), strict=True):
                    groups.setdefault(int(p), []).append(chunk)
                    codes.setdefault(int(p), []).append(q)
            self._by_part = {p: np.concatenate(v) if len(v) > 1 else v[0]
                             for p, v in groups.items()}
            self._by_part_quad = {p: np.concatenate(v) if len(v) > 1 else v[0]
                                  for p, v in codes.items()}
        return self._by_part

    def _surface_parts(self) -> list[int]:
        """Every part that takes part in a contact: shells, solids, beams."""
        other = {pid for pid, blocks in self.graph._part_rows.items()
                 if any(isinstance(kw, (*_VOLUME_ELEMENTS, ElementBeamKeyword))
                        and len(rows) for kw, rows in blocks)}
        return sorted(set(self._facets_by_part()) | other)

    def _parts_surface(self, parts) -> _Surface:
        """The shells and solid free faces of ``parts`` (empty when none has any)."""
        parts = list(dict.fromkeys(int(p) for p in parts))
        shells = self._facets_by_part()
        skins = self._solid_skins(parts)
        return _Surface.of([piece for p in parts for piece in (
            _Surface.shells(shells[p], p, self._by_part_quad[p])
            if p in shells else _NO_SURFACE,
            skins.get(p, _NO_SURFACE))])

    def _solid_skins(self, parts) -> dict[int, _Surface]:
        """``pid -> the free faces of its solids``, fanned into triangles.

        A face used by two solids *of the same part* is interior; one used once is
        on the part's surface. Free per part, not over the model: where two solid
        parts meet, each has the face -- the contact sees both parts. Built for
        the parts asked about and kept, so a deck whose contacts name no solid
        pays nothing for its solids.
        """
        wanted = [p for p in parts if p not in self._skins]
        faces, pids = [], []
        index = self.graph._part_rows
        for pid in wanted:
            self._skins[pid] = _NO_SURFACE
            for kw, rows in index.get(pid, ()):
                if isinstance(kw, _VOLUME_ELEMENTS) and len(rows):
                    block = _solid_faces(kw.rows_connectivity(rows))
                    faces.append(block)
                    pids.append(np.full(len(block), pid, dtype=np.int64))
        if faces:
            keep, faces = _compact(np.concatenate(faces), with_rows=True)
            pids = np.concatenate(pids)[keep]
            rows = np.column_stack([pids, _face_keys(faces)])
            order = np.lexsort(rows.T[::-1])
            ordered = rows[order]
            new = np.ones(len(ordered), dtype=bool)
            new[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)
            run = np.cumsum(new) - 1
            free = np.zeros(len(rows), dtype=bool)
            free[order] = np.bincount(run)[run] == 1
            free &= ~_quads_under_triangles(faces, pids, free)
            tris, row = self._fan_block(faces[free])
            quad = _fan_codes(row)
            owner = pids[free][row]
            once = _once(np.column_stack([owner, np.sort(tris, axis=1)]))
            tris, owner, quad = tris[once], owner[once], quad[once]
            order = np.argsort(owner, kind="stable")
            tris, owner, quad = tris[order], owner[order], quad[order]
            uniq, start = np.unique(owner, return_index=True)
            for p, chunk, q in zip(uniq, np.split(tris, start[1:]),
                                   np.split(quad, start[1:]), strict=True):
                self._skins[int(p)] = _Surface(
                    chunk, np.ones(len(chunk), dtype=bool),
                    np.full(len(chunk), int(p), dtype=np.int64),
                    np.full(len(chunk), _is_closed(chunk), dtype=bool), q)
        return {p: self._skins[p] for p in parts}

    @staticmethod
    def _contact_name(kw: ContactKeyword) -> str:
        if getattr(kw, "title", None):
            return str(kw.title)
        if getattr(kw, "cid", None) is not None:
            return f"{kw.name} id {kw.cid}"
        return kw.name
