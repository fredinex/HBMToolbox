"""HBMToolbox.Tools.clearance -- keeping a morphed region out of named obstacles.

A kriging field is smooth but not contact-aware. It reproduces the motion of its
control points exactly and interpolates plausibly between them -- and knows nothing
about the bone surfaces, neighbouring ligaments or soft tissue that lie in the way.
For an HBM ligament re-kriged after a positioning run, that is the whole failure
mode: the attachment regions are placed correctly and the strand between them is
routed straight through the joint.

:class:`ClearanceProjector` is the answer this module implements -- the shape
prediction stays with the kriging, and admissibility is enforced afterwards:

1. **predict** -- the existing morph produces the preferred configuration;
2. **detect** -- named obstacle parts become surfaces; distances are measured;
3. **project** -- a violating node is moved the least distance that satisfies its
   clearance;
4. **relax** -- the *correction* is spread over the mesh topology, so the result has
   no spikes and no ruined elements;
5. **iterate** -- until nothing violates and the changes are small.

Local, not global
-----------------
This is a *local* contact tool: the caller names the parts the morphed region might
run into. That is the difference from
:meth:`~HBMToolbox.Tools.KrigingInterpolator.enforceContacts`, which enforces the
*global* contact a deck already declares, by reading its ``*CONTACT_*`` cards. Both
have their place, and they share the surface machinery
(:class:`~HBMToolbox.Tools.kriging._MasterSurface`, exact closest-point queries with
k-d-tree pruning), but nothing here consults a contact card. A ligament that must
stay out of a bone it has no contact definition against is exactly the case
``enforceContacts`` cannot express.

Why the correction is relaxed, and not the geometry
---------------------------------------------------
Projecting nodes one by one produces spikes, folds and bad Jacobians. The fix is to
smooth the *correction field*, keeping a shape term that preserves the kriging
solution's local edge vectors:

.. math::

    E_s = \\sum_{(i,k) \\in E} \\lVert (x_i - x_k) - (x_i^K - x_k^K) \\rVert^2

Writing :math:`x = x^K + u` turns this into :math:`\\sum \\lVert u_i - u_k \\rVert^2`
-- the Dirichlet energy of the correction. So the correction to apply is the
*smoothest* field that clears the obstacles: minimise that energy, with :math:`u = 0`
at the attachments, subject to one inequality per active node,

.. math::

    u_i \\cdot \\hat{n}_i \\; \\ge \\; c_i - d_i

("move at least far enough along the outward normal to reach the clearance"). It is
solved by projected Jacobi -- sweep each free node toward the mean of its neighbours,
then re-impose the inequalities -- which is sparse and bounded in cost, with no dense
system anywhere.

The inequality is the part that matters. Pinning each violating node to *exactly* its
own requirement looks equivalent and is not: the underside of a ligament slab and the
skin directly above it are both measured to the same obstacle surface, so pinning
sends both to the same place and collapses the strand to zero thickness. Asking
instead that each node reach *at least* its clearance lets the relaxation carry the
whole slab out together, thickness intact -- which is what the shape term was for.

The attachment is not a penetration
-----------------------------------
A ligament's bony insertion is *supposed* to touch bone. Demanding clearance there
would tear the anatomy apart. So the attachment nodes are a hard boundary condition
-- they never move -- and the clearance demanded of their neighbours ramps up with
geodesic distance *along the strand*
(:func:`~HBMToolbox.Tools.kriging.geodesic_distance`), from zero at the insertion to
its full value once ``transition`` has been travelled. Set no transition and the
full clearance applies everywhere but the attachment nodes themselves.

What it costs the mesh
----------------------
The correction is the smoothest field that clears the obstacle, which is not the same
as one that preserves the mesh. Over a steeply curved obstacle -- a ridge whose rise
is a large fraction of the strand's length -- the field genuinely compresses the
strand, because its near face has further to travel than its far face. That is a
property of the method, not a bug to tune away, and it is bounded: a one-element-thick
slab lifted clear of a ridge as high as half its span keeps about two thirds of its
thickness. What matters is that it is *measured*:
:attr:`ClearanceReport.max_edge_change` and :attr:`ClearanceReport.min_jacobian` are
filled on every run, so a correction that ruined the elements says so instead of
being written out as a finished model.

Folding onto itself
-------------------
:meth:`ClearanceProjector.setSelfContact` makes the corrected region an obstacle to
itself as well: a strand folded over, or two lobes of one part pressed together.
The one thing that makes that different from any other obstacle is that a surface
is at distance zero from itself everywhere, so a node is measured only against the
facets with no corner within ``rings`` element edges of it. The neighbourhood is
topology, built once; the surface moves with the correction and is re-measured
every pass. A solid's faces say which side is outside, so a node already inside
another lobe is found and pushed out; a shell's do not, so a shell fold is held
apart by distance alone. Both sheets of a fold give way, half each (see below).

Two structures that both give way
---------------------------------
A ligament against a bone is corrected on one side; a ligament against a ligament of
comparable stiffness should be corrected on both. Corrected *together* --
``addParts([a, b])`` with :meth:`~ClearanceProjector.setSelfContact` -- they are one
region, and each violating node pushes itself along its share of the shortfall and
the corners of the facet it struck the other way along the rest.
:meth:`~ClearanceProjector.setCompliance` sets the shares: ``w_own / (w_own +
w_other)``, even by default, and a weight of 0 holds a part where it is -- the
stiffer one kept, the other corrected around it.

Scope
-----
Ligament-vs-obstacle, where the obstacle is held fixed; the region against itself;
and several corrected structures against each other, split by compliance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from ..DynaParser import Deck
from ._faces import solid_corners
from .kriging import (
    _EdgeGraphMetric,
    _FrozenSurface,
    _MasterSurface,
    part_triangles,
)
from .report import CheckReport

#: Relaxation sweeps per iteration when none is asked for. Enough to carry a
#: correction a few elements along the strand without flattening it.
_RELAX_DEFAULT = 20


@dataclass(frozen=True)
class _Obstacle:
    """One resolved obstacle: its frozen surface, and which side of it is free.

    Frozen because an obstacle does not move while the correction runs -- the bone
    is where the positioning put it. So its vertices, facet normals and centroid
    k-d tree are resolved once here rather than on every pass's query, which is
    what :meth:`~HBMToolbox.Tools.kriging._MasterSurface.freeze` is for.
    """

    surface: _FrozenSurface
    outside: int
    #: Contact half-thickness source per facet, or ``None`` when the clearance is a
    #: plain distance. Read at query time, off the facet a node actually struck.
    facet_thickness: np.ndarray | None = None


@dataclass
class ClearanceReport(CheckReport):
    """The result of :meth:`ClearanceProjector.run`.

    :attr:`converged` is the one to read first. ``ok`` says nothing violates its
    clearance *now*; ``converged`` says the loop reached that state rather than
    being cut off at ``max_iter`` -- and a run that ran out of iterations has left
    the mesh mid-correction, which is not a state to write out unexamined.
    """

    #: Correction passes actually applied.
    iterations: int = 0
    #: Whether the loop ended because nothing violated any more.
    converged: bool = False
    #: Nodes that violated their clearance in the final correcting pass. The
    #: relaxation moves more than these -- see :attr:`moved_nodes`.
    violating_nodes: int = 0
    #: Nodes whose position actually changed over the whole run.
    moved_nodes: int = 0
    #: Deepest remaining violation (demanded clearance minus achieved), <= 0 is clean.
    max_violation: float = 0.0
    #: Achieved clearance per obstacle group, keyed by its index in the order added;
    #: the region against itself (:meth:`ClearanceProjector.setSelfContact`) under
    #: :data:`SELF`.
    min_clearance: dict[int, float] = field(default_factory=dict)
    #: Largest single-node movement in the final pass.
    max_node_change: float = 0.0
    #: Worst scaled Jacobian over the corrected solids (``None`` if there are none).
    min_jacobian: float | None = None
    #: Largest edge-length ratio change against the pre-correction mesh.
    max_edge_change: float = 0.0
    #: Quality limits given to :meth:`ClearanceProjector.setLimits` that the result
    #: does not meet, one sentence each. Empty when none were given, or all were met.
    breaches: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the correction finished *and* the mesh it left is acceptable.

        Two things have to hold. :attr:`converged` -- the loop's only exit other than
        running out of iterations is a pass that found no shortfall above the
        tolerance, so that is the clearance half of the answer. (:attr:`max_violation`
        carries the number, which on a clean run is negative, the slack, and hovers
        around zero wherever a node was pushed to rest precisely on its clearance, so
        it is not a threshold to re-test here.) And no :attr:`breaches`: a correction
        that cleared every obstacle by wrecking the elements has not succeeded, and a
        limit the caller stated is the only way this can know where that line is.
        """
        return self.converged and not self.breaches

    def summary(self) -> str:
        head = (f"clearance: {self.iterations} pass(es), "
                f"{self.violating_nodes} violating node(s), "
                f"{self.moved_nodes} moved")
        if not self.complete:
            head += f" ({self.coverage()})"
        if not self.converged:
            return (head + " -- DID NOT CONVERGE, worst remaining violation "
                    f"{self.max_violation:.4g}")
        detail = ""
        if self.min_clearance:
            worst = min(self.min_clearance.values())
            detail = f", tightest clearance {worst:.4g}"
        if self.min_jacobian is not None:
            detail += f", min scaled Jacobian {self.min_jacobian:.4g}"
        if self.breaches:
            return (head + f" -- converged{detail}, but BREACHED "
                    f"{len(self.breaches)} quality limit(s): "
                    + "; ".join(self.breaches))
        return head + f" -- converged{detail}"


#: The :attr:`ClearanceReport.min_clearance` key of the region against itself.
SELF = -1


class _SelfContact:
    """The corrected region's own surface, measured as it moves.

    Held for a run: the facets (as rows into the corrected node array), which of
    them are solid faces, and each node's neighbourhood -- all topology, so built
    once. The coordinates, the facet frame and the k-d tree follow the correction
    and are rebuilt on every :meth:`measure`.
    """

    def __init__(self, tri_rows, solid, near, movable, need, node_weight,
                 facet_weight) -> None:
        self.tri_rows = tri_rows
        self.solid = solid
        self.near = near
        self.movable = movable & (node_weight > 0.0)
        self.need = need
        self.node_weight = node_weight
        self.facet_weight = facet_weight
        #: The struck facets' share, as ``(rows, direction, push)``: filled by
        #: :meth:`measure`.
        self.struck = (np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty(0))
        self.tightest = float("inf")

    def measure(self, pos, free, band: float, tol: float = 0.0):
        """``(rows, push direction, push, shortfall)`` for the ``free`` nodes near a
        fold: ``push`` is this node's share of the ``shortfall``."""
        from scipy.spatial import cKDTree

        from .kriging import _closest_point_on_triangles

        empty = (np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty(0), np.empty(0))
        self.struck = empty[:3]
        self.tightest = float("inf")               # nothing near: no fold to measure
        tri = self.tri_rows
        if not len(tri) or not len(free):
            return empty
        A, B, C = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        normal = np.cross(B - A, C - A)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
        centroid = (A + B + C) / 3.0
        reach = float(np.sqrt(np.maximum.reduce(
            [((V - centroid) ** 2).sum(1) for V in (A, B, C)])).max())
        pts, need = pos[free], self.need[free]
        lists = cKDTree(centroid).query_ball_point(pts, need + max(band, 0.0) + reach)
        sizes = np.fromiter((len(c) for c in lists), dtype=np.int64, count=len(lists))
        if not sizes.any():
            return empty
        node = np.repeat(np.arange(len(free)), sizes)
        facet = np.concatenate([np.asarray(c, dtype=np.int64) for c in lists if c])
        own = np.zeros(len(node), dtype=bool)
        for c in range(3):
            own |= np.asarray(self.near[free[node], tri[facet, c]]).ravel()
        node, facet = node[~own], facet[~own]
        if not len(node):
            return empty
        diff = pts[node] - _closest_point_on_triangles(pts[node], A[facet], B[facet],
                                                       C[facet])
        dist = np.sqrt((diff * diff).sum(1))
        facing = np.divide((diff * normal[facet]).sum(1), dist,
                           out=np.zeros_like(dist), where=dist > 0)
        # each node's nearest facet, the most squarely facing one among equals
        order = np.lexsort((-np.abs(facing), dist, node))
        first = np.ones(len(order), dtype=bool)
        first[1:] = node[order][1:] != node[order][:-1]
        pick = order[first]
        nearest = dist[pick]
        tie = dist <= nearest[np.searchsorted(node[pick], node)] * (1 + 1e-6) + 1e-12
        # A solid face knows its outside; where the faces facing a node most
        # squarely disagree (a seam) it is read as outside, as a shell is.
        conflict = np.zeros(len(free), dtype=bool)
        np.logical_or.at(conflict, node[tie], facing[tie] > 0)
        inside = self.solid[facet[pick]] & (facing[pick] < 0) & ~conflict[node[pick]]
        gap = np.where(inside, -nearest, nearest)
        away = np.divide(diff[pick], nearest[:, None], out=normal[facet[pick]].copy(),
                         where=nearest[:, None] > 0)
        direction = np.where(inside[:, None], normal[facet[pick]], away)
        at = node[pick]
        short = need[at] - gap
        self.tightest = float(gap.min())
        # Both sides give way, each by its compliance's share (half each by
        # default): the node along the push, the struck facet's corners the other
        # way. A facet with a held corner cannot give way, and the node takes it all.
        corners = tri[facet[pick]]
        mine = self.node_weight[free[at]]
        other = self.facet_weight[facet[pick]]
        share = np.divide(mine, mine + other, out=np.ones_like(mine),
                          where=(mine + other) > 0)
        share = np.where(self.movable[corners].all(axis=1), share, 1.0)
        push = np.where(short > 0, share * short, short)
        back = (short > 0) & (share < 1.0)
        self.struck = (corners[back].ravel(),
                       np.repeat(-direction[back], 3, axis=0),
                       np.repeat((1.0 - share[back]) * short[back], 3))
        live = short > -band
        return free[at[live]], direction[live], push[live], short[live]


def _shell_nodes(deck, pids) -> np.ndarray:
    """The node ids of the shells of parts ``pids``."""
    from ..DynaParser.keywords.element import ElementShellKeyword

    wanted = np.asarray(list(pids), dtype=np.int64)
    found = [kw.connectivity[np.isin(kw.table.column("pid"), wanted)].ravel()
             for kw in deck.keywords
             if isinstance(kw, ElementShellKeyword) and len(kw.table)]
    found = [f for f in found if len(f)]
    return sorted_unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)


class ClearanceProjector:
    """Push a morphed node set out of named obstacle parts, and keep it a mesh.

    Fluent builder, run last::

        from HBMToolbox.Tools import ClearanceProjector

        report = (ClearanceProjector(deck)
                  .addParts([101])                     # the ligament
                  .addObstacleParts([12, 13])          # the bones it must avoid
                  .setClearance(0.3)                   # model length units
                  .setAttachment(transition=5.0)       # ramp over 5 units of strand
                  .run())
        print(report.summary())

    The deck is corrected in place (``run(apply=False)`` to inspect first, via
    :attr:`corrected`). See the module docstring for what the loop does and why.
    """

    def __init__(self, deck: Deck, *, verbose: bool = False) -> None:
        self.deck = deck
        self.graph = deck.graph
        self.verbose = bool(verbose)
        self._parts: list[int] = []
        self._extra_nodes: set[int] = set()
        self._obstacles: list[tuple[list[int], float | None, int]] = []
        self._clearance = 0.0
        self._from_thickness = False
        self._thickness_scale = 1.0
        self._tol = 1e-6
        self._attachment: list[int] | None = None
        self._transition = 0.0
        self._band = 0.0
        self._surface_only = True
        self._relax = _RELAX_DEFAULT
        self._max_step: float | None = None
        self._max_iter = 20
        self._min_jacobian: float | None = None
        self._max_edge_change: float | None = None
        self._corrected: tuple[np.ndarray, np.ndarray] | None = None
        self._self: tuple[float | None, int] | None = None
        self._compliance: dict[int, float] = {}

    # -- what is corrected ----------------------------------------------------
    def addParts(self, pids: Sequence[int]) -> ClearanceProjector:
        """Add the parts whose nodes are corrected (the ligament). Repeatable."""
        self._parts.extend(int(p) for p in pids)
        return self

    def addNodes(self, node_ids: Sequence[int]) -> ClearanceProjector:
        """Correct these node ids as well as the parts' nodes.

        A node outside :meth:`addParts` has no place in the mesh topology this works
        over, so it is projected but never relaxed and gets no geodesic ramp. That
        is recorded in the report rather than assumed harmless.
        """
        self._extra_nodes.update(int(n) for n in node_ids)
        return self

    # -- what it is kept out of -----------------------------------------------
    def addObstacleParts(self, pids: Sequence[int], *,
                         clearance: float | None = None,
                         outside: int = 1) -> ClearanceProjector:
        """Add an obstacle: the surface of these parts, which must not be entered.

        Shell elements and the *free faces* of solid elements form the surface
        (:func:`~HBMToolbox.Tools.kriging.part_triangles`). Repeat the call for
        obstacles that need different clearances; ``clearance`` overrides
        :meth:`setClearance` for this group alone. Obstacles are held fixed -- apply
        their motion to the deck before running.

        ``outside`` says which side of the surface is the admissible one, as a sign
        on the facet normals: ``+1`` (default) is the side they point to. For solid
        parts this is unambiguous -- the free faces are wound outward, so ``+1`` is
        outside the bone. For *shell* obstacles it is the deck's own winding, and a
        part wound the other way needs ``outside=-1``. *Beside* an open shell
        obstacle -- a node whose closest point is on its free border -- there is no
        side: only the distance to the rim is kept, and a node too near it is
        moved away from the rim, not through the level of the surface.

        Note what this is not: the side is **not** learned from where the nodes
        start. It cannot be -- a correction pass runs on a mesh that is *already*
        penetrating, which is the entire reason it exists, so "the side it started
        on" is the wrong side by construction.
        """
        if int(outside) not in (1, -1):
            raise ValueError(f"outside must be +1 or -1, got {outside!r}")
        self._obstacles.append(([int(p) for p in pids],
                                None if clearance is None else float(clearance),
                                int(outside)))
        return self

    def setSelfContact(self, clearance: float | None = None, *,
                       rings: int = 2) -> ClearanceProjector:
        """Keep the corrected region out of *itself* as well -- a strand folding over.

        The region's own surface -- its shells and the free faces of its solids --
        becomes one more obstacle, but one that moves with the correction and that
        a node must not measure against its own neighbourhood: a smoothly
        continuing surface is at distance zero from itself everywhere. So a node is
        measured only against the facets with no corner within ``rings`` edges of
        it, counted over the region's *element* edges -- which is what keeps a
        solid strand's underside out of its top skin's neighbourhood only when the
        strand is thicker than ``rings`` elements. Default 2: raise it for a thick
        strand, or a slab reads its own far side as a fold.

        ``clearance`` is the gap to keep between the two sheets of a fold (default:
        the :meth:`setClearance` value), ramped away from the attachment like every
        other demand. A solid's face says which side is outside, so a node that has
        already passed through the other sheet is found and pushed back out; a
        shell's winding says nothing, so a shell fold is kept apart by distance
        alone and one that has already passed through itself reads as a gap.

        Both sheets of a fold move: each takes half the shortfall, or all of it
        where the other sheet is held by the attachment.
        """
        if int(rings) < 1:
            raise ValueError(f"rings must be at least 1, got {rings!r}")
        self._self = (None if clearance is None else float(clearance), int(rings))
        return self

    def setCompliance(self, weights: dict[int, float]) -> ClearanceProjector:
        """How much each corrected part gives way where two of them meet.

        Two ligaments of comparable stiffness both yield: correct them together
        (``addParts([a, b])`` with :meth:`setSelfContact`) and, where each is short
        of the other, each takes its share of the correction,
        ``w_own / (w_own + w_other)``. Parts not named weigh 1, so the default is an
        even split. A weight of 0 holds the part: it is never moved -- the stiffer
        structure kept where it is, the other corrected around it, which is the
        bone case with a ligament for the bone.
        """
        bad = {int(p): w for p, w in weights.items() if not float(w) >= 0.0}
        if bad:
            raise ValueError(f"compliance must be >= 0, got {bad}")
        self._compliance = {int(p): float(w) for p, w in weights.items()}
        return self

    # -- how much room --------------------------------------------------------
    def setClearance(self, value: float, *, from_thickness: bool = False,
                     thickness_scale: float = 1.0,
                     tol: float = 1e-6) -> ClearanceProjector:
        """Set the gap to keep between a corrected node and an obstacle surface.

        ``value`` is in model length units and is the whole story unless
        ``from_thickness`` is set, which adds the FE representation on top:
        ``0.5 * (t_node + t_obstacle) * thickness_scale``, the half-thickness sum
        LS-DYNA's contact offsets its surfaces by, taken from
        :class:`~HBMToolbox.Tools.ShellThickness` on the corrected side and from the
        struck facet's own corners on the obstacle side.

        A node the deck states no thickness for keeps ``value`` alone and is recorded
        in :attr:`~.CheckReport.skipped` -- 0.0 is what an unresolved node and a
        stated zero both carry, and reading the first as a thin shell is how a check
        comes to under-report. Solid ligaments have no shell thickness at all; there
        ``value`` is the only sensible input, which is why it is the primary one.

        ``tol`` is the violation depth treated as noise.
        """
        self._clearance = float(value)
        self._from_thickness = bool(from_thickness)
        self._thickness_scale = float(thickness_scale)
        self._tol = float(tol)
        return self

    def setAttachment(self, node_ids: Sequence[int] | None = None, *,
                      transition: float = 0.0) -> ClearanceProjector:
        """Fix the attachment nodes and ramp the clearance up away from them.

        ``node_ids`` default (``None``) to the *interface*: the nodes the corrected
        parts share with any other part of the model -- the same anchors
        :meth:`~HBMToolbox.Tools.KrigingControlPoints.addMeshedPoints` takes as
        control points. These nodes never move: their position is what the morph was
        anchored on.

        ``transition`` is the geodesic distance, *along the corrected mesh*, over
        which the demanded clearance rises from zero at the attachment to its full
        value. 0 (the default) means no ramp: full clearance everywhere except the
        fixed nodes themselves. There is no defensible default length here -- it is a
        property of the ligament -- so none is guessed.
        """
        self._attachment = None if node_ids is None else [int(n) for n in node_ids]
        self._transition = float(transition)
        return self

    def setActivation(self, band: float = 0.0, *,
                      surface_only: bool = True) -> ClearanceProjector:
        """Choose which nodes the obstacle acts on, and how early.

        ``band`` holds nodes that are already within that distance of their clearance
        limit, so the relaxation cannot press them in while it smooths. They are not
        themselves moved -- only a real shortfall produces a correction -- so the
        activation zone widens the active set without adding motion.

        ``surface_only`` (default) projects only the nodes on the corrected region's
        **outer surface**, exactly as an FE contact treats a slave *surface* rather
        than a slave volume. This matters for solid ligaments: an interior node is
        also inside the obstacle, and projecting it independently would drive it to
        the same clearance as the skin above it -- collapsing the strand to zero
        thickness and inverting its elements. Held to the surface, the skin is
        projected and the interior follows through the relaxation, which is what
        preserves the slab. For a shell ligament every node is a surface node and the
        setting changes nothing. Turn it off only to reproduce the naive behaviour.
        """
        self._band = float(band)
        self._surface_only = bool(surface_only)
        return self

    def setRelaxation(self, iterations: int = _RELAX_DEFAULT) -> ClearanceProjector:
        """Jacobi sweeps used to spread each pass's correction over the mesh.

        0 disables relaxation and projects nodes independently -- which is what
        produces the spikes this exists to prevent; useful only to see the difference.
        """
        self._relax = int(iterations)
        return self

    def setLimits(self, *, max_step: float | None = None, max_iter: int = 20,
                  min_jacobian: float | None = None,
                  max_edge_change: float | None = None) -> ClearanceProjector:
        """Bound the loop and state what counts as an acceptable mesh.

        ``max_step`` caps how far a node may move in one pass (damps the oscillation
        two opposing obstacles can drive); ``max_iter`` ends the loop regardless --
        a run that hits it reports ``converged=False``.

        ``min_jacobian`` and ``max_edge_change`` say what counts as an acceptable
        mesh. Both are measured on every run regardless and land on the report; give
        a limit and the result is also *judged* against it -- a miss is written into
        :attr:`ClearanceReport.breaches` and takes ``ok`` down with it, because a
        correction that cleared every obstacle by wrecking the elements has not
        succeeded. Without a limit there is no line to be on the wrong side of, so
        the numbers are reported and nothing is claimed about them.
        """
        self._max_step = None if max_step is None else float(max_step)
        self._max_iter = int(max_iter)
        self._min_jacobian = None if min_jacobian is None else float(min_jacobian)
        self._max_edge_change = (None if max_edge_change is None
                                 else float(max_edge_change))
        return self

    # -- results --------------------------------------------------------------
    @property
    def corrected(self) -> tuple[np.ndarray, np.ndarray]:
        """``(node_ids, xyz)`` of the corrected nodes after :meth:`run`."""
        if self._corrected is None:
            raise RuntimeError("no result yet -- call run() first")
        return self._corrected

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    # -- the run --------------------------------------------------------------
    def run(self, *, apply: bool = True) -> ClearanceReport:
        """Correct the nodes until nothing violates its clearance.

        With ``apply`` (default) the new coordinates are written into the deck;
        either way they are available on :attr:`corrected`. Returns the
        :class:`ClearanceReport` -- check ``converged`` before trusting the mesh.
        """
        report = ClearanceReport()
        if not self._obstacles and self._self is None:
            raise ValueError("no obstacles -- call addObstacleParts() or "
                             "setSelfContact() first")
        if self._self is not None and not self._parts:
            raise ValueError("self-contact needs the parts' mesh -- call addParts()")

        nids, pos0 = self._node_set()
        if not len(nids):
            raise ValueError("no nodes to correct -- call addParts() or addNodes()")
        index = {int(n): i for i, n in enumerate(nids)}

        metric = self._metric(report)
        fixed = self._fixed_mask(nids, index, report)
        ramp = self._ramp(nids, index, metric, report)
        surfaces = self._surfaces(report)
        clearances = self._clearances(nids, ramp, report)

        free = self._active_set(nids, fixed)
        # the demanded clearance is a per-node field; only the active nodes are ever
        # queried, so narrow it once rather than on every pass
        needs = [c[free] for c in clearances]
        self._log(f"clearance: {len(nids)} node(s), {len(free)} active, "
                  f"{len(surfaces)} obstacle(s)")

        pos = pos0.copy()
        relax = self._relax_operator(nids, metric)
        folding = self._self_contact(nids, fixed, ramp, metric)

        for it in range(self._max_iter + 1):
            constraints = []
            worst = -np.inf
            violating = 0
            for s, obstacle in enumerate(surfaces):
                outside = obstacle.outside
                cps, sd, nrm, facet, beside = obstacle.surface.closest(
                    pos[free], with_facet=True, with_border=True)
                gap = outside * sd            # >= 0 is on the admissible side
                away = outside * nrm
                if beside.any():
                    # Beside an open shell obstacle -- the closest point on its free
                    # border -- there is no admissible side: the sign flips as a
                    # node passes the level of the surface without crossing it. Only
                    # the distance to the rim counts there, and away from the rim
                    # is the way out.
                    gap = np.where(beside, np.abs(sd), gap)
                    off = pos[free] - cps
                    length = np.linalg.norm(off, axis=1, keepdims=True)
                    radial = np.divide(off, length, out=away.copy(), where=length > 0)
                    away = np.where(beside[:, None], radial, away)
                need = needs[s]
                if obstacle.facet_thickness is not None:
                    # the struck facet's own half-thickness, ramped like the rest of
                    # the demand so the attachment stays exempt from it too
                    need = need + (0.5 * self._thickness_scale
                                   * obstacle.facet_thickness[facet] * ramp[free])
                short = need - gap            # > 0 is a violation of the clearance
                worst = max(worst, float(short.max()) if len(short) else -np.inf)
                report.min_clearance[s] = float(gap.min()) if len(gap) else float("inf")
                violating += int((short > self._tol).sum())
                # The activation zone keeps a node that is merely *close* under its
                # constraint too. Its shortfall is negative, so the inequality below
                # asks nothing of it -- it acts purely as a barrier, stopping the
                # relaxation from pressing it into the obstacle while it smooths.
                live = short > -self._band
                if live.any():
                    constraints.append((free[live], away[live], short[live]))

            if folding is not None:
                rows, direction, push, short = folding.measure(pos, free, self._band,
                                                               self._tol)
                report.min_clearance[SELF] = folding.tightest
                if len(short):
                    worst = max(worst, float(short.max()))
                    violating += int((short > self._tol).sum())
                    constraints.append((rows, direction, push))
                    if len(folding.struck[0]):
                        constraints.append(folding.struck)

            report.max_violation = float(worst) if np.isfinite(worst) else 0.0
            if not violating:
                report.converged = True
                break
            if it == self._max_iter:
                break

            u = relax(constraints, fixed)
            if self._max_step is not None:
                norm = np.linalg.norm(u, axis=1)
                over = norm > self._max_step
                if over.any():
                    u[over] *= (self._max_step / norm[over])[:, None]
            pos = pos + u
            report.iterations = it + 1
            report.violating_nodes = violating
            report.max_node_change = float(np.linalg.norm(u, axis=1).max())
            self._log(f"  pass {it + 1}: {violating} node(s) violating, "
                      f"worst {worst:.4g}, max move {report.max_node_change:.4g}")

        report.moved_nodes = int((np.linalg.norm(pos - pos0, axis=1) > self._tol).sum())
        self._measure_mesh(nids, pos, pos0, metric, report)
        self._corrected = (nids, pos)
        if apply:
            self.deck.geometry.overlay(nids, pos)
        return report

    # -- pieces ---------------------------------------------------------------
    def _node_set(self) -> tuple[np.ndarray, np.ndarray]:
        """The corrected node ids (sorted) and their current coordinates."""
        ids = set(self._extra_nodes)
        if self._parts:
            ids.update(int(n) for n in self.graph.part_mesh(self._parts)[1])
        nids = np.fromiter(sorted(ids), dtype=np.int64, count=len(ids))
        return nids, self.graph.node_coordinates_of(nids)

    def _metric(self, report: ClearanceReport) -> _EdgeGraphMetric | None:
        """The edge graph over the corrected parts -- topology for ramp and relaxation."""
        if not self._parts:
            report.skip("relaxation", "no parts given, so there is no mesh topology")
            return None
        return _EdgeGraphMetric.from_deck(self.deck, self._parts,
                                          disconnected="euclidean")

    def _active_set(self, nids, fixed) -> np.ndarray:
        """Rows of ``nids`` the obstacles may act on: not held, and on the skin.

        The skin is the corrected parts' shell elements plus their solids' free faces
        -- the same surface :func:`~HBMToolbox.Tools.kriging.part_triangles` builds an
        obstacle from, used here on the corrected side. Nodes added by
        :meth:`addNodes` are always active: they have no element topology here, so
        there is no interior for them to be in.

        An interior node left out here is not a gap in the check, so it is not a
        :class:`~HBMToolbox.Tools.Skip`: it is inside the body of the strand, it moves
        with the relaxation like every other unconstrained node, and making it a slave
        in its own right is the thing that collapses a slab. It is logged, not
        reported as unlooked-at.
        """
        eligible = ~fixed
        if self._surface_only and self._parts:
            skin = sorted_unique(np.asarray(
                part_triangles(self.deck, self._parts), dtype=np.int64))
            if self._extra_nodes:
                skin = np.union1d(skin, np.fromiter(
                    self._extra_nodes, dtype=np.int64, count=len(self._extra_nodes)))
            on_skin = np.isin(nids, skin)
            interior = int((eligible & ~on_skin).sum())
            if interior:
                self._log(f"  {interior} interior node(s) carried by the relaxation "
                          "rather than projected")
            eligible &= on_skin
        return np.nonzero(eligible)[0]

    def _fixed_mask(self, nids, index, report) -> np.ndarray:
        """Which corrected nodes are held: the attachment, and the parts given a
        compliance of 0. They never move."""
        fixed = self._node_weights(nids) == 0.0
        for nid in self._attachment_nodes():
            i = index.get(int(nid))
            if i is None:
                report.skip(f"attachment node {int(nid)}",
                            "not among the corrected nodes")
                continue
            fixed[i] = True
        return fixed

    def _attachment_nodes(self) -> list[int]:
        """The attachment node ids -- given, or the interface with the rest of the model.

        The interface is the same set
        :meth:`~HBMToolbox.Tools.KrigingControlPoints.addMeshedPoints` anchors a
        morph on: nodes used by the corrected parts *and* by some other part.
        """
        if self._attachment is not None:
            return self._attachment
        if not self._parts:
            return []
        mine = {int(p) for p in self._parts}
        others = [p for p in self.graph.parts if p is not None and p not in mine]
        if not others:
            return []
        own = set(self.graph.part_mesh(mine)[1])
        return sorted(own & set(self.graph.part_mesh(others)[1]))

    def _ramp(self, nids, index, metric, report) -> np.ndarray:
        """Per-node clearance factor: 0 at the attachment, 1 beyond ``transition``."""
        ramp = np.ones(len(nids))
        if self._transition <= 0.0:
            return ramp
        sources = [n for n in self._attachment_nodes() if int(n) in index]
        if metric is None or not sources:
            report.skip("attachment transition",
                        "no attachment nodes on the corrected mesh")
            return ramp
        graph_ids = metric.node_ids
        dist = metric.distance_from_nodes(sources)
        # nids is sorted and holds every graph node, so searchsorted is the whole
        # mapping -- no per-node dict lookup over a mesh that can be a million nodes
        rows = np.searchsorted(nids, graph_ids)
        t = np.clip(dist / self._transition, 0.0, 1.0)
        # smoothstep, so the clearance leaves the attachment with zero slope rather
        # than a kink that would show as a crease in the corrected strand
        ramp[rows] = t * t * (3.0 - 2.0 * t)
        unreachable = ~np.isfinite(dist)
        if unreachable.any():
            ramp[rows[unreachable]] = 1.0
            report.skip(f"{int(unreachable.sum())} node(s)",
                        "not edge-connected to the attachment, ramped to full clearance")
        return ramp

    def _surfaces(self, report=None) -> list[_Obstacle]:
        """One :class:`_Obstacle` per group added with :meth:`addObstacleParts`.

        The obstacles are static during a run, so each one's coordinates are read
        once into a dict and the resolver is a dict lookup -- the surface machinery
        re-reads its vertices on every query, and going back to the model graph each
        time is the only part of that which is not cheap.

        ``facet_thickness`` is filled only when the clearance asks for it: the
        obstacle's contribution is a property of the facet actually struck, not of
        the node doing the striking, so it is carried here and added at query time.
        """
        thickness = None
        if self._from_thickness:
            from .thickness import ShellThickness
            thickness = ShellThickness(self.deck)
        out = []
        for pids, _clear, outside in self._obstacles:
            tris = part_triangles(self.deck, pids)
            if not tris:
                raise ValueError(
                    f"obstacle parts {pids} carry no shell or solid elements -- "
                    "there is no surface to stay out of")
            surf = _MasterSurface(tris)
            coords = self.graph.node_coordinates_of(surf.node_ids)
            table = {int(n): coords[i] for i, n in enumerate(surf.node_ids)}
            facet_thk = None
            if thickness is not None:
                # per facet, the mean of its three corners -- as PenetrationChecker
                # does for its single-surface facets
                t_node, resolved = thickness.of_nodes_resolved(surf.node_ids)
                facet_thk = t_node[np.searchsorted(surf.node_ids,
                                                   surf.tri_nids)].mean(axis=1)
                # A solid face has no shell thickness and is right to add none;
                # a *shell* of the obstacle without one is the gap the corrected
                # side already reports for its own nodes.
                on_shells = np.isin(surf.node_ids, _shell_nodes(self.deck, pids))
                gap = int((on_shells & ~resolved).sum())
                if gap and report is not None:
                    report.skip(f"obstacle {pids}: {gap} shell node(s)",
                                "no shell thickness in the deck, obstacle "
                                "half-thickness taken as 0")
            out.append(_Obstacle(surf.freeze(table.__getitem__), outside, facet_thk))
        return out

    def _clearances(self, nids, ramp, report) -> list[np.ndarray]:
        """The demanded clearance per obstacle, for every node, ramp already applied.

        This is everything known before a query: the stated value plus, when asked
        for, the *corrected* side's half-thickness. The obstacle's own half is added
        at query time from the facet that was struck (:meth:`_surfaces`).
        """
        thick = None
        if self._from_thickness:
            from .thickness import ShellThickness
            t, resolved = ShellThickness(self.deck).of_nodes_resolved(nids)
            if not resolved.all():
                report.skip(f"{int((~resolved).sum())} node(s)",
                            "no shell thickness in the deck, clearance from the "
                            "given value alone")
            thick = t
        out = []
        for _pids, override, _outside in self._obstacles:
            base = self._clearance if override is None else override
            c = np.full(len(nids), float(base))
            if thick is not None:
                c = c + 0.5 * thick * self._thickness_scale
            out.append(c * ramp)
        return out

    def _self_contact(self, nids, fixed, ramp, metric) -> _SelfContact | None:
        """The region's own surface as an obstacle (:meth:`setSelfContact`)."""
        if self._self is None:
            return None
        from scipy.sparse import csr_matrix, identity

        from .penetration import PenetrationChecker

        clearance, rings = self._self
        surface = PenetrationChecker(self.deck)._parts_surface(self._parts)
        tri_rows = np.searchsorted(nids, surface.tris)
        n = len(nids)
        if metric is not None:
            adj = metric.adjacency.tocoo()
            rows = np.searchsorted(nids, metric.node_ids[adj.row])
            cols = np.searchsorted(nids, metric.node_ids[adj.col])
            step = csr_matrix((np.ones(adj.nnz, dtype=np.int8), (rows, cols)),
                              shape=(n, n))
        else:
            step = csr_matrix((n, n), dtype=np.int8)
        step = (step + identity(n, dtype=np.int8, format="csr")).astype(bool)
        near = step
        for _ in range(rings - 1):
            near = (near @ step).astype(bool)
        need = (self._clearance if clearance is None else clearance) * ramp
        facet_weight = np.array([self._compliance.get(int(p), 1.0) for p in
                                 surface.part.tolist()], dtype=float)
        return _SelfContact(tri_rows, surface.solid, near.tocsr(), ~fixed, need,
                            self._node_weights(nids), facet_weight)

    def _node_weights(self, nids) -> np.ndarray:
        """Each corrected node's compliance: its part's, the least where it is on
        several (a node shared with a held part is held)."""
        if not self._compliance:
            return np.ones(len(nids))
        weight = np.full(len(nids), np.inf)
        for pid in dict.fromkeys(self._parts):
            on = np.isin(nids, self.graph.part_mesh([pid])[1])
            weight[on] = np.minimum(weight[on], self._compliance.get(pid, 1.0))
        weight[~np.isfinite(weight)] = 1.0              # a node given by addNodes
        return weight

    def _relax_operator(self, nids, metric):
        """Return ``relax(constraints, fixed) -> u``: the correction field of §6.

        ``constraints`` is a list of ``(rows, normal, shortfall)``, one per obstacle:
        each listed node must end up at least ``shortfall`` further along ``normal``
        than it is now. ``u`` is the smoothest field that satisfies all of them.

        The method is projected Jacobi: sweep every unconstrained row toward the mean
        of its mesh neighbours (which minimises the module docstring's :math:`E_s`),
        then re-impose each constraint. Two things make the inequality essential
        rather than a nicety:

        * a node the relaxation has *already* lifted past its requirement is left
          alone, so the correction is not clipped back down;
        * two neighbours needing different amounts -- the underside of a ligament
          slab and the skin directly above it -- are not forced to the same place.
          Pinning both to their own exact requirement is what collapses a slab to
          zero thickness, because both requirements are measured to the same surface.

        A node in the activation band has a negative shortfall, so its constraint
        asks nothing and merely stops the sweep from pressing it inward.
        """
        n = len(nids)
        sweeps = max(1, self._relax)

        def impose(u: np.ndarray, constraints) -> None:
            for rows, nhat, short in constraints:
                along = (u[rows] * nhat).sum(1)
                deficit = short - along
                need = deficit > 0.0
                if need.any():
                    idx = rows[need]
                    u[idx] = u[idx] + deficit[need, None] * nhat[need]

        if metric is None or self._relax <= 0:
            # No topology (or relaxation turned off): each node takes its own minimal
            # correction and nothing is spread -- §4.3 without §6.
            def project(constraints, fixed):
                u = np.zeros((n, 3))
                impose(u, constraints)
                u[fixed] = 0.0
                return u
            return project

        from scipy.sparse import csr_matrix, diags

        adj = metric.adjacency.tocoo()
        rows = np.searchsorted(nids, metric.node_ids[adj.row])
        cols = np.searchsorted(nids, metric.node_ids[adj.col])
        # Uniform weights: E_s sums over edges, so every neighbour counts once.
        w = csr_matrix((np.ones(adj.nnz), (rows, cols)), shape=(n, n))
        deg = np.asarray(w.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        avg = (diags(inv) @ w).tocsr()
        isolated = deg == 0              # extra nodes with no mesh around them

        def relax(constraints, fixed: np.ndarray) -> np.ndarray:
            u = np.zeros((n, 3))
            hold = fixed | isolated
            for _ in range(sweeps):
                impose(u, constraints)
                nxt = avg @ u
                nxt[hold] = u[hold]      # attachments stay at zero; isolated nodes keep
                u = nxt                  # whatever their own constraint gave them
            impose(u, constraints)       # the sweep must not end below a requirement
            u[fixed] = 0.0
            return u

        return relax

    def _measure_mesh(self, nids, pos, pos0, metric, report) -> None:
        """Fill the report's mesh-quality fields from the corrected coordinates.

        Per-pass this uses the array kernels directly rather than
        :class:`~HBMToolbox.Tools.MeshQuality`, which snapshots the whole deck and
        walks every element -- too much to pay inside a loop. The two agree on the
        numbers; this one just looks at less.
        """
        if metric is not None:
            adj = metric.adjacency.tocoo()
            keep = adj.row < adj.col
            a = np.searchsorted(nids, metric.node_ids[adj.row[keep]])
            b = np.searchsorted(nids, metric.node_ids[adj.col[keep]])
            if len(a):
                before = np.linalg.norm(pos0[a] - pos0[b], axis=1)
                after = np.linalg.norm(pos[a] - pos[b], axis=1)
                ratio = np.divide(after, before, out=np.ones_like(after),
                                  where=before > 0)
                report.max_edge_change = float(np.abs(ratio - 1.0).max())

        conn = self._solid_connectivity(nids)
        if conn is not None and len(conn):
            from .quality import MeshQuality
            report.min_jacobian = float(
                MeshQuality._hex_scaled_jacobian(pos[conn]).min())

        # The limits the caller stated are the only place this can learn what counts
        # as an acceptable mesh, so a number that misses one is said out loud rather
        # than left in a field for somebody to compare by hand.
        if self._min_jacobian is not None:
            if report.min_jacobian is None:
                report.skip("minimum Jacobian limit",
                            "the corrected parts carry no solid elements")
            elif report.min_jacobian < self._min_jacobian:
                report.breaches.append(
                    f"minimum scaled Jacobian {report.min_jacobian:.4g} is below the "
                    f"{self._min_jacobian:.4g} asked for")
        if (self._max_edge_change is not None
                and report.max_edge_change > self._max_edge_change):
            report.breaches.append(
                f"largest edge-length change {report.max_edge_change:.4g} exceeds "
                f"the {self._max_edge_change:.4g} allowed")

    def _solid_connectivity(self, nids) -> np.ndarray | None:
        """``(M, 8)`` rows into the corrected node array, for the corrected solids.

        Masked block by block rather than element by element: a full human body model
        has millions of solids, and this runs over every ``*ELEMENT_SOLID`` in the
        deck to find the handful belonging to one ligament.
        """
        from ..DynaParser.keywords.element import ElementSolidKeyword
        if not self._parts:
            return None
        wanted = np.fromiter((int(p) for p in self._parts), dtype=np.int64,
                             count=len(self._parts))
        blocks = []
        for kw in self.deck.keywords:
            if not (isinstance(kw, ElementSolidKeyword) and len(kw.table)):
                continue
            mine = np.isin(np.asarray(kw.table.column("pid"), dtype=np.int64), wanted)
            if not mine.any():
                continue
            # (a ten-node tet on its corners, not read as a hexahedron)
            conn = solid_corners(np.asarray(kw.connectivity, dtype=np.int64)[mine])
            rows = np.searchsorted(nids, conn)
            # searchsorted lands on an insertion point for a node the corrected set
            # does not hold; the equality check is what tells the two apart
            rows = np.clip(rows, 0, len(nids) - 1)
            blocks.append(rows[(nids[rows] == conn).all(axis=1)])
        if not blocks:
            return None
        out = np.concatenate(blocks)
        return out if len(out) else None
