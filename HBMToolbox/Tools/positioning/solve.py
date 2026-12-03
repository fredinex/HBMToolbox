"""Driving reference nodes to target coordinates by articulating the PRIMER tree.

:class:`TreePositioner` is the front of the package: give it a model with a PRIMER
tree and a handful of ``node -> target coordinate`` pairs, and it finds the joint
angles that bring those nodes closest to their targets, then moves the mesh.

It is an application of the general rigid-body solver
(:class:`~HBMToolbox.Tools.rigidbody.solver.RigidBodySolver`, which knows no deck;
that module says *how it solves*: the analytic Jacobian, the Kabsch pre-fit, the
damping and the stop angles as bounds). What this module adds is the mapping:

* the **mechanism** is the tree's
  :class:`~HBMToolbox.Tools.positioning.kinematics.Kinematics`;
* a **target** is a node id and a coordinate; the point's rest position is read from
  the deck as it stands now, and its owner is the assembly that carries the node
  (:meth:`~HBMToolbox.Tools.positioning.tree.AssemblyTree.owner_of`) -- a node no
  assembly carries is refused;
* the damping's **scale** is the bounding-box diagonal of the nodes the assemblies
  carry (:meth:`TreePositioner.model_scale`);
* the solved posture **moves the mesh**: the assemblies rigidly, everything else by
  a kriging blend (:mod:`HBMToolbox.Tools.positioning.apply`).

What it does not do
-------------------
It is kinematics: no masses, no time, no contact. A posture it finds is a posture the
*tree* allows, which is not the same as one the *flesh* allows -- run the mesh checks
(:class:`~HBMToolbox.Tools.quality.MeshQuality`,
:class:`~HBMToolbox.Tools.penetration.PenetrationChecker`) on the result, which is
what :class:`PositioningReport` says about itself when it is asked for a summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..report import CheckReport, Skip
from ..rigidbody.solver import (
    DEFAULT_DAMPING,
    DEFAULT_TR_SOLVER,
    LIMIT_TOL,
    RigidBodySolver,
    SolveResult,
)
from .apply import move
from .kinematics import Kinematics, Posture
from .tree import AssemblyTree

__all__ = ["TreePositioner", "PositioningReport", "Target", "DEFAULT_DAMPING",
           "DEFAULT_TR_SOLVER", "LIMIT_TOL"]

@dataclass(frozen=True)
class Target:
    """One reference node and where it should end up.

    Attributes
    ----------
    node : int
        The ``*NODE`` id -- any node of the model, not only a tree positioning point.
    xyz : ndarray of shape (3,)
        Where it should be, in model coordinates.
    weight : float
        Its weight in the least-squares fit, relative to the other targets.
    """

    node: int
    xyz: np.ndarray
    weight: float = 1.0

    def __str__(self) -> str:
        return f"node {self.node}"


@dataclass
class PositioningReport(CheckReport):
    """What the solve achieved, and what it could not account for.

    The two questions are kept apart, as everywhere else in
    :mod:`HBMToolbox.Tools`: :attr:`ok` says every reference node reached its target,
    :attr:`~HBMToolbox.Tools.report.CheckReport.complete` says nothing was left out of
    the model that moved. A posture can be perfect and the model still torn, which is
    why the second answer exists.

    Attributes
    ----------
    residuals : dict of int -> float
        Reference node -> how far it ended up from its target, in model units.
    angles : dict of int -> ndarray
        Assembly label -> its solved joint angles, in degrees (label 0 is the root:
        three translations then three rotations).
    at_limit : list of str
        The degrees of freedom sitting on a stop angle. Not a failure by itself --
        a joint may rest against its limit with every target met -- but it is the
        first thing to look at when a target was missed.
    iterations : int
        Least-squares iterations (function evaluations) the solve took.
    tol : float
        The residual under which a target counts as reached.
    moved : int
        How many nodes the rigid pass moved (0 before the posture was applied).
    blended : int
        How many nodes the kriging blend carried (0 when the blend was off).
    quality : ~HBMToolbox.Tools.quality.QualityReport or None
        The mesh check of the moved model, when ``check_quality`` was on.
    """

    residuals: dict[int, float] = field(default_factory=dict)
    angles: dict[int, np.ndarray] = field(default_factory=dict)
    at_limit: list[str] = field(default_factory=list)
    iterations: int = 0
    tol: float = 1e-3
    moved: int = 0
    blended: int = 0
    quality: object | None = None

    @property
    def ok(self) -> bool:
        """True when every reference node reached its target within :attr:`tol`."""
        return all(miss <= self.tol for miss in self.residuals.values())

    @property
    def worst_residual(self) -> float:
        """The biggest miss, or 0.0 when there were no targets."""
        return max(self.residuals.values(), default=0.0)

    def worst(self, n: int = 10) -> list[tuple[int, float]]:
        """The ``n`` reference nodes that ended up furthest from their target."""
        ranked = sorted(self.residuals.items(), key=lambda item: -item[1])
        return ranked[:n]

    def summary(self) -> str:
        """One line stating both answers, plus the worst miss and any bound reached."""
        verdict = "OK" if self.ok else "MISSED"
        carried = f"{self.moved} node(s) moved"
        if self.blended:
            carried += f" + {self.blended} blended"
        line = (f"positioning: {len(self.residuals)} target(s), worst miss "
                f"{self.worst_residual:.4g} (tol {self.tol:g}), {carried} -- {verdict}")
        if self.at_limit:
            line += f"; {len(self.at_limit)} dof(s) at a stop angle"
        if self.quality is not None and not self.quality.ok:
            line += "; the moved mesh has quality findings"
        coverage = self.coverage()
        return f"{line} [{coverage}]" if coverage else line

    def warn(self, log=print) -> bool:
        """Log the summary, the worst misses and the bounds reached. Returns :attr:`ok`."""
        log(self.summary())
        for node, miss in self.worst():
            if miss > self.tol:
                log(f"  node {node}: {miss:.4g} from its target")
        for name in self.at_limit:
            log(f"  {name} is at its stop angle")
        if self.quality is not None:
            log(f"  {self.quality.summary()}")
        return self.ok


class TreePositioner:
    """Re-pose a model by articulating its PRIMER tree onto reference-node targets.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to position, in place. It must carry a PRIMER tree.
    dummy : int, optional
        Which ``*DUMMY_START`` frame; required only when the deck holds several.
    free_root : bool, optional
        Let the whole dummy translate and rotate as well as articulate (default
        True). Pin it when the model must stay where it is -- a seated occupant
        whose H-point is fixed. An assembly marked locked in the tree file pins it
        anyway: the six move every assembly there is, so they cannot be had at the
        same time as a body that must not move
        (:attr:`~HBMToolbox.Tools.positioning.kinematics.Kinematics.locked`).
    limits : {'soft', 'true', 'none'}, optional
        Which stop angles bound the joints; see
        :class:`~HBMToolbox.Tools.positioning.kinematics.Kinematics`.
    tol : float, optional
        How close a reference node must get to count as arrived, in model length
        units (default 1e-3).
    damping : float, optional
        How strongly the solve prefers small angles (see
        :data:`~HBMToolbox.Tools.rigidbody.solver.DEFAULT_DAMPING`).
        What counts as small is measured from the reference pose unless
        :attr:`anchor` says otherwise.
    max_iter : int, optional
        Cap on least-squares iterations (default 200). A tree with more freedom
        than its targets constrain goes on finding smaller improvements
        indefinitely, so this is usually what ends the solve -- and it ends it
        long after the targets were met. Raise it only when a target is missed.
    tr_solver : {'lsmr', 'exact'}, optional
        How each trust-region step is solved; see
        :data:`~HBMToolbox.Tools.rigidbody.solver.DEFAULT_TR_SOLVER` for why
        the iterative one is the default.
    blend : bool, optional
        Carry the nodes no assembly owns along by dual kriging when the posture is
        applied (default True). Without it they stay where they were, and the mesh
        tears open at every hinge -- see
        :func:`~HBMToolbox.Tools.positioning.apply.blend_unowned`.
    sample : int, optional
        Control points per assembly for that blend (default 200).
    decimate : float, optional
        Thin the blend's control set to this tolerance (0, the default, keeps it).
    distance : {'euclidean', 'edge_graph'}, optional
        The distance the blend's kriging kernel measures with: the straight line
        (default), or ``edge_graph`` -- the shortest path *through the mesh*, so the
        field follows the material instead of jumping a gap. Much slower; see
        :class:`~HBMToolbox.Tools.positioning.apply.UnownedBlend`.
    distance_parts : sequence of int, optional
        The parts whose elements make that graph (default: all of them).
    check_quality : bool, optional
        Run :class:`~HBMToolbox.Tools.quality.MeshQuality` over the moved model and
        put the answer on the report. Off by default: it is a second pass over the
        whole mesh, and it is the caller's decision whether a posture is worth it.
    verbose : bool, optional
        Print the summary as the solve finishes.

    Examples
    --------
    >>> import numpy as np
    >>> from HBMToolbox import DynaParser
    >>> from HBMToolbox.Tools import TreePositioner
    >>> deck = DynaParser.read_string(
    ...     "*KEYWORD\\n*NODE\\n"
    ...     "       1             0.0             0.0             0.0\\n"
    ...     "       2             1.0             0.0             0.0\\n"
    ...     "       3             2.0             0.0             0.0\\n"
    ...     "*ELEMENT_BEAM\\n       1       1       1       2\\n"
    ...     "       2       2       2       3\\n"
    ...     "*PART\\nlower\\n         1         1         1\\n"
    ...     "*PART\\nupper\\n         2         1         1\\n*END\\n"
    ...     "*DUMMY_START\\n         1Demo\\n"
    ...     "*ASSEMBLY\\n         1Lower\\n         0         1         1\\n"
    ...     "         1\\n         2         0         2         3\\n"
    ...     "*ASSEMBLY\\n         2Upper\\n         0         1\\n         2\\n"
    ...     "*DUMMY_END\\n")
    >>> pos = TreePositioner(deck, free_root=False)
    >>> _ = pos.add_target(3, [1.0, 1.0, 0.0])       # swing the upper beam up
    >>> report = pos.run()
    >>> report.ok, round(float(report.angles[2][0]), 3)
    (True, 90.0)
    >>> deck.geometry.coordinates_of([3])[0].round(6).tolist()
    [1.0, 1.0, 0.0]
    """

    def __init__(self, deck, *, dummy: int | None = None, free_root: bool = True,
                 limits: str = "soft", tol: float = 1e-3,
                 damping: float = DEFAULT_DAMPING, max_iter: int = 200,
                 tr_solver: str = DEFAULT_TR_SOLVER,
                 blend: bool = True, sample: int = 200, decimate: float = 0.0,
                 distance: str = "euclidean", distance_parts=None,
                 check_quality: bool = False, verbose: bool = False) -> None:
        self.deck = deck
        self.tree = AssemblyTree(deck, dummy=dummy)
        self.kinematics = Kinematics(self.tree, free_root=free_root, limits=limits)
        # The reference configuration: the model as it is *now*. The kinematics
        # has already read its pivots and axes from it, so the reference nodes
        # must be read from the same state -- and a caller that applies a posture
        # and solves again (an interactive drag does, many times a second) would
        # otherwise be measured against the pose it just made, compounding it.
        # Sorted, because every lookup into it is a searchsorted: the deck hands
        # its table back in *NODE card order, and a model whose nodes are split
        # over several cards -- any deck with *INCLUDE -- is then not in id order
        # at all. Unsorted, a binary search silently reports the reference nodes
        # as absent, or hands back a neighbour's coordinates.
        ids, xyz = deck.geometry.node_coordinate_table()
        order = np.argsort(ids, kind="stable")
        self._rest_ids, self._rest_xyz = ids[order], xyz[order]
        self._scale: float | None = None          # see model_scale()
        self.tol = float(tol)
        self.damping = float(damping)
        self.max_iter = int(max_iter)
        self.tr_solver = str(tr_solver)
        self.blend = bool(blend)
        self.sample = int(sample)
        self.decimate = float(decimate)
        self.distance = str(distance)
        self.distance_parts = distance_parts
        self.check_quality = bool(check_quality)
        self.verbose = bool(verbose)

        self.targets: list[Target] = []
        #: The pose the damping measures the answer against, or ``None`` for the
        #: reference one (every parameter zero). It says which posture counts as
        #: "the smallest articulation" when the targets leave the tree freedom to
        #: spare, and that is not always the model as it was built: a session of
        #: drags is a sequence of solves, and each one after the first should
        #: prefer *the pose already reached* -- otherwise the joints nothing is
        #: pulling on are quietly unbent, and the body posed a moment ago springs
        #: back while another is worked on. Set it to :attr:`q` before continuing
        #: from a pose; leave it alone for a posture solved from the reference.
        self.anchor: np.ndarray | None = None
        #: The solved posture (``None`` until :meth:`solve` has run).
        self.posture: Posture | None = None
        #: The solved parameter vector (``None`` until :meth:`solve` has run).
        self.q: np.ndarray | None = None

    # -- targets --------------------------------------------------------------

    def add_target(self, node: int, xyz, *, weight: float = 1.0) -> TreePositioner:
        """Drive ``node`` to ``xyz``. Repeatable; returns ``self`` so calls chain."""
        point = np.asarray(xyz, dtype=float).reshape(3)
        self.targets.append(Target(int(node), point, float(weight)))
        return self

    def targets_from_deck(self, other, nodes, *, weight: float = 1.0) -> TreePositioner:
        """Take the targets from ``other``'s coordinates for ``nodes``.

        The usual way to give a posture: another deck holding the same node ids,
        already posed -- a scan, a previous run, a hand-edited landmark file.

        Raises
        ------
        KeyError
            If ``other`` does not define one of ``nodes``.
        """
        ids = [int(n) for n in nodes]
        xyz = other.geometry.coordinates_of(ids)
        for node, point in zip(ids, xyz, strict=True):
            self.add_target(node, point, weight=weight)
        return self

    # -- the solve ------------------------------------------------------------

    def _resolve_targets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(rest positions, target positions, weights, owning assembly)`` per target.

        Raises
        ------
        ValueError
            If there are no targets, or if a reference node is one no assembly of the
            tree carries -- there is then no rigid body to move it with, and silently
            leaving it behind would be the worst answer available.
        """
        if not self.targets:
            raise ValueError("no targets; call add_target / targets_from_deck first")
        ids = np.array([t.node for t in self.targets], dtype=np.int64)
        rest, found = self._reference(ids)
        if not found.all():
            raise KeyError(f"reference node(s) {ids[~found].tolist()} are not in the deck")
        owner = self.tree.owner_of(ids)
        if (owner == 0).any():
            raise ValueError(
                f"reference node(s) {ids[owner == 0].tolist()} are carried by no "
                "assembly of this tree; nothing rigid moves them")
        goal = np.array([t.xyz for t in self.targets], dtype=float)
        weight = np.array([t.weight for t in self.targets], dtype=float)
        if not (weight > 0.0).any():
            # the Kabsch fit normalises by the total weight, and a residual scaled
            # to nothing says nothing: this is a solve with no targets in it
            raise ValueError("every target has weight 0; there is nothing to solve for")
        return rest, goal, weight, owner

    def _reference(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where ``ids`` sat in the reference configuration, and which were found."""
        xyz = np.zeros((len(ids), 3))
        if not len(self._rest_ids) or not len(ids):
            # A deck with a tree but no nodes: nothing is found, and indexing an
            # empty table to say so would raise before the answer got out.
            return xyz, np.zeros(len(ids), dtype=bool)
        row = np.clip(np.searchsorted(self._rest_ids, ids), 0, len(self._rest_ids) - 1)
        found = self._rest_ids[row] == ids
        xyz[found] = self._rest_xyz[row[found]]
        return xyz, found

    def model_scale(self) -> float:
        """A characteristic length of the articulated model: its bounding-box diagonal.

        The damping term is an *arc* -- an angle times a length -- so it needs one, and
        the size of the thing being positioned is the honest choice: it makes the
        solve behave the same whether the model is in mm or in m. Falls back to 1.0
        for a model with no extent.

        Taken from the reference configuration and kept: it is a property of the
        model, not of the pose, so a solve that re-reads it is both slower (a pass
        over every owned node -- 16 ms of a 47 ms solve) and less stable, since a
        posed model has a different box than the one the damping was tuned against.
        """
        if self._scale is None:
            self._scale = 1.0
            owned = self.tree.owned_nodes()
            if len(owned):
                xyz, found = self._reference(owned)
                if found.any():
                    xyz = xyz[found]
                    diagonal = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
                    self._scale = diagonal if diagonal > 0.0 else 1.0
        return self._scale

    def _solver(self) -> RigidBodySolver:
        """The numeric solver, with the settings as they stand now."""
        return RigidBodySolver(self.kinematics, damping=self.damping,
                               scale=self.model_scale(), tol=self.tol,
                               max_iter=self.max_iter, tr_solver=self.tr_solver)

    def _residual_and_jacobian(self, rest, goal, weight, owner):
        """The least-squares callables over the parameter vector (angles in degrees).

        See :meth:`~HBMToolbox.Tools.rigidbody.solver.RigidBodySolver.residual_and_jacobian`.
        """
        return self._solver().residual_and_jacobian(rest, owner, goal, weight,
                                                    anchor=self.anchor)

    def solve(self, *, start=None) -> PositioningReport:
        """Find the posture that brings the reference nodes to their targets.

        Moves nothing: the answer is :attr:`posture`, and :meth:`apply` puts the mesh
        into it. Returns the :class:`PositioningReport`.

        ``start`` is the angle vector to start from, and it changes what the solve
        *is*: given one, this continues from that pose rather than searching for
        the best one from scratch, and the whole-dummy pre-fit is left out because
        the dummy is already placed. That is what an interactive drag wants -- a
        few iterations per frame, each carrying on from the last -- and it is why
        a drag does not flip a redundant limb inside out between two frames.

        It says where the solve *starts*, not what it prefers: the damping still
        measures from the reference pose, so whatever freedom the targets leave
        over is handed back to the model as it was built. Set :attr:`anchor` as
        well -- usually to the same vector -- to keep the pose already reached.

        Raises
        ------
        ValueError
            If there are no targets, if a reference node is carried by no assembly,
            or if the tree offers no free degree of freedom to solve for.
        """
        rest, goal, weight, owner = self._resolve_targets()
        result = self._solver().solve(rest, owner, goal, weight, start=start,
                                      anchor=self.anchor)
        self.q = result.q
        self.posture = result.posture
        report = self._report(result)
        if self.verbose:
            report.warn()
        return report

    def _report(self, result: SolveResult) -> PositioningReport:
        """Turn the solver's answer into the report (misses, angles, bounds, coverage)."""
        report = PositioningReport(tol=self.tol, iterations=int(result.nfev))
        for target, miss in zip(self.targets, result.residuals, strict=True):
            report.residuals[target.node] = float(miss)
        report.angles.update(result.angles)
        report.at_limit.extend(result.at_limit)

        report.skipped.extend(self.tree.skips())
        report.skipped.extend(self.kinematics.skipped)
        # Running out of iterations only matters if the targets were missed with
        # them: an under-determined tree keeps finding smaller improvements long
        # after every reference node has arrived, so the cap is the normal way a
        # good solve ends, not a caveat worth raising.
        if not result.success and not report.ok:
            report.skipped.append(
                Skip("the solve", f"stopped early: {result.message}"))
        return report

    # -- applying it ----------------------------------------------------------

    def apply(self, report: PositioningReport | None = None) -> tuple[int, int]:
        """Move the mesh into the solved posture.

        The assemblies move rigidly; unless ``blend`` was turned off, everything else
        follows by dual kriging. Returns ``(nodes moved rigidly, nodes blended)``, and
        fills those counts (and the quality check, when asked for) into ``report``.

        Raises
        ------
        RuntimeError
            If :meth:`solve` has not run.
        """
        if self.posture is None:
            raise RuntimeError("nothing to apply; call solve() first")
        moved, blended = move(self.deck, self.tree, self.posture, blend=self.blend,
                              sample=self.sample, decimate=self.decimate,
                              distance=self.distance,
                              distance_parts=self.distance_parts,
                              verbose=self.verbose)
        if report is not None:
            report.moved, report.blended = moved, blended
            if blended:                       # they are no longer left behind
                report.skipped = [s for s in report.skipped
                                  if s.why != "carried by no assembly"]
            if self.check_quality:
                from ..quality import MeshQuality

                report.quality = MeshQuality(self.deck).run()
        return moved, blended

    def run(self) -> PositioningReport:
        """:meth:`solve`, then :meth:`apply`. Returns the report."""
        report = self.solve()
        self.apply(report)
        if self.verbose:
            print(report.summary())
        return report

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"TreePositioner({len(self.tree)} assemblies, "
                f"{self.kinematics.n_dof} dofs, {len(self.targets)} target(s))")
