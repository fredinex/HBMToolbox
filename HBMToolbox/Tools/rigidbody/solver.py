"""Driving points of a rigid-body mechanism to goal coordinates.

:class:`RigidBodySolver` takes a :class:`~HBMToolbox.Tools.rigidbody.mechanism.Mechanism`
and finds the parameter vector (joint angles, plus six for the whole mechanism when the
root is free) that brings **reference points** closest to **goal points**. A point is
carried by one body -- its *owner* -- so it moves with that body's transform. The solver
works on numbers only: ``(n, 3)`` arrays, one owner label per point, one weight per
point. What those points are (nodes of a mesh, markers, landmarks) is the caller's
business.

How it solves
-------------
The unknowns are one angle per free joint degree of freedom, plus six for the whole
mechanism when the root is free. The residual is the miss at each point, and the
Jacobian is written down rather than differenced: a rotation of ``theta`` about the
axis ``u`` through the pivot ``c`` moves a point ``p`` at ``u x (p - c)``, so each column
costs a cross product, and a column is zero for every point that does not hang below
that joint.

Two things beyond the goals shape the answer, because a mechanism often has far more
angles than a handful of points can pin down:

* a **Kabsch pre-fit** (:func:`kabsch`) places the whole mechanism on the goals before
  any joint moves, so the six root parameters stay small corrections rather than
  having to express a large rotation as three Euler angles. It is left out when a
  ``start`` is given: the mechanism is then already placed;
* a **damping** term prefers the smallest articulation that meets the goals, so a
  chain does not curl to spare the end a degree. Smallest *from where the mechanism
  stands*, when ``anchor`` says so -- which is what a second solve continuing from a
  pose wants, since the pose it starts in is one somebody meant.

The stop angles bound the solve directly (they are the bounds of a trust-region least
squares), so a joint cannot sail past a limit the mechanism says it has.

What it does not do
-------------------
It is kinematics: no masses, no time, no contact. A posture it finds is a posture the
*mechanism* allows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mechanism import ROOT, Mechanism, Posture

#: How much the solve prefers small angles. An angle costs
#: ``damping * scale * (the angle in radians)`` -- an arc length, so it is comparable
#: with a miss whatever units the coordinates are in. Small: it breaks ties between
#: equally good postures, and moves the answer by ``damping**2`` times that arc, which
#: is far under any sane tolerance.
#:
#: It is not neutral between articulating and moving the whole mechanism, and it cannot
#: be: an angle is charged the arc it sweeps at the *model's* size, while the point
#: it actually has to move sits at the joint's own lever arm, which is shorter --
#: usually several times shorter. A root translation is charged only the distance it
#: travels. So when both would meet the goals exactly, and with a free root both
#: do, travelling is the cheaper answer and the solve takes it: build the mechanism with
#: ``free_root=False`` when it is meant to articulate rather than go and stand
#: somewhere else. Charging each angle at its own joint's reach instead would make the
#: two cost the same, which is a tie, not a preference -- the preference is the
#: caller's, and ``free_root`` is where it is stated.
DEFAULT_DAMPING = 1e-4

#: How close to a stop angle counts as sitting on it, in degrees.
LIMIT_TOL = 1e-6

#: How the trust-region step is solved (``scipy.optimize.least_squares``'s
#: ``tr_solver``). ``"exact"`` factorises the Jacobian with an SVD, which is the
#: textbook choice for a problem this small -- and on a many-core machine it is the
#: slowest part of the whole solve, because a threaded LAPACK spends far longer
#: starting threads for an 87x63 matrix than doing its arithmetic (measured: 8.7 ms
#: threaded against 0.4 ms on one thread). ``"lsmr"`` solves the step iteratively
#: instead, touches no LAPACK, and on the benchmark in ``benchmarks/positioning_profile.py``
#: takes the solve from 1.95 s to 0.69 s at equal accuracy. Pass ``tr_solver=`` to
#: choose per call.
DEFAULT_TR_SOLVER = "lsmr"


def kabsch(reference, goal, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """The rigid transform ``(R, t)`` best mapping ``reference`` onto ``goal``.

    The classical orthogonal Procrustes / Kabsch fit, weighted, with the reflection
    guarded so it stays a rotation; no scaling. Used to place the whole mechanism before
    any joint moves.
    """
    reference = np.asarray(reference, dtype=float)
    goal = np.asarray(goal, dtype=float)
    weight = np.ones(len(reference)) if weights is None else np.asarray(weights, dtype=float)
    w = weight / weight.sum()
    centre_a = (reference * w[:, None]).sum(axis=0)
    centre_b = (goal * w[:, None]).sum(axis=0)
    covariance = ((reference - centre_a) * w[:, None]).T @ (goal - centre_b)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    matrix = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return matrix, centre_b - matrix @ centre_a


@dataclass
class SolveResult:
    """What a :meth:`RigidBodySolver.solve` found.

    Attributes
    ----------
    q : ndarray
        The solved parameter vector (angles in degrees; with a free root, three
        translations and three rotations first).
    posture : ~HBMToolbox.Tools.rigidbody.mechanism.Posture
        The mechanism at ``q``.
    residuals : ndarray of shape (n,)
        How far each point ended up from its goal, in length units.
    angles : dict of int -> ndarray
        Body label -> its solved joint angles, in degrees (label 0 is the root: three
        translations then three rotations). Bodies without a dof are left out.
    at_limit : list of str
        The degrees of freedom sitting on a stop angle, e.g. ``"body 2 hinge (+90 deg)"``.
        Not a failure by itself, but the first thing to look at when a goal was missed.
    nfev : int
        Function evaluations the least squares took.
    success : bool
        The optimiser's own verdict (False when it ran out of iterations).
    message : str
        The optimiser's message.
    tol : float
        The residual under which a point counts as reached.
    """

    q: np.ndarray
    posture: Posture
    residuals: np.ndarray
    angles: dict[int, np.ndarray] = field(default_factory=dict)
    at_limit: list[str] = field(default_factory=list)
    nfev: int = 0
    success: bool = True
    message: str = ""
    tol: float = 1e-3

    @property
    def ok(self) -> bool:
        """True when every point reached its goal within :attr:`tol`."""
        return bool((self.residuals <= self.tol).all())

    @property
    def worst_residual(self) -> float:
        """The biggest miss, or 0.0 when there were no points."""
        return float(self.residuals.max()) if len(self.residuals) else 0.0


class RigidBodySolver:
    """Bounded least squares over a mechanism's parameters, on plain arrays.

    Parameters
    ----------
    mechanism : ~HBMToolbox.Tools.rigidbody.mechanism.Mechanism
        The bodies and hinges. The solve may set its root base (the Kabsch pre-fit).
    damping : float, optional
        How strongly the solve prefers small angles (see :data:`DEFAULT_DAMPING`).
    scale : float, optional
        The characteristic length the damping arc is measured at -- the size of the
        thing being moved. Default: the bounding-box diagonal of the reference points
        of each call (1.0 when they have no extent). Pass it when the points are only
        a sample of the mechanism.
    tol : float, optional
        How close a point must get to count as arrived (default 1e-3).
    max_iter : int, optional
        Cap on least-squares function evaluations (default 200). A mechanism with more
        freedom than its goals constrain goes on finding smaller improvements
        indefinitely, so this is usually what ends the solve, long after the goals
        were met.
    tr_solver : {'lsmr', 'exact'}, optional
        How each trust-region step is solved; see :data:`DEFAULT_TR_SOLVER`.
    limit_tol : float, optional
        How close to a stop counts as on it, in degrees.

    Examples
    --------
    >>> import numpy as np
    >>> from HBMToolbox.Tools.rigidbody import Joint, Mechanism, RigidBodySolver
    >>> arm = Mechanism([Joint.hinge(1, 2, [0, 0, 0], [0, 0, 1])], free_root=False)
    >>> result = RigidBodySolver(arm).solve([[1.0, 0.0, 0.0]], [2], [[0.0, 1.0, 0.0]])
    >>> result.ok, round(float(result.q[0]), 3)
    (True, 90.0)
    """

    def __init__(self, mechanism: Mechanism, *, damping: float = DEFAULT_DAMPING,
                 scale: float | None = None, tol: float = 1e-3, max_iter: int = 200,
                 tr_solver: str = DEFAULT_TR_SOLVER,
                 limit_tol: float = LIMIT_TOL) -> None:
        self.mechanism = mechanism
        self.damping = float(damping)
        self.scale = None if scale is None else float(scale)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.tr_solver = str(tr_solver)
        self.limit_tol = float(limit_tol)

    # -- inputs ---------------------------------------------------------------

    def _check(self, reference, owners, goal, weights):
        """The inputs as arrays, validated."""
        reference = np.asarray(reference, dtype=float).reshape(-1, 3)
        goal = np.asarray(goal, dtype=float).reshape(-1, 3)
        owners = np.asarray(owners, dtype=np.int64).reshape(-1)
        weight = (np.ones(len(reference)) if weights is None
                  else np.asarray(weights, dtype=float).reshape(-1))
        if not len(reference):
            raise ValueError("no points to drive")
        if not (len(goal) == len(owners) == len(weight) == len(reference)):
            raise ValueError(
                f"reference ({len(reference)}), owners ({len(owners)}), goal "
                f"({len(goal)}) and weights ({len(weight)}) must be the same length")
        known = set(self.mechanism.order) | {ROOT}
        unknown = sorted({int(v) for v in owners} - known)
        if unknown:
            raise ValueError(f"owner label(s) {unknown} are not bodies of the mechanism")
        if (owners == ROOT).any():
            raise ValueError(
                f"{int((owners == ROOT).sum())} point(s) are owned by no body; "
                "nothing rigid moves them")
        if not (weight > 0.0).any():
            # the Kabsch fit normalises by the total weight, and a residual scaled
            # to nothing says nothing: this is a solve with no goals in it
            raise ValueError("every weight is 0; there is nothing to solve for")
        return reference, owners, goal, weight

    def _scale(self, reference: np.ndarray) -> float:
        if self.scale is not None:
            return self.scale
        diagonal = float(np.linalg.norm(reference.max(axis=0) - reference.min(axis=0)))
        return diagonal if diagonal > 0.0 else 1.0

    def _damping_weights(self, scale: float) -> np.ndarray:
        """The damping factor of each parameter, in length units per unit parameter.

        A root translation is already a length; every other parameter is an angle in
        degrees, and costs the arc it sweeps at the given scale.
        """
        weights = np.full(self.mechanism.n_dof, self.damping * scale * np.deg2rad(1.0))
        for column, (label, index) in enumerate(self.mechanism.layout):
            if label == ROOT and index < 3:
                weights[column] = self.damping
        return weights

    def _anchor(self, anchor) -> np.ndarray:
        """The pose the damping is measured from -- ``anchor``, or the reference.

        Only the *offset* of the damping term, never its slope: the Jacobian block is
        the same either way, so anchoring costs the solve nothing.
        """
        if anchor is None:
            return self.mechanism.zeros()
        anchor = np.asarray(anchor, dtype=float).ravel()
        if len(anchor) != self.mechanism.n_dof:
            raise ValueError(
                f"anchor has {len(anchor)} parameter(s), and this mechanism has "
                f"{self.mechanism.n_dof}")
        return anchor

    # -- the least squares ----------------------------------------------------

    def residual_and_jacobian(self, reference, owners, goal, weights=None, *,
                              anchor=None):
        """The least-squares callables ``(residual(q), jacobian(q))`` (angles in degrees).

        The residual is the weighted miss of every point, then the damping rows
        ``damping * (q - anchor)``. Both are written against flat arrays rather than a
        loop over point-by-column pairs: the Jacobian is one gather, one cross product
        and three scatters per call, whatever the mechanism's size. On a body-sized tree
        the per-pair form spent most of the solve inside ``numpy.cross``'s own argument
        handling, for arithmetic that is nine multiplies.
        """
        rest, owner, goal, weight = self._check(reference, owners, goal, weights)
        mechanism = self.mechanism
        n_dof = mechanism.n_dof
        rows = 3 * len(rest)
        rest_zero = self._anchor(anchor)
        per_degree = np.deg2rad(1.0)
        damping = self._damping_weights(self._scale(rest))
        damping_block = np.diag(damping)

        # (parameter, point) pairs: every parameter that moves each point's body
        influence = mechanism.influence()
        pair_column = np.concatenate([influence[int(label)] for label in owner])
        pair_target = np.repeat(np.arange(len(owner)),
                                [len(influence[int(label)]) for label in owner])
        # a root translation moves a point by the axis itself, not by a rotation
        is_translation = np.zeros(n_dof, dtype=bool)
        for column, (label, index) in enumerate(mechanism.layout):
            is_translation[column] = label == ROOT and index < 3
        turning = ~is_translation[pair_column]

        rot_column, rot_target = pair_column[turning], pair_target[turning]
        lin_column, lin_target = pair_column[~turning], pair_target[~turning]
        rot_rows = 3 * rot_target
        lin_rows = 3 * lin_target
        rot_weight = weight[rot_target] * per_degree
        lin_weight = weight[lin_target]

        labels = np.unique(owner)
        masks = [(int(label), owner == label) for label in labels]
        state: dict[str, object] = {"q": None, "posture": None, "moved": None}

        def evaluate(q):
            """Cache the forward pass: the solver asks for f and J at the same q."""
            q = np.asarray(q, dtype=float)
            if state["q"] is None or not np.array_equal(q, state["q"]):
                posture = mechanism.forward(q)
                moved = np.empty_like(rest)
                for label, mask in masks:
                    moved[mask] = posture.move(label, rest[mask])
                state.update(q=q.copy(), posture=posture, moved=moved)
            return state["posture"], state["moved"]

        def residual(q):
            _, moved = evaluate(q)
            miss = ((moved - goal) * weight[:, None]).ravel()
            return np.concatenate([miss, damping * (np.asarray(q) - rest_zero)])

        def jacobian(q):
            posture, moved = evaluate(q)
            matrix = np.zeros((rows + n_dof, n_dof))

            if len(rot_column):
                axis = posture.axis[rot_column]
                arm = moved[rot_target] - posture.pivot[rot_column]
                # the cross product written out: numpy.cross spends more time
                # normalising its arguments than doing these nine multiplies
                cross = np.empty_like(arm)
                cross[:, 0] = axis[:, 1] * arm[:, 2] - axis[:, 2] * arm[:, 1]
                cross[:, 1] = axis[:, 2] * arm[:, 0] - axis[:, 0] * arm[:, 2]
                cross[:, 2] = axis[:, 0] * arm[:, 1] - axis[:, 1] * arm[:, 0]
                cross *= rot_weight[:, None]
                for k in range(3):
                    matrix[rot_rows + k, rot_column] = cross[:, k]

            if len(lin_column):
                axis = posture.axis[lin_column] * lin_weight[:, None]
                for k in range(3):
                    matrix[lin_rows + k, lin_column] = axis[:, k]

            matrix[rows:, :] = damping_block
            return matrix

        return residual, jacobian

    @staticmethod
    def _trust_shift(start, low, high, residual, jacobian) -> np.ndarray:
        """The shift ``least_squares`` is run in (``y = q - shift``) so that its first
        trust radius is not vanishingly small.

        scipy's bounded trf (1.18, ``trf_bounds``) starts with the radius
        ``norm(x0 / sqrt(v))`` -- ``v`` the Coleman-Li distances to the bound the
        gradient points at -- and falls back to 1 only when that is exactly 0; and it
        first nudges a start lying on a bound 1e-10 inside. The reference pose with a
        stop at exactly 0 therefore got a radius of about 1e-10, took one 1e-10 step
        and stopped on ``ftol``, reporting convergence with the target untouched.
        trf is otherwise translation invariant (``v`` measures distances to the
        bounds), so moving the origin changes nothing but that radius: a radius
        between 0 and 1 is raised to exactly 1, which is what a start at the origin
        has always had. A larger one -- a drag carrying on from a pose -- is kept.
        """
        x = np.array(start, dtype=float)                   # scipy's nudge off a bound
        on = np.isfinite(low) & (x - low <= 1e-10 * np.maximum(1.0, np.abs(low)))
        x[on] = low[on] + 1e-10 * np.maximum(1.0, np.abs(low[on]))
        on = np.isfinite(high) & (high - x <= 1e-10 * np.maximum(1.0, np.abs(high)))
        x[on] = high[on] - 1e-10 * np.maximum(1.0, np.abs(high[on]))
        # Settled without the gradient where possible: it costs a forward pass and
        # a Jacobian, a third of a drag frame's budget. A start of zeros has radius
        # 0 (scipy's fallback of 1); and v is never more than the farther bound (or
        # 1), so a radius of 1 at those distances is 1 at any.
        if not x.any():
            return np.zeros_like(x)
        farthest = np.fmax(np.where(np.isfinite(high), high - x, 1.0),
                           np.where(np.isfinite(low), x - low, 1.0))
        if np.linalg.norm(x / np.sqrt(np.fmax(farthest, 1.0))) >= 1.0:
            return np.zeros_like(x)
        g = jacobian(x).T @ residual(x)
        v = np.ones_like(x)
        rising = (g < 0) & np.isfinite(high)            # the step goes up
        v[rising] = high[rising] - x[rising]
        falling = (g > 0) & np.isfinite(low)
        v[falling] = x[falling] - low[falling]
        radius = float(np.linalg.norm(x / np.sqrt(v)))
        if radius == 0.0 or radius >= 1.0:
            return np.zeros_like(x)
        return x - np.sqrt(v) / np.sqrt(len(x))     # x - shift: radius exactly 1

    def solve(self, reference, owners, goal, weights=None, *, start=None,
              anchor=None) -> SolveResult:
        """Find the posture that brings ``reference`` points to ``goal``.

        Parameters
        ----------
        reference : array-like of shape (n, 3)
            Where the points sit in the mechanism's reference position.
        owners : array-like of shape (n,)
            The label of the body that carries each point.
        goal : array-like of shape (n, 3)
            Where each should end up.
        weights : array-like of shape (n,), optional
            Each point's weight in the least squares (default 1).
        start : array-like, optional
            The parameter vector to start from. It changes what the solve *is*: given
            one, this continues from that pose rather than searching for the best one
            from scratch, and the whole-mechanism pre-fit is left out because the
            mechanism is already placed. That is what an interactive drag wants -- a
            few iterations per frame, each carrying on from the last.
        anchor : array-like, optional
            The pose the damping measures the answer against (default: the reference
            position, every parameter zero). ``start`` says where the solve *starts*,
            not what it prefers: set ``anchor`` as well -- usually to the same
            vector -- to keep the pose already reached.

        Raises
        ------
        ValueError
            If there are no points, a point's owner is not a body of the mechanism,
            or the mechanism offers no free degree of freedom to solve for.
        """
        from scipy.optimize import least_squares  # [tools] extra, lazy

        rest, owner, goal, weight = self._check(reference, owners, goal, weights)
        mechanism = self.mechanism
        if mechanism.n_dof == 0:
            raise ValueError(
                "this mechanism has no free degree of freedom: every hinge is locked "
                "and the root is pinned; there is nothing to solve for"
                + (f" (locked bodies: "
                   f"{', '.join(str(v) for v in sorted(mechanism.locked))})"
                   if mechanism.locked else ""))

        if start is None and mechanism.free_root and len(rest) >= 3:
            mechanism.set_root_base(*kabsch(rest, goal, weight))

        residual, jacobian = self.residual_and_jacobian(rest, owner, goal, weight,
                                                        anchor=anchor)
        low, high = mechanism.bounds()
        start = np.clip(mechanism.zeros() if start is None
                        else np.asarray(start, dtype=float), low, high)
        # With one unknown the iterative step's 2-d subspace collapses to a single
        # column and scipy indexes the second one anyway (trf.py's
        # solve_trust_region_2d, an IndexError). One parameter is also the case
        # where the factorisation this avoids costs nothing, so take it.
        tr_solver = self.tr_solver if mechanism.n_dof > 1 else "exact"
        shift = self._trust_shift(start, low, high, residual, jacobian)
        found = least_squares(lambda y: residual(y + shift), start - shift,
                              jac=lambda y: jacobian(y + shift),
                              bounds=(low - shift, high - shift),
                              method="trf", tr_solver=tr_solver,
                              max_nfev=self.max_iter)
        found.x = np.clip(found.x + shift, low, high)

        posture = mechanism.forward(found.x)
        result = SolveResult(q=found.x, posture=posture,
                             residuals=np.empty(len(rest)), nfev=int(found.nfev),
                             success=bool(found.success), message=str(found.message),
                             tol=self.tol)
        for i in range(len(rest)):
            moved = posture.move(int(owner[i]), rest[i])
            result.residuals[i] = float(np.linalg.norm(moved - goal[i]))

        for label, angles in posture.angles.items():
            if len(angles):
                result.angles[label] = np.asarray(angles, dtype=float)

        names = mechanism.dof_names
        for i, value in enumerate(found.x):
            for bound in (low[i], high[i]):
                if np.isfinite(bound) and abs(value - bound) <= self.limit_tol:
                    result.at_limit.append(f"{names[i]} ({bound:+g} deg)")
                    break                       # a dof pinned both ways is one entry
        return result
