"""HBMToolbox.Tools.rigidbody -- a general rigid-body solver, on numbers only.

A tree of rigid bodies joined by hinges, and a least-squares solve that articulates it
until chosen points reach chosen goals. Nothing here knows a deck, a keyword or a node
id: the package imports neither :mod:`HBMToolbox.DynaParser` nor
:mod:`HBMToolbox.Tools.positioning`. Re-posing a model along its PRIMER tree
(:class:`~HBMToolbox.Tools.positioning.solve.TreePositioner`) is one application of it;
a robot arm, a landmark fit or a test fixture built by hand are others.

:class:`~HBMToolbox.Tools.rigidbody.mechanism.Mechanism`
    The hinges (:class:`~HBMToolbox.Tools.rigidbody.mechanism.Joint`) and the
    tree, as one parameter vector (an angle per free degree of
    freedom, plus six for the whole mechanism); :meth:`Mechanism.forward` turns a
    vector into a :class:`~HBMToolbox.Tools.rigidbody.mechanism.Posture`, a rigid
    transform per body. A mechanism takes a few lines to build by hand.

:class:`~HBMToolbox.Tools.rigidbody.solver.RigidBodySolver`
    Reference points, the body that carries each, and goal points in; a
    :class:`~HBMToolbox.Tools.rigidbody.solver.SolveResult` out -- the parameters,
    the posture, each point's miss and the angles resting on a stop. Analytic
    Jacobian, a Kabsch pre-fit, a damping that prefers the smallest articulation,
    stop angles as bounds.

:func:`~HBMToolbox.Tools.rigidbody.apply.transform_by_owner`
    Moves an ``(n, 3)`` array with a posture, each row by its owner's transform.

Angles are degrees, label ``0`` is the whole mechanism, and the mechanism as built is
the reference position. A two-link planar arm::

    >>> from HBMToolbox.Tools.rigidbody import Joint, Mechanism, RigidBodySolver
    >>> arm = Mechanism([Joint.hinge(1, 2, [0, 0, 0], [0, 0, 1]),
    ...                  Joint.hinge(2, 3, [1, 0, 0], [0, 0, 1])], free_root=False)
    >>> result = RigidBodySolver(arm).solve([[2.0, 0.0, 0.0]], [3], [[1.0, 1.0, 0.0]])
    >>> result.ok
    True
"""

from __future__ import annotations

from .apply import transform_by_owner
from .mechanism import FREE_ANGLE, ROOT, Joint, Mechanism, Note, Posture
from .solver import (
    DEFAULT_DAMPING,
    DEFAULT_TR_SOLVER,
    RigidBodySolver,
    SolveResult,
    kabsch,
)

__all__ = ["Joint", "Mechanism", "Posture", "Note", "RigidBodySolver", "SolveResult",
           "kabsch", "transform_by_owner", "FREE_ANGLE", "ROOT", "DEFAULT_DAMPING",
           "DEFAULT_TR_SOLVER"]
