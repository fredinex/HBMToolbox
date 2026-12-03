"""A tree of rigid bodies joined by hinges, and the posture a set of angles makes.

This is the kinematic half of the rigid-body solver
(:class:`~HBMToolbox.Tools.rigidbody.solver.RigidBodySolver` is the other). It knows
nothing about decks, keywords or nodes: bodies are integer labels, a hinge is a
:class:`Joint`, and everything is numbers.

A :class:`Joint` is where a **child** body turns relative to its **parent**: the
pivot, one unit axis per free degree of freedom, and the bounds on each angle.
:class:`Mechanism` collects the joints of a tree of bodies into one parameter vector
-- one angle per free degree of freedom, plus an optional six for the whole mechanism
(three translations, then three rotations about :attr:`Mechanism.centre`) -- and
:meth:`Mechanism.forward` walks the tree to turn that vector into a
:class:`Posture`: a rigid transform per body.

Conventions
-----------
* The mechanism as built is the **reference position**: every body's transform is the
  identity at ``q = 0``, and pivots and axes are given in those reference
  coordinates.
* A multi-axis joint applies its angles in the order of its axes, each about the
  axis as the angles before it have turned it -- intrinsic Euler angles,
  ``R = R(a1, q1) R(a2, q2) R(a3, q3)``.
* Angles are in **degrees**, lengths in whatever unit the coordinates are in.
* Label ``0`` is reserved for "the whole mechanism" (the root six); bodies are any
  other integer.

A mechanism is easy to build by hand. A planar arm of two links, hinged about Z::

    >>> import numpy as np
    >>> from HBMToolbox.Tools.rigidbody import Joint, Mechanism
    >>> arm = Mechanism(
    ...     [Joint.hinge(1, 2, pivot=[0, 0, 0], axis=[0, 0, 1]),
    ...      Joint.hinge(2, 3, pivot=[1, 0, 0], axis=[0, 0, 1])],
    ...     free_root=False)
    >>> arm.n_dof, arm.dof_names
    (2, ['body 2 hinge', 'body 3 hinge'])
    >>> tip = arm.forward([90.0, 0.0]).move(3, [[2.0, 0.0, 0.0]])
    >>> tip.round(6).tolist()
    [[0.0, 2.0, 0.0]]
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

#: The label of the "whole mechanism" body: the six root parameters.
ROOT = 0

#: The widest an angle may be when nothing constrains it, in degrees.
FREE_ANGLE = 180.0


def rotation_matrix(axis, angle: float) -> np.ndarray:
    """Rodrigues' rotation of ``angle`` radians about ``axis`` (any length but zero)."""
    unit = np.asarray(axis, dtype=float)
    unit = unit / np.linalg.norm(unit)
    return _rotation_into(unit, angle, np.empty((3, 3)))


def _rotation_into(axis, angle: float, out: np.ndarray) -> np.ndarray:
    """Rodrigues' rotation of ``angle`` radians about a **unit** ``axis``, into ``out``.

    :func:`rotation_matrix` does the same thing. This one skips the two things that
    make that version general -- it does not normalise the axis (every axis here is a
    unit vector by construction) and it writes into a matrix the caller already
    holds instead of building one. A forward pass over a body builds one of these per
    degree of freedom, several dozen per call and several hundred thousand over a
    solve, and at that rate the difference is most of the pass: 4.8 us against
    1.9 us each, measured.
    """
    x, y, z = axis[0], axis[1], axis[2]
    c, s = np.cos(angle), np.sin(angle)
    cc = 1.0 - c
    out[0, 0] = c + x * x * cc
    out[0, 1] = x * y * cc - z * s
    out[0, 2] = x * z * cc + y * s
    out[1, 0] = y * x * cc + z * s
    out[1, 1] = c + y * y * cc
    out[1, 2] = y * z * cc - x * s
    out[2, 0] = z * x * cc - y * s
    out[2, 1] = z * y * cc + x * s
    out[2, 2] = c + z * z * cc
    return out


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """The axis times the angle (radians) of a rotation matrix -- its logarithm.

    Meant for the small rotations :meth:`Joint._fit` asks about: near half a turn
    the axis it reads from the skew part is no longer reliable.
    """
    cosine = np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cosine))
    skew = np.array([matrix[2, 1] - matrix[1, 2],
                     matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]])
    if angle < 1e-9:
        return skew / 2.0
    return skew * (angle / (2.0 * np.sin(angle)))


@dataclass(frozen=True)
class Note:
    """Something a :class:`Mechanism` could not honour, in a few words.

    ``what`` names the joint or body, ``why`` says what was done instead.
    """

    what: str
    why: str

    def __str__(self) -> str:
        return f"{self.what}: {self.why}"


@dataclass
class Joint:
    """One hinge: where the child body turns, about what, and how far.

    Attributes
    ----------
    parent, child : int
        The body labels the hinge joins. The child's motion is the parent's followed
        by this rotation.
    pivot : ndarray of shape (3,)
        The rotation centre in the reference position.
    axes : ndarray of shape (k, 3)
        One unit axis per free degree of freedom, in the order the angles apply.
        Empty (``k = 0``) for a locked hinge.
    limits : ndarray of shape (k, 2)
        The lower/upper bound of each angle, in degrees.
    names : tuple of str
        A short name per degree of freedom (``"X"``/``"Y"``/``"Z"``, or ``"hinge"``),
        for reports.
    frame : ndarray of shape (3, 3) or None
        The axes the names ``X``/``Y``/``Z`` refer to, as rows, in the reference
        position, fixed in the parent. Only :meth:`turn` needs it.
    child_frame : ndarray of shape (3, 3) or None
        The same, fixed in the child, so it turns with it. ``None`` means
        :attr:`frame` -- the two coincide at rest.
    """

    parent: int
    child: int
    pivot: np.ndarray
    axes: np.ndarray
    limits: np.ndarray
    names: tuple[str, ...] = ()
    frame: np.ndarray | None = None
    child_frame: np.ndarray | None = None

    @classmethod
    def hinge(cls, parent: int, child: int, pivot, axis, *,
              limits=(-FREE_ANGLE, FREE_ANGLE)) -> Joint:
        """A one-axis hinge about ``axis`` through ``pivot`` (the common case).

        ``limits`` is the ``(low, high)`` bound of its angle, in degrees.
        """
        unit = np.asarray(axis, dtype=float).reshape(3)
        unit = unit / np.linalg.norm(unit)
        return cls(int(parent), int(child), np.asarray(pivot, dtype=float).reshape(3),
                   unit.reshape(1, 3), np.asarray(limits, dtype=float).reshape(1, 2),
                   ("hinge",))

    @classmethod
    def ball(cls, parent: int, child: int, pivot, *, frame=None,
             limits=((-FREE_ANGLE, FREE_ANGLE),) * 3) -> Joint:
        """A three-axis joint turning about the rows of ``frame`` (default: global)."""
        rows = np.eye(3) if frame is None else np.asarray(frame, dtype=float).reshape(3, 3)
        return cls(int(parent), int(child), np.asarray(pivot, dtype=float).reshape(3),
                   rows.copy(), np.asarray(limits, dtype=float).reshape(3, 2),
                   ("X", "Y", "Z"), frame=rows.copy())

    @property
    def n_dof(self) -> int:
        """How many angles this hinge contributes to the parameter vector."""
        return len(self.axes)

    def label(self) -> str:
        """What this joint is called in a message."""
        return f"{self.parent}->{self.child}"

    def rotation(self, angles) -> np.ndarray:
        """The 3x3 rotation of ``angles`` (degrees) about this joint's axes.

        Relative to the parent, in the reference position: the child's rotation is the
        parent's times this. Intrinsic, as :meth:`Mechanism.forward` composes it.
        """
        matrix = np.eye(3)
        for axis, angle in zip(self.axes, np.atleast_1d(angles), strict=False):
            matrix = matrix @ rotation_matrix(axis, np.deg2rad(float(angle)))
        return matrix

    #: The largest step :meth:`turn` takes at once, in degrees. Each is solved from
    #: the angles the last one left, so the answer stays on the same branch.
    TURN_STEP = 5.0

    def turn(self, angles, axis: str, degrees: float, about: str = "cida") -> np.ndarray:
        """The angles that turn this joint by ``degrees`` about one frame axis.

        ``axis`` is ``"X"``, ``"Y"`` or ``"Z"`` (or ``"hinge"``); ``about`` says
        whose: ``"cida"`` the axis fixed in the parent (:attr:`frame`),
        ``"cidb"`` the one carried by the child (:attr:`child_frame`) -- the
        bone's own long axis stays its long axis whatever the joint was turned
        to before.

        A joint with three angles reaches any such turn exactly. One with fewer
        gets the nearest it can: its angles are fitted to the rotation asked for
        in least squares. One angle turns by ``degrees`` whichever frame -- it
        has the one axis. Every step is clipped to :attr:`limits`, which is where
        a stop meets the turn.
        """
        if about not in ("cida", "cidb"):
            raise ValueError(f"about must be 'cida' or 'cidb', got {about!r}")
        angles = np.array(np.atleast_1d(angles), dtype=float)
        if self.n_dof == 0:
            return angles
        if self.n_dof == 1:
            angles[0] += float(degrees)
            return np.clip(angles, self.limits[:, 0], self.limits[:, 1])

        frame = self.frame if about == "cida" or self.child_frame is None \
            else self.child_frame
        if frame is None or axis not in ("X", "Y", "Z"):
            raise ValueError(f"joint {self.label()} has no {axis} axis to turn about")
        unit = np.asarray(frame[("X", "Y", "Z").index(axis)], dtype=float)
        unit = unit / np.linalg.norm(unit)

        steps = max(1, int(np.ceil(abs(float(degrees)) / self.TURN_STEP)))
        step = rotation_matrix(unit, np.deg2rad(float(degrees) / steps))
        for _ in range(steps):
            current = self.rotation(angles)
            target = step @ current if about == "cida" else current @ step
            # clipped step by step: a drag past a stop stays at the stop rather
            # than coming out the far side of a long way round
            angles = np.clip(self._fit(angles, target),
                             self.limits[:, 0], self.limits[:, 1])
        return angles

    def _fit(self, angles: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Gauss-Newton from ``angles`` to the angles whose rotation is ``target``.

        The residual is the rotation still missing, as a rotation vector; its
        Jacobian has one column per angle -- that angle's axis as the angles
        before it have turned it, the same axes :meth:`Mechanism.forward`
        records. Least squares, so a joint short of three angles gets the
        nearest rotation it has.

        *Damped* least squares (:attr:`DAMPING`). Three Euler angles cannot turn
        a joint smoothly everywhere: where the middle one stands at ninety
        degrees the first and last axes coincide, and a small turn about the
        third direction needs the outer two to swing by tens of degrees -- or,
        at the singularity itself, by more than the angles' range, so the plain
        solution was clipped and the limb flipped 42 degrees for half a degree
        of drag. Damping leaves a well-conditioned joint's answer as it was and
        lets the one near the singularity lag behind the hand instead.
        """
        angles = angles.copy()
        for _ in range(self.FIT_ITERATIONS):
            columns = np.empty((3, self.n_dof))
            turned = np.eye(3)
            for i, (axis, angle) in enumerate(zip(self.axes, angles, strict=True)):
                columns[:, i] = turned @ axis
                turned = turned @ rotation_matrix(axis, np.deg2rad(angle))
            missing = _rotation_vector(target @ turned.T)
            if np.linalg.norm(missing) < 1e-12:
                break
            u, sigma, vt = np.linalg.svd(columns, full_matrices=False)
            # Undamped where the axes are well apart -- the exact answer, as a
            # plain least-squares step gives it -- and damped only near the
            # singularity, where that step is the one that runs off.
            damping = self.DAMPING if sigma.min() < self.NEAR_SINGULAR else 0.0
            gain = sigma / (sigma**2 + damping**2)
            angles += np.rad2deg(vt.T @ (gain * (u.T @ missing)))
        return angles

    #: The damping of :meth:`_fit` near the singularity, against singular values
    #: of axes that are unit vectors: large against the one two nearly parallel
    #: axes leave, so no step runs off.
    DAMPING = 0.02
    #: Below this smallest singular value a joint counts as near the singularity:
    #: its middle angle within about six degrees of ninety.
    NEAR_SINGULAR = 0.1
    FIT_ITERATIONS = 12

    def __str__(self) -> str:
        if not self.n_dof:
            return f"{self.label()} (locked)"
        return f"{self.label()} ({'+'.join(self.names)})"


@dataclass
class Posture:
    """Where every body sits: a rigid transform per label, ``x' = R x + t``.

    :meth:`Mechanism.forward` produces one. It is the whole result of a solve.

    Attributes
    ----------
    transforms : dict of int -> (ndarray, ndarray)
        ``{body label: (R, t)}``.
    angles : dict of int -> ndarray
        ``{body label: the joint angles that put it there}``, in degrees.
    dof_axes : dict of int -> ndarray
        ``{body label: the world axis of each of its dofs, after the dofs before
        it}`` -- what the solve's Jacobian differentiates about.
    dof_pivots : dict of int -> ndarray
        ``{body label: the world pivot of each of its dofs}``.
    axis, pivot : ndarray of shape (n_dof, 3)
        The same two things again, laid out **by parameter index** rather than by
        body. The solve differentiates over parameters, so this is the form its
        Jacobian wants: one gather instead of a dictionary lookup per column per
        iteration.
    """

    transforms: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    angles: dict[int, np.ndarray] = field(default_factory=dict)
    dof_axes: dict[int, np.ndarray] = field(default_factory=dict)
    dof_pivots: dict[int, np.ndarray] = field(default_factory=dict)
    axis: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pivot: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def transform(self, label: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``(R, t)`` of body ``label`` (identity when it did not move)."""
        return self.transforms.get(int(label), (np.eye(3), np.zeros(3)))

    def move(self, label: int, points) -> np.ndarray:
        """Apply body ``label``'s transform to ``points`` (``(M, 3)``)."""
        matrix, offset = self.transform(label)
        return np.asarray(points, dtype=float) @ matrix.T + offset

    def __len__(self) -> int:
        return len(self.transforms)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Posture({len(self.transforms)} bodies)"


class Mechanism:
    """A tree of rigid bodies as one parameter vector, and the posture it produces.

    Parameters
    ----------
    joints : iterable of Joint
        One per non-root body: ``Joint.parent`` -> ``Joint.child``. A body that is
        nobody's child is a root.
    roots : sequence of int, optional
        The roots, in the order they should be placed (default: found from the
        joints, in the order they first appear).
    order : sequence of int, optional
        Every body, parents before children -- the forward-kinematics order, roots
        included (default: worked out from the joints).
    free_root : bool, optional
        Give the whole mechanism six degrees of freedom (three translations, then
        three rotations about :attr:`centre`) at the head of the parameter vector.
        Default True -- but a request, not a guarantee: a **locked** body denies it,
        because those six move every body there is.
    locked : iterable of int, optional
        Bodies that must not articulate. Each contributes no angle (its joint's axes
        are dropped), and their presence pins the mechanism as a whole.
    centre : array-like of shape (3,), optional
        What the three root rotations turn about (default: the origin).
    skipped : list, optional
        A list to collect notes in -- what could not be honoured while the mechanism
        was built. A subclass that already has notes passes them here.

    Attributes
    ----------
    joints : dict of int -> Joint
        ``{child body label: its hinge}``. A root has none.
    parents : dict of int -> int or None
        ``{body label: its parent}``; ``None`` for a root.
    roots, order : list of int
    locked : frozenset of int
    free_root : bool
        Whether the mechanism itself may move.
    centre : ndarray of shape (3,)
    skipped : list of Note
        What the mechanism could not honour, as plain notes.
    """

    #: What a parameter's body is called in :attr:`dof_names`.
    body_word = "body"
    #: What the whole is called in an error message.
    whole_word = "mechanism"

    def __init__(self, joints, *, roots=None, order=None, free_root: bool = True,
                 locked=(), centre=None, skipped: list | None = None) -> None:
        self.locked = frozenset(int(v) for v in locked)
        # A locked body denies the mechanism its six: those move *everything*, so a
        # free root and a body that must stay put cannot both be honoured.
        self.free_root = bool(free_root) and not self.locked
        self.centre = (np.zeros(3) if centre is None
                       else np.asarray(centre, dtype=float).reshape(3).copy())
        self.skipped: list = skipped if skipped is not None else []

        self.joints: dict[int, Joint] = {}
        self.parents: dict[int, int | None] = {}
        for joint in joints:
            child = int(joint.child)
            if ROOT in (child, int(joint.parent)):
                raise ValueError(f"body label {ROOT} is the mechanism as a whole; "
                                 "give the bodies other labels")
            if child in self.joints:
                raise ValueError(f"body {child} has two parents; a Mechanism is a tree")
            if child in self.locked and joint.n_dof:
                joint = replace(joint, axes=np.empty((0, 3)), limits=np.empty((0, 2)),
                                names=())
            self.joints[child] = joint
            self.parents[child] = int(joint.parent)

        self.roots, self.order = self._topology(roots, order)
        for label in self.roots:
            self.parents.setdefault(label, None)

        # the parameter layout: the root six (optional), then each joint in order
        self._layout: list[tuple[int, int]] = []          # (label, dof index)
        if self.free_root:
            self._layout += [(ROOT, i) for i in range(6)]
        for label in self.order:
            joint = self.joints.get(label)
            if joint is not None:
                self._layout += [(label, i) for i in range(joint.n_dof)]

        #: parameter indices per body, so a forward pass can scatter into the flat
        #: axis/pivot arrays without rebuilding the index every time.
        self._columns_of: dict[int, np.ndarray] = {
            label: self.columns(label) for label in [ROOT, *self.order]}

        #: The base transform the root six are applied on top of (see
        #: :meth:`set_root_base`) -- what a Kabsch pre-fit sets.
        self._root_base: tuple[np.ndarray, np.ndarray] = (np.eye(3), np.zeros(3))

        self._note_locked_but_carried()

    def _topology(self, roots, order) -> tuple[list[int], list[int]]:
        """The roots and a parents-first order, given or worked out from the joints."""
        children = set(self.joints)
        if roots is None:
            seen: list[int] = []
            for parent in self.parents.values():
                if parent is not None and parent not in children and parent not in seen:
                    seen.append(parent)
            roots = seen
        roots = [int(v) for v in roots]
        if order is not None:
            order = [int(v) for v in order]
            missing = (children | set(roots)) - set(order)
            if missing:
                raise ValueError(f"order leaves out bodies {sorted(missing)}")
            # forward() places each body on its parent's transform: a parent
            # after its child would be read before it is set
            placed = set(roots)
            for label in order:
                parent = self.parents.get(label)
                if parent is not None and parent not in placed:
                    raise ValueError(f"order puts body {label} before its parent "
                                     f"{parent}; it must be parents first")
                placed.add(label)
            return roots, order

        placed = set(roots)
        order = list(roots)
        waiting = [c for c in self.joints]
        while waiting:
            ready = [c for c in waiting if self.parents[c] in placed]
            if not ready:
                raise ValueError(
                    f"bodies {sorted(waiting)} hang from a body that is never placed "
                    "(a cycle, or a parent that is not a root and has no joint)")
            placed.update(ready)
            order.extend(ready)
            waiting = [c for c in waiting if c not in placed]
        return roots, order

    def _note(self, what: str, why: str):
        """A note for :attr:`skipped`; a subclass may return its own kind."""
        return Note(what, why)

    def parent(self, label: int) -> int | None:
        """The parent of body ``label``, or ``None`` for a root."""
        return self.parents.get(int(label))

    def _note_locked_but_carried(self) -> None:
        """Say so when a locked body still rides on a hinge that can turn.

        Locking a root pins it, because the mechanism's six are gone with it. Locking
        a body further down does not: its own joint is dead, but every hinge between
        it and the root still carries it along, and the lock then means "not
        articulated" rather than "not moved". That difference is worth a line in the
        report rather than a surprise in the result.
        """
        for label in sorted(self.locked):
            turning, seen = [], {label}
            parent = self.parent(label)
            while parent is not None and parent not in seen:
                seen.add(parent)
                joint = self.joints.get(parent)
                if joint is not None and joint.n_dof:
                    turning.append(self._joint_text(joint))
                parent = self.parent(parent)
            if turning:
                self.skipped.append(self._note(
                    f"{self.body_word} {label}",
                    "locked, but hinges above it still turn ("
                    + ", ".join(turning[:3])
                    + "); lock those too to hold it where it is"))

    def _joint_text(self, joint: Joint) -> str:
        """How a joint is named in a note (a subclass may know a better name)."""
        return joint.label()

    # -- the parameter vector -------------------------------------------------

    @property
    def n_dof(self) -> int:
        """The length of the parameter vector."""
        return len(self._layout)

    @property
    def dof_names(self) -> list[str]:
        """One name per parameter, for the report."""
        root = ["root Tx", "root Ty", "root Tz", "root Rx", "root Ry", "root Rz"]
        names = []
        for label, index in self._layout:
            if label == ROOT:
                names.append(root[index])
            else:
                names.append(f"{self.body_word} {label} {self.joints[label].names[index]}")
        return names

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The lower and upper bound of every parameter (degrees; the root is free)."""
        low = np.empty(self.n_dof)
        high = np.empty(self.n_dof)
        for i, (label, index) in enumerate(self._layout):
            if label == ROOT:
                low[i], high[i] = -np.inf, np.inf
            else:
                low[i], high[i] = self.joints[label].limits[index]
        return low, high

    def zeros(self) -> np.ndarray:
        """The rest parameter vector (every angle zero)."""
        return np.zeros(self.n_dof)

    def angles_of(self, q, label: int) -> np.ndarray:
        """The slice of ``q`` belonging to body ``label`` (0 for the root six)."""
        q = np.asarray(q, dtype=float)
        columns = self._columns_of.get(int(label))
        if columns is None:                                # a label of another tree
            columns = self.columns(label)
        return q[columns]

    @property
    def layout(self) -> list[tuple[int, int]]:
        """``(body label, dof index)`` per parameter; label 0 is the root six."""
        return list(self._layout)

    def columns(self, label: int) -> np.ndarray:
        """The parameter indices belonging to body ``label`` (0 = the root six)."""
        return np.array([i for i, entry in enumerate(self._layout)
                         if entry[0] == int(label)], dtype=np.int64)

    def influence(self) -> dict[int, np.ndarray]:
        """``{body label: the parameters that move it}``.

        A body is moved by its own hinge and by every hinge above it, so the answer
        accumulates down the tree. It is what makes the solve's Jacobian sparse in
        the right way: a wrist angle does not move the pelvis.
        """
        root_columns = self.columns(ROOT)
        reach: dict[int, np.ndarray] = {}
        for label in self.order:
            parent = self.parent(label)
            above = reach[parent] if parent in reach else root_columns
            reach[label] = np.concatenate([above, self.columns(label)])
        return reach

    def set_root_base(self, matrix, offset) -> None:
        """Put the whole mechanism at ``(R, t)`` before the root six are applied.

        The Kabsch pre-fit of the solve sets this, so the six root parameters stay
        small corrections rather than having to express a large rotation as three
        Euler angles.
        """
        self._root_base = (np.asarray(matrix, dtype=float).reshape(3, 3),
                           np.asarray(offset, dtype=float).reshape(3))

    # -- forward kinematics ---------------------------------------------------

    def forward(self, q=None) -> Posture:
        """The :class:`Posture` the parameter vector ``q`` puts the bodies in.

        Walks the tree parents-first. Each child is its parent's transform followed
        by its own rotation about the joint's *current* pivot, so a hinge deep in a
        limb carries everything above it.
        """
        q = self.zeros() if q is None else np.asarray(q, dtype=float).ravel()
        if len(q) != self.n_dof:
            raise ValueError(f"q has {len(q)} entries; this {self.whole_word} has "
                             f"{self.n_dof} dofs")

        posture = Posture(axis=np.zeros((self.n_dof, 3)),
                          pivot=np.zeros((self.n_dof, 3)))
        root_matrix, root_offset = self._root_transform(q, posture)
        for label in self.roots:
            posture.transforms[label] = (root_matrix, root_offset)

        for label in self.order:
            joint = self.joints.get(label)
            if joint is None:                              # a root: already placed
                continue
            parent_matrix, parent_offset = posture.transform(joint.parent)
            angles = self.angles_of(q, label)

            pivot = parent_matrix @ joint.pivot + parent_offset
            axes = joint.axes @ parent_matrix.T            # the joint frame, moved

            rotation = np.eye(3)
            world_axes = np.empty((joint.n_dof, 3))
            step = np.empty((3, 3))
            for i, angle in enumerate(angles):
                world_axes[i] = rotation @ axes[i]         # after the dofs before it
                rotation = _rotation_into(world_axes[i],
                                          np.deg2rad(float(angle)), step) @ rotation

            posture.transforms[label] = (
                rotation @ parent_matrix,
                rotation @ (parent_offset - pivot) + pivot)
            posture.angles[label] = angles
            posture.dof_axes[label] = world_axes
            posture.dof_pivots[label] = np.tile(pivot, (joint.n_dof, 1))
            columns = self._columns_of[label]
            posture.axis[columns] = world_axes
            posture.pivot[columns] = pivot
        return posture

    def turn_axes(self, posture: Posture, label: int,
                  about: str = "cida") -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
        """Where body ``label``'s joint turns in ``posture``, and about what.

        ``(pivot, names, axes)``: the pivot in reference coordinates carried by the
        posture, the joint's axis names (:attr:`Joint.names`) and one unit axis per
        name, ``(k, 3)`` -- the axes :meth:`Joint.turn` turns about with the same
        ``about``: ``"cida"`` the joint frame as the parent has carried it,
        ``"cidb"`` the child's own frame as the child has. A hinge's one axis rides
        the parent either way. What a view draws so a drag can be read before it is
        made. ``KeyError`` for a body with no joint (a root).
        """
        if about not in ("cida", "cidb"):
            raise ValueError(f"about must be 'cida' or 'cidb', got {about!r}")
        joint = self.joints[int(label)]
        parent, offset = posture.transform(joint.parent)
        pivot = parent @ joint.pivot + offset
        if not joint.n_dof:
            return pivot, (), np.empty((0, 3))
        if joint.frame is None or joint.names == ("hinge",):
            return pivot, joint.names, joint.axes @ parent.T
        if about == "cidb":
            frame = joint.frame if joint.child_frame is None else joint.child_frame
            carrier = posture.transform(label)[0]
        else:
            frame, carrier = joint.frame, parent
        rows = np.array([frame[("X", "Y", "Z").index(name)] for name in joint.names],
                        dtype=float)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        return pivot, joint.names, rows @ carrier.T

    def _root_transform(self, q, posture: Posture) -> tuple[np.ndarray, np.ndarray]:
        """The whole-mechanism transform: the base, then the six root parameters.

        The three rotations turn about :attr:`centre` *as the base placed it*, so the
        six stay small corrections on top of a pre-fit. Their axes and pivot are
        recorded on ``posture`` under label 0, the way a joint's are.
        """
        matrix, offset = self._root_base
        if not self.free_root:
            return matrix, offset

        centre = matrix @ self.centre + offset
        rotation = np.eye(3)
        axes = np.empty((3, 3))
        step = np.empty((3, 3))
        for i, unit in enumerate(np.eye(3)):
            axes[i] = rotation @ unit                      # after the dofs before it
            rotation = _rotation_into(axes[i], np.deg2rad(float(q[3 + i])), step) @ rotation

        # The pivot recorded for the three rotations is where it ends up, not where
        # it turned: the translation is added *after* the rotation, so in the final
        # configuration a point sits at ``R (x - c) + c + d`` and its lever arm about
        # that rotation is ``p - c - d``. Recording ``c`` alone makes every root
        # rotation column of the solve's Jacobian wrong the moment the root has also
        # translated, which is exactly when a solve uses them.
        moved_centre = centre + np.asarray(q[:3], dtype=float)
        posture.angles[ROOT] = np.asarray(q[:6], dtype=float)
        posture.dof_axes[ROOT] = np.vstack([np.eye(3), axes])  # translations, rotations
        posture.dof_pivots[ROOT] = np.tile(moved_centre, (6, 1))
        if len(posture.axis):
            posture.axis[:6] = posture.dof_axes[ROOT]
            posture.pivot[:6] = moved_centre
        return (rotation @ matrix,
                rotation @ (offset - centre) + centre + q[:3])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Mechanism({len(self.joints)} joints, {self.n_dof} dofs)"
