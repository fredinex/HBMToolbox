"""The PRIMER tree read as a mechanism: joints, limits, and the posture they make.

This is the PRIMER half of the positioning package. The kinematics itself -- the
parameter vector, forward kinematics, the posture -- is
:mod:`HBMToolbox.Tools.rigidbody`, which knows no deck. Here :class:`Kinematics` is a
:class:`~HBMToolbox.Tools.rigidbody.mechanism.Mechanism` built from an
:class:`~HBMToolbox.Tools.positioning.tree.AssemblyTree`: it reads every ``*ASSEMBLY``
child row as a :class:`Joint` (where the child rotates, about which axes, how far)
and hands them to the generic mechanism. :class:`Posture` is re-exported unchanged.

What the tree file says about a hinge (Primer23UsersManual, 20.2, ``*ASSEMBLY``):

* ``node_a`` is the node **on the parent** the child rotates about. Without it the
  child rotates about the dummy H-point.
* the dof code is a permutation of the digits 1/2/3 -- rotation about the local X/Y/Z
  ("Phi/Theta/Psi") axes -- in any order; 0 or absent permits no rotation at all.
* from PRIMER 17: -1 is a PIN (rotation about ``node_a``, all three axes), -2/-3 a
  HINGE/LINE about the axis through ``node_a`` and ``node_b``.
* with no joint stiffness, a ``node_b`` makes the rotation axis the vector
  ``node_a - node_b`` whatever the digits say.
* the "soft" stop angles on the child row exist precisely for positioning; without
  them the true stop angles of the ``*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED``
  the row names apply.
* an assembly marked locked (LOCK on ``*ASSEMBLY``) contributes no angle and pins the
  dummy as a whole.

Two conventions are ours until they are pinned against PRIMER (see
``planning.txt`` section 10), and both are stated here so a caller knows what it is
getting: a multi-axis joint applies its angles in the order of its dof digits,
each about the **joint frame's** axis as the angles before it have turned it --
intrinsic Euler angles, ``R = R(a1, q1) R(a2, q2) R(a3, q3)`` -- and an assembly's
frame is the identity at rest -- the model as read is the reference position.

The angles are a parametrisation, not a way of turning a limb: only the first
axis stays put in the parent and only the last turns with the child.
:meth:`~HBMToolbox.Tools.rigidbody.mechanism.Joint.turn` turns a joint about one axis
of either frame -- the joint stiffness's CIDA, fixed in the parent, or its CIDB,
carried by the child -- and says which angles that is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..report import Skip
from ..rigidbody.mechanism import FREE_ANGLE, Mechanism, Posture
from ..rigidbody.mechanism import Joint as _Joint
from .tree import AssemblyTree, Link

__all__ = ["Joint", "Kinematics", "Posture", "FREE_ANGLE", "PIN", "HINGE", "LINE"]

#: Rotation dof codes that are not a permutation of 1/2/3 (PRIMER 17 and later).
PIN, HINGE, LINE = -1, -2, -3

#: The ``*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED`` stop-angle fields, per local axis
#: (negative, positive). Phi/Theta/Psi are the joint's local X/Y/Z.
_STOP_FIELDS = (("nsaph", "psaph"), ("nsat", "psat"), ("nsaps", "psaps"))


@dataclass
class Joint(_Joint):
    """One ``*ASSEMBLY`` child row as a hinge: a rigid-body joint plus its tree record.

    Everything but :attr:`link` is
    :class:`~HBMToolbox.Tools.rigidbody.mechanism.Joint`: the pivot, one axis per free
    degree of freedom, the bounds on each angle, the CIDA/CIDB frames.

    Attributes
    ----------
    link : ~HBMToolbox.Tools.positioning.tree.Link
        The tree record this was built from.
    """

    link: Link | None = field(default=None, kw_only=True)

    def label(self) -> str:
        return str(self.link) if self.link is not None else super().label()


class Kinematics(Mechanism):
    """The tree's joints as one parameter vector, and the posture it produces.

    A :class:`~HBMToolbox.Tools.rigidbody.mechanism.Mechanism` whose joints are read
    from a PRIMER tree. Everything about the parameter vector and the forward pass
    (``n_dof``, ``dof_names``, ``bounds``, ``zeros``, ``layout``, ``columns``,
    ``influence``, ``forward``, ``turn_axes``, ``set_root_base``) is inherited.

    Parameters
    ----------
    tree : ~HBMToolbox.Tools.positioning.tree.AssemblyTree
        The assemblies and their hinges.
    free_root : bool, optional
        Give the whole dummy six degrees of freedom (three translations, then three
        rotations about the H-point) at the head of the parameter vector. Default
        True -- but a request, not a guarantee: an assembly the tree file marks
        **locked** denies it, because those six move every assembly there is
        (:attr:`locked`).
    limits : {'soft', 'true', 'none'}, optional
        Which stop angles bound the joint angles: ``'soft'`` (default) prefers the
        child row's positioning angles and falls back to the joint stiffness's;
        ``'true'`` uses the joint stiffness's only; ``'none'`` leaves every angle
        free to +/-180 degrees.

    Attributes
    ----------
    tree : ~HBMToolbox.Tools.positioning.tree.AssemblyTree
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
    joints : dict of int -> Joint
        ``{child assembly label: its hinge}``. A root has none.
    locked : frozenset of int
        The assemblies whose ``*ASSEMBLY`` card is marked locked. Each contributes
        no angle, and their presence pins the dummy as a whole -- see
        :attr:`free_root`.
    free_root : bool
        Whether the dummy itself may move. ``free_root=`` asks for it; a locked
        assembly refuses it.
    skipped : list of ~HBMToolbox.Tools.report.Skip
        What could not be resolved while building the joints -- a missing pivot
        node, a coordinate system that is not defined, a dof code nobody knows.
    """

    body_word = "assembly"
    whole_word = "tree"

    def __init__(self, tree: AssemblyTree, *, free_root: bool = True,
                 limits: str = "soft") -> None:
        if limits not in ("soft", "true", "none"):
            raise ValueError(
                f"limits must be 'soft', 'true' or 'none', got {limits!r}")
        self.tree = tree
        self.deck = tree.deck
        #: The assemblies the tree file marks locked -- PRIMER's LOCK field on
        #: ``*ASSEMBLY``: "the positioner may not move it".
        self.locked = frozenset(
            label for label, keyword in tree.assemblies.items()
            if int(getattr(keyword, "locked", 0) or 0))
        self.limit_mode = limits
        self.skipped: list[Skip] = []

        self._joint_stiffness = self.deck.get_constrained("JOINT_STIFFNESS")
        self._dummy_axes = self._read_dummy_axes()
        self._h_point = self._read_h_point()
        self._node_xyz = self._read_joint_nodes()

        joints = []
        for label in tree.order():
            link = tree.link_to(label)
            if link is not None:
                joints.append(self._build_joint(link))

        super().__init__(joints, roots=tree.roots, order=tree.order(),
                         free_root=free_root, locked=self.locked,
                         centre=self._h_point, skipped=self.skipped)

    def _note(self, what: str, why: str) -> Skip:
        return Skip(what, why)

    def _joint_text(self, joint: _Joint) -> str:
        return str(joint.link) if getattr(joint, "link", None) is not None \
            else joint.label()

    # -- the model's own frames -----------------------------------------------

    def _read_dummy_axes(self) -> np.ndarray:
        """The dummy's reference axes as rows: ``*AXES``, else ``*H_POINT``, else global."""
        axes_card = self.tree.dummy.axes
        if axes_card is not None and axes_card.csys:
            found = self._coordinate_axes(int(axes_card.csys))
            if found is not None:
                return found
            self.skipped.append(
                Skip(f"*AXES {int(axes_card.csys)}",
                     "coordinate system is not defined; using global axes"))
        h_point = self.tree.dummy.h_point
        if h_point is not None and h_point.cosines:
            return np.array([list(row) for row in h_point.cosines], dtype=float)
        return np.eye(3)

    def _read_h_point(self) -> np.ndarray:
        """The dummy H-point, or the origin when the card carries none."""
        h_point = self.tree.dummy.h_point
        return (np.array(h_point.coordinates, dtype=float)
                if h_point is not None else np.zeros(3))

    def _coordinate_axes(self, cid: int) -> np.ndarray | None:
        """The axes (as rows) of ``*DEFINE_COORDINATE_*`` ``cid``, or ``None`` when
        the deck has no such system or it cannot be built."""
        from ..orientation import coordinate_system

        try:
            return coordinate_system(self.deck, cid).axes()
        except (KeyError, ValueError):
            return None

    def _read_joint_nodes(self) -> dict[int, np.ndarray]:
        """The coordinates of every node the hinges name, in one lookup.

        A coordinate lookup rebuilds and sorts the deck's whole node table, so
        asking for one pivot at a time costs that once per hinge. The hinges are
        known up front, so they are asked for together.
        """
        wanted = sorted({int(n)
                         for link in self.tree.links
                         for n in (link.pivot_node, link.axis_node) if n})
        if not wanted:
            return {}
        xyz, found = self.deck.geometry.coordinates_of(wanted, missing="mask")
        return {nid: xyz[i] for i, nid in enumerate(wanted) if found[i]}

    def _node(self, nid: int) -> np.ndarray | None:
        """A node's coordinates, or ``None`` when the deck does not define it."""
        return self._node_xyz.get(int(nid))

    # -- joints ---------------------------------------------------------------

    def _build_joint(self, link: Link) -> Joint:
        """Read one child row as a hinge (see the module docstring for the rules)."""
        pivot = self._pivot_of(link)
        if int(link.child) in self.locked:
            # Locked: the row's dof code says how it *could* turn; the card says it
            # does not. No angle, so nothing of it reaches the parameter vector.
            return Joint(link.parent, link.child, pivot, np.empty((0, 3)),
                         np.empty((0, 2)), link=link)
        frame = self._frame_of(link)
        axes, names = self._axes_of(link, frame, pivot)
        limits = self._limits_of(link, names)
        return Joint(link.parent, link.child, pivot, axes, limits, names,
                     frame=frame, child_frame=self._child_frame_of(link), link=link)

    def _pivot_of(self, link: Link) -> np.ndarray:
        """``node_a``'s coordinates; the H-point when the row names no node."""
        if link.pivot_node is None:
            return self._h_point.copy()
        found = self._node(link.pivot_node)
        if found is None:
            self.skipped.append(
                Skip(str(link), f"pivot node {link.pivot_node} has no coordinates; "
                                "rotating about the H-point"))
            return self._h_point.copy()
        return found

    def _frame_of(self, link: Link) -> np.ndarray:
        """The axes the dof digits name: the joint stiffness's CIDA, else the dummy's."""
        if link.jstf is not None:
            stiffness = self._joint_stiffness.get(link.jstf)
            if stiffness is None:
                self.skipped.append(
                    Skip(str(link), f"*CONSTRAINED_JOINT_STIFFNESS {link.jstf} is not "
                                    "defined; using the dummy axes"))
            else:
                cida = self.deck.graph.value(stiffness.get("cida"))
                if cida:
                    found = self._coordinate_axes(int(cida))
                    if found is not None:
                        return found
                    self.skipped.append(
                        Skip(str(link), f"CIDA {int(cida)} is not defined; using the "
                                        "dummy axes"))
        return self._dummy_axes

    def _child_frame_of(self, link: Link) -> np.ndarray | None:
        """The joint stiffness's CIDB axes, or ``None`` when it names none."""
        stiffness = (self._joint_stiffness.get(link.jstf)
                     if link.jstf is not None else None)
        cidb = self.deck.graph.value(stiffness.get("cidb")) if stiffness is not None else None
        if not cidb:
            return None
        found = self._coordinate_axes(int(cidb))
        if found is None:
            self.skipped.append(
                Skip(str(link), f"CIDB {int(cidb)} is not defined; turning about "
                                "CIDA instead"))
        return found

    def _axes_of(self, link: Link, frame: np.ndarray,
                 pivot: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
        """The rotation axes this hinge permits, in the order their angles apply."""
        code = link.dofs
        hinge = link.axis_node is not None and (
            link.jstf is None or code in (HINGE, LINE))
        if hinge or code in (HINGE, LINE):
            axis = self._hinge_axis(link, pivot)
            if axis is not None:
                return axis.reshape(1, 3), ("hinge",)
            return np.empty((0, 3)), ()

        if code == PIN:
            return frame.copy(), ("X", "Y", "Z")

        if not code or code < 0:
            if code is not None and code < 0:
                self.skipped.append(
                    Skip(str(link), f"dof code {code} is not one this reads; locked"))
            return np.empty((0, 3)), ()

        digits = [int(d) for d in str(int(code))]
        if any(d not in (1, 2, 3) for d in digits) or len(set(digits)) != len(digits):
            self.skipped.append(
                Skip(str(link), f"dof code {code} is not a permutation of 1/2/3; locked"))
            return np.empty((0, 3)), ()
        names = ("X", "Y", "Z")
        return (np.array([frame[d - 1] for d in digits], dtype=float),
                tuple(names[d - 1] for d in digits))

    def _hinge_axis(self, link: Link, pivot: np.ndarray) -> np.ndarray | None:
        """The unit vector ``node_a - node_b``, or ``None`` when it is not usable."""
        if link.axis_node is None:
            self.skipped.append(
                Skip(str(link), "a hinge needs a second node (node_b); locked"))
            return None
        other = self._node(link.axis_node)
        if other is None:
            self.skipped.append(
                Skip(str(link), f"axis node {link.axis_node} has no coordinates; locked"))
            return None
        axis = pivot - other
        norm = float(np.linalg.norm(axis))
        if norm == 0.0:
            self.skipped.append(
                Skip(str(link), "the hinge nodes are coincident; locked"))
            return None
        return axis / norm

    def _limits_of(self, link: Link, names: tuple[str, ...]) -> np.ndarray:
        """The bound of each angle, in degrees, per the ``limits`` mode."""
        free = np.tile([-FREE_ANGLE, FREE_ANGLE], (len(names), 1)).astype(float)
        if self.limit_mode == "none" or not names:
            return free

        soft = self._soft_limits(link) if self.limit_mode == "soft" else {}
        true = self._true_limits(link)
        for i, name in enumerate(names):
            # a hinge is one angle about an axis of its own; nothing in the tree
            # names its bounds, so it is free unless a soft/true X pair exists.
            key = "X" if name == "hinge" else name
            for source, table in (("soft", soft), ("stop", true)):
                bound = table.get(key)
                if bound is None:
                    continue
                if bound[0] >= bound[1]:
                    # The manual requires the negative angle to be at most the
                    # positive one. A card that has them the other way round is a
                    # data error, and left alone it reaches the solver as
                    # "each lower bound must be strictly less than each upper
                    # bound" -- true, and no help at all in finding the card.
                    self.skipped.append(Skip(
                        str(link), f"{source} angles for {key} are "
                                   f"{bound[0]:+g}..{bound[1]:+g}, which is empty; "
                                   "that axis is left free"))
                    continue
                free[i] = bound
                break
        return free

    @staticmethod
    def _soft_limits(link: Link) -> dict[str, tuple[float, float]]:
        """The child row's positioning angles, if any (a 0/0 pair means "not set")."""
        if not link.soft:
            return {}
        found = {}
        for i, name in enumerate(("X", "Y", "Z")):
            low, high = float(link.soft[2 * i]), float(link.soft[2 * i + 1])
            if low != 0.0 or high != 0.0:
                found[name] = (low, high)
        return found

    def _true_limits(self, link: Link) -> dict[str, tuple[float, float]]:
        """The stop angles of the ``_GENERALIZED`` joint stiffness the row names."""
        if link.jstf is None:
            return {}
        stiffness = self._joint_stiffness.get(link.jstf)
        if stiffness is None:
            return {}
        found = {}
        for name, (low_field, high_field) in zip(("X", "Y", "Z"), _STOP_FIELDS,
                                                strict=True):
            low = self.deck.graph.value(stiffness.get(low_field))
            high = self.deck.graph.value(stiffness.get(high_field))
            if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
                continue                  # blank, or a *PARAMETER that does not resolve
            if low == 0.0 and high == 0.0:
                continue
            found[name] = (float(low), float(high))
        return found

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"Kinematics({len(self.joints)} joints, {self.n_dof} dofs, "
                f"limits={self.limit_mode!r})")
