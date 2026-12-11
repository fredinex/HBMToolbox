"""What the ``*CONSTRAINED_`` cards of a deck tie together: which nodes, and to what.

The same question as :mod:`~HBMToolbox.Tools.boundary` answers for held and moved nodes,
for the cards that connect: :func:`conditions` answers with the same
:class:`~HBMToolbox.Tools.boundary.Condition` s, of kind ``"constrained"``.
:attr:`~HBMToolbox.Tools.boundary.Condition.hub` names the nodes whose middle they are tied
to.

Covered, one condition per card:

``*CONSTRAINED_NODAL_RIGID_BODY`` (+ ``_SPC`` / ``_INERTIA``)
    ``nodes``: the set's; ``hub``: PNODE, or the same nodes -- their middle.
``*CONSTRAINED_EXTRA_NODES_NODE`` / ``_SET``
    ``nodes``: those added to the rigid part.
``*CONSTRAINED_RIGID_BODIES`` / ``_SET``
    ``nodes``: the merged part's (of a set: one condition per part), as one ``body``;
    ``hub``: the lead part's.
``*CONSTRAINED_INTERPOLATION`` / ``_LOCAL``
    ``nodes``: the independent ones; ``hub``: the dependent one.
``*CONSTRAINED_SPOTWELD``
    ``nodes``: N1; ``hub``: N2.
``*CONSTRAINED_JOINT_...`` (+ ``_ID``)
    ``nodes``: N1, where the joint is; ``hub``: N3, along its axis. The marks say what it
    leaves free, as the mesh is in the deck: ``"hinge"`` (a rotation about ``direction``),
    ``"slide"`` (a translation along it) and ``"ball"`` (every rotation).
``*CONSTRAINED_JOINT_STIFFNESS_...``
    at the joint JID names (``nodes``: its N1), or else ``nodes``: part A's as one ``body``;
    ``hub``: part B's.

Examples
--------
>>> from HBMToolbox.DynaParser import read_string
>>> deck = read_string('''*KEYWORD
... *NODE
...        1             0.0             0.0             0.0
...        2             0.0             0.0             0.0
...        3             0.0             0.0             5.0
...        4             0.0             0.0             5.0
... *CONSTRAINED_JOINT_REVOLUTE
...          1         2         3         4
... *CONSTRAINED_SPOTWELD
...          1         3
... *END
... ''')
>>> for c in conditions(deck):
...     print(c.label, c.nodes.tolist(), c.hub.tolist(), [m.shape for m in c.marks])
revolute joint at node 1 [1] [3] ['hinge']
weld of nodes 1 and 3 [1] [3] []
"""

from __future__ import annotations

import numpy as np

from ..DynaParser.keywords.constrained import (
    ConstrainedExtraNodesNodeKeyword,
    ConstrainedExtraNodesSetKeyword,
    ConstrainedInterpolationKeyword,
    ConstrainedJointKeyword,
    ConstrainedJointStiffnessKeyword,
    ConstrainedNodalRigidBodyKeyword,
    ConstrainedRigidBodiesKeyword,
    ConstrainedSpotweldKeyword,
)
from .boundary import Condition, Mark, _Reader, _unit

__all__ = ["conditions", "conditions_of", "is_condition", "unread"]

_NONE = np.zeros(0, dtype=np.int64)


def is_condition(keyword) -> bool:
    """Whether :func:`conditions_of` knows this keyword."""
    return isinstance(keyword, tuple(_READERS))


def conditions(deck) -> list[Condition]:
    """What every ``*CONSTRAINED_`` card of ``deck`` ties together, in their order."""
    reader = _ConstraintReader(deck)
    return [c for kw in deck.keywords for c in reader.read(kw)]


def conditions_of(deck, keyword) -> list[Condition]:
    """What ``keyword`` ties together, its ids looked up in ``deck``; it need not be one of
    the deck's. An empty list for any other keyword (:func:`is_condition`)."""
    return _ConstraintReader(deck).read(keyword)


def unread(deck) -> list[str]:
    """Names of the ``*CONSTRAINED_`` keywords in ``deck`` that the parser does not model, and
    that are therefore missing from :func:`conditions`."""
    return [n for n in deck.unsupported_names if n.upper().startswith("*CONSTRAINED_")]


class _ConstraintReader(_Reader):

    def __init__(self, deck) -> None:
        super().__init__(deck)
        self._parts: dict[int, tuple[np.ndarray, list]] = {}
        self._joints: dict | None = None

    def read(self, kw) -> list[Condition]:
        for cls, method in _READERS.items():
            if isinstance(kw, cls):
                return getattr(self, method)(kw)
        return []

    def _id(self, kw, name: str) -> int:
        return self.whole(kw.values.get(name))

    def _part(self, pid: int, notes: list) -> np.ndarray:
        """The nodes of a part, kept: a lead part is named by many cards."""
        if pid not in self._parts:
            said: list[str] = []
            self._parts[pid] = self.part_nodes(pid, said), said
        nodes, said = self._parts[pid]
        notes += said
        return nodes

    def rigid_body(self, kw) -> list[Condition]:
        notes: list[str] = []
        pid, lead = self._id(kw, "pid"), self._id(kw, "pnode")
        nodes = self.node_set(self._id(kw, "nsid") or pid, notes)
        hub = self.known([lead], notes) if lead > 0 else nodes
        name = kw.name.upper()
        more = (f", mass {self.number(kw.values.get('tm')):g} given" if "_INERTIA" in name
                else ", its centre of mass held" if "_SPC" in name else "")
        return [Condition("constrained", kw, None,
                          f"part {pid}: {len(nodes)} nodes as one rigid body{more}", nodes,
                          notes=notes, hub=hub if len(hub) else nodes)]

    def extra_nodes(self, kw) -> list[Condition]:
        notes: list[str] = []
        if isinstance(kw, ConstrainedExtraNodesSetKeyword):
            sid = self._id(kw, "nsid")
            what, nodes = f"node set {sid}", self.node_set(sid, notes)
        else:
            nid = self._id(kw, "nid")
            what, nodes = f"node {nid}", self.known([nid], notes)
        return [Condition("constrained", kw, None, f"{what} added to part {self._id(kw, 'pid')}",
                          nodes, notes=notes)]

    def merge(self, kw) -> list[Condition]:
        lead, other = self._id(kw, "pidl"), self._id(kw, "pidc")
        found: list[str] = []
        parts = self.set_members(other, "part", found).tolist() if kw.is_set else [other]
        if not parts:
            return [Condition("constrained", kw, None,
                              f"part set {other} merged into part {lead}", _NONE, notes=found)]
        out = []
        for pid in parts:
            notes = list(found)
            nodes, hub = self._part(pid, notes), self._part(lead, notes)
            out.append(Condition("constrained", kw, None, f"part {pid} merged into part {lead}",
                                 nodes, body=True, notes=notes, hub=hub))
        return out

    def interpolation(self, kw) -> list[Condition]:
        notes: list[str] = []
        dependent = self._id(kw, "dnid")
        ids = [self.whole(record["inid"]) for record in kw.independent]
        if kw.node_sets:
            sets = [self.set_members(i, "node", notes) for i in ids]
            ids = np.unique(np.concatenate(sets)) if sets else _NONE
        nodes = self.known([i for i in ids if i], notes)
        return [Condition("constrained", kw, None,
                          f"node {dependent} interpolated from {len(nodes)} node(s)", nodes,
                          notes=notes, hub=self.known([dependent], notes))]

    def weld(self, kw) -> list[Condition]:
        notes: list[str] = []
        ends = [self._id(kw, n) for n in ("n1", "n2")]
        return [Condition("constrained", kw, None, f"weld of nodes {ends[0]} and {ends[1]}",
                          self.known(ends[:1], notes), notes=notes,
                          hub=self.known(ends[1:], notes))]

    def joint(self, kw) -> list[Condition]:
        notes: list[str] = []
        kind = kw.name.upper()[len("*CONSTRAINED_JOINT_"):].removesuffix("_TITLE")
        kind = kind.removesuffix("_ID")
        jid = self._id(kw, "jid") if kw.is_id else 0
        ids = [self._id(kw, f"n{i}") for i in range(1, 5)]
        at = self.places(ids)
        nodes = self.known(ids[:1], notes)
        hub, marks = _NONE, []
        if kind == "SPHERICAL":
            marks = [Mark("ball", np.array([0.0, 0.0, 1.0]))]
        elif kind != "LOCKING":
            axis = _unit(at[2] - at[0])
            if axis is None:
                notes.append("nodes 1 and 3 give no axis")
            else:
                hub = self.known(ids[2:3], notes)
                if kind != "TRANSLATIONAL":
                    marks.append(Mark("hinge", axis))
                if kind in ("CYLINDRICAL", "TRANSLATIONAL"):
                    marks.append(Mark("slide", axis))
            other = _unit(at[3] - at[1]) if kind == "UNIVERSAL" else None
            if other is not None:
                marks.append(Mark("hinge", other))
        if not len(nodes):
            marks = []
        named = f" {jid}" if jid else ""
        return [Condition("constrained", kw, None,
                          f"{kind.lower()} joint{named} at node {ids[0]}",
                          nodes, marks, notes=notes, hub=hub)]

    def stiffness(self, kw) -> list[Condition]:
        notes: list[str] = []
        a, b = self._id(kw, "pida"), self._id(kw, "pidb")
        what = f"joint stiffness {self._id(kw, 'jsid')} between parts {a} and {b}"
        joint = self._joint(self._id(kw, "jid"))
        if joint is not None:
            at = self.known([self._id(joint, "n1")], notes)
            return [Condition("constrained", kw, None,
                              f"{what}, at joint {self._id(kw, 'jid')}", at, notes=notes)]
        nodes, hub = self._part(a, notes), self._part(b, notes)
        return [Condition("constrained", kw, None, what, nodes, body=True, notes=notes,
                          hub=hub)]

    def _joint(self, jid: int):
        """The ``*CONSTRAINED_JOINT_..._ID`` with id ``jid``, or None."""
        if not jid:
            return None
        if self._joints is None:
            self._joints = {self._id(kw, "jid"): kw for kw in self.deck.keywords
                            if isinstance(kw, ConstrainedJointKeyword) and kw.is_id}
        return self._joints.get(jid)


_READERS = {
    ConstrainedNodalRigidBodyKeyword: "rigid_body",
    ConstrainedExtraNodesNodeKeyword: "extra_nodes",
    ConstrainedExtraNodesSetKeyword: "extra_nodes",
    ConstrainedRigidBodiesKeyword: "merge",
    ConstrainedInterpolationKeyword: "interpolation",
    ConstrainedSpotweldKeyword: "weld",
    ConstrainedJointKeyword: "joint",
    ConstrainedJointStiffnessKeyword: "stiffness",
}
