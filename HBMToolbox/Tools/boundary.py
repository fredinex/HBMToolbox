"""What the boundary and initial conditions of a deck act on, and in which direction.

A ``*BOUNDARY_SPC_SET`` says "set 12, coordinate system 3, 1 0 1"; what one wants to know is
*which nodes are held, and along what*. :func:`conditions` answers that for every condition
of a deck, :func:`conditions_of` for one keyword -- also one that is not in the deck (yet),
such as a copy being edited. The answer is plain data for a viewer to draw symbols from
(:mod:`HBMToolbox.GlView.symbols`) or a report to list: node sets expanded, local systems
and ``*DEFINE_VECTOR`` s turned into global directions, ``&parameters`` resolved.

Covered:

``"spc"``
    ``*BOUNDARY_SPC_NODE`` / ``_SET``: one condition per row.
``"motion"``
    ``*BOUNDARY_PRESCRIBED_MOTION_NODE`` / ``_SET`` / ``_RIGID`` / ``_RIGID_LOCAL`` and
    ``*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY``.
``"initial"``
    ``*INITIAL_VELOCITY``, ``_NODE``, ``_RIGID_BODY`` and ``_GENERATION``;
    ``*INITIAL_FOAM_REFERENCE_GEOMETRY``; ``*INITIAL_STRESS_...`` / ``*INITIAL_STRAIN_...`` of
    beams, shells and solids, all of one keyword as one condition.

What cannot be worked out -- a set the deck does not define, a box, a code not modelled --
leaves a condition without marks and says why in :attr:`Condition.notes`;
:func:`unread` names the conditions of a deck that the parser does not read at all.

Examples
--------
>>> from HBMToolbox.DynaParser import read_string
>>> deck = read_string('''*KEYWORD
... *NODE
...        1             0.0             0.0             0.0
...        2            10.0             0.0             0.0
... *BOUNDARY_SPC_NODE
...          1         0         1         1         1
... *INITIAL_VELOCITY_NODE
...          2       0.0       0.0      -5.0
... *END
... ''')
>>> for c in conditions(deck):
...     print(c.label, c.nodes.tolist(), [m.shape for m in c.marks])
node 1: X Y Z fixed [1] ['fixed', 'fixed', 'fixed']
node 2: velocity 5 [2] ['velocity']
>>> c.marks[0].direction.tolist()
[[0.0, 0.0, -5.0]]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..DynaParser.keywords.boundary import (
    BoundaryPrescribedFinalGeometryKeyword,
    BoundaryPrescribedMotionKeyword,
    BoundarySpcKeyword,
)
from ..DynaParser.keywords.define import DefineVectorKeyword, DefineVectorNodesKeyword
from ..DynaParser.keywords.initial import (
    InitialFoamReferenceGeometryKeyword,
    InitialVelocityGenerationKeyword,
    InitialVelocityKeyword,
    InitialVelocityNodeKeyword,
    InitialVelocityRigidBodyKeyword,
)
from .orientation import coordinate_system

__all__ = ["KINDS", "Condition", "Mark", "conditions", "conditions_of", "is_condition", "unread"]

#: The kinds of condition, and what to call them.
KINDS = {"spc": "Constraints", "motion": "Prescribed motions", "initial": "Initial conditions",
         "constrained": "Connections"}                   # HBMToolbox.Tools.constraints

_AXES = np.eye(3)
_NAMES = ("X", "Y", "Z")
_VAD = {0: "velocity", 1: "acceleration", 2: "displacement", 3: "velocity by displacement",
        4: "relative displacement"}
_VELOCITY = ("vx", "vy", "vz")
_SPIN = ("vxr", "vyr", "vzr")


@dataclass
class Mark:
    """One thing to draw at every node of a condition.

    ``shape``: ``"fixed"`` / ``"fixed_turn"`` (a held translation / rotation), ``"moved"`` /
    ``"turned"`` (a prescribed one), ``"velocity"`` / ``"spin"`` (an initial one), or ``"to"``
    (a position the node goes to); :mod:`~HBMToolbox.Tools.constraints` has ``"hinge"``,
    ``"slide"`` and ``"ball"`` for what a joint leaves free. ``direction`` is global: ``(3,)``
    for all nodes or ``(n, 3)`` for each; of unit length, with its magnitude for a velocity or
    spin, and the position itself for ``"to"``.
    """

    shape: str
    direction: np.ndarray


@dataclass
class Condition:
    """One boundary or initial condition, resolved (see :func:`conditions`).

    ``keyword`` is the card and ``row`` the row of its table (None: it has none).
    ``nodes`` are the nodes it acts on. With ``body`` they move as one rigid body and one
    symbol in their middle says it all. ``elements`` is ``(family, ids)`` for a state given
    per element (``"beam"``, ``"shell"``, ``"solid"``, or ``None`` with no ids). ``hub``: the
    nodes are tied to the middle of these (see :mod:`~HBMToolbox.Tools.constraints`).
    """

    kind: str
    keyword: object
    row: int | None
    label: str
    nodes: np.ndarray
    marks: list[Mark] = field(default_factory=list)
    body: bool = False
    elements: tuple | None = None
    notes: list[str] = field(default_factory=list)
    hub: np.ndarray | None = None

    def text(self) -> str:
        """The label, with what could not be worked out."""
        return self.label + (f" ({'; '.join(self.notes)})" if self.notes else "")


def is_condition(keyword) -> bool:
    """Whether :func:`conditions_of` knows this keyword."""
    return isinstance(keyword, tuple(_READERS)) or _state_family(keyword) is not None


def conditions(deck) -> list[Condition]:
    """Every boundary and initial condition of ``deck``, in the order of its cards."""
    out: list[Condition] = []
    states: dict[str, list] = {}
    reader = _Reader(deck)
    for kw in deck.keywords:
        if _state_family(kw) is not None:
            states.setdefault(kw.name.upper(), []).append(kw)
        else:
            out += reader.read(kw)
    return out + [reader.state(cards) for cards in states.values()]


def conditions_of(deck, keyword) -> list[Condition]:
    """The conditions ``keyword`` sets, its ids looked up in ``deck``; it need not be one of
    the deck's. An empty list for any other keyword (:func:`is_condition`)."""
    reader = _Reader(deck)
    return [reader.state([keyword])] if _state_family(keyword) is not None else \
        reader.read(keyword)


def unread(deck) -> list[str]:
    """Names of the boundary and initial keywords in ``deck`` that the parser does not model,
    and that are therefore missing from :func:`conditions`."""
    return [n for n in deck.unsupported_names
            if n.upper().startswith(("*BOUNDARY_SPC", "*BOUNDARY_PRESCRIBED", "*INITIAL_"))]


def _state_family(kw) -> str | None:
    """``"shell"`` for ``*INITIAL_STRESS_SHELL_SET`` and its like, None for anything else."""
    name = getattr(kw, "name", "").upper()
    for head in ("*INITIAL_STRESS_", "*INITIAL_STRAIN_"):
        if name.startswith(head):
            family = name[len(head):].split("_")[0].lower()
            return family if family in ("beam", "shell", "solid") else None
    return None


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, dtype=float)
    size = float(np.linalg.norm(v))
    return v / size if np.isfinite(size) and size > 0 else None


class _Reader:
    """Reads cards against one deck; what it looked up is kept for the next card."""

    def __init__(self, deck) -> None:
        self.deck = deck
        self._systems: dict[int, np.ndarray | str] = {}
        self._rigid_sets: dict[int, int] | None = None
        self._table: tuple | None = None

    def read(self, kw) -> list[Condition]:
        for cls, method in _READERS.items():
            if isinstance(kw, cls):
                return getattr(self, method)(kw)
        return []

    # -- numbers and ids ------------------------------------------------------------------

    def number(self, value, default: float = 0.0) -> float:
        """A card value with its ``&parameter`` resolved, ``default`` for a blank."""
        if isinstance(value, (int, float, np.number)):
            return float(value)
        try:
            return float(self.deck.graph.value(value))
        except Exception:  # noqa: BLE001 -- blank, undefined, text: what a blank means
            return default

    def whole(self, value) -> int:
        return int(self.number(value))

    def axes(self, cid: int, notes: list) -> np.ndarray:
        """The axes of coordinate system ``cid`` as rows; the global ones, and a note, where it
        cannot be built."""
        if not cid:
            return _AXES
        if cid not in self._systems:
            try:
                self._systems[cid] = coordinate_system(self.deck, cid).axes()
            except (KeyError, ValueError, TypeError):
                self._systems[cid] = f"coordinate system {cid} cannot be built: global axes"
        found = self._systems[cid]
        if isinstance(found, str):
            notes.append(found)
            return _AXES
        return found

    def vector(self, vid: int, notes: list) -> np.ndarray | None:
        """The direction of ``*DEFINE_VECTOR[_NODES]`` ``vid``."""
        for kw in self.deck.keywords:
            if not isinstance(kw, (DefineVectorKeyword, DefineVectorNodesKeyword)) \
                    or self.whole(kw.values.get("vid")) != vid:
                continue
            if isinstance(kw, DefineVectorNodesKeyword):
                ends = self.places([self.whole(kw.values.get(n)) for n in ("nodet", "nodeh")])
                found = _unit(ends[1] - ends[0])
            else:
                tail, head = (np.array([self.number(kw.values.get(a + end)) for a in "xyz"])
                              for end in "th")
                found = _unit(head - tail)
                if found is not None:
                    found = found @ self.axes(self.whole(kw.values.get("cid")), notes)
            if found is None:
                notes.append(f"vector {vid} has no direction")
            return found
        notes.append(f"the deck has no vector {vid}")
        return None

    def nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """The deck's node ids, ascending, and their places: sorted once for all its cards."""
        if self._table is None:
            ids, xyz = self.deck.geometry.node_coordinate_table()
            order = np.argsort(ids, kind="stable")
            self._table = ids[order], xyz[order]
        return self._table

    def places(self, nodes) -> np.ndarray:
        """Where ``nodes`` are, NaN for those that the deck does not define."""
        ids, xyz = self.nodes()
        nodes = np.asarray(nodes, dtype=np.int64).ravel()
        if not len(ids):
            return np.full((len(nodes), 3), np.nan)
        at = np.minimum(np.searchsorted(ids, nodes), len(ids) - 1)
        out = xyz[at].astype(float)
        out[ids[at] != nodes] = np.nan
        return out

    def known(self, nodes, notes: list) -> np.ndarray:
        """``nodes`` without those that the deck does not define, which are noted."""
        nodes = np.asarray(nodes, dtype=np.int64).ravel()
        there = np.isfinite(self.places(nodes)).all(axis=1) if len(nodes) else \
            np.zeros(0, dtype=bool)
        if not there.all():
            gone = nodes[~there]
            notes.append(f"node {gone[0]} is not in the deck" if len(gone) == 1 else
                         f"{len(gone)} nodes are not in the deck")
        return nodes[there]

    def set_members(self, sid: int, kind: str, notes: list) -> np.ndarray:
        found = self.deck.evaluate_set(sid, kind=kind)
        if found is None:
            notes.append(f"the deck has no {kind} set {sid}")
            return np.zeros(0, dtype=np.int64)
        if not found.complete:
            notes.append(f"{kind} set {sid} also selects in ways that are not expanded here")
        return np.array(sorted(int(i) for i in found.ids), dtype=np.int64)

    def node_set(self, sid: int, notes: list) -> np.ndarray:
        return self.known(self.set_members(sid, "node", notes), notes)

    def all_nodes(self) -> np.ndarray:
        return self.nodes()[0]

    def part_nodes(self, pid: int, notes: list) -> np.ndarray:
        """The nodes of a part; of a nodal rigid body, those of its set."""
        found = np.asarray(self.deck.get_part_nodes(pid), dtype=np.int64)
        if not len(found):
            if self._rigid_sets is None:
                self._rigid_sets = {
                    self.whole(kw.values.get("pid")): self.whole(kw.values.get("nsid"))
                    or self.whole(kw.values.get("pid"))
                    for kw in self.deck.filter("*CONSTRAINED_NODAL_RIGID_BODY")
                    if getattr(kw, "values", None)}
            if pid in self._rigid_sets:
                return self.node_set(self._rigid_sets[pid], notes)
            notes.append(f"part {pid} has no nodes" if self.deck.part(pid) is not None
                         else f"the deck has no part {pid}")
        return self.known(np.unique(found), notes)

    # -- constraints ----------------------------------------------------------------------

    def spc(self, kw) -> list[Condition]:
        out = []
        columns = {f.name: kw.rows.column(f.name) for f in kw.FIELDS}
        for row in range(len(kw.rows)):
            notes: list[str] = []
            ident = self.whole(columns["nid"][row])
            nodes = self.node_set(ident, notes) if kw.is_set else self.known([ident], notes)
            held = [self.whole(columns[c][row]) != 0
                    for c in ("dofx", "dofy", "dofz", "dofrx", "dofry", "dofrz")]
            cid = self.whole(columns["cid"][row])
            axes = self.axes(cid, notes)
            marks = [Mark("fixed" if i < 3 else "fixed_turn", axes[i % 3].copy())
                     for i in range(6) if held[i]]
            what = " ".join(n for i, n in enumerate((*_NAMES, "RX", "RY", "RZ")) if held[i])
            out.append(Condition(
                "spc", kw, row,
                f"{'node set' if kw.is_set else 'node'} {ident}: "
                + (f"{what} fixed" if what else "nothing fixed")
                + (f", system {cid}" if cid else ""), nodes, marks, notes=notes))
        return out

    # -- prescribed motions ---------------------------------------------------------------

    def motion(self, kw) -> list[Condition]:
        notes: list[str] = []
        name = kw.name.upper()
        ident, dof, vad = (self.whole(kw.values.get(f)) for f in ("typeid", "dof", "vad"))
        scale = self.number(kw.values.get("sf"), 1.0) or 1.0          # a blank or 0 means 1
        sign = -1.0 if scale < 0 else 1.0
        rigid = "_RIGID" in name
        if rigid:
            on, nodes = f"part {ident}", self.part_nodes(ident, notes)
        elif "_SET" in name:
            on, nodes = f"node set {ident}", self.node_set(ident, notes)
        else:
            on, nodes = f"node {ident}", self.known([ident], notes)
        axes = self.body_axes(ident, notes) if "_RIGID_LOCAL" in name else _AXES

        turned, direction, along = False, None, "?"
        if 1 <= dof <= 3:
            direction, along = axes[dof - 1], _NAMES[dof - 1]
        elif 5 <= dof <= 7:
            direction, along, turned = axes[dof - 5], "R" + _NAMES[dof - 5], True
        elif abs(dof) in (4, 8):
            vid = self.whole(kw.values.get("vid"))
            direction = self.vector(vid, notes)
            along, turned = f"vector {vid}", abs(dof) == 8
            if turned:
                along = "about " + along
        elif abs(dof) in (9, 10, 11):
            i = abs(dof) - 9
            along = f"about {_NAMES[i]} at an offset"
            centre = np.zeros(3)
            centre[(i + 1) % 3] = self.number(kw.values.get("offset1"))
            centre[(i + 2) % 3] = self.number(kw.values.get("offset2"))
            at = self.places(nodes)
            if rigid and len(at):                     # one symbol, in the middle of the body
                at = at.mean(axis=0, keepdims=True)
            around = np.cross(_AXES[i], at - centre)
            size = np.linalg.norm(around, axis=1, keepdims=True)
            direction = np.divide(around, size, out=np.zeros_like(around), where=size > 0)
            if rigid and len(at):
                direction = direction[0]
        else:
            notes.append(f"DOF {dof} is not drawn")
        marks = [] if direction is None else [
            Mark("turned" if turned else "moved", sign * np.asarray(direction, dtype=float))]
        curve = self.whole(kw.values.get("lcid"))
        return [Condition(
            "motion", kw, None,
            f"{on}: {_VAD.get(vad, f'VAD {vad}')} {along}"
            + (f", curve {curve}" if curve else "") + (f" x {scale:g}" if scale != 1 else ""),
            nodes, marks, body=rigid, notes=notes)]

    def body_axes(self, pid: int, notes: list) -> np.ndarray:
        """The local system of a rigid part, if its material names one."""
        part = self.deck.part(pid)
        material = self.deck.material(self.whole(part["mid"])) if part is not None else None
        values = getattr(material, "values", {})
        if material is not None and material.name.upper().startswith(("*MAT_RIGID", "*MAT_020")) \
                and not any(self.number(values.get(n)) for n in ("a2", "a3", "v1", "v2", "v3")):
            cid = self.whole(values.get("a1"))
            if cid:
                return self.axes(cid, notes)
        notes.append("drawn along the global axes: the body moves in its own, the principal "
                     "axes of its inertia")
        return _AXES

    def final(self, kw) -> list[Condition]:
        return [self.positions("motion", kw, kw.nodes,
                               f"final geometry {kw.values.get('bpfgid') or ''}".rstrip())]

    def foam(self, kw) -> list[Condition]:
        return [self.positions("initial", kw, kw.rows, "foam reference geometry")]

    def positions(self, kind: str, kw, table, what: str) -> Condition:
        notes: list[str] = []
        nodes = np.asarray([self.whole(v) for v in table.column("nid")], dtype=np.int64)
        goal = np.array([[self.number(v) for v in table.column(c)] for c in "xyz"],
                        dtype=float).reshape(3, -1).T
        there = self.known(nodes, notes)
        goal = goal[np.isin(nodes, there)]
        return Condition(kind, kw, None, f"{what}: {len(nodes)} node(s)", there,
                         [Mark("to", goal)] if len(there) else [], notes=notes)

    # -- initial velocities ---------------------------------------------------------------

    def _speeds(self, get, axes, suffix: str = "") -> tuple[np.ndarray, np.ndarray]:
        v = np.array([self.number(get(n + suffix)) for n in _VELOCITY])
        w = np.array([self.number(get(n + suffix)) for n in _SPIN])
        return v @ axes, w @ axes

    @staticmethod
    def _speed_marks(v, w) -> tuple[list[Mark], str]:
        marks, said = [], []
        if v.any():
            marks.append(Mark("velocity", v))
            said.append(f"velocity {np.linalg.norm(v, axis=-1).max():.4g}")
        if w.any():
            marks.append(Mark("spin", w))
            said.append(f"spin {np.linalg.norm(w, axis=-1).max():.4g}")
        return marks, ", ".join(said) or "at rest"

    def velocity(self, kw) -> list[Condition]:
        notes: list[str] = []
        sid, exempt, box = (self.whole(kw.values.get(f)) for f in ("nsid", "nsidex", "boxid"))
        axes = self.axes(self.whole(kw.values.get("icid")), notes)
        if box:
            notes.append(f"restricted to box {box}, which is not evaluated here")
        if sid:
            on, nodes = f"node set {sid}", self.node_set(sid, notes)
        else:
            on = "all nodes"
            nodes = np.zeros(0, dtype=np.int64) if box else self.all_nodes()
        out = []
        if exempt > 0:
            apart = self.node_set(exempt, notes)
            nodes = np.setdiff1d(nodes, apart)
            marks, said = self._speed_marks(*self._speeds(kw.values.get, axes, "e"))
            out.append(Condition("initial", kw, None, f"node set {exempt} (exempted): {said}",
                                 apart, marks))
        marks, said = self._speed_marks(*self._speeds(kw.values.get, axes))
        return [Condition("initial", kw, None, f"{on}: {said}", nodes, marks, notes=notes), *out]

    def velocity_rows(self, kw) -> list[Condition]:
        """``_NODE`` rows as one condition, ``_RIGID_BODY`` rows as one each."""
        columns = {f.name: kw.rows.column(f.name) for f in kw.FIELDS}
        of_parts = isinstance(kw, InitialVelocityRigidBodyKeyword)
        bodies, ids, speeds, spins, shared = [], [], [], [], []
        for row in range(len(kw.rows)):
            notes = [] if of_parts else shared
            axes = self.axes(self.whole(columns["icid"][row]), notes)
            v, w = self._speeds(lambda n, r=row: columns[n][r], axes)
            ident = self.whole(columns[kw.FIELDS[0].name][row])
            if of_parts:
                marks, said = self._speed_marks(v, w)
                bodies.append(Condition("initial", kw, row, f"part {ident}: {said}",
                                        self.part_nodes(ident, notes), marks, body=True,
                                        notes=notes))
            else:
                ids.append(ident)
                speeds.append(v)
                spins.append(w)
        if of_parts or not ids:
            return bodies
        ids = np.array(ids, dtype=np.int64)
        nodes = self.known(ids, shared)
        rows = np.isin(ids, nodes)
        marks, said = self._speed_marks(np.array(speeds)[rows], np.array(spins)[rows])
        on = f"node {ids[0]}" if len(ids) == 1 else f"{len(ids)} nodes"
        return [Condition("initial", kw, None, f"{on}: {said}", nodes, marks,
                          notes=list(dict.fromkeys(shared)))]

    def generation(self, kw) -> list[Condition]:
        notes: list[str] = []
        ident, kind = self.whole(kw.values.get("id")), self.whole(kw.values.get("styp"))
        if not ident:
            on, nodes = "all nodes", self.all_nodes()
        elif kind == 1:
            on = f"part set {ident}"
            parts = self.set_members(ident, "part", notes)
            found = [np.asarray(self.deck.get_part_nodes(int(p)), np.int64) for p in parts]
            nodes = self.known(np.unique(np.concatenate(found)) if found else [], notes)
        elif kind == 2:
            on, nodes = f"part {ident}", self.part_nodes(ident, notes)
        elif kind == 3:
            on, nodes = f"node set {ident}", self.node_set(ident, notes)
        else:
            on, nodes = f"id {ident}", np.zeros(0, dtype=np.int64)
            notes.append(f"STYP {kind} is not known")
        axes = self.axes(self.whole(kw.values.get("icid")), notes)
        shift = np.array([self.number(kw.values.get(n)) for n in _VELOCITY]) @ axes
        omega = self.number(kw.values.get("omega"))
        field_ = np.tile(shift, (len(nodes), 1))
        if omega:
            axis = np.array([self.number(kw.values.get(n)) for n in ("nx", "ny", "nz")])
            if axis[0] == -999:                        # NY and NZ are nodes on the axis
                ends = self.places([int(axis[1]), int(axis[2])])
                axis = _unit(ends[1] - ends[0])
            else:
                axis = _unit(axis @ axes)
            if axis is None:
                notes.append("the axis of rotation has no direction")
            else:
                centre = np.array([self.number(kw.values.get(n)) for n in ("xc", "yc", "zc")])
                field_ = field_ + np.cross(omega * axis, self.places(nodes) - centre)
        marks, said = self._speed_marks(field_, np.zeros(3)) if len(nodes) else ([], "nothing")
        return [Condition("initial", kw, None, f"{on}: {said}"
                          + (f", spinning at {omega:g}" if omega else ""), nodes, marks,
                          notes=notes)]

    # -- element states -------------------------------------------------------------------

    def state(self, cards: list) -> Condition:
        notes: list[str] = []
        name = cards[0].name.upper()
        family = _state_family(cards[0])
        ids = np.array([self.whole(kw.values.get("eid")) for kw in cards], dtype=np.int64)
        if name.endswith("_SET"):
            found = [self.set_members(int(s), family, notes) for s in np.unique(ids)]
            ids = np.unique(np.concatenate(found)) if found else ids[:0]
        what = "stress" if "_STRESS_" in name else "strain"
        return Condition("initial", cards[0], None, f"{what} of {len(ids)} {family}(s)",
                         np.zeros(0, dtype=np.int64), elements=(family, np.unique(ids)),
                         notes=list(dict.fromkeys(notes)))


_READERS = {
    BoundarySpcKeyword: "spc",
    BoundaryPrescribedMotionKeyword: "motion",
    BoundaryPrescribedFinalGeometryKeyword: "final",
    InitialVelocityKeyword: "velocity",
    InitialVelocityNodeKeyword: "velocity_rows",
    InitialVelocityRigidBodyKeyword: "velocity_rows",
    InitialVelocityGenerationKeyword: "generation",
    InitialFoamReferenceGeometryKeyword: "foam",
}
