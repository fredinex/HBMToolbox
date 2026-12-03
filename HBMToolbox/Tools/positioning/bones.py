"""HBMToolbox.Tools.positioning.bones -- move the bones of a muscle-aware model.

Step 2 of the soft-tissue positioning (``scripts/positionSoftTissue.py``): the bones
are moved rigidly by the joint angles of a pose; the soft tissue is left where it is
(later steps move it). Three pieces:

* :func:`attach_tree` adds a separate PRIMER tree file to a deck that has none.
* :func:`parse_pose` turns the ``[pose]`` table of the anatomy file into the joint
  parameter vector of a :class:`~HBMToolbox.Tools.positioning.kinematics.Kinematics`.
* :func:`pose_bones` solves the *followers* (``[[follower]]``: an assembly whose angle
  is whatever keeps a tendon or ligament at its length -- the patella follows the knee
  keeping the patellar tendon length), moves the bone nodes and returns a
  :class:`BonePose`.

A follower is a **distance coupling**: it keeps the distance of the part's two
attachment centroids, not a curved length and not the orientation of the attachment
faces. Of several angles that keep the distance the one nearest 0 wins (continuous
with the reference). ``FollowerResult.turn`` says how far the chord turns against the
two bones (the angle between the posed chord and the reference chord carried by each);
more than 30 degrees is warned, because the part between them then has to shear or turn
inside out.

Pose angles are in degrees. The angle of a 1-dof assembly (a hinge) is a plain
number or ``{hinge = 30}``. A multi-dof assembly takes ``{X = .., Y = .., Z = ..}``
(the names :class:`Kinematics` reports for it, in the order of its dof digits).
Convention caveat, as in :mod:`~HBMToolbox.Tools.positioning.kinematics`: the angles
of a multi-dof joint are intrinsic Euler angles applied in dof-digit order; that is
our convention and not yet pinned against PRIMER. Unlisted dofs stay 0 (the model as
read is the reference pose); the six root dofs always stay 0.

Only nodes of the parts of :attr:`Anatomy.bones` move, each by the transform of the
assembly that owns it. An assembly may also carry flesh; those nodes are
*not* moved here and are counted per assembly (:attr:`BonePose.flesh_nodes`).
A bone no assembly owns is reported and left in place.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..._arrays import in_sorted, sorted_unique
from ..report import Skip
from .anatomy import Anatomy, AnatomySpec, NodeCoordinates, attachment_nodes
from .apply import apply_posture
from .kinematics import Kinematics
from .tree import AssemblyTree


def _optimize():
    """scipy.optimize, imported on first use (the Tools package must not pull scipy in)."""
    import scipy.optimize
    return scipy.optimize

__all__ = ["attach_tree", "parse_pose", "pose_bones", "bone_transform",
           "BonePose", "AssemblyAngles", "FollowerResult"]

#: The grid (degrees) a follower's length error is scanned on before it is refined.
_SCAN_STEP = 1.0
#: Relative length error counted as "the length is kept".
_LENGTH_TOL = 1e-9
#: Degrees the follower's chord may turn against one of its bones before it is warned.
_TURN_WARN = 30.0


# -- the tree file ---------------------------------------------------------------

def attach_tree(deck, path: str | Path):
    """Add the PRIMER keywords of the tree file ``path`` to ``deck``.

    For a model whose tree lives in a file of its own (the usual case for a PRIMER-saved model).
    Only the tree keywords (``*DUMMY_START`` ... ``*DUMMY_END`` and what lies between)
    are taken; anything else in the file is ignored. They go into the deck's master
    file, after the model, where PRIMER puts them.

    Returns the deck's :class:`~HBMToolbox.DynaParser.model.primer.PrimerTreeFile`.

    Raises
    ------
    ValueError
        If the deck already has a tree, or the file holds none.
    FileNotFoundError
        If the file does not exist.
    """
    from ... import DynaParser
    from ...DynaParser.model.primer import primer_keywords

    path = Path(path)
    if deck.have_primer_treefile():
        raise ValueError("the deck already carries a PRIMER tree; refusing to add "
                         f"{path} to it (remove one of the two)")
    if not path.is_file():
        raise FileNotFoundError(f"tree file not found: {path}")
    keywords = primer_keywords(DynaParser.read(path))
    if not keywords:
        raise ValueError(f"{path} holds no PRIMER tree keywords (*DUMMY_START, *ASSEMBLY ...)")
    master = deck.includes.master if getattr(deck, "includes", None) is not None else None
    for kw in keywords:
        deck.add(kw)
        if master is not None:
            deck.move(kw, master)
    return deck.get_primer_treefile()


# -- the pose ---------------------------------------------------------------------

@dataclass
class AssemblyAngles:
    """The angles one assembly ended up with, in degrees."""

    label: int
    title: str
    dofs: dict[str, float]
    source: str = "pose"          # "pose", "follower" or "rest"

    def to_dict(self) -> dict:
        return {"label": self.label, "title": self.title,
                "dofs": {k: float(v) for k, v in self.dofs.items()}, "source": self.source}


def _titles(tree: AssemblyTree) -> dict[int, str]:
    return {label: str(kw.title or "").strip() for label, kw in tree.assemblies.items()}


def _resolve_assembly(tree: AssemblyTree, kin: Kinematics, key, where: str,
                      *, need_dofs: bool = True) -> int:
    """An assembly label from a label (int or numeric string) or an exact title."""
    titles = _titles(tree)
    options = ", ".join(f"{lab} {titles[lab]!r}" for lab in tree.order()
                        if lab in kin.joints and kin.joints[lab].n_dof)
    label = None
    if isinstance(key, bool):
        raise ValueError(f"{where}: {key!r} is not an assembly")
    if isinstance(key, int) or (isinstance(key, str) and re.fullmatch(r"\s*\d+\s*", key)):
        label = int(key)
        if label not in tree.assemblies:
            raise ValueError(f"{where}: no assembly with label {label}; "
                             f"options with free dofs: {options}")
    elif isinstance(key, str):
        hits = [lab for lab, t in titles.items() if t.casefold() == key.strip().casefold()]
        if not hits:
            raise ValueError(f"{where}: no assembly titled {key!r}; "
                             f"options with free dofs: {options}")
        if len(hits) > 1:
            raise ValueError(f"{where}: title {key!r} names several assemblies {sorted(hits)}; "
                             "use the label")
        label = hits[0]
    else:
        raise ValueError(f"{where}: {key!r} is neither an assembly label nor a title")
    if need_dofs and (label not in kin.joints or not kin.joints[label].n_dof):
        raise ValueError(f"{where}: assembly {label} {titles[label]!r} has no free angle "
                         f"(a root or a locked hinge); options with free dofs: {options}")
    return label


def parse_pose(kin: Kinematics, tree: AssemblyTree, pose: dict | None
               ) -> tuple[np.ndarray, list[Skip]]:
    """The parameter vector of a ``[pose]`` table, and the out-of-bounds warnings.

    Keys are an assembly label (int or numeric string) or title (exact,
    case-insensitive). A value is a number (only for a 1-dof assembly) or a table
    ``{dof name = degrees}`` with the names ``kin.joints[label].names`` (``X``/``Y``/
    ``Z`` or ``hinge``, case-insensitive). Dofs not mentioned stay 0. For a multi-dof
    joint the angles are intrinsic Euler angles in dof-digit order (a convention not
    yet pinned against PRIMER). Angles outside the joint's bounds are kept and
    reported, not clipped.

    Raises
    ------
    ValueError
        For an unknown assembly or dof name, a number for a multi-dof joint, an
        assembly with no free angle, or a value that is not a number; the message
        names the options.
    """
    q = kin.zeros()
    warnings: list[Skip] = []
    seen: dict[int, object] = {}
    for key, value in (pose or {}).items():
        where = f"[pose] {key!r}"
        label = _resolve_assembly(tree, kin, key, where)
        if label in seen:
            raise ValueError(f"{where}: assembly {label} is listed twice")
        seen[label] = key
        joint = kin.joints[label]
        names = list(joint.names)
        if isinstance(value, dict):
            by_name = {n.casefold(): i for i, n in enumerate(names)}
            items = []
            for dof, deg in value.items():
                i = by_name.get(str(dof).casefold())
                if i is None:
                    raise ValueError(f"{where}: assembly {label} has no dof {dof!r}; "
                                     f"options: {names}")
                items.append((i, dof, deg))
        else:
            if joint.n_dof != 1:
                raise ValueError(f"{where}: assembly {label} has {joint.n_dof} dofs {names}; "
                                 "give a table such as "
                                 "{" + ", ".join(f"{n} = 0.0" for n in names) + "}, not a number")
            items = [(0, names[0], value)]
        cols = kin.columns(label)
        for i, dof, deg in items:
            if isinstance(deg, bool) or not isinstance(deg, (int, float)) or not math.isfinite(deg):
                raise ValueError(f"{where}: dof {dof!r} needs an angle in degrees, got {deg!r}")
            q[cols[i]] = float(deg)
            lo, hi = joint.limits[i]
            if deg < lo - 1e-9 or deg > hi + 1e-9:
                warnings.append(Skip(f"assembly {label} {_titles(tree)[label]!r} {names[i]}",
                                     f"{float(deg):g} deg is outside its bounds "
                                     f"[{lo:g}, {hi:g}] (kept, not clipped)"))
    return q, warnings


# -- followers --------------------------------------------------------------------

@dataclass
class FollowerResult:
    """One solved ``[[follower]]``: an assembly turned to keep a soft part's length."""

    assembly: int
    title: str
    part: int
    part_title: str
    bones: tuple[str, str]
    angle: float
    reference_length: float
    achieved_length: float
    converged: bool = True
    #: degrees between the posed chord of the two attachment centroids and the reference
    #: chord carried by each of the two bones: how far the part turns against them
    turn: tuple[float, float] = (0.0, 0.0)

    @property
    def error(self) -> float:
        """Achieved minus reference length."""
        return self.achieved_length - self.reference_length

    def to_dict(self) -> dict:
        return {"assembly": self.assembly, "title": self.title, "part": self.part,
                "part_title": self.part_title, "bones": list(self.bones),
                "angle": float(self.angle), "reference_length": float(self.reference_length),
                "achieved_length": float(self.achieved_length),
                "converged": bool(self.converged), "turn": [float(t) for t in self.turn]}


def _soft_part(anatomy: Anatomy, ref, where: str) -> int:
    """A tendon or ligament part from an id or an exact title."""
    soft = [p for p in sorted(anatomy.classes) if anatomy.classes[p] in ("tendon", "ligament")]
    if isinstance(ref, int) and not isinstance(ref, bool) or (
            isinstance(ref, str) and re.fullmatch(r"\s*\d+\s*", ref)):
        pid = int(ref)
        if pid not in soft:
            raise ValueError(f"{where}: part {pid} is not a tendon or ligament; "
                             f"options: {[anatomy._name(p) for p in soft]}")
        return pid
    if not isinstance(ref, str):
        raise ValueError(f"{where}: {ref!r} is neither a part id nor a title")
    hits = [p for p in soft if anatomy.titles.get(p, "") == ref.strip()]
    if not hits:
        raise ValueError(f"{where}: no tendon or ligament titled {ref!r}; "
                         f"options: {[anatomy._name(p) for p in soft]}")
    if len(hits) > 1:
        raise ValueError(f"{where}: title {ref!r} names several parts {hits}; use the id")
    return hits[0]


def _solve_angle(length_at, lo: float, hi: float, target: float
                 ) -> tuple[float, bool]:
    """The angle in ``[lo, hi]`` with ``length_at(angle) == target``.

    The interval is scanned on a 1-degree grid for sign changes of the error, each
    refined with ``brentq``; of several roots the one nearest 0 wins (the pose stays
    continuous with the reference). With none, the angle minimising the error, and
    ``False``.
    """
    n = max(int(math.ceil((hi - lo) / _SCAN_STEP)), 1)
    grid = np.linspace(lo, hi, n + 1)
    err = np.array([length_at(a) - target for a in grid])
    tol = _LENGTH_TOL * max(target, 1e-300)
    roots = [float(a) for a, e in zip(grid, err, strict=True) if abs(e) <= tol]
    for k in range(n):
        if abs(err[k]) > tol and abs(err[k + 1]) > tol and err[k] * err[k + 1] < 0:
            root = _optimize().brentq(lambda a: length_at(a) - target, grid[k], grid[k + 1],
                                      xtol=1e-12, rtol=1e-14, maxiter=200)
            roots.append(float(root))
    if roots:
        return min(roots, key=abs), True
    best = int(np.argmin(np.abs(err)))
    a, b = grid[max(best - 1, 0)], grid[min(best + 1, n)]
    res = _optimize().minimize_scalar(lambda a: abs(length_at(a) - target), bounds=(a, b),
                          method="bounded", options={"xatol": 1e-10})
    return float(res.x), False


# -- the result -------------------------------------------------------------------

@dataclass
class BonePose:
    """What :func:`pose_bones` did. See the module docstring."""

    kinematics: Kinematics
    q: np.ndarray
    posture: object
    angles: dict[int, AssemblyAngles] = field(default_factory=dict)
    followers: list[FollowerResult] = field(default_factory=list)
    nodes_moved: int = 0
    bone_owner: dict[str, int] = field(default_factory=dict)
    bone_nodes: dict[str, int] = field(default_factory=dict)
    flesh_nodes: dict[int, int] = field(default_factory=dict)
    warnings: list[Skip] = field(default_factory=list)
    #: every node's coordinates before the bones moved: the one reference state the
    #: soft-tissue steps map from, however they are split into calls
    reference: NodeCoordinates | None = field(default=None, repr=False)
    #: what earlier :func:`~HBMToolbox.Tools.positioning.soft_tissue.map_soft_tissue`
    #: calls asked for, per item ``(node ids, coordinates, exact)``: a node shared with
    #: an item of a later call is resolved against them
    soft_proposals: dict = field(default_factory=dict, repr=False)

    def transform(self, bone_name: str) -> tuple[np.ndarray, np.ndarray]:
        """``(R, t)`` of a bone (identity for an unowned bone)."""
        return bone_transform(self, bone_name)

    def summary(self) -> str:
        """A readable report of the posed bones."""
        out = ["Bone pose", f"  {self.nodes_moved} bone nodes moved"]
        out.append(f"\nAngles ({len(self.angles)} assemblies with free dofs)")
        for a in self.angles.values():
            dofs = ", ".join(f"{k} {v:.6g}" for k, v in a.dofs.items())
            out.append(f"  {a.label} {a.title}: {dofs}  [{a.source}]")
        if self.followers:
            out.append(f"\nFollowers ({len(self.followers)})")
            for f in self.followers:
                out.append(f"  {f.assembly} {f.title} follows {f.part} {f.part_title} "
                           f"({f.bones[0]} - {f.bones[1]}): angle {f.angle:.6g}, length "
                           f"{f.achieved_length:.9g} vs {f.reference_length:.9g} "
                           f"(error {f.error:+.3g}), turns {f.turn[0]:.1f} / {f.turn[1]:.1f} deg"
                           + ("" if f.converged else "  NO ROOT"))
        out.append("\nBones")
        for name, owner in sorted(self.bone_owner.items()):
            who = f"assembly {owner}" if owner else "no assembly (not moved)"
            out.append(f"  {name}: {self.bone_nodes.get(name, 0)} nodes, {who}")
        flesh = {k: v for k, v in self.flesh_nodes.items() if v}
        if flesh:
            out.append("\nNon-bone nodes the assemblies carry (not moved in this step)")
            titles = {a.label: a.title for a in self.angles.values()}
            for label, n in sorted(flesh.items()):
                out.append(f"  assembly {label} {titles.get(label, '')}".rstrip() + f": {n}")
        out.append(f"\nWarnings ({len(self.warnings)})")
        out.extend(f"  {w}" for w in self.warnings)
        return "\n".join(out)

    def to_dict(self) -> dict:
        """A JSON-serialisable description of the result."""
        return {"q": [float(v) for v in self.q],
                "dof_names": list(self.kinematics.dof_names),
                "angles": {str(k): a.to_dict() for k, a in sorted(self.angles.items())},
                "followers": [f.to_dict() for f in self.followers],
                "nodes_moved": int(self.nodes_moved),
                "bone_owner": {k: int(v) for k, v in self.bone_owner.items()},
                "bone_nodes": {k: int(v) for k, v in self.bone_nodes.items()},
                "flesh_nodes": {str(k): int(v) for k, v in sorted(self.flesh_nodes.items())},
                "warnings": [{"what": w.what, "why": w.why} for w in self.warnings]}


def bone_transform(bone_pose: BonePose, bone_name: str) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` with which the bone ``bone_name`` moved: ``x' = R x + t``.

    The transform of the assembly that owns the bone; identity for a bone no assembly
    owns. Later steps carry the soft tissue attached to a bone with it.

    Raises
    ------
    KeyError
        For a name that is not a bone of the anatomy.
    """
    if bone_name not in bone_pose.bone_owner:
        raise KeyError(f"no bone named {bone_name!r}; bones: {sorted(bone_pose.bone_owner)}")
    owner = bone_pose.bone_owner[bone_name]
    if not owner:
        return np.eye(3), np.zeros(3)
    return bone_pose.posture.transform(owner)


# -- the step ----------------------------------------------------------------------

def _dummy_label(deck, value) -> int | None:
    """A ``*DUMMY_START`` label from an id, a numeric string or a dummy title."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    if isinstance(value, str):
        tree = deck.get_primer_treefile()
        hits = [d.label for d in (tree.dummies if tree else [])
                if str(getattr(d, "title", "") or "").strip().casefold()
                == value.strip().casefold()]
        if len(hits) == 1:
            return int(hits[0])
        raise ValueError(f"dummy {value!r}: {'no' if not hits else 'several'} dummy of that title")
    raise ValueError(f"dummy {value!r} is neither a label nor a title")


def pose_bones(deck, anatomy: Anatomy, spec: AnatomySpec, *, dummy=None) -> BonePose:
    """Pose the bones of ``deck`` by ``spec.pose`` and ``spec.followers``.

    Builds the tree and its kinematics from the deck's PRIMER tree (see
    :func:`attach_tree`), sets the angles of ``spec.pose``, solves the followers
    (parents first), then moves the nodes of every bone part rigidly with the
    posture of the assembly that owns them. Soft tissue is not touched. The deck is
    changed in place.

    Parameters
    ----------
    deck, anatomy, spec
        The model, :func:`~HBMToolbox.Tools.positioning.anatomy.discover` 's result for
        it, and the anatomy file.
    dummy : int or str, optional
        The ``*DUMMY_START`` to use; defaults to ``spec.tree['dummy']``, then to the
        only dummy.

    Raises
    ------
    ValueError
        For a bad pose or follower (see :func:`parse_pose`), or a deck without tree.
    """
    label = _dummy_label(deck, dummy if dummy is not None else (spec.tree or {}).get("dummy"))
    tree = AssemblyTree(deck, dummy=label)
    kin = Kinematics(tree)
    titles = _titles(tree)
    warnings: list[Skip] = [Skip(f"tree: {s.what}", s.why) for s in tree.skips()
                            if "carried by no assembly" not in s.why]
    warnings += [Skip(f"kinematics: {s.what}", s.why) for s in kin.skipped]

    q, bounds_warnings = parse_pose(kin, tree, spec.pose)
    warnings += bounds_warnings
    posed = {_resolve_assembly(tree, kin, k, "[pose]") for k in (spec.pose or {})}

    # the bones: nodes, owners ------------------------------------------------------
    graph = deck.graph
    bone_nodes: dict[str, np.ndarray] = {}
    for name, pids in anatomy.bones.items():
        if pids:
            nodes, _ = graph.part_node_pairs(pids)
            bone_nodes[name] = sorted_unique(np.asarray(nodes, dtype=np.int64))
        else:
            bone_nodes[name] = np.empty(0, dtype=np.int64)
    bone_owner: dict[str, int] = {}
    for name, nodes in bone_nodes.items():
        owners = tree.owner_of(nodes)
        held = owners[owners > 0]
        if len(held):
            labels = sorted_unique(held)
            counts = np.bincount(np.searchsorted(labels, held))
            bone_owner[name] = int(labels[np.argmax(counts)])
        else:
            bone_owner[name] = 0
        if bone_owner[name] == 0:
            warnings.append(Skip(f"bone {name!r}", "no assembly owns it; not moved"))
        elif len(held) < len(nodes):
            warnings.append(Skip(f"bone {name!r}", f"{len(nodes) - len(held)} of {len(nodes)} "
                                                   "nodes belong to no assembly; not moved"))
        if len(set(held.tolist())) > 1:
            warnings.append(Skip(f"bone {name!r}", "its nodes belong to several assemblies "
                                                   f"{sorted(set(held.tolist()))}; each moves "
                                                   "with its own"))

    # followers ----------------------------------------------------------------------
    pending = []
    for i, f in enumerate(spec.followers, 1):
        where = f"[[follower]] #{i}"
        asm = _resolve_assembly(tree, kin, f["assembly"], where)
        if kin.joints[asm].n_dof != 1:
            raise ValueError(f"{where}: assembly {asm} {titles[asm]!r} has "
                             f"{kin.joints[asm].n_dof} dofs; a follower needs exactly one")
        if asm in posed:
            raise ValueError(f"{where}: assembly {asm} {titles[asm]!r} is both in [pose] "
                             "and a follower")
        if any(asm == p[0] for p in pending):
            raise ValueError(f"{where}: assembly {asm} {titles[asm]!r} follows two parts")
        pid = _soft_part(anatomy, f["keep_length"], where)
        groups = attachment_nodes(a for a in anatomy.attachments if a.part == pid)
        if len(groups) != 2:
            raise ValueError(f"{where}: {anatomy._name(pid)} is attached to {len(groups)} "
                             f"bone(s) {sorted(groups)}; a follower needs exactly two")
        pending.append((asm, pid, sorted(groups), groups))

    results: list[FollowerResult] = []
    for asm, pid, names, groups in sorted(pending, key=lambda p: tree.depth(p[0])):
        ends = []
        for name in names:
            xyz, found = deck.geometry.coordinates_of(groups[name], missing="mask")
            ends.append((name, xyz[found]))
        if any(not len(x) for _, x in ends):
            warnings.append(Skip(f"follower {titles[asm]!r}",
                                 f"attachment nodes of {anatomy._name(pid)} are not in the deck; "
                                 "left at 0"))
            continue
        owners = [bone_owner[n] for n, _ in ends]
        if 0 in owners:
            warnings.append(Skip(f"follower {titles[asm]!r}",
                                 f"a bone of {anatomy._name(pid)} is owned by no assembly; "
                                 "left at 0"))
            continue
        cents = [x.mean(axis=0) for _, x in ends]
        ref_len = float(np.linalg.norm(cents[0] - cents[1]))
        col = int(kin.columns(asm)[0])
        lo, hi = (float(v) for v in kin.joints[asm].limits[0])

        def length_at(angle, _q=q, _col=col, _owners=owners, _cents=cents):
            trial = _q.copy()
            trial[_col] = angle
            post = kin.forward(trial)
            a = post.move(_owners[0], _cents[0][None, :])[0]
            b = post.move(_owners[1], _cents[1][None, :])[0]
            return float(np.linalg.norm(a - b))

        def turn_at(angle, _q=q, _col=col, _owners=owners, _cents=cents):
            """Degrees the posed chord turns against each bone's carried reference chord."""
            trial = _q.copy()
            trial[_col] = angle
            post = kin.forward(trial)
            a = post.move(_owners[0], _cents[0][None, :])[0]
            b = post.move(_owners[1], _cents[1][None, :])[0]
            chord = b - a
            out = []
            for o in _owners:
                r_, _ = post.transform(o)
                c0 = r_ @ (_cents[1] - _cents[0])
                cos = float(chord @ c0) / max(float(np.linalg.norm(chord) * np.linalg.norm(c0)),
                                              1e-300)
                out.append(math.degrees(math.acos(min(1.0, max(-1.0, cos)))))
            return out[0], out[1]

        angle, ok = _solve_angle(length_at, lo, hi, ref_len)
        q[col] = angle
        got = length_at(angle)
        turn = turn_at(angle)
        results.append(FollowerResult(asm, titles[asm], pid, anatomy.titles.get(pid, ""),
                                      (names[0], names[1]), angle, ref_len, got, ok, turn))
        if max(turn) > _TURN_WARN:
            warnings.append(Skip(f"follower {titles[asm]!r}",
                                 f"{anatomy._name(pid)} keeps its length but turns "
                                 f"{turn[0]:.1f} deg against {names[0]} and {turn[1]:.1f} deg "
                                 f"against {names[1]}: only the distance of its attachment "
                                 "centroids is kept, not their orientation; expect a distorted "
                                 "or inverted mesh"))
        if not ok:
            warnings.append(Skip(f"follower {titles[asm]!r}",
                                 f"no angle in [{lo:g}, {hi:g}] gives {anatomy._name(pid)} its "
                                 f"length {ref_len:.6g}; took the closest, {angle:.6g} deg "
                                 f"(length {got:.6g})"))

    posture = kin.forward(q)

    # move the bone nodes --------------------------------------------------------------
    all_ids = (np.concatenate(list(bone_nodes.values())) if bone_nodes
               else np.empty(0, dtype=np.int64))
    all_ids = sorted_unique(all_ids) if len(all_ids) else all_ids
    owners = tree.owner_of(all_ids)
    keep = owners > 0
    ids, owners = all_ids[keep], owners[keep]
    reference = NodeCoordinates(deck)
    xyz, found = deck.geometry.coordinates_of(ids, missing="mask")
    ids, owners, xyz = ids[found], owners[found], xyz[found]
    moved = apply_posture(deck, posture, ids, owners, xyz)

    # what else the assemblies carry ------------------------------------------------------
    owned, owner = tree.ownership()
    is_bone = in_sorted(owned, all_ids) if len(all_ids) else np.zeros(len(owned), dtype=bool)
    flesh = {int(lab): int(np.count_nonzero((owner == lab) & ~is_bone)) for lab in tree.order()}

    angles = {}
    follows = {r.assembly for r in results}
    for lab in tree.order():
        joint = kin.joints.get(lab)
        if joint is None or not joint.n_dof:
            continue
        src = "follower" if lab in follows else ("pose" if lab in posed else "rest")
        angles[lab] = AssemblyAngles(lab, titles[lab], {
            n: float(v) for n, v in zip(joint.names, q[kin.columns(lab)], strict=True)}, src)

    return BonePose(kinematics=kin, q=q, posture=posture, angles=angles, followers=results,
                    nodes_moved=int(moved), bone_owner=bone_owner,
                    bone_nodes={k: int(len(v)) for k, v in bone_nodes.items()},
                    flesh_nodes=flesh, warnings=warnings, reference=reference)
