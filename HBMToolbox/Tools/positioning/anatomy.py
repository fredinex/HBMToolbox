"""HBMToolbox.Tools.positioning.anatomy -- the muscle-tendon-bone structure of a model.

A human body model with separately modelled muscles, tendons, bones and ligaments
says what is attached to what only implicitly: a tendon shares nodes with its muscle,
and is tied to a bone by a ``*CONTACT_TIED_*`` card; 1-D elements (fibres) sit on a
muscle's surface. Positioning the soft tissue needs that structure, so this module
reads it back out of the deck.

The user describes the *naming* of their model in a small TOML "anatomy file"
(:class:`AnatomySpec`: which parts are bones, muscles, tendons, ligaments, fibres);
:func:`discover` does the rest and returns an :class:`Anatomy` -- the muscle units,
their attachments to bones, the ligaments' bones and the fibres of every unit --
together with the list of everything it could not decide (:attr:`Anatomy.warnings`,
:attr:`Anatomy.skipped`). Nothing is guessed: a part that two classes claim is a
conflict, a contact side that cannot be resolved is a :class:`~HBMToolbox.Tools.report.Skip`.

Nothing is moved by this module.

The work is vectorised over ``(node, part)`` pair arrays
(:meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.part_node_pairs`), so a model of
a million elements costs a few sorts, not a loop over its elements.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..._arrays import in_sorted, sorted_unique
from ...DynaParser.keywords.contact import ContactKeyword
from .._faces import solid_corners
from ..kriging import contact_label, contact_side_nodes, contact_side_resolvable
from ..report import Skip

CLASSES = ("bone", "muscle", "tendon", "ligament", "fibre", "other")
_SELECTOR_KEYS = ("titles", "ids", "exclude_titles", "exclude_ids")
_SPEC_SECTIONS = ("classify", "bones", "tree", "joint", "pose", "follower", "attachments")
_FOLLOWER_KEYS = ("assembly", "keep_length")
#: ``[attachments]``: which tied soft nodes count as attached (see :func:`discover`)
_ATTACH_KEYS = ("max_distance", "distance_factor", "surface_only")
_ATTACH_DEFAULT = {"max_distance": None, "distance_factor": 0.5, "surface_only": True}


# -- the specification --------------------------------------------------------

def _id_list(values, where: str) -> list[tuple[int, int]]:
    """``[3, "10-20", "7"]`` -> inclusive ``(low, high)`` ranges."""
    if isinstance(values, (int, str)) and not isinstance(values, bool):
        values = [values]
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{where}: expected a list of ids or 'a-b' ranges, got {values!r}")
    out = []
    for v in values:
        if isinstance(v, bool):
            raise ValueError(f"{where}: {v!r} is not an id")
        if isinstance(v, int):
            out.append((v, v))
            continue
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", v) if isinstance(v, str) else None
        if not m:
            raise ValueError(f"{where}: {v!r} is not an id or an 'a-b' range")
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        if hi < lo:
            raise ValueError(f"{where}: range {v!r} runs backwards")
        out.append((lo, hi))
    return out


def _regex_list(values, where: str) -> list[re.Pattern]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{where}: expected a list of regular expressions, got {values!r}")
    out = []
    for v in values:
        try:
            out.append(re.compile(v))
        except re.error as exc:
            raise ValueError(f"{where}: bad regular expression {v!r}: {exc}") from None
    return out


@dataclass
class PartSelector:
    """Which ``*PART`` s a name stands for.

    A part is selected when its heading matches any of :attr:`titles`
    (``re.search``) or its id is in :attr:`ids`, and it is neither matched by
    :attr:`exclude_titles` nor listed in :attr:`exclude_ids`. An empty selector
    selects nothing.

    Parameters
    ----------
    titles, exclude_titles : list of str
        Regular expressions, tried with ``re.search`` on the part heading.
    ids, exclude_ids : list of int or str
        Part ids, or ``"a-b"`` strings for an inclusive range.
    """

    titles: list[str] = field(default_factory=list)
    ids: list[int | str] = field(default_factory=list)
    exclude_titles: list[str] = field(default_factory=list)
    exclude_ids: list[int | str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._titles = _regex_list(self.titles, "titles")
        self._exclude_titles = _regex_list(self.exclude_titles, "exclude_titles")
        self._ids = _id_list(self.ids, "ids")
        self._exclude_ids = _id_list(self.exclude_ids, "exclude_ids")

    @classmethod
    def from_dict(cls, d: dict, where: str = "selector") -> PartSelector:
        if not isinstance(d, dict):
            raise ValueError(f"{where}: expected a table of selector keys, got {d!r}")
        unknown = sorted(set(d) - set(_SELECTOR_KEYS))
        if unknown:
            raise ValueError(f"{where}: unknown selector key(s) {unknown}; "
                             f"known: {list(_SELECTOR_KEYS)}")
        kw = {}
        for k in _SELECTOR_KEYS:
            v = d.get(k, [])
            kw[k] = [v] if isinstance(v, (str, int)) and not isinstance(v, bool) else list(v)
        try:
            return cls(**kw)
        except ValueError as exc:
            raise ValueError(f"{where}.{exc}") from None

    def matches(self, pid: int, title: str) -> bool:
        """Whether one part (id and heading) is selected."""
        def in_ranges(ranges):
            return any(lo <= pid <= hi for lo, hi in ranges)

        if in_ranges(self._exclude_ids) or any(p.search(title) for p in self._exclude_titles):
            return False
        return in_ranges(self._ids) or any(p.search(title) for p in self._titles)

    def select(self, deck) -> list[int]:
        """The sorted ids of the deck's parts this selector picks."""
        return sorted(int(pid) for pid, kw in deck.graph.parts.items()
                      if self.matches(int(pid), _title(kw)))

    def to_dict(self) -> dict:
        return {"titles": list(self.titles), "ids": list(self.ids),
                "exclude_titles": list(self.exclude_titles),
                "exclude_ids": list(self.exclude_ids)}


def _title(kw) -> str:
    return str(getattr(kw, "title", "") or "").strip()


@dataclass
class AnatomySpec:
    """The anatomy file: how to tell a model's parts apart.

    ``classify`` maps each class (``bone``, ``muscle``, ``tendon``, ``ligament``,
    ``fibre``, ``other``) to a :class:`PartSelector`. ``bones`` optionally names bone
    groups (without it bones are grouped by shared nodes). ``tree``, ``joints``,
    ``pose`` and ``followers`` (the ``[[follower]]`` tables) are kept as plain data for
    the posing step (:mod:`HBMToolbox.Tools.positioning.bones`); they have no meaning
    here.
    """

    classify: dict[str, PartSelector] = field(default_factory=dict)
    bones: dict[str, PartSelector] | None = None
    tree: dict | None = None
    joints: list[dict] = field(default_factory=list)
    pose: dict | None = None
    followers: list[dict] = field(default_factory=list)
    #: ``[attachments]``: ``max_distance`` (model units; default: ``distance_factor``
    #: times the finer node spacing of the contact's soft and bone sides),
    #: ``distance_factor`` (0.5), ``surface_only`` (true)
    attachments: dict = field(default_factory=lambda: dict(_ATTACH_DEFAULT))

    @classmethod
    def from_dict(cls, d: dict, base: str | Path | None = None) -> AnatomySpec:
        """Build a spec from a parsed TOML table. ``base`` resolves ``tree.file``."""
        if not isinstance(d, dict):
            raise ValueError("an anatomy spec is a table")
        top = dict(d)
        joints = top.pop("joint", top.pop("joints", None)) if ("joint" in top or "joints" in top) \
            else None
        unknown = sorted(set(top) - set(_SPEC_SECTIONS))
        if unknown:
            raise ValueError(f"unknown section(s) {unknown}; known: "
                             f"{[*_SPEC_SECTIONS[:3], 'joint', *_SPEC_SECTIONS[5:], 'pose']}")
        if "classify" not in top:
            raise ValueError("missing [classify] section")
        cl = top["classify"]
        if not isinstance(cl, dict):
            raise ValueError("[classify] must be a table")
        bad = sorted(set(cl) - set(CLASSES))
        if bad:
            raise ValueError(f"unknown class(es) in [classify]: {bad}; known: {list(CLASSES)}")
        classify = {k: PartSelector.from_dict(v, f"[classify].{k}") for k, v in cl.items()}
        bones = None
        if "bones" in top:
            if not isinstance(top["bones"], dict):
                raise ValueError("[bones] must be a table of name = selector")
            bones = {str(k): PartSelector.from_dict(v, f"[bones].{k}")
                     for k, v in top["bones"].items()}
        tree = top.get("tree")
        if tree is not None:
            if not isinstance(tree, dict):
                raise ValueError("[tree] must be a table")
            tree = dict(tree)
            if "file" in tree:
                if not isinstance(tree["file"], str):
                    raise ValueError("[tree].file must be a path string")
                p = Path(tree["file"])
                tree["file"] = str(p if p.is_absolute() or base is None else Path(base) / p)
            if "dummy" in tree and (isinstance(tree["dummy"], bool)
                                    or not isinstance(tree["dummy"], (int, str))):
                raise ValueError("[tree].dummy must be an id or a name")
        if joints is None:
            joints = []
        if not isinstance(joints, list) or not all(isinstance(j, dict) for j in joints):
            raise ValueError("[[joint]] must be an array of tables")
        pose = top.get("pose")
        if pose is not None and not isinstance(pose, dict):
            raise ValueError("[pose] must be a table")
        followers = top.get("follower", [])
        if not isinstance(followers, list) or not all(isinstance(f, dict) for f in followers):
            raise ValueError("[[follower]] must be an array of tables")
        for i, f in enumerate(followers, 1):
            bad = sorted(set(f) - set(_FOLLOWER_KEYS))
            if bad:
                raise ValueError(f"[[follower]] #{i}: unknown key(s) {bad}; "
                                 f"known: {list(_FOLLOWER_KEYS)}")
            missing = [k for k in _FOLLOWER_KEYS if k not in f]
            if missing:
                raise ValueError(f"[[follower]] #{i}: missing {missing}")
        att = top.get("attachments", {})
        if not isinstance(att, dict):
            raise ValueError("[attachments] must be a table")
        bad = sorted(set(att) - set(_ATTACH_KEYS))
        if bad:
            raise ValueError(f"[attachments]: unknown key(s) {bad}; known: {list(_ATTACH_KEYS)}")
        for key in ("max_distance", "distance_factor"):
            v = att.get(key)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                                  or not v > 0):
                raise ValueError(f"[attachments].{key} must be a positive number, got {v!r}")
        if not isinstance(att.get("surface_only", True), bool):
            raise ValueError("[attachments].surface_only must be true or false")
        attachments = {**_ATTACH_DEFAULT, **att}
        return cls(classify=classify, bones=bones, tree=tree,
                   joints=[dict(j) for j in joints], pose=dict(pose) if pose else None,
                   followers=[dict(f) for f in followers], attachments=attachments)

    @classmethod
    def from_toml(cls, path: str | Path) -> AnatomySpec:
        """Read an anatomy file; paths inside it are relative to the file."""
        path = Path(path)
        with open(path, "rb") as fh:
            try:
                data = tomllib.load(fh)
            except tomllib.TOMLDecodeError as exc:
                raise ValueError(f"{path}: not valid TOML: {exc}") from None
        try:
            return cls.from_dict(data, base=path.parent)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from None


# -- the result ----------------------------------------------------------------

@dataclass
class Attachment:
    """A soft part (muscle, tendon or ligament) fixed to a bone.

    ``contact`` is the label of the ``*CONTACT_TIED_*`` card that ties them, or
    ``None`` when they share nodes. ``nodes`` are the soft part's nodes that are
    tied (or shared).
    """

    part: int
    bone: str
    contact: str | None
    nodes: list[int]
    #: tied contact: largest distance of an accepted node from its nearest bone node
    distance: float | None = None

    def to_dict(self) -> dict:
        return {"part": self.part, "bone": self.bone, "contact": self.contact,
                "nodes": list(self.nodes),
                "distance": None if self.distance is None else float(self.distance)}


class NodeCoordinates:
    """The node coordinates of the deck, sorted once, for repeated lookups by id.

    ``deck.geometry.coordinates_of`` sorts the whole node table on every call; a run
    over hundreds of items on a model of millions of nodes asks thousands of times.
    """

    def __init__(self, deck) -> None:
        ids, xyz = deck.geometry.node_coordinate_table()
        order = np.argsort(ids, kind="stable")
        self.ids, self.xyz = ids[order], xyz[order]

    def _at(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.ids) or not len(ids):
            return np.zeros(len(ids), dtype=np.int64), np.zeros(len(ids), dtype=bool)
        at = np.minimum(np.searchsorted(self.ids, ids), len(self.ids) - 1)
        return at, self.ids[at] == ids

    def get(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """``(xyz, found)`` for ``ids``; the rows of missing nodes are NaN."""
        ids = np.asarray(ids, dtype=np.int64).ravel()
        at, found = self._at(ids)
        out = np.full((len(ids), 3), np.nan)
        out[found] = self.xyz[at[found]]
        return out, found

    def update(self, ids, xyz) -> None:
        """Take over new coordinates (after they were written to the deck)."""
        ids = np.asarray(ids, dtype=np.int64).ravel()
        at, found = self._at(ids)
        self.xyz[at[found]] = np.asarray(xyz, dtype=np.float64)[found]


def attachment_nodes(attachments) -> dict[str, np.ndarray]:
    """Attachment node ids per bone: the union over ``attachments``, sorted, as int64."""
    by_bone: dict[str, set[int]] = {}
    for a in attachments:
        by_bone.setdefault(a.bone, set()).update(a.nodes)
    return {b: np.array(sorted(ids), dtype=np.int64) for b, ids in by_bone.items()}


@dataclass
class MuscleUnit:
    """A connected muscle-tendon structure.

    All muscle and tendon parts that are linked through shared nodes: several heads
    on one tendon are one unit.
    """

    name: str
    muscle_parts: list[int]
    tendon_parts: list[int]
    junction_nodes: list[int] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    fibre_parts: list[int] = field(default_factory=list)
    fibre_elements: list[int] = field(default_factory=list)
    fibre_length: float = 0.0

    @property
    def parts(self) -> list[int]:
        return sorted(self.muscle_parts + self.tendon_parts)

    @property
    def fibre_count(self) -> int:
        return len(self.fibre_elements)

    @property
    def bones(self) -> list[str]:
        """The bones the unit attaches to, sorted."""
        return sorted({a.bone for a in self.attachments})

    def to_dict(self) -> dict:
        return {"name": self.name, "muscle_parts": list(self.muscle_parts),
                "tendon_parts": list(self.tendon_parts),
                "junction_nodes": list(self.junction_nodes),
                "bones": self.bones,
                "attachments": [a.to_dict() for a in self.attachments],
                "fibre_parts": list(self.fibre_parts),
                "fibre_count": self.fibre_count,
                "fibre_elements": list(self.fibre_elements),
                "fibre_length": float(self.fibre_length)}


@dataclass
class Anatomy:
    """What :func:`discover` found. See the module docstring."""

    classes: dict[int, str] = field(default_factory=dict)
    titles: dict[int, str] = field(default_factory=dict)
    conflicts: dict[int, list[str]] = field(default_factory=dict)
    unclassified: list[int] = field(default_factory=list)
    unclassified_touching: list[int] = field(default_factory=list)
    bones: dict[str, list[int]] = field(default_factory=dict)
    units: list[MuscleUnit] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    ligaments: dict[int, list[str]] = field(default_factory=dict)
    fibre_unassigned: list[int] = field(default_factory=list)
    warnings: list[Skip] = field(default_factory=list)
    skipped: list[Skip] = field(default_factory=list)

    # lookups ---------------------------------------------------------------
    def unit(self, name: str) -> MuscleUnit:
        for u in self.units:
            if u.name == name:
                return u
        raise KeyError(f"no muscle unit named {name!r}")

    def unit_of_part(self, pid: int) -> MuscleUnit | None:
        for u in self.units:
            if pid in u.muscle_parts or pid in u.tendon_parts:
                return u
        return None

    def parts_of_class(self, cls: str) -> list[int]:
        return sorted(p for p, c in self.classes.items() if c == cls)

    def bones_of(self, unit: MuscleUnit | str) -> list[str]:
        """The bones a unit attaches to: the origin / insertion candidates."""
        if isinstance(unit, str):
            unit = self.unit(unit)
        return unit.bones

    # reports -----------------------------------------------------------------
    def _name(self, pid: int) -> str:
        return f"{pid} {self.titles.get(pid, '')}".strip()

    def summary(self) -> str:
        """A readable report: what was found, and what was not decided."""
        counts: dict[str, int] = {}
        for c in self.classes.values():
            counts[c] = counts.get(c, 0) + 1
        out = ["Anatomy discovery",
               "  parts: " + (", ".join(f"{n} {c}" for c, n in sorted(counts.items()))
                              or "none classified")
               + f"; {len(self.unclassified)} unclassified, {len(self.conflicts)} in conflict"]
        out.append(f"\nBones ({len(self.bones)})")
        for name, pids in sorted(self.bones.items()):
            out.append(f"  {name}: parts {pids}")
        out.append(f"\nMuscle units ({len(self.units)})")
        for u in self.units:
            out.append(f"  {u.name}")
            out.append(f"    muscle parts {u.muscle_parts}, tendon parts {u.tendon_parts}, "
                       f"{len(u.junction_nodes)} junction nodes")
            out.append(f"    bones: {', '.join(u.bones) or '-'}")
            for a in u.attachments:
                via = a.contact if a.contact is not None else "shared nodes"
                far = "" if a.distance is None else f", up to {a.distance:.3g} from the bone"
                out.append(f"      part {a.part} -> {a.bone} via {via} ({len(a.nodes)} nodes{far})")
            if u.fibre_parts or u.fibre_elements:
                out.append(f"    fibres: {u.fibre_count} elements, total length "
                           f"{u.fibre_length:.6g}")
        if self.ligaments:
            out.append(f"\nLigaments ({len(self.ligaments)})")
            for pid, bones in sorted(self.ligaments.items()):
                out.append(f"  {self._name(pid)}: {', '.join(bones) or '-'}")
        if self.unclassified_touching:
            out.append("\nUnclassified parts sharing nodes with a muscle or tendon")
            for pid in self.unclassified_touching:
                out.append(f"  {self._name(pid)}")
        if self.conflicts:
            out.append("\nClass conflicts")
            for pid, cl in sorted(self.conflicts.items()):
                out.append(f"  {self._name(pid)}: {', '.join(cl)}")
        out.append(f"\nWarnings ({len(self.warnings)})")
        out.extend(f"  {w}" for w in self.warnings)
        out.append(f"\nSkipped ({len(self.skipped)})")
        out.extend(f"  {s}" for s in self.skipped)
        return "\n".join(out)

    def to_dict(self) -> dict:
        """A JSON-serialisable description of the whole result."""
        return {
            "classes": {str(p): c for p, c in sorted(self.classes.items())},
            "titles": {str(p): t for p, t in sorted(self.titles.items())},
            "conflicts": {str(p): list(c) for p, c in sorted(self.conflicts.items())},
            "unclassified": list(self.unclassified),
            "unclassified_touching": list(self.unclassified_touching),
            "bones": {k: list(v) for k, v in self.bones.items()},
            "units": [u.to_dict() for u in self.units],
            "attachments": [a.to_dict() for a in self.attachments],
            "ligaments": {str(p): list(b) for p, b in sorted(self.ligaments.items())},
            "fibre_unassigned": list(self.fibre_unassigned),
            "warnings": [{"what": w.what, "why": w.why} for w in self.warnings],
            "skipped": [{"what": s.what, "why": s.why} for s in self.skipped],
        }


# -- vectorised helpers ----------------------------------------------------------

_EMPTY = np.empty(0, dtype=np.int64)


def _pairs(graph, pids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Distinct ``(node, part)`` pairs of ``pids``, sorted by node."""
    if not pids:
        return _EMPTY, _EMPTY
    order = np.asarray(sorted(pids), dtype=np.int64)
    nodes, parts = graph.part_node_pairs(order)
    if not len(nodes):
        return _EMPTY, _EMPTY
    n = len(order)
    key = sorted_unique(nodes.astype(np.int64) * n + np.searchsorted(order, parts))
    return key // n, order[key % n]


def _join(left_nodes: np.ndarray, left_owner: np.ndarray,
          right_nodes: np.ndarray, right_owner: np.ndarray):
    """Pair every left entry with the right entries on the same node.

    ``right_nodes`` must be sorted. Returns ``(node, left owner, right owner)``.
    """
    if not len(left_nodes) or not len(right_nodes):
        return _EMPTY, _EMPTY, _EMPTY
    lo = np.searchsorted(right_nodes, left_nodes, "left")
    hi = np.searchsorted(right_nodes, left_nodes, "right")
    cnt = hi - lo
    total = int(cnt.sum())
    if not total:
        return _EMPTY, _EMPTY, _EMPTY
    li = np.repeat(np.arange(len(left_nodes)), cnt)
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    ri = np.arange(total) - start + np.repeat(lo, cnt)
    return left_nodes[li], left_owner[li], right_owner[ri]


def _group(nodes: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """``{(a, b): sorted unique nodes}`` from parallel arrays."""
    if not len(nodes):
        return {}
    ua, ub = sorted_unique(a), sorted_unique(b)
    ia, ib = np.searchsorted(ua, a), np.searchsorted(ub, b)
    nb = len(ub)
    cell = ia.astype(np.int64) * nb + ib
    order = np.lexsort((nodes, cell))
    cell, nodes = cell[order], nodes[order]
    cuts = np.flatnonzero(np.diff(cell)) + 1
    out = {}
    for c, ns in zip(cell[np.r_[0, cuts]], np.split(nodes, cuts), strict=True):
        out[(int(ua[c // nb]), int(ub[c % nb]))] = sorted_unique(ns)
    return out


def _lookup(keys: np.ndarray, values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """``values[i]`` for the ``keys[i]`` (sorted, unique) equal to each of ``wanted``."""
    if not len(wanted):
        return _EMPTY
    return values[np.searchsorted(keys, wanted)]


def _components(pids: list[int], nodes: np.ndarray, parts: np.ndarray) -> dict[int, int]:
    """Connected components of ``pids`` linked by shared nodes: ``pid -> label``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    order = np.asarray(sorted(pids), dtype=np.int64)
    n = len(order)
    if not n:
        return {}
    if len(nodes):
        idx = np.searchsorted(order, parts)
        o = np.lexsort((idx, nodes))
        nd, ix = nodes[o], idx[o]
        same = nd[1:] == nd[:-1]
        a, b = ix[:-1][same], ix[1:][same]
    else:
        a = b = _EMPTY
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return {int(p): int(lab[i]) for i, p in enumerate(order)}


def _element_counts(graph) -> dict[int, int]:
    return {int(pid): int(sum(len(rows) for _, rows in blocks))
            for pid, blocks in graph._part_rows.items()}


def _unique_name(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    i = 2
    while f"{name} ({i})" in taken:
        i += 1
    return f"{name} ({i})"


def _surface_faces(graph, pid: int) -> tuple[np.ndarray, np.ndarray]:
    """``(faces (F, 4), other nodes)`` of a part: the faces of its solids and thick shells
    used once within the part (node order kept; a triangle repeats a node) plus its
    shells as faces, and the nodes of every other element (beams, discretes)."""
    from ...DynaParser.keywords.element import (
        ElementShellKeyword,
        ElementSolidKeyword,
        ElementTshellKeyword,
    )
    faces, shells, other = [], [], []
    for kw, rows in graph._part_rows.get(pid, ()):
        conn = np.asarray(kw.rows_connectivity(rows), dtype=np.int64)
        if isinstance(kw, (ElementSolidKeyword, ElementTshellKeyword)) and conn.shape[1] >= 8:
            corners = solid_corners(conn)      # (a ten-node tet: its corners)
            for f in _HEX_FACE_IDX:
                faces.append(corners[:, f])
        elif isinstance(kw, ElementShellKeyword) and conn.shape[1] >= 4:
            shells.append(conn[:, :4])
        else:
            other.append(conn.ravel())
    out = [np.concatenate(shells)] if shells else []
    if faces:
        f = np.concatenate(faces)
        k = np.sort(f, axis=1)
        k[:, 1:][k[:, 1:] == k[:, :-1]] = -1           # repeated nodes of a collapsed face
        k = np.sort(k, axis=1)
        real = (k >= 0).sum(axis=1) >= 3                # a face, not an edge or a point
        f, k = f[real], k[real]
        o = np.lexsort(k.T[::-1])
        f, k = f[o], k[o]
        same = (k[1:] == k[:-1]).all(axis=1)
        once = np.ones(len(k), dtype=bool)
        once[1:] &= ~same
        once[:-1] &= ~same
        out.append(f[once])
    faces_out = np.concatenate(out) if out else np.empty((0, 4), dtype=np.int64)
    rest = np.concatenate(other) if other else _EMPTY
    return faces_out, rest[rest > 0]


def _surface_nodes(graph, pid: int) -> np.ndarray:
    """Sorted nodes on the outer surface of a part (a shell or beam is all surface)."""
    faces, rest = _surface_faces(graph, pid)
    nodes = np.concatenate([faces.ravel(), rest])
    return sorted_unique(nodes[nodes > 0]) if len(nodes) else _EMPTY


def _point_triangle_distance(p, a, b, c) -> np.ndarray:
    """Distance of points ``p`` from triangles ``a b c`` (all ``(n, 3)``), row by row
    (Ericson, *Real-Time Collision Detection*, 5.1.5); a degenerate triangle is
    measured by its vertices and edges."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / den
        w = vc / den
        q = a + ab * v[:, None] + ac * w[:, None]                      # inside
        # edges and vertices (each only where it applies)
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    cand = [q, a + ab * np.nan_to_num(t_ab)[:, None], a + ac * np.nan_to_num(t_ac)[:, None],
            b + (c - b) * np.nan_to_num(t_bc)[:, None], a, b, c]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (den > 0)
    dist = np.full(len(p), np.inf)
    dist[inside] = np.linalg.norm(p[inside] - q[inside], axis=1)
    for x in cand[1:]:                     # the boundary: nearest point on the edges
        dist = np.where(inside, dist, np.minimum(dist, np.linalg.norm(p - x, axis=1)))
    return dist


def _spacing(xyz: np.ndarray) -> float:
    """Median distance of the distinct points ``xyz`` to their nearest neighbour."""
    from scipy.spatial import cKDTree
    u = np.unique(xyz, axis=0)
    if len(u) < 2:
        return float("inf")
    return float(np.median(cKDTree(u).query(u, k=2)[0][:, 1]))


def _surface_distance(points, tri_xyz, tri_group, k: int = 16):
    """``(distance, group)`` of each point from the nearest of triangles ``(T, 3, 3)``."""
    from scipy.spatial import cKDTree
    cent = tri_xyz.mean(axis=1)
    k = min(k, len(cent))
    _, idx = cKDTree(cent).query(points, k=k)
    idx = np.asarray(idx).reshape(len(points), k)
    best = np.full(len(points), np.inf)
    grp = np.full(len(points), -1, dtype=np.int64)
    for j in range(k):
        t = tri_xyz[idx[:, j]]
        d = _point_triangle_distance(points, t[:, 0], t[:, 1], t[:, 2])
        better = d < best
        best[better], grp[better] = d[better], tri_group[idx[better, j]]
    return best, grp


_HEX_FACE_IDX = ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
                 [3, 0, 4, 7])


def _side_nodes(graph, sid, styp) -> np.ndarray:
    ids = contact_side_nodes(graph, sid, styp)
    return sorted_unique(np.fromiter(ids, dtype=np.int64, count=len(ids)))


# -- discovery ------------------------------------------------------------------

def discover(deck, spec: AnatomySpec) -> Anatomy:
    """Classify the parts of ``deck`` and find its muscle-tendon-bone structure.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model.
    spec : AnatomySpec
        How its parts are named (usually :meth:`AnatomySpec.from_toml`).

    Returns
    -------
    Anatomy
    """
    graph = deck.graph
    an = Anatomy()
    an.titles = {int(p): _title(kw) for p, kw in graph.parts.items()}
    counts = _element_counts(graph)

    _classify(an, deck, spec)
    cls = an.classes
    bone_parts = an.parts_of_class("bone")
    muscle_parts = an.parts_of_class("muscle")
    tendon_parts = an.parts_of_class("tendon")
    ligament_parts = an.parts_of_class("ligament")
    fibre_parts = an.parts_of_class("fibre")

    # bone groups ---------------------------------------------------------------
    b_nodes, b_parts = _pairs(graph, bone_parts)
    if spec.bones is None:
        comp = _components(bone_parts, b_nodes, b_parts)
        by_comp: dict[int, list[int]] = {}
        for p, c in comp.items():
            by_comp.setdefault(c, []).append(p)
        for members in sorted(by_comp.values(), key=min):
            big = max(members, key=lambda p: (counts.get(p, 0), -p))
            name = _unique_name(an.titles.get(big) or f"bone {big}", set(an.bones))
            an.bones[name] = sorted(members)
    else:
        bone_set = set(bone_parts)
        for name, sel in spec.bones.items():
            members = [p for p in sel.select(deck) if p in bone_set]
            if not members:
                an.warnings.append(Skip(f"bone group {name!r}",
                                        "selects no part classified as bone"))
            an.bones[name] = members
        grouped = {p for m in an.bones.values() for p in m}
        for p in bone_parts:
            if p not in grouped:
                an.warnings.append(Skip(f"bone part {an._name(p)}",
                                        "is in no named bone group"))
    bone_names = sorted(an.bones)
    bone_index = {n: i for i, n in enumerate(bone_names)}
    # (node, bone group index), sorted by node
    chunks = []
    for name, members in an.bones.items():
        if members and len(b_nodes):
            hit = b_nodes[in_sorted(b_parts, sorted_unique(np.asarray(members, dtype=np.int64)))]
            chunks.append(np.column_stack([hit, np.full(len(hit), bone_index[name])]))
    if chunks:
        both = np.concatenate(chunks)
        o = np.argsort(both[:, 0], kind="stable")
        bg_nodes, bg_group = both[o, 0], both[o, 1]
    else:
        bg_nodes = bg_group = _EMPTY

    # muscle units -------------------------------------------------------------------
    mt_parts = sorted(muscle_parts + tendon_parts)
    mt_nodes, mt_pp = _pairs(graph, mt_parts)
    comp = _components(mt_parts, mt_nodes, mt_pp)
    members_of: dict[int, list[int]] = {}
    for p, c in comp.items():
        members_of.setdefault(c, []).append(p)
    unit_of: dict[int, int] = {}
    taken: set[str] = set()
    for members in sorted(members_of.values(), key=min):
        mus = sorted(p for p in members if cls[p] == "muscle")
        ten = sorted(p for p in members if cls[p] == "tendon")
        pool = mus or ten
        big = max(pool, key=lambda p: (counts.get(p, 0), -p))
        name = _unique_name(an.titles.get(big) or f"unit {big}", taken)
        taken.add(name)
        an.units.append(MuscleUnit(name=name, muscle_parts=mus, tendon_parts=ten))
        for p in members:
            unit_of[p] = len(an.units) - 1
    unit_parts = np.array(sorted(unit_of), dtype=np.int64)
    unit_ids = np.array([unit_of[int(p)] for p in unit_parts], dtype=np.int64)

    # junction nodes: shared by a muscle part and a tendon part
    if len(mt_nodes) and muscle_parts and tendon_parts:
        is_mus = in_sorted(mt_pp, np.asarray(sorted(muscle_parts), dtype=np.int64))
        mus_nodes = sorted_unique(mt_nodes[is_mus])
        ten_nodes = sorted_unique(mt_nodes[~is_mus])
        both = mus_nodes[in_sorted(mus_nodes, ten_nodes)]
        sel = in_sorted(mt_nodes, both)
        jn, jp = mt_nodes[sel], mt_pp[sel]
        ju = _lookup(unit_parts, unit_ids, jp)
        for u, ns in _group(jn, ju, np.zeros(len(jn), dtype=np.int64)).items():
            an.units[u[0]].junction_nodes = ns.tolist()

    # attachments --------------------------------------------------------------------------
    soft_parts = sorted(mt_parts + ligament_parts)
    s_nodes, s_parts = _pairs(graph, soft_parts)
    found: list[Attachment] = []

    def add(groups: dict[tuple[int, int], np.ndarray], label: str | None) -> None:
        for (p, g), ns in sorted(groups.items()):
            found.append(Attachment(p, bone_names[g], label, ns.tolist()))

    # tied contacts
    opts = spec.attachments
    table: NodeCoordinates | None = None            # built when a contact needs it
    _surf_cache: dict[int, np.ndarray] = {}

    def surface_of(pid: int) -> np.ndarray:
        if pid not in _surf_cache:
            _surf_cache[pid] = _surface_nodes(graph, pid)
        return _surf_cache[pid]

    _face_cache: dict[int, np.ndarray] = {}

    def bone_triangles(side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Triangles ``(T, 3, 3)`` and their bone group of the bone faces on ``side``."""
        nonlocal table
        if table is None:
            table = NodeCoordinates(deck)
        tris, grps = [], []
        for g, name in enumerate(bone_names):
            for pid in an.bones[name]:
                if pid not in _face_cache:
                    _face_cache[pid] = _surface_faces(graph, pid)[0]
                f = _face_cache[pid]
                f = f[in_sorted(f, side).all(axis=1)] if len(f) else f
                if not len(f):
                    continue
                for t in (f[:, [0, 1, 2]], f[:, [0, 2, 3]]):
                    xyz, ok = table.get(t.ravel())
                    ok = ok.reshape(-1, 3).all(axis=1)
                    tris.append(xyz.reshape(-1, 3, 3)[ok])
                    grps.append(np.full(int(ok.sum()), g, dtype=np.int64))
        if not tris:
            return np.empty((0, 3, 3)), _EMPTY
        return np.concatenate(tris), np.concatenate(grps)

    for kw in deck.keywords:
        if not (isinstance(kw, ContactKeyword) and "TIED" in kw.name.upper()):
            continue
        label = contact_label(kw)
        sides = []
        ok = True
        for role, sid_f, typ_f in (("slave", "surfa", "surfatyp"), ("master", "surfb", "surfbtyp")):
            sid, typ = graph.value(kw[sid_f]), graph.value(kw[typ_f])
            if not contact_side_resolvable(sid, typ):
                an.skipped.append(Skip(label, f"{role} side ({typ_f.upper()} {kw[typ_f]}, "
                                              f"id {kw[sid_f]}) not resolved: "
                                              "its nodes are unknown"))
                ok = False
                continue
            ns = _side_nodes(graph, sid, typ)
            if not len(ns):
                an.skipped.append(Skip(label, f"{role} side ({typ_f.upper()} {typ}, id {sid}) "
                                              "holds no nodes (set or part not in the deck)"))
                ok = False
            sides.append(ns)
        if not ok:
            continue
        for soft_side, bone_side in ((sides[0], sides[1]), (sides[1], sides[0])):
            zero = np.zeros(len(soft_side), dtype=np.int64)
            nd, _, sp = _join(soft_side, zero, s_nodes, s_parts)
            if not len(nd):
                continue
            zero = np.zeros(len(bone_side), dtype=np.int64)
            bn, _, bgrp = _join(bone_side, zero, bg_nodes, bg_group)
            if not len(bn):
                continue
            # every soft node goes to the bone whose master-side nodes are nearest -- if
            # it is on its part's surface and near enough to that bone (a part-wide
            # contact side would otherwise tie the inside of a muscle to the bone)
            if table is None:
                table = NodeCoordinates(deck)
            soft_nodes = sorted_unique(nd)
            sx, sf = table.get(soft_nodes)
            bx, bf = table.get(bn)
            if not sf.any() or not bf.any():
                continue
            from scipy.spatial import cKDTree
            tree = cKDTree(bx[bf])
            dist, hit = tree.query(sx[sf])
            near = bgrp[bf][hit]
            # the distance from the bone's surface (its faces whose nodes are all on the
            # contact's bone side), where it has one; else from its nearest node
            tri, tri_g = bone_triangles(bone_side)
            if len(tri):
                dist, near = _surface_distance(sx[sf], tri, tri_g)
            limit = opts["max_distance"]
            if limit is None:
                # a fraction of the finer of the two meshes' node spacing: a gap a tie
                # bridges, not a layer of elements
                limit = opts["distance_factor"] * min(_spacing(bx[bf]), _spacing(sx[sf]))
            ok_far = dist <= limit * (1.0 + 1e-9)
            if opts["surface_only"]:
                parts_here = sorted_unique(sp)
                surf = sorted_unique(np.concatenate(
                    [surface_of(int(q)) for q in parts_here])) if len(parts_here) else _EMPTY
                ok_surf = in_sorted(soft_nodes[sf], surf)
            else:
                ok_surf = np.ones(len(dist), dtype=bool)
            n_in, n_far = int((~ok_surf).sum()), int((ok_surf & ~ok_far).sum())
            if n_in or n_far:
                an.warnings.append(Skip(label, f"{n_in + n_far} of {len(dist)} tied soft nodes "
                                               f"not taken as attached: {n_in} inside their "
                                               f"part, {n_far} farther than {limit:.3g} from "
                                               "the bone"))
            keep_n = ok_far & ok_surf
            near = np.where(keep_n, near, -1)
            dist_of = np.full(len(soft_nodes), np.nan)
            dist_of[np.nonzero(sf)[0]] = dist
            owner = np.full(len(soft_nodes), -1, dtype=np.int64)
            owner[sf] = near
            keep = owner[np.searchsorted(soft_nodes, nd)] >= 0
            nd, sp = nd[keep], sp[keep]
            soft = _group(nd, sp, owner[np.searchsorted(soft_nodes, nd)])
            for (p, g), ns in sorted(soft.items()):
                far = float(np.nanmax(dist_of[np.searchsorted(soft_nodes, ns)]))
                found.append(Attachment(p, bone_names[g], label, ns.tolist(), far))

    # shared nodes
    nd, sp, bg = _join(s_nodes, s_parts, bg_nodes, bg_group)
    add(_group(nd, sp, bg), None)

    an.attachments = found
    for a in found:
        u = unit_of.get(a.part)
        if u is not None:
            an.units[u].attachments.append(a)
    for p in ligament_parts:
        an.ligaments[p] = sorted({a.bone for a in found if a.part == p})

    # fibres ----------------------------------------------------------------------------
    _assign_fibres(an, graph, fibre_parts, mt_nodes, _lookup(unit_parts, unit_ids, mt_pp))

    # unclassified parts touching muscle/tendon ----------------------------------------
    if an.unclassified and len(mt_nodes):
        un_n, un_p = graph.part_node_pairs(an.unclassified)
        hit = in_sorted(un_n, sorted_unique(mt_nodes))
        an.unclassified_touching = sorted_unique(un_p[hit]).tolist()

    # warnings ----------------------------------------------------------------------------
    for pid, c in sorted(an.conflicts.items()):
        an.warnings.append(Skip(f"part {an._name(pid)}",
                                f"matched by several classes ({', '.join(c)}); left unclassified"))
    for pid in an.unclassified_touching:
        an.warnings.append(Skip(f"part {an._name(pid)}",
                                "unclassified but shares nodes with a muscle or tendon"))
    attached_parts = {a.part for a in found}
    for u in an.units:
        if not u.tendon_parts:
            an.warnings.append(Skip(f"unit {u.name}", "has no tendon"))
        if len(u.bones) < 2:
            an.warnings.append(Skip(f"unit {u.name}", f"attached to {len(u.bones)} bone(s); "
                                                      "origin and insertion need two"))
    for p in tendon_parts:
        if p not in attached_parts:
            an.warnings.append(Skip(f"tendon {an._name(p)}", "is not attached to any bone"))
    for p, bones in sorted(an.ligaments.items()):
        if len(bones) < 2:
            an.warnings.append(Skip(f"ligament {an._name(p)}",
                                    f"attached to {len(bones)} bone(s)"))
    return an


def _classify(an: Anatomy, deck, spec: AnatomySpec) -> None:
    claimed: dict[int, list[str]] = {}
    for cname, sel in spec.classify.items():
        for pid in sel.select(deck):
            claimed.setdefault(pid, []).append(cname)
    for pid in sorted(an.titles):
        c = claimed.get(pid)
        if not c:
            an.unclassified.append(pid)
        elif len(c) == 1:
            an.classes[pid] = c[0]
        else:
            an.conflicts[pid] = sorted(c)


def _assign_fibres(an: Anatomy, graph, fibre_parts, mt_nodes, mt_unit) -> None:
    """Give every fibre element to the unit whose nodes hold all its (end) nodes."""
    if not fibre_parts:
        return
    # node -> unit (a node of two units cannot occur: sharing a node joins them)
    # (mt_nodes comes sorted by node from _pairs)
    unodes, uunit = mt_nodes, mt_unit

    def unit_for(nodes: np.ndarray) -> np.ndarray:
        """Unit per node, -1 for a node on no unit, -2 for a node on two."""
        out = np.full(len(nodes), -1, dtype=np.int64)
        if not len(unodes):
            return out
        lo = np.searchsorted(unodes, nodes, "left")
        hi = np.searchsorted(unodes, nodes, "right")
        has = hi > lo
        out[has] = uunit[lo[has]]
        multi = has & (uunit[np.minimum(hi - 1, len(uunit) - 1)] != out)
        out[multi] = -2
        return out

    per_unit: dict[int, list[np.ndarray]] = {}
    for pid in fibre_parts:
        bad_none = bad_part = 0
        for kw, rows in graph._part_rows.get(pid, ()):
            conn = kw.rows_connectivity(rows)
            if conn.shape[1] < 2:
                an.warnings.append(Skip(f"fibre part {an._name(pid)}",
                                        f"{kw.name} elements have no two end nodes"))
                continue
            n1, n2 = conn[:, 0].astype(np.int64), conn[:, 1].astype(np.int64)
            u1, u2 = unit_for(n1), unit_for(n2)
            good = (u1 >= 0) & (u1 == u2)
            ids = np.asarray(kw.ids[rows], dtype=np.int64)
            if good.any():
                # lengths from the initial coordinates of the end nodes
                nodes = sorted_unique(np.concatenate([n1[good], n2[good]]))
                xyz = np.asarray(graph.node_coordinates_of(nodes), dtype=np.float64)
                length = np.linalg.norm(xyz[np.searchsorted(nodes, n1[good])]
                                        - xyz[np.searchsorted(nodes, n2[good])], axis=1)
                for u in sorted_unique(u1[good]).tolist():
                    m = u1[good] == u
                    per_unit.setdefault(u, []).append(
                        np.column_stack([ids[good][m], np.full(int(m.sum()), pid),
                                         length[m]]))
            bad = ~good
            if bad.any():
                an.fibre_unassigned.extend(ids[bad].tolist())
                partly = bad & ((u1 >= 0) | (u2 >= 0) | (u1 == -2) | (u2 == -2))
                bad_part += int(partly.sum())
                bad_none += int(bad.sum() - partly.sum())
        if bad_none or bad_part:
            why = []
            if bad_none:
                why.append(f"{bad_none} element(s) on no muscle or tendon")
            if bad_part:
                why.append(f"{bad_part} element(s) not inside a single unit")
            an.warnings.append(Skip(f"fibre part {an._name(pid)}", "; ".join(why)))
    an.fibre_unassigned.sort()
    for u, blocks in per_unit.items():
        rows = np.concatenate(blocks)
        o = np.argsort(rows[:, 0], kind="stable")
        rows = rows[o]
        unit = an.units[u]
        unit.fibre_elements = rows[:, 0].astype(np.int64).tolist()
        unit.fibre_parts = sorted({int(p) for p in rows[:, 1]})
        unit.fibre_length = float(rows[:, 2].sum())

