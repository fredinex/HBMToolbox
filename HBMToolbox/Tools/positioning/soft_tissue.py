"""HBMToolbox.Tools.positioning.soft_tissue -- tendons, ligaments and muscles along a centreline.

Steps 3 and 4 of the soft-tissue positioning (``scripts/positionSoftTissue.py``). The
bones are posed already (:func:`~HBMToolbox.Tools.positioning.bones.pose_bones`);
every *item* -- a ligament part, a tendon-only unit, a muscle unit with its tendons --
has two end bones and is carried from the first to the second by **one centreline
mapping**:

1. *Ends.* The attachment nodes of the item on each of its two bones; their centroids
   are the ends A and B. More than two bones: the pair with the farthest centroids
   (warned; the attachments on the other bones are still put on them exactly, step 5);
   one bone: the item moves rigidly with it; none: it stays (warned); both ends on
   bones of one assembly: rigid with that assembly.
2. *Reference centreline* ``C(s)``, ``s`` in ``[0, L0]`` (arc length): the item's nodes
   are projected on the chord A-B and binned into slices, the slice centroids give a
   polyline A, ..., B, three Laplacian passes smooth it (ends fixed) and it is
   resampled to 64 points by arc length. Each node gets the parameter ``s_n`` of its
   closest centreline point and the offset ``o_n = x_n - C(s_n)``.
3. *Bend.* The joints on the tree path between the two end assemblies are crossed in
   order. Joint k turns, in the reference frame, about its pivot by the rotation of the
   child relative to the parent (``T_parent^-1 T_child``); a fraction ``f`` of it is the
   rotation by ``f`` times the angle. ``f_k(s)`` is a smoothstep over a window of width
   ``r_k |theta_k|`` centred where the centreline passes the joint axis (``r_k`` its
   distance from the axis, ``theta_k`` the joint angle): a tendon at distance ``r``
   from the axis wraps an arc of length ``r theta`` as the joint turns. That holds on the
   extensor (convex) side. On the flexor side the centreline moves against its own
   tangent (``v . T < 0``, ``v = theta a x (C - c)``), so the curve speed is ``1 - f' |v . T|``
   and the smoothstep's peak slope ``1.5 / w`` drives it to zero for ``w = r |theta|``: a
   cusp, the item bowstrings instead of wrapping. There the window is widened to at least
   ``3 |v . T|`` (speed >= 0.5) and further until the bent curve nowhere turns sharper than
   four item thicknesses (95th percentile of the offsets); when that does not fit in the
   item, the "link" below. ``M(s) = T_A
   J_1(f_1(s)) J_2(f_2(s)) ...`` is a rigid motion per ``s`` that is the transform of bone
   A at ``s = 0`` and that of bone B at ``s = L0``; the bent curve is ``B(s) =
   M(s) C(s)``, of arc length ``l(s)`` and total ``L_b``. If every window is as long as
   the item (the joints are too far away for it to wrap), the item lies instead on a
   cubic Hermite curve between its two posed ends (mode ``"link"``): it leaves each end
   along the reference tangent there as that end's bone carries it (tangent length the
   chord), so the elements at an attachment are not sheared against their bone; the
   item turns from bone A's orientation to bone B's along it. ``ItemResult.end_turn`` is
   the angle between the chord and each of those tangents, warned above 90 degrees (the
   curve leaves that end backwards).
4. *Length.* ``g(s)`` is the arc length on the bent curve where the reference parameter
   ``s`` is put. A tendon does not stretch: its slope is 1, from each bone to the
   junction with the belly. The belly takes the rest, slope ``lambda = (L_b - L_tendon)
   / L_belly0``, reached smoothly over a short ramp so that the cross-section has no
   step. A ligament or tendon-only unit has the uniform slope ``L_b / L0`` (its strain).
   A node goes to the bent-curve parameter ``u_n = l^-1(g(s_n))``.
5. *Node.* ``x'_n = B(u_n) + Q R_M(u_n) D_n o_n``: the offset is carried by the rotation
   of the bend at ``u_n``, then by the minimal rotation ``Q`` that turns ``R_M T_ref(s_n)``
   onto the bent curve's tangent, so the section stays perpendicular to the curve;
   ``D_n`` scales its part perpendicular to the curve by ``1 / sqrt(lambda_local)`` in a
   muscle belly (the volume stays), by 1 elsewhere.
   With every joint at 0 the map is the identity.
   Every attachment's nodes (the tied or shared nodes, on the end bones and on any other)
   take their bone's transform exactly, each attachment face on its own; their neighbours
   follow the face's jump, fading over a quarter of the item from the face.
6. Nodes of bone parts are not touched (step 2 moved them). A node of two items goes
   where an attachment puts it, else to the average of what the items ask (warned). The
   nodes of a unit's fibre elements move with the unit; their stretch ``l / l0`` is
   reported.
7. *Mesh.* On the written mesh, per item: its eight-node solids' Jacobian at the 2x2x2
   Gauss points and the centre against the reference pose -- inverted elements, the
   smallest ``J / J0``, the signed volume ratio (``ItemResult.mesh``). Inverted elements
   and ``J / J0 < 0.2`` are warned: a kept length does not mean a valid mesh.

Nodes are moved in place. Every reference coordinate (the items' nodes, the attachments,
the junctions, the fibres, the mesh measures) comes from ``BonePose.reference``, the
node table :func:`~HBMToolbox.Tools.positioning.bones.pose_bones` saved before it moved
the bones -- one reference state, however the items are split over calls. A node of
several items (in this call or an earlier one on the same ``BonePose``) goes where an
attachment puts it if one does (the average of those, warned when they disagree), else
to the average of the mappings (warned). Splitting the items over calls gives what one
call gives. Without ``BonePose.reference`` (a pose built by hand) the deck's soft tissue
is taken as the reference and the bone nodes are carried back by their transforms.

Deviation from the plain description: the distance ``r_k`` and the position ``s_k`` are
taken to the joint's *axis line* (through the pivot, along the rotation axis), not to
the pivot point, so a muscle lying along a hinge's axis is not charged with the axial
distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..._arrays import in_sorted, sorted_unique
from ..report import Skip
from .anatomy import Anatomy, NodeCoordinates, attachment_nodes


def _rotation():
    """scipy's Rotation, imported on first use (the Tools package must not pull scipy in)."""
    from scipy.spatial.transform import Rotation
    return Rotation

__all__ = ["map_soft_tissue", "SoftTissueMap", "ItemResult", "JointCrossing"]

#: Items that :func:`map_soft_tissue` can be asked for.
ITEM_KINDS = ("ligaments", "tendons", "muscles")
_NODES = 64                 # points of a reference centreline
_SMOOTH = 3                 # Laplacian passes
_DENSE = 512                # cells of the dense grid the bent curve is sampled on
_GRID = 2048                # cells of the grid the length distribution is integrated on
_STRAIN_WARN = 0.03         # a ligament or tendon longer by more than this is warned
_LAMBDA_OK = (0.6, 1.5)     # the belly stretch that is not warned
_LAMBDA_BAD = 0.3           # at or below this the belly is said to collapse
_LAMBDA_MIN = 0.05          # below this the tendons are not kept: uniform stretch instead
_CHUNK = 20000
_MIN_RADIUS = 4.0          # smallest radius of curvature of the bent curve, in item thicknesses
_REL_TOL = 1e-9
_TURN_WARN = 90.0           # degrees a link may turn against an end's bone before it is warned
_TENDON_WARN = 0.03         # a tendon segment changing length by more than this is warned
_JAC_WARN = 0.2             # an element whose J/J0 falls below this somewhere is warned
_G = 1.0 / math.sqrt(3.0)
#: natural coordinates of the 8 hex corners (LS-DYNA order) and of the 2x2x2 Gauss points
#: plus the centre, where the Jacobian of the trilinear map is evaluated
_HEX_NAT = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
_HEX_POINTS = np.array([[a, b, c] for a in (-_G, _G) for b in (-_G, _G) for c in (-_G, _G)]
                       + [[0.0, 0.0, 0.0]])


# -- results ----------------------------------------------------------------------

@dataclass
class JointCrossing:
    """One joint an item crosses: where on the centreline, and how far it turns it."""

    assembly: int
    title: str
    angle: float           # degrees, signed along the path from end A to end B
    radius: float          # distance of the centreline from the joint axis
    s: float               # centreline parameter of its closest point to the axis
    width: float           # width of the bend window
    ok: bool = True        # J(1) reproduced T_parent^-1 T_child

    def to_dict(self) -> dict:
        return {"assembly": int(self.assembly), "title": self.title,
                "angle": float(self.angle), "radius": float(self.radius),
                "s": float(self.s), "width": float(self.width), "ok": bool(self.ok)}


@dataclass
class ItemResult:
    """What happened to one ligament, tendon-only unit or muscle unit."""

    name: str
    kind: str                                  # "ligament", "tendon" or "muscle"
    parts: list[int] = field(default_factory=list)
    bones: tuple[str, ...] = ()                # the end bones used (two), or the one
    mode: str = "none"                         # "centreline", "link", "rigid" or "none"
    L0: float = 0.0
    L_b: float = 0.0
    lam: float = 1.0                           # belly stretch (muscle), uniform otherwise
    tendon_L0: float = 0.0                     # reference length of the tendon segments
    tendon_error: float | None = None          # max relative error of their bent length
    crossed: list[JointCrossing] = field(default_factory=list)
    nodes_moved: int = 0
    fibre_stretch: dict | None = None          # {"n", "min", "mean", "max"} of l / l0
    mesh: dict | None = None                   # final-mesh quality, see _mesh_quality
    #: link mode: degrees between the chord of the posed ends and the reference tangent at
    #: each end as its bone carries it (how far the link curve turns between them)
    end_turn: tuple[float, float] | None = None
    #: measured on the written mesh: {"L0", "L", "strain", "tendon_error"} -- the length
    #: of the polyline through the attachment centroids, the slice centroids of the nodes
    #: (binned by their reference parameter) and the junction centroids, reference
    #: against written; ``tendon_error`` the largest relative change of a tendon segment
    final: dict | None = None
    _probe: tuple | None = field(default=None, repr=False)

    @property
    def strain(self) -> float:
        """``L_b / L0 - 1`` (the uniform strain of a ligament or tendon-only unit)."""
        return self.L_b / self.L0 - 1.0 if self.L0 > 0 else 0.0

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "parts": [int(p) for p in self.parts],
                "bones": list(self.bones), "mode": self.mode, "L0": float(self.L0),
                "L_b": float(self.L_b), "lambda": float(self.lam),
                "strain": float(self.strain), "tendon_L0": float(self.tendon_L0),
                "tendon_error": None if self.tendon_error is None
                else float(self.tendon_error),
                "crossed": [c.to_dict() for c in self.crossed],
                "nodes_moved": int(self.nodes_moved),
                "fibre_stretch": None if self.fibre_stretch is None
                else {k: (int(v) if k == "n" else float(v))
                      for k, v in self.fibre_stretch.items()},
                "mesh": None if self.mesh is None else dict(self.mesh),
                "end_turn": None if self.end_turn is None else [float(t) for t in self.end_turn],
                "final": None if self.final is None else dict(self.final)}


@dataclass
class SoftTissueMap:
    """What :func:`map_soft_tissue` did. See the module docstring."""

    items: dict[str, ItemResult] = field(default_factory=dict)
    warnings: list[Skip] = field(default_factory=list)
    nodes_moved: int = 0
    _lines: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)

    def centreline(self, item: str) -> tuple[np.ndarray, np.ndarray]:
        """``(reference, bent)`` polylines of an item, each ``(n, 3)`` and of the same
        ``n`` (points at equal reference parameters ``s``), for plots and debugging.

        Raises
        ------
        KeyError
            For an item without a centreline (moved rigidly, not moved, or unknown).
        """
        if item not in self._lines:
            raise KeyError(f"no centreline for {item!r}; items with one: "
                           f"{sorted(self._lines)}")
        ref, bent = self._lines[item]
        return ref.copy(), bent.copy()

    def summary(self) -> str:
        """A readable report: lengths, stretch, joints crossed, fibre stretch, warnings."""
        out = ["Soft tissue", f"  {len(self.items)} items, {self.nodes_moved} nodes moved"]
        for r in self.items.values():
            head = f"\n{r.kind} {r.name}: {r.mode}"
            if r.bones:
                head += " (" + " - ".join(r.bones) + ")"
            out.append(head)
            if r.mode in ("centreline", "link"):
                if r.kind == "muscle":
                    out.append(f"  L0 {r.L0:.6g} -> {r.L_b:.6g}, belly lambda {r.lam:.4f}")
                else:
                    out.append(f"  L0 {r.L0:.6g} -> {r.L_b:.6g}, strain {100 * r.strain:+.3f} %")
                if r.tendon_error is not None:
                    out.append(f"  tendon segments {r.tendon_L0:.6g}, length error "
                               f"{r.tendon_error:.2e} (relative)")
                if r.final is not None:
                    f = r.final
                    out.append(f"  written mesh: L0 {f['L0']:.6g} -> {f['L']:.6g}, strain "
                               f"{100 * f['strain']:+.3f} %"
                               + ("" if f["tendon_error"] is None else
                                  f", tendon length error {f['tendon_error']:.2e}"))
                if r.end_turn is not None:
                    out.append(f"  link: chord turned {r.end_turn[0]:.1f} / "
                               f"{r.end_turn[1]:.1f} deg against its ends")
                for c in r.crossed:
                    out.append(f"  crosses assembly {c.assembly} {c.title}: {c.angle:+.3f} deg, "
                               f"r {c.radius:.4g}, at s {c.s:.4g}, window {c.width:.4g}"
                               + ("" if c.ok else "  (J(1) differs from the posture)"))
            out.append(f"  {r.nodes_moved} nodes")
            if r.fibre_stretch:
                f = r.fibre_stretch
                out.append(f"  fibres: {f['n']} elements, l/l0 min {f['min']:.4f} "
                           f"mean {f['mean']:.4f} max {f['max']:.4f}")
            if r.mesh and r.mesh["solids"]:
                m = r.mesh
                out.append(f"  mesh: {m['solids']} solids, {m['inverted']} inverted, "
                           f"J/J0 min {m['min_jacobian_ratio']:.4f}, "
                           f"volume {m['volume_ratio']:.4f}")
        out.append(f"\nWarnings ({len(self.warnings)})")
        out.extend(f"  {w}" for w in self.warnings)
        return "\n".join(out)

    def to_dict(self) -> dict:
        """A JSON-serialisable description of the result."""
        return {"items": {k: v.to_dict() for k, v in self.items.items()},
                "nodes_moved": int(self.nodes_moved),
                "warnings": [{"what": w.what, "why": w.why} for w in self.warnings]}


# -- small geometry ------------------------------------------------------------------

def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rodrigues(axis: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(n, 3, 3)`` about the unit ``axis`` by the angles ``phi``."""
    c, s = np.cos(phi)[:, None, None], np.sin(phi)[:, None, None]
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(axis, axis)


def _interp(s, grid, values):
    """Linear interpolation of ``values`` (``(m, 3)``) at ``s``."""
    return np.column_stack([np.interp(s, grid, values[:, i]) for i in range(3)])


def _build_centreline(x: np.ndarray, a: np.ndarray, b: np.ndarray, slices: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    """The reference polyline ``(points, s)`` from ``a`` to ``b`` through the nodes ``x``."""
    chord = b - a
    length = float(np.linalg.norm(chord))
    e = chord / length
    t = (x - a) @ e
    on = (t >= 0.0) & (t <= length)
    xs, ts = x[on], t[on]
    nb = int(min(slices, max(1, len(xs) // 4)))
    pts = [a]
    if len(xs):
        idx = np.minimum((ts / length * nb).astype(np.int64), nb - 1)
        cnt = np.bincount(idx, minlength=nb)
        sums = np.column_stack([np.bincount(idx, weights=xs[:, i], minlength=nb)
                                for i in range(3)])
        pts.extend(sums[cnt > 0] / cnt[cnt > 0, None])
    pts.append(b)
    p = np.array(pts, dtype=np.float64)
    for _ in range(_SMOOTH):
        if len(p) > 2:
            p[1:-1] = 0.5 * p[1:-1] + 0.25 * (p[:-2] + p[2:])
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    targets = np.linspace(0.0, cum[-1], _NODES)
    q = _interp(targets, cum, p)
    q[0], q[-1] = a, b
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return q, s


def _project(x: np.ndarray, q: np.ndarray, s: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
    """Closest centreline point of every node: ``(s_n, C(s_n))``."""
    p0, d = q[:-1], np.diff(q, axis=0)
    dd = np.einsum("ij,ij->i", d, d)
    out_s = np.empty(len(x))
    out_c = np.empty((len(x), 3))
    for lo in range(0, len(x), _CHUNK):
        xc = x[lo:lo + _CHUNK]
        rel = xc[:, None, :] - p0[None]
        t = np.clip(np.einsum("nmj,mj->nm", rel, d) / dd, 0.0, 1.0)
        proj = p0[None] + t[..., None] * d[None]
        dist = np.einsum("nmj,nmj->nm", xc[:, None, :] - proj, xc[:, None, :] - proj)
        j = np.argmin(dist, axis=1)
        r = np.arange(len(xc))
        out_s[lo:lo + _CHUNK] = s[j] + t[r, j] * np.sqrt(dd[j])
        out_c[lo:lo + _CHUNK] = proj[r, j]
    return out_s, out_c


def _central(p: np.ndarray) -> np.ndarray:
    """Unit tangents at the samples of a polyline by central differences (a
    zero-length step gives a zero vector, not NaN)."""
    t = np.empty_like(p)
    t[1:-1] = p[2:] - p[:-2]
    t[0], t[-1] = p[1] - p[0], p[-1] - p[-2]
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)


# -- the bend --------------------------------------------------------------------------

@dataclass
class _Hinge:
    """One crossed joint, as it enters ``M(s)``."""

    assembly: int
    pivot: np.ndarray
    axis: np.ndarray           # unit rotation axis (already signed along the path)
    angle: float               # radians, along the path
    ok: bool
    s: float = 0.0
    radius: float = 0.0
    base: float = 0.0          # r |theta|
    vt: float = 0.0            # speed of the centreline along its tangent
    lo: float = 0.0
    width: float = 0.0

    def fraction(self, s):
        return _smoothstep((s - self.lo) / self.width)


class _Bend:
    """``M(s)``: the rigid motion that carries the reference centreline's point ``s``."""

    def __init__(self, t_a: tuple[np.ndarray, np.ndarray], hinges: list[_Hinge]) -> None:
        self.t_a = t_a
        self.hinges = hinges

    def __call__(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(s)
        r = np.broadcast_to(self.t_a[0], (n, 3, 3)).copy()
        t = np.broadcast_to(self.t_a[1], (n, 3)).copy()
        for h in self.hinges:
            rk = _rodrigues(h.axis, h.fraction(s) * h.angle)
            shift = h.pivot - rk @ h.pivot                 # x -> R x + shift
            t = t + np.einsum("nij,nj->ni", r, shift)
            r = r @ rk
        return r, t


class _Link:
    """``M(s)`` of an item that does not wrap: it only spans two bones.

    When every bend window is as long as the item (``r |theta| >= L0``) the joints lie
    too far away for the item to be wound round them, and turning the item about
    those pivots piece by piece would sweep it through arcs the bones never make. The
    item then lies on a cubic Hermite curve between its two posed ends that leaves each
    end along the reference tangent there as that end's bone carries it (tangent length
    the chord), so the elements at the attachments are not sheared against their bone;
    it is turned from the orientation of bone A to that of bone B (smoothstep over
    ``s``). With both tangents along the chord the curve is the straight line.
    """

    def __init__(self, t_a, t_b, a, b, l0, curve, tan_a, tan_b) -> None:
        self.r_a = t_a[0]
        self.rel = _rotation().from_matrix(t_a[0].T @ t_b[0]).as_rotvec()
        self.p_a = t_a[0] @ a + t_a[1]
        self.p_b = t_b[0] @ b + t_b[1]
        chord = float(np.linalg.norm(self.p_b - self.p_a))
        self.m_a = chord * _unit(t_a[0] @ tan_a)
        self.m_b = chord * _unit(t_b[0] @ tan_b)
        self.l0, self.curve = l0, curve

    def __call__(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ang = float(np.linalg.norm(self.rel))
        axis = self.rel / ang if ang > 1e-12 else np.array([0.0, 0.0, 1.0])
        u = np.asarray(s, dtype=float) / self.l0
        r = self.r_a @ _rodrigues(axis, _smoothstep(u) * ang)
        u2, u3 = u * u, u * u * u
        pos = (np.outer(2 * u3 - 3 * u2 + 1, self.p_a) + np.outer(u3 - 2 * u2 + u, self.m_a)
               + np.outer(-2 * u3 + 3 * u2, self.p_b) + np.outer(u3 - u2, self.m_b))
        return r, pos - np.einsum("nij,nj->ni", r, self.curve(s))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _chain(kin, label: int) -> list[int]:
    out = [int(label)]
    while True:
        p = kin.parent(out[-1])
        if p is None:
            return out
        out.append(int(p))


def _path(kin, a: int, b: int) -> list[tuple[int, int]] | None:
    """The links from assembly ``a`` to ``b`` as ``(child, +1/-1)``: ``+1`` going down
    to the child, ``-1`` going up from it. ``None`` without a common ancestor."""
    ca, cb = _chain(kin, a), _chain(kin, b)
    common = next((x for x in ca if x in set(cb)), None)
    if common is None:
        return None
    up = [(x, -1) for x in ca[:ca.index(common)]]
    down = [(x, +1) for x in reversed(cb[:cb.index(common)])]
    return up + down


def _hinges(bone_pose, owner_a: int, owner_b: int, warnings: list[Skip], name: str
            ) -> list[_Hinge] | None:
    """The joints between two assemblies with their relative rotations."""
    kin, posture = bone_pose.kinematics, bone_pose.posture
    path = _path(kin, owner_a, owner_b)
    if path is None:
        warnings.append(Skip(name, f"assemblies {owner_a} and {owner_b} have no common "
                                   "ancestor; not moved"))
        return None
    out = []
    for child, sign in path:
        joint = kin.joints.get(child)
        if joint is None:
            warnings.append(Skip(name, f"assembly {child} on the path between the end bones "
                                       "has no joint in the kinematics; not moved"))
            return None
        parent = int(joint.parent)
        rp, tp = posture.transform(parent)
        rc, tc = posture.transform(child)
        rel = rp.T @ rc
        c = np.asarray(joint.pivot, dtype=float)
        rv = _rotation().from_matrix(rel).as_rotvec()
        # J(1) = rotation about c by rel: compare with T_parent^-1 T_child
        want = rp.T @ (tc - tp)
        have = c - rel @ c
        ok = bool(np.max(np.abs(want - have)) <= _REL_TOL * max(1.0, float(np.abs(c).max())))
        if not ok:
            warnings.append(Skip(name, f"joint of assembly {child}: the rotation about its "
                                       "pivot does not reproduce T_parent^-1 T_child "
                                       f"(off by {np.max(np.abs(want - have)):.3g})"))
        ang = float(np.linalg.norm(rv))
        axis = rv / ang if ang > 1e-12 else np.array([0.0, 0.0, 1.0])
        out.append(_Hinge(child, c, axis, sign * ang, ok))
    return out


# -- length distribution ---------------------------------------------------------------

def _distribution(grid: np.ndarray, l0: float, l_b: float, s_a: float, s_b: float,
                  ramp: float) -> tuple[np.ndarray, np.ndarray, float]:
    """``(slope m, g, lambda)`` on ``grid`` for a muscle: tendons slope 1, belly the rest.

    ``s_a`` and ``s_b`` bound the belly (0 and ``l0`` on a side without tendon, where the
    ramp starts at the bone). The
    slope changes from 1 to the belly's over ``ramp`` (inside the belly); the belly
    slope is solved so that ``g(l0) = l_b`` exactly.
    """
    belly = s_b - s_a
    r = max(min(ramp, 0.5 * belly), 1e-12 * max(l0, 1e-300))
    wb = _smoothstep((grid - s_a) / r) * (1.0 - _smoothstep((grid - (s_b - r)) / r))
    area = float(np.trapezoid(wb, grid))
    lam_core = 1.0 + (l_b - l0) / area if area > 0 else 1.0
    lam = (l_b - (l0 - belly)) / belly
    m = 1.0 + (lam_core - 1.0) * wb
    g = np.r_[0.0, np.cumsum(0.5 * (m[1:] + m[:-1]) * np.diff(grid))]
    return m, g, lam


# -- the items ------------------------------------------------------------------------

@dataclass
class _Item:
    name: str
    kind: str
    parts: list[int]
    attachments: list
    junction: list[int] = field(default_factory=list)
    fibres: list[int] = field(default_factory=list)
    fibre_parts: list[int] = field(default_factory=list)


def _items(anatomy: Anatomy, kinds) -> list[_Item]:
    out: list[_Item] = []
    if "ligaments" in kinds:
        for pid in sorted(anatomy.ligaments):
            out.append(_Item(f"ligament {anatomy._name(pid)}", "ligament", [pid],
                             [a for a in anatomy.attachments if a.part == pid]))
    for u in anatomy.units:
        kind = "muscle" if u.muscle_parts else "tendon"
        if kind == "muscle" and "muscles" not in kinds:
            continue
        if kind == "tendon" and "tendons" not in kinds:
            continue
        out.append(_Item(u.name, kind, u.parts, list(u.attachments), list(u.junction_nodes),
                         list(u.fibre_elements), list(u.fibre_parts)))
    return out


def _centroids(ref: NodeCoordinates, attachments) -> dict[str, np.ndarray]:
    """Reference coordinates of the attachment nodes per bone (union over the item's
    parts), from the reference state ``ref``."""
    out = {}
    for bone, ids in attachment_nodes(attachments).items():
        xyz, found = ref.get(ids)
        if found.any():
            out[bone] = xyz[found]
    return out


def _rigid(xyz: np.ndarray, rt) -> np.ndarray:
    r, t = rt
    return xyz @ r.T + t


def map_soft_tissue(deck, anatomy: Anatomy, bone_pose, *,
                    items=("ligaments", "tendons", "muscles"), slices: int = 24,
                    ramp: float = 0.05) -> SoftTissueMap:
    """Move the ligaments, tendons and muscles of ``deck`` after the bones.

    See the module docstring for the method. The deck is changed in place; the bones
    (already moved by :func:`~HBMToolbox.Tools.positioning.bones.pose_bones`) are not
    touched.

    Parameters
    ----------
    deck, anatomy, bone_pose
        The model, its :func:`~HBMToolbox.Tools.positioning.anatomy.discover` result and
        the :class:`~HBMToolbox.Tools.positioning.bones.BonePose` of step 2.
    items : sequence of {"ligaments", "tendons", "muscles"}
        Which to map: ``"tendons"`` are the tendon-only units (no muscle part),
        ``"muscles"`` the units with a muscle part, their tendons included.
    slices : int
        Number of slices the centreline is averaged in (fewer for few nodes).
    ramp : float
        Length over which the stretch changes from the tendon's to the belly's, as a
        fraction of the item's length.

    Returns
    -------
    SoftTissueMap

    Raises
    ------
    ValueError
        For an unknown item kind, ``slices < 2`` or ``ramp <= 0``, or when an item would
        get non-finite coordinates (nothing is written then).
    """
    kinds = (items,) if isinstance(items, str) else tuple(items)
    bad = [k for k in kinds if k not in ITEM_KINDS]
    if bad:
        raise ValueError(f"unknown item kind {bad}; options: {list(ITEM_KINDS)}")
    if slices < 2:
        raise ValueError(f"slices must be at least 2, got {slices}")
    if not ramp > 0.0:
        raise ValueError(f"ramp must be positive (a fraction of the item's length), got {ramp}")
    result = SoftTissueMap()
    warn = result.warnings
    graph = deck.graph
    coords = NodeCoordinates(deck)                 # the deck as it is (bones posed)
    ref = getattr(bone_pose, "reference", None)    # the reference state of every node
    if ref is None:
        ref = _reference_coordinates(graph, coords, anatomy, bone_pose)

    bone_parts = [p for pids in anatomy.bones.values() for p in pids]
    bone_nodes = (sorted_unique(np.asarray(graph.part_node_pairs(bone_parts)[0], dtype=np.int64))
                  if bone_parts else np.empty(0, dtype=np.int64))

    proposals: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for item in _items(anatomy, kinds):
        res = ItemResult(item.name, item.kind, list(item.parts))
        result.items[item.name] = res
        nodes, _ = graph.part_node_pairs(sorted(item.parts))
        nodes = sorted_unique(np.asarray(nodes, dtype=np.int64))
        nodes = nodes[~in_sorted(nodes, bone_nodes)]
        xyz, found = ref.get(nodes)
        nodes, xyz = nodes[found], xyz[found]
        ends = _centroids(ref, item.attachments)
        bones = sorted(ends)

        if not bones:
            warn.append(Skip(item.name, "attached to no bone; not moved"))
            continue
        owners = {b: bone_pose.bone_owner.get(b, 0) for b in bones}
        free = [b for b in bones if not owners[b]]
        if free:
            warn.append(Skip(item.name, f"bone(s) {free} carried by no assembly; not moved"))
            continue
        if len(bones) > 1:
            if len(bones) > 2:
                cents = {b: ends[b].mean(axis=0) for b in bones}
                pairs = [(np.linalg.norm(cents[p] - cents[q]), p, q)
                         for i, p in enumerate(bones) for q in bones[i + 1:]]
                _, pa, pb = max(pairs)
                warn.append(Skip(item.name, f"attached to {len(bones)} bones {bones}: the "
                                            f"centreline runs between the farthest pair "
                                            f"{pa}, {pb}; the attachments on the others go "
                                            "with their bones exactly, but one centreline "
                                            "does not follow several heads"))
                bones = [pa, pb]
            if owners[bones[0]] == owners[bones[1]]:
                bones = bones[:1]
        res.bones = tuple(bones)

        if len(bones) == 1:
            res.mode = "rigid"
            if len(ends) == 1:
                warn.append(Skip(item.name, f"attached to one bone only ({bones[0]}); "
                                            "moved rigidly with it"))
            new = _rigid(xyz, bone_pose.transform(bones[0]))
            exact = np.zeros(len(nodes), dtype=bool)
            for ids in attachment_nodes(item.attachments).values():
                exact |= in_sorted(nodes, ids)
            proposals.append((item.name, nodes, new, exact))
            res.nodes_moved = len(nodes)
            continue

        out = _centreline_item(ref, bone_pose, item, res, nodes, xyz, ends, bones,
                               slices, ramp, warn, result)
        if out is not None:
            proposals.append((item.name, nodes, *out))
            res.nodes_moved = len(nodes)
        else:
            res.mode = "none"
            res.bones = ()

    # resolve the nodes asked for by several items, then write
    for name, _pid, new, _ex in proposals:
        if not np.isfinite(new).all():
            raise ValueError(f"{name}: the mapping gave non-finite coordinates "
                             f"({int((~np.isfinite(new).all(axis=1)).sum())} nodes); "
                             "nothing was written")
    fibre_before = _fibre_ends(graph, ref, anatomy, result, bone_nodes)
    solids = {p[0]: _item_solids(graph, ref, result.items[p[0]].parts) for p in proposals}
    if proposals:
        uniq, new = _resolve(proposals, bone_pose, warn)
        result.nodes_moved = int(deck.geometry.overlay(uniq, new))
        coords.update(uniq, new)
    _fibre_stretch(coords, result, fibre_before)
    for res in result.items.values():
        if res._probe is None:
            continue
        res.final = _final_lengths(ref, coords, res._probe)
        res._probe = None
        f = res.final
        if res.kind != "muscle" and abs(f["strain"]) > _STRAIN_WARN:
            warn.append(Skip(res.name, f"{res.kind} strain {100 * f['strain']:+.2f} % "
                                       f"(written mesh) exceeds {100 * _STRAIN_WARN:.0f} %"))
        if f["tendon_error"] is not None and f["tendon_error"] > _TENDON_WARN:
            warn.append(Skip(res.name, f"its tendons change length by up to "
                                       f"{100 * f['tendon_error']:.2f} % (written mesh)"))
    for name, (conn, j0) in solids.items():
        res = result.items[name]
        res.mesh = _mesh_quality(coords, conn, j0)
        m = res.mesh
        if m["inverted"]:
            warn.append(Skip(name, f"{m['inverted']} of {m['solids']} solid elements inverted "
                                   f"(J/J0 down to {m['min_jacobian_ratio']:.3g})"))
        elif m["solids"] and m["min_jacobian_ratio"] < _JAC_WARN:
            warn.append(Skip(name, f"solid elements nearly flat: J/J0 down to "
                                   f"{m['min_jacobian_ratio']:.3g}"))
    return result


def _final_lengths(ref: NodeCoordinates, now: NodeCoordinates, probe) -> dict:
    """Lengths of an item measured on the written mesh against the reference (see
    ``ItemResult.final``)."""
    nodes, s_n, l0, a_ids, b_ids, s_a, s_b, jlo, jhi, slices = probe

    def centroid(c: NodeCoordinates, ids):
        if ids is None or not len(ids):
            return None
        x, f = c.get(ids)
        return x[f].mean(axis=0) if f.any() else None

    def polyline(c: NodeCoordinates, lo, hi, first, last) -> float:
        sel = (s_n >= lo) & (s_n <= hi)
        k = max(1, round(slices * (hi - lo) / l0)) if l0 > 0 else 1
        edges = np.linspace(lo, hi, k + 1)
        x, _ = c.get(nodes[sel])
        b = np.clip(np.searchsorted(edges, s_n[sel], side="right") - 1, 0, k - 1)
        pts = [first] if first is not None else []
        for i in range(k):
            if (b == i).any():
                pts.append(x[b == i].mean(axis=0))
        if last is not None:
            pts.append(last)
        pts = np.array(pts)
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0

    def both(lo, hi, first_ids, last_ids):
        r = polyline(ref, lo, hi, centroid(ref, first_ids), centroid(ref, last_ids))
        w = polyline(now, lo, hi, centroid(now, first_ids), centroid(now, last_ids))
        return r, w

    big0, big = both(0.0, l0, a_ids, b_ids)
    errs = []
    if s_a is not None:
        r, w = both(0.0, s_a, a_ids, jlo)
        if r > 0:
            errs.append(abs(w / r - 1.0))
    if s_b is not None:
        r, w = both(s_b, l0, jhi, b_ids)
        if r > 0:
            errs.append(abs(w / r - 1.0))
    return {"L0": big0, "L": big, "strain": big / big0 - 1.0 if big0 > 0 else 0.0,
            "tendon_error": max(errs) if errs else None}


def _resolve(proposals, bone_pose, warn) -> tuple[np.ndarray, np.ndarray]:
    """``(node ids, coordinates)`` to write for this call's items.

    The proposals of earlier calls (kept on ``bone_pose``) take part, so splitting the
    items over calls gives what one call gives. Per node: the proposals that put it
    exactly on a bone (an attachment) win over those of a mapping; of several of a kind
    the average is taken. Shared nodes are warned per item, and so are attachment
    targets that disagree.
    """
    store = getattr(bone_pose, "soft_proposals", None)
    if store is None:
        store = {}
    for name, ids, xyz, exact in proposals:
        store[name] = (ids, xyz, exact)
    names = list(store)
    ids = np.concatenate([store[n][0] for n in names])
    xyz = np.concatenate([store[n][1] for n in names])
    exact = np.concatenate([store[n][2] for n in names]).astype(float)
    owner = np.concatenate([np.full(len(store[n][0]), i) for i, n in enumerate(names)])
    uniq = sorted_unique(ids)
    inv = np.searchsorted(uniq, ids)
    cnt = np.bincount(inv, minlength=len(uniq))
    n_exact = np.bincount(inv, weights=exact, minlength=len(uniq))
    # weight 1 for the proposals of the winning kind of their node, 0 for the others
    w = np.where(n_exact[inv] > 0, exact, 1.0)
    tot = np.bincount(inv, weights=w, minlength=len(uniq))
    out = np.column_stack([np.bincount(inv, weights=w * xyz[:, i], minlength=len(uniq))
                           for i in range(3)]) / tot[:, None]
    # disagreeing attachment targets
    spread = np.zeros(len(uniq))
    np.maximum.at(spread, inv, np.where(exact > 0, np.linalg.norm(xyz - out[inv], axis=1), 0.0))
    scale = max(float(np.abs(xyz).max()), 1.0) if len(xyz) else 1.0
    mine = {p[0] for p in proposals}
    for i, name in enumerate(names):
        if name not in mine:
            continue
        sel = owner == i
        shared = cnt[inv[sel]] > 1
        if shared.any():
            others = sorted({names[j] for j in owner[np.isin(inv, inv[sel][shared])]} - {name})
            pinned = int(np.count_nonzero(shared & (n_exact[inv[sel]] > 0)))
            warn.append(Skip(name, f"{int(shared.sum())} nodes shared with {others}: "
                                   f"{pinned} go where an attachment puts them, the rest to "
                                   "the average"))
        bad = int(np.count_nonzero(spread[inv[sel]] > 1e-9 * scale))
        if bad:
            warn.append(Skip(name, f"{bad} attachment nodes are put on bones in different "
                                   "places by several items; moved to the average"))
    if store is not getattr(bone_pose, "soft_proposals", None):
        try:
            bone_pose.soft_proposals = store
        except AttributeError:
            pass
    want = sorted_unique(np.concatenate([p[1] for p in proposals]))
    at = np.searchsorted(uniq, want)
    return want, out[at]


def _centreline_item(coords, bone_pose, item: _Item, res: ItemResult, nodes, x, ends, bones,
                     slices, ramp_frac, warn, result):
    """Map one item along its bent centreline. Returns the new coordinates or ``None``."""
    name = item.name
    a_name, b_name = bones
    a = ends[a_name].mean(axis=0)
    b = ends[b_name].mean(axis=0)
    chord = float(np.linalg.norm(b - a))
    if chord < 1e-12 * max(1.0, float(np.abs(a).max())):
        warn.append(Skip(name, "the two end centroids coincide; not moved"))
        return None
    hinges = _hinges(bone_pose, bone_pose.bone_owner[a_name], bone_pose.bone_owner[b_name],
                     warn, name)
    if hinges is None:
        return None

    q, sv = _build_centreline(x, a, b, slices)
    l0 = float(sv[-1])
    tang = _central(q)
    s_n, c_n = _project(x, q, sv)
    off = x - c_n

    # bend windows -------------------------------------------------------------------
    dense = np.unique(np.r_[np.linspace(0.0, l0, _DENSE + 1), sv])
    cd = _interp(dense, sv, q)
    for h in hinges:
        rel = cd - h.pivot
        perp = rel - np.outer(rel @ h.axis, h.axis)
        dist = np.linalg.norm(perp, axis=1)
        k = int(np.argmin(dist))
        h.s, h.radius = float(dense[k]), float(dist[k])
        h.base = max(h.radius * abs(h.angle), 1e-3 * l0)
        t_ref = _interp(np.array([h.s]), sv, tang)[0]
        h.vt = float(h.angle * np.cross(h.axis, cd[k] - h.pivot) @ t_ref)

    s_of = [h.s for h in hinges if abs(h.angle) > 1e-12]
    if any(s2 < s1 - 1e-9 for s1, s2 in zip(s_of, s_of[1:], strict=False)):
        warn.append(Skip(name, "the joints are met in a different order along the item than "
                               "along the tree path; the bend may twist"))
    t_a = bone_pose.posture.transform(bone_pose.bone_owner[a_name])
    t_b = bone_pose.posture.transform(bone_pose.bone_owner[b_name])
    moving = [h for h in hinges if abs(h.angle) > 1e-12]
    td = _central(cd)                 # the same scheme as the bent curve's tangents below
    tv0 = _interp(s_n, dense, td)
    tv0 /= np.linalg.norm(tv0, axis=1, keepdims=True)
    thick = float(np.percentile(np.linalg.norm(off - (off * tv0).sum(1, keepdims=True) * tv0,
                                               axis=1), 95.0)) if len(off) else 0.0

    def build(mult: float):
        """The bend with the flexor-side windows at ``mult * |v . T|`` (at least ``r theta``)."""
        crowded = False
        for h in hinges:
            w = h.base
            if h.vt < 0.0 and abs(h.angle) > 1e-12:
                w = max(w, mult * abs(h.vt))
            if w > l0:
                crowded = crowded or (h.vt < 0.0)
                w = l0
            h.width = w
            h.lo = float(np.clip(h.s - 0.5 * w, 0.0, l0 - w))
        if moving and (crowded or all(h.width >= l0 * (1.0 - 1e-9) for h in moving)):
            return _Link(t_a, t_b, a, b, l0, lambda s_: _interp(s_, sv, q), tang[0], tang[-1])
        return _Bend(t_a, hinges)

    def min_radius(bend_) -> float:
        """Smallest radius of curvature of the bent curve."""
        r_, t_ = bend_(dense)
        pts = np.einsum("nij,nj->ni", r_, cd) + t_
        seg = np.diff(pts, axis=0)
        ds = np.linalg.norm(seg, axis=1)
        tn = seg / np.maximum(ds, 1e-300)[:, None]
        turn = np.linalg.norm(np.diff(tn, axis=0), axis=1)
        arc = 0.5 * (ds[1:] + ds[:-1])
        kappa = turn / np.maximum(arc, 1e-300)
        return 1.0 / max(float(kappa.max()), 1e-300) if len(kappa) else np.inf

    # Flexor side: the centreline there moves against its own tangent (v . T < 0), so the
    # curve speed is 1 - f'(s) |v . T|, and the smoothstep's peak slope 1.5 / w drives it
    # to zero or below for w = r |theta|: a cusp. The window is widened, from w >= 3 |v . T|
    # (speed >= 0.5) until the bent curve nowhere turns sharper than a radius of four
    # times the item's thickness (what is left of a section on the inside of the bend),
    # or the window is the whole item and the item lies on the link curve between its
    # posed ends instead. The item bowstrings across the flexor side; on the extensor side
    # (w = r |theta|) it wraps the joint.
    mult = 3.0
    bend = build(mult)
    if any(h.vt < 0.0 and abs(h.angle) > 1e-12 for h in hinges):
        while not isinstance(bend, _Link) and min_radius(bend) < _MIN_RADIUS * thick and mult < 50:
            mult *= 1.15
            bend = build(mult)
    if isinstance(bend, _Link):
        # the chord between the posed ends against the reference tangent at each end as
        # that end's bone carries it: how far the Hermite curve has to turn between them
        # (past 90 degrees it leaves an end backwards: an S or a loop). Whether the mesh
        # survives the bend is checked on the written mesh (``mesh``).
        chord = bend.p_b - bend.p_a
        turns = []
        for t_end, tan in ((t_a, tang[0]), (t_b, tang[-1])):
            c = t_end[0] @ tan
            cos = float(chord @ c) / max(float(np.linalg.norm(chord) * np.linalg.norm(c)), 1e-300)
            turns.append(math.degrees(math.acos(min(1.0, max(-1.0, cos)))))
        res.end_turn = (turns[0], turns[1])
        if max(turns) > _TURN_WARN:
            warn.append(Skip(name, f"link mode: the chord between the ends turns "
                                   f"{turns[0]:.1f} deg against {a_name} and {turns[1]:.1f} deg "
                                   f"against {b_name}: the curve leaves an end backwards; "
                                   "expect inverted elements"))
    res.crossed = [JointCrossing(
        h.assembly, bone_pose.angles[h.assembly].title if h.assembly in bone_pose.angles else "",
        math.degrees(h.angle), h.radius, h.s, h.width, h.ok) for h in hinges]

    # the bent curve ---------------------------------------------------------------------
    rb, tb = bend(dense)
    bent = np.einsum("nij,nj->ni", rb, cd) + tb
    ell = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(bent, axis=0), axis=1))]
    l_b = float(ell[-1])
    res.L0, res.L_b = l0, l_b

    # the length distribution -------------------------------------------------------------
    grid = np.unique(np.r_[np.linspace(0.0, l0, _GRID + 1), sv])
    s_a, s_b, tend_a, tend_b = 0.0, l0, False, False
    if item.kind == "muscle" and item.junction:
        jx, jf = coords.get(np.array(item.junction, dtype=np.int64))
        js, _ = _project(jx[jf], q, sv)
        lo, hi = js[js < 0.5 * l0], js[js >= 0.5 * l0]
        if len(lo):
            s_a, tend_a = float(lo.mean()), True
        if len(hi):
            s_b, tend_b = float(hi.mean()), True
    ramp = ramp_frac * l0
    if item.kind == "muscle":
        has_ends = False
        belly = s_b - s_a
        lam = (l_b - (l0 - belly)) / belly if belly > 0 else 1.0
        if belly <= 0 or lam <= _LAMBDA_MIN:
            warn.append(Skip(name, f"belly stretch {lam:.3g} is not possible with the tendons "
                                   "kept; every part is stretched alike"))
            tend_a = tend_b = has_ends = False
            s_a, s_b, lam = 0.0, l0, l_b / l0
        else:
            has_ends = True
            if lam <= _LAMBDA_BAD or not _LAMBDA_OK[0] <= lam <= _LAMBDA_OK[1]:
                warn.append(Skip(name, f"belly stretch lambda = {lam:.3f} is outside "
                                       f"{_LAMBDA_OK[0]}..{_LAMBDA_OK[1]}"
                                       + (" (collapsing)" if lam <= _LAMBDA_BAD else "")))
        # a side without tendon is a tendon of length 0: the slope is 1 where the belly
        # meets the bone, so the nodes tied to the bone stay where the bone puts them
        m, g, _ = _distribution(grid, l0, l_b, s_a, s_b, ramp) if has_ends else (
            np.full_like(grid, lam), grid * lam, lam)
        res.lam = lam
        tendon_l = s_a + (l0 - s_b)
        res.tendon_L0 = float(tendon_l)
    else:
        lam = l_b / l0
        res.lam = lam
        m, g = np.full_like(grid, lam), grid * lam
    m_n = np.interp(s_n, grid, m)

    # tendon length kept? -----------------------------------------------------------------
    def position(s_param):
        sigma = np.interp(np.interp(s_param, grid, g), ell, dense)
        r_, t_ = bend(sigma)
        return np.einsum("nij,nj->ni", r_, _interp(sigma, sv, q)) + t_

    if item.kind == "muscle" and (tend_a or tend_b):
        errs = []
        for lo_s, hi_s in [seg for seg in ((0.0, s_a) if tend_a else None,
                                           (s_b, l0) if tend_b else None) if seg]:
            if not hi_s - lo_s > 0:
                continue
            sel = grid[(grid >= lo_s) & (grid <= hi_s)]
            p = position(sel)
            errs.append(abs(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
                            - (hi_s - lo_s)) / (hi_s - lo_s))
        res.tendon_error = max(errs) if errs else None

    # the nodes -----------------------------------------------------------------------------
    sigma = np.interp(np.interp(s_n, grid, g), ell, dense)
    r_m, t_m = bend(sigma)
    tv = tv0
    par = (off * tv).sum(axis=1, keepdims=True) * tv
    if item.kind == "muscle":
        d = (1.0 / np.sqrt(m_n))[:, None]
        local = par + (off - par) * d
    else:
        local = off
    # turn the carried section onto the bent curve: the minimal rotation from R_M T_ref to
    # the curve's unit tangent, so the section stays perpendicular to it (no shear)
    tb = _central(bent)
    bt = _interp(sigma, dense, tb)
    bt /= np.maximum(np.linalg.norm(bt, axis=1, keepdims=True), 1e-300)
    at = np.einsum("nij,nj->ni", r_m, tv)
    cr = np.cross(at, bt)
    cs = np.einsum("ni,ni->n", at, bt)
    k = np.zeros((len(at), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0] = -cr[:, 2], cr[:, 1], cr[:, 2]
    k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -cr[:, 0], -cr[:, 1], cr[:, 0]
    q_t = np.eye(3) + k + (k @ k) / (1.0 + np.maximum(cs, -0.999999))[:, None, None]
    carried = np.einsum("nij,nj->ni", r_m, local)
    new = np.einsum("nij,nj->ni", r_m, _interp(sigma, sv, q)) + t_m \
        + np.einsum("nij,nj->ni", q_t, carried)

    # the nodes tied to a bone go with the bone, whatever their projection says -- every
    # attachment of the item, on the two end bones and on any other (a third head's
    # origin), each face on its own (two origins on one bone are two faces). Their
    # neighbours take the face's mean jump with them, fading over a quarter of the item
    # from the face (from the end, for a face at an end), so the element next to the
    # bone is not stretched by it.
    exact = []
    for att in item.attachments:
        if not bone_pose.bone_owner.get(att.bone):
            continue
        hit = in_sorted(nodes, np.asarray(sorted(att.nodes), dtype=np.int64))
        if hit.any():
            exact.append((att.bone, hit, _rigid(x[hit], bone_pose.transform(att.bone))))
    for bone, hit, target in exact:
        s_c = float(s_n[hit].mean())
        if bone == a_name and s_c < 0.5 * l0:
            dist_s = s_n
        elif bone == b_name and s_c >= 0.5 * l0:
            dist_s = l0 - s_n
        else:
            dist_s = np.abs(s_n - s_c)
        new += (target - new[hit]).mean(axis=0) * (1.0 - _smoothstep(dist_s / (0.25 * l0)))[:, None]
    pinned = np.zeros(len(nodes), dtype=bool)
    for _bone, hit, target in exact:
        new[hit] = target
        pinned |= hit

    result._lines[name] = (cd, bent)
    res.mode = "link" if isinstance(bend, _Link) else "centreline"
    jlo = jhi = None
    if tend_a or tend_b:
        jids = np.array(item.junction, dtype=np.int64)[jf]
        jlo = jids[js < 0.5 * l0] if tend_a else None
        jhi = jids[js >= 0.5 * l0] if tend_b else None
    ends_ids = attachment_nodes(item.attachments)
    res._probe = (nodes, s_n, l0, ends_ids.get(a_name), ends_ids.get(b_name),
                  s_a if tend_a else None, s_b if tend_b else None, jlo, jhi, slices)
    return new, pinned


# -- mesh quality ----------------------------------------------------------------------------

def _hex_jacobians(p: np.ndarray) -> np.ndarray:
    """``(M, 9)``: det of the trilinear map's Jacobian at the 2x2x2 Gauss points and the
    centre of each hex ``p`` ``(M, 8, 3)``. Negative where the element is locally inverted."""
    n, x = _HEX_NAT, _HEX_POINTS
    # dN_a/dxi_i at each point: (P, 8, 3)
    dn = np.empty((len(x), 8, 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        dn[:, :, i] = n[None, :, i] * (1 + n[None, :, j] * x[:, None, j]) \
            * (1 + n[None, :, k] * x[:, None, k]) / 8.0
    jac = np.einsum("pai,maj->mpij", dn, p)
    return np.linalg.det(jac)


def _reference_coordinates(graph, coords: NodeCoordinates, anatomy: Anatomy, bone_pose
                           ) -> NodeCoordinates:
    """A copy of ``coords`` with the bone nodes carried back to their reference position
    (step 2 moved them; the soft tissue has not moved yet)."""
    ref = object.__new__(NodeCoordinates)
    ref.ids, ref.xyz = coords.ids, coords.xyz.copy()
    for bone, pids in anatomy.bones.items():
        if not pids or not bone_pose.bone_owner.get(bone):
            continue
        ids = sorted_unique(np.asarray(graph.part_node_pairs(list(pids))[0], dtype=np.int64))
        xyz, found = ref.get(ids)
        r, t = bone_pose.transform(bone)
        ref.update(ids[found], (xyz[found] - t) @ r)
    return ref


def _item_solids(graph, coords: NodeCoordinates, parts) -> tuple[np.ndarray, np.ndarray]:
    """``(connectivity (M, 8), reference Jacobians (M, 9))`` of an item's eight-node solids
    and thick shells (tets and wedges as collapsed hexes included; ten-node tets not)."""
    from ...DynaParser.keywords.element import ElementSolidKeyword, ElementTshellKeyword
    rows = []
    for pid in parts:
        for kw, r in graph._part_rows.get(pid, ()):
            if not isinstance(kw, (ElementSolidKeyword, ElementTshellKeyword)):
                continue
            conn = np.asarray(kw.rows_connectivity(r), dtype=np.int64)
            if conn.shape[1] < 8 or (conn.shape[1] > 8 and (conn[:, 8:] != 0).any()):
                continue
            rows.append(conn[:, :8])
    conn = np.concatenate(rows) if rows else np.empty((0, 8), dtype=np.int64)
    xyz, found = coords.get(conn.ravel())
    ok = found.reshape(-1, 8).all(axis=1)
    conn = conn[ok]
    return conn, _hex_jacobians(xyz.reshape(-1, 8, 3)[ok])


def _mesh_quality(coords: NodeCoordinates, conn: np.ndarray, j0: np.ndarray) -> dict:
    """Quality of an item's solids in the written mesh, against the reference.

    ``inverted``: elements with a negative Jacobian at a Gauss point or the centre (where
    it was positive); ``min_jacobian_ratio``: the smallest ``J / J0`` there;
    ``volume_ratio``: signed volume over reference volume (Gauss quadrature), so an
    inverted element lowers it instead of adding its absolute volume.
    """
    if not len(conn):
        return {"solids": 0, "inverted": 0, "min_jacobian_ratio": 1.0, "volume_ratio": 1.0}
    xyz, _ = coords.get(conn.ravel())
    j1 = _hex_jacobians(xyz.reshape(-1, 8, 3))
    good = j0 > 0
    ratio = np.where(good, j1 / np.where(good, j0, 1.0), np.inf)
    v0 = float(j0[:, :8].sum())
    return {"solids": int(len(conn)),
            "inverted": int(((j1 <= 0) & good).any(axis=1).sum()),
            "min_jacobian_ratio": float(ratio.min()) if good.any() else 1.0,
            "volume_ratio": float(j1[:, :8].sum()) / v0 if v0 > 0 else 1.0}


# -- fibres ----------------------------------------------------------------------------------

def _fibre_ends(graph, coords: NodeCoordinates, anatomy: Anatomy, result: SoftTissueMap,
                bone_nodes) -> dict:
    """``{unit name: (n1, n2, reference length)}`` of the fibre elements of moved units."""
    out = {}
    for u in anatomy.units:
        res = result.items.get(u.name)
        if res is None or res.mode == "none" or not u.fibre_elements:
            continue
        want = sorted_unique(np.array(u.fibre_elements, dtype=np.int64))
        n1s, n2s = [], []
        for pid in u.fibre_parts:
            for kw, rows in graph._part_rows.get(pid, ()):
                conn = kw.rows_connectivity(rows)
                if conn.shape[1] < 2:
                    continue
                keep = in_sorted(np.asarray(kw.ids[rows], dtype=np.int64), want)
                n1s.append(conn[keep, 0].astype(np.int64))
                n2s.append(conn[keep, 1].astype(np.int64))
        if not n1s:
            continue
        n1, n2 = np.concatenate(n1s), np.concatenate(n2s)
        ok = ~(in_sorted(n1, bone_nodes) | in_sorted(n2, bone_nodes))
        n1, n2 = n1[ok], n2[ok]
        if not len(n1):
            continue
        x1, f1 = coords.get(n1)
        x2, f2 = coords.get(n2)
        good = f1 & f2
        l0 = np.linalg.norm(x1 - x2, axis=1)
        out[u.name] = (n1[good], n2[good], l0[good])
    return out


def _fibre_stretch(coords: NodeCoordinates, result: SoftTissueMap, before: dict) -> None:
    for name, (n1, n2, l0) in before.items():
        a, _ = coords.get(n1)
        b, _ = coords.get(n2)
        ok = l0 > 0
        if not ok.any():
            continue
        st = np.linalg.norm(a - b, axis=1)[ok] / l0[ok]
        result.items[name].fibre_stretch = {"n": int(ok.sum()), "min": float(st.min()),
                                            "mean": float(st.mean()), "max": float(st.max())}
