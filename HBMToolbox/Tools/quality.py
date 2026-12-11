"""HBMToolbox.Tools.quality -- element quality and negative-volume checks.

The node-moving tools (:class:`~HBMToolbox.Tools.KrigingInterpolator`,
:class:`~HBMToolbox.Tools.MeshSmoother`) can
distort or invert elements. :class:`MeshQuality` is their safety net: it scans a
deck's shells and solids and reports

* **negative-volume** solids (a folded/inverted element -- LS-DYNA aborts on these),
* **degenerate** elements (near-zero area or volume),
* poor **aspect ratio** (longest / shortest edge),
* quad **warpage** (out-of-plane twist, in degrees), and
* extreme shell **interior angles** (skew).

All checks are vectorised over the element blocks. The signed solid volume uses the
divergence theorem over the element's outward-wound faces, so it is correct for
concave and degenerate (tet / wedge stored as a collapsed hex) solids too.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import MeshQuality

    report = MeshQuality(read("model.k")).run()
    if not report.ok:
        print(report.summary())
        for issue in report.worst("negative_volume", 5):
            print(issue)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._arrays import in_sorted
from ..DynaParser import Deck
from ..DynaParser.keywords.element import (
    ElementShellKeyword,
    ElementSolidKeyword,
    ElementTshellKeyword,
)
from .report import CheckReport

#: The 12 edges and 6 outward-wound faces of an 8-node hex (0-based connectivity
#: indices). The face winding matches ``kriging._HEX_FACES`` -- normals point out of
#: a positively-oriented element, which the signed-volume sum relies on.
_HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
              (0, 4), (1, 5), (2, 6), (3, 7))
_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
              (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

#: Edge triples (0-based node indices) forming the corner Jacobian at each of a
#: hex's 8 nodes, oriented so an ideal element gives +1 at every corner. Used by
#: the scaled-Jacobian metric.
_HEX_CORNERS = (
    ((1, 0), (3, 0), (4, 0)),   # node 0: edges to 1, 3, 4
    ((2, 1), (0, 1), (5, 1)),   # node 1
    ((3, 2), (1, 2), (6, 2)),   # node 2
    ((0, 3), (2, 3), (7, 3)),   # node 3
    ((7, 4), (5, 4), (0, 4)),   # node 4
    ((4, 5), (6, 5), (1, 5)),   # node 5
    ((5, 6), (7, 6), (2, 6)),   # node 6
    ((6, 7), (4, 7), (3, 7)),   # node 7
)

#: Human-readable descriptions of each issue kind (for reports; as
#: ``connections.KINDS`` and ``materials.KINDS``).
KINDS = {
    "negative_volume": "inverted / negative-volume solid",
    "jacobian": "low/negative scaled Jacobian (locally inverted corner)",
    "degenerate": "degenerate (near-zero area/volume) element",
    "aspect_ratio": "high aspect ratio (longest/shortest edge)",
    "warpage": "warped quad (out-of-plane twist, deg)",
    "angle": "extreme interior angle (deg)",
}


@dataclass(frozen=True)
class QualityIssue:
    """One flagged element."""

    kind: str            # negative_volume | degenerate | aspect_ratio | warpage | angle
    element: int         # element id
    part: int            # part id
    element_type: str    # "solid" | "shell" | "tshell"
    value: float         # the offending metric value

    def __str__(self) -> str:
        return (f"{self.element_type} element {self.element} (part {self.part}): "
                f"{KINDS.get(self.kind, self.kind)} = {self.value:.4g}")


@dataclass
class QualityReport(CheckReport):
    """The result of :meth:`MeshQuality.run`.

    ``shells_checked`` / ``solids_checked`` count the elements actually measured
    (a thick shell counts with the solids, being measured as one);
    anything the check could not read is in :attr:`~.CheckReport.skipped` (and so
    :attr:`~.CheckReport.complete` is False), never folded into the counts.
    """

    issues: list[QualityIssue] = field(default_factory=list)
    shells_checked: int = 0
    solids_checked: int = 0

    @property
    def ok(self) -> bool:
        """True if no element was flagged (which is not "the mesh is fine" unless
        :attr:`~.CheckReport.complete` too)."""
        return not self.issues

    def by_kind(self, kind: str) -> list[QualityIssue]:
        """All issues of one ``kind`` (see :class:`QualityIssue`)."""
        return [i for i in self.issues if i.kind == kind]

    def counts(self) -> dict[str, int]:
        """Number of issues per kind (only non-zero kinds)."""
        out: dict[str, int] = {}
        for issue in self.issues:
            out[issue.kind] = out.get(issue.kind, 0) + 1
        return out

    def worst(self, kind: str, n: int = 10) -> list[QualityIssue]:
        """The ``n`` most extreme issues of ``kind``.

        "Most extreme" is the smallest value for volume/area/angle checks (most
        negative volume, thinnest sliver) and the largest for aspect/warpage.
        """
        items = self.by_kind(kind)
        reverse = kind in ("aspect_ratio", "warpage")
        return sorted(items, key=lambda i: i.value, reverse=reverse)[:n]

    def summary(self) -> str:
        """A one-block textual summary of the report."""
        header = (f"mesh quality: {self.shells_checked} shell(s), "
                  f"{self.solids_checked} solid(s) checked")
        if not self.complete:
            header += f" ({self.coverage()})"
        if self.ok:
            return header + " -- OK"
        lines = [header + f" -- {len(self.issues)} issue(s):"]
        for kind, count in sorted(self.counts().items()):
            lines.append(f"  {count:>7d}  {KINDS.get(kind, kind)}")
        return "\n".join(lines)

    def warn(self, log=print) -> bool:
        """If any element is flagged *or* could not be checked, emit a ``WARNING`` +
        :meth:`summary` via ``log`` (a print-like callable) and return True; a clean
        *and* complete report logs nothing and returns False. Used by the morph tools
        to surface distortion they caused -- including on the elements they moved but
        the check could not then read."""
        if self.ok and self.complete:
            return False
        log("WARNING: " + self.summary())
        return True

    def as_sets(self, first_sid: int = 1) -> Deck:
        """The flagged elements as a small deck of sets, for review in a pre-processor.

        One ``*SET_SHELL_LIST`` / ``*SET_SOLID_LIST`` per issue kind and element
        type, numbered from ``first_sid`` and titled with the kind and count
        (``"<kind> (3 shells)"``, the kind as :meth:`counts` names it). Load it beside
        the model to pick the offending elements straight out.
        """
        from ..DynaParser import EndMarker, KeywordMarker

        out = Deck()
        out.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
        sid = first_sid
        for kind in sorted(self.counts()):
            issues = self.by_kind(kind)
            for etype, add in (("shell", out.add_set_shell), ("solid", out.add_set_solid)):
                ids = sorted({i.element for i in issues if i.element_type == etype})
                if ids:
                    add(sid, title=f"{kind} ({len(ids)} {etype}s)", **{f"{etype}_ids": ids})
                    sid += 1
        out.add(EndMarker.from_block("*END", "*END", []))
        return out


class MeshQuality:
    """Element quality / negative-volume checks for a deck's mesh.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to check.
    parts : sequence of int, optional
        Restrict the check to these part ids; ``None`` (default) checks every
        shell and solid element in the deck.
    """

    def __init__(self, deck: Deck, *, parts: Sequence[int] | None = None) -> None:
        if not isinstance(deck, Deck):
            raise TypeError("MeshQuality expects a Deck")
        self.deck = deck
        self._parts = None if parts is None else {int(p) for p in parts}
        ids, xyz = deck.geometry.node_coordinate_table()
        order = np.argsort(ids, kind="stable")
        self._nid_sorted = ids[order]
        self._xyz_sorted = xyz[order]
        self._xyz_by_axis = None

    def _coords(self, conn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map an ``(M, k)`` connectivity to ``(M, k, 3)`` coords + an ``(M,)`` mask of
        rows whose every referenced node is defined.

        A degenerate element may be stored either with its last node repeated
        (``n1 n2 n3 n3``) or with the free slots left blank (``n1 n2 n3 0`` -- both
        forms read back from a deck); the blank form is filled to the repeated one
        first, so it is checked rather than dropped as "undefined node 0".
        """
        conn = self._fill_padding(conn)
        if len(self._nid_sorted) == 0:
            # No *NODE at all (a partial read, or an include whose nodes live in
            # another file): every row is undefined rather than an IndexError out
            # of the lookup below, so the check reports the deck instead of dying
            # on it. Mirrors mass.MassProperties._coords.
            return (np.zeros((*conn.shape, 3)),
                    np.zeros(conn.shape[0], dtype=bool))
        flat = conn.ravel()
        pos = np.clip(np.searchsorted(self._nid_sorted, flat), 0, len(self._nid_sorted) - 1)
        found = (flat != 0) & (self._nid_sorted[pos] == flat)
        xyz = self._xyz_sorted[pos].reshape(*conn.shape, 3)
        valid = found.reshape(conn.shape).all(axis=1)
        return xyz, valid

    def _coords_by_node(self, conn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """As :meth:`_coords`, the coordinates laid out ``(3, k, M)`` (see
        :meth:`_by_node`), gathered that way without the ``(M, k, 3)`` copy."""
        conn = self._fill_padding(conn)
        if len(self._nid_sorted) == 0:
            return (np.zeros((3, conn.shape[1], conn.shape[0])),
                    np.zeros(conn.shape[0], dtype=bool))
        flat = np.ascontiguousarray(conn.T)
        pos = np.clip(np.searchsorted(self._nid_sorted, flat), 0, len(self._nid_sorted) - 1)
        found = (flat != 0) & (self._nid_sorted[pos] == flat)
        if self._xyz_by_axis is None:
            self._xyz_by_axis = np.ascontiguousarray(self._xyz_sorted.T)
        q = self._xyz_by_axis[:, pos]                    # (3, k, M)
        return q, found.all(axis=0)

    @staticmethod
    def _fill_padding(conn: np.ndarray) -> np.ndarray:
        """Replace a row's *trailing* zero padding with its last real node.

        The inverse of the writer's degenerate padding (:meth:`.Deck._pad`): a tri
        ``n1 n2 n3 0`` becomes ``n1 n2 n3 n3``, a tet ``n1..n4 0 0 0 0`` becomes
        ``n1..n4 n4 n4 n4 n4``. A zero *followed* by a real node is not padding but a
        malformed element, and is left alone (its row then fails the defined-node
        mask and is skipped).
        """
        zero = conn == 0
        if not zero.any():
            return conn
        pad = np.logical_and.accumulate(zero[:, ::-1], axis=1)[:, ::-1]
        idx = np.where(pad, 0, np.arange(conn.shape[1]))
        np.maximum.accumulate(idx, axis=1, out=idx)
        return np.take_along_axis(conn, idx, axis=1)

    def run(self, *, min_volume: float = 0.0, min_jacobian: float = 0.0,
            min_area: float = 1e-12, degenerate_volume: float = 1e-12,
            max_aspect: float = 10.0, max_warpage: float = 20.0,
            min_angle: float = 20.0, max_angle: float = 160.0) -> QualityReport:
        """Check the mesh and return a :class:`QualityReport`.

        Parameters (all in model units / degrees)
        ------------------------------------------
        min_volume : float
            A solid with signed volume <= this is flagged ``negative_volume``
            (default 0.0: any non-positive volume is inverted).
        min_jacobian : float
            A hex whose *minimum scaled corner Jacobian* is <= this -- but whose net
            volume is still positive -- is flagged ``jacobian``: a corner is locally
            inverted / badly distorted even though the element as a whole has not
            flipped. Default 0.0 (catch inverted corners); raise it (e.g. 0.3) to
            also warn on merely distorted hexes. Only true 8-node hexes are scored
            (a tet / wedge stored as a collapsed hex is skipped -- its collapsed
            corners are not meaningful here; the volume checks still cover it).
        min_area, degenerate_volume : float
            Areas / absolute volumes below these flag a ``degenerate`` element.
        max_aspect : float
            Longest/shortest edge above this flags ``aspect_ratio`` (default 10).
        max_warpage : float
            Quad out-of-plane twist (deg) above this flags ``warpage`` (default 20).
        min_angle, max_angle : float
            Shell interior angles (deg) outside ``[min_angle, max_angle]`` flag
            ``angle`` (defaults 20 / 160).
        """
        report = QualityReport()
        wanted = (None if self._parts is None
                  else np.array(sorted(self._parts), dtype=np.int64))
        # Every block of a kind is measured in one go -- a model read part by part
        # has thousands of small blocks, and per block the numpy calls cost more
        # than their arithmetic -- and the findings are then given out block by
        # block, in the order a block-by-block check gives them.
        shells, solids, order = [], [], []
        for kw in self.deck.keywords:
            # A thick shell is an eight-node hexahedron like a solid, and is
            # measured as one: skipping it would let "N checked -- OK" cover a
            # whole family nobody looked at, which is what this check exists
            # not to do. Its findings still say "tshell", so a negative volume
            # names the element the deck actually holds.
            if not (isinstance(kw, (ElementShellKeyword, ElementSolidKeyword,
                                    ElementTshellKeyword))
                    and len(kw.table)):
                continue
            pid = np.asarray(kw.table.column("pid"), dtype=np.int64)
            if wanted is None:
                rows = None
            else:
                rows = np.flatnonzero(in_sorted(pid, wanted))
                if not len(rows):
                    continue
            eids = kw.ids if rows is None else kw.ids[rows]
            conn = kw.connectivity if rows is None else kw.rows_connectivity(rows)
            block = (eids, pid if rows is None else pid[rows], conn)
            if isinstance(kw, (ElementSolidKeyword, ElementTshellKeyword)):
                order.append((solids, len(solids), kw.kind))
                solids.append(block)
            else:
                order.append((shells, len(shells), "shell"))
                shells.append(block)
        found = {}
        for blocks, measure, args in (
                (solids, self._solid_findings,
                 (min_volume, min_jacobian, degenerate_volume, max_aspect)),
                (shells, self._shell_findings,
                 (min_area, max_aspect, max_warpage, min_angle, max_angle))):
            if not blocks:
                continue
            width = max(b[2].shape[1] for b in blocks)
            conn = np.concatenate([np.pad(np.asarray(b[2], dtype=np.int64),
                                          ((0, 0), (0, width - b[2].shape[1])))
                                   for b in blocks])
            eids = np.concatenate([b[0] for b in blocks])
            pids = np.concatenate([b[1] for b in blocks])
            bounds = np.r_[0, np.cumsum([len(b[0]) for b in blocks])]
            valid, checks = measure(conn, *args)
            hits = []
            for kind, flag, value in checks:
                rows = np.flatnonzero(flag)
                hits.append((kind, rows, value, np.searchsorted(rows, bounds).tolist()))
            found[id(blocks)] = (eids, pids, bounds, valid, hits)
        for blocks, index, etype in order:
            eids, pids, bounds, valid, hits = found[id(blocks)]
            lo, hi = bounds[index], bounds[index + 1]
            self._account(eids[lo:hi], valid[lo:hi], etype, report)
            for kind, rows, value, cut in hits:
                for i in rows[cut[index]:cut[index + 1]].tolist():
                    report.issues.append(QualityIssue(
                        kind, int(eids[i]), int(pids[i]), etype, float(value[i])))
        return report

    @staticmethod
    def _account(eids, valid, etype, report) -> None:
        """Count the measured elements, and record the ones that could not be.

        An element whose nodes the deck does not define cannot be measured -- but it
        was pointed at, so it is reported rather than dropped: "N element(s) checked
        -- OK" must not be covering one that was never read. (``deck.validate()``
        names the dangling ids themselves; here it is only about coverage.)
        """
        for eid in eids[~valid]:
            report.skip(f"{etype} element {int(eid)}", "undefined node")
        checked = int(valid.sum())
        if etype == "shell":
            report.shells_checked += checked
        else:                      # solids and thick shells, measured the same
            report.solids_checked += checked

    # -- solids ---------------------------------------------------------------
    def _solid_findings(self, conn, min_volume, min_jacobian, degen_vol, max_aspect):
        """``(valid, [(kind, flag, value), ...])`` of solids ``conn``: which rows could
        be measured, and per check the rows it flags with their values."""
        # a ten-node tet is measured on its corners: cut to eight ids it was a
        # hexahedron, and a sound one read as a negative Jacobian
        from ._faces import solid_corners

        conn = solid_corners(conn)
        q, valid = self._coords_by_node(conn[:, :8])   # (3, 8, M)
        volume = self._volume_q(q)
        edges = self._edges_q(q, _HEX_EDGES)            # (M, 12)
        aspect = self._aspect(edges)
        # scaled Jacobian only for true 8-distinct-node hexes (see run() docstring).
        # Distinct-node count per row without a Python loop: sort each row and count
        # the changes (the same trick as geometry.flip_solid).
        srt = np.sort(conn[:, :8], axis=1)
        is_hex = (1 + (np.diff(srt, axis=1) != 0).sum(axis=1)) == 8
        scaled = self._scaled_jacobian_q(q)
        return valid, [
            ("negative_volume", valid & (volume <= min_volume), volume),
            ("jacobian", valid & is_hex & (volume > min_volume) & (scaled <= min_jacobian),
             scaled),
            ("degenerate", valid & (np.abs(volume) < degen_vol) & (volume > min_volume),
             np.abs(volume)),
            ("aspect_ratio", valid & (aspect > max_aspect), aspect),
        ]

    @staticmethod
    def _by_node(p: np.ndarray) -> np.ndarray:
        """``(M, k, 3)`` coordinates as ``(3, k, M)``: one contiguous run per
        component and node, what the per-corner arithmetic below reads."""
        return np.ascontiguousarray(p.transpose(2, 1, 0))

    @staticmethod
    def _triple(a, b, c) -> np.ndarray:
        """``a . (b x c)`` of component triples ``(x, y, z)``, row by row."""
        return (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))

    @staticmethod
    def _sq(e) -> np.ndarray:
        return e[0] * e[0] + e[1] * e[1] + e[2] * e[2]

    @classmethod
    def _hex_scaled_jacobian(cls, p: np.ndarray) -> np.ndarray:
        """Minimum scaled corner Jacobian of each hex (``(M,)``).

        At each of the 8 corners, the determinant of the three edge vectors,
        normalised by their lengths: +1 for a perfect cube, 0 for a flat corner,
        negative for a locally inverted one. The element value is the corner minimum.
        """
        return cls._scaled_jacobian_q(cls._by_node(p))

    @classmethod
    def _scaled_jacobian_q(cls, q: np.ndarray) -> np.ndarray:
        worst = np.full(q.shape[2], np.inf)
        for (a0, b0), (a1, b1), (a2, b2) in _HEX_CORNERS:
            e1, e2, e3 = q[:, a0] - q[:, b0], q[:, a1] - q[:, b1], q[:, a2] - q[:, b2]
            det = cls._triple(e1, e2, e3)
            norm = np.sqrt(cls._sq(e1) * cls._sq(e2) * cls._sq(e3))
            scaled = np.divide(det, norm, out=np.zeros_like(det), where=norm > 0)
            np.minimum(worst, scaled, out=worst)
        return worst

    @classmethod
    def _hex_volume(cls, p: np.ndarray) -> np.ndarray:
        """Signed volume of each hex via the divergence theorem over its outward
        faces (correct for concave and collapsed tet/wedge solids)."""
        return cls._volume_q(cls._by_node(p))

    @classmethod
    def _volume_q(cls, q: np.ndarray) -> np.ndarray:
        v = np.zeros(q.shape[2])
        for a, b, c, d in _HEX_FACES:                # each quad face -> two outward tris
            v += cls._triple(q[:, a], q[:, b], q[:, c])
            v += cls._triple(q[:, a], q[:, c], q[:, d])
        return v / 6.0

    # -- shells ---------------------------------------------------------------
    def _shell_findings(self, conn, min_area, max_aspect, max_warpage, min_angle,
                        max_angle):
        """As :meth:`_solid_findings`, for shells."""
        xyz, valid = self._coords(conn[:, :4])
        p0, p1, p2, p3 = xyz[:, 0], xyz[:, 1], xyz[:, 2], xyz[:, 3]
        is_tri = (conn[:, 3] == conn[:, 2]) | (conn[:, 3] == 0) | (conn[:, 3] == conn[:, 0])
        is_quad = valid & ~is_tri

        # area = two-triangle fan (0,1,2)+(0,2,3); a tri (p3==p2) makes the 2nd zero
        area = (0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
                + 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0), axis=1))
        edge_idx_quad = ((0, 1), (1, 2), (2, 3), (3, 0))
        edge_idx_tri = ((0, 1), (1, 2), (2, 0))
        edges_q = self._edge_lengths(xyz, edge_idx_quad)
        edges_t = self._edge_lengths(xyz[:, :3], edge_idx_tri)
        aspect = np.where(is_tri, self._aspect(edges_t), self._aspect(edges_q))

        # warpage: angle between the two triangles either side of a diagonal
        # (quads), across both diagonals and the larger kept -- one diagonal
        # alone makes the number depend on which node the connectivity starts at
        warp = np.maximum(
            self._angle_between(np.cross(p1 - p0, p2 - p0), np.cross(p2 - p0, p3 - p0)),
            self._angle_between(np.cross(p2 - p1, p3 - p1), np.cross(p3 - p1, p0 - p1)))

        lo_q, hi_q = self._corner_angles(xyz, (0, 1, 2, 3))
        lo_t, hi_t = self._corner_angles(xyz[:, :3], (0, 1, 2))
        angle_lo = np.where(is_tri, lo_t, lo_q)
        angle_hi = np.where(is_tri, hi_t, hi_q)

        return valid, [
            ("degenerate", valid & (area < min_area), area),
            ("aspect_ratio", valid & (area >= min_area) & (aspect > max_aspect), aspect),
            ("warpage", is_quad & (warp > max_warpage), warp),
            ("angle", valid & (area >= min_area) & (angle_lo < min_angle), angle_lo),
            ("angle", valid & (area >= min_area) & (angle_hi > max_angle), angle_hi),
        ]

    # -- shared geometry helpers ---------------------------------------------
    @staticmethod
    def _edge_lengths(p: np.ndarray, edges) -> np.ndarray:
        """Length of each ``edges`` pair for every element -> ``(M, len(edges))``."""
        return MeshQuality._edges_q(MeshQuality._by_node(p), edges)

    @staticmethod
    def _edges_q(q: np.ndarray, edges) -> np.ndarray:
        out = np.empty((q.shape[2], len(edges)))
        for k, (a, b) in enumerate(edges):
            out[:, k] = np.sqrt(MeshQuality._sq(q[:, b] - q[:, a]))
        return out

    @staticmethod
    def _aspect(edges: np.ndarray) -> np.ndarray:
        """Longest / shortest edge (ignoring collapsed zero-length edges)."""
        longest = edges.max(axis=1)
        shortest = np.where(edges > 0, edges, np.inf).min(axis=1)
        return np.where(np.isfinite(shortest) & (shortest > 0), longest / shortest, np.inf)

    @staticmethod
    def _angle_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Angle (deg) between vector rows ``u`` and ``v`` (0 if either is null)."""
        nu = np.linalg.norm(u, axis=1)
        nv = np.linalg.norm(v, axis=1)
        denom = nu * nv
        cos = np.divide((u * v).sum(1), denom, out=np.ones_like(denom), where=denom > 0)
        return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

    @classmethod
    def _corner_angles(cls, xyz: np.ndarray, corners) -> tuple[np.ndarray, np.ndarray]:
        """Min and max interior angle (deg) over the polygon ``corners`` of each row."""
        k = len(corners)
        angles = []
        for i in range(k):
            here = xyz[:, corners[i]]
            prev = xyz[:, corners[(i - 1) % k]]
            nxt = xyz[:, corners[(i + 1) % k]]
            angles.append(cls._angle_between(prev - here, nxt - here))
        stacked = np.column_stack(angles)
        return stacked.min(axis=1), stacked.max(axis=1)
