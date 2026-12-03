"""Extract a part-surface mesh from a deck and write it to STL / OBJ.

The surface of an FE model, for visualisation, is the shell elements plus the
*free faces* of the solid and thick-shell elements (a face shared by two elements
of the same part is interior and dropped). What cannot be drawn -- a face on a
node the deck does not define, a requested part of beams or springs, which have
no surface -- is listed in :attr:`SurfaceMesh.skipped` rather than left out
quietly: an export that is missing a part should say so. :class:`SurfaceMesh` holds that surface as
shared vertices + polygons, grouped by part, with each part's name and RGB colour
(from the PRIMER ``$PR_PART_COL`` code). Vertices keep their user node id, so a
deformed state -- e.g. a ``d3plot`` result -- can be stamped on with
:meth:`SurfaceMesh.with_coordinates`.

This is the shared geometry layer the USD and Blender exporters build on: they
consume :meth:`SurfaceMesh.by_part` (per-part vertices + faces + colour), while
:func:`write_stl` / :func:`write_obj` are the immediate lightweight outputs.

Examples
--------
    >>> from HBMToolbox.DynaParser import read_string
    >>> deck = read_string(
    ...     "*KEYWORD\\n*NODE\\n"
    ...     "       1             0.0             0.0             0.0\\n"
    ...     "       2             1.0             0.0             0.0\\n"
    ...     "       3             1.0             1.0             0.0\\n"
    ...     "       4             0.0             1.0             0.0\\n"
    ...     "*PART\\nplate\\n         7         1         1\\n"
    ...     "*ELEMENT_SHELL\\n       1       7       1       2       3       4\\n*END\\n")
    >>> mesh = SurfaceMesh.from_deck(deck)
    >>> mesh.n_vertices, mesh.n_faces
    (4, 1)
    >>> mesh.parts[7].name
    'plate'
"""

from __future__ import annotations

import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._arrays import sorted_unique
from .report import Skip

#: Hex faces as 0-based indices into the 8-node connectivity, wound so each face
#: normal points out of a positively-oriented element (matches kriging/quality).
_HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
              (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


@dataclass
class PartInfo:
    """Name and colour of a part appearing in a :class:`SurfaceMesh`."""

    pid: int
    name: str = ""
    rgb: tuple[int, int, int] | None = None


@dataclass
class SurfaceMesh:
    """A part-surface mesh: shared vertices + per-part polygons.

    Attributes
    ----------
    vertices:
        ``(V, 3)`` vertex coordinates.
    node_ids:
        ``(V,)`` user node id of each vertex (for stamping deformed states).
    faces:
        List of polygons, each a tuple of 0-based vertex indices (triangles or
        quads).
    face_pid:
        ``(F,)`` part id of each face.
    face_eid:
        ``(F,)`` user id of the source element of each face (the shell, or the
        solid whose free face it is) -- lets a per-element result (strain,
        stress, ...) be looked up and stamped on the surface.
    face_kind:
        ``(F,)`` element family of each face: ``0`` = shell, ``1`` = solid,
        ``2`` = thick shell. Element ids are unique only within a family, so this
        disambiguates the ``face_eid`` lookup.
    parts:
        ``{pid: PartInfo}`` for every part on the surface.
    skipped:
        What was asked for and is not on the surface, as
        :class:`~HBMToolbox.Tools.report.Skip` records (see :attr:`complete`).
    """

    vertices: np.ndarray
    node_ids: np.ndarray
    faces: list[tuple[int, ...]]
    face_pid: np.ndarray
    face_eid: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    face_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    parts: dict[int, PartInfo] = field(default_factory=dict)
    skipped: list = field(default_factory=list)

    #: face-family codes used in :attr:`face_kind`.
    SHELL, SOLID, TSHELL = 0, 1, 2

    @property
    def complete(self) -> bool:
        """True when everything asked for is on the surface."""
        return not self.skipped

    # -- construction ----------------------------------------------------------

    @classmethod
    def from_deck(cls, deck, parts: Sequence[int] | None = None, *,
                  shells: bool = True, solids: bool = True) -> SurfaceMesh:
        """Build the surface of ``deck`` (optionally only the given ``parts``).

        Shell elements contribute their facet directly; solid and thick-shell
        elements contribute their free faces (computed per part, so each part
        stays a closed surface and shared part-interface faces appear on both
        sides -- what the per-object USD / Blender exporters want). Anything left
        off is named in :attr:`skipped`.
        """
        wanted = None if parts is None else {int(p) for p in parts}
        polys: list[list[int]] = []      # polygons as lists of node ids
        poly_pid: list[int] = []
        poly_eid: list[int] = []         # source element id of each polygon
        poly_kind: list[int] = []        # source element family (SHELL / SOLID)

        node_ids, xyz = deck.geometry.node_coordinate_table()
        if shells:
            _collect_shell_faces(deck, wanted, polys, poly_pid, poly_eid, poly_kind)
        if solids:
            # tets need coordinates to orient their faces outward
            coords = xyz.tolist()
            idx_of = {int(n): i for i, n in enumerate(node_ids.tolist())}
            _collect_solid_free_faces(deck, wanted, polys, poly_pid, poly_eid,
                                      poly_kind, coords, idx_of)

        mesh = cls._assemble(node_ids, xyz, polys, poly_pid, poly_eid, poly_kind,
                             _part_infos(deck, wanted))
        mesh.skipped.extend(_absent_parts(deck, wanted, mesh, shells, solids))
        return mesh

    @classmethod
    def _assemble(cls, node_ids, xyz, polys, poly_pid, poly_eid, poly_kind,
                  part_infos) -> SurfaceMesh:
        """Deduplicate the used nodes into vertices and remap the polygons."""
        used = sorted({n for poly in polys for n in poly})
        # locate each used node id in the deck's node table
        order = np.argsort(node_ids)
        sorted_ids = node_ids[order]
        used_arr = np.asarray(used, dtype=np.int64)
        if len(sorted_ids):
            pos = np.clip(np.searchsorted(sorted_ids, used_arr), 0, len(sorted_ids) - 1)
            present = sorted_ids[pos] == used_arr
        else:
            # A deck with elements but no *NODE (a partial read, or an include
            # whose nodes sit in another file): no node is present, and the loop
            # below drops every face -- an empty surface, not an IndexError from
            # clipping into an empty table.
            pos = np.zeros(len(used_arr), dtype=np.int64)
            present = np.zeros(len(used_arr), dtype=bool)

        id_to_vertex: dict[int, int] = {}
        verts: list[np.ndarray] = []
        vert_ids: list[int] = []
        for nid, ok, p in zip(used, present, pos, strict=True):
            if not ok:
                continue
            id_to_vertex[nid] = len(verts)
            verts.append(xyz[order[p]])
            vert_ids.append(nid)

        faces: list[tuple[int, ...]] = []
        pids: list[int] = []
        eids: list[int] = []
        kinds: list[int] = []
        dropped: dict[int, int] = {}
        for poly, pid, eid, kind in zip(polys, poly_pid, poly_eid, poly_kind,
                                        strict=True):
            if all(n in id_to_vertex for n in poly):
                faces.append(tuple(id_to_vertex[n] for n in poly))
                pids.append(pid)
                eids.append(eid)
                kinds.append(kind)
            else:
                dropped[pid] = dropped.get(pid, 0) + 1

        vertices = (np.asarray(verts, dtype=np.float64) if verts
                    else np.empty((0, 3), dtype=np.float64))
        return cls(vertices=vertices,
                   node_ids=np.asarray(vert_ids, dtype=np.int64),
                   faces=faces,
                   face_pid=np.asarray(pids, dtype=np.int64),
                   face_eid=np.asarray(eids, dtype=np.int64),
                   face_kind=np.asarray(kinds, dtype=np.int8),
                   parts={pid: part_infos.get(pid, PartInfo(pid)) for pid in set(pids)},
                   skipped=[Skip(f"part {pid}: {n} face(s)", "on a node the deck "
                                 "does not define") for pid, n in sorted(dropped.items())])

    # -- properties ------------------------------------------------------------

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(min_xyz, max_xyz)`` axis-aligned bounding box of the surface."""
        if not self.n_vertices:
            z = np.zeros(3)
            return z, z
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    # -- views for exporters ---------------------------------------------------

    def triangulated(self) -> tuple[np.ndarray, np.ndarray]:
        """Fan-triangulate every polygon.

        Returns ``(tris, tri_pid)`` with ``tris`` an ``(T, 3)`` int array of vertex
        indices and ``tri_pid`` the ``(T,)`` part id of each triangle. Polygons are
        bucketed by vertex count so each bucket triangulates as a vectorised numpy
        op (triangles + quads dominate), avoiding a per-triangle Python loop.
        """
        if not self.faces:
            return np.empty((0, 3), np.int64), np.empty(0, np.int64)
        by_len: dict[int, list[int]] = {}
        for i, poly in enumerate(self.faces):
            by_len.setdefault(len(poly), []).append(i)

        tri_blocks: list[np.ndarray] = []
        pid_blocks: list[np.ndarray] = []
        for length, idx in by_len.items():
            idx_arr = np.asarray(idx, dtype=np.int64)
            polys = np.array([self.faces[i] for i in idx], dtype=np.int64)  # (M, length)
            fpid = self.face_pid[idx_arr]
            for k in range(1, length - 1):                # fan: (v0, vk, vk+1)
                tri_blocks.append(np.stack([polys[:, 0], polys[:, k], polys[:, k + 1]], 1))
                pid_blocks.append(fpid)
        return np.concatenate(tri_blocks), np.concatenate(pid_blocks)

    def _partition(self) -> list[tuple[int, np.ndarray, list[tuple[int, ...]]]]:
        """Per-part ``(pid, keep, local_faces)``, computed once and cached.

        ``keep`` is the array of *global* vertex indices the part uses and
        ``local_faces`` its polygons re-indexed into that block. This is pure
        topology (independent of the vertex coordinates), so a deformed state only
        needs to re-slice ``keep`` -- see :func:`state_part_vertices`. Bucketing the
        faces by part in a single pass avoids the previous O(parts x faces) rescan.
        """
        cache = getattr(self, "_partition_cache", None)
        if cache is not None:
            return cache

        buckets: dict[int, list[int]] = {}
        for i, pid in enumerate(self.face_pid.tolist()):     # one pass, native ints
            buckets.setdefault(pid, []).append(i)

        partition: list[tuple[int, np.ndarray, list[tuple[int, ...]]]] = []
        for pid in sorted(buckets):
            local: dict[int, int] = {}
            faces: list[tuple[int, ...]] = []
            for i in buckets[pid]:
                remapped = []
                for v in self.faces[i]:
                    j = local.get(v)
                    if j is None:
                        j = len(local)
                        local[v] = j
                    remapped.append(j)
                faces.append(tuple(remapped))
            keep = np.fromiter(local, dtype=np.int64, count=len(local))
            partition.append((pid, keep, faces))
        self._partition_cache = partition
        return partition

    def by_part(self) -> Iterator[tuple[PartInfo, np.ndarray, np.ndarray, list[tuple[int, ...]]]]:
        """Yield ``(PartInfo, vertices, node_ids, faces)`` per part.

        Each part is re-indexed to its own compact vertex block -- the natural
        input for a per-object exporter (USD prim / Blender mesh per part).
        """
        for pid, keep, faces in self._partition():
            verts = self.vertices[keep] if len(keep) else np.empty((0, 3))
            nids = self.node_ids[keep] if len(keep) else np.empty(0, dtype=np.int64)
            yield self.parts[pid], verts, nids, faces

    def _deformed_vertices(self, ids, xyz, with_mask: bool = False):
        """Global ``(V, 3)`` vertices with a deformed state stamped on by node id.

        Vertices whose node id is absent from ``ids`` keep their current position;
        ``with_mask`` also returns which ones were stamped. Fully vectorised --
        the per-state cost in an animation is one ``searchsorted`` plus a gather,
        not a Python rebuild.
        """
        ids = np.asarray(ids, dtype=np.int64).ravel()
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        out = self.vertices.copy()
        matched = np.zeros(len(self.node_ids), dtype=bool)
        if len(ids):
            order = np.argsort(ids)
            sorted_ids = ids[order]
            pos = np.clip(np.searchsorted(sorted_ids, self.node_ids), 0, len(sorted_ids) - 1)
            matched = sorted_ids[pos] == self.node_ids
            out[matched] = xyz[order[pos[matched]]]
        return (out, matched) if with_mask else out

    def with_coordinates(self, ids, xyz) -> SurfaceMesh:
        """Return a copy with vertices replaced by a deformed state, matched by id.

        ``ids`` / ``xyz`` are an aligned ``(M,)`` / ``(M, 3)`` set (e.g. from
        ``D3plot.node_ids`` and ``node_coordinates_at``); vertices whose node id is
        absent from ``ids`` keep their current position -- a surface half in one
        state and half in another, so the copy's :attr:`skipped` counts them.
        """
        vertices, matched = self._deformed_vertices(ids, xyz, with_mask=True)
        skipped = list(self.skipped)
        if not matched.all():
            skipped.append(Skip(f"{int((~matched).sum())} vertex/vertices",
                                "not in the given state, left where they were"))
        return SurfaceMesh(vertices=vertices,
                           node_ids=self.node_ids.copy(),
                           faces=list(self.faces), face_pid=self.face_pid.copy(),
                           face_eid=self.face_eid.copy(), face_kind=self.face_kind.copy(),
                           parts=dict(self.parts), skipped=skipped)


# -- face collection ----------------------------------------------------------


def _ordered_nodes(conn_row) -> list[int]:
    """Non-zero node ids of an element row, de-duplicated preserving order."""
    out: list[int] = []
    for n in conn_row:
        n = int(n)
        if n != 0 and n not in out:
            out.append(n)
    return out


def _collect_shell_faces(deck, wanted, polys, poly_pid, poly_eid, poly_kind) -> None:
    from ..DynaParser.keywords.element import ElementShellKeyword
    for kw in deck.keywords:
        if not (isinstance(kw, ElementShellKeyword) and len(kw.table)):
            continue
        # materialise to native Python lists once -- indexing numpy row/scalars
        # per element is far slower than iterating plain lists.
        pids = kw.table.column("pid").tolist()
        eids = kw.table.column("eid").tolist()
        conn = kw.connectivity.tolist()
        for pid, eid, row in zip(pids, eids, conn, strict=True):
            if wanted is not None and pid not in wanted:
                continue
            nodes = _ordered_nodes(row)
            if len(nodes) >= 3:
                polys.append(nodes)
                poly_pid.append(pid)
                poly_eid.append(eid)
                poly_kind.append(SurfaceMesh.SHELL)


#: Outward-facing triangles of a tetrahedron ``(v0, v1, v2, v3)`` in positive
#: orientation -- i.e. when ``(v1-v0) . ((v2-v0) x (v3-v0)) > 0``.
_TET_FACES = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))


def _tet_faces(nodes: list[int], coords, idx_of) -> list[list[int]]:
    """The four outward triangles of a tet given by its 4 distinct node ids.

    Real meshes store a tet as a collapsed hex in several conventions (repeat the
    last node, or collapse two hex faces), which the generic hex-face collapse
    mishandles -- it can emit a spurious quad through the interior and drop a face.
    Working from the 4 distinct nodes and fixing the winding from the signed volume
    is convention-independent and always yields a clean, outward-oriented tet.
    """
    a, b, c, d = nodes
    try:
        pa, pb, pc, pd = (coords[idx_of[a]], coords[idx_of[b]],
                          coords[idx_of[c]], coords[idx_of[d]])
    except KeyError:
        pass                                    # unknown coords: emit unoriented
    else:
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        wx, wy, wz = pd[0] - pa[0], pd[1] - pa[1], pd[2] - pa[2]
        vol = ux * (vy * wz - vz * wy) + uy * (vz * wx - vx * wz) + uz * (vx * wy - vy * wx)
        if vol < 0:                             # flip to positive orientation
            c, d = d, c
    v = (a, b, c, d)
    return [[v[i] for i in face] for face in _TET_FACES]


def _solid_faces(conn_row, coords, idx_of) -> list[list[int]]:
    """Boundary faces of one solid element as ordered node-id lists.

    A 4-distinct-node solid is a tetrahedron (handled explicitly); anything else
    falls back to the hex face table with per-face de-duplication, which is correct
    for full hexes and the usual wedge / pyramid collapses.
    """
    distinct = list(dict.fromkeys(n for n in conn_row if n != 0))
    if len(distinct) == 4:
        return _tet_faces(distinct, coords, idx_of)
    faces: list[list[int]] = []
    for face in _HEX_FACES:
        ordered = _ordered_nodes(conn_row[j] for j in face)
        if len(ordered) >= 3:
            faces.append(ordered)
    return faces


def _collect_solid_free_faces(deck, wanted, polys, poly_pid, poly_eid, poly_kind,
                              coords, idx_of) -> None:
    """Append the free faces of every (wanted) solid part.

    Free faces are computed *per part*: a face used once within its part is
    exterior. Grouping by part keeps each part a closed surface. Each surviving
    free face carries the id of the (single) solid element it belongs to.
    """
    from ..DynaParser.keywords.element import ElementSolidKeyword, ElementTshellKeyword
    # A thick shell is an 8-node brick as far as its surface goes: the same
    # face table, the same free-face rule -- kept a family of its own so its
    # faces carry the right element family for a result lookup.
    families = ((ElementSolidKeyword, SurfaceMesh.SOLID),
                (ElementTshellKeyword, SurfaceMesh.TSHELL))
    # (pid, family) -> {frozenset(face nodes): [count, ordered nodes, element id]}
    per_part: dict[tuple[int, int], dict[frozenset, list]] = {}
    for kw in deck.keywords:
        code = next((c for cls, c in families if isinstance(kw, cls)), None)
        if code is None or not len(kw.table):
            continue
        pids = kw.table.column("pid").tolist()
        eids = kw.table.column("eid").tolist()
        conn = kw.connectivity.tolist()
        for pid, eid, c in zip(pids, eids, conn, strict=True):
            if wanted is not None and pid not in wanted:
                continue
            faces = per_part.setdefault((pid, code), {})
            for ordered in _solid_faces(c, coords, idx_of):
                entry = faces.get(frozenset(ordered))
                if entry is None:
                    faces[frozenset(ordered)] = [1, ordered, eid]
                else:
                    entry[0] += 1
    for (pid, code), faces in per_part.items():
        for count, ordered, eid in faces.values():
            if count == 1:
                polys.append(ordered)
                poly_pid.append(pid)
                poly_eid.append(eid)
                poly_kind.append(code)


def _absent_parts(deck, wanted, mesh: SurfaceMesh, shells: bool, solids: bool) -> list:
    """A requested part that carries elements and put no face on the surface.

    Beams, springs, masses have no surface to draw; a part made only of them is
    named here, with what it is made of, instead of vanishing from the export.
    Parts that were not asked for (``parts=None`` means all) and have nothing
    but those elements are named too -- an exported "whole model" missing its
    muscles is the case this is for. A family switched off (``shells=False``)
    is the caller's choice and not reported.
    """
    from ..DynaParser.keywords.element import (
        ElementShellKeyword,
        ElementSolidKeyword,
        ElementTshellKeyword,
        _ElementKeyword,
    )

    chosen = {ElementShellKeyword: shells, ElementSolidKeyword: solids,
              ElementTshellKeyword: solids}
    families: dict[int, set[str]] = {}
    for kw in deck.keywords:
        if not isinstance(kw, _ElementKeyword) or not len(kw.table) \
                or "pid" not in kw.table.columns:
            continue
        if chosen.get(type(kw)) is False:
            continue
        for pid in sorted_unique(kw.table.column("pid")).tolist():
            if wanted is None or pid in wanted:
                families.setdefault(int(pid), set()).add(kw.kind)
    drawn = set(sorted_unique(mesh.face_pid).tolist()) if len(mesh.face_pid) else set()
    out = [Skip(f"part {pid}", f"no surface: its elements are "
                               f"{', '.join(sorted(kinds))}")
           for pid, kinds in sorted(families.items()) if pid not in drawn]
    if wanted is not None:
        out += [Skip(f"part {pid}", "has no elements in the deck")
                for pid in sorted(wanted) if pid not in families and pid not in drawn]
    return out


def part_collections(deck, mesh: SurfaceMesh,
                     override: Sequence[tuple] | None = None
                     ) -> list[tuple[str, list[int]]]:
    """Group a mesh's parts into ``(name, [part_id, ...])`` collections.

    Collections come from the deck's ``*GROUP`` definitions -- each group claims
    the (still-present) parts in its id ranges. Every part lands in at most one
    collection (the first group that claims it), so a downstream single-parent
    scene tree stays valid; parts left uncovered, or *all* parts when the deck has
    no ``*GROUP``, each get their own part-named collection. ``override`` bypasses
    all of that with an explicit sequence of ``(name, [pids])``.

    Shared by the Blender and USD exporters so both group parts identically.
    """
    if override is not None:
        return [(name, list(pids)) for name, pids in override]

    present = sorted(mesh.parts)
    groups = getattr(deck, "groups", []) if deck is not None else []
    result: list[tuple[str, list[int]]] = []
    covered: set[int] = set()
    for grp in groups:
        members = [pid for pid in present if pid not in covered
                   and grp.contains_part(pid)]
        if members:
            result.append((grp.group_name or f"group_{grp.gid}", members))
            covered.update(members)
    for pid in present:
        if pid not in covered:
            result.append((mesh.parts[pid].name or f"part_{pid}", [pid]))
    return result


def state_part_vertices(mesh: SurfaceMesh,
                        states: Sequence[tuple]) -> list[list[np.ndarray]]:
    """Per-state, per-part deformed vertex blocks aligned to ``mesh.by_part()``.

    Each state shares the base topology, so the cached per-part vertex partition
    is reused and only the deformed coordinates are re-sliced per state -- turning
    the previous O(states x parts x faces) rebuild into O(states x (nodes + verts)).
    The result lines up index-for-index with :meth:`SurfaceMesh.by_part`.
    ``states`` is a sequence of ``(node_ids, coordinates)`` frames.
    """
    partition = mesh._partition()
    out: list[list[np.ndarray]] = []
    for ids, xyz in states:
        deformed = mesh._deformed_vertices(ids, xyz)
        out.append([deformed[keep] for _, keep, _ in partition])
    return out


def _part_infos(deck, wanted) -> dict[int, PartInfo]:
    from ..DynaParser.keywords.part import PartKeyword
    from .primer_color import primer_color_to_rgb
    infos: dict[int, PartInfo] = {}
    for kw in deck.keywords:
        if not isinstance(kw, PartKeyword):
            continue
        pid = deck.graph.value(kw.values.get("pid"))     # a &parameter by its value
        if not isinstance(pid, (int, float)) or (wanted is not None and int(pid) not in wanted):
            continue
        rgb = None
        if kw.color is not None:
            try:
                rgb = primer_color_to_rgb(kw.color)
            except (ValueError, TypeError):
                rgb = None
        infos[int(pid)] = PartInfo(int(pid), (kw.title or "").strip(), rgb)
    return infos


# -- writers ------------------------------------------------------------------


def write_stl(mesh: SurfaceMesh, path, *, binary: bool = True, name: str = "surface") -> Path:
    """Write ``mesh`` to an STL file (binary by default, else ASCII).

    STL is triangles-only and has no colour or part structure, so the whole
    surface is one solid; polygons are fan-triangulated.
    """
    path = Path(path)
    tris, _ = mesh.triangulated()
    v = mesh.vertices
    normals = _face_normals(v, tris)
    if binary:
        _write_stl_binary(path, v, tris, normals)
    else:
        _write_stl_ascii(path, v, tris, normals, name)
    return path


def _face_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if not len(tris):
        return np.empty((0, 3))
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, length, out=np.zeros_like(n), where=length > 0)


def _write_stl_binary(path, v, tris, normals) -> None:
    # Assemble every 50-byte facet record in one numpy buffer instead of packing
    # each triangle in Python: 12 float32 (normal + 3 vertices) + 2 pad bytes.
    n = len(tris)
    floats = np.empty((n, 12), dtype="<f4")
    floats[:, 0:3] = normals
    floats[:, 3:12] = v[tris].reshape(n, 9)
    records = np.zeros((n, 50), dtype=np.uint8)
    records[:, :48] = floats.view(np.uint8).reshape(n, 48)   # last 2 bytes = attr 0
    with open(path, "wb") as fp:
        fp.write(b"binary STL written by pyHBMToolbox".ljust(80, b"\x00"))
        fp.write(struct.pack("<I", n))
        fp.write(records.tobytes())


def _write_stl_ascii(path, v, tris, normals, name) -> None:
    # Build the per-facet text blocks vectorised (one f-string per triangle would
    # be far slower on a large surface).
    tv = v[tris]                                             # (T, 3, 3)
    fmt = ("  facet normal {:.6e} {:.6e} {:.6e}\n    outer loop\n"
           "      vertex {:.6e} {:.6e} {:.6e}\n      vertex {:.6e} {:.6e} {:.6e}\n"
           "      vertex {:.6e} {:.6e} {:.6e}\n    endloop\n  endfacet")
    facets = [fmt.format(nx, ny, nz, *a, *b, *c)
              for (nx, ny, nz), (a, b, c) in zip(normals.tolist(), tv.tolist(),
                                                 strict=True)]
    path.write_text(f"solid {name}\n" + "\n".join(facets) + f"\nendsolid {name}\n")


def write_obj(mesh: SurfaceMesh, path, *, materials: bool = True) -> Path:
    """Write ``mesh`` to a Wavefront OBJ, grouped by part.

    Polygons (quads) are preserved. When ``materials`` and any part has a colour,
    a sibling ``.mtl`` file is written and referenced so viewers show part colours.
    """
    path = Path(path)
    has_colour = materials and any(p.rgb is not None for p in mesh.parts.values())
    mtl_path = path.with_suffix(".mtl")

    lines = ["# surface mesh written by pyHBMToolbox"]
    if has_colour:
        lines.append(f"mtllib {mtl_path.name}")
    for x, y, z in mesh.vertices:
        lines.append(f"v {x:.6g} {y:.6g} {z:.6g}")

    # bucket faces by part in one pass (avoid an O(parts x faces) rescan)
    buckets: dict[int, list[int]] = {}
    for i, pid in enumerate(mesh.face_pid.tolist()):
        buckets.setdefault(pid, []).append(i)

    for pid in sorted(mesh.parts):
        info = mesh.parts[pid]
        group = _sanitize(info.name) or f"part_{pid}"
        lines.append(f"g {group}")
        if has_colour:
            lines.append(f"usemtl part_{pid}")
        for i in buckets.get(pid, ()):
            lines.append("f " + " ".join(str(v + 1) for v in mesh.faces[i]))  # OBJ is 1-based
    path.write_text("\n".join(lines) + "\n")

    if has_colour:
        _write_mtl(mtl_path, mesh)
    return path


def _write_mtl(path, mesh: SurfaceMesh) -> None:
    lines: list[str] = []
    for pid in sorted(mesh.parts):
        info = mesh.parts[pid]
        r, g, b = (c / 255.0 for c in info.rgb) if info.rgb else (0.7, 0.7, 0.7)
        lines += [f"newmtl part_{pid}", f"Kd {r:.4f} {g:.4f} {b:.4f}", ""]
    path.write_text("\n".join(lines))


def _sanitize(name: str) -> str:
    """OBJ group names cannot contain whitespace."""
    return "_".join(name.split())


def write_key(mesh: SurfaceMesh, path, *, title: str = "pyHBMToolbox surface",
              thickness: float = 1.0) -> Path:
    """Write ``mesh`` as an LS-DYNA keyword deck (``*NODE`` + ``*ELEMENT_SHELL``).

    Every surface polygon becomes a shell element (a triangle is written as a
    degenerate quad, ``n4 == n3``); vertices keep their original user node ids.
    Each part gets a ``*PART`` (its name + ``$PR_PART_COL`` colour) pointing at a
    single shared minimal ``*SECTION_SHELL`` / ``*MAT_ELASTIC`` so the deck loads
    and displays on its own. The bulk ``*NODE`` / ``*ELEMENT_SHELL`` blocks are
    emitted through the library writer, so they re-read cleanly.
    """
    from ..DynaParser.core.table import TableBody
    from ..DynaParser.keywords.element import ElementShellKeyword
    from ..DynaParser.keywords.node import NodeKeyword
    from .primer_color import rgb_to_primer_color

    path = Path(path)
    lines = ["*KEYWORD"]
    if title:
        lines += ["*TITLE", title]
    # one shared section + material so the surface deck is self-contained
    t = f"{thickness:10.4g}"
    lines += ["*SECTION_SHELL", f"{1:10d}{2:10d}", t * 4,
              "*MAT_ELASTIC", f"{1:10d}{7.85e-9:10.4g}{210000.0:10.5g}{0.3:10.4g}"]

    lines += NodeKeyword.from_arrays(mesh.node_ids, mesh.vertices).write()

    for pid in sorted(mesh.parts):
        info = mesh.parts[pid]
        if info.rgb is not None:
            lines.append(f"$PR_PART_COL {pid} {rgb_to_primer_color(*info.rgb)}")
        lines += ["*PART", info.name or f"part_{pid}", f"{pid:10d}{1:10d}{1:10d}"]

    # polygons -> shell connectivity (tri -> degenerate quad)
    columns: tuple[list[int], ...] = ([], [], [], [])
    for face in mesh.faces:
        ns = [int(mesh.node_ids[v]) for v in face]
        if len(ns) == 3:
            ns.append(ns[2])
        for column, node in zip(columns, ns, strict=True):
            column.append(node)
    n1, n2, n3, n4 = columns
    table = TableBody.from_columns(ElementShellKeyword.FIELDS, {
        "eid": np.arange(1, mesh.n_faces + 1, dtype=np.int64),
        "pid": mesh.face_pid, "n1": n1, "n2": n2, "n3": n3, "n4": n4})
    lines += ElementShellKeyword("*ELEMENT_SHELL", table).write()

    lines.append("*END")
    path.write_text("\n".join(lines) + "\n")
    return path


def export_surface(deck, path, *, fmt: str | None = None,
                   parts: Sequence[int] | None = None, **kwargs) -> Path:
    """Extract ``deck``'s part surface and write it; format from ``fmt`` or suffix."""
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    mesh = SurfaceMesh.from_deck(deck, parts=parts)
    if fmt == "stl":
        return write_stl(mesh, path, **kwargs)
    if fmt == "obj":
        return write_obj(mesh, path, **kwargs)
    if fmt in ("k", "key", "dyn", "kfile"):
        return write_key(mesh, path, **kwargs)
    raise ValueError(f"unknown surface export format {fmt!r} (use 'stl', 'obj' or 'k')")
