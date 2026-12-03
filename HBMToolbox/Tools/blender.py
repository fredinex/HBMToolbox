"""Export a model surface to a Blender-importable file (glTF 2.0).

glTF 2.0 (``.glb`` binary or ``.gltf`` + ``.bin``) is written by hand -- plain
JSON plus a binary blob, no dependencies -- and Blender imports it natively (no
``bpy``, no in-Blender scripting). Each part becomes its own mesh object with a
base-colour material from its PRIMER colour, so the model comes in already split
and coloured by part.

Parts are organised into collections from the deck's ``*GROUP`` definitions (each
group -> a parent node holding its member parts); with no ``*GROUP`` every part
becomes its own collection. Blender imports the glTF node hierarchy as a parent
Empty per collection with the part objects nested under it.

Deformation over ``d3plot`` states is exported as **morph targets** (one per
state) driven by a stepped weight animation, which Blender imports as animated
shape keys -- i.e. the FE deformation plays back on the timeline.

This builds on :class:`HBMToolbox.Tools.SurfaceMesh` (the shared surface layer),
so it accepts either a parsed keyword deck or a ready ``SurfaceMesh``.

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
    >>> import tempfile, os
    >>> path = export_blender(deck, os.path.join(tempfile.mkdtemp(), "plate.glb"))
    >>> path.read_bytes()[:4]                       # glTF binary magic
    b'glTF'
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .surface import SurfaceMesh, state_part_vertices

# glTF component types and buffer-view targets
_FLOAT = 5126
_UINT = 5125
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963


class _GltfBuilder:
    """Accumulate a single-buffer glTF (buffer views + accessors + binary blob)."""

    def __init__(self) -> None:
        self.blob = bytearray()
        self.buffer_views: list[dict] = []
        self.accessors: list[dict] = []

    def _pad(self) -> None:
        while len(self.blob) % 4:
            self.blob.append(0)

    def _view(self, data: bytes, target: int | None) -> int:
        self._pad()
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.blob += data
        self.buffer_views.append(view)
        return len(self.buffer_views) - 1

    def positions(self, xyz: np.ndarray) -> int:
        """Add a VEC3 float accessor (with the spec-required min/max)."""
        data = np.ascontiguousarray(xyz, dtype="<f4")
        view = self._view(data.tobytes(), _ARRAY_BUFFER)
        lo = data.min(axis=0).tolist() if len(data) else [0, 0, 0]
        hi = data.max(axis=0).tolist() if len(data) else [0, 0, 0]
        self.accessors.append({"bufferView": view, "componentType": _FLOAT,
                               "count": len(data), "type": "VEC3", "min": lo, "max": hi})
        return len(self.accessors) - 1

    def indices(self, tris: np.ndarray) -> int:
        data = np.ascontiguousarray(tris.ravel(), dtype="<u4")
        view = self._view(data.tobytes(), _ELEMENT_ARRAY_BUFFER)
        self.accessors.append({"bufferView": view, "componentType": _UINT,
                               "count": data.size, "type": "SCALAR"})
        return len(self.accessors) - 1

    def scalars(self, values: np.ndarray) -> int:
        data = np.ascontiguousarray(values, dtype="<f4")
        view = self._view(data.tobytes(), None)
        self.accessors.append({"bufferView": view, "componentType": _FLOAT,
                               "count": data.size, "type": "SCALAR",
                               "min": [float(data.min())] if data.size else [0.0],
                               "max": [float(data.max())] if data.size else [0.0]})
        return len(self.accessors) - 1


def _fan_triangles(faces: Sequence[Sequence[int]]) -> np.ndarray:
    tris: list[tuple[int, int, int]] = []
    for poly in faces:
        for i in range(1, len(poly) - 1):
            tris.append((poly[0], poly[i], poly[i + 1]))
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def export_blender(source, path, *, states: Sequence[tuple] | None = None,
                   times: Sequence[float] | None = None,
                   parts: Sequence[int] | None = None,
                   collections: Sequence[tuple] | None = None,
                   scale: float = 1.0, name: str = "model", progress=None) -> Path:
    """Write ``source`` (a deck or :class:`SurfaceMesh`) to a glTF for Blender.

    The model is divided into collections following the deck's ``*GROUP``
    definitions -- each group becomes a named parent node (a Blender collection on
    import) holding its member parts. Parts not in any group, and every part when
    the deck has no ``*GROUP``, sit directly under the single model root rather than
    each in their own collection, so the scene tree stays as flat as the groups.

    ``scale`` scales the whole model on the root node. LS-DYNA HBM decks are
    normally in millimetres while Blender assumes metres, so a 1.7 m occupant comes
    in 1700 units tall and falls outside Blender's default view clipping and looks
    wrong; pass ``scale=0.001`` (mm -> m) to fix it (the CLI does this by default).

    Parameters
    ----------
    source:
        A parsed keyword deck or a ready :class:`SurfaceMesh`.
    path:
        Output path; ``.glb`` writes a single binary file, ``.gltf`` writes JSON
        plus a sibling ``.bin``.
    states:
        Optional sequence of ``(node_ids, coordinates)`` frames (e.g. from
        ``D3plot``: ``[(d3.node_ids, d3.node_coordinates_at(s)) for s in range(n)]``)
        exported as morph-target animation.
    times:
        Optional per-state times (defaults to ``0, 1, 2, ...``).
    parts:
        Restrict the export to these part ids (only when ``source`` is a deck).
    collections:
        Override the ``*GROUP`` grouping with an explicit sequence of
        ``(name, [part_id, ...])``.
    scale:
        Uniform scale applied on the model root (e.g. ``0.001`` for mm -> m).
    progress:
        Optional per-part progress report: ``True`` for a stderr progress bar
        (:func:`~HBMToolbox.Tools.projection.stderr_progress`), or any
        ``f(iterable, total, label) -> iterable`` wrapper.
    """
    path = Path(path)
    if isinstance(source, SurfaceMesh):
        deck, mesh = None, source
    else:
        deck, mesh = source, SurfaceMesh.from_deck(source, parts=parts)
    base_parts = list(mesh.by_part())
    state_parts = state_part_vertices(mesh, states) if states else []

    b = _GltfBuilder()
    nodes, meshes, materials, animated_nodes = [], [], [], []
    part_node: dict[int, int] = {}          # part id -> its glTF node index

    from .projection import resolve_progress
    part_stream = resolve_progress(progress)(
        enumerate(base_parts), len(base_parts), "building parts")
    for p, (info, verts, _nids, faces) in part_stream:
        tris = _fan_triangles(faces)
        primitive = {"attributes": {"POSITION": b.positions(verts)},
                     "indices": b.indices(tris), "material": len(materials)}

        r, g, bl = ((c / 255.0 for c in info.rgb) if info.rgb else (0.7, 0.7, 0.7))
        materials.append({"name": info.name or f"part_{info.pid}",
                          "pbrMetallicRoughness": {
                              "baseColorFactor": [r, g, bl, 1.0],
                              "metallicFactor": 0.0, "roughnessFactor": 0.8}})

        mesh_entry = {"primitives": [primitive]}
        if state_parts:
            targets = [{"POSITION": b.positions(state_parts[s][p] - verts)}
                       for s in range(len(state_parts))]
            primitive["targets"] = targets
            mesh_entry["weights"] = [0.0] * len(targets)
            animated_nodes.append(len(nodes))

        meshes.append(mesh_entry)
        part_node[info.pid] = len(nodes)
        nodes.append({"mesh": len(meshes) - 1, "name": info.name or f"part_{info.pid}"})

    # a single model root (carrying the unit scale); *GROUP members go under a
    # collection node, everything else stays a direct child of the root.
    groups, loose = _blender_collections(deck, mesh, collections)
    root_children: list[int] = []
    for cname, pids in groups:
        children = [part_node[pid] for pid in pids if pid in part_node]
        if children:
            nodes.append({"name": cname or "collection", "children": children})
            root_children.append(len(nodes) - 1)
    root_children += [part_node[pid] for pid in loose if pid in part_node]

    root = {"name": name, "children": root_children}
    if scale != 1.0:
        root["scale"] = [scale, scale, scale]
    nodes.append(root)

    gltf = {
        "asset": {"version": "2.0", "generator": "pyHBMToolbox"},
        "scene": 0,
        "scenes": [{"name": name, "nodes": [len(nodes) - 1]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
    }
    if state_parts:
        gltf["animations"] = [_weight_animation(b, state_parts, times, animated_nodes)]

    gltf["bufferViews"] = b.buffer_views
    gltf["accessors"] = b.accessors
    _write(path, gltf, bytes(b.blob))
    return path


def _blender_collections(deck, mesh, override):
    """Split parts into ``([(group_name, [pids]), ...], loose_pids)``.

    Collections follow the deck's ``*GROUP`` definitions (each part in the first
    group that claims it); parts in no group are returned as ``loose`` so they hang
    directly off the model root instead of each getting their own collection. An
    explicit ``override`` sequence of ``(name, [pids])`` replaces the ``*GROUP``
    source.
    """
    present = sorted(mesh.parts)
    if override is not None:
        named = [(name, [pid for pid in pids if pid in mesh.parts]) for name, pids in override]
        covered = {pid for _, pids in named for pid in pids}
        return [(n, p) for n, p in named if p], [pid for pid in present if pid not in covered]

    groups = getattr(deck, "groups", []) if deck is not None else []
    named, covered = [], set()
    for grp in groups:
        members = [pid for pid in present if pid not in covered
                   and grp.contains_part(pid)]
        if members:
            named.append((grp.group_name or f"group_{grp.gid}", members))
            covered.update(members)
    return named, [pid for pid in present if pid not in covered]


def _weight_animation(b: _GltfBuilder, state_parts, times, animated_nodes) -> dict:
    """Stepped one-hot morph-weight animation: at frame k only target k is active."""
    n = len(state_parts)
    t = (np.arange(n, dtype="<f4") if times is None
         else np.asarray(times, dtype="<f4"))
    time_acc = b.scalars(t)
    weights_acc = b.scalars(np.eye(n, dtype="<f4").ravel())   # (n_frames x n_targets)

    channels, samplers = [], []
    for node in animated_nodes:
        samplers.append({"input": time_acc, "output": weights_acc, "interpolation": "STEP"})
        channels.append({"sampler": len(samplers) - 1,
                         "target": {"node": node, "path": "weights"}})
    return {"name": "deformation", "channels": channels, "samplers": samplers}


def _write(path: Path, gltf: dict, blob: bytes) -> None:
    if path.suffix.lower() == ".gltf":
        bin_path = path.with_suffix(".bin")
        gltf["buffers"] = [{"byteLength": len(blob), "uri": bin_path.name}]
        path.write_text(json.dumps(gltf, indent=1))
        bin_path.write_bytes(blob)
    else:
        gltf["buffers"] = [{"byteLength": len(blob)}]
        _write_glb(path, gltf, blob)


def _write_glb(path: Path, gltf: dict, blob: bytes) -> None:
    json_bytes = json.dumps(gltf).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)          # pad with spaces
    blob = blob + b"\x00" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(blob)
    with open(path, "wb") as fp:
        fp.write(struct.pack("<III", 0x46546C67, 2, total))       # 'glTF', version, length
        fp.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))  # JSON chunk header
        fp.write(json_bytes)
        fp.write(struct.pack("<II", len(blob), 0x004E4942))        # BIN chunk header
        fp.write(blob)
