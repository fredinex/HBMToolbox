"""Tests for the surface-mesh extraction and the STL / OBJ / Blender exporters."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import (
    SurfaceMesh,
    export_blender,
    export_usd,
    primer_color_to_rgb,
    rgb_to_primer_color,
    write_key,
    write_obj,
    write_stl,
)

# unit cube: 8 nodes, node 1..8
_CUBE = [(1, 0, 0, 0), (2, 1, 0, 0), (3, 1, 1, 0), (4, 0, 1, 0),
         (5, 0, 0, 1), (6, 1, 0, 1), (7, 1, 1, 1), (8, 0, 1, 1)]


def _node_block() -> str:
    lines = ["*NODE"]
    for i, x, y, z in _CUBE:
        lines.append(f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}")
    return "\n".join(lines)


def _solid_cube_deck() -> str:
    return (
        "*KEYWORD\n" + _node_block() + "\n"
        "*PART\nbrick\n" + f"{1:10d}{1:10d}{1:10d}\n"
        "*ELEMENT_SOLID\n"
        f"{1:8d}{1:8d}" + "".join(f"{n:8d}" for n in range(1, 9)) + "\n*END\n")


def _shell_deck_with_colour(code: str) -> str:
    # one quad shell (nodes 1-2-3-4), part 7, coloured via $PR_PART_COL
    return (
        "*KEYWORD\n" + _node_block() + "\n"
        f"$PR_PART_COL 7 {code}\n*PART\nplate\n" + f"{7:10d}{1:10d}{1:10d}\n"
        "*ELEMENT_SHELL\n" + f"{1:8d}{7:8d}{1:8d}{2:8d}{3:8d}{4:8d}\n*END\n")


# --- surface extraction ------------------------------------------------------

def test_solid_free_faces():
    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    # a single hex has 8 vertices and 6 exterior quad faces
    assert mesh.n_vertices == 8
    assert mesh.n_faces == 6
    assert all(len(f) == 4 for f in mesh.faces)
    tris, tri_pid = mesh.triangulated()
    assert tris.shape == (12, 3)          # 6 quads -> 12 triangles
    assert set(tri_pid.tolist()) == {1}
    lo, hi = mesh.bounds
    np.testing.assert_allclose(lo, [0, 0, 0])
    np.testing.assert_allclose(hi, [1, 1, 1])


def _tet_deck(conn: list[int]) -> str:
    return (
        "*KEYWORD\n*NODE\n"
        + "".join(f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for i, x, y, z in
                 [(1, 0, 0, 0), (2, 1, 0, 0), (3, 0, 1, 0), (4, 0, 0, 1)])
        + "*PART\ntet\n" + f"{1:10d}{1:10d}{1:10d}\n*ELEMENT_SOLID\n"
        + "       1       1" + "".join(f"{n:8d}" for n in conn) + "\n*END\n")


@pytest.mark.parametrize("conn", [
    [1, 2, 3, 4, 4, 4, 4, 4],       # "repeat last node" tet encoding
    [1, 2, 3, 3, 4, 4, 4, 4],       # "double collapse" tet encoding
])
def test_tetrahedron_free_faces(conn):
    # a tet must become exactly its 4 triangular faces (not a spurious quad),
    # for either LS-DYNA collapse convention.
    mesh = SurfaceMesh.from_deck(read_string(_tet_deck(conn)))
    assert mesh.n_faces == 4
    assert all(len(f) == 3 for f in mesh.faces)
    face_sets = {frozenset(int(mesh.node_ids[v]) for v in f) for f in mesh.faces}
    assert face_sets == {frozenset(t) for t in
                         [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4)]}
    # every face normal points away from the tet centroid (consistent outward winding)
    centroid = mesh.vertices.mean(axis=0)
    for f in mesh.faces:
        p = mesh.vertices[list(f)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        assert np.dot(normal, p.mean(axis=0) - centroid) > 0


def test_adjacent_tets_share_face():
    # two tets sharing triangle (1,2,3) -> that face is interior and dropped
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        + "".join(f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for i, x, y, z in
                 [(1, 0, 0, 0), (2, 1, 0, 0), (3, 0, 1, 0), (4, 0, 0, 1), (5, 0, 0, -1)])
        + "*PART\ntets\n" + f"{1:10d}{1:10d}{1:10d}\n*ELEMENT_SOLID\n"
        + "       1       1       1       2       3       4       4       4       4       4\n"
        + "       2       1       1       2       3       5"
          "       5       5       5       5\n*END\n")
    assert SurfaceMesh.from_deck(deck).n_faces == 6      # 4 + 4 - 2 shared


def test_interior_faces_dropped():
    # two hexes sharing a face -> that shared face is interior and dropped,
    # so the merged block has 10 exterior faces, not 12.
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        + "\n".join(f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}" for i, x, y, z in [
            (1, 0, 0, 0), (2, 1, 0, 0), (3, 1, 1, 0), (4, 0, 1, 0),
            (5, 0, 0, 1), (6, 1, 0, 1), (7, 1, 1, 1), (8, 0, 1, 1),
            (9, 2, 0, 0), (10, 2, 1, 0), (11, 2, 0, 1), (12, 2, 1, 1)])
        + "\n*PART\ntwo\n" + f"{1:10d}{1:10d}{1:10d}\n*ELEMENT_SOLID\n"
        + f"{1:8d}{1:8d}" + "".join(f"{n:8d}" for n in (1, 2, 3, 4, 5, 6, 7, 8)) + "\n"
        + f"{2:8d}{1:8d}" + "".join(f"{n:8d}" for n in (2, 9, 10, 3, 6, 11, 12, 7)) + "\n*END\n")
    mesh = SurfaceMesh.from_deck(deck)
    assert mesh.n_faces == 10


def test_part_colour_and_names():
    code = rgb_to_primer_color(200, 100, 50)
    deck = read_string(_shell_deck_with_colour(code))
    mesh = SurfaceMesh.from_deck(deck)
    assert mesh.n_faces == 1
    assert mesh.parts[7].name == "plate"
    # the PRIMER code quantises RGB, so compare against the decoded colour
    assert mesh.parts[7].rgb == primer_color_to_rgb(code)


def test_part_filter():
    deck = read_string(_solid_cube_deck())
    assert SurfaceMesh.from_deck(deck, parts=[999]).n_faces == 0
    assert SurfaceMesh.from_deck(deck, parts=[1]).n_faces == 6


# --- STL ---------------------------------------------------------------------

def test_stl_binary_roundtrip(tmp_path):
    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    path = write_stl(mesh, tmp_path / "cube.stl")
    raw = path.read_bytes()
    n_tris = struct.unpack("<I", raw[80:84])[0]
    assert n_tris == 12
    assert len(raw) == 84 + n_tris * 50       # 50 bytes per triangle record


def test_stl_ascii(tmp_path):
    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    path = write_stl(mesh, tmp_path / "cube_ascii.stl", binary=False)
    text = path.read_text()
    assert text.count("facet normal") == 12
    assert text.startswith("solid") and text.rstrip().endswith("endsolid surface")


# --- OBJ ---------------------------------------------------------------------

def test_obj_groups_and_material(tmp_path):
    code = rgb_to_primer_color(200, 100, 50)
    deck = read_string(_shell_deck_with_colour(code))
    mesh = SurfaceMesh.from_deck(deck)
    path = write_obj(mesh, tmp_path / "plate.obj")
    text = path.read_text()
    assert text.count("\nv ") == 4          # quad -> 4 vertices
    assert "g plate" in text
    assert "f 1 2 3 4" in text              # 1-based quad face preserved
    # colour -> sibling .mtl referenced
    assert "mtllib plate.mtl" in text
    mtl = (tmp_path / "plate.mtl").read_text()
    assert "newmtl part_7" in mtl
    r, g, b = primer_color_to_rgb(code)
    assert f"Kd {r / 255:.4f} {g / 255:.4f} {b / 255:.4f}" in mtl


# --- Blender / glTF ----------------------------------------------------------

def _parse_glb(raw: bytes) -> tuple[dict, bytes]:
    magic, version, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and version == 2 and total == len(raw)
    jlen, jtype = struct.unpack("<II", raw[12:20])
    assert jtype == 0x4E4F534A
    gltf = json.loads(raw[20:20 + jlen])
    blen, btype = struct.unpack("<II", raw[20 + jlen:28 + jlen])
    assert btype == 0x004E4942
    blob = raw[28 + jlen:28 + jlen + blen]
    return gltf, blob


def _check_accessors(gltf: dict, blob: bytes) -> None:
    for view in gltf["bufferViews"]:
        assert view["byteOffset"] + view["byteLength"] <= len(blob)
    assert len(blob) == gltf["buffers"][0]["byteLength"]


def test_blender_static_glb(tmp_path):
    code = rgb_to_primer_color(200, 100, 50)
    deck = read_string(_shell_deck_with_colour(code))
    path = export_blender(deck, tmp_path / "plate.glb")
    gltf, blob = _parse_glb(path.read_bytes())
    _check_accessors(gltf, blob)

    # single model root; with no *GROUP the one part hangs directly off it
    assert len(gltf["meshes"]) == 1
    (root_idx,) = gltf["scenes"][0]["nodes"]
    root = gltf["nodes"][root_idx]
    assert root["name"] == "model"
    (child_idx,) = root["children"]
    child = gltf["nodes"][child_idx]
    assert child["name"] == "plate" and "mesh" in child      # the part is a mesh, not an empty
    mat = gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    np.testing.assert_allclose(mat[:3], [c / 255 for c in primer_color_to_rgb(code)],
                               atol=1e-3)
    assert "animations" not in gltf
    # POSITION accessor carries the spec-required bounds
    pos = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert "min" in pos and "max" in pos


def _two_part_deck(group: bool) -> str:
    deck = (
        "*KEYWORD\n" + _node_block() + "\n"
        "*PART\nplate7\n" + f"{7:10d}{1:10d}{1:10d}\n"
        "*PART\nplate8\n" + f"{8:10d}{1:10d}{1:10d}\n"
        "*ELEMENT_SHELL\n"
        f"{1:8d}{7:8d}{1:8d}{2:8d}{3:8d}{4:8d}\n"
        f"{2:8d}{8:8d}{5:8d}{6:8d}{7:8d}{8:8d}\n")
    if group:
        deck += "*GROUP\npanel\n1\nPART 7:8\n"
    return deck + "*END\n"


def test_export_progress_hook_is_driven(tmp_path):
    # Both exporters report per-part progress through the `progress` wrapper:
    # it is called once with the part total and drives the full iteration.
    deck = read_string(_two_part_deck(group=True))
    seen = []

    def spy(seq, total, label):
        seen.append((total, label))
        yield from seq

    export_usd(deck, tmp_path / "p.usdc", progress=spy)
    export_blender(deck, tmp_path / "p.glb", progress=spy)

    assert [total for total, _ in seen] == [2, 2]          # two parts each
    assert {label for _, label in seen} == {"writing parts", "building parts"}
    # `progress=True` (the CLI default) must also work without raising
    assert export_usd(deck, tmp_path / "q.usdc", progress=True).exists()


def test_blender_group_becomes_collection(tmp_path):
    deck = read_string(_two_part_deck(group=True))
    path = export_blender(deck, tmp_path / "grouped.glb")
    gltf, blob = _parse_glb(path.read_bytes())
    _check_accessors(gltf, blob)

    assert len(gltf["meshes"]) == 2                     # two part objects
    (root_idx,) = gltf["scenes"][0]["nodes"]
    root = gltf["nodes"][root_idx]
    assert root["name"] == "model"
    (panel_idx,) = root["children"]                     # single *GROUP collection
    panel = gltf["nodes"][panel_idx]
    assert panel["name"] == "panel"
    assert len(panel["children"]) == 2                  # both parts nested under it
    assert all("mesh" in gltf["nodes"][c] for c in panel["children"])


def test_blender_no_group_parts_at_root(tmp_path):
    # with no *GROUP the parts hang directly off the model root (no per-part
    # collection), so the tree stays flat.
    deck = read_string(_two_part_deck(group=False))
    path = export_blender(deck, tmp_path / "ungrouped.glb")
    gltf, _ = _parse_glb(path.read_bytes())
    (root_idx,) = gltf["scenes"][0]["nodes"]
    root = gltf["nodes"][root_idx]
    assert root["name"] == "model"
    assert len(root["children"]) == 2
    assert all("mesh" in gltf["nodes"][c] for c in root["children"])
    assert sum("children" in n for n in gltf["nodes"]) == 1     # only the root groups


def test_blender_scale(tmp_path):
    deck = read_string(_solid_cube_deck())
    gltf, _ = _parse_glb(export_blender(deck, tmp_path / "s.glb", scale=0.001).read_bytes())
    root = gltf["nodes"][gltf["scenes"][0]["nodes"][0]]
    assert root["scale"] == [0.001, 0.001, 0.001]
    # the default (scale 1) authors no transform
    gltf2, _ = _parse_glb(export_blender(deck, tmp_path / "s2.glb").read_bytes())
    assert "scale" not in gltf2["nodes"][gltf2["scenes"][0]["nodes"][0]]


def test_blender_animated_morph_targets(tmp_path):
    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    ids = mesh.node_ids
    base = mesh.vertices
    # two states: identity, then translated by +x
    states = [(ids, base.copy()), (ids, base + np.array([2.0, 0.0, 0.0]))]
    path = export_blender(mesh, tmp_path / "cube.glb", states=states, times=[0.0, 0.5])
    gltf, blob = _parse_glb(path.read_bytes())
    _check_accessors(gltf, blob)

    prim = gltf["meshes"][0]["primitives"][0]
    assert len(prim["targets"]) == 2
    assert gltf["meshes"][0]["weights"] == [0.0, 0.0]
    anim = gltf["animations"][0]
    assert anim["samplers"][0]["interpolation"] == "STEP"
    assert anim["channels"][0]["target"]["path"] == "weights"

    # the second morph target must encode a pure +x translation of every vertex
    target_acc = gltf["accessors"][prim["targets"][1]["POSITION"]]
    view = gltf["bufferViews"][target_acc["bufferView"]]
    data = np.frombuffer(blob, dtype="<f4",
                         count=target_acc["count"] * 3,
                         offset=view["byteOffset"]).reshape(-1, 3)
    np.testing.assert_allclose(data, np.tile([2.0, 0.0, 0.0], (len(data), 1)), atol=1e-6)


def test_key_export_roundtrip(tmp_path):
    # a solid cube -> .k of its 6 free faces as shell elements, re-read cleanly
    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    path = write_key(mesh, tmp_path / "surface.k")

    back = read_string(path.read_text())
    ids, xyz = back.geometry.node_coordinate_table()
    assert sorted(ids.tolist()) == list(range(1, 9))       # original node ids kept
    shells = [kw for kw in back.keywords
              if type(kw).__name__ == "ElementShellKeyword" and len(kw.table)]
    n_shell = sum(len(kw.table) for kw in shells)
    assert n_shell == 6                                     # 6 quad faces of the hex
    # coordinates survive the round-trip
    back_mesh = SurfaceMesh.from_deck(back)
    np.testing.assert_allclose(sorted(back_mesh.bounds[0]), [0, 0, 0])
    np.testing.assert_allclose(sorted(back_mesh.bounds[1]), [1, 1, 1])


def test_key_export_keeps_part_colour(tmp_path):
    code = rgb_to_primer_color(200, 100, 50)
    deck = read_string(_shell_deck_with_colour(code))
    mesh = SurfaceMesh.from_deck(deck)
    path = write_key(mesh, tmp_path / "plate.k")

    back = SurfaceMesh.from_deck(read_string(path.read_text()))
    assert back.parts[7].name == "plate"
    # colour re-encodes to the same (already-quantised) RGB
    assert back.parts[7].rgb == mesh.parts[7].rgb


def test_key_export_triangle_as_degenerate_quad(tmp_path):
    # a triangular shell must survive as a shell with n4 == n3
    deck = read_string(
        "*KEYWORD\n" + _node_block() + "\n"
        "*PART\ntri\n" + f"{3:10d}{1:10d}{1:10d}\n"
        "*ELEMENT_SHELL\n" + f"{1:8d}{3:8d}{1:8d}{2:8d}{3:8d}{3:8d}\n*END\n")
    mesh = SurfaceMesh.from_deck(deck)
    assert mesh.n_faces == 1 and len(mesh.faces[0]) == 3
    path = write_key(mesh, tmp_path / "tri.k")
    back = SurfaceMesh.from_deck(read_string(path.read_text()))
    assert back.n_faces == 1 and len(back.faces[0]) == 3   # collapses back to a tri


def test_export_surface_dispatch_k(tmp_path):
    deck = read_string(_solid_cube_deck())
    from HBMToolbox.Tools import export_surface
    path = export_surface(deck, tmp_path / "viadispatch.k")
    assert path.read_text().startswith("*KEYWORD")


def test_gltf_plus_bin(tmp_path):
    deck = read_string(_solid_cube_deck())
    path = export_blender(deck, tmp_path / "cube.gltf")
    gltf = json.loads(path.read_text())
    assert gltf["buffers"][0]["uri"] == "cube.bin"
    assert (tmp_path / "cube.bin").stat().st_size == gltf["buffers"][0]["byteLength"]


# --- USD ---------------------------------------------------------------------

def test_usd_static_stage(tmp_path):
    from pxr import Usd, UsdGeom

    code = rgb_to_primer_color(200, 100, 50)
    deck = read_string(_shell_deck_with_colour(code))
    path = export_usd(deck, tmp_path / "plate.usda")
    assert path.read_text().startswith("#usda 1.0")

    stage = Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetName() == "model"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/model/plate/plate"))
    assert mesh
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [4]
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == [0, 1, 2, 3]
    assert len(mesh.GetPointsAttr().Get()) == 4
    assert mesh.GetExtentAttr().Get()            # boundable -> Omniverse can frame it

    # part colour from the PRIMER code, constant over the mesh
    pv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor")
    assert pv.GetInterpolation() == UsdGeom.Tokens.constant
    expected = [c / 255.0 for c in primer_color_to_rgb(code)]
    np.testing.assert_allclose(list(pv.Get()[0]), expected, atol=1e-6)

    # static geometry -> no time samples, no timeline metadata
    assert not mesh.GetPointsAttr().GetTimeSamples()
    assert not stage.HasAuthoredTimeCodeRange()


def test_usd_group_becomes_xform(tmp_path):
    from pxr import Usd

    stage = Usd.Stage.Open(str(export_usd(read_string(_two_part_deck(group=True)),
                                          tmp_path / "grouped.usda")))
    # both parts nested under the one group Xform
    assert stage.GetPrimAtPath("/model/panel").GetTypeName() == "Xform"
    meshes = [p for p in stage.Traverse() if p.GetTypeName() == "Mesh"]
    assert len(meshes) == 2
    assert all(p.GetPath().GetParentPath() == stage.GetPrimAtPath("/model/panel").GetPath()
               for p in meshes)

    stage2 = Usd.Stage.Open(str(export_usd(read_string(_two_part_deck(group=False)),
                                           tmp_path / "ungrouped.usda")))
    assert stage2.GetPrimAtPath("/model/plate7").GetTypeName() == "Xform"
    assert stage2.GetPrimAtPath("/model/plate8").GetTypeName() == "Xform"


def test_usd_animation_timesamples(tmp_path):
    from pxr import Usd, UsdGeom

    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    ids, base = mesh.node_ids, mesh.vertices
    states = [(ids, base.copy()), (ids, base + np.array([2.0, 0.0, 0.0]))]
    path = export_usd(mesh, tmp_path / "cube.usda", states=states, times=[0.0, 1.0])

    stage = Usd.Stage.Open(str(path))
    prim = UsdGeom.Mesh(next(p for p in stage.Traverse() if p.GetTypeName() == "Mesh"))
    points = prim.GetPointsAttr()

    # one frame per state, authored at integer frame indices (NOT physical time)
    assert points.GetTimeSamples() == [0.0, 1.0]
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0, 1)
    # frame 1 is the +x translated cube
    np.testing.assert_allclose(np.array(points.Get(1)) - np.array(points.Get(0)),
                               np.tile([2.0, 0.0, 0.0], (mesh.n_vertices, 1)), atol=1e-5)
    # an animated mesh must STILL author a default `points` + `extent`, else it is
    # invisible at the default time code (Omniverse's initial display) and cannot
    # be framed.
    assert points.Get() is not None and len(points.Get()) == mesh.n_vertices
    assert prim.GetExtentAttr().Get() is not None


def test_usd_states_are_frame_indices_not_physical_time(tmp_path):
    # d3plot state times are physical seconds (a crash is ~0.1 s). Authoring those
    # as time codes crams every state into a fraction of one frame, which is what
    # made a referenced stage look like it barely animated. Frame indices instead.
    from pxr import Usd, UsdGeom

    mesh = SurfaceMesh.from_deck(read_string(_solid_cube_deck()))
    ids, base = mesh.node_ids, mesh.vertices
    times = [0.0, 0.005, 0.01]
    states = [(ids, base + np.array([float(i), 0.0, 0.0])) for i in range(len(times))]
    path = export_usd(mesh, tmp_path / "crash.usda", states=states, times=times, fps=30.0)

    stage = Usd.Stage.Open(str(path))
    prim = UsdGeom.Mesh(next(p for p in stage.Traverse() if p.GetTypeName() == "Mesh"))
    assert prim.GetPointsAttr().GetTimeSamples() == [0.0, 1.0, 2.0]
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0, 2)
    assert stage.GetTimeCodesPerSecond() == 30.0
    # the physical times still ride along on the root prim (a prim attribute, so
    # unlike the stage timeline metadata it survives being referenced)
    state_times = stage.GetDefaultPrim().GetAttribute("stateTimes").Get()
    np.testing.assert_allclose(list(state_times), times)


def test_usd_animation_survives_being_referenced(tmp_path):
    # Omniverse's "Add Reference" makes the export a referenced layer, so its
    # startTimeCode/endTimeCode/timeCodesPerSecond (root-layer-only metadata) are
    # dropped. Every state must still be reachable on the host's integer frames.
    from pxr import Usd, UsdGeom

    mesh = SurfaceMesh.from_deck(read_string(_solid_cube_deck()))
    ids, base = mesh.node_ids, mesh.vertices
    states = [(ids, base + np.array([float(i), 0.0, 0.0])) for i in range(5)]
    exported = export_usd(mesh, tmp_path / "anim.usda", states=states,
                          times=[0.0, 0.01, 0.02, 0.03, 0.04])

    host = Usd.Stage.CreateNew(str(tmp_path / "host.usda"))
    xform = UsdGeom.Xform.Define(host, "/World")
    xform.GetPrim().GetReferences().AddReference(str(exported))

    prim = UsdGeom.Mesh(next(p for p in host.Traverse() if p.GetTypeName() == "Mesh"))
    assert prim.GetPointsAttr().GetTimeSamples() == [0.0, 1.0, 2.0, 3.0, 4.0]
    # each frame resolves to its own state through the reference
    for i in range(5):
        np.testing.assert_allclose(np.array(prim.GetPointsAttr().Get(i))[:, 0].min(),
                                   float(i), atol=1e-5)


def test_surface_carries_element_id_and_kind():
    # solids: every free face knows it came from solid element 1
    solid = SurfaceMesh.from_deck(read_string(_solid_cube_deck()))
    assert solid.face_eid.tolist() == [1] * solid.n_faces
    assert set(solid.face_kind.tolist()) == {SurfaceMesh.SOLID}
    # shells: the one face carries the shell element id and the shell kind
    code = rgb_to_primer_color(200, 100, 50)
    shell = SurfaceMesh.from_deck(read_string(_shell_deck_with_colour(code)))
    assert shell.face_eid.tolist() == [1]
    assert shell.face_kind.tolist() == [SurfaceMesh.SHELL]


def test_max_principal_strain():
    from HBMToolbox.Tools import D3plot
    # uniaxial strain -> the principal value is that strain
    uni = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.isclose(D3plot.max_principal_strain(uni), 0.1)
    # pure shear xy: principal = +/- shear; engineering halves the off-diagonal
    shear = np.array([0.0, 0.0, 0.0, 0.05, 0.0, 0.0])
    assert np.isclose(D3plot.max_principal_strain(shear), 0.05)
    assert np.isclose(D3plot.max_principal_strain(shear, engineering_shear=True), 0.025)
    # vectorises over leading axes
    batch = np.stack([uni, shear])
    np.testing.assert_allclose(D3plot.max_principal_strain(batch), [0.1, 0.05])


def test_usd_vertex_strain_field(tmp_path):
    deck = read_string(_solid_cube_deck())
    mesh = SurfaceMesh.from_deck(deck)
    ids, base = mesh.node_ids, mesh.vertices
    states = [(ids, base.copy()), (ids, base.copy())]
    # two frames of a per-vertex scalar aligned to mesh.vertices
    v0 = np.zeros(mesh.n_vertices)
    v1 = np.linspace(0.0, 0.2, mesh.n_vertices)
    from pxr import Usd, UsdGeom

    path = export_usd(mesh, tmp_path / "strain.usda", states=states, times=[0.0, 1.0],
                      vertex_values=[v0, v1], value_name="maxPrincipalStrain")
    stage = Usd.Stage.Open(str(path))
    prim = next(p for p in stage.Traverse() if p.GetTypeName() == "Mesh")
    api = UsdGeom.PrimvarsAPI(prim)

    # raw scalar primvar, vertex-interpolated and time-sampled
    raw = api.GetPrimvar("maxPrincipalStrain")
    assert raw and raw.GetInterpolation() == UsdGeom.Tokens.vertex
    assert raw.GetTimeSamples() == [0.0, 1.0]
    # the values are re-indexed into the part's own vertex block, like its points
    keep = mesh._partition()[0][1]
    np.testing.assert_allclose(list(raw.Get(1)), v1[keep], atol=1e-6)
    # colour-mapped displayColor replaces the constant part colour
    col = api.GetPrimvar("displayColor")
    assert col.GetInterpolation() == UsdGeom.Tokens.vertex
    assert col.GetTimeSamples() == [0.0, 1.0]


def test_usd_vertex_without_a_value_is_grey_not_the_bottom_of_the_scale(tmp_path):
    # NaN is "no value" (a vertex the d3plot did not cover): it must not be
    # coloured as the low end of the map, nor stretch the automatic range.
    from HBMToolbox.Tools.usd import NO_VALUE_RGB
    from pxr import Usd, UsdGeom

    mesh = SurfaceMesh.from_deck(read_string(_solid_cube_deck()))
    values = np.linspace(0.1, 0.2, mesh.n_vertices)
    values[0] = np.nan
    path = export_usd(mesh, tmp_path / "gap.usda", vertex_values=[values],
                      value_name="maxPrincipalStrain")
    stage = Usd.Stage.Open(str(path))
    prim = next(p for p in stage.Traverse() if p.GetTypeName() == "Mesh")
    api = UsdGeom.PrimvarsAPI(prim)
    keep = mesh._partition()[0][1]
    at = int(np.flatnonzero(keep == 0)[0])             # vertex 0 in the part block
    colours = np.array(api.GetPrimvar("displayColor").Get(0))
    np.testing.assert_allclose(colours[at], NO_VALUE_RGB, atol=1e-6)
    raw = np.array(api.GetPrimvar("maxPrincipalStrain").Get(0))
    assert np.isnan(raw[at])
    # the range came from the finite values: their minimum is the blue end of jet
    lowest = int(np.nanargmin(np.where(np.isnan(values), np.inf, values)[keep]))
    np.testing.assert_allclose(colours[lowest], (0.0, 0.0, 0.5), atol=1e-6)


def test_usd_sanitizes_prim_names(tmp_path):
    # a part name with spaces / punctuation must become a valid USD identifier
    from pxr import Usd

    code = rgb_to_primer_color(10, 20, 30)
    deck = read_string(_shell_deck_with_colour(code).replace("plate", "A Part-01!"))
    stage = Usd.Stage.Open(str(export_usd(deck, tmp_path / "s.usda")))
    assert stage.GetPrimAtPath("/model/A_Part_01/A_Part_01").GetTypeName() == "Mesh"


def test_elements_without_any_node_give_an_empty_surface() -> None:
    # Clipping into an empty node table used to index it at -1: SurfaceMesh is what
    # the viewer and the exporters build from, so a node-less deck crashed them.
    deck = read_string(
        "*KEYWORD\n*PART\np\n         1         1         1\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n*END\n")

    mesh = SurfaceMesh.from_deck(deck)

    assert mesh.n_faces == 0
    assert len(mesh.vertices) == 0
