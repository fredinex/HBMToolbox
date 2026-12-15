"""Soft-tissue positioning on the plausible synthetic knee of ``tests/_knee_model.py``.

The extensors (quadriceps, patella, patellar tendon) lie in front of the knee axis, the
hamstring behind it, so flexion lengthens the quadriceps and shortens the hamstring --
the checks the older synthetic leg (``tests/_anatomy_model.py``) cannot make.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import (
    AnatomySpec,
    attach_tree,
    discover,
    map_soft_tissue,
    pose_bones,
)

sys.path.insert(0, str(Path(__file__).parent))
import _knee_model as K  # noqa: E402

ANGLES = (15.0, 30.0, 60.0, 90.0)


@pytest.fixture(scope="module")
def posed(tmp_path_factory):
    """``{angle: (anatomy, bone pose, soft-tissue result)}``."""
    path = tmp_path_factory.mktemp("knee") / "tree.key"
    path.write_text(K.tree_text())
    out = {}
    for angle in (0.0, *ANGLES):
        deck = DynaParser.read_string(K.build_model())
        attach_tree(deck, path)
        d = copy.deepcopy(K.SPEC)
        d["pose"] = {"Tibia": angle}
        d["follower"] = K.FOLLOWER
        spec = AnatomySpec.from_dict(d)
        anatomy = discover(deck, spec)
        bone_pose = pose_bones(deck, anatomy, spec)
        out[angle] = (anatomy, bone_pose, map_soft_tissue(deck, anatomy, bone_pose))
    return out


def test_discovery_finds_the_units_and_their_attachments(posed) -> None:
    anatomy, _, _ = posed[0.0]
    assert not anatomy.warnings
    units = {u.name: u for u in anatomy.units}
    assert set(units) == {"Quadriceps", "Patellar tendon", "Hamstring"}
    assert sorted(units["Quadriceps"].bones) == ["Femur", "Patella"]
    assert sorted(units["Patellar tendon"].bones) == ["Patella", "Tibia"]
    assert sorted(units["Hamstring"].bones) == ["Femur", "Tibia"]
    assert len(units["Quadriceps"].fibre_elements) == 12


def test_rest_pose_is_the_identity(posed) -> None:
    _, bone_pose, result = posed[0.0]
    assert bone_pose.followers[0].angle == pytest.approx(0.0, abs=1e-9)
    for r in result.items.values():
        assert r.mesh["inverted"] == 0
        assert r.mesh["min_jacobian_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert not result.warnings


@pytest.mark.parametrize("angle", ANGLES)
def test_patella_follows_without_turning_its_tendon(posed, angle) -> None:
    _, bone_pose, result = posed[angle]
    (f,) = bone_pose.followers
    assert f.converged and 0.85 < f.angle / angle < 1.0
    assert max(f.turn) < 10.0 and not bone_pose.warnings
    pt = result.items["Patellar tendon"]
    # far from both axes the tendon is a link between its posed ends; it keeps its length
    assert pt.mode == "link" and abs(pt.strain) < 0.002
    assert max(pt.end_turn) < 15.0
    assert pt.mesh["inverted"] == 0 and pt.mesh["min_jacobian_ratio"] > 0.9
    assert pt.mesh["volume_ratio"] == pytest.approx(1.0, abs=0.01)


def test_flexion_lengthens_the_quadriceps_and_shortens_the_hamstring(posed) -> None:
    quad = [posed[a][2].items["Quadriceps"] for a in ANGLES]
    ham = [posed[a][2].items["Hamstring"] for a in ANGLES]
    assert all(q.mode == "centreline" for q in quad)
    assert 0.0 < quad[0].strain < quad[1].strain < quad[2].strain < quad[3].strain
    assert 0.0 > ham[0].strain > ham[1].strain > ham[2].strain > ham[3].strain
    for q, h in zip(quad, ham, strict=True):
        assert q.lam > 1.0 > h.lam
        assert q.fibre_stretch["mean"] > 1.0 > h.fibre_stretch["mean"]
        # the belly keeps its volume (1/sqrt(lambda) across it)
        assert q.mesh["volume_ratio"] == pytest.approx(1.0, abs=0.015)
        assert h.mesh["volume_ratio"] == pytest.approx(1.0, abs=0.015)
        assert q.mesh["inverted"] == 0 and q.mesh["min_jacobian_ratio"] > 0.6
        assert h.mesh["inverted"] == 0
        assert q.tendon_error < 5e-3          # grid resolution: 0.27 % at every angle


def test_hamstring_link_leaves_its_bones_along_their_tangents(posed) -> None:
    # on the flexor side the hamstring bowstrings as a link; its distal tendon's chord
    # turns 47 degrees against the tibia at 60, 78 at 90 -- the Hermite link curve takes
    # that turn, so the elements at the insertion stay sound (a straight line left
    # J/J0 0.02 at 90 degrees)
    for angle, least in ((60.0, 40.0), (90.0, 70.0)):
        _, _, result = posed[angle]
        h = result.items["Hamstring"]
        assert h.mode == "link" and h.end_turn[1] > least
        assert h.mesh["inverted"] == 0 and h.mesh["min_jacobian_ratio"] > 0.8
        assert 0.6 < h.lam < 1.0
        assert not any(w.what == "Hamstring" for w in result.warnings)


# -- attachment detection: surface and distance ---------------------------------------

def _part_wide_tie() -> str:
    """The knee with the quadriceps tied to the femur by its whole proximal tendon part
    (SURFATYP 3) instead of the node set of its end face."""
    text = K.build_model()
    old = f"{101:10d}{1:10d}{4:10d}{3:10d}"
    assert text.count(old) == 1
    return text.replace(old, f"{10:10d}{1:10d}{3:10d}{3:10d}")


def _quad_femur(anatomy):
    (a,) = [a for a in anatomy.attachments if a.part == 10 and a.bone == "Femur"]
    return a


def test_a_part_wide_tie_attaches_only_the_surface_next_to_the_bone() -> None:
    face = K.mesh().ends[10, 0]
    coincident = _quad_femur(discover(DynaParser.read_string(K.build_model()),
                                      AnatomySpec.from_dict(K.SPEC)))
    assert coincident.nodes == face and coincident.distance == pytest.approx(0.0, abs=1e-9)

    anatomy = discover(DynaParser.read_string(_part_wide_tie()), AnatomySpec.from_dict(K.SPEC))
    a = _quad_femur(anatomy)
    assert a.nodes == face                       # 36 tied nodes, 9 on the femur
    (w,) = [w for w in anatomy.warnings if w.what == "tie quadriceps to femur"]
    assert "27 of 36 tied soft nodes not taken as attached: 2 inside their part" in w.why
    assert "up to 0 from the bone" in anatomy.summary()


def test_attachment_options() -> None:
    deck = DynaParser.read_string(_part_wide_tie())
    # without the surface test the inner nodes count, if near enough
    loose = AnatomySpec.from_dict({**K.SPEC, "attachments": {"surface_only": False,
                                                             "max_distance": 1e3}})
    assert len(_quad_femur(discover(deck, loose)).nodes) == 36
    for bad in ({"max_distance": 0}, {"distance_factor": -1}, {"surface_only": 1},
                {"tolerance": 1}):
        with pytest.raises(ValueError, match=r"\[attachments\]"):
            AnatomySpec.from_dict({**K.SPEC, "attachments": bad})
    assert AnatomySpec.from_dict(K.SPEC).attachments == {
        "max_distance": None, "distance_factor": 0.5, "surface_only": True}


def test_a_tie_across_a_gap_is_not_an_attachment() -> None:
    # the lattice leg's ties bridge gaps of one to three cells (its spec accepts them
    # with max_distance = 10): by default those nodes are not attached, and that is said
    import _anatomy_model as M
    spec = {k: v for k, v in M.SPEC.items() if k != "attachments"}
    an = discover(DynaParser.read_string(M.build_model()), AnatomySpec.from_dict(spec))
    assert not [a for a in an.attachments if a.contact == "tie patellar tendon"]
    (w,) = [w for w in an.warnings if w.what == "tie patellar tendon"]
    assert "4 of 4 tied soft nodes not taken as attached: 0 inside their part, 4 farther" in w.why
    assert any(w.what == "tendon 13 Patellar tendon" and "not attached" in w.why
               for w in an.warnings)


def test_point_triangle_distance_matches_dense_sampling() -> None:
    import numpy as np
    from HBMToolbox.Tools.positioning.anatomy import _point_triangle_distance
    rng = np.random.default_rng(7)
    a, b, c = (rng.normal(size=(200, 3)) for _ in range(3))
    p = rng.normal(size=(200, 3)) * 2.0
    got = _point_triangle_distance(p, a, b, c)
    u, v = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
    keep = (u + v) <= 1.0
    u, v = u[keep], v[keep]
    for i in range(0, 200, 7):
        pts = a[i] + np.outer(u, b[i] - a[i]) + np.outer(v, c[i] - a[i])
        brute = np.linalg.norm(pts - p[i], axis=1).min()
        assert got[i] <= brute + 1e-12 and got[i] == pytest.approx(brute, abs=2e-2)
    # degenerate triangles: a segment and a point
    seg = _point_triangle_distance(np.array([[0.0, 1.0, 0.0]]), np.zeros((1, 3)),
                                   np.array([[2.0, 0, 0]]), np.array([[2.0, 0, 0]]))
    dot = _point_triangle_distance(np.array([[0.0, 3.0, 4.0]]), np.zeros((1, 3)),
                                   np.zeros((1, 3)), np.zeros((1, 3)))
    assert seg[0] == pytest.approx(1.0) and dot[0] == pytest.approx(5.0)


# -- lengths measured on the written mesh ----------------------------------------------

def test_lengths_on_the_written_mesh_agree_with_the_curve(posed) -> None:
    _, _, rest = posed[0.0]
    for r in rest.items.values():
        assert r.final["strain"] == pytest.approx(0.0, abs=1e-12)
    for angle in ANGLES:
        _, _, result = posed[angle]
        for name in ("Quadriceps", "Hamstring", "Patellar tendon"):
            r = result.items[name]
            assert r.final["L0"] > 0
            assert r.final["strain"] == pytest.approx(r.strain, abs=0.006), (angle, name)
        # the tendons keep their length on the mesh too, attachment correction included
        for name in ("Quadriceps", "Hamstring"):
            assert result.items[name].final["tendon_error"] < 0.01
        assert result.items["Patellar tendon"].final["tendon_error"] is None
    assert "written mesh: L0" in posed[60.0][2].summary()
    d = posed[60.0][2].to_dict()["items"]["Quadriceps"]["final"]
    assert set(d) == {"L0", "L", "strain", "tendon_error"}


# -- every attachment is enforced, not only the two ends --------------------------------

def test_every_attachment_goes_with_its_bone(tmp_path) -> None:
    import numpy as np
    from HBMToolbox.Tools.positioning import Attachment
    path = tmp_path / "tree.key"
    path.write_text(K.tree_text())
    deck = DynaParser.read_string(K.build_model())
    ref = DynaParser.read_string(K.build_model())
    attach_tree(deck, path)
    d = copy.deepcopy(K.SPEC)
    d["pose"] = {"Tibia": 60.0}
    d["follower"] = K.FOLLOWER
    spec = AnatomySpec.from_dict(d)
    anatomy = discover(deck, spec)
    m = K.mesh()
    units = {u.name: u for u in anatomy.units}
    # a second face on an end bone, half-way along the item (surface nodes of the
    # hamstring belly's middle on the tibia), and a face on a third bone (surface nodes
    # near the quadriceps belly's distal end on the tibia: a unit of three bones, like a
    # rectus with the vasti)
    extra = {"Hamstring": Attachment(21, "Tibia", "synthetic", sorted(m.lines[21][5:8])),
             "Quadriceps": Attachment(11, "Tibia", "synthetic", sorted(m.lines[11][9:11]))}
    for name, att in extra.items():
        units[name].attachments.append(att)
        anatomy.attachments.append(att)
    bone_pose = pose_bones(deck, anatomy, spec)
    result = map_soft_tissue(deck, anatomy, bone_pose)
    r, t = bone_pose.transform("Tibia")
    for att in extra.values():
        ids = np.array(att.nodes, dtype=np.int64)
        want = ref.geometry.coordinates_of(ids) @ r.T + t
        assert np.abs(deck.geometry.coordinates_of(ids) - want).max() < 1e-9
    # the original ends still land on their bones
    rf, tf = bone_pose.transform("Femur")
    ids = np.array(m.ends[10, 0], dtype=np.int64)
    assert np.abs(deck.geometry.coordinates_of(ids)
                  - (ref.geometry.coordinates_of(ids) @ rf.T + tf)).max() < 1e-9
    (w,) = [w for w in result.warnings if w.what == "Quadriceps" and "3 bones" in w.why]
    assert "go with their bones exactly" in w.why
