"""Tools.blockmesh: faces of quads, swept to hexahedra and pentahedra, into a deck."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, read_string
from HBMToolbox.Tools import MassProperties, MeshQuality
from HBMToolbox.Tools import blockmesh as bm


def _deck() -> Deck:
    deck = Deck()
    mat = deck.add_material_elastic(1, "steel")
    mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3
    return deck


def _polygon_area(p) -> float:
    q = np.roll(p, -1, 0)
    return abs(float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum() / 2))


L_SHAPE = [(0, 0), (80, 0), (80, 10), (10, 10), (10, 60), (0, 60)]


@pytest.mark.parametrize("outline, size", [
    (bm.rectangle(100, 60), 5), (bm.circle(50, size=4), 4), (L_SHAPE, 4),
    (L_SHAPE[::-1], 4), ([(0, 0), (50, 0), (20, 40)], 5),
    (bm.i_section(200, 100, 5.6, 8.5, 12, size=2.8), 2.8),
    (bm.i_section(200, 100, 5.6, 8.5), 5)])
def test_any_outline_is_filled_exactly_and_sweeps_to_a_sound_mesh(outline, size):
    face = bm.fill_outline(outline, size)
    assert face.area == pytest.approx(_polygon_area(np.asarray(outline, float)))
    assert face.triangles < len(face.faces) / 2
    solid = bm.extrude(face, 20, 3)
    found = solid.check()
    assert found.ok, found.text()
    assert found.pieces == 1 and found.others == 0
    assert found.pentas == 3 * face.triangles
    assert found.volume == pytest.approx(20 * face.area)


def test_a_rectangle_is_a_plain_grid():
    face = bm.fill_outline(bm.rectangle(100, 60), 5)
    assert len(face.faces) == 240 and face.triangles == 0


def test_holes_are_left_out_and_must_lie_inside():
    hole = bm.circle(20, (50, 30), size=5)
    face = bm.fill_outline(bm.rectangle(100, 60), 5, [hole])
    assert face.area == pytest.approx(6000 - _polygon_area(hole))
    with pytest.raises(ValueError, match="outside the outline"):
        bm.fill_outline(bm.rectangle(100, 60), 5, [bm.circle(20, (98, 30))])


@pytest.mark.parametrize("bad, why", [
    ([(0, 0), (1, 0)], "three points"), ([(0, 0), (1, 0), (2, 0)], "encloses nothing"),
    ([(0, 0), (10, 10), (10, 0), (0, 12)], "could not be meshed|holes leave")])
def test_a_bad_outline_is_refused(bad, why):
    with pytest.raises(ValueError, match=why):
        bm.fill_outline(bad, 1)


def test_patch_and_ring_give_quads_only():
    s = np.linspace(0, 1, 5)
    flat = np.stack([s, 0 * s], 1)
    up = np.stack([0 * s, s], 1)
    face = bm.patch(flat, flat + [0, 1], up, up + [1, 0])
    assert len(face.faces) == 16 and face.area == pytest.approx(1)
    with pytest.raises(ValueError, match="do not meet"):
        bm.patch(flat, flat + [0, 2], up, up + [1, 0])
    outer = bm.circle(50, size=4)
    tube = bm.ring(outer * 0.8, outer, 2)
    assert tube.triangles == 0
    assert tube.area == pytest.approx(_polygon_area(outer) * (1 - 0.64))


def test_revolving_about_the_axis_makes_pentahedra_there():
    face = bm.grid(np.linspace(0, 10, 5), np.linspace(0, 20, 5))
    full = bm.revolve(face, 360, 24)
    found = full.check()
    assert found.ok, found.text()
    assert (found.hexas, found.pentas) == (3 * 4 * 24, 4 * 24)
    assert found.volume == pytest.approx(20 * _polygon_area(bm.circle(20)))
    quarter = bm.revolve(face, 90, 6).check()
    assert quarter.ok and quarter.volume == pytest.approx(found.volume / 4)
    hollow = bm.revolve(face.moved(5), 360, 24).check()
    assert hollow.ok and hollow.pentas == 0


def test_a_triangle_on_the_axis_makes_a_tetrahedron_or_a_pyramid():
    edge = bm.FaceMesh([[0, 0], [10, 0], [0, 10]], [[0, 1, 2, 2]])
    corner = bm.FaceMesh([[0, 0], [10, -5], [10, 5]], [[0, 1, 2, 2]])
    for face, volume in ((edge, 10**3 / 3), (corner, 2 * 10**3 / 3)):
        found = bm.revolve(face, 90, 1).check()
        assert found.others == 1 and found.volume == pytest.approx(volume / 2)
    quad = bm.FaceMesh([[0, 0], [10, -5], [20, 0], [10, 5]], [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="one corner only"):
        bm.revolve(quad, 90, 4)


def test_join_connects_matching_blocks_and_check_finds_a_loose_seam():
    below = bm.extrude(bm.grid([0, 1, 2], [0, 1]), 1)
    good = bm.join(below, bm.extrude(bm.grid([0, 1, 2], [1, 2]), 1))
    assert good.check().ok and len(good.points) == 18 and good.check().pieces == 1
    bad = bm.join(below, bm.extrude(bm.grid([0, 0.5, 1, 2], [1, 2]), 1))
    assert "not connected" in bad.check().text()
    apart = bm.SolidMesh(np.vstack([below.points, below.points + [0, 1, 0]]),
                         np.vstack([below.cells, below.cells + len(below.points)]))
    assert not apart.check().ok                        # touching, but nothing fused


@pytest.mark.parametrize("axis, box", [("x", (30, 4, 2)), ("y", (2, 30, 4)), ("z", (4, 2, 30))])
def test_along_turns_without_mirroring(axis, box):
    mesh = bm.extrude(bm.grid([0, 4], [0, 2]), 30).along(axis)
    assert np.ptp(mesh.points, axis=0).tolist() == list(box)
    assert mesh.check().ok


def test_add_mesh_writes_a_part_the_library_reads_the_same_way():
    deck = _deck()
    face = bm.fill_outline(bm.circle(50, size=8), 8)
    solid = bm.extrude(face, 100, 12)
    report = bm.add_mesh(deck, solid, material=1, title="bolt")
    assert report.new_part and "ESORT" in report.text()
    back = read_string(deck.write_string())
    assert back.validate().ok
    assert MeshQuality(back).run().issues == []
    volumes = back.geometry.solid_volumes(report.element_ids.tolist())
    assert volumes.min() > 0
    assert volumes.sum() == pytest.approx(solid.check().volume, rel=1e-9)
    assert MassProperties(back).run().total.mass == pytest.approx(volumes.sum() * 7.85e-9)
    again = bm.add_mesh(deck, solid.moved([100, 0, 0]), report.part)
    assert not again.new_part and not set(again.element_ids) & set(report.element_ids)


def test_add_mesh_refuses_and_leaves_the_deck_alone(monkeypatch):
    deck = _deck()
    deck.add_shell_section(5)
    deck.add_part(5, "shell part", secid=5, mid=1)
    cube = bm.extrude(bm.grid([0, 1], [0, 1]), 1)
    inverted = bm.SolidMesh(cube.points, cube.cells[:, [4, 5, 6, 7, 0, 1, 2, 3]])
    before = deck.write_string()
    for mesh, options, why in (
            (inverted, {"material": 1}, "did not pass"), (cube, {}, "needs a material"),
            (cube, {"material": 9}, "no material 9"), (cube, {"part": 9}, "no part 9"),
            (cube, {"part": 5}, "not a solid part"),
            (cube, {"material": 1, "include": "x.k"}, "no include file")):
        with pytest.raises(ValueError, match=why):
            bm.add_mesh(deck, mesh, **options)
        assert deck.write_string() == before

    def broken(*args, **kwargs):
        raise RuntimeError("half way")
    monkeypatch.setattr(deck, "add_element_arrays", broken)
    with pytest.raises(RuntimeError, match="half way"):
        bm.add_mesh(deck, cube, material=1)
    assert deck.write_string() == before and deck.graph.parts.get(6) is None


def test_section_face_reads_plain_data():
    assert bm.section_face({"rectangle": [20, 10]}, 5).area == pytest.approx(200)
    assert bm.section_face({"tube": [50, 40]}, 2.5).triangles == 0
    holed = bm.section_face([[0, 0], [40, 0], [40, 40], [0, 40]], 4, [[20, 20, 10]])
    assert holed.area < 1600
    for bad in ({"circle": [1, 2]}, {"tube": [4, 5]}, {"rectangle": [1, -1]}, {}):
        with pytest.raises(ValueError):
            bm.section_face(bad, 1)
