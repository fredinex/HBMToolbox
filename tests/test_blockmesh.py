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


@pytest.mark.parametrize("offset", [1e6, 1e12])
def test_translated_outline_keeps_its_edges_and_hole(offset):
    outline = bm.rectangle(8, 4, (offset, offset))
    hole = bm.rectangle(2, 2, (offset + 2, offset + 1))
    face = bm.fill_outline(np.vstack([outline, outline[:1]]), 1, [hole])
    assert face.area == pytest.approx(28)
    np.testing.assert_array_equal(face.points.min(axis=0), [offset, offset])
    solid = bm.extrude(face, [offset, offset + 3]).check()
    assert solid.ok, solid.text()
    assert solid.volume == pytest.approx(84)


def test_translated_patch_still_requires_matching_corners():
    offset = 1e8
    bottom = offset + np.array([[0, 0], [5, 0]])
    top = bottom + [0, 5]
    left = offset + np.array([[0, 0], [0, 5]])
    right = left + [5, 0]
    assert bm.patch(bottom, top, left, right).area == pytest.approx(25)
    left[0, 1] += 1
    with pytest.raises(ValueError, match="do not meet"):
        bm.patch(bottom, top, left, right)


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


def test_add_mesh_takes_its_ids_from_a_start():
    deck = _deck()
    solid = bm.extrude(bm.fill_outline(bm.circle(20, size=8), 8), 16, 2)
    first = bm.add_mesh(deck, solid, material=1, ids_from=12_000_000)
    assert first.node_ids.min() == 12_000_000 and first.element_ids.min() == 12_000_000
    second = bm.add_mesh(deck, solid.moved([50, 0, 0]), first.part,
                         ids_from={"element": 12_000_000})
    assert second.element_ids.min() == first.element_ids.max() + 1     # stepped over
    assert second.node_ids.min() == first.node_ids.max() + 1   # nodes as usual: above all
    assert read_string(deck.write_string()).validate().ok
    with pytest.raises(ValueError, match="node and element"):
        bm.add_mesh(deck, solid, first.part, ids_from={"nodes": 5})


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


# -- bridges, walls, and joining onto what the deck has ---------------------------------


def _side(box, axis: int, sign: int):
    return box.patch(lambda c, n: n[:, axis] * sign > 0.9)


def _box(corner, size, parts):
    x, y, z = (np.linspace(c, c + s, n + 1) for c, s, n in zip(corner, size, parts, strict=True))
    return bm.extrude(bm.grid(x, y), z)


def test_patch_takes_outer_faces_and_refuses_none():
    box = _box((0, 0, 0), (30, 20, 10), (3, 2, 1))
    top = _side(box, 2, 1)
    assert len(top.faces) == 6 and len(top.points) == 12 and set(top.points[:, 2]) == {10}
    with pytest.raises(ValueError, match="no outer face"):
        box.patch(lambda c, n: c[:, 0] > 99)


def test_bridge_connects_two_bodies_of_another_size_and_numbering():
    one = _box((0, 0, 0), (10, 20, 12), (2, 4, 3))
    two = _box((60, 40, 30), (10, 8, 6), (1, 4, 3))
    two = bm.SolidMesh(two.points[::-1], len(two.points) - 1 - two.cells)     # other numbers
    link = bm.bridge(_side(one, 0, 1), _side(two, 0, -1), layers=10)
    assert len(link.cells) == 120 and link.check().ok
    whole = bm.join(one, two, link).check()
    assert whole.ok and whole.pieces == 1
    p = link.points.reshape(11, -1, 3)                   # square to the faces at both ends
    for step in (p[1] - p[0], p[-1] - p[-2]):
        assert (step[:, 0] > 5 * np.abs(step[:, 1:]).max(axis=1)).all()


def test_a_straight_bridge_is_the_body_between():
    one, two = _box((0, 0, 0), (5, 10, 10), (1, 2, 2)), _box((25, 0, 0), (5, 10, 10), (1, 2, 2))
    ends = _side(one, 0, 1), _side(two, 0, -1)
    for bend in (0.0, 1.0):
        link = bm.bridge(*ends, bend=bend)
        assert len(link.cells) == 4 * 4 and link.check().volume == pytest.approx(2000)
    waist = bm.bridge(*ends, layers=8, middle=0.5)
    assert np.ptp(waist.points.reshape(9, -1, 3)[4][:, 1]) == pytest.approx(5)


def test_a_bridge_turns_a_corner_with_triangles_in_the_patch():
    face = bm.fill_outline(bm.circle(20, size=5), 5)
    assert face.triangles
    rod = bm.extrude(face, 20, 4)
    quarter = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])          # about y: up becomes +x
    other = bm.SolidMesh(rod.points @ quarter + [40, 0, 60], rod.cells)
    link = bm.bridge(rod.patch(lambda c, n: c[:, 2] > 19.9),
                     other.patch(lambda c, n: c[:, 0] < 40.1), layers=14)
    found = bm.join(rod, link, other).check()
    assert found.ok and found.pieces == 1 and found.pentas == face.triangles * 22


def test_a_bridge_refuses_patches_of_another_layout():
    left = _side(_box((0, 0, 0), (5, 10, 10), (1, 2, 6)), 0, 1)
    for parts, why in (((1, 2, 5), "the patches differ"), ((1, 3, 4), "differ|another layout")):
        with pytest.raises(ValueError, match=why):
            bm.bridge(left, _side(_box((30, 0, 0), (5, 10, 10), parts), 0, -1))
    pair = bm.ShellMesh(np.array([[x, y, 0.0] for x in (0, 1, 5, 6) for y in (0, 1)]),
                        [[0, 2, 3, 1], [4, 6, 7, 5]])
    with pytest.raises(ValueError, match="several pieces"):
        bm.bridge(pair, pair.moved([0, 0, 9]))


def test_extrude_line_makes_walls_open_and_closed():
    tube = bm.extrude_line(bm.circle(20, size=3), [0, 5, 20])
    middle = tube.points[tube.faces].mean(axis=1)
    p = tube.points[tube.faces]
    out = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    assert (np.einsum("ij,ij->i", out[:, :2], middle[:, :2]) > 0).all() and tube.check() == []
    angle = bm.extrude_line([(0, 0), (10, 0), (10, 10)], 30, 3, closed=False)
    assert len(angle.faces) == 6 and np.ptp(angle.along("x").points[:, 0]) == 30
    folded = bm.ShellMesh(angle.points, angle.faces[:, [0, 2, 1, 3]])
    assert "flat or folded" in folded.check()[0]
    loose = bm.ShellMesh(np.concatenate([angle.points, angle.points + [0, 5, 0]]),
                         np.concatenate([angle.faces, angle.faces + len(angle.points)]))
    assert "not connected" in loose.check()[0]


def test_onto_shares_nodes_between_parts_of_solids_and_shells():
    deck = _deck()
    plate = bm.join(bm.extrude(bm.fill_outline(bm.rectangle(60, 40), 5, holes=[
        bm.circle(20, (30, 20), size=5)]), 10, 2), _box((0, -5, 0), (60, 5, 10), (12, 1, 2)))
    base = bm.add_mesh(deck, plate, material=1, title="plate")
    block = bm.add_mesh(deck, _box((0, -5, 10), (60, 5, 10), (12, 1, 2)), material=1,
                        title="rib", onto=base.part)
    assert len(block.shared_ids) == 26 and block.part != base.part
    tube = bm.extrude_line(bm.circle(20, (30, 20), size=5), [-40, -20, 0, 5, 10])
    pipe = bm.add_shells(deck, tube, material=1, thickness=2, title="pipe", onto=[base.part])
    n = len(bm.circle(20, size=5))
    assert len(pipe.shared_ids) == 3 * n and len(pipe.node_ids) == 2 * n
    assert "shell(s)" in pipe.text() and f"{3 * n} shared" in pipe.text()
    back = read_string(deck.write_string())
    assert back.validate().ok and back.part_element_family(pipe.part) == "shell"
    both = set(back.get_part_nodes(pipe.part)) & set(back.get_part_nodes(base.part))
    assert both == set(pipe.shared_ids.tolist())
    section = back.graph.sections[back.part(pipe.part).values["secid"]]
    assert section.t1 == 2 and section.elform == 16


def test_onto_refuses_a_seam_that_only_touches_and_leaves_the_deck_alone():
    deck = _deck()
    base = bm.add_mesh(deck, _box((0, 0, 0), (40, 40, 10), (4, 4, 1)), material=1)
    before = deck.write_string()
    wall = bm.extrude_line([(0, 0), (20, 0)], 10, closed=False)
    for make, mesh, onto, why in (
            (bm.add_mesh, _box((0, 0, 10), (40, 40, 10), (8, 4, 1)), base.part, "only touches"),
            (bm.add_mesh, _box((0, 0, 10), (20, 20, 5), (2, 1, 1)), base.part, "only touches"),
            (bm.add_mesh, _box((0, 0, 11), (40, 40, 10), (4, 4, 1)), base.part, "no node of the"),
            (bm.add_mesh, _box((0, 0, 10), (40, 40, 10), (4, 4, 1)), 77, "no part 77"),
            (bm.add_shells, wall, base.part, "only touches")):
        options = {"thickness": 1.0} if make is bm.add_shells else {}
        with pytest.raises(ValueError, match=why):
            make(deck, mesh, material=1, onto=onto, **options)
        assert deck.write_string() == before
    with pytest.raises(ValueError, match="needs a thickness"):
        bm.add_shells(deck, wall, material=1)
    with pytest.raises(ValueError, match="not a shell part"):
        bm.add_shells(deck, wall, base.part)
    assert deck.write_string() == before


def test_a_failed_write_takes_the_shells_back(monkeypatch):
    deck = _deck()
    wall = bm.extrude_line([(0, 0), (20, 0)], 10, closed=False)
    first = bm.add_shells(deck, wall, material=1, thickness=1.0)
    before = deck.write_string()
    again = bm.add_shells(deck, wall.moved([0, 50, 0]), first.part)
    assert not again.new_part

    deck = read_string(before)
    real = type(deck).add_element_arrays

    def broken(self, *args, **kwargs):
        real(self, *args, **kwargs)
        raise RuntimeError("at the end")
    monkeypatch.setattr(type(deck), "add_element_arrays", broken)
    with pytest.raises(RuntimeError, match="at the end"):
        bm.add_shells(deck, wall.moved([0, 50, 0]), first.part)
    assert deck.write_string() == before


@pytest.mark.parametrize("way", [(60, 0, 0), (0, 60, 0), (45, 30, 0)])
def test_a_bridge_between_two_tops_is_a_handle_of_even_thickness(way):
    box = _box((0, 0, 0), (15, 10, 5), (3, 2, 1))
    top = _side(box, 2, 1)
    link = bm.bridge(top, top.moved(way), layers=20)
    assert link.check().ok and bm.join(box, box.moved(way), link).check().ok
    arch = link.points.reshape(21, -1, 3)[10]
    assert np.ptp(arch[:, 2]) > 9


def test_a_bridge_refuses_sides_that_look_away_from_each_other():
    one, two = _box((0, 0, 0), (5, 10, 10), (1, 2, 2)), _box((30, 0, 0), (5, 10, 10), (1, 2, 2))
    with pytest.raises(ValueError, match="first patch looks away"):
        bm.bridge(_side(one, 0, -1), _side(two, 0, -1))
    with pytest.raises(ValueError, match="second patch looks away"):
        bm.bridge(_side(one, 0, 1), _side(two, 0, 1))


def test_onto_keeps_layers_apart_that_are_far_thinner_than_wide():
    deck = _deck()
    base = bm.add_mesh(deck, _box((0, 0, 0), (10, 10, 5), (2, 2, 1)), material=1)
    film = bm.extrude(bm.grid([0, 5, 10], [0, 5, 10]), [5, 5.03, 5.06])
    report = bm.add_mesh(deck, film, material=1, onto=base.part)
    assert len(report.shared_ids) == 9 and len(report.node_ids) == 18


def test_onto_refuses_elements_on_top_of_those_there():
    deck = _deck()
    box = _box((0, 0, 0), (10, 10, 5), (2, 2, 1))
    base = bm.add_mesh(deck, box, material=1)
    skin = bm.ShellMesh(box.points, box.skin())
    cover = bm.add_shells(deck, skin, material=1, thickness=1.0, onto=base.part)   # a skin may
    before = deck.write_string()
    with pytest.raises(ValueError, match="there already"):
        bm.add_mesh(deck, box, material=1, onto=base.part)
    with pytest.raises(ValueError, match="there already"):
        bm.add_shells(deck, skin, material=1, thickness=1.0, onto=[base.part, cover.part])
    assert deck.write_string() == before
    again = bm.add_mesh(deck, box.moved([0, 0, 5]), base.part, onto=base.part)     # beside: fine
    assert len(again.shared_ids) == 9
