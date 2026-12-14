"""The surface meshed to a size, and the tets that stand on it."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import blockmesh as bm
from HBMToolbox.Tools import tetmesh
from HBMToolbox.Tools.tetmesh._refine_seed import inside_body
from HBMToolbox.Tools.tetmesh.fill import FillError, _closed, _hull


@pytest.fixture(params=["python", "rust:strict"])
def backend(request):
    """Both implementations of the surface remeshing."""
    if request.param != "python" and not hasattr(_rs(), "remesh_surface"):
        pytest.skip("the compiled extension has no surface remeshing")
    return request.param


def _rs():
    try:
        from HBMToolbox.DynaParser import _dynaparser_rs
    except ImportError:
        return object()
    return _dynaparser_rs


def given(mesh):
    """The skin of a solid mesh as an outward triangle surface."""
    prepared = _closed(_hull(mesh.points, mesh.skin()), "no hull")
    return prepared.points, prepared.tri_index


def tube(outer=40, inner=24, length=30, size=4):
    return bm.extrude(bm.section_face({"tube": [outer, inner]}, size), length, length // size)


def closed(mesh) -> bool:
    return tetmesh.diagnose(_hull(mesh.points, mesh.tri)).ok


@pytest.mark.parametrize("size", [3.0, 6.0])
def test_edges_come_out_at_the_size_asked_for(size, backend):
    mesh = tetmesh.remesh_surface(*given(tube()), size, backend=backend)
    edges = mesh.edge_lengths()
    assert np.median(edges) == pytest.approx(size, rel=0.1)
    assert np.mean((edges > 0.6 * size) & (edges < 1.5 * size)) > 0.95
    assert np.percentile(mesh.min_angles(), 1) > 25
    assert closed(mesh)
    assert mesh.volume == pytest.approx(mesh.given, rel=0.03)


def test_a_block_keeps_its_shape_exactly(backend):
    block = bm.extrude(bm.grid([0, 30], [0, 20]), 10, 1)          # 12 triangles to start from
    mesh = tetmesh.remesh_surface(*given(block), 4, backend=backend)
    assert mesh.volume == pytest.approx(6000, rel=1e-9)
    corners = {tuple(p) for p in np.round(mesh.points, 9)}
    assert {(x, y, z) for x in (0.0, 30.0) for y in (0.0, 20.0) for z in (0.0, 10.0)} <= corners
    on_wall = (np.isclose(mesh.points, 0) | np.isclose(mesh.points, [30, 20, 10])).any(axis=1)
    assert on_wall.all()


def test_the_rims_of_a_tube_stay(backend):
    mesh = tetmesh.remesh_surface(*given(tube()), 4, backend=backend)
    ends = np.isclose(mesh.points[:, 2], 0) | np.isclose(mesh.points[:, 2], 30)
    r = np.hypot(*mesh.points[ends][:, :2].T)
    assert (r > 19.6).sum() >= 2 * 25 and (r < 12.01).sum() >= 2 * 15     # both rings, both ends


def test_a_small_hole_is_not_meshed_away(backend):
    plate = bm.extrude(bm.fill_outline(bm.rectangle(40, 40), 2, [bm.circle(4, (20, 20), 1)]), 8, 4)
    mesh = tetmesh.remesh_surface(*given(plate), 6, backend=backend)
    assert closed(mesh)
    inside = np.hypot(*(mesh.points[:, :2] - 20).T) < 2.01
    assert inside.sum() >= 14                                    # 7 or more nodes to a ring


def test_the_same_every_time_and_wherever_it_lies(backend):
    points, tri = given(tube())
    one, two = (tetmesh.remesh_surface(points, tri, 5, backend=backend) for _ in range(2))
    assert np.array_equal(one.points, two.points) and np.array_equal(one.tri, two.tri)
    far = tetmesh.remesh_surface(points * 1e-3 + [2000, 0, 0], tri, 5e-3, backend=backend)
    assert closed(far) and np.median(far.edge_lengths()) == pytest.approx(5e-3, rel=0.1)


def test_what_is_no_size_or_no_closed_surface_is_refused(backend):
    points, tri = given(tube())
    for size in (0, -1, np.nan):
        with pytest.raises(ValueError, match="size"):
            tetmesh.remesh_surface(points, tri, size, backend=backend)
    with pytest.raises(ValueError, match="not closed"):
        tetmesh.remesh_surface(points, tri[1:], 5, backend=backend)
    with pytest.raises(TimeoutError):
        tetmesh.remesh_surface(points, tri, 2, max_seconds=0, backend=backend)


def test_remeshing_rejects_empty_triangles_bad_indices_and_nonfinite_points(backend):
    points = np.vstack([np.zeros(3), np.eye(3)])
    tri = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)])
    with pytest.raises(ValueError, match="no triangles"):
        tetmesh.remesh_surface(points, tri[:0], 1, backend=backend)
    for bad_index in (-1, len(points)):
        with pytest.raises(ValueError, match="names a point"):
            tetmesh.remesh_surface(points, np.where(tri == 3, bad_index, tri), 1, backend=backend)
    points[3, 2] = np.inf
    with pytest.raises(ValueError, match="must be finite"):
        tetmesh.remesh_surface(points, tri, 1, backend=backend)


def test_both_backends_agree_on_a_body():
    """A body with rounded and flat parts, remeshed by both: alike in what matters."""
    body = bm.extrude(bm.section_face({"tube": [40, 24]}, 4), 30, 7)
    points, tri = given(body)
    py = tetmesh.remesh_surface(points, tri, 4, backend="python")
    rs = tetmesh.remesh_surface(points, tri, 4, backend="rust:strict")
    assert len(rs.tri) == pytest.approx(len(py.tri), rel=0.05)
    for f in (np.min, np.max, np.median):
        assert f(rs.edge_lengths()) == pytest.approx(f(py.edge_lengths()), rel=0.2)
    assert rs.min_angles().min() > 0.8 * py.min_angles().min()
    low = [np.percentile(m.min_angles(), 5) for m in (rs, py)]
    assert low[0] == pytest.approx(low[1], rel=0.1)
    assert rs.volume == pytest.approx(py.volume, rel=0.01)
    assert closed(rs)


def test_the_cancel_of_the_caller_reaches_the_remeshing(backend):
    from HBMToolbox.Tools.tetmesh._clock import reporting

    def cancel(_text):
        raise KeyboardInterrupt("cancelled")

    points, tri = given(tube())
    with reporting(cancel), pytest.raises(KeyboardInterrupt):
        tetmesh.remesh_surface(points, tri, 4, backend=backend)


# -- the tets --------------------------------------------------------------------------------

def test_a_body_is_filled_at_the_size(tmp_path):
    body = tube()
    fill = tetmesh.compute_body(body.points, body.skin(), size=4)
    assert fill.ok, fill.text()
    edges = fill.edge_lengths()
    assert np.median(edges) == pytest.approx(4, rel=0.1) and edges.max() < 12
    assert "surface mesh of size 4" in fill.text()

    deck = DynaParser.Deck()
    deck.add_material_elastic(1)
    report = fill.apply(deck, material=1, title="tube")
    assert len(report.node_ids) == fill.added == len(fill.points)
    deck.write(tmp_path / "tube.k")
    back = DynaParser.read(tmp_path / "tube.k")
    assert back.part_element_family(report.part) == "solid"
    assert back.solid_section(back.part(report.part)["secid"])["elform"] == 13


def test_a_thick_body_has_no_long_edges_inside():
    body = bm.extrude(bm.section_face({"circle": 50}, 6), 50, 8)
    fill = tetmesh.compute_body(body.points, body.skin(), size=6)
    assert fill.ok and fill.edge_lengths().max() < 3 * 6


@pytest.fixture
def skin_deck():
    """A block's skin in coarse shells, part 1."""
    block = bm.extrude(bm.grid([0, 15, 30], [0, 10, 20]), 20, 2)
    skin = block.skin()
    deck = DynaParser.Deck()
    deck.add_material_elastic(1)
    deck.add_shell_section(1)
    deck.add_part(1, "skin", secid=1, mid=1)
    used = np.unique(skin)
    deck.add_nodes({int(i) + 1: block.points[i] for i in used})
    deck.add_element_arrays("shell", np.arange(1, len(skin) + 1), np.ones(len(skin), int), skin + 1)
    return deck


def test_a_hull_in_a_deck_with_a_size(skin_deck):
    fill = tetmesh.compute_fill(skin_deck, [1], size=5)
    assert fill.ok and len(fill.prepared) > 3 * len(fill.given)
    report = fill.apply(skin_deck, material=1)
    assert len(report.node_ids) == len(fill.points)              # none shared with the shells
    assert any("share no node" in n for n in report.notes)


def test_a_hull_that_moved_meanwhile_is_refused(skin_deck):
    fill = tetmesh.compute_fill(skin_deck, [1], size=5)
    skin_deck.filter("*NODE")[0].table.column("x")[0] += 1.0
    skin_deck.invalidate_graph()
    with pytest.raises(FillError, match="changed"):
        fill.apply(skin_deck, material=1)


def test_a_size_too_coarse_for_a_thin_wall_is_refused():
    body = bm.extrude(bm.section_face({"tube": [100, 99.8]}, 10), 50, 5)
    with pytest.raises(FillError, match="too coarse"):
        tetmesh.compute_body(body.points, body.skin(), size=10)


def test_an_open_surface_is_refused():
    body = tube()
    with pytest.raises(FillError, match="not one closed hull"):
        tetmesh.compute_body(body.points, body.skin()[1:], size=4)


def test_inside_body():
    points, tri = given(tube())
    p = np.random.default_rng(3).uniform([-22, -22, -2], [22, 22, 32], (3000, 3))
    r = np.hypot(p[:, 0], p[:, 1])
    clear = (np.abs(r - 20) > 0.3) & (np.abs(r - 12) > 0.3)      # the rings are polygons
    want = (r < 20) & (r > 12) & (p[:, 2] > 0) & (p[:, 2] < points[:, 2].max())
    assert np.array_equal(inside_body(p, points[tri])[clear], want[clear])
