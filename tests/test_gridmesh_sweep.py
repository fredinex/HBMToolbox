"""The guided all-hex sweep, from a triangle hull and from shell elements in a deck."""

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck
from HBMToolbox.Tools import gridmesh as gm


def bent_tube(angle=np.pi / 2, n=32, stations=19):
    """Triangulated elbow with a varying elliptical section and two planar disk caps."""
    phi = np.arange(n) * (2 * np.pi / n)
    points, faces = [], []
    for row, theta in enumerate(np.linspace(0, angle, stations)):
        radius = 3 + np.sin(theta)
        radial = 12 + radius * np.cos(phi)
        points.extend(np.column_stack([radial * np.cos(theta), radial * np.sin(theta),
                                       0.85 * radius * np.sin(phi)]))
        if row:
            for j in range(n):
                a, b = (row - 1) * n + j, (row - 1) * n + (j + 1) % n
                faces.extend([(a, a + n, b + n), (a, b + n, b)])
    caps = []
    for station, theta in ((0, 0), (stations - 1, angle)):
        centre = len(points)
        points.append([12 * np.cos(theta), 12 * np.sin(theta), 0])
        caps.append(np.arange(len(faces), len(faces) + n))
        for j in range(n):
            a, b = station * n + j, station * n + (j + 1) % n
            faces.append((centre, b, a) if station else (centre, a, b))
    return np.array(points), np.array(faces), caps


@pytest.mark.parametrize("reverse", [False, True])
def test_sweep_follows_bent_tapered_hull(reverse):
    points, triangles, ends = bent_tube()
    if reverse:
        # Imported shells can have arbitrary row order and global winding.
        order = np.random.default_rng(42).permutation(len(triangles))
        triangles = triangles[order, ::-1]
        ends = [np.flatnonzero(np.isin(order, cap)) for cap in ends[::-1]]
        points += [1e6, -2e6, 3e6]
    result = gm.compute_body(points, triangles, 0.9, sweep_ends=ends)
    report = result.report
    assert result.ok, report.text()
    assert report.hexahedra == report.cells and report.negative_cells == 0
    assert report.min_jacobian > gm.TARGET_JACOBIAN
    assert report.sweep_layers >= 12
    assert abs(report.volume_error) < 0.05
    assert result.mesh.check().pieces == 1
    assert 'sweep layers' in report.text()
    assert result.scaled_jacobians().min() == pytest.approx(report.min_jacobian)


def test_sweep_uses_shell_ids_including_split_quads_and_writes_only_on_apply():
    from HBMToolbox.Tools import blockmesh as bm

    block = bm.extrude(bm.grid(np.arange(5), np.arange(5)), 10, 5)
    quad = block.skin()
    ids = np.arange(len(quad)) * 5 + 41
    deck = Deck()
    deck.add_material_elastic(1)
    deck.add_shell_section(2)
    deck.add_part(4, "skin", secid=2, mid=1)
    deck.add_nodes(dict(enumerate(block.points, start=101)))
    deck.add_element_arrays("shell", ids, np.full(len(quad), 4), quad + 101)
    z = block.points[quad, 2]
    caps = [ids[(z == h).all(axis=1)] for h in (0, 10)]
    before = deck.write_string()
    result = gm.compute_fill(deck, [4], 0.65, sweep_ends=caps)
    assert deck.write_string() == before
    assert result.ok, result.text()
    with pytest.raises(gm.GridMeshError, match="does not belong"):
        gm.compute_fill(deck, [4], 0.65, sweep_ends=(caps[0], [1000000]))
    assert deck.write_string() == before
    inserted = result.apply(deck, material=1)
    assert len(inserted.element_ids) == result.report.cells
    assert deck.validate().ok


def test_sweep_rejects_bad_end_selections_and_cancels():
    points, triangles, ends = bent_tube()
    for caps in ((ends[0], []), (ends[0], ends[0]), ([-1], ends[1]),
                 ([len(triangles)], ends[1]), ([0.5], ends[1])):
        with pytest.raises(gm.GridMeshError):
            gm.compute_body(points, triangles, 1, sweep_ends=caps)

    class Stop(Exception):
        pass

    def stop(text):
        if "swept hexahedra" in text:
            raise Stop()

    with pytest.raises(Stop):
        gm.compute_body(points, triangles, 1, sweep_ends=ends, progress=stop)


def test_sweep_rejects_nonplanar_cap():
    points, triangles, ends = bent_tube()
    centre = triangles[ends[0][0], 0]
    points[centre, 1] = -0.5
    with pytest.raises(gm.GridMeshError, match="start cap must be planar"):
        gm.compute_body(points, triangles, 1, sweep_ends=ends)


def test_sweep_rejects_disconnected_cap():
    points, triangles, ends = bent_tube()
    start = np.r_[ends[0], 128]
    with pytest.raises(gm.GridMeshError, match="start cap must be a connected disk"):
        gm.compute_body(points, triangles, 1, sweep_ends=(start, ends[1]))


def tube(radius, length=40.0, n=48, stations=41, slant=0.0):
    """A straight tube along z with radius ``radius(s)`` for s in [0, 1] and flat caps;
    the end cap leans by ``slant`` (radians) about the y axis."""
    phi = np.arange(n) * (2 * np.pi / n)
    points, faces = [], []
    for row, s in enumerate(np.linspace(0, 1, stations)):
        r = radius(s)
        x, y = r * np.cos(phi), r * np.sin(phi)
        points.extend(np.column_stack([x, y, s * (length + np.tan(slant) * x)]))
        if row:
            for j in range(n):
                a, b = (row - 1) * n + j, (row - 1) * n + (j + 1) % n
                faces.extend([(a, b, b + n), (a, b + n, a + n)])
    caps = []
    for station in (0, stations - 1):
        ring = np.arange(station * n, (station + 1) * n)
        centre = len(points)
        points.append(np.mean([points[i] for i in ring], axis=0))
        caps.append(np.arange(len(faces), len(faces) + n))
        for j in range(n):
            a, b = ring[j], ring[(j + 1) % n]
            faces.append((centre, a, b) if station else (centre, b, a))
    return np.array(points), np.array(faces), caps


def edge_lengths(mesh):
    c = mesh.points[mesh.cells]
    e = c[:, [1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7]] - c[:, [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]]
    return np.linalg.norm(e, axis=2)


def test_sweep_resolves_the_outline_and_ring_at_the_size():
    points, triangles, ends = tube(lambda s: 10.0)
    result = gm.compute_body(points, triangles, 2.0, sweep_ends=ends)
    assert result.ok, result.text()
    lengths = edge_lengths(result.mesh)
    # round the outline about the size (2 pi 10 / 2 = 31 edges), not twice it
    assert np.median(lengths) == pytest.approx(2.0, rel=0.25)
    assert lengths.max() < 2.0 * 1.5
    assert result.report.min_jacobian > 0.6


def test_sweep_spaces_the_layers_by_the_section_at_a_thin_end():
    points, triangles, ends = tube(lambda s: 1.5 + 8.5 * s, length=60.0)
    result = gm.compute_body(points, triangles, 2.0, sweep_ends=ends)
    assert result.ok, result.text()
    lengths = edge_lengths(result.mesh)
    aspect = lengths.max(axis=1) / lengths.min(axis=1)
    assert np.quantile(aspect, 0.95) < 4.0
    assert result.report.sweep_layers > 60 / 2.0 + 5      # closer at the thin end


def test_sweep_meets_a_cap_at_a_slant():
    points, triangles, ends = tube(lambda s: 8.0, slant=np.radians(20))
    result = gm.compute_body(points, triangles, 1.5, sweep_ends=ends)
    assert result.ok, result.text()
    assert result.report.negative_cells == 0
