"""Meshing a solid part anew, in place (Tools.repart)."""

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools.repart import RemeshError, compute_remesh, part_surface, remesh_part

N, H = 4, 10.0                                   # a cube of N^3 hexahedra of edge H


def _grid_id(i, j, k, n=N + 1):
    return 1 + i + n * (j + n * k)


def _text(*, neighbour=True, coat=True, node_set=None) -> str:
    """Part 1: the cube; part 2: shells on its bottom face; part 3: a layer of hexahedra on
    its top face, sharing the nodes there."""
    lines = ["*KEYWORD", "*MAT_ELASTIC", f"{1:10d}{1e-6:10.3g}{1.0:10.3g}{0.3:10.3g}",
             "*SECTION_SOLID", f"{1:10d}{1:10d}", "*SECTION_SHELL",
             f"{2:10d}{2:10d}", f"{0.5:10.3g}{0.5:10.3g}{0.5:10.3g}{0.5:10.3g}"]
    for pid, sec, title in ((1, 1, "body"), (2, 2, "coat"), (3, 1, "neighbour")):
        lines += ["*PART", title, f"{pid:10d}{sec:10d}{1:10d}"]
    lines.append("*NODE")
    for k in range(N + 2):
        for j in range(N + 1):
            for i in range(N + 1):
                lines.append(f"{_grid_id(i, j, k):8d}{i * H:16.6f}{j * H:16.6f}{k * H:16.6f}")
    lines.append("*ELEMENT_SOLID")
    eid = 1
    for k in range(N + (1 if neighbour else 0)):
        for j in range(N):
            for i in range(N):
                c = [_grid_id(i, j, k), _grid_id(i + 1, j, k), _grid_id(i + 1, j + 1, k),
                     _grid_id(i, j + 1, k)]
                c += [n + (N + 1) ** 2 for n in c]
                lines.append(f"{eid:8d}{1 if k < N else 3:8d}" + "".join(f"{n:8d}" for n in c))
                eid += 1
    if coat:
        lines.append("*ELEMENT_SHELL")
        for j in range(N):
            for i in range(N):                  # wound outward: normal -z
                c = [_grid_id(i, j, 0), _grid_id(i, j + 1, 0), _grid_id(i + 1, j + 1, 0),
                     _grid_id(i + 1, j, 0)]
                lines.append(f"{1000 + eid:8d}{2:8d}" + "".join(f"{n:8d}" for n in c))
                eid += 1
    if node_set is not None:
        lines += ["*SET_NODE_LIST", f"{7:10d}", f"{node_set:10d}"]
    lines += ["*END", ""]
    return "\n".join(lines)


def _rows(deck, pid):
    from HBMToolbox.DynaParser.keywords.element import _ElementKeyword

    out = []
    for kw in deck.keywords:
        if isinstance(kw, _ElementKeyword) and len(kw.table):
            pids = np.asarray(kw.table.column("pid"))
            out.append(np.asarray(kw.connectivity)[pids == pid])
    return np.concatenate(out) if out else np.zeros((0, 8), int)


def _nodes(deck) -> set:
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    return {int(n) for kw in deck.keywords if isinstance(kw, NodeKeyword)
            for n in kw.table.column("nid")}


def _clean(deck):
    found = deck.validate()
    return not found.dangling and not found.duplicates


CENTRE = _grid_id(2, 2, 2)                     # a node inside the cube


def test_tets_on_the_kept_surface_leave_neighbours_and_coat_alone():
    deck = read_string(_text())
    coat, neighbour = _rows(deck, 2).copy(), _rows(deck, 3).copy()
    plan = compute_remesh(deck, 1, H)
    assert plan.sound and not plan.attached and not plan.coats
    assert len(plan.shared) == 6 * N * N + 2       # the cube's surface nodes
    before = len(deck.keywords)
    report = plan.apply(deck, accept_quality=True)
    assert report.counts == {"tetrahedra": len(plan.cells)}
    tets = _rows(deck, 1)
    assert len(tets) == len(plan.cells) and (tets[:, 3] == tets[:, 7]).all()
    np.testing.assert_array_equal(_rows(deck, 2), coat)
    np.testing.assert_array_equal(_rows(deck, 3), neighbour)
    assert "ELFORM 13" in report.section            # a hexahedron section does not fit tets
    assert deck.solid_section(1)["elform"] == 1     # the old one stays
    assert _clean(deck) and len(deck.keywords) >= before
    assert CENTRE not in _nodes(deck)


def test_compute_changes_nothing():
    deck = read_string(_text())
    text = deck.write_string()
    compute_remesh(deck, 1, H, elements="tetra", surface="remesh")
    assert deck.write_string() == text


def test_a_new_surface_with_a_neighbour_on_it_is_refused_or_tied():
    deck = read_string(_text())
    plan = compute_remesh(deck, 1, H, surface="remesh")
    assert plan.attached and "part 3" in plan.attached[0]
    with pytest.raises(RemeshError, match="other elements use nodes"):
        plan.apply(deck, accept_quality=True)

    plan = compute_remesh(deck, 1, H, surface="remesh", neighbours="tie")
    assert not plan.attached and len(plan.tied["other"]) == (N + 1) ** 2
    report = plan.apply(deck, accept_quality=True)
    assert any("NODES_TO_SURFACE_OFFSET" in t for t in report.ties)
    names = [kw.name.upper() for kw in deck.keywords]
    assert "*CONTACT_TIED_NODES_TO_SURFACE_OFFSET_ID" in names
    assert "*SET_SEGMENT_TITLE" in names
    assert _clean(deck)
    top = _grid_id(2, 2, N)                          # the neighbour still has its nodes
    assert top in _nodes(deck)


def test_a_coat_on_a_new_surface_is_made_anew_and_wound_as_before():
    deck = read_string(_text(neighbour=False))
    plan = compute_remesh(deck, 1, H, surface="remesh")
    assert [c.part for c in plan.coats] == [2]
    report = plan.apply(deck, accept_quality=True)
    assert report.coats[2][0] == N * N and report.coats[2][1] > 0
    shells = _rows(deck, 2)[:, :4]
    xyz = deck.geometry.coordinates_of(shells.ravel()).reshape(-1, 4, 3)
    assert np.allclose(xyz[..., 2], 0.0, atol=1e-6)               # on the bottom face
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    assert (normal[:, 2] < 0).all()                              # outward, as they were
    area = np.linalg.norm(normal, axis=1).sum() / 2
    assert area == pytest.approx((N * H) ** 2, rel=1e-6)          # all of it, once
    assert _clean(deck)


def test_hexahedra_take_the_part_and_its_coat():
    deck = read_string(_text(neighbour=False))
    plan = compute_remesh(deck, 1, H / 2, elements="hexa")
    report = plan.apply(deck, accept_quality=True)
    assert report.counts.get("hexahedra", 0) > 0 and not report.section   # ELFORM 1 fits
    assert len(_rows(deck, 1)) == len(plan.cells) and report.coats[2][1] > 0
    assert _clean(deck)


def test_a_node_set_on_a_node_that_goes_blocks_unless_forced():
    deck = read_string(_text(node_set=CENTRE))
    plan = compute_remesh(deck, 1, H)
    assert plan.references and "SET_NODE" in plan.references[0].owner.upper()
    with pytest.raises(RemeshError, match="force=True"):
        plan.apply(deck, accept_quality=True)
    plan.apply(deck, accept_quality=True, force=True)
    assert deck.validate().dangling


def test_a_part_that_changed_meanwhile_and_a_failure_half_way(monkeypatch):
    deck = read_string(_text())
    plan = compute_remesh(deck, 1, H)
    text = deck.write_string()
    from HBMToolbox.Tools import repart

    def boom(*a, **k):
        raise RuntimeError("half way")

    monkeypatch.setattr(repart, "_drop_nodes", boom)
    with pytest.raises(RuntimeError):
        plan.apply(deck, accept_quality=True)
    assert deck.write_string() == text
    monkeypatch.undo()

    remesh_part(deck, 1, H, accept_quality=True)
    with pytest.raises(RemeshError, match="changed"):
        plan.apply(deck, accept_quality=True)


@pytest.mark.parametrize("options, why", [
    ({"elements": "hexa", "surface": "keep"}, "triangulated"),
    ({"elements": "quad"}, "tetra"),
    ({"neighbours": "drop"}, "refuse"),
])
def test_options_that_do_not_fit(options, why):
    with pytest.raises(ValueError, match=why):
        compute_remesh(read_string(_text()), 1, H, **options)


def test_only_solid_parts():
    deck = read_string(_text())
    with pytest.raises(RemeshError, match="only solids"):
        compute_remesh(deck, 2, H)
    with pytest.raises(RemeshError, match="no part 9"):
        compute_remesh(deck, 9, H)


def test_new_ids_from_a_start_for_the_part_and_its_coat():
    deck = read_string(_text(neighbour=False))
    report = remesh_part(deck, 1, H, surface="remesh", accept_quality=True,
                         ids_from={"node": 12_000_000, "element": 13_000_000})
    solids, coat = _rows(deck, 1), _rows(deck, 2)
    assert report.added_nodes and (np.unique(solids) >= 12_000_000).all()
    assert (np.unique(coat[:, :4]) >= 12_000_000).all()
    eids = _ids(deck, 1) + _ids(deck, 2)
    assert min(eids) >= 13_000_000 and len(set(eids)) == len(eids)
    assert _clean(deck)


def _ids(deck, pid) -> list:
    from HBMToolbox.DynaParser.keywords.element import _ElementKeyword

    return [int(i) for kw in deck.keywords if isinstance(kw, _ElementKeyword) and len(kw.table)
            for i, p in zip(kw.ids, kw.table.column("pid"), strict=True) if p == pid]


def test_hexahedra_carry_their_quality_say_what_is_done_and_know_a_changed_part():
    deck = read_string(_text(neighbour=False))
    heard = []
    plan = compute_remesh(deck, 1, H / 2, elements="hexa", progress=heard.append)
    assert heard and any("Smoothing" in h for h in heard)
    sj = plan.scaled_jacobians()
    assert sj.shape == (len(plan.cells),) and plan.min_jacobian == pytest.approx(sj.min())
    assert not plan.stale(deck)
    remesh_part(deck, 1, H, accept_quality=True)
    assert plan.stale(deck)
    tets = compute_remesh(read_string(_text(neighbour=False)), 1, H)
    assert tets.scaled_jacobians() is None and tets.min_jacobian is None


def test_progress_that_raises_ends_the_meshing():
    class Stop(Exception):
        pass

    def stop(_text):
        raise Stop

    with pytest.raises(Stop):
        compute_remesh(read_string(_text()), 1, H / 2, elements="hexa", progress=stop)


def test_the_part_surface_is_the_closed_hull_of_its_solids():
    deck = read_string(_text())
    points, tri = part_surface(deck, 1)
    assert len(tri) == 6 * N * N * 2
    a, b, c = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    assert volume == pytest.approx((N * H) ** 3)
    with pytest.raises(RemeshError):
        part_surface(deck, 2)                     # shells only


def _cap_faces(k):
    return [(_grid_id(i, j, k), _grid_id(i, j + 1, k), _grid_id(i + 1, j + 1, k),
             _grid_id(i + 1, j, k)) for j in range(N) for i in range(N)]


def test_sweep_solid_faces_rebuilds_coat_and_ties_neighbour():
    deck = read_string(_text())
    before = deck.write_string()
    neighbour = _rows(deck, 3).copy()
    caps = (_cap_faces(0), _cap_faces(N)[::-1])
    plan = compute_remesh(deck, 1, H / 2, elements="hexa", sweep_faces=caps, neighbours="tie")
    assert deck.write_string() == before
    assert plan.grid.report.sweep_layers == 2 * N
    assert plan.sound and plan.ok, plan.text()
    assert plan.counts["hexahedra"] == len(plan.cells)
    report = plan.apply(deck)
    assert report.coats[2][1] > 0
    assert any("NODES_TO_SURFACE_OFFSET" in tie for tie in report.ties)
    np.testing.assert_array_equal(_rows(deck, 3), neighbour)
    assert deck.part(1)["mid"] == 1 and deck.part(1).title.strip() == "body"
    assert len(_rows(deck, 1)) == len(plan.cells)
    assert _clean(read_string(deck.write_string()))


def test_sweep_tetrahedral_part_by_triangular_faces():
    from HBMToolbox.DynaParser import Deck

    # Six tets sharing the diagonal from corner 0 to 7, with sparse deck node IDs.
    deck = Deck()
    deck.add_material_elastic(1)
    deck.add_solid_section(1).elform = 13
    deck.add_part(1, "tet block", secid=1, mid=1)
    ids = np.arange(8) * 13 + 7
    deck.add_nodes({int(ids[i]): [i & 1, (i >> 1) & 1, i >> 2] for i in range(8)})
    ring = [1, 3, 2, 6, 4, 5, 1]
    tets = [[0, a, b, 7, 7, 7, 7, 7] for a, b in zip(ring[:-1], ring[1:], strict=True)]
    deck.add_element_arrays("solid", np.arange(1, 7), np.ones(6, int), ids[tets])
    caps = (ids[[[0, 3, 1], [0, 2, 3]]], ids[[[4, 5, 7], [4, 7, 6]]])
    plan = compute_remesh(deck, 1, 0.2, elements="hexa", sweep_faces=caps)
    assert plan.ok and plan.grid.report.sweep_layers == 5
    assert plan.counts["hexahedra"] == len(plan.cells)
    plan.apply(deck)
    assert _clean(deck)


def test_invalid_solid_sweep_faces_leave_the_part_intact():
    deck = read_string(_text(neighbour=False, coat=False))
    before = deck.write_string()
    for ends in [(_cap_faces(1), _cap_faces(N)), (_cap_faces(0), _cap_faces(0)),
                 ([(3, 4, 5000)], _cap_faces(N)), ([], _cap_faces(N))]:
        with pytest.raises(RemeshError):
            compute_remesh(deck, 1, H, elements="hexa", sweep_faces=ends)
    assert deck.write_string() == before


def test_a_solid_part_meshed_anew_by_regions():
    deck = read_string(_text(neighbour=False))
    cuts = [((20.0, 20.0, 20.0), (0.0, 0.0, 1.0))]                 # the cube's middle
    plan = compute_remesh(deck, 1, H / 2, elements="hexa", cuts=cuts)
    assert plan.ok, plan.text()
    assert plan.grid.report.regions == 2
    plan.apply(deck, accept_quality=True)
    assert len(_rows(deck, 1)) == len(plan.cells) and _clean(deck)
