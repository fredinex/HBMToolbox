"""Tools.tetmesh.fill: a hull in a deck, filled and written back into it."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read, read_string
from HBMToolbox.DynaParser.keywords.element import ElementSolidKeyword
from HBMToolbox.Tools.tetmesh import FillError, compute_fill, fill_hull, verify_tets

N = 3                                                       # elements per edge


def _cards(scale=10 / 3) -> tuple[str, str]:
    """``*NODE`` and ``*ELEMENT_SHELL`` cards of a cube's skin, part 1."""
    nodes: dict = {}
    quads = []

    def nid(p):
        return nodes.setdefault(p, len(nodes) + 1)
    for axis in range(3):
        for side in (0, N):
            for i in range(N):
                for j in range(N):
                    quad = []
                    for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = [u, v]
                        p.insert(axis, side)
                        quad.append(nid(tuple(p)))
                    quads.append(quad)
    node = "".join(f"{n:8d}" + "".join(f"{round(c * scale, 10):16.10f}" for c in p) + "\n"
                   for p, n in nodes.items())
    shell = "".join(f"{e + 1:8d}{1:8d}" + "".join(f"{n:8d}" for n in q) + "\n"
                    for e, q in enumerate(quads))
    return "*NODE\n" + node, "*ELEMENT_SHELL\n" + shell


_HEAD = """*SECTION_SHELL
         1         2
       1.0       1.0       1.0       1.0
*SECTION_SOLID
         2        10
*MAT_ELASTIC
         1   1.0e-9      10.0      0.45
*PART
skin
         1         1         1
*PART
organ
         2         2         1
"""


def _text(drop_last_shell=False) -> str:
    node, shell = _cards()
    if drop_last_shell:
        shell = shell[:shell.rstrip("\n").rfind("\n") + 1]
    return "*KEYWORD\n" + _HEAD + node + shell + "*END\n"


@pytest.fixture
def deck():
    return read_string(_text())


def _solid_rows(deck):
    return np.concatenate([kw.connectivity for kw in deck.keywords
                           if isinstance(kw, ElementSolidKeyword)])


def test_compute_changes_nothing_and_apply_adds_a_part(deck):
    before = deck.write_string()
    fill = compute_fill(deck, [1])
    assert deck.write_string() == before
    assert fill.ok and fill.sound, fill.text()
    report = fill.apply(deck, material=1, title="core")
    assert report.new_part and report.part == 3
    assert deck.solid_section(report.section)["elform"] == 13
    assert len(report.element_ids) == len(fill.tets)
    assert len(report.node_ids) == fill.added
    assert deck.validate().ok


def test_what_is_written_passes_the_same_check_when_read_back(deck):
    fill = compute_fill(deck, [1])
    report = fill.apply(deck, material=1)
    back = read_string(deck.write_string())
    ids = np.concatenate([fill.prepared.node_ids, report.node_ids])
    points = back.geometry.coordinates_of(ids)
    assert np.array_equal(points, fill.points)               # to the last bit
    order = np.argsort(ids)
    tets = order[np.searchsorted(ids[order], _solid_rows(back)[:, :4])]
    assert verify_tets(fill.prepared.tri_index, points, tets).ok
    assert back.geometry.solid_volumes(report.element_ids.tolist()).sum() == \
        pytest.approx(fill.prepared.volume)


def test_no_node_is_left_over():
    # the refinement takes nodes out of the mesh again; their points stay in its result
    from HBMToolbox.Tools.tetmesh.fill import _used

    points = np.arange(18.0).reshape(6, 3)
    kept, tets = _used(points, np.array([[0, 1, 2, 5]]), hull=4)
    assert kept.tolist() == points[[0, 1, 2, 3, 5]].tolist() and tets.tolist() == [[0, 1, 2, 4]]


def test_an_existing_part_takes_the_tets_and_its_formulation_is_named(deck):
    report = fill_hull(deck, [1], 2)
    assert not report.new_part and report.part == 2 and report.section is None
    assert "ELFORM 10" in report.text()


@pytest.mark.parametrize("options, why", [
    ({}, "needs a material"), ({"material": 9}, "no material 9"),
    ({"part": 1}, "not a solid part"), ({"part": 7}, "no part 7"),
    ({"part": 2, "title": "x"}, "for a new part")])
def test_a_target_that_does_not_fit_is_refused_before_meshing(deck, options, why, monkeypatch):
    from HBMToolbox.Tools.tetmesh import fill as module

    monkeypatch.setattr(module, "mesh_hull", lambda *a, **k: pytest.fail("meshed first"))
    before = deck.write_string()
    with pytest.raises(ValueError, match=why):
        fill_hull(deck, [1], **options)
    assert deck.write_string() == before


def test_an_open_hull_names_its_shells():
    deck = read_string(_text(drop_last_shell=True))
    with pytest.raises(FillError, match="open_edges") as info:
        compute_fill(deck, [1])
    assert info.value.shell_ids and info.value.node_ids
    with pytest.raises(FillError, match="no shell elements"):
        compute_fill(deck, [2])


def test_a_hull_that_moved_meanwhile_is_not_filled_with_the_old_mesh(deck):
    fill = compute_fill(deck, [1])
    deck.translate([0, 0, 1], node_ids=[1])
    before = deck.write_string()
    with pytest.raises(FillError, match="changed"):
        fill.apply(deck, material=1)
    assert deck.write_string() == before


def test_a_missed_quality_target_is_taken_only_when_said(deck):
    fill = compute_fill(deck, [1], min_dihedral=55.0, max_seconds=5)     # beyond any mesher
    assert fill.sound and not fill.ok and "NOT MET" in fill.text()
    with pytest.raises(FillError, match="did not pass"):
        fill.apply(deck, material=1)
    assert fill.apply(deck, material=1, accept_quality=True).new_part


def test_the_time_limit_holds_for_the_start_mesh_too(deck):
    before = deck.write_string()
    with pytest.raises(FillError, match="time allowed was over"):
        compute_fill(deck, [1], max_seconds=0.0)
    assert deck.write_string() == before


def test_progress_hears_every_stage_and_ends_the_run_by_raising(deck):
    heard = []
    compute_fill(deck, [1], size=4.0, progress=heard.append)
    assert list(dict.fromkeys(heard)) == ["Meshing the surface", "Filling the body",
                                          "Improving the tets", "Checking the mesh"]

    class Stop(Exception):
        pass

    def stop(text):
        if text == "Improving the tets":
            raise Stop

    before = deck.write_string()
    with pytest.raises(Stop):
        compute_fill(deck, [1], size=4.0, progress=stop)
    assert deck.write_string() == before
    heard.clear()
    compute_fill(deck, [1])                                 # nobody listens any more
    assert heard == []


def test_a_failure_half_way_puts_the_deck_back(deck, monkeypatch):
    fill = compute_fill(deck, [1], max_volume=5.0)
    assert fill.added > 0
    before, nodes = deck.write_string(), len(deck.get_nodes())

    def broken(*args, **kwargs):
        raise RuntimeError("half way")
    monkeypatch.setattr(deck, "add_element_arrays", broken)
    with pytest.raises(RuntimeError, match="half way"):
        fill.apply(deck, material=1)
    assert deck.write_string() == before
    assert len(deck.get_nodes()) == nodes and deck.part(3) is None


def _with_include(tmp_path, card: str) -> object:
    node, shell = _cards()
    (tmp_path / "main.k").write_text("*KEYWORD\n" + card + "*NODE\n" + f"{9001:8d}"
                                     + f"{500.0:16.1f}" * 3 + "\n*END\n")
    (tmp_path / "organ.k").write_text("*KEYWORD\n" + _HEAD + node + shell + "*END\n")
    return read(tmp_path / "main.k")


def test_everything_goes_into_the_hull_s_file(tmp_path):
    deck = _with_include(tmp_path, "*INCLUDE\norgan.k\n")
    report = fill_hull(deck, [1], material=1, max_volume=5.0)
    assert report.include == "organ.k" and len(report.node_ids)
    files = {kw.source_include.filename for kw in deck.keywords
             if isinstance(kw, ElementSolidKeyword)}
    assert files == {"organ.k"}
    assert deck.part(report.part).source_include.filename == "organ.k"
    main = [kw for kw in deck.filter("*NODE") if kw.source_include.filename == "main.k"]
    assert [len(kw.table) for kw in main] == [1]


def test_a_transformed_file_is_refused(tmp_path):
    deck = _with_include(tmp_path, "*DEFINE_TRANSFORMATION\n         1\nTRANSL          "
                         "10.0       0.0       0.0\n*INCLUDE_TRANSFORM\norgan.k\n\n\n\n"
                         "         1\n")
    with pytest.raises(ValueError, match="INCLUDE_TRANSFORM"):
        fill_hull(deck, [1], material=1)
    assert fill_hull(deck, [1], material=1, include="main.k").include == "main.k"


@pytest.mark.parametrize("index", [-1, 4])
def test_surface_rejects_out_of_range_indices(index):
    from HBMToolbox.Tools.tetmesh.fill import compute_body

    with pytest.raises(FillError, match="point outside"):
        compute_body(np.eye(4, 3), [[0, 1, index]], size=1)


def test_fill_detects_displaced_boundary_point(deck, monkeypatch):
    from HBMToolbox.Tools.tetmesh import fill

    mesh_hull = fill.mesh_hull

    def moved(*args, **kwargs):
        mesh = mesh_hull(*args, **kwargs)
        mesh.points = mesh.points.copy()
        mesh.points[0, 0] += 0.01
        return mesh

    monkeypatch.setattr(fill, "mesh_hull", moved)
    result = compute_fill(deck, [1])
    assert not result.sound
    assert result.check["boundary"].items["points_moved"].tolist() == [0]
