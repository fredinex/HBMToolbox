"""The working copy against its original, as one model: moved, added, removed, cards."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import diff
from HBMToolbox.GlView import model as model_mod
from HBMToolbox.GlView import surface as surface_mod


def quads(parts: dict[int, list[tuple[float, float]]], node_base: int = 1) -> model_mod.Model:
    """One unit quad per (pid, [lower-left corners]) entry, nodes numbered from ``node_base``."""
    points, conn, pids = [], [], []
    for pid, corners in parts.items():
        for x, y in corners:
            start = len(points)
            points += [(x, y, 0), (x + 1, y, 0), (x + 1, y + 1, 0), (x, y + 1, 0)]
            conn += list(range(start, start + 4))
            pids.append(pid)
    model = model_mod.Model(name="quads")
    model.points = np.array(points, float)
    model.node_ids = np.arange(node_base, node_base + len(points), dtype=np.int64)
    model.conn = np.array(conn, np.int32)
    model.offsets = np.arange(0, len(conn) + 1, 4, dtype=np.int64)
    model.types = np.full(len(pids), model_mod.QUAD, np.uint8)
    model.cell_pid = np.array(pids, np.int32)
    model.cell_eid = np.arange(1, len(pids) + 1, dtype=np.int64)
    model.cell_family = np.full(len(pids), model_mod.SHELL, np.uint8)
    model.part_ids = sorted(parts)
    model.part_rgb = {pid: (100 + pid, 100, 100) for pid in parts}
    model.part_name = {pid: f"P{pid}" for pid in parts}
    return model


@pytest.fixture
def before():
    return quads({1: [(0, 0)], 2: [(5, 0)], 3: [(10, 0)]})


def test_an_unchanged_copy_differs_in_nothing(before):
    view = diff.compare(before, before)
    assert view.changed == [] and view.summary() == "no difference in the geometry"
    assert view.model.n_cells == before.n_cells
    assert np.isnan(view.displacement).all()


def test_a_moved_part_gets_its_displacement_and_a_ghost_of_where_it_was(before):
    after = quads({1: [(0, 0)], 2: [(5, 0)], 3: [(10, 0)]})
    after.points[4:8] += [0.0, 0.0, 3.0]                    # part 2, 3 mm up
    view = diff.compare(before, after)
    assert view.moved == [2] and view.added == [] and view.removed == []
    assert view.max_displacement == pytest.approx(3.0)
    assert view.n_after == 3 and view.model.n_cells == 4    # one ghost cell
    assert view.displacement[1] == pytest.approx(3.0)
    assert np.isnan(view.displacement[[0, 2, 3]]).all()
    ghost = view.cells_of([2], after=False)
    assert ghost.tolist() == [3]
    # The ghost stands where part 2 was, not where it is now.
    corners = view.model.conn[view.model.offsets[3]:view.model.offsets[4]]
    assert np.allclose(view.model.points[corners][:, 2], 0.0)


def test_a_small_move_under_the_tolerance_is_no_move(before):
    after = quads({1: [(0, 0)], 2: [(5, 0)], 3: [(10, 0)]})
    after.points[0] += 1e-9
    assert diff.compare(before, after, tol=1e-6).moved == []
    assert diff.compare(before, after).moved == [1]


def test_a_removed_part_is_kept_as_a_ghost_and_an_added_one_is_named(before):
    after = quads({1: [(0, 0)], 2: [(5, 0)], 4: [(20, 0)]}, node_base=1)
    after.node_ids[8:] = [101, 102, 103, 104]              # part 4's nodes are new
    view = diff.compare(before, after)
    assert view.removed == [3] and view.added == [4] and view.moved == []
    assert view.unmatched_nodes == 4
    assert view.cells_of([3], after=False).size == 1
    assert np.isnan(view.displacement).all()                # new nodes have no displacement


def test_card_changes_are_named_only_where_nothing_moved(before):
    after = quads({1: [(0, 0)], 2: [(5, 0)], 3: [(10, 0)]})
    after.points[4:8] += 1.0
    view = diff.compare(before, after, cards=[1, 2])
    assert view.cards == [1] and view.moved == [2]
    assert view.changed == [1, 2]


def test_only_what_changed_is_drawn_solid(before):
    # Part 1 two quads, one of them dragged along at a node (a stretched
    # neighbour): only that quad is marked, not the whole part.
    before = quads({1: [(0, 0), (0, 2)], 2: [(5, 0)], 3: [(10, 0)]})
    after = quads({1: [(0, 0), (0, 2)], 2: [(5, 0)], 4: [(20, 0)]})
    after.node_ids[12:] = [101, 102, 103, 104]              # 4 is new, 3 is gone
    after.points[4] += [0.0, 0.0, 1.0]                       # one node of part 1's 2nd quad
    view = diff.compare(before, after, cards=[2])
    marked = view.marked_cells()
    # after: quad 1a, 1b, 2, 4; then the original's 1a, 1b (moved part) and 3 (removed)
    assert marked.tolist() == [False, True, True, True, False, False, True]


def test_the_merged_model_has_a_surface_for_both_copies(before):
    after = quads({1: [(0, 0)], 2: [(5, 0)], 3: [(10, 0)]})
    after.points[4:8] += [0.0, 0.0, 3.0]
    view = diff.compare(before, after)
    surface = surface_mod.extract(view.model)
    # Two triangles per quad, the ghost's included: it has points of its own and
    # so does not merge with the part it is a copy of.
    assert surface.n_tris == 2 * view.model.n_cells


def test_cell_values_take_the_largest_node_value(before):
    values = np.array([0, 1, 2, 3, np.nan, np.nan, np.nan, np.nan, 5, np.nan, 1, 1], float)
    assert diff.cell_values(before, values).tolist()[0] == 3
    assert np.isnan(diff.cell_values(before, values)[1])
    assert diff.cell_values(before, values)[2] == 5
