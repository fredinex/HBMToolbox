"""Tools.StateCache and D3plot.read_node_coordinates: a d3plot's states read
ahead on a thread, kept, and the same numbers the memory map gives."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools import D3plot, StateCache

from test_d3plot import N_NODES, N_STATES, _write_d3plot, _write_split_d3plot


@pytest.fixture(params=["whole", "split"])
def d3(request, tmp_path):
    path = tmp_path / "d3plot"
    disp = (_write_d3plot if request.param == "whole" else _write_split_d3plot)(path)
    reader = D3plot(str(path))
    yield reader, disp
    reader.close()


def test_a_state_read_from_the_file_is_the_mapped_one(d3):
    reader, disp = d3
    for state in range(N_STATES):
        read = reader.read_node_coordinates(state)
        np.testing.assert_array_equal(read, reader.node_coordinates_at(state))
        np.testing.assert_allclose(read, disp[state])
    with pytest.raises(IndexError):
        reader.read_node_coordinates(N_STATES)


def test_the_reader_keeps_every_state_with_its_box(d3):
    reader, disp = d3
    cache = StateCache(reader)
    cache.start()
    assert cache.wait(10)
    assert cache.complete and cache.kept == N_STATES and cache.error is None
    for state in range(N_STATES):
        xyz, box = cache.get(state)
        assert xyz.dtype == np.float32 and not xyz.flags.writeable
        np.testing.assert_allclose(xyz, disp[state])
        np.testing.assert_allclose(box, [disp[state].min(0), disp[state].max(0)])


def test_only_the_rows_asked_for_are_kept(d3):
    reader, disp = d3
    rows = [4, 0]
    xyz, _box = StateCache(reader, rows=rows).get(1)
    np.testing.assert_allclose(xyz, disp[1][rows])


def test_an_offset_shifts_every_state_and_its_box(d3):
    reader, disp = d3
    shift = np.array([0.0, 50.0, -2.0])
    cache = StateCache(reader, rows=[4, 0], offset=shift)
    xyz, box = cache.get(1)
    np.testing.assert_allclose(xyz, disp[1][[4, 0]] + shift, rtol=1e-6)
    np.testing.assert_allclose(box, [xyz.min(0), xyz.max(0)])
    np.testing.assert_allclose(reader.read_node_coordinates(1), disp[1])   # the file's own
    assert StateCache(reader, offset=[0, 0, 0]).offset is None


def test_the_budget_caps_what_is_kept_but_not_what_is_answered(d3):
    reader, disp = d3
    cache = StateCache(reader, budget=N_NODES * 3 * 4)        # one state's worth
    assert cache.capacity == 1
    cache.start()
    assert cache.wait(10)
    assert cache.kept == 1
    for state in range(N_STATES):
        np.testing.assert_allclose(cache.get(state)[0], disp[state])
    assert cache.kept == 1


def test_stopping_keeps_what_was_read():
    class Slow:
        """A reader that never stops having states to give."""
        n_states = 1000
        header = type("H", (), {"n_nodes": 2, "has_disp": True})()

        def node_coordinates_at(self, state):
            return np.full((2, 3), float(state))

    cache = StateCache(Slow())
    cache.start()
    cache.stop()
    kept = cache.kept
    assert 0 <= kept <= 1000
    assert cache.get(7)[0][0, 0] == 7.0


# -- the reference frame ---------------------------------------------------- #

from HBMToolbox.Tools import ReferenceFrame  # noqa: E402


def _rotation(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def test_one_node_is_held_where_it_was_picked():
    picked = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    frame = ReferenceFrame([1], picked[[1]])
    later = picked + [10.0, -3.0, 0.5]
    shown = frame.apply(later)
    np.testing.assert_allclose(shown[1], picked[1])
    np.testing.assert_allclose(shown - shown[1], later - later[1])   # only moved
    assert frame.kind == "node"


def test_three_nodes_hold_their_frame_through_a_rigid_motion():
    rng = np.random.default_rng(3)
    picked = rng.normal(size=(12, 3))
    frame = ReferenceFrame([2, 5, 9], picked[[2, 5, 9]])
    turned = picked @ _rotation([1, 2, -1], 70).T + [5.0, -2.0, 1.0]
    np.testing.assert_allclose(frame.apply(turned), picked, atol=1e-12)
    assert frame.kind == "plane"


def test_three_nodes_fix_the_first_the_plane_and_the_first_line():
    picked = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [1, 1, 1]], float)
    frame = ReferenceFrame([0, 1, 2], picked[:3])
    later = picked.copy()
    later[1] = [1.0, 1.0, 0.5]                # node 2 left the plane, node 3 too
    later[2] = [0.0, 2.0, 2.0]
    later += 7.0
    shown = frame.apply(later)
    np.testing.assert_allclose(shown[0], picked[0], atol=1e-12)      # fixed point
    direction = shown[1] - shown[0]
    np.testing.assert_allclose(direction / np.linalg.norm(direction), [1, 0, 0], atol=1e-12)
    assert abs(shown[2, 2]) < 1e-12                                  # in the plane z = 0


def test_a_box_moved_by_the_frame_holds_the_moved_points():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(50, 3))
    frame = ReferenceFrame([0, 1, 2], points[:3] @ _rotation([0, 0, 1], 30).T)
    motion = frame.motion(points)
    box = frame.box(np.array([points.min(0), points.max(0)]), motion)
    shown = frame.apply(points)
    assert (shown >= box[0] - 1e-12).all() and (shown <= box[1] + 1e-12).all()


def test_a_reference_has_one_node_or_three_that_make_a_plane():
    with pytest.raises(ValueError, match="one node or three"):
        ReferenceFrame([0, 1], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="no plane"):
        ReferenceFrame([0, 1, 2], [[0, 0, 0], [1, 1, 1], [2, 2, 2]])


def test_three_nodes_rounded_off_a_line_are_still_on_it():
    line = np.array([[0, 1, 2], [10, 11, 12], [20, 21, 22]], np.float32)
    line[1] += np.float32(1e-5)                          # float32 noise
    with pytest.raises(ValueError, match="no plane"):
        ReferenceFrame([0, 1, 2], line)


def test_a_frame_moved_into_a_buffer_is_the_one_made_new():
    rng = np.random.default_rng(5)
    points = rng.normal(size=(40, 3)).astype(np.float32)
    for rows in ([3], [0, 7, 9]):
        frame = ReferenceFrame(rows, points[rows] @ _rotation([1, 0, 1], 25).T + 2.0)
        out = np.empty((40, 3))
        assert frame.apply(points, out=out) is out
        np.testing.assert_allclose(out, frame.apply(points))


# -- FieldCache: a quantity per element and the alive masks ----------------------------

def _eroding(tmp_path):
    from test_d3plot import _write_with_flags

    # state 0 whole; state 1 loses the second shell and the beam
    _write_with_flags(tmp_path / "d3plot", maxint=-10003,
                      flags_by_state=[[1, 1, 1, 1], [1, 1, 0, 0]])
    return D3plot(str(tmp_path / "d3plot"))


def test_the_layout_is_known_before_a_state_is_read(tmp_path):
    from HBMToolbox.Tools import FieldCache, d3plot_layout, d3plot_quantities

    from test_d3plot import SHELL_IDS, SOLID_IDS

    d3 = _eroding(tmp_path)
    layout = d3plot_layout(d3, "von_mises")
    assert list(layout) == ["shell", "solid"]
    np.testing.assert_array_equal(layout["shell"], SHELL_IDS)
    np.testing.assert_array_equal(layout["solid"], SOLID_IDS)
    assert list(d3plot_layout(d3, "thickness")) == ["shell"]  # shells only
    assert "acceleration" not in d3plot_quantities(d3)       # not written
    assert {"von_mises", "displacement", "velocity"} <= set(d3plot_quantities(d3))
    cache = FieldCache(d3, "von_mises")
    assert cache.n_values == 3 and cache.n_alive == 4       # no rows needed to say so
    assert [k for k, _ids in cache.alive_layout] == ["shell", "solid", "beam"]


def test_a_frame_is_the_quantity_and_the_alive_mask_of_a_state(tmp_path):
    from HBMToolbox.Tools import FieldCache, d3plot_field

    d3 = _eroding(tmp_path)
    cache = FieldCache(d3, "displacement")
    cache.start()
    assert cache.wait(10) and cache.complete and cache.error is None
    for state in range(N_STATES):
        frame = cache.get(state)
        assert frame.values.dtype == np.float32 and not frame.values.flags.writeable
        field = d3plot_field(d3, "displacement", state)
        want = np.concatenate([field.families[k][1] for k, _ in cache.layout])
        np.testing.assert_allclose(frame.values, want, rtol=1e-6)
        finite = want[np.isfinite(want)]
        assert (frame.low, frame.high) == (pytest.approx(finite.min()),
                                           pytest.approx(finite.max()))
    # shell, solid, beam: the second shell and the beam are gone in state 1
    np.testing.assert_array_equal(cache.get(1).alive, [True, False, True, False])
    np.testing.assert_array_equal(cache.get(0).alive, [True] * 4)
    assert np.isnan(cache.get(1).values[1])                  # a deleted element: no value


def test_alive_masks_alone_and_nothing_to_keep(tmp_path):
    from HBMToolbox.Tools import FieldCache

    cache = FieldCache(_eroding(tmp_path))                   # no quantity
    assert cache.get(1).values is None and cache.capacity == N_STATES
    np.testing.assert_array_equal(cache.get(1).alive, [True, False, True, False])
    plain = tmp_path / "plain"
    plain.mkdir()
    _write_d3plot(plain / "d3plot")
    bare = FieldCache(D3plot(str(plain / "d3plot")))        # no deletion, no quantity
    assert bare.capacity == 0 and bare.complete
    bare.start()
    assert not bare.reading


def test_the_field_budget_caps_what_is_kept_but_not_what_is_answered(tmp_path):
    from HBMToolbox.Tools import FieldCache

    d3 = _eroding(tmp_path)
    cache = FieldCache(d3, "displacement", budget=1)         # not even one state
    assert cache.capacity == 0
    cache.start()
    assert cache.kept == 0
    assert cache.get(1).alive is not None and cache.kept == 0
    one = FieldCache(d3, "displacement", budget=FieldCache(d3, "displacement").state_bytes)
    assert one.capacity == 1
    one.start()
    assert one.wait(10) and one.kept == 1


def test_the_reader_follows_the_state_on_screen(tmp_path):
    from HBMToolbox.Tools import FieldCache

    cache = FieldCache(_eroding(tmp_path), "displacement")
    cache.follow(0)
    assert cache._next_missing() == 1
    cache.get(1)
    assert cache._next_missing() == 0
    assert cache.has(1) and not cache.has(0)


def test_a_missing_quantity_has_an_empty_layout(tmp_path):
    from HBMToolbox.Tools import FieldCache

    d3 = _eroding(tmp_path)
    cache = FieldCache(d3, "acceleration")                   # IA = 0: not written
    assert cache.layout == [] and cache.n_values == 0
    assert cache.get(0).values.shape == (0,)
    assert not np.isfinite(cache.get(0).low)


def test_peak_and_cache_may_read_one_d3plot_together(tmp_path):
    from HBMToolbox.Tools import FieldCache, d3plot_peak_field

    d3 = _eroding(tmp_path)
    cache = FieldCache(d3, "von_mises")
    cache.start()
    peak = d3plot_peak_field(d3, "von_mises")
    assert cache.wait(10) and cache.error is None
    assert len(peak) == 3 and cache.complete


def _other_run(tmp_path, shift):
    from test_d3plot import _write_shifted_run

    (tmp_path / "other").mkdir()
    _write_shifted_run(tmp_path / "other" / "d3plot", shift)
    return D3plot(str(tmp_path / "other" / "d3plot"))


def test_a_cache_against_another_run_holds_the_gap_or_the_difference(tmp_path):
    from HBMToolbox.Tools import FieldCache, d3plot_field, d3plot_run_distance

    d3 = _eroding(tmp_path)
    other = _other_run(tmp_path, (3.0, 4.0, 0.0))
    gap = FieldCache(d3, against="distance", other=other)
    diff = FieldCache(d3, "displacement", against="difference", other=other)
    for cache in (gap, diff):
        cache.start()
        assert cache.wait(10) and cache.complete and cache.error is None
    for state in range(N_STATES):
        want = d3plot_run_distance(d3, state, other)
        np.testing.assert_allclose(
            gap.get(state).values,
            np.concatenate([want.families[k][1] for k, _ in gap.layout]), rtol=1e-6)
        one, two = (d3plot_field(r, "displacement", state) for r in (d3, other))
        np.testing.assert_allclose(
            diff.get(state).values,
            np.concatenate([(one.minus(two)).families[k][1] for k, _ in diff.layout]),
            rtol=1e-6)
    # deleted in state 1: the second shell, whichever way it is compared
    assert np.isnan(gap.get(1).values[1]) and np.isnan(diff.get(1).values[1])
    np.testing.assert_array_equal(gap.get(1).alive, [True, False, True, False])


def test_a_run_still_going_is_compared_again_once_it_has_the_state(tmp_path):
    from HBMToolbox.Tools import FieldCache, d3plot_run_distance

    d3 = _eroding(tmp_path)
    other = _other_run(tmp_path, (3.0, 4.0, 0.0))
    other.n_states = 1                       # the other run has written one state so far
    cache = FieldCache(d3, against="distance", other=other)
    clamped = cache.get(1).values.copy()     # state 1 against the other's state 0
    want_clamped = d3plot_run_distance(d3, 1, other, 0)
    np.testing.assert_allclose(
        clamped, np.concatenate([want_clamped.families[k][1] for k, _ in cache.layout]),
        rtol=1e-6)
    other.n_states = 2                       # it has written the next one
    want = d3plot_run_distance(d3, 1, other, 1)
    np.testing.assert_allclose(
        cache.get(1).values,
        np.concatenate([want.families[k][1] for k, _ in cache.layout]), rtol=1e-6)
    assert not np.allclose(clamped, cache.get(1).values, equal_nan=True)
    cache.stop()


def test_a_frame_read_before_the_other_run_grew_is_not_kept_after(tmp_path):
    from HBMToolbox.Tools import FieldCache, d3plot_run_distance

    d3 = _eroding(tmp_path)
    other = _other_run(tmp_path, (3.0, 4.0, 0.0))
    other.n_states = 1
    cache = FieldCache(d3, against="distance", other=other)
    cache.stop()                        # no thread of its own: this test plays it
    frame, seen = cache._read(1)        # the reader thread, against the other's state 0
    other.n_states = 2                  # the other run writes state 1 meanwhile ...
    cache.get(0)                        # ... and the window notices first
    cache._keep(1, frame, seen)         # then the thread hands its old frame in
    assert cache._frames[1] is None, "compared with a state the other run has passed"
    want = d3plot_run_distance(d3, 1, other, 1)
    np.testing.assert_allclose(
        cache.get(1).values,
        np.concatenate([want.families[k][1] for k, _ in cache.layout]), rtol=1e-6)


def test_a_cache_places_values_by_element_id_when_the_runs_differ(tmp_path):
    from HBMToolbox.Tools import FieldCache

    d3 = _eroding(tmp_path)
    other = _other_run(tmp_path, (3.0, 4.0, 0.0))
    other.element_shell_ids = np.array([3002, 9999])         # 3001 is missing there
    cache = FieldCache(d3, against="distance", other=other)
    values = cache.get(0).values
    assert cache.layout[0][0] == "shell"                       # this run's layout
    assert np.isnan(values[0]) and values[1] == pytest.approx(5.0)


def test_against_needs_a_known_kind(tmp_path):
    from HBMToolbox.Tools import FieldCache

    d3 = _eroding(tmp_path)
    with pytest.raises(ValueError):
        FieldCache(d3, "displacement", against="ratio", other=d3)
