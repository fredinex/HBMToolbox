"""Time histories out of a d3plot (HBMToolbox.Tools.d3plot_history).

The synthetic d3plots of tests/test_d3plot.py: two states, five nodes, one
solid, one beam, two shells. A history must agree with the per-state reads it
is the transpose of, on a single file and on a split family alike.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools import D3plot, D3plotError, d3plot_field
from HBMToolbox.Tools.d3plot_history import (
    History,
    distance_history,
    element_history,
    node_history,
)

from test_d3plot import (
    N_STATES,
    NODE_IDS,
    SHELL_IDS,
    SOLID_IDS,
    _write_d3plot,
    _write_split_d3plot,
    _write_with_flags,
)


@pytest.fixture(params=["single", "split"])
def d3(request, tmp_path):
    path = tmp_path / "d3plot"
    (_write_d3plot if request.param == "single" else _write_split_d3plot)(path)
    return D3plot(str(path))


def test_an_element_history_is_the_fringe_of_every_state(d3):
    for kind, ids in (("shell", SHELL_IDS), ("solid", SOLID_IDS)):
        for layer in ("max", "bottom"):
            h = element_history(d3, "von_mises", kind, ids, layer=layer)
            want = [d3plot_field(d3, "von_mises", s, layer=layer).families[kind][1]
                    for s in range(N_STATES)]
            np.testing.assert_allclose(h.values, want)
            np.testing.assert_array_equal(h.ids, ids)
    h = element_history(d3, "effective_plastic_strain", "shell", SHELL_IDS[1:])
    assert h.values.shape == (N_STATES, 1) and h.kind == "shell"


def test_a_node_history_reads_only_its_nodes(d3):
    vx = node_history(d3, "velocity", NODE_IDS[1:3], component="x")
    np.testing.assert_allclose(vx.values, d3.velocity[:, 1:3, 0])
    disp = node_history(d3, "displacement", NODE_IDS)
    want = [np.linalg.norm(d3.node_coordinates_at(s) - d3.node_coordinates, axis=1)
            for s in range(N_STATES)]
    np.testing.assert_allclose(disp.values, want)
    np.testing.assert_allclose(disp.times, d3.times)
    assert node_history(d3, "acceleration", NODE_IDS[:1]).values.max() == 0.0   # not written


def test_a_distance_and_the_energies(d3):
    h = distance_history(d3, NODE_IDS[0], NODE_IDS[2])
    want = [np.linalg.norm(d3.node_coordinates_at(s)[0] - d3.node_coordinates_at(s)[2])
            for s in range(N_STATES)]
    np.testing.assert_allclose(h.values[:, 0], want)
    assert h.labels == [f"nodes {NODE_IDS[0]}-{NODE_IDS[2]}"]
    energies = d3.global_history()
    # the fixture's global variables are 0, 1, 2 ... plus 100 per state
    np.testing.assert_allclose(energies["kinetic_energy"], [100 * s for s in range(N_STATES)])
    np.testing.assert_allclose(energies["total_energy"], [2 + 100 * s for s in range(N_STATES)])


def test_a_deleted_element_has_no_value_from_its_state_on(tmp_path):
    _write_with_flags(tmp_path / "d3plot", maxint=-10003,
                      flags_by_state=[[1, 1, 1, 1], [1, 1, 0, 0]])
    d3 = D3plot(str(tmp_path / "d3plot"))
    h = element_history(d3, "von_mises", "shell", SHELL_IDS)
    assert np.isfinite(h.values[:, 0]).all()
    assert np.isfinite(h.values[0, 1]) and np.isnan(h.values[1, 1])
    assert np.isfinite(h.peak()[1][1])


def test_peak_and_csv(tmp_path):
    h = History("x", "length", [0.0, 1.0, 2.0], [7, 8], [[1, 5], [3, np.nan], [2, 4]])
    assert h.peak() == [(1.0, 3.0), (0.0, 5.0)]
    path = h.to_csv(tmp_path / "h.csv")
    lines = path.read_text().splitlines()
    assert lines[0] == "time,node 7 x [length],node 8 x [length]"
    assert lines[1] == "0,1,5" and len(lines) == 4


def test_what_is_not_there(d3):
    with pytest.raises(KeyError):
        node_history(d3, "velocity", [999])
    with pytest.raises(KeyError):
        element_history(d3, "von_mises", "shell", [999])
    with pytest.raises(ValueError):
        element_history(d3, "displacement", "shell", SHELL_IDS)
    with pytest.raises(D3plotError):                 # solids carry no thickness
        element_history(d3, "thickness", "solid", SOLID_IDS)


@pytest.mark.parametrize("maxint,flags", [
    (-10003, [[1, 1, 1, 1], [1, 1, 0, 0]]),            # MDLOPT = 2, per element
    (-3, [[1] * 5, [1, 1, 1, 1, 0]]),                  # MDLOPT = 1, per node
])
def test_the_flags_of_some_elements_are_those_of_the_table(tmp_path, maxint, flags):
    _write_with_flags(tmp_path / "d3plot", maxint=maxint, flags_by_state=flags)
    d3 = D3plot(str(tmp_path / "d3plot"))
    for kind in ("shell", "solid", "beam"):
        full = d3.element_alive(kind)
        rows = np.arange(full.shape[1])[::-1]
        np.testing.assert_array_equal(d3.element_alive(kind, rows=rows), full[:, rows])
        np.testing.assert_array_equal(d3.element_alive(kind, 1, rows=rows), full[1, rows])


def test_no_displacement_written_is_no_displacement(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    d3.header.has_disp = False                  # as a d3plot written with IU = 0
    h = node_history(d3, "displacement", NODE_IDS)
    assert not h.values.any()


def test_the_parts_energies_follow_the_model_ones(tmp_path, monkeypatch):
    import test_d3plot as fixture

    # 6 model values, then per part (3 parts): IE, KE, 3 x velocity, mass, HG
    monkeypatch.setattr(fixture, "NGLBV", 6 + 7 * fixture.N_PARTS)
    fixture._write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    parts = d3.part_history()
    # the fixture's global variables are 0, 1, 2 ... plus 100 per state
    np.testing.assert_allclose(parts["internal_energy"][1], [106, 107, 108])
    np.testing.assert_allclose(parts["kinetic_energy"][0], [9, 10, 11])
    np.testing.assert_allclose(parts["velocity"][0, 0], [12, 13, 14])
    np.testing.assert_allclose(parts["mass"][0], [21, 22, 23])
    np.testing.assert_allclose(parts["hourglass_energy"][0], [24, 25, 26])
    np.testing.assert_allclose(d3.global_history(hourglass=True)["hourglass_energy"], [75, 375])


def test_no_part_block_no_part_energies(d3):
    assert d3.part_history() == {}
    assert "hourglass_energy" not in d3.global_history(hourglass=True)


def test_the_parts_blocks_are_read_under_one_lock(tmp_path, monkeypatch):
    import threading

    import test_d3plot as fixture

    monkeypatch.setattr(fixture, "NGLBV", 6 + 7 * fixture.N_PARTS)
    fixture._write_d3plot(tmp_path / "d3plot")
    d3 = D3plot(str(tmp_path / "d3plot"))
    held, real = [], d3._state_gather
    lock = d3._runs_lock

    def gather(cols):
        # a refresh() on another thread would have to wait for the lock here
        def try_it():
            got = lock.acquire(blocking=False)
            held.append(not got)
            if got:
                lock.release()

        other = threading.Thread(target=try_it)
        other.start()
        other.join()
        return real(cols)

    monkeypatch.setattr(d3, "_state_gather", gather)
    d3.part_history()
    assert held and all(held)
