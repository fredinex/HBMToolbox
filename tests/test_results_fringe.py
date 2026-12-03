"""Results.fringe: what RunFringe does for a viewer -- a part of the cells,
a run compared to another, the run distance, ready(), and the units."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Results.fringe import (
    RUN_DISTANCE,
    FringeSettings,
    RunFringe,
    dimension_unit,
    quantity_info,
    unit_text,
)
from HBMToolbox.Results.store import build_geometry
from HBMToolbox.Tools import D3plot

from test_d3plot import _write_d3plot


@pytest.fixture
def run(tmp_path):
    _write_d3plot(tmp_path / "d3plot")
    with D3plot(str(tmp_path / "d3plot")) as d3:
        geometry = build_geometry("R1", d3)
        try:
            yield d3, geometry.model, str(tmp_path / "d3plot")
        finally:
            geometry.states.stop()


def test_cells_limit_the_maps_to_a_range(run):
    d3, model, _path = run
    whole = RunFringe(d3, model, quantity="von_mises")
    part = RunFringe(d3, model, cells=(0, 1), quantity="von_mises")
    try:
        assert whole.value_map[0].size > 1
        assert part.value_map[0].tolist() == [0]
        values = part.values(part.frame(1))
        assert np.isfinite(values[0]) and np.isnan(values[1:]).all()
    finally:
        whole.close()
        part.close()


def test_the_same_run_against_itself_differs_by_nothing(run):
    d3, model, path = run
    with D3plot(path) as other:
        fringe = RunFringe(d3, model)
        try:
            assert fringe.set_quantity("von_mises", against=other)
            assert fringe.against is other
            values = fringe.values(fringe.frame(1))
            assert np.nanmax(np.abs(values)) == pytest.approx(0.0, abs=1e-9)
            assert fringe.set_quantity(RUN_DISTANCE, against=other)
            assert np.nanmax(fringe.values(fringe.frame(1))) == pytest.approx(0.0, abs=1e-9)
        finally:
            fringe.close()


def test_a_run_distance_wants_another_run(run):
    d3, model, _path = run
    fringe = RunFringe(d3, model)
    try:
        assert fringe.drawn(RUN_DISTANCE) is None
        assert not fringe.set_quantity(RUN_DISTANCE) and fringe.quantity is None
        assert fringe.drawn("no_such_thing") is None
        assert fringe.drawn("von_mises") == "von_mises"
    finally:
        fringe.close()


def test_ready_and_values_into(run):
    d3, model, _path = run
    fringe = RunFringe(d3, model, quantity="von_mises")
    try:
        frame = fringe.frame(fringe.n_states + 5)          # past the last: the last
        assert fringe.own(fringe.n_states + 5) == fringe.n_states - 1
        fringe.frame(0)
        assert fringe.ready(0)                             # read: at hand
        out = np.full(model.n_cells, -1.0)
        fringe.values_into(out, frame, scale=2.0)
        cells, _rows = fringe.value_map
        assert np.allclose(out[cells], 2.0 * fringe.values(frame)[cells])
        untouched = np.setdiff1d(np.arange(model.n_cells), cells)
        assert (out[untouched] == -1.0).all()
    finally:
        fringe.close()


def test_units_of_dimensions_and_quantities():
    assert dimension_unit("stress", "t-mm-s") == "MPa"
    assert dimension_unit("energy", "t-mm-s") == "mJ"
    assert dimension_unit("stress", None) == "stress"
    assert dimension_unit("stress", "no such system") == "stress"
    assert dimension_unit("", "kg-mm-ms") == ""
    assert unit_text(RUN_DISTANCE, "kg-m-s") == "m"
    assert quantity_info(RUN_DISTANCE)[1] == "length"
    assert FringeSettings().against is None
