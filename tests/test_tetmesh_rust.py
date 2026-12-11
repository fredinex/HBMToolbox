"""The compiled refinement (``refine(backend=...)``) against the Python reference.

The two follow the same algorithm and acceptance rules but do not give bit-identical meshes
(the order of equal candidates and the linear-programme solver differ), so they are compared by
what they reach: both verified independently, both at the limits, and about as many tets.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.Tools.tetmesh import _clock
from HBMToolbox.Tools.tetmesh.recover import tetrahedralize
from HBMToolbox.Tools.tetmesh.refine import Tuning, _rust_module, mesh_hull, refine
from HBMToolbox.Tools.tetmesh.verify import verify_tets

from test_tetmesh_recover import L_POLY, U_POLY, prism, quad_cube, schoenhardt
from test_tetmesh_seed import ellipsoid

pytestmark = pytest.mark.skipif(_rust_module() is None,
                                reason="the compiled refinement is not built")

HULLS = {
    "cube": (quad_cube, dict(max_volume=0.03)),
    "L prism": (lambda: prism(L_POLY), dict(max_volume=0.15)),
    "U prism": (lambda: prism(U_POLY), dict(max_volume=0.2)),
    "schoenhardt": (schoenhardt, dict(max_volume=0.12)),
}


def verified(hull, res, **limits):
    return verify_tets(hull.tri_index, res.points, res.tets, constrained=True,
                       shell_ids=hull.shell_ids, min_dihedral=10.0,
                       boundary_coords=hull.points[np.unique(hull.tri_index)], **limits)


@pytest.mark.parametrize("name", list(HULLS))
def test_backends_reach_the_same_limits(name):
    make, kw = HULLS[name]
    hull = make()
    start = tetrahedralize(hull)
    py = refine(hull, start, backend="python", **kw)
    rs = refine(hull, start, backend="rust:strict", **kw)
    for res in (py, rs):
        rep = verified(hull, res, max_volume=kw["max_volume"])
        assert rep.ok, f"{name}: {rep.text()}"
        assert res.ok and res.stop_reason == "converged"
        assert np.array_equal(res.points[:len(hull.points)], hull.points)
        assert len(res.points) == len(start.points) + res.added
    assert rs.stats["backend"] == "rust" and "backend" not in py.stats
    assert rs.min_dihedral_free >= 10.0 and rs.max_volume <= kw["max_volume"]
    # about as many tets (the volume limit makes both split to the same size)
    assert 0.6 < len(rs.tets) / len(py.tets) < 1.6
    assert 0.5 < rs.added / max(py.added, 1) < 2.0 or abs(rs.added - py.added) < 8


def test_the_compiled_refinement_is_deterministic():
    hull = prism(U_POLY)
    start = tetrahedralize(hull)
    a = refine(hull, start, max_volume=0.2, backend="rust:strict")
    b = refine(hull, start, max_volume=0.2, backend="rust:strict")
    assert np.array_equal(a.points, b.points) and np.array_equal(a.tets, b.tets)
    assert {k: v for k, v in a.stats.items()} == {k: v for k, v in b.stats.items()}


def test_default_backend_is_the_compiled_one():
    hull = quad_cube()
    res = refine(hull, tetrahedralize(hull), max_volume=0.1)
    assert res.stats.get("backend") == "rust"
    res = refine(hull, tetrahedralize(hull), max_volume=0.1, backend="python")
    assert "backend" not in res.stats


def test_unsupported_choices():
    hull = quad_cube()
    start = tetrahedralize(hull)
    with pytest.raises(ValueError, match="backend"):
        refine(hull, start, backend="cuda")
    with pytest.raises(RuntimeError, match="seed"):
        refine(hull, start, max_volume=0.1, tuning=Tuning(seed=True), backend="rust:strict")
    # without strict, what the compiled one lacks is done in Python
    res = refine(hull, start, max_volume=0.1, tuning=Tuning(seed=True))
    assert "backend" not in res.stats and res.ok


def test_time_limit_and_point_budget():
    hull = quad_cube()
    start = tetrahedralize(hull)
    res = refine(hull, start, max_volume=0.001, max_seconds=0.0, backend="rust:strict")
    assert res.stop_reason == "time_limit" and not res.ok
    res = refine(hull, start, max_volume=0.001, max_points=5, backend="rust:strict")
    assert res.stop_reason == "point_budget" and res.added <= 5 + 4


def test_progress_is_heard_and_can_cancel():
    hull = prism(U_POLY)
    start = tetrahedralize(hull)
    heard = []

    class Cancelled(Exception):
        pass

    def progress(text):
        heard.append(text)
        if len(heard) > 3:
            raise Cancelled

    with _clock.reporting(progress), pytest.raises(Cancelled):
        refine(hull, start, max_volume=0.0005, backend="rust:strict")
    assert len(heard) > 3


def test_mesh_hull_runs_on_both_backends():
    hull = ellipsoid(150, (2.0, 1.5, 1.0))
    tri = hull.points[hull.tri_index]
    edge = np.mean(np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1))
    vmax = (2.0 * edge) ** 3 / 8.485
    got = {}
    for backend in ("python", "rust:strict"):
        res = mesh_hull(hull, max_volume=vmax, min_dihedral=10.0, max_seconds=120, backend=backend)
        rep = verified(hull, res, max_volume=vmax)
        assert rep.ok, rep.text()
        assert res.stop_reason == "converged"
        got[backend] = res
    assert got["rust:strict"].seconds < got["python"].seconds
    assert 0.6 < len(got["rust:strict"].tets) / len(got["python"].tets) < 1.6


def test_bad_input_is_an_error_not_a_crash():
    rs = _rust_module()
    args = dict(max_volume=None, min_dihedral=10.0, radius_edge=2.0, growth=1.3,
                max_points=None, volume_factor=2.0, split_floor=0.5, goal=11.0,
                cavity_levels=[1], rounds=1, deep_early=False, variant=0)
    pts = np.zeros((4, 3))
    with pytest.raises(ValueError, match="outside"):
        rs.refine_tets(pts, np.array([[0, 1, 2, 9]]), np.zeros((0, 3), np.int64), pts,
                       lambda: False, lambda *a: None, **args)
    nan = pts.copy()
    nan[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rs.refine_tets(nan, np.array([[0, 1, 2, 3]]), np.zeros((0, 3), np.int64), nan,
                       lambda: False, lambda *a: None, **args)


def test_a_fault_of_the_compiled_code_falls_back_to_python(monkeypatch, caplog):
    import HBMToolbox.Tools.tetmesh.refine as R

    def boom(*a, **k):
        raise type("PanicException", (BaseException,), {})("index out of bounds")

    prepared = quad_cube()
    start = tetrahedralize(prepared)
    monkeypatch.setattr(R, "_refine_rust", boom)
    res = R.refine(prepared, start)
    assert res.ok and "backend" not in res.stats
    assert "refining in Python" in caplog.text
    with pytest.raises(BaseException, match="index out of bounds"):
        R.refine(prepared, start, backend="rust:strict")
