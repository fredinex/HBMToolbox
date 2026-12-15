//! The tetrahedral mesher's refinement phase (stage 1 of the Rust port).
//!
//! The Python modules `refine.py`, `_refine_*.py` and `_quality.py` are the reference; this tree
//! follows them function by function. Entry point: [`refine_tets`].

mod cavity;
mod delaunay;
mod improve;
mod lp;
mod mesh;
mod predicates;
mod quality;
mod recover;
mod recover_geom;
mod refiner;
mod remesh;
mod seed;
mod sizing;

use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use refiner::{Params, Refiner};

/// The rows of an `(n, 3)` array of finite coordinates.
fn points_of(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let v = a.as_array();
    if v.ncols() != 3 {
        return Err(PyValueError::new_err(format!("{what}: expected (n, 3), got {} columns", v.ncols())));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!("{what}: not every coordinate is finite")));
    }
    Ok((0..v.nrows()).map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]]]).collect())
}

/// The rows of an `(m, K)` index array, each index in `0..n`.
fn rows_of<const K: usize>(a: &PyReadonlyArray2<i64>, n: usize, what: &str) -> PyResult<Vec<[usize; K]>> {
    let v = a.as_array();
    if v.ncols() != K {
        return Err(PyValueError::new_err(format!("{what}: expected (m, {K}), got {} columns", v.ncols())));
    }
    if let Some(bad) = v.iter().find(|&&x| x < 0 || x as u64 >= n as u64) {
        return Err(PyValueError::new_err(format!("{what}: index {bad} outside 0..{n}")));
    }
    Ok((0..v.nrows()).map(|i| std::array::from_fn(|k| v[[i, k]] as usize)).collect())
}

/// Refine a tet mesh. Returns `(points, tets, stats, stop)`; `stop` is `None`, `"time_limit"`
/// or `"point_budget"`. `tick()` is called about every 0.1 s and returns true when the time is
/// up (it may raise to cancel); `constrain(points, tets, table)` answers, for the tets below the
/// angle limit, which of them the hull forces.
#[pyfunction]
#[pyo3(signature = (points, tets, tri, hull_points, tick, constrain, *, max_volume, min_dihedral,
    radius_edge, growth, max_points, volume_factor, split_floor, goal, cavity_levels, rounds,
    deep_early, variant))]
#[allow(clippy::too_many_arguments)]
pub fn refine_tets<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    tri: PyReadonlyArray2<'py, i64>,
    hull_points: PyReadonlyArray2<'py, f64>,
    tick: Py<PyAny>,
    constrain: Py<PyAny>,
    max_volume: Option<f64>,
    min_dihedral: f64,
    radius_edge: f64,
    growth: f64,
    max_points: Option<i64>,
    volume_factor: f64,
    split_floor: f64,
    goal: f64,
    cavity_levels: Vec<usize>,
    rounds: usize,
    deep_early: bool,
    variant: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyDict>, Option<String>)> {
    let pts = points_of(&points, "points")?;
    let hull = points_of(&hull_points, "hull points")?;
    if hull.len() > pts.len() {
        return Err(PyValueError::new_err("more hull points than points"));
    }
    let tt: Vec<[usize; 4]> = rows_of(&tets, pts.len(), "tets")?;
    let tr: Vec<[usize; 3]> = rows_of(&tri, hull.len(), "hull triangles")?;
    let params = Params {
        max_volume,
        limit: min_dihedral,
        rho_max: radius_edge,
        max_points,
        volume_factor,
        split_floor,
        goal,
        cavity_levels,
        rounds,
        deep_early,
        variant,
    };
    let out = py.detach(move || -> PyResult<Refiner> {
        let mut r = Refiner::new(pts, &tt, &tr, &hull, params, growth, tick, constrain);
        r.run()?;
        Ok(r)
    })?;
    let n = out.mesh.pl.len();
    let flat: Vec<f64> = out.mesh.pl.iter().flat_map(|p| p.iter().cloned()).collect();
    let ids = out.mesh.alive_ids();
    let tflat: Vec<i64> = ids.iter().flat_map(|&t| out.mesh.tets[t].iter().map(|&v| v as i64)).collect();
    let stats = PyDict::new(py);
    let mut keys: Vec<_> = out.stats.iter().collect();
    keys.sort();
    for (k, v) in keys {
        stats.set_item(*k, *v)?;
    }
    Ok((
        flat.into_pyarray(py).reshape([n, 3])?,
        tflat.into_pyarray(py).reshape([ids.len(), 4])?,
        stats,
        out.stop.map(|s| s.to_string()),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(refine_tets, m)?)?;
    m.add_function(wrap_pyfunction!(recover::recover_tets, m)?)?;
    seed::register(m)?;
    remesh::register(m)
}
