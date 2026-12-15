//! The hexahedral mesher's smoothing (Rust port of `_Smoother.run` / `shape_surface` of
//! `Tools/gridmesh.py`, which stays the reference): `GridSurface` answers closest-point
//! questions on the body's triangles, `GridSmoother` runs sweeps and the shaping of the outer
//! quads on a mesh.

mod quality;
mod smoother;
pub(crate) mod surface;

use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use smoother::{Clock, Smoother};
use std::sync::Arc;
use surface::{Surface, V3};

fn points_of(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<V3>> {
    let v = a.as_array();
    if v.ncols() != 3 {
        return Err(PyValueError::new_err(format!("{what}: expected (n, 3)")));
    }
    Ok((0..v.nrows()).map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]]]).collect())
}

fn rows_of<const K: usize>(a: &PyReadonlyArray2<i64>, n: usize, what: &str) -> PyResult<Vec<[usize; K]>> {
    let v = a.as_array();
    if v.ncols() != K {
        return Err(PyValueError::new_err(format!("{what}: expected (m, {K})")));
    }
    if let Some(bad) = v.iter().find(|&&x| x < 0 || x as u64 >= n as u64) {
        return Err(PyValueError::new_err(format!("{what}: index {bad} outside 0..{n}")));
    }
    Ok((0..v.nrows()).map(|i| std::array::from_fn(|k| v[[i, k]] as usize)).collect())
}

fn to_array<'py>(py: Python<'py>, pts: Vec<V3>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = pts.len();
    let flat: Vec<f64> = pts.into_iter().flatten().collect();
    flat.into_pyarray(py).reshape([n, 3])
}

/// The triangles of the surface, prepared for closest-point queries.
#[pyclass(frozen)]
pub struct GridSurface {
    inner: Arc<Surface>,
}

#[pymethods]
impl GridSurface {
    #[new]
    fn new(vertices: PyReadonlyArray2<f64>, triangles: PyReadonlyArray2<i64>) -> PyResult<Self> {
        let v = points_of(&vertices, "vertices")?;
        let t: Vec<[usize; 3]> = rows_of(&triangles, v.len(), "triangles")?;
        if t.is_empty() {
            return Err(PyValueError::new_err("the surface has no triangles"));
        }
        Ok(GridSurface { inner: Arc::new(Surface::new(&v, &t)) })
    }

    /// `(feet, triangle ids, distances)` of the points.
    fn nearest<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<'py, f64>)
        -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, numpy::PyArray1<i64>>, Bound<'py, numpy::PyArray1<f64>>)> {
        let p = points_of(&points, "points")?;
        let s = self.inner.clone();
        let out: Vec<(V3, usize, f64)> = py.detach(move || surface::par_map(p.len(), |i| s.nearest(p[i])));
        let feet = to_array(py, out.iter().map(|o| o.0).collect())?;
        let ids = out.iter().map(|o| o.1 as i64).collect::<Vec<_>>().into_pyarray(py);
        let d = out.iter().map(|o| o.2).collect::<Vec<_>>().into_pyarray(py);
        Ok((feet, ids, d))
    }
}

/// A mesh prepared for smoothing; the points are handed in and out with every call.
#[pyclass(frozen)]
pub struct GridSmoother {
    inner: Smoother,
}

#[pymethods]
impl GridSmoother {
    /// `groups`: the nodes of every group (sharing no cell), flattened, with their `offsets`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        surface: &GridSurface, cells: PyReadonlyArray2<i64>, kind: PyReadonlyArray1<i64>,
        cell_h: PyReadonlyArray1<f64>, h: PyReadonlyArray1<f64>, is_surface: PyReadonlyArray1<bool>,
        anchor: PyReadonlyArray2<f64>, reach: f64, edges: PyReadonlyArray2<i64>,
        sedges: PyReadonlyArray2<i64>, groups: PyReadonlyArray1<i64>, offsets: PyReadonlyArray1<i64>,
    ) -> PyResult<Self> {
        let h: Vec<f64> = h.as_array().to_vec();
        let n = h.len();
        let cells: Vec<[usize; 8]> = rows_of(&cells, n, "cells")?;
        let kind: Vec<u8> = kind.as_array().iter().map(|&k| k as u8).collect();
        let cell_h: Vec<f64> = cell_h.as_array().to_vec();
        let is_surface: Vec<bool> = is_surface.as_array().to_vec();
        let anchor = points_of(&anchor, "anchor")?;
        if kind.len() != cells.len() || cell_h.len() != cells.len() || is_surface.len() != n
            || anchor.len() != n
        {
            return Err(PyValueError::new_err("the arrays do not fit each other"));
        }
        let edges: Vec<[usize; 2]> = rows_of(&edges, n, "edges")?;
        let sedges: Vec<[usize; 2]> = rows_of(&sedges, n, "surface edges")?;
        let flat: Vec<i64> = groups.as_array().to_vec();
        let off: Vec<i64> = offsets.as_array().to_vec();
        let mut gs = Vec::new();
        for w in off.windows(2) {
            let part = &flat[w[0] as usize..w[1] as usize];
            if part.iter().any(|&v| v < 0 || v as usize >= n) {
                return Err(PyValueError::new_err("a group has a node outside the mesh"));
            }
            gs.push(part.iter().map(|&v| v as usize).collect());
        }
        Ok(GridSmoother {
            inner: Smoother::new(surface.inner.clone(), cells, kind, cell_h, h, is_surface, anchor,
                                 reach, edges, sedges, gs),
        })
    }

    /// Sweeps of smoothing; returns `(points, smallest scaled Jacobian)`. `tick()` is called
    /// about every 0.1 s; what it raises ends the run. `seconds`: the time the run may take.
    #[pyo3(signature = (points, sweeps, laplace, seconds, tick))]
    fn run<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<'py, f64>, sweeps: i64,
                laplace: Option<i64>, seconds: Option<f64>, tick: Py<PyAny>)
        -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
        let mut pts = points_of(&points, "points")?;
        if pts.len() != self.inner.nodes() {
            return Err(PyValueError::new_err("the points do not fit the mesh"));
        }
        let s = &self.inner;
        let low = py.detach(|| {
            let mut clock = Clock::new(tick);
            s.run(&mut pts, sweeps, laplace, seconds, &mut clock)
        })?;
        Ok((to_array(py, pts)?, low))
    }

    /// Even out the outer `quads`; returns the points.
    #[pyo3(signature = (points, quads, sweeps, keep, tick))]
    fn shape<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<'py, f64>,
                  quads: PyReadonlyArray2<'py, i64>, sweeps: i64, keep: f64, tick: Py<PyAny>)
        -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut pts = points_of(&points, "points")?;
        if pts.len() != self.inner.nodes() {
            return Err(PyValueError::new_err("the points do not fit the mesh"));
        }
        let q: Vec<[usize; 4]> = rows_of(&quads, pts.len(), "quads")?;
        let s = &self.inner;
        py.detach(|| {
            let mut clock = Clock::new(tick);
            s.shape(&mut pts, &q, sweeps, keep, &mut clock)
        })?;
        to_array(py, pts)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GridSurface>()?;
    m.add_class::<GridSmoother>()
}
