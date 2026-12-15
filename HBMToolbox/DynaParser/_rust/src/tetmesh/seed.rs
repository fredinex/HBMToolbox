//! The two questions the seed lattices ask of the hull (`Tools/tetmesh/_refine_seed.py`, which
//! stays the reference): is a point inside the closed surface, and how far is it from the skin.
//! Both run on the bounding-volume hierarchy the hexahedral mesher uses for its closest-point
//! queries.

use crate::gridmesh::surface::{par_map, Surface, V3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The surface of the `(m, 3, 3)` corner array, flattened to `(m * 3, 3)` by the caller.
fn surface_of(tri: &PyReadonlyArray2<f64>) -> PyResult<Surface> {
    let v = tri.as_array();
    if v.ncols() != 3 || v.nrows() % 3 != 0 {
        return Err(PyValueError::new_err("triangle corners: expected (m * 3, 3)"));
    }
    let verts: Vec<V3> = (0..v.nrows()).map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]]]).collect();
    let tris: Vec<[usize; 3]> = (0..v.nrows() / 3).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    Ok(Surface::new(&verts, &tris))
}

fn rows(points: &PyReadonlyArray2<f64>) -> PyResult<Vec<V3>> {
    let v = points.as_array();
    if v.ncols() != 3 {
        return Err(PyValueError::new_err("points: expected (n, 3)"));
    }
    Ok((0..v.nrows()).map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]]]).collect())
}

/// Is each point inside the closed surface: the parity of the crossings of a ray in a fixed,
/// skew direction. `tri` is the corners of the triangles, `(m * 3, 3)`.
#[pyfunction]
pub fn seed_inside<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>, tri: PyReadonlyArray2<'py, f64>,
                        direction: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let p = rows(&points)?;
    let d = direction.as_array();
    if d.len() != 3 {
        return Err(PyValueError::new_err("direction: expected 3 values"));
    }
    let d = [d[0], d[1], d[2]];
    let s = surface_of(&tri)?;
    let out = py.detach(|| par_map(p.len(), |i| s.ray_crossings(p[i], d) % 2 == 1));
    Ok(out.into_pyarray(py))
}

/// Distance of each point to the nearest triangle where that is below `reach`, else infinity.
#[pyfunction]
pub fn seed_distance<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>, tri: PyReadonlyArray2<'py, f64>,
                          reach: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p = rows(&points)?;
    let s = surface_of(&tri)?;
    let out = py.detach(|| {
        par_map(p.len(), |i| {
            let d = s.nearest(p[i]).2;
            if d < reach { d } else { f64::INFINITY }
        })
    });
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(seed_inside, m)?)?;
    m.add_function(wrap_pyfunction!(seed_distance, m)?)
}
