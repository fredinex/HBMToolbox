//! Dihedral angles of tets; same formulas as `_quality.py`.

use super::predicates::P3;

/// Faces as local node triples, wound outward for a positive tet.
pub const FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
pub const FACE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
/// The edge (two local nodes) at which the faces of each column of the table meet.
pub const PAIR_EDGE: [(usize, usize); 6] = [(0, 1), (1, 2), (0, 2), (1, 3), (0, 3), (2, 3)];

const DEG: f64 = 180.0 / std::f64::consts::PI;

/// The six dihedral cosines (columns of `FACE_PAIRS`); a zero-area face gives 1 (angle 0).
pub fn cosines(p: &[P3; 4]) -> [f64; 6] {
    let mut n = [[0.0f64; 3]; 4];
    let mut l = [0.0f64; 4];
    for (f, &[i, j, k]) in FACES.iter().enumerate() {
        let u = [p[j][0] - p[i][0], p[j][1] - p[i][1], p[j][2] - p[i][2]];
        let v = [p[k][0] - p[i][0], p[k][1] - p[i][1], p[k][2] - p[i][2]];
        n[f] = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        l[f] = (n[f][0] * n[f][0] + n[f][1] * n[f][1] + n[f][2] * n[f][2]).sqrt();
    }
    let mut out = [1.0f64; 6];
    for (c, &(i, j)) in FACE_PAIRS.iter().enumerate() {
        let dot = n[i][0] * n[j][0] + n[i][1] * n[j][1] + n[i][2] * n[j][2];
        let cos = -dot / (l[i] * l[j]);
        out[c] = if cos.is_nan() { 1.0 } else { cos.clamp(-1.0, 1.0) };
    }
    out
}

/// Smallest dihedral angle in degrees (0 for a flat tet).
pub fn min_angle(p: &[P3; 4]) -> f64 {
    let c = cosines(p);
    let m = c.iter().cloned().fold(-1.0f64, f64::max);
    DEG * m.clamp(-1.0, 1.0).acos()
}

/// All six dihedral angles in degrees.
pub fn angles(p: &[P3; 4]) -> [f64; 6] {
    let c = cosines(p);
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = DEG * c[i].acos();
    }
    out
}

/// Like `angles`, but -1 throughout for a tet that is not positive in floating point.
pub fn positive_angles(p: &[P3; 4]) -> [f64; 6] {
    if det6(p) > 0.0 {
        angles(p)
    } else {
        [-1.0; 6]
    }
}

/// `c . (a x b)` with `a, b, c` the edges from node 0.
#[inline]
pub fn det6(p: &[P3; 4]) -> f64 {
    let a = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let b = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let c = [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]];
    c[0] * (a[1] * b[2] - a[2] * b[1])
        + c[1] * (a[2] * b[0] - a[0] * b[2])
        + c[2] * (a[0] * b[1] - a[1] * b[0])
}

#[inline]
pub fn volume(p: &[P3; 4]) -> f64 {
    det6(p) / 6.0
}
