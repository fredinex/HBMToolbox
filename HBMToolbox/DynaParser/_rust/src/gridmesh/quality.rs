//! Element quality of the smoother: the scaled Jacobian of hexahedra, pentahedra and pyramids
//! (`_quality` of `Tools/gridmesh.py`).

use super::surface::{cross, dot, norm, sub, V3};

pub const HEX: u8 = 0;
pub const WEDGE: u8 = 1;

/// Corner, and the three neighbours its scaled Jacobian is made of.
const NB: [[usize; 3]; 8] = [[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1],
                             [5, 7, 2], [6, 4, 3]];
/// Corner, its two neighbours in the triangle, the one across.
const PENTA: [[usize; 4]; 6] = [[0, 4, 1, 3], [1, 0, 4, 2], [4, 1, 0, 6], [3, 2, 6, 0],
                                [2, 6, 3, 1], [6, 3, 2, 4]];
const PYRAMID: [[usize; 4]; 4] = [[0, 1, 3, 4], [1, 2, 0, 4], [2, 3, 1, 4], [3, 0, 2, 4]];

/// `sj` in proportion to the shortest edge where that is below `floor`.
#[inline]
fn floored(sj: f64, shortest: f64, floor: f64) -> f64 {
    if sj > 0.0 && floor > 0.0 {
        sj * (shortest / floor).min(1.0)
    } else {
        sj
    }
}

fn hex(co: &[V3; 8], floor: f64) -> f64 {
    let mut out = f64::INFINITY;
    for k in 0..8 {
        let a = sub(co[NB[k][0]], co[k]);
        let b = sub(co[NB[k][1]], co[k]);
        let c = sub(co[NB[k][2]], co[k]);
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        let (na, nb, nc) = (norm(a), norm(b), norm(c));
        let size = na * nb * nc;
        let mut sj = det / if size > 0.0 { size } else { 1.0 };
        if floor > 0.0 {
            sj = floored(sj, na.min(nb).min(nc), floor);
        }
        out = out.min(sj);
    }
    out
}

fn corners(co: &[V3; 8], table: &[[usize; 4]], full: f64, floor: f64) -> f64 {
    let mut out = f64::INFINITY;
    for t in table {
        let e0 = sub(co[t[1]], co[t[0]]);
        let e1 = sub(co[t[2]], co[t[0]]);
        let e2 = sub(co[t[3]], co[t[0]]);
        let (n0, n1, n2) = (norm(e0), norm(e1), norm(e2));
        let size = n0 * n1 * n2;
        let det = dot(cross(e0, e1), e2);
        let mut sj = det / if size > 0.0 { size } else { 1.0 } / full;
        if floor > 0.0 {
            sj = floored(sj, n0.min(n1).min(n2), floor);
        }
        out = out.min(sj);
    }
    out
}

/// Scaled Jacobian of one element of the given `kind` (0 hexahedron, 1 pentahedron, else
/// pyramid): the worst corner; 1 for a cube, a prism on an equilateral triangle and a regular
/// pyramid. `floor`: a corner with an edge shorter counts in proportion.
pub fn quality(co: &[V3; 8], kind: u8, floor: f64) -> f64 {
    match kind {
        HEX => hex(co, floor),
        WEDGE => corners(co, &PENTA, 0.75f64.sqrt(), floor),
        _ => corners(co, &PYRAMID, 0.5f64.sqrt(), floor),
    }
}
