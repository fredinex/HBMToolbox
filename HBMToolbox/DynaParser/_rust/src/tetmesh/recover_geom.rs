//! Exact collision predicates of the boundary recovery (port of `_recover_predicates.py`).
//!
//! Two triangles of a conforming mesh may meet only in the vertices (or the edge) they share;
//! [`improper`] decides, exactly, whether two triangles meet in more. The 3D orientation is the
//! one of `predicates.rs`; coplanar arrangements are decided in 2D along the axis in which the
//! triangle's normal is non-zero.

use super::predicates::{diff, grow, mul, orient, P3};

const ORIENT2_BOUND: f64 = 4.0 * f64::EPSILON;

pub type Tri = [usize; 3];

#[inline]
fn o3(pts: &[P3], i: usize, j: usize, k: usize, m: usize) -> i32 {
    orient(&pts[i], &pts[j], &pts[k], &pts[m])
}

const UV: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];

fn sign_of(e: &[f64]) -> i32 {
    match e.last() {
        Some(&x) if x > 0.0 => 1,
        Some(&x) if x < 0.0 => -1,
        _ => 0,
    }
}

fn exact_o2(a: &P3, b: &P3, c: &P3, s: usize, t: usize) -> i32 {
    let mut acc = mul(&diff(b[s], a[s]), &diff(c[t], a[t]));
    for x in mul(&diff(b[t], a[t]), &diff(c[s], a[s])) {
        grow(&mut acc, -x);
    }
    sign_of(&acc)
}

/// Orientation of three points projected along axis `ax` (exact).
pub fn o2(a: &P3, b: &P3, c: &P3, ax: usize) -> i32 {
    let (s, t) = UV[ax];
    let d1 = (b[s] - a[s]) * (c[t] - a[t]);
    let d2 = (b[t] - a[t]) * (c[s] - a[s]);
    let det = d1 - d2;
    if det.abs() > ORIENT2_BOUND * (d1.abs() + d2.abs()) {
        return if det > 0.0 { 1 } else { -1 };
    }
    exact_o2(a, b, c, s, t)
}

/// The coordinate to drop so that the triangle keeps its area (its normal component there is
/// exactly non-zero; the strongest in floating point is tried first).
pub fn axis(pts: &[P3], tri: &Tri) -> usize {
    let (a, b, c) = (&pts[tri[0]], &pts[tri[1]], &pts[tri[2]]);
    let mut mag = [0.0f64; 3];
    for (m, &(s, t)) in UV.iter().enumerate() {
        mag[m] = ((b[s] - a[s]) * (c[t] - a[t]) - (b[t] - a[t]) * (c[s] - a[s])).abs();
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&x, &y| mag[y].partial_cmp(&mag[x]).unwrap_or(std::cmp::Ordering::Equal));
    for ax in order {
        if o2(a, b, c, ax) != 0 {
            return ax;
        }
    }
    0
}

fn on_segment(p: &P3, q: &P3, r: &P3) -> bool {
    (0..3).all(|m| p[m].min(q[m]) <= r[m] && r[m] <= p[m].max(q[m]))
}

fn seg_seg_2d(p: &P3, q: &P3, r: &P3, s: &P3, ax: usize) -> bool {
    let (o1, o2_) = (o2(p, q, r, ax), o2(p, q, s, ax));
    let (o3_, o4) = (o2(r, s, p, ax), o2(r, s, q, ax));
    if o1 * o2_ < 0 && o3_ * o4 < 0 {
        return true;
    }
    (o1 == 0 && on_segment(p, q, r))
        || (o2_ == 0 && on_segment(p, q, s))
        || (o3_ == 0 && on_segment(r, s, p))
        || (o4 == 0 && on_segment(r, s, q))
}

fn in_tri_2d(p: &P3, a: &P3, b: &P3, c: &P3, ax: usize) -> bool {
    let t = o2(a, b, c, ax);
    if t == 0 {
        return false;
    }
    o2(a, b, p, ax) * t >= 0 && o2(b, c, p, ax) * t >= 0 && o2(c, a, p, ax) * t >= 0
}

fn tri_tri_2d(a: &[&P3; 3], b: &[&P3; 3], ax: usize) -> bool {
    for m in 0..3 {
        for n in 0..3 {
            if seg_seg_2d(a[m], a[(m + 1) % 3], b[n], b[(n + 1) % 3], ax) {
                return true;
            }
        }
    }
    in_tri_2d(a[0], b[0], b[1], b[2], ax) || in_tri_2d(b[0], a[0], a[1], a[2], ax)
}

fn in_cone(v: &P3, c: &P3, d: &P3, x: &P3, ax: usize) -> bool {
    let s = o2(v, c, d, ax);
    o2(v, c, x, ax) * s >= 0 && o2(v, x, d, ax) * s >= 0
}

/// The closed segment `p q` meets the closed triangle `tri`.
pub fn seg_tri(pts: &[P3], p: usize, q: usize, tri: &Tri) -> bool {
    let [a, b, c] = *tri;
    let (sp, sq) = (o3(pts, a, b, c, p), o3(pts, a, b, c, q));
    if sp * sq > 0 {
        return false;
    }
    if sp == 0 && sq == 0 {
        let ax = axis(pts, tri);
        let (pp, qq) = (&pts[p], &pts[q]);
        let (aa, bb, cc) = (&pts[a], &pts[b], &pts[c]);
        return in_tri_2d(pp, aa, bb, cc, ax)
            || in_tri_2d(qq, aa, bb, cc, ax)
            || seg_seg_2d(pp, qq, aa, bb, ax)
            || seg_seg_2d(pp, qq, bb, cc, ax)
            || seg_seg_2d(pp, qq, cc, aa, ax);
    }
    let s = [o3(pts, p, q, a, b), o3(pts, p, q, b, c), o3(pts, p, q, c, a)];
    !(s.iter().any(|&x| x > 0) && s.iter().any(|&x| x < 0))
}

/// Do the triangles meet in more than their common vertices?
pub fn improper(pts: &[P3], t1: &Tri, t2: &Tri) -> bool {
    let shared: Vec<usize> = t1.iter().cloned().filter(|v| t2.contains(v)).collect();
    let ns = shared.len();
    if ns == 3 {
        return false;
    }
    let coplanar = || t1.iter().all(|&v| o3(pts, t2[0], t2[1], t2[2], v) == 0);
    match ns {
        2 => {
            if !coplanar() {
                return false;
            }
            let (u, v) = (shared[0], shared[1]);
            let p = *t1.iter().find(|m| !shared.contains(m)).unwrap();
            let q = *t2.iter().find(|m| !shared.contains(m)).unwrap();
            let ax = axis(pts, t1);
            o2(&pts[u], &pts[v], &pts[p], ax) * o2(&pts[u], &pts[v], &pts[q], ax) > 0
        }
        1 => {
            let v = shared[0];
            let mut it1 = t1.iter().cloned().filter(|&m| m != v);
            let (a, b) = (it1.next().unwrap(), it1.next().unwrap());
            let mut it2 = t2.iter().cloned().filter(|&m| m != v);
            let (c, d) = (it2.next().unwrap(), it2.next().unwrap());
            if coplanar() {
                let ax = axis(pts, t1);
                let vv = &pts[v];
                in_cone(vv, &pts[c], &pts[d], &pts[a], ax)
                    || in_cone(vv, &pts[c], &pts[d], &pts[b], ax)
                    || in_cone(vv, &pts[a], &pts[b], &pts[c], ax)
                    || in_cone(vv, &pts[a], &pts[b], &pts[d], ax)
            } else {
                seg_tri(pts, a, b, t2) || seg_tri(pts, c, d, t1)
            }
        }
        _ => {
            if coplanar() {
                let a = [&pts[t1[0]], &pts[t1[1]], &pts[t1[2]]];
                let b = [&pts[t2[0]], &pts[t2[1]], &pts[t2[2]]];
                return tri_tri_2d(&a, &b, axis(pts, t1));
            }
            for m in 0..3 {
                if seg_tri(pts, t1[m], t1[(m + 1) % 3], t2) || seg_tri(pts, t2[m], t2[(m + 1) % 3], t1) {
                    return true;
                }
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_and_touching() {
        let pts: Vec<P3> = vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], // 0..3 in z=0
            [0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [0.9, 0.9, 0.5], // 3..6 crosses
            [1.0, 1.0, 0.0], // 6
        ];
        assert!(improper(&pts, &[0, 1, 2], &[3, 4, 5]));
        assert!(!improper(&pts, &[0, 1, 2], &[1, 2, 6]));
        assert!(!improper(&pts, &[0, 1, 2], &[0, 1, 2]));
    }
}
