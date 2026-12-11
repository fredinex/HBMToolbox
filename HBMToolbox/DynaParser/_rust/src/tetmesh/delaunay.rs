//! Delaunay tetrahedralization of a few points (Bowyer-Watson on slightly perturbed
//! coordinates). Used for re-triangulating small cavities; the caller checks the result
//! exactly against the cavity, so a failure here only means "no remeshing".

use super::mesh::{tet_info_pts, Key, key, FxMap, INWARD};
use super::predicates::{orient, P3};

fn jitter(i: usize, axis: usize) -> f64 {
    let mut x = (i as u64 * 3 + axis as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Tets (index quadruples into `pts`, positively oriented under the *given* coordinates when the
/// perturbation did not matter) of the Delaunay mesh, or `None` if the construction failed.
pub fn delaunay(pts: &[P3]) -> Option<Vec<[usize; 4]>> {
    let n = pts.len();
    if n < 4 {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for m in 0..3 {
            lo[m] = lo[m].min(p[m]);
            hi[m] = hi[m].max(p[m]);
        }
    }
    let ext = (0..3).map(|m| hi[m] - lo[m]).fold(0.0, f64::max);
    if !(ext > 0.0) {
        return None;
    }
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let mut q: Vec<P3> = pts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            [
                p[0] + 1e-9 * ext * jitter(i, 0),
                p[1] + 1e-9 * ext * jitter(i, 1),
                p[2] + 1e-9 * ext * jitter(i, 2),
            ]
        })
        .collect();
    let r = 1000.0 * ext;
    q.push([c[0] + r, c[1] + r, c[2] + r]);
    q.push([c[0] + r, c[1] - r, c[2] - r]);
    q.push([c[0] - r, c[1] + r, c[2] - r]);
    q.push([c[0] - r, c[1] - r, c[2] + r]);
    let mut first = [n, n + 1, n + 2, n + 3];
    if orient(&q[first[0]], &q[first[1]], &q[first[2]], &q[first[3]]) < 0 {
        first.swap(2, 3);
    }
    let mut tets: Vec<([usize; 4], [f64; 4])> = Vec::new();
    let sphere = |t: &[usize; 4], q: &[P3]| {
        let i = tet_info_pts(&q[t[0]], &q[t[1]], &q[t[2]], &q[t[3]]);
        [i[0], i[1], i[2], i[3]]
    };
    tets.push((first, sphere(&first, &q)));
    for p in 0..n {
        let pt = q[p];
        let bad: Vec<usize> = (0..tets.len())
            .filter(|&i| {
                let s = &tets[i].1;
                (pt[0] - s[0]).powi(2) + (pt[1] - s[1]).powi(2) + (pt[2] - s[2]).powi(2) < s[3]
            })
            .collect();
        if bad.is_empty() {
            return None;
        }
        let mut count: FxMap<Key, (u32, [usize; 3])> = FxMap::default();
        for &i in &bad {
            let t = tets[i].0;
            for &[a, b, cc] in &INWARD {
                let e = count.entry(key(t[a], t[b], t[cc])).or_insert((0, [t[a], t[b], t[cc]]));
                e.0 += 1;
            }
        }
        let mut boundary: Vec<[usize; 3]> =
            count.values().filter(|e| e.0 == 1).map(|e| e.1).collect();
        boundary.sort_unstable();
        let mut keep: Vec<([usize; 4], [f64; 4])> = Vec::with_capacity(tets.len());
        let mut bi = bad.iter().peekable();
        for (i, t) in tets.iter().enumerate() {
            if bi.peek() == Some(&&i) {
                bi.next();
            } else {
                keep.push(*t);
            }
        }
        for f in boundary {
            let t = [f[0], f[1], f[2], p];
            if orient(&q[t[0]], &q[t[1]], &q[t[2]], &q[t[3]]) <= 0 {
                return None;
            }
            keep.push((t, sphere(&t, &q)));
        }
        tets = keep;
    }
    Some(tets.into_iter().map(|t| t.0).filter(|t| t.iter().all(|&i| i < n)).collect())
}
