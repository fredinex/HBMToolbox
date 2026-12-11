//! A small dense simplex for the max-min problems of the refinement (three box-bounded
//! variables and one level): replaces the LP solver the Python code calls.

use super::predicates::P3;

/// Maximise `t` subject to `a[i] + g[i] . d >= t` and `lo <= d <= hi`.
/// Returns `(d, t)`, or `None` if the solver does not finish cleanly.
pub fn maximin(g: &[P3], a: &[f64], lo: P3, hi: P3) -> Option<(P3, f64)> {
    let k = g.len();
    if k == 0 {
        return None;
    }
    let w = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let at_lo: Vec<f64> =
        (0..k).map(|i| a[i] + g[i][0] * lo[0] + g[i][1] * lo[1] + g[i][2] * lo[2]).collect();
    let level = at_lo.iter().cloned().fold(f64::INFINITY, f64::min);
    // variables: z0 z1 z2 (d = lo + w z, 0 <= z <= 1), s (t = level + s), then one slack per row
    let m = k + 3;
    let n = 4 + m;
    let mut tab = vec![vec![0.0f64; n + 1]; m];
    for i in 0..k {
        for j in 0..3 {
            tab[i][j] = -g[i][j] * w[j];
        }
        tab[i][3] = 1.0;
        tab[i][4 + i] = 1.0;
        tab[i][n] = at_lo[i] - level;
    }
    for j in 0..3 {
        tab[k + j][j] = 1.0;
        tab[k + j][4 + k + j] = 1.0;
        tab[k + j][n] = 1.0;
    }
    let mut basis: Vec<usize> = (0..m).map(|i| 4 + i).collect();
    let mut cost = vec![0.0f64; n + 1];
    cost[3] = 1.0;
    let tol = 1e-10;
    for _ in 0..2000 {
        let Some(enter) = (0..n).find(|&j| cost[j] > tol) else {
            break;
        };
        let mut best = f64::INFINITY;
        for i in 0..m {
            if tab[i][enter] > tol {
                best = best.min(tab[i][n] / tab[i][enter]);
            }
        }
        let mut leave: Option<usize> = None;
        for i in 0..m {
            if tab[i][enter] > tol && tab[i][n] / tab[i][enter] <= best + 1e-12 {
                if leave.map_or(true, |l| basis[i] < basis[l]) {
                    leave = Some(i);
                }
            }
        }
        let l = leave?;
        let piv = tab[l][enter];
        for x in tab[l].iter_mut() {
            *x /= piv;
        }
        let prow = tab[l].clone();
        for i in 0..m {
            if i != l {
                let f = tab[i][enter];
                if f != 0.0 {
                    for (x, p) in tab[i].iter_mut().zip(&prow) {
                        *x -= f * p;
                    }
                }
            }
        }
        let f = cost[enter];
        for (x, p) in cost.iter_mut().zip(&prow) {
            *x -= f * p;
        }
        basis[l] = enter;
        if cost[..n].iter().all(|&c| c <= tol) {
            break;
        }
    }
    if cost[..n].iter().any(|&c| c > tol) {
        return None;
    }
    let mut z = [0.0f64; 3];
    let mut s = 0.0;
    for i in 0..m {
        let v = tab[i][n];
        match basis[i] {
            b if b < 3 => z[b] = v,
            3 => s = v,
            _ => {}
        }
    }
    let d = [lo[0] + w[0] * z[0].clamp(0.0, 1.0), lo[1] + w[1] * z[1].clamp(0.0, 1.0), lo[2] + w[2] * z[2].clamp(0.0, 1.0)];
    Some((d, level + s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple() {
        // t <= 1 + d0, t <= 1 - d0, d0 in [-1,1] -> t = 1 at d0 = 0
        let g = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let a = [1.0, 1.0];
        let (d, t) = maximin(&g, &a, [-1.0; 3], [1.0; 3]).unwrap();
        assert!((t - 1.0).abs() < 1e-9 && d[0].abs() < 1e-9);
    }
}
