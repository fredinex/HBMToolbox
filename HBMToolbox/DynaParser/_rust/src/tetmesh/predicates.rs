//! Exact orientation predicate: a filtered floating-point determinant with an
//! expansion-arithmetic fallback (the same decision as `_recover_predicates.orient_pts`).

pub type P3 = [f64; 3];

const EPS: f64 = f64::EPSILON;
const ORIENT_BOUND: f64 = 2.0 * (7.0 + 56.0 * EPS / 2.0) * (EPS / 2.0);

/// Sign of `((b - a) x (c - a)) . (d - a)`, exactly: positive when `d` lies on the side of the
/// triangle `a b c` its right-hand normal points to.
#[inline]
pub fn orient(a: &P3, b: &P3, c: &P3, d: &P3) -> i32 {
    let (ax, ay, az) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    let (bx, by, bz) = (c[0] - a[0], c[1] - a[1], c[2] - a[2]);
    let (cx, cy, cz) = (d[0] - a[0], d[1] - a[1], d[2] - a[2]);
    let det = cx * (ay * bz - az * by) + cy * (az * bx - ax * bz) + cz * (ax * by - ay * bx);
    let perm = cx.abs() * ((ay * bz).abs() + (az * by).abs())
        + cy.abs() * ((az * bx).abs() + (ax * bz).abs())
        + cz.abs() * ((ax * by).abs() + (ay * bx).abs());
    if det.abs() > ORIENT_BOUND * perm {
        return if det > 0.0 { 1 } else { -1 };
    }
    exact_orient(a, b, c, d)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    (x, (a - av) + (b - bv))
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    (x, a.mul_add(b, -x))
}

/// Add `b` to the nonoverlapping expansion `e` (Shewchuk's grow-expansion, zeros eliminated).
pub(super) fn grow(e: &mut Vec<f64>, b: f64) {
    let mut q = b;
    let mut out = Vec::with_capacity(e.len() + 1);
    for &x in e.iter() {
        let (s, h) = two_sum(q, x);
        q = s;
        if h != 0.0 {
            out.push(h);
        }
    }
    if q != 0.0 {
        out.push(q);
    }
    *e = out;
}

pub(super) fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut acc = Vec::new();
    for &x in a {
        for &y in b {
            let (p, q) = two_prod(x, y);
            grow(&mut acc, q);
            grow(&mut acc, p);
        }
    }
    acc
}

pub(super) fn diff(a: f64, b: f64) -> Vec<f64> {
    let (x, y) = two_sum(a, -b);
    let mut v = Vec::with_capacity(2);
    if y != 0.0 {
        v.push(y);
    }
    if x != 0.0 {
        v.push(x);
    }
    v
}

fn exact_orient(a: &P3, b: &P3, c: &P3, d: &P3) -> i32 {
    let u: Vec<Vec<f64>> = (0..3).map(|m| diff(b[m], a[m])).collect();
    let v: Vec<Vec<f64>> = (0..3).map(|m| diff(c[m], a[m])).collect();
    let w: Vec<Vec<f64>> = (0..3).map(|m| diff(d[m], a[m])).collect();
    // det = w . (u x v)
    let mut acc: Vec<f64> = Vec::new();
    for &(i, j, k, sign) in &[
        (0usize, 1usize, 2usize, 1.0f64),
        (0, 2, 1, -1.0),
        (1, 2, 0, 1.0),
        (1, 0, 2, -1.0),
        (2, 0, 1, 1.0),
        (2, 1, 0, -1.0),
    ] {
        // w[i] * u[j] * v[k]
        let t = mul(&mul(&w[i], &u[j]), &v[k]);
        for x in t {
            grow(&mut acc, sign * x);
        }
    }
    match acc.last() {
        Some(&x) if x > 0.0 => 1,
        Some(&x) if x < 0.0 => -1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_matches_filter() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        assert_eq!(orient(&a, &b, &c, &[0.0, 0.0, 1.0]), 1);
        assert_eq!(orient(&a, &b, &c, &[0.0, 0.0, -1.0]), -1);
        assert_eq!(orient(&a, &b, &c, &[0.3, 0.3, 0.0]), 0);
        assert_eq!(exact_orient(&a, &b, &c, &[0.0, 0.0, 1e-300]), 1);
    }
}
