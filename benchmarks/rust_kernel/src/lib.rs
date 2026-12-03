//! Maximum principal (tensor) strain from six component arrays.
//!
//! Mirrors `HBMToolbox.InjuryExtractor.criteria.max_principal_from_components`:
//! the largest eigenvalue of the symmetric 3x3 strain tensor in closed form
//! (Cardano / Smith), one element at a time -- a single streaming pass with O(1)
//! scratch, vs numpy's ~15-20 full-array passes (one per temporary). Exposed as
//! `extern "C"` so it can be driven from numpy via ctypes with zero-copy
//! pointers (no PyO3 / Python-version coupling for the benchmark).

use std::slice;

#[inline(always)]
fn max_principal_one(xx: f32, yy: f32, zz: f32, xy: f32, yz: f32, zx: f32) -> f32 {
    let q = (xx + yy + zz) / 3.0;
    let b00 = xx - q;
    let b11 = yy - q;
    let b22 = zz - q;
    let p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (xy * xy + yz * yz + zx * zx);
    let p = (p2 / 6.0).sqrt();
    if p > 0.0 {
        let det = b00 * (b11 * b22 - yz * yz) - xy * (xy * b22 - yz * zx)
            + zx * (xy * yz - b11 * zx);
        let mut r = det / (2.0 * p * p * p);
        if r < -1.0 {
            r = -1.0;
        } else if r > 1.0 {
            r = 1.0;
        }
        let phi = r.acos() / 3.0;
        q + 2.0 * p * phi.cos()
    } else {
        q
    }
}

#[inline]
fn run_serial(
    xx: &[f32], yy: &[f32], zz: &[f32], xy: &[f32], yz: &[f32], zx: &[f32], out: &mut [f32],
) {
    for i in 0..out.len() {
        out[i] = max_principal_one(xx[i], yy[i], zz[i], xy[i], yz[i], zx[i]);
    }
}

/// Serial kernel. # Safety: each pointer must be valid for `n` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn max_principal_f32(
    xx: *const f32,
    yy: *const f32,
    zz: *const f32,
    xy: *const f32,
    yz: *const f32,
    zx: *const f32,
    out: *mut f32,
    n: usize,
) {
    run_serial(
        slice::from_raw_parts(xx, n),
        slice::from_raw_parts(yy, n),
        slice::from_raw_parts(zz, n),
        slice::from_raw_parts(xy, n),
        slice::from_raw_parts(yz, n),
        slice::from_raw_parts(zx, n),
        slice::from_raw_parts_mut(out, n),
    );
}

/// Parallel kernel over `n_threads` std threads. # Safety: as above.
#[no_mangle]
pub unsafe extern "C" fn max_principal_f32_par(
    xx: *const f32,
    yy: *const f32,
    zz: *const f32,
    xy: *const f32,
    yz: *const f32,
    zx: *const f32,
    out: *mut f32,
    n: usize,
    n_threads: usize,
) {
    let xx = slice::from_raw_parts(xx, n);
    let yy = slice::from_raw_parts(yy, n);
    let zz = slice::from_raw_parts(zz, n);
    let xy = slice::from_raw_parts(xy, n);
    let yz = slice::from_raw_parts(yz, n);
    let zx = slice::from_raw_parts(zx, n);
    let out = slice::from_raw_parts_mut(out, n);

    let nt = n_threads.max(1);
    let chunk = n.div_ceil(nt);
    if chunk == 0 {
        return;
    }
    std::thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = ci * chunk;
            let end = start + out_chunk.len();
            let (xx, yy, zz) = (&xx[start..end], &yy[start..end], &zz[start..end]);
            let (xy, yz, zx) = (&xy[start..end], &yz[start..end], &zx[start..end]);
            s.spawn(move || run_serial(xx, yy, zz, xy, yz, zx, out_chunk));
        }
    });
}
