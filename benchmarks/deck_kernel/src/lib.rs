//! Fixed-width `*NODE` parse / format kernels for the Rust-vs-Python deck spike.
//!
//! Layout mirrors `NodeKeyword.FIELDS`: nid (I8), x/y/z (F16 each) -- 56 bytes
//! per record, no separator (the caller packs records contiguously). The Python
//! path slices each field into a substring list and hands it to `np.array(...,
//! dtype=...)`; here we parse straight from the byte buffer in one pass. Driven
//! from numpy via ctypes (zero-copy pointers), like the strain-kernel spike.
//!
//! NOTE: handles the common plain-numeric case only (the point of the spike).
//! Fortran exponents (`1.0-3`), `&param` refs and blanks fall back to 0.0 here;
//! a real port would route those to the existing Python slow path.

use std::fmt::Write as _;
use std::slice;

const NID: usize = 8;
const F: usize = 16;
const REC: usize = NID + 3 * F; // 56

#[inline]
fn parse_i64(b: &[u8]) -> i64 {
    let s = unsafe { std::str::from_utf8_unchecked(b) }.trim();
    s.parse().unwrap_or(0)
}

#[inline]
fn parse_f64(b: &[u8]) -> f64 {
    let s = unsafe { std::str::from_utf8_unchecked(b) }.trim();
    if s.is_empty() {
        0.0
    } else {
        s.parse().unwrap_or(0.0)
    }
}

/// Parse `n` contiguous 56-byte node records into four typed arrays.
/// # Safety: `buf` has `n*56` bytes; each out array has `n` elements.
#[no_mangle]
pub unsafe extern "C" fn parse_nodes(
    buf: *const u8,
    n: usize,
    ids: *mut i64,
    xs: *mut f64,
    ys: *mut f64,
    zs: *mut f64,
) {
    let data = slice::from_raw_parts(buf, n * REC);
    let ids = slice::from_raw_parts_mut(ids, n);
    let xs = slice::from_raw_parts_mut(xs, n);
    let ys = slice::from_raw_parts_mut(ys, n);
    let zs = slice::from_raw_parts_mut(zs, n);
    for i in 0..n {
        let p = i * REC;
        ids[i] = parse_i64(&data[p..p + NID]);
        xs[i] = parse_f64(&data[p + NID..p + NID + F]);
        ys[i] = parse_f64(&data[p + NID + F..p + NID + 2 * F]);
        zs[i] = parse_f64(&data[p + NID + 2 * F..p + REC]);
    }
}

#[inline]
fn rjust_into(dst: &mut [u8], s: &str) {
    let b = s.as_bytes();
    let w = dst.len();
    let len = b.len().min(w);
    let pad = w - len;
    for c in dst[..pad].iter_mut() {
        *c = b' ';
    }
    dst[pad..].copy_from_slice(&b[b.len() - len..]);
}

/// Format `n` node records into a contiguous `n*56`-byte ASCII buffer.
/// Floats use Rust's shortest repr (see the spike note on numpy-repr fidelity).
/// # Safety: arrays have `n` elements; `out` has `n*56` bytes.
#[no_mangle]
pub unsafe extern "C" fn format_nodes(
    ids: *const i64,
    xs: *const f64,
    ys: *const f64,
    zs: *const f64,
    n: usize,
    out: *mut u8,
) {
    let ids = slice::from_raw_parts(ids, n);
    let xs = slice::from_raw_parts(xs, n);
    let ys = slice::from_raw_parts(ys, n);
    let zs = slice::from_raw_parts(zs, n);
    let out = slice::from_raw_parts_mut(out, n * REC);
    let mut s = String::with_capacity(32);
    for i in 0..n {
        let p = i * REC;
        s.clear();
        let _ = write!(s, "{}", ids[i]);
        rjust_into(&mut out[p..p + NID], &s);
        for (k, v) in [xs[i], ys[i], zs[i]].into_iter().enumerate() {
            s.clear();
            let _ = write!(s, "{}", v);
            let off = p + NID + k * F;
            rjust_into(&mut out[off..off + F], &s);
        }
    }
}
