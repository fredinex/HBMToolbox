#!/usr/bin/env python3
"""Compare the max-principal-strain kernel: optimized numpy vs Rust (cdylib).

Both get the SAME six contiguous f32 component arrays (as they come off the
binout); only the kernel call is timed. The Rust kernel (benchmarks/rust_kernel,
built with `cargo build --release`) is a single streaming pass with O(1) scratch,
driven via ctypes with zero-copy pointers. The numpy kernel is
`HBMToolbox.InjuryExtractor.criteria.max_principal_from_components`.

Usage
-----
    (cd benchmarks/rust_kernel && cargo build --release)
    python benchmarks/rust_vs_numpy.py [--n-states T] [--n-elem N] [--reps R]
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time

import numpy as np
from HBMToolbox.InjuryExtractor.criteria import max_principal_from_components

try:
    import numexpr as ne
except ImportError:  # optional middle option
    ne = None


def numexpr_kernel(xx, yy, zz, xy, yz, zx):
    """Max principal strain via numexpr (fused, multithreaded).

    A handful of ``ne.evaluate`` calls, each fused and threaded. numexpr promotes
    f32 to f64 because the literal constants are float64; that doubles traffic but
    is what you get without effort -- the honest "no-Rust multithreaded" number.
    """
    ld = {"xx": xx, "yy": yy, "zz": zz, "xy": xy, "yz": yz, "zx": zx}
    ld["q"] = ne.evaluate("(xx + yy + zz) * (1.0/3.0)", ld)
    ld["p"] = ne.evaluate(
        "sqrt(((xx-q)*(xx-q) + (yy-q)*(yy-q) + (zz-q)*(zz-q)"
        " + 2.0*(xy*xy + yz*yz + zx*zx)) * (1.0/6.0))", ld)
    ld["det"] = ne.evaluate(
        "(xx-q)*((yy-q)*(zz-q) - yz*yz) - xy*(xy*(zz-q) - yz*zx)"
        " + zx*(xy*yz - (yy-q)*zx)", ld)
    ld["r"] = ne.evaluate("det / (2.0*p*p*p)", ld)
    return ne.evaluate(
        "where(p > 0.0,"
        " q + 2.0*p*cos(arccos(where(r < -1.0, -1.0, where(r > 1.0, 1.0, r)))"
        " * (1.0/3.0)), q)", ld)


def numexpr_kernel_f32(xx, yy, zz, xy, yz, zx):
    """Same as :func:`numexpr_kernel` but kept in float32.

    numexpr promotes to f64 on float literals, so the constants are passed as
    float32 scalars instead -- the fair single-precision numexpr number.
    """
    f = np.float32
    ld = {"xx": xx, "yy": yy, "zz": zz, "xy": xy, "yz": yz, "zx": zx,
          "c13": f(1.0 / 3.0), "c16": f(1.0 / 6.0), "two": f(2.0),
          "zero": f(0.0), "neg1": f(-1.0), "one": f(1.0)}
    ld["q"] = ne.evaluate("(xx + yy + zz) * c13", ld)
    ld["p"] = ne.evaluate(
        "sqrt(((xx-q)*(xx-q) + (yy-q)*(yy-q) + (zz-q)*(zz-q)"
        " + two*(xy*xy + yz*yz + zx*zx)) * c16)", ld)
    ld["det"] = ne.evaluate(
        "(xx-q)*((yy-q)*(zz-q) - yz*yz) - xy*(xy*(zz-q) - yz*zx)"
        " + zx*(xy*yz - (yy-q)*zx)", ld)
    ld["r"] = ne.evaluate("det / (two*p*p*p)", ld)
    return ne.evaluate(
        "where(p > zero,"
        " q + two*p*cos(arccos(where(r < neg1, neg1, where(r > one, one, r)))"
        " * c13), q)", ld)


_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "rust_kernel", "target", "release", "librust_kernel.so")

_F32P = ctypes.POINTER(ctypes.c_float)


def _load_lib():
    if not os.path.exists(_SO):
        raise SystemExit(
            f"missing {_SO}\nbuild it first:  (cd benchmarks/rust_kernel && "
            "cargo build --release)")
    lib = ctypes.CDLL(_SO)
    lib.max_principal_f32.restype = None
    lib.max_principal_f32.argtypes = [_F32P] * 6 + [_F32P, ctypes.c_size_t]
    lib.max_principal_f32_par.restype = None
    lib.max_principal_f32_par.argtypes = (
        [_F32P] * 6 + [_F32P, ctypes.c_size_t, ctypes.c_size_t])
    return lib


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_F32P)


def _best(fn, reps: int) -> float:
    fn()  # warm
    return min(_time(fn) for _ in range(reps))


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-states", type=int, default=1000)
    parser.add_argument("--n-elem", type=int, default=20_000)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--threads", type=int, nargs="+",
                        default=[2, 4, 8, 16, os.cpu_count() or 8])
    args = parser.parse_args(argv)

    lib = _load_lib()
    rng = np.random.default_rng(0)
    shape = (args.n_states, args.n_elem)
    n = args.n_states * args.n_elem
    # Six contiguous f32 components, as the binout/extractor would hand over.
    comps = [np.ascontiguousarray(rng.random(shape, dtype=np.float32) * 0.4)
             for _ in range(6)]
    flat = [c.ravel() for c in comps]          # views (already contiguous)
    out = np.empty(n, dtype=np.float32)
    ptrs = [_ptr(f) for f in flat]

    # correctness: Rust vs numpy (both f32)
    ref = max_principal_from_components(*comps)
    lib.max_principal_f32(*ptrs, _ptr(out), n)
    max_abs = float(np.max(np.abs(out.reshape(shape) - ref)))
    print(f"shape {shape} ({n:,} elements, f32)")
    print(f"correctness: max|Δ| Rust vs numpy = {max_abs:.2e}\n")

    data_mb = 7 * n * 4 / 1e6  # 6 in + 1 out, f32

    def report(name, secs):
        print(f"{name:28s}: {secs * 1e3:8.1f} ms   "
              f"({data_mb / secs / 1e3:6.2f} GB/s, {speed(secs):4.1f}x vs numpy)")

    numpy_s = _best(lambda: max_principal_from_components(*comps), args.reps)

    def speed(secs):
        return numpy_s / secs

    print(f"{'numpy (optimized)':28s}: {numpy_s * 1e3:8.1f} ms   "
          f"({data_mb / numpy_s / 1e3:6.2f} GB/s,  1.0x vs numpy)")

    if ne is not None:
        ne.set_num_threads(os.cpu_count() or 8)
        for label, fn in [("numexpr f64", numexpr_kernel),
                          ("numexpr f32", numexpr_kernel_f32)]:
            nx = fn(*comps)
            nx_err = float(np.max(np.abs(nx.reshape(shape) - ref)))
            report(f"{label} ({ne.nthreads}-thr, {nx.dtype})",
                   _best(lambda fn=fn: fn(*comps), args.reps))
            print(f"    (max|Δ| vs numpy = {nx_err:.2e})")

    report("rust serial", _best(lambda: lib.max_principal_f32(*ptrs, _ptr(out), n),
                                args.reps))
    for nt in args.threads:
        report(f"rust {nt}-thread",
               _best(lambda nt=nt: lib.max_principal_f32_par(
                   *ptrs, _ptr(out), n, nt), args.reps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
