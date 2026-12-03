#!/usr/bin/env python3
"""Spike: Rust vs the real Python path for fixed-width *NODE parse / format.

Mirrors the deck hot path. PARSE: the Python path slices each field into a
substring list and hands it to ``np.array(..., dtype=...)`` (TableBody.parse);
Rust parses straight from the byte buffer in one pass. FORMAT: the Python path
is already numpy-vectorised (``col.astype('U')`` + ``np.char.rjust``); Rust
writes the fixed-width ASCII directly. Only the parse/format call is timed; both
sides get the same data.

This answers, with a number, whether the deck reader/writer is worth a Rust port
-- the place with NO numpy/numexpr substitute, unlike the
strain kernel.

    (cd benchmarks/deck_kernel && cargo build --release)
    python benchmarks/deck_parse_spike.py [--n-rows N] [--reps R]
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time

import numpy as np
from HBMToolbox.DynaParser.core.table import TableBody
from HBMToolbox.DynaParser.keywords.node import NodeKeyword

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "deck_kernel", "target", "release", "libdeck_kernel.so")
_FIELDS = NodeKeyword.FIELDS[:4]                 # nid, x, y, z
_REC = sum(f.width for f in _FIELDS)             # 56 bytes / record


def _load_lib():
    if not os.path.exists(_SO):
        raise SystemExit(f"missing {_SO}\nbuild: (cd benchmarks/deck_kernel && "
                         "cargo build --release)")
    lib = ctypes.CDLL(_SO)
    i64p, f64p, u8p = (ctypes.POINTER(ctypes.c_int64),
                       ctypes.POINTER(ctypes.c_double),
                       ctypes.POINTER(ctypes.c_uint8))
    lib.parse_nodes.restype = None
    lib.parse_nodes.argtypes = [u8p, ctypes.c_size_t, i64p, f64p, f64p, f64p]
    lib.format_nodes.restype = None
    lib.format_nodes.argtypes = [i64p, f64p, f64p, f64p, ctypes.c_size_t, u8p]
    return lib


def _best(fn, reps):
    fn()
    return min(_time(fn) for _ in range(reps))


def _time(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-rows", type=int, default=500_000)
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args(argv)
    lib = _load_lib()

    n = args.n_rows
    ids0 = np.arange(1, n + 1, dtype=np.int64)
    x0 = (ids0 * 0.5).astype(np.float64)
    y0 = (ids0 * 0.25).astype(np.float64)
    z0 = (-ids0 * 0.1).astype(np.float64)
    lines = [f"{i:8d}{x:16.6f}{y:16.6f}{z:16.6f}"
             for i, x, y, z in zip(ids0.tolist(), x0.tolist(), y0.tolist(),
                                   z0.tolist(), strict=True)]
    buf = np.frombuffer("".join(lines).encode("ascii"), dtype=np.uint8).copy()

    def u8(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def i64(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

    def f64(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    print(f"{n:,} *NODE records ({n * _REC / 1e6:.0f} MB of text)\n")

    # ---- PARSE: real TableBody.parse vs Rust -----------------------------
    def py_parse():
        return TableBody.parse(_FIELDS, lines, free=False)

    body = py_parse()
    ids = np.empty(n, np.int64)
    xs, ys, zs = (np.empty(n, np.float64) for _ in range(3))
    lib.parse_nodes(u8(buf), n, i64(ids), f64(xs), f64(ys), f64(zs))
    ok = (np.array_equal(ids, body.column("nid"))
          and np.allclose(xs, body.column("x")) and np.allclose(ys, body.column("y"))
          and np.allclose(zs, body.column("z")))
    print(f"parse correctness (Rust == numpy): {ok}")

    py_p = _best(py_parse, args.reps)
    rs_p = _best(lambda: lib.parse_nodes(u8(buf), n, i64(ids), f64(xs), f64(ys),
                                         f64(zs)), args.reps)
    print(f"  PARSE  python (TableBody.parse): {py_p * 1e3:7.1f} ms")
    print(f"  PARSE  rust (one pass)         : {rs_p * 1e3:7.1f} ms   ({py_p / rs_p:.1f}x)")

    # ---- FORMAT: real TableBody.write (numpy-vectorised) vs Rust ----------
    out = np.empty(n * _REC, np.uint8)

    py_f = _best(lambda: body.write(_FIELDS, free=False), args.reps)
    rs_f = _best(lambda: lib.format_nodes(i64(ids), f64(xs), f64(ys), f64(zs), n,
                                          u8(out)), args.reps)
    print(f"\n  FORMAT python (TableBody.write): {py_f * 1e3:7.1f} ms")
    print(f"  FORMAT rust (one pass)         : {rs_f * 1e3:7.1f} ms   ({py_f / rs_f:.1f}x)")
    # fidelity note: Rust's shortest repr differs from numpy's (e.g. '1' vs '1.0')
    sample = bytes(out[:_REC]).decode("ascii")
    print(f"  (rust format sample row: {sample!r})")
    print(f"  (numpy format sample row: {body.write(_FIELDS, free=False)[0]!r})")
    print("  NOTE: byte-for-byte float fidelity vs numpy is the real port cost,"
          " not speed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
