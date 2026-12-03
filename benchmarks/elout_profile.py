#!/usr/bin/env python3
"""Synthesise a representative ``elout`` binout and profile the strain read.

Why this exists
---------------
The real injury workload (CSDM on brain solids, rib fracture on rib shells) reads
strain at every integration point for every element for every output state, then
reduces it -- and in an interactive session the reduction (mps_filter, evaluation
surface / integration point, element selection) changes, so ALL element strains
must be read once and kept for cheap re-reduction. The
binouts are 15-20 GB and not shareable, so this builds a faithful synthetic
``elout`` family with the existing LSDA *writer* (``HBMToolbox.Tools.binout.Lsda``
in write mode) and profiles the read so we can settle the Rust-port gate --
is the wall-clock CPU/metadata-bound (symbol-table parse + per-state Python loop)
or I/O-bound? -- without any proprietary data.

It is the binout analogue of ``tests/test_benchmark.py`` for the deck reader.

Usage
-----
    python benchmarks/elout_profile.py [--n-solid N] [--n-shell M] \
        [--n-states T] [--keep] [--no-profile] [-o DIR]

The default sizes are modest so the script runs in seconds; scale them up
(``--n-solid 200000 --n-states 1000``) to approach the real job. Channel names
follow ``InjuryExtractor.ELOUT_STRAIN`` / ``ELOUT_SHELL_STRAIN``; if your deck /
STRFLG spells them differently the absolute numbers shift but the shape of the
profile does not.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from HBMToolbox.InjuryExtractor.criteria import (
    csdm,
    max_principal_from_components,
    mps_reduce,
)
from HBMToolbox.InjuryExtractor.extractor import ELOUT_SHELL_STRAIN, ELOUT_STRAIN
from HBMToolbox.Tools.binout import Binout, Lsda

# Shell channels in extractor order: the two outer surfaces, six components each.
_SHELL_CHANNELS = (*ELOUT_SHELL_STRAIN["lower"], *ELOUT_SHELL_STRAIN["upper"])


def build_synthetic_elout(path: Path, *, n_solid: int, n_shell: int,
                          n_states: int, seed: int = 0) -> Path:
    """Write a synthetic ``elout`` binout with solid + shell strain histories.

    Layout mirrors a real ``elout``: ``/elout/{solid,shell}`` each with a
    ``metadata/ids`` list and one state directory per output state carrying
    ``time`` plus the strain-component channels. Strains are single precision
    (R4), as LS-DYNA writes them; a per-state ramp makes the peak-over-time
    reduction non-trivial. Returns ``path``.
    """
    rng = np.random.default_rng(seed)
    lsda = Lsda(str(path), "w")

    lsda.cd("/elout/solid/metadata")
    lsda.write("ids", Lsda.I4, np.arange(1, n_solid + 1, dtype=np.int32).tolist())
    lsda.cd("/elout/shell/metadata")
    lsda.write("ids", Lsda.I4, np.arange(1, n_shell + 1, dtype=np.int32).tolist())

    times = np.linspace(0.0, 100.0, n_states)
    for k in range(n_states):
        ramp = (k + 1) / n_states  # grows over time so peak-over-time varies
        lsda.cd(f"/elout/solid/d{k + 1:06d}")
        lsda.write("time", Lsda.R8, [float(times[k])])
        for channel in ELOUT_STRAIN:
            data = (rng.random(n_solid, dtype=np.float32) * 0.4 * ramp)
            lsda.write(channel, Lsda.R4, data.tolist())

        lsda.cd(f"/elout/shell/d{k + 1:06d}")
        lsda.write("time", Lsda.R8, [float(times[k])])
        for channel in _SHELL_CHANNELS:
            data = (rng.random(n_shell, dtype=np.float32) * 0.4 * ramp)
            lsda.write(channel, Lsda.R4, data.tolist())

    lsda.close()
    return path


def _read_components(binout: Binout, branch, names) -> list[np.ndarray]:
    """Read the named strain channels as a list of contiguous (n_states, n_elem).

    Faithful to ``InjuryExtractor._strain_components``: each component is a
    separate ``Binout.read``; kept as separate contiguous arrays (NOT stacked
    into a strided tensor) so ``max_principal_from_components`` reads them fast.
    No element selection -- all elements are read (interactive-cache requirement).
    """
    return [binout.read(*branch, name) for name in names]


def read_all_strains(binout: Binout) -> dict:
    """READ phase: pull every strain component once into an in-memory cache.

    Models the read-all-once requirement: solid components for
    CSDM and both shell surfaces for rib mid-plane, kept raw (per-component) so
    the interactive layer can re-reduce them under different filters/surfaces
    without re-reading.
    """
    return {
        "solid": _read_components(binout, ("elout", "solid"), ELOUT_STRAIN),
        "shell_lower": _read_components(binout, ("elout", "shell"),
                                        ELOUT_SHELL_STRAIN["lower"]),
        "shell_upper": _read_components(binout, ("elout", "shell"),
                                        ELOUT_SHELL_STRAIN["upper"]),
    }


def reduce_from_cache(cache: dict, *, surface: str = "mid",
                      mps_filter: str = "MPS95") -> dict:
    """RE-REDUCE phase: what an interactive control change reruns (NO re-read).

    Recomputes max principal strain (CSDM solids; rib shells at the chosen
    surface) from the cached components. This is the loop body the user re-runs
    when mps_filter / surface / selection change, so its cost -- not the read's
    -- is what interactivity feels.
    """
    solid_strain1 = max_principal_from_components(*cache["solid"])  # (n_states, n_elem)
    fake_volumes = np.ones(solid_strain1.shape[1])
    csdm_value = csdm(solid_strain1, fake_volumes, threshold=0.25)

    if surface == "mid":
        comps = [0.5 * (lo + up)
                 for lo, up in zip(cache["shell_lower"], cache["shell_upper"],
                                   strict=True)]
    else:
        comps = cache[f"shell_{surface}"]
    rib_peak = max_principal_from_components(*comps).max(axis=0)    # (n_elem,)
    rib_value = mps_reduce(rib_peak, mps_filter)
    return {"csdm": csdm_value, "rib_mps95": rib_value,
            "solid_shape": solid_strain1.shape, "rib_shape": rib_peak.shape}


def prepare_cache(cache: dict) -> dict:
    """PREPARE phase (one-time): principal strain per candidate surface.

    The expensive ``max_principal_from_components`` runs ONCE here, per surface
    the user might select, collapsed to a per-element peak-over-time. After this,
    every interactive control change (mps_filter, threshold, element selection,
    surface among those prepared) is cheap indexing -- principal strain is never
    recomputed. This is the language-independent fix the profile points to.
    """
    mid = [0.5 * (lo + up)
           for lo, up in zip(cache["shell_lower"], cache["shell_upper"],
                             strict=True)]
    return {
        "solid_peak": max_principal_from_components(*cache["solid"]).max(axis=0),
        "shell_peak": {
            "lower": max_principal_from_components(*cache["shell_lower"]).max(axis=0),
            "upper": max_principal_from_components(*cache["shell_upper"]).max(axis=0),
            "mid": max_principal_from_components(*mid).max(axis=0),
        },
    }


def reduce_prepared(prep: dict, *, surface: str = "mid", mps_filter: str = "MPS95",
                    threshold: float = 0.25) -> dict:
    """Interactive reduction on the PREPARED cache -- O(n_elem), no principal strain.

    Mirrors the scalar CSDM (peak-over-time fraction over a threshold) and the
    per-rib mps reduction, both now plain indexing/reductions over per-element
    peaks. This is the loop body once principal strain is precomputed.
    """
    vols = np.ones(prep["solid_peak"].shape[0])
    csdm_value = float(vols[prep["solid_peak"] >= threshold].sum() / vols.sum())
    rib_value = mps_reduce(prep["shell_peak"][surface], mps_filter)
    return {"csdm": csdm_value, "rib_mps95": rib_value}


def run_once(binout: Binout, *, reduce_iters: int = 5) -> dict:
    """Read once; contrast naive per-change re-reduce vs prepared-cache reduce."""
    t0 = time.perf_counter()
    cache = read_all_strains(binout)
    read_s = time.perf_counter() - t0

    # (A) naive: recompute principal strain on every interactive change.
    t1 = time.perf_counter()
    result = reduce_from_cache(cache)
    naive_reduce_s = time.perf_counter() - t1

    # (B) prepared: principal strain once, then cheap interactive changes.
    t2 = time.perf_counter()
    prep = prepare_cache(cache)
    prepare_s = time.perf_counter() - t2

    surfaces = ["mid", "lower", "upper"]
    filters = ["none", "MPS95", "MPS98"]
    t3 = time.perf_counter()
    for i in range(reduce_iters):
        reduce_prepared(prep, surface=surfaces[i % 3], mps_filter=filters[i % 3],
                        threshold=0.2 + 0.02 * i)
    prepared_iter_s = (time.perf_counter() - t3) / max(reduce_iters, 1)

    result.update({"read_s": read_s, "naive_reduce_s": naive_reduce_s,
                   "prepare_s": prepare_s, "prepared_iter_s": prepared_iter_s})
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-solid", type=int, default=20_000,
                        help="number of solid (brain) elements (default 20000)")
    parser.add_argument("--n-shell", type=int, default=5_000,
                        help="number of shell (rib) elements (default 5000)")
    parser.add_argument("--n-states", type=int, default=200,
                        help="number of output states (default 200)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None,
                        help="directory for the synthetic binout (default: temp)")
    parser.add_argument("--keep", action="store_true",
                        help="keep the synthetic binout instead of deleting it")
    parser.add_argument("--no-profile", action="store_true",
                        help="just time the read, skip the cProfile breakdown")
    parser.add_argument("--top", type=int, default=20,
                        help="cProfile rows to show (default 20)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(tempfile.mkdtemp()) if args.out_dir is None else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "binout0000"

    n_comp = len(ELOUT_STRAIN) + len(_SHELL_CHANNELS) + 1  # +time, per state
    print(f"building synthetic elout: {args.n_solid} solids, {args.n_shell} shells, "
          f"{args.n_states} states ({args.n_states * n_comp} data records) ...",
          file=sys.stderr)
    t0 = time.perf_counter()
    build_synthetic_elout(path, n_solid=args.n_solid, n_shell=args.n_shell,
                          n_states=args.n_states)
    size_mb = path.stat().st_size / 1e6
    print(f"built {path} ({size_mb:.1f} MB) in {time.perf_counter() - t0:.2f}s",
          file=sys.stderr)

    try:
        # Open (parses the whole symbol table) -- timed separately: it is the
        # fixed metadata tax paid before any data is read.
        t_open = time.perf_counter()
        binout = Binout(str(path))
        open_s = time.perf_counter() - t_open

        if args.no_profile:
            result = run_once(binout)
        else:
            profiler = cProfile.Profile()
            profiler.enable()
            result = run_once(binout)
            profiler.disable()

        print(f"\nBinout open (symbol-table parse)    : {open_s * 1e3:9.1f} ms")
        print(f"READ all strains once (18 comps)   : {result['read_s'] * 1e3:9.1f} ms"
              f"   <- once (cold disk adds I/O on a real 15-20 GB file)")
        print("--- interactive change cost (NO re-read) ---")
        print(f"(A) naive re-reduce per change     : {result['naive_reduce_s'] * 1e3:9.1f} ms"
              f"   <- recomputes principal strain each time")
        print(f"(B) PREPARE principal strain once  : {result['prepare_s'] * 1e3:9.1f} ms"
              f"   <- one-time, per candidate surface")
        print(f"(B) prepared reduce per change     : {result['prepared_iter_s'] * 1e3:9.1f} ms"
              f"   <- filter/threshold/surface change, just indexing")
        print(f"  -> CSDM = {result['csdm']:.4f}, rib MPS95 = {result['rib_mps95']:.4f}")

        if not args.no_profile:
            stream = io.StringIO()
            stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
            stats.print_stats(args.top)
            print("\n=== cProfile (cumulative) ===")
            print(stream.getvalue())
    finally:
        if not args.keep and args.out_dir is None:
            shutil.rmtree(out_dir, ignore_errors=True)
        elif args.keep:
            print(f"kept synthetic binout in {out_dir}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
