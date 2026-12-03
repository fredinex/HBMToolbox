#!/usr/bin/env python3
"""Evaluate runs of a validation load case (OpenVT / HBM4VT catalogue).

Usage
-----
    python scripts/evalValidationCase.py CASE ROOT [--setup S ...] [--binout B]
                                          [--hbm HBM] [--reference [CSV]]

``CASE`` is a case file shipped with the library (``bouquet_1994``) or the path
of one; ``ROOT`` the unpacked case. For every setup (all by default) the run in
``ROOT/sim_results/<setup>`` (or ``--binout``) is read as the case file says,
and the script prints the checks (duration, added mass), the deflection levels,
the rib-fracture risks the case file asks for, and the case's score of the
aligned force against the tests.

``--out DIR`` writes each setup's ``report.json`` and figures (score curve with
the tests and the corridor, energies, fracture-count risks) to ``DIR/<setup>``.

``--reference`` compares every configured signal with Dynasaur's evaluation of
the same run -- the ``Dynasaur_diagram_output_<HBM>.csv`` the case's notebook
writes (by default where the case file says; or give its path, for one setup)
-- and prints the largest difference relative to the reference's peak. A
comparison the case file asks for and cannot be made (signal or column missing,
one of the two cut short or shifted in time) fails the run. That is
the check to run on a machine that has the binouts: the library should agree
with Dynasaur on each signal to rounding.

A demo of :mod:`HBMToolbox.Validation`; it holds no logic of its own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from HBMToolbox.Validation import read_config
from HBMToolbox.Validation.reference import compare_reference, compare_risks


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("case", help="case file name (shipped) or path")
    p.add_argument("root", help="the unpacked case directory")
    p.add_argument("--setup", action="append", help="setup(s) to evaluate (default: all)")
    p.add_argument("--binout", help="binout file or directory (default: sim_results/<setup>)")
    p.add_argument("--hbm", help="HBM characteristics to use (default: the case file's)")
    p.add_argument("--reference", nargs="?", const="", default=None, metavar="CSV",
                   help="compare with Dynasaur's output CSV of the same run")
    p.add_argument("--out", metavar="DIR",
                   help="write report.json and the figures to DIR/<setup>")
    p.add_argument("--tolerance", type=float, default=1e-6,
                   help="relative agreement counted as equal (default 1e-6)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_config(args.case)
    names = args.setup or list(cfg.setups)
    failed = False
    for name in names:
        lc = cfg.setup(args.root, name, args.hbm)
        missing = lc.check_files()
        if missing:
            print(f"== {cfg.name} / {name}: missing", *missing, sep="\n     ")
            failed = True
            continue
        report = lc.evaluate(args.binout)
        print(report.summary())
        failed |= not report.ok
        if args.out:
            for path in report.write(Path(args.out) / name):
                print("   wrote", path)
        if args.reference is not None:
            print("   against Dynasaur:")
            rows = compare_reference(lc, report.run, args.reference or None)
            rows += compare_risks(lc, report.run, args.reference or None)
            if not rows:
                print("     nothing to compare: the case file maps no signal or risk")
                failed = True
            for row in rows:
                mark = "ok " if row.ok(args.tolerance) else "DIFF"
                print(f"     {mark} {row}")
                failed |= not row.ok(args.tolerance)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
