#!/usr/bin/env python3
"""Read an LS-DYNA ``d3plot`` / ``d3part`` file and print a summary.

Usage
-----
    python scripts/readD3Plot.py -d run/d3plot
    python scripts/readD3Plot.py -d run/d3plot --state -1   # dump one state

The split family (``d3plot``, ``d3plot01``, ``d3plot02``, ...) is found and read
as one database when you name the base member. With ``--state`` the node
displacement bounding box and per-part element counts for that state are printed.
"""

from __future__ import annotations

import argparse

import numpy as np
from HBMToolbox.Tools import D3plot


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--d3plot", required=True,
                        help="base d3plot/d3part file (continuation files are auto-found)")
    parser.add_argument("--state", type=int, default=None,
                        help="state index to inspect (e.g. 0 or -1 for the last)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    d3 = D3plot(args.d3plot)
    print(f"read {len(d3.filelist)} file(s): {', '.join(d3.filelist)}\n")
    print(d3.summary())

    if d3.part_titles:
        print("\nparts:")
        for pid in d3.part_ids.tolist():
            title = d3.part_titles.get(pid, "")
            print(f"  {pid:>10}  {title}")

    if args.state is not None and d3.n_states:
        s = args.state
        print(f"\nstate {s}  (t = {d3.times[s]:g}):")
        if d3.header.has_disp:
            xyz = d3.node_coordinates_at(s)
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            print(f"  node bbox: [{lo[0]:g}, {lo[1]:g}, {lo[2]:g}] .. "
                  f"[{hi[0]:g}, {hi[1]:g}, {hi[2]:g}]")
        for kind in ("shell", "solid", "beam", "tshell"):
            ids = getattr(d3, f"element_{kind}_ids", np.zeros(0))
            if len(ids):
                print(f"  {kind}s: {len(ids)}")

        # peak von Mises stress, when stress was written
        for kind, getter in (("shell", d3.shell_stress), ("solid", d3.solid_stress)):
            try:
                vm = d3.von_mises(getter(state=s))
            except Exception:  # noqa: BLE001 -- field simply absent for this deck
                continue
            if vm.size:
                print(f"  max {kind} von Mises: {float(vm.max()):g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
