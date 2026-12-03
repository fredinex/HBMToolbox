#!/usr/bin/env python3
"""Read an LS-DYNA ``binout`` file and print a summary of its contents.

Usage
-----
    python scripts/readBinout.py -b BINOUT

For every branch in the binout (``glstat``, ``secforc``, ``rcforc``, ...) the
summary lists the number of output states and the time range, how many entities
(ids) the branch tracks, and the variable names it holds.

The binout database is usually split over several files. Naming a single member
(e.g. ``-b binout0000``) reads the **whole family** -- the sibling files
(``binout0001`` ... ``binout0017``) and each one's ``%nnn`` continuation files
(``binout0017%001``) are all read as one database. You can also pass an explicit
glob, e.g. ``-b 'binout*'`` (quote it so the shell does not expand it).
"""

from __future__ import annotations

import argparse

from HBMToolbox.Tools import Binout, expand_family


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-b", "--binout", required=True,
                        help="binout file to read (may be a glob, e.g. 'binout*')")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    binout = Binout(expand_family(args.binout))
    print(f"read {len(binout.filelist)} file(s): {', '.join(sorted(binout.filelist))}")

    branches = binout.read()
    print(f"branches ({len(branches)}): {', '.join(sorted(branches))}\n")

    for branch in sorted(branches):
        variables = sorted(binout.read(branch))
        print(f"{branch}:")

        # number of output states and the time range
        if "time" in variables:
            time = binout.read(branch, "time")
            n = time.shape[0]
            span = f"{time[0]:g} -> {time[-1]:g}" if n else "-"
            print(f"  states:    {n}  (time {span})")

        # how many entities (ids) the branch tracks
        if "ids" in variables:
            ids = binout.read(branch, "ids")
            print(f"  ids:       {ids.shape[0]}")

        print(f"  variables: {', '.join(variables)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
