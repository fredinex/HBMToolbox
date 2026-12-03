#!/usr/bin/env python3
"""Convert an LS-DYNA model from one unit system to another.

Usage
-----
    # the usual direction: an HBM in kg-mm-ms into t-mm-s
    python scripts/convertUnits.py -m model.k --from kg-mm-ms --to t-mm-s -o out/

    # and back again
    python scripts/convertUnits.py -m model.k --from t-mm-s --to kg-mm-ms -o out/

    # read and report only -- what would convert, and what would not
    python scripts/convertUnits.py -m model.k --from kg-mm-ms --to t-mm-s --dry-run

A deck's numbers carry no units, so what converts a model is the *dimension*
of each field: a density and a Young's modulus on the same material card move
by different factors (1e-3 and 1e3 from kg-mm-ms to t-mm-s), and a strain
beside them does not move at all. :mod:`HBMToolbox.Tools.units` holds the
table that says which is which; this script reads a model, applies it, and
writes the result.

The model may be one file or an ``*INCLUDE`` structure. It is written back the
way it came: one file in, one file out; an include tree in, the same tree of
files under ``-o`` (the master keeps its name, each include keeps its own), so
a converted model can be diffed against the original file for file.

What it will not do quietly
---------------------------
A load curve reached from a field the catalog does not classify, a material
constant whose units follow its fit rather than its card, a ``*PARAMETER``
used as two different quantities: each is left exactly as it was and printed
under "left unconverted" at the end. ``--strict`` turns anything left over
into a non-zero exit, which is what a conversion in a pipeline wants.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from HBMToolbox import DynaParser
from HBMToolbox.Tools.units import convert_deck, system_names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model", required=True, type=Path,
                        help="the LS-DYNA keyword deck to convert (master file)")
    parser.add_argument("-f", "--from", dest="source", required=True,
                        help=f"the system the model is in ({', '.join(system_names())})")
    parser.add_argument("-t", "--to", dest="target", required=True,
                        help="the system to convert it into")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="where to write the converted model: a directory for "
                             "an include structure (one file per include), or a "
                             "file for a single-file deck")
    parser.add_argument("--flat", action="store_true",
                        help="write one file with every include inlined, instead "
                             "of a file per include")
    parser.add_argument("--dry-run", action="store_true",
                        help="convert in memory and report, but write nothing")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero if anything was left unconverted, not "
                             "only on a conflict")
    parser.add_argument("--list", dest="list_skipped", action="store_true",
                        help="list every value that was left alone, not just the "
                             "count per reason")
    return parser.parse_args(argv)


def write_model(deck, args) -> None:
    """Write the converted deck the way it was read: per include, or flat.

    A deck read from one file has an include tree of exactly one member, so
    the same code writes both -- but a single file asked for as a directory
    would be a surprise, and vice versa, so the shape of ``-o`` decides.
    """
    out = args.output
    if args.flat or len(deck.includes) <= 1:
        target = out / deck.includes.master.filename if out.is_dir() else out
        deck.write(target, section_comments=True)
        print(f"\nwrote {target}")
        return
    out.mkdir(parents=True, exist_ok=True)
    deck.write_structured(out)
    print(f"\nwrote {len(deck.includes)} file(s) under {out}/")
    for include in deck.includes:
        print(f"    {include.filename}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output is None and not args.dry_run:
        raise SystemExit("give -o/--output, or --dry-run to convert and report only")

    deck = DynaParser.read(args.model)
    print(f"read {args.model}: {len(deck)} keywords in "
          f"{len(deck.includes)} file(s)")
    if deck.unsupported_names:
        # Worth saying before the numbers: an unsupported keyword is written
        # back exactly as it was read -- so its numbers are NOT converted, and
        # the converted model is inconsistent wherever they carry a unit.
        print(f"  unsupported keywords (written back unchanged, NOT converted): "
              f"{', '.join(deck.unsupported_names)}")

    report = convert_deck(deck, args.source, args.target)
    print()
    print(report.summary())

    if report.skipped:
        print("\nleft unconverted:")
        if args.list_skipped:
            for skip in report.skipped:
                print(f"    {skip}")
        else:
            for why, count in Counter(s.why for s in report.skipped).most_common():
                example = next(s.what for s in report.skipped if s.why == why)
                print(f"    {count:6d}  {why}  (e.g. {example})")
            print("    --list shows each one")

    if not args.dry_run:
        write_model(deck, args)

    if not report.ok:
        return 1
    return 1 if args.strict and not report.complete else 0


if __name__ == "__main__":
    raise SystemExit(main())
