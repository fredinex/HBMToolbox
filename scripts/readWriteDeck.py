#!/usr/bin/env python3
"""Read, inspect, and optionally write an LS-DYNA keyword deck.

Usage
-----
    python scripts/readWriteDeck.py -m INPUT.k [-o OUTPUT.k] [--validate]
                                    [--check] [--penetration] [--no-section-comments]

The model given with ``-m/--model`` is read and summarised. If ``-o/--output`` is
given, the model is written back there (flat, includes inlined, canonical keyword
order); otherwise nothing is written. ``*INCLUDE`` files are resolved relative to
the input. The output gets a ``$`` comment banner before each keyword section
(disable with ``--no-section-comments``). Validation only runs with ``--validate``
(it can be slow on very large decks): dangling refs / duplicate ids, plus accidental
blank lines that truncate a list keyword (``*NODE``, ``*ELEMENT_*``, ...) -- LS-DYNA
silently ignores every record after such a blank. ``--check`` reports element mesh
quality: inverted / negative-volume solids, degenerate elements, high aspect ratio,
quad warpage and extreme shell interior angles.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from HBMToolbox import DynaParser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-m", "--model", required=True, type=Path,
                        help="input LS-DYNA keyword deck to read")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="output file to write (if omitted, nothing is written)")
    parser.add_argument("--validate", action="store_true",
                        help="check the deck for dangling refs / duplicate ids "
                             "(can be slow on very large decks)")
    parser.add_argument("--check", action="store_true",
                        help="check element mesh quality: inverted / negative-volume "
                             "solids, degenerate elements, aspect ratio, quad warpage, "
                             "shell interior angles")
    parser.add_argument("--penetration", action="store_true",
                        help="check for initial contact penetrations and edge "
                             "intersections, using the resolved contact thickness "
                             "(section / element / nodal, plus the contact's "
                             "SAST/SBST/SFSAT/SFSBT)")
    parser.add_argument("--no-section-comments", dest="section_comments",
                        action="store_false",
                        help="do not write the $ section banner comments")
    return parser.parse_args(argv)


def _backend_label() -> str:
    """The parser backend that will be used (Rust when built, else Python)."""
    backend = DynaParser.active_backend()
    if backend == "rust":
        return f"rust ({DynaParser._dynaparser_rs.version()})"
    if DynaParser.get_backend().startswith("rust") and not DynaParser.rust_available():
        return ("python -- rust requested but the extension is not importable; "
                "build it with `pip install -e .` (or "
                "HBMToolbox/DynaParser/_rust/build.sh)")
    return "python"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # --- read -----------------------------------------------------------
    print(f"reading with the {_backend_label()} backend")
    _t0 = time.perf_counter()
    deck = DynaParser.read(args.model)
    print(f"read {args.model} in {time.perf_counter() - _t0:.2f}s")
    print(f"  keywords:    {len(deck)}")
    print(f"  includes:    {len(deck.includes)} file(s)")
    if deck.unsupported_names:
        print(f"  unsupported: {', '.join(deck.unsupported_names)}")

    # --- inspect (graph + geometry) -------------------------------------
    _t0 = time.perf_counter()
    stats = deck.geometry.stats()
    print(f"  geometry.stats() in {time.perf_counter() - _t0:.2f}s")
    print(f"  nodes:       {stats['nodes']}")
    print(f"  elements:    {stats['elements']}")
    if "bounding_box" in stats:
        lo, hi = stats["bounding_box"]
        print(f"  bbox:        {lo} -> {hi}")

    if args.validate:
        report = deck.validate()
        if report.ok:
            print("  validation:  OK")
        else:
            print(f"  validation:  {len(report.dangling)} dangling ref(s), "
                  f"{len(report.duplicates)} duplicate id(s)")
        for outside in report.outside_label_range:
            print(f"  label range: {outside}")

        # Stray blank lines that truncate list keywords (*NODE, *ELEMENT_*, ...):
        # a text-level check over each physical file (the parser drops the blanks).
        strays = []
        for inc in deck.includes:
            if inc.resolved is None:
                continue
            try:
                text = Path(inc.resolved).read_text()
            except OSError:
                continue
            strays.extend(DynaParser.find_stray_empty_lines(text, filename=inc.filename))
        if strays:
            print(f"  stray blanks: {len(strays)} accidental empty line(s) that "
                  "truncate a list keyword:")
            for stray in strays:
                print(f"    {stray}")
        else:
            print("  stray blanks: none")

    # --- mesh-quality check (element distortion / negative volume) ------
    if args.check:
        from HBMToolbox.Tools import MeshQuality

        report = MeshQuality(deck).run()
        print(f"  {report.summary().replace(chr(10), chr(10) + '  ')}")
        # show the worst few of each flagged kind so big models stay readable
        for kind in sorted(report.counts()):
            for issue in report.worst(kind, 5):
                print(f"    {issue}")

    # --- initial contact-penetration check -----------------------------
    if args.penetration:
        from HBMToolbox.Tools import PenetrationChecker

        report = PenetrationChecker(deck).run()
        print(f"  {report.summary()}")
        for pair in report.coincident_solids[:5]:
            print(f"    {pair}")
        for pen in report.worst(5):
            print(f"    {pen}")
        for crossing in sorted(report.intersections, key=lambda x: x.diagonal)[:5]:
            print(f"    {crossing}")

    # --- write (only when an output path is given) ----------------------
    if args.output is None:
        print("no --output given; not writing")
        return 0

    print(f"writing with the {_backend_label()} backend")
    _t0 = time.perf_counter()
    deck.write(args.output, section_comments=args.section_comments)
    print(f"wrote {args.output} in {time.perf_counter() - _t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
