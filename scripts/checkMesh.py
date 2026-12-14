#!/usr/bin/env python3
"""Check a model's element quality and its initial contact penetrations.

Runs :class:`HBMToolbox.Tools.MeshQuality` (inverted / degenerate / distorted
elements) over a deck and reports what it finds -- the usual gate after a morph, a
smoothing pass or a mirror, all of which move nodes and can quietly break a mesh
that still *reads* fine.

With ``-P`` it also runs :class:`HBMToolbox.Tools.PenetrationChecker` (nodes that
start out inside an opposing contact surface). That check is opt-in: it is the
slower of the two and it needs ``scipy``.

Exits non-zero when anything is flagged, so it can be used as a check in a
pipeline.

Usage
-----
    # element quality, with the default limits
    python scripts/checkMesh.py -i model.k

    # only these parts, and a stricter aspect-ratio / warpage limit
    python scripts/checkMesh.py -i model.k -p 5,7 --maxAspect 5 --maxWarpage 10

    # also flag merely distorted (not yet inverted) hexes
    python scripts/checkMesh.py -i model.k --minJacobian 0.3

    # also check the initial contact penetrations (opt-in: slower, needs scipy)
    python scripts/checkMesh.py -i model.k -P

    # write the flagged elements out as *SET_SHELL / *SET_SOLID for review
    python scripts/checkMesh.py -i model.k -o flagged.k
"""

from __future__ import annotations

import logging
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import MeshQuality, PenetrationChecker


def _part_ids(values) -> list[int]:
    """``['5,7', '9']`` -> ``[5, 7, 9]`` (comma- and/or space-separated)."""
    return sorted({int(tok) for value in values for tok in value.split(",") if tok})


def report_skips(report, limit: int) -> None:
    """Print what the check could not look at.

    A check reporting nothing is only good news if it read everything: an element
    whose nodes are undefined, or a contact side we cannot triangulate, is never
    silently dropped -- it lands here. ``--strict`` turns it into a failure.
    """
    for skip in report.skipped[:limit]:
        print(f"    not checked -- {skip}")
    if len(report.skipped) > limit:
        print(f"    ... and {len(report.skipped) - limit} more not checked")


def write_flagged(report, path) -> None:
    """Write the flagged elements as ``*SET_SHELL`` / ``*SET_SOLID`` for review.

    The sets are :meth:`~HBMToolbox.Tools.quality.QualityReport.as_sets`: one per
    issue kind and element type, titled with the kind.
    """
    sets = report.as_sets()
    for kw in sets.keywords:
        if kw.name.startswith("*SET"):
            logging.info("  %s %d: %s", kw.name, kw.header["sid"], kw.title)
    sets.write(path)


# ******************************************************************************
if __name__ == "__main__":

    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)

    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", required=True, help="the model to check")
    parser.add_argument("-p", "--parts", nargs="+", default=[], metavar="PIDS",
                        help="restrict the quality check to these part ids "
                             "(comma- and/or space-separated); default: the whole deck")
    parser.add_argument("-o", "--output", metavar="FILE",
                        help="write the flagged elements as *SET_SHELL / *SET_SOLID "
                             "to FILE, one set per issue kind, for review")
    parser.add_argument("-n", "--worst", type=int, default=5, metavar="N",
                        help="list the N worst elements of each kind (default 5)")
    parser.add_argument("--skipQuality", action="store_true",
                        help="skip the element-quality check")
    parser.add_argument("-P", "--penetration", action="store_true",
                        help="also run the initial-penetration check. Off by default: "
                             "it is the slower of the two and needs scipy")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when a check could not look at something (an "
                             "element with an undefined node, a contact side that "
                             "cannot be triangulated). Those are always reported; "
                             "this makes them fail the run as well")

    limits = parser.add_argument_group(
        "quality limits", "the element-quality thresholds (model units / degrees)")
    limits.add_argument("--minVolume", type=float, default=0.0,
                        help="solids with signed volume <= this are inverted (default 0)")
    limits.add_argument("--minJacobian", type=float, default=0.0,
                        help="hexes whose minimum scaled corner Jacobian is <= this are "
                             "flagged (default 0 = locally inverted only; try 0.3 to "
                             "also catch merely distorted hexes)")
    limits.add_argument("--maxAspect", type=float, default=10.0,
                        help="longest/shortest edge above this is flagged (default 10)")
    limits.add_argument("--maxWarpage", type=float, default=20.0,
                        help="quad out-of-plane twist in deg above this (default 20)")
    limits.add_argument("--minAngle", type=float, default=20.0,
                        help="shell interior angle in deg below this (default 20)")
    limits.add_argument("--maxAngle", type=float, default=160.0,
                        help="shell interior angle in deg above this (default 160)")
    parser.add_argument("--tol", type=float, default=1e-6,
                        help="with -P: penetration depth below this, or below 0.1 %% "
                             "of the contact thickness, is ignored (default 1e-6)")
    args = parser.parse_args()

    if args.skipQuality and not args.penetration:
        parser.error("--skipQuality without -P/--penetration would check nothing "
                     "(and still exit 0)")

    deck = read(args.input)
    parts = _part_ids(args.parts) or None
    failed = False

    if not args.skipQuality:
        report = MeshQuality(deck, parts=parts).run(
            min_volume=args.minVolume, min_jacobian=args.minJacobian,
            max_aspect=args.maxAspect, max_warpage=args.maxWarpage,
            min_angle=args.minAngle, max_angle=args.maxAngle)
        print(report.summary())
        for kind in sorted(report.counts()):
            for issue in report.worst(kind, args.worst):
                print(f"    {issue}")
        report_skips(report, args.worst)
        if args.output and not report.ok:
            write_flagged(report, args.output)
            logging.info("flagged elements written to %s", args.output)
        failed |= not report.ok or (args.strict and not report.complete)

    if args.penetration:
        try:
            pen = PenetrationChecker(deck).run(tol=args.tol)
        except ImportError:
            logging.error("the penetration check needs scipy "
                          "(pip install pyHBMToolbox[tools])")
            raise SystemExit(2) from None
        print(pen.summary())
        for pair in pen.coincident_solids[:args.worst]:
            print(f"    {pair}")
        for p in pen.worst(args.worst):
            print(f"    {p}")
        for x in sorted(pen.intersections, key=lambda x: x.diagonal)[:args.worst]:
            print(f"    {x}")
        report_skips(pen, args.worst)
        failed |= not pen.ok or (args.strict and not pen.complete)

    raise SystemExit(1 if failed else 0)
