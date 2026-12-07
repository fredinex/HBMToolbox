#!/usr/bin/env python3
"""Compare two LS-DYNA keyword decks and report their differences.

Usage
-----
    python scripts/compareModels.py OLD.k NEW.k
    python scripts/compareModels.py OLD.k NEW.k --only mesh --detail 5
    python scripts/compareModels.py OLD.k NEW.k --summary
    python scripts/compareModels.py OLD.k NEW.k --audit --units t-mm-s

A thin CLI over :class:`HBMToolbox.Tools.ChangeCheck` -- the report an agent's
``check`` reads too, so there is one report, not two. The decks are compared
**on the value level** (:func:`HBMToolbox.DynaParser.compare`): keywords are
matched by identity (a part by its id, a node by its id, a parameter by its
name, an id-less block by its content) and fields one by one -- integers and
strings exactly, reals within ``--rel`` of their size and within ``--tol``
absolutely. A value the writer merely reformatted (``210000.0`` vs
``2.10E+5``) is not a difference; neither is the order of id-less blocks.

The report says, per keyword family (``node``, ``shell``, ``*MAT_ELASTIC``, ...),
how many entities were added, removed or changed, which fields, the largest
change and the family's size in each deck; for nodes the displacement range.
The families are sorted under their topic (mesh; parts, sections, materials;
sets; contacts; ...; control and output). Then per part what happened to it,
and last the comparison's notes (a keyword defined twice, a repeated id).
With ``--detail N`` (default 3) it also names every entity, the include files
holding them (where a deck has several), and spells out N per family -- the
changed fields ``old -> new``, the part or title, and **where it sits in each
deck as ``file:line``** with the line itself (``--no-locate`` skips re-reading
the files for that). ``-v`` spells out all of them.

``--only`` restricts the comparison to a bundle of kinds that reference each
other: ``mesh``, ``materials`` (with their curves), ``parts`` (with section,
hourglass and material), ``contacts`` (with their sets), or a single kind
(``nodes``, ``sections``, ...). ``--audit`` also runs the audits the change calls
for (mesh quality, penetration, connections, materials, mass) on both decks and
reports only what the change introduced.

The exit status is ``0`` when the decks are equivalent and ``1`` when they
differ (or, with ``--audit``, when the change introduced findings), so the
script is usable as a regression gate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script without an editable install: put the repo root
# on sys.path so HBMToolbox imports. The library is imported lazily in main(), so
# --help stays cheap.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", metavar="OLD.k", help="the baseline keyword deck")
    parser.add_argument("second", metavar="NEW.k", help="the deck to compare against it")
    parser.add_argument("-t", "--tol", type=float, default=0.0,
                        help="absolute tolerance for reals, |a - b| <= tol (default 0)")
    parser.add_argument("--rel", type=float, default=1e-9,
                        help="relative tolerance for reals (default 1e-9)")
    parser.add_argument("--only", metavar="SCOPE[,SCOPE...]",
                        help="compare only these: mesh, materials, parts, contacts, or "
                             "a kind such as nodes or sections")
    parser.add_argument("--full", action="store_true",
                        help="list every entity and family instead of a capped preview")
    parser.add_argument("-d", "--detail", type=int, default=3, metavar="N",
                        help="spell out N entities per keyword family (default 3, 0 disables)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="spell out every differing entity")
    parser.add_argument("--no-locate", dest="locate", action="store_false",
                        help="skip re-reading the decks for file:line numbers")
    parser.add_argument("--summary", action="store_true",
                        help="families and parts only, no entities")
    parser.add_argument("--audit", action="store_true",
                        help="also run the audits the change calls for")
    parser.add_argument("--units", help="the decks' unit system, for the material audit")
    args = parser.parse_args(argv)
    from HBMToolbox.Tools.change import _detail

    try:
        args.scope = _detail.resolve_scope(args.only)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    from HBMToolbox import DynaParser
    from HBMToolbox.Tools import ChangeCheck

    first = DynaParser.read(args.first)
    second = DynaParser.read(args.second)
    for tag, path, deck in (("OLD", args.first, first), ("NEW", args.second, second)):
        # counted as the comparison counts: without the *KEYWORD / *END file markers
        count = sum(kw.name.upper() not in ("*KEYWORD", "*END") for kw in deck.keywords)
        print(f"{tag}  {path}   ({count} keywords)")
    print()

    detail = 0 if args.summary else (-1 if args.verbose else args.detail)
    report = ChangeCheck(first, second, rel=args.rel, eps=args.tol,
                         audits=None if args.audit else (), units=args.units,
                         scope=args.scope, detail=detail, locate=args.locate).run()
    print(report.text(top=12, full=args.full))
    print()
    if report.equal:
        print("Result: the models are equivalent.")
        return 0
    print("Result: the models DIFFER.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
