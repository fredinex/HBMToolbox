#!/usr/bin/env python3
"""Project the nodes of a *SET_NODE perpendicularly onto a shell *PART surface.

Usage
-----
    python scripts/projectNodes2Shells.py -m MODEL.k -n 100 -p 5 -o out.k
    python scripts/projectNodes2Shells.py -m MODEL.k -n 100 -p 5 --offset 1.5 -o out.k

Each node of the node set ``-n/--nodeset`` is projected onto the shell part
``-p/--part`` perpendicularly to the shell surface (the shell normal is computed at
each element centre), then moved ``--offset`` along that normal on the side the
original node was on. Because the projection can distort the patch mesh, ``--smooth
N`` applies N iterations of surface-constrained Laplacian smoothing afterwards
(re-projecting onto the surface each step, so the mesh stays on the geometry;
``--smooth-lambda`` sets the strength).

With ``-o/--output`` the result is written as a new keyword deck containing the
projected nodes, the shell elements attached to them (the projected patch) with
their parts, and the projection surface part (its ``*PART``, shells and nodes).

This is a thin CLI over :class:`HBMToolbox.Tools.Node2ShellProjector`; use that
class directly for programmatic access.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import Node2ShellProjector


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-m", "--model", required=True, type=Path,
                        help="input LS-DYNA keyword deck to read")
    parser.add_argument("-n", "--nodeset", required=True, type=int,
                        help="*SET_NODE id whose nodes are projected")
    parser.add_argument("-p", "--part", required=True, type=int,
                        help="shell *PART id to project onto")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="distance to move each projected node along the shell "
                             "normal (default 0.0)")
    parser.add_argument("--smooth", type=int, default=0, metavar="N",
                        help="after projecting, Laplacian-smooth the patch for N "
                             "iterations, re-projecting onto the surface each step "
                             "(default 0 = off)")
    parser.add_argument("--smooth-lambda", type=float, default=0.5, metavar="L",
                        help="smoothing relaxation factor in (0, 1] (default 0.5)")
    parser.add_argument("-o", "--output", required=True, type=Path,
                        help="output keyword file to write")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = read(args.model)
    try:
        projector = Node2ShellProjector(deck, verbose=True, progress=True)
        projector.addNodeSet(args.nodeset)
        projector.setProjectionPart(args.part, offset=args.offset)
        if args.smooth > 0:
            projector.addSmoother(args.smooth, lam=args.smooth_lambda)
        out = projector.run()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    out.write(args.output, section_comments=True)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
