#!/usr/bin/env python3
"""Re-pose a model by articulating its PRIMER tree onto reference-node targets.

Runs :class:`HBMToolbox.Tools.TreePositioner`: the ``*ASSEMBLY`` bodies of the
deck's tree file are hinged as the tree says, the joint angles that bring the
nominated reference nodes closest to their target coordinates are solved for, and
the mesh is moved -- rigidly where an assembly carries it, and by a kriging blend
everywhere else, so the model comes out in one piece.

The targets come either from a posed copy of the same model (``-t``, matched by
node id) or one at a time on the command line (``-r NODE,X,Y,Z``).

Exits non-zero when a reference node did not reach its target, so it can gate a
pipeline; ``--strict`` also fails when something was left out of the move.

Usage
-----
    # take the posture from another deck holding the same node ids
    python scripts/positionModel.py -m model.k -t posture.k -n 10597,20589 -o posed.k

    # drive single nodes to coordinates
    python scripts/positionModel.py -m model.k -r 10597,-12.0,3.5,940.0 -o posed.k

    # keep the dummy where it is, and articulate only
    python scripts/positionModel.py -m model.k -t posture.k -n 10597 --lock-root

    # rigid assemblies only (no blend), and check the mesh afterwards
    python scripts/positionModel.py -m model.k -t posture.k -n 10597 \\
        --no-blend --check-quality
"""

from __future__ import annotations

import logging
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import TreePositioner


def _node_ids(values) -> list[int]:
    """``['5,7', '9']`` -> ``[5, 7, 9]`` (comma- and/or space-separated)."""
    return [int(tok) for value in values for tok in value.replace(",", " ").split()]


def _reference(value: str) -> tuple[int, list[float]]:
    """``"10597,-12.0,3.5,940.0"`` -> ``(10597, [-12.0, 3.5, 940.0])``."""
    parts = value.replace(",", " ").split()
    if len(parts) != 4:
        raise ValueError(f"expected NODE,X,Y,Z; got {value!r}")
    return int(parts[0]), [float(v) for v in parts[1:]]


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-m", "--model", required=True, help="the deck to position")
    parser.add_argument("-o", "--output", help="write the posed deck here")
    parser.add_argument("-t", "--target-model",
                        help="a posed deck to take the target coordinates from")
    parser.add_argument("-n", "--nodes", action="append", default=[],
                        help="the reference nodes to read from --target-model "
                             "(comma- and/or space-separated; repeatable)")
    parser.add_argument("-r", "--reference", action="append", default=[],
                        metavar="NODE,X,Y,Z",
                        help="one reference node and its target (repeatable)")
    parser.add_argument("--dummy", type=int,
                        help="which *DUMMY_START frame (needed only with several)")
    parser.add_argument("--lock-root", action="store_true",
                        help="do not let the whole dummy translate or rotate")
    parser.add_argument("--limits", choices=("soft", "true", "none"), default="soft",
                        help="which stop angles bound the joints (default: soft)")
    parser.add_argument("--tol", type=float, default=1e-3,
                        help="how close a reference node must get (model units)")
    parser.add_argument("--max-iter", type=int, default=200,
                        help="cap on least-squares iterations")
    parser.add_argument("--no-blend", action="store_true",
                        help="move only the nodes the assemblies carry (this tears "
                             "the mesh at every hinge; use it to inspect the "
                             "articulation on its own)")
    parser.add_argument("--sample", type=int, default=200,
                        help="control points per assembly for the blend")
    parser.add_argument("--decimate", type=float, default=0.0,
                        help="thin the blend's control set to this tolerance")
    parser.add_argument("--check-quality", action="store_true",
                        help="run the element-quality check on the moved model")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when something was left out of the move")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(message)s")

    if not args.reference and not (args.target_model and args.nodes):
        raise SystemExit("give the targets: -r NODE,X,Y,Z, or -t POSED.k with -n NODES")

    deck = read(args.model)
    logging.info("read %s", args.model)

    try:
        positioner = TreePositioner(
            deck, dummy=args.dummy, free_root=not args.lock_root,
            limits=args.limits, tol=args.tol, max_iter=args.max_iter,
            blend=not args.no_blend, sample=args.sample, decimate=args.decimate,
            check_quality=args.check_quality, verbose=args.verbose)
    except ValueError as error:                       # no tree, or no such dummy
        raise SystemExit(str(error)) from None

    for value in args.reference:
        node, xyz = _reference(value)
        positioner.add_target(node, xyz)
    if args.target_model:
        target = read(args.target_model)
        logging.info("read %s (targets)", args.target_model)
        positioner.targets_from_deck(target, _node_ids(args.nodes))

    try:
        report = positioner.solve()
    except ImportError:
        logging.error("the solve needs scipy (pip install pyHBMToolbox[tools])")
        raise SystemExit(2) from None
    except (ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
    positioner.apply(report)

    report.warn()
    for label, angles in sorted(report.angles.items()):
        if label == 0:
            moved = ", ".join(f"{v:+.3f}" for v in angles)
            print(f"    whole dummy: {moved} (mm, mm, mm, deg, deg, deg)")
        else:
            print(f"    assembly {label}: "
                  + ", ".join(f"{v:+.3f} deg" for v in angles))
    for skip in report.skipped:
        print(f"    not carried -- {skip}")

    if args.output:
        deck.write(args.output)
        logging.info("posed deck written to %s", args.output)

    failed = not report.ok or (args.strict and not report.complete)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
