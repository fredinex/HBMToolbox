#!/usr/bin/env python3
"""Synthesise a ligament over a domed bone and profile the clearance correction.

Why this exists
---------------
"Is the clearance projection fast enough?" is not answerable by reading the code.
Almost all of the time is in one place -- the closest-facet query against the
obstacle -- and how much that costs depends on the *shape* of the obstacle rather
than its size: a solid bone's flat side and bottom faces are an order of magnitude
coarser than the domed top being approached, and a single centroid k-d tree has to
search at a radius that suits the coarsest facet on it. That is what
``kriging._prune_tiers`` and the per-facet lower bound in ``_closest_pruned`` are
for, and this is the model that shows it: 33k bone facets whose reach runs from
0.56 to 6.67, against 6.3k ligament nodes.

Two regimes are worth separating, because they load different parts of the code:

    one pass     the correction converges immediately -- dominated by the per-run
                 setup (surface extraction, the edge graph, the frozen surface)
    many passes  ``--max-step`` caps each pass, so the query runs once per pass --
                 dominated by the query, and the case ``_MasterSurface.freeze``
                 exists for

    python benchmarks/clearance_profile.py
    python benchmarks/clearance_profile.py --nx 240 --profile
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
from HBMToolbox.Tools import ClearanceProjector

LIG_NID, BONE_NID = 1_000_000, 5_000_000


def build(nx: int, ny: int, nz: int, bx: int, by: int) -> Deck:
    """A ligament slab (part 1) buried in a domed bone block (part 2), pads (part 3)."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nodes = {}

    def lig(i, j, k):
        return LIG_NID + k * (nx + 1) * (ny + 1) + j * (nx + 1) + i

    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                nodes[lig(i, j, k)] = [i * 0.5, j * 0.5, k * 0.2]

    def bone(i, j, k):
        return BONE_NID + k * (bx + 1) * (by + 1) + j * (bx + 1) + i

    span = nx * 0.25
    for j in range(by + 1):
        for i in range(bx + 1):
            x = i * (nx * 0.6 / bx) - 3.0
            t = (x - span) / (span * 0.85)
            top = 2.0 * (1.0 - t * t) if abs(t) < 1.0 else 0.0
            nodes[bone(i, j, 0)] = [x, j * 0.5 - 20.0, -8.0]
            nodes[bone(i, j, 1)] = [x, j * 0.5 - 20.0, top]
    deck.add_nodes(nodes)
    for pid in (1, 2, 3):
        deck.add_part(pid).secid = 1

    eid = 1
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                deck.add_element_solid(eid, 1, [
                    lig(i, j, k), lig(i + 1, j, k),
                    lig(i + 1, j + 1, k), lig(i, j + 1, k),
                    lig(i, j, k + 1), lig(i + 1, j, k + 1),
                    lig(i + 1, j + 1, k + 1), lig(i, j + 1, k + 1)])
                eid += 1
    for j in range(by):
        for i in range(bx):
            deck.add_element_solid(eid, 2, [
                bone(i, j, 0), bone(i + 1, j, 0),
                bone(i + 1, j + 1, 0), bone(i, j + 1, 0),
                bone(i, j, 1), bone(i + 1, j, 1),
                bone(i + 1, j + 1, 1), bone(i, j + 1, 1)])
            eid += 1
    # the pads make the ligament's near end an interface, i.e. the attachment
    for j in range(ny):
        for k in range(nz):
            deck.add_element_shell(eid, 3, [lig(0, j, k), lig(0, j + 1, k),
                                            lig(0, j + 1, k + 1), lig(0, j, k + 1)])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def project(deck: Deck, max_step: float | None):
    return (ClearanceProjector(deck)
            .addParts([1]).addObstacleParts([2])
            .setClearance(0.5).setAttachment(transition=5.0)
            .setLimits(max_iter=12, max_step=max_step).run())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nx", type=int, default=120, help="ligament elements along it")
    ap.add_argument("--ny", type=int, default=12)
    ap.add_argument("--nz", type=int, default=3)
    ap.add_argument("--bone", type=int, default=90, help="bone elements per side")
    ap.add_argument("--repeat", type=int, default=3, help="runs to take the best of")
    ap.add_argument("--profile", action="store_true",
                    help="also print a cProfile of the many-pass run")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    deck = build(args.nx, args.ny, args.nz, args.bone, args.bone)
    print(f"built in {time.perf_counter() - t0:.2f}s: "
          f"{len(deck.graph.part_mesh([1])[1])} ligament node(s), "
          f"{len(deck.get_nodes())} total")

    for label, step in (("one pass", None), ("many passes", 0.3)):
        best, report = np.inf, None
        for _ in range(args.repeat):
            fresh = build(args.nx, args.ny, args.nz, args.bone, args.bone)
            t0 = time.perf_counter()
            report = project(fresh, step)
            best = min(best, time.perf_counter() - t0)
        print(f"  {label:12s} {best:6.2f}s  {report.iterations} pass(es), "
              f"tightest clearance {min(report.min_clearance.values()):.5f}, "
              f"min scaled Jacobian {report.min_jacobian:.4f}")

    if args.profile:
        fresh = build(args.nx, args.ny, args.nz, args.bone, args.bone)
        pr = cProfile.Profile()
        pr.enable()
        project(fresh, 0.3)
        pr.disable()
        pstats.Stats(pr).sort_stats("tottime").print_stats(15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
