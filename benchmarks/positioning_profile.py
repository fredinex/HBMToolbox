#!/usr/bin/env python3
"""Synthesise an HBM-shaped model with a PRIMER tree and profile the positioner.

Why this exists
---------------
"Is the rigid-body solver fast enough, and would Rust help?" is not answerable by
reading the code: the *solve* is a handful of 3x3 matrices over a few dozen degrees
of freedom, while everything around it walks millions of nodes. This measures the
four stages separately so the answer is a number per stage:

    ownership   build the tree and work out which nodes each assembly carries
    kinematics  read the hinges, lay out the parameter vector
    solve       the bounded least squares over the joint angles
    rigid       move the assemblies' own nodes
    blend       carry everything else by dual kriging

The model is a chain of ``--assemblies`` solid blocks (one *PART each, hinged to
its predecessor), plus a shell "skin" over the whole thing that belongs to no
assembly -- which is what an HBM's soft tissue looks like to this code, and what
the blend has to carry.

    python benchmarks/positioning_profile.py                    # ~250k nodes
    python benchmarks/positioning_profile.py --per-assembly 40  # ~1.6M nodes
    python benchmarks/positioning_profile.py --profile ownership
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
from HBMToolbox.DynaParser.keywords.primer import (
    AssemblyChild,
    AssemblyKeyword,
    DummyEndKeyword,
    DummyStartKeyword,
    HPointKeyword,
)
from HBMToolbox.Tools.positioning import AssemblyTree, Kinematics, move, move_rigid
from HBMToolbox.Tools.positioning.solve import TreePositioner


def build_model(n_assemblies: int, per_assembly: int, skin: int) -> Deck:
    """A chain of hexahedral blocks, hinged end to end, under an unowned skin.

    Each assembly is a ``per_assembly``-cubed grid of nodes meshed with hexes; the
    skin is a shell sheet lying alongside, in a part no assembly claims.
    """
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))

    grid = per_assembly
    per_block = grid ** 3
    nid = np.arange(1, n_assemblies * per_block + 1, dtype=np.int64)
    index = (nid - 1) % per_block
    block = (nid - 1) // per_block
    xyz = np.empty((len(nid), 3))
    xyz[:, 0] = block * grid + index % grid            # the chain runs along x
    xyz[:, 1] = (index // grid) % grid
    xyz[:, 2] = index // (grid * grid)
    deck._append_node_columns(nid, xyz[:, 0], xyz[:, 1], xyz[:, 2])

    # one hex block per assembly, meshed from its own grid of nodes
    corner = np.array([0, 1, grid + 1, grid, grid * grid, grid * grid + 1,
                       grid * grid + grid + 1, grid * grid + grid], dtype=np.int64)
    cell = np.arange(grid - 1)
    base = (cell[:, None, None] + cell[None, :, None] * grid
            + cell[None, None, :] * grid * grid).ravel()
    eid = 1
    solids = []
    for a in range(n_assemblies):
        offset = a * per_block + 1
        conn = base[:, None] + corner[None, :] + offset
        for row in conn:
            solids.append((eid, a + 1, row.tolist()))
            eid += 1
    deck.add_element_solids(solids)

    # the skin: shells on nodes of their own, lying along the chain
    skin_first = int(nid[-1]) + 1
    skin_nid = np.arange(skin_first, skin_first + skin, dtype=np.int64)
    span = np.linspace(0.0, n_assemblies * grid, skin)
    deck._append_node_columns(skin_nid, span, np.full(skin, -1.0), np.zeros(skin))
    deck.add_element_shells([
        (eid + i, n_assemblies + 1,
         [int(skin_nid[i]), int(skin_nid[i + 1]), int(skin_nid[i + 1]), int(skin_nid[i])])
        for i in range(skin - 1)])

    section = deck.add_solid_section(1)
    section.elform = 1
    shell_section = deck.add_shell_section(2)
    material = deck.add_material_elastic(1)
    material.ro, material.e, material.pr = 7.85e-9, 210000.0, 0.3
    for pid in range(1, n_assemblies + 2):
        part = deck.add_part(pid)
        part.secid = 1 if pid <= n_assemblies else 2
        part.mid = 1
    del shell_section
    deck.add(EndMarker.from_block("*END", "*END", []))

    # the tree: one *ASSEMBLY per block, each hinged to its predecessor about a
    # node on the shared face, free to turn about all three axes.
    deck.add(DummyStartKeyword("*DUMMY_START", 1, "Benchmark"))
    deck.add(HPointKeyword("*H_POINT", 0.0, 0.0, 0.0))
    for a in range(n_assemblies):
        assembly = AssemblyKeyword("*ASSEMBLY", a + 1, f"Block {a + 1}")
        assembly.parts = [a + 1]
        if a + 1 < n_assemblies:
            pivot = int((a + 1) * per_block)               # last node of this block
            assembly.children = [AssemblyChild(child=a + 2, node_a=pivot, dofs=123)]
        deck.add(assembly)
    deck.add(DummyEndKeyword("*DUMMY_END", ))
    return deck


def timed(label: str, fn, results: dict):
    start = time.perf_counter()
    out = fn()
    results[label] = time.perf_counter() - start
    print(f"  {label:<12} {results[label] * 1e3:9.1f} ms")
    return out


def run(deck: Deck, targets: int, blend: bool, sample: int) -> dict:
    """Time the stages, on the pieces rather than through TreePositioner.run()."""
    results: dict[str, float] = {}

    tree = timed("tree", lambda: AssemblyTree(deck), results)
    timed("ownership", lambda: (tree.owned_nodes(), tree.unowned_nodes()), results)
    kinematics = timed("kinematics", lambda: Kinematics(tree, free_root=True), results)

    # A posture that bends every joint a little, with targets spread down the
    # chain -- so the solve has to iterate rather than being handed the answer by
    # the Kabsch pre-fit (targets on one rigid body alone are an exact fit).
    q = kinematics.zeros()
    rng = np.random.default_rng(0)
    q[6:] = rng.uniform(-6.0, 6.0, kinematics.n_dof - 6)
    goal = kinematics.forward(q)

    labels = sorted(tree.assemblies)[1::max(len(tree.assemblies) // targets, 1)]
    positioner = TreePositioner(deck, blend=blend, sample=sample)
    for label in labels[:targets]:
        node = int(tree.nodes_of(label)[0])
        rest = deck.geometry.coordinates_of([node])
        positioner.add_target(node, goal.move(label, rest)[0])

    report = timed("solve", positioner.solve, results)
    print(f"     -> {report.iterations} iterations, worst miss "
          f"{report.worst_residual:.3g}, {kinematics.n_dof} dofs")

    if blend:
        timed("rigid+blend", lambda: move(deck, tree, positioner.posture,
                                          sample=sample), results)
    else:
        timed("rigid", lambda: move_rigid(deck, tree, positioner.posture), results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assemblies", type=int, default=20)
    parser.add_argument("--per-assembly", type=int, default=23,
                        help="nodes per axis of each block (23 -> ~12k nodes each)")
    parser.add_argument("--skin", type=int, default=50_000,
                        help="nodes belonging to no assembly")
    parser.add_argument("--targets", type=int, default=8)
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--no-blend", action="store_true")
    parser.add_argument("--profile", metavar="STAGE",
                        help="cProfile one stage: tree|ownership|solve|move")
    args = parser.parse_args()

    print(f"building {args.assemblies} assemblies x {args.per_assembly}^3 nodes "
          f"+ {args.skin} skin nodes ...")
    start = time.perf_counter()
    deck = build_model(args.assemblies, args.per_assembly, args.skin)
    n_nodes = len(deck.geometry.node_ids())
    print(f"  built {n_nodes} nodes in {time.perf_counter() - start:.1f} s\n")

    if args.profile:
        tree = AssemblyTree(deck)
        stage = {
            "tree": lambda: AssemblyTree(deck),
            "ownership": lambda: AssemblyTree(deck).owned_nodes(),
            "solve": lambda: run(deck, args.targets, False, args.sample),
            "move": lambda: move(deck, tree, Kinematics(tree).forward(),
                                 sample=args.sample),
        }[args.profile]
        profiler = cProfile.Profile()
        profiler.enable()
        stage()
        profiler.disable()
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(25)
        return

    print("timings:")
    results = run(deck, args.targets, not args.no_blend, args.sample)
    total = sum(results.values())
    print(f"\n  {'total':<12} {total * 1e3:9.1f} ms   ({n_nodes} nodes)")
    for label, seconds in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"    {label:<12} {seconds / total * 100:5.1f} %")


if __name__ == "__main__":
    main()
