#!/usr/bin/env python3
"""Walk through positioning a model off its PRIMER tree, printing what it learns.

Unlike ``scripts/positionModel.py`` -- which is a front end that does the job and
gets out of the way -- this narrates the four things a positioning run is made of,
so the model's own tree is what teaches them:

    1. READ THE TREE      what the assemblies are, how they are hinged, and which
                          nodes each one carries (which is the question that
                          decides whether a tree is finished or not)
    2. POSE IT FORWARDS   name a joint and an angle and see where the mesh goes.
                          This needs no solve, and it is how to find out what a
                          hinge you have just written down actually does.
    3. SOLVE IT BACKWARDS give a node a target coordinate and let the solver find
                          the angles. This is the actual job.
    4. READ THE REPORT    what arrived, what did not, and what was not carried.

With no targets of its own it makes one: it bends a joint by ``--demo-angle``,
takes where that put a node, puts the model back, and asks the solver to find its
way there. So the example runs on any deck with a tree, and the answer is known.

Usage
-----
    python examples/positioning/position_example.py -m thums_tree.k
    python examples/positioning/position_example.py -m thums_tree.k --assembly 12
    python examples/positioning/position_example.py -m thums_tree.k \\
        -t 10597,-12.0,3.5,940.0 -o posed.k

    # a hinge you have just added: what does it do?
    python examples/positioning/position_example.py -m thums_tree.k \\
        --bend 12:X:25 --bend 14:Z:-10 -o bent.k
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import TreePositioner
from HBMToolbox.Tools.positioning import AssemblyTree, Kinematics, move


def banner(step: str, title: str) -> None:
    print(f"\n{step}. {title}\n{'-' * (len(title) + 3)}")


# -- 1. what the tree says --------------------------------------------------

def describe(tree: AssemblyTree, kinematics: Kinematics, verbose: bool) -> None:
    """Print the tree: its shape, its hinges, and how much of the model it covers."""
    banner("1", "The tree")
    print(f"  {tree.summary()}")
    print(f"  roots: {tree.roots}   free degrees of freedom: {kinematics.n_dof}")

    print("\n  assembly                       carries   hinge")
    for label in tree.order():
        assembly = tree.assemblies[label]
        joint = kinematics.joints.get(label)
        indent = "  " + "  " * tree.depth(label)
        name = f"{indent}{label} {assembly.title or ''}".rstrip()
        hinge = "root" if joint is None else (
            f"about node {joint.link.pivot_node or 'H-point'} "
            f"({'+'.join(joint.names) if joint.n_dof else 'locked'})")
        print(f"  {name:<30} {len(tree.nodes_of(label)):>7}   {hinge}")

    # The coverage answer is the one that says whether a tree is finished. A part
    # in no assembly is not an error -- flesh between the bodies is meant to be
    # carried by the blend -- but a *bone* in no assembly is a tree still being
    # written, and this is where that shows up.
    unowned = tree.unowned_nodes()
    print(f"\n  {len(unowned)} node(s) belong to no assembly "
          f"({len(unowned) / max(len(tree.owned_nodes()) + len(unowned), 1):.0%} "
          "of the model) -- the blend carries these")
    for skip in tree.skips() + kinematics.skipped:
        print(f"    not accounted for -- {skip}")
    if verbose:
        for label in tree.order():
            joint = kinematics.joints.get(label)
            if joint is not None and joint.n_dof:
                for name, axis, (low, high) in zip(joint.names, joint.axes,
                                                   joint.limits, strict=True):
                    print(f"    assembly {label} {name}: axis "
                          f"{np.round(axis, 3).tolist()}, {low:+g}..{high:+g} deg")


# -- 2. forwards ------------------------------------------------------------

def bend(deck, tree, kinematics, bends, output) -> None:
    """Pose the model by naming angles, and say how far that moved each assembly."""
    banner("2", "Posing it forwards")
    q = kinematics.zeros()
    layout = kinematics.layout
    for label, axis, degrees in bends:
        joint = kinematics.joints.get(label)
        if joint is None:
            raise SystemExit(f"assembly {label} is a root; it has no hinge to bend")
        if axis not in joint.names:
            raise SystemExit(f"assembly {label} turns about {'/'.join(joint.names)}, "
                             f"not {axis}")
        index = joint.names.index(axis)
        q[layout.index((label, index))] = degrees
        low, high = joint.limits[index]
        print(f"  assembly {label} {axis} = {degrees:+g} deg "
              f"(its stop angles are {low:+g}..{high:+g})")

    posture = kinematics.forward(q)
    for label in tree.order():
        nodes = tree.nodes_of(label)
        if not len(nodes):
            continue
        before = deck.geometry.coordinates_of(nodes[:1])[0]
        after = posture.move(label, before[None, :])[0]
        travelled = float(np.linalg.norm(after - before))
        if travelled > 0.0:
            print(f"    assembly {label} moved (a node of it by {travelled:.3g})")

    rigid, blended = move(deck, tree, posture)
    print(f"  moved {rigid} node(s) rigidly, blended {blended}")
    if output:
        deck.write(output)
        print(f"  written to {output}")


# -- 3 + 4. backwards, and the report ---------------------------------------

def demo_target(deck, tree, kinematics, assembly, angle):
    """Invent a target with a known answer: where bending one joint puts a node.

    The point of the example when no target is given. The model is *not* left in
    the posed state -- the coordinates are read out of the posture, not written to
    the deck -- so the solver starts from the same place as always and has to find
    its own way to a place we already know.
    """
    label = assembly if assembly is not None else next(
        (v for v in reversed(tree.order())
         if kinematics.joints.get(v) is not None and kinematics.joints[v].n_dof), None)
    if label is None:
        raise SystemExit("this tree has no hinge that can move; nothing to demonstrate")

    joint = kinematics.joints[label]
    q = kinematics.zeros()
    q[kinematics.layout.index((label, 0))] = angle
    posture = kinematics.forward(q)

    nodes = tree.nodes_of(label)
    if not len(nodes):
        raise SystemExit(f"assembly {label} carries no node to aim at")
    node = int(nodes[len(nodes) // 2])
    rest = deck.geometry.coordinates_of([node])
    goal = posture.move(label, rest)[0]
    print(f"  bending assembly {label} ({joint.names[0]}) by {angle:+g} deg would put "
          f"node {node} at {np.round(goal, 3).tolist()}")
    print(f"  ({float(np.linalg.norm(goal - rest[0])):.4g} from where it is now)")
    return [(node, goal)]


def solve(deck, targets, options, output) -> int:
    """Drive the reference nodes to their targets and report what happened."""
    banner("3", "Solving it backwards")
    positioner = TreePositioner(deck, free_root=options.free_root,
                                limits=options.limits, tol=options.tol,
                                blend=not options.no_blend,
                                check_quality=options.check_quality)
    for node, xyz in targets:
        positioner.add_target(node, xyz)
    print(f"  {len(targets)} target(s), {positioner.kinematics.n_dof} unknown(s)")

    report = positioner.solve()
    positioner.apply(report)

    banner("4", "The report")
    print(f"  {report.summary()}")
    print(f"  {report.iterations} iteration(s)")
    for node, miss in report.worst(5):
        print(f"    node {node}: {miss:.4g} from its target")
    # A body has far more freedom than a handful of targets can pin down, so the
    # solver returns the *least* articulation that meets them -- not the one that
    # was used to invent the target. Spread over several joints instead of all on
    # one is the right answer to an under-determined question, and it is why the
    # miss is what a positioning run is judged on, not the angles.
    for label, angles in sorted(report.angles.items()):
        if label == 0:
            print("    whole dummy: "
                  + ", ".join(f"{v:+.3f}" for v in angles) + "  (3 shifts, 3 turns)")
        else:
            print(f"    assembly {label}: "
                  + ", ".join(f"{v:+.3f} deg" for v in angles))
    for name in report.at_limit:
        print(f"    {name} is against its stop angle")
    for skip in report.skipped:
        print(f"    not carried -- {skip}")
    if report.quality is not None:
        print(f"    {report.quality.summary()}")

    if output:
        deck.write(output)
        print(f"\n  posed deck written to {output}")
    # ok and complete are two answers, and only both together mean "clean"
    return 0 if report.ok else 1


def parse_bend(value: str) -> tuple[int, str, float]:
    """``"12:X:25"`` -> ``(12, "X", 25.0)``."""
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError(f"expected ASSEMBLY:AXIS:DEGREES, got {value!r}")
    return int(parts[0]), parts[1].strip(), float(parts[2])


def parse_target(value: str) -> tuple[int, list[float]]:
    """``"10597,-12.0,3.5,940.0"`` -> ``(10597, [...])``."""
    parts = value.replace(",", " ").split()
    if len(parts) != 4:
        raise ValueError(f"expected NODE,X,Y,Z, got {value!r}")
    return int(parts[0]), [float(v) for v in parts[1:]]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-m", "--model", default=str(Path(__file__).parent / "model.k"),
                        help="a deck carrying a PRIMER tree file")
    parser.add_argument("-o", "--output", help="write the posed deck here")
    parser.add_argument("--dummy", type=int, help="which *DUMMY_START frame")
    parser.add_argument("--bend", action="append", default=[], metavar="ASM:AXIS:DEG",
                        help="pose it forwards instead of solving (repeatable)")
    parser.add_argument("-t", "--target", action="append", default=[],
                        metavar="NODE,X,Y,Z", help="a reference node and its target")
    parser.add_argument("--assembly", type=int,
                        help="which assembly the invented demonstration target is on")
    parser.add_argument("--demo-angle", type=float, default=20.0,
                        help="how far to bend it for that target (degrees)")
    parser.add_argument("--lock-root", dest="free_root", action="store_false",
                        help="keep the dummy where it is and articulate only")
    parser.add_argument("--limits", choices=("soft", "true", "none"), default="soft")
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--no-blend", action="store_true")
    parser.add_argument("--check-quality", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="also list each hinge's axes and stop angles")
    args = parser.parse_args(argv)

    if not Path(args.model).exists():
        raise SystemExit(
            f"no model at {args.model}.\nThis example needs a deck with a PRIMER "
            "tree file (*DUMMY_START ... *DUMMY_END after *END) -- point -m at one.")

    deck = read(args.model)
    print(f"read {args.model}: {len(deck.keywords)} keywords, "
          f"{len(deck.geometry.node_ids())} nodes")
    if not deck.have_primer_treefile():
        raise SystemExit(
            "this deck carries no PRIMER tree file, so there is nothing to "
            "articulate. A tree is written after *END, framed by *DUMMY_START ... "
            "*DUMMY_END; PRIMER or a tree editor makes one.")

    tree = AssemblyTree(deck, dummy=args.dummy)
    kinematics = Kinematics(tree, free_root=args.free_root, limits=args.limits)
    describe(tree, kinematics, args.verbose)

    if args.bend:
        bend(deck, tree, kinematics, [parse_bend(v) for v in args.bend], args.output)
        raise SystemExit(0)

    banner("2", "A target with a known answer")
    targets = ([parse_target(v) for v in args.target] if args.target
               else demo_target(deck, tree, kinematics, args.assembly, args.demo_angle))
    raise SystemExit(solve(deck, targets, args, args.output))


if __name__ == "__main__":
    main()
