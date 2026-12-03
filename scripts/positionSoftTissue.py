#!/usr/bin/env python3
"""Re-pose a human body model whose muscles are modelled one by one.

A muscle spans a joint: when the joint turns, the muscle on the extensor side gets
longer, the one on the flexor side shorter. A single morphing field driven by the
bones treats the soft tissue as one lump and shears it instead -- neighbouring
muscles are dragged along together, the flexor side creases, flesh runs into the
bones. This script positions such a model muscle by
muscle. Each step below is a function of its own; the logic lives in
:mod:`HBMToolbox.Tools.positioning`, the script only runs it in order and says
what each step found.

The method
----------
1. **Read the anatomy** (implemented). An anatomy file (TOML, template:
   ``scripts/anatomy_template.toml``) says which parts are bones, muscles,
   tendons, ligaments and surface fibres. The rest is derived from the model:

   * *muscle units* -- muscle and tendon parts that share nodes (tendons that are
     node-coincident with their muscle). Several heads on one tendon are
     one unit (the quadriceps on the quadriceps tendon).
   * *junction nodes* -- the nodes a muscle shares with its tendon: the border
     between the part that stretches (belly) and the part that does not (tendon).
   * *attachments* -- which bone each tendon (or muscle) is tied to, from the
     ``*CONTACT_TIED_*`` cards and from nodes shared with a bone.
   * *fibres* -- the discrete elements on each muscle's surface. They give the
     muscle's line of action (later the centreline of step 4) and, by their
     length, a check of the result.

   Check the report before going on: every unit should have two attached bones
   (origin and insertion), no fibre should be left over, no part should be in
   two classes. Nothing is moved in this step.

2. **Move the bones** (implemented). Rigidly, by the joint angles of the ``[pose]``
   table of the anatomy file, through the PRIMER tree (``[tree] file`` -- a separate
   tree file is added to the deck -- or ``--tree FILE``). A pose key is an assembly
   label or title, the value an angle in degrees (a number for a hinge, a table
   ``{X = .., Y = .., Z = ..}`` for a multi-axis joint; multi-axis angles are
   intrinsic Euler angles in dof-digit order, a convention not yet pinned against
   PRIMER). Unlisted angles and the dummy's root stay 0. The patella is not posed
   directly: a ``[[follower]]`` (``assembly``, ``keep_length`` = the patellar tendon)
   turns it until the tendon has its reference length again. Only bone nodes move;
   the soft tissue stays where it is for steps 3 and 4. ([[joint]] definitions
   instead of a tree are not implemented yet.)

3. **Bend the tendons and ligaments** (implemented). Ligaments and tendon-only units
   (the patellar tendon between patella and tibia) go from their first bone to their
   second along *one centreline mapping*, shared with the muscles of step 4:

   * the *ends* are the centroids of the item's attachment nodes on its two bones
     (more than two bones: the farthest pair, warned; one bone: the item moves rigidly
     with it; none: it stays, warned);
   * the *reference centreline* runs from end to end through the centroids of slices of
     the item's nodes, smoothed, 64 points; every node gets its parameter ``s`` along it
     and its offset from it;
   * the *bend*: the joints on the tree path between the two bones' assemblies are
     crossed in order. Each turns the item about its own pivot by the relative rotation
     of its child, blended in by a smoothstep over a window of width ``r * theta``
     centred where the centreline passes the joint axis. A tendon at distance ``r`` from
     the axis wraps an arc of length ``r * theta`` as the joint turns by ``theta``:
     that is the length the window has to take up. On the flexor side the item does not
     wrap, it bowstrings: its centreline moves against its own tangent there and the
     plain window would fold it into a cusp, so the window is widened (speed along the
     item at least 0.5, bend radius at least four item thicknesses), up to the straight
     line between the posed ends. The item is the bone-A transform at one end and the
     bone-B transform at the other, and bent between;
   * the *length*: a tendon or ligament is inextensible, so every bit of the reference
     curve goes to the same arc length on the bent curve, scaled uniformly by
     ``L_b / L0``. What that scale is, is the **strain**: reported, warned above 3 %.
     For a ligament it doubles as a check of the joint kinematics (a cruciate that
     stretches 20 % says the hinge axis is wrong); for the patellar tendon it is ~0
     because the follower of step 2 keeps the tendon length;
   * the *nodes* follow the curve: ``x' = B(u) + Q R(u) o``, the offset carried by the
     rotation of the bend at the node's place and turned onto the curve's tangent (no
     shear); the nodes tied to a bone go with the bone exactly. Where a joint is so far
     from the item that the window is as long as the item (it does not wrap, it only spans two
     bones), the item lies on the straight line between its posed ends instead.

   Nodes of bone parts are not touched (step 2 moved them); a node of two items goes to
   the average of what they ask. What to check: the ``strain`` of every ligament and
   tendon, ``crosses`` (the joints and their angles: a joint missing here is one the
   tree does not put between the two bones), the warnings.

4. **Map the muscles** (implemented). A muscle unit (belly plus its tendons) takes the
   same centreline mapping, with a length distribution that keeps the tendons: from each
   bone to the junction with the belly the arc length is kept (slope 1, ``tendon length
   error`` in the report), and the belly takes all the stretch, ``lambda = (L_b -
   L_tendon) / L_belly0``, reached smoothly over a ramp of 5 % of the length so that the
   cross-section does not jump. Across the line the belly is scaled by ``1 / sqrt(lambda)``
   where it stretches by ``lambda``: the volume stays, a shortened muscle gets thicker. A
   side of the belly without tendon is tied to the bone directly: there the slope is 1
   and nothing is squeezed. The fibre elements move with their unit; the report gives
   their stretch ``l / l0`` (min / mean / max), whose mean should be near ``lambda``, with
   a spread where the bend window puts one side of the muscle in compression and the other
   in tension. What to check: ``lambda`` inside 0.6 .. 1.5 (outside is warned), the tendon
   length error ~0, the fibre minimum not near 0, a unit attached to one bone (moved
   rigidly) or none (stays) in the warnings.

5. **Correct locally, then the rest of the soft tissue** (to come). Per muscle a
   compactly supported kriging field (Wendland kernel, no drift) closes the seams
   at the tendon junctions without touching the neighbours. Fat and skin follow
   by a global kriging field driven by the bones and the muscles' outer surfaces.

6. **Clean up and report** (to come). Penetrations between muscles and bones are
   pushed out (:class:`~HBMToolbox.Tools.ClearanceProjector`), the mesh quality
   is checked, and the stretch ``l / l0`` of every fibre element and the length
   change of every ligament is reported: both should be smooth along a muscle and
   inside a physiological range.

Usage
-----
    # step 1: check what the anatomy file and the model say (a run without a tree
    # and without [pose] stops there)
    python scripts/positionSoftTissue.py -m model.k -a lower_limb.toml

    # steps 2-4: pose the bones ([pose], [[follower]], [tree] in the anatomy file), bend
    # ligaments and tendons, map the muscles, write the deck
    python scripts/positionSoftTissue.py -m model.k -a lower_limb.toml \\
        --tree tree.key -o posed.k

    # ... and keep the report as JSON
    python scripts/positionSoftTissue.py -m model.k -a lower_limb.toml \\
        --json anatomy.json
"""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from HBMToolbox import DynaParser  # noqa: E402
from HBMToolbox.Tools.positioning import (  # noqa: E402
    Anatomy,
    AnatomySpec,
    BonePose,
    SoftTissueMap,
    attach_tree,
    discover,
    map_soft_tissue,
    pose_bones,
)


def step_1_read_anatomy(model: Path, anatomy_file: Path) -> tuple[object, Anatomy]:
    """Step 1: read the model and the anatomy file, derive the muscle structure.

    Returns the deck and the :class:`~HBMToolbox.Tools.positioning.Anatomy`. What
    to look at in the printed report:

    * ``Muscle units`` -- each with ``bones:`` naming two bones. One bone means an
      attachment was not found (a tied contact whose side could not be resolved
      is listed under ``Skipped``); none means the unit floats.
    * ``Warnings`` -- units without a tendon, fibres on no muscle, unclassified
      parts that touch a muscle (skin or fat the classification missed).
    * ``parts: ... in conflict`` -- a part two selectors claim; the anatomy file
      has to decide, the script will not guess.
    """
    print(f"step 1: reading {model} and {anatomy_file}")
    spec = AnatomySpec.from_toml(anatomy_file)
    deck = DynaParser.read(model)
    anatomy = discover(deck, spec)
    print(anatomy.summary())
    return deck, anatomy


def step_2_move_bones(deck, anatomy: Anatomy, spec: AnatomySpec,
                      tree_file: Path | None = None) -> BonePose:
    """Step 2: pose the bones by the ``[pose]`` and ``[[follower]]`` of the anatomy file.

    Adds the tree file (``tree_file``, else ``[tree] file``) when the deck has no
    PRIMER tree yet, sets the joint angles, solves the followers and moves the nodes
    of the bone parts rigidly with their assemblies. Assumes the deck is in the
    reference pose (every angle 0) and that each bone is carried by one assembly of
    the tree. Angles are degrees; multi-axis angles are intrinsic Euler angles in
    dof-digit order (convention not yet pinned against PRIMER). What to look at in
    the printed report:

    * ``Angles`` -- the angle of every free assembly, marked ``pose``, ``follower``
      or ``rest``; a joint you posed should show here with your number.
    * ``Followers`` -- achieved length equal to the reference length (error ~1e-15).
      ``NO ROOT`` means no angle within the joint's bounds keeps the length; the
      closest one was taken.
    * ``Bones`` -- every bone belongs to an assembly (``no assembly (not moved)``
      is a bone the tree does not carry).
    * ``Non-bone nodes the assemblies carry`` -- flesh the assemblies own. They are
      not moved in this step; a large number means the tree carries the soft tissue
      too, which the later steps have to take over.
    * ``Warnings`` -- angles outside their bounds (kept), tree problems.
    """
    source = tree_file if tree_file is not None else (spec.tree or {}).get("file")
    if deck.have_primer_treefile():
        print("step 2: the deck carries a PRIMER tree already"
              + (f"; ignoring {source}" if source else ""))
    elif source is None:
        raise SystemExit("step 2 needs a PRIMER tree: the deck has none; give --tree FILE "
                         "or [tree] file in the anatomy file")
    else:
        print(f"step 2: adding the PRIMER tree {source}")
        attach_tree(deck, source)
    bone_pose = pose_bones(deck, anatomy, spec)
    print(bone_pose.summary())
    return bone_pose


def step_3_tendons_and_ligaments(deck, anatomy: Anatomy, bone_pose: BonePose) -> SoftTissueMap:
    """Step 3: bend the ligaments and the tendon-only units from bone to bone.

    Uses the bone transforms of step 2 (the deck's bones are posed already) and moves
    the nodes of every ligament part and every tendon part that has no muscle (the
    patellar tendon) along a centreline from the attachments on one bone to those on the
    other, bent about the joints in between, arc length kept. Muscle units are left for
    step 4. What to look at in the printed report:

    * ``strain`` of each item -- ~0 for a tendon (the patellar tendon follows the
      follower of step 2), small for a ligament that is isometric over the motion; a
      large value is warned and points at the joint axis or the attachments;
    * ``crosses`` -- the joints on the path between the two bones, with angle, the
      distance ``r`` of the item from the joint axis and the width ``r * theta`` of the
      bend window;
    * ``Warnings`` -- an item attached to no bone (stays) or one (moves rigidly), a bone
      no assembly carries, a node of two items (where an attachment puts it, else the
      average), inverted or nearly flat elements (``mesh``).

    Steps 3 and 4 map from the reference state ``pose_bones`` saved (``bone_pose
    .reference``), and a node shared by an item of step 3 and one of step 4 is resolved
    against both: the two calls give what one call gives.
    """
    print("step 3: tendons and ligaments")
    soft = map_soft_tissue(deck, anatomy, bone_pose, items=("ligaments", "tendons"))
    print(soft.summary())
    return soft


def step_4_muscles(deck, anatomy: Anatomy, bone_pose: BonePose) -> SoftTissueMap:
    """Step 4: map the muscle units (belly and tendons) along their centrelines.

    As step 3, for every unit with a muscle part: the tendons keep their length, the
    belly stretches by ``lambda`` along the line and by ``1 / sqrt(lambda)`` across it.
    What to look at in the printed report:

    * ``lambda`` -- the belly stretch; flexor muscles get ``< 1``, extensors ``> 1``;
      outside 0.6 .. 1.5 is warned, ``<= 0.3`` says the belly would collapse;
    * ``tendon length error`` -- ~0 (the tendon segments keep their arc length);
    * ``fibres`` -- stretch ``l / l0`` of the fibre elements: the mean near ``lambda``,
      the minimum well above 0 (a fibre in the inside of a sharp bend gets short);
    * ``Warnings`` -- units with one bone (moved rigidly) or none (stay).
    """
    print("step 4: muscles")
    soft = map_soft_tissue(deck, anatomy, bone_pose, items=("muscles",))
    print(soft.summary())
    return soft


def _merge(parts: list[SoftTissueMap]) -> dict:
    """The JSON of several :class:`SoftTissueMap` objects as one."""
    out = {"items": {}, "nodes_moved": 0, "warnings": []}
    for p in parts:
        d = p.to_dict()
        out["items"].update(d["items"])
        out["nodes_moved"] += d["nodes_moved"]
        out["warnings"].extend(d["warnings"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-m", "--model", required=True, type=Path, help="the LS-DYNA deck")
    ap.add_argument("-a", "--anatomy", required=True, type=Path,
                    help="the anatomy file (TOML, see scripts/anatomy_template.toml)")
    ap.add_argument("--json", type=Path, metavar="FILE",
                    help="also write the report(s) as JSON "
                         "({'anatomy': .., 'bones': .., 'soft_tissue': ..})")
    ap.add_argument("--tree", type=Path, metavar="FILE",
                    help="the PRIMER tree file for step 2 (overrides [tree] file)")
    ap.add_argument("-o", "--output", type=Path, metavar="FILE",
                    help="write the deck after the last step run")
    args = ap.parse_args(argv)

    deck, anatomy = step_1_read_anatomy(args.model, args.anatomy)
    spec = AnatomySpec.from_toml(args.anatomy)
    dirty = bool(anatomy.warnings or anatomy.conflicts)
    report = {"anatomy": anatomy.to_dict()}

    print()
    if (deck.have_primer_treefile() or args.tree or (spec.tree or {}).get("file")
            or spec.pose or spec.followers):
        bone_pose = step_2_move_bones(deck, anatomy, spec, args.tree)
        report["bones"] = bone_pose.to_dict()
        dirty = dirty or bool(bone_pose.warnings)
    else:
        print("step 2 skipped: no PRIMER tree (--tree / [tree] file) and no [pose]")

    stage = "bones" if "bones" in report else "anatomy"
    if "bones" in report:
        print()
        soft = [step_3_tendons_and_ligaments(deck, anatomy, bone_pose)]
        print()
        soft.append(step_4_muscles(deck, anatomy, bone_pose))
        report["soft_tissue"] = _merge(soft)
        dirty = dirty or any(s_.warnings for s_ in soft)
        stage = "soft tissue"
    else:
        print("steps 3 and 4 skipped: the bones were not posed (step 2)")

    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
        print(f"\nwritten: {args.json}")
    if args.output:
        deck.write(args.output)
        print(f"written: {args.output}")

    print("\nsteps 5-6 (local correction and the rest of the soft tissue, clean-up) are "
          f"not implemented yet; this run stops after the {stage}.")
    return 1 if dirty else 0


if __name__ == "__main__":
    sys.exit(main())
