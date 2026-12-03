#!/usr/bin/env python3
"""Deform a model with a target, kriging the chosen parts to follow their interface.

Usage
-----
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5,7,9 -t TARGET.k -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 1,2 -p 5 -p 10,11 \
        -t TARGET.k -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k \
        --useTiedContacts -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k \
        --enforceContacts --substeps 20 --contactOffset 0.5 -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k \
        --obstacleParts 12,13 --clearance 0.3 --attachmentTransition 5 -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k \
        -c 1001,1002,1003 -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k \
        --distance edge_graph -o morphed.k
    python scripts/interpolateByKriging.py -m MODEL.k -p 5 -t TARGET.k \
        --onlySmoothed -o kriged_parts.k
    python scripts/interpolateByKriging.py -m MODEL.k --debugEdgePath 12,7345 \
        --smoothPath 20 -o edge_path.k

Example
-------
Krige the ribcage flesh part 5 to follow a target posture, and keep it from
sliding into the neighbouring organs it shares a (non-tied) sliding contact with::

    python scripts/interpolateByKriging.py \
        -m HBM_seated.k -p 5 -t HBM_target_posture.k \
        --useTiedContacts \
        --enforceContacts --substeps 20 --contactTol 1e-3 --contactOffset 0.2 \
        -o HBM_morphed.k

The morph runs in 20 increments; after each, any part-5 contact node that has
crossed an organ surface is projected back onto it (keeping a 0.2 gap) so the
final mesh follows the target without interpenetration.

Workflow
--------
``-m/--model`` is the full model at its initial coordinates; ``-t/--target`` is a
deformed variant of the same model (only its nodal coordinates are used). Each
``-p/--parts`` occurrence is one *kriging group* of connected parts kriged together;
repeat the flag to krige several groups in turn (``-p 1,2 -p 5 -p 10,11`` runs three
smoothing steps: ``{1,2}``, then ``{5}``, then ``{10,11}``). The script:

1. reads the full model and the target;
2. for each group, takes the nodes its parts share with the rest of the model (their
   *interface*) as kriging control points -- initial coordinates from the model,
   current (deformed) coordinates from the target. With ``--useTiedContacts`` it
   *also* derives control points from ``*CONTACT_TIED_*`` on the group's parts (the
   nearest master-surface node of each tied slave), for parts that are tied to the
   surrounding structure rather than (or in addition to) sharing a merged mesh. With
   ``-c/--controlPoints`` the listed node ids are added as control points too (initial
   coordinates from the model, current from the target) -- to anchor the morph on nodes
   the automatic interface/tied search does not find, e.g. an interior landmark or a
   free edge. Since the nodes are given for *one* group, ``-c`` allows only a single
   ``-p`` occurrence;
3. stamps the target's coordinates onto every other node the target defines, so the
   surrounding structure takes its deformed shape. This happens *before* the morph
   so ``--enforceContacts`` measures penetration against the contact partners where
   the target puts them (the organs a kriged part must avoid have moved too);
4. solves the dual-kriging field and morphs each group's nodes *from their
   initial positions*, so their interfaces land exactly on the target and their
   interiors are smoothly interpolated;
5. with ``--obstacleParts`` corrects what the field could not know about: the kriging
   interpolates smoothly between its control points but has no notion of the bone or
   tissue in between, so a node that ended up inside a named obstacle part is
   projected back out to ``--clearance`` and the correction is relaxed over the mesh
   (:class:`~HBMToolbox.Tools.ClearanceProjector`). Unlike ``--enforceContacts`` this
   needs no ``*CONTACT_*`` card -- you name the parts -- and with
   ``--attachmentTransition`` the demanded clearance ramps up away from the
   interface, so a ligament stays attached to the bone it inserts on while the strand
   between the insertions is pushed clear;
6. with ``-o/--output`` writes the whole, now-deformed model -- or, with
   ``--onlySmoothed``, only the kriged parts, via :meth:`Deck.reduce`: a
   self-contained sub-deck of their elements and nodes (carrying the morphed
   coordinates) plus the ``*PART`` / ``*SECTION`` / ``*MAT`` / ... cards those need.
   Compact and runnable on its own -- handy to review just the morphed region.

So the kriged parts come from the (smooth) kriging field while the rest of the model
comes straight from the target -- the two meet consistently along the interface
(the field reproduces the target there exactly). This is a thin CLI over
:func:`HBMToolbox.Tools.morph_to_target`, which does steps 2-5; use it (or the
builders underneath, :class:`~HBMToolbox.Tools.KrigingInterpolator` /
:class:`~HBMToolbox.Tools.KrigingControlPoints`) for programmatic access.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script without an editable install: put the repo root
# on sys.path so HBMToolbox imports. The library (and numpy) is imported lazily in
# main(), so --help and argument errors stay cheap.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _part_groups(values: list[str]) -> list[list[int]]:
    """Each ``--parts`` occurrence is one kriging group of (comma-separated) part ids.

    ``--parts 1,2,3`` -> one group ``[[1, 2, 3]]`` (kriged together);
    ``--parts 1,2 --parts 5`` -> two groups ``[[1, 2], [5]]`` (kriged in turn).
    """
    return [[int(tok) for tok in value.split(",") if tok] for value in values]


def _node_ids(values: list[str]) -> list[int]:
    """Flatten the ``--controlPoints`` occurrences into one de-duplicated node-id list."""
    ids = [int(tok) for value in values for tok in value.split(",") if tok]
    return sorted(set(ids))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from HBMToolbox.Tools.kriging import _KERNELS

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-m", "--model", required=True, type=Path,
                        help="full model at initial coordinates")
    parser.add_argument("-p", "--parts", action="append", default=[],
                        metavar="IDS",
                        help="a kriging group: comma-separated connected part id(s) "
                             "kriged together. Repeat the flag for further groups, "
                             "each smoothed in its own step (e.g. -p 1,2 -p 5). "
                             "Required unless --debugEdgePath is given (where it scopes "
                             "the edge graph, default: the whole model).")
    parser.add_argument("-t", "--target", type=Path,
                        help="deformed model giving the target nodal coordinates "
                             "(required unless --debugEdgePath is given)")
    parser.add_argument("-c", "--controlPoints", action="append", default=[],
                        metavar="NIDS",
                        help="extra control points: comma-separated node id(s) anchored "
                             "on the target (repeatable, the lists are merged). Only one "
                             "-p group may be given with this.")
    parser.add_argument("--useTiedContacts", action="store_true",
                        help="also derive control points from *CONTACT_TIED_* on the "
                             "kriged parts (nearest master-surface node per tied slave)")
    parser.add_argument("--kernel", choices=sorted(_KERNELS), default="linear",
                        help="radial basis function K(r) (default linear, K(r)=r)")
    parser.add_argument("--scale", type=float, default=None,
                        help="length scale of the gaussian / multiquadric / "
                             "inverse_* kernels, support radius of the wendland_* "
                             "ones (model length units); required by those, "
                             "refused by the others")
    parser.add_argument("--drift", choices=("linear", "constant", "none"),
                        default="linear", help="polynomial drift (default linear/affine)")
    parser.add_argument("--nugget", type=float, default=0.0,
                        help="regularization added to the kernel diagonal (default 0)")
    parser.add_argument("--distance", choices=("euclidean", "edge_graph"),
                        default="euclidean",
                        help="kernel distance metric: euclidean (default, straight "
                             "line) or edge_graph (shortest path along element edges, "
                             "so influence follows the mesh across gaps/slots -- "
                             "slower, but avoids bleeding the morph across a thin gap)")
    parser.add_argument("--decimate", type=float, default=None, metavar="TOL",
                        help="thin the control set to the fewest points that still "
                             "reproduce the motion to within TOL (model length units). "
                             "The dense solve costs O(n^3), and a finely meshed "
                             "interface hands over far more points than the field "
                             "needs. TOL is a tear: it is how far a dropped control "
                             "point may miss its target, i.e. the gap that may open "
                             "between the kriged part and its neighbour, so keep it "
                             "well below the edge length")
    parser.add_argument("--enforceContacts", action="store_true",
                        help="prevent the kriged parts from penetrating their non-tied "
                             "contacts: morph incrementally and project crossing nodes "
                             "back onto the contact surface (active-set, allows sliding)")
    parser.add_argument("--substeps", type=int, default=10,
                        help="incremental steps for --enforceContacts (default 10)")
    parser.add_argument("--contactTol", type=float, default=1e-4,
                        help="penetration depth ignored by --enforceContacts (default 1e-4)")
    parser.add_argument("--contactOffset", type=float, default=0.0,
                        help="gap kept above the contact surface by --enforceContacts "
                             "(default 0, i.e. rest on the surface)")
    parser.add_argument("--noContactThickness", dest="contactThickness",
                        action="store_false",
                        help="--enforceContacts holds the nodes on the mid-surfaces; "
                             "by default it keeps the contact thickness (half the "
                             "node's plus half the facet's, as the penetration check "
                             "measures it) on top of the offset")
    clear = parser.add_argument_group(
        "clearance postprocessing",
        "Keep the kriged parts out of obstacle parts you name, after the morph. "
        "This is the *local* counterpart to --enforceContacts: it needs no "
        "*CONTACT_* card, only the part ids the kriged region might run into -- the "
        "usual case for an HBM ligament and the bone beside it. Enabled by giving "
        "--obstacleParts.")
    clear.add_argument("--obstacleParts", action="append", default=[], metavar="IDS",
                       help="one obstacle: comma-separated part id(s) whose surface "
                            "the kriged parts must stay out of. Repeat the flag for "
                            "further obstacles.")
    clear.add_argument("--clearance", type=float, default=0.0,
                       help="gap to keep from the obstacle surfaces, in model length "
                            "units (default 0, i.e. rest on them)")
    clear.add_argument("--clearanceFromThickness", action="store_true",
                       help="add the FE half-thickness sum to --clearance (shell "
                            "parts only; a node the deck gives no thickness keeps "
                            "--clearance alone and is reported)")
    clear.add_argument("--attachmentTransition", type=float, default=0.0, metavar="LEN",
                       help="ramp the clearance up from 0 at the attachment to its "
                            "full value over LEN of geodesic distance along the mesh "
                            "(default 0, no ramp). The attachment is the kriged "
                            "parts' interface with the rest of the model -- the same "
                            "nodes the morph is anchored on -- and it never moves. "
                            "Set this wherever nearness to the obstacle is anatomy "
                            "rather than penetration, as at a ligament insertion.")
    clear.add_argument("--activationBand", type=float, default=0.0, metavar="LEN",
                       help="hold nodes already within LEN of their clearance limit, "
                            "so the relaxation cannot press them in (default 0)")
    clear.add_argument("--relaxIterations", type=int, default=20, metavar="N",
                       help="Jacobi sweeps spreading each pass's correction over the "
                            "mesh (default 20; 0 projects nodes independently, which "
                            "is what makes spikes)")
    clear.add_argument("--maxStep", type=float, default=None, metavar="LEN",
                       help="cap how far a node may move in one pass (default: no cap)")
    clear.add_argument("--clearanceMaxIter", type=int, default=20, metavar="N",
                       help="give up after N correction passes (default 20); a run "
                            "that hits this is reported as not converged")
    clear.add_argument("--minJacobian", type=float, default=None, metavar="J",
                       help="refuse the result if a corrected solid ends below this "
                            "scaled Jacobian (default: measure and report, judge "
                            "nothing)")
    clear.add_argument("--maxEdgeChange", type=float, default=None, metavar="F",
                       help="refuse the result if an edge length changes by more "
                            "than this fraction (default: measure and report only)")
    parser.add_argument("-o", "--output", required=True, type=Path,
                        help="output keyword file to write")
    parser.add_argument("--onlySmoothed", action="store_true",
                        help="write only the kriged parts (their elements plus the nodes "
                             "they reference, with the morphed coordinates) instead of "
                             "the full deformed model")
    debug = parser.add_argument_group("edge-graph debugging")
    debug.add_argument("--debugEdgePath", metavar="NID_A,NID_B",
                       help="debug the edge_graph distance instead of morphing: compute "
                            "the shortest mesh-edge path between two node ids, write it "
                            "as *ELEMENT_PLOTEL line elements to --output, and report "
                            "its length vs the straight-line distance. Scoped to "
                            "--parts if given, else the whole model.")
    debug.add_argument("--smoothPath", type=int, default=0, metavar="N",
                       help="with --debugEdgePath, also write an N-iteration smoothed "
                            "path (Laplacian, ends fixed) and report its length, to see "
                            "if smoothing the zig-zag gives a more realistic distance")
    return parser.parse_args(argv)


def _add_plotel_path(deck, nodes, coords, *, eid_start: int = 1, nid_start=None) -> int:
    """Append the node-list ``nodes`` to ``deck`` as a *ELEMENT_PLOTEL polyline.

    The path nodes are written as ``*NODE`` cards with their coordinates so the file
    is self-contained (viewable on its own, not only overlaid on the model). With
    ``nid_start`` fresh node ids are used starting there (for a path whose points have
    moved off the mesh, e.g. a smoothed one); otherwise the given ``nodes`` ids are
    reused (the path lies on existing model nodes). Returns the next free element id.
    """
    from HBMToolbox.DynaParser.core.table import TableBody
    from HBMToolbox.DynaParser.keywords.element import ElementPlotelKeyword

    nids = ([int(n) for n in nodes] if nid_start is None
            else list(range(int(nid_start), int(nid_start) + len(nodes))))
    # One batch rather than a call per node: add_node() regrows the *NODE table's
    # columns every time, so a loop over it is quadratic in the path length.
    # Passed as (nid, xyz) PAIRS, not a {nid: xyz} dict -- a closed path repeats
    # its first node, and a dict would silently collapse that row.
    deck.add_nodes([(nid, [float(c) for c in xyz])
                    for nid, xyz in zip(nids, coords, strict=True)])
    eids = list(range(eid_start, eid_start + len(nids) - 1))
    table = TableBody.from_columns(
        ElementPlotelKeyword.FIELDS,
        {"eid": eids, "n1": nids[:-1], "n2": nids[1:]})
    deck.add(ElementPlotelKeyword("*ELEMENT_PLOTEL", table))
    return eids[-1] + 1 if eids else eid_start


def _debug_edge_path(args) -> int:
    """Handle --debugEdgePath: trace the edge-graph shortest path between two nodes,
    write it as PLOTEL line elements, and report the distance (no morphing)."""
    from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker, read
    from HBMToolbox.Tools import edge_graph_path

    def status(msg: str) -> None:
        print(msg, flush=True)

    try:
        a, b = (int(tok) for tok in args.debugEdgePath.split(","))
    except ValueError:
        raise SystemExit("--debugEdgePath expects two node ids, "
                         "e.g. --debugEdgePath 12,7345") from None
    parts = [pid for group in _part_groups(args.parts) for pid in group] or None

    status(f"reading {args.model} ...")
    model = read(args.model)
    over = "the whole model" if parts is None else f"parts {parts}"
    status(f"building edge graph over {over} ...")
    path = edge_graph_path(model, a, b, parts=parts, log=status)
    print(f"edge-graph path {a} -> {b}: {len(path)} node(s) along "
          f"{'the whole model' if parts is None else f'parts {parts}'}")
    print(f"  edge-graph distance: {path.distance:.6g}")
    print(f"  straight-line:       {path.straight_distance:.6g}  "
          f"(ratio {path.distance / path.straight_distance:.3f})")

    status("writing PLOTEL path ...")
    out = Deck()
    out.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    next_eid = _add_plotel_path(out, path.nodes, path.coordinates)
    if args.smoothPath > 0:
        smooth = path.smoothed(iterations=args.smoothPath)
        print(f"  smoothed ({args.smoothPath} it.): {smooth.distance:.6g}  "
              f"(ratio {smooth.distance / path.straight_distance:.3f})")
        # the smoothed points leave the mesh, so give them their own node ids just
        # past the model's highest id (keeping them within the 8-digit *NODE field)
        node_ids, _ = model.geometry.node_coordinate_table()
        _add_plotel_path(out, smooth.nodes, smooth.coordinates,
                         eid_start=next_eid, nid_start=int(node_ids.max()) + 1)
    out.add(EndMarker.from_block("*END", "*END", []))
    out.write(args.output)
    print(f"wrote PLOTEL path to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.debugEdgePath:
        return _debug_edge_path(args)
    if not args.parts:
        raise SystemExit("at least one -p/--parts group is required (or use --debugEdgePath)")
    if args.target is None:
        raise SystemExit("-t/--target is required (or use --debugEdgePath)")

    groups = _part_groups(args.parts)

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import morph_to_target

    model = read(args.model)
    target = read(args.target)          # only its nodal coordinates are used
    try:
        report = morph_to_target(
            model, target, groups, use_tied=args.useTiedContacts,
            control_nodes=_node_ids(args.controlPoints),
            kernel=args.kernel, drift=args.drift, nugget=args.nugget, scale=args.scale,
            distance=args.distance, decimate=args.decimate,
            enforce_contacts=args.enforceContacts, substeps=args.substeps,
            contact_tol=args.contactTol, contact_offset=args.contactOffset,
            contact_thickness=args.contactThickness,
            obstacles=_part_groups(args.obstacleParts), clearance=args.clearance,
            clearance_from_thickness=args.clearanceFromThickness,
            attachment_transition=args.attachmentTransition,
            activation_band=args.activationBand, relax_iterations=args.relaxIterations,
            max_step=args.maxStep, clearance_max_iter=args.clearanceMaxIter,
            min_jacobian=args.minJacobian, max_edge_change=args.maxEdgeChange,
            verbose=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(report.text())

    clearance = report.clearance
    if clearance is not None and not clearance.converged:
        # Not a warning to scroll past: the mesh is mid-correction, and writing it
        # out as if it were finished is how a penetrating model reaches the solver.
        raise SystemExit(
            "clearance did not converge -- the written model would still penetrate. "
            "Raise --clearanceMaxIter, or lower --clearance / --maxStep.")
    if clearance is not None and clearance.breaches:
        # Cleared the obstacles by ruining the elements. The caller said where that
        # line is, so this is their answer, not a judgement call made here.
        raise SystemExit(
            "clearance met its obstacles but breached a stated quality limit:\n  "
            + "\n  ".join(clearance.breaches))

    if args.onlySmoothed:
        # a self-contained sub-deck of just the kriged parts: their elements + nodes
        # (with the morphed coordinates) and the cards those need.
        kriged_parts = sorted({pid for group in groups for pid in group})
        out = model.reduce(parts=kriged_parts)
        out.write(args.output, section_comments=True)
        print(f"wrote {args.output}: part(s) {kriged_parts} only — "
              f"{len(out.get_nodes())} node(s)")
    else:
        model.write(args.output, section_comments=True)
        print(f"wrote {args.output} (full model)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
