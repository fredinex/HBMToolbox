#!/usr/bin/env python3
"""Export an LS-DYNA model surface to a Blender-importable glTF file.

Usage
-----
    # static, part-coloured surface
    python scripts/export2Blender.py -i model.k -o model.glb

    # with d3plot deformation baked in as animated shape keys
    python scripts/export2Blender.py -i model.k -d run/d3plot -o model.glb

    # only selected parts
    python scripts/export2Blender.py -i model.k --parts 1,2,5 -o parts.glb

    # no model deck: surface the d3plot's own mesh
    python scripts/export2Blender.py -d run/d3plot -o model.glb

Import the result in Blender with ``File > Import > glTF 2.0``. Each part comes in
as its own object with a base colour from the PRIMER ``$PR_PART_COL`` code; with
``-d`` the FE deformation plays back on the timeline (morph-target shape keys).

``.glb`` writes a single binary file; ``.gltf`` writes JSON plus a sibling
``.bin``.

Note: Blender's glTF importer turns the ``*GROUP`` hierarchy into parented Empty
objects, not Collections, so hiding a group in the outliner does not hide its
parts. To import the groups as real, hide-able Collections instead, use
``scripts/import_to_blender.py`` (run inside Blender).

The model deck (``-i``) and the d3plot (``-d``) are each optional, but at least
one is required. When a deck is given the surface is built from **its** nodes and
elements (so a deck smaller than the d3plot exports only its own parts, with the
deformation extracted from the d3plot by node id); when only a d3plot is given the
surface is reconstructed from the d3plot's own mesh instead.
"""

from __future__ import annotations

import argparse

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import SurfaceMesh, export_blender, stderr_progress
from HBMToolbox.Tools.report import skip_lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", default=None,
                        help="LS-DYNA keyword deck (optional if -d is given)")
    parser.add_argument("-o", "--output", required=True, help="output .glb or .gltf")
    parser.add_argument("-d", "--d3plot", default=None,
                        help="d3plot to animate the surface; also the geometry "
                             "source when no -i deck is given")
    parser.add_argument("--parts", default=None,
                        help="comma-separated part ids to export (default: all)")
    parser.add_argument("--scale", type=float, default=0.001,
                        help="uniform scale on the model root "
                             "(default 0.001 = mm -> m for Blender; use 1 to keep mm)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    parts = [int(p) for p in args.parts.split(",")] if args.parts else None

    if not args.input and not args.d3plot:
        raise SystemExit("provide a model deck (-i), a d3plot (-d), or both")

    # Read the d3plot once: it drives the deformation and, when no -i deck is
    # given, also supplies the geometry the surface is built from.
    d3 = None
    if args.d3plot:
        from HBMToolbox.Tools import D3plot
        print(f"reading d3plot {args.d3plot} ...", flush=True)
        d3 = D3plot(args.d3plot)

    if args.input:
        print(f"reading model {args.input} ...", flush=True)
        deck = read(args.input)
    else:
        deck = d3.to_deck(parts)
        print(f"no deck given: surfacing {args.d3plot} "
              f"({len(deck.get_nodes())} nodes, {len(deck.get_parts())} part(s))")

    print("building surface ...", flush=True)
    mesh = SurfaceMesh.from_deck(deck, parts=parts)
    n_groups = len(deck.groups) if hasattr(deck, "groups") else 0
    grouping = (f"{n_groups} *GROUP collection(s)" if n_groups
                else "no *GROUP -> parts at model root")
    print(f"surface: {mesh.n_vertices} vertices, {mesh.n_faces} faces, "
          f"{len(mesh.parts)} part(s); {grouping}; scale {args.scale:g}")
    for line in skip_lines(mesh.skipped, prefix="    not on the surface -- "):
        print(line)

    states = times = None
    if d3 is not None:
        print(f"reading {d3.n_states} state(s) from {args.d3plot}", flush=True)
        states = [(d3.node_ids, d3.node_coordinates_at(s))
                  for s in stderr_progress(range(d3.n_states), d3.n_states, "reading states")]
        times = d3.times

    # pass the deck (not the mesh) so *GROUP collections are picked up
    print(f"writing {args.output} ...", flush=True)
    path = export_blender(deck, args.output, states=states, times=times, parts=parts,
                          scale=args.scale, progress=True)
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
