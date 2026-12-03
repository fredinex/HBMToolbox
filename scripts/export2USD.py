#!/usr/bin/env python3
"""Export an LS-DYNA model surface to an OpenUSD stage (for NVIDIA Omniverse).

Usage
-----
    # static, part-coloured surface
    python scripts/export2USD.py -i model.k -o model.usdc

    # with d3plot deformation as time-sampled points
    python scripts/export2USD.py -i model.k -d run/d3plot -o model.usdc

    # colour the surface by nodal maximum principal strain (animated)
    python scripts/export2USD.py -i model.k -d run/d3plot --strain -o strain.usdc

    # only selected parts
    python scripts/export2USD.py -i model.k --parts 1,2,5 -o parts.usdc

    # no model deck: surface the d3plot's own mesh
    python scripts/export2USD.py -d run/d3plot -o model.usdc

Open the result in Omniverse or ``usdview``. Prefer a ``.usdc`` (binary) output for
anything animated -- ``.usda`` is ASCII and runs many times larger and slower.
Each part is a mesh with a colour from its PRIMER ``$PR_PART_COL`` code, nested
under an Xform per collection (from the deck's ``*GROUP`` definitions, else one
per part). With ``-d`` the FE deformation plays back on the timeline (time-sampled
point positions), one d3plot state per frame at ``--fps`` states/second.

The model deck (``-i``) and the d3plot (``-d``) are each optional, but at least
one is required. When a deck is given the surface is built from **its** nodes and
elements (so a deck smaller than the d3plot exports only its own parts, with the
deformation extracted from the d3plot by node id); when only a d3plot is given the
surface is reconstructed from the d3plot's own mesh instead.

Referencing this stage (Omniverse *Create - Xform - Add Reference*) rather than
opening it directly discards its timeline: ``startTimeCode`` / ``endTimeCode`` /
``timeCodesPerSecond`` are root-layer-only metadata and do not compose through a
reference. The host stage's own timeline applies, so widen its frame range to
cover the exported states (0 .. n_states-1) or the animation stops early.

With ``--strain`` the surface is instead coloured by the nodal maximum principal
strain (the element strain tensor averaged onto the nodes, then the first
principal value) -- a smooth, animated field written as a jet-mapped
``displayColor`` plus the raw ``primvars:maxPrincipalStrain`` scalar. This needs
``-d`` and a d3plot with strain output (``*DATABASE_EXTENT_BINARY`` STRFLG=1).
A vertex the d3plot has no strain for is grey, and ``NaN`` in the raw scalar.
"""

from __future__ import annotations

import argparse

import numpy as np
from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import SurfaceMesh, export_usd, stderr_progress
from HBMToolbox.Tools.report import skip_lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", default=None,
                        help="LS-DYNA keyword deck (optional if -d is given)")
    parser.add_argument("-o", "--output", required=True,
                        help="output stage (.usdc/.usd binary, .usda ASCII)")
    parser.add_argument("-d", "--d3plot", default=None,
                        help="d3plot to animate the surface; also the geometry "
                             "source when no -i deck is given")
    parser.add_argument("--parts", default=None,
                        help="comma-separated part ids to export (default: all)")
    parser.add_argument("--up", default="Z", choices=["Y", "Z"], help="stage up axis")
    parser.add_argument("--fps", type=float, default=24.0,
                        help="playback rate: d3plot states per second (default: 24)")
    parser.add_argument("--strain", action="store_true",
                        help="colour by nodal maximum principal strain (needs -d)")
    parser.add_argument("--engineering-shear", action="store_true",
                        help="treat d3plot strain shear terms as engineering (gamma/2)")
    parser.add_argument("--range", default=None, metavar="LO,HI",
                        help="fix the strain colour scale (default: auto from data)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    parts = [int(p) for p in args.parts.split(",")] if args.parts else None

    if not args.input and not args.d3plot:
        raise SystemExit("provide a model deck (-i), a d3plot (-d), or both")
    if args.strain and not args.d3plot:
        raise SystemExit("--strain needs a d3plot (pass -d)")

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
    n_groups = len([g for g in deck.groups]) if hasattr(deck, "groups") else 0
    grouping = f"{n_groups} *GROUP collection(s)" if n_groups else "one collection per part"
    print(f"surface: {mesh.n_vertices} vertices, {mesh.n_faces} faces, "
          f"{len(mesh.parts)} part(s); {grouping}")
    for line in skip_lines(mesh.skipped, prefix="    not on the surface -- "):
        print(line)

    states = times = None
    vertex_values = value_name = value_range = None
    if d3 is not None:
        print(f"reading {d3.n_states} state(s) from {args.d3plot}", flush=True)
        states = [(d3.node_ids, d3.node_coordinates_at(s))
                  for s in stderr_progress(range(d3.n_states), d3.n_states, "reading states")]
        times = d3.times
        if args.strain:
            from HBMToolbox.Tools import nodal_max_principal_strain
            vertex_values, covered = nodal_max_principal_strain(
                mesh, d3, engineering_shear=args.engineering_shear, with_coverage=True)
            if not covered.all():
                # NaN is "no value" to export_usd: grey, and out of the auto range
                for values in vertex_values:
                    values[~covered] = np.nan
                print(f"    {int((~covered).sum())} vertex/vertices have no strain in "
                      "the d3plot and are coloured grey")
            value_name = "maxPrincipalStrain"
            if args.range:
                lo, hi = (float(x) for x in args.range.split(","))
                value_range = (lo, hi)
            lo = min(float(np.nanmin(v, initial=np.inf)) for v in vertex_values)
            hi = max(float(np.nanmax(v, initial=-np.inf)) for v in vertex_values)
            print(f"nodal max principal strain: data range [{lo:.4g}, {hi:.4g}]"
                  + (f", scaled to {value_range}" if value_range else ""))

    # pass the deck (not the mesh) so *GROUP collections are picked up; the mesh
    # is passed too so the strain vertex values line up with its vertex order.
    print(f"writing {args.output} ...", flush=True)
    path = export_usd(deck, args.output, states=states, times=times, parts=parts,
                      mesh=mesh, vertex_values=vertex_values, value_name=value_name,
                      value_range=value_range, up_axis=args.up, fps=args.fps,
                      progress=True)
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
