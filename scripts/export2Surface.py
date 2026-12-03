#!/usr/bin/env python3
"""Export an LS-DYNA model's part surface to STL, OBJ or an LS-DYNA deck.

Usage
-----
    python scripts/export2Surface.py -i model.k -o surface.stl
    python scripts/export2Surface.py -i model.k -o surface.obj --parts 1,2,5
    python scripts/export2Surface.py -i model.k -o surface_shells.k

The surface is the shell elements plus the free faces of the solid elements. OBJ
preserves quads and groups faces by part (with a sibling ``.mtl`` for part
colours); STL is triangulated; ``.k`` writes an LS-DYNA keyword deck of the
surface as shell elements (each part keeps its name and colour). The format is
taken from the output suffix.
"""

from __future__ import annotations

import argparse

from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import SurfaceMesh, export_surface
from HBMToolbox.Tools.report import skip_lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", required=True, help="LS-DYNA keyword deck")
    parser.add_argument("-o", "--output", required=True,
                        help="output file (.stl / .obj / .k)")
    parser.add_argument("--parts", default=None,
                        help="comma-separated part ids to export (default: all)")
    parser.add_argument("--ascii", action="store_true",
                        help="write ASCII STL instead of binary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    parts = [int(p) for p in args.parts.split(",")] if args.parts else None

    deck = read(args.input)
    mesh = SurfaceMesh.from_deck(deck, parts=parts)
    print(f"surface: {mesh.n_vertices} vertices, {mesh.n_faces} faces, "
          f"{len(mesh.parts)} part(s)")
    for line in skip_lines(mesh.skipped, prefix="    not on the surface -- "):
        print(line)

    kwargs = {"binary": not args.ascii} if args.output.lower().endswith(".stl") else {}
    path = export_surface(deck, args.output, parts=parts, **kwargs)
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
