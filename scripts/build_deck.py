#!/usr/bin/env python3
"""Build an LS-DYNA keyword deck from scratch and write it out.

Usage
-----
    python scripts/build_deck.py [-o OUTPUT.k] [--section-comments]

This constructs a complete little model in memory -- a title, an elastic
material, eight nodes (a unit cube), a solid part (section + hourglass + one hex
element) and a shell part (its own shell section + one quad skinning the top
face) -- then writes it as a valid deck. With no ``-o`` the deck is printed to
stdout.

It shows the convenience API -- ``deck.set_title`` /
``deck.add_control_termination`` / ``deck.add_material_elastic`` /
``deck.add_solid_section`` / ``deck.add_shell_section`` / ``deck.add_hourglass`` /
``deck.add_part`` create a keyword from its id (and title) and return it, so the
remaining parameters are set as attributes (``mat.e = 210000.0``);
``deck.add_nodes`` adds nodes from a ``{nid: [x, y, z]}`` map and
``deck.add_element_solid`` / ``deck.add_element_shell`` add elements from their
connectivity. Only the bare ``*KEYWORD`` / ``*END`` markers still go through
``deck.add``. Keywords may be added in any order (the writer emits them in
canonical order); ``deck.geometry`` then checks the result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker


def build_deck() -> Deck:
    """Assemble and return a small but complete deck."""
    deck = Deck()

    # --- markers + title ------------------------------------------------
    deck.add(KeywordMarker("*KEYWORD", "*KEYWORD", []))
    deck.set_title("unit cube -- built from scratch")

    # --- termination: 60 ms (the deck is mm/t/s, so time is in seconds) --
    deck.add_control_termination(0.06)

    # --- material: elastic steel (mm, t, s -> MPa) ----------------------
    mat = deck.add_material_elastic(id=1)
    mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3

    # --- section + hourglass control ------------------------------------
    section = deck.add_solid_section(id=1)
    section.elform = 1
    hourglass = deck.add_hourglass(id=1)
    hourglass.ihq, hourglass.qm = 6, 0.1

    # --- part wiring section/material/hourglass together ----------------
    part = deck.add_part(id=1, title="steel cube", secid=1, mid=1, hgid=1)
    part.color = 16711680  # LS-PrePost colour -> $PR_PART_COL 1 16711680

    # --- nodes: the eight corners of a unit cube ------------------------
    deck.add_nodes({
        1: [0.0, 0.0, 0.0], 2: [1.0, 0.0, 0.0], 3: [1.0, 1.0, 0.0], 4: [0.0, 1.0, 0.0],
        5: [0.0, 0.0, 1.0], 6: [1.0, 0.0, 1.0], 7: [1.0, 1.0, 1.0], 8: [0.0, 1.0, 1.0],
    })

    # --- one hex element (eid=1, pid=1, nodes 1..8) ---------------------
    deck.add_element_solid(id=1, pid=1, nodes=[1, 2, 3, 4, 5, 6, 7, 8])

    # --- a shell "skin" on the top face (nodes 5-8): own section + part -
    shell_section = deck.add_shell_section(id=2)
    # Belytschko-Tsay, unit thickness
    shell_section.elform, shell_section.t1, shell_section.nloc = 2, 1.0, 1.0
    deck.add_part(id=2, title="shell skin", secid=2, mid=1, hgid=1)
    deck.add_element_shell(id=2, pid=2, nodes=[5, 6, 7, 8])
    # a second skin quad with an explicit nodal thickness (*ELEMENT_SHELL_THICKNESS)
    deck.add_element_shell(id=3, pid=2, nodes=[5, 6, 7, 8], thickness=[1.25, 1.15, 1.35, 1.25])

    deck.add(EndMarker("*END", "*END", []))
    return deck


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="output file to write (default: print to stdout)")
    parser.add_argument("--section-comments", action="store_true",
                        help="write a $ comment banner before each section")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = build_deck()

    # evaluation layer: confirm the mesh is consistent
    stats = deck.geometry.stats()
    print(f"built deck: {len(deck)} keywords, "
          f"{stats['nodes']} nodes, {stats['elements']} elements", file=sys.stderr)
    if "bounding_box" in stats:
        lo, hi = stats["bounding_box"]
        print(f"bounding box: {lo} -> {hi}", file=sys.stderr)

    text = deck.write_string(section_comments=args.section_comments)
    if args.output is None:
        print(text, end="")
    else:
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
