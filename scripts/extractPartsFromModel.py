#!/usr/bin/env python3
"""Report the dependencies of a set of parts/elements in an LS-DYNA keyword deck.

Usage
-----
    python scripts/extractPartsFromModel.py MODEL.k --part 3 --part 5
    python scripts/extractPartsFromModel.py MODEL.k -p 3,5,100 -o ribs.k
    python scripts/extractPartsFromModel.py MODEL.k --part-set 200 -o ribs.k
    python scripts/extractPartsFromModel.py MODEL.k --element 10,20 -o ribs.k

The seed is given by ``--part`` (ids), ``--part-set`` (``*SET_PART`` ids, expanded
to their member parts), ``--element`` (element ids) and/or ``--element-set``
(shell/solid set ids). For the requested parts this prints two dependency
directions:

* **referenced (downward)** -- the entities each part *points at*: its
  ``*SECTION`` / ``*MAT`` / ``*HOURGLASS``, the elements that belong to it and
  the nodes those elements use.
* **referenced-by (upward)** -- the entities that *point at* the parts: part
  sets, node sets and element sets that contain the parts' parts/nodes/elements,
  ``*CONTACT`` surfaces defined on them, and other keywords that name a part id
  (``*CONSTRAINED_*``, ``*DAMPING_PART_STIFFNESS``, ...).

With ``-o/--output`` the *reduced model* is written to a new keyword file. The
extraction itself lives in the library (:meth:`Deck.reduce` /
:class:`~HBMToolbox.DynaParser.model.reduce.ModelReducer`); this script only
parses the seed, prints the dependency report and calls ``deck.reduce(...)``.
The reduced deck is self-contained -- it carries both the downstream
dependencies the seed needs to be valid and the upstream referrers (sets,
contacts, cross sections, coordinate systems, dampings) that resolve entirely
within it.

The upward half is :func:`HBMToolbox.Tools.part_references`, which reads the
library's id-reference declarations -- every keyword whose ids are declared is
searched, one level of sets is followed (a contact on a part set holding the
part), and what could not be searched is named.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script without an editable install (see the sibling
# extractInjuries.py): put the repo root on sys.path so HBMToolbox imports. The
# library itself (and numpy) is imported lazily in main(), so --help and arg
# errors stay cheap.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _int_ids(text: str) -> list[int]:
    """Parse a ``--part`` / ``--element`` value (``"3,5"`` or ``"3 5"``) into ids."""
    ids = [int(token) for token in text.replace(",", " ").split()]
    if not ids:
        raise argparse.ArgumentTypeError("expected at least one id")
    return ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="LS-DYNA keyword deck to read")
    parser.add_argument("-p", "--part", action="append", default=[], type=_int_ids,
                        dest="parts", metavar="PID[,PID...]",
                        help="part id(s) to inspect (repeat the flag or comma-separate)")
    parser.add_argument("-s", "--part-set", action="append", default=[], type=_int_ids,
                        dest="part_sets", metavar="SID[,SID...]",
                        help="*SET_PART id(s); the parts they contain are inspected "
                             "(combined with any --part)")
    parser.add_argument("-e", "--element", action="append", default=[], type=_int_ids,
                        dest="elements", metavar="EID[,EID...]",
                        help="element id(s) to seed the reduced model with")
    parser.add_argument("--element-set", action="append", default=[], type=_int_ids,
                        dest="element_sets", metavar="SID[,SID...]",
                        help="shell/solid *SET_* id(s) to seed the reduced model with")
    parser.add_argument("-o", "--output", metavar="FILE",
                        help="write the self-contained reduced model to this keyword file")
    args = parser.parse_args(argv)
    if not (args.parts or args.part_sets or args.elements or args.element_sets):
        parser.error("at least one of --part / --part-set / --element / --element-set is required")
    return args


def parts_in_set(deck, sid: int) -> list[int]:
    """The part ids contained in ``*SET_PART`` ``sid``.

    :meth:`Deck.evaluate_set` resolves whichever spelling the deck used (``_LIST``,
    ``_GENERAL``, ``_COLUMN``, ...), so the script does not have to know.
    """
    part_set = deck.evaluate_set(sid, "part")
    if part_set is None:
        raise SystemExit(f"error: part set {sid} not found")
    return [int(pid) for pid in part_set.ids]


# -- downward: what each part references --------------------------------------- #

def part_mesh(deck, pids: set[int]):
    """Return ``(element_ids, node_ids, {keyword_name: count})`` for the parts."""
    return deck.graph.part_mesh(pids)


def part_attributes(deck, pid: int) -> list[str]:
    """Human-readable ``*SECTION`` / ``*MAT`` / ``*HOURGLASS`` lines for a part."""
    graph = deck.graph
    part = graph.parts[pid]
    lines: list[str] = []
    section = graph.section_of_part(pid)
    if section is not None:
        lines.append(f"section   {part['secid']}  ({section.name})")
    material = graph.material_of_part(pid)
    if material is not None:
        lines.append(f"material  {part['mid']}  ({material.name})")
    hourglass = graph.hourglass_of_part(pid)
    if hourglass is not None:
        lines.append(f"hourglass {part['hgid']}  ({hourglass.name})")
    if part.get("eosid"):
        lines.append(f"eosid     {part['eosid']}")
    return lines


# -- CLI ----------------------------------------------------------------------- #

def _reduced_summary(reduced) -> str:
    """A one-line tally of the reduced deck's contents."""
    n_elem = sum(len(kw.table) for kw in reduced.keywords
                 if kw.name.upper().startswith("*ELEMENT"))
    n_node = sum(len(kw.table) for kw in reduced.keywords
                 if kw.name.upper().startswith("*NODE"))
    n_curves = len(reduced.filter("*DEFINE_CURVE")) + len(reduced.filter("*DEFINE_TABLE"))
    n_sets = sum(kw.name.upper().startswith("*SET_") for kw in reduced.keywords)
    n_contacts = len(reduced.filter("*CONTACT"))
    n_xsec = len(reduced.filter("*DATABASE_CROSS_SECTION"))
    n_params = len(reduced.parameters.names())
    return (f"{len(reduced)} keywords, {n_elem} elements, {n_node} nodes, "
            f"{n_curves} curves/tables, {n_sets} sets, {n_contacts} contacts, "
            f"{n_xsec} cross-sections, {n_params} parameters")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    from HBMToolbox import DynaParser  # deferred: keep --help / arg errors cheap

    deck = DynaParser.read(args.model)
    graph = deck.graph

    # Explicit --part ids plus the parts of every --part-set, de-duplicated in order.
    set_ids = [sid for group in args.part_sets for sid in group]
    requested = [pid for group in args.parts for pid in group]
    for sid in set_ids:
        requested.extend(parts_in_set(deck, sid))
    requested = list(dict.fromkeys(requested))
    elements = [eid for group in args.elements for eid in group]
    element_sets = [sid for group in args.element_sets for sid in group]

    present = [pid for pid in requested if pid in graph.parts]
    missing = [pid for pid in requested if pid not in graph.parts]
    print(f"Model: {args.model}  ({len(deck)} keywords)")
    if set_ids:
        print(f"Part sets: {', '.join(map(str, set_ids))}")
    if requested:
        print(f"Requested parts: {', '.join(map(str, requested))}"
              + (f"   (not found: {', '.join(map(str, missing))})" if missing else ""))
    if elements:
        print(f"Seed elements: {', '.join(map(str, elements))}")
    if element_sets:
        print(f"Seed element sets: {', '.join(map(str, element_sets))}")
    if not present and not elements and not element_sets:
        print("None of the requested parts exist in the deck.")
        return 1

    if present:
        pids = set(present)
        eids, nids, by_type = part_mesh(deck, pids)

        print("\n== referenced (downward) ==")
        for pid in present:
            part = graph.parts[pid]
            title = f' "{part.title}"' if getattr(part, "title", "") else ""
            print(f"\nPart {pid}{title}")
            for line in part_attributes(deck, pid):
                print(f"  {line}")
        mesh = "  ".join(f"{name}:{count}" for name, count in by_type.items()) or "(none)"
        print(f"\nElements of the parts: {len(eids)}  [{mesh}]")
        print(f"Nodes used by those elements: {len(nids)}")

        print("\n== referenced-by (upward) ==")
        from HBMToolbox.Tools import part_references

        refs = part_references(deck, present)
        groups = (("sets", refs.sets), ("direct", refs.direct), ("via sets", refs.via_sets))
        if not any(group for _, group in groups):
            print("  (nothing references these parts)")
        for title, group in groups:
            for ref in group:
                print(f"  {title:8}  {ref}")
        for skip in refs.skipped:
            print(f"  not searched -- {skip}")

    if args.output:
        reduced = deck.reduce(parts=present or None, elements=elements or None,
                              element_sets=element_sets or None)
        reduced.write(args.output)
        print(f"\nWrote reduced model to {args.output}  ({_reduced_summary(reduced)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
