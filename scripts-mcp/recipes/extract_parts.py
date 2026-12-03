"""Make parts a self-contained model of their own (their mesh, sections, materials, sets).

Parameters
----------
parts : list of int
    Part ids.

The new version *is* that sub-deck -- check it, then write_result writes it;
undo goes back to the whole model. It carries what the parts need and the
sets, contacts and constraints that lie entirely within them. Control and
database cards (*CONTROL_*, *DATABASE_*) stay behind: they usually live in an
include file of their own, which the user adds to the extracted model.
"""


def run(deck, *, parts):
    missing = [p for p in parts if deck.part(int(p)) is None]
    if missing:
        raise SystemExit(f"no such part(s): {missing} -- the run fails and makes no version")
    sub = deck.reduce(parts=[int(p) for p in parts])
    print(f"the model is now {len(sub.parts)} part(s), {len(sub.get_nodes())} node(s) "
          f"(was {len(deck.parts)} part(s)); write_result writes it")
    return sub
