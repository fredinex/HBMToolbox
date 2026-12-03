"""Delete parts, with what belonged to them alone.

Parameters
----------
parts : list of int
    Part ids.

Removes their elements, their *PART cards, their ids in part and element
list sets, and the section, material, hourglass card and nodes no other part
or keyword uses. A contact, constraint or rigid body naming a part directly,
and a *SET_*_GENERATE range covering it, stay: the output lists them as
STILL NAMED -- tell the user; what to do about them is theirs to decide.
Run part_references first to see what refers to the parts. Fails (no
version) on an id with no *PART.
"""


def run(deck, *, parts):
    if not parts:
        raise SystemExit("no parts given -- nothing to delete")
    missing = [p for p in parts if deck.part(int(p)) is None]
    if missing:
        raise SystemExit(f"no such part(s): {missing} -- the run fails and makes no version")
    report = deck.remove_parts([int(p) for p in parts])
    print(report.summary())
    if not report.complete:
        print("NOT COMPLETE: something still names the deleted part(s) -- "
              "tell the user before writing")
