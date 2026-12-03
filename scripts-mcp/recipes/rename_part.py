"""Give a part a new title (the heading line of its *PART).

Parameters
----------
part : int
    Part id.
title : str
    The new title, at most 70 characters (the *PART heading's width).

Changes only the title; the solver identifies the part by its id.
"""


def run(deck, *, part, title):
    p = deck.part(int(part))
    if p is None:
        raise SystemExit(f"no part {part} -- the run fails and makes no version")
    title = str(title).strip()
    if not title or len(title) > 70:
        raise SystemExit(f"a part title is 1 to 70 characters, not {len(title)} "
                         "-- the run fails and makes no version")
    old, p.title = p.title, title
    print(f"part {p.pid}: {old!r} -> {title!r}")
