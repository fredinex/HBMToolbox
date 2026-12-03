"""List the parts whose title matches a pattern, with section, material and size.

Parameters
----------
pattern : str
    A regular expression, matched case-insensitively anywhere in the title
    (``"rib"``, ``"^r_femur"``, ``"skull|cranium"``).
limit : int
    At most this many rows (default 50); the total is always printed.

Changes nothing. Titles are free text: check the list before acting on it --
``"rib"`` also matches ``"cribriform"``.
"""

import re


def run(deck, *, pattern, limit=50):
    rx = re.compile(pattern, re.IGNORECASE)
    hits = [p for p in deck.parts if rx.search(p.title or "")]
    print(f"{len(hits)} part(s) match {pattern!r}")
    for p in hits[:limit]:
        n = len(deck.get_part_elements(p.pid))
        if getattr(p, "plies", None) is not None:          # *PART_COMPOSITE: layers
            mats = ", ".join(f"{m} {type(deck.material(m)).__name__}"
                             for m in p.material_ids)
            print(f"{p.pid}\t{p.title}\tcomposite, {len(p.plies)} layer(s)"
                  f"\t{mats or '-'}\t{n} element(s)")
            continue
        sec, mat = deck.section(p.secid), deck.material(p.mid)
        print(f"{p.pid}\t{p.title}\t{type(sec).__name__ if sec else '-'}"
              f"\t{type(mat).__name__ if mat else '-'}\t{n} element(s)")
    if len(hits) > limit:
        print(f"... {len(hits) - limit} more")
