"""Renumber ids that lie outside their include file's label range into it.

Parameters
----------
files : list of str
    Include file names to fit (default: every file that numbers in a range --
    its own ``$PR_MIN_LABEL`` / ``$PR_MAX_LABEL`` / ``$PR_N_EL_...`` comments,
    or the ones of a file that includes it).

Each id a file defines outside its range gets the lowest free one inside it,
and every reference to it follows (contacts, sets, parts ... everywhere in the
model). An id another file defines too is left and named. Fails (the run makes
no version) when a range has too few free ids left, or a file is not found.
"""


def run(deck, *, files=None):
    found = deck.ids_outside_label_ranges()
    if not found:
        print("every id lies inside its file's label range -- nothing to do")
        return
    wanted = None if files is None else {str(f) for f in files}
    names = sorted({o.include for o in found} if wanted is None else wanted)
    total = 0
    for name in names:
        include = None if name == "the master file" else name
        try:
            keywords = (deck.includes.master.keywords if include is None
                        else deck.includes.by_name(include).keywords)
        except AttributeError:
            raise SystemExit(f"no include file {name!r} -- the run fails and makes "
                             "no version") from None
        try:
            done = deck.renumber_into_range(keywords, include)
        except ValueError as exc:
            raise SystemExit(f"{name}: {exc} -- the run fails and makes no version") \
                from None
        total += done.count
        for kind, mapping in sorted(done.mapping.items()):
            shown = ", ".join(f"{a}->{b}" for a, b in list(mapping.items())[:10])
            more = f" (+{len(mapping) - 10} more)" if len(mapping) > 10 else ""
            print(f"{name}: {len(mapping)} {kind} id(s) renumbered: {shown}{more}")
        for skip in done.skipped[:20]:
            print(f"{name}: left -- {skip}")
    print(f"{total} id(s) renumbered into their file's label range")
    for outside in deck.ids_outside_label_ranges():
        print(f"still outside: {outside}")
