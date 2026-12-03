"""Renumber ids of one kind (or all) by adding an offset, everywhere they are used.

Parameters
----------
offset : int
    Added to every non-zero id of the kind(s).
kinds : list of str
    Id kinds, lower case: ``"node"``, ``"part"``, ``"section"``, ``"material"``,
    ``"set_node"``, ... (default: all kinds).

Fails (the run makes no version) when a keyword holds ids the renumbering could
not reach (the report names them). An offset takes no notice of the include
files' label ranges ($PR_MIN_LABEL ...): ids it moves out of them are listed
afterwards -- fit_label_ranges puts them back inside.
"""

from HBMToolbox.DynaParser.model import ids


def run(deck, *, offset, kinds=None):
    report = ids.remap_ids(deck.keywords, ids.offset(int(offset)),
                           kinds=None if kinds is None else set(kinds))
    deck.invalidate_graph()
    counts = ", ".join(f"{n} {k}" for k, n in sorted(report.rewritten.items()))
    print(f"rewritten: {counts or 'nothing'}")
    for outside in deck.ids_outside_label_ranges():
        print(f"outside a label range: {outside}")
    if not report.complete:
        for skip in report.skipped[:20]:
            print(f"not rewritten: {skip}")
        raise SystemExit("some ids could not be renumbered -- the run fails and makes no version")
