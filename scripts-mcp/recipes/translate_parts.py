"""Move parts by an offset vector, in model units.

Parameters
----------
parts : list of int
    Part ids.
offset : list of float
    ``[dx, dy, dz]``.

Moves every node the parts' elements use. A node shared with a part not in
the list moves too, and that part is stretched; the count of such nodes is
printed, and the change check names the parts.
"""


def run(deck, *, parts, offset):
    nodes = _nodes(deck, parts)
    deck.translate([float(v) for v in offset], node_ids=sorted(nodes))
    print(f"moved {len(nodes)} node(s) by {list(offset)}")
    _shared(deck, parts, nodes)


def _nodes(deck, parts):
    missing = [p for p in parts if deck.part(int(p)) is None]
    if missing:
        raise SystemExit(f"no such part(s): {missing}")
    return {int(n) for p in parts for n in deck.get_part_nodes(int(p))}


def _shared(deck, parts, nodes):
    chosen = {int(p) for p in parts}
    others = [kw.pid for kw in deck.parts if kw.pid not in chosen]
    if not others:
        return
    import numpy as np

    nids, _ = deck.graph.part_node_pairs(others)
    shared = np.intersect1d(np.fromiter(nodes, dtype=np.int64), nids)
    if len(shared):
        print(f"note: {len(shared)} of these node(s) also belong to other parts, "
              "which are stretched")
