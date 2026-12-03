"""List what depends on parts: their elements, sets holding them, and everything that uses those.

Parameters
----------
parts : list of int
    Part ids.
limit : int
    At most this many lines per group (default 20).

Changes nothing. Ask this before deleting, renumbering or replacing parts: a
contact on a part set, a boundary condition on a node set of the part's
nodes, an assembly, a rigid-body merge all show up. Keywords the reader could
not parse are named as not searched.
"""

from HBMToolbox.Tools import part_references


def run(deck, *, parts, limit=20):
    print(part_references(deck, [int(p) for p in parts]).text(top=int(limit)))
