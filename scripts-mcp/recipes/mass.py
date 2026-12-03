"""Report mass, centre of gravity and inertia of parts or the whole model.

Parameters
----------
parts : list of int
    Part ids (default: the whole model).
limit : int
    At most this many parts listed, heaviest first (default 20).

Changes nothing. The numbers are in the model's units.
"""

from HBMToolbox.Tools import MassProperties


def run(deck, *, parts=None, limit=20):
    report = MassProperties(deck, parts=None if parts is None else [int(p) for p in parts]).run()
    print(report.summary())
    heaviest = sorted(report.parts.items(), key=lambda kv: kv[1].mass, reverse=True)
    for pid, body in heaviest[:limit]:
        part = deck.part(pid)
        print(f"  {pid}\t{part.title if part else ''}\t{body.mass:.6g}")
