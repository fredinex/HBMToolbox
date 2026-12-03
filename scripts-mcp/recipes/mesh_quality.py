"""Report element quality (Jacobian, warpage, aspect, angles) of parts or the model.

Parameters
----------
parts : list of int
    Part ids (default: every shell and solid part).
limit : int
    At most this many findings printed (default 20); the count is always given.

Changes nothing.
"""

from HBMToolbox.Tools import MeshQuality


def run(deck, *, parts=None, limit=20):
    report = MeshQuality(deck, parts=None if parts is None else [int(p) for p in parts]).run()
    print(report.summary())
    for issue in report.issues[:limit]:
        print(f"  {issue}")
