"""Rotate parts about an axis through a centre point, by an angle in degrees.

Parameters
----------
parts : list of int
    Part ids.
axis : list of float
    The rotation axis ``[ax, ay, az]`` (any length).
angle : float
    Degrees, right-handed about ``axis``.
center : list of float
    A point on the axis (default the origin).

Moves every node the parts' elements use; nodes shared with other parts move
too, and those parts are stretched (the count is printed).
"""

import math
import runpy
from pathlib import Path

_shared = runpy.run_path(str(Path(__file__).with_name("translate_parts.py")))


def run(deck, *, parts, axis, angle, center=(0.0, 0.0, 0.0)):
    nodes = _shared["_nodes"](deck, parts)
    deck.rotate(angle=math.radians(float(angle)), axis=[float(v) for v in axis],
                center=[float(v) for v in center], node_ids=sorted(nodes))
    print(f"rotated {len(nodes)} node(s) by {angle} deg about {list(axis)} "
          f"through {list(center)}")
    _shared["_shared"](deck, parts, nodes)
