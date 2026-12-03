"""``scripts/smoothMesh.py``'s cylinder generator.

The generator had no coverage while its elements were added one call at a time.
That loop is now a single batched ``add_element_shells``, so these tests pin the
mesh it produces -- counts, connectivity and the closing seam -- rather than just
its speed.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "smoothMesh", _ROOT / "scripts" / "smoothMesh.py")
smooth_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smooth_cli)


def _shell_rows(deck):
    """``[(eid, pid, [n1..n4]), ...]`` over every ``*ELEMENT_SHELL`` block."""
    rows = []
    for kw in deck.filter("*ELEMENT_SHELL"):
        cols = kw.table.columns
        for i in range(len(kw.table)):
            rows.append((int(cols["eid"][i]), int(cols["pid"][i]),
                         [int(cols[f"n{j}"][i]) for j in range(1, 5)]))
    return rows


def test_cylinder_node_and_element_counts() -> None:
    n_circ, n_axial = 8, 5
    deck = smooth_cli.create_cylinder(n_circ=n_circ, n_axial=n_axial)
    # one node ring per axial station (the seam is shared, not duplicated)
    nodes = sum(len(kw.table) for kw in deck.filter("*NODE"))
    assert nodes == n_circ * (n_axial + 1)
    rows = _shell_rows(deck)
    assert len(rows) == n_circ * n_axial
    assert [r[0] for r in rows] == list(range(1, n_circ * n_axial + 1))   # eids dense
    assert {r[1] for r in rows} == {1}                                    # all one part


def test_cylinder_connectivity_and_seam() -> None:
    n_circ, n_axial = 6, 2
    deck = smooth_cli.create_cylinder(n_circ=n_circ, n_axial=n_axial, start_nid=1)
    rows = _shell_rows(deck)

    def nid(i, j):
        return 1 + i * n_circ + (j % n_circ)

    # every quad matches the documented counter-clockwise winding
    expected = [[nid(i, j), nid(i, j + 1), nid(i + 1, j + 1), nid(i + 1, j)]
                for i in range(n_axial) for j in range(n_circ)]
    assert [r[2] for r in rows] == expected

    # the last column wraps back onto the first (closed loop, no gap)
    last_in_ring = rows[n_circ - 1][2]
    assert last_in_ring[1] == nid(0, 0) and last_in_ring[2] == nid(1, 0)


def test_cylinder_nodes_lie_on_the_radius() -> None:
    radius, height, n_circ, n_axial = 25.0, 100.0, 12, 4
    deck = smooth_cli.create_cylinder(radius=radius, height=height,
                                      n_circ=n_circ, n_axial=n_axial)
    xyz = deck.geometry.coordinates_of(deck.geometry.node_ids())
    assert all(abs(math.hypot(x, y) - radius) < 1e-9 for x, y, _ in xyz)
    assert abs(min(z for *_, z in xyz)) < 1e-9
    assert abs(max(z for *_, z in xyz) - height) < 1e-9
