"""HBMToolbox.Tools.Node2ShellProjector -- project node sets onto a shell part."""

from __future__ import annotations

import numpy as np
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker
from HBMToolbox.Tools import Node2ShellProjector


def _grid_part(deck: Deck, pid: int, n: int, z: float, *, nid0: int, eid0: int) -> None:
    """Add an ``n x n``-quad flat shell grid at height ``z`` as part ``pid``."""
    g = {}
    nid = nid0
    for j in range(n + 1):
        for i in range(n + 1):
            g[(i, j)] = nid
            deck.add_node(nid, [float(i), float(j), z])
            nid += 1
    part = deck.add_part(pid)
    part.secid = 1
    eid = eid0
    for j in range(n):
        for i in range(n):
            deck.add_element_shell(
                eid, pid, [g[(i, j)], g[(i + 1, j)], g[(i + 1, j + 1)], g[(i, j + 1)]])
            eid += 1


def _model_with_patch() -> tuple[Deck, list[int]]:
    """Flat surface part 5 (z=0) and a distorted 3x3 patch part 7 (z=2) above it.

    The patch's interior node (id 205) is pulled to (0.5, 0.5); its four
    neighbours average to (2.0, 2.0). Returns the deck and the patch node ids.
    """
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    _grid_part(deck, 5, 4, 0.0, nid0=1, eid0=1)            # surface over [0,4]^2

    pts = {201: (0, 0), 202: (2, 0), 203: (4, 0), 204: (0, 2), 205: (0.5, 0.5),
           206: (4, 2), 207: (0, 4), 208: (2, 4), 209: (4, 4)}
    for k, (x, y) in pts.items():
        deck.add_node(k, [float(x), float(y), 2.0])
    part = deck.add_part(7)
    part.secid = 1
    for e, quad in enumerate([(201, 202, 205, 204), (202, 203, 206, 205),
                              (204, 205, 208, 207), (205, 206, 209, 208)], 100):
        deck.add_element_shell(e, 7, list(quad))
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck, list(pts)


def test_projects_nodes_onto_surface_with_offset() -> None:
    deck, patch = _model_with_patch()
    proj = Node2ShellProjector(deck).add_nodes(patch).setProjectionPart(5, offset=0.5)
    out = proj.run()

    assert len(proj.projected) == len(patch)
    # every node lands offset above the z=0 surface; x/y of a corner unchanged
    assert all(abs(xyz[2] - 0.5) < 1e-9 for xyz in proj.projected.values())
    assert np.allclose(proj.projected[201], [0.0, 0.0, 0.5])
    # the output deck has the surface part (5), the patch part (7) and re-reads
    assert {5, 7} <= set(out.graph.parts)
    from HBMToolbox import DynaParser
    assert DynaParser.read_string(out.write_string()) is not None


def test_smoothing_reduces_distortion_on_surface() -> None:
    deck, patch = _model_with_patch()
    proj = (Node2ShellProjector(deck)
            .add_nodes(patch)
            .setProjectionPart(5)            # offset 0 -> exactly on the surface
            .addSmoother(30, lam=0.5))
    proj.run()

    interior = proj.projected[205]
    assert abs(interior[2]) < 1e-9                       # stayed on the surface
    assert np.allclose(interior[:2], [2.0, 2.0], atol=1e-3)   # moved to centre
    # boundary nodes are held fixed by the smoother
    assert np.allclose(proj.projected[201], [0.0, 0.0, 0.0])


def test_run_without_part_or_nodes_raises() -> None:
    import pytest

    deck, patch = _model_with_patch()
    with pytest.raises(ValueError, match="projection part"):
        Node2ShellProjector(deck).add_nodes(patch).run()
    with pytest.raises(ValueError, match="no nodes"):
        Node2ShellProjector(deck).setProjectionPart(5).run()


def test_verbose_false_is_silent(capsys) -> None:
    deck, patch = _model_with_patch()
    Node2ShellProjector(deck, verbose=False).add_nodes(patch).setProjectionPart(5).run()
    assert capsys.readouterr().out == ""
