"""HBMToolbox.Results.links: the ids of some parts' elements and nodes, and which
entities of a binout branch they pick."""

from __future__ import annotations

import numpy as np
from HBMToolbox.GlView.model import HEXAHEDRON, QUAD, SHELL, SOLID, Builder
from HBMToolbox.Results.links import PartLinks


def _model():
    """Part 10: one hexahedron (eid 100, nodes 11..18); part 20: one quad shell
    (eid 7, nodes 17, 18, 19, 20); part 30: a shell (eid 8) on nodes 21..24."""
    points = np.zeros((14, 3))
    builder = Builder(points, node_ids=np.arange(11, 25))
    builder.add(HEXAHEDRON, [[0, 1, 2, 3, 4, 5, 6, 7]], part_id=10, element_ids=[100],
                family=SOLID)
    builder.add(QUAD, [[6, 7, 8, 9]], part_id=20, element_ids=[7], family=SHELL)
    builder.add(QUAD, [[10, 11, 12, 13]], part_id=30, element_ids=[8], family=SHELL)
    return builder.finish()


def test_elements_and_nodes_of_the_selected_parts():
    links = PartLinks([20, 10, 20], _model())
    assert links.parts.tolist() == [10, 20]
    assert links.element_ids("solid").tolist() == [100]
    assert links.element_ids("shell").tolist() == [7]
    assert links.element_ids("beam").tolist() == []
    assert links.node_ids().tolist() == list(range(11, 21))


def test_the_entities_a_branch_shows():
    links = PartLinks([20], _model())
    assert links.wanted(("matsum",)).tolist() == [20]
    assert links.mask(("matsum",), [10, 20, 30]).tolist() == [False, True, False]
    assert links.mask(("elout", "shell"), [8, 7]).tolist() == [False, True]
    assert links.mask(("elout", "solid"), [100]).tolist() == [False]
    assert links.mask(("nodout",), [16, 17, 20, 21]).tolist() == [False, True, True, False]
    assert links.wanted(("glstat",)) is None
    assert not links.mask(("glstat",), [1]).any()


def test_without_a_mesh_only_matsum_is_told():
    links = PartLinks([20])
    assert not links.has_mesh
    assert links.mask(("matsum",), [20, 21]).tolist() == [True, False]
    assert links.wanted(("elout", "shell")).size == 0
    assert links.wanted(("nodout",)).size == 0


def test_the_parts_a_branch_has_entities_of():
    links = PartLinks([10, 20, 30], _model())
    assert links.parts_in(("matsum",), [20, 99]) == [20]
    assert links.parts_in(("elout", "shell"), [7, 8]) == [20, 30]
    assert links.parts_in(("elout", "thickshell"), [7]) == []
    assert links.parts_in(("nodout",), [18]) == [10, 20]
    assert links.parts_in(("glstat",), [1]) == []


def test_many_parts_include_empty_parts_and_group_matching_cells():
    links = PartLinks([1, 2, 3, 4, 10, 20, 30, 40, 50], _model())
    assert links.element_ids("solid").tolist() == [100]
    assert links.element_ids("shell").tolist() == [7, 8]
    assert links.node_ids().tolist() == list(range(11, 25))
    assert links.parts_in(("elout", "shell"), [7, 8]) == [20, 30]
