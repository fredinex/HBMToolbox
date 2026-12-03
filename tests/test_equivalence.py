"""HBMToolbox.Tools.NodeEquivalencer -- merge coincident nodes."""

from __future__ import annotations

import numpy as np
from HBMToolbox.DynaParser import Deck, read_string
from HBMToolbox.DynaParser.keywords.set import SetNodeKeyword
from HBMToolbox.Tools import NodeEquivalencer


def _seam_deck() -> Deck:
    """Two quads meeting at x=1, built with duplicate nodes on the seam.

    Plate A uses nodes 1,2,3,4; plate B uses 5,6,7,8 where 5==2 and 6==3.
    """
    deck = Deck()
    deck.add_nodes({
        1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0],
        5: [1, 0, 0], 6: [1, 1, 0], 7: [2, 1, 0], 8: [2, 0, 0],
    })
    deck.add_element_shell(1, 1, [1, 2, 3, 4])
    deck.add_element_shell(2, 1, [5, 6, 7, 8])
    deck.add_part(1)
    return deck


def _shell_conn(deck: Deck) -> list[list[int]]:
    out = []
    for kw in deck.keywords:
        if getattr(kw, "name", "") == "*ELEMENT_SHELL":
            out.extend(kw.connectivity[:, :4].tolist())
    return out


def test_stitches_two_plates_at_the_seam() -> None:
    deck = _seam_deck()
    report = NodeEquivalencer(deck, tol=1e-6).run()
    assert report.merged == 2 and report.groups == 2 and report.complete
    assert report.remap == {5: 2, 6: 3}
    # the duplicate seam nodes are gone; the second plate now uses 2 and 3
    assert sorted(deck.geometry.node_ids().tolist()) == [1, 2, 3, 4, 7, 8]
    assert _shell_conn(deck) == [[1, 2, 3, 4], [2, 3, 7, 8]]


def test_nothing_to_merge_is_a_clean_no_op() -> None:
    deck = Deck()
    deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [2, 0, 0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 1])
    deck.add_part(1)
    report = NodeEquivalencer(deck, tol=1e-6).run()
    assert report.merged == 0 and report.groups == 0 and report.complete
    assert sorted(deck.geometry.node_ids().tolist()) == [1, 2, 3]


def test_tolerance_is_respected() -> None:
    deck = Deck()
    deck.add_nodes({1: [0, 0, 0], 2: [0.02, 0, 0]})     # 0.02 apart
    deck.add_element_shell(1, 1, [1, 2, 2, 2])
    deck.add_part(1)
    assert NodeEquivalencer(deck, tol=0.01).run().merged == 0   # just outside
    assert NodeEquivalencer(deck, tol=0.05).run().merged == 1   # within


def test_transitive_chain_collapses_to_one() -> None:
    # three nodes each within tol of the next, none pairwise across the whole span
    deck = Deck()
    deck.add_nodes({3: [0.0, 0, 0], 1: [0.4, 0, 0], 2: [0.8, 0, 0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 1])
    deck.add_part(1)
    report = NodeEquivalencer(deck, tol=0.5).run()
    assert report.groups == 1 and report.merged == 2
    assert report.remap == {2: 1, 3: 1}                 # survivor is the lowest id
    assert sorted(deck.geometry.node_ids().tolist()) == [1]


def test_coordinate_average_moves_survivor_to_midpoint() -> None:
    deck = Deck()
    deck.add_nodes({1: [0.0, 0, 0], 2: [0.02, 0, 0]})
    deck.add_element_shell(1, 1, [1, 2, 2, 2])
    deck.add_part(1)
    NodeEquivalencer(deck, tol=0.05, coordinate="average").run()
    assert np.allclose(deck.geometry.coordinates_of([1]), [[0.01, 0.0, 0.0]])


def test_keep_leaves_survivor_coordinate_untouched() -> None:
    deck = Deck()
    deck.add_nodes({1: [0.0, 0, 0], 2: [0.02, 0, 0]})
    deck.add_element_shell(1, 1, [1, 2, 2, 2])
    deck.add_part(1)
    NodeEquivalencer(deck, tol=0.05).run()              # coordinate="keep" default
    assert np.allclose(deck.geometry.coordinates_of([1]), [[0.0, 0.0, 0.0]])


def test_set_node_list_is_remapped_and_deduped() -> None:
    deck = _seam_deck()
    deck.add_set_node(9, node_ids=[2, 5, 4])            # 5 will merge into 2
    NodeEquivalencer(deck).run()
    (nset,) = [k for k in deck.keywords if isinstance(k, SetNodeKeyword)]
    assert nset.ids.tolist() == [2, 4]                  # 5->2, the pre-existing 2 kept once


def test_parts_filter_only_considers_selected_parts() -> None:
    deck = Deck()
    # node 10 (part 2) coincides with node 1 (part 1) at the origin
    deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 10: [0, 0, 0]})
    deck.add_element_shell(1, 1, [1, 2, 3, 1])
    deck.add_element_shell(2, 2, [10, 2, 3, 10])
    deck.add_part(1)
    deck.add_part(2)
    # restricted to part 1, node 10 is not a candidate -> no merge
    assert NodeEquivalencer(deck, parts=[1]).run().merged == 0
    # whole model -> 10 merges into 1
    assert NodeEquivalencer(deck).run().remap == {10: 1}


def test_generate_set_naming_a_merged_node_is_reported() -> None:
    deck = _seam_deck()
    # a GENERATE range 4..6 spans node 5, which merges away
    deck2 = read_string(
        _deck_text(deck) +
        "*SET_NODE_LIST_GENERATE\n         9\n         4         6\n*END\n")
    report = NodeEquivalencer(deck2).run()
    assert not report.complete
    # reported by the shared remap engine: a generated range cannot follow a
    # substitution without being expanded into a list first
    assert any("generated id range" in s.why for s in report.skipped)


def test_general_set_naming_a_merged_node_is_repointed() -> None:
    deck = _seam_deck()
    deck2 = read_string(
        _deck_text(deck) +
        "*SET_NODE_GENERAL\n         9\n"
        "NODE               5\n*END\n")               # explicit NODE 5 (merges away)
    report = NodeEquivalencer(deck2).run()
    # The option card is a typed reference now, so the merge follows into it
    # instead of leaving the set pointing at a node that no longer exists.
    assert report.complete
    assert deck2.filter("*SET_NODE_GENERAL")[0].options == [("NODE", [2])]
    assert deck2.validate().ok


def test_validate_is_clean_after_stitching() -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       5             1.0             0.0             0.0\n"
        "       6             1.0             1.0             0.0\n"
        "       7             2.0             1.0             0.0\n"
        "       8             2.0             0.0             0.0\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
        "       2       1       5       6       7       8\n"
        "*PART\np\n         1         1         1\n"
        "*SECTION_SHELL\n         1         2       0.0         3\n"
        "       1.0       1.0       1.0       1.0\n"
        "*MAT_ELASTIC\n         1       2.0  200000.0       0.3\n*END\n")
    report = NodeEquivalencer(deck).run()
    assert report.merged == 2
    assert deck.validate().ok                           # no dangling refs left behind


def _deck_text(deck: Deck) -> str:
    """Serialise a builder-made deck to a keyword string minus its trailing *END."""
    text = deck.write_string()
    return text[: text.rfind("*END")] if "*END" in text else text


# --- the remap itself, independent of the k-d tree grouping ------------------
#
# Grouping needs scipy; repointing does not. These drive run() with a fixed
# remap so the part that changed -- every node reference in the deck now goes
# through the shared id registry, not a hand-rolled element/set walk -- is
# covered wherever scipy is or is not installed.


def _with_fixed_remap(deck: Deck, remap: dict[int, int], monkeypatch,
                      **kwargs) -> object:
    """Run the equivalencer with ``_group`` stubbed out to return ``remap``."""
    equivalencer = NodeEquivalencer(deck, tol=1e-6, **kwargs)
    monkeypatch.setattr(type(equivalencer), "_group",
                        lambda self, ids, xyz: (dict(remap), len(remap), {}))
    return equivalencer.run()


def test_repoints_element_connectivity(monkeypatch) -> None:
    deck = _seam_deck()
    report = _with_fixed_remap(deck, {5: 2, 6: 3}, monkeypatch)
    assert _shell_conn(deck) == [[1, 2, 3, 4], [2, 3, 7, 8]]
    assert sorted(deck.geometry.node_ids().tolist()) == [1, 2, 3, 4, 7, 8]
    assert report.complete, report.summary()


def test_repoints_a_constraint_card_the_old_walk_missed(monkeypatch) -> None:
    # *CONSTRAINED_EXTRA_NODES_NODE names a node directly. The hand-rolled remap
    # only knew about elements and *SET_NODE, so this kept naming the merged node.
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             0.0             0.0             0.0\n"
        "*CONSTRAINED_EXTRA_NODES_NODE\n"
        "         1         2         0\n*END\n")
    _with_fixed_remap(deck, {2: 1}, monkeypatch)
    assert deck.filter("*CONSTRAINED_EXTRA_NODES_NODE")[0].values["nid"] == 1


def test_repoints_a_boundary_card_the_old_walk_missed(monkeypatch) -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             0.0             0.0             0.0\n"
        "*BOUNDARY_SPC_NODE\n"
        "         2         0         1         1         1\n*END\n")
    _with_fixed_remap(deck, {2: 1}, monkeypatch)
    # one constraint per row, so the node id is a column, not a scalar field
    assert deck.filter("*BOUNDARY_SPC")[0].rows.column("nid").tolist() == [1]


def test_node_set_is_repointed_and_deduped(monkeypatch) -> None:
    # Both members of the group are listed, so the survivor would appear twice.
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             0.0             0.0             0.0\n"
        "       3             1.0             0.0             0.0\n"
        "*SET_NODE_LIST\n         9\n         1         2         3\n*END\n")
    _with_fixed_remap(deck, {2: 1}, monkeypatch)
    assert deck.filter("*SET_NODE")[0].ids.tolist() == [1, 3]


def test_a_set_the_remap_did_not_touch_keeps_its_duplicates(monkeypatch) -> None:
    # The dedupe only runs on sets the remap rewrote. A set it never touched
    # keeps whatever the deck had in it, duplicates included.
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             2.0             0.0             0.0\n"
        "*SET_NODE_LIST\n         9\n         2         2         3\n*END\n")
    _with_fixed_remap(deck, {1: 3}, monkeypatch)     # node 1 is not in the set
    assert deck.filter("*SET_NODE")[0].ids.tolist() == [2, 2, 3]


def test_an_undeclared_family_is_reported_into_the_equivalence_report(monkeypatch) -> None:
    # The completeness contract reaches the tool: a keyword family the registry
    # cannot follow makes the stitch incomplete rather than silently partial.
    # Every keyword in the tree is declared, so the family has to be built here
    # -- which is the case that matters anyway, the next keyword someone adds.
    from HBMToolbox.DynaParser.core.keyword import Keyword

    class UndeclaredKeyword(Keyword):        # deliberately not in the registry
        keyword = "*NOT_IN_THE_REGISTRY"

    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             0.0             0.0             0.0\n*END\n")
    deck.add(UndeclaredKeyword("*NOT_IN_THE_REGISTRY"))
    report = _with_fixed_remap(deck, {2: 1}, monkeypatch)
    assert not report.complete
    assert any("NOT_IN_THE_REGISTRY" in s.what for s in report.skipped)
    assert "not rewritten" in report.summary()


def test_generate_range_covering_a_merged_node_is_still_reported(monkeypatch) -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       5             0.0             0.0             0.0\n"
        "*SET_NODE_GENERATE\n         9\n         1        10\n*END\n")
    report = _with_fixed_remap(deck, {5: 1}, monkeypatch)
    assert not report.complete
    assert any("generated id range" in s.why for s in report.skipped)


def test_untouched_generate_range_is_not_reported(monkeypatch) -> None:
    # A range that covers no merged node is not a gap, and must not make an
    # otherwise-complete stitch look incomplete.
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "      50             0.0             0.0             0.0\n"
        "*SET_NODE_GENERATE\n         9\n         1        10\n*END\n")
    report = _with_fixed_remap(deck, {50: 1}, monkeypatch)
    assert report.complete, report.summary()
