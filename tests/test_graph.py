"""Model graph: id indices, cross-references, and dangling-reference checks."""

from __future__ import annotations

import random

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model.graph import ModelGraph

_MODEL = (
    "*KEYWORD\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             0.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "       1       7       1       2       3\n"
    "*PART\n"
    "shell part\n"
    "         7         5         9         0         4\n"
    "*SECTION_SHELL\n"
    "         5         2\n"
    "*HOURGLASS\n"
    "         4\n"
    "*END\n"
)


def test_id_indices_and_queries() -> None:
    g = DynaParser.read_string(_MODEL).graph
    assert g.has_node(2)
    assert g.node_coordinates(2).tolist() == [1.0, 0.0, 0.0]
    assert g.element_nodes(1) == [1, 2, 3]
    assert g.section_of_part(7)["secid"] == 5
    assert g.hourglass_of_part(7)["hgid"] == 4


def test_graph_is_one_per_deck_with_indices_that_persist() -> None:
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert deck.graph is g                     # one graph, not a rebuild per access
    assert deck.part(7)["secid"] == 5
    assert "parts" in g.__dict__               # the index it built is still there

    with deck.frozen_graph() as frozen:        # the old spelling, same graph
        assert frozen is g
        with deck.frozen_graph() as inner:
            assert inner is g
    assert deck.graph is g


def test_graph_sees_nodes_and_elements_added_mid_pass() -> None:
    """The staleness that made a held graph unsafe: adds during a query pass."""
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert g.has_node(1)                       # builds the node index
    assert g.element_nodes(1) == [1, 2, 3]     # and the element index

    deck.add_node(99, (1.0, 2.0, 3.0))
    assert g.has_node(99)
    assert g.node_coordinates(99).tolist() == [1.0, 2.0, 3.0]
    deck.set_node_coordinate(99, z=9.0)        # reachable, so it can be moved
    assert g.node_coordinates(99).tolist() == [1.0, 2.0, 9.0]

    deck.add_element_shell(42, 7, [1, 2, 99])
    assert g.element_nodes(42) == [1, 2, 99, 99]   # tri padded to degenerate quad
    assert deck.get_part_elements(7) == [1, 42]

    deck.add_part(8, title="new")
    assert deck.part(8)["pid"] == 8


def test_adding_nodes_keeps_the_indices_it_does_not_invalidate() -> None:
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert deck.part(7)["secid"] == 5          # builds the part index
    parts = g.__dict__["parts"]

    deck.add_nodes({100 + i: (float(i), 0.0, 0.0) for i in range(5)})
    assert g.__dict__.get("parts") is parts    # a node add is not a part edit
    assert "_node_loc" not in g.__dict__       # but the node index did go
    assert g.has_node(102)


def test_appending_rows_extends_the_index_instead_of_dropping_it() -> None:
    """What a model-building pass does most: grow a block that is already indexed."""
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert g.has_node(1) and g.element_nodes(1) == [1, 2, 3]      # both built
    node_index = g.__dict__["_node_loc"]
    element_index = g.__dict__["_element_loc"]

    deck.add_nodes({50: (5.0, 0.0, 0.0), 51: (5.0, 1.0, 0.0)})
    deck.add_element_shell(9, 7, [1, 2, 50, 51])

    # The same dicts, grown -- not rebuilt from scratch.
    assert g.__dict__["_node_loc"] is node_index
    assert g.__dict__["_element_loc"] is element_index
    assert g.has_node(50) and g.has_node(1)                       # new and old
    assert g.node_coordinates(51).tolist() == [5.0, 1.0, 0.0]
    assert g.element_nodes(9) == [1, 2, 50, 51]
    assert g.element_nodes(1) == [1, 2, 3]
    assert sorted(deck.get_part_elements(7)) == [1, 9]


def test_adding_a_part_does_not_cost_the_mesh_indices() -> None:
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert g.has_node(1) and g.element_nodes(1) == [1, 2, 3]
    node_index = g.__dict__["_node_loc"]

    deck.add_part(8, title="second")
    assert g.__dict__.get("_node_loc") is node_index    # a part is not a node
    assert g.__dict__.get("_element_loc") is not None
    assert "parts" not in g.__dict__                    # the one it *is*
    assert deck.part(8)["pid"] == 8

    # Nor does a keyword that feeds no index at all.
    deck.set_title("a new title")
    assert g.__dict__.get("_node_loc") is node_index

    # A *PARAMETER is the exception: it is a value every id resolution reads.
    deck.set_parameter("OFFSET", 10)
    assert "_node_loc" not in g.__dict__


def test_removing_a_node_block_drops_the_node_index_and_keeps_the_parts() -> None:
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert deck.part(7)["secid"] == 5
    assert g.has_node(1)
    parts = g.__dict__["parts"]

    deck.remove(deck.filter("*NODE")[0])
    assert g.__dict__.get("parts") is parts
    assert not g.has_node(1)


def test_invalidate_graph_covers_edits_made_behind_the_decks_back() -> None:
    deck = DynaParser.read_string(_MODEL)
    g = deck.graph
    assert g.has_node(2)

    node = deck.filter("*NODE")[0]
    node.table.columns["nid"][1] = 2000        # an id rewritten in place
    assert g.has_node(2)                       # the deck could not see that
    deck.invalidate_graph()
    assert not g.has_node(2)
    assert g.has_node(2000)


def test_set_membership_is_rebuilt_after_the_nodes_it_selects_change() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "*SET_NODE_GENERAL\n"
        "         9\n"
        "ALL\n"
        "*END\n")
    assert deck.evaluate_set(9, kind="node").ids.tolist() == [1]
    deck.add_node(2, (1.0, 0.0, 0.0))
    assert deck.evaluate_set(9, kind="node").ids.tolist() == [1, 2]


_TWO_PARTS = (
    "*KEYWORD\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             2.0             0.0             0.0\n"
    "       5             2.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "       1       7       1       2       3\n"
    "       2       8       2       4       5       3\n"     # shares nodes 2,3 with part 7
    "*PART\n"
    "left\n"
    "         7         5\n"
    "*PART\n"
    "right\n"
    "         8         5\n"
    "*END\n"
)


_NODE_ADD = (
    "*KEYWORD\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             2.0             0.0             0.0\n"
    "*SET_NODE\n"
    "       100\n"
    "         1         2\n"
    "*SET_NODE\n"
    "       101\n"
    "         3\n"
    "*SET_NODE_ADD\n"
    "       200\n"
    "       100       101\n"
    "*SET_NODE_ADD\n"          # nested: an ADD of an ADD and a plain set
    "       300\n"
    "       200\n"
    "*END\n"
)


def test_set_node_add_resolves_member_sets() -> None:
    g = DynaParser.read_string(_NODE_ADD).graph
    assert g.node_sets[100].ids.tolist() == [1, 2]
    # *SET_NODE_ADD unions the node ids of its member sets...
    assert g.node_sets[200].ids.tolist() == [1, 2, 3]
    # ...recursively (ADD of an ADD)
    assert g.node_sets[300].ids.tolist() == [1, 2, 3]


def test_adjacent_parts() -> None:
    g = DynaParser.read_string(_TWO_PARTS).graph
    assert g.adjacent_parts([7]) == [8]
    assert g.adjacent_parts([8]) == [7]
    assert g.adjacent_parts([7, 8]) == []          # nothing outside the seed
    assert g.adjacent_parts([99]) == []            # unknown part: no nodes, no neighbours


def test_dangling_section_reference() -> None:
    # Part references section 5 which is not defined.
    model = (
        "*KEYWORD\n*PART\np\n         7         5         0\n"
        "*HOURGLASS\n         4\n*END\n"
    )
    issues = DynaParser.read_string(model).graph.dangling_references()
    assert any(d.kind == "section" and d.missing_id == 5 for d in issues)


def test_dangling_element_node_reference() -> None:
    model = (
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n*END\n"
    )
    issues = DynaParser.read_string(model).graph.dangling_references()
    missing_nodes = {d.missing_id for d in issues if d.kind == "node"}
    assert missing_nodes == {2, 3, 4}


def test_no_dangling_in_consistent_model() -> None:
    assert DynaParser.read_string(_MODEL).graph.dangling_references() == []


# -- *SET_*_GENERAL resolution ------------------------------------------------

_MESH = (
    "*KEYWORD\n"
    "*ELEMENT_SHELL\n"
    "       1       5       1       2       3       4\n"
    "       2       5       2       3       4       5\n"
    "       3       6       1       2       3       4\n"
    "*ELEMENT_SOLID\n"
    "      10       7       1       2       3       4       5       6       7       8\n"
    "      11       8       1       2       3       4       5       6       7       8\n"
)


def _general(kind: str, sid: int, *cards: str) -> str:
    body = "".join(f"{c}\n" for c in cards)
    return f"*SET_{kind}_GENERAL\n{sid:>10}\n{body}"


def _opt(option: str, *operands: int) -> str:
    return f"{option:>10}" + "".join(f"{e:>10}" for e in operands)


def test_set_shell_general_part_option() -> None:
    g = DynaParser.read_string(_MESH + _general("SHELL", 1, _opt("PART", 5)) + "*END\n").graph
    assert g.shell_sets[1].ids.tolist() == [1, 2]


def test_set_shell_general_elem_option() -> None:
    g = DynaParser.read_string(_MESH + _general("SHELL", 1, _opt("ELEM", 2, 3)) + "*END\n").graph
    assert g.shell_sets[1].ids.tolist() == [2, 3]


def test_set_shell_general_all_option() -> None:
    g = DynaParser.read_string(_MESH + _general("SHELL", 1, _opt("ALL")) + "*END\n").graph
    assert g.shell_sets[1].ids.tolist() == [1, 2, 3]


def test_set_shell_general_exclusion_order() -> None:
    # PART adds 1,2; DELEM removes 1 (added earlier); a later ELEM re-adds it.
    g = DynaParser.read_string(
        _MESH + _general("SHELL", 1, _opt("PART", 5), _opt("DELEM", 1)) + "*END\n"
    ).graph
    assert g.shell_sets[1].ids.tolist() == [2]

    g = DynaParser.read_string(
        _MESH + _general("SHELL", 1, _opt("PART", 5, 6), _opt("DPART", 6)) + "*END\n"
    ).graph
    assert g.shell_sets[1].ids.tolist() == [1, 2]


def test_set_shell_general_readded_after_exclusion() -> None:
    g = DynaParser.read_string(
        _MESH + _general("SHELL", 1, _opt("ELEM", 1), _opt("DELEM", 1), _opt("ELEM", 1))
        + "*END\n"
    ).graph
    assert g.shell_sets[1].ids.tolist() == [1]


def test_set_solid_general_part_option() -> None:
    g = DynaParser.read_string(_MESH + _general("SOLID", 9, _opt("PART", 8)) + "*END\n").graph
    assert g.solid_sets[9].ids.tolist() == [11]


def test_set_general_box_option_ignored() -> None:
    # BOX is out of scope; it is skipped rather than raising, so the set still
    # resolves (here to its other, supported, option).
    g = DynaParser.read_string(
        _MESH + _general("SHELL", 1, _opt("BOX", 1), _opt("ELEM", 3)) + "*END\n"
    ).graph
    assert g.shell_sets[1].ids.tolist() == [3]


def test_set_general_and_list_coexist_in_shell_sets() -> None:
    deck = DynaParser.read_string(
        _MESH
        + "*SET_SHELL_LIST\n        20\n        11        12\n"
        + _general("SHELL", 21, _opt("PART", 6))
        + "*END\n"
    )
    g = deck.graph
    assert g.shell_sets[20].ids.tolist() == [11, 12]   # _LIST form unchanged
    assert g.shell_sets[21].ids.tolist() == [3]         # _GENERAL resolved
    # The general set still round-trips its verbatim option card.
    assert deck.write_string().count("*SET_SHELL_GENERAL") == 1


_NODE_MESH = (
    "*KEYWORD\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "       6             2.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "       1       5       1       2       3       4\n"
    "       2       6       3       4       5       6\n"
)


def test_set_node_general_node_and_part_options() -> None:
    g = DynaParser.read_string(
        _NODE_MESH + _general("NODE", 1, _opt("NODE", 2, 3)) + "*END\n").graph
    assert g.node_sets[1].ids.tolist() == [2, 3]

    # PART resolves to the nodes used by that part's elements.
    g = DynaParser.read_string(
        _NODE_MESH + _general("NODE", 1, _opt("PART", 5)) + "*END\n").graph
    assert g.node_sets[1].ids.tolist() == [1, 2, 3, 4]


def test_set_node_general_all_and_exclusion() -> None:
    g = DynaParser.read_string(
        _NODE_MESH + _general("NODE", 1, _opt("ALL")) + "*END\n").graph
    assert g.node_sets[1].ids.tolist() == [1, 2, 3, 4, 5, 6]

    # PART adds part 5's nodes; DNODE then removes node 1 (option order honoured).
    g = DynaParser.read_string(
        _NODE_MESH + _general("NODE", 1, _opt("PART", 5), _opt("DNODE", 1)) + "*END\n").graph
    assert g.node_sets[1].ids.tolist() == [2, 3, 4]


def test_set_node_general_roundtrips_and_coexists_with_list() -> None:
    deck = DynaParser.read_string(
        _NODE_MESH
        + "*SET_NODE_LIST\n        20\n         5         6\n"
        + _general("NODE", 21, _opt("PART", 5))
        + "*END\n"
    )
    g = deck.graph
    assert g.node_sets[20].ids.tolist() == [5, 6]            # _LIST form unchanged
    assert g.node_sets[21].ids.tolist() == [1, 2, 3, 4]      # _GENERAL resolved
    # The general set is still stored/exported in its option-card form.
    assert deck.write_string().count("*SET_NODE_GENERAL") == 1
    assert "PART" in deck.write_string()


def test_set_node_general_built_with_add_item() -> None:
    from HBMToolbox.DynaParser.keywords.set import SetNodeGeneralKeyword

    # Populate a general set in order via add_item; the entries are stored and
    # exported as option cards (PART ... then DNODE ...).
    s = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 9})
    s.add_item("PART", [5]).add_item("DNODE", [2])
    assert s.options == [("PART", [5]), ("DNODE", [2])]
    text = "\n".join(s.write())
    assert "PART" in text and "DNODE" in text and "*SET_NODE_GENERAL" in text

    # It round-trips and resolves: part 5 -> nodes 1,2,3,4; DNODE drops 2.
    g = DynaParser.read_string(_NODE_MESH + text + "\n*END\n").graph
    assert g.node_sets[9].ids.tolist() == [1, 3, 4]
    assert g.node_sets[9].has_node(3) and not g.node_sets[9].has_node(2)


def test_set_part_general_resolves_and_has_part() -> None:
    parts = (
        "*KEYWORD\n"
        "*PART\np3\n         3        12         7\n"
        "*PART\np5\n         5        12         7\n"
        "*PART\np9\n         9        12         7\n"
    )
    g = DynaParser.read_string(
        parts + _general("PART", 1, _opt("PART", 3, 5)) + "*END\n").graph
    assert g.part_sets[1].ids.tolist() == [3, 5]
    assert g.part_sets[1].has_part(3) and not g.part_sets[1].has_part(9)

    # ALL includes every part; DPART then removes one (option order honoured).
    g = DynaParser.read_string(
        parts + _general("PART", 1, _opt("ALL"), _opt("DPART", 9)) + "*END\n").graph
    assert g.part_sets[1].ids.tolist() == [3, 5]

    # The general set still round-trips in its option-card form.
    deck = DynaParser.read_string(
        parts + _general("PART", 1, _opt("PART", 3)) + "*END\n")
    assert deck.write_string().count("*SET_PART_GENERAL") == 1
    assert deck.graph.part_sets[1].has_part(3)


def test_material_curve_dependency_reflected() -> None:
    # A material's LCSS references a *DEFINE_CURVE; the graph resolves the link.
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        "         7   7.85e-9  210000.0       0.3\n"
        "                              100\n"          # card 2: lcss = 100
        "*DEFINE_CURVE\n       100\n"
        "                 0.0                 0.0\n"
        "                 1.0               500.0\n*END\n"
    )
    g = deck.graph
    assert 100 in g.curves
    referenced = g.curves_of_material(7)
    assert len(referenced) == 1 and referenced[0].name == "*DEFINE_CURVE"


def test_material_curve_dependency_with_parametrized_curve_id() -> None:
    # The curve's own lcid is the parameter &lc (=100); the material names the
    # numeric id 100. The graph must resolve &lc and still link them.
    blank = " " * 10
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PARAMETER\n" + f"{'Ilc':<10}{'100':>10}\n"
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        "         7   7.85e-9  210000.0       0.3\n"
        f"{blank}{blank}{100:>10}\n"                    # card 2: lcss = 100
        "*DEFINE_CURVE\n" + f"{'&lc':>10}\n"            # lcid = &lc
        "                 0.0                 0.0\n"
        "                 1.0               500.0\n*END\n"
    )
    g = deck.graph
    assert 100 in g.curves                              # &lc resolved to 100
    assert [c.name for c in g.curves_of_material(7)] == ["*DEFINE_CURVE"]


def test_material_without_curve_reference_has_no_dependency() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC\n"
        "         7   7.85e-9  210000.0       0.3\n*END\n"
    )
    assert deck.graph.curves_of_material(7) == []


def test_curve_reference_on_unmodeled_card_is_found() -> None:
    # *MAT_SIMPLIFIED_RUBBER models only card 1; LC/TBID is on card 2, kept
    # verbatim in `extra`. The graph must still resolve the curve it names.
    blank = " " * 10
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_SIMPLIFIED_RUBBER\n"
        "         8   1.0e-9       0.0       0.0\n"
        f"{blank}{blank}{blank}{77:>10}\n"        # card 2: LC/TBID = 77
        "*DEFINE_CURVE\n" + f"{77:>10}\n"
        "                 0.0                 0.0\n"
        "                 1.0               2.0\n*END\n"
    )
    assert [c.name for c in deck.graph.curves_of_material(8)] == ["*DEFINE_CURVE"]


def test_curve_id_in_float_typed_field_is_resolved() -> None:
    # *MAT_FU_CHANG_FOAM models TBID as a plain float field, so it arrives as
    # 300.0; an integral real must still resolve to the table id 300.
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_FU_CHANG_FOAM\n"
        f"{8:>10}{0.0:>10}{0.0:>10}{0.0:>10}{0.0:>10}{0.0:>10}{0.0:>10}{300:>10}\n"
        "*DEFINE_TABLE\n" + f"{300:>10}\n" + f"{1.0:>20}\n"
        "*DEFINE_CURVE\n       301\n"
        "                 0.0                 0.0\n*END\n"
    )
    assert [c.name for c in deck.graph.curves_of_material(8)] == ["*DEFINE_TABLE"]


def test_parametrized_curve_id_real_parameter() -> None:
    # The table id is the real parameter &crvid (=300.0); both the material's
    # LC/TBID (card 2, in extra) and the table header reference it.
    blank = " " * 10
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\n" + f"{'Rcrvid':<10}{'300.0':>10}\n"
        "*MAT_SIMPLIFIED_RUBBER\n"
        "         8   1.0e-9       0.0       0.0\n"
        f"{blank}{blank}{blank}{'&crvid':>10}\n"
        "*DEFINE_TABLE\n" + f"{'&crvid':>10}\n" + f"{1.0:>20}\n"
        "*DEFINE_CURVE\n       301\n"
        "                 0.0                 0.0\n*END\n"
    )
    assert 300 in deck.graph.curves
    assert [c.name for c in deck.graph.curves_of_material(8)] == ["*DEFINE_TABLE"]


def test_parametrized_curve_id_from_expression() -> None:
    # The table id is &crvid, defined by a *PARAMETER_EXPRESSION (&base + 200);
    # resolving the expression (the &name sigil and all) must still match the
    # material's LC/TBID to the table.
    blank = " " * 10
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\n" + f"{'Ibase':<10}{'100':>10}\n"
        "*PARAMETER_EXPRESSION\n" + f"{'Icrvid':<10}&base + 200\n"
        "*MAT_SIMPLIFIED_RUBBER\n"
        "         8   1.0e-9       0.0       0.0\n"
        f"{blank}{blank}{blank}{'&crvid':>10}\n"
        "*DEFINE_TABLE\n" + f"{'&crvid':>10}\n" + f"{1.0:>20}\n*END\n"
    )
    assert 300 in deck.graph.curves
    assert [c.name for c in deck.graph.curves_of_material(8)] == ["*DEFINE_TABLE"]


def test_curves_of_part_follows_part_to_material_to_curve() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*SECTION_SHELL\n        12         2       1.0\n"
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        "         7   7.85e-9  210000.0       0.3\n"
        "                              100\n"          # card 2: lcss = 100
        "*DEFINE_CURVE\n       100\n"
        "                 0.0                 0.0\n"
        "                 1.0               500.0\n"
        "*PART\np\n         3        12         7\n*END\n"
    )
    assert [c.name for c in deck.graph.curves_of_part(3)] == ["*DEFINE_CURVE"]
    assert deck.graph.curves_of_part(999) == []        # unknown part


# -- the kept graph against a fresh one --------------------------------------

def _index_snapshot(graph) -> dict:
    """Everything a graph indexes, in a form two graphs can be compared by."""
    return {
        "node_rows": {n: (id(kw), row) for n, (kw, row) in graph._node_loc.items()},
        "element_rows": {k: (id(kw), row) for k, (kw, row) in graph._element_loc.items()},
        "families": {e: graph._element_loc.families(e) for (_, e), _ in graph._element_loc.items()},
        "parts": sorted(graph.parts),
        "sections": sorted(graph.sections),
        "materials": sorted(graph.materials),
        "hourglasses": sorted(graph.hourglasses),
        "curves": sorted(graph.curves),
        "node_sets": {s: sorted(v.ids.tolist()) for s, v in graph.node_sets.items()},
        "part_sets": {s: sorted(v.ids.tolist()) for s, v in graph.part_sets.items()},
        "shell_sets": {s: sorted(v.ids.tolist()) for s, v in graph.shell_sets.items()},
        "solid_sets": {s: sorted(v.ids.tolist()) for s, v in graph.solid_sets.items()},
        "segment_sets": sorted(graph.segment_sets),
    }


def _seed_deck():
    """A small deck with a part each way of being referenced, and derived sets."""
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    for i in (1, 2):
        deck.add_material_elastic(i)
        deck.add_shell_section(i)
        deck.add_hourglass(i)
        part = deck.add_part(i, title=f"p{i}")
        part.secid, part.mid, part.hgid = i, i, i
    deck.add_nodes({n: (float(n), 0.0, 0.0) for n in range(1, 21)})
    deck.add_element_shells([(e, 1 + e % 2, [e, e + 1, e + 2, e + 3])
                             for e in range(1, 11)])
    deck.add_set_node(100, node_ids=[1, 2, 3])
    deck.add_set_part(200, part_ids=[1, 2])
    deck.add_set_shell(300, shell_ids=[1, 2, 3])
    deck.add_set_node_general(101).add_item("ALL", [])       # selects the mesh
    deck.add_set_node_general(102).add_item("PART", [1])     # selects through a part
    deck.add_set_shell_general(301).add_item("PART", [2])
    return deck


#: One of each edit the deck can make to something the graph indexes. The point
#: of naming them all is that the invalidation is per keyword family, so an edit
#: kind that is never made is an invalidation rule that is never checked.
_EDIT_KINDS = ("nodes", "node", "shells", "shell", "part", "mat", "section",
               "hourglass", "set_node", "set_shell", "curve", "remove_part",
               "coord", "conn", "param")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_kept_graph_answers_like_a_freshly_built_one(seed: int) -> None:
    """Edit the deck every way it can be edited; compare index by index.

    The deck keeps one graph and invalidates it in pieces, so the question that
    matters is not whether a query is fast but whether the pieces left standing
    are the ones a rebuild would have produced. Every edit kind is made at least
    once (the first pass through ``_EDIT_KINDS``), then mixed at random.
    """
    rng = random.Random(seed)
    deck = _seed_deck()
    nid = eid = 1000
    pid = 100

    for step in range(60):
        kind = _EDIT_KINDS[step] if step < len(_EDIT_KINDS) else rng.choice(_EDIT_KINDS)
        if kind == "nodes":
            deck.add_nodes({nid + i: (float(i), 1.0, 0.0) for i in range(3)})
            nid += 3
        elif kind == "node":
            deck.add_node(nid, (0.0, 0.0, 1.0))
            nid += 1
        elif kind == "shells":
            deck.add_element_shells([(eid + i, 1, [1, 2, 3, 4]) for i in range(2)])
            eid += 2
        elif kind == "shell":
            deck.add_element_shell(eid, 2, [1, 2, 3, 4])
            eid += 1
        elif kind == "part":
            pid += 1
            part = deck.add_part(pid, title=f"p{pid}")
            part.secid, part.mid, part.hgid = 1, 1, 1
        elif kind == "mat":
            deck.add_material_elastic(500 + step)
        elif kind == "section":
            deck.add_shell_section(600 + step)
        elif kind == "hourglass":
            deck.add_hourglass(700 + step)
        elif kind == "set_node":
            deck.add_set_node(800 + step, node_ids=[1, 2, nid - 1])
        elif kind == "set_shell":
            deck.add_set_shell(900 + step, shell_ids=[1, eid - 1])
        elif kind == "curve":
            deck.add_define_curve(1000 + step, points=[(0.0, 0.0), (1.0, 1.0)])
        elif kind == "remove_part":
            extra = [p for p in deck.parts if p["pid"] > 100]
            if extra:
                deck.remove(rng.choice(extra))
        elif kind == "coord":
            deck.set_node_coordinate(rng.randint(1, 20), z=float(step))
        elif kind == "conn":
            deck.set_shell_nodes(rng.randint(1, 10), [1, 2, 3, 4])
        elif kind == "param":
            deck.set_parameter(f"P{step}", step)

        kept = _index_snapshot(deck.graph)
        fresh = _index_snapshot(ModelGraph(deck))
        assert kept == fresh, f"step {step} ({kind}) left an index a rebuild disagrees with"


def test_mesh_version_changes_with_edits_that_can_change_the_mesh() -> None:
    """For a caller that keeps a result of the mesh and must know when it is stale."""
    from HBMToolbox import DynaParser

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n*END\n")
    graph = deck.graph
    seen = graph.mesh_version
    assert graph.mesh_version == seen                      # reading changes nothing
    deck.invalidate_graph()
    assert deck.graph.mesh_version != seen
    seen = deck.graph.mesh_version
    deck.add_node(3, [2.0, 0.0, 0.0])
    assert deck.graph.mesh_version != seen


def test_parts_of_nodes_names_every_part_that_uses_a_node() -> None:
    from HBMToolbox import DynaParser

    nodes = "".join(f"{n:8d}{x:16.1f}{0.0:16.1f}{0.0:16.1f}\n"
                    for n, x in ((1, 0), (2, 1), (3, 2), (4, 3), (5, 9)))
    shells = ("*ELEMENT_SHELL\n" + f"{1:8d}{1:8d}{1:8d}{2:8d}{3:8d}{3:8d}\n"
              + f"{2:8d}{2:8d}{3:8d}{4:8d}{4:8d}{4:8d}\n")
    deck = DynaParser.read_string("*KEYWORD\n*NODE\n" + nodes + shells + "*END\n")
    assert deck.graph.parts_of_nodes([1]) == [1]
    assert deck.graph.parts_of_nodes([3]) == [1, 2]           # shared by both parts
    assert deck.graph.parts_of_nodes([4, 1]) == [1, 2]
    assert deck.graph.parts_of_nodes([5]) == []               # in no element
    assert deck.graph.parts_of_nodes([]) == []


def test_editing_a_resolved_general_set_reaches_evaluate_set() -> None:
    """add_item / remove_item edited the entries, and the resolved set stayed [1]."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "*SET_NODE_GENERAL\n         5\nNODE             1\n"
        "*SET_NODE_ADD\n         6\n         5\n*END\n")
    assert deck.evaluate_set(5, "node").ids.tolist() == [1]
    assert deck.evaluate_set(6, "node").ids.tolist() == [1]
    general = deck.filter("*SET_NODE_GENERAL")[0]
    general.add_item("NODE", [2])
    assert deck.evaluate_set(5, "node").ids.tolist() == [1, 2]
    assert deck.evaluate_set(6, "node").ids.tolist() == [1, 2]   # built on it
    general.remove_item("NODE")
    assert deck.evaluate_set(5, "node").ids.tolist() == []

