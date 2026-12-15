"""*SET_* header parsing, id lists, segments, and _LIST/_TITLE options."""

from __future__ import annotations

import numpy as np
from HBMToolbox import DynaParser


def test_set_node_list_title() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_LIST_TITLE\nskull nodes\n"
        "         5\n"
        "         1         2         3         4         5         6         7         8\n"
        "         9\n*END\n"
    )
    s = deck.filter("*SET_NODE")[0]
    assert s.name == "*SET_NODE_LIST_TITLE"
    assert s.title == "skull nodes"
    assert s.sid == 5
    assert s.ids.tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_set_node_alias_without_list() -> None:
    # *SET_NODE resolves to the same class as *SET_NODE_LIST.
    deck = DynaParser.read_string("*KEYWORD\n*SET_NODE\n         1\n        10\n*END\n")
    s = deck.filter("*SET_NODE")[0]
    assert s.sid == 1
    assert s.ids.tolist() == [10]


def test_set_node_add_and_general() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*SET_NODE_ADD\n         6\n         5\n"
        "*SET_NODE_GENERAL\n         7\n       ALL\n*END\n"
    )
    assert deck.unsupported_names == []
    names = {kw.name for kw in deck.filter("*SET_NODE")}
    assert names == {"*SET_NODE_ADD", "*SET_NODE_GENERAL"}
    add = deck.filter("*SET_NODE_ADD")[0]
    assert add.sid == 6
    assert add.ids.tolist() == [5]              # _ADD exposes the combined set ids
    general = deck.filter("*SET_NODE_GENERAL")[0]
    assert general.sid == 7
    assert general.cards == ["       ALL"]       # _GENERAL keeps its option cards


def test_set_part_variants() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*SET_PART_LIST\n         2\n         7         8\n"
        "*SET_PART_ADD\n        10\n         2         3\n"
        "*SET_PART_GENERAL\n        20\n       ALL\n*END\n"
    )
    assert deck.unsupported_names == []
    names = {kw.name for kw in deck.filter("*SET_PART")}
    assert names == {"*SET_PART_LIST", "*SET_PART_ADD", "*SET_PART_GENERAL"}
    # _LIST and _ADD expose id lists; _GENERAL preserves its option cards.
    list_set = next(kw for kw in deck.filter("*SET_PART") if kw.name == "*SET_PART_LIST")
    assert list_set.ids.tolist() == [7, 8]
    general = next(kw for kw in deck.filter("*SET_PART") if kw.name == "*SET_PART_GENERAL")
    assert general.cards == ["       ALL"]


def test_set_part_bare_alias() -> None:
    # Bare *SET_PART still parses (lenient), as the list form.
    deck = DynaParser.read_string("*KEYWORD\n*SET_PART\n         1\n         9\n*END\n")
    assert deck.filter("*SET_PART")[0].ids.tolist() == [9]


def test_set_shell_and_solid_variants() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*SET_SHELL_LIST\n         1\n        11        12\n"
        "*SET_SHELL_ADD\n         2\n         1\n"
        "*SET_SHELL_GENERAL\n         3\n       ALL\n"
        "*SET_SOLID_LIST\n         4\n        21        22\n"
        "*SET_SOLID_ADD\n         5\n         4\n"
        "*SET_SOLID_GENERAL\n         6\n       ALL\n*END\n"
    )
    assert deck.unsupported_names == []
    assert deck.filter("*SET_SHELL_LIST")[0].ids.tolist() == [11, 12]
    assert deck.filter("*SET_SOLID_LIST")[0].ids.tolist() == [21, 22]
    assert deck.filter("*SET_SOLID_GENERAL")[0].cards == ["       ALL"]


def test_set_general_options_parsed() -> None:
    # The verbatim option cards round-trip, and `.options` exposes them parsed.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_GENERAL\n         3\n"
        "      PART         5         6\n"
        "     DELEM         1\n*END\n"
    )
    general = deck.filter("*SET_SHELL_GENERAL")[0]
    assert general.options == [("PART", [5, 6]), ("DELEM", [1])]
    assert general.cards == ["      PART         5         6", "     DELEM         1"]


def test_set_general_options_free_format() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SHELL_GENERAL\n         3\n       ELEM,2,3\n*END\n"
    )
    assert deck.filter("*SET_SHELL_GENERAL")[0].options == [("ELEM", [2, 3])]


def test_add_set_shell_general_helper() -> None:
    """Deck.add_set_shell_general creates an empty set and returns it for populating."""
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    s = deck.add_set_shell_general(500, title="cover shells")
    assert type(s).__name__ == "SetShellGeneralKeyword"
    assert s.name == "*SET_SHELL_GENERAL_TITLE"
    assert s.sid == 500 and s.title == "cover shells"
    assert s.items == []
    # chainable population via add_item
    s.add_item("PART", [3, 5]).add_item("ELEM", [1001, 1002])
    assert s.options == [("PART", [3, 5]), ("ELEM", [1001, 1002])]
    assert deck.filter("*SET_SHELL_GENERAL")[0] is s
    # no-title variant
    assert deck.add_set_shell_general(501).name == "*SET_SHELL_GENERAL"
    out = deck.write_string()
    assert DynaParser.read_string(out).write_string() == out          # round-trips


def test_add_set_solid_general_helper() -> None:
    """Deck.add_set_solid_general mirrors the shell/node general-set helpers."""
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    s = deck.add_set_solid_general(700, title="core solids")
    assert type(s).__name__ == "SetSolidGeneralKeyword"
    assert s.name == "*SET_SOLID_GENERAL_TITLE"
    assert s.sid == 700 and s.title == "core solids"
    assert s.items == []
    s.add_item("PART", [3, 5]).add_item("ELEM", [1001, 1002])
    assert s.options == [("PART", [3, 5]), ("ELEM", [1001, 1002])]
    assert deck.filter("*SET_SOLID_GENERAL")[0] is s
    assert deck.add_set_solid_general(701).name == "*SET_SOLID_GENERAL"
    out = deck.write_string()
    assert DynaParser.read_string(out).write_string() == out          # round-trips


def test_set_segment() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SEGMENT\n         3\n"
        "         1         2         3         4\n*END\n"
    )
    seg = deck.filter("*SET_SEGMENT")[0]
    assert seg.sid == 3
    assert seg.segments.column("n1").tolist() == [1]
    assert seg.segments.column("n4").tolist() == [4]


def test_set_node_list_generate_ranges() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_LIST_GENERATE\n         1\n"
        "         1       100       200       300\n*END\n"
    )
    assert deck.unsupported_names == []
    kw = deck.filter("*SET_NODE_LIST_GENERATE")[0]
    assert kw.sid == 1
    assert kw.ranges == [(1, 100), (200, 300)]


def test_evaluate_set_general_with_parts_and_removal() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PART\np1\n         1         1         1\n"
        "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "       9             9.0             9.0             9.0\n"
        "*ELEMENT_SHELL\n      10       1       1       2       3       4\n"
        "*SET_NODE_GENERAL\n       100\n"
        "PART         1\nNODE         9\nDNODE        2\n*END\n"
    )
    ns = deck.evaluate_set(100, kind="node")
    # part-1 nodes (1..4) + explicit node 9, minus the removed node 2
    assert sorted(ns.ids.tolist()) == [1, 3, 4, 9]
    assert ns.has_node_id(1) and ns.has_node_id(9)
    assert not ns.has_node_id(2)
    assert 3 in ns and len(ns) == 4


def test_evaluate_set_list_and_generate_and_missing() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*SET_NODE_LIST\n       200\n         1         3         5\n"
        "*SET_NODE_LIST_GENERATE\n       300\n         1         3\n*END\n"
    )
    assert sorted(deck.evaluate_set(200).ids.tolist()) == [1, 3, 5]
    assert sorted(deck.evaluate_set(300).ids.tolist()) == [1, 2, 3]   # range 1..3
    assert deck.evaluate_set(999) is None
    import pytest
    with pytest.raises(ValueError):
        deck.evaluate_set(200, kind="discrete")


def test_set_id_list_wraps_at_eight_per_line() -> None:
    # The id list is formatted as one blob sliced at the card width; check the
    # wrap and the ragged last line come out exactly as the per-line join did.
    deck = DynaParser.read_string("*KEYWORD\n*SET_NODE_LIST\n         7\n*END\n")
    s = deck.filter("*SET_NODE")[0]
    s.ids = np.arange(1, 12, dtype=np.int64)
    lines = s.write()[2:]
    assert lines == ["".join(f"{i:10d}" for i in range(1, 9)),
                     "".join(f"{i:10d}" for i in range(9, 12))]


def test_set_id_list_id_wider_than_its_column() -> None:
    # An id that overruns the I10 column would desynchronise the blob slicing,
    # so the writer falls back to joining cell by cell: the overlong id widens
    # its own line rather than shifting every following one.
    deck = DynaParser.read_string("*KEYWORD\n*SET_NODE_LIST\n         7\n*END\n")
    s = deck.filter("*SET_NODE")[0]
    s.ids = np.array([1, 12345678901, 3, 9], dtype=np.int64)
    assert s.write()[2:] == ["         1         3         912345678901"]


def test_a_list_set_is_written_in_ascending_id_order() -> None:
    # Whatever order the ids were read or added in; duplicates stay, and the
    # keyword's own ids are not reordered.
    deck = DynaParser.read_string("*KEYWORD\n*SET_SHELL_LIST\n         7\n"
                                  "        30        10        20        10\n*END\n")
    s = deck.filter("*SET_SHELL")[0]
    assert s.write()[2:] == ["".join(f"{i:10d}" for i in (10, 10, 20, 30))]
    assert s.ids.tolist() == [30, 10, 20, 10]
    s.ids = np.append(s.ids, 5)
    assert s.write()[2].startswith(f"{5:10d}{10:10d}")


def test_set_generate_ranges_round_trip_write() -> None:
    text = ("*KEYWORD\n*SET_NODE_LIST_GENERATE\n         1\n"
            "         1        10        20        30\n*END\n")
    deck = DynaParser.read_string(text)
    assert DynaParser.read_string(text).filter("*SET_NODE")[0].write() == \
        deck.filter("*SET_NODE")[0].write()
    assert deck.filter("*SET_NODE")[0].write()[2] == \
        "         1        10        20        30"


def test_a_solid_sets_card_1_is_sid_solver_its() -> None:
    # SOLVER is the second column of a solid set, where every other set has
    # DA1 -- read with the common header, THUMS's "EM" did not parse.
    src = ("*KEYWORD\n*SET_SOLID\n  92200001EM        \n  87000002  87000003\n"
           "*SET_SOLID_ADD\n        50MECH\n  92200001\n*END\n")
    deck = DynaParser.read_string(src)
    solid, add = deck.filter("*SET_SOLID")[0], deck.filter("*SET_SOLID_ADD")[0]
    assert solid.header["solver"] == "EM" and solid.ids.tolist() == [87000002, 87000003]
    assert add.header == {"sid": 50, "solver": "MECH"}
    back = DynaParser.read_string(deck.write_string())
    assert back.filter("*SET_SOLID")[0].header["solver"] == "EM"


# -- *SET_PART_TREE ------------------------------------------------------------
_TREE = ("*KEYWORD\n*PART\na\n         1\n*PART\nb\n         2\n*PART\nc\n         3\n"
         "*SET_PART_TREE\n         7\nlower body\n        -1         8\n"
         "*SET_PART_TREE\n         8\nlegs\n        -2        -3\n*END\n")


def test_a_part_tree_branch_reads_its_signed_components_and_round_trips() -> None:
    deck = DynaParser.read_string(_TREE)
    branch = deck.filter("*SET_PART_TREE")[0]
    assert branch.sid == 7 and branch.heading == "lower body"
    assert branch.parts.tolist() == [1] and branch.branches.tolist() == [8]
    assert DynaParser.read_string(deck.write_string()).filter("*SET_PART_TREE")[0] \
        .components.tolist() == [-1, 8]


def test_a_branch_expands_to_the_parts_below_it() -> None:
    graph = DynaParser.read_string(_TREE).graph
    assert graph.branch_parts(7) == ([1, 2, 3], [])
    assert graph.branch_parts(8) == ([2, 3], [])
    assert graph.branch_parts(9) == ([], ["branch 9 (undefined)"])


def test_a_branch_cycle_is_named_not_followed_forever() -> None:
    graph = DynaParser.read_string(_TREE.replace("        -2        -3\n",
                                                 "        -2         7\n")).graph
    parts, unresolved = graph.branch_parts(7)
    assert parts == [1, 2] and unresolved == ["branch 7 (cycle)"]


def test_a_branch_keeps_its_signs_through_an_id_offset() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(_TREE)
    ids.remap_ids(deck, ids.offset(100))
    assert deck.filter("*SET_PART_TREE")[0].components.tolist() == [-101, 108]
    assert deck.validate().ok


def test_a_part_tree_branch_with_a_blank_heading_keeps_its_components() -> None:
    # The heading card is required but may be blank; skipping it as an empty line
    # read the first component card as the heading and lost every component.
    text = "*KEYWORD\n*SET_PART_TREE\n         7\n\n        -1        -2\n*END\n"
    branch = DynaParser.read_string(text).filter("*SET_PART_TREE")[0]
    assert branch.heading == "" and branch.components.tolist() == [-1, -2]
    again = DynaParser.read_string(DynaParser.read_string(text).write_string())
    assert again.filter("*SET_PART_TREE")[0].components.tolist() == [-1, -2]
    from HBMToolbox.DynaParser import lint
    assert lint.find_stray_empty_lines(text) == []       # the blank is the heading
    late = "*KEYWORD\n*SET_PART_TREE\n         7\nlegs\n        -1\n\n        -2\n*END\n"
    assert len(lint.find_stray_empty_lines(late)) == 1   # this one ends the list


def test_a_reduction_trims_a_branch_and_keeps_the_contact_naming_it() -> None:
    # branch 7 = part 1 + branch 8; branch 8 = parts 2, 3; branch 9 = part 3 only
    text = ("*KEYWORD\n*NODE\n"
            + "".join(f"{n:8d}{float(n):16.6f}{0.0:16.6f}{0.0:16.6f}\n" for n in range(1, 13))
            + "*SECTION_SHELL\n         1\n       1.0       1.0       1.0       1.0\n"
            + "*MAT_ELASTIC\n         1   7.8e-06     210.0       0.3\n"
            + "".join(f"*PART\np{p}\n{p:10d}         1         1\n" for p in (1, 2, 3))
            + "*ELEMENT_SHELL\n"
            + "".join(f"{p:8d}{p:8d}" + "".join(f"{4 * (p - 1) + k:8d}" for k in range(1, 5))
                      + "\n" for p in (1, 2, 3))
            + "*SET_PART_TREE\n         7\nall\n        -1         8\n"
            + "*SET_PART_TREE\n         8\nlower\n        -2        -3\n"
            + "*SET_PART_TREE\n         9\nfoot\n        -3\n"
            + "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n         1\n         7         0         7\n"
            + "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n         2\n         9         0         7\n"
            + "*END\n")
    out = DynaParser.read_string(text).reduce(parts=[1, 2])
    branches = {kw.sid: kw.components.tolist() for kw in out.filter("*SET_PART_TREE")}
    assert branches == {7: [-1, 8], 8: [-2]}           # 9 held only part 3: gone
    contacts = [kw for kw in out.keywords if kw.name.startswith("*CONTACT")]
    assert [int(kw["surfa"]) for kw in contacts] == [7]  # its contact with it
    assert not out.validate().dangling


def test_set_lists_written_free_format_read() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_LIST\n7\n1,2, 3\n4\n"
        "*SET_NODE_LIST_GENERATE\n8\n10,12\n*END\n")
    assert deck.filter("*SET_NODE_LIST")[0].ids.tolist() == [1, 2, 3, 4]
    assert deck.filter("*SET_NODE_LIST_GENERATE")[0].ranges == [(10, 12)]


def test_node_and_segment_sets_have_the_its_header_field() -> None:
    # R16: card 1 of *SET_NODE and *SET_SEGMENT is SID, DA1..DA4, SOLVER, ITS.
    head = "         5" + "       0.0" * 4 + "      MECH         1\n"
    deck = DynaParser.read_string("*KEYWORD\n*SET_NODE_LIST\n" + head
                                  + "         1         2\n*END\n")
    kw = deck.filter("*SET_NODE")[0]
    assert kw.sid == 5 and kw.header["its"] == 1
