"""*GROUP blocks: parsing after *END, round-trip, and the deck builder."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_group_parsed_after_end() -> None:
    src = (
        "*KEYWORD\n*END\n"
        "*GROUP\noccupant\n1\nPART 100:199\n"
        "*GROUP\nseat\n2\nPART 200:200\nPART 300:399\n"
    )
    deck = DynaParser.read_string(src)
    groups = deck.groups
    assert [g.group_name for g in groups] == ["occupant", "seat"]
    assert [g.gid for g in groups] == [1, 2]
    assert groups[0].part_ranges == [(100, 199)]
    assert groups[1].part_ranges == [(200, 200), (300, 399)]
    assert deck.unsupported_names == []


def test_group_round_trip() -> None:
    src = (
        "*KEYWORD\n*END\n"
        "*GROUP\noccupant\n1\nPART 100:199\n"
        "*GROUP\nseat\n2\nPART 200:200\nPART 300:399\n"
    )
    assert DynaParser.read_string(src).write_string() == src


def test_group_written_after_end() -> None:
    # *GROUP is added before *END in insertion order but must be written last.
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    deck.add_group(1, "occupant", [(100, 199)])
    out = deck.write_string()
    assert out.endswith("*END\n*GROUP\noccupant\n1\nPART 100:199\n")


def test_group_part_list_of_ids() -> None:
    # A group can list part ids on one line: 'PART pid1 pid2 pid3' (primer.pdf
    # 9.24.2). Each id becomes a point range, and the block round-trips verbatim.
    src = "*KEYWORD\n*END\n*GROUP\noccupant\n1\nPART 100 200 300\n"
    deck = DynaParser.read_string(src)
    group = deck.groups[0]
    assert group.part_ranges == [(100, 100), (200, 200), (300, 300)]
    assert deck.write_string() == src


def test_group_primer_forms_do_not_raise() -> None:
    # The richer PRIMER forms -- an id line with visual attributes, ALL, BOX,
    # removal (-PART) and non-part entity lines -- parse without error, are kept
    # verbatim, and only positive PART ids surface as ranges.
    src = (
        "*KEYWORD\n*END\n*GROUP\n"
        "$<title>\ncabin\n$<label>\n"
        "7 R255G000B000 50 CURRENT * * * * UNBLANKED\n"
        "PART 100:199\n-PART 150 160\nPART ALL\n"
        "SHELL 1 2 3\nNODE 10:20 BOX 4\n"
    )
    deck = DynaParser.read_string(src)
    group = deck.groups[0]
    assert group.group_name == "cabin"
    assert group.gid == 7                       # first token of the id line
    assert group.part_ranges == [(100, 199)]    # removal / ALL / SHELL / NODE excluded
    assert deck.unsupported_names == []
    assert deck.write_string() == src           # exact round-trip


def test_membership_adds_first_then_removes() -> None:
    # primer.pdf 9.24.2: entities are added first, then removed -- the order of
    # the lines does not matter. A boxed add counts (the part is in, in part); a
    # boxed removal takes nothing out, as only the geometry could say what.
    src = (
        "*KEYWORD\n*END\n*GROUP\ncabin\n1\n"
        "-PART 150\nPART 100:199\nPART 500 BOX 3\n-PART 120 BOX 2\n"
        "*GROUP\neverything\n2\nPART ALL\n-PART 7:9\n"
    )
    cabin, everything = DynaParser.read_string(src).groups
    assert cabin.members([99, 100, 120, 150, 199, 500]) == [100, 120, 199, 500]
    assert everything.members([1, 7, 8, 9, 10]) == [1, 10]


def test_add_group_from_part_ids_writes_ranges_and_lists() -> None:
    # A run of three ids or more is a range, the rest a list (primer.pdf 9.24.2).
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    deck.add_group(deck.free_group_id(), "arm", parts=[12, 3, 10, 11, 5, 6])
    assert deck.write_string().endswith("*GROUP\narm\n1\nPART 10:12\nPART 3 5 6\n")
    assert deck.free_group_id() == 2
    assert [g.group_name for g in deck.groups_of_part(11)] == ["arm"]
    assert deck.groups_of_part(4) == []


def test_editing_a_read_group_keeps_what_it_does_not_model() -> None:
    # Comments, the id line's visual attributes, boxed and non-part lines stay
    # as read; only the plain part lines are rewritten, where they stood.
    src = (
        "*KEYWORD\n*END\n*GROUP\n$<title>\ncabin\n$<label>\n"
        "7 R255G000B000 50 CURRENT * * * * UNBLANKED\n"
        "PART 100:102\nSHELL 1 2 3\nPART 200 BOX 4\nPART 300\n"
    )
    deck = DynaParser.read_string(src)
    group = deck.groups[0]
    group.add_parts([400])
    group.remove_parts([101, 200])
    group.group_name = "car"
    assert deck.write_string() == (
        "*KEYWORD\n*END\n*GROUP\n$<title>\ncar\n$<label>\n"
        "7 R255G000B000 50 CURRENT * * * * UNBLANKED\n"
        "PART 100 102 300 400\n-PART 200\nSHELL 1 2 3\nPART 200 BOX 4\n"
    )
    again = DynaParser.read_string(deck.write_string()).groups[0]
    assert again.members([100, 101, 102, 200, 300, 400]) == [100, 102, 300, 400]


def test_a_part_taken_out_of_part_all_gets_a_removal_line() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*END\n*GROUP\nall\n1\nPART ALL\n")
    group = deck.groups[0]
    group.remove_parts([5])
    assert not group.contains_part(5) and group.contains_part(6)
    assert deck.write_string().endswith("PART ALL\n-PART 5\n")
    group.add_parts([5])                         # back in: the removal goes
    assert deck.write_string().endswith("*GROUP\nall\n1\nPART ALL\n")
