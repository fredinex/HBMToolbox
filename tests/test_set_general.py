"""``*SET_*_GENERAL``: editing the option cards, and resolving what they select.

Two halves of one keyword. The first is that a general set is now built out of
typed :class:`SetOption` entries you can edit in place, while a card nobody
touched still leaves the deck exactly as it arrived. The second is the resolver:
what ``PART`` / ``SET`` / ``SET_SHELL`` expand to, and -- as much to the point --
what the resolver says when an option is one it cannot expand.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.set import SetNodeGeneralKeyword, SetOption

_MESH = (
    "*KEYWORD\n"
    "*PART\np five\n         5         1         1\n"
    "*PART\np six\n         6         1         1\n"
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


def _general(kind: str, sid: int, *cards: str) -> str:
    body = "".join(f"{c}\n" for c in cards)
    return f"*SET_{kind}_GENERAL\n{sid:>10}\n{body}"


def _opt(option: str, *operands: int) -> str:
    """An option card in the *right*-justified style some decks use."""
    return f"{option:>10}" + "".join(f"{e:>10}" for e in operands)


# -- editing ------------------------------------------------------------------

def test_an_entry_is_a_pair_and_an_object_at_once() -> None:
    entry = SetOption("part", [3, 5])
    option, operands = entry                       # unpacks
    assert (option, operands) == ("PART", [3, 5])  # and compares equal to the pair
    assert entry == ("PART", [3, 5])
    assert entry[0] == "PART" and len(entry) == 2


def test_operands_can_be_edited_in_place() -> None:
    deck = DynaParser.read_string(
        _MESH + _general("NODE", 1, _opt("NODE", 1, 2, 3)) + "*END\n")
    kw = deck.filter("*SET_NODE_GENERAL")[0]

    kw.entries[0].ids.remove(2)
    kw.entries[0].ids.append(9)

    assert kw.options == [("NODE", [1, 3, 9])]
    # and it is what the deck now says, not just what the object holds
    reread = DynaParser.read_string(deck.write_string())
    assert reread.filter("*SET_NODE_GENERAL")[0].options == [("NODE", [1, 3, 9])]


def test_the_option_itself_can_be_changed() -> None:
    kw = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 1}).add_item("NODE", [7])
    kw.entries[0].option = "dnode"                 # normalised on assignment
    assert kw.options == [("DNODE", [7])]
    assert kw.entries[0].removes and kw.entries[0].base_option == "NODE"


def test_entries_are_a_list_and_order_is_the_meaning() -> None:
    kw = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 1})
    kw.add_item("PART", [5]).add_item("DNODE", [2])

    # A general set is populated in order, so editing it is list work: this moves
    # the removal in front of the addition, which is a different set.
    kw.entries.reverse()
    assert kw.options == [("DNODE", [2]), ("PART", [5])]
    assert DynaParser.read_string(
        _MESH + "\n".join(kw.write()) + "\n*END\n").evaluate_set(1).ids.tolist() == [1, 2, 3, 4]

    del kw.entries[0]
    assert kw.options == [("PART", [5])]


def test_remove_item_drops_by_option_and_not_its_removal() -> None:
    kw = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 1})
    kw.add_item("PART", [5]).add_item("DPART", [6]).add_item("PART", [7])

    assert kw.remove_item("part") == 2
    # DPART survives: dropping a removal would *add* members, which is not what
    # "remove the PART entries" can reasonably mean.
    assert kw.options == [("DPART", [6])]
    assert kw.remove_item("PART") == 0


def test_an_untouched_card_keeps_the_deck_s_own_column_style() -> None:
    # This deck right-justifies the option; the library renders it left-justified.
    text = _MESH + _general("NODE", 1, _opt("NODE", 1, 2), _opt("PART", 5)) + "*END\n"
    deck = DynaParser.read_string(text)
    kw = deck.filter("*SET_NODE_GENERAL")[0]
    assert kw.cards == ["      NODE         1         2", "      PART         5"]
    assert deck.write_string() == text

    # Touch one card and only that card is re-rendered, in the canonical layout.
    kw.entries[0].ids = [4]
    assert kw.cards == ["NODE               4", "      PART         5"]


def test_a_card_that_does_not_parse_is_carried_through() -> None:
    # An operand that is not an integer (a parameter reference) cannot be read as
    # ids. The card is kept exactly as written rather than dropped or raising --
    # and it names no option, so nothing resolves or remaps through it.
    text = _MESH + _general("NODE", 1, "      NODE      &top", _opt("PART", 5)) + "*END\n"
    deck = DynaParser.read_string(text)
    kw = deck.filter("*SET_NODE_GENERAL")[0]

    assert kw.options == [("PART", [5])]           # the unreadable card is not an option
    assert len(kw.entries) == 2                    # but it is still there
    assert deck.write_string() == text


def test_cards_can_still_be_assigned_as_text() -> None:
    kw = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 1})
    kw.cards = ["NODE               1         2", "PART               5"]
    assert kw.options == [("NODE", [1, 2]), ("PART", [5])]


def test_add_item_takes_a_copy_of_the_ids_it_is_given() -> None:
    ids = [1, 2]
    kw = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 1}).add_item("NODE", ids)
    ids.append(3)
    assert kw.options == [("NODE", [1, 2])]


def test_more_than_seven_operands_wrap_onto_further_cards() -> None:
    kw = SetNodeGeneralKeyword("*SET_NODE_GENERAL", {"sid": 1})
    kw.add_item("NODE", range(1, 11))
    assert len(kw.cards) == 2                      # seven per card is the limit
    # Re-read, that is two entries -- the same set said the same way.
    reread = DynaParser.read_string("*KEYWORD\n" + "\n".join(kw.write()) + "\n*END\n")
    assert [e.option for e in reread.filter("*SET_NODE_GENERAL")[0].options] == \
        ["NODE", "NODE"]
    assert reread.evaluate_set(1).ids.tolist() == list(range(1, 11))


# -- resolving ----------------------------------------------------------------

def test_a_node_set_resolves_through_another_node_set() -> None:
    deck = DynaParser.read_string(
        _MESH
        + "*SET_NODE_LIST\n        50\n         1         2         3\n"
        + _general("NODE", 1, _opt("SET_NODE", 50), _opt("DNODE", 2))
        + "*END\n")
    assert deck.evaluate_set(1, kind="node").ids.tolist() == [1, 3]


def test_a_node_set_resolves_through_an_element_set() -> None:
    # SET_SHELL contributes the nodes of that shell set's elements.
    deck = DynaParser.read_string(
        _MESH
        + "*SET_SHELL_LIST\n        60\n         2\n"
        + _general("NODE", 1, _opt("SET_SHELL", 60))
        + "*END\n")
    assert deck.evaluate_set(1, kind="node").ids.tolist() == [3, 4, 5, 6]


def test_a_part_set_resolves_through_other_part_sets_in_order() -> None:
    # The manual's own example: the same two options in the other order are not
    # the same set, because DSET only removes what has already been added.
    body = ("*SET_PART_LIST\n        30\n         5         6\n"
            "*SET_PART_LIST\n        40\n         6\n")
    first = DynaParser.read_string(
        _MESH + body + _general("PART", 1, _opt("SET", 30), _opt("DSET", 40)) + "*END\n")
    second = DynaParser.read_string(
        _MESH + body + _general("PART", 1, _opt("DSET", 40), _opt("SET", 30)) + "*END\n")

    assert first.evaluate_set(1, kind="part").ids.tolist() == [5]
    assert second.evaluate_set(1, kind="part").ids.tolist() == [5, 6]


def test_an_element_set_resolves_through_other_element_sets() -> None:
    deck = DynaParser.read_string(
        _MESH
        + "*SET_SHELL_LIST\n        70\n         1         2\n"
        + _general("SHELL", 1, _opt("SET", 70), _opt("DELEM", 1))
        + "*END\n")
    assert deck.evaluate_set(1, kind="shell").ids.tolist() == [2]


def test_an_option_that_cannot_be_expanded_is_named_not_dropped() -> None:
    # BOX selects by geometry, which no reading of the deck can expand. The set
    # still resolves as far as it can, and says how far that was: a False from
    # has_node_id here means "not among the nodes that could be worked out".
    deck = DynaParser.read_string(
        _MESH + _general("NODE", 1, _opt("BOX", 3), _opt("NODE", 1)) + "*END\n")
    ns = deck.evaluate_set(1, kind="node")

    assert ns.ids.tolist() == [1]
    assert not ns.complete and ns.unresolved == ("BOX",)
    assert deck.graph.node_sets[1].unresolved == ("BOX",)


def test_a_resolvable_set_says_so() -> None:
    deck = DynaParser.read_string(
        _MESH + _general("NODE", 1, _opt("PART", 5)) + "*END\n")
    ns = deck.evaluate_set(1, kind="node")
    assert ns.complete and ns.unresolved == ()


def test_the_same_gap_named_many_times_is_reported_once() -> None:
    deck = DynaParser.read_string(
        _MESH + _general("NODE", 1, _opt("BOX", 3), _opt("BOX", 4), _opt("VOL", 1))
        + "*END\n")
    assert deck.evaluate_set(1, kind="node").unresolved == ("BOX", "VOL")


def test_a_missing_member_set_is_a_gap_not_an_empty_one() -> None:
    # An undefined member makes the union smaller in exactly the way a genuinely
    # empty one does. The two must not read alike.
    deck = DynaParser.read_string(
        _MESH + _general("PART", 1, _opt("SET", 99)) + "*END\n")
    ps = deck.evaluate_set(1, kind="part")
    assert ps.ids.tolist() == []
    assert not ps.complete and ps.unresolved == ("part set 99 (undefined)",)


def test_a_gap_is_inherited_by_the_sets_built_on_it() -> None:
    deck = DynaParser.read_string(
        _MESH
        + _general("NODE", 1, _opt("BOX", 3))
        + "*SET_NODE_ADD\n         2\n         1\n"
        + "*END\n")
    added = deck.evaluate_set(2, kind="node")
    assert not added.complete and added.unresolved == ("BOX",)


def test_a_set_that_references_itself_stops_instead_of_recursing() -> None:
    deck = DynaParser.read_string(
        _MESH + _general("NODE", 1, _opt("NODE", 4), _opt("SET_NODE", 1)) + "*END\n")
    ns = deck.evaluate_set(1, kind="node")

    assert ns.ids.tolist() == [4]
    assert not ns.complete
    assert any("cyclic" in gap for gap in ns.unresolved)


def test_two_sets_that_reference_each_other_stop_too() -> None:
    deck = DynaParser.read_string(
        _MESH
        + _general("NODE", 1, _opt("SET_NODE", 2))
        + _general("NODE", 2, _opt("NODE", 6), _opt("SET_NODE", 1))
        + "*END\n")
    ns = deck.evaluate_set(1, kind="node")
    assert ns.ids.tolist() == [6]
    assert not ns.complete


def test_membership_is_asked_of_the_members_not_of_the_array() -> None:
    deck = DynaParser.read_string(
        _MESH + _general("NODE", 1, _opt("PART", 5)) + "*END\n")
    resolved = deck.graph.node_sets[1]

    assert resolved.has_node(1) and not resolved.has_node(5)
    assert 3 in resolved and len(resolved) == 4


@pytest.mark.parametrize("kind", ["NODE", "PART", "SHELL", "SOLID"])
def test_every_general_set_declares_the_kinds_of_its_options(kind: str) -> None:
    deck = DynaParser.read_string(_MESH + _general(kind, 1, _opt("PART", 5)) + "*END\n")
    kw = deck.filter(f"*SET_{kind}_GENERAL")[0]
    assert kw.OPTION_KINDS["PART"] == "part"
