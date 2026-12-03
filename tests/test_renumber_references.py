"""``Deck.renumber_references``: what changing an id takes besides its own card."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids

from block_model import deck_text

#: The shared viewer deck, plus a part set naming part 1 and a node set naming node 5.
_SETS = """*SET_PART_LIST
        70
         1
*SET_NODE_LIST
        71
         5         6
*END"""


def _deck():
    return DynaParser.read_string(deck_text().replace("*END", _SETS))


def test_a_part_id_moves_its_elements_and_sets_with_it():
    deck = _deck()
    elements = deck.get_part_elements(1)
    deck.part(1).values["pid"] = 5                    # the card itself: the caller's
    found = deck.renumber_references(ids.PART, 1, 5)
    assert found.complete and found.references
    assert deck.get_part_elements(5) == elements and not deck.get_part_elements(1)
    assert 5 in deck.evaluate_set(70, "part")


def test_a_material_id_moves_every_part_naming_it():
    deck = _deck()
    assert sorted(deck.parts_using("material", 1)) == [1, 2]
    deck.renumber_references("material", 1, 9)
    assert deck.parts_using("material", 9) == [1, 2] and not deck.parts_using("material", 1)
    assert deck.part(1).values["secid"] == 1, "the section is a different kind"


def test_a_node_id_moves_its_elements_and_sets():
    deck = _deck()
    deck.renumber_references(ids.NODE, 5, 4242)
    assert 4242 in deck.evaluate_set(71, "node") and 5 not in deck.evaluate_set(71, "node")
    assert any((kw.connectivity == 4242).any() for kw in deck.keywords
               if hasattr(kw, "connectivity"))


def test_an_unused_or_unchanged_id_changes_nothing():
    deck = _deck()
    assert not deck.renumber_references("material", 99, 100).references
    found = deck.renumber_references("material", 1, 1)
    assert found.references and deck.parts_using("material", 1) == [1, 2]


def _airbag(rbid=-300, area="-901.0") -> str:
    def c10(*values):
        return "".join(f"{v:>10}" for v in values) + "\n"

    return ("*KEYWORD\n*AIRBAG_SIMPLE_AIRBAG_MODEL_ID\n"
            + f"{77:>10} bag\n"
            + c10(500, 1, rbid, 1.0, 1.0, 0.0, 0.0, 0.0)
            + c10(0.0, 0.0, 0.0, 0.0) * 3
            + c10(0.0, 0.0, 0.0, 900, 0.7, area, 0.0, 0.0)
            + c10(902, 0.0, 0.0, 0.0, 0.0, 0.0) + "*END\n")


def test_an_id_stored_negative_is_found_and_renumbered_with_its_sign():
    # RBID: a part id whose sign picks the sensor subroutine (SignedRef);
    # AREA: a curve id only when written negative (NumberRef).
    deck = DynaParser.read_string(_airbag())
    bag = deck.filter("*AIRBAG_SIMPLE")[0]
    found = deck.renumber_references(ids.PART, 300, 400)
    assert [r.ids for r in found.references] == [(300,)]
    assert bag["rbid"] == -400
    found = deck.renumber_references(ids.CURVE, 901, 905)
    assert [r.ids for r in found.references] == [(901,)]
    assert bag["area"] == -905.0 and isinstance(bag["area"], float)


def test_a_positive_value_of_a_negative_only_column_is_no_reference():
    deck = DynaParser.read_string(_airbag(area="901.0"))
    assert not ids.find_references(deck.keywords, ids.CURVE, [901]).references
    deck.renumber_references(ids.CURVE, 901, 905)
    assert deck.filter("*AIRBAG_SIMPLE")[0]["area"] == 901.0


def test_a_negative_sign_picks_the_kind_when_searching():
    text = ("*KEYWORD\n*PART_MOVE\n"
            + f"{1:>8}{0.0:>16}{0.0:>16}{0.0:>16}{-6:>8}{0:>8}\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*PART_MOVE")[0]
    assert not ids.find_references(deck.keywords, ids.COORDINATE, [6]).references
    assert ids.find_references(deck.keywords, ids.VECTOR, [6]).references
    deck.renumber_references(ids.VECTOR, 6, 60)
    assert kw["cid"] == -60
