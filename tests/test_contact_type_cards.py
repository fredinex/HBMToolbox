"""The cards some ``*CONTACT_*`` types carry between Card 3 and Optional Card A.

R16 Vol I, *CONTACT: a TIEBREAK's (ERODING's, DRAWBEAD's ...) Card 4, then the
THERMAL cards, then the ORTHO_FRICTION cards, and only then Optional Cards A
to G. Read as Optional Card A, a TIEBREAK's OPTION became SOFT and every
optional card after it moved one place.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.contact import (
    _CARDS,
    _OPTIONAL_CARDS,
    TYPE_CARDS,
    ContactKeyword,
    type_cards,
)
from HBMToolbox.Tools.units import convert_deck
from HBMToolbox.Tools.units.catalog import FIELD_DIMENSIONS

C1 = "  80000000  89000003         1         2         0         0         1         1"
C2 = "       0.0       0.0       0.0       0.0       0.0         0       0.0       0.0"
C3 = "      0.01      0.01      10.0      10.0       1.0       1.0       0.0       0.0"


def _c10(*values) -> str:
    return "".join(f"{value:>10}" for value in values)


def _read(name: str, *cards: str):
    deck = DynaParser.read_string("*KEYWORD\n" + name + "\n" + "\n".join(cards) + "\n*END\n")
    return deck, deck.filter("*CONTACT")[0]


# THUMS AM50 V7.1's one tiebreak contact, as the model writes it: Card 4 with
# OPTION 11, then Optional Cards A, B and C (IGNORE = 1 on C).
THUMS_TIEBREAK = (
    "  89000002tiebreak",
    C1, C2, C3,
    "        11       3.0      0.15       1.0     300.0      30.0     0.025      0.03",
    "         0       0.0         0       0.0       0.0         0         0         0",
    "       0.0         0         0         0         0         0       0.0       0.0",
    "         0         1       0.0       0.0                           0.0         0",
)


def test_a_tiebreak_card_is_read_as_card_4_not_as_optional_card_a() -> None:
    _, contact = _read("*CONTACT_AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE_TIEBREAK_ID",
                       *THUMS_TIEBREAK)
    assert (contact.option, contact.nfls, contact.sfls, contact.param) == (11, 3.0, 0.15, 1.0)
    assert (contact.eraten, contact.erates, contact.ct2cn, contact.cn) == \
        (300.0, 30.0, 0.025, 0.03)
    # The optional cards are where the deck put them: SOFT 0 on A, IGNORE 1 on C.
    assert contact.soft == 0 and contact.depth == 0 and contact.sbopt == 0.0
    assert contact.ignore == 1
    assert contact.optional == 3 and contact.typed == 1
    assert not contact.extra.write()


def test_a_tiebreak_contact_writes_back_as_it_was_read() -> None:
    _, contact = _read("*CONTACT_AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE_TIEBREAK_ID",
                       *THUMS_TIEBREAK)
    written = contact.write()
    assert written[1:] == [THUMS_TIEBREAK[0], *THUMS_TIEBREAK[1:]]


@pytest.mark.parametrize(("name", "values", "count"), [
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", {}, 0),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_ID", {"option": 11}, 1),
    # DAMPING brings its card for OPTION 9 and 11 only.
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_DAMPING", {"option": 9}, 2),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_DAMPING", {"option": 6}, 1),
    # OPTION 13 / 14: the two *MAT_240 cards.
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK", {"option": 13.0}, 3),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_USER", {}, 3),
    ("*CONTACT_AUTOMATIC_SINGLE_SURFACE_TIEBREAK", {"option": 2}, 1),
    ("*CONTACT_AUTOMATIC_GENERAL_TIEBREAK_BEAM_OFFSET", {"option": 2}, 1),
    ("*CONTACT_TIEBREAK_NODES_TO_SURFACE_ID", {}, 1),
    ("*CONTACT_TIEBREAK_NODES_ONLY", {}, 1),
    ("*CONTACT_TIEBREAK_SURFACE_TO_SURFACE_ONLY", {}, 1),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_COMPOSITE", {}, 1),
    ("*CONTACT_AUTOMATIC_SINGLE_SURFACE_TIED", {}, 1),
    # A Mortar tied contact has no Card 4; a tied weld does, and for TEMP < 0
    # its user parameters, eight to a card.
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_MORTAR_TIED", {}, 0),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIED_WELD", {"temp": 500.0, "ntprm": 10}, 1),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIED_WELD", {"temp": -1.0, "ntprm": 10}, 3),
    ("*CONTACT_CONSTRAINT_NODES_TO_SURFACE", {}, 1),
    ("*CONTACT_DRAWBEAD", {}, 1),
    ("*CONTACT_DRAWBEAD_BENDING_INITIALIZE", {"nbead": 3}, 4),
    ("*CONTACT_ERODING_SINGLE_SURFACE", {}, 1),
    ("*CONTACT_NODES_TO_SURFACE_INTERFERENCE", {}, 1),
    ("*CONTACT_RIGID_BODY_ONE_WAY_TO_RIGID_BODY", {}, 1),
    ("*CONTACT_SURFACE_TO_SURFACE_CONTRACTION_JOINT", {}, 1),
    # THERMAL: one card; THERMAL_FRICTION a second, and |FORMULA| user
    # constants for FORMULA < 0. ORTHO_FRICTION: four cards. Neither is a
    # TIEBREAK's FRICTION.
    ("*CONTACT_SURFACE_TO_SURFACE_THERMAL", {}, 1),
    ("*CONTACT_SURFACE_TO_SURFACE_THERMAL_FRICTION", {"formula": -3}, 3),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ORTHO_FRICTION", {}, 4),
    ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_THERMAL_ORTHO_FRICTION", {}, 5),
    # The ID / TITLE / MPP options bring none of these.
    ("*CONTACT_AUTOMATIC_SINGLE_SURFACE_MPP_ID", {}, 0),
    ("*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID_BEAM_OFFSET", {}, 0),
])
def test_how_many_type_cards_a_contact_carries(name, values, count) -> None:
    assert len(type_cards(name, values)) == count


def test_a_later_type_card_follows_a_value_read_on_an_earlier_one() -> None:
    """OPTION 13 on Card 4 brings Cards 4.1b and 4.2b; Card A comes after them."""
    _, contact = _read("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                       C1, C2, C3,
                       _c10(13, 1.0, 2.0, 0.5),
                       _c10(0.3, 0.4, 1.0, 5.0, 6.0, 1.0, 0.5, 0),
                       _c10(0.7, 0.8, 1.0, 7.0, 8.0, 1.0, 0.5, 0),
                       _c10(2, 0.1))
    assert contact.typed == 3
    assert (contact.g1c_0, contact.t0, contact.g2c_0, contact.s1) == (0.3, 5.0, 0.7, 8.0)
    assert contact.soft == 2 and contact.sofscl == 0.1


def test_the_eroding_isym_is_not_optional_card_bs() -> None:
    _, contact = _read("*CONTACT_ERODING_SINGLE_SURFACE", C1, C2, C3,
                       _c10(1, 1, 1), _c10(0), _c10(0.0, 0, 0, 0, 0))
    assert (contact.isym_eroding, contact.erosop, contact.iadj) == (1, 1, 1)
    assert contact.isym == 0


def test_a_block_that_ends_before_its_card_4_is_not_padded() -> None:
    _, contact = _read("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK", C1, C2, C3)
    assert contact.typed == 0
    assert contact.write()[1:] == [C1, C2, C3]


def test_a_contact_made_in_code_writes_its_card_4() -> None:
    contact = ContactKeyword("*CONTACT_TIEBREAK_SURFACE_TO_SURFACE",
                             {"surfa": 1, "surfb": 2, "nfls": 5.0, "sfls": 4.0})
    lines = contact.write()
    assert len(lines) == 5
    assert lines[4].startswith(f"{5.0:>10}{4.0:>10}")


def test_the_editor_shows_the_type_cards() -> None:
    cards = ContactKeyword.active_cards({"option": 13},
                                        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK")
    assert cards[3:6] == type_cards("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                                    {"option": 13})
    assert "option" in ContactKeyword.controlling_fields()


@pytest.mark.parametrize("name", [
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_DAMPING",
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_USER",
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_COMPOSITE_THERMAL_FRICTION_ORTHO_FRICTION",
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIED_WELD_THERMAL_FRICTION",
    "*CONTACT_DRAWBEAD_BENDING_INITIALIZE",
    "*CONTACT_ERODING_SURFACE_TO_SURFACE",
    "*CONTACT_RIGID_BODY_TWO_WAY_TO_RIGID_BODY",
])
def test_no_column_name_appears_twice_on_one_contact(name) -> None:
    """One ``values`` dict holds every card: a name on two of them would let
    one card's column overwrite the other's."""
    widest = {"option": 13, "temp": -1.0, "ntprm": 64, "formula": -64, "nbead": 1}
    cards = [*_CARDS, *type_cards(name, widest), *_OPTIONAL_CARDS]
    names = [f.name for card in cards for f in card.fields]
    repeated = sorted({n for n in names if names.count(n) > 1})
    assert not repeated, repeated


def test_every_type_card_column_has_a_dimension() -> None:
    table = FIELD_DIMENSIONS["*CONTACT"]
    missing = sorted({f.name for card in TYPE_CARDS for f in card.fields} - set(table))
    assert not missing, missing


def _missing_curves(name: str, *cards: str) -> list[int]:
    deck, _ = _read(name, *cards)
    return sorted(d.missing_id for d in deck.validate().dangling if d.kind == "curve")


def test_a_type_card_curve_is_a_reference() -> None:
    """A rigid contact's force curve, a tiebreak's fracture energy curve: a
    curve that is not there is a dangling reference, not a number."""
    assert _missing_curves("*CONTACT_RIGID_BODY_ONE_WAY_TO_RIGID_BODY", C1, C2, C3,
                           _c10(7, 1, 0.0, "", 8, 0.0, 9)) == [7, 8, 9]
    assert _missing_curves("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK", C1, C2, C3,
                           _c10(13), _c10(0, 0, 0, 0, 0, 0, 0, 21),
                           _c10(0, 0, 0, 0, 0, 0, 0, 22)) == [21, 22]


def test_a_tiebreak_strength_is_a_curve_only_for_option_minus_9_and_minus_11() -> None:
    assert _missing_curves("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK_MORTAR",
                           C1, C2, C3, _c10(-9, 31, 32, 0.0, 33, 34)) == [31, 32, 33, 34]
    assert _missing_curves("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                           C1, C2, C3, _c10(9, 31, 32, 0.0, 33, 34)) == []


def test_a_tiebreak_card_converts_with_the_deck() -> None:
    """kg-mm-ms to t-mm-s: a stress (GPa to MPa) by 1e3, an energy release rate
    (stress x length) by 1e3, OPTION and the damage exponent PARAM not at all."""
    deck, contact = _read("*CONTACT_AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE_TIEBREAK_ID",
                          *THUMS_TIEBREAK)
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert contact.option == 11 and contact.param == 1.0
    assert contact.nfls == pytest.approx(3.0e3) and contact.sfls == pytest.approx(150.0)
    assert contact.eraten == pytest.approx(3.0e5) and contact.erates == pytest.approx(3.0e4)
    assert contact.cn == pytest.approx(30.0)                 # stress per length
    assert report.ok


def test_a_tiebreak_param_is_a_length_for_option_6() -> None:
    deck, contact = _read("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                          C1, C2, C3, _c10(6, 1.0, 1.0, 0.5))
    convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert contact.param == pytest.approx(0.5)               # mm stays mm
    deck, contact = _read("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                          C1, C2, C3, _c10(6, 1.0, 1.0, 0.5))
    convert_deck(deck, "kg-mm-ms", "kg-m-s")
    assert contact.param == pytest.approx(0.5e-3)            # mm -> m


def test_tiebreak_13_with_negative_param_has_the_rfiltf_card() -> None:
    """The draft manual's Card 4.3b: OPTION 13 / 14 and PARAM < 0, after Card 4.2b."""
    assert len(type_cards("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                          {"option": 13, "param": -1.0})) == 4
    assert len(type_cards("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                          {"option": 14, "param": 1.0})) == 3
    assert len(type_cards("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
                          {"option": 11, "param": -1.0})) == 1
    cards = (C1, C2, C3,
             _c10(14, 1.0, 2.0, -0.5),
             _c10(0.3, 0.4, 1.0, 5.0, 6.0, 1.0, 0.5, 0),
             _c10(0.7, 0.8, 1.0, 7.0, 8.0, 1.0, 0.5, 0),
             _c10(0.95),
             _c10(2, 0.1))
    _, contact = _read("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK", *cards)
    assert contact.typed == 4
    assert contact.rfiltf == 0.95 and contact.s1 == 8.0
    assert contact.soft == 2 and contact.sofscl == 0.1
    assert contact.write()[1:] == list(cards)


def test_optional_card_g_cspothin_ibeams2s_and_tie_opt() -> None:
    zeros = _c10(*[0] * 8)
    card_g = _c10("", 0.5, 0.8, 1, 2)
    _, contact = _read("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", C1, C2, C3,
                       *[zeros] * 6, card_g)
    assert (contact.shloff, contact.cspothin, contact.ibeams2s, contact.tie_opt) == \
        (0.5, 0.8, 1, 2)
    assert contact.write()[-1] == card_g
