"""Typed parsing of otherwise-unmodeled cards (core.cards.Cards)."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.cards import Cards
from HBMToolbox.DynaParser.core.field import ParameterRef


def test_cards_parse_types_and_blanks() -> None:
    blank = " " * 10
    line = f"{100:>10}{blank}{1.5:>10}{'&lc':>10}{'FLAG':>10}"
    cards = Cards.parse([line])
    assert cards.rows == [[100, None, 1.5, ParameterRef("lc", "&lc"), "FLAG"]]
    # int stays int, real stays float, blank -> None, &name -> ref, text kept.
    assert isinstance(cards[0][0], int) and isinstance(cards[0][2], float)


def test_cards_roundtrip_and_trailing_blanks_dropped() -> None:
    cards = Cards.parse([f"{0:>10}{0.0:>10}{'':>10}"])
    assert cards.rows == [[0, 0.0]]            # trailing blank column dropped
    assert cards.write() == ["         0       0.0"]


def test_cards_edit_reformats() -> None:
    cards = Cards.parse(["       100       0.0"])
    cards[0][0] = 250
    cards[0][1] = 2.5
    assert cards.write() == ["       250       2.5"]


def test_material_unmodelled_cards_are_dropped() -> None:
    blank = " " * 10
    # *MAT_NULL is a single-card material. The verbatim read is disabled, so any
    # card past the modelled layout is dropped on read and never written back --
    # with a warning, and not taken for a second material: its first field is
    # no material id.
    src = ("*KEYWORD\n*MAT_NULL\n"
           "         9   1.0e-9       0.0       0.0\n"
           f"{blank}{blank}{blank}{50:>10}\n*END\n")
    with pytest.warns(UserWarning, match="1 card.s. past the modelled layout"):
        deck = DynaParser.read_string(src)
    assert len(deck.materials) == 1
    mat = deck.materials[0]
    assert mat.extra.rows == []
    assert "50" not in "\n".join(mat.write())
