"""*EOS_* equation-of-state keywords."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_eos_gruneisen_two_cards() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*EOS_GRUNEISEN\n"
        "         1    0.4569      1.49       0.0       0.0      2.17       0.0       0.0\n"
        "       1.0                   0\n*END\n"
    )
    assert deck.unsupported_names == []
    eos = deck.filter("*EOS_GRUNEISEN")[0]
    assert eos["eosid"] == 1
    assert eos["c"] == 0.4569
    assert eos["gamma0"] == 2.17
    assert eos["v0"] == 1.0


def test_eos_gruneisen_title_option() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*EOS_GRUNEISEN_TITLE\nwater\n"
        "         1    0.4569      1.49       0.0       0.0      2.17       0.0       0.0\n"
        "       1.0                   0\n*END\n"
    )
    eos = deck.filter("*EOS_GRUNEISEN")[0]
    assert eos.title == "water"
    assert eos["eosid"] == 1
