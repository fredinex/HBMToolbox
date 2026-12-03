"""Concrete keyword classes are re-exported from the package top level."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_common_keyword_classes_exported() -> None:
    for name in ("NodeKeyword", "PartKeyword", "SectionShellKeyword",
                 "SectionSolidKeyword", "MatElastic", "HourglassKeyword",
                 "GroupKeyword", "ContactKeyword", "KeywordMarker", "EndMarker"):
        assert hasattr(DynaParser, name), name
        assert name in DynaParser.__all__, name


def test_exported_class_is_the_registered_one() -> None:
    # The re-exported class is the same object the reader resolves to.
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    assert DynaParser.NodeKeyword is NodeKeyword


def test_build_deck_via_top_level_classes() -> None:
    # A deck can be assembled without importing from ...keywords.*.
    deck = DynaParser.Deck()
    deck.add(DynaParser.KeywordMarker("*KEYWORD", "*KEYWORD", []))
    deck.add(DynaParser.EndMarker("*END", "*END", []))
    assert deck.write_string() == "*KEYWORD\n*END\n"
