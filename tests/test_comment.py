"""*COMMENT -- a commented-out keyword card, preserved verbatim.

Preprocessors comment a keyword out by prefixing its line with ``*COMMENT`` on the
same line (``*COMMENT*CONTACT_...``); the whole card (that line + its data lines) is
then inert but must be preserved on round-trip.
"""

from __future__ import annotations

from HBMToolbox.DynaParser import CommentKeyword, read_string
from HBMToolbox.DynaParser.keywords.contact import ContactKeyword
from HBMToolbox.DynaParser.keywords.node import NodeKeyword


def _deck_with_commented_contact() -> str:
    return (
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "*COMMENT*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID\n"
        "         1contact_name\n"
        "         5         7         3         3\n"
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
        "         9        11         3         3\n*END\n")


def test_glued_comment_card_is_inert_but_kept() -> None:
    deck = read_string(_deck_with_commented_contact())
    assert "*COMMENT*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID" not in deck.unsupported_names
    # only the real contact is live; the commented one is not
    assert len([k for k in deck.keywords if isinstance(k, ContactKeyword)]) == 1
    comments = [k for k in deck.keywords if isinstance(k, CommentKeyword)]
    assert len(comments) == 1
    # the whole card (glued line + its data lines) is preserved verbatim
    assert comments[0].write() == [
        "*COMMENT*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID",
        "         1contact_name",
        "         5         7         3         3"]


def test_glued_comment_round_trips_and_is_idempotent() -> None:
    first = read_string(_deck_with_commented_contact()).write_string()
    assert "*COMMENT*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID" in first
    assert read_string(first).write_string() == first


def test_bare_comment_block_does_not_disable_the_next_keyword() -> None:
    # a free-text *COMMENT block on its own is just a comment: the *NODE that
    # follows it (a separate block) stays live
    deck = read_string(
        "*KEYWORD\n"
        "*COMMENT\n a free-form note\n more note text\n"
        "*NODE\n       1             0.0             0.0             0.0\n*END\n")
    ids, _ = deck.geometry.node_coordinate_table()
    assert ids.tolist() == [1]                          # node 1 is live
    (comment,) = [k for k in deck.keywords if isinstance(k, CommentKeyword)]
    assert comment.write() == ["*COMMENT", " a free-form note", " more note text"]
    assert any(isinstance(k, NodeKeyword) and len(k.table) for k in deck.keywords)


def test_spaced_comment_form_is_also_inert() -> None:
    # *COMMENT followed by a space then the keyword is commented out too
    deck = read_string(
        "*KEYWORD\n"
        "*COMMENT *NODE\n       9             1.0             1.0             1.0\n"
        "*NODE\n       1             0.0             0.0             0.0\n*END\n")
    ids, _ = deck.geometry.node_coordinate_table()
    assert ids.tolist() == [1]                          # node 9 (commented) is not live


def test_a_conversion_names_a_commented_out_card_rather_than_passing_over_it() -> None:
    """A comment block is not converted -- but it must not be converted *silently*.

    LS-DYNA does not act on the block, so nothing in it is scaled, and that is
    the whole problem: the thickness inside a commented-out ``*SECTION_SHELL``
    stays in the source units, and is wrong on the day somebody uncomments it.
    A report that called such a deck complete would hide exactly that.
    """
    from HBMToolbox.Tools.units import convert_deck

    deck = read_string(
        "*KEYWORD\n"
        "*COMMENT\nUnits of this model are mm.\n"
        "*COMMENT*SECTION_SHELL\n"
        "         9         2       1.0\n"
        "       2.5       2.5       2.5       2.5\n"
        "*SECTION_SHELL\n"
        "         8         2       1.0\n"
        "       2.5       2.5       2.5       2.5\n*END\n")
    report = convert_deck(deck, "kg-mm-ms", "kg-m-s")

    # the live card converts; the commented-out one keeps its text exactly
    live = [k for k in deck.keywords
            if k.name == "*SECTION_SHELL" and not isinstance(k, CommentKeyword)]
    assert live[0]["t1"] == 0.0025
    commented = [k for k in deck.keywords if k.name == "*COMMENT*SECTION_SHELL"]
    assert commented[0].body_lines[1] == "       2.5       2.5       2.5       2.5"

    # and both blocks are named, with the reason they were left alone
    assert not report.complete
    named = {skip.what: skip.why for skip in report.skipped}
    assert "*COMMENT*SECTION_SHELL" in named
    assert "commented out" in named["*COMMENT*SECTION_SHELL"]
    # the free-text block too: "units of this model are mm" is a claim the
    # conversion has just made false, which is worth a line in the report
    assert "*COMMENT" in named
