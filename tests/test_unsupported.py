"""Unsupported keywords are collected, warned about, and written back verbatim.

They used not to be exported at all, which a model read and written again --
positioned, rescaled, trimmed -- lost without a word. They are still not
*read*: that is what the warning is for.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser

_TWO_UNKNOWN = (
    "*KEYWORD\n"
    "*SOME_UNSUPPORTED_KEYWORD\n"
    "       1       2\n"
    "*ANOTHER_UNKNOWN\n"
    "data\n"
    "*END\n"
)


def test_unsupported_collected_and_written_back_verbatim() -> None:
    deck = DynaParser.read_string(_TWO_UNKNOWN)

    # The two unknown keywords are collected for later implementation...
    assert deck.unsupported_names == ["*ANOTHER_UNKNOWN", "*SOME_UNSUPPORTED_KEYWORD"]
    # ...and written back exactly as read, before *END.
    assert deck.write_string() == _TWO_UNKNOWN
    # The old export is one switch away.
    assert deck.write_string(keep_unsupported=False) == "*KEYWORD\n*END\n"


def test_reading_warns_about_what_it_does_not_read(caplog) -> None:
    """Written back unchanged is not the same as understood: a transform or a
    renumbering does not reach into them. Said once per read, with the names."""
    with caplog.at_level("WARNING", logger="HBMToolbox.DynaParser.io.reader"):
        DynaParser.read_string(_TWO_UNKNOWN)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "*ANOTHER_UNKNOWN" in warnings[0] and "*SOME_UNSUPPORTED_KEYWORD" in warnings[0]
    assert "not read" in warnings[0]


def test_a_partial_read_does_not_call_what_it_left_out_unsupported(caplog) -> None:
    """``keywords=`` leaves supported keywords unparsed on purpose; they are kept
    and written back like unsupported ones, but warning about them would be
    warning about the caller's own request."""
    text = ("*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
            "*PART\npart\n         1         1         1\n*END\n")
    with caplog.at_level("WARNING", logger="HBMToolbox.DynaParser.io.reader"):
        deck = DynaParser.read_string(text, keywords=["*NODE"])
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "*PART\npart\n" in deck.write_string()


def test_a_structured_export_puts_them_back_in_their_own_file(tmp_path) -> None:
    (tmp_path / "child.k").write_text("*FOO_CHILD\n 7\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE\nchild.k\n*FOO_MAIN\n 8\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    deck.write_structured(tmp_path / "out")

    main = (tmp_path / "out" / "main.k").read_text(encoding="utf-8")
    child = (tmp_path / "out" / "child.k").read_text(encoding="utf-8")
    assert "*FOO_MAIN" in main and "*FOO_CHILD" not in main
    assert "*FOO_CHILD\n 7\n" in child

    deck.write_include("child.k", tmp_path / "one.k")
    assert "*FOO_CHILD\n 7\n" in (tmp_path / "one.k").read_text(encoding="utf-8")


def test_parse_error_names_keyword_and_location() -> None:
    # *HOURGLASS ihq is an int field; 'abc' cannot be parsed as int.
    text = "*KEYWORD\n*HOURGLASS\n         3       abc       0.1\n*END\n"
    with pytest.raises(ValueError, match=r"while reading \*HOURGLASS at <string>:2"):
        DynaParser.read_string(text)


_BACKENDS = ["python"] + (["rust:strict"] if DynaParser.rust_available() else [])


@pytest.mark.parametrize("backend", _BACKENDS)
def test_an_ignored_keyword_is_skipped_without_a_word(caplog, backend) -> None:
    """``*SUBSET`` (Primer's) is on the ignore list: not kept, not warned about,
    not written back -- its ``_``-options with it. A keyword that only starts
    with the same letters is not on it."""
    text = ("*KEYWORD\n*SUBSET\n$ primer\n       1       2\n*SUBSET_PART\n       3\n"
            "*SUBSETTLE\n       4\n*END\n")
    with caplog.at_level("WARNING", logger="HBMToolbox.DynaParser.io.reader"):
        deck = DynaParser.read_string(text, backend=backend)
    assert deck.unsupported_names == ["*SUBSETTLE"]
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "*SUBSETTLE" in warnings[0]
    assert "*SUBSET\n" not in warnings[0] and "*SUBSET_PART" not in warnings[0]
    assert deck.write_string() == "*KEYWORD\n*SUBSETTLE\n       4\n*END\n"


def test_a_deck_of_nothing_but_ignored_keywords_warns_about_nothing(caplog) -> None:
    with caplog.at_level("WARNING", logger="HBMToolbox.DynaParser.io.reader"):
        deck = DynaParser.read_string("*KEYWORD\n*SUBSET\n 1\n*END\n")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert deck.unsupported_names == []
