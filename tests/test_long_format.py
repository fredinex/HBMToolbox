"""The input formats of LS-DYNA Vol I, Getting Started: "Long Format Input"
(*KEYWORD LONG=, or ``+`` after one keyword) and "I10 Format Input"
(*KEYWORD I10=Y, or ``%``).

LONG used to double every width, which is right for the 10- and 80-wide fields
only: *NODE came out as (I16, 3F32) where the manual says (I20, 3F20), so a
long deck from LS-DYNA did not read and one written here did not read in
LS-DYNA. And a ``+``, ``-`` or ``%`` after a keyword was dropped without a
word -- ``*NODE +`` read its long card at standard widths into node 0.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser


def _long_node_deck() -> str:
    nid = str(1000000001).rjust(20)          # 10-digit id needs > I8
    coords = "".join(s.rjust(20) for s in ("0.0", "0.0", "0.0"))
    return f"*KEYWORD LONG=Y\n*NODE\n{nid}{coords}\n*END\n"


def test_long_detected_and_parsed() -> None:
    deck = DynaParser.read_string(_long_node_deck())
    assert deck.long == "Y"
    node = deck.filter("*NODE")[0]
    assert node.ids.tolist() == [1000000001]   # 10-digit id parsed via I20


def test_long_roundtrip_is_byte_identical() -> None:
    src = _long_node_deck()
    assert DynaParser.read_string(src).write_string() == src


def test_long_yes_is_accepted() -> None:
    # LS-DYNA also permits the spelled-out form; it must scale fields the
    # same as LONG=Y, not silently fall back to standard 10-column widths.
    src = _long_node_deck().replace("LONG=Y", "LONG=YES")
    deck = DynaParser.read_string(src)
    assert deck.long == "Y"
    node = deck.filter("*NODE")[0]
    assert node.ids.tolist() == [1000000001]


def test_normal_mode_unaffected() -> None:
    # Without LONG, fields stay at the standard widths.
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n"
    )
    assert deck.long is None
    line = next(ln for ln in deck.write_string().splitlines() if ln.startswith("       1"))
    assert len(line) == 8 + 3 * 16


def test_a_single_include_is_saved_at_the_deck_s_widths(tmp_path) -> None:
    # export_include never saw the deck, so one include of a LONG model was
    # written at the default widths -- a file LS-DYNA reads back wrong.
    (tmp_path / "c.k").write_text(
        "*NODE\n       1             1.5             0.0             0.0\n",
        encoding="utf-8")
    (tmp_path / "m.k").write_text("*KEYWORD\n*INCLUDE\nc.k\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "m.k")
    deck.long = "Y"

    deck.write_include(deck.includes.by_name("c.k"), tmp_path / "single.k")
    deck.write_structured(tmp_path / "struct")

    single = (tmp_path / "single.k").read_text(encoding="utf-8")
    structured = (tmp_path / "struct" / "c.k").read_text(encoding="utf-8")
    assert single == structured
    node_line = next(ln for ln in single.splitlines() if not ln.startswith("*"))
    assert len(node_line) == 4 * 20          # (I20, 3F20)


def _node(deck):
    kw = deck.filter("*NODE")[0]
    return kw.ids.tolist(), kw.coordinates.tolist()


def test_the_widths_are_the_manuals() -> None:
    """(I20, 3F20) for *NODE and (I20, ...) for every element card under LONG;
    (I10, 3F16) under I10 -- read from exactly the columns the manual gives."""
    long = DynaParser.read_string(
        "*KEYWORD LONG=Y\n*NODE\n"
        + "123456789012".rjust(20) + "1.5".rjust(20) + "2.5".rjust(20)
        + "-3.5".rjust(20) + "\n*END\n")
    assert _node(long) == ([123456789012], [[1.5, 2.5, -3.5]])

    i10 = DynaParser.read_string(
        "*KEYWORD I10=Y\n*NODE\n"
        + "123456789".rjust(10) + "1.5".rjust(16) + "2.5".rjust(16)
        + "3.5".rjust(16) + "\n*END\n")
    assert i10.i10 and _node(i10) == ([123456789], [[1.5, 2.5, 3.5]])
    line = next(ln for ln in i10.write_string().splitlines() if "123456789" in ln)
    assert line.startswith(" 123456789")          # I10, not I8


def test_long_s_reads_standard_input() -> None:
    """``LONG=S`` makes LS-DYNA's *structured* output long and reads standard
    input -- the manual's words. It used to be read long like ``Y``."""
    deck = DynaParser.read_string(
        "*KEYWORD LONG=S\n*NODE\n       7             1.0             2.0"
        "             3.0\n*END\n")
    assert deck.long == "S"
    assert _node(deck) == ([7], [[1.0, 2.0, 3.0]])
    assert "       7             1.0" in deck.write_string()


def test_long_with_spaces_around_the_equals_sign() -> None:
    """LS-DYNA's own release notes write ``*KEYWORD long = yes``, which a split
    on whitespace missed -- and the long deck was then read as standard."""
    deck = DynaParser.read_string(_long_node_deck().replace("LONG=Y", "long = yes"))
    assert deck.long == "Y"
    assert _node(deck)[0] == [1000000001]


@pytest.mark.parametrize(("header", "card", "mode"), [
    ("*NODE +", "5".rjust(20) + "1.5".rjust(20) + "2.5".rjust(20) + "3.5".rjust(20),
     "long"),
    ("*NODE %", "123456789".rjust(10) + "1.5".rjust(16) + "2.5".rjust(16)
     + "3.5".rjust(16), "i10"),
    ("*NODE%", "123456789".rjust(10) + "1.5".rjust(16) + "2.5".rjust(16)
     + "3.5".rjust(16), "i10"),
])
def test_one_keyword_in_its_own_format(header, card, mode) -> None:
    """``+`` after a keyword reads that keyword long, ``%`` reads it I10, and
    it is written back the same way -- a nine-digit id read from ``*NODE %``
    has no I8 field in a standard deck to go into."""
    src = f"*KEYWORD\n{header}\n{card}\n*END\n"
    deck = DynaParser.read_string(src)
    node = deck.filter("*NODE")[0]
    assert node.format_mode == mode
    assert node.coordinates.tolist() == [[1.5, 2.5, 3.5]]
    assert node.ids.tolist()[0] in (5, 123456789)
    again = DynaParser.read_string(deck.write_string())
    assert _node(again) == _node(deck)
    assert again.filter("*NODE")[0].format_mode == mode


def test_minus_reads_one_keyword_standard_inside_a_long_deck() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD LONG=Y\n*NODE -\n       7             1.0             2.0"
        "             3.0\n*END\n")
    assert _node(deck) == ([7], [[1.0, 2.0, 3.0]])
    assert "*NODE -" in deck.write_string()


def test_a_suffixed_include_reads_its_file_in_that_format(tmp_path) -> None:
    """``*INCLUDE +`` makes every keyword of the included file long. On a flat
    export the *INCLUDE line itself is gone, so each of those keywords carries
    its own ``+`` rather than being written at standard widths."""
    (tmp_path / "child.k").write_text(
        "*NODE\n" + "5".rjust(20) + "1.5".rjust(20) + "2.5".rjust(20)
        + "3.5".rjust(20) + "\n", encoding="utf-8")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE +\nchild.k\n*END\n",
                                     encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    assert _node(deck) == ([5], [[1.5, 2.5, 3.5]])

    flat = DynaParser.read_string(deck.write_string())
    assert _node(flat) == _node(deck)
    assert "*NODE +" in deck.write_string()

    deck.write_structured(tmp_path / "out")
    again = DynaParser.read(tmp_path / "out" / "main.k")
    assert _node(again) == _node(deck)


# -- a format chosen after reading ------------------------------------------------ #

_WIDE = """\
*KEYWORD 100m
*INCLUDE
mesh.k
*END
"""
_MESH = """\
*KEYWORD
*NODE
99999999             0.0             0.0             0.0
*END
"""


@pytest.mark.parametrize("attr, value, option",
                         [("i10", True, "I10=Y"), ("long", "Y", "LONG=Y")])
def test_a_format_set_after_reading_is_announced_in_every_file(tmp_path, attr, value,
                                                              option):
    # A merge whose ids no longer fit eight columns sets I10 on the deck; the
    # *KEYWORD lines were written as read, announcing standard columns over
    # wide ones -- a deck that could not be read back.
    (tmp_path / "main.k").write_text(_WIDE)
    (tmp_path / "mesh.k").write_text(_MESH)
    deck = DynaParser.read(str(tmp_path / "main.k"))
    setattr(deck, attr, value)
    node = next(k for k in deck.keywords if k.name == "*NODE")
    node.table.columns["nid"][0] = 123456789                 # nine digits
    deck.write_structured(tmp_path / "out")
    for name in ("main.k", "mesh.k"):
        first = (tmp_path / "out" / name).read_text().splitlines()[0]
        assert option in first, (name, first)
    assert (tmp_path / "out" / "main.k").read_text().startswith("*KEYWORD 100m")
    again = DynaParser.read(str(tmp_path / "out" / "main.k"))
    assert next(k for k in again.keywords if k.name == "*NODE").ids.tolist() == [123456789]


def test_a_deck_set_back_to_standard_drops_the_option(tmp_path):
    (tmp_path / "main.k").write_text("*KEYWORD I10=Y\n*NODE\n         1"
                                     "             0.0             0.0             0.0\n*END\n")
    deck = DynaParser.read(str(tmp_path / "main.k"))
    assert deck.i10
    deck.i10 = False
    text = deck.write_string()
    assert text.splitlines()[0] == "*KEYWORD"
    again = DynaParser.read_string(text)
    assert not again.i10 and again.filter("*NODE")[0].ids.tolist() == [1]


@pytest.mark.parametrize(("text", "expected"), [
    ("*KEYWORD LONG=Y\n*NODE\n", ("Y", False)),
    ("$ a comment\n\n   \n*KEYWORD I10=YES\n", (None, True)),
    ("*KEYWORD long = yes", ("Y", False)),                  # no final newline
    ("\r\n$ crlf\r\n*KEYWORD LONG=S\r\n", ("S", False)),
    ("*NODE\n*KEYWORD LONG=Y\n", (None, False)),            # must come first
    ("", (None, False)),
    ("$ only comments\n$\n", (None, False)),
])
def test_the_format_is_read_off_the_head_of_the_file(text, expected) -> None:
    from HBMToolbox.DynaParser.io.reader import _detect_format

    assert _detect_format(text) == expected


def test_reading_the_format_does_not_copy_the_file() -> None:
    # It split the whole text to look at its first line: 20 MiB more for an
    # 11 MB deck, on the Rust path, which never splits it otherwise.
    import tracemalloc

    from HBMToolbox.DynaParser.io.reader import _detect_format

    body = "".join(f"{i:8d}{0.5 * i:16.6f}{0.0:16.6f}{0.0:16.6f}\n"
                   for i in range(1, 100_001))
    text = "$ head\n*KEYWORD LONG=Y\n*NODE\n" + body + "*END\n"
    tracemalloc.start()
    try:
        assert _detect_format(text) == ("Y", False)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < len(text) / 100, f"{peak} bytes for a {len(text)}-byte text"
