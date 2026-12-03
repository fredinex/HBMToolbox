"""``*HASH`` / ``*HASH_END`` -- the block whose contents are its meaning."""

from __future__ import annotations

from pathlib import Path

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids

_SRC = (
    "*KEYWORD\n"
    "*HASH\n"
    "supplier restraint model\n"
    "*PART\n"
    "belt\n"
    "         7         3         4\n"
    "*MAT_ELASTIC\n"
    "         4       2.0  200000.0       0.3\n"
    "*SECTION_SHELL\n"
    "         3         2       0.0         3\n"
    "       1.0       1.0       1.0       1.0\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "*HASH_END\n"
    "*PART\n"
    "seat\n"
    "         9         3         4\n"
    "*END\n"
)


def _block(deck):
    return deck.hash_blocks[0]


def test_a_block_records_what_it_frames() -> None:
    deck = DynaParser.read_string(_SRC)
    block = _block(deck)
    assert block.title == "supplier restraint model"
    assert [kw.name for kw in block.members] == [
        "*PART", "*MAT_ELASTIC", "*SECTION_SHELL", "*NODE"]
    assert not block.is_open and block.end.name == "*HASH_END"


def test_the_framed_keywords_are_still_the_deck_s_own() -> None:
    # Membership is recorded, not moved: everything that walks a deck -- the
    # graph, validate(), a renumber -- has to keep seeing them.
    deck = DynaParser.read_string(_SRC)
    assert [kw.values["pid"] for kw in deck.filter("*PART")] == [7, 9]
    assert deck.validate().ok
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert report.complete
    assert [kw.values["pid"] for kw in deck.filter("*PART")] == [107, 109]
    assert deck.filter("*NODE")[0].ids.tolist() == [101]


def test_export_order_does_not_scatter_a_block() -> None:
    # The whole point: canonical order would send the material to the materials
    # slot and the node to the nodes slot, leaving the two markers around
    # nothing. The part *outside* the block still goes to its own slot.
    lines = DynaParser.read_string(_SRC).write_string().splitlines()
    start, end = lines.index("*HASH"), lines.index("*HASH_END")
    # ... and in the order the deck wrote them, which is not the canonical one
    # (a material sorts above a section, which sorts above a part).
    assert [ln for ln in lines[start:end] if ln.startswith("*")] == [
        "*HASH", "*PART", "*MAT_ELASTIC", "*SECTION_SHELL", "*NODE"]
    assert lines[end + 1] == "*PART"                     # the unframed one, after
    assert lines.index("*PART", end) > end


def test_a_deck_with_a_block_round_trips() -> None:
    out = DynaParser.read_string(_SRC).write_string()
    assert out == _SRC
    assert DynaParser.read_string(out).write_string() == out


def test_two_blocks_keep_their_own_members() -> None:
    src = (
        "*KEYWORD\n"
        "*HASH\nfirst\n"
        "*NODE\n       1             0.0             0.0             0.0\n"
        "*HASH_END\n"
        "*HASH\nsecond\n"
        "*NODE\n       2             1.0             0.0             0.0\n"
        "*HASH_END\n*END\n"
    )
    deck = DynaParser.read_string(src)
    first, second = deck.hash_blocks
    assert [kw.ids.tolist() for kw in first.members] == [[1]]
    assert [kw.ids.tolist() for kw in second.members] == [[2]]
    assert deck.write_string() == src


def test_an_unterminated_block_frames_the_rest_of_its_file_but_not_past_end() -> None:
    # LS-DYNA hashes to the terminator; without one the block reaches the end of
    # the input, which is *END -- and what a preprocessor writes after *END is
    # written after it again rather than dragged up into the block.
    src = ("*KEYWORD\n*HASH\nunterminated\n"
           "*PART\np\n         5         3         4\n"
           "*END\n*GROUP\nENTITY_GROUP,g\n")
    deck = DynaParser.read_string(src)
    block = _block(deck)
    assert block.is_open
    assert [kw.name for kw in block.members] == ["*PART"]
    assert deck.write_string() == src


def test_a_lone_hash_end_round_trips() -> None:
    # An end whose beginning is elsewhere is still a card in the file.
    src = "*KEYWORD\n*HASH_END\n*PART\np\n         5         3         4\n*END\n"
    assert DynaParser.read_string(src).write_string() == src


def test_an_include_inside_a_block_contributes_its_card_not_its_file(
        tmp_path: Path) -> None:
    # The hash covers the text between the markers: the *INCLUDE card is in it,
    # the file it names is not. So the child's keywords are not members, and are
    # written outside the block.
    (tmp_path / "child.k").write_text(
        "*KEYWORD\n*NODE\n       9             1.0             0.0             0.0\n*END\n",
        encoding="utf-8")
    master = tmp_path / "main.k"
    master.write_text(
        "*KEYWORD\n*HASH\nframed\n"
        "*NODE\n       1             0.0             0.0             0.0\n"
        "*INCLUDE\nchild.k\n"
        "*HASH_END\n*END\n", encoding="utf-8")
    deck = DynaParser.read(master)
    block = _block(deck)
    assert [kw.name for kw in block.members] == ["*NODE", "*INCLUDE"]
    assert {kw.source_include.filename for kw in block.members} == {"main.k"}
    lines = deck.write_string().splitlines()
    inside = lines[lines.index("*HASH"):lines.index("*HASH_END")]
    assert "       9             1.0             0.0             0.0" not in inside
