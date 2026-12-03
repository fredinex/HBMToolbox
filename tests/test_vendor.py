"""``*VENDOR_BEGIN`` / ``*VENDOR_END`` -- the block a vendor's license is good for."""

from __future__ import annotations

from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.vendor import VendorBeginKeyword

_SRC = (
    "*KEYWORD\n"
    "*VENDOR_BEGIN\n"
    "ACME      key-bound vendor string 42\n"
    "*PART\n"
    "belt\n"
    "         7         3         4\n"
    "*MAT_ELASTIC\n"
    "         4       2.0  200000.0       0.3\n"
    "*VENDOR_END\n"
    "*PART\n"
    "seat\n"
    "         9         3         4\n"
    "*END\n"
)


def _block(deck) -> VendorBeginKeyword:
    return deck.vendor_blocks[0]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_the_card_and_what_the_block_frames(backend: str) -> None:
    deck = DynaParser.read_string(_SRC, backend=backend)
    block = _block(deck)
    assert block.vendor == "ACME"
    assert block.vendor_string == "key-bound vendor string 42"
    assert [kw.name for kw in block.members] == ["*PART", "*MAT_ELASTIC"]
    assert not block.is_open and block.end.name == "*VENDOR_END"


def test_the_framed_keywords_are_still_the_deck_s_own() -> None:
    deck = DynaParser.read_string(_SRC)
    assert [kw.values["pid"] for kw in deck.filter("*PART")] == [7, 9]


def test_export_order_does_not_scatter_a_block() -> None:
    # The license holds only inside the block: the material must not go to the
    # materials slot, nor the part to the parts slot.
    out = DynaParser.read_string(_SRC).write_string()
    assert out == _SRC
    assert DynaParser.read_string(out).write_string() == out


def test_the_vendor_string_is_kept_verbatim() -> None:
    # The license key is bound to it: inner blanks, a right-aligned name field.
    src = ("*KEYWORD\n*VENDOR_BEGIN\n      ACME  two  blanks\n"
           "*PART\np\n         5         3         4\n*VENDOR_END\n*END\n")
    deck = DynaParser.read_string(src)
    assert (_block(deck).vendor, _block(deck).vendor_string) == ("ACME", "  two  blanks")
    assert deck.write_string() == src


def test_a_new_vendor_is_padded_to_its_field_and_a_long_one_refused() -> None:
    block = VendorBeginKeyword(vendor="ACME", vendor_string="string")
    assert block.write() == ["*VENDOR_BEGIN", "ACME      string"]
    block.vendor = "ELEVENCHARS"
    with pytest.raises(ValueError, match="longer than 10"):
        block.write()


def test_an_encrypted_section_stays_in_its_block() -> None:
    # The usual content of a vendor block: ciphertext right under the card.
    src = ("*KEYWORD\n"
           "*VENDOR_BEGIN\nACME      string\n"
           "-----BEGIN PGP MESSAGE-----\nhQEMA123\n-----END PGP MESSAGE-----\n"
           "*VENDOR_END\n"
           "*PART\np\n         5         3         4\n"
           "-----BEGIN PGP MESSAGE-----\nhQEMA456\n-----END PGP MESSAGE-----\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    assert [b.lines[1] for b in _block(deck).members] == ["hQEMA123"]
    out = deck.write_string()
    lines = out.splitlines()
    inside = lines[lines.index("*VENDOR_BEGIN"):lines.index("*VENDOR_END")]
    assert "hQEMA123" in inside and "hQEMA456" not in inside
    assert DynaParser.read_string(out).write_string() == out


def test_a_keyword_this_reader_does_not_know_stays_in_its_block() -> None:
    src = ("*KEYWORD\n*VENDOR_BEGIN\nACME      string\n"
           "*EM_CONTROL\n         1\n"
           "*VENDOR_END\n"
           "*PART\np\n         5         3         4\n*END\n")
    deck = DynaParser.read_string(src)
    assert [kw.name for kw in _block(deck).members] == ["*EM_CONTROL"]
    assert deck.write_string() == src


def test_an_unterminated_block_does_not_reach_past_end() -> None:
    src = ("*KEYWORD\n*VENDOR_BEGIN\nACME      string\n"
           "*PART\np\n         5         3         4\n"
           "*END\n*GROUP\nENTITY_GROUP,g\n")
    deck = DynaParser.read_string(src)
    assert _block(deck).is_open
    assert [kw.name for kw in _block(deck).members] == ["*PART"]
    assert deck.write_string() == src


def test_a_vendor_block_inside_a_hash_block() -> None:
    src = ("*KEYWORD\n*HASH\nsupplier\n"
           "*VENDOR_BEGIN\nACME      string\n"
           "*MAT_ELASTIC\n         4       2.0  200000.0       0.3\n"
           "*VENDOR_END\n"
           "*PART\np\n         5         3         4\n"
           "*HASH_END\n*END\n")
    deck = DynaParser.read_string(src)
    assert [kw.name for kw in _block(deck).members] == ["*MAT_ELASTIC"]
    assert deck.write_string() == src


def _include_tree(tmp_path: Path) -> Path:
    (tmp_path / "child.k").write_text(
        "*KEYWORD\n*MAT_ELASTIC\n         4       2.0  200000.0       0.3\n*END\n",
        encoding="utf-8")
    master = tmp_path / "main.k"
    master.write_text(
        "*KEYWORD\n"
        "*VENDOR_BEGIN\nACME      string\n"
        "*INCLUDE\nchild.k\n"
        "*VENDOR_END\n"
        "*PART\np\n         5         3         4\n"
        "*MAT_ELASTIC\n         1       2.0  200000.0       0.3\n"
        "*END\n", encoding="utf-8")
    return master


def test_a_block_takes_in_what_an_include_inside_it_reads(tmp_path: Path) -> None:
    # The license holds while the solver reads the block, the included file too:
    # flattened, its material is written inside the block.
    deck = DynaParser.read(_include_tree(tmp_path))
    block = _block(deck)
    assert [kw.name for kw in block.members] == ["*INCLUDE", "*MAT_ELASTIC"]
    lines = deck.write_string().splitlines()
    inside = lines[lines.index("*VENDOR_BEGIN"):lines.index("*VENDOR_END")]
    assert "         4       2.0  200000.0       0.3" in inside
    assert "         1       2.0  200000.0       0.3" not in inside


def test_a_structured_write_keeps_the_include_card_in_the_block(tmp_path: Path) -> None:
    deck = DynaParser.read(_include_tree(tmp_path))
    out = tmp_path / "out"
    deck.write_structured(out)
    lines = (out / "main.k").read_text(encoding="utf-8").splitlines()
    assert lines[lines.index("*VENDOR_BEGIN"):lines.index("*VENDOR_END") + 1] == [
        "*VENDOR_BEGIN", "ACME      string", "*INCLUDE", "child.k", "*VENDOR_END"]
    assert "*VENDOR_BEGIN" not in (out / "child.k").read_text(encoding="utf-8")


def test_a_replaced_member_stays_in_its_block() -> None:
    import copy

    deck = DynaParser.read_string(_SRC)
    old = deck.filter("*MAT_ELASTIC")[0]
    new = copy.deepcopy(old)
    deck.replace(old, new)
    assert _block(deck).members[1] is new
    assert deck.write_string() == _SRC
