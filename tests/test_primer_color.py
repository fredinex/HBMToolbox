"""HBMToolbox.Tools.primer_color -- PRIMER $PR_PART_COL colour-code <-> RGB."""

from __future__ import annotations

import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import (
    PrimerColor,
    colour_parts,
    parse_colour,
    primer_color_to_rgb,
    rgb_to_primer_color,
)
from HBMToolbox.Tools.primer_color import MODE_CURRENT, MODE_WIREFRAME


def test_decodes_the_default_part_colour() -> None:
    # PRIMER manual worked example: the default part colour code f8005564
    c = PrimerColor.from_code("f8005564")
    assert c.sign and c.alpha == 15 and c.rgb == (0, 0, 0)
    assert c.brightness == 10 and c.shininess == 10
    assert c.mode == MODE_CURRENT and c.indexed == 4 and not c.fixed
    assert not c.has_explicit_rgb              # colour-by-part-label, not explicit RGB
    assert c.to_code() == "f8005564"


def test_decodes_an_explicit_rgb_colour() -> None:
    # the manual's "Mid brown" user colour: RGB 156,127,98 -> nibbles 9,7,6.
    # (the manual prints 7b3cd570, but its own field table gives fixed=0 -> 7b3cd560)
    c = PrimerColor.from_code("7b3cd560")
    assert (c.red, c.green, c.blue) == (9, 7, 6)
    assert c.alpha == 15 and not c.sign and not c.fixed and c.indexed == 0
    assert c.mode == MODE_CURRENT
    assert c.rgb == (144, 112, 96) and c.has_explicit_rgb


def test_transparency_and_wireframe_examples() -> None:
    # default at 50% transparency: alpha nibble 0111 = 7
    assert PrimerColor.from_code("b8005564").alpha == 7
    # default in wireframe display mode: mode bits 5-6 = 0
    assert PrimerColor.from_code("f8005504").mode == MODE_WIREFRAME


def test_rgb_to_code_matches_the_manual() -> None:
    assert rgb_to_primer_color(156, 127, 98) == "7b3cd560"
    assert primer_color_to_rgb("7b3cd560") == (144, 112, 96)


def test_code_round_trips_exactly() -> None:
    for code in ("f8005564", "b8005564", "f8005504", "7b3cd560",
                 "7aae5570", "00000000", "ffffffff"):
        assert PrimerColor.from_code(code).to_code() == code


def test_rgb_round_trip_is_4bit_quantised() -> None:
    # the low four bits of each channel are dropped (PRIMER stores 4-bit colour),
    # but a colour already on the 16-grid survives a full round trip
    assert primer_color_to_rgb(rgb_to_primer_color(156, 127, 98)) == (144, 112, 96)
    assert primer_color_to_rgb(rgb_to_primer_color(144, 112, 96)) == (144, 112, 96)
    assert primer_color_to_rgb(rgb_to_primer_color(255, 0, 0)) == (240, 0, 0)


def test_alpha_is_encoded() -> None:
    assert PrimerColor.from_rgb(16, 32, 48, alpha=0).alpha == 0
    assert PrimerColor.from_rgb(16, 32, 48, alpha=255).alpha == 15
    assert PrimerColor.from_code(rgb_to_primer_color(16, 32, 48, alpha=128)).alpha == 8


def test_accepts_int_and_prefixed_hex() -> None:
    assert PrimerColor.from_code(0x7B3CD560).to_code() == "7b3cd560"
    assert PrimerColor.from_code("0x7b3cd560").to_code() == "7b3cd560"


def test_indexed_colour_to_rgb_raises() -> None:
    # an indexed / colour-by-label code carries no explicit RGB
    with pytest.raises(ValueError, match="no explicit RGB"):
        primer_color_to_rgb("f8005564")


def test_field_range_validation() -> None:
    with pytest.raises(ValueError, match="red must be in 0..15"):
        PrimerColor(red=16)
    with pytest.raises(ValueError, match="mode must be in 0..3"):
        PrimerColor(mode=4)


def test_parse_colour_takes_names_hex_and_triples() -> None:
    assert parse_colour("Grey") == parse_colour("gray") == (128, 128, 128)
    assert parse_colour("light grey") == (192, 192, 192)
    assert parse_colour("#A0b0C0") == (160, 176, 192)
    assert parse_colour([1, 2, 3]) == (1, 2, 3)
    for bad in ("grau-ish", "#12345", "#gggggg", (1, 2), (0, 0, 256)):
        with pytest.raises(ValueError):
            parse_colour(bad)


_DECK = """*KEYWORD
*PART
$PR_PART_COL 1 7b3cd560
one
         1         1         1
*PART
two
         2         1         1
*END
"""


def test_colour_parts_writes_the_code_on_the_part(tmp_path) -> None:
    deck = read_string(_DECK)
    assert colour_parts(deck, [1, 2], "grey") == {1: "7c445560", 2: "7c445560"}
    assert primer_color_to_rgb(deck.part(2).color) == (128, 128, 128)
    deck.write(tmp_path / "out.k")
    text = (tmp_path / "out.k").read_text()
    assert "$PR_PART_COL 1 7c445560" in text and "$PR_PART_COL 2 7c445560" in text
    assert "7b3cd560" not in text


def test_colour_parts_changes_nothing_when_an_id_is_missing() -> None:
    deck = read_string(_DECK)
    with pytest.raises(KeyError, match="no \\*PART with id 9"):
        colour_parts(deck, [2, 9], "red")
    assert deck.part(2).color is None


def test_transparency_reads_and_writes_the_alpha_field():
    from HBMToolbox.Tools import PrimerColor, primer_transparency, with_primer_transparency

    assert primer_transparency(None) == 0.0
    assert primer_transparency("7b3cd560") == 0.0                 # alpha 15: opaque
    for percent in range(0, 100, 10):                            # the menu's steps
        code = with_primer_transparency("7b3cd560", percent)
        assert round(primer_transparency(code), -1) == percent
        before, after = PrimerColor.from_code("7b3cd560"), PrimerColor.from_code(code)
        assert (after.red, after.green, after.blue, after.mode) == \
            (before.red, before.green, before.blue, before.mode)  # only alpha moved
    indexed = with_primer_transparency("f8005564", 50)            # by-label: kept so
    assert PrimerColor.from_code(indexed).sign and PrimerColor.from_code(indexed).indexed == 4
    assert primer_transparency(with_primer_transparency("7b3cd560", 100)) == 100.0


_ONE_PART = "*PART\npart one\n         1         1         1\n"


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("master,child", [
    # the colour at the end of the master, after its *END; the part in the include
    ("*KEYWORD\n*INCLUDE\nchild.k\n*END\n$PR_PART_COL 1 7dddd570\n",
     "*KEYWORD\n" + _ONE_PART + "*END\n"),
    # the part in the master, its colour in the include
    ("*KEYWORD\n" + _ONE_PART + "*INCLUDE\nchild.k\n*END\n",
     "*KEYWORD\n$PR_PART_COL 1 7dddd570\n*END\n"),
], ids=["colour-in-master", "colour-in-include"])
def test_a_colour_in_another_file_than_its_part_is_kept(tmp_path, backend,
                                                        master, child) -> None:
    from HBMToolbox import DynaParser

    if backend == "rust" and not DynaParser.rust_available():
        pytest.skip("Rust backend not built")
    (tmp_path / "main.k").write_text(master)
    (tmp_path / "child.k").write_text(child)
    deck = DynaParser.read(tmp_path / "main.k", backend=backend)
    assert deck.filter("*PART")[0].color == "7dddd570"
    assert deck.write_string().count("$PR_PART_COL 1 7dddd570") == 1


def test_the_part_s_own_file_wins_over_a_colour_elsewhere(tmp_path) -> None:
    from HBMToolbox import DynaParser

    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE\nchild.k\n*END\n$PR_PART_COL 1 f8005564\n")
    (tmp_path / "child.k").write_text(
        "*KEYWORD\n" + _ONE_PART + "$PR_PART_COL 1 7dddd570\n*END\n")
    assert DynaParser.read(tmp_path / "main.k").filter("*PART")[0].color == "7dddd570"
