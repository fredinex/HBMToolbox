"""*PART / *SECTION_* / *MAT_FABRIC cards read at the columns the R16 manual gives them."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.registry import resolve


def _c(*values) -> str:
    """One card of ten-wide fields (``None`` is a blank column)."""
    return "".join(f"{'' if v is None else v:>10}" for v in values)


def _read(*lines: str):
    text = "*KEYWORD\n" + "\n".join(lines) + "\n*END\n"
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    return deck, text


# -- *PART options ---------------------------------------------------------------------

def test_part_reposition_attachment_nodes_and_field_cards_follow_the_manual_order() -> None:
    deck, text = _read(
        "*PART_FIELD_PRINT_ATTACHMENT_NODES_CONTACT_REPOSITION", "heading",
        _c(1, 2, 3), _c(11, 12, 13), _c(0.1, 0.2), _c(100), _c(200), _c(300))
    part = deck.filter("*PART")[0]
    # card 7 (reposition), 8 (contact), 9 (print), 10 (attachment nodes), 11 (field)
    assert (part["cmsn"], part["mdep"], part["movopt"]) == (11, 12, 13)
    assert (part["fs"], part["fd"]) == (0.1, 0.2)
    assert part["prbf"] == 100 and part["ansid"] == 200 and part["fidbo"] == 300
    lines = part.write()
    assert lines[1:] == text.splitlines()[2:-1]


@pytest.mark.parametrize("name", [
    "*PART_INERTIA_CONTACT", "*PART_CONTACT_INERTIA", "*PART_REPOSITION",
    "*PART_AVERAGED_FIELD", "*PART_ATTACHMENT_NODES_INERTIA_PRINT"])
def test_part_options_resolve_in_any_order(name) -> None:
    cls, _ = resolve(name)
    assert cls is not None and cls.__name__ == "PartKeyword"


@pytest.mark.parametrize("name", ["*PART_MOVE", "*PART_DUPLICATE", "*PART_INERTIA_MOVE"])
def test_other_part_keywords_are_not_swallowed(name) -> None:
    cls, _ = resolve(name)
    assert cls is None or cls.__name__ != "PartKeyword"


def test_part_record_length_counts_the_new_option_cards() -> None:
    deck, _ = _read("*PART_ATTACHMENT_NODES", "one", _c(1, 2, 3), _c(7),
                    "two", _c(2, 2, 3), _c(8))
    assert [p["ansid"] for p in deck.filter("*PART")] == [7, 8]


# -- *SECTION_SOLID ----------------------------------------------------------------------

def test_section_solid_cohoff_and_gasket_columns() -> None:
    deck, text = _read("*SECTION_SOLID", _c(1, 20, None, None, None, None, 0.5, 0.25))
    section = deck.filter("*SECTION_SOLID")[0]
    assert (section["elform"], section["cohoff"], section["gaskett"]) == (20, 0.5, 0.25)
    assert section["aet"] is None
    assert deck.write_string() == text


def test_section_solid_misc_card_and_plain_solid_after_it() -> None:
    deck, text = _read("*SECTION_SOLID_MISC", _c(1, 19), _c(0.01), _c(2, 19), _c(0.02),
                       "*SECTION_SOLID", _c(3, 1))
    sections = deck.filter("*SECTION_SOLID")
    assert [s["cohthk"] for s in sections[:2]] == [0.01, 0.02]
    assert "cohthk" not in sections[2].values
    assert deck.write_string() == text


# -- *SECTION_SHELL ----------------------------------------------------------------------

def test_section_shell_thermal_and_misc_cards_in_manual_order() -> None:
    deck, text = _read("*SECTION_SHELL_MISC_THERMAL_TITLE", "shell",
                       _c(1, 2, 1.0, 3), _c(1.0, 1.0, 1.0, 1.0), _c(4), _c(0.7))
    section = deck.filter("*SECTION_SHELL")[0]
    assert section["ithelfm"] == 4 and section["thkscl"] == 0.7
    assert deck.write_string() == text


# -- *SECTION_BEAM -----------------------------------------------------------------------

def test_section_beam_integrated_itorm_is_column_seven() -> None:
    deck, text = _read("*SECTION_BEAM", _c(1, 1), _c(1, 2, 3, 4, 0.1, 0.2, 2))
    beam = deck.filter("*SECTION_BEAM")[0]
    assert (beam["nsloc"], beam["ntloc"], beam["itorm"]) == (0.1, 0.2, 2)
    assert deck.write_string() == text


def test_section_beam_standard_cross_section_and_optcard() -> None:
    deck, text = _read(
        "*SECTION_BEAM", _c(1, 2), _c("SECTION_09", 10.0, 1.0, None, None, None, None, 1),
        "OPTCARD".ljust(10) + _c(1.0),
        _c(2, 2), _c(5.0, 6.0),                       # an ordinary resultant beam next
        _c(3, 3), _c("SECTION_08", 4.0))              # a truss on a standard section
    first, second, third = deck.filter("*SECTION_BEAM")
    assert (first["stype"], first["d1"], first["d2"], first["itorm"]) == \
        ("SECTION_09", 10.0, 1.0, 1)
    assert (first["optc"], first["asa"]) == ("OPTCARD", 1.0)
    assert (second["a"], second["iss"]) == (5.0, 6.0) and "stype" not in second.values
    assert third["stype"] == "SECTION_08" and third["d1"] == 4.0 and "optc" not in third.values
    assert deck.write_string().splitlines()[2:] == text.splitlines()[2:]


def test_section_beam_warped_standard_section_has_no_card_three() -> None:
    deck, _ = _read("*SECTION_BEAM", _c(1, 12), _c("SECTION_01", 1, 2, 3, 4, 5, 6),
                    _c(2, 12), _c(1, 2, 3, 4, 5, 6, 7), _c(8, 9))
    shape, warped = deck.filter("*SECTION_BEAM")
    assert shape["d6"] == 6 and "ys" not in shape.values
    assert warped["a"] == 1 and warped["ys"] == 8 and warped["zs"] == 9


# -- *MAT_FABRIC -------------------------------------------------------------------------

def test_mat_fabric_form_24_reads_the_uniaxial_curve_card() -> None:
    deck, text = _read(
        "*MAT_FABRIC", _c(1, 1.0, 2.0, 3.0), _c(4.0), _c(0, 0, 0, 0, 0.0, 24),
        _c(None, 1.0), _c(1.0, 0.0, 0.0), _c(11, 12, 13, 14, 15, 16, 0.5), "$",
        "*MAT_ELASTIC", _c(2, 1.0, 2.0, 0.3), "$")
    fabric = deck.filter("*MAT_FABRIC")[0]
    assert (fabric["lca"], fabric["lcuab"], fabric["rl"]) == (11, 16, 0.5)
    assert deck.filter("*MAT_ELASTIC")[0]["mid"] == 2
    assert deck.write_string().splitlines()[2:] == text.splitlines()[2:]
