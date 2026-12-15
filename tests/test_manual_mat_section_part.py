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


# -- the draft manual: *PART _FIELD, *PART_MOVE_N2N, *SECTION_BEAM, materials ------------

def test_part_field_count_card_and_history_variable_cards() -> None:
    deck, text = _read(
        "*PART_FIELD", "one", _c(1, 2, 3), _c(300),
        _c(None, 5), _c(11, 21, 12, 22, 13, 23, 14, 24), _c(15, 25),
        "two", _c(2, 2, 3), _c(301), _c(None, 0),
        "three", _c(3, 2, 3), _c(302))                 # a deck without the NHV card
    one, two, three = deck.filter("*PART")
    assert (one["fidbo"], one["nhv"], one["ihv1"], one["fidhv4"], one["ihv5"],
            one["fidhv5"]) == (300, 5, 11, 24, 15, 25)
    assert (two["pid"], two["fidbo"], two["nhv"]) == (2, 301, 0)
    assert three["pid"] == 3 and three["fidbo"] == 302 and "nhv" not in three.values
    # each part is written under a keyword line of its own
    expected = text.replace("\ntwo\n", "\n*PART_FIELD\ntwo\n") \
        .replace("\nthree\n", "\n*PART_FIELD\nthree\n")
    assert deck.write_string() == expected


def test_part_field_with_one_part_and_no_count_card_is_as_before() -> None:
    deck, text = _read("*PART_FIELD", "p", _c(1, 2, 3), _c(300))
    assert deck.write_string() == text


def test_part_field_heading_that_starts_like_a_count_card_stays_a_heading() -> None:
    # ten blanks, a number in column 2 and text after it: the next part's title
    heading = _c(None, 2) + "        left femur"
    deck, _ = _read("*PART_FIELD", "p", _c(1, 2, 3), _c(300), heading, _c(2, 2, 3), _c(301))
    first, second = deck.filter("*PART")
    assert "nhv" not in first.values
    assert second.title == heading and second["pid"] == 2


def test_part_move_n2n_card() -> None:
    line = "".join(f"{v:>8}" for v in (7, 101, 102, 1, 1))
    deck, text = _read("*PART_MOVE_N2N", line, "".join(f"{v:>8}" for v in (8, 103, 104)))
    first, second = deck.filter("*PART_MOVE_N2N")
    assert (first["pid"], first["n1"], first["n2"], first["ifset"], first["donow"]) == \
        (7, 101, 102, 1, 1)
    assert (second["pid"], second["n2"], second["ifset"]) == (8, 104, None)
    assert deck.write_string() == text
    move = f"{5:>8}{0.0:>16}{0.0:>16}{25.0:>16}"
    plain, = _read("*PART_MOVE", move)[0].filter("*PART_MOVE")
    assert plain["zmov"] == 25.0 and "n1" not in plain.values


def test_section_beam_shear_areas_of_the_resultant_beam_card() -> None:
    deck, text = _read("*SECTION_BEAM", _c(1, 2), _c(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7, 8.0))
    beam = deck.filter("*SECTION_BEAM")[0]
    assert (beam["sas"], beam["ist"], beam["itorm"], beam["sat"]) == (5.0, 6.0, 7, 8.0)
    assert deck.write_string() == text


def test_mat_fields_of_the_draft_manual() -> None:
    deck, text = _read(
        "*MAT_RIGID", _c(1, 7.8e-9, 2.1e5, 0.3), _c(0, 0, 0), _c(0, 0, 0, 0, 0, 0, 1), "$",
        "*MAT_024", _c(2, 7.8e-9, 2.1e5, 0.3, 300.0), _c(0.0, 0.0, 0, 0, 4.0, None, 0.9),
        _c(), _c(), "$",
        "*MAT_083", _c(3, 1e-9, 1.0, 2.0, 3.0, 0.0, 0.0, 4), _c(), _c(1.0), _c(),
        _c(1.0, 1.0, 1.0), "$",
        "*MAT_156", _c(4, 1e-9, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0), _c(0.0, 1.0, 1.0, 1.0, 0.0, 1),
        "$",
        "*MAT_ADD_DAMAGE_GISSMO", _c(5, None, 0, 1.0, 1.0, 0.5, 2.0),
        _c(0, 0, 0, 0, 0, 0, 0, 0), "$",
        "*MAT_ADD_EROSION", _c(6), _c(), _c(), _c(), _c(None, 0.5, None, None, 9, 3.0, 4.0),
        "$")
    rigid = deck.filter("*MAT_RIGID")[0]
    assert rigid["bndlco"] == 1
    assert deck.filter("*MAT_024")[0]["rfiltf"] == 0.9
    assert deck.filter("*MAT_083")[0]["pdopt"] == 1.0
    assert deck.filter("*MAT_156")[0]["svrst"] == 1
    assert deck.filter("*MAT_ADD_DAMAGE_GISSMO")[0]["tetsf"] == 2.0
    erosion = deck.filter("*MAT_ADD_EROSION")[0]
    assert (erosion["ffunc"], erosion["diagr"], erosion["edger"]) == (9, 3.0, 4.0)
    again = DynaParser.read_string(deck.write_string())
    assert again.write_string() == deck.write_string()


def test_mat_general_viscoelastic_moisture_card_starts_with_mref() -> None:
    deck, text = _read(
        "*MAT_GENERAL_VISCOELASTIC_MOISTURE", _c(1, 1e-9, 1000.0),
        _c(0, 0, 0.0, 0.0, 0, 0, 0.0, 0.0),
        _c(0.01, -1.0, -2.0, -3.0, -0.5), "$")
    kw = deck.filter("*MAT_GENERAL_VISCOELASTIC_MOISTURE")[0]
    assert (kw["mref"], kw["alpha"], kw["beta"], kw["gamma"], kw["mst"]) == \
        (0.01, -1.0, -2.0, -3.0, -0.5)
    assert deck.write_string() == text
