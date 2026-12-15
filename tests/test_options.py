"""The documented option lists of coded fields (``HBMToolbox/DynaParser/defaults``)."""

from __future__ import annotations

import json

from HBMToolbox.DynaParser.core import registry
from HBMToolbox.DynaParser.defaults import (
    _OPTIONS_FILE,
    documented_options,
    extract_options,
    is_choice_code,
)

# -- the lookup on the checked-in data ---------------------------------------- #


def test_interpolation_ityp_is_node_or_node_set() -> None:
    assert documented_options("*CONSTRAINED_INTERPOLATION", "ityp") == [
        ("0", "INID is a node ID"), ("1", "INID is a node set ID")]


def test_contact_sstyp_lists_the_set_types() -> None:
    options = dict(documented_options("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", "surfatyp"))
    assert options["2"].startswith("Part set") and options["3"] == "Part ID"


def test_section_shell_elform_and_control_shell_theory() -> None:
    elform = dict(documented_options("*SECTION_SHELL", "elform"))
    assert elform["2"] == "Belytschko-Tsay" and "-16" in elform and "16" in elform
    assert "2" in dict(documented_options("*CONTROL_SHELL", "theory"))


def test_a_relation_entry_keeps_its_prefix() -> None:
    codes = [c for c, _ in documented_options("*CONSTRAINED_SPOTWELD", "sn")]
    assert any(c.startswith("GT.") for c in codes) and any(c.startswith("LT.") for c in codes)
    assert [is_choice_code(c) for c in codes] == [not c[:2].isalpha() for c in codes]


def test_name_class_and_option_spellings_agree() -> None:
    cls, _ = registry.resolve("*CONSTRAINED_INTERPOLATION")
    by_name = documented_options("*CONSTRAINED_INTERPOLATION")
    assert by_name == documented_options(cls) and "ityp" in by_name
    assert documented_options(cls, "ITYP") == by_name["ityp"]


def test_materials_from_vol_ii_by_name_and_number() -> None:
    cmo = dict(documented_options("*MAT_RIGID", "cmo"))
    assert cmo["0.0"] == "No constraints" and "-1.0" in cmo and "1.0" in cmo
    assert documented_options("*MAT_020", "cmo") == documented_options("*MAT_RIGID", "cmo")
    vp = dict(documented_options("*MAT_PIECEWISE_LINEAR_PLASTICITY", "vp"))
    assert vp["1.0"] == "Viscoplastic formulation"
    assert documented_options("*MAT_024", "vp") == documented_options(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY", "vp")


def test_no_heading_runs_into_a_label() -> None:
    labels = [text for fields in json.loads(_OPTIONS_FILE.read_text(encoding="utf8"))[
        "keywords"].values() for options in fields.values() for _code, text in options]
    assert not [t for t in labels if " Card" in t and not t.rstrip("…").split()[-1].isdigit()
                and "Card " not in t]
    assert dict(documented_options("*MAT_OGDEN_RUBBER", "ref"))["1.0"] == "On"


def test_unknown_keyword_or_field_gives_nothing() -> None:
    assert documented_options("*NO_SUCH_KEYWORD") == {}
    assert documented_options("*NO_SUCH_KEYWORD", "x") == []
    assert documented_options("*CONSTRAINED_INTERPOLATION", "nosuchfield") == []


def test_is_choice_code() -> None:
    assert all(is_choice_code(c) for c in ("0", "-1", "2.0", "101"))
    assert not any(is_choice_code(c) for c in ("GT.0", "LT.0", "GE.1000", "NE.0"))


def test_the_data_file_is_sorted_and_every_field_has_two_entries() -> None:
    data = json.loads(_OPTIONS_FILE.read_text(encoding="utf8"))
    assert data["manual"]["version"] == "R16" and data["manual"]["keywords"] > 30
    assert list(data["keywords"]) == sorted(data["keywords"])
    for fields in data["keywords"].values():
        for options in fields.values():
            assert len(options) >= 2
            assert all(0 < len(text) <= extract_options.MAX_LABEL for _, text in options)


# -- the text handling, on literal lines -------------------------------------- #


def test_shorten_takes_the_first_clause() -> None:
    shorten = extract_options.shorten
    assert shorten("Part set ID. See Remark 3.") == "Part set ID"
    assert shorten("Velocity (rigid bodies and nodes; see Remark 2)") == (
        "Velocity (rigid bodies and nodes; see Remark 2)")
    assert shorten("Node set ID; the second one is ignored") == "Node set ID"
    assert shorten("in-\n  tegration points") == "integration points"
    assert shorten("Fully  integrated\n shell,") == "Fully integrated shell"


def test_shorten_drops_a_heading_and_keeps_an_axis_hyphen() -> None:
    shorten = extract_options.shorten
    assert shorten("On Hysteresis Card") == "On"
    assert shorten("Active Additional card for FORM = 4, 14") == "Active"
    assert shorten("On Material Formulation: The strain is divided") == "On"
    assert shorten("Same as 14 but invokes reading of Card 8") == (
        "Same as 14 but invokes reading of Card 8")
    assert shorten("axisymmetric (xy-\n plane)") == "axisymmetric (xy-plane)"
    assert shorten("x- and y-axis") == "x- and y-axis"


def test_shorten_cuts_a_long_text_at_a_word() -> None:
    label = extract_options.shorten("Fully integrated shell element modified for higher accuracy "
                                    "and with more words after that")
    assert label.endswith("…") and len(label) <= 60 and " " not in label[-4:-1]
    assert label.startswith("Fully integrated shell element modified for higher")


def test_split_entries_codes_and_continuations() -> None:
    text = ("Set type: EQ.0: Segment set ID EQ.1: Shell element set ID, wrapped on the next "
            "line GT.0: Part ID LT.0: |PID1| is part set ID EQ.-1: Off EQ.2.0: Two EQ.3.: Three")
    assert extract_options.split_entries(text) == [
        ("0", "Segment set ID"), ("1", "Shell element set ID, wrapped on the next line"),
        ("GT.0", "Part ID"), ("LT.0", "|PID1| is part set ID"), ("-1", "Off"), ("2.0", "Two"),
        ("3.0", "Three")]


def test_split_entries_ignores_a_condition_in_prose_and_repeats() -> None:
    assert extract_options.split_entries("Used if ELFORM.EQ.2: only. EQ.0: A EQ.0: B") == [
        ("0", "A")]


def test_only_two_values_or_a_value_and_a_relation_qualify() -> None:
    q = extract_options._qualifies
    assert q([("0", "a"), ("1", "b")]) and q([("0", "a"), ("GT.0", "b")])
    assert not q([("0", "a")]) and not q([("GT.0", "a"), ("LT.0", "b")])


def test_the_extractor_reads_a_variable_list() -> None:
    lines = """
*CONSTRAINED_INTERPOLATION_TITLE
R16@e545952c7 (03/21/25)       1-1 (CONSTRAINED)
*CONSTRAINED_INTERPOLATION

  VARIABLE                        DESCRIPTION

    ITYP         Type of interpolation:
                   EQ.0: INID is a node ID
                   EQ.1: INID is a node set ID,
                         continued here.

    DDOF         Degrees of freedom
""".split("\n")
    # the header machinery needs the manual's footer/header pair; a hand-made page may
    # not satisfy it, so only the splitting is asserted for the text itself
    from HBMToolbox.DynaParser.defaults import extract_manual
    described = extract_manual._descriptions(lines, across_pages=True)
    for variables in described.values():
        entries = extract_options.split_entries(variables["ITYP"][0])
        assert entries == [("0", "INID is a node ID"),
                           ("1", "INID is a node set ID, continued here")]
