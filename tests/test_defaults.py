"""The documented field defaults (``HBMToolbox/DynaParser/defaults``)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from HBMToolbox.DynaParser.defaults import (
    DEFAULTS_VERSION,
    documented_defaults,
    documented_zero_means_default,
    extract_manual,
    manual_info,
)

DOCS = Path(__file__).resolve().parent.parent / "Documentations"


def test_the_data_file_names_its_release() -> None:
    info = manual_info()
    assert DEFAULTS_VERSION == "R16" == info["version"]
    assert info["keywords"] > 50 and info["fields"] > 500


def test_mat_elastic_pr_da_db_k_are_zero_and_ro_e_have_no_default() -> None:
    d = documented_defaults("*MAT_ELASTIC")
    assert {k: d[k] for k in ("pr", "da", "db", "k")} == dict.fromkeys(("pr", "da", "db", "k"), 0.0)
    assert "ro" not in d and "e" not in d and "mid" not in d
    # every spelling of the keyword is the same answer
    assert documented_defaults("*MAT_001") == d
    assert documented_defaults("*MAT_ELASTIC_TITLE") == d


def test_a_power_of_ten_is_recovered_from_the_word_boxes() -> None:
    # the layout text prints 10^20 as "1020"; the PDF's word boxes tell the raised
    # exponent apart, so these are 1e20 and not 1020
    assert documented_defaults("*MAT_ELASTIC")["cp"] == 1e20
    assert documented_defaults("*MAT_024")["fail"] == 1e21
    assert documented_defaults("*ELEMENT_SEATBELT_SLIPRING")["ltime"] == 1e20
    assert documented_defaults("*MAT_ELASTIC")["cnvt"] == 1e-3          # 10^-3
    assert documented_defaults("*ELEMENT_SEATBELT_SENSOR")["pulmn"] == -1e16
    # no default in the file is a power of ten that lost its exponent: ... but 1000 is a number
    data = json.loads((Path(extract_manual.__file__).with_name("r16.json")).read_text())
    for name, fields in data["keywords"].items():
        for field, value in fields.items():
            assert value not in (1020, 1021, 1010, 1014, 1012, 1028, 1016), (name, field)


def test_the_power_of_ten_detector_needs_a_smaller_raised_word() -> None:
    html = (
        '<page width="600" height="800">'
        '<word xMin="100" yMin="200.0" xMax="112" yMax="212.0">10</word>'
        '<word xMin="112.1" yMin="199.6" xMax="119" yMax="206.6">20</word>'      # raised, small
        '<word xMin="200" yMin="200.0" xMax="212" yMax="212.0">10</word>'
        '<word xMin="213" yMin="200.0" xMax="225" yMax="212.0">20</word>'       # same size: "10 20"
        '<word xMin="300" yMin="200.0" xMax="312" yMax="212.0">1000</word>'     # a real number
        '</page>')
    found, plain = extract_manual._page_powers(html)[0]
    assert found == {"1020": "1E20"} and plain == {"1000"}
    # a Default row is rewritten in place (same width, so the columns stay), and only
    # where the string is not also an ordinary word of the page
    page = " Default      none     1020     -1016\nthe value 1020 stays\n"
    assert extract_manual._recover_powers(page, (found, plain)).split("\n")[0] == \
        " Default      none     1E20     -1016"
    assert extract_manual._recover_powers(page, ({"1020": "1E20"}, {"1020"})) == page


def test_types_follow_our_fields() -> None:
    d = documented_defaults("*MAT_024")
    assert d["lcss"] == 0 and isinstance(d["lcss"], int)
    assert d["etan"] == 0.0 and isinstance(d["etan"], float)


def test_section_shell_shrf_is_one() -> None:
    d = documented_defaults("*SECTION_SHELL")
    assert d["shrf"] == 1.0 and d["nip"] == 2 and d["setyp"] == 1
    assert "elform" not in d and "t2" not in d


def test_the_hand_curated_defaults_of_the_models_keywords() -> None:
    from HBMToolbox.DynaParser.compare import _defaults_of
    from HBMToolbox.DynaParser.core import registry

    def of(name):
        cls, _ = registry.resolve(name)
        return _defaults_of(cls)

    assert of("*SECTION_SOLID")["elform"] == 1                       # R16 Vol I p. 41-83
    assert (of("*HOURGLASS")["qm"], of("*HOURGLASS")["q1"], of("*HOURGLASS")["q2"]) == \
        (0.1, 1.5, 0.06)                                             # R16 Vol I p. 24-119
    assert "ihq" not in of("*HOURGLASS")                             # a remark: no claim
    rigid = of("*MAT_RIGID")                                         # R16 Vol II p. 2-228
    assert rigid["n"] == rigid["couple"] == rigid["m"] == 0
    assert "ro" not in rigid and "e" not in rigid
    contact = of("*CONTACT_AUTOMATIC_SINGLE_SURFACE")                # R16 Vol I p. 11-105
    assert contact["igap"] == 1 and contact["cid_rcf"] == 0
    # cards 3 and 1 under the manual's names (SFSA, FSF, SAPR): the alias map
    assert contact["sfsa"] == 1.0 and contact["fsf"] == 1.0 and contact["sapr"] == 0
    assert of("*MAT_NULL")["pc"] == 0.0 and of("*MAT_NULL")["cerod"] == 0.0


def test_mat_024_extra_cards_are_zero() -> None:
    d = documented_defaults("*MAT_PIECEWISE_LINEAR_PLASTICITY")
    assert all(d[f"eps{i}"] == 0.0 and d[f"es{i}"] == 0.0 for i in range(1, 9))
    assert documented_defaults("*MAT_024_MIDFAIL_2D")["eps1"] == 0.0


def test_a_contact_field_of_optional_card_a() -> None:
    d = documented_defaults("*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID")
    assert d["soft"] == 0 and d["sofscl"] == 0.1 and d["maxpar"] == 1.025
    assert "bsort" not in d                    # "10-100": no plain number


def test_an_unknown_keyword_has_no_defaults() -> None:
    assert documented_defaults("*NO_SUCH_KEYWORD") == {}


def test_the_result_is_a_copy() -> None:
    documented_defaults("*MAT_ELASTIC")["pr"] = 9.0
    assert documented_defaults("*MAT_ELASTIC")["pr"] == 0.0


def test_a_conditional_card_still_states_its_fields_default() -> None:
    # *MAT_ELASTIC's Card 1.1 (EFUNC, CNVT, ITERLM) is read only for E < 0; ITERLM is
    # on that card alone, so its default holds wherever it is read
    assert documented_defaults("*MAT_ELASTIC")["iterlm"] == 3
    # a field with different defaults on several cards is no claim
    data = json.loads((Path(extract_manual.__file__).with_name("r16.json")).read_text())
    assert data["manual"]["statistics"]["  of them conditional on a value (taken)"] > 10


def test_the_variable_list_states_a_default_the_table_has_no_row_for() -> None:
    # *MAT_FABRIC's tables have no Default row: "EQ.0.0: ... (default)"
    d = documented_defaults("*MAT_FABRIC")
    assert d["cse"] == 0.0 and d["form"] == 0.0 and d["isrefg"] == 0.0
    assert extract_manual.description_default(
        ["Flag. EQ.0.0: Do not eliminate (default). EQ.1.0: Eliminate."], "CSE") == "0.0"
    assert extract_manual.description_default(["The default is 0.5 for shells."], "X") is None
    assert extract_manual.description_default(
        ["Damping (0.05 < recommended value < 0.50; default is 0.10)."], "MU") == "0.10"
    # two different values, or a condition, is no claim
    assert extract_manual.description_default(
        ["EQ.0: A (default) EQ.1: B (default)"], "X") is None
    assert extract_manual.description_default(
        ["If ELFORM = 2 the default is 1.0."], "X") is None


def test_the_columns_of_a_card_with_or_and_word_defaults_are_read() -> None:
    tokens = [(0, 3, "LCO"), (4, 6, "or"), (7, 9, "A1"), (10, 12, "I,"), (13, 14, "F")]
    assert [t[2] for t in extract_manual._join_or(tokens)] == ["LCO/A1", "I/F"]
    # "required required" over two columns states no number and is left out of the alignment
    row = extract_manual.parse_tables(
        ["R16@e (03/21/25)  2-1 (MAT)", "*MAT_001  *MAT_ELASTIC", "",
         "  Card 1          1        2         3        4",
         "Variable       MID       RO        E        PR",
         "    Type        A         F         F        F",
         " Default     required required    none      0.5"], __import__("collections").Counter())
    assert row[0]["cells"][3] == "0.5"


def test_the_file_is_sorted_and_plain() -> None:
    data = json.loads((Path(extract_manual.__file__).with_name("r16.json")).read_text())
    keys = list(data["keywords"])
    assert keys == sorted(keys)
    for fields in data["keywords"].values():
        assert list(fields) == sorted(fields)
        assert all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   for v in fields.values())


# -- the extractor ---------------------------------------------------------------- #

_PAGE = """\
R16@e545952c7 (03/21/25)                                 2-145 (MAT)
*MAT_001                                                 *MAT_ELASTIC

Card Summary:

Card 1. This card is required.

    MID           RO            E        PR         DA         DB        K

Card 1.1. Include this card when E < 0.0.

  EFUNC          CNVT      ITERLM

Data Card Defintions:

  Card 1          1        2         3        4          5          6         7          8

Variable         MID       RO        E        PR         DA         DB        K

    Type          A        F         F        F          F          F         F

 Default         none   none        none      0.0        0.0        0.0       0.0

  Card 1.1        1        2         3

Variable        EFUNC      CNVT     ITERLM

    Type          I        F         I

 Default         0        1010                                      0.5
"""


def test_the_extractor_reads_a_table_by_column_position() -> None:
    found = extract_manual.extract(_PAGE.split("\n"))
    # card 1.1 is conditional on a value: not taken; a "1010" is a lost 10^10
    assert found == {"*MAT_001": {"da": 0.0, "db": 0.0, "k": 0.0, "pr": 0.0},
                     "*MAT_ELASTIC": {"da": 0.0, "db": 0.0, "k": 0.0, "pr": 0.0}}


def test_a_default_between_two_columns_is_not_guessed() -> None:
    # the first 0.0 sits halfway between PR and DA: no clear owner, card skipped
    lines = _PAGE.replace("none      0.0        0.0        0.0       0.0",
                          "none          0.0       0.0        0.0       0.0").split("\n")
    assert extract_manual.extract(lines) == {}


@pytest.mark.skipif(shutil.which("pdftotext") is None
                    or not (DOCS / "LS-DYNA_Manual_Vol_I_R16.pdf").exists()
                    or not (DOCS / "LS-DYNA_Manual_Vol_II_R16.pdf").exists(),
                    reason="needs pdftotext and the (licensed, untracked) R16 manuals")
def test_rerunning_the_extractor_gives_the_same_file(tmp_path) -> None:
    out = tmp_path / "r16.json"
    code = extract_manual.main([str(DOCS / "LS-DYNA_Manual_Vol_I_R16.pdf"),
                                str(DOCS / "LS-DYNA_Manual_Vol_II_R16.pdf"),
                                "--output", str(out)])
    assert code == 0
    mine = json.loads(out.read_text())
    shipped = json.loads(Path(extract_manual.__file__).with_name("r16.json").read_text())
    assert mine["keywords"] == shipped["keywords"]
    assert mine["zero_means_default"] == shipped["zero_means_default"]
    assert mine["manual"]["fields"] == shipped["manual"]["fields"]


# -- what the comparison does with them ------------------------------------------------- #

def _deck(text: str):
    from HBMToolbox.DynaParser import read_string
    return read_string("*KEYWORD\n" + text + "*END\n")


def _cmp(a: str, b: str, **profile):
    from HBMToolbox.DynaParser import compare
    return compare(_deck(a), _deck(b), **profile)


def _status(a: str, b: str, **profile) -> str:
    return _cmp(a, b, **profile).status


def _fields(diffs) -> list[str]:
    return sorted(d.field.rsplit(".", 1)[1] for d in diffs)


def test_a_value_dependent_default_follows_the_keywords_own_values() -> None:
    shell = "*SECTION_SHELL\n         1         2\n       1.5{}\n"
    # T2 defaults to T1 (R16 Vol I p. 41-65)
    same = _cmp(shell.format(""), shell.format("       1.5"))
    assert same.status == "equal" and _fields(same.formal) == ["t2"]
    assert _cmp(shell.format(""), shell.format("       1.6")).status == "different"
    # NIP: 2 for the 3D shells, 1 for the 2D ones (ELFORM 13) -- the same blank, two defaults
    nip = "*SECTION_SHELL\n         1{}       1.0{}\n"
    two, thirteen = "         2", "        13"
    assert _status(nip.format(two, ""), nip.format(two, "         2")) == "equal"
    assert _status(nip.format(two, ""), nip.format(two, "         1")) == "different"
    assert _status(nip.format(thirteen, ""), nip.format(thirteen, "         1")) == "equal"
    assert _status(nip.format(thirteen, ""), nip.format(thirteen, "         2")) == "different"


def test_a_rule_is_read_in_the_context_of_the_side_that_is_blank() -> None:
    from HBMToolbox.DynaParser.compare import Tolerance, _classify, _diff_views
    out: list = []
    # old: ELFORM 13 (default 1) with NIP blank; new: ELFORM 2 (default 2) with NIP 1
    _diff_views({"values.nip": None}, {"values.nip": 1}, "x", Tolerance(), out,
                {"nip": 1}, defaults_b={"nip": 2})
    assert [d.kind for d in out] == ["formal"]      # the blank is in the old deck: default 1
    out.clear()
    _diff_views({"values.nip": 1}, {"values.nip": None}, "x", Tolerance(), out,
                {"nip": 1}, defaults_b={"nip": 2})
    assert [d.kind for d in out] == ["changed"]     # the blank is in the new deck: default 2
    assert _classify(None, 1, 1, Tolerance()) == "formal"


def test_solid_aet_and_damage_s_and_hourglass_qw_rules() -> None:
    solid = "*SECTION_SOLID\n         1{}\n"
    seven = "         7"
    assert _status(solid.format(seven), solid.format(seven + "         4")) == "equal"
    assert _status(solid.format(seven), solid.format(seven + "         2")) == "different"
    # no claim for another ELFORM: a blank AET against a written 4 is a change
    one = "         1"
    assert _status(solid.format(one), solid.format(one + "         4")) == "different"
    damage = ("*MAT_DAMAGE_2\n1,1e-9,200000.,0.3,100.,0.,1e20,0.\n0,0,0,0\n0.1,{},0.5\n"
              + "0,0,0,0,0,0,0,0\n" * 2)
    assert _cmp(damage.format(""), damage.format("0.5")).status == "equal"      # S = SIGY/200
    assert _cmp(damage.format(""), damage.format("0.7")).status == "different"
    # QB shares its column with VDC (a different default each): no claim
    hg = "*HOURGLASS\n1,4,0.05,0,1.5,0.06,{}\n"
    assert _cmp(hg.format(""), hg.format("0.05")).status == "different"
    qw = "*HOURGLASS\n1,4,0.05,0,1.5,0.06,,{}\n"
    assert _cmp(qw.format(""), qw.format("0.05")).status == "equal"
    assert _cmp(qw.format(""), qw.format("0.07")).status == "different"


def test_maxpar_has_one_default_per_contact_option() -> None:
    def contact(option: str, maxpar: str) -> str:
        return f"*CONTACT_{option}\n1,0,2,2\n0,0\n1,1\n0,0.1,0,{maxpar},2,2,,1\n"
    assert _cmp(contact("AUTOMATIC_SINGLE_SURFACE", ""),
                contact("AUTOMATIC_SINGLE_SURFACE", "1.025")).status == "equal"
    assert _cmp(contact("AUTOMATIC_SINGLE_SURFACE", ""),
                contact("AUTOMATIC_SINGLE_SURFACE", "1.3")).status == "different"
    assert _cmp(contact("SINGLE_EDGE", ""), contact("SINGLE_EDGE", "1.3")).status == "equal"
    assert _cmp(contact("TIED_SURFACE_TO_SURFACE_CONSTRAINED_OFFSET", ""),
                contact("TIED_SURFACE_TO_SURFACE_CONSTRAINED_OFFSET", "1.006")).status == "equal"
    assert _cmp(contact("TIED_SURFACE_TO_SURFACE", ""),
                contact("TIED_SURFACE_TO_SURFACE", "1.07")).status == "equal"


def test_a_zero_the_manuals_text_proves_to_be_the_default_is_formal() -> None:
    assert documented_zero_means_default("*DEFINE_CURVE") == ["sfa", "sfo"]
    assert documented_zero_means_default("*CONTROL_CONTACT") == ["slsfac"]
    curve = "*DEFINE_CURVE\n         1\n0,0\n1,1\n"
    zero = "*DEFINE_CURVE\n         1         0       0.0       0.0\n0,0\n1,1\n"
    # SFA: "EQ.0.0: Default set to 1.0." -- a zero is the default, listed as formal
    report = _cmp(curve, zero)
    assert report.status == "equal"
    assert {"sfa", "sfo"} <= set(_fields(report.formal))
    # a 0 against an explicit 1.0 is the same thing
    one = "*DEFINE_CURVE\n         1         0       1.0       1.0\n0,0\n1,1\n"
    assert _cmp(one, zero).status == "equal"
    assert _cmp(one, zero.replace("0.0       0.0", "2.0       0.0")).status == "different"


def test_a_zero_nothing_proves_stays_indeterminate_until_the_profile_says_so() -> None:
    from HBMToolbox.DynaParser.compare import compare
    shell = "*SECTION_SHELL\n         1         2\n"
    zeros = "*SECTION_SHELL\n         1         2       0.0         0\n"   # SHRF 0.0, NIP 0
    report = _cmp(shell, zeros)
    assert report.status == "indeterminate"
    assert _fields(report.indeterminate) == ["shrf"]        # NIP 0 is proven (EQ.0.0)
    assert "nip" in _fields(report.formal)
    # the profile: every zero of a field with a known default is that default
    on = _cmp(shell, zeros, zero_is_default=True)
    assert on.status == "equal" and "shrf" in _fields(on.formal)
    assert "zero_is_default" in str(on).splitlines()[0]
    assert "zero_is_default" not in str(report).splitlines()[0]
    assert on.zero_is_default and not report.zero_is_default
    # ... but a zero against some other value is still a change, and a field with no
    # known default stays undecided (nothing says what its blank is)
    seven = zeros.replace("0.0         0", "0.7         0")
    assert _status(shell, seven, zero_is_default=True) == "different"
    assert _cmp("*MAT_ELASTIC\n1,,200.\n", "*MAT_ELASTIC\n1,0.0,200.\n",
                zero_is_default=True).status == "indeterminate"
    # and Deck.compare takes the same option
    deck = _deck(shell)
    assert deck.compare(_deck(zeros), zero_is_default=True).status == "equal"
    assert deck.compare(_deck(zeros)).status == "indeterminate"
    assert compare(deck, _deck(zeros), zero_is_default=True).status == "equal"


def test_the_class_declarations_for_defaults_are_not_read_as_cards() -> None:
    from HBMToolbox.DynaParser.compare import _defaults_of
    from HBMToolbox.DynaParser.core import registry
    cls, _ = registry.resolve("*SECTION_SHELL")
    # compare_default_rules and compare_zero_means_default sit in the class namespace
    assert "t2" not in _defaults_of(cls) and ("nip" in _defaults_of(cls))
