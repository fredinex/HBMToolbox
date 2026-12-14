"""Unit-system conversion: the dimensions, the catalog and a whole deck."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.registry import registered_classes
from HBMToolbox.Tools.units import (
    DENSITY,
    FORCE,
    LENGTH,
    RATE,
    STRESS,
    TIME,
    Dimension,
    UnitSystem,
    convert_deck,
    system,
)
from HBMToolbox.Tools.units.catalog import (
    CURVE_USES,
    FIELD_DIMENSIONS,
    FROM_USE,
    REVIEW,
    dimensional_fields,
    keyword_fields,
)

KGMMMS = "kg-mm-ms"
TMMS = "t-mm-s"


def _deck(body: str):
    return DynaParser.read_string(f"*KEYWORD\n{body}*END\n")


def _c10(*values) -> str:
    """One fixed-format card of ten-column fields."""
    return "".join(f"{value:>10}" for value in values) + "\n"


def _param(ptype: str, name: str, value) -> str:
    """One ``*PARAMETER`` definition card: the type-and-name field, then the value."""
    return f"{ptype + name:<10}{value:>10}\n"


def _transforms(deck) -> list:
    """The ``*INCLUDE_TRANSFORM`` markers, which live in the include tree."""
    from HBMToolbox.DynaParser.keywords.include import IncludeTransformKeyword

    return [keyword for include_file in deck.includes
            for keyword in include_file.keywords
            if isinstance(keyword, IncludeTransformKeyword)]


# ---------------------------------------------------------------------------
# The dimensions themselves
# ---------------------------------------------------------------------------

def test_the_factors_are_the_ones_an_analyst_would_apply_by_hand() -> None:
    """kg-mm-ms to t-mm-s, checked against the quantities people quote.

    Steel is 7.85e-6 kg/mm3 and 210 GPa in one system, 7.85e-9 t/mm3 and
    210000 MPa in the other; a 20 ms run is 0.02 s; 15 mm/ms is 15000 mm/s.
    """
    source, target = system(KGMMMS), system(TMMS)
    assert source.factor(DENSITY, target) == pytest.approx(1e-3)
    assert source.factor(STRESS, target) == pytest.approx(1e3)
    assert source.factor(TIME, target) == pytest.approx(1e-3)
    assert source.factor(FORCE, target) == pytest.approx(1e3)
    assert source.factor(RATE, target) == pytest.approx(1e3)
    # Millimetres in both, so a length does not move at all -- which is what
    # makes the material parameters the whole of the problem here.
    assert source.factor(LENGTH, target) == 1.0


def test_a_dimension_is_algebra_not_a_label() -> None:
    assert FORCE / (LENGTH ** 2) == STRESS
    assert (LENGTH / TIME) ** 2 == Dimension(length=2, time=-2)
    assert Dimension().dimensionless
    assert str(STRESS) == "M.L^-1.T^-2"


def test_a_system_is_named_however_it_is_spelled() -> None:
    assert system("kgmmms") is system("kg-mm-ms")
    assert system("TMMS") is system("t-mm-s")
    assert system(system("t-mm-s")) is system("t-mm-s")
    with pytest.raises(KeyError, match="kg-mm-ms"):
        system("furlong-fortnight")


def test_any_two_systems_convert_both_ways() -> None:
    """The machinery is dimensional, so a system it has never seen works."""
    odd = UnitSystem("g-cm-us", mass=1e-3, length=1e-2, time=1e-6)
    there = system(KGMMMS).factor(STRESS, odd)
    back = odd.factor(STRESS, system(KGMMMS))
    assert there * back == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------

def test_every_dimensional_field_is_in_the_catalog() -> None:
    """No keyword field carrying a number is left unclassified.

    This is what a conversion rests on: a field nobody has classified is
    silently not converted, so the deck comes out half in one system. Adding a
    keyword or a field to the parser therefore fails here until it has been
    given a dimension -- ``NONE`` for a ratio or a flag, a real one, or
    ``REVIEW`` where the units follow a fit rather than the card.
    """
    unclassified = {}
    for cls in registered_classes().values():
        fields = dimensional_fields(cls)
        if not fields:
            continue
        table = FIELD_DIMENSIONS.get(cls.keyword)
        if table is None:
            unclassified[cls.keyword] = sorted(fields)
            continue
        gap = sorted(name for name in fields if name not in table)
        if gap:
            unclassified[cls.keyword] = gap
    assert not unclassified, f"no dimension for {unclassified}"


def test_the_catalog_only_names_fields_that_exist() -> None:
    """The other direction: a renamed field must not leave a dead entry.

    A dimension for a field the keyword no longer has converts nothing and
    reads as coverage, which is the more dangerous of the two mistakes.
    ``*SECTION_BEAM``'s card 2 is exempt: its columns are built from ELFORM at
    parse time and so are not on the class.
    """
    by_keyword = {cls.keyword: cls for cls in registered_classes().values()}
    dead = {}
    for keyword, table in FIELD_DIMENSIONS.items():
        cls = by_keyword.get(keyword)
        assert cls is not None, f"{keyword} is not a registered keyword"
        if keyword == "*SECTION_BEAM":
            continue
        from HBMToolbox.Tools.units.catalog import keyword_fields
        known = keyword_fields(cls)
        gap = sorted(name for name in table if name not in known)
        if gap:
            dead[keyword] = gap
    assert not dead, f"the catalog names fields that do not exist: {dead}"


def test_a_field_is_classified_as_something_meaningful() -> None:
    """Every entry is a dimension, a resolver or an explicit REVIEW."""
    for keyword, table in FIELD_DIMENSIONS.items():
        for name, entry in table.items():
            assert (isinstance(entry, Dimension) or callable(entry)
                    or entry in (REVIEW, FROM_USE)), f"{keyword} {name}"


# ---------------------------------------------------------------------------
# Materials -- one card, several different factors
# ---------------------------------------------------------------------------

def test_a_plasticity_card_converts_column_by_column() -> None:
    """The reason the catalog exists.

    ``*MAT_024`` holds a density, a modulus, a Poisson ratio, a yield stress,
    a tangent modulus, a failure strain, a time and a Cowper-Symonds rate in
    one row, and no two of the dimensional ones share a factor.
    """
    deck = _deck(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.05, 0.001, 0.3, 0.0015)
        + _c10(40.0, 5.0))
    convert_deck(deck, KGMMMS, TMMS)

    material = deck.material(2)
    assert material["ro"] == pytest.approx(1e-9)        # density
    assert material["e"] == pytest.approx(20000.0)      # stress
    assert material["pr"] == 0.45                       # a ratio: untouched
    assert material["sigy"] == pytest.approx(50.0)      # stress
    assert material["etan"] == pytest.approx(1.0)       # stress
    assert material["fail"] == 0.3                      # a strain: untouched
    assert material["tdel"] == pytest.approx(1.5e-6)    # time
    assert material["c"] == pytest.approx(40000.0)      # a strain rate
    assert material["p"] == 5.0                         # an exponent


def test_the_viscoelastic_prony_terms_split_into_moduli_and_decays() -> None:
    """``GI`` is a stress and ``BETA`` is one over a time -- opposite factors."""
    deck = _deck("*MAT_VISCOELASTIC\n"
                 + _c10(3, "1.00E-06", 2.0, 0.5, 0.1, 0.02))
    convert_deck(deck, KGMMMS, TMMS)

    material = deck.material(3)
    assert material["bulk"] == pytest.approx(2000.0)
    assert material["g0"] == pytest.approx(500.0)
    assert material["gi"] == pytest.approx(100.0)
    assert material["beta"] == pytest.approx(20.0)


def test_a_spring_stiffness_follows_the_section_it_is_used_with() -> None:
    """Force per length or moment per radian: the deck decides, not the card."""
    body = ("*MAT_SPRING_ELASTIC\n" + _c10(9, 0.15)
            + "*PART\nspring\n" + _c10(9, 9, 9)
            + "*SECTION_DISCRETE\n" + _c10(9, 0, 0.0, 0.0, 0.0, 0.0))
    deck = _deck(body)
    convert_deck(deck, KGMMMS, TMMS)
    assert deck.material(9)["k"] == pytest.approx(150.0)   # kN/mm -> N/mm


def test_a_spring_no_part_uses_is_reported_rather_than_guessed() -> None:
    deck = _deck("*MAT_SPRING_ELASTIC\n" + _c10(9, 0.15))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.material(9)["k"] == 0.15               # left exactly as it was
    assert not report.complete
    assert any("K" in skip.what for skip in report.skipped)
    assert report.ok                                   # nothing contradicted


def test_a_constant_whose_units_follow_its_fit_is_left_and_named() -> None:
    """``*MAT_FU_CHANG_FOAM``'s constants are a fit, not a card of quantities."""
    deck = _deck("*MAT_FU_CHANG_FOAM\n"
                 + _c10(4, "1.00E-07", 0.5, 0.1, 0.0, 0.0, 0.0, 0)
                 + _c10(0, 0, 0, 0, 0, 0, 0, 0)
                 + _c10(2.5, 1.0, 0, 0, 0, 0, 0, 0))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.material(4)["ro"] == pytest.approx(1e-10)
    assert deck.material(4)["d0"] == 2.5               # untouched
    assert not report.complete
    assert any(skip.what.endswith("D0") for skip in report.skipped)


# ---------------------------------------------------------------------------
# Load curves -- converted from the field that uses them
# ---------------------------------------------------------------------------

def _curve(lcid: int, points) -> str:
    body = "*DEFINE_CURVE\n" + _c10(lcid)
    for x, y in points:
        body += f"{x:>20}{y:>20}\n"
    return body


def test_a_curve_takes_its_axes_from_the_field_that_uses_it() -> None:
    """A stress-strain law: the ordinate is a stress, the abscissa is not.

    The conversion goes into SFO, not into the points. LS-DYNA evaluates the
    curve as ``SFO x (value + OFFO)``, so the one factor converts all of it --
    and the points stay the numbers somebody measured, which is what a curve
    is for.
    """
    deck = _deck(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + _curve(7, [(0.0, 0.05), (0.5, 0.09)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    curve = deck.get_curves()[7]
    assert curve.points_list == [(0.0, 0.05), (0.5, 0.09)]   # untouched
    assert curve.header["sfo"] == pytest.approx(1e3)         # the stress
    # The abscissa is a strain: nothing to fold in, so the column the deck
    # left blank stays blank rather than gaining a 1.0.
    assert curve.header["sfa"] in (None, 0.0)
    assert report.curves["converted"] == 1
    assert report.ok and report.complete


def test_a_curve_already_scaled_keeps_its_own_factor_in_the_new_one() -> None:
    """SFO is the deck's, and the conversion multiplies into it.

    Overwriting it would throw away a scaling somebody put there on purpose --
    a curve digitised in one unit and used in another is exactly what SFA and
    SFO are for.
    """
    deck = _deck(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 1.0, 2.5)
        + f"{0.0:>20}{0.05:>20}\n")
    convert_deck(deck, KGMMMS, TMMS)

    assert deck.get_curves()[7].header["sfo"] == pytest.approx(2.5 * 1e3)


def test_a_curve_nobody_references_is_left_alone_and_said_so() -> None:
    """Its axes are unknowable, and a guess is a wrong material law."""
    deck = _deck(_curve(7, [(0.0, 1.0), (1.0, 2.0)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.get_curves()[7].points_list == [(0.0, 1.0), (1.0, 2.0)]
    assert not report.complete
    assert report.ok


def test_a_curve_used_two_incompatible_ways_is_a_conflict() -> None:
    """One curve as a stress law and as a load history: no factor does both."""
    deck = _deck(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*LOAD_NODE_POINT\n" + _c10(11, 3, 7, 1.0)
        + _curve(7, [(0.0, 1.0), (1.0, 2.0)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.get_curves()[7].points_list == [(0.0, 1.0), (1.0, 2.0)]
    assert not report.ok
    assert "*DEFINE_CURVE 7" in report.conflicts[0]


def test_a_nodal_load_curve_is_a_force_or_a_moment_by_its_row() -> None:
    """The DOF that decides sits in the row, not in the keyword."""
    deck = _deck(
        "*LOAD_NODE_POINT\n" + _c10(11, 3, 7, 1.0) + _c10(12, 6, 8, 1.0)
        + _curve(7, [(10.0, 2.5)])
        + _curve(8, [(10.0, 2.5)]))
    convert_deck(deck, KGMMMS, TMMS)

    curves = deck.get_curves()
    # kN -> N and kN.mm -> N.mm are the same factor here, and the abscissa is
    # a time in both: ms -> s is the thousandth on SFA.
    for lcid in (7, 8):
        assert curves[lcid].points_list == [(10.0, 2.5)]
        assert curves[lcid].header["sfa"] == pytest.approx(1e-3)
        assert curves[lcid].header["sfo"] == pytest.approx(1e3)


def test_a_prescribed_motion_curve_follows_its_vad() -> None:
    """VAD 0 is a velocity, VAD 2 a displacement -- and a displacement in
    millimetres does not move between these two systems at all."""
    deck = _deck(
        "*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + _c10(7, 1, 0, 7, 1.0)
        + "*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + _c10(8, 1, 2, 8, 1.0)
        + _curve(7, [(20.0, 5.0)])
        + _curve(8, [(20.0, 5.0)]))
    convert_deck(deck, KGMMMS, TMMS)

    curves = deck.get_curves()
    for lcid in (7, 8):
        assert curves[lcid].points_list == [(20.0, 5.0)]
        assert curves[lcid].header["sfa"] == pytest.approx(1e-3)   # ms -> s
    assert curves[7].header["sfo"] == pytest.approx(1e3)   # m/s -> mm/s
    # A displacement in millimetres does not move between these two systems,
    # so its factor is left at one rather than written as one.
    assert curves[8].header["sfo"] in (None, 0.0)


def test_a_table_converts_its_rates_and_each_curve_under_it() -> None:
    """A rate-dependent stress law: the table is filed by strain rate."""
    deck = _deck(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 31)
        + "*DEFINE_TABLE\n" + _c10(31) + f"{0.0:>20}\n{1.0:>20}\n"
        + _curve(311, [(0.0, 0.05)])
        + _curve(312, [(0.0, 0.06)]))
    convert_deck(deck, KGMMMS, TMMS)

    table = deck.filter("*DEFINE_TABLE")[0]
    # The table scales as SFA x (value + OFFA) too, so its rates stay as the
    # deck states them and the thousandth goes into the one factor.
    assert table.values == [0.0, 1.0]
    assert table.header["sfa"] == pytest.approx(1e3)     # 1/ms -> 1/s
    assert table.curves[0].points_list == [(0.0, 0.05)]
    assert table.curves[1].points_list == [(0.0, 0.06)]
    assert table.curves[0].header["sfo"] == pytest.approx(1e3)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def test_a_parameter_is_converted_once_as_what_it_stands_for() -> None:
    deck = _deck(
        "*PARAMETER\n" + _param("R", "rho", "7.85E-06") + _param("R", "ym", 210)
        + "*MAT_ELASTIC\n" + _c10(1, "&rho", "&ym", 0.3))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.parameters.resolve("rho") == pytest.approx(7.85e-9)
    assert deck.parameters.resolve("ym") == pytest.approx(210000.0)
    # The field still refers to it -- the number moved, not the reference.
    assert str(deck.material(1)["ro"]) == "&rho"
    assert len(report.parameters) == 2


def test_a_parameter_standing_for_two_quantities_is_a_conflict() -> None:
    deck = _deck(
        "*PARAMETER\n" + _param("R", "both", 1.0)
        + "*MAT_ELASTIC\n" + _c10(1, "&both", 210.0, 0.3)
        + "*CONTROL_TERMINATION\n" + _c10("&both"))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.parameters.resolve("both") == 1.0        # left alone
    assert not report.ok
    assert "&both" in report.conflicts[0]


def test_an_expression_whose_input_is_not_itself_a_quantity_carries_the_factor() -> None:
    """``rho`` stands in no dimensional field, so nothing under ``rho2`` moved.

    The density that reaches ``*MAT_ELASTIC`` is the expression's, and it has
    to convert somewhere: on the expression, since there is nothing below it
    to carry the factor instead.
    """
    deck = _deck(
        "*PARAMETER\n" + _param("R", "rho", "7.85E-06")
        + "*PARAMETER_EXPRESSION\n" + f"{'Rrho2':<10}rho*2\n"
        + "*MAT_ELASTIC\n" + _c10(1, "&rho2", 210.0, 0.3))
    report = convert_deck(deck, KGMMMS, TMMS)

    expressions = deck.get_parameter_expression()
    assert expressions["rho2"].raw == "(rho*2)*0.001"
    assert deck.parameters.resolve("rho2") == pytest.approx(7.85e-9 * 2)
    assert report.ok and report.complete


def test_an_expression_over_a_converted_input_is_left_exactly_as_written() -> None:
    """The other way round: ``rho`` is the density, so ``rho2`` follows it.

    Appending the factor here as well would apply it twice, which is why the
    two cases are told apart rather than treated alike.
    """
    deck = _deck(
        "*PARAMETER\n" + _param("R", "rho", "7.85E-06")
        + "*PARAMETER_EXPRESSION\n" + f"{'Rrho2':<10}rho*2\n"
        + "*MAT_ELASTIC\n" + _c10(1, "&rho", 210.0, 0.3)
        + "*MAT_ELASTIC\n" + _c10(2, "&rho2", 210.0, 0.3))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.get_parameter_expression()["rho2"].raw == "rho*2"
    assert deck.parameters.resolve("rho") == pytest.approx(7.85e-9)
    assert deck.parameters.resolve("rho2") == pytest.approx(7.85e-9 * 2)
    assert report.ok and report.complete


# ---------------------------------------------------------------------------
# The mesh, and the deck as a whole
# ---------------------------------------------------------------------------

def test_the_mesh_and_its_masses_convert() -> None:
    deck = _deck(
        "*NODE\n       1             1.0             2.0             3.0\n"
        "*ELEMENT_SHELL_THICKNESS\n"
        "       1       1       1       2       3       4\n"
        f"{0.6:>16}{0.6:>16}{0.6:>16}{0.6:>16}\n"
        "*ELEMENT_MASS\n" + f"{99:>8}{5:>8}{0.0025:>16}{1:>8}\n"
        "*INITIAL_VELOCITY_NODE\n" + _c10(5, 15.0, 0.0, 0.0))
    convert_deck(deck, KGMMMS, TMMS)

    assert deck.filter("*NODE")[0].coordinates.tolist() == [[1.0, 2.0, 3.0]]
    shells = deck.filter("*ELEMENT_SHELL")[0]
    assert shells.thickness.column("thic1")[0] == pytest.approx(0.6)
    masses = deck.filter("*ELEMENT_MASS")[0]
    assert masses.table.column("mass")[0] == pytest.approx(2.5e-6)
    velocities = deck.filter("*INITIAL_VELOCITY_NODE")[0]
    assert velocities.rows.column("vx")[0] == pytest.approx(15000.0)


def test_a_beam_section_converts_the_card_its_elform_built() -> None:
    """``*SECTION_BEAM``'s card 2 is not on the class -- its columns depend on
    ELFORM and are built at parse time -- so the converter has to read what
    the object turned out to hold, or every beam section stays unconverted."""
    deck = _deck(
        "*SECTION_BEAM\n" + _c10(3, 2, 1.0, 0, 0, 0, 0.0001, 0)
        + _c10(50.0, 200.0, 200.0, 400.0, 0.0)
        + "*SECTION_BEAM\n" + _c10(4, 6, 1.0) + _c10(125.0, 0.002, 0, 30.0))
    convert_deck(deck, KGMMMS, TMMS)

    resultant, discrete = deck.filter("*SECTION_BEAM")
    assert resultant["nsm"] == pytest.approx(1e-7)   # mass per length
    assert resultant["a"] == 50.0                    # an area, in mm2 either way
    assert resultant["iss"] == 200.0                 # L^4, likewise
    assert discrete["iner"] == pytest.approx(2e-6)   # mass moment of inertia
    assert discrete["vol"] == 125.0


def test_the_deck_restates_the_units_it_says_it_is_in() -> None:
    """A dummy's ``*UNITS`` is the one line in a deck that claims a system.

    In PRIMER's own spellings: the tonne is ``te``. Writing ``tonne`` there
    left the card saying something PRIMER does not read back.
    """
    deck = _deck("*UNITS\n" + _c10("kg", "mm", "ms"))
    convert_deck(deck, KGMMMS, TMMS)
    assert deck.filter("*UNITS")[0].units == ("te", "mm", "s")


def test_the_restated_units_keep_the_case_the_card_was_written_in() -> None:
    """PRIMER writes them upper case and the tree files in the wild are lower.

    So the one thing not to do is pick: a converted file should differ from
    its source in the units it names and in nothing else.
    """
    upper = _deck("*UNITS\n" + _c10("KG", "MM", "MS"))
    convert_deck(upper, KGMMMS, TMMS)
    assert upper.filter("*UNITS")[0].units == ("TE", "MM", "S")

    lower = _deck("*UNITS\n" + _c10("kg", "mm", "ms"))
    convert_deck(lower, KGMMMS, TMMS)
    assert lower.filter("*UNITS")[0].units == ("te", "mm", "s")


def test_zero_stays_zero_and_a_blank_stays_blank() -> None:
    deck = _deck("*MAT_ELASTIC\n" + _c10(1, 0.0, 210.0, 0.3))
    convert_deck(deck, KGMMMS, TMMS)
    assert deck.material(1)["ro"] == 0.0
    assert deck.material(1)["da"] is None


def test_there_and_back_again_leaves_the_numbers_where_they_started() -> None:
    """The strongest statement the conversion can make about itself."""
    body = ("*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
            + _c10(2, "1.00E-06", 20.0, 0.45, 0.05, 0.001, 0.3, 0.0015)
            + _c10(40.0, 5.0, 7)
            + _curve(7, [(0.0, 0.05), (0.5, 0.09)])
            + "*CONTROL_TERMINATION\n" + _c10(20.0)
            + "*NODE\n       1             1.0             2.0             3.0\n")
    there = _deck(body)
    convert_deck(there, KGMMMS, TMMS)
    convert_deck(there, TMMS, KGMMMS)

    original = _deck(body)
    for name in ("ro", "e", "sigy", "etan", "tdel", "c"):
        assert there.material(2)[name] == pytest.approx(original.material(2)[name])
    assert there.get_curves()[7].points_list == \
        original.get_curves()[7].points_list


def test_the_report_says_what_it_did_and_what_it_did_not() -> None:
    deck = _deck("*MAT_ELASTIC\n" + _c10(1, "7.85E-06", 210.0, 0.3)
                 + _curve(7, [(0.0, 1.0)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    assert report.values == 2                        # RO and E
    assert report.keywords["*MAT_ELASTIC"] == 2
    summary = report.summary()
    assert "kg-mm-ms -> t-mm-s" in summary
    assert "skipped" in summary                      # the unreferenced curve


# ---------------------------------------------------------------------------
# Includes LS-DYNA converts itself
# ---------------------------------------------------------------------------

def test_a_unit_transformed_include_has_its_factors_rescaled(tmp_path) -> None:
    """Its contents are already scaled on the way in, so they must not be again.

    ``*INCLUDE_TRANSFORM``'s FCTMAS / FCTTIM / FCTLEN are LS-DYNA's own unit
    conversion. Converting the file's numbers as well would apply a factor
    twice, so what changes for such an include is the factors -- which is
    what they are for.
    """
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*MAT_ELASTIC\n" + _c10(1, "7.85E-06", 210.0, 0.3) + "*END\n")
    master = tmp_path / "master.k"
    master.write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        + _c10(0, 0, 0, 0, 0, 0, 0, 0)      # id offsets
        + _c10("", "")                       # prefix / suffix
        + _c10(1.0, 1.0, 2.0)                # FCTMAS, FCTTIM, FCTLEN
        + "*END\n")
    deck = DynaParser.read(master)

    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.material(1)["e"] == 210.0            # the file is untouched
    transform = _transforms(deck)[0]
    factors = transform.factors
    assert factors["fctmas"] == pytest.approx(1e-3)
    assert factors["fcttim"] == pytest.approx(1e-3)
    assert factors["fctlen"] == pytest.approx(2.0)
    assert report.transformed_includes == ["part.k"]
    assert "part.k" in report.summary()


def test_setting_the_include_factors_round_trips_through_the_text() -> None:
    """The keyword keeps its block verbatim, so the card is edited in place."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        + _c10(0, 0, 0, 0, 0, 0, 0, 0) + _c10("", "") + _c10(1.0, 1.0, 1.0)
        + "*END\n")
    transform = _transforms(deck)[0]
    transform.set_factors(fctmas=0.001, fcttim=0.001)

    assert transform.factors["fctmas"] == pytest.approx(0.001)
    assert transform.factors["fctlen"] == pytest.approx(1.0)
    assert transform.path_text == "part.k"
    reread = DynaParser.read_string("\n".join(["*KEYWORD", *transform.write(),
                                               "*END"]) + "\n")
    assert _transforms(reread)[0].factors["fctmas"] == pytest.approx(0.001)


# ---------------------------------------------------------------------------
# The whole thing, through the include structure
# ---------------------------------------------------------------------------

def test_an_include_structure_converts_and_writes_back_per_file(tmp_path) -> None:
    """What the example script does: read a tree, convert, write file for file."""
    (tmp_path / "mats.k").write_text(
        "*KEYWORD\n*MAT_ELASTIC\n" + _c10(1, "7.85E-06", 210.0, 0.3) + "*END\n")
    (tmp_path / "master.k").write_text(
        "*KEYWORD\n*INCLUDE\nmats.k\n*CONTROL_TERMINATION\n" + _c10(20.0)
        + "*END\n")
    deck = DynaParser.read(tmp_path / "master.k")

    report = convert_deck(deck, KGMMMS, TMMS)
    out = tmp_path / "converted"
    deck.write_structured(out)

    assert report.ok and report.complete
    assert sorted(p.name for p in out.iterdir()) == ["master.k", "mats.k"]
    assert "210000" in (out / "mats.k").read_text()
    assert "0.02" in (out / "master.k").read_text()


# ---------------------------------------------------------------------------
# The catalog against the parser
# ---------------------------------------------------------------------------

def test_every_curve_use_names_a_field_the_keyword_actually_has() -> None:
    """A CURVE_USES entry for a column the parser does not model can never fire.

    It reads as coverage and behaves as none: the curve is reached through the
    referencing *field*, so an entry keyed on a name no keyword class declares
    silently classifies nothing, and the curve is reported as referenced by
    nothing. (``*AIRBAG_SIMPLE_AIRBAG_MODEL`` LCID was exactly that -- its card
    is kept verbatim, so the field never existed to match.)
    """
    classes = {cls.keyword: cls for cls in registered_classes().values()}
    dead = []
    for keyword, uses in CURVE_USES.items():
        cls = classes.get(keyword)
        assert cls is not None, f"{keyword} is in CURVE_USES but is not a keyword"
        declared = set(keyword_fields(cls))
        dead += [f"{keyword} {field.upper()}" for field in uses
                 if field not in declared]
    assert not dead, "curve uses naming fields no keyword declares: " + ", ".join(dead)


def test_every_curve_field_says_what_its_curve_holds() -> None:
    """The forward direction: an ``LC*`` field needs a curve use.

    Without one the curve it points at is reached by nothing, so its points are
    left in the source system and the report calls it unreferenced -- the same
    silent half-conversion an unclassified field causes, one level down. Goes
    by the ``LC`` prefix LS-DYNA spells load-curve references with; a curve
    field named otherwise (``PTLCID``, ``TBID``) is not caught here, and one
    named ``LC*`` that turns out to point at something else (a
    ``*DEFINE_FUNCTION``) belongs in an exemption beside this line rather than
    in silence.
    """
    # LC* fields that name no curve: *CONTROL_SOLUTION's LCINT is the number of
    # points a curve is discretised into (default 100), LCACC a flag for that.
    # *CONTROL_IMPLICIT_SOLVER's LCPACK is the matrix assembly package.
    not_curves = {("*CONTROL_SOLUTION", "lcint"), ("*CONTROL_SOLUTION", "lcacc"),
                  ("*CONTROL_IMPLICIT_SOLVER", "lcpack")}
    gaps = {}
    for keyword, table in FIELD_DIMENSIONS.items():
        uses = CURVE_USES.get(keyword, {})
        missing = sorted(name for name in table
                         if name.startswith("lc") and name not in uses
                         and (keyword, name) not in not_curves)
        if missing:
            gaps[keyword] = missing
    assert not gaps, f"curve fields with no stated use: {gaps}"


def test_a_curve_referencing_field_is_never_scaled_itself() -> None:
    """The id in a curve field is an id -- scaling it would point elsewhere.

    A field that holds *either* a quantity or an id is allowed a resolver, and
    then the resolver is what has to be right: asked about the id form it must
    answer dimensionless. Those are the ones where the trap is, so they are
    exercised rather than exempted. Or the id registry declares when it holds
    an id (a ``NumberRef`` read by sign or option), and the converter asks the
    registry before scaling -- exercised in the test after the next.
    """
    from HBMToolbox.DynaParser.keywords import mat as mat_kw
    from HBMToolbox.DynaParser.model import ids

    by_registry = {(cls.keyword, ref.name)
                   for cls, refs in ids._material_curves(mat_kw).items()
                   for ref in refs
                   if ref.sign != ids.ANY_SIGN or ref.when is not None}
    scaled = []
    for keyword, uses in CURVE_USES.items():
        table = FIELD_DIMENSIONS.get(keyword, {})
        for field, use in uses.items():
            entry = table.get(field)
            if entry is None or entry is FROM_USE or entry is REVIEW:
                continue
            if (keyword, field) in by_registry:
                continue
            if callable(entry):
                if use.only_when is None:
                    scaled.append(f"{keyword} {field.upper()} (always a curve)")
                continue                 # checked below, on the id form
            if not entry.dimensionless:
                scaled.append(f"{keyword} {field.upper()}")
    assert not scaled, "curve ids given a dimension: " + ", ".join(scaled)


def test_a_dual_purpose_field_is_dimensionless_when_it_holds_an_id() -> None:
    """The half of the resolver that matters: ``ELA = -12`` is curve 12.

    Given a dimension it would be scaled, and a scaled id is a different
    curve -- silently, since every id is a plausible id.
    """
    from HBMToolbox.Tools.units.catalog import dimension_of

    checks = (("*MAT_FABRIC", "ela",
               "*MAT_FABRIC\n" + _c10(1, "1.00E-06", 20.0, 20.0) + _c10(0.0)
               + _c10(0.0, 0.0, 0.0, -12)),
              ("*AIRBAG_SIMPLE_AIRBAG_MODEL", "area",
               "*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
               + _c10(5, 0, 0, 1.0, 1.0, 0.0, 0.0, 0.0)
               + _c10(700.0, 1000.0, 293.0, 10, 1.0, -12, 101325.0, 1.2)
               + _c10(0)))
    for keyword, field, text in checks:
        deck = _deck(text)
        held = deck.filter(keyword)[0]
        assert held[field] == -12
        assert dimension_of(held, field, deck).dimensionless, f"{keyword} {field}"


def test_the_kelvin_maxwell_decay_constant_follows_its_formulation() -> None:
    """MAT_061 DC is a decay constant under Maxwell and a time under Kelvin.

    One column, two meanings, chosen by FO -- and they convert by reciprocal
    factors, so reading the column without reading FO is wrong by 1e6 here.
    """
    def convert(fo: float):
        deck = DynaParser.read_string(
            "*KEYWORD\n*MAT_KELVIN-MAXWELL_VISCOELASTIC\n"
            + _c10(1, "1.00E-06", 2.0, 0.1, 0.01, 12.5, fo, 0.0) + "*END\n")
        convert_deck(deck, KGMMMS, TMMS)
        return deck.material(1)

    maxwell = convert(0.0)
    assert maxwell["dc"] == pytest.approx(12.5 * 1000)     # 1/ms -> 1/s
    assert maxwell["fo"] == 0.0

    kelvin = convert(1.0)
    assert kelvin["dc"] == pytest.approx(12.5 * 0.001)     # ms -> s
    # and the switch itself is a switch: scaled, it would select no formulation
    assert kelvin["fo"] == 1.0


def test_the_hysteresis_table_follows_the_sign_of_its_own_id() -> None:
    """MAT_077_O TBHYS: a negative table id swaps the curve's axes.

    Positive, its curves give a stress-reduction factor (0 to 1) as a function
    of the deviatoric strain energy density; negative, "the user provides
    W_dev(D, W_dev) instead", which the manual says outright "corresponds to
    swapping the load curve axes". One axis is dimensionless and the other is
    not, so reading the sign wrong scales the column that should be left alone
    and leaves the one that should move -- by 1000 here, either way.
    """
    def convert(tbhys: int):
        deck = _deck(
            "*MAT_OGDEN_RUBBER\n"
            + _c10(1, "1.00E-06", -0.3, 1, 0, 0.0, 0.0, 0.0)
            + _c10(tbhys, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
            + _c10(0.0, 0.0, 0.0, 0, 1.0, 0, 0.0, 0.0)
            + "*DEFINE_TABLE\n" + _c10(7) + f"{0.0:>20}\n"
            + _curve(71, [(2.0, 0.5)]))
        convert_deck(deck, KGMMMS, TMMS)
        curve = deck.filter("*DEFINE_TABLE")[0].curves[0]
        return curve.points_list, curve.header.get("sfa"), curve.header.get("sfo")

    # An energy density is a stress dimensionally, so it moves by 1000 from
    # kg-mm-ms to t-mm-s; the reduction factor is a ratio and does not move.
    # The points stay put either way -- the factor is what carries it.
    points, sfa, sfo = convert(7)               # W_dev on the abscissa
    assert points == [(2.0, 0.5)]
    assert sfa == pytest.approx(1e3) and sfo in (None, 0.0)

    points, sfa, sfo = convert(-7)              # ... and on the ordinate
    assert points == [(2.0, 0.5)]
    assert sfa in (None, 0.0) and sfo == pytest.approx(1e3)


def test_a_table_filed_under_two_quantities_is_a_conflict() -> None:
    """Agreeing about the curves is not the whole of agreeing about the table.

    A ``*DEFINE_TABLE`` carries a quantity its curves do not: the parameter
    they are filed under. A rate table and a hysteresis table both hold a
    stress against a dimensionless abscissa, so two fields can read the curves
    identically and that column differently -- and the answer was taken from
    whichever field the deck wrote first, which kg-mm-ms to kg-m-s makes a
    factor of a million.
    """
    def convert(rubber_first: bool):
        rubber = ("*MAT_OGDEN_RUBBER\n"
                  + _c10(1, "1.00E-06", -0.3, 1, 0, 0.0, 0.0, 0.0)
                  + _c10(-7, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
                  + _c10(0.0, 0.0, 0.0, 0, 1.0, 0, 0.0, 0.0))
        plastic = ("*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
                   + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
                   + _c10(0.0, 0.0, 7))
        first, second = (rubber, plastic) if rubber_first else (plastic, rubber)
        deck = _deck(first + second + "*DEFINE_TABLE\n" + _c10(7)
                     + f"{0.0:>20}\n" + _curve(71, [(2.0, 0.5)]))
        return deck, convert_deck(deck, KGMMMS, "kg-m-s")

    for rubber_first in (True, False):
        deck, report = convert(rubber_first)
        table = deck.filter("*DEFINE_TABLE")[0]
        assert not report.ok
        assert "*DEFINE_TABLE 7 is filed under" in report.conflicts[0]
        # Nothing was scaled -- neither the table's column nor its curves.
        assert table.header.get("sfa") in (None, 0.0)
        assert table.curves[0].header.get("sfo") in (None, 0.0)
        assert table.curves[0].points_list == [(2.0, 0.5)]


def test_the_tuler_butcher_impulse_is_a_squared_stress_times_time() -> None:
    """*MAT_ADD_EROSION IMPULSE is Kf in int (s1 - sth)^2 dt >= Kf.

    Read as a plain stress-times-time it converts by 1.0 between exactly these
    two systems -- the two errors cancel -- so it came through unchanged and
    looked converted.
    """
    from HBMToolbox.Tools.units import STRESS_IMPULSE

    assert STRESS_IMPULSE == (STRESS ** 2) * TIME
    assert system(KGMMMS).factor(STRESS_IMPULSE, system(TMMS)) == pytest.approx(1e3)
    assert system(KGMMMS).factor(STRESS * TIME, system(TMMS)) == pytest.approx(1.0)


def test_joint_stiffness_curves_are_classified() -> None:
    """An HBM is full of *CONSTRAINED_JOINT_STIFFNESS; its curves must convert."""
    uses = CURVE_USES["*CONSTRAINED_JOINT_STIFFNESS"]
    from HBMToolbox.Tools.units import FORCE as F
    from HBMToolbox.Tools.units import MOMENT, VELOCITY

    assert uses["lcidph"].abscissa.dimensionless          # a rotation, in radians
    assert uses["lcidph"].ordinate == MOMENT
    assert uses["dlcidph"].abscissa == RATE
    assert uses["lcidx"].abscissa == LENGTH
    assert uses["lcidx"].ordinate == F
    assert uses["dlcidx"].abscissa == VELOCITY


def test_a_parameter_in_a_scale_factor_is_what_gets_scaled() -> None:
    """The deck said "this curve is scaled by &sfo", and it still is.

    What changes is what &sfo is worth. Overwriting the field with a number
    would take the reference out of the deck -- and with it whatever else the
    parameter was steering, which is the reason somebody wrote a parameter
    there instead of a number.
    """
    deck = _deck(
        "*PARAMETER\n" + _param("R", "sfo", 2.0)
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    # The reference is still the reference; the number behind it moved.
    assert str(deck.get_curves()[7].header["sfo"]) == "&sfo"
    assert deck.parameters.resolve("sfo") == pytest.approx(2.0 * 1e3)
    assert len(report.parameters) == 1
    assert report.ok and report.complete


def test_a_zero_parameter_in_a_scale_factor_is_written_as_the_factor() -> None:
    """&sfo = 0.0 stands for 1.0; scaling it would leave 0.0, still 1.0.

    The conversion would be lost without a word, so the field gets the
    converted number and the parameter keeps its value.
    """
    deck = _deck(
        "*PARAMETER\n" + _param("R", "sfo", 0.0)
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.get_curves()[7].header["sfo"] == pytest.approx(1e3)
    assert deck.parameters.resolve("sfo") == pytest.approx(0.0)
    assert any("&sfo" in line for line in report.parameters)
    assert report.ok and report.complete


def test_a_parameter_scaling_two_different_axes_is_a_conflict() -> None:
    """One name, two factors: the same check every other parameter gets.

    A scale factor is a ratio rather than a quantity, but the factor it has to
    be multiplied by is the axis's -- so a name standing in a strain axis and
    in a stress axis is a name that would have to be two numbers, and saying
    so is better than picking one.
    """
    deck = _deck(
        "*PARAMETER\n" + _param("R", "s", 1.0)
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*BOUNDARY_PRESCRIBED_MOTION_NODE\n" + _c10(9, 1, 0, 8, 1.0)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&s")
        + f"{0.0:>20}{0.05:>20}\n"
        + "*DEFINE_CURVE\n" + _c10(8, 0, "&s", 1.0)
        + f"{0.0:>20}{1.0:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.parameters.resolve("s") == pytest.approx(1.0)   # left alone
    assert not report.ok
    assert any("&s" in line or "S" in line for line in report.conflicts)


def _pcard(ptype: str, name: str, value) -> str:
    """One ``*PARAMETER`` line: the type-and-name field is ten columns."""
    return f"{ptype + name:<10}{value}\n"


def test_a_parameter_in_a_scale_factor_reaches_its_own_card() -> None:
    """Scaling the reference is no use if the number behind it stays put.

    The curve keeps saying ``&sfo`` and the ``*PARAMETER`` card is what
    changes -- which is the whole point of the parameter being there, and is
    what a reader opening the converted deck will look at.
    """
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "sfo", "2.0")
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    written = deck.write_string()
    assert "Rsfo" in written and "2000" in written
    assert "&sfo" in written                      # the reference is still one
    assert report.ok and report.complete


def test_an_expression_that_follows_a_converted_parameter_is_not_a_gap() -> None:
    """It carries the factor already, through what it is computed from.

    Rewriting the expression as well would apply the factor twice, so it is
    left alone -- and saying it was *skipped* would be wrong in the other
    direction: the number it stands for did move.
    """
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "ym", "210.0")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "sfo", "ym*0.01")
        + "*MAT_ELASTIC\n" + _c10(1, "1.00E-06", "&ym", 0.30)
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.parameters.resolve("ym") == pytest.approx(210_000.0)
    assert deck.parameters.resolve("sfo") == pytest.approx(2100.0)
    assert "ym*0.01" in deck.write_string()       # the expression is untouched
    assert report.complete
    assert any("computed from" in line for line in report.parameters)


def test_an_expression_nothing_under_it_moved_carries_the_factor_itself() -> None:
    """The other half of the rule, and the one that has to write something.

    Where none of an expression's inputs moved, it did not convert and neither
    did the field it stands in -- so the factor goes onto the expression:
    ``base*1.9`` becomes ``(base*1.9)*1000.0``. Leaving it and reporting it
    would leave a stress curve in the units it went in with.
    """
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "base", "1.9")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "sfo", "base*1.9")
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    assert "Rsfo      (base*1.9)*1000.0" in deck.write_string()
    assert deck.parameters.resolve("sfo") == pytest.approx(1.9 * 1.9 * 1e3)
    # The input it is computed from is not a quantity of its own and stays put.
    assert deck.parameters.resolve("base") == pytest.approx(1.9)
    assert report.ok and report.complete


def test_the_factor_appended_to_an_expression_is_parenthesised() -> None:
    """``a+b`` times a thousand is not ``a+b*1000.0``.

    A bare multiplier survives an expression that is all products and changes
    the meaning of one that is not -- and the difference is a silently wrong
    number rather than a syntax error, so the expression is wrapped whatever
    it looks like.
    """
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "a", "1.0") + _pcard("R", "b", "1.0")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "sfo", "a+b")
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    convert_deck(deck, KGMMMS, TMMS)

    assert "(a+b)*1000.0" in deck.write_string()
    assert deck.parameters.resolve("sfo") == pytest.approx(2000.0)


def test_the_appended_factor_is_a_real_literal() -> None:
    """``1000`` and ``1000.0`` are the same number and not the same token.

    An expression that goes integer part-way through divides like one, and a
    scale factor is exactly where that would show up as a curve quietly
    flattened to zero.
    """
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "base", "2.0")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "sfo", "base")
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    convert_deck(deck, KGMMMS, TMMS)

    assert "*1000.0" in deck.write_string()
    assert "*1000\n" not in deck.write_string()


def test_converting_there_and_back_returns_the_expression_to_its_value() -> None:
    """The factors nest rather than cancel textually, and the number comes home."""
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "base", "1.9")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "sfo", "base*1.9")
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    convert_deck(deck, KGMMMS, TMMS)
    convert_deck(deck, TMMS, KGMMMS)

    assert deck.parameters.resolve("sfo") == pytest.approx(1.9 * 1.9)


def test_an_integer_expression_is_reported_rather_than_made_a_real() -> None:
    """The factor is a real, and an integer parameter would round the product."""
    deck = _deck(
        "*PARAMETER\n" + _pcard("I", "n", "2")
        + "*PARAMETER_EXPRESSION\n" + _pcard("I", "sfo", "n*2")
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    assert "n*2" in deck.write_string() and "1000" not in deck.write_string()
    assert not report.complete
    assert "*DEFINE_CURVE SFO" in report.summary()


def test_an_expression_follows_through_another_expression() -> None:
    """The factor is carried by the plain parameter at the bottom of the chain."""
    deck = _deck(
        "*PARAMETER\n" + _pcard("R", "ym", "210.0")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "half", "ym*0.5")
        + "*PARAMETER_EXPRESSION\n" + _pcard("R", "sfo", "half*0.01")
        + "*MAT_ELASTIC\n" + _c10(1, "1.00E-06", "&ym", 0.30)
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 7)
        + "*DEFINE_CURVE\n" + _c10(7, 0, 0.0, "&sfo")
        + f"{0.0:>20}{0.05:>20}\n")
    report = convert_deck(deck, KGMMMS, TMMS)

    assert deck.parameters.resolve("sfo") == pytest.approx(210_000.0 * 0.5 * 0.01)
    assert report.complete


# ---------------------------------------------------------------------------
# The airbag's gas card
# ---------------------------------------------------------------------------

def _airbag(area="      0.01") -> str:
    return ("*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
            + _c10(5, 0, 0, 1.0, 1.0, "1000000.", 0.0, 0.0)
            + f"{700.0:>10}{1000.0:>10}{293.0:>10}{10:>10}{1.0:>10}{area}"
              f"{101325.0:>10}{'1.20E-09':>10}\n"
            + _c10(0))


def test_the_airbags_gas_card_converts() -> None:
    """Card 3 was kept verbatim, so none of it converted and nothing said so.

    The heat capacities are the loud ones -- "Joules/kg/K" is a factor of a
    million between these two systems -- but the ambient pressure and density
    are the ones a reader would have caught, and neither moved either.
    """
    deck = _deck(_airbag())
    report = convert_deck(deck, KGMMMS, TMMS)

    bag = deck.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]
    assert bag["cv"] == pytest.approx(700.0 * 1e6)       # J/kg/K
    assert bag["cp"] == pytest.approx(1000.0 * 1e6)
    assert bag["pe"] == pytest.approx(101325.0 * 1e3)    # a pressure
    assert bag["ro"] == pytest.approx(1.2e-9 * 1e-3)     # a density
    assert bag["t"] == pytest.approx(293.0)              # kelvin either way
    assert bag["lcid"] == 10                             # a curve id, not a number
    assert bag["mu"] == pytest.approx(1.0)               # a shape factor
    assert report.ok and report.complete


def test_a_negative_airbag_exit_area_is_a_curve_id_and_is_left_alone() -> None:
    """One column, two meanings, and the sign chooses.

    ``AREA`` at or above zero is the hole; below it, ``|AREA|`` names a curve
    giving the area against pressure. Scaling an id moves it to another curve
    -- mm² is mm² between these two systems, so this is a trap that springs
    only against a third, which is when nobody is looking.
    """
    from HBMToolbox.Tools.units.catalog import dimension_of

    named = _deck(_airbag(area=f"{-12:>10}"))
    bag = named.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]
    assert dimension_of(bag, "area", named).dimensionless

    hole = _deck(_airbag())
    area = hole.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]
    assert not dimension_of(area, "area", hole).dimensionless

    # ... and the id survives the conversion as the id it is.
    convert_deck(named, KGMMMS, TMMS)
    assert bag["area"] == pytest.approx(-12.0)


def test_the_airbag_inflator_curve_carries_a_mass_flow() -> None:
    """What goes in against time, and what goes out against the pressure."""
    deck = _deck(_airbag() + _curve(10, [(1.0, 2.0)]))
    convert_deck(deck, KGMMMS, TMMS)

    curve = deck.get_curves()[10]
    assert curve.header["sfa"] == pytest.approx(1e-3)    # ms -> s
    # kg/ms -> t/s is 1e-3 / 1e-3 ... a mass flow does not move between these.
    assert curve.header["sfo"] in (None, 0.0)


def test_mat_fabrics_dual_purpose_columns_reach_their_curves() -> None:
    """Card 3 holds four columns that are a quantity *or* a curve id.

    LS-DYNA tells them apart by the sign, and until now none of them reached a
    curve at all -- so an airbag fabric came out of a conversion with its
    leakage still on the source system's clock.
    """
    deck = _deck(
        "*MAT_FABRIC\n" + _c10(1, "1.00E-06", 20.0, 20.0)
        + _c10(0.0)
        # AOPT, FLC, FAC, ELA, LNRC, FORM, FVOPT, TSRFAC
        + _c10(0.0, -31, -32, -33, 0.0, 0.0, 0.0, -34)
        + _curve(31, [(1.0, 1.0)]) + _curve(32, [(1.0, 1.0)])
        + _curve(33, [(1.0, 1.0)]) + _curve(34, [(1.0, 1.0)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    curves = deck.get_curves()
    # FLC, ELA and TSRFAC are all given over time; FAC over absolute pressure.
    for lcid in (31, 33, 34):
        assert curves[lcid].header["sfa"] == pytest.approx(1e-3), lcid
    assert curves[32].header["sfa"] == pytest.approx(1e3)      # a pressure
    # ELA's curve carries an area, which does not move between these systems.
    assert curves[33].header["sfo"] in (None, 0.0)
    assert report.ok and report.complete


def test_a_positive_leakage_coefficient_does_not_claim_a_curve() -> None:
    """The reason the sign test exists.

    ``FLC = 2.0`` is a leakage coefficient of two, not load curve 2 -- and
    claiming its curve would put a second, disagreeing use on whatever curve
    happens to carry that number, which turns a conversion that works into a
    reported conflict.
    """
    deck = _deck(
        "*MAT_FABRIC\n" + _c10(1, "1.00E-06", 20.0, 20.0)
        + _c10(0.0)
        + _c10(0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        + _c10(2, "1.00E-06", 20.0, 0.45, 0.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 2)
        + _curve(2, [(0.0, 0.05)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    # Curve 2 is a stress law and nothing else, so it converts as one.
    assert deck.get_curves()[2].header["sfo"] == pytest.approx(1e3)
    assert report.ok and not report.conflicts


def test_tsrfac_needs_no_sign_test_because_the_manual_gives_it_none() -> None:
    """Negative *and* one-and-above are curve ids; a factor is written 0 to 1.

    A non-integral real is not an id (``Graph._resolve_id``), so the factor
    form falls out without a test of its own -- and the alternate method,
    which writes the id positive, is reached where a sign test would have
    missed it.
    """
    for tsrfac, expected in ((-34, True), (34.0, True), (0.5, False)):
        deck = _deck(
            "*MAT_FABRIC\n" + _c10(1, "1.00E-06", 20.0, 20.0) + _c10(0.0)
            + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tsrfac)
            + _curve(34, [(1.0, 1.0)]))
        convert_deck(deck, KGMMMS, TMMS)
        moved = deck.get_curves()[34].header["sfa"] is not None
        assert moved is expected, tsrfac


# ---------------------------------------------------------------------------
# *CONTACT's optional cards
# ---------------------------------------------------------------------------

def _contact(card_c: str, name: str = "*CONTACT_AUTOMATIC_SINGLE_SURFACE",
             card_d: str = "") -> str:
    return (name + "\n" + _c10(1) + _c10(0.1) + _c10(1.0)
            + _c10(2, 0.1)                                   # A
            + _c10(0.0, 0, 0, 0, 0, 0, 2.5, 1.5)             # B: SLDTHK, SLDSTF
            + card_c + card_d)


def test_the_contact_optional_cards_convert() -> None:
    """They were kept verbatim, so none of them did -- and several carry units.

    A penetration distance, a solid element's contact thickness, the stiffness
    that overrides its bulk modulus, the interval between penetration reports,
    and the distance the nonlinear force scaling runs over.
    """
    deck = _deck(_contact(_c10(1, 0, 0.0, 1.5),
                          card_d=_c10(0, 2.0, 1.0, 1.0, 5.0)))
    report = convert_deck(deck, KGMMMS, TMMS)

    contact = deck.filter("*CONTACT")[0]
    assert contact["sldstf"] == pytest.approx(1.5 * 1e3)     # a stress
    assert contact["sldthk"] == pytest.approx(2.5)           # mm is mm
    assert contact["dtpchk"] == pytest.approx(2.0 * 1e-3)    # ms -> s
    assert contact["dnlscl"] == pytest.approx(5.0)           # a distance
    assert report.ok and report.complete


def test_dtstif_converts_only_in_the_reading_that_is_a_time() -> None:
    """One column, three readings, and only one of them carries a unit.

    Above zero DTSTIF is the time step the SOFT stiffness is computed with;
    between -1 and -0.01 it is the fraction of a moving average; at or below
    -1 it is the id of a curve. Scaling either of the last two would be a
    fraction a thousand times wrong, or a curve id pointing somewhere else.
    """
    for written, expected in ((1.5, 1.5e-3), (-0.5, -0.5), (-7, -7)):
        deck = _deck(_contact(_c10(1, 0, 0.0, written)))
        convert_deck(deck, KGMMMS, TMMS)
        assert deck.filter("*CONTACT")[0]["dtstif"] == pytest.approx(expected), written


def test_a_mortar_contact_reads_the_same_column_as_a_penetration_depth() -> None:
    """Card C's columns 3 and 4 are DPRFAC / DTSTIF, or MPAR1 / MPAR2.

    Which pair applies is in the keyword's own name, so it is answerable --
    and on a Mortar contact column 4 is a depth where IGNORE is 4 and unused
    otherwise, neither of which is a time.
    """
    from HBMToolbox.Tools.units.catalog import dimension_of

    mortar = "*CONTACT_AUTOMATIC_SINGLE_SURFACE_MORTAR"
    for ignore, dimensionless in ((4, False), (2, True)):
        deck = _deck(_contact(_c10(1, ignore, 0.0, 1.5), name=mortar))
        contact = deck.filter("*CONTACT")[0]
        assert dimension_of(contact, "dtstif", deck).dimensionless is dimensionless

    # ... and on an ordinary contact the same value is the time step.
    deck = _deck(_contact(_c10(1, 4, 0.0, 1.5)))
    contact = deck.filter("*CONTACT")[0]
    assert not dimension_of(contact, "dtstif", deck).dimensionless


def test_the_curve_a_contact_names_at_minus_one_or_below_converts() -> None:
    """``DTSTIF <= -1`` names a curve giving the time step over time.

    Both axes are times, so both of the curve's factors move -- and the band
    between -1 and 0 must not reach a curve at all, since a fraction of -0.5
    is not load curve 0 or any other.
    """
    deck = _deck(_contact(_c10(1, 0, 0.0, -7)) + _curve(7, [(1.0, 0.5)]))
    convert_deck(deck, KGMMMS, TMMS)

    curve = deck.get_curves()[7]
    assert curve.header["sfa"] == pytest.approx(1e-3)
    assert curve.header["sfo"] == pytest.approx(1e-3)

    # A fraction reaches nothing, so a curve that happens to exist is untouched
    # by this contact (and reported as referenced by nothing).
    other = _deck(_contact(_c10(1, 0, 0.0, -0.5)) + _curve(7, [(1.0, 0.5)]))
    report = convert_deck(other, KGMMMS, TMMS)
    assert other.get_curves()[7].header["sfa"] in (None, 0.0)
    assert report.ok and not report.complete


def test_a_prescribed_motion_offset_converts() -> None:
    """Where the axis of a DOF 9/10/11 motion sits is a pair of lengths.

    Kept verbatim they went through a conversion untouched, which puts the
    axis somewhere else in the new system -- and a rotation about the wrong
    axis is a different boundary condition, not a scaled one.
    """
    deck = _deck(
        "*BOUNDARY_PRESCRIBED_MOTION_RIGID\n"
        + _c10(101, 9, 0, 8, 1.0) + _c10(25.0, 30.0, 5, 11, 12))
    report = convert_deck(deck, KGMMMS, "kg-m-s")

    kw = deck.filter("*BOUNDARY_PRESCRIBED_MOTION_RIGID")[0]
    assert kw.values["offset1"] == pytest.approx(0.025)      # mm -> m
    assert kw.values["offset2"] == pytest.approx(0.030)
    # The ids beside them are names, and names do not scale.
    assert (kw.values["lrb"], kw.values["node1"]) == (5, 11)
    assert report.ok and report.complete


def test_a_final_geometrys_per_node_curve_is_reached() -> None:
    """The header names a default interpolation curve and each node may override it.

    Only the header's was classified, so a deck that set the curve per node
    had those curves reported as referenced by nothing.
    """
    deck = _deck(
        "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY\n" + _c10(1, 7)
        + f"{101:>8}{1.5:>16}{2.5:>16}{0.0:>16}{9:>8}\n"
        + _curve(7, [(1.0, 0.5)]) + _curve(9, [(1.0, 0.5)]))
    report = convert_deck(deck, KGMMMS, TMMS)

    for lcid in (7, 9):
        assert deck.get_curves()[lcid].header["sfa"] == pytest.approx(1e-3), lcid
    assert report.ok and report.complete


def test_a_moving_rigidwall_converts_its_mass_and_velocity() -> None:
    """Every option of the wall was an unsupported keyword, so nothing of it
    converted -- because nothing of it survived the write at all."""
    deck = _deck(
        "*RIGIDWALL_PLANAR_MOVING_FINITE\n"
        + _c10(0, 0, 0, 0.0, 0.0, 0.0, 1.0)
        + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0)
        + _c10(100.0, 200.0, 0.0, 500.0, 300.0)
        + _c10(75.0, -15.0))
    report = convert_deck(deck, KGMMMS, TMMS)

    wall = deck.filter("*RIGIDWALL_PLANAR_MOVING_FINITE")[0]
    assert wall["mass"] == pytest.approx(75.0 * 1e-3)      # kg -> tonne
    assert wall["v0"] == pytest.approx(-15.0 * 1e3)        # m/s -> mm/s
    assert wall["lenl"] == pytest.approx(500.0)            # mm is mm
    assert report.ok and report.complete


def test_an_airbag_sensor_trigger_converts() -> None:
    """A bag at the wrong threshold does not fire late -- it fires or it does not."""
    deck = _deck(
        "*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
        + _c10(5, 0, -7, 1.0, 1.0, 0.0, 0.0, 0.0)
        + _c10(0.0, 0.0, 0.0, 0.02, 2.0)
        + _c10(0.0, 0.0, 0.0, 5.0)
        + _c10(0.0, 0.0, 0.0, 3.0)
        + _c10(700.0, 1000.0, 293.0, 10, 1.0, 0.01, 101325.0, "1.2e-09")
        + _c10(0))
    report = convert_deck(deck, KGMMMS, TMMS)

    bag = deck.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]
    assert bag["amag"] == pytest.approx(0.02 * 1e6)        # mm/ms2 -> mm/s2
    assert bag["tdur"] == pytest.approx(2.0 * 1e-3)        # ms -> s
    assert bag["dvmag"] == pytest.approx(5.0 * 1e3)        # m/s -> mm/s
    assert bag["umag"] == pytest.approx(3.0)               # mm is mm
    assert report.ok and report.complete


# ---------------------------------------------------------------------------
# Value-or-curve columns: the id registry decides, the curve takes the units
# ---------------------------------------------------------------------------

KGMS = "kg-m-s"


def test_a_negative_modulus_is_a_curve_id_and_is_not_scaled() -> None:
    """``*MAT_VISCOELASTIC`` BULK = -200 is curve 200, a modulus of temperature.

    Scaled as the modulus it otherwise is, it came out -200000 -- a curve id
    the deck does not define. The value stays; the curve carries the stress.
    """
    deck = _deck("*MAT_VISCOELASTIC\n" + _c10(2, "1.00E-06", -200, 1.0, 0.5, 0.1)
                 + _curve(200, [(273.0, 2.0), (373.0, 1.0)]))
    report = convert_deck(deck, KGMMMS, TMMS)
    mat = deck.filter("*MAT_VISCOELASTIC")[0]
    assert mat["bulk"] == -200
    assert mat["g0"] == pytest.approx(1e3)                 # a modulus, GPa -> MPa
    curve = deck.get_curves()[200]
    assert curve.header["sfo"] == pytest.approx(1e3)       # the modulus
    assert curve.header["sfa"] in (None, 0.0)              # kelvin is kelvin
    assert report.ok and report.complete


def test_muscle_activation_curve_goes_over_time() -> None:
    deck = _deck("*MAT_MUSCLE\n"
                 + _c10(1, "1.00E-06", 1.0, 0.5, 0.3, 0.5, 10.0, 0.002)
                 + _c10(-100, 1.0, 1.0, 1.0, 0.0)
                 + _curve(100, [(0.0, 0.0), (10.0, 1.0)]))
    report = convert_deck(deck, KGMMMS, KGMS)
    muscle = deck.filter("*MAT_MUSCLE")[0]
    assert muscle["alm"] == -100
    assert muscle["pis"] == pytest.approx(0.3e9)           # GPa -> Pa
    assert muscle["srm"] == pytest.approx(0.5e3)           # 1/ms -> 1/s
    assert muscle["dmp"] == pytest.approx(0.002e6)         # stress x time
    curve = deck.get_curves()[100]
    assert curve.header["sfa"] == pytest.approx(1e-3)      # ms -> s
    assert curve.header["sfo"] in (None, 0.0)              # an activation level
    assert report.ok and report.complete


def test_a_positive_muscle_activation_is_a_level_and_names_no_curve() -> None:
    deck = _deck("*MAT_MUSCLE\n"
                 + _c10(1, "1.00E-06", 1.0, 0.5, 0.3, 0.5, 10.0, 0.0)
                 + _c10(3.0, 1.0, 1.0, 1.0, 0.0)
                 + _curve(3, [(0.0, 0.0), (10.0, 1.0)]))
    report = convert_deck(deck, KGMMMS, KGMS)
    assert deck.filter("*MAT_MUSCLE")[0]["alm"] == 3.0
    # curve 3 is used by nothing, and says so -- ALM = 3.0 did not claim it
    assert report.curves["unresolved"] == 1


def _spotweld(opt, card2) -> str:
    return ("*MAT_SPOTWELD_DAMAGE-FAILURE\n"
            + _c10(7, "7.8E-06", 210.0, 0.3, 0.3, 0.0, 0.0, 0.0)
            + _c10(0.0, *card2, 0)
            + _c10(0.0, opt, 0.0, 0.0, 0, 0.0, "", 0.0))


def test_spotweld_card_2_takes_the_dimensions_opt_gives_it() -> None:
    # OPT = 3: ZD and ZT are a notch diameter and a sheet thickness.
    notch = _deck(_spotweld(3, (5.0, 1.5, 1.0, 1.0, 1.0, 0.2)))
    convert_deck(notch, KGMMMS, KGMS)
    weld = notch.filter("*MAT_SPOTWELD")[0]
    assert (weld["nrr"], weld["nrs"], weld["nrt"]) == pytest.approx((5e-3, 1.5e-3, 1.0))
    assert weld["mtt"] == pytest.approx(0.2e-3)            # ZRRAD, a radius

    # OPT = 1: SIGAX / SIGTAU are stresses, not forces.
    stress = _deck(_spotweld(1, (0.5, 0.3, 0.0, 0.0, 0.0, 0.0)))
    convert_deck(stress, KGMMMS, KGMS)
    assert stress.filter("*MAT_SPOTWELD")[0]["nrr"] == pytest.approx(0.5e9)

    # OPT = 12: user values -- reported, not scaled on a guess.
    user = _deck(_spotweld(12, (5.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    report = convert_deck(user, KGMMMS, KGMS)
    assert user.filter("*MAT_SPOTWELD")[0]["nrr"] == 5.0
    assert not report.complete


def test_a_negative_spotweld_resultant_is_a_curve_of_strain_rate() -> None:
    deck = _deck(_spotweld(0, (-70, 2.0, 0.0, 0.0, 0.0, 0.0))
                 + _curve(70, [(0.0, 2.0), (1.0, 3.0)]))
    report = convert_deck(deck, KGMMMS, KGMS)
    weld = deck.filter("*MAT_SPOTWELD")[0]
    assert weld["nrr"] == -70
    assert weld["nrs"] == pytest.approx(2.0e3)             # kN -> N
    curve = deck.get_curves()[70]
    assert curve.header["sfa"] == pytest.approx(1e3)       # 1/ms -> 1/s
    assert curve.header["sfo"] == pytest.approx(1e3)       # the force
    assert report.ok


def test_discrete_beam_stiffness_curve_and_value() -> None:
    deck = _deck("*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM\n"
                 + _c10(8, 1.0, -80, 5.0, 0.0, 0.0, 0.0, 0.0)
                 + _c10(*[0.0] * 6, 0)
                 + _c10(*[0] * 6) + _c10(*[0.0] * 6) + _c10(*[0.0] * 6)
                 + _c10(*[0.0] * 6)
                 + _curve(80, [(0.0, 0.0), (1.0, 2.0)]))
    convert_deck(deck, KGMMMS, KGMS)
    beam = deck.filter("*MAT_NONLINEAR_PLASTIC")[0]
    assert beam["tkr"] == -80
    assert beam["tks"] == pytest.approx(5.0e6)             # kN/mm -> N/m
    curve = deck.get_curves()[80]
    assert curve.header["sfa"] == pytest.approx(1e-3)      # mm -> m
    assert curve.header["sfo"] == pytest.approx(1e3)       # kN -> N


def test_gissmo_failure_table_is_filed_by_lode_parameter_not_rate() -> None:
    deck = _deck("*MAT_ADD_DAMAGE_GISSMO\n"
                 + _c10(2, "", 0, 0.0, 1, 0.5)
                 + _c10(31, 0.0, 2.0, 0.0, 1.0, 0, 0, 0)
                 + "*DEFINE_TABLE\n" + _c10(31) + f"{-1.0:>20}\n{1.0:>20}\n"
                 + _curve(311, [(0.0, 0.5)]) + _curve(312, [(0.0, 0.6)]))
    convert_deck(deck, KGMMMS, TMMS)
    table = deck.filter("*DEFINE_TABLE")[0]
    assert table.header["sfa"] in (None, 0.0)              # a Lode parameter


def test_erosion_strain_limits_go_over_element_size() -> None:
    deck = _deck("*MAT_ADD_EROSION\n" + _c10(2, 0.0, 0.0, 0.0, 0.0, 0.0, 1, 0)
                 + _c10(*[0.0] * 8) + _c10(0, "", "", "", "", "", "", 0)
                 + _c10(0, 0.0, 0.0, 0.0, 0.0, 40, 0, 0)
                 + _curve(40, [(1.0, 0.3), (5.0, 0.2)]))
    convert_deck(deck, KGMMMS, KGMS)
    assert deck.get_curves()[40].header["sfa"] == pytest.approx(1e-3)   # mm -> m


def test_the_mass_scaling_card_of_control_timestep_converts() -> None:
    # card 2: DT2MSF a factor, DT2MSLC a curve id, IMSCL a part set -- none a time
    deck = _deck("*CONTROL_TIMESTEP\n" + _c10(0.0, 0.9, 0, 0.0, -0.001)
                 + _c10(0.5, 12, 3, 0, 0, 0.0, 0.0, 0))
    convert_deck(deck, KGMMMS, TMMS)
    ts = deck.filter("*CONTROL_TIMESTEP")[0]
    assert ts.dt2ms == pytest.approx(-1e-6)              # a time: ms -> s
    assert (ts.dt2msf, ts.dt2mslc, ts.imscl) == (0.5, 12, 3)


def _ovto_like(tmp_path, factor_card: str):
    """A master in t-mm-s with a kg-mm-ms include behind FCTMAS / FCTTIM given
    by a parameter, as the OVTO load cases are written."""
    (tmp_path / "env.k").write_text(
        "*KEYWORD\n*CONTROL_TERMINATION\n     100.0\n*END\n", encoding="utf-8")
    master = tmp_path / "main.k"
    master.write_text(
        "*KEYWORD\n*PARAMETER\nRU_Scal        0.001\nRx_len    -310.3454\n"
        "*INCLUDE_TRANSFORM\nenv.k\n\n\n" + factor_card + "\n\n"
        "*MAT_ELASTIC\n         1  1.0E-9   500.0       0.3\n"
        "*DEFINE_COORDINATE_SYSTEM\n         1    &x_len       0.0       0.0"
        "       1.0       0.0       0.0\n       0.0       1.0       0.0\n*END\n",
        encoding="utf-8")
    return master


def test_include_factors_given_by_a_parameter_convert_as_numbers(tmp_path) -> None:
    deck = DynaParser.read(_ovto_like(tmp_path, "   &U_Scal   &U_Scal"))
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    marker = next(k for inc in deck.includes for k in inc.keywords
                  if k.name.startswith("*INCLUDE_TRANSFORM"))
    assert marker.factors["fctmas"] == pytest.approx(1.0)      # 0.001 * 1000
    assert marker.factors["fcttim"] == pytest.approx(1.0)
    assert any("&U_Scal" in p for p in report.parameters)
    term = next(k for k in deck.keywords if k.name == "*CONTROL_TERMINATION")
    assert term.values["endtim"] == 100.0                      # LS-DYNA's to scale
    assert report.ok


def test_an_include_factor_that_does_not_resolve_is_a_conflict(tmp_path) -> None:
    deck = DynaParser.read(_ovto_like(tmp_path, "   &nobody   &nobody"))
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    assert not report.ok and "&nobody" in report.conflicts[0]
    term = next(k for k in deck.keywords if k.name == "*CONTROL_TERMINATION")
    assert term.values["endtim"] == 100.0                      # not converted either


def test_a_parameter_a_factor_of_one_leaves_keeps_every_digit(tmp_path) -> None:
    deck = DynaParser.read(_ovto_like(tmp_path, "   &U_Scal   &U_Scal"))
    convert_deck(deck, "t-mm-s", "kg-mm-ms")
    entry = next(e for k in deck.keywords if k.name == "*PARAMETER"
                 for e in k.entries if e.name == "x_len")
    assert entry.raw == "-310.3454"


def test_a_keyword_kept_as_text_is_named_as_not_converted() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*INITIAL_VELOCITY_GENERATION_START_TIME\n         1       1.0\n*END\n")
    if not deck.unsupported:
        pytest.skip("the reader supports it now: nothing is left as text")
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert not report.complete
    assert any("keeps as text" in s.why for s in report.skipped)


def _transformed_child(root, transformation: str, child_x: float = 1.0):
    """main.k with *DEFINE_TRANSFORMATION 7 (``transformation``: its option lines)
    over part.k, which holds node 1 at (child_x, 0, 0) and node 2 at (0, 2, 0)."""
    from pathlib import Path

    root = Path(root)
    (root / "part.k").write_text(
        "*KEYWORD\n*NODE\n"
        f"       1{child_x:16.4f}             0.0             0.0\n"
        "       2             0.0             2.0             0.0\n*END\n")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*DEFINE_TRANSFORMATION\n         7\n" + transformation
        + "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n")
    return master


@pytest.mark.parametrize("transformation", [
    "    TRANSL      10.0       0.0       0.0\n",
    # axis form: about z through (1, 1, 0), 90 degrees -- the point converts, the
    # direction and the angle do not
    "    ROTATE       0.0       0.0       1.0       1.0       1.0       0.0      90.0\n",
    # the POINT form of ROTATE: POINT 1 / 2 define the axis, A3 the angle
    "     POINT         1       1.0       1.0       0.0\n"
    "     POINT         2       1.0       1.0       1.0\n"
    "    ROTATE         1         2      90.0\n",
    "    SCALE        2.0       2.0       2.0\n    TRANSL       0.5       0.0       0.0\n",
    "    MIRROR       3.0       0.0       0.0       4.0       0.0       0.0\n",
], ids=["transl", "rotate-axis", "rotate-points", "scale-transl", "mirror"])
def test_a_transformed_include_converts_and_writes_back_on_its_own(
        tmp_path, transformation) -> None:
    """The model in the new units, the *DEFINE_TRANSFORMATION with it, and each
    file on its own in its own frame: the child written alone holds its own
    coordinates in mm, the master re-read is the converted model. A node added
    after the conversion goes the same way."""
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read(_transformed_child(tmp_path, transformation))
    before = {n: deck.graph.node_coordinates(n) * 1000.0 for n in (1, 2)}
    report = convert_deck(deck, "kg-m-s", "kg-mm-ms")
    assert not any("DEFINE_TRANSFORMATION" in str(s) for s in report.skipped)
    assert not report.conflicts, report.conflicts
    for n in (1, 2):
        assert np.allclose(deck.graph.node_coordinates(n), before[n])
    deck.add_nodes({3: [2500.0, 0.0, 0.0]})               # mm, the model's frame
    out = tmp_path / "out"
    deck.write_structured(out)
    back = DynaParser.read(out / "main.k")
    for n in (1, 2):
        assert np.allclose(back.graph.node_coordinates(n), before[n])
    assert np.allclose(back.graph.node_coordinates(3), [2500.0, 0.0, 0.0])
    # the child on its own: its own coordinates, in mm
    deck.write_include("part.k", tmp_path / "alone.k")
    alone = DynaParser.read(tmp_path / "alone.k")
    assert np.allclose(alone.graph.node_coordinates(1), [1000.0, 0.0, 0.0])
    assert np.allclose(alone.graph.node_coordinates(2), [0.0, 2000.0, 0.0])


def test_the_transform_operands_that_are_no_lengths_stay(tmp_path) -> None:
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read(_transformed_child(
        tmp_path, "    SCALE        2.0       2.0       2.0\n"
                  "    ROTATE       0.0       0.0       1.0       1.0       1.0"
                  "       0.0      90.0\n"
                  "    TRANSL      10.0       0.0       0.0\n"))
    convert_deck(deck, "kg-m-s", "kg-mm-ms")
    scale, rotate, transl = deck.filter("*DEFINE_TRANSFORMATION")[0].transforms
    assert scale.operands[:3] == [2.0, 2.0, 2.0]
    assert rotate.operands[:7] == [0.0, 0.0, 1.0, 1000.0, 1000.0, 0.0, 90.0]
    assert transl.operands[:3] == [10000.0, 0.0, 0.0]


def test_a_transformation_a_unit_transformed_include_uses_is_left_and_said(tmp_path) -> None:
    """With FCTLEN on the include, LS-DYNA scales the file on the way in; in which
    units the TRANSL then applies is not settled here: left, and a conflict."""
    from HBMToolbox.Tools.units import convert_deck

    master = _transformed_child(tmp_path, "    TRANSL      10.0       0.0       0.0\n")
    text = master.read_text().replace(
        "\n       0.0       0.0       0.0\n         7\n",
        "\n       1.0       1.0    1000.0\n         7\n")
    master.write_text(text)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deck = DynaParser.read(master)
    report = convert_deck(deck, "kg-m-s", "kg-mm-ms")
    assert deck.filter("*DEFINE_TRANSFORMATION")[0].transforms[0].operands[0] == 10.0
    assert any("unit-transformed" in c for c in report.conflicts)


def test_a_parameter_operand_of_a_transformation_converts_as_a_length(tmp_path) -> None:
    from HBMToolbox.Tools.units import convert_deck

    master = _transformed_child(tmp_path, "    TRANSL    &shift       0.0       0.0\n")
    master.write_text(master.read_text().replace(
        "*KEYWORD\n", "*KEYWORD\n*PARAMETER\nRshift         10.0\n", 1))
    deck = DynaParser.read(master)
    report = convert_deck(deck, "kg-m-s", "kg-mm-ms")
    assert not report.conflicts, report.conflicts
    assert deck.parameters.resolve_ref(
        deck.filter("*DEFINE_TRANSFORMATION")[0].transforms[0].operands[0]) == 10000.0
    out = tmp_path / "out"
    deck.write_structured(out)
    assert np.allclose(DynaParser.read(out / "main.k").graph.node_coordinates(1),
                       [11000.0, 0.0, 0.0])

