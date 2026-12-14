"""*CONTROL_ implicit, thermal and explicit-thermal keywords (control_implicit.py)."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords import control_implicit as ci


def _c(*values, width: int = 10) -> str:
    """A card of right aligned columns; None is a blank column."""
    return "".join(" " * width if v is None else f"{v:>{width}}" for v in values)


def _kw(deck, name):
    return next(k for k in deck.keywords if k.name.upper() == name)


#: (keyword line, class, cards): every card has a value, so none is optional-dropped.
CASES = [
    ("*CONTROL_EXPLICIT_THERMAL_ALE_COUPLING", ci.ControlExplicitThermalAleCoupling,
     [_c(4, 5)]),
    ("*CONTROL_EXPLICIT_THERMAL_BOUNDARY", ci.ControlExplicitThermalBoundary, [_c(3, 7)]),
    ("*CONTROL_EXPLICIT_THERMAL_CONTACT", ci.ControlExplicitThermalContact, [_c(4, 10)]),
    ("*CONTROL_EXPLICIT_THERMAL_INITIAL", ci.ControlExplicitThermalInitial,
     [_c(4, 2, 300.0)]),
    ("*CONTROL_EXPLICIT_THERMAL_OUTPUT", ci.ControlExplicitThermalOutput,
     [_c(0.1, 0, 6, 2)]),
    ("*CONTROL_EXPLICIT_THERMAL_PROPERTIES", ci.ControlExplicitThermalProperties,
     [_c(4, 450.0, 0, 11, 12, 1), _c(50.0, 0.0, 0.0, 0, 0, 0),
      _c(0.0, 50.0, 0.0, 0, 0, 0), _c(0.0, 0.0, 50.0, 0, 0, 0)]),
    ("*CONTROL_EXPLICIT_THERMAL_SOLVER", ci.ControlExplicitThermalSolver, [_c(4, 0.9)]),
    ("*CONTROL_FREQUENCY_DOMAIN", ci.ControlFrequencyDomain, [_c(1, 1.0e6, 1)]),
    ("*CONTROL_IMPLICIT_AUTO", ci.ControlImplicitAuto,
     [_c(3, 11, 5, 0.001, 0.1, 0.5, 0, 0),
      _c(0.1, 0.2, 0.3, 0.4, 1.0, 2.0, 3.0, 4.0)]),
    ("*CONTROL_IMPLICIT_AUTO_DYN", ci.ControlImplicitAuto, [_c(1, 11, 5, 0.001)]),
    ("*CONTROL_IMPLICIT_AUTO_SPR", ci.ControlImplicitAuto, [_c(1, 11, 5, 0.001)]),
    ("*CONTROL_IMPLICIT_BUCKLE", ci.ControlImplicitBuckle, [_c(5, 1)]),
    ("*CONTROL_IMPLICIT_CONSISTENT_MASS", ci.ControlImplicitConsistentMass, [_c(1)]),
    ("*CONTROL_IMPLICIT_DYNAMICS", ci.ControlImplicitDynamics,
     [_c(1, 0.5, 0.25, 0.0, 1.0e28, 1.0e28, 0, -2.0), _c(7, 90.0), _c(8, 45.0)]),
    ("*CONTROL_IMPLICIT_DYNAMICS_SPR", ci.ControlImplicitDynamics, [_c(1, 0.5, 0.25)]),
    ("*CONTROL_IMPLICIT_EIGENVALUE", ci.ControlImplicitEigenvalue,
     [_c(10, 0.0, 0, None, 0, None, 2, 0.0), _c(0, 0, 0, 0, 1, 1, 0.001),
      _c(None, None, 5, None, None, None, None, 0.5), _c(1.0, 2.0)]),
    ("*CONTROL_IMPLICIT_FORMING", ci.ControlImplicitForming,
     [_c(2, 5, 10, 0.0, 1.0e20, 0.1, 0.01)]),
    ("*CONTROL_IMPLICIT_FORMING_DYN", ci.ControlImplicitForming, [_c(1)]),
    ("*CONTROL_IMPLICIT_GENERAL", ci.ControlImplicitGeneral,
     [_c(1, 0.01, 2, 1, 2, 0, 0, 1)]),
    ("*CONTROL_IMPLICIT_GENERAL_SPR", ci.ControlImplicitGeneral, [_c(1, 0.01)]),
    ("*CONTROL_IMPLICIT_INERTIA_RELIEF", ci.ControlImplicitInertiaRelief,
     [_c(1, 0.1, 0, 100), _c(1, 2, 3, 4, 5, 6, 7, 8), _c(9, 10)]),
    ("*CONTROL_IMPLICIT_JOINTS", ci.ControlImplicitJoints, [_c(1, 2, 1)]),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC", ci.ControlImplicitModalDynamic,
     [_c(4, 0.02, 0, 0.1, 1, 7), "modes/eigen file.bin", "constraint_modes.bin",
      "residual_vectors.bin"]),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING", ci.ControlImplicitModalDynamicDamping,
     [_c(0.05)]),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_SPECIFIC", ci.ControlImplicitModalDynamicDamping,
     [_c(1, 0.01, 2, 0.02, 3, 0.03, 4, 0.04), _c(5, 0.05)]),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_FREQUENCY_RANGE",
     ci.ControlImplicitModalDynamicDamping,
     [_c(10.0, 0.01, 20.0, 0.02, 30.0, 0.03, 40.0, 0.04)]),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE_LIST", ci.ControlImplicitModalDynamicMode,
     [_c(1, 2, 3, 4, 5, 6, 7, 8), _c(9, 10)]),
    ("*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE_GENERATE", ci.ControlImplicitModalDynamicMode,
     [_c(1, 5, 10, 20, 30, 40, 50, 60)]),
    ("*CONTROL_IMPLICIT_MODES", ci.ControlImplicitModes,
     [_c(3, 4, 20, 0), _c(1, 0, 1)]),
    ("*CONTROL_IMPLICIT_MODES", ci.ControlImplicitModes,
     [_c(3, 4, 20, 0, "mass.dat", None, "stiff.dat"), "model/superelement.dat"]),
    ("*CONTROL_IMPLICIT_MODES_BINARY", ci.ControlImplicitModes,
     [_c(3, 4, 20, 0, "m.bin", "d.bin", "s.bin", "i.bin"),
      "/a long/path with spaces/superelement.bin", _c(1, 1, 1)]),
    ("*CONTROL_IMPLICIT_ORDERING", ci.ControlImplicitOrdering, [_c(2, 1, 1)]),
    ("*CONTROL_IMPLICIT_RESIDUAL_VECTOR", ci.ControlImplicitResidualVector,
     [_c(1, 10, 1), "dir name/eigen vectors.dat"]),
    ("*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS", ci.ControlImplicitRotationalDynamics,
     [_c(3, 1, 100.0, 5, 2, 0, 0.0, 3), _c(10.0, 20.0, 0.0, 0.0)]),
    ("*CONTROL_IMPLICIT_SOLUTION", ci.ControlImplicitSolution,
     [_c(12, 11, 15, 0.001, 0.01, 1.0e20, 0.9, 1.0e-10),
      _c(2, 1, 1, 0, 2, 0, 1), _c(0, 0, 0.0, 1, 2, 0.0, 0.0, 0.0), _c(4, 2, 0.0, 0.0, 0.0)]),
    ("*CONTROL_IMPLICIT_SOLUTION_DYN", ci.ControlImplicitSolution, [_c(12)]),
    ("*CONTROL_IMPLICIT_SOLVER", ci.ControlImplicitSolver,
     [_c(7, 0, 2, 0, 4, 1.0, 1, 1.0e-8), _c(2, 0, 1, 1.0e-12, 1.0e-8, None, 240.0, 0.0),
      _c(0, 0.85, 4.0, 1, 1, None, 1, 0.5)]),
    ("*CONTROL_IMPLICIT_SSD_DIRECT", ci.ControlImplicitSsdDirect,
     [_c(1, 10.0, 100.0, 20, 0.0, 1, 3)]),
    ("*CONTROL_IMPLICIT_STABILIZATION", ci.ControlImplicitStabilization,
     [_c(1, 1.0e-4, 0.0, 1.0)]),
    ("*CONTROL_IMPLICIT_STATIC_CONDENSATION", ci.ControlImplicitStaticCondensation,
     [_c(1, 4, 5, "m.dat", "k.dat"), "se model/condensed.dat"]),
    ("*CONTROL_IMPLICIT_STATIC_CONDENSATION_BINARY", ci.ControlImplicitStaticCondensation,
     [_c(1, 4, 5)]),
    ("*CONTROL_IMPLICIT_TERMINATION", ci.ControlImplicitTermination,
     [_c(0.0, 0.0, 1.0e-6, 0.0, 0.0, 3, 0.0)]),
    ("*CONTROL_THERMAL_EIGENVALUE", ci.ControlThermalEigenvalue, [_c(5)]),
    ("*CONTROL_THERMAL_FORMING", ci.ControlThermalForming,
     [_c(0.01, 1, 1.0, 1, 0, 3, 1.0), _c(0.02, 0.5, 1000.0, 0.0, 1.0e20, 0.5, 0, 0),
      _c(11, 12, 4, 13, 14, 15, 16, 17)]),
    ("*CONTROL_THERMAL_NONLINEAR", ci.ControlThermalNonlinear,
     [_c(10, 1.0e-4, 0.5, 0, 0.0, 0, 100.0)]),
    ("*CONTROL_THERMAL_SOLVER", ci.ControlThermalSolver,
     [_c(1, 0, 11, None, 8, 1.0, 1.0, 5.67e-8),
      _c(0, 500, 1.0e-10, 1.0e-6, 1.0, None, None, 2.0),
      _c(0, 0.0, 1, None, 4)]),
    ("*CONTROL_THERMAL_TIMESTEP", ci.ControlThermalTimestep,
     [_c(1, 1.0, 0.01, 0.001, 1.0, 1.0, 0.5, 9)]),
    # -- value-dependent forms ------------------------------------------------
    ("*CONTROL_IMPLICIT_AUTO", ci.ControlImplicitAuto, [_c(1, 11, 5, 0.001, 0.1)]),
    ("*CONTROL_IMPLICIT_DYNAMICS", ci.ControlImplicitDynamics,
     [_c(1, 0.5, 0.25, 0.0, 1.0e28, 1.0e28, 0, 0.5)]),
    ("*CONTROL_IMPLICIT_EIGENVALUE", ci.ControlImplicitEigenvalue,       # blank EIGMTH: 3a
     [_c(10), _c(0, 0, 0, 0, 1, 1, 0.001), _c(None, None, 7, None, None, None, None, -1.0),
      _c(0.002, 1)]),
    ("*CONTROL_IMPLICIT_EIGENVALUE", ci.ControlImplicitEigenvalue,       # 3b, MCMS
     [_c(1000, 0.0, 0, None, 1, 500.0, 101, 0.0), _c(0, 0, 0, 0, 0, 0, 0.001),
      _c(100, 5000, 12, 1500, 4.0, None, None, 20.0), _c(0.001, 1)]),
    ("*CONTROL_IMPLICIT_EIGENVALUE", ci.ControlImplicitEigenvalue,       # 3c, LOBPCG
     [_c(20, 0.0, 0, None, 0, None, 102, 0.0), _c(0),
      _c(150, 90, 8, None, 1.0e-12, 1.0e-5, None, 5.0)]),
    ("*CONTROL_IMPLICIT_EIGENVALUE", ci.ControlImplicitEigenvalue,       # 3d, Fast Lanczos
     [_c(2000, 0.0, 0, None, 0, None, 103, 0.0), _c(0),
      _c(40, 40, 0, None, 1.0e6, 0.8, None, 0.0), _c(0.001, 0)]),
    ("*CONTROL_IMPLICIT_EIGENVALUE", ci.ControlImplicitEigenvalue,       # 3e, sectoral
     [_c(5, 0.0, 0, None, 0, None, 111, 0.0), _c(0), _c(11, 0, 12, 8, 3, 6)]),
    ("*CONTROL_IMPLICIT_SOLUTION", ci.ControlImplicitSolution,           # card 2.1 (DNORM < 0)
     [_c(12, 11, 15, 0.001, 0.01, 1.0e20, 0.9, 1.0e-10),
      _c(-2, 1, 1, 2, -5.0, 0, 0), _c(1.0e-3, 2.0e-3, 3.0e-3, None, 10.0, 11.0, 12.0, 13.0),
      _c(1001, 3, 0.5, 3, 1, 0.1, 0.2, 0.3), _c(5, 4, 0.5, 2.0, 0.7, 0.4, 20)]),
    ("*CONTROL_THERMAL_SOLVER", ci.ControlThermalSolver,                 # card 2b (SOLVER 17)
     [_c(1, 0, 17, None, 8, 1.0, 1.0, 5.67e-8), _c(1, 50, 1.0e-10, 1.0e-6, 80),
      _c(0, 0.0, 1, None, 4)]),
    ("*CONTROL_THERMAL_FORMING", ci.ControlThermalForming, [_c(0.01, 1)]),
]


def _deck_text(line, cards) -> str:
    return "*KEYWORD\n" + line + "\n" + "\n".join(cards) + "\n*END\n"


@pytest.mark.parametrize(("line", "cls", "cards"), CASES, ids=[c[0] for c in CASES])
def test_parses_and_round_trips_exactly(line, cls, cards) -> None:
    deck = DynaParser.read_string(_deck_text(line, cards))
    assert deck.unsupported_names == []
    kw = _kw(deck, line)
    assert type(kw) is cls
    assert kw.write() == [line, *(c.rstrip() for c in cards)]
    assert deck.write_string().splitlines()[1:-1] == [line, *(c.rstrip() for c in cards)]


def test_every_keyword_of_the_group_is_covered() -> None:
    wanted = {
        "EXPLICIT_THERMAL_ALE_COUPLING", "EXPLICIT_THERMAL_BOUNDARY",
        "EXPLICIT_THERMAL_CONTACT", "EXPLICIT_THERMAL_INITIAL", "EXPLICIT_THERMAL_OUTPUT",
        "EXPLICIT_THERMAL_PROPERTIES", "EXPLICIT_THERMAL_SOLVER", "FREQUENCY_DOMAIN",
        "IMPLICIT_AUTO", "IMPLICIT_BUCKLE", "IMPLICIT_CONSISTENT_MASS", "IMPLICIT_DYNAMICS",
        "IMPLICIT_EIGENVALUE", "IMPLICIT_FORMING", "IMPLICIT_GENERAL",
        "IMPLICIT_INERTIA_RELIEF", "IMPLICIT_JOINTS", "IMPLICIT_MODAL_DYNAMIC",
        "IMPLICIT_MODAL_DYNAMIC_DAMPING", "IMPLICIT_MODAL_DYNAMIC_MODE", "IMPLICIT_MODES",
        "IMPLICIT_ORDERING", "IMPLICIT_RESIDUAL_VECTOR", "IMPLICIT_ROTATIONAL_DYNAMICS",
        "IMPLICIT_SOLUTION", "IMPLICIT_SOLVER", "IMPLICIT_SSD_DIRECT",
        "IMPLICIT_STABILIZATION", "IMPLICIT_STATIC_CONDENSATION", "IMPLICIT_TERMINATION",
        "THERMAL_EIGENVALUE", "THERMAL_FORMING", "THERMAL_NONLINEAR", "THERMAL_SOLVER",
        "THERMAL_TIMESTEP",
    }
    from HBMToolbox.DynaParser.core.registry import registered_classes

    have = {c.keyword[len("*CONTROL_"):] for c in registered_classes().values()
            if c.__module__ == ci.__name__}
    assert have == wanted


def test_named_fields_read_their_columns() -> None:
    deck = DynaParser.read_string("".join([
        "*KEYWORD\n*CONTROL_IMPLICIT_SOLVER\n",
        _c(7, 0, 2, 0, 4, 1.0, 1, 1.0e-8) + "\n",
        _c(2, 0, 1, 1.0e-12, 1.0e-8, None, 240.0, 0.5) + "\n",
        _c(0, 0.85, 4.0, 1, 1, None, 3, 0.25) + "\n*END\n"]))
    v = _kw(deck, "*CONTROL_IMPLICIT_SOLVER").values
    assert (v["lsolvr"], v["negev"], v["autotol"]) == (7, 2, 1.0e-8)
    assert (v["lcpack"], v["rparm4"], v["rparm5"]) == (2, 240.0, 0.5)
    assert (v["isingle"], v["iblropt"], v["ispd"], v["memlvl"]) == (1, 1, 3, 0.25)
    thermal = DynaParser.read_string("".join([
        "*KEYWORD\n*CONTROL_THERMAL_SOLVER\n", _c(1, 0, 11, None, 8, 1.0, 1.0, 5.67e-8), "\n",
        _c(0, 500, 1.0e-10, 1.0e-6, 1.0, None, None, 2.0), "\n",
        _c(0, 0.0, 1, None, 4), "\n*END\n"]))
    tv = _kw(thermal, "*CONTROL_THERMAL_SOLVER").values
    assert (tv["gpt"], tv["eqheat"], tv["sbc"]) == (8, 1.0, 5.67e-8)
    assert (tv["maxitr"], tv["tsf"], tv["ncycl"]) == (500, 2.0, 4)


def test_setting_a_field_changes_that_column_only() -> None:
    deck = DynaParser.read_string(_deck_text("*CONTROL_IMPLICIT_GENERAL",
                                             [_c(1, 0.01, 2, 1, 2, 0, 0, 1)]))
    kw = _kw(deck, "*CONTROL_IMPLICIT_GENERAL")
    kw.dt0 = 0.05
    assert kw.write()[1] == _c(1, 0.05, 2, 1, 2, 0, 0, 1)
    assert kw.imflag == 1


def test_options_choose_the_cards() -> None:
    plain = DynaParser.read_string("*KEYWORD\n*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING\n"
                                   + _c(0.05) + "\n*END\n")
    spec = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_SPECIFIC\n"
        + _c(3, 0.01, 4, 0.02) + "\n*END\n")
    freq = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_FREQUENCY_RANGE\n"
        + _c(10.0, 0.01) + "\n*END\n")
    assert _kw(plain, "*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING").values["zeta1"] == 0.05
    sv = _kw(spec, "*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_SPECIFIC").rows[0]
    assert (sv["mid1"], sv["zeta1"], sv["mid2"], sv["zeta2"]) == (3, 0.01, 4, 0.02)
    fv = _kw(freq, "*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_FREQUENCY_RANGE").rows[0]
    assert (fv["freq1"], fv["zeta1"]) == (10.0, 0.01)
    gen = DynaParser.read_string("*KEYWORD\n*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE_GENERATE\n"
                                 + _c(1, 5, 10, 20) + "\n*END\n")
    mv = _kw(gen, "*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE_GENERATE").rows[0]
    assert (mv["m1end"], mv["m2beg"]) == (5, 10)
    assert ci.ControlImplicitAuto.option_suffixes() == ["_DYN", "_SPR"]
    assert ci.ControlImplicitModes.option_suffixes() == ["_BINARY"]
    cards = ci.ControlImplicitModalDynamicDamping.row_cards(
        {}, "*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING_SPECIFIC")
    assert [f.name for f in cards[0].fields][:2] == ["mid1", "zeta1"]


def test_file_name_cards_keep_their_text() -> None:
    name = "  /run 1/with spaces/eigenmodes.bin"
    deck = DynaParser.read_string(_deck_text("*CONTROL_IMPLICIT_MODAL_DYNAMIC",
                                             [_c(2, 0.0), name]))
    kw = _kw(deck, "*CONTROL_IMPLICIT_MODAL_DYNAMIC")
    assert kw.filename == name.strip()            # the value; the line is written as read
    assert kw.write() == ["*CONTROL_IMPLICIT_MODAL_DYNAMIC", _c(2, 0.0).rstrip(), name]
    # card 1.1 of *CONTROL_IMPLICIT_MODES is a file name only when a name is given
    no_name = DynaParser.read_string(_deck_text("*CONTROL_IMPLICIT_MODES",
                                                [_c(3, 4, 20, 0), _c(1, 0, 1)]))
    assert _kw(no_name, "*CONTROL_IMPLICIT_MODES").write()[2] == _c(1, 0, 1).rstrip()


def test_trailing_lists_keep_zero_cards() -> None:
    cards = [_c(1, 0.1, 0, 100), _c(1, 2, 3), _c(0, 0, 0)]
    deck = DynaParser.read_string(_deck_text("*CONTROL_IMPLICIT_INERTIA_RELIEF", cards))
    assert _kw(deck, "*CONTROL_IMPLICIT_INERTIA_RELIEF").write()[1:] == [
        c.rstrip() for c in cards]


def test_optional_cards_follow_the_control_write_rule() -> None:
    deck = DynaParser.read_string(_deck_text("*CONTROL_IMPLICIT_SOLUTION",
                                             [_c(12, 11), _c(2, 1), _c(0, 0, 0.0)]))
    # the two all-zero optional cards past card 2 are not written
    assert _kw(deck, "*CONTROL_IMPLICIT_SOLUTION").write() == [
        "*CONTROL_IMPLICIT_SOLUTION", _c(12, 11).rstrip(), _c(2, 1).rstrip()]


# -- id references -----------------------------------------------------------------
def _curve(i: int) -> str:
    return f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"


def _missing(text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(text).validate()
    return sorted({d.missing_id for d in report.dangling if d.kind == kind})


def test_curve_references_are_found_and_renumbered() -> None:
    text = ("*KEYWORD\n" + _curve(7)
            + "*CONTROL_IMPLICIT_GENERAL\n" + _c(-7) + "\n"
            + "*CONTROL_IMPLICIT_DYNAMICS\n" + _c(-7) + "\n"
            + "*CONTROL_IMPLICIT_AUTO\n" + _c(-7, 11, 5, 0.1, -7) + "\n"
            + "*CONTROL_THERMAL_TIMESTEP\n" + _c(1, 1.0, 0.01, -7, -7, -7, 0.5, 7) + "\n"
            + "*CONTROL_IMPLICIT_SSD_DIRECT\n" + _c(1, 1.0, 10.0, 5, 0.0, -7) + "\n*END\n")
    deck = DynaParser.read_string(text)
    deck.renumber_references("curve", 7, 70)
    assert _kw(deck, "*CONTROL_IMPLICIT_GENERAL").imflag == -70
    assert _kw(deck, "*CONTROL_IMPLICIT_DYNAMICS").imass == -70
    auto = _kw(deck, "*CONTROL_IMPLICIT_AUTO")
    assert (auto.iauto, auto.dtmax) == (-70, -70)
    thermal = _kw(deck, "*CONTROL_THERMAL_TIMESTEP")
    assert (thermal.tmin, thermal.tmax, thermal.dtemp, thermal.lcts) == (-70, -70, -70, 70)
    assert _kw(deck, "*CONTROL_IMPLICIT_SSD_DIRECT").fspace == -70
    assert _missing(text.replace(_curve(7), ""), "curve") == [7]
    assert _missing(text, "curve") == []


def test_positive_values_of_curve_fields_are_not_references() -> None:
    text = ("*KEYWORD\n*CONTROL_IMPLICIT_GENERAL\n" + _c(1, 0.1) + "\n"
            + "*CONTROL_IMPLICIT_AUTO\n" + _c(1, 11, 5, 0.1, 0.5) + "\n*END\n")
    assert _missing(text, "curve") == []


def test_set_part_vector_references_are_found_and_renumbered() -> None:
    text = ("*KEYWORD\n"
            "*SET_PART_LIST\n" + _c(4) + "\n" + _c(1) + "\n"
            "*SET_NODE_LIST\n" + _c(9) + "\n" + _c(1) + "\n"
            "*SET_SEGMENT\n" + _c(3) + "\n" + _c(1, 2, 3, 4) + "\n"
            "*PART\nx\n" + _c(1, 1, 1) + "\n"
            + _curve(5)
            + "*DEFINE_VECTOR\n" + _c(6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0) + "\n"
            + "*CONTROL_EXPLICIT_THERMAL_SOLVER\n" + _c(4, 0.9) + "\n"
            + "*CONTROL_EXPLICIT_THERMAL_CONTACT\n" + _c(4, 5) + "\n"
            + "*CONTROL_EXPLICIT_THERMAL_BOUNDARY\n" + _c(3, 5) + "\n"
            + "*CONTROL_IMPLICIT_MODES\n" + _c(9, 9, 10) + "\n"
            + "*CONTROL_IMPLICIT_STATIC_CONDENSATION\n" + _c(1, 9, 4) + "\n"
            + "*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS\n" + _c(4, 1, 100.0, 6) + "\n"
            + "*CONTROL_EXPLICIT_THERMAL_PROPERTIES\n" + _c(4, 450.0, 0, 6, 6) + "\n"
            + _c(1.0) + "\n" + _c(1.0) + "\n" + _c(1.0) + "\n*END\n")
    assert _missing(text, "part_set") == []
    assert _missing(text, "node_set") == []
    assert _missing(text, "segment_set") == []
    assert _missing(text, "vector") == []
    assert _missing(text.replace("SET_PART_LIST\n" + _c(4), "SET_PART_LIST\n" + _c(8)),
                    "part_set") == [4]
    deck = DynaParser.read_string(text)
    deck.renumber_references("part_set", 4, 40)
    deck.renumber_references("node_set", 9, 90)
    deck.renumber_references("segment_set", 3, 30)
    deck.renumber_references("vector", 6, 60)
    deck.renumber_references("curve", 5, 50)
    assert _kw(deck, "*CONTROL_EXPLICIT_THERMAL_SOLVER").rows[0]["partset"] == 40
    assert _kw(deck, "*CONTROL_EXPLICIT_THERMAL_CONTACT").rows[0]["partset"] == 40
    boundary = _kw(deck, "*CONTROL_EXPLICIT_THERMAL_BOUNDARY").rows[0]
    assert (boundary["segset"], boundary["lcid"]) == (30, 50)
    modes = _kw(deck, "*CONTROL_IMPLICIT_MODES")
    assert (modes.nsidc, modes.nsida) == (90, 90)
    condensation = _kw(deck, "*CONTROL_IMPLICIT_STATIC_CONDENSATION")
    assert (condensation.sc_nsid, condensation.sc_psid) == (90, 40)
    rotation = _kw(deck, "*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS")
    assert rotation.vid == 60
    props = _kw(deck, "*CONTROL_EXPLICIT_THERMAL_PROPERTIES").rows[0]
    assert (props["partset"], props["vecid1"], props["vecid2"]) == (40, 60, 60)


def test_rotational_dynamics_set_follows_stype() -> None:
    text = ("*KEYWORD\n*PART\nx\n" + _c(7, 1, 1) + "\n"
            "*DEFINE_VECTOR\n" + _c(6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0) + "\n"
            "*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS\n" + _c(7, 0, 5.0, 6) + "\n*END\n")
    assert _missing(text, "part") == []
    assert _missing(text.replace("*PART\nx\n" + _c(7, 1, 1), "*PART\nx\n" + _c(8, 1, 1)),
                    "part") == [7]
    assert _missing(text.replace(_c(7, 0, 5.0, 6), _c(7, 1, 5.0, 6)), "part_set") == [7]


def test_thermal_initial_and_output_choose_by_type() -> None:
    sets = ("*SET_SOLID_LIST\n" + _c(2) + "\n" + _c(1) + "\n"
            "*SET_SHELL_LIST\n" + _c(3) + "\n" + _c(1) + "\n")
    base = "*KEYWORD\n" + sets
    assert _missing(base + "*CONTROL_EXPLICIT_THERMAL_INITIAL\n" + _c(2, 1, 300.0)
                    + "\n*END\n", "solid_set") == []
    assert _missing(base + "*CONTROL_EXPLICIT_THERMAL_INITIAL\n" + _c(9, 1, 300.0)
                    + "\n*END\n", "solid_set") == [9]
    assert _missing(base + "*CONTROL_EXPLICIT_THERMAL_INITIAL\n" + _c(3, 2, 300.0)
                    + "\n*END\n", "shell_set") == []
    assert _missing(base + "*CONTROL_EXPLICIT_THERMAL_OUTPUT\n" + _c(0.1, 0, 8, 2)
                    + "\n*END\n", "shell_set") == [8]
    # a curve ID in DTOUT only with DTOUTYP = 1
    assert _missing(base + "*CONTROL_EXPLICIT_THERMAL_OUTPUT\n" + _c(5, 1, 0, 0)
                    + "\n*END\n", "curve") == [5]
    assert _missing(base + "*CONTROL_EXPLICIT_THERMAL_OUTPUT\n" + _c(5.0, 0, 0, 0)
                    + "\n*END\n", "curve") == []


def test_thermal_forming_contact_curves() -> None:
    text = ("*KEYWORD\n" + _curve(11) + _curve(12) + _curve(13)
            + "*CONTROL_THERMAL_FORMING\n" + _c(0.01, 1, 1.0, 1, 0, 3, 1.0) + "\n"
            + _c(0.02, 0.5, 1000.0, 0.0, 1.0e20, 0.5, 0, 0) + "\n"
            + _c(11, 12, 3, 13) + "\n*END\n")
    assert _missing(text, "curve") == []
    assert _missing(text.replace(_curve(12), ""), "curve") == [12]


def test_group_is_not_model_wide_where_it_names_model_content() -> None:
    from HBMToolbox.DynaParser.model import merge

    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_IMPLICIT_TERMINATION\n" + _c(0.0, 0.0, 1.0e-6) + "\n"
        "*CONTROL_EXPLICIT_THERMAL_SOLVER\n" + _c(4, 0.9) + "\n"
        "*CONTROL_IMPLICIT_GENERAL\n" + _c(-7) + "\n*END\n")
    assert merge.is_model_wide(_kw(deck, "*CONTROL_IMPLICIT_TERMINATION"))
    assert merge.is_model_wide(_kw(deck, "*CONTROL_IMPLICIT_GENERAL"))
    assert not merge.is_model_wide(_kw(deck, "*CONTROL_EXPLICIT_THERMAL_SOLVER"))


# -- every card of every form has names ----------------------------------------------
@pytest.mark.parametrize(("line", "cls", "cards"), CASES, ids=[c[0] for c in CASES])
def test_no_card_is_left_unnamed(line, cls, cards) -> None:
    from HBMToolbox.DynaParser.keywords.control_protocol import check_declaration, unnamed_cards

    kw = _kw(DynaParser.read_string(_deck_text(line, cards)), line)
    assert unnamed_cards(kw) == []
    assert check_declaration(cls) == []


def _values(line, cards) -> dict:
    return dict(_kw(DynaParser.read_string(_deck_text(line, cards)), line).values.items())


def test_the_auto_mid_step_card_follows_iauto() -> None:
    three = _values("*CONTROL_IMPLICIT_AUTO", [_c(3, 11, 5), _c(0.1, 0.2, 0.3, 0.4, 1, 2, 3, 4)])
    assert (three["hcmin"], three["hmmax"], three["hrrmax"]) == (0.1, 0.4, 4)
    one = DynaParser.read_string(_deck_text("*CONTROL_IMPLICIT_AUTO", [_c(1, 11, 5)]))
    kw = _kw(one, "*CONTROL_IMPLICIT_AUTO")
    assert "hcmin" not in kw.values
    kw.iauto = 3                               # re-lays the cards: card 2 appears
    kw.values.update({"hcmin": 0.5})
    assert kw.write()[2] == _c(0.5).rstrip()


def test_eigenvalue_method_cards_by_eigmth() -> None:
    def second(*method_card, eigmth):
        return _values("*CONTROL_IMPLICIT_EIGENVALUE",
                       [_c(5, 0.0, 0, None, 0, None, eigmth), _c(0), *method_card])

    assert second(_c(None, None, 9, None, None, None, None, 4.0), eigmth=6)["iparm3"] == 9
    mcms = second(_c(100, 5000, 12, 1500, 4.0, None, None, 20.0), eigmth=101)
    assert (mcms["iparm2"], mcms["iparm4"], mcms["rparm1"],
            mcms["rparm4"]) == (5000, 1500, 4.0, 20.0)
    lobpcg = second(_c(150, 90, 8, None, 1.0e-12, 1.0e-5, None, 5.0), eigmth=102)
    assert (lobpcg["iparm1"], lobpcg["rparm2"], lobpcg["rparm4"]) == (150, 1.0e-5, 5.0)
    fast = second(_c(40, 41, 0, None, 1.0e6, 0.8, None, 2.0), eigmth=103)
    assert (fast["iparm2"], fast["rparm1"], fast["rparm2"]) == (41, 1.0e6, 0.8)
    sector = second(_c(11, 0, 12, 8, 3, 6), eigmth=111)
    assert [sector[f"iparm{i}"] for i in range(1, 7)] == [11, 0, 12, 8, 3, 6]
    scales = _values("*CONTROL_IMPLICIT_EIGENVALUE",
                     [_c(5, 0.0, 0, None, 0, None, 2), _c(0), _c(), _c(0.002, 1)])
    assert (scales["rotscl"], scales["eigmscl"]) == (0.002, 1)


def test_solution_cards_by_dnorm() -> None:
    cards = [_c(12), _c(-2), _c(1.0e-3, 2.0e-3, 3.0e-3, None, 10.0, 11.0, 12.0, 13.0),
             _c(1001, 3, 0.5, 3, 1, 0.1, 0.2, 0.3), _c(5, 4, 0.5, 2.0, 0.7, 0.4, 20)]
    v = _values("*CONTROL_IMPLICIT_SOLUTION", cards)
    assert (v["dmtol"], v["nttol"], v["rrtol"]) == (1.0e-3, 10.0, 13.0)
    assert (v["arcctl"], v["arcmth"], v["arctim"]) == (1001, 3, 0.3)
    assert (v["lsmtd"], v["srad"], v["kssize"]) == (5, 2.0, 20)
    plain = _values("*CONTROL_IMPLICIT_SOLUTION", [*cards[:2][:1], _c(2), *cards[3:]])
    assert "dmtol" not in plain
    assert (plain["arcctl"], plain["lsmtd"]) == (1001, 5)


def test_thermal_solver_card_two_follows_solver() -> None:
    gmres = _values("*CONTROL_THERMAL_SOLVER", [_c(1, 0, 17), _c(1, 50, 1.0e-9, 1.0e-5, 80)])
    assert (gmres["ninner"], gmres["nouter"], gmres["abstol"]) == (50, 80, 1.0e-9)
    assert "maxitr" not in gmres
    other = _values("*CONTROL_THERMAL_SOLVER", [_c(1, 0, 12), _c(1, 500, 1.0e-9, 1.0e-5, 1.5)])
    assert (other["maxitr"], other["omega"]) == (500, 1.5)
    assert "nouter" not in other


def test_modes_residual_card_and_curve_fields() -> None:
    v = _values("*CONTROL_IMPLICIT_MODES", [_c(3, 4, 20, 0, "m.dat"), "se.dat", _c(1, 1, 1)])
    assert v["se_filename"] == "se.dat"
    assert (v["iresvec"], v["istress"], v["id3mode"]) == (1, 1, 1)
    v = _values("*CONTROL_IMPLICIT_MODES", [_c(3, 4, 20, 0), _c(1, 0, 1)])
    assert (v["iresvec"], v["id3mode"]) == (1, 1)


def test_sectoral_symmetry_and_negative_igs_references() -> None:
    sector = ("*KEYWORD\n*SET_NODE_LIST\n" + _c(11) + "\n" + _c(1) + "\n"
              "*SET_NODE_LIST\n" + _c(12) + "\n" + _c(1) + "\n"
              "*DEFINE_VECTOR\n" + _c(6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0) + "\n"
              "*SET_PART_LIST\n" + _c(7) + "\n" + _c(1) + "\n"
              "*PART\nx\n" + _c(1, 1, 1) + "\n"
              "*CONTROL_IMPLICIT_EIGENVALUE\n" + _c(5, 0.0, 0, None, 0, None, 111) + "\n"
              + _c(0) + "\n" + _c(11, 0, 12, 8, 3, 6) + "\n"
              "*CONTROL_IMPLICIT_GENERAL\n" + _c(1, 0.1, 2, 1, -7) + "\n*END\n")
    assert _missing(sector, "node_set") == []
    assert _missing(sector, "vector") == []
    assert _missing(sector, "part_set") == []
    assert _missing(sector.replace("*SET_PART_LIST\n" + _c(7), "*SET_PART_LIST\n" + _c(8)),
                    "part_set") == [7]
    assert _missing(sector.replace("*SET_NODE_LIST\n" + _c(12), "*SET_NODE_LIST\n" + _c(13)),
                    "node_set") == [12]
    deck = DynaParser.read_string(sector)
    deck.renumber_references("node_set", 11, 110)
    deck.renumber_references("vector", 6, 60)
    deck.renumber_references("part_set", 7, 70)
    eig = _kw(deck, "*CONTROL_IMPLICIT_EIGENVALUE")
    assert (eig.iparm1, eig.iparm3, eig.iparm6) == (110, 12, 60)
    assert _kw(deck, "*CONTROL_IMPLICIT_GENERAL").igs == -70
    # with another method, IPARM1 is a block size, not a node set
    other = sector.replace(_c(5, 0.0, 0, None, 0, None, 111), _c(5, 0.0, 0, None, 0, None, 101))
    gone = other.replace("*SET_NODE_LIST\n" + _c(11) + "\n" + _c(1) + "\n", "")
    assert _missing(gone, "node_set") == []
