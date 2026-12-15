"""Curve and table ids on ``*MAT_*`` cards: declared, remapped and validated.

A material names its curves in columns the manual types F, and many of them
are two fields in one -- a quantity, or, under one sign, the id of a curve
giving it. ``*MAT_MUSCLE``'s ALM is an activation level when positive and the
id of an activation curve when negative. These tests pin which reading each
column gets, that a remap moves the ids and nothing else, and that a missing
curve is reported by ``validate()``.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords import mat as mat_kw
from HBMToolbox.DynaParser.model import ids


def _c10(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _deck(*blocks: str) -> DynaParser.Deck:
    return DynaParser.read_string("*KEYWORD\n" + "".join(blocks) + "*END\n")


def _curve(lcid: int) -> str:
    return (f"*DEFINE_CURVE\n{lcid:>10}\n"
            f"{0.0:>20}{0.0:>20}\n{1.0:>20}{1.0:>20}\n")


def _muscle(alm="-100", sfr="-101.0", svs="1.0", svr="-102", ssp="0.0") -> str:
    return ("*MAT_MUSCLE\n"
            + _c10(1, "1.0e-06", 1.0, 2.0, 0.3, 0.5, 10.0, 0.0)
            + _c10(alm, sfr, svs, svr, ssp))


def _remap(deck, delta=1000):
    return ids.remap_ids(deck.keywords, ids.offset(delta), kinds=[ids.CURVE])


# -- the declarations ---------------------------------------------------------
def test_every_declared_curve_field_is_a_field_of_its_material() -> None:
    """A misspelt name would read as blank on every deck and never be followed."""
    for cls, refs in ids._material_curves(mat_kw).items():
        fields = cls._field_names()
        for ref in refs:
            assert ref.name in fields, f"{cls.__name__} has no field {ref.name!r}"


def test_the_registry_resolves_the_material_curves() -> None:
    deck = _deck(_muscle())
    refs = ids.refs_for(deck.filter("*MAT_MUSCLE")[0])
    assert [r.name for r in refs if isinstance(r, ids.NumberRef)
            and r.kind == ids.CURVE] == [
        "alm", "sfr", "svs", "svr", "ssp"]


# -- *MAT_MUSCLE: the sign decides ----------------------------------------------
def test_a_negative_muscle_column_is_a_curve_and_follows_the_remap() -> None:
    deck = _deck(_muscle())
    muscle = deck.filter("*MAT_MUSCLE")[0]

    report = _remap(deck)
    assert report.complete
    assert report.rewritten[ids.CURVE] == 3
    # the sign stays -- it is what makes LS-DYNA read the column as a curve --
    # and so does the form the deck wrote it in
    assert muscle["alm"] == -1100 and isinstance(muscle["alm"], int)
    assert muscle["sfr"] == -1101.0 and isinstance(muscle["sfr"], float)
    assert muscle["svr"] == -1102
    # a positive value is the quantity, and zero the exponential law
    assert muscle["svs"] == 1.0
    assert muscle["ssp"] == 0.0


def test_a_positive_muscle_constant_is_not_a_curve() -> None:
    """ALM = 3.0 is an activation level, not curve 3 -- even with curve 3 defined."""
    deck = _deck(_muscle(alm="3.0", sfr="1.0", svr="1.0"), _curve(3))
    assert _remap(deck).rewritten[ids.CURVE] == 1          # only the curve itself
    assert deck.filter("*MAT_MUSCLE")[0]["alm"] == 3.0
    assert not deck.graph.dangling_references()


def test_a_missing_muscle_curve_is_reported() -> None:
    deck = _deck(_muscle(alm="-100", sfr="1.0", svr="-102"), _curve(100))
    dangling = deck.graph.dangling_references()
    assert [(d.category, d.referrer, d.kind, d.missing_id) for d in dangling] == [
        ("mat_muscle", 1, "curve", 102)]


def test_a_parameter_in_a_muscle_column_is_resolved_for_validation() -> None:
    deck = _deck("*PARAMETER\n" + f"{'Ralm':<10}{'-100.0':>10}\n",
                 _muscle(alm="&alm", sfr="1.0", svr="1.0"))
    assert [d.missing_id for d in deck.graph.dangling_references()] == [100]
    # and reported by a remap, which cannot rewrite through it
    report = _remap(deck)
    assert not report.complete
    assert "may be an id" in report.skipped[0].why


def test_a_substitution_follows_a_negated_curve_id() -> None:
    deck = _deck(_muscle())
    ids.remap_ids(deck.keywords, ids.substitute({100: 7}), kinds=[ids.CURVE])
    assert deck.filter("*MAT_MUSCLE")[0]["alm"] == -7


def test_the_rewritten_muscle_card_round_trips() -> None:
    deck = _deck(_muscle())
    _remap(deck)
    again = DynaParser.read_string(deck.write_string()).filter("*MAT_MUSCLE")[0]
    assert (again["alm"], again["sfr"], again["svs"], again["svr"]) == (
        -1100, -1101.0, 1.0, -1102)


# -- plain curve columns, written as reals -------------------------------------
def test_an_lcss_written_as_a_real_is_followed() -> None:
    """``*MAT_123`` types LCSS F; ``300.0`` is curve 300, not a number to skip."""
    deck = _deck("*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY\n"
                 + _c10(3, "7.8e-06", 210.0, 0.3, 0.2, 0.0, 0.0, 0.0)
                 + _c10(0.0, 0.0, "300.0", "-301.0", 0.0, 0.0, 0.0, 0.0)
                 + _c10(*[0.0] * 8) + _c10(*[0.0] * 8))
    mat = deck.filter("*MAT_MODIFIED")[0]
    assert _remap(deck).rewritten[ids.CURVE] == 2
    assert (mat["lcss"], mat["lcsr"]) == (1300.0, -1301.0)
    assert {d.missing_id for d in deck.graph.dangling_references()} == {1300, 1301}


def test_a_non_integral_value_in_a_curve_column_is_not_an_id() -> None:
    deck = _deck("*MAT_VISCOELASTIC\n" + _c10(2, "1.0e-06", "-200.5", 1.0, 0.5, 0.1))
    assert _remap(deck).rewritten[ids.CURVE] == 0
    assert not deck.graph.dangling_references()


def test_viscoelastic_moduli_are_curves_of_temperature_when_negative() -> None:
    deck = _deck("*MAT_VISCOELASTIC\n" + _c10(2, "1.0e-06", -200, 1.0, 0.5, 0.1),
                 _curve(200))
    mat = deck.filter("*MAT_VISCOELASTIC")[0]
    _remap(deck, 5)
    assert (mat["bulk"], mat["g0"], mat["gi"], mat["beta"]) == (-205.0, 1.0, 0.5, 0.1)
    assert not deck.graph.dangling_references()


# -- the other sign conventions ---------------------------------------------------
def test_the_moisture_card_reads_a_positive_value_as_the_curve() -> None:
    """*MAT_076_MOISTURE: "GT.0.0: a curve ID, LT.0.0: the negative of a constant"."""
    deck = _deck("*MAT_GENERAL_VISCOELASTIC_MOISTURE\n"
                 + _c10(4, "1.0e-06", 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                 + _c10(0, 0, 0.0, 0.0, 0, 0, 0.0, 0.0)
                 + _c10(0.0, "50.0", "-0.3", "51", 0.0))
    mat = deck.filter("*MAT_GENERAL_VISCOELASTIC")[0]
    _remap(deck)
    assert (mat["alpha"], mat["beta"], mat["gamma"]) == (1050.0, -0.3, 1051)
    assert {d.missing_id for d in deck.graph.dangling_references()} == {1050, 1051}


def _fabric(tsrfac, flc="-40.0", x0=0.0) -> str:
    return ("*MAT_FABRIC\n"
            + _c10(5, "1.0e-09", 1.0, 1.0, "", 0.3, 0.3)
            + _c10(0.1, "", "", 0.0, 0.0, 0.0, 0.0, 0.0)
            + _c10(0, flc, 0.0, "-41.0", 0.0, 0, 0, tsrfac)
            + _c10("", 0.0, 0.0, 0.0, 0.0, 0.0, x0, 0.0)
            + _c10(0.0, 0.0, 0.0, "", "", "", 0.0, 0))


@pytest.mark.parametrize(("tsrfac", "moved"), [
    ("0.5", 0.5),              # a factor between zero and one
    ("-30.0", -1030.0),        # a curve
    ("30.0", 1030.0),          # a curve by the alternate method
])
def test_fabric_tsrfac_is_a_factor_between_zero_and_one(tsrfac, moved) -> None:
    deck = _deck(_fabric(tsrfac))
    _remap(deck)
    assert deck.filter("*MAT_FABRIC")[0]["tsrfac"] == moved


def test_fabric_flc_is_a_porosity_coefficient_under_card_3a() -> None:
    """For 0 < X0 < 1 the column is X2, a coefficient -- negative or not."""
    card_3b = _deck(_fabric("0.5"))
    _remap(card_3b)
    assert card_3b.filter("*MAT_FABRIC")[0]["flc"] == -1040.0

    card_3a = _deck(_fabric("0.5", x0=0.5))
    _remap(card_3a)
    fabric = card_3a.filter("*MAT_FABRIC")[0]
    assert fabric["flc"] == -40.0
    assert fabric["ela"] == -1041.0            # ELA is a curve on every card 3


@pytest.mark.parametrize(("n", "moved"), [(-1, True), (0, False)])
def test_ogden_mu_is_a_curve_of_temperature_only_for_n_minus_one(n, moved) -> None:
    deck = _deck("*MAT_OGDEN_RUBBER\n"
                 + _c10(6, "1.0e-09", 0.49, n, 0, 0.0, 0.0, 0.0)
                 + _c10(60, 61, *[0] * 6)
                 + _c10(62, 63, *[0] * 6))
    mat = deck.filter("*MAT_OGDEN_RUBBER")[0]
    _remap(deck)
    expected = (1060, 1061, 1062) if moved else (60, 61, 62)
    assert (mat["mu1"], mat["mu2"], mat["alpha1"]) == expected


# -- *MAT_SPOTWELD: card 2 is what OPT says it is -----------------------------------
def _spotweld(option="", opt=None, fval=0.0) -> str:
    card3 = "" if not option else _c10(0.0, "" if opt is None else opt, fval,
                                       0.0, 0, 0.0, "", 0.0)
    return (f"*MAT_SPOTWELD{option}\n"
            + _c10(7, "7.8e-09", 210000.0, 0.3, "-70.0", 0.0, 0.0, 0.0)
            + _c10(0.0, "-71.0", "-72.0", "-73.0", 0.0, 0.0, "-74.0", 0)
            + card3)


def _card2(deck):
    weld = deck.filter("*MAT_SPOTWELD")[0]
    return weld["sigy"], weld["nrr"], weld["nrs"], weld["nrt"], weld["mtt"]


def test_spotweld_resultants_are_curves_when_negative() -> None:
    for option, opt in (("", None), ("_DAMAGE-FAILURE", None), ("_DAMAGE-FAILURE", -1)):
        deck = _deck(_spotweld(option, opt))
        _remap(deck)
        assert _card2(deck) == (-1070.0, -1071.0, -1072.0, -1073.0, -1074.0)


def test_spotweld_opt_1_reads_sigax_and_sigtau() -> None:
    deck = _deck(_spotweld("_DAMAGE-FAILURE", 1))
    _remap(deck)
    assert _card2(deck) == (-1070.0, -1071.0, -1072.0, -73.0, -74.0)


def test_spotweld_user_values_are_not_curves() -> None:
    deck = _deck(_spotweld("_DAMAGE-FAILURE", 12))
    _remap(deck)
    assert _card2(deck) == (-1070.0, -71.0, -72.0, -73.0, -74.0)


def test_spotweld_opt_0_fval_is_a_function_id() -> None:
    deck = _deck(_spotweld("_DAMAGE-FAILURE", 0, fval=80), _curve(80))
    _remap(deck)
    assert deck.filter("*MAT_SPOTWELD")[0]["fval"] == 1080
    other = _deck(_spotweld("_DAMAGE-FAILURE", 3, fval=80))
    _remap(other)
    assert other.filter("*MAT_SPOTWELD")[0]["fval"] == 80


# -- the alias ------------------------------------------------------------------------
def test_mat_067_is_the_nonlinear_elastic_discrete_beam_and_066_is_not() -> None:
    """066 is the *linear* discrete beam: stiffnesses where 067 has curve ids."""
    deck = _deck("*MAT_067\n" + _c10(8, 1.0, 90, 0, 0, 0, 0, 0) + _c10(*[0] * 6)
                 + _c10(*[0.0] * 6))
    beam = deck.filter("*MAT_067")[0]
    assert type(beam) is mat_kw.MatNonlinearElasticDiscreteBeam
    _remap(deck)
    assert beam["lcidtr"] == 1090

    text = ("*KEYWORD\n*MAT_066\n" + _c10(8, 1.0, 90.0, 0, 0, 0, 0, 0)
            + _c10(*[0.0] * 6) + "$\n*END\n")
    linear = DynaParser.read_string(text)
    assert not any(isinstance(kw, mat_kw.MaterialKeyword) for kw in linear.keywords)
    assert linear.write_string() == text           # kept verbatim, stiffness and all


# -- ids that are not curves ------------------------------------------------------------
def _rigid(cmo=0, con1=0, spcnid=0, card3=(0,)) -> str:
    return ("*MAT_RIGID\n" + _c10(4, "7.8e-09", 210000.0, 0.3, 0.0, 0.0, 0.0, "")
            + _c10(cmo, con1, 0, spcnid, 0.0, 0.0, 0.0) + _c10(*card3))


def test_rigid_spcnid_is_a_node() -> None:
    deck = _deck(_rigid(cmo=2, spcnid=77))
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.NODE])
    assert deck.filter("*MAT_RIGID")[0]["spcnid"] == 1077


@pytest.mark.parametrize(("cmo", "moved"), [(-1, True), (1, False)])
def test_rigid_con1_is_a_coordinate_system_only_for_local_constraints(cmo, moved) -> None:
    """CMO < 0: CON1 is a coordinate system; CMO > 0: a code (7 = x, y and z)."""
    deck = _deck(_rigid(cmo=cmo, con1=7))
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.COORDINATE])
    assert deck.filter("*MAT_RIGID")[0]["con1"] == (1007 if moved else 7)


@pytest.mark.parametrize(("card3", "moved"), [
    ((12,), True),                                  # LCO alone
    ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), False),        # the a / v vectors
])
def test_rigid_card_3_first_column_is_lco_unless_the_vectors_are_given(card3, moved) -> None:
    deck = _deck(_rigid(card3=card3))
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.COORDINATE])
    assert deck.filter("*MAT_RIGID")[0]["a1"] == (card3[0] + 1000 if moved else card3[0])


def test_fabric_negative_aopt_is_a_coordinate_system() -> None:
    text = _fabric("0.5").replace(_c10(0, "-40.0", 0.0, "-41.0", 0.0, 0, 0, "0.5"),
                                  _c10(-3, "-40.0", 0.0, "-41.0", 0.0, 0, 0, "0.5"))
    deck = _deck(text)
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.COORDINATE])
    assert deck.filter("*MAT_FABRIC")[0]["aopt"] == -1003


# -- *MAT_ADD_*: an extension, not a second definition ------------------------------------
def _erosion(mid: int) -> str:
    return "*MAT_ADD_EROSION\n" + _c10(mid, 0.0, 0.0, 0.0, 0.3) + _c10(*[0.0] * 8)


def test_an_erosion_card_does_not_take_its_material_s_place() -> None:
    """It shares the MID: indexed as a material, the part lost its density."""
    deck = _deck("*MAT_ELASTIC\n" + _c10(5, "1.0e-06", 210.0, 0.3), _erosion(5))
    graph = deck.graph
    assert type(graph.materials[5]) is mat_kw.MatElastic
    assert [type(c) for c in graph.material_extensions[5]] == [mat_kw.MatAddErosion]
    assert not graph.duplicate_ids()
    assert not graph.dangling_references()
    assert set(deck.get_materials("MAT_ADD_EROSION")) == {5}


def test_an_erosion_card_naming_no_material_is_dangling() -> None:
    deck = _deck("*MAT_ELASTIC\n" + _c10(5, "1.0e-06", 210.0, 0.3), _erosion(9))
    assert [(d.category, d.kind, d.missing_id)
            for d in deck.graph.dangling_references()] == [
        ("mat_add_erosion", "material", 9)]


def test_an_erosion_card_references_its_material_and_is_not_a_definition() -> None:
    deck = _deck("*MAT_ELASTIC\n" + _c10(5, "1.0e-06", 210.0, 0.3), _erosion(5))
    erosion = deck.filter("*MAT_ADD_EROSION")[0]
    mid_ref = next(r for r in ids.refs_for(erosion) if r.name == "mid")
    assert mid_ref.role == ids.REFERENCES
    # a merge substitutes references: the extension follows its material
    ids.remap_ids(deck.keywords, ids.substitute({5: 50}), kinds=[ids.MATERIAL],
                  roles=[ids.REFERENCES])
    assert erosion["mid"] == 50
    assert deck.filter("*MAT_ELASTIC")[0]["mid"] == 5


def test_the_erosion_card_s_curves_belong_to_its_material() -> None:
    deck = _deck("*MAT_ELASTIC\n" + _c10(5, "1.0e-06", 210.0, 0.3),
                 "*MAT_ADD_EROSION\n" + _c10(5, 0.0, 0.0, 0.0, 0.3)
                 + _c10(0.0, "-60", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), _curve(60))
    assert [c.lcid for c in deck.graph.curves_of_material(5)] == [60]
