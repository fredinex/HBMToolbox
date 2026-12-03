"""HBMToolbox.Tools.MaterialAudit: curve shape, rate coverage, plausible values."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import MaterialAudit


def _c10(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _deck(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + "".join(blocks) + "*END\n")


def _curve(lcid: int, points, sfa="", offa="", dattyp="") -> str:
    return ("*DEFINE_CURVE\n" + _c10(lcid, 0, sfa, "", offa, "", dattyp)
            + "".join(f"{a:>20}{o:>20}\n" for a, o in points))


def _mat024(ro="7.85e-09", e=210000.0, pr=0.3, lcss=100, lcsr=0) -> str:
    return ("*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + _c10(1, ro, e, pr, 300.0)
            + _c10(0.0, 0.0, lcss, lcsr))


_STRESS_STRAIN = _curve(100, [(0.0, 300.0), (0.1, 400.0)])


# -- curve shape ------------------------------------------------------------------
def test_a_clean_steel_card_passes() -> None:
    report = MaterialAudit(_deck(_mat024(), _STRESS_STRAIN), units="t-mm-s").run()
    assert report.ok and report.complete
    assert report.curves_checked == 1 and report.values_checked >= 3


def test_a_curve_folding_back_is_reported() -> None:
    deck = _deck(_mat024(), _curve(100, [(0.0, 300.0), (0.2, 400.0), (0.1, 450.0)]))
    [issue] = MaterialAudit(deck, units="t-mm-s").run().by_kind("non_monotonic")
    assert "*DEFINE_CURVE 100" in issue.where and "LCSS" in issue.where
    assert "0.2 then 0.1" in issue.detail


def test_a_negative_scale_factor_reverses_the_abscissa() -> None:
    deck = _deck(_mat024(), _curve(100, [(0.0, 300.0), (0.1, 400.0)], sfa=-1.0))
    assert MaterialAudit(deck, units="t-mm-s").run().by_kind("non_monotonic")


def test_general_xy_data_may_fold() -> None:
    curve = _curve(100, [(0.0, 300.0), (0.2, 400.0), (0.1, 450.0)], dattyp=1)
    assert MaterialAudit(_deck(_mat024(), curve), units="t-mm-s").run().ok


def test_a_table_whose_values_do_not_ascend_is_reported() -> None:
    deck = _deck(_mat024(lcss=900),
                 "*DEFINE_TABLE_2D\n" + _c10(900)
                 + f"{10.0:>20}{100:>20}\n{1.0:>20}{100:>20}\n", _STRESS_STRAIN)
    [issue] = MaterialAudit(deck, units="t-mm-s").run().by_kind("non_monotonic")
    assert issue.where.startswith("*DEFINE_TABLE_2D 900")


# -- rate coverage -------------------------------------------------------------------
def _rate_table(*rates) -> str:
    return ("*DEFINE_TABLE_2D\n" + _c10(900)
            + "".join(f"{r:>20}{100:>20}\n" for r in rates))


def test_rate_data_that_stops_short_of_the_run_is_reported() -> None:
    deck = _deck(_mat024(lcss=900), _rate_table(0.0, 100.0), _STRESS_STRAIN)
    report = MaterialAudit(deck, units="t-mm-s", max_rate=1000.0).run()
    [issue] = report.by_kind("rate_not_covered")
    assert "up to 100/s" in issue.detail and issue.value == pytest.approx(100.0)
    assert MaterialAudit(deck, units="t-mm-s", max_rate=50.0).run().ok


def test_the_low_end_is_the_quasi_static_curve_and_not_a_gap() -> None:
    deck = _deck(_mat024(lcss=900), _rate_table(10.0, 100.0), _STRESS_STRAIN)
    assert MaterialAudit(deck, units="t-mm-s", max_rate=100.0).run().ok


def test_rates_are_compared_in_the_decks_own_units() -> None:
    """kg-mm-ms: a table value of 0.1 is 0.1 per millisecond, 100/s."""
    deck = _deck(_mat024(ro="7.85e-06", e=210.0, lcss=900), _rate_table(0.0, 0.1),
                 _STRESS_STRAIN)
    assert MaterialAudit(deck, units="kg-mm-ms", max_rate=100.0).run().ok
    assert not MaterialAudit(deck, units="kg-mm-ms", max_rate=101.0).run().ok


def test_a_negative_first_rate_is_the_log_of_the_rate() -> None:
    deck = _deck(_mat024(lcss=900), _rate_table(-4.0, 6.9), _STRESS_STRAIN)
    report = MaterialAudit(deck, units="t-mm-s", max_rate=900.0).run()
    assert report.ok                     # exp(6.9) ~ 992/s


def test_a_rate_scaling_curve_is_checked_on_its_abscissa() -> None:
    deck = _deck(_mat024(lcsr=200), _STRESS_STRAIN,
                 _curve(200, [(0.0, 1.0), (10.0, 1.2)]))
    [issue] = MaterialAudit(deck, units="t-mm-s", max_rate=500.0).run() \
        .by_kind("rate_not_covered")
    assert "*DEFINE_CURVE 200" in issue.where


def test_a_curve_whose_axes_nothing_classifies_is_unchecked_for_rates() -> None:
    deck = _deck("*MAT_ADD_EROSION\n" + _c10(1, 0.0) + _c10(0.0, 0.0, 0.0, 0.0),
                 _mat024(), _STRESS_STRAIN)
    report = MaterialAudit(deck, units="t-mm-s", max_rate=1.0).run()
    assert report.ok and report.complete           # no rate axis anywhere


def test_max_rate_must_be_positive() -> None:
    with pytest.raises(ValueError):
        MaterialAudit(_deck(_mat024(), _STRESS_STRAIN), max_rate=0.0)


# -- plausibility ---------------------------------------------------------------------
def test_a_density_a_thousand_off_is_implausible() -> None:
    """7.85e-06 is steel in kg/mm^3 -- in t/mm^3 it is 7.85e6 kg/m^3."""
    report = MaterialAudit(_deck(_mat024(ro="7.85e-06"), _STRESS_STRAIN),
                           units="t-mm-s").run()
    [issue] = report.by_kind("implausible")
    assert issue.where == "*MAT_PIECEWISE_LINEAR_PLASTICITY 1 RO"
    assert "kg/m^3, above" in issue.detail


def test_a_density_at_the_floor_is_not_rounded_out_of_it() -> None:
    """1e-12 t/mm^3 is 1 kg/m^3 -- 0.9999999999999999 in floating point."""
    assert MaterialAudit(_deck(_mat024(ro="1e-12"), _STRESS_STRAIN), units="t-mm-s").run().ok


def test_a_stress_has_no_floor() -> None:
    """ETAN 1e-20: perfect plasticity, not a unit mistake."""
    deck = _deck("*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
                 + _c10(1, "7.85e-09", 210000.0, 0.3, 300.0, "1e-20")
                 + _c10(0.0, 0.0, 100, 0), _STRESS_STRAIN)
    assert MaterialAudit(deck, units="t-mm-s").run().ok


def test_a_modulus_in_the_wrong_units_is_implausible() -> None:
    """210000 read as GPa (kg-mm-ms) is 2.1e14 Pa."""
    report = MaterialAudit(_deck(_mat024(ro="7.85e-06"), _STRESS_STRAIN),
                           units="kg-mm-ms").run()
    assert [i.where for i in report.by_kind("implausible")] == [
        "*MAT_PIECEWISE_LINEAR_PLASTICITY 1 E"]


def test_poissons_ratio_must_be_below_one_half() -> None:
    report = MaterialAudit(_deck(_mat024(pr=0.5), _STRESS_STRAIN), units="t-mm-s").run()
    [issue] = report.by_kind("implausible")
    assert issue.where.endswith(" PR") and issue.value == 0.5


def test_without_a_unit_system_the_values_are_listed_unchecked() -> None:
    report = MaterialAudit(_deck(_mat024(), _STRESS_STRAIN)).run()
    assert report.ok and not report.complete
    assert {s.why for s in report.skipped} == {"unit system unknown"}
    assert report.units is None


def test_a_primer_units_card_states_the_system() -> None:
    deck = _deck("*UNITS\n        te        mm         s\n", _mat024(), _STRESS_STRAIN)
    report = MaterialAudit(deck).run()
    assert report.units is not None and report.units.name == "t-mm-s"
    assert report.ok and report.complete


def test_a_negative_modulus_is_a_curve_not_a_stress() -> None:
    deck = _deck("*MAT_ELASTIC\n" + _c10(1, "7.85e-09", -300, 0.3), _STRESS_STRAIN,
                 _curve(300, [(0.0, 1000.0), (1.0, 2000.0)]))
    report = MaterialAudit(deck, units="t-mm-s").run()
    assert report.ok


def test_rates_are_found_one_level_down_a_nest() -> None:
    """FU_CHANG PATH_DEPENDENT: 1 - J (TABLE_3D) over strain rate (TABLE)."""
    deck = _deck("*MAT_FU_CHANG_FOAM_PATH_DEPENDENT\n"
                 + _c10(1, "1.0e-10", 10.0, 0, 0, 0, 0, 1000)
                 + _c10(0, 0, 0, 0, 0) + _c10(0) + _c10(0),
                 "*DEFINE_TABLE_3D\n" + _c10(1000) + f"{0.0:>20}{900:>20}\n",
                 _rate_table(0.0, 10.0), _STRESS_STRAIN)
    report = MaterialAudit(deck, units="t-mm-s", max_rate=100.0).run()
    [issue] = report.by_kind("rate_not_covered")
    assert issue.where.startswith("*DEFINE_TABLE_2D 900 (in *DEFINE_TABLE_3D 1000)")


def test_a_curve_a_table_owns_reads_its_axes_off_the_table() -> None:
    """*DEFINE_TABLE's curves follow it and carry its use: here a rate scale."""
    deck = _deck(_mat024(lcss=900),
                 "*DEFINE_TABLE\n" + _c10(900) + f"{0.0:>20}\n{10.0:>20}\n",
                 _STRESS_STRAIN, _curve(101, [(0.0, 310.0), (0.1, 410.0)]))
    report = MaterialAudit(deck, units="t-mm-s", max_rate=5.0).run()
    assert report.ok and report.complete     # the curves' abscissa is a strain, not a rate
    assert report.curves_checked == 3


# -- the dimensions beyond density and stress ---------------------------------------
def _discrete(mat: str, dro: int = 0) -> str:
    """``mat`` (MID 3) on a discrete part whose section says it is (not) rotary."""
    return (mat + "*PART\nspring\n" + _c10(9, 4, 3)
            + "*SECTION_DISCRETE\n" + _c10(4, dro))


def test_a_spring_stiffness_off_by_orders_is_implausible() -> None:
    """1e8 N/mm is 1e11 N/m -- stiffer than any spring a model holds."""
    ok = _deck(_discrete("*MAT_SPRING_ELASTIC\n" + _c10(3, 100.0)))
    assert MaterialAudit(ok, units="t-mm-s").run().ok
    bad = _deck(_discrete("*MAT_SPRING_ELASTIC\n" + _c10(3, "1e8")))
    [issue] = MaterialAudit(bad, units="t-mm-s").run().by_kind("implausible")
    assert issue.where == "*MAT_SPRING_ELASTIC 3 K" and "N/m, above" in issue.detail


def test_a_rotary_spring_has_no_band() -> None:
    """A moment per radian is the dimension of a moment: nothing to hold it to."""
    deck = _deck(_discrete("*MAT_SPRING_ELASTIC\n" + _c10(3, "1e12"), dro=1))
    assert MaterialAudit(deck, units="t-mm-s").run().ok


def test_a_spring_no_part_uses_is_listed_unchecked() -> None:
    report = MaterialAudit(_deck("*MAT_SPRING_ELASTIC\n" + _c10(3, "1e8")),
                           units="t-mm-s").run()
    assert report.ok and not report.complete
    assert [s.what for s in report.skipped] == ["*MAT_SPRING_ELASTIC 3 K"]


def test_a_damping_constant_is_banded() -> None:
    deck = _deck(_discrete("*MAT_DAMPER_VISCOUS\n" + _c10(3, "1e9")))
    [issue] = MaterialAudit(deck, units="t-mm-s").run().by_kind("implausible")
    assert issue.where == "*MAT_DAMPER_VISCOUS 3 DC" and "N s/m" in issue.detail


def test_a_viscosity_in_the_wrong_units_is_implausible() -> None:
    """Water is 1e-9 MPa s; a 1.0 there is a MPa s, a million pascal seconds."""
    water = _deck("*MAT_NULL\n" + _c10(1, "1e-9", 0.0, "1e-9"))
    assert MaterialAudit(water, units="t-mm-s").run().ok
    [issue] = MaterialAudit(_deck("*MAT_NULL\n" + _c10(1, "1e-9", 0.0, 10.0)),
                            units="t-mm-s").run().by_kind("implausible")
    assert issue.where == "*MAT_NULL 1 MU" and "Pa s, above" in issue.detail


def test_a_belts_mass_per_length_left_in_kg_per_metre_is_implausible() -> None:
    """0.05 kg/m written into a t-mm-s deck reads as 5e4 kg/m."""
    def belt(mpul):
        return "*MAT_SEATBELT\n" + _c10(1, mpul, 0, 0, 0.1)

    assert MaterialAudit(_deck(belt("5e-8")), units="t-mm-s").run().ok
    [issue] = MaterialAudit(_deck(belt(0.05)), units="t-mm-s").run().by_kind("implausible")
    assert issue.where == "*MAT_SEATBELT 1 MPUL" and "kg/m, above" in issue.detail


# -- strain rates measured on a run ------------------------------------------------------
def _elout(path, family: str, eids, time, channels: dict):
    """A binout ``elout/<family>`` with the ids repeated per state, as LS-DYNA
    writes it; *channels* maps a name to ``(n_states, n_elements)`` values."""
    from HBMToolbox.Tools import Binout
    from HBMToolbox.Tools.binout import Lsda

    lsda = Lsda(str(path), "w")
    lsda.cd(f"/elout/{family}/metadata", 1)
    lsda.write("title", Lsda.I1, list(b"t"))
    for state, t in enumerate(time):
        lsda.cd(f"/elout/{family}/d{state + 1:06d}", 1)
        lsda.write("time", Lsda.R8, [float(t)])
        lsda.write("ids", Lsda.I4, [int(e) for e in eids])
        for name, values in channels.items():
            lsda.write(name, Lsda.R8, [float(v) for v in values[state]])
    lsda.close()
    return Binout(str(path))


_SOLIDS = ("*PART\nbrain\n" + _c10(5, 1, 1) + "*PART\nskull\n" + _c10(6, 1, 2)
           + "*ELEMENT_SOLID\n"
           + "".join(f"{e:>8}{p:>8}" + "".join(f"{n:>8}" for n in range(1, 9)) + "\n"
                     for e, p in ((10, 5), (11, 5), (20, 6))))


def _uniaxial(rate_per_element, time):
    """``eps_xx`` growing at each element's rate, the others holding the
    incompressible -1/2 of it: an effective strain rate equal to the xx rate."""
    xx = np.outer(time, rate_per_element)
    zero = np.zeros_like(xx)
    return {"eps_xx": xx, "eps_yy": -0.5 * xx, "eps_zz": -0.5 * xx,
            "eps_xy": zero, "eps_yz": zero, "eps_zx": zero}


def test_each_part_gets_the_peak_rate_its_elements_reached(tmp_path) -> None:
    from HBMToolbox.Tools import rates_from_run

    time = np.linspace(0.0, 10.0, 11)                  # ms
    binout = _elout(tmp_path / "binout", "solid", [10, 11, 20], time,
                    _uniaxial([0.02, 0.05, 0.001], time))   # per ms
    run = rates_from_run(binout, _deck(_SOLIDS), units="kg-mm-ms")
    assert run.complete
    assert run.rates == pytest.approx({5: 50.0, 6: 1.0})      # per second
    assert run.elements == {5: 2, 6: 1}


def test_a_material_is_held_to_its_own_parts_rates(tmp_path) -> None:
    """The brain reached 50/s and its table stops at 10/s; the skull's 1/s is
    covered by the same kind of table. One global max_rate cannot say which."""
    from HBMToolbox.Tools import rates_from_run

    time = np.linspace(0.0, 10.0, 11)
    binout = _elout(tmp_path / "binout", "solid", [10, 11, 20], time,
                    _uniaxial([0.02, 0.05, 0.001], time))
    mats = ("*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + _c10(1, "1e-6", 1.0, 0.3, 0.1)
            + _c10(0.0, 0.0, 0, 200)
            + "*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + _c10(2, "2e-6", 10.0, 0.3, 0.1)
            + _c10(0.0, 0.0, 0, 201)
            + "*DEFINE_TABLE\n" + _c10(200) + f"{0.001:>20}\n{0.01:>20}\n"
            + _curve(301, [(0.0, 0.1), (0.1, 0.2)]) + _curve(302, [(0.0, 0.1), (0.1, 0.2)])
            + "*DEFINE_TABLE\n" + _c10(201) + f"{0.0001:>20}\n{0.01:>20}\n"
            + _curve(303, [(0.0, 1.0), (0.1, 2.0)]) + _curve(304, [(0.0, 1.0), (0.1, 2.0)]))
    deck = _deck(_SOLIDS, mats)
    run = rates_from_run(binout, deck, units="kg-mm-ms")
    report = MaterialAudit(deck, units="kg-mm-ms", rates=run).run()
    [issue] = report.by_kind("rate_not_covered")
    assert "DEFINE_TABLE 200" in issue.where
    assert "reaches 50/s (measured on its parts)" in issue.detail


def test_max_rate_covers_the_materials_the_run_did_not_write_out() -> None:
    """Material 1 (part 5) reads a rate table up to 10/s; the run wrote out
    only part 6. Measured rates alone leave it unchecked, not passed."""
    deck = _deck(_SOLIDS, _mat024(lcss=900), _rate_table(0.0, 10.0), _STRESS_STRAIN)
    only = MaterialAudit(deck, units="t-mm-s", rates={6: 50.0}).run()
    assert only.ok and not only.complete
    assert any("none of its materials' parts" in s.why for s in only.skipped)
    both = MaterialAudit(deck, units="t-mm-s", rates={6: 50.0}, max_rate=100.0).run()
    [issue] = both.by_kind("rate_not_covered")
    assert "reaches 100/s (the run)" in issue.detail


def test_without_strain_output_the_run_says_so(tmp_path) -> None:
    from HBMToolbox.Tools import rates_from_run

    time = np.linspace(0.0, 1.0, 3)
    binout = _elout(tmp_path / "binout", "solid", [10], time,
                    {"sig_xx": np.zeros((3, 1))})
    run = rates_from_run(binout, _deck(_SOLIDS), units="kg-mm-ms")
    assert run.rates == {} and not run.complete
    assert "STRFLG = 1" in run.skipped[0].why


def test_a_run_needs_its_unit_system(tmp_path) -> None:
    from HBMToolbox.Tools import rates_from_run

    with pytest.raises(ValueError, match="unit system"):
        rates_from_run(object(), _deck(_SOLIDS))


def test_a_shell_is_taken_at_its_faster_surface(tmp_path) -> None:
    """Bending: the lower surface stretches while the upper one barely moves."""
    from HBMToolbox.Tools import rates_from_run

    time = np.linspace(0.0, 10.0, 11)
    lower = {f"lower_{k}": v for k, v in _uniaxial([0.03], time).items()}
    upper = {f"upper_{k}": v for k, v in _uniaxial([0.001], time).items()}
    binout = _elout(tmp_path / "binout", "shell", [30], time, {**lower, **upper})
    deck = _deck("*PART\nrib\n" + _c10(7, 1, 1),
                 "*ELEMENT_SHELL\n      30       7       1       2       3       4\n")
    run = rates_from_run(binout, deck, units="kg-mm-ms")
    assert run.rates == pytest.approx({7: 30.0})
