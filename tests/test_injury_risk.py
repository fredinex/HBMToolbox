"""InjuryExtractor.risk: the risk curves, checked against their sources' own formulas.

Each expected value is the source's equation written out here independently
of the module -- a transcription error in either is then a disagreement.
"""

from __future__ import annotations

import math

import pytest
from HBMToolbox.InjuryExtractor import (
    DAMAGE_RISK_AIS2,
    RISK_CURVES,
    RiskCurve,
    damage_risk,
    risk_curves,
    risks,
)
from HBMToolbox.InjuryExtractor.risk import (
    BRIC_AIS4_CSDM,
    BRIC_AIS4_MPS,
    DAMAGE_AIS2,
    HIC_AIS3,
)


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@pytest.mark.parametrize("hic", [100.0, 500.0, 700.0, 1000.0, 2500.0])
def test_hic_is_the_ncap_lognormal(hic: float) -> None:
    # 73 FR 40016, eq. (1): P(AIS 3+) = Phi((ln(HIC15) - 7.45231) / 0.73998)
    expected = _phi((math.log(hic) - 7.45231) / 0.73998)
    assert HIC_AIS3.probability(hic) == pytest.approx(expected, rel=1e-12)


def test_hic_700_is_about_eleven_percent_ais3() -> None:
    assert HIC_AIS3.probability(700.0) == pytest.approx(0.1116, abs=1e-4)


@pytest.mark.parametrize("bric", [0.3, 0.6, 1.0, 1.5])
def test_bric_curves_are_takhounts_weibulls(bric: float) -> None:
    # Hazay & Bojtar (2021), eqs. (5a) and (5b), after Takhounts et al. (2013)
    mps = 1.0 - math.exp(-((bric / 1.204) ** 2.84))
    csdm = (1.0 - math.exp(-(((bric - 0.523) / 0.647) ** 1.8))) if bric > 0.523 else 0.0
    assert BRIC_AIS4_MPS.probability(bric) == pytest.approx(mps, rel=1e-12)
    assert BRIC_AIS4_CSDM.probability(bric) == pytest.approx(csdm, rel=1e-12, abs=0.0)


def test_the_csdm_curve_is_zero_below_its_offset() -> None:
    assert BRIC_AIS4_CSDM.probability(0.523) == 0.0
    assert BRIC_AIS4_CSDM.probability(0.5) == 0.0
    assert BRIC_AIS4_MPS.probability(0.5) > 0.0


def test_damage_is_tb035_and_damage_risk_reads_it() -> None:
    d, c, exp_a, inv_b = DAMAGE_RISK_AIS2
    assert DAMAGE_AIS2.params == (d, c, exp_a, inv_b)
    for value in (0.1, 0.42, 0.6):
        expected = 1.0 - math.exp(-(((d * value + c) / exp_a) ** inv_b))
        assert DAMAGE_AIS2.probability(value) == pytest.approx(expected, rel=1e-12)
        assert damage_risk(value) == DAMAGE_AIS2.probability(value)
    assert damage_risk(0.42) == pytest.approx(0.504, abs=1e-3)   # TB 035's 50% point


@pytest.mark.parametrize("curve", [c for curves in RISK_CURVES.values() for c in curves],
                         ids=lambda c: f"{c.criterion}-{c.label}")
def test_every_curve_is_zero_without_load_rises_and_stays_a_probability(curve) -> None:
    for nothing in (0.0, -1.0):
        assert curve.probability(nothing) == 0.0
    # no value is not no load: a NaN BrIC read as a 0% risk
    for no_value in (float("nan"), float("inf")):
        assert math.isnan(curve.probability(no_value))
    values = [curve.probability(x) for x in (0.05, 0.3, 0.6, 1.0, 2.0, 500.0, 1e4)]
    assert values == sorted(values)
    assert all(0.0 <= v <= 1.0 for v in values)
    assert curve.source and curve.level.startswith("AIS")


def test_a_criterion_without_curves_has_none_rather_than_an_error() -> None:
    assert risk_curves("csdm") == () and risks("tibia", 1.0) == []
    assert risk_curves(" HIC ") == (HIC_AIS3,)
    assert [c.variant for c, _ in risks("bric", 1.0)] == ["MPS", "CSDM"]


def test_a_curve_says_what_is_wrong_with_it() -> None:
    with pytest.raises(ValueError, match="unknown risk curve form"):
        RiskCurve("x", "AIS2+", "logistic", (1.0, 2.0), source="s")
    with pytest.raises(ValueError, match="takes 4 parameters"):
        RiskCurve("x", "AIS2+", "weibull", (1.0, 2.0), source="s")


def test_bric_curves_hold_only_for_takhounts_critical_velocities() -> None:
    from HBMToolbox.InjuryExtractor import BRIC_CRITICAL
    from HBMToolbox.InjuryExtractor.risk import bric_is_takhounts

    assert bric_is_takhounts(BRIC_CRITICAL)                   # rad/ms, the library's
    assert bric_is_takhounts((66.25, 56.45, 42.87))           # rad/s
    assert not bric_is_takhounts((66.25, 56.45, 50.0))        # one axis changed
    assert not bric_is_takhounts((0.06625, 0.05645))          # not three
    assert not bric_is_takhounts(None)


def test_damage_refuses_a_non_finite_angular_velocity() -> None:
    import numpy as np
    import pytest
    from HBMToolbox.InjuryExtractor.criteria import damage

    t = np.linspace(0.0, 30.0, 301)
    w = np.zeros((301, 3))
    w[100, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        damage(t, w[:, 0], w[:, 1], w[:, 2], time_unit=1e-3)


def test_cfc_on_too_short_a_record_says_so() -> None:
    import numpy as np
    import pytest
    from HBMToolbox.InjuryExtractor.filters import cfc_filter

    t = np.arange(8) * 0.01
    with pytest.raises(ValueError, match="more than 9 samples"):
        cfc_filter(t, np.ones(8), cfc=60, time_unit=1e-3)


def test_bric_refuses_a_non_finite_angular_velocity_and_names_the_axis() -> None:
    import numpy as np
    import pytest
    from HBMToolbox.InjuryExtractor.criteria import bric, bric_history

    w = np.zeros(50)
    gap = w.copy()
    gap[20] = np.nan
    for f in (bric, bric_history):
        with pytest.raises(ValueError, match="about y must be all finite: 1 of 50"):
            f(w, gap, w)


