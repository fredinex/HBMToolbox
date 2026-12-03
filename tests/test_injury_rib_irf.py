"""The model-specific rib IRF: the dataclass and its checks (its use in a session:
test_injury_rib_irf_app.py)."""

import math

import pytest
from HBMToolbox.InjuryExtractor.rib_irf import RibIrf, RibIrfError

IRF = RibIrf(beta_0=-3.2, beta_1=-0.016, name="model-specific IRF", strain_plane="lower",
             mps_filter="mps98")


def test_defaults_and_round_trip():
    irf = RibIrf(beta_0=-3.0, beta_1=-0.01)
    assert (irf.name, irf.alpha, irf.strain_measure, irf.strain_plane,
            irf.mps_filter) == ("Model-specific", 3.3562, "tensile", "mid", "mps95")
    assert RibIrf.from_dict(IRF.to_dict()) == IRF


@pytest.mark.parametrize("bad", [
    {"beta_1": 0.0}, {"beta_0": 0.0}, {"beta_0": math.nan, "beta_1": 0.0},
    {"beta_0": "x", "beta_1": 0.0}, {"beta_0": True, "beta_1": 0.0},
    {"beta_0": 0, "beta_1": 0, "alpha": 0},
    {"beta_0": 0, "beta_1": 0, "alpha": math.inf},
    {"beta_0": 0, "beta_1": 0, "strain_plane": "top"},
    {"beta_0": 0, "beta_1": 0, "strain_measure": "x"},
    {"beta_0": 0, "beta_1": 0, "mps_filter": "mps50"},
])
def test_invalid(bad):
    with pytest.raises(RibIrfError):
        RibIrf.from_dict(bad)


def test_to_model():
    model = IRF.to_model()
    assert (model.coeffs.alpha, model.coeffs.beta_0, model.coeffs.beta_1) == (
        3.3562, -3.2, -0.016)
    assert (model.name, model.strain_plane, model.mps_filter,
            model.strain_measure) == ("model-specific IRF", "lower", "mps98", "tensile")


