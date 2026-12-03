"""A model-specific rib-fracture injury risk function.

The published rib IRFs (Larsson 2021, and the THUMS v4.1 / GHBMC v6.0 fits of
Heo 2026) are calibrated against one model's rib strains. A different model
-- the user's own -- needs its own: calibrated the way Heo et al. (2026) and
Forman et al. (2022) describe, then entered in the assessment file (the
template's ``"rib_irf"`` block, see :mod:`.template`), because the function is
a property of the model, like the occupant.

This is the plain-data side, stdlib only: the dataclass the template and the
session carry. :meth:`RibIrf.to_model` builds the library's
``RibRiskModel`` and is the only place the library is imported, lazily.

It is its own module rather than a part of :mod:`.catalogue` because the
template, the session and the window all need it and none of them should reach
into the catalogue's criteria for a value type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: The shape Heo et al. (2026) fix for every row of their Table II: the
#: Larsson et al. (2021b) rib cortical-bone value.
LARSSON_ALPHA = 3.3562

DEFAULT_NAME = "Model-specific"

#: The risk-function choice value that selects it (catalogue ``RIBFX``).
RISK_FUNCTION = "model"

#: Said where a "model" evaluation has no IRF to run with and falls back.
FALLBACK_NOTE = ("no model-specific rib IRF in the assessment file; "
                 "Larsson (2021) used")

STRAIN_MEASURES = ("tensile", "abs")
STRAIN_PLANES = ("mid", "lower", "upper")
MPS_FILTERS = ("mps95", "mps98", "none")


class RibIrfError(ValueError):
    """A rib IRF whose values cannot be used; the message names the field."""


def _number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RibIrfError(f"rib IRF {name!r} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise RibIrfError(f"rib IRF {name!r} must be finite, got {value!r}")
    return value


def _choice(name: str, value, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise RibIrfError(f"rib IRF {name!r} must be one of "
                          f"{', '.join(choices)}, got {value!r}")
    return value


@dataclass(frozen=True)
class RibIrf:
    """A Weibull rib-fracture IRF: ``P = 1 - exp(-(strain / exp(b0 + b1 age))^alpha)``.

    The strain processing (measure, plane, filter) is part of it: a fit is
    only valid on the strain it was calibrated on, so it must be the one used
    for the calibration.
    """

    beta_0: float
    beta_1: float
    name: str = DEFAULT_NAME
    alpha: float = LARSSON_ALPHA
    strain_measure: str = "tensile"
    strain_plane: str = "mid"
    mps_filter: str = "mps95"

    def __post_init__(self) -> None:
        name = self.name.strip() if isinstance(self.name, str) else self.name
        if not isinstance(name, str):
            raise RibIrfError(f"rib IRF 'name' must be text, got {name!r}")
        object.__setattr__(self, "name", name or DEFAULT_NAME)
        for field in ("alpha", "beta_0", "beta_1"):
            object.__setattr__(self, field, _number(field, getattr(self, field)))
        if self.alpha <= 0:
            raise RibIrfError(f"rib IRF 'alpha' must be positive, got {self.alpha!r}")
        _choice("strain_measure", self.strain_measure, STRAIN_MEASURES)
        _choice("strain_plane", self.strain_plane, STRAIN_PLANES)
        _choice("mps_filter", self.mps_filter, MPS_FILTERS)

    # -- serialisation ------------------------------------------------------ #

    def to_dict(self) -> dict:
        return {"name": self.name, "alpha": self.alpha,
                "beta_0": self.beta_0, "beta_1": self.beta_1,
                "strain_measure": self.strain_measure,
                "strain_plane": self.strain_plane,
                "mps_filter": self.mps_filter}

    @classmethod
    def from_dict(cls, data) -> RibIrf:
        """Build from parsed JSON; :class:`RibIrfError` names the bad field."""
        if not isinstance(data, dict):
            raise RibIrfError("rib IRF must be an object")
        for required in ("beta_0", "beta_1"):
            if required not in data:
                raise RibIrfError(f"rib IRF {required!r} is missing")
        known = {k: data[k] for k in ("name", "alpha", "beta_0", "beta_1",
                                      "strain_measure", "strain_plane",
                                      "mps_filter") if k in data}
        return cls(**known)

    # -- use ---------------------------------------------------------------- #

    def to_model(self):
        """The library's ``RibRiskModel`` for this IRF."""
        from HBMToolbox.InjuryExtractor.criteria import RibRiskModel, WeibullCoeffs
        return RibRiskModel(
            name=self.name,
            coeffs=WeibullCoeffs(alpha=self.alpha, beta_0=self.beta_0,
                                 beta_1=self.beta_1, name=self.name),
            strain_measure=self.strain_measure, strain_plane=self.strain_plane,
            mps_filter=self.mps_filter)

    def describe(self) -> str:
        """One line with everything a report needs to reproduce it."""
        return (f"{self.name}: alpha {self.alpha:g}, beta_0 {self.beta_0:g}, "
                f"beta_1 {self.beta_1:g}; {self.strain_measure} strain, "
                f"{self.strain_plane} plane, {self.mps_filter}")
