"""Injury risk curves: the probability of an AIS level, from a criterion's value.

One :class:`RiskCurve` per published curve -- its functional form, its
coefficients, the AIS level it answers for and where it was transcribed from
-- and a registry per criterion (:data:`RISK_CURVES`), so that any criterion
can report a probability beside its number and a criterion without a curve
says so rather than inventing one.

Two forms cover every curve here:

``lognormal``
    ``P = Phi((ln x - mu) / sigma)``, *params* ``(mu, sigma)``.
``weibull``
    ``P = 1 - exp(-((s*x + c) / scale) ** shape)``, *params*
    ``(s, c, scale, shape)`` -- a two-parameter Weibull on a linear transform of
    the value, which takes in an offset (BrIC's CSDM curve) and a slope
    (DAMAGE's) without a third form.

A value of zero or below is no load, and every curve answers 0 for it: some
fits leave a small risk at zero (DAMAGE's ``c``), which would be reading them
past the data.

**Only coefficients that could be checked against a source are here**, and
each curve names it. What the literature has beyond them -- Takhounts' BrIC
curves for the other AIS levels, the 2017 revision, CSDM's model-specific
Weibull fits -- needs the papers themselves, and is left out rather than
filled in from memory. ``TODO.md`` keeps the list.

The curves were fitted for particular instruments and conditions -- HIC's on
dummy and cadaver head impacts, BrIC's on a dummy's head kinematics with
Takhounts' critical angular velocities, DAMAGE's on THOR -- and read off a
human body model's head they are an estimate in the sense those programmes use
them, not a calibration of the model.

Examples
--------
>>> curve = risk_curves("hic")[0]
>>> curve.level, round(curve.probability(1000.0), 3)
('AIS3+', 0.231)
>>> [(c.level, c.variant, round(p, 3)) for c, p in risks("bric", 1.0)]
[('AIS4+', 'MPS', 0.446), ('AIS4+', 'CSDM', 0.439)]
>>> risks("csdm", 0.3)
[]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["RiskCurve", "RISK_CURVES", "risk_curves", "risks", "bric_is_takhounts",
           "BRIC_TAKHOUNTS_RAD_S", "HIC_AIS3", "BRIC_AIS4_MPS", "BRIC_AIS4_CSDM",
           "DAMAGE_AIS2"]

_FORMS = ("lognormal", "weibull")


@dataclass(frozen=True)
class RiskCurve:
    """One published injury risk curve.

    Attributes
    ----------
    criterion : str
        The criterion's id, as the catalogue spells it (``"hic"``, ``"bric"``).
    level : str
        The AIS level it gives the probability of, ``"AIS3+"``.
    form : str
        ``"lognormal"`` or ``"weibull"`` (see the module docstring).
    params : tuple of float
        The coefficients, in the form's order.
    source : str
        Where the coefficients were transcribed from.
    variant : str
        What tells two curves of one level apart (``"MPS"`` / ``"CSDM"``), or
        empty.
    note : str
        What the curve was fitted on, and where it applies.
    """

    criterion: str
    level: str
    form: str
    params: tuple
    source: str
    variant: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.form not in _FORMS:
            raise ValueError(f"unknown risk curve form {self.form!r}; use one of {_FORMS}")
        wanted = {"lognormal": 2, "weibull": 4}[self.form]
        if len(self.params) != wanted:
            raise ValueError(f"a {self.form} curve takes {wanted} parameters, "
                             f"got {len(self.params)}")

    @property
    def label(self) -> str:
        """``"AIS4+ (MPS)"`` -- the level, and the variant where there is one."""
        return f"{self.level} ({self.variant})" if self.variant else self.level

    def probability(self, value: float) -> float:
        """The probability of :attr:`level` at *value*, in [0, 1] -- or NaN for a
        value that is not finite: that is no value, not no load, and a risk of
        0 would say the run was harmless (:func:`risk_text` says "not evaluable")."""
        x = float(value)
        if not math.isfinite(x):
            return math.nan
        if x <= 0.0:
            return 0.0
        if self.form == "lognormal":
            mu, sigma = self.params
            return 0.5 * (1.0 + math.erf((math.log(x) - mu) / (sigma * math.sqrt(2.0))))
        slope, offset, scale, shape = self.params
        inner = slope * x + offset
        if inner <= 0.0:
            return 0.0
        return 1.0 - math.exp(-((inner / scale) ** shape))


#: HIC, AIS 3+ head injury. FMVSS No. 208's curve (Eppinger et al., 1999), as
#: NHTSA states it for the frontal NCAP with HIC15 -- 73 FR 40016 (11 July
#: 2008), equation (1) -- and for the side NCAP with HIC36, equation (10): the
#: same curve over either window.
HIC_AIS3 = RiskCurve(
    criterion="hic", level="AIS3+", form="lognormal", params=(7.45231, 0.73998),
    source="Eppinger et al. (1999), FMVSS No. 208; NHTSA NCAP, 73 FR 40016 "
           "(2008), eq. (1) for HIC15 and (10) for HIC36",
    note="Applied to HIC15 in frontal and HIC36 in side impacts by NHTSA.")

#: BrIC, AIS 4+ diffuse axonal injury, from the MPS-based risk curve --
#: Takhounts et al. (2013), Stapp Car Crash J. 57, as transcribed in Hazay &
#: Bojtar (2021), Acta Bioeng. Biomech. 23(1), eq. (5a).
BRIC_AIS4_MPS = RiskCurve(
    criterion="bric", level="AIS4+", variant="MPS", form="weibull",
    params=(1.0, 0.0, 1.204, 2.84),
    source="Takhounts et al. (2013), Stapp Car Crash J. 57; transcribed from "
           "Hazay & Bojtar (2021), Acta Bioeng. Biomech. 23(1), eq. (5a)",
    note="For BrIC with Takhounts' critical angular velocities (66.25, 56.45, "
         "42.87 rad/s); fitted on DAI, an AIS 4+ injury.")

#: BrIC, AIS 4+ diffuse axonal injury, from the CSDM(0.25)-based risk curve --
#: the same paper and transcription, eq. (5b). Zero below BrIC 0.523.
BRIC_AIS4_CSDM = RiskCurve(
    criterion="bric", level="AIS4+", variant="CSDM", form="weibull",
    params=(1.0, -0.523, 0.647, 1.8),
    source="Takhounts et al. (2013), Stapp Car Crash J. 57; transcribed from "
           "Hazay & Bojtar (2021), Acta Bioeng. Biomech. 23(1), eq. (5b)",
    note="For BrIC with Takhounts' critical angular velocities; zero below "
         "BrIC 0.523, the CSDM curve's offset.")

#: DAMAGE, AIS 2+ brain injury -- Euro NCAP TB 035, section 2.3. The bulletin
#: writes ``1 - exp(-exp((1/b) ln(D d + c) - a/b))`` with ``exp(a)`` given; that
#: is this Weibull with slope ``D``, offset ``c``, scale ``exp(a)``, shape ``1/b``.
DAMAGE_AIS2 = RiskCurve(
    criterion="damage", level="AIS2+", form="weibull",
    params=(0.957, 0.017, 0.459, 3.875),
    source="Euro NCAP TB 035 (Brain injury calculation), section 2.3",
    note="0.42 is its 50% point. TB 035 plots an AIS 4+ curve beside it but "
         "publishes coefficients for AIS 2+ only.")

#: Criterion id -> its curves, in the order a report lists them.
RISK_CURVES: dict[str, tuple[RiskCurve, ...]] = {
    "hic": (HIC_AIS3,),
    "bric": (BRIC_AIS4_MPS, BRIC_AIS4_CSDM),
    "damage": (DAMAGE_AIS2,),
}


#: Takhounts et al. (2013)'s critical angular velocities, rad/s -- what BrIC's
#: curves were fitted with (:data:`~HBMToolbox.InjuryExtractor.criteria.BRIC_CRITICAL`
#: holds them in rad/ms).
BRIC_TAKHOUNTS_RAD_S = (66.25, 56.45, 42.87)


def bric_is_takhounts(critical) -> bool:
    """Whether a BrIC was taken with Takhounts' critical angular velocities.

    BrIC's risk curves hold only for that BrIC: other critical values make it
    another quantity under the same name. *critical* is in the model's own
    angular-velocity unit, so rad/s and rad/ms (kg-mm-ms) both pass; anything
    else -- an axis changed, or another set altogether -- does not.
    """
    try:
        values = [float(v) for v in critical]
    except (TypeError, ValueError):
        return False
    if len(values) != 3:
        return False
    for per_second in (1.0, 1e-3):                 # rad/s, rad/ms
        if all(math.isclose(v, ref * per_second, rel_tol=1e-6)
               for v, ref in zip(values, BRIC_TAKHOUNTS_RAD_S, strict=True)):
            return True
    return False


def risk_curves(criterion: str) -> tuple[RiskCurve, ...]:
    """The curves *criterion* has, or ``()`` -- which is an answer, not an error."""
    return RISK_CURVES.get(str(criterion).strip().lower(), ())


def risks(criterion: str, value: float) -> list[tuple[RiskCurve, float]]:
    """``[(curve, probability), ...]`` for every curve *criterion* has."""
    return [(curve, curve.probability(value)) for curve in risk_curves(criterion)]
