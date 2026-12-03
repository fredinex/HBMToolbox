"""HBMToolbox.InjuryExtractor -- brain-injury criteria from LS-DYNA results.

Turns LS-DYNA ``binout`` time histories (and, for CSDM, a DynaParser deck) into
the brain-injury metrics used in HBM crash assessment:

* **HIC** (Head Injury Criterion) -- from the head-CG resultant *acceleration*;
* **BrIC** (Brain Injury Criterion) -- from the head *angular-velocity* peaks;
* **CSDM** (Cumulative Strain Damage Measure) -- the fraction of brain volume
  whose peak maximum-principal strain ever exceeds a threshold;
* **MPS** (Maximum Principal Strain) -- the peak first principal strain over a
  set of elements, optionally reduced to the 95th/98th percentile;
* **PVP** (Peak Virtual Power) -- the peak rate of mechanical work per unit
  volume, either the full ``σ:ε̇`` contraction or the principal form ``σ₁·ε̇₁``,
  with the same 95th/98th percentile reduction;
* **SecForc** -- peak resultant force and/or moment at a cross-section, compared
  against optional limits;
* **TibiaIndex** -- Tibia Index from a cross-section: ``TI = |F_axial|/Fc +
  M_bending/Mc``; passes when TI ≤ 1.0;
* **ChestDeflection** -- the shortening of chest-to-spine node distances, at
  one point (sternum, as a Hybrid III) or four (THOR's IR-TRACC layout);
* **NodalHistory** -- a node's displacement, velocity or acceleration, per
  axis and resultant, with each component's signed peak.

The pure functions in :mod:`~HBMToolbox.InjuryExtractor.criteria` operate on
plain numpy arrays; :class:`InjuryExtractor` pulls the right channels from a
:class:`HBMToolbox.Tools.Binout` and applies them. The optional SAE J211 CFC
filter lives in :mod:`~HBMToolbox.InjuryExtractor.filters` (lazy scipy).

Defaults assume the kg-mm-ms unit system (see :mod:`.criteria`).

Three small modules beside them, each imported on its own (the package's
names are loaded lazily, so importing one of these pulls in nothing heavy):

* :mod:`~HBMToolbox.InjuryExtractor.occupants` -- the occupant profiles
  (M50, F05, ...) and the injury limits published for each;
* :mod:`~HBMToolbox.InjuryExtractor.rib_irf` -- a model's own rib-fracture
  injury risk function, read from a file;
* :mod:`~HBMToolbox.InjuryExtractor.section` -- a ``*DATABASE_CROSS_SECTION``
  found in the deck and its geometry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._version import __version__  # the one library version (repo-root VERSION)

# The names below are loaded on first use (PEP 562), not at import: the
# submodules pull in numpy, scipy and matplotlib, and a caller that wants one
# small module of this package (``occupants``, ``rib_irf``) or nothing but
# the version should not pay for them.
_LAZY: dict[str, str] = {
    "BRIC_CRITICAL": "criteria",
    "CHEST_DEFLECTION_CFC": "criteria",
    "CHEST_POINTS_1": "criteria",
    "CHEST_POINTS_4": "criteria",
    "DAMAGE_A1": "criteria",
    "DAMAGE_BETA": "criteria",
    "DAMAGE_CONTACT_FORCE": "criteria",
    "DAMAGE_HEAD_MASS": "criteria",
    "DAMAGE_MASS": "criteria",
    "DAMAGE_MODIFIER": "criteria",
    "DAMAGE_RISK_AIS2": "criteria",
    "DAMAGE_STIFFNESS": "criteria",
    "DAMAGE_WINDOW_MS": "criteria",
    "KG_MM_MS": "criteria",
    "LARSSON_COEFFS": "criteria",
    "MPS_FILTERS": "criteria",
    "NODAL_COMPONENTS": "criteria",
    "NODAL_QUANTITIES": "criteria",
    "PVP_VARIANTS": "criteria",
    "RIB_AGE_RANGE": "criteria",
    "RIB_RISK_MODELS": "criteria",
    "RIB_WEIBULL_PRESETS": "criteria",
    "STRAIN_MEASURES": "criteria",
    "T_MM_S": "criteria",
    "WEIBULL_COEFFS": "criteria",
    "BricResult": "criteria",
    "ChestDeflectionResult": "criteria",
    "CsdmResult": "criteria",
    "DamageResult": "criteria",
    "HicResult": "criteria",
    "LarssonCoeffs": "criteria",
    "MpsResult": "criteria",
    "NodalHistoryResult": "criteria",
    "PvpResult": "criteria",
    "RibAgeWarning": "criteria",
    "RibFractureResult": "criteria",
    "RibProcessingWarning": "criteria",
    "RibRiskCoeffs": "criteria",
    "RibRiskModel": "criteria",
    "SecforcResult": "criteria",
    "TibiaFilterWarning": "criteria",
    "TibiaIndexResult": "criteria",
    "UnitSystem": "criteria",
    "WeibullCoeffs": "criteria",
    "abs_max_principal_from_components": "criteria",
    "bric": "criteria",
    "bric_history": "criteria",
    "check_monotonic_time": "criteria",
    "check_uniform_time": "criteria",
    "chest_deflection": "criteria",
    "csdm": "criteria",
    "csdm_history": "criteria",
    "damage": "criteria",
    "damage_matrices": "criteria",
    "damage_modifier": "criteria",
    "damage_response": "criteria",
    "damage_risk": "criteria",
    "damage_window": "criteria",
    "endpoint_probabilities": "criteria",
    "hic": "criteria",
    "larsson_rib_risk": "criteria",
    "max_principal_from_components": "criteria",
    "mps_reduce": "criteria",
    "normalise_strain_measure": "criteria",
    "normalise_strain_plane": "criteria",
    "poisson_binomial_pmf": "criteria",
    "principal_extremes_from_components": "criteria",
    "principal_max_strain": "criteria",
    "principal_strain_measure": "criteria",
    "pvp": "criteria",
    "resolve_rib_processing": "criteria",
    "resultant": "criteria",
    "rib_fracture": "criteria",
    "rib_risk_model": "criteria",
    "signed_peaks": "criteria",
    "strain_rate": "criteria",
    "virtual_power": "criteria",
    "weibull_rib_risk": "criteria",
    "ELOUT_SHELL_STRAIN": "extractor",
    "ELOUT_STRAIN": "extractor",
    "ELOUT_STRESS": "extractor",
    "NODOUT_ACCEL": "extractor",
    "NODOUT_CHANNELS": "extractor",
    "NODOUT_COORD": "extractor",
    "NODOUT_DISP": "extractor",
    "NODOUT_RVEL": "extractor",
    "NODOUT_VEL": "extractor",
    "SECFORC_FORCE": "extractor",
    "SECFORC_MOMENT": "extractor",
    "InjuryExtractor": "extractor",
    "MpsCache": "extractor",
    "PvpCache": "extractor",
    "Report": "extractor",
    "SecforcCache": "extractor",
    "cfc_filter": "filters",
    "plot_bric": "plots",
    "plot_chest_deflection": "plots",
    "plot_csdm": "plots",
    "plot_damage": "plots",
    "plot_damage_input": "plots",
    "plot_hic": "plots",
    "plot_mps": "plots",
    "plot_nodal_history": "plots",
    "plot_pvp": "plots",
    "plot_ribfx": "plots",
    "plot_secforc": "plots",
    "plot_tibia_index": "plots",
    "RISK_CURVES": "risk",
    "RiskCurve": "risk",
    "risk_curves": "risk",
    "risks": "risk",
    "BricSpec": "specs",
    "ChestDeflectionSpec": "specs",
    "CsdmSpec": "specs",
    "DamageSpec": "specs",
    "HicSpec": "specs",
    "MpsSpec": "specs",
    "NodalHistorySpec": "specs",
    "PvpSpec": "specs",
    "RibfxSpec": "specs",
    "SecforcSpec": "specs",
    "TibiaIndexSpec": "specs",
}


#: The submodules the names above come from.
_MODULES = tuple(sorted(set(_LAZY.values())))

if TYPE_CHECKING:
    # Never run: named for type checkers and for freezers (PyInstaller follows
    # import statements, and would otherwise not see these modules at all).
    from . import criteria, extractor, filters, plots, risk, specs  # noqa: F401


def __getattr__(name: str):
    import importlib

    if name in _MODULES:                  # ``InjuryExtractor.criteria`` as before
        return importlib.import_module(f".{name}", __name__)
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY) | set(_MODULES))


def load_all() -> None:
    """Import every submodule now -- what importing the package did before its
    names were made lazy. For a caller that must have them loaded before
    threads start importing (see ``import_worker_libraries`` in the injury
    assessment's batch module: two threads importing one module cycle can
    deadlock on Python's module locks)."""
    import importlib

    for module in _MODULES:
        importlib.import_module(f".{module}", __name__)


__all__ = [
    "__version__",
    "InjuryExtractor",
    "Report",
    "HicSpec",
    "BricSpec",
    "CsdmSpec",
    "MpsSpec",
    "PvpSpec",
    "RibfxSpec",
    "SecforcSpec",
    "TibiaIndexSpec",
    "ChestDeflectionSpec",
    "NodalHistorySpec",
    "hic",
    "bric",
    "bric_history",
    "csdm",
    "csdm_history",
    "resultant",
    "principal_max_strain",
    "max_principal_from_components",
    "principal_extremes_from_components",
    "larsson_rib_risk",
    "weibull_rib_risk",
    "abs_max_principal_from_components",
    "principal_strain_measure",
    "rib_risk_model",
    "resolve_rib_processing",
    "normalise_strain_plane",
    "normalise_strain_measure",
    "mps_reduce",
    "pvp",
    "virtual_power",
    "strain_rate",
    "poisson_binomial_pmf",
    "rib_fracture",
    "endpoint_probabilities",
    "cfc_filter",
    "check_monotonic_time",
    "check_uniform_time",
    "chest_deflection",
    "signed_peaks",
    "plot_hic",
    "plot_bric",
    "plot_csdm",
    "plot_damage",
    "plot_damage_input",
    "plot_mps",
    "plot_pvp",
    "plot_ribfx",
    "plot_secforc",
    "plot_tibia_index",
    "plot_chest_deflection",
    "plot_nodal_history",
    "HicResult",
    "BricResult",
    "CsdmResult",
    "MpsResult",
    "MpsCache",
    "PvpResult",
    "PvpCache",
    "RibFractureResult",
    "SecforcResult",
    "SecforcCache",
    "TibiaIndexResult",
    "ChestDeflectionResult",
    "NodalHistoryResult",
    "UnitSystem",
    "KG_MM_MS",
    "T_MM_S",
    "LarssonCoeffs",
    "WeibullCoeffs",
    "RibRiskCoeffs",
    "RibRiskModel",
    "RibProcessingWarning",
    "TibiaFilterWarning",
    "RibAgeWarning",
    "BRIC_CRITICAL",
    "LARSSON_COEFFS",
    "WEIBULL_COEFFS",
    "RIB_WEIBULL_PRESETS",
    "RIB_RISK_MODELS",
    "RIB_AGE_RANGE",
    "STRAIN_MEASURES",
    "MPS_FILTERS",
    "PVP_VARIANTS",
    "NODOUT_ACCEL",
    "NODOUT_RVEL",
    "NODOUT_COORD",
    "NODOUT_DISP",
    "NODOUT_VEL",
    "NODOUT_CHANNELS",
    "CHEST_DEFLECTION_CFC",
    "CHEST_POINTS_1",
    "CHEST_POINTS_4",
    "NODAL_QUANTITIES",
    "NODAL_COMPONENTS",
    "ELOUT_STRAIN",
    "ELOUT_STRESS",
    "ELOUT_SHELL_STRAIN",
    "SECFORC_FORCE",
    "SECFORC_MOMENT",
    "DAMAGE_A1",
    "DAMAGE_BETA",
    "DAMAGE_CONTACT_FORCE",
    "DAMAGE_HEAD_MASS",
    "DAMAGE_MASS",
    "DAMAGE_MODIFIER",
    "DAMAGE_RISK_AIS2",
    "DAMAGE_STIFFNESS",
    "DAMAGE_WINDOW_MS",
    "DamageResult",
    "damage",
    "damage_matrices",
    "damage_modifier",
    "damage_response",
    "damage_risk",
    "damage_window",
    "DamageSpec",
    "RiskCurve",
    "RISK_CURVES",
    "risk_curves",
    "risks",
]
