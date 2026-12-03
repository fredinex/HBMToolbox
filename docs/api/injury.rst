InjuryExtractor
===============

Injury criteria computed from LS-DYNA ``binout`` results. See
:doc:`../guide/injury` for what the criteria are and how to choose their options.

Extractor
---------

.. automodule:: HBMToolbox.InjuryExtractor.extractor
   :members: InjuryExtractor, Report, CsdmCache, MpsCache, PvpCache,
             SecforcCache, RibStrainCache

Specs
-----

.. automodule:: HBMToolbox.InjuryExtractor.specs
   :members:

Criteria
--------

.. automodule:: HBMToolbox.InjuryExtractor.criteria
   :members: hic, bric, damage, damage_response, damage_matrices,
             damage_risk, damage_modifier, damage_window, DamageResult,
             DAMAGE_STIFFNESS, DAMAGE_A1, DAMAGE_BETA, DAMAGE_MASS,
             DAMAGE_RISK_AIS2, DAMAGE_MODIFIER, DAMAGE_WINDOW_MS,
             DAMAGE_HEAD_MASS, DAMAGE_CONTACT_FORCE,
             csdm, csdm_history, mps_reduce, virtual_power,
             strain_rate, pvp, rib_fracture, larsson_rib_risk, weibull_rib_risk,
             poisson_binomial_pmf, endpoint_probabilities, resultant,
             principal_max_strain, max_principal_from_components,
             principal_extremes_from_components,
             abs_max_principal_from_components, principal_strain_measure,
             rib_risk_model,
             check_monotonic_time, check_uniform_time, UNIFORM_TIME_RTOL,
             HIC_ACCEL_RTOL,
             HicResult, BricResult, CsdmResult, MpsResult, PvpResult,
             RibFractureResult, SecforcResult, TibiaIndexResult,
             chest_deflection, ChestDeflectionResult, CHEST_POINTS_1,
             CHEST_POINTS_4, CHEST_DEFLECTION_CFC,
             NodalHistoryResult, signed_peaks, NODAL_QUANTITIES, NODAL_COMPONENTS,
             UnitSystem, LarssonCoeffs, WeibullCoeffs, RibRiskModel,
             KG_MM_MS, T_MM_S, BRIC_CRITICAL, MPS_FILTERS, PVP_VARIANTS,
             STRAIN_MEASURES,
             LARSSON_COEFFS, WEIBULL_COEFFS, RIB_WEIBULL_PRESETS, RIB_RISK_MODELS

Filters
-------

.. automodule:: HBMToolbox.InjuryExtractor.filters
   :members: cfc_filter

Plots
-----

.. automodule:: HBMToolbox.InjuryExtractor.plots
   :members: plot_hic, plot_bric, plot_damage, plot_damage_input, plot_csdm, plot_mps, plot_pvp, plot_ribfx,
             plot_secforc, plot_tibia_index, plot_chest_deflection,
             plot_nodal_history

Risk curves
-----------

.. automodule:: HBMToolbox.InjuryExtractor.risk
   :members: RiskCurve, RISK_CURVES, risk_curves, risks, bric_is_takhounts,
             BRIC_TAKHOUNTS_RAD_S, HIC_AIS3, BRIC_AIS4_MPS, BRIC_AIS4_CSDM,
             DAMAGE_AIS2

Occupants
---------

.. automodule:: HBMToolbox.InjuryExtractor.occupants
   :members:

Model-specific rib IRF
----------------------

.. automodule:: HBMToolbox.InjuryExtractor.rib_irf
   :members:

Cross sections
--------------

.. automodule:: HBMToolbox.InjuryExtractor.section
   :members:
