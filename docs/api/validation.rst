Validation
==========

The load cases of a validation catalogue, as data. See :doc:`../guide/validation`.

.. automodule:: HBMToolbox.Validation

Catalogue files
---------------

.. automodule:: HBMToolbox.Validation.catalogue
   :members: read_objects, CatalogueObject, read_hbm_characteristics, HbmCharacteristics,
             read_master, MasterInfo, TIME_UNIT

A load case
-----------

.. automodule:: HBMToolbox.Validation.loadcase
   :members: LoadCase, ExperimentCurves

A run
-----

.. automodule:: HBMToolbox.Validation.report
   :members: evaluate, CaseReport

.. automodule:: HBMToolbox.Validation.run
   :members: evaluate_run, RunResult, Check

.. automodule:: HBMToolbox.Validation.signals
   :members: SignalSpec, signal_spec, catalogue_cfc, onset_index, align, levels_reached,
             level_values, first_nonzero_time, Level, BRANCHES, COMBINE, FILTERS

.. automodule:: HBMToolbox.Validation.strains
   :members: StrainSpec, RiskSpec, RiskResult, part_strains, fracture_counts,
             catalogue_percentile, window_slice

.. automodule:: HBMToolbox.Validation.reference
   :members: compare_reference, compare_risks, SignalComparison, RiskComparison,
             reference_file, read_reference

.. automodule:: HBMToolbox.Validation.units
   :members: convert, factor, model_unit, UNIT_SYSTEMS

Case files
----------

.. automodule:: HBMToolbox.Validation.config
   :members: read_config, load_case, builtin_cases, CaseConfig, CaseConfigError, CASES_DIR
