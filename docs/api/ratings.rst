ObjectiveRatings
================

How well a simulated response curve matches a measured one. See
:doc:`../guide/ratings` for what the sub-scores mean, how far the metric has been
verified, and the two places the standard leaves under-specified.

Package
-------

.. automodule:: HBMToolbox.ObjectiveRatings

Ratings and the registry
------------------------

.. automodule:: HBMToolbox.ObjectiveRatings.ratings
   :members: Rating, SubScore, rate, register, methods

Signal preparation
------------------

.. automodule:: HBMToolbox.ObjectiveRatings.signals
   :members: Prepared, prepare, automatic_interval

The catalogue's ellipse score
-----------------------------

.. automodule:: HBMToolbox.ObjectiveRatings.arcgen_ellipse
   :members: arc_length_ellipse, cut_at, score_file, load_score_module, SCORE_FILE, NO_DTW

ISO/TS 18571
------------

.. automodule:: HBMToolbox.ObjectiveRatings.iso18571
   :no-index:
   :members: iso18571, corridor_score, phase_score, magnitude_score, slope_score,
             grade, A0, B0, K_Z, EPS_P, K_P, EPS_M, K_M, EPS_S, K_S, WEIGHTS,
             DTW_BAND, GRADES
