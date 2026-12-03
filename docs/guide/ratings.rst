Objective ratings
=================

``HBMToolbox.ObjectiveRatings`` answers a question the injury criteria cannot.
They say what the model predicted; this says whether the prediction may be
believed. That is settled by comparing simulated response curves against physical
tests -- and comparing them by eye is where two engineers reading one overlay
reach two conclusions. An objective rating replaces the judgement with a number
between 0 and 1.

Two metrics are implemented: **ISO/TS 18571** [ISO18571]_, the metric a Euro
NCAP virtual-testing dossier is graded on, and the **arc-length ellipse score** of
the OpenVT / HBM4VT validation catalogue (see `The catalogue's ellipse score`_). The generated API is under
:doc:`../api/ratings`.

.. code-block:: python

   import numpy as np
   from HBMToolbox import ObjectiveRatings
   from HBMToolbox.Tools import Binout

   test = np.loadtxt("sled_head_ax.csv", delimiter=",", unpack=True)
   binout = Binout("binout*")
   sim = (binout.read("nodout", "time"), binout.read("nodout", "x_acceleration")[:, 0])

   r = ObjectiveRatings.rate(test, sim, interval=(0.0, 120.0))
   print(r.summary())
   # iso18571 0.8412 [Good] -- corridor 0.8801, phase 0.9500, magnitude 0.8102,
   #   slope 0.7188 over [0, 120] (1201 samples)

What the number is made of
--------------------------

ISO/TS 18571 combines four sub-scores, each computed independently on 0..1:

.. math::

   R = 0.4\,Z + 0.2\,E_P + 0.2\,E_M + 0.2\,E_S

**Corridor** (:math:`Z`, weight 0.4) is CORA's [Gehre2009]_, and the only one that
compares the curves where they actually lie. Two corridors are laid around the reference curve,
an inner one of half width :math:`a_0 T_\mathrm{norm}` and an outer of
:math:`b_0 T_\mathrm{norm}`, where :math:`T_\mathrm{norm}` is the reference's
absolute extremum. A sample inside the inner corridor scores 1, one outside the
outer scores 0, and in between the score declines with exponent :math:`k_Z`;
:math:`Z` is the average over the interval. Because it is a point-by-point
comparison it is unforgiving of timing: a small phase error can wreck it, which is
exactly why the other three exist.

The remaining three come from EEARTH and each look at one way a curve can be
wrong, having first removed the others:

**Phase** (:math:`E_P`) shifts the CAE curve whole samples either way, up to 20 %
of the interval, and takes the shift that maximises the zero-normalised
cross-correlation. No shift needed scores 1; a shift at the limit scores 0.

**Magnitude** (:math:`E_M`) works on the shifted overlap, warps the two curves onto
each other with dynamic time warping so that remaining *timing* differences cannot
be charged to amplitude, and scores the L1 residual against a 50 % allowance.

**Slope** (:math:`E_S`) takes the same shifted overlap -- unwarped, so shape counts
-- differentiates both curves, smooths with a 9-point moving average, and scores
that residual against a 200 % allowance.

The overall rating falls in one of four bands: **Excellent** above 0.94, **Good**
above 0.80, **Fair** above 0.58, **Poor** at or below it.

Two things the rating does not tell you
---------------------------------------

.. _ratings-interval:

**The interval is not part of the standard.** ISO/TS 18571 defines how to rate two
signals over a given interval; which part of the signal to rate, and how to filter
it, are outside the document. This matters more than it sounds: two conforming
implementations can return different numbers for the same pair of curves purely by
disagreeing on where the event starts and ends. So pass ``interval=`` explicitly
wherever the answer has to be defensible, and read the interval back off the
result -- :class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` carries it, and
``summary()`` prints it, for exactly this reason.

:func:`~HBMToolbox.ObjectiveRatings.signals.automatic_interval` implements CORA's
own rule (first and last crossing of a threshold fraction of the reference
extremum, padded, with an optional trim of a flat oscillating tail) so a CORAplus
run can be reproduced. It is offered, not applied by default, and it is the one
part of this module that no reference result covers -- every case in the
standard's Annex A specifies its interval explicitly.

**The warping path is under-specified.** The standard prescribes "classical DTW"
with a squared local cost, which read literally is unconstrained. CORAplus 4.2.0
evidently constrains it: run unconstrained, :math:`E_M` departs from its published
Annex A results by up to 0.22, and no documented step pattern or slope constraint
accounts for the difference. A Sakoe-Chiba band of a tenth of the interval
reproduces those results to within 0.011. That band is the default because it is
the one that agrees with the reference implementation -- and it is *fitted*, not
read off a specification. ``dtw_band=None`` gives the literal reading instead.
Neither is claimed to be exact.

How far it has been verified
----------------------------

The metric was checked against all 15 signal pairs of the standard's Annex A --
five load cases (acceleration, angle, displacement, force, moment) times three CAE
variants, spanning Poor to Excellent -- using the sub-ratings CORAplus 4.2.0
[CORAplus]_ publishes for them. Measured deviations:

.. list-table::
   :header-rows: 1
   :widths: 40 30

   * - Quantity
     - Max. deviation
   * - phase shift (samples)
     - exact, all 15
   * - grade
     - exact, all 15
   * - corridor :math:`Z`
     - 0.0012
   * - correlation :math:`\rho`
     - 0.0017
   * - phase :math:`E_P`
     - 0.0035
   * - slope :math:`E_S`
     - 0.0041
   * - magnitude :math:`E_M`
     - 0.0105
   * - overall :math:`R`
     - 0.0023

The magnitude score is the loose one, for the reason above. The residual on the
other scores comes from two of the five Annex files carrying repeated timestamps,
which CORAplus resolves in some way its manual does not describe; on well-formed
data the agreement is closer.

The Annex A data is ISO material redistributed by PDB, so it is not vendored with
this library. ``tests/test_objective_ratings.py`` runs that comparison when
``HBMTOOLBOX_CORA_ANNEX`` points at an unpacked CORAplus
``examples/iso18571_example/data`` directory, and **skips** otherwise rather than
passing quietly on a comparison it never made. The reference values themselves are
recorded in that file either way.

Preparing the signals
---------------------

Both curves must sit on one grid over one interval, and
:func:`~HBMToolbox.ObjectiveRatings.signals.prepare` establishes that -- recording
what it had to change to get there, since a resampled curve is not the curve that
was measured. If the two already share a grid its samples are used untouched;
otherwise both are interpolated onto a common uniform grid and the result says so.
A repeated timestamp, which measured files do carry, is tolerated on a shared grid
and refused only when interpolation would have to make sense of it.

Filtering is the caller's. ISO/TS 18571 recommends a 10 kHz sampling rate and an
SAE J211 CFC 60 filter for acceleration;
:func:`~HBMToolbox.InjuryExtractor.filters.cfc_filter` applies it.

.. code-block:: python

   from HBMToolbox.InjuryExtractor.filters import cfc_filter
   from HBMToolbox.ObjectiveRatings import automatic_interval, rate

   sim_f = (t_sim, cfc_filter(t_sim, a_sim, cfc=60))
   test_f = (t_test, cfc_filter(t_test, a_test, cfc=60))

   r = rate(test_f, sim_f, interval=automatic_interval(t_test, a_test))
   if not r.complete:
       print("caveats:", "; ".join(r.notes))

Reading the result
------------------

:class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` carries the grounds for its
number, not just the number: the sub-scores with the weights they carried, the
interval and sample count behind them, and :attr:`~.Rating.notes` for anything
that had to be done to the signals. ``complete`` is true when there was nothing to
note -- the same contract :class:`~HBMToolbox.Tools.report.CheckReport` states for
the mesh checks, and for the same reason: silence must not read as a pass.

.. code-block:: python

   r = rate(test, sim, interval=(0.0, 120.0))
   r.value, r.grade                     # 0.8412, "Good"
   r["corridor"].value                  # 0.8801
   r["phase"].detail["shift"]           # 4  (samples the CAE leads by)
   r["magnitude"].detail["error"]       # the L1 residual behind E_M
   r.interval, r.n_samples              # what the number describes
   r.complete, r.notes                  # whether anything needed saying

The catalogue's ellipse score
-----------------------------

The load cases of the OpenVT / HBM4VT validation catalogue (Bouquet 1994
[Bouquet1994]_, Viano,
...) rate a simulated curve against the ARCGen [ARCGen]_ characteristic average of
the tests and its standard deviation. Both curves are scaled by the tests' mean
bounding box and resampled to 500 points by normalised arc length; a point scores
1 inside the 1-SD ellipse around its counterpart on the average, 0 outside the
2-SD ellipse, linearly between. The rating is the mean (``ES``) or, with dynamic
time warping along the arc length, the mean along the best path (``DALW``).

The library does not reimplement it. Every case ships the score in its own
``data/metadata/score_calculation.py``, and ``method="arcgen_ellipse"`` calls
*that* file -- the case's code on the case's data, so the numbers are the
notebook's, and a new version of the case brings its score with it. What the
library adds is the preparation the notebooks do around the call (NaN rows out,
every curve cut at the evaluation time with an interpolated end point,
:func:`~HBMToolbox.ObjectiveRatings.arcgen_ellipse.cut_at`) and a
:class:`~HBMToolbox.ObjectiveRatings.ratings.Rating`:

.. code-block:: python

   from HBMToolbox.ObjectiveRatings import rate

   case = "Loadcases/bouquet_1994-main"
   r = rate(test_curves, (t_ms, force_kN), method="arcgen_ellipse",
            arcgen=f"{case}/data/experiment/ARCGen_Data_Sternum_LS.csv",
            score_code=case, t_max=57.0)
   r.value                       # ES   (the notebook prints it rounded: 0.06)
   r["ellipse_dtw"].value        # DALW (0.50)

The simulated curve must already be aligned and in the tests' units -- for
Bouquet, ms and kN from the sample before the CFC180 force first reaches
0.01 kN. ``rate`` takes the list of test curves as its *test* argument: they set
the scaling.

Two things about the shipped code. It calls ``np.row_stack``, which NumPy 2
removed; the alias is set before the file is loaded. Its DTW needs ``dtwalign``
(``pip install dtwalign``, or the ``validation`` extra); without it only ``ES``
is computed and the rating's notes say so.

**The DTW score depends on a tie rule.** Where two steps of the warping path back
from the end cost the same, ``dtwalign`` takes the vertical one; preferring the
diagonal lowers the four Bouquet scores by about a tenth (0.50 to 0.40 for the
low-speed sternum case). The catalogue's reference values were made with
``dtwalign``, so they hold for that rule only.

*Verified:* the eight scores shipped with the Bouquet 1994 case (THUMS v4.1,
four setups, ``ES`` and ``DALW``) are reproduced to the two decimals the case
reports. ``tests/test_objective_ratings_arcgen.py`` runs that comparison when the
case is unpacked under ``Loadcases/`` and skips otherwise.

Adding a rating
---------------

The module is built to hold more than one. A new metric is a module that computes
a :class:`~HBMToolbox.ObjectiveRatings.ratings.Rating` and registers itself:

.. code-block:: python

   from HBMToolbox.ObjectiveRatings import Rating, SubScore, prepare, register

   def cora(test, cae, interval=None, **kw):
       pair = prepare(test, cae, interval)
       corridor = ...          # your sub-scores
       value = 0.5 * corridor + 0.5 * cross_correlation
       return Rating("cora", value, None, (SubScore("corridor", corridor, 0.5),
                                           SubScore("crosscorr", cross_correlation, 0.5)),
                     pair.interval, pair.time.size, notes=list(pair.notes))

   register("cora", cora)

:func:`~HBMToolbox.ObjectiveRatings.ratings.rate` then reaches it by name and
:func:`~HBMToolbox.ObjectiveRatings.ratings.methods` lists it. Registration
refuses to replace an existing name: a metric is an identity, and silently
swapping one would change what an already-recorded rating means.

The obvious next ones are **CORA** proper (the corridor score above combined with
a cross-correlation rating of progression, phase shift and size, on its own
weights) and **ISO/TR 9790**, the biofidelity rating, both specified in the same
CORAplus manual.
