Validation load cases
=====================

The OpenVT / HBM4VT validation catalogue ships each load case as LS-DYNA master
decks, the test data, and a Jupyter notebook that evaluates a run's binouts with
Dynasaur. :mod:`HBMToolbox.Validation` evaluates such cases with one general
implementation; what makes a case *one* case is its **configuration file**
(TOML). The first case configured is **Bouquet et al. (1994)** [Bouquet1994]_
-- hub impacts on the sternum and the pelvis at low and high speed, four setups.

The cases are not part of the library: unpack one anywhere (here
``Loadcases/bouquet_1994-main``) and point the library at it. What a case
evaluates is read from its own files, so a new version of the case is picked up
without a change here.

What is built, and what is not yet
----------------------------------

* **Case files** (:mod:`~HBMToolbox.Validation.config`): one per case, shipped
  under ``HBMToolbox/Validation/cases/`` for the cases the library knows, or
  written anywhere for a new one -- see `A case file`_.
* **The case as data** (:class:`~HBMToolbox.Validation.loadcase.LoadCase`): the
  master deck and what it states (version, settling time), the objects the
  case's calculations name (nodes, contact, rib parts) from its Dynasaur
  definition files, the HBM's characteristics (unit system, mass, which ID file
  is its), the test curves as the notebook scales them, and the ARCGen corridor.
* **The score** -- the case's own ``score_calculation.py``, see
  :doc:`ratings` (`The catalogue's ellipse score`).
* **A run** (:func:`~HBMToolbox.Validation.run.evaluate_run`): the signals the
  case file names, read from the binout; the force aligned on its onset for the
  score; the deflection levels and the windows they close; the checks (duration,
  added mass) -- see `A run`_.
* **The check against Dynasaur** (:func:`~HBMToolbox.Validation.reference.compare_reference`,
  ``scripts/evalValidationCase.py --reference``): every signal against the
  notebook's output CSV of the same run.
* **Rib-fracture risk** (:mod:`~HBMToolbox.Validation.strains`): per rib the
  strain of the case's choosing, in the whole run and in each level window, the
  risk function at each age, the probabilities of 0, 1, 2, 3+ fractures -- see
  `Rib-fracture risk`_.
* **One call for a run** (:func:`~HBMToolbox.Validation.report.evaluate`): all
  of the above and the score, as a
  :class:`~HBMToolbox.Validation.report.CaseReport` -- a summary, ``report.json``
  and figures -- see `Evaluating a run`_.

A setup
-------

.. code-block:: python

   from HBMToolbox.Validation import load_case

   setups = load_case("bouquet_1994", "Loadcases/bouquet_1994-main")
   lc = setups["Sternum_LS"]
   lc.check_files()                   # [] -- every file and object is there
   lc.version, lc.settling_ms         # "v1.1.3", 350.0
   lc.settling_time, lc.min_duration  # 0.35, 0.40  -- in the model's time (s for THUMS)
   lc.role("contact")                 # HBM-to-hub-m: id 21000000, side "m"
   lc.role("spine_node").id
   tests = lc.tests()                 # four (n, 2) curves, ms and kN
   r = lc.rate(sim_force)             # the case's score, cut at 57 ms

``sim_force`` is the simulated contact force, ``(time, value)`` in ms and kN,
aligned as the notebook aligns it: from the sample before the CFC180 force first
reaches :attr:`~.LoadCase.force_threshold` (0.01 kN), time and force taken
relative to that sample.

The same setup is evaluated with another HBM by naming its characteristics file
(``load_case(..., hbm="VIVA+_50F")`` for ``HBM_characteristics_VIVA+_50F.csv``);
the model's IDs then come from the ID file that row names, and times are in its
unit system.

A case file
-----------

Everything the case's notebook sets by hand goes into the file; everything the
case's own files say (ids, settling time, version, test data) is read from them.
The file for Bouquet 1994, shortened:

.. code-block:: toml

   [case]
   name = "bouquet_1994"
   default_hbm = "THUMS_v4.1_50M"
   id_files = ["00_Bouquet_env_ID.def", "00_Bouquet_hub_ID.def"]
   min_loading_ms = 50.0

   [objects]                           # roles -> names in the definition files
   contact = "HBM-to-hub-m"
   impactor_node = "Hub"
   spine_node = "N_VERT_Bouquet_1994"
   ribs = "Ribs_Cort"

   [defaults]                          # every setup, unless it sets its own
   master = "00_Master_Hub_{setup}.k"
   arcgen = "ARCGen_Data_{setup}.csv"
   force_threshold = 0.01

   [defaults.tests]
   file = "Test_data_{region}_{speed}_Force_Curves.csv"
   time_scale = 1000.0
   value_scale = 0.01

   [setup.Sternum_LS]
   region = "Sternum"
   speed = "LS"
   tests = { count = 4 }
   t_max = 57.0
   criteria = ["chest_deflection", "ribs"]

Braces name any key of the setup (``{setup}`` is its name). Tables merge key by
key, so a setup's ``tests = { count = 4 }`` keeps the defaults' file and scales.
Unknown keys in ``[case]`` and ``tests`` are errors, a typo included; the full
format is in :mod:`~HBMToolbox.Validation.config`. A new case is a new file --
``read_config("path/to/case.toml")`` -- and needs no code, as long as it is
evaluated the way the configured cases are.

The roles under ``[objects]`` are what the evaluation asks for; a case names the
objects that play them in its own definition files. ``check_files()`` reports a
role whose object is not defined.

Evaluating a run
----------------

.. code-block:: python

   report = lc.evaluate("runs/sternum_ls")
   print(report.summary())       # checks, score, levels, risks, notes
   report.ok                     # every check passed, nothing noted, score complete
   report.write("out/Sternum_LS")
   # report.json, score.png (the force against the tests and the ARCGen corridor),
   # energies.png, risks.png (fracture counts per age, whole run)

or for every setup of a case from the command line::

   python scripts/evalValidationCase.py bouquet_1994 Loadcases/bouquet_1994-main --out out

``report.json`` holds the checks, the score (ES, DALW), the onset, the levels
and their windows, every risk result with its per-part strains, each signal's
unit, peak and end time, and the notes. The curves themselves stay out of it;
the figures show them.

A report that is not ok is written all the same: a figure whose data is missing
(the score figure without the test curves) is left out, and ``report.json``
names it under ``figure_errors``.

The DTW score (DALW) needs ``dtwalign`` (``pip install HBMToolbox[validation]``).
Without it the plain score is computed and the rating notes that DALW was not:
the report is then not ok, unless the DTW score was not asked for
(``lc.evaluate(..., dtw=False)``).

A run
-----

.. code-block:: python

   run = lc.evaluate_run("runs/sternum_ls")     # a binout, or a directory of binout*
   run.checks          # duration: 0.4199 s >= 0.4 - 1 ms; added mass 0.245 % < 5 %
   run.score_curve     # (n, 2) ms / kN from the sample before the onset
   run.levels          # 35, 40, ... mm reached, each with the end of its window
   run.window_start    # where the unfiltered contact force first is not zero
   lc.rate(run.score_curve)

What is read, and how, is the case file's ``[signals]``: the branch, the object
by role, the components and how they combine (``resultant``, ``sum``,
``distance`` between two nodes), whether the signal is taken relative to its
first value and signed, and its filter. ``[score]``, ``[levels]`` and
``[checks]`` say which signals the alignment, the levels and the checks use; a
signal with ``when = "<criterion>"`` is read only for setups that list it
(Bouquet's chest compression: the sternum setups).

**The filter.** ``filter = { cfc = 180, method = "catalogue" }`` is what the
notebooks get from Dynasaur, and it was checked against the CFC180 contact
forces shipped with Bouquet 1994: identical to 1e-14 of the peak. It is the SAE
J211 Butterworth forward and backward on the signal extended 10 ms either side
-- and its result is **one sample early** (the value at sample *k* is the
filtered value of sample *k + 1*). At Bouquet's 0.1 ms output interval that is
0.1 ms, and the peak force of the shipped THUMS runs differs from a correctly
aligned filter by 1.3 to 2.5 %. ``method = "j211"`` is the library's own,
aligned filter, for an evaluation that need not match the catalogue's.

**On a machine with the runs**, run the case's notebook on a run and then::

   python scripts/evalValidationCase.py bouquet_1994 Loadcases/bouquet_1994-main \
          --setup Sternum_LS --reference

It evaluates the run with the library and compares each signal the case file's
``[reference]`` maps with the column of the notebook's
``Dynasaur_diagram_output_<HBM>.csv`` -- the largest difference relative to the
reference's peak, ``DIFF`` above ``--tolerance`` (1e-6) -- and each risk result
whose ``[risk]`` table names a reference column with that column
(:func:`~HBMToolbox.Validation.reference.compare_risks`).

What the case file maps is a comparison asked for, and one not made fails. A
signal the run lacks, a column the file lacks, a run and a reference of
different length, a time axis shifted by more than the tolerance (relative to
the reference's end time), a risk result missing for an age and window the
case file asks for, and a level the reference reached and the run did not each
give a ``DIFF`` row. Only a signal that does not apply to the setup (``when``)
is left out.

Rib-fracture risk
-----------------

.. code-block:: python

   run.risk("larsson2021", 50)              # the whole run, age 50
   run.risk("larsson2021", 50, step=3)      # the window up to the third level
   r.counts                                 # P(0), P(1), P(2), P(3+)
   r.part_strain, r.part_risk               # per rib

The case file says how: ``[strains.<name>]`` turns a part group's shell
strains into one value per part -- ``measure`` (``tension``: the largest
principal strain; ``overall``: the larger magnitude of the largest and the
smallest), ``integration_point`` (``max`` / ``mean`` / ``min`` over the two
surfaces), ``element`` (``max``, or ``percentile`` with ``percentile = 0.95``)
-- and ``[risk.<name>]`` names the risk function (``larsson``, with the
library's coefficients or given ones, or ``weibull`` with ``alpha``,
``beta_0``, ``beta_1``), the ages, the fracture count (``fractures = 3``: P(0)
to P(2) and P(3+)), the windows (``run``, ``levels``) and the reference column
to compare with.

The reductions are the catalogue's (Dynasaur's), so the numbers can be compared
with its output; they are not all what their names suggest:

* elements belong to the part their ``elout`` ``mat`` entry names -- no deck is
  read;
* the two shell surfaces are reduced *per principal component* before the
  components are compared, so with ``overall`` the compressive strain enters
  only at the less compressed surface (+0.010 / -0.030 on one side and
  +0.004 / -0.002 on the other count 0.010, not 0.030);
* a window runs from the first sample at or after its start to the last at or
  before its end, that last one excluded -- the whole run too;
* the percentile is the element at index ``ceil(p n)`` of the sorted list,
  without interpolation: a rib of 20 elements gets its maximum.

A part of the group without a strain in a window (no element of it in
``elout``) gives no risk for that window, only a note naming the part: a
fracture count over fewer ribs than the case's is not its risk.

For Bouquet the case file carries the notebook's default, **Larsson (2021)** on
the per-rib maximum of the tensile strain, and its alternative, **Forman (2022)**
3+ on the 95th percentile of the ``overall`` strain. Forman's erratum says its
functions were fitted on the 100th percentile; the case file follows the case,
and a file of one's own may set ``element = "max"``.

The files a case ships
----------------------

:mod:`~HBMToolbox.Validation.catalogue` reads the three kinds and nothing else:

* :func:`~HBMToolbox.Validation.catalogue.read_objects` -- Dynasaur definition
  files (JSON, an ``OBJECTS`` list). A contact id carries the side the case reads
  in ``rcforc`` as a suffix (``"21000000m"``); a part group may be an
  ``id_range``. A name defined twice is an error, since the calculations refer to
  objects by name.
* :func:`~HBMToolbox.Validation.catalogue.read_hbm_characteristics` -- the
  ``;``-separated row of ``HBM_characteristics_<HBM>.csv``.
* :func:`~HBMToolbox.Validation.catalogue.read_master` -- the ``Version:`` line
  and the fixed-width ``*PARAMETER`` values of a master deck, from the file
  itself: its includes (the HBM) need not be there to evaluate a run.
