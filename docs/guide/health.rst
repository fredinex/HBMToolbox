Solver health
=============

The mesh checks ask whether a model is fit to run. This one asks whether a run
that already finished is fit to read.

Reaching termination is not the same as being sound. A model can run to the end
while generating energy at a contact, carrying a tenth of its internal energy as
hourglass, or standing on mass that was scaled in to hold the timestep up -- and
a HIC computed off that run looks exactly like a HIC computed off a good one.
Nothing downstream can tell the difference, which is why the check belongs before
the criteria rather than beside them.

:class:`~HBMToolbox.Tools.health.SolverHealth` reads ``glstat`` and ``matsum``
from the run's binout and applies the review everyone does by hand, in the same
fixed order. The generated API is at :doc:`../api/tools`.

.. code-block:: python

   from HBMToolbox.Tools import Binout, SolverHealth

   report = SolverHealth(Binout("binout*")).run()
   if report.warn():                 # prints nothing when sound and complete
       raise SystemExit(1)
   report.metrics["hourglass_fraction"]

What it looks at
----------------

.. list-table::
   :header-rows: 1
   :widths: 26 44 30

   * - Check
     - What it measures
     - Default limit
   * - energy balance
     - ``energy_ratio`` away from 1 -- energy created or lost
     - 10 %
   * - hourglass
     - peak hourglass against peak internal energy
     - 10 %
   * - part hourglass
     - the same per part, from ``matsum``
     - 10 % of the part's own
   * - sliding energy
     - peak ``|sliding|`` against peak internal energy
     - 10 %
   * - negative sliding
     - the *sign*: a contact generating energy
     - −10 %
   * - added mass
     - total percentage mass increase from mass scaling
     - 5 %
   * - added mass, growth
     - how much of it went in *after* the first state
     - 1 percentage point
   * - timestep collapse
     - ``min(dt) / dt[0]``, and the element controlling it
     - 0.5
   * - erosion
     - eroded energy against peak internal energy
     - 5 %

None of those limits is a standard. They are the numbers a crash analyst reaches
for, and a house rule may well be stricter --
:class:`~HBMToolbox.Tools.health.HealthLimits` is a frozen dataclass, so pass your
own:

.. code-block:: python

   from HBMToolbox.Tools import HealthLimits, SolverHealth

   strict = HealthLimits(hourglass_fraction=0.02, added_mass_percent=1.0)
   report = SolverHealth(binout, strict).run()

.. _health-window:

Judging one phase of a run
--------------------------

Every energy fraction above is measured against the **peak** internal energy,
which is the right normaliser for a single impact and the wrong one for a run
with distinct phases. A settling pass followed by a crash puts the peak in the
crash, and the settling pass is then judged against it: hourglass energy worth a
tenth of the settling pass's *own* internal energy shows up as a percent of the
crash's, and the check passes a phase that should have been flagged.

So the energy checks take a window, ``(t_start, t_end)`` in model time units, and
everything they read, normalise by and report is restricted to it:

.. code-block:: python

   settling = SolverHealth(binout, window=(0.0, 0.02)).run()
   impact = SolverHealth(binout, window=(0.02, None)).run()

``None`` at either end leaves that end where the run has it, and no window at all
-- the default -- is the whole run. :meth:`~HBMToolbox.Tools.health.SolverHealth.run`
takes one of its own, so a single reader can walk a run phase by phase::

   health = SolverHealth(binout)
   phases = [health.run(window=w) for w in ((None, 0.02), (0.02, None))]

Which checks it moves
~~~~~~~~~~~~~~~~~~~~~

The **energy** checks: energy balance, hourglass globally and per part, sliding
energy and its sign, erosion -- and ``peak_internal_energy`` itself, since it is
what the fractions are measured against. Eroded energy is cumulative, so over a
window it is what had eroded by the window's *end*, measured against that phase's
internal energy; what it is worth as a fraction is a question about a phase,
which is why it moves with the others.

**Added mass and the timestep do not.** They are statements about the run as a
whole -- the mass a window could report is the mass that had gone in by its end,
which is the total again -- so they keep reading the full history whatever the
window says. The energy balance is derived first and windowed after, for the same
reason: the ratio is referenced to what the *run* started with, and a window moves
where the worst deviation is looked for, not what unity means.

The per-part check is windowed against ``matsum``'s *own* time channel. The branch
carries its own output interval, so the states that bracket 20--60 ms in ``glstat``
are not the ones that bracket it in ``matsum``, and a window applied by state
number would be a different window on each branch.

What the report says about it
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:attr:`~HBMToolbox.Tools.health.HealthReport.window` holds the interval actually
covered -- the first and last state selected, not the interval as asked for --
with :attr:`~HBMToolbox.Tools.health.HealthReport.window_states` beside it, and
:meth:`~HBMToolbox.Tools.health.HealthReport.summary` names both. Read them
together: a window holding three states is a window drawn too tight, and the
metrics off it say little.

A window that no state falls in is not an error and not a pass. It is a
:ref:`skip <health-coverage>` per channel, so ``complete`` goes False and the
metrics are simply absent -- the same contract a channel the deck never asked for
gets. A channel that stops short of the time vector -- a run that died mid-write,
restarts concatenated -- cannot be placed in a window either, and is skipped with
that said; without a window it is still judged over everything it carries. A
window that is not two values, or that does not run forwards, is a ``ValueError``
from the constructor, where it is an error about the window rather than a check
that quietly found nothing in it.

:attr:`~HBMToolbox.Tools.health.HealthReport.curves` stays the **whole** run even
where the checks were windowed: what says whether the window was the right one is
what lies outside it.

Why the mass matters more than the timestep
-------------------------------------------

With mass scaling switched on the timestep is held constant *by construction*, so
a flat timestep says nothing at all and the collapse check never fires. The signal
moves to the mass -- and to *when* the mass went in, which a single percentage
cannot say.

Mass added at initialisation is a modelling choice: the deck asked for a minimum
timestep and the solver bought it. Mass still going in at 60 ms is elements
distorting until the solver has to scale them, which is a different fault
entirely. At the end of the run the two are the same number, which is exactly why
they are reported separately -- ``added_mass_percent_initial`` against
``added_mass_percent_growth``, with a finding of its own for the second. The
growth finding is timed at the *midpoint* of the growth rather than at its end:
the end is always the last state and says nothing about whether the mass arrived
in one event or all the way through.

:attr:`~HBMToolbox.Tools.health.HealthReport.added_mass_history` carries the whole
``(time, percent)`` curve, so a caller that wants to look at the shape can.

.. _health-curves:

The curves the numbers came off
-------------------------------

Every metric here is one number off a curve, and the curve is what says whether
that number is the whole story: a hourglass fraction of 9 % reached in the first
millisecond of contact and one climbing steadily to the end of the run are the
same metric and different models. So the report keeps the histories as well as
the figures it reduced them to.

:attr:`~HBMToolbox.Tools.health.HealthReport.curves` holds the global histories
the checks were computed from, keyed by quantity name, and
:meth:`~HBMToolbox.Tools.health.HealthReport.curve` reads one back as
``(time, values)``:

.. code-block:: python

   report = SolverHealth(binout).run()
   got = report.curve("hourglass_energy")
   if got is not None:
       time, hourglass = got

``curve`` returns ``None`` for both halves of "there is nothing to draw" -- the
channel was absent, or it was present but does not line up with the time vector.
A quantity the binout did not carry is simply missing from ``curves``, never
stored as a row of zeros, which is the rule the metrics follow too.
``energy_ratio`` is there even where the channel was absent and the check had to
derive it, because the derived ratio is the one the verdict came from; the skip
saying so is already on the report. A run that died mid-write, or restarts
concatenated, can leave one channel shorter than the rest, and the derivation
treats a ragged channel as an absent one: a ragged ``external_work`` is dropped
from the sum (the skip already says the ratio omits any term not output), and a
ragged kinetic or internal energy -- the two it cannot do without -- leaves the
ratio underived, with the energy-balance skip to say so. It is never added to an
array of a different length, which would take the whole check down with a
broadcast error and every other metric with it.

:attr:`~HBMToolbox.Tools.health.HealthReport.limits` carries the
:class:`~HBMToolbox.Tools.health.HealthLimits` the run was judged against, so a
report can be read -- or plotted against its own thresholds -- without the caller
having to still hold the :class:`~HBMToolbox.Tools.health.SolverHealth` that
produced it.

Why ``matsum`` earns its place
------------------------------

The global hourglass number is an average over the whole model, and an HBM is a
thousand parts. One part hourglassing badly is invisible in it -- which is exactly
the part you need to know about, because it is usually the one carrying the
criterion. So the per-part breakdown is read separately, and every part is judged:

* a part **carrying real energy** is judged on its own ratio, hourglass against
  its own internal energy;
* a part **below the energy floor** is judged on what its hourglass energy is
  worth to the *model*. Its own ratio would be two small numbers dividing into
  noise, but a stiff little part quietly hourglassing still matters, and dropping
  it would be the silence this whole design is against.

Both limits are settable; the floor is
:attr:`~HBMToolbox.Tools.health.HealthLimits.part_energy_floor`, one percent of
the model's peak internal energy by default.

.. _health-part-curves:

The parts you can see
~~~~~~~~~~~~~~~~~~~~~

A verdict that names a part is not much use if the part is the one thing you
cannot look at, and that was the per-part check's position: every other check
kept its history on :attr:`~HBMToolbox.Tools.health.HealthReport.curves`, and
this one reached a number and left nothing behind it. The argument for a curve is
the same one the other panels are built on -- a part at 11 % from the first
millisecond and one climbing there over the run are the same number and different
problems.

It cannot keep them all: an HBM is a thousand parts, and a thousand histories is
a slab of ``matsum`` hanging off a report that is otherwise a page of numbers. So
:attr:`~HBMToolbox.Tools.health.HealthReport.part_curves` keeps a bounded set --
a :class:`~HBMToolbox.Tools.health.PartCurves` holding the parts the verdict
*named*, worst first, then the largest by internal energy up to
:data:`~HBMToolbox.Tools.health.PART_CURVES` of them::

   curves = SolverHealth(binout).run().part_curves
   curves.n_drawn, curves.n_parts, curves.n_hidden
   part = curves.part(0)                 # id, internal, hourglass, limit, ...

Two questions in one list, and the order says which is which: a flagged part is
there because the check named it, and past the budget it is the *worst* flagged
ones that are kept rather than the first by id; the rest are the largest by
internal energy, which are where a problem would matter most if the thresholds
turned out to be generous, and what a reader compares the flagged ones against.
:attr:`~HBMToolbox.Tools.health.PartCurves.n_hidden` is what stops the set
reading as the model. Pass ``part_curves=0`` to keep none, or a larger number for
a model where eight is not enough.

Each part carries the **line the verdict drew for it**, as a number
(:attr:`~HBMToolbox.Tools.health.PartCurves.limit`) rather than as the rule that
produced it, because the rule is not the same for every part: one above the
energy floor is judged against its own internal energy and one below it against
the model's. That is what lets a drawing of these curves be a drawing of the
verdict rather than a second derivation of it —
:attr:`~HBMToolbox.Tools.health.PartCurves.by_own` says which rule applied.

The curves are windowed with the check and drawn against ``matsum``'s own time,
so what is drawn is what was measured. Where ``matsum`` carries no time channel
there are no part curves and no finding about it: a history that cannot be placed
in time is not one anything can draw, and that is no more a gap in coverage than
an absent channel is.

.. _health-coverage:

What the check did not look at
------------------------------

Every check above depends on a channel the deck had to ask for, and this is where
the report earns its keep. A deck with no ``*DATABASE_MATSUM`` produces a binout
with no per-part energies -- and "no part has an hourglass problem" is then a
statement about the deck, not about the model. Reporting it as a pass would be
the one answer a gate must never give.

So a missing channel is recorded as a :class:`~HBMToolbox.Tools.report.Skip` and
:attr:`~HBMToolbox.Tools.report.CheckReport.complete` goes False, exactly as for
the :doc:`mesh checks <checks>`:

.. code-block:: text

   solver health: 4001 state(s), ending at t=120 (2 skipped: channel not in the
     binout; branch not in the binout) -- OK
     measured:
       energy_ratio_final           1.0021
       hourglass_fraction           0.0181
       ...
     not covered by a binout: negative volumes, error termination (d3hsp / messag)

``ok`` and ``complete`` are separate questions and only both together mean the run
looks sound. :meth:`~HBMToolbox.Tools.health.HealthReport.warn` treats them that
way -- it stays silent only when the report is clean *and* whole.

:attr:`~HBMToolbox.Tools.health.HealthReport.metrics` carries the headline numbers
whether or not anything was flagged, because a report that says "sound" is more
use when it also says what the energy ratio actually was. Nothing that could not
be read is folded in there as a zero.

What a binout cannot answer
---------------------------

Two failures leave no usable trace in the channels read here: **negative volumes**
and **error terminations**. A run that died on a negative volume can leave a
binout whose every channel looks reasonable right up to the moment it stopped.
Both are in the run's message files -- ``d3hsp``, ``messag`` from an SMP run,
``mes0000``, ``mes0001`` ... (one per process) from an MPP run -- and
:func:`~HBMToolbox.Results.messages.read_messages` reads them:

.. code-block:: python

   from HBMToolbox.Results.messages import read_messages
   from HBMToolbox.Results.run import discover
   from HBMToolbox.Tools import Binout, SolverHealth

   files = discover("run_dir")
   messages = read_messages(files)          # d3hsp, messag and every mes*
   print(messages.summary())
   binout = Binout(str(files.directory / "binout*"))
   report = SolverHealth(binout, messages=messages).run()

.. code-block:: text

   run messages (d3hsp, mes0000, mes0001, mes0002, ... (5 files)): error
     termination 12/08/26 10:00:02 at t=0.19296, cycle 5857
     errors (2):
       40509 (STR+509) x2: negative volume in solid element # 474 cycle 5857 ...
     negative volumes (1):
       solid element 474 at cycle 5857, t=0.19296

Each numbered message also keeps the nodes, elements and parts its texts name,
every time it was written (``Message.mentions``: ``("node", 4711)``,
``("element:shell", 77)``, ``("part", 12)``; :func:`~HBMToolbox.Results.messages.mentions`
reads one text), so a program can show where a warning points in the model.

With ``messages`` the health report flags ``error_termination``, a missing
termination line (``no_termination``: the run was killed or is still running),
each ``negative_volume``, ``out_of_range`` forces or velocities (with their
nodes) and a solver ``nan``. Without it the summary names the
two failures as not covered, on every report, the clean ones included; that is
a limitation of what was passed, not a missing channel, so it is *not* folded
into ``complete`` -- which would then never be True. Messages passed for a run
that has no message file are a skip.

The reader takes only the lines whose form is the same across releases: the
termination line, the numbered ``*** Error`` / ``*** Warning`` blocks (grouped
by number, with their text), negative volumes, the node lists of out-of-range
forces and velocities, ``NaN detected``, the closing
``Problem time`` / ``Problem cycle`` and the last progress line. A line that
announces an error or a negative volume but does not parse is listed under
``unrecognised`` rather than guessed at. ``d3hsp`` repeats what ``messag``
says, so each message is counted once per family of files, the ``mes`` files
together. The part table and the timestep listing of ``d3hsp`` change layout
between releases and are not read.
