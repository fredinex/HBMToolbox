Injury criteria
===============

``HBMToolbox.InjuryExtractor`` turns LS-DYNA results into the injury metrics used
in Human-Body-Model assessment. Two layers:

* :mod:`~HBMToolbox.InjuryExtractor.criteria` -- the criteria as **pure functions
  on numpy arrays**, with no knowledge of a binout, so they can be unit-tested and
  reused directly;
* :class:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor` -- pulls the right channels
  from a :class:`~HBMToolbox.Tools.binout.Binout` (and, where volumes or element
  selections are needed, a :class:`~HBMToolbox.DynaParser.model.deck.Deck`) and
  applies them.

The generated API is under :doc:`../api/injury`.

.. code-block:: python

   from HBMToolbox.Tools import Binout
   from HBMToolbox.DynaParser import read
   from HBMToolbox.InjuryExtractor import InjuryExtractor

   inj = InjuryExtractor(Binout("binout*"), deck=read("model.k"))
   print(inj.hic(node_id=100001).value)
   print(inj.csdm(part_ids=[700], threshold=0.25).fraction)

Two families of criteria run through this module, and the difference is worth
holding on to. **Kinematic** criteria (HIC, BrIC) are computed from the motion of
a single point -- they are cheap, they work on a crash-test dummy as well as on an
HBM, and they are surrogates: they infer injury from how the head moved, not from
what happened in the tissue. **Tissue-level** criteria (CSDM, MPS, PVP, rib
fracture) read the strains and stresses inside the model itself. They are what an
HBM is *for* -- but they are only as good as the material model and the mesh under
them, and they are mesh-sensitive in a way the kinematic ones are not.

The criteria
------------

HIC -- Head Injury Criterion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Background.** The oldest of them, and still the regulatory one. HIC descends
from the Wayne State Tolerance Curve [Lissner1960]_ -- experiments relating head
acceleration pulses to skull fracture and concussion -- via the Gadd Severity Index
[Gadd1966]_, and reached its present sliding-window form with [Versace1971]_. The
curve showed that a *short, hard* pulse and a *long, soft* one can be equally
injurious, so the criterion weights the mean acceleration over an interval by its
duration, with the empirical exponent 2.5 taken from the tolerance-curve fit. HIC
is correlated with **skull fracture and focal head injury**.

**What is computed.** The maximum over every interval :math:`[t_1, t_2]` no longer
than the window :math:`\Delta t`:

.. math::

   \mathrm{HIC} \;=\; \max_{\substack{t_1 < t_2 \\ t_2 - t_1 \,\le\, \Delta t}}
   \left[\, (t_2 - t_1) \left( \frac{1}{t_2 - t_1}
   \int_{t_1}^{t_2} a(t)\, \mathrm{d}t \right)^{\!2.5} \,\right]

where :math:`a(t)` is the resultant acceleration **in g** and the leading duration
is **in seconds**. The window is 15 ms by default (HIC15); pass ``window=36`` for
HIC36. The acceleration is the resultant of the three *translational* components of
a head-CG node in ``nodout``,

.. math::

   a(t) = \sqrt{a_x(t)^2 + a_y(t)^2 + a_z(t)^2}

so **HIC is blind to rotation** -- which is exactly why BrIC exists.

.. code-block:: python

   res = inj.hic(node_id=100001, window=15.0, cfc=1000)
   res.value, res.t1, res.t2      # the value and the maximising interval

**In practice.** Head acceleration is normally CFC 1000 filtered before HIC is
taken (``cfc=1000``, [SAEJ211]_). The *order* matters and is not a detail: J211
filters the three **components** and forms the resultant from the filtered ones.
A resultant is a norm, so the two orders are not interchangeable -- taking it
first pushes the raw channel noise through a square root, which turns a
zero-mean fluctuation into a positive one, and the filter then smooths that bias
instead of removing it. The error is always *upward* and grows with how noisy
the raw channels are: on nodal accelerations straight out of a binout, enough to
move HIC by tens of percent. ``inj.hic(..., cfc=1000)`` does it in the right
order; if you filter by hand, filter each component and call
:func:`~.criteria.resultant` afterwards.

**Between samples.** The record is taken as linear between its samples. Besides
the intervals from sample to sample, the search tries every interval of the full
window length that starts or ends on a sample and has its other end between two
(the integral there is exact for a linear record), so a coarse record is not rated
over shorter windows than it has: a constant pulse sampled every 4 ms still gets
its 15 ms. Intervals with both ends between samples are not searched; at the
10 kHz and more that J211 asks for, that makes no difference worth naming.

**What it refuses.** HIC is defined on a non-negative resultant over a rising
time vector, and both are checked rather than assumed, because the search
absorbs a violation of either into a smaller number instead of failing. A signed
or non-finite channel raises (``abar ** 2.5`` of a negative mean is a ``NaN``,
and a ``NaN`` loses every comparison in the search, so those intervals are
silently dropped and the remaining ones win it); so does a time vector that
steps backwards, which a restart concatenated into the same binout produces --
:func:`numpy.searchsorted` returns an index for an unsorted vector too, and the
window is then simply the wrong length. Undershoot from zero-phase filtering a
true resultant is real and tiny, so anything within ``HIC_ACCEL_RTOL`` of zero
is read as that and clipped.

*Example limit values.* Two are in common use, one per window:

* **HIC15 = 700** -- the FMVSS 208 / US-NCAP injury assessment reference value for
  the mid-size male [Eppinger1999]_.
* **HIC36 = 1000** -- the older long-window limit, still the Head Performance
  Criterion of UN R94 frontal impact (and pre-1998 FMVSS 208).

The rating scale and the AIS3+ risk curve are calibrated for HIC15. A HIC36 is
read against the same bands and curve for orientation only (FMVSS 208 limits HIC36
to 1000).

Both are *dummy* reference values: treat any threshold as belonging to the dummy
or model it was derived on, and scale it for other occupant sizes rather than
reusing 700/1000 blindly. The result carries ``t1``/``t2``, so you can see
*which* part of the pulse produced it -- a HIC dominated by a 2 ms spike is usually
a modelling artefact, not an injury.

*How a value is read.* A review usually places the number on a scale rather than
against a single line:

============  =========================
HIC           reads as
============  =========================
≤ 300         very good
300 -- 700    acceptable (700 included)
700 -- 1000   critical (1000 included)
> 1000        not permissible
============  =========================

The two inner bounds are the regulatory numbers above; the outer ones are
convention. Show the whole scale beside the value, with the band it fell in
picked out, and treat the bounds as *parameters of the evaluation*: start at the
numbers above and let them be changed like any other, because the caveat above
is the one that matters -- a scale belongs to the model it was derived
on, and a band qualifies a number rather than certifying a model.

BrIC -- Brain Injury Criterion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Background.** Rotational motion, not linear acceleration, is what shears the
brain -- and HIC cannot see it. BrIC [Takhounts2013]_ closes that gap: it is a
kinematic criterion built from the **peak angular velocity** about each head axis,
normalised by a critical value per axis, and it was fitted against the tissue-level
responses (CSDM, MPS) of the SIMon and GHBMC brain models. It targets **diffuse
brain injury** (DAI, concussion).

**What is computed.**

.. math::

   \mathrm{BrIC} \;=\; \sqrt{
     \left(\frac{\omega_{x,\max}}{\omega_{xC}}\right)^{\!2} +
     \left(\frac{\omega_{y,\max}}{\omega_{yC}}\right)^{\!2} +
     \left(\frac{\omega_{z,\max}}{\omega_{zC}}\right)^{\!2}}
   \qquad
   \omega_{i,\max} = \max_t \left| \omega_i(t) \right|

with the critical values :math:`\omega_{iC}` from
:data:`~HBMToolbox.InjuryExtractor.criteria.BRIC_CRITICAL` -- the Takhounts
50th-percentile :math:`(66.25,\, 56.45,\, 42.87)` rad/s, held in the code as rad/ms
for the kg-mm-ms system. A peak equal to its critical value on one axis alone gives
:math:`\mathrm{BrIC} = 1`.

.. code-block:: python

   res = inj.bric(node_id=100001, cfc=60)
   res.value, res.omega           # the value and the three histories

**In practice.** Note it uses the **peaks**, not the histories in phase -- the
three axes need not peak at the same instant. Angular velocity is normally
filtered (CFC 60 or 180).

Because the peaks arrive at particular instants, the criterion is also a series:
:func:`~HBMToolbox.InjuryExtractor.criteria.bric_history` gives BrIC computed
over everything up to each state, which rises, never falls, and ends on the
value of the whole run. It is what says *when* the criterion was decided -- one
step per axis reaching a new peak, and a flat stretch for the part of the run
that no longer changes the answer, and it belongs beside the three velocity
histories it came from.

*Example limit value.* **BrIC = 1.0** is the natural reference: it is the point
where the peak angular velocities reach the critical values, so anything above 1
has at least one axis over its tolerance. [Takhounts2013]_ maps BrIC to injury
probability through AIS risk curves rather than a single pass/fail number, so read
1.0 as a normalised reference and the risk curve for the actual probability at a
given AIS level -- consumer-test protocols (US NCAP, Euro NCAP) set their own
BrIC performance limits in that band.

*How a value is read.* As for HIC, orientation values rather than a pass/fail
line:

=============  ===========================
BrIC           reads as
=============  ===========================
≤ 0.5          very good
0.5 -- 0.7     good (0.7 included)
0.7 -- 1.0     critical (1.0 included)
> 1.0          high injury risk
=============  ===========================

1.0 is the only one of these with a derivation behind it (the peak angular
velocities reaching their critical values); the rest is how a result is spoken
about. Read the AIS risk curves for an actual probability. As for HIC, these
bounds are where an evaluation starts and not where it has to stay.

BrIC is a surrogate: if you have a brain model, the tissue criteria below say
more, and BrIC is what you report alongside them for comparability with dummy
tests.

DAMAGE -- Diffuse Axonal Multi-Axis General Evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Background.** A three-degree-of-freedom mass-spring-damper standing in for the
brain inside the skull, driven by the head's angular acceleration
[Gabler2019]_. Euro NCAP adopted it for the driver's head assessment from 2023
[TB035]_, and it is the kinematic criterion that belongs most naturally in an HBM
tool: its risk curves were fitted against maximum principal strain from a human
FE model, so it is a *surrogate for strain* rather than a surrogate for injury
statistics.

**What it adds over BrIC.** BrIC is three peak angular velocities; a pulse's
shape is invisible to it. DAMAGE integrates the whole history through a system
with its own natural frequencies (22, 24 and 29 Hz) and damping (40--55 % of
critical), so a short sharp pulse and a long soft one with the same peak
velocity give different answers -- which is the thing BrIC cannot see. The model
also couples x with z, so an oblique impact is not the sum of three independent
ones.

.. math::

   [M]\ddot{\delta} + [C]\dot{\delta} + [K]\delta = [M]\ddot{u},
   \qquad
   \mathrm{DAMAGE} = \beta \max_t \lVert \delta(t) \rVert

with :math:`\ddot{u}` the applied angular acceleration, :math:`[C] = a_1 [K]`
and the constants of [TB035]_ section 2.1.5.

**The model, term by term.** It is worth reading the equation as the physical
object it is, because every constant in it has a reason and none of them scales
with your deck.

*The three degrees of freedom* are not translations. :math:`\delta` is the
relative displacement of a lumped brain mass with respect to the skull, one
component per rotational axis of the head -- so :math:`\delta_x` answers to
rotation about x, and the criterion is the peak *magnitude* of the vector, not
of any one axis.

*The right-hand side is a base excitation.* :math:`[M]\ddot{u}` is the inertial
loading the skull's rotation imposes on the mass; the model is driven by the
head's angular **acceleration**, and the brain's motion is what lags behind it.
This is why a constant angular velocity -- however large -- scores nothing,
and it is the structural difference from BrIC.

*The mass is unity* (1 kg per axis, :data:`~.criteria.DAMAGE_MASS`). That is a
normalisation, not a measurement, and it is what makes the stiffnesses readable:
with :math:`[M] = [I]`, the eigenvalues of :math:`[K]` are the squared natural
frequencies directly, giving **21.6, 24.4 and 29.3 Hz**. The diagonal terms come
out at 21.7, 24.4 and 29.3 Hz on their own, so the x--z coupling moves the modes
by about a tenth of a hertz -- small in the frequencies, which is not the same
as small in the response.

*The stiffness is a spring network, not a fitted matrix.*
:data:`~.criteria.DAMAGE_STIFFNESS` is six spring rates
:math:`(k_{xx}, k_{yy}, k_{zz}, k_{xy}, k_{yz}, k_{xz})` in N/m, and
:func:`~.criteria.damage_matrices` assembles them the way [TB035]_ writes it --
each diagonal term carries its own axis plus the couplings leaving it, each
off-diagonal term is minus the coupling between the two:

.. math::

   [K] = \begin{bmatrix}
     k_{xx}+k_{xy}+k_{xz} & -k_{xy} & -k_{xz} \\
     -k_{xy} & k_{xy}+k_{yy}+k_{yz} & -k_{yz} \\
     -k_{xz} & -k_{yz} & k_{xz}+k_{yz}+k_{zz}
   \end{bmatrix}

Symmetry is a consequence of that construction rather than something imposed on
it. Only :math:`k_{xz}` is non-zero among the couplings, which is the whole of
the model's cross-axis behaviour and a sharper statement than "it couples x with
z": **a pure-y pulse stays on y, and a pure-x pulse does not**. That asymmetry
is testable, and is what the module's own doctest checks.

*The damping is stiffness-proportional*, :math:`[C] = a_1[K]` with
:math:`a_1 = 5.9148\,\mathrm{ms}` (:data:`~.criteria.DAMAGE_A1`; [TB035]_ gives it
in ms, the code holds it in seconds). Stiffness-proportional damping is
:math:`\zeta_i = a_1 \omega_i / 2`, so it necessarily *rises* with mode
frequency: **40 %, 45 % and 55 % of critical** on the three modes. Well damped
throughout, which is what lets the integrator below be undemanding, and the
reason the response settles rather than ringing on after the pulse.

*Beta is a units-carrying scale factor*, :math:`\beta = 2.9903\ \mathrm{m}^{-1}`
(:data:`~.criteria.DAMAGE_BETA`), turning a peak displacement in metres into the
dimensionless criterion.

**How it is integrated.** :func:`~.criteria.damage_response` solves the system
with Newmark average-acceleration (:math:`\gamma = 1/2`, :math:`\beta = 1/4` --
not the criterion's beta), which is *unconditionally stable*. That is the
deliberate choice: the sample rate is whatever the binout happens to have been
written at, and an explicit scheme would impose a stability limit on a number
the analyst chose for other reasons. Since the fastest mode is around 30 Hz and
the system is well damped, the integration error at any rate a crash run is
sampled at sits far below the difference between two meshes. A non-uniform time
vector is handled by rebuilding the effective stiffness when the step changes,
rather than by resampling behind the caller's back; a vector that does not
strictly increase is refused, since the integration would otherwise divide by a
zero step.

**The input chain.** What the protocol asks for and what the code does, end to
end: the head node's three rotational-velocity channels are read from
``nodout``, each is CFC 60 filtered *per channel*, they are differentiated to
angular acceleration by central differences, converted to rad/s², and fed in as
:math:`\ddot{u}`. :func:`~.criteria.damage` takes the **velocity**, not the
acceleration, because that is what [TB035]_ prescribes and what the binout holds;
the differentiation is its own, the filtering is the caller's, and
:class:`~.extractor.InjuryExtractor` supplies it.

.. code-block:: python

   from HBMToolbox.InjuryExtractor import InjuryExtractor, damage_window

   inj = InjuryExtractor(binout)
   result = inj.damage(node_id=100001)
   result.value, result.risk_ais2, result.modifier

The result carries the model's whole answer rather than only its maximum, which
is what makes a DAMAGE reviewable instead of merely quotable:

.. code-block:: python

   result.magnitude      # |delta(t)| * beta -- its peak IS the criterion, so
                         # this plots straight against the 0.42 / 0.47 lines
   result.displacement   # (n, 3) relative displacement, per axis
   result.alpha          # (n, 3) angular acceleration in rad/s^2 that drove it
   result.t_peak         # when the criterion was decided
   result.window         # the interval actually evaluated, when one was given

Reading ``displacement`` per axis is the quickest way to see *which* rotation
produced the number, and ``t_peak`` against the pulse says whether it was the
primary impact or something later.

**Units are the trap here.** The model is defined in SI (kg, N/m, s) and none of
it scales with the deck, so the angular velocity -- rad per *model* time unit --
has to be converted as well as differentiated. Miss the second half of that and
every kg-mm-ms DAMAGE comes out a thousand times small, which reads as a
well-restrained occupant rather than as a bug. :func:`~.criteria.damage` takes
``time_unit`` for exactly this and the extractor passes the unit system's.

**Filtering.** ``cfc`` defaults to **60** here and to ``None`` everywhere else in
the extractor, because [TB035]_ prescribes CFC 60 for this criterion and because
a derivative of an unfiltered velocity is mostly noise.

**The calculation window.** Euro NCAP evaluates DAMAGE ([TB035]_ section 2.4)
from T0 to at most 200 ms,
cut short if a secondary head contact happens first -- detected from the external
force on the head, :math:`F = -m_\mathrm{head} a_x + F_{\mathrm{neck},x}`,
falling below -500 N. This matters because the criterion is a *peak*: without the
window, a head bouncing off the interior late in the run contributes its second
impact. :func:`~.criteria.damage_window` computes the interval; passing it is
opt-in, and the default rates the whole history, which is not the protocol. The
window restricts where the peak is read, not what drives the model: the brain
model is integrated from the first sample, so a window opening after T0 still
starts from the displacement and velocity the head has built up by then.

.. code-block:: python

   from HBMToolbox.InjuryExtractor import damage_window

   window = damage_window(time, head_accel_x, neck_upper_fx)   # m/s^2, N
   result = inj.damage(node_id=100001, window=window)
   result.window          # what was actually evaluated, after clipping

The extractor can find the window from the run itself.
``inj.damage(node_id, euroncap_window=True, neck_section=..., head_mass=...)``
reads the head node's x acceleration (``nodout``, converted to m/s^2 through the
unit system's *g*) and the x force of the upper-neck cross-section (``secforc``,
converted to N), filters both at ``neck_cfc`` (default 1000, the class
[TB021]_ section 2.2 gives THOR's head acceleration and upper-neck forces alike), and rates
over the window it finds; ``window`` is then ignored. A missing
``neck_section`` or ``head_mass`` is a ``ValueError``; there is no default mass.
``result.window`` and ``result.window_basis`` (``"euroncap 200 ms"``,
``"euroncap contact"`` or ``"euroncap run end"``) say what was used and why it
ended. The window lies where both channels were written: when ``secforc`` ends
before the run and the 200 ms, the window ends with it and the basis is
``"euroncap neck force end"`` -- incomplete, since past it a contact cannot be
told (the report says so). The same switch is :class:`~HBMToolbox.InjuryExtractor.DamageSpec`'s
``euroncap_window``. [TB035]_'s x is the head's **local** x: nodout accelerations
are global unless the node's output is in a local system, and a section force is
in the section's own system, so make sure both are the head-fixed axes, or the
contact is judged along the wrong axis. In the injury evaluator this is the
*Calculation window* choice of a DAMAGE evaluation (*Euro NCAP TB 035*), which
asks for the upper-neck section and the head mass, hides the *Window from / to*
times, and names the window used ("window 0-43.2 ms (head contact)") on the page,
in the summary and in the report.

Two things about it are worth knowing before quoting a windowed number. The
defaults are **THOR's**: a 4.2 kg head (:data:`~.criteria.DAMAGE_HEAD_MASS`) and
the upper-neck load cell the force comes from. On an HBM both are properties of
the model rather than of the protocol -- the head mass is a
:class:`~HBMToolbox.Tools.mass.MassProperties` query over the head parts, and
the neck force wants a ``*DATABASE_CROSS_SECTION`` through the upper neck -- so
pass ``head_mass=`` and read the force from that section rather than accepting
the dummy's. And the rule is *first crossing wins*: the window ends at the first
state where the external force drops below the limit, so a numerically noisy
neck force can end it early. Plot the force against the limit before trusting a
window much shorter than 200 ms.

**The risk curve.** :func:`~.criteria.damage_risk` gives the AIS2+ probability.
[TB035]_ section 2.3 writes it as
:math:`1 - \exp(-\exp(\tfrac{1}{b}\ln(Dd + c) - \tfrac{a}{b}))`; with
:math:`\exp(a)` published rather than :math:`a`, that is the same Weibull curve
as

.. math::

   P(\mathrm{AIS2+}) = 1 - \exp\!\left[-\left(\frac{Dd + c}{e^{a}}\right)^{1/b}\right]

which is the form evaluated here -- no logarithm of a quantity that can go
negative, and no exponential of a large positive number. The coefficients are
:data:`~.criteria.DAMAGE_RISK_AIS2`. The curve's own anchor is the band boundary:
``damage_risk(0.42)`` is 0.504, i.e. 0.42 is the 50 % AIS2+ point, which is where
the first modifier sits. One deliberate departure from the algebra: :math:`c > 0`
means the fit returns a small non-zero risk at :math:`D = 0`, and reporting a
brain-injury probability for a head that never rotated is reading a fit further
than it goes, so an exact zero returns zero.

**Reading the number.**

=============  =================================================
DAMAGE         Euro NCAP driver head assessment
=============  =================================================
< 0.42         no modifier
0.42 -- 0.47   -1 point (0.42 is the 50% AIS2 risk point)
>= 0.47        -2 points
=============  =================================================

:func:`~.criteria.damage_modifier` gives the modifier itself. Read as a rating
scale, these bands are the one scale here whose bounds are *exclusive*: a DAMAGE
of exactly 0.42 is penalised, where a HIC of exactly 700 is not.

**What it does not do.** The criterion is narrower than its adoption suggests,
and the limits are worth stating beside the number:

* **AIS2+ only.** The bulletin plots an AIS4+ curve beside the AIS2 one but
  publishes coefficients only for AIS2, so only AIS2 is implemented. A severe-injury
  probability is not available from this model without a source for those
  coefficients.
* **Rotation only.** :math:`\ddot{u}` is angular acceleration; linear head
  acceleration enters nowhere. DAMAGE and HIC are complements, not alternatives,
  and a head assessment that quotes one without the other is missing a mechanism.
* **It is a surrogate for strain, not a measurement of it.** The risk curves were
  fitted against maximum principal strain from *one* human FE model. That is what
  makes it the most HBM-natural of the kinematic criteria -- but on an HBM you can
  compute CSDM and MPS directly from the tissue, and where the two
  disagree the strain criteria are reading your model while DAMAGE is reading the
  model it was fitted on.
* **One point, one rigid assumption.** The angular velocity is read at a single
  head node, which presumes the skull moves as a rigid body. That holds well for
  most HBM heads and stops holding under direct skull loading.
* **The default window is not the protocol.** Worth repeating because it is the
  easiest way to report a wrong number that looks right: without ``window=``, a
  late secondary impact is inside the evaluation, and the criterion is a peak.

CSDM -- Cumulative Strain Damage Measure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Background.** From the SIMon head model [Takhounts2003]_ [Takhounts2008]_, and
the standard tissue-level surrogate for **diffuse axonal injury**. The idea: DAI is
not a single hot spot
but *accumulated* damage across the tissue, so what matters is how much of the
brain was strained past a tolerance at any point during the event -- not the single
worst element.

**What is computed.** The fraction of brain **volume** held by elements whose peak
maximum-principal strain ever reaches the threshold :math:`\varepsilon_c`:

.. math::

   \mathrm{CSDM}(\varepsilon_c) \;=\; \frac{1}{V} \sum_{e \,\in\, D} V_e
   \qquad
   D = \Bigl\{\, e \;:\; \max_t \varepsilon_1^{\,e}(t) \,\ge\, \varepsilon_c \,\Bigr\}

with :math:`V_e` the element volume and :math:`V = \sum_e V_e` the total. Note the
:math:`\max_t` *inside* the set definition: it is *cumulative*, so once an element
has crossed it stays counted and the history is monotonically non-decreasing.

.. code-block:: python

   res = inj.csdm(part_ids=[700], threshold=0.25)
   res.fraction          # e.g. 0.043 -> 4.3 % of the brain volume
   res.damaged_volume    # the cumulative volume history, for plotting

**In practice.** CSDM needs the **deck** as well as the binout -- the element
volumes come from the geometry, and they are what makes this a volume fraction
rather than an element count. It also needs ``STRFLG=1`` in the deck, or ``elout``
carries no strains at all.

*Typical thresholds.* The strain threshold :math:`\varepsilon_c` is a tissue
tolerance, not a free knob. SIMon uses **0.25** for diffuse axonal injury
[Takhounts2008]_; **0.15** is the other value in common use and is the
default here, because it is the level the scale below is written for. CSDM is normally
reported as a small family rather than a single number -- CSDM-10 / -15 / -25, the
volume fraction at :math:`\varepsilon_c = 0.10 / 0.15 / 0.25`. That is what
:meth:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor.prepare_csdm` is for: read the
strains once, then ``.evaluate(threshold)`` per value with no re-read.

*How a value is read.* At :math:`\varepsilon_c = 0.15` -- CSDM-15, the default --
the damaged volume fraction is usually placed on this scale:

===============  ===========================
CSDM (15 %)      reads as
===============  ===========================
< 0.15           very good
0.15 -- 0.25     good
0.25 -- 0.35     acceptable
0.35 -- 0.45     critical
> 0.45           high brain-injury risk
===============  ===========================

The scale belongs to that threshold and to no other: the same fraction at
:math:`\varepsilon_c = 0.25` is a different statement about the same brain, so
a CSDM taken at any other level is best reported without a verdict rather than
read against these bands. Which threshold the scale belongs
to is itself a parameter (*Rating: valid at threshold*), so an assessment that
has recalibrated its bands somewhere else says so and is judged again. What
*What calibration takes* says below applies to the bands as much as to the
threshold.

*What calibration takes.* A strain threshold only means the same injury on the
model it was derived for. The strain a head model computes depends on its brain
material (the viscoelastic constitutive law), its mesh and element formulation,
and how it represents the brain--skull interface (CSF, sliding) -- so the *same*
impact produces different strains, and hence a different CSDM, on a different
model. Two things have to be pinned down together, on the target model:

* the strain threshold :math:`\varepsilon_c` -- above which tissue is counted as
  damaged; and
* the **CSDM-to-injury risk curve** -- what a given CSDM *fraction* implies for
  the probability of DAI at an AIS level.

[Takhounts2013]_ publishes the second of those for **AIS 4+**, fitted separately
for the SIMon and the GHBMC head models -- see *Injury risk functions* below for
what that per-model split means and what is available for other HBMs. Both come
from reconstructing events of known outcome with that model and choosing the
pair so predicted and observed injury agree: scaled primate DAI experiments,
cadaver brain-motion tests, and real-world head-injury reconstructions were the
basis for SIMon [Takhounts2003]_ [Takhounts2008]_. So re-using 0.25 on another HBM
(GHBMC, THUMS) or a re-meshed brain is a *starting point, not a transferable
limit*: re-verify it against the same kind of injury data, and read the CSDM value
against **that model's** risk curve rather than a universal cutoff.

Because it integrates over volume, CSDM is the *least* mesh-sensitive of the
tissue criteria -- a single distorted element barely moves it, which is also why
its calibration is more stable across meshes than MPS's.

MPS -- Maximum Principal Strain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Background.** The most direct tissue measure there is: brain tissue fails in
tension, so the peak first principal strain is the natural candidate. Evaluated
against reconstructed real-world head injuries it is among the better predictors
[Kleiven2007]_ -- and it is the metric most sensitive to how you built the mesh,
because a peak is a peak.

**What is computed.** Each element's peak first principal strain over time,

.. math::

   \hat{\varepsilon}_e \;=\; \max_t \varepsilon_1^{\,e}(t)

reduced over the elements with an ``mps_filter`` (see below) -- the plain maximum
:math:`\max_e \hat{\varepsilon}_e`, or the 95th / 98th percentile of the
:math:`\hat{\varepsilon}_e`.

:math:`\varepsilon_1` is the largest eigenvalue of the symmetric strain tensor,
computed in closed form (Cardano) rather than by an eigensolver -- the same
:func:`~HBMToolbox.InjuryExtractor.criteria.max_principal_from_components` that
CSDM and the rib criterion use.

.. code-block:: python

   res = inj.mps(part_ids=[700], mps_filter="MPS95", threshold=0.20)
   res.value, res.peak_per_element

**In practice.** *Always* consider a percentile filter. The raw element maximum is
dominated by whichever element is worst-shaped, so it says as much about your mesh
as about the injury; ``MPS95`` / ``MPS98`` is what makes the number comparable
between models. This is the criterion where :doc:`mesh quality <checks>` and injury
assessment meet. Keep the filter and the threshold as parameters: both are read
off strains prepared once (:meth:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor.prepare_mps`),
so sweeping either costs arithmetic rather than a binout read; and draw the
sorted per-element peaks with the filter's percentile marked -- that is where a
value that rests on a single hot element shows itself.

Where the strain is is the other half of the question, and a fringed brain
cannot answer it: the hot elements are inside the mesh, under everything
cooler than them. So the page's fringe comes with a slider that walks the
strain scale one band at a time -- one stop per colour of the legend, each
keeping only the elements whose peak strain falls in that band and fading the
rest to a translucent shell, with the band shaded on the distribution beside
it. Sliding to the top of the scale is how you find out whether the peak is
one element in a corner or a region under load.

*How a value is read.* The strain is placed on this scale, which is the general
statement about brain strain rather than about any one
model:

===============  ==================================
MPS              reads as
===============  ==================================
< 0.25           good
0.25 -- 0.35     acceptable
> 0.35           critical
===============  ==================================

The steps are parameters of the evaluation, as HIC's and BrIC's are: they
start here and are edited in the Add/Edit window. They carry the same two
caveats as everything else on this page -- a scale belongs to the model it was
derived on, and to the strain filter it was read with. Where an evaluation is
given a *threshold* of its own (below), that is what judges it instead: a
number fitted on the model being run is more specific than a general scale.

*Reference values.* There is no single MPS limit, and the literature does not
offer one -- which is why a threshold is optional and an evaluation without one
is read against the scale above. What the literature offers is two different
kinds of number, which are worth keeping apart:

**Tissue tolerance**, measured on tissue. Bain and Meaney [Bain2000]_ stretched
guinea-pig optic nerve *in vivo* and fitted the strain that best separates injured
from uninjured axons: **0.18** for electrophysiological impairment and **0.21** for
morphological damage (axonal swelling or retraction). This is the closest thing to
a material property in the list -- it does not depend on anybody's head model --
and it is the tissue-level evidence the 0.15--0.25 band that the CSDM thresholds
sit in is usually argued back to.

**Reconstruction-derived thresholds**, fitted by running impacts of known outcome
through a *specific* head model and picking the strain that best splits the
concussed from the not-concussed. These are model results, not tissue properties:

.. list-table::
   :header-rows: 1
   :widths: 26 12 26 36

   * - Source
     - MPS
     - Region
     - Endpoint / model
   * - Kleiven [Kleiven2007]_
     - **0.26**
     - grey matter
     - 50 % risk of concussion; KTH model, NFL reconstructions
   * - Kleiven [Kleiven2007]_
     - **0.21**
     - corpus callosum
     - as above, read in a different region
   * - Patton et al. [Patton2012]_
     - **0.15**
     - corpus callosum
     - 50 % risk of concussion; unhelmeted football impacts
   * - Patton et al. [Patton2012]_
     - **0.13**
     - thalamus
     - as above
   * - Ghajari et al. [Ghajari2017]_
     - **0.27**
     - whole brain
     - functional impairment; 90th-percentile strain
   * - Clark et al. [Clark2020]_
     - **0.24**
     - whole brain
     - 50 % risk of concussion; equestrian falls
   * - Zhang et al. [Zhang2024]_
     - **0.20**
     - whole brain
     - functional impairment, THUMS; derived from the shape of the
       injury-degree curve rather than from a fit to outcomes

Read that spread the right way round: **0.13 to 0.27 is not disagreement about the
tissue**, it is what happens when the same question is asked of models with
different meshes, brain materials and skull--brain interfaces, in different regions,
against different injury datasets. The number carries its model with it, exactly as
the CSDM threshold does -- see *What calibration takes* above, which applies here
word for word and applies *harder*, because a peak is more mesh-sensitive than a
volume fraction.

.. warning::

   **A threshold is only valid with the post-processing it was fitted with.**
   Fahlstedt et al. [Fahlstedt2022]_ put the same American-football reconstructions
   through KTH and THUMS and computed the risk functions for the 100th, 99th, 95th,
   90th and 50th percentile: the risk functions move, and the 100th-percentile
   element value moves most. Kleiven's 0.26 is a *nodal-averaged 100th percentile*
   number; Ghajari's 0.27 is a 90th-percentile one. Comparing an ``MPS95`` you
   computed here against either of them is comparing two different quantities that
   merely share a name.

   Concretely: pick the risk function first, then set ``mps_filter`` to whatever it
   was developed on -- not the other way round.

So: use these as **orientation and as a sanity check** -- an MPS of 0.05 is a mild
event on any model, one of 0.5 is severe on any model -- and for an assessment you
intend to defend, use a risk curve derived on the model you are running, evaluated
with its own post-processing. Where no such curve exists, report the strain and the
band it falls in rather than a pass/fail against a borrowed number.

PVP -- Peak Virtual Power
~~~~~~~~~~~~~~~~~~~~~~~~~

**Background.** PVP is the odd one out here, and the most principled. The other
criteria are *empirical*: a quantity was measured, correlated against injury, and a
threshold fitted. PVP is **derived**. Neal-Sturgess [NealSturgess2001]_
[NealSturgess2002]_ treats impact trauma as a mechanical **dissipative process** --
continuum damage mechanics on an irreversible-thermodynamics footing -- and obtains
the criterion self-consistently from the rate-dependent second law (the
Clausius-Duhem inequality). Injury severity comes out proportional to the *maximum
rate of entropy production*, and that peak dissipation rate is the Peak Virtual
Power. It is related directly to the **AIS** scale.

That framing has a striking consequence, and it is the reason to care: the same
treatment shows PVP to predict the **form** of the acceleration-based criteria (HIC)
and of the Viscous Criterion -- they emerge from it as special cases rather than
standing beside it as rivals.

**Christophe Bastien**, with Neal-Sturgess and colleagues, carried the method into
modern numerical human body models and built the **Organ Trauma Model** (OTM) on it
[Bastien2019]_: PVP calibrated against medical thresholds and scaled across the AIS
levels, so an AIS score can be computed *deterministically* from an FE simulation --
which, tested against real pedestrian accidents, tracked the real-world outcome
better than the MPS methods in common use. For the brain specifically, the OTM work
resolves **white and grey matter** separately and includes **ageing** (soft-tissue
material degradation and the change in brain volume with age) [Bastien2020]_
[Bastien2024]_.

Against the strain criteria, PVP asks a genuinely different question. Strain alone
ignores how *fast* the tissue was loaded, and soft tissue is strongly
rate-dependent: a slow stretch and a fast one to the same strain are not the same
event, and MPS cannot tell them apart. PVP can, because the strain **rate** is half
of it.

.. note::

   This library computes the PVP **value**. It does not compute an **AIS score** --
   that is the OTM calibration, which needs the per-organ thresholds and, for the
   brain, the white/grey-matter distinction and the age dependence. See
   :doc:`../references`.

**What is computed.** The peak of the virtual power density :math:`p` over the
elements and the run,

.. math::

   \mathrm{PVP} \;=\; \max_{e,\,t} \; p_e(t)

Two formulations of :math:`p` are in circulation and they do **not** give the same
number, so pick the one your reference threshold was derived with:

``variant="tensor"`` (default)
    The full double contraction of the stress and strain-rate tensors -- the
    complete stress power, shear work included:

    .. math::

       p \;=\; \boldsymbol{\sigma} : \dot{\boldsymbol{\varepsilon}}
         \;=\; \sigma_{xx}\dot{\varepsilon}_{xx}
             + \sigma_{yy}\dot{\varepsilon}_{yy}
             + \sigma_{zz}\dot{\varepsilon}_{zz}
             + 2\left( \sigma_{xy}\dot{\varepsilon}_{xy}
                     + \sigma_{yz}\dot{\varepsilon}_{yz}
                     + \sigma_{zx}\dot{\varepsilon}_{zx} \right)

    The off-diagonals count **twice**: each appears on both sides of the symmetric
    tensor. (``elout`` writes *tensor* shear strains; pass
    ``engineering_shear=True`` if yours are :math:`\gamma = 2\varepsilon`.)

``variant="principal"``
    The principal form -- the maximum principal stress times the rate of the
    maximum principal strain:

    .. math::

       p \;=\; \sigma_1 \, \dot{\varepsilon}_1
       \qquad
       \dot{\varepsilon}_1 = \frac{\mathrm{d}}{\mathrm{d}t}
       \left( \max_i \varepsilon_i \right)

    It ignores the shear work and any misalignment between the principal stress and
    strain directions. Under **pure shear** it gives exactly *half* the tensor
    value; under uniaxial tension the two agree.

The variant is fixed **when the results are read**, not at evaluation time, because
it decides what the two tensors are reduced to. Check which one the threshold you
are comparing against was derived with -- a value from one is meaningless against
the other.

.. code-block:: python

   res = inj.pvp(part_ids=[700], variant="tensor", mps_filter="MPS95", cfc=180)
   res.value      # model units (GPa/ms in kg-mm-ms)
   res.value_si   # W/m³, for comparison with a published threshold

**In practice**, two caveats specific to PVP, and they are easy to trip over.
``elout`` carries **no strain-rate channel**, so the rate is differentiated from
the strain history: the value is only as good as your **binout output interval** --
a coarse ``dt`` under-resolves the rate and quietly *depresses* PVP. And
differentiation amplifies whatever noise is on the signal, which is what ``cfc=``
is for (it filters the strains before differentiating them). PVP also reads the
**stresses** as well as the strains, so it is the most memory-hungry criterion
here.

*What a limit takes.* This library computes the PVP **value**; turning it into a
pass/fail is a separate, model-specific step. PVP thresholds are
**organ-specific** and quoted in **W/m³** (compare ``result.value_si``), not one
universal number -- they come from the **Organ Trauma Model** [Bastien2019]_,
which calibrates PVP against medical thresholds and scales it across the AIS
levels. For the brain the calibration goes further, resolving **white and grey
matter** separately and folding in **age** -- the soft-tissue material degrades
and the brain volume changes over a lifetime [Bastien2020]_ [Bastien2024]_. Two
conditions have to hold before a published threshold is even comparable to a
computed value: it must use the same **variant** (tensor and principal differ by
up to a factor of two), and it must have been produced with the same kind of read
settings, since the differentiated strain rate depends on the output ``dt`` and
the CFC filtering noted above. A W/m³ figure that does not state its variant and
pipeline cannot be used as a limit safely.

Rib fracture
~~~~~~~~~~~~

**Background.** Ribs are the clearest case for a *probabilistic* criterion. Bone
strength falls with age -- markedly -- so the same strain means a very different
risk at 25 and at 75, and there is no single strain threshold that is honest for
both. Two risk functions are provided, both aggregated over the ribs in the
probabilistic framework of [Forman2012]_:

* the [Larsson2021]_ **log-normal** (probit on ``ln(strain)``) function whose
  log-mean depends on age, evaluated on the peak **first principal** (tensile)
  strain (:data:`~HBMToolbox.InjuryExtractor.criteria.LARSSON_COEFFS`); and
* the [Heo2026]_ **Weibull** function, an HBM-specific IRF tuned for THUMS v4.1
  and GHBMC v6.0 against frontal and lateral PMHS tests, evaluated on the
  **tensile** (maximum) principal strain
  (:data:`~HBMToolbox.InjuryExtractor.criteria.WEIBULL_COEFFS`).

Because the IRFs are model-specific -- each is calibrated on one particular
strain, a given principal measure at a given shell surface reduced by a given
percentile -- the risk function and its strain processing are **inseparable**.
Choosing one and leaving the other behind evaluates the Heo IRF on the Larsson
strain, which is a different number and a different probability. So name a
model and it brings both::

   from HBMToolbox.InjuryExtractor import RibfxSpec

   spec = RibfxSpec(rib_sets=[1, 2, 3], age=64.0, model="GHBMC6")
   # -> Weibull coeffs, tensile strain, element centre, MPS95
   spec.mps_filter = "none"          # override just the filter (warns)

The same on the extractor: ``inj.rib_fracture(rib_parts=ribs, age=64.0,
model="GHBMC6")``, on the CLI: ``--rib-model GHBMC6``, and
:meth:`~HBMToolbox.InjuryExtractor.specs.RibfxSpec.set_risk_function` is the
older chaining spelling. Passing ``coeffs=`` on its own works too and brings its
model's processing with it, so the two cannot drift apart silently.

Overriding an individual knob is legitimate -- a sensitivity study is exactly
that -- and still works, but raises
:class:`~HBMToolbox.InjuryExtractor.criteria.RibProcessingWarning`, because the
much likelier cause is that the processing was simply forgotten. To sweep on
purpose, filter that one category::

   warnings.filterwarnings("ignore", category=RibProcessingWarning)

Every published fit has a model entry
(:data:`~HBMToolbox.InjuryExtractor.criteria.RIB_RISK_MODELS`): ``"Larsson21"``,
``"PMHS"`` (the [Larsson2021b]_ coupon curve in the Weibull form [Heo2026]_ fits
it to, and so carrying that paper's MPS95 tensile processing), ``"THUMS41"``,
``"GHBMC6"``,
and the ``_frontal`` / ``_lateral`` variants of the last two. The bare
THUMS/GHBMC names are the *combined* frontal+lateral fit, which [Heo2026]_
recommends for all loading directions; the per-direction rows of that paper's
Table II are the ``_frontal`` / ``_lateral`` models (and remain available as raw
coefficients in
:data:`~HBMToolbox.InjuryExtractor.criteria.RIB_WEIBULL_PRESETS`).

.. warning::

   Do not substitute the coefficients of the frontal-only predecessor
   [Forman2022]_. [Heo2026]_ supersedes it, and its published curves were
   described as MPS95 when they were in fact MPS100 -- corrected by erratum --
   so those coefficients paired with an MPS95 strain are a silent mismatch of
   exactly the kind this section is about. They are deliberately not shipped.

**A model-specific IRF in the injury evaluator.** The published fits belong to
their models. For another model, calibrate a Weibull IRF as [Heo2026]_ (after
the method of [Forman2022]_) describe and enter it with the *Model IRF* button
under the risk function of the evaluator's Add / Edit Rib Fracture window (one per
model, used by every model-specific rib fracture evaluation), or in the assessment file at session level beside ``unit_system`` and
``occupant``:

.. code-block:: json

   "rib_irf": {"name": "model-specific IRF", "alpha": 3.3562, "beta_0": -3.2,
               "beta_1": -0.016, "strain_measure": "tensile",
               "strain_plane": "mid", "mps_filter": "mps95"}

Only ``beta_0`` and ``beta_1`` are required; ``alpha`` defaults to the
[Larsson2021b]_ rib cortical-bone shape that [Heo2026]_ fix for every model.
The strain processing (``strain_measure`` ``tensile`` or ``abs``,
``strain_plane`` ``mid``/``lower``/``upper``, ``mps_filter``
``mps95``/``mps98``/``none``) **must be the one the fit was calibrated on**.
The rib-fracture criterion then offers it as "Model-specific (assessment
file)" and a new rib-fracture evaluation defaults to it; existing evaluations
are left as they are. An evaluation set to it where the file defines none is
evaluated with Larsson (2021) and says so on its page and in the report. The
report's cover states the IRF and its processing. The template format stays 1:
older builds ignore the key. Programmatically it is
:class:`~HBMToolbox.InjuryExtractor.rib_irf.RibIrf`.

Whichever route is taken, the model that was actually used is recorded on the
result as ``RibFractureResult.model`` -- marked ``[overridden]`` if the
processing was not the model's own. Report it: the same rib strains mean
different probabilities under different IRFs, so a bare number is not
interpretable.

**What is computed.** Each rib's peak strain :math:`\varepsilon_i` maps to a
fracture probability. For the log-normal (Larsson) function the probability is a
probit on :math:`\ln \varepsilon` whose log-mean is age-dependent:

.. math::

   p_i \;=\; \Phi\!\left(
     \frac{\ln \varepsilon_i - \left(\beta_0 + \beta_1 \cdot \mathrm{age}\right)}
          {\alpha} \right)
   \;=\; \frac{1}{2}\left[\, 1 + \operatorname{erf}\!\left(
     \frac{\ln \varepsilon_i - \left(\beta_0 + \beta_1 \cdot \mathrm{age}\right)}
          {\alpha \sqrt{2}} \right) \right]

with :math:`\alpha,\ \beta_0,\ \beta_1` from
:data:`~HBMToolbox.InjuryExtractor.criteria.LARSSON_COEFFS`. For the Weibull (Heo)
function it is a Weibull CDF with fixed shape :math:`\alpha` and an age-dependent
scale:

.. math::

   p_i \;=\; 1 - \exp\!\left[
     -\left(\frac{\varepsilon_i}{\exp(\beta_0 + \beta_1 \cdot \mathrm{age})}
       \right)^{\!\alpha} \right]

Either way :math:`\beta_1 < 0`, so the risk at a given strain **rises** with age.

The ribs are then treated as independent Bernoulli trials and combined into the
number of fractured ribs (NFR) with a **Poisson-binomial** distribution -- a
binomial whose trials each have their *own* probability:

.. math::

   \mathbb{E}[\mathrm{NFR}] = \sum_{i=1}^{n} p_i
   \qquad
   P(\mathrm{NFR} \ge k) = \sum_{j \ge k} P(\mathrm{NFR} = j)

from which the endpoints P(NFR ≥ 1), P(NFR = 2), P(NFR ≥ 3) are read off.

.. code-block:: python

   res = inj.rib_fracture(rib_sets=[1, 2, 3], age=45.0, mps_filter="MPS95")
   res.probabilities              # per-rib fracture probability
   res.risk_of_at_least(3)        # P(NFR >= 3)

   # the whole age sweep in one read
   for r in inj.rib_fracture_ages([25.0, 45.0, 75.0], rib_sets=[1, 2, 3]):
       print(r.age, r.risk_of_at_least(1))

**In practice.** The strain is taken on the shell **mid-plane** -- the mean of the
two outer surfaces, i.e. the element-centre (membrane) strain -- because the
outer-surface strain of a bending-dominated rib is inflated by the bending
component and would overstate the risk. LS-DYNA does not write the mid-plane
strain, so it is computed from the ``lower``/``upper`` surfaces
(``strain_plane="mid"``, the default, aliased ``"center"``; ``"lower"``/``"upper"``
are available if you want the outer integration points).

The **strain measure** is ``strain_measure="tensile"`` -- the maximum principal
strain :math:`\varepsilon_1` -- for *every* built-in model. The alternative,
``"abs"`` (the largest-magnitude principal strain, i.e. the larger of
:math:`|\varepsilon_1|` and :math:`|\varepsilon_3|`), scores a compressive
:math:`\varepsilon_3` the same as a tensile strain of equal magnitude, and
[Heo2026]_ argues against it directly: cortical bone "exhibits higher strength
and stiffness under compressive loading than under tensile loading", so only the
tensile component belongs in the IRF. It is kept as an explicit override for
reproducing older results, and no model selects it.

Ribs can be given as ``*SET_SHELL`` ids or as part groups
(``rib_parts=[[100, 200]]``, one rib spanning two cortical parts). A shell
may belong to one rib only: ribs that share shells (``rib_parts=[100, 100]``,
a set and a part over the same shells) raise a ``ValueError`` instead of being counted twice. The percentile
filter matters here as much as for MPS -- [Heo2026]_ recommends ``MPS95``, and
[Larsson2021]_ used the plain per-rib peak.

.. _rib-fracture-limits:

Two limits worth stating with any rib number
""""""""""""""""""""""""""""""""""""""""""""

**Age.** The IRFs are age fits, and
:data:`~HBMToolbox.InjuryExtractor.criteria.RIB_AGE_RANGE` (25-80 years) is the
range they are meant to be read over; outside it the result is an extrapolation
and raises :class:`~HBMToolbox.InjuryExtractor.criteria.RibAgeWarning`. Within
it, [Heo2026]_ reports greatest confidence over roughly 55-80 years, where most
of the PMHS data lie -- below that the frontal and lateral fits diverge for want
of young-subject data. A forgotten ``age=`` argument evaluates a newborn, which
is why the warning names that case.

**Independence.** The count distribution treats the ribs as independent Bernoulli
trials. [Heo2026]_ flags this as unrealistic in as many words: "the probability
of fracture in any individual rib is likely related to the probability of
fracture elsewhere in the ribcage, via the intra-subject bone strength as well
as the structural integrity of the ribcage." There is no accepted alternative,
so it is what the criterion computes. Note where it bites: ``expected_nfr`` is a
sum of probabilities and needs no independence at all, while the spread of the
distribution -- and therefore every ``P(NFR>=k)`` endpoint -- does.

Cross-section forces
~~~~~~~~~~~~~~~~~~~~

**Background.** Not every criterion is a tissue one. Loads carried through a
section -- the femur, the tibia, the neck -- are the classical injury measures for
the extremities, and they read straight out of ``*DATABASE_CROSS_SECTION``.

**What is computed.** The peak resultant force and moment at a cross-section,
compared against optional limits.

.. code-block:: python

   res = inj.secforc(section_id=1, force_limit=10000.0, cfc=600)
   res.peak_resultant_force, res.peak_resultant_moment
   res.peak_forces, res.peak_moments      # the per-component peaks
   res.cfc                                # the class the peaks were taken at

The limits are optional: without them the peaks are simply reported. The
:class:`~HBMToolbox.InjuryExtractor.criteria.SecforcResult` keeps the force and
moment histories, so the section can be plotted from the result.

**Filtering.** ``cfc`` filters all six components before any peak is taken, and
it defaults to ``None`` -- this reports a cross section rather than a criterion,
so there is no class it is *defined* on and none can be assumed on its behalf.
That is not the same as ``None`` being the right answer. A section force is a
**sum of element forces**, so it arrives carrying the ringing of the mesh it was
summed over, and a peak over states is the one reduction that keeps every bit of
it: whatever the highest-frequency content reaches is what gets reported. A
limit drawn for a filtered channel therefore has to be held up to a filtered one
-- in practice CFC 600 for a tibia or femur load and CFC 1000 for a general
force. The result carries the class it used, because a peak section load is not
comparable to a limit, or to another run, without it.

The class belongs to the *read* rather than to the evaluation: it changes the
histories the peaks come from, so it is fixed when
:meth:`~.InjuryExtractor.prepare_secforc` builds the cache and every
``evaluate`` off that cache shares it, unlike a limit, which can be swept freely.

In the GUI this is *Cross Section Force*, under **General**. Adding it asks only
for the section id --- the ``CSID`` of a ``*DATABASE_CROSS_SECTION_..._ID``, and
otherwise the section's position in the deck, which is how ``secforc`` numbers
them --- and the limits are turned on the page, against the curves they cut
across, with the CFC filter beside them. The page also shows *where* the section
is, which the binout cannot say:
the deck's cross section for that id is resolved to what it cuts through. A
``SET`` section is drawn as the parts its elements belong to, with those
elements picked out on them and its nodes marked; a ``PLANE`` section is drawn
as the cutting plane itself, over the parts its part set names (with ``PSID``
0 --- every part in the model --- the plane is shown on its own).

Tibia Index
~~~~~~~~~~~

**Background.** The tibia fails under a *combination* of axial compression and
bending, not either alone, so the criterion [Mertz1993]_ is an interaction formula:
each load is normalised by its own critical value and the two are summed.

**What is computed.**

.. math::

   \mathrm{TI}(t) \;=\; \frac{\bigl| F_{\text{axial}}(t) \bigr|}{F_c}
                    \;+\; \frac{M_{\text{bending}}(t)}{M_c}
   \qquad
   M_{\text{bending}} = \sqrt{M_x^2 + M_y^2}

evaluated at every state and reported as the peak,
:math:`\mathrm{TI} = \max_t \mathrm{TI}(t)`. It **passes when**
:math:`\mathrm{TI} \le 1`. The bending moment is the resultant of the two bending
components only -- **torsion is excluded**.

.. code-block:: python

   res = inj.tibia_index(section_id=4, force_critical=35.9e3,   # N
                         moment_critical=225.0e3,               # N·mm !
                         cfc=600)                               # as defined
   res.value                       # peak TI; passes if <= 1.0

**Filtering, and why this one has a default to argue about.** The Tibia Index is
**defined on CFC 600 channels** ([SAEJ211]_, and FMVSS 208 behind it). For the
reason given under cross-section forces above -- a section force is a sum of
element forces and the index is a peak -- an unfiltered index is not a
conservative reading of the same quantity but a *different* one, high by however
much the section rings.

The library still defaults to ``cfc=None``, because nothing in this package
filters unless it is asked to and because changing the default would silently
move every value anyone has already quoted. What keeps the undefined variant
from passing for the defined one is a
:class:`~.criteria.TibiaFilterWarning` whenever the loads behind an index were
unfiltered -- the number saying which of the two it is. Pass ``cfc=600`` for the
criterion as specified, or filter the category out for a deliberate look at the
raw channels.

``extractInjuries.py`` has ``--tibia-cfc`` (default none, and it warns); a tool
that assesses rather than extracts may well take the other choice and start
at CFC 600, the way DAMAGE starts at CFC 60.

**In practice.** The critical values are yours to supply and they must be in
**model units**. The values commonly quoted for the mid-size male are ``Fc`` = 35.9
kN and ``Mc`` = 225 N·m -- and in a kg-mm-ms deck that moment is **225 000** N·mm,
not 225. This is the single easiest mistake to make in this module: it produces a
Tibia Index a thousand times too small, and it looks entirely plausible.
``axial_index`` and ``bending_indices`` select which components are which, if the
section's local frame is not the default z-axial / xy-bending.

Chest deflection
~~~~~~~~~~~~~~~~

**Background.** The thorax tolerates compression up to a point and then starts
breaking ribs and loading the organs behind them, so the dummy criteria measure
how far the chest is pushed in towards the spine. A Hybrid III does it at one
point, the sternum; THOR does it at four -- upper and lower, left and right --
because a belt or an oblique load compresses one side of the chest more than its
middle, and reports the largest (Dmax).

**What is computed.** Each measuring point is a pair of nodes, one on the
anterior chest wall and one on the thoracic spine at the same level, both written
to ``nodout``. Its deflection is how much shorter the distance between them got:

.. math::

   D_i(t) \;=\; \bigl\lVert \mathbf{x}_{c,i}(0) - \mathbf{x}_{s,i}(0) \bigr\rVert
           \;-\; \bigl\lVert \mathbf{x}_{c,i}(t) - \mathbf{x}_{s,i}(t) \bigr\rVert

compression positive, and the value is the peak over every point and state.
Being a distance, it ignores any rigid motion of the thorax -- an occupant
turning in the seat does not read as a deflected chest, which a single global
coordinate would. What it does not see is a point moving sideways at constant
distance from the spine: the length of an IR-TRACC, not its angle.

.. code-block:: python

   # one point: sternum node against spine node
   res = inj.chest_deflection([(5001, 5002)], limit=63.0)
   res.value, res.passed, res.ratio     # mm, PASS/FAIL, share of chest depth

   # four points (UL, UR, LL, LR), each against the spine at its level
   res = inj.chest_deflection([(5011, 5021), (5012, 5021),
                               (5013, 5022), (5014, 5022)])
   res.value, res.worst_label           # Dmax, and which point set it

Positions come from nodout's ``*_coordinate`` channels. A run that wrote only
``*_displacement`` is read as the deck's ``*NODE`` position plus that, which
needs the deck -- and needs the deck's geometry to be the run's: an HBM included
with a *rotating* ``*INCLUDE_TRANSFORM`` has its displacements in a frame its
``*NODE`` cards are not in.

**Filtering.** ``cfc`` defaults to **180**, the class chest deflection is
defined on ([SAEJ211]_), as DAMAGE's defaults to the 60 its protocol names. The
*deflection* is filtered, not the coordinates -- it is what a dummy's transducer
measures and what the class is specified for. ``cfc=None`` takes the raw peak.

**In practice.** The node pairs are model-specific and the hard part: there are
no standard measuring nodes on an HBM as there are transducers in a dummy. The
published limits -- 63 mm for a Hybrid III 50th male, 52 mm for a 5th female
(FMVSS 208) -- are dummy limits; a human body model's chest is deeper and softer
than a dummy's, so ``limit`` is left for you to set.

A node's history
~~~~~~~~~~~~~~~~

Not a criterion: the channel itself, for a curve to be compared against a test
or a peak to be read off -- a head's acceleration, a pelvis' excursion.
:meth:`~HBMToolbox.InjuryExtractor.InjuryExtractor.nodal_history` reads a node's
``displacement``, ``velocity`` or ``acceleration`` from ``nodout`` and returns
any of its ``x``, ``y``, ``z`` and ``resultant`` components, each with its
*signed* peak -- the value of largest magnitude, so a node that moves 40 mm
backwards peaks at -40:

.. code-block:: python

   res = inj.nodal_history(100000, "acceleration", ("x", "resultant"), cfc=1000)
   res.peak, res.peak_time               # per component, signed
   res.worst_label, res.value            # the one that went furthest, |peak|
   res.select(["resultant"])             # the same read, fewer components

   plot_nodal_history(res, references=[("PMHS 3", t_test, a_test)])

All three axis channels are read whatever is asked for, and ``cfc`` filters them
before the resultant is formed from them (J211's order, below). Reference curves
are drawn in black, the first solid and a second dash-dotted.

Percentile filters
------------------

The element-level criteria (MPS, PVP, rib fracture) can be reduced with an
``mps_filter``, which names a percentile over the per-element peaks
(:data:`~HBMToolbox.InjuryExtractor.criteria.MPS_FILTERS`, case-insensitive):

==============  ==========  ==============================================
``mps_filter``  percentile  typically
==============  ==========  ==============================================
``"none"``      100th       the plain element maximum
``"MPS99"``     99th
``"MPS98"``     98th        a common reporting choice for brain strain
``"MPS95"``     95th        what [Heo2026]_ fits its rib IRFs on
``"MPS90"``     90th        the reduction behind Ghajari's 0.27 threshold
``"MPS80"``     80th
==============  ==========  ==============================================

They exist because a peak over a mesh is not a stable quantity: a single distorted
or eroded element otherwise dominates the result, and the number then says more
about the discretisation than about the occupant. Non-finite element peaks --
deleted or eroded elements -- are ignored rather than allowed to poison the value.

An eroded element is ignored from the moment it erodes: its strain counts only
up to that moment (MPS, CSDM, PVP and rib fracture alike), and erosion itself
sets no probability -- nothing is assumed to fracture. Erosion is recognised by
the non-finite value (``NaN`` / ``inf``) LS-DYNA leaves in ``elout`` for a
deleted element; every state from the first non-finite one on is dropped, so a
value that reappears later cannot count. Should a model write zeros or freeze
the last value after deletion instead, the peak over time is the strain up to
erosion all the same. ``csdm`` and ``csdm_history`` treat erosion the same way,
so an element damaged before it eroded stays damaged. PVP's ``cfc`` filters each
element over its states up to the erosion (filtering across it would spread the
``NaN`` over the whole history), and the strain rate at the last of them is the
backward difference; an element eroded within 9 states of the start is too
short to filter and is left out, with a warning. An element named twice in a
selection (a repeated id, overlapping ranges, a part listed twice) counts once.

A BrIC of angular velocities that are not all finite is a ``ValueError`` naming
the axis, and a risk of a value that is not finite is ``NaN`` -- "not
evaluable" in a report -- never 0%.

For rib fracture the result says what happened to each rib's shells:
``eroded_shells`` counts, per rib, the shells that eroded during the run, and
``unmeasured_shells`` those with no measured strain at all (non-finite from the
first state, or never written). A rib whose shells *all* eroded is still scored
by the risk function on their strains up to erosion, with a warning: that
should not happen in a sound model, so check it. A rib with no measured strain
at all is missing data, not erosion: its probability is ``NaN``, and so are
``expected_nfr``, the PMF and the endpoints, with a warning naming the rib
(``unmeasured`` / ``n_unmeasured`` on the result). Scoring it 0 would call the
least-known rib the safest, scoring it 1 would invent a fracture.

Reporting an unfiltered MPS and a filtered one side by side is a cheap sanity
check: if they differ wildly, one element is running the show, and it is worth
looking at (see :doc:`checks`).

Injury risk functions
---------------------

A criterion returns a *number*. A **risk function** turns that number into a
probability of injury at a stated severity. The two are kept apart here, and the
reason is not tidiness: the mapping is not a property of the criterion. It
belongs to the population it was fitted on and -- for a tissue criterion -- to
the *model* that produced the number in the first place. The same CSDM computed
on two brain meshes is two different quantities, and only one of them has a
curve.

Scalar criteria share one layer, :mod:`~HBMToolbox.InjuryExtractor.risk`: a
:class:`~.risk.RiskCurve` per published curve -- its form, coefficients, AIS
level and the source they were transcribed from -- and a registry per criterion
(:data:`~.risk.RISK_CURVES`), so any criterion can report a probability beside
its number, and one without a curve answers with none rather than an error::

    from HBMToolbox.InjuryExtractor import risks
    for curve, p in risks("bric", 0.82):
        print(curve.label, f"{p:.1%}", "--", curve.source)

Show them beside the number: a risk is what a reader takes from it.

HIC
    :data:`~.risk.HIC_AIS3` -- the probability of an **AIS3+** head injury,
    FMVSS No. 208's log-normal curve [Eppinger1999]_, transcribed as NHTSA states
    it for the NCAP [NHTSA2008]_: equation (1) over HIC15 for frontal impacts,
    equation (10) -- the same curve -- over HIC36 for side impacts. HIC15 = 700
    reads 11 %.

BrIC
    :data:`~.risk.BRIC_AIS4_MPS` and :data:`~.risk.BRIC_AIS4_CSDM` -- **AIS4+**
    diffuse axonal injury, the two Weibull curves of [Takhounts2013]_ through the
    MPS--BrIC and the CSDM(0.25)--BrIC relationships, transcribed from
    [Hazay2021]_ (equations 5a, 5b); the CSDM one is zero below BrIC 0.523. They
    hold only for BrIC taken with Takhounts' critical angular velocities
    (:func:`~.risk.bric_is_takhounts`): another set makes BrIC another number, and
    then no risk is to be read off it.

DAMAGE
    :data:`~.risk.DAMAGE_AIS2`, read by :func:`~.criteria.damage_risk` -- the probability of an **AIS2+** brain
    injury, a Weibull curve whose coefficients are [TB035]_'s and whose fit is
    against maximum principal strain from a human FE model [Gabler2019]_. AIS2+
    only: the bulletin plots an AIS4+ curve beside it but publishes no
    coefficients for it.

Rib fracture
    :class:`~.criteria.RibRiskModel` -- a **per-rib fracture probability**,
    which is then combined into a distribution over the number of fractured
    ribs rather than reported as an AIS level. Several published fits are
    available by name (:data:`~.criteria.RIB_RISK_MODELS`): the log-normal PMHS
    coupon curve of [Larsson2021]_, and the [Heo2026]_ Weibull IRFs tuned per
    model and loading direction for THUMS v4.1 and GHBMC v6.0.

Every other criterion here reports a number and, where one exists, a rating
band. That is a deliberate absence, not an oversight -- see *Where there is no
risk function* below.

**The shape all of them take.** Each is the CDF of a distribution in the
predictor -- which is why one layer holds the scalar ones, as a log-normal or a
Weibull on a linear transform of the value (an offset for BrIC's CSDM curve, a
slope for DAMAGE's):

.. math::

   P_{\text{log-normal}}(\varepsilon) =
     \Phi\!\left(\frac{\ln \varepsilon - (\beta_0 + \beta_1 \cdot \mathrm{age})}
                      {\alpha}\right)
   \qquad
   P_{\text{Weibull}}(x) =
     1 - \exp\!\left[-\left(\frac{x}{\text{scale}}\right)^{\text{shape}}\right]

:func:`~.criteria.larsson_rib_risk` is the first, with an age-dependent log-mean.
:func:`~.criteria.weibull_rib_risk` is the second, with a fixed shape and an
age-dependent scale; :func:`~.criteria.damage_risk` is the same Weibull in a
different algebraic dress (see the DAMAGE section for why that form and not the
bulletin's). An age term appears in the rib functions and not in DAMAGE because
bone tolerance falls with age and the brain model was not fitted that way.

**What a risk function has to travel with.** This is the part that is easy to
get wrong, and the reason :class:`~.criteria.RibRiskModel` exists rather than a
bare coefficient tuple. Three things are one object:

#. the **coefficients**;
#. the **processing the predictor assumed** -- which strain measure (tensile or
   absolute principal), at which shell location, reduced by which percentile;
   and
#. the **model or population** it was calibrated against.

Separate any of them and the number is no longer the one the curve was drawn
for. [Fahlstedt2022]_ is the direct evidence: the injury risk function *shifts*
with the percentile (100th / 99th / 95th / 90th / 50th) and with element versus
nodal-averaged strain. A 95th-percentile curve read against a 100th-percentile
strain is not conservative, it is wrong.

So selecting a rib model sets all three together, and contradicting one raises a
:class:`~.criteria.RibProcessingWarning` rather than quietly obliging --
:func:`~.criteria.resolve_rib_processing` is where that is enforced. An age
outside the range the fit covers (:data:`~.criteria.RIB_AGE_RANGE`) raises a
:class:`~.criteria.RibAgeWarning` for the same reason. The pattern generalises:
any risk function added here should be a named model carrying its own
processing, not a set of numbers.

**A rating band is not a risk function.** The tables under HIC, BrIC, DAMAGE,
CSDM and MPS above -- *very good* / *acceptable* / *critical* -- are rating
scales. They qualify a number for a reader; they do not state a probability, and
most of them are convention rather than a fit. They are editable parameters of
an evaluation precisely because they are not measurements. DAMAGE is the one place the two meet: its
bands *are* Euro NCAP's point modifier, and 0.42 is the 50 % AIS2+ point of the
risk curve behind it.

**Where there is no risk function here, and what the literature has.** Worth
stating per criterion, because "not implemented" and "not published" are
different problems:

*HIC* -- the AIS3+ curve is implemented (above). [Eppinger1999]_ gives curves for
the other AIS levels too, and Prasad and Mertz's logistic curves are widely
quoted; neither could be checked against a primary source here, so neither is in.

*BrIC* -- the two AIS4+ curves are implemented (above). [Takhounts2013]_ has
curves for the other AIS levels and a 2017 revision; those need the papers
themselves and are not transcribed. Note that BrIC's curves were derived *from* the CSDM and MPS ones,
through the near-linear CSDM--BrIC and MPS--BrIC relationships, so
:data:`~.criteria.BRIC_CRITICAL` is already downstream of a tissue-level fit.

*CSDM* -- [Takhounts2013]_ gives Weibull risk-curve parameters for **AIS 4+**
(diffuse axonal injury, which is what the underlying animal data were), fitted
**separately for the SIMon and the GHBMC head models**. That per-model split is
the point: it is published evidence that a CSDM risk curve does not transfer
between brain models, and it means a GHBMC-based curve does exist. No
THUMS-specific CSDM risk function appears to be published -- THUMS brain work
reports MPS instead -- so a risk layer for CSDM would be GHBMC-only, and should
say so rather than default. Several reconstruction studies also report MPS
predicting DAI better than CSDM-0.15 or CSDM-0.25, which is worth weighing
before building it.

*MPS* -- thresholds rather than fitted probability curves are the norm:
[Kleiven2007]_ (0.26 grey matter / 0.21 corpus callosum, 50 % concussion),
[Ghajari2017]_, [Zhang2024]_ (0.20 for THUMS). Each belongs to its own model and
post-processing, per [Fahlstedt2022]_.

*PVP* -- [NealSturgess2001]_ relates peak virtual power to AIS, and the Organ
Trauma Model work builds on it, but not as a fitted probabilistic IRF of the
shape above.

*Tibia Index* -- the criterion is already normalised: it passes at
:math:`\mathrm{TI} \le 1` by construction ([Mertz1993]_), so a probability layer
would be a separate statement about tibia loads rather than about TI.

A common layer that lets *every* criterion report an AIS-level probability
beside its number is planned rather than present; ``TODO.md`` tracks it.
:class:`~.criteria.RibRiskModel` is the shape it should take, and
:func:`~.criteria.damage_risk` is the same idea written a second way, which is
the argument for having one.

**From per-rib probabilities to a count.** Rib fracture is the one criterion
whose risk function does not end at a probability. Each rib's strain gives its
own fracture probability, and the number of fractured ribs (NFR) is then the
distribution of a sum of independent, *non-identical* Bernoulli trials -- a
Poisson binomial, evaluated exactly by
:func:`~.criteria.poisson_binomial_pmf` and turned into
:math:`P(\mathrm{NFR} \ge k)` endpoints by
:func:`~.criteria.endpoint_probabilities`. See the rib-fracture section above for
what independence costs and how eroded and unmeasured ribs are scored.

Unit systems
------------

The criteria with an absolute reference value (HIC, BrIC, PVP) need to know the
deck's unit system; the strain and force criteria are dimensionally
self-consistent and do not.
:class:`~HBMToolbox.InjuryExtractor.criteria.UnitSystem` carries the conversion
factors, and the default is
:data:`~HBMToolbox.InjuryExtractor.criteria.KG_MM_MS` (the LS-DYNA HBM standard:
time in ms, acceleration in mm/ms², angular velocity in rad/ms).
:data:`~HBMToolbox.InjuryExtractor.criteria.T_MM_S` is provided for t-mm-s decks.

.. code-block:: python

   from HBMToolbox.InjuryExtractor import T_MM_S
   inj = InjuryExtractor(binout, deck=deck, unit_system=T_MM_S)

This is the easiest thing to get silently wrong: a HIC computed with the wrong
``g``, a PVP reported in the wrong power unit, or a Tibia Index fed N·m instead of
N·mm, is a plausible-looking number that is off by orders of magnitude.

Preparing once, evaluating many times
-------------------------------------

The element criteria read a lot of data. Each has a ``prepare_*`` that does the
expensive work **once** -- read the channels, compute the principal strains, reduce
to a per-element peak -- and returns a cache whose ``evaluate(...)`` is then a cheap
array operation. Use it to sweep a threshold, a filter or an age without re-reading
the binout:

.. code-block:: python

   cache = inj.prepare_csdm(part_ids=[700])
   for t in (0.10, 0.15, 0.20, 0.25):
       print(t, cache.evaluate(threshold=t).fraction)

What can be varied on a cache is what does not change the *reduction*: the
threshold, the filter, the rib age. The PVP ``variant`` and the element selection
cannot -- those need a new ``prepare``.

Running several metrics at once
-------------------------------

:meth:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor.run` takes a list of **specs**
(:mod:`~HBMToolbox.InjuryExtractor.specs`) and computes them in one pass, sharing
the reads: HIC and BrIC requested for the same head node read ``nodout`` once.

.. code-block:: python

   from HBMToolbox.InjuryExtractor import HicSpec, BricSpec, CsdmSpec, PvpSpec

   report = inj.run([
       HicSpec(node=100001),
       BricSpec(node=100001),
       CsdmSpec(part_ids=[700], threshold=0.25),
       PvpSpec(part_ids=[700], variant="tensor", mps_filter="MPS95"),
   ])
   report.hic.value, report.csdm.fraction, report.pvp.value_si
   fig, axes = report.plot()          # every plottable metric, stacked

The :class:`~HBMToolbox.InjuryExtractor.extractor.Report` keeps the curves the
metrics were computed from, so plotting never re-reads the binout. Individual plots
live in :mod:`~HBMToolbox.InjuryExtractor.plots`.

Filtering
---------

:func:`~HBMToolbox.InjuryExtractor.filters.cfc_filter` is the SAE J211 CFC
(phaseless 4-pole Butterworth) filter. It is the only place ``scipy`` is
imported, and it is **opt-in everywhere**: nothing in this package filters a
channel unless it is asked to.

Where it is offered, and what each criterion wants:

===================  ==============  ==========================================
criterion            ``cfc``         the class it is defined on
===================  ==============  ==========================================
HIC                  parameter       1000 for head acceleration [SAEJ211]_
BrIC                 parameter       60 or 180 for angular velocity
DAMAGE               **60**          [TB035]_ prescribes it; see above
PVP                  parameter       none prescribed; filters the strains
                                     before they are differentiated
Cross-section force  parameter       none -- it reports a section, not a
                                     criterion
Tibia Index          parameter       **600** (J211 / FMVSS 208), and an
                                     unfiltered one warns
Chest deflection     **180**         J211; the deflection is filtered, not
                                     the coordinates
Nodal history        parameter       none -- it reports a channel; the
                                     resultant is formed after the filter
===================  ==============  ==========================================

Two rules apply wherever a filter does.

**Filter the components, not the resultant.** J211 filters each channel and the
resultant is formed from the filtered ones. A resultant is a norm, so the orders
are not interchangeable: taking it first rectifies the channel noise into a
positive bias that the filter then smooths rather than removes, always upward.
Everything here does it in that order -- ``_resultant_accel`` for HIC, per
channel for BrIC and DAMAGE, per component for a cross section -- and it is the
order to use by hand too.

**One record, one sample interval.** The filter's coefficients come from a
single ``dt``, so the time vector has to be one a single ``dt`` can stand for.
:func:`~.criteria.check_uniform_time` checks it: strictly increasing (a restart
concatenated into the same binout is not -- the states between the dump and the
point the run stopped are written twice, and time steps backwards in the middle
of the channel), then evenly stepped. The uniformity tolerance is deliberately
loose, because LS-DYNA writes a database entry at the first solver step at or
after each output interval and the interval it actually writes therefore
jitters; what the check is pointed at is the interval *changing*, which moves
the step by a factor rather than by a step.
:func:`~.criteria.check_monotonic_time` is the weaker of the two, used where a
non-uniform vector is genuinely fine -- :func:`~.criteria.strain_rate`
differentiates against the vector itself.
