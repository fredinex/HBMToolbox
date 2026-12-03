# TODO

Open work for pyHBMToolbox. The full design lives in
[`HBMToolbox/DynaParser/planning.txt`](HBMToolbox/DynaParser/planning.txt); this
file tracks the loose ends. What has already landed is in
[`CHANGELOG.md`](CHANGELOG.md) — nothing is repeated here.

Items are ordered most-important-first, within each section and across the
sections themselves: first writing or reading a wrong deck silently, then wrong
answers from a check that reports success, then missing capability, then
accuracy and performance polish.

[Optional features](#optional-features), at the end, sits outside that ordering.
Those are proposals rather than loose ends — capability the library never had and
never promised, written down so the case for each exists before anyone starts one.
Within that section the order is payoff over effort, judged against what is
already in the tree.

`model/ids.py` is the single id-reference registry — which fields of which
keyword carry an id of which kind — plus the remap engine over it (`remap_ids`,
with `offset()` / `substitute()`). It is declarative and auditable: a keyword
class either declares its references or is reported by `undeclared_classes()`,
so a remap says whether it was total instead of silently leaving a stale id.
That audit is closed: every registered class now declares its references or is
on record as holding none, and a test fails if a new keyword arrives without
one. A model reduction already decides what survives by reading it, and several
of the items below are largely a matter of doing the same.

## DynaParser

- [ ] **Broader keyword coverage.** Add more `*MAT_*`, `*CONTROL_*`,
      `*DATABASE_*`, `*EOS_*`, `*AIRBAG_*` variants as needed.

## Tools

The first item is a check that can report success wrongly, and can be worked
on from the model alone. Each of the others waits on an input the repository
does not have, and says which.

- [ ] **`enforceContacts`: its own verdict is not the checker's.** After the
      fixes of 2026-11-14 (another sheet of the surface or a way round a rim
      read as a crossing; a kriged node measured against the facets it is a
      corner of) a 3 mm move of an organ on THUMS AM50 v4.1 leaves 1–15
      penetrations where an unenforced morph leaves 132–1 210 — but three things
      are still wrong. `contacts_penetrating` counted 19 where
      `PenetrationChecker` found 10 (`TargetMorph.ok` and the `morph_to_target`
      recipe decided on it until 2026-11-15). Most runs had substeps that did not
      converge within `max_iter`. And it tests nodes, not edges: 10–20 crossed
      edges remained in a third of the cases. *Done 2026-11-15 for
      `morph_to_target`:* its verdict is now `PenetrationChecker`'s, measured
      round the kriged nodes before and after (`TargetMorph.contacts`: new,
      deeper, newly crossed), and the recipe fails on it. *Done 2026-11-15, the
      side of a node per sheet of the master:* where three facets meet at an
      edge the sheets are wound each its own way, and a held node sliding
      across had its holding plane turned over. In the same twelve cases no
      crossed edge is left, the penetrations are 1–11 and no node moves beyond
      3.32 mm (was 4.44). *Still wanted:* the same verdict for a bare
      `KrigingInterpolator.enforceContacts` (its `contacts_penetrating` is
      unchanged), and the last unconverged substeps. Most are gone since a
      node in a fold of the master is held on both facets (2026-11-15: 51 of
      72 substeps -> 8); in those left a node keeps its facet and is moved in
      turn by its master and by the partner nodes its own facets give way to
      -- the two sets of bounds are solved one after the other, not together.
      An edge test in the enforcement itself has no case left that asks for
      it; crossed edges are reported, not prevented. A fourth point is by design and warned
      (`contacts_unanchored`): nodes a kriged part shares with parts that do
      not move deform those parts. Numbers and method:
      `changelog.d/Library/20261114-*`, `20261115-*`.
- [ ] **Material audit: a strain-rate estimate off the model alone.**
      `rates_from_run` measures each part's peak rate from a run's `elout`, and
      `MaterialAudit(rates=...)` holds each material to its own parts' rates.
      What a deck that has not been run still lacks is an estimate -- impact
      velocity over a characteristic length per part is the obvious one -- and
      it is a guess until compared against `rates_from_run` on a real run.
      *Waits on:* a THUMS run with `STRFLG = 1` and history output on the parts
      that matter; deliberately not built as an uncalibrated guess (2026-09-30).
- [ ] **Rigid-body positioning: the PRIMER interchange.** The positioner itself
      has landed (`Tools.positioning`, `scripts/positionModel.py`), and `*POSITION`
      reads and writes as a posture (title, then per assembly a centroid and a 3x3
      of direction cosines) — but a solved posture cannot be handed back to PRIMER.
      *Remaining:* turning a solved `Posture` into a `*POSITION` (as a *further*
      position, never over the reference one) and a `.daf` writer
      (Primer23UsersManual 20.5) so PRIMER can read the angles. Four conventions
      also need pinning — the notional centroid, the Euler order, the frame the dof
      digits name without a joint stiffness, and which side of a joint the shared
      node follows. Plan and phases:
      [`HBMToolbox/Tools/positioning/planning.txt`](HBMToolbox/Tools/positioning/planning.txt).
      *Waits on:* a model positioned in PRIMER to pin the four conventions against;
      the writers without them would be guesses. (Positioning the *soft tissue*
      of a model with separately modelled muscles is a project of its own.)
- [ ] **Multi-dimensional tables: the fields that do not state their levels
      yet.** `Tools.units` converts `_3D` / `_{X}D`, `_COMPACT` and `_MATRIX`
      nests level by level from `CurveUse.nested`, which today covers GISSMO
      LCSDG / ECRIT / FADEXP, FU_CHANG TBID and `*MAT_024` LCSS. Every other
      field reaching a nest leaves it alone and says so -- honest, but the
      thermal materials (`*MAT_106` LCSS: temperature over rate, `*MAT_224` /
      `_264` BETA / LCI) will each need their depth table.
      *Waits on:* those materials becoming modelled keywords (DynaParser,
      "Broader keyword coverage").

## ObjectiveRatings

- [ ] **The magnitude score does not reproduce CORAplus exactly.** `E_M` is the
      one sub-rating that misses: up to 0.0105 over the standard's Annex A, against
      better than 0.005 for the corridor, phase and slope scores and an exact match
      on the shift and every grade. The cause is known and is in the standard, not
      in the code — ISO/TS 18571 prescribes "classical DTW" with a squared local
      cost and constrains the warping path no further, while CORAplus evidently
      does constrain it; unconstrained, the deviation is up to 0.22. The
      Sakoe-Chiba band of `DTW_BAND = 0.1` that brings it to 0.0105 was *fitted to
      those 15 pairs*, not read off a specification, and no documented step pattern
      or slope constraint reproduces it. Either pin the real constraint (the
      CORAplus binary runs here and can be probed with synthetic pairs designed to
      separate the candidates) or decide the residual is acceptable and stop
      calling it a deviation. Until then `R` is good to ~0.0023, which has not
      moved a grade on any case tried.
- [ ] **`automatic_interval` is unverified.** It is CORA's interval rule, not
      part of ISO/TS 18571, and every Annex A case states its interval explicitly —
      so nothing in the reference fixtures exercises it and it is the one piece of
      the module no published number covers. `B_DELTA_END` (the flat-tail trim) is
      the part most likely to be wrong, since it is described in prose and shown on
      a hand-worked example rather than defined. Verifiable against the CORAplus
      binary by running it with `T_MIN/T_MAX automatic` and reading back the
      `t_min`/`t_max` it reports per signal.
- [ ] **Rating more than one signal at a time.** A rating covers one curve pair;
      an assessment covers a load case. CORAplus aggregates signal → sub-load case
      → load case → total on per-level weighting factors, and a dossier is quoted
      at those levels, not per channel. The `Rating` dataclass and its weights are
      already the right shape to nest; what is missing is the aggregate and a
      decision on what its `notes` mean (a caveat on one signal has to survive into
      the total, or the total is the thing that reads as clean while a signal
      underneath it is not).

## SolverHealth

- [ ] **Negative volumes and error terminations are not seen at all.** They are
      the two failures that leave no usable trace in a binout — a run that died on
      a negative volume can leave every channel looking reasonable up to the moment
      it stopped — so `SolverHealth` names them in every summary rather than
      pretending to cover them. Reading them means a **`d3hsp` reader**, which
      nothing in the tree provides: the initial part table (mass, and the
      per-part timestep listing), the negative-volume and error-termination
      messages, and the normal-termination line. `messag` carries the same
      terminations in a smaller file and is the cheaper half. Deliberately kept out
      of `complete`, which is about channels this check was pointed at and would
      stop meaning anything if a permanent limitation were folded in.

## Optional features

- [ ] **`flatten_unit_transform(deck, marker)` — bring one include into the
      deck's units on request.** The library does not apply FCTMAS / FCTLEN /
      FCTTIM, and `validate()` now reports every marker that carries them
      (`complete` is False for such a deck). What it has no way to do is *act*
      on that report: the only route today is to convert the whole deck, which
      is a different operation. The pieces exist — `Tools.units` knows the
      dimensions, `_subtree()` walks the files under a marker, and a synthetic
      `UnitSystem(mass=FCTMAS, length=FCTLEN, time=FCTTIM)` against a unit one
      yields exactly the factors the card means. It would run the converter over
      the subtree, then `set_factors(1, 1, 1)`, and hand back the converter's
      own report — so what could not be classified is named rather than
      silently left in the old system. FCTTEM would stay out of scope: a named
      temperature conversion is not a factor, and `CtoF` has an offset.

Not open work — candidates. Each says what the toolbox already has that the
feature would stand on, so the build/skip decision is about the remaining part
rather than the whole thing.

- [ ] **The other two metrics in the CORAplus manual.** `ObjectiveRatings` has
      the registry, the corridor score and the signal preparation; what is missing
      is two metrics that reuse all three. **CORA** proper (manual §5-6) is the
      corridor score already implemented, combined on its own weights with a
      cross-correlation rating of progression, phase shift and size — still widely
      quoted, and the `G_1`/`G_2` split its control files carry. **ISO/TR 9790**
      (manual §7) is the biofidelity rating: corridor, peak and high/low-peak
      methods over a catalogue of load cases, which is the natural pairing with
      `InjuryExtractor`'s criteria catalogue. Both are a module that computes a
      `Rating` and calls `register`.
- [ ] **The criteria still missing from `InjuryExtractor`.** Present: HIC, BrIC,
      DAMAGE, CSDM, MPS, PVP, rib fracture (with Weibull / Larsson risk), section
      forces, Tibia Index, chest deflection (1 or 4 points). Absent and worth
      having: UBrIC, the neck criteria (Nij / Nkm), the Viscous Criterion (it
      would reuse chest deflection's history; what it needs is a chest-depth
      convention per model). Purely additive. The risk-curve layer (`InjuryExtractor.risk`) holds
      HIC AIS3+, BrIC AIS4+ (MPS and CSDM) and DAMAGE AIS2+; a new criterion's
      curve is one `RiskCurve` there.
      Still to transcribe, each from its paper: HIC's other AIS levels
      (Eppinger 1999), BrIC's other AIS levels and the 2017 revision (Takhounts),
      and the neck curves NHTSA states beside HIC's (73 FR 40016, eqs. 3-5) once
      Nij exists.
      *What the literature actually supplies, surveyed 2026-09:* HIC has long
      established curves (Eppinger 1999); BrIC has AIS-level curves in Takhounts
      (2013), revised 2017. **CSDM** has Weibull parameters in that same paper, but
      only for **AIS 4+** (the animal data behind it were DAI) and fitted
      *separately for SIMon and for GHBMC* — which is published evidence that the
      curve does not transfer between brain models. No THUMS-specific CSDM risk
      function was found, so a CSDM layer would be GHBMC-only and would have to
      refuse rather than default elsewhere; several reconstruction studies also
      report MPS predicting DAI better than CSDM-0.15/0.25, so MPS may be the
      better first target. MPS itself has model-specific *thresholds* (Kleiven,
      Ghajari, Zhang) rather than fitted curves. PVP has no probabilistic IRF of
      this shape. The coefficients for any of these have to be transcribed from the
      papers; the NHTSA copies of Stapp 57 refuse automated fetching. Guide:
      `docs/guide/injury.rst`, section *Injury risk functions*.
- [ ] **DAMAGE: the AIS4+ risk curve, and the window for an HBM.** TB 035 plots
      an AIS4+ curve beside the AIS2 one but publishes coefficients only for AIS2,
      so only AIS2 is implemented — the other needs a source. And
      `damage_window` implements the protocol's secondary-contact rule with THOR's
      4.2 kg head and its upper-neck load cell; on an HBM both come from the model
      (head mass from `MassProperties`, the neck force from a `*DATABASE_SECFORC`
      cross section), so the window could be derived rather than parameterised.
- [ ] **Anthropometric personalisation.** Morph a baseline HBM to a given
      stature / BMI / age / sex. The engine exists — `morph_to_target` kriges
      groups of parts onto a target while keeping them attached and out of their
      contacts — so what is missing is the target side: scaling a skeleton
      segment by segment, a target generator from anthropometric data, and the
      landmark metadata per model family. This is the largest gap against PIPER,
      and the 2026 protocols' wider range of occupant sizes is what makes it
      matter. It is a project rather than a feature; the plan, revised
      2026-11-14 with the first decisions taken (THUMS AM50 v4.1, dimensional
      targets, stature before BMI).
- [ ] **Gravity settling and seat coupling.** The positioner produces a posture,
      not a model sitting in a seat. Wanted: a generator that takes a posed model
      plus a seat and writes the settling run (`*LOAD_BODY` ramp or prescribed
      motion, the contact set, `dynain` / `*INTERFACE_SPRINGBACK` handoff into the
      crash run), and a check that the settled state is usable — residual velocity,
      penetration, how far the spine drifted from the posture that was solved for.
      An active model needs the settling phase anyway to initialise its muscle
      controllers, so this is also the prerequisite for anything active.
- [ ] **Belt fitting.** Route a lap and shoulder belt over a posed model and emit
      `*ELEMENT_SEATBELT` with retractor, slipring and pretensioner. The belt path
      differs measurably between HBMs at identical anchorages (abdominal shape
      drives it), so it cannot be copied across a morphed family — which is exactly
      why it should be generated rather than hand-routed. `Tools.surface` and
      `Tools.projection` are most of the geometry, and the seatbelt keywords
      already parse.
- [ ] **Parameter-study driver.** Deck writing, id remapping and criteria
      extraction together are most of a DOE harness: sample occupant, posture and
      restraint variables, emit a deck family, collect the criteria of every run
      into one table with the sample that produced it. The model merge with id
      offsets it wanted first has landed (`Deck.merge` / `plan_merge`).
- [ ] **HBM-family metadata.** THUMS, GHBMC, VIVA+ and SAFER name the same
      anatomy differently. A per-family mapping — part groups, landmarks,
      cross-section locations — would let one injury template or one check run
      across families instead of being written per model. Low value alone; it is
      the thing personalisation and belt fitting would both otherwise invent
      privately. A first piece exists: the anatomy file of `Tools.positioning`
      (`AnatomySpec`: which parts are bone, muscle, tendon, ligament, fibre, the
      joint tree). Steps 1 and 6 of the personalisation plan extend it by the
      remaining tissue classes and a landmark table — build those here, once.
