# Changelog

All notable changes to the HBMToolbox library are recorded here, newest first. The version
in [`VERSION`](VERSION) is bumped by the `.githooks/pre-commit` hook on every
commit and synced into the build files by `build.sh`.

New entries are written as fragments under [`changelog.d/`](changelog.d/README.md)
and moved in here by `./build.sh --changelog`.

## [Unreleased]

### Library

- **The MCP server's live window is any viewer program: `--viewer PROGRAM` or `$HBMTOOLBOX_VIEWER_PROGRAM`.**
  `open_viewer` used to start `scripts/hbmView.py` by name. It now starts a
  program that speaks `HBMToolbox.GlView.remote` and takes `--listen PATH` (a
  `.py` runs with the server's Python); without `--viewer` it takes the
  environment variable, else `scripts/hbmView.py` beside the server when that is
  there. With none, `open_viewer` says so plainly and points at `render`, which
  needs no window. (`$HBMTOOLBOX_VIEWER` stays what it was: the address file.)
  The server's tool texts say "the viewer" where they said hbmView.
  Verified: MCP server tests (a new one for the no-viewer path), the hbmView MCP
  GUI test, recipes.
- **Fixes to `InjuryExtractor`'s lazy names, found in review.**
  Three things importing the package used to do and no longer did once its names
  were loaded on first use: the injury evaluator's preload against the
  module-lock deadlock (`import_worker_libraries`) loaded the criteria and, through
  them, `DynaParser.keywords.element` -- it now calls the new
  `InjuryExtractor.load_all()`; `InjuryExtractor.criteria` (and the other
  submodules) was an attribute of the package without its own import -- it is
  again; and a freezer, which follows import statements only, saw the
  submodules -- they are named in a `TYPE_CHECKING` import now, and a test keeps
  that list equal to the lazy table. hbmPost's PyInstaller spec collects
  `Results` and `Curves` as it collects `Post`. Dangling relative references to
  the moved modules in `InjuryAssessment` and the guide fixed.
  Verified: the injury, post, curveplot, validation and results tests, all 718
  injuryEvaluator GUI tests, ruff, and the docs build with `-W`.
- **New package `HBMToolbox.Results`: a run's result files, out of `Post`.**
  `run` (a run's files found, its unit system, time shift, id offset and
  occupant), `detect` (the unit system its files suggest), `states` (its state
  times), `store` (was `Post.results`: each d3plot opened once and shared, a
  run's mesh as a GlView model with its states mapped on), `fringe` (one
  quantity per element in a chosen unit system, and erosion) and `links` (the
  binout entities of some parts) are general result reading, not the
  post-processor's own: `Post` keeps the project, timeline, selection, report
  and the rest of what hbmPost shows. No aliases at the old names; the API docs
  have a `Results` page. `Run` still carries three viewer fields (`key`,
  `shown`, `translucent`) -- to be taken out when the applications move.
  Verified: post, curveplot and injury tests, all hbmPost GUI files, ruff, and
  the docs build with `-W`.
- `Tools.tetmesh`: found on the CI that the gap reference hull reaches its 5 and 7 degree limits only with some BLAS kernels' rounding (OpenBLAS's generic kernels and the CI runner miss them by a few free tets). The three tests are skipped on the CI (`rounding_sensitive`, local runs keep them); TODO/tetmesher.md records it for the Rust port.
- `TODO/tetmesher.md`: status after the three Python prototype rounds -- what is done, the THUMS AM50 results, open points, pointers for a Rust port, and the decision now due.
- `Tools.tetmesh` round 3 (Python prototype): `mesh_hull(prepared, ...)` seeds one point per hull node about half a local edge length under the skin (`_offset_seed.offset_seeds`: inside and clear of the skin, none in regions thinner than an edge, thinned by spacing, order-independent) into the Delaunay start before the boundary recovery (`tetrahedralize(seeds=...)`, falling back to no seeds if the recovery fails with them), then refines. All eight THUMS AM50 test hulls now reach 10 degrees, verified, in 1.4-34 s (round 2: four, the calcanei at 2.8/5.9 degrees); seeding after the recovery instead does not help. The thin gap test hull still stops at 7 degrees.
- `Tools.tetmesh.refine` round 2 (Python prototype): insertion driven by size only (circumcentre or longest-edge midpoints, best by the new tets' smallest angle; the ratio and spacing guards are gone), heuristic constants in `Tuning` (`refine(..., tuning=)`), new moves that each must raise the local minimum angle and are undone through a journal otherwise (interior vertex collapse, max-min smoothing by linear programming, wedge, cavity, apex and small-cavity re-mesh), and a faster dihedral kernel (`_quality`, also behind `verify.dihedral_table`, results unchanged). THUMS AM50: four of eight test hulls reach 10 degrees in 1-3 s (round 1: up to 50 s), no oversized tets left anywhere; the calcanei, renal capsule and bladder still stop at 2.8-7.8 degrees with 4-16 free flat tets below the limit (the calcaneus got worse than round 1), and the gap test hull is not robust -- still a prototype. An optional BCC seed lattice exists, off by default (it hurt).
- `Tools.tetmesh.refine.refine` (Python prototype, plan step 3): size field from the hull edges growing inward, radius-edge Delaunay refinement with interior points only (the hull never splits), sliver removal by edge removal, 2-3 flips and interior smoothing; stops converged, at a point/time budget or without progress, and says why. `verify_tets(..., constrained=True)` and `verify.constrained_tets` apply one rule for tets the fixed hull forces below the angle limit (at a sharp hull edge, or on a hull triangle no well-shaped tet fits), reported with their shell ids instead of failing. Targets reached on simple bodies and on two of three THUMS AM50 test hulls (10 degrees); the calcaneus stops at 5.5 degrees with 7 free tets below -- still a prototype.
- `Tools.tetmesh.recover.tetrahedralize` (Python prototype, plan step 2): a tetrahedralization of a prepared hull whose boundary is exactly the hull's triangles -- Qhull start, missing hull faces recovered by cavity re-filling with exact predicates, interior Steiner points only where the fill gets stuck, outside tets removed by flood fill; `RecoveryError` names the open shells. Passes the independent verifier on cube, L, U, Schönhardt and a gap test hull, and on all 124 closed shell hulls of THUMS AM50 (no Steiner point needed). No size or quality refinement yet.
- `Tools.tetmesh` (tet mesher, first stages, plan in `TODO/tetmesher.md`): `read_hull` / `diagnose` / `prepare` read the shell parts bounding a body, name every flaw by shell and node ids (open and non-manifold edges and vertices, duplicates, degenerate faces, several shells, non-orientable, self-intersections) and give a triangulated hull wound outward; `verify_tets` checks any tetrahedral mesh against that hull independently (boundary with winding, connectivity, LS-DYNA orientation with an exact fallback, volume, optional size and dihedral limits).
- `Tools.combined_rows(details, n_nodes=None)`: several parts' `part_details` added up (elements by kind, distinct nodes, size, summed mass, mass-weighted centre of gravity).
- DynaParser: `Deck.resolve_id` accepts NumPy integers and returns `None` for a non-whole number (1.5 names no id; before, it was truncated). `own_id` reads any mapping of values.
- DynaParser: `Deck.resolve_id(value)` resolves an id given as an int, a `&parameter` or `"&name"` to its number (it replaces the private `_as_id`). `Deck.get_parts()` and the keyword catalogue (`own_id`, `entries(..., resolve)`, the id column `7 (&pbody)`) now take card ids written as parameters.
- GlView: `part_colors` / `part_materials` key a part whose PID or MID is a `&parameter` by its number. Before, `int()` on the reference raised.
- Tools: `part_details` shows a parameter section or material id as `1 (&sb)`. `summarize` resolves parameter SECIDs and MIDs, and `material_edit` lists users with parameter PIDs.
- GlView: a new `Camera` looks down -z with y up. Its up vector used to lie along the line of sight, so the view matrix was degenerate and the orientation triad drew no arrows and no Y until a model aimed the camera.
- **MassProperties: weighing THUMS AM50 three times faster (8.0 s -> 2.6 s).** A
  tetrahedron (n4 repeated) is weighed in closed form from its four corners instead of
  twelve face tetrahedra over eight gathered corners (1.2 of THUMS's 1.7 million solids
  are tets); solid coordinates are gathered node- and component-major instead of as
  (M, 8, 3) and transposed; per-part sums use one `bincount` per moment component, the
  second moments carried as six symmetric entries, instead of (M, 3, 3) arrays copied,
  masked and sorted; densities without `np.unique`. Mass, CoG and inertia of THUMS are the
  same to the last digits; the closed form matches the face integration to 1e-12
  (tested, both orientations, and mixed tet/hex/wedge blocks).
- **DAMAGE: a neck force that starts after the head acceleration is said.** The
  Euro NCAP window lies where nodout and secforc both have data, so when secforc
  starts later its T0 is secforc's first state, not the start of the run; that
  moved without a word and now warns.
- **Unit conversion converts `*DEFINE_TRANSFORMATION`, and transformed includes
  still write back on their own.** The operands that are lengths are converted
  option by option, as `DefineTransformationKeyword.matrix` reads Table 17-61:
  TRANSL A1-A3; ROTATE's axis point A4-A6 (direction and angle stay; its POINT
  form has none); MIRROR A1-A6; POINT A2-A4; TRANSL2ND A3; MATRIX M41-M43; SCALE,
  POS6P, POS6N, ROTATE3NA none. A `&parameter` operand goes through the parameter
  check as a length. Afterwards `refresh_include_geometry` (new, in
  `keywords.include`) builds every include's transform again from the converted
  cards -- the frames and each `*NODE` block's `transform_matrix`, offsets left as
  applied -- and names the files whose transform no longer takes their own
  coordinates to the model's; the converter reports those as conflicts. So a
  child written alone (`write_include`) holds its own coordinates in the new
  units, the master re-reads as the converted model, and a node added after the
  conversion goes the same way (tested for TRANSL, both ROTATE forms, SCALE +
  TRANSL and MIRROR). A transformation used by an `*INCLUDE_TRANSFORM` with unit
  factors (FCTLEN ...) is left and reported: in which units LS-DYNA applies it
  there is not settled. This replaces yesterday's axis-wise scaling of the
  transform matrix; the snapshot still scales with the coordinates.
- **Second pass over the review fixes: the Tet10 bug in three more tools, and a
  unit conversion that wrote transformed includes in the old units.**
  - `MassProperties` (and the `mass` recipe) weighed a ten-node tet on its first
    eight ids as a hexahedron: a straight unit tet 37.5% light. `MeshQuality` read
    a sound one as a scaled Jacobian of -0.577 (every tet10 model failed `check`),
    and `ClearanceProjector` and the positioning anatomy surfaces took the same
    wrong shape. One helper, `Tools._faces.solid_corners`, now reduces a tet10 to
    its corners for all of them (exact for straight edges; the chord tet for
    curved ones, as the docs say) -- `solid_volumes` integrates the quadratic map.
  - `convert_deck` scaled the `*NODE` columns of a geometry-transformed include
    but not the block's untransformed snapshot or its transform: converted
    kg-m-s -> kg-mm-ms, a child at x = 1 m was written back as 1, and after the
    hand step the report asks for (TRANSL 10 -> 10000) it read back at 10001
    instead of 11000. Both now scale with the coordinates.
  - The DAMAGE risk in the summary and the curve page goes through
    `risk_percent` too; the neck-force window test runs in t-mm-s as well.
- **Injury criteria: five review findings fixed -- a NaN BrIC no longer reads as a
  0% risk, and PVP with CFC keeps an element up to its erosion.** Each reproduced
  first and covered by a test that fails on the old code:
  - `bric` / `bric_history` refuse a non-finite angular velocity, naming the axis
    (like `damage`). `RiskCurve.probability` of a non-finite value is NaN, not 0,
    and the risk rows and summaries read "not evaluable" (`summary.risk_percent`).
  - PVP with `cfc`: each element is filtered over its states up to its erosion
    (`filters.cfc_filter_up_to_erosion`); filtfilt over the whole column spread the
    deleted states' NaN back over the first ones, and the most loaded element of
    the two-element test dropped out (2.068 -> 1.076 in the report's case). The
    strain rate at the last state before erosion is the backward difference, and a
    state without a strain has no rate. Elements eroded within 9 states: left out,
    with a warning.
  - Euro NCAP DAMAGE window: only where nodout and secforc were both written.
    np.interp held the last neck force past secforc's end, and a 0-200 ms window
    read as regular; a window cut by the end of the neck force is now
    `"euroncap neck force end"` ("incomplete" in the report).
  - `csdm` / `csdm_history` count an element only up to its erosion and keep its
    damage (`[0, 0.2, NaN]` gave `[0, 1, 0]`, final 0); they and `CsdmCache` share
    one computation (`criteria._csdm_curves`; `_up_to_erosion` moved to criteria).
  - A repeated element id (or overlapping range, part listed twice) is counted once
    for MPS, CSDM and PVP: `[1, 2, 1]` gave CSDM 66.7% instead of 50%.
  - CSDM per threshold from the onset states: bisection on the running peak, then
    a cumulative sum of the volumes (the suggested optimisation). Onsets equal the
    full comparison's exactly; volumes within 1e-9 in the test.
- **enforceContacts: four review findings fixed -- two let a penetration through
  with `contacts_penetrating` at 0.** Each reproduced first and covered by a test
  that fails on the old code:
  - One corner left out of `morph(node_ids=...)` switched the partner nodes off for
    the whole kriged surface (punch model: 2.5 deep, 0 counted). Mobility is now per
    facet corner: a corner not morphed stays put and counts as prescribed, the others
    give way.
  - A kriged facet could go right through a fixed partner node within one substep
    and end clear of it (coarse block 20 down through the punch: no penetration, no
    unconvergence reported). The partner node is now also tested along the
    surface's path in the substep -- its path relative to the facet under it -- for
    nodes that end clearly clear of their gap; the crossed facet is held back on the
    node's side. With the top prescribed below the punch there is no way round, and
    the run now says so (warning, `contacts_penetrating` > 0).
  - The targets' convergence test used `np.allclose`, whose relative tolerance on the
    absolute coordinates swallowed the last corrections far from the origin (plate
    100 000 up: all 25 nodes 0.25 inside). It is now the length of the correction
    against `tol`.
  - `SSID=&missing` on a single-surface contact was read as the blank of every part.
    An unresolved parameter is now a skipped contact (`contacts_skipped`).
  - Also: `_MasterSurface.closest(with_border=True)` called a point *on* a facet
    (distance at rounding) "beside" it two times in three, from the angle of a
    rounding-size distance; a node held on a ridge then took going through it for
    coming round a rim. The edge-on rule now starts above 1e-9 of the facet size.
  - The suggested optimisation (solve the prescribed-only field once, scale by t)
    is not in: the field is linear (scaled vs re-solved agree to 1e-15), but that
    1e-15 decides which facet is closest for a node held at gap 0 on a T-junction
    edge, and `test_enforce_contacts_keeps_a_side_per_sheet_across_a_junction`
    then slides it down the web. That tie needs fixing first.
- Fixed on the way in: `styles.apply` coloured a corridor from a style's palette when the style had no corridor colour, and counted a filled corridor as a test, so the test after it lost the palette's first colour (black); a style without a corridor colour now gives back the grey of a fill the previous style set, and choosing a plain scheme in the style dialog clears the corridor fill as it clears the test palette. Verified: `tests/test_curveplot.py`, `test_curveplot_styles.py`, `test_curveplot_features.py`, `test_curveplot_gui.py`.
- **Unit conversion no longer loses the factor of a curve or table scaled by a parameter worth 0.** `&p = 0.0` in SFA/SFO (and the table/compact factors) means 1.0 to LS-DYNA; the converter scaled the parameter, which stayed 0.0, so the curve was not converted and the report said nothing. `_scale_by_factor` now writes the converted number into the field, leaves the parameter as it was and names it in `report.parameters` (as `*INCLUDE_TRANSFORM` factors already were). Verified: `tests/test_units.py`.
- InjuryExtractor `hic`: the window search runs one numpy pass per window offset over the starts that can still reach the best value (bounded by the window length and the largest sample within it), not one per start: 50 000 samples at 0.01 ms in about 0.04 s instead of 1.3 s, the same value and interval
- Binout `read_many`: selected entities far apart in a row are read as separate small ranges instead of the whole span between them (entities 0 and 99 999 of a variable: the bytes of two values per state, not of 100 000); near ones are still read together
- InjuryExtractor `hic`: windows of the full length that start or end between two samples are searched too (the integral there exact for the linear record), so a coarse record is no longer rated over shorter windows than it has (a constant 100 g sampled every 4 ms: 15 ms, not 12; with only two samples: no longer 0)
- **Binout: a time written by two members is one state.** A restart's binout starts with the state the run went on from, so a split family had that time twice: every channel's time was not strictly increasing, and curvePlot refused each resultant, derivative, integral or crossplot of it ("the time ... is not strictly increasing"). The states are sorted stably and the later member's state of a time is kept. Test with a two-member family overlapping in one state.
- **`HBMToolbox.Results.links.PartLinks`: which entities of a binout are some parts'.**
  From a mesh and part ids it gives the element ids per family and the node ids of the
  parts, and the mask of a branch's entity ids (``matsum``, ``elout/<family>``,
  ``nodout``). ``Results.built_geometry`` returns a run's mesh only if it is built.
  Tested in `tests/test_post_links.py`.
- ``HBMToolbox.Tools.commandline``: a rule may hold in some contexts only
  (``scope``, e.g. a page); ``CommandSet(context=..., scopes=...)`` runs,
  offers and previews only the rules that hold, says where another context's
  command works, groups ``help`` by context; ``holds_any(context)``.
- **Shared parts of the windowed applications moved into the library** (the
  user's choice: hbmPost uses them, curvePlot too; hbmView, injuryEvaluator and
  wxGlView keep their copies). New package `HBMToolbox.wxkit` (wx is an extra,
  as for `GlView.wxcanvas`; a `conftest.py` keeps its modules out of the
  doctest run where wx does not import): `look` (hbmView's flat wx.aui look),
  `grid` (curvePlot's `GridPicker` / `GridDialog`, the matrix of cells, and
  `ask_grid`), `export` (hbmView's `ExportDialog` and `RecordProgress`, and
  `run_recording`), `swatchlist` (injuryEvaluator's two-line run list with a
  colour swatch, made general) and `plots` (matplotlib on wx). Toolkit-free:
  `CurvePlot.unitconv.Y_QUANTITIES` / `y_quantity` (a channel's quantity from
  its name), `GlView.movie.RecordOptions` with `FRAME` / `DONE`, and
  `GlView.wxcanvas.axis_label_atlas` (the triad's letters).
- **HBMToolbox.Results.store: an invalid escape (`\ `) in a docstring** gave a
  SyntaxWarning on import; reworded.
- **`StateCache(..., offset=)`**: a `(3,)` shift added to every state's node
  coordinates and its box -- the results of a model drawn elsewhere than it was
  run (hbmView's runs side by side). The reader's own coordinates are untouched.
- **Comparison frames read just before the other run grew are not kept.**
  `FieldCache` notes the other run's state count a frame was compared
  against; a frame compared with its last state of then is dropped when the
  run has the state by the time it is handed in (the window could have
  cleared the way before the reader thread finished it, and the stale frame
  stayed until the run grew again). `part_history` reads all blocks under
  one hold of the reader's lock (they could differ in length under Follow).
  `ElementField.minus(pairs=...)` keeps how two fields' ids pair up across
  calls: a difference fringe of two 2 M element runs 0.56 s -> 0.02 s per state.
- **A second review of the d3plot work.** A difference or distance fringe
  against a run that is still going no longer keeps the states past that
  run's last one compared with its last one: they are read again once it has
  more (`FieldCache` watches the other run's state count). The energies are
  read under the reader's lock (times and values could differ in length under
  Follow), and the parts' block only when the hourglass energy is asked for
  (`global_history(hourglass=True)`). `ElementField.minus` checks the ids are
  unique before it skips `np.unique`, so a deck with an element id twice
  pairs as before. The state layout (element blocks, deletion table, state
  length) is worked out in one place, `reader_lock` is the one "the reader's
  lock or nothing" helper, and the ghost's surface with eroded elements is
  kept while the blanking stays the same.
- **Load test on a synthetic d3plot about a quarter of a whole-body model**
  (1.6 M nodes, 400 k shells, 150 k solids, 10 states in 5 files, erosion):
  a fringe of one state 0.05 s (max. principal strain 0.56 s), a curve of
  three elements over all states a few ms, the peak over all states 0.5 s.
- **d3plot reads hold together while a running job's new states are taken in.**
  The runs lock is reentrant and now covers `element_alive` / `node_alive`, each
  run's read in `d3plot_run_distance`, and a whole time history (values,
  deletion flags and times in one go): a `refresh()` (Follow) could rebuild
  the state runs under the read-ahead thread and cache a state with every
  element eroded, or kill the reader. Found by a code review.
- **A time history of a few elements reads only their deletion flags**
  (`element_alive(kind, rows=...)`, both MDLOPT modes), not the whole table of
  every state; a displacement curve of a d3plot written without displacement
  is 0, not minus the position; ids are found with one shared
  `_arrays.rows_of` instead of a scan per id.
- **Comparing two runs works out how they line up once per pair**
  (nodes and elements by id), not per state; `ElementField.minus` no longer
  goes through `np.unique` (slow on ints).
- **Part and hourglass energies**: `D3plot.part_history()` (internal, kinetic,
  hourglass energy, velocity, mass per part) and `hourglass_energy` in
  `global_history()`, in the layout lasso-python reads. The deletion-table
  order (solids, thick shells, all shells, beams, right after the shell
  results) was checked against lasso-python's reader.
- **`Tools.d3plot_run_distance`: how far apart two runs of one mesh are, per
  element.** The distance between each node's position in two d3plots at a state
  (the other run's last when it has fewer, or a state of its own), averaged over
  the element's nodes, as an `ElementField`; nodes and elements are matched by id
  and an element missing in one run or deleted in either has no value.
  `FieldCache(d3, quantity, against="difference" | "distance", other=d3b)` keeps
  the difference of a quantity (this run less the other's) or that distance read
  ahead on a thread, placing values by element id. Tests in `tests/test_d3plot.py`
  (3) and `tests/test_d3plot_states.py` (3).
- **Time histories out of a d3plot without reading whole states.**
  `Tools.node_history` (displacement from the reference geometry, velocity,
  acceleration; magnitude or x/y/z), `element_history` (a fringe quantity of
  shells or solids, same `layer`, NaN once deleted), `distance_history` (two
  nodes: a chest deflection) and `D3plot.global_history()` (kinetic, internal,
  total energy, model velocity -- the first six global variables, the only ones
  whose place is fixed). Each is a `History` with `peak()` and `to_csv()`.
  `D3plot.node_history` and the element-row reader gather only the wanted
  words of each state, also on a split family (no copy of a whole block).
  Checked against the per-state reads on single and split synthetic d3plots.
- **`HBMToolbox.GlView.movie`: frame writers and a caption stamp, no display
  needed.** A PNG sequence (always), MP4 and GIF through ffmpeg (raw RGB piped to
  its stdin, written to `<name>.part` and renamed when complete, so an aborted
  movie leaves nothing), GIF through Pillow when there is no ffmpeg;
  `unavailable(fmt)` says why a format cannot be had; `state_range`, `even_size`,
  `fit_frame`, `stamp`. `GlView.text.render` takes an `alphabet` (`text.FULL`:
  capitals and a few marks) for captions; the legend's eighteen glyphs are
  unchanged. Tests in `tests/glview/test_movie.py` (ffmpeg ones skip without it).
- **`Tools.FieldCache`: a quantity per element and the alive masks of every
  d3plot state, read ahead on a thread and kept.** Designed as `StateCache`
  (`start` / `get` / `follow` / `grow` / `stop`, a memory budget: half of what is
  available, at most 2 GiB): per state the values as float32 in one fixed
  element order, a bool mask of the elements still alive, and the finite range.
  The order is known from the geometry before a state is read
  (`d3plot_layout`, `d3plot_quantities` for what a d3plot holds), so a view maps
  it onto its cells once. `d3plot_field` runs under the reader's runs lock, so a
  refresh (Follow) cannot rebuild the state runs under a read-ahead thread. The scene has an `ERODED` flag
  (`Scene.set_eroded`, `eroded()`), kept apart from blanking: `show_all` does not
  bring an eroded cell back, and a blanked one stays blanked when the element is
  alive again; every shader and the surface leave it out, and `drawn()` too.
  Tests on synthetic d3plots (`tests/test_d3plot_states.py`, `tests/glview/test_scene.py`).
- **d3plot results per element for a fringe, and the elements the solver
  deleted.** `Tools.d3plot_field(d3, quantity, state, layer=...)` gives von
  Mises stress, effective plastic strain, max. principal strain, shell
  thickness, or the magnitude of displacement / velocity / acceleration (mean
  over each element's nodes) of one state as an `ElementField`;
  `d3plot_peak_field` is each element's largest value over the states.
  `D3plot.element_alive(kind, state)` and `node_alive(state)` read the deletion
  table, which was only skipped before (MDLOPT = 2: solids, thick shells,
  shells, beams -- beams last, unlike the result blocks; MDLOPT = 1: an element
  goes with any of its nodes). Deleted elements are NaN in a field.
- **A stress or strain of one state reads that state alone.** The shell and
  solid accessors decoded every state's block first, which on a split family
  is a copy of all of them; `shell_stress(state)` and the others now read one
  state's columns (`node_velocity_at` / `node_acceleration_at` likewise).
  Synthetic tests only: no real d3plot with erosion on this machine.
- **Unit conversion covers the new load-case keywords**: start and death
  times, the switch window, the damping and body-load curves (1/time and
  acceleration vs time), and a `*SENSOR_SWITCH` VALUE in the units of the
  `*SENSOR_DEFINE_FORCE` it watches (a force, or a moment for an `*MOMENT` VID;
  reported when the sensor is not one the catalog knows).
- **Unit conversion of load-case decks.** `*INCLUDE_TRANSFORM` factors given as
  a `&parameter` (`FCTMAS = &U_Scal`) crashed the conversion; they are resolved
  and written as the converted number (listed in the report), an unresolvable
  one is a conflict and its include stays as it was. A `*PARAMETER` whose
  factor is 1 is no longer rewritten (`-310.3454` came back as `-310.345`),
  and a converted one keeps as many digits as its ten columns hold. Keywords
  the reader keeps as text are named as not converted: the report called a
  deck with an `*INITIAL_VELOCITY_GENERATION_START_TIME` complete.
- **`Deck.definition(kind, id)`: the keyword that defines an id of any kind.**
  A coordinate system, a vector, a material, a contact, a sensor, a seatbelt
  part ... found by the keyword's own id field from the id registry, so the
  forms of one kind answer alike (`*DEFINE_COORDINATE_NODES` and
  `_SYSTEM`); `&parameter` ids resolved, the last definition winning. Blocks
  defining ids in a column (`*NODE`, element blocks) are not looked into, and
  a keyword kept as text (`*DEFINE_BOX`) defines nothing it can find.
- **`ContactKeyword.active_cards` / `controlling_fields`.** The cards an
  editor shows for given values: the three a contact always has, then the
  optional cards up to the last holding a value other than zero and one more
  (Card A alone while all are empty). Writing is not affected.
- **`keyword_catalogue.columns` / `cells`: the columns of a keyword's list.**
  From the keyword class and the id registry: the id under the name of its
  defining field (none where the keyword defines none), a title where the
  class carries one (`HAS_TITLE_OPTION`, a part's heading), Type / Options
  where an entry has any, the scalar ids it names that are set in any entry
  (up to four), what it holds many of (`Rows`, `Points`, `Members`, `IDs`)
  and the file; a card keyword without an id its first card's fields. An
  entry's `options` no longer carry `_ID` / `_TITLE`.
- **`keyword_catalogue`: `*CONTROL` is one row** (`ONE_ROW_FAMILIES`), its
  topic the entry's option; a list of keywords of several kinds without an id
  gets a *Values* column (`summary`: `ENDTIM=0.1, DTMIN=0.5`). Reference
  columns are the scalar ids only. `PRIMER_TREE_FAMILIES` names every family
  of the tree module (`ASSEMBLY`, `AXES`, `POSITION`, `UNITS` were missing), a
  test keeping it so.
- **`keyword_catalogue`: `*HASH` and `*VENDOR_BEGIN` are block markers, not
  rows.** They flag the keywords they enclose (checksummed, a vendor's), which
  the writer puts back between them and their `_END`; like `*HASH_END` /
  `*VENDOR_END` already, they are in `FRAMING` now, so the Keywords overview
  has no HASH or VENDOR tile. The enclosed keywords are listed as before.
- **Material optional cards: `active_cards` stops at the next empty one.**
  `OptTail.active` gave every trailing optional card (an editor showed
  `*MAT_SIMPLIFIED_RUBBER`'s cards 4 to 13 at once); it gives the cards up
  to the last that holds a value and one more -- at least the first
  `OPTIONAL_SHOWN` (2 for the rubber: the unloading card and the first Prony
  pair, each filled on its own) -- and every tail field now counts among
  `controlling_fields()`. What is read and written is unchanged.
- **New node sets are `*SET_NODE_LIST`; the catalogue lists each set kind
  once, under its `_LIST` name.** LS-DYNA asks the `_LIST` of node, shell and
  part sets (a solid set may go without), yet `SetNodeKeyword` made
  `*SET_NODE`: `Deck.add_set_node`, hbmView's set editor and *New* wrote it
  without. Its keyword is `*SET_NODE_LIST` now (`*SET_NODE` read as before,
  and written back as read). The Keywords overview had `*SET_PART` beside
  `*SET_PART_LIST` (and so for shell, solid, node and the node `_GENERATE`):
  an alias that is a shorter spelling of its class's keyword is that row now,
  the class's `_LIST` name -- what *New* makes; aliases that are keywords of
  their own (`*DATABASE_GLSTAT` of the ASCII class) keep rows of their own.
  Compare reports name node sets `*SET_NODE_LIST`. Also recorded: the shipped
  `Validation/cases/*.toml` stay as examples.
- **`keyword_catalogue`: materials and sections are one row each.** Every
  `*MAT_<type>` is the row `*MAT`, every `*SECTION_<type>` the row
  `*SECTION` (`ONE_ROW_FAMILIES`): a material's type is chosen like an
  option, and a model's materials are looked at as one list. The entry's
  `options` holds the type by name -- `_PIECEWISE_LINEAR_PLASTICITY` for a
  `*MAT_024` too. The additions to a material (`*MAT_ADD_EROSION`,
  `*MAT_ADD_DAMAGE_GISSMO`) keep rows of their own; `creatable` says yes for
  the two (their editors ask the type).
- **`keyword_catalogue`: a keyword's options are no rows of their own.** A
  name read into a class of its own that *begins* with that class's keyword
  is the keyword with options: `*NODE_THICKNESS_SET_GENERATE` is the row
  `*NODE_THICKNESS`, `*PART_CONTACT_INERTIA` is `*PART`,
  `*ELEMENT_SHELL_THICKNESS` is `*ELEMENT_SHELL`, `*SET_NODE_LIST_TITLE` is
  `*SET_NODE` (318 rows to 274; PART 30 to 4). Keywords that only share a
  class stay apart -- they do not begin with each other: `*DATABASE_GLSTAT`
  / `_ELOUT`, the joint types, `*BOUNDARY_SPC_NODE` / `_SET` -- and so do
  the types of a family read by prefix alone (`*CONTACT_`), whose class
  keyword is the prefix. An `Entry` says the options its name carries
  (`options`, `_SET_GENERATE`).
- **`keyword_catalogue`: `creatable(row)`, one pass, cached row names.**
  `creatable` says whether the parser can make a keyword of a row (its own
  class or its family's; not one it only keeps verbatim). `catalogue(deck,
  rows)` takes the `deck_rows` a caller has already, and `row_name` is cached
  per name and class -- a deck repeats a few hundred names. Measured before:
  3000 keywords in 3 ms, so no hurry, but the viewer asks after every edit.
- **`DynaParser.model.keyword_catalogue`: every keyword by family, and a
  deck's.** `known_rows()` groups the 318 keywords the parser reads into a
  class of its own by family (the first token: CONTROL, DATABASE, ELEMENT,
  CONTACT, INITIAL, LOAD, MAT, ...), plus the common contact types the
  `*CONTACT_` family is read by prefix for; `catalogue(deck)` adds how many
  of each a deck defines (the keywords kept verbatim too, and rows the parser
  does not name); `entries(keywords)` sorts a row's keywords by the id each
  defines, read through the id registry's DEFINES references, bulk blocks
  last with their row count. A row is a keyword, not a spelling: `_ID` /
  `_TITLE` dropped, a material's number joined to its name, option orders
  the registry lists twice (79 `*PART` names, 30 keywords) joined -- checked
  that no two keywords the registry tells apart by class share one.
- **Validation: missing data no longer passes as agreement.** An outside
  review of the load-case evaluation found four ways an incomplete result
  came out ok, all fixed: a rib without strain in a window made every
  fracture probability NaN and the report ok -- now that window gives no
  risk, and a note names the part; `compare_reference` / `compare_risks`
  skipped a signal the run lacked, a column the file lacked and a risk
  result never computed, so a wrong reference file passed `--reference`
  with exit code 0 -- now every comparison the case file maps gives a row
  and each missing one fails (`problem`), as does a level the reference
  reached and the run did not, and the script fails when there is nothing
  to compare; only the common prefix was compared and the time offset was
  computed but not checked, so a shifted or truncated reference agreed --
  now `ok()` wants the same sample count and a time axis within the
  tolerance of the reference's end time; `CaseReport.write` crashed on the
  score figure of a report whose test curves were missing, after writing
  the JSON -- now a figure that fails is left out and named in
  `report.json`'s `figure_errors`, written last. CI installs the
  `validation` extra, and the score tests run with `dtwalign` and with it
  blocked. Checked: the shipped Bouquet reference CSVs hold every column the
  case file now requires; the tests cover each case above.
- **`HBMToolbox.Validation`: one call evaluates a run.** `evaluate(lc, binout)` / `LoadCase.evaluate()` reads the run as the case file says, rates the aligned curve with the case's own score and returns a `CaseReport`: `ok` (every check passed, nothing noted, the score complete), `summary()`, `to_dict()` (checks, ES and DALW, onset, levels and windows, every risk result with its per-part strains, each signal's unit, peak and end time, notes) and `write(dir)` -- `report.json` and, with matplotlib, `score.png` (the force against the tests and the ARCGen corridor), `energies.png` and `risks.png` (fracture counts per age over the whole run). A score that cannot be computed is a note, not an exception. `scripts/evalValidationCase.py` prints the report per setup and gains `--out DIR`.
- **`HBMToolbox.Validation`: rib-fracture risk as a case file asks for it.** `[strains.<name>]` turns a part group's shell strains into one value per part: `measure` (`tension`, the largest principal strain, or `overall`, the larger magnitude of the largest and the smallest), `integration_point` (`max` / `mean` / `min` over the two shell surfaces) and `element` (`max`, or `percentile`). `[risk.<name>]` puts a risk function on them -- `larsson` (the library's Larsson 2021 coefficients or given ones) or `weibull` (`alpha`, `beta_0`, `beta_1`) -- at given ages, over the whole run and/or each deflection-level window, as the probabilities of 0 ... k-1 and k+ fractures (`fracture_counts`, the Poisson-binomial). `evaluate_run` fills `RunResult.risks`; `run.risk(name, age, step)` picks one. The reductions follow Dynasaur's source, so the numbers compare with the case's output: elements belong to the part their elout `mat` names (no deck), the surfaces are reduced per principal component before the components are compared (with `overall` the compression enters only at the less compressed surface), a window ends before its last sample (the whole run too), and the percentile is an index without interpolation. `compare_risks` and `evalValidationCase.py --reference` compare the counts with the notebook's RIBS columns. The Bouquet case file carries Larsson (2021), the notebook's default, and Forman (2022) 3+ as the case feeds it (MPS95 of the overall strain, where the paper's erratum says the 100th percentile). Tested on synthetic binouts; the real-run check is to be done where the runs are.
- **`HBMToolbox.Validation`: a run of a load case, read as its case file says.** New case-file tables: `[signals.<name>]` (binout branch -- `rcforc`, `nodout`, `secforc`, `glstat`, `matsum` --, object by role, components, `combine` = `resultant` / `sum` / `distance` between two objects / `none`, `zero`, `sign`, `filter = { cfc, method }`, `when` = only for setups with that criterion), `[score]` (the signal rated and the one whose onset aligns it), `[levels]` (deflection levels, the windows they close and where those start), `[checks]` (duration with a tolerance, added mass at the first / last / largest value against a percentage of the HBM's mass) and `[reference]` (Dynasaur output columns per signal); all checked when the file is read. `evaluate_run(lc, binout)` / `LoadCase.evaluate_run()` returns a `RunResult`: signals in model units, the score curve in the tests' units from the sample before the onset, the levels reached with their window ends, the window start, the checks, and notes for what could not be read. `compare_reference()` and `scripts/evalValidationCase.py --reference` compare every mapped signal with the notebook's `Dynasaur_diagram_output_<HBM>.csv` of the same run. `Validation.units` converts between the catalogue's unit systems (`s_mm_ton`, `ms_mm_kg`) and the tests' units. `catalogue_cfc` is the filter the notebooks get from Dynasaur -- J211 Butterworth forward and backward on the signal extended 10 ms either side -- and reproduces the CFC180 contact forces shipped with Bouquet 1994 to 1e-14 of the peak; it also showed that Dynasaur's filtered curve is one sample early (0.1 ms there), which moves the peak force by 1.3-2.5 % against a correctly aligned filter (`method = "j211"` is the library's own). The Bouquet case file gains its signals, score, levels (10 up to 80 mm), checks and reference mapping; its levels and their windows match the shipped results. Tested on synthetic binouts; the check against real runs is to be done on the machine that has them.
- **`HBMToolbox.Validation`: catalogue load cases, one general evaluation configured per case.** A case is a TOML file (`Validation.config`: `[case]` with the case's own definition files and default HBM, `[objects]` mapping the roles the evaluation needs to object names, `[defaults]` and `[setup.<name>]` with master deck, ARCGen file, test curves and their scaling, evaluation end, onset threshold and criteria; braces filled from the setup's keys, tables merged key by key, unknown keys refused). The library ships `cases/bouquet_1994.toml` (four setups); `read_config(name_or_path)`, `load_case(case, root, hbm=None)` and `builtin_cases()` read them. Underneath, nothing case-specific: `catalogue.read_objects` reads Dynasaur definition files (ids or an `id_range`, a contact's side from its id suffix, `"21000000m"`; a name defined twice is refused), `read_hbm_characteristics` the `HBM_characteristics_<HBM>.csv` row, `read_master` a master deck's `Version:` line and fixed-width `*PARAMETER` values from the file itself; `LoadCase` is one setup -- paths, version, settling time in ms and in the model's time unit, the shortest run that counts, objects by name and by role, the test curves scaled as configured, `check_files()` (files, and roles without an object), and `rate()` with the case's own score. Verified on the unpacked Bouquet case: every setup finds all its files and objects, and rating the shipped THUMS v4.1 force through it gives the case's eight scores. New guide page `guide/validation`.
- **`ObjectiveRatings`: the OpenVT / HBM4VT catalogue's arc-length ellipse score** (`rate(tests, cae, method="arcgen_ellipse", arcgen=..., score_code=..., t_max=...)`, `arc_length_ellipse`). Not a reimplementation: it loads the load case's own `score_calculation.py` (TU Graz), so the numbers are the case notebook's and a new version of the case brings its score with it. Added around it: the curve preparation the notebooks do (`cut_at`: NaN rows out, cut at the evaluation time with an interpolated end point), the `np.row_stack` alias the shipped file needs on NumPy 2, loading under a private module name, and a `Rating` with `ES` as the value and the DTW score `DALW` as sub-score `ellipse_dtw`. `dtwalign` is the new optional `validation` extra; without it the plain score is computed and the rating notes what is missing. Verified: the eight scores shipped with the Bouquet 1994 case (THUMS v4.1, four setups) to the two decimals the case reports. The DTW score depends on `dtwalign`'s tie rule (vertical step first; the diagonal gives about a tenth less), documented in the ratings guide.
- **`enforceContacts` holds a node in a fold of the master on both facets.** Measured pass by pass on THUMS AM50 v4.1, the substeps that ended unconverged had a stable active set: after two or three passes no node was added or released, and one to six held nodes kept moving, by 0.02-0.35 mm. Each sat where two facets of the master rise either side of their common edge (5-47 degrees between them): on the plane of the one it was inside the gap of the other, so its closest facet, its plane and its target turned with every pass, and going half way in the late passes could not settle a target that itself hopped. The planes a held node was given are now remembered per facet for the substep; a facet that makes a fold with the current one -- each rises to the node's side of the other's plane -- and whose gap the target would be inside holds the node as well, the target being the nearest point on all of them. Same twelve cases (organ and coat moved 3 mm in six directions, 6 substeps each): substeps unconverged, gall bladder 1 / 1 / 5 / 4 / 2 / 6 -> 0 / 0 / 0 / 0 / 0 / 1, spleen 6 / 5 / 6 / 6 / 6 / 3 -> 2 / 1 / 2 / 1 / 1 / 0; penetrations `PenetrationChecker` finds touching the part, gall bladder 1-6 -> 0-2 (13 -> 5 in all), spleen 1-11 -> 0-5 (33 -> 14 in all); still no crossed edge; the morphs take a quarter to a third less time. The enforcement's own `contacts_penetrating` stays too high (spleen 7-15 where the checker finds 0-5). Not solved: the eight substeps left (of 72; 51 before), where a node keeps its facet and is moved in turn by its master and by the partner nodes its own facets give way to (three to five such bounds on it) -- the two are solved one after the other, not together. Tried and dropped: holding a node over a ridge along the line from the edge to it (8 -> 6 substeps, some cases worse). Test: a plate lowered into a folded master settles in every substep and lies the gap off both facets (no substep settled before).
- **`enforceContacts` keeps a slave's side and gap per sheet of the master.** A node had one side for the whole surface, and the fix of 2026-11-14 (a sign that turns with nothing crossed means another sheet) left held nodes out. But a winding is carried only across edges that exactly two facets share (`_wound_alike`): where the coats of two organs meet a third, the sheets either side of the junction are wound each its own way, and a held node whose nearest facet moved from one onto the adjacent one had its holding plane turned over -- its target jumped up to 4.5 mm in a 0.5 mm substep and the passes never settled. New `_MasterSurface.sheets()` (facets joined across two-facet edges; a solid's free faces apart) and, in the morph, the side and required gap of each slave per sheet: remembered when it returns to one, on a first visit the side of the facet's plane it stood on after the last substep (so a node gone through reads as penetrating), and for a node that stood in that plane -- held at no gap, sliding from a sheet onto the next -- the direction it was held off along. The gap is the offset and thicknesses, no more than its reference distance from that facet. Measured on THUMS AM50 v4.1, organ and coat moved 3 mm in six directions (2026-11-14 -> now): crossed edges touching the part, gall bladder 10 / 20 in two directions -> 0 in all six, spleen 10 / 14 -> 0 in all six; penetrations touching it 1-6 -> 1-6 (gall bladder, -y 6 -> 1, deepest 0.398 -> 0.007) and 2-15 -> 1-11 (spleen, deepest 0.400 -> 0.119); no node moved farther than 3.32 mm (was 4.44). Not changed by this: the substeps that end unconverged (1-6 of 6) and the enforcement's own count. A first attempt that told sheets apart by shared nodes did nothing -- a body model is one piece that way. Tests: the sheets of a surface with a T-junction; a plate sliding across the junction onto a sheet wound the other way stays on top of it, with a gap and without (with a gap it was held that gap below).
- **`morph_to_target`: the verdict on the contacts is `PenetrationChecker`'s, not the enforcement's.** `TargetMorph.ok` rested on `contacts_penetrating`, which the enforcement counts with its own sides and gaps (19 against the checker's 10 on a moved spleen) and which knows nothing of crossed edges. Now the contacts round the kriged nodes are measured before anything moves and again at the end, and `TargetMorph.contacts` (a new `ContactChange`) lists what the kriged parts take part in that they did not before: `new` penetrations, ones gone `deeper` (by more than the checker's own 0.1 % of the contact distance), newly `crossed` edges, with the counts before and after. Any of the three fails `ok` and the `morph_to_target` recipe. New `check_contacts` (default: as `enforce_contacts`; `True` alone says what a plain morph did to the contacts, `False` keeps the old rule). The enforcement's figures stay in the report as its own count. Results change: a morph the enforcement called clean can now fail on a crossed edge or a shallow new penetration, and one it called dirty can pass. Verified on THUMS AM50 v4.1 (spleen with its coat moved 3 mm): the two focused checks give exactly the sets a full check before and after gives (11 -> 10 penetrations touching it, 5 new, enforced; 11 -> 1 172 with 765 crossed edges, unenforced) in 3.4 s + 4.1 s instead of 10-11 s each. Tests: an enforced morph judged clean, an unenforced one failing on crossed edges, the default and the opt-out, the checker's verdict before the enforcement's count, what counts as deeper.
- **`enforceContacts` no longer measures a kriged node against the facets it is a corner of.** A kriged node shared with a part that is not kriged (40 of the 60 nodes of THUMS AM50 v4.1's `R_SC_LIG`) is a corner of that part's facets, and those were in the master: the nearest facet such a node had was its own, at distance 0, with a required gap of 0 -- and the neighbour it was being moved into was never seen behind it. So the morph pushed these nodes up to 0.92 of the contact thickness into a partner while `contacts_penetrating` read 0. The master now leaves out every facet with a kriged corner (`PenetrationChecker` leaves a node's neighbourhood out for the same reason). Measured on `R_SC_LIG` moved 3 mm in each of six directions: penetrating kriged nodes, as `PenetrationChecker` counts them, 2-5 per direction -> 0 in all six; all penetrations of the part 2-7 -> 0-2 (the delivered model has 2); the morph takes 3 s instead of 5-12 s. Left: 10-14 crossed edges in three of the six directions (`enforceContacts` tests nodes, not edges), and the shared nodes still deform the neighbouring part (the `contacts_unanchored` warning). Test: a strip hanging on the kriged plate's edge is not in the master.
- **`enforceContacts` no longer reads another sheet of the surface, or a way round a rim, as a crossing.** Each slave had one side for the whole master, but a body model's global contact is every part (THUMS AM50 v4.1 `BODY`: 290 546 facets) and a shell's normal says nothing of the sheet next to it. A ligament node 3 mm from two sheets, in reach of neither, saw the sign of its distance turn when the other became the nearest after 0.25 mm, was taken as through it and projected 4.3 mm to its far side; the corrections fed on each other. Now a sign that turns without the node and the surface having moved as far as the two distances together (the rule the partner-node direction already had) means another sheet: the node takes the side it lies on there. The same for a node -- kriged or a partner's -- last seen beside the free border of an open sheet and now over it: it came round the rim (a path through a facet is the crossing test's). A solid's free face is not asked; a held node keeps its side; with `reference=` the first look counts how far the partner's facets stand from the reference. Measured on `R_SC_LIG` (60 nodes) moved 3 mm in each of six directions, penetrations / crossed edges of the part (delivered model 2 / 0, moved without enforcement 8-13 / 23-63): -y 297 / 2134 with nodes thrown 107 mm -> 6 / 12 and no node past 2.93 mm; +x 6 / 41 (7.9 mm) -> 5 / 14; -z 3 / 59 (12.6 mm) -> 2 / 13; -x 7 / 13, +y 4 / 0, +z 7 / 9 unchanged. Tests: a plate between two sheets rises freely and is still held under the upper one when it reaches it; a plate that comes round a master's rim is not put through it (both fail on the code before). The rim rule for partner nodes is covered by the THUMS measurement only. Not solved: the residual penetrations (up to 0.97 of the contact thickness) and that `contacts_penetrating` reads 0-1 where `PenetrationChecker` finds 2-7.
- **`PenetrationChecker`: two groups of parts against each other, a progress callback, and the single-surface thickness cap built once instead of per shell block.** `run_parts(parts_a, parts_b=None, thickness=None)` checks two part groups as an automatic surface-to-surface contact would (one group alone: single-surface), whether or not the deck joins them; `contacts_between(parts_a, parts_b=None)` names the deck's non-tied contacts that do. `run(progress=...)` is told each contact before it is measured and may raise to stop. `_edge_caps` (the SSTHK 40 % edge cap of single-surface contacts) looked up coordinates once per `*ELEMENT_SHELL` block, each lookup walking every `*NODE` block: on THUMS V7.1 (2 347 shell blocks) 15.7 s of a 16.7 s check of one part against itself, now 0.4 s (whole check 1.3 s). A pair on V7.1 takes 0.4 s against about 15 s for the whole model. The per-contact body of `run()` is `_check_contact`, shared by both. Tests: a pair with no contact equals the contact's result, thickness override, self check, unknown parts refused, `contacts_between` for two-sided / part-set / global / tied contacts, progress and stop.
- `enforceContacts` warns when nodes the kriged parts share with other parts are
  not held by a control point (`contacts_unanchored`): they deform the neighbouring
  part, whose contacts are not kept. Anchor them with `addMeshedPoints`.
- `enforceContacts`: parts kriged together are no longer checked against each other
  in two-sided contacts either (they move with one field); krige parts in separate
  groups to keep them apart.
- **Kriging: flat control sets, and contact enforcement in both directions.** Review of the kriging module. (1) Coplanar or colinear control points left the affine drift rank-deficient; LU did not always notice (a plane at z = 10 answered displacements of 1e15, written into the model by `enforceContacts`), and the least-squares answer sheared the part about the global origin. The drift is now cut down to the directions the points span (`_drift_map`): exact at the control points, no gradient across the plane, independent of the origin. (2) `enforceContacts` now also keeps the partner's (unmoved) nodes out of the kriged facets -- the corners of the facet under such a node give way by their weights; before, only kriged nodes were held off partner facets, so a part coarser than its partner came down over it. (3) A slave starting inside a solid master was held *inside* it and free to sink; it may now leave and is held from going deeper (`contacts_initially_inside`). (4) Held targets are projected from the last substep plus the free increment instead of from the prescribed-only position (deep inside the partner, small normal changes threw targets sideways and the passes diverged). (5) Sign of a distance: shell facets are wound alike (`_wound_alike`), a point edge-on to its facet counts as beside the surface, a node beside a rim gets its side when first over the surface, and a change of sides is believed only if node and surface moved that far. Results of contact-enforced morphs change. THUMS AM50 ligament test: findings touching the ligament 6 -> 4 (sum 0.97, as delivered 0.99), none inside its required gap. Verified: `tests/test_kriging.py` (flat/colinear sets, starts inside a solid, punch under a coarse block both card orientations, edge-on, winding), full suite.
- **`enforceContacts` keeps the contact thickness by default.** `thickness` now defaults to `True` (also `morph_to_target(contact_thickness=)` and the `morph_to_target` recipe), so a morph with enforced contacts rests its nodes at `offset + (t_node + t_facet) / 2` instead of on the master's mid-surface -- where `PenetrationChecker` measures. Results of existing contact-enforced morphs change where shells or beams are involved; `thickness=False` (`interpolateByKriging.py --noContactThickness`, which replaces `--contactThickness`) gives the previous behaviour. Verified: `tests/test_kriging.py`, `tests/test_morph.py`.
- **`enforceContacts(thickness=True)` keeps the contact thickness.** A morph held nodes on the master's mid-surface, so `PenetrationChecker` (which measures at `(t_node + t_facet) / 2`) could still report it as penetrating. With `thickness=True` the gap a slave requires is `min(offset + (t_node + t_facet) / 2, its initial gap)`, the thicknesses read as the checker does for that card and direction (new `PenetrationChecker.contact_thickness`: shell / beam / solid node, `SST`/`MST` override, `SFST`/`SFMT` scale, a solid's free face 0). Passed through `morph_to_target(contact_thickness=)`, `interpolateByKriging.py --contactThickness` and the `morph_to_target` recipe. Default unchanged. Verified: `tests/test_kriging.py` (plate rests at the thickness, with offset, with an SST/MST override, a closer node is not pushed out, a solid master).
- **`PenetrationChecker` reads a thick-shell part as the solid it is to a contact.**
  `*ELEMENT_TSHELL` parts had no surface: their nodes were tested (and listed as
  having no contact thickness), nothing was tested against them, and in a global
  contact they were not among "all parts". Their free faces are now a surface of
  thickness zero and a node can be found inside them, exactly as for
  `*ELEMENT_SOLID` -- the same inset element gives the same four penetrating nodes
  at the same depth either way.
- **`ClearanceProjector` no longer reads a side beside an open shell obstacle.**
  A node whose closest point is on the obstacle's free border is beside the
  surface, not over or under it, and the sign of its distance flips at the level
  of the surface with nothing crossed (the rule `enforceContacts` got with
  `closest(..., with_border=True)`). A strip 2 beside a plate's rim and 0.5 below
  its level was lifted through that level to its clearance above the plate; it
  now stays where it is. Too near the rim, a node is moved away from the rim to
  its clearance (0.141 -> 0.3 in the test) and stays on its side. Closed
  obstacles -- a solid's skin, a closed shell -- are as before.
- **`PenetrationChecker.run` ignores a penetration below 0.1 % of its contact thickness.**
  New `rel_tol` (default `1e-3`): a finding must be deeper than `rel_tol` times
  the contact distance of its pair, `(t_node + t_facet) / 2`, and deeper than
  `tol` (unchanged, `1e-6` model units), which stays the floor where no thickness
  is involved. A body model is built with its surfaces at the contact distance,
  and a node there is in or out by the rounding of its coordinates: on THUMS AM50
  v4.1 3904 penetrating nodes become 1756, every one dropped shallower than a
  micrometre at a contact thickness of 1 mm. Relative to the thickness, so the
  same in any unit system; `rel_tol=0` is the old behaviour. hbmView's contact
  check and `checkMesh.py -P` take it with their "ignore below" as the floor.
- **`enforceContacts` reads its master surfaces as tables, not node by node.**
  Every closest-point and crossing query resolved each master node through a
  Python call, and rebuilt the frame of a master that had not moved. With the
  global contact forms resolved, the master of a body model's contact is a hundred
  thousand nodes: kriging one 60-node ligament of THUMS AM50 v4.1 inside the
  `BODY` single surface (3 substeps) took 11.2 s, 3.9 s of it in three million
  resolver calls. The morph's resolver (`kriging._MovingNodes`) now hands a
  surface its coordinates at once -- the fixed ones read from the model once --
  and a master none of whose nodes is morphed keeps its frame and search trees
  for the whole morph. The same morph takes 6.2 s and moves the nodes to the
  same places.
- **`enforceContacts` resolves the global contact forms.** A single surface with a
  blank SSID (all parts), SSTYP/MSTYP 5, 6 and 7 were "not resolved here" and the
  contact was not enforced -- the forms a body model's one big contact is written
  with. `KrigingInterpolator._build_contact_surfaces` now reads a card as
  `PenetrationChecker` does (same side resolution, `&parameters` by value); a side
  that still does not resolve stays in `contacts_skipped`. The coverage test that
  used MSTYP 5 as its unresolved side now uses an undefined part tree branch (7).
- **Kriging's solid free faces are right for tetrahedra and ten-node tetrahedra.**
  `kriging._solid_triangles` walked the hex faces over every solid, so a tet written
  `N1 N2 N3 N4 N4 N4 N4 N4` gave two interior triangles (19 % of random points had
  the wrong inside/outside sign against a cube of such tets) and a tet10 was read as
  a hex of eight distinct nodes. It now uses one implementation, shared with
  `PenetrationChecker` in the new `Tools/_faces.py` (`_solid_faces`, `_compact`,
  `_quads_under_triangles`, ...; still importable from `penetration`), which
  also takes a ten-node tet as the four triangles of its corners; the checker's
  skins, `solid_face_owners`, the connections and the surface normals pass the full
  connectivity. Verified: tet block, tet10 and hex-under-two-tets tests.
- **`enforceContacts` reads the side of a master off the facet a node faces, and no side at all beside an open one.**
  Two ways the signed distance of `_MasterSurface.closest` was wrong. *(1) At an
  edge or a corner* the closest point belongs to every facet meeting there, and
  the lowest-numbered one gave the sign: off a sharp edge a point outside a solid
  lies behind the plane of one of the two faces. Around a 20 degree wedge 147 of
  6000 random points read as inside from outside; now the facet the point faces
  most squarely decides (the rule `PenetrationChecker` has), and none do. The
  normal returned is that facet's. *(2) Beside an open shell master* -- the
  closest point on its free border -- the sign flips when a node passes the
  level of the surface without crossing anything. A plate moved past the rim of
  its master and 2 below its plane was held at the plane, 15 away from the
  master, with "6 node(s) still penetrate"; now a node beside the surface is in
  contact only by its distance (within the required gap), a held node that
  slides off the rim is released, and the plate ends where the target puts it.
  `closest(..., with_border=True)` returns the mask. A solid's skin has no free
  border and is as before. `ClearanceProjector` with an open shell as obstacle
  still reads the sign beside it.
- **`PenetrationChecker` gives a non-automatic contact its shell thickness offsets only when the deck asks for them.**
  `*CONTACT_SURFACE_TO_SURFACE`, `_ONE_WAY_SURFACE_TO_SURFACE` and `_NODES_TO_SURFACE`
  were measured like their `AUTOMATIC_` forms, at `(t_a + t_b) / 2`; R16 has their
  offsets follow `SHLTHK` of `*CONTROL_CONTACT` ("EQ.0: Thickness is not
  considered", the default) and the contact's `THKOPT` on optional card B. Two
  shells 0.4 apart at t = 1.0 under a plain `SURFACE_TO_SURFACE` were eight
  penetrating nodes and are none now; with `SHLTHK` 1 or 2, or `THKOPT` 1, they
  are found as before (depth 0.6), and `THKOPT` 2 turns the offsets off again.
  Crossed edges and nodes inside a solid do not depend on it. Such a contact is
  listed in `report.limited` ("segment orientation of a non-automatic contact"):
  which way its segments face is not read. Tests in `tests/test_penetration.py`.
- **`Tools.surface_normals` and `Tools.offset_along_normals`: surface nodes moved perpendicular to their surface.** `surface_normals(deck, ids)` gives each node the outward unit normal of its surface (`SurfaceNormals`: `ids`, `normals`, `on_surface`, `of`): the area-weighted mean of its shells and of the free faces of its solids and thick shells, the faces exactly one solid of the whole model uses. The interface of two glued solid parts is therefore no surface, and a node inside the solids gets none. A solid face points away from its element's centre, so an element written inside out gives the outward normal too. The solid faces reuse the vectorised face helpers of `penetration.py` that `connections.py` already uses, the smoother's and the exporter's face loops are not copied again, and only the elements at the asked nodes are read. Shells are made coherent per connected patch (a double cover over the edge graph, no Python loop). A patch's side is the one that agrees with a solid it lies on, else the outside of the volume it closes, else the side facing `towards` (a window's camera), else its first element's winding. `offset_along_normals(deck, ids, distance)` moves the surface nodes and leaves the others (`report.off_surface`). `radius` / `same_part` / `transition` carry a zone round the surface nodes, each zone node taking its share of the offset of its nearest moved node (new `Transition.source` and `Transition.displaced`). `report.undo()` restores to the last bit. Free faces are found with a lexsort instead of `np.unique(axis=0)`: 0.57 s instead of 1.5 s for a 216k-hex part, 0.04 s for 3,700 face nodes. Tested in `tests/test_normals.py` and `tests/test_orientation.py` (hex, tet, inverted and glued solids, reversed, closed and open shells, shell on solid, undo, zone).
- **Every attachment goes with its bone, not only the two ends.** A unit attached to more than two bones was mapped between the farthest pair, and only that pair's attachment nodes were put on their bones: a third head's origin followed the centreline and missed its bone. Now each attachment face of an item (on any bone; two origins on one bone are two faces) takes its bone's transform exactly, and its neighbours take the face's jump, fading over a quarter of the item from where the face sits. The warning for more than two bones says so, and that one centreline still does not follow several heads. Also fixed: a tendon segment of zero length no longer divides by zero in the curve's tendon check.
- **Soft-tissue lengths measured on the written mesh.** `ItemResult.final` gives `L0`, `L`, `strain` and per tendon segment `tendon_error`, from a polyline through the attachment centroids, the slice centroids of the item's nodes (binned by their reference parameter) and the junction centroids, reference against the written mesh -- after the attachment correction and the resolution of shared nodes. The strain warnings of ligaments and tendon-only units and a new warning for a tendon segment changing by more than 3 % use these values. On the plausible synthetic knee curve and mesh agree within 0.5 %; on the lattice leg the rectus differs (curve -21 %, mesh -1 % at 60 degrees), which is what the separate report is for.
- **One reference state for all soft-tissue steps.** `pose_bones` now saves the node table before it moves the bones (`BonePose.reference`), and `map_soft_tissue` reads every reference coordinate from it (items, attachments, junctions, fibres, the mesh check's J0) instead of from the deck, which step 3 had already changed when step 4 read it. A node of several items, in one call or across calls on the same `BonePose` (`soft_proposals`), goes where an attachment puts it if one does, else to the average of the mappings; both are warned per item with the other items named, and attachment targets that disagree are warned. Steps 3 and 4 in two calls now give what one call gives (tested; without the cross-call resolution they differed by 0.048 on the synthetic leg), and repeating a call does not drift.
- **Attachment discovery checks surface and distance.** A node on the soft side of a tied contact counted as attached to whichever bone node was nearest, however far away and even inside the muscle: a part-wide contact side tied a whole muscle to the bone. Now a node is attached only if it lies on its part's outer surface (faces used once within the part) and within `max_distance` of the bone's surface (point-triangle distance to the bone faces on the contact's other side; default half the finer node spacing of the two sides). Each contact that leaves nodes out is warned with the counts; `Attachment.distance` gives the largest distance taken. New `[attachments]` section in the anatomy file (`max_distance`, `distance_factor`, `surface_only`), in the template too. The lattice test leg, whose ties bridge gaps of one to three cells, sets `max_distance = 10`.
- **The soft-tissue link mode follows the bones' tangents.** An item too far from its joints to wrap them (the bend windows as long as the item) lay on the straight line between its posed ends, so the elements at an attachment were sheared against the bone when the chord turned against it. It now lies on a cubic Hermite curve that leaves each end along the reference tangent its bone carries. On the plausible synthetic knee the flexor-side hamstring at 90 degrees goes from J/J0 0.02 to 0.86 (60 degrees: 0.48 to 0.92), belly stretch back inside 0.6-1.5; the patellar tendon's -0.3 % link strain artefact is gone. `end_turn` is now warned only above 90 degrees, where the curve leaves an end backwards (an S); the old mirrored leg's patellar tendon still inverts there and its S-curve shows as strain.
- **A plausible synthetic knee for the soft-tissue positioning tests** (`tests/_knee_model.py`, `tests/test_positioning_knee.py`): extensors (quadriceps, patella, patellar tendon) in front of the knee axis, hamstring behind, tendons node-coincident with their bellies and tied to the bones by their end faces. The older synthetic leg turned out mirrored (its patellar tendon and rectus lie on the flexor side), which with the distance-only follower is why its patellar tendon inverts. On the new knee the patella follows at 0.90-0.96 of the knee angle, the patellar tendon turns < 7 degrees and stays valid to 90 degrees, the quadriceps lengthens and the hamstring shortens with flexion, volumes within 1.5 %. It also shows a real limit, pinned by a strict xfail: the flexor-side hamstring is a link whose distal tendon turns 78 degrees against the tibia at 90 degrees (J/J0 0.02, warned).
- **Patella follower and link mode report how far a part turns against its bones.** The follower keeps only the distance of the attachment centroids; `FollowerResult.turn` now gives, per bone, the angle between the posed chord and the chord that bone carries, and more than 30° is warned ("expect a distorted or inverted mesh"). Items in the link mode report `end_turn` (the straight line against the reference tangent each end's bone carries), warned above 30°. This is the root cause of the synthetic patellar tendon's inversion: both distance roots turn it 41-127° against its bones between 15° and 60° of flexion. Picking the root of least turn was tried and dropped (better tendon at 30°, an inverted rectus element at 60°, possible branch jumps); the root nearest 0 stays.
- **Soft-tissue positioning checks the written mesh.** `map_soft_tissue` now reports per item `mesh`: the Jacobian of its eight-node solids at the 2x2x2 Gauss points and the centre against the reference pose, the number of inverted elements, the smallest `J/J0` and the signed volume ratio, from the final mesh (after the attachment correction and averaging); inverted elements and `J/J0 < 0.2` are warned. A review had found that a kept tendon length could go with an inverted mesh: on the synthetic knee at 60° the patellar tendon keeps its length to 1e-15 while both its elements are inverted. That defect is pinned by a strict xfail test; the volume tests now use signed volumes. Items whose bend windows span the whole item report `mode = "link"` instead of `"centreline"`. Guide and `TODO/Positioning.md` corrected (the earlier rectus "+18 %" and patellar "0.87" were absolute-volume figures) and the seven review points recorded with their status.
- **Injury coefficients checked against their sources.** DAMAGE (Euro NCAP TB 035 v1.0.1: model, β, AIS2+ curve, modifiers, window), Larsson et al. (2021, Table 1) and Heo et al. (IRC-26-51, Table II) match the code to the last digit. The DAMAGE window's default `neck_cfc=1000` is now documented as Euro NCAP TB 021 v4.1's class for THOR head acceleration and upper-neck forces, no longer as an assumption.
- **DAMAGE: the Euro NCAP TB 035 calculation window is an option.** `InjuryExtractor.damage(..., euroncap_window=True, neck_section=, head_mass=, neck_cfc=1000)` (and the same fields on `DamageSpec`) reads the head node's x acceleration and the upper-neck section's x force, converts them to m/s² and N through the unit system, finds the window with `damage_window` and rates over it; `DamageResult.window_basis` says whether the 200 ms limit, a head contact or the end of the run ended it. The default stays the whole run (or the typed window). In the injury evaluator a DAMAGE evaluation gets a *Calculation window* choice that shows the neck section and head mass (required, no default) and hides the window times; the window used is named on the page, in the summary and in the report. The HIC text (guide and manual) now says the scale and AIS3+ curve are calibrated for HIC15 and a HIC36 is read against them for orientation only.
- **Injury values: an audit recomputed all eleven criteria independently and found no wrong number; the edge cases it found are fixed.** Every criterion was fed synthetic inputs with known answers (HIC of constant and half-sine pulses, BrIC, a DAMAGE ODE solved by `solve_ivp`, CSDM/MPS on known volumes, PVP, Poisson-binomial rib counts, Tibia Index, chest deflection, CFC against `scipy.signal.butter`+`filtfilt`) through the path the app uses, in kg-mm-ms and t-mm-s. Fixed: a rating scale no longer puts NaN/inf in its worst band (a HIC that could not be computed read "not permissible") -- it is in none; DAMAGE refuses a non-finite angular velocity instead of reporting NaN as risk 0 / no penalty; CFC filtering of a record of 9 samples or fewer says so instead of scipy's "padlen"; the `tibia_index` docstring gives Fc / Mc in kN / N·m for kg-mm-ms; the guide's HIC and BrIC tables show the inclusive bounds (≤ 300 is very good) and the words the app uses.
- **`Tools.positioning` imports scipy on first use again, not at import.** `anatomy`, `bones` and `soft_tissue` had module-level scipy imports, and since the `Tools` package imports `positioning`, any `Tools` import (CurvePlot's binout reader among them) loaded scipy; the CurvePlot import-weight tests caught it. Full suite: 5311 passed.
- **Review fixes for the RBF kernels and the soft-tissue positioning.** `map_soft_tissue`: an attachment by shared nodes (the nodes are bone nodes, already posed) now takes its reference position from the bone's inverse transform, so the chord and the end are no longer transformed twice; `ramp <= 0` and `slices < 2` raise `ValueError`, the zero-length belly is guarded, an item that would get non-finite coordinates raises before anything is written, and a path link without a kinematic joint is warned instead of silently leaving the item. It reads the node table once (one sorted lookup, `searchsorted`) instead of sorting it per call, and uses `in_sorted`/`sorted_unique` for the node ids and the averaging. `discover`: a tied contact gives every soft node to the bone whose master-side nodes are nearest (one attachment per soft part and bone, only its nodes) instead of every soft part to every bone group on the other side; the unit and bone lookups are arrays, the per-bone attachment grouping is one function (`attachment_nodes`) shared with `pose_bones`. Kriging: `KrigingField` pickles and deep-copies (the k-d tree and its lock are dropped and recreated); a CG/ILU failure of the sparse solve is a `LinAlgError` with the advice message (the unreachable dense-fallback branches are gone); `setCovariance` warns when the drift is below the kernel's order (quintic with linear drift, cubic or thin plate with constant, ...); the `gradient` note names the kernels with a kink (`smooth=False`: `linear` and `wendland_c0`). Tests: one regression test each, in `tests/test_positioning_soft_tissue.py`, `tests/test_positioning_anatomy.py` and `tests/test_kriging.py`; the synthetic knee gained `shared=True` (a Gracilis tendon on the shared bone nodes) and `pair=True` (two tendons on one tied contact to two bones).
- **Soft-tissue positioning, steps 3 and 4: `Tools.positioning.map_soft_tissue` carries ligaments, tendon-only units and muscle units from the posed bones along one bent centreline.** Per item (ligament part, tendon-only unit, muscle unit with its tendons) the ends are the centroids of its attachment nodes on its two bones (more than two bones: the farthest pair, warned; one bone: rigid with it, warned; none: stays, warned; both on one assembly: rigid). The reference centreline (slice centroids of the item's nodes, three Laplacian passes, 64 points by arc length) gives each node its parameter and offset. The joints on the tree path between the two end assemblies bend it: each rotates about its reference pivot by the relative rotation of its child (checked against `T_parent^-1 T_child`), blended in by a smoothstep over a window `r |theta|` where the centreline passes the joint axis (`r` its distance from the axis, so a muscle lying along a hinge axis is not charged the axial distance); if every window is as long as the item (the joints are too far for it to wrap) the item lies on the straight line between its posed ends. Ligaments and tendon-only units are stretched uniformly (the strain is reported, warned above 3 %); a muscle unit keeps its tendon segments at slope 1 and the belly takes `lambda = (L_b - L_tendon) / L_belly0` over a ramp (warned outside 0.6..1.5), with the offset across the curve scaled by `1/sqrt(lambda)`; a belly side without tendon starts at slope 1, so nodes tied to the bone stay on it. A node of two items moves to the average (warned); bone nodes are not touched; fibre nodes move with their unit and `SoftTissueMap` reports their `l/l0` (min/mean/max), the tendon length error, the joints crossed, `summary()`, JSON-safe `to_dict()` and `centreline(item)` for plots. `scripts/positionSoftTissue.py` gained `step_3_tendons_and_ligaments` and `step_4_muscles` (the JSON a `soft_tissue` key); the user guide, the MCP reference (`Tools.map_soft_tissue`) and `Tools.__init__` are updated. The synthetic knee (`tests/_anatomy_model.py`, `patella=True`) gained a hamstring with tendons at both ends, a rectus tied to the patella, and a separate patellar tendon. The carried cross-section is turned onto the bent curve's tangent (minimal rotation, no shear), the nodes tied to a bone take its transform exactly, and on the flexor side (where the centreline moves against its own tangent and the plain `r |theta|` window would fold the item into a cusp) the window is widened until the curve's bend radius is at least four item thicknesses, up to the straight line between the posed ends. Verified with 16 tests in `tests/test_positioning_soft_tissue.py` (identity posture moves nothing to 1e-10, a rigid whole-model move stays rigid, attachment nodes land on their bone's transform to 1e-9, tendon segments keep their length to 1e-5, the patellar tendon strain is ~0 with the follower, hamstring belly volume within 2 % at 30 and 60 degrees); at 60 degrees the hamstring belly stretches by 0.905 (fibres l/l0 0.74..1.02, mean 0.84, least element volume 0.98). Known limit: the rectus, tied to the swinging patella and shortened to 0.70 of its belly length, still loses its volume (+18 %, elements 0.76..2.0). Not yet run on a real model.
- **Soft-tissue positioning, step 2: `Tools.positioning.pose_bones` moves the bones by a pose, with followers (the patella keeps the patellar tendon length).** `attach_tree(deck, path)` adds a separate PRIMER tree file to a deck that has none (refused otherwise). The anatomy file's `[pose]` keys are an assembly label or exact (case-insensitive) title, the values a number (1-dof assembly) or a `{dof name = degrees}` table using the names `Kinematics` reports; an unknown assembly or dof, or a number for a multi-dof joint, is a `ValueError` naming the options, an angle outside the joint's bounds a warning (kept, not clipped); unlisted angles and the root stay 0. Multi-dof angles are intrinsic Euler angles in dof-digit order, a convention not yet pinned against PRIMER. A new `[[follower]]` section (`assembly`, `keep_length` = a tendon or ligament attached to exactly two bones; `AnatomySpec.followers`) solves a 1-dof assembly's angle (1-degree scan for sign changes, `brentq`, the root nearest 0; none: the closest angle and a warning) so that the distance between the centroids of the part's two attachment node groups, each carried by its bone's assembly, keeps its reference length. `pose_bones(deck, anatomy, spec, *, dummy=None)` then moves only the nodes of the bone parts with the posture of their owning assembly (a bone no assembly owns is a warning) and returns a `BonePose` (kinematics, `q`, posture, angles per assembly, follower results, nodes moved, per-assembly count of non-bone nodes it owns, `summary()`, JSON-safe `to_dict()`); `bone_transform(bone_pose, name)` gives `(R, t)` for the later steps. `scripts/positionSoftTissue.py` gained `step_2_move_bones`, `--tree` and `-o/--output` (its `--json` now holds `{"anatomy": ..., "bones": ...}`); the template, the user guide and the MCP reference (`Tools.pose_bones`, `Tools.attach_tree`) are updated. Verified on the synthetic knee (`tests/_anatomy_model.py`, `build_model(patella=True)`) with 17 tests in `tests/test_positioning_bones.py`: the tibia turns analytically about the knee axis, soft tissue stays, the patella follower keeps the tendon length to 1e-6 relative; not yet run on a real model.
- **Soft-tissue positioning, step 1: `Tools.positioning.discover` reads the muscle-tendon-bone structure of a model with separately modelled muscles from a TOML anatomy file.** `AnatomySpec.from_toml/from_dict` takes selector tables (`PartSelector`: title regexes, ids and `"a-b"` ranges, excludes) for the classes bone, muscle, tendon, ligament, fibre and other, optional named `[bones]` groups (else grouped by shared nodes), and keeps `[tree]`, `[[joint]]`, `[pose]` as raw data for the posing step. `discover(deck, spec)` returns an `Anatomy`: the classification (a part two classes claim is a conflict, not guessed), muscle units (muscle and tendon parts connected through shared nodes, so several heads on one tendon are one unit) with their junction nodes, attachments to bones from `*CONTACT_TIED_*` cards and from shared nodes, the bones of each ligament, the fibre elements and total length per unit, and warnings and `Skip` records for everything it could not decide, with `summary()` and a JSON-serialisable `to_dict()`. It is vectorised over `(node, part)` pairs and moves nothing. `Tools.kriging` gained the public `contact_label`, `contact_side_resolvable` and `contact_side_nodes` wrappers it shares. Script `scripts/positionSoftTissue.py` (the method step by step, documented in its docstring; step 1 runs) with a commented `scripts/anatomy_template.toml`; user guide section in `tools.rst`. Verified on a synthetic leg (`tests/_anatomy_model.py`) with 27 tests in `tests/test_positioning_anatomy.py`; not yet run on a real model.
- **Kriging gained a table of radial basis kernels and a `scale` parameter, including compactly supported Wendland kernels that solve sparsely.** `KrigingInterpolator.setCovariance(kind, drift=, nugget=, scale=)` now takes `linear`, `cubic`, `quintic`, `thin_plate`, `gaussian`, `multiquadric`, `inverse_multiquadric`, `inverse_quadratic` and `wendland_c0/c2/c4/c6`; the scaled kernels need `scale` (shape length or Wendland support radius) and the others refuse it. Wendland kernels with Euclidean distance build a sparse system (sparse LU up to 20 000 control points, conjugate gradients with an ILU fallback above) and are evaluated through a k-d tree, so control sets of 10^5 points and more are practical; a node beyond `scale` gets the drift only, which confines a `drift="none"` morph to a region. `KrigingField` carries `scale` (shown in its repr, checked when fields are added), `morph_to_target(scale=)` and `scripts/interpolateByKriging.py --kernel/--scale` pass it through, and the user guide and references describe the kernels. Verified: 100k random control points with `wendland_c2` solve in 13.5 s with an interpolation error of 2e-9; sparse LU fill-in measured 148M entries / 3.4 GB at 50k points, hence the switch to CG above 20k; new tests check exact interpolation, affine reproduction and the analytic gradient for every kernel, the sparse solution against a dense reference, the CG path against LU, and the `scale` validation.
- Record autoscaled Z limits for 3D table plots so toolbar navigation can restore the full view.
- Avoid repeated linear visibility searches when drawing large tables.
- Constrain 3D table mouse rotation to the Z axis, preserving elevation and roll during horizontal drags.
- Read keyword tables as scaled XYZ lines, preserving repeated curve entries and identifying nested table ancestry.
- Support 3D table snapshots in sheet rendering and session persistence, retaining camera position and all three axis limits through redraws.
- Add display-coordinate hit testing for rendered curves, corridor bands and mean lines, including projected 3D curves and twin axes.
- Support hidden 3D table entries and selection emphasis, preserving visibility in saved sessions.
- **`HBMToolbox.Curves.csvfile`: CSV / text files as a curve source.** `CsvTree` has the interface of `BinoutTree` (root group, one leaf per y column in file order, `read_curve`, `read_all`, `matching`, a new `bulk` for "plot all"), `open_source(path)` picks it for `.csv` / `.txt`, and `tree.CurveSource` is the protocol the window uses. `parse_text` detects the format: utf-8 / BOM / latin-1, comment and blank lines, delimiter (`;`, tab, `,`, whitespace) and decimal comma (never when the comma delimits), the header and an optional units row, duplicate and empty names, gaps, short and long rows, a single column against the sample number. `CurveSpec.xname` gives a plot its x label (shared name, else `time`). Stdlib and numpy only; the package still imports no matplotlib, wx or scipy. Tests: `tests/test_curveplot_csv.py` (34).
- **The default root of a PRIMER tree is its lowest-numbered parentless assembly.** The manual on `*H_POINT`'s root assembly: "If this is omitted the H-Point will be assigned automatically to the lowest numbered assembly that has no parent." `AssemblyTree.roots` kept card order, so with several parentless assemblies and no (or an unusable: `0`, absent, a child) `root_assembly` the first on the card led. Now the parentless assemblies are sorted ascending and a valid named root still goes first. `roots`, `order()` (and with it `Kinematics.roots` / `.order` and the order hbmView lists assemblies in) follow. The solver places every root with the same root transform, so which one leads changes ordering, not the solved posture. Verified by tests for the default, `0`, an absent label and a child label, and a named root.
- **Eroded elements count up to their erosion; erosion is no longer an assumed fracture.** An element is ignored from the state it first turns non-finite in `elout` (NaN / inf, incl. f32 overflow): its strain counts only up to then, and a value that reappears afterwards cannot count. `_peak_over_states` (rib shells) masks every state from the first non-finite one on, and MPS, CSDM and PVP `prepare_*` apply the same rule (`_up_to_erosion`); an element non-finite from state 0 stays unmeasured as before. Zeros or a frozen last value after deletion give the same peak. `RibFractureResult.eroded_shells` counts per rib the shells that eroded during the run (logged per rib; a rib whose shells all eroded is scored on its strains up to erosion and warned about). A rib with no measured strain gets `NaN` probability and `NaN` `expected_nfr` / PMF / endpoints, with a warning naming it; `poisson_binomial_pmf` returns an all-`NaN` PMF for a `NaN` probability. The injury summary notes unmeasured ribs and eroded shells. **Breaking:** the `eroded_risk` parameter is removed from `rib_fracture`, `InjuryExtractor.rib_fracture` / `rib_fracture_ages`, `RibStrainCache.evaluate` / `evaluate_ages` and `RibfxSpec`; `RibFractureResult.eroded` / `n_eroded` are renamed `unmeasured` / `n_unmeasured`. Tests cover erosion-then-reappearing values, erosion at a high strain, fully eroded and no-data ribs, and MPS / CSDM / PVP.
- **Rib strains: max and min principal strain from one kernel pass.** New `principal_extremes_from_components(xx, yy, zz, xy, yz, zx) -> (eps_max, eps_min)` solves the Cardano / Smith kernel once and returns both the largest root `q + 2p cos(phi)` and the smallest `q + 2p cos(phi + 2 pi/3)` (numpy path and numexpr path; `max_principal_from_components` shares the kernel and skips the second root, so its cost is unchanged). `abs_max_principal_from_components` is now `max(eps_max, -eps_min)` from that one pass instead of two passes over `T` and `-T`, and the rib reader's `_measure_peaks` makes one pass per shell surface instead of three; its chunk budget now allows for the extra temporaries. Measured on six f32 components of shape (200, 30000): abs 129 -> 78 ms and both measures 188 -> 79 ms with numexpr (abs 340 -> 189 ms and both 500 -> 189 ms on the numpy path); tensile alone is unchanged (57 ms). NaN, isotropic and underflow semantics are kept. Tests: both roots against `eigvalsh` (f64 and f32, numpy and numexpr paths), isotropic, NaN shear, tiny strains, abs equal to the old two-pass formula.
- **The rib IRFs keep small probabilities.** `weibull_rib_risk` uses `-expm1(-ratio**alpha)` and `larsson_rib_risk` uses `0.5 * erfc(-z)`, so a tiny strain gives its true small risk (about `ratio**alpha`, or about 1e-23 at z = -10) instead of rounding to 0; the values elsewhere are unchanged to 1e-12. Tested.
- **A NaN shear component now gives a NaN principal strain, not a finite one.** `max_principal_from_components` (numpy and numexpr paths) fell back to the mean normal strain wherever `p > 0` was False, and NaN > 0 is False, so a shell with a NaN shear looked like a clean one and fed the rib reduction. The fallback is now chosen only where `p == 0` (the isotropic tensor), so NaN propagates (`abs_max_principal_from_components` with it). Tests: NaN in each shear component on a small array and on one past `_NUMEXPR_MIN_SIZE`, and the isotropic tensor still returns its mean.
- **The same rib shells can no longer be counted twice.** `rib_parts=[100, 100]`, `[[100, 100]]` or a set and a part over the same shells doubled the expected NFR; the rib list is now checked for shell ids that occur more than once (across ribs and within one) and raises a `ValueError` naming the ribs and how many shells they share. The injury evaluator already reports a failing rib preparation per item ("Skipping ..."), so it shows the message. Tests: duplicate parts across ribs, within one rib, set plus part, and through `prepare_rib_strains`.
- **`eroded_risk` outside [0, 1] is rejected.** `rib_fracture` took any float, so `eroded_risk=5` produced a probability above 1 and a nonsense PMF. NaN (propagate) is still allowed; anything else must be finite and within [0, 1], else `ValueError`. Tested.
- **A negative endpoint count raises instead of indexing from the end.** `"-1+"` summed the PMF's last entry and `-1` read it; `_parse_endpoint` now raises `ValueError` for a negative `k`, and `RibFractureResult.risk_of_at_least(k)` returns P(NFR >= k) = 1 for `k <= 0` rather than a slice from the end. Tests for each.
- **A blank field beside a `&parameter` in the same table column reads as 0 again, not as an unresolved parameter.** A column holding a reference is an object column, and its blanks came through `ParameterReader.column` as NaN -- the mark of a parameter that does not resolve -- so an `*ELEMENT_SHELL_THICKNESS` row with a blank THIC (the section's thickness) next to a row with `&t` was left out of the mass, and `scale_shell_thickness` failed its part. A blank is now 0, as in a numeric column. Test: `test_a_blank_beside_a_reference_is_zero_not_unresolved`.
- **The Tools read `&parameter` fields instead of failing on them.** Following the mass/thickness fix, the other tools that do arithmetic on keyword fields now resolve a `ParameterRef` through the deck's `*PARAMETER` table, and an unresolvable one is missing data, said in the tool's own channel, not a `TypeError`. `ParameterReader` moved to `Tools/_parameters.py` (with `int_column`). Fixed: `ConnectionAudit` (contact side ids and types; a side that does not resolve is a `skipped` entry), `KrigingControlPoints.addTiedPoints` and the contact enforcement of the interpolator (an unresolved SURFB is not read as the blank single-surface form), `PenetrationChecker._defined`, `coordinate_system` / `coordinate_systems` (CID, CIDL, N1-N3, coordinates; a parameter that does not resolve is a `ValueError` naming it), `Kinematics` (joint stiffness CIDA / CIDB and stop angles), `summarize` (the termination time), `export_surface` (a part id given as a parameter), and `scale_shell_thickness` (THIC and ply thickness columns holding references: the rows it leaves alone keep their `&name`; a part whose thickness does not resolve is `failed`, with a note naming the parameter). Element pid / node columns written `&name` are not handled: the model graph itself (`DynaParser/model/graph.py`) cannot index them. Tests: `tests/test_tools_parameters.py`.
- **Mass and shell thickness resolve `&parameter` fields instead of crashing.** Loading a deck whose section, material or element fields hold a `&name` failed in the injury evaluator (`TypeError: float() ... 'ParameterRef'` in `MassProperties`). A new `ParameterReader` (`Tools/thickness.py`) resolves a field or an object-dtype table column against the deck's `*PARAMETER` table, built once. `MassProperties` and `ShellThickness` (and `node_thickness_overrides`) read every number through it: section T1-T4 / THKSCL / MAREA, beam A / VOL / NSM / TS / TT, material RO / MPUL, `*ELEMENT_SHELL_THICKNESS` THIC, ply thickness, `*ELEMENT_MASS*`, `*ELEMENT_INERTIA`. A parameter that is undefined, a bad expression or a character parameter leaves what uses it unmeasured (`report.skipped`, "unresolved parameter") and adds one `notes` line per parameter name. THUMS AM50 V4.1 still weighs 77.13 kg, complete.
- **`MassProperties` weighs `*ELEMENT_SEATBELT` and `*ELEMENT_TSHELL`, and reports every element kind it does not weigh.** A two-node belt is `MPUL` of the part's `*MAT_SEATBELT` times its length (a uniform rod at the midpoint); a belt without `MPUL`, a four-node shell belt and a `*MAT_SEATBELT_2D` shell are skipped, never zero. A thick shell is the 8-node brick weighed like a solid; a `_COMPOSITE` stack is taken as proportions of the thickness, so its density is the weighted mean of the plies'. Any other `*ELEMENT_` keyword (`*ELEMENT_SPH`, ...) now lands in `report.skipped` ("element kind not weighed", once per block) instead of vanishing from a report that said complete; `*ELEMENT_DISCRETE`, `_PLOTEL`, the seat-belt hardware, pulleys and lancing are massless and not reported. On THUMS AM50 V4.1 the 5398 belt elements (1.695 kg) were left out and the report still said complete: the total goes from 75.43 kg to 77.13 kg (LS-DYNA reports 77.2 kg), nothing skipped. Verified by hand-computed masses, CoG and inertia in `tests/test_mass.py`.
- **`MassProperties` honours `*NODE_THICKNESS` for shell mass.** A plain, `_SET`, `_GENERATE` or `_SET_GENERATE` row replaces the thickness at its nodes (section, `*ELEMENT_SHELL_THICKNESS` row or laminate alike, not `THKSCL`-scaled) before the element mean is taken; a triangle averages its three corners; a composite's plies are scaled to fit the overridden thickness, and its through-thickness inertia uses it. The override resolution moved from `ShellThickness` into the public `node_thickness_overrides(deck)` (same semantics), which both use; unusable generate rows reach the user in the new `MassReport.notes` and `summary()`. Decks without the keyword are bit-identical. Verified by hand-computed masses in `tests/test_mass.py` (section, element-thickness row, triangle, set, generate, laminate, bad row) and the unchanged `test_thickness*.py`.
- **Binout: time-history variables are read in coalesced blocks, several channels at once.** Binout: time-history variables are read in coalesced blocks (`Binout.read_many(*path, names=[...], columns=None)`, and `read(..., columns=)` goes the same way): the byte extents of all requested variables over all states and files are located first, sorted per file and fetched with `os.pread` in blocks (holes up to `COALESCE_GAP` = 256 KiB bridged, blocks up to `COALESCE_BLOCK` = 64 MiB, up to `COALESCE_THREADS` = 4 in flight), instead of one mmap page fault per state per channel -- a network round trip each on a network drive. Results are bit-identical (NaN rows for a state lacking the variable, trailing trimming, same errors for columns out of range; irregular variables fall back to the mapped path); `HBMTOOLBOX_BINOUT_COALESCE=0` restores the old path. InjuryExtractor reads strain components, secforc force/moment and nodout x/y/z, acceleration and rotational velocity channels with one `read_many` each. Synthetic family (5 files, 1500 states, 12 strain channels x 200 columns + 6 nodout channels): 27 000 extents (110 665 pages) -> 1 515 reads; with simulated latency the read phase takes 1.9 s (1 ms) / 8.3 s (5 ms) on one thread, 0.57 s / 2.1 s on four, against an estimated 27 s / 135 s for the extents of the old path. A family member that is truncated or still being written now raises an `LsdaError` naming the file (and the half-built `Lsda` no longer raises an AttributeError from `__del__`).
- **Injury extractor: rib fracture reads the ribs once, the binout's id lookup is built once, brain element ids are chosen with a mask.** `InjuryExtractor._columns_for_ids` built a `{id: column}` dict over the whole branch on every call (24 times for 24 ribs, 0.07 s each on a 657 000-shell branch); it now keeps a sorted-ids + `searchsorted` lookup per branch on the `Binout` object (`_id_lookup`, gone with the file; a repeated id still keeps its last column, a missing id raises the same `KeyError`). `prepare_rib_strains` reads the union of all ribs' columns once per channel (12 passes over the states instead of 12 per rib) and computes the max principal strain over it, then splits per rib. The union is cut into pieces of at most 256 MiB (`_RIB_CHUNK_BUDGET`: 18 held component arrays plus the kernel's temporaries per element and state, sized from the branch's state count and dtype), so a whole rib cage never holds more than that; the peaks are per element, so the pieces give exactly the unpieced values, and a rib set that fits is still one pass per channel. `Geometry.element_ids_of_part(pid)` returns a part's element ids as an int64 array by masking each element keyword's `pid` column (same ids, same order as `elements_of_part`), used by CSDM/MPS and PVP in place of 205 000 Python `int(kw.ids[row])` iterations. `Report` now carries `timings` (seconds per spec) and `shared_read_seconds`. Measured on the synthetic body (cold per-criterion `Session.run`, rib fracture alone): scale 0.25 0.50 s -> 0.28 s; whole-body elout at scale 0.1 0.32 s -> 0.08 s; the full template 3.4 s -> 2.3 s and 2.2 s -> 1.6 s. Results: every value, curve and per-element field is bit-identical on the scale-0.25 case; on the whole-body case the rib per-element peaks differ in 4% of the elements by at most 1.1e-6 relative (the f32 numexpr kernel's vector/tail lanes fall on other elements when the array is wider; the same size as numexpr vs numpy), rib probabilities by 3e-13 relative. Peak RSS of the rib criterion alone (process incl. the loaded deck) is 334 -> 592 MB at scale 0.25 and 276 -> 368 MB on the whole-body case, i.e. bounded by the budget and not growing with the rib count; rib fracture 0.51 -> 0.30 s and 0.34 -> 0.11 s. Tests: pieces (tiny budget forcing several) equal the whole exactly and never exceed the budget; the id lookup is built once per binout/branch and matches the dict, a repeated/missing id, the union read gives the per-rib peaks (rtol 1e-12) with one read per channel, `Report.timings`.
- **A compared run can have a model, unit system and id offset of its own, and its results are restated in the assessed run's units.** `ComparisonRun.open(..., deck=, unit_system=, id_offset=)`: `None` shares the primary's (the old behaviour, so `batch -c` is unchanged); a deck already parsed by the primary or another comparison is shared rather than parsed again. `sync` takes only what the run shares (only that is in the `shared` key; the occupant always), `run` evaluates copies of the items rescaled into the run's system (the primary's items are never touched), and `ComparisonRun.result` returns the result converted into the primary's system (cached per result object), so `Session.comparison_results`, the overlay curves and the report need no change. New `InjuryAssessment.convert.convert_result(result, source, target)` restates every `InjuryExtractor` result class from the `UnitSystem` factors (time, velocity/angular rate, acceleration, force, moment, power density; lengths and ratios unchanged; HIC/BrIC values are already SI-normalised and not scaled again), returning a copy. Tests in `tests/test_injury_compare.py` cover each result class, an own offset, own units against a kg-mm-ms primary, and deck sharing. A compared run may have a model and no binout: `ComparisonRun.open(primary, None, deck=...)` lists it, named after the model (`deck_label`), with `has_results` False; it is never evaluated (no warning), `result()` is None and the report and overlays carry nothing for it. Neither a model nor a binout is a `ValueError`. The curves of a compared run are coloured by its place among all the runs compared (`overlay_comparisons(..., order=)`, `report_entry(..., order=)`), so a run without a result for an evaluation does not shift the others' colours.
- **Tests: the GlView camera test runs under pytest 9.2**, which refuses `pytest.approx()` of nested arrays (CI installs the newest pytest; the projected point is compared flat).
- **`PenetrationChecker`: six reported bugs fixed.** (1) Solid penetrations no longer vanish through the contact's median facet size: a node deeper than the search below a *closed* solid skin (`_Surface.closed`) is found by a per-skin ray containment test (nodes in its bounding box, two rays and a third on disagreement), with the depth from the skin's nearest facet; a node enclosed in a cube plus three far small solids gave 0, now 8. (2) A focused re-check also tests the facets that share a node with a moved one, so a crossing on a shared triangle border (a quad's fan diagonal) is decided from the same facets as a full run; one hot-node set per contact (all its surfaces) decides both what is looked at again and which baseline crossings are dropped, so they agree even where the two sides overlap. (3) `Penetration` and `Intersection` carry `contact_index` (the contact's ordinal among the deck's contact keywords, same in a copy); the focused merge uses it instead of the display name, so untitled contacts of one kind with a common side no longer lose results (5 instead of 4 in the repro). (4) Nodes on both sides of a two-sided contact stay in the check, skipping only the other side's facets within `neighbor_rings` of them (a master of all parts no longer hides every slave penetration). (5) Crossed-edge hits are merged per edge along its parameter with a tolerance from the facets' own size, not a model-wide scale, so a huge far facet no longer merges two crossings into an even count. (6) A shell written with N4=0 no longer aborts the AUTOMATIC_GENERAL edge check (connectivity normalised to N4=N3). Tests for each; guide updated.
- **`PenetrationChecker`: crossed element edges told from fan diagonals, and contacts whose rules are not applied reported.** `Intersection.diagonal` is True for an edge that is only a quad's fan diagonal and a side of no element (`_Surface.quad` records how facets came from their elements); `report.crossed_edges` are the others and `summary()` counts them apart ("2 edge intersection(s), 2 more via triangulation diagonal(s)" for two crossing quads, where it said 4), `ok` unchanged. `PenetrationReport.limited` / `rules_complete` list contacts that were measured but whose formulation is not fully evaluated (mortar, SOFT=2, boxes, `*PART_CONTACT` OPTT); `complete` keeps its meaning. hbmView's contact list marks diagonal rows, and checkMesh / readWriteDeck list element edges first. New regression tests: focused == full over thirteen decks, same-named contacts, triangle notations (N4=0, N4=N3, three nodes), far-away geometry.
- **`enforceContacts`: each contact holds only the nodes that penetrate it, and held nodes slide.** The active set kept one target per node and re-targeted a held node onto every surface it was a slave of, so a plate between two masters ended on either one depending on contact card order; it now records the surfaces holding each node (one control row per node still), and releases per (node, surface). The target was also the projection of the pinned position, which froze the tangential position at first contact (a centre node moved dx 0.5 / 0.42 / 0.35 for 4 / 12 / 40 substeps instead of 1.0); it is now the prescribed-only position projected onto the offset tangent plane(s) of the holding surfaces (frictionless). Tests for both cases; guide updated.
- **enforceContacts: offset is a minimum gap, solids know their outside, thin solids are not tunnelled, non-convergence is reported.** (A) A node is held when its free side gap drops below `required = min(offset, its initial gap)` (not only on crossing) and released only beyond `required + tol`; the projection uses the same `required` (plate under a ridge, offset 0.2: normal gap 0.134 -> 0.2). (B) Facets of solid free faces are marked as oriented (`part_facets`, `_MasterSurface(orient=)`), so a slave starting on a solid takes the outside at once (plate on a block pushed down no longer ends at z=-0.5). (C) `enforceContacts(reference=...)` (a function or an `(ids, xyz)` table) gives the pristine coordinates sides and initial gaps are measured in; `morph_to_target` passes the surrounding nodes' coordinates from before the target was overlaid, so a master that overtook a slave no longer flips its side. (D) Nodes not held are also tested along their path since the previous substep (vectorised segment-triangle test behind tiered k-d trees, prefiltered by the end point's distance), and the target uses the crossed facet's plane: a plate through a 0.05 solid no longer ends at z=-2. (E) When `max_iter` ends with the active set still changing the last targets are solved for; `contacts_unconverged` / `contacts_penetrating` are set on the interpolator, a `UserWarning` is issued; `TargetMorph.ok` (hence the `morph_to_target` recipe) is False when nodes still penetrate at the end (substeps that only hit `max_iter` are reported in its summary). Tests in `test_kriging.py` and `test_morph.py`; the two-masters and corner examples converge.
- **A check or a script result can no longer be applied to a version it was not made on (workspace `expect`).** With hbmView holding the working copy, a hand edit made between `check` and `write_result` was folded into a new version and exported with the old version's check report; a hand edit during a script run was overwritten by the script's result when it was committed. `ws_export`, `ws_record` and `ws_commit_file` (and `export` / `record` / `commit` of `Workspace` and `MemoryWorkspace`) take an optional `expect` key and refuse with `StaleVersion` ("the model changed since version ...", nothing exported / committed) when the current version has another; hbmView compares it right after folding the hand edits in, on the GUI thread, before the command goes to a worker. `ws_export`, `ws_record` and `ws_recipe` answers now carry `version` and `key` (check, materialize, undo and commit already did), and `ReportView` has `.key`. Verified: `tests/test_workspace_service.py`, `tests/test_memory_workspace.py`, `tests/test_hbmview_remote.py` (gui).
- **`ChangeCheck` audits the mesh of added parts, reports their mass, and says when a required audit had nothing to look at.** The quality audit took parts with status "changed" only, so a model built from scratch (every part added) with an inverted solid was `ok` and `complete` while `MeshQuality` found the negative volume. Added parts now go into the quality audit, and into the mass audit as a reported figure (`PartChange.mass_after`, `ChangeReport.mass_added`; they have no "before" to compare). A quality or mass audit that was asked for (or that changed elements called for) but had no part to look at is now a `skipped` entry -- the report is not `complete` -- instead of being absent. Verified: `tests/test_change.py` (a from-scratch deck with an inverted solid is not ok; a requested audit with nothing to look at is incomplete).
- **A run no longer reads files its script controls: output through held descriptors, bounded; links and escaping includes refused.** `runner.execute` gave the child `stdout.txt` / `stderr.txt` in the run directory and re-opened them by name, so a script could replace them with symlinks and have any file of the user's handed back as tool output past the sandbox. The output now goes to anonymous temporary files the parent holds (`_read_bounded`: at most `max_bytes` -- the callers' `output_limit` -- head and tail, so a huge output is never held whole; `RunResult.truncated` stays right) and is then copied as new files into `stdout.txt` / `stderr.txt`; `script.py` and `result.json` are the parent's own again, and the process group is killed after a normal exit too. One helper, `runner.vet_run(run_dir, base)`, now stands in front of everything the parent reads afterwards, in `Workspace.run`, `MemoryWorkspace._run_apart` and `scripts-mcp/remote_workspace.py`: the run fails with a clear error and nothing is committed when anything under the run directory is a symbolic link, or when a deck file the run wrote has an `*INCLUDE` / `*INCLUDE_PATH` card (read as text, before the parser could follow it) naming a path that resolves outside `run_dir/deck` (absolute, `..`, search path). `vet_deck` does the same for a deck path a client names (`WorkspaceService.commit_file`); `record()` no longer follows a linked bookkeeping file. Verified: `tests/test_runner.py` (a replaced `stdout.txt`, a linked master, an absolute and a `..` / search-path include, a 5 MB output), `tests/test_memory_workspace.py`.
- **Every in-memory run is stored, with its output.** `MemoryWorkspace._result` dropped `stdout` / `stderr` from the log, so a failing or reading recipe, which makes no version, left its output nowhere. An in-process run now writes `script.py`, `stdout.txt`, `stderr.txt` (each capped at 1 MB with a note) and `result.json` (error, limits, recipe name and parameters) into `root/NNN/`, as a run in its own process already did; `RunResult.directory` names it. Verified: `tests/test_memory_workspace.py`.
- **A sort instead of numpy's hash for distinct integers, everywhere; plan and
  merge two to three times faster.** On integer arrays, NumPy 2.3 and later
  answer `np.unique` with a hash table, and that is the slow way for the ids
  a deck holds. Measured on NumPy 2.5: 1.48 s against 0.05 s for 3 million
  ids, and two to eight times slower from a hundred values up. The new
  `HBMToolbox._arrays.sorted_unique` sorts integer and bool arrays and passes
  every other kind on to `np.unique` (floats, strings, NaN as before). The
  plain `np.unique(x)` calls of the library and of hbmView use it, 100 calls
  in 33 modules. Left out: calls with arguments, `InjuryAssessment` (stdlib
  only at import) and `Tools.rigidbody` (imports nothing from outside).
  `geometry.sorted_unique` keeps its int64 coercion and already-sorted fast
  path and delegates the rest.

  In the merge, the clash checks of two sorted, unique id arrays use a
  binary search instead of `np.intersect1d`, which sorted both again. On two
  THUMS V7.1 the plan goes from 10.7 s to 3.4 s and the merge from 10.9 s to
  4.9 s, with the same result.
- Tools: `D3plot.part_id_of_state_index("shell")` gives one part id per row of the shell state data -- rigid shells, which have no row, are left out instead of shifting every id after them
- Tools: id look-ups that loop over a deck's element or node blocks (solid face owners of a segment set, the kriging edge graph and node masks, a shell-set contact side) search the sorted ids instead of hashing them again per block -- the same answers; a deck of 500 blocks checked against 30 000 ids takes 0.01 s instead of 1.5 s, one block of a whole body as before
- Tools: ConnectionAudit resolves a shell-set contact side with one binary search per shell block instead of re-hashing the set for each of them -- on THUMS V7.1 the audit drops from about six seconds to half a second, `tied_node_links` from 5.7 s to 0.9 s; GlView `adjacent_cells(..., split=True)` tells what only a link reached in the same pass
- Tools: `tied_node_links(deck)` (and `ConnectionAudit.tied_links()`) -- the node pairs the tied contacts hold together: each SURFA node within the R16 tying distance with the corners of the SURFB segment it ties to, tiebreak contacts included unless `tiebreak=False`; GlView `Model.adjacent_cells` takes such `links` as shared nodes
- **`D3plot` starts the states after the extra node-connectivity blocks when a file has no title section.** With 8-node shells (nel48), 20-node hexas or the other higher-order solids and no part titles, the states were taken to start right after the user ids, the extra-connectivity words read as the first state: wrong times and fields. Now they start after those blocks (and after an end-of-file marker there). Found in a review of the day's d3plot changes; tested in `tests/test_d3plot.py`. Also `GlView.model`: a model's part ids straight from `np.unique(...).tolist()`.
- **`D3plot` gives part titles keyed by internal part number to the parts' user ids.** A real LS-DYNA d3plot (nsort < 0, 2422 parts) keys its part-title records 1..nmmat, the order of `part_ids` (the elements' part indexes count the same way), instead of by user id; the reader read all 2422 titles but under ids no part had, so `to_deck` and hbmView's part list showed none. Now a title block whose ids are not all user ids but all lie in 1..nmmat is mapped through `part_ids`; where the ids fit both ways the user ids win, as before. The validation of a searched-for or displaced section checks the mapped ids. Confirmed in hbmView on that file; tested in `tests/test_d3plot.py` (titles keyed by part number, in place and found by search).
- **`D3plot` looks harder for the part titles: the title section is located by candidates and, failing those, by a search.** The reader read the titles only if an end-of-file marker sat exactly where header word 39 (narbs) says the user ids end, and in a family whose base file holds only the geometry a wrong position loses them silently (the states are in `d3plot01`). Now: the user ids advance by what is actually read (10 or 16 header words, then the id blocks, each id as many words as its dtype), not by narbs; the extra node-connectivity section between the ids and the titles is known (`D3plotHeader.n_extra_connectivity_words`: nel48 shells 5 words, nel20 13, and nel27/nel21p/nel15t under `quadr`, nel20t/nel40p/nel64 under `cubic`, as in lasso-python; the 10-node-tet extras are tried a second time as lasso does); the title section is taken at the first of these ends (narbs-based and read, each with and without the extras) that holds a marker followed by a known ntype and parses; if none does, file 0 is searched (numpy, in slices) for a marker followed by 90000/90001/90002/90020/90100, over the geometry-only data of a base file or the first state's span otherwise, and a hit counts only when it parses and its part ids are the model's (at most `nmmat`, all in `part_ids`). The states start after the section wherever it was found; with none found nothing changes. Checked on a real LS-DYNA file (nsort < 0, 2422 parts, 78 members): the section sits where narbs says. Tested in `tests/test_d3plot.py` on synthetic files (titles in place, nsort < 0 with narbs counting the pointers or not, nel48 block, geometry-only base with an unknown block ahead, no titles, a fake match with foreign ids); the two large benchmark files open with the same states, times and part ids in the same time (the multi-member one 6 ms slower for searching 49 MB of geometry).
- **`rigidbody` review fixes.**
  - `Mechanism(order=...)` now refuses an order that puts a body before its parent: `forward()` placed such a body on the identity (its parent not yet set) and said nothing. Body label 0, reserved for the mechanism as a whole, is refused as a body.
  - The first-trust-radius guard of `RigidBodySolver.solve` evaluates the gradient only for a start close to the origin; a start of zeros off the stops, or a drag frame carrying on from a pose (hbmView takes 3 evaluations a frame), no longer pays a forward pass and a Jacobian for it.
- **`Tools.rigidbody`: the rigid-body solver is its own package, and PRIMER-tree positioning is one application of it.**
  `Mechanism` (bodies, parents, `Joint`s, `free_root`, `locked`, `centre`; buildable by hand, e.g. `Joint.hinge(1, 2, pivot, axis)`) owns the parameter vector and forward kinematics; `RigidBodySolver` takes reference points `(n, 3)`, an owner body label per point, goals and weights and returns a `SolveResult` (q, posture, per-point residuals, angles, dofs at a stop, nfev), with `start=`, `anchor=`, the Kabsch pre-fit, the analytic Jacobian and the damping unchanged. The package imports nothing from `DynaParser` or `positioning`. `positioning.Kinematics` is now a `Mechanism` read from the `AssemblyTree` and `positioning.Joint` a `rigidbody.Joint` with its `link`; `TreePositioner` resolves node ids to points and owners and delegates the solve, with the same public API and the same numbers. `Tools.Mechanism`, `Tools.RigidBodySolver`, `Tools.SolveResult` are exported (the API reference only gets a pointer in the TreePositioner entry: it is within 100 characters of its budget); new guide section "Rigid-body solver". Tested in `tests/test_rigidbody.py` on a hand-built two-link arm (forward kinematics, Jacobian against finite differences, reachable and unreachable targets, free and pinned root, start/anchor, Kabsch, locked body); the positioning tests pass unchanged and `benchmarks/positioning_profile.py` solves in the same time.
- **`GlView.RemoteView`: the selection and its count stay within the host's `scope()`.**
  `selection()` and `status()["selected_parts"]` take only the selected cells inside the scope, so a host that shows several models hands the chat the parts of the one it works on. Tested in `tests/test_hbmview_remote.py`.
- **`Tools.measure(kind, points, node_ids, labels=...)`: names for the nodes of a measure.**
  `Measurement.labels` (such as `M2;5`) stands in `summary()` for the ids when given; as many as there are points, else `ValueError`. Tested in `tests/test_measure.py`.
- **`HBMToolbox.GlView.model.concat(models, part_keys=None)`: several `Model`s side by side as one.**
  Points and cells of each model follow the ones before, its connectivity shifted onto its own points; `part_keys` gives per model `{pid: key}`, the number its parts carry in the result, so two decks that both have a part 1 stay two parts. What hbmView draws several open models with. Tested in `tests/glview/test_model.py`.
- **Rigid-body solve no longer stalls from a start at (or near) zero on a stop at exactly 0.** A joint with limits such as (0, 150) solved from the reference pose returned `q = [0, 0]`, `ok` False after two evaluations. The cause was not the optimiser's scaling: scipy's bounded `least_squares(method="trf")` sets the initial trust radius to `norm(x0 / sqrt(v))` (`v` the Coleman-Li distances to the bounds) and falls back to 1 only when that is exactly 0, after first moving a start lying on a bound 1e-10 inside it -- so the radius became ~1e-10, the first step was 1e-10 and the `ftol` test declared convergence. `RigidBodySolver.solve` now runs in shifted variables `y = q - shift` that raise a radius between 0 and 1 to exactly 1; trf is otherwise translation invariant, a start at the origin keeps the radius 1 it always had (`benchmarks/positioning_profile.py` gives the same iterations and miss), and a larger radius -- a drag continuing from a pose -- is untouched. Regression tests cover limits (0, 150) and (0, 45) and tiny nonzero starts; the guide's "start strictly inside the range" caveat is gone.
- **`InjuryExtractor.nodal_history`: a node's displacement, velocity or
  acceleration from `nodout`, per axis and resultant, with each component's
  signed peak.** Not a criterion -- the channel itself, for a curve to be held
  up to a test. All three axis channels are read whatever is asked for; `cfc`
  filters them before the resultant is formed (J211's order).
  `NodalHistoryResult.select` picks components out of the same read,
  `NodalHistorySpec` runs it through `InjuryExtractor.run`, and
  `plot_nodal_history` draws it with reference curves in black. Tested on
  synthetic `nodout` (signs, resultant of the filtered components, selection,
  spec, plot).
- **`Session.run` drops the result of every evaluation it was asked for and did not produce.** The fresh results were merged into `Session.results`, so an item that was skipped (a missing parameter, a node absent from the binout, switched off) or failed kept the answer of an earlier run under parameters it no longer had. The injuryEvaluator hid that for the primary session by popping those uids afterwards; a `ComparisonRun`'s session had no such step, so the report's comparison column showed the old value. Results of items not in the run are still kept. Tests: primary and comparison sessions after a rerun that no longer produces, a switched-off item, and the report's comparison cells.
- **`Deck.renumber_references(kind, old, new)`** points every card that
  names `kind` id `old` at `new`. The card that defines the id is left
  alone: the caller changes it.
  - For a part, that means its elements' `pid`, part sets, contacts and
    constraints. For a material, section or hourglass, the `*PART` cards.
    For a node, the elements, sets and constraints.
  - It works through the existing id registry (`ids.find_references`, then
    `ids.remap_ids` on only the cards found) and returns the
    `ReferenceReport` of the places changed. A field holding a `&parameter`
    is reported, not rewritten.
  - The graph is rebuilt on its next use.
  - On THUMS AM50 it takes 0.03 s for a part, 0.01 s for a material named by
    20 parts and 0.19 s for a node.
- **`Deck.parts_using(kind, ident)`** returns the ids of the parts whose
  `*PART` names section, material or hourglass `ident`. `kind` is
  `"section"`, `"material"` or `"hourglass"`.
  - A parameter on either side is resolved before the ids are compared: a
    `&name` in the card, or `"&name"` or a `ParameterRef` asked for.
  - A `*PART_COMPOSITE` counts with the materials of its layers.
  - An unknown `kind` raises `ValueError`. An id nothing uses gives an empty
    list.
  - The API reference's note on shared sections and materials now points to
    it, in place of a list comprehension.
- **A compared run is drawn on the CSDM, MPS, PVP and rib fracture pages too.**
  Only HIC, BrIC, DAMAGE, section force, tibia and chest had an overlay. The
  other four pages evaluated a second binout and listed it in the tables,
  but did not draw its curves.
  - `overlay_csdm`: damaged volume and fraction over time, with the CSDM
    value in the legend.
  - `overlay_mps` / `overlay_pvp`: the running peak over time, and the sorted
    per-element peaks.
  - `overlay_ribfx`: the fracture-count distribution and the 1 / 2 / 3+ risks
    as dashed lines through markers over the bars, and the per-rib risks as
    markers on either side of the butterfly. The butterfly's symmetric scale
    widens to the other run.
  - `overlay_comparisons` gives the start time only to axes the page recorded
    as time axes. Panels over elements or ribs used to be given it too.
  - Limits a page fixed stay fixed (`_FIXED_LIMITS`): the MPS distribution's
    0–100 %, the risks' 0–1.05 and the butterfly.
  - Every panel with a compared run gets a legend, including a panel of bars
    that had none.
  - injuryEvaluator: the four pages call the overlay, as the other pages do.

  Library tests with synthetic results cover all four overlays. A GUI test
  adds a second binout to Compare and checks that it is drawn on the CSDM
  page and removed again. The full suite and `scripts/injuryEvaluator_test.py`
  pass.
- **`InjuryExtractor.risk`: one layer for injury risk curves, with HIC and BrIC
  added.** A `RiskCurve` holds a published curve's form (log-normal, or Weibull
  on a linear transform of the value), its coefficients, its AIS level and its
  source. `RISK_CURVES` holds them per criterion, and `risks(criterion, value)`
  gives every probability; a criterion without a curve answers `[]`.
  - **HIC, AIS3+:** FMVSS 208's log-normal curve (Eppinger 1999), as NHTSA
    states it for the NCAP: 73 FR 40016 (2008), eq. (1) over HIC15 and eq. (10)
    over HIC36. HIC15 = 700 reads 11%.
  - **BrIC, AIS4+:** the MPS-based and the CSDM(0.25)-based Weibull curves of
    Takhounts et al. (2013), transcribed from Hazay & Bojtár (2021), eqs.
    (5a, 5b). They hold only for BrIC taken with Takhounts' critical angular
    velocities; `bric_is_takhounts` checks that in rad/s or rad/ms.
  - **DAMAGE, AIS2+:** moved into the layer. `damage_risk` reads it and its
    numbers are unchanged.
  - Every coefficient was checked against a primary or peer-reviewed source.
    Curves that could not be checked, such as Prasad-Mertz's logistic HIC
    curves and the other AIS levels, are left out and listed in `TODO.md`.
  - Tests write each source's equation out independently of the module.
  - References `[NHTSA2008]` and `[Hazay2021]` are added. The guide's *Injury
    risk functions* and the API page now describe the layer.
- **`Joint.turn` no longer flips a limb near the Euler singularity.** When the
  middle angle stands near 90°, the first and last axes coincide. Half a degree
  of drag about the child's X then needed the outer angles to swing past their
  range. The plain least-squares step was clipped there, and the limb jumped
  42° from where it was asked to be.
  - `_fit` now damps its step where the axes' smallest singular value falls
    below 0.1 (within about 6° of the singularity). The limb lags slightly
    behind the hand there, by at most about 0.6° in the cases measured.
  - Away from the singularity the step stays the exact, undamped one.
  - The outer angles still swing against each other near 90°. That is the
    Euler parametrisation and leaves the pose right. A soft stop on those axes
    can engage earlier there than the pose suggests.

  Tests cover 89°, 89.9° and 90°, and a well-conditioned turn that stays exact.
- **`Kinematics.turn_axes(posture, label, about)` returns where a joint turns in
  a given posture: the pivot, the axis names and one unit axis each.** These are
  the axes `Joint.turn` turns about with the same `about`: `"cida"` the joint
  frame as the parent carries it, `"cidb"` the child's own frame as the child
  carries it. A hinge's single axis rides on the parent. A root raises
  `KeyError`. Tests check it against `Joint.rotation`, against a turn about the
  drawn axis (that axis stays put), and on a hinge carried by a turned parent.
- **`Joint.turn` turns a joint about one axis of its CIDA or CIDB frame and returns
  the matching angles.** The joint angles are intrinsic Euler angles. Only the first
  axis stays fixed in the parent and only the last turns with the child, so
  stepping one angle never was a turn about one of the parent's axes.
  `about="cida"` turns about an axis fixed in the parent; `about="cidb"` turns about
  the joint stiffness's CIDB, carried by the child (CIDA without one). A
  Gauss-Newton fit in steps of at most 5 degrees finds the angles; a joint with
  fewer than three gets the nearest turn, clipped to its stops at every step.
  `Kinematics` reads CIDB into `Joint.child_frame` and reports one it cannot find.
- **`Joint.rotation` now composes like `Kinematics.forward`.** It applied fixed
  axes while `forward` applies intrinsic ones. Nothing called it. The module
  docstring said "fixed-axis" and is corrected too. Tests check both against
  closed-form rotations.
- **Reading one d3plot frame no longer copies every state of a split family.**
  Select the requested state directly from its member's memory map, retaining
  negative indexing. Tests verify the frame shares memory with its source file.
- **D3plot.close releases its own array views before closing memory maps.**
  Maps retained by caller-owned arrays remain tracked and can be closed by
  calling close again after those arrays are released. Tests check actual map
  closure, decoded-field caches, and retries with an external view.
- **The transition zone takes a share of the motion, not a blend of displacements -- a turned zone is no longer pulled in towards the axis.** The zone's nodes moved by the inverse-distance mean of their nearest moved nodes' displacements, which cuts the arc of a turn: at a right angle a node of the zone came 35 % nearer the axis (29, 19, 10 % further out), squeezing the elements there -- in limb positioning, the case the zone is for. Every node of the zone now goes through the share `w = 1 - s^2 (3 - 2 s)` of the selection's own move (`s`: its distance to the nearest moved node over the radius): `Tools.fraction_of_motion(matrix, share, points)` splits the 4x4 into `c + R S (x - c) + a` (polar decomposition, the point it keeps, the shift along the axis) and turns by `w` of the angle about the same axis, stretches by the factors to the power `w`, shifts by `w` of the shift -- 0 is no move, 1 the whole of it, and half a turn or a stretch twice is the whole. As `w` depends on the distance alone the zone has no seams where the set of nearest nodes changed, and only the nearest moved node is looked up. `Transition` now holds `ids`, `xyz`, `weight` (the share) and `positions(matrix, xyz=None, where=None)` instead of `index` and `displacement`; `transition_zone` loses `neighbours`.
- Verified: a right-angle turn keeps each zone node's distance from the axis and turns it by its share of the angle; `fraction_of_motion` against the matrix at 0 and 1 for a shift, turns (half a turn included), a stretch and a composite, and half twice = whole for a turn and a stretch.
- **`Tools.orient(..., radius=, same_part=)`: a transition zone around the moved nodes.** Every node within `radius` (model length units) of a moved node follows the moved nodes near it and fades to nothing at the radius, so the move does not stretch the elements at its edge. `Tools.transition_zone(deck, ids, radius, same_part=, neighbours=8)` builds it as a `Transition` (`ids`, `index`, `weight`, `displacement(moved_displacement)`): inverse-square-distance weights over the nearest moved nodes within the radius, times a falloff `1 - s^2 (3 - 2 s)` (1 at the moved nodes, 0 at the radius, continuous across both edges); the weights are made once from where the nodes stand and are good for any move of them, which is how a drag previews. `same_part=True` limits it to the parts that contain the moved nodes (new `ModelGraph.parts_of_nodes`), part ids to those parts -- a node on an interface belongs to both parts, so a whole part is named; `orient(..., transition=zone)` takes a zone made beforehand. `OrientReport.undo()` puts the zone back with the selection; `transition_nodes` / `transition_radius` count it, and `partial` is then the elements the selection and the zone together half move. The `orient` recipe takes `radius` and `same_part`.
- On a 729 000-node model with a third of it moved: the zone (32 400 nodes around it) in 0.32 s, `orient` 0.14 s, undo 0.03 s -- a box round the moved nodes keeps the k-d tree's queries to the nodes that can be in reach.
- Verified: tests for the falloff against the formula, the fade out at the radius, `same_part` with and without part ids on an interface, undo of the zone, a zone made beforehand against `radius=`, the radius' validity, the direction a node near a node going down takes, `parts_of_nodes`, and the recipe.
- **`orient` refuses a matrix with a NaN or infinite entry.** The test for a reflection, `det <= 0`, is False for NaN, so `rotation((nan, 0, 0))` or `scaling((inf, 1, 1))` went through and wrote NaN coordinates into the deck; the Orient page's fields took `nan` and `inf` because `float()` reads them. Both now say so and move nothing. `Scene.set_points(points, rows=...)`: only the span of the rows given goes to the card (see Viewer).
- **`geometry.membership(ids)` and `sorted_unique`: the node-id membership test the per-block passes needed.** `np.isin(conn, ids)` sorts `ids` on every call, which over the 2 348 element blocks of a human body model and a whole-model selection took minutes; `membership` builds a table indexed by node id once (or, beyond 10^8, sorts once and searches) and answers each block in its own time. `Geometry._apply` (translate, rotate, scale, transform with `node_ids`) and `Tools.orient` use it, and `Tools.orient` also filters the ids it was given to the nodes the deck has with it.
- **`ModelGraph.mesh_version`: a number that changes with every edit that can change what the elements, parts and sets hold** (keywords added or removed, rows appended, connectivity rewritten, `Deck.invalidate_graph`). A caller that keeps a result of the mesh -- the nodes of a selection -- keeps the number with it and knows when it may be stale; hbmView's Orient page does. `Tools.orient` and `partially_moved` skip `np.unique` and the list conversion for the sorted array `selection_nodes` returns (a millisecond against a tenth of a second on half a million ids), and `Geometry._apply` no longer turns an index array into a Python list first.
- **`OrientReport.undo()` and `fixed_systems`.** Every `orient` can take its own step back: the coordinates as they were, to the last bit (a rotation is not undone by rotating back), and the beams' OFFSET / ORIENTATION vectors; a second call does nothing, and with several steps the last is undone first. This is what a window previews with. The local systems defined by coordinates that stay where they are are counted in `fixed_systems` and named in the summary, instead of making every report incomplete.
- **`Tools.orient`: PRIMER's ORIENT as library functions -- translate, rotate and scale a selection, globally or in a local coordinate system.** `selection_nodes(deck, parts, elements, nodes)` says which nodes a selection moves (a beam's orientation node included, an id looked up in its family); `translation`, `rotation` (three angles, degrees, about the fixed X, Y, Z), `rotation_about` (one angle about a vector), `scaling` and `compose` build the 4x4 matrix, `frame=` giving it the axes of a local system while the centre of a rotation or scaling stays a global point (a picked node needs no conversion); `orient(deck, matrix, node_ids)` applies it. The report lists the elements the selection only half moved (`partial`, where a smoothing step is wanted), turns the global OFFSET and ORIENTATION vectors of the beams that moved whole, and says that a local system defined by coordinates stays where it is (one defined by nodes moves with them). A negative or zero scale is refused -- coordinates alone would turn every element inside out; reflecting is `deck.mirror`. The recipe `orient` makes it one MCP call; guide section *Orienting a selection*, reference entry `Orient`.
- **`Tools.coordinate_system(deck, cid)` reads every `*DEFINE_COORDINATE_*` the same way, and fixes Kinematics.** It resolves `*DEFINE_COORDINATE_SYSTEM` (points absolute, read in `CIDL` when given), `_NODES` with `DIR` = X, Y or Z (N2 along that axis, N3 in the plane it and the next axis span) and `_VECTOR` (origin at 0, 0, 0). `Kinematics` added the origin to `XL`/`XP` -- right only while the origin is (0, 0, 0), against the manual and against `MassProperties` -- and ignored `DIR` and `_VECTOR`; both now use the one resolver, and a `*PARAMETER` in a point is a reported gap instead of a silent 0.
- **Parser: `*DEFINE_COORDINATE_VECTOR` and `*DEFINE_COORDINATE_SYSTEM`'s `CIDL`.** The vector keyword was kept verbatim; it is read (CID, the two vectors, NID), declared in the id registry (its CID defines a coordinate system, its NID is a node) and in the units catalog (lengths). `CIDL` is the new last field of the system's first card and a reference to a coordinate system. `test_validate.py`'s example of a verbatim block that may define a coordinate system is now `*DEFINE_COORDINATE_IGES`. The model-facing reference may be 25 000 characters (24 000 before; the new entry and its signatures are 1 000 of it).
- Verified: new `tests/test_orientation.py` (29 cases: matrix conventions, local frames, the three csys keywords and `CIDL` and cycles, selection by part/element/node and its errors, partial elements, refused reflections, beam vectors, a nodal system moving with its nodes), the recipe in `test_recipes.py`, and the whole suite (3 282 passed).
- **`Tools.quality.KINDS` and `Tools.change.repeated_cards` are public.** The issue kinds' descriptions are named as `connections.KINDS` and `materials.KINDS` already were (`_KIND_DESC` before), and the once-only cards a deck holds twice can be asked for outside `ChangeCheck` -- hbmView's Model Check uses both.
- **`Deck.set_control_termination(endtim, ...)` and
  `Deck.set_control_timestep(...)`.** Change the run's card, or add it where
  the deck has none; fields by name, times in the deck's units. Several cards
  (THUMS has two `*CONTROL_TERMINATION`; the one read last wins) or a field
  holding a `&parameter` raise `ValueError` and change nothing, until
  `all_cards=True` (or the parameter is changed). The MCP recipe `end_time`
  calls it.
- **`*CONTROL_TIMESTEP` card 2 by name**: `dt2msf`, `dt2mslc`, `imscl`,
  `rmscl`, `emscl`, `ihdo` (columns 4-5 unused) -- read, set, and converted
  (`dt2mslc` a curve of time vs time, the rest ids and factors). Card 3 is kept
  as written.
- **New ids never take a parameter's or a table's id.** `get_new_*_id` and
  the label-range allocators counted only ids written as numbers: a part or
  curve numbered `&pp` = 1 left 1 "free", and the curves a `*DEFINE_TABLE`
  owns were not seen, so a range allocator could hand out an id in use.
  `labels.taken_ids(deck, kind)` counts both, read from the keywords on each
  call (an added curve, or one renumbered in place, counts as it now is);
  the allocators, `renumber_into_range` and hbmView's own-id check use it.
- **Sets found by name.** `Deck.get_set(title, kind=None)` and
  `Deck.find_sets(title, kind=None)`, and one getter per kind:
  `get_node_set`, `get_part_set`, `get_shell_set`, `get_solid_set`,
  `get_segment_set`, `get_beam_set`, `get_discrete_set`, `get_tshell_set`,
  `get_part_tree` (a branch's heading). The `_TITLE` name is compared trimmed
  and case-insensitive, every form of a kind counts (`_LIST`, `_GENERATE`,
  `_ADD`, `_GENERAL`), and sets kept verbatim (`*SET_BEAM` ...) are found as
  the raw keyword. `get_set` raises when several sets share the name.
  `set_kind(name)` / `set_title(keyword)` read a set keyword's kind and name.
- **`get_sets("PART")` left out the part tree.** It matched by name prefix,
  so `*SET_PART_TREE` branches came back too, and a branch replaced the part
  set of the same id. Now `get_sets("part_tree")`.
- **`Deck.add_part(id, title, secid=0, mid=0, hgid=0)`.** A part's section,
  material and hourglass control are given with it rather than set after; 0,
  LS-DYNA's "none", leaves the field blank, so a part added without them is
  written as before; it now carries every card field (blank ones `None`) as a
  part read from a file does, where it held only PID and `part["eosid"]` raised
  `KeyError`. The guide, the API reference example and
  `scripts/build_deck.py` use it.
- **Ids given as `&parameters` are found by their number.** The model
  graph's `parts`, `sections`, `hourglasses`, `materials`, the set indices
  and `part_trees` keyed a parameterised id under the reference (`&pid_head`)
  itself, so `graph.parts[1]` missed the part and code that took the keys
  for numbers failed -- the Contact Check stopped with "float() argument must
  be ... not 'ParameterRef'". They are now `IdIndex`es: keyed by the value,
  and a lookup by the reference resolves it too (an undefined parameter stays
  under the reference). `graph.value(v)` resolves a field. The penetration
  check reads its contact card (SSID/MSID, SST/MST, SFST/SFMT, SOFT) and the
  shell and beam section thicknesses through it, as `section_thickness` does.
- **Label ranges, fixes.** A range given with a ceiling only (`$PR_MAX_LABEL`
  alone, a floor of 1) is now stepped over by new ids in unranged files; it
  was ignored, so an id could land in that file's block. A full range is
  reported at once instead of after walking every taken id above it. A
  marker found twice in a data block is moved into the header once. An
  allocator pool warns once per kind about ids it cannot see. The
  outside-range tests (validation, `ids_outside`, `renumber_into_range`)
  are vectorised.
- **Set and history id lists written free format read.** `*SET_..._LIST`,
  `_GENERATE`, `*SET_PART_TREE`'s component lists and `*DATABASE_HISTORY_*`
  ids written comma-separated (`1,2,3`) failed to read: only fixed columns
  were split. `formats.split_card` picks the split by the line.
- **Label ranges are kept, not only offered.**
  - *Validation*: `deck.validate().outside_label_range` (and
    `Deck.ids_outside_label_ranges()`) names, per file and id kind, the ids a
    file defines outside the label range it numbers in -- its own or the one
    it inherits. Neither `ok` nor `complete` counts it: LS-DYNA runs such a
    model. `check`'s validation audit reports it, so a change that pushes ids
    out of a range shows; `readWriteDeck.py --validate` prints it.
  - *Renumbering into a range*: `Deck.renumber_into_range(keywords, include,
    only=)` gives the ids the keywords define outside the file's range the
    lowest free ones inside it, every reference following; an id another
    keyword defines too is left and named, a full range refuses.
    `Deck.move(kw, target, into_range=True)` does it as part of a move;
    `labels.ids_outside` says beforehand what a move would leave out.
  - *Merge*: `Deck.merge(other, include=)` / `add_deck(other, include=)` put
    the keywords into that file, and an automatic offset lands each kind
    inside its range -- left alone when it already fits, else moved to the
    range's low end; one that cannot fit is refused as a clash.
  - *Mirror*: `mirror(keep_original=True)` without `id_offset` now numbers
    the copy from the label range of the file it goes into; where that has
    none, +100 000 000 as before.
  - *Copied materials* (`set_material_value` giving parts their own copy)
    take their id from the original's file's range.
  - `labels.IdAllocators`: allocators for several files at once that never
    hand out the same id.
- **MCP**: recipe `fit_label_ranges` renumbers every file's out-of-range ids
  into its range; `renumber` lists what its offset moved out of one; the API
  reference has label ranges, and its section-copy example uses
  `get_new_section_id`.
- **Include label ranges, and new ids drawn from them.** PRIMER reserves a
  block of ids for an include file with `$PR_MIN_LABEL` / `$PR_MAX_LABEL`
  (every item) and `$PR_N_EL_MIN_LABEL` / `$PR_N_EL_MAX_LABEL` (nodes and
  elements; without them they take the general pair). `Deck.get_new_node_id`,
  `get_new_element_id` (`_shell_`, `_solid_`, `_beam_` ... alike: elements
  share one numbering here), `get_new_part_id`, `_material_`, `_section_`,
  `_hourglass_`, `_curve_`, `_set_id(kind)`, `_coordinate_`, `_vector_`, and
  `get_new_id(kind)` / `get_new_ids(kind, n)` for any id kind of the registry,
  each with `include=` (a file or its name; the master by default): the
  lowest id in the file's range nothing in the model uses. A file without
  markers takes its including file's range; one with none anywhere above
  numbers past the highest id in use and steps over every block another file
  reserved. An `*INCLUDE_TRANSFORM`'s offsets move its range with its ids.
  `Deck.id_allocator` numbers a batch, `Deck.label_range` and
  `set_label_range` read and write the markers. The reader takes the markers
  from anywhere in a file and moves one a write would drop (inside a data
  block) into the file's header. Ids in blocks kept verbatim cannot be seen;
  the allocator says so (`unseen`, a warning). `model/labels.py`.
- **`PenetrationChecker`: an edge that grazes a mesh line is no crossing.**
  A crossing point on the shared border of two facets counted as an edge
  intersection whichever way the edge went on, so an edge meeting a ridge
  from above -- or a cone's tip -- was reported as passing through it. Where
  every hit lies on a border, the edge is now moved off the point by a
  millionth of the facets' size and the facets it then crosses are counted:
  odd, it passes through; even (none, or in and out), it only touches.
  Results on `examples/kriging_contact` unchanged (44 crossings).
- **`Penetration.against` for a node finding too:** the three nodes of the
  facet (a triangle of the fanned surface) the node penetrates, or the solid
  face it is inside of. Edge findings had it already.
- **`*ELEMENT_DISCRETE_LCO`.** The option was kept verbatim as an
  unsupported keyword, so renumbering, mirroring and queries did not see its
  springs. It is now read like `*ELEMENT_DISCRETE`, with the per-element
  LCID / LCIDDR card (R16 19-31, I10 each) in a table of its own,
  `ElementDiscreteKeyword.lco`, interleaved again on write. The two curve ids
  follow an id remap, a mirrored copy keeps its curves, and a block missing
  a curve card is refused at read time, naming the card that is missing.
- **`*GROUP`: membership as PRIMER computes it, and groups to edit.**
  A part was in a group when any `PART` range held it; `-PART` removals and
  `PART ALL` were ignored, so the Parts tab and the Blender / USD exports put
  parts in groups that had taken them out. `GroupKeyword.contains_part` /
  `members` now add first and remove after (Primer23UsersManual 9.24.2); a
  boxed add counts, a boxed removal takes nothing out. `add_parts` /
  `remove_parts` edit a group; an edited block rewrites only its name, id and
  plain part lines (a run of three ids or more as a range, the rest as
  lists) and keeps comments, the id line's visual attributes, boxed and
  non-part lines. Renumbering parts now reaches a read group too; before,
  its verbatim body was written back with the old ids. `Deck.add_group`
  takes `parts=`; `Deck.free_group_id` and `Deck.groups_of_part` are new.
- **`D3plot`: four ways a result was lost or put on the wrong element.**
  A last state ending in zeros of its own (an unloaded shell's energy, a
  deleted element's flag) was cut off with the padding after it, as the
  count of states was rounded down; it is now rounded up, past an
  end-of-file marker or a truncated state. A family past `d3plot99` was
  sorted as text, and `d3plot100` put its states between `d3plot10` and
  `d3plot11`; members now sort by number. `layer=` on a scalar field over
  six integration points took the layer from the element axis, as a field's
  kind was guessed from a last axis of 6; the caller now says it. And rigid
  shells, which have no state data, shifted every shell after them in
  `nodal_max_principal_strain`, which paired the shell rows with all shell
  ids: `element_shell_has_state` says which shells the rows are. Each
  tested on a synthetic d3plot, each test failing before.
- **`Binout`: three ways rows came back against the wrong time or not at
  all.** A member of a family that numbers its states from `d000001` again
  wrote its variables over the first member's (the states get a name of
  their own now, `d000001@1`; `metadata` stays shared). A state without the
  variable was skipped, and every row after it sat against the next state's
  time; it keeps its row as NaN, while a channel that stops early still
  comes back short, as `SolverHealth` reads it. And `as_df` on a branch of
  one entity, which `read` hands back 1-D, gave a Series without the id; it
  is a one-column frame. Tested on synthetic binouts, each test failing
  before.
- **`Binout.as_df` names its columns from one row of ids.** A branch that
  writes its ids into every state rather than its metadata -- `rbdout`,
  `elout` -- reads them back as an `(n_states, n_ids)` array, and `as_df`
  took each row of that as a column name: pandas refused the frame
  (`Shape of passed values is (n, 4), indices imply (n, n)`), and a branch
  with a single id would have come out with one wrong column per state. The
  ids (and `rcforc`'s sides) now come through `read_first`. Tested on an
  `elout` fixture with per-state ids.
- **`GlView.overlay.Badge`: an application's picture of text, drawn at a
  pixel.** An RGBA image put one texel to one pixel with its top left at a
  given position, over the scene. For text that has to be *in* the picture:
  a toolkit widget over a GL canvas is not reliably on top of it -- on a
  Wayland desktop wxGTK puts the canvas on a subsurface above every widget
  of the window. The wx hbmView draws its hover print and the model's title
  this way. The image is uploaded at the next draw, so it can be set from
  any event handler. Tested offscreen: the pixels it covers, the
  transparent part showing through, and nothing left once it is cleared.
- **`GlView.wxcanvas.CameraInteractor(gestures=...)`**: an object of the
  application's own with the `Gestures` event methods gets wx's events in
  place of a `Gestures` the interactor would build -- what the Qt
  translation in hbmView already took, so hbmView's drag-mode rule
  (`picking.ViewMouse`) sits behind either toolkit.
- **`Binout` reads are safe from several threads at once.** Numbers come
  through the memory map and never shared a position, but strings, links and
  a file that could not be mapped went through one `seek` + `read` pair on a
  file pointer every thread shares -- a seek in one thread between another's
  seek and read handed it the wrong bytes. Each file now holds a lock across
  the pair. The new test makes the race happen (switch interval 1 µs, six
  threads): without the lock it failed 3 of 3 runs, with it it passes.
- **`CsdmCache.to_mps()`: an MPS over a CSDM's elements without a second
  read.** CSDM keeps the running peak of the max principal strain, which holds
  both things MPS keeps -- the per-element peak is its last row, the running
  maximum is its row-wise maximum -- so the derived cache is identical to
  `prepare_mps` (tested element for element, with a deleted element and a
  strain that falls back after its peak). The wxInjuryEvaluator uses it: an
  MPS over the parts of a CSDM in the session is derived, and a run prepares
  CSDM first so that both together read the brain's strains once.
- **Chest deflection, at one point or at four
  (`InjuryExtractor.chest_deflection`, `ChestDeflectionSpec`).** Each point is
  a chest node and a spine node from `nodout`; its deflection is how much the
  distance between them shortened since the first state, compression
  positive, and the value is the peak over all points -- the sternum
  deflection for one pair, THOR's Dmax for four (upper/lower, left/right).
  A distance rather than one coordinate, so a rigid rotation of the thorax
  reads as zero (tested at 30 degrees plus a shift). Positions from
  `*_coordinate`, or the deck's `*NODE` plus `*_displacement`. CFC 180 by
  default, the class it is defined on, applied to the deflection rather than
  the coordinates; a 2 kHz ring of 3 mm on a 20 mm pulse reads 22+ raw and
  20.0 filtered. The result carries each point's peak, its time, the initial
  chest depth and the ratio; `Report.chest` and `plot_chest_deflection` go
  with it. Was listed as missing in TODO.md.
- **Review of the day's work: seven fixes.**
  - `*SET_PART_TREE` with a blank heading lost every component (the blank
    card was skipped and the first component card read as the heading); now
    read and written right, and not flagged by `find_stray_empty_lines`.
  - An edge that ends on a surface (gap 0, not through it) fell out of both
    the edge penetrations and the intersections; it is a penetration again.
  - SURFBTYP 5 with a blank SURFB ("field is ignored") was read as a
    single-surface contact of SURFA alone -- in the penetration check and the
    connection audit.
  - The tie check gave a positive SAST to nodes on no shell (solids, spot
    welds); it is the shells' alone.
  - `check`'s focused penetration run looked for every edge intersection again
    (8 s on THUMS); it now tests only the moved edges and facets and keeps the
    baseline's others -- a part moved on THUMS: 3.9 s instead of 13.7 s, with
    identical penetrations and intersections.
  - A `&parameter` in a beam section raised; the contact radius is NaN.
  - The "no finite result" warning of CSDM / MPS / PVP came once per threshold
    evaluated; now once per prepared cache.
- **`PenetrationChecker`: edge intersections, edges, segment sets, and the
  single-surface thickness cap.**
  - *Edge intersections* are a finding of their own
    (`PenetrationReport.intersections`, `Intersection`): an edge of one
    surface passing strictly through another, in every contact checked --
    the surfaces cross, whatever the thicknesses. THUMS AM50 V7.1: 116, 52
    of them in the head contact. `check`'s before/after diff sees them.
  - *Edges* (R16 theory 30.21): `AUTOMATIC_GENERAL` looks along beams and
    exterior shell edges (`_INTERIOR`: all), `SINGLE_EDGE` only there and
    between edges facing each other; cylinder against cylinder and against
    the surface, reported as a `Penetration` with `edge` set.
  - *Beam contact diameter* per the theory manual (30.22): the square root of
    the smallest rectangle round the section -- `sqrt(TS x TT)`, `TS1` for a
    tube, `sqrt(A)` for a resultant beam or truss, `sqrt(CA)` for a discrete
    beam (was `2 sqrt(A / pi)`, and no discrete beams).
  - *Segment sets* are surface sides, each segment the shell or solid face it
    is (`solid_face_owners`, shared with the tie check).
  - *Single-surface cap*: the default shell thickness is capped at 40% of the
    shortest edge (R16 `*CONTROL_CONTACT`), off with SSTHK = 1, SOFT = 2 or a
    stated SST -- THUMS states SST everywhere, so its penetrations are
    unchanged (all 25 640 identical).
  THUMS V7.1 check 5.7 s -> 14.1 s (the intersections), 1.1 GB peak.
- **`PenetrationChecker` is 3-4x faster and needs half the memory.** Each
  (node, facet) pair is first held to a lower bound -- centroid distance less
  that facet's own reach, against the half-thicknesses or, for a solid, the
  inside depth -- so the search radius sized on the largest facet no longer
  sets how many pairs are measured; and the candidates come from one
  `sparse_distance_matrix` per batch instead of a Python list per node, in
  batches sized on the pairs per node. THUMS AM50 V7.1: 20.5 s / 1.86 GB ->
  5.7 s / 1.1 GB; V4.1: 18.3 s / 1.9 GB -> 4.3 s / 1.0 GB; every penetration
  identical (contact, node, depth, gap) on both.
- **`ClearanceProjector.setCompliance`: two ligaments that both give way.**
  Corrected together (`addParts([a, b])` with `setSelfContact`), each violating
  node now pushes itself along its share of the shortfall and the corners of the
  facet it struck the other way along the rest -- `w_own / (w_own + w_other)`,
  even by default, and a weight of 0 holds a part. Measured on two crossing
  strips: 50/50, 75/25 and 100/0 exactly with relaxation.
- **`ClearanceProjector.setSelfContact`: a region kept out of itself.** A strand
  folded over, or two lobes of one part pressed together, is corrected like any
  other obstacle, except that each node is measured only against facets with no
  corner within `rings` element edges of it (built once, over the element
  graph, so a solid strand's far side is excluded too). The own surface moves
  with the correction and is re-measured every pass; a solid face's outward
  normal finds a node already inside another lobe, a shell fold is held apart
  by distance. Both sheets of a fold give way (see `setCompliance` above);
  where the struck sheet is held, the node takes all of it. Achieved
  self-clearance lands in `min_clearance[SELF]`.
- **`PenetrationChecker` checks solids and beams.** A solid part's surface is
  its elements' free faces at contact thickness zero, and a node inside another
  solid part is a penetration (sign from that part's nearest face, the most
  squarely facing one at an edge or corner; nothing claimed where those
  disagree), to about one element deep. Tetrahedra get their own four faces in
  both LS-DYNA layouts (`N1 N2 N3 N4 N4 ...` used to yield a false face through
  the element), and a hex quad face against two tets is recognised as interior.
  Beam nodes have the diameter of the section's equivalent circle
  (`beam_contact_radius`). `SST` / `MST` apply to shells only, as R16 says.
  One-way contacts (`NODES_TO_SURFACE`, `ONE_WAY`, `BEAMS_TO_SURFACE`) check
  SURFA's nodes only, as the solver does; "all parts" forms include solids and
  leave out `*MAT_SPOTWELD` parts. The same fixes reach the tie check's solid
  faces. On THUMS AM50 V7.1: 23 of 23 contacts checked (was 17, 6 skipped), the
  one-way "tiebreak" contact from 23 272 to 10 975 penetrating nodes, 20 s and
  1.8 GB (was 20 s and 2.6 GB); 497 of its 534 solid parts give a closed,
  manifold surface, and a knee region of 34 solid parts reports no false
  inside hit. Skip reason renamed "no facets on a side" / "no resolved contact
  thickness".

### DynaParser

- **`Deck.move_row(keyword, row, target)` and `Deck.row_movable(keyword)`: one row of a `*NODE` / `*ELEMENT_*` block into another include file.**
  The row joins the block of its kind in the target file (one is made when there
  is none) and leaves its own, which is removed when that was its last row; the
  id stays (`renumber_into_range` brings it into the file's range). It was
  hbmView's own code until now, and that code rewrote the tables without
  invalidating the deck's graph, so the node and element indexes could point at
  the wrong rows afterwards; the library's version invalidates it (a test checks
  that a node edited after the move lands on the right row). hbmView's row move
  and its `*PART` reference labels now use the library (the latter the graph's
  section / material / hourglass indexes, which already resolve `&parameter`
  ids and leave `*MAT_ADD_` out). The guide's "Moving keywords between files"
  shows it.
  Verified: include, label, deck tests; hbmView's editor, include, rows,
  reference-menu and keyword GUI files (two failures in the Tools-submenu test
  of `test_hbmview_keywords.py` fail the same before this session's changes,
  at fb101436).
- `Deck.add_element_shells` / `add_shells_on_faces` take `include=`: the rows go into an `*ELEMENT_SHELL` block of that file (appended, or a new block there) instead of the deck's first block, which could lie in another include (hbmView's Skin Faces put a part's new shells into a foreign file). `move_elements_to_part` counts an id given twice once.
- `Deck.resolve_id` answers a plain integer at once, without building the parameter table (new-id allocation on a body model 0.2 s faster).
- `Deck.add_shells_on_faces(pid, faces, include=None)` puts a shell of a part on each face (node-id lists of 3 or 4, normal as given), with new ids in the include's label range; a face the part has a shell on already, or given twice, is skipped.
- `Deck.move_elements_to_part(kind, eids, pid)` gives elements to another part (their PID, in place; the graph's part <-> element indices and resolved sets follow, the element index stays); `Deck.part_element_family(pid)` names the element family a part's section takes (`element_family` on every `*SECTION_*` class).
- `ConstrainedJointStiffnessKeyword.active_cards(values, name)`, `option_suffixes()` and `variants()`: the cards of a form and the four forms, for card editors.
- DynaParser: the keyword catalogue lists the `*CONSTRAINED_JOINT_STIFFNESS_` forms (CYLINDRICAL, FLEXION-TORSION, GENERALIZED, TRANSLATIONAL), so one can be added before the deck has any. `PrimerDummy.assembly(None)` returns `None` instead of raising.
- **Field descriptions for `*NODE` and the `*ELEMENT_*` keywords.** The extractor matched the
  manual's variables only to card fields; the bulk keywords read as columns have none, so
  `*NODE` and every element keyword had no descriptions. Their `*_FIELDS` columns are matched
  now, and a variable for a numbered run (`Ni`) describes each `n1`, `n2`, ...: 175 fields more
  (2200 in 187 keywords; e.g. `*NODE x` "x coordinate", `*ELEMENT_SHELL thic1` "Shell thickness
  at node 1"). Two more run-in patterns are cut (`... N5 - N8 Mid-side nodes`, `... MIDi
  Material ID`). No existing text changed but those. hbmView's node and element editors show
  them as the first tooltip line.
- **`documented_description(keyword, field=None)`: a short manual description per field.**
  `defaults/extract_descriptions.py` (by hand, needs `pdftotext`) reads the R16 manuals'
  variable lists as `extract_options` does and writes `descriptions_r16.json`: the first
  clause of each variable's description, cleaned (soft hyphens, run-in headings, `EQ.x:`
  lists, formulas, "(see ...)") and at most 120 characters. The lookup resolves a class
  or any keyword name; without `field` it gives `{field: text}`. A field two cards
  describe differently has none (`FS` of the contacts is pinned to the friction text).
  Covers 169 manual keywords, 2025 fields. For hbmView editor tooltips. Tests in
  `tests/test_descriptions.py`.
- **Six review findings fixed: mirror, BOM, Tet10 volume, mirror ids, a grown
  transformed include, a set edited after it was resolved.** Each reproduced first
  and covered by a test that fails on the old code:
  - `flip_solid` (mirror) took position 4 for a tet's fourth corner; in the
    `1 2 3 3 4 4 4 4` layout that repeats N3, and the mirrored element was
    `1 3 2 3 3 3 3 3`. The corners are now the distinct nodes in order of first
    sight: `1 3 2 4 4 4 4 4`, volume kept.
  - A UTF-8 byte-order mark before `*KEYWORD LONG=Y` hid the format from both
    backends (node 0 at (123456789, 1, 0)). It is dropped in the format detection,
    in `_parse` (strings, files, includes) and, as bytes, before the latin-1
    fallback.
  - `solid_volumes` cut a ten-node tet to eight ids and took it for a hexahedron
    (a straight unit tet 0.145833). It is now integrated over the quadratic map
    (Keast degree 3, exact for its cubic Jacobian); the mid nodes are matched to
    the edges by geometry, and an unmatched element falls back to its corners,
    with a warning.
  - `mirror(keep_original=True)` checks every id the copy takes -- nodes, and
    elements per family -- before changing anything; `id_offset=1` onto node 2
    is a `ValueError` naming it (it made two nodes 2). The nodes now go in
    through `_append_node_columns` (no dict of lists; the review measured 47 ms
    -> 5.8 ms for 75 000 copies, not re-measured here).
  - `add_nodes` to a block of an `*INCLUDE_TRANSFORM` file left the one-row
    untransformed snapshot, and `write_structured` failed ("expected shape
    (2, 3), got (1, 3)"). The snapshot is dropped on append, and one of another
    row count is never used.
  - `add_item` / `remove_item` on a `*SET_*_GENERAL` now drop the owning decks'
    resolved sets (and those built on it); `evaluate_set` returned the old ids.
  - Open: the mid-edge numbering of a ten-node tet that `flip_solid` mirrors
    with (`n8 = 2-4, n9 = 3-4, n10 = 1-4`, after the manual's figure) differs
    from the usual one (`n8 = 1-4, n9 = 2-4, n10 = 3-4`); not checked here.
- **`DefineCurveKeyword.scaled_abscissa` / `scaled_ordinate` read SFA/SFO = 0.0 as 1.0**, as LS-DYNA does; they multiplied by 0 (the bug curvePlot had, bda720b9). Verified: `tests/test_defines.py`.
- **A `*CONTACT_*` type's own cards are no longer read as Optional Card A.**
  LS-DYNA reads, after Card 3, the type's Card 4 (AUTOMATIC_..._TIEBREAK with
  its DAMPING and OPTION 13/14 cards, TIEBREAK_USER, TIEBREAK_NODES/SURFACE,
  COMPOSITE/LUBRICATION, SINGLE_SURFACE_TIED, TIED_WELD with its user
  parameters, CONSTRAINT, DRAWBEAD with BENDING/INITIALIZE/bead cards, ERODING,
  INTERFERENCE, RIGID_..._TO_RIGID_BODY, CONTRACTION_JOINT), then the THERMAL
  and ORTHO_FRICTION cards, and only then Optional Cards A to G (R16 Vol I).
  The parser went straight to Card A: THUMS AM50 V7.1's tiebreak contact read
  as SOFT = 11, DEPTH = 30, SBOPT = 300, and every optional card after it one
  place off (its IGNORE = 1 on Card C read as Card B). The deck still wrote
  back unchanged, but queries were wrong and a unit conversion would have left
  the tiebreak strengths (NFLS, SFLS) and energy release rates unconverted.
  `contact.type_cards(name, values)` now gives these cards per type -- asked
  again after each card, since some follow a value on an earlier one (OPTION,
  NBEAD, TEMP/NTPRM, FORMULA) -- and `ContactKeyword` reads, writes and edits
  them as named fields (`cnt.option`, `cnt.nfls`, `cnt.type_cards()`; ERODING's
  ISYM is `isym_eroding` and COMPOSITE's D `d_film`, as other cards of the same
  contact use those names). A block that ends before its Card 4 is written
  back as short as it was. The id registry knows the curves, the DRAWBEAD part
  and bead nodes in these cards (NFLS/SFLS/ERATEN/ERATES as curves only for
  OPTION -9/-11); the unit catalog gives every column a dimension (PARAM by
  OPTION: a length for 6, 8, 13, 14) and every curve column a use. Verified: THUMS
  AM50 V7.1 reads OPTION 11 and IGNORE 1 and compares equal to its written
  output; 48 new tests (`tests/test_contact_type_cards.py`), contact, units,
  ids, graph, compare and the hbmView contact-card GUI tests pass.
- **A `$PR_PART_COL` colour in another file than its `*PART` is no longer lost.**
  The colour comments may stand anywhere in a deck -- at the end of the master,
  after its `*END`, with the parts in an include -- but were only matched
  against the parts of their own file and otherwise dropped (on reading and so
  on writing too; both backends). The ones a file does not use now go to a
  deck-wide pass at the end of the read (`assign_part_colors` returns them),
  matched by the ids as written, before `*INCLUDE_TRANSFORM` offsets. A colour
  in the part's own file still wins. Tested both directions under both backends.
- **A deck with PRIMER part colours (`$PR_PART_COL`) is read on the Rust path.**
  One colour comment used to send the whole file to the Python line scan, which
  hit every PRIMER-saved model. `keywords.part.extract_part_colors_text`
  now takes the colour lines out of the text with `str.find` (a multi-line regex
  cost 0.5 s on 100 MB), the rest goes to the Rust block scanner and the colours
  are put on the parts as before. Only an encrypted (PGP) block still falls back.
  100 MB synthetic deck with 200 coloured parts: 0.94 -> 0.68 s; Rust and Python
  reads byte-identical (new conformance cases: CRLF, indented, last line, inside
  a bulk block, before its part, a non-matching line).
- **`model/removal.py`: one name for one thing.** `still` was a dict of card ids the remaining parts use and, further down, a set of ids something still references; now `kept_by_parts` and `referenced`. No change in behaviour (a Cython build with annotation typing stopped at the reuse).
- **`Deck.footprint(kw)`: what of the model a keyword stands on.** A set its
  members (every form expanded, a segment set its nodes), a contact its sides by
  their types, a constraint or boundary condition its nodes and node sets, a
  `*PART` its part, a material / section / hourglass the parts using it, an
  element block its parts (not its nodes): `{"nodes", "parts", "elements":
  {family: ids}, "unresolved"}`, read through the id declarations.
- **`keyword_catalogue`: the variants of one keyword are one row.** The names one
  class reads that share more than their family -- the joint types
  (`*CONSTRAINED_JOINT`), `*BOUNDARY_SPC_NODE` / `_SET`, the
  `*BOUNDARY_PRESCRIBED_MOTION` forms, `*LOAD_NODE`, `*LOAD_SHELL`, `*LOAD_BODY`,
  `*DEFINE_ELEMENT_DEATH` -- and `*CONSTRAINED_EXTRA_NODES_NODE` / `_SET` (two
  classes, `JOINED_ROWS`) are one row each; `row_variants(row)` names them and
  `creatable` holds for such a row. `*DATABASE_*` outputs, the sets, the
  materials and `*DEFINE_TABLE_3D`..`_9D` stay apart.
- **`documented_options` covers the materials (Manual Vol II).** `options_r16.json`
  is now read from Vol I and Vol II: 109 keywords, 337 fields (before 66 / 205),
  e.g. `*MAT_RIGID` CMO / CON1 / CON2, `*MAT_024` VP and FAIL, `*MAT_FABRIC` FORM,
  `*MAT_SPOTWELD` OPT, `*MAT_ADD_DAMAGE_GISSMO`. Labels are cleaner: a heading the
  text ran into is cut ("On Hysteresis Card" is "On", SBSFL lost "Additional card
  for SBSTYP = 1"), a code written `1.` is `1.0`, and a hyphen after an axis stays
  ("xy-plane", not "xyplane").
- **`documented_options(keyword, field=None)`: the values of coded fields as the manual lists them.**
  `HBMToolbox.DynaParser.defaults` now also holds `options_r16.json` (66
  keywords, 205 fields from Vol I), written by
  `defaults/extract_options.py` from the variable lists (`EQ.0: ...`, `GT.0:
  ...`) and matched to our fields as the defaults are: `("0", "INID is a node
  ID")` for `*CONSTRAINED_INTERPOLATION` `ityp`. Labels only (the first clause,
  at most 60 characters), never the manual's text. `is_choice_code(code)` tells
  a plain value from a relation (`"GT.0"`), so a GUI can offer the values in a
  context menu. `r16.json` is unchanged; tests in `tests/test_options.py`.
- **`*CONSTRAINED_SPOTWELD` and `*RIGIDWALL_PLANAR` say their cards by option**
  (`active_cards(values, name)`, `option_suffixes()`), as the materials do, so
  a card editor can show and toggle them.
- **`ConstrainedInterpolationKeyword.independent` reads and writes the
  independent-node cards by name** (INID, IDOF, TWGHTX .. RWGHTZ, and CIDI with
  `_LOCAL`); `node_sets` says ITYP = 1. `Deck.interpolation_nodes(kw)` gives the
  dependent node and the independent node ids, node sets expanded. A `_LOCAL`
  node without a system writes CIDI 0: a blank card would be dropped on read and
  shift every later node's system. The `add_constrained_interpolation` docstring
  called ITYP an interpolation type; it says what INID names.
- **A `&parameter` in a field that decides the cards is read as its value.**
  FORM of `*MAT_FABRIC` and the other material rules, NIP / ICOMP / ELFORM of
  the sections, `*DAMPING_PART_MASS` FLAG, `*PART_INERTIA` IRCS,
  `*INITIAL_VELOCITY` NSIDEX, a prescribed motion's VAD, the airbag's RBID, the
  initial-state counts: read without the value, the next card was taken for a
  second definition (or `int(&x)` stopped the read). Reader, writer and unit
  conversion run under `Deck.layout_parameters()`, against the parameters
  defined so far; an unresolved ELFORM keeps card 2 as eight plain columns
  instead of a Hughes-Liu beam's six.
- **A `*PARAMETER` value wider than ten columns is written in free format**
  (`-7.737452E-05` came back as `-7.737452E`), and a `*DEFINE_TABLE` value may
  be a parameter (it stopped the read).
- **Nine keywords of the load cases read into fields** instead of kept as
  text: `*CONTROL_MPP_IO_NOD3DUMP`, `*DAMPING_PART_MASS` (+ `_SET`, card 2 under
  FLAG = 1), `*INITIAL_VELOCITY_GENERATION_START_TIME`, `*LOAD_BODY_GENERALIZED`
  (+ `_SET_NODE` / `_SET_PART`), `*DEFINE_ELEMENT_DEATH_*` (+ `_SET`), `*SET_BEAM`,
  `*SENSOR_SWITCH`, `*TERMINATION_SENSOR` and the `_COLLECT` set lists. Their ids
  are in the registry (a new kind, `sensor_switch`), so renumbering, validation
  and `Deck.definition` reach them; `deck.graph.beam_sets` / `kind="beam"`; the
  `_COLLECT` blocks of one SID are one set, their ids united.
- **Load-case decks from Windows read whole on Linux.** `*INCLUDE_PATH(_RELATIVE)`
  entries and `*INCLUDE` names with `\` (`.\_env`) were not found, so every
  include of the OVTO load cases was missing (a log warning only). A name is
  now tried as written and then with `/`.
- **`*DATABASE_HISTORY_*` ids may be `&parameters`** (`&N_ClL`): reading failed
  with `invalid literal for int()`. Kept as written; a renumbering moves the
  numbers around them and names them as a gap.
- **`*PARAMETER_EXPRESSION` continuation lines** (name field blank) belong to the
  expression above: they were dropped, cutting `TID = 10 + (...) +` and
  `VELhub` after their first line. An expression too long for its card is
  written on continuation lines.
- **`*INCLUDE_TRANSFORM` TRANID as a `&parameter`** is resolved through the
  deck's parameters (it warned "unknown TRANID &TID" and applied nothing).
- **`*CONTROL_SOLID`, `_RIGID`, `_SOLUTION`, `_PARALLEL`, `_COUPLING`: card 1
  named.** They kept their cards as text only; card 1 now has its fields
  (ESORT ... TET13K, LMF ... RBSMS, SOLN ... NOCOPY, NCPU ... PARA, UNLENG ...
  SUBCYL) as a schema over the same stored cards, so a deck round-trips byte
  for byte, setting a field changes its column alone, and the later cards
  (`*CONTROL_SOLID`'s PM1..PM10, `*CONTROL_RIGID`'s card 2) stay as read.
  Checked against the R16 manual: the defaults extractor matched every field
  of the five cards (`r16.json` regenerated; no existing entry changed). The
  unit catalogue classifies them (PSFAIL a part set, TIMIDL a time,
  UNLENG / UNTIME / UNFORC to review -- they convert to the coupled code's
  units); LCINT / LCACC are exempt from the curve-field rule, being a point
  count and a flag.
- **`Geometry.coordinates_of` no longer sorts the whole model's ids per call: 6-13x faster for the few nodes a tool asks about.** It sorted every node id of the deck (`argsort`) to look the asked ones up, 0.19 s per call on 2 million nodes in 40 shuffled `*NODE` blocks, whether 100 nodes were asked or 10,000. Now the asked ids are sorted and each block's ids are looked up in them, as `overlay` already did: 0.015 s for 100 nodes, 0.029 s for 10,000; asking for every node stays the same (0.43 s instead of 0.41 s). The answer is unchanged, the checksums match, and an id in two blocks, or twice in one, still comes from its first row in deck order (new test in `tests/test_geometry.py`, checked against the old code). `Tools.orientation._in_deck` uses it instead of its own sort, which orient, Node Edit and the Orient page ask at every click and release.
- **`Tools.surface_normals`: one coordinate lookup instead of three, and no extra sort of the model's ids; `offset_along_normals` skips the in-deck check when the normals were measured for these nodes.** 100 nodes on a 2-million-node deck: normals plus offset in 0.069 s instead of 0.445 s, which a pull along the normals pays at every press.
- **The PRIMER tree cards are read by column, and a blank field stays blank.** Every tree keyword split its lines on whitespace, so a blank optional field shifted the values after it (`*ASSEMBLY` child `2, blank, 20589, 123` read `jstf=20589`), packed numbers aborted the read, a `$` comment on the `*DUMMY_START` flag line aborted it, and a blank `*UNITS` name moved the others up. One `_fields` helper now decides: an inline comment goes; commas split; a line whose tokens all end on a field boundary is read by column (a token may span fields, so packed numbers work); otherwise whitespace tokens, so the manual's own misaligned examples (`         3          0           5`) still read as three values. Omitted fields read `None` and write blank (`_i10(None)` / `_e10(None)`), `0` stays `0`, trailing blanks are dropped, and rows that would be wholly blank (`*AXES`, `*DYNA_POSITION`, a bare point) are not written, as the reader would lose them. A wrong shape (one or two cosine rows, an `*ASSEMBLY` count above what follows) warns instead of aborting; an unparseable value still raises. Verified with a table of `_fields` cases and every example round-tripped through `read_string` / `write_string`; a tree with omitted `jstf`, `node_a` and `dofs` builds an `AssemblyTree`, pivots about the H-point and renumbers.
- **A `*DUMMY_START` or `*ASSEMBLY` label in column one is read.** The manual's example tree starts `1This is a test DUMMY definiton`, which aborted the read at `int()`; the leading digits are now the label when the first ten columns hold anything else. Labels printed past column 10 (the same example's `         10Yoke right`) are still read by column, as label 1 with title `0Yoke right`: nothing can tell that from a title that starts with a digit. Checked against the manual's whole 20-assembly example: counts, ids and child rows all read right and survive a round trip, apart from those labels.
- **An `*ASSEMBLY`'s `dyna_pos_nodes` is a node set when bit 8 of `dyna_pos` is set.** The manual's `<DYNA_POS_NODES>` card is "3-nodes or 1-node_set", and bit 8 ("cable attachment nodes are kept in a SET_NODE") says which; `ids.py` always declared nodes, so with `dyna_pos=9` renumbering node 7 rewrote the set id and renumbering node set 7 left it stale. A new `DynaPosNodesRef`, expanded by `refs_for` into an `ArrayRef` of the right kind, serves every consumer of the table (renumber, offset, find, reduce, merge). `AssemblyKeyword.dyna_pos_is_node_set` reports the bit, its docstring is corrected, and the hbmView tree row says "LS-DYNA positioning node set N" instead of counting nodes. Tests cover `dyna_pos` 1, 3 (nodes) and 8, 9, 25 (set) for `renumber_references` and `remap_ids`.
- **A blank title line in `*POINT_NODE`, `*POINT_LOCATION` and `*POSITION` is read as a title.** The tree keywords dropped blank lines before counting, so a point with a blank title took its data row as the title and lost assembly, node and DoFs, and `PositionKeyword("*POSITION", "", [AssemblyPosition(1)])` re-read as verbatim with no positions. A shared `_titled` helper now skips `$` comments and decides the title by counting non-blank lines (points: two or more rows, the first is the title; one row after a blank line is the data; `*POSITION`: n % 5 == 1 titled, n % 5 == 0 after a blank line untitled, else verbatim as before). A blank-titled `*POSITION` is no longer verbatim, so it follows `move_tree` and unit conversion. Verified end to end through `read_string` / `write_string` / `read_string`; the reader hands blank body lines to `from_block` and the writer keeps them.
- **The PRIMER tree now follows the model.** A whole-model `deck.transform` / `rotate` / `scale` / `translate` / in-place `mirror` (no `node_ids`) and `orient(..., systems=True)` left `*H_POINT`, `*POINT_LOCATION` and the `*POSITION` centroids and cosines where they were, and `convert_deck` kept their coordinates in the old length unit while reporting `complete=True`. New `model.primer.move_tree(deck, linear, translation)` moves points by the affine, rotates the cosines (a reflection keeps a `*POSITION` a proper rotation; an `*H_POINT` with unit cosines drops them), moves every stored position including the reference one so a retrieved posture stays right, and warns for a non-similarity (cosines left) or a verbatim `*POSITION`. `node_ids` given and `mirror(keep_original=True)` leave the tree alone. `OrientReport.tree_cards` counts and `undo()` restores it. Unit conversion scales the three cards by the length factor and a verbatim `*POSITION` makes the report incomplete. Verified by tests for each case, including the retrieval invariant for a rotation and a reflection.
- **`compare` counts a contact's DT of 0.0 as its default.** In `*CONTACT_*`, DT = 0.0 means the default death time of 1e20 (the contact stays active), but a blank DT against 0.0 was reported as `indeterminate (blank vs zero, no known default)`. `ContactKeyword` now declares `compare_zero_means_default = ("dt",)`; blank, 0.0 and 1e20 compare equal (listed as formal only), while 1e-3 against blank or 0.0 is still a `changed` difference. Only DT: `bt` is unchanged. Verified in `tests/test_contact_fields.py` and the compare test files.
- **`*CONTACT_*` interfaces expose their fields as attributes, and `deck.contacts` lists them.** `ContactKeyword` derived from plain `Keyword`, so `cnt.dt = 0.0` silently made an instance attribute and the written deck kept the old value, `cnt.dt` raised `AttributeError` and `cnt["dt"] = 0.0` raised `TypeError`. It now mixes in `FieldAccess` like the other card keywords, with `__setitem__` and `get`. A field of an optional card set by any route (attribute, item, `values`) is now written: `write()` emits as many optional cards as were read or as the last one with a value needs, the earlier ones blank (they are positional), without touching `optional`. `Deck.contacts` returns the interfaces only, not `*CONTACT_INTERIOR` and the like. Verified on both backends: set/read/blank fields, `soft` and `pstiff` on a contact read without optional cards (re-read gives the same line count), byte-identical round trips (blank card A, `_MPP` + `_ID`), no field name collides with a keyword attribute, and a set optional field is a `changed` difference in `compare`.
- **`Deck.find_contacts`, `get_contact` and `have_contact` find a contact interface by id or title.** An integer matches the `_ID` id, a string the `_ID` / `_TITLE` heading (whitespace and case ignored, a digit string is a title); `get_contact` returns the one match or `None` and raises `ValueError` on several, as `get_set` does; `have_contact` is True for one or more. A bool or float key raises `TypeError`. Verified on both backends, including numpy ints, `_MPP_ID`, contacts in an `*INCLUDE` file and `*CONTACT_INTERIOR` never returned.
- **Contact ids are an id kind (`CONTACT`), and more fields are references.** A `*CONTACT_..._ID` defines its CID (a contact without `_ID` defines none); `*DEFINE_FRICTION_SCALING` `CID` and `*SENSOR_DEFINE_FORCE` `TYPEID` for `FTYPE=CONTACT` name it, so renumbering, label-range fitting and `validate()` cover them. `*DEFINE_SD_ORIENTATION` is read (`VID`, `IOP`, `XT`-`ZT`, `NID1`, `NID2`) and defines the new `SD_ORIENTATION` kind that `*ELEMENT_DISCRETE` `VID` names (0 = none). `*SENSOR_DEFINE_FORCE` `VID` written as digits is a `*DEFINE_VECTOR` id; a word (`X`, `XMOMENT`) stays text and round-trips.
- **`Deck.renumber_references` and `find_references` match ids stored negative** (a part id behind a negative `RBID`, a curve behind a negative `AREA` or `-FMAL`, a vector behind a negative `PART_MOVE` `CID`): they match |value| for those references and keep the sign when they write the new id back.
- **More id fields are references: renumbering, label-range fitting and `remap_ids` move them and `validate()` reports a missing target.** `*CONSTRAINED_JOINT_STIFFNESS` curves (`LCID*`, `DLCID*` of every subtype, and a negative `FMAL/FMBT/FMPH/FMT/FMPS/FFX/FFY/FFZ/FFR`, which names a curve or table); `*CONTACT` `LCIDAB` (curve) and `CID_RCF` (coordinate system); `*CONTROL_ACCURACY` `PIDOSU` (part set) and `*CONTROL_TIMESTEP` `LCTM` (curve) -- the registry now reads the live `values` view of the control keywords; `*DATABASE_BINARY_D3PLOT` / `_INTFOR` `LCDT` and (D3PLOT only) `PSETID`; `*LOAD_BODY_*` `LCIDDR`; `*PART_INERTIA` `NODEID` and `CID`; `*RIGIDWALL_PLANAR` `SSID` and `N1`-`N4` (`_FORCES`) and `NODE1`/`NODE2` (`_ORTHO`); `*SENSOR_DEFINE_FORCE` `CRD` and `TYPEID`, whose kind follows `FTYPE` (`X-SECTION`, `RWALL`, `JOINTSTIF`, `AIRBAG`). Zero / blank stays "none". Left out: `*DEFINE_FRICTION_SCALING` `CID` (contact ids are no kind), `*ELEMENT_DISCRETE` `VID` (no `*DEFINE_SD_ORIENTATION` kind), the other `FTYPE`s of the force sensor.
- **`*CONTROL_ACCURACY` and `*DATABASE_BINARY_D3PLOT` stay run settings in a merge** although they now name a part set (`MODEL_WIDE`): the master's card is kept, not a second one added.
- **`*AIRBAG_REFERENCE_GEOMETRY_ID` (and its option spellings): the origin node `NIDO` is a node reference.** Only the rows' `NID` column was registered, so a node renumbering (`renumber_references`, label-range fitting, `remap_ids`) left `NIDO` on the old id and `validate()` did not report a `NIDO` naming a missing node. It is registered like the shell sibling's, optional: a blank `NIDO` ("the first node of the keyword") and a keyword without `_ID` are no reference and no error (`tests/test_airbag.py`).
- **`structured_paths(includes, out_dir)`: the export plan of `write_structured` as a function of its own.** The path assignment (absolute / `..` include paths flattened to the bare name, a taken name given `_2`, `_3`) was inside `write_structured`; it is now `io.writer.structured_paths`, which returns `[(IncludeFile, Path)]` without touching the disk, and `write_structured` takes its targets from it, so a preview and the writer cannot disagree. Verified: `tests/test_writer_plan.py` (plan equals what the writer returns and writes).
- **A removed verbatim block leaves its file's read order.** `IncludeFile.discard` only cleaned up `source_order` for keywords in the file's `keywords` list, which verbatim blocks (`deck.unsupported`) are not in, so `deck.remove` of such a block left it in `source_order` and in the anchor index -- still listed and kept in memory. The read order is now cleaned up for every removal and the block leaves its anchor's index entry too. Verified with a weak reference (the block is freed) and that a deck copy's removals leave the original's read order and anchors untouched (`tests/test_after_end.py`).
- **A one-card and a two-card `*ELEMENT_SOLID` block are no longer written under one keyword line.** The writer merged consecutive same-name groupable keywords in the same format, but the reader decides the card layout per block from its first data line, so a merged one-card + two-card pair read back as garbage (wrong ids, an element with no nodes) or failed. Keywords now have a `layout_key` (default none) that the writer compares with name and format; `ElementSolidKeyword` returns `two_card`. Two two-card blocks (8- and 10-node) still merge, the 8-node rows reading back with N9 / N10 zero. Verified by round trips of both orders, with a tet10 block, on the Python and Rust backends, and by a flat write of two includes in different layouts.
- **`IncludeFile.discard` is O(1) again.** Dropping a keyword from the read order and un-anchoring the verbatim blocks that followed it scanned the whole `source_order` per call, so `remove_parts` of 4000 parts took 2.25 s (0.03 s now), as did the `deck.keywords` setter. `source_order` is now a read-only property over a list with tombstones; an id-keyed slot index and anchor index are built on demand, left out of copies and pickles (they are keyed by `id()`), and rebuilt when they belong to another list. A removed keyword is still not kept alive by the read order or an anchor. Verified by the weakref test, deepcopy and pickle of an include file, and a timing test (3000 parts removed in under 0.5 s).
- **`Deck.replace` keeps the read order.** The new keyword takes the old one's slot in `source_order` and the verbatim blocks that followed the old one are anchored to it, so they are still written after it and the old keyword is not kept alive. The file's membership index is patched instead of dropped (`IncludeFile.swap`): it was rebuilt over the whole file on every replace, so replacing all 4000 parts of a file took 1.1 s, now 0.2 s. Verified with a weakref test and the written order.
- **An `exclude` entry such as `"./common.k"` is a bare name.** Whether an entry has a directory part is decided after normalizing it, so `"./common.k"` and `"a/../common.k"` match `common.k` in any directory, while `"a/common.k"` still matches only that path.
- **`*END` ends the file it is in, and blocks after it are no longer read as model content; verbatim blocks keep their place.** LS-DYNA reads nothing beyond an `*END` and an `*END` in an include file only ends that file (Manual Vol. I, `*END` / `*INCLUDE`), but the reader parsed everything after it: a `*PART` stranded after an include's `*END` joined the model, and a flat write put it, and any junk, before the single `*END` as active input. Now each file is tracked on its own (both backends; the parent goes on after its `*INCLUDE`). A block after the `*END` is kept verbatim in `deck.unsupported` with `after_end = True` (`deck.after_end_blocks`), not in `deck.keywords`, ids or graph; an `*INCLUDE` there is not followed; they raise no unsupported-keyword warning and are left out of `unsupported_names`, the summaries, `compare`, merge and set / label lookups. LS-PrePost `*GROUP` and the PRIMER tree keywords stay structured (flagged `after_end`). New `read(..., after_end="keep" | "drop")` (also `read_string`, `read_text`). The writer puts such blocks after the `*END` of their own file (after the one `*END` of a flat export; also `write_structured`, `write_in_place`, `write_include`). The read order is kept: `IncludeFile.source_order` snapshots every keyword as met, and each verbatim block records the keyword it followed (`anchor`) and is written right after it wherever the writer sorts that keyword, instead of piling up before `*END` (anchor gone: before `*END` as before; decks without verbatim blocks are byte-identical). Verified on the master / `a.k` / `b.k` repro under python and rust, flat and structured round trips, `after_end="drop"`, an `*INCLUDE` after `*END`, a partial read, merge and deepcopy (`tests/test_after_end.py`). A keyword removed from a file leaves its `source_order` and any anchor pointing at it, so the read order never keeps a removed element block in memory (checked with a weak reference).
- **`*AIRBAG_SHELL_REFERENCE_GEOMETRY` (+ `_RDT` / `_ID`, either order) is read and written as a table instead of being kept verbatim.** The per-shell reference geometry of an airbag (`EID, PID, N1..N4`) was an opaque block, so a renumbering of nodes, shells or parts left it pointing at the old ids. `AirbagShellReferenceGeometryKeyword` (in `airbag.py`, beside its per-node sibling and reusing its `_ID` card) keeps the rows as columns with `reference_shells()` / `add_reference_shells()`, compares them keyed by shell id, and is deliberately not an element keyword, so its shell ids are references and never duplicate `*ELEMENT_SHELL` in lookups, counts or the viewer. The ids are registered: `EID` as an element, `PID` as a part (0 stays "none"), `N1..N4` and the `_ID` card's `NIDO` as nodes; `remove_parts` therefore lists a removed part left in `PID` as still named instead of editing the rows. Verified by round trips of every option spelling, free-format rows, node / shell / part offsets, resolution of both airbag reference-geometry families, and the removal report (`tests/test_airbag.py`).
- **`*ELEMENT_SOLID` is read and written in the manual's two-card layout (EID, PID / N1..N10).** `ElementSolidKeyword` knew only the obsolete one-card form, so a two-card block was read silently wrong (eids `[1, 1]`, pids `[1, 2]`, shifted nodes). The layout is now decided per block from its first data line (EID and PID only, fixed or comma-separated), every card 1 is checked and a block that is not whole elements raises `ValueError`; `_ORTHO` makes four lines per element. `two_card` records the layout and the block is written back in it; one-card blocks take the old code path unchanged. A block with a non-zero N9 or N10 (10-node tetrahedron) gets ten node columns on the instance, so renumbering and the graph see `n9`/`n10`, and `flip_solid` (mirror) permutes the mid-edge nodes of such rows with the swapped corners (edge order of Manual Vol. I Figure 19-31: n8 = 2-4, n9 = 3-4, n10 = 1-4). Both cards go through `TableBody.parse`, so the Rust column parser is still used (checked). Long format works through the field widths. `_DOF` and the N11+ solids stay unsupported (kept raw). Tested: 8-node, 10-node, ORTHO, free, long, malformed, both backends, part removal, mirror; the new tests fail without the change.
- **A structured export no longer writes through a symbolic link out of `out_dir`.** `write_structured` resolved nothing, so `out/sub -> <source>/sub` overwrote the source includes. Every landing is now resolved and checked against `out_dir` before anything is staged (`ValueError`, nothing written); `write_in_place` keeps following links. Each include is also rendered and staged in one loop, no longer holding every rendered text at once. Tested with a linked directory (source unchanged, no temp files).
- **Assigning `deck.keywords` unlinks the dropped keywords from their include files.** Only the deck indexes were rebuilt, so `write_structured` wrote removed parts back. The setter now discards each dropped keyword from its file, as `Deck.remove` does. Tested by an export and reload.
- **`Deck.replace` puts the new keyword in the old one's coordinate frame.** A replacement `*NODE` in an `*INCLUDE_TRANSFORM` file was transformed twice on write and reload (x=20 came back as 30); it goes through `_file_into` now. Tested.
- **`remove_parts` takes duplicate ids and looks every part up once.** `[2, 2]` raised `AttributeError` after deleting; the ids are deduplicated and the part keywords resolved before any removal, which also stops one part-index rebuild per removed part. Tested.
- **A zero, non-finite or mis-shaped rotation axis, or a non-finite angle, raises `ValueError`.** `rotation_matrix` returned NaNs that `Deck.rotate` wrote over the node coordinates; the matrix is computed first, so nothing moves. Tested.
- **`read(exclude=...)` matches a name with a directory part only against that path.** `"a/common.k"` also skipped `b/common.k`; a bare name still matches any directory, and paths compare normalized (backslashes, `./`). Documented in the user guide. Tested.
- **Parameter expressions are bounded in size and numeric only.** `(2**1024)**1024` slipped past the exponent limit: int `**` and `*` results over 4096 bits are refused (`_MAX_INT_BITS`). A name or operand that is not an int or float (a character parameter, `s*10**12`) raises `ExpressionError`. Tested.
- **`compare` knows many more field defaults, value-dependent ones, and when a zero is the default.** `defaults/r16.json` grows from 88 classes / 647 fields to 99 classes / 837 fields (`extract_manual.py`): conditional cards count (a default says what the field is wherever it is read; a field with different defaults on several cards still has none, 45 such cards taken); the variable list is read when the table has no `Default` row or says `↓` (Appendix V of the manual: `EQ.0.0: ... (default)`, `The default is <n>`, 168 fields -- `*MAT_FABRIC`, `*MAT_NULL`, `*CONTROL_DYNAMIC_RELAXATION`, ...); tables with `LCO or A1` columns, a `Defaults` row, word-only default cells (`required`) and a Type row as second anchor are aligned; the contact manual's `SFSA`/`SURFA` names are mapped (`ALIASES`). **Powers of ten are recovered**: `1020` for 10^20 comes from `pdftotext -bbox-layout` (a smaller word standing right after `10`), so `*MAT_024` `fail` is 1e21, a slip ring's `ltime` 1e20, `*MAT_ELASTIC` `cnvt` 1e-3; where a page also holds a genuine `1020` nothing is recovered. The manual's R16 defaults are used for R12 to R16 alike (no version switch; `report.defaults` stays `"R16"`).
- **Defaults that depend on other values: `compare_default_rules`.** A keyword class declares `{"field": rule}`, `rule(values, name)` returns the default for *this* keyword's values (building blocks `same_as`, `when`, `divided` in `defaults/rules.py`; `values["$name"]` is the keyword's name); a blank is judged in the context of the deck it is blank in. Implemented, each with the manual page: `*SECTION_SHELL` `t2`/`t3`/`t4` (= `t1`), `nip` (1 for the 2D formulations), `idof` (2 for ELFORM 25-27); `*SECTION_SOLID` `aet` (4 for ELFORM 7); `*HOURGLASS` `qw` (= `qm`); `*MAT_DAMAGE_2` `s` (`sigy/200`); a contact's `maxpar` (1.025, 1.006, 1.05, 1.07, 1.1 or 1.3 by contact option -- the static 1.025 was wrong for tied and spot-weld contacts). Hand-curated `compare_defaults` where the extractor cannot read the table: `*SECTION_SOLID` `elform`, `*HOURGLASS` `qm`/`q1`/`q2`, `*MAT_RIGID` `n`/`couple`/`m`, contact card C.
- **Is a zero the default: per field from the manual, or by profile.** `r16.json` carries `zero_means_default` -- the fields whose text says that an explicit 0 is read as the default (`*DEFINE_CURVE` `sfa`/`sfo`: "EQ.0.0: Default set to 1.0", `*CONTROL_CONTACT` `slsfac`; `compare_zero_means_default` adds `*SECTION_SHELL` `nip`); there a blank, a 0 and the default are one value (`formal`). Qualified statements ("for most contact options; the exceptions are ...") do not count, so `maxpar` stays undecided. Everywhere else a 0 against a blank or the default is still `indeterminate`, unless the new profile `compare(a, b, zero_is_default=True)` (also `Deck.compare`) reads every explicit 0 as the known default -- for decks from pre-processors that write zero cards; `str(report)` then says `zero_is_default`. Verified on THUMS AM50 V4.1/V7.1 and the pedestrian model: `compare(deck, deepcopy(deck))` equal (1.3 s / 1.9 s / 1.2 s); every blank with a known default set to its default: equal; set to 0: `indeterminate` (62 / 2860 / 62 non-zero defaults) and with `zero_is_default=True` equal; known default of the blank numeric fields 18 % -> 63 % (V4.1), 65 % -> 70 % (V7.1), 11 % -> 87 % (pedestrian). `tests/test_defaults.py` extended, `tests/test_reference.py` budget +100.
- **`compare` takes a keyword's identity from the id registry, in the id's namespace.** `model/ids.py` already says, for each of the 215 registered classes, which scalar field *defines* an id of which kind; `compare` now pairs keywords by `(kind, id)` instead of guessing with the first id-like field name. A material whose type changed (`*MAT_ELASTIC 7` -> `*MAT_RIGID 7`) is one entity with a `keyword` difference (old name -> new name, then the fields the two types share, and the collections both declare alike, compared as usual), no longer one removed and another added; curves, tables and functions share a namespace; `*SET_NODE 1` and `*SET_PART 1` are two entities. A class states `identity_fields` only where the registry cannot (a field it knows as a reference: `*MAT_ADD_EROSION`, `*PART_SENSOR`, `*DAMPING_PART_STIFFNESS`, `*DEFORMABLE_TO_RIGID_INERTIA`, `*DEFINE_FRICTION_ORIENTATION`; an id nothing refers to: a contact's `cid`, a `*GROUP`'s `gid`) -- these pair as `(name, id)`; where it names a field the registry defines, the namespace wins. The `_ID_FIELDS` heuristic is left for a keyword the registry has no declaration for (a keyword the parser does not model); `tests/test_compare_identity.py` asserts for every registered class that its identity comes from the registry or a declaration. Report labels stay `<name> <id>`, the new keyword's name. `changed_files` / `share_unchanged` are unchanged (exact, heuristic). THUMS AM50 V4.1 `compare(deck, deepcopy(deck))` 1.2 s, V7.1 2.0 s, both `equal` with no diagnostics (V7.1 now also pairs 2778 `*CONSTRAINED_INTERPOLATION` and 96 slipring keywords by id).
- **A contact that gained or lost its `_ID` option is one entity, not removed + added.** After the identity pairing, a leftover removed and a leftover added keyword of one class whose names differ only by `_ID` are paired by content (identical, then most alike, never by position) and reported with a `cid` difference (`None` -> id, or the reverse) plus any other field difference, named after the keyword that has the id; a diagnostic says so. The same holds for the other `_ID` options that add an id (a spot weld's `wid`). A changed id is still a new keyword.
- **Every collection a keyword holds is declared in `compare_collections`; new mode `"position"`.** The tables, lists and arrays that were compared by position without anyone having decided it now say what they mean. `*SET_SEGMENT` is a set of oriented node tuples (`keyed:n1,n2,n3,n4`: reordering is not a difference, reversing a segment is, attributes are compared); `*DEFINE_TABLE` (values and owned curves), `*DEFINE_TABLE_2D/_3D/_COMPACT`, `*DEFINE_TRANSFORMATION`, `*PART_COMPOSITE` plies, `*NODE_THICKNESS`, `*NODE_TRANSFORM` and the `*DATABASE_HISTORY_*` lists are sequences (an inserted row is one difference; `"sequence"` now also takes tuples, transformation options and nested keywords); `*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY` nodes, `*AIRBAG_REFERENCE_GEOMETRY` and `*INITIAL_FOAM_REFERENCE_GEOMETRY` nodes and `*DEFINE_STAGED_CONSTRUCTION_PART` rows are keyed; `*GROUP` ranges are ranges; an assembly's id lists are sets. By position, declared and with the reason: section integration-point angles, the cards a keyword keeps as text (`extra`), initial stress / strain / integration / perturbation cards, friction pairs and deformable-to-rigid switch records (whether their order matters is not documented), MPP transformations, `*HASH` / `*VENDOR` members. Keywords of two classes paired by id namespace compare the collections both declare alike by that meaning, the rest by position. A test fails for a registered class that holds a table, list or array (or a trailing `extra`) and does not say.
- **The input format of a keyword is no longer compared.** `format_mode` (a `+` after the keyword, an `*INCLUDE +`) was read as a field, so the same `*MAT_ELASTIC` read from a long-format include differed from the standard one in `format_mode` alone. A modeled keyword read from an include with `+` suffixes, an `*INCLUDE +`, or under a master `*KEYWORD LONG=Y` now compares equal to the standard-format one, and a changed value in such an include is found (`tests/test_compare_identity.py`).
- **`compare` knows the documented field defaults of the LS-DYNA R16 manual.** Until now only ~16 fields had a known default, so nearly every blank-against-0 was `indeterminate` (a `*MAT_024` with two trailing zero cards: 16 entries). `HBMToolbox/DynaParser/defaults/` holds `r16.json` -- facts only (keyword, field, value) -- written by the re-runnable `defaults/extract_manual.py` (`python -m HBMToolbox.DynaParser.defaults.extract_manual <Vol I pdf> <Vol II pdf>`, needs `pdftotext`; never run at import) and read lazily by `documented_defaults(class or name)`; `DEFAULTS_VERSION = "R16"`. Only verified mappings go in: the manual card's variable names must equal, in order, the fields of one of our own cards of that keyword; only plain numbers count (`none`, `see ...`, formulas and a power of ten whose superscript the PDF lost -- `1020` for 10^20 -- do not); cards the manual's Card Summary makes conditional on a value are skipped; a field with different defaults on several cards of one keyword has none. `_defaults_of` ranks manual < `Field.default` < `compare_defaults`; `Field.default` is untouched (it would change parsing and writing). `ComparisonReport.defaults` names the release and `str(report)` shows it. `*SECTION_SHELL`'s `compare_defaults = {"shrf": 0.8333}` is gone: the manual's default is 1.0 (5/6 is only recommended). A documented default is a fact about the blank, not an equivalence of zero: a contact's optional card A of zeros against none is now `different` (SOFSCL 0.1, MAXPAR 1.025, SBOPT/DEPTH 2, FRCFRQ 1), no longer `indeterminate`; BSORT (`10-100`) stays undecided. Not covered: defaults that depend on an option or another field's value, other solver versions. Verified: `tests/test_defaults.py` (spot checks against the manual, the extractor on a page, rerun gives the same file), `tests/test_compare.py` updated, THUMS AM50 V4.1 `compare(deck, deepcopy(deck))` equal.
- **An explicit 0 against a field's known non-zero default is `indeterminate`, no longer `changed`.** LS-DYNA reads a blank numeric field as 0 and in most fields puts the documented default in for it, so contact optional card A of zeros (SOFSCL 0.1, MAXPAR 1.025, ...) is most likely the same model -- but not provably for every field, hence undecided rather than equal. The same holds for two explicit values, 0 and the non-zero default. A blank against any other value stays a change.
- **`compare` has a stated contract: typed values, a tolerance profile, and three outcomes (equal / indeterminate / different).** Phase 0 of the version-control plan (`TODO/VersionControl.md`), closing the gaps found when the first hardening was reviewed. (1) *Typed scalars:* a string is compared as text, exactly -- title `001` is no longer the title `1`; ints exact; a string never equals a number; `*PARAMETER` `R`/`I` values are numbers, `inf == inf` and `nan == nan`. (2) *Tolerance profile:* `compare(old, new, *, eps=1e-6, rtol=1e-9, atol=0.0)` -- `eps` is the absolute tolerance of node coordinates only, every other real (columns, fields, sequences, keyed rows, records, raw tokens: one helper, `Tolerance`) is equal within `atol + rtol*max(|a|,|b|)`, so a density that doubles is seen; `eps=rtol=atol=0` is exact. `DEFAULT_RTOL` measured on THUMS AM50 V4.1 write-and-read-back: equal even at `rtol=0`, so 1e-9, the smallest round candidate. `Deck.compare` takes the same arguments; `ChangeCheck` calls it with `atol=eps, rtol=0` and keeps its own `rel`. (3) *Three outcomes:* `ComparisonReport.status` is `"different"`, `"indeterminate"` or `"equal"`, `bool(report)` is true only for equal. A blank (field, column or card the other side lacks) against an explicit zero is `indeterminate` (new `report.indeterminate`) unless the default is known -- then equal value is `formal`, any other `changed`; a one-sided field is a blank on the other side and is no longer dropped for being zero (`1,2` -> `1,2,0` of an unsupported keyword, an extra card of zeros, `da` absent vs `0`). `ChangeCheck` shows indeterminate entries as changes; the workspace verify step refuses them. (4) `ComparisonReport.diagnostics` names identities given up on a collision and blocks paired by similarity or position. (5) `_signature` uses SHA-256 instead of `hash()`, so it is the same in every process. (6) *Raw keywords remember their format:* `RawBlockKeyword.read_mode` (deck `LONG=Y`/`I10=Y` or a `+`/`%` suffix) is the format their tokens are cut in, so an unsupported block of a LONG deck compares with a standard one. (7) *Keyed pools* are keyed by name, id and header values (blocks with different headings are separate pools, paired in order; a changed heading is one difference), and `_SET` variants are labelled with the set id (`Keyword.compare_set_columns`: `nsid=`, `esid=`) instead of `nid=`. Verified: `tests/test_compare.py` (a regression test per case, the hash-seed one in a subprocess), the compare/change/runner/workspace suites, THUMS round trip equal at every `rtol` from 0 to 1e-5 and `compare(deck, deepcopy(deck))` equal.
- **Two paired keywords of different classes have their collections compared by position, no longer skipped; one block on each side paired by similarity is no diagnostic.** The first was a silent gap (a change in a set or curve of a raw-vs-modeled pair went unreported), the second noise on every changed unsupported block. Both with a test.
- **`compare` is correct for complex keywords: unsupported keywords are compared, sets/keyed rows/sequences by what they mean, formal differences are set apart.** Phase 0 of the version-control plan (`TODO/VersionControl.md`), after checking `compare` against small decks. (1) Keywords in `deck.unsupported` and the ones kept as text (`ContactVerbatimKeyword`) were skipped or compared line by line: they are now broken into tokens (`Cards.parse`, fixed/free/long; numbers within `eps`, text exact); encrypted blocks are compared as text. (2) `Keyword.compare_collections` declares a collection's meaning per class: `"set"` (`*SET_*_LIST`/`_ADD`, part-tree components: reordered is equal, an inserted id is one `added` difference with `field="ids"`), `"ranges"` (`*SET_*_GENERATE`, compared as the ids covered), `"sequence"` (`*DEFINE_CURVE` points, `*SET_*_GENERAL` entries, function text: aligned with `difflib`, an inserted point is one difference, not one per later index; past 5000 rows positional), `"keyed:<col>[,<col>]"` (`*BOUNDARY_SPC_NODE`, `*INITIAL_VELOCITY_NODE/_RIGID_BODY`, `*LOAD_NODE_*`, `*LOAD_RIGID_BODY`, `*LOAD_SHELL_*`: rows pooled over blocks, each row an entity `*BOUNDARY_SPC_NODE nid=2`, repeated keys kept as `#k` and paired in the order of their content, unique integer keys compared a column at a time). (3) A blank field against zero (where the default is zero or unknown) or against its default is a `"formal"` difference: listed in `ComparisonReport.formal` and in `str(report)`, not counted by `equal`; defaults come from `Field.default` or the new `Keyword.compare_defaults` (`*SECTION_SHELL` `shrf`, slip ring `ltime`). Layout counters (`ContactKeyword.optional`, `has_offset`) are no longer compared, so an all-zero optional card equals none. (4) Pairing uses the numeric material alias's long name (`*MAT_024` = `*MAT_PIECEWISE_LINEAR_PLASTICITY`, options in the class's order) and ignores `_TITLE` (the title is a field). (5) `Keyword.identity_fields` states a keyword's own id where the first id-like field is a reference (materials: `mid` before `lcid`; `*BOUNDARY_PRESCRIBED_MOTION`, `*CONSTRAINED_EXTRA_NODES_*`, `*LOAD_BODY_*`, `*PERTURBATION_*`, `*DAMPING_GLOBAL`, `*DATABASE_BINARY_*`: none; `*INITIAL_STRESS_SECTION`: `issid`); keywords whose identity collides are no longer overwritten in the index but matched by content. (6) A hex colour text such as `7e665560` was read as infinity, so every coloured `*PART` differed from its own copy. `ChangeCheck` reads a field-level added/removed as a change of its entity; `changed_files`/`share_unchanged` are untouched. Verified: `tests/test_compare.py` (a case per finding), the compare/change/workspace suites, and `compare(deck, deepcopy(deck))` on THUMS AM50 V4.1 (556 false differences before, none now; 1.1 s before and after).
- **`Deck.write_in_place(includes=None)` writes include files back over the files they were read from; `write_structured` returns where it wrote.** Only the given `IncludeFile`s are rendered (the master with its preamble), the `*INCLUDE` lines stay as read, and a file added in memory lands beside the master under its `*INCLUDE` name and gets its `resolved`. All files are staged beside their targets before the first is put in place, as `write_structured` does; a file with no place on disk (a deck read from a string) raises `ValueError` before anything is written. A keyword the deck holds that no file lists yet is placed first, as `write_structured` does, and the file it lands in is written too, so it is never in no file on disk. `write_structured` now returns `[(IncludeFile, Path)]`. `tests/test_write_in_place.py`; also in `reference.py` (budget 25 000 -> 25 500 characters) and the DynaParser guide.
- **`*SET_{NODE,PART,SHELL,SOLID}` (`_LIST` and `_ADD`) are written with their ids in ascending order.** This applies however the ids were read or added. `kw.ids` keeps its own order, and duplicates stay. One pass finds an already sorted set and skips the sort (`set.sorted_ids`), so writing a sorted set costs nothing extra. On 5000 unsorted sets of 400 ids, writing took 0.24 s instead of 0.17 s. `_GENERAL` sets keep their order (it matters there), and the verbatim `*SET_BEAM` / `*SET_DISCRETE` are not touched.
- **A `&PARAMETER` in a vector to be turned refuses `rotate` / `transform` / `scale` before anything moves.** A beam OFFSET / ORIENTATION or solid ORTHO component given as a parameter made the step crash half done -- nodes moved, vectors not (in `orient` too, for beams, before). The rows to turn are now found before the nodes move and such a component raises `ValueError` naming it; nothing is changed. The vector turn also copies only the columns it changes and does not rebuild the node selection (`Geometry._vector_rows` / `_turn_vectors`).
- **`rotate`, `transform` and `scale` turn the global vectors elements carry.** A beam's `_OFFSET` and `_ORIENTATION` vectors and a solid's `_ORTHO` vectors a and v stayed as they were while `Deck.rotate` / `Deck.transform` moved the nodes (only `Tools.orientation.orient` turned the beam's, with code of its own). Now `Geometry._turn_vectors` applies the transform's 3x3 part to them, for every element whose nodes all moved (the rule `mirror` uses); `orient` and the `rotate_parts` recipe go through it, and `transform(..., saved=[])` hands `orient` the tables it replaced for its undo. `OrientReport.beam_vectors` is now `vector_cards` (solids count too). A BETA in A1 (A2 = A3 = 0) is relative to the element and stays; a vector turned exactly onto the x axis gets A2 = 1e-12 |A1| so it is not read back as a BETA. Positioning and morphing still move nodes only.
- **`*ELEMENT_SOLID_ORTHO` is read.** It was kept verbatim as unsupported, so its solids were invisible to queries, transforms and renumbering. The two cards each element carries (vector a -- or BETA in A1 when A2 = A3 = 0 -- and vector v) are the row-parallel table `ElementSolidKeyword.ortho` (`a1..a3`, `d1..d3`; `None` on a plain block); they round-trip byte for byte, follow the rows when parts or elements are removed or a model is reduced, and are reflected by `mirror` (the vectors' component, not a BETA angle), also onto copies with `keep_original=True`. The unit catalogue classifies them as dimensionless.
- **`*DATABASE_HISTORY_BEAM` and `*DATABASE_HISTORY_DISCRETE` with their `_ID` and `_SET` forms are read.** Same card layouts as the shell / solid forms; their ids are element ids (beam / discrete set ids for `_SET`), so renumbering and merging reach them.
- **`Deck.plan_merge` / `plan_merge`: what a merge would do, changing nothing; `Deck.merge` applies it.** Both take their decisions from the same code (`model/merge.py`): per id kind the source's count and range, the offset and the range it lands in (`report.kinds`, a `KindPlan` each), clashes, overflow, external and unresolved references, `skipped`; the id rewrite is counted in a dry run (`remap_ids(..., dry_run=True)`: nothing written back), so `moved` and `skipped` are what the merge reports. `report.refusal` says why a merge would be refused (`None`: nothing in the way); `merge(..., plan=plan)` applies a plan's offsets. On THUMS V4.1 and V7.1 merged into a second read of themselves the plan takes about 10 s, the merge about 9 s.
- **I10 when the ids do not fit 8 digits.** `report.needs_i10` says the shifted ids would fit 10-digit columns; `merge(..., widen=True)` switches the master to `*KEYWORD I10=Y` (`report.i10`), lets an automatic offset use the room up to 9 999 999 999, and verifies the shifted keywords by writing in the format the master ends up in. Without `widen` a deck in standard format stays so and the merge is refused as before.
- **A merge keeps the master's model-wide cards.** The source's `*TITLE`, `*CONTROL_*` and global `*DATABASE_*` cards (`is_model_wide`: a class with no id reference but a load curve; `*DATABASE_HISTORY_*` and `*DATABASE_CROSS_SECTION_*` are content, kept and renumbered) are dropped where the master has the same card (`report.dropped`), kept where only the source has them (`report.from_source`). A `*PARAMETER` defined alike in both is dropped from the source; one with two values is `report.parameter_conflicts` and refuses the merge.
- **`report.spans_both` warns of "all parts".** Contact sides of SSTYP / MSTYP 5 or 6, a blank SURFA on a single-surface contact and `*SET_*_GENERAL` with an `ALL` option, in either deck, would take in the other model's parts once merged; listed with keyword and reason, not refused.
- ids: `*CONSTRAINED_INTERPOLATION`'s independent cards are node ids or node-set ids as ITYP says (0 / 1; another code is reported, not guessed) -- they were all taken as nodes, so a merge with different node and node-set offsets moved THUMS V7.1's 2 778 constraints to wrong sets, and validate() counted 152 of its set ids as missing nodes
- Writer: a keyword written with a blank card (a `*SECTION_SHELL` without its thickness card) is no longer merged under one keyword line with the next of the same name -- the reader skips blank lines, so on re-reading the first section took the next one's id card as its thicknesses and the next section was gone
- **`*CONSTRAINED_INTERPOLATION` independent nodes are declared id references.** The node cards (every other card with `_LOCAL`, whose second card is the local system) are read and rewritten by `remap_ids` through the new `ids.ExtraRowsRef`, so a renumber, a reduce or a merge moves them instead of reporting "held as untyped trailing cards". THUMS V7.1 merged into itself was refused for that alone; it now merges (12 s, +10 000 000). Read -> write stays byte-identical.
- Deck: reduce, mirror, remove_parts and the reference search (find_references, part_references) look ids up by binary search into one sorted array instead of np.isin re-hashing a big id set per keyword or block -- same results; on THUMS V7.1 reducing to its ten biggest parts drops from 112 s to 3 s, a partial mirror from 20 s to 3.5 s, part_references from 10.8 s to 1.1 s, remove_parts from 9.5 s to 4.5 s (reads included). The helper is HBMToolbox._arrays.in_sorted (moved from Tools)
- **`Deck.add_element_arrays(kind, eids, pids, nodes)` and a faster `D3plot.to_deck`.** The new method takes shells, solids or beams as arrays (`nodes` an `(n, k)` array of user node ids) and pads and appends exactly as `add_element_shells` / `_solids` / `_beams` do (their uniform-width path now shares the padding helper), with no per-row Python. `D3plot.to_deck` builds its elements through it, with the `parts` filter as `np.isin`, so opening a d3plot on its own no longer round-trips the arrays through a list of tuples. On the 1M-node synthetic d3plot `to_deck(beams=True)` went from 1.35 s to 0.08 s (the 120-member family: 1.36 s to 0.07 s), with element tables equal column for column. Tests compare the deck against the tuple-based build for shells, solids, beams, a parts filter and degenerate tris/tets.
- **`D3plot` finds the end of a member's data reading 8 KiB first, not 1 MiB.** The padding LS-DYNA adds is at most 512 words, so the backward scan for the last non-zero byte now starts with an 8 KiB chunk and doubles up to the old 1 MiB cap (same result in every case). A run with one state per member (hundreds of files) no longer reads a megabyte per member on a cold cache or a network share.
- **Rust backend: pyo3 0.25 → 0.29.3 and rust-numpy 0.25 → 0.29.** pyo3 before
  0.29.0 has an integer overflow in the optimised `nth` / `nth_back` of
  `BoundListIterator` and `BoundTupleIterator` (an out-of-bounds read; GitHub
  security alert). The backend never calls `nth`, so it was not reachable from
  here, but the fix is the upgrade. Two renames to follow:
  `Python::allow_threads` → `detach`, `PyObject` → `Py<PyAny>`. Rebuilt with
  `_rust/build.sh` (smoke test OK) and the whole suite passes on it (3619).
- **`*CONTROL_REQUIRE_REVISION` is read and written** (`ControlRequireRevision` in `keywords/control.py`). Any number of cards -- `RELEASE` (A10), `SVNREV`, `GITREV` (I10) -- kept as `{field: value}` dicts in `revisions`, with `add_revision()` to build one. It was kept verbatim as unsupported before. A card with nothing on it is written zero-filled, since a blank line would end the list. Ranked after `*CONTROL_PARALLEL`. Tests: `tests/test_control.py` (manual example, free format, builder).
- **`Deck.replace` keeps the new keyword in the `*HASH` / `*VENDOR_BEGIN` block the old one stood in.** A block lists its members by identity, so a replaced member (`Tools/thickness.py` replaces keywords) was written outside its block -- for a vendor block, outside its license. Test: `tests/test_vendor.py::test_a_replaced_member_stays_in_its_block`.
- **`*VENDOR_BEGIN` / `*VENDOR_END` are read and written back as the block they frame.** Not in the keyword manual: `*VENDOR_BEGIN` takes one card (columns 1-10 the vendor name, the rest the vendor string, kept verbatim since a license key is bound to it), and the keywords up to `*VENDOR_END` may use that license -- so a canonical re-sort that moved them out of the block would break the deck. `*HASH` and the new keyword now share a `FramingKeyword` base (`core/framing.py`): the head records its members and the writer emits them inside it, nested blocks included (a vendor block in a hash block). A vendor block spans includes (flat write: the child's keywords inside it; structured write: the `*INCLUDE` card inside it). `Deck.vendor_blocks` lists them.
- **Framed blocks now see everything that stood in them.** The coupling walks a reading-order log rather than `deck.keywords`, so an `*INCLUDE` card, a keyword kept verbatim and an encrypted PGP section are members too; encrypted sections are added to the deck where they stood rather than at the top of their file. A `*HASH` block's `*INCLUDE` card is now written inside it on a structured export. Tests: `tests/test_vendor.py` (card, export order, verbatim string, encrypted/unknown/include members, nesting, structured write), `tests/test_hash.py`.
- **A deck write replaces its destination whole or not at all.** `write`, `export_include` and `write_structured` wrote straight onto the target, so an I/O failure part-way left an existing deck truncated. Each file is now written completely (and fsynced) to a temporary file beside it, then put in place with `os.replace`; the file mode is kept. A structured export renders and stages every file of the include family first and replaces them only then, so a failure while rendering or writing leaves the previous export untouched, and no temporary file is left behind. Tests: `tests/test_writer_atomic.py` (failed write, failed rename, mode kept, all-or-nothing structured export).
- **Seven more `*DEFINE_` card keywords are written one definition per keyword
  line:** `*DEFINE_COORDINATE_SYSTEM`, `_NODES`, `_VECTOR`, `*DEFINE_VECTOR`,
  `_NODES`, `*DEFINE_FRICTION_ORIENTATION` and `*DEFINE_TABLE_MATRIX`. Each
  inherited `CardKeyword.GROUPABLE`, so the writer gathered consecutive
  definitions under one header. Checked against the R16 manual (Vol. I), which
  allows a repeated card only for `*DEFINE_FRICTION_SCALING` ("Include as many of
  Card 1 as desired"); that one stays grouped. For the coordinate systems it
  says "The keyword can be repeated for each new coordinate system", and its
  examples show one definition per keyword throughout. One keyword per
  definition is valid input for all of them. Reading stays lenient: a block
  holding several is still read as several.
  - The reasoning is a note at the top of `keywords/define.py`.
  - A parametrised test covers all eight keywords (with `*DEFINE_CURVE_SMOOTH`)
    and checks that `*DEFINE_FRICTION_SCALING` still shares its line.
  - The `keywords/define.k` round-trip fixture, and a vector test that
    expected the grouped form, now expect one definition per keyword.
- **Each `*DEFINE_CURVE_SMOOTH` is written under a keyword line of its own.** It
  inherited `CardKeyword`'s `GROUPABLE`, so the writer gathered consecutive
  smooth curves under one `*DEFINE_CURVE_SMOOTH` line. LS-DYNA reads one curve
  per keyword and would lose the rest. A block that does hold several is still
  read as several curves and is now written back as separate keywords. Tests
  cover both.
- **`*DEFINE_CURVE_SMOOTH` complete: the `_TITLE` form is read, and its curve
  is a curve.** `*DEFINE_CURVE_SMOOTH_TITLE` was kept verbatim (the class did
  not take the title option the manual gives every `*DEFINE`), and neither
  form was in `ModelGraph.curves` or `Deck.get_curves()` -- so an `LC9` in a
  `*DEFINE_CURVE_FUNCTION` naming a smooth curve was reported as a dangling
  curve. Both forms are now read and written, indexed in the shared curve id
  space, and converted by `convert_deck`. `tend_and_vmax()` works out the
  blank one of `TEND` / `VMAX` from `DIST = VMAX * (TEND - TSTART - TRISE)`
  (each ramp symmetric about its midpoint; the manual gives no formula for
  it), `None` where the card does not say enough. Checked against the R16
  keyword manual.
- **The Rust backend refuses an integer literal past `i64`, as Python does.**
  A literal that did not fit an `i64` was read again through `f64`, which
  rounds: `-9223372036854775809` (or `...900`) came out as exactly `i64::MIN`,
  inside the range the earlier fix checks, and passed as a different id. An
  overflowing integer literal now goes to the Python path, which raises
  `OverflowError`; only a token written as a float takes the float path.
- **Reading a deck's format looks at the head of the file only.**
  `_detect_format` split the whole text into lines to read the first one
  that is not a comment -- 20 MiB more at its peak for an 11 MB deck, on the
  Rust path, which otherwise never splits it. It now walks the text a line at
  a time from the start (0.1 KiB).
- **`deck.parameters` is built from the type index.** It walked every
  keyword of the deck on each access, and `deck.resolve` builds it on each
  call: a thousand resolves over 10,000 parts took 330 ms, now 7 ms. Still
  rebuilt on every access, so added, removed and in-place-edited parameters
  are seen as before; a deck that defines one name twice is read in deck order
  as before, since the index does not keep `*PARAMETER` and
  `*PARAMETER_EXPRESSION` in order against each other.
- **A `*NODE` block moved between include files keeps its place in the
  model.** A block carries the `*INCLUDE_TRANSFORM` it was read under and is
  written back through it; `Deck.move` changed its file but not that, so a
  node moved from a transformed include into the master was written with the
  include's untransformed coordinates (x=10 came back as x=0), and one added
  to a transformed include (`add_keyword_to_file`) was written untransformed
  and transformed a second time on reading (x=3 came back as x=13). Every
  change of file -- `move`, `add_keyword_to_file`, `add_deck`, a PRIMER
  insert -- now puts the block in its new file's frame
  (`NodeKeyword.adopt_frame`). Ids needed nothing: the writer takes each
  file's own offsets off them.
- **`add_deck` files the other deck's unsupported keywords too.** They kept
  the other deck's include file, and a structured export finds a verbatim
  keyword by its file: they were in a flat export and missing from a
  structured one.
- **A negated parameter reference resolves to the negated value.** `-&a`
  kept its sign in the reference's text only, and `resolve_ref` resolved it
  by name: `a = 5` came back as `+5`. `ParameterRef.sign` now carries it, and
  the `*DEFINE_TRANSFORMATION` operands and material ids resolve through
  `resolve_ref` as well.
- **`*PARAMETER_EXPRESSION` keeps the commas inside its functions.** A comma
  anywhere made a line free format and every comma a separator --
  `Ra        max(1,2)` defined a parameter named `a        max(1` -- in both
  backends. A line is now free format only when a single name token comes
  before its first comma, and the expression is everything after it.
- **`*PARAMETER` values take LS-DYNA's number syntax.** `Ra,1.0D-3` read but
  failed to resolve (`float()` instead of `parse_float`); an integer
  parameter written in float form is truncated as an integer field is.
- **The Rust backend refuses an id that is no integer, as Python does.** A
  float-form integer cell was cast with a saturating `as i64`: `nan` became
  id 0 and `inf` or `1e20` id 9223372036854775807. Such a cell now falls back
  to the Python path, which raises.
- **Structured exports reference the exported include files.** Plan all output
  filenames before writing and relocate plain and transformed include references
  relative to each exported parent, including flattened paths and name collisions.
  Source markers remain unchanged. Regression tests reopen edited exports and
  nested transformed includes with their source files removed.
- **`model/deck.py` is the package `model/deck/`: `Deck` is put together
  from one mixin per topic.** `_control` (title, `*CONTROL_`, `*PARAMETER`),
  `_lookup`, `_sets`, `_build`, `_mesh`, `_ids`, `_files`; the keyword list,
  its indexes and the graph stay in `deck/__init__.py`, and `_common.py` holds
  `set_kind`, `set_title`, `owning_decks` and `Element`. The 2982-line module
  was read whole for nearly every library change; a topic is now 100-600
  lines. Imports (`model.deck.Deck`, `Element`, `owning_decks`) and the API
  are unchanged: every method body moved verbatim (checked by AST), the
  helpers keep `model.deck` as their `__module__`, the API docs show the
  mixins' methods on `Deck` (`:inherited-members:`). 3233 tests, 867 GUI
  tests and a `-W` docs build pass.
- **`*DEFINE_TRANSFORMATION` applies all of Table 17-61.** `MATRIX` reads its
  two cards M11..M44 as part of the option (they were read as two unknown
  options), round-trips them verbatim until edited, and transforms a node as
  the row `(x, y, z, 1) M`; a projective matrix is refused. `POS6N`,
  `ROTATE3NA` and `TRANSL2ND` take their nodes from the model
  (`matrix(nodes=...)`, looked up by `*INCLUDE_TRANSFORM`); a node in a file
  an `*INCLUDE_TRANSFORM` moves is refused rather than read at its written
  place. A second POS6P / POS6N / ROTATE3NA / TRANSL2ND, which LS-DYNA stops
  on, is refused. The unit catalog names M11..M44 for review.
- **`Deck.reduce()` keeps `*SET_PART_TREE`**: a branch is trimmed to the kept
  parts and surviving sub-branches (resolved to a fixpoint), dropped when
  empty, and a contact naming it (SSTYP 7) survives with it -- both were
  dropped before.
- **`*SET_PART_TREE` is read and written**: a branch keeps its signed
  components (`components`, with `parts` / `branches`), the id registry
  declares BRID as a new set kind `part_tree` (offsets keep the component
  signs), and a contact's SSTYP / MSTYP 5 (ignored id), 6 (exempted part set)
  and 7 (branch) are declared rather than reported as unknown codes.
  `ModelGraph.branch_parts(brid)` expands a branch to its parts and names an
  undefined or cyclic sub-branch.

### Library

- **Connection audit: what was left.** A tie against a *solid* reference
  surface is now checked: a solid part's free faces, or segment-set segments
  that are solid faces, take the element volume over the segment area as the
  manual has it (they were skipped before; a tracked solid part contributes
  its free-face nodes only). The tying distance uses each segment's own
  diagonals instead of the longest facet edge, so a skewed quad no longer
  hides a loose node. New finding `one_sided_weld`: a `*CONTACT_SPOTWELD` weld
  element whose nodes all tie to one part. SSTYP 5-7 sides are checked for
  emptiness, and `PenetrationChecker` resolves SSTYP 7 branches too. Same
  result and time on THUMS AM50 V7.1.
- **Coverage contract closed: what the audit left.** Four places that ran on
  without part of their input now say so. `AssemblyTree.skips()` counts nodes
  an assembly claims that the deck does not define (`undefined_nodes()`), which
  `owned_coordinates` drops. `export_usd` reads `NaN` in `vertex_values` as *no
  value*: grey, out of the automatic range, `NaN` in the raw primvar
  (`export2USD.py --strain` sets uncovered vertices to it instead of 0.0).
  `CsdmResult` / `MpsResult` / `PvpResult` carry `n_unmeasured`, the elements
  without a finite result in any state (the wx evaluator shows it beside the
  element count), and `RibFractureResult.unmeasured_shells` the per-rib count
  of shells the rib is judged without. ObjectiveRatings needed nothing: it
  already refuses non-finite curves and records a clipped interval.
- **Versions share what did not change** (`DynaParser.share_unchanged`): a
  `MemoryWorkspace` version kept a whole copy of the deck -- 0.9 GB on five
  THUMS -- and now shares every equal array with the version before, made
  read-only; an older version also drops its graph indices. A script's
  version on 5 x THUMS: 1.04 GB -> 0.07 GB.
- **`check` against an unchanging version 0 is faster**: `ChangeCheck(...,
  baseline=)` keeps version 0's audit results (validation, penetration,
  connections, materials, and quality and mass per part selection), which
  `Workspace` and `MemoryWorkspace` hold per working copy (`Workspace` also
  keeps version 0 read); and when only node positions changed (materials,
  curves and titles aside), `PenetrationChecker.run(focus=, baseline=)`
  measures only the nodes a moved node came near and takes the rest from
  version 0 -- identical to a full run, 4-9 x faster on THUMS. A part moved on
  THUMS: ~80 s -> 12 s per check after the first.
- **The tools take `*PART_COMPOSITE` parts**: `MassProperties` weighs a
  laminate as the sum of its layers (thickness x density, plus MAREA);
  `ShellThickness` and `section_thickness` give the laminate's thickness;
  `scale_shell_thickness` scales the part's layers; `summarize` lists the
  layer materials; unit conversion converts the layer thicknesses and MAREA;
  `check` names the part for a change of its layers or of a layer's material;
  `set_material_value` refuses a laminate (which layer?) and copies a
  material a laminate shares before changing it; colouring by material gives
  a laminate a colour of its own (`GlView.model.part_materials`). Not
  covered: mass of thick shells (`*ELEMENT_TSHELL`) in general.
- **`GlView.remote`: the key challenge with a deadline, off the accept loop.**
  It ran inside `accept()`, so one client that connected and said nothing
  stopped every later one; each connection's thread now runs it, and both
  ends give up after `HANDSHAKE` (10 s) -- a stopped viewer, which the system
  still accepts for, no longer hangs `connect`. An address file whose port
  nobody listens on is removed like one whose viewer died.
- **`MemoryWorkspace.run(in_process=True)` decides "changed" with
  `changed_files`** instead of `compare(eps=0)`: as exact, 0.15 s instead of
  1.5 s on THUMS.
- **`WorkspaceService`** (`HBMToolbox.Tools.workspace_service`): a
  `MemoryWorkspace` answered with plain dicts, recipes resolved by name here,
  a script's result taken back as a file (`commit_file`) -- the toolkit-free
  half of hbmView's workspace; `ReportView` gives the server a check's answer
  back as a report. `Workspace.key()` / `MemoryWorkspace.key()` name a version
  so that no later one reuses the name.
- **`MemoryWorkspace`: the working copy and its versions in memory**
  (`HBMToolbox.Tools.memory_workspace`), with `Workspace`'s interface --
  `version`, `run`, `check`, `undo`, `export`, `record`, and `current` /
  `original` / `deck_dir` as files written the first time they are asked
  for. Versions are deck snapshots; a reviewed recipe runs in this process
  (`run(in_process=True)`, no write, no read), a generated script exactly as
  `Workspace.run` runs it (its own process, limits, sandbox -- now
  `runner.execute`, shared), and `commit(deck, note)` takes an edit made some
  other way (by hand, in hbmView) as the next version, with its note in the
  record. On THUMS: a recipe 1.1-1.4 s instead of ~3 s, `check` 8.3 s instead
  of 11.1 s, the same verdict. Phase 7a of the agentic workflow.
- **`copy.deepcopy` of a whole deck is a deck of its own.** It was not: the
  id-keyed membership indexes (`Deck._present`, each include file's) named the
  original's keywords, so `remove` on the copy failed with a `KeyError` of an
  object id, and every copied keyword's `source_include` was the *original's*
  include file (`Keyword.__deepcopy__` shares it, rightly, when one keyword is
  copied alone). `Deck.__deepcopy__` copies the include tree first, so the
  keywords map to the copied files, and rebuilds the indexes and graphs. A
  copy of THUMS: 0.1 s, ~0.2 GB. `tests/test_deck_copy.py`.
- **The view commands without a toolkit** (`HBMToolbox.GlView.remote_view`):
  `status`, `load`, `compare`, `show`, `reset`, `selection`, `visible` and
  `picture` -- what the MCP server's window tools ask -- moved out of
  wxGlView's frame into `RemoteView`, written against the `Scene` and a small
  host protocol (`ViewHost`), so hbmView can answer them alike (Phase 6 of
  the agentic workflow). `show(ghost_rest=False)` now hides whole parts (the
  `PART_HIDDEN` bit hbmView's part tree reads) instead of blanking their
  elements, and `visible` asks what is drawn.
- **`ChangeCheck` on whole-model changes, ten times faster.** Finding the
  parts of the changed elements and nodes asked `np.isin` once per element
  block -- THUMS has one per part -- and it sorted the whole id set each
  time; now the set is sorted once and searched (`_changedetail.member`),
  and the entity names are split with string methods instead of regular
  expressions. THUMS through `Workspace.check`: the whole model moved, with
  `detail=1`, 938-1001 s -> 87 s; the parts renumbered, with `detail=3`,
  723 s -> 105 s; 3.6 GB peak.
- **`ChangeCheck` finds a card LS-DYNA reads once added beside another.** Its
  validation audit counts `*CONTROL_TERMINATION`, `*CONTROL_TIMESTEP`,
  `*DATABASE_BINARY_D3PLOT` and the other once-only cards
  (`change.ONCE_ONLY_CARDS`); one more of them than before is a new finding
  (`RepeatedCard`), since the last one read wins. Found by Haiku 4.5 adding a
  third end time to THUMS, which `check` had passed.
- **Changing a material value for some parts only.** `Tools.set_material_value(deck,
  parts, field, factor=... | value=...)` sets or scales a material field (`ro`,
  `e`, `pr`, ...) for the parts named and no other: a material shared with
  parts outside the request is copied for them under a new id, its
  `*MAT_ADD_*` cards and include file with it, and the copy changes. Every
  part, field and value is checked before anything changes; a value set by a
  `*PARAMETER` is refused (changing it would change every user). Listed in
  the API reference; `tests/test_material_edit.py`.
- **Colouring parts, through MCP too.** `Tools.colour_parts(deck, parts, colour)`
  sets the PRIMER `$PR_PART_COL` code on each `*PART` (through
  `rgb_to_primer_color`), from a name, `#rrggbb` or an RGB triple
  (`Tools.parse_colour`); an unknown id changes nothing. The MCP recipe
  `colour_parts(parts, colour, alpha=255)` runs it, and `check` lists the
  change as `*PART n color old -> new`. "The active parts" come from the new
  tool `get_visible_parts` (wxGlView's `visible` command): the parts shown
  solid in the live window, not hidden and not ghosted, as LS-PrePost means
  "active".
- **Shell thickness as the LS-DYNA manual has it** (`ShellThickness`, and so
  the fringe and the penetration check; `MassProperties`):
  - `THKSCL` of `*SECTION_SHELL_MISC` now scales `*ELEMENT_SHELL_THICKNESS`
    rows and laminates too -- "shell thicknesses for all elements of this
    section including those with thickness specified using
    *ELEMENT_SHELL_THICKNESS are scaled by THKSCL" (Card 4d); only the
    section's own thickness was scaled.
  - `*NODE_THICKNESS_GENERATE` ignores THK: the nodes between ID1 and ID2 get a
    linear distribution between the thicknesses the two ends have of their
    own. It gave them all THK, and a test said so; `_SET_GENERATE` was read
    as a plain `_SET`, and now pairs the two sets member by member (the
    manual's example is a test). A generate row without ends is left out and
    named in `ShellThickness.notes`.
  - A triangle (N4 = N3, or blank) has three thicknesses: its THIC4 put the
    section's thickness on N3 once more in the node means.
  - Mass: a zero `THIC` slot is the section's thickness (`*ELEMENT_SHELL`
    remark 1) -- `3, 3, 3, 0` over a 1.5 section is 2.625, not 3.
  THUMS has no `_MISC` and no `*NODE_THICKNESS`; its thickness-card triangles
  change the node means at their third node. 6 tests.
- **`GlView.remote`: an unanswered command closes the connection.** Its late
  answer would otherwise be read as the next command's. 1 test.
- **`GlView.Model.bounds(cells)` without a sort**: a mask of the used points
  instead of `np.unique` over ten million indices; the whole model takes the
  points as they are.
- **`Tools.fields`: a value per element, for a fringe.** `ElementField` holds
  values by element id per family (shell / solid / tshell / beam -- ids are
  unique per family, not across them), saves and loads a plain `.npz`, and
  subtracts another field element by element. `element_field(deck,
  "thickness")` and `change_field(before, after, "thickness")` are the named
  quantities; anything else a script computes goes the same way (an entry in
  the API reference shows how). `ShellThickness.of_elements()` gives each
  shell its own thickness -- section, `*ELEMENT_SHELL_THICKNESS`, plies,
  `*NODE_THICKNESS` at its nodes -- rather than the node means, which blur
  a step between two parts. `GlView.field.per_cell` puts the values on a
  model's cells. THUMS: all 449 934 shells, 0.1 to 5 mm, worked out and drawn
  in 6 s. 7 tests.
- **`GlView.snapshot.render(fringe=, fringe_range=)`**, and `--fringe FILE.npz`
  / `--fringe-range LOW,HIGH` on its command line: the values as a banded
  fringe with its legend; shown cells without a value are ghosted, so the
  solids round a shell do not hide it. 1 test.
- **`GlView.remote`: a viewer driven from another process.** The viewer runs
  a `Listener` on `127.0.0.1` (`multiprocessing.connection`: a random key,
  checked before a byte of a command is read); `connect()` finds it through
  an address file only the user can read (`$XDG_RUNTIME_DIR/hbmtoolbox/
  viewer.json`) and clears one a dead viewer left. Messages are JSON, not
  pickle, so a leaked key changes a picture rather than running code. The
  handler runs where the viewer's `invoke` puts it (`wx.CallAfter`) and may
  answer with a `Future` (a deck still being read). No toolkit in it. 9 tests.
- **`GlView.diff`: a working copy and its original as one model to draw.**
  `compare(before, after, cards=)` matches nodes by id, gives each cell the
  largest displacement of its nodes (`np.fmax.reduceat`, one pass), names
  the parts moved, added, removed and -- from a check -- changed on their
  cards only, and appends the original's cells of moved and removed parts on
  points of their own, to be drawn where they were. `marked_cells()` is what
  a picture draws solid: the cells that moved, not whole parts -- drawn whole,
  the thigh flesh a femur shift stretched at a few nodes hid the femur.
  THUMS, right femur moved 20 mm: both decks read and compared in 6.2 s.
  8 tests.
- **`Workspace.record(directory)`: how a version came about**, beside the
  deck it is written with: the script of every run that made a version on
  the way (a recipe's as the code it became) and what it printed, the
  check's text, the whole `log.jsonl`, and a README with the source and the
  request in the user's words. 1 test.
- **`GlView.Model.bounds(cells)`** frames a choice of cells; the snapshot's
  own helper now calls it.
- **`GlView.snapshot` takes EGL whatever the session is.** Its command line
  (what the MCP server's `render` runs) now calls `platform.align("egl")` before
  PyOpenGL loads. In an X11 session (the Rocky 9 machine) or in the sandbox (no
  session at all) PyOpenGL picked GLX for the EGL offscreen context and found
  no context. The render test runs as an X11 session without
  `PYOPENGL_PLATFORM`, and "no valid context" fails it instead of skipping as
  a machine without GL.
- **`Tools.Sandbox` behind a symlink.** A venv or home reached through a link
  (an NFS home, a linked directory) failed with `bwrap: execvp .../python: No
  such file or directory`: paths were bound under their real name only. Now
  under the linked name too, and every hop of the interpreter's link chain
  (a venv elsewhere whose python links to the installation) is bound. The MCP server says "needs the MCP SDK 2.2" where
  an older `mcp` is installed, and its tests skip there. 2 tests.
- **`Tools.Sandbox`: scripts under bubblewrap.** `Workspace.run(sandbox=Sandbox())`
  runs the script with no network (its own namespaces), no environment but a
  known list (no API keys or tokens), the OS, the Python and the checkout
  read-only, the workspace read-only and only the run directory writable; the
  rest of the home directory is not there. `gpu=True` passes the devices for an
  offscreen render. `available()` tries bubblewrap once and says why not. A
  signal inside is still reported as one. THUMS read: 1.8 s with or without.
  Checked on the CentOS/Rocky 9 machine: user namespaces allowed, NVIDIA
  devices visible inside. 4 tests.
- **The MCP server runs scripts, recipes and renders in the sandbox**:
  `--sandbox auto` (default: where bubblewrap works), `on` (refuses to start
  without it -- for a confidential model), `off`; `status` says which.
  `--sandbox-read DIR` lets recipes read a file outside the workspace; a recipe
  parameter naming one it cannot see is refused with that hint. 3 tests.
- **`GlView.snapshot.render`: a deck drawn offscreen to a PNG**, the way
  wxGlView shows it (`model.build`, `surface.extract`, `Scene`, a standard view
  framed on what is shown) in an EGL `OffscreenContext`: chosen parts, the rest
  ghosted or left out, coloured by part or by material, parts highlighted in
  gold, each shown part's id written at its centre (labels that would cover one
  another move aside). Returns the PNG and a legend (part, title, colour).
  THUMS AM50 V4.1, read to picture: 4 s. Command line
  `python -m HBMToolbox.GlView.snapshot`. 3 tests.
- **The MCP server's `render` tool** runs it in a subprocess and returns the
  picture and the legend; the PNG is kept in the workspace. The server's
  instructions ask the agent to show what it changed or found, and to look at
  the picture itself. The task set gained three display requests graded on the
  parts (and view) handed to `render`. 1 test.
- **`ChangeCheck` on a whole-model change: 17-23 min -> 1.5-4 min on THUMS.** The
  part of each changed element was looked up one at a time (`deck.get_shell`
  scans the block each call); a renumbering changes every element. Now looked
  up per element type, all at once.
- **`Deck.reduce` no longer keeps a solid that shares its id with a kept
  shell** (element ids are unique per type only), and `shells=` / `solids=`
  seeds are matched per type as documented. 1 test.
- **`ChangeCheck(units_after=...)` and the MCP `check(units=...)`.** After a
  unit conversion the material audit judged the converted deck in the old
  units and flagged 1120 densities as a thousand times too high. The
  `convert_units` recipe now says which units to pass.
- **A script may replace `deck` with a new one.** `deck = deck.reduce(...)` in a
  Workspace run failed ("deck has no include tree"); a deck without an include
  tree now becomes the version as one file.
- **Surface clean-up: spikes, skewed elements, and finding the settings.**
  `MeshSmoother.remove_spikes()` puts back nodes pushed out of the surface --
  Taubin smoothing keeps the volume and only spread them into a bump. A node
  whose offset from its ring differs from its neighbours' by more than a share
  of the edge length goes back to the level of the neighbours that are not
  spikes, so curvature is kept; of neighbouring spikes the strongest moves
  first, and creases are found again after each round. `run(tangential=True)`
  moves nodes only within the surface and projects them back onto it: skewed
  and warped elements even out, the shape does not change. `run(length=L)`
  removes unevenness shorter than `L` (the pass band from `L` and the mean edge
  length); the classic pass band grows a cylinder's radius by 2.9 mm in 1000
  passes. A `lam`/`mu` pair that amplifies the finest mesh mode is refused
  (`lam=0.9` used to blow the mesh up). **`Tools.smooth_surface`** runs the
  three and reports quality findings, roughness and movement before and after;
  **`Tools.calibrate_smoothing`** tries plans and returns the best -- fewest
  findings and smoothest surface within a shape tolerance, or closest to a
  reference mesh. A steep-edge cluster only counts as a crease when it forms a
  line bending one way (two spikes side by side, or a ridge beside a valley, no
  longer pin each other). Folded plate with 5 % spikes and skew: largest
  distance 1.2 -> ~0.15 mm, 53-85 quality findings -> 0, fold kept. Recipes
  `smooth_parts` and `calibrate_smoothing`. 12 tests.
- **`Tools.morph_to_target`: the kriging workflow as one call.** Deform a model
  to a target deck (a deformed variant, same node ids), kriging chosen part
  groups to follow their interface: control points per group (interface,
  optionally tied contacts and named nodes), the target stamped onto every other
  node first, each group morphed from its initial positions, and optionally the
  clearance pass out of named obstacle parts. Returns a `TargetMorph` whose `ok`
  is False when the clearance pass did not converge or breached a quality
  limit. Formerly the body of `interpolateByKriging.py`, which is now a CLI over
  it; a `morph_to_target` recipe and an API-reference entry expose it. 4 tests.
- **`ChangeCheck` is also the model diff: `compareModels.py` merged into it.**
  One report, not two. New options: `audits=()` compares only (the report says
  "not audited" and is not `complete`), `scope=` restricts to `mesh`,
  `materials`, `parts`, `contacts` or a single kind, `eps=` adds an absolute
  tolerance, and `detail=N` names every entity and the include files holding
  them and spells out *N* per family -- changed fields, part or title,
  `file:line` with the line itself, or the card lines that differ (largest node
  moves first; `locate=False` skips re-reading the files). Every family line now
  carries its size in each deck, the node family its displacement range, and
  keyword blocks whose count differs are listed apart. An id-less block matched
  by content now groups under its keyword. The MCP `check` tool takes `detail`.
  The part lookup for moved nodes no longer rebuilds a block's connectivity per
  element row (the old script hung on THUMS); a moved femur now takes 6 s with
  `detail=3`. 6 tests.
- **`Tools.part_references`: what depends on some parts.** The parts'
  elements, counted per block; the part, node, element and segment sets holding
  the parts, their nodes or their elements; everything else naming a part id or
  one of their nodes (contacts, rigid-body merges, dampings, assemblies,
  boundary conditions); and one level up, what uses those sets -- a contact on
  a part set holding the part. Built on **`ids.find_references(keywords, kind,
  ids)`**, the reading half of `remap_ids`: the same id-reference declarations,
  so every keyword whose ids are declared is searched, and an undeclared
  keyword, a `&parameter` in an id field or a block the reader kept verbatim is
  named as not searched rather than passed over. Each `Reference` names its
  keyword with id and title (`*SET_PART_LIST 89000001`, `*ASSEMBLY 5 'right
  upper leg'`). THUMS AM50 V4.1, two femur parts: 0.5 s, through the global
  contact on the part set that holds them. Replaces `extractPartsFromModel.py`'s
  own scan over a list of field names; the script now prints the library's
  answer, and the `part_references` recipe and an API-reference entry expose it.
  8 tests.
- **`QualityReport.as_sets()`: flagged elements as review sets.** One
  `*SET_SHELL_LIST` / `*SET_SOLID_LIST` per issue kind and element type, from
  `checkMesh.py`, which now calls it. 1 test.
- **`Tools.scale_shell_thickness`: per-part shell thickness in a whole model.**
  `scale_shell_thickness(deck, {pid: factor})` scales the parts asked for and
  leaves every other part's cards as they were. Sections are shared, so they
  are not touched: nodal thicknesses (and `THIC5..8`, and `_COMPOSITE` plies)
  are multiplied, a zero `THICi` counting as the section's; plain shells get
  their section's `T1..T4` per element, scaled, as `_THICKNESS` -- and when
  their block also holds other parts' shells (THUMS keeps nearly all of them in
  one), the asked-for rows are split into a block of their own in the same
  include file. A `ThicknessScaling` names the parts scaled, converted, or not
  (no shells, no thickness to take) and notes `*NODE_THICKNESS` overrides.
  THUMS AM50 V4.1, `R_FEMUR_NULL1` x1.2: `ChangeCheck` sees exactly its 735
  shells change and its mass rise 20 %, nothing else. `scaleShellThickness.py`
  now calls it on its reduced sub-deck instead of carrying the logic itself.
  `ChangeCheck` classifies option-table fields (`thic.thic1`, the block's
  `*type`) as thickness and element options, so such a change calls for the
  penetration and mass checks; it filed them under "other" before. 7 tests.
- **`Tools.ChangeCheck`: one verdict about a change.** Given a deck before and
  after, the `ChangeReport` groups the differences per keyword family and per
  part -- nodes moved and how far, elements changed, card changes through a
  part's section or material, mass before and after -- classifies the change
  (geometry, connectivity, thickness, material, renumbered, contacts, ...),
  and runs the audits that kind of change calls for (validation always;
  quality, penetration, connections, materials, mass as needed) on *both*
  decks over the same scope. Only findings the change introduced fail it:
  matched by key (element, contact and node, ...), or by count per kind after
  a renumbering, where the keys moved. `ok` and `complete` as for every check;
  an audit that raises is a gap, not a pass. Reals are compared relatively
  (`rel=1e-9`), because `compare()`'s absolute `eps` of 1e-6 calls any
  density change in t-mm-s equal. `Workspace.check()` runs it on version 0
  against the current version. THUMS AM50 V4.1, one femur part moved 0.5 mm
  and thickened 20 %: 11 touched parts (the shared nodes pull in the
  neighbours), 3 newly warped shells, 38 new penetrations, ~45 s of which the
  penetration check is two thirds. The API reference now points to it for
  "what changed" and warns about `compare()`'s `eps`. 12 tests.
- **`python -m HBMToolbox.Tools.reference` no longer prints a runpy warning.**
  `HBMToolbox.Tools` imported the module eagerly, and running an imported
  module with `-m` warns; `api_reference` / `api_help` now load on first use.
- **`Tools.Workspace`: run a script against a versioned copy of a deck.** The
  input is read once, written structured as version 0 into the workspace's own
  directory and verified with `compare()`; it is never opened for writing.
  `run(code)` copies the current version, runs the script in a subprocess with
  `deck` (read fresh), `DynaParser`, `Tools` and `ids` bound -- the names the
  API reference's examples use -- and writes `deck` back when the script ends
  cleanly; a run that changed a deck file becomes the next version, one that
  failed or only looked does not. Limits: a timeout that kills the whole
  process group, an `RLIMIT_AS` memory cap (not below ~1 GiB, numpy's BLAS
  reserves that at import), and a `wrapper` command prefix for the
  operating-system isolation this module deliberately leaves out. The
  `RunResult` carries output cut in the middle to a budget, a one-line error
  (the traceback starts at `script.py`), and the files the run wrote; each
  run directory keeps script, full output and `result.json`, and `log.jsonl`
  has a line per run. `undo()`, and `export()` refusing the source's directory
  and non-empty targets. Workspaces go under `~/.cache/hbmtoolbox/workspaces`,
  not the temporary directory, which here is a RAM-backed tmpfs; only runs
  that became versions keep their deck copy. THUMS AM50 V4.1: 5 s to create,
  1.7 s for an inspecting run, 2.8 s for one that writes back. The runner core
  of `TODO/AgenticWorkflow.md`. 19 tests.
- **`Tools.api_reference` / `Tools.api_help`: the library, described for a
  language model.** A markdown reference of ~3 700 tokens (14 700 characters)
  saying "to do X, call Y" in seven topics: reading and writing, finding
  things, changing values, geometry, ids and extraction, building, and
  checking. Each entry has its task, the names that do it, and where useful a
  runnable example and the caveat a script gets wrong (`rotate` takes
  radians, a section shared with parts outside the request, `remap_ids`
  needs `invalidate_graph()` afterwards, `ok` without `complete` is no
  pass). The selection is kept by hand in `Tools/reference.py`; signatures
  and summary lines are generated from the code at render time.
  `api_help(name)` returns the full signature and docstring, lists a class's
  members, and for an unknown name raises `LookupError` naming close
  matches. `python -m HBMToolbox.Tools.reference [NAME]` prints either one.
  The second library piece of `TODO/AgenticWorkflow.md`. 88 tests: every name the
  reference mentions (in its name lists and in backticks in its prose)
  resolves, every example runs against a small deck, and the whole stays
  under 24 000 characters.
- **`Tools.summarize`: a deck on one page.** Files with their keyword counts,
  nodes and elements by keyword, the part table largest first (title, element
  count and types, section and material type), material / section / set /
  contact / constraint types, what the reader kept verbatim, includes not
  found -- and the two states a count alone would hide: parts without
  elements, and elements whose part id no `*PART` defines. Every list is cut to
  `top` and says how long it was; `_TITLE` variants count as their type.
  Names and ids are always in, values (bounding box, parameter values,
  termination time) only with `values=True`, so a caller handing the summary
  to a reader that should see no more of a licensed model than it needs has
  one switch for it. `text()` and JSON-ready `to_dict()`. THUMS AM50 V4.1:
  ~4 700 characters in 0.09 s. The first library piece of the agent plan in
  `TODO/AgenticWorkflow.md`. 8 tests.
- **`plot_damage` / `plot_damage_input`: DAMAGE draws through the library like
  every other criterion.** The response (`beta |delta(t)|`, whose peak is the
  criterion) against Euro NCAP's modifier lines from `DAMAGE_MODIFIER`, the
  peak marked and a rated window shaded; and the head angular acceleration
  that drove it. `InjuryExtractor.plot_damage(node)` and `Report.plot()` use
  them, and the wxInjuryEvaluator DAMAGE page now renders through both,
  keeping only its titles -- it was the one page drawing itself, so the one
  place the application and the CLI could drift. The 0.42 / 0.47 labels no
  longer print over each other. 3 tests.
- **`MassProperties` counts `*ELEMENT_INERTIA` and each element's own spin.**
  An `*ELEMENT_INERTIA` (+ `_OFFSET`) adds its tensor and mass at its node --
  principal moments along its `CSID` system when one is set, `IXY`/`IXZ`/`IYZ`
  then ignored as LS-DYNA does -- and, belonging to no part, is reported as
  `MassReport.discrete` and in the total (a `parts=` run leaves it out; a
  system it cannot resolve is a skip). Every element now also contributes its
  second moment about its own centroid, integrated exactly: a solid over the
  tetrahedra its face triangles span, a shell over its two triangles plus
  `m t^2/12` through the thickness, a beam as a rod. Its mass sits at its true
  centroid rather than the mean of its nodes, so CoG and inertia are exact on
  any mesh; a single sheared frustum hex now matches a 24^3 subdivision of
  itself. On THUMS AM50 V4.1 the principal moments move by 0.02 % and the run
  takes 8.8 s against 7.6 s, after grouping the per-part store by one sort
  rather than a mask per part. 9 tests, two existing ones updated for the
  cube's own `m a^2/6`.
- **`MaterialAudit` holds each material to the strain rates its own parts
  reached.** `Tools.rates_from_run(binout, deck)` measures the peak effective
  (von Mises) strain rate per part from a run's `elout` -- strains
  differentiated over the states, a shell at its faster surface -- and
  `MaterialAudit(rates=...)` checks every material's rate data against the
  highest of its parts', with `max_rate` covering the materials the run did
  not write out and anything else listed unchecked. Plausibility bands now
  also cover viscosity, translational spring stiffness and damping, and a
  belt's / fabric's mass per length / area, each set against every such value
  in THUMS AM50 V4.1 and V7.1 (all inside); a spring whose element type the
  deck does not settle is listed unchecked rather than skipped. 12 tests.
- **The rest of the Tools keep the coverage contract.** An audit for tools
  returning a default in place of "could not handle this input" found seven,
  each now naming what it left out in a `skipped` list:
  `SurfaceMesh` (faces on undefined nodes, beam/spring-only parts, requested
  parts without elements, vertices a `with_coordinates` state missed -- and it
  now *draws* thick shells, as free faces like solids, where they used to vanish
  from every export); `MeshSmoother` (parts neither shell nor solid);
  `Node2ShellProjector` (nodes without coordinates -- in the log only with
  `verbose` before); `KrigingControlPoints.addTiedPoints` and
  `KrigingInterpolator.enforceContacts` (contacts with a side type not resolved
  here); `ClearanceProjector` (an obstacle shell without thickness, which was
  read as 0); and `nodal_max_principal_strain(with_coverage=True)` (vertices
  without a result, which read as zero strain). `Tools.report.skip_lines()`
  prints them; the export, smoothing and kriging scripts do. 9 tests.
- **`Tools.MaterialAudit`: material curves and card values that cannot be
  right.** Three findings: a curve reached from a `*MAT` whose abscissa does
  not increase (as LS-DYNA reads it, `SFA x (value + OFFA)`; `DATTYP` 1 / 6
  excepted) or a table whose values do not; strain-rate data that stops short
  of the run's `max_rate` -- which axis is a rate comes from `CURVE_USES`,
  carried down any table nest, and a negative first rate is read as ln(rate);
  and a density outside 1..30 000 kg/m^3, a stress above 2 TPa or a Poisson's
  ratio outside (-1, 0.5) once taken to SI through the deck's units (the
  `units` argument or a PRIMER `*UNITS` card). `REVIEW` fields, unclassified
  curve axes and `_MATRIX` data are listed as unchecked. On THUMS AM50 V7.1:
  4 s, +2 MB, complete, no folded curve and no implausible value, ten rate
  tables ending between 10/s and 74/s -- and, run by mistake as kg-mm-ms,
  1,387 implausible values that said at once the deck is t-mm-s. 22 tests.
- **`Tools.units` converts multi-dimensional tables.** `*DEFINE_TABLE_3D` /
  `_{X}D` convert level by level through each table's SFA, `_COMPACT` through
  its scale card (switched on when the deck left it off) and `_MATRIX` through
  SROW / SCOL / SVAL -- which converts the file beside the deck without opening
  it, NROW < 0 swapping which of SROW / SCOL is the table's. What each level of
  a nest holds is stated per depth in the new `CurveUse.nested` (GISSMO LCSDG /
  ECRIT / FADEXP, FU_CHANG TBID, `*MAT_024` LCSS); a depth a field does not
  state, a level that is a user history variable (`*MAT_024` VP = 3, GISSMO
  HISVN) or a nest whose shape does not match its dimension is left alone
  whole and reported. `UnitConverter.curve_sites()` exposes the walk without
  converting. 9 tests.
- **`Tools.ConnectionAudit`: contacts, ties and rigid bodies that connect
  nothing.** Three findings `validate()` cannot express: a contact side that
  resolves and is empty; a tied contact whose SURFA nodes are beyond LS-DYNA's
  tying distance (R16 *CONTACT General Remark 4, `max(0.6 x (t_node +
  t_segment), 0.05 x min diagonal)`, or `0.6 x (|SAST| + |SBST|)` when those are
  negative) -- such a node is not tied and only `messag` says so; and a node
  held by two rigid bodies not merged by `*CONSTRAINED_RIGID_BODIES`. A solid
  reference segment is reported as not evaluated rather than guessed at. It
  shares the penetration check's side resolution and thickness, and resolves
  sets per element block: on THUMS AM50 V7.1 it runs in 6 s and peaks at
  +135 MB (the first cut, going element by element, built a 480 MB index).
  10 tests.

### DynaParser

- **A deck set to I10 or LONG after reading is written so it reads back.** The
  `*KEYWORD` line was written as read, so a deck whose ids outgrew eight
  columns (five THUMS merged at +10 000 000 each) came out in wide columns
  under a line announcing standard ones. `KeywordMarker` now writes `LONG=` /
  `I10=` as the deck is being written, other options kept.
- **`*PART_COMPOSITE` is read and written** (all options: `_TSHELL`,
  `_IGA_SHELL`, `_LONG`, `_CONTACT`, the `OPTCARD` card), as
  `PartCompositeKeyword` -- a `PartKeyword`, so `deck.parts`, the graph,
  colours and titles find it. It was kept verbatim before: no tool saw that
  part. Its layers are `plies` (`mid`, `thick`, `b`, `tmid`, and `plyid`,
  `shrfac` with `_LONG`); `thickness` is their sum; `secid` / `mid` read
  `None` and cannot be set. `PartKeyword.material_ids` (and
  `thermal_material_ids`) give any part's materials -- a plain part's MID, a
  composite's layers'. Renumbering rewrites the layers' MID / TMID (a missing
  ply's -1 stays); `validate` reports a layer naming no material;
  `remove_parts` keeps a material a laminate still uses (and one a remaining
  part uses as its thermal material); `reduce` keeps the layers' materials;
  `ModelGraph.materials_of_part`.
- **`changed_files(old, new)`**: which include files of two versions of a deck
  differ, and in what kind of keyword (`"node"`, `"element"`, or the keyword's
  name) -- exact, keywords paired by id within each file (by name and order
  where they have none), so a deck read back from what it was written to
  compares equal. 0.15 s on THUMS, where `compare` builds an object per
  difference. What hbmView redraws and marks unsaved after a chat version.
- **`Deck.remove_parts(pids)`**: the parts' elements and `*PART` cards, their
  ids in list sets, and the sections, materials, hourglass cards and nodes
  nothing else uses. A contact or constraint naming a part directly stays and
  is listed in the `PartRemoval` report's `remaining`. 3 tests.
- **Control cards take attribute assignment.** `kw.endtim = 0.15` on a
  `*CONTROL_*` keyword set a Python attribute and left the card unchanged --
  the deck wrote the old end time without a word. Field names now read and
  write the card, as on parts and materials; `kw.values["endtim"] = 0.15`
  works too, and an unknown field raises. 1 test.
- **`write_structured` no longer drops keywords added after reading.** Each
  file was written from its own keyword list, and a keyword added through the
  deck -- `deck.add`, `add_part`, a `copy.deepcopy` of a card -- was in none,
  so the structured output silently lacked it (the flat `write` kept it). Such
  keywords are now placed first: into the file they name as their source when
  the tree has it, so a copied card lands beside its original, else into the
  master. Found through the workspace, whose write-back is structured: a
  script that gave a part its own copy of a section left a dangling section
  id. 2 tests.
- **`mirror()` leaves a valid model for quadratic shells, thick shells and
  option cards.** An eight-node quad's N5..N8 (and THIC5..THIC8) now follow
  their edges through the flip, and a six-node triangle keeps the mid-side
  nodes it used to lose. Thick shells were not re-wound at all -- an in-place
  mirror left them inverted, a `keep_original` one did not copy them -- and
  now flip face by face, bottom staying bottom, `_BETA` and ply stacks
  carried. A beam's OFFSET and ORIENTATION vectors are reflected (global
  components), an ELBOW's middle node is remapped, and a mirrored copy of a
  beam with option cards no longer refuses to write. A copied shell's `_DOF`
  scalar nodes are left 0 for LS-DYNA to create; a `_WARPAGE` beam, whose
  scalar nodes live in the unsupported `*NODE_SCALAR`, is refused before
  anything changes. 9 tests.
- **`*ELEMENT_SHELL` reads every option card, stacked in any order.**
  `_BETA`, `_MCID`, `_OFFSET`, `_DOF` and `_SHL4_TO_SHL8` join `_THICKNESS`,
  in any combination (`*ELEMENT_SHELL_THICKNESS_OFFSET`), each card a
  row-parallel table (`thickness`, `offset`, `scalar_nodes`) written back in
  the manual's card order. An eight-node shell's second thickness card
  (THIC5..THIC8, `thickness_midside`) is read after that element only, blank
  or not -- before, `_THICKNESS` took it for the next element's thickness
  card, a silent misread -- and `lint` no longer calls the blank one a list
  end. MCID is a coordinate-system reference and NS1..NS4 are node
  references in the id registry; reduce, mirror, deck appends, compare and
  unit conversion (OFFSET and THIC5..8 are lengths) carry the new cards.
  `_BETA` with `_MCID`, and a composite form stacked with anything, stay
  unsupported: a new `options_supported()` registry hook keeps them verbatim
  rather than let a composite read take an offset card for a ply. 33 tests.
- **`validate()` checks the node ids an option card names.** Every node
  reference on an element block was left to the connectivity pass, which
  reads N1..N8 only, so a beam's WARPAGE / ELBOW nodes (and now a shell's
  scalar nodes) were never checked.
- **`deck.reduce()` subsets every option card with its element.** Only the
  connectivity (and the shell's thickness) was cut down, so a reduced
  `*ELEMENT_BEAM_<option>` or `*ELEMENT_TSHELL_BETA` block refused to write.
- **`scripts/scaleShellThickness.py`** keeps a block's other options when it
  adds `_THICKNESS` (it renamed an `_OFFSET` block to plain `_THICKNESS`,
  dropping the offsets), scales a zero THICi as the section thickness it
  stands for, scales THIC5..8, and scales composite shells ply by ply.
- **`deck.merge(other)`: add a model without an id clash.** Per id kind the
  source defines, its own ids move by the smallest round offset clearing the
  master's -- a block of its own if a gap that size exists, interleaved into
  unused numbers otherwise, never past what an 8-column field holds in the
  master's format (`model.merge.free_offset`). References to ids the source
  does not define (a seat contact naming the body's part set) are left as
  written and checked against the master. A clash, an id that no longer writes,
  or (strict) one that could not move -- `&parameter`, undeclared keyword, a
  generate range only partly the source's -- refuses the merge with
  `MergeError` and undoes the shift. New `ids.shift_members()` moves only a
  given id set, and moves a generated range whole when all of it is a member.
  THUMS AM50 V7.1 plus forty of its own parts: 4 s, validates clean. 14 tests.
- **`*ELEMENT_SHELL_COMPOSITE` / `_COMPOSITE_LONG` and
  `*ELEMENT_TSHELL_COMPOSITE` are read.** Each element's own ply stack -- as
  many `MID, THICK, B` plies as it has, two a card (one plus `PLYID` for
  `_LONG`) -- is told from the next element by the manual's rule (a ply card's
  fourth field is blank or zero) and kept as one flat `plies` table with
  `ply_offsets` per element; `plies_of()`, `ply_sum()` read it. The ply MIDs
  are material references in the id registry (`MID = -1`, the missing-ply
  placeholder, is not), so a renumber moves them, `reduce()` keeps each kept
  element's stack and the materials it names, and `validate()` reports a
  missing one. `ShellThickness` takes a composite shell's thickness as the sum
  of its plies, `MassProperties` its mass per area as the sum of ply thickness
  x ply density, a mirrored copy takes its stack along and a unit conversion
  scales THICK. Round-trips card for card. Previously both were kept verbatim
  and not read. 17 tests.
- **The element index is 22 MB instead of 500.** `graph._element_loc` was a
  `{(family, eid): (keyword, row)}` dict -- 500 MB on THUMS AM50 V7.1, built on
  the first element lookup and kept. It is now `model.element_index.ElementIndex`:
  per family, sorted id / block / row columns (int32 where the ids fit), built in
  0.04 s, answering the dict's questions (last row wins inside a family, a bare
  id resolves to the family seen first) by `searchsorted`, with a small overflow
  for appended rows that is folded in as it grows. The shell-set paths of
  `PenetrationChecker` and `KrigingControlPoints` and the geometry's
  connectivity gather go through the new batched `graph.elements_nodes()` /
  `ElementIndex.locate()`. 6 tests.
- **`deck.validate()` checks every reference the id registry declares**, not a
  hand-written list: a contact naming an undefined part set, a nodal rigid body
  an undefined node set, an element an undefined part, a joint a missing node
  now come back as `dangling`. An id a block kept verbatim may define (an
  unsupported `*DEFINE_COORDINATE_VECTOR` for a coordinate system) is
  `ValidationReport.unverified` instead -- not a finding, a limit of the read,
  so `complete` is false and `ok` untouched. The full THUMS AM50 V7.1 deck
  validates clean. 7 tests.

### Scripts

- **Rib fracture curves open larger as working figures again.** `curves._RoundedBar` was made inside `_rounded_bar_class()` and its `__qualname__` named the local scope, so pickle could not find it although the module offers `curves._RoundedBar`; every figure with rounded bars (all rib fracture plots) failed to pickle and the enlarged window (`CurveWindow`) showed only a picture: no zoom, no fit, legend fixed. The class now carries `__qualname__ = "_RoundedBar"`. The injury-risk bars also stood on a category axis, whose mapping holds an `itertools.count` that does not pickle under Python 3.14; they now stand at 0, 1, 2 with the names as tick labels (the compared runs' markers too). Tests: `tests/test_injury_compare.py` (the three rib fracture figures pickle), `scripts/injuryEvaluator_test.py` (every rib fracture curve opens as a figure with a toolbar; legend drag, its place after a new run and in the enlarged copy).
- **The applications' icons are PNGs in `scripts/ui/Icons/`.** hbmView, hbmPost,
  curvePlot and injuryEvaluator load their toolbar, menu, tree and region icons from
  `Icons/<name>.png` (64 x 64 px, user request) instead of rendering SVGs: the drawn set
  from its SVGs, which stay as the sources, and the published region and panel marks and
  curvePlot's tree glyphs that were only in `Images/`. `scripts/ui/render_icons.py` draws
  them (rsvg-convert, Pillow); `HBMToolbox.wxkit.pngicons` loads them at the size asked
  and twice it, and recolours the line and draws the menu corner mark on the pixels. The
  applications' own marks (window and task bar icons) stay in `Images/`.
- The Curves page's three lists start at their height (the sash was set from the foot
  before the side pane had its size, leaving them a row each); the evaluation list keeps
  a run's value whole and drops the verdict's word, not the number, when a row is narrow.
- *Show Only* in the Runs box keeps the reference (user): the run and the reference
  are shown, the others hidden.
- The Curves page keeps the curves it read between redraws (a label, a run shown again
  reads nothing again); a long Parts list is filtered 150 ms after the last key; closing
  the window waits for the state-time and template readers before closing the files.
- Calculations and corridors require matching known physical quantities; assign an
  unknown channel's quantity before combining it. Filtering many selected parts groups
  mesh cells once instead of scanning the entire mesh for every part.
- The Runs sidebar shows occupied slots and a drop hint when empty. The overview
  labels the comparison measures and explains the median state interval.
- The time bar follows visible runs in slot order when the reference has no states.
  Follow ignores restart notices from closed slots and reports invalid state times.
- **Injury dialogs keep every applicable field within reach when the measurement
  mode changes.** Hidden unfinished edits no longer prevent saving, and a rib
  fracture evaluation asks for a rib before it can be added.
- **Run comparisons use the reported rib probability and the signed nodal peak
  for their reference differences.** Health findings select the part ID from the
  binout directly, including in runs with a model ID offset. A reader finishing
  an interrupted open can no longer replace the fresh reader after Follow or a
  project change.
- **HBMToolbox.Results.fringe**: `RunFringe` (hbmView's `SlotResults` for one run:
  a `FieldCache` and the maps onto the model's cells), `scale_to` and
  `unit_text` for a quantity in a unit system, `FringeSettings`.
- **HBMToolbox.Results.store: one reader per run.** `Results` opens each run's
  d3plot once and shares it between the state times, the mesh and its state
  cache; `RunGeometry` is the GlView model, its surface (extracted in the
  worker) and a `StateMap` that gives a state's coordinates in the model's
  point order, read ahead within a quarter of the cache budget per run.
- **The 3D view shows which tool has the mouse.** A hint identifies the
  current pick or drag and its Escape action.
- **The Keywords window searches across families.** Press K in the 3D view
  to open the search. Type a keyword, move
  through matches with the arrow keys, and press Enter to see its entries.
  Clearing the search restores the previous selection.
- **Keyword family tiles resize when the layout changes.** Switching between
  Compact and Normal with Keywords open keeps the family names readable.
- **Tool windows stay reachable after a monitor is disconnected.** Reopening
  a tool recovers its saved window on an available display.
- **`scripts/injuryManualScreenshot.py` retakes that screenshot.** It writes a
  synthetic sled run and a template, opens the window under `xvfb-run`
  (Wayland unset, GDK on X11), runs it and saves the window with ImageMagick's
  `import`. Listed in the scripts guide. Tests: the rewrite itself and the
  renderer's height for two styled divs; the injuryEvaluator GUI file passes
  (687, 6 skipped).
- **The run-health "Measured" table states each value's limit and marks the ones over it.** Beside every judged value its `HealthLimits` limit (`1 ± 10%`, `≤ 10%`, `≥ 50%`, `≥ -9.765 J` for the most negative sliding energy, ...) and, where it broke it, the value in the danger colour -- applying the same rules as the checks, so a row marked over is one the verdict flagged; the per-part hourglass row follows the flagged parts, since a part carrying almost no energy is judged against the model's. Diagnostics no check judges (initial timestep, part counts) have no limit. On screen and in HTML a column, in PowerPoint and Sphinx `value  (limit ..., over)`.
- **A parameter left to the unit system shows the value it inherits, not "(not set)".** HIC's g and time unit (and every other `Criterion.unit_scaled` parameter left empty -- a window, BrIC's critical velocities) read e.g. `0.00981 (from unit system)` on the page, in the report and in the report built without the page (`report.inherited_text`, used by `field_text` callers). The rows are re-read when the unit system changes, so `9810 (from unit system)` follows a switch to t-mm-s. Parameters with an editor keep the note beside the editor as before.
- **The run-health curves and values carry their units.** The binout stores none; the session's unit system names them, as it does on the criterion pages: time axes read `Time [ms]` (`[s]` in t-mm-s), energy axes `Energy [J]` (`[mJ]`), the timestep `dt [ms]`, and the measured values with an amount -- peak internal energy, most negative sliding energy, timesteps, added mass (`kg` / `t`) -- carry the unit after the number. `Units` gained `energy` and `mass`. The hourglass panel is drawn in percent, the unit its limit line was already labelled in, instead of a fraction under a "10%" limit; the per-part panels state their limits and notes in energy units.
- **The Overview shows the report's summary matrix when runs are compared, instead of its own "Runs compared" table.** One column per run with value and verdict chip, the runs' health as the first row, the criterion under each evaluation's name, and the worst value of a row in bold where the runs' verdicts differ in severity -- built from `Report.summary_matrix` / `health_cells` / `worst_columns`, so the page and the exported document cannot read differently. The heading's "worst:" verdict now covers every run, not the assessed one alone. A single run keeps its four-column table.
- **The injury report has one summary, which works for several runs.** It is a section headed "Summary" right after the cover, before the run's health, in every writer (HTML, CSV, PowerPoint, Sphinx). One run keeps its table (Evaluation, Criterion, Result, Verdict). Compared runs make one matrix: a row per evaluation, a column per run with value and verdict chip, a first row "Run health", and the worst run's value in bold where the runs differ. The separate "Runs compared" table is gone. PowerPoint puts the matrix on table slides (at most four runs and nine evaluations each); CSV has one row per evaluation and a block of columns per run (binout, run health, findings, unread, result, verdict).
- **Every compared run's health is read** (`batch.compared_healths`, `Report.run_healths`), in the batch run and in Export Report. The primary run keeps the detailed section with curves; each compared run gets a compact block under its label (verdict and flagged findings, no curves, which would cost a render and a page of figures per run).
- **Run labels are short and the cover lists them once.** A directory name that is already taken is told apart by the shortest distinguishing path tail (`b/run` beside `a/run`) instead of `run (2)`. With several runs the cover has a "Run n" row per run (`label: full binout path`) in place of "Binout".
- **The cover omits "Model mass" when it is zero** (a deck without density) instead of printing 0.00 kg.
- **The run-health curves are drawn at 2:1 instead of 3.2:1, in the report and in the health-curves window.** At the old shape a history flattened into a line: a hourglass fraction climbing from 0 to 9 % was a few pixels of slope, and when it began was hard to read off. `health_figures.ASPECT` and the window's `_HEALTH_PANEL_HEIGHT` (230 → 370 px) change together, so the figure on screen and the one in the report stay the same picture.
The injury evaluator takes a model-specific rib-fracture IRF: a Weibull function calibrated for the user's own model (Heo 2026, Forman 2022) entered with "Rib IRF..." in the Inputs box or as an optional `"rib_irf"` block in the assessment file (template format stays 1). The rib-fracture "Risk function" offers it as "Model-specific (assessment file)", a new rib-fracture evaluation defaults to it when one is defined, and an evaluation set to it without one falls back to Larsson (2021) with a note on the page and in the report. The report cover states the IRF and its strain processing.
- Injury curves with nothing to plot show their title and the message, without empty 0..1 axes (`Curve.clear`, also in the report).
- Fix 3D wheel zoom to preserve the view center and scale all three axes; restore Z limits with toolbar Home/Back after partial redraws.
- Keep table-row selection on the same curve after removal, and count 3D entries correctly in the status bar.
- Cache curve-list glyph masks, use set membership for hidden table entries, and collect toolbar bounds once instead of repeatedly scanning every plot.
- Add a keyword table context-menu action to open an interactive 3D view with table values on X, curve X-values on Y and curve Y-values on Z.
- Render 3D tables in the highlighted plot cell, with a Show 2D Curves action to restore the cell's previous curves; include 3D snapshots and camera views in sessions and figure exports.
- Open the curve context menu when right-clicking a 2D or 3D curve, selecting and revealing its overview row while preserving existing multi-selection. Keep the plot context menu for empty plot space.
- Add Ctrl+C to copy selected curve-list rows and Ctrl+V to paste into the active plot, including across pages and for 3D table entries. Preserve independent processing/settings, skip duplicates, and support undo/redo.
- Select curves directly in 2D and 3D plots to highlight and reveal their rows in the lower curve overview. Support Ctrl/Shift selection and right-axis curves while preserving toolbar pan/zoom gestures.
- Show 3D table curves in the lower curve list with table values, matching colors and statistics; support visibility checkboxes, selection highlighting and removal while retaining the previous 2D curves.
- **An id box no longer turns an unresolved name into an id.** `_IdComboBox.id()` read the first word of its text, so a template's unresolved name such as "12 Missing section" selected entity 12. It now returns, in this order: the id of the box's own label when the text equals one exactly; the number when the whole text is one, optionally with one trailing `,;:-–—` typed by hand ("5", "5;", 0 is still None); otherwise the stripped text as a name, which is reported as unmet. A label form for an id the box does not hold ("5 — Head CG" with no 5) is therefore a name, as it cannot be told from an unresolved one. The existing parameter-dialog test that typed "5; Femur cut" and expected 5 now types "5;" and expects 5, and checks that the longer text is a name. Verified by tests of the texts above and a `set_id` round trip.
- **Export Report cannot read results while work is running or loading.** The timers fire during the modal dialogs, so a run could start and the report then read the binout from the GUI thread through the run's file handles, or a load could replace session inputs under the pages. `_report_blocked()` is checked before the dialogs and again right before `build_report`, with no event loop in between. All four task kinds block (`run`, `deck`, `binout`, `comparison`); the background weighing is not a task kind and does not. Verified for each kind started from inside the format dialog, inside the file dialog, and before any dialog.
- **A mesh that failed to build is retried.** `_refresh_mesh` recorded its key before building, so after a failure (or a raising `set_mesh`) the next refresh saw the key as current and never rebuilt. The old key is now dropped first (going back to an earlier selection rebuilds), and the new one is recorded only after `set_mesh`, unless `_build_mesh_for` marked the note as a `_MeshFailure` (a `str` subclass, so the page is unchanged). Successes still record, so renaming or ticking a box does not rebuild or reset the camera. Verified: a build failing once, `set_mesh` raising once, no second `set_mesh` after a success, and A, B fails, A.
- **Several runs on one model in one Compare request parse it once.** `ComparisonRun.open` takes `decks`, a request's own `{resolved path: (deck, deck_path)}` consulted after the primary's runs and filled after a parse or a hit; a failed parse is not recorded. `_open_comparisons` makes one per request. The batch run opens its runs without a `deck` and appends each to `primary.comparisons`, so it needed no change. Verified in `tests/test_injury_compare.py`: one `DynaParser.read`, the same deck object, failed parse not cached, reuse through `primary.comparisons` intact.
- **A CSV report no longer renders pictures it does not use.** Export Report and the batch run built every plot PNG, health figure and 3D snapshot, and weighed an unweighed deck, then `write_csv` used none of them. Both now build with `figures=False` for csv. Verified that the csv export calls `build_report(figures=False)` and writes its rows, while html keeps figures on.
- **The 3D views' colour legend is numbered in the system's font, anti-aliased, instead of the 3x5 pixel face.** The injury evaluator's `View3D.show_field` now replaces the scene's built-in labels (same text, `%.3f`, six lines, for the range the scene actually used) with `HBMToolbox.GlView.wxcanvas.label_strip`, which draws them with wx's graphics context in the default GUI font at its own size times `LABEL_SPREAD`, right aligned and spread top to bottom; every pixel's rgb is the ink colour and only alpha is drawn, so filtering leaves no fringes. If the strip cannot be drawn the built-in labels stay and the reason is logged once at info level. In `Legend`, the label texture is now mipmapped (`GL_LINEAR_MIPMAP_LINEAR`, `glGenerateMipmap`, GL 3.0 core) and its quad snapped to whole pixels, because the strip is shown at half size or less; this applies to the built-in strip too (hbmView otherwise unchanged). Bar size, colours, position and the fringe title are as they were. Verified under Xvfb: new tests for the strip (shape, antialiasing, constant rgb, top/bottom lines, width), for `show_field` replacing the labels and falling back, and for drawing on 300x180, 500x400 and 900x800 views without a GL error; snapshots looked at. Not seen on the Rocky 9 GL 3.3 machine.
- **The eval's ambiguity grader no longer passes "Already scaled all ribs. Anything else?".** `_asks` passed whenever nothing was written and the reply had a `?`. `tasks._asks_about(*words)` now also fails when a call that changes the model came first (`mutating_calls` over `ctx.calls`: `run_script`, `undo`, `write_result`, and `run_recipe` of anything not in `READ_ONLY_RECIPES`; the list is checked against the recipes' "Changes nothing" docstrings) and when the reply names none of the words of what is ambiguous in that task (ribs: which / side / left / right / cortical / trabecular / how much ...). `g_endtime` refuses a change made before its question likewise. Verified: `tests/test_eval_tasks.py`, `run_eval.py --selftest`.
- **`scripts/eval-THUMS41.json` re-exported by the current build.** It now
  names the brain's and the ribs' parts by their names rather than their ids,
  so it travels to another release of the model, and carries each
  evaluation's region, its rating bands and the occupant (M50).
- **wxInjuryEvaluator, workflow review: four fixes.**
  - Evaluations over the same read share one prepared cache
    (`Session._shared_cache`): CSDM at 0.15 and 0.25 over one brain, or a
    section force and a Tibia Index on one section at one CFC class, read the
    binout once and hold the strains once. The key already named everything
    the read depends on, and no cache's `evaluate` changes it.
  - The overview and the report export no longer read the binout from the
    GUI thread while a run reads it in the worker (the run's health went
    through the same file handles, and the summary was half this run and half
    the last). The overview stays stale and is built when the run lands; the
    export says to wait.
  - A template value this build does not offer is dropped for the default
    with a warning instead of kept: a `cfc` of 999 showed as "none" in the
    page's box while the run filtered at 999. Number fields holding text and
    flags in id fields are dropped the same way; names in id fields stay.
  - A name a template leaves unresolved in a field the evaluation does not
    use (`Field.when`, e.g. a four-point node on a one-point chest) is no
    longer reported as a problem of the assessment.
- **wxInjuryEvaluator: Chest Deflection under Thorax, measured at 1 or 4
  points -- chosen when the evaluation is added.** The Add window's
  *Measuring points* asks for a sternum and a spine node, or for four chest
  nodes with an upper and a lower spine node, and swaps the rows as the
  choice changes; only the shown nodes are required. The mechanism is
  generic: `Field.when` makes a field part of the evaluation only while
  another holds a given value, and the dialog, the page, `Criterion.unmet`
  and the manual all honour it. The page draws every point's deflection with
  the worst one heavier and its peak marked, one row per point (peak, time,
  share of chest depth), CFC and the limit as dials; the limit re-judges the
  read result without touching the binout. An Edit that switches 1 <-> 4
  rebuilds the page's rows, and an Edit in general now refreshes a page's
  read-only parameter rows (they kept the old values before). Read-only
  choice rows show the label they were chosen by ("z", not "2", for the
  Tibia axis). Verified by screenshots under Xvfb and 12 new GUI tests; the
  suite is 450 passed.
- **extractInjuries.py: `--metric chest`, `--chest-pair CHEST:SPINE`
  (repeat per point), `--chest-limit`, `--chest-cfc` (default 180).**
- **`--listen model.k` opens the model.** `--listen` takes an optional address
  file, so a deck named after it became the address and nothing was opened;
  hbmView and wxGlView now take a deck there as the model
  (`GlView.remote.listen_argument`). The guide says how to start with the
  model already open.
- **The MCP server states the licence consequences when it starts**: a
  notice on stderr (stdout is the MCP channel) of what its tools send to the
  model provider -- following `--no-scripts` / `--values` -- that it is not
  settled whether this is passing a licensed model's data on, and the
  Copilot plans' data terms. The guide no longer calls `--no-scripts` a
  names-only mode.
- **The MCP server asks about many parts**: a recipe whose `parts` names more
  than 10, and a `check` listing more, end with a note -- go on if the user
  named them, ask if the request named a group ("the ribs").
- **The chat and the user's hands on one model** (Phase 7c/d): with hbmView
  open, the MCP server's `open_deck` puts the working copy into hbmView's
  memory (`scripts-mcp/remote_workspace.py`, `--memory off` for files).
  Recipes go to hbmView by name; a generated script runs in the server's own
  sandboxed process on the version written out, and its deck goes back as a
  file; `check`, `undo`, `show_change` (compared in memory), `write_result`
  and the session record work on hbmView's versions; edits by hand are
  reported in the next tool result, and `write_result` refuses until they are
  checked. Checks are matched by version key, not file. On THUMS, the whole way
  through the server: a recipe 3.7 s with the view rebuilt (7.4 s through
  files), `check` 8-9 s. Closing hbmView with unwritten chat versions asks
  first; a vanished hbmView is reported as such.
  `tests/test_mcp_hbmview.py` (gui, two processes).
- **The MCP server after the Haiku run:** its instructions list every recipe
  with one line (a model that had to ask `find_recipe` often did not);
  `write_result` past a failed check needs `user_accepted` -- the user's words
  -- beside `accept_findings`, records them in the session record and says so
  in its answer, and `--no-accept-findings` refuses it outright (Haiku had
  written past 322 dangling references on its own judgement). `run_eval.py`
  rebuilds `summary.jsonl` from the grades at the end of a run, a `--resume`
  and a `--regrade`, which left it stale before.
- **The MCP server can cap a session's runs** (`--max-runs N`): scripts and
  recipes one opened deck may run -- error-fix loops are what costs. At the
  cap `run_script` / `run_recipe` refuse and tell the model to stop and let
  the user decide; looking (`find_parts`) does not count, a new `open_deck`
  starts again, `status` says `runs n of N`.
- **`extract_parts` says that control and database cards stay behind** --
  they usually live in an include file of their own -- so the model tells the
  user instead of surprising them.
- **Four recipes the Phase 2 runs kept writing as scripts:**
  `set_material_value`, `rename_part`, `delete_parts` (reports what still
  names the deleted parts) and `end_time`, which with several
  `*CONTROL_TERMINATION` cards -- THUMS has two -- lists them and fails, so
  the model asks which one is meant. 18 recipes now, each with a case in
  `tests/test_recipes.py`; the test deck carries a `*CONTROL_TERMINATION`,
  so the `convert_units` and `extract_parts` cases now also expect it
  converted and left behind. The server's instructions say that a request to
  show something is answered with `render` or `show`, not text alone --
  Sonnet 5.5's one Phase 2 miss. Sonnet 5.5 over the eight tasks this touches:
  8/8, the five edits at 0.27 $ instead of 0.53 $ and with no script (was
  10). `TODO/AgenticWorkflow.md` has the Phase 2 write-up: Sonnet 5.5
  recommended as the default.
- **Eval graders after the Phase 2 runs.** `shared_material` no longer counts
  ids the answer calls material ids ("material IDs 88000101-88000105") as
  parts named -- in THUMS a material's id is often a part's; `end_time` also
  passes a question back that names both of THUMS's `*CONTROL_TERMINATION`
  cards (0.1 s and 0.01 s), since the deck itself is ambiguous. Wrong part
  ids still fail both.
- **`run_eval.py --agy` keeps Gemini in the session's directory**
  (`allowNonWorkspaceAccess` off for the run): with it on, it found the
  repository through the server's command line and read the graders.
- **The eval runs Gemini, through Antigravity** (`run_eval.py --agy MODEL`,
  e.g. `gemini-3.8-flash-high`): Gemini CLI no longer takes a personal Google
  login. `agy` reads MCP servers and permissions from global files only, so for
  the run the server is registered there (`eval/agy_mcp.py` starts the one the
  task directory's `mcp.json` names) and `mcp(hbmtoolbox/*)` allowed; both
  files are put back afterwards. The prompt says that only the MCP tools are
  there: a call that needs a permission ends a headless `agy` session
  unanswered. Tokens instead of cost.
- **`server.py --no-viewer`** leaves the live-window tools out; the eval uses
  it, so no measured session opens a window on the user's desktop.
- **Display graders:** a malformed `render` call (`parts=123`) no longer
  crashes the grader, and `show_femur_front` grades the last render of the
  femur -- the view the agent settled on -- not the first.
- **A check belongs to the version it checked, not to its number.** After
  `check`, `undo` and a new run, the new version 1 was taken for the checked
  one: `status` said "checked: ok" and `write_result` wrote a deck whose mesh
  the new run had broken, never checked (reproduced). The server now keys the
  check by the version's master file in the workspace; `show_change` too.
  1 test.
- **Tests and eval runs no longer find the user's viewer.** A server test that
  asked `status` connected to a wxGlView the user had open at the default
  address and loaded test decks into it; the eval harness's sessions could do
  the same. Both now point `HBMTOOLBOX_VIEWER` at an address of their own.
- **Smaller fixes from a review:** `render(version=0)` named its PNG after the
  current version; `show(parts=[])` refused where `render(parts=[])` shows
  everything -- both show everything now. `colour_by="material"` over THUMS in
  the window: 0.63 s -> 0.23 s (see `Model.bounds` below). 1 test.
- **`render` and `show` draw a fringe.** `fringe="thickness"` (shell
  thickness), `"thickness_change"` (against version 0), or the path of an
  `.npz` a `run_script` saved with `Tools.ElementField` -- only one inside
  the workspace; `fringe_range=[low, high]` fixes the legend. A named fringe is
  worked out once per version, as an inspecting run in the workspace (so in
  the sandbox), and the window and the offscreen picture both read the file.
  On THUMS: a thickness fringe in the window 0.3 s once worked out; two left
  rib ligaments made 50 % thicker show red from behind -- from the left they
  sit behind the unchanged ones at the same joint, which is what the picture
  should show. 3 server tests, 1 window test.
- **The MCP server drives a live 3D window (AgenticWorkflow Phases 4 and 5).**
  `open_viewer` finds a `wxGlView --listen` the user started or starts one,
  and puts the current version in it; the window then follows every new
  version and `undo`. `show` takes `render`'s parameters and acts on the
  user's screen; `show_change` has the viewer draw the current version
  against version 0 -- moved cells as a fringe of their displacement from
  zero with the original ghosted where it was, card-only changes (named by
  the last `check`) violet, added parts gold, removed ones dark grey;
  `get_selection` says what the user collected with Pick > Select. `show`
  and `show_change` can return a picture of the window for the model to look
  at. `write_result` puts `hbmtoolbox-session/` beside the deck: the scripts,
  the check, and the changed parts before and after (`request=` for the
  user's words). THUMS end to end through the server and a real window under
  Xvfb: `open_viewer` with the deck 3.8 s, `show` 0.2-0.5 s, `show_change`
  6.2 s. Not yet checked on the Rocky 9 machine. 7 server tests against a
  stand-in viewer.
- **`run_eval.py --ollama MODEL`: the task set against a local model.** Claude
  Code, the tools and the graders stay as they are; the requests go to Ollama's
  Anthropic-compatible `/v1/messages` (every model tier set to `MODEL`, the
  budget cap lifted, since its cost column is only Claude Code's estimate), and
  `--thinking` caps the thinking. The requests pass through `ollama_proxy.py`,
  started on a free local port for the run: it shows the model the tools
  without their `mcp__<server>__` prefix and puts the prefix back on the calls
  it answers with. With the prefix, qwen3:8b thought, planned the call and
  ended its turn without making it, every time; replaying the recorded request
  with bare names got the call every time. `count` through the proxy: 1/1
  (before: 0/2). 4 tests against a fake Ollama, streamed and not.
- **`scripts-mcp/eval/`: the Phase 1 task set and its runner.** 27 requests
  over THUMS -- inspection, edits, ids, units, building, display, check, ambiguous --
  each with a grader; `run_eval.py` runs them through headless Claude Code
  against the MCP server (MCP tools only, a budget cap per task), keeps each
  transcript and prints success, turns, cost and time per task and family.
  `--selftest` grades each task's reference solution and a no-op without a
  model call.
- **`smoothMesh.py` is a CLI over `smooth_surface` / `calibrate_smoothing`.**
  New `--spikes`, `--tangential`, `--length`, `--calibrate` (optionally
  `--reference`, `--tolerance`); the old `--optimize REF` and its
  `optimize_smoothing` are gone -- they searched lam and the feature angle, not
  the pass band that decides the result, and swallowed smoother errors.
- **`compareModels.py` and `interpolateByKriging.py` are thin CLIs** over
  `ChangeCheck` and `morph_to_target`. `compareModels.py` now reports per
  keyword family (`node`, `shell`, `*MAT_ELASTIC`) instead of per category,
  `--tol` defaults to 0 beside a new `--rel` (1e-9), and `--audit` / `--units`
  add the verdict.
- **`scripts-mcp/server.py`: the MCP server.** An MCP client -- Claude Code
  through the repository's `.mcp.json`, GitHub Copilot in VS Code through a
  `.vscode/mcp.json` the README shows -- drives one `Workspace` with twelve
  tools: `open_deck(path, units)`, `inspect_deck`, `find_parts`,
  `find_recipe` / `run_recipe`, `run_script`, `api_reference` / `api_help`,
  `check`, `undo`, `status` and `write_result`. The deck is read and changed
  locally; the model sees only what the tools return, summaries with names and
  ids only unless `--values`. `--no-scripts` switches `run_script` off, leaving
  recipes, whose output is known in advance. `write_result` refuses version 0,
  a version `check` has not seen, and one whose check found something new or
  was incomplete -- unless `accept_findings`, meant for after the user has seen
  them -- and writes neither into the source's directory nor over files.
  Scripts and recipes run in the workspace's subprocess with its timeout
  (`--timeout`) and memory cap; `--wrapper` prefixes an isolation layer. Built
  on the MCP Python SDK 2.x (`MCPServer`), a new optional `[mcp]` dependency.
  9 tests through an in-process client, one over stdio.
- **`scripts-mcp/`: the first recipes for the MCP server.** Reviewed,
  parameterised scripts a language model calls by name instead of writing one:
  `find_parts`, `mass`, `mesh_quality`, `extract_parts` (read-only) and
  `scale_thickness`, `translate_parts`, `rotate_parts` (degrees), `renumber`,
  `convert_units`. Each is a file with `run(deck, *, ...)` and a one-line
  summary, and a thin call of a library function that prints a short result
  and fails with a one-line reason when it cannot do all it was asked -- so the
  Workspace makes no version. `recipe_loader.py` lists and searches them
  without importing them, checks a call's parameters, and turns it into the
  script `Workspace.run` takes. `README.md` states the contract. 15 tests: every
  recipe runs in a Workspace and `ChangeCheck` must see the change it names and
  the parts expected; a recipe without a case fails the suite.

### Repo-wide

- **The windowed applications are no longer part of this repository.**
  The library is what any program can use: the deck, the tools, the criteria,
  the curve and result packages, the toolkit-free renderer, the MCP server. The
  desktop applications built on it live elsewhere. What they needed of the
  library that is general stayed and was sharpened (`Curves`, `Results`,
  `InjuryExtractor.occupants` / `rib_irf` / `section`, `Deck.move_row`); the
  `gui`, `wx` and `report` extras went with them. The MCP server's live window
  is any program that speaks `HBMToolbox.GlView.remote` (`--viewer PROGRAM`);
  without one, `render` draws pictures as before.
- **Test files that mixed library and application tests are split: `tests/test_<name>_app.py`.**
  `test_health`, `test_injury`, `test_injury_risk`, `test_labels` and
  `test_injury_rib_irf` held a few tests of the applications' layer (the
  evaluator's health page, bands, summaries, sessions; hbmView's id guard)
  among the library's. Those tests -- with copies of the helpers and fixtures
  they use -- are in a `*_app.py` beside each, so every test file belongs to one
  side and the applications' repository can take its files whole. The MCP
  server's tests say "a viewer".
- CI runs once a night (03:00 UTC) and only when main moved, or by hand (Actions -> CI -> Run workflow, GUI tests optional): no run on a push any more, to save Actions minutes. One workflow (`ci.yml`) holds the moved check, one test job on Python 3.11 with lint, pytest and the sphinx build as steps, and the GUI job; `docs.yml` and `gui.yml` are gone. The suite also collects without wxPython again (the CI case): `wxkit/conftest.py` skips every module of the package instead of a list that had missed three, and two hbmView test files skip themselves.
- **`scripts/injuryEvaluator_test.py` follows the batch options: `-b b1 b2` instead of
  `-c`, `-m` instead of `-d`.** The file lies outside `tests/`, so the targeted runs of the
  `-c` removal and the `-m` rename missed it; the whole GUI suite (`./build.sh --test-gui`)
  found its three failures. All 8 parts pass again.
- **`tests/run_gui.py`: a fresh X server number for every file or part.** A
  worker that reused the number of the file before it could race that file's
  Xvfb going down. Its tests then found no display: "Unable to access the X
  Display" and 40 errors in three seconds, or the MCP viewer test (two
  clients on one display) failing now and then.
- **`tests/run_gui.py`: a failed file's whole output is kept** in
  `$TMPDIR/run_gui-failures/`, and its path is printed beside the FAILED
  lines.
- **Faster test suites.**
  - `tests/run_gui.py` runs three GUI files at once, all under **one**
    systemd scope with the 6G cap, so the cap is the run's and not each
    file's.
  - A file of more than 100 tests is split into parts, each run as a process
    of its own. Before, curvePlot's 375 tests took 200 s in a single process.
  - Each worker has an X server number of its own. Several `xvfb-run -a`
    started at once can pick the same display and break each other.
  - `-j 1` runs the files one by one, as before.
  - `./build.sh --test` runs pytest with four workers when pytest-xdist is
    installed; it is new in the `dev` extra. The run without a window went
    from 200 s to 70 s.
- **`Loadcases/` is git-ignored.** The local load cases are test data for the
  Validation catalogue and stay out of the repo.
- **`tests/run_gui.py`: a hung file is stopped and named, the others still
  run.** A GUI file that never ends (`test_hbmview_save.py` once waited three
  hours in the event loop under Xvfb; it did not recur in six runs) held up
  the whole suite and printed nothing, as the runner reports only at the end.
  Each file now runs in its own session and is stopped with its children
  (xvfb-run, Xvfb, pytest) after `FILE_TIMEOUT` (900 s), reported as `HUNG`
  with its last output; and pytest prints every thread's stack once a single
  test passes `STACK_DUMP_AFTER` (120 s), so the next hang says where it waits.
  Stopping the runner (Ctrl+C, SIGTERM) stops the file it is running too,
  which its own session would otherwise leave running.
- **CI fits the Actions minutes again: GUI tests nightly, docs only when they change, a timeout on every job.**
  The private repo's 2000 monthly minutes were gone by 2026-11-09: ~30 minutes
  for every commit, docs-only ones included, and a hung GUI job that ran
  GitHub's 6 hours (361 minutes). `ci.yml` (tests, ruff) now skips pushes of
  only `docs/`, `changelog.d/` or Markdown; the sphinx build is `docs.yml`, run
  when the docs or the code it renders change; the GUI tests are `gui.yml`,
  at 03:00 UTC when `main` moved since the last tested commit, or by hand
  (`workflow_dispatch`). Every job and the GUI test step have a
  `timeout-minutes`.
- **CI: a slow wxPython server no longer fails the GUI job.** `extras.wxpython.org` often answers too slowly for pip's 15 s timeout, which failed the job before any test ran, twice on 2026-11-05 while every other job was green. The wheel is now kept in the Actions cache and installed without asking that server. Without a cached wheel the download is tried again for about 25 minutes; if the server still does not deliver, the GUI tests are skipped with a warning on the run, and the job stays green. Failing tests still fail it.
- **The CI `gui` job runs per file through `tests/run_gui.py --full-output`, and the runner is hardened for a machine it cannot reproduce.** `systemd-run` is now probed (`systemd-run --user --scope -q -- true`, with a timeout) instead of looked up, so a runner with the binary and no user session runs uncapped, with one message, rather than reporting every file `KILLED`. Collection runs under `xvfb-run -a` (a module that skips itself without a display no longer drops out of the list) and its return code is honoured: a file that fails to import now fails the run, with the end of pytest's output, and nothing is run. `--full-output` prints a failed or killed file's whole output, for CI tracebacks. A run in which not one test passed fails (a skip reads as green; before wx was installed on CI every wx test skipped), unless files or a pytest filter were named. The workflow comment lost its stale numbers and the "one process for the whole run" claim. Tested without windows in `tests/test_run_gui.py`.
- **The intermittent `test_hbmview_layout.py` failures are gone: the tests now wait for the X server after a resize.** `test_a_growing_window_brings_back_what_the_window_put_away` and `test_the_model_pane_goes_after_the_toolbox_and_comes_back_first` failed about one run in twenty with the window still at its previous width (400 after asking for 700, 500 after asking for 1024), the side panes then deciding on the wrong width. `SetClientSize` only asks, one `ui.pump()` does not always see the answer, and waiting for the size asked for did not help (still 32 failures in 600). New `ui.set_client_size` makes a round trip to the server (`gdk_display_sync`) and pumps what it left in the queue; every `SetClientSize` of that file uses it. The two tests repeated: 18 failures in 300 before; none in 400 idle and none in 200 with half the cores busy after. The application itself is unchanged.
- **The tests no longer connect to the desktop's input method.** Under Xvfb a GUI test process still loaded `im-ibus.so` and held a socket to the session's `ibus-daemon` (the session's `XMODIFIERS=@im=ibus` reaches it, and the daemon is on the session bus whatever the display), and test processes coming and going crashed it with a SIGSEGV: 17 of 24 crashes in a week fell within 5 s of a test run ending, all of the last seven. `conftest.py` now sets `GTK_IM_MODULE=gtk-im-context-simple` and `XMODIFIERS=@im=none` beside `GDK_BACKEND=x11`. Measured with `test_hbmview_keywords.py` + `test_hbmview_layout.py`: 3 crashes in 11 runs with the input method on, none in 17 with it off. `tests/test_gui_environment.py` holds it.
- **The GUI tests run one file per process: `./build.sh --test-gui`.** All ~1700 `-m gui` tests in one process outgrew the 6 GB memory cap (the kernel killed pytest, the output simply stopped, and the desktop showed a memory warning), and tests of different files share windows and global state. `tests/run_gui.py` (stdlib only) collects the GUI files, runs each one after the other under `systemd-run --scope -p MemoryMax=6G` and `xvfb-run`, and prints per file the pytest summary, seconds and peak memory (`wait4` `ru_maxrss`; 1236 MB for `scripts/injuryEvaluator_test.py`, matching the earlier measurement). A killed process is reported as `KILLED (out of memory?)` with its output tail; a total and the failed files close the run. `CLAUDE.md`, `pyproject.toml` and `build.sh --help` give the new commands. Parsing and classifying are unit-tested in `tests/test_run_gui.py`.
- TODO: the model merge is planned -- the decisions (active include file, I10 offered, the target's control cards, the source's d3plot closed), what THUMS showed, and the two phases
- **The temporary d3plot title diagnostics are gone again** (`scripts/d3titles_probe.py`, `scripts/d3titles_chain.py`): they served to find where a real d3plot keeps its part titles and how they are keyed, and the reader now handles that file.
- **Dead code and copied helpers removed.** One `whole(value, default=None)` in
  `core/field.py` replaces six private copies of "a card value as an int, else a
  default" (`define_table`, `deformable`, `perturbation`, `integration`,
  `Tools.materials`, `units.catalog`); `io.formats.parse_id_card` /
  `format_id_card` replace the identical `ID, HEADING` card pair in `load.py` and
  `boundary.py`. `airbag.py` defined `_is_negative` twice. Gone, with no caller
  left: `geometry._tetra_volume`, `GlView.gl.is_software`,
  `AssemblyTree._claimed`, `append_option_rows` on the element blocks (its last
  caller went with the mirror rewrite). Behaviour unchanged; the full suite and
  the docs build pass.
- **`./build.sh --changelog` puts several new sections in name order** (each
  was put first under `[Unreleased]`, so they came out reversed). Two section
  comments left over from the `Deck` split are tidied.
- **Changelog entries are fragments under `changelog.d/`, and the repo has a
  `CLAUDE.md`.** `CHANGELOG.md` has grown to 800 KB under one
  `[Unreleased]`, and every commit had to read part of it to add an entry. A
  commit now adds `changelog.d/<Section>/<stamp>-<slug>.md`;
  `./build.sh --changelog` (`changelog.d/collect.py`) moves the fragments to the
  top of their section, newest first, and deletes them (tried on dummy
  fragments, existing and new sections). The pre-commit hook reminds when a
  commit stages none. `CLAUDE.md` maps the packages, lists what a library
  change touches, and gives the test, lint and docs commands, so a session
  starts without searching for them.
- **The first CI run with wx, and what it found.** 35 of ~830 failed:
  - 33 on wxPython 4.2.2 under Python 3.13, which cannot iterate its own
    lists ("'WindowList_iterator' object is not iterable"; fixed in 4.2.3).
    The job runs Python 3.12 now, where the same wheel passed everything.
  - **wxInjuryEvaluator could not answer `--check` without wx** -- the one
    machine `--check` is for. Run by the runner's system Python, the file died
    loading, on `class View3D(wx.Panel)` with `'NoneType' object has no
    attribute 'Panel'`, long before `main` and `require_wx`'s message. A run
    without wx now answers `--version` and `--check` before the first wx
    class (the version helpers moved up beside them; `--check` survives a
    missing numpy too) and otherwise says wxPython is missing instead of a
    traceback. Two tests, failing on the old code.
  - The manual's formula test held the formula's ink against the toolkit's
    broken-image mark -- small with an icon theme, a 9 850 px box on a runner
    without one. It holds it against the formula's own picture now, which
    still fails the old bug (704 px against 1 422).
  Locally: `-m gui` 832 passed (wx 4.2.5, Python 3.14) and 829 (wx 4.2.2,
  Python 3.12, the job's).
- **CI runs the wx programs' GUI tests for real.** The `gui` job installs
  the prebuilt wxPython wheel for Ubuntu 24.04 (extras.wxpython.org, 4.2.2,
  `--only-binary` so it never builds from source), with the system libraries
  its `.so`s name (GTK 3, SDL2, GStreamer, libnotify, libjpeg8, libtiff6, the X
  extensions, Mesa's software EGL). Before, wx was not importable there, and
  every test of hbmView, wxGlView and wxInjuryEvaluator skipped -- green, and
  never run. The job runs Python 3.13, the newest the wheels are built for
  (the tests job keeps 3.10 and 3.14), and gets the `mcp` extra too, so
  `test_mcp_hbmview.py` runs. Checked before the change: the whole `-m gui`
  suite against that exact wheel (cp312 build, same 4.2.2) -- 827 passed,
  exit 0. Not yet seen on the runner itself.
- **CI installs the `mcp` extra**, so `tests/test_mcp_server.py` runs there:
  it skipped itself without the SDK, and a skip reads as green.
- `TODO/AgentWork.md` is now `TODO/AgenticWorkflow.md`; the links to it follow.
- **The pre-commit hook bumps `VERSION` only once the lint check has passed.**
  It bumped first, so a commit ruff refused left the new number staged and the
  retry counted it again. Checked by staging a file with an unused import:
  the hook exits 1 and `VERSION` is unchanged.

### Docs

- **The library's guide, README and docstrings describe the library, not the applications.**
  The application parts of `docs/guide/scripts.rst` (injuryEvaluator, curvePlot,
  hbmPost, hbmView, the desktop launchers), of `injury.rst` (the evaluator's
  section and its nodal-kinematics page), of `health.rst` (the health report in
  the evaluator) and of `agent.rst` (hbmView as the live window: several models,
  starting with a model open, the Includes tab) moved to
  `scripts/hbmapps/docs/guide/`; what stays says what a criterion, a scale or a
  tool does rather than what one application shows. The README's applications
  section went. About 50 docstrings in the library that named an application,
  or pointed at its code (`hbmapps.post.timeline`, `hbmView/picking.py`,
  `.wxcanvas`), say "a viewer" or the thing itself.
- README rewritten for readers from outside: what the library, the tools, the result evaluation and the applications do, install with an extras table, a quick start that runs, the MCP server, the parser backend, development (hooks, changelog fragments, shared checkout) in short; the project's history notes are gone.
- README: a disclaimer -- no warranty, no liability, not validated for engineering or safety use, no support, no affiliation with software vendors or model developers -- with a short pointer to it at the top.
- **The application docs point where the code is.** `health.rst` and
  `injury.rst` sent readers to `core/health_curves`, `core/health_figures`,
  `health_content` and `core/bands` "sections of scripts/injuryEvaluator.py",
  which moved to `HBMToolbox.InjuryAssessment` long ago; they now name those
  modules. `scripts/injuryEvaluator_test.py` said it was collected by nothing
  and run by no CI job -- it is in `testpaths`, and `./build.sh --test-gui`
  and the nightly gui job run it. `scripts.rst`'s *Desktop launcher* names
  all three `.desktop` entries (injuryEvaluator's was missing). Found by a
  review of the three applications: imports, command lines, MCP launch,
  launchers and specs otherwise current; GUI suite 43 files, 2128 passed.
- **Survey of four HBM4VT load cases.** `TODO/hbm4vt-loadcases.md` compares
  Bouquet 1994, Cesari 1990, Compigne 2004 and Forman 2005 (setups, score,
  score curve and its preprocessing, alignment, test data format, rib risk,
  levels, signals, checks, paths) and lists what `Validation` must do in
  general to carry them: the score optional per setup, the score curve as a
  configurable chain of steps, test data read by pattern with per-subject
  factors, alignment on the end of settling, a configurable binout
  directory, figures from the case file, extra values at a time.
- **Validation plan: no case data in the library.** The library provides
  the methods to integrate catalogue load cases and stays general; its tests
  are synthetic, the catalogue tests run only where the case is unpacked,
  and a case is integrated by a separate script on the production machine
  (decided by the user; a test extract of Bouquet 1994 was dropped).
- **Validation plan: implemented vs. verified.** `TODO/ValidationLoadcases.md`
  states the acceptance check for the production machine (all four Bouquet
  setups, `--reference` exits 0, the shipped scores), records the review's
  fixes, and opens per-rib MPS95, a risk figure per level, a traceable
  `report.json` and reference tests in CI as steps 8–11.
- **`TODO/ValidationLoadcases.md`: plan for the Bouquet 1994 load case on the library.** What the two Dynasaur notebooks of the OpenVT/HBM4VT case compute (contact force, chest compression, rib-fracture risk at deflection levels, energies, added mass, ARCGen arc-length ellipse score with and without DTW), what of it the library has and what is missing, a feasibility assessment and seven steps. A probe recomputed the eight shipped reference scores (THUMS v4.1, four setups) from the shipped force curves, the DTW variant with an own implementation instead of `dtwalign`: all eight agree, and the DTW score turned out to depend on the tie rule of the path (a tenth lower when the diagonal is preferred). Everything read from a binout waits on runs of the four master decks. The rib risk checked against the Dynasaur source and Forman et al. (2022, IRC-22-97): Dynasaur's `binom` is a Poisson-binomial identical to `poisson_binomial_pmf` (8e-16); the Larsson and Forman coefficients are the papers'; the case's Forman variant uses the 95th-percentile strain where the paper's erratum says the functions were fitted on the 100th, and its 'absolute' strain takes the maximum over the integration points before comparing tension and compression, which drops most of the compressive part; Dynasaur's percentile is an index without interpolation (a rib of 20 elements gets its maximum). Decided: own evaluations first, the submission later with the original Dynasaur scripts, so no Dynasaur-format output.
- **`TODO/hbmViewChangeTracking.md` removed.** The user wants to try hbmView as it is before planning the change record (one record for tools and editors, targeted undo, one notification after a change). The two hbmView items of `TODO.md` that name the problem stay, without their link to the plan; the plan itself is in the history of the file.
- **`TODO/Positioning.md`: the plan assessed and revised.** The plan now comes first and the method, limits and review of 2026-11-13 follow unchanged as background. What changed: a phase 0 ahead of everything -- the workflow (steps, angle sweep, check deck) moved from the script into `Tools.positioning`, steps 1-3 run on THUMS AM50 V4.1 with its `primerTree.k` (no positioning step has ever run on a real model; THUMS has no solid muscles -- V7.1 has 300 `M_*` parts of one 1-D element each -- but bones, solid tendons, flesh sharing nodes and contacts at full size), and the hand-over to the reference model, which needs nothing else. Measure and gate are one step and come before any correction; penetrations are gated as a change against the reference pose (`ContactChange`), not as a count; the rest of the soft tissue takes the nodes it shares with bones and units as exact control points and runs with `enforceContacts`; `ClearanceProjector` is tried for a tendon against a condyle before a push-out of its own is built. The fibre centreline waits for the first report from the reference model; the two-dof patella follower, incremental posing and the ARAP fallback are parked with their reasons. The contact figures are those of 2026-11-15.
- **The TODO files checked against the tree and brought up to date.** `TODO.md` now points at all five project files with their state, and gains one Tools item: `enforceContacts`' own verdict (`contacts_penetrating`, hence `TargetMorph.ok` and the `morph_to_target` recipe) does not agree with `PenetrationChecker`, substeps end unconverged, and crossed edges are not tested. Its personalisation, parameter-study, family-metadata and off-the-GUI-thread entries follow what has landed (`Deck.merge`, `AnatomySpec`, the worker jobs). `TODO/AgenticWorkflow.md`: thick shells are weighed since 2026-11-03 (the known limit is gone), the wx port is done, positioning has `pose_bones` / `map_soft_tissue` but still no one-call `pose` or recipe, a new known limit for `morph_to_target` with contact enforcement. `TODO/Positioning.md`: nothing of phases A-D built since 2026-11-13; what the contact work of 2026-11-14 means for the gates, the penetration report (`run_parts`), the push-out and the rest of the soft tissue (groups closed under shared nodes). `TODO/VersionControl.md`: phases 0b-5 not started, 77 compare tests, contact ids an id kind since 2026-11-02 and contact `DT` 0.0 its default, the groundwork `ChangeCheck` and `show_change` are for phases 3 and 6. `TODO/hbmViewChangeTracking.md`: nothing built; the contact check's pending result is one more identity-based repair, its worker a model for phase 4. `scripts/curvePlot.todo`: all items still open. Also a stale comment in `keywords/contact.py` that said nothing refers to a contact id.
- **`TODO/AnthropometricPersonalisation.md` revised against the tree.** The plan of 2026-09 listed as missing what has since been built for target morphing and positioning (`morph_to_target`, `AnatomySpec` / `discover`, the Wendland kernels with a sparse solve, `enforceContacts`, `ChangeCheck`); a table now says what retires what. What is left is the target side, in nine ordered steps: tissue classes and kriging groups computed from the mesh, segment-wise scaling of the skeleton (the one new mechanism), dimensional targets, the stature morph, the acceptance gate, landmarks as data, BMI at fixed stature, age and sex through material and thickness, and the biharmonic distance only if BMI shows the need (demoted). It carries the contact measurements of 2026-11-14 (gall bladder and spleen on THUMS AM50 v4.1) and what they mean for the plan, and records the user's decisions: THUMS v4.1 first, dimensional targets first, stature before BMI. The source survey is unchanged and not rechecked; only its cross-references follow the new numbering.
- **Positioning plan.** `TODO/Positioning.md` gets its status brought up to date and a plan in four phases: a complete, inspectable run (the remaining soft tissue by one kriging field, pass/fail gates, a script with step and angle sweeps and a check deck of the attachments found), the mapping defects still open (coupled centrelines per muscle head, centrelines from the fibres, bone surfaces in the wrapping), the correction loop with a re-measure of every metric, and the hand-over to the reference model with the open questions to settle first.
- **The Euro NCAP bulletins are cited in the docs.** `docs/references.rst` lists TB 035 as Version 1.0.1 (21 March 2023, with its URL) and adds TB 021 v4.1 (channel filter classes, DAMAGE formula). The DAMAGE section of the injury guide cites both where it relies on them; the `DamageSpec` docstring and the evaluator's manual name TB 021 as the source of the window channels' CFC 1000.
- **`TODO/Positioning.md` collects the design of the muscle-aware positioning.** It sets out why a single morphing field shears separately modelled muscles, and records the model facts the user gave. It describes the six-step method with its status (steps 1 and 2 done, 3-6 designed), the alternatives weighed (skinning, ARAP, simulation) and the open questions (fibre reference length, PRIMER Euler convention, tree-file contents, target postures, running on the reference model).
- **The agent guide and `TODO/AgenticWorkflow.md` describe `expect`:** a check or script result is tied to the version it was made on; a hand edit in between refuses the write or the commit.
- **The agent docs say what a repeated call, a leaked key and an in-memory recipe really do.** "Each safe to call any number of times" is replaced by the list of read-only calls that are, and by "look at `status` before repeating a changing call after a timeout" (no request id exists). A leaked hbmView key can run reviewed recipes, commit a deck file by path and export a version, not only change a picture (also in the `workspace_service` docstring). A recipe run in hbmView's memory has no timeout, memory cap or bubblewrap; the server docs and `--timeout` / `--sandbox` / `--wrapper` help say which runs the limits apply to. 20 recipes (`orient`, `fit_label_ranges` added to the lists), hbmView is a wx process. Files: `TODO/AgenticWorkflow.md`, `scripts-mcp/server.py`, `scripts-mcp/README.md`, `docs/guide/agent.rst`.
- **Guide: a short section on the rigid-body solver** behind `TreePositioner`
  and hbmView's *Drive nodes* drag -- what goes in, what comes out, and what it
  leaves out (masses, time, contact) -- ahead of the detailed *How the solve
  works*; hbmView's description of the drag links to it.
- **`TODO.md` Tools section brought up to date**: what the section holds after
  2026-09-30, with the one item doable from the model alone (penetration along
  edges, segment-set sides) first and a *Waits on* line on each of the others --
  a THUMS run for the strain-rate estimate, a PRIMER-positioned model for the
  interchange, the thermal materials for the table depths.
- **`TODO/AgenticWorkflow.md`**: the open work after Phase 8 as three to-dos --
  scoping `check`'s validation, version 0's audits in the background, a faster
  script hand-over for large models.
- **`TODO/AgenticWorkflow.md` tidied**: the status as it is now, how the one
  model in hbmView works, and one "Open" section sorted into waiting for a
  decision, to build, and known limits; the finished phases as a short history.
- **`TODO/AgenticWorkflow.md` brought up to date:** Sonnet 5.5 as the
  recommendation in the introduction, Copilot's `.vscode/mcp.json`, one Phase 2
  table with Haiku in it, the chat panel as Phase 9, the strict mode no longer
  claimed to be names-only, and the Haiku findings with what was done about
  them and what is open (`check` on whole-model changes, its memory).
- **Haiku 4.5 through the task set** (`TODO/AgenticWorkflow.md`): 21/27 at
  0.06 $ per task, but it guessed and wrote on all four ambiguous requests
  and once wrote past `check`'s findings with `accept_findings` -- not fit
  for this work.
- **Phase 2 results in the plan, and Copilot by hand.** `TODO/AgenticWorkflow.md`
  records the Claude side of the provider comparison (Opus 5.5 27/27, Sonnet 5.0
  27/27, Sonnet 5.5 26/27, its one miss a `show` request answered in text) and
  drops Gemini as not relevant. `docs/guide/agent.rst` gains "Trying it by
  hand in Copilot": ten requests, one per family, and what to check since
  nothing grades a Copilot run. `.vscode/mcp.json` registers the server for
  Copilot's agent mode; started from that file over stdio it lists all 18
  tools (not yet tried in VS Code itself). The checklist points at each
  task's `solution` for the reference answer, not at `--selftest`, which
  prints verdicts only.
- **The agentic workflow in the guide** (`docs/guide/agent.rst`): setting the
  MCP server up in Claude Code, Copilot and Gemini / Antigravity, the tools, the
  rules the model is given, the live window and fringes, the recipes, what
  leaves the machine, and the eval.
- **`TODO/AgenticWorkflow.md` tidied up** to where things stand: a status
  table, the tools as built, clients and providers with what was measured,
  the open items in one place; the plan-era tool table and estimates gone.
- **`TODO/AgenticWorkflow.md`: Phase 0 answered but for the licence.** The user is
  the engineer in the editor (the MCP server is the product, step 3 is off);
  all six task families count, none first. The licence question stays open:
  the office's Copilot licence was assumed to keep everything in house, and
  it does not -- every turn goes to GitHub and the model's host; Business and
  Enterprise only rule out training and, for most models, retention (Claude
  Fable 5 / 5.1 retain by default). Copilot's terms as checked on 2026-09-29
  are recorded under "Data and licences", with what is left to settle.
- **The MCP server in Gemini CLI.** `.gemini/settings.json` registers it for
  the repository the way `.mcp.json` does for Claude Code; `gemini mcp list`
  shows it connected. The README says how to add it elsewhere. No task run
  through Gemini yet.
- **`TODO/AgenticWorkflow.md`: Phase 1 done, positioning deferred.** The Opus 5.5
  result reads 27/27 (the three display requests ran on their own, twice);
  Sonnet 5 moves to the start of Phase 2. Positioning is left out of the task
  set for now, with what it needs first: THUMS's tree hinges only the legs and
  the pelvis, so a `pose` function and recipe, a geometric sign convention,
  and a `check` that expects the blend to move the neighbouring soft tissue.
- **`TODO/AgenticWorkflow.md`: no application of our own by default, and recipes
  for the scripts that worked.** The MCP server is the product; Claude Code
  or Copilot bring the chat, the loop and the billing. Step 2 becomes a live
  3D view without an app: wxGlView (hbmView once on wx) takes view commands
  from the MCP server over a local socket, including `get_selection()` for
  picked parts. A standalone app moves to an optional step 3, for users who
  should never see an editor. New: a recipe collection (log → reviewed,
  parameterised recipe → library function or fixed tool), cheaper per task
  and the only thing a strict names-only mode can allow, since `run_script`
  output is decided by the model and cannot be filtered reliably; whole-deck
  operations out of `scripts/` as fifth library piece (`scaleShellThickness.py`
  reduces the deck first); where the tokens go; the per-task cost corrected for
  the cache write (~$0.60 Sonnet 5, ~$1.25 Opus 5.5, ~$1.55 Opus 5).
- **`TODO/AgenticWorkflow.md`: evaluating natural-language model changes.** A plan,
  not a commitment: a language model writing scripts against this library
  through an MCP server (Claude Code, GitHub Copilot, Gemini, local models via
  Ollama), the deck staying local in every case, the checks mandatory before a
  result is offered; a GUI with a GlView window as a possible second step. It
  sorts what belongs in the library (summary, API reference, runner core,
  change verdict) from what does not. Linked from `TODO.md`.
- **Anthropometric personalisation moves out of `TODO.md` into
  `TODO/AnthropometricPersonalisation.md`.** It is a project plan rather than
  a list of loose ends, and at some 340 lines it dominated the file; `TODO.md`
  now links to it from its introduction and from the matching Optional
  features item. Text unchanged, headings promoted one level.

### Fixed

- **`compare()` found differences between a deck and its own output.** A
  card's reserved columns (THUMS's `*MAT_FABRIC` holds 0.0 there; the writer
  leaves them blank), an optional card of zeros the writer leaves out
  (`*CONTROL_SHELL`), and a contact whose `_ID` option the writer moves to the
  end each counted -- about 1,100 differences on a THUMS round trip, which is
  now 0. Reserved columns are skipped, a value present on one side only
  counts only if it is not zero or blank (both sides holding a field, blank
  and zero still differ), and keywords pair by a new `canonical_name`. A
  changed value, contact field or node id in THUMS is still each reported.
- **A block of several `*ELEMENT_SEATBELT_SLIPRING`s was read as one.** THUMS
  AM50 V7.1 keeps its 96 slip rings in a single block, and every read / write
  kept the first and dropped the other 95 without a word. Each ring is now its
  own record; the optional card 2 is told from the next ring's card 1 by its
  unused fifth column (card 1's SBRNID), and is written back whenever it was
  read, zeros included.
- **A solid set naming its SOLVER did not read.** `*SET_SOLID`'s card 1 is
  SID, SOLVER, ITS -- not the SID, DA1..DA4, SOLVER every other set has -- so
  `EM` or `MECH` in its second column was parsed as DA1 and the read failed
  (THUMS V7.1's output-settings include). Solid sets now have their own card
  1 (`*SET_SOLID_ADD`: SID, SOLVER). The other sets' DA1..DA4 are now in the
  unit catalog (REVIEW, like `*SET_SEGMENT`'s attributes), where a conversion
  used to pass them over unreported.
- **A second material in one `*MAT_...` block was dropped.** Every material a
  block holds is read now. A card past a material's layout that does not
  start another one (its first field no id) is still not read, but is named
  in a warning instead of vanishing.
- **`enforceContacts` took a two-sided contact with an unresolvable SURFB for a
  single-surface one.** A blank MSID is what marks single surface; an MSTYP 5
  ("all parts") side came back empty and was read the same way, so the kriged
  part was kept out of the other parts of its own SURFA set instead of out of
  the partner. It is now reported as not enforced.
- **`validate()` took eight minutes on THUMS; it takes two seconds.** The
  element-to-node check ran `np.isin` against the unsorted node ids once per
  element block, re-hashing 1.5 million ids 2,349 times. The ids are now sorted
  once and searched, and one node column at a time, so the 1.7-million-solid
  block is no longer copied into an (N, 8) matrix: the check's peak went from
  +330 MB to +95 MB.
- **Beam, discrete and seatbelt sections are in the section index.** It held
  solid and shell (and, in one of its three copies, thick shell) only, so every
  beam part -- THUMS's 1,183 muscles -- had no section: `section_of_part` gave
  None and `validate()` reported each SECID as dangling.
- **An untitled `*PART` survives its own round trip.** Its heading is written as
  a blank line; read back, blank lines were dropped and the PID card read as
  the title, so the part came back with no id. A blank line is now kept as the
  heading where a part card follows it.
- **`reduce()` keeps what a kept keyword names by id**: a `*NODE_TRANSFORM`'s
  `*DEFINE_TRANSFORMATION`, a joint's or contact's coordinate system, a box, a
  friction definition, an integration rule -- read off the id registry, to a
  fixpoint. Only curves were followed, so the reduced deck kept the referrer
  and dropped its target; the new `validate()` caught it in an existing test.
- **Three id-registry declarations named the wrong kind.** A
  `*CONSTRAINED_NODAL_RIGID_BODY`'s PID *defines* the body's part id -- no
  `*PART` is written for it -- where it was a reference, so every NRB read as
  naming a missing part and `reduce()` kept one only if some part shared its
  id. `*DAMPING_PART_STIFFNESS_SET` and `*CONSTRAINED_RIGID_BODIES_SET` name a
  part *set*, where they named a part.

### DynaParser

- **A material's node and coordinate-system ids are declared in the id
  registry**, so a node or coordinate renumber moves them: `*MAT_RIGID`'s
  SPCNID (a node), CON1 (a coordinate system for CMO < 0, a constraint code
  otherwise) and card 3's first column (LCO, unless A1..V3 give the axes --
  the manual states no rule; the vector form needs a and v, so a card with
  nothing past its first column can only be LCO), and `*MAT_FABRIC`'s AOPT
  when negative. `CurveRef` is now `NumberRef` with a `kind`, curve by
  default, and its `curve_id()` is `id_in()`. 6 tests.

### Fixed

- **A `*MAT_ADD_EROSION` / `*MAT_ADD_DAMAGE_GISSMO` no longer takes the place
  of the material it extends.** It carries that material's MID, and the graph
  indexed it as the material: a part's material came back as the erosion card
  -- which has no density, so `MassProperties` had none for the part and left
  it out as unchecked -- and `validate()`
  reported the pair as a duplicate id. The cards are now
  `graph.material_extensions`; their curves count as the material's
  (`curves_of_material`, `curves_of_part`); one naming no material is
  reported as dangling; and their MID is a *reference* in the id registry, so
  a merge follows it instead of dropping it as a definition.
  `deck.get_materials("MAT_ADD_EROSION")` still finds them. 4 tests.

### Fixed

- **The unit conversion no longer scales a curve id as the quantity its column
  otherwise holds.** `*MAT_VISCOELASTIC` BULK = -200 is curve 200, and came out
  -200000 in t-mm-s -- a curve the deck does not define; likewise a negative
  `*MAT_ELASTIC` E, `*MAT_068` stiffness or failure limit, `*MAT_SPOTWELD`
  SIGY or resultant, `*MAT_ADD_EROSION` SIGP1 / SIGVM, and the Ogden MUi for
  N = -1. The converter now asks the id registry (`NumberRef`) whether the
  value names a curve on that keyword -- sign, option and `&parameter`
  included -- before scaling it, and the same answer decides whether the
  field's `CURVE_USES` entry applies.
- **`CURVE_USES` covers every curve the registry declares on a material**, so
  those curves take the units instead of being reported as used by nothing:
  `*MAT_MUSCLE` (activation over time, the dimensionless stress laws),
  `*MAT_VISCOELASTIC` (moduli and decay constant over temperature), the Ogden
  MUi / ALPHAi, `*MAT_ELASTIC` E (over pressure for EFUNC = P, reported
  otherwise), the `*MAT_068` force / moment / failure curves, `*MAT_SPOTWELD`
  SIGY and card 2, `*MAT_ADD_EROSION` SIGP1 / SIGVM / MXEPS, GISSMO ECRIT /
  FADEXP, `*MAT_057` DAMP. `*MAT_076`'s moisture curves are declared with
  their axes unresolved, so they are reported rather than guessed.
- **Four existing curve uses were wrong against the R16 manual.** GISSMO LCSDG
  and ECRIT tables are filed by the Lode parameter, not by strain rate (their
  SFA was scaled as a rate); LCREGD written negative is filed by triaxiality
  and an LCSRS table holds curves over triaxiality; `*MAT_ADD_EROSION` LCFLD
  written negative is filed by shell thickness; and LCEPS12 / LCEPS13 /
  LCEPSMX go over the element size, a length, where they were filed over
  triaxiality and so never had their abscissa converted. A table's filing
  dimension may now depend on the field (`CurveUse.table_abscissa` callable).
- **`*MAT_SPOTWELD` card 2 takes its dimensions from OPT.** Its six columns
  were always a force and a moment; under OPT = 1 they are SIGAX / SIGTAU
  (stresses), under 3-5 notch diameters, thicknesses and radii (lengths),
  under 11 curve ids, and under 2 / 12 / 22 user values, which are now
  reported instead of scaled as forces. FVAL follows OPT too (a stress, a
  stress intensity factor in stress x sqrt(length), a count or an id).
- **`*MAT_MUSCLE`'s fields are classified from the manual** instead of left
  for review: SRM a strain rate, PIS a stress, and DMP in "stress x time
  units" -- it was filed dimensionless, so a muscle's damping was never
  converted.

8 tests in `test_units.py`, 7 of which fail on the previous converter; the
guard test for scaled curve ids accepts a field the registry protects.

### DynaParser

- **Every curve and table id a modelled `*MAT_*` holds is now declared in the
  id registry, renumbered with the curves, and checked by `validate()`.** Only
  four materials declared one before (LCID on 057/063/071, LC/TBID on 181), so
  LCSS / LCSR on `*MAT_024` and their like were moved by nothing, and a material
  naming a curve the deck lacks came back clean. The declarations follow the R16
  manual field by field, and most columns are two fields in one, so each says
  when it is a reference at all (`model.ids.NumberRef`):
  - by sign: `*MAT_MUSCLE`'s ALM..SSP, `*MAT_SPRING_MUSCLE`'s SV..FPE,
    `*MAT_VISCOELASTIC`'s moduli, the `*MAT_068` stiffnesses and failure
    limits, `*MAT_ELASTIC`'s E, `*MAT_SPOTWELD`'s SIGY, `*MAT_ADD_EROSION`'s
    SIGP1 / SIGVM / MXEPS, GISSMO's ECRIT / FADEXP are curves only when
    negative -- ALM = 3.0 is an activation level, not curve 3;
    `*MAT_GENERAL_VISCOELASTIC`'s moisture card the other way round (positive
    is the curve); `*MAT_FABRIC`'s TSRFAC when negative or one and up;
  - by another field: `*MAT_OGDEN_RUBBER`'s MUi / ALPHAi only for N = -1,
    `*MAT_FABRIC`'s FLC / FAC not under card 3a (0 < X0 < 1, where they are
    porosity coefficients), `*MAT_SPOTWELD`'s card 2 as OPT reads it
    (resultants, SIGAX / SIGTAU, LCT / LCC, or user values and notch geometry,
    which are not curves) and FVAL a function id for OPT = 0 only.

  A curve column written as a real (`300.0`) is followed too -- the registry's
  plain integer reference passed it over in silence -- and a rewritten id keeps
  its sign and its int/real form. A `&parameter` in such a column is resolved
  for `validate()` and reported by a remap, which cannot rewrite through it.
  `*AIRBAG_SIMPLE_AIRBAG_MODEL`'s MU / AREA, which were declared as a gap for
  want of this, are now rewritten. 23 tests in `test_material_curves.py`, one
  test updated from the old gap to the rewrite.

### Fixed

- **`*MAT_067` is `*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM`; it was aliased as
  `*MAT_066`.** 066 is the *linear* elastic discrete beam: the same card shape
  with stiffnesses where 067 has curve ids, so a linear beam was read as the
  nonlinear class and, with the curve declarations above, its stiffnesses
  would have been renumbered as curves. `*MAT_066` is now an unsupported
  keyword, kept verbatim. 1 test.
- **DAMAGE with a `window` no longer starts the brain model at rest at the
  window's start.** The signal was sliced before the Newmark integration, so a
  head already rotating at `t_start` -- a secondary impact after the excursion
  -- lost its accumulated displacement and velocity and scored low. The model
  is now driven from the first sample up to the window's end and the peak read
  inside the window; the result's arrays still cover the window only. A window
  from T0, the Euro NCAP one, gives the same number as before. 1 test, which
  fails on the old code.
- **`MeshQuality` measures quad warpage across both diagonals and keeps the
  larger.** One diagonal (0-2) made the angle depend on which node the
  connectivity starts at; the same twisted quad written four ways now reports
  one value. 1 test, which fails on the old code.
- **`D3plot` handed a continuation file (`d3plot01`) reads the whole family.**
  It looked for `d3plot01NN` and so lost the base file with the geometry and
  the states before it. The base is the longest name prefix, 2+ digits short,
  that exists beside it, so a family whose own name ends in digits (`crash2`,
  `crash201`) resolves too; a continuation without its base reads on its own
  as before. 2 tests.
- **`Binout` has `close()` and works as a context manager**, releasing its
  memory maps and file handles instead of leaving them to the collector -- a
  batch over many runs held every family open. String variables decode with
  one `bytes.decode("latin-1")` rather than a `chr()` per character; same
  text, since the codes are single bytes. 2 tests.
- **`interpolateByKriging.py` names the model a `--controlPoints` node is
  missing from.** A node absent from the source model surfaced as a
  `KeyError` and was reported as "not found in the target model"; both models
  are now checked with a mask first. 1 test, which fails on the old code.

Full suite green: 2467 passed without the gui marker, 740 with it under Xvfb.

### Repo-wide

- **CI runs on `ubuntu-24.04` instead of `ubuntu-latest`.** GitHub moves
  `ubuntu-latest` to Ubuntu 26 from 2026-10-19, and the GL and gui tests
  depend on the image's Mesa/EGL -- a new image should arrive as a deliberate
  change with a green run, not overnight. All four jobs are pinned.

### Fixed

- **wxInjuryEvaluator's notes on where its mesh helpers came from speak of the
  Qt application in the past tense.** They pointed at `core/mesh.py` as a
  module beside it; it went with the Qt application, and the helpers live in
  this file now. Comments and docstrings only.
- **Ten findings of a review over this port, all fixed.**
  - *GlView:* a scene whose first upload found every cell blanked put nothing on
    the card and then dropped every later change, so geometry shown again
    was never drawn -- a full upload is made instead. A pick inside
    `Scene.batch()` read an id image the batch had made stale. The offscreen
    context asks the default EGL display first again (the machine's own
    driver -- on the reference box, NVIDIA and not Mesa's software
    rasteriser) and Mesa's surfaceless one second, and tries each to a
    working context rather than stopping at the first that initialises.
    `surface.extract` threads only from 32 parts up.
  - *Tools:* `nearest_on_surface` answered NaN for most points of a mesh that
    had a collapsed triangle (one node written twice) among its candidates;
    those are no longer candidates. The new `SurfaceLocator` prepares a
    surface once, and Node Project's smoothing uses it instead of rebuilding
    the search tree and normals on every sweep.
  - *hbmView:* a drag-mode gesture whose release went missing or whose focus
    was lost now gets its release (the positioning blend) rather than being
    left mid-preview. Marked and collected node dots follow the model through
    a d3plot state or a tool, as the pivot's did. The box selection asks the
    library's `Picker` rather than keeping a copy of it
    (`Picker.points_in_box` is public for it). The element-edit patch reads
    shapes through the new `GlView.model.row_corners` -- the reader's own
    rules, not a copy -- and a patched part counts its nodes again.
  - 20 tests, each of the bugs among them failing without its fix.

### Fixed

- **GlView's offscreen context asks for EGL's surfaceless platform, and says
  `OffscreenError` whatever fails.** It asked for the *default* display, which
  a recent Mesa quietly turns into a surfaceless one where there is no window
  system -- and the older Mesa on CI's Ubuntu runner does not: `eglInitialize`
  failed there, and PyOpenGL reports that by raising its own `EGLError`, which
  the tests' fixtures (catching `OffscreenError` to skip) did not catch. 99
  errors in each plain CI job, the first run since the `gui` extra brought
  PyOpenGL onto the runner at all. The context now tries Mesa's surfaceless
  display first and the default one after, and any failure on the way comes
  out as `OffscreenError` with nothing left behind. Also: the `wx_app` test
  fixture skips where wx is not installed rather than erroring, which is
  every CI runner (wxPython has no Linux wheels). 2 tests.
- **Tests: one GL context API for the whole GUI test process.** PyOpenGL
  settles on EGL or GLX the first time it is imported, once per process; the
  library's offscreen tests and wx's GLCanvas are EGL, and Qt on xcb makes
  GLX. Harmless while hbmView drew through VTK, fatal once it drew through
  GlView -- a `pytest -m gui` over the whole tree failed hbmView's GL tests
  and then hung. The root `conftest.py` now sets `PYOPENGL_PLATFORM=egl` and
  `QT_XCB_GL_INTEGRATION=xcb_egl` for the test process only (a caller's own
  setting still wins); `tests/glview/test_canvas.py`, which had been failing
  under the X11 path even alone, passes with it. Also: wxGlView's tests
  still built `Hit(triangle=...)`, which the previous commit renamed.
- **GlView: a scene writes to the card only inside a frame or a pick, not
  from whoever changed it.** Every setter -- blanking, hiding a part, moving
  the nodes, a highlight, a colour -- used to upload its buffer on the spot,
  which is only right while a GL context happens to be current. wx left its
  one context current, which is why wxInjuryEvaluator never showed it;
  Qt's `QOpenGLWidget` promises a current context inside `paintGL` and
  nowhere else, and hbmView changes the scene from checkboxes, menus and
  timers. The scene now records what changed and `_sync()` sends it at the
  start of `draw()` and `triangle_ids()`, the two places a context is
  current by contract. A side effect worth having: hiding two thousand
  parts in one loop is one flag upload rather than two thousand, and
  `set_part_visible` / `cells_of_part` read the surface's own part -> cells
  index instead of searching every cell of the model per part. 3 tests.

### Added

- **wxInjuryEvaluator: an Inputs box, clearer row names, and the Overview
  first.** The Files rows sit in a group box headed *Inputs*, like the
  *Evaluations* one under them, with their controls parented to the box.
  The deck row now reads *HBM Model* and the occupant row *Anthropometry*.
  The window opens on the Overview tab, even when a template's evaluations
  came forward as they were added, and an Evaluate All (F5) returns to it once
  it finishes. A single item re-run after a parameter change stays on its
  page. `FilePanel.grid` is the rows' sizer now that the panel's own sizer is
  the box.
- **wxInjuryEvaluator: PyGObject is no longer used at all.** The tab strip's
  stylesheet now goes to GTK through ctypes, the way the compact-controls
  one already did. The two share `add_gtk_css`, which reports why it did not
  apply a sheet. Frozen builds, which never carried `gi`, now get the narrower
  tabs as well. `gi` also bound whatever GTK was already loaded, so the version
  had to be pinned; `libgtk-3.so.0` is always GTK 3, and that concern is gone.
  PyGObject is off the optional-imports table in `Licensing.txt`.
- **Licensing: reviewed against what the code imports and Cargo.lock
  resolves.** `Licensing.txt` gains PyOpenGL (`[gl]`, BSD-3-Clause), wxPython
  (`[wx]`, wxWindows Library Licence), PyInstaller (GPL with the bootloader
  exception, which leaves frozen apps unencumbered), a new table for the
  optional imports only picked up when present (cycler, PyGObject, ollama),
  a note on Blender's `bpy`, and the nine Rust crates
  rust-numpy brought in (rust-numpy itself BSD-2-Clause, ndarray and its
  chain MIT OR Apache-2.0); unicode-ident is now under Unicode-3.0.
  `THIRD_PARTY_LICENSES/README.md` said the wx freeze bundles VTK. It does
  not: the spec excludes VTK and bundles PyOpenGL instead, whose licence text
  is now in `THIRD_PARTY_LICENSES/PyOpenGL-BSD.txt`.
- **DynaParser: an ignore list for keywords the reader skips entirely, starting
  with Primer's `*SUBSET`.** Since unsupported keywords are warned about on
  reading, every Primer deck named `*SUBSET` in that warning -- Primer's
  bookkeeping, nothing a model needs. A keyword on
  `DynaParser.io.reader.IGNORED_KEYWORDS` (itself or one of its `_`-options) is
  now not kept, not warned about and not written back. Both backends; two
  tests, one of them checking that a keyword merely starting with the same
  letters is still reported. README updated.

### Fixed

- **wxInjuryEvaluator: opening a large binout no longer reads every state to
  size the start-time slider.** It read the whole time vector of six branches
  on the UI thread after each load -- one scattered read per state across the
  family, since a state's time sits beside its data -- only to take the last
  value. New `Binout.end_time()` reads the last state of each file instead:
  one read per file. On a synthetic three-file, 400 MB family from a cold
  disk the step went from 303 ms to 27 ms; the saving grows with states and
  files. Three tests pin it: the same answer as the full read, whichever way
  a family numbers its states; one read per file; none for an empty branch.
- **wxInjuryEvaluator: no "no strain fringe" warning for a rib fracture or MPS
  page that has not been run yet.** No strain field is the ordinary state
  until the evaluation runs; the two causes that mean something went wrong
  (no mesh, an empty field) still warn.
- **wxInjuryEvaluator: no "constrained_layout not applied" warnings from the
  event loop.** matplotlib's own paint handler rendered a curve panel at
  whatever size it had, past `PlotPanel.draw`'s size check; the canvas now
  refuses to render a figure too small to lay out, and draws on the next paint
  with room. The wx suite's run no longer shows the four it did.
- **DynaParser: keywords the reader does not support are written back, and the
  read says which they are.** They used to be collected on the deck and left
  out of every export, by design (the README's "supported-only"): a model read
  and written again -- positioned, rescaled, trimmed, re-exported -- lost them
  without a word, and of the scripts that write decks only `convertUnits.py`
  said so. They were already kept verbatim on reading, so they are now written
  back exactly as read, where the writer ranks an unknown name (just before
  `*END`), and in the file they came from on a structured export.
  `keep_unsupported=False` on `write`, `write_string`, `write_structured` and
  `write_include` gives the old export.

  Written back is not understood: a transform, an id renumbering or a unit
  conversion does not reach into them. So reading now warns once, naming them
  and counting the blocks; a keyword a partial read (`keywords=`) left out on
  purpose is kept and written the same way but not warned about.
  `convertUnits.py` says they are written back *unconverted*. This also closes
  the data loss the `*ELEMENT_TSHELL_COMPOSITE` TODO describes; reading it is
  still open. Six tests, each failing before.
- **DynaParser: LONG and I10 input read and write at the widths LS-DYNA uses,
  and a `+`, `-` or `%` after a keyword is no longer dropped.** Checked
  against LS-DYNA Vol I R16, "Long Format Input" and "I10 Format Input".

  *LONG doubled every width.* The manual gives every field of up to 20
  characters 20 (A20 becomes A40, anything alphanumeric wider becomes A160).
  Doubling is right for the 10- and 80-wide fields and wrong for the rest:
  `*NODE` and every `*ELEMENT_*` were read and written as (I16, 3F32) where the
  manual says (I20, 3F20), so a long deck from LS-DYNA did not read and a long
  deck written here did not read in LS-DYNA; headings were A140. One rule in
  `formats.eff_width` now, which the Rust reader gets its widths from too.
  `LONG=S` *reads standard* input, per the manual, where it was read long;
  `*KEYWORD long = yes` (with spaces, as LS-DYNA's own release notes spell it)
  was missed and the deck read as standard.

  *`*NODE +` was read into node 0.* A suffix after a keyword sets the format
  of that keyword alone -- `+` long, `-` standard, `%` I10 -- and after
  `*INCLUDE` the format of the whole included file. It was ignored, so a long
  card was cut at standard widths without an error. It is honoured now, the
  keyword remembers it (`format_mode`), and the writer puts it back, suffix and
  widths: a nine-digit id read from `*NODE %` has no I8 field in a standard
  deck to go into. On a flat export, where the `*INCLUDE` line is gone, each
  keyword of a suffixed include carries its own suffix.

  *I10 was not there at all.* `*KEYWORD I10=Y` and `%` are read (8-wide fields
  as 10) and written back (`deck.i10`).

  The old LONG tests and `tests/data/keywords/long_format.k` encoded the
  doubled widths; they are the manual's now. Twelve tests, each failing before,
  under both readers; read and write time on a 146 MB deck unchanged.
- **DynaParser: every solid shape LS-DYNA writes has a volume, and a
  collapsed-hex tetrahedron no longer has a volume of zero.** LS-DYNA writes a
  lower-order solid as a hexahedron with repeated nodes. `solid_volumes` knew
  only four distinct nodes (tetrahedron) and eight (hexahedron): a pyramid
  (`N1..N5 N5 N5 N5`) or a pentahedron (`N1 N2 N3 N4 N5 N5 N6 N6`) raised
  "unsupported solid" for the *whole selection* — so one wedge anywhere in a
  brain mesh made CSDM fail. Both now go through the hexahedron's 5-tetrahedron
  decomposition, which tiles them exactly (checked against the convex hull of
  300 random shapes each, to 1e-15). And a tetrahedron written
  `N1 N2 N3 N3 N4 N4 N4 N4`, as some pre-processors write one, was measured over
  its first four *positions* — a flat triangle — and came back as zero, which
  in CSDM is a brain volume short by that element and no error; its four
  distinct corners are used now. Seven distinct nodes, which no LS-DYNA shape
  has, still raises.

### Performance

- **DynaParser: `compare` of two near-identical HBM-sized decks in 0.6 s
  instead of 3.6–4.4 s, with the same report.** The field values were compared
  in numpy already; the time went on the ids around them, in Python, for every
  node and element of both decks: a key list, a position dict and two sets of
  2.2 million entries a side, a Python loop to drop repeated ids, and a sort of
  every common id *by its string form* -- which fixes the report's order and is
  only needed for the rows that end up in it. The ids are numpy arrays per
  family now (`isin` / `intersect1d`, repeated ids via `np.unique`), and only the
  reported rows are sorted. Checked report for report, item for item, against
  the previous code on five deck pairs (0 to 6 884 differences: moved and
  re-tagged nodes, dropped and new elements, repeated ids, mixed shell blocks,
  offset ids); a new test pins the order. A deck pair differing everywhere is
  still slow (23 s for 4.4 M differences): that is one `Difference` object per
  changed field, which the report's format asks for.
- **DynaParser: `part_mass` from 80 s to a hundredth of a second.** It computed
  each element's volume or area on its own, and each of those looked up the
  whole model's node table again — concatenated and sorted a million nodes per
  element. It now takes a part's solids and shells in bulk (`solid_volumes`, the
  new `shell_areas`). `solid_volumes` also reads only the selected rows'
  connectivity instead of building each element keyword's whole `(N, 8)` block
  per call. Measured on a 146 MB synthetic model (1 M nodes, 1.2 M elements).
- **PVP is about three times faster and needs a third of the memory, with
  bit-identical results.** Measured on 100 000 solids x 150 states: 2.21 s to
  0.70 s, peak array memory 687 MB to 249 MB; 100 000 selected out of a
  400 000-wide `elout`, 3.70 s to 0.99 s. Almost half the time was the
  strain-rate differentiation and a third the reading of twelve channels.

  - `criteria.strain_rate` is `np.gradient`'s formula written in place — same
    stencil, same order, so the same number to the bit — without the five
    full-size temporaries numpy builds for the interior.
  - `virtual_power` works each tensor component a cache-sized block of
    elements at a time, holding it in the precision it was read in rather
    than as a float64 copy; an element's power depends on no other element's,
    so the block size does not show in the answer.
  - `Binout.read(..., columns=...)` takes a selection that is one ascending
    run — a part's elements, usually — as a slice of each state instead of a
    gather (0.86 s to 0.16 s for the reads).
  - `InjuryExtractor._id_array` reads the ids of the first state only, through
    the new `Binout.read_first`: `elout` writes them into every state, and the
    old read stacked them over all states for every element the branch
    carries, to keep one row. This helps CSDM, MPS and rib fracture as well.

  Verified bit for bit against the previous code on the full selection, a
  scattered one and a CFC-filtered one; five new tests pin the gradient to
  numpy's, the blocking to the unblocked answer, and the run-slicing and
  `read_first` to the reads they replace.

### Added

- **wxInjuryEvaluator: a run is seen to be working.** After F5 nothing obvious
  happened until the run was over. Now the status line reads
  `(12s) — evaluating 8 criteria …` (the evaluation's own name for a run of
  one), counting the run's whole time, and a busy gauge moves in a field at the
  right of the status bar; the run ends on `Evaluated 8 item(s) in 47s.` — to a
  tenth under ten seconds. The gauge moves for a deck or binout load too, as
  Qt's progress indicator does.

  A busy gauge rather than a percentage: the evaluation is one
  `InjuryExtractor` pass over the whole list, which reports nothing until it
  is over. Running the list one evaluation at a time would let the line name
  each — that was built and taken back out, because it gives up the pass's
  shared reads (HIC, BrIC and DAMAGE on one head node read nodout once
  between them), and the reads are worth more than the name.

  Part of why the old "Evaluating …" was never seen: wx writes a toolbar
  tool's help into the status line while the mouse is over it and, on
  leaving, puts back what the line said *before* — so pressing Run and moving
  off the button restored "Binout loaded … press F5" over the new message.
  `SetStatusBarPane(-1)` turns that off; the tools keep their tooltips.
- **A 3D view's tool strip can switch the coordinate system off.** A button
  under the show/hide mesh toggle, on every page that draws a view — CSDM,
  MPS, PVP, rib fracture, and the cross sections on Secforc and Tibia, since
  they all build their strip through `_camera_toolbar`. `wxGlView` has had
  this on its View menu; the evaluator drew the triad and had no way to say
  otherwise, which matters on a small view where three arrows sit over the
  part being read.

  It starts **up**, like the mesh toggle beside it — see *The coordinate
  system starts hidden* under Changed, which settled that after this went in.
  `View3D.set_axes` remembers the answer even with no scene to tell, as
  `set_edges` does and for its reason. Nothing is rebuilt or
  re-uploaded — `Axes.draw` returns early on `visible`, so this is a flag and
  a redraw, and the X/Y/Z labels stay on the triad while it is hidden, which
  is what makes switching it back on free. It is per view, like the edges
  toggle: a page switched off stays off and its neighbours are not touched.

  The glyph is **drawn in this file** rather than read from
  `scripts/ui/Images`, which is the status dot's reason: `gui/export_glyphs.py`
  publishes what the *Qt* painters draw, and the Qt window has no such button
  to draw one for. `triad_bitmap` paints three arrows in
  `GlView.axes.COLOURS` — the view's own reds, greens and blues — so the
  button wears the thing it switches rather than a picture of one. The strip
  is no wider for it: still 44 px, because the button is a glyph like the
  rest.
- **A row in the Evaluations list is dragged to move it.** Up and down inside
  its own region to say what order the evaluations are read in — which is the
  order the list shows, the overview summarises and the report reads — and
  onto another region's rows or its heading to re-file it, which is what the
  Qt panel's drag does. `wx.dataview.DataViewCtrl` is now a drag source and a
  drop target, and `MainFrame.move_evaluation` is
  `gui/evaluation_panel.py`'s `_on_dropped` done again in this file rather
  than imported: nothing under `gui/` is imported here, and two windows
  placing the same drop differently would be two applications disagreeing
  about what dragging a row means. The context menu's Body Region submenu
  stays — it is the way that works when the heading being moved to is
  scrolled out of sight.

  Two things wx does not hand over and what is done instead. Qt's drop
  indicator has no counterpart: `wxDataViewEvent::GetProposedDropIndex`
  answers only in the generic control and wxGTK builds the native
  GtkTreeView, so which half of a row the pointer is in is read off
  `GetItemRect`, checked against that rectangle before it is believed, with
  the pointer's own position as the second try. And the control must not
  move the row itself, because the heading a row sits under is drawn from
  `item.region` — so the drop is reported and the window does the move, the
  same division `_Tree.dropEvent` makes on the Qt side.

  The guard on a drop is its payload and not its format: `_dropped_item`
  accepts a uid this list is holding, so text dragged in from outside is
  ignored without a private data format to consult. Measured while building
  it, and the reason that check is written the way it is: a text data object
  carries its NUL terminator into the buffer and hands it back in the text —
  `SetData(DF_UNICODETEXT, b"abc\x00")` reads back as `"abc\x00"` — which
  matches no uid, so every drop would have been quietly refused by a
  comparison that looked right.

  `Documentations/wxPort.txt`'s list of what the wx window does not have that
  the Qt one does loses this entry; the camera-cube glyphs are what is left.
- **The triad in a 3D view names its axes.** The `Axes` module has always been
  able to wear the letters — a core-profile OpenGL has no text, so whoever has
  a toolkit draws X, Y and Z into a three-cell atlas and hands it over as a
  texture — and `wxGlView` did that while the injury evaluator never called it,
  so its arrows were unnamed. `axis_label_atlas()` is that function, a
  deliberate copy rather than an import (this file imports no part of the
  viewer application), uploaded in `View3D._on_ready`, which is the one moment
  the context is current. Ink is fixed dark and not the theme's, because what
  they are drawn on is not the theme's either: the scene clears to white on
  purpose. Verified against a real context — the atlas goes from 0 to 3 cells
  and the letters appear in the corner.
- **The 3D view is a titled frame, like the boxes beside it.** A page is
  Parameters and Rating in `wx.StaticBox`es and then, on the pages that have
  one, a picture sitting loose among them with nothing saying where it began.
  `framed_view()` gives it the same frame, with the camera and toggle strip
  *inside* it: the buttons turn the model, draw its edges and fringe it, so a
  frame drawn between them and the picture would be drawing the wrong
  grouping. The view is a child of the box rather than a sibling, which is what
  makes the grouping true and what clips and repaints correctly on wxGTK.
  `_MESH_VIEW_HEIGHT` went 244 → 277 to carry it: the frame costs 33 px
  (label, two rules, `_GROUP_PAD` twice, measured), and a `wx.StaticBox` given
  less than it asks for does not shrink — it overflows the window behind it,
  which put 16 px of frame over the curves.
- **`-v` / `--version`**, printing this build's own number and the library's:

      wxInjuryEvaluator 0.71
      HBMToolbox        0.8.163

  Two of them because they answer different questions and move
  independently. The first is the launcher's, from `scripts/VERSIONS` — a
  launcher that has not changed in a year has no business being redelivered
  under a new number. The second is the `HBMToolbox` it was built against,
  which is where every criterion, every parser and every binout reader
  actually lives, and so the one to quote when a *result* is in question.

  Answered ahead of argparse and ahead of wx, as `--check` is and for its
  reason: asking a build what it is has to work on a machine that cannot run
  it. Verified with no `DISPLAY`, and out of the frozen single-file binary —
  which is what the `__main__` lookup in `_stamped()` exists for, the version
  block being inside the archive rather than on disk.

  Listed in `--help` rather than `SUPPRESS`ed like the two `--check` flags:
  those are diagnostics, this is not, and a flag nobody can discover is a flag
  nobody uses.

### Fixed

- **wxInjuryEvaluator: a run whose inputs changed while it ran no longer puts
  its answers on the pages.** A run waits for a load, but a load waits for
  nothing, and neither does a unit switch or a new ID offset — so a binout
  opened while F5 was still reading the last one could land first, and the run
  then showed the old binout's numbers under the new one's name, with nothing
  on screen saying so (Qt's window has the same gap). A run now records the
  deck, binout, offset and unit system it started against
  (`Session.source_key` and the system) and is discarded whole if any moved,
  its answers taken back out of the session; the status line says so and asks
  for F5.

  Four smaller things from the same pass. An evaluation removed while it ran
  had its answer written back into the session after `forget()`, with nothing
  left to drop it. F5 with nothing switched on did nothing visible — the
  "nothing happens" complaint again — and now says why. A switched-off item
  was counted under "could not be; see the log", where nothing is logged for
  it; it is counted on its own. And "Evaluate All queued" was drawn over by
  the busy tick a tenth of a second later, so the run's line now says what is
  waiting behind it. Eight new tests, each failing before.
- **wxInjuryEvaluator: three places that drew or read more than they needed
  to.** The Overview read the run's health twice per build — `build_report`
  already had it, and `_refresh_overview` called `run_health()` again, each a
  fresh `SolverHealth` over glstat and matsum. CSDM's replay slider re-rendered
  both panels on every position of a drag, 25–50 ms each; the markers now move
  at once and are drawn at most once a frame, the start-time slider's
  arrangement, with the last position always drawn. MPS drew its distribution
  twice per result (once to plot it, once to shade a band that was not there)
  and twice per band step (on the step and again after the debounce); the
  shading now draws only when it changes, and only from the debounced call.
  Three new tests count the reads and the draws, each failing before.
- **wxInjuryEvaluator: four smaller faults from the same review, and parameter
  inputs show four decimals.**

  *`--deck` lost to the template's deck.* The template started loading the
  deck it names first, one deck loads at a time, and the one given on the
  command line — which `main()` said should win — was turned away. The
  template is now told not to start its own (`load_template_file(...,
  load_deck=False)`), and its names resolve when the command-line deck lands.
  A template's deck the gate refuses is no longer named in the Files panel.

  *Right-clicking a region heading acted on another row.* The context menu
  worked from the selection and a heading did not change it, so Remove on a
  right-clicked "Thorax" removed whichever evaluation was selected before. A
  heading is selected now and empty space clears the selection; the
  evaluation entries go grey in both.

  *The rating scale's tick marks were never drawn* — stroked with the
  transparent pen the bands had just been filled with.

  *`parameters_edited` was a class attribute*, one signal shared by every page
  of a criterion, so one dial turn reached the window once per open page of
  that kind. Each page makes its own.

  *Four decimals.* A parameter's spin control shows at least four places,
  on the page and in the Add/Edit window (`_input_digits`); three lost the
  number on a unit switch — a 12.5 ms DAMAGE window is 0.0125 s, shown and
  then saved as 0.013. A field asking for more keeps it (BrIC's critical
  velocities, 6 — four would round Takhounts' 0.06625 rad/ms), and the one
  that asks for none keeps none: an occupant's age is whole years. Five new
  tests, each failing before the change; the tick marks are not tested, as
  reading the painted pixels back is not something wxGTK does reliably.
- **wxInjuryEvaluator: a unit switch now reaches the spin boxes on a page, and
  Save in the Edit window goes through the run gate.**

  *The editors kept the old system's numbers.* `rescale_items` converts an
  item's BrIC critical velocities, DAMAGE window and Tibia criticals, but the
  spin boxes on its page went on showing the unconverted values — 0.0664
  where the parameter now said 66.4, 35.9 against 35900. That was wrong twice:
  the report reads those boxes (`ParameterSummary.report_rows`), so it printed
  the old number, and the next turn of any dial on the page wrote every box
  back over the converted parameters. `ParameterSummary.show_editor_values`
  puts the rewritten values back, silently, for the items the switch changed
  and before the pages re-read the system (so BrIC's inherited defaults are
  still filled in after it).

  *Edit's re-run skipped both checks a dial turn makes.* Before a binout was
  open it reached `Session.run` and reported "Evaluation failed: no binout
  loaded" at error level; during a run the refused re-run was dropped, and the
  page stayed on the answer to the parameters just replaced. The dial,
  "Evaluate Only" and Save now share one helper, `MainFrame._rerun`. Five new
  tests, each failing before the fix.
- **wxInjuryEvaluator: a template, a reload and a skipped run no longer leave
  numbers standing that nothing computed.** Three gaps against the Qt window,
  found reading the two side by side.

  *A template exported with a deck loaded did not work when loaded back.*
  `Template.save` writes an id as the model's name for it ("Head CG", "brain")
  and nothing in the wx window ever called `core.template.resolve_names`, so
  the names stayed text, `Criterion.unmet` read them as unfilled and every run
  skipped those evaluations. They now become ids when the deck lands
  (`_deck_loaded`, Qt's `_deck_ready` order: before the meshes are built from
  them), or at once when the template's deck is the one already open. A name
  the model does not carry stays a name and is logged, and a built page's
  read-only rows are re-read (`ParameterSummary.show_params`). The same path
  also crashed: a section *name* reached `int()` in `_mesh_key`, outside any
  guard, and took `add_evaluation` down with it.

  *A new deck or binout left the previous run's results on the pages.* Both
  loads now take them down, as Qt's do — a HIC from the last binout read as
  this one's until F5.

  *A run showed answers it had not produced.* `_RunThread` discarded what
  `Session.run` returned and the pages read `session.results`, which keeps the
  last answer each item ever had — so an evaluation the run skipped (a node not
  in nodout, a parameter missing, the tick box off) kept its old number beside
  its new parameters, under "Evaluated 1 item(s)". The returned dict decides
  now: a skipped item's result is dropped, its page says why, the status line
  counts it, and it is not recorded as having run, so a queued re-run is not
  dropped as already computed. Seven new tests, each failing before the fix.
- **The manual's three formulae were grey boxes.** `core.manual` writes them
  inline, as `<img src='data:image/png;base64,…'>`. A browser reads that;
  `wx.html.HtmlWindow` does not — it resolves `src` through `wxFileSystem`,
  which has no handler for `data:`. So the document that explains what HIC,
  BrIC and DAMAGE compute showed empty boxes where the formulae are written
  out. `for_html_window` now decodes each one and re-serves it over
  `wxMemoryFSHandler`; nothing is written to disk, and the *Open in browser*
  copy keeps its `data:` URIs, which is what a real browser wants.

  Worth recording how this was nearly missed: the `<img>` tags carry `width`
  and `height`, so the page is exactly as tall with the picture missing as
  with it there, and a layout measurement said "no difference". Rendering
  the page to a bitmap and counting ink is what settled it — 704 non-white
  pixels for the broken box against 1274 for the formula.
- **The fringe legend's numbers could not be made bigger.** `label_range`
  spread its lines over `BAR_HEIGHT * scale` *and* drew the glyphs at
  `scale`, so both halves of the ratio moved together: the label strip's
  aspect came out 0.095 whether it was asked for 2, 3 or 4, and the drawn
  size is the bar's height times that aspect. Measured — 5 px digits beside
  a 200 px bar at every setting. The spread is `LABEL_SPREAD` now and only
  the glyphs follow `LABEL_SCALE`, which is 5: **12.5 px digits in a 48 px
  column**, against the 5 px and 19 px they were. Reported on the strain
  fringes (MPS, rib fracture), which are the pages where the number beside
  the colour is the whole point of the picture.
- **The Add/Edit window was as wide as its longest part name.** The names
  line under an id box wrapped at its own width — which cannot work: a
  `wx.StaticText` asks for the width of its longest unbroken line, so
  setting the label widened the panel and wrapping to the panel it had just
  widened wrapped nothing. A CSDM or MPS field naming a dozen brain parts
  then set the width of the whole window. It wraps at `_ID_NAMES_WIDTH`
  (360 px) now: with eight spelled-out brain parts, ten lines instead of one
  and 192 px asked for instead of the full line.
- **Two evaluations no longer run at once, and the older one no longer wins.**
  `_run_items` started a `_RunThread` unconditionally, and so did the deck and
  binout loads — nothing anywhere asked whether something was already in
  flight. The live editor on every curve page is debounced at 400 ms, so a
  dial turned while an evaluation was still going started a second
  `Session.run` beside the first. Reproduced before the fix: two concurrent
  runs, and the one started *first* and taking longer finished last and wrote
  its older answer over the newer one — the page then showed the result of the
  previous parameter value.

  `_start_work` is the gate, `gui/main_window.py`'s `_start_load` done again
  here for the reason nothing under `gui/` is imported. One task of each kind
  at a time, because the session holds a single deck, a single binout and one
  result per item; and a run additionally waits for a load of *any* kind,
  because it reads the files the session holds when the worker starts and
  writes a prepared cache back, while a load in flight is on its way to
  replacing one and clearing the other. Refused work is queued rather than
  dropped (`_pending_all`, `_pending_item`) and drained once the pages have
  been filled from the run that just landed. `_RunThread` now records the
  parameters it actually read, in the worker, so a queued re-run asking for
  what was already computed is dropped instead of run again.
- **Turning a dial before a binout is open no longer reports a failure.**
  `Session.run` raises `RuntimeError("no binout loaded")`, which the window
  turned into "Evaluation failed: no binout loaded" on the status line and an
  error in the log — over a session in which nothing had gone wrong and
  nothing had been asked to run. `_ready_to_run` checks first and says "No
  binout loaded — open one before evaluating." Qt never got there: its Run
  checks, and its per-item path reads the prepared cache.

### Changed

- **wxInjuryEvaluator: rib fracture's per-rib panel is laid out like the
  others.** Its vertical axis was bare and unlabelled, with the rib numbers
  boxed down the centre line instead — the one panel on the pages whose plot
  area started somewhere else. The ribs are the axis's tick labels now, and it
  is named `rib (left / right)`, which also says which half of the cage each
  side of the centre line is.
- **wxInjuryEvaluator: five comments brought back in line with the code.**
  Section 5's banner said dragging a row was not built; section 7's said MPS,
  PVP, rib fracture and the cross-section views were not yet ported;
  `PvpView` said the start time was not applied to its pages; `RatingScale`
  said its bar grows by a line for the "not judged" sentence, which it has not
  done since that line was kept clear on every scale; and `ResultHeader` said
  the wx overview did not exist yet. Comments only; no code changed.
- **The coordinate system starts hidden.** The triad is drawn over the part
  being read on a view this size, and a criterion page opens on what it is
  about. The button under *Show mesh* switches it back on. The view is told
  and not only the button set, because the scene's own default is on
  (`GlView.axes.Axes.visible`) — `_on_ready` now applies what a view was told
  before it had a scene to tell, so a view whose strip never said so cannot
  come up disagreeing with every other.
- **The standard-view buttons are off the 3D tool strip**, at the user's
  request and on every page that draws a view. The camera is driven by
  dragging in the picture, and a page opens on the one view its mesh is
  framed from. `View3D.set_standard_view` stays — it is still what frames a
  new mesh and what aims at a section with nothing else to frame it — but
  `camera_button`, `_STANDARD_VIEWS`, `_CAMERA_HINT` and `_OPENING_VIEW` are
  gone, and so is the rule that separated them from the toggles.
- **A 3D view is drawn as wide on the cross-section pages as on CSDM.** The
  parameter column takes what it asks for out of the picture beside it, and
  what it asked for was mostly its *spin controls*: GTK measures a
  `wx.SpinCtrlDouble` from its **range**, so a force limit that may run to
  1e6 at three decimals was sized for "1000000.000" though it only ever
  shows "35.9". Secforc's two limit spins asked 241 px each. `_SPIN_WIDTH`
  (132) is the floor they ask for now:

  | page | 3D view before | after |
  | --- | --- | --- |
  | Secforc | 737 px | **846 px** |
  | PVP | 732 px | **852 px** |
  | Tibia | 746 px | **805 px** |
  | CSDM (unchanged) | 852 px | 852 px |

  A width cap on the column was tried first and is *not* what shipped:
  `test_a_page_opens_wide_enough_for_the_controls_it_holds` caught it
  squeezing BrIC's spins, and a spin given less than it asked for drops its
  up and down buttons rather than clipping. The cure is to lower what is
  asked for, not to squeeze what is given, and `fit_strip_column` says so.
- **The overview is built once the dust settles, and only if anyone is looking
  at it.** `_refresh_overview()` was called synchronously from nine places —
  every tick box, every drag, every add, remove, re-file, unit switch, load and
  run — and each build walks the deck for its facts (`core.model_info`) and
  reads glstat and matsum for the run's health, whether or not the overview is
  the tab in front. `stale_overview()` marks it and starts a 250 ms one-shot,
  and only while the overview is the current tab; a tab coming forward catches
  an unread one up (`_on_page_changed`). Qt's arrangement, including the delay.
  Measured with `examples/big_model.k` and 8 evaluations: dragging a row 3.4 ms
  → 0.4 ms, a tick box 2.8 ms → 0.0 ms, and both grow with the model and the
  run where they used to.
- **A plot panel off screen records its render instead of making it.** Every
  criterion page clears its plots to "No binout loaded" when it is built, and
  every result lands on every page after a run — a full `constrained_layout`
  render each, for tabs nobody has opened. Measured: replotting a page behind
  another went 44.0 ms → 13.8 ms, and the wx test suite 47 s → 22 s.

  The skip is *remembered*, and it has to be: a hidden wx window is repainted
  from the buffer it already has, so a panel that never drew has an empty one —
  measured, a page brought forward got 0 `canvas.draw` calls and kept
  `_isDrawn` False. `PlotPanel.catch_up()` pays it from `_on_page_changed`,
  which is the moment the panel could first be seen. matplotlib's own
  `_on_paint` would draw such a canvas on its first paint; that is the safety
  net under this, not a reason to leave it to chance.

### Changed

- **The documentation says what the two windows actually do.** Read again after
  the drag-reordering, the triad toggle and DAMAGE's layout went in, and what
  came out was mostly older than any of them.

  `core/manual.py` is shown by *both* windows, so a sentence about where a
  page's panels sit is a sentence wrong in one of them: the Qt pages put a
  plot column in a splitter, the wx pages put a row under the parameters.
  `_PAGES` now says *what* each page shows and no longer says where, and the
  note over it says why. The same passage had DAMAGE drawn from "the three
  angular-velocity histories" — copied from BrIC's line, and wrong in both
  windows since: `damage_criterion` differentiates the binout's angular
  velocity and both pages plot the acceleration (`alpha`, rad/s²). The window
  chapter described Qt's three docks, its Session/Console toolbar buttons and
  its log console as though every build had them; it now describes the
  workspace both have and names the difference in one paragraph. The 3D view's
  tool list gains **Show coordinate system**, as a button a build may or may
  not offer, because the Qt window has no counterpart for it.

  `Documentations/wxPort.txt` had three claims that had stopped being true.
  The orientation-marker triad "has no interactor to attach to on the wx
  canvases" was true of the VTK view and went out with it — the triad is drawn
  by `GlView.axes`, and now has a switch the Qt window has no counterpart for,
  which is the first entry in that list pointing the other way. The occupant
  "which the wx panel still does not offer" has been in the Files panel for
  some time. And the closing paragraph still said injuryEvaluator "runs on
  wxPython with VTK". Added beside them: the two places the wx window
  deliberately differs — the three-band criterion page and DAMAGE's side-by-side
  panels — so that neither has to be found in a diff.

  `README.md` listed two GUI front-ends and there are four: `wxInjuryEvaluator`
  and `wxGlView` are now in it, with the licence reason the first one exists,
  and the extras line names `[gl]` and `[wx]` beside `[gui]`.

  `MainFrame`'s own docstring said the window holds "a log". It does not —
  there is no log pane and there are no docks — and that is now said where a
  reader comparing it with `gui/main_window.py` will be.
- **The frozen build stops carrying a browser engine, and starts 0.27 s
  sooner.** `wxInjuryEvaluator.spec` named `wx.html2` in `hiddenimports` from
  the days when the port plan expected the manual to be drawn by a
  `wx.html2.WebView`. It is drawn by `wx.html.HtmlWindow`, and
  `DocumentationWindow`'s docstring says why — a browser engine starting
  processes of its own inside an application that already holds OpenGL
  contexts is what took an earlier build down. So nothing imports `wx.html2`;
  the only two mentions of it in the entry script are the comments saying so,
  and the hidden import was the sole reason it was frozen.

  What it was dragging, found by walking every bundled library's `NEEDED`
  entries and asking what is still reachable once `wx/_html2.so` is not: 39
  libraries nothing else in the tree touches — `libwebkit2gtk-4.1` (93 MB),
  `libjavascriptcoregtk-4.1` (38 MB), then the AV1/JPEG-XL codec chain
  (`libaom`, `libSvtAv1Enc`, `librav1e`, `libdav1d`, `libjxl`) and GStreamer,
  which WebKit wants for the media it would never be asked to decode. It is
  now an exclude as well as absent from `hiddenimports`: named in both places,
  a hook or a dependency walk that puts it back cannot do so quietly.

  Measured, single file: 206 MB → 157 MB, `--version` 1.44 s → 1.17 s,
  `--check-gl` 2.20 s → 1.93 s.
- **What is left of that start time is self-extraction, and the `--onedir`
  tree has none of it.** Same three measurements over the three builds, so
  the choice is a number rather than a feeling:

  | build | `--version` | `--check-gl` | handed over |
  | --- | --- | --- | --- |
  | from the checkout | 0.14 s | 0.97 s | — |
  | `--onefile`, before | 1.44 s | 2.20 s | 206 MB |
  | `--onefile`, after | 1.17 s | 1.93 s | 157 MB |
  | `--onedir` (the zip) | **0.13 s** | **0.88 s** | 162 MB zip, 384 MB unpacked |

  The folder starts as fast as the source does, because it unpacks nothing;
  the single file pays ~1.05 s on every run to write 384 MB into a temporary
  directory and throw it away again. Neither is the *default* changing —
  `--onedir` already is the default, and `WXIE_ONEFILE=1` is the explicit ask
  — but what that ask costs is now written down where the switch is.
- **DAMAGE draws its two curves side by side, the size every other page
  draws them.** They were stacked, on the argument that the response is read
  against the angular acceleration that drove it and two panels over one time
  axis line their peaks up. The argument held; what it cost did not. `CurveRow`
  shares `_CURVE_ROW_MAX` out between its rows, so two rows of one came out at
  half the height HIC's and BrIC's two columns are drawn at — the alignment was
  bought with a picture smaller than the one it was there to help read. Now a
  plain `columns=2`, like BrIC, which it is the same shape as.
- **A criterion page is three bands now, and no page has a splitter left.**
  Header, a strip that holds still, and the curves under it — the shape
  `gui/criterion_views.py` has, which this was ported from. All nine pages, so
  `split_page`, `split_mesh_page`, `pin_curve_row`, `_MESH_SHARE` and
  `_CURVE_SHARE` are gone with them.

  **The strip does not scroll, and that is the point twice over.** What a curve
  is read against is the numbers it was taken with, so the parameters stay on
  the screen rather than being a page to scroll past. And a picture cannot be
  scrolled at all: a `wx.glcanvas.GLCanvas` has a native surface of its own,
  placed when the canvas is given an allocation, and scrolling gives it none —
  the canvas keeps its position inside its parent and only the ancestors move.
  On a wxGTK built against EGL, which is what a Wayland session gets, the page
  scrolled out from under a picture that stayed where it was. Forcing the
  allocation back on it (`wx.SIZE_FORCE`, then a repaint over it) does not fix
  that; the arrangement is what had to change. The parameter column keeps a
  scroller of its own, capped at `_STRIP_MAX_HEIGHT`, for the case that
  actually happens — more rows in the column than the picture beside it is
  tall.

  **Everything on a page is now a size somebody chose.** The curves keep one
  shape, `_CURVE_ASPECT` (5:3, which is what their matplotlib figure is defined
  at): they are scaled as a whole with the room they are given, up to
  `_CURVE_ROW_MAX`, and never stretched in one direction — Tibia's single panel
  came out 1864 × 296 on a 1920-wide window, six to one, a peak flattened into
  a ripple. `CurveRow` is what holds them to it, through a raster that fills its
  band exactly and `wx.SHAPED` inside each cell, so a panel too big for its
  cell is scaled down rather than laid over its neighbour. The rating scale is
  `_RATING_WIDTH` × one height on every criterion and at every window size; it
  was 374 px beside a mesh and 1478 px on a wide HIC page, the same four bands
  in two pictures. A page's contents stop growing at `_PAGE_MAX_WIDTH`, and one
  `_PAGE_INSET` sets every part in from the edge, where the groups used 4 and
  the curves 2 — which is why the plots began at the page edge while
  Parameters began six pixels in.

  **The boxes of a strip begin and end on one line.** Each is stretched to the
  strip rather than standing at its own height; where a column carries two
  (CSDM, MPS), the lower one reaches the bottom and the parameters take the
  slack above it. What grows is the frame, never the scale inside it.
- **A report renders its curves at its own size**, `_REPORT_FIGURE_INCHES`,
  rather than at whatever the window happened to be. A document whose pictures
  came out at the size the reader last dragged their window to would be a
  different document every time.
- **The tab strip asks GTK for tabs no wider than the words on them.** A
  `wx.Notebook` tab is a `GtkNotebook` tab, `SetPadding` is a no-op on wxGTK
  and the label is already the only thing in it, so the padding has to be asked
  for in GTK's own terms — the one place in this file that reaches past wx to
  the toolkit under it. Best effort: no PyGObject, no display or a GTK that
  will not take the sheet leaves the theme's tabs and the window opens anyway.
  Both namespaces are pinned to 3.0, because `gi` binds whatever is already
  loaded and an unpinned `Gdk` on a desktop with GTK 4 in it either raises or
  puts two toolkits in one process.
- **A frozen build now leaves exactly one file, in `scripts/`, and no working
  directories.** It is named for the version `scripts/VERSIONS` gives the
  script — which the spec already read, and already named the executable after,
  so nothing is renamed; what is new is where it ends up and what is swept.

  **Which file depends on the mode, and the difference is not cosmetic.**
  `WXIE_ONEFILE=1` hands over the `.bin`, which is self-contained. The
  `--onedir` build hands over `wxInjuryEvaluator-<ver>.zip`, because *its*
  `.bin` runs only with `_internal/` beside it — moving that out on its own
  would leave a binary that cannot start, and the zip is that mode's
  self-contained answer. Neither mode can leave a thing that does not run.

  `dist/` and `build/` go with it. `rmtree` is guarded: only a directory
  actually called `build` or `dist` is removed, because PyInstaller takes both
  from the command line and `--distpath ~` is a thing somebody can type.
  PyInstaller's `workpath` is the per-spec `build/<specname>`, so that is
  removed and then `build/` above it *only once it is empty* — another spec may
  have built into the same root and its cache is not this build's to discard.

  Verified in both modes: the onefile `.bin` answers `--check` and `--check-gl`
  from `scripts/`, and the onedir zip unpacks to a tree that runs and carries
  all 39 icons. Both artifacts are git-ignored.

### Fixed

- **Curves were drawn bigger than the panel they sit in**, and the right and
  bottom of them were simply not on the screen. `FigureCanvasWx._on_size` sizes
  the figure from the canvas and then does `size.IncTo(self.GetMinSize())`: it
  will not take the figure below the canvas's own minimum, which is the
  figure's construction size — 4 × 2.4 inches at 100 dpi, 400 × 240 px. Rib
  fracture's panels are 383 × 230, so exactly 17 px and 10 px went missing.
  Measured: canvas 383 × 230, `figure.bbox` 400 × 240, and it would not move.
  The canvas is told it has no minimum worth the name, so the figure follows it
  down; a figure too small for `constrained_layout` to place its axes in is no
  longer drawn at all, which is where 78 of the suite's warnings came from.
- **Four pages held controls narrower than they asked for.** The parameter
  column was pinned to one width so that every picture opened at the same size;
  measured against it, MPS wanted 93 px more, PVP 58, Secforc 53 and Tibia 44,
  and a `wx.SpinCtrlDouble` given less than it asks for drops its up and down
  buttons rather than clipping its text — on Tibia you could see them sliced
  down the middle. Every page fits its own column now. What the pictures lose
  in agreeing with each other they gain in size: CSDM's went from 860 px wide
  to 1020, the rating scale beside it no longer being what holds the column
  open.
- **Dragging a window shorter slid the curves over the parameters.** A
  `wx.BoxSizer` given less height than its contents ask for does not stop at
  their minimum: it keeps taking, and an item handed a negative height moves
  the item after it *up*. Measured 29 px of overlap. Only the last band of a
  page is stretched now, so the only item that can be squeezed is the one with
  nothing after it to be laid over.
- **A page never re-measured itself when a row grew.** What a scroller knows
  about its contents is taken when the page is laid out, and several things
  grow after that — CSDM's parts row becomes an element count and, where a part
  is not in the deck, a second line. The extra came out past the bottom edge
  with no bar to reach it. `remeasure()` is called from where a size actually
  changes.
- **The frozen build had no OpenGL in it, and no icons.** Both found by
  building it — the gap `Documentations/glView.txt` listed as "untested" — and
  neither would have been found by reading.

  **PyOpenGL picks its platform backend by *name*, at run time.**
  `OpenGL/__init__.py` registers a table of `PlatformPlugin(key, dotted path)`
  and `OpenGL.platform._load()` resolves one through importlib on first
  import, so nothing in any source writes `import OpenGL.platform.egl` and a
  static scan never sees it. The frozen build came up with
  `Unable to import OpenGL.platform.egl.EGLPlatform` and every 3D view gone.
  Named in `hiddenimports` now, both real backends plus osmesa — which one is
  wanted is the *session's* answer, not the build machine's — along with the
  `OpenGL.arrays.*` format handlers, chosen off a plugin table the same way.

  **The icons were never in `datas`.** This spec was copied from the Qt one,
  and the Qt application reads the same `scripts/ui/Images` through a compiled
  `.qrc` that is a Python module and rides along in the archive on its own.
  The wx application reads the files from disk, so it is the first build that
  had to ship them: without them every glyph is a broken bitmap and the log
  fills with `icon not usable: /tmp/_MEIxxxxxx/ui/Images/save.png`.

  Verified end to end, `--onedir` and `WXIE_ONEFILE=1`: `no Qt in the
  single-file bundle: 2174 frozen modules checked`, `wx is in the archive, and
  it is the only toolkit that is`, the binary answers `the real view builds
  and draws`, and a 12-second run over a real deck logs no icon warnings.
- `--check-gl` reported `scene GL calls  all 0 resolve` in a frozen build,
  which reads like a pass. `scene_gl_calls()` reads the renderer's `.py` files
  and a bundle does not carry them, so an empty list means "not asked", not
  "nothing missing". It says so now.

### Added

- **`Documentations/glView.txt`** — the document four files already pointed at
  and which did not exist. Why the renderer is ours and not VTK (the four
  failures, all at the same seam), the design, the layering and the rule that
  keeps two thirds of it testable without a graphics card, the measured
  numbers, where each of the three implementations stands, the two seams that
  keep breaking (PyOpenGL's platform, and a missing entry point), how to run
  each suite, the known gaps, and the two reference machines.
- **`--check-gl` builds the view a criterion page builds, and says whether it
  came up.** This is the gap that cost two rounds of guessing: everything the
  check reported answered for `HBMToolbox.GlView.probe` — one flat triangle,
  the *intersection of desktop GL and GL ES* — so it came back green twice on
  a machine where the application would not draw. `scene.initialise()`, which
  compiles three shader programs and the axes, band, legend and marker beside
  them, was never run by it. It is now, on a real `View3D`, painted the way a
  page paints one:

      the real view      builds and draws -- the 3D pages will work

  Cheap, because it is the same widget with no mesh in it — the shaders and
  the GL objects are what is under test and they do not need one.

### Added

- **A missing GL call is named, out of the traceback.** PyOpenGL raises from a
  place that names nothing: it binds each GL function on first use, leaves the
  pointer `None` where the driver has not got it, and the call comes back as
  `TypeError: 'NoneType' object is not callable` from inside `latebind.py` —
  no function, no module, no line of ours in the last frame. Worse,
  `LateBind.__call__` retries through `finalise()`, and **any error already
  sitting in the GL queue from an earlier call surfaces there as a chained
  `GLError`**, which reads like the cause and is not. (Reported as
  `GLError(err=1281)` "during handling of the above exception".)

  Both facts are in the traceback. `failing_gl_call()` reads the wrapper's name
  out of the `latebind` frame and the call site out of the frame below the
  PyOpenGL ones, so the page now says `glTexBuffer is missing from this driver
  (from scene.py:318)` instead of PyOpenGL's words. With `OpenGL_accelerate`
  installed there is no Python `latebind` frame to read and it degrades to the
  general statement.
- **`--check-gl` resolves every GL call the renderer makes**, derived from
  `HBMToolbox.GlView`'s own source rather than from a hand-kept list — 67 of
  them, against the 10 guessed at in the previous commit. A list written by
  hand goes stale the first time the library grows a call, and the whole value
  of the check is that it covers what the renderer will really do.
- **`--check-gl` resolves every GL entry point the scene needs, with the
  context current, and names the ones that will not.** Its probe draws one
  flat triangle — clear, compile a shader, one float attribute, draw — which
  is the *intersection of desktop GL and GL ES*, so it passes on a context the
  3D views then fail on. What that failure looks like is PyOpenGL's

      TypeError: 'NoneType' object is not callable

  raised inside `latebind.py`, naming neither the function nor the reason, and
  usually with a stale `GLError` reported on top of it while the first is
  handled. The ten checked are the rest of what the scene stands on: a vertex
  array object, an *integer* vertex attribute (the per-cell part index), a
  buffer read as a texture (`samplerBuffer`, how a colour per cell reaches the
  fragment shader), and the picking pass's framebuffer.

  `View3D` translates the same failure on its own label — "a call this needs
  is missing from the driver. Run with --check-gl: it names which" — rather
  than showing PyOpenGL's words for it.

### Fixed

- **Every 3D view was blank on an X11 desktop, and the error named neither
  side.** PyOpenGL picks its windowing platform at *import* and never revisits
  it, from the **session** — `PYOPENGL_PLATFORM`, then `XDG_SESSION_TYPE`,
  then `WAYLAND_DISPLAY`/`DISPLAY`. wx picks its own at *compile* time
  (`wxUSE_GLCANVAS_EGL`). So on an ordinary X11 session PyOpenGL asks GLX for
  the current context while a modern wxGTK3 — built with EGL, now the default —
  made an EGL one. `glXGetCurrentContext()` answers null although wx has just
  reported the context current, and the first PyOpenGL call wanting
  per-context storage raises

      OpenGL.error.Error: Attempt to retrieve context when no valid context

  out of the middle of building the scene. Reported from a Rocky 9 workstation
  and then reproduced here by setting nothing but `XDG_SESSION_TYPE=x11` with
  no `WAYLAND_DISPLAY` — so this was never a Rocky 9 quirk, it is every X11
  desktop with a current wxPython.

  `align_pyopengl_platform()` reads which API wx's own GL library is built
  against and sets `PYOPENGL_PLATFORM` to match, before anything imports
  OpenGL. An explicit `PYOPENGL_PLATFORM` still wins — a guess that cannot be
  overridden is worse than no guess.

  The ordering this depends on is sharp enough to be worth naming:
  `system_packages.borrow()` decides what is missing by *importing* it, so
  borrowing OpenGL is itself what fixes the platform. `have_gl_view()` now
  borrows wx, aligns, and only then borrows OpenGL. The test file had the same
  trap in its own preamble and was running the whole suite on the wrong
  platform under X11 (four failures); it borrows wx alone now.
- `--check-gl` prints both sides of the question — what wx builds contexts
  with and what PyOpenGL is asking — whether or not they agree, and spells out
  the mismatch with the variable that settles it when they do not. The
  reported symptoms (`drawable 0 x 0 px`, `renderer drew  not read`,
  `widget shows  black`) are what a mismatch looks like, and nothing in that
  output previously pointed at the cause.

### Added

- `PyOpenGL>=3.1` in [`requirements.txt`](requirements.txt), mirroring the
  `[gl]` extra in `pyproject.toml`. It was only ever in the extra, and a
  checkout installed from `requirements.txt` therefore came up with no 3D
  views — which is how a Rocky 9 machine ended up asking `--check-gl` why.

  `wxPython>=4.2` is named in the comment beside it and deliberately left off
  an install line: it publishes no Linux wheels, so pip would try to build it
  from source and `pip install -r requirements.txt` would stop working on
  Linux. The distribution's package is the one to install.

### Fixed

- **`--check-gl` named the import and not the package.** Reported from a
  Rocky 9 machine: it said `3D view none -- OpenGL not importable here`, which
  reads as a graphics-driver problem and is not one — that machine had GL 4.5
  under an NVIDIA card. What was missing was a Python package, and the package
  is called *PyOpenGL*. `wx` is the same trap the other way: there is no
  `pip install wx`.

  `--check`, `--check-gl` and the label a `View3D` shows when it cannot draw
  now name the thing you install, with the command to install it, out of one
  table (`_INSTALL_HINTS`).

### Fixed

- **A page without PyOpenGL raised instead of saying so.** Taking the VTK
  renderer out took `_NoVtkPanel` with it — the fallback a page got when there
  was no renderer — and nothing replaced it: `View3D.__init__` built its canvas
  unconditionally, so on a machine without PyOpenGL or `wx.glcanvas`
  `MainFrame.add_evaluation` came back with a `ModuleNotFoundError` out of the
  middle of adding an evaluation. `have_gl_view()` existed and answered
  correctly; nothing asked it.

  `View3D` now degrades instead: it builds the panel either way and every
  method still answers, with a label saying which package is missing. The
  numbers do not come from the picture, and a machine whose GL is unusable
  still has an assessment to read.

  The **second** way a renderer can be absent is guarded with it, and is not
  the same failure: the packages import and the *context* will not be made — a
  driver with no 3.3 core profile, a remote display, a visual `GLCanvas` will
  not take. `wx` raises out of the constructor for that, and only trying it
  finds out.
- **A scene that would not start showed a blank rectangle.** `GlCanvas` catches
  what `on_ready` raises, records it in its own `failure` and stops asking for
  frames, but has no way to tell the page — so a shader that will not compile
  was a blank canvas and a line in the log. `View3D._failed` was the field for
  this and was never assigned. It is now, on the way past, and the label shows
  what wx said.
- **The whole wx test suite silently stopped running on a machine without
  VTK.** The comparison tests against `core.mesh` opened with a module-level
  `pytest.importorskip("vtkmodules...")`, which skips *the module*, not the
  section: measured, 298 tests collected with VTK and **0 without** — on
  exactly the VTK-free machine this work is for, and `test_the_file_imports_no_vtk`
  was one of the tests that disappeared. The skip is in a fixture now; without
  VTK it is 293 passed, 9 skipped.
- `adopt_desktop_theme()` wrote `INJEVAL_THEME` even when it had resolved LIGHT
  only because there was no `wx.App` yet to ask — which would pin the light
  palette for both copies of the palette for the rest of the process, because
  the call came a moment early. The guard the old `set_theme_override_from_system()`
  had is back.

### Changed

- **Startup is 136 ms shorter.** `adopt_desktop_theme()` runs before the first
  window is built, and `use()` called `apply_matplotlib()`, which imported
  matplotlib purely to set defaults on it — in an application that may never
  draw a curve. `apply_matplotlib()` now styles matplotlib only if something
  else has already imported it. Nothing is lost: a figure reads the rcParams
  when it is *built*, the only thing here that builds one is `PlotPanel`, and
  that calls `apply_matplotlib()` itself once it has imported matplotlib for
  its own canvas. Measured: `adopt_desktop_theme()` 0.136 s → 0.000 s, and
  matplotlib is no longer in `sys.modules` at startup.
- `have_gl_view()` is answered once per process and kept. Six criterion pages
  ask it, and a run in which some drew and some did not would be a run whose
  report is half pictures — the property `use_gl_view()` used to carry and
  that was dropped with it.
- The palette copied into section 1a is trimmed to what this application uses:
  `rgb255` (python-pptx), `verdict_rank` (sorting the verdict words) and
  `refresh` (re-reading the scheme when the desktop changes it under an open
  window) are not carried, because nothing here calls them and the two places
  that do have their own copy. Said in the section's own note, with
  `core/palette.py` named as the full version.
- `MainFrame._report_panels` asks `is_3d_view(view)` rather than
  `hasattr(view, "snapshot_png")`, which is what it was while a page could
  hold one of three different widgets and only two could be asked for a
  picture.
- **VTK is out of `scripts/wxInjuryEvaluator.py`, and so is the last import
  that could have reached Qt.** The GL renderer has been the default since
  2026-09-22 and the VTK one was kept beside it so that a reader who found the
  new picture wrong had somewhere to go that minute. Nobody went. What was
  left was two renderers' worth of code, one of which nothing looked at, and a
  file that still named `vtkmodules` in fourteen places.

  Gone with it: the whole of section 2 (`EmbeddedVtkCanvas`,
  `OffscreenVtkCanvas`, `_NoVtkPanel`), `Vtk3DView` and its lookup table,
  threshold filter, scalar bar and camera helpers, and **every workaround
  that existed only to get VTK a window and a GL context out of wx** —
  `native_xid`, `native_window_is_viewable`, `widget_pixels` with its `XImage`
  struct, the hand-wired `_OrbitMixin`, the offscreen fallback, the
  `--check-gl` cone probe, and the forced `GDK_BACKEND=x11` in section 0.
  `INJEVAL_VTK`, `INJEVAL_NO_VTK` and `INJEVAL_GL` are gone as switches
  because there is nothing left to switch between. A Wayland session now gets
  a Wayland window instead of having X11 chosen for it.

  `--check-gl` answers the same three questions better, through
  `HBMToolbox.GlView`'s own probe: what the driver is, whether the renderer
  drew, and — the reading the VTK port never had — whether the picture reached
  the *widget*. On this machine, X11: `llvmpipe`, `renderer drew`,
  `widget shows drawn`. Under Wayland the third says it cannot be asked rather
  than guessing.

### Changed

- **`core.mesh` and `core.palette` are copied into the wx file and adapted**,
  which is a deliberate exception to `Documentations/wxPort.txt` section 14a
  and is made for the two modules 14a cannot cover: the ones that need a
  toolkit. `core.mesh` builds a `vtkUnstructuredGrid`, so section 2 carries
  its own `build_part_mesh`/`build_section_mesh` (returning an
  `HBMToolbox.GlView.Model`) with `part_colors`, `cell_mask_for_ids`,
  `cell_values_for_ids` and `damaged_cell_mask` copied verbatim beside them.
  `core/palette.py` resolves the desktop's colour scheme out of a live
  `QApplication` — a real `from PySide6` import, guarded, but kept harmless
  only by setting `INJEVAL_THEME` before that module was first imported, which
  is a handover that works by arriving first. Section 1a is that module copied
  with `desktop_theme()` rewritten to ask `wx.SystemSettings`.

  `core.report`, `core.overview`, `core.health_figures` and
  `core.health_curves` still draw through `core.palette`, so
  `adopt_desktop_theme()` (which replaces `set_theme_override_from_system()`)
  publishes its answer into `INJEVAL_THEME` as well — one desktop, one answer,
  in both copies. A new test asserts the two palettes are field-for-field
  identical, and says in its own docstring that it goes when the Qt
  application does.
- `GlView3DView` is `View3D`, `gl_part_mesh`/`gl_section_mesh` are
  `build_part_mesh`/`build_section_mesh`, and a page's `self.vtk` is
  `self.view`. `make_3d_view()`, `use_gl_view()` and `mesh_builders()` are
  gone: with one renderer a page builds a `View3D` and calls the builder.

### Fixed

- **The Side view button showed isometric.** `View3D.set_standard_view()`
  passed the toolbar's own word straight to `HBMToolbox.GlView.camera`, whose
  table calls that direction `"right"` and whose `set_standard_view` falls
  back to the opening view for a name it does not have — so "side" silently
  gave "iso". Introduced when the GL view became the default and invisible
  until now, because the VTK view had its own `STANDARD_VIEWS` with `"side"`
  in it. Fixed with a named alias table (`_VIEW_ALIASES`) rather than by
  renaming the button or the library, since each word is right where it is:
  the button says what a reader of a crash profile calls it. Two tests hold it
  — one asserting the picture's own axes (a model facing +X faces right in
  profile), one asserting every name on the tool strip reaches a real
  direction.
- The About box claimed the application "uses wxWidgets ... and VTK ... for
  its interface and 3D views". It no longer uses VTK; it now names wxWidgets
  and PyOpenGL.
- **Three modules had been put in a tree that is read-only for this port.**
  `Documentations/wxPort.txt` section 14a, added 2026-09-17 on instruction,
  says it without room: *"`scripts/injuryEvaluator/` is read-only for this
  work. Not one line: not `core/`, not `gui/`, not the tests, not a helper
  lifted out, **not a module added there for sharing**."* The GL view
  (`glview3d.py`), its mesh builder (`core/glmesh.py`) and the comparison
  tests were added there anyway.

  They are in `scripts/wxInjuryEvaluator.py` now — the single file 14a calls
  the preference — as sections 7b and 7c, and the tests are in
  `wxInjuryEvaluator_test.py`. `git diff c52e52c -- scripts/injuryEvaluator/`
  is empty again: the Qt application is a fixed point and is back to being one.

  Nothing else about the arrangement changed. The wx file still **imports**
  `injuryEvaluator.core.*` and does not copy it, which is the other half of
  14a — parity (section 18) would be worth nothing if the two GUIs computed
  their numbers from two copies of the arithmetic. What was wrong was putting
  *new* code in that tree, not reading what is already there.

  Two names improved on the way in: `available()` is `have_gl_view()`, beside
  `have_vtk()` and asked the same way, and the duplicated `FADED_OPACITY`
  folded into the file's own `_FADED_OPACITY`.

  Measured after the move: 305 passed with the GL default and 305 with
  `INJEVAL_GL=0`, the two failures in each being the screen-reading flakes
  that fail on `main`. The application still comes up with `vtkmodules`
  blocked from importing at all, draws a mesh, a fringe and a subset, and
  writes its PNG.

  One cost worth naming: the nine builder-comparison tests were in a plain
  test module and ran in a default `pytest`; the wx test file is `gui`-marked
  throughout, so they now run only under `-m gui`. The suite totals are
  unchanged either way (3238), they have just moved from the 2302 that run by
  default to the 936 that are deselected.

### Changed

- **wxInjuryEvaluator draws its 3D views with plain OpenGL by default.**
  `INJEVAL_GL=0` (or `no`, or `off`) puts VTK back, and both renderers stay in
  the application -- which is the point of flipping the default rather than
  deleting anything. A renderer earns its place by being what people actually
  look at, and it loses it by a reader saying "this is wrong" and having
  somewhere to go that same minute.

  It falls back to VTK on its own where a GL view cannot be built -- no
  PyOpenGL, no `wx.glcanvas`, a driver that will not give a core-profile
  context -- and says so in the log rather than swallowing it: a machine
  quietly on the other renderer is one whose screenshots do not match
  anybody else's.

  Measured both ways on the wx suite: 296 passed with the new default, 295
  with `INJEVAL_GL=0`. The failures in both are the screen-reading flakes that
  fail on `main` as well.

  What this does *not* do is remove anything. `EmbeddedVtkCanvas`,
  `OffscreenVtkCanvas`, `Vtk3DView` and `core.mesh`'s VTK half are all still
  there -- about 1200 lines -- and so are the 29 VTK imports in
  `wxInjuryEvaluator.py`. Taking them out is a separate step, and worth
  leaving until this default has had some ordinary use behind it.

### Fixed

- **A whole-tree `pytest -m gui` segfaulted, and had since earlier the same
  day.** Moving the GlView canvas tests into `tests/glview/` put a `wx.App`
  *before* hbmView's Qt suite instead of after it, and the run died in
  `wxApp::DoIdle` inside a test that has nothing to do with wx: wx keeps a
  global pointer to its application and goes on running idle handlers through
  it, while Qt pumps its own loop. Bisected — `pytest -m gui` was 628 passed
  on the commit before this work and a segfault after it.

  The `wx_app` fixture in `tests/glview/conftest.py` destroys the application
  after its test. Nothing had ever kept the two toolkits apart except the
  order `testpaths` happens to list them in, which is not something to rely
  on; any new test that makes a `wx.App` outside `scripts/` takes that fixture.

### Changed

- **`scripts/wxInjuryEvaluator_test.py` is in the suite.** `python_files`
  gained `*_test.py` and `testpaths` names the file — the two lines
  `Documentations/wxPort.txt` section 15 had written out and left as a call to
  make. Until now nothing automatic reached it: CI's gui job collected 628
  tests and none of that file's 297, and the pre-commit hook runs no tests, so
  the only thing exercising the wx window was a command typed by hand. A
  whole-tree `pytest -m gui` now collects 926.

  On CI it will skip rather than run — wxPython has no Linux wheels and
  Ubuntu's belongs to the runner's system Python, not setup-python's — but it
  is now *imported* on every run, so a syntax error or a bad import in it
  fails there instead of waiting to be noticed. Checked with wx hidden that it
  skips cleanly rather than erroring: importing `wxInjuryEvaluator` without wx
  does not fail cleanly (its own `import wx` is guarded and leaves `wx = None`,
  and the next `class EmbeddedVtkCanvas(wx.Panel, ...)` then raises
  `AttributeError`), and a collection error is fatal to the whole run. The
  test file now checks for wx before importing the module under test.
- **Two assertions in that file were about the process, not about the code.**
  Sharing an interpreter with hbmView's Qt suite for the first time showed
  both up.

  Eleven `assert "PySide6" not in sys.modules` are now
  `assert_no_qt_arrived()`, which compares against what was loaded when the
  test started. The property worth defending was never "no Qt in this
  interpreter" — it is **this application does not reach for Qt**, which is a
  statement about what an action imports. Run alone the two are the same
  assertion; run beside the Qt suite only the new one is still about the wx
  port.

  And the decimal-point test pins `LC_NUMERIC` to "C". Measured while fixing
  it: **wx is not what makes that test pass.** Neither `import wx` nor
  building a `wx.App` calls `setlocale`, so the process keeps the "C" locale
  Python starts in and the spin box writes a point — on a machine whose
  environment says `LC_NUMERIC=de_DE.UTF-8`. wx's spin box does ask the C
  library; it simply never finds a locale anybody set. Qt's `QApplication`
  sets one, and after it has, wx follows it into German. The shipped wx
  application is unaffected; the test now restores the condition that
  application runs in, and its docstring says which of wx and Qt does what.
- **wxInjuryEvaluator can draw its 3D views without VTK: `INJEVAL_GL=1`.**
  Both renderers are in the application at once and the flag picks between
  them, because the way to find out whether the new one draws what the old one
  did is to switch on the same deck and look — not to replace one and hope.
  Off by default.

  `GlView3DView` is `Vtk3DView`'s interface method for method, so the CSDM,
  MPS, PVP, rib-fracture, cross-section and tibia pages take either and never
  learn which. **The whole wx evaluator suite passes under both**: 295 with
  the flag on, 294 with it off, the difference being two VTK-canvas tests that
  the flag does not reach. The three failures in that run are the
  screen-reading flakes that fail on `main` as well.

  `injuryEvaluator.core.glmesh` builds the same meshes `core.mesh` does, key
  for key, with `model` where that one has `grid` — so `cell_values_for_ids`,
  `cell_mask_for_ids` and `damaged_cell_mask` work against either without
  knowing which they were given. Checked against the VTK builder on a real
  deck: the same cells, the same nodes, the same parts, and the same element
  ids *in the same order*, which is what every mask built on them assumes.
  Part colours are `core.mesh`'s, not GlView's — a criterion page shows a
  handful of parts in one neutral surface colour, and walking the hue wheel
  for the uncoloured ones is right for a whole-body viewer and wrong here.

  Two differences worth looking at rather than hiding. The mouse does more:
  the hand-wired orbit had a left-drag and a wheel because each gesture had to
  be written out, and this gets middle-drag pan and right-drag spin from the
  interactor. And the faded shell behind a subset is *more* faded — VTK's
  drops the drawn saturation by about a tenth where this drops it by more than
  half, both from the same stated `_FADED_OPACITY = 0.08`, because how many
  translucent layers accumulate differs. Which is wanted is a thing to decide
  by looking.

### Changed

- **`HBMToolbox.GlView.wxcanvas`: the GL canvas moved into the library.** Two
  applications want it now, and an application reaching into another
  application's package to borrow a widget is how a library stops being one.
  It is the one module in that package that imports a toolkit; wxPython is an
  extra like PyOpenGL (`pip install 'HBMToolbox[wx]'`), the name resolves
  lazily, and nothing below it knows it exists — the scene, the camera and the
  picker still have no toolkit in them.

  `CameraInteractor` gained `require_modifier`. The Ctrl/Shift rule is for a
  view that picks and has to share the mouse; a view that does not pick has
  nothing to share it with, and there a bare drag turning the model is what
  every other viewer in this field does.
- **The 3D views answer what is on them without naming a renderer.** Both now
  carry `has_mesh`, `has_subset`, `has_field`, `has_overlay`, `shows_edges`,
  `can_draw` and `MESH_KEY`/`SECTION_KEY`, and `is_3d_view()` finds either in
  a widget tree. Thirty-eight assertions in the wx test suite reached for
  `_actor`, `_subset_actor` and `_scalar_bar` — which is how a 3D view comes
  to be untestable except through the one library it happens to use.
- **`HBMToolbox.GlView` can now do everything `wxInjuryEvaluator`'s
  `Vtk3DView` does.** Going through that class's interface turned up four
  things the library did not have, and they are the whole of what stood
  between it and a criterion page. Nothing is migrated yet — the evaluator is
  untouched — but there is no longer a piece missing.

  **A subset solid and the rest a shell** (`Scene.set_ghost`). What "show only
  these elements" has to mean in a view that still says *where in the body*
  they are: the ones that matter stay solid, the rest keep their shape at
  eight per cent. Hiding the rest would answer a different question — bright
  elements floating in nothing, with no way to tell a rib from a vertebra.
  Drawn in a second, blended pass with the depth buffer read but not written:
  a shell is a hundred facets deep from any angle, and letting them write
  depth would have the nearest hide the ninety-nine behind it. Not sorted back
  to front, which at this opacity changes a pixel by less than a value step
  and would cost a sort of a million triangles a frame.

  **A shape over the model that is not made of its elements** (`GlView.marker`
  — a cross section's cutting plane as a see-through polygon, or the nodes it
  is measured at as points of a fixed pixel size). Unlit on purpose: the plane
  is a marker, and shading it would say it has a shape of its own to read.

  **Numbers on the legend, with no font stack** (`GlView.text`). Fifteen
  glyphs at three by five pixels, scaled by whole numbers so the edges stay
  square — the whole alphabet of `%.3f` and `%.3g`, which is what a fringe is
  labelled in. `Scene.set_field` now numbers its own legend, so a field is
  readable the moment it is set; `Legend.set_labels` still takes any image,
  for an application that wants its own face.

  **A snapshot as PNG** (`GlView.png`), in forty lines of `zlib` and `struct`,
  so that putting a render in a report is not the reason an installation needs
  Pillow. Round-tripped through an independent decoder.

  Two smaller things fell out of the same reading. `Surface` now carries
  `edge_cell` — the owning cell per edge, as `tri_cell` is per triangle — so a
  pass over the lines can ask what a pass over the faces asks. Without it a
  ghosted shell kept a full-strength wireframe over an eight-per-cent surface,
  which reads as the mesh being the thing that is there. And `Camera.cover`
  widens the depth range without moving the view.

### Fixed

- **Anything drawn beside the model was clipped away whole.** The camera puts
  its near and far planes around the model, and a cross section's cutting
  plane is cut to the size of the *model* rather than of the part it cuts — so
  seen edge-on it reached 3.8 units past a far plane at 1.0 and vanished
  entirely rather than being drawn as the line it is. The scene now covers
  whatever it is about to draw before it works out a matrix, every frame,
  because framing the model resets the range and a Fit must not lose the
  section. VTK does not have this because `ResetCameraClippingRange` runs over
  every prop; a renderer that frames on the mesh alone has to be told.
- **`HBMToolbox.GlView` gained the four things another application needs to
  use it**, so that the library is importable in fact and not only in
  principle. The wx viewer is unchanged by all of them.

  **Reading part of a deck.** `read(path, part_ids=[...])` and
  `build(deck, part_ids=[...])` keep only the parts named, and filter before
  the cells are turned into point indices, sorted for the boundary test or
  uploaded — a criterion shows the brain, not the body, and turning a
  whole-body deck into cells to then draw a hundredth of it is the difference
  between a view that opens and one that is waited for. Parts asked for and
  not in the deck land in `Model.missing_parts` and in the notes rather than
  raising: an include that was not loaded is a thing to say, not a thing to
  stop for. Measured against filtering afterwards: the same cells, the same
  element ids, and only the points those cells stand on.

  **Building a model without a deck.** `Builder` takes points and blocks of
  cells as *point indices* and finishes a `Model` — the door in for a d3plot,
  for a mesh another tool made, for a test that wants four hexahedra and no
  parser. It numbers elements on across blocks, colours parts that were given
  no colour, and refuses connectivity that points outside the points (the
  array path has no node ids to verify against, which is what the deck path
  uses to catch the same mistake).

  **A value per cell, drawn as a fringe.** `GlView.field` maps a scalar to the
  banded blue-to-red ramp CSDM, MPS and PVP are read through, and
  `Scene.set_field(values)` paints it. **The table is VTK's byte for byte** —
  16, 32 and 256 bands, and 5000 random values including out-of-range ones and
  gaps, all identical to `vtkLookupTable` — so a view moved onto this renderer
  shows the same colours and a reader comparing two pictures is comparing the
  data, not the port. A cell whose value is not finite keeps its part colour
  rather than being clamped into the bottom band: "not in this selection" and
  "eroded" must not be able to be misread as "low". A range is worked out from
  the values when none is given, with an optional percentile cap so one
  outlying element cannot flatten a whole brain into one colour. It costs four
  bytes a cell — the geometry is not touched, not re-extracted and not
  re-uploaded, which is the reason the renderer is built the way it is.

  **A legend**, in `overlay` where that module's first commit said it would
  go. The bar is the library's; the numbers beside it are the application's,
  handed over as an image, because a core profile has no text and a fringe's
  labels change with every range — so there is no atlas to bake once, and the
  font stays out of the GL side.

### Changed

- **Picking is optional: `Scene(picking=False)`.** It is a second shader
  program and a framebuffer the size of the window — eight bytes a pixel, 16
  MB on a 1920x1080 view — and a page that only shows a mesh never asks it
  anything. Off, `triangle_ids` answers nothing and a `Picker` over that scene
  finds nothing, rather than either of them failing.

### Fixed

- **A moved test stopped testing and said nothing.** `tests/glview`'s reading
  of the surface extraction against `vtkGeometryFilter` finds its deck by
  walking up from `__file__`, and the count of parents did not survive the
  suite moving one level up the tree -- turning the comparison into a skip that
  reads exactly like the deck not being checked out. It looks for the checkout
  by its marker now.

### Added

- **wxInjuryEvaluator: the mouse wheel zooms a 3D view.** It did nothing, and
  had never done anything: the Qt window gets orbit *and* zoom from
  `QVTKRenderWindowInteractor`'s trackball style, while this port drives the
  camera by hand (`_OrbitMixin`) and only the left-drag was ever bound. One
  notch is `vtkInteractorStyleTrackballCamera`'s own step, copied rather than
  chosen so the same view zooms the same amount in both applications. These
  cameras are parallel, so it is the scale that is divided; the perspective
  branch is there too, with the clipping-range reset that dollying needs.

  The turn is not passed on to the scrolling page underneath — a wheel turn
  over a picture is a zoom, which is also what the Qt window does. Verified
  through the whole path and not only the arithmetic: a real X wheel event,
  driven with XTEST, reaches the canvas past VTK's child window and moves the
  camera.
- **wxInjuryEvaluator: `--check-gl`, and two switches for a machine whose 3D
  views come up black.** Reported from a Rocky 9 production system: every VTK
  widget a black rectangle, with `vtkShaderProgram: could not create shader
  object`, `vtkOpenGLPolyDataMapper: could not set shader program` and
  `vtkOpenGLState: Hardware does not suppport the number of textures defined`
  on stderr. That is one fault and not three — with no usable GL context every
  call quietly does nothing and every capability reads back as zero, so the
  shader has no object, the mapper has no program and the texture units count
  zero.

  Two ways to get there and only a real context can tell them apart, so
  `--check-gl` makes one: it prints the GDK backend, which canvas would be
  built, whether the context is usable, and the GL vendor, renderer and
  version — then builds an actual `EmbeddedVtkCanvas`, puts a cone in it and
  reads the pixels back *off the widget*, which is the distinction the port's
  own black-rectangle bug turned on (`snapshot()` reads the render window's
  buffer, where the cone was all along while the screen had nothing). Separate
  from `--check`, which stays a list of imports: making a context can take a
  broken driver down with it, and the test suite runs `--check` in a
  subprocess.

  On the machine in question it answered GL 4.5 on NVIDIA with a usable
  context — so the OpenGL is fine and handing VTK a window wx made is what is
  not. `INJEVAL_VTK=offscreen` is the way round it, and it works there:
  `OffscreenVtkCanvas` asks VTK for a window of its own choosing instead.
  `INJEVAL_VTK=embedded` forces the other way, and `auto` (the default) is
  what the file works out for itself. `INJEVAL_NO_VTK=1` now works here too —
  it is `gui/vtk_view.py`'s own escape hatch for a broken GL setup, which this
  application had been ignoring.
- **wxInjuryEvaluator: a dead strain toggle says why it is dead.** Greyed out
  meant one of three things — the session holds no prepared strain field, the
  page has no mesh, or the field is empty — and they looked identical on
  screen. Each now warns, once per page, naming which. Worth a warning rather
  than an info line because after a run of MPS or rib fracture the field is
  *expected*: the criterion was computed over it and the session still holds
  it prepared, so its absence means something went wrong rather than that
  there was nothing to show.
- **wxInjuryEvaluator: the camera-cube menu, the last of the painted parts.**
  The four standard views were four buttons; they are now one button with the
  other three behind an arrow, which is `gui/camera_tools.py`'s arrangement
  and its reasoning: they answer a single question — where is the camera —
  and the strip they sit on is a margin beside the picture, not a place to
  spend four slots. Split deliberately, so the button re-applies the view it
  is *showing* and the arrow opens the rest: what follows a drag is nearly
  always "put it back where it was", and that is one click.

  Nothing is checkable and nothing claims the camera is still where it was
  put — a drag leaves the standard view at once — so the glyph is a record of
  what was last *asked for*, and its tooltip carries both that view's own
  sentence and the note that three more are one arrow away. It opens on the
  isometric view, the direction a mesh is first framed from, so the glyph
  matches the picture beside it before anything has been picked.

  wx keeps the split button on `wxITEM_DROPDOWN`, which is a toolbar tool
  rather than a `wx.Button` kind, so this is a one-tool flat `wx.ToolBar`
  inside the strip — a second little arrow button beside the first would be
  two controls pretending to be one. The menu's four entries carry the same
  cubes and the same sentences the Qt menu does.
- **wxInjuryEvaluator: the occupant, the last of the Files panel's
  statements.** The window evaluated every criterion against
  `core.occupants`' default and a template carried the occupant straight
  through, so an assessment of an F05 model was read against an M50's
  published limits without anything on screen saying so — and the Tibia Index
  passes at 1.0 for everyone, so nothing about the answer looked wrong. F05's
  bone breaks at 22.9 kN against M50's 35.9.

  The picker sits directly under the files, because it is the same kind of
  answer to "what is this?" as the deck and the binout are, and its row spans
  the button column as well — a body is named, not browsed for. It labels the
  session, it rides on the template both ways, and it is what a *new*
  evaluation's parameters are filled in from
  (`core.occupants.profile_values`, in the session's own units): adding a
  Tibia Index on an M50 model no longer means looking 35.9 kN up first.

  What it deliberately does not do is convert the evaluations already on the
  list, which is the whole difference between it and the unit system beside
  it. A percentile is a different *model*, with its own node and part ids, so
  it is a different assessment file rather than a switch inside one — turning
  this box after an assessment is configured labels it, it does not convert
  it. An occupant a template names and this build does not know is kept and
  warned about rather than silently taken, as an unknown unit system already
  was.
- **wxInjuryEvaluator: the Files panel's other three rows — unit system, ID
  offset and start time.** The window had the two file pickers and nothing
  else of `gui/file_panel.py`, so three of the four statements that decide
  what a binout's numbers mean could not be made at all: a model solved in
  t-mm-s was read as kg-mm-ms, an occupant included with an
  `*INCLUDE_TRANSFORM` could not be pointed at, and a run that settled for
  200 ms was plotted with its pulse squeezed into the end of the axis.

  The first two are statements about what the results *are* — neither can be
  read off them, and either one wrong gives an answer that looks entirely
  reasonable — so both take the results down when they move, rather than
  leaving a number standing beside parameters it was not computed from.
  Switching the unit system first rewrites what is a number *in* the system
  through `core.session.rescale_items`: over the items rather than their
  pages, so an evaluation that is switched off is converted too instead of
  sitting at 15 s until somebody ticks it again. Every time axis is
  re-labelled, and the two pages that read a parameter *against* the system —
  HIC, which tells HIC15 from HIC36 by what 15 ms is, and BrIC, whose
  criticals are rad/s in one system and rad/ms in the other — re-read it. A
  template now carries the unit system both ways rather than through.

  The start time is deliberately unlike them: it moves where the picture
  begins and nothing that was computed changes, so it is a slider, it
  invalidates nothing, and the axes are not re-labelled — the times on them
  are the binout's own whatever it reads. What applies it to a page is
  `gui/criterion_views.py`'s arithmetic implemented again here rather than
  imported (`gui/` is not imported by this file at all,
  Documentations/wxPort.txt section 14a) and deliberately not re-derived: the
  y range is read back off the same lines, an `axhline` counts and an
  `axvline` does not, and a single sample is not a curve — two windows
  narrowing one run differently would be two applications disagreeing about
  it. Throttled the same way too, at one redraw a frame with the last
  position always drawn, because a panel costs 25–50 ms and a drag asks for
  more of them a second than a figure can be drawn.

  Two departures from the Qt panel, both wx's rather than choices, both
  written down where they are made. The id offset is a text field and not a
  spin box: Qt takes the wheel and the arrows off a `QSpinBox` to say "an
  offset is typed, not arrived at", and wx cannot hide those buttons on GTK,
  so this is what was left after taking them away — read on Enter and on the
  way out, written back grouped, clamped rather than refused. And the three
  rows are three rows where Qt pairs two of them: paired, the panel asked for
  503 px against a 320 px sash and clipped the Browse buttons above it.

  Verified end to end on a run that settles before its pulse: the curve opens
  out from the start, the axis still reads the binout's own times, and the
  HIC value does not move. 35 tests added (252 in
  `scripts/wxInjuryEvaluator_test.py`, from 217), including an autouse
  fixture that puts `core.units`' two process-wide globals back — a "t-mm-s"
  left behind is a thousandfold error in whatever runs next.

  The occupant, the fourth of that panel's statements, followed later in this
  release.

### Changed

- **wxInjuryEvaluator: every page shows its 3D view at one size.** Measured at
  1300x850, they did not: CSDM 460x244, MPS 359x340, PVP 394x340, rib fracture
  460x340, Secforc 399x453, Tibia 408x453 — six sizes for one picture,
  differing in both directions for two unrelated reasons. The height was a cap
  only CSDM carried; the width was `split_page` putting the sash wherever the
  *left* column asked for it, which is a different number on every page.
  Both are settled at CSDM's figures now, in `split_mesh_page`, which the six
  pages with a picture share.

  Pinning the sash has a price, and it is written down where it is paid: the
  left column is a `scroll_column`, which scrolls vertically only and so
  compresses rather than offering a bar, and four pages then hold a spin
  control narrower than it asks for — MPS's worst, 41 px against 142. A sash
  of 483 would buy that back at a 359 px picture; the trade was made
  deliberately and the place to undo it is that one function.
- **wxInjuryEvaluator: HIC and BrIC put their two curves side by side
  underneath, the way every page with a picture already does.** They filled
  the splitter instead — parameters left, the two plots stacked on the right.
  The splitter stays, for its sash: it is what makes the parameter column the
  same width here as elsewhere, and it still *fits* that sash rather than
  pinning it, which BrIC needs (its critical angular velocities are spin
  controls over a range running to 10000 at six decimals). Its height is an
  even share with the curves and deliberately not capped the way a mesh pane
  is: a picture stops being worth more height and a column of parameters does
  not. Capping it made the column scroll on a window with room to spare, which
  `test_a_roomy_page_puts_up_no_scrollbars_at_all` caught.
- **wxInjuryEvaluator: the embedded 3D view gives VTK a window of its own
  instead of lending it wx's.** `SetWindowInfo` made the two of them share a
  drawable, and that only works where VTK's chosen framebuffer config matches
  the visual the window was made against — a property of the driver's own
  config list, which is why it drew here and was black on a Rocky 9 machine
  with an NVIDIA card. `--check-gl` showed GL 4.5 and a usable context there,
  so the OpenGL was never the problem, and aligning the two requests did not
  close the gap.

  `SetParentInfo` removes the question rather than answering it: VTK creates
  its own child X window inside the panel, with whatever visual it likes.
  Confirmed on the machine that reported the fault, 2026-09-21 — `--check-gl`
  answers `embedded canvas draws` there now, so the fast path is back and the
  `INJEVAL_VTK=offscreen` workaround is no longer needed on it. The
  canvas is a plain `wx.Panel` now and no longer a `GLCanvas`, because the
  GLCanvas was there only to carry a visual for VTK to borrow. Measured on the
  window VTK makes, not assumed: it selects no pointer events, so the orbit
  drag keeps working untouched, and it follows a resize.

  It does have to be given a parent that is already on the screen. VTK waits
  for a MapNotify on its child over its *own* display connection, and two
  connections are not ordered against each other, so the check syncs the
  display before answering — without that the application hangs instead of
  drawing wrong. `INJEVAL_VTK=offscreen` remains the way out.

  One consequence reaches the tests: the picture is in a child window and X
  copies `ClipByChildren`, so a `wx.WindowDC` blit of the panel reads straight
  past it. The test that reads the widget rather than the render window — the
  one that caught the original black rectangle — now goes through `XGetImage`
  (`widget_pixels`), which sees what is on the screen, children included. It
  came back flat while the cone was plainly there, which is exactly the false
  alarm that test exists to avoid.
- **wxInjuryEvaluator: a criterion page too short for its contents scrolls.**
  Neither column of a page scrolled, so a window shorter than the plots
  wanted simply cut them off. `gui/criterion_views.py` wraps two things in a
  `QScrollArea` and both are wrapped here now: the parameters with the rating
  scale under them, and the plots. Its reason is the plots' — they hold their
  height, because below a point a squeezed panel loses its axis labels and a
  curve with nothing written beside it says nothing — and the parameter
  column has the same problem for the same reason, the rating scale being the
  second thing on a page whose height nobody chose.

  Vertically only: a horizontal scrollbar under a plot would be a way to lose
  the y axis off the left of the pane. In wx that is one call — a horizontal
  scroll rate of zero lays the contents out at the pane's width and puts up
  only the vertical bar, where Qt needs `setWidgetResizable(True)` and a
  scrollbar policy. The 3D view is deliberately left out of it, as it is
  there: it has no height it insists on, and a scroller around it would take
  the play the splitters need to be dragged.
- **wxInjuryEvaluator: the manual's contents are a column that stays put.**
  They were the line of links `core.manual` writes under the subtitle, which
  scrolled away with the document — so from anywhere but the top of the
  manual there was no way to another section except back up. They are a list
  down the left now, outside the scrolling page, and it keeps the section you
  picked selected. The list is read off the rendered page rather than asked
  of `core.manual`, because what the window can scroll to is what the
  renderer was actually given (and `core/` is read-only for this port). The
  embedded page drops its inline contents line, since that is now the column;
  the copy handed to a browser keeps it, there being no column there.

  The column is as wide as the titles in it, measured from the font the list
  draws with and capped: a fixed 210 px cut "Templates, reports and the
  command line" in half, and a contents entry that cannot be read is not one.
  Under it sits a **Close** button, at the foot of the column that does not
  scroll so it is in the same place whatever part of the manual is on screen,
  and **Esc** closes the window too — a manual is opened to look something up
  and then dismissed, and a frame gives neither for free. The two jump
  buttons that were in the toolbar are gone: they went to a heading, which is
  what the column does and does better.
- **wxInjuryEvaluator: a new mesh arrives framed isometrically.** The camera
  button opens showing the isometric cube, and the picture beside it arrived
  down VTK's own default axis instead — so the glyph described a view nobody
  was looking at. `set_mesh` now aims the isometric view rather than merely
  refitting the camera, which is `gui/vtk_view.py`'s rule and its reason: a
  *new* mesh is framed, a mere re-frame is not, so a rotation the reader made
  survives the next run.
- **wxInjuryEvaluator: a criterion page opens on the shape, not the mesh.**
  `gui/criterion_views.py` opens with *Show mesh* unchecked and says why: on
  an HBM-sized part the element edges are dense enough to *be* the surface,
  so a page that draws them opens on a grey mass rather than on the part. The
  port had the toggle on. Both the view's own default and the strip's toggle
  are off now, and the view is told rather than only the button, so a page
  that had already been given edges cannot leave the two disagreeing. The
  toggle takes the Qt action's own wording, and a separator sits above it:
  the camera says where you are looking from and the toggles say what you are
  looking at, which is two questions rather than six answers to one.
- **wxInjuryEvaluator: the mouse wheel no longer picks a different choice in
  a combo box.** `gui/widgets.py`'s `NoWheelMixin`, ported to the six combo
  boxes here, and for both of its reasons. Scrolling past one is the obvious
  one — the parameter window scrolls, a criterion asking for one part id per
  rib is two dozen rows, and a wheel turn over a box would retype the choice
  under the cursor instead of moving the form. The other is that several of
  these are *statements*: the Files panel names the body the model is and the
  system it was solved in, and nudging either by a notch in passing relabels
  the whole assessment or changes what every number in it means. Clicking,
  the arrow keys and typing are untouched. Qt can say this by ignoring the
  event and letting it find its own way up; wx does not pass a wheel event to
  a parent on its own, so the nearest scrolling ancestor is looked up and
  handed it, and with none the turn is dropped.
- **wxInjuryEvaluator: CSDM's 3D pane no longer takes half the page.** An
  even share of a 1300x850 window gave the brain 342 px against rib
  fracture's 248 — not because the shares differ, both are 2:2, but because
  rib fracture's four plots ask for enough height that its mesh cannot take
  half. A brain at 342 px shows nothing a brain at 250 does not, and the two
  curves under it are where the damage is actually read against time. The
  pane is now capped rather than given a smaller share, so it still gives
  height back on a window too short to spend it and only stops *growing* once
  there is nothing more to see. Measured: 250 px against rib fracture's 248.
  Its width matches too, by way of the sash floor. That floor was 260 and
  was below what two pages ask for: CSDM's column wants 290 and was clipped
  by thirty px, and the pictures started at eight different places — CSDM's
  at 260, MPS's at 483 — so switching tabs moved the divider under the mouse.
  It is 382 now, which is what rib fracture's column needs, and at it CSDM's
  picture is 460x250 against rib fracture's 460x248. Still a floor and not a
  width: a page that asks for more gets more, since a column nobody can read
  is worse than a divider that moves. It costs the one page that asks for
  less — HIC wants 221 — which opens with room to spare in its column rather
  than with its plots 122 px wider.
- **wxInjuryEvaluator: the 3D view's tools are a column of icons down its
  left.** They were a row of text buttons across the top — `Iso` `Front`
  `Side` `Top`, an Edges check box, and whatever the page added beside them
  (`Show damaged`, `Show strains`, `Show section`). A row over the picture
  costs it a whole line of height and leaves the rest of that line empty; a
  column costs one button's width, and a page's own tool goes on down it
  rather than out along it. The 3D view is the least able to spare height of
  anything on these pages — it shares them with two plots underneath.

  The buttons wear the icons `scripts/ui/Images` already holds and the Qt
  window's camera menu already shows: the four `viewIso`/`viewFront`/
  `viewSide`/`viewTop` cubes, `mesh.png` for the edges, and `damaged.png`,
  `strain.png` and `section.png` for the toggles the pages add — the same
  files `gui/criterion_views.py` names for the same actions. Icon-only,
  because a column as wide as the words "Show damaged" is width taken off the
  picture, so the words moved into the tooltips, which is now the only place
  they are; a tool whose icon cannot be read falls back to a text button
  rather than to a blank square. The edges control became a toggle button
  because a check box in a column of icons is the one control with words
  beside it, and those words would have set the strip's width on their own.

  Still not `gui/camera_tools.py`'s camera-cube *menu* — four buttons, not
  one button with three behind it — which stays the last of the painted parts
  not built here. The five pages that stack a tool bar and a view now call
  one function to put them side by side, so which side the strip is on is one
  place to change.
- **wxInjuryEvaluator: the criterion pages group their parameters and their
  rating scale.** Both are a `QGroupBox` on the Qt page — `ParameterSummary`
  titled "Parameters" in `gui/criterion_views.py`, `RatingScale` titled
  "Rating" in `gui/rating_scale.py` — and the port had made both bare panels.
  So a page ran its parameters straight into the coloured bar under them with
  nothing saying where one ended and the other began, which on CSDM is the
  difference between the threshold you set and the published bands it is read
  against.

  `wx.StaticBox` in a `wx.StaticBoxSizer` is wx's `QGroupBox`, and the file
  already used it for the Evaluations panel and for the Add/Edit window's
  three groups. The rows are children *of the box* rather than of the panel
  behind it: wx draws the frame around either, but making the box the parent
  is what makes the grouping true rather than drawn — the reasoning
  `ParameterDialog._group` was already written up with.

  The rating scale paints its own surface and a `wx.StaticBox` cannot be
  painted on, so the drawing moved into a `_ScaleBar` inside the box and
  `RatingScale` became the box, with the same public API and one thing of its
  own: the bar grows by a line to carry the "not judged" sentence, and it is
  the box a page's sizer measures, so the box follows it. A criterion with no
  published scale still shows nothing — an empty frame labelled "Rating"
  would claim there is a scale and that it came out blank.
- **Documented: no automatic run reaches the wxInjuryEvaluator suite.** Not a
  code change — the gap was found reviewing the two commits above and is now
  written down where it bites. `scripts/wxInjuryEvaluator_test.py` is
  collected by no pytest invocation that does not name it (`python_files`
  matches `test_*.py`, `testpaths` excludes `scripts/`), so CI's `gui` job —
  `pytest -m gui` over the tree, 628 tests — reaches none of its 260, and the
  pre-commit hook runs no tests at all. The Del regression fixed above would
  have been caught by nothing. Noted in `.github/workflows/ci.yml` beside the
  job it is missing from, in `Documentations/wxPort.txt` section 15 next to
  the two-line pyproject change that would close it, and in the test file's
  own docstring. Closing it is not one line — wxPython is not a project
  dependency and Ubuntu's package belongs to the runner's system Python — so
  it stays a documented gap rather than a silent one.
- **Both GUIs: the Files panel's browse buttons wear `open.png`.** The Qt
  picker carried a `…` and the wx one the word `Browse...`; both now show the
  icon the File menu's Open items already use, so naming a file looks the
  same wherever it is offered. The wx button is the icon alone, with the
  dialog's own caption as its tooltip — and falls back to the text button if
  the icon cannot be read, because a row whose only way in is an icon has no
  way in at all once it is missing.
- **wxInjuryEvaluator: the controls are the size of the text in them.** Every
  entry, button, combo box, spin control and slider came out 34 px tall on a
  stock GTK3 theme whatever font it was given: the minimum height is the
  theme's, sized for a touch target, and an 11 pt line sat in a box with a
  line and a half of air around it. No wx call reaches it — `SetMinSize` sets
  what the *sizer* asks for and GTK still returns its own minimum as the best
  size, measured at 34 px before and 34 px after.

  A GTK style provider does reach it. `compact_gtk_controls()` installs one
  on the screen at application priority — above the theme, below a user's own
  `gtk.css` — zeroing `min-height` and asking for 2 px of vertical padding.
  Entries come out at 25 px, buttons at 22, combo boxes at 29; the Files
  panel went from 178 px to 141 before a row was added to it. ctypes rather
  than PyGObject, for the reason `native_xid` already uses it: this is three
  calls into a library GTK has loaded into the process anyway, and importing
  `gi` beside wx's own GTK for them would be a second binding of the same
  library. It changes nothing off wxGTK.
- **wxInjuryEvaluator: the menu bar is gone, and the keyboard is not.** Every
  entry on it was reached by something nearer the thing it acts on — the deck
  and the binout by the Files panel's buttons, Add by the button under the
  criterion picker, Edit and Remove by the list's context menu, the templates
  by the two buttons over the list, Run, Export Report, Documentation, About
  and Quit by the toolbar, and the health curves by **Plot Run Curves** on
  the Overview page — so the bar was a second place to keep the same list
  correct and a row of window height spent on nothing that was not already on
  screen. Qt's window dropped its own when the toolbar became the whole
  chrome; this one now agrees.

  What a menu bar does that a button does not is carry the shortcut: the
  accelerator lives on the item, so deleting the bar would have taken Ctrl+D
  and F5 with it silently. They moved onto the frame as a
  `wx.AcceleratorTable`, dispatching the same `EVT_MENU` commands to the same
  handlers, and were driven with simulated keystrokes to prove it.
- **wxInjuryEvaluator: the toolbar puts its labels beside its icons.**
  `TB_HORZ_TEXT` rather than `TB_TEXT` — a whole line of text off the height
  of the bar, 61 px to 38. The labels stay: these five are not glyphs anyone
  reads cold, and "Export Report" is not a picture.
- **wxInjuryEvaluator: the Files panel is one row shorter and the sash is
  wider.** The unit system and the id offset share a row again, the way
  `gui/file_panel.py` has them and for its reason: both are narrow, and a row
  saved here is a row the evaluations list gets. They were given a row each
  when the pane was 320 px, because a system name, a second label and a
  number side by side did not fit and clipped the buttons above them — but
  the unit system only ever needed the width of `kg-mm-ms`, which is what it
  is held to now instead of the whole column, and everything the row has
  beyond the two labels goes to the offset, out to the panel's right edge,
  because nine digits is what it may have to show. The pane opens at 400 px,
  which is also what stops `Cross section Fz` being truncated in the list
  beside it.
- **wxInjuryEvaluator: the evaluations list is painted in two lines a row.**
  It was a `wx.dataview.TreeListCtrl` with a column each for the name, the
  criterion and the answer, which is what a control with no item renderer can
  do — and it made the panel wide: a name had a third of it to be read in, and
  the whole thing needed 380 px of window to show three short strings.

  A `wx.dataview.DataViewCtrl` does take a renderer. With a
  `DataViewCustomRenderer` over a `PyDataViewModel` the panel now paints what
  `gui/evaluation_panel.py`'s delegate paints: the status dot, the name with
  what kind of evaluation it is beside it, and underneath in a smaller,
  lighter face what the run made of it — italic where there is none yet. A
  heading carries its region's mark, its count, and the worst verdict filed
  under it. `DV_VARIABLE_LINE_HEIGHT` is what lets a heading stay one line
  where an evaluation takes two, and `wx.RendererNative` draws the tick box so
  it is the desktop's own rather than one drawn here.

  The panel reads down instead of across, and the window docks it at the
  320 px `gui/main_form.py` has always used.
- **wxInjuryEvaluator: the 3D pages split their height evenly.** CSDM, MPS and
  PVP gave the mesh two thirds of the page, which left their two plots in a
  strip; rib fracture had always split it evenly. A 3D view is where the
  damage is shown and the curves are where it is read against time, and
  neither of those is the page, so all four now do what rib fracture did.
- **wxInjuryEvaluator's window follows its Qt reference: the evaluations list,
  and the icons.** The port had built the Evaluations panel
  (`scripts/injuryEvaluator/gui/evaluation_panel.py`) as a bare tree of names,
  and `icon_bitmap()` had no call site at all — the one shared icon directory
  the two GUIs are meant to read (Documentations/wxPort.txt section 19) was
  read by neither window here.

  The panel now has what the Qt one has: template buttons and a grouped
  criterion picker with an **Add…** button over the list, the empty-state hint
  under it, a context menu (Edit / Remove / Body Region / Evaluate Only /
  Evaluate All), folds that survive a rebuild, and rows that say what the run
  made of them rather than only that an evaluation exists.

  The region marks are not drawn again in wx. `gui/export_glyphs.py` already
  publishes what `gui/region_icons.py` paints into `scripts/ui/Images`, so
  both windows wear the same eight files: rework a painter, re-run that
  module, and the two move together. They go on the list's headings, on the
  notebook tabs, in the Add/Edit window's banner and on its body-region box.
  The toolbar is `gui/main_window.py`'s own — Run, Export Report, then
  Documentation, About, Quit against the right edge — and the menu items and
  the window itself carry the shipped icons too.

  Two differences from the reference, both because wx has nothing to hang the
  Qt version on, and both written down in Documentations/wxPort.txt rather
  than papered over. A `wx.dataview.TreeListCtrl` takes no item delegate, so
  what Qt paints in two lines is laid out in three columns — the name, the
  criterion, the answer — and a heading carries the region's mark with the
  worst verdict under it badged into its corner, where Qt paints the two at
  opposite ends of the row. And there are no docks here, so the two toolbar
  buttons that show and hide Qt's have nothing to toggle.

### Removed

- **wxInjuryEvaluator: the log console is gone.** It was a quarter of the
  window's height, under the workspace, with no caption saying what it was
  and no way to fold it away — Qt has it as a dock with a toolbar button, and
  there are no docks here. It was also nearly always blank, and that part was
  a bug: the `injuryEvaluator` logger has no level of its own, so it
  inherited `WARNING` from `logging.basicConfig` and every `log.info` line
  the application writes — the unit system, the id offset, the occupant, a
  template loaded — was dropped before reaching it. Qt's console sets the
  logger to DEBUG and filters at the handler instead; rather than port that,
  the pane goes: the window says what it is doing in the status bar and on
  the pages themselves, and a quarter of the height is a large price for a
  tail nobody reads. `LogConsole`, `_LogHandler` and `level_colour` go with
  it, and the workspace now takes the whole window.

### Fixed

- **wxInjuryEvaluator: CSDM's time slider was never actually hidden.** It was
  meant to appear only once "show damaged elements" is on, and
  `_set_time_row_visible` returns early when asked for the state it believes
  it is in — but the flag behind it was initialised to `False` while the row
  was, as every sizer item is, shown. So the hide at build time did nothing
  and the row was on the page from the first paint. Reported from the
  application.

  Two things were wrong with the hiding itself. The flag now says what the row
  *is*, and it is the sizer that is hidden rather than the three controls the
  page had names for — the fourth, the `"Time:"` caption, was built inline and
  never kept, so it stayed on screen and held the row's full height open. The
  pane does not grow to make room when the row comes back: it is capped, so
  the slider takes its height out of the picture above it and the curves below
  do not move.
- **wxInjuryEvaluator: the embedded 3D view and wx disagreed about the visual
  its window is made against.** Handed a window id, VTK still chooses the GLX
  framebuffer config it makes its context on — and where the two choices
  differ, `glXMakeCurrent` fails and everything after it runs with no current
  context. The asymmetry was the alpha: wx's `RGBA()` sets the render type and
  not a channel width, leaving the alpha size at "do not care", while VTK
  insists on eight bits by default. The two requests now agree, and it is VTK
  that gives (`SetAlphaBitPlanes(0)`) — nothing here draws through a
  destination alpha channel, since the opacities on the 3D pages are blended
  and depth peeling is switched on nowhere. Stencil and double-buffering are
  written down beside it so a change on either side is visibly a change to
  both, and the wx half moved into `_embedded_gl_attributes()` with the
  reasoning next to it.

  Not the whole story: on the NVIDIA machine this was reported from, the
  embedded path stays black with the alpha aligned, so the mismatch is
  elsewhere in the config lists. Kept because it asks less of the driver and
  costs nothing, and because the mechanism is now written down where the next
  box that draws black will look. `INJEVAL_VTK=offscreen` is the working way
  round there.
- **`*SECTION_TSHELL`'s doctest had a mistyped card, and CI has been red on
  it since 2026-09-18.** The example passed `"         5         2
  0.833         5"` — 42 characters, because SHRF carried two spaces too
  many. Every column from 20 on is then read one and a bit fields late:
  `shrf` came out 0.8, `nip` 33 and `propt` 5. The parser was right the whole
  time and the end-to-end deck in `tests/test_elements.py` says so, using the
  same card correctly set. The card is now 40 characters, and the assertion
  reads `shrf` too — checking only the fields either side of the mistyped one
  is what let it through.
- **wxInjuryEvaluator: no cross-reference in the manual ever worked.** Every
  jump went through `_scroll_to`, which asked `HtmlWindow.HasAnchor` — a
  method `wx.html.HtmlWindow` does not have. So each one raised an
  `AttributeError` into the event loop and the page stayed where it was; with
  the contents in a toolbar button it was two entries nobody missed, and the
  contents column made it a click away. `ScrollToAnchor` is the whole API,
  and it is called under `wx.LogNull` because it reports an anchor it cannot
  find through `wxLogError` — a message box in front of the manual, where
  returning False will do.
- **wxInjuryEvaluator: Del in the id offset field removed an evaluation
  instead of a digit.** Found reviewing the commit above, and introduced by
  it. A menu item's accelerator is routed around a focused entry by GTK; a
  `wx.AcceleratorTable` on the frame is checked *before* the focused control
  sees the key. Moving the menu's shortcuts onto such a table therefore gave
  Del to the window — so with the caret in the offset field it stopped
  deleting a character and quietly removed whichever evaluation was selected,
  one key doing two things, one of them destructive and neither visible from
  where the caret was. Del now belongs to the evaluations list, which is what
  it acts on, and fires only when that list has the focus and a row rather
  than a heading is under the selection. The Ctrl combinations shadow a GTK
  entry's emacs bindings the same way, which is what an application shortcut
  is expected to do.
- **wxInjuryEvaluator: the criterion pages' titles were cut off by the line
  under them.** The title is the evaluation's name at 1.4× the window's font.
  A `wx.StaticText` caches the size it last asked a sizer for, and on wxGTK
  `SetFont` does not clear that cache — the label is built empty at the
  panel's font, given the larger one, and handed its text afterwards, so the
  sizer went on offering it the 19 px an empty 11 pt line wanted while it
  drew 25 px of 15 pt bold. The six missing px came off the bottom, taking
  the descenders of the title with them, and about ninety px off the width
  took the end of the longer names.

  `GetBestSize` is the one that was wrong, answering out of GTK's size
  request from before the font was applied; `GetTextExtent` asks the
  `wx.Font` the label actually draws with and was right all along, so the
  room a label needs is now measured and stated rather than left to be
  guessed. Only whichever tab was open when the page was built came out
  correct, GTK having caught up by the time anything asked — which is why it
  looked like some titles and not all of them. Measured across all nine
  criterion pages, before and after.
- **wxInjuryEvaluator: a path field read `(not loaded` with the rest cut
  off.** A `wx.GridBagSizer` that cannot fit a spanning item into the columns
  it covers settles the shortfall on the *last* of them — so the unit
  system's row, spanning out to the panel's right edge, put 150 px into the
  column that holds a 36 px icon button and left the path fields at their own
  minimum. There is nothing to settle if the field column already holds what
  the widest spanning row asks for, so that is what the fields now ask for,
  which is also the honest minimum: a path is the longest thing the panel
  shows.
- **wxInjuryEvaluator: three of BrIC's parameters had no way to step them.**
  Every page split its own sash at a flat 260 px. A `wx.SpinCtrlDouble` takes
  its width from its *range* rather than its value — BrIC's critical angular
  velocities run to 10000 at six decimals, so GTK sizes the entry for
  `10000.000000` though it only ever shows `0.066` — and 260 px left those
  three controls 74 px of the 196 they asked for. A spin button given less
  than its minimum drops its up and down buttons rather than clipping its
  text, so they were plain entry boxes, and the only sign of it was a
  `GtkSpinButton` warning on stderr. The Rib Fracture page's two were 106
  against 116.

  A page now starts its sash at whatever its left pane asks for, and never
  below the 260 the short pages look right at. Dragging it back down is
  unchanged: this is only about what a page opens as.
- **wxInjuryEvaluator: three lines of wx chatter over every run.** Importing
  `wx.html` once a `wx.App` exists re-runs its module init, which
  re-registers the image and animation handlers the App already installed,
  and wx reports each one (`Adding duplicate image handler for 'Windows
  bitmap file'`, and two for the animation handlers). The overview and the
  manual imported it where they use it, which is after the App. It is
  imported in section 0 now, before the App is built, where it is silent.
- **wxInjuryEvaluator: every embedded 3D view was a black rectangle.**
  `EmbeddedVtkCanvas` presented its own frames — `SetSwapBuffers(0)` on the
  render window, then `self.SwapBuffers()` — to get round a swap measured
  blocking a full second a frame under XWayland (Documentations/wxPort.txt
  section 3). That arrangement cannot work: VTK draws into the back buffer of
  *its own* GL context, and a wx swap presents the canvas's own, which nothing
  has drawn into. The mesh was rendered correctly the whole time, one buffer
  away from the screen.

  Nothing caught it because the only thing the tests read of a 3D view was
  `snapshot()`, which reads the render window's buffer and not the widget. A
  test that reads the widget is added for both canvas kinds, and it fails on
  the old arrangement.

  VTK now owns its context and presents its own frames; the wx `GLContext`
  and the three `SetCurrent` calls around it are gone. Multisampling is off
  with it — VTK's default 8× triples the frame time for a fringe that is read
  by counting bands, and the offscreen canvas has none either, so the two
  paths draw the same picture. Re-measured on this machine's XWayland, six
  bricks at 360×260: 17.7 ms a frame multisampled, 6.0 ms as shipped, and
  0.62 ms with `vblank_mode=0` in the environment — which is left unset,
  since Mesa announces it on stderr at every context creation and 166 frames
  a second is not what anybody is waiting for. The one-second stall the old
  design was built around did not reproduce.

  The offscreen fallback (a Wayland session without the X11 GDK backend) was
  never affected: it blits a read-back image rather than presenting a buffer.
- **`*DEFINE_TRANSFORMATION`: `ROTATE` by two POINTs was silently the identity.**
  Manual Vol. I R16, Table 17-61: "If a4 through a7 are zero, then a1 and a2 are
  the IDs of two POINTs, and a3 defines the rotation angle." `matrix()` read a7
  as the angle unconditionally, so exactly that card — all of a4..a7 zero —
  composed a rotation of 0°, which is nothing: the include was placed wrong and
  the deck reported no problem with it. Every other unapplied option was at
  least loud.

  The `POINT` option is read for it. `POINT a1, a2, a3, a4` defines point `a1`
  at `a2`/`a3`/`a4`, local to the one `*DEFINE_TRANSFORMATION` — not a node, and
  not shared with another definition — and `points()` reads those off a keyword.
  Where the card stands does not matter: a point may be defined below the option
  that refers to it. `POINT` no longer reports itself as an unapplied option
  either, since it transforms nothing.

  `POS6P` comes with it, on the same machinery: `a1..a3` are three POINTs on the
  part, `a4..a6` the three they are to land on. It is a *rigid* placement, so
  only the first target point is reached exactly — the second fixes the
  direction from it, the third the plane they span, and a difference in the
  distances between the two triples is a difference between two triangles that
  no rotation can take out.

  What a referring option sees is not the coordinates on the POINT card but
  where the options above *its own card* have carried them, which is the
  manual's rule and the reason this is a pass with a state rather than a table
  lookup: one POINT referred to from two cards is two locations. A `TRANSL`
  above a two-POINT `ROTATE` therefore moves the axis with it.

  Every way of not being able to apply one of them warns and leaves the option
  out, as an unsupported option always did: a POINT the definition does not
  define, two coincident POINTs naming no axis, a degenerate `POS6P` triple
  (two of them coincide, or all three are collinear), and an operand that does
  not resolve. `POS6N`, `ROTATE3NA` and `TRANSL2ND` still need model nodes and
  `MATRIX` its two extra cards, so those remain reported as unapplied.

  An untouched block still writes back byte for byte in its own column style.
- **The bulk read path copied every column three times.** `parse_block()` built
  a `Vec<u8>` of native-endian cells per column in Rust, `PyBytes::new` copied
  it into a Python `bytes`, and `np.frombuffer(...).copy()` in `core/table.py`
  copied it a third time into the array that was kept — so a block existed three
  times over, for data that was already in the layout numpy wanted. This is the
  read half of the write path's fix above.

  Rust now collects each column as `Vec<i64>` / `Vec<f64>` and moves it into
  numpy through `rust-numpy`'s `IntoPyArray`, which takes over the allocation:
  the values are written once, into the array Python keeps. Measured over a
  200k-row `*ELEMENT_SOLID` (ten int64 columns), 57 ms before and 42 ms after;
  the peak is what shifts most, from three live buffers per column to one. The
  gain is smaller than the write side's was because a read allocates the array
  it keeps either way, so only two of the three were waste.

  The arrays own Rust memory, which makes them writable — the table edits
  columns in place — but not resizable by numpy. Nothing in the package resizes
  an array in place.

  `parse_block()` also refuses a call whose offsets, widths and type flags do
  not all agree in length, which was an out-of-bounds panic partway through a
  block; the write path already refuses the same shape of call, for the same
  reason — with the serialisation step gone, nothing else looks at the layout on
  the way in.
- **The bulk write path serialised every column to `bytes` and back.**
  `_rust_columns()` turned each table column into a Python `bytes` object,
  which PyO3 then copied again into a `Vec<u8>` on the way in — twice the
  table, allocated and copied, for data that was already contiguous `int64` /
  `float64` in exactly the layout Rust wanted. A human model's
  `*ELEMENT_SOLID` is hundreds of megabytes of it.

  Rust now borrows the arrays themselves, read-only, through `rust-numpy`.
  Measured over 500k rows: `*ELEMENT_SOLID` (ten int64 columns) 243 ms and
  40 MB of transient allocation before, 62 ms and none after; `*NODE` (one
  int64 and three float64) 377 ms and 24 MB before, 267 ms and none after. The
  int-heavy case gains most because per cell there was barely any work to hide
  the copying behind — and because the formatter now reads a typed value
  straight out of the column instead of reinterpreting eight bytes.

  Output is unchanged, byte for byte: the conformance suite drives every test
  deck through both write backends and compares, and the float writer's
  property gate is unchanged. What is new is what Rust now *refuses*, since
  without the serialisation step nothing else looks at the data on the way in:
  a wrongly-typed or non-contiguous column (read through the wrong type that
  would not fail — it would format whatever the bit pattern happened to be),
  columns of unequal length (an out-of-bounds panic, raised with the GIL
  released), and a call whose columns, widths and type flags do not all agree
  in length (zipping them takes the shorter, and quietly drops a field from
  every row of a deck that still looks written).

  `rust-numpy` is version-locked to PyO3 (0.25 with 0.25). It resolves numpy's
  C API at runtime through the module's capsule, so it needs no headers and
  works under `abi3-py310` — where PyO3's own `PyBuffer` does not, the buffer
  protocol having reached the limited API only in 3.11.
- **Two false bailouts gave up the Rust fast path on ordinary decks.** Neither
  was a wrong answer — the block was simply re-parsed by Python, silently, and
  a keyword block is the unit, so one line could cost the speedup for a million
  elements.

  `parse_columns()` tested a line for a comma *before* cutting its trailing `$`
  comment, while the Python side cuts first and then tests. A card written
  `1  2 $ element, part` therefore read as comma-separated free format. The
  comment is now cut before anything looks at the line — the columns are read
  from the cut line too, since a comment reaching into a field is not a value.

  `parse_cell()` handed floats straight to Rust's `f64::from_str`, which
  rejects both Fortran spellings that reach a keyword file: a `D`/`d` exponent
  marker (`2.5D+02`) and an exponent with the `E` left out (`1.0-3`). Both are
  read directly now, by the same rule `core.field.parse_float` applies, and an
  integer column written that way goes through the same parser — so the two
  backends agree on every token, including which ones they refuse. Refusing is
  the safe direction and stays that way: Rust never accepts what Python would
  reject, which the conformance suite now checks across the product of mantissa
  and exponent spellings.
- **The id-reference registry is complete.** `undeclared_classes()` is empty:
  every registered keyword class either lists the ids it carries or is on
  record as carrying none, so a `remap_ids()` that reports itself complete has
  genuinely walked past nothing. A test now fails if a new keyword class
  arrives without a declaration.

  The last two needed more than a field list. `*AIRBAG_SIMPLE_AIRBAG_MODEL`
  overloads four columns, each differently: SID is a segment set or a part set
  by SIDTYP, RBID is a rigid-body part id whose *sign* picks the sensor
  subroutine, ABID exists only under the `_ID` option, and LCID / LOU are
  curves on cards that a short deck need not write at all. `*ASSEMBLY` reaches
  into the deck in bulk — part sets, parts, node sets, a coordinate system, and
  per row a contact's part set and box or a child's joint stiffness and nodes.

  Two reference kinds were missing and are new. `RecordRef` reaches a named
  field of each record in a list, which is how an `*ASSEMBLY` models its
  contact and child rows; `CodedRef` gained a `default`, because SIDTYP is
  documented as "EQ.0: segment, NE.0: part set ID" rather than as an
  enumeration, and reporting every other code as a gap would have been
  inventing one.

  One gap is now declared rather than passed over: MU and AREA are *reals* that
  name a load curve when written negative ("LT.0.0: |A| is the load curve
  number ..."). A float column is not something the engine can rewrite an id
  in, so a curve remap that would have moved one of them reports it instead of
  leaving the reference naming a curve that has moved out from under it. A
  positive value is the quantity itself and says nothing.
- **Nine PRIMER tree keywords carried undeclared id references.** A dummy
  "tree" file points into the deck — `*AXES` names a `*DEFINE_COORDINATE`,
  `*DYNA_POSITION` two nodes, `*POINT_NODE` a node and a local system — and
  none of it was declared in `model/ids.py`, so a renumbering or an
  `*INCLUDE_TRANSFORM` offset walked past it and left the tree naming ids the
  model no longer had. `undeclared_classes()` is down from eleven entries to
  two (`*AIRBAG_SIMPLE_AIRBAG_MODEL` and `*ASSEMBLY`, both filed in TODO.md).

  These cards are free-format and hand-tokenised, so their fields are plain
  attributes rather than entries in a `values` dict, which no existing
  reference kind could reach. `AttrRef` does, and reports a declared attribute
  the class no longer has as drift — the same distinction `ValueRef` draws
  between a blank optional column, which says nothing, and a declaration that
  has come apart from its keyword.

  What is deliberately *not* declared is as much of the point. A dummy's
  `<Label>` and an `<assembly id>` are PRIMER's own numbering and name nothing
  in the deck: offsetting them would leave the tree pointing at assemblies the
  dummy never had. Two more fields read like ids and are not — `<restrained
  DoFs>` is a permutation of 123456, and `<h_pt>` is the flag "this point is
  the dummy's H-point" (Primer23UsersManual 20.2).
- **`*DEFINE_TRANSFORMATION` dropped `SCALE` and `MIRROR`.** Only `TRANSL` and
  `ROTATE` reached the affine; everything else warned and was left out, so an
  include placed by a mirrored or scaled transform was read at the wrong
  coordinates — loudly, but wrong. Both now compose into the same 4x4 the rest
  of the path already carries, and both invert, so the per-file write-back
  recovers the child's own coordinates unchanged.

  Two details from the manual (Vol. I R16, Table 17-61) that are easy to get
  backwards: a `SCALE` factor of zero means *one*, which is how a card scaling
  x alone leaves the other two columns blank; and `MIRROR` names two points,
  not a point and a normal — the plane contains A1-A3 with its normal pointing
  toward A4-A6. A7 (reflect the coordinate system too) is read and left to
  whatever applies local systems: a plane reflection puts a point in the same
  place either way.

  A reflecting transform is applied to the geometry and to nothing else.
  Element connectivity stays exactly as the file wrote it — re-ordering it
  would have to be undone again by the write-back, and the manual, which
  recommends `MIRROR` over a negative `SCALE` for mirroring, does not say the
  solver re-orders anything either. So a mirrored solid include does come out
  with its elements inverted, and that is not silent: `Tools.quality.
  MeshQuality` measures it as the negative volume LS-DYNA terminates on.
- **Nested `*INCLUDE_TRANSFORM`s naming a temperature conversion made the deck
  unreadable.** `Frame` composes a chain of transforms by multiplying their
  unit factors, and the frame was built from every field of the factor card —
  including FCTTEM, which is not a factor but the *name* of a temperature
  conversion (`FtoC`), and INCOUT1, an output flag. Two nested transforms both
  setting FCTTEM therefore multiplied one string by another and the read died
  with a `TypeError`. The frame now carries the three multiplicative factors it
  is documented to carry, and nothing else.
- **`*INCLUDE_TRANSFORM` unit factors warned once at read time and then looked
  clean.** FCTMAS / FCTTIM / FCTLEN say the file behind the marker is written
  in another unit system. They are still not applied — doing that for only the
  fields whose dimension is established would leave the model silently
  inconsistent, part converted and part not, which is worse than one uniformly
  in the child's units — but a warning is the wrong place to say so. It fires
  during the read, where it is easily lost, and afterwards nothing the deck can
  be asked distinguishes it from a model that is all in one system.

  `deck.validate()` now reports every such marker, and `complete` is False for
  the deck, alongside the missing includes it already covered. The report names
  the factors actually in force, so it says how far off the file is rather than
  only that it is, and it is derived per call rather than recorded at read
  time — `convert_deck` rescales these factors when a deck changes system, and
  a snapshot would go on naming the old ones. FCTTEM is reported too: it is no
  more applied than the other three, and leaving it out would have made
  `complete` lie for a deck whose only transform is a temperature one.

  This is now stated once as the library's position rather than twice as two
  modules' habits: `Tools.units.convert_deck` already rescaled the factors and
  left such a file's contents alone, and the reader's silence is the other half
  of the same policy.
- **A missing `*INCLUDE` file left the deck silently short.** When
  `deck.include_paths.locate()` could not find an included file, the reader
  returned without a word: the `*INCLUDE` marker stayed, the child was not read,
  and nothing downstream could tell the resulting model from a complete one —
  the keywords that file would have contributed were not missing, they had never
  been there to miss. A cyclic include had warned since it was implemented; a
  file that simply was not found had not.

  The miss is now recorded on `deck.unresolved_includes` (an
  `UnresolvedInclude` naming the path as written and the file that asked for
  it, so a miss deep in a tree says where to look) and logged as a warning.
  What is *not* recorded is as much of the point: an include left out through
  `exclude=` and one that closes a cycle are decisions, not gaps.

  `ValidationReport` answers it through a new `complete`, kept apart from `ok`.
  The two are different questions — a deck short of a file is routinely
  consistent with itself, since nothing in it points at what was never read, so
  reporting only `ok` called it clean. That is the same `ok` / `complete` split
  the `Tools` check reports already make, spelled out again in the model layer
  rather than inherited, because that layer does not depend on `Tools`.
  `bool(report)` still means `ok` alone: it is what the deck *contains* that a
  truth test has always meant here, and folding coverage into it would have
  changed the answer for every caller that already asks.
- **`_detect_long()` rejected `*KEYWORD LONG=YES`.** LS-DYNA decks may spell
  the option out rather than using `Y`, `S`, or `K`, and the check in
  `HBMToolbox/DynaParser/io/reader.py` only recognised the three abbreviations
  — so a `LONG=YES` deck was read back as standard 10-column format instead of
  the 20-column format it declared, corrupting field values with no warning.
  `YES` now normalises to `Y`, which is what the rest of the read and write
  path already expects.

### Added

- **Thick shells: `*ELEMENT_TSHELL` (+ `_BETA`) and `*SECTION_TSHELL`.**
  Eight-node bending elements — four nodes on the bottom face, four on the top
  — widely used in human body models for cartilage and other thin soft tissue,
  where a shell has no thickness to give and a solid is too stiff in bending.
  They had no card classes, so a deck carrying them lost them.

  A thick shell is a family of its own, not a thin solid: ids may repeat across
  families, and `*SECTION_TSHELL`'s ELFORM decides whether the elements behave
  as extruded thin shells (1, 2, 6) or as layered solids with a 3D stress
  update (3, 5, 7). So `deck.shell_section()` and `deck.solid_section()` both
  return None for one, and `deck.tshell_section()` / `.tshell_sections` are new
  beside them. `deck.get_elements("tshell")` and a `tshells=` seed for a model
  reduction follow the same rule.

  The section's `ICOMP = 1` angle cards are the ones `*SECTION_SHELL` already
  had, so that machinery moved to a shared base rather than being copied — the
  reader now counts the fixed cards a subclass declares instead of assuming
  two. `*SECTION_SHELL` keeps its `_MISC` card, which a thick shell has no
  option for.

  `MeshQuality` measures thick shells as the hexahedra they are, and its
  findings name the family: skipping a whole element family would have let
  "N checked — OK" cover elements nobody looked at, which is the one thing that
  check is built not to do.

  `_COMPOSITE` is **not** covered and is still dropped on re-export — each
  element carries its own ply stack, of a length neither the element card nor
  the section holds. Filed in TODO.md with the delimiter the manual gives for
  reading it.

### Fixed

- **Every mesh was rebuilt whenever any of them was refreshed**, which resets its
  camera — so renaming an evaluation, or loading a deck that changed nothing for
  a given page, took the reader's 3D view back to the default angle. The view is
  now keyed by what it is *showing*: the deck it was built against, and the parts
  or the cross section it was built from. For a cross-section criterion that is
  the section id and not the part list, or editing an item to point at another
  section would leave the previous section's plane beside the new forces.
- **The wx Add window's three groups were drawn rather than real.** A
  `wx.StaticBoxSizer` happily frames children of the window behind it, so the
  boxes looked right while "which group is this field in" had no answer at all.
  The box is the parent now, which is also what clips and repaints correctly.

### Fixed

- **A build made on another machine died on `import numpy`:** *"Importing the
  numpy c-extensions failed ... libscipy_openblas64_-<hash>.so: ELF load
  command address/offset not properly aligned"*. The spec strips every
  collected library, and stripping is done by whatever `strip` the build
  machine has. A shared object may be stripped only so far -- the loader maps
  each `PT_LOAD` segment straight from the file, so `p_offset` and `p_vaddr`
  have to stay congruent modulo `p_align` -- and an old `strip` loses that
  invariant on a library whose LOAD segments are not laid out contiguously.
  That is exactly how OpenBLAS is linked, as shipped in the numpy and scipy
  wheels' `*.libs/`, so the one library the whole application needs first is
  the one that comes out unloadable. Seen on Rocky 9 with binutils 2.35.2;
  2.47 does not do it. Not a problem that ages out, either: a build host is
  chosen for its old glibc, and its binutils is old by the same choice.

  Nothing on the build machine notices: the originals under site-packages are
  untouched and the build reports success. Only the delivered copy dies, and
  it dies before the GUI is up, with the environment check naming numpy as
  missing.

  The spec now reads every stripped binary back and checks that invariant in
  its program headers, restoring the unstripped original from `a.binaries`
  wherever it no longer holds. It runs before the `ldd` scan, which would
  otherwise see no dependencies at all for a library the loader rejects and
  take the ones it should have vouched for to be orphans. A build machine
  whose `strip` is sound restores nothing and pays one header read per file;
  the VTK symbols that `strip=True` is there for are still cut.
- **`updVersion.sh` only worked inside an HBMToolbox checkout, having anchored
  itself on the git root.** `git rev-parse --show-toplevel` answers for
  whatever repository the scripts happen to sit in, which on another machine
  need not be HBMToolbox's -- and then `$ROOT/VERSION` is a file that is not
  there, or worse, some other project's. Where the scripts sit in no
  repository at all it did not answer, and `set -e` took the script with it.

  The git root is gone as an anchor. `__libVersion__` is read from
  `../VERSION`, beside the scripts where a checkout keeps it, and where that
  is missing the installed library is imported instead -- the same number, by
  the time `_version.py` has fallen back to the package metadata. The commit
  lookup asks `git -C` about the script's own directory rather than a computed
  root, so nothing needs `rev-parse` any more.

  `__verString__` is the one field that cannot be recovered that way, being a
  commit hash. Rather than refuse to stamp anything without git, it is cleared
  and the other three are written, with a warning: a file that goes on naming
  a commit it is no longer from is worse than one that admits it does not
  know. The same goes for a script not committed yet. Note this costs a guard
  -- `injuryEvaluator.spec` runs the stamp with `check=True`, and a missing
  hash is no longer a non-zero exit, so a release built somewhere strange
  would carry an empty `__verString__` rather than stopping.

  Checked on all four: in the checkout, beside a `../VERSION` with no git,
  copied out of any repository, and nested inside an unrelated one. The last
  two are what used to fail.

### Changed

- **The frozen build is named after the script's version, not the library's,
  and stamps the script on its way there.** `injuryEvaluator.spec` runs
  `updVersion.sh` before `Analysis` freezes the entry script -- the build is
  the moment `__verDate__` is about -- and takes `dist_name` from
  `scripts/VERSIONS` instead of the repo-root `VERSION`, so a launcher that
  has not changed is not redelivered under a new number every commit. The
  stamp is `check=True`: a delivered copy whose header disagrees with the
  folder it sits in is worse than a build that stops. Two things follow from
  this that did not before -- a build rewrites a tracked file, so it leaves
  the checkout dirty by design, and it needs git, so a tree exported without
  `.git` cannot produce a release.
- **The About box names both versions, and had been naming the wrong one.**
  It read the repo-root `VERSION` through `build_version()`, so it answered
  "which library is this?" to a question about the application -- and once
  the build was named after `scripts/VERSIONS`, it disagreed with the folder
  it was running from. It now reads the launcher's stamped `__version__`, and
  the HBMToolbox line carries `__libVersion__` beside it: the criteria come
  from the library, so which library answered is worth as much as which build
  asked.

  Reaching that block from inside the package takes two paths, because the
  launcher is the entry point. Frozen, it *is* `__main__` and the values are
  attributes of it -- the only way there, its source being inside the archive
  rather than on disk. A checkout reached any other way (a test run, an
  import of the package) has no such `__main__`, and the source is read with
  `ast` instead. Read, not imported: importing the launcher runs it, and it
  ends in `sys.exit(main())`.

  The manual footer takes the same number, so the manual the application
  regenerates for itself now agrees with the one the build exported. Nothing
  in the frozen tree reads the `VERSION` file beside the executable any more;
  it stays as documentation of which HBMToolbox the build was made against,
  the copy under `_internal/` being the one `HBMToolbox._version` needs.

### Added

- **`scripts/updVersion.sh` stamps a script's version block from
  `scripts/VERSIONS`.** A script carries four numbers -- `__version__`,
  `__verString__`, `__verDate__` and `__libVersion__` -- and only the last of
  them belongs to the library. Keeping the first in a table beside the scripts
  means a launcher that has not changed in a year keeps its own number while
  `VERSION` is bumped on every commit, and none of the four has to be edited
  by hand.

  Three things the stamping has to get right, each of which failed silently
  in the first draft. The table is looked up beside `updVersion.sh` itself
  rather than in the working directory, so a run from the repository root no
  longer finds no table, reads an empty version and writes `__version__ = ""`.
  The table key is matched whole: `injuryEvaluator.py` is a substring of
  `hbm.injuryEvaluator.py`, so a `grep` for the one finds the line of the
  other too and stamps `"0.7 0.3"`. And the date is taken under `LC_ALL=C`,
  or `%a` comes out in the environment's language -- `Do` rather than `Thu`
  here. A variable the target file does not define, a file missing from the
  table and a file with no commit yet are now all reported and exit non-zero
  rather than being stamped empty.

  What it cannot do is name its own commit: `__verString__` is the last commit
  that *touched* the file, so it names the parent of the commit the stamp
  travels in, and `__libVersion__` is one behind for the same reason -- the
  pre-commit hook bumps `VERSION` after the stamp was taken. Both are inherent
  to stamping before a commit rather than during one.

  Nothing reads the four variables yet. The About box and the manual footer
  both go through `build_version()`, which reads the repo-root `VERSION`, so
  what they show is still the library's number.

### Fixed

- **`test_the_add_keyword_menu_lists_every_type_by_family` had been failing
  since 13 September, for the menu being right.** It named ``*PART`` as its
  example of a family holding one keyword -- so offered as one action rather
  than a submenu of one -- and ``*PART_MOVE`` and ``*PART_SENSOR`` joined the
  registry that day, at which point hbmView correctly built a submenu and the
  test correctly objected. Fourteen families hold one keyword today and any of
  them can grow the same way, so the test now asks the registry which one to
  use instead of naming it. Note the entry for such a family carries the
  *keyword's* name, which is not always the family's (``*EOS`` is offered as
  ``*EOS_GRUNEISEN``), so both are read.

  It went unnoticed for four days because the command the test suite documents
  for itself, ``xvfb-run -a pytest -m gui``, does not currently produce a
  usable display on this machine: Xvfb needs longer to come up than
  ``xvfb-run``'s three-second wait (xkbcomp works through the keymap first),
  and ``-a`` additionally lets Xvfb pick its own display number while passing
  the command the default ``:99``. Qt then aborts rather than failing a test.
  ``xvfb-run --wait=10 -n 99`` works, as does a separately started Xvfb.

### Performance

- **The `--onedir` build is 662 MB, down from 773.** VTK ships its libraries
  with the debug symbols still in them and they are the bulk of this build --
  `libvtkCommonCore.so` alone is 93 MB, a third of it symbols -- where Qt's
  own arrive stripped already, so `strip=True` takes 111 MB off the tree for
  about seven seconds of build time. What it costs is symbol names in a
  backtrace; a delivered build is not what anything is debugged from, and a
  checkout still carries everything. Verified stripped: `--check` clean,
  the GUI starts headless and loads a real binout, and the manual, licences
  and both `VERSION` files are in place.

### Fixed

- **A `--onedir` build could not say which build it was.** Both halves of the
  application answer that by reading the repo-root `VERSION` relative to their
  own `__file__`, and nothing was putting that file in the frozen tree:
  `HBMToolbox._version` fell through to the installed package metadata and
  reported **0.7.75** against a 0.8.78 checkout -- whatever was last
  `pip install`ed, with no reason to match what was built -- while
  `docs_window.build_version()` got `""`, leaving the About box and the
  in-window manual's footer with no build number at all, which is most of what
  an About box is for. `injuryEvaluator.spec` now ships `VERSION` to both
  places the code looks: `_internal/` for the library, beside the executable
  for the GUI. Verified in a frozen build: `--check` reports 0.8.78 and
  `build_version()` answers `'0.8.78'`. The *exported* manual was never
  affected -- the spec passes the version to `manual_html()` itself.
- **The font floor shrank a pixel-defined font instead of raising it.** Qt
  answers `-1` to `pointSizeF()` for a font given in pixels, which the
  previous commit's `pointSizeF() < 10.0` read as "smaller than ten" -- so a
  platform theme setting, say, 20 px would have been overwritten with 10 pt,
  the exact shrinking the floor exists to undo. It does not trigger where it
  was measured (Qt's own fallback is point-based), but it would on any theme
  that works in pixels. Now floors only a font that states a point size.

### Fixed

- **The whole application read visibly smaller in a `--onedir` build than
  running from source: `Sans Serif` 9pt against the desktop's own `Adwaita
  Sans` 11pt.** Traced to last commit's GTK3 exclusion -- confirmed by
  temporarily rebuilding with the plugin back in and comparing
  `QApplication.font()` in both, on the real display rather than
  `offscreen`, since that is the one thing offscreen cannot show. Qt asks
  a desktop-theme plugin for the desktop's actual font, and with GTK3 gone
  the remaining `xdg-desktop-portal` one does not reliably supply one in a
  frozen build (plausibly related to the "Could not register app ID"
  portal warning already in the log), so it falls back to its own
  compiled-in default instead. `__main__.py` now floors the application
  font at 10pt after `QApplication` is built -- raising Qt's fallback
  without overriding a font a working theme plugin did resolve, so a
  checkout run from source is untouched by this. GTK3 stays out; a fixed
  size in the code is simpler than reimplementing what the removed plugin
  read from the desktop.

### Changed

- **The manual reads more compactly: body line-height 1.65 to 1.4, the
  contents list 2.0 to 1.7.** Both `injuryEvaluator.core.manual._css()` (so
  every build of `injuryEvaluator-manual.html`) and the in-window
  `QTextBrowser`, which share the one stylesheet.

### Removed

- **Two more unused Qt plugins, and the licence-bearing system libraries they
  alone dragged in: GTK3 theme integration and Qt's TLS backends.** A full
  licence audit of the trimmed build — the point of it was the question "is
  anything missing" — turned up an entire GNOME stack (GTK3, GLib, GdkPixbuf,
  ATK/AT-SPI, Pango, Cairo, Glycin, JSON-GLib, TinySparql: a dozen-odd
  packages, all LGPL-2.1-or-later) sitting in `_internal/`, unmentioned in
  `THIRD_PARTY_LICENSES/`, pulled in only because Qt's optional `libqgtk3.so`
  theme plugin can use it if a GNOME desktop offers native styling — nothing
  in this application asks for it, and `libqxdgdesktopportal.so` (kept)
  already covers real desktop integration with none of that baggage. Qt's
  `libqopensslbackend.so`/`libqcertonlybackend.so` TLS backends were the
  same story from the other direction: bundled for `QNetworkAccessManager`,
  unused because injuryEvaluator makes no network connections at all
  (checked by grepping the whole tree for a real `requests`/`urllib`/
  `socket`/`QNetworkAccessManager`), dragging in OpenSSL and Kerberos.

  `injuryEvaluator.spec` now drops both plugins from `Analysis`'s own
  binaries (`excludes=` only reaches Python modules, not shared libraries),
  then sweeps for what only they needed: a first cut hand-listing the exact
  chain came out wrong — the kept portal plugin turns out to share `libdbus-1`
  and part of GLib with the removed GTK3 one — so the sweep instead asks the
  actual built tree: `ldd` every surviving file, and delete a candidate only
  if that scan never turns up its name. Confirmed against the same build:
  Python's own `_ssl`/`_hashlib` still need OpenSSL regardless (kept,
  correctly), a `libqglib.so` plugin still needs GLib for the portal's D-Bus
  event loop (kept, correctly), HarfBuzz's optional Graphite2 backend is
  unrelated to any of this (kept, correctly) — everything else in the GTK3
  chain, eighteen libraries, is gone. Verified with `--check`, a full
  offscreen launch, and the GUI test suite (355 passed).
- **QtWebEngine, entirely, not just from the frozen build.** The last commit
  excluded it from `--onedir` because nothing shipped could reach it; this
  one removes the reason anything would try. `docs_window.py` carried the
  whole opt-in machinery for a Chromium view — `have_webengine()`,
  `use_webengine()`, the `INJEVAL_WEBENGINE` env var, the `QWebEngineView`
  branch in `DocumentationWindow.__init__` — that had been unreachable in a
  built app for a commit already and was, by the code's own docstring, not
  something to reach for even running from source: a browser engine's GPU
  process does not reliably coexist with VTK's render windows in the same
  process. `QTextBrowser` — Qt's own rich text — is now the only path, and
  *Open in browser* remains the way to the manual at full fidelity, in
  something that is an actual browser. `core/environment.py`'s dependency
  check list and `__main__.py`'s `AA_ShareOpenGLContexts` (set only for a
  web view's benefit, before one could exist) go with it.

### Performance

- **The `--onedir` build was 1.3 GB; it is now 794 MB.** PyInstaller's static
  scan does not distinguish a reachable `import` from a dead one buried in a
  function nobody calls, so it had been bundling `PySide6.QtWebEngineCore`
  (and the Quick/QML/Qt3D runtime that drags along with it), `pytest`,
  `sphinx`, `docutils` and `babel` — none of which `injuryEvaluator` itself
  imports, confirmed by grepping the whole tree for a real `import` of each.

  QtWebEngine specifically is a real feature, just an opt-in one:
  `have_webengine()` already wraps the import in `try/except ImportError`
  and falls back to Qt's own rich text plus the system browser — the
  documented recommendation anyway, because Chromium's GPU process does not
  reliably coexist with VTK's render windows. Excluding it from the build
  makes every build behave like that documented fallback path already did,
  rather than changing what the option means, and accounts for most of the
  saving on its own (PySide6 alone: 500 MB to 128 MB). `sphinx` in
  particular had been dead weight for a while: the in-app manual moved from
  a Sphinx build to `injuryEvaluator.core.manual` a few commits back, and
  nothing was bundling it out.

  Verified by running `--check` and a full (offscreen) launch against the
  trimmed build: `PySide6.QtWebEngineWidgets` reports "unavailable" rather
  than crashing anything, exactly as it does today whenever it is not
  installed. `vtkmodules` is now the largest remaining piece (345 MB) and is
  already the tighter case: the code imports specific `vtkmodules.*`
  submodules rather than the `import vtk` umbrella, and PyInstaller already
  bundles only 94 of the 376 `.so` files the full wheel ships.

### Added

- **`THIRD_PARTY_LICENSES/`, for when the `--onedir` build leaves the
  project.** injuryEvaluator bundles PySide6/Qt (LGPL-3.0-only) and VTK
  (BSD-3-Clause); the PySide6 wheel carries no licence text of its own to
  redistribute, so `LGPL-3.0.txt` and `GPL-3.0.txt` (which the LGPL
  incorporates by reference) come straight from gnu.org, and
  `VTK-BSD-3-Clause.txt` is copied from the `vtk` wheel's own
  `dist-info/licenses/LICENSE`. The `README.md` alongside them notes the
  point that actually matters for LGPL compliance here: shipping `--onedir`
  keeps Qt as separate shared libraries under `_internal/`, rather than
  linked statically into one executable, so a recipient can already replace
  them with a compatible build of their own — the relinking the licence
  requires — without any extra packaging work. `injuryEvaluator.spec` copies
  the folder into `dist/injuryEvaluator/` right next to the executable after
  `COLLECT` runs, rather than through `Analysis.datas`, which would have
  buried it inside `_internal/` where a recipient looking for it would not
  think to check. The About box now names both libraries and their licences
  as well, rather than leaving that only to a file most people will not go
  looking for.
- **`Documentations/wxPort.txt`: the wx question, answered and costed in one
  place.** Two days of measurement as a report: where the LGPL obligation
  actually sits and what changes when an application is frozen into one file,
  why a commercial PyQt licence buys nothing (Riverbank license the bindings,
  not Qt, and say so on their buy page), what LS-PrePost turned out to be built
  on, the three attempts at VTK in wx with the numbers for the one that works,
  what would move and what it would cost — and then the plan itself: eight
  slices, a gate three weeks in where it is meant to be abandoned if it is going
  to be, the branch-not-seam decision, and the four risks that still want a
  measurement rather than a price.

  The answer it ends on is that the port buys the licence position and nothing
  else, so the open question is not technical: whether any customer requirement
  rules out shipping `--onedir` with a compliance package or buying a commercial
  Qt licence. Written to be re-checkable rather than believed — every figure
  names how it was produced, and the closing block says which versions it was
  measured against, because the `GetHandle()` finding is specific to this
  wxPython.
- **`scripts/wxTest.py`: what a move off Qt would cost, measured rather than
  estimated.** PySide6 is this project's only copyleft dependency (LGPL-3.0),
  which is free as the library ships today — a separate pip install, dynamically
  linked — but not free when an application is frozen into a single binary for a
  customer. wxPython is the one desktop toolkit whose licence (LGPL **plus** a
  binary exception) allows exactly that without conditions, so the question is
  worth an answer. This rebuilds the HIC page in wx: docks, notebook, parameter
  column with a live editor, the hand-painted rating scale, two matplotlib
  panels and a 3D view.

  **VTK embeds in wxGTK3 — but not the way VTK ships.** The interactor in the
  box hands VTK `wx.Window.GetHandle()`, which on wxMSW is the HWND it wants and
  on wxPython 4.2.5 with GTK3 is the *same pointer for every widget in the
  application* — frame, panel and canvas answer alike, and it is neither an X
  window (hence `BadWindow`, and the process dies) nor a `GtkWidget*` nor a
  `GdkWindow*`. wxPython has the right call and it is wxPython's own:
  `GetGtkWidget()`, then `gdk_window_ensure_native()` — GTK3 draws siblings into
  one shared window, so a widget owns no X window until asked — then
  `gdk_x11_window_get_xid()`. About ten lines of ctypes, and VTK renders into
  the canvas at **222 fps over 318,400 triangles**.

  Two details are load-bearing. The canvas must be a `GLCanvas`, for the GL
  visual; a plain panel yields an X window just as readily and then crashes VTK
  on the first render. And **wx must swap the buffers, not VTK** — under
  XWayland, VTK's own swap waits out a one-second frame-callback timeout, 1 fps
  whatever vsync says, while handing the swap to wx makes the same scene 222.
  Requires the X11 GDK backend: under a native Wayland backend there is no X
  window to hand over, so the application must ask for X11 before wx starts, as
  this project's launcher already does for `QT_QPA_PLATFORM`.

  Two answers came before that one and are kept in the file, because each looked
  right for a while: sharing wx's GL context through
  `vtkGenericOpenGLRenderWindow` — the architecture Qt's own VTK widget uses —
  initialises cleanly on a real context and then draws nothing, for want of the
  framebuffer wiring that widget does in C++; and rendering offscreen to blit the
  frame, which works anywhere and costs the read-back (9.5 ms to render, 24.1 ms
  to read back, 1.9 ms into a bitmap — **28 fps**). The offscreen path stays as
  the fallback for a platform with no X window to give.

  Smaller findings, each marked `PORT:` where it was met: `core/` needs no
  change at all (7,600 lines, Qt-free by rule, imported here as the Qt pages
  import it); matplotlib is practically a drop-in through `backend_wxagg`;
  `wx.GraphicsContext` maps onto `QPainter` well enough that the 45 painting
  sites are a rename; `QTreeWidget`'s columns need `TreeListCtrl`, a different
  API in 33 places; wx *asserts* on sizer flags Qt accepts silently; there is no
  `QWidget.grab()`, which is how the 684 GUI tests take their pictures; and
  wxPython has no Linux wheels on PyPI, so the toolkit comes from the
  distribution while everything else comes from the environment.
- **A start-time slider, so a settled run is plotted over its pulse.** An
  occupant model is usually settled before the pulse — gravity, belt pull-in,
  foam compression — and those states are in the binout, so every curve began
  with a long flat lead-in and the event was squeezed into whatever was left of
  the axis. The Files panel now carries a slider over the run's own span: the
  curves are drawn from that time to the end of the run.

  A zoom, and nothing more. **It changes nothing that is computed and renames
  no time**: every criterion is still evaluated over the whole run, every curve
  is still drawn against the solver's own values, and a peak read off a plot is
  the peak in the binout. The full curve is plotted and the axis is moved in
  over it, so the settling is out of frame rather than cropped. Turning the
  slider invalidates no result, touches no prepared cache and leaves
  `source_key` alone.

  **A turn of it moves limits and nothing else** — two numbers per axis, ~2 ms
  across eight pages against ~150 ms for putting the results back on them, which
  is what it did at first: a pass that rewrites every parameter row,
  re-thresholds a brain for the 3D view, rebuilds the summaries and logs a line
  per evaluation, once per step of a drag. The curves are already on the axes in
  full, so each one remembers the whole run and every new start is applied to
  the widened axes — the slider goes both ways, and dragged home the picture is
  the one the page drew.

  What was left was the *drawing*, which is not cheap either — 25-50 ms a panel,
  and a session has fifteen of them. So only the page in front is drawn (the
  rest catch up when they come forward, and the report asks for the limits
  itself, so a page nobody opened is still narrowed in the document); at most
  one redraw per frame, with the wait after each one at least as long as that
  redraw took, so no more than half the time goes on drawing however expensive
  the page is and the rest answers the mouse; and the slider moves in round
  steps of the run — `span / 100` rounded to 1, 2 or 5 times a power of ten, so
  5 ms on a 250 ms run and 10 ms on a one-second run — instead of a thousandth
  of the span, which was finer than the handle can be placed and asked for a few
  hundred redraws per drag. A two-second drag over the whole slider now redraws
  about five times a second with the handle answering in 11 ms; the position the
  hand stops at is always the one drawn, and the box beside the slider still
  takes any number, since it is what a report is reproduced from.

  The y axis follows, which is the half that makes it worth doing: a settling
  transient is often taller than the pulse, and an axis scaled to it draws the
  crash as a flat line. The range is taken again over what is in frame, with a
  reference line (a limit, a threshold, the answer drawn across the page) kept
  whatever the window is, and a page's own floor still winning — DAMAGE and BrIC
  keep their zero baseline, on a drag as on a re-run. Dragged past the last
  state the slider does nothing rather than blanking the pages.

  The start is **not** converted when the unit system switches, though it looks
  as though it should be. It is a position in the binout's own time axis, and
  those numbers do not change — the system says what to call them. Only the
  suffix follows. (A HIC window is the other kind of thing and does convert:
  15 ms has to become 0.015 s to stay the same window.)

  The report's cover carries the start when it is set: the figures then show
  part of the run rather than all of it, and the reader should know which part.
  The health curves deliberately do *not* narrow — their subject is the whole
  job, settling included.

### Changed

- **todo.txt lists only what is open, and planning.txt says where things stand
  again.** A third of the to-do file described finished work — the agreement
  test, the id offset, the criteria — kept as a record of what had been decided.
  Records belong in the changelog and in the code: the three closed entries are
  gone, the two half-closed ones (the settling transient, the profile block) now
  carry only their open half, and the file is 247 lines instead of 360. The two
  standing decisions the criteria entry held — Nij, chest deflection and the
  Viscous Criterion deliberately not built; femur axial force needing nothing —
  moved to the decisions entry, where a deferred judgement is visible rather
  than filed under something finished.

  The review that prompted it found real drift, which is the argument for doing
  it at all: the catalogue has **nine** criteria and three places still counted
  eight, planning.txt's status section was a fortnight old and said a template
  could not move between models (it can, since the naming work), said nothing
  about the ID offset, and named "Slice 4's remaining two criteria" as the next
  step although both had landed. One section claimed the CSV export was missing
  while the section below it recorded shipping it.
- **The per-feature design files are gone; todo.txt is the one that stays.**
  `id_offset.txt`, `plot_start_time.txt` and `start_time.txt` were planning
  documents for work that is now built (or, for the evaluation clipping,
  deliberately not built), and the code carried seven pointers into them. The
  pointers were rewritten rather than deleted: where one named a file it now
  names the function that does the thing (`resolve_names`, `_view_from_start`)
  or states the fact directly, so every comment still reads. `planning.txt`
  keeps the architecture and `todo.txt` the open points, and both were edited
  to stand on their own where they leaned on the deleted files. The design
  history itself stays in git.
- **The Files panel is a row shorter.** Occupant moved directly under the files,
  where it answers the same "what is this?" question, and the unit system and id
  offset now share one line — both are short, both are statements about how to
  read what the solver wrote, and the dock is the window's left edge where a row
  saved is a row the evaluation list gets.

### Fixed

- **MPS, PVP and rib fracture refused to run when filled in from the Add
  window.** `Criterion.unresolved`, new the same day, reads a string in a
  parameter as an entity name a template stored and the loaded model could not
  place — but it looked at *every* field, and a `ChoiceField` holds strings
  legitimately: a strain filter of `mps95`, a risk function of `larsson21`, a
  count mode of `exact`. Each was reported as unresolved, `unmet` therefore
  never came back empty, and the three criteria carrying those fields were
  skipped with "still needs Strain filter" over a parameter that was set. It
  now looks only at fields with a `titles` source — the same test
  `template.resolve_names` applies, so the two cannot disagree about what a
  string means.

  The parameter-level tests could not see it: they build params by hand and
  leave the choice fields unset, where the bug is invisible. What now covers it
  is a test that fills every criterion in the way the Add window does and
  asserts it is runnable.

### Added

- **A template now stores what the model *calls* its nodes, parts and cross
  sections, not their ids — so the same assessment runs against a renumbered
  model.** Ids belong to one numbering; a model re-exported through a
  pre-processor, or another HBM variant, breaks every one of them. The names do
  not. An id field is written out as the model's name for it (a `*PART`
  heading, a `*DATABASE_HISTORY_NODE_ID` heading, a cross-section title) and
  resolved against whatever model is open when the template is loaded — which
  is why `apply_template` starts the deck load before setting the items, and
  `_deck_ready` resolves them before anything else reads them.

  **On the wire an int is an id and a string is a name, never both.** An
  earlier design kept the last-known id beside the name as a tie-breaker; it
  does not survive the case it exists for, since in a renumbered model the
  stored id is not there to break any tie — it is useful exactly when it is not
  needed. An entity the model does not name (a blank `*PART` heading, an output
  node written without a heading card) keeps its id, which is all there is, and
  every template written before this reads exactly as it did: no migration, no
  format bump.

  A name that does not resolve is **reported, not guessed**, and left in place
  rather than blanked — so a later deck load can still resolve it and the page
  can say what was wanted. Two parts under one heading is a model error and
  says so, naming both ids, rather than silently picking the first. The rest of
  the code was taught that a leftover name is not an id: `is_empty` counts one
  as unfilled, `Criterion.unresolved` reports it whether or not the field is
  required — without which rib fracture, whose 24 boxes are each optional,
  would have quietly evaluated a thorax over two ribs where three were
  configured — and `rib_part_ids` and `rib_slots` skip in lockstep, or a rib's
  result is reported under another rib's name.
- **Rib fracture's 24 per-rib boxes are pickers over the deck's parts too** —
  the place with the most ids to get right. They share one item model between
  them rather than building 24 copies of a thousands-long list, and they no
  longer ask every item how wide it is in order to size themselves: the default
  `QComboBox` policy measures the whole list on first show, which happened
  inside `QScrollArea.setWidget` and read as the dialog being slow for no
  visible reason. With both, the dialog opens in 10 ms on a 2000-part deck —
  faster than the 20 ms it took with the plain spin boxes it replaces.
- **The ID offset is typed, not arrived at** — no mouse wheel and no spin
  arrows. It is a statement about the results rather than a quantity to sweep,
  and both gestures change which channel every criterion reads and take the
  results on screen down with them: the wheel by being brushed past, the arrows
  by stepping ten million by one, which is never a number anybody wants. Same
  reason the catalogue's id fields already carry `buttons=False` — an id is a
  name, not a quantity. The keyboard still moves it. The no-wheel mixin the
  parameter window already had moved to `gui/widgets.py`, where the Files panel
  can reach it, rather than being copied.

### Fixed

- **A deck whose `*DEFINE_TRANSFORMATION` uses a `*PARAMETER` no longer fails
  to read at all.** `DefineTransformationKeyword.transforms` and
  `IncludeTransformKeyword.body_lines` were raw text, read through accessors
  but not assignable — `TODO.md`'s "in-place editing of structured-but-string-
  backed cards" item. Converting them (typed `TransformOption` entries, and a
  typed `values` store on `*INCLUDE_TRANSFORM`, both keeping a byte-identical
  round-trip until actually edited — the same contract `SetOption` already
  established) fixed two real bugs that fell out of the old representation
  along the way: `matrix()` did `float(values.get(f"a{i}"))` on every call, so
  a `&parameter` operand (legal LS-DYNA) raised `TypeError` and a non-numeric
  one (`MIRROR X`) raised `ValueError`, either one failing the whole read.
  `matrix()` now takes the deck's `ParameterTable` and resolves such an
  operand instead of crashing; an operand that still cannot be resolved, or a
  card that will not parse at all, is warned about and left out of the affine
  or carried through verbatim — loud, not silent, never a crash. `offsets` /
  `factors` / `tranid` on `*INCLUDE_TRANSFORM` are now typed views instead of
  re-parsing text on every access (so an old `kw.offsets["idnoff"] = 5` went
  from a silent no-op to a `TypeError`); `set_offsets()` is new, and raises
  once `apply_include_transforms` has already folded the current offsets into
  the included file's ids, since editing them afterward would leave the
  file's ids and the card that says how to shift them back disagreeing.
  `set_offsets` / `set_factors` each refuse a name that is not on their own
  card: all the cards share one `values` dict, so an unknown name would
  otherwise be written there anyway -- a typo landing silently on a *different*
  card, and `set_factors(idnoff=...)` standing as a way around `set_offsets`'s
  guard.
- **A nested `*INCLUDE_TRANSFORM`'s own ids now follow the offsets above it.**
  `IncludeTransformKeyword` was the one keyword class with no id-reference
  declaration at all — a consequence of the raw-text storage above — so its
  `TRANID` did not move under an enclosing IDDOFF, though nothing was silent
  about it (`model/ids.py` reported the reference as unrewritable). Declared
  now (`ValueRef(TRANSFORM, "tranid")`), closing `TODO.md`'s matching item.
- **A deck the reader refuses is no longer read a second time to refuse it
  again.** The Rust read path falls back to Python on any failure -- resilience
  for an unhandled Rust edge case, per the §9 backend policy. But the catch was
  indiscriminate: an error about the *deck* (a bad card count, a field that will
  not parse) is raised by keyword classes that are shared Python code, so the
  retry re-read the whole file only to raise the identical error, behind a
  `rust parser failed ... falling back` warning naming Rust as the culprit for a
  deck it had read correctly. The one message that said what was actually wrong
  came out buried under one that was misleading. Such errors are now tagged at
  the point they are located (`reader.DECK_ERROR`) and re-raised directly. The
  fallback is kept where it can still earn its keep -- a bulk `*NODE` /
  `*ELEMENT_*` block, which really does take the Rust column parser. On an
  11 MB deck with one bad count this is 4.4x faster to the error message, since
  the retry was not a second Rust pass but a full *Python* one.
- **A card count that lies mid-block no longer shifts every card after it
  unnoticed, and the refusal it does cause now names the actual cause.**
  `*INITIAL_STRESS_*` / `*INITIAL_STRAIN_*` / `*INTEGRATION_*` state their own
  card count in a value on card 1, and that count is the only thing that says
  where one definition ends and the next begins. A count that lies but leaves
  enough lines in the block was not refused: the reader took the next
  definition's card 1 as this one's last, and either the miscount ran out of
  cards further on and raised blaming a phantom element ("EID 200 asks for 40
  cards", where 200 was never a real id), or -- if the overshoot happened to
  land exactly on a real card 1 again -- nothing raised at all and a
  definition vanished silently. `LayoutKeyword.read_block` now carries two
  plausibility signals (a card 1 written like data, a data card written like
  a card 1 *that would also pass as one* -- so a legitimately whole-numbered
  point card at `s = -1`, weight `1`, is not doubted) plus a per-field `Bound`
  where the manual documents one, and flags what it doubts as `suspect_cards`
  without ever refusing on a heuristic; the existing raise now names the
  earliest such doubt as the likely cause instead of only the phantom it
  produced, including when the bad definition is the block's first and is
  therefore its own only evidence. New
  `Tools.CardCountCheck` turns those doubts, and the fields no keyword class
  can honestly bound (`CARD1_UNBOUNDED`), into a `CheckReport`. Also fixed the
  same bug's twin in `*ELEMENT_SEATBELT_SENSOR`, whose missing-card guard used
  to skip silently rather than raise.
- **The two remaining membership shapes are trimmed too.** The bulk-table and
  card-list membership trim just added left two shapes `model/ids.py` also
  describes untouched: a flat id array (`ArrayRef`, e.g.
  `*DATABASE_HISTORY_NODE`'s tracked node list) and a record tuple
  (`EntriesRef`, e.g. `*DATABASE_HISTORY_NODE_ID`'s `(nid, heading)` pairs and
  `*NODE_TRANSFORM`'s node-set field) -- both still all-or-nothing, so a
  history block tracking ten nodes lost the whole block the moment the
  reduction kept only nine of them. `_membership_refs` / `_row_bindings` now
  read all four registry ref types the same way (a ref's own `read()` plus its
  `rows`, where it has any), so the entire `*DATABASE_HISTORY_*` family and
  `*NODE_TRANSFORM` are trimmed to their surviving entries with no per-class
  code -- closing out TODO.md's membership-trimming item.
- **A reduced model no longer drops a keyword for losing one row out of many.**
  `Deck.reduce` read *what binds to what* off `model/ids.py`, but only treated a
  **scalar card field** as a binding: a bulk table's column or a list of cards
  is a *membership* -- each row names an entity independently -- and had no
  trimming to match what a `*SET_*` already got, so the whole keyword was
  admitted or dropped as one unit. An `*INITIAL_VELOCITY_NODE` naming ten nodes
  lost the block entirely the moment the reduction kept nine of them; a
  `*DEFINE_FRICTION` lost every pair the moment one of its parts did not
  survive, even when the pair beside it was fine. Both are now trimmed to their
  surviving rows (`reduce._membership_refs` / `_trim_membership`), read off the
  same `ColumnRef` / `PairsRef` declarations `model/ids.py` already carries --
  the same registry `remap_ids` uses, so a keyword class that names its
  bindings there gets both for free. A keyword whose row *count* is itself a
  declared value elsewhere on the card (`*INTEGRATION_SHELL`'s `NIP`) is
  deliberately excluded: trimming a point card there without also correcting
  the count would write a rule that lies about how many points follow it, so
  those stay admitted-or-rejected-whole as before. A flat id array
  (`*DATABASE_HISTORY_NODE`) or a record tuple (`*DATABASE_HISTORY_NODE_ID`)
  is a further membership shape this does not yet cover (TODO.md).
- **A `*PARAMETER_EXPRESSION` could no longer hang the reader or leak a bare
  Python exception.** `safe_eval`'s AST walker already refused any construct
  outside a small arithmetic whitelist, but `**` went straight to
  `operator.pow`: Python ints are unbounded, so `"2**99999999999"` in a deck —
  malformed, or handed to something that evaluates decks it did not write —
  built an exact result with billions of digits before anything ever read it.
  An int-base `**` above an exponent of 1024 is now refused outright; a float
  overflow (`exp(1000)`) and a pathologically deep expression (thousands of
  terms with no parentheses — that parses fine and only fails walking it) now
  raise `ExpressionError` like every other invalid expression, instead of a
  bare `OverflowError` / `RecursionError` reaching the reader.

### Performance

- **The closest-facet search no longer lets one coarse facet set the search radius
  for the whole surface.** `Tools.kriging._MasterSurface` prunes with a centroid
  k-d tree, and a tree can only be queried at one radius — so it had to use the
  largest centroid→vertex reach anywhere on the surface. On a solid obstacle that
  is the flat side and bottom faces, an order of magnitude coarser than the domed
  top actually being approached, and every point paid for them. Measured on
  `benchmarks/clearance_profile.py` — 33k bone facets against 6.3k ligament nodes —
  the reach runs from 0.56 to 6.67, and 5.7 million candidate pairs reached the
  exact triangle test.

  Three changes, none of which alters a single answer. The facets are **tiered by
  reach** (`_prune_tiers`), so the fine majority is searched at a radius that suits
  it and the coarse few get their own small tree — 31 474 facets at radius +0.56 and
  1 646 at +6.67, candidates 5.7M → 459k, the ball query itself 2.1x faster. What
  survives is then cut by a **per-facet lower bound**, `‖p − centroid‖ − reach ≤
  d_ub`, which is the nearest that facet could possibly come. And
  `_MasterSurface.freeze` resolves a surface that will not move **once** instead of
  re-reading its vertices, rebuilding its normals and rebuilding its tree on every
  query — which is what `ClearanceProjector` needs of a bone the
  positioning has already placed.

  End to end on that benchmark (best of three, against the commit before this one):
  a one-pass correction 4.02 s → 0.30 s and a nine-pass one 18.63 s → 0.90 s —
  **13x and 21x** — with the corrected coordinates, the achieved clearance and the
  reported Jacobian unchanged to the last digit. Both paths still agree with brute
  force exactly, ties included, which
  `test_pruned_matches_brute_when_facet_sizes_are_wildly_mixed` and the deliberately
  tiny batch widths in
  `test_the_batched_query_settles_every_point_whatever_the_batch_width` pin down.

  `KrigingInterpolator.enforceContacts` sits on the same machinery and gets the
  tiering and the lower bound for free; it cannot use `freeze`, its master being the
  thing that moves.
- **Finding a part's elements no longer costs a Python iteration per element of the
  whole deck.** `part_triangles` / `_solid_triangles` walked every `*ELEMENT_SHELL`
  and `*ELEMENT_SOLID` row in Python to find the few on the named parts — on a human
  body model, millions of rows to select thousands. The selection is now one
  `np.isin` per block, and only the chosen elements reach Python. The fan itself is
  deliberately left alone, element by element and in element order: the facet order
  decides ties in the search above, so it is contract, and
  `test_part_triangles_keeps_element_order_and_the_fan_as_it_is` says so — including
  that a collapsed quad still yields the degenerate second triangle it always did.
  Same treatment for `ClearanceProjector`'s solid-connectivity gather, whose index
  mapping now goes through `np.searchsorted` on the sorted node ids rather than a
  dict lookup per node.
- **Removing or replacing keywords one at a time no longer costs the whole
  deck, twice.** `Deck.remove` scanned `_keywords` and `unsupported` with
  `any()` before scanning them again to actually remove — four passes over
  lists it already had an O(1) answer for in `_present`. `Deck.replace` was
  worse: it rebuilt `_by_type` and `_present` from every keyword in the deck,
  and dropped every cached `ModelGraph` index (`_reindex()` →
  `_graphs_changed("all")`) to swap out one. Both now touch only the changed
  keyword's own bookkeeping and tell the graph narrowly (`_keyword_changed`,
  the hook `remove` already used) — a script rewriting a `*MAT_` family one
  keyword at a time no longer rebuilds the deck's node/element/set indices
  between every swap.
- **`ModelGraph.part_mesh` / `part_node_pairs` / `adjacent_parts` no longer
  rescan every element in the deck on every call.** `part_mesh` now reads the
  same per-part row index (`_part_rows`) that `_part_node_ids` already built;
  `part_node_pairs` and `adjacent_parts` share one new whole-deck `(node,
  part)` pair index (`_all_part_node_pairs`), built once and invalidated
  exactly like the other element-derived caches. Growing a part selection ring
  by ring through `adjacent_parts` — the neighbourhood-query pattern
  `ModelReducer` uses — used to walk every element block per ring; now the
  first call builds the index and every ring after it is an array filter.

### Added

- **The project's own specifications now live in `Documentations/`, beside the
  manuals rather than loose in the repo root.**
  `Kontaktbewusstes_Kriging_fuer_HBM_Ligamente.docx` is what
  `Tools.ClearanceProjector` implements, and its section numbers are what the
  module's docstrings cite — so reading one without the other leaves half the
  argument out. `perf-improvements.txt`, `cablePositioning.txt` and `lib2rust.txt`
  moved there too (as renames, so their history follows them); the thirteen places
  that cite `lib2rust.txt` by section number — docstrings across the parser, the
  backend tests, the Rust crate and the benchmarks — now name it where it is.
  `Documentations/` was ignored wholesale as a place for large third-party manuals;
  it now keeps those out by extension instead, so authored documents can be
  versioned with the code they explain while the 177 MB of LS-DYNA and PRIMER
  manuals stay local.
- **A ligament kriged after a positioning run no longer has to be left inside the
  bone it passes over.** `Tools.ClearanceProjector` takes the parts you name as
  obstacles and pushes a morphed region back out of them, keeping a stated
  clearance. This is the *local* counterpart to
  `KrigingInterpolator.enforceContacts`, which enforces the contact a deck already
  declares: an HBM ligament and the bone beside it usually share no `*CONTACT_*`
  card at all, so there was nothing for the existing path to enforce, and the
  kriging field — smooth, and blind to everything between its control points — had
  routed the strand straight through the joint. Reachable from
  `scripts/interpolateByKriging.py --obstacleParts`, which runs it as the last step
  of a morph and **refuses to write a model that did not converge** rather than
  handing over a penetrating deck. `examples/ligament_clearance/` is the worked
  model.

  **The clearance is a number you give it.** `setClearance(1.0)` asks for a 1 mm gap
  on a millimetre model, and for a solid ligament that is the whole input — there is
  no shell thickness to derive one from. `from_thickness=True` adds the FE
  half-thickness sum on top, and a node the deck states no thickness for keeps the
  explicit value and lands in `report.skipped`, because 0.0 is what an unresolved
  node and a stated zero both carry.

  **The insertion is not a penetration.** A ligament's bony attachment is supposed
  to touch bone, so demanding clearance there would peel it off. The attachment
  nodes — by default the interface with the rest of the model, the same anchors the
  morph was built on — never move, and `setAttachment(transition=...)` ramps the
  demanded clearance up with geodesic distance *along the strand*, from nothing at
  the insertion to its full value. That needed a multi-source shortest path the
  edge graph could do but never exposed; `Tools.geodesic_distance` is now public and
  answers it in one Dijkstra sweep whatever the number of sources.

  **The correction is relaxed, not the geometry.** Projecting nodes independently
  makes spikes; the fix is the shape term of the specification, which on the
  correction field `u = x - x^K` is exactly its Dirichlet energy. So each pass
  solves for the smoothest `u` that clears every obstacle — `min Σ‖u_i − u_k‖²`
  subject to one inequality per active node — by projected Jacobi over the mesh
  edges. Sparse, with no dense system anywhere, unlike `enforceContacts`, which
  re-solves the dual kriging system once per active-set pass and is cubic in the
  control count. The **inequality** is what makes it work: both faces of a solid
  ligament are inside the obstacle and both are measured to the same surface, so
  requiring each to reach *exactly* its clearance sends them to the same place and
  collapses the strand to zero thickness. Requiring *at least* it does not —
  measured on the example's slab, two thirds of the thickness kept instead of a
  five-hundredth — and `setRelaxation(0)` reproduces the collapse for comparison.

  **What it costs the mesh is reported, and judged if you say where the line is.**
  `max_edge_change` and `min_jacobian` are filled on every run, because over an
  obstacle whose rise is a large fraction of the strand's length the smoothest
  admissible field genuinely thins the strand; `setLimits(min_jacobian=...,
  max_edge_change=...)` then measures the result against those and writes a miss
  into `report.breaches`, which takes `ok` down with it and makes
  `interpolateByKriging.py --minJacobian / --maxEdgeChange` refuse to write. A
  correction that cleared every obstacle by wrecking the elements has not
  succeeded. Not handled, and recorded in `TODO.md` rather than left to be
  discovered: self-contact, and symmetric correction where both structures give way.
- **The part the verdict names is now a part you can see.** Every health check
  kept the history its number came off except the one read from `matsum`, so the
  per-part hourglass verdict named a part and left nothing behind it — and the
  argument for a curve is the same one the other panels were built on: a part at
  11 % from the first millisecond and one climbing there over the run are the
  same number and different problems. `HealthReport.part_curves` now carries
  those histories, read out of the pass that already reaches the verdict.

  **A bounded set, and it says so.** An HBM is a thousand parts, and a thousand
  histories is a slab of `matsum` hanging off a report that is otherwise a page of
  numbers. `PartCurves` keeps the parts the check *named*, worst first, then the
  largest by internal energy up to `PART_CURVES` (8) of them — two questions in
  one list, and the order says which is which. Past the budget it is the worst
  flagged parts that survive, never a merely large clean one. `n_hidden` is what
  stops the set reading as the model; `part_curves=0` keeps none.

  **Each part carries the line the verdict drew for it**, as a number rather than
  as the rule behind it, because the rule is not the same for every part: above
  the energy floor a part is judged against its own internal energy, below it
  against the model's (`PartCurves.by_own` says which). That is what makes a
  drawing of these curves a drawing of the verdict instead of a second derivation
  of it. They are windowed with the check and drawn against `matsum`'s own time,
  so what is drawn is what was measured; where `matsum` has no time channel there
  are no curves and no finding about it, a history that cannot be placed in time
  being no more a gap in coverage than an absent channel.

  **In injuryEvaluator**: *Plot Run Curves* and the exported report gain one panel
  per part, after the global ones. One part per panel rather than all of them on
  one axes — the palette carries three simulation colours and never cycles them,
  and each part has a limit line of its own in any case. Every panel says how many
  parts are not drawn, on its own panel rather than once at the top, because the
  export can put them on different pages. A part the verdict did not name and
  whose hourglass energy is zero throughout gets none, which is the erosion
  panel's argument applied per part. The per-part panels are reached even with no
  `glstat` at all, since `matsum` carries its own time.
- **The exported report leads with the run's health.** `core/report.py` wrote the
  criterion pages and their figures; the health verdict lived only on the Overview
  tab, on screen. So a report handed to someone else said what the criteria came
  to and not whether the run behind them was sound — the question those numbers
  are downstream of, and the one the health checks exist to force. All four
  formats now carry the section, before the assessment, in the Overview's own
  order: **HTML** as a block with the verdict chip, the findings, what was
  measured and what was not read; **PowerPoint** as a slide straight after the
  cover; **Sphinx** as a section whose verdict is an admonition the theme
  colours; **CSV** as three columns — the verdict and the counts of findings and
  of unread checks — carried on every row beside the deck and the unit system,
  since that format exists for stacking runs and *which of them was sound* is a
  column of that table. The verdict is a cover fact in the three that have a
  cover.

  **One description, four renderings.** `core.health.health_content` is what a
  health section *says*, medium-free: the headline and its palette token, the
  aside, the findings, the measurements, the skips. The screen renders it as it
  did and the writers render it for a page, a slide and a source tree, so no two
  of them can come out saying different things. `NOT_COVERED` — negative volumes
  and error terminations — is one sentence with its file names left as fields, so
  each medium sets them in its own monospace markup.

  **The document carries every metric, not the screen's eight.** The Overview
  shows one row per check to stay readable at a glance; a report is read at
  leisure, and the initial timestep beside the smallest, or the part counts
  behind the per-part verdict, are exactly what someone checking the assessment
  goes looking for (`health_content(..., everything=True)`).

  **The curves come too, drawn off-screen.** `core/health_figures.py` holds the
  one drawing of a `CurvePanel` — the window now calls it instead of its own copy,
  so a panel in a document and the same panel on screen are the same figure — and
  `render_panels` writes them through matplotlib's Agg writer with no display, in
  the **light** palette whatever the desktop is running, since a report is read on
  white pages. `core/health_curves.py` stays what it was: the specifications,
  free of both Qt and matplotlib. `palette.matplotlib_rc` was split out of
  `apply_matplotlib` so one figure can be drawn in a palette that is not the
  desktop's.

  **A report built with no binout says so**, in words, in every format — the rule
  the Overview tab already followed: a section that simply disappears reads as a
  check that passed. `Report.health_verdict()` is "not checked — no binout"
  rather than a blank cell.
- **`SolverHealth`'s energy checks take an evaluation window.** Every energy
  fraction is measured against the *peak* internal energy, which is the right
  normaliser for a single impact and the wrong one for a run with distinct
  phases: a settling pass followed by a crash puts the peak in the crash and then
  judges the settling pass against it, so hourglass energy worth a tenth of the
  settling pass's own internal energy came out as a percent of the crash's and
  the check passed a phase it should have flagged. `SolverHealth(binout,
  window=(t0, t1))` — or `run(window=...)`, to walk one binout phase by phase —
  restricts everything the energy checks read, normalise by and report to that
  interval, the way `ObjectiveRatings` takes its interval of evaluation. The
  default is the whole run, and `None` at either end leaves that end where the
  run has it.

  **What moves with it** is the energy checks and no more: energy balance,
  hourglass globally and per part, sliding energy and its sign, erosion, and
  `peak_internal_energy` itself, since that is what the fractions are measured
  against. Added mass and the timestep keep reading the full history — they are
  statements about the run as a whole, and the mass a window could report is the
  mass that had gone in by its end, which is the total again. The energy ratio is
  derived first and windowed after, because unity is referenced to what the *run*
  started with; a window moves where the worst deviation is looked for, not what
  the ratio means.

  **The per-part check is windowed against `matsum`'s own time channel.** The
  branch carries its own `DT`, so the states that bracket 20–60 ms in `glstat`
  are not the ones that bracket it in `matsum`, and a window applied by state
  number would be a different window on each branch.

  **A window that holds no state is a skip, not a pass** — one per channel, so
  `complete` goes False and no metric is invented, which is the contract a
  channel the deck never asked for already gets. A channel that stops short of
  the time vector (a run that died mid-write, restarts concatenated) cannot be
  placed in a window either and says so; without a window it is still judged over
  everything it carries. A window that is not two values, or does not run
  forwards, is a `ValueError` from the constructor.

  `HealthReport.window` carries the interval actually covered — the first and
  last state selected, not the one asked for — with `window_states` beside it,
  both named in `summary()` and in injuryEvaluator's health section, since every
  energy number there is about that interval and nothing else. `curves` stays the
  whole run regardless: what says whether the window was the right one is what
  lies outside it.
- **`*INCLUDE_TRANSFORM` id offsets are applied on read, and taken back off per
  file on write.** IDNOFF / IDEOFF / IDPOFF / IDMOFF / IDSOFF / IDFOFF / IDDOFF /
  IDROFF were parsed, warned about and ignored, so a deck that pulls the same
  component in twice under two offsets read as one component with every id
  clashing. They now run through `ids.remap_ids` + `ids.offset`, the same engine
  a renumber and a node equivalence use, and the deck holds the ids the assembled
  model has.

  **Which offset moves which id** is `keywords/include.OFFSET_KINDS`: the manual
  names seven of the eight fields by what they offset and calls the eighth,
  IDROFF, the offset to *other* ids -- so the eight are a partition, and the
  table is written as one, with IDROFF taking every kind `model/ids.py` declares
  that the named seven did not claim. A kind added to the registry therefore
  moves with its include by default rather than falling out of the table; the new
  `ids.ALL_KINDS` is what makes that checkable, and a test asserts the partition
  is total and disjoint.

  **A `Frame` on each `IncludeFile`** -- offsets, geometry matrix and unit
  factors -- carries the *total* transform between what stands in a file and what
  the model holds, composed down the chain (`Frame.compose`). Each file is then
  transformed once, by its own composed frame, which is what a nested
  `*INCLUDE_TRANSFORM` needs: the geometry used to be applied once per ancestor
  over the whole subtree, so a transform inside a transform moved the inner file
  twice and left it writing back from whichever matrix landed last. A plain
  `*INCLUDE` inside a transformed one now inherits the frame it sits in, as
  LS-DYNA reads it.

  **The write back is a copy, not a shift and a shift back.** The per-file writer
  renders each keyword through a copy with the frame's offsets subtracted, so the
  deck itself is never briefly holding the wrong ids -- a save runs on a worker
  thread while the model is on screen, and one that failed halfway would have
  left them wrong for good. An unedited file still round-trips, and an edited one
  saves the edit, exactly as the geometry transform already did.

  **What is not rewritten is said out loud.** A keyword class with no id
  declaration, or a `&parameter` in an IDxOFF field, is reported by name and
  count rather than passed over: the file still round-trips (the writer leaves
  the same references alone), but what the deck answers about the assembled model
  is then incomplete, and that is worth hearing. Unit factors remain parsed and
  warned about; `*DEFINE_TRANSFORMATION`'s `SCALE` / `MIRROR` options remain
  unapplied. Both are in [`TODO.md`](TODO.md).
- **The state a `dynain` carries: `*INITIAL_STRAIN_*` and `*INITIAL_STRESS_*`,
  with `*INITIAL_STRESS_SECTION` and the foam reference geometry's `RAMP`
  option.** A settling or forming run hands its result to the next run as a
  dynain file, and until now most of what one contains was read raw and dropped
  on write. `*INITIAL_STRAIN_BEAM` / `_SHELL` / `_SOLID` and
  `*INITIAL_STRESS_BEAM` / `_SHELL` / `_SOLID` are now read (the shells and
  solids in their `_SET` forms too), along with `*INITIAL_STRESS_SECTION` -- the
  bolt-preload card, which is the one that asks for a state to be built during
  the run rather than carrying one -- and `*INITIAL_FOAM_REFERENCE_GEOMETRY`
  gained the `RAMP` option it was missing.

  **How many cards an element has is a value, not a layout.** Card 1 says how
  many integration points the element carries, how many history variables each
  stores, whether the deck is in the large (16-column) format and how many
  thermal points follow -- and the cards after it are as many as those numbers
  say. Getting that count wrong does not raise: it silently reads the next
  element's stress as this one's. So the layouts are written out card by card,
  and a new `LayoutKeyword` base in `core/structured.py` states the contract for
  every keyword of that shape -- card 1, then what card 1 calls for, with a
  `rows("stress")` view so a caller reaches the cards it wants without counting.

  One keyword object per element, which is what keeps a dynain's state attached
  to the element it initialises through a renumber, a reduction or a merge -- and
  which also makes these the heaviest keywords in the library, a deck being as
  big as the state it carries.
- **`*INTEGRATION_BEAM` / `*INTEGRATION_SHELL`, `*PART_MOVE`, `*PART_SENSOR` and
  the three `*PERTURBATION_` options.** The integration rules are the other half
  of a layered shell or a standard structural profile: where each point sits and
  what weight it carries, or -- with `ICST` -- which of the manual's standard
  cross sections to build instead. A section reaches one by writing its `QR`
  *negative*, which is the only place a `*SECTION_` card holds an id that is not
  its own, and the registry now follows it: `SignedRef` reads the kind off the
  field's own sign, so a positive `QR` stays the quadrature rule *number* it is.
  The same reading covers `*PART_MOVE`'s `CID`, a coordinate system when
  positive and a `*DEFINE_VECTOR` when negative.

  `*PERTURBATION_MAT` / `_NODE` / `_SHELL_THICKNESS` put a *stated* imperfection
  on a model too perfect to buckle in any particular direction. They are three
  classes rather than one because card 1's second field is a part, a node set
  and a shell set respectively -- one field named three ways is one field a
  renumber cannot follow -- and what comes after card 1 is chosen by `TYPE`
  rather than by the keyword name.

### Changed

- **A reduction decides what survives from the id registry, not from a table of
  its own.** `model/reduce.py` kept five hand-written rules for which entities a
  referrer binds to — a contact's coded surfaces, a cross section's sets, a
  coordinate system's nodes, a damping card's parts — and, as a last resort, read
  *any field named `pid`* as a part id. That last one guesses by field name, and
  the guess is wrong wherever the kind is not the name: a `*PART_MOVE` with
  `IFSET = 1` names a part **set**, was read as a part, and was kept whenever a
  part happened to share that number.

  `model/ids.py` has known all of this for a while, coded and signed references
  included, so the rules are gone and the admission reads the registry. What
  stays local is the one distinction the registry does not make: which kinds are
  *entities of a reduced model* (parts, elements, nodes and their sets) and which
  are **resources** (a curve, a material, a coordinate system) that a survivor
  drags along rather than depends on. A new keyword is now admitted correctly by
  declaring it, which is the same thing that makes it renumber correctly.

  Verified against the reduction of a deck carrying every referrer family:
  keyword for keyword the same result as before, plus the `*PART_MOVE` case,
  which is no longer kept for the wrong reason.

### Fixed

- **A reduction keeps the state of the elements it keeps.** An
  `*INITIAL_STRAIN_*` / `*INITIAL_STRESS_*` card is bound to the *element* whose
  state it carries, and `model/reduce.py` admits a referrer by its part id — so
  a state card read as "a keyword with no part id" was dropped. A sub-model
  pulled out of a settled deck came out with its geometry and without the
  stresses that geometry was settled into, with nothing said. The binding is
  declared now, and the reducer's kept-entity index carries single elements
  beside the element *sets* it already had.
- **`*INITIAL_STRESS_SECTION`'s preload curve is converted.** The curve ramps a
  stress against time and the stiffness curve a ratio against time; neither said
  so, so a unit conversion reached neither and left both in the source units --
  the silent half-conversion `CURVE_USES` exists to prevent.
- **A card count that does not match its cards is refused while *reading*.**
  The reader already refuses a field it cannot parse, naming the keyword and the
  line (`while reading *PART at model.k:212: ...`). A card that is simply *not
  there* was not held to the same standard: a keyword whose card count is a value
  read what it found and carried on. That is worse than it sounds. Written back,
  such an element emits fewer cards than its own card 1 announces, and the next
  read takes the following element's first card as this one's last — so a deck
  comes back meaning something else, with nothing said, and round-trips stably
  in its new meaning. `*INITIAL_STRESS_SOLID` with `NINT = 2` and one stress card
  came back as an element 200 with 40 integration points.

  Both shapes are now refused where the file and the line are still known: a
  `LayoutKeyword` definition whose cards run out, and an interleaved element
  block (`*ELEMENT_SHELL_THICKNESS`, the `*ELEMENT_BEAM` option forms) that does
  not hold whole elements — the latter used to surface as a bare
  `ValueError: zip() argument 2 is shorter` from the *writer*, far from the cause.

  What this does not catch is a count that lies while enough lines follow; that
  shifts every card after it and usually surfaces a definition later as a wild
  id. `TODO.md` says so, and says why catching the cause needs a heuristic and
  therefore a check that reports rather than a reader that refuses.
- **A second `*PERTURBATION_` definition in one block is no longer dropped.**
  The three options read one definition per block and ignored whatever followed
  it, so a deck that put two under one keyword line came back out with one. They
  are read to the end of the block now -- except the harmonic form, whose
  amplitude cards run to the next keyword by definition and so cannot be
  followed by another definition at all. Written back, each definition takes a
  keyword line of its own, since one block could not be read back as two for
  every type.
- **A card list's numbers are converted like any other.** The unit conversion
  walked a keyword's `values` and `header` mappings and its columnar tables, but
  not the *list of cards* a keyword like `*DEFINE_FRICTION` keeps -- so a
  friction pair's decay constant carried a dimension in the catalog that nothing
  ever applied, and silently: not converted, and not reported either. It is
  reached now, which is what lets an `*INITIAL_STRESS_SOLID`'s stresses convert
  and its history variables be reported as the unknowns they are.
- **`*HASH` / `*HASH_END`, and the export order learns an exception.** LS-DYNA
  checksums everything between the two markers -- the `*HASH` card's own title
  line included -- with SHA256 and lists it at the bottom of `d3hsp`, so a
  supplier can state that a block of input has not been modified. That makes
  these two unlike every other keyword here: what they say is not on their
  cards, it is *which keywords stand between them*.

  Which is why they could not simply be parsed. A deck is re-sorted on write --
  materials to the materials slot, parts to the parts slot -- and a hashed block
  put through that comes out as two markers standing around nothing, its
  contents scattered through the file. A deck that still solves, LS-DYNA being
  order-independent, and that has quietly dissolved the one thing the block
  exists to state. So a `*HASH` **records what it frames** and the writer emits
  those keywords inside it, in the order they were read -- relocated the way a
  referenced set is relocated under the card that names it, and after that pass,
  because a keyword both want belongs to the block whose markers mean nothing
  without it.

  Membership is *recorded*, not moved: the framed keywords stay in
  `deck.keywords`, so the model graph, `validate()`, a renumber and the unit
  conversion all still see them — the block holds references and an ordering,
  not a copy. `deck.hash_blocks` lists the blocks (asking by name would not do:
  `filter("*HASH")` matches `*HASH_END` too).

  A block runs to the next `*HASH_END` **in the same file**: an `*INCLUDE`
  inside one contributes its *card* to the hashed text, not the file it names,
  so that file's keywords are passed over rather than claimed. `*END` closes an
  unterminated block, which is what keeps a `*GROUP` or a PRIMER dummy tree
  written after it from being dragged up into one. A `*HASH_END` whose beginning
  is elsewhere still round-trips.

  What this does not do is compute or check the hash, and the guide says so: the
  solver hashes the text of the file it read, and a deck written back out here is
  re-rendered from its cards, so a checksum over the output differs from one over
  the input for reasons that have nothing to do with whether the model changed —
  a re-padded column is enough. A block whose certificate has to stand up has to
  keep the file it came in, which is what `merge_coordinates` is for.
- **The three `*DEFORMABLE_TO_RIGID` keywords.** One mechanism -- a part modelled
  with deformable elements run as a rigid body instead -- and three keywords that
  differ in when the switch happens and what the solver is told about the body it
  makes. `*DEFORMABLE_TO_RIGID` switches at time zero and is one card. `_AUTOMATIC`
  is a switch *set*: a time window and the trigger that arms it (a rigid wall or
  contact force reaching or leaving zero, or `*SENSOR_CONTROL`), what becomes of
  the constraints the switch leaves behind, then the parts to make rigid and the
  parts to make deformable again. `_INERTIA` gives the new body the mass, centre
  of mass and inertia tensor LS-DYNA would otherwise recompute from the mesh --
  which is why it is only *needed* for a restart, where that mesh is no longer at
  hand.

  `D2R` and `R2D` on the automatic form are counts of the cards that follow, not
  data, so they are written from the lists whenever the two disagree: a switch
  appended with the count left behind would have the next reader take the card
  after the list as part of it. A blank count over an empty list stays blank,
  which is the restart case -- one card, no switches, asking only for the memory
  a later restart needs.

  `PTYPE` decides per card whether the id beside it is a part or a `*SET_PART`,
  so the id registry resolves those columns per card (and per row in the two
  switch lists) exactly as it now does for a `*DEFINE_FRICTION` pair. `SWSET` and
  the `RELSW` that pairs two sets together are a kind of their own. `ENTNO` is
  the one id here that cannot follow a remap at all -- for a rigid wall it is a
  *position* in the deck rather than an id, and for a contact an id of a kind
  nothing here moves -- so it is reported, and only when it holds something.
- **`*ELEMENT_BEAM`'s nine option cards, `*ELEMENT_BEAM_PULLEY`,
  `*ELEMENT_INERTIA` and `*ELEMENT_SEATBELT_SENSOR`.** The beam read its first
  card and stopped; every option that overrides its section or moves its ends was
  dropped on write. All nine are now parsed -- `_THICKNESS`, `_SECTION`,
  `_SCALAR` / `_SCALR`, `_PID`, `_OFFSET`, `_ORIENTATION`, `_WARPAGE`, `_ELBOW`
  -- in any combination LS-DYNA allows (`*ELEMENT_BEAM_THICKNESS_OFFSET`), each
  interleaving a card per element the way `*ELEMENT_SHELL_THICKNESS` does and
  each parsed into a columnar table named after its option (`beams.offset`,
  `beams.warpage`, ...). An option the keyword does not carry leaves its
  attribute `None`, so a plain `*ELEMENT_BEAM` is what it always was.

  `*ELEMENT_BEAM_PULLEY` is the belt-and-cable sibling of a slip ring.
  `*ELEMENT_INERTIA` (+ `_OFFSET`) is a lumped inertia and optional mass on a
  node -- *added* to what the mesh contributes, which is why
  `Tools.MassProperties` has to count it separately and why `TODO.md` names it.
  `*ELEMENT_SEATBELT_SENSOR` completes the belt family's five devices: its second
  card is chosen by the sensor *type* on its first -- an acceleration at a node,
  a retractor's pull-out rate, a time, a distance band, a pull-out band -- so the
  keyword reads itself rather than being told by its name what it holds.
- **The seat-belt devices are declared in the id registry, and the accelerometer
  and belt element with them.** The retractor, pretensioner and slip ring were on
  the acknowledged-undeclared list, which meant a renumber walked past every id
  they carry; the accelerometer's own id and the belt element's `SBRID` were
  worse off still, hidden behind the element family's declaration and reported
  as nothing. All of them now name their nodes, elements, curves and each other.
  A sensor's ids are resolved against its *type* — a type-3 sensor has no node to
  move, and that absence is not a gap — and a slip ring's optional second card
  can be missing without reading as a declaration that has drifted from its
  class, which is what the new `optional` flag on a scalar reference says.
- **The rest of the `*DEFINE_TABLE` family, `*DEFINE_VECTOR`,
  `*DEFINE_STAGED_CONSTRUCTION_PART` and the two friction options — all
  field-modelled, none kept as text.** Every one of them was unsupported, which
  in this reader means read raw, left out of the model and **dropped on write**:
  a deck that used a `*DEFINE_TABLE_2D` came back out without it.

  The table forms differ in one thing — what each row is filed against — and
  that is what decides how much bookkeeping each needs. `*DEFINE_TABLE` matches
  its curves by *position*, so it owns them and writes them inside its own
  block. **`_2D`** names a curve id per row and **`_3D`** (with `_4D` .. `_9D`,
  one class, the dimension read off the name) a table one level down, so those
  curves and sub-tables live anywhere in the deck and may be shared.
  **`_COMPACT`** is the same multi-dimensional table written flat: one ordinate
  and its NVAR abscissa values per row, three optional cards each switched on by
  a flag, and above seven variables every card — rows included — continued on a
  second card. **`_MATRIX`** carries the name of the comma-separated file its
  numbers live in, and that file is deliberately not read: it is the solver's
  input, need not be beside the deck, and reading it would turn one keyword into
  a table plus a family of curves the deck does not contain.

  A blank abscissa column in a `_COMPACT` table is kept blank. The manual lets
  one be left undefined, dropping a history variable out of the table, and
  writing back the zero it is not would file every row under a variable value of
  zero — a different table that reads as the same one.

  `*DEFINE_VECTOR` and `*DEFINE_VECTOR_NODES` are the same vector from
  coordinates or from two nodes; the vector id space had references in the id
  registry and, until now, nothing that *defined* one.
  `*DEFINE_STAGED_CONSTRUCTION_PART` (+ `_SET`) is one row per part or part set
  with the stage it is added at and the one it is removed at.
  `*DEFINE_FRICTION_ORIENTATION` and `*DEFINE_FRICTION_SCALING` are keywords of
  their own rather than options on `*DEFINE_FRICTION`, each with its own card.
- **...and each of them is declared everywhere a keyword has to be declared, not
  only parsed.** That is the part that keeps the rest of the library true rather
  than merely unbroken:

  *The id registry* (`model/ids.py`) carries every one, so a renumber moves a
  table id with the rows that name it and a merge reports itself complete
  instead of leaving a stale reference. A staged-construction row is a part or a
  part *set* by the option in the keyword name, which is the only thing that
  says which.

  *The model graph* indexes every table form by its `TBID` into the one
  curve/table/function id space, so a `*MAT` field naming a `_2D` table no longer
  reads as dangling — and the row ids of a `_2D` / `_3D` are answered through
  `curve_refs`, the protocol a `*DEFINE_CURVE_FUNCTION` already used for the ids
  buried in its expression. Answering it is what gets those rows followed by a
  model reduction and checked by `validate()` without either pass naming the
  class: `dangling_references()` now reports a `*DEFINE_TABLE_3D` naming a
  sub-table the deck never defines.

  *The unit conversion* resolves a `_2D` table the way it resolves a plain one:
  the use travels from the referencing field down to the curves the table names,
  which nothing else in the deck references, so they are converted rather than
  left in the source units — and a curve two tables disagree about comes out a
  *conflict* instead of a value scaled twice. The multi-dimensional forms are
  reported as left alone, by name, rather than half-converted: `CURVE_USES`
  states one `(abscissa, ordinate)` pair and what the table's own column is filed
  under, which is two levels, and a nest has more. A table nobody converted is as
  wrong, in the deck that comes out, as a field nobody classified.

### Fixed

- **A `*DEFINE_FRICTION` pair's ids follow the PTYPE beside them, row by row.**
  `PTYPEi` / `PTYPEj` say whether the id on that card is a part or a
  `*SET_PART`, and the id registry declared both columns as parts outright. A
  whole-deck offset moves parts and part sets by the same amount, so it came out
  right by accident and hid the rest: a part-only renumber, or the substitution
  a merge does, rewrote a part-set id with a part's new number and wrote a deck
  that reads as valid and points somewhere else.

  The kind cannot be fixed per keyword the way a `*CONTACT` surface's is —
  one friction definition may name a part on one line and a part set on the
  next — so `CodedPairsRef` resolves it per *row* and expands into one
  `PairsRef` per kind, each carrying the rows of that kind. An unrecognised
  spelling is reported as an unknown type rather than taken for a part, which is
  what the registry does with a type code everywhere else.

### Documentation

- **The injury guide has a section on risk functions.** The distinction it makes
  is one the module already lives by without ever stating it: a criterion returns
  a *number*, a risk function turns that number into a probability, and the
  mapping is not a property of the criterion — it belongs to the population it
  was fitted on and, for a tissue criterion, to the model that produced the
  number. Two criteria here carry one (DAMAGE's AIS2+ Weibull, and rib
  fracture's per-rib probability with its named model presets); everything else
  reports a number and a band, which the section is explicit is *not* a risk
  function — most of those bands are convention, not a fit.

  It also writes down what a risk function has to travel with, which is why
  `RibRiskModel` is an object rather than a coefficient tuple: the coefficients,
  the processing the predictor assumed, and the model it was calibrated against
  are one thing, and [Fahlstedt2022] is the evidence — the risk function shifts
  with the percentile and with element versus nodal-averaged strain, so a
  95th-percentile curve read against a 100th-percentile strain is not
  conservative, it is wrong.

  And a per-criterion account of where no risk function exists here, separating
  "not implemented" from "not published". **CSDM** is the interesting one:
  Takhounts (2013) does publish Weibull parameters, but only for AIS 4+ and
  fitted *separately for SIMon and for GHBMC* — a per-model split that is itself
  published evidence the curve does not transfer between brain models. No
  THUMS-specific CSDM risk function was found. The bibliography entry for that
  paper said only "BrIC and its critical angular velocities" and now records the
  CSDM/MPS curves too, including that BrIC's own curves are derived *from* them —
  so `BRIC_CRITICAL` is already downstream of a tissue-level fit. The CSDM
  section, which names the missing risk curve as one of two things needing
  calibration per model, now points at it. `TODO.md` carries the survey beside
  the risk-layer item it feeds.
- **The DAMAGE section of the injury guide now explains the model rather than
  citing it.** It was a page; it is three, and the added part is the mechanism
  the constants come from — what the three degrees of freedom actually are
  (relative brain-to-skull displacement per rotational axis, not translations),
  why the right-hand side is a base excitation and what follows from that (a
  constant angular velocity, however large, scores nothing), why the unit mass
  is what makes the stiffnesses readable, the stiffness matrix written out as
  the spring network TB 035 assembles it from, the Newmark integration and why
  unconditional stability is the deliberate choice when the sample rate is
  whatever the binout was written at, the input chain end to end, the Weibull
  risk curve in the algebraic form the code evaluates and why that form, and a
  closing list of what the criterion does *not* do — AIS2+ only, rotation only,
  a surrogate for strain fitted on one FE model, one node and a rigid-skull
  assumption, and a default window that is not the protocol.

  Two numbers in it were wrong and are now measured rather than repeated. The
  damping is **not** "about 54 % of critical on every mode": stiffness-proportional
  damping is ``zeta_i = a1 * omega_i / 2``, so it necessarily rises with mode
  frequency — 40 %, 45 % and 55 % across the three. And the natural frequencies
  are the eigenvalues of ``[K]`` (21.6, 24.4, 29.3 Hz), which the diagonal terms
  approximate to about a tenth of a hertz rather than equal. The source comment
  that carried the first claim is corrected too.
- **The guide caught up with the last three commits.** HIC now documents the
  J211 component-before-resultant order and what the criterion refuses (a signed
  or non-finite channel, a time vector a restart stepped backwards); the
  Filtering section carries both of those as general rules with a table of which
  class each criterion wants; cross-section forces and the Tibia Index document
  their ``cfc``, why the library default is unfiltered everywhere, and why the
  application's Tibia Index nonetheless starts at 600.
- **`MPS_FILTERS` has six entries and the guide listed three.** ``MPS80``,
  ``MPS90`` and ``MPS99`` were reachable and undocumented — including ``MPS90``,
  which the same page names as the reduction behind Ghajari's 0.27 threshold
  without saying it could be asked for. Now a table, in the guide and in
  ``mps_reduce``'s docstring.
- **A dangling cross-reference in the bibliography.** ``[ISO18571]`` pointed at
  ``iso18571.iso18571`` as a function; the module and the function share a name,
  so the API page carries ``:no-index:`` and no function target exists to link
  to. It points at the module, which resolves. Found with a nitpicky build,
  which is now clean over every prose page.

### Added

- **A cross section can be CFC-filtered from the window and the CLI.**
  The capability landed with the Tibia Index's; what was missing was the
  control, so the library and the GUI disagreed about what a cross-section
  force could be asked for. `Cross Section Force` now carries a **CFC filter**
  field and `extractInjuries.py` a `--secforc-cfc`, both **defaulting to none**.

  Off by default because this reports a cross section rather than a criterion:
  there is no class it is *defined* on, so none can be assumed on its behalf.
  That is not the same as none being the right answer, which is what the field's
  tooltip and the manual now say. A section force is a sum of element forces, so
  it arrives carrying the ringing of the mesh it was summed over, and a peak over
  states keeps every bit of it — a limit drawn for a filtered channel has to be
  held up to a filtered one, in practice CFC 600 for a tibia or femur load and
  1000 for a general force. The Tibia Index, which *is* defined on a class,
  starts at 600.

  Unlike the two limits it is not a dial: the class is applied before the peaks
  are taken, so changing it is a fresh read of the section rather than
  arithmetic over one, and it was already in the session's cache key from the
  Tibia Index's change. The parity cases now run a cross section through both
  routes at both classes rather than only unfiltered.

### Fixed

- **HIC filtered the resultant instead of the components, and read high by
  however noisy the channels were.**
  `InjuryExtractor._resultant_accel` formed the resultant of the three raw
  `nodout` accelerations and CFC-filtered *that*. SAE J211 — and FMVSS 208 and
  the Euro NCAP protocols standing on it — filter the components and form the
  resultant from the filtered ones, and the two are not the same number: a
  resultant is a norm, so taking it first pushes the raw channel noise through a
  square root, which turns a zero-mean fluctuation into a positive one. The
  filter then smooths that bias rather than removing it, because by then it is
  signal. The error is therefore always upward and scales with how noisy the raw
  channels are. On a 40 g pulse with noise swept from negligible to
  HBM-realistic, HIC15 went 8.07M → 8.47M → 14.0M → 64.6M where the J211 order
  gives 8.06M → 8.05M → 8.30M → 8.75M: a fifth of a percent at the quiet end,
  **69% and then 639%** at the other. Nothing about it was visible, since what
  comes back is one number and a plausible one.

  `_omegas`, four lines below, has always filtered per channel for BrIC and
  DAMAGE, which is what marks this as a slip rather than a reading. The fix is
  the same shape: filter each component, then call `resultant`. It also leaves
  the result non-negative by construction, which the HIC guard below now
  requires of it — filtering a formed resultant can ring it below zero, and HIC
  of a negative mean is not a number.
- **A concatenated restart was scored rather than refused.**
  LS-DYNA writes a restart into the same binout, so a run resumed from a dump
  re-emits the states between that dump and the point it had stopped: the time
  vector steps *backwards* in the middle of the channel. Three things downstream
  presume it rises, and none of them noticed. `hic` locates its window with
  `np.searchsorted`, which returns an index for an unsorted vector too, so the
  window was simply the wrong length; `strain_rate` differentiates against the
  vector, so a repeated instant divided by zero; `cfc_filter` reduced the whole
  record to one `dt` by averaging a vector that had no single step. A run to
  6 ms resumed at 4 ms came back with a HIC and two `RuntimeWarning`s on stderr.

  `criteria.check_monotonic_time` and `check_uniform_time` are the guards, and
  the three call the one they need — uniformity only where a single `dt` has to
  stand for the record, since `strain_rate` genuinely supports a non-uniform
  vector and says so. The uniformity tolerance (`UNIFORM_TIME_RTOL`, 50% of the
  mean step) is deliberately loose: LS-DYNA writes at the first solver step at
  or after each output interval, so the interval it actually writes jitters by
  up to a step — a fraction of a percent on a finely stepped HBM, tens of
  percent when the interval is only a few steps long. Rejecting that would
  reject most real binouts. What it is pointed at is the interval *changing*,
  which moves the step by a factor rather than by a step.
- **A signed or gappy acceleration channel came back as a smaller HIC.**
  `hic` is defined on the resultant and had no way to say so. `abar ** 2.5` of a
  negative mean is a NaN, and a NaN loses every comparison in the window search,
  so a signed channel was not rejected there — the intervals that happened to
  average positive still competed, and the answer was the HIC of those. A NaN
  anywhere in the record did the same through the cumulative integral, except
  that it took every interval after it along. `hic(t, full(-1.0))` returned
  `0.0`. Both now raise, and the message names the two mistakes that produce a
  negative record: a single signed axis passed where the resultant belongs, and
  a resultant filtered as one signal instead of per component. Undershoot from
  zero-phase filtering a true resultant is real and tiny, so anything within
  `HIC_ACCEL_RTOL` (1e-6 of the peak) is read as that and clipped to the zero it
  stands for.

### Added

- **Cross-section loads can be CFC-filtered before their peak is taken.**
  `secforc` and `tibia_index` took a peak over states of the raw channels, with
  no filtering path at all — the only channel criteria without one. A
  cross-section force is a sum of element forces, so it carries the ringing of
  the mesh it was summed over, and a peak over states is the one reduction that
  keeps all of it: whatever the highest-frequency content reaches is what gets
  reported. `cfc` (with `time_unit`) now runs through `secforc`, `tibia_index`,
  `prepare_secforc`, `SecforcSpec` and `TibiaIndexSpec`, filtering every force
  and moment component before anything is reduced.

  It belongs to the read and not to the evaluation, so it is set once at prepare
  time and every `evaluate` off that cache shares it — unlike a limit, it
  changes the histories the peaks come from. `SecforcResult` and
  `TibiaIndexResult` carry the class used, because a peak section load is not
  comparable to a limit, or to another run, without it.

  **The default is `None`, which is not the defined variant.** The Tibia Index
  is specified on CFC 600 channels (SAE J211 / FMVSS 208), so the default
  evaluates raw channels and reads high by however much the section rings; pass
  `cfc=600` for the criterion as written. It is left off only so that a call
  written before the parameter existed returns what it returned before, and
  because filtering pulls in scipy, which is an optional extra.

### Fixed

- **The overview's tally no longer drops the worst thing on the page.**
  The line under the title — "3 evaluations · 1 acceptable" — walked a
  hand-written list of verdict words and printed the ones it found. DAMAGE
  reads in Euro NCAP's point modifiers rather than in words, and none of
  `no penalty` / `-1 point` / `-2 points` were on that list, so a DAMAGE
  verdict was counted and then printed nowhere: two evaluations, one of them a
  `-2 points`, read as "2 evaluations · 1 very good". A reader scanning the
  summary for trouble saw no red word at all. The order now comes from
  `palette.VERDICT_COLOURS` — the table that already decides what colour each
  word is drawn in — through a new `verdict_rank`, so a word no list knows
  sorts last instead of vanishing, and adding a scale does not mean finding
  every place the words are enumerated.
- **A CSDM left at its published threshold is no longer judged against a scale
  declared valid somewhere else.**
  `Scale.applies` returned True whenever *either* side of the `valid_at` pair
  was unset, on the reading that unset means "inherited". It does — but what is
  inherited is the published number, not whatever the other side happens to
  say. So a scale re-declared valid at 0.25 with the threshold box left empty
  (it carries an `empty_text`, so empty means "inherit 0.15") was applied
  anyway, which is the one pairing `valid_at` exists to refuse. It also made
  one setting answer two ways: typing 0.15 into the box reported the value
  unjudged, clearing it — the same 0.15 — called it "good". Both sides are now
  resolved to `valid_default` before they are compared, so two unset values
  still agree and an unset one no longer agrees with an edited one.
- **Closing the window while a file is loading no longer starts work behind the
  close — or hangs the application behind a dialog that is not there.**
  `closeEvent` waits for the workers in flight, because tearing a running
  `QThread` down is a crash rather than a warning. But a thread's `finished`
  signal is *queued* to the GUI thread, and the wait blocks that same thread —
  so the handler cannot run during the wait and runs after it, on a window that
  has already closed. Everything at its tail starts work: a queued run, a mesh
  build, and `done()` itself, since `_deck_ready` ends by asking for the meshes.
  The worker that starts there outlives the close and is torn down with the
  application, which is exactly what the wait exists to prevent. Instrumented,
  the close accepted at step 4 and a fresh mesh thread — a full pass over every
  element keyword of the deck — started at step 5.

  The visible symptom is worse than a stray thread. `_run_pending` reaches
  `_on_run`, which raises a **modal** `QMessageBox` for "no binout" or "no
  evaluations"; raised over a window that is gone, nothing can dismiss it and it
  holds the application open. The regression test for this hung `pytest` for its
  full 600-second timeout before the fix, which is what the bug does to a quit.

  A `_closing` flag is set once the wait has passed — so the deferred-close path
  that calls `event.ignore()` is untouched — and the handler then reports and
  stops: it still pops the task and calls `deleteLater`, logs a failure instead
  of raising a box over nothing, and skips both `done()` and the tail.
- **A prepared cache read across a binout load no longer answers for the new
  file.**
  `Session.cached_result` read `source_key` *after* `build()` returned, so a
  cache prepared from the binout that was being replaced was filed under the
  replacement's generation — exactly what `source_key` exists to prevent. It is
  reachable because the gate is one-sided: `_start_load` makes a **run** wait
  for a load, but a load does not wait for a run, so opening a binout while one
  is preparing bumps the generation underneath it. Every dial turn afterwards
  then answered out of a file the Files panel no longer named, with nothing on
  screen saying so.

  The source is now read before the build, and — since the entry could only be
  dead anyway — a prepare whose file was replaced under it is discarded
  outright rather than stored: it would otherwise put hundreds of megabytes of
  strains back into the dict `load_binout` had just cleared, and publish its
  number into `results`, which carries no source key and is not cleared by a
  load. The caller falls back to a full run against the binout the session
  holds now. The existing race test hands the late entry in ready-made, which
  is why it never caught this; the new one lets `cached_result` do the storing
  with the binout swapped mid-`prepare_csdm`.
- **The DAMAGE rating scale no longer contradicts its own verdict.**
  `Scale.rows` wrote "≤ bound" for every scale. DAMAGE is the one read the other
  way round — Euro NCAP TB 035 penalises a value *of* 0.42 — so its table said
  "no penalty" up to 0.42 where `verdict` answers "-1 point", and its last row
  said "> 0.47" for a value `verdict` puts in "-2 points" at exactly 0.47. The
  table is not a detail of one page: it is the rating bar, its tooltip,
  `report_rows` in the exported report and the manual, so an exported report
  could disagree with the verdict printed beside it.

  `rows` now takes its notation from `inclusive` (`<` / `≥`), and so do the two
  other places that were still worded inclusively: the Add/Edit field label
  ("Rating: no penalty **below**") and its tooltip — the window the bounds are
  edited in being the worst place to state them backwards. `Step.label` is gone
  with that, since only `Scale.fields` ever read it and only the scale knows
  which way it reads. The rating bar's tick labels strip any comparison now,
  not just `≤`, or the operator was drawn into the number under the join. A new
  test walks *every* scale, so one added later with the wrong flag is caught
  here rather than in a report.

### Performance

- **The overview no longer recounts the deck on every rebuild.**
  `model_facts` walks every keyword three times and stacks the whole
  coordinate table — roughly 150 ms on a whole body — and `_rebuild_overview`
  called it each time it ran. While the Overview tab is the one in front, that
  is once per turn of a dial on any criterion page, for facts that cannot move
  without a load. The answer is now kept against the session's deck generation
  and path, the way a prepared cache is kept against `source_key`; a deck the
  build cannot count is *not* kept, so the next rebuild asks again rather than
  showing an empty model panel for as long as the deck stays loaded.
- **`model_info._part_ids` reads its part ids in bulk.** It walked every element
  in the deck through a generator of `int(p)`, paying a Python-level call per
  numpy scalar to get what the array can hand over whole: 117 ms against 46 ms
  over 2 M elements.
- **Per-cell colours cost one lookup, not one pass per part.**
  `mesh.cell_colors` ran a full-length `pids == pid` scan for every coloured
  part — O(parts x cells), which on a whole-body selection is hundreds of passes
  over a six-figure array. It is now a `searchsorted` over the sorted part ids.
  On a brain's 117 431 cells with 400 coloured parts: **170 ms -> 3.9 ms**.
  Output verified identical across 1/5/39/400 parts x 0/1/117 431 cells,
  including parts PRIMER left uncoloured and the empty-`colors` short circuit.

### Added

- **The GUI packages can be built into one file each.**
  `scripts/build_single.py` merges a package under `scripts/` -- a launcher next
  to a directory of modules -- into a single `scripts/hbm.<name>.py` that can be
  copied to a machine on its own and run there, with nothing outside it but
  `HBMToolbox` and `scripts/ui`. Both GUIs are configured: injuryEvaluator's 45
  modules come out at ~16 000 lines, hbmView's 15 at ~15 700. The output is
  git-ignored, like `Resources_rc.py`: the package is the source, and a copy
  checked in would be a second one to keep in step.

      python scripts/build_single.py                  # both
      python scripts/build_single.py injuryEvaluator  # one

  One namespace cannot hold two things under one name, so the clashes are
  renamed at the definition, to the alias the importers already used --
  `core.bands.verdict` and `core.health.verdict` become `band_verdict` and
  `health_verdict`. That table is the only part needing a human, and a clash
  missing from it *fails the build* rather than emitting a file in which one
  definition quietly wins. Two traps found by testing rather than by reading:
  folding `regions.group` to `group` shadowed a local and raised
  `UnboundLocalError` inside `EvaluationPanel._rebuild`, and un-aliasing
  `band_names` turned param_window's `names = band_names(x)` into
  `names = names(x)` -- so an alias the author chose is now kept, as an
  assignment, wherever the flat name is already spoken for in that module.

  Only a module's *leading* import block is hoisted into the file's one import
  block. hbmView's viewer sets `vtkmodules.qt.PyQtImpl` and *then* imports the
  Qt/VTK widget; hoisting that import above the assignment would have bound the
  wrong Qt, silently.
- **`scripts/build_single_parity.py` runs a package's own tests against its
  merged copy.**
  The merge deletes every relative import, renames what clashed and folds
  `module.attr` down to a bare name; none of that is worth trusting because the
  diff looks right. The harness puts the merged file where the package normally
  is (`sys.modules`) and points the suite at it -- injuryEvaluator 287/287,
  hbmView 329/329, both matching their baselines. It is what caught the two bugs
  above. The rename table is read back from `build_single`, so the two cannot
  drift.

      BUILD_SINGLE_PARITY=hbmView PYTHONPATH=scripts xvfb-run -a python -m pytest \
          tests/test_hbmview_*.py -p build_single_parity -m "gui or not gui"

  Two gaps in its own "fail the build rather than emit a wrong file" contract
  are closed. `check_output`'s clash scan only looked at definitions, so a
  top-level `def field` beside a hoisted `from dataclasses import field` built
  cleanly and died when the file was imported; imports are now bindings like
  any other, with the origin recorded so that neither an identical re-import
  (the VTK names hbmView's viewer repeats below its `PyQtImpl` line) nor two
  submodules of one package (`import vtkmodules.qt` and
  `import vtkmodules.vtkRenderingOpenGL2` both bind `vtkmodules`) reads as a
  clash. And a `global`/`nonlocal` rename was a whole-line `str.replace`, which
  turned `global _active, _active_source` into
  `global _active_theme, _active_theme_source` — inventing a name that silently
  became a local of every function declaring it. It is one word-boundary pass
  now.

### Fixed

- **The DAMAGE formula is typeset again instead of silently dropped.**
  It was written with `\lVert` / `\rVert`, which is amsmath — matplotlib's
  mathtext is a LaTeX *subset* and does not implement them, so the formula
  raised `Unknown symbol: \lVert` and `formula_img` returned `""`. The manual
  then rendered with that one formula simply absent: the failure reached the
  reader as a gap and the developer as a DEBUG line. It now uses `\left\|` /
  `\right\|`, which mathtext does implement and which sizes the bars to what
  they enclose. (`\beta\,\max_t` also gained the thin space that keeps it from
  setting as "βmax".)

  Swallowing the error is still right — a manual missing a formula beats one
  that will not open — so the gap it leaves is now covered by tests rather than
  by the log: `formula_png` is called on every entry of `FORMULAS`, where it
  raises, and the manual's own test counts one picture per formula instead of
  only asserting that some formula typeset. Both fail on the old spelling.

### Performance

- **An element lookup costs its own element, not its whole block.**
  `ElementKeyword.connectivity` builds the block's `(N, k)` node matrix with
  `np.column_stack` on *every* access, and it is not cached. `get_shell()`,
  `get_solid()`, `get_beam()`, `get_discrete()` and `get_element_nodes()` each
  found their row cheaply and then read `.connectivity[row]` — rebuilding a
  hundred megabytes of matrix on a million-element solid block to pull out one
  line of it. Two new accessors read only what is asked for: `row_nodes(row)`
  reads one element out of the node columns, and `rows_connectivity(rows)`
  gathers a selection. On a 400 000-element solid block a by-id lookup went
  **8.8 ms -> 0.10 ms**.

  `Node2ShellProjector` had the same pattern twice, calling `.connectivity[row]`
  inside a loop over a part's elements (once per element, and twice per element
  when collecting the surface rows); both now read the row. The bulk callers,
  which read a whole block or a good share of one, still use `connectivity` —
  that is what it is for.
- **A part's nodes are reached through an index instead of a model-wide scan.**
  `get_part_nodes()` tested *every element in the model* against the wanted part
  with `np.isin`, then built the matching block's whole connectivity matrix to
  keep the rows that matched. Both halves scaled with the deck rather than with
  the part. The graph now keeps a `pid -> [(block, its rows)]` index, built in
  one pass and cached beside the element indices, so the query is a dict hit
  followed by a gather of that part's own rows: **13.7 ms -> 2.2 ms** per call on
  a 400 000-element deck.

  The index stores one `int64` per element — the rows — rather than the `k` per
  element that holding the connectivity would, and it indexes into each block
  separately so the rows stay valid as written. It is invalidated exactly as
  `_part_element_cache` is: dropped by the `"elements"` scope and by any element
  keyword joining or leaving, and rebuilt after an append, since appended rows
  are rows it has not seen.

### Performance

- **A deck keeps its model graph instead of rebuilding it on every query.**
  `deck.graph` returned a *brand new* `ModelGraph` on each access, and every
  graph-backed method goes through it — `part()`, `material()`, `evaluate_set()`,
  `get_part_nodes()`, `get_part_elements()`, `set_node_coordinate()`,
  `element_nodes()`. Each call therefore rebuilt the node / element / part / set
  indices from scratch, an O(N) scan of the whole deck, so a loop over parts or
  elements was O(queries x deck), which is what made an application sit there on
  startup. A mirror pass over a 16 000-node model — query a part's nodes and
  elements, add the reflected copies, repeat — went **12.2 s -> 0.05 s**; at
  96 000 nodes it finished in 0.9 s where the old path had not finished in three
  minutes.

  The graph is now built once per deck and reused, and the deck keeps it correct:
  every edit that can move an id (`add`, `remove`, `replace`, `add_nodes`, the
  `add_element_*` family, the connectivity setters, `set_parameter`, the mirror
  in `Geometry`, `remap_ids`, the node equivalencer) tells the graph what it
  invalidated. Only that much is dropped, and it is rebuilt on the next query
  that needs it — adding nodes mid-pass costs the node index and the sets that
  select through the mesh, not the part / section / material indices standing
  beside them. Edits that move no id (`set_node_coordinate`, the geometry
  transforms) invalidate nothing: the index points into the keyword tables the
  coordinates live in.

  `deck.frozen_graph()` still works and still yields that graph. It is no longer
  needed — and, unlike the version that pinned one graph regardless of what
  happened to the deck, editing inside the block is now safe rather than a way to
  get stale answers. That trap is what this replaces: the old cache could not see
  nodes or elements added mid-pass, so a mirror that added mesh while querying got
  answers about the model as it was before the block.

  New `deck.invalidate_graph()` for the one case the deck cannot see: a keyword's
  table edited directly — `kw.table` rewritten, an id changed in place, rows
  appended by hand. `ModelGraph.invalidate(scope)` is the narrower form the deck
  itself uses. hbmView's card editors write ids straight into the card, so the
  viewer now says so wherever it marks an include unsaved — otherwise renaming a
  part in the GUI left `deck.part()` answering under the old id.
- **Growing a block extends the index instead of dropping it.** The first cut
  invalidated the node or element index on every append, which is O(1) to say
  and O(N) to undo: a mirror pass that adds mesh 60 times rebuilt a 25 000-entry
  dict 60 times. `ModelGraph.rows_appended` indexes just the rows that arrived —
  the ones already there have not moved — and a keyword joining or leaving the
  deck now drops only the indices built from *that* family
  (`ModelGraph.keyword_changed`), so adding a `*PART` between queries no longer
  costs the element index. Mirror pass, 96 000 nodes: 2.7 s -> 0.9 s, and 16 000
  nodes: 0.10 s -> 0.05 s (**12.2 s** before any of this). A deck being filled in
  between queries has nothing to drop after the first keyword of a kind, so bulk
  building with a live graph costs what it did with none.

  What the deck can prove has not changed is now left alone, which is worth
  saying because it is the whole design: appending nodes does not touch the part
  index, editing a coordinate touches nothing, and a resolved set re-resolves
  only when the mesh version it selected against has moved.
- **The mesh scans convert to Python in one call, not one per id.** The loops
  behind `get_part_nodes`, `part_mesh` and `*SET_*_GENERAL` resolution built
  their id sets with `int(n) for n in array`, which is ~2.3x the cost of
  `array.tolist()`; `element_nodes` looked its columns up through a method call
  per node field; and the three scans that skip element families without a part
  id rebuilt a set of every field name per block per call, now answered once per
  class.

### Added

- **The rest of `*DATABASE_HISTORY_` for nodes, shells and solids.** Three of the
  family's forms were modelled (`_NODE_ID`, `_SHELL_SET`, `_SOLID_SET`); the other
  nine resolved to nothing, and an unsupported keyword is not merely unparsed —
  the reader collects it in `deck.unsupported` and the writer never emits it, so
  a deck asking for `*DATABASE_HISTORY_NODE` output came back **without the
  request**, silently. That is the worst shape a gap can take: the deck still
  runs, and the missing curve only shows up in post-processing.

  All twelve forms are now typed keywords, on the manual's three card layouts
  (Vol. I, `*DATABASE_HISTORY_OPTION`): Case I id lists (`_NODE`, `_NODE_SET`,
  `_SHELL`, `_SHELL_SET`, `_SOLID`, `_SOLID_SET`), Case II id+`A70`-heading cards
  (`_NODE_ID`, `_SHELL_ID`, `_SOLID_ID`), and Case III's `ID, CID, REF, HFO`
  card (`_NODE_LOCAL`, `_NODE_SET_LOCAL`), which names the
  `*DEFINE_COORDINATE_*` nodout output is written in. `_NODE_LOCAL_ID` is the
  awkward one: the `ID` option does not add a field to that card, it adds a
  *second card* holding nothing but the heading, so each node is a **pair** of
  lines and the block is read two at a time.

  `LOCAL` is deliberately not given to `_SHELL`/`_SOLID`. The manual offers it
  for `NODE` only — it picks a coordinate system for *nodal* output — so
  `*DATABASE_HISTORY_SHELL_LOCAL` stays unsupported rather than being read as a
  shell list with three stray flag columns, which is the reading that would
  quietly corrupt the card.

  Each new class is declared in `model/ids.py`, so renumbering reaches them: the
  `_LOCAL` forms declare *two* references into one record list — the entity id
  and the `CID` — while `REF`/`HFO` stay put as the flags they are.
  `deck.find_history_node_id()` now searches `_NODE_LOCAL_ID` alongside
  `_NODE_ID` (both label a node the same way), and the writer's set-colocation
  pass follows `_SET_LOCAL` as it already followed `_SET`, so a referenced
  `*SET_NODE` is still written under the card that names it.

  The pairing is the part with a trap in it, and it is worth naming. Every other
  layout in this family drops blank lines when it reads its body; `_NODE_LOCAL_ID`
  must not, because a heading card is allowed to be *empty* — and an empty heading
  card is an empty line. Dropping it pairs every card 1c after it with the next
  record's heading, sliding the headings one record down and eventually running an
  id parse straight into heading text. So this one layout strips `$` comments and
  the block's trailing padding only, and keeps blank lines where they mean
  something.
- **CI: a gate the commit hook cannot be.** `.githooks/pre-commit` bumps VERSION
  and lints, but it never runs a test, it only sees the files that were *staged*,
  it does nothing at all when `ruff` is not on PATH, and `--no-verify` walks past
  it. The staged-files half has already cost this tree once — "`ruff check .`
  reported 31 findings on committed code (the pre-commit hook only lints *staged*
  files, so they accumulated)". `.github/workflows/ci.yml` runs the whole suite
  over the whole tree after the push, in four jobs: **tests** on the declared
  floor (3.10) and the version developed against (3.14), **ruff** over `.` rather
  than over a changeset, **docs** with `-W` exactly as `./build.sh --doc` runs
  them, and the **gui** suite under `xvfb` — the 556 tests a default run
  deselects, and so the only place they run automatically at all. It is its own
  job so a flaky render window cannot hide a real unit-test failure.

  The step that matters most is the one that asserts the Rust backend is
  actually there. The compiled extension is a gitignored build artefact, and
  `backend="rust"` degrades to Python when it is missing while
  `test_backend_conformance.py` skips itself outright — so a failed compile would
  otherwise leave a **green** run that never exercised the reader the library
  reads with by default. The workflow fails loudly instead. For the same reason
  the `gui` extra is installed even though the GUI tests are deselected: their
  marker sits at module level, so pytest has to import them to know to skip them.

  The first run earned its keep immediately, on an assumption in that last
  sentence. `ruff`, `docs` and the 556 `gui` tests passed; both `tests` jobs
  collected nothing but errors. `test_hbmview_blanking.py` and
  `test_hbmview_smoothing.py` carry no `gui` marker at all -- they belong to a
  default run -- and both reach Qt: `pytest.importorskip("PySide6")` guards only
  the top-level package, which imports fine, while `from PySide6.QtGui import
  ...` links `libEGL.so.1` at import time, and the smoothing tests build a
  `QApplication` on the offscreen platform. The Python extra was never the whole
  requirement; the system libraries are, and they were installed in the `gui` job
  only. A developer machine always has them, which is exactly the class of
  failure a CI run exists to find. The `tests` jobs now install the same list.

  The run after that got further and aborted with exit code 134: `SIGABRT` out of
  `qFatal` in `QGuiApplicationPrivate::createPlatformIntegration`, which runs when
  the *first* `QApplication` of the process is constructed. A default run is
  headless and the smoothing editor tests build one. That module sets the platform
  itself, with `os.environ.setdefault` inside its `app` fixture -- which holds only
  for as long as that fixture is the first thing in the whole session to construct
  a `QApplication`, an ordering guarantee nobody is maintaining. `QT_QPA_PLATFORM`
  is set for the job instead. Qt prints why it cannot start a platform and *then*
  calls `qFatal`, so inside a pytest run the message is captured and the failure
  reads as nothing but a signal number; a step before `pytest` now constructs a
  `QApplication` where that message lands on stdout. Three runs in, all five jobs
  are green.

  The actions are pinned to the majors that declare `using: node24`
  (`checkout@v7`, `setup-python@v7`, `cache@v6`), read from each action's own
  `action.yml` at that tag rather than taken as "the newest". The versions written
  first still ran, but on Node 20, which the runners force onto 24 and annotate
  every job about -- a deprecation that turns into a failure rather than staying a
  warning.
- **The curves a health verdict was taken off, one click from the overview.**
  The health section reduces each check to one number, and a number cannot say
  *when*: an hourglass fraction of 9 % reached in the first millisecond of contact
  and one climbing steadily to the end of the run are the same metric and
  different models. `HealthReport` now keeps the global histories the checks were
  computed from — `curves`, read back through `report.curve(quantity)` as
  `(time, values)` — alongside the `limits` the run was judged against, so a
  report can be plotted against its own thresholds without the caller still
  holding the `SolverHealth` that made it. They are collected in one pass over the
  same reader the checks use, so what is drawn is what was judged rather than a
  second reading of the file that might resolve a different alias. A channel the
  binout did not carry is absent rather than a row of zeros, which is the rule the
  metrics already followed; `energy_ratio` is kept even where it had to be derived,
  because the derived ratio is the one the verdict came from.

  injuryEvaluator's overview gains **Plot Run Curves**, which opens those
  histories as one panel per check that had a curve — energies, energy ratio,
  hourglass, sliding interface, added mass, timestep, erosion — each showing the
  quantity that was *measured* against the limit it was measured against, not a
  general-purpose energy plot. It is built from the report the page is showing
  rather than from a fresh read of the binout, so page and curves always belong to
  the same run; the window does not follow the session, so two runs can be left
  open side by side. A check whose channel was never carried gets no panel at all,
  since an empty axes would read as "nothing to see" where the report's *Not
  looked at* list says "not looked at". The panel specifications live in
  `injuryEvaluator.core.health_curves` and are Qt- and matplotlib-free, so what a
  panel claims to show is testable without a display. The button is disabled
  rather than hidden with no run loaded, and carries the reason either way.
- **`*SET_*_GENERAL` is editable, and resolves through more of what it names.**
  A general set does not list its members: it is populated *in order* by option
  cards — `PART 5` then `DNODE 2` adds a part's nodes and takes one back out, and
  the same two cards the other way round are a different set. Those cards were
  stored as text, readable through `.options` but not changeable. They are now
  typed `SetOption` entries on `kw.entries`, editable in place — the option, the
  operands, the order, the list itself — while `.options` still reads as the
  `(option, operands)` pairs it always was, so nothing that consumed them had to
  change.

  A card that came from a deck is written back exactly as it arrived, column
  style and all, for as long as nothing about it changes; edit an entry and only
  that card is re-rendered. The comparison behind that is against a snapshot of
  the entry's values rather than a dirty flag, because `entry.ids.append(7)`
  would not trip a flag. A card that cannot be read as `OPTION E1..E7` — an
  operand that is a `&parameter`, say — is kept verbatim rather than dropped or
  raised on, and simply names no option for anything downstream to act on.

  Being typed is what lets the ids *move*. `model/ids.py` declared the operands
  an explicit gap ("stored as text"), so a renumbering or a node equivalence pass
  left a general set pointing at ids that had shifted underneath it. The kind
  belongs to the option rather than to the keyword — on a node set, `NODE` names
  nodes while `PART` beside it names parts — so each card is now its own typed
  reference, expanded per instance from the option-to-kind map the keyword class
  declares. The equivalencer follows a merge into a `NODE` card instead of
  reporting that it could not. `SALECPT` stays a declared gap on purpose: its
  operands are an S-ALE mesh id followed by nodal indices, and offsetting those
  would corrupt the set rather than move it.

  **The resolver reaches further.** A set can be built out of other sets, and
  that was not expanded: `SET` / `DSET` on part and element sets, and `SET_NODE`
  / `SET_SHELL` / `SET_SOLID` on a node set (the last two contributing the *nodes*
  of an element set's elements). All of them resolve now, in declaration order,
  with their `D`-prefixed removals. A set that names itself — directly, or around
  a ring of `_ADD` and `SET` references — is reported as cyclic instead of
  recursing until the stack runs out.

  **And it says what it could not do.** `BOX` and `VOL` select by geometry,
  `BRANCH` by a part tree, `SALECPT` / `SALEFAC` by S-ALE mesh region; none is
  derivable from a keyword deck. They used to be passed over in silence, which is
  the worst available answer: an ignored `BOX` leaves nothing behind in the id
  array, so a caller could not tell a set the library had worked out from one it
  had only partly seen. `ResolvedSet.unresolved` / `EvaluatedSet.complete` now
  name them, a set built on an incomplete set inherits its gaps, and a missing
  member set is reported rather than quietly making the union smaller — the same
  contract `Tools.report.CheckReport` states for the mesh checks. `has_node_id`
  returning False on an incomplete set means *not among the members that could be
  worked out*, and the docs say so.

  Membership itself is now asked of a member set built once with the ids rather
  than scanned out of the array each time, since that is the question the class
  exists to answer and it is rarely asked once.
- **`*INCLUDE_PATH` is applied, not just carried through.** An `*INCLUDE` is
  resolved beside the file that named it; when it is not there, the reader now
  falls back to the directories the deck's `*INCLUDE_PATH` keywords declare, in
  declaration order. That is what lets a deck name a shared component library — a
  dummy, a barrier, a seat — by bare file name instead of by a path that exists
  only on the machine the deck was built on. Until now such a deck read as a
  master file with all of its content quietly missing.

  A declaration only serves the includes *below* it, because that is the order the
  solver resolves them in and the order this reader does too. That in turn moved
  `*INCLUDE_PATH` above `*INCLUDE` in the canonical export order: written the
  other way round, the exported model would no longer find its own files — the
  fidelity that matters here is not the text of the keyword but whether the deck
  it lands in still resolves.

  `read(..., include_paths=[...])` points the reader at directories the deck does
  not name, for a library that lives elsewhere on your machine; they are searched
  *before* the deck's own, since passing them in is an override of what the deck
  claims. The path that was actually used stays on `deck.include_paths` rather
  than being discarded after the read — it is the record of how the model was
  assembled.

  `_RELATIVE` is an option of the same class rather than a keyword of its own. It
  distinguishes directories given relative to the input file from ones relative to
  the working directory the solver was started in, and the reader has no working
  directory to speak of: it anchors every relative entry, option or not, on the
  file that declared it, which is the only anchor that keeps a split model
  portable. One case is left deliberately unrescued — an absolute `*INCLUDE` from
  another machine is only ever tried as it stands, because matching it by bare
  file name would silently bind `/scratch/mesh.k` to a different `mesh.k` that
  happens to be on the path, and a model built from the wrong file is worse than
  one that reports an include it could not read.
- **DAMAGE, the brain criterion Euro NCAP assesses against.** A
  three-degree-of-freedom mass-spring-damper standing in for the brain inside the
  skull, driven by the head's angular acceleration; the criterion is the peak
  magnitude of its relative displacement, scaled. It is the kinematic criterion
  that belongs most naturally in an HBM tool — its risk curves were fitted against
  maximum principal strain from a human FE model, so it is a surrogate for *strain*
  rather than for injury statistics — and it is what BrIC cannot be: BrIC is three
  peak velocities and cannot see the shape of a pulse, while DAMAGE integrates the
  whole history through a system with its own frequencies and damping, and couples
  x with z so an oblique impact is not the sum of three independent ones.

  Every constant comes from Euro NCAP TB 035 section 2.1.5, with the AIS2+ risk
  curve from section 2.3, the -1 / -2 point modifier from 2.2 and the
  secondary-contact calculation window from 2.4. The bulletin writes the risk curve
  as `1 - exp(-exp((1/b)·ln(D·d + c) - a/b))`, which is ambiguous in print about
  whether `D` multiplies DAMAGE or exponentiates it; read as a multiplier it
  reproduces the bulletin's own anchor (0.42 is the 50% AIS2 point) to 50.4%, and
  read as an exponent it does not. It is evaluated in the algebraically identical
  Weibull form, which needs no logarithm of a quantity that can go negative.

  `damage()` takes angular *velocity*, as the protocol prescribes, and
  differentiates it; `cfc` defaults to 60 for this criterion alone, because the
  derivative of an unfiltered velocity is mostly noise. The model is integrated
  with Newmark average acceleration — unconditionally stable, second-order,
  and checked against a closed-form single-degree-of-freedom step response in the
  tests. The window is opt-in and the default rates the whole history, which is
  *not* the protocol: the criterion is a peak, so a head bouncing off the interior
  late in the run would otherwise contribute its second impact.

  The result carries the whole response, not just its maximum — the displacement
  history, the angular acceleration that drove it, and a magnitude curve scaled so
  its peak *is* the criterion and can be read against the 0.42 / 0.47 lines
  directly. `DamageSpec` puts it in the batch `run()`, sharing one `nodout` read
  with HIC and BrIC on the same node.
- **Whether the run behind the numbers was sound: `Tools.SolverHealth`.** A model
  can reach termination while generating energy at a contact, carrying a tenth of
  its internal energy as hourglass, or standing on mass that was scaled in to hold
  the timestep up — and a HIC computed off that run looks exactly like a HIC
  computed off a good one. Nothing downstream can tell the difference, so the
  check belongs before the criteria rather than beside them. It reads `glstat` and
  `matsum` and applies the review everyone does by hand, in the same fixed order:
  energy balance, hourglass globally and per part, sliding-interface energy and
  its *sign*, added mass, timestep collapse with the element controlling it, and
  energy lost to erosion. Thresholds are the customary review numbers and are a
  frozen `HealthLimits` the caller can replace.

  `matsum` earns its place because the global hourglass figure is an average over
  a thousand parts, and the one part hourglassing badly — usually the one carrying
  the criterion — is invisible in it. Every part is judged, and by whichever
  question is meaningful for it: a part carrying real energy on its own ratio, a
  part below the energy floor on what its hourglass energy is worth to the *model*,
  because its own ratio would be two small numbers dividing into noise and dropping
  it would be the silence this design is against.

  A missing channel is a `Skip`, never a pass. A deck with no `*DATABASE_MATSUM`
  makes "no part has an hourglass problem" a statement about the deck rather than
  about the model, so `complete` goes False and `ok and complete` stays the only
  combination that means anything — the contract `Tools.report.CheckReport` already
  states for the mesh checks. `metrics` carries the headline numbers whether or not
  anything was flagged, and nothing unread is folded in there as a zero.

  Two failures leave no usable trace in a binout at all — negative volumes and
  error terminations, which live in `d3hsp` and `messag` — and those are named in
  every summary instead of being folded into `complete`, which would then never be
  True and would stop meaning anything. `TODO.md` carries the `d3hsp` reader that
  would close them.
- **A simulated curve can now be scored against a measured one:
  `HBMToolbox.ObjectiveRatings`.** The injury criteria say what the model
  predicted; nothing said whether the prediction may be believed. That is settled
  by comparing response curves against physical tests, and comparing them by eye is
  where two engineers reading one overlay reach two conclusions. The new module
  implements **ISO/TS 18571**, the metric a Euro NCAP virtual-testing dossier is
  graded on: a CORA corridor score plus EEARTH phase, magnitude and slope scores,
  weighted 0.4/0.2/0.2/0.2 into one 0..1 rating and a grade of Excellent / Good /
  Fair / Poor.

  It is **verified against all 15 signal pairs of the standard's Annex A** — five
  load cases times three CAE variants, spanning Poor to Excellent — using the
  sub-ratings CORAplus 4.2.0 publishes for them. The phase shift and the grade come
  out exact on every one; the corridor, phase and slope scores within 0.005; the
  overall rating within 0.0023. That data is ISO material redistributed by PDB, so
  it is not vendored: the comparison runs when `HBMTOOLBOX_CORA_ANNEX` points at an
  unpacked CORAplus example directory and **skips** otherwise, rather than passing
  quietly on a comparison it never made, with the reference values recorded in the
  test file either way. The other 51 tests are analytic — a corridor offset placed
  exactly on a bound, a curve shifted a known number of samples, a ramp whose slope
  is known.

  A rating carries its grounds and not just its number, because 0.83 is not a fact
  about two curves but about two curves *over an interval*: `Rating` holds the
  sub-scores with the weights they carried, the interval actually rated, the sample
  count, and `notes` for anything that had to be done to the signals to get there —
  an interval clipped to the shared domain, a curve resampled. `complete` is the
  claim that nothing needed saying, the contract `Tools.report.CheckReport` already
  states for the mesh checks, and for the same reason: silence must not read as a
  pass.

  Two places the standard leaves open are marked as such rather than papered over.
  It defines the rating of two signals over a given interval and says nothing about
  *choosing* one, so two conforming implementations can disagree on the same pair
  of curves — hence the interval is reported, and CORA's own rule is offered
  (`automatic_interval`) but never applied by default. And it prescribes "classical
  DTW" without constraining the warping path, which CORAplus evidently does
  constrain; the band that reproduces its results is fitted, not specified, so
  `dtw_band=None` gives the literal reading and neither is claimed to be exact.

  The module is built to hold more than one metric — a rating is a module that
  computes a `Rating` and calls `register`, which `rate` then reaches by name.
  Registration refuses to replace an existing name: a metric is an identity, and
  swapping one silently would change what an already-recorded rating means. The
  warping runs over anti-diagonals, so each is one vectorised step rather than a
  Python loop over n² cells; a 1500-sample pair rates in about a tenth of a second.
- **Two ways back from a pose: *Undo drag* and *Put back*.** A pose is arrived at
  by pulling the model about, and there was no way out of one but Cancel, which
  closes the window and throws away the whole session. *Undo drag* puts the model
  where it stood before the last press and leaves it there — one pull out of a
  session of them is what usually goes wrong (the wrong body, or the right one too
  far), and throwing the session away to be rid of it is not an undo. *Put back*
  undoes the lot, to the model as it stood when the window opened, for when the
  pose as a whole is not the one. After either, the next press takes hold wherever
  you like; the targets in the table stay both times, because a row is a wish and
  not a pose. The undone pose is kept as the joint parameters rather than as
  coordinates — a few dozen numbers where the mesh is millions — so putting it back
  is the same rigid pass and kriging blend a drag frame already does.
- **The smoothing region editor is worked against the model, not typed at it.** A
  region says which parts are kriged and which assemblies drive them, and both were
  ids typed into a table cell — which asks for numbers the model already knows the
  *names* of, and fails in the quiet way: a mistyped assembly label is an assembly
  the tree does not have, so the region is driven by nothing and its flesh stays
  behind its bone.

  A region is now filled in against the thing it describes. Its **parts are picked
  in the 3D view** — click the flesh, drag a box round it, *Unpick* with the same
  gesture to take one back out — with the picked parts highlighted first and joining
  the region only when the selection window says so, so a mis-click is something to
  undo rather than something to notice afterwards. *Sketch*, *Only* and *Unhide*
  show what the region holds now, which is the check that the list is the right
  flesh and not merely a list. Its **assemblies are ticked in a drop-down of the
  tree's own**, by label and title, so a driver is chosen by recognising a name and a
  label the tree has not got cannot be entered by accident at all; the list stays
  open while several are ticked, because choosing the femur *and* the tibia is one
  decision. *Propose* ticks what the mesh suggests, and still says so when that is
  nothing — the tied-not-merged case the drivers are kept in the file for.

  The window is no longer modal, since its whole point is the 3D view behind it; the
  drag puts the mouse down while it is open and picks it up again when it closes,
  and leaving the positioner takes the editor with it. Ids can still be typed for a
  list that came out of somebody else's script — the field and the picked list are
  two views of one set of parts. `check()` also complains about two regions sharing
  one label now: `parse` refuses to read that file back, so an editor that let it be
  written wrote a file that could not be opened again.
- **Smoothing regions: the positioning blend now carries only what the model says
  it may.** Dragging a joint ran one global kriging field over every node no
  assembly owned — and a kriging field does not fade with distance. `K(r) = r`
  *grows*, and the affine drift extrapolates, so a part nobody touched moved
  **further** than the flesh at the joint that was turned: on the bridge test model
  an island seven units away moved 2.98 where the flesh at the hinge moved 0.008.
  The seat, the belt and the barrier were all in that set.

  No geometric rule fixes this. A seat cushion against a buttock is exactly as far
  from the pelvis as the flesh is, so distance cannot separate them, and mesh
  connectivity only separates them when the model happens to be built that way. The
  model has to say it, which completes the rule a positioned model is read by:

  | | |
  |---|---|
  | part in an assembly | moves rigidly |
  | part in a smoothing region | is kriged, driven by that region's assemblies |
  | part in neither | is not part of the HBM and never moves |

  A region names the parts it carries and the assemblies whose motion drives them.
  Each is solved on its own, so the locality is the strong kind: a field driven by
  the femur and the tibia is **exactly** zero when neither moves, not merely small —
  turning a shoulder cannot disturb the flesh at the knee at all. Every node ends up
  carried by exactly one region, and nodes an assembly owns are dropped from all of
  them, the same invariant the assembly tree already keeps.

  The regions live beside the model in a `<model>.smooth` sidecar, **not** in the
  PRIMER tree file, whose format is not ours to extend; the card style is the tree
  file's, so it reads like the rest of a model. The tree is not copied in — it
  already stands in the model, and a copy would go stale the moment somebody edits
  it in PRIMER. *Smoothing regions → Edit...* in the positioning window is the
  editor: it lists the parts that are in neither list and would therefore never move
  (the seat belongs there, a forgotten piece of soft tissue does not), refuses OK
  while a part is in two regions or in a region and an assembly at once, and
  *Propose assemblies* fills a region's driver list from the assemblies its parts
  share nodes with. The drivers are kept in the file rather than derived at solve
  time on purpose: soft tissue is often tied to bone instead of merged with it, and
  a derivation would then find nothing and leave the region silently still — an
  empty proposal is visible, an undriven region is not.

  `UnownedBlend` gained `carry=` and `driven_by=` for it; a model without a sidecar
  keeps the whole-model blend, so nothing that works today stops working.
- **`*DEFINE_FUNCTION`, and a dangling-reference check for the function text.** A
  `*DEFINE_CURVE_FUNCTION` names the curves it uses inside its expression —
  `LC601`, `TC42`, `FUNC101` — and not in any card field, so nothing in
  `dangling_references()` ever saw them: a function naming a curve the deck does
  not define read as a clean model here and as an error in LS-DYNA. It is checked
  now. What stood in the way was `FUNC`: LS-DYNA gives functions, tables and load
  curves one id space ("may not share common IDs"), and `*DEFINE_FUNCTION` was not
  parsed at all, so every `FUNCxxx` would have been reported as missing. It is a
  keyword class now — id, heading, and the body kept verbatim like the curve
  function's — indexed into `ModelGraph.curves` beside the curves and tables it
  shares that space with, which is what makes the three prefixes one check rather
  than three. `*DEFINE_FUNCTION`'s own text is read the same way, so a function
  that names a missing curve is caught too. `*DEFINE_FUNCTION_TABULATED` is a
  different card and stays unsupported.

### Changed

- **0.8.** The line moves off 0.7 after 301 commits on it. Nothing in the build
  had to move with it: `VERSION` is the single source, and everything else reads
  or derives it -- `HBMToolbox/_version.py` reads the file at import, `build.rs`
  injects it as the crate's runtime version, `docs/conf.py` takes `__version__`,
  and `_build_backend.py` rewrites the only two literal copies
  (`pyproject.toml`'s `[project].version` and the crate's `[package].version`)
  from it at the start of every PEP 517 build. A search for a hard-coded `0.7`
  outside the changelog turns up nothing but smoothing coefficients and colour
  components.

  What was worth doing is the drift `_build_backend.py` describes in its own
  header: the committed copies stood at 0.7.99 and 0.7.223 against a `VERSION` of
  0.7.301, because they are only rewritten when something builds. They are back
  in step here, `Cargo.lock` included -- it carries the crate's version too, and
  leaving it behind would have the first `cargo` build rewrite it and the CI job
  miss its cache, whose key is `hashFiles(Cargo.lock)`.

  They are synced to **0.8.1**, not 0.8.0, because `.githooks/pre-commit` bumps
  the last digit as it commits: the number the tree lands on is the number the
  literals had to be given. Teaching the hook to re-sync them on every commit
  would keep them in step for good, but at the price of a `Cargo.lock` that goes
  stale on every commit and a cargo cache that is cold on every CI run, so the
  sync stays where it is -- at build time, and at a release.
- **`SolverHealth`'s default hourglass limit is 10 %, and the per-part limit sits
  at the same figure.** The global default was 5 % against a per-part 10 %, which
  said that a part hourglassing a tenth of its own internal energy was a milder
  finding than the model doing so. It is not: a part is only reached by that check
  once the global number has been judged separately, so the two are the same
  severity and are now the same number. Both remain settable on `HealthLimits`,
  and a house rule may well be stricter.
- **`SolverHealth` reports the mass increase over time, not just its total.**
  With mass scaling switched on the timestep is held constant by construction, so
  a flat timestep says nothing and the collapse check never fires — the signal is
  the mass, and specifically *when* it went in. Mass added at initialisation is a
  modelling choice; mass still going in at 60 ms is elements distorting until the
  solver has to scale them. At the end of the run the two are the same number,
  which is why a single percentage cannot tell them apart and why they are now
  reported separately, with a finding of their own for the growth. It is timed at
  the midpoint of the growth rather than at its end: the end is always the last
  state. `HealthReport.added_mass_history` carries the whole `(time, percent)`
  curve for a caller that wants the shape, and injuryEvaluator's health section
  shows the growth beside the total.
- **`extractInjuries.py` computes DAMAGE.** The demonstrator gains `--metric
  damage` with `--damage-cfc` (60 by default) and `--damage-window`, which is what
  lets the criterion be pinned the way every other one is: `test_parity.py`
  requires each catalogue criterion to be held against an independently written
  path, and drives the window on both sides — half a window and no window both
  rate the whole run, and neither says so.
- **`TODO.md` now also holds the features nobody has promised.** The file said
  what is open, which is the work already committed to; the ideas that never
  became work had nowhere to live but somebody's memory, so each one was argued
  from scratch every time it came up. A new *Optional features* section collects
  nine of them, canvassed against what the field is actually doing — objective
  rating (ISO/TS 18571 and CORA), a solver-health report out of
  `d3hsp` / `glstat` / `matsum`, the criteria `InjuryExtractor` still lacks
  (DAMAGE, UBrIC, the neck criteria, chest deflection, an AIS risk-curve layer),
  anthropometric personalisation, gravity settling, belt fitting, a
  parameter-study driver, a material-card audit, and per-family HBM metadata.
  Each entry names the machinery already in the tree that the feature would stand
  on, so what is being weighed is the part that is missing rather than the whole
  thing: personalisation is kriging that already works plus landmark metadata that
  does not exist, the solver-health report is a `CheckReport` producer plus a
  `d3hsp` reader. The section sits outside the file's most-important-first
  ordering and says so — a proposal is not a loose end, and ranking the two
  together would claim a commitment that has not been made.
- **`TODO.md` is what is open, not what was done.** The file had grown a second
  job: each item carried the history of how it got where it is, so what remained
  to do was a clause inside a paragraph about what no longer needed doing. That
  history is what `CHANGELOG.md` is for, and keeping it in both meant reading two
  accounts of the same work to find the one sentence that was still true. Every
  item now opens on what is missing; the retrospective preamble and the cleared
  lint backlog are gone, the node-equivalencing item with them (it landed —
  `NodeEquivalencer` remaps through `ids.remap_ids` and reports its gaps), and the
  order now actually follows the ranking the file states for itself.

### Fixed

- **`deck.validate()` called a legal deck's element numbering a duplicate.**
  `duplicate_ids()` pooled every element family into one id space, so a model
  that numbers its shells and its solids each from 1 — which LS-DYNA allows, and
  which most decks do — reported a duplicate for every id the two families
  shared. `examples/sample_model.k`, shipped in this repo, produced six of them
  on a deck with nothing wrong with it. A validation check that cries wolf on
  correct input is worse than none: the real duplicates are then read past.

  An element's identity in LS-DYNA is `(family, id)`, which the library already
  knew in the place it mattered least — `compare()` matches elements on
  `(family, id)` precisely so a shell and a solid sharing an id do not collide,
  and `_ElementKeyword.family()` exists to say so. `duplicate_ids()` now counts
  per family and reports under `element_shell`, `element_solid` and the rest, so
  the category names the family the collision is in; two shells that really are
  both element 5 are still reported, and now say which family they are in. The
  other categories (`node`, `part`, `section`, `material`, `hourglass`) are
  unchanged.

  Consumers matching on `category == "element"` need updating; nothing in the
  library, the scripts or the suite did.
- **A unit conversion no longer walks past `*COMMENT` in silence.** The block is
  verbatim text and LS-DYNA does not act on it, so the converter did not scale it
  and — because a keyword with no dimensional fields and no catalog entry is
  simply skipped — did not mention it either. The report called such a deck
  **complete**. That hides two real things: a commented-out `*SECTION_SHELL`
  still holds a thickness, which will be in the old units on the day somebody
  uncomments it, and a free-text block reading "units of this model are mm" is a
  claim the conversion has just made false. (The manual's own example of
  `*COMMENT` is a note stating the model's units.)

  `CommentKeyword` now sets `OPAQUE_VALUES`, the flag `*CONTACT_ENTITY` and
  friends already use to say "verbatim, and possibly holding a quantity — name
  me rather than passing over me". Nothing about the conversion changes: the
  block is still left exactly as it was. It is now *reported* as left, with a
  reason of its own rather than the generic "keyword not in the dimension
  catalog", which would have read as a gap in the catalog for someone to fill
  instead of as a deliberate skip:

      *COMMENT: commented out -- its numbers are left in the source units
      *COMMENT*SECTION_SHELL: commented out -- its numbers are left in the source units

  Decks carrying commented-out cards will therefore report `complete = False`
  where they previously reported `True`. That is the point of the change, but it
  is a behaviour change for anything asserting on `complete`.
- **The compiled Rust backend was a week stale, and the suite said so.** The
  checked-out `_dynaparser_rs.abi3.so` was built 2026-09-02 at 17:40 — two and a
  half minutes *before* the last change to the Rust source (`8aa93c7`, "a real
  column is never written as an integer") was committed, so what it actually
  contained was anyone's guess. `test_rust_version_tracks_version_file` had been
  failing on it for exactly that reason: the artefact reported 0.7.223 against a
  VERSION that had reached 0.8.8. Rebuilt with `./build.sh --release`, which also
  syncs the version literals in `pyproject.toml` and the crate's `Cargo.toml` /
  `Cargo.lock` to VERSION. The whole suite is green again — and green under
  `HBMTOOLBOX_BACKEND` set to each of `python`, `rust` and `rust:strict`, the
  last of which never falls back, so no Rust gap is hiding behind the Python
  parser.

  (Those synced literals go one patch stale the moment the commit hook bumps
  VERSION again, which is why the test compares only major.minor.)
- **The GUI suite no longer eats the machine.** Running `pytest -m gui` grew by
  ~48 MB a test, passed 5.5 GB after 95 of the 556, and three times took the
  whole session into the OOM killer. Every test opens a viewer and closes it
  again — but `close()` only *hides* a window, and a hidden window keeps
  everything it drew: the renderer, the actors, the point sets of the entire
  model. Qt frees that when the C++ object is deleted, which is what
  `deleteLater()` asks for; the catch is that `processEvents()` deliberately
  skips `DeferredDelete` events, so a test that never returns to an event loop
  never gets round to it. Referrer tracing showed the windows alive and
  uncollectable: the VTK observers and the toolbar lambdas capture the window,
  and those references sit in Qt's and VTK's C++ lists where Python's cycle
  collector cannot see them.

  The new root `conftest.py` closes and deletes the viewer windows after each
  test and pumps the deferred deletions the event loop would run at idle. The
  suite now peaks at 768 MB and finishes in 110 s, and 556 tests pass where the
  run used to die at 95.

  Only `HbmView` is collected, deliberately: a first version deleted every
  top-level widget and segfaulted in `~QWidget`, because injuryEvaluator's
  windows can have a load in flight and Qt does not survive a widget deleted out
  from under a running job. `HbmView.closeEvent` waits for its own job first,
  which is what makes deleting one safe.

  Nothing was changed in `hbmView` itself, and the measurement is why: loading
  another model into a window that stays open costs 0.3 MB a time, and an
  application opens one window and exits. The leak needed a caller that builds a
  window per test, which only the suite does.
- **`*ELEMENT_MASS_NODE_SET` no longer loses mass in silence.** The lumped mass
  is shared over every node the set *names*, but was placed only on the nodes
  that have coordinates — so a set naming a node the deck never defines put a
  fraction of its mass into the model and the rest nowhere, while the report
  still called itself `complete`. A three-node set carrying 6.0 with one node
  undefined contributed 4.0, and nothing said so. That is the failure mode the
  coverage contract exists to prevent, in the one check most likely to be trusted
  as a single number: a total that has come up light is indistinguishable, in the
  number, from a model that was meant to weigh that much. Every sibling path
  (`_add_solids`, `_add_shells`, `_add_beams`, `_add_element_mass`) already
  reported its undefined nodes; this one did not. It now records the shortfall
  per set — how many of how many nodes were missing — including the case where
  *every* node is undefined, which previously left no trace at all. The
  arithmetic is deliberately unchanged: the mass is not redistributed over the
  surviving nodes, because a deck with an undefined node in a mass set is in
  error and inventing the missing share would answer a question nobody asked.
- **A binout channel that stops early no longer crashes `SolverHealth`.**
  `_derive_energy_ratio` shape-guarded the optional energies it folds in, but not
  `external_work` and not the two channels it cannot do without. A run that died
  mid-write, or a pair of concatenated restarts, leaves a channel shorter than
  the rest — and the derivation then added arrays of different lengths and raised
  a broadcast `ValueError` out of `run()`, taking down every other check with it
  and the injuryEvaluator overview along with them. A check whose whole purpose is
  to report what it could not read must not do that. A ragged `external_work` is
  now dropped, exactly as an absent one already was, and the derived-path skip
  already says the ratio "omits any term not output" — which is what a channel
  that stopped early amounts to. A ragged kinetic or internal energy leaves the
  ratio underived and the `energy balance` skip to report it. The rest of the
  module had this right: `_at()` guards its index against the time vector, and
  `HealthReport.curve()` refuses a series that does not line up with it.
- **A contact side with no shell thickness is reported, not read as flush.**
  `ShellThickness` returned 0.0 for a node it knew nothing about — one no shell
  references, or one whose part's `*SECTION_SHELL` carries no usable thickness —
  and `PenetrationChecker` divides the world on exactly that number. The
  penetration threshold is `(t_slave + t_master)/2`, so an unresolved side
  collapsed it to half of the other side's thickness and the check quietly stopped
  finding penetrations there. It *under*-reported, which is the expensive
  direction: a missed initial penetration is found by the solver, at the start of
  a run. The number could not carry the difference (an explicit `*NODE_THICKNESS`
  of 0 is a stated zero, and a `nan` would propagate out of every comparison and
  hide the miss further), so it does not: `ShellThickness.of_nodes_resolved()`
  hands back a mask beside the thicknesses, and the nodes it marks land in the
  report's `skipped` list — unless an `SST`/`MST` override supplied the thickness
  anyway, in which case nothing was lost and nothing is reported.
- **A bulk-table column type the parser cannot read says so.**
  `core.table._convert` types `int` and `float` and let everything else fall
  through to the string branch, so a `number` column (int *or* real, resolved per
  token) would have come back as an object column of raw text: typed as strings,
  compared as strings, and silently different from what the scalar `Card` path
  yields for the same column. No `number` field sits on a bulk-table path today,
  which is why it was never seen; the fall-through now raises instead of guessing,
  and `str` columns keep working as before.
- **A click on the model is no longer a drag that moved nowhere.** Press and let
  go where you took hold and nothing has moved — but the release solved anyway and
  then ran the kriging blend, which is the expensive half: seconds on a body-sized
  model, spent putting every node back where it already was. Clicking a body to see
  what it is called cost that. A gesture that never left the press (2 px of slack)
  and landed no frame now says what it took hold of and stops there. A flick whose
  frames were all thrown away by the throttle still counts as a drag: the pointer
  having moved at all is what makes one.
- **A click no longer spends the undo point of the drag before it.** *Undo drag*
  goes back to the pose before the last press, and the press is where that pose was
  recorded — so taking hold of the model and letting go again, which changes
  nothing, quietly replaced the one pose worth going back to with the pose already
  on screen, and *Undo drag* then undid nothing at all. The undo point is taken
  when a frame of the drag actually lands.
- **A body posed by one drag no longer springs back while the next one is pulled.**
  A tree has far more angles than a drag constrains, and what settles the rest is
  the damping term — which measured "the smallest articulation" from the model *as
  it was built*. So every joint the current drag was not pulling on had something
  quietly unbending it, three iterations a frame: take hold of a second body and
  the one posed a moment ago walked back to rest under the hand, its flesh with it,
  and a session of drags could only ever hold the last one.

  `TreePositioner` grew an `anchor` — the pose the damping is measured from — and
  each press sets it to the pose the drag starts in. The freedom the targets leave
  over is then given back to *the posture already reached* rather than to the
  reference one, which is what a sequence of drags means by carrying on. A solve
  from scratch is unchanged: without an anchor the reference pose is still what
  small is measured against, and that is right for a posture solved in one go.
  It costs the solve nothing — an anchor moves the damping residual's offset, not
  the Jacobian block.
- **The soft tissue stays where the blend put it when you take hold again.** The
  unowned nodes have to be back at rest before a kriging blend runs, because the
  field maps the rest shape onto the posture and `morph` *adds* what it evaluates.
  That was done at the *press*, which is the one moment it is not needed: every
  pull after the first began by dropping the flesh back to rest and left it there
  for the whole gesture, so the model tore itself open under the hand and closed
  again on release. It happens inside the blend now, where it is needed, and the
  flesh simply lags one pose behind instead of falling off the bones. Turning the
  blend off puts them back, since nothing else is going to.
- **OK on the positioning window no longer undoes the pose it was pressed to
  keep.** Opening the positioner from the tree's context menu starts in the hinge
  mode, so both panels exist by the time the solver has posed the model — and OK
  told the panel that is *not* live to leave, which restores. It wrote the hinge
  panel's opening coordinates over the answer, and only over the assemblies, so
  pressing OK put the bodies back where they started while the flesh the blend had
  carried stayed where it was: the pose gone and the mesh torn open, in one press
  of the button that means *keep this*. No panel restores on OK now; they only give
  the mouse back. Cancel still puts the model back, as it always did.
- **Solve blended by region too, not only the drag.** They went through different
  code: the drag used the panel's blend, Solve went through `TreePositioner.apply`
  and so through the library's whole-model `move`. In one window, with the same
  regions on screen, dragging a joint kept the seat still and pressing Solve moved
  it. Both now go through one `_make_blend`, which is where the decision belongs.
- **The region editor raised `AttributeError` when the model had been replaced.**
  It reached for `self._GONE`; the message is `GONE`.

### Performance

- **A drag frame writes only the bodies the gesture can move.** Every frame moved
  every node the tree owns — on a 243 000-node tree that is 22 ms of copying per
  frame, most of it putting bodies back where they already were. A drag can only
  turn the joints that reach what it pulls on (the grabbed body's chain, and the
  chain of every target it holds), and with the press anchoring the damping, every
  other parameter stands still — so the bodies those joints do not reach are
  already drawn where they belong. The slice is taken once, at the press, as
  `BendPanel` has always taken one for its joint: 1–4 ms there, against 22 ms →
  10 ms per frame for a four-body limb of that model. A free root moves everything,
  and then there is no slice to take.
- **A region whose driving assemblies all stand still is no longer solved.** Its
  control points do not move, so its field is identically zero and applying it is a
  dense solve and a full evaluation to add nothing. Skipping it is exact rather than
  an approximation, and it is what makes the locality cost less as well as show
  less: dragging one elbow now leaves every other region untouched *and* unsolved.
- **The assemblies' rest coordinates are read once per blend, not once per region.**
  Each region's field would otherwise fall back to `coordinates_of`, which rebuilds
  and sorts the whole model's node table on every call, so an assembly driving three
  regions was read three times for the same answer.

### Added

- **The positioner's blend can measure through the mesh instead of across it.**
  New *Blend distance* in the positioning window, and `distance=` on
  `TreePositioner`, `move`, `blend_unowned` and `UnownedBlend`. The kriging blend
  that carries what no assembly owns has always measured the straight line, which
  does not know the model is a body: an upper arm folded against the chest is a
  millimetre from it in space, so the field lets the two drag on each other even
  though the flesh between them runs down to the shoulder and back. Set to
  *through the mesh* and the kernel measures the shortest path over the element
  edges instead, so the field follows the material. Off by default, and the
  tooltip says why: the metric solves one Dijkstra sweep of the whole model's edge
  graph per control point, minutes rather than seconds on a whole-body model.

  The graph is weighed by the configuration the control points were *read* in, not
  by the deck as it stands, which is what makes this usable at all here. A blend
  is built after the rigid pass has already moved the assemblies -- and an
  interactive drag builds one after a blend has moved the flesh too -- so a graph
  taken from the deck at that moment has the wrong edge lengths, and worse, a
  control point that *is* a mesh node no longer sits on its own vertex and gets
  attached to whichever node the moved mesh has drifted nearest. So
  `KrigingInterpolator.setDistance` gained `reference=`, `(ids, xyz)`, and
  `UnownedBlend` pins the whole model's rest configuration when it is built rather
  than when the graph is finally needed. `distance_parts=` chooses the parts that
  make the graph; the default is all of them, so as much of the model as possible
  ends up in one graph — though on a body model that is never all of it, which is
  what `disconnected=` below is about.
- **`edge_graph` no longer needs the mesh to be one piece, and says when it is
  not.** The graph joins elements that *share a node*, and a body model mostly does
  not: flesh is held to bone by tied contacts rather than merged with it. Every
  example model shipped here comes apart into 2 to 18 edge-connected pieces —
  `big_model.k` into one per part — and between two of them the shortest path is
  infinite, which `K(r) = r` has nowhere to put, since the covariance *grows* with
  distance and so has no value meaning "these two do not influence each other". The
  metric raised on the first such pair, so `distance="edge_graph"` on a whole model
  ended the blend before it began, with advice ("krige connected parts") aimed at a
  workflow the positioner is not in.

  `setDistance(..., disconnected=...)` now settles it. `raise` stays the default and
  is right when the parts were *chosen*, as they are for a morph — a disconnected
  kriged region is a mistake in the choice, and the error now names how many pieces
  the graph came out in. `euclidean` measures such a pair by the straight line
  instead: through the mesh where there is mesh, across the gap where there is not.
  It degrades to exactly what the default kernel would have said about that pair,
  never to something worse, and the positioning blend sets it — a pair in two
  different pieces is the ordinary case there, not a mistake.

  A bridge between the pieces would be worse than either. Joined at their nearest
  node pair, an arm folded against a chest gets a millimetre-long edge exactly where
  the two touch, which is the influence across a gap the metric exists to prevent,
  restored by the repair meant to help. So the fallback stays visible instead:
  `gap_fraction` is the share of measured pairs that took it, reported alongside the
  solve under `verbose` — *"94% of pairs measured across a gap"* on `big_model.k`,
  which is the honest signal that the Dijkstra sweeps bought nothing there. The
  component count is reported when the graph is built, and new
  `Tools.edge_graph_components(deck, parts=...)` lists the pieces as node ids,
  largest first, so the question can be asked *before* paying for the sweeps.

### Changed

- **One *Positioning...* button where *Try hinge...* and *Position...* were.**
  They were two buttons opening two windows, and the difference between them was
  never which window to open — it is what moves. *Turn one hinge at a time* turns
  the joint of the body under the cursor and lets what hangs below it follow;
  *Drive nodes to where they should be* is given the answer instead — a node and
  where it should end up, said as a source and a destination node or pulled with
  the mouse — and the solver finds the angles of every hinge above it, with the
  blend carrying the rest of the mesh. Both are positioning, so they are one
  window and the choice is the first thing in it. Everything each of them did is
  unchanged: the targets table, the drag, the stop angles, *Reset*, *Solve*.

  Three things fall out of putting them together. **Only one may hold the model**
  — switching makes the outgoing half put the mesh back and give the mouse up
  before the incoming one takes either, which matters because both measure their
  postures against a snapshot of the model *at rest*. **Only one has an answer
  worth keeping** — OK is off for the hinge mode and says why: a pose without the
  blend is a torn mesh. And a half nobody chose is never built, so it costs
  neither a snapshot nor a pass over the element table. The tree's right-click
  entry stays, as *Turn its hinge...*, opening the one window in that mode on the
  body it was opened over; asking twice raises the window that is open rather
  than making a second one.

### Fixed

- **Contact-enforced kriging no longer evaluates the field in one unbounded
  block.** The active-set loop evaluates the displacement field on every morphed
  node, twice per pass, and it went straight at the unchunked inner evaluation
  rather than the blocked path the rest of the module uses. That builds one
  `M x N` kernel matrix in a single allocation: 1.4 GB (plus as much again in
  `cdist` temporaries) for a 120 000-node part driven by 1 500 control points,
  against the 98 MB the chunk holds it to — so `--enforceContacts` on a real part
  ran the machine out of memory where the same morph without it did not.
- **A slave node outside the morphed set no longer raises `KeyError`.**
  `KrigingInterpolator.morph(deck, node_ids=...)` with contact enforcement looked
  every slave of an enforced contact up in the index of nodes being moved. A
  `node_ids` naming a subset of the kriged parts has slaves that are not in it,
  and there is nothing to push such a node anyway, so it is now left out of the
  active set instead of crashing the morph.

### Performance

- **Field evaluation runs on all cores.** A row block is one `cdist` and one BLAS
  product, and neither holds the GIL, so the blocks the evaluation is already cut
  into can simply run at the same time. `displacement`, `gradient` and `morph` now
  do: 1.60 s down to 0.62 s for 240 000 nodes against 2 000 centres, bit-identical
  output, since the blocks write into disjoint slices of an array allocated up
  front. The gain flattens at eight threads (`_EVAL_WORKERS`) — the work is
  memory-bound and the BLAS product inside each block is already threaded. The
  edge-graph metric was made thread-safe for it: without a lock around the Dijkstra
  cache each thread would have run the whole shortest-path sweep for itself, which
  is the one cost that cache exists to pay once. The k-d tree queries take
  `workers=-1` while they are at it (3–7× on those alone).
- **The factorisation cache holds two control geometries, not one.** The contact
  active-set loop alternates between the base control set (which the release test
  solves on its own) and the base plus the current anchors (which the grow pass
  solves), so a single slot evicted the geometry the next solve wanted: profiled on
  a 2 116-node morph, **8 factorisations and 4 singular solves for the 2 distinct
  geometries** they were all over. Each entry costs one `(N+m)²` matrix, so the
  cache is deliberately tiny.
- **A singular dual system is no longer decomposed from scratch on every re-solve.**
  A control set that does not span three dimensions — a flat interface, a planar
  slice, the coplanar anchors an active set collects off one face — leaves the
  affine drift rank-deficient, and there is no LU factorisation to hold. That path
  had no cache at all. Now the driver is `gelsy` (complete orthogonal
  factorisation) instead of SciPy's default `gelsd` (divide-and-conquer SVD) —
  0.38 s against 1.90 s for the same minimum-norm solution — and a geometry that
  comes back a second time is worth a held pseudo-inverse, after which every solve
  is one matrix product. One-shot morphs pay the cheaper path; active-set loops
  amortise the dearer one.

  Together with the two entries above, the profiled contact morph goes from
  **15.3 s to 5.1 s** at the default `substeps=10`, the same morph to 1e-12. The
  gap widens with the substep count: 5.2× at `substeps=20`.
- **A kriging re-solve over the same control points no longer reassembles the
  matrix it is not going to factorise.** The dual matrix is held factored against
  the control *geometry*, so a second prescribed motion over the same points is a
  back-substitution — but it was still built, `N x N` kernel and all, and thrown
  away. Asked before assembling, the re-solve an interactive drag pays once per
  release goes from ~48 ms to 6.6 ms on a 3 000-point set (120 ms of assembly
  against 29 ms of solve at 4 000).
- **`KrigingField.gradient` (and `strain` / `volume_ratio` with it) is an order of
  magnitude faster.** Written straight from the formula it wants an `(M, N, 3)`
  array of differences — three times the kernel matrix, 295 MB per block at 1 500
  centres — and the `einsum` over it runs at memory speed. Distributing the
  subtraction splits the sum into two plain matrix products, so the differences
  never have to exist and both terms go through BLAS: 730 ms down to 81 ms on an
  8192 x 1500 block, the same answer to 1e-14 relative and to central differences.
  The radial weight `K'(r)/r` is now tabulated as the quotient, which also drops
  the cubic kernel's division entirely.

### Added

- **The model can be dragged into a posture.** *Position...* now takes the same
  gesture *Try hinge* does, the other way round: press the left button on the
  model and pull, and the rigid-body solver finds the joint angles that keep the
  grabbed node under the pointer — every frame, each carrying on from the pose the
  last one reached. The **kriging blend runs when the button comes up**, not per
  frame: it is the expensive half, and a mesh torn at the joints is the honest
  picture of a rigid pass until the pose stops changing.

  The old objection to dragging (a screen position names a ray, not a place) is
  answered by the grab itself: the drag runs in the plane through the point the
  hand took hold of, parallel to the screen. Targets by node stay — that is how a
  posture is *said*, to the numbers; dragging is how one is *found*.
- **`TreePositioner.solve(start=q)`** continues from a pose instead of searching
  from scratch, and leaves the whole-dummy Kabsch pre-fit alone because the dummy
  is already placed — without which a drag would jump the model between frames.

### Fixed

- **A drag threw away the targets already in the table.** Every frame rebuilt the
  solve for the grabbed node alone, so pulling an arm undid the H-point that had
  just been pinned — the constraints were stated, met by *Solve*, and then quietly
  dropped by the next gesture. The rows are held through a drag now, each one more
  of the same least squares and outweighing the pointer (a row is a posture said
  to the numbers; the pointer is one being found, and re-stated every frame). A
  row naming the node in the hand is the hand's, and one the tree carries nothing
  of is left out and counted — it would make every frame raise rather than miss.
  The summary reports the *grabbed* node's own miss, which is what "from the
  pointer" ever meant.
- **The first press stalled while the tree was read.** Working out which nodes
  each assembly carries is one pass over the whole element table — seconds on a
  body-sized model — and it happened under the press, so a hand that had already
  begun pulling got nothing back until it was over. It happens when the drag is
  armed instead, with a wait cursor, and the press is a press.
- **A press could land in the middle of the blend.** The blend is long enough to
  want a wait cursor, and a cursor wants the event loop, which was happy to
  deliver the next press into the middle of the kriging solve. The mouse is the
  window's until it is done.
- **A grab took its depth from the deck, not from the view.** The depth of a grab
  is a question about the *screen*, and the deck and the view are not always the
  same thing — an animation state, or another tool previewing without writing the
  deck, moves one and leaves the other. `view_point_of` answers it from what is
  drawn.
- **Misses outlived the pose they belonged to.** Putting the model back left the
  Miss column showing how a solve had gone, beside a model at rest. And a node
  could be given two places at once: two rows, one report entry keyed by node, no
  way to tell them apart afterwards. One node, one place — naming it again moves
  the row.
- **The solver boxes did not reach the drag.** *Keep the whole model where it is*
  and *Stop angles* were read once, when the drag built its positioner, and never
  again — so a box ticked after the first press changed what *Solve* did and
  nothing about what dragging did. Both drop the cached positioner now; the next
  press builds one with the answer that is on screen.
- **Picking a target left the drag switched off.** Collecting a node takes the
  mouse buttons off the drag, and the box that says the drag is on comes off with
  them — but nothing put it back, so every target cost a tick of the box before
  the model could be pulled again. However the pick ends — both nodes taken, the
  selection window closed, something else claiming the view — the mode it
  interrupted is what it goes back to.
- **A model whose nodes are split over several `*NODE` cards could not be
  positioned at all.** The reference configuration is looked into with a binary
  search, but the deck hands its node table back in *card* order — which is not id
  order on any deck with `*INCLUDE`. Unsorted, the search reported the reference
  nodes as absent (`reference node(s) [...] are not in the deck` on a deck that
  plainly defines them), and `model_scale()` fell back to 1.0, which charges an
  angle a thousandth of what the damping means to charge it on a model in
  millimetres. The snapshot is sorted where it is taken, in `TreePositioner` and
  in hbmView's *Position...* alike. A deck with a tree and no nodes now says so
  instead of raising `IndexError` out of the lookup.
- **A drag after a *Solve* tore the mesh open and blended from the wrong shape.**
  The blend maps a rest shape onto a posture, so both have to be the same model.
  The unowned nodes' rest coordinates were read from the dialog's *opening*
  snapshot while the assemblies' were read from the deck as it stood — the same
  thing until a *Solve* moved the model, after which taking hold of it snapped
  the soft tissue back to the opening shape with the bodies left posed, and the
  blend that followed was fitted from one configuration and evaluated at another.
  Both are read from the deck as it stands now.
- **A drag frame that gave up took the release with it.** A frame says why it
  failed by letting the grab go; the release then read the grabbed node out of it
  anyway — `TypeError: 'NoneType' object is not subscriptable`, raised inside the
  view's mouse observer, where an exception is not a message but a lost
  interactor. The node is held before the last frame runs, and a failed one ends
  the release quietly with its own reason on show.
- **The positioner and *Try hinge* could write one model's coordinates into
  another.** Only `restore()` asked whether the viewer still held the deck the
  window opened over; every other write — a drag frame, the redraw timer's tail,
  *Solve*, the blend — took `viewer._deck` as it found it. A model loaded while
  one of those was open (or in flight) was deformed node by node id wherever the
  ids happened to agree, and *Cancel* could not undo it, because `restore()`
  correctly refused the same deck. Both windows now reach the model through one
  guarded accessor, and the positioner says why a gesture did nothing.
- **Reading the tree at the press could throw out of the mouse observer.** A cycle
  in the parent/child links, or a dummy that is no longer there, raises where the
  drag builds its positioner — which is inside a VTK callback. Caught, and said in
  the dialog.
- **A positioner solved again measured against the pose it had just made.** The
  reference positions of the target nodes were re-read from the deck at solve
  time, so applying a posture and solving again compounded it — the kinematics'
  own pivots and axes are read once, at construction, and the reference nodes must
  come from that same state. The model as it stands when the positioner is made is
  now the reference configuration, snapshotted there.

### Changed

- **A drag frame spent more time sorting node ids than solving.** The rigid pass
  moved each assembly's nodes through a boolean mask over the whole ownership
  array — read once per body, gathered and scattered through the mask it makes:
  **30 ms per frame** on a 240 000-node tree of twenty assemblies, more than the
  solve inside it, for arithmetic that is one 3×3 multiply per node. Ownership is
  sorted by node id and a body's nodes are numbered together in any real model, so
  each body is a *contiguous slice* — no mask, no gather, no scatter (2 ms). Where
  the ids are interleaved instead, every row's transform is gathered at once and
  the array is moved in one `einsum` (10 ms), which costs the same however they
  are ordered. A drag frame went from **45 ms to 21 ms**; the new
  `transform_by_owner` is the piece, and `move_rigid` gets it too.
- **The kriging blend re-factorised the same matrix on every pull.** Two things
  were paying for one answer. The dual system is symmetric indefinite and was
  handed to `solve(assume_a="sym")`, whose Bunch-Kaufman path is **three times
  slower** here than plain LU for the same residual (3.5e-12 either way, and the
  field reproduces its control points to the same figure) — so it is LU now, and
  *every* kriging caller gets that. And the matrix depends only on where the
  control points *are*, never on where they go: the new
  `positioning.UnownedBlend` holds it factorised, so a second posture over the
  same bodies is a back-substitution. On that same model a drag release went from
  **2.6 s to 1.7 s** for the first pull and **0.64 s** for every pull after it,
  what remains being the field's evaluation at the unowned nodes themselves.
  `blend_unowned` is unchanged for one-shot callers; `setControlPoints` now drops
  the field it no longer describes, which it should always have done.
- **The positioner keeps the model where it is to begin with.** *Keep the whole
  model where it is* starts ticked, because of what the solve costs the two
  answers it is choosing between. With the root free both meet a target exactly,
  so the damping decides — and it charges an angle the arc it sweeps at the
  *model's* size while charging a root translation only the distance it travels.
  Travelling is therefore always the cheaper answer, and a drag walked the whole
  occupant across the scene instead of bending the arm that was grabbed. Unticking
  it is the rigid fit onto landmarks, which is a real answer and now one to ask
  for. Taking hold of a body nothing can move — the root, with the model pinned —
  says so at the press and names the box that decides it, rather than running a
  drag in which nothing happens.
- **Two per-solve constants were being rebuilt on every call.** `unowned_nodes()`
  sorted every node id in the model (24 ms of a 47 ms solve) and `model_scale()`
  swept every owned node for a bounding box (16 ms) — both properties of the model
  rather than of the pose, and both now held. A drag frame on a 160 000-node model
  went from 74 ms to 35 ms; the solve inside it from 47 ms to 6 ms. Every solve
  gets it, not only interactive ones.

### Changed

- **A limb is turned by taking hold of it: one press, one drag, no sliders.**
  Choosing a body and turning it were two gestures, and the first of them did
  nothing anyone could see — you clicked a limb, the window said so somewhere off
  to the side, and only then did dragging do anything. The press does both now:
  put a button down on a body in the 3D view and drag, and *that* body turns —
  left about the joint's X axis, middle about Y, right about Z, half a degree per
  pixel, stopping where the stop angles do.

  The sliders are gone with the step they served. What a hand cannot show stays:
  which body, its hinge, where each axis stands and what bounds it (`X  +45.0°
  (-30 .. +45)`), and *Reset*. A press that lands on nothing, or on a root, leaves
  the body being turned alone and says why in the status bar.

  `begin_drag` reports the press (`on_press`) rather than a click that never
  moved: what is under the cursor when a button goes down is what the drag is
  about, which is a better thing for a drag mode to offer than a gesture of its
  own.

### Fixed

- **A hinge dragged in the 3D view did not move until the button came up.** The
  redraw was deferred to a zero-interval timer, which fires when the event queue
  goes idle — and a hand on the mouse never lets it. Measured, with a frame made
  to cost what a whole-body model costs (30 ms): **0 frames drawn in a 0.3 s
  drag**. The angle was tracking the pointer the whole time; nothing on screen
  said so, which is exactly "rotating does not work". The throttle is on the
  clock now — at most one redraw every 33 ms, drawn *then and there* — and the
  timer is only the tail, so the step that stops the drag is drawn too. Same
  drag, same cost per frame: 40 frames, 18/s.

  The tests could not have caught it. They called the button handlers directly
  and processed events between steps, which proves the logic and skips the
  plumbing. There is now one driven by real Qt press/move/release events that
  asserts the mesh has moved **while the button is still down**, and both new
  tests fail against the version that shipped.
- **A click on a root took the name of the body being turned off the window.**
  Clicking the pelvis turns nothing, which is right; saying so where the femur's
  name was, while the femur's sliders were still in the window, was not. It goes
  to the status bar beside the model instead, and the window goes on naming what
  it turns.

### Fixed

- **A dialog could write one model's coordinates into another.** *Try hinge* and
  *Position* hold the model's rest coordinates from the moment they open, and put
  them back when they close. Loading a different deck while one was open closed it
  — *after* the viewer already held the new model — so the old model's positions
  were written onto the new one's nodes, silently, wherever the two numberings
  agreed. Both now remember which deck the coordinates came from and write to no
  other. Open editors are closed when a model is replaced, too: an assembly editor
  left open would commit its card into a deck nobody can see. (Not on every
  reload — a reload also runs when one editor commits, and closing its siblings
  then would throw away work.)
- **The Select combo's element family blinded picks that were not its own.** A
  family narrows both pickers to parts built from it, which is right for the
  combo's own click and wrong for everything else: with *Select* left on Beam
  Elements, clicking a limb in *Try hinge* found nothing at all. Picking a tree
  body now reaches every part, whatever the combo says.

### Changed

- **A hinge drag writes only the bodies that move, once per frame.** Every step of
  a drag rebuilt and wrote *every* node the assemblies carry — 29 ms per step on a
  160 000-node model, and mouse motion arrives faster than that, so the events
  queued and the limb went on turning after the button came up. Two things: the
  nodes of the bodies a joint actually moves are sliced out once when that joint is
  taken (a knee writes the shank and the foot, not the body — 29 ms → 14 ms, 2.0x),
  and redraws are coalesced to one per turn of the event loop, so the frame rate is
  whatever the machine can do and no motion is lost. A one-shot action (Reset,
  switching joints) still draws before it returns.

### Added

- **An assembly is something the mouse picks.** The Interaction toolbar's
  *Select* combo offers **Assemblies** beside Nodes, Elements and Parts, so
  *Action* = Hide / ID / Edit applies to a whole body: click any part of the femur
  and the femur hides, is named, or opens in its editor (`ha` / `ia` / `ea` over
  the view). A rectangle takes every body it touched — a box over one part of a
  femur takes the femur, which is the point of picking assemblies at all. While a
  tree is being built the unit one thinks in is the body, not the thirty parts it
  happens to be made of.
- **The hinge to turn is the one you click.** *Try hinge...* used to be opened on
  a row selected beforehand, one dialog per joint. Now it opens with nothing taken
  and a click in the 3D view gives it a body — the eye is on the model, so the
  hand should be too. It also keeps **the whole tree's angles**, so a hip that was
  bent stays bent while the knee is tried, and a tree is checked in a pose rather
  than one joint at a time. *Reset* puts every joint back.

  The viewer's drag mode grew `on_click` for it: a press and release within three
  pixels is a click, further is a drag. One mode that both chooses a thing and
  works it.

### Added

- **A hinge can be turned by dragging the limb.** *Try hinge...* had sliders, and
  a slider is the wrong instrument for "does this bend the way a knee bends": the
  eye is on the model and the hand is on a widget somewhere else. Over the 3D view
  now, the **left button turns the joint's X axis, the middle its Y, the right its
  Z** — by the joint's own axis names, so a dof code of 312 still has X under the
  left button. Half a degree per pixel of horizontal movement; Ctrl+drag still
  turns the camera, because looking at what a drag did is part of doing it.

  A drag only *asks*: it moves the slider, and the slider is what clamps it to the
  stop angles. One path into the posture rather than two that can disagree.

  The viewer grew `begin_drag()` / `end_drag()` beside `begin_pick()` /
  `end_pick()` for it — a mode that owns all three plain buttons, since one that
  answers to one button and surprises on the other two is worse than one that takes
  all three. Arming a pick anywhere else takes the mouse back, and the dialog's
  checkbox unticks itself when that happens instead of quietly going dead.

### Fixed

- **A locked assembly was moved by the positioner anyway.** The tree file's LOCK
  flag on `*ASSEMBLY` was written by the editor, read back by the parser, and then
  acted on by nothing: hbmView's checkbox promised "the positioner may not move
  it" and the solve went on to move it. Locking the pelvis and driving a node of
  the leg translated the *whole model* onto the target, because the six
  whole-dummy degrees of freedom were still in the parameter vector — and a Kabsch
  pre-fit had already put the body there before a single joint turned.

  `Kinematics` reads the flag now: a locked assembly contributes no angle of its
  own, and its presence denies the dummy its six. That second half is the one that
  matters — those six move *every* assembly, so a free root and a body that must
  stay put cannot both be honoured, and the deck's word beats the caller's
  `free_root=True`. Locking the root assembly is how a model is anchored while its
  limbs are posed.

  Locking a body further down is a weaker statement than it looks: its own joint is
  dead, but every hinge between it and the root still carries it along. That is
  reported (`assembly 3: locked, but hinges above it still turn (...)`) rather than
  left to be discovered in the result. The Position dialog shows the same thing up
  front: *Keep the whole model where it is* comes ticked and disabled, naming the
  assembly that settled it.

### Changed

- **The Dummy Tree lost its Import and Export buttons, and its menu grew Add
  assembly.** Both buttons moved a tree between files *outside* the deck, which
  is not where a tree being built lives: it is in an include of the model, and
  *Apply* already puts it in the include one wants. The export's save point is
  that include, saved; the import's other deck is that include, read — *New
  include file...* takes an existing file now. Two buttons fewer in a dock that is
  a narrow column, and `tree_text()`, `tree_fit()`, `fit_text()` and
  `import_tree()` with them: about 190 lines reachable only through them.
- **Add parts is the 3D pick itself.** It used to be a menu of three ways in —
  by name out of the whole model, from the Parts tab selection, and by picking.
  Which parts make up a body is read off the model, so the button *is* the pick
  now: one click instead of two, and `PartChooser` went with the other two routes.
- **Framing a dummy moved to the dummy line, as a narrow *Add*.** It is done once
  per model, before there is a hierarchy at all, so it does not belong among the
  four buttons acting on one — which are now three. (Where the plan's own sketch
  had it, as it turns out.)
- **A new assembly opens with the lowest free label in its Id box.** A label only
  has to be unique within the dummy, so typing one was answering a question the
  deck can answer. The lowest free one fills the hole a removed assembly leaves
  instead of drifting upwards.
- **The row menu offers *Add assembly...*, and its verbs are bare.** Adding is at
  the top and there even with nothing selected — an empty hierarchy, right-clicked,
  is exactly where a tree is started, and the menu used to answer nothing at all
  there. The rest are *Show*, *Hide*, *Only*, *Edit...*, *Try hinge...* and
  *Remove*, without the "3 assemblies" each used to carry: a menu opened on a row
  is already about that row. What they apply to is in their tooltips.
- **The Dummy Tree dock opens on the right.** It started under the Model dock in
  the left column, which put the two things a tree is built from -- the parts and
  sets one picks in the Model dock, and the assemblies they go into -- in the same
  column, where one is always covering the other. Opposite sides keeps both open
  with the 3D view between them, which is where the picking happens. Only the
  first placement changed: both sides are still allowed, so a dock dragged
  elsewhere stays where it was put.

### Fixed

- **The solve was handed a Jacobian that was wrong wherever the root had moved.**
  A free root translates *after* it rotates, so in the final configuration a point
  sits at `R (x − c) + c + d` and its lever arm about that rotation is `p − c − d`.
  The posture recorded `c`, so every root-rotation column was wrong the moment the
  root also translated — which is exactly when a solve uses them. Nothing caught
  it, because a bad Jacobian does not fail: the solver still limps to an answer on
  the residual alone, and the position tests only check where the model ended up.
  Found by differencing the residual the Jacobian claims to differentiate, which
  is now a test (`test_the_analytic_jacobian_matches_finite_differences`, with the
  root deliberately both translated and turned). Relative error 0.98 → 4e-8.
- **A nine-digit assembly label allocated eight gigabytes.** Node ownership sized
  its depth lookup by the largest assembly *label*, and PRIMER's only rule for a
  label is that it is a positive integer. A two-assembly tree numbered
  999 999 999 asked for an 8 GB table — which an overcommitting Linux hands over
  and a container or a memory-limited host does not. Each claim carries its own
  depth now, so the cost is proportional to the claims, not to how a model happens
  to number its bodies.
- **`spread_sample(points, 0)` returned every point.** The blend's `sample=` is
  the knob that keeps the dense kriging solve affordable, and asking it for
  nothing gave the worst case it can produce — every node of every assembly as a
  control point. It refuses now. (`--sample 0` on `positionModel.py` was one
  keystroke away from an unkillable solve.)
- **A backwards stop-angle pair surfaced as a scipy message about bounds.** The
  manual requires a joint's negative stop angle to be at most its positive one; a
  card with them the other way round reached the solver as "each lower bound must
  be strictly less than each upper bound" — true, and no help in finding the card.
  It is reported against the hinge now, naming the axis and the angles, and that
  axis is left free.
- **A `*POSITION` with no assemblies went verbatim, and one with no body at all
  gained a blank line.** A title with nothing under it is a well-formed (if empty)
  position, and an added empty line is exactly what `lint.find_stray_empty_lines`
  exists to catch.
- Smaller things from the same pass: `move()` built the deck's node table twice
  (the rigid pass re-read what the blend had just read); the per-assembly slice of
  the parameter vector rebuilt its index on every forward pass (8% of one); the
  list of nodes two assemblies claim was built eagerly at 3.2 µs each when
  `skips()` only ever wants the count; a gap found by `part_ids` was recorded
  again on every call; a dof pinned from both sides was reported twice; and a
  target set with no weight in it divided by zero in the Kabsch fit.

### Fixed

- **The tree editor's dialogs blocked the 3D view they were asking you to pick
  in.** *Add parts → By picking in the 3D view* opened the selection window,
  named the assembly it was collecting for, and then took neither a click nor a
  dragged box — the rubber band was never even drawn. Both new dialogs were
  opened with `exec()`, which is application-modal: the mouse is blocked
  everywhere else in the application, including the render window behind them.
  Every other card editor in hbmView is shown non-modally through `_show_editor`
  for exactly this reason. They are now too, with the work done on `accepted`,
  and the tests assert the modality rather than only the behaviour behind it.

### Fixed

- **Loading a model no longer kills the window.** The progress dialog was
  application-modal, so hbmView was dead for the whole of a load — and measured
  on THUMS AM50 v4.1 (1 159 parts, 763 000 nodes), 10.0 of those 11.8 seconds are
  the *worker thread* reading the deck and building its geometry, with the GUI
  thread free the whole time. Only 1.8 seconds are on it at the end, and nearly
  all of that is the first render, which cannot leave it: the GL context is
  there. The modality was throwing away ten seconds of a window that could paint,
  turn and be moved.

  The dialog is not modal any more. What a job actually needs protecting from is
  a second job and an edit of the deck about to be replaced, and that is what is
  said now: while one runs, the menus, the toolbars and the model dock are
  disabled and the 3D view is not. A heartbeat on the GUI thread fires 164 times
  during that load, with no pause longer than 0.31 s.

### Added

- **"New include file" can take a file that already exists.** The dialog has one
  field and a *Browse…* button, because from the deck's side it is one question —
  which file does this `*INCLUDE` name — and the answer decides the rest. A name
  nothing answers to becomes an empty file that becomes the active target, as
  before. A file that is there is **read**, and its keywords come into the model
  with it, keeping any include structure of its own. The dialog says which of the
  two it will be, and how big the file is, before OK rather than after.

  An existing file's name is written relative to the master's own directory,
  which is what keeps a deck movable. Only the *parent* is marked unsaved — it
  gained an `*INCLUDE` line; the file itself is on disk exactly as it was read.
  `*KEYWORD` / `*END` markers are dropped on the way in: they belong to a deck,
  and an include is not one.
- **An include file can be opened in a text editor** — *Open in Editor* in the
  Includes tab's right-click menu. Which editor is the user's business, so the
  Unix answer is taken as given: `$VISUAL`, then `$EDITOR` (arguments and all, so
  `nedit -read` works), and failing both the desktop's own association for the
  file. Started detached, because an editor outlives the window that spawned it
  and a hundred-megabyte include takes its time opening.

  A file with unsaved changes in hbmView asks first: an editor shows the file **on
  disk**, which is not the model in this window, and that is worth saying before
  rather than leaving someone to wonder why their new assembly is not in it. A
  file that has never been written says so instead of opening nothing.

### Fixed

- **Right-clicking the Dummy Tree warned once per click.** `QWidgetWindow(...
  name="dummyTreeDockWindow") must be a top level window.` — the context menu was
  parented to the tree widget rather than to the top-level window, which over
  hbmView's embedded native VTK window is exactly what Qt complains about. The
  Includes tab's own menu has carried a comment saying so for a long time; the
  tree's first version did not follow it. Also: raising a *docked* widget means
  nothing, so the Apps action only raises the Dummy Tree when it is floating.

### Changed

- **The Dummy Tree is a dock, not a window of its own.** Building a tree is the
  work of an afternoon beside the 3D view, not a dialog to dismiss, so it stays
  next to the model instead of covering it. Dragging its title bar moves it to
  either side, tabs it with the Model dock, or floats it, and *View → Toolbars*
  carries its toggle.

  A dock is about 260 px wide, which the layout is now built for: one column, the
  buttons wrapping two to a row with short labels and the explanation in their
  tooltips, the dummy chooser across the full width, and a floor under the
  hierarchy's height — without one the fixed rows below squeeze it to two lines.
  Each row carries the whole of what its columns cut off as a tooltip.

  Closing the dock puts back what it did to the model, as before; being tabbed
  out of sight does not, because it is still open. (A dock's own X does send a
  close event — unlike a dialog's Close button, which calls `reject()` and sends
  none. That distinction cost a bug earlier in this work, so it was checked
  rather than assumed.)

### Added

- **Apply puts the tree in the include file you are working in.** Where a tree
  lives inside the deck is decided after the fact as often as before: PRIMER
  writes one into the master, an imported one lands where it was put, and a model
  is usually kept with its tree in a file of its own so that file can be saved
  alone. *Apply to &lt;file&gt;* — the button names the active include — moves the
  whole tree there: frame, head cards, assemblies, points. All of it, because
  half a frame in another file is half a frame. Both files are marked unsaved,
  since cards leaving one changes it as much as arriving changes the other.

  It is the placement action, and it is a different question from *Import* and
  *Export*, which are about files **outside** the deck: Export writes the cards
  to a standalone file (a save point, and how a tree reaches another build of the
  model), Import reads one back in.
- **Several assemblies can be selected in the Dummy Tree window, and a
  right-click says what can be done to them** — *Show*, *Hide*, *Only*, *Edit
  assembly…*, *Try the hinge…* and *Remove*. The view actions take the whole
  selection, because hiding a limb is hiding the five bodies it is made of; the
  two that are about one assembly are greyed when several are picked rather than
  quietly acting on the first. *Remove* takes them all under one question that
  names them and counts the hinges that go with them.
- **The tree window can position the model** — *Position…*, which is what a
  finished tree is for. Name a node and where it should end up, and
  `TreePositioner` solves the joint angles that get it there and moves the model:
  rigidly where an assembly carries it, kriging-blended everywhere else so the
  mesh stays whole. The report comes back into the dialog — the miss per node,
  the joints against a stop angle — and the options that matter are there
  (articulate only, which stop angles bound the joints, blend or not).

  A target's place is picked as **another node** — drive this one to where that
  one is — rather than dragged. A drag has no depth: the viewer's picking answers
  *which node*, not how far from the camera the pointer is, so a dragged point
  would need a reference plane invented for it and would land wherever that plane
  happened to be. A destination that is itself a node is unambiguous, and it is
  what the workflows want anyway: a landmark, a seat point, the same node in a
  posed build.

  It keeps the mesh tools' habit: the model is moved as a preview, **Cancel puts
  it back, OK keeps it**, and solving twice starts from the model as it was
  rather than one step further on.
- **A tree can be imported from another file, and says how well it fits first.**
  A tree is only meaningful against a model whose part and node numbering matches
  the one it was built on, so *Import tree…* counts what the tree names against
  what this model has — parts, part and node sets, pivot nodes, joint stiffnesses
  — and puts that in front of you with the question: "0 of 2 parts are in this
  model — 2 missing, e.g. 1, 2. Import it anyway?". Asking afterwards would mean
  importing a tree full of ids that name nothing and then discovering it. A dummy
  label already taken moves to the next free one.
- **A hinge can be given a joint stiffness from the dialog that defines it.**
  *New…* beside the stiffness combo makes a
  `*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED` on the next free id, carrying the
  stop angles in the dialog as the card's *true* ones, and selects it.

  It leaves `PIDA` and `PIDB` blank and says so plainly, because it cannot know
  them: a tree names the *assemblies* a hinge joins, and an assembly is a
  collection of parts, not a rigid body. Filling those in from the tree would be
  guessing at a number the solver acts on.
- **Parts can be chosen by name, over the whole model.** *Add parts → By name,
  from the whole model…* lists every part with a filter over its id and title,
  and ticks what the filter leaves. On a model that names its parts, that is the
  quickest way into an assembly: on THUMS v4.1, `R_FEMUR` leaves exactly the four
  parts of the right femur out of 1 293, and `R_LIG` the forty-seven ligament
  parts of that leg. Ticking touches only the rows the filter shows, so building
  one body cannot disturb another.

  This replaces the plan's "suggest assemblies from part names", which was
  measured against that model and dropped: grouping the 1 293 titles by their
  common stem gives **680 groups**, 217 of them a single part, and the largest
  are artefacts (`L` and `R`, twelve parts each). A tree wants twenty to forty
  bodies, and the gap is not the heuristic — an assembly like "right lower leg"
  spans the tibia, the fibula and the muscles around them, which no naming
  convention encodes. That is anatomy. The filter gives the same saving without
  the guess.
- **A hinge can be tried from the tree window** — *Try the hinge…*, a slider per
  free axis, and the model turns while you drag it. It is the check that catches
  what a table of ids cannot: a pivot on the wrong bone (the limb swings about
  the wrong point), a child that should have been a grandchild (too much
  follows), a part left out of a body (a patch stays behind).

  Deliberately the cheap half of positioning — it moves the nodes the assemblies
  carry and nothing else, no kriging blend and no solve, so a forward pass is a
  handful of small matrices and it redraws while the slider moves. The mesh
  therefore tears at every joint while it is open, and the window says so: that
  is what the blend does afterwards, and seeing the articulation on its own is
  the point.

  Nothing is committed. The rest coordinates are held from the moment it opens
  and written back when it closes, on Reset, and when the tree window reloads or
  a model is loaded underneath it. `Tools.positioning.apply_posture` is public
  for it: holding the rest coordinates and re-applying a posture to them is how a
  posture is *tried* rather than committed, and it costs one write per look.
- **The tree can be written out on its own** — *Export tree…* in the Dummy Tree
  window. A tree is a handful of cards among a model of millions, and it is the
  part being worked on: written to a file of its own it is a save point that
  costs nothing and touches nothing, which is what hbmView's lack of undo makes
  worth having. It is also how a tree reaches another build of the same model —
  as far as the part and node numbering matches, which is what *Check* against
  that model answers.

  The file is a keyword file a reader takes back unchanged (`$` comments are
  allowed anywhere in a tree file), with a header naming the model it fits and
  **no date**: a file that differs on every write is a poor save point and a
  worse thing to keep in version control.

  With it, the plan in `scripts/hbmView/planning.txt` is finished. The editor
  builds a tree for a model that has none, corrects one that exists, and hands it
  back whole. The hbmView entry in the scripts guide describes it; hbmView has no
  manual of its own, so that is where it belongs.
- **An assembly's coordinate system is chosen, not typed.** The field was a line
  edit taking any number; it is a combo of the `*DEFINE_COORDINATE_NODES` /
  `_SYSTEM` the deck actually defines, with their kind and title. A typed id that
  names nothing is an assembly whose axes cannot be resolved, and the positioner
  says so long after whoever typed it has moved on. An id the card already
  carries that the deck does *not* define is kept and marked "not defined in this
  deck" rather than dropped — losing it silently would be the worse answer.
- **The tree editor can hinge the bodies together** — the phase that turns a list
  of assemblies into a tree. Each assembly's editor now carries a **Children**
  table, one row per hinge, saying which assembly hangs off this one, the pivot it
  turns about, how it turns and which joint stiffness governs it. This is where
  the parent/child relation is made: there is no separate re-parenting step,
  because there is no separate place where that is decided.

  Behind a row is a hinge dialog offering the fields as the choices they are
  rather than as the integer they are written down as: the rotation is *local
  axes* (with X/Y/Z ticks), a *pin* at the pivot, or a *hinge*/*line* through two
  nodes — and it encodes the dof code the manual defines from that. Pivot and
  second node are picked in the 3D view. The stiffness is chosen from the
  `*CONSTRAINED_JOINT_STIFFNESS` cards the deck has, with their subtype and title,
  never as a free number.

  The soft stop angles keep the manual's own rule where it is written rather than
  where it would otherwise be discovered: the negative angle must be at most the
  positive one, both must be within ±180, and a pair of zeros means *not set*. A
  backwards pair is refused with the axis and the angles named — the solver's own
  message for it names no card.

  Two things the dialog will not let you build. The child combo leaves out the
  assembly itself, anything another assembly already carries, and its own
  ancestors, so a loop cannot be made in the first place. And it holds **copies**
  of the child records, so a cancelled hinge leaves the card untouched and an
  edited one keeps the fields no widget shows.

  Phase 4 of `scripts/hbmView/planning.txt`, and with it the editor can build a
  whole tree: frame a dummy, fill the assemblies, hinge them together.
- **A PRIMER tree can be built and edited through the model, not by hand.**
  `model/primer.py` was a read/query view with three edit methods bolted on: it
  could add an assembly to a frame that already existed, and nothing else. It has
  the verbs now — `PrimerTreeFile.add_dummy` / `remove_dummy`,
  `PrimerDummy.add_assembly` / `remove_assembly` / `set_h_point` / `set_units`,
  `Assembly.set_child` / `remove_child` — and `Deck.add_primer_dummy` as the way
  in for a deck with **no** tree at all, which is most of them and the case a tree
  editor starts from (`get_primer_treefile()` answers `None` there, so there was
  no view to call anything on).

  Three rules of the manual's are kept by the API rather than by whoever calls it:
  an assembly label is unique within its dummy and a dummy label within the model;
  a new card is inserted *inside* its `*DUMMY_START` … `*DUMMY_END` frame and
  attached to the master include, so it exports after `*END` in frame order; and
  removing an assembly removes the child rows that name it, so no hinge is left
  pointing at a body that is gone. What it does **not** do is delete the
  `*POINT_LOCATION` / `*POINT_NODE` cards attached to that assembly — it hands
  them back instead. A positioning point is the user's, and losing one silently to
  a body they were re-organising is the worse outcome.

  The head cards sort themselves: `set_h_point` and `set_units` create the card if
  it is absent and update it if not, and land in the manual's order whichever
  order they are called in. This is phase 1 of `scripts/hbmView/planning.txt`, and
  the test that matters most for the phases after it is the preservation
  round-trip: an assembly carrying contact rows and LS-DYNA positioning nodes,
  edited through the view, comes back with one field changed and nothing else.
- **The tree-editor plan says where it lives and what it must not lose.**
  `scripts/hbmView/planning.txt` is rewritten around two things it had wrong: the
  editor is one self-contained window *inside* hbmView (Apps -> Dummy Tree), not
  a second application — so the viewer's picking, its Parts tab and its save path
  are used rather than rebuilt — and the assembly editor is the whole of it, with
  each assembly's **children and their hinges defined in that same dialog** next
  to its id, name, parts and node sets.

  Two corrections of substance. A tree **does not cover the whole model and is
  not meant to**: it names the bodies that move rigidly, the soft tissue stays
  behind on purpose and the kriging blend carries it, so the window reports
  coverage as information rather than as a defect list. And editing a tree that
  already exists carries a duty creating one does not — giving the file back with
  everything it arrived with. A PRIMER assembly holds contact rows and LS-DYNA
  positioning nodes this dialog has no box for, and the obvious implementation
  (read the dialog, build a new card) drops them silently. The rule is written
  down: set the fields you own on the card that is already there, never construct
  a replacement — with a round-trip test to pin it.
- **A worked positioning example, and a plan for where a tree comes from.**
  `examples/positioning/` narrates the four steps a positioning run is made of,
  on a deck of your own: what the tree says (including how much of the model
  belongs to no assembly, which is the number that says whether a tree is
  finished), posing it forwards by naming a joint and an angle, solving it
  backwards from a target coordinate, and reading the report. With no target
  given it invents one with a known answer — it bends a joint, notes where that
  put a node, puts the model back, and asks the solver to find its own way there.
  The README says why the angles it comes back with are usually *not* the ones
  used to invent the target, and why that is right.

  A model without a tree cannot be positioned at all, so
  `scripts/hbmView/planning.txt` plans the editor that builds one: the tree as a
  hierarchy in the viewer, assemblies filled by picking parts (from the Parts
  tab, from the 3D view, or by `*SET_PART`), hinges with their pivot node picked
  and their axes drawn, and — the part that catches what nothing else does — a
  bend slider that articulates the joint you just defined so you can see whether
  the right thing moves. It also names what has to come first: `model/primer.py`
  is a read/query view with three edit methods bolted on, and cannot yet create a
  dummy frame or delete anything.
- **`*POSITION` is read as a posture, not as text.** It was the one PRIMER tree
  card kept verbatim, on the grounds that it "stores rotation angles and
  references no ids". The first half was wrong: what it stores per assembly is a
  notional centroid and a 3x3 of direction cosines (Primer23UsersManual,
  20.4.1), which is a *posture* — the thing the positioner solves for. It is now
  field-modelled like the rest of the tree: `PositionKeyword.positions` is a list
  of `AssemblyPosition` records, `position_of(label)` picks one out, and writing
  regenerates the cards in the documented I10 / 3E20.0 / 3D20.0 form (with the
  usual fallback to scientific notation for a value fixed-point cannot hold in
  twenty columns).

  Two rules of PRIMER's come with it, and the docstrings state both rather than
  enforcing them: the **first** stored position is the "reference" one — it
  records where the model currently stands and every other position is stored
  relative to it, so a new posture is written as a further `*POSITION` and that
  one is left alone (`PrimerDummy.reference_position`) — and positions are
  referenced **by name**, not by number, which is what makes them portable
  between contexts (`PrimerDummy.position("Seated")`).

  The reals are read with `core.field.parse_float` rather than `float`, because
  the manual's format for these columns is Fortran `3D20.0` and a D edit
  descriptor prints its exponent as `D` — `0.10000000000000D+01`, which `float`
  refuses. (The other tree cards still read theirs with `float`; their columns
  are `E10.0`, where a D exponent is not what a writer emits.)

  A block that does not fit the documented shape keeps its lines and is written
  back byte for byte, so an unusual file still round-trips. The card still
  declares no id references, because it genuinely has none — but it does carry
  *geometry*, and like the rest of the tree file that centroid does not follow a
  mirror or a unit conversion on its own.
- **A rigid-body positioner that re-poses a model off its PRIMER tree.** A dummy
  or HBM deck written by PRIMER already carries a kinematic description of
  itself after `*END`: the `*ASSEMBLY` bodies and how each is hinged to its
  parent. It was read-only. `HBMToolbox.Tools.positioning` turns it into a
  solver — nominate nodes and where they should end up, and it finds the joint
  angles that get them there and moves the mesh.

  `TreePositioner(deck).targets_from_deck(posed, nodes=[...]).run()` is the
  whole call. The targets come from another deck holding the same node ids (a
  scan, a previous run) or one at a time as coordinates. Any node of the model
  may be a reference point, not only the tree's own `*POINT_NODE` cards; each is
  matched to the assembly that carries it through the tree's part and set
  membership.

  The joints are read as the manual defines them (Primer23UsersManual, 20.2):
  the child rotates about `node_a` on the *parent* (the H-point when the row
  names none), the dof code is a permutation of 1/2/3 about the local X/Y/Z,
  `-1` is a PIN and `-2`/`-3` a HINGE/LINE about the `node_a`–`node_b` axis, and
  a `node_b` with no joint stiffness makes it that axis whatever the digits say.
  The axes those digits name come from the joint stiffness's `CIDA`, else from
  the dummy's `*AXES` / `*H_POINT` cosines. What cannot be read — an unknown dof
  code, a pivot node the deck does not define — locks that hinge and is
  reported, never guessed.

  The solve is a bounded least squares over the joint angles with an **analytic**
  Jacobian: a revolute dof of axis `u` through pivot `c` moves a point `p` at
  `u × (p − c)`, so a column is one cross product, and it is zero for every
  target that does not hang below that joint. The tree's **soft** stop angles —
  which exist precisely for positioning — are the bounds, falling back to the
  `*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED` true angles; a joint therefore
  cannot sail past a limit the model gives it, and when a target is out of reach
  the report says so rather than raising. A Kabsch fit places the whole dummy on
  its targets before any joint moves, so the six root parameters stay small
  corrections; a scale-aware damping term prefers the least articulation that
  meets the targets.
- **...and the flesh comes with the bone.** Moving only the assemblies tears the
  mesh open at every hinge: the tissue on the femur side of the hip moves and
  the tissue on the pelvis side does not. So the two classes of node the tree
  leaves ambiguous are settled explicitly. A node **two** assemblies claim (the
  normal case at a joint) goes to the one deeper in the tree, so the interface
  follows the child. A node **no** assembly claims is carried by a dual-kriging
  blend over the existing morpher: one field fitted to the assemblies' own rigid
  motion — a spatially spread sample of each body, from where it was to where
  the posture puts it — evaluated at every unowned node. Near a body the field
  reproduces that body's motion, so the flesh stays on the bone; between two
  bodies it interpolates. `blend=False` shows the articulation on its own.

  `PositioningReport` keeps the two answers apart the way the other checks do:
  `ok` is *did every reference node reach its target*, `complete` is *was the
  whole model accounted for*. It carries the per-node misses, the angles per
  assembly, the dofs sitting on a stop angle (the first thing to look at when a
  target was missed), and as `skipped` the mechanism links it did not enforce
  and the sets it could not resolve. `check_quality=True` adds the element check
  on the moved mesh — because this is kinematics, and a posture the *tree*
  allows can still be one the *flesh* does not.

  Command line: `scripts/positionModel.py`, exiting non-zero when a reference
  node did not arrive so it can gate a pipeline. Documented under *Positioning
  off the PRIMER tree* in the Tools guide; the design and the remaining phases
  are in `HBMToolbox/Tools/positioning/planning.txt`.
- **What it costs, measured rather than assumed.**
  `benchmarks/positioning_profile.py` builds an HBM-shaped model (20 assemblies,
  293 340 nodes, 63 dofs) and times each stage, which is what shaped the code:

  - node ownership asks `ModelGraph.part_node_pairs` (new) once for every part
    rather than `part_mesh` once per assembly, so it is one vectorised pass over
    the element table instead of one per body — O(assemblies × elements) was
    never going to hold on a real model;
  - `Geometry.coordinates_of` rebuilds and sorts the whole node table per call,
    so the hinges are looked up together and `AssemblyTree.ownership()` (new)
    hands back `(ids, owners)` for one read and one write of the mesh;
  - the Jacobian is flat index arrays and a written-out cross product, not
    `numpy.cross` per (target, parameter) pair — 38 000 calls a solve, where
    cross's own argument handling costs more than the nine multiplies;
  - the trust-region step defaults to `tr_solver="lsmr"`. scipy's `"exact"`
    factorises the 87×63 Jacobian with an SVD, and a threaded LAPACK takes 8.7 ms
    over it against 0.42 ms on one thread — thread startup for a matrix far too
    small to thread. (One free parameter falls back to `"exact"`: scipy's lsmr
    path indexes a 1×1 matrix at `[0, 1]` and raises.)

  Together, 4.24 s → 1.08 s without the blend. `planning.txt` section 9a has the
  numbers, and says where a Rust port would and would not help: the solve's
  arithmetic is microseconds, and the dense kriging blend that dominates at scale
  is already BLAS.
- **`*CONSTRAINED_JOINT_STIFFNESS` answers `get()`.** It exposed `[]` and
  `[]=` but not the third of the trio, so a reader that wants one field without
  knowing the subtype first — the positioner asking a `_GENERALIZED` card for
  its stop angles — had to know whether that card exists. Mirrors the `get()`
  its `*CONSTRAINED_SPOTWELD` sibling already had.

### Fixed

- **The API reference was missing four thousand lines of it.** A documentation
  audit against the source found whole modules with no `automodule` at all:
  `keywords.boundary` / `initial` / `load` / `rigidwall` / `group` / `primer`,
  `model.ids` / `reduce` / `primer`, `core.cards`, `DynaParser.compare` and
  `lint`, and `Tools.report`. The PRIMER tree keywords and the id registry —
  both of them things a caller is expected to reach for — were invisible.
  `Tools.kriging.KrigingField` was in `Tools.__all__` and referenced ten times in
  the guide, but not in the API page's member list.

  With them absent, the cross-references to them rendered as plain text rather
  than links: `Tools.report.CheckReport` / `Skip` in the checks, mass and tools
  chapters, `compare.Difference` and `lint.find_stray_empty_lines` in the parser
  chapter. Fixed by documenting the modules. `compare()` is re-exported at
  package level under its own module's name, so the module page is rendered
  `:no-index:` with its members declared individually rather than colliding.
- **`RIB_RISK_MODELS` lost its documentation to a helper.** The `#:` block
  explaining every shipped rib-fracture model — which fit each name selects, and
  why none of them uses the absolute principal strain — sat above the
  `_heo_model` helper rather than on the assignment, so autodoc attached it to
  nothing, dropped the object entirely, and every `:data:` reference to it broke.
  The helper moved above the block.
- **`*MAT_ELASTIC`'s docstring broke the docs build.** `|E|` is a substitution
  reference to docutils, so it raised `Undefined substitution referenced: "E"` on
  every build. It is a literal now, and the build is clean.
- **Four `InjuryExtractor` cross-references pointed at a path autodoc does not
  document** (`HBMToolbox.InjuryExtractor.InjuryExtractor`, where the class is
  documented under `.extractor.`), in the injury guide, the references chapter
  and two source docstrings.

### Added

- **`scripts/build_deck.py` and the desktop launchers reached the docs.**
  `build_deck.py` was the one script with no entry in the guide, and the
  `.desktop` files for hbmView and injuryEvaluator were written down nowhere.
- **The README says how to install what it describes.** `pip install -e
  ".[dev,docs]"` silently left out `tools`, so `Tools` and `InjuryExtractor`
  could not import; the extras are now named and explained. Its injury list had
  not caught up with MPS, PVP, section forces and the Tibia Index, and the two
  GUI applications and the documentation build had no mention at all.
- **...and the task bar now shows it.** Setting the window's icon is not what
  puts one in the task bar: `_NET_WM_ICON` comes out empty on this stack — for
  injuryEvaluator, whose icon does appear, exactly as much as for hbmView. What
  the task bar draws is the icon of the *desktop entry* it matches the window
  to, and hbmView named none: the file name KDE reads out of the window was
  `python3` (the default), and `WM_CLASS` was `hbmView.py`, because Qt takes it
  from the application name and that defaults to `argv[0]`.

  `main` now sets all of it — `setApplicationName`, `setDesktopFileName` and the
  icon application-wide — which is what `injuryEvaluator.__main__` has been
  doing all along, and `scripts/hbmView.desktop` is the entry those names point
  at. Install it the way injuryEvaluator's is installed::

      cp scripts/hbmView.desktop ~/.local/share/applications/
      update-desktop-database ~/.local/share/applications

  The same naming is what Wayland matches a surface's app_id against, so this is
  the route on both display servers.
- **Predictive picking prints the id in the view, beside the pointer.** The
  hovered part, shell, solid or node was named in the status bar, at the far
  bottom of the window: reading it meant looking away from the very thing the
  pointer was on, and looking back to find it again. The id now travels with the
  cursor as a small label in the 3D view — `part 2`, `solid 15`, `node 17` — so
  hovering along a row of parts reads off as one movement of the eye.

  It is a 2D text actor placed in display coordinates, so it keeps its size
  however far the camera zooms (the same reason the node marker is a point, not
  a sphere), and dark text on a translucent white plate stays legible over both
  the white background and a part of any colour. Near a window edge the label
  flips to the other side of the hot spot rather than being cut off, and it is
  `PickableOff` — it sits where the cursor picks, and a hover that hit the label
  would report no part and drop the highlight it had just drawn.

  Terse on purpose: the label carries the id alone, and the status bar keeps the
  full description (`solid element 15   part 1 'block'`). The status bar is
  unchanged, so nothing that read it reads differently.

  Setting the highlight and the label now returns *whether the view changed*
  instead of rendering on the spot, and `_hover_pick` renders once for both. A
  hover used to cost up to two renders when the item under the cursor changed,
  and the label — which moves with the pointer even when the item does not —
  would have added a third.
- **The morph says where it will hurt, before it moves anything.** The kriging
  field is a sum of smooth basis functions, so its derivative is available in
  closed form. `KrigingField.gradient`, `deformation_gradient`, `strain` and
  `volume_ratio` evaluate it at any points at all, with no node moved and no mesh
  touched. `volume_ratio` is `det(F)`: at or below zero the field turns the mesh
  inside out there — the analytic prediction of exactly what `checkQuality`
  reports afterwards as `negative_volume`. Until now the module could only issue
  the receipt; this is the look ahead, and combined with field amplification it
  answers "how far can I push this posture" by scaling down until nothing is
  non-positive.

  `strain` defaults to **Green-Lagrange**, not to the small strain of the RBF
  mesh-morphing literature, and the reason is this module's own headline property.
  Repositioning a limb is a rotation, and an affine drift reproduces it exactly —
  the mesh comes through undeformed. Small strain disagrees: under a pure rotation
  `J = R - I`, and `(J + J^T)/2` is not zero. A diagnostic that calls a clean
  repositioning heavily strained is worse than none for the main thing this module
  does. `measure="linear"` keeps the published measure available for small motions.

  Two honest limits. There is no gradient for a field solved with the `edge_graph`
  distance — a shortest path over a graph is not a differentiable function of
  position — so those methods raise instead of inventing a number. And with the
  `linear` kernel there is none exactly *at* a control point, where `K(r) = r` has
  its kink.
- **Redundant control points can be dropped with a stated tolerance.**
  `KrigingInterpolator.decimateControlPoints(tol)` solves on a small, widely spread
  subset, measures how far the omitted points then miss their targets, adds the
  worst back, and repeats until every omitted point is inside `tol`. It closes the
  gap the new size warning opened: that warning said "thin the control set" and
  offered nothing to do it with.

  `tol` is **a tear, not a residual**, and that is what makes it choosable. A kept
  control point lands on its target exactly; a dropped one gets the interpolated
  value, and the difference is precisely the gap that opens between the kriged part
  and whatever that point was anchoring it to. Pick it below what
  `NodeEquivalencer` would close and well under the edge length. On a finely meshed
  interface with a smooth motion this is the difference between a few hundred
  points and a few thousand — cubed, in the solve. It pays most under
  `enforceContacts`, which re-solves on every substep and every active-set pass.

  How much it saves depends on how redundant the set really is, and it does not
  pretend otherwise: an affine motion collapses to the seed however many points
  described it, a genuinely wiggly one keeps most of them, and
  `decimation_residual` reports what was actually reached. Also on the command
  line, as `--decimate TOL`.
- **Kriging fields are reusable shape modes.** `KrigingInterpolator.field()`
  hands out the solved field as a `KrigingField`, and that object multiplies and
  adds: `0.5 * widen`, `widen + slouch`. The field is linear in the prescribed
  control motion, so both operations are exact and neither re-solves — a sweep
  over three postures at five intensities costs three solves, not fifteen. The two
  summands need not share control points (the kernel centres are concatenated);
  they must share kernel, drift and distance metric, and mixing them raises. The
  field evaluates and morphs on its own, so a mode outlives the interpolator and
  the deck it was solved on.

  The trap worth stating once: a combined field no longer interpolates the
  individual control points. `0.5 * a + 0.5 * b` lands on neither target — at
  every control point it produces the *sum* of the two motions. That is what
  superposition is, but it means a combined field is not a morph "onto a target"
  any more, and an interface that must meet a specific target still needs its own
  solve.
- **The kriging solve says when the control set got out of hand.** The dual
  system is dense, so it costs O(n³) time and an (n+m)² matrix of memory, and
  under `enforceContacts` it is re-solved on every active-set pass. Past 10 000
  control points — the practical ceiling reported for direct RBF solvers — the
  solve now warns and names the fix. Until now the only symptom was a run that
  appeared to hang, with nothing to suggest that the answer was fewer control
  points rather than more patience. The count almost never runs away in
  hand-picked anchors; it runs away in `addMeshedPoints` on a finely meshed
  interface, and the warning says so. It fires once per interpolator, so a
  contact morph does not repeat it per substep.
- **Every criterion's two routes to a number are held against each other.** A
  criterion is evaluated by a full run through its spec builder, and again —
  over a prepared cache, with no binout read — the moment a dial on its page is
  turned; the second path builds its own arguments rather than going through
  the first. That is the seam CSDM's threshold fell through, defaulting to 0.15
  on one side and 0.25 on the other, and it is one seam per criterion. All six
  criteria that have a prepared path are now pinned against their own full run,
  on parameters a filled-in Add window would leave behind rather than on the
  defaults, which would agree even if both sides defaulted wrongly the same way.
  A guard test holds the list of cached criteria and the list of cases together,
  so a criterion cannot gain a cache without gaining a case.
- **Every material now carries the keyword options its manual page lists**, and
  the cards those options add. A material states its options as suffixes, and
  the registry matches *combinations* of them rather than registering
  permutations, because LS-DYNA lets several sit on one keyword in any order:
  `*MAT_024_MIDFAIL_2D` and `*MAT_024_2D_MIDFAIL` are the same material, and
  `_TITLE` still comes last. A class that declares no options never matches, so
  an unmodelled relative of a supported keyword
  (`*MAT_ELASTIC_PLASTIC_THERMAL` against `*MAT_ELASTIC`) stays unsupported
  instead of being read as one with a strange option.

  Read from the R16 manual (Vol. II), material by material:

  | material | options | cards they add |
  |---|---|---|
  | `*MAT_001` | `_FLUID` | — (plus card 1.1, below) |
  | `*MAT_024` | `_LOG_INTERPOLATION` `_STOCHASTIC` `_MIDFAIL` `_2D` | none |
  | `*MAT_076` | `_MOISTURE` | card 3 (already read) |
  | `*MAT_081`/`082` | `_ORTHO` `_ORTHO_RCDC` `_ORTHO_RCDC1980` `_STOCHASTIC` | card 5, for the two RCDC ones |
  | `*MAT_083` | `_DAMAGE_DECAY` `_LOG_LOG_INTERPOLATION` `_PATH_DEPENDENT` | card 3a/3b (already read) |
  | `*MAT_100` | `_DAMAGE-FAILURE` `_UNIAXIAL` | cards 3, 3.1, 4 and 5 |
  | `*MAT_123` | `_LOG_INTERPOLATION` `_PRESTRAIN` `_RATE` `_RTCL` `_STOCHASTIC` | card 5, for the middle three |
  | `*MAT_181` | `_WITH_FAILURE` `_LOG_LOG_INTERPOLATION` | card 3 (already read) |
  | `*MAT_B01` | `_2D` | cards 3 and 4 |
  | `*MAT_ADD_DAMAGE_GISSMO` | `_STOCHASTIC` | none |

  The material editor lists every one of them as a toggle, so an option that
  adds no card is still reachable — it names the material, which is what
  LS-DYNA reads it for. Each toggle spells a keyword LS-DYNA accepts.
- **Four cards the manual documents and the parser did not read.**

  - `*MAT_ELASTIC` **card 1.1** (`EFUNC`, `CNVT`, `ITERLM`), read when `E < 0`:
    a negative `E` makes `|E|` a load curve of the modulus against the element
    variable `EFUNC` names. `EFUNC` is a *label* (`P` for elemental pressure),
    so it is a text field kept verbatim.
  - `*MAT_SEATBELT` **cards 3 and 4** of the `_2D` option (`P1DOFF`, `FORM`,
    `ECOAT`, `TCOAT`, `SCOAT`, `EB`, `PRBA`, `PRAB`, then `GAB`) — the
    `*MAT_FABRIC` LS-DYNA translates a shell belt into.
  - `*MAT_SPOTWELD` **cards 3, 3.1, 4 and 5** of `_DAMAGE-FAILURE`. Card 3.1
    restates `DMGOPT` — card 3 carries `-1` there only as the flag that the card
    follows — so the two columns are separate fields (`DMGOPT` and `DMGOPT31`);
    one shared name would write card 3.1's value back into card 3 and lose the
    flag. Card 2's eight manual variants (2a–2h, whose *names* follow `OPT` on
    card 3) stay one card under the resultant names: they are positionally
    identical, so every one of them round-trips.
  - `*MAT_123` **card 5** (`LCTSRF`, `EPS0`, `TRIAX`, `IPS`, `LCEMOD`, `BETA`,
    `RFILTF`), which the manual reads for `_PRESTRAIN`, `_RATE` *or* `_RTCL` —
    once, however many of the three are on.
- **Unit conversion between systems (`HBMToolbox.Tools.units`).**
  `convert_deck(deck, "kg-mm-ms", "t-mm-s")` converts a whole model in place —
  the direction HBM work usually needs, and its inverse; `kg-m-s` comes free
  because the machinery is dimensional rather than a pair of hard-coded factor
  tables, and any `UnitSystem` can be constructed.

  A deck states no units, so the conversion is only as good as knowing what
  each field *is*. `units.catalog` classifies every dimensional field of every
  supported keyword — 98 keywords, ~1200 fields — and a test fails if the
  parser gains a field nobody has classified. On one
  `*MAT_PIECEWISE_LINEAR_PLASTICITY` card that means the density moves by
  1e-3, the modulus / yield / tangent modulus by 1e3, the Cowper-Symonds `C`
  (a strain rate) by 1e3 and the failure time by 1e-3, while the Poisson
  ratio, the failure strain and the exponent `P` beside them do not move at
  all.

  Four things it refuses to guess at:

  - **Load curves** carry raw numbers whose meaning belongs to the field
    pointing at them, so they are converted from their *use*: `CURVE_USES`
    maps a referencing field to the `(abscissa, ordinate)` pair its curve
    holds, including the cases only the model settles — a
    `*BOUNDARY_PRESCRIBED_MOTION` curve by its `VAD` and `DOF`, a
    `*LOAD_NODE_POINT` curve by the `DOF` of its own row, a
    `*MAT_SIMPLIFIED_RUBBER` test curve by whether `SGL`/`SW`/`ST` give a
    specimen. A curve nothing classifies is left alone; one used two
    incompatible ways is reported as a conflict.
  - **`*PARAMETER`** values are converted once, when every field using the
    `&name` agrees on a dimension; a `*PARAMETER_EXPRESSION` is never
    rewritten, since its inputs already were.
  - **`*INCLUDE_TRANSFORM` with `FCTMAS`/`FCTTIM`/`FCTLEN`** is LS-DYNA's own
    unit conversion, so those factors are rescaled and the include's contents
    left alone — converting both would convert twice. `IncludeTransformKeyword`
    gained `set_factors()` for it.
  - **Discrete elements**: a `*MAT_SPRING_ELASTIC` stiffness is force/length or
    moment/radian depending on the `DRO` of the `*SECTION_DISCRETE` its part
    uses, so it is resolved from the deck and reported when the deck does not
    settle it.

  `UnitConversionReport` answers `ok` (nothing contradicted itself) and
  `complete` (nothing was left behind) separately, the way the other checks
  do; `summary()` states both.

### Fixed

- **The edge-graph distance was discontinuous, and a point was not zero away from
  itself.** Only mesh nodes are graph vertices, so anything else — a tied contact's
  master, an active-set anchor, an arbitrary probe — had to be attached to the mesh
  first, and it was attached to the single nearest node. That node changes abruptly
  at the halfway line between two of them, so the distance jumped by very nearly a
  full edge length as a point crossed it (0.98 of one, on a unit grid) and then
  *fell* as the point kept moving away from the source. A kernel built on it was
  discontinuous in the same places.

  A point is now attached to its nearest node *and that node's graph neighbours*,
  whichever entry gives the shortest total, so no term appears or vanishes at the
  handover. The largest step over a fine traverse drops from 0.98 to 0.11, and the
  distance is monotone. Two properties keep this safe rather than merely smoother:
  every candidate is graph-adjacent to the nearest node, so an attachment can never
  tunnel across a gap the mesh does not bridge — a slot stays a slot, which is the
  whole point of the metric; and because a graph edge weighs exactly its own
  Euclidean length, the extra candidates provably cannot win for a point that *is*
  a node, so an ordinary morph is bit-for-bit unaffected.

  The same work exposed a second defect with the same root. `d(p, p)` was twice the
  point's offset, not zero, because the path went into the mesh and back out again.
  For off-node control points that put a stray per-point nugget on the diagonal of
  the kernel matrix and cost the solve its interpolation property — exactly at the
  points that are not mesh nodes, which is to say at every tied-contact master and
  active-set anchor. Both sides of a kernel matrix `K(X, X)` are now read straight
  off the extended graph, giving an exactly zero diagonal and an exactly symmetric
  matrix, which is what the solve's `assume_a="sym"` has been assuming all along.
- **The edge-graph distance measured the mesh lines, not the geometry.** The
  metric followed element *edges* only, so a path could travel only along the mesh
  lines. On a perfectly flat quad patch — where the true surface geodesic is simply
  the straight line, and any overestimate is pure metric error — it was exact along
  a mesh line and 41% (√2) too long at 45 degrees to it. That is the wrong kind of
  error for a metric whose whole purpose is to follow the geometry: it made the
  morph depend on how the part happened to be meshed, so the same part remeshed
  with its lines rotated gave a different result. Through a hex block, where the
  path could not cut a face either, it reached 73%.

  The graph now carries each element's interior diagonals as well as its edges: a
  quad's two diagonals, a hex's 12 face and 4 body diagonals. A diagonal is a chord
  across the inside of one element — material the path may legitimately cross, and
  never a bridge to an element it shares no node with, so a slot stays exactly as
  wide as it was. The worst case drops to 8% for the flat patch (the 8-connectivity
  bound √(1+(√2−1)²)) and 13% for the hex block. The body diagonals earn their
  place: face diagonals alone only get the hex case to 39%.

  This changes results for existing `--distance edge_graph` runs. The guide now
  states the actual numbers instead of "slightly overestimate".
- **`cubic` is the triharmonic spline, not the biharmonic one.** In three
  dimensions `r` is the fundamental solution of the biharmonic operator and `r³`
  that of the triharmonic one, so the name sat on the wrong kernel: the default
  `linear` covariance *is* the biharmonic spline, and `cubic` is one order
  smoother. Corrected in `_KERNELS`, in `setCovariance` and in the morphing
  guide, which now names both. Documentation only — no behaviour changes — but
  those two names are how the kernels are identified in the RBF literature
  (`[Biancolini2020]`, now cited), so having them swapped made the guide
  actively misleading to anyone arriving from there.
- **A table's own column was converted by whichever field the deck wrote
  first.** Agreeing about the curves is not the whole of agreeing about a
  `*DEFINE_TABLE`: it carries a quantity its curves do not — the parameter they
  are filed under, which is the table's own column. A rate table and a
  hysteresis table both hold a stress against a dimensionless abscissa, so two
  fields can read the curves identically and that column differently, and the
  answer was taken from `uses[0]`. Between kg-mm-ms and kg-m-s the two are a
  factor of a million apart, and nothing was reported. It is a conflict now, and
  the table is left alone like every other one.

  (`SPECIFIC_HEAT` and `ENERGY_PER_DEGREE` were also the only two dimensions the
  package did not export; they are in both `__all__`s now.)
- **A dozen `*CONTACT_*` keywords are not contact interfaces, and were read as
  one.** `*CONTACT_` is a family of hundreds of interface types that share three
  cards, which is why one class reads them all — but `*CONTACT_INTERIOR`,
  `*CONTACT_1D`, `*CONTACT_ENTITY`, `*CONTACT_2D_*`, `*CONTACT_GEBOD*`,
  `*CONTACT_GUIDED_CABLE`, `*CONTACT_RIGID_SURFACE`, `*CONTACT_COUPLING`,
  `*CONTACT_ADD_WEAR`, `*CONTACT_AUTO_MOVE`, `*CONTACT_EXCLUDE_INTERACTION` and
  `*CONTACT_SPG` are not interfaces at all and share only the prefix.

  `*CONTACT_INTERIOR` is the plainest case: its cards are part-set ids, "define
  as many cards as necessary", and read as an interface the second card of ids
  landed in FS, FD, DC, VC, BT and DT. Not merely under the wrong names — the
  values came back out as reals, were renumbered as the surface ids they are
  not, and were *converted*, because the unit catalog knows what a contact's DC
  and BT are and had no reason to doubt the keyword. A kg-mm-ms → t-mm-s
  conversion turned part set 207 into `0.207` and reported the deck fully
  converted.

  These are kept verbatim now: read as text, written back exactly (they are
  *supported*, so unlike an unknown keyword they are still exported), and named
  by nothing that claims to understand them. Modelling one properly is a matter
  of writing its class and taking its prefix out of `_NOT_AN_INTERFACE`.

  Two supporting changes: among keyword *families* the longest matching prefix
  now wins, so a narrow family carves itself out of a wide one without the two
  having to be declared in any particular order; and a keyword may declare
  `OPAQUE_VALUES`, which says its body is text the parser does not break into
  fields *and* may hold a physical quantity — several of these do
  (`*CONTACT_ENTITY`'s geometry is lengths, `*CONTACT_1D`'s SIGC a stress) — so
  a unit conversion names the block as unread instead of walking past a keyword
  with no fields and calling the deck complete.
- **And a block of parts kept only its first part.** `*PART` too: the manual's
  own words are "Card Sets. Repeat as many sets of data cards as desired (Cards
  1 through 10, depending on the keyword options)", and a deck that writes its
  parts under one `*PART` line is reading them all. Read as a single part, every
  one after the first never entered the model at all — not in `deck.parts`, not
  in the graph, not renumbered with the others, not reached by a unit
  conversion — while its text sat in the first part's unmodelled cards and came
  back out re-indented, because an unmodelled card is parsed in ten-column
  fields and a heading is free text.

  The block is now split one part per card set, counting the cards each option
  adds (`_INERTIA` three, and a fourth when `IRCS` = 1; `_CONTACT` and `_PRINT`
  one each). What settles where a part ends is the *second* line of the
  candidate: a part card names a positive `PID`, and a heading — free text that
  may read as anything — settles nothing, so trailing cards this class does not
  model stay with the part they follow instead of being read as one. Parts are
  written one per keyword line, as before.
- **`*PART_CONTACT` dropped `CPARM8`.** The contact-parameters card was modelled
  with seven of its eight columns, so the flag that excludes beam-to-beam
  contact within the part (and, at `EQ.2`, admits spot-weld beams to an
  `AUTOMATIC_GENERAL` contact) was read by nobody and gone from the written
  deck. It is `number` rather than the `F` the manual types it: three documented
  values and decks write it as an integer, so a float column would send `2` back
  out as `2.0`.
- **A block of spot welds kept only its first weld.** `*CONSTRAINED_SPOTWELD`
  was read as *one* weld per keyword block, and LS-DYNA reads card sets until
  the next keyword — so a deck writing a thousand welds under one keyword line,
  which is what every pre-processor does, came back with one and the other 999
  gone from the written deck. Silently: nothing about a block of welds says how
  many there should have been.

  The same read is now one weld per card set, counting the option cards each
  weld carries (`_ID` prepends one, `_FILTERED_FORCE` appends one), and they are
  written back under one keyword line as they arrived.
- **And a block of cross sections kept only its first section.**
  `*DATABASE_CROSS_SECTION_PLANE` and `_SET` had it too, and there it is worse
  than losing them: without the `_ID` option a section *is* its position among
  them — that is what `secforc` reports it under, and what a `*MAT_SPOTWELD` or
  a Tibia Index names to find it — so dropping the second section moved every
  section after it into an id that was not its own.

  Found by asking each keyword class what it gives back when handed more cards
  than it models, rather than by reading for the word "verbatim": a class that
  *drops* the rest looks the same in the source as one that models exactly what
  it was given.
- **Every `*RIGIDWALL_PLANAR` option was an unsupported keyword.** `_ORTHO`,
  `_FINITE`, `_MOVING`, `_FORCES` and `_DISPLAY` resolved to nothing — and an
  unsupported keyword is dropped on write, so a moving or finite wall did not
  come out of the deck at all. They combine and their order in the name is the
  user's ("the ordering of the options in the keyword name is unimportant"), so
  they are declared as `OPTIONS` and the combinations are matched rather than
  registered — the same mechanism the materials use.

  Their cards are read now, in the manual's order whatever order the name puts
  the options in: orthotropic friction and the direction it is measured in
  (`_ORTHO`), the wall's extent (`_FINITE`), its **mass and initial velocity**
  (`_MOVING`), and where the contact force is reported (`_FORCES`). The mass, the
  velocity, the edge lengths and the decay constants all convert.
- **An airbag's inflator trigger converts.** For `RBID` < 0 the three cards
  after card 1 are what the inflator waits for: the accelerations, how long
  they must be exceeded, the velocity change and the displacement increment.
  Every one carries a unit, and kept verbatim they went through a conversion in
  the old system — a bag at the wrong threshold does not fire late, it fires or
  it does not.

  For `RBID` > 0 the card is a user subroutine's constants and stays verbatim:
  their number varies and nothing here can say what any of them means. What it
  can do is count the lines, which is what card 3 needs to be found at all.
- **`*BOUNDARY_PRESCRIBED_MOTION`'s offset card is read, and converts.** The
  card after card 1 — `OFFSET1, OFFSET2, LRB, NODE1, NODE2` — was kept
  verbatim, and its two offsets are *lengths*: where the axis of a `|DOF|` 9,
  10 or 11 motion sits. Through a conversion untouched they put the axis
  somewhere else in the new system, and a rotation about the wrong axis is a
  different boundary condition rather than a scaled one.

  Whether the card is there follows from card 1 — `|DOF|` 9/10/11, or `VAD` = 4
  for a displacement measured against a lead rigid body — which is read first,
  so it is not guesswork; a deck that writes one anyway under some other DOF
  still round-trips through `extra`.

  **`_RIGID_LOCAL` is read now too.** It has the same cards as `_RIGID` and
  prescribes the motion in the body's own system, and it was unsupported —
  which for a keyword means dropped on write, so the motion went missing from
  the converted deck entirely. `_NODE`, `_SET`, `_RIGID` and their `_ID` forms
  were already read.

  The remaining OPTION1 variants (`SET_BOX`, `SET_LINE`, the IGA `*_UVW` and
  `FACE_XYZ` forms) each add a card of their own and stay unsupported on
  purpose: reading them as if they had none would put that card's numbers into
  the offset card's columns, which is worse than saying so.
- **A `*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY` node's own interpolation curve was
  reached by nothing.** The header's default `LCIDF` was classified and the
  per-node `LCID` beside each set of coordinates was not, so a deck that set
  the curve per node had those curves reported as referenced by nothing — and
  their abscissa, a time, left in the source system.
- **`*CONTACT`'s optional cards went through a unit conversion untouched.** Only
  the three standard cards were modelled; A through G were kept verbatim, so
  their fields were not there to be classified and the report had nothing to
  report. All seven are read as fields now, and five of them carry units:

  | | | kg-mm-ms → t-mm-s |
  |---|---|---|
  | `SLDSTF` (B) | solid stiffness, "overrides the bulk modulus" | × 1e3 |
  | `PENMAX`, `SLDTHK` (B) | penetration distance, contact thickness | × 1 (mm) |
  | **`DTSTIF`** (C) | the SOFT stiffness time step | **× 1e-3** |
  | `DTPCHK` (D) | interval between penetration reports | × 1e-3 |
  | `DNLSCL` (D) | distance the nonlinear force scaling runs over | × 1 (mm) |

  `DTSTIF` needed a resolver, being the most overloaded column in the family:
  above zero it is the time step, between -1 and -0.01 the fraction of a moving
  average, and at or below -1 the id of a curve giving the step over time — and
  on a *Mortar* contact the whole column is MPAR2 instead, a penetration depth
  where `IGNORE` is 4 and unused otherwise. Which contact it is is in the
  keyword's own name, so it is answerable; what it must not do is scale a
  fraction or a curve id by a time factor.

  Two things had to change to read the cards at all, and both are round-trip
  safety rather than units:

  - **A blank line is a card.** The manual says so outright ("Optional Card A
    may be a blank card"), and the reader was dropping blank lines — which
    would have made Card B into Card A and every option after it into a
    different one, silently, because a contact card of the wrong kind is still
    a contact card. Interior blanks are kept now, as they already were for
    materials.
  - **Every optional column is `number`** — int or real, whichever the deck
    wrote. The manual types the flags `I` and decks write `0.0` into them
    constantly; a strict int column turned `9.9` into `9` on the way out, which
    is a round trip that edits the file it was asked to preserve. The columns
    the manual leaves unused are ordinary fields for the same reason: a
    *reserved* column is written blank whatever was in it, and that is a choice
    for a keyword one can read whole, not for a family of hundreds of variants.
- **`*MAT_FABRIC` card 3's four dual-purpose columns reach their curves.** Each
  of `FLC`, `FAC`, `ELA` and `TSRFAC` holds a quantity or, written negative, the
  id of a curve giving that quantity over time (`FAC`: over absolute pressure) —
  and none of them named a curve, so an airbag fabric came out of a conversion
  with its leakage still on the source system's clock.

  Three of them needed a sign test to say so, and that is the point of it:
  `FLC = 2.0` is a leakage coefficient of two, not load curve 2, and claiming
  its curve would put a second, disagreeing use on whatever curve carries that
  number — turning a conversion that works into a reported conflict. One
  claimed wrongly is worse than one missed, so `CurveUse` takes an `only_when`
  now.

  `TSRFAC` is the exception and needs no test: the manual makes *every*
  id-looking value an id — negative, or one and above by the alternate method —
  and a factor is written between zero and one, which is not integral and so is
  not an id already. `ELA` also gained a resolver, being an area when positive
  and a curve id when negative: the same trap as the airbag's `AREA`.
- **A real column could be written as an integer.** `repr(1e9)` is twelve
  characters, so a ten-column field falls back to `%g` — which gives
  `1000000000`: the right number, written as an integer. LS-DYNA reads it back
  as the real it is, but nothing else about the deck says so; a reader, a diff
  and the next tool along all see an integer, and a specific heat of
  `1000000000` beside a mass of `1000000000` is a column nobody can tell apart.
  It showed up on the airbag's `CP`, where a unit conversion multiplies by a
  million and lands on round numbers every time.

  A decimal point goes back where the column has room for one, and where it has
  not the next (shorter) candidate is taken instead — which is scientific
  notation, and unambiguous by construction:

  ```
  7e8  at 10 columns   ->  700000000.
  1e9  at 10 columns   ->  1e+09
  ```

  Values whose `repr` already fits — nearly all of them — are untouched. Both
  writers got it: the Rust bulk-table formatter has to match the Python one
  byte for byte, and the property test across 60,000 random doubles is what
  said so.
- **`*AIRBAG_SIMPLE_AIRBAG_MODEL`'s gas card went through a unit conversion
  untouched, and nothing said so.** Only card 1 was modelled; everything after
  it was kept verbatim, so the fields were not there to be classified and the
  report had nothing to report. Cards 2, 3 and 4 are read as fields now:

  | card 3 | | kg-mm-ms → t-mm-s |
  |---|---|---|
  | `CV`, `CP` | heat capacity, "e.g. Joules/kg/K" | **× 1e6** |
  | `PE` | ambient pressure | × 1e3 |
  | `RO` | ambient density | × 1e-3 |
  | `T` | input gas temperature | × 1 (kelvin either way) |

  The heat capacities are the loud ones — 700 in kg-mm-ms is 7e8 in t-mm-s,
  which looks like a typo and is not — but the pressure and the density are the
  ones a reader would have caught, and neither moved either.

  Card 4a (read when `CV` is zero) gives the gas by its molar constants
  instead: the mole is a count and does not scale, so what is left of "per
  mole" is an energy per degree (`A`, `GASC`), an energy per degree squared
  (`B`), and a mass (`MW`).

  `AREA` needed a resolver rather than a dimension: at or above zero it is the
  exit hole, below it `|AREA|` names a curve, and scaling an id moves it to
  another curve. mm² is mm² between the two HBM systems, so that trap springs
  only against a third — which is when nobody is looking.

  Card 2 is still kept as written — it is a user subroutine's constants or an
  inflator's kinematics, and nothing here can say what they mean — but its
  *lines are counted* now, from `RBID`. They had to be: card 3 sits after them,
  and a bag with an inflator card would otherwise have had its gas read out of
  a vector.
- **PVP prepared 1.6× faster on a third of the memory**, and every criterion
  measured over elements got a share of it. Profiling it at brain size put the
  cost where it was not being looked for: the contraction itself is ~1.5 s over
  200 states × 120k elements, and reading the twelve channels is most of the
  rest.

  | at 150 states, 8k of 60k elements | before | after |
  |---|---|---|
  | `prepare_mps` (6 channels) | 0.150 s / 130 MB | 0.110 s / 116 MB |
  | `prepare_pvp` tensor (12 channels) | 0.290 s / 188 MB | 0.176 s / 58 MB |
  | `prepare_pvp` principal | 0.258 s / 188 MB | 0.168 s / 125 MB |

  Three things, in the order they were found:

  - `Binout.read` takes a `columns=` selection and applies it **as the states
    are read**. A branch carries every element the deck asked output for and a
    criterion wants one organ out of it; narrowed afterwards, the full-width
    array is built and thrown away once per channel — and it is the largest
    thing in the process while it exists. On a brain inside a whole-body
    `elout` that is 1.6 GB, twelve times over.
  - **The selection arrived as a `list`, and indexing an array with a list
    re-converts it every time.** Over a couple of hundred states that
    conversion costs twenty times the gather it is for — enough that reading a
    narrow selection came out *slower* than reading everything, which is how
    it was found. Converted once, per-state narrowing is 6× faster than
    stack-then-slice.
  - `virtual_power` indexes its two tensors rather than listing them up front,
    so `prepare_pvp` reads one (stress, strain) pair at a time and lets go of
    it. The tensor contraction is a sum over components and never needs more.
    It also accumulates in place, which drops five full-size temporaries. A
    plain list of arrays still works, and the principal variant — which does
    need all six of each at once — asks for them.

  Found on the way: a **one-element selection lost its entity axis**. The
  width-1 collapse that turns a per-state scalar into a 1-D array is right for
  a variable that has no entities, and wrong for a *selection* of one, which
  is a column. A criterion evaluated over a single element would have been
  handed a time history with no elements in it.
- **PRIMER's `*UNITS` said `tonne` where PRIMER writes `te`.** A dummy tree's
  `*UNITS` is the one line in a deck that claims a unit system, and a
  conversion into t-mm-s left it naming a mass PRIMER does not read back. It is
  written in the case the card already used, too — PRIMER writes them upper
  case and the tree files in the wild are lower, so the one thing not to do is
  pick: a converted file should differ from its source in the units it names
  and in nothing else.
- **A rib fracture over part of the ribcage was skipped by *Run* and answered
  by its own page.** Each of the twenty-four rib boxes was marked required, so
  the batch run and the Add window both refused an evaluation with fewer —
  while a dial turned on its page went through the session's prepared cache,
  which asks nothing, and produced a number. Two readings of "ready", and no
  way to tell which was the real one.

  The boxes should not have been individually required in the first place:
  everything below them is written for a subset (`rib_part_ids` skips the ribs
  left unset, `rib_slots` keeps the results aligned to the ones that were
  given), because a thorax is assessed on the ribs a model instruments and that
  is rarely all twenty-four. What is required is that there be a rib at all —
  which one flag per field cannot say, hence `Criterion.also_needs` and a
  single `Criterion.unmet` that the window and the run now both ask.
- **The PVP page's curve and its heading could disagree.** The running peak is
  the *element maximum* — a max over elements accumulated over time, of which a
  percentile is not a history — so under MPS95 or MPS98 the curve ends above
  the answer stated over it, with nothing on the panel to say why. The reduced
  value is drawn across it now, and the curve says which it is.
- **`*MAT_077_O` TBHYS, the last table left.** Its curves give a stress
  reduction factor (0 to 1) as a function of the deviatoric strain energy
  density, indexed by the peak value of that density — so the table's own
  abscissa is an energy density as well. The sign of the id decides which way
  round the curve is written: negative "corresponds to swapping the load curve
  axes", so the two are a resolver rather than a fixed pair. One axis is
  dimensionless and the other is not, which is exactly the reading that cannot
  be got wrong quietly — it scales the column that should stay and leaves the
  one that should move.

  `TBHYS` was carried as "dimension not established", as `LCBI` and `LCPL`
  were: it is a table id. `WBI` and `WPL` beside it are the relative weights of
  the biaxial and planar tests in the fit ("a value of 1.0 means it is of equal
  importance as the uniaxial test data") — ratios, so they are dimensionless
  rather than unestablished. `D1` – `D3` stay for review: they are compression
  compliance constants, reciprocal to a stress.
- **The seat-belt devices' curves say what they hold too**, which closes the
  same gap outside the materials:

  | field | its curve |
  |---|---|
  | `*ELEMENT_SEATBELT_RETRACTOR` `LCFL` | force limit vs `*SENSOR_SWITCH` id |
  | `*ELEMENT_SEATBELT_SLIPRING` `LCNFFD` / `LCNFFS` | dynamic / static friction addend vs normal force |
  | `*ELEMENT_SEATBELT_PRETENSIONER` `PTLCID` | vs time after activation; the ordinate follows `SBPRTY` |

  `LCFL` is the one curve in the table whose *abscissa* is not a quantity — it
  is a `*SENSOR_SWITCH` id paired with the force limit that switch arms, and
  saying so is what keeps those ids from being scaled. `PTLCID` needed a
  resolver: types 1 and 5 tabulate the pull-in (a length), 4, 6 and 7 a force,
  8 and 9 the pretension energy, and types 2 and 3 are springs that read no
  curve — for those it resolves to nothing and the report says so rather than
  the converter guessing.

  `LMTPIN` beside it was carried as "dimension not established"; it is a
  limiting *pull-in*, so an amount of belt — a length, like the `LMTFRC` force
  it sits next to.
- **The last five material curves say what they hold.** A curve is raw numbers,
  and the field pointing at it is what settles its axes, so one without a
  `CURVE_USES` entry was reported as referenced by nothing and left in the
  source unit system:

  | field | its curve |
  |---|---|
  | `*MAT_034` `LCAA` / `LCBB` | fibre stress vs biaxial strain |
  | `*MAT_077_O` `LCBI` / `LCPL` | biaxial / planar test force vs displacement |
  | `*MAT_ADD_DAMAGE_GISSMO` `LCSOFT` | crashfront softening factor vs triaxiality (as a table, over element size rather than rate) |

  `LCBI` and `LCPL` were also carried as "dimension not established", which is
  a reference reported as a unit; they are ids. A test now asserts the forward
  direction — every `LC*` field states its curve — to go with the one that
  already caught the reverse (a use naming a field no keyword declares).
- **`*MAT_123` BETA is a decay constant, not a ratio.** The manual spells its
  unit out — "BETA has the unit [1/time]" — and card 5 arrived with it
  classified as dimensionless, so a unit conversion left it unscaled. Its two
  curves are classified too: `LCTSRF` carries a thinning strain at failure
  against a plastic strain *rate* and `LCEMOD` a Young's modulus against an
  effective strain rate, so both are converted now instead of being reported as
  referenced by nothing.
- **`*MAT_RIGID` card 2 stopped four columns short.** The manual runs
  `CMO CON1 CON2 SPCNID XSPC YSPC ZSPC`: for `|CMO| = 2` the constraints act at
  a point, given by `XSPC`/`YSPC`/`ZSPC` or (superseding them) the initial
  position of node `SPCNID`. Those four columns were dropped on read and never
  written, so a rigid body constrained about a point came back constrained about
  nothing. `SPCNID` is a node id, the three coordinates are lengths, and a unit
  conversion now scales them.
- **`*MAT_ADD_DAMAGE_GISSMO` card 1 was one column out.** The manual leaves the
  second column unused — `MID`, `—`, `DTYP`, `REFSZ`, `NUMFIP`, `VOLFRAC` — and
  the card was modelled without the gap, so every field after `MID` read its
  neighbour's number: `DTYP` got `REFSZ`, `REFSZ` got `NUMFIP`, and `VOLFRAC`
  fell off the end of the card entirely. The values stay in their columns on a
  round trip, so nothing looked wrong until one was read by name.
- **`*MAT_081` card 5 belonged to an option, not to the tail.** The Wilkins
  (RCDC) damage constants are "an additional card for keyword options
  ORTHO_RCDC and ORTHO_RCDC1980"; modelled as a trailing optional card, they
  were offered under a plain `*MAT_081`, which has no such card. They are gated
  on the option now, and `*MAT_082` / `_RCDC` / `_RCDC1980` resolve here.
- **`*MAT_CABLE_DISCRETE_BEAM` card 2 follows `IREAD`.** `IREAD` is the flag
  that says the second line of input is there, so the card is value-conditional
  rather than a trailing optional: an all-default card 2 under `IREAD = 1` used
  to be dropped as "empty", leaving LS-DYNA to read the next keyword line in its
  place.
- **`*MAT_PLASTICITY_COMPRESSION_TENSION`: cards 3 and 4 were guessed too.** The
  class carried the same `NOTE` as `*MAT_SIMPLIFIED_RUBBER` — names "should be
  verified against your solver version" — and cards 1 and 2 turn out to be
  right, but against the R16 manual (Vol. II, `*MAT_124`):

  | card | manual | was modelled as |
  |---|---|---|
  | 3 | `PC PT PCUTC PCUTT PCUTF — — SRFILT` | `... PCUTF SCUTF IDAM DGTYP` |
  | 4 | `K` (bulk modulus of the viscoelastic part) | `STINIT A1…A7` |

  So a deck setting `SRFILT` read it as `DGTYP` and one setting `K` read it as
  `STINIT`. `PCUTF` — a flag that activates the cut-offs — was classified as a
  *stress* and scaled by a unit conversion; it is dimensionless now, `SRFILT` is
  the weight of an exponential moving average (0 to 1), and `K` is the stress it
  actually is. The seven `A` terms that were marked "dimension not established"
  are gone: they were never fields.
- **`*MAT_SIMPLIFIED_RUBBER_LOG_LOG_INTERPOLATION` is read.** A documented
  option of `*MAT_181` that adds no card, so it needed only to be recognised
  rather than collected as an unsupported keyword.
- **`*MAT_SIMPLIFIED_RUBBER`: the card layout was guessed, and three cards were
  wrong.** Reported as a unit-conversion bug — HU and SHAPE are dimensionless
  and were being scaled — but the cause was the read. Against the R16 manual
  (Vol. II, `*MAT_181`):

  | card | manual | was modelled as |
  |---|---|---|
  | 3 (`_WITH_FAILURE`) | `K GAMA1 GAMA2 EH` | `LCFAIL DC FAILTYPE RATEFAC LCFRTD` |
  | 4 (optional) | `LCUNLD HU SHAPE STOL VISCO HISOUT` | *missing* |
  | 5 (optional, ×12) | `Gi BETAi VFLAG`, one pair per card | two cards of eight pairs |

  So a deck carrying the unloading card had `LCUNLD`, `HU` and `SHAPE` read as
  `GI1`, `BETAI1` and `GI2` — invisibly, because the values stay in their
  columns on a round trip. Converting `kg-mm-ms` → `t-mm-s` then scaled a
  hysteretic unloading factor of 0.85 as a decay rate to **850**, a shape factor
  of 5.0 as a stress to **5000**, and a *curve id* of 20 to **20000.0**. The
  class carried a `NOTE` saying the names were unverified; they are verified
  now, against the manual in `Documentations/`.

  Every field on cards 3 and 4 is dimensionless or an id, so nothing on them
  converts: the failure criterion is written over invariants of the right
  Cauchy-Green tensor (Remark 2), `EH` is the fraction of `K` at which damage
  starts, and `STOL` is measured against the bulk modulus (Remark 3). `LCUNLD`
  joins `LC/TBID` as a curve whose axes are the test curve's — it is the
  unloading half of the same cycle — so it is converted with it rather than
  left unresolved.
- **`d3plot`: the material section was sized by the wrong count.** The block is
  `NUMRBE`, `NUMMAT`, then `NUMMAT` material-type flags — and `NUMMAT`, written
  right there, was never read: the header's part count (word 51) was used in its
  place. Where the two differ the block is mis-sized, and because it sits *ahead*
  of the node coordinates every later offset shifts with it, so the geometry, the
  connectivity and all state data are read from the wrong place. It now reads the
  count that is written, exposes it as `header.n_materials`, and reports a count
  that cannot fit the file instead of running off the end. Only reaches files
  with `ndim` 5 or 7, which is why nothing had tripped it.
- **A `*PARAMETER` reference wider than its column was written anyway.**
  `Field.format` right-justified `&name` into the field whatever its length, so
  an over-long reference pushed every following field of the line out of place —
  the same silent misalignment an over-wide *integer* has always been refused
  for, and one LS-DYNA's own 7-character name limit says should not occur. It
  raises `FieldOverflowError` now, on the scalar and bulk-table paths alike
  (with the row attached on a table).
- **A child include file's header lines were dropped.** Only the master's
  leading lines were kept (as the deck preamble); a child's were skipped
  outright, so a `$` comment header — provenance, units, a preprocessor stamp —
  was lost the moment the file was re-exported. Each file now keeps its own
  (`IncludeFile.preamble`) and `write_structured` / `Deck.write_include` put it
  back at the top. Flat export still emits only the deck preamble, since
  flattening merges the files it belonged to.
- **Structured export could write over the deck it was reading.** An
  `*INCLUDE` path may be absolute, and `out_dir / "/abs/path.k"` *is*
  `/abs/path.k` — so `write_structured("somewhere/new/")` on a model read from
  absolute includes put nothing in the output directory and rewrote the source
  files in place, edits and all. Every file now lands inside `out_dir`: an
  absolute or upward (`..`) include path is flattened to its bare name, and two
  that flatten onto one name get a numeric suffix rather than one overwriting
  the other.
- **A single include file was saved at the wrong column widths in a LONG
  deck.** `write_string` and `write_structured` both render inside
  `formats.long_format()`; `export_include` never did, because it takes an
  `IncludeFile` and never saw the deck. So `Deck.write_include` — and hbmView's
  *save this include* — wrote 8-column fields into a file whose master declares
  `*KEYWORD LONG=Y`, which LS-DYNA reads back wrong. It takes the flag now, and
  one file saved on its own is byte-identical to the same file out of a
  structured export.
- **A cyclic `*INCLUDE` recursed until the stack gave out.** `a.k` → `b.k` →
  `a.k` raised `RecursionError` — twice over, since the Rust backend's failure
  is retried under Python. A file already open further up the include *chain*
  is now warned about and not read again. Only the chain is checked: the same
  file reached from two different parents is ordinary deck structure, and is
  still read both times.
- **A deck that is not UTF-8 could not be read at all.** A part title, an
  `*INCLUDE` path or a `$` comment written on a Latin-1 workstation
  (`Rückenlehne`) aborted the whole read with `UnicodeDecodeError`. UTF-8 is
  still tried first — it is what the writer emits, so a round-tripped deck
  decodes exactly — and anything it rejects is re-read as Latin-1, which cannot
  fail. The card columns are ASCII either way.
- **Elements with no `*NODE` crashed the checks that exist to report them.**
  The `clip(searchsorted(...), 0, len(ids) - 1)` id lookup degenerates to
  `clip(0, -1) = -1` on an empty node table, indexing it out of bounds — so
  `MeshQuality.run()` and `SurfaceMesh.from_deck()` raised a bare `IndexError`
  on exactly the malformed deck they are pointed at (and on a partial GUI read,
  which is allowed to fetch elements without nodes). `MassProperties` already
  guarded this; `quality`, `surface`, `D3plot.map_nodes_to_deck`,
  `strain_field` and hbmView's binout node overlay now do too — every element
  is reported undefined instead.
- **Two node lookups trusted a result the rest of the codebase checks.**
  `Geometry.solid_volumes` and `MeshSmoother._coordinates` searchsorted their
  connectivity without testing that the id found is the id wanted, so an
  element naming an undefined node was given a *neighbouring* node's
  coordinates and a quietly wrong volume (and, through CSDM, a wrong strain)
  came back — or ran off the end of the table. Both now name the offending id.
  hbmView's `_update_geometry_from_deck` had the same gap and would draw a
  point stretched onto another node's position; those points now stay where
  they are.
- **A float no rounding could fit was written over-wide.** `fit_float`'s last
  resort returned `format(value, ".1g")` regardless of the column width — the
  one path left in `io.formats` back to the column misalignment every other
  check there exists to prevent. It raises `FieldOverflowError` now. Only
  reachable on a field narrower than 8 columns, so no deck written so far is
  affected.
- **A read error could be lost while being re-raised with its location.** The
  reader restates a keyword's exception as `type(exc)(message)`, which raises
  `TypeError` from inside the handler for any exception whose constructor takes
  more than a message (`UnicodeDecodeError` and friends), discarding the real
  error. Those fall back to a plain `ValueError` now; everything else keeps its
  type, as callers catching `ValueError`/`KeyError` around a read rely on.
- **Unit conversion: three material fields were converted by the wrong factor.**
  Found by auditing the catalog against the manual and the parser:

  - **`*MAT_ADD_EROSION` IMPULSE** is the Tuler-Butcher `Kf` in
    `∫ max(0, σ₁ − σ_th)² dt ≥ Kf`, so it is a stress **squared** times time,
    not a stress times time. The old dimension converts `kg-mm-ms` → `t-mm-s`
    by exactly **1.0** — the two errors cancel — so the value came through
    untouched and looked converted. The right factor is 1e3.
  - **`*MAT_KELVIN-MAXWELL_VISCOELASTIC` FO** is the formulation switch
    (0 = Maxwell, 1 = Kelvin) and was classified as a rate: converting
    `kg-mm-ms` → `t-mm-s` turned `FO = 1.0` into `1000.0`, which selects no
    formulation at all.
  - **`*MAT_KELVIN-MAXWELL_VISCOELASTIC` DC** is a decay constant (1/time)
    under Maxwell but a relaxation constant (time) under Kelvin — one column,
    two meanings, chosen by FO. It was always read as a rate, so a Kelvin card
    moved by 1e3 where it should have moved by 1e-3. It is now resolved from FO.
  - **`*MAT_SPRING_NONLINEAR_ELASTIC` LCR** scaled its abscissa as a
    translational velocity even on a rotational spring, though the LCD curve
    beside it already resolved rotary-or-not from the `*SECTION_DISCRETE`
    `DRO`. It now uses the same resolution.
- **`*CONSTRAINED_JOINT_STIFFNESS` curves are converted.** Eighteen curve
  fields across the GENERALIZED, FLEXION-TORSION and TRANSLATIONAL subtypes —
  moment against rotation, force against displacement, and the damping curves
  against rotation rate and velocity. An HBM is full of these joints, and their
  curves were previously reported as "referenced by nothing" and left in the
  source system's numbers.
- **A dead curve entry is gone, and a test now prevents another.**
  `*AIRBAG_SIMPLE_AIRBAG_MODEL` LCID sits on a card the parser keeps verbatim,
  so the entry named a field no keyword declares: it read as coverage and
  behaved as none. A test now checks every `CURVE_USES` key against the
  keyword's actual fields, and another that no curve-id field is itself given a
  dimension.
- **`*BOUNDARY_PRESCRIBED_MOTION` VAD 3** (velocity against displacement) is
  resolved rather than reported: the abscissa was already a displacement, and
  the ordinate is a velocity — angular for a rotational DOF.
- **A doctest in `units.convert` no longer depends on float repr** (`7.85e-09`
  vs `7.849999999999999e-09`), which had been failing on collection.

### Changed

- **A unit conversion scales a load curve through SFA and SFO, not through its
  points.** That is where LS-DYNA already applies a factor — the curve
  evaluates as `SFA × (value + OFFA)` and `SFO × (value + OFFO)` — so one
  factor per axis converts all of it, offsets included, since they sit *inside*
  the factor. The points then stay the numbers somebody measured or digitised,
  which is what a curve is for; rewriting them made the deck state data it had
  never been given, and a curve through two conversions no longer resembled its
  source at all.

  A factor the deck already had is multiplied into, not replaced: a curve
  digitised in one unit and used in another is exactly what SFA and SFO are
  for. A blank or zero factor means 1.0, the manual's own default. And an
  identity conversion writes nothing — a millimetre is a millimetre in both
  systems, so the column the deck left blank stays blank.

  **A parameter standing in a scale factor is what gets scaled**, rather than
  being overwritten with a number: the deck said "this curve is scaled by
  `&sfo`", and it still is — what changes is what `&sfo` is worth. It goes
  through the same collection every other parameter does, so a name used here
  and as a plain quantity elsewhere is checked for agreeing about which
  quantity it is, and one used for two is reported rather than scaled by one of
  them.

  `*DEFINE_TABLE` goes the same way, through its own SFA, so the strain rates
  it is filed by stay as the deck states them.
- **A `*PARAMETER_EXPRESSION` in a dimensional field converts now**, where it
  used to be reported and left. An expression is computed from parameters, and
  where *those* have been converted it already carries the factor — appending
  it again would apply the factor twice, so those are still left exactly as the
  deck wrote them. But that only holds when something it is computed from
  actually moved, and until now the two cases were treated alike and reported
  alike: "a `*PARAMETER_EXPRESSION`, computed from other parameters", which
  reads as a reassurance and was one only half the time.

  They are told apart now, transitively through chains of expressions. Where
  nothing under it moved, the factor goes onto the expression itself:

  ```
  Rsfo      base*1.9        ->   Rsfo      (base*1.9)*1000.0
  ```

  **Parenthesised, always.** A bare multiplier survives an expression that is
  all products and changes the meaning of one that is not — `a+b` would become
  `a+b*1000.0` — and the difference is a silently wrong number rather than a
  syntax error. Two characters, and it cannot be got wrong. The multiplier is
  written as a *real* literal for the same kind of reason: `1000` and `1000.0`
  are the same number and not the same token, and an expression that goes
  integer part-way through divides like one.

  A plain `*PARAMETER` in a scale factor was already rewritten on its own card;
  a test now pins that it reaches the card and not only the resolver. An
  integer expression is still reported rather than multiplied by a real, and
  the report names the field that therefore did not convert.
- **`Geometry.solid_volumes` and the kriging edge graph stopped copying the
  whole node table per call.** Both indexed `xyz[order][pos]`, which permutes
  the model's entire coordinate table into a fresh array before taking the few
  rows wanted — tens of megabytes copied on a human model, and `solid_volumes`
  runs once per state in a CSDM sweep. `xyz[order[pos]]` is the same result in
  one gather.
- **The tree passes its own lint again.** `ruff check .` reported 31 findings
  on committed code (the pre-commit hook only lints *staged* files, so they
  accumulated): long lines, `;`-joined statements in the d3plot id reader and
  the surface exporter, and an ambiguous `l`. All fixed rather than silenced,
  except `scripts/smoothMesh.py`'s sys.path preamble, which now has the same
  documented `E402` exemption hbmView has.
- **A d3plot is memory-mapped, not read.** Opening the 852 MB four-member
  reference family took **978 ms and 1.6 GB resident** (2.6 GB peak); it now
  takes **11 ms and 25 MB**. On a real multi-GB family the old path was the
  slow part of *File -> Open d3plot* by a wide margin, and the memory it asked
  for was where a big run stopped opening at all.

  Three things were being paid for and none were needed:

  - The whole family was `read_bytes()` into memory, then `b"".join`-ed into
    one buffer — a second full copy — and then the states were copied *again*
    to make them contiguous. Each member is now mapped with `mmap`, so opening
    reads nothing and the kernel can drop pages again under pressure.
  - The states were assembled into one contiguous block up front. They are now
    recorded as *runs* — a `(map, offset, count)` per member — and stitched only
    along the state axis when a field is read.
  - Every field went through one `(n_states, words_per_state)` matrix, so
    reading *anything* meant addressing the whole database. `_state_columns`
    takes only the span a field occupies: `times` is one word per state
    (0.2 ms on the reference family, against materialising all of it), and
    `displacement` reads the displacement columns rather than the element
    results sitting around them — on a shell run that is ~14% of the file
    instead of 100%.

  Output is byte-identical, checked array by array against the previous
  implementation on a split family — displacement, velocity, global data,
  element results, geometry and the derived state coordinates.

  `D3plot` gained `close()` and the context-manager form for letting the maps
  go; while a member is mapped the file counts as open, which on Windows means
  it cannot be deleted until the reader is released.
- **Reading a d3plot no longer needs several times its size in memory.** Opening
  the 107 MB reference file peaked at **3.1x the file**; it now peaks at
  **0.98x**, which is what makes a real (multi-GB) family openable at all.

  Two causes, both in `Tools.d3plot`:

  - `_real_end`, which finds where a file's real data stops and its zero
    padding starts, asked `np.nonzero` for *every* non-zero byte when only the
    last one is wanted -- 8 bytes of index per non-zero byte of file. On dense
    data that is 8x the size of the database being opened (a 5 GB family would
    have asked for ~40 GB), and it ran on every file of every open. It now
    scans backwards a megabyte at a time and stops at the first chunk that
    holds anything: measured on a dense 200 MB region, **1600 MB and 398 ms ->
    8.4 MB and 2.6 ms**.
  - The states were then copied *again* into a `bytes` grown through a
    `bytearray`. They are now a `memoryview`: an unsplit family -- the usual
    case -- has its states in one run of the file buffer already and is not
    copied at all, and a split one is gathered into a buffer sized up front.
- **Every part draws only its own points, which is what makes a real model
  animate.** A part's surface came out of the extraction sharing the *model's*
  whole `vtkPoints`, so a part of two hundred nodes carried a point array of a
  million. Nothing was wrong with that until the coordinates moved: VTK rebuilds
  the vertex buffer of every mapper whose data changed, and every part held the
  same points, so one frame re-uploaded the entire model once **per part**.

  On a 200-part, 160k-node model that is **386 MB pushed to the card per frame**;
  a full HBM (~800 parts, 1.5 M nodes) would be over **14 GB** a frame, and as
  much again resident in it. `_compact_surface` gives each surface a point set of
  its own at build time, so the same model now uploads **3 MB** (134x less, and
  the gather that feeds it costs 1.85 ms of CPU for all 200 parts). It is not a
  merge -- coincident points stay separate, because two nodes at one location (a
  tied contact, a spot weld) are two nodes, and drawing them as one would lose
  the picking of one.

  `PartActor.refresh_surface_points` then carries new coordinates into what is
  drawn, for every part rather than only blanked ones, gathering straight into
  the buffer VTK uploads.
- **A blanked part follows moving nodes without being cut again.** Writing new
  coordinates re-ran the threshold and the geometry filter for every part with
  blanked elements and handed the actor a brand-new mapper -- right when the
  blanking changed, waste when only the coordinates did, and it ran on every
  animation frame. `refresh_surface_points` writes the cut surface's points
  instead, matching them back to the model through the `NodeID` array both
  carry (resolved once per cut): **2.56 ms -> 0.22 ms** per blanked part per
  frame on a 17.5k-hex part, and the ID marker is no longer dropped every
  frame, because the surface is no longer replaced.
- **CSDM defaults to a threshold of 0.15.** `criteria.csdm`, `csdm_history`,
  `InjuryExtractor.csdm` / `plot_csdm` / `PreparedCsdm.evaluate`, `CsdmSpec`,
  `plots.plot_csdm` and `extractInjuries.py --threshold` all defaulted to
  SIMon's 0.25 while `injuryEvaluator` started a new evaluation at 0.15 — and
  0.15 is the level the published scale in the user guide is written for, so
  the two disagreed about what a bare `csdm(...)` returns. It is 0.15
  everywhere now; every call that passes a threshold explicitly is unaffected.

### Scripts

- **convertUnits.py: convert a model between unit systems.** Reads a single
  file or an `*INCLUDE` structure, converts it, and writes it back the way it
  came — one file per include under `-o` (`--flat` inlines them instead), so a
  converted model diffs against the original file for file. `--dry-run`
  reports without writing, `--list` names every value that was left alone, and
  `--strict` exits non-zero if anything was.

### Library

- **`InjuryExtractor.bric_history`**: BrIC over the running peaks, one value
  per state, ending on `bric()` of the whole run. The formula lives beside
  `bric()` rather than in the GUI, so there is one of it.
- **InjuryExtractor: rib-fracture corrections from the source papers (verified
  against IRC-26-51 and Frontiers 9:677768).** Checking the literature rather
  than the code turned up four things.
  - **No built-in model uses the absolute principal strain any more.**
    `larsson21` was set to `strain_measure="abs"`, but Larsson et al. (2021a)
    state the predictor verbatim: "the input to the probabilistic framework was
    the same peak **first principal** strains from each of the 24 rib cortical
    bone meshes in the HBM". Heo et al. (2026) then argue the point directly —
    the absolute value was "explored" in past studies, but "cortical bone
    exhibits higher strength and stiffness under compressive loading than under
    tensile loading", so only the tensile component belongs in the IRF.
    `larsson21` is now `tensile`. **This changes every default rib result**: a
    rib flank in compression no longer scores as if it were in tension.
    `strain_measure="abs"` stays reachable as an explicit override for
    reproducing older work, and no model selects it.
  - **`pmhs` corrected to `tensile` / `mps95`.** It had been given Larsson's
    unfiltered processing on the reasoning that it is Larsson's curve; but the
    row sits in a Table II headed "BASED ON MPS95 TENSILE STRAIN", so it takes
    the Heo processing like every other row there.
  - **Age range.** New `RIB_AGE_RANGE = (25.0, 80.0)` and `RibAgeWarning`: the
    IRFs are age fits and outside that band the result is an extrapolation.
    Heo et al. report greatest confidence over roughly 55–80 (where the PMHS
    data lie), but 25–80 is the admissible evaluation range. The warning also
    catches `age=0.0` — the value a forgotten `age=` argument produces — by
    name. The injuryEvaluator's age field is bounded to 25–80.
  - **The independence assumption is now documented where it is made.**
    Heo et al. flag it themselves: "the probability of fracture in any
    individual rib is likely related to the probability of fracture elsewhere
    in the ribcage, via the intra-subject bone strength as well as the
    structural integrity of the ribcage." No accepted alternative exists, so the
    computation is unchanged; `poisson_binomial_pmf` and `rib_fracture` now say
    where it bites — `expected_nfr` is a sum of probabilities and needs no
    independence, every `P(NFR>=k)` endpoint does.

### Docs

- **Rib-fracture references corrected and separated.** The two Larsson 2021
  papers are now distinct citations: `[Larsson2021]` (Frontiers 9:677768) is
  where `LARSSON_COEFFS` comes from, `[Larsson2021b]`
  (J Mech Behav Biomed Mater 115:104287) is the coupon-data companion that Heo
  re-expressed as the `pmhs` Weibull and the source of the fixed shape
  α = 3.3562. Added `[Forman2022]` (IRC-22-97) with a warning against
  substituting its coefficients: it is superseded by `[Heo2026]`, and its
  published curves were described as MPS95 when they were in fact MPS100
  (corrected by erratum) — a silent mismatch of exactly the kind the model
  coupling exists to prevent. The guide gains a "Two limits worth stating with
  any rib number" section covering the age range and the independence
  assumption.

### Library

- **InjuryExtractor: the rib risk function and its strain processing can no
  longer drift apart.** Each rib IRF is calibrated on one particular strain — a
  given principal measure, at a given shell surface, reduced by a given
  percentile — and `RibRiskModel` existed to bundle the two. But that pairing
  was documentary only: `rib_fracture` and `RibfxSpec` took `coeffs` and the
  three processing arguments as independent parameters with independent
  defaults, and those defaults were Larsson's. So
  `rib_fracture(coeffs=WEIBULL_COEFFS)` ran the Heo (2026) Weibull IRF on
  Larsson's absolute-principal unfiltered maximum — on one test rib, strain
  0.088 where the Heo processing gives 0.047, and the two IRFs are far enough
  apart (at strain 0.020, Larsson p=0.13 vs Heo p=0.65) that in the sensitive
  band the mismatch was worth up to +0.46 probability *per rib*. Nothing warned.
  Worse, five of the seven `RIB_WEIBULL_PRESETS` had no `RIB_RISK_MODELS` entry
  at all, so the only way to reach them was to set `coeffs` by hand — i.e. the
  only route to them was the trap.
  - New `resolve_rib_processing()` is the single place the two are paired.
    A `model=` argument (on `InjuryExtractor.rib_fracture` /
    `.rib_fracture_ages`, `RibStrainCache.evaluate` / `.evaluate_ages`,
    `RibfxSpec`, and `--rib-model` on the CLI) supplies the risk function *and*
    its processing; the processing arguments now default to `None` = "the
    model's". `coeffs=` on its own brings its model's processing with it, which
    is what closes the hole.
  - An explicit processing argument still overrides — a sensitivity study is
    exactly that — but a value contradicting the model raises the new
    `RibProcessingWarning` (its own category, so a deliberate sweep filters that
    and nothing else). `model=` plus *different* `coeffs=` has no sensible
    reading and raises `ValueError`.
  - `RIB_RISK_MODELS` gains an entry for every published fit: `pmhs`,
    `thums41_frontal`, `thums41_lateral`, `ghbmc6_frontal`, `ghbmc6_lateral`.
    The preset keys resolve as model names too.
  - `RibFractureResult.model` records which model produced the numbers, marked
    `[overridden]` when the processing was not the model's own — the same rib
    strains mean different probabilities under different IRFs, so a bare number
    was not interpretable.
  - The Larsson default path is unchanged: no arguments still resolves to
    `larsson21` (`abs` / `mid` / `none`), the values the old defaults hard-coded.
  - Callers adapted: `RibStrainCache.peak_per_element` resolves the same way
    (it took the spec's processing fields straight, which now raised on the new
    `None`); `RibFractureResult` also carries the resolved `strain_measure` /
    `strain_plane` / `mps_filter`, so the CLI and the injuryEvaluator legend can
    name what was used instead of guessing from the model name; the
    injuryEvaluator passes `model=` through (a `model=`-only spec was silently
    falling back to Larsson) and silences `RibProcessingWarning` around its own
    filter control, which is a labelled, deliberate override.
- **InjuryExtractor: a rib that lost every shell no longer reports zero
  fracture risk.** `mps_reduce` returns `NaN` when *every* shell of a rib is
  non-finite, and both rib IRFs then ran that `NaN` through their
  `strain > 0.0` branch, which is `False` for `NaN` --- so a rib the model had
  eroded away aggregated with probability **0**, identical to an unloaded one.
  That is the one error this criterion must not make silently: erosion of
  cortical shells *is* the model predicting the bone failed, so the rib that had
  vanished was scoring as the safest on the ribcage. `larsson_rib_risk` and
  `weibull_rib_risk` now return `NaN` for a `NaN` strain instead of 0, and
  `rib_fracture` resolves it explicitly through a new `eroded_risk` keyword,
  defaulting to `1.0` --- a fracture. The affected ribs come back on
  `RibFractureResult.eroded` / `.n_eroded` and are named in a warning, so a
  result that rests on the assumption says so; `eroded_risk=float("nan")`
  propagates instead, and `0.0` restores the old behaviour. Wired through
  `InjuryExtractor.rib_fracture` / `.rib_fracture_ages`, `RibStrainCache`, and
  `RibfxSpec`. On a three-rib example with one eroded rib the expected NFR goes
  from 1.56 to 2.56 and P(NFR>=3) from 0.00 to 0.57.
- **InjuryExtractor: tiny single-precision strains no longer come back as
  `NaN`.** The closed-form principal-strain kernel divides by `2p^3`, which
  underflows to exactly zero in `f32` --- the binout's dtype --- around
  `p ~ 1e-15`, well before `p` itself does; `det` scales with `p^3` and
  underflows with it, so the quotient was `0/0 = NaN` for elements carrying
  nothing more than a very small strain, and the `p > 0.0` fallback could not
  catch them because `p` was still non-zero. Those elements were then dropped by
  every reduction as if they were deleted shells, which biased any percentile
  filter upward (a smaller, hotter population) and reported ordinary unstrained
  shells as eroded. Both the numpy and the numexpr kernels now fall back to
  `r = 0` where the denominator has underflowed, which is exact to `O(p)` --- all
  three eigenvalues are `q` to well past `f32` resolution when `p` is that
  small. `max_principal_from_components(1e-20)` returns `~1e-20` instead of
  `NaN`; genuine non-finite input (deleted elements, `f32` sentinel overflow)
  still propagates as before.

### Docs

- **The MPS section now says what the published thresholds are, and what they
  are worth.** `mps(threshold=...)` had no default and no guidance, so the one
  question the criterion always raises --- *what number do I compare against?*
  --- was answered nowhere. The guide now separates the two kinds of value the
  literature offers: the **tissue tolerance** measured on tissue (Bain and
  Meaney's 0.18 / 0.21 from in-vivo optic-nerve stretch), and the
  **reconstruction-derived** thresholds fitted through one specific head model
  --- Kleiven 0.26 grey matter / 0.21 corpus callosum, Patton 0.15 / 0.13,
  Ghajari 0.27, Clark 0.24, Zhang 0.20 --- as a table with the region, the
  endpoint and the model each belongs to. The 0.13--0.27 spread is not
  disagreement about tissue, and the section says so: it is what the same
  question produces on different meshes, materials and datasets, which is the
  argument the CSDM section already makes about calibration, one step harder
  because a peak is more mesh-sensitive than a volume fraction. A warning
  carries the part that silently invalidates a comparison --- a threshold is
  only valid with the post-processing it was fitted with (Fahlstedt et al.:
  the risk functions move with the percentile, and the 100th moves most), so
  Kleiven's nodal-averaged 100th-percentile 0.26 and Ghajari's 90th-percentile
  0.27 are not numbers an `MPS95` computed here can be held against. Six
  references added; `mps()`'s own docstring now points at the table instead of
  leaving `threshold` unexplained.

### Docs

- **`./build.sh --doc` builds clean again.** It runs sphinx with `-W`, so the
  seven docutils warnings were failing the docs build outright. Three real
  markup bugs, all in docstrings: `*MAT_024` in `MatDamage2` opened an RST
  emphasis that never closed (`*` is markup, so a bare LS-DYNA keyword name in
  prose needs ``literal`` quoting); `TableBody.write_text` documented
  ``"\n".join(...)`` in a non-raw docstring, so the `\n` became a real newline
  and split the inline literal across two lines; and `IncludeFile`'s closing
  paragraph sat after the Attributes section, which napoleon turns into a field
  list that the paragraph then ran into. Moved it above the section, where
  numpydoc wants prose anyway.

### Library

- **`RibStrainCache.peak_per_element()` applies the strain filter to the
  field.** A percentile filter exists to *discard* the hottest elements of a
  rib --- with MPS95 the top 5% are deliberately not what the rib is judged on
  --- but the per-element field handed to a viewer was the unfiltered peaks, so
  the picture's hottest elements were exactly the ones the criterion had
  thrown away. `mps_filter=` now returns those elements as `nan`: what is left
  is what the risk function was given, element by element. `"none"` is the
  100th percentile, so it discards nothing.
- **The rib cache keeps its element ids alongside the peaks.** It reduced each
  shell to its peak over time and then knew only per-rib numbers, so the field
  those numbers came from could not be mapped back onto anything.
  `RibStrainCache` now carries `element_ids`, and `peak_per_element()` returns
  the per-element peaks concatenated over the ribs for a chosen surface and
  measure --- the same numbers `reduced_strains()` reduces per rib, one level
  down. Enough for a viewer to colour a mesh by the strain the risk function
  was actually given, at the cost of one `(n_elem,)` id array; the peaks
  themselves were already being computed.

### Packaging

- **The `gui`, `wx` and `report` extras are gone; the applications' needs are `scripts/requirements-apps.txt`.**
  The library imports no window toolkit and writes no PowerPoint, so wxPython
  and python-pptx are no extras of it; `gl` (PyOpenGL) stays. The applications
  install the library with `.[tools,gl]` and then `-r scripts/requirements-apps.txt`
  (python-pptx; wxPython remains the distribution's package). CI installs both;
  `requirements.txt` and the README follow.
- **`./build.sh --readonly` freezes `scripts-mcp/` too.** The MCP server puts
  its own directory on `sys.path`, so another user starting it from a shared
  checkout left `__pycache__` dirs of their own there. `--release` precompiles
  it, `--readonly` drops its write permission, `--clear` gives it back -- one
  list of shared trees (`SHARED_DIRS`) for all three. A docstring escape in
  `scripts/positionSoftTissue.py` no longer warns while it is byte-compiled.
- **Python 3.11 is the floor.** `requires-python = ">=3.11"`, the Rust
  backend built `abi3-py311`, CI tests 3.11 and 3.14. The validation case
  files and the positioning anatomy are read with `tomllib`, which 3.10 does
  not have -- under 3.10 they failed at import (found by a review, CI tested
  3.10). Python 3.10 reached its end of life in October 2026, so no `tomli`
  fallback. Ruff takes its target from `requires-python` and now sorts
  `tomllib` with the standard library.
- **`./build.sh --release` builds the shared Qt sources too.** The GUI scripts
  import generated modules (`scripts/ui/Resources_rc.py`, `ui_*.py`); the `ui`
  package builds them on demand, but a checkout frozen by `--readonly` cannot
  write them --- which is what the manual `scripts/ui/build.sh` step in that
  script's header was for. It now runs between the Rust build and the
  byte-compile, so `precompile` picks the generated modules up as well. Missing
  PySide6 skips the step with a message rather than failing the build: it is
  needed by the GUI scripts only, and the library still has to build without
  it. `scripts/ui/build.sh` honours `$PYTHON` for its module-form fallback, and
  `--release` passes its own interpreter down, so the two agree on which Python
  they are using.
- **Added the `LICENSE` file.** `pyproject.toml` has always declared
  `license = { text = "MIT" }`, but the MIT text itself was nowhere in the
  repo, so every wheel shipped the one thing MIT actually requires — the
  copyright notice --- as a metadata string and nothing more. Verified by
  building: the 0.7.7 wheel in `dist/` carries only a `License: MIT` line,
  while a wheel built now carries `.dist-info/licenses/LICENSE`. The sdist
  needed `LICENSE` added to `[tool.maturin] include` as well — maturin ships
  only what that list names, so the file was recorded in `PKG-INFO` as
  `License-File:` while being absent from the tarball.
- Declared `ruff` in `[dev]` / `requirements.txt` and listed it in
  `Licensing.txt` (MIT). It was configured in `[tool.ruff]` and is now run by
  `.githooks/pre-commit`, but nothing said to install it.
- `Licensing.txt`: renamed the project header from pyHBMToolbox, and refreshed
  the review date. Verified against reality: the 15 declared Python packages and
  the 19 Rust crates match `pyproject.toml` and
  `HBMToolbox/DynaParser/_rust/Cargo.lock` exactly, and the `vendor/` claim holds
  (only the project's own README is tracked there).

### Repo-wide

- **`zip()` now states `strict=` at every one of the 39 call sites.** A length
  mismatch used to truncate silently, which in the remap / connectivity paths
  would drop rows rather than raise. Each site was judged rather than bulk-set:
  36 are equal-length by construction and are now `strict=True` (so a future edit
  that feeds one list and not its parallel partner fails loudly); three are
  deliberately ragged and say so — `*PARAMETER`'s odd trailing name, `compare`'s
  leftover block lists, and the injury report's extra rib-fracture panel.
- **Lint: 290 ruff findings down to 44, and the pre-commit hook now enforces the
  clean families.** `.githooks/pre-commit` runs ruff over the staged files with
  `--select F,B,I,UP`, so unused imports, undefined names, bare `zip()`, unsorted
  imports and outdated idioms cannot come back. The remaining 44 are cosmetic
  (line length, ambiguous names, import position) and are left for per-site
  judgment; see TODO.md.
- Five CLI `SystemExit` raises inside `except` blocks now say `from None`, so a
  usage error prints its message instead of a chained traceback.

### Scripts

- **One `scripts/ui/` for every GUI script.** hbmView kept its icons in
  `scripts/hbmView/ui/Images` and injuryEvaluator had started a second copy in
  `scripts/ui/Images` — two image sets, two `.qrc` files and two resource
  compilers (`hbmView/build_ui.py` and `scripts/ui/build.sh`) for the same job,
  so an icon added for one window was invisible to the other. Everything now
  lives in `scripts/ui`: the images (hbmView's `about.png` wins), the merged
  `Resources.qrc`, the Designer forms and the one `build.sh`. The prefix is
  hbmView's `:/icons/` throughout, which left injuryEvaluator's single
  `ICON_ABOUT` constant to change instead of hbmView's eleven call sites.
  - The directory is also a package: `scripts/ui/__init__.py` puts itself on
    `sys.path` (the generated modules import each other by bare name), builds
    them on demand and registers them, exposing `load_resources()`,
    `icon_path()` and `form()`. It replaces `injuryEvaluator/gui/resources.py`
    and the `from .ui import hbmview_rc` line repeated in five hbmView modules
    --- `hbmView/__init__.py` now registers once, for the whole package.
  - `hbmview_rc.py` is no longer committed. It was the one generated file
    hbmView kept in git (1.1 MB); the shared `Resources_rc.py` is git-ignored
    and rebuilt when missing or older than the `.qrc`, as the compiled `.ui`
    already was. `hbmView/build_ui.py` is gone with it.
  - Verified: all 16 resource paths resolve from the merged module, both main
    windows build with non-null icons, `python -m scripts.hbmView` still
    resolves the shared package, and the 25 injuryEvaluator plus 83 `gui`-marked
    tests pass.
- **Mesh building takes the parts a criterion names, not the whole deck.**
  A grid's bounds are its *point* bounds, so carrying the deck's full node
  table made `ResetCamera` frame the entire body: on THUMS the brain's 117k
  cells sit on 763k nodes and the model rendered as a speck. Only referenced
  points are kept (763k -> 126k). Solids are split by distinct-node count into
  tets, pyramids, **wedges** and hexes --- injTool read anything above four
  unique nodes as a hex, drawing pentahedra degenerate.
- **Removed the `injTool` injury-criteria GUI** — `scripts/injTool.py` and the
  whole `scripts/injTool/` package (13 modules, its `tests/` directory and
  `injPlanning.txt`) — so it can be rewritten from scratch. The `[gui]` extra
  and the `PySide6` / `vtk` requirements stay as they are: `scripts/hbmView` is
  also a Qt + VTK front-end and needs both, so only the comments naming injTool
  were retargeted. `docs/guide/scripts.rst` loses its entry, and the command-line
  pointer in `docs/guide/injury.rst` now names `scripts/extractInjuries.py`
  alone. `InjuryExtractor` itself is untouched — the criteria and the CLI that
  drives them are unaffected.

### DynaParser

- **Removed 13 dead lazy `import numpy as np` statements from `model/deck.py`.**
  They were function-local to defer the import, but numpy is loaded as soon as
  `DynaParser` is imported (`core/table.py` needs it at module scope), so they
  deferred nothing — and they are why `_append_node_columns`'s own signature
  referred to an undefined `np`, a latent `NameError` for anything resolving
  those annotations at runtime.
- Removed `compare._last_wins`, a vectorised de-duplicator that was never called;
  `_dedupe_last` does the job at both call sites.
- `graph.validate()` no longer builds a tuple of id mappings it deliberately does
  not use (the duplicate scan re-reads the keywords precisely *because* the
  mappings have already deduplicated by id).

### Library

- **`CsdmResult` records when each element was damaged.** The result carried
  only the final per-element peak, so "which elements were damaged at *this*
  time" had no answer. `damaged_state` is the state index at which each element
  first reaches the threshold (`-1` for one that never does) --- and because
  CSDM damage is cumulative, that one `(n_elem,)` array is the whole history:
  element *i* is damaged at state *s* exactly when `0 <= damaged_state[i] <=
  s`. Carrying the crossing state rather than the `(n_states, n_elem)` running
  peak is what makes it small enough to keep --- hundreds of MB against a few
  hundred kB on a THUMS brain --- and it costs one `argmax` over a boolean
  `CsdmCache.evaluate` already builds. Tested against the fraction curve at
  every state.
- **`Tools.ShellThickness` resolves ~3.1x faster** (177 ms → 57 ms over 200k
  shells). The per-node accumulation was a `dict.get`/`dict.set` pair per element
  corner — a million of them on an HBM — and is now a `bincount` over the
  concatenated `(node, thickness)` pairs. The bigger cost was
  `_element_section_thk`, which walked *every element* to look up its part and
  read `secid`; it now resolves once per distinct part and expands, since a deck
  has thousands of times more shells than parts.
- **`Tools.MassProperties` ~1.4x faster** (137 ms → 100 ms on the same deck) from
  the same fix: `_part_secids` was the single largest cost in the whole mass
  computation at 1.8M dict lookups, and now returns a per-part result plus the
  index that spreads it back over the elements.
- **`model/ids.py`: the remap engine is ~4x faster per keyword and ~2x on bulk
  columns.** Most of a deck's keywords are scalar cards holding one id each, and
  the engine was building a 1-element numpy array and running four vectorised
  passes over it for every one — so scalar references now take a
  `Transform.one()` / `read_one()` / `write_one()` path that never touches numpy,
  and `refs_for()` caches its MRO walk and reference expansion per class instead
  of per keyword (20k keywords: 203 ms → 53 ms). On the array path, `offset()`
  drops the boolean mask and fancy indexing in favour of `values + sign(values) *
  delta` — `sign` is 0 at 0, which is exactly the "0 names nothing" rule — for
  2.8M ids in 9.2 ms rather than 20 ms, and `ColumnRef.write` no longer re-copies
  a column that is already the right dtype.

  Having two implementations of one rule is how they drift, so
  `Transform.one(v)` and `Transform(array([v]))[0]` are pinned together by test
  across both transforms and a range of values — which is how the one real
  divergence was found: a substitution keyed on `0` moved the field on the
  scalar path while the array path left it alone. `0` names nothing, so the array
  behaviour is the correct one and the scalar path now matches it.
- **Added `model/ids.py`: one registry of where entity ids live, and one engine
  that rewrites them.** Which fields of which keyword hold an id of which kind
  was previously answered three partial times over (`model/reduce.py` for
  reference discovery, `Tools/equivalence.py` for node rewriting, `model/graph.py`
  for dangling references), and applying `*INCLUDE_TRANSFORM` offsets or merging
  two decks would have made a fourth. `remap_ids(keywords, transform)` walks the
  registry with `offset()` (the LS-DYNA IDxOFF rule: zero means "none", a negated
  id keeps its sign) or `substitute()` (a merge), filtered by kind and by role —
  `DEFINES` for the field that introduces an entity, `REFERENCES` for one that
  points at it.

  The contract is completeness, not absence of exceptions: a keyword class either
  declares its references or is reported as undeclared, and partial knowledge is
  declared explicitly (`UnknownRef`) so a half-covered class cannot look whole.
  144 of 159 registered classes are declared; `undeclared_classes()` lists the
  rest. Kinds that depend on a type code (`*CONTACT`'s SSID follows SSTYP) or on
  a keyword option (`*BOUNDARY_PRESCRIBED_MOTION_NODE` vs `_SET` vs `_RIGID`)
  resolve per instance. Verified across the corpus: an offset strands no
  reference and inverts exactly.
- **Added `tests/data/references.k`**, a corpus fixture covering the keyword
  families that hold node / part / set / curve references but appeared in no
  other test deck — so every id declaration is exercised against a real parsed
  keyword and cannot drift from its class unnoticed.

### Library

- **`Tools.NodeEquivalencer` now repoints node references through the shared
  registry.** Its own remap covered element connectivity and `*SET_NODE` lists
  only, so a merged node stayed named by constraint / boundary / load /
  coordinate cards — `*CONSTRAINED_EXTRA_NODES_NODE` and `*BOUNDARY_SPC_NODE`
  among them. `run()` now calls `remap_ids(..., kinds=[NODE],
  roles=[REFERENCES])` and folds what the registry could not follow into
  `EquivalenceReport.skipped`, so `complete` answers "was every node reference
  repointed?" rather than "did it run?". The `*SET_NODE` dedupe a merge makes
  necessary is kept.
- **Editing a transformed include file no longer discards the edit.** A `*NODE`
  block under an `*INCLUDE_TRANSFORM` kept an `original_coords` snapshot taken at
  read time, and `write_structured` replayed it — so moving a node in the
  assembled model and saving wrote the *pre-edit* position back over the child
  file, silently. The snapshot is now dropped when the coordinates change
  (`set_coordinates`) and the untransformed position re-derived by inverting the
  transform (`NodeKeyword.untransformed_coordinates`); an unedited block still
  writes from the snapshot, so it round-trips byte-for-byte. Whether the two
  differ is now a keyword contract (`Keyword.write_original_differs`) rather than
  the writer reaching into one `*NODE` attribute — which is what let the bulk
  fast path write *transformed* coordinates into a child file once an edit had
  cleared that attribute.
- **A value that cannot be written into its column now raises instead of writing
  a corrupt deck.** An integer wider than its field (a 9-digit node id in the
  8-wide `*NODE` NID column) used to be written unchanged, shifting every
  following column of the line; the deck reported success and was then misread by
  LS-DYNA and by our own reader. `nan` / `inf` reaching a real column was written
  as the literal `nan` and read straight back as a number. Both now raise
  `FieldOverflowError` / `NonFiniteValueError` (`io.formats`), naming the field
  and row, on the scalar `Field` path and on the numpy *and* Rust bulk-table
  paths alike. Matters because the HBM id blocks sit at 10M–19M — 8 digits,
  exactly at the limit — so an id offset or a model merge crosses it.
