DynaParser
==========

``HBMToolbox.DynaParser`` reads an LS-DYNA keyword deck into an object model,
lets you query and edit it, and writes it back out. It is the foundation the
:doc:`tools` and the :doc:`injury` criteria build on.

See :doc:`overview` for the reader/writer contract, the canonical export order
and the two interchangeable backends; this page is about *working with a deck*
once it is read. The generated API is under :doc:`../api/DynaParser`.

The object model
----------------

A :class:`~HBMToolbox.DynaParser.model.deck.Deck` is an ordered list of
**keywords**. Each LS-DYNA card family is one keyword class
(``NodeKeyword``, ``ElementShellKeyword``, ``PartKeyword``, ``MatElastic``, ...),
re-exported at the package top level so a deck can be built without importing
from the internal modules:

.. code-block:: python

   from HBMToolbox import DynaParser

   deck = DynaParser.read("model.k")
   deck.keywords            # every keyword, in input order
   deck.unsupported_names   # keyword names not yet implemented (ignored on write)
   deck.write("out.k", section_comments=True)

Keywords come in two shapes:

* **Card keywords** (``*PART``, ``*SECTION_SHELL``, ``*MAT_*``, ...) expose their
  fields as attributes: ``part.secid``, ``section.t1``, ``mat.ro``. The field
  model knows each card's layout, so a missing optional card or a blank field
  round-trips unchanged. ``*CONTACT_*`` interfaces do the same
  (``cnt.fs``, ``cnt.dt``; ``cnt["2dbinr"]`` for the one name that is not an
  identifier) and ``deck.contacts`` lists them, leaving out ``*CONTACT_INTERIOR``
  and the other ``*CONTACT_*`` keywords that are not interfaces. Setting a field
  of an optional card (``cnt.soft = 1``) makes that card get written, with blank
  cards before it, as LS-DYNA reads them by position. The cards some types carry
  between Card 3 and Optional Card A are fields too: a TIEBREAK's Card 4
  (``cnt.option``, ``cnt.nfls``; OPTION 13/14 and DAMPING bring their extra
  cards), the Card 4 of ERODING, DRAWBEAD, RIGID, INTERFERENCE, COMPOSITE,
  TIED_WELD, CONSTRAINT, TIEBREAK_NODES/SURFACE and CONTRACTION_JOINT contacts,
  and the THERMAL and ORTHO_FRICTION cards. ``cnt.type_cards()`` lists the ones
  a contact has. Two columns are renamed because another card of the same
  contact uses the manual's name: ERODING's ISYM is ``isym_eroding`` and
  COMPOSITE's D is ``d_film``.
  ``deck.get_contact(7)`` / ``deck.get_contact("title")`` finds one by its
  ``_ID`` id or its title (``find_contacts`` lists all matches, ``have_contact``
  asks whether there is one). To LS-DYNA a ``cnt.dt`` of ``0.0`` means the default
  death time of 1e20, so the contact stays active; a small positive value such as
  ``1.e-3`` is what deactivates it.
* **Bulk keywords** (``*NODE``, ``*ELEMENT_*``) store their rows **columnar** in
  typed numpy arrays (``kw.table``, ``kw.ids``, ``kw.connectivity``,
  ``kw.coordinates``). This is what makes whole-model operations fast: they are
  numpy operations over columns, not Python loops over cards.

Supported keywords
------------------

A keyword is **supported** when the parser has a class for it: its block is read
into a typed object you can query and edit, and it is written back on export.
Anything without a class is **unsupported** -- kept verbatim in
``deck.unsupported`` and written back unchanged (``keep_unsupported=False`` leaves
it out), but nothing in it is known to the deck. (PGP-encrypted blocks are a third case --
preserved byte-for-byte but never parsed; see `Encrypted keywords`_ below.)

Every supported family also accepts the ``_TITLE`` option, and materials accept
their numeric alias (``*MAT_024`` == ``*MAT_PIECEWISE_LINEAR_PLASTICITY``); both
resolve to the same class.

What a given deck did *not* parse is one attribute away -- the honest,
version-proof answer::

   deck = DynaParser.read("model.k")
   deck.unsupported_names        # e.g. ['*PERTURBATION_NODE']; [] means fully parsed

Verbatim blocks: where they go, and ``*END``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A verbatim block is written back right after the keyword it followed in its file
(wherever the writer sorts that keyword), so an ``*EM_CONTROL`` read between a
``*PART`` and a ``*MAT_`` stays next to its ``*PART``. When that keyword has been
removed -- or the block came first in its file -- it goes just before the
``*END``. A ``*MAT_ADD_*`` card the reader has no class for is an extension of a
material card, so it goes right after that material instead (found by the MID in
its first field), behind the extensions the reader does know -- as
``*MAT_ADD_EROSION`` and ``*MAT_ADD_DAMAGE_GISSMO`` always are. Only when that
material is not in what is written (another include file, or none with that id)
does it follow the keyword it followed in its file; a block that followed a
material goes behind that material's extensions, not between them. A material
id written as a ``&parameter`` counts as its value where the deck defines the
parameter, else as the parameter's name: ``*MAT_ADD_EROSION`` with MID
``&HM000100`` is written right under the material ``&HM000100`` (or the
material 100, when ``HM000100`` is 100), known or verbatim. A deck without
verbatim blocks is written exactly as before.

Each material is followed by an empty comment line (``$``), after the
``*MAT_ADD_*`` cards extending it, so the materials stand apart in the file --
except inside a ``*HASH`` or ``*VENDOR`` block, which is written as it is. The
reader drops comment lines, so a file written again comes out the same.

LS-DYNA reads nothing beyond an ``*END``, and an ``*END`` in an include file ends
*that file*: the parent goes on after its ``*INCLUDE`` line. The reader does the
same. What stands after a file's ``*END`` is not model content: it is not in
``deck.keywords`` (so no part, id or reference comes from it), an ``*INCLUDE``
there is not followed, and each such block is kept verbatim in
``deck.unsupported`` with ``after_end = True`` (also ``deck.after_end_blocks``)
and written back after the ``*END`` of its own file -- of the one ``*END``, in a
flat export. They do not count as unsupported keywords (no warning, not in
``deck.unsupported_names`` or the summaries). The exceptions are the keywords
that live there on purpose, LS-PrePost's ``*GROUP`` and the PRIMER tree
(``*DUMMY_START`` ...): they are read as usual, and flagged ``after_end``.

.. code-block:: python

   deck = DynaParser.read("main.k")                      # after_end="keep" (default)
   deck = DynaParser.read("main.k", after_end="drop")    # discard what follows an *END
   deck.includes.master.source_order                     # every keyword as read

``IncludeFile.source_order`` is that file's keywords in the order the reader met
them -- supported ones, verbatim blocks, ``*INCLUDE`` lines, ``*KEYWORD`` and
``*END``. It is a snapshot of the read, not updated by edits -- except that a
keyword removed from the file drops out, so the read order never keeps it in
memory.

Coverage
~~~~~~~~

The parser targets the keywords an occupant / HBM crash model uses. By family:

- **Geometry** -- ``*NODE``, ``*NODE_THICKNESS``, ``*NODE_TRANSFORM``; the
  ``*ELEMENT_*`` families a body uses (``_SOLID`` + ``_ORTHO``, ``_SHELL`` with all of its
  option cards or ``_COMPOSITE`` / ``_COMPOSITE_LONG``, ``_TSHELL`` +
  ``_BETA`` / ``_COMPOSITE``, ``_BEAM`` with all of its option cards, ``_BEAM_PULLEY``,
  ``_DISCRETE``, ``_MASS`` / ``_MASS_NODE_SET`` / ``_MASS_PART``, ``_INERTIA``
  (+ ``_OFFSET``), ``_PLOTEL``, ``_SEATBELT`` and its five devices --
  ``_ACCELEROMETER``, ``_PRETENSIONER``, ``_RETRACTOR``, ``_SENSOR``,
  ``_SLIPRING``); ``*PART`` (with the ``_INERTIA`` / ``_CONTACT`` / ``_PRINT``
  options), ``*PART_MOVE`` and ``*PART_SENSOR``.

  An option that adds a card *per element* interleaves it with the
  connectivity, so the block is read a row at a time: ``*ELEMENT_SHELL_THICKNESS``
  is the familiar one, and ``*ELEMENT_BEAM`` has nine of them
  (``_THICKNESS``, ``_SECTION``, ``_SCALAR`` / ``_SCALR``, ``_PID``,
  ``_OFFSET``, ``_ORIENTATION``, ``_WARPAGE``, ``_ELBOW``), any combination of
  which may sit on one keyword -- each parsed into a columnar table of its own
  named after the option (``beams.offset``, ``beams.warpage``, ...).
  ``*ELEMENT_SHELL`` stacks the same way: ``_THICKNESS`` or ``_BETA``
  (``shells.thickness``: THIC1..THIC4 and the angle), ``_MCID`` (the same card
  with a coordinate system id in the angle's place), ``_OFFSET``
  (``shells.offset``), ``_DOF`` (``shells.scalar_nodes``) and ``_SHL4_TO_SHL8``
  (no card). An eight-node shell's thickness card is followed by a second one
  for THIC5..THIC8 (``shells.thickness_midside``) -- after that element only,
  and it may be blank, which ``lint`` does not take for the end of the list.
  ``*ELEMENT_SOLID_ORTHO`` follows each solid with two cards, the vector *a*
  (or, with A2 = A3 = 0, the angle BETA in A1) and the vector *v*
  (``solids.ortho``: ``a1``..``a3``, ``d1``..``d3``).
  ``*ELEMENT_SOLID`` is read in either layout, decided per block by its first
  data line: the one-card EID, PID, N1..N8, or the manual's two-card EID, PID /
  N1..N10 (``_ORTHO`` then makes four lines per element). A block is written
  back in the layout it was read in (``solid.two_card``). A two-card block with
  a non-zero N9 or N10 -- a ten-node tetrahedron -- has a ``(N, 10)``
  ``connectivity`` and renumbers and mirrors those nodes too, and
  ``geometry.solid_volumes`` integrates its quadratic shape (a curved edge
  counts; each mid-edge node is matched to the edge whose midpoint is nearest,
  and where that is no one-to-one match the corners' volume is taken, with a
  warning). A byte-order mark before ``*KEYWORD`` -- an editor's -- is dropped
  on reading, so ``LONG=Y`` behind one is seen; a card 1 that
  carries nodes, or a block that is not a whole number of elements, is refused.
  ``_BETA`` with ``_MCID``, and a composite form with any other option, are
  combinations the manual does not lay out; they stay unsupported and are kept
  verbatim. A ``*ELEMENT_SEATBELT_SENSOR`` goes the other way: its second card is chosen by
  the sensor *type* on its first, so the keyword reads itself rather than being
  told by its name what it holds.

  ``_COMPOSITE`` on a shell or thick shell is the case with no fixed count at
  all: each element is followed by its own ply stack, as many ``MID, THICK, B``
  plies (two a card, or one plus its ``PLYID`` for ``_COMPOSITE_LONG``) as that
  element has. A ply card is told from the next element's by the manual's rule
  -- its fourth field is blank or zero, where an element's holds N3. The stacks
  are one flat table, ``kw.plies``, with ``kw.ply_offsets`` marking where each
  element's starts (``kw.plies_of(row)`` for one element, ``kw.ply_sum()`` for
  the laminate thickness), and every ply's ``MID`` is a material reference like
  any other: renumbered, reduced with its element and checked by ``validate()``
  -- except ``MID = -1``, the manual's placeholder for a ply missing from that
  element.
- **Properties** -- ``*SECTION_{SOLID,SHELL,BEAM,DISCRETE,SEATBELT}``,
  ``*INTEGRATION_BEAM`` / ``*INTEGRATION_SHELL`` (the user integration rules a
  section reaches by writing its ``QR`` *negative*), ``*HOURGLASS``,
  ``*EOS_GRUNEISEN``, and ~30 ``*MAT_*`` models: elastics and
  plastics (``ELASTIC``, ``PLASTIC_KINEMATIC``, ``PIECEWISE_LINEAR_PLASTICITY``
  and its ``MODIFIED_`` / ``_WITH_DAMAGE`` / ``PLASTICITY_COMPRESSION_TENSION``
  relatives), ``RIGID`` / ``NULL``, foams (``FU_CHANG``, ``CRUSHABLE``,
  ``VISCOUS``, ``LOW_DENSITY_FOAM``), rubbers (``OGDEN_RUBBER``,
  ``SIMPLIFIED_RUBBER``), ``FABRIC``, viscoelastics, the discrete-beam / spring /
  damper materials (``SPRING_ELASTIC`` / ``_NONLINEAR_ELASTIC`` /
  ``_GENERAL_NONLINEAR`` / ``_MUSCLE``, ``DAMPER_VISCOUS``,
  ``CABLE_DISCRETE_BEAM``, ``NONLINEAR_ELASTIC_DISCRETE_BEAM`` /
  ``NONLINEAR_PLASTIC_DISCRETE_BEAM``), ``SPOTWELD``, ``SEATBELT``, and the
  ``MAT_ADD_EROSION`` / ``MAT_ADD_DAMAGE_GISSMO`` add-ons. ``MAT_ADD_EROSION``
  also reads the damage model of R10 and before, which LS-DYNA still accepts:
  ``IDAM`` non-zero with ``DMGTYP`` .. ``FADEXP`` on card 3, the GISSMO card
  (``SIZFLG`` .. ``BIAXF``) for ``IDAM > 0`` or ``|IDAM|`` DIEM card pairs
  (``dityp_k`` .. ``q2_k``) for ``IDAM < 0``, before cards 4 and 5.
- **Sets** -- ``*SET_{NODE,PART,SHELL,SOLID}`` in their ``_LIST`` / ``_GENERATE``
  / ``_GENERAL`` / ``_ADD`` forms, plus ``*SET_SEGMENT`` (resolve any of them to
  explicit ids with
  :meth:`~HBMToolbox.DynaParser.model.deck.Deck.evaluate_set`). A ``_LIST``
  or ``_ADD`` set is written with its ids in ascending order, however they were
  read or added (``kw.ids`` itself keeps its order; duplicates stay).
- **Connections & contact** -- ``*CONSTRAINED_*`` (nodal rigid body + ``_SPC`` /
  ``_INERTIA``, rigid bodies, interpolation, joints + ``_ID``, joint stiffness,
  extra nodes, spot weld), the whole ``*CONTACT_*`` family, and ``*RIGIDWALL_PLANAR`` (+ ``_ID``).
- **Initial state** -- what a ``dynain`` file carries out of a settling or
  forming run and into the next one: ``*INITIAL_FOAM_REFERENCE_GEOMETRY``
  (+ ``RAMP``), ``*INITIAL_STRAIN_BEAM`` / ``_SHELL`` / ``_SOLID`` and
  ``*INITIAL_STRESS_BEAM`` / ``_SHELL`` / ``_SOLID`` (the shells and solids also
  in their ``_SET`` forms), plus ``*INITIAL_STRESS_SECTION``, which asks for a
  preload to be built during the run rather than carrying one.

  How many cards an element has is a *value* on its first card, not a property
  of the keyword: the integration points, the history variables each one stores,
  the large-format flag and the thermal points each add cards. So one keyword
  object is read per element -- which is what keeps a dynain's state attached to
  the element it initialises through a renumber or a reduction -- and the counts
  are what say where one element's cards end and the next one's begin. A stress
  is converted like any other stress; a history variable is a number whose
  meaning belongs to the material that stored it, so a unit conversion reports
  it rather than scaling it as something it might not be.
- **Material state** -- ``*DEFORMABLE_TO_RIGID`` (a part that starts the run
  rigid), ``_AUTOMATIC`` (a switch set with its own trigger, the parts it makes
  rigid and the parts it makes deformable again) and ``_INERTIA`` (the
  properties the new rigid body is given instead of ones computed from the
  mesh). ``PTYPE`` decides per card whether the id beside it is a part or a part
  set, which the id registry follows the same way it follows a
  ``*DEFINE_FRICTION`` pair's.
- **Loads & boundaries** -- ``*BOUNDARY_SPC`` / ``_PRESCRIBED_MOTION`` /
  ``_PRESCRIBED_FINAL_GEOMETRY``, ``*INITIAL_VELOCITY*``,
  ``*LOAD_{BODY,NODE,RIGID_BODY,SHELL}``.
- **Curves & systems** -- ``*DEFINE_CURVE`` (+ ``_FUNCTION`` / ``_SMOOTH``),
  ``*DEFINE_FUNCTION``, the whole ``*DEFINE_TABLE`` family,
  ``*DEFINE_COORDINATE_*``, ``*DEFINE_VECTOR`` / ``_NODES``,
  ``*DEFINE_TRANSFORMATION``, ``*DEFINE_FRICTION`` (+ ``_ORIENTATION`` /
  ``_SCALING``), ``*DEFINE_STAGED_CONSTRUCTION_PART`` (+ ``_SET``), and
  ``*PARAMETER`` / ``_EXPRESSION``. ``*DEFINE_FUNCTION`` and
  ``*DEFINE_CURVE_FUNCTION`` are both verbatim-text keywords sharing one base,
  and both are indexed into the *same* id space as the curves and tables --
  which is LS-DYNA's own rule (functions, tables and load curves may not share
  ids) and what lets one check cover the ``LCxxx`` / ``TCxxx`` / ``FUNCxxx``
  names written inside an expression. ``*DEFINE_CURVE_SMOOTH`` (and its
  ``_TITLE`` form) is a curve in that space too, and works out whichever of
  ``TEND`` and ``VMAX`` was left blank from the travel ``DIST``
  (``tend_and_vmax()``).

  The table forms differ only in what each row is filed against, and that is
  what decides how much bookkeeping each needs: the plain ``*DEFINE_TABLE``
  matches its curves by *position*, so it owns them -- they are taken out of the
  deck's curve list on read and written back immediately after the table, where
  LS-DYNA insists on finding them. ``_2D`` names a curve id per row and ``_3D``
  (with ``_4D`` .. ``_9D``, one class, the dimension read off the name) a table
  one level down, so those curves and sub-tables live anywhere and may be
  shared; the row ids are followed, renumbered and checked for dangling targets
  like any other reference. ``_COMPACT`` is the same multi-dimensional table
  written flat -- one ordinate and its NVAR abscissa values per row, with the
  optional history / settings / scaling cards, and a column deliberately left
  blank kept blank rather than filled with the zero it is not. ``_MATRIX``
  carries the name of the comma-separated file its numbers live in; that file is
  the solver's input and is not read here.
- **Model perturbation** -- ``*PERTURBATION_MAT`` / ``_NODE`` /
  ``_SHELL_THICKNESS``: a stated imperfection -- harmonic, spectral, random or
  read from a file -- on a model too perfect to buckle in any particular
  direction. What follows card 1 is chosen by its ``TYPE``, which is why the
  three are read by their type rather than by their name.
- **Solution & output** -- ``*CONTROL_*``: every keyword of the R16 chapter
  (termination, timestep, contact, hourglass, dynamic relaxation, implicit,
  thermal and explicit thermal, MPP decomposition, forming, adaptivity, ALE,
  SPH, subcycling, ...) with its options, every card named in every form:
  the cards that depend on a value follow it (``active_cards(values, name)``,
  ``controlling_fields()``), repeated card sets are ``kw.rows``, a file name is
  one text field (see the ``_ControlKeyword`` docstring in
  ``keywords/control_protocol.py``; ``unnamed_cards(kw)`` lists what a deck
  holds beyond the manual's cards). The ids its fields name (parts, sets,
  curves, boxes, vectors, contacts) are declared, so renumbering follows them; ``*DATABASE_*`` (ASCII, binary, history,
  cross-section, extent), ``*DATABASE_*`` (ASCII, binary, history,
  cross-section, extent), ``*DAMPING_*`` (``_GLOBAL``, ``_PART_STIFFNESS``,
  ``_PART_MASS`` with its direction card under FLAG = 1), ``*SENSOR_*`` (see :ref:`sensor-keywords`),
  the ``*TERMINATION_SENSOR`` a run ends with,
  ``*DEFINE_ELEMENT_DEATH_*`` (solid, shell, beam, thick shell, each with
  ``_SET``), ``*LOAD_BODY_GENERALIZED`` (+ ``_SET_NODE`` / ``_SET_PART``),
  ``*INITIAL_VELOCITY_GENERATION_START_TIME`` and
  ``*AIRBAG_SIMPLE_AIRBAG_MODEL``. All eighteen ``*DATABASE_HISTORY_`` forms for
  nodes, shells, solids, beams and discretes are modelled, on the manual's three
  card layouts: the plain id lists (``_NODE``, ``_SHELL``, ``_SOLID``, ``_BEAM``,
  ``_DISCRETE`` and their ``_SET`` forms), the
  ``_ID`` forms that add an A70 heading, and ``_NODE_LOCAL`` / ``_NODE_SET_LOCAL``,
  which name the ``*DEFINE_COORDINATE_*`` system the ``nodout`` output is written
  in. ``LOCAL`` is deliberately **not** accepted on element options -- the manual
  offers it for nodes alone, so ``*DATABASE_HISTORY_SHELL_LOCAL`` stays
  unsupported rather than being read as a shell list with three stray columns.
  An id may be a ``&parameter`` (``&N_ClL``, as load-case decks name the HBM's
  nodes): it is kept as written, and a renumbering moves the numbers around it
  and names it as a gap.
- **Structure & tooling** -- ``*KEYWORD``, ``*TITLE``, ``*END``, ``*COMMENT``,
  ``*HASH`` / ``*HASH_END`` (see `Blocks the solver checksums`_),
  ``*INCLUDE`` / ``_PATH`` / ``_TRANSFORM``, the LS-PrePost ``*GROUP`` and the
  PRIMER dummy-tree keywords (``*DUMMY_*``, ``*H_POINT``, ``*UNITS``,
  ``*ASSEMBLY``, ``*POINT_*`` and ``*POSITION`` -- the last one carrying a
  centroid and a 3x3 of direction cosines per assembly, which is how a stored
  posture is read and written; see :doc:`tools`).
  The tree cards are read by column where a line sits on the manual's field
  boundaries (``I10``, ``E10.0``, ``3E20.0``), so an omitted field stays ``None``
  and packed numbers (``-1234.5678-2345.6789``) split; a line that is not on the
  boundaries, or has commas, is read as separate values. A card of the wrong shape
  warns and is read as far as it goes.

Every ``*MAT_*`` model carries the keyword options the manual lists for it
(``*MAT_ELASTIC_FLUID``, ``*MAT_SPOTWELD_DAMAGE-FAILURE``,
``*MAT_SEATBELT_2D``, ...), including the cards an option adds. LS-DYNA lets
several options sit on one keyword in any order, so combinations resolve as
written -- ``*MAT_024_MIDFAIL_2D`` and ``*MAT_024_2D_MIDFAIL`` are the same
material -- with ``_TITLE`` last as always.

Anything outside this set is still read and preserved for inspection -- it is
simply not modelled field-by-field and is left out on write. When you hit one,
``deck.unsupported_names`` names it, and the ``keywords`` package
(:doc:`../api/DynaParser`) is where a new class goes.

Querying a model
----------------

The deck has direct lookups for the entities you usually want by id, plus
``get_*`` bulk accessors:

.. code-block:: python

   deck.part(pid)                 # the *PART keyword
   deck.shell_section(secid)      # the *SECTION_SHELL
   deck.material(mid)             # the *MAT_* of any type
   deck.parts_using("section", 5) # the part ids naming section 5 (or "material", "hourglass")
   deck.definition("coordinate", 3)  # the keyword defining coordinate system 3 (any id kind)
   deck.renumber_references("material", 7, 9)  # every card naming material 7 names 9
   deck.get_nodes()               # {nid: [x, y, z]}
   deck.get_elements("shell")     # {eid: [n1, n2, n3, n4]}
   deck.get_part_elements(pid)    # element ids of one part
   deck.get_part_nodes(pid)       # node ids of one part
   deck.part_element_family(pid)  # "shell", "solid", ... -- what its section takes
   deck.move_elements_to_part("shell", [100, 101], pid)   # their PID; the graph follows
   deck.add_shells_on_faces(pid, [[1, 2, 6, 5], [2, 3, 7]])  # shells on these nodes, new ids
   deck.add_shells_on_faces(pid, faces, include="skin.k")    # ids in its range, rows in its block

Sets resolve through :meth:`~HBMToolbox.DynaParser.model.deck.Deck.evaluate_set`,
which expands the ``_LIST`` / ``_GENERATE`` / ``_GENERAL`` / ``_ADD`` forms alike,
so a caller never has to care which spelling the deck used::

   ids = deck.evaluate_set(12, "shell")     # -> the shell ids the set selects

   ns = deck.evaluate_set(10, kind="node")
   if ns.has_node_id(42): ...               # O(1), whatever form the set took

What of the model a keyword stands on -- a set's members, a contact's sides,
a constraint's or boundary condition's nodes, the parts of a part, material
or section -- is :meth:`~HBMToolbox.DynaParser.model.deck.Deck.footprint`, read
through the id declarations (:func:`~HBMToolbox.DynaParser.model.ids.refs_for`)::

   found = deck.footprint(kw)   # {"nodes": ids, "parts": ids,
                                #  "elements": {"shell": ids, ...}, "unresolved": [...]}

An element block or ``*NODE`` gives its parts only, not every node it holds;
``unresolved`` names a set the deck lacks or an id left as a ``&parameter``.

A set with a ``_TITLE`` is found by that name -- trimmed, any case -- with
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.get_set` and one getter per kind::

   ns = deck.get_node_set("head nodes")          # the keyword, or None
   ids = deck.evaluate_set(ns.sid, kind="node").ids
   deck.get_part_set("skull parts"), deck.get_part_tree("head")   # a branch's heading
   deck.get_set("shared name", kind="solid")     # several sets of that name: say which
   deck.find_sets("shared name")                 # all of them, in deck order

``*SET_BEAM`` is read like the shell and solid lists (``deck.graph.beam_sets``,
``kind="beam"``). A ``_COLLECT`` list (``*SET_PART_LIST_COLLECT``, ...) may come
in several blocks with one SID: they are one set, their ids united, and not a
duplicate id. The kinds the reader keeps verbatim (``*SET_DISCRETE``,
``*SET_TSHELL`` ...) are found by name too, as the raw keyword.

See :ref:`general-sets` for what a ``*SET_..._GENERAL`` selects and what it
cannot.

``*PARAMETER`` values are available through ``deck.get_parameters()``, and can be
set with ``deck.set_parameter(name, value)``. A ``*PARAMETER_EXPRESSION`` that
goes on over several lines -- the name field of the following lines blank -- is
one expression; one too long for its card is written that way. An
``*INCLUDE_TRANSFORM`` whose TRANID is a ``&parameter`` (computed per load case)
is resolved through them; one that does not resolve is reported.

Any number on a card may be a ``&parameter``; it is kept as written and
written back so, left-justified in its column (``-&lc`` too) wherever it is
read from. Where the value decides which cards follow -- a material's
FORM, a section's NIP / ICOMP / ELFORM, a FLAG, IRCS, NSIDEX, a VAD -- the
reader, the writer and the unit conversion read it as its value
(``deck.layout_parameters()``), against the parameters defined above it, the
order LS-DYNA reads them in. One that does not resolve keeps the cards it
could not decide as they are (a beam section's card 2 as eight plain columns).
A ``*PARAMETER`` too long for its ten columns is written in free format. Ids in
the bulk tables (``*NODE``, element blocks, set lists) are plain integers and
cannot be parameters.

An id on a card (a part's PID, SECID and MID, a material's MID ...) may be a
``&parameter`` too. ``deck.resolve_id(value)`` gives the number it stands for --
an int as it is, a ``ParameterRef`` or ``"&name"`` resolved, ``None`` for a
blank, an undefined parameter or a value that is no id. Whatever looks an id up
goes through it: ``deck.get_parts()`` keys a ``&pid`` part by its number, the
graph's indexes do the same, and the keyword catalogue lists such an entry as
``7 (&pbody)`` (``entries(keywords, deck.resolve_id)``).

.. _general-sets:

General sets: what they select, and editing them
------------------------------------------------

A ``*SET_..._GENERAL`` does not list its members. It is populated *in order* by
option cards -- an option keyword and up to seven entity ids -- so ``PART 5``
followed by ``DNODE 2`` adds a part's nodes and then takes one back out, and the
same two cards the other way round are a different set.

Those cards are typed, editable entries
(:class:`~HBMToolbox.DynaParser.keywords.set.SetOption`). ``kw.entries`` is the
list, ``kw.options`` the same entries read as ``(option, operands)`` pairs:

.. code-block:: python

   kw = deck.filter("*SET_NODE_GENERAL")[0]
   kw.options                        # [('PART', [5, 6]), ('DNODE', [2])]
   kw.entries[0].ids.remove(6)       # part 6 no longer contributes
   kw.entries[1].option = "NODE"     # the removal becomes an addition
   kw.add_item("PART", [9])          # chainable; appends a card
   kw.remove_item("DNODE")           # drops entries naming that option

``add_item`` and ``remove_item`` tell the deck holding the set, so
``evaluate_set`` resolves it -- and the sets built on it -- afresh.

A card that was read from a deck is written back out exactly as it arrived --
column style, free format and all -- for as long as nothing about it changes.
Edit an entry and only that card is re-rendered. Because the ids are typed rather
than text, they also move with the model: an id remap or a node equivalence pass
rewrites the operands of a ``NODE`` card and leaves the ``PART`` card beside it
alone, each according to what it actually holds.

**What resolves.** ``NODE`` / ``ELEM`` / ``PART`` / ``ALL``, other sets (``SET``,
and on a node set ``SET_NODE`` / ``SET_SHELL`` / ``SET_SOLID``, which contribute
the nodes of an element set's elements), and every one of their ``D``-prefixed
removals. A set that names itself, directly or around a ring of references, is
reported rather than followed.

**What does not.** ``BOX`` and ``VOL`` select by geometry, ``BRANCH`` by a part
tree, ``SALECPT`` / ``SALEFAC`` by S-ALE mesh region. These are not silently
dropped, because an ignored ``BOX`` leaves nothing behind in the id array and the
caller could never tell afterwards:

.. code-block:: python

   ns = deck.evaluate_set(10, kind="node")
   ns.complete                       # False
   ns.unresolved                     # ('BOX',)

So ``ns.has_node_id(42)`` returning False means *not among the nodes that could
be worked out*, which is a weaker statement than "not in the set" -- check
``complete`` before reading it as the second. The same holds one level up: a set
built on an incomplete set inherits its gaps.

The graph and the geometry
--------------------------

Two lazily-built views hang off the deck, and they are where the bulk work
happens.

``deck.graph`` (:class:`~HBMToolbox.DynaParser.model.graph.ModelGraph`) indexes
the model's *connectivity*: part → elements, element → nodes, the resolved sets,
the part/section/material maps. The indices are cached, so a query is a lookup,
not a scan.

.. code-block:: python

   deck.graph.part_mesh([5, 7])         # (element ids, node ids) of those parts
   deck.graph.element_nodes(eid)
   deck.graph.node_coordinates(nid)

There is one graph per deck and it lives as long as the deck, so a loop of
queries builds each index once and then only looks things up:

.. code-block:: python

   for pid in parts:
       eids = deck.get_part_elements(pid)   # one index build, not one per part

The indices follow the deck: an edit made through the deck's own API
(``add_nodes``, ``add_element_shell``, ``add``, ``remove``, ...) drops the
indices it invalidated -- and only those, so building a model by adding nodes
and elements between queries does not rebuild the part and material indices
each time. Editing a keyword's table directly, past that API, is the one case
the deck cannot see; tell it with ``deck.invalidate_graph()``:

.. code-block:: python

   node.table.columns["nid"][row] = 4711    # an id rewritten by hand
   deck.invalidate_graph()                  # ... so the indices are stale

``deck.frozen_graph()`` still exists and still yields that graph; it is no
longer needed to make a batch of queries cheap.

``deck.geometry`` (:class:`~HBMToolbox.DynaParser.model.geometry.Geometry`)
owns the *coordinates* and the operations on them -- all vectorised over the
node table:

.. code-block:: python

   ids, xyz = deck.geometry.node_coordinate_table()   # (n,) and (n, 3) arrays
   deck.geometry.translate([0, 0, 10])
   deck.geometry.rotate(angle=90, axis="z")
   deck.geometry.mirror("x", plane=0.0)
   deck.geometry.overlay(ids, xyz)                    # write coordinates back
   deck.geometry.solid_volumes(eids)                  # per-element volumes
   deck.geometry.part_mass(pid)

``mirror`` reflects the nodes *and* re-winds what they carry, so the image is
a valid model rather than an inside-out one: shells (mid-side nodes following
their edges), thick shells face by face (the bottom stays the bottom, so
``_BETA`` and ply stacks keep their meaning) and solids. Nodal thicknesses move
with their nodes, and a beam's OFFSET and ORIENTATION vectors and a solid's
``_ORTHO`` vectors *a* and *v*, being global components, are reflected (a BETA
angle in A1 is kept, as the thick shell's is). ``rotate``, ``transform`` and
``scale`` turn the beam's OFFSET and ORIENTATION and the solid's ``_ORTHO``
vectors with the nodes (the 3x3 part of the matrix), for every element whose
nodes all moved; a BETA in A1 stays, and a vector turned onto the x axis gets a
tiny A2 so that it is not read back as a BETA. ``transform(..., saved=[])``
collects the tables it replaced, which is how ``Tools.orientation.orient`` undoes
a step. Positioning and morphing set coordinates directly and do not turn these
vectors. When the whole model moves (no ``node_ids``) the PRIMER tree moves with it:
``*H_POINT``, ``*POINT_LOCATION`` and the centroids and axes of every stored
``*POSITION`` (:func:`~HBMToolbox.DynaParser.model.primer.move_tree`; an in-place
``mirror`` included). With ``node_ids`` the tree stays, because only part of the
model moved and the positioner does its own bookkeeping, and so it does for
``mirror(keep_original=True)``, where the original still stands. A non-uniform
scale or a shear moves the points and leaves the cosines, with a warning; a
``*POSITION`` the reader could not model cannot move and warns too. With
``keep_original=True`` a copied shell's
``_DOF`` scalar nodes are left 0 for LS-DYNA to create; a ``_WARPAGE`` beam's
cannot be, so copying one is refused. Every id the copy would take is checked
first -- nodes, and elements per family -- and one already in use (an
``id_offset`` too small) is a ``ValueError`` naming it, before anything changed.

``overlay`` writes the coordinates into the deck; to stamp them into a *file*
without re-serialising it, see `Stamping coordinates into a file`_.

Stamping coordinates into a file
--------------------------------

``deck.geometry.overlay`` moves an *in-memory* deck, so writing it back
re-serialises the whole model: keywords come out in canonical order, unsupported
keywords are dropped, and hand-made formatting is lost.

When only the geometry may change and the file must otherwise stay exactly as it
was -- a morphed or smoothed variant of a delivered model, an include file that
mixes supported and unsupported keywords --
:func:`~HBMToolbox.DynaParser.io.stamp.merge_coordinates` copies the file line by
line and rewrites nothing but the ``*NODE`` cards whose id appears in the
mapping:

.. code-block:: python

   from HBMToolbox import DynaParser

   moved = {1: (1.0, 2.0, 3.0), 2: numpy_xyz_row}      # any 3-element sequence
   n = DynaParser.merge_coordinates("model.k", moved, "moved.k")   # -> lines rewritten

The file is never parsed. Comments, keyword order, spacing, unsupported
keywords, the trailing ``TC`` / ``RC`` columns and the line endings (CRLF, a
missing final newline) all pass through byte for byte, and ``*NODE`` cards not
listed in the mapping keep their original number formatting -- so a diff of input
against output shows exactly the coordinates that were replaced. Fixed-width and
free (comma-separated) cards are both handled, as are the doubled field widths of
``*KEYWORD LONG=Y``; values are fitted to the coordinate field so the columns stay
aligned. ``*NODE_THICKNESS`` and the other ``*NODE_*`` keywords are left alone.

Node ids the file does not define are ignored; pass ``missing="raise"`` to make
them a ``KeyError`` instead.
:func:`~HBMToolbox.DynaParser.io.stamp.merge_coordinates_text` is the in-memory
variant, returning ``(text, replaced)``.

One file in, one file out: ``*INCLUDE`` children are **not** followed, so stamp
each include that holds nodes separately.

Reducing a model
----------------

:meth:`~HBMToolbox.DynaParser.model.deck.Deck.reduce` extracts a **self-contained
sub-deck**: the selected parts' elements and the nodes they reference, plus the
``*PART`` / ``*SECTION`` / ``*MAT`` / ``*HOURGLASS`` cards those need. The result
is runnable on its own and holds *independent copies*, so editing it never
touches the source deck.

.. code-block:: python

   sub = deck.reduce(parts=[5, 7])      # also: part_sets, elements, element_sets
   sub.write("parts_5_7.k")

The seed can also be **typed elements** -- ``solids`` / ``shells`` / ``discretes``,
each matched against its own element family so an id shared across families is
unambiguous. A typed element seed keeps its owning parts **whole** (everything
that references the part comes along) and then trims those parts down to the seed
elements, dropping the sibling elements and the nodes only they used:

.. code-block:: python

   sub = deck.reduce(parts=[5], shells=[1001, 1002])   # part 5 whole + two shells

That is the difference from ``elements`` / ``element_sets``, which keep the seed
elements without pulling in the owning part's references.

This is what ``smoothMesh.py --onlySmoothed`` and ``scaleShellThickness.py`` use
to write just the parts they touched.

Includes
--------

A model is usually split across files with ``*INCLUDE``. The parser keeps that
structure: reading a master file follows its includes, records which physical
file each keyword came from, and exposes the whole thing as a tree you can
inspect, reorganise, and write back out -- either **flat** (one file) or
**structured** (the include tree preserved).

The include tree
~~~~~~~~~~~~~~~~~

``deck.includes`` is an
:class:`~HBMToolbox.DynaParser.model.includes.IncludeTree`: the master file plus
one :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` per ``*INCLUDE``.
Each file knows its ``filename``, the ``keywords`` physically in it (the
``*INCLUDE`` markers among them), its ``parent`` and whether it ``is_master``.
Every keyword carries a back-pointer to the file it came from:

.. code-block:: python

   deck = DynaParser.read("main.k")

   for f in deck.includes:                     # iterate every file in the model
       print(f.filename, len(f.keywords))
   deck.includes.master                        # the root IncludeFile
   deck.includes.by_name("mesh.k")             # look one up by name (O(1))

   part = deck.part(3)
   deck.get_file_of_keyword(part).filename     # which file a keyword lives in
   part.source_include.filename                # the same, read directly off the keyword

A deck built from a string or from scratch has no tree (``deck.includes`` is
``None``), and a keyword made by an ``add_*`` factory is untracked
(:meth:`~HBMToolbox.DynaParser.model.deck.Deck.get_file_of_keyword` returns
``None``) until you assign it to a file.

To read only part of a split model, ``exclude=`` skips named include files while
still reading the rest -- handy to drop a heavy barrier or environment mesh you
do not need:

.. code-block:: python

   deck = DynaParser.read("main.k", exclude=["barrier.k"])

A bare name matches an include of that name in any directory; a name with a
directory (``"env/barrier.k"``) matches only that path, so another
``barrier.k`` elsewhere is still read.

Where the files are looked for
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An ``*INCLUDE`` is resolved beside the file that named it. When it is not there,
the reader falls back to a **search path** -- LS-DYNA's ``*INCLUDE_PATH``, which
is what lets a deck reference a shared component library (a dummy, a barrier, a
seat) by bare name instead of by a path that exists only on the machine the deck
was built on:

.. code-block:: none

   *INCLUDE_PATH
   /models/library/dummies
   /models/library/barriers
   *INCLUDE
   thor_50th.k

Directories are searched in the order they were declared, and a declaration only
serves the includes *below* it -- as in the solver, which resolves each include
as it reaches it. That is why ``*INCLUDE_PATH`` sorts above ``*INCLUDE`` in the
canonical export order: written the other way round, the model would no longer
find its own files.

``*INCLUDE_PATH_RELATIVE`` is LS-DYNA's option for directories given relative to
the input file rather than to the working directory the solver was started in.
The reader has no working directory to speak of, and resolves every relative
entry -- option or not -- against the directory of the file that declared it,
which is the only anchor that keeps a split model portable. A deck made on
Windows (``.\_env`` on the search path, ``sub\part.k`` as an include name) is
found on Linux too: a name is tried as written first and then with ``/``.

You can also point the reader at directories the deck does not name, which is
the way to read a model whose library lives somewhere else on your machine. They
are searched *before* the deck's own, since passing them in is an override:

.. code-block:: python

   deck = DynaParser.read("main.k", include_paths=["/scratch/library"])
   list(deck.include_paths)      # every directory the read searched, in order

``deck.include_paths`` is kept on the deck rather than discarded after the read:
it is the record of how the model was assembled.

One case the search path deliberately does **not** rescue is an absolute
``*INCLUDE`` from another machine. It is only ever tried as it stands -- matching
it by bare file name instead would silently bind ``/scratch/mesh.k`` to a
different ``mesh.k`` that happens to be on the path, and a model quietly built
from the wrong file is worse than one that reports an include it could not read.
Rewrite those with
:meth:`~HBMToolbox.DynaParser.keywords.include.IncludeKeyword.set_path` (or
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.rename_includes`).

Transformed includes
~~~~~~~~~~~~~~~~~~~~~

``*INCLUDE_TRANSFORM`` pulls a file in *moved and renumbered*: a
``*DEFINE_TRANSFORMATION`` places its geometry, and the IDNOFF / IDEOFF / ...
offsets shift its ids out of the way of the rest of the model. It is how the same
component file is used twice in one deck -- a left and a right seat, two dummies
from the same library file -- and both are applied as the deck is read, so
``deck`` holds the model LS-DYNA would assemble:

.. code-block:: python

   deck = DynaParser.read("main.k")
   deck.graph.node_coordinates(1001)     # node 1 of an IDNOFF=1000 include

Each file records what it sits under in a
:class:`~HBMToolbox.DynaParser.model.includes.Frame` -- the offsets, the 4x4
transform and the unit factors, composed with every frame above it, so a nested
include is moved and offset once by the total:

.. code-block:: python

   deck.includes.by_name("seat_left.k").frame.offsets     # {'idnoff': 1000, ...}

A plain ``*INCLUDE`` inside a transformed one inherits that frame, as the solver
reads it. Writing gives each file its own ids and coordinates back
(:meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_structured` and
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_include`), so a component
file is written as it stands and the ``*INCLUDE_TRANSFORM`` re-applies the
transform on the next read; a flat write bakes both in, markers dropped.

``matrix()`` composes every option of the manual's Table 17-61: ``TRANSL``,
``ROTATE`` (both the axis form and the two-POINT one), ``SCALE``, ``MIRROR``,
``POS6P``, ``MATRIX`` (its two cards M11..M44 read as part of the option; a node
transforms as the row ``(x, y, z, 1) M``), and the three that name nodes of the
model -- ``POS6N``, ``ROTATE3NA``, ``TRANSL2ND``. ``POINT`` defines a location
``ROTATE`` and ``POS6P`` refer to, local to the one ``*DEFINE_TRANSFORMATION``.
The nodes are taken where their file writes them, which is where the model has
them only if no ``*INCLUDE_TRANSFORM`` moves that file; a node that lies in a
transformed file is not guessed at, and the option says so -- the manual's own
advice is to define those nodes beside the ``*DEFINE_TRANSFORMATION``. A second
``POS6P`` / ``POS6N`` / ``ROTATE3NA`` / ``TRANSL2ND`` in one definition, which
LS-DYNA stops on, is refused with a warning, and a ``MATRIX`` with a projective
part (M14..M34 not zero) is not applied.

What is read but not applied says so rather than passing quietly: the unit
factors (FCTMAS / FCTTIM / FCTLEN), an option whose operands or nodes do not
resolve, and an offset that could not be carried through every reference -- a
keyword class the id registry does not declare yet, or a ``&parameter`` in an
offset field -- which is reported with what it was and how many references it
left behind.

Both keywords hold typed, editable cards rather than raw text.
``DefineTransformationKeyword.transforms`` is a list of
:class:`~HBMToolbox.DynaParser.keywords.define.TransformOption` entries (option
+ up to seven operands, each editable in place, each re-emitted verbatim until
actually changed) instead of raw option lines, and
:meth:`~HBMToolbox.DynaParser.keywords.define.DefineTransformationKeyword.matrix`
takes an optional :class:`~HBMToolbox.DynaParser.params.table.ParameterTable`
(``deck.parameters``) to resolve an operand written as a ``&parameter``, rather
than raising. ``IncludeTransformKeyword.offsets`` / ``.factors`` / ``.tranid``
are typed views; ``.factors`` is changed through
:meth:`~HBMToolbox.DynaParser.keywords.include.IncludeTransformKeyword.set_factors`
and offsets through
:meth:`~HBMToolbox.DynaParser.keywords.include.IncludeTransformKeyword.set_offsets`
-- but only *before* the deck applies them: once
:func:`~HBMToolbox.DynaParser.keywords.include.apply_include_transforms` has
folded an offset into the included file's ids, ``.offsets`` is read-only and
``set_offsets`` raises, since the writer undoes the offset it finds on the
file's own :class:`~HBMToolbox.DynaParser.model.includes.Frame`, never on the
keyword -- editing it afterward would leave the two disagreeing.

Writing: flat, structured, or one file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There are four ways out, all emitting keywords in canonical order within each
file (so the output is stable regardless of read order):

* **Flat** -- :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write` (and
  :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_string`) inline every
  include into a single self-contained file and drop the ``*INCLUDE`` markers:

  .. code-block:: python

     deck.write("flat.k")

* **Structured** -- :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_structured`
  writes each file back under ``out_dir``, master included, so the ``*INCLUDE``
  tree is kept and re-reads to the same model:

  .. code-block:: python

     deck.write_structured("out/")            # out/main.k + out/mesh.k + ...

  It returns each :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile`
  with the path it was written to. :func:`~HBMToolbox.DynaParser.io.writer.structured_paths`
  gives that plan without writing -- where each include file lands (an absolute
  or ``..`` path flattened to its bare name, a name taken twice given a ``_2``
  suffix) -- for a preview or an "overwrite?" check. A file that would land outside ``out_dir``
  -- a symbolic link there pointing at the source's include directory -- raises
  :class:`ValueError` before anything is written, so an export cannot
  overwrite its own source through a link.

* **In place** -- :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_in_place`
  writes the given include files (default all) back over the files they were
  read from, and nothing else; the ``*INCLUDE`` lines stay as they read, so the
  tree on disk is the same one with new contents. A file added in memory lands
  beside the master under its ``*INCLUDE`` name and gets its ``resolved`` path.
  Every file is staged beside its target before the first is put in place, and
  a file with no place on disk (a deck read from a string, or built in memory)
  raises :class:`ValueError` before anything is written:

  .. code-block:: python

     mesh = next(inc for inc in deck.includes if inc.filename == "mesh.k")
     deck.write_in_place([mesh])              # only mesh.k, over its own file

* **One file** -- :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_include`
  writes just one include's own keywords (not its children), by name or by
  :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile`:

  .. code-block:: python

     deck.write_include("mesh.k", "mesh_only.k")

Renaming and moving files
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~HBMToolbox.DynaParser.model.deck.Deck.rename_includes` renames files
*and* rewrites the ``*INCLUDE`` references that point at them, so the tree stays
consistent. Pass a ``{old: new}`` mapping or a ``filename -> new_filename``
callable, and use a path in the new name to move a file into a sub-directory:

.. code-block:: python

   deck.rename_includes({"sub.k": "geometry/mesh.k"})
   deck.rename_includes(lambda name: name.replace(".key", ".k"))

   # or rename as part of the structured write, in one step:
   deck.write_structured("out/", rename={"sub.k": "geometry/mesh.k"})

Moving keywords between files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Provenance is editable, so keywords can be re-homed.
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.move` moves an existing keyword to
another :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile`, and
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.add_keyword_to_file` puts a keyword
(new or existing) into a file *by name*, creating the file -- and the
``*INCLUDE`` marker in the master that pulls it in -- when it does not exist yet:

.. code-block:: python

   deck.move(part, deck.includes.master)              # into the master file

   curve = deck.add_define_curve(99, points=[(0, 0), (1, 2)])
   deck.add_keyword_to_file(curve, "curves.k")        # new file, wired via *INCLUDE
   deck.add_keyword_to_file(mat, "materials.k", create=False)   # must already exist

A following :meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_structured` then
puts each keyword in the file its provenance names, with the master referencing
any file that was created.

One row of a ``*NODE`` or ``*ELEMENT_*`` block is not a keyword of its own;
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.move_row` moves it into the block
of the same kind in the target file (made when there is none) and drops it from
its block, which goes when that was its last row. Its id stays; bring it into the
file's label range with
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.renumber_into_range`:

.. code-block:: python

   nodes = deck.filter("*NODE")[0]
   block = deck.move_row(nodes, 0, deck.includes.by_name("seat.k"))
   deck.renumber_into_range([block], deck.includes.by_name("seat.k"))

Merging another model
~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~HBMToolbox.DynaParser.model.deck.Deck.add_from_file` reads another model
(following *its* includes) and appends its keywords here, attached to this deck's
master so they travel in both flat and structured export;
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.add_deck` does the same from an
already-parsed deck. A relative path resolves against this deck's
:attr:`~HBMToolbox.DynaParser.model.deck.Deck.base_dir` (its master's folder).
Ids are **not** renumbered by either:

.. code-block:: python

   deck.add_from_file("arm.k")

:meth:`~HBMToolbox.DynaParser.model.deck.Deck.merge` is the one that does:

.. code-block:: python

   seat = DynaParser.read("seat.k")
   report = body.merge(seat)          # or offsets=1_000_000, or {"node": ...}
   print(report.summary())
   # merge: 412 keywords added; element +100000, node +100000, part +100
   #   2 external reference(s) left as written, all resolved by the master

Per id kind the seat defines, its ids move by the smallest round offset that
clears the body's (:func:`~HBMToolbox.DynaParser.model.merge.free_offset`): a
block of its own when there is a gap that size, interleaved into unused numbers
when there is not, and never past what an 8-column id field holds in the body's
format. Only ids the seat *defines* move -- a contact naming the body's part set
is an external reference, left as written and checked against the body.

The merge is refused, with a
:class:`~HBMToolbox.DynaParser.model.merge.MergeError` carrying the report and
both decks left as they were, when a shifted id would duplicate one of the
body's, when a shifted keyword no longer writes (``FieldOverflowError`` in the
body's format), or -- with ``strict=True``, the default -- when an id could not
be moved at all: a ``&parameter`` id, an undeclared keyword, a
``*SET_*_GENERATE`` range only partly the seat's. Verbatim blocks are listed in
``report.skipped``: the body's may hide a clash, the seat's keep their ids.

On THUMS AM50 V7.1, forty of its own parts merged back into it move by
+10 000 000 (nodes) and +60 000 (parts, elements) in about four seconds, and
the result validates clean.

**Plan first.**
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.plan_merge` takes the same
decisions with the same code and changes neither deck; it returns the
:class:`~HBMToolbox.DynaParser.model.merge.MergeReport` a merge would, and
``body.merge(seat, plan=plan)`` applies it:

.. code-block:: python

   plan = body.plan_merge(seat)
   for kind, k in plan.kinds.items():           # KindPlan
       print(kind, k.count, (k.low, k.high), k.offset, (k.new_low, k.new_high))
   if plan.refusal is None:                     # else: why it would be refused
       body.merge(seat, plan=plan)

Besides ``kinds`` (per kind: how many ids, their range, the offset, the range
they land in) the report lists ``clashes``, ``overflow``, the ``external`` and
``unresolved`` references, ``dropped``, ``from_source``,
``parameter_conflicts``, ``spans_both`` and ``skipped`` (all below).
``moved`` and ``skipped`` come from a dry run of the id rewrite
(``remap_ids(..., dry_run=True)``), so the plan costs about what the rewrite
does; overflow is judged from the largest ids instead of by writing, against
the narrowest column of the body's format (node, element and part ids sit in
8-wide fields). The merge writes every shifted keyword as its last check, so a
plan with no ``refusal`` can still be refused there.

**More than 8 digits.** A body that already fills the 8-digit id columns (THUMS
V4.1 merged into itself ends just under 99 999 999; a third copy would not fit)
leaves no offset. The plan says so: ``needs_i10`` is true when 10-digit ids
(``*KEYWORD I10=Y``) would hold the shifted ids. ``widen=True`` allows it: an
automatic offset may then use the room up to 9 999 999 999, the body is switched
to I10 (``body.i10``, ``report.i10``) and the shifted keywords are verified by
writing in the format the body ends up in. A deck in LONG format has the room
anyway. Without ``widen`` nothing changes format and the merge is refused as
before.

**Model-wide cards stay the body's.** ``*TITLE`` and the cards of the whole run
-- ``*CONTROL_*`` and the global ``*DATABASE_*`` output cards
(``*DATABASE_GLSTAT``, ``*DATABASE_BINARY_D3PLOT``, ...) -- are kept from the
body: the seat's copy of a card the body has is dropped and listed in
``report.dropped``; a card only the seat has is kept and listed in
``report.from_source``. The rule that tells a setting from content
(:func:`~HBMToolbox.DynaParser.model.merge.is_model_wide`): a ``*CONTROL_`` or
``*DATABASE_`` keyword whose class declares an id reference to anything but a
load curve is *content* -- ``*DATABASE_HISTORY_*`` names nodes or elements,
``*DATABASE_CROSS_SECTION_*`` defines a section -- and is kept and renumbered
like any keyword; one that names at most the curve of its output interval is a
setting. A keyword class with no id declaration counts as content, so nothing
that might hold ids is dropped.

``*PARAMETER`` and ``*PARAMETER_EXPRESSION`` definitions are compared by name:
the same type and value (``7.85e-9`` and ``7.850e-9`` are the same) in both and
the seat's definition is dropped; different values are a
``report.parameter_conflicts`` entry and the merge is refused.

**Scope warnings.** Some places mean "all parts" and will, once merged, take in
the other model too. ``report.spans_both`` lists each, in either deck, with its
keyword and why: a contact side of SURFATYP / SURFBTYP 5 or 6, a blank SURFA on a
single-surface contact, a ``*SET_*_GENERAL`` with an ``ALL`` option. It is a
warning, not a refusal; the answer is usually to restrict that contact or set to
the parts of its own model before merging.

On THUMS V4.1 and V7.1 merged each into a second read of itself the plan takes
about 10 s and the merge about 9 s (+10 000 000 per kind); the merged deck
validates with the dangling references of the two inputs and nothing more
(V7.1's come from the materials file its main file does not include).

Blocks the solver checksums
---------------------------

``*HASH`` and ``*HASH_END`` frame a block of input that LS-DYNA checksums with
SHA256 and lists at the bottom of ``d3hsp`` (with the ``hash`` command-line
option), so a supplier can state that a block has not been modified. That makes
them unlike every other keyword here: what they say is not on their cards, it is
*which keywords stand between them*.

A deck is re-sorted on write -- materials to the materials slot, parts to the
parts slot -- which for a hashed block would leave the two markers standing
around nothing and scatter its contents through the file. So a ``*HASH``
**records what it frames**, and the writer emits those keywords inside it, in
the order they were read:

.. code-block:: python

   block = deck.hash_blocks[0]
   block.title                      # 'supplier restraint model'
   [kw.name for kw in block.members]   # ['*PART', '*MAT_ELASTIC', '*NODE']
   block.is_open                    # True if no *HASH_END closed it

Membership is *recorded*, not moved: the framed keywords stay in
``deck.keywords``, so the model graph, ``validate()``, a renumber and the unit
conversion all still see them. The block holds references and an ordering, not a
copy of the deck.

A block runs to the next ``*HASH_END`` **in the same file**. An ``*INCLUDE``
inside one contributes its *card* to the hashed text, not the file it names, so
the keywords read out of that file are not members. ``*END`` closes an
unterminated block, which keeps what a preprocessor writes after it -- an
LS-PrePost ``*GROUP``, a PRIMER dummy tree -- where it belongs.

What this does **not** do is compute or check the hash. LS-DYNA hashes the text
of the file it read; a deck written back out here is re-rendered from its cards,
so a checksum over the output differs from one over the input for reasons that
have nothing to do with whether the model changed -- a re-padded column is
enough. When a block's certificate has to survive, edit the file rather than the
model: see `Stamping coordinates into a file`_, which rewrites nothing but the
``*NODE`` cards it was given.

Blocks bound to a vendor's license
----------------------------------

``*VENDOR_BEGIN`` and ``*VENDOR_END`` are not in the keyword manual. The first
takes one card -- columns 1-10 the vendor's name, the rest of the line the vendor
string -- and every keyword between the two may use a license key bound to that
string. Outside the block the key is no good, so the block is order-dependent in
the same way as a ``*HASH`` block, and handled the same way: a
``*VENDOR_BEGIN`` records what it frames and the writer emits it inside the
block, in the order it was read.

.. code-block:: python

   block = deck.vendor_blocks[0]
   block.vendor                     # 'ACME'
   block.vendor_string              # everything after column 10, verbatim
   [kw.name for kw in block.members]   # ['-----BEGIN PGP MESSAGE-----', '*INCLUDE', ...]
   block.is_open                    # True if no *VENDOR_END closed it

Whatever stands in the block is a member: an encrypted section (the usual
content), an ``*INCLUDE`` card, a keyword this reader does not know. The vendor
string is kept verbatim -- the key is bound to it -- and a vendor name changed
in the API is padded to its ten columns (a longer one is refused on write).

Unlike a hash, the block **spans includes**: the license holds while the solver
reads the block, so a file an ``*INCLUDE`` inside it reads in is read under it.
A flat write puts that file's keywords inside the block; a structured write
keeps them in their own file, under the ``*INCLUDE`` card the block keeps.

Encrypted keywords
------------------

Vendors often ship materials -- and the load curves they reference -- as
**encrypted** keywords, so that neither the id, the name nor the definition can
be read. LS-DYNA carries the ciphertext as a PGP block bracketed by
``-----BEGIN PGP MESSAGE-----`` / ``-----END PGP MESSAGE-----`` (the content of a
standalone ``.asc`` file, inlined when a model is merged). A deck may hold
several, one per encrypted source.

The parser cannot read inside such a block, so it keeps it **opaque**: each
section is captured verbatim, skipped for parsing (it never pollutes the keyword
in front of it and is not listed among ``unsupported_names``), left out of the
model graph, and written back out unchanged so the deck round-trips with its
encrypted parts intact. List them with
:attr:`~HBMToolbox.DynaParser.model.deck.Deck.encrypted`:

.. code-block:: python

   deck = DynaParser.read("model.k")
   for block in deck.encrypted:
       print(len(block.lines), "lines of ciphertext")   # opaque, but preserved

Because the encrypted material and its curves are preserved as-is, the parts that
reference them by id still solve correctly when the deck is written back.

Building a deck from scratch
----------------------------

The ``add_*`` builders create correctly-formed keywords without hand-writing
cards -- useful for test models, sub-decks and generated geometry:

.. code-block:: python

   from HBMToolbox.DynaParser import Deck, KeywordMarker, EndMarker

   deck = Deck()
   deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
   deck.add_part(1, "shell part", secid=1, mid=1)
   deck.add_shell_section(1).t1 = 2.0
   deck.add_material_elastic(1)
   deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0]})
   deck.add_element_shell(1, 1, [1, 2, 3, 4])
   deck.add(EndMarker.from_block("*END", "*END", []))
   deck.write("new.k")

The run's controls are set with ``set_control_termination`` and
``set_control_timestep``: they change the card the deck has, or add it where
there is none, and take the fields by name (times in the deck's units)::

   deck.set_control_termination(0.15)                   # ENDTIM
   deck.set_control_timestep(tssfac=0.9, dt2ms=-1.0e-6)  # mass scaling to 1 us

A model can carry a card twice (THUMS has two ``*CONTROL_TERMINATION``, in two
files; the one read last wins): both refuse then and name the cards, until
``all_cards=True`` sets every one. A field given as a ``&parameter`` is refused
too -- the parameter is what to change (``deck.set_parameter``).

There are bulk variants (``add_nodes``, ``add_element_shells``,
``add_element_solids``, ``add_element_beams``, ...) that take whole tables
at once; prefer those when adding many entities. A mesh that already lives in
numpy arrays (a d3plot's, say) goes in with no per-element Python through
``deck.add_element_arrays(kind, eids, pids, nodes)`` -- ``kind`` ``"shell"``,
``"solid"`` or ``"beam"``, ``nodes`` an ``(n, k)`` array of node ids -- which
pads and appends exactly as the tuple-based variants do.

Validating a deck
-----------------

:meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate` answers the question a
deck cannot answer about itself: does it *reference* ids it never *defines*, and
does it define any id twice? Both are things LS-DYNA finds at start-up, and both
survive a clean read -- the parser reads a ``*PART`` naming section 12 whether or
not a section 12 exists.

.. code-block:: python

   report = deck.validate()

   if not report:                    # a ValidationReport is falsy when it found something
       for ref in report.dangling:
           print(ref.category, ref.referrer, "->", ref.kind, ref.missing_id)
       for dup in report.duplicates:
           print(dup)

The result is a :class:`~HBMToolbox.DynaParser.model.graph.ValidationReport`,
truthy when the deck is clean (``report.ok``), carrying two lists:

``dangling``
   :class:`~HBMToolbox.DynaParser.model.graph.DanglingRef` records -- *who*
   referred (``category`` / ``referrer``), *what kind* of thing it wanted
   (``kind``) and *which id* was missing (``missing_id``). Covered: a part's
   section, hourglass and material; an element's nodes; a node set's nodes and a
   part set's parts; and the curves, tables and functions a ``*DEFINE_FUNCTION``
   or ``*DEFINE_CURVE_FUNCTION`` names **inside its expression text**. That last
   one is not a card field -- it is an ``LC601`` / ``TC7`` / ``FUNC3`` written
   into a formula -- so nothing that walks fields would ever see it, and all
   three prefixes resolve against the one shared curve index (see *Coverage*
   above). An unresolvable ``&name`` is not reported here: an unknown parameter
   is the parameter sweep's business, not a missing curve.

   And every other reference the id registry
   (:mod:`~HBMToolbox.DynaParser.model.ids`) declares: a contact's surfaces (read
   by their type code -- SURFATYP = 2 is a part set), a nodal rigid body's node set,
   a joint's nodes, a ``*MAT_ADD_EROSION``'s material, an element's part. The
   ``category`` is the keyword (``contact_automatic_surface_to_surface``) and the
   ``referrer`` its own id, else its title, else its place among keywords of
   that name (``#2``). Many material columns hold *either* the quantity or,
   under one sign, a curve id -- ``*MAT_MUSCLE``'s ALM is an activation level
   when positive and the id of an activation curve when negative -- so a column
   is only checked when the value it holds names a curve: ALM = 3.0 does not ask
   for curve 3. Which sign, and under which option, is declared once in the
   registry (:class:`~HBMToolbox.DynaParser.model.ids.NumberRef`), which is also
   what makes a renumbering move those ids. A ``&name`` is resolved first.

   Two narrowings, both for a file that is a leg of a model rather than all of
   it: a part's material, and an element's part, are only checked when the deck
   defines any materials / any parts at all.

``unverified``
   :class:`~HBMToolbox.DynaParser.model.graph.UnverifiedRef` records -- a
   reference whose id no parsed keyword defines, where the deck holds a block
   kept *verbatim* whose name says it could (``because``): an unsupported
   ``*DEFINE_COORDINATE_VECTOR`` for a coordinate system id. Not a finding about
   the model, a limit of the read -- so it leaves ``ok`` alone and makes
   ``complete`` false.

``duplicates``
   :class:`~HBMToolbox.DynaParser.model.graph.DuplicateId` records -- an id
   defined more than once within a category, with the count. The categories are
   ``node``, ``part``, ``section``, ``material``, ``hourglass``, and one per
   element family (``element_shell``, ``element_solid``, ...). Elements are
   counted per family because that is their identity: LS-DYNA lets a shell and a
   solid both be element 5, so a deck numbering each family from 1 is correct and
   is not reported. Ids are resolved through ``&name`` parameters first, so two
   cards that resolve to the same number collide even when they are written
   differently.

This is the check that names the id itself; the coverage lists on the
:doc:`Tools reports <checks>` are the complementary half -- they say what a
*measurement* could not look at, and deliberately leave naming the bad id to
here.

Comparing and linting
---------------------

Two decks cannot meaningfully be compared as *text*: the writer legitimately
reformats values -- a real re-emitted through Python's shortest ``repr``, a node
coordinate off by a rounding error, a re-padded field -- so a textual diff fills
with changes that are not changes.
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.compare` (and the underlying
:func:`~HBMToolbox.DynaParser.compare.compare`) compares on the **value** level
instead. It matches entities by *identity* across the two decks -- nodes by id,
elements by ``(family, id)`` so a shell and a solid that share an id do not
collide, parameters by name, and parts / sections / materials / sets / curves by
their id field -- then diffs each matched pair field by field.

Values are *typed*. Text (a title, a flag, a ``&parameter`` reference) and
integers must match exactly -- a title ``001`` is not the title ``1``, and a
string is never read as a number. Reals follow a **tolerance profile**:

* ``eps`` (default ``1e-6``) is the *absolute* tolerance of node coordinates
  only, the ``*NODE`` ``x`` / ``y`` / ``z`` columns, which are lengths;
* every other real -- a density, a modulus, a shell thickness -- is equal when
  ``abs(a - b) <= atol + rtol * max(abs(a), abs(b))``, with ``rtol`` (default
  ``1e-9``) and ``atol`` (default ``0``). A tolerance relative to the value is
  the only one that fits a density of 1e-9 t/mm\ :sup:`3` and a modulus of
  2e5 MPa alike; ``1e-9`` is the smallest round value for which a body model
  read, written and read again compares equal -- though the writer's 10-wide
  fields round a computed real to about five digits (``rtol=1e-5``);
* ``eps=0, rtol=0, atol=0`` compares exactly. Equal infinities and two NaNs
  are equal; any other non-finite value differs.

Cosmetic reformatting and small rounding therefore never register as a
difference.

A keyword is paired by its **identity**, which the comparison takes from the id
registry (:mod:`~HBMToolbox.DynaParser.model.ids`, the table that already says,
for every registered keyword class, which field *defines* an id and of which
kind). The identity is ``(kind, id)`` -- the id's *namespace* -- so what LS-DYNA
numbers together is one entity whatever the keyword is called:

* a material whose **type changed** (``*MAT_ELASTIC 7`` became ``*MAT_RIGID 7``)
  is one material, not one removed and another added. The report names it after
  the new keyword and carries ``field="keyword"`` (old name -> new name); the
  fields the two types share by name are compared as for any pair, a field only
  one type has is a change as any other field one side lacks, and collections both
  classes declare alike are compared by that meaning. Curves, tables and
  functions share one namespace the same way;
* the namespaces differ where LS-DYNA numbers them apart: ``*SET_NODE 1`` and
  ``*SET_PART 1`` are two entities, as are a part and a section of one id;
* a keyword whose id is bulk (nodes, elements, a table of keyed rows) or that
  defines none (``*CONTROL_*``, a constraint that only names a rigid body) has no
  identity of its own and is handled as described below. Where a class holds
  several scalar definitions the first is the identity, and a composite rule
  (``*CONSTRAINED_RIGID_BODIES``: the lead and the merged part) is declared by
  name.

``*MAT_024`` and ``*MAT_PIECEWISE_LINEAR_PLASTICITY`` are one material, and
``_TITLE`` is not part of the name (a title added to a keyword is one changed
``title``, not a keyword removed and another added). A class states its identity
itself
(:attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.identity_fields`) where the
registry cannot: for a field it knows only as a *reference* (a ``*MAT_ADD_EROSION``
is identified by the ``mid`` it extends, paired as ``(name, id)``, so it does not
collide with that material), for an id nothing refers to (a contact's ``cid``) or
``()`` for "none". The first id-like field of a fixed list is the identity only
for a keyword the registry has no declaration for -- one the parser does not
model. Two keywords that end up with one identity anyway (an invalid deck) are
never collapsed into one: both are matched by content, like keywords with no id.

A contact that **gained or lost the** ``_ID`` **option** is one contact that was
given (or lost) an id, not one removed and another added. Among the keywords left
over, one with the option and one without, of the same class and the same name
without ``_ID``, are paired by content (identical first, then the most alike,
never by position) and reported as one entity, named after the keyword that has
the id, with ``field="cid"`` (``None`` -> id, or the reverse) and the differences
of every other field. The same holds for the other keywords whose ``_ID`` option
adds an id (a spot weld's ``wid``). A *changed* id is a new keyword: removed and
added.

The *layout* of a deck is not part of the model either. A keyword with no id at
all (``*CONTROL_*``, a constraint that only names a rigid body, an unsupported block) is matched by
its **content**: same-named blocks with identical values pair off whatever their
positions, so writing two of them in the other order is not a difference; the
leftovers pair by similarity, so a block that both moved and was edited still
reports its edited field rather than a wholesale rewrite; only what is left after
that falls back to order of appearance. How definitions are grouped into blocks
does not matter either -- two ``*SECTION_SHELL`` definitions under one keyword
and one keyword each read as the same two sections.

Keywords the parser does not model (``deck.unsupported``, and the ones kept as
text such as ``*CONTACT_INTERIOR``) are compared too: their cards are broken into
tokens the way any card is (fixed width, free or long), numbers compared within
the tolerance profile and text exactly, so ``1,3.`` against ``         1       2.0``
is a changed value and ``1,2.`` against it is not. The columns are cut in the
format the block was *read* in (``RawBlockKeyword.read_mode``: the deck's
``*KEYWORD LONG=Y`` / ``I10=Y``, or a ``+`` / ``-`` / ``%`` suffix), so a block of
a LONG deck compares with the same block of a standard one. An unsupported
keyword has no schema, hence no known default: an extra field or card of zeros is
*indeterminate* (below), an extra non-zero one a change. Encrypted blocks are
compared as text.

A *collection* is compared as what it means
(:attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.compare_collections`, declared
per keyword class):

* **a set** -- the ids of a ``*SET_*_LIST`` / ``_ADD`` (and a part tree's
  components) are an unordered set; the report names the ids only the old or only
  the new deck has (``removed`` / ``added`` with ``field="ids"``), and a repeated
  id means nothing. ``*SET_*_GENERATE`` ranges compare as the ids they cover, and
  a set listed in one deck and generated in the other compares by its members
  (reported as ranges; the changed keyword is formal). The ``_COLLECT`` blocks of
  one set id are one set, as LS-DYNA unites them.
* **keyed rows** -- the rows of ``*BOUNDARY_SPC_NODE``, ``*INITIAL_VELOCITY_NODE``,
  ``*LOAD_NODE_POINT`` and the like each carry their own node (or part) id. The
  rows of every block with that name, id and header (a heading, a header card) are
  pooled -- how they are split over blocks is layout -- and each row is an entity
  of its own, ``*BOUNDARY_SPC_NODE nid=2`` (``nsid=`` for a ``_SET`` variant,
  where the value is a set id); a key that occurs twice keeps both rows
  (``... #1``). Headers are the same when their values are (within the tolerance,
  a blank equal to its default). Blocks whose headers differ are pools of their
  own, paired in order, so a changed heading is one difference. A table whose keys are unique
  is compared a column at a time.
* **a sequence** -- curve points, ``*SET_*_GENERAL`` entries and function text
  keep their order, but are aligned (:class:`difflib.SequenceMatcher`) so that an
  inserted point is one ``added`` difference (``points[1]``), not a difference at
  every point after it; a changed ordinate stays a change of that field
  (``points.o[2]``). Beyond 5000 rows the alignment is skipped and the rows are
  compared by position. The same holds for the options of a
  ``*DEFINE_TRANSFORMATION``, the plies of a ``*PART_COMPOSITE``, the ids a
  ``*DATABASE_HISTORY_*`` asks for (all its blocks with the same name and header
  are one list, in deck order) and the owned curves of a ``*DEFINE_TABLE``
  (its values and curves, or the rows of a ``*DEFINE_TABLE_2D`` / ``_3D``),
  which the table's order makes meaningful.
* **segments** -- a ``*SET_SEGMENT`` is a set of segments, each its ordered node
  tuple (the orientation counts), so its rows are keyed by ``n1, n2, n3, n4`` and
  their attributes compared (``*SET_SEGMENT 5 n1=1,n2=2,n3=3,n4=4``): writing the
  segments in another order is not a difference, reversing one is.
* **by position** (``"position"``) -- where the index *is* the meaning
  (integration-point angles of a section) or the meaning is not known (the cards
  a keyword keeps as tokens, a friction pair list, the data cards of an initial
  stress): entry by entry, as every undeclared attribute. It is declared, and a
  test fails for a registered class that holds a table, list or array and does not
  say, so a new class has to decide.

The nodes of a ``*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY`` or an
``*AIRBAG_REFERENCE_GEOMETRY``, the shells of an
``*AIRBAG_SHELL_REFERENCE_GEOMETRY``, the foam reference nodes and the rows of a
``*DEFINE_STAGED_CONSTRUCTION_PART`` are keyed rows too.

The input format a keyword was read in (a ``+`` after its name, an ``*INCLUDE +``,
a master ``*KEYWORD LONG=Y``) is not part of the model: the values compare, not
the widths they were written in.

Nor does what the writer normalises: a deck compares equal to its own output.
A card's unused (reserved) columns are not compared -- the writer leaves them
blank whatever the source held. How many optional cards a contact carries is
not compared at all. And a keyword is paired by the name the writer gives it, so
``*CONTACT_..._ID_BEAM_OFFSET`` and ``..._BEAM_OFFSET_ID`` are one contact.
THUMS AM50 V4.1 compares equal to its written output, exactly.

A keyword defined once per model (the ``*CONTROL_*`` keywords,
``compare_singleton``) is its last block: a deck that writes
``*CONTROL_TERMINATION`` twice compares as the second one, and
``report.diagnostics`` says so. A ``*CONTROL_*`` keyword keeps its cards as
written, but they are compared by field name (``cards.endmas``), so a blank meets
its documented default. ``*PARAMETER`` names are case insensitive, as the input
is; a name defined twice is its first definition ("EQ.1: ... ignore the new
definition (default)"), or its last where ``*PARAMETER_DUPLICATION`` accepts the
new one (DFLAG 2 or 4), and a node or element id written twice is its last row --
each named in ``report.diagnostics``.

**Three outcomes.** LS-DYNA reads a blank field (or a card left out) as the
field's default, which is not always zero. A blank against a value is therefore
judged by what the default is:

* the default is **known** (documented in the LS-DYNA manual, see below; or the
  field's :class:`~HBMToolbox.DynaParser.core.field.Field` ``default``, or the
  keyword's ``compare_defaults``: a slip ring's ``ltime``)
  and the value equals it: a **formal** difference
  (``Difference.kind == "formal"``), listed in ``report.formal``, counted as
  equal; an explicit zero against a non-zero default is **indeterminate** (is a
  zero the default? see below), any other value is a change;
* the default is **not known** and the value is an explicit zero: the
  difference is **indeterminate** (``report.indeterminate``). Most defaults are
  zero, but nothing here says this one is -- ``ro`` of ``*MAT_ELASTIC`` absent
  against ``0`` (the manual gives it no default);
* any other value against a blank is a change.

**Where the defaults come from.** The manual's cards each have a ``Default`` row,
or -- when the row is missing or says ``↓`` (Appendix V of the manual) -- the
variable list states the default. ``HBMToolbox.DynaParser.defaults`` holds those
of the R16 manual (``DEFAULTS_VERSION``, ``documented_defaults("*MAT_024")``),
extracted by ``HBMToolbox/DynaParser/defaults/extract_manual.py`` into
``r16.json`` -- facts only (keyword, field, value), not manual text. They are
used for the releases back to R12 too (the defaults hardly change between
them); there is no version switch, and ``report.defaults`` names the source
(``"R16"``). Only what could be verified is in it:

* the card has to be one of the parser's own cards of that keyword (the manual's
  variable names and the card's field names agree, in order; checked renames,
  should there be any, go in ``extract_manual.ALIASES``);
* the value has to be a plain number (``0``, ``0.0``, ``1.0``, ``-1``, ``1e20``;
  not ``none``, ``see ...``, ``T1`` or a formula). A power of ten whose raised
  exponent the text lost (``1020`` for 10^20) is recovered from the PDF's word
  boxes when the extractor reads a PDF, and is none when it reads text;
* a card the manual makes conditional on a value (``Include this card if
  ELFORM = 2``) counts: its default says what the field is when blank wherever
  the field is read. A field that gets different defaults on several cards of
  one keyword has none;
* a variable list states a default only as one ``EQ.0: ... (default)`` line, or
  an unconditional ``The default is <n>``.

A documented default is a *fact about the blank*, not an equivalence of ``0``: a
blank ``sofscl`` is ``0.1``, so an explicit ``0`` there is indeterminate, not a
formal difference. The manual defaults rank below ``Field.default`` and
``compare_defaults``. When a new manual arrives, run (needs ``pdftotext``)::

    python -m HBMToolbox.DynaParser.defaults.extract_manual \
        Documentations/LS-DYNA_Manual_Vol_I_R16.pdf Documentations/LS-DYNA_Manual_Vol_II_R16.pdf

and review the printed counts (matched / mismatched / skipped cards);
``--phrases FILE`` writes the manual sentences behind ``zero_means_default``.
What the extractor cannot read goes into the keyword class by hand
(``compare_defaults``, each line with the manual page it comes from).

**Documented options.** The same manual's variable lists also say which values a
coded field takes (``EQ.0: INID is a node ID``, ``GT.0: Part ID``).
``documented_options(keyword, field=None)`` gives them as ``(code, short label)``
tuples -- ``documented_options("*CONSTRAINED_INTERPOLATION", "ityp")`` is
``[("0", "INID is a node ID"), ("1", "INID is a node set ID")]``; without
``field`` a ``{field: [...]}`` dict, ``[]`` / ``{}`` for an unknown keyword.
``is_choice_code(code)`` is true for a plain value (``"0"``, ``"-1"``) and false
for a relation (``"GT.0"``), which a menu offers differently. The data is
``options_r16.json`` (Vol I, and Vol II for the materials:
``documented_options("*MAT_RIGID", "cmo")``), written by
``defaults/extract_options.py`` (by hand: ``python -m
HBMToolbox.DynaParser.defaults.extract_options <Vol I pdf> <Vol II pdf>``):
only fields of ours with at least two entries, and a label of 60 characters at
most per entry, not the manual's text.

**Documented descriptions.** The same variable lists give each field a one-line
description, for a tooltip. ``documented_description(keyword, field=None)``
returns the text (``""`` if the field has none) --
``documented_description("*MAT_ELASTIC", "ro")`` is ``"Mass density"`` -- or,
without ``field``, a ``{field: text}`` dict; an unknown keyword gives ``""`` /
``{}``. A keyword class or any of its names works, as for
``documented_options``. The text is the first sentence or clause of the
manual's description, cleaned (hyphenation, headings, ``EQ.x:`` lists, formulas
cut off) and at most 120 characters, an ellipsis marking a cut -- a short
phrase, not the manual's wording; a field that two cards of a keyword describe
differently has none. The bulk keywords read as columns (``*NODE``,
``*ELEMENT_*``) have no cards: their columns (``FIELDS``, ``THICKNESS_FIELDS``,
...) are matched instead, and a variable for a numbered run (``Ni``, "Node i")
describes each of ``n1``, ``n2``, .... The data is ``descriptions_r16.json``, written by
``defaults/extract_descriptions.py`` (by hand: ``python -m
HBMToolbox.DynaParser.defaults.extract_descriptions <Vol I pdf> <Vol II pdf>``,
needs ``pdftotext``).

**Defaults that depend on other values.** Some defaults are a formula of the
keyword's other fields: ``T2`` of ``*SECTION_SHELL`` is ``T1``; ``NIP`` is 2 for
the 3D shells and 1 for the 2D formulations; ``AET`` of ``*SECTION_SOLID`` is 4
for ``ELFORM 7``; ``S`` of ``*MAT_DAMAGE_2`` is ``SIGY / 200``; ``MAXPAR`` of a
contact depends on the contact option. A keyword class declares them in
``compare_default_rules = {"field": rule}``, where ``rule(values, name)`` gets the
keyword's ``{field: value}`` (and ``values["$name"]``, its name) and returns the
default or ``None`` (building blocks in ``HBMToolbox.DynaParser.defaults.rules``:
``same_as``, ``when``, ``divided``). A rule is evaluated for each keyword and read
in the deck whose field is blank: a blank ``nip`` of an ``ELFORM 13`` shell is
judged against 1, a blank one of an ``ELFORM 2`` shell against 2. A rule that
returns ``None`` leaves the static default (or none) in force.

**Defaults another keyword decides.** A few blanks the manual leaves to another
keyword of the same deck, and they are read there (in the deck the blank is in):
``ELFORM`` of ``*SECTION_SHELL`` blank or 0 is ``THEORY`` of ``*CONTROL_SHELL``
(2 without one); ``IHQ`` of ``*HOURGLASS`` blank or 0 is that of
``*CONTROL_HOURGLASS`` (without one it depends on the element type, and nothing is
claimed); a shell element's ``THIC1`` .. ``THIC4`` blank or 0 is the thickness of
its part's ``*SECTION_SHELL``. So ``*ELEMENT_SHELL`` and an
``*ELEMENT_SHELL_THICKNESS`` that writes the section's thickness compare equal
(the keyword form is a formal difference where it differs only by ``_THICKNESS``
or ``_OFFSET``). The rules are in ``compare._DeckContext``. ``*PART`` ``HGID 0``
against an ``*HOURGLASS`` card with the control values is not one of them: an id
against none is a change.

**Is an explicit zero the default?** LS-DYNA's reader fills blank fields with 0
and then replaces the 0 by the default (Appendix V), but "almost always" is not
always: a slip ring's ``ltime`` of 0 may be meant literally. So the comparison
treats a zero as the default only where the manual's *text* says so for that field
("EQ.0.0: Default set to 1.0", "EQ.0.0: Set to 2 integration points"; the fields
are ``zero_means_default`` in ``r16.json`` and in a class's
``compare_zero_means_default``): there a blank, a 0 and the default are one value
(a ``formal`` difference). In every other field a 0 against a blank or the default
stays *indeterminate*. For decks from pre-processors that write every card as
zeros there is a profile option::

    report = deck_a.compare(deck_b, zero_is_default=True)

which reads an explicit 0 as the known default in *every* field that has one (and
shows ``zero_is_default`` in the report's first line). A zero against a field with no
known default is still undecided, and a zero against another value a change.

A field present on one side only is a blank on the other: nothing is dropped
for being zero. ``report.status`` is ``"different"`` when anything is known to
differ, else ``"indeterminate"`` when anything is undecided, else ``"equal"``.
``bool(report)`` is true **only for equal**: an undecided comparison is not a
proof, so ``assert a.compare(b)`` fails on it, and
:class:`~HBMToolbox.Tools.change.ChangeCheck` reports an indeterminate entry as a
change.

``report.diagnostics`` lists what the comparison had to guess without changing
the status: an identity that occurs more than once and was given up (those
keywords are matched by content), same-named blocks paired by similarity or by
position, keyed blocks with different headers paired in order.

.. code-block:: python

   old = DynaParser.read("baseline.k")
   new = DynaParser.read("modified.k")
   report = old.compare(new)          # or compare(old, new); eps=, rtol=, atol=, zero_is_default= set the profile

   if not report:                     # falsy unless the decks are proven equal
       print(report.status)           # "different" or "indeterminate"
       print(report)                  # ... a ready-made summary of every difference
       for d in report.differences:   # ... or handle them one by one
           print(d.kind, d.entity, d.field, d.old, d.new)

The result is a :class:`~HBMToolbox.DynaParser.compare.ComparisonReport` -- lists
of :class:`~HBMToolbox.DynaParser.compare.Difference` records, each carrying a
``kind`` (``"added"`` / ``"removed"`` / ``"changed"``, ``"indeterminate"``,
``"formal"``), the ``entity`` and ``field`` it touches, and the ``old`` / ``new``
values (an ``"added"`` / ``"removed"`` that has a ``field`` is a member of a
collection, not the entity). ``report.differences`` holds the real ones,
``report.indeterminate`` and ``report.formal`` the others. ``str(report)`` has
the status in its first line and a block each, in that order::

    different: 3 difference(s) (eps=1e-06, rtol=1e-09, atol=0, defaults=R16):
      + node 9
      - shell 20
      ~ *PART 3.values.secid: 12 -> 14
    1 indeterminate (blank vs zero, no known default):
      ? *MAT_ELASTIC 7.values.ro: None -> 0.0
    1 formal difference(s) (blank vs known default):
      ~ *SECTION_SHELL 12.values.shrf: None -> 1.0

:class:`~HBMToolbox.Tools.change.ChangeCheck` groups the same diff per keyword
family and per part, locates it (``file:line``) and judges it;
``scripts/compareModels.py`` is its command-line front end.

Linting catches a subtler problem:
:func:`~HBMToolbox.DynaParser.lint.find_stray_empty_lines` flags a blank line in
the middle of a *list* keyword (``*NODE``, ``*ELEMENT_*``, a set's member list),
where LS-DYNA reads the blank as the end of the list and silently drops every
record after it. A blank *card* inside a fixed-card keyword (a material, section,
...) is left alone -- there it legitimately means "use the defaults".

For a program that shows a deck *as text* -- an editor -- parsing is too slow
to follow each keystroke. :mod:`HBMToolbox.DynaParser.textindex` works on the
bytes: :func:`~HBMToolbox.DynaParser.textindex.keyword_index` finds every
keyword line (offset, line number, name; a twentieth of a second for a 230 MB
deck), and :func:`~HBMToolbox.DynaParser.textindex.block_label` parses one block
alone and says what it defines -- ``(id, title)`` per item, a ``&parameter`` id
as written, an error message instead of an exception for a half-typed block.
:func:`~HBMToolbox.DynaParser.textindex.label_blocks` yields them a block at a
time, so a window can fill its overview while it stays responsive::

    from HBMToolbox.DynaParser.textindex import keyword_index, label_blocks

    data = open("model.k", "rb").read()
    index = keyword_index(data)
    for i, label in label_blocks(data, index):
        print(index.lines[i] + 1, index.names[i], label.entries)

:func:`~HBMToolbox.DynaParser.textindex.field_at` says which field stands at a
line and column of a block -- name, columns, type, the manual's description
and default, and the kind of id it names (``mid`` names a ``material``; a
set's member columns ``id1`` .. ``id8`` the set's kind), and whether the block
defines that id or refers to it. It parses the block alone and writes it back,
noting which card wrote each line
(:func:`~HBMToolbox.DynaParser.core.card.trace_cards`), then pairs the block's
lines with the written cards of the same values; free-format lines go by their
commas. Only the first lines of a mesh block are read: rows past them continue
their pattern (an element and its thickness card in turn).
:func:`~HBMToolbox.DynaParser.textindex.block_fields` gives the fields of all
lines at once, :func:`~HBMToolbox.DynaParser.textindex.header_line` the ``$#``
comment naming a card's columns.
:func:`~HBMToolbox.DynaParser.textindex.align_card` puts the values of a card
line into their columns (numbers right-, ``&parameter`` and text left-justified;
free format and values typed out of place included) and reports what does not
fit; :func:`~HBMToolbox.DynaParser.textindex.find_references` finds the fields
that name an id of a kind -- the uses of material 7, of curve 12 (a material's
``-12`` counts, its ``12`` does not) -- 0.2 to 0.4 s in a 230 MB deck.

Checking and making blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~HBMToolbox.DynaParser.textcheck.block_problems` finds what is wrong in
one block, as marks (line, column, width, ``"error"`` or ``"warning"``) a window
can underline: an unknown keyword, text in a number field, a real number in an
integer field, a value across a field boundary, two values in one field, a value
past the card's last column, a blank line that stops a list (the rule of
:func:`~HBMToolbox.DynaParser.lint.find_stray_empty_lines`), a block the reader
cannot parse (at the line it fails on) and, if the caller passes the names of the
defined parameters, a ``&name`` that none defines. A 2 KB block takes a fraction
of a millisecond. A block above ``BULK_BYTES`` of a list keyword (nodes,
elements) is screened by column on the bytes with numpy and only the rows that
fail the screen are checked exactly: a 139 MB element block in about 2 s.

:func:`~HBMToolbox.DynaParser.textcheck.keyword_template` makes a new block for a
keyword: keyword line, title line, a ``$#`` header over every card and the cards as
the writer writes a fresh keyword, with ``ident`` put in the field the keyword
defines. :func:`~HBMToolbox.DynaParser.textcheck.keyword_names` lists the names it
can make (options spelled out, the contact interface types), each with a one-line
description. A template read back by :func:`block_problems` has no problems.
:func:`~HBMToolbox.DynaParser.textcheck.id_problems` warns of the part, material,
section and curve ids a block names that the caller does not know as defined.

.. code-block:: python

   from HBMToolbox.DynaParser.textcheck import block_problems, keyword_template

   block = keyword_template("*MAT_ELASTIC_TITLE", ident=7)
   assert block_problems(block) == []
   for p in block_problems(b"*MAT_ELASTIC\n         1  7.8e-06       abc       0.3\n"):
       print(p.line, p.column, p.width, p.severity, p.message)


.. _sensor-keywords:

Sensors
-------

The whole ``*SENSOR_`` family of LS-DYNA R16 is read, edited and written, each
with the ``_TITLE`` option: ``*SENSOR_CONTROL`` (card 1 by ``TYPE``),
``*SENSOR_DEFINE_CALC-MATH``, ``_ELEMENT`` (+ ``_SET``, ``_UPDATE``), ``_FORCE``,
``_FUNCTION`` (any number of sensors, ``SENS1`` negative = the count), ``_MISC``
(``I0``..``I5`` by ``MTYPE``), ``_NODE`` (+ ``_SET``, ``_UPDATE``),
``*SENSOR_SWITCH``, ``*SENSOR_SWITCH_CALC-LOGIC`` (``+`` continuation cards) and
``*SENSOR_SWITCH_SHELL_TO_VENT`` (+ ``_ID``, up to 15 optional cards). Several
definitions in one block are separate keywords; a blank ``SETOPT`` card is kept,
and an element set sensor read without one is written under a keyword line of
its own, since in a block of several LS-DYNA wants the card of each.

Sensors share one id space (``sensor``), switches another (``sensor_switch``),
controls have their own kind (``sensor_control``). ``CALC-MATH`` inputs and
``CALC-LOGIC`` switches keep their sign through a renumbering. A control's
``TYPEID`` follows its ``TYPE`` (``CONTACT`` a contact, ``AIRBAG`` an airbag,
``ELESET`` a set chosen by ``ESTYP``, ``CURVE`` a curve, ...); the types that
name no numbered entity (``FUNCTION``, ``EM``, ``SPC``, ``PRESC-MOT``,
``PRESC-ORI``, ``CONSTRL``, ``M PRESSURE``, ``PZBC``, ``BPWPN``) are left alone.
``SENSOR(cntlid)`` in a curve function counts as a reference to the control.
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.reduce` keeps a control whose target
is kept, with its switches and sensors.

Drop-down values of a field are in ``FIELD_CHOICES`` of the class and
``field_choices(field, values)`` (``MISC`` ``I0`` depends on ``MTYPE``).

:func:`~HBMToolbox.Tools.sensors.read_sensor_network` reads the chain into
dataclasses and :meth:`~HBMToolbox.Tools.sensors.SensorNetwork.text` writes it
readably (``switch 103 = (11 or 12 or 13) and (14 or 15)``);
:class:`~HBMToolbox.Tools.sensors.SensorCheck` finds undefined sensors,
switches, controls and functions, cycles, a negative ``SWIT1``, an unknown
``CALC``, a wrong ``FUNCTION`` sensor count, set sensors of different sets
combined, ``SETOPT`` misuse and duplicate ids. :class:`~HBMToolbox.Tools.change.ChangeCheck`
runs it as the ``sensors`` audit.
