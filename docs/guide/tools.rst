Tools
=====

``HBMToolbox.Tools`` is the layer above the parser: result readers, mesh
operations, quality checks and exporters. Everything here takes a
:class:`~HBMToolbox.DynaParser.model.deck.Deck` (or a result file) and works on
whole models, vectorised over the columnar node/element tables.

The rule the package keeps: **Tools may import DynaParser, never the other way
round.** The generated API is under :doc:`../api/tools`; the injury criteria have
their own chapter, :doc:`injury`.

.. code-block:: python

   from HBMToolbox.Tools import Binout, MeshSmoother, MeshQuality   # etc.

What a deck holds
-----------------

:func:`~HBMToolbox.Tools.summary.summarize` reduces a deck to one page: the
files it is made of, nodes and elements by keyword, the parts that carry the
mesh (largest first, with their section and material type), the material,
section, set, contact and constraint types it uses, what the reader kept
verbatim, and what could not be found. It also reports the two states a count
alone would hide -- parts that own no element, and elements whose part id no
``*PART`` defines.

.. code-block:: python

   from HBMToolbox.Tools import summarize

   s = summarize(deck, top=15)
   print(s.text())          # the page
   s.to_dict()              # the same as plain, JSON-ready data

Every list is cut to ``top`` entries and says so (``parts_total`` beside the
rows shown), because a whole-body model's part table is not a summary: THUMS
AM50 V4.1 comes to about 4 700 characters, in under a tenth of a second.
**Names and ids are always in; values are not a given** -- the bounding box,
parameter values and the termination time are left out with ``values=False``,
which is the one switch to reach for when the summary goes to a reader that
should see no more of a licensed model than it needs.

What depends on parts
---------------------

Before parts are deleted, renumbered or replaced, the question is what else
points at them. :func:`~HBMToolbox.Tools.references.part_references` answers it
in four groups: the parts' elements (counted per block); the part, node,
element and segment sets that hold the parts, their nodes or their elements;
everything else naming a part id or one of their nodes -- contacts on the part,
rigid-body merges, dampings, assemblies, boundary conditions on its nodes; and,
one level up, what uses those sets (a contact on a part set holding the part).

.. code-block:: python

   from HBMToolbox.Tools import part_references

   print(part_references(deck, [81000101]).text())

It reads the library's id-reference declarations rather than a list of field
names, through :func:`~HBMToolbox.DynaParser.model.ids.find_references` -- the
reading half of ``remap_ids``, which answers the same question for any id kind
(``ids.find_references(deck.keywords, ids.PART_SET, [100])``). A keyword whose
ids are not declared, a ``&parameter`` in an id field, and a block the reader
kept verbatim are each named as not searched, so ``complete`` says whether the
list can be trusted to be all. THUMS AM50 V4.1, two femur parts: under half a
second.

The other way round, :func:`~HBMToolbox.DynaParser.model.ids.unreferenced` lists
what is defined and named by nothing -- a material no part takes, a section left
over, a curve no material or load reads, a set nothing uses, a part without
elements -- in one walk over the same declarations:

.. code-block:: python

   from HBMToolbox.DynaParser.model import ids

   found = ids.unreferenced(deck.keywords, unread=deck.unsupported_names)
   for kind, report in found.items():
       print(kind, sorted(report.ids), "" if report.complete else "(not a proof)")

Only direct references count (a part named only by a set nothing uses is still
used), and nodes, elements and what acts by being there (contacts, joints,
sensors) are left out unless asked for in ``kinds``. A ``&parameter`` in an id
field, an undeclared keyword or a block kept unread may hide a use: they are
listed in ``skipped``. THUMS AM50 V7.1: under a tenth of a second.

What is held, moved and set going
---------------------------------

A ``*BOUNDARY_SPC_SET`` names a set, a local system and six flags; which nodes
are held, and along what, takes three look-ups. :mod:`HBMToolbox.Tools.boundary`
does them: ``conditions(deck)`` returns every ``*BOUNDARY_SPC``,
``*BOUNDARY_PRESCRIBED_MOTION`` / ``_FINAL_GEOMETRY`` and ``*INITIAL_...``
condition with its nodes (or elements) and the **global** directions it holds
or moves them along -- sets expanded, ``*DEFINE_COORDINATE_...`` and
``*DEFINE_VECTOR`` applied, ``&parameters`` resolved.

.. code-block:: python

   from HBMToolbox.Tools import boundary

   for c in boundary.conditions(deck):
       print(c.kind, c.text(), len(c.nodes), "node(s)")

``conditions_of(deck, keyword)`` reads one card against the deck, also a card
that is not in it. What cannot be worked out is said in ``Condition.notes``
(in ``text()`` too): a set the deck does not define, the box of an
``*INITIAL_VELOCITY``, a DOF that is not covered. ``boundary.unread(deck)``
names the boundary and initial keywords that the parser does not model.
:mod:`HBMToolbox.GlView.symbols` makes the shapes to draw them with: arrows,
cones, turning arrows and rings, as triangles.

:mod:`HBMToolbox.Tools.constraints` answers in the same way for the
``*CONSTRAINED_`` cards -- nodal rigid bodies, extra nodes, merged rigid
bodies, interpolations, spot welds, joints and joint stiffnesses: the nodes a
card ties, and in ``Condition.hub`` those they are tied to.

The library, described for a language model
-------------------------------------------

A language model writing a script against this library has never seen it in
training. :func:`~HBMToolbox.Tools.reference.api_reference` is what to give it
instead: a few thousand tokens of *"to do X, call Y"*, organised by task --
reading and writing, finding parts, changing values, geometry, ids, building,
checking -- with a runnable example and the caveat a newcomer gets wrong
(``rotate`` takes radians, a section may be shared with parts outside the
request, a report is a pass only when it is ``complete``).
:func:`~HBMToolbox.Tools.reference.api_help` gives the full signature and
docstring of any name, and suggests close names for one that does not exist.

.. code-block:: python

   from HBMToolbox.Tools import api_help, api_reference

   text = api_reference()           # markdown, ~3 700 tokens
   print(api_help("Deck.reduce"))   # signature + docstring

or ``python -m HBMToolbox.Tools.reference [NAME]`` from the shell.

The selection of tasks, names, examples and notes is kept by hand in
``TOPICS``; the signatures and summary lines are generated from the code at
render time. What could drift is the selection, so the test suite resolves
every name the reference mentions and runs every example against a small
deck -- a rename fails there, not in front of a model.

Running scripts against a working copy
--------------------------------------

:class:`~HBMToolbox.Tools.runner.Workspace` is "try this script on a copy". It
reads a deck once, writes it into a directory of its own as version 0, and runs
Python scripts against that copy in a separate process, each with ``deck``
(read fresh from the current version), ``DynaParser``, ``Tools`` and ``ids``
bound -- the same names the reference's examples use:

.. code-block:: python

   from HBMToolbox.Tools import Workspace

   ws = Workspace("model/main.k")
   r = ws.run("deck.shell_section(2).t1 *= 1.2")
   print(r.text())            # run 1: ok, now version 1 ... written: deck/main.k
   ws.export("model_thicker/")

A script that ends cleanly has ``deck`` written back; if that changed a file,
the run becomes the next version, and the next script starts from it. A script
that fails, or only looked, leaves the version where it was. :meth:`undo` steps
back one version, :meth:`export` copies one out -- never into the source's
directory, never over files. The source itself is read once and never written.

Every run has a timeout (the whole process group is killed), an address-space
cap (``RLIMIT_AS``; not below ~1 GiB, since numpy's BLAS reserves that much at
import) and a log: the run directory keeps the script, its full output and a
``result.json``, and ``log.jsonl`` has a line per run. The result carries the
output cut to a budget, a one-line ``error`` and the files the run wrote; a
traceback starts at the script's own ``script.py``.

This is not isolation: a script can read and write what its user can and reach
the network. Put an operating-system layer around it through ``wrapper`` --
``["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "--"]``,
``bubblewrap``, a container. Workspaces go under
``~/.cache/hbmtoolbox/workspaces`` by default rather than the temporary
directory, which is often RAM-backed: every version is a full copy of the model (THUMS AM50 V4.1: ~190
MB; creating the workspace takes 5 s, a run 2-3 s).

Undo and redo
-------------

A program that lets its user edit a deck hands it to
:class:`~HBMToolbox.Tools.history.DeckHistory` after every change:

.. code-block:: python

   from HBMToolbox.Tools import DeckHistory

   history = DeckHistory(deck)
   deck.part(4).title = "bone"
   history.commit(deck, "Rename part 4")
   deck = history.undo()                          # a deck of its own; redo() likewise
   deck, kept = history.without(history.steps[0]) # one change further down alone

The snapshots are compared exactly, so nobody says what was edited, and they share what did
not change: a step costs the arrays it touched. ``without`` keeps the later changes; where one
of them changed the same value, that value stays and is named in ``kept``. ``saved()`` notes
what was written, ``unsaved()`` names the files that differ from it, also after an undo. The
oldest steps go when the changes take more than ``limit`` bytes. THUMS AM50 V4.1: 200 MB for
the first snapshot, 0.12 s for the copy a step takes.

The verdict on a change
-----------------------

:class:`~HBMToolbox.Tools.change.ChangeCheck` takes a deck *before* and *after*
a change and answers the two questions a gate needs: what changed, readably,
and whether the result is still sound.

.. code-block:: python

   from HBMToolbox.Tools import ChangeCheck

   report = ChangeCheck("before/main.k", "after/main.k", units="t-mm-s").run()
   print(report.text())
   report.ok and report.complete

   ws.check()          # the same, version 0 against a workspace's current version

The differences are grouped per keyword family and per part, with counts and
the largest change, so a thickness script that reached a second part through a
shared section shows that part by name. From the kind of change it decides
which audits to run -- moved nodes: mesh quality, penetration, connections;
thickness: penetration and mass; materials: the material audit; always:
validation -- and runs each on both decks over the same scope. Only findings
the change *introduced* fail the verdict; a model's own long-standing findings
do not. Mass is reported per part, not judged. On THUMS AM50 V4.1, moving and
thickening one femur part (748 nodes) reports 11 touched parts, 3 newly warped
shells and 38 new penetrations in ~45 s, most of it the penetration check.

Reals are compared *relatively* (``rel``, default 1e-9).
:func:`~HBMToolbox.DynaParser.compare`'s ``eps`` is absolute, so with its
default of 1e-6 a density in t-mm-s (~1e-9) changes without a difference;
``eps=`` adds an absolute tolerance on top when wanted.

The same report serves as a plain diff (``scripts/compareModels.py`` is its
command line):

.. code-block:: python

   report = ChangeCheck(old, new, audits=(), scope="mesh", detail=3).run()
   print(report.text())

``audits=()`` compares only -- the report then says "not audited" and is never
``complete`` as a verdict. ``scope`` restricts the comparison to ``mesh``,
``materials`` (with their curves), ``parts`` (with section, hourglass,
material), ``contacts`` (with their sets) or a single kind. ``detail=N`` names
every entity and the include files holding them, and spells out *N* per family
-- changed fields, part or title, ``file:line`` and the line itself in each deck,
or the card lines that differ; the largest node moves come first. Keyword
blocks whose count differs are listed apart. ``report.text()`` sorts the
families under their topic (:data:`~HBMToolbox.Tools.change.TOPICS`; the ``top``
largest are shown), heads each with its size in the decks (``*SECTION_SHELL
(640): 2 changed [t1 x2]; largest 81000101.t1: 1 -> 1.2 (+20.0%)``), and ends with
the comparison's notes (``report.notes``).

Reading results
---------------

:class:`~HBMToolbox.Tools.binout.Binout` reads an LS-DYNA ``binout`` (time
histories -- ``nodout``, ``elout``, ``secforc``, ``matsum``, ...). Branches are
addressed by path and channels by name:

.. code-block:: python

   b = Binout("binout*")
   b.read("nodout")                       # what is in this branch
   t = b.read("nodout", "time")
   a = b.read("nodout", "x_acceleration")

:class:`~HBMToolbox.Tools.d3plot.D3plot` reads the ``d3plot`` state database --
geometry, nodal results and element stress/strain per state -- and
:func:`~HBMToolbox.Tools.d3plot.D3plot.max_principal_strain` reduces a strain
tensor to its largest principal value. Given a ``state``, a stress or strain
accessor reads that state alone -- on a split family the others are never
touched.

What a fringe of a result draws is one value per element:
:func:`~HBMToolbox.Tools.fields.d3plot_field` reads a quantity of
:data:`~HBMToolbox.Tools.fields.D3PLOT_QUANTITIES` (von Mises stress, effective
plastic strain, max. principal strain, shell thickness, and the magnitude of
the displacement, velocity or acceleration averaged onto each element) for one
state as an :class:`~HBMToolbox.Tools.fields.ElementField`;
``layer`` says which integration point (``"max"``, ``"min"``, ``"bottom"``,
``"mid"``, ``"top"`` or an index). :func:`~HBMToolbox.Tools.fields.d3plot_peak_field`
is the largest value each element reaches over the states. Elements the solver
deleted are read with :meth:`~HBMToolbox.Tools.d3plot.D3plot.element_alive` (the
deletion table of MDLOPT = 2, or the node table of MDLOPT = 1) and have no value
in a field:

.. code-block:: python

   d3 = D3plot("run/d3plot")
   field = d3plot_field(d3, "von_mises", 40, layer="top")
   peak = d3plot_peak_field(d3, "max_principal_strain")
   alive = d3.element_alive("shell", 40)      # False: eroded by state 40

Two runs of one mesh are compared element by element:
:func:`~HBMToolbox.Tools.fields.d3plot_run_distance` is the distance between
each node's position in the two runs at a state (the same state number, the
other run's last when it has fewer), averaged over the element's nodes -- for
the elements and nodes both runs have, and not deleted in either. The
difference of any quantity is :meth:`ElementField.minus
<HBMToolbox.Tools.fields.ElementField.minus>` of two reads:

.. code-block:: python

   far = d3plot_run_distance(d3_a, 40, d3_b)             # an ElementField, length
   diff = d3plot_field(d3_a, "von_mises", 40).minus(d3plot_field(d3_b, "von_mises", 40))

A *time history* is the other way round: a few nodes or elements over every
state. :mod:`~HBMToolbox.Tools.d3plot_history` reads only their words out of
each state, never a whole block, so a curve of one node of a whole-body model is
cheap. :func:`~HBMToolbox.Tools.d3plot_history.node_history` gives a nodal
displacement (from the d3plot's reference geometry), velocity or acceleration
as magnitude or component, :func:`~HBMToolbox.Tools.d3plot_history.element_history`
an element quantity of a fringe, :func:`~HBMToolbox.Tools.d3plot_history.distance_history`
the distance of two nodes (a chest deflection), and
:meth:`~HBMToolbox.Tools.d3plot.D3plot.global_history` the model's kinetic,
internal and total energy (with ``hourglass=True`` also the hourglass energy
of all parts, when the d3plot holds the parts' block); :meth:`~HBMToolbox.Tools.d3plot.D3plot.part_history`
is each part's internal, kinetic and hourglass energy, velocity and mass. Each is a :class:`~HBMToolbox.Tools.d3plot_history.History`
with its peak and a CSV for any curve plotter:

.. code-block:: python

   h = distance_history(d3, 81000123, 81000456)
   print(h.peak())                             # [(time, value)]
   h.to_csv("deflection.csv")
   node_history(d3, "velocity", [11, 22], component="x")
   element_history(d3, "max_principal_strain", "solid", [5001])
   d3.global_history()["total_energy"]
   d3.global_history(hourglass=True)["hourglass_energy"]

To show the states one after another -- an animation -- their node coordinates
are better read once and kept: :class:`~HBMToolbox.Tools.d3plot_states.StateCache`
reads them on a thread of its own (with
:meth:`~HBMToolbox.Tools.d3plot.D3plot.read_node_coordinates`, which waits on the
disk without holding Python's lock) and keeps them as float32 with each state's
bounding box, within a memory budget -- half of what is available, at most 4 GiB:

.. code-block:: python

   cache = StateCache(D3plot("run/d3plot"))
   cache.start()                           # reads ahead from state 0
   xyz, box = cache.get(12)                # kept, or read now
   cache.follow(12)                        # read on from just after the one shown

``rows`` keeps only the node rows a view maps, and ``offset`` (a ``(3,)``
shift) moves every state read -- a run drawn beside another one:
``StateCache(d3, offset=[0, 1200, 0])``.

What a fringe and a view of the eroded elements need is a quantity per element
and which elements are still there, state after state, in the same order each
time. :class:`~HBMToolbox.Tools.d3plot_states.FieldCache` reads those ahead on a
thread, like :class:`~HBMToolbox.Tools.d3plot_states.StateCache`, and keeps them
as float32 (the quantity) and bool (alive) within a budget of half of what the
machine has available, at most 2 GiB. The element order is known from the
geometry before any state is read -- :func:`~HBMToolbox.Tools.fields.d3plot_layout`
says which elements have a value, and
:func:`~HBMToolbox.Tools.fields.d3plot_quantities` which quantities the d3plot
holds -- so a view maps it onto its cells once:

.. code-block:: python

   cache = FieldCache(d3, "von_mises", layer="top")   # None: the alive masks only
   cache.start()
   frame = cache.get(12)          # values (float32), alive (bool), low, high
   cache.follow(12)               # read on from just after the one shown
   cache.layout                   # [(family, element ids)] -- the order of frame.values

Reading a state through :func:`~HBMToolbox.Tools.fields.d3plot_field` holds
the reader's lock on its state runs, so a :meth:`~HBMToolbox.Tools.d3plot.D3plot.refresh`
cannot rebuild them under a read-ahead thread; a peak over all states and the
read-ahead may run together, one state at a time.

A run still going goes on writing states. :meth:`~HBMToolbox.Tools.d3plot.D3plot.refresh`
takes in the ones written since the family was opened. The members that grew
are mapped again, new members are mapped, and the states before stay where
they were. A state is counted only when all of it is on disk.
:meth:`~HBMToolbox.Tools.d3plot_states.StateCache.grow` then reads on to the new
states and keeps what it has already read. A run that was started again
(a member shorter or gone, another header, a state read before that now holds
another time) raises :class:`~HBMToolbox.Tools.d3plot.D3plotRestarted`, and is
opened afresh:

.. code-block:: python

   added = d3.refresh()                    # the states written since
   cache.grow()                            # read on to them, keep the rest

Mesh checks
-----------

:class:`~HBMToolbox.Tools.quality.MeshQuality` flags broken elements -- inverted
(negative-volume) solids, locally inverted hex corners, degenerate slivers, high
aspect ratio, warped quads and extreme interior angles -- and
:class:`~HBMToolbox.Tools.penetration.PenetrationChecker` finds nodes that start
out inside an opposing contact surface. Together they are the gate to run after
anything that moves nodes:

.. code-block:: python

   report = MeshQuality(deck, parts=[5]).run()
   report.warn()                          # log the elements outside the limits

They have their own chapter -- what each metric means, how to choose the limits,
and the ``scripts/checkMesh.py`` front-end: :doc:`checks`.

Mass properties
---------------

:class:`~HBMToolbox.Tools.mass.MassProperties` weighs a deck: the total mass,
centre of gravity and inertia tensor of the whole model and of each part -- the
number HBM mass-scaling to a target percentile aims for, and the CoG/inertia it
must not disturb while doing so.

.. code-block:: python

   from HBMToolbox.Tools import MassProperties

   report = MassProperties(deck).run()
   print(report.total.mass, report.total.cog)     # whole-model mass and CoG
   torso = report.parts[12]                        # per-part BodyMass

Solids contribute density × volume, shells (density × thickness + ``MAREA``) ×
area, beams density × cross-section × length, and the ``*ELEMENT_MASS*`` and
``*ELEMENT_INERTIA`` discrete masses on top. It has its own chapter -- what each
element contributes, the per-element integration that makes the CoG and the
inertia exact on any mesh, the inertia tensor and its
principal axes, and the coverage contract: :doc:`mass`.

:func:`~HBMToolbox.Tools.partdetails.part_details` is one part at a glance --
keyword, title, file, elements by kind, nodes, size, section and material with
their main values, hourglass, mass and centre of gravity:

.. code-block:: python

   from HBMToolbox.Tools import part_details

   print(part_details(deck, 82002001).text())     # some 70 ms on THUMS

:func:`~HBMToolbox.Tools.partdetails.combined_rows` adds several parts up --
elements, the box they span, mass and common centre of gravity (the
*Together* group of the window when several parts are asked for):

.. code-block:: python

   from HBMToolbox.Tools import combined_rows, part_details

   details = [part_details(deck, pid) for pid in (82002001, 82002002)]
   rows = combined_rows(details, n_nodes=len(deck.graph.part_mesh(
       [d.pid for d in details])[1]))

Orienting a selection
---------------------

``Tools.orient`` is PRIMER's ORIENT: choose what moves, build the
transformation, apply it to the nodes the selection uses. The three steps are
separate, so a window can preview a step and put it back, and a script can do
all of it in three lines:

.. code-block:: python

   from HBMToolbox.Tools import coordinate_system, orient, rotation, selection_nodes

   chosen = selection_nodes(deck, parts=[12, 13], elements={"shell": [4001]},
                            nodes=[101])
   print(chosen.describe())                          # 2 parts, 1 shell, 1 node -> 1,204 nodes
   m = rotation((0, 0, 30), centre=(0, 0, 100))      # degrees, about X then Y then Z
   report = orient(deck, m, chosen.node_ids)
   print(report.summary())

:func:`~HBMToolbox.Tools.orientation.translation`,
:func:`~HBMToolbox.Tools.orientation.rotation` (three angles),
:func:`~HBMToolbox.Tools.orientation.rotation_about` (one angle about a vector)
and :func:`~HBMToolbox.Tools.orientation.scaling` return 4x4 matrices;
:func:`~HBMToolbox.Tools.orientation.compose` chains them.

**Angles are degrees**, and ``rotation`` turns about the *fixed* X, then Y, then
Z axis -- PRIMER's convention. **The centre of a rotation or a scaling is a
global point**, even in a local system, so a node picked as the centre needs no
conversion.

**Local systems.** ``frame=coordinate_system(deck, cid)`` gives a
transformation the axes of a ``*DEFINE_COORDINATE_*`` of the model: the offset,
the axes of the angles, the rotation vector and the scale factors are then the
system's. ``coordinate_system`` reads ``*DEFINE_COORDINATE_SYSTEM`` (its points
are absolute, in the system ``CIDL`` names if there is one),
``*DEFINE_COORDINATE_NODES`` (with ``DIR`` = X, Y or Z naming the axis ``N2``
lies on) and ``*DEFINE_COORDINATE_VECTOR`` (origin at 0, 0, 0). Mass properties
and the positioning read them the same way.

**What moves.** Every node a selected part or element uses -- a beam's
orientation node too -- and nothing else. A node an unselected element shares
moves with the selection, and that element is stretched:
``report.partial`` lists those elements by family, which is where a smoothing
step is wanted afterwards. A beam's global ``OFFSET`` and ``ORIENTATION``
vectors turn and scale with it. A local system defined by nodes moves with them;
one defined by coordinates stays, which the report counts
(``fixed_systems``).

**A transition zone.** ``orient(deck, m, ids, radius=5.0)`` also carries the
nodes *around* the selection along, so that the move fades out instead of
stretching the elements at its edge: every node within ``radius`` (model
length units) of a moved node goes through a share of the same move -- all of
it next to the moved nodes, easing to none at the radius (``1 - s^2 (3 - 2 s)``,
``s`` its distance to the nearest moved node over the radius). The share is of
the *motion*, not of the displacement: a turn is the same turn about the same
axis by part of the angle, so a node of the zone stays as far from the axis as
it was (blending the displacements would cut the arc -- at a right angle a node
came 35 % nearer the axis); a stretch is the factors to the power of the share
(:func:`~HBMToolbox.Tools.orientation.fraction_of_motion`). ``same_part=True`` keeps the zone to the
parts that contain the moved nodes, so a neighbouring part that merely lies
within the radius stays where it is; a node on the interface of two parts
belongs to both, so for a whole part name it (``same_part=[12]``).
``transition_zone(deck, ids, radius)`` builds the zone on its own
(:class:`~HBMToolbox.Tools.orientation.Transition`: ``ids``, ``weight`` -- the
share -- and ``positions(matrix)`` of the zone for any move), and
``orient(..., transition=zone)`` takes one made beforehand. ``report.undo()``
puts the zone back with the selection, and ``report.transition_nodes`` counts
it. A radius smaller than the mesh spacing reaches no node -- soft tissue and
coarse shell skins stand further apart than a few millimetres, and with
``same_part`` only the nodes of the parts count -- and the summary then says so
with the distance of the nearest one (``report.transition_nearest``,
``Transition.nearest``: raise the radius above it); ``report.partial`` then lists the elements the selection and the zone
together only half move.

**Along the surface normals.** ``surface_normals(deck, ids)`` gives each node
the outward unit normal of the surface it is on
(:class:`~HBMToolbox.Tools.normals.SurfaceNormals`: ``ids``, ``normals``,
``on_surface``, ``of(ids)``): the area-weighted mean of its shells and of the
free faces of its solids and thick shells -- faces used by exactly one solid of
the whole model, so the interface of two glued solid parts is no surface and a
node inside the solids gets none. A solid's face points away from its element's
centre (an element written inside out too); shells are made coherent per
connected patch, and a patch's side is the one that agrees with a solid it lies
on, else the outside of the volume it closes, else the side facing ``towards``
(a point: a window's camera), else its first element's winding.
``offset_along_normals(deck, ids, distance)`` moves the surface nodes by
``distance`` along them (outward positive) and leaves the others
(``report.off_surface`` counts them); ``radius`` / ``same_part`` /
``transition`` carry a zone along as for ``orient`` -- each zone node takes its
share of the offset of its nearest moved node
(:meth:`~HBMToolbox.Tools.orientation.Transition.displaced`) -- and
``report.undo()`` puts it all back:

.. code-block:: python

   from HBMToolbox.Tools import offset_along_normals, selection_nodes

   skin = selection_nodes(deck, parts=[88000])
   report = offset_along_normals(deck, skin.node_ids, 1.5, radius=10.0)
   print(report.summary())

**Taking a step back.** ``report.undo()`` puts the model back as it was before
that ``orient`` -- the coordinates to the last bit, the beams' vectors too --
which is how a window previews a step; undo the last step first when there
are several.

**The PRIMER tree.** ``orient(..., systems=True)`` -- a whole model that
moved -- also moves the tree: ``*H_POINT`` (point and axes), ``*POINT_LOCATION``
and the centroid and axes of each stored ``*POSITION``
(``report.tree_cards`` counts the cards, ``report.undo()`` puts them back).
Without ``systems`` the tree stays where it was, like the local systems.

**What is refused.** A negative or zero scale: PRIMER takes a negative scale as
a reflection and reverses the element ordering with it, and the coordinates alone
would turn every element inside out. ``deck.mirror`` does reflect. A NaN or
infinite number anywhere in the matrix is refused as well.

Mesh smoothing
--------------

:class:`~HBMToolbox.Tools.smoother.MeshSmoother` applies Taubin's two-pass λ/μ
smoothing [Taubin1995]_ to shell parts and to the free surface of solid parts: a
Laplacian (shrinking) pass followed by an anti-shrink pass, so wrinkles and
distortion go without the volume loss of plain Laplacian smoothing.

.. code-block:: python

   n_moved = MeshSmoother(deck, parts=[10, 11]).run(iterations=20, lam=0.5)

By default a **shell** part is smoothed whole -- only its border (the nodes it
shares with the rest of the model) is held, so nothing inside it is pinned and the
mesh cannot come back with kinks in it. Pass ``angle=`` to preserve sharp features
instead. A **solid** part keeps a default feature angle
(:data:`~HBMToolbox.Tools.smoother.SOLID_FEATURE_ANGLE`, 50°), because the free
surface of a solid body is closed: it has no border, so with no crease to hold
them the body would round its own edges off.

Where features *are* preserved, a crease is only honoured where the steep edges
form a coherent **line** across the surface: nodes on a crease line slide along
it, corners are held, and a cluster of steep edges that is not a line -- the star
around a spike, two spikes side by side, a ridge next to a valley -- pins nothing.
A crease shorter than three edges is taken for noise too. See the module docs
for why that distinction matters.

**What is removed is a length.** Taubin smoothing is a low-pass filter over the
surface; ``run(length=6.0)`` removes unevenness shorter than 6 model units and
keeps longer shape, from the pass band it derives with the mean edge length.
Without it the classic pass band ``k_pb = 0.1`` is used, which on a curved
surface slowly *grows* the long-wave shape: a cylinder of 64 x 40 elements gains
0.5 mm radius in 200 passes and 2.9 mm in 1000. A ``lam`` / ``mu`` pair that
would amplify the finest mesh mode (``lam = 0.9`` with that pass band) is refused
rather than left to blow the mesh up.

Spikes and skewed elements
~~~~~~~~~~~~~~~~~~~~~~~~~~

Two defects are not unevenness Taubin smoothing can remove well:

* **A node pushed out of the surface.** Taubin keeps the volume, so it spreads a
  spike into a shallow bump instead of removing it.
  :meth:`~HBMToolbox.Tools.smoother.MeshSmoother.remove_spikes` finds nodes
  whose offset from their ring differs from their neighbours' and moves only
  those back, to the level of the neighbours that are not spikes -- on a curved
  surface too, since the neighbours' offsets carry the curvature. Of spikes side
  by side only the strongest moves per round, and the creases are found again
  after each round, since spikes next to each other can look like a short one.
* **Distorted elements** on a surface that is right: ``run(tangential=True)``
  moves the nodes only within the surface and finally puts them back onto it,
  so the elements even out and the shape does not change.

:func:`~HBMToolbox.Tools.smoothing.smooth_surface` runs spikes, Taubin passes
and tangential passes in that order and reports element-quality findings,
roughness and how far the nodes moved, before and after;
:func:`~HBMToolbox.Tools.smoothing.calibrate_smoothing` tries combinations and
returns the best -- the fewest findings and the smoothest surface among those
that keep every node not taken for a spike within ``tolerance`` of the surface,
or with ``reference=`` the closest to a reference mesh with the same node ids:

.. code-block:: python

   from HBMToolbox.Tools import calibrate_smoothing, smooth_surface

   fit = calibrate_smoothing(deck, [700], angle=45.0)     # tries, changes nothing
   print(fit.text())
   report = smooth_surface(deck, [700], **fit.plan)

On a plate folded 90° with 5 % of its nodes pushed out by 0.6 edge lengths and
every node slid in the surface by up to 0.35, spikes plus ten tangential passes
bring the largest distance from the plate from 1.2 to about 0.15 mm (edge 2 mm)
and 53 to 85 quality findings to none, with the fold kept. Give a feature angle
on an angular surface: without one the fold's nodes are taken for spikes too.
What it cannot tell apart without a reference is a dense nest of spikes from a
bump the geometry has: three spikes in a triangle at the border stay as a bump.

Command line: ``scripts/smoothMesh.py``.

Mesh morphing
-------------

:class:`~HBMToolbox.Tools.kriging.KrigingInterpolator` morphs parts with dual
kriging [Trochu1993]_: a handful of **control points** prescribe a motion, and the
field interpolates it smoothly through the mesh in between. It is the workhorse for
repositioning and personalising an HBM -- move a part's boundary and the interior
follows without hand-editing nodes.

.. code-block:: python

   control = KrigingControlPoints()
   control.addMeshedPoints(model.graph, [5], current=target.graph)  # the interface
   krig = KrigingInterpolator(model, control=control).addParts([5])
   krig.morph(model)

The builder methods return ``self``, so the configuration reads as one chain;
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.morph` moves a deck in place,
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.run` returns a fresh deck of
just the morphed parts, and
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.displacement` evaluates the
field at arbitrary points without touching a model at all.

How dual kriging works
~~~~~~~~~~~~~~~~~~~~~~

You know the displacement at :math:`N` scattered points and need it everywhere
else. Kriging writes that field as a smooth **drift** plus a sum of radial bumps,
one centred on each control point:

.. math::

   \mathbf{u}(\mathbf{x}) \;=\;
       \underbrace{\sum_j \mathbf{a}_j \, p_j(\mathbf{x})}_{\text{drift}}
       \;+\;
       \underbrace{\sum_i \mathbf{b}_i \,
           K\!\left(\lVert \mathbf{x} - \mathbf{X}_i \rVert\right)}_{\text{kernel}}

The drift :math:`p_j` is a low-order polynomial carrying the overall trend; the
generalized covariance :math:`K` (an RBF) is the local correction that bends the
field to hit each control point exactly. In *dual* kriging the coefficients come
straight out of one linear system built on the **initial** control positions, with
the orthogonality constraint that keeps the split unique:

.. math::

   \begin{bmatrix} \mathbf{K} & \mathbf{P} \\ \mathbf{P}^{\!\top} & \mathbf{0}
   \end{bmatrix}
   \begin{bmatrix} \mathbf{b} \\ \mathbf{a} \end{bmatrix}
   \;=\;
   \begin{bmatrix} \mathbf{d} \\ \mathbf{0} \end{bmatrix},
   \qquad
   \mathbf{d}_i = \text{current}_i - \text{initial}_i

Two properties are what make this the right tool for HBM work. The field is
**exact at the control points**, so a part's interface lands precisely on its
target and the part stays attached to the rest of the model. And with affine drift
it **reproduces any rigid or affine control motion everywhere** -- translate,
rotate or scale the control points and the mesh follows without spurious
distortion. The system is factorised once and reused for x, y and z and for every
morphed node, so the per-node cost is only the (BLAS-backed) kernel evaluation.

Control points
~~~~~~~~~~~~~~

:class:`~HBMToolbox.Tools.kriging.KrigingControlPoints` is the anchor set. Each
point carries an *initial* position (where the field is pinned in space) and a
*current* one; their difference is the motion that gets interpolated. It builds
itself from the model:

:meth:`~HBMToolbox.Tools.kriging.KrigingControlPoints.addMeshedPoints`
    The **interface**: nodes the kriged parts share with any other part of the
    model. These are the natural anchors -- they are exactly the nodes that must
    not move independently, or the mesh tears. With ``current=target.graph`` they
    take their deformed position from a target model; with ``current=None`` they
    are pinned and only the interior is driven by other points.

:meth:`~HBMToolbox.Tools.kriging.KrigingControlPoints.addTiedPoints`
    See :ref:`kriging-tied` below.

:meth:`~HBMToolbox.Tools.kriging.KrigingControlPoints.add_nodes`
    An explicit node-id list, initial coordinates pulled from the model graph --
    for anchors the automatic search cannot find (an interior landmark, a free
    edge). ``add`` takes raw ``(N, 3)`` arrays for a fully programmatic motion.

Covariance, drift and nugget
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.setCovariance` tunes the three
knobs of the field above:

.. code-block:: python

   krig.setCovariance("linear", drift="linear", nugget=0.0)     # the defaults

**Kernel** (``kind``) -- the generalized covariance :math:`K(r)`, i.e. how far one
control point's influence reaches:

``linear``
    :math:`K(r) = r`, the 3-D **bi**\ harmonic spline. Trochu's dual kriging, and
    the default. The field is the "tightest" interpolant that still passes through
    every point: it stays close to the drift between them and does not overshoot.
    Use it unless you have a reason not to.

``cubic``
    :math:`K(r) = r^3`, the 3-D **tri**\ harmonic spline. Smoother (continuous
    curvature) and visibly nicer on sparse, widely-spaced control points -- at the
    price of *overshoot*: like a cubic spline it can swing past the prescribed
    values between them, which on a mesh means bulges. Worth trying when a linear
    morph looks creased; check the result with ``checkQuality``.

Beyond these two the kernel table holds further radial basis functions, in three
groups:

*Polyharmonic* -- no length scale: ``quintic`` (:math:`r^5`, smoother still than
``cubic``, and more prone to overshoot) and ``thin_plate``
(:math:`r^2 \ln r`).

*Shape-parameter* -- global, with a length ``scale`` :math:`c` that sets how far
the influence reaches: ``gaussian`` (:math:`e^{-(r/c)^2}`), ``multiquadric``
(:math:`\sqrt{1+(r/c)^2}`), ``inverse_multiquadric`` and ``inverse_quadratic``.
A small :math:`c` gives local, spiky fields; a large one makes the system
ill-conditioned (add a small nugget).

*Compact (Wendland)* [Wendland1995]_ -- ``wendland_c0``, ``wendland_c2``,
``wendland_c4``, ``wendland_c6`` (the number is the smoothness of the field).
Here ``scale`` is the **support radius**: the kernel is exactly zero beyond it, so
the system is sparse and solved sparsely (a sparse LU up to 20 000 control points,
conjugate gradients above), and the field is evaluated with a k-d tree. Control
sets of :math:`10^5` points and more are practical, where a dense kernel stops at
about :math:`10^4`. Choose ``scale`` so that each control point sees some 10-50
others. A node farther than ``scale`` from every control point gets the drift
alone -- with ``drift="none"`` it does not move at all, so a compact kernel
confines a morph to a region.

.. code-block:: python

   krig.setCovariance("wendland_c2", drift="none", scale=40.0)   # local morph, 40 mm reach

``scale`` is required by the scaled kernels (shape-parameter and Wendland), must
be positive, and is refused for the others. Fields of different kernel or scale
cannot be added.

Compact kernels pay off for **large control sets** and **local morphs** (a
region moved, the rest left alone: ``drift="none"``). For a handful of anchors
steering a whole part, ``linear`` or ``cubic`` with affine drift is still the
better tool: a compact kernel reaches only ``scale`` from each point, and with
sparse anchors the nodes between them fall back to the drift.

**Drift** (``drift``) -- the polynomial trend the kernel corrects. It is not a
smoothing parameter: it decides what the field can represent *exactly*, and what it
does far away from any control point.

``linear``
    Affine, basis :math:`[1, x, y, z]`. The default. Reproduces translation,
    rotation, stretch and shear exactly, so a rigid repositioning stays rigid and
    a uniform scaling stays uniform. Extrapolates sensibly past the control hull.

``constant``
    Basis :math:`[1]` -- a pure offset. The kernel then has to represent all the
    rotation and stretch itself, so an affine motion is only approximated.

``none``
    No polynomial at all; the field decays to zero away from the control points.

The polyharmonic kernels and the multiquadric are only *conditionally* positive
definite, and the drift must be rich enough for the system to be guaranteed
uniquely solvable: ``linear`` and ``multiquadric`` want at least ``constant``;
``cubic`` and ``thin_plate`` want ``linear``; ``quintic`` strictly wants a quadratic
drift, which is not offered. With ``linear`` drift the quintic system is solved as
usual and is regular for practical point sets; should it come out singular, the
least-squares fallback below takes over. ``gaussian``, ``inverse_multiquadric``,
``inverse_quadratic`` and the Wendland kernels are positive definite and work with
any drift, ``none`` included.

``setCovariance`` warns (``UserWarning``) when the drift is below what the kernel
wants, ``quintic`` with ``linear`` drift included.

.. note::

   Affine drift needs control points that actually span 3-D. If they are all
   **coplanar** (or colinear) they say nothing about how the motion changes
   across their plane, so the drift is cut down to the directions they span: the
   field is exact at the control points and has no drift gradient across the
   plane -- a flat interface moved along its normal carries the part with it.
   Spread the anchors in three dimensions if the motion across the plane matters.

**Nugget** (``nugget``) -- a non-negative value added to the diagonal of
:math:`\mathbf{K}`, in the same length units as the model. It is the classical
geostatistical nugget: the amount of variation the field is *not* required to
explain.

* ``0`` (default) -- pure interpolation. The field passes through every control
  point exactly.
* ``> 0`` -- relaxation. The field approximates the control motion instead of
  matching it, trading exactness for smoothness. Reach for it when control points
  are noisy (digitised landmarks) or near-coincident -- two anchors almost on top
  of each other with slightly different motions make :math:`\mathbf{K}`
  ill-conditioned, and a small nugget regularises it. Start well below the mesh
  edge length; too much and the interface stops meeting the target.

.. _kriging-distance:

Distance metric
~~~~~~~~~~~~~~~

:math:`r` in :math:`K(r)` is a straight line by default, which means influence
travels through empty space: the two lips of a slot, or the flesh either side of a
thin gap, drag each other along.
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.setDistance` switches to
``edge_graph`` -- the Dijkstra shortest path *through the mesh* (along element
edges and the diagonals inside each element), so influence follows the material and
those two lips are far apart:

.. code-block:: python

   krig.setDistance("edge_graph", parts=[5, 6])   # parts forming the graph

It is markedly heavier (one Dijkstra per control point, re-run when the contact
active set changes) and it does not guarantee a positive-definite kernel matrix.

It also still *overestimates* the true geodesic, because a path is a chain of
straight segments between mesh nodes rather than a smooth curve. How much depends on
how the path runs relative to the mesh lines: on a perfectly flat quad patch -- where
the true geodesic is simply the straight line -- it is exact along a mesh line and
worst at 22 degrees to it, by 8%; through a hex block the worst case is 13%. That is
small enough to be a bias rather than a distortion, which it only is because the
graph carries each element's interior diagonals as well as its edges. Following the
element edges alone, the same two cases are off by 41% and 73%, and the error depends
on how the part was meshed rather than on its shape.

A point that is not a mesh node -- a tied contact's master, an active-set anchor, an
arbitrary probe -- has to be attached to the mesh before it can be measured, and it is
attached to its nearest node **and that node's neighbours**, whichever entry gives the
shortest total. Attaching it to the nearest node alone would make the distance jump by
a full edge length as the point crossed the halfway line between two nodes, and then
*fall* as it kept moving away from the source. Every candidate is graph-adjacent to the
nearest node, so an attachment can never reach across a gap the mesh does not bridge;
and for a point that *is* a mesh node the extra candidates provably cannot win, so an
ordinary morph is unaffected to the last bit.

When the mesh is not one piece
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The graph joins elements that *share a node*, and a body model mostly does not:
flesh is held to bone by tied contacts rather than merged with it. Every example
model shipped with the toolbox comes apart into 2 to 18 edge-connected pieces, and
between two of them the shortest path is genuinely infinite -- which :math:`K(r)=r`
has nowhere to put, since the covariance *grows* with distance and so has no value
meaning "these two do not influence each other". The pair has to be given a length
or the solve is not a solve, and ``disconnected=`` says which:

``raise`` (the default)
   refuse, naming the number of pieces. Right when the parts were *chosen*, as they
   are for a morph: a disconnected kriged region is then a mistake in the choice.

``euclidean``
   measure that pair by the straight line. Through the mesh where there is mesh,
   across the gap where there is not; it degrades to exactly what the default
   Euclidean kernel would have said, never to something worse, and it is what lets
   the metric be used over a whole model -- the positioning blend sets it.

.. code-block:: python

   from HBMToolbox.Tools import edge_graph_components

   pieces = edge_graph_components(deck)            # ask before paying for the sweeps
   print(len(pieces), [len(c) for c in pieces])
   krig.setDistance("edge_graph", disconnected="euclidean")

A bridge between the pieces would be worse than either. Joined at their nearest node
pair, an arm folded against a chest gets a millimetre-long edge exactly where the two
touch -- which is the influence across a gap the metric exists to prevent, restored
by the repair meant to help. What the fallback does instead is stay visible: the
metric's ``gap_fraction`` is the share of measured pairs that took it, reported by
``verbose=True`` alongside the solve. A large share means the graph had little to say
about this model and the sweeps bought nothing.

Use it where the Euclidean kernel visibly bleeds across a gap; otherwise keep the
default. :func:`~HBMToolbox.Tools.kriging.edge_graph_path` traces a single path so
you can see and measure what the metric measures -- exposed on the command line as
``--debugEdgePath NID_A,NID_B``, which writes the path as ``*ELEMENT_PLOTEL`` lines
next to the straight-line distance for comparison, and
:func:`~HBMToolbox.Tools.kriging.edge_graph_components` lists the pieces the graph
came out in.

.. _kriging-tied:

Tied contacts (``--useTiedContacts``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``*CONTACT_TIED_*`` is an *equality* constraint: the slave node goes where the
master surface goes. That is exactly what a control point expresses, so a tied
contact can be honoured up front, with no special machinery
(:meth:`~HBMToolbox.Tools.kriging.KrigingControlPoints.addTiedPoints`):

.. code-block:: python

   control.addTiedPoints(model, [5], target.graph)

For every tied contact whose *slave* side touches the kriged parts, each such slave
node is matched to the nearest node of the contact's **master** surface, and that
master node becomes a control point -- initial position from the model, current
from the target. So a part that hangs off the surrounding structure by a tied
contact rather than a merged mesh still follows it. Both sides are resolved from
the contact's ``SURFATYP``/``SURFBTYP`` codes, so node sets, parts, part sets, shell-element
sets and segment sets all work.

This matters because ``addMeshedPoints`` finds nothing for such a part: it shares
no nodes with anything. Without ``--useTiedContacts`` the script stops with *no
control points found*.

Non-tied contacts (``--enforceContacts``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A sliding or separating contact **cannot** be a control point. Its constraint is an
inequality -- gap :math:`\ge 0` -- with no prescribed target: the node may go
anywhere as long as it is not inside the other surface, and it is free to lift off
entirely. :meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.enforceContacts`
opts into an incremental **active-set** morph instead:

.. code-block:: python

   krig.enforceContacts(substeps=20, tol=1e-3, offset=0.2)

The prescribed motion is applied in ``substeps`` increments. After each one, any
kriged contact node that has crossed a master surface is held on it as an extra
control point, and the field re-solved so the part interior follows smoothly.
Repeated until the active set stops changing. Each node records which surfaces
hold it: a contact only shapes the target of nodes that penetrate *that* surface,
so two masters on either side of a part do not override each other, and a node is
released from each surface on its own. The contact is **frictionless**: the held
node's target is the position the prescribed motion alone would give it, projected
onto the (offset) tangent plane at the *nearest* point of the surface (planes of
several surfaces are applied in turn, which settles in the corner). The node thus
slides along the surface as the prescribed motion goes on, independent of the
number of substeps. Separation is modelled too: a node is released from a
surface as soon as the prescribed motion alone no longer presses it into it.

The contact cards are read as :class:`~HBMToolbox.Tools.PenetrationChecker` reads
them, ``&parameters`` by value. A side may be a part, a part set, a shell, segment or
node set, or -- the way a body model's one big contact is usually written -- every
part: a blank ``SURFA`` on a single surface, ``SURFATYP``/``SURFBTYP`` 5, 6 (all but an
exempted part set) or 7 (a ``*SET_PART_TREE`` branch). On a single surface the kriged
parts of the side are held off its other parts. A solid master contributes its free
faces, tetrahedra (four or ten nodes, either layout) and wedges included. A side
that does not resolve (an undefined branch, or an ``SURFA`` that names a
``&parameter`` the deck does not define -- that is not the blank of every part) is
listed in ``contacts_skipped``.

``substeps``
    More increments mean less penetration per step and more accurate surface
    normals, at proportional cost. 10 by default; 20+ for large motions.
``tol``
    Penetration depth ignored, in model length units (default ``1e-4``).
``offset``
    Minimum gap kept between a node and the surface. ``0`` (default) rests it
    exactly on the surface; a small positive value leaves clearance, which
    LS-DYNA's own contact thickness will want. It is a *minimum*: a node is held as
    soon as it would come closer than the gap it requires, not only once it has
    crossed the surface, and is released only when the prescribed motion alone
    leaves it beyond that gap. The required gap is ``min(offset, initial gap)``,
    so a node that starts closer than ``offset`` is not pushed out, and none is
    ever let closer than it started.
``reference``
    Coordinates (a function ``node id -> xyz``, or an ``(ids, xyz)`` table) in which
    each node's side of a master and its initial gap are measured -- the model
    before the partners moved. Needed when the partners were moved to their final
    place first, as :func:`~HBMToolbox.Tools.morph_to_target` does (and passes it
    itself): a master that overtook a slave would otherwise make it look as if the
    slave had started on the far side.
``max_iter``, ``contacts``
    Active-set passes per substep, and a restriction to specific contact keywords
    (by default every non-tied ``*CONTACT_*`` involving a kriged part).

Master surfaces are built from shell elements, solid free faces and contact
segments; a node-set master side carries no facets and is skipped. Single-surface
contacts (one ``*SET_PART`` side, no master) are handled by keeping the kriged
parts of the set out of the *other* parts of the same set -- so krige mutually
contacting parts in **separate groups**, since parts kriged together are not held
apart from each other.

Anchor the nodes the kriged parts share with the rest of the model
(``addMeshedPoints``, as ``morph_to_target`` does): a loose one drags the
neighbouring part's elements along, and that part's contacts are not kept. A
``UserWarning`` counts such nodes (``krig.contacts_unanchored``).

A slave that starts on a solid master's free face is outside it, and stays out. One
that starts on a shell or a contact segment (no inside) takes the side it first
moves to. A node that is not held is also tested along its path since the previous
substep, so a master thinner than a substep's motion is not tunnelled.

Which side of the master a node is on is read off the facet it faces most squarely
among those its closest point belongs to, so a sharp edge of a solid does not put a
node outside it on the inside. *Beside* an open shell master -- the closest point on
its free border -- there is no side: a node that passes the rim is not in contact
unless it comes within its required gap of it, and one that was held and slides
off the rim is released. The required gap includes the contact thickness: half the
node's and half the facet's are added to ``offset`` -- shell thickness or beam
diameter, the card's ``SAST`` / ``SBST`` override and ``SFSAT`` / ``SFSBT`` scale of
each side, 0 for a solid -- so :class:`~HBMToolbox.Tools.PenetrationChecker`, which measures at the
contact thicknesses, then finds nothing left. ``thickness=False``
(``--noContactThickness``) holds the nodes on the mid-surfaces instead.

Both directions are enforced: the kriged nodes stay off the partner's facets, and
the partner's nodes -- which do not move -- off the kriged facets, where the corners
of the facet under such a node give way. A corner left out of ``node_ids`` stays
where it is; the facet's other corners still give way. The partner node is tested
along the kriged surface's path in the substep too, so a coarse kriged part that
goes right through it and ends clear is held back (or, where nothing can hold it,
counted in ``contacts_penetrating``). A node that starts inside a solid partner
may leave and is only held from going deeper (``contacts_initially_inside``).

If the active set is still changing after ``max_iter`` passes, the last corrections
are solved for anyway and the morph goes on. ``krig.contacts_unconverged``
(substeps that ended so) and ``krig.contacts_penetrating`` (nodes still inside
their required gap at the end) say how the enforcement itself fared. They are its
working figures, not a verdict: ``contacts_penetrating`` is counted with the
enforcement's own sides and gaps -- a node short of ``offset`` counts as much as one
inside the partner -- and the enforcement tests nodes, not edges. Pressed over a
sharp ridge, a plate's nodes stay outside while an edge between two of them cuts
through it.

The verdict is therefore :class:`~HBMToolbox.Tools.PenetrationChecker`'s. The
contacts round the kriged nodes are measured before the morph and again after it
-- two focused checks, 3 to 4 s each for a spleen in THUMS AM50 v4.1 -- and
``krig.contacts_change`` (a :class:`~HBMToolbox.Tools.morph.ContactChange`) lists
what the kriged parts take part in that they did not before: ``new`` penetrations,
ones gone ``deeper``, newly ``crossed`` edges, less what lies within ``tol`` of the
surface (a node the enforcement rests on a facet is that close, and the checker
looks closer). ``contacts_change.ok`` is False when any of the three is not empty,
and a :class:`UserWarning` says so. :meth:`run` measures in the input deck, with
the morphed coordinates put in for the check and taken out again.
``enforceContacts(check=False)`` leaves the check out; then the warning comes
from the enforcement's own figures, as before.

:func:`~HBMToolbox.Tools.morph_to_target` does the same once for all its groups.
With contact enforcement (or ``check_contacts=True`` without it) ``report.contacts``
holds the change and ``report.ok`` is False when it is not ok. The enforcement's
figures stay in the report (``steps[i].contacts_unconverged`` /
``contacts_penetrating``) and decide only where the contacts were not checked
(``check_contacts=False``).

Two things to know, because they decide whether enforcement does anything at all:

* **Slaves that are themselves control points are skipped.** Their position is
  prescribed outright -- they are what keeps the part attached -- so there is
  nowhere to push them. If one penetrates, the *target* penetrates; fix the target
  or leave the node out of the control set. The count is reported when ``verbose``.
* **Master surfaces are read from the deck as it stands.** When the contact
  partners move too (they do, in a posture change), apply their motion *before*
  morphing, or penetration is measured against where they used to be.
  :func:`~HBMToolbox.Tools.morph.morph_to_target` (and
  ``scripts/interpolateByKriging.py`` over it) does this for you: it stamps the
  target onto the surrounding structure first, then kriges.

``examples/kriging_contact/`` is a small worked model for exactly this -- a kriged
block that a target drives a full unit into a master surface which is itself moving
-- with the commands and the expected numbers in its README.

The whole workflow in one call
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~HBMToolbox.Tools.morph.morph_to_target` composes the steps above: control
points per kriging group (interface, optionally tied contacts and named nodes),
the target stamped onto the rest of the model, each group morphed by its own
field, and optionally the clearance pass below. It changes the deck in place and
returns a :class:`~HBMToolbox.Tools.morph.TargetMorph`:

.. code-block:: python

   from HBMToolbox.Tools import morph_to_target

   report = morph_to_target(deck, read("target.k"), [[5]], use_tied=True,
                            enforce_contacts=True, obstacles=[[12, 13]], clearance=0.3)
   print(report.text())
   if report.ok:                  # False: the clearance pass did not converge
       deck.write("morphed.k")

The ``morph_to_target`` recipe of ``scripts-mcp`` exposes it to an agent.

.. _clearance-projection:

Named obstacles (``--obstacleParts``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``enforceContacts`` above enforces the contact a deck *declares*. The other half of
the problem is the contact it does not: an HBM ligament and the bone it runs over
usually share no ``*CONTACT_*`` card at all, and after a positioning run the kriging
field -- smooth, and blind to everything between its control points -- has routed the
strand straight through the joint.

:class:`~HBMToolbox.Tools.ClearanceProjector` is the *local* counterpart: you name the
obstacle parts.

.. code-block:: python

   from HBMToolbox.Tools import ClearanceProjector

   report = (ClearanceProjector(deck)
             .addParts([101])                   # the ligament
             .addObstacleParts([12, 13])        # the bones it must avoid
             .setClearance(1.0)                 # model length units -- 1 mm here
             .setAttachment(transition=5.0)     # ramp over 5 mm of strand
             .run())
   print(report.summary())

or, as the last step of a morph, ``scripts/interpolateByKriging.py --obstacleParts
12,13 --clearance 1.0 --attachmentTransition 5``.

It runs after the morph, not inside it: predict the shape with the kriging, then
enforce admissibility. Each pass measures the distance to every obstacle surface and
solves for the *smoothest* correction field that clears them all --
:math:`\min \sum_{(i,k) \in E} \lVert u_i - u_k \rVert^2` subject to one inequality
per active node, by projected Jacobi over the mesh edges. Sparse, and no dense system
anywhere, so it scales to a strand with hundreds of penetrating nodes.

``setClearance(value, from_thickness=False)``
    The gap to keep, in model length units. That number alone is usually the whole
    input -- a solid ligament has no shell thickness to derive one from.
    ``from_thickness`` adds the FE half-thickness sum on top; a node the deck states
    no thickness for keeps the explicit value and is listed in ``report.skipped``.
``setAttachment(node_ids=None, transition=0.0)``
    The nodes that must not move, defaulting to the interface with the rest of the
    model -- the same anchors the morph used. ``transition`` is the geodesic distance
    *along the mesh* over which the demanded clearance rises from nothing at the
    insertion to its full value. This is what keeps a ligament attached to the bone it
    inserts on: nearness to bone there is anatomy, not penetration.
``setActivation(band, surface_only=True)``
    ``band`` holds nodes that merely come close, so the relaxation cannot press them
    in. ``surface_only`` projects only the corrected region's skin, exactly as an FE
    contact treats a slave *surface*; an interior node of a solid ligament is carried
    by the relaxation instead.
``setRelaxation(iterations)``, ``setLimits(...)``
    Sweeps per pass; and the bounds -- ``max_step`` per pass, ``max_iter`` overall,
    plus ``min_jacobian`` / ``max_edge_change`` saying what counts as an acceptable
    mesh. Both of those are measured on every run regardless; giving a limit is what
    makes the result *judged* against it.

Two properties worth knowing before trusting a result:

* **A run that does not finish cleanly says so.** ``report.converged`` is false if
  the loop ran out of iterations -- the mesh is then mid-correction -- and
  ``report.breaches`` names any stated quality limit the result missed. ``ok`` is
  both together, because a correction that cleared every obstacle by wrecking the
  elements has not succeeded. ``interpolateByKriging.py`` refuses to write in either
  case rather than handing you a model you would have to catch yourself.
* **The correction can compress the strand.** Over an obstacle whose rise is a large
  fraction of the strand's length, the near face has further to travel than the far
  face, and the smoothest field that clears both thins the strand. It is bounded and
  it is measured: ``max_edge_change`` and ``min_jacobian`` are on every report.

A strand that folds onto *itself* is kept apart with ``.setSelfContact(clearance,
rings=2)``: the region becomes an obstacle to itself, each node measured only against
the facets more than ``rings`` element edges away -- raise it for a strand thicker than
two elements, or its far side reads as a fold. Both sheets of a fold give way, half
each; ``report.min_clearance[SELF]`` is what they ended at.

Two ligaments of comparable stiffness should *both* give way. Correct them together --
``.addParts([a, b]).setSelfContact(...)`` -- and each violating node takes its share of
the shortfall while the facet it struck takes the rest, the other way.
``.setCompliance({a: 3.0})`` makes ``a`` take three quarters against a part of weight 1,
and a weight of 0 holds a part outright -- the stiffer structure kept where it is.
``examples/ligament_clearance/`` is the worked model, with the numbers in its README.

Predicting distortion
~~~~~~~~~~~~~~~~~~~~~

``checkQuality`` (below) tells you about broken elements *after* the morph has broken
them. The field can tell you first. It is a sum of smooth basis functions, so its
derivative is available in closed form, and
:meth:`~HBMToolbox.Tools.kriging.KrigingField.gradient` evaluates it at any points at
all -- no node has to move:

.. code-block:: python

   field = krig.field()
   nodes = model.graph.part_mesh([5])[1]
   xyz   = model.graph.node_coordinates_of(nodes)

   doomed = [n for n, j in zip(nodes, field.volume_ratio(xyz)) if j <= 0.0]

:meth:`~HBMToolbox.Tools.kriging.KrigingField.volume_ratio` is ``det(F)`` for the
deformation gradient :math:`\mathbf{F} = \mathbf{I} + \mathbf{J}`: ``1`` preserves
volume, ``< 1`` compresses, and **``<= 0`` means the field turns the mesh inside out
there** -- the analytic prediction of exactly what ``checkQuality`` would report
afterwards as ``negative_volume``. Combined with the amplification of the previous
section, that is a cheap answer to "how far can I push this?": scale the field down
until nothing is non-positive any more.

:meth:`~HBMToolbox.Tools.kriging.KrigingField.strain` gives the full picture as
``[e_xx, e_yy, e_zz, e_xy, e_yz, e_xz]`` with engineering shear.

.. note::

   The default measure is **Green-Lagrange**, not the small strain of the RBF
   mesh-morphing papers [Biancolini2020]_, and the reason is this module's own
   headline property. Repositioning an HBM limb is a rotation, and an affine drift
   reproduces it exactly -- the mesh comes through undeformed. Small strain does not
   agree: under a pure rotation :math:`\mathbf{J} = \mathbf{R} - \mathbf{I}`, and
   :math:`(\mathbf{J} + \mathbf{J}^{\!\top})/2` is *not* zero. A diagnostic that
   flags a clean repositioning as heavily strained is worse than none here.
   Green-Lagrange vanishes for any rigid motion. Pass ``measure="linear"`` for the
   published measure, and trust it only for small motions.

Two things the gradient cannot do. It does not exist for a field solved with the
``edge_graph`` distance -- a shortest path over a graph is not a differentiable
function of position, so those methods raise rather than invent a number. And with the
``linear`` kernel it does not exist exactly *at* a control point, where :math:`K(r)=r`
has its kink; the value returned there is zero and means nothing. Evaluate between the
control points, or use ``cubic``.

Thinning the control set
~~~~~~~~~~~~~~~~~~~~~~~~

``addMeshedPoints`` on a finely meshed interface hands over thousands of control
points that mostly repeat what their neighbours already say -- and the dual system is
dense, so the solve costs :math:`O(n^3)`.
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.decimateControlPoints` drops the
redundant ones:

.. code-block:: python

   krig.decimateControlPoints(0.05)       # 0.05 model length units
   print(len(krig.control), krig.decimation_residual)

It solves on a small, widely spread subset, measures how far the *omitted* points then
miss their prescribed positions, adds the worst offenders back, and repeats until every
omitted point is inside the tolerance.

.. important::

   ``tol`` is a **tear**, not an abstract residual. A control point that stays in the
   set lands on its target exactly; a dropped one gets the interpolated value instead,
   and the difference is precisely the gap that opens between the kriged part and
   whatever that point was anchoring it to. So choose it as the largest gap you will
   accept: below what :class:`~HBMToolbox.Tools.equivalence.NodeEquivalencer` would
   close, and well below the local edge length.

How much it saves depends entirely on how redundant the set really is. A motion the
affine drift already carries collapses to the seed no matter how many points described
it; a genuinely wiggly one keeps most of them. Both answers are honest, and
``decimation_residual`` reports what was actually achieved.

It pays most under ``enforceContacts``, which re-solves on every substep and every
active-set pass -- the thinning applies to the base control set, and the loop then adds
its projected contact anchors to the thinned one as before.

On the command line: ``--decimate 0.05``.

Checking the result
~~~~~~~~~~~~~~~~~~~

Morphing moves nodes, and moving nodes distorts elements.
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.checkQuality` runs
:class:`~HBMToolbox.Tools.quality.MeshQuality` (see :doc:`checks`) over the morphed
parts afterwards, warns about anything flagged, and leaves the report on
``quality_report``:

.. code-block:: python

   krig.checkQuality().morph(model)
   krig.quality_report.warn()

Shape modes and superposition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Everything above solves *one* morph towards *one* target. For a study -- a
personalisation sweep, a DOE over postures -- you want a handful of shape changes
you can dial in independently, and you do not want to re-solve for every
combination.

You do not have to. The field is **linear** in the prescribed control motion, so
scaling the motion scales the field and adding two motions adds their fields.
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.field` hands out the solved
:class:`~HBMToolbox.Tools.kriging.KrigingField`, and that object multiplies and
adds:

.. code-block:: python

   widen  = KrigingInterpolator(model).addParts([5]).addControlPoints(x0, wide).field()
   slouch = KrigingInterpolator(model).addParts([5]).addControlPoints(x0, bent).field()

   for w in (0.0, 0.5, 1.0):                     # two solves total, then evaluate
       variant = read("model.k")                 # a fresh deck per variant
       (w * widen + 0.3 * slouch).morph(variant)
       variant.write(f"variant_{w}.k")

The two fields need not share control points -- superposition concatenates the
kernel centres and adds the drift coefficients. They *do* have to share kernel,
drift and distance metric; mixing them raises a ``ValueError``, because the
coefficients mean different things under different settings.

.. warning::

   A combined field no longer interpolates the individual control points.
   ``0.5 * widen + 0.5 * slouch`` lands on neither ``wide`` nor ``bent`` -- at every
   control point it produces the *sum* of the two motions. That is exactly what
   superposition is for, but it means a combined field is not a morph "onto a
   target" any more. When an interface has to meet a specific target exactly, solve
   a fresh field for it.

Under contact enforcement, ``field()`` returns the *unconstrained* field: the
active-set correction happens while
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.morph` runs and is not part of
a reusable mode.

How many control points is too many
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The dual system is dense: the solve costs :math:`O(N^3)` in time and
:math:`(N+m)^2` doubles in memory, and under
:meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.enforceContacts` it is re-solved
on every active-set pass. Past roughly 10 000 control points that stops being a
detail, and the morph emits a ``UserWarning`` saying so -- the same practical
ceiling reported for direct RBF solvers [Biancolini2020]_.

The count rarely runs away in hand-picked anchors; it runs away in
:meth:`~HBMToolbox.Tools.kriging.KrigingControlPoints.addMeshedPoints` on a finely
meshed interface. The fix is to thin the control set -- take every n-th interface
node, or krige a coarser group -- not to wait it out. The field is smooth between
control points anyway, so a dense interface buys far less accuracy than it costs.

Command line
~~~~~~~~~~~~

``scripts/interpolateByKriging.py`` wraps all of the above::

    interpolateByKriging.py -m model.k -p 5 -t target.k \
        --useTiedContacts --enforceContacts --substeps 20 --contactOffset 0.2 \
        -o morphed.k

``-m`` is the model at its initial coordinates and ``-t`` a deformed variant of it
(only its nodal coordinates are used). Each ``-p`` occurrence is one kriging
*group* of connected parts kriged together, so ``-p 1,2 -p 5`` runs two morphs in
turn. ``--kernel``, ``--drift``, ``--nugget`` and ``--distance`` map onto the
options above; ``-c`` adds explicit control-point nodes; ``--onlySmoothed`` writes
a self-contained sub-deck of just the kriged parts instead of the whole model.

.. _blockmesh:

Meshes from dimensions: hexahedra and pentahedra
------------------------------------------------

:mod:`HBMToolbox.Tools.blockmesh` builds solid meshes of bodies one can describe --
beams, plates with holes, tubes, impactors. A face of quads is swept into solids:

.. code-block:: python

   from HBMToolbox.Tools import blockmesh as bm

   outline = bm.i_section(height=200, width=100, web=5.6, flange=8.5, radius=12, size=2.8)
   face = bm.fill_outline(outline, size=2.8)
   beam = bm.extrude(face, 1000, layers=200).along("x")
   print(beam.check().text())
   report = bm.add_mesh(deck, beam, material=1, title="beam")   # a new part
   print(report.text())

``fill_outline`` fills any closed outline, less its holes, with quads and puts a triangle
where the shape asks for one; a rectangle comes out as a plain grid. ``grid``, ``patch``
(between four curves) and ``ring`` (between two) give quads only. ``extrude`` makes a
hexahedron of every quad and a pentahedron of every triangle; ``revolve`` turns the face about
its y axis, with pentahedra along the axis. ``join`` connects blocks where their nodes meet.

``check`` measures the volumes and corner angles and finds seams that touch without being
connected; ``add_mesh`` refuses a mesh that fails it. The new nodes are the body's own,
unless ``onto`` names parts to join (below). A wall gets one element per ``size`` of its
thickness -- for bending, take a third of it or less. Pentahedra want ``ESORT = 1`` on
``*CONTROL_SOLID``, and the one-point ``ELFORM`` 1 of a new section hourglass control.

``bridge`` fills the space between two surfaces -- a spoke between hub and rim, a rib between
two plates. ``patch`` takes the surfaces off the bodies, by where their faces are and which way
they look. ``extrude_line`` makes a wall of shells from a line, and ``add_shells`` writes it:

.. code-block:: python

   left = bm.extrude(bm.grid(range(0, 11, 5), range(0, 21, 5)), 12, layers=3)
   right = left.moved([80, 30, 20])
   rib = bm.bridge(left.patch(lambda centres, normals: normals[:, 0] > 0.9),
                   right.patch(lambda centres, normals: normals[:, 0] < -0.9),
                   layers=16, middle=0.8)                 # a waist of 80 % half way
   ends = bm.add_mesh(deck, bm.join(left, right), material=1, title="ends")
   bm.add_mesh(deck, rib, material=1, title="rib", onto=ends.part)

   wall = bm.extrude_line([(0, 0), (0, 5), (0, 10), (0, 15), (0, 20)], [-30, -20, -10, 0, 4, 8, 12],
                          closed=False)
   bm.add_shells(deck, wall, material=1, thickness=2, title="wall", onto=ends.part)

Both patches of a bridge need the same layout, as many quads each way; sizes, shapes and
numbering may differ. It leaves and meets them square, in a curve (``bend=0``: straight).

With ``onto``, nodes of the mesh that stand on nodes of those parts are not written again: the
new elements use the ones that are there, and the report says how many. A mesh that meets no
node of the parts, or touches them where it has no common node, is refused. Shells and solids
that share nodes pass on forces but no moments: let the shells run along the solid for a few
elements, as a tube does that is plugged into a bore.

.. _gridmesh:

Hexahedra in a free-form body: overlay grid and pillow layer
------------------------------------------------------------

:mod:`HBMToolbox.Tools.gridmesh` fills a closed triangle surface (or the closed shell parts of a
deck) with hexahedra only. A regular grid of the element size is laid over the body; the cells
well inside are kept and repaired until their boundary is a manifold quad surface; the boundary
nodes are put on the surface and one hexahedron per boundary quad joins the two; then the
nodes are smoothed, surface nodes sliding on the surface, a move taken only when it does not
lower the smallest scaled Jacobian of the elements it touches:

.. code-block:: python

   from HBMToolbox.Tools import gridmesh

   result = gridmesh.compute_body(points, triangles, size=2.0)   # arrays, changes nothing
   print(result.text())     # cells, scaled Jacobian, volume against the surface, deviation
   solid = result.mesh      # a blockmesh.SolidMesh
   result = gridmesh.compute_fill(deck, [84600703], size=5)     # a deck's closed shell parts
   report = result.apply(deck, material=1, title="core")        # blockmesh.add_mesh

For a tube or elongated unbranched body, the **guided O-grid sweep** builds continuous
rows of hexahedra along its length. Select all faces of each planar end cap. The
mesher extracts sections between the caps, fits a quadrilateral core and outer ring
to each contour, and connects corresponding quads. The element size sets the edge length round the
widest section; narrower sections share its topology with shorter edges, and the
layers along the body close up to match them (a thin end gets no flat elements).
Each section is smoothed with its outline fixed. Each cross-section must have one closed contour
and be star-shaped about its area centroid, so the line from that centroid to any
point on the contour stays inside the section.

.. code-block:: python

   # Arrays use zero-based triangle rows. Decks use shell element IDs.
   result = gridmesh.compute_body(points, triangles, size=1.0,
                                  sweep_ends=(start_rows, end_rows))
   result = gridmesh.compute_fill(deck, hull_parts, size=1.0,
                                  sweep_ends=(start_shell_ids, end_shell_ids))
   print(result.text())
   if result.ok:
       result.apply(deck, material=1)

A shell quad is selected by its single element ID. Both triangles produced during
hull preparation belong to that end. Check the reported smallest scaled Jacobian,
volume error and surface deviation before accepting the mesh. The overlay grid
remains available for closed bodies such as a sphere or torus without suitable end caps.

A body that is branched at its ends, a long bone for instance, is meshed **by regions**.
``cuts=`` lists planes as ``(point, normal)``; each cuts the hull at its section round the
point, and the regions they leave are meshed one by one: a region between two cuts is
swept, a region with one cut (a branched end) is meshed on the overlay grid. The nodes on a
cut are laid out once, as a core of about the element size with one ring round it, and both
regions use them, so the result is one mesh without tied contacts. On the overlay grid side
the grid is turned to the cut, its core keeps to the cut's core for a few layers and then
widens by a cell per layer; several grid positions are tried until no element is below the
target. Where the cut's core cells are oblong or slanted (a sweep through a triangular or
flat section lays them so), each position is tried a second time on the region stretched
across the cut so that they are squares, and the mesh is taken back and smoothed again;
the better is kept. :func:`~HBMToolbox.Tools.gridmesh.cut_across` gives a cut across the body at a
picked surface point: a ray from the point into the body finds the middle there, and the
plane of the smallest section round that middle is taken, in any direction -- across a
femoral neck as well as across the shaft.

.. code-block:: python

   points, triangles = gridmesh.hull_surface(deck, hull_parts)
   cuts = [gridmesh.cut_across(points, triangles, deck_point) for deck_point in picked]
   result = gridmesh.compute_fill(deck, hull_parts, size=3.0, cuts=cuts)
   print(result.text())        # one line per region, the nodes shared on the cuts

``methods={region: "sweep" | "overlay"}`` (regions numbered from 1 as the cuts leave
them) chooses otherwise; :func:`~HBMToolbox.Tools.gridmesh.cut_regions` gives the regions
before meshing -- the cuts each touches, its closed hull and its default method -- to show
them or to choose. Swept regions that meet are swept one after the other, each
taking the nodes of the cut it shares with the one before (the same core and ring), so a
long body can be cut where its cross-section changes. A region between two cuts that cannot
be swept (not a tube there: a branch) goes on the overlay grid, unless ``methods`` asked
for the sweep.

A region on the overlay grid may have several cuts at angles to each other, a branch or a
bend. One grid fits one cut, so the region is meshed in a warped space in which every cut is
a plane of the grid: near each cut the warp turns the region by a right angle or none
(whichever bends it least) and scales it so that the cut's core cells are the first cut's;
in between, the turn and the scale are spread over the region on tetrahedra of it, and the
warp is the field whose gradient is closest to them. The grid is filled there with a column
over every cut's core, smoothed, taken back through the warp and smoothed again in the body;
the cuts' nodes stay as they were laid out. A cut near a branch keeps a short column (a
cell or two), so the body beside it keeps its grid. The largest cut sets the grid; when no
setting reaches the target that way, each other cut in turn does.

A femur of a body model cut below the trochanters and above the condyles, at 3 mm: 31 680
hexahedra, smallest scaled Jacobian 0.46, the shaft swept and both ends on the overlay grid,
224 nodes shared on the two cuts, in 17 s. Cut across the femoral neck as well, the head is
a region of its own and the trochanters a region with two cuts (on a warped grid): smallest
0.42 at 3 mm and 0.40 at 5 mm, in 26 s each. The humerus, radius, ulna, tibia, fibula and
femur of the same model, cut across the shaft at a quarter and three quarters of their
length, come out at 3 and 5 mm with a smallest scaled Jacobian of 0.31 to 0.44. Cut where
an end already widens (at 15 % of the length), single elements in the first layer behind
the cut can stay poor; cut in the shaft.

Smooth bodies (sphere, ellipsoid, torus, rounded box) come out with a smallest scaled Jacobian
of 0.6, no negative element, a volume within 2 % of the surface's and boundary faces within
a fifth of an element of it. ``frame=`` turns the grid: by default (``"principal"``) along the surface's principal axes, so
a long body such as a muscle is meshed along its length (a body without preferred axes, a cube
or a ball, keeps the model's). The axes come from the surface's second moments of area,
integrated exactly over each triangle, so a plane face counts the same however it is cut: a
cube of twelve triangles once had a grid axis on its diagonal, and lost 10 % of its volume;
a direction, e.g. a fibre direction, puts one grid axis along it
and the others along the cross-section's axes; None keeps the model's axes. ``origin=`` places it,
``margin=`` sets the least depth of the core cells (default 0.3 sizes, which is also the
pillow layer's least thickness; a thin pillow follows thin and sharp parts better), and
``inside=`` replaces the surface's inside test by a function (asked in model coordinates,
whatever the grid's frame). The volume is summed from a point on the surface, not from the
origin, so a body far from it (a million units off) keeps its volume and its suggested size.

Pentahedra (``wedges=True``, the default). Where the body is thin or has a sharp border, the
pillow elements can crowd together or fold: the outer nodes of several boundary quads land on
the same sharp edge. After a first smoothing, outer nodes of poor elements that lie closer than
0.4 sizes are merged (the opposite edge too, up to 0.65 sizes): such a hexahedron becomes a
pentahedron in LS-DYNA's layout ``N1 N2 N3 N4 N5 N5 N6 N6``. A merged edge is shared by the
next element along it, which then becomes a pentahedron as well; a run of merged edges that
ends somewhere leaves an element with one merged edge (seven nodes), which only pyramids or
tetrahedra fill. Such runs are taken back: only rings that close on themselves stay, so the
mesh is hexahedra and pentahedra only, conforming. In practice that is rare -- a sharp rim
running right round the body -- and most bodies come out as hexahedra alone. The report
counts hexahedra and pentahedra and gives the smallest scaled Jacobian of each (the corner
measure :class:`~HBMToolbox.Tools.quality.MeshQuality` and :mod:`~HBMToolbox.Tools.blockmesh`
use). On an organ
surface with a thin, sharp border and a thin lobe (about 7000 triangles, 5 mm elements) the
margin of 0.3 alone turned the folded elements into sound hexahedra; where it does not, the
merges take over.

The limits: sharp convex edges and thin rims are not followed, the outer faces cut across them,
so a body with a knife edge (a lens, a flange) comes out short by the rim, a few percent of its
volume; the report says so, and ``ok`` is false when the volume is off by more than 5 % or 2 %
of the faces are more than half an element from the surface (the size is too coarse for the
body: use a smaller one); ``apply`` refuses such a mesh. Walls thinner than about 2
elements get no core cell (a wall of three elements is meshed with one core layer and a pillow
layer to each side). Where the body is too thin for the size -- the tendons at the ends of a
long muscle, a thin end -- the size is made smaller there (``thin=True``, the default): body
that a grid of a third of the size would reach, more than 1.5 sizes from the core cells, has
its grid cells (and two round them) split into 27 cells of a third of the size, with
transitions of hexahedra only to the whole cells round them (templates for a marked corner,
edge or face). The pillow layer follows the finer cells, its normals evened out at the steps.
A spindle-shaped muscle of 420 mm, 5 mm elements, kept 5 mm in the belly and had 1.7 mm
elements along its tendons, at least two by two across, instead of ending 60 mm short; where
the split cells give folded elements (a sharp rim), the cells are kept whole and the report
says so -- after the first smoothing stage already when more than 0.5 % of the elements are
still folded then (a flange with a knife edge: 54 s instead of 214 s).
:func:`~HBMToolbox.Tools.gridmesh.suggest_size` proposes a size: about six elements across the
body's typical :func:`~HBMToolbox.Tools.gridmesh.thickness` (four times its volume over its
area: a cylinder's diameter), rounded (5 for that muscle, which is 29 thick). ``progress`` is told what is being done; what it raises ends the meshing (a way to
cancel it; it is asked at least every few seconds even on a large body).
:meth:`~HBMToolbox.Tools.gridmesh.GridMesh.scaled_jacobians` gives each element's
measure. Where elements fold at a sharp border or a notch of the surface depends
on where the grid's nodes fall, not on how fine the grid is: when elements stay poor (scaled
Jacobian below 0.2), or the volume is off by more than 5 %, the body is meshed again on the grid shifted by half a cell along x, then
y, then z (``retry=True``, the default; not with ``origin`` given), and the best mesh is kept;
the report says which. An organ surface that folded seven elements at 4 mm came out as
hexahedra alone, the smallest scaled Jacobian 0.58, on the first shifted grid (twice the time).
When no grid gives a sound mesh, the report counts the elements that are not positive. The
elements have nodes of their own: the shells of a hull stay and are not connected.

The smoothing (the sweeps over the nodes, the closest points on the surface, the shaping of the
outer quads) is compiled when the Rust extension is built; ``backend`` chooses as for the tet
refinement below (``None``: the compiled one when it is there, ``"python"``: the reference,
``"rust:strict"``: the compiled one or an error; a fault of the compiled code is logged and the
step done again in Python). The two give alike, not identical meshes. An organ surface meshed
at size 3 in 20 000 hexahedra takes 4.7 s instead of 35 s, with the same scaled Jacobians.

.. _tetmesh-package:

A solid part meshed anew
------------------------

:mod:`HBMToolbox.Tools.repart` meshes a solid part again, in place, with the part's free surface
as the body: in tetrahedra, or in hexahedra (pentahedra where the body asks for them). The part
keeps its id, material and title; its old elements, and the nodes only they used, go.

.. code-block:: python

    from HBMToolbox.Tools.repart import compute_remesh

    plan = compute_remesh(deck, 1001, 5.0, elements="tetra")    # changes nothing
    print(plan.text())
    report = plan.apply(deck)                                    # or remesh_part(...)

For a guided hexahedral sweep, select the two complete planar caps on the solid
part's free surface. Each face is a sequence of three or four deck node IDs.
The order of the corners is immaterial. A quadrilateral selects both triangles
of its surface split. The same cross-section requirements as for the
:ref:`guided O-grid sweep <gridmesh>` apply.

.. code-block:: python

    plan = compute_remesh(deck, 1001, 5.0, elements="hexa",
                          sweep_faces=(start_faces, end_faces))
    print(plan.text())
    if plan.ok and plan.sound:
        report = plan.apply(deck)

If the caps were selected from the triangles returned by :func:`~.part_surface`,
pass their zero-based row indices with ``sweep_ends=(start_rows, end_rows)``.

What touches the part decides what is possible:

* Tetrahedra on the surface as it is (``surface="keep"``, the default for tets): only the
  inside is new. Shells on the surface, neighbours sharing its nodes, node sets there keep
  what they hold.
* A new surface (``surface="remesh"``, and always for ``elements="hexa"``): every node of the
  part is new. Shell parts lying wholly on the surface (a coat, a capsule) are made anew from
  the new outer faces, wound as before. Other elements using the part's nodes -- a neighbour's
  solids, a membrane only partly on the surface -- are reported and :meth:`~.PartRemesh.apply`
  refuses; with ``neighbours="tie"`` they keep those nodes, and a
  ``*CONTACT_TIED_NODES_TO_SURFACE_OFFSET`` (shells: ``*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_OFFSET``)
  ties them to a segment set of the new outer faces.
* Sets and outputs that name nodes or elements which go are reported and block, unless
  ``force=True``.

A section whose element formulation does not fit the new shape is copied with one that does
(13 for tets, 1 for hexahedra, or ``elform=``); the old section stays for whoever else uses it.
A failure while writing puts the deck back as it was. The MCP recipe is ``remesh_part``.
``progress`` hears what the mesher does (what it raises ends it);
:attr:`~.PartRemesh.min_jacobian` and :meth:`~.PartRemesh.scaled_jacobians` give the quality of
hexahedra (the :class:`~.gridmesh.GridMesh` is :attr:`~.PartRemesh.grid`);
:meth:`~.PartRemesh.stale` says whether the part's solids changed since; :func:`~.part_surface`
is the closed surface the part is meshed from (for :func:`.gridmesh.suggest_size`).

New ids from a start. ``ids_from=12_000_000`` (or ``{"node": ..., "element": ...}``) on
:meth:`~.PartRemesh.apply`, :func:`~.remesh_part`, :func:`.blockmesh.add_mesh`,
:func:`.blockmesh.add_shells`, the fills of :mod:`.tetmesh` and :mod:`.gridmesh` and their
recipes takes the lowest free node and element ids from there on, stepping over ids in use;
``deck.get_new_ids(kind, count, start=...)`` does the same for any kind of id.

Tetrahedra in a closed shell surface
------------------------------------

:mod:`HBMToolbox.Tools.tetmesh` fills the volume a closed set of shell parts encloses with
linear tetrahedra, keeping the shells' nodes and ids (an implementation of its own; the
mesher is a Python prototype):

.. code-block:: python

   from HBMToolbox.Tools import tetmesh

   fill = tetmesh.compute_fill(deck, [84600703], max_seconds=120)   # changes nothing
   print(fill.text())                                   # size, angles, what was not met
   report = fill.apply(deck, material=12, title="omentum core")     # or part=<solid part>

``compute_fill`` refuses parts that do not close one body, with the ids of the shells at
fault (:class:`~HBMToolbox.Tools.tetmesh.fill.FillError`). The new nodes are rounded to what a
``*NODE`` card holds before the mesh is checked, so what is checked is what is written.
``apply`` puts nodes, elements, part and section into the hull's include file (or
``include=``), with ids from its label range; a new section gets ELFORM 13. It refuses a mesh
that misses the size or angle asked for unless ``accept_quality=True``, one with gaps or
inverted elements always, and a hull that changed in the meantime. When it refuses or fails,
the deck is as it was. ``fill_hull`` does both steps. ``progress=`` is called with what is being
done, many times a second; raising from it ends the run, and the deck is untouched.

That way the tets stand on the shells as they are, and are as big as they are. For elements
of a size of your choice pass ``size``: the surface is meshed anew in triangles of that edge
length first, and the body filled from there at the same size:

.. code-block:: python

   fill = tetmesh.compute_fill(deck, [84600703], size=5)
   print(fill.text())       # edges of the surface mesh and of the tets, volume lost

Sharp edges (over 40 degrees) and corners stay, all nodes lie on the given surface, and where
it bends tightly the triangles are smaller. The tets then have nodes of their own: tie the
shells to them or delete them. ``compute_body(points, faces, size)`` does the same for a
surface that is in no deck, such as the ``skin()`` of a :ref:`blockmesh <blockmesh>` body:

.. code-block:: python

   tube = bm.extrude(bm.section_face({"tube": [100, 80]}, 5), 100, layers=20)
   fill = tetmesh.compute_body(tube.points, tube.skin(), size=5)
   report = fill.apply(deck, material=1, title="tube")

With a size, 50 000 tets take about 15 s. On the shells as they are, a hull of 5000 triangles
takes a minute or two, and one whose nodes lie on regular circles or grids (a cylinder, a
box) far longer: give those a size.

The improvement of the tets (``refine`` and ``mesh_hull``: sizing, edge removal, flips,
smoothing, new nodes where nothing else helps) is compiled when the Rust extension of the
library is built (``DynaParser/_rust/build.sh``, or ``pip install -e .``), and so are the
surface remeshing (:func:`~HBMToolbox.Tools.tetmesh.remesh.remesh_surface`, its ``backend``;
the feature lines are found in Python) and the boundary recovery after the Delaunay start
(:func:`~HBMToolbox.Tools.tetmesh.recover.tetrahedralize`; ``mesh_hull`` hands its ``backend``
on). The compiled recovery gives the very tets of the Python one, in the same order, so the
refinement after it ends the same way. ``backend=None`` (the default) takes the
compiled one when it is there and Python otherwise, ``"python"`` forces the Python one (the
reference: the two follow the same algorithm and acceptance rules, but give different meshes
and reach the limits equally often), ``"rust:strict"`` raises when the extension lacks it.
The compiled one is deterministic, lets go of the interpreter while it works, reports to
``progress`` and honours ``max_seconds`` about every tenth of a second, and when the moves get
stuck it repeats the run with another order of equal candidates (``Tuning.restarts``) and
keeps the best. On a sphere meshed with 77 000 tets the whole ``compute_body`` takes 5 s
instead of 11 s, the refinement 0.8 s instead of 6.7 s; with 311 000 tets 22 s instead of 45 s,
the refinement 5 s instead of 28 s. An organ surface remeshed at size 3 and filled with
179 000 tets takes 5.9 s instead of 16.8 s (surface 0.3 s instead of 3.8 s, recovery 0.8 s
instead of 4.7 s). (The seed lattice, ``Tuning.seed``, and the recovery inside cavities,
``Tuning.remesh_recover``, run in Python.)

The steps are there one by one as well:

.. code-block:: python

   hull = tetmesh.read_hull(deck, [84600703])
   report = tetmesh.diagnose(hull)        # open / non-manifold edges, duplicates,
   print(report.text())                   # self-intersections ... with shell ids
   prepared = tetmesh.prepare(hull)       # triangles, wound outward; volume
   check = tetmesh.verify_tets(prepared.tri_index, prepared.points, tets)
   print(check.text())                    # boundary, connectivity, orientation, volume

``diagnose`` names every flaw by its shell and node ids, so a viewer can mark it;
``prepare`` splits each quad along the diagonal with the larger smallest angle and
turns every closed shell outward (it raises :class:`~HBMToolbox.Tools.tetmesh.hull.HullError`
on a hull it cannot use). ``verify_tets`` checks any tetrahedral mesh against the
prepared hull independently of whoever made it: the boundary faces are exactly the
hull's triangles with their winding, every interior face is shared by two tets the
opposite way round, every tet is positive in LS-DYNA's convention (decided exactly
where floating point cannot), and the volumes add up to the hull's.

.. _rigidbody-package:

Rigid-body solver
-----------------

:mod:`HBMToolbox.Tools.rigidbody` is a general rigid-body solver on numbers only: a
tree of rigid **bodies** joined by **hinges**, and a bounded least-squares solve for
the joint angles that bring chosen **points** onto chosen **goals**. It knows no deck,
keyword or node id -- the package imports neither the DynaParser nor
:mod:`~HBMToolbox.Tools.positioning` -- so it serves a landmark fit, a test fixture or
a mechanism you describe in a few lines. Positioning a model off its PRIMER tree
(next section) is one application of it.

A :class:`~HBMToolbox.Tools.rigidbody.mechanism.Mechanism` is built from
:class:`~HBMToolbox.Tools.rigidbody.mechanism.Joint` objects (parent body, child
body, pivot, axes, stop angles; ``Joint.hinge`` and ``Joint.ball`` are the shortcuts),
and
:class:`~HBMToolbox.Tools.rigidbody.solver.RigidBodySolver` takes the points as arrays:
reference positions ``(n, 3)``, the label of the body that carries each, the goals
``(n, 3)`` and optional weights. A planar arm of two unit links, its tip sent to
``(1, 1)``:

.. code-block:: python

   import numpy as np
   from HBMToolbox.Tools.rigidbody import Joint, Mechanism, RigidBodySolver

   arm = Mechanism(
       [Joint.hinge(1, 2, pivot=[0, 0, 0], axis=[0, 0, 1], limits=(-10, 150)),
        Joint.hinge(2, 3, pivot=[1, 0, 0], axis=[0, 0, 1], limits=(-10, 150))],
       free_root=False)                       # body 1 is the fixed base

   solver = RigidBodySolver(arm)
   result = solver.solve([[2.0, 0.0, 0.0]],   # the tip, in the reference position
                         [3],                 # carried by body 3
                         [[1.0, 1.0, 0.0]])   # where it should be
   print(result.ok, result.q)                 # True, the two angles in degrees
   print(result.posture.move(3, [[2.0, 0.0, 0.0]]))

The bodies are integer labels (``0`` is reserved for the mechanism as a whole), the
mechanism as built is the reference position, and angles are degrees.
``free_root=True`` (the default) adds six parameters at the head of the vector -- three
translations, three rotations about ``centre=`` -- for a mechanism that may also go and
stand somewhere else; ``locked={...}`` names bodies that must not articulate, which
also pins the root, since those six would move them. ``mechanism.forward(q)`` is the
:class:`~HBMToolbox.Tools.rigidbody.mechanism.Posture` of any vector, and
:func:`~HBMToolbox.Tools.rigidbody.apply.transform_by_owner` moves a whole array of
points with it.

How the solve works
~~~~~~~~~~~~~~~~~~~

The unknowns are one angle per free degree of freedom, plus six for the whole
mechanism when the root is free. The residual is the weighted miss at each point, and
the Jacobian is written down rather than differenced [Buss2004]_: a rotation of
:math:`\theta` about the axis :math:`u` through the pivot :math:`c` moves a point
:math:`p` at :math:`u \times (p - c)`, so a column is one cross product, and it is zero
for every point that does not hang below that joint.

``solve(..., start=q)`` continues from a pose instead of searching for the best one from
scratch, and leaves the whole-mechanism pre-fit alone because the mechanism is already
placed. That is what an interactive drag wants -- a few iterations per frame, each
carrying on from the last -- and it is why a drag does not flip a redundant limb inside
out between two frames. ``start`` says where the solve *starts*, not what it prefers:
pass ``anchor=`` as well (usually the same vector) to keep the pose already reached,
otherwise the damping hands whatever freedom the goals leave over back to the reference
position.

Two more things shape the answer, because a mechanism often has far more angles than a
handful of points can pin down:

* a **Kabsch fit** [Kabsch1976]_ [Umeyama1991]_ places the whole mechanism on the goals
  before any joint moves, so the root six stay small corrections rather than having to
  express a large rotation as three Euler angles;
* a small **damping** term prefers the least articulation that meets the goals, so a
  spine does not curl to spare the arm a degree. It is scaled by the size of the thing
  moved (``scale=``, default the bounding box of the points), so it behaves the same in
  mm as in m, and it biases the answer by ``damping**2`` times that scale -- far below
  any tolerance worth setting.

The stop angles are the bounds of the trust-region least squares [Levenberg1944]_, so a
joint cannot sail past a limit it has. When a goal is out of reach the solve says so --
``result.residuals``, ``result.ok`` False and ``result.at_limit`` naming the angles
resting on a stop -- rather than raising.

It is kinematics: no masses, no time, no contact.

Positioning off the PRIMER tree
-------------------------------

A dummy or HBM deck written by Oasys PRIMER carries a **tree file** after ``*END``
(:mod:`HBMToolbox.DynaParser.keywords.primer`): the model's decomposition into
``*ASSEMBLY`` bodies and how each is hinged to its parent. That is a kinematic
description of the model, and
:class:`~HBMToolbox.Tools.positioning.solve.TreePositioner` uses it to re-pose the
model -- give it nodes and where they should end up, and it finds the joint angles
that get them there and moves the mesh:

.. code-block:: python

   from HBMToolbox import DynaParser
   from HBMToolbox.Tools import TreePositioner

   deck   = DynaParser.read("thums.k")
   posed  = DynaParser.read("posture.k")        # the same node ids, already posed

   pos = TreePositioner(deck)
   pos.targets_from_deck(posed, nodes=[10597, 20589, 14963])
   report = pos.run()                            # solve, then move the mesh
   report.warn()
   deck.write("positioned.k")

``solve()`` alone finds the posture and moves nothing (it is on ``pos.posture``);
``apply()`` puts the mesh into it; ``run()`` does both. Command line:
``scripts/positionModel.py``; a narrated walk-through of the same four steps, on
a model of your own, is ``examples/positioning/``.

Where the tree itself comes from: PRIMER writes one, or an editor builds one for
a model that has none -- the assemblies, what each carries, and the hinges
between them, with the sets and stiffnesses chosen from what the deck defines.
Without a tree there is nothing to
articulate: it is the file that says where the rigid bodies are.

What the tree says a joint is
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each ``*ASSEMBLY`` child row is one hinge, and
:class:`~HBMToolbox.Tools.positioning.kinematics.Joint` reads it as the manual
defines it (Primer23UsersManual, 20.2):

* the child rotates about ``node_a``, a node **on the parent** -- or about the
  dummy H-point when the row names none;
* the dof code is a permutation of the digits 1/2/3 (rotation about the local
  X/Y/Z, "Phi/Theta/Psi"), in any order; 0 or absent permits no rotation at all;
* ``-1`` is a PIN (all three axes about ``node_a``), ``-2``/``-3`` a HINGE/LINE
  about the axis through ``node_a`` and ``node_b`` -- and with no joint stiffness,
  a ``node_b`` makes it that axis whatever the digits say;
* the axes the digits name come from the ``CIDA`` of the
  ``*CONSTRAINED_JOINT_STIFFNESS`` the row references, else from the dummy's own
  ``*AXES`` / ``*H_POINT`` cosines, else global;
* the **soft** stop angles on the child row bound the solve -- they exist precisely
  for positioning -- and where a joint has none, the *true* stop angles of its
  ``*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED`` do. ``limits="true"`` uses only the
  latter and ``limits="none"`` leaves every angle free.

Anything it cannot read -- an unknown dof code, a pivot node the deck does not
define, a coordinate system that is not there -- locks that hinge and says so in the
report rather than guessing an axis.

A joint with several angles applies them in the order of its dof digits, each about
its axis as the angles before it have turned it: intrinsic Euler angles,
:math:`R = R(a_1, q_1)\,R(a_2, q_2)\,R(a_3, q_3)`. So only the first axis stays
put in the parent and only the last turns with the child -- the angles are a
parametrisation, not a way of turning a limb.
:meth:`~HBMToolbox.Tools.positioning.kinematics.Joint.turn` is that way: it turns
the joint about one axis of the ``CIDA`` (fixed in the parent) or of the ``CIDB``
of its joint stiffness (carried by the child; without one, ``CIDA`` as the child
carries it) and returns the angles that are. A joint with fewer than three angles
gets the nearest turn it can make, and every step stops at the stop angles::

    joint = kinematics.joints[label]
    q[kinematics.columns(label)] = joint.turn(
        kinematics.angles_of(q, label), "Z", 15.0, about="cidb")  # a twist

:meth:`~HBMToolbox.Tools.positioning.kinematics.Kinematics.turn_axes` says where
those axes are in a posture -- the pivot and one unit axis per angle, carried by
the parent (``"cida"``) or the child (``"cidb"``) -- which is what a view draws.

.. _rigid-body-solver:

The rigid-body solver in brief
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Behind :class:`~HBMToolbox.Tools.positioning.solve.TreePositioner` -- and behind
any interactive drag of nodes built on it -- is a **rigid-body solver**: every ``*ASSEMBLY`` of
the tree moves as one rigid body, turned at the hinges the tree gives it, and the
solver looks for the joint angles that bring the reference nodes onto their
targets. It is a bounded least-squares problem over a few dozen angles, not over
the mesh, so it takes well under a second on a body-sized model whatever its node
count.

* **In:** the tree's hinges (pivots, axes, stop angles) and ``node -> target``
  pairs, each with a weight.
* **Out:** a posture -- one rotation and translation per assembly -- and a
  :class:`~HBMToolbox.Tools.positioning.solve.PositioningReport`; ``apply()``
  moves the assemblies' nodes and the kriging blend carries the rest
  (:ref:`below <positioning-one-piece>`).
* **Not in it:** masses, time and contact. It is kinematics, so a posture the
  tree allows can still be one the flesh does not -- check the mesh afterwards.

What the tree adds to the solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

How the solve itself works -- the analytic Jacobian, the Kabsch pre-fit, the damping,
``start`` and ``anchor`` -- is in :ref:`the rigid-body section <rigidbody-package>`.
What is particular to the tree:

* ``free_root=False`` pins the dummy -- a seated occupant whose H-point must not move.
  An ``*ASSEMBLY`` the tree file marks **locked** is not articulated, and it pins the
  dummy as well whatever ``free_root`` says: those six move every assembly there is, so
  a free root and a body that must stay where it is are not both available. Locking
  the root assembly is how a model is anchored while its limbs are posed. Locking one
  further down stops it being *articulated* but not being carried by the hinges above
  it, and the report says so.
* the root rotations turn about the dummy H-point, and the damping is scaled by
  :meth:`~HBMToolbox.Tools.positioning.solve.TreePositioner.model_scale`, the
  bounding-box diagonal of the nodes the assemblies carry, so it behaves the same in mm
  as in m.
* a target node that no assembly carries is refused: there is no rigid body to move it
  with, and silently leaving it behind would be the worst answer available.
* the **reference configuration** is the model as it was when the positioner was made:
  it is snapshotted there, so applying a posture and solving again measures against
  the model, not against the pose just made. ``solve(start=q)`` continues from a pose,
  and ``anchor`` is the positioner's attribute for the pose the damping measures from.

.. _positioning-one-piece:

Keeping the model in one piece
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An assembly carries the nodes of its ``parts`` and ``set_parts``, plus its
``set_nodes``. That leaves two awkward classes of node, and neither is guessed at:

* a node **two** assemblies claim -- the normal case at a joint -- goes to the
  one deeper in the tree, so the interface follows the child;
* a node **no** assembly claims -- soft tissue spanning a hinge, a part outside the
  tree entirely -- is not carried rigidly at all. Moving only the assemblies would
  tear the mesh open at every joint, so these nodes are carried by a dual-kriging
  blend (:doc:`the morpher <tools>` again): one field is fitted to the assemblies'
  own rigid motion -- a spatially spread sample of each body's nodes, from where
  they were to where the posture puts them -- and evaluated at every unowned node.
  Near a body the field reproduces that body's motion, so the flesh stays on the
  bone; between two bodies it interpolates.

``blend=False`` turns that off, which is worth doing once to see the articulation on
its own. ``sample=`` sets the control points per assembly (the kriging solve is
dense, so this times the assembly count is what it costs) and ``decimate=`` thins
them further.

``distance="edge_graph"`` changes what the field means by *near*. By default the
kernel measures the straight line, which does not know the model is a body: an
upper arm folded against the chest is a millimetre from it in space, so the blend
lets the two drag on each other even though the flesh between them runs down to the
shoulder and back. The edge-graph metric measures through the mesh instead
(:ref:`the morpher's distance metric <kriging-distance>`), so the field follows the
material. ``distance_parts=`` picks the parts whose elements make that graph; the
default is every part of the model, so as much of it as possible ends up in one
graph.

How much that buys depends on whether the mesh is *connected*, and a body model's
usually is not where it matters -- flesh is tied to bone rather than sharing its
nodes. The blend measures a pair the graph cannot connect by the straight line
rather than failing (:ref:`when the mesh is not one piece <kriging-distance>`), so
the setting always works; whether it *does* anything is a different question. Ask
:func:`~HBMToolbox.Tools.kriging.edge_graph_components` beforehand, and read the
share of pairs that crossed a gap that ``verbose=True`` reports afterwards. Near
100% means the sweeps were paid for nothing.

It is much slower, and the control count sets how much: the metric solves one
shortest-path sweep of the whole model's edge graph per control point, so the
``sample=`` trade above stops being about the dense solve and starts being about
Dijkstra. Reach for it when you can see the straight-line blend bleeding across a
gap; otherwise the default is the right one.

What the report answers
~~~~~~~~~~~~~~~~~~~~~~~

:class:`~HBMToolbox.Tools.positioning.solve.PositioningReport` keeps the two
questions apart, like the other checks: ``ok`` is *did every reference node reach
its target*, and ``complete`` is *was the whole model accounted for*. It carries the
per-node misses, the solved angles per assembly, the degrees of freedom sitting on a
stop angle (the first thing to look at when a target was missed), and as ``skipped``
everything that was not carried -- a mechanism link that is not enforced, an
undefined set, a hinge that could not be read.

What it costs
~~~~~~~~~~~~~

The solve does not care how big the mesh is -- its unknowns are the joint angles,
a few dozen of them -- so on a body-sized model the time goes where the nodes are.
On ``benchmarks/positioning_profile.py`` (20 assemblies, 293 000 nodes, 63 dofs):
working out which node each assembly carries is one vectorised pass over the
element table (~150 ms), reading the hinges is a single coordinate lookup (~6 ms),
the solve is under a second, moving the assemblies' own nodes is one read and one
write (~65 ms), and **the blend is the rest of it**.

That last one is the knob worth knowing. A dual-kriging system is dense, so its
cost climbs faster than the control-point count: on that model 500 control points
take 0.55 s, 2 000 take 0.8 s, 4 000 take 2.5 s and 8 000 take 5.6 s. It is not
waste -- the extra points measurably tighten the field between the bodies -- but it
is a trade, and ``sample=`` (per assembly, default 200) and ``decimate=`` are how
you make it. Turn the blend off entirely while you are still working out the
targets, and switch it on for the run you keep.

One environment note, because it costs more than anything in this module: on a
many-core machine a threaded LAPACK spends longer starting threads for the solve's
small matrices than doing their arithmetic. The trust-region step therefore
defaults to the iterative solver, which touches no LAPACK
(:data:`~HBMToolbox.Tools.positioning.solve.DEFAULT_TR_SOLVER`); pass
``tr_solver="exact"`` to go back to the factorising one.

A posture as a card
~~~~~~~~~~~~~~~~~~~

The tree can *store* postures: a ``*POSITION`` holds a title and, per assembly, its
notional centroid and a 3x3 of direction cosines
(:class:`~HBMToolbox.DynaParser.keywords.primer.PositionKeyword`, which reads and
writes those rather than keeping the block as text). Two rules come with them,
both PRIMER's:

* the **first** stored position is the reference one --
  :attr:`~HBMToolbox.DynaParser.model.primer.PrimerDummy.reference_position`. It
  records where the model currently stands and every other position is stored
  relative to it, so a new posture is added as a further ``*POSITION`` and that
  one is left alone;
* positions are referenced **by name**, not by number, which is what makes them
  portable between contexts --
  :meth:`~HBMToolbox.DynaParser.model.primer.PrimerDummy.position` looks one up by
  title.

.. code-block:: python

   dummy = deck.get_primer_treefile().dummy(1)
   seated = dummy.position("Seated")
   seated.position_of(12).centroid          # where assembly 12 sits in it

One thing it does **not** claim: that the posture is physically sound. This is
kinematics -- no masses, no contact -- so a posture the *tree* allows can still be
one the *flesh* does not. ``check_quality=True`` runs
:class:`~HBMToolbox.Tools.quality.MeshQuality` over the moved model and puts the
answer on the report; the penetration check (:doc:`checks`) is worth a pass too
after a large re-posture.

.. _positioning-anatomy:

Muscle-tendon structure: the anatomy file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A model with separately modelled muscles, tendons, bones and ligaments says what
belongs to what only implicitly: a tendon shares nodes with its muscle and is tied
to a bone by a ``*CONTACT_TIED_*`` card, and 1-D elements (*fibres*, beams or
discrete springs in parts of their own) sit on a muscle's surface.
:func:`~HBMToolbox.Tools.positioning.anatomy.discover` reads that structure back
out of the deck; it moves nothing. The one thing it cannot know is how *your*
model names its parts, so you tell it in a small TOML **anatomy file**
(a commented template is ``scripts/anatomy_template.toml``; its regular
expressions are examples):

.. code-block:: toml

   [classify.bone]
   titles = ["(?i)^(femur|tibia)"]
   [classify.muscle]
   titles = ["(?i)muscle"]
   exclude_ids = ["900-910"]
   [classify.tendon]
   titles = ["(?i)tendon"]
   [classify.ligament]
   titles = ["(?i)ligament"]
   [classify.fibre]
   ids = ["9000000-9999999"]

* ``[classify]`` -- the classes ``bone``, ``muscle``, ``tendon``, ``ligament``,
  ``fibre`` and ``other``, each a selector: ``titles`` (regular expressions,
  ``re.search`` on the ``*PART`` heading), ``ids`` (integers or ``"a-b"`` inclusive
  ranges), ``exclude_titles``, ``exclude_ids``. A key outside that list is an error
  naming it. A part two classes select is a *conflict*: it is reported and left
  unclassified, not guessed.
* ``[bones]`` (optional) -- named bone groups, ``name = {selector}``. Without it
  the bones are grouped by shared nodes (cortical and trabecular part of one bone
  become one) and named after the title of the group's largest part.
* ``[tree]``, ``[[joint]]``, ``[pose]``, ``[[follower]]`` -- kept as plain data on
  the spec (``spec.tree``, ``spec.joints``, ``spec.pose``, ``spec.followers``;
  ``tree.file`` is resolved against the TOML file) for the posing step (below); the
  discovery gives them no meaning.

.. code-block:: python

   from HBMToolbox import DynaParser
   from HBMToolbox.Tools.positioning import AnatomySpec, discover

   spec    = AnatomySpec.from_toml("anatomy.toml")
   anatomy = discover(DynaParser.read("model.k"), spec)
   print(anatomy.summary())            # readable report; anatomy.to_dict() is JSON
   anatomy.bones_of("Rectus femoris")  # origin / insertion candidates

Command line: ``scripts/positionSoftTissue.py -m model.k -a anatomy.toml [--tree tree.key] [-o posed.k] [--json out.json]`` (steps 1 to 4 of the soft-tissue positioning; its docstring describes all steps).

What the report holds:

* **Muscle units** -- the connected components of muscle and tendon parts through
  shared nodes. Several muscle heads on one shared tendon are *one* unit. Each has
  a name (its largest muscle part), its muscle and tendon parts, its *junction
  nodes* (nodes a muscle part shares with a tendon part), its attachments and its
  fibres.
* **Attachments** -- an :class:`~HBMToolbox.Tools.positioning.anatomy.Attachment`
  of a muscle, tendon or ligament part to a bone, from every ``*CONTACT_TIED_*``
  card with the soft parts on one side and a bone on the other (node set, part,
  part set, shell set or segment set sides), and from nodes shared with a bone
  directly (``contact`` is then ``None``). A side the library cannot turn into
  nodes is not guessed at: it is a :class:`~HBMToolbox.Tools.report.Skip` in
  ``anatomy.skipped``. Being on a tied contact's side does not yet make a node an
  attachment: it has to lie on its part's **outer surface** (a part-wide side would
  otherwise tie the inside of a muscle to the bone) and **near the bone's surface** --
  the distance to the nearest face of the bone parts on the contact's other side,
  at most ``max_distance``, by default half the finer node spacing of the two sides
  (a gap a tie bridges, not a layer of elements). Each tied contact that leaves nodes
  out says how many and why (a warning); ``Attachment.distance`` is the largest
  distance of the nodes it took. Set both in the anatomy file:

  .. code-block:: toml

     [attachments]
     max_distance = 2.0        # model units; default: distance_factor x finer spacing
     distance_factor = 0.5
     surface_only = true

  Check the attachments found on a real model before posing it (render the
  attachment nodes): contact membership is a candidate, not a confirmation.
* **Ligaments** -- the bones each ligament part is attached to.
* **Fibres** -- each element of a fibre part goes to the unit whose muscle or tendon
  nodes hold both its end nodes; per unit the element ids, the count and the total
  initial length. Elements on no unit, or spanning two, are listed in
  ``anatomy.fibre_unassigned``.
* **Warnings** -- a unit without a tendon, a tendon with no bone, a unit attached to
  fewer than two bones, fibre elements assigned to no unit, class conflicts, and
  unclassified parts that share nodes with a muscle or tendon (a part the anatomy
  file forgot).

The work is vectorised over ``(node, part)`` pair arrays, so a model of a million
elements costs a few sorts. Read the warnings before trusting the structure: that
is what they are for.

Step 2: move the bones
^^^^^^^^^^^^^^^^^^^^^^

:func:`~HBMToolbox.Tools.positioning.bones.pose_bones` moves **only the bones** (the
parts of ``anatomy.bones``), rigidly, by the joint angles of the anatomy file's
``[pose]``; the soft tissue stays where it is for the later steps. The PRIMER tree
may live in a file of its own: :func:`~HBMToolbox.Tools.positioning.bones.attach_tree`
adds its keywords to a deck that has none (it refuses a deck that has one).

.. code-block:: toml

   [tree]
   file = "tree.key"            # relative to this file; optional dummy = 1
   [pose]                       # degrees
   "Tibia" = 40.0               # key: assembly label or exact title (any case)
   [pose."Left hip"]            # several dofs: a table named like the report names them
   X = 10.0
   Z = -5.0
   [[follower]]
   assembly    = "Patella"
   keep_length = "Patellar tendon"

* A ``[pose]`` value is a number (only for an assembly with a single dof, a hinge)
  or a table ``{dof name = degrees}`` with the names
  :class:`~HBMToolbox.Tools.positioning.kinematics.Kinematics` reports (``X``,
  ``Y``, ``Z`` or ``hinge``). An unknown assembly or dof name, or a number for a
  multi-dof joint, is a ``ValueError`` naming the options. Angles outside the
  joint's bounds are kept (not clipped) and reported as warnings. Unlisted angles
  and the six root dofs stay 0: the model as read is the reference pose. The angles
  of a multi-dof joint are intrinsic Euler angles in dof-digit order -- our
  convention, not yet pinned against PRIMER.
* A ``[[follower]]`` is an assembly with one dof (the patella) whose angle is
  *solved*, after the pose angles and parents first: the distance between the
  centroids of the two attachment node groups of the named tendon or ligament (it
  must be attached to exactly two bones), each carried by its bone's assembly, is
  brought back to its reference length. With several solutions the one nearest 0
  wins; with none the closest angle is taken and a warning says so.
  This is a **distance coupling** only: neither a curved length nor the orientation of
  the attachment faces is kept. ``FollowerResult.turn`` gives, per bone, the angle
  between the posed chord of the two centroids and the reference chord as that bone
  carries it; above 30 degrees a warning says the part will be distorted or inverted.
  (In the synthetic knee the short patellar tendon turns 50 degrees at 10 degrees of
  flexion and 127 at 60 -- the follower keeps its length all the same.)
* Each bone node moves with the assembly that owns it. A bone no assembly owns is a
  warning and stays. An assembly may carry flesh as well: it is
  *not* moved here and is counted per assembly in the report.

.. code-block:: python

   from HBMToolbox.Tools.positioning import attach_tree, bone_transform, pose_bones

   deck = DynaParser.read("model.k")
   attach_tree(deck, "tree.key")                  # only if the deck has no tree
   bone_pose = pose_bones(deck, anatomy, spec)    # moves the bone nodes in place
   print(bone_pose.summary())                     # angles, followers, warnings
   R, t = bone_transform(bone_pose, "Tibia cortical")   # x' = R x + t, for step 3

Steps 3 and 4: tendons, ligaments and muscles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`~HBMToolbox.Tools.positioning.soft_tissue.map_soft_tissue` carries the soft
tissue from the posed bones. Every *item* -- a ligament part, a tendon-only unit (no
muscle part: the patellar tendon), a muscle unit with its tendons -- has two end bones
and is mapped along **one centreline**:

#. *Ends.* The centroids of the item's attachment nodes on its two bones. More than two
   bones: the pair with the farthest centroids (warned: one centreline does not follow
   several heads; the attachments on the other bones are still put on them, see
   *Nodes*); one bone: the item moves
   rigidly with it (warned); none: it stays (warned); both bones on one assembly: rigid
   with that assembly.
#. *Reference centreline* ``C(s)``: the nodes are projected on the chord, binned into
   slices (24, fewer for few nodes), the slice centroids are smoothed (three Laplacian
   passes, ends fixed) and resampled to 64 points by arc length. Each node gets its
   parameter ``s_n`` and its offset ``o_n`` from the closest centreline point.
#. *Bend.* The joints on the tree path between the two bones' assemblies. Joint *k* turns
   the item about its pivot by the rotation of its child relative to its parent (checked
   against ``T_parent^-1 T_child``), a smoothstep fraction of it over a window of width
   ``r_k |theta_k|`` where the centreline passes the joint axis at distance ``r_k``: a
   tendon at distance ``r`` from the axis wraps an arc of length ``r theta``. On the
   flexor side (the centreline moves against its own tangent there) that window makes the
   curve fold into a cusp, because the smoothstep's peak slope is 1.5 / w: the item
   bowstrings instead, and the window is widened (curve speed at least 0.5, bend radius at
   least four item thicknesses).
   ``M(s) = T_A J_1(f_1(s)) J_2(f_2(s)) ...`` is the transform of bone A at one end and of
   bone B at the other; the bent curve is ``M(s) C(s)``, of length ``L_b``. If every
   window is as long as the item the joints are too far away for it to wrap: the item
   then lies on a cubic Hermite curve between its posed ends (mode ``"link"`` in the
   result) that leaves each end along the reference tangent there as the end's bone
   carries it (tangent length the chord), so the elements at an attachment are not
   sheared against their bone. ``end_turn`` is the angle between the chord and each of
   those tangents, warned above 90 degrees (the curve then leaves that end backwards:
   an S or a loop, longer than the chord).
#. *Length.* A ligament or tendon-only unit is stretched uniformly by ``L_b / L0``: that
   is its **strain** (warned above 3 %; for a ligament also a check of the joint
   kinematics; ~0 for the patellar tendon by the follower of step 2). A muscle unit keeps
   its tendons -- slope 1 from each bone to the junction with the belly -- and the belly
   takes the rest, ``lambda = (L_b - L_tendon) / L_belly0``, reached over a ramp
   (``ramp``, 5 % of the length) so that the cross-section has no step (warned outside
   0.6 .. 1.5). A side of the belly without tendon is tied to the bone: slope 1 there.
#. *Nodes.* ``x' = B(u) + Q R_M(u) D o`` (``Q`` the minimal rotation that puts the carried section
   perpendicular to the curve), ``u`` the bent-curve parameter of the node's
   target arc length; ``D`` scales the offset across the curve by ``1 / sqrt(lambda)`` in
   a belly (the volume stays) and is 1 elsewhere. With every angle 0 the map is the
   identity. Every attachment of the item -- on the end bones and on any other bone,
   each face on its own (two origins on one bone are two faces) -- goes with its bone
   exactly; the neighbours take the face's mean jump, fading over a quarter of the item
   from the face. Bone nodes are not touched; a node of two items goes where an
   attachment puts it, else to the average (see below).

.. code-block:: python

   from HBMToolbox.Tools.positioning import map_soft_tissue

   soft = map_soft_tissue(deck, anatomy, bone_pose, items=("ligaments", "tendons"))  # step 3
   soft = map_soft_tissue(deck, anatomy, bone_pose, items=("muscles",))              # step 4
   print(soft.summary())              # soft.to_dict() is JSON
   soft.items["Hamstring"].lam        # belly stretch; .strain, .tendon_error, .fibre_stretch
   soft.items["Hamstring"].mesh       # {"solids", "inverted", "min_jacobian_ratio", "volume_ratio"}
   ref, bent = soft.centreline("Hamstring")   # polylines for plots

The result (:class:`~HBMToolbox.Tools.positioning.soft_tissue.SoftTissueMap`) holds per
item ``L0``, ``L_b``, ``lambda`` (belly for a muscle, uniform for the others), the length
error of the tendon segments, the joints crossed (angle, distance from the axis, window),
the number of nodes moved and, for a muscle, the stretch ``l / l0`` of its fibre elements
(first two connectivity nodes of each) as min / mean / max. Read it for: a ``lambda``
outside 0.6 .. 1.5, a ligament strain that says the hinge axis is wrong, a tendon length
error away from 0, fibres with ``l / l0`` near 0 (inside a sharp bend), items warned as
attached to one bone or none.

``mesh`` is measured on the **written mesh**, after the attachment nodes were put on
their bones and shared nodes averaged: for the eight-node solids and thick shells of the
item's parts (tets and wedges as collapsed hexes; ten-node tets are skipped) the
Jacobian determinant of the trilinear map at the 2x2x2 Gauss points and the centre,
against the reference pose (bone nodes carried back by their bone's transform). It gives
the number of ``inverted`` elements (a negative determinant where it was positive), the
smallest ratio ``J / J0`` and the **signed** volume ratio, so an inverted element lowers
the volume instead of adding to it. Inverted elements are warned, and so is a ratio below
0.2. A length kept says nothing about the mesh: read ``mesh`` for every item.

``final`` measures the lengths on the written mesh too: the polyline through the
attachment centroids, the slice centroids of the item's nodes (binned by their reference
parameter) and the junction centroids, in the reference and as written -- ``L0``,
``L``, ``strain`` and, per tendon segment, ``tendon_error``. The strain warnings of
ligaments and tendons, and a tendon segment changing by more than 3 %, come from these
values. ``L_b``, ``lambda`` and ``tendon_error`` of the item itself are those of the bent
curve, before the attachment correction; where the two disagree the mapping did not do
what the curve says (the lattice leg's rectus: curve -21 %, mesh -1 % at 60 degrees).

On the synthetic knee at 60 degrees the hamstring keeps its volume to 1 % (least
``J / J0`` 0.89, fibres l/l0 0.74 to 1.02). The rectus unit, tied to the swinging patella,
ends in the link mode, with a nearly flat vastus element (one head of a two-headed
unit on one centreline). The patellar tendon, also in the link mode, has an inverted
element at 60 degrees although the follower keeps its chord to 1e-15: no patella angle
keeps that short tendon's orientation (``turn`` > 50 degrees from 10 degrees of flexion
on), and that synthetic leg has its extensors on the flexor side. The plausible knee of
``tests/_knee_model.py`` (extensors in front of the axis) keeps the patellar tendon
valid to 90 degrees (``J / J0`` 0.93, turn below 7 degrees). Its hamstring, on the
flexor side, is a link whose chord turns 78 degrees against the tibia at 90 degrees;
the Hermite curve takes that turn (``J / J0`` 0.86, where a straight line left 0.02).
Every reference coordinate comes from ``bone_pose.reference``, the node table
``pose_bones`` saved before it moved the bones, so the items may be split over calls
(steps 3 and 4) in any order. A node of several items -- in this call or an earlier one
on the same ``bone_pose`` -- goes where an attachment puts it on its bone if one does,
else to the average of the mappings; both are warned per item. Two calls give what
one call gives.
Command line: ``scripts/positionSoftTissue.py`` runs steps 3 and 4 after step 2.

Node equivalencing
------------------

:class:`~HBMToolbox.Tools.equivalence.NodeEquivalencer` stitches meshes that meet
at coincident-but-separate nodes: two parts built independently sit flush along a
shared boundary yet stay topologically disconnected because each owns its own copy
of the seam nodes. It finds nodes within a tolerance of each other (the same k-d
tree approach as the kriging snap), keeps the lowest id of each group, rewrites the
elements that referenced the others onto it, and removes the redundant ``*NODE``
rows.

.. code-block:: python

   from HBMToolbox.Tools import NodeEquivalencer

   report = NodeEquivalencer(deck, tol=1e-4).run()   # edits the deck in place
   print(report.summary())                            # "merged N node(s) into M group(s)"

Coincidence is transitive, so keep ``tol`` below the shortest edge you want to
survive -- a chain of nearly-coincident nodes would otherwise collapse an element.
Pass ``parts=`` to stitch a chosen interface without risking merges elsewhere, and
``coordinate="average"`` to move each survivor to its group's midpoint instead of
leaving it put.

This is a **mesh** operation: it rewrites element connectivity (every element
family) and ``*SET_NODE`` lists, but not node references in constraint / boundary /
load / coordinate cards. A ``*SET_NODE_GENERATE`` range or explicit
``*SET_NODE_GENERAL`` ``NODE`` entry that named a merged node is reported in
``report.skipped`` rather than rewritten, so run
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate` afterwards to catch any
reference the merge left dangling.

Node projection
---------------

:class:`~HBMToolbox.Tools.projection.Node2ShellProjector` projects a set of nodes
onto a shell surface, optionally keeping an offset -- for seating a mesh onto
another, or pushing nodes out of penetration. Command line:
``scripts/projectNodes2Shells.py``.

Shell thickness
---------------

:class:`~HBMToolbox.Tools.thickness.ShellThickness` resolves the thickness at
every shell node -- section, element and ``*NODE_THICKNESS`` override combined.

:func:`~HBMToolbox.Tools.thickness.scale_shell_thickness` changes it, per
*part*: ``scale_shell_thickness(deck, {2: 1.2, 5: 0.8})``. A section is often
shared with parts nobody asked about, so it is left alone; nodal (and ply)
thicknesses are multiplied, and plain shells get their section's thickness per
element, scaled, as ``*ELEMENT_SHELL_THICKNESS`` -- split into a block of their
own when their block also holds other parts' shells, so those keep their form.
The returned :class:`~HBMToolbox.Tools.thickness.ThicknessScaling` names the
parts it scaled, converted, or could not (no shells, no thickness to take).
Command line, writing the scaled parts as a sub-deck:
``scripts/scaleShellThickness.py``.

Surfaces and export
-------------------

:func:`~HBMToolbox.Tools.surface.export_surface` extracts the visible surface of a
deck -- shell elements plus the free faces of the solids -- as a
:class:`~HBMToolbox.Tools.surface.SurfaceMesh`, and writes it as STL, OBJ or a
keyword file:

.. code-block:: python

   from HBMToolbox.Tools import export_surface
   export_surface(deck, "model.stl")      # fmt inferred from the suffix

From there:

* :func:`~HBMToolbox.Tools.usd.export_usd` writes OpenUSD, optionally **animated**
  from ``d3plot`` states and coloured by a nodal result;
* :func:`~HBMToolbox.Tools.blender.export_blender` writes a Blender-importable
  scene, one collection per part;
* :func:`~HBMToolbox.Tools.strain_field.nodal_max_principal_strain` projects
  element strains onto the mesh nodes (averaging the tensor first, then taking the
  principal value) for a smooth field to colour those exports with.

Command line: ``scripts/export2Surface.py``, ``scripts/export2USD.py``,
``scripts/export2Blender.py``.

Unit systems
------------

:func:`~HBMToolbox.Tools.units.convert_deck` converts a whole model between unit
systems -- ``kg-mm-ms`` and ``t-mm-s`` are the two HBMs are built in, and
``kg-m-s`` is there because the machinery is dimensional rather than a pair of
hard-coded factor tables:

.. code-block:: python

   from HBMToolbox.DynaParser import read
   from HBMToolbox.Tools.units import convert_deck

   deck = read("model.k")
   report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
   print(report.summary())
   deck.write_structured("converted/")

A deck states no units, so what converts it is the **dimension** of each field:
on one ``*MAT_PIECEWISE_LINEAR_PLASTICITY`` card a density moves by 1e-3, a
modulus and a yield stress by 1e3, a Cowper-Symonds ``C`` (a strain rate) by
1e3, a failure time by 1e-3 -- and the Poisson ratio, the failure strain and the
exponent ``P`` beside them not at all. That table is
:mod:`~HBMToolbox.Tools.units.catalog`, and it is the file to edit when a field
needs classifying.

Four things it will not do by guessing:

* **Load curves** are two columns of raw numbers whose meaning belongs to the
  field pointing at them, so they are converted from their *use*
  (:data:`~HBMToolbox.Tools.units.catalog.CURVE_USES`). A curve nothing
  classifies is left alone; one used two incompatible ways is a conflict.
  Many material columns hold *either* the quantity or, written negative, the
  id of a curve giving it -- ``*MAT_VISCOELASTIC`` BULK = -200 is curve 200, a
  modulus over temperature. Whether a value is the id is the id registry's to
  say (:class:`~HBMToolbox.DynaParser.model.ids.NumberRef`, which also reads the
  option that decides it, such as ``*MAT_SPOTWELD``'s OPT); where it is, the
  value is left as it stands and the curve takes the units instead.
  A **nest of tables** (``*DEFINE_TABLE_3D`` / ``_{X}D``, ``_COMPACT``) converts
  level by level, each table through its own SFA and ``_COMPACT`` through its
  scale card; what each level holds is stated per depth in
  :attr:`CurveUse.nested <HBMToolbox.Tools.units.catalog.CurveUse>` -- GISSMO's
  LCSDG as a 4D table is strain rate over temperature over the Lode parameter.
  A depth a field does not state, or a level that is a user history variable,
  leaves the whole nest alone and reported. ``*DEFINE_TABLE_MATRIX`` converts
  through SROW / SCOL / SVAL, which converts the file beside it without opening
  it.
* **Parameters** are converted where every field using a ``&name`` agrees on a
  dimension; a ``*PARAMETER_EXPRESSION`` is never rewritten, since its inputs
  have been converted already.
* **The PRIMER tree**: ``*H_POINT``, ``*POINT_LOCATION`` coordinates and the
  centroids of ``*POSITION`` are lengths and are scaled; cosines and angles are
  not. A ``*POSITION`` the reader could not model (verbatim) cannot be scaled,
  and makes the report incomplete.
* **Unit-transformed includes** (``*INCLUDE_TRANSFORM`` with FCTMAS / FCTTIM /
  FCTLEN) are LS-DYNA's own unit conversion, so those factors are rescaled and
  the file's contents left as they are. A factor given as a ``&parameter``
  (``&U_Scal`` in the OVTO load cases) is resolved and written as the converted
  number, which the report lists; one that does not resolve is a conflict and
  that include is left alone. A ``*PARAMETER`` whose dimension converts by 1
  (a length between mm systems) is left as written, every digit.
* **Geometry-transformed includes** (``*INCLUDE_TRANSFORM`` with a ``TRANID`` and
  no unit factors) are converted like the rest, their ``*DEFINE_TRANSFORMATION``
  with them, operand by operand as its option reads them: TRANSL's three, the
  point of ROTATE's axis form (not its direction or angle; its POINT form has
  ids and an angle), MIRROR's two points, POINT's location, TRANSL2ND's
  distance, MATRIX's translation row -- SCALE's ratios and the ids of POS6P /
  POS6N / ROTATE3NA stay. A ``&parameter`` operand converts as a length, checked
  like every parameter. The include files' transforms are then built again from
  the converted cards, so every file still writes back on its own
  (``write_include``, ``write_structured``) in its own frame, in the new units --
  and a file whose transform no longer takes its coordinates to the model's is
  a conflict in the report. A transformation that a *unit*-transformed include
  (FCTLEN ...) uses is left as it was, and said: in which units LS-DYNA applies
  it there is not settled here.
* **Keywords the reader keeps as text** (``*INITIAL_VELOCITY_GENERATION_START_TIME``,
  ``*SENSOR_SWITCH`` ...) cannot be converted and are named, so the report is
  incomplete rather than quietly wrong.
* **Verbatim blocks** that may still hold a quantity are left exactly as they
  are, and *named* for it. ``*COMMENT`` is the case that matters: LS-DYNA does
  not act on it, but a commented-out ``*SECTION_SHELL`` still carries a thickness
  in the old units on the day somebody uncomments it, and a free-text block
  reading "units of this model are mm" is a claim the conversion has just made
  false -- the manual's own example of ``*COMMENT`` is a note stating the model's
  units. ``*CONTACT_ENTITY`` is the other. Both are reported with a reason of
  their own rather than the generic "not in the dimension catalog", which would
  read as a gap to fill instead of a deliberate skip.

That last one is why a deck carrying commented-out cards reports
``complete = False``. It is not a fault in the conversion -- the block was
converted exactly as intended, which is not at all -- but it is something a human
has to look at, so it is not allowed to pass in silence.

Read :attr:`~HBMToolbox.Tools.units.convert.UnitConversionReport.ok` (nothing
contradicted itself) *and*
:attr:`~HBMToolbox.Tools.report.CheckReport.complete` (nothing was left behind)
before trusting a converted deck; ``report.summary()`` states both. Command
line: ``scripts/convertUnits.py``.

Colours and coordinate systems
------------------------------

:mod:`~HBMToolbox.Tools.primer_color` converts PRIMER part colours to RGB and
back; ``primer_transparency(code)`` and ``with_primer_transparency(code, 30)``
read and set the transparency the code's alpha field carries (16 levels).
:class:`~HBMToolbox.Tools.coordinate_system.CoordinateSystem` wraps
``*DEFINE_COORDINATE_*`` with the transforms between local and global frames.
