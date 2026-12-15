Mesh checks
===========

Two checks guard the mesh, and they answer different questions:

:class:`~HBMToolbox.Tools.quality.MeshQuality`
    Is any *element* broken -- inverted, degenerate, or distorted past a limit?

:class:`~HBMToolbox.Tools.penetration.PenetrationChecker`
    Does any *node* start out inside an opposing contact surface?

Both matter most right after something has moved nodes -- a kriging morph, a
smoothing pass, a mirror. Those operations leave a deck that still *reads*
perfectly while containing an element LS-DYNA will abort on, or a contact that
blows up in the first cycle. Run them as a gate:

.. code-block:: bash

   python scripts/checkMesh.py -i morphed.k        # element quality
   python scripts/checkMesh.py -i morphed.k -P     # ... and the penetrations

The quality check runs by default; the penetration check is **opt-in** (``-P``),
because it is the slower of the two and it needs ``scipy``. The script exits
non-zero when anything is flagged, so it drops straight into a pipeline. The
generated API is at :doc:`../api/tools`.

Element quality
---------------

:class:`~HBMToolbox.Tools.quality.MeshQuality` scans the deck's shells and solids
and flags six kinds of issue. Every check is vectorised over the element blocks.

.. list-table::
   :header-rows: 1
   :widths: 18 12 40 30

   * - Kind
     - Applies to
     - What is measured
     - Limit (default)
   * - ``negative_volume``
     - solids
     - Signed element volume. Negative means the element is folded / inverted --
       **LS-DYNA aborts on these**, so this is the one that must always be zero.
     - ``min_volume`` (0.0): flagged when ``volume <= min_volume``
   * - ``jacobian``
     - hexes
     - Minimum **scaled corner Jacobian**: at each of the 8 corners, the
       determinant of the three edge vectors normalised by their lengths. ``+1``
       is a perfect cube, ``0`` a flat corner, negative a locally inverted one.
       Catches a hex with one corner turned inside out whose *net* volume is still
       positive -- an element the volume check alone lets through.
     - ``min_jacobian`` (0.0): flagged when ``min corner <= min_jacobian``
   * - ``degenerate``
     - both
     - Near-zero area (shells) or absolute volume (solids) -- a collapsed sliver.
     - ``min_area`` / ``degenerate_volume`` (1e-12)
   * - ``aspect_ratio``
     - both
     - Longest edge / shortest edge (zero-length collapsed edges ignored).
     - ``max_aspect`` (10)
   * - ``warpage``
     - quads
     - Out-of-plane twist in degrees: the angle between the two triangles either
       side of a diagonal, the larger over both diagonals. A flat quad is 0°.
     - ``max_warpage`` (20)
   * - ``angle``
     - shells
     - Interior corner angles in degrees (skew). Both the minimum and the maximum
       corner are checked, for tris and quads alike.
     - ``min_angle`` / ``max_angle`` (20 / 160)

How the two solid metrics are computed
--------------------------------------

The **signed volume** comes from the divergence theorem, summed over the element's
six outward-wound faces (each split into two triangles):

.. math::

   V \;=\; \frac{1}{6} \sum_{\text{faces}}
           \mathbf{p}_a \cdot \left( \mathbf{p}_b \times \mathbf{p}_c \right)

This is why it is correct for **concave** solids and for a tet or wedge stored as a
collapsed hex: it integrates the actual boundary rather than assuming a shape. A
negative :math:`V` means the boundary is wound inward -- the element is inside out.

The **scaled Jacobian** is evaluated at each of the 8 corners from the three edge
vectors :math:`\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3` meeting there, normalised
by their lengths so it is a pure shape measure, independent of element size:

.. math::

   J_k \;=\; \frac{\mathbf{e}_1 \cdot
                   \left( \mathbf{e}_2 \times \mathbf{e}_3 \right)}
                  {\left\| \mathbf{e}_1 \right\|
                   \left\| \mathbf{e}_2 \right\|
                   \left\| \mathbf{e}_3 \right\|}
   \qquad
   J \;=\; \min_{k \,=\, 1 \dots 8} J_k

:math:`J = 1` is a perfect cube, :math:`J = 0` a flat corner, :math:`J < 0` a
locally inverted one. The element takes its **worst** corner, which is what lets it
catch a hex with one corner turned inside out whose net volume :math:`V` is still
positive. It is only scored for true 8-distinct-node hexes -- the collapsed corners
of a degenerate hex are not meaningful here, and the volume check already covers it.

Reading the report
------------------

:meth:`~HBMToolbox.Tools.quality.MeshQuality.run` returns a
:class:`~HBMToolbox.Tools.quality.QualityReport`:

.. code-block:: python

   from HBMToolbox.DynaParser import read
   from HBMToolbox.Tools import MeshQuality

   report = MeshQuality(read("model.k")).run()

   report.ok                       # True if nothing was flagged
   report.complete                 # True if nothing went unchecked
   report.counts()                 # {'warpage': 12, 'negative_volume': 1}
   print(report.summary())         # one block of text, counts per kind
   report.by_kind("warpage")       # every QualityIssue of that kind
   report.worst("negative_volume", 5)   # the 5 most extreme

:meth:`~HBMToolbox.Tools.quality.QualityReport.worst` knows which direction is
"bad" for each metric: the *smallest* value for volume, area and angle checks (the
most negative volume, the thinnest sliver), the *largest* for aspect ratio and
warpage. Each :class:`~HBMToolbox.Tools.quality.QualityIssue` carries the element
id, its part, its type and the offending value, and prints itself::

    solid element 12 (part 2): inverted / negative-volume solid = -1
    shell element 2 (part 1): warped quad (out-of-plane twist, deg) = 72.08

.. _check-coverage:

What a check did not look at
----------------------------

``ok`` and ``complete`` answer different questions, and a check that confuses them
is worse than no check at all:

``ok``
   Did I find anything to flag?
``complete``
   Did I look at everything I was pointed at?

Only both together mean the model is clean. A check can always be handed something
it cannot read -- an element whose nodes the deck does not define, a contact side
it cannot triangulate -- and the tempting thing is to drop it and stay quiet. Then
silence reads as a pass, which for a pipeline gate is the one answer that must
never be wrong.

So every report here (:class:`~HBMToolbox.Tools.report.CheckReport`) carries its
skips beside its findings, and ``summary()`` always states both::

    mesh quality: 1 shell(s), 0 solid(s) checked (1 skipped: undefined node) -- OK

Note what that says: one shell was measured, not two. The element that could not be
read is named in ``report.skipped`` -- a :class:`~HBMToolbox.Tools.report.Skip` of
*what* and *why* -- and never folded into the checked count. (``deck.validate()``
is what names the dangling id itself; the report only owns the coverage.)

``checkMesh.py`` prints the skips under the findings, and ``--strict`` makes them
fail the run as well -- off by default, since "I could not check this" is not the
same as "this is broken":

.. code-block:: console

   $ python scripts/checkMesh.py -i model.k
   mesh quality: 1 shell(s), 0 solid(s) checked (1 skipped: undefined node) -- OK
       not checked -- shell element 2: undefined node
   $ echo $?
   0
   $ python scripts/checkMesh.py -i model.k --strict
   ...
   $ echo $?
   1

The same holds beyond the checks. Every tool that can be handed input it cannot
handle carries a ``skipped`` list of the same
:class:`~HBMToolbox.Tools.report.Skip` records, rather than returning a default
that reads like an answer:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Where
     - What it names
   * - ``SurfaceMesh.skipped`` / ``.complete``
     - faces on an undefined node; a part of beams or springs (no surface); a
       requested part with no elements; after ``with_coordinates``, vertices the
       state did not cover. The export scripts print it.
   * - ``MeshSmoother.skipped``
     - requested parts that are neither shell nor solid, or have no elements.
   * - ``Node2ShellProjector.skipped``
     - nodes without a coordinate, which were not projected.
   * - ``KrigingControlPoints.skipped``
     - tied contacts whose side type (SURFATYP 5-7, ...) is not resolved -- the kriged
       parts are then not held to that partner.
   * - ``KrigingInterpolator.contacts_skipped``
     - contacts ``enforceContacts`` could not enforce: a side that does not resolve
       (an undefined ``*SET_PART_TREE`` branch, a box, ...).
   * - ``ClearanceReport.skipped``
     - with ``from_thickness``, shells without a thickness on *either* side.
   * - ``nodal_max_principal_strain(..., with_coverage=True)``
     - the vertices that had a result; the rest read 0.0, which is not a
       measurement. ``export_usd`` takes those as ``NaN`` and colours them grey.
   * - ``AssemblyTree.skips()``
     - besides undefined sets and child assemblies: nodes an assembly claims
       that the deck does not define (``undefined_nodes()``), which
       ``owned_coordinates`` cannot move.
   * - ``CsdmResult`` / ``MpsResult`` / ``PvpResult.n_unmeasured``
     - elements without a finite result in any state: out of the MPS / PVP
       reduction, counted undamaged by CSDM.
   * - ``RibFractureResult.unmeasured_shells``
     - per rib, the shells with no measured strain (non-finite from the first
       state, or not written); ``unmeasured`` is the rib with no measured shell,
       whose probability and aggregates are ``NaN``.
   * - ``RibFractureResult.eroded_shells``
     - per rib, the shells that eroded during the run. They count up to their
       erosion (non-finite values in ``elout`` mark it); no fracture is
       assumed, and a rib that lost all of them is warned about.

Choosing the limits
-------------------

The defaults are deliberately loose: they are meant to catch a mesh that is
*broken*, not to enforce a house style. Tighten them for what you are doing.

.. code-block:: python

   # after a morph: has anything inverted or nearly inverted?
   report = MeshQuality(deck, parts=[5, 7]).run(min_jacobian=0.3)

   # a stricter quality bar for a mesh you are about to hand over
   report = MeshQuality(deck).run(max_aspect=5.0, max_warpage=10.0,
                                  min_angle=30.0, max_angle=150.0)

``min_jacobian`` is the useful knob. At its default of ``0.0`` it reports only
corners that have actually inverted. Raise it (``0.3`` is a common choice) and it
also warns about hexes that are merely badly distorted -- an early warning before a
further morph tips them over.

Restrict the scan with ``parts=`` when only part of the model was touched; it is
the same selection the morph tools take.

As a gate after a mesh edit
---------------------------

The morphing tools can call the check themselves.
:meth:`~HBMToolbox.Tools.smoother.MeshSmoother.run` takes ``check=True``, which
runs :class:`~HBMToolbox.Tools.quality.MeshQuality` over the smoothed parts
afterwards, stores it on ``smoother.quality_report`` and warns if the smoothing
distorted anything:

.. code-block:: python

   from HBMToolbox.Tools import MeshSmoother

   smoother = MeshSmoother(deck, parts=[10])
   smoother.run(iterations=20, check=True)      # warns if it broke something
   if not smoother.quality_report.ok:
       print(smoother.quality_report.summary())

:meth:`~HBMToolbox.Tools.quality.QualityReport.warn` is the one-liner behind that:
it logs a ``WARNING`` plus the summary if anything is flagged and returns ``True``,
and stays silent on a clean report.

Initial penetration
-------------------

An *initial penetration* is a contact that is already violated at ``t = 0``,
before the run starts -- one of the most common causes of an instant instability.

LS-DYNA offsets each shell's contact surface from its mid-plane by **half** its
contact thickness, so two shells touch when the gap between their mid-surfaces
closes to the sum of the half-thicknesses. A node penetrates when

.. math::

   g \;<\; \frac{t_s + t_m}{2}

where :math:`g` is the distance from the node to the opposing **mid**-surface and
:math:`t_s`, :math:`t_m` are the slave and master contact thicknesses. The reported
**depth** is how far past that it is:

.. math::

   d \;=\; \frac{t_s + t_m}{2} \;-\; g \;>\; 0

The subtlety is *which* thickness. The checker resolves it the way LS-DYNA does:
the geometric shell thickness first
(:class:`~HBMToolbox.Tools.thickness.ShellThickness` -- from the section, the
element, or nodal ``*ELEMENT_SHELL_THICKNESS``), then the contact's own optional
override (``SAST`` / ``SBST``, used when > 0 instead of the true thickness), then the
contact's scale factors (``SFSAT`` / ``SFSBT``). A contact with a thickness override
can therefore penetrate where the geometry alone looks fine, and vice versa.

A node the deck gives **no** thickness at all -- no nodal value, and a part whose
``*SECTION_SHELL`` has none usable -- is the case worth naming, because the
threshold above divides the world on that number. Read as ``0.0`` it would collapse
:math:`(t_s + t_m)/2` to half the other side and stop finding penetrations that are
there: an under-report, which is the expensive way to be wrong. ``0.0`` cannot
carry the difference either, since a ``*NODE_THICKNESS`` of 0 is a stated zero, so
:meth:`~HBMToolbox.Tools.thickness.ShellThickness.of_nodes_resolved` hands back a
*resolved* mask beside the thicknesses and the unresolved nodes go into
``report.skipped``, counted per contact and side::

    not checked -- plate contact: 12 node(s), tested side: no resolved contact thickness

Nothing is lost where an ``SAST`` / ``SBST`` override supplied the thickness anyway --
the check never needed the geometry there, so those nodes are not reported. This is
a **node-level** skip: unlike the side-level ones below it leaves the contact itself
checked, so a report can be short of coverage without any contact being missing
from the count.

.. code-block:: python

   from HBMToolbox.Tools import PenetrationChecker

   report = PenetrationChecker(deck).run()
   print(report.summary())
   for p in report.worst(5):
       print(p)

::

    initial penetration: 1 contact(s) checked -- 8 penetrating node(s), deepest 0.6
    contact 'plate contact': node 1 penetrates by 0.6 (gap 0.4 < (t1+t1)/2)

Each :class:`~HBMToolbox.Tools.penetration.Penetration` carries the contact, the
node, the depth, the mid-surface gap and both contact thicknesses -- enough to see
*why* it was flagged rather than just that it was.
``contact`` is the contact's display name; ``contact_index`` (also on
:class:`~HBMToolbox.Tools.penetration.Intersection`) is its ordinal among the
deck's ``*CONTACT_`` keywords, which tells apart untitled contacts of one kind and
is the same in a copy of the deck -- the focused re-check uses it to merge with its
baseline.

For contact sides defined by parts, ``report.coincident_solids`` lists pairs of
solid elements with exactly matching geometry. Such a pair makes ``report.ok``
false even when every corner lies on the other element's boundary. The checker
reports the element and part IDs separately because there is no nodal penetration
depth to report. Sharing just a face does not count.

Two parts against each other
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~HBMToolbox.Tools.penetration.PenetrationChecker.run_parts` asks the same
of two groups of parts as if an ``*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE`` joined
them -- whether or not the deck has one -- at the parts' own shell thicknesses
(``thickness=`` overrides both sides, as ``SAST``/``SBST`` would). One group alone
is checked against itself, as a single-surface contact.
:meth:`~HBMToolbox.Tools.penetration.PenetrationChecker.contacts_between` names
the deck's contacts that do hold the two against each other: a penetration
between parts that no contact joins is one the solver never sees.

.. code-block:: python

   checker = PenetrationChecker(deck)
   report = checker.run_parts([83500205], [89701001])   # hip bone vs. flesh
   print(report.summary())
   print([kw.title for kw in checker.contacts_between([83500205], [89701001])])

On THUMS AM50 V7.1 a pair takes under a second, against about 15 for the whole
model. The thicknesses are the parts' own, not a contact's override, so the depths
can differ from what the contact that joins them reports.

``run(progress=...)`` calls ``progress(done, total, name)`` before each contact
(and once at the end); raising from it stops the check -- a window's *Cancel*.

What is and is not checked
--------------------------

* Every non-tied ``*CONTACT_*`` is checked by default (pass ``contacts=`` to
  restrict). **Tied contacts are skipped** -- their surfaces are meant to be
  coincident, so they would all report as penetrating.
* Both **two-sided** contacts and **single-surface / self-contact** are handled. A
  blank ``SURFB`` is what marks the single-surface form -- the manual is explicit
  that "SURFB side is not applicable for single surface contact types".
* A side resolves to parts, part sets and shell sets, and to the **global** forms a
  model's one big contact is usually written with, which name the surface by what
  they *exclude*: ``SURFATYP`` 5 (include all non-spot-weld parts), ``SURFATYP`` 6 (a part
  set of *exempted* parts, everything else in), ``SURFATYP`` 7 (a ``*SET_PART_TREE``
  branch) and a blank ``SURFA`` on a single-surface contact (includes all parts).
  "All" means every part with shells or solids, less the ``*MAT_SPOTWELD`` parts.
* A **one-way** contact (``NODES_TO_SURFACE``, ``ONE_WAY``, ``BEAMS_TO_SURFACE``)
  checks SURFA's nodes against SURFB only, as the solver does; any other two-sided
  contact checks both directions.
* Nodes **on both sides** (a merged boundary, or ``SURFBTYP`` 5 with SURFA's parts
  among all) are still checked, but not against the facets in their own topological
  neighbourhood (``neighbor_rings``) on the other side: that is the same mesh, not a
  penetration. Against any other part they count as every node does.
* For a single surface, a node is tested against every facet *except* those in its
  own topological neighbourhood (``neighbor_rings``, default 1). Without that, a
  smoothly continuing surface would report itself as self-penetrating; with it,
  only a genuinely separate piece -- a fold, or another part of the set -- is
  flagged.
* ``rel_tol`` (default 1e-3) and ``tol`` (default 1e-6, model units): a penetration
  shallower than ``rel_tol`` times the contact distance of its pair --
  ``(t_node + t_facet) / 2`` -- or than ``tol``, whichever is larger, is dismissed
  as rounding or a just-touching surface. A body model is built with its surfaces
  *at* the contact distance, so without the relative part every rounded coordinate
  there is a finding (2148 of 3904 on THUMS AM50 v4.1); 0.1 % of the contact
  thickness means the same in any unit system. The checker applies these limits
  to each pair before choosing the deepest hit per node or edge. ``rel_tol=0`` leaves ``tol`` alone.

**Solids** take part with the free faces of their elements, at a contact
thickness of zero (``SAST`` / ``SBST`` are "only for contact with shell elements").
A thick-shell part (``*ELEMENT_TSHELL``) is read the same way: eight nodes between
two faces, a solid to a contact.
Against a solid part a node is also penetrating when it lies *inside* it: the sign
comes from that part's nearest face, whose normal points out of the element, and
among faces equally near -- an edge, a corner -- the one facing the node most
squarely decides; where the faces facing it most squarely disagree (a two-sided
seam) nothing is claimed. The depth is then the half-thicknesses *plus* the
distance, and the gap is reported negative. The search reaches about one element
below the surface, so a deeper overlap is found along its rim, where the two
surfaces cross. A node deeper than that below a *closed* solid skin is still
found: each closed skin is asked on its own, by rays, for the nodes in its bounding
box (so neither the size of other solids of the contact nor a deep overlap hides
it), and the depth comes from the skin's nearest face. A tetrahedron is given its own four faces whichever of LS-DYNA's
two layouts it is written in, and where a hexahedron's quad face meets two
tetrahedra without a pyramid, the three faces are recognised as interior rather
than read as an inner double layer.

**Beams** have the diameter of their contact cylinder, which the R16 theory manual
(30.22) sets to "the square root of the area of the smallest rectangle that contains
the cross section": ``sqrt(TS x TT)`` for a rectangle, ``TS1`` for a tube, ``sqrt(A)``
where only an area is given (a resultant beam, a truss, a discrete beam's CA). A
section shape without one (``CST`` 2) leaves the beam's nodes unresolved, and they
are reported as above.

A **segment set** is a surface side: a segment on shells takes their thickness, one
that is a solid's face is that face -- thickness 0, wound outward whichever way the
set lists it -- and one on neither is reported as unresolved.

In a **single-surface** contact (``SINGLE_SURFACE``, ``AUTOMATIC_SINGLE_SURFACE``,
``AUTOMATIC_GENERAL``, ``ERODING_SINGLE_SURFACE``) the default shell thickness is
capped at 40% of the element's shortest edge (R16 ``*CONTROL_CONTACT``); ``SSTHK =
1``, ``SOFT = 2`` or a stated ``SAST`` turn the cap off.

**Edges.** ``*CONTACT_AUTOMATIC_GENERAL`` "checks the entire length of the beam for
penetration, not just the nodes" and the exterior shell edges likewise (all edges
with ``_INTERIOR``); ``*CONTACT_SINGLE_EDGE`` does only that, between edges facing
each other. Edges are cylinders -- a beam's contact radius, half a shell edge's
contact thickness -- tested against each other and against the surface; such a
finding is a :class:`~HBMToolbox.Tools.penetration.Penetration` with ``edge`` set,
counted as "edge(s)" in the summary.

**Edge intersections** are a finding of their own, in ``report.intersections``: an
edge of one surface that passes *through* another -- the ends strictly on opposite
sides, the crossing point inside the facet or on a border it shares with another
facet. The surfaces then cross, whatever the thicknesses, and no contact resolves
it (PRIMER's crossed edges). They are looked for in every contact checked; an edge
that only ends on a surface touches it and is left to the penetration check.

An intersection carries ``diagonal``: True where the edge is only a diagonal of the
triangulation of a quad (or of a solid's quad face) and a side of no element -- the
fan's own edge, kept as evidence of the crossing. ``report.crossed_edges`` are the
others (element sides and beams), and the summary counts those as "edge
intersection(s)" and the diagonal ones separately ("more via triangulation
diagonal(s)"). ``ok`` is unchanged: any crossing is a geometric intersection.

**Thickness offsets of non-automatic contacts.** The automatic and the
single-surface types always offset their shells by the contact thickness. A
non-automatic ``SURFACE_TO_SURFACE``, ``ONE_WAY_SURFACE_TO_SURFACE`` or
``NODES_TO_SURFACE`` does so only when told to: ``SHLTHK`` of ``*CONTROL_CONTACT``
("EQ.0: Thickness is not considered", the default; 1 or 2 turn it on), or the
contact's own ``THKOPT`` on optional card B (1 on, 2 off), which goes first. Without
offsets the mid-surfaces are the contact surfaces: two shells nearer than their
thicknesses do not penetrate, while crossed edges and nodes inside a solid are
still found. Such a contact is listed in ``report.limited`` either way, because
which way its segments face -- a node is in it from behind the segment's normal --
is not read.

Not handled yet: box sides, ``*PART_CONTACT`` OPTT, SOFT=2 segment thickness and its
edge treatment, Mortar contacts' own rules, and the segment orientation of
non-automatic contacts. A contact whose surface side cannot
be built is *not* checked: it is named in ``report.skipped`` and counted in the
summary, so a clean report is never mistaken for "everything was checked". Apart
from the tied contacts above, which are excluded deliberately, every contact is
either checked or named in ``skipped`` -- none is dropped in silence. It also needs
``scipy`` (for the spatial queries), which the quality check does not.

Those formulations are still *measured* -- thickness gaps and crossed edges are real
findings -- but their own rules are not applied, and a clean result for them does not
say the solver would see no penetration. Such a contact (a mortar contact, ``SOFT=2``,
a box on a side, a part with ``*PART_CONTACT`` ``OPTT``) is listed in
``report.limited`` (contact, ``contact_index``, reason), ``report.rules_complete`` is
False, and the summary says so. ``complete`` keeps its meaning -- every contact was
measured -- so a gate on ``ok and complete`` is unchanged; ask ``rules_complete`` as
well where the contact formulations matter.

On THUMS AM50 V7.1 every one of its 23 non-tied contacts is checked in about 14
seconds -- 6 for the penetrations, 8 for the edge intersections -- at a peak of
about 1.1 GB; it finds 116 edge intersections, 52 of them in the head contact.

Connections
-----------

:meth:`deck.validate() <HBMToolbox.DynaParser.model.deck.Deck.validate>` says
whether a contact, a tie or a rigid body *names* something the deck defines.
:class:`~HBMToolbox.Tools.connections.ConnectionAudit` says whether what it
names connects anything:

.. code-block:: python

   from HBMToolbox.Tools import ConnectionAudit

   report = ConnectionAudit(deck).run()
   print(report.summary())
   report.by_kind("loose_tie")   # or "empty_surface", "one_sided_weld", "doubly_constrained"

``empty_surface``
   A contact side that resolves and holds nothing -- a part set whose parts carry
   no elements. The sides named by what they include or leave out count too:
   SURFATYP 5 (every non-spot-weld part), 6 (all but an exempted part set) and 7 (a
   ``*SET_PART_TREE`` branch and its sub-branches); a branch that only partly
   resolves and comes out empty is listed in ``skipped``. A side that does not
   resolve at all is ``validate()``'s finding, not this one's.
``loose_tie``
   A tied contact (``*CONTACT_TIED_*``, ``*CONTACT_SPOTWELD*``) whose SURFA
   nodes lie farther from SURFB than LS-DYNA's tying distance, R16 ``*CONTACT``
   General Remark 4: ``max(0.6 x (node + segment thickness), 0.05 x min segment
   diagonal)``, or ``0.6 x (|SAST| + |SBST|)`` alone when those are negative.
   Such a node is simply not tied, with a warning in ``messag`` as the only
   trace. A reference segment on a solid face takes the manual's element volume
   over segment area; one on neither a shell nor a solid is not evaluated but
   listed in ``skipped``. The diagonals are the segment's own, so a skewed quad
   is measured by its shorter one, as the solver does.
``one_sided_weld``
   A ``*CONTACT_SPOTWELD`` weld element -- a beam's two ends, a hex weld's eight
   nodes -- whose nodes all tie to the same reference part. Every end is tied,
   and the weld still joins nothing: it should reach two sheets.
``doubly_constrained``
   A node held by two rigid bodies that are not merged: two
   ``*CONSTRAINED_NODAL_RIGID_BODY``, one and a ``*MAT_RIGID`` part, or
   ``*CONSTRAINED_EXTRA_NODES`` adding a node another body holds. LS-DYNA stops
   on it; a ``*CONSTRAINED_RIGID_BODIES`` merge makes the bodies one.

On THUMS AM50 V7.1 (1.7 million solids, 24 contacts) it runs in about half a
second and adds about 135 MB at its peak, most of it the shell-thickness index
the penetration check shares.

What the ties do hold together, the same tying distance read the other way
round, is :func:`~HBMToolbox.Tools.connections.tied_node_links`: ``(k, 2)`` node
ids, each SURFA node within the distance with every corner of the SURFB segment
it ties to. The ``..._TIEBREAK`` contacts count too (``tiebreak=False`` leaves
them out); they are tied until they fail. A selection that grows to the adjacent
elements can grow across these pairs as it does across shared nodes.

.. code-block:: python

   from HBMToolbox.Tools import tied_node_links

   pairs = tied_node_links(deck)      # [[tied node, segment corner], ...]

Materials
---------

``validate()`` says whether every curve a ``*MAT`` names exists.
:class:`~HBMToolbox.Tools.materials.MaterialAudit` says whether those curves, and
the card's own numbers, are ones LS-DYNA can use and a material can have:

.. code-block:: python

   from HBMToolbox.Tools import MaterialAudit

   report = MaterialAudit(deck, units="t-mm-s", max_rate=1000.0).run()
   print(report.summary())
   report.by_kind("rate_not_covered")   # or "non_monotonic", "implausible"

   # each material against the rates its own parts reached in a run
   from HBMToolbox.Tools import Binout, rates_from_run

   run = rates_from_run(Binout("binout*"), deck, units="t-mm-s")
   report = MaterialAudit(deck, units="t-mm-s", rates=run).run()

``non_monotonic``
   A curve reached from a material whose abscissa does not increase, or a table
   whose values do not -- taken as LS-DYNA reads them, ``SFA x (value + OFFA)``,
   so a negative scale factor reverses a curve. ``DATTYP`` 1 / 6 (general data)
   is exempt; no material reads it.
``rate_not_covered``
   Strain-rate data that ends below ``max_rate`` (1/s). Beyond its last rate
   LS-DYNA holds a table at its last curve, so the run carries on with the
   material's slowest-to-fastest data stretched over rates it never saw. Which
   axis is a rate comes from the unit catalog's ``CURVE_USES``, carried down any
   nest of tables; a negative first rate is read as ln(rate), as the manual has
   it. The low end is not reported: below the lowest rate the lowest curve is
   the quasi-static answer a table is written to give.

   One ``max_rate`` holds the brain to the rate of a rib, so it is the rough
   form. :func:`~HBMToolbox.Tools.materials.rates_from_run` measures the peak
   effective (von Mises) strain rate per part from a run's ``elout``, which
   carries strains and no rates -- the strains are differentiated over the
   output states, a shell at each outer surface -- and ``rates=`` then holds
   each material to the highest rate among its own parts. It needs strain
   output (``STRFLG = 1``) and covers the elements ``*DATABASE_HISTORY_*`` wrote
   out; a material none of whose parts are among them falls back to
   ``max_rate``, or is listed unchecked. A coarse output interval smooths the
   peak away, so the measured rate is a lower bound.
``implausible``
   A density outside 1..30 000 kg/m³, a stress (modulus, yield) above 2 TPa, a
   viscosity outside 1e-6..1e6 Pa s, a translational spring stiffness outside
   1e-3..1e10 N/m or damping constant outside 1e-4..1e8 N s/m, a belt's mass
   per length outside 1e-5..100 kg/m or a fabric's per area outside
   1e-3..100 kg/m², or an isotropic Poisson's ratio outside (-1, 0.5), once
   taken to SI through the deck's units. The bands are per dimension and wide:
   they catch the factor of a thousand a unit mistake puts in a number, not a
   material law, and every value in THUMS AM50 V4.1 and V7.1 sits inside them.
   Forces, moments, rotary stiffnesses, times and rates get none -- their real
   values span as far as a mistake would move them.

The unit system is ``units=``, or what a PRIMER ``*UNITS`` card says; without
either the values are listed as unchecked. So are fields whose dimension the
catalog does not establish, curves whose axes it does not classify (when rates
are asked about), and ``*DEFINE_TABLE_MATRIX`` data, which lives in a file.

The value check is a quick way to find out which units a deck is in. THUMS AM50
V7.1 audited as ``kg-mm-ms`` gives 1,450 implausible values -- densities a
thousand times too light, moduli a thousand times too stiff, belts a million
times too light per metre -- and as ``t-mm-s`` none; what is left there is ten rate tables whose fastest curve is at 10 to
74/s, against a crash run's thousand. It runs in about four seconds and a
couple of megabytes.

The command-line script
-----------------------

``scripts/checkMesh.py`` runs the quality check over a deck, and the penetration
check too with ``-P`` (opt-in, since it is the slower of the two and needs scipy):

.. code-block:: bash

   # element quality, default limits
   python scripts/checkMesh.py -i model.k

   # only the parts you morphed, with a stricter bar
   python scripts/checkMesh.py -i morphed.k -p 5,7 --maxAspect 5 --maxWarpage 10

   # also flag merely distorted (not yet inverted) hexes
   python scripts/checkMesh.py -i model.k --minJacobian 0.3

   # also check the initial contact penetrations (opt-in: slower, and needs scipy)
   python scripts/checkMesh.py -i model.k -P

Output::

    mesh quality: 3 shell(s), 2 solid(s) checked -- 3 issue(s):
            1  high aspect ratio (longest/shortest edge)
            1  inverted / negative-volume solid
            1  warped quad (out-of-plane twist, deg)
        shell element 3 (part 1): high aspect ratio (longest/shortest edge) = 1000
        solid element 12 (part 2): inverted / negative-volume solid = -1
        shell element 2 (part 1): warped quad (out-of-plane twist, deg) = 72.08

With ``-o`` it also writes the flagged elements out as ``*SET_SHELL`` /
``*SET_SOLID`` -- one set per issue kind, titled with it -- so they can be picked
straight out in the pre-processor instead of hunted down by id:

.. code-block:: bash

   python scripts/checkMesh.py -i model.k -o flagged.k

.. code-block:: text

   *KEYWORD
   *SET_SHELL_LIST_TITLE
   aspect_ratio (1 shells)
            1
            3
   *SET_SOLID_LIST_TITLE
   negative_volume (1 solids)
            2
           12
   *END
