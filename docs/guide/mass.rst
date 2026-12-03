Mass properties
===============

:class:`~HBMToolbox.Tools.mass.MassProperties` weighs a deck: the total mass,
centre of gravity and inertia tensor of the whole model and of each part. It is
the tool behind **mass-scaling a Human Body Model to a target percentile** -- you
need the number you are trying to hit, and the CoG and inertia you must *not*
disturb while hitting it.

.. code-block:: python

   from HBMToolbox.DynaParser import read
   from HBMToolbox.Tools import MassProperties

   report = MassProperties(read("model.k")).run()
   print(report.total.mass, report.total.cog)
   torso = report.parts[12]                 # per-part BodyMass

The result is a :class:`~HBMToolbox.Tools.mass.MassReport`: a
:attr:`~HBMToolbox.Tools.mass.MassReport.total`
:class:`~HBMToolbox.Tools.mass.BodyMass` for the model and a
:attr:`~HBMToolbox.Tools.mass.MassReport.parts` mapping from part id to its own.
The generated API is at :doc:`../api/tools`.

What contributes
----------------

Every measurement is vectorised over the element blocks. Each source below adds
its mass at the point given in the last column; that point is what the CoG and
inertia are built from.

.. list-table::
   :header-rows: 1
   :widths: 26 44 30

   * - Source
     - Mass contributed
     - Located at
   * - ``*ELEMENT_SOLID``
     - :math:`\rho \, V` -- density times element volume.
     - element centroid
   * - ``*ELEMENT_TSHELL``
     - :math:`\rho \, V` of the 8-node brick, like a solid. A ``_COMPOSITE``
       stack's plies are proportions of the thickness: :math:`\rho` is their
       weighted mean.
     - element centroid
   * - ``*ELEMENT_SEATBELT``
     - :math:`\mathrm{MPUL} \, L` -- the ``MPUL`` of the part's
       ``*MAT_SEATBELT`` times the distance N1-N2, a uniform rod.
     - element midpoint
   * - ``*ELEMENT_SHELL``
     - :math:`(\rho \, t + \mathrm{MAREA}) \, A` -- structural plus
       non-structural mass, over the area.
     - element centroid
   * - ``*ELEMENT_BEAM`` / truss
     - :math:`\rho \, A \, L + \mathrm{NSM} \, L` (or :math:`\rho \, V` for a
       discrete beam that gives ``VOL`` directly).
     - element midpoint
   * - ``*ELEMENT_MASS``
     - the lumped mass on the card.
     - the node
   * - ``*ELEMENT_MASS_NODE_SET``
     - the mass, shared **equally** over the set's nodes.
     - each set node
   * - ``*ELEMENT_MASS_PART`` / ``_SET``
     - ``ADDMASS`` added, or ``FINMASS`` as the part's target total.
     - spread over the part (see below)

The **density** :math:`\rho` is the ``RO`` of the part's material. The **shell
thickness** :math:`t` is the element's own ``*ELEMENT_SHELL_THICKNESS`` when it
has one, otherwise its ``*SECTION_SHELL`` nodal mean (scaled by ``THKSCL``). A
``*NODE_THICKNESS`` row (plain, ``_SET``, ``_GENERATE`` or ``_SET_GENERATE``) takes
precedence over both at its nodes: the element's thickness is the mean of its
corner values with the overridden ones replaced (not ``THKSCL``-scaled; a
triangle averages its three corners). A generate row whose ends have no
thickness of its own is left out and named in :attr:`MassReport.notes`. A
``*ELEMENT_SHELL_COMPOSITE`` shell has neither: its mass per unit area is the sum
of :math:`\rho_i t_i` over its plies, each with its own material's density (with a
``*NODE_THICKNESS`` the plies are scaled to fit the overridden thickness); the
**beam cross-section** :math:`A` is read from ``*SECTION_BEAM`` -- the ``A`` of a
resultant or truss beam, ``TS × TT`` of an integrated one, or ``VOL`` for the
discrete form. Volumes use the same divergence-theorem sum as the mesh checks
(:ref:`there <check-coverage>` for solids), so a tet or wedge stored as a
collapsed hex weighs correctly.

A belt element whose part has no ``MPUL``, a four-node (shell) belt, and a shell
whose material is ``*MAT_SEATBELT_2D`` (which has no ``RO``) are skipped, not
weighed as zero. So is every ``*ELEMENT_`` keyword the tool does not weigh
(``*ELEMENT_SPH``, ...), once per keyword block with the reason ``element kind not
weighed``, so a total is never quietly missing a kind of element. Springs and
dampers (``*ELEMENT_DISCRETE``), ``*ELEMENT_PLOTEL``, the seat-belt hardware
(accelerometer, sensor, retractor, pretensioner, slipring), pulleys and lancing
carry no mass and are not reported.

Integrated over each element
----------------------------

Each element contributes two things: its mass :math:`m_e` at its **true
centroid** :math:`\mathbf{c}_e`, and its **own second moment** about that
centroid,

.. math::

   \mathbf{C}_e \;=\; \int_e (\mathbf{x}-\mathbf{c}_e)\otimes(\mathbf{x}-\mathbf{c}_e)\,dm,

both integrated exactly over the element's straight-edged geometry at uniform
density:

* a **solid** as the tetrahedra spanned by a reference point and the two
  triangles of each face -- the divergence theorem, one tetrahedron at a time, so
  a collapsed tet or wedge integrates exactly like its proper form; a
  tetrahedron (``n4`` repeated to ``n8``) in closed form, which is what that sum
  comes to for it (the corners' mean, and :math:`\sum d\,d^T/20` over their
  offsets from it) -- most solids of a body model are tets, and this makes
  weighing THUMS AM50 three times faster;
* a **shell** as its two triangles, plus :math:`m\,t^2/12` along its normal for
  the structural mass spread through the thickness (``MAREA`` sits on the
  mid-surface and adds nothing there);
* a **beam** as a uniform rod, :math:`m\,L^2/12` along its axis (the section's
  own spin is second order in the section size and left out).

The centre of gravity is then the mass-weighted mean of the centroids,

.. math::

   \mathbf{R} \;=\; \frac{\sum_e m_e \, \mathbf{c}_e}{\sum_e m_e}

and it and the inertia are **exact however coarse the mesh** -- not the mean of
an element's nodes, which is the centroid only of a tet or a parallelepiped. This
is the continuum body; LS-DYNA itself lumps element mass onto the nodes, so its
own figures for a coarse mesh (a rigid body's inertia in ``d3hsp``) sit slightly
apart.

The inertia tensor
------------------

About any reference point, the elements give

.. math::

   \mathbf{I} \;=\; \sum_e \Big[ m_e \left(
       \lVert \mathbf{r}_e \rVert^2 \, \mathbf{I}_3
       - \mathbf{r}_e \otimes \mathbf{r}_e \right)
       + \operatorname{tr}(\mathbf{C}_e)\,\mathbf{I}_3 - \mathbf{C}_e \Big],
   \qquad \mathbf{r}_e = \mathbf{c}_e - \text{reference}

:attr:`~HBMToolbox.Tools.mass.BodyMass.inertia` is this tensor taken **about the
CoG**, in the global axes. Move it to any other point with the parallel-axis
theorem, which :meth:`~HBMToolbox.Tools.mass.BodyMass.inertia_about` applies for
you:

.. math::

   \mathbf{I}_{\mathbf{p}} \;=\; \mathbf{I}_{\text{cog}}
       + M \left( \lVert \mathbf{d} \rVert^2 \, \mathbf{I}_3
       - \mathbf{d} \otimes \mathbf{d} \right),
   \qquad \mathbf{d} = \mathbf{p} - \mathbf{R}

:attr:`~HBMToolbox.Tools.mass.BodyMass.principal_moments` diagonalises it -- the
three eigenvalues, ascending -- and
:attr:`~HBMToolbox.Tools.mass.BodyMass.principal_axes` gives the matching axes as
the columns of a rotation matrix.

.. code-block:: python

   b = report.total
   b.mass, b.cog                    # scalar, (3,)
   b.inertia                        # (3, 3) about the CoG
   b.inertia_about([0, 0, 0])       # ... about the global origin
   b.principal_moments              # the three principal values

Added mass on a part
--------------------

``*ELEMENT_MASS_PART`` (and its ``_SET`` form) does not sit at a node -- it adds
mass to a *part*. The tool distributes it **in proportion to the part's existing
mass**: it scales the part's already-accumulated moments so the added mass sits
exactly where the structural mass already is. The consequence is the physical one
of LS-DYNA's mass-weighted default -- the part's **CoG does not move** and its
inertia scales up with the mass. ``ADDMASS`` is added directly; ``FINMASS`` is
read as the target total, so the amount added is ``FINMASS`` minus the part's
structural mass.

Reading the report
------------------

.. code-block:: python

   report = MassProperties(deck).run()

   report.total                    # BodyMass for the whole model
   report.parts                    # {pid: BodyMass}
   report.ok                       # True if any mass was found
   report.complete                 # True if nothing went unweighed
   report.heaviest(5)              # the 5 heaviest parts, [(pid, BodyMass), ...]
   print(report.summary())

A :class:`~HBMToolbox.Tools.mass.BodyMass` prints itself as a one-line digest::

    mass=72.4  cog=(3.1, -0.2, 9.8)  principal I=[1.2e+05 4.3e+05 4.9e+05]

Pass ``parts=`` to weigh a selection instead of the whole model; the report's
``total`` then covers exactly those parts:

.. code-block:: python

   report = MassProperties(deck, parts=[10, 11, 12]).run()

What could not be weighed
-------------------------

Mass properties follow the same coverage contract as the mesh checks
(:ref:`ok and complete <check-coverage>` answer different questions). Anything the
tool cannot weigh -- an element whose nodes the deck does not define, a part with
no density, a beam whose section area it cannot resolve -- is recorded in
``report.skipped`` (a :class:`~HBMToolbox.Tools.report.Skip` of *what* and *why*)
rather than dropped, and ``report.complete`` is then ``False``. A total is
therefore never quietly missing mass it was pointed at::

    report.summary()
    # mass properties: 42 part(s), total mass=72.4  cog=(...)  principal I=[...]
    #   (3 skipped: no density)

``*ELEMENT_MASS_NODE_SET`` is the one place where a skip means the **total itself
is short**, rather than an element having been left out of it. The card's lumped
mass is shared over every node the set *names*, but it can only be placed on the
nodes the deck actually defines -- so a set of three nodes carrying 6.0 with one
node undefined puts 4.0 into the model and the remaining 2.0 nowhere. The
arithmetic is deliberately left that way: a deck with an undefined node in a mass
set is in error, and redistributing the missing share over the survivors would
answer a question nobody asked. What the report will not do is call that total
complete, so the shortfall is recorded per set -- the set being what the deck got
wrong -- including the case where *every* node of the set is undefined::

    # (1 skipped: *ELEMENT_MASS_NODE_SET set 900 -- 1 of 3 nodes undefined;
    #  their share of the mass is not in the total)

``*ELEMENT_INERTIA`` (and ``_OFFSET``) adds a tensor, and optionally a mass, at a
node -- to what the mesh contributes, not in place of it. It belongs to no part,
so it appears as :attr:`~HBMToolbox.Tools.mass.MassReport.discrete` and in the
total, but in no part's figures, and a run restricted to ``parts`` leaves it out.
With ``CSID`` set the card holds principal moments along that system's axes
(``IXY`` / ``IXZ`` / ``IYZ`` ignored, as LS-DYNA does); a system this cannot
resolve (a ``_VECTOR`` one, or ``_NODES`` with ``DIR`` other than X) is reported
as skipped. The ``_OFFSET`` card is read as a global offset from the node.
