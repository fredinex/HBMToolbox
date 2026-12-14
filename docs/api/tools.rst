Tools
=====

Post-processing and mesh-manipulation utilities. See :doc:`../guide/tools` for
what each one is for; the injury criteria have their own page, :doc:`injury`.

Result files
------------

.. automodule:: HBMToolbox.Tools.binout
   :members: Binout, expand_family

.. automodule:: HBMToolbox.Tools.d3plot
   :members: D3plot, D3plotHeader, D3plotError

.. automodule:: HBMToolbox.Tools.d3plot_history
   :members: History, node_history, element_history, distance_history,
             NODE_QUANTITIES, COMPONENTS

.. automodule:: HBMToolbox.Tools.fields
   :members: ElementField, element_field, change_field, d3plot_field,
             d3plot_peak_field, d3plot_run_distance, d3plot_layout, d3plot_quantities, D3PLOT_QUANTITIES,
             LAYERS

.. automodule:: HBMToolbox.Tools.d3plot_states
   :members: StateCache, FieldCache, FieldFrame, ReferenceFrame

What a deck holds
-----------------

.. automodule:: HBMToolbox.Tools.summary
   :members: summarize, DeckSummary, PartRow

The library, described for a language model
-------------------------------------------

.. automodule:: HBMToolbox.Tools.reference
   :members: api_reference, api_help, resolve, referenced_names, Entry, Topic

Running scripts against a working copy
--------------------------------------

.. automodule:: HBMToolbox.Tools.runner
   :members: Workspace, RunResult, default_root

Undo and redo
-------------

.. automodule:: HBMToolbox.Tools.history
   :members: DeckHistory, HistoryStep

The verdict on a change
-----------------------

.. automodule:: HBMToolbox.Tools.change
   :members: ChangeCheck, ChangeReport, Group, PartChange, AuditOutcome

What depends on parts
---------------------

.. automodule:: HBMToolbox.Tools.references
   :members: part_references, PartReferences

What a check did not look at
----------------------------

.. automodule:: HBMToolbox.Tools.report
   :members: CheckReport, Skip

.. automodule:: HBMToolbox.Tools.sensors
   :members:

Mesh quality and penetration
----------------------------

.. automodule:: HBMToolbox.Tools.quality
   :members: MeshQuality, QualityReport, QualityIssue

.. automodule:: HBMToolbox.Tools.penetration
   :members: PenetrationChecker, PenetrationReport, Penetration

Hexahedral meshes from dimensions
---------------------------------

.. automodule:: HBMToolbox.Tools.blockmesh
   :members:

Hexahedral meshes of free-form bodies
-------------------------------------

.. automodule:: HBMToolbox.Tools.gridmesh
   :members: compute_body, compute_fill, fill_hull, GridMesh, GridReport, GridMeshError

A part meshed anew
------------------

.. automodule:: HBMToolbox.Tools.repart
   :members: compute_remesh, remesh_part, PartRemesh, RemeshReport, RemeshError

Tetrahedral mesher
------------------

.. automodule:: HBMToolbox.Tools.tetmesh

.. automodule:: HBMToolbox.Tools.tetmesh.fill
   :members: compute_fill, compute_body, fill_hull, TetFill, FillError

.. automodule:: HBMToolbox.Tools.tetmesh.remesh
   :members: remesh_surface, SurfaceMesh

.. automodule:: HBMToolbox.Tools.tetmesh.hull
   :members: read_hull, diagnose, prepare, Hull, HullReport, Finding, PreparedHull, HullError

.. automodule:: HBMToolbox.Tools.tetmesh.verify
   :members: verify_tets, overlapping_tets, TetReport, CheckResult

Solver health
-------------

.. automodule:: HBMToolbox.Tools.health
   :members: SolverHealth, HealthReport, HealthIssue, HealthLimits

Mass properties
---------------

.. automodule:: HBMToolbox.Tools.mass
   :members: MassProperties, MassReport, BodyMass

Mesh smoothing
--------------

.. automodule:: HBMToolbox.Tools.smoother
   :members: MeshSmoother, SOLID_FEATURE_ANGLE, passband_for, taubin_mu, check_stable

.. automodule:: HBMToolbox.Tools.smoothing
   :members: smooth_surface, calibrate_smoothing, SmoothingReport, SmoothingFit,
             SurfaceState

Surface normals
---------------

.. automodule:: HBMToolbox.Tools.normals
   :members: surface_normals, SurfaceNormals

Mesh morphing
-------------

.. automodule:: HBMToolbox.Tools.kriging
   :members: KrigingInterpolator, KrigingControlPoints, KrigingField,
             edge_graph_path, EdgeGraphPath, geodesic_distance, part_triangles

Morphing to a target
--------------------

.. automodule:: HBMToolbox.Tools.morph
   :members: morph_to_target, TargetMorph, KrigingStep

Clearance
---------

.. automodule:: HBMToolbox.Tools.clearance
   :members: ClearanceProjector, ClearanceReport

Rigid-body solver
-----------------

.. automodule:: HBMToolbox.Tools.rigidbody.mechanism
   :members: Mechanism, Joint, Posture, Note, FREE_ANGLE, ROOT

.. automodule:: HBMToolbox.Tools.rigidbody.solver
   :members: RigidBodySolver, SolveResult, kabsch, DEFAULT_DAMPING, DEFAULT_TR_SOLVER, LIMIT_TOL

.. automodule:: HBMToolbox.Tools.rigidbody.apply
   :members: transform_by_owner

Positioning
-----------

.. automodule:: HBMToolbox.Tools.positioning.tree
   :members: AssemblyTree, Link

.. automodule:: HBMToolbox.Tools.positioning.kinematics
   :members: Kinematics, Joint, Posture, PIN, HINGE, LINE, FREE_ANGLE

.. automodule:: HBMToolbox.Tools.positioning.solve
   :members: TreePositioner, PositioningReport, Target

.. automodule:: HBMToolbox.Tools.positioning.apply
   :members: move, move_rigid, blend_unowned, spread_sample, assembly_centroid

Node equivalencing
------------------

.. automodule:: HBMToolbox.Tools.equivalence
   :members: NodeEquivalencer, EquivalenceReport

Node projection
---------------

.. automodule:: HBMToolbox.Tools.projection
   :members: Node2ShellProjector, stderr_progress

Shell thickness
---------------

.. automodule:: HBMToolbox.Tools.thickness
   :members: ShellThickness, scale_shell_thickness, ThicknessScaling, section_thickness

Surfaces
--------

.. automodule:: HBMToolbox.Tools.surface
   :members: SurfaceMesh, PartInfo, export_surface, write_stl, write_obj,
             write_key

.. automodule:: HBMToolbox.Tools.strain_field
   :members: nodal_max_principal_strain

Export
------

.. automodule:: HBMToolbox.Tools.usd
   :members: export_usd

.. automodule:: HBMToolbox.Tools.blender
   :members: export_blender

Unit systems
------------

.. automodule:: HBMToolbox.Tools.units
   :members:

.. automodule:: HBMToolbox.Tools.units.dimension
   :members: Dimension, UnitSystem, system, system_names, SYSTEMS

.. automodule:: HBMToolbox.Tools.units.catalog
   :members: CurveUse, FIELD_DIMENSIONS, CURVE_USES, REVIEW, FROM_USE,
             keyword_fields, dimensional_fields, dimension_of, curve_use_of

.. automodule:: HBMToolbox.Tools.units.convert
   :members: convert_deck, UnitConverter, UnitConversionReport

Boundary and initial conditions
-------------------------------

.. automodule:: HBMToolbox.Tools.boundary
   :members:

Constraints
-----------

.. automodule:: HBMToolbox.Tools.constraints
   :members:

Colours and coordinate systems
------------------------------

.. automodule:: HBMToolbox.Tools.primer_color
   :members: PrimerColor, primer_color_to_rgb, rgb_to_primer_color

.. automodule:: HBMToolbox.Tools.coordinate_system
   :members: CoordinateSystem
