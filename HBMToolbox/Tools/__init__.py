"""HBMToolbox.Tools -- post-processing and model utilities.

Provides :class:`Binout` for reading LS-DYNA ``binout`` output files,
:class:`Node2ShellProjector` for projecting node-set nodes onto a shell-part
surface, :class:`KrigingInterpolator` for dual-kriging mesh morphing driven by
control-point motion (:func:`morph_to_target` for the whole workflow: deform
a model to a target deck, kriging chosen parts), :class:`ClearanceProjector`
for pushing a morphed region back out of named obstacle parts afterwards (a
kriging field is smooth but knows nothing of the bone in its way),
:class:`MeshSmoother` for Taubin surface smoothing of shell and solid parts
(:func:`smooth_surface` / :func:`calibrate_smoothing` for spikes, distorted
elements and finding the settings),
:class:`MeshQuality` for element quality /
negative-volume checks, :class:`ConnectionAudit` for contacts, ties and rigid
bodies that connect nothing (an empty surface, a tie too far to bite, a node
held by two rigid bodies), :class:`MaterialAudit` for material curves that fold
back or stop short of the run's strain rates and card values a unit mistake put
out of range, :class:`CardCountCheck` for definitions whose
value-derived card count :mod:`~HBMToolbox.DynaParser` doubted while reading,
:class:`SensorCheck` for the ``*SENSOR_*`` network (:func:`read_sensor_network` reads it),
:class:`SolverHealth` for reading a finished run's
``glstat`` / ``matsum`` and saying whether it looks sound, and
:class:`PrimerColor` for converting Oasys PRIMER ``$PR_PART_COL`` part-colour
codes to/from RGB,
:func:`~HBMToolbox.Tools.closest_point.project_onto_surface` for dropping a
point onto a triangulated surface (perpendicular, offset, on the side it
started on),
:func:`~HBMToolbox.Tools.units.convert_deck` for converting a whole model
between unit systems (``kg-mm-ms`` <-> ``t-mm-s``), and
:func:`~HBMToolbox.Tools.reference.api_reference` /
:func:`~HBMToolbox.Tools.reference.api_help` for describing this library to
a language model that writes scripts against it, and :class:`Workspace` for
running such scripts -- or any others -- against a versioned working copy of a
deck, with a timeout, a memory cap and a log (and :class:`Sandbox` to run
them without network, seeing little of the machine), and :class:`ChangeCheck` for the
verdict on a change: what changed, grouped per keyword and per part, and
whether the audits it calls for found anything new. Brain-injury criteria live
in their own package, :mod:`HBMToolbox.InjuryExtractor`.
"""

from __future__ import annotations

from .._version import __version__  # the one library version (repo-root VERSION)
from .binout import Binout, expand_family
from .blender import export_blender
from .cardcount import CardCountCheck, CardCountDoubt, CardCountReport
from .change import AuditOutcome, ChangeCheck, ChangeReport, Group, PartChange
from .clearance import ClearanceProjector, ClearanceReport
from .closest_point import nearest_on_surface, project_onto_surface, triangle_normals
from .connections import ConnectionAudit, ConnectionIssue, ConnectionReport, tied_node_links
from .coordinate_system import CoordinateSystem
from .d3plot import D3plot, D3plotError, D3plotHeader, D3plotRestarted
from .d3plot_history import (
    History,
    distance_history,
    element_history,
    node_history,
)
from .d3plot_states import FieldCache, FieldFrame, ReferenceFrame, StateCache
from .equivalence import EquivalenceReport, NodeEquivalencer
from .fields import (
    D3PLOT_QUANTITIES,
    ElementField,
    change_field,
    d3plot_field,
    d3plot_layout,
    d3plot_peak_field,
    d3plot_quantities,
    d3plot_run_distance,
    element_field,
)
from .health import (
    PART_CURVES,
    HealthIssue,
    HealthLimits,
    HealthReport,
    PartCurves,
    SolverHealth,
)
from .history import DeckHistory, HistoryStep
from .kriging import (
    EdgeGraphPath,
    KrigingControlPoints,
    KrigingField,
    KrigingInterpolator,
    edge_graph_components,
    edge_graph_path,
    geodesic_distance,
    part_triangles,
)
from .mass import BodyMass, MassProperties, MassReport
from .material_edit import MaterialChange, MaterialEdit, set_material_value
from .materials import MaterialAudit, MaterialIssue, MaterialReport, RunRates, rates_from_run
from .measure import Measurement, measure, measure_nodes
from .memory_workspace import MemoryWorkspace
from .morph import ContactChange, KrigingStep, TargetMorph, morph_to_target
from .normals import SurfaceNormals, surface_normals
from .orientation import (
    OrientReport,
    OrientSelection,
    Transition,
    compose,
    coordinate_system,
    coordinate_systems,
    fraction_of_motion,
    offset_along_normals,
    orient,
    rotation,
    rotation_about,
    scaling,
    selection_nodes,
    transition_zone,
    translation,
)
from .partdetails import PartDetails, combined_rows, part_details
from .penetration import Penetration, PenetrationChecker, PenetrationReport
from .positioning import (
    AnatomySpec,
    AssemblyTree,
    Kinematics,
    PositioningReport,
    Posture,
    TreePositioner,
    attach_tree,
    discover,
    map_soft_tissue,
    pose_bones,
)
from .primer_color import (
    PrimerColor,
    colour_parts,
    parse_colour,
    primer_color_to_rgb,
    primer_transparency,
    rgb_to_primer_color,
    with_primer_transparency,
)
from .projection import Node2ShellProjector, stderr_progress
from .quality import MeshQuality, QualityIssue, QualityReport
from .references import PartReferences, part_references
from .report import CheckReport, Skip
from .rigidbody import Mechanism, RigidBodySolver, SolveResult
from .runner import RunResult, Workspace
from .sandbox import Sandbox, SandboxError
from .sensors import SensorCheck, SensorNetwork, SensorReport, read_sensor_network
from .smoother import MeshSmoother
from .smoothing import (
    SmoothingFit,
    SmoothingReport,
    SurfaceState,
    calibrate_smoothing,
    smooth_surface,
)
from .strain_field import nodal_max_principal_strain
from .summary import DeckSummary, PartRow, summarize
from .surface import PartInfo, SurfaceMesh, export_surface, write_key, write_obj, write_stl
from .thickness import ShellThickness, ThicknessScaling, scale_shell_thickness, section_thickness
from .units import UnitConversionReport, UnitConverter, UnitSystem, convert_deck
from .usd import export_usd

__all__ = ["__version__", "Binout", "expand_family", "api_reference", "api_help",
           "Workspace", "MemoryWorkspace", "RunResult", "Sandbox", "SandboxError",
           "part_references", "PartReferences",
           "ChangeCheck", "ChangeReport", "AuditOutcome", "Group", "PartChange",
           "Node2ShellProjector", "KrigingInterpolator", "KrigingControlPoints",
           "stderr_progress", "MeshSmoother",
           "smooth_surface", "calibrate_smoothing", "SmoothingReport", "SmoothingFit",
           "SurfaceState",
           "PrimerColor", "primer_color_to_rgb", "rgb_to_primer_color", "colour_parts",
           "primer_transparency", "with_primer_transparency",
           "parse_colour",
           "edge_graph_path", "edge_graph_components", "EdgeGraphPath",
           "KrigingField", "geodesic_distance", "part_triangles",
           "ClearanceProjector", "ClearanceReport",
           "morph_to_target", "TargetMorph", "KrigingStep", "ContactChange",
           "nearest_on_surface", "project_onto_surface", "triangle_normals",
           "MassProperties", "MassReport", "BodyMass", "StateCache", "ReferenceFrame",
           "Measurement", "measure", "measure_nodes",
           "NodeEquivalencer", "EquivalenceReport",
           "MeshQuality", "QualityReport", "QualityIssue", "CheckReport", "Skip",
           "CardCountCheck", "CardCountReport", "CardCountDoubt",
           "SensorCheck", "SensorReport", "SensorNetwork", "read_sensor_network",
           "SolverHealth", "HealthReport", "HealthIssue", "HealthLimits",
           "PartCurves", "PART_CURVES",
           "ShellThickness", "ThicknessScaling", "scale_shell_thickness", "section_thickness",
           "ElementField", "element_field", "change_field",
           "D3PLOT_QUANTITIES", "d3plot_field", "d3plot_peak_field", "d3plot_run_distance",
           "History", "node_history", "element_history", "distance_history",
           "d3plot_layout", "d3plot_quantities", "FieldCache", "FieldFrame",
           "PenetrationChecker", "PenetrationReport", "Penetration",
           "ConnectionAudit", "ConnectionReport", "ConnectionIssue", "tied_node_links",
           "MaterialAudit", "MaterialReport", "MaterialIssue", "RunRates",
           "rates_from_run",
           "set_material_value", "MaterialEdit", "MaterialChange",
           "DeckHistory", "HistoryStep",
           "D3plot", "D3plotHeader", "D3plotError", "D3plotRestarted",
           "TreePositioner", "AnatomySpec", "discover", "attach_tree", "pose_bones",
           "map_soft_tissue",
           "PositioningReport", "AssemblyTree",
           "Kinematics",
           "Posture", "Mechanism", "RigidBodySolver", "SolveResult",
           "SurfaceMesh", "PartInfo", "export_surface", "write_stl", "write_obj",
           "write_key", "export_blender", "export_usd", "nodal_max_principal_strain",
           "CoordinateSystem", "coordinate_system", "coordinate_systems",
           "orient", "translation", "rotation", "rotation_about", "scaling", "compose",
           "selection_nodes", "offset_along_normals", "surface_normals", "SurfaceNormals",
           "OrientSelection", "OrientReport", "Transition", "transition_zone",
           "fraction_of_motion",
           "summarize", "DeckSummary", "PartRow", "part_details", "PartDetails", "combined_rows",
           "convert_deck", "UnitConverter", "UnitConversionReport", "UnitSystem"]


def __getattr__(name):
    if name in ("blockmesh", "gridmesh", "tetmesh", "boundary", "repart"):       # when first used
        import importlib

        return importlib.import_module(f".{name}", __name__)
    # api_reference / api_help load on first use rather than with the package:
    # ``python -m HBMToolbox.Tools.reference`` would otherwise run a module the
    # package had already imported, and runpy warns about exactly that.
    if name in ("api_reference", "api_help"):
        from . import reference

        return getattr(reference, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
