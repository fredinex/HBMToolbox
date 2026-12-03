"""HBMToolbox.Tools.positioning -- re-pose a model by articulating its PRIMER tree.

The tree file of a dummy or HBM already says what the model's rigid bodies are and
how they are hinged (:mod:`HBMToolbox.DynaParser.keywords.primer`). This package
turns that into a kinematic model and moves the mesh with it. The rigid-body
mathematics -- the joints, the parameter vector, the solve -- is the deck-free
:mod:`HBMToolbox.Tools.rigidbody`; this package is its PRIMER application:

:class:`~HBMToolbox.Tools.positioning.tree.AssemblyTree`
    The topology -- parents, children, roots, a forward-kinematics order -- and
    which nodes each assembly carries.

:class:`~HBMToolbox.Tools.positioning.kinematics.Kinematics`
    A :class:`~HBMToolbox.Tools.rigidbody.mechanism.Mechanism` read from the tree:
    the hinges as one parameter vector (an angle per free degree of freedom, plus
    six for the whole dummy), and the :class:`~HBMToolbox.Tools.positioning.kinematics.Posture`
    a given vector puts the assemblies in.

:class:`~HBMToolbox.Tools.positioning.solve.TreePositioner`
    The front door: reference nodes plus target coordinates in (resolved to points
    and owners, then solved by
    :class:`~HBMToolbox.Tools.rigidbody.solver.RigidBodySolver`), a solved posture
    and a moved mesh out, with a
    :class:`~HBMToolbox.Tools.positioning.solve.PositioningReport` saying how close
    it got and what it did not move.

:func:`~HBMToolbox.Tools.positioning.apply.move_rigid`
    Applies a posture to the mesh.

:func:`~HBMToolbox.Tools.positioning.anatomy.discover`
    Reads the muscle-tendon-bone structure of a model with separately modelled
    muscles (an :class:`~HBMToolbox.Tools.positioning.anatomy.AnatomySpec` names the
    parts) and reports it; nothing is moved.

:func:`~HBMToolbox.Tools.positioning.bones.pose_bones`
    Step 2 of the soft-tissue method: moves only the bones of an anatomy by the
    angles of a pose (``attach_tree`` adds a separate tree file first); a follower
    assembly (the patella) is solved to keep a tendon's length.


:func:`~HBMToolbox.Tools.positioning.soft_tissue.map_soft_tissue`
    Steps 3 and 4: carries ligaments, tendons and muscle units from the posed bones
    along a bent centreline, tendon length and muscle volume kept.

Still to come: the kriging blend for the nodes no assembly carries.
"""

from __future__ import annotations

from .anatomy import (
    Anatomy,
    AnatomySpec,
    Attachment,
    MuscleUnit,
    PartSelector,
    discover,
)
from .apply import (
    UnownedBlend,
    apply_posture,
    assembly_centroid,
    blend_unowned,
    move,
    move_rigid,
    owned_coordinates,
    spread_sample,
    transform_by_owner,
)
from .bones import (
    AssemblyAngles,
    BonePose,
    FollowerResult,
    attach_tree,
    bone_transform,
    parse_pose,
    pose_bones,
)
from .kinematics import FREE_ANGLE, Joint, Kinematics, Posture
from .soft_tissue import ItemResult, JointCrossing, SoftTissueMap, map_soft_tissue
from .solve import PositioningReport, Target, TreePositioner
from .tree import AssemblyTree, Link

__all__ = ["PartSelector", "AnatomySpec", "Anatomy", "MuscleUnit", "Attachment",
           "discover", "AssemblyTree", "Link", "Joint", "Kinematics", "Posture",
           "TreePositioner", "PositioningReport", "Target",
           "FREE_ANGLE", "move", "move_rigid", "blend_unowned", "spread_sample",
           "assembly_centroid", "owned_coordinates", "apply_posture",
           "transform_by_owner", "UnownedBlend", "attach_tree", "parse_pose",
           "pose_bones", "bone_transform", "BonePose", "AssemblyAngles", "FollowerResult",
           "map_soft_tissue", "SoftTissueMap", "ItemResult", "JointCrossing"]
