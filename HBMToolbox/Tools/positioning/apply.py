"""Moving the mesh into a solved posture.

Two passes, and they answer different halves of the model:

:func:`move_rigid`
    every node an assembly carries goes exactly where that assembly's transform
    puts it. This is the articulation itself, and it is exact.

:func:`blend_unowned`
    everything else -- soft tissue spanning a joint, parts in no assembly at all --
    follows by dual kriging (:mod:`HBMToolbox.Tools.kriging`), driven by the rigid
    motion of the assemblies around it. Without it a rigid pass tears the mesh open
    at every hinge: the flesh on the femur side of the hip moves and the flesh on
    the pelvis side does not.

:func:`move` does both, in the one order that works -- the field has to be built
from where the assemblies *were*, so their rest coordinates are read before
anything moves.

Nothing here decides *where* the assemblies go: it takes a
:class:`~HBMToolbox.Tools.positioning.kinematics.Posture` and applies it.
"""

from __future__ import annotations

import numpy as np

from ..._arrays import sorted_unique
from ..rigidbody.apply import transform_by_owner


def assembly_centroid(deck, node_ids) -> np.ndarray:
    """The notional centroid of an assembly: the centre of its bounding box.

    PRIMER assigns each assembly a "notional centroid ... the average coordinate of
    the bounding box round an assembly" and remembers it, so a saved position keeps
    working when the mesh changes (Primer23UsersManual, 20.4.4). It is the origin a
    ``*POSITION`` card records, not a centre of gravity -- no mass is involved.

    Returns a ``(3,)`` array; the origin when the assembly carries no node.
    """
    ids = np.asarray(node_ids, dtype=np.int64).ravel()
    if not len(ids):
        return np.zeros(3)
    xyz, found = deck.geometry.coordinates_of(ids, missing="mask")
    if not found.any():
        return np.zeros(3)
    xyz = xyz[found]
    return (xyz.min(axis=0) + xyz.max(axis=0)) / 2.0


def owned_coordinates(deck, tree, labels=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(node ids, owning assembly, coordinates)`` of what the assemblies carry.

    One read of the deck's node table for the whole model, rather than one per
    assembly: :meth:`~HBMToolbox.DynaParser.model.geometry.Geometry.coordinates_of`
    rebuilds and sorts that table on every call. Nodes the deck does not define are
    dropped, so the three arrays are aligned; the drop is counted in
    :meth:`~HBMToolbox.Tools.positioning.tree.AssemblyTree.skips` (and named by
    :meth:`~HBMToolbox.Tools.positioning.tree.AssemblyTree.undefined_nodes`).
    """
    ids, owners = tree.ownership()
    if labels is not None:
        keep = np.isin(owners, np.array([int(v) for v in labels], dtype=np.int64))
        ids, owners = ids[keep], owners[keep]
    if not len(ids):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty((0, 3))
    xyz, found = deck.geometry.coordinates_of(ids, missing="mask")
    return ids[found], owners[found], xyz[found]


def apply_posture(deck, posture, ids, owners, xyz) -> int:
    """Move coordinates you already hold into ``posture``, and write them back.

    The inner half of :func:`move_rigid`, public because holding the rest
    coordinates and re-applying a posture to them is a thing of its own: it is how
    a posture is *tried* rather than committed. A caller that snapshots
    :func:`owned_coordinates` once can then show any number of postures at the
    cost of one write each, and put the model back by writing the snapshot.

    ``xyz`` is what the posture is applied *to*, so passing the rest coordinates
    each time makes every call absolute rather than one more step from wherever
    the last one left the mesh.

    A caller showing one joint at a time can pass a *slice* of the three arrays --
    the nodes of the bodies that joint moves -- and leave the rest of the model
    where its own last write put it. On a whole-body model that is the difference
    between a hinge that follows the pointer and one that limps after it.
    """
    if not len(ids):
        return 0
    return deck.geometry.overlay(ids, transform_by_owner(posture, owners, xyz))


def move_rigid(deck, tree, posture, *, labels=None) -> int:
    """Move each assembly's nodes by its transform. Returns how many nodes moved.

    One vectorised pass: the moved coordinates of every assembly are stacked and
    written back with a single
    :meth:`~HBMToolbox.DynaParser.model.geometry.Geometry.overlay`, so the cost does
    not grow with the number of assemblies.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to move, in place.
    tree : ~HBMToolbox.Tools.positioning.tree.AssemblyTree
        Which nodes each assembly carries.
    posture : ~HBMToolbox.Tools.positioning.kinematics.Posture
        Where each assembly goes.
    labels : sequence of int, optional
        Restrict the move to these assemblies (default: all of them).
    """
    return apply_posture(deck, posture, *owned_coordinates(deck, tree, labels))


def spread_sample(xyz, count: int) -> np.ndarray:
    """Indices of about ``count`` points of ``xyz``, spread over its bounding box.

    A dual-kriging solve is dense and cubic in the control count, so an assembly's
    hundred thousand nodes cannot all drive the field -- and they need not: they all
    say the same thing (this body moved rigidly). This picks a spatially even subset
    by bucketing the points into a coarse grid of roughly ``count`` cells and keeping
    the first point of each occupied cell, which is O(n), deterministic, and does not
    care how the nodes are numbered.
    """
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if count <= 0:
        # Returning everything here would be the opposite of what was asked, and
        # the worst thing this could do: every node of every assembly as a control
        # point is a dense solve nothing survives.
        raise ValueError(f"sample must be at least 1 point, got {count}")
    if len(xyz) <= count:
        return np.arange(len(xyz))
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    extent = np.where(high > low, high - low, 1.0)
    per_axis = max(int(np.ceil(count ** (1.0 / 3.0))), 1)
    cell = np.floor((xyz - low) / extent * per_axis).astype(np.int64)
    cell = np.clip(cell, 0, per_axis - 1)
    key = (cell[:, 0] * per_axis + cell[:, 1]) * per_axis + cell[:, 2]
    _, first = np.unique(key, return_index=True)
    if len(first) > count:                                 # a solid body fills its grid
        first = first[np.linspace(0, len(first) - 1, count).astype(np.int64)]
    return np.sort(first)


class UnownedBlend:
    """The field that carries what no assembly owns, kept across postures.

    :func:`blend_unowned` in a form that can be asked more than once. What the
    blend costs is the dense dual-kriging system over its control points -- and
    the control points are *where the assemblies' sampled nodes are*, which is
    the same set for every posture of the same tree. Only where they go changes,
    and that is the system's right-hand side.

    Held, a second posture is a back-substitution rather than a factorisation:
    measured on a 240 000-node tree of twenty assemblies, 1.3 s for the first
    blend and 0.7 s for each one after it, nearly all of what is left being the
    evaluation at the unowned nodes themselves. An interactive drag blends once
    per release over the same bodies every time, which is what this is for.

    Parameters
    ----------
    deck, tree
        As :func:`move_rigid`. The unowned nodes and the control sample are read
        once, here, so the deck must be in the configuration the postures handed
        to :meth:`carry` are measured from.
    rest : dict of int -> ndarray, optional
        The assemblies' node coordinates in that configuration, as
        ``{label: (M, 3)}``. Without it they are read from the deck, which is only
        right while nothing has moved yet.
    sample : int, optional
        Control points per assembly (default 200); the solve is dense, so this
        times the assembly count is what it costs.
    decimate : float, optional
        Thin the control set to this tolerance, in model length units (0, the
        default, keeps it). It re-chooses the points per posture, so it also
        gives up the factorisation this class is for.
    distance : {'euclidean', 'edge_graph'}, optional
        The distance the kriging kernel measures with (default ``euclidean``,
        the straight line). ``edge_graph`` measures *through the mesh* instead --
        the shortest path over the element edges -- so the field follows the
        material rather than the air: two surfaces a hair apart across a gap but
        far apart around the flesh stop dragging each other. It is much slower,
        and how much is set by the control count: the metric solves one Dijkstra
        over the whole model's edge graph per control point. See
        :meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.setDistance`.

        How much it buys depends entirely on whether the model's mesh is
        *connected*, and a body model's usually is not in the places that matter --
        flesh is tied to bone rather than sharing its nodes. A pair the graph
        cannot connect is measured by the straight line, so the setting degrades to
        the default rather than failing; :func:`~HBMToolbox.Tools.edge_graph_components`
        says beforehand what the model is made of, and ``verbose`` reports the share
        of pairs that ended up crossing a gap afterwards. A large share means the
        sweeps were paid for nothing.
    distance_parts : sequence of int, optional
        The parts whose elements make that graph; ``None`` (the default) uses
        every part of the model, which is what keeps the assemblies and the
        unowned mesh between them in one connected graph.
    verbose : bool, optional
        Let the interpolator report each step.
    carry : sequence of int, optional
        The node ids the field is applied to. ``None`` (default) carries every node
        no assembly owns -- which is the whole rest of the model, the seat and the
        barrier included, and a kriging field does not fade with distance: ``K(r)=r``
        *grows*, so an untouched part far from the model moves further than the
        flesh at the joint the drag turned. Naming the nodes is how a caller keeps
        the blend to the soft tissue that belongs to the body. Nodes an assembly
        owns are dropped from the set: they are already moved rigidly, and a node
        must be moved exactly once.
    driven_by : sequence of int, optional
        The assembly labels whose motion drives the field. ``None`` (default) uses
        every assembly of the tree. Restricting it is what makes a blend *local* in
        the strong sense: a field driven only by the femur and the tibia is exactly
        zero when neither of them moves, so turning a shoulder cannot disturb the
        flesh at the knee at all -- not merely a little.
    """

    def __init__(self, deck, tree, *, rest=None, sample: int = 200,
                 decimate: float = 0.0, distance: str = "euclidean",
                 distance_parts=None, verbose: bool = False,
                 carry=None, driven_by=None) -> None:
        from ..kriging import KrigingInterpolator

        self.deck = deck
        self.tree = tree
        if carry is None:
            self.unowned = tree.unowned_nodes()
        else:
            wanted = sorted_unique(np.asarray(carry, dtype=np.int64).ravel())
            self.unowned = np.setdiff1d(wanted, tree.owned_nodes(), assume_unique=False)
        labels = (list(tree.assemblies) if driven_by is None
                  else [int(v) for v in driven_by])
        self.decimate = float(decimate)
        #: ``(label, the points that drive the field)``, in the configuration the
        #: postures are measured from. Chosen once: :func:`spread_sample` is
        #: deterministic, so re-choosing them would only cost the factorisation.
        self.samples: list[tuple[int, np.ndarray]] = []
        # ...and, for the edge-graph distance only, the configuration they were
        # read in. The graph has to be weighed where the control points stand: by
        # the time this is built the rigid pass has already moved the assemblies,
        # so the deck's own coordinates are the wrong ones for exactly the nodes
        # the field is driven from.
        held: list[tuple[np.ndarray, np.ndarray]] = []
        for label in labels:
            node_ids = tree.nodes_of(label)
            if not len(node_ids):
                continue
            if rest is not None and label in rest:
                initial = np.asarray(rest[label], dtype=float)
            else:
                initial, found = deck.geometry.coordinates_of(node_ids, missing="mask")
                initial, node_ids = initial[found], node_ids[found]
            if not len(initial):
                continue
            held.append((node_ids, initial))
            self.samples.append((int(label), initial[spread_sample(initial, sample)]))
        self._interpolator = KrigingInterpolator(deck, verbose=verbose)
        if str(distance).lower() != "euclidean":
            parts = (sorted(deck.graph.parts) if distance_parts is None
                     else [int(p) for p in distance_parts])
            # A whole model is not one piece of mesh, and here it cannot be made to
            # be: the graph joins elements that share a node, and a body model ties
            # flesh to bone instead of merging it -- every example model shipped
            # with the toolbox comes apart into 2 to 18 components. The blend is
            # driven from the assemblies and evaluated on the flesh between them, so
            # a pair in two different pieces is the ordinary case, not a mistake in
            # the parts chosen. Such a pair falls back to the straight line, which
            # is exactly what the default metric would have said about it anyway.
            self._interpolator.setDistance(distance, parts=parts,
                                           reference=self._reference(held),
                                           disconnected="euclidean")

    def _reference(self, held):
        """``(ids, xyz)`` of the configuration the field is measured from.

        The whole model as it stands right now, with the assemblies put back to the
        ``rest`` coordinates the control points were taken from. All of it, not just
        the control nodes, and taken *here* rather than when the metric is built:
        the graph is built lazily, on the first :meth:`carry`, and by then the rigid
        pass has moved the assemblies and an earlier blend may have moved the flesh.
        Whatever the deck looks like then, the graph is weighed by this.

        ``held`` is ``(node ids, coordinates)`` per assembly, as read above. A
        ``rest`` mapping is coordinates only, and it is a subsequence of the
        assembly's node ids -- the deck may not define every node the tree claims,
        and :func:`owned_coordinates` drops those -- so where the two lengths
        disagree the same mask is taken again to line them back up.
        """
        ids, xyz = self.deck.geometry.node_coordinate_table()
        ids, xyz = np.asarray(ids, dtype=np.int64), np.asarray(xyz, float).copy()
        if not len(ids):
            return None
        order = np.argsort(ids, kind="stable")
        sorted_ids = ids[order]
        for node_ids, initial in held:
            if len(initial) != len(node_ids):
                _xyz, found = self.deck.geometry.coordinates_of(
                    node_ids, missing="mask")
                node_ids = node_ids[found]
                if len(initial) != len(node_ids):
                    raise ValueError(
                        f"rest coordinates for an assembly of {len(node_ids)} "
                        f"defined node(s) have {len(initial)} row(s)")
            at = np.searchsorted(sorted_ids, node_ids)
            hit = (at < len(sorted_ids)) & (
                sorted_ids[np.minimum(at, len(sorted_ids) - 1)] == node_ids)
            xyz[order[at[hit]]] = initial[hit]
        return ids, xyz

    def __len__(self) -> int:
        """How many control points drive the field."""
        return sum(len(points) for _label, points in self.samples)

    def carry(self, posture) -> int:
        """Move the unowned nodes along with ``posture``. Returns how many moved."""
        from ..kriging import KrigingControlPoints

        if not len(self.unowned) or not len(self):
            return 0
        control = KrigingControlPoints()
        for label, points in self.samples:
            control.add(points, posture.move(label, points))
        self._interpolator.setControlPoints(control)
        if self.decimate > 0.0:
            self._interpolator.decimateControlPoints(self.decimate)
        self._interpolator.field().morph(self.deck, node_ids=self.unowned)
        return len(self.unowned)


def blend_unowned(deck, tree, posture, *, rest=None, sample: int = 200,
                  decimate: float = 0.0, distance: str = "euclidean",
                  distance_parts=None, verbose: bool = False) -> int:
    """Carry the nodes no assembly owns along with the ones around them.

    Fits one dual-kriging field to the assemblies' rigid motion -- a spread sample of
    each assembly's nodes, from where they were to where the posture puts them -- and
    evaluates it at every unowned node. Near a body the field reproduces that body's
    motion, so the mesh stays attached to it; between two bodies it interpolates, which
    is what keeps a hip from tearing open.

    Returns the number of nodes moved. One posture: this builds the field and
    throws it away. For several over the same tree -- what a drag does, once per
    release -- keep an :class:`UnownedBlend` instead.

    Parameters
    ----------
    deck, tree, posture
        As :func:`move_rigid`.
    rest : dict of int -> ndarray, optional
        The assemblies' node coordinates *before* the rigid pass, as
        ``{label: (M, 3)}``. Pass it when the mesh has already been moved (
        :func:`move` does); without it the deck's current coordinates are read, which
        is only right if nothing has moved yet.
    sample : int, optional
        How many control points to take per assembly (default 200). The kriging solve
        is dense: this times the assembly count is what it costs.
    decimate : float, optional
        When > 0, thin the control set further with
        :meth:`~HBMToolbox.Tools.kriging.KrigingInterpolator.decimateControlPoints`
        to this tolerance, in model length units.
    distance : {'euclidean', 'edge_graph'}, optional
        The distance the kernel measures with -- the straight line (default), or the
        shortest path *through the mesh*. See :class:`UnownedBlend`.
    distance_parts : sequence of int, optional
        The parts whose elements make that graph (default: all of them).
    verbose : bool, optional
        Let the interpolator report each step.
    """
    return UnownedBlend(deck, tree, rest=rest, sample=sample, decimate=decimate,
                        distance=distance, distance_parts=distance_parts,
                        verbose=verbose).carry(posture)


def move(deck, tree, posture, *, blend: bool = True, sample: int = 200,
         decimate: float = 0.0, distance: str = "euclidean", distance_parts=None,
         verbose: bool = False) -> tuple[int, int]:
    """Put the whole model into ``posture``: the rigid pass, then the blend.

    Returns ``(nodes moved rigidly, nodes blended)``. The assemblies' rest
    coordinates are read first, so the field is fitted to where they *were* however
    the two passes are ordered afterwards.
    """
    ids, owners, xyz = owned_coordinates(deck, tree)
    rest = {int(label): xyz[owners == label] for label in sorted_unique(owners)}
    moved = apply_posture(deck, posture, ids, owners, xyz)
    if not blend:
        return moved, 0
    blended = blend_unowned(deck, tree, posture, rest=rest, sample=sample,
                            decimate=decimate, distance=distance,
                            distance_parts=distance_parts, verbose=verbose)
    return moved, blended
