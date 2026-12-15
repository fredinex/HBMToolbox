"""Dual-kriging mesh morphing driven by control-point motion.

:class:`KrigingInterpolator` morphs a set of ``*PART``\\ s by interpolating a
displacement field from a handful of *control points* whose initial and current
positions are known. It uses **dual kriging** (Trochu's formulation): the field

.. math::

    u(x) = \\sum_j a_j\\, p_j(x) \\; + \\; \\sum_i b_i\\, K(\\lVert x - X_i\\rVert)

combines a polynomial *drift* :math:`p_j` with a *generalized covariance* (an RBF)
:math:`K` centred on the control points :math:`X_i`. The coefficients solve the
dual system built from the **initial** control positions, with the drift
orthogonality constraint::

    [ K    P ] [ b ]   [ d ]      d_i = current_i - initial_i  (known motion)
    [ P^T  0 ] [ a ] = [ 0 ]

The factorization is done once and reused for the x/y/z components and for every
morphed node, so the only per-node work is the (BLAS-backed) kernel evaluation.
With the default linear covariance ``K(r)=r`` and affine drift the field is
*exact* at the control points and reproduces any rigid/affine control motion
everywhere -- the standard choice for HBM positioning/personalisation.

Fluent builder API::

    from HBMToolbox.Tools import KrigingInterpolator

    out = (KrigingInterpolator(deck)               # an already-read Deck
           .add_part(2000001)                        # morph these parts (repeatable)
           .addControlPoints(initial_xyz, current_xyz)   # (N,3) arrays (repeatable)
           .run())                                  # -> a new Deck (kriged parts only)
    out.write("morphed.k")

Tied contacts are honoured by adding control points
(:meth:`KrigingControlPoints.addTiedPoints`). Sliding / separating contacts cannot
be -- their constraint is an inequality (gap >= 0) -- so they are handled, only when
explicitly requested via :meth:`KrigingInterpolator.enforceContacts`, by an optional
incremental active-set morph that projects penetrating nodes back onto the contact
surface after each substep.

:meth:`run` returns a fresh Deck holding only the kriged parts (their ``*PART``
cards, elements, supporting properties and nodes, the nodes moved by the field);
the input deck is left untouched. :meth:`displacement` evaluates the field at
arbitrary points without building a deck.
"""

from __future__ import annotations

import itertools
import os
import threading
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as _dc_field

import numpy as np

from .._arrays import in_sorted, sorted_unique
from ..DynaParser import Deck
from ..DynaParser.keywords.contact import ContactKeyword
from ..DynaParser.keywords.node import NodeKeyword
from ._faces import (
    _HEX_FACES,  # noqa: F401 -- the name stays importable from here
    _compact,
    _face_keys,
    _quads_under_triangles,
    _solid_faces,
)
from .projection import ProgressFn, stderr_progress

#: Evaluate the M x N kernel in row blocks of this many query points, so memory
#: stays bounded when morphing parts with very many nodes.
_EVAL_CHUNK = 8192

#: Threads the row blocks are evaluated on. A block is one ``cdist`` and one BLAS
#: product, and both release the GIL, so the blocks genuinely run at the same time --
#: measured on 240 000 nodes against 2 000 centres, 1.60 s down to 0.60 s. The gain
#: flattens at about eight because the work is memory-bound and the BLAS product
#: inside each block is already threaded; past that the two levels only contend.
#: Set to 1 to evaluate serially.
_EVAL_WORKERS = min(8, os.cpu_count() or 1)


def _run_blocks(job: Callable[[object], None], items,
                progress: ProgressFn | None = None, label: str = "kriging") -> None:
    """Run ``job(item)`` over every item, on :data:`_EVAL_WORKERS` threads.

    The blocks write into disjoint slices of an output array that is allocated up
    front, so they need no coordination and the result cannot depend on the order
    they finish in. ``progress`` advances as blocks *complete* rather than as they
    are handed out, which is what makes the bar mean anything when several are in
    flight. A single block skips the pool entirely.
    """
    items = list(items)
    workers = min(_EVAL_WORKERS, len(items))
    if workers <= 1:
        for item in (progress(items, len(items), label) if progress else items):
            job(item)
        return
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(job, item) for item in items]
        done = as_completed(futures)
        for future in (progress(done, len(futures), label) if progress else done):
            future.result()                  # re-raise whatever a block raised

#: Control geometries whose factorisation is held at once. The contact active-set
#: loop used to alternate between two of them -- the base control set, solved for
#: the prescribed-only field on every substep (now once, and scaled), and the base
#: plus the current anchors, which the grow pass solves -- and a single slot
#: thrashed and refactorised *both* on every substep: profiled on a 2 116-node
#: morph, 8 factorisations and 4 singular solves for the 2 distinct geometries they
#: were all over. Two slots still keep the base set's factors for a later solve of
#: it. Each entry costs one ``(N+m)^2`` matrix, the same as the system being
#: solved, so the cache is deliberately tiny.
_FACTOR_CACHE = 2

#: Warn above this many control points. The dual system is dense, so the solve costs
#: O(N^3) time and (N+m)^2 doubles of memory -- the practical ceiling reported for
#: direct RBF/kriging solvers [Biancolini2020]_. Past it the fix is a smaller control
#: set (the count usually runs away in addMeshedPoints, not in hand-picked anchors),
#: not a bigger machine.
_DENSE_SOLVE_WARN = 10_000

#: A compact kernel's sparse system is factorised directly (sparse LU) up to this many
#: control points and solved by conjugate gradients above it. The LU is exact and its
#: factors are reused by every later solve, but its fill-in grows fast in 3-D:
#: measured with ~26 neighbours a point, 30 M factor entries and 0.8 GB at 20 000
#: points, 148 M and 3.4 GB at 50 000. CG needs only the matrix -- 0.26 GB and 40
#: iterations (0.1 s) for 100 000 points on a mesh-like surface.
_SPARSE_DIRECT = 20_000
#: Relative residual the CG solve stops at, and the iterations it may take before the
#: incomplete-LU preconditioner (drop tolerance :data:`_ILU_DROP`) is brought in --
#: needed for clustered control points (100 000 points scattered at random on a
#: sphere: no convergence in 5 000 plain iterations, 5 with ILU(1e-4), 5 s to build).
_CG_RTOL = 1e-10
_CG_PLAIN_ITER = 1_000
_CG_MAX_ITER = 5_000
_ILU_DROP = 1e-4

#: Below this many master facets a contact surface is searched by brute force
#: (every point against every triangle); above it a centroid k-d tree prunes the
#: search. The crossover where the tree's setup pays off is a few hundred facets.
_BRUTE_FACES = 256
#: Point-facet pairs evaluated in one vectorised batch by the brute-force closest
#: search -- the memory ceiling for its temporaries, traded against call overhead.
_PAIR_BATCH = 1 << 18

#: Segments tested against a surface per k-d tree query (bounds the candidate pairs
#: held at once).
_SEGMENT_CHUNK = 4096

#: Points per ``query_ball_point`` call in the pruned closest-facet search. The
#: candidate lists come back as Python lists, one per point, so this bounds what
#: that costs before any of it is turned into arrays.
_QUERY_POINTS = 8192

#: Where the facets of a surface are split into a fine and a coarse tier for that
#: search (see :func:`_prune_tiers`): the quantile of the centroid->vertex reach
#: below which a facet counts as fine, and how much coarser the worst facet has to
#: be before splitting is worth a second tree at all.
_TIER_QUANTILE = 0.95
_TIER_GAIN = 1.5

def _guarded(f: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """``f(s)`` where ``s > 0`` and ``0`` at ``s == 0``, without evaluating it there.

    For the kernel terms with a removable (or harmless) singularity at a centre --
    ``1/s``, ``log s`` -- whose limit there is zero or whose value there no answer
    may depend on (see :meth:`KrigingField.gradient`).
    """
    def g(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        out = np.zeros_like(s)
        pos = s > 0.0
        out[pos] = f(s[pos])
        return out
    return g


@dataclass(frozen=True)
class _Kernel:
    """A radial basis function ``K(r)``, written in the scaled distance ``s = r/c``.

    ``K(r) = phi(r / c)`` and, for the analytic field gradient, the radial weight
    ``K'(r) / r = psi(r / c) / c**2`` -- the whole of what
    :meth:`KrigingField.gradient` needs, since every term there carries a ``1/r``
    alongside the derivative. Tabulating the quotient rather than ``dK/dr`` is not
    only shorter: for most kernels the ``r`` cancels outright (the cubic's weight is
    a plain ``3r``), and only the ones with a kink or a log at a centre are left
    needing the guard of :func:`_guarded`. Kernels without a length scale take
    ``c = 1``.
    """

    phi: Callable[[np.ndarray], np.ndarray]
    psi: Callable[[np.ndarray], np.ndarray]
    #: Needs a length scale ``c`` (``scale`` in :meth:`KrigingInterpolator.setCovariance`).
    scaled: bool = False
    #: Exactly zero for ``s >= 1``: ``c`` is the support radius, the matrices sparse.
    compact: bool = False
    #: Differentiable at a centre (the field gradient exists everywhere).
    smooth: bool = True
    #: Order of conditional positive definiteness: the drift needs at least this many
    #: polynomial degrees (0 none, 1 constant, 2 linear, 3 quadratic) for the dual
    #: system to be uniquely solvable whatever the point layout. ``setCovariance``
    #: warns when the drift is below it.
    order: int = 0


def _mq(s: np.ndarray) -> np.ndarray:
    return np.sqrt(1.0 + s * s)


#: The radial basis functions ``K(r)`` -- the generalized covariances of the dual
#: system. ``linear`` (Trochu dual kriging) is the default and is the 3-D
#: *bi*\ harmonic spline; ``cubic`` is the 3-D *tri*\ harmonic spline (smoother, can
#: overshoot). In three dimensions ``r`` is the fundamental solution of the
#: biharmonic operator and ``r**3`` that of the triharmonic one -- so the smoother
#: kernel is the triharmonic, not the biharmonic. ``quintic`` ``r**5`` continues the
#: polyharmonic series, ``thin_plate`` ``r**2 log r`` is the 2-D biharmonic spline
#: (the classic surface spline, used in 3-D too).
#:
#: The shape-parameter kernels -- ``gaussian`` :math:`e^{-s^2}`, ``multiquadric``
#: :math:`\sqrt{1+s^2}`, ``inverse_multiquadric`` :math:`1/\sqrt{1+s^2}`,
#: ``inverse_quadratic`` :math:`1/(1+s^2)` with ``s = r/c`` -- are global and smooth,
#: and ``c`` sets how far a point's influence reaches: too small and the field sags
#: back to the drift between points, too large and the system turns ill-conditioned.
#:
#: The compactly supported ones are Wendland's piecewise polynomials
#: [Wendland1995]_, exactly zero for ``r >= c``: ``wendland_c0`` :math:`(1-s)^2`
#: (a kink at a centre), ``wendland_c2`` :math:`(1-s)^4 (4s+1)`, ``wendland_c4``
#: :math:`(1-s)^6 (35s^2+18s+3)/3`, ``wendland_c6``
#: :math:`(1-s)^8 (32s^3+25s^2+8s+1)`. They are positive definite in three
#: dimensions, so the kernel block is symmetric positive definite on its own, and --
#: the point of them -- sparse: a centre couples only to the centres within ``c``,
#: which is what lets :meth:`KrigingInterpolator._solve_sparse` take control sets
#: far beyond the dense solve's :data:`_DENSE_SOLVE_WARN`.
_KERNELS: dict[str, _Kernel] = {
    "linear": _Kernel(lambda s: s, _guarded(lambda s: 1.0 / s), smooth=False, order=1),
    "cubic": _Kernel(lambda s: s ** 3, lambda s: 3.0 * s, order=2),
    "quintic": _Kernel(lambda s: s ** 5, lambda s: 5.0 * s ** 3, order=3),
    "thin_plate": _Kernel(_guarded(lambda s: s * s * np.log(s)),
                          _guarded(lambda s: 2.0 * np.log(s) + 1.0), order=2),
    "gaussian": _Kernel(lambda s: np.exp(-s * s), lambda s: -2.0 * np.exp(-s * s),
                        scaled=True),
    "multiquadric": _Kernel(_mq, lambda s: 1.0 / _mq(s), scaled=True, order=1),
    "inverse_multiquadric": _Kernel(lambda s: 1.0 / _mq(s), lambda s: -_mq(s) ** -3,
                                    scaled=True),
    "inverse_quadratic": _Kernel(lambda s: 1.0 / (1.0 + s * s),
                                 lambda s: -2.0 / (1.0 + s * s) ** 2, scaled=True),
    "wendland_c0": _Kernel(lambda s: (1.0 - s) ** 2,
                           _guarded(lambda s: -2.0 * (1.0 - s) / s),
                           scaled=True, compact=True, smooth=False),
    "wendland_c2": _Kernel(lambda s: (1.0 - s) ** 4 * (4.0 * s + 1.0),
                           lambda s: -20.0 * (1.0 - s) ** 3, scaled=True, compact=True),
    "wendland_c4": _Kernel(lambda s: (1.0 - s) ** 6 * (35.0 * s * s + 18.0 * s + 3.0) / 3.0,
                           lambda s: -(56.0 / 3.0) * (1.0 - s) ** 5 * (5.0 * s + 1.0),
                           scaled=True, compact=True),
    "wendland_c6": _Kernel(lambda s: (1.0 - s) ** 8 * (((32.0 * s + 25.0) * s + 8.0) * s + 1.0),
                           lambda s: -22.0 * (1.0 - s) ** 7 * ((16.0 * s + 7.0) * s + 1.0),
                           scaled=True, compact=True),
}


def _kernel_values(kernel: str, r: np.ndarray, scale: float | None,
                   *, gradient: bool = False) -> np.ndarray:
    """``K(r)`` -- or with ``gradient`` the weight ``K'(r)/r`` -- elementwise."""
    k = _KERNELS[kernel]
    c = scale if k.scaled else 1.0
    s = r / c if k.scaled else r
    if k.compact:
        s = np.minimum(s, 1.0)
    return k.psi(s) / (c * c) if gradient else k.phi(s)


def _check_scale(kernel: str, scale: float | None) -> float | None:
    """``scale`` validated for ``kernel``: a positive float, or ``None`` if unscaled."""
    if kernel not in _KERNELS:
        raise ValueError(f"unknown covariance {kernel!r}; choose from {sorted(_KERNELS)}")
    if _KERNELS[kernel].scaled:
        if scale is None or not float(scale) > 0.0 or not np.isfinite(float(scale)):
            what = "support radius" if _KERNELS[kernel].compact else "shape length"
            raise ValueError(f"kernel {kernel!r} needs a positive scale (its {what})")
        return float(scale)
    if scale is not None:
        raise ValueError(f"kernel {kernel!r} has no length scale; leave scale None")
    return None

#: Polynomial drift bases ``p(x)`` by degree, as the number of leading columns of
#: ``[1, x, y, z]`` to keep.
_DRIFTS = {"none": 0, "constant": 1, "linear": 4}
#: Polynomial degree plus one of each drift (compare :attr:`_Kernel.order`), and back.
_DRIFT_DEGREE = {"none": 0, "constant": 1, "linear": 2}
_ORDER_DRIFT = {1: "constant", 2: "linear", 3: "quadratic"}

#: Available kernel distance metrics (see :meth:`KrigingInterpolator.setDistance`),
#: mapping accepted spellings to the canonical name.
_DISTANCES = {"euclidean": "euclidean", "edge_graph": "edge_graph",
              "edge-graph": "edge_graph", "edge": "edge_graph", "mesh": "edge_graph"}

#: The 12 edges of an 8-node hexahedron, as 0-based index pairs into the element
#: connectivity. Degenerate solids (tets / wedges as collapsed hexes) reuse this:
#: edges that collapse to a single node or touch an unused (zero) slot are dropped.
_HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
              (0, 4), (1, 5), (2, 6), (3, 7))

#: The 12 face diagonals and 4 body diagonals of an 8-node hexahedron (face pairs in
#: the order of ``_HEX_FACES``). Like the quad diagonals below they are chords *inside*
#: the element, through its own material -- legitimate paths, and unable to reach an
#: element they share no node with.
_HEX_DIAGONALS = ((0, 2), (1, 3), (4, 6), (5, 7),          # bottom / top faces
                  (0, 5), (1, 4), (1, 6), (2, 5),          # side faces
                  (2, 7), (3, 6), (3, 4), (0, 7),
                  (0, 6), (1, 7), (2, 4), (3, 5))          # body diagonals

#: Element templates by element-keyword class name, as 0-based connectivity index
#: pairs. Beam node 3 is the orientation node, so it is intentionally not an edge.
#:
#: The templates carry the element *diagonals* as well as its edges, and that is not
#: an optimisation -- it is what makes the metric measure the mesh rather than the way
#: the mesh happens to be lined up. Along element edges only, a path can travel only
#: along the mesh lines, so on a perfectly flat quad patch (where the true geodesic is
#: simply the straight line) it is exact along a mesh line and overestimates by sqrt(2)
#: at 45 degrees to it. The error is therefore a property of the *meshing*, not of the
#: geometry: rotate the mesh lines and the same part yields a different morph. A
#: diagonal is a chord across the inside of one element -- material the path may
#: legitimately cross, and never a bridge to an element that shares no node with it,
#: so a slot stays as wide as it was. Adding them brings the worst case down from
#: 1.414 to 1.082, the 8-connectivity bound sqrt(1 + (sqrt(2) - 1)^2).
_EDGE_TEMPLATES = {
    "ElementShellKeyword": ((0, 1), (1, 2), (2, 3), (3, 0),     # ring edges
                            (0, 2), (1, 3)),                    # in-quad diagonals
    "ElementSolidKeyword": _HEX_EDGES + _HEX_DIAGONALS,
    "ElementBeamKeyword": ((0, 1),),
}


def _contact_label(kw) -> str:
    """A contact by its title, else its id, else its keyword name."""
    if getattr(kw, "title", None):
        return str(kw.title)
    if getattr(kw, "cid", None) is not None:
        return f"{kw.name} id {kw.cid}"
    return kw.name


def contact_label(kw) -> str:
    """A contact by its title, else its id, else its keyword name (public form)."""
    return _contact_label(kw)


def contact_side_resolvable(sid, styp) -> bool:
    """Whether a contact side (id, type code) is one :func:`contact_side_nodes` resolves."""
    return KrigingControlPoints._side_resolvable(sid, styp)


def contact_side_nodes(graph, sid, styp) -> set[int]:
    """The node ids of a contact side, by its id ``sid`` and type code ``styp``."""
    return KrigingControlPoints._contact_side_nodes(graph, sid, styp)


class KrigingControlPoints:
    """Control points for dual kriging: the field's known initial/current anchors.

    A simple container that accumulates control points, each with an *initial*
    position (where the field is anchored in space) and a *current* position (where
    it has moved to). The prescribed motion ``current - initial`` is what
    :class:`KrigingInterpolator` interpolates. Points can be added as raw ``(N, 3)``
    coordinate arrays, or by model node id (initial pulled from a model graph).

    This is kept separate from the interpolator so a control-point set can be built,
    inspected and reused independently -- and so model-driven extraction of relevant
    control points can be added here later.

    Parameters
    ----------
    initial, current : array-like of shape (N, 3), optional
        An initial batch of control points; equivalent to a first :meth:`add`.

    Examples
    --------
    >>> import numpy as np
    >>> cp = KrigingControlPoints()
    >>> _ = cp.add([[0, 0, 0]], [[1, 0, 0]]).add([[1, 1, 1]], [[1, 1, 2]])
    >>> len(cp)
    2
    >>> cp.displacement.tolist()
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    """

    def __init__(self, initial=None, current=None) -> None:
        self._init: list[np.ndarray] = []
        self._curr: list[np.ndarray] = []
        #: Interface node ids found by the last :meth:`addMeshedPoints` call.
        self.interface_nodes: list[int] = []
        #: Master node ids found by the last :meth:`addTiedPoints` call.
        self.tied_nodes: list[int] = []
        #: Tied contacts :meth:`addTiedPoints` could not follow, as
        #: :class:`~HBMToolbox.Tools.report.Skip` records: a side whose type
        #: (SURFATYP 5-7, a box, ...) is not resolved here. The kriged parts are
        #: then not held to that contact's partner, and nothing else would say so.
        self.skipped: list = []
        if initial is not None or current is not None:
            self.add(initial, current)

    def add(self, initial, current) -> KrigingControlPoints:
        """Add control points from raw ``(N, 3)`` initial and current coordinates."""
        ini = np.asarray(initial, dtype=np.float64).reshape(-1, 3)
        cur = np.asarray(current, dtype=np.float64).reshape(-1, 3)
        if ini.shape != cur.shape:
            raise ValueError(
                f"initial and current must match; got {ini.shape} and {cur.shape}")
        self._init.append(ini)
        self._curr.append(cur)
        return self

    def add_nodes(self, graph, node_ids: Sequence[int], current) -> KrigingControlPoints:
        """Add control points by model node id; initial coords come from ``graph``.

        ``graph`` is a model graph (``deck.graph``); ``current`` is the matching
        ``(N, 3)`` array of moved positions.
        """
        ids = [int(n) for n in node_ids]
        ini = graph.node_coordinates_of(ids)
        return self.add(ini, current)

    def addMeshedPoints(self, graph, parts: Sequence[int],
                        current=None) -> KrigingControlPoints:
        """Add the nodes a kriged part shares with non-kriged parts as control points.

        A node used by both the elements of ``parts`` (the parts being interpolated)
        and the elements of any *other* part of the model lies on the interface
        between the kriged region and the rest of the model -- the natural anchors
        for the morph. Their initial coordinates come from ``graph``; their current
        (deformed) coordinates come from ``current``:

        * ``current=None`` (default) -- the shared nodes are *pinned* (``current ==
          initial``, zero displacement), keeping the kriged boundary in place while
          the interior is driven by other control points.
        * ``current`` a model graph / mapping -- the deformed position of each shared
          node is looked up there by node id (e.g. ``target_deck.graph`` of an already
          deformed model), so the kriged interior follows its moved boundary.

        Returns ``self``; the interface node ids found are kept on
        :attr:`interface_nodes`.

        Parameters
        ----------
        graph : ~HBMToolbox.DynaParser.model.graph.ModelGraph
            A model graph (``deck.graph``) providing the part -> node mesh and the
            initial coordinates.
        parts : sequence of int
            The part ids being kriging-interpolated.
        current : ModelGraph or mapping, optional
            Source of the deformed coordinates, keyed by node id (an object with a
            ``node_coordinates(nid)`` method, or a ``{nid: [x, y, z]}`` mapping).
            ``None`` pins the shared nodes in place.
        """
        kriging = {int(p) for p in parts}
        others = [p for p in graph.parts if p is not None and p not in kriging]
        krig_nodes = set(graph.part_mesh(kriging)[1])
        other_nodes = set(graph.part_mesh(others)[1]) if others else set()
        shared = sorted(krig_nodes & other_nodes)
        self.interface_nodes = shared
        if shared:
            ini = graph.node_coordinates_of(shared)
            cur = ini if current is None else self._lookup_coords(current, shared)
            self.add(ini, cur)
        return self

    @staticmethod
    def _lookup_coords(source, ids: Sequence[int]) -> np.ndarray:
        """Coordinates for ``ids`` from a graph (``node_coordinates``) or a mapping."""
        getter = getattr(source, "node_coordinates", None)
        if callable(getter):
            return np.asarray([getter(n) for n in ids], dtype=np.float64)
        return np.asarray([source[n] for n in ids], dtype=np.float64)

    #: ``*CONTACT`` SURFATYP/SURFBTYP code -> the entity kind the side's id selects.
    _CONTACT_SIDE = {0: "segment_set", 1: "shell_set", 2: "part_set",
                     3: "part", 4: "node_set"}

    @staticmethod
    def _side_resolvable(sid, styp) -> bool:
        """Whether a contact side is one :meth:`_contact_side_nodes` can resolve.

        An empty answer from that method means either "this side holds no
        nodes" or "this side is of a type not resolved here", and only the
        second is a gap worth reporting.
        """
        if sid is None or styp is None or int(sid) == 0:
            return False
        return int(styp) in KrigingControlPoints._CONTACT_SIDE

    @staticmethod
    def _contact_side_nodes(graph, sid, styp) -> set[int]:
        """The node ids of a contact side, by its id ``sid`` and type code ``styp``."""
        if sid is None or styp is None:
            return set()
        sid, kind = int(sid), KrigingControlPoints._CONTACT_SIDE.get(int(styp))
        if kind == "node_set":
            s = graph.node_sets.get(sid)
            return {int(n) for n in s.ids} if s is not None else set()
        if kind == "part":
            return set(graph.part_mesh([sid])[1])
        if kind == "part_set":
            ps = graph.part_sets.get(sid)
            return set(graph.part_mesh([int(p) for p in ps.ids])[1]) if ps else set()
        if kind == "shell_set":
            es = graph.shell_sets.get(sid)
            nodes: set[int] = set()
            if es is not None:
                for element in graph.elements_nodes(es.ids, "shell"):
                    nodes.update(element)
            return nodes
        if kind == "segment_set":
            ss = graph.segment_sets.get(sid)
            nodes = set()
            if ss is not None:
                for name in ("n1", "n2", "n3", "n4"):
                    nodes.update(int(n) for n in ss.segments.column(name) if n != 0)
            return nodes
        return set()                                     # unsupported / 5,6 (ALL/exterior)

    def addTiedPoints(self, deck, parts: Sequence[int], current) -> KrigingControlPoints:
        """Add control points from tied contacts on the kriged parts.

        For every ``*CONTACT_TIED_*`` whose slave side includes nodes of ``parts``
        (the parts being interpolated), each such slave node is matched to the
        *nearest node of the contact's master surface* (by initial position). Those
        master nodes become the control points: their initial coordinates come from
        ``deck`` and their current (deformed) coordinates from ``current`` -- so the
        kriged parts follow the motion of the master surface they are tied to.

        The slave/master sides are resolved from the contact's SURFATYP/SURFBTYP codes
        (node set, part, part set, shell-element set or segment set). Returns
        ``self``; the master node ids used are kept on :attr:`tied_nodes`.

        Parameters
        ----------
        deck : ~HBMToolbox.DynaParser.model.deck.Deck
            The model (provides the contacts, the set resolution and the initial
            coordinates).
        parts : sequence of int
            The part ids being kriging-interpolated.
        current : ModelGraph or mapping
            Source of the master nodes' deformed coordinates, keyed by node id (an
            object with ``node_coordinates(nid)`` -- e.g. a target deck's ``.graph``
            -- or a ``{nid: [x, y, z]}`` mapping).
        """
        from scipy.spatial import cKDTree

        from .report import Skip

        graph = deck.graph
        kriged = set(graph.part_mesh(parts)[1])
        masters: set[int] = set()
        self.skipped = []
        for kw in deck.keywords:
            if not (isinstance(kw, ContactKeyword) and "TIED" in kw.name.upper()):
                continue
            name = _contact_label(kw)
            surfa, surfatyp, surfb, surfbtyp = (
                graph.value(kw[f])        # &parameters by value
                for f in ("surfa", "surfatyp", "surfb", "surfbtyp"))
            if not self._side_resolvable(surfa, surfatyp):
                self.skipped.append(Skip(name, f"tied SURFA side (SURFATYP {kw['surfatyp']}) "
                                               "not resolved: its nodes are unknown"))
                continue
            slaves = self._contact_side_nodes(graph, surfa, surfatyp)
            relevant = sorted(slaves & kriged)
            if not relevant:
                continue
            if not self._side_resolvable(surfb, surfbtyp):
                self.skipped.append(Skip(name, f"ties kriged nodes to a SURFB side "
                                               f"(SURFBTYP {kw['surfbtyp']}) not resolved here"))
                continue
            master_ids = sorted(self._contact_side_nodes(graph, surfb, surfbtyp))
            if not master_ids:
                continue
            master_xyz = graph.node_coordinates_of(master_ids)
            slave_xyz = graph.node_coordinates_of(relevant)
            _, nearest = cKDTree(master_xyz).query(slave_xyz, workers=-1)
            masters.update(master_ids[i] for i in sorted_unique(nearest))

        self.tied_nodes = sorted(masters)
        if self.tied_nodes:
            ini = graph.node_coordinates_of(self.tied_nodes)
            self.add(ini, self._lookup_coords(current, self.tied_nodes))
        return self

    def extend(self, other: KrigingControlPoints) -> KrigingControlPoints:
        """Merge the control points of another :class:`KrigingControlPoints`."""
        self._init.extend(other._init)
        self._curr.extend(other._curr)
        return self

    @property
    def initial(self) -> np.ndarray:
        """All initial positions as a single ``(N, 3)`` array."""
        return np.vstack(self._init) if self._init else np.empty((0, 3))

    @property
    def current(self) -> np.ndarray:
        """All current positions as a single ``(N, 3)`` array."""
        return np.vstack(self._curr) if self._curr else np.empty((0, 3))

    @property
    def displacement(self) -> np.ndarray:
        """Prescribed motion ``current - initial`` as a ``(N, 3)`` array."""
        return self.current - self.initial

    def __len__(self) -> int:
        return sum(len(a) for a in self._init)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __repr__(self) -> str:
        return f"KrigingControlPoints({len(self)} point(s))"


def _fan(nodes: Sequence[int]) -> list[tuple[int, int, int]]:
    """Triangulate a polygon (its nonzero corner nodes) as a triangle fan."""
    ns = [int(n) for n in nodes if int(n) != 0]
    return [(ns[0], ns[j], ns[j + 1]) for j in range(1, len(ns) - 1)]


def part_triangles(deck: Deck, pids: Sequence[int]) -> list[tuple[int, int, int]]:
    """The surface of ``pids`` as node-id triples: shell elements + solid free faces.

    The triples are what :class:`_MasterSurface` is built from, so this is how a
    caller turns "these parts are the obstacle" into a surface that can be queried
    for penetration -- the route
    :class:`~HBMToolbox.Tools.clearance.ClearanceProjector` takes, where the parts
    are named outright rather than read off a ``*CONTACT_*`` card.

    The *selection* is vectorised, the fan is not: a human body model carries
    millions of shells and this has to walk every block to find the few on the named
    parts, but only those few reach Python. The fan itself stays as it is, one
    element at a time and in element order -- :meth:`_MasterSurface._signed` settles
    ties on the lowest facet index, so the order these come out in decides which
    normal a point on a shared edge is given, and that is not a thing to change for
    speed.
    """
    wanted = np.fromiter((int(p) for p in pids), dtype=np.int64, count=len(pids))
    tris = _shell_triangles(deck, wanted)
    tris.extend(_solid_triangles(deck, wanted))
    return tris


def part_facets(deck: Deck, pids: Sequence[int]):
    """:func:`part_triangles` plus which side of each triangle is known to be free.

    Returns ``(triangles, orient)``, ``orient`` an ``(F,)`` ``int8`` array: ``+1``
    for the free faces of solids, whose winding points out of the element (see
    :data:`_HEX_FACES`) so the free side is the normal's side; ``0`` for shells,
    which are two-sided and carry no such information. It is what
    ``enforceContacts`` needs to tell a slave that starts *on* a solid master which
    way is out of it.
    """
    wanted = np.fromiter((int(p) for p in pids), dtype=np.int64, count=len(pids))
    shells = _shell_triangles(deck, wanted)
    solids = _solid_triangles(deck, wanted)
    orient = np.concatenate([np.zeros(len(shells), dtype=np.int8),
                             np.ones(len(solids), dtype=np.int8)])
    return shells + solids, orient


def _shell_triangles(deck: Deck, wanted: np.ndarray) -> list[tuple[int, int, int]]:
    """The fanned shell elements of the part ids ``wanted``, in element order."""
    from ..DynaParser.keywords.element import ElementShellKeyword
    tris: list[tuple[int, int, int]] = []
    for kw in deck.keywords:
        if not (isinstance(kw, ElementShellKeyword) and len(kw.table)):
            continue
        mine = np.isin(np.asarray(kw.table.column("pid"), dtype=np.int64), wanted)
        if not mine.any():
            continue
        for row in kw.connectivity[mine]:
            tris.extend(_fan(row))
    return tris


def _solid_triangles(deck: Deck, pids) -> list[tuple[int, int, int]]:
    """Triangles from the *free* faces of the solid elements of ``pids``.

    A face shared by two solids of the part set is interior and dropped; faces
    used once over the whole set form the exterior surface (not per part, unlike
    :class:`~HBMToolbox.Tools.penetration.PenetrationChecker`). The faces come from
    :func:`~HBMToolbox.Tools._faces._solid_faces`: a hexahedron's six, the collapsed
    faces of pyramids and wedges, and for a tetrahedron -- four or ten nodes, either
    layout -- its own four triangles; a hex quad that two tet triangles cover is
    interior too. Winding is outward, each face is fanned from its first node, and
    the order is that of the elements (what decides ties downstream).
    """
    from ..DynaParser.keywords.element import ElementSolidKeyword
    want = np.fromiter((int(p) for p in pids), dtype=np.int64, count=len(pids))
    blocks = []
    for kw in deck.keywords:
        if not (isinstance(kw, ElementSolidKeyword) and len(kw.table)):
            continue
        mine = np.isin(np.asarray(kw.table.column("pid"), dtype=np.int64), want)
        if not mine.any():
            continue
        blocks.append(_solid_faces(kw.connectivity[mine]))
    if not blocks:
        return []
    keep, faces = _compact(np.concatenate(blocks), with_rows=True)
    _u, inverse, counts = np.unique(_face_keys(faces), axis=0, return_inverse=True,
                                    return_counts=True)
    free = counts[inverse.ravel()] == 1
    free &= ~_quads_under_triangles(faces, np.zeros(len(faces), dtype=np.int64), free)
    faces = faces[free]
    quad = np.flatnonzero(faces[:, 3] != faces[:, 2])
    # a quad is fanned (n1, n2, n3), (n1, n3, n4), face by face
    tris = np.concatenate([faces[:, :3], faces[quad][:, [0, 2, 3]]])
    rank = np.concatenate([np.arange(len(faces)) * 2, quad * 2 + 1])
    return [tuple(t) for t in tris[np.argsort(rank, kind="stable")].tolist()]


def _closest_point_on_triangles(p: np.ndarray, A: np.ndarray, B: np.ndarray,
                                C: np.ndarray) -> np.ndarray:
    """Closest point on each triangle ``(A,B,C)`` to ``p`` (Ericson's regions).

    ``A``/``B``/``C`` are ``(F, 3)`` vertex arrays; ``p`` is ``(3,)``. Returns the
    ``(F, 3)`` closest point on each triangle (handles the face, all three edges
    and all three vertices), fully vectorised over the ``F`` triangles.
    """
    ab, ac, ap = B - A, C - A, p - A
    d1 = (ab * ap).sum(1)
    d2 = (ac * ap).sum(1)
    bp = p - B
    d3 = (ab * bp).sum(1)
    d4 = (ac * bp).sum(1)
    cp = p - C
    d5 = (ab * cp).sum(1)
    d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    # Barycentric (v, w) of the in-face projection; safe where denom != 0.
    safe = np.where(denom != 0.0, denom, 1.0)
    v = vb / safe
    w = vc / safe
    out = A + v[:, None] * ab + w[:, None] * ac           # face region (default)
    # Vertex / edge regions override the face point where the projection falls out.
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], A, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], B, out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], C, out)
    t_ab = np.divide(d1, d1 - d3, out=np.zeros_like(d1), where=(d1 - d3) != 0)
    edge_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    out = np.where(edge_ab[:, None], A + t_ab[:, None] * ab, out)
    t_ac = np.divide(d2, d2 - d6, out=np.zeros_like(d2), where=(d2 - d6) != 0)
    edge_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    out = np.where(edge_ac[:, None], A + t_ac[:, None] * ac, out)
    t_bc = np.divide(d4 - d3, (d4 - d3) + (d5 - d6),
                     out=np.zeros_like(d4), where=((d4 - d3) + (d5 - d6)) != 0)
    edge_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = np.where(edge_bc[:, None], B + t_bc[:, None] * (C - B), out)
    return out


@dataclass(frozen=True)
class _PruneTier:
    """One reach-tier of a surface's facets, with its own tree and search radius.

    ``rows`` maps this tier's tree indices back to facet rows of the whole surface,
    and is ``None`` for an untiered surface, where the two already coincide.
    """

    rows: np.ndarray | None
    tree: object
    reach_max: float


def _prune_tiers(centroids: np.ndarray, reach: np.ndarray) -> list[_PruneTier]:
    """Split facets into reach-tiers for the pruned closest-facet search.

    A k-d tree can only be queried at one radius, so a single tree over the whole
    surface has to use the largest reach on it -- and a handful of coarse facets then
    widen the search for every point. Putting those in their own tree lets the fine
    majority be searched at a radius that suits them, which is exact (the union of
    the tiers is the whole surface) and much cheaper.

    Split only when it pays: a uniformly meshed surface, where the coarsest facet is
    no worse than :data:`_TIER_GAIN` times the ``_TIER_QUANTILE`` one, stays on one
    tree rather than paying for a second for nothing.
    """
    from scipy.spatial import cKDTree

    cut = float(np.quantile(reach, _TIER_QUANTILE))
    if cut <= 0.0 or float(reach.max()) <= cut * _TIER_GAIN:
        return [_PruneTier(None, cKDTree(centroids), float(reach.max()))]
    fine = np.nonzero(reach <= cut)[0]
    coarse = np.nonzero(reach > cut)[0]
    return [_PruneTier(fine, cKDTree(centroids[fine]), float(reach[fine].max())),
            _PruneTier(coarse, cKDTree(centroids[coarse]), float(reach[coarse].max()))]


def _wound_alike(tris: np.ndarray, orient: np.ndarray) -> np.ndarray:
    """``tris`` with the facets of unknown side (``orient == 0``: shells, segments)
    wound alike across every edge two of them share.

    The sign of a distance is the side of the closest facet's normal, and a sheet
    whose elements are numbered now clockwise, now anticlockwise changes it under a
    node that merely moves from one element to the next. Each connected patch keeps
    the winding of its first facet -- a consistently numbered mesh comes back as it
    was; an edge of three or more facets joins nothing, and a patch that cannot be
    oriented (a Moebius strip) keeps a seam.
    """
    rows = np.flatnonzero(orient == 0)
    if len(rows) < 2:
        return tris
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    t = tris[rows]
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    facet = np.tile(np.arange(len(t)), 3)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((hi, lo))
    lo, hi, facet, forward = lo[order], hi[order], facet[order], (a < b)[order]
    same = (lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])
    first = np.r_[True, ~same]
    count = np.diff(np.r_[np.flatnonzero(first), len(lo)])
    pair = np.flatnonzero(first)[count == 2]              # edges of exactly two facets
    f1, f2 = facet[pair], facet[pair + 1]
    agree = forward[pair] != forward[pair + 1]            # run opposite ways: alike
    keep = f1 != f2
    f1, f2, agree = f1[keep], f2[keep], agree[keep]
    if agree.all():
        return tris
    n = len(t)
    # one breadth-first walk over all patches, from a root joined to a facet of each
    seeds = np.unique(connected_components(
        coo_matrix((np.ones(len(f1)), (f1, f2)), shape=(n, n)), directed=False)[1],
        return_index=True)[1]
    link = coo_matrix(
        (np.ones(2 * len(f1) + len(seeds)),
         (np.r_[f1, f2, np.full(len(seeds), n)], np.r_[f2, f1, seeds])),
        shape=(n + 1, n + 1)).tocsr()
    walk, before = breadth_first_order(link, n, directed=True)
    odd = coo_matrix((np.ones(2 * int((~agree).sum())),
                      (np.r_[f1[~agree], f2[~agree]], np.r_[f2[~agree], f1[~agree]])),
                     shape=(n + 1, n + 1)).tocsr()
    walk = walk[1:]
    turns = (np.asarray(odd[before[walk], walk]).ravel() > 0).tolist()
    state = [False] * (n + 1)
    for v, u, turn in zip(walk.tolist(), before[walk].tolist(), turns, strict=True):
        state[v] = state[u] ^ turn
    flip = np.asarray(state[:n], dtype=bool)
    out = tris.copy()
    turned = rows[flip]
    out[turned] = out[turned][:, [0, 2, 1]]
    return out


def _barycentric(p: np.ndarray, A: np.ndarray, B: np.ndarray,
                 C: np.ndarray) -> np.ndarray:
    """``(M, 3)`` weights of the points ``p`` (``(M, 3)``, in the plane of their
    triangle ``(A, B, C)``, each ``(M, 3)``); a degenerate triangle weighs its corners
    alike."""
    v0, v1, v2 = B - A, C - A, p - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denom = d00 * d11 - d01 * d01
    good = denom > 0.0
    safe = np.where(good, denom, 1.0)
    wb = np.where(good, (d11 * d20 - d01 * d21) / safe, 1.0 / 3.0)
    wc = np.where(good, (d00 * d21 - d01 * d20) / safe, 1.0 / 3.0)
    return np.column_stack([1.0 - wb - wc, wb, wc])


def _facet_frame(verts: np.ndarray):
    """``(A, B, C, unit normals)`` from an ``(F, 3, 3)`` vertex array.

    A degenerate facet (zero area) gets a zero normal rather than a division by
    zero: it can still own a closest *point*, and the sign it then carries is
    settled by :meth:`_MasterSurface._signed`'s tie rule, not by a nan.
    """
    A, B, C = verts[:, 0], verts[:, 1], verts[:, 2]
    normals = np.cross(B - A, C - A)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, nlen, out=np.zeros_like(normals), where=nlen != 0)
    return A, B, C, normals


class _MovingNodes:
    """``nid -> xyz`` during a morph: the nodes being morphed from an array, every
    other node from the model -- one at a time, or a table of them at once.

    ``index`` maps a morphed node id to its row of ``arr``; ``kept`` is a dict the
    resolvers of one morph share (it is their :attr:`token`), holding per id table
    the fixed coordinates and which of its rows are morphed, so that a table is
    read from the model once however often the positions change.
    """

    def __init__(self, graph, index: dict, arr: np.ndarray, kept: dict) -> None:
        self._graph, self._index, self._arr, self.token = graph, index, arr, kept

    def __call__(self, nid):
        i = self._index.get(int(nid))
        return self._arr[i] if i is not None else self._graph.node_coordinates(int(nid))

    def _table(self, ids):
        entry = self.token.get(id(ids))
        if entry is None or entry[0] is not ids:
            rows = np.fromiter((self._index.get(n, -1) for n in ids.tolist()),
                               dtype=np.int64, count=len(ids))
            at = np.flatnonzero(rows >= 0)
            entry = (ids, self._graph.node_coordinates_of(ids), at, rows[at])
            self.token[id(ids)] = entry
        return entry

    def still(self, ids) -> bool:
        """Whether none of ``ids`` is being morphed."""
        return not len(self._table(ids)[2])

    def many(self, ids) -> np.ndarray:
        _ids, base, at, rows = self._table(ids)
        if not len(at):
            return base
        out = base.copy()
        out[at] = self._arr[rows]
        return out


class _FrozenSurface:
    """A master surface whose vertices have been resolved once (see :meth:`freeze`).

    Holds the facet frame and, for a surface large enough to take the pruned path,
    caches the centroid k-d tree between queries -- the setup that
    :meth:`_MasterSurface.closest` otherwise repeats on every call.
    """

    def __init__(self, surface: _MasterSurface, A, B, C, normals) -> None:
        self.surface = surface
        self.A, self.B, self.C, self.normals = A, B, C, normals
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.A)

    def closest(self, points: np.ndarray, *, with_facet: bool = False,
                with_border: bool = False):
        """As :meth:`_MasterSurface.closest`, without the resolver."""
        return self.surface._query(points, self.A, self.B, self.C, self.normals,
                                   with_facet=with_facet, cache=self._cache,
                                   with_border=with_border)


class _MasterSurface:
    """A triangulated contact master surface for penetration queries.

    Built from a list of facets (shell elements / contact segments) as node-id
    triples (quads are split into two triangles). The vertex coordinates are
    supplied per query via a ``nid -> xyz`` resolver, so the surface follows the
    master nodes as *they* are morphed during the active-set loop.
    """

    def __init__(self, tri_nids: Sequence[Sequence[int]], orient=None) -> None:
        self.tri_nids = np.asarray(tri_nids, dtype=np.int64).reshape(-1, 3)
        #: ``(F,)`` per facet: ``+1`` when the free side is known to be the side the
        #: normal points to (a solid's free face), ``0`` when it is not (a shell or a
        #: contact segment, which can be entered from either side).
        self.orient = (np.zeros(len(self.tri_nids), dtype=np.int8) if orient is None
                       else np.asarray(orient, dtype=np.int8).reshape(-1))
        if len(self.orient) != len(self.tri_nids):
            raise ValueError("orient needs one entry per facet")
        self.tri_nids = _wound_alike(self.tri_nids, self.orient)
        self.node_ids = sorted_unique(self.tri_nids)
        # node id -> row: a searchsorted lookup into the (sorted) unique ids, rather
        # than a dict and a Python loop over every facet corner
        self._tri_idx = np.searchsorted(self.node_ids, self.tri_nids)
        self._at_corner = None                            # see _corner_facets()
        self._free = None                                 # see _free_borders()
        self._sheets = None                               # see sheets()
        self._kept = None                                 # see _frame()
        #: set by ``enforceContacts(thickness=True)``: the contact thickness of each
        #: facet, and of each slave node of the contact (aligned with its slave list)
        self.facet_thk: np.ndarray | None = None
        self.slave_thk: np.ndarray | None = None

    def __bool__(self) -> bool:
        return len(self.tri_nids) > 0

    def sheets(self) -> np.ndarray:
        """``(F,)`` the sheet each facet is on (built once): facets joined across
        edges that exactly two of them share.

        That is how far a winding can be carried (:func:`_wound_alike`), and so
        how far the sign of a distance means one side. An edge of three or more
        facets -- where the coats of two organs meet a third, a T-junction --
        joins nothing: the sheets on either side of it are wound each its own
        way, and so are sheets that do not touch at all. Joined through shared
        *nodes* a body model is one piece almost everywhere; that says nothing
        of its sides. The free faces of solids (``orient == 1``) are sheet -1:
        their normal is known to point out.
        """
        if self._sheets is None:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            label = np.full(len(self.tri_nids), -1, dtype=np.int64)
            rows = np.flatnonzero(self.orient == 0)
            if len(rows):
                t = self._tri_idx[rows]
                a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
                b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
                facet = np.tile(np.arange(len(t)), 3)
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                order = np.lexsort((hi, lo))
                lo, hi, facet = lo[order], hi[order], facet[order]
                first = np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])]
                start = np.flatnonzero(first)
                pair = start[np.diff(np.r_[start, len(lo)]) == 2]
                n = len(t)
                label[rows] = connected_components(coo_matrix(
                    (np.ones(len(pair), dtype=np.int8), (facet[pair], facet[pair + 1])),
                    shape=(n, n)), directed=False)[1]
            self._sheets = label
        return self._sheets

    def _vertices(self, resolve) -> np.ndarray:
        many = getattr(resolve, "many", None)             # a table at once, if it can
        coords = (many(self.node_ids) if many is not None else
                  np.asarray([resolve(int(n)) for n in self.node_ids], dtype=np.float64))
        return coords[self._tri_idx]                      # (F, 3, 3)

    def _frame(self, resolve):
        """``(A, B, C, normals, cache)`` under ``resolve``.

        A resolver that can say none of this surface's nodes moves (:class:`_MovingNodes`)
        gets the frame -- and, through ``cache``, the search trees -- built once and
        kept: the master of a body model's global contact is a hundred thousand
        nodes, and the morph asks for it dozens of times. ``cache`` is ``None`` for
        a surface that has to be read afresh.
        """
        still = getattr(resolve, "still", None)
        if still is None or not still(self.node_ids):
            return (*_facet_frame(self._vertices(resolve)), None)
        if self._kept is None or self._kept[0] is not resolve.token:
            self._kept = (resolve.token, self.freeze(resolve))
        frozen = self._kept[1]
        return frozen.A, frozen.B, frozen.C, frozen.normals, frozen._cache

    def freeze(self, resolve) -> _FrozenSurface:
        """Resolve the vertices once, for a surface that is not going to move.

        :meth:`closest` re-reads every vertex, rebuilds the facet normals and rebuilds
        the centroid k-d tree on *every* call, because ``enforceContacts``' master
        moves while the morph runs -- that is what the resolver is for. An obstacle
        held fixed for the whole run (the bone a
        :class:`~HBMToolbox.Tools.clearance.ClearanceProjector` keeps a ligament out
        of) should pay for that once instead of once per iteration. This does it, and
        the result answers any number of queries without touching the model again.
        """
        return _FrozenSurface(self, *_facet_frame(self._vertices(resolve)))

    def closest(self, points: np.ndarray, resolve, *, with_facet: bool = False,
                with_border: bool = False):
        """Closest surface point, signed distance and normal for each of ``points``.

        ``resolve`` maps a node id to its current ``(3,)`` coordinates. Returns
        ``(closest_xyz (M,3), signed_distance (M,), normal (M,3))``; the sign and the
        unit normal follow the side the triangle faces (right-hand rule over its
        nodes), so a positive distance is on the normal's side. With ``with_facet``
        a fourth element is appended: the ``(M,)`` row into :attr:`tri_nids` of the
        facet each point was measured against -- which is what lets a caller read a
        per-facet quantity (a contact thickness off its three corners, say) at the
        point it actually hit, rather than off the nearest master *node*.
        With ``with_border`` a last element is appended: the ``(M,)`` mask of the
        points whose closest point lies on the surface's *free border* (an edge of
        one facet only, see :meth:`_on_free_border`) or that see the surface
        edge-on (the line to the closest point less than 30 degrees off the facet).
        Such a point is not over the surface but beside it, and the sign of its
        distance says nothing: going round the rim of an open surface -- or past
        the fold of a band -- flips it without anything being crossed.

        For all but the smallest surfaces a centroid k-d tree prunes the search to
        the few triangles that *can* contain the closest point, instead of testing
        every facet against every point (the result is identical to brute force).

        Every call resolves the vertices afresh, so a moving master is followed. For
        one that does not move, :meth:`freeze` hands back an object that answers the
        same query without repeating any of that.
        """
        A, B, C, normals, cache = self._frame(resolve)
        return self._query(points, A, B, C, normals, with_facet=with_facet,
                           with_border=with_border, cache=cache)

    def keep_sheet(self, points, resolve, sheet, tol: float, cps, sd, nrm, facet):
        """The closest facets ``facet`` (with ``cps``, ``sd``, ``nrm`` from
        :meth:`closest`), each moved back onto sheet ``sheet`` of its point
        where a facet of that sheet is as near, to ``tol``.

        Where sheets meet -- a T-junction, three facets at one edge -- a point
        on the edge is at the same distance from all of them, and which one is
        the closest is rounding: a point sliding on one sheet at no gap would
        read the web hanging from the edge as its master, and slide down it.
        A tie is no reason to change sheets; only a facet of the other sheet
        that is nearer by more than ``tol`` is. The candidates are the facets
        of the point's sheet at the corners of its closest facet, which is
        where a tie at an edge or a corner has them. Returns new arrays.
        """
        cps, sd, nrm, facet = cps.copy(), sd.copy(), nrm.copy(), facet.copy()
        sheets = self.sheets()
        rows = np.flatnonzero(sheets[facet] != sheet)
        if not len(rows):
            return cps, sd, nrm, facet
        A, B, C, normals, _cache = self._frame(resolve)
        start, facets = self._corner_facets()
        for r in rows:
            cand = np.unique(np.concatenate(
                [facets[start[c]:start[c + 1]] for c in self._tri_idx[facet[r]]]))
            cand = cand[sheets[cand] == sheet[r]]
            if not len(cand):
                continue
            p = points[r]
            at = _closest_point_on_triangles(p, A[cand], B[cand], C[cand])
            gap = np.linalg.norm(p - at, axis=1)
            k = int(np.argmin(gap))
            if gap[k] > abs(sd[r]) + tol:
                continue
            f = int(cand[k])
            sign = 1.0 if np.dot(p - at[k], normals[f]) >= 0.0 else -1.0
            cps[r], sd[r], nrm[r], facet[r] = at[k], sign * gap[k], normals[f], f
        return cps, sd, nrm, facet

    def crossings(self, starts, ends, resolve, sides, tol: float, *,
                  with_facet: bool = False):
        """Which of the segments ``starts -> ends`` pass through a facet, from its free side.

        ``sides`` is each segment's free side relative to the facet normals (``+1`` /
        ``-1``): a crossing is a segment that starts on that side of a facet's plane
        (within ``tol``), ends beyond it by more than ``tol``, and meets the plane
        inside the triangle. This catches what a test of the end point alone cannot:
        a node that goes right through a thin solid and ends up "outside" again.

        Returns ``(hit (M,) bool, point (M,3), normal (M,3))``: for a hit segment, a
        vertex of the *first* facet it crosses and that facet's unit normal turned to
        the side the segment came from -- the plane a projection should use. Rows of
        segments that hit nothing are zero. With ``with_facet`` a fourth element is
        appended: the ``(M,)`` row into :attr:`tri_nids` of that first facet (``-1``
        where nothing is hit).

        Candidates come from centroid k-d trees tiered by reach (:func:`_prune_tiers`)
        queried at the segment's half-length plus the tier's reach, so only the few
        facets near each segment reach the exact test.
        """
        starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
        sides = np.asarray(sides, dtype=np.float64).reshape(-1)
        m = len(starts)
        hit = np.zeros(m, dtype=bool)
        point = np.zeros((m, 3))
        normal = np.zeros((m, 3))
        crossed = np.full(m, -1, dtype=np.int64)
        out = (hit, point, normal, crossed) if with_facet else (hit, point, normal)
        if m == 0 or not len(self.tri_nids):
            return out
        A, B, C, normals, cache = self._frame(resolve)
        lo = np.minimum(np.minimum(A, B), C).min(0) - tol
        hi = np.maximum(np.maximum(A, B), C).max(0) + tol
        live = np.nonzero(
            (np.linalg.norm(ends - starts, axis=1) > 0.0)
            & np.all(np.maximum(starts, ends) >= lo, axis=1)
            & np.all(np.minimum(starts, ends) <= hi, axis=1))[0]
        if not len(live):
            return out
        if cache is not None and "tiers" in cache:
            tiers = cache["tiers"]
        else:
            centroids = (A + B + C) / 3.0
            reach = np.sqrt(np.maximum(((A - centroids) ** 2).sum(1),
                                       np.maximum(((B - centroids) ** 2).sum(1),
                                                  ((C - centroids) ** 2).sum(1))))
            tiers = _prune_tiers(centroids, reach)
            if cache is not None:
                cache.update(centroids=centroids, reach=reach, tiers=tiers)
        found = []                                   # (segment, t, facet) per crossing
        for chunk in range(0, len(live), _SEGMENT_CHUNK):
            seg = live[chunk:chunk + _SEGMENT_CHUNK]
            a, b = starts[seg], ends[seg]
            half = 0.5 * np.linalg.norm(b - a, axis=1)
            for tier in tiers:
                near = tier.tree.query_ball_point(0.5 * (a + b), half + tier.reach_max
                                                  + 1e-9 * (1.0 + tier.reach_max),
                                                  return_sorted=False)
                counts = np.fromiter((len(x) for x in near), dtype=np.int64, count=len(near))
                if not counts.sum():
                    continue
                fac = np.concatenate([np.asarray(x, dtype=np.int64) for x in near])
                if tier.rows is not None:
                    fac = tier.rows[fac]
                row = np.repeat(np.arange(len(seg)), counts)
                found.append(self._segment_hits(
                    seg[row], fac, starts, ends, sides, A, B, C, normals, tol))
        found = [f for f in found if len(f[0])]
        if not found:
            return out
        seg_all = np.concatenate([f[0] for f in found])
        t_all = np.concatenate([f[1] for f in found])
        fac_all = np.concatenate([f[2] for f in found])
        order = np.lexsort((t_all, seg_all))               # earliest crossing first
        seg_all, fac_all = seg_all[order], fac_all[order]
        first = np.ones(len(seg_all), dtype=bool)
        first[1:] = seg_all[1:] != seg_all[:-1]
        seg_all, fac_all = seg_all[first], fac_all[first]
        hit[seg_all] = True
        point[seg_all] = A[fac_all]
        normal[seg_all] = sides[seg_all, None] * normals[fac_all]
        crossed[seg_all] = fac_all
        return out

    @staticmethod
    def _segment_hits(seg, fac, starts, ends, sides, A, B, C, normals, tol):
        """The exact segment-triangle test for the candidate pairs ``(seg, fac)``.

        Returns ``(segment, t, facet)`` of the pairs that cross (``t`` the fraction
        along the segment where its plane is met).
        """
        a, b = starts[seg], ends[seg]
        sn = sides[seg, None] * normals[fac]
        d_a = ((a - A[fac]) * sn).sum(1)
        d_b = ((b - A[fac]) * sn).sum(1)
        ok = (d_a >= -tol) & (d_b < -tol)
        seg, fac, a, b, d_a, d_b = seg[ok], fac[ok], a[ok], b[ok], d_a[ok], d_b[ok]
        t = np.maximum(d_a, 0.0) / (d_a - d_b)
        p = a + t[:, None] * (b - a)
        v0, v1, v2 = B[fac] - A[fac], C[fac] - A[fac], p - A[fac]
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        denom = d00 * d11 - d01 * d01
        good = denom > 0.0
        safe = np.where(good, denom, 1.0)
        v = (d11 * d20 - d01 * d21) / safe
        w = (d00 * d21 - d01 * d20) / safe
        eps = 1e-9
        inside = good & (v >= -eps) & (w >= -eps) & (v + w <= 1.0 + eps)
        return seg[inside], t[inside], fac[inside]

    def _query(self, points, A, B, C, normals, *, with_facet: bool, cache=None,
               with_border: bool = False):
        """Dispatch one closest-facet query over already-resolved vertices."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(points) == 0:
            out = (points.copy(), np.empty(0), points.copy(),
                   np.empty(0, dtype=np.int64))
            border = np.empty(0, dtype=bool)
        else:
            out = (self._closest_brute(points, A, B, C, normals)
                   if len(A) <= _BRUTE_FACES
                   else self._closest_pruned(points, A, B, C, normals, cache=cache))
            border = None
            if with_border:
                # ... and a point that sees its facet edge-on (the closest point on
                # an edge, the line to it nearly in the facet) is beside the
                # surface as well: the sign of so flat a look is rounding, and
                # turns without anything being crossed. A point *on* the facet
                # has no look at it: its distance and the angle of it are both
                # rounding, and which of them is the larger decides nothing.
                diff = points - out[0]
                facing = np.abs((diff * out[2]).sum(1))
                idx = out[3]
                size = np.sqrt(np.maximum.reduce(
                    [((B[idx] - A[idx]) ** 2).sum(1), ((C[idx] - B[idx]) ** 2).sum(1),
                     ((A[idx] - C[idx]) ** 2).sum(1)]))
                away = np.abs(out[1]) > 1e-9 * size
                border = (self._on_free_border(out[0], idx, A, B, C)
                          | (away & (facing < 0.5 * np.abs(out[1]))))
        out = out if with_facet else out[:3]
        return (*out, border) if with_border else out

    def _free_borders(self):
        """``(free edge (F, 3), border corner (N,))``, built once: the edges
        ``(1-2, 2-3, 3-1)`` of each facet that no other facet uses, and the corner
        rows such an edge ends at. A closed surface (a solid's skin) has none."""
        if self._free is None:
            t = self._tri_idx
            edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]),
                            axis=1)
            key = edges[:, 0] * (len(self.node_ids) + 1) + edges[:, 1]
            _u, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
            free = counts[inverse.ravel()] == 1
            corner = np.zeros(len(self.node_ids), dtype=bool)
            corner[edges[free].ravel()] = True
            self._free = (free.reshape(3, -1).T.copy(), corner)
        return self._free

    def _on_free_border(self, cps, idx, A, B, C) -> np.ndarray:
        """Which closest points ``cps`` (on facets ``idx``) lie on the free border."""
        free, corner = self._free_borders()
        out = np.zeros(len(idx), dtype=bool)
        if not corner.any():
            return out
        verts = (A[idx], B[idx], C[idx])
        size = np.sqrt(np.maximum.reduce([((verts[(k + 1) % 3] - verts[k]) ** 2).sum(1)
                                          for k in range(3)]))
        for k in range(3):
            u, v = verts[k], verts[(k + 1) % 3]
            off = np.linalg.norm(np.cross(v - u, cps - u), axis=1)
            out |= free[idx, k] & (off <= 1e-9 * size * np.linalg.norm(v - u, axis=1))
            at = np.linalg.norm(cps - u, axis=1) <= 1e-9 * size
            out |= at & corner[self._tri_idx[idx, k]]
        return out

    def _signed(self, points, cps, idx, normals, A, B, C):
        """Assemble (xyz, signed-distance, normal, facet) once the closest facet
        ``idx`` of each point is known. ``cps`` is each point's closest surface point.

        The facet row rides along for :meth:`closest`'s ``with_facet``; the callers
        that do not ask for it drop it there, so the private paths stay one shape.

        A closest point on an edge or a corner belongs to every facet that meets
        there, and they do not agree on the side: off a sharp edge a point outside
        the solid is behind the plane of one of the two faces. The facet the point
        faces most squarely decides (:meth:`_squarest`), and its normal is the one
        returned.
        """
        idx = self._squarest(points, cps, idx, normals, A, B, C)
        diff = points - cps
        nrm = normals[idx]
        dist = np.sqrt((diff * diff).sum(1))
        sign = np.sign((diff * nrm).sum(1))
        sign[sign == 0.0] = 1.0
        return cps, sign * dist, nrm, idx

    def _corner_facets(self):
        """``(start, facets)``: the facets at each corner row, as a CSR pair (built once)."""
        if self._at_corner is None:
            corner = self._tri_idx.ravel()
            order = np.argsort(corner, kind="stable")
            start = np.searchsorted(corner[order], np.arange(len(self.node_ids) + 1))
            self._at_corner = (start, order // 3)
        return self._at_corner

    def _squarest(self, points, cps, idx, normals, A, B, C):
        """``idx`` with every point whose closest point lies on the border of its
        facet moved to the facet, among those as near, that it faces most squarely.

        Which facet owns a closest point on a shared edge or corner is an accident
        of numbering, and the sign of the distance must not be: with the lowest
        facet as the owner, 147 of 6000 points around a 20 degree wedge read as
        inside it from outside. The facets as near (to a rounding error) are all
        at the closest point, so they are among those sharing a corner with the
        owner; of them the one with the largest ``|normal . direction|`` is the one
        whose side is the surface's there. Equal ones stay with the lowest facet.
        """
        if not len(idx) or len(A) < 2:
            return idx
        a, b, c = A[idx], B[idx], C[idx]
        size = np.sqrt(np.maximum.reduce([((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1),
                                          ((a - c) ** 2).sum(1)]))
        border = np.zeros(len(idx), dtype=bool)
        for u, v in ((a, b), (b, c), (c, a)):
            off = np.linalg.norm(np.cross(v - u, cps - u), axis=1)
            border |= off <= 1e-9 * size * np.linalg.norm(v - u, axis=1)
        diff = points - cps
        dist = np.sqrt((diff * diff).sum(1))
        rows = np.flatnonzero(border & (dist > 0.0))
        if not len(rows):
            return idx
        start, facets = self._corner_facets()
        corners = self._tri_idx[idx[rows]]                           # (R, 3)
        count = start[corners + 1] - start[corners]                  # (R, 3)
        total = count.sum(axis=1)
        pt = np.repeat(rows, total)
        first = np.repeat(start[corners].ravel(), count.ravel())
        within = np.arange(len(first)) - np.repeat(
            np.cumsum(count.ravel()) - count.ravel(), count.ravel())
        cand = facets[first + within]
        p = points[pt]
        to = p - _closest_point_on_triangles(p, A[cand], B[cand], C[cand])
        gap = np.sqrt((to * to).sum(1))
        tied = gap <= dist[pt] * (1.0 + 1e-9) + 1e-12 * size[pt]
        pt, cand, to, gap = pt[tied], cand[tied], to[tied], gap[tied]
        facing = np.abs((to * normals[cand]).sum(1)) / np.maximum(gap, 1e-300)
        # per point: the squarest, then the lowest facet (to a rounding error, so
        # that two facets in one plane keep the order they had)
        order = np.lexsort((cand, -np.round(facing, 9), pt))
        lead = np.ones(len(order), dtype=bool)
        lead[1:] = pt[order][1:] != pt[order][:-1]
        out = idx.copy()
        out[pt[order][lead]] = cand[order][lead]
        return out

    def _closest_brute(self, points, A, B, C, normals):
        """Exact closest facet per point: every (point, facet) pair, no pruning.

        Evaluated in batches of pairs rather than one numpy call per *point* -- for
        the small surfaces this path is chosen for, that per-call overhead was the
        whole cost. Batching keeps the pair arrays bounded, so a surface just under
        the k-d tree threshold and a large point set cannot blow up the memory.

        Ties go to the lowest facet index, as in :meth:`_closest_pruned`, so a point
        over a shared edge picks the same facet (and normal) on either path.
        """
        n_faces = len(A)
        out_xyz = np.empty_like(points)
        out_idx = np.empty(len(points), dtype=np.int64)
        step = max(1, _PAIR_BATCH // max(n_faces, 1))
        face = np.arange(n_faces)
        for lo in range(0, len(points), step):
            batch = points[lo:lo + step]
            pt_idx = np.repeat(np.arange(len(batch)), n_faces)
            tr_idx = np.tile(face, len(batch))
            cps = _closest_point_on_triangles(batch[pt_idx], A[tr_idx], B[tr_idx],
                                              C[tr_idx])
            d2 = ((batch[pt_idx] - cps) ** 2).sum(1).reshape(len(batch), n_faces)
            j = d2.argmin(axis=1)
            out_xyz[lo:lo + len(batch)] = cps.reshape(len(batch), n_faces, 3)[
                np.arange(len(batch)), j]
            out_idx[lo:lo + len(batch)] = j
        return self._signed(points, out_xyz, out_idx, normals, A, B, C)

    def _closest_pruned(self, points, A, B, C, normals, cache=None):
        """Exact closest facet per point, via centroid k-d trees tiered by reach.

        A triangle can only own a point's closest surface point if its centroid lies
        within ``d_ub + reach_j`` of the point, where ``d_ub`` is the distance to the
        closest point on the *nearest-centroid* facet (an upper bound on the true
        distance) and ``reach_j`` is that facet's own centroid->vertex distance. A
        ball query of that radius therefore returns every candidate, and the exact
        closest among them equals the brute-force result.

        The trouble is that one tree can only be queried at one radius, so it has to
        use the largest reach over the whole surface -- and a few coarse facets then
        set the radius every point pays. On a solid obstacle the flat side and bottom
        faces are an order of magnitude coarser than the domed top that is actually
        being approached. Two things fix that, both exact:

        * **tiered trees** (:func:`_prune_tiers`) put the coarse facets in their own,
          much smaller tree, so the fine majority is searched at a radius that suits
          it. On ``benchmarks/clearance_profile.py`` -- 33k bone facets against
          6.3k ligament nodes -- 5.7M candidates come back from one tree and 459k
          from two, and the query itself is 2.1x faster.
        * **a per-facet lower bound** on what survives the query,
          ``||p - centroid_j|| - reach_j <= d_ub``, is the nearest facet ``j`` could
          possibly come; one that cannot reach ``d_ub`` cannot own the answer.

        Neither can discard the true closest facet: its lower bound is no larger than
        the distance it achieves, which is no larger than ``d_ub``. Ties are settled
        as :meth:`_closest_brute` settles them, on the lowest *global* facet index, so
        the two paths pick the same facet and the same normal on a shared edge.

        Points are handled in batches, and each batch carries the best found so far
        as an extra candidate, so the pair arrays stay bounded however many candidates
        a point has and however many tiers it is answered from.

        ``cache`` is a dict a caller that will query the *same* vertices again can
        hand in (:class:`_FrozenSurface` does), to keep the centroids, the reaches and
        the trees across calls. Without it they are rebuilt each time, which is what a
        moving master needs.
        """
        if cache is not None and "tiers" in cache:
            centroids, reach, tiers = cache["centroids"], cache["reach"], cache["tiers"]
        else:
            centroids = (A + B + C) / 3.0
            reach = np.sqrt(np.maximum.reduce([
                ((A - centroids) ** 2).sum(1),
                ((B - centroids) ** 2).sum(1),
                ((C - centroids) ** 2).sum(1)]))
            tiers = _prune_tiers(centroids, reach)
            if cache is not None:
                cache.update(centroids=centroids, reach=reach, tiers=tiers)

        # Upper bound: the exact closest on each point's nearest-centroid facet,
        # taken from the tier holding the finest facets (the first one).
        _, j_local = tiers[0].tree.query(points, k=1, workers=-1)
        j0 = tiers[0].rows[j_local] if tiers[0].rows is not None else j_local
        cp0 = _closest_point_on_triangles(points, A[j0], B[j0], C[j0])
        best_d2 = ((points - cp0) ** 2).sum(1)
        d_ub = np.sqrt(best_d2)
        out_xyz = cp0.copy()
        out_idx = j0.astype(np.int64)

        for tier in tiers:
            radius = d_ub + tier.reach_max
            for lo in range(0, len(points), _QUERY_POINTS):
                hi = min(lo + _QUERY_POINTS, len(points))
                cand = tier.tree.query_ball_point(points[lo:hi], radius[lo:hi],
                                                  workers=-1)
                counts = np.fromiter((len(c) for c in cand), dtype=np.int64,
                                     count=len(cand))
                total = int(counts.sum())
                if not total:
                    continue
                flat = np.fromiter(itertools.chain.from_iterable(cand),
                                   dtype=np.int64, count=total)
                if tier.rows is not None:
                    flat = tier.rows[flat]
                bounds = np.concatenate([[0], np.cumsum(counts)])
                # Sub-batch by *points*, so a point's candidates never straddle two
                # batches. The width follows this chunk's own candidate density, the
                # only honest estimate of how wide the pair arrays will get.
                per = max(1, int(_PAIR_BATCH // max(counts.mean(), 1.0)))
                for a in range(0, len(counts), per):
                    b = min(a + per, len(counts))
                    pt_idx = np.repeat(np.arange(lo + a, lo + b), counts[a:b])
                    tr_idx = flat[bounds[a]:bounds[b]]
                    if not len(pt_idx):
                        continue
                    # the per-facet bound, before any triangle maths is paid for
                    near = points[pt_idx] - centroids[tr_idx]
                    keep = np.sqrt((near * near).sum(1)) - reach[tr_idx] <= d_ub[pt_idx]
                    pt_idx, tr_idx = pt_idx[keep], tr_idx[keep]
                    if not len(pt_idx):
                        continue
                    cps = _closest_point_on_triangles(points[pt_idx], A[tr_idx],
                                                      B[tr_idx], C[tr_idx])
                    d2 = ((points[pt_idx] - cps) ** 2).sum(1)
                    self._keep_best(pt_idx, tr_idx, cps, d2,
                                    out_xyz, out_idx, best_d2)
        return self._signed(points, out_xyz, out_idx, normals, A, B, C)

    @staticmethod
    def _keep_best(pt_idx, tr_idx, cps, d2, out_xyz, out_idx, best_d2) -> None:
        """Fold a batch of candidates into the running best, one row per point.

        The standing best rides along as an extra candidate per point, so a later
        batch or tier can only improve on it, never overwrite it with something
        worse. Ordering by ``(distance, facet)`` and writing the best last makes
        numpy's fancy assignment keep it -- and puts ties on the lowest facet index,
        which is what :meth:`_closest_brute`'s ``argmin`` does.
        """
        touched = sorted_unique(pt_idx)
        pt_all = np.concatenate([pt_idx, touched])
        tr_all = np.concatenate([tr_idx, out_idx[touched]])
        cps_all = np.concatenate([cps, out_xyz[touched]])
        d2_all = np.concatenate([d2, best_d2[touched]])
        order = np.lexsort((tr_all, d2_all))[::-1]
        out_xyz[pt_all[order]] = cps_all[order]
        out_idx[pt_all[order]] = tr_all[order]
        best_d2[pt_all[order]] = d2_all[order]
class _EdgeGraphMetric:
    """Shortest-path-along-element-edges ("edge graph") distance over a fixed mesh.

    The mesh nodes are graph vertices and the element edges *and in-element diagonals*
    are graph edges weighted by their reference length (see :data:`_EDGE_TEMPLATES` for
    why the diagonals matter). This is the opt-in alternative to the straight-line
    kernel distance: it follows the mesh, so points on either side of a slot/notch are
    far apart even when close in space. Built once on the reference (initial)
    configuration, then reused for every solve and evaluation.

    Points off the mesh nodes
    -------------------------
    A mesh node is a graph vertex, so the distance between two of them is simply the
    Dijkstra path -- and in the ordinary morph every control point and every moved
    node is one. A point that is *not* a node (a tied contact's master, an active-set
    anchor, an arbitrary probe) has to be attached to the mesh first, and how that is
    done decides whether the distance is a usable function at all.

    Attaching it to the single nearest node is not. The nearest node changes abruptly
    halfway between two of them, so the distance jumps by up to a full edge length as
    a point crosses that line -- and can then *fall* as the point keeps moving away
    from the source. A kernel built on it is discontinuous in the same places.

    So a point is attached to its nearest node **and to that node's graph
    neighbours**, taking whichever entry gives the shortest total::

        d(q, x) = min   ( |q - n| + g(n, m) + |m - x| )
                 n in C(q)
                 m in C(x)

    The handover is now continuous: when the nearest node switches from ``n`` to
    ``m``, both were already candidates on either side of the line, so no term
    appears or vanishes. Two properties make this safe rather than merely smoother.
    Every candidate is graph-adjacent to the nearest node, so an attachment can never
    tunnel to a component the mesh does not connect -- a slot stays a slot, which is
    the entire point of the metric. And because a graph edge weighs exactly its own
    Euclidean length, ``|q - n| + g(n, ...)`` can never beat ``g(q, ...)`` when ``q``
    *is* the node ``n``: for a point on a mesh node the extra candidates provably
    cannot win, so the ordinary morph is unaffected, to the last bit.

    Pairs the mesh does not connect
    -------------------------------
    A mesh is very often not one piece. The graph joins elements that *share a node*,
    and a human body model mostly does not: flesh is held to bone by tied contacts,
    and every example model shipped here has between 2 and 18 edge-connected
    components. Between two of them the shortest path is genuinely infinite, and
    ``K(r) = r`` has nowhere to put that -- the covariance *grows* with distance, so
    there is no value meaning "these two do not influence each other". The pair has
    to be given a length or the solve is not a solve.

    ``disconnected`` says which:

    * ``euclidean`` -- measure that pair by the straight line. Through the mesh where
      there is mesh, across the gap where there is not; it degrades to exactly what
      the default Euclidean kernel would have said, never to something worse, and it
      is what lets the metric be used on a whole model at all.
    * ``raise`` (the default) -- refuse. Right when the parts were *chosen*, as they
      are for a morph: a disconnected kriged region is then a mistake in the choice,
      and saying so beats quietly measuring through the air.

    Neither is a repair. A bridge between the components would be worse than both:
    joined at their nearest node pair, an arm folded against a chest gets a
    millimetre-long edge exactly where the two touch, which is the influence across a
    gap the metric exists to prevent. What the fallback does *not* do is hide itself
    -- :attr:`gap_fraction` is the share of measured pairs that took it, and a large
    one means this model's graph had little to say and the sweeps were paid for
    nothing.
    """

    def __init__(self, node_ids: np.ndarray, coords: np.ndarray,
                 edges: np.ndarray, disconnected: str = "raise") -> None:
        from scipy.sparse import csr_matrix

        if disconnected not in ("euclidean", "raise"):
            raise ValueError(
                f"unknown disconnected policy {disconnected!r}; "
                "choose 'euclidean' (measure such a pair by the straight line) "
                "or 'raise'")
        self.disconnected = disconnected

        self.node_ids = np.asarray(node_ids, dtype=np.int64)
        self.coords = np.asarray(coords, dtype=np.float64)
        v = len(self.coords)
        # Collapse each undirected edge to one entry: a shell edge is shared by two
        # elements, so it is added twice, and csr_matrix *sums* duplicates -- which
        # would double that edge's weight and distort every distance through it.
        i, j = edges[:, 0], edges[:, 1]
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        _, uniq = np.unique(lo.astype(np.int64) * v + hi, return_index=True)
        i, j = lo[uniq], hi[uniq]
        w = np.sqrt(((self.coords[i] - self.coords[j]) ** 2).sum(1))
        self._graph = csr_matrix((w, (i, j)), shape=(v, v))
        self._tree = None                            # k-d tree, built lazily on demand
        self._adj = None                             # symmetric adjacency, likewise
        # The lazily built pieces below (k-d tree, adjacency, components, and above
        # all the Dijkstra cache) are shared by every thread evaluating a row block.
        # Without the lock each of them would race to build the same thing -- for
        # the cache that means running the whole shortest-path sweep once per
        # thread, which is the one cost the cache exists to pay only once.
        self._lock = threading.RLock()
        self._components = None                      # (count, labels), on first use
        self._gap_pairs = 0                          # pairs measured across a gap ...
        self._measured = 0                           # ... out of this many
        self._cache_key: bytes | None = None         # last source set (its coordinates)
        self._cache_rows: np.ndarray | None = None   # its rows (len(x), V + extras)
        self._cache_cols: np.ndarray | None = None   # which vertex each source is

    @property
    def kdtree(self):
        """The node-coordinate k-d tree (built on first use; only ``distance`` needs
        it -- ``node_path`` looks nodes up by id, so a path query never pays for it)."""
        with self._lock:
            if self._tree is None:
                from scipy.spatial import cKDTree
                self._tree = cKDTree(self.coords)
            return self._tree

    @classmethod
    def from_deck(cls, deck: Deck, parts: Sequence[int],
                  log: Callable[[str], None] | None = None,
                  reference: tuple[np.ndarray, np.ndarray] | None = None,
                  disconnected: str = "raise") -> _EdgeGraphMetric:
        """Build the edge graph over the elements of ``parts``.

        Vertices are the parts' mesh nodes; graph edges are the element edges *and*
        its interior diagonals (a shell's ring plus its two quad diagonals, a solid's
        12 hex edges plus its 12 face and 4 body diagonals, a beam's axis), each
        weighted by its reference length. The diagonals are what keep the metric from
        measuring the mesh's line directions instead of its geometry --
        :data:`_EDGE_TEMPLATES` has the numbers.
        Collapsed / unused (zero) connectivity slots are dropped.

        ``disconnected`` is what to do about a pair the graph cannot connect (see the
        class docstring); the component count is reported through ``log`` either way,
        because it is the number that says whether this metric can do anything for
        this model.

        ``reference``, when given, is ``(node_ids, xyz)``: the coordinates to weigh
        the graph by, in place of the deck's current ones for those ids. It is what
        makes the metric usable on a deck that has already been moved -- the graph
        must stand in the same configuration the control points and the queried nodes
        are measured in, or a control point that *is* a mesh node no longer sits on
        its own vertex and gets attached to whichever node the moved mesh has put
        nearest instead. Ids the pair does not mention keep their deck coordinates.
        """
        from ..DynaParser.keywords.element import _ElementKeyword

        def note(msg: str) -> None:
            if log is not None:
                log(msg)

        if not parts:
            raise ValueError("the edge graph needs at least one part")
        wanted = np.array(sorted(int(p) for p in parts), dtype=np.int64)
        note(f"  edge graph: scanning elements of {len(wanted)} part(s) ...")
        cols_a: list[np.ndarray] = []
        cols_b: list[np.ndarray] = []
        for kw in deck.keywords:
            template = _EDGE_TEMPLATES.get(type(kw).__name__)
            if template is None or not (isinstance(kw, _ElementKeyword) and len(kw.table)):
                continue
            mask = in_sorted(kw.table.column("pid"), wanted)
            if not mask.any():
                continue
            conn = kw.connectivity[mask]                 # (m, ncols) node ids
            for a, b in template:
                if a < conn.shape[1] and b < conn.shape[1]:
                    cols_a.append(conn[:, a])
                    cols_b.append(conn[:, b])
        if not cols_a:
            raise ValueError(
                f"edge graph: parts {[int(p) for p in wanted]} have no edged elements "
                "(shells, solids or beams)")
        a = np.concatenate(cols_a)
        b = np.concatenate(cols_b)
        keep = (a != 0) & (b != 0) & (a != b)            # drop collapsed / unused
        a, b = a[keep], b[keep]
        node_ids = sorted_unique(np.concatenate([a, b]))
        note(f"  edge graph: {len(node_ids)} node(s), {len(a)} raw edge(s); "
             "looking up coordinates ...")

        # Vectorised coordinate lookup: index the whole-model coordinate table by id
        # (a per-node graph.node_coordinates() loop is the slow path on big models).
        all_ids, all_xyz = deck.geometry.node_coordinate_table()
        order = np.argsort(all_ids, kind="stable")
        all_ids_sorted = all_ids[order]
        pos = np.searchsorted(all_ids_sorted, node_ids)
        missing = (pos >= len(all_ids_sorted)) | (all_ids_sorted[np.minimum(
            pos, len(all_ids_sorted) - 1)] != node_ids)
        if missing.any():
            raise ValueError(
                f"edge graph: {int(missing.sum())} element node id(s) have no *NODE "
                f"definition (e.g. {int(node_ids[missing][0])})")
        # order[pos], not all_xyz[order][pos]: the latter permutes the whole
        # model's coordinate table into a new array just to take the graph's rows.
        coords = all_xyz[order[pos]]
        if reference is not None and len(reference[0]):
            ref_ids, ref_xyz = (np.asarray(reference[0], dtype=np.int64),
                                np.asarray(reference[1], dtype=np.float64))
            ref_order = np.argsort(ref_ids, kind="stable")
            ref_sorted = ref_ids[ref_order]
            at = np.searchsorted(ref_sorted, node_ids)
            hit = (at < len(ref_sorted)) & (
                ref_sorted[np.minimum(at, len(ref_sorted) - 1)] == node_ids)
            coords[hit] = ref_xyz[ref_order[at[hit]]]
            note(f"  edge graph: {int(hit.sum())} of {len(node_ids)} node(s) weighed "
                 "by the reference configuration")
        edges = np.column_stack([np.searchsorted(node_ids, a),
                                 np.searchsorted(node_ids, b)])
        note(f"  edge graph: assembling graph over {len(node_ids)} node(s) ...")
        metric = cls(node_ids, coords, edges, disconnected)
        count, labels = metric.components
        if count > 1:
            largest = np.bincount(labels).max()
            across = ("measured by the straight line" if disconnected == "euclidean"
                      else "an error")
            note(f"  edge graph: {count} disconnected piece(s), the largest holding "
                 f"{largest} of {len(node_ids)} node(s) "
                 f"({100.0 * largest / len(node_ids):.0f}%); "
                 f"pairs across a gap are {across}")
        return metric

    def _node_index(self, nid: int) -> int:
        """The graph vertex index of model node ``nid`` (else a clear error)."""
        i = int(np.searchsorted(self.node_ids, int(nid)))
        if i >= len(self.node_ids) or int(self.node_ids[i]) != int(nid):
            raise ValueError(
                f"node {int(nid)} is not in the edge graph (not on the chosen parts)")
        return i

    def node_path(self, node_a: int, node_b: int) -> tuple[np.ndarray, float]:
        """The shortest edge path between two model node ids.

        Returns ``(node_ids, distance)`` -- the ordered model node ids from ``node_a``
        to ``node_b`` through the mesh, and the total path length. Raises if the two
        nodes are in different (edge-)connected components.
        """
        from scipy.sparse.csgraph import dijkstra

        ia, ib = self._node_index(node_a), self._node_index(node_b)
        dist, pred = dijkstra(self._graph, directed=False, indices=ia,
                              return_predecessors=True)
        if not np.isfinite(dist[ib]):
            raise ValueError(
                f"no edge path between nodes {int(node_a)} and {int(node_b)} -- they "
                "are in disconnected parts of the mesh")
        chain = [ib]
        while chain[-1] != ia:
            chain.append(int(pred[chain[-1]]))
        chain.reverse()
        return self.node_ids[chain], float(dist[ib])

    def distance_from_nodes(self, source_nodes: Sequence[int]) -> np.ndarray:
        """Geodesic distance from a *set* of source nodes to every graph vertex.

        Returns a ``(len(self.node_ids),)`` array, aligned with :attr:`node_ids`,
        holding each node's shortest edge-path distance to the *nearest* of
        ``source_nodes`` (0 at the sources themselves, ``inf`` in a component none
        of them reaches -- an unreachable node is not a distant one, and the caller
        has to decide which it wants).

        This is one multi-source sweep (scipy's ``min_only``), not one sweep per
        source: the cost is a single Dijkstra over the graph regardless of how many
        sources are given. :meth:`node_path` answers a different question (the route
        between two named nodes) and :meth:`distance` a third (the full pairwise
        matrix a kriging kernel needs); neither collapses to this one cheaply.
        """
        from scipy.sparse.csgraph import dijkstra

        src = sorted_unique([self._node_index(n) for n in source_nodes])
        if not len(src):
            raise ValueError("distance_from_nodes needs at least one source node")
        return dijkstra(self._graph, directed=False, indices=src, min_only=True)

    @property
    def adjacency(self):
        """Symmetric CSR adjacency of the graph (built on first use).

        ``self._graph`` holds each undirected edge once, in its upper triangle --
        enough for Dijkstra, which is told the graph is undirected, but not for
        looking a node's neighbours up. Only the off-node attachment needs those, so
        the symmetric copy is not paid for by a morph that never leaves the nodes.
        """
        with self._lock:
            if self._adj is None:
                self._adj = (self._graph + self._graph.T).tocsr()
            return self._adj

    def _attach(self, pts: np.ndarray):
        """How each of ``pts`` connects to the mesh.

        Returns ``(idx, offset, cand, hop)``: the nearest graph node and the distance
        to it, plus -- for the points that do *not* sit on a node -- the candidate
        entry nodes (nearest node first, then its graph neighbours) as a ``(P, D)``
        array padded with ``-1``, and the Euclidean hop to each as ``(P, D)`` padded
        with ``inf``. Points that sit on a node need no candidates (see the class
        docstring: they provably cannot be improved on), so they are not in ``cand``.
        """
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        offset, idx = self.kdtree.query(pts, workers=-1)
        loose = np.flatnonzero(offset > 0.0)
        if not len(loose):
            return idx, offset, np.empty((0, 0), np.int64), np.empty((0, 0))
        adj = self.adjacency
        near = idx[loose]
        starts, ends = adj.indptr[near], adj.indptr[near + 1]
        degree = ends - starts
        width = int(degree.max()) + 1                 # + the nearest node itself
        cand = np.full((len(loose), width), -1, dtype=np.int64)
        cand[:, 0] = near
        slot = np.arange(width - 1)
        fill = slot[None, :] < degree[:, None]
        # gather each node's neighbour block into its padded row in one shot
        take = starts[:, None] + slot[None, :]
        cand[:, 1:][fill] = adj.indices[take[fill]]
        hop = np.where(cand >= 0,
                       np.sqrt(((pts[loose][:, None, :]
                                 - self.coords[np.maximum(cand, 0)]) ** 2).sum(2)),
                       np.inf)
        return idx, offset, cand, hop

    def _source_rows(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, bytes]:
        """``(rows, columns, key)`` for the source points ``x``.

        ``rows`` is ``(len(x), V + P)``: the shortest-path distance from each source
        to every graph node, and to each of the ``P`` extra vertices the off-node
        sources are attached by. ``columns`` says which vertex each source *is*, so
        ``rows[i, columns[j]]`` is the exact source-to-source distance. Cached, so the
        repeated per-chunk kernel calls of one evaluation solve Dijkstra only once.

        A source on a mesh node is that node's Dijkstra row. An off-node source is
        joined to the graph as an extra vertex wired to its entry nodes, so its row is
        ``min_m(|x - m| + g(m, n))`` -- the same attachment the query side applies,
        which is what keeps the distance symmetric and the kernel matrix with it.

        The key is handed back rather than left to be read off ``self`` afterwards:
        several threads evaluate row blocks against the same sources, and a caller
        that re-read the attribute could see one another thread had already replaced.
        Holding the lock across the sweep is the point of it -- the threads that
        arrive second wait and then find the cache warm, instead of each running the
        whole thing again.
        """
        from scipy.sparse.csgraph import dijkstra

        x = np.asarray(x, dtype=np.float64).reshape(-1, 3)
        key = np.ascontiguousarray(x).tobytes()
        with self._lock:
            if key == self._cache_key:
                return self._cache_rows, self._cache_cols, key
            idx, offset, cand, hop = self._attach(x)
            v = len(self.coords)
            loose = np.flatnonzero(offset > 0.0)
            cols = idx.astype(np.int64).copy()
            if not len(loose):
                uniq, inverse = np.unique(cols, return_inverse=True)
                rows = dijkstra(self._graph, directed=False, indices=uniq)[inverse]
            else:
                cols[loose] = v + np.arange(len(loose))
                uniq, inverse = np.unique(cols, return_inverse=True)
                rows = dijkstra(self._extended(cand, hop), directed=False,
                                indices=uniq)[inverse]
            self._cache_key, self._cache_rows, self._cache_cols = key, rows, cols
            return rows, cols, key

    def _extended(self, cand: np.ndarray, hop: np.ndarray):
        """The graph plus one vertex per off-node source, wired to its entry nodes."""
        from scipy.sparse import coo_matrix

        v, p = len(self.coords), len(cand)
        ok = cand >= 0
        g = self._graph.tocoo()
        return coo_matrix(
            (np.concatenate([g.data, hop[ok]]),
             (np.concatenate([g.row, v + np.repeat(np.arange(p), ok.sum(1))]),
              np.concatenate([g.col, cand[ok]]))),
            shape=(v + p, v + p)).tocsr()

    def distance(self, q: np.ndarray, x: np.ndarray) -> np.ndarray:
        """The ``(len(q), len(x))`` edge-graph distance matrix between point sets.

        Pairs in different components of the mesh are settled by
        :attr:`disconnected` -- see the class docstring.
        """
        rows, cols, key = self._source_rows(x)
        x = np.asarray(x, dtype=np.float64).reshape(-1, 3)
        q = np.asarray(q, dtype=np.float64).reshape(-1, 3)
        if np.ascontiguousarray(q).tobytes() == key:
            # Both sides are the same set -- the kernel matrix K(X, X) of the solve.
            # Every point is then a vertex of the extended graph, so read the block
            # off directly instead of re-attaching: exactly symmetric, and exactly
            # zero on the diagonal. Attaching would instead route a point into the
            # mesh and back out again, making d(p, p) twice its offset -- a stray
            # per-point nugget that quietly costs the solve its interpolation
            # property at exactly the points that are not mesh nodes (a tied
            # contact's masters, the active set's anchors).
            return self._connected(rows[:, cols].T, q, x)
        idx, offset, cand, hop = self._attach(q)
        d = np.empty((len(idx), len(rows)), dtype=np.float64)
        tight = offset <= 0.0
        if tight.any():                                 # on a node: its row, exactly
            d[tight] = rows[:, idx[tight]].T
        if not tight.all():                             # off a node: best entry wins
            best = np.full((len(cand), len(rows)), np.inf)
            for s in range(cand.shape[1]):
                c = cand[:, s]
                ok = c >= 0
                if not ok.any():
                    continue
                term = rows[:, np.where(ok, c, 0)].T + hop[:, s][:, None]
                np.minimum(best, np.where(ok[:, None], term, np.inf), out=best)
            d[~tight] = best
        return self._connected(d, q, x)

    def _connected(self, d: np.ndarray, q: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``d`` with the pairs the mesh could not connect settled by the policy.

        Only the infinite entries are touched, and only they are measured again --
        ``d[bad] = |q_i - x_j|`` over the offending pairs alone, not a second full
        distance matrix.
        """
        bad = ~np.isfinite(d)
        gaps = int(bad.sum())
        with self._lock:                     # shared across the evaluating threads
            self._measured += d.size
            self._gap_pairs += gaps
        if not gaps:
            return d
        if self.disconnected == "raise":
            count, _labels = self.components
            raise ValueError(
                f"edge-graph distance: no path through the mesh for {gaps} of "
                f"{d.size} point pair(s) -- the graph is in {count} disconnected "
                "piece(s). A model is rarely one: flesh is tied to bone rather than "
                "sharing its nodes. Either measure the graph over parts that are "
                "connected (setDistance(..., parts=[...]), and see "
                "edge_graph_components), let such a pair fall back to the straight "
                "line (setDistance(..., disconnected='euclidean')), or keep the "
                "default Euclidean distance.")
        qi, xj = np.nonzero(bad)
        d[bad] = np.sqrt(((q[qi] - x[xj]) ** 2).sum(1))
        return d

    @property
    def components(self) -> tuple[int, np.ndarray]:
        """``(count, label per graph vertex)`` of the mesh's edge-connected pieces."""
        with self._lock:
            if self._components is None:
                from scipy.sparse.csgraph import connected_components
                self._components = connected_components(self._graph, directed=False)
            return self._components

    @property
    def gap_fraction(self) -> float:
        """Share of the point pairs measured so far that had to cross a gap.

        ``0.0`` means every distance really was a path through the mesh. Near
        ``1.0`` means the graph had almost nothing to say about this model and the
        Dijkstra sweeps bought nothing -- the honest signal that ``edge_graph`` is
        the wrong setting here, or that ``parts`` needs choosing.
        """
        return self._gap_pairs / self._measured if self._measured else 0.0


def _drift_basis(pts: np.ndarray, drift: str) -> np.ndarray:
    """The drift design matrix ``P`` (``(n, m)``) for drift name ``drift``."""
    m = _DRIFTS[drift]
    basis = np.column_stack([np.ones(len(pts)), pts])   # [1, x, y, z]
    return basis[:, :m]


def _compact_pairs(q: np.ndarray, x: np.ndarray, radius: float, tree=None):
    """The pairs of ``q`` and ``x`` closer than ``radius``: ``(rows, cols, s)``.

    ``s`` is the scaled distance ``r / radius`` in ``[0, 1]``. A k-d tree on each
    side finds them (``tree`` is one already built on ``x``), so the cost is in the
    pairs found, not in ``len(q) * len(x)`` -- and the coincident pairs, ``r == 0``,
    are kept, which the kernel matrix needs on its diagonal.
    """
    from scipy.spatial import cKDTree
    if tree is None:
        tree = cKDTree(x)
    near = cKDTree(q).sparse_distance_matrix(tree, radius, output_type="ndarray")
    return near["i"], near["j"], np.minimum(near["v"] / radius, 1.0)


def _compact_matrix(q: np.ndarray, x: np.ndarray, kernel: str, scale: float,
                    tree=None, *, gradient: bool = False):
    """A compact kernel over ``q`` x ``x`` as a sparse CSR matrix.

    ``K(r)`` itself, or with ``gradient`` the radial weight ``K'(r)/r`` the field
    gradient wants (see :class:`_Kernel`).
    """
    from scipy.sparse import csr_matrix
    rows, cols, s = _compact_pairs(q, x, scale, tree)
    k = _KERNELS[kernel]
    data = k.psi(s) / (scale * scale) if gradient else k.phi(s)
    return csr_matrix((data, (rows, cols)), shape=(len(q), len(x)))


def _kernel_matrix(q: np.ndarray, x: np.ndarray, kernel: str,
                   metric: _EdgeGraphMetric | None, scale: float | None = None,
                   tree=None):
    """``K(r(q_i, x_j))`` as an ``(len(q), len(x))`` matrix.

    ``r`` is the Euclidean distance (SciPy ``cdist``) when ``metric`` is ``None``, or
    the edge-graph shortest path when a :class:`_EdgeGraphMetric` is given. A compact
    kernel over the Euclidean distance comes back as a sparse CSR matrix -- ``tree``
    is a k-d tree on ``x`` to reuse -- and over the edge graph as a dense one, the
    graph distance being dense.
    """
    if metric is None:
        if _KERNELS[kernel].compact:
            return _compact_matrix(q, x, kernel, scale, tree)
        from scipy.spatial.distance import cdist
        r = cdist(q, x)
    else:
        r = metric.distance(q, x)
    return _kernel_values(kernel, r, scale)


class _SparseSPD:
    """Solves with the sparse, symmetric positive definite kernel block of a compact
    kernel: a sparse LU up to :data:`_SPARSE_DIRECT` rows, conjugate gradients above.

    ``solve`` takes a right-hand side of one or several columns. The CG path runs
    plain first -- on mesh-like control points that converges in a few dozen
    iterations -- and builds an incomplete-LU preconditioner, held for the later
    solves, only when :data:`_CG_PLAIN_ITER` iterations were not enough. A solve
    that still does not converge raises :class:`numpy.linalg.LinAlgError`.
    """

    def __init__(self, K) -> None:
        self.K = K.tocsc()
        self.lu = None
        self.precond = None
        if K.shape[0] <= _SPARSE_DIRECT:
            from scipy.sparse.linalg import splu
            self.lu = splu(self.K, permc_spec="COLAMD")   # raises RuntimeError if singular

    def _cg(self, b: np.ndarray) -> np.ndarray:
        from scipy.sparse.linalg import LinearOperator, cg, spilu
        if not np.any(b):
            return np.zeros_like(b)
        if self.precond is None:
            x, info = cg(self.K, b, rtol=_CG_RTOL, maxiter=_CG_PLAIN_ITER)
            if info == 0:
                return x
            try:
                ilu = spilu(self.K, drop_tol=_ILU_DROP, fill_factor=20, permc_spec="COLAMD")
            except RuntimeError as exc:             # "Factor is exactly singular"
                raise np.linalg.LinAlgError(self._advice(f"is singular ({exc})")) from exc
            self.precond = LinearOperator(self.K.shape, ilu.solve)
            start = x
        else:
            start = None
        x, info = cg(self.K, b, x0=start, rtol=_CG_RTOL, maxiter=_CG_MAX_ITER,
                     M=self.precond)
        if info != 0:
            raise np.linalg.LinAlgError(self._advice(
                f"did not converge in {_CG_MAX_ITER} preconditioned CG iterations"))
        return x

    def _advice(self, what: str) -> str:
        return (f"kriging: the sparse kernel system of {self.K.shape[0]} control points "
                f"{what} -- control points nearly on top of each other are the usual "
                "cause; a small nugget, decimateControlPoints or a smaller scale help")

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.lu is not None:
            return self.lu.solve(b)
        b = np.asarray(b, dtype=np.float64)
        if b.ndim == 1:
            return self._cg(b)
        return np.column_stack([self._cg(b[:, j]) for j in range(b.shape[1])])


@dataclass
class KrigingField:
    """A solved dual-kriging displacement field -- a reusable *shape mode*.

    What :meth:`KrigingInterpolator.field` hands back once the system is solved: the
    kernel centres, the coefficients, and the configuration they were solved with.
    It evaluates the field (:meth:`displacement`) and applies it to a deck
    (:meth:`morph`) without needing the interpolator or the model it came from.

    Because the field is **linear** in the prescribed control motion, two things come
    for free and are what make this worth exposing:

    * ``factor * field`` -- *amplification*: the same shape change at a different
      intensity, with no re-solve.
    * ``field_a + field_b`` -- *superposition*: two shape changes applied at once.
      The centres of the two fields need not agree; the basis functions are simply
      concatenated. Both fields must share kernel, drift and distance metric.

    So a set of solved modes can be swept (``0.3 * slouch + 1.0 * widen``) for a
    personalisation or parameter study, each combination costing one evaluation
    instead of one solve.

    .. warning::

       A combined field no longer interpolates the individual control points.
       ``0.5 * a + 0.5 * b`` does not land on ``a``'s targets, nor on ``b``'s -- at
       every control point it produces the *sum* of the two motions. That is the
       point of superposition, but it means a superposed field is not a morph "to a
       target" any more. Solve a fresh field when you need the interface to meet a
       specific target exactly.

    Parameters
    ----------
    centers : ndarray of shape (N, 3)
        The kernel centres -- the control points' *initial* positions.
    kernel_coeffs : ndarray of shape (N, 3)
        The kernel coefficients ``b``, one column per displacement component.
    drift_coeffs : ndarray of shape (m, 3)
        The polynomial drift coefficients ``a`` (``m`` set by ``drift``).
    kernel : str
        The radial basis function the coefficients were solved with, a name of
        :data:`_KERNELS` (``'linear'``, ``'cubic'``, ``'gaussian'``,
        ``'wendland_c2'``, ...).
    drift : {'linear', 'constant', 'none'}
        The polynomial drift the coefficients were solved with.
    metric : _EdgeGraphMetric, optional
        The edge-graph distance metric, or ``None`` (default) for Euclidean.
    scale : float, optional
        The kernel's length scale: the support radius of a Wendland kernel, the
        shape length ``c`` of a Gaussian or (inverse) multiquadric; ``None`` for the
        kernels without one (linear, cubic, quintic, thin plate).

    Examples
    --------
    >>> import numpy as np
    >>> from HBMToolbox.DynaParser import Deck, KeywordMarker
    >>> deck = Deck()
    >>> deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    >>> _ = deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0]})
    >>> p = deck.add_part(5); p.secid = 1
    >>> _ = deck.add_element_shell(1, 5, [1, 2, 3, 4])
    >>> init = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    >>> up = KrigingInterpolator(deck).add_part(5).addControlPoints(
    ...     init, init + [0, 0, 2.0]).field()
    >>> over = KrigingInterpolator(deck).add_part(5).addControlPoints(
    ...     init, init + [4.0, 0, 0]).field()
    >>> [round(float(c), 3) for c in (0.5 * up).displacement([[0.5, 0.5, 0]])[0]]
    [0.0, 0.0, 1.0]
    >>> [round(float(c), 3) for c in (up + over).displacement([[0.5, 0.5, 0]])[0]]
    [4.0, 0.0, 2.0]
    """

    centers: np.ndarray
    kernel_coeffs: np.ndarray
    drift_coeffs: np.ndarray
    kernel: str = "linear"
    drift: str = "linear"
    metric: _EdgeGraphMetric | None = None
    scale: float | None = None
    #: k-d tree on :attr:`centers` for a compact kernel, built on first use.
    _tree: object = _dc_field(default=None, init=False, repr=False, compare=False)
    _tree_lock: threading.Lock = _dc_field(default_factory=threading.Lock, init=False,
                                           repr=False, compare=False)

    def __post_init__(self) -> None:
        self.scale = _check_scale(self.kernel, self.scale)

    def __getstate__(self) -> dict:
        # the lock cannot be pickled or copied, and the tree is rebuilt on demand
        state = self.__dict__.copy()
        state["_tree"] = None
        state.pop("_tree_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._tree_lock = threading.Lock()

    @property
    def compact(self) -> bool:
        """Whether the kernel has compact support (see :data:`_KERNELS`)."""
        return _KERNELS[self.kernel].compact

    def _centre_tree(self):
        """The k-d tree on the centres, for a compact Euclidean field (else None)."""
        if not self.compact or self.metric is not None:
            return None
        with self._tree_lock:                  # the blocks run on threads
            if self._tree is None:
                from scipy.spatial import cKDTree
                self._tree = cKDTree(self.centers)
            return self._tree

    # -- evaluation -----------------------------------------------------------
    def _eval_block(self, q: np.ndarray) -> np.ndarray:
        """Field displacement at points ``q`` (``(M,3)``); one block, no chunking.

        A compact kernel only sums the centres within ``scale`` of each point; a
        point farther than that from every centre gets the drift alone.
        """
        K = _kernel_matrix(q, self.centers, self.kernel, self.metric, self.scale,
                           self._centre_tree())
        return np.asarray(K @ self.kernel_coeffs) + _drift_basis(q, self.drift) @ self.drift_coeffs

    def displacement(self, points) -> np.ndarray:
        """Evaluate the field at arbitrary ``points`` (``(M, 3)``).

        Returns the ``(M, 3)`` displacement array; add it to ``points`` for the moved
        positions. Evaluated in row blocks of :data:`_EVAL_CHUNK`, so the ``M x N``
        kernel matrix stays bounded however many points are passed, and on
        :data:`_EVAL_WORKERS` threads, because a block is a ``cdist`` and a BLAS
        product and neither holds the GIL.
        """
        q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.empty_like(q)

        def block(s: int) -> None:
            e = min(s + _EVAL_CHUNK, len(q))
            out[s:e] = self._eval_block(q[s:e])

        _run_blocks(block, range(0, len(q), _EVAL_CHUNK))
        return out

    # -- distortion: gradient, strain, volume ---------------------------------
    def _require_differentiable(self, what: str) -> None:
        """Raise unless the field has a gradient at all.

        An edge-graph field measures distance as a Dijkstra path over mesh edges. That
        is a graph distance, not a differentiable function of position, so no gradient
        of the field exists -- there is nothing to approximate, and returning a number
        would be a lie.
        """
        if self.metric is not None:
            raise ValueError(
                f"{what} is not defined for an edge-graph field: the shortest path "
                "along element edges is not a differentiable function of position. "
                "Solve a Euclidean field (the default distance) for the diagnosis.")

    def _gradient_block(self, q: np.ndarray) -> np.ndarray:
        """``(M, 3, 3)`` displacement gradient at ``q``; one block, no chunking.

        The gradient is ``J[m,i,j] = sum_n w[m,n] (q[m,j] - c[n,j]) b[n,i]`` with
        ``w = K'(r)/r`` (:class:`_Kernel`; zero at ``r == 0`` for the kernels with a
        guard there, which is the limit for the thin plate and the only defensible
        value for the kink of the linear and the Wendland C0 kernel -- see :meth:`gradient`).

        Written that way it wants an ``(M, N, 3)`` array of differences, and that
        array is the whole cost: at the block size this is chunked to it is three
        times the kernel matrix, 295 MB against 98 MB for 1 500 centres, and the
        ``einsum`` over it runs at no better than memory speed. Distributing the
        subtraction splits the sum into two terms that are plain matrix products --

            q[m,j] * (W b)[m,i]   -   (W C)[m,i,j],   C[n,i,j] = c[n,j] b[n,i]

        -- so the differences never have to exist, ``C`` is ``(N, 9)`` and both
        terms go through BLAS. Same answer to 1e-14 relative (and to central
        differences), 730 ms down to 81 ms on an 8192 x 1500 block.
        """
        n = len(self.centers)
        if self.compact:                        # sparse (M, N): the centres in reach
            w = _compact_matrix(q, self.centers, self.kernel, self.scale,
                                self._centre_tree(), gradient=True)
        else:
            from scipy.spatial.distance import cdist
            w = _kernel_values(self.kernel, cdist(q, self.centers), self.scale,
                               gradient=True)                              # (M, N)
        J = np.einsum("mj,mi->mij", q, np.asarray(w @ self.kernel_coeffs))
        J -= np.asarray(w @ (self.kernel_coeffs[:, :, None]
                             * self.centers[:, None, :]).reshape(n, 9)).reshape(len(q), 3, 3)
        if _DRIFTS[self.drift] == 4:            # affine drift: a constant contribution
            J += self.drift_coeffs[1:4].T       # [i, j] = d(a . [1,x,y,z])_i / dx_j
        return J

    def gradient(self, points) -> np.ndarray:
        """The displacement gradient at ``points``: ``(M, 3, 3)`` with
        ``J[m, i, j] = du_i/dx_j``.

        Analytic, not a finite difference -- the field is a sum of smooth basis
        functions, so its derivative is available in closed form and costs one more
        pass over the same kernel terms. This is what lets you see **where a morph
        will distort the mesh before you run it**: evaluate anywhere, on any points,
        without touching a node. :meth:`~KrigingInterpolator.checkQuality` is the
        check afterwards; this is the look ahead.

        .. note::

           For a kernel with a kink at its centre (``smooth=False`` in :data:`_KERNELS`:
           ``linear``, ``K(r) = r``, and ``wendland_c0``) the gradient does **not
           exist** exactly at a control point: the field is continuous but not
           differentiable there. The contribution is returned as zero, which keeps
           the array finite but means the value *at* a control point is meaningless --
           evaluate between them. The other kernels are differentiable
           throughout.

        Raises
        ------
        ValueError
            If the field uses the edge-graph distance metric, which has no gradient.
        """
        self._require_differentiable("gradient")
        q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.empty((len(q), 3, 3), dtype=np.float64)

        def block(s: int) -> None:
            e = min(s + _EVAL_CHUNK, len(q))
            out[s:e] = self._gradient_block(q[s:e])

        _run_blocks(block, range(0, len(q), _EVAL_CHUNK))
        return out

    def deformation_gradient(self, points) -> np.ndarray:
        """The deformation gradient ``F = I + J`` at ``points`` (``(M, 3, 3)``).

        The quantity the strain measures and :meth:`volume_ratio` are built from, and
        the one an FE reader expects to be handed: ``F`` maps a material line element
        of the original mesh onto its morphed image.
        """
        return np.eye(3) + self.gradient(points)

    def strain(self, points, *, measure: str = "green") -> np.ndarray:
        """Strain caused by the morph at ``points``: ``(M, 6)``.

        Components are ordered ``[e_xx, e_yy, e_zz, e_xy, e_yz, e_xz]`` with
        *engineering* shear (the off-diagonals are doubled), the convention of the RBF
        mesh-morphing literature [Biancolini2020]_.

        Parameters
        ----------
        measure : {'green', 'linear'}
            ``green`` (default) -- Green-Lagrange, ``E = (F^T F - I) / 2``.
            ``linear`` -- the small-strain tensor ``(J + J^T) / 2``.

        Notes
        -----
        **Which measure, and why the default is not the literature's.** This
        module's headline property is that an affine drift reproduces rigid and
        affine control motion **exactly** -- repositioning an HBM limb is a rotation,
        and the mesh is meant to come through it undeformed. Small strain does not
        see it that way: under a pure rotation ``J = R - I``, and ``(J + J^T)/2`` is
        *not* zero. A diagnostic that flags a clean repositioning as heavily strained
        is worse than none for the main thing this module is used for.

        Green-Lagrange is exactly zero under any rigid motion, so it reports only the
        distortion that is really there. ``linear`` is kept because it is the measure
        the published RBF-morphing strain maps are drawn with, and reproducing them
        should be possible -- but it is only trustworthy for small motions.

        Raises a ``ValueError`` for an unknown ``measure``, and (via
        :meth:`gradient`) for an edge-graph field, which has no gradient at all.

        """
        if measure not in ("green", "linear"):
            raise ValueError(
                f"unknown strain measure {measure!r}; choose 'green' (Green-Lagrange, "
                "zero under rigid motion) or 'linear' (small strain)")
        J = self.gradient(points)
        if measure == "linear":
            e = 0.5 * (J + J.transpose(0, 2, 1))
        else:
            F = np.eye(3) + J
            e = 0.5 * (np.einsum("mki,mkj->mij", F, F) - np.eye(3))
        return np.column_stack([e[:, 0, 0], e[:, 1, 1], e[:, 2, 2],
                                2.0 * e[:, 0, 1], 2.0 * e[:, 1, 2], 2.0 * e[:, 0, 2]])

    def volume_ratio(self, points) -> np.ndarray:
        """``det(F)`` at ``points`` (``(M,)``) -- the local volume change of the morph.

        ``1.0`` preserves volume, ``< 1`` compresses, ``> 1`` expands, and **``<= 0``
        means the field turns the mesh inside out there**. That last case is the
        prediction of exactly what :class:`~HBMToolbox.Tools.quality.MeshQuality`
        reports as ``negative_volume`` after the fact, which makes this the most
        directly useful of the distortion measures: evaluate it on the nodes of the
        parts you are about to morph, and any non-positive value tells you the morph
        fails there -- before a single node has moved.
        """
        return np.linalg.det(self.deformation_gradient(points))

    def morph(self, deck: Deck, node_ids=None, *,
              progress: ProgressFn | None = None) -> int:
        """Move ``deck``'s nodes by this field, in place; returns the moved count.

        With ``node_ids`` only those nodes are moved (the rest stay put); otherwise
        every node of the deck is moved. ``progress`` is an optional
        ``f(iterable, total, label)`` wrapper over the evaluation blocks.
        """
        wanted = (None if node_ids is None
                  else sorted_unique(np.fromiter((int(n) for n in node_ids), dtype=np.int64)))
        kws = [kw for kw in deck.keywords
               if isinstance(kw, NodeKeyword) and len(kw.table)]
        coords = {id(kw): kw.coordinates for kw in kws}
        masks = ({id(kw): in_sorted(kw.ids, wanted) for kw in kws}
                 if wanted is not None else None)
        jobs = [(kw, s) for kw in kws for s in range(0, len(coords[id(kw)]), _EVAL_CHUNK)]

        # No two jobs share a row, so they can run at once -- and the count they
        # would have accumulated is known without running them at all, which is what
        # keeps it out of the threads.
        def block(job) -> None:
            kw, s = job
            arr = coords[id(kw)]
            rows = arr[s:min(s + _EVAL_CHUNK, len(arr))]
            if masks is None:
                rows += self._eval_block(rows)
            else:
                m = masks[id(kw)][s:s + len(rows)]
                if m.any():
                    rows[m] += self._eval_block(rows[m])

        _run_blocks(block, jobs, progress, "kriging")
        moved = (sum(len(coords[id(kw)]) for kw in kws) if masks is None
                 else sum(int(masks[id(kw)].sum()) for kw in kws))
        for kw in kws:
            kw.set_coordinates(coords[id(kw)])
        return moved

    # -- amplification and superposition --------------------------------------
    def _compatible(self, other: KrigingField) -> None:
        """Raise unless ``other`` can be superposed with ``self``."""
        if (self.kernel != other.kernel or self.drift != other.drift
                or self.scale != other.scale):
            raise ValueError(
                "cannot add kriging fields solved with different settings: "
                f"kernel {self.kernel!r}/drift {self.drift!r}/scale {self.scale} vs "
                f"kernel {other.kernel!r}/drift {other.drift!r}/scale {other.scale}")
        if self.metric is not other.metric:
            raise ValueError(
                "cannot add kriging fields that measure distance differently -- both "
                "must be Euclidean, or share one edge-graph metric (the graph is "
                "built per interpolator; krige both modes with the same one)")

    def __mul__(self, factor: float) -> KrigingField:
        f = float(factor)
        return KrigingField(self.centers, self.kernel_coeffs * f, self.drift_coeffs * f,
                            self.kernel, self.drift, self.metric, self.scale)

    __rmul__ = __mul__

    def __add__(self, other: KrigingField) -> KrigingField:
        if not isinstance(other, KrigingField):
            return NotImplemented
        self._compatible(other)
        return KrigingField(
            np.vstack([self.centers, other.centers]),
            np.vstack([self.kernel_coeffs, other.kernel_coeffs]),
            self.drift_coeffs + other.drift_coeffs,
            self.kernel, self.drift, self.metric, self.scale)

    def __len__(self) -> int:
        return len(self.centers)

    def __repr__(self) -> str:
        scale = "" if self.scale is None else f", scale={self.scale:g}"
        return (f"KrigingField({len(self)} centre(s), kernel={self.kernel!r}{scale}, "
                f"drift={self.drift!r}, "
                f"distance={'euclidean' if self.metric is None else 'edge_graph'})")


class KrigingInterpolator:
    """Dual-kriging mesh morphing of parts driven by control-point motion.

    Build it from a model (a :class:`~HBMToolbox.DynaParser.model.deck.Deck`),
    add the parts to morph and the control points (initial + current positions),
    optionally tune the covariance, then :meth:`run` to get a new
    :class:`~HBMToolbox.DynaParser.model.deck.Deck` of the morphed parts. Reading
    the keyfile is the caller's job (use :func:`HBMToolbox.DynaParser.read`), which
    keeps the interpolator general -- it operates on any in-memory model. The
    builder methods return ``self`` so calls can be chained.

    Parameters
    ----------
    model : ~HBMToolbox.DynaParser.model.deck.Deck
        The in-memory model to morph.
    control : KrigingControlPoints, optional
        A pre-built control-point set to use (else start empty; add points via
        :meth:`addControlPoints` / :meth:`addControlNodes` or :meth:`setControlPoints`).
    verbose : bool, optional
        Print a short textual summary of each step (default False).
    progress : callable or bool, optional
        Optional progress bar over the per-node evaluation loop. ``None``/``False``
        (default) shows none; ``True`` uses
        :func:`~HBMToolbox.Tools.projection.stderr_progress`; or pass any
        ``f(iterable, total, label)`` wrapper (e.g. a ``tqdm`` adapter).

    Examples
    --------
    >>> import numpy as np
    >>> from HBMToolbox.DynaParser import Deck, KeywordMarker, EndMarker
    >>> deck = Deck()
    >>> deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    >>> _ = deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0]})
    >>> p = deck.add_part(5); p.secid = 1
    >>> _ = deck.add_element_shell(1, 5, [1, 2, 3, 4])
    >>> init = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    >>> krig = KrigingInterpolator(deck).add_part(5).addControlPoints(init, init + 2.0)
    >>> [round(float(c), 3) for c in krig.displacement([[0.5, 0.5, 0.0]])[0]]
    [2.0, 2.0, 2.0]
    """

    def __init__(self, model: Deck, *, control: KrigingControlPoints | None = None,
                 verbose: bool = False,
                 progress: ProgressFn | bool | None = None) -> None:
        if not isinstance(model, Deck):
            raise TypeError(
                "KrigingInterpolator expects a Deck; read the model first "
                "(HBMToolbox.DynaParser.read(path)) and pass it in")
        if control is not None and not isinstance(control, KrigingControlPoints):
            raise TypeError("control must be a KrigingControlPoints")
        self.deck = model
        self.graph = self.deck.graph
        self.verbose = verbose
        if progress is True:
            progress = stderr_progress
        self._progress: ProgressFn | None = progress if callable(progress) else None
        # configuration (set via the builder methods)
        self._parts: list[int] = []
        #: The control points driving the field (a :class:`KrigingControlPoints`).
        self.control = control if control is not None else KrigingControlPoints()
        self._kernel_name = "linear"
        self._drift_name = "linear"
        self._nugget = 0.0
        self._scale: float | None = None
        # kernel distance metric (Euclidean by default; edge-graph is opt in)
        self._distance_name = "euclidean"
        self._distance_parts: list[int] | None = None
        #: The configuration to weigh the edge graph by, when the deck has moved
        #: away from it (see :meth:`setDistance`).
        self._distance_reference: tuple[np.ndarray, np.ndarray] | None = None
        #: What a pair the edge graph cannot connect costs (see :meth:`setDistance`).
        self._distance_disconnected = "raise"
        self._metric: _EdgeGraphMetric | None = None    # built lazily when needed
        # optional contact active-set enforcement (opt in via enforceContacts)
        self._enforce_contacts = False
        #: Contacts :meth:`enforceContacts` could not enforce, as
        #: :class:`~HBMToolbox.Tools.report.Skip` records (a side type not
        #: resolved here: SURFATYP 5-7, a box, ...), filled when the surfaces are built.
        self.contacts_skipped: list = []
        self._contact_opts: dict[str, float] = {}
        self._contact_reference = None
        #: Substeps of the last contact-enforced morph that ended with the active set
        #: still changing after ``max_iter`` passes (the last corrections were solved
        #: for, but the set had not settled), and nodes still inside their required
        #: gap of a master surface at its end. Both ``0`` for a converged morph.
        self.contacts_unconverged: int = 0
        self.contacts_penetrating: int = 0
        self.contacts_initially_inside: int = 0
        #: Nodes of the last contact-enforced morph that the kriged parts share
        #: with other parts and that no control point holds (a warning says so).
        self.contacts_unanchored: int = 0
        #: :class:`~HBMToolbox.Tools.morph.ContactChange` of the last contact-enforced
        #: morph: what :class:`~HBMToolbox.Tools.PenetrationChecker` finds round the
        #: kriged nodes that it did not before (new or deeper penetrations, newly
        #: crossed edges), less what lies within the enforcement's ``tol``. ``None``
        #: without the check (``enforceContacts(check=False)``).
        self.contacts_change = None
        self._contact_check = True
        self._contact_only: list | None = None
        # optional mesh-quality self-check after morphing (opt in via checkQuality)
        self._check_quality = False
        #: The :class:`~HBMToolbox.Tools.QualityReport` from the last checked morph
        #: (``None`` until :meth:`checkQuality` is enabled and a morph runs).
        self.quality_report = None
        #: Largest miss left at an omitted control point by the last
        #: :meth:`decimateControlPoints` (``None`` until one runs).
        self.decimation_residual: float | None = None
        # the solved field (populated by _solve / run; see field())
        self._field: KrigingField | None = None
        # the dense-solve size warning fires once per interpolator, not once per
        # active-set re-solve
        self._warned_dense = False
        #: Up to :data:`_FACTOR_CACHE` entries ``(settings, metric, control
        #: positions, payload, kind)``, most recently used first -- see
        #: :meth:`_cached_factors`.
        self._factor: list[tuple] = []

    # -- builder API ----------------------------------------------------------
    def add_part(self, pid: int) -> KrigingInterpolator:
        """Add a ``*PART`` to morph (repeatable)."""
        pid = int(pid)
        if pid not in self.graph.parts:
            raise ValueError(
                f"*PART {pid} not found (available: {sorted(self.graph.parts)[:20]})")
        if pid not in self._parts:
            self._parts.append(pid)
        return self

    def addParts(self, pids: Sequence[int]) -> KrigingInterpolator:
        """Add several parts to morph (convenience over :meth:`add_part`)."""
        for pid in pids:
            self.add_part(pid)
        return self

    def setControlPoints(self, control: KrigingControlPoints) -> KrigingInterpolator:
        """Use ``control`` (a :class:`KrigingControlPoints`) as the control-point set."""
        if not isinstance(control, KrigingControlPoints):
            raise TypeError("control must be a KrigingControlPoints")
        self.control = control
        self._field = None            # it described the set that has just been replaced
        return self

    def addControlPoints(self, initial, current) -> KrigingInterpolator:
        """Add control points from raw ``(N, 3)`` initial and current coordinates.

        Repeatable -- successive calls accumulate. ``initial`` anchors the field in
        space; ``current - initial`` is the prescribed motion interpolated from.
        """
        self.control.add(initial, current)
        return self

    def addControlNodes(self, node_ids: Sequence[int], current) -> KrigingInterpolator:
        """Add control points by model node id; their initial coords come from the deck.

        ``current`` is the matching ``(N, 3)`` array of moved positions.
        """
        self.control.add_nodes(self.graph, node_ids, current)
        return self

    def setCovariance(self, kind: str = "linear", *, drift: str = "linear",
                      nugget: float = 0.0,
                      scale: float | None = None) -> KrigingInterpolator:
        """Choose the generalized covariance ``kind`` and the polynomial ``drift``.

        Parameters
        ----------
        kind : str
            The radial basis function ``K(r)`` (see :data:`_KERNELS`):

            * without a length scale -- ``linear`` ``r`` (default, the 3-D
              biharmonic spline), ``cubic`` ``r**3`` (the smoother 3-D triharmonic
              spline), ``quintic`` ``r**5``, ``thin_plate`` ``r**2 log r``;
            * global with a shape length ``c = scale`` -- ``gaussian``,
              ``multiquadric``, ``inverse_multiquadric``, ``inverse_quadratic``;
            * compactly supported, zero beyond the radius ``scale`` --
              ``wendland_c0``, ``wendland_c2``, ``wendland_c4``, ``wendland_c6``.
              The system is then sparse and solved by a sparse LU, so control sets
              of 10^5 points and more are practical; choose ``scale`` so that each
              control point sees some 10-50 others. A node farther than ``scale``
              from every control point gets the drift alone -- with ``drift='none'``
              it does not move at all, which is how a compact kernel confines a
              morph to a region.

            The polyharmonic kernels and the multiquadric are only conditionally
            positive definite: ``linear`` and ``multiquadric`` want at least a
            ``constant`` drift, ``cubic`` and ``thin_plate`` a ``linear`` one, and
            ``quintic`` strictly a quadratic one (not offered; ``linear`` is solved
            in the least-squares sense if the system comes out singular).
            A drift below the kernel's need (``none`` for those, ``constant`` for the
            cubic and thin plate, ``linear`` for the quintic) is warned about.
        drift : {'linear', 'constant', 'none'}
            Polynomial drift: ``linear`` affine ``[1,x,y,z]`` (default), ``constant``
            ``[1]``, or ``none``. Affine drift reproduces rigid/affine motion exactly.
        nugget : float
            A non-negative regularization added to the kernel diagonal; ``0``
            (default) interpolates the control points exactly, ``>0`` smooths/relaxes
            (useful for noisy or near-coincident control points).
        scale : float, optional
            The kernel's length scale, required by -- and only accepted for -- the
            scaled kernels: the shape length ``c`` (``K = exp(-(r/c)**2)``, ...) or
            the Wendland support radius, in model length units.
        """
        scale = _check_scale(kind, scale)
        if drift not in _DRIFTS:
            raise ValueError(f"unknown drift {drift!r}; choose from {sorted(_DRIFTS)}")
        need, have = _KERNELS[kind].order, _DRIFT_DEGREE[drift]
        if have < need:
            warnings.warn(
                f"kriging: the {kind!r} kernel wants a polynomial drift of at least degree "
                f"{need - 1} ({_ORDER_DRIFT[need]!r}), got {drift!r}; the dual system may "
                "be singular or the field unstable", stacklevel=2)
        self._kernel_name = kind
        self._drift_name = drift
        self._nugget = float(nugget)
        self._scale = scale
        return self

    def setDistance(self, metric: str = "euclidean", *,
                    parts: Sequence[int] | None = None,
                    reference: tuple[np.ndarray, np.ndarray] | None = None,
                    disconnected: str = "raise") -> KrigingInterpolator:
        """Choose the distance used in the kriging kernel (opt in to non-Euclidean).

        The kernel ``K(r)`` needs a distance ``r`` between node pairs. By default this
        is the straight-line (Euclidean) distance -- simple and fast. For meshes where
        space-near points should *not* influence each other across a gap (e.g. the two
        lips of a slot, or opposite sides of a thin part), switch to ``edge_graph``:
        the shortest path *through the mesh*, so influence follows the material.

        Parameters
        ----------
        metric : {'euclidean', 'edge_graph'}
            ``euclidean`` (default) or ``edge_graph`` (a.k.a. ``edge`` / ``mesh``):
            Dijkstra shortest path over the mesh-edge graph. The edge graph is built
            once on the reference mesh from the element edges and the diagonals
            inside each element (see :data:`_EDGE_TEMPLATES`).
        parts : sequence of int, optional
            Parts whose elements form the edge graph; ``None`` (default) uses the
            morphed parts (:meth:`add_part`). Pass this to include neighbouring parts
            so control points and nodes stay connected across part boundaries.
        reference : (ndarray, ndarray), optional
            ``(node_ids, xyz)`` -- the configuration to weigh the graph by, for a deck
            that has already been moved. The graph has to stand where the control
            points and the morphed nodes stand; without this it is built from the
            deck as it is now, which is only the right one while nothing has moved.
        disconnected : {'raise', 'euclidean'}, optional
            What to do about a pair of points the mesh does not connect. A model is
            rarely one piece -- flesh is tied to bone rather than sharing its nodes,
            and every example model here has between 2 and 18 edge-connected
            components -- and between two of them the path length is infinite, which
            ``K(r) = r`` has nowhere to put.

            ``raise`` (default) refuses, which is right when the parts were chosen
            for a morph: a disconnected kriged region is a mistake in the choice.
            ``euclidean`` measures that pair by the straight line instead -- through
            the mesh where there is mesh, across the gap where there is not -- which
            is what makes the metric usable over a whole model, as the positioning
            blend needs. :func:`edge_graph_components` shows what a model's graph is
            actually made of; the metric's ``gap_fraction`` says afterwards how much
            of the answer came from the fallback.

        Notes
        -----
        Edge-graph distance is heavier than Euclidean: it builds the mesh graph and
        runs one Dijkstra per control point (re-run when the contact active set
        changes). It is also only a metric *approximation* of the true surface
        geodesic: a path is a chain of straight segments between mesh nodes, so it
        still overestimates -- by up to 8% on a flat quad patch, 13% through a hex
        block, against 41% and 73% if only the element edges were followed. And it is
        not guaranteed to keep the kernel matrix positive-definite, so the solve may
        fall back to the minimum-norm (least-squares) path. Use it where the
        Euclidean kernel visibly bleeds the morph across a gap; otherwise keep the
        default.
        """
        canon = _DISTANCES.get(str(metric).lower())
        if canon is None:
            raise ValueError(
                f"unknown distance {metric!r}; choose from "
                f"{sorted(set(_DISTANCES.values()))}")
        if disconnected not in ("euclidean", "raise"):
            raise ValueError(
                f"unknown disconnected policy {disconnected!r}; choose 'raise' or "
                "'euclidean' (measure a pair the mesh cannot connect by the "
                "straight line)")
        self._distance_name = canon
        self._distance_parts = None if parts is None else [int(p) for p in parts]
        self._distance_reference = reference
        self._distance_disconnected = disconnected
        self._metric = None                              # rebuild lazily on next use
        return self

    def decimateControlPoints(self, tol: float, *, batch: int | None = None,
                              max_points: int | None = None) -> KrigingInterpolator:
        """Thin the control set to the fewest points that still reproduce the motion
        to within ``tol`` (opt in).

        The dual system is dense, so its cost grows with the *cube* of the control
        count -- and :meth:`KrigingControlPoints.addMeshedPoints` on a finely meshed
        interface hands over thousands of points that mostly say the same thing as
        their neighbours. This drops the redundant ones: it solves on a small spread
        subset, measures how far the *omitted* points then miss their prescribed
        positions, adds back the worst offenders, and repeats until every omitted
        point is within ``tol``.

        What ``tol`` actually means
        ---------------------------
        It is a **distance in model length units, and it is a tear**. A control point
        that stays in the set lands on its target exactly. One that is dropped gets
        the interpolated field value instead, and the difference is precisely the gap
        that opens between the kriged part and whatever the control point was
        anchoring it to -- its neighbour part across the interface, or a tied master.

        So choose ``tol`` as the largest gap you are willing to accept: below what
        :class:`~HBMToolbox.Tools.equivalence.NodeEquivalencer` would close, and well
        below the local edge length. It is not an abstract residual, and it should not
        be picked as one.

        Parameters
        ----------
        tol : float
            Maximum allowed miss at an omitted control point, in model length units.
        batch : int, optional
            Control points added per iteration. ``None`` (default) uses
            ``max(16, len(active) // 4)``. Adding one point per pass would mean one
            solve per point; a batch converges in a handful of solves instead.
        max_points : int, optional
            Hard ceiling on the kept count. Reached, the thinning stops even if
            ``tol`` is not met, so a tolerance set too tight cannot walk all the way
            back into the dense solve it was meant to avoid. The residual actually
            achieved is on :attr:`decimation_residual` either way.

        Returns
        -------
        KrigingInterpolator
            ``self``, with :attr:`control` replaced by the thinned set. The field for
            that set is already solved, so no work is repeated by the following
            :meth:`morph` / :meth:`run`.

        Notes
        -----
        This *changes the result* -- that is the trade it offers -- so like
        :meth:`enforceContacts` and :meth:`checkQuality` it never runs on its own.

        Under :meth:`enforceContacts` it thins the **base** control set only; the
        active-set loop then augments the thinned set with its projected contact
        anchors as before. That is where thinning pays most, because that loop
        re-solves on every substep and every pass.

        With ``nugget > 0`` the field does not interpolate even the *kept* points, so
        the measured miss includes the nugget's own relaxation. With the
        ``edge_graph`` distance each iteration changes the source set and so discards
        the metric's Dijkstra cache (:meth:`_EdgeGraphMetric._source_rows`) -- correct,
        but a shortest-path sweep per iteration.
        """
        tol = float(tol)
        if tol <= 0.0:
            raise ValueError(f"decimation tolerance must be positive; got {tol}")
        if not self.control:
            raise ValueError("no control points; call addControlPoints / addControlNodes")

        X = self.control.initial
        d = self.control.displacement
        n = len(X)
        # The seed must span three dimensions or the affine drift is rank-deficient
        # before the greedy loop has a chance to add anything.
        k0 = min(n, max(_DRIFTS[self._drift_name] + 1, 8))
        if n <= k0:
            self.decimation_residual = 0.0
            self._log(f"decimation: {n} control point(s) is already at the floor")
            return self

        active = self._farthest_point_seed(X, k0)
        rest = np.setdiff1d(np.arange(n), active)
        residual = float("inf")
        while True:
            self._solve_arrays(X[active], d[active])
            if not len(rest):
                residual = 0.0
                break
            miss = np.linalg.norm(self._field.displacement(X[rest]) - d[rest], axis=1)
            residual = float(miss.max())
            if residual <= tol:
                break
            if max_points is not None and len(active) >= int(max_points):
                self._log(f"  decimation: stopped at the {int(max_points)}-point "
                          f"ceiling with {residual:.4g} still outstanding")
                break
            take = int(batch) if batch else max(16, len(active) // 4)
            worst = rest[np.argsort(miss)[::-1][:take]]
            active = np.concatenate([active, worst])
            rest = np.setdiff1d(rest, worst)

        #: The largest miss left at an omitted control point, in model length units.
        self.decimation_residual = residual
        self.control = KrigingControlPoints(X[active], self.control.current[active])
        self._log(f"decimation: {n} -> {len(active)} control point(s), "
                  f"largest miss {residual:.4g} (tolerance {tol:.4g})")
        return self

    @staticmethod
    def _farthest_point_seed(X: np.ndarray, k: int) -> np.ndarray:
        """``k`` indices of ``X`` spread as widely as possible (farthest-point sampling).

        Greedy max-min: start from the point furthest from the centroid, then keep
        taking whichever point is furthest from everything chosen so far. A spread
        seed is what keeps the affine drift well posed on the very first solve -- an
        arbitrary or clustered seed can be coplanar, which drops the solve straight
        into its least-squares fallback.
        """
        centre = X.mean(axis=0)
        chosen = [int(np.argmax(((X - centre) ** 2).sum(1)))]
        d2 = ((X - X[chosen[0]]) ** 2).sum(1)
        for _ in range(k - 1):
            nxt = int(np.argmax(d2))
            chosen.append(nxt)
            np.minimum(d2, ((X - X[nxt]) ** 2).sum(1), out=d2)
        return np.array(chosen, dtype=np.int64)

    def enforceContacts(self, *, substeps: int = 10, tol: float = 1e-4,
                        max_iter: int = 10, offset: float = 0.0,
                        thickness: bool = True,
                        contacts: Sequence | None = None,
                        reference=None, check: bool = True) -> KrigingInterpolator:
        """Enable contact-aware morphing (opt in): prevent the kriged parts from
        penetrating their non-tied contact partners.

        Tied contacts are already handled as control points
        (:meth:`KrigingControlPoints.addTiedPoints`). *Sliding / separating*
        contacts cannot be -- their constraint is an inequality (gap >= 0) with no
        prescribed target. When this is enabled, :meth:`run` instead morphs in
        ``substeps`` increments and, after each, projects any kriged contact node
        that has crossed a master surface back onto it (as an extra control point),
        re-solving so the part interior follows smoothly. The projection is the
        nearest surface point, so nodes slide tangentially.

        Without this call the morph is the unconstrained one-shot field (unchanged
        default behaviour).

        Parameters
        ----------
        substeps : int
            Number of incremental morph steps (more = less per-step penetration and
            more accurate surface normals, at higher cost). Default 10.
        tol : float
            Penetration depth (model length units) below which a crossing is
            ignored. Default 1e-4.
        max_iter : int
            Maximum active-set passes per substep (a correction can induce another).
            Default 10.
        offset : float
            Minimum gap kept between a node and the master surface, on the node's
            original side. ``0`` (default) rests it exactly on the surface. It is a
            *minimum*: a node is held as soon as its free position is closer than the
            gap it requires -- not only once it has crossed the surface -- and is
            released only once the prescribed motion alone leaves it beyond that gap
            again. The gap a node requires is ``min(offset, its initial gap)``: one
            that starts closer than ``offset`` is not pushed out, but never lets
            closer than it started.
        thickness : bool
            Keep the contact thickness too (the default; ``False`` holds the nodes
            on the mid-surfaces). The gap a node requires of a master facet is then
            ``min(offset + (t_node + t_facet) / 2, its initial gap)``, with the
            thicknesses :class:`~HBMToolbox.Tools.PenetrationChecker` measures a
            contact at: the shell thickness (or beam diameter; 0 for a solid node)
            of the node and, for the facet, the mean of its corners', each with the
            card's ``SAST`` / ``SBST`` override and ``SFSAT`` / ``SFSBT`` scale of its
            side; a solid's free face is 0. A morph that resolved its contacts then
            leaves no penetration for that checker to report. Fixed at the start,
            like the initial gap.
        contacts : sequence of ContactKeyword, optional
            Restrict enforcement to these contacts; ``None`` (default) uses every
            non-tied ``*CONTACT_*`` that involves a kriged part.
        reference : callable or (ids, xyz), optional
            The coordinates the sides and initial gaps are measured in: the model
            *before* its contact partners moved. By default the model as it stands
            when the morph runs, which is wrong when the partners were already
            moved to their final place (:func:`~HBMToolbox.Tools.morph_to_target`
            does that) -- a master that overtook a slave then makes the slave look
            like it started on the other side. Either a ``nid -> (3,)`` function or
            an ``(ids, xyz)`` table; nodes it does not name are read from the model.
        check : bool
            Measure the contacts round the kriged nodes before and after the morph
            with :class:`~HBMToolbox.Tools.PenetrationChecker` and keep what is new in
            :attr:`contacts_change` (default on; two focused checks, seconds on a body
            model). That is the verdict: the enforcement's own count
            (:attr:`contacts_penetrating`) tests nodes against the gap it was asked to
            keep, so it neither sees an edge that crosses a facet between two nodes
            outside it nor tells a node short of ``offset`` from one inside a partner.
            :func:`~HBMToolbox.Tools.morph_to_target` turns it off and checks all its
            groups at once.

        Notes
        -----
        Both two-sided and single-surface contacts are handled. For a single-surface
        contact (one ``*SET_PART`` / ``*SET_PART_ADD`` side, no master) the kriged
        parts of the set are kept out of the *other* (non-kriged) parts of the same
        set; parts kriged together, and a part folding onto itself, are not enforced
        (krige them in separate groups instead).

        Both directions are enforced: the kriged nodes are kept off the partner's
        facets, and the partner's nodes (which do not move) off the kriged facets
        -- there the corners of the facet under the node give way, each by its
        weight. Parts kriged *together* are not checked against each other (they
        move alike); krige them in separate groups to keep them apart.

        Both contact and separation are modelled: a node is projected onto the
        master while the prescribed motion presses it in, and released (lifts off)
        once that motion alone no longer does. Master surfaces are built from shell
        elements, solid free faces and contact segments; a node-set master side (no
        facets) is skipped. Penetration is judged against each slave's initial side
        of the master. A slave that starts on a solid's free face is outside it, and
        one that starts *inside* a solid (:attr:`contacts_initially_inside` counts
        them) may leave and is only held from going deeper; one that starts on a
        shell or a contact segment, beside its rim or edge-on to it takes the side
        it is first squarely over.
        Nodes the kriged parts share with other parts should be anchored
        (:meth:`KrigingControlPoints.addMeshedPoints`): a loose one deforms the
        neighbouring part. Its facets with such a corner move in part; they are
        held off the partner nodes like kriged facets whose other corners are
        fixed (only the kriged corners give way), but the rest of that part does
        not follow, and the kriged nodes are not kept out of them. A
        :class:`UserWarning` counts such nodes (:attr:`contacts_unanchored`).
        A node is also tested along its path since the previous substep, so a thin
        master (a solid thinner than a substep's motion) is not tunnelled.

        When the active set is still changing after ``max_iter`` passes, the last
        corrections are solved for anyway and the morph goes on; afterwards
        :attr:`contacts_unconverged` (substeps that ended so) and
        :attr:`contacts_penetrating` (nodes still inside their required gap) say how
        far to trust it. A :class:`UserWarning` is issued when the check
        (:attr:`contacts_change`) finds something new, or, without the check, when
        either count is non-zero; unconverged substeps alone are not warned of when
        the check finds nothing.

        Slave nodes that are *themselves* control points are left alone: their
        position is prescribed outright (they are what keeps the kriged part attached
        to the rest of the model), so there is nowhere to push them. If such a node
        penetrates, the prescribed motion does -- fix the target, or exclude the node
        from the control set. Master surfaces are read from the model deck as it
        stands, so when the contact partners move too, apply their motion *before*
        morphing (``scripts/interpolateByKriging.py`` does).
        """
        self._enforce_contacts = True
        self._contact_opts = {"substeps": int(substeps), "tol": float(tol),
                              "max_iter": int(max_iter), "offset": float(offset),
                              "thickness": bool(thickness)}
        self._contact_only = None if contacts is None else list(contacts)
        self._contact_reference = reference
        self._contact_check = bool(check)
        return self

    def checkQuality(self, enabled: bool = True) -> KrigingInterpolator:
        """Enable a mesh-quality self-check after morphing (opt in).

        Morphing can distort or invert elements. With this enabled, :meth:`run` and
        :meth:`morph` run :class:`~HBMToolbox.Tools.MeshQuality` on the morphed parts,
        store the :class:`~HBMToolbox.Tools.QualityReport` in :attr:`quality_report`,
        and print a warning if any element was flagged (negative volume, low scaled
        Jacobian, degenerate, ...). The morph result is returned unchanged either way.
        """
        self._check_quality = bool(enabled)
        return self

    def _run_quality_check(self, deck: Deck, parts) -> None:
        """Run and warn about mesh quality on ``deck`` (``parts=None`` -> all of it)."""
        if not self._check_quality:
            return
        from .quality import MeshQuality
        self.quality_report = MeshQuality(deck, parts=parts).run()
        self.quality_report.warn()

    # -- internals ------------------------------------------------------------
    def _part_facets(self, pids: Sequence[int]):
        """Master triangles and their known free sides for ``pids`` (:func:`part_facets`)."""
        return part_facets(self.deck, pids)

    def _side_facets(self, sid, styp):
        """``(triangles, orient)`` for a contact side (by its id ``sid`` and type ``styp``)."""
        none = ([], np.zeros(0, dtype=np.int8))
        if sid is None or styp is None:
            return none
        graph = self.graph
        kind = KrigingControlPoints._CONTACT_SIDE.get(int(styp))
        if kind == "part":
            return self._part_facets([int(sid)])
        if kind == "part_set":
            ps = graph.part_sets.get(int(sid))
            return self._part_facets([int(p) for p in ps.ids]) if ps else none
        tris: list[tuple[int, int, int]] = []
        if kind == "shell_set":
            es = graph.shell_sets.get(int(sid))
            if es is not None:
                tris = [tri for nodes in graph.elements_nodes(es.ids, "shell")
                        for tri in _fan(nodes)]
        elif kind == "segment_set":
            ss = graph.segment_sets.get(int(sid))
            if ss is not None:
                cols = [ss.segments.column(c) for c in ("n1", "n2", "n3", "n4")
                        if c in ss.segments.columns]
                tris = [tri for row in zip(*cols, strict=True) for tri in _fan(row)]
        return tris, np.zeros(len(tris), dtype=np.int8)       # node_set / ALL: no facets

    def _build_contact_surfaces(self):
        """Resolve enforced contacts to ``(kriged slave node ids, _MasterSurface)``.

        A contact card is read as :class:`~HBMToolbox.Tools.penetration.PenetrationChecker`
        reads it (``&parameters`` by value, the same side forms): a side is a part,
        a part set, a shell / segment / node set, or -- as a body model's one big
        contact is usually written -- every part (a blank SURFA on a single surface,
        SURFATYP / SURFBTYP 5), every part but an exempted set (6) or a
        ``*SET_PART_TREE`` branch (7).

        Two-sided contacts: kriged nodes on either side are projected onto the
        *other* side's non-kriged facets (both orientations), so a kriged part is
        corrected whether it is the slave or the master; parts kriged together are
        not checked against each other.

        Single-surface contacts (one side only, e.g.
        ``*CONTACT_AUTOMATIC_SINGLE_SURFACE`` over a ``*SET_PART`` or over every
        part): the kriged parts of the side are projected onto the surfaces of the
        *other* (non-kriged) parts of the same side, so a morphed part stays out of
        its neighbours. Penetration among parts kriged together, and a part folding
        onto itself, are not enforced (krige such parts in separate groups to keep
        them apart incrementally). A side that does not resolve is listed in
        :attr:`contacts_skipped`.
        """
        from .penetration import PenetrationChecker, _Card
        from .report import Skip

        graph = self.graph
        checker = PenetrationChecker(self.deck)
        kriged_parts = set(self._parts)
        kriged = set(graph.part_mesh(self._parts)[1])
        only = None if self._contact_only is None else {id(c) for c in self._contact_only}
        pairs: list[tuple[list[int], _MasterSurface]] = []
        # the other direction: (partner nodes that are not kriged, the kriged facets
        # of the contact side they must stay out of)
        self._contact_back: list[tuple[list[int], _MasterSurface]] = []
        self.contacts_skipped = []
        thick = bool(self._contact_opts.get("thickness"))
        kriged_ids = np.fromiter(sorted(kriged), dtype=np.int64, count=len(kriged))
        box = graph.node_coordinates_of(kriged_ids) if len(kriged_ids) else np.zeros((1, 3))
        travel = (float(np.linalg.norm(self.control.displacement, axis=1).max())
                  if len(self.control) else 0.0)
        lo, hi = box.min(axis=0), box.max(axis=0)

        def back(nodes, facets, card, node_thk, facet_thk, partly=False):
            """Register the partner ``nodes`` against the kriged ones of ``facets``.

            With ``partly`` the facets taken are those that move only in part: of
            a part that is not kriged, with some corners on the kriged parts (the
            nodes it shares with them). They are neither a master that stands
            still nor a kriged facet, so they are treated as kriged ones whose
            other corners are fixed -- those do not give way, the kriged corners
            do. Their own corners are not partners of them (they lie on them).
            """
            tris, orient = facets
            if not len(tris) or not nodes:
                return
            tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
            on = in_sorted(tris, kriged_ids)
            own = (on.any(axis=1) & ~on.all(axis=1)) if partly else on.all(axis=1)
            tris, orient = tris[own], np.asarray(orient)[own]
            if not len(tris):
                return
            # only partner nodes the kriged part can come near: within its travel,
            # the offset and a facet's size (no contact thickness is larger) of it
            skip = kriged | set(tris.ravel().tolist()) if partly else kriged
            ids = np.fromiter(sorted(set(nodes) - skip), dtype=np.int64)
            if not len(ids):
                return
            xyz = graph.node_coordinates_of(ids)
            corners = graph.node_coordinates_of(tris.ravel()).reshape(-1, 3, 3)
            size = float(np.linalg.norm(corners - np.roll(corners, 1, axis=1),
                                        axis=2).max())
            pad = travel + float(self._contact_opts.get("offset", 0.0)) + size
            # (facets moved in part are near their kriged corners: their own box)
            low, high = ((corners.min(axis=(0, 1)), corners.max(axis=(0, 1))) if partly
                         else (lo, hi))
            ids = ids[((xyz >= low - pad) & (xyz <= high + pad)).all(axis=1)]
            if not len(ids):
                return
            surf = _MasterSurface(tris, orient)
            if thick:
                self._attach_thickness(checker, card, surf, ids.tolist(),
                                       node_thk, facet_thk)
            self._contact_back.append((ids.tolist(), surf))
        resolvable = KrigingControlPoints._side_resolvable

        def detached(tris, orient):
            """``(tris, orient)`` less the facets a kriged node is a corner of.

            A kriged node shared with a part that is not kriged is a corner of
            that part's facets: its distance to them is 0 whatever happens, they
            are the nearest it has, and the neighbour it is moved into is never
            seen behind them. They are the node's own mesh, not a partner --
            :class:`~HBMToolbox.Tools.PenetrationChecker` leaves a node's
            neighbourhood out for the same reason.
            """
            if not len(tris):
                return tris, orient
            arr = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
            keep = ~in_sorted(arr, kriged_ids).any(axis=1)
            return arr[keep], np.asarray(orient)[keep]

        def side(sid, styp, all_parts=False):
            """``(parts or None, nodes, resolved)`` of one contact side."""
            parts = checker._side_parts(sid, styp, all_parts)
            if parts is not None:
                return parts, set(graph.part_mesh(parts)[1]) if parts else set(), True
            if resolvable(sid, styp):
                return None, KrigingControlPoints._contact_side_nodes(graph, sid, styp), True
            return None, set(), False

        for kw in self.deck.keywords:
            if not isinstance(kw, ContactKeyword) or "TIED" in kw.name.upper():
                continue
            if only is not None and id(kw) not in only:
                continue
            card = _Card(kw, graph)                          # &parameters by value
            surfa, surfatyp, surfb, surfbtyp = (
                card[f] for f in ("surfa", "surfatyp", "surfb", "surfbtyp"))
            # An unresolved &parameter reads as None but is not blank: kw["surfb"] says
            # which. A blank SURFB is the single-surface form -- unless SURFBTYP is 5.
            two_sided = checker._two_sided(card) or (surfb is None and kw["surfb"] is not None)
            # ... and a blank SURFA of the single-surface form is every part, which an
            # unresolved one is not: it names a side this cannot find
            all_parts = not two_sided and not checker._defined(kw["surfa"])
            a_parts, a_nodes, a_ok = ((None, set(), False)
                                      if surfa is None and kw["surfa"] is not None
                                      else side(surfa, surfatyp, all_parts))
            b_parts, b_nodes, b_ok = ((None, set(), True) if not two_sided
                                      else side(surfb, surfbtyp))
            unresolved = [f"{name} (type {typ})" for name, ok, typ in
                          (("SURFA", a_ok, surfatyp), ("SURFB", b_ok, surfbtyp)) if not ok]
            if unresolved:
                self.contacts_skipped.append(Skip(
                    _contact_label(kw), f"{' and '.join(unresolved)} not resolved here: "
                                        "not enforced"))
                continue

            if two_sided:
                s_thk, m_thk = (card["sast"], card["sfsat"]), (card["sbst"], card["sfsbt"])
                for own, own_parts, own_id, own_typ, opp, opp_parts, opp_id, opp_typ in (
                    (a_nodes, a_parts, surfa, surfatyp, b_nodes, b_parts, surfb, surfbtyp),
                    (b_nodes, b_parts, surfb, surfbtyp, a_nodes, a_parts, surfa, surfatyp),
                ):
                    slaves = sorted(own & kriged)
                    if not slaves:
                        continue
                    node_thk, facet_thk = ((s_thk, m_thk) if own is a_nodes
                                           else (m_thk, s_thk))
                    # parts kriged together are not checked against each other
                    if opp_parts is not None:
                        tris, orient = self._part_facets(
                            [p for p in opp_parts if p not in kriged_parts])
                    else:
                        tris, orient = self._side_facets(opp_id, opp_typ)
                    tris, orient = detached(tris, orient)
                    if len(tris):
                        surf = _MasterSurface(tris, orient)
                        if thick:
                            self._attach_thickness(checker, card, surf, slaves,
                                                   node_thk, facet_thk)
                        pairs.append((slaves, surf))
                    # ... and the partner's nodes out of this side's kriged facets
                    back(opp, (self._part_facets([p for p in own_parts
                                                  if p in kriged_parts])
                               if own_parts is not None
                               else self._side_facets(own_id, own_typ)),
                         card, facet_thk, node_thk)
                    # ... and out of its facets that the kriged parts move in part
                    back(opp, (self._part_facets([p for p in own_parts
                                                  if p not in kriged_parts])
                               if own_parts is not None
                               else self._side_facets(own_id, own_typ)),
                         card, facet_thk, node_thk, partly=True)
            else:                                            # single-surface (self) contact
                slaves = sorted(a_nodes & kriged)
                masters = [p for p in a_parts or () if p not in kriged_parts]
                facets = self._part_facets(masters) if (slaves and masters) else None
                tris, orient = detached(*facets) if facets else ([], None)
                thk = (card["sast"], card["sfsat"])
                if len(tris):
                    surf = _MasterSurface(tris, orient)
                    if thick:
                        self._attach_thickness(checker, card, surf, slaves, thk, thk)
                    pairs.append((slaves, surf))
                if slaves and masters:
                    back(graph.part_mesh(masters)[1],
                         self._part_facets([p for p in a_parts if p in kriged_parts]),
                         card, thk, thk)
                    back(graph.part_mesh(masters)[1], facets, card, thk, thk,
                         partly=True)
        return pairs

    @staticmethod
    def _attach_thickness(checker, card, surf, slaves, node_thk, facet_thk) -> None:
        """Hang the contact thicknesses on ``surf`` (``enforceContacts(thickness=True)``):
        ``surf.facet_thk`` per facet (0 on a solid's free face, else the mean of its
        corners') and ``surf.slave_thk`` per entry of ``slaves``, both as
        :class:`~HBMToolbox.Tools.PenetrationChecker` reads them for ``card``."""
        corner = checker.contact_thickness(surf.node_ids, card, *facet_thk, as_node=False)
        surf.facet_thk = np.where(surf.orient == 1, 0.0,
                                  corner[surf._tri_idx].mean(axis=1))
        surf.slave_thk = checker.contact_thickness(slaves, card, *node_thk)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _drift_basis(self, pts: np.ndarray) -> np.ndarray:
        """The drift design matrix ``P`` (``(n, m)``) for the configured drift."""
        return _drift_basis(pts, self._drift_name)

    def _kernel_matrix(self, q: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``K(r(q_i, x_j))`` as an ``(len(q), len(x))`` matrix.

        ``r`` is the configured distance: Euclidean (SciPy ``cdist``) by default, or
        the edge-graph shortest path when :meth:`setDistance` selected it (the graph
        is built here, on first use).
        """
        return _kernel_matrix(q, x, self._kernel_name, self._solved_metric(), self._scale)

    def _solved_metric(self) -> _EdgeGraphMetric | None:
        """The distance metric to solve/evaluate with: ``None`` for Euclidean, else
        the edge-graph metric, built on first use."""
        if self._distance_name == "euclidean":
            return None
        if self._metric is None:
            self._metric = self._build_edge_metric()
        return self._metric

    def _build_edge_metric(self) -> _EdgeGraphMetric:
        """Build the edge-graph distance metric over the distance parts' mesh."""
        parts = self._distance_parts if self._distance_parts is not None else self._parts
        if not parts:
            raise ValueError(
                "edge-graph distance needs a mesh; call add_part (or setDistance("
                "'edge_graph', parts=[...])) before solving")
        return _EdgeGraphMetric.from_deck(self.deck, parts, log=self._log,
                                          reference=self._distance_reference,
                                          disconnected=self._distance_disconnected)

    def _solve(self) -> None:
        """Factor and solve the dual-kriging system for the field coefficients."""
        if not self.control:
            raise ValueError("no control points; call addControlPoints / addControlNodes")
        self._solve_arrays(self.control.initial, self.control.displacement)

    def _settings_key(self) -> tuple:
        """What, besides the control geometry, a factorisation is only valid for."""
        return (self._kernel_name, self._drift_name, float(self._nugget or 0.0),
                self._scale)

    def _cached_factors(self, X: np.ndarray):
        """What is already held for control geometry ``X``: ``(payload, kind)``, or
        ``None``.

        Asked *before* the dual matrix is assembled, not after. ``A`` is wanted only
        to factorise (and for the least-squares fallback), so on a hit the whole
        assembly is dead work -- and it is not small: the kernel block alone is an
        ``N x N`` distance matrix. Measured on the 4000-point set of an interactive
        blend, 120 ms to rebuild ``A`` against 29 ms for the back-substitution it
        feeds, so looking first is what makes the re-solve the cheap thing the
        factorisation cache promises.

        ``kind`` says what the payload is: ``lu`` the LU factors, ``pinv`` the
        pseudo-inverse of a singular system, or ``lstsq`` -- a marker carrying no
        payload, meaning this geometry has needed least squares once already (see
        :meth:`_least_squares`).

        Several geometries are held, not one, because the active-set loop asks for
        two in turn and one slot would keep evicting the one it is about to want --
        see :data:`_FACTOR_CACHE`. A hit moves its entry to the front.
        """
        settings, metric = self._settings_key(), self._solved_metric()
        for i, entry in enumerate(self._factor):
            if (entry[0] == settings and entry[1] is metric
                    and entry[2].shape == X.shape and np.array_equal(entry[2], X)):
                if i:
                    self._factor.insert(0, self._factor.pop(i))
                return entry[3], entry[4]
        return None

    def _remember(self, X: np.ndarray, payload, kind: str) -> None:
        """Hold ``payload`` for control geometry ``X``, evicting the least used."""
        settings, metric = self._settings_key(), self._solved_metric()
        self._factor = [e for e in self._factor
                        if not (e[0] == settings and e[1] is metric
                                and e[2].shape == X.shape and np.array_equal(e[2], X))]
        self._factor.insert(0, (settings, metric, X.copy(), payload, kind))
        del self._factor[_FACTOR_CACHE:]

    def _drift_map(self, X: np.ndarray) -> np.ndarray | None:
        """``T`` (``(4, r)``) that cuts the affine drift down to what ``X`` spans, or
        ``None`` when ``X`` spans three dimensions (or the drift is not affine).

        Control points that are all coplanar (a flat interface, a planar slice) or
        colinear say nothing about how the motion changes across their plane, and
        the drift basis ``[1, x, y, z]`` over them is rank-deficient. LU does not
        reliably notice -- the pivot comes out as a rounding error, not zero, and
        the "solution" is coefficients of 1e15 that do not even reproduce the
        control points -- and the minimum-norm answer of a least-squares solve
        depends on where the global origin is: a plane moved along its normal came
        back sheared. So the drift is given only the directions the points span:
        ``P T = [1, (x - c) . e1, ...]`` with ``c`` their centroid and ``e`` their
        principal directions. The motion then has no gradient across the plane (a
        translated plane translates everything), and the coefficients go back into
        the full basis as ``a = T a_r``, so the field is stored as ever.

        The points count as flat when they leave their plane by less than 1e-7 of
        their extent -- coordinates written to seven digits.
        """
        if _DRIFTS[self._drift_name] != 4 or not len(X):
            return None
        c = X.mean(axis=0)
        _u, s, vt = np.linalg.svd(X - c, full_matrices=False)
        rank = int((s > 1e-7 * s[0]).sum()) if s[0] > 0.0 else 0
        if rank == 3:
            return None
        e = vt[:rank]                                # (rank, 3) directions spanned
        T = np.zeros((4, 1 + rank))
        T[0, 0] = 1.0
        T[0, 1:] = -e @ c
        T[1:, 1:] = e.T
        return T

    def _dual_matrix(self, X: np.ndarray, n: int, m: int, T=None) -> np.ndarray:
        """The saddle matrix ``[[K, P], [P^T, 0]]`` over control positions ``X``
        (``P`` cut down by ``T``, see :meth:`_drift_map`; ``m`` its column count)."""
        K = self._kernel_matrix(X, X)
        if not isinstance(K, np.ndarray):           # a compact kernel's sparse block
            K = K.toarray()
        if self._nugget:
            K[np.diag_indices(n)] += self._nugget
        P = self._drift_basis(X)                    # (n, m)
        if T is not None:
            P = P @ T
        A = np.zeros((n + m, n + m), dtype=np.float64)
        A[:n, :n] = K
        A[:n, n:] = P
        A[n:, :n] = P.T
        return A

    def _factorisation(self, A: np.ndarray, X: np.ndarray):
        """Factor the dual system, and hold the factors against control *geometry*.

        ``A`` depends only on where the control points are -- the kernel between
        them and the drift basis over them -- and never on where they go. So a
        second prescribed motion over the same points is a back-substitution:
        measured on a 4000-point set, 1.85 s to factorise against 12 ms to solve
        after it. An interactive positioner re-drives the same spread sample of
        the same bodies every time the mouse button comes up, and that is the
        difference between waiting out each pull and not.
        :meth:`_cached_factors` is the lookup half, asked before ``A`` is built.

        LU with partial pivoting rather than ``solve(assume_a="sym")``: the saddle
        system is symmetric indefinite, and SciPy's Bunch-Kaufman path for that is
        three times slower here for the same answer (residual 3.5e-12 either way,
        and the field reproduces its control points to the same figure). ``None``
        when the matrix is singular -- the caller falls back to least squares.
        """
        from scipy.linalg import LinAlgWarning, lu_factor

        try:
            with warnings.catch_warnings():
                # An exactly singular matrix is a warning here and inf/nan out of
                # lu_solve, where the old path raised. Made an error so the one
                # answer that is not a solution cannot be mistaken for one.
                warnings.simplefilter("error", LinAlgWarning)
                factors = lu_factor(A)
        except (np.linalg.LinAlgError, LinAlgWarning, ValueError):
            return None
        self._remember(X, factors, "lu")
        return factors

    def _least_squares(self, A: np.ndarray, X: np.ndarray, rhs: np.ndarray,
                       repeat: bool) -> np.ndarray:
        """The minimum-norm solution of a singular dual system, held if it recurs.

        A control set that does not span three dimensions -- a flat interface, a
        planar slice, the coplanar anchors a contact active set collects off one
        face -- leaves the affine drift rank-deficient, and the saddle system with
        it. The answer is then the minimum-norm least-squares solution, and there is
        no LU factorisation to hold, so before this the whole thing was recomputed
        on every re-solve: profiled on a 2 116-node contact morph, four solves of one
        2124 x 2124 singular system, 5.0 s of an 8.5 s run.

        Two things fix that, and which one is right depends on how often the same
        geometry comes back:

        * the driver. SciPy defaults to ``gelsd`` (a divide-and-conquer SVD);
          ``gelsy`` reaches the same minimum-norm solution by complete orthogonal
          factorisation in a fifth of the time -- 0.38 s against 1.90 s here, with
          the residual and the solution norm agreeing to the digits printed.
        * holding a pseudo-inverse. That costs an SVD (2.10 s) but turns every
          later solve into one matrix product (1.5 ms).

        So a geometry seen once is solved with ``gelsy`` and only *marked*; a
        geometry that comes back is worth the pseudo-inverse, which is then cached
        like the LU factors and answers every solve after it. One-shot morphs pay
        the cheaper path, active-set loops amortise the dearer one.
        """
        from scipy.linalg import lstsq, pinv

        if repeat:
            inverse = pinv(A)
            self._remember(X, inverse, "pinv")
            return inverse @ rhs
        self._remember(X, None, "lstsq")
        return lstsq(A, rhs, lapack_driver="gelsy")[0]

    def _solve_arrays(self, X: np.ndarray, d: np.ndarray) -> None:
        """Solve the dual-kriging system for explicit control positions/motion.

        ``X`` is the ``(N, 3)`` control initial positions and ``d`` the ``(N, 3)``
        prescribed motion. Sets :attr:`_field`; reused by :meth:`_solve` (the
        configured control set) and by the contact active-set loop (the control set
        augmented with projected contact anchors).
        """
        from scipy.linalg import lu_solve

        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
        n = len(X)
        m = _DRIFTS[self._drift_name]
        T = self._drift_map(X)                  # a flat control set: fewer drift terms
        if T is not None:
            m = T.shape[1]
        sol = None
        if _KERNELS[self._kernel_name].compact and self._solved_metric() is None:
            sol = self._solve_sparse(X, d, m, T)
        if sol is not None:
            self._finish_solve(X, sol, n, "sparse")
            return
        if n > _DENSE_SOLVE_WARN and not self._warned_dense:
            self._warned_dense = True
            warnings.warn(
                f"kriging: {n} control points. The dual system is dense, so this "
                f"solve costs O(n^3) time and an {n + m}x{n + m} matrix of memory, "
                f"and it is re-solved on every contact active-set pass. Past about "
                f"{_DENSE_SOLVE_WARN} points thin the control set -- addMeshedPoints "
                f"on a fine interface is the usual source -- rather than waiting it "
                f"out.",
                stacklevel=2,
            )

        rhs = np.zeros((n + m, 3), dtype=np.float64)
        rhs[:n] = d
        # A is assembled only when it is actually needed -- to factorise, or for the
        # least-squares fallback. A re-solve over the same control geometry answers
        # from the held factors and never touches it.
        A = None
        held = self._cached_factors(X)
        if held is None:
            A = self._dual_matrix(X, n, m, T)
            factors = self._factorisation(A, X)
            held = (factors, "lu") if factors is not None else None
        sol = None
        if held is not None:
            payload, kind = held
            if kind == "lu":
                sol = lu_solve(payload, rhs)
            elif kind == "pinv":
                sol = payload @ rhs
        if sol is None or not np.isfinite(sol).all():
            # Still singular (coincident control points without a nugget, a kernel
            # whose drift need is not met): take the minimum-norm solution.
            if A is None:
                A = self._dual_matrix(X, n, m, T)
            sol = self._least_squares(A, X, rhs,
                                      repeat=held is not None and held[1] == "lstsq")
        if T is not None:
            sol = np.vstack([sol[:n], T @ sol[n:]])
        self._finish_solve(X, sol, n, "dense")

    def _finish_solve(self, X: np.ndarray, sol: np.ndarray, n: int, how: str) -> None:
        """Hold the solved coefficients ``sol`` (``(n+m, 3)``) as :attr:`_field`."""
        metric = self._solved_metric()
        self._field = KrigingField(X, sol[:n], sol[n:], self._kernel_name,
                                   self._drift_name, metric, self._scale)
        gaps = ("" if metric is None or not metric.gap_fraction else
                f", {100.0 * metric.gap_fraction:.0f}% of pairs measured across a gap")
        scale = "" if self._scale is None else f" (scale {self._scale:g})"
        self._log(f"solved kriging ({how}): {n} control point(s), kernel "
                  f"{self._kernel_name!r}{scale}, drift {self._drift_name!r}, "
                  f"nugget {self._nugget}{gaps}")

    def _solve_sparse(self, X: np.ndarray, d: np.ndarray, m: int,
                      T=None) -> np.ndarray | None:
        """Solve the dual system of a compact kernel sparsely; ``None`` to fall back.

        The kernel block ``K`` of a Wendland kernel is sparse and symmetric positive
        definite, but the saddle system around it is neither -- its drift rows are
        dense. So the drift is eliminated instead (a Schur complement on the
        ``m <= 4`` drift unknowns)::

            K b + P a = d,   P^T b = 0
            =>  S a = P^T K^-1 d,   S = P^T K^-1 P,   b = K^-1 (d - P a)

        which needs ``m + 3`` solves with ``K``: a sparse LU up to
        :data:`_SPARSE_DIRECT` control points, conjugate gradients above it (see
        :class:`_SparseSPD`). A flat control set has had its drift cut down
        (``T``, :meth:`_drift_map`), so ``S`` is regular; the pseudo-inverse is a
        guard, and ``b`` makes ``K b + P a = d`` hold either way. The LU, ``K^-1 P``
        and ``S^+`` depend on the control geometry only and are cached like the dense
        factors (kind ``sparse``).

        ``None`` when ``K`` is singular (coincident control points without a
        nugget) or the answer is not finite: the caller then takes the dense path
        with its least-squares fallback, and that geometry stays on it. Past
        :data:`_SPARSE_DIRECT` points the solves are conjugate gradients, and one that
        does not converge raises :class:`numpy.linalg.LinAlgError` rather than falling
        back to the dense path.
        """
        from scipy.linalg import pinv
        from scipy.sparse import identity

        held = self._cached_factors(X)
        if held is not None and held[1] != "sparse":
            return None                         # this geometry already needed the dense path
        P = self._drift_basis(X) if m else None
        if T is not None:
            P = P @ T
        if held is None:
            K = _compact_matrix(X, X, self._kernel_name, self._scale).tocsc()
            if self._nugget:
                K = (K + self._nugget * identity(len(X), format="csc")).tocsc()
            try:
                lu = _SparseSPD(K)
            except RuntimeError:                # "Factor is exactly singular"
                return None
            KiP = Spinv = None
            if m:
                # CG runs only above _SPARSE_DIRECT: a failure here has no dense path
                # behind it and raises (LinAlgError) whatever the two limits are
                KiP = lu.solve(np.ascontiguousarray(P))
                Spinv = pinv(P.T @ KiP, rtol=1e-10)
            self._remember(X, (lu, KiP, Spinv), "sparse")
        else:
            lu, KiP, Spinv = held[0]
        Kid = lu.solve(np.ascontiguousarray(d))
        if m:
            a = Spinv @ (P.T @ Kid)
            b = Kid - KiP @ a
            if T is not None:
                a = T @ a
        else:
            a, b = np.zeros((0, 3)), Kid
        sol = np.vstack([b, a])
        return sol if np.isfinite(sol).all() else None

    def _eval(self, q: np.ndarray) -> np.ndarray:
        """Field displacement at points ``q`` (``(M,3)``), in bounded blocks.

        The active-set loop evaluates this on *every* morphed node, twice per pass,
        so it has to be the chunked path: one unchunked block is an ``M x N`` kernel
        matrix, and on a 120 000-node part driven by 1 500 control points that is
        1.4 GB in a single allocation (plus as much again in ``cdist`` temporaries)
        where :data:`_EVAL_CHUNK` holds it to 98 MB.
        """
        return self._field.displacement(q)

    def _apply_field(self, deck: Deck, node_ids=None) -> int:
        """Move ``deck``'s nodes by the solved displacement field; returns moved count.

        With ``node_ids`` only those nodes are moved (the rest stay put); otherwise
        every node of the deck is moved.
        """
        return self._field.morph(deck, node_ids, progress=self._progress)

    def morph(self, deck: Deck, node_ids=None) -> Deck:
        """Apply the displacement field to ``deck`` in place; returns ``deck``.

        Solves the kriging system on first use. With ``node_ids`` only those nodes
        are moved -- e.g. morph just the kriged parts' nodes within a wider deck that
        also carries their (unmoved) neighbours, so the result stays connected. When
        contact enforcement is enabled (:meth:`enforceContacts`) this runs the
        incremental active-set morph instead of the one-shot field.
        """
        if self._enforce_contacts:
            watch = self._contact_watch(deck, node_ids)
            self._morph_with_contacts(deck, node_ids)
            self._contact_verdict(deck, watch)
        else:
            if self._field is None:
                self._solve()
            self._apply_field(deck, node_ids)
        self._run_quality_check(deck, self._parts)
        return deck

    # -- public evaluation ----------------------------------------------------
    def field(self) -> KrigingField:
        """The solved :class:`KrigingField` -- a reusable *shape mode*.

        Solves the kriging system on first use (and reuses it afterwards). The
        returned field evaluates and morphs on its own, and because the field is
        linear in the prescribed motion it can be amplified (``0.5 * field``) and
        superposed (``field_a + field_b``) without re-solving -- see
        :class:`KrigingField` for what that does and does not preserve.

        With contact enforcement (:meth:`enforceContacts`) this is the
        *unconstrained* field; the active-set correction happens during
        :meth:`morph` / :meth:`run` and is not part of a reusable mode.
        """
        if self._field is None:
            self._solve()
        return self._field

    def displacement(self, points) -> np.ndarray:
        """Evaluate the displacement field at arbitrary ``points`` (``(M, 3)``).

        Solves the kriging system on first use (and reuses it afterwards). Returns
        the ``(M, 3)`` displacement array; add it to ``points`` for moved positions.
        """
        return self.field().displacement(points)

    # -- run ------------------------------------------------------------------
    def run(self) -> HBMToolbox.DynaParser.model.deck.Deck:  # noqa: F821 (doc xref)
        """Solve, morph the parts and return a new Deck of the kriged parts only.

        The returned deck holds the morphed parts' ``*PART`` cards, their elements
        and supporting properties, and their nodes moved by the displacement field.
        The input deck is left untouched.
        """
        if not self._parts:
            raise ValueError("no parts to morph; call add_part(pid) / addParts(pids)")
        if not self.control:
            raise ValueError("no control points; call addControlPoints / addControlNodes")

        out = self.deck.reduce(parts=self._parts)
        self._log(f"extracted {len(self._parts)} part(s): {self._parts}")
        if self._enforce_contacts:
            watch = self._contact_watch(self.deck, None)
            moved = self._morph_with_contacts(out)
            self._contact_verdict(self.deck, watch, moved_in=out)
        else:
            self._solve()
            moved = self._apply_field(out)
        self._log(f"morphed {moved} node(s) of the kriged parts")
        self._run_quality_check(out, None)      # `out` holds only the kriged parts
        return out

    @staticmethod
    def _prescribed_mask(points: np.ndarray, control_init: np.ndarray) -> np.ndarray:
        """Which of ``points`` already sit on a control point (so are not free).

        Matched by *coincident* initial position: control points built from the
        model (interface nodes, tied masters, ``add_nodes``) carry the very
        coordinates the morphed nodes are read from, so the match is exact and needs
        no tolerance -- a node merely *close* to a control point is still free.
        """
        if len(control_init) == 0 or len(points) == 0:
            return np.zeros(len(points), dtype=bool)
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(np.asarray(control_init, dtype=np.float64)).query(
            points, workers=-1)
        return dist == 0.0

    def _reference_resolver(self):
        """``nid -> xyz`` for the coordinates the contact sides are judged from.

        The ``reference`` given to :meth:`enforceContacts` (a callable, or an
        ``(ids, xyz)`` table; nodes it does not name read from the model), else the
        model as it stands.
        """
        reference = self._contact_reference
        graph = self.graph
        if reference is None:
            return graph.node_coordinates
        if callable(reference):
            return reference
        ids = np.asarray(reference[0], dtype=np.int64).ravel()
        xyz = np.asarray(reference[1], dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ids, kind="stable")
        ids, xyz = ids[order], xyz[order]

        def resolve(nid):
            i = int(np.searchsorted(ids, int(nid)))
            if i < len(ids) and ids[i] == int(nid):
                return xyz[i]
            return graph.node_coordinates(int(nid))
        return resolve

    def _contact_watch(self, deck: Deck, node_ids):
        """``(ids, coordinates, findings)`` round the nodes about to be morphed, before
        the morph (for :meth:`_contact_verdict`); ``None`` without the check."""
        self.contacts_change = None
        if not self._contact_check:
            return None
        from .morph import _touching
        nids = self.graph.part_mesh(self._parts)[1] if node_ids is None else node_ids
        ids = sorted_unique(np.fromiter((int(n) for n in nids), dtype=np.int64))
        start = deck.geometry.coordinates_of(ids)
        return ids, start, _touching(deck, ids, start)

    def _contact_verdict(self, deck: Deck, watch, moved_in: Deck | None = None) -> None:
        """What the morph added in ``deck``'s contacts round the morphed nodes
        (:attr:`contacts_change`), and a warning when there is any. ``moved_in``: the
        deck that holds the morphed coordinates when it is not ``deck`` (:meth:`run`
        morphs a reduced copy); they are put into ``deck`` for the check and taken
        out again, leaving it as it was."""
        if watch is None:
            return
        from .morph import _contact_change, _touching
        ids, start, before = watch
        tol = float(self._contact_opts["tol"])
        if moved_in is None:
            end = deck.geometry.coordinates_of(ids)
            after = _touching(deck, ids, np.vstack([start, end]))
            change = _contact_change(before, after, tol=tol, graph=deck.graph)
        else:
            end = moved_in.geometry.coordinates_of(ids)
            with _coordinates_put(deck, ids, end):
                after = _touching(deck, ids, np.vstack([start, end]))
                change = _contact_change(before, after, tol=tol, graph=deck.graph)
        self.contacts_change = change
        if change.ok:
            return
        unsettled = (f"; {self.contacts_unconverged} substep(s) ended with the active "
                     "set still changing (raise max_iter or substeps)"
                     if self.contacts_unconverged else "")
        self._log(f"  {change.summary()}")
        warnings.warn(f"contact enforcement: {change.summary()}{unsettled}", stacklevel=3)

    def _morph_with_contacts(self, deck: Deck, node_ids=None) -> int:
        """Incremental active-set morph that keeps kriged parts out of their contacts.

        Splits the prescribed motion into ``substeps``; after each increment any
        kriged contact node that has crossed a master surface -- or ended, or passed
        through, within its required gap of it -- is held on it as a control point,
        and the field is re-solved (repeated until the active set is stable) so the
        part interior follows. Contact is per surface: a node records the surfaces
        holding it, only those shape its target, and it is released from each
        separately. Contact is frictionless: the target is the prescribed-only
        position projected onto the tangent plane(s) of the holding surfaces, each
        offset by the node's required gap (``min(offset, its initial gap)``; with
        ``thickness`` the offset grows by the half contact thicknesses), so the
        node slides along them as the prescribed motion goes on. There is one control
        row per node. Writes the final positions of the morphed nodes into ``deck``
        and returns their count.

        A node that is not held is also tested along its path since the previous
        substep, so a thin master cannot be tunnelled. When the active set is still
        changing after ``max_iter`` passes the last targets are solved for anyway;
        :attr:`contacts_unconverged` / :attr:`contacts_penetrating` count the substeps
        that ended so and the nodes still inside their required gap at the end, and
        a warning is issued.

        ``node_ids`` are the nodes to morph (default: the kriged parts' nodes);
        coordinates are read from -- and contact masters resolved against -- the
        model graph, so this works both on a reduced kriged-only deck (from
        :meth:`run`) and in place on a full model (from :meth:`morph`).
        """
        graph = self.graph
        opts = self._contact_opts
        steps, tol = int(opts["substeps"]), float(opts["tol"])
        max_iter, offset = int(opts["max_iter"]), float(opts["offset"])
        self.contacts_unconverged = 0
        self.contacts_penetrating = 0

        morph_nids = (graph.part_mesh(self._parts)[1] if node_ids is None
                      else [int(n) for n in node_ids])
        index = {nid: i for i, nid in enumerate(morph_nids)}
        X0 = graph.node_coordinates_of(morph_nids)
        base_init = self.control.initial
        base_disp = self.control.displacement
        pos = X0.copy()

        # Resolve a node's current coords: a morphed node from `arr`, else fixed.
        kept: dict = {}

        def resolver(arr):
            return _MovingNodes(graph, index, arr, kept)

        surfaces = self._build_contact_surfaces()
        # A slave whose motion is already prescribed by a control point cannot be
        # pushed anywhere: its position is dictated by the interface/tied/explicit
        # anchors that keep the kriged part attached to the rest of the model.
        # Projecting it would append a *second* control row at the same initial
        # position with a contradictory target, making the dual system singular --
        # the solve then falls back to a min-norm least-squares fit that satisfies
        # neither and oscillates wildly. So drop those slaves from the active set.
        prescribed = self._prescribed_mask(X0, base_init)
        # Per surface: slave indices into `pos`, each slave's *free-side* sign and the
        # gap it requires. The side comes from the reference coordinates (the model
        # before anything -- the contact partners included -- moved). A slave that
        # starts within `tol` of the master has no side from its position (0): on a
        # solid's free face the outward side is known and taken at once; on a shell
        # or segment it is fixed lazily, the first time the slave clears the surface,
        # to the side it then lies on. The required gap is the offset, but never more
        # than the slave started with: it is not pushed out abruptly, nor let closer.
        ref_resolve = self._reference_resolver()

        def side_and_gap(surf, sd0, facet, beside, gap):
            """``(side, required gap, how many start inside a solid)`` of nodes that
            start at signed distance ``sd0`` from facets ``facet`` of ``surf``."""
            side = np.sign(sd0)
            touching = np.abs(sd0) <= tol
            side[touching] = surf.orient[facet[touching]]
            # beside the rim of an open surface the sign is of no side: it is fixed
            # like a touching node's, once the node is over the surface
            side[beside] = 0.0
            # A solid's free face has one free side whatever the node's start: a
            # node that starts *inside* the solid (an initial penetration) is not
            # on "its side" there. It may leave, and is held only from going deeper
            # than it started -- a negative required gap.
            solid = surf.orient[facet] == 1
            side[solid] = 1.0
            required = np.where(solid, np.minimum(gap, sd0),
                                np.minimum(gap, np.abs(sd0)))
            return side, required, int((solid & (sd0 < -tol)).sum())

        resolved: list[tuple[np.ndarray, _MasterSurface, np.ndarray, np.ndarray]] = []
        faced: list[list] = []
        sheet_of: list[list] = []
        skipped = inside = 0

        def face(ks, cps, nrm, facet, beside):
            """Give each slave of surface ``ks`` the side and the gap of the sheet
            its closest facet is now on.

            A side is a fact per sheet (:meth:`_MasterSurface.sheets`): the sheets
            either side of a junction, or of a gap the node is in, are wound each
            its own way, and the two normals may well point opposite ways. So when
            the nearest facet is on another sheet than the one the slave's side
            was read off, that side is put away and the new sheet's taken -- the
            one remembered from an earlier visit, or, on a first visit, the side
            of the facet's plane the node stood on after the last substep (had it
            gone through the sheet since, that is the far side, and it reads as
            penetrating). A node that stood *in* that plane -- one held at no gap
            and sliding from a sheet onto the next -- has no side from where it
            stood: it keeps the direction it was held off along, if the new
            facet's normal runs along it at all. The gap it requires there is the offset (and
            thicknesses), but no more than its distance from that facet in the
            reference. A held node is treated alike: what holds it is the sheet in
            its way, not the one behind it.
            """
            s_idx, surf, side, required = resolved[ks]
            sheet, memo, t_node, kept_off = sheet_of[ks]
            now = surf.sheets()[facet]
            for loc in np.flatnonzero(now != sheet):
                memo[(int(loc), int(sheet[loc]))] = (side[loc], required[loc])
                known = memo.get((int(loc), int(now[loc])))
                if known is None:
                    f, i = facet[loc], s_idx[loc]
                    a, b, c = (np.asarray(ref_resolve(int(n)), dtype=np.float64)
                               for n in surf.tri_nids[f])
                    at0 = _closest_point_on_triangles(X0[i], a[None], b[None], c[None])[0]
                    d0 = float(np.linalg.norm(X0[i] - at0))
                    gap = offset if t_node is None else \
                        offset + 0.5 * (t_node[loc] + surf.facet_thk[f])
                    if surf.orient[f] == 1:              # a solid's free face
                        if np.dot(X0[i] - at0, np.cross(b - a, c - a)) < 0.0:
                            d0 = -d0                     # started inside the solid
                        known = (1.0, min(gap, d0))
                    else:
                        v = float(np.dot(pos_prev[i] - cps[loc], nrm[loc]))
                        along = float(np.dot(kept_off[loc], nrm[loc]))
                        if beside[loc]:
                            here = 0.0
                        elif abs(v) > tol:
                            here = float(np.sign(v))
                        else:
                            here = float(np.sign(along)) if abs(along) > 0.5 else 0.0
                        known = (here, min(gap, d0))
                side[loc], required[loc] = known
                sheet[loc] = now[loc]

        def turned(ks, sd, beside, facet, at, pos_now, resolve):
            """Slaves of surface ``ks`` that now read the other side of it without
            having gone through anything.

            A contact's surface is many sheets -- a body model's one global contact
            is every part -- and a shell's normal says nothing of the sheet next to
            it. A node between two of them, in reach of neither, sees the sign of
            its distance turn when the other sheet becomes the nearest; that is not
            a crossing unless the node and the surface have moved, since it was
            last seen, as far as the two distances together. Such a node faces a
            new sheet, and its side is the one it lies on there. So does a node
            last seen beside the free border of an open sheet and now over it: it
            came round the rim, not through a facet (a path through one is found
            by the crossing test). A solid's free face is not asked: its normal
            says which side is free.
            """
            surf, side = resolved[ks][1], resolved[ks][2]
            sd_was, rim_was, at_was, own_was, own, facet_ref = faced[ks]
            travel = np.linalg.norm(at - at_was, axis=1)
            if len(own):
                travel = travel + np.linalg.norm(pos_now[own] - own_was, axis=1).max()
            if facet_ref is not None and self._contact_reference is not None:
                # first look: the surface was last seen in the reference, and a
                # partner may stand elsewhere now (a target laid over the model)
                corners = np.hstack([surf.tri_nids[facet_ref], surf.tri_nids[facet]])
                ids = sorted_unique(corners)
                moved = np.linalg.norm(
                    np.asarray([resolve(int(n)) for n in ids], dtype=np.float64)
                    - np.asarray([ref_resolve(int(n)) for n in ids], dtype=np.float64),
                    axis=1)
                travel = travel + moved[np.searchsorted(ids, corners)].max(axis=1)
            return ((side * sd < 0.0) & ~beside & (surf.orient[facet] == 0)
                    & (rim_was | (np.abs(sd) + np.abs(sd_was) > travel + tol)))
        for slaves, surf in surfaces:
            # A slave outside `morph_nids` is not one of the nodes being moved -- it
            # can happen whenever `node_ids` names a subset of the kriged parts --
            # and there is nothing to push, so it is not in the active set either.
            keep = [k for k, n in enumerate(slaves) if n in index]
            here = [slaves[k] for k in keep]
            s_idx = np.fromiter((index[n] for n in here), dtype=np.int64, count=len(here))
            free = ~prescribed[s_idx]
            skipped += int((~free).sum())
            s_idx = s_idx[free]
            if not len(s_idx):
                continue
            _, sd0, _, facet, rim = surf.closest(X0[s_idx], ref_resolve, with_facet=True,
                                                 with_border=True)
            gap, t_node = offset, None
            if surf.facet_thk is not None:
                t_node = surf.slave_thk[np.asarray(keep, dtype=np.int64)][free]
                gap = offset + 0.5 * (t_node + surf.facet_thk[facet])
            side, required, deep = side_and_gap(surf, sd0, facet, rim, gap)
            inside += deep
            resolved.append((s_idx, surf, side, required))
            # the sheet of the surface each slave's side and gap are of (see `face`),
            # what it had on the sheets it faced before, its contact thickness, and
            # the direction it was last kept off its sheet along
            sheet_of.append([surf.sheets()[facet].copy(), {}, t_node,
                             np.zeros((len(s_idx), 3))])
            # what each slave was last seen at (see `turned`): its distance, whether
            # beside, where it stood, and where the surface's own morphed nodes stood
            own = np.asarray([index[int(n)] for n in surf.node_ids if int(n) in index],
                             dtype=np.int64)
            faced.append([sd0.copy(), rim.copy(), X0[s_idx].copy(),
                          np.asarray([ref_resolve(int(morph_nids[i])) for i in own],
                                     dtype=np.float64).reshape(-1, 3), own, facet])

        # The other direction: a partner's node that is not morphed, against the
        # kriged facets. Such a node cannot be moved, so the facet gives way: its
        # corner nodes are held behind the plane through the node, at the gap the
        # node requires -- one more plane for each of them, like a master's.
        # A corner that is not morphed here (``node_ids`` names a subset) stays where
        # it is and does not give way: it is a row past the morphed ones of `ext`,
        # which appends those fixed corners to a positions array, and counts as
        # prescribed. The morphed corners of the same facet still give way.
        n_morph = len(morph_nids)
        fixed_row: dict[int, int] = {}
        back: list[tuple[np.ndarray, _MasterSurface, np.ndarray, np.ndarray,
                         np.ndarray]] = []
        seen: list[list] = []
        for nodes, surf in self._contact_back:
            ids = np.asarray([n for n in nodes if n not in index], dtype=np.int64)
            rows = [k for k, n in enumerate(nodes) if n not in index]
            if not len(ids) or not any(int(n) in index for n in surf.node_ids):
                continue                 # (a surface none of whose nodes is morphed here)
            Y = graph.node_coordinates_of(ids)
            Y_ref = np.asarray([ref_resolve(int(n)) for n in ids], dtype=np.float64)
            _, sd0, _, facet, rim = surf.closest(Y_ref, ref_resolve, with_facet=True,
                                                 with_border=True)
            gap = offset
            if surf.facet_thk is not None:
                gap = offset + 0.5 * (surf.slave_thk[np.asarray(rows, dtype=np.int64)]
                                      + surf.facet_thk[facet])
            side, required, deep = side_and_gap(surf, sd0, facet, rim, gap)
            inside += deep
            tri = np.fromiter(
                (index[int(n)] if int(n) in index
                 else n_morph + fixed_row.setdefault(int(n), len(fixed_row))
                 for n in surf.tri_nids.ravel()), dtype=np.int64).reshape(-1, 3)
            back.append((Y, surf, side, required, tri))
            # what the node was last seen at -- its distance, whether beside, where
            # it and the surface's morphed nodes stood: a node cannot change sides
            # without the two having moved that far (see the loop)
            own = np.unique(tri)
            own = own[own < n_morph]
            seen.append([sd0.copy(), rim.copy(), Y_ref,
                         np.asarray([ref_resolve(int(morph_nids[i])) for i in own]), own])
        fixed_xyz = (graph.node_coordinates_of(list(fixed_row)) if fixed_row
                     else np.zeros((0, 3)))

        def ext(arr):
            """``arr`` (rows of the morphed nodes) with the fixed corners appended."""
            return np.vstack([arr, fixed_xyz]) if len(fixed_xyz) else arr

        prescribed_x = np.concatenate([prescribed, np.ones(len(fixed_xyz), dtype=bool)])
        self._log(f"contact enforcement: {len(resolved)} surface(s), {len(back)} kriged "
                  f"surface(s) against partner nodes, {steps} substep(s)")
        if skipped:
            self._log(f"  {skipped} slave node(s) skipped: their motion is prescribed "
                      "by a control point")
        self.contacts_initially_inside = inside
        # A node the kriged parts share with a part that is not kriged, and that no
        # control point holds, drags that part's elements along: its surface is
        # then neither a master that stands still nor a kriged one, and nothing
        # keeps it out of its own neighbours. Anchor such nodes (addMeshedPoints).
        ids = np.asarray(morph_nids, dtype=np.int64)
        loose = 0
        if len(ids):
            pair_nodes, pair_parts = graph.part_node_pairs(graph.parts_of_nodes(ids))
            other = sorted_unique(pair_nodes[~np.isin(pair_parts, self._parts)])
            shared = np.flatnonzero(in_sorted(ids, other))
            loose = int((~prescribed[[index[int(n)] for n in ids[shared]]]).sum())
        self.contacts_unanchored = loose
        if loose:
            warnings.warn(
                f"enforceContacts: {loose} node(s) the kriged parts share with other "
                "parts are not held by a control point; they deform those parts, whose "
                "facets are kept off partner nodes but do not follow the morph -- "
                "anchor them (addMeshedPoints)",
                UserWarning, stacklevel=3)
        if inside:
            self._log(f"  {inside} slave node(s) start inside a solid master: free to "
                      "leave, held from going deeper")

        # morph index -> (indices into `resolved` of the surfaces holding the node,
        # target xyz). One control row per node, however many surfaces hold it.
        active: dict[int, tuple[set[int], np.ndarray]] = {}
        loc_of = [{int(i): loc for loc, i in enumerate(s_idx)} for s_idx, *_ in resolved]
        pos_prev = X0.copy()                 # where every node stood after the last substep
        # (kriged surface, partner node) -> (morph rows of the facet's corners that
        # give way, the weights of the facet point under the node, the plane normal
        # -- from the facet to the node)
        held: dict[tuple[int, int], tuple] = {}

        def solve_active(t: float) -> np.ndarray:
            if not active:
                return free_pos.copy()       # the field is the prescribed-only one
            aidx = np.fromiter(sorted(active), dtype=np.int64)
            X = np.vstack([base_init, X0[aidx]])
            d = np.vstack([t * base_disp,
                           np.asarray([active[i][1] for i in aidx]) - X0[aidx]])
            self._solve_arrays(X, d)
            return X0 + self._eval(X0)

        # The prescribed-only field: where every node would go if no contact held
        # it. It is the reference for release and the free (tangential) motion. It
        # is linear in the prescribed motion, so it is solved once, for all of it,
        # and each substep takes its share.
        self._solve_arrays(base_init, base_disp)
        free_full = self._eval(X0)
        free_pos = X0
        for k in range(1, steps + 1):
            t = k / steps
            free_last = free_pos
            free_pos = X0 + t * free_full
            # where a node would go from its last place by this substep's share of
            # the prescribed motion: what a held node's target is projected from
            ahead = pos_prev + (free_pos - free_last)

            # Release (separation), per (node, surface): a node held on a master
            # lifts off it once the prescribed motion *alone* no longer presses it
            # in -- it lies beyond the required gap -- and the node is free once no
            # surface holds it. The other active nodes are reactions, not drivers,
            # so the prescribed-only field is the right reference. The test is local
            # and directional -- does the prescribed move at the node point to the
            # free side of the contact tangent plane? -- so it is not fooled by a
            # thick master whose far side also reads "outside".
            if active:
                for ks, (s_idx, surf, side, required) in enumerate(resolved):
                    local = [loc for loc in range(len(s_idx))
                             if ks in active.get(int(s_idx[loc]), ((), None))[0]]
                    if not local:
                        continue
                    pinned = np.asarray([active[int(s_idx[loc])][1] for loc in local])
                    cps, _, nrm = surf.closest(pinned, resolver(pos))
                    # ... or it has slid off the rim of an open master: its free
                    # position is beside the surface, farther than the gap it needs
                    _c, sd_free, _n, beside = surf.closest(
                        free_pos[s_idx[local]], resolver(pos), with_border=True)
                    for kk, loc in enumerate(local):
                        idx, s = int(s_idx[loc]), side[loc]
                        off = beside[kk] and abs(sd_free[kk]) > required[loc] + tol
                        if off or (s != 0.0 and not beside[kk] and np.dot(
                                free_pos[idx] - cps[kk],
                                s * nrm[kk]) > required[loc] + tol):
                            active[idx][0].discard(ks)

            # ... and a facet held off a partner node once the prescribed motion
            # alone leaves the point under the node beyond the gap it requires
            free_x = ext(free_pos)
            for key in list(held):
                kb, j = key
                corners, w, sn = held[key]
                if np.dot(back[kb][0][j] - w @ free_x[corners], sn) \
                        > back[kb][3][j] + tol:
                    del held[key]
            giving = {int(i) for corners, _w, _sn in held.values() for i in corners}
            for idx in [i for i, (owners, _q) in active.items()
                        if not owners and i not in giving]:
                del active[idx]

            # Where each partner node stood over the kriged surface as the substep
            # began: the facet under it, the weights of the point under it on that
            # facet. The surface's motion there is what the node moves by, seen from
            # the surface -- the path that must not cross it (see `swept` below).
            prev_x = ext(pos_prev)
            resolve_prev = resolver(pos_prev)
            start_on = []
            for Y, surf, _side, _req, tri in back:
                cps0, _sd0, _n0, f0 = surf.closest(Y, resolve_prev, with_facet=True)
                corners0 = tri[f0]
                start_on.append((corners0, _barycentric(cps0, *prev_x[corners0]
                                                        .transpose(1, 0, 2))))

            # Grow / track: add newly penetrating nodes (or newly penetrated
            # surfaces) and follow the moving masters for the active ones, until the
            # active set is stable.
            settled = False
            # the planes a held node was given this substep, per (node, surface)
            # and facet: what tells a fold it sits in from a facet it left
            folds: dict[tuple[int, int], dict[int, tuple]] = {}
            for n_pass in range(max_iter):
                pos = solve_active(t)
                resolve = resolver(pos)
                pos_x = ext(pos)

                changed = False
                fresh = set()                        # nodes that became active this pass
                closest = []
                crossed: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
                for ks, (s_idx, surf, side, required) in enumerate(resolved):
                    cps, sd, nrm, facet, beside = surf.closest(
                        pos[s_idx], resolve, with_facet=True, with_border=True)
                    cps, sd, nrm, facet = surf.keep_sheet(
                        pos[s_idx], resolve, sheet_of[ks][0], tol, cps, sd, nrm, facet)
                    owned = np.fromiter(
                        (ks in active.get(int(i), ((), None))[0] for i in s_idx),
                        dtype=bool, count=len(s_idx))
                    face(ks, cps, nrm, facet, beside)
                    # on the same sheet, but its sign turned with nothing crossed
                    # (round a rim, a glancing facet): the side is the one the node
                    # lies on (a held node keeps its)
                    other = turned(ks, sd, beside, facet, pos[s_idx], pos, resolve) & ~owned
                    side[other] = np.sign(sd[other])
                    faced[ks][:4] = [sd.copy(), beside.copy(), pos[s_idx].copy(),
                                     pos[faced[ks][4]].copy()]
                    faced[ks][5] = None
                    # the direction a held node is kept off along: the facet normal
                    # on its side -- beside the rim the line from the rim to it
                    sn = side[:, None] * nrm
                    away = pos[s_idx] - cps
                    dist = np.linalg.norm(away, axis=1)
                    radial = beside & (dist > tol)
                    sn[radial] = away[radial] / dist[radial, None]
                    closest.append((cps, sn, facet))
                    # a node of no side here (in the plane of a web it reached at a
                    # junction) keeps the direction it was held off along before: the
                    # next sheet takes its side from that
                    keep = (side == 0.0) & ~radial
                    sheet_of[ks][3] = np.where(keep[:, None], sheet_of[ks][3], sn)
                    # initially-touching node on a shell: its side is the one it
                    # first clears the master to
                    fix = (side == 0.0) & (np.abs(sd) > tol) & ~beside
                    side[fix] = np.sign(sd[fix])
                    known = side != 0.0
                    # Beside an open master (the closest point on its free border)
                    # the sign is of no side: only the distance itself counts there.
                    depth = np.where(beside, np.abs(sd), side * sd)
                    new = (known | radial) & ~owned & (depth < required - tol)
                    # ... or it went through a facet on its way here (a thin master)
                    # (exactly: a segment that crosses the surface ends within its own
                    # length of it, and `sd` already says how far the end is)
                    reach = np.linalg.norm(pos[s_idx] - pos_prev[s_idx], axis=1)
                    maybe = np.nonzero(known & ~owned & (np.abs(sd) <= reach + tol))[0]
                    hit = np.zeros(len(s_idx), dtype=bool)
                    if len(maybe):
                        h, pts, nrms = surf.crossings(
                            pos_prev[s_idx[maybe]], pos[s_idx[maybe]], resolve,
                            side[maybe], tol)
                        hit[maybe[h]] = True
                        for j in np.nonzero(h)[0]:
                            crossed[(int(s_idx[maybe[j]]), ks)] = (pts[j], nrms[j])
                    for loc in np.nonzero(new | hit)[0]:
                        idx = int(s_idx[loc])
                        if idx in active:                     # penetrates one more surface
                            active[idx][0].add(ks)
                        else:                                 # newly penetrating
                            active[idx] = ({ks}, free_pos[idx])
                            fresh.add(idx)
                        changed = True

                # The partner nodes against the kriged facets: where one is inside
                # its required gap, the corners of the facet closest to it give way.
                bounds: list[tuple] = []
                for kb, (Y, surf, side, required, tri) in enumerate(back):
                    cps, sd, nrm, facet, beside = surf.closest(
                        Y, resolve, with_facet=True, with_border=True)
                    fix = (side == 0.0) & (np.abs(sd) > tol) & ~beside
                    side[fix] = np.sign(sd[fix])
                    # last seen beside the rim of an open sheet, now over it on the
                    # other side: it came round the rim, and its side is this one
                    # (unless a facet holds it off already)
                    round_rim = ((side * sd < 0.0) & ~beside & seen[kb][1]
                                 & (surf.orient[facet] == 0))
                    for j in np.flatnonzero(round_rim):
                        if (kb, int(j)) not in held:
                            side[j] = np.sign(sd[j])
                    depth = np.where(beside, np.abs(sd), side * sd)
                    # A node found on the other side of the surface is through it
                    # only if the two moved far enough since it was last seen for
                    # that. Where the kriged mesh has folded over itself, or a facet
                    # is seen at a glancing angle, the sign turns for a node that is
                    # nowhere near -- and holding the facet off it would drag the
                    # part across.
                    sd_was, rim_was, y_was, own_was, own = seen[kb]
                    travel = (np.linalg.norm(pos[own] - own_was, axis=1).max()
                              + np.linalg.norm(Y - y_was, axis=1))
                    doubt = ((sd * sd_was < 0.0) & ~beside & ~rim_was
                             & (np.abs(sd) + np.abs(sd_was) > travel + tol))
                    sd_was[~doubt], rim_was[~doubt] = sd[~doubt], beside[~doubt]
                    if not doubt.any():
                        # (while a node is in doubt the travel keeps counting from
                        # where the surface stood when it was last seen for sure)
                        seen[kb][2], seen[kb][3] = Y, pos[own].copy()
                    inner = ((side != 0.0) | beside) & ~doubt & (depth < required - tol)
                    rows = set(np.flatnonzero(inner).tolist())
                    rows.update(j for (b, j) in held if b == kb)
                    # ... or a facet went through the node during the substep (a
                    # coarse or fast part past a thin partner): at the end the two
                    # may be apart again and nothing reads as inside. The facet it
                    # went through is held back on the side the node came from.
                    # Only a node that ends clearly clear of its gap is asked: that is
                    # the case the test above misses, and one at its gap is that
                    # test's (the path seen from the surface is exact for a facet
                    # that translates, a hair off for one that deforms, and two rules
                    # for one node at the face would toss its target between them).
                    corners0, w0 = start_on[kb]
                    rel = Y - np.einsum("mk,mkd->md", w0,
                                        pos_x[corners0] - prev_x[corners0])
                    maybe = np.flatnonzero((side != 0.0) & ~doubt & ~beside
                                           & (depth > required + tol)
                                           & np.any(np.abs(rel - Y) > tol, axis=1))
                    swept = {}
                    if len(maybe):
                        h, _pt, _nr, f_hit = surf.crossings(
                            Y[maybe], rel[maybe], resolve_prev, side[maybe], tol,
                            with_facet=True)
                        swept = {int(maybe[i]): int(f_hit[i]) for i in np.flatnonzero(h)}
                    for j, f in swept.items():
                        rows.discard(j)
                        corners = tri[f]
                        a, b, c = pos_x[corners]
                        n = np.cross(b - a, c - a)
                        nlen = float(np.linalg.norm(n))
                        if nlen == 0.0:                      # a degenerate facet
                            continue
                        sn = side[j] * n / nlen
                        at = _closest_point_on_triangles(Y[j], a[None], b[None], c[None])
                        w = _barycentric(at, a[None], b[None], c[None])[0]
                        mobile = np.array([wi > 1e-3 and not prescribed_x[i]
                                           for i, wi in zip(corners, w, strict=True)])
                        if not mobile.any():
                            continue
                        if (kb, j) not in held:
                            changed = True
                        held[(kb, j)] = (corners, w, sn)
                        bounds.append((corners, w, mobile, Y[j], sn, required[j]))
                        for i in corners[mobile]:
                            if int(i) not in active:
                                active[int(i)] = (set(), ahead[i])
                                fresh.add(int(i))
                    for j in sorted(rows):
                        if (n_pass >= 4 or doubt[j]) and (kb, j) in held:
                            # Late passes keep the facet point and the direction a
                            # bound was last given: which of two facets meeting at
                            # an edge is the closest turns with every correction,
                            # and the corners hop sideways with it.
                            corners, w, sn = held[(kb, j)]
                            mobile = np.array([wi > 1e-3 and not prescribed_x[i]
                                               for i, wi in zip(corners, w, strict=True)])
                            bounds.append((corners, w, mobile, Y[j], sn, required[j]))
                            continue
                        corners = tri[facet[j]]
                        a, b, c = pos_x[corners]
                        v0, v1, v2 = b - a, c - a, cps[j] - a
                        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
                        denom = d00 * d11 - d01 * d01
                        if denom <= 0.0:                     # a degenerate facet
                            held.pop((kb, j), None)
                            continue
                        wb = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / denom
                        wc = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / denom
                        w = np.array([1.0 - wb - wc, wb, wc])
                        # From the facet to the node's side: the line from the
                        # closest point to the node, which at an edge or a corner
                        # of the surface does not jump between the facets meeting
                        # there as their normals do (turned round once the node is
                        # through); the facet normal only where the node is on it.
                        away = Y[j] - cps[j]
                        dist = float(np.linalg.norm(away))
                        if dist > tol:
                            sn = away / dist if depth[j] >= 0.0 else -away / dist
                        else:
                            sn = side[j] * nrm[j]
                        # the corners that carry the point under the node and are
                        # not prescribed themselves give way, each by its weight
                        mobile = np.array([wi > 1e-3 and not prescribed_x[i]
                                           for i, wi in zip(corners, w, strict=True)])
                        if not mobile.any():
                            held.pop((kb, j), None)
                            continue
                        if (kb, j) not in held:
                            changed = True
                        held[(kb, j)] = (corners, w, sn)
                        bounds.append((corners, w, mobile, Y[j], sn, required[j]))
                        for i in corners[mobile]:
                            if int(i) not in active:
                                active[int(i)] = (set(), ahead[i])
                                fresh.add(int(i))

                # Frictionless target of every active node: where it would go from its
                # last place by the prescribed motion alone, projected onto the offset
                # tangent plane(s) of the surfaces holding it (planes at the closest
                # point of its current position, or the plane of the facet it just
                # went through). With several planes, alternating projections settle
                # in the corner.
                target: dict[int, np.ndarray] = {}
                seats: dict[int, list] = {}
                for idx, (owners, _old) in active.items():
                    planes, fold = [], []
                    for ks in sorted(owners):
                        loc = loc_of[ks][idx]
                        req = resolved[ks][3][loc]
                        if (idx, ks) in crossed:
                            cp, sn = crossed[(idx, ks)]
                        else:
                            cp, sn = closest[ks][0][loc], closest[ks][1][loc]
                            # the facets it was held on earlier in this substep
                            # that make a fold with this one: each rises to the
                            # node's side of the other's plane
                            met = folds.setdefault((idx, ks), {})
                            at = int(closest[ks][2][loc])
                            met[at] = (cp, sn, req)
                            fold.extend(
                                other for f, other in met.items()
                                if f != at and np.dot(other[0] - cp, sn) > tol
                                and np.dot(cp - other[0], other[1]) > tol)
                        planes.append((cp, sn, req))
                    q = ahead[idx].copy()
                    for _ in range(1 if len(planes) == 1 else 5):
                        for cp, sn, req in planes:
                            q -= (np.dot(q - cp, sn) - req) * sn
                    # In a fold of the master -- two facets that rise towards the
                    # node either side of their common edge -- the plane of the one
                    # leaves it inside the gap of the other, and the closest facet,
                    # the plane and the target with it turn with every pass. Both
                    # hold it there: the target is the nearest point on all of them.
                    fold = [o for o in fold if np.dot(q - o[0], o[1]) < o[2] - tol]
                    if fold:
                        planes = planes + fold
                        q = ahead[idx].copy()
                        N = np.array([sn for _cp, sn, _req in planes])
                        short = np.array([r - np.dot(q - cp, sn) for cp, sn, r in planes])
                        q += N.T @ np.linalg.lstsq(N @ N.T, short, rcond=1e-9)[0]
                    target[idx], seats[idx] = q, planes
                # A partner node bounds the facet point under it: that point -- the
                # corners' targets weighted as it lies between them, a prescribed
                # corner where it is -- has to be the required gap behind the node.
                # What is short the mobile corners make up in proportion to their
                # weights, the least motion that does it. A seat is then a bound too:
                # a corner may be farther from its master for a partner node's sake.
                for _ in range(10 if bounds else 0):
                    moved = False
                    for corners, w, mobile, y, sn, req in bounds:
                        at = np.array([target[int(i)] if m else pos_x[i]
                                       for i, m in zip(corners, mobile, strict=True)])
                        short = req - np.dot(y - w @ at, sn)
                        if short > tol * 1e-2:
                            share = np.where(mobile, w, 0.0)
                            share = share / (share @ share)
                            for i, s in zip(corners, share, strict=True):
                                if s:
                                    target[int(i)] = target[int(i)] - short * s * sn
                            moved = True
                    for idx, planes in seats.items():
                        for cp, sn, req in planes:
                            short = np.dot(target[idx] - cp, sn) - req
                            if short < 0.0:
                                target[idx] = target[idx] - short * sn
                                moved = True
                    if not moved:
                        break
                giving = {int(i) for corners, _w, mobile, *_ in bounds
                          for i in corners[mobile]}
                for idx, (owners, old) in list(active.items()):
                    if not owners and idx not in giving:     # nothing holds it any more
                        del active[idx]
                        changed = True
                    elif np.linalg.norm(old - target[idx]) > tol:
                        # (a length: no tolerance relative to the coordinates,
                        # which far from the origin swallows the correction)
                        # Late passes go half way: a target that hops between the
                        # two facets meeting at an edge (their normals differ) then
                        # settles between them instead of hopping for ever.
                        step = target[idx] if n_pass < 4 or idx in fresh else \
                            0.5 * (old + target[idx])
                        active[idx] = (owners, step)
                        changed = True
                if not changed:
                    settled = True
                    break
            if not settled:
                # the last pass still moved targets: solve for them rather than leave
                # `pos` one correction behind
                pos = solve_active(t)
                self.contacts_unconverged += 1
            pos_prev = pos.copy()

        # final check: every slave against its surfaces, at the required gap
        resolve = resolver(pos)
        inside: set[int] = set()
        for ks, (s_idx, surf, side, required) in enumerate(resolved):
            cps, sd, nrm, facet, beside = surf.closest(pos[s_idx], resolve,
                                                       with_facet=True, with_border=True)
            face(ks, cps, nrm, facet, beside)
            held_here = np.fromiter(
                (ks in active.get(int(i), ((), None))[0] for i in s_idx),
                dtype=bool, count=len(s_idx))
            other = turned(ks, sd, beside, facet, pos[s_idx], pos, resolve) & ~held_here
            bad = (((side != 0.0) | beside) & ~other
                   & (np.where(beside, np.abs(sd), side * sd) < required - tol))
            inside.update(int(i) for i in s_idx[bad])
        behind = 0                           # partner nodes inside a kriged facet's gap
        for (Y, surf, side, required, _tri), last in zip(back, seen, strict=True):
            _, sd, _, beside = surf.closest(Y, resolve, with_border=True)
            sd_was, rim_was, y_was, own_was, own = last
            travel = (np.linalg.norm(pos[own] - own_was, axis=1).max()
                      + np.linalg.norm(Y - y_was, axis=1))
            doubt = ((sd * sd_was < 0.0) & ~beside & ~rim_was
                     & (np.abs(sd) + np.abs(sd_was) > travel + tol))
            behind += int((((side != 0.0) | beside) & ~doubt
                           & (np.where(beside, np.abs(sd), side * sd)
                              < required - tol)).sum())
        self.contacts_penetrating = len(inside) + behind
        if not self._contact_check and (self.contacts_unconverged
                                        or self.contacts_penetrating):
            self._log(f"  contact enforcement: {self.contacts_unconverged} substep(s) "
                      f"unconverged, {self.contacts_penetrating} node(s) still penetrating")
            warnings.warn(
                f"contact enforcement did not converge: {self.contacts_unconverged} "
                f"of {steps} substep(s) ended with the active set still changing "
                f"(raise max_iter or substeps), {self.contacts_penetrating} node(s) "
                "still penetrate a contact surface", stacklevel=3)

        morph_arr = sorted_unique(np.fromiter(morph_nids, dtype=np.int64))
        for kw in deck.keywords:
            if not (isinstance(kw, NodeKeyword) and len(kw.table)):
                continue
            mask = in_sorted(kw.ids, morph_arr)
            if not mask.any():
                continue
            coords = kw.coordinates
            coords[mask] = pos[np.fromiter((index[int(n)] for n in kw.ids[mask]),
                                           dtype=np.int64)]
            kw.set_coordinates(coords)
        if active or held:
            self._log(f"  {len(active)} node(s) projected onto contact surface(s), "
                      f"{len(held)} facet(s) held off partner nodes")
        return len(morph_nids)


class _coordinates_put:
    """Put ``xyz`` at the nodes ``ids`` (sorted) of ``deck`` for the duration of a
    ``with`` block, and the old coordinates back after it -- bit for bit, and
    keeping an ``*INCLUDE_TRANSFORM`` snapshot (``original_coords``) that
    :meth:`~HBMToolbox.DynaParser.keywords.node.NodeKeyword.set_coordinates`
    would drop."""

    def __init__(self, deck: Deck, ids: np.ndarray, xyz: np.ndarray) -> None:
        self.deck, self.ids, self.xyz = deck, ids, xyz
        self.kept: list = []

    def __enter__(self):
        for kw in self.deck.keywords:
            if not (isinstance(kw, NodeKeyword) and len(kw.table)):
                continue
            mask = in_sorted(kw.ids, self.ids)
            if not mask.any():
                continue
            old = kw.coordinates
            new = old.copy()
            new[mask] = self.xyz[np.searchsorted(self.ids, kw.ids[mask])]
            self.kept.append((kw, old))
            kw._set_coordinates(new)
        return self

    def __exit__(self, *exc) -> None:
        for kw, old in self.kept:
            kw._set_coordinates(old)


@dataclass
class EdgeGraphPath:
    """The shortest edge-graph path between two nodes -- a debugging view of the
    edge-graph distance used by :meth:`KrigingInterpolator.setDistance`.

    Returned by :func:`edge_graph_path`. ``nodes`` / ``coordinates`` trace the path
    through the mesh (the segment chain the metric measures), ``distance`` is
    its length and ``straight_distance`` the straight-line distance between the ends,
    for comparison. ``nodes`` is the node-list to draw (e.g. as ``*ELEMENT_PLOTEL``
    line elements); :meth:`smoothed` is a quick experiment in cutting the zig-zag
    down toward a more realistic geodesic length.
    """

    nodes: list[int]
    coordinates: np.ndarray
    distance: float
    straight_distance: float

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def segment_lengths(self) -> np.ndarray:
        """Length of each edge of the path (``(len(self) - 1,)``)."""
        return np.sqrt((np.diff(self.coordinates, axis=0) ** 2).sum(1))

    def smoothed(self, iterations: int = 10, factor: float = 0.5) -> EdgeGraphPath:
        """A copy with the *interior* path vertices Laplacian-smoothed (the two end
        nodes stay fixed), shortening the staircase toward the straight line.

        Each pass moves every interior vertex a fraction ``factor`` toward the midpoint
        of its neighbours. The smoothed points leave the mesh surface, so the result is
        an *estimate* of a more realistic distance for evaluation -- not a geodesic
        projected back onto the mesh. ``distance`` becomes the smoothed polyline length;
        ``nodes`` is carried over for reference (the ids no longer sit on the points).
        """
        pts = np.asarray(self.coordinates, dtype=np.float64).copy()
        f = float(factor)
        for _ in range(int(iterations)):
            if len(pts) <= 2:
                break
            midpoints = 0.5 * (pts[:-2] + pts[2:])
            pts[1:-1] = (1.0 - f) * pts[1:-1] + f * midpoints
        length = float(np.sqrt((np.diff(pts, axis=0) ** 2).sum(1)).sum())
        return EdgeGraphPath(list(self.nodes), pts, length, self.straight_distance)


def edge_graph_components(deck: Deck, *, parts: Sequence[int] | None = None,
                          log: Callable[[str], None] | None = None
                          ) -> list[np.ndarray]:
    """The node ids of each edge-connected piece of a model's mesh, largest first.

    The question to ask *before* paying for the edge-graph distance
    (:meth:`KrigingInterpolator.setDistance`), because the answer decides whether it
    can tell you anything. The graph joins elements that share a node, and a human
    body model mostly does not -- flesh is tied to bone rather than merged with it --
    so a whole model routinely comes apart into many pieces, and two points in
    different pieces have no path between them at any length.

    Use it to choose ``parts`` (a group that really is one piece), or to decide that
    ``disconnected='euclidean'`` is the honest setting for this model.

    Parameters
    ----------
    deck : Deck
        The model holding the mesh.
    parts : sequence of int, optional
        Parts whose elements form the graph; ``None`` (default) uses every part.
    log : callable, optional
        ``f(message)`` for progress messages; ``None`` (default) is silent.

    Returns
    -------
    list of ndarray
        One array of model node ids per component, ordered largest first.

    Examples
    --------
    >>> from HBMToolbox.DynaParser import Deck, KeywordMarker
    >>> deck = Deck()
    >>> deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    >>> _ = deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0],
    ...                     5: [9, 0, 0], 6: [9, 1, 0], 7: [9, 1, 1]})
    >>> p = deck.add_part(5); p.secid = 1
    >>> _ = deck.add_element_shell(1, 5, [1, 2, 3, 4])   # one patch ...
    >>> _ = deck.add_element_shell(2, 5, [5, 6, 7, 7])   # ... and another, far off
    >>> [c.tolist() for c in edge_graph_components(deck)]
    [[1, 2, 3, 4], [5, 6, 7]]
    """
    graph = deck.graph
    if parts is None:
        parts = [int(p) for p in graph.parts if p is not None]
    metric = _EdgeGraphMetric.from_deck(deck, parts, log=log)
    _count, labels = metric.components
    pieces = [metric.node_ids[labels == label]
              for label in range(int(labels.max()) + 1)]
    return sorted(pieces, key=len, reverse=True)


def edge_graph_path(deck: Deck, node_a: int, node_b: int, *,
                    parts: Sequence[int] | None = None,
                    log: Callable[[str], None] | None = None) -> EdgeGraphPath:
    """Shortest edge-graph (along-mesh) path between two model nodes.

    A standalone debugging helper for the edge-graph distance metric
    (:meth:`KrigingInterpolator.setDistance`): it builds the same mesh-edge graph,
    finds the Dijkstra shortest path between ``node_a`` and ``node_b`` and returns it
    as an :class:`EdgeGraphPath` (ordered nodes, coordinates and total length, plus
    the straight-line distance). Draw the ``nodes`` list (e.g. as ``*ELEMENT_PLOTEL``
    line elements) to view the path, and use :meth:`EdgeGraphPath.smoothed` to
    experiment with cutting the zig-zag toward a more realistic distance.

    Parameters
    ----------
    deck : Deck
        The model holding the mesh (read it with :func:`HBMToolbox.DynaParser.read`).
    node_a, node_b : int
        The two model node ids to connect.
    parts : sequence of int, optional
        Parts whose elements form the edge graph; ``None`` (default) uses every part
        in the deck, so the path may run through the whole model.
    log : callable, optional
        ``f(message)`` for progress messages (building the graph over a full model can
        take a moment); ``None`` (default) is silent.
    """
    graph = deck.graph
    if parts is None:
        parts = [int(p) for p in graph.parts if p is not None]
    metric = _EdgeGraphMetric.from_deck(deck, parts, log=log)
    if log is not None:
        log(f"  edge graph: shortest path {int(node_a)} -> {int(node_b)} ...")
    node_ids, distance = metric.node_path(int(node_a), int(node_b))
    # small (path-length) lookup -- fine to read coordinates node by node here
    coords = np.array([graph.node_coordinates(int(n)) for n in node_ids],
                      dtype=np.float64)
    straight = float(np.linalg.norm(coords[-1] - coords[0]))
    return EdgeGraphPath([int(n) for n in node_ids], coords, distance, straight)


def geodesic_distance(deck: Deck, source_nodes: Sequence[int], *,
                      parts: Sequence[int] | None = None,
                      log: Callable[[str], None] | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Distance *along the mesh* from a set of source nodes to every node of ``parts``.

    Returns ``(node_ids, distance)`` -- the model node ids of the graph, sorted
    ascending, and each one's shortest edge-path distance to the nearest of
    ``source_nodes``. A node no source can reach through the mesh gets ``inf``: it
    is not far away, it is unreachable, and the two must not read alike.

    This is the "how far along the ligament am I from its bony attachment?" query.
    :class:`~HBMToolbox.Tools.clearance.ClearanceProjector` uses it to ramp the
    demanded clearance up from the attachment, where nearness to the bone *is* the
    anatomy, to its full value further along the strand.

    One multi-source Dijkstra, whatever the number of sources -- unlike calling
    :func:`edge_graph_path` once per pair, which sweeps the graph every time.

    Parameters
    ----------
    deck : Deck
        The model holding the mesh.
    source_nodes : sequence of int
        The nodes to measure from. Every one must lie on ``parts``.
    parts : sequence of int, optional
        Parts whose elements form the graph; ``None`` (default) uses every part.
        Scope this: a graph over a whole human body model is a large Dijkstra to
        answer a question about one ligament.
    log : callable, optional
        ``f(message)`` for progress messages; ``None`` (default) is silent.

    Examples
    --------
    >>> from HBMToolbox.DynaParser import Deck, KeywordMarker
    >>> deck = Deck()
    >>> deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    >>> _ = deck.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [2, 0, 0],
    ...                     4: [0, 1, 0], 5: [1, 1, 0], 6: [2, 1, 0]})
    >>> p = deck.add_part(5); p.secid = 1
    >>> _ = deck.add_element_shell(1, 5, [1, 2, 5, 4])
    >>> _ = deck.add_element_shell(2, 5, [2, 3, 6, 5])
    >>> nids, dist = geodesic_distance(deck, [1, 4])
    >>> nids.tolist()
    [1, 2, 3, 4, 5, 6]
    >>> dist.tolist()
    [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
    """
    graph = deck.graph
    if parts is None:
        parts = [int(p) for p in graph.parts if p is not None]
    metric = _EdgeGraphMetric.from_deck(deck, parts, log=log)
    if log is not None:
        log(f"  edge graph: distance from {len(set(map(int, source_nodes)))} source(s) ...")
    return metric.node_ids, metric.distance_from_nodes(source_nodes)
