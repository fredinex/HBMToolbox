"""HBMToolbox.Tools.orientation -- translate, rotate and scale a selection of a model.

What PRIMER's ORIENT does, as library functions: choose what moves (parts,
elements, nodes), build the transformation as a 4x4 matrix -- in the global axes
or in a local coordinate system -- and apply it to the nodes the selection
uses. The pieces are separate on purpose, so that a window can preview a step
and put it back, and a script can do the same in three lines::

    from HBMToolbox.Tools import orient, rotation, selection_nodes

    chosen = selection_nodes(deck, parts=[12, 13])
    report = orient(deck, rotation((0, 0, 30), centre=(0, 0, 100)), chosen.node_ids)
    print(report.summary())

Conventions (PRIMER's)
----------------------
* **Angles are degrees**, ``rotation`` turns about the *fixed* X, then Y, then Z
  axis of the system it is given in: ``R = Rz . Ry . Rx``.
* **The centre of a rotation or a scaling is a global point**, also when the
  directions -- the axes, the vector, the factors -- are those of a local system.
  A node picked as the centre therefore needs no conversion.
* **In a local system** the *directions* are the system's: ``translation((1, 0, 0),
  frame=csys)`` moves along the local X axis, ``scaling((2, 1, 1), frame=csys)``
  stretches along it. ``frame`` is a :class:`~.coordinate_system.CoordinateSystem`
  or the 3x3 matrix of its axes as columns; ``coordinate_system(deck, cid)``
  reads one of the model's ``*DEFINE_COORDINATE_*``.
* **A negative or zero scale is refused.** PRIMER treats a negative scale as a
  reflection and reverses the element ordering with it; coordinates alone would
  turn every element inside out. :func:`orient` says so instead of doing it.

What moves
----------
The nodes of the selection -- of a part, every node its elements use, a beam's
orientation node included -- and nothing else: a node an unselected element shares
with the selection moves with it, and that element is stretched. They are listed
(:attr:`OrientReport.partial`), as PRIMER's *report nodes of unselected elements
moved* does, because they are where a smoothing step is wanted afterwards. A beam's
global ``OFFSET`` and ``ORIENTATION`` vectors and a solid's ``_ORTHO`` vectors turn
and scale with the element (``Geometry.transform`` does that). A local
system defined by nodes (``*DEFINE_COORDINATE_NODES``) moves with them; one defined
by coordinates stays where it is, and the report says so -- unless ``orient(...,
systems=True)`` (a whole model moved) carries them along: the points of
``*DEFINE_COORDINATE_SYSTEM`` and a global ``*DEFINE_VECTOR`` by the whole
transformation, the two vectors of ``*DEFINE_COORDINATE_VECTOR`` by its linear part.

A transition zone
-----------------
``orient(..., radius=5.0)`` also carries the nodes *around* the selection along,
so that the move fades out instead of stretching the elements at its edge: every
node within ``radius`` (model units) of a moved node goes through a share of the
same move -- all of it next to the moved nodes, none at ``radius``, a turn by
part of the angle about the same axis (:class:`Transition`,
:func:`fraction_of_motion`). ``same_part=True`` limits it to the parts that contain the
moved nodes -- a bone's neighbour that merely lies close stays where it is. A node
on the interface of two parts belongs to both, so for a selection of a whole part
name it: ``same_part=[12]`` limits the zone to part 12 itself.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .._arrays import in_sorted
from ..DynaParser.keywords.define import (
    DefineCoordinateNodesKeyword,
    DefineCoordinateSystemKeyword,
    DefineCoordinateVectorKeyword,
    DefineVectorKeyword,
)
from ..DynaParser.model.geometry import membership, rotation_matrix, sorted_unique
from ..DynaParser.model.primer import move_tree
from .coordinate_system import CoordinateSystem
from .normals import SurfaceNormals, surface_normals
from .report import CheckReport

__all__ = [
    "coordinate_system", "coordinate_systems", "translation", "rotation",
    "rotation_about", "scaling", "compose", "selection_nodes", "orient",
    "OrientSelection", "OrientReport", "Transition", "offset_along_normals",
    "transition_zone", "fraction_of_motion",
]


# ******************************************************************************
# Local coordinate systems

def coordinate_systems(deck) -> dict[int, CoordinateSystem]:
    """Every ``*DEFINE_COORDINATE_*`` of ``deck`` that can be resolved, by id.

    One that cannot -- nodes the deck does not define, collinear points -- is left
    out; :func:`coordinate_system` says why for a system asked for by id.
    """
    found = {}
    for kw in deck.keywords:
        if isinstance(kw, _COORDINATE_KEYWORDS):
            try:
                found[_cid(deck, kw)] = _resolve(deck, kw, set())
            except (ValueError, KeyError, TypeError):
                continue
    return found


def coordinate_system(deck, cid: int | None) -> CoordinateSystem:
    """The coordinate system ``cid`` of ``deck``: ``*DEFINE_COORDINATE_SYSTEM``,
    ``_NODES`` (any ``DIR``) or ``_VECTOR``; ``0`` or ``None`` is the global one.

    Raises :class:`KeyError` when the deck has no such system and
    :class:`ValueError` when it has but it cannot be built (an undefined node,
    points on a line, a ``*PARAMETER`` where a number is needed).
    """
    if not cid:
        return CoordinateSystem([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    return _resolve(deck, _coordinate_keyword(deck, int(cid)), set())


_COORDINATE_KEYWORDS = (DefineCoordinateSystemKeyword, DefineCoordinateNodesKeyword,
                        DefineCoordinateVectorKeyword)


def _coordinate_keyword(deck, cid: int):
    for kw in deck.keywords:
        if isinstance(kw, _COORDINATE_KEYWORDS) and deck.graph.value(kw.get("cid")) == cid:
            return kw
    raise KeyError(cid)


def _number(deck, kw, name):
    """A field's value, a ``&parameter`` resolved; ``ValueError`` for one that cannot be."""
    value = kw.get(name)
    resolved = deck.graph.value(value)
    if resolved is None and value is not None:
        raise ValueError(f"{kw.name} {kw.get('cid')}: {name.upper()} is the parameter "
                         f"reference {value}, which does not resolve")
    return resolved


def _cid(deck, kw) -> int:
    cid = _number(deck, kw, "cid")
    if cid is None:
        raise ValueError(f"{kw.name} has no CID")
    return int(cid)


def _numbers(deck, kw, *names) -> np.ndarray:
    """Field values as floats: blank is 0, a ``&parameter`` is resolved, one that
    cannot be is a ``ValueError``."""
    return np.array([float(_number(deck, kw, name) or 0.0) for name in names])


def _resolve(deck, kw, seen: set) -> CoordinateSystem:
    cid = _cid(deck, kw)
    if cid in seen:
        raise ValueError(f"coordinate system {cid} is defined in terms of itself")
    seen = seen | {cid}
    if isinstance(kw, DefineCoordinateVectorKeyword):
        # The origin is (0, 0, 0): NID only has the system follow a node's rotation.
        x, v = _numbers(deck, kw, "xx", "yx", "zx"), _numbers(deck, kw, "xv", "yv", "zv")
        return CoordinateSystem([0.0, 0.0, 0.0], x, v)
    if isinstance(kw, DefineCoordinateSystemKeyword):
        origin, x_point, xy_point = (_numbers(deck, kw, *names) for names in (
            ("xo", "yo", "zo"), ("xl", "yl", "zl"), ("xp", "yp", "zp")))
        cidl = _number(deck, kw, "cidl")
        if cidl:                          # the points are given in that system
            parent = _resolve(deck, _coordinate_keyword(deck, int(cidl)), seen)
            origin, x_point, xy_point = (parent.to_global(p)
                                         for p in (origin, x_point, xy_point))
        return CoordinateSystem(origin, x_point, xy_point)
    # *DEFINE_COORDINATE_NODES: N2 along the DIR axis, N3 in the plane that axis and
    # the next one (X -> Y, Y -> Z, Z -> X) span. The X case is the base; the others
    # are the same construction with the axes named one or two places on.
    base = CoordinateSystem.from_nodes(
        deck, *(int(_number(deck, kw, n) or 0) for n in ("n1", "n2", "n3")))
    a, b, c = base.get_x(), base.get_y(), base.get_z()
    direction = str(kw.get("dir") or "X").strip().upper() or "X"
    if direction == "X":
        return base
    if direction == "Y":
        return CoordinateSystem.from_axes(base.get_origin(), c, a, b)
    if direction == "Z":
        return CoordinateSystem.from_axes(base.get_origin(), b, c, a)
    raise ValueError(f"*DEFINE_COORDINATE_NODES {kw.get('cid')}: DIR = {direction!r} "
                     "is none of X, Y, Z")


# ******************************************************************************
# The transformations

def _frame(frame) -> np.ndarray:
    """``frame`` as the 3x3 matrix of local axes as columns (identity: global)."""
    if frame is None:
        return np.eye(3)
    if isinstance(frame, CoordinateSystem):
        return frame.rotation_matrix()
    matrix = np.asarray(frame, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("frame is a CoordinateSystem or the 3x3 matrix of its axes")
    return matrix


def _vector(values, what: str) -> np.ndarray:
    vec = np.asarray(values, dtype=float)
    if vec.shape != (3,):
        raise ValueError(f"{what} takes three numbers, got {values!r}")
    return vec


def _about(linear: np.ndarray, centre) -> np.ndarray:
    """The 4x4 that applies ``linear`` to the points as seen from ``centre``."""
    centre = _vector(centre, "centre")
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = centre - linear @ centre
    return matrix


def translation(offset, *, frame=None) -> np.ndarray:
    """Move by ``offset``, along the axes of ``frame`` (the global ones by default)."""
    matrix = np.eye(4)
    matrix[:3, 3] = _frame(frame) @ _vector(offset, "offset")
    return matrix


def rotation(angles, *, centre=(0.0, 0.0, 0.0), frame=None) -> np.ndarray:
    """Turn by ``angles`` (degrees) about the X, then the Y, then the Z axis of
    ``frame``, each through the global point ``centre``."""
    ax, ay, az = np.radians(_vector(angles, "angles"))
    about_x = rotation_matrix([1.0, 0.0, 0.0], ax)
    about_y = rotation_matrix([0.0, 1.0, 0.0], ay)
    about_z = rotation_matrix([0.0, 0.0, 1.0], az)
    local = about_z @ about_y @ about_x
    frame = _frame(frame)
    return _about(frame @ local @ frame.T, centre)


def rotation_about(axis, angle: float, *, centre=(0.0, 0.0, 0.0), frame=None) -> np.ndarray:
    """Turn by ``angle`` (degrees, right-handed) about the line through the global
    point ``centre`` along ``axis`` -- components in ``frame``, any length."""
    axis = _frame(frame) @ _vector(axis, "axis")
    if not np.linalg.norm(axis):
        raise ValueError("the rotation axis has no direction (all components zero)")
    return _about(rotation_matrix(axis, np.radians(float(angle))), centre)


def scaling(factors, *, centre=(0.0, 0.0, 0.0), frame=None) -> np.ndarray:
    """Stretch by ``factors`` along the axes of ``frame``, about the global point
    ``centre``. A single number scales every direction alike."""
    if np.ndim(factors) == 0:
        factors = (float(factors),) * 3
    frame = _frame(frame)
    return _about(frame @ np.diag(_vector(factors, "factors")) @ frame.T, centre)


def compose(*matrices) -> np.ndarray:
    """The 4x4 that applies ``matrices`` one after the other, the first first."""
    out = np.eye(4)
    for matrix in matrices:
        out = np.asarray(matrix, dtype=float) @ out
    return out


# ******************************************************************************
# What moves

@dataclass(frozen=True)
class OrientSelection:
    """The nodes a selection moves, and what they were chosen by."""

    node_ids: np.ndarray
    parts: tuple[int, ...] = ()
    elements: Mapping[str, int] = field(default_factory=dict)   # family -> how many
    picked_nodes: int = 0
    models: int = 0              # a whole model: every node of the deck
    excluded: int = 0            # nodes taken out again after the rest was chosen

    def __len__(self) -> int:
        return len(self.node_ids)

    def describe(self) -> str:
        """``"2 parts, 14 shells, 3 nodes -> 1,204 nodes"``."""
        chosen = []
        if self.parts:
            chosen.append(f"{len(self.parts)} part{'' if len(self.parts) == 1 else 's'}")
        for family, count in self.elements.items():
            chosen.append(f"{count} {family}{'' if count == 1 else 's'}")
        if self.picked_nodes:
            chosen.append(f"{self.picked_nodes} node{'' if self.picked_nodes == 1 else 's'}")
        if self.models:
            chosen.append("whole model")
        if self.excluded:
            chosen.append(f"minus {self.excluded} node{'' if self.excluded == 1 else 's'}")
        what = ", ".join(chosen) or "nothing"
        return f"{what} -> {len(self):,} node{'' if len(self) == 1 else 's'}"


def selection_nodes(deck, *, parts: Iterable[int] = (),
                    elements: Mapping[str, Iterable[int]] | None = None,
                    nodes: Iterable[int] = ()) -> OrientSelection:
    """The node ids that moving ``parts``, ``elements`` and ``nodes`` moves.

    ``elements`` maps a family -- ``"shell"``, ``"solid"``, ``"beam"``, ... -- to
    element ids, since an id is only unique inside its family; a solid id that is
    a thick shell's is found there. Every node of a part's or an element's
    connectivity is taken, a beam's orientation node included.

    Raises :class:`ValueError` for a part, an element or a node the deck does not
    have, naming it.
    """
    wanted_parts = sorted({int(p) for p in parts})
    missing = [p for p in wanted_parts if deck.part(p) is None]
    if missing:
        raise ValueError(f"no such part(s): {missing}")
    # Arrays throughout, not a set of Python ints: a box over a body model
    # picks a third of a million nodes, and the set and its sort were most of
    # what a click in Node Edit waited for.
    found: list[np.ndarray] = []
    if wanted_parts:
        found.append(np.asarray(deck.graph.part_mesh(wanted_parts)[1], dtype=np.int64))
    counts: dict[str, int] = {}
    for family, ids in (elements or {}).items():
        ids = sorted_unique(np.asarray(list(ids) if not isinstance(ids, np.ndarray)
                                       else ids, dtype=np.int64))
        if len(ids):
            counts[family] = len(ids)
            rows = _element_node_rows(deck.graph, family, ids.tolist())
            found += [np.asarray(row, dtype=np.int64) for row in rows]
    picked = sorted_unique(np.asarray(nodes if isinstance(nodes, np.ndarray)
                                      else list(nodes), dtype=np.int64))
    if len(picked):
        absent = picked[~_in_deck(deck, picked)]
        if len(absent):
            shown = ", ".join(map(str, absent[:5].tolist()))
            raise ValueError(f"no such node(s): {shown}"
                             + (f" (+{len(absent) - 5} more)" if len(absent) > 5 else ""))
        found.append(picked)
    node_ids = (sorted_unique(np.concatenate(found)) if found
                else np.empty(0, dtype=np.int64))
    return OrientSelection(node_ids, tuple(wanted_parts), counts, len(picked))


def _in_deck(deck, ids: np.ndarray) -> np.ndarray:
    """Which of the sorted node ``ids`` the deck has a ``*NODE`` for.

    Each ``*NODE`` block's ids looked up in ``ids``
    (:meth:`~HBMToolbox.DynaParser.model.geometry.Geometry.coordinates_of`), not
    the model's sorted -- a tenth of a second on a body model -- nor
    ``np.setdiff1d`` (which hashes every id of the model) or a
    :func:`membership` table (a byte per id up to the largest, ninety megabytes
    for one node). Node Edit asks it at every click and every release."""
    if not len(ids):
        return np.zeros(0, dtype=bool)
    return deck.geometry.coordinates_of(ids, missing="mask")[1]


def _element_node_rows(graph, family: str, ids: list[int]) -> list[list[int]]:
    """The node ids of each element ``ids`` of ``family``; a solid may be a thick shell."""
    try:
        return graph.elements_nodes(np.asarray(ids, dtype=np.int64), family)
    except KeyError:
        pass
    families = (family, "tshell") if family == "solid" else (family,)
    rows = []
    for eid in ids:
        for name in families:
            try:
                rows.append(graph.element_nodes(eid, name))
                break
            except KeyError:
                continue
        else:
            raise ValueError(f"no {family} element {eid}") from None
    return rows


# ******************************************************************************
# Applying it

@dataclass
class OrientReport(CheckReport):
    """What :func:`orient` did, and what it left for the next step.

    :attr:`partial` holds the elements the selection only half moved -- some of
    their nodes were in it and some were not -- by family. They are stretched, and
    are where a smoothing step is wanted; :attr:`ok` is False while there are any,
    which is a note and not a fault (a part that touches its neighbour always has
    some). :attr:`fixed_systems` counts the local systems defined by coordinates,
    which stay where they are.

    :meth:`undo` puts back what this :func:`orient` changed -- the coordinates as
    they were, to the last bit, and the element vectors -- which is how a window
    previews a step and takes it back.
    """

    nodes_moved: int = 0
    transition_nodes: int = 0
    transition_radius: float = 0.0
    transition_nearest: float = float("inf")
    distance: float | None = None    # offset_along_normals: how far along the normals
    off_surface: int = 0             # offset_along_normals: asked nodes on no surface
    partial: dict[str, list[int]] = field(default_factory=dict)
    vector_cards: int = 0
    fixed_systems: int = 0
    systems: list = field(default_factory=list)   # the keywords moved with the model
    tree_cards: int = 0     # PRIMER tree cards (H-point, positions, ...) moved with it
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))
    restore: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    def undo(self) -> bool:
        """Put the model back as it was before this step. False when it already
        was (a second call does nothing).

        Only right while nothing else has touched the same nodes since: undo the
        last step first.
        """
        restore, self.restore = self.restore, None
        if restore is None:
            return False
        restore()
        return True

    @property
    def systems_moved(self) -> int:
        return len(self.systems)

    @property
    def ok(self) -> bool:
        return not self.partial

    @property
    def partial_count(self) -> int:
        return sum(len(ids) for ids in self.partial.values())

    def summary(self) -> str:
        text = f"{self.nodes_moved:,} node{'' if self.nodes_moved == 1 else 's'} moved"
        if self.distance is not None:
            text += f" {self.distance:g} along their surface normals"
        if self.off_surface:
            text += f", {self.off_surface:,} node(s) off any surface stayed"
        if self.transition_radius and self.transition_nodes:
            text += (f", {self.transition_nodes:,} more interpolated within "
                     f"{self.transition_radius:g}")
        elif self.transition_radius:
            text += (f", NO other node within {self.transition_radius:g} to interpolate"
                     + (f" (the nearest is {self.transition_nearest:.3g} away: raise the radius)"
                        if np.isfinite(self.transition_nearest) else " (there is none)"))
        if self.vector_cards:
            text += f", {self.vector_cards} element vector card(s) turned with them"
        if self.partial:
            by = ", ".join(f"{len(ids):,} {family}" for family, ids in self.partial.items())
            text += f"; {self.partial_count:,} element(s) only partly moved ({by})"
        if self.systems_moved:
            text += f"; {self.systems_moved} local system(s)/vector(s) moved with them"
        if self.tree_cards:
            text += f"; {self.tree_cards} PRIMER tree card(s) moved with them"
        if self.fixed_systems:
            text += (f"; {self.fixed_systems} local system(s) defined by coordinates "
                     "stay where they are")
        if not self.complete:
            text += f" ({self.coverage()})"
        return text


def _affine(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4):
        raise ValueError("orient takes a 4x4 matrix (see translation, rotation, scaling)")
    return m


def orient(deck, matrix, node_ids, *, partial: bool = True, radius: float = 0.0,
           same_part: bool | Iterable[int] = False,
           transition: Transition | None = None, systems: bool = False) -> OrientReport:
    """Move the nodes ``node_ids`` of ``deck`` by the 4x4 ``matrix``.

    ``matrix`` comes from :func:`translation`, :func:`rotation`,
    :func:`rotation_about` or :func:`scaling` (or :func:`compose` of them).
    ``partial=False`` leaves out the search for the elements this only half
    moved, which reads the whole element table.

    ``radius`` > 0 interpolates a transition zone: the nodes within that distance
    of a moved node go through a share of the same move, fading to nothing at
    ``radius`` (see :func:`transition_zone`); ``same_part`` keeps it to the parts
    that contain the moved nodes, or -- given part ids -- to those parts. A
    ``transition`` made beforehand by :func:`transition_zone` for these very nodes
    can be given instead -- a window that previews a drag builds it once, as the
    pointer takes hold.

    Raises :class:`ValueError` for a matrix that reflects or flattens (a
    negative or zero scale), for one with a NaN or infinite entry and for
    nothing selected.

    ``systems=True`` -- for a whole model -- also moves the systems and vectors
    defined by coordinates (:func:`_systems_plan`); :class:`ValueError` for one
    whose field is a parameter, before anything moves. It moves the PRIMER tree
    (``*H_POINT``, ``*POINT_LOCATION``, ``*POSITION``) too
    (:func:`~HBMToolbox.DynaParser.model.primer.move_tree`; counted in
    ``report.tree_cards``), and :meth:`OrientReport.undo` puts it back. Without
    ``systems`` the tree stays, like the systems.
    """
    m = _affine(matrix)
    linear = m[:3, :3]
    if not np.isfinite(m).all():
        # NaN slips past the test below (a comparison with NaN is False) and
        # would write NaN coordinates into the deck.
        raise ValueError("the transformation has a NaN or infinite entry "
                         "(a number that is not finite in an angle, offset or factor)")
    if np.linalg.det(linear) <= 0.0:
        raise ValueError(
            "this transformation reflects or flattens the model (a negative or zero "
            "scale): the coordinates alone would turn every element inside out, and "
            "reflecting is not done here yet")
    ids = sorted_unique(node_ids)
    if not len(ids):
        raise ValueError("nothing is selected")
    ids = ids[_in_deck(deck, ids)]
    if transition is None and radius:
        transition = transition_zone(deck, ids, radius, same_part=same_part)
    elif transition is not None and not np.array_equal(transition.moved, ids):
        raise ValueError("this transition zone was made for other nodes than these")
    plan = _systems_plan(deck, m) if systems else []
    before = np.array(deck.geometry.coordinates_of(ids), copy=True)
    around = (np.array(deck.geometry.coordinates_of(transition.ids), copy=True)
              if transition is not None else None)
    saved: list = []        # the element vector tables the transform replaced
    vector_cards = deck.geometry.transform(m, ids, saved=saved)
    report = OrientReport(nodes_moved=len(ids), matrix=m, vector_cards=vector_cards)
    old_systems = _apply_systems(plan)
    report.systems = [kw for kw, _new in plan]
    tree = move_tree(deck, linear, m[:3, 3]) if systems else None
    report.tree_cards = tree.cards if tree else 0
    every = ids
    if transition is not None:
        deck.geometry.overlay(transition.ids, transition.positions(m, around))
        report.transition_nodes, report.transition_radius = len(transition), transition.radius
        report.transition_nearest = transition.nearest
        every = sorted_unique(np.concatenate([ids, transition.ids]))
    if partial:
        report.partial = partially_moved(deck, every)
    if transition is not None:
        before = np.concatenate([before, around])
        ids = np.concatenate([ids, transition.ids])

    def restore() -> None:
        deck.geometry.overlay(ids, before)
        for kw, attr, body in saved:
            setattr(kw, attr, body)
        for kw, values in old_systems:
            kw.values.update(values)
        if tree:
            tree.undo()

    report.restore = restore
    report.fixed_systems = 0 if systems else sum(
        isinstance(kw, (DefineCoordinateSystemKeyword, DefineCoordinateVectorKeyword))
        for kw in deck.keywords)
    return report


def offset_along_normals(deck, node_ids, distance: float, *,
                         normals: SurfaceNormals | None = None, towards=None,
                         partial: bool = True, radius: float = 0.0,
                         same_part: bool | Iterable[int] = False,
                         transition: Transition | None = None) -> OrientReport:
    """Move the surface nodes among ``node_ids`` by ``distance`` along their normals.

    A node on a surface goes to ``x + distance * n`` (a negative ``distance``
    moves it inwards), ``n`` its unit normal from :func:`surface_normals` --
    given as ``normals`` when a window has them already, else found here, with
    ``towards`` deciding the side of an open shell patch. A node on no surface
    stays and is counted in :attr:`OrientReport.off_surface`. Element vectors, local
    systems and the PRIMER tree are not touched.

    ``radius`` > 0 (or a ``transition`` made by :func:`transition_zone` for these
    nodes, or for those of them that are on a surface) carries the nodes around them
    along, as :func:`orient` does: each takes the share of the offset of its
    nearest moved node that its distance allows (:meth:`Transition.displaced`).
    :meth:`OrientReport.undo` puts every coordinate back, to the last bit.

    Raises :class:`ValueError` for a distance that is not finite, for nothing
    selected, for no node on a surface and for a transition made for other nodes.
    """
    if not np.isfinite(distance):
        raise ValueError(f"the distance is a finite number, not {distance!r}")
    ids = sorted_unique(node_ids)
    if not len(ids):
        raise ValueError("nothing is selected")
    if normals is None:
        normals = surface_normals(deck, ids, towards=towards)
    # The nodes the deck has: those the normals were measured for, which knew --
    # a sort of the model's ids saved where they are these (a drag's, Apply's).
    held = in_sorted(ids, normals.ids) if len(normals.ids) else np.zeros(len(ids), bool)
    if not held.all():
        held |= _in_deck(deck, ids)
    ids = ids[held]
    if not len(ids):
        raise ValueError("none of the nodes is in the deck")
    unit = normals.of(ids)
    on = np.linalg.norm(unit, axis=1) > 0.0
    if not on.any():
        raise ValueError("none of the nodes is on a surface (a shell, or the free "
                         "face of a solid): there is no normal to move along")
    surface = ids[on]
    if transition is None and radius:
        transition = transition_zone(deck, surface, radius, same_part=same_part)
    elif transition is not None and not (np.array_equal(transition.moved, ids)
                                         or np.array_equal(transition.moved, surface)):
        raise ValueError("this transition zone was made for other nodes than these")
    before = np.array(deck.geometry.coordinates_of(surface), copy=True)
    around = (np.array(deck.geometry.coordinates_of(transition.ids), copy=True)
              if transition is not None else None)
    deck.geometry.overlay(surface, before + distance * unit[on])
    report = OrientReport(nodes_moved=len(surface), distance=float(distance),
                          off_surface=int((~on).sum()))
    every, written, old = surface, surface, before
    if transition is not None:
        offsets = distance * normals.of(transition.moved)
        deck.geometry.overlay(transition.ids, transition.displaced(offsets, around))
        report.transition_nodes, report.transition_radius = len(transition), transition.radius
        report.transition_nearest = transition.nearest
        every = sorted_unique(np.concatenate([surface, transition.ids]))
        written = np.concatenate([surface, transition.ids])
        old = np.concatenate([before, around])
    if partial:
        report.partial = partially_moved(deck, every)

    def restore() -> None:
        deck.geometry.overlay(written, old)

    report.restore = restore
    return report


def _systems_plan(deck, m: np.ndarray) -> list:
    """``[(keyword, {field: new value})]`` for the systems and vectors defined by
    coordinates: ``*DEFINE_COORDINATE_SYSTEM`` (points O, L, P) and a global
    ``*DEFINE_VECTOR`` (tail, head) by the whole ``m``, ``*DEFINE_COORDINATE_VECTOR``
    (two directions) by its linear part; a ``*DEFINE_VECTOR`` in a local system
    (CID != 0) and a ``*DEFINE_COORDINATE_SYSTEM`` whose points are in another
    (CIDL != 0) stay. :class:`ValueError` for a field that is a parameter."""
    triples = {DefineCoordinateSystemKeyword: ((("xo", "yo", "zo"), True),
                                               (("xl", "yl", "zl"), True),
                                               (("xp", "yp", "zp"), True)),
               DefineCoordinateVectorKeyword: ((("xx", "yx", "zx"), False),
                                               (("xv", "yv", "zv"), False)),
               DefineVectorKeyword: ((("xt", "yt", "zt"), True), (("xh", "yh", "zh"), True))}
    plan = []
    for kw in deck.keywords:
        spec = triples.get(type(kw))
        if spec is None:
            continue
        local = {DefineVectorKeyword: "cid", DefineCoordinateSystemKeyword: "cidl"}.get(type(kw))
        if local and kw.values.get(local) not in (None, 0):
            continue
        new = {}
        for names, affine in spec:
            raw = [kw.values.get(n) for n in names]
            for n, v in zip(names, raw, strict=True):
                if v is not None and not isinstance(v, (int, float)):
                    ident = kw.values.get({"*DEFINE_VECTOR": "vid"}.get(kw.keyword, "cid"))
                    raise ValueError(
                        f"{kw.keyword} {ident}: {n.upper()} is {getattr(v, 'raw', v)!r}, a "
                        "parameter -- it cannot be moved with the model; nothing was moved")
            point = np.array([0.0 if v is None else float(v) for v in raw])
            moved = m[:3, :3] @ point + (m[:3, 3] if affine else 0.0)
            new.update(zip(names, (float(x) for x in moved), strict=True))
        plan.append((kw, new))
    return plan


def _apply_systems(plan: list) -> list:
    """Write :func:`_systems_plan`; the old values as ``[(keyword, {field: value})]``."""
    old = []
    for kw, new in plan:
        old.append((kw, {n: kw.values.get(n) for n in new}))
        kw.values.update(new)
    return old


def _axis_angle(rotation: np.ndarray) -> tuple[np.ndarray, float]:
    """The unit axis and the angle (radians, 0..pi) of a 3x3 rotation."""
    angle = float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if np.pi - angle < 1e-6:                      # half a turn: the axis from R + I
        columns = rotation + np.eye(3)
        axis = columns[:, int(np.argmax(np.linalg.norm(columns, axis=0)))]
        return axis / np.linalg.norm(axis), angle
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]]) / (2.0 * np.sin(angle))
    return axis / np.linalg.norm(axis), angle


def fraction_of_motion(matrix, fraction, points) -> np.ndarray:
    """Where ``points`` go under the share ``fraction`` (0..1, one per point) of the
    4x4 affine ``matrix``: 0 leaves a point where it is, 1 moves it by ``matrix``.

    The share is of the motion, not of the displacement: a turn is the same turn
    about the same axis by ``fraction`` of the angle, a stretch the factors to the
    power ``fraction``, a shift ``fraction`` of the shift. So a point half way
    through a turn stays as far from the axis as it was, where blending the
    displacement would cut the arc and pull it in. ``matrix`` is split as
    ``x -> c + R S (x - c) + a``: ``R S`` the polar decomposition of its linear
    part (a proper rotation, ``det > 0`` as :func:`orient` demands, and a
    symmetric stretch), ``c`` the point it keeps (least squares: on its axis), and
    ``a`` what is left of the shift (along the axis, a screw).
    """
    from scipy.linalg import polar

    m = _affine(matrix)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    f = np.asarray(fraction, dtype=float).reshape(-1)
    if not len(points):
        return points.copy()
    linear, shift = m[:3, :3], m[:3, 3]
    rot, stretch = polar(linear)                         # linear = rot @ stretch
    centre = np.linalg.pinv(np.eye(3) - linear) @ shift
    along = shift - (np.eye(3) - linear) @ centre        # the shift no fixed point takes up
    values, vectors = np.linalg.eigh(stretch)
    q = (points - centre) @ vectors                      # in the stretch's axes
    q = q * np.power(values[None, :], f[:, None])        # factors ** fraction
    v = q @ vectors.T
    axis, angle = _axis_angle(rot)
    a = f * angle                                        # Rodrigues, an angle per point
    cos, sin = np.cos(a)[:, None], np.sin(a)[:, None]
    turned = (v * cos + np.cross(axis, v) * sin
              + axis[None, :] * (v @ axis)[:, None] * (1.0 - cos))
    return centre + turned + f[:, None] * along


@dataclass(frozen=True)
class Transition:
    """The nodes a move carries along around the selection, and how much of it.

    ``ids`` are the nodes of the zone (the moved ones are not in it), ``xyz``
    where they stood when it was made, and ``weight`` the share of the move each
    takes: the falloff of its distance to the nearest moved node, 1 next to it
    and 0 at ``radius``. A node of the zone goes through that share of the very
    move the selection makes (:func:`fraction_of_motion`) -- a turn by part of
    the angle about the same axis, so it is not pulled in towards the axis --
    which :meth:`positions` gives for any move: a drag asks every frame.

    ``nearest`` is the distance from the moved nodes to the nearest node the zone
    could take -- inside the radius when the zone has nodes, and when it has none
    the reason why: a mesh whose nodes stand further apart than the radius (soft
    tissue, a coarse shell skin).
    """

    ids: np.ndarray
    xyz: np.ndarray
    weight: np.ndarray
    radius: float
    moved: np.ndarray
    nearest: float = float("inf")
    #: Per zone node (in the order of ``ids``), the index into ``moved`` of its
    #: nearest moved node; empty for a zone built without it.
    source: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.ids)

    def positions(self, matrix, xyz=None, where=None) -> np.ndarray:
        """Where the zone's nodes go when the moved nodes go by ``matrix``: from
        ``xyz`` (default where they stood when the zone was made), and with
        ``where`` (a mask over :attr:`ids`) for those nodes only -- ``xyz`` then
        theirs."""
        weight = self.weight if where is None else self.weight[where]
        if xyz is None:
            xyz = self.xyz if where is None else self.xyz[where]
        return fraction_of_motion(matrix, weight, xyz)

    def displaced(self, offsets, xyz=None, where=None) -> np.ndarray:
        """Where the zone's nodes go when each moved node goes by its row of
        ``offsets`` (``(len(moved), 3)``): a node takes :attr:`weight` times the
        offset of its nearest moved node (:attr:`source`). ``xyz`` and ``where``
        as in :meth:`positions`."""
        offsets = np.asarray(offsets, dtype=float).reshape(-1, 3)
        weight = self.weight if where is None else self.weight[where]
        source = self.source if where is None else self.source[where]
        if xyz is None:
            xyz = self.xyz if where is None else self.xyz[where]
        return np.asarray(xyz, dtype=float) + weight[:, None] * offsets[source]


def transition_zone(deck, node_ids, radius: float, *,
                    same_part: bool | Iterable[int] = False) -> Transition:
    """The nodes within ``radius`` of ``node_ids``, and how much of a move they take.

    Every node of the deck -- with ``same_part=True``, of the parts that contain
    ``node_ids``; with part ids, of those parts -- that is not itself one of them
    and lies within ``radius`` (model length units) of one, as the nodes stand now.
    It takes the share ``1 - s^2 (3 - 2 s)`` of the move, ``s`` its distance to the
    nearest of ``node_ids`` over ``radius``: all of it next to them, none at the
    radius, smooth at both ends -- and, depending on the distance alone, the
    same for neighbouring nodes, so the zone has no seams.

    Raises :class:`ValueError` for a radius that is not positive and finite, or
    for no nodes.
    """
    if not (np.isfinite(radius) and radius > 0.0):
        raise ValueError(f"the radius of influence is a positive length, not {radius!r}")
    from scipy.spatial import cKDTree

    moved = sorted_unique(node_ids)
    if not len(moved):
        raise ValueError("nothing is selected")
    all_ids, all_xyz = deck.geometry.node_coordinate_table()
    moved = moved[membership(all_ids)(moved)]                # those the deck has, as orient takes
    if not len(moved):
        raise ValueError("none of the nodes is in the deck")
    allowed = ~membership(moved)(all_ids)                    # not the moved ones themselves
    if same_part is not False and same_part is not None:
        parts = (deck.graph.parts_of_nodes(moved) if isinstance(same_part, (bool, np.bool_))
                 else sorted({int(p) for p in same_part}))
        zone = (np.asarray(deck.graph.part_node_pairs(parts)[0]) if parts
                else np.empty(0, np.int64))
        allowed &= membership(sorted_unique(zone))(all_ids)
    moved_xyz = np.asarray(deck.geometry.coordinates_of(moved))
    low, high = moved_xyz.min(axis=0) - radius, moved_xyz.max(axis=0) + radius
    keep = allowed & ((all_xyz >= low) & (all_xyz <= high)).all(axis=1)   # nothing further is in
    tree = cKDTree(moved_xyz)
    dist, near = tree.query(all_xyz[keep], k=1, distance_upper_bound=radius, workers=-1)
    inside = np.isfinite(dist)                               # the nearest is within the radius
    nearest = float(dist[inside].min()) if inside.any() else float("inf")
    if not inside.any() and allowed.any():                   # none: how far is the nearest?
        nearest = float(tree.query(all_xyz[allowed], k=1, workers=-1)[0].min())
    ids, xyz, dist = all_ids[keep][inside], all_xyz[keep][inside], dist[inside]
    order = np.argsort(ids)
    s = dist[order] / radius
    return Transition(ids[order].astype(np.int64), np.array(xyz[order], dtype=float),
                      1.0 - s * s * (3.0 - 2.0 * s), float(radius), moved, nearest,
                      np.asarray(near[inside][order], dtype=np.int64))


def partially_moved(deck, node_ids) -> dict[str, list[int]]:
    """The elements that have some of ``node_ids`` and some other nodes, by family.

    Counted over the deck's flat element table (:meth:`~HBMToolbox.DynaParser.
    model.graph.ModelGraph.element_node_table`), kept while the mesh is the
    same: one pass, where a loop over a body model's two thousand element
    blocks took a quarter of a second -- every first pull in Node Edit.
    """
    table = deck.graph.element_node_table()
    out: dict[str, list[int]] = {}
    if not len(table.points):
        return out
    # Only the elements an entry of the selection is in are counted: a few,
    # for the handful of nodes Node Edit pulls. The owners come out in order
    # (the table is element by element), so they are counted as runs -- no
    # sort, no hash, however many there are.
    hit = table.owner[table.mask(node_ids)]
    if not len(hit):
        return out
    cuts = np.flatnonzero(hit[1:] != hit[:-1]) + 1
    rows = hit[np.concatenate(([0], cuts))]
    held = np.diff(np.concatenate(([0], cuts, [len(hit)])))
    half = rows[held < table.counts[rows]]
    for row_kind, eid in zip(table.kind_of[half].tolist(), table.ids[half].tolist(),
                             strict=True):
        out.setdefault(table.kinds[row_kind], []).append(eid)
    return out

