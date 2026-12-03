"""HBMToolbox.Tools.measure -- distances and angles between nodes.

Three measures, by the number of nodes they take:

* ``distance`` (2 nodes): the straight distance from the first to the second,
  and its components along the global axes.
* ``angle3`` (3 nodes): the angle at the **second** node between the lines to
  the first and the third -- the angle of a joint at its vertex.
* ``angle4`` (4 nodes): the angle between the line from the first to the second
  node and the line from the third to the fourth, as directed lines (0 to 180
  degrees) -- the angle between two bones' axes, which need not meet.

A :class:`Measurement` also says how it is shown: the segments to draw and the
point its value is written at (the middle of the line; inside the angle; between
the two lines). A viewer draws exactly that::

    m = measure_nodes(deck, [12, 345])
    print(m.text, m.summary())
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The measures, and how many nodes each takes.
KINDS = {"distance": 2, "angle3": 3, "angle4": 4}


@dataclass(frozen=True)
class Measurement:
    """One measure between nodes: its value, and what to draw for it."""

    kind: str
    node_ids: tuple[int, ...]
    #: ``(n, 3)``: where the nodes are.
    points: np.ndarray
    #: A length (``distance``) or degrees (the angles).
    value: float
    #: ``(2k, 3)``: the lines that show it, two points a segment.
    segments: np.ndarray
    #: Where its value is written.
    anchor: np.ndarray
    #: What the nodes are called in :meth:`summary`, when their ids are not
    #: enough (``"M2;5"``: node 5 of the second of several models).
    labels: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """The value as it is written in the view."""
        if self.kind == "distance":
            # Three decimals, or as many as four significant digits need: a
            # model in metres measures millimetres in the third.
            magnitude = abs(self.value)
            decimals = 3 if magnitude == 0.0 else max(3, 3 - int(np.floor(np.log10(magnitude))))
            return f"{self.value:.{decimals}f}"
        return f"{self.value:.2f}°"

    @property
    def delta(self) -> np.ndarray:
        """``distance``: second node less first, along the global axes."""
        return self.points[-1] - self.points[0]

    def summary(self) -> str:
        """One line: the nodes and the value (with the components of a distance)."""
        names = self.labels or tuple(str(n) for n in self.node_ids)
        nodes = ", ".join(names)
        if self.kind == "distance":
            dx, dy, dz = self.delta
            return (f"Distance {nodes}: {self.value:.4g}  "
                    f"(dx {dx:.4g}, dy {dy:.4g}, dz {dz:.4g})")
        if self.kind == "angle3":
            return f"Angle {nodes} (at {names[1]}): {self.value:.2f}°"
        return (f"Angle {names[0]}-{names[1]} to "
                f"{names[2]}-{names[3]}: {self.value:.2f}°")


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    """Degrees between *u* and *v*; ``ValueError`` for a vector of no length."""
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0.0 or nv == 0.0:
        raise ValueError("two of the nodes are at the same place: no direction")
    # atan2 of |u x v| and u . v: exact near 0 and 180 degrees, where acos is not.
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))


def measure(kind: str, points, node_ids=(), labels=()) -> Measurement:
    """The measure *kind* (:data:`KINDS`) between *points*, ``(n, 3)``.

    *node_ids* name the points (for :meth:`Measurement.summary`); they may be
    left out; *labels* are the names :meth:`Measurement.summary` writes in
    their place (one per point). ``ValueError`` for the wrong number of points, or an angle with
    two of its points at the same place.
    """
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r}: one of {sorted(KINDS)}")
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) != KINDS[kind]:
        raise ValueError(f"{kind} takes {KINDS[kind]} nodes, not {len(points)}")
    node_ids = tuple(int(n) for n in node_ids) or tuple(range(1, len(points) + 1))
    labels = tuple(str(t) for t in labels)
    if labels and len(labels) != len(points):
        raise ValueError(f"{len(labels)} labels for {len(points)} points")
    if kind == "distance":
        a, b = points
        value = float(np.linalg.norm(b - a))
        segments = np.array([a, b])
        anchor = 0.5 * (a + b)
    elif kind == "angle3":
        a, vertex, c = points
        value = _angle(a - vertex, c - vertex)
        segments = np.array([vertex, a, vertex, c])
        # Inside the angle, a third of the way along the shorter leg.
        reach = min(np.linalg.norm(a - vertex), np.linalg.norm(c - vertex)) / 3.0
        bisector = ((a - vertex) / np.linalg.norm(a - vertex)
                    + (c - vertex) / np.linalg.norm(c - vertex))
        length = np.linalg.norm(bisector)
        anchor = vertex + (bisector / length * reach if length > 1e-12 else 0.0)
    else:
        a, b, c, d = points
        value = _angle(b - a, d - c)
        segments = np.array([a, b, c, d])
        anchor = 0.25 * (a + b + c + d)
    return Measurement(kind, node_ids, points, value, segments,
                       np.asarray(anchor, float), labels)


def measure_nodes(deck, node_ids, kind: str | None = None) -> Measurement:
    """:func:`measure` between nodes of *deck*, by id. *kind* follows from
    the number of nodes when left out: 2 a distance, 3 or 4 an angle."""
    node_ids = [int(n) for n in node_ids]
    if kind is None:
        kind = {count: name for name, count in KINDS.items()}.get(len(node_ids))
        if kind is None:
            raise ValueError(f"{len(node_ids)} nodes: 2, 3 or 4 make a measure")
    return measure(kind, deck.geometry.coordinates_of(node_ids), node_ids)
