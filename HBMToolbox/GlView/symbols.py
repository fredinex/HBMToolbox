"""Symbols for what acts on nodes -- held, moved, set going -- as triangles to draw.

Arrays in, arrays out: a place and a direction per symbol give ``(n, 3)`` corners, three to
a triangle, for a :class:`~.marker.Marker` in its ``triangles`` style. They are solids and
not lines, so that they read as shapes from every side and shade like the model.

* :func:`arrows` -- a shaft and a head, starting at the place: a translation;
* :func:`cones` -- a pyramid whose tip touches the place: a held translation;
* :func:`turns` -- an arc about the direction with an arrow head: a rotation;
* :func:`rings` -- a closed ring about the direction: a held rotation.

:func:`spread` picks places so far apart that their symbols do not run into each other, and
:func:`symbol_length` a length that fits the spacing of the nodes and the size of the model.
"""

from __future__ import annotations

import numpy as np

#: Corners round a shaft, a cone; steps of a ring.
_SIDES, _STEPS = 6, 18


def frames(directions) -> np.ndarray:
    """``(n, 3, 3)``: rows two directions square to each of ``directions``, then itself, unit."""
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    size = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.divide(d, size, out=np.tile([0.0, 0.0, 1.0], (len(d), 1)), where=size > 0)
    axis = np.zeros_like(d)
    axis[np.arange(len(d)), np.abs(d).argmin(axis=1)] = 1.0
    u = np.cross(axis, d)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.stack([u, np.cross(d, u), d], axis=1)


def _placed(shape: np.ndarray, places, directions, lengths) -> np.ndarray:
    """``shape`` (made along +z, of length 1) at every place, turned and scaled."""
    places = np.asarray(places, dtype=float).reshape(-1, 3)
    if not len(places):
        return np.empty((0, 3))
    directions = np.broadcast_to(np.asarray(directions, dtype=float), places.shape)
    lengths = np.broadcast_to(np.asarray(lengths, dtype=float), (len(places),))
    out = np.einsum("kj,nji->nki", shape, frames(directions)) * lengths[:, None, None]
    return (out + places[:, None]).reshape(-1, 3)


def _circle(radius: float, z: float, sides: int = _SIDES) -> np.ndarray:
    t = 2 * np.pi * np.arange(sides) / sides
    return np.column_stack([radius * np.cos(t), radius * np.sin(t), np.full(sides, z)])


def _fan(tip, rim) -> np.ndarray:
    return np.stack([np.broadcast_to(tip, rim.shape), rim, np.roll(rim, -1, 0)],
                    axis=1).reshape(-1, 3)


def _tube(low, high) -> np.ndarray:
    a, b, c, d = low, np.roll(low, -1, 0), np.roll(high, -1, 0), high
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).reshape(-1, 3)


def _cone(radius: float, base: float, tip: float, sides: int = _SIDES) -> np.ndarray:
    rim = _circle(radius, base, sides)
    return np.concatenate([_fan([0.0, 0.0, tip], rim), _fan([0.0, 0.0, base], rim)])


def _arc(start: float, stop: float, steps: int, radius: float = 0.5,
         thick: float = 0.045) -> np.ndarray:
    """A band of square section along a circle about z, from ``start`` to ``stop`` (radians)."""
    t = np.linspace(start, stop, steps + 1)
    ring = []
    for r, z in ((radius - thick, -thick), (radius + thick, -thick),
                 (radius + thick, thick), (radius - thick, thick)):
        ring.append(np.column_stack([r * np.cos(t), r * np.sin(t), np.full(len(t), z)]))
    ring = np.stack(ring, axis=1)                              # (steps + 1, 4, 3)
    return np.concatenate([_tube(ring[k], ring[k + 1]) for k in range(steps)])


_ARROW = np.concatenate([_tube(_circle(0.035, 0.0), _circle(0.035, 0.7)),
                         _cone(0.12, 0.7, 1.0)])
_PYRAMID = _cone(0.25, -1.0, 0.0, 4)
_RING = _arc(0.0, 2 * np.pi, _STEPS)


def _turn() -> np.ndarray:
    stop = 1.5 * np.pi
    head = _cone(0.15, 0.0, 0.36)                              # along +z: lay it on the arc
    head = np.column_stack([head[:, 0], head[:, 2], -head[:, 1]])
    c, s = np.cos(stop), np.sin(stop)
    head = np.column_stack([c * (head[:, 0] + 0.5) - s * head[:, 1],
                            s * (head[:, 0] + 0.5) + c * head[:, 1], head[:, 2]])
    return np.concatenate([_arc(0.0, stop, _STEPS * 3 // 4), head])


_TURN = _turn()


def arrows(places, directions, lengths, width: float = 1.0) -> np.ndarray:
    """An arrow from each place along its direction, ``width`` times as thick as the plain one.

    >>> corners = arrows([[1, 1, 1]], [[0, 0, 5]], 2.0)
    >>> float(corners[:, 2].max()), len(corners) % 3
    (3.0, 0)
    """
    return _placed(_ARROW * (width, width, 1.0), places, directions, lengths)


def cones(places, directions, lengths) -> np.ndarray:
    """A pyramid along each direction with its tip at the place."""
    return _placed(_PYRAMID, places, directions, lengths)


def turns(places, directions, lengths) -> np.ndarray:
    """A three-quarter circle about each direction, its arrow right-handed about it."""
    return _placed(_TURN, places, directions, lengths)


def rings(places, directions, lengths) -> np.ndarray:
    """A closed ring about each direction."""
    return _placed(_RING, places, directions, lengths)


def spread(places, gap: float) -> np.ndarray:
    """Rows of ``places`` no closer together than about ``gap``: one to a cube of that size,
    the first of each, in order.

    >>> spread([[0, 0, 0], [0.1, 0, 0], [5, 0, 0]], 1.0).tolist()
    [0, 2]
    """
    places = np.asarray(places, dtype=float).reshape(-1, 3)
    if not gap > 0 or len(places) < 2:
        return np.arange(len(places))
    cell = np.floor((places - places.min(axis=0)) / gap).astype(np.int64)
    return np.sort(np.unique(cell, axis=0, return_index=True)[1])


def symbol_length(places, model_size: float, *, sample: int = 2000) -> float:
    """A length for the symbols at ``places``: one and a half times the usual distance to the
    next one, but between 1 and 4 % of ``model_size``."""
    from scipy.spatial import cKDTree

    places = np.unique(np.asarray(places, dtype=float).reshape(-1, 3), axis=0)
    high, low = 0.04 * model_size, 0.01 * model_size
    if len(places) < 2:
        return high
    some = places[:: max(1, len(places) // sample)]
    gap = float(np.median(cKDTree(places).query(some, k=2)[0][:, 1]))
    return min(max(1.5 * gap, low), high)
