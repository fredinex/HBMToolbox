"""A right-handed coordinate system built from three points (or nodes).

:class:`CoordinateSystem` follows the ``*DEFINE_COORDINATE_NODES`` convention: the
first point is the origin, the second lies on the local **X** axis, and the third
lies in the local **XY** plane (its side of the X axis fixes the +Y direction).
The three mutually perpendicular unit axes are computed as::

    X = normalize(P2 - P1)
    Z = normalize(X x (P3 - P1))
    Y = Z x X

Points may be given as coordinate triples, or as node ids resolved against a deck
(directly, or via :meth:`from_nodes`).
"""

from __future__ import annotations

import numpy as np


class CoordinateSystem:
    """A right-handed local coordinate system from an origin, an X point and an
    XY-plane point.

    Parameters
    ----------
    origin, x_point, xy_point
        The three defining points. Each is either a coordinate triple
        (``[x, y, z]``) or, when ``deck`` is given, a ``*NODE`` id (int).
    deck
        Optional deck used to resolve any of the three that are node ids.

    Raises
    ------
    ValueError
        If the points are coincident or collinear (the axes are undefined).
    """

    def __init__(self, origin, x_point, xy_point, *, deck=None) -> None:
        p1 = self._point(origin, deck)
        p2 = self._point(x_point, deck)
        p3 = self._point(xy_point, deck)

        x = p2 - p1
        nx = np.linalg.norm(x)
        if nx == 0.0:
            raise ValueError("origin and X point are coincident")
        x = x / nx

        z = np.cross(x, p3 - p1)
        nz = np.linalg.norm(z)
        if nz == 0.0:
            raise ValueError("the three points are collinear; XY plane is undefined")
        z = z / nz

        self._origin = p1
        self._x = x
        self._y = np.cross(z, x)          # already unit (z, x orthonormal)
        self._z = z

    @staticmethod
    def _point(value, deck) -> np.ndarray:
        """A point as a ``(3,)`` float array; a node id is resolved via ``deck``."""
        if isinstance(value, (int, np.integer)):
            if deck is None:
                raise ValueError(
                    f"node id {value} given without a deck to resolve it; pass "
                    "deck= or give a coordinate triple")
            return np.asarray(deck.graph.node_coordinates(int(value)), dtype=float)
        point = np.asarray(value, dtype=float)
        if point.shape != (3,):
            raise ValueError(f"expected a 3-vector or node id, got {value!r}")
        return point

    @classmethod
    def from_nodes(cls, deck, origin_nid: int, x_nid: int, xy_nid: int) -> CoordinateSystem:
        """Build the system from three ``*NODE`` ids in ``deck``."""
        return cls(int(origin_nid), int(x_nid), int(xy_nid), deck=deck)

    @classmethod
    def from_axes(cls, origin, x, y, z) -> CoordinateSystem:
        """The system with these (unit, mutually perpendicular, right-handed) axes.

        For a convention that names the axes in another order than X, Y, Z --
        ``*DEFINE_COORDINATE_NODES`` with ``DIR`` = Y or Z -- which has no three
        points that :class:`CoordinateSystem` itself would read the same way.
        """
        axes = [np.asarray(a, dtype=float) for a in (x, y, z)]
        if not np.allclose(np.cross(axes[0], axes[1]), axes[2], atol=1e-9):
            raise ValueError("the axes are not a right-handed orthonormal triad")
        system = object.__new__(cls)
        system._origin = np.asarray(origin, dtype=float)
        system._x, system._y, system._z = axes
        return system

    # -- axes ---------------------------------------------------------------
    def get_origin(self) -> np.ndarray:
        """The origin point ``(3,)``."""
        return self._origin.copy()

    def get_x(self) -> np.ndarray:
        """The local X unit axis ``(3,)``."""
        return self._x.copy()

    def get_y(self) -> np.ndarray:
        """The local Y unit axis ``(3,)``."""
        return self._y.copy()

    def get_z(self) -> np.ndarray:
        """The local Z unit axis ``(3,)``."""
        return self._z.copy()

    def axes(self) -> np.ndarray:
        """The three unit axes as the rows of a ``(3, 3)`` matrix (X, Y, Z)."""
        return np.array([self._x, self._y, self._z])

    def rotation_matrix(self) -> np.ndarray:
        """The 3x3 rotation whose columns are the local X/Y/Z axes.

        Maps a vector expressed in local coordinates to global coordinates
        (``global = R @ local``); its transpose does the inverse.
        """
        return np.column_stack([self._x, self._y, self._z])

    # -- transforms ---------------------------------------------------------
    def to_local(self, point) -> np.ndarray:
        """Express a global ``point`` in this system's local coordinates."""
        p = np.asarray(point, dtype=float)
        return self.rotation_matrix().T @ (p - self._origin)

    def to_global(self, local) -> np.ndarray:
        """Map a ``local`` coordinate back to global coordinates."""
        return self._origin + self.rotation_matrix() @ np.asarray(local, dtype=float)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        o = np.round(self._origin, 4)
        return f"CoordinateSystem(origin={o.tolist()})"
