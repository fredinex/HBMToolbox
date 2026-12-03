"""CoordinateSystem: a right-handed frame from an origin + X point + XY-plane point."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import CoordinateSystem


def test_axes_from_points_are_orthonormal_and_right_handed() -> None:
    cs = CoordinateSystem([1, 1, 1], [3, 1, 1], [1, 4, 1])
    assert np.allclose(cs.get_x(), [1, 0, 0])
    assert np.allclose(cs.get_y(), [0, 1, 0])
    assert np.allclose(cs.get_z(), [0, 0, 1])
    assert np.allclose(cs.get_origin(), [1, 1, 1])
    # mutually perpendicular unit vectors, right-handed
    assert np.allclose(cs.axes() @ cs.axes().T, np.eye(3))
    assert np.allclose(np.cross(cs.get_x(), cs.get_y()), cs.get_z())


def test_xy_point_only_fixes_the_plane_not_the_y_axis() -> None:
    # a skewed XY point still yields an orthonormal frame with X along P2-P1
    cs = CoordinateSystem([0, 0, 0], [2, 0, 0], [1, 1, 0])
    assert np.allclose(cs.get_x(), [1, 0, 0])
    assert np.allclose(cs.get_z(), [0, 0, 1])
    assert np.allclose(cs.get_y(), [0, 1, 0])


def test_transforms_round_trip() -> None:
    cs = CoordinateSystem([1, 1, 1], [3, 1, 1], [1, 4, 1])
    g = cs.to_global([2, 0, 0])
    assert np.allclose(g, [3, 1, 1])
    assert np.allclose(cs.to_local(g), [2, 0, 0])
    # rotation matrix columns are the axes
    assert np.allclose(cs.rotation_matrix(), np.column_stack(
        [cs.get_x(), cs.get_y(), cs.get_z()]))


def test_from_nodes_resolves_against_deck() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             5.0             0.0             0.0\n"
        "       3             0.0             2.0             0.0\n*END\n")
    cs = CoordinateSystem.from_nodes(deck, 1, 2, 3)
    assert np.allclose(cs.get_x(), [1, 0, 0])
    assert np.allclose(cs.get_y(), [0, 1, 0])
    # a bare node id without a deck is rejected
    with pytest.raises(ValueError):
        CoordinateSystem(1, 2, 3)


def test_degenerate_inputs_raise() -> None:
    with pytest.raises(ValueError):
        CoordinateSystem([0, 0, 0], [0, 0, 0], [1, 0, 0])   # coincident origin/X
    with pytest.raises(ValueError):
        CoordinateSystem([0, 0, 0], [1, 0, 0], [2, 0, 0])   # collinear
