"""Tools.measure: distances and angles between nodes, and what is drawn for them."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import measure, measure_nodes

DECK = """\
*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             3.0             4.0             0.0
       3             1.0             0.0             0.0
       4             0.0             1.0             0.0
       5             5.0             5.0             5.0
       6             5.0             5.0             7.0
*END
"""


@pytest.fixture(scope="module")
def deck():
    return DynaParser.read_string(DECK)


def test_a_distance_is_the_straight_line_and_its_components(deck):
    m = measure_nodes(deck, [1, 2])
    assert m.kind == "distance" and m.value == pytest.approx(5.0)
    assert m.delta.tolist() == [3.0, 4.0, 0.0]
    assert m.text == "5.000"
    assert m.anchor.tolist() == [1.5, 2.0, 0.0]          # the middle of the line
    assert m.segments.tolist() == [[0, 0, 0], [3, 4, 0]]
    assert m.summary() == "Distance 1, 2: 5  (dx 3, dy 4, dz 0)"


def test_labels_stand_for_the_ids_in_the_summary(deck):
    m = measure("distance", deck.geometry.coordinates_of([1, 2]), [1, 2],
                labels=["M1;1", "M2;2"])
    assert m.summary() == "Distance M1;1, M2;2: 5  (dx 3, dy 4, dz 0)"
    assert m.node_ids == (1, 2)
    a3 = measure("angle3", deck.geometry.coordinates_of([3, 1, 4]), [3, 1, 4],
                 labels=["M1;3", "M2;1", "M1;4"])
    assert a3.summary().startswith("Angle M1;3, M2;1, M1;4 (at M2;1): ")
    a4 = measure("angle4", deck.geometry.coordinates_of([1, 3, 1, 4]), [1, 3, 1, 4],
                 labels=["a", "b", "c", "d"])
    assert a4.summary().startswith("Angle a-b to c-d: ")
    with pytest.raises(ValueError):
        measure("distance", deck.geometry.coordinates_of([1, 2]), [1, 2], labels=["x"])


def test_three_nodes_are_the_angle_at_the_middle_one(deck):
    m = measure_nodes(deck, [3, 1, 4])
    assert m.kind == "angle3" and m.value == pytest.approx(90.0)
    assert m.text == "90.00°"
    assert len(m.segments) == 4                         # two legs from the vertex
    # Inside the angle, on its bisector.
    assert m.anchor[0] == pytest.approx(m.anchor[1]) and m.anchor[0] > 0
    assert "(at 1)" in m.summary()


def test_four_nodes_are_the_angle_between_two_lines(deck):
    # x axis against z axis, the lines nowhere near each other.
    assert measure_nodes(deck, [1, 3, 5, 6]).value == pytest.approx(90.0)
    # Directed: the same line the other way round is 180 degrees.
    assert measure_nodes(deck, [1, 3, 3, 1]).value == pytest.approx(180.0)
    assert measure_nodes(deck, [1, 3, 1, 3]).value == pytest.approx(0.0, abs=1e-9)


def test_an_angle_with_no_direction_is_refused():
    with pytest.raises(ValueError, match="same place"):
        measure("angle3", [[0, 0, 0], [0, 0, 0], [1, 0, 0]])


def test_the_number_of_nodes_has_to_fit(deck):
    with pytest.raises(ValueError, match="takes 2"):
        measure("distance", np.zeros((3, 3)))
    with pytest.raises(ValueError, match="2, 3 or 4"):
        measure_nodes(deck, [1])


def test_a_short_distance_keeps_four_significant_digits():
    assert measure("distance", [[0, 0, 0], [0.012345, 0, 0]]).text == "0.01235"
    assert measure("distance", [[0, 0, 0], [523.4567, 0, 0]]).text == "523.457"
