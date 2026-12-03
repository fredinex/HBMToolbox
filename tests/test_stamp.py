"""Line-by-line coordinate stamping (DynaParser.merge_coordinates)."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser

DECK = (
    "$ hand-written header\n"
    "*KEYWORD\n"
    "*NODE\n"
    "$    nid               x               y               z  tc  rc\n"
    "       1             0.0             0.0             0.0       7\n"
    "       2             1.0             2.0             3.0\n"
    "*NODE_THICKNESS\n"
    "       1             2.5\n"
    "*SOME_UNSUPPORTED_KEYWORD\n"
    "       1       2       3\n"
    "*END\n"
)


def _stamp(tmp_path, text, coords, **kwargs):
    src, dst = tmp_path / "in.k", tmp_path / "out.k"
    with open(src, "w", newline="") as handle:            # keep CRLF verbatim
        handle.write(text)
    count = DynaParser.merge_coordinates(src, coords, dst, **kwargs)
    with open(dst, newline="") as handle:
        return handle.read(), count


def test_only_listed_coordinates_change(tmp_path) -> None:
    out, count = _stamp(tmp_path, DECK, {2: (4.0, 5.0, 6.0)})
    assert count == 1
    lines = out.splitlines()
    assert lines[5] == "       2             4.0             5.0             6.0"
    # Every other line -- comments, the other node, the unsupported block -- is byte-identical.
    original = DECK.splitlines()
    assert lines[:5] == original[:5] and lines[6:] == original[6:]


def test_trailing_constraint_fields_survive(tmp_path) -> None:
    out, _ = _stamp(tmp_path, DECK, {1: np.array([1.5, 0.0, -2.0])})
    assert out.splitlines()[4] == "       1             1.5             0.0            -2.0       7"


def test_node_thickness_is_not_a_node_block(tmp_path) -> None:
    # *NODE_THICKNESS card 1 has the same leading id column; it must be left alone.
    out, count = _stamp(tmp_path, DECK, {1: (9.0, 9.0, 9.0)})
    assert count == 1
    assert "       1             2.5" in out


def test_free_format_card(tmp_path) -> None:
    text = "*KEYWORD\n*NODE\n1, 0.0, 0.0, 0.0, 7, 0\n*END\n"
    out, count = _stamp(tmp_path, text, {1: (1.0, 2.0, 3.0)})
    assert count == 1
    assert out.splitlines()[2] == "1,1.0,2.0,3.0,7,0"


def test_long_format_widths(tmp_path) -> None:
    text = ("*KEYWORD LONG=Y\n*NODE\n"
            + "1".rjust(16) + "0.0".rjust(32) * 3 + "\n*END\n")
    out, _ = _stamp(tmp_path, text, {1: (1.0, 2.0, 3.0)})
    line = out.splitlines()[2]
    assert line == "1".rjust(16) + "1.0".rjust(32) + "2.0".rjust(32) + "3.0".rjust(32)


def test_blank_line_ends_the_node_list(tmp_path) -> None:
    text = "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n\n"
    out, count = _stamp(tmp_path, text, {1: (1.0, 1.0, 1.0)})
    assert count == 1
    assert out.endswith("\n\n")


def test_crlf_and_missing_final_newline_preserved(tmp_path) -> None:
    text = "*KEYWORD\r\n*NODE\r\n       1             0.0             0.0             0.0"
    out, count = _stamp(tmp_path, text, {1: (1.0, 1.0, 1.0)})
    assert count == 1
    assert out.startswith("*KEYWORD\r\n*NODE\r\n") and not out.endswith("\n")


def test_missing_ids(tmp_path) -> None:
    out, count = _stamp(tmp_path, DECK, {99: (0.0, 0.0, 0.0)})
    assert count == 0 and out == DECK
    with pytest.raises(KeyError):
        _stamp(tmp_path, DECK, {99: (0.0, 0.0, 0.0)}, missing="raise")


def test_result_parses_to_the_stamped_coordinates(tmp_path) -> None:
    out, _ = _stamp(tmp_path, DECK, {1: (1.0, 2.0, 3.0), 2: (4.0, 5.0, 6.0)})
    deck = DynaParser.read_string(out)
    ids, xyz = deck.geometry.node_coordinate_table()
    assert ids.tolist() == [1, 2]
    assert xyz.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_wide_values_stay_in_their_columns(tmp_path) -> None:
    out, _ = _stamp(tmp_path, DECK, {2: (123456789.123456789, -1.2345678901234e-12, 3.0)})
    fields = out.splitlines()[5]
    assert len(fields[8:24].strip()) <= 16 and len(fields[24:40].strip()) <= 16
    deck = DynaParser.read_string(out)
    assert deck.geometry.coordinates_of([2])[0][0] == pytest.approx(123456789.12, rel=1e-9)
