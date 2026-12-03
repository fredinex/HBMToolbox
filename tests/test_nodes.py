"""*NODE columnar storage, coordinate array, and write fidelity."""

from __future__ import annotations

import numpy as np
from HBMToolbox import DynaParser


def _deck() -> DynaParser.Deck:
    return DynaParser.read_string(
        "*KEYWORD\n"
        "*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             2.0             3.0\n"
        "*END\n"
    )


def test_node_arrays() -> None:
    node = _deck().filter("*NODE")[0]
    assert node.ids.tolist() == [1, 2]
    assert node.coordinates.shape == (2, 3)
    assert node.coordinates[1].tolist() == [1.0, 2.0, 3.0]
    # Columnar storage uses compact numpy dtypes, not Python objects.
    assert node.ids.dtype == np.int64
    assert node.coordinates.dtype == np.float64


def test_set_coordinates_roundtrips() -> None:
    deck = _deck()
    node = deck.filter("*NODE")[0]
    moved = node.coordinates + np.array([10.0, 0.0, 0.0])
    node.set_coordinates(moved)
    assert node.coordinates[0].tolist() == [10.0, 0.0, 0.0]
    # The change is reflected on export.
    assert "10.0" in deck.write_string()


def test_from_arrays_builds_node_block() -> None:
    kw = DynaParser.keywords.node.NodeKeyword.from_arrays(
        [10, 20, 30],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        tc=7,
    )
    assert kw.ids.tolist() == [10, 20, 30]
    assert kw.ids.dtype == np.int64
    assert kw.coordinates.dtype == np.float64
    assert kw.coordinates[2].tolist() == [1.0, 1.0, 0.0]
    assert kw.table.column("tc").tolist() == [7, 7, 7]
    # tc is non-zero, so it must survive a write.
    assert "       7" in "\n".join(kw.write())


def test_from_arrays_validates_shapes() -> None:
    import pytest

    with pytest.raises(ValueError):
        DynaParser.keywords.node.NodeKeyword.from_arrays([1, 2], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        DynaParser.keywords.node.NodeKeyword.from_arrays([1], [[0.0, 0.0]])


def test_from_columns_defaults_missing_fields() -> None:
    from HBMToolbox.DynaParser.core.table import TableBody

    body = TableBody.from_columns(
        DynaParser.keywords.node.NodeKeyword.FIELDS,
        {"nid": [1, 2], "x": [1.5, 2.5], "y": [0.0, 0.0], "z": [0.0, 0.0]},
    )
    assert len(body) == 2
    # tc / rc were not supplied: filled with the field default (0).
    assert body.column("tc").tolist() == [0, 0]
    assert body.column("nid").dtype == np.int64


def test_an_unsupported_column_type_says_so_rather_than_yielding_strings() -> None:
    # A `number` column (int *or* real per token) has no bulk conversion: it used
    # to fall through to the string branch and come back as raw text, silently
    # different from what the scalar Card path yields for the same column. No
    # `number` field sits on a bulk-table path today, so this is the guard on the
    # gap rather than a behaviour anything depends on.
    import pytest
    from HBMToolbox.DynaParser.core.field import Field, number
    from HBMToolbox.DynaParser.core.table import TableBody

    with pytest.raises(NotImplementedError, match="bulk-table path"):
        TableBody.parse([Field("v", number, 10)], ["       1.5"])
    # str columns are supported and still come back as text.
    body = TableBody.parse([Field("v", str, 10)], ["  abc     "])
    assert body.column("v").tolist() == ["abc"]


def test_from_columns_rejects_ragged_columns() -> None:
    import pytest
    from HBMToolbox.DynaParser.core.table import TableBody

    with pytest.raises(ValueError):
        TableBody.from_columns(
            DynaParser.keywords.node.NodeKeyword.FIELDS,
            {"nid": [1, 2], "x": [1.5]},
        )


def test_node_thickness_plain_and_generate() -> None:
    text = ("*KEYWORD\n*NODE_THICKNESS\n"
            "       100       2.0\n        15       2.0\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*NODE_THICKNESS")[0]
    assert kw.table.column("id1").tolist() == [100, 15]
    assert kw.table.column("thk").tolist() == [2.0, 2.0]
    assert not kw.is_set and not kw.is_generate
    assert deck.write_string() == text                   # id2/inc dropped when unused

    gen = ("*KEYWORD\n*NODE_THICKNESS_SET_GENERATE\n"
           "       100       0.0       200         2\n*END\n")
    kw = DynaParser.read_string(gen).filter("*NODE_THICKNESS_SET_GENERATE")[0]
    assert kw.is_set and kw.is_generate
    assert kw.table.column("id2").tolist() == [200] and kw.table.column("inc").tolist() == [2]
    assert DynaParser.read_string(gen).write_string() == gen


def test_node_transform_list() -> None:
    text = ("*KEYWORD\n*NODE_TRANSFORM\n"
            "         3         7\n         4         8         1\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*NODE_TRANSFORM")[0]
    # (TRSID, NSID, IMMED); IMMED is None when the field was left blank.
    assert kw.entries == [(3, 7, None), (4, 8, 1)]
    assert deck.unsupported_names == []
    assert deck.write_string() == text                   # blank IMMED round-trips
