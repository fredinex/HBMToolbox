"""HBMToolbox.DynaParser.model.element_index: the dict it replaced, answer for answer."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser.model import element_index
from HBMToolbox.DynaParser.model.element_index import ElementIndex


class _Block:
    """Enough of an element keyword for the index: a family and an id column."""

    def __init__(self, kind: str, ids) -> None:
        self.kind = kind
        self.ids = np.asarray(ids, dtype=np.int64)

    def grow(self, *ids) -> int:
        start = len(self.ids)
        self.ids = np.concatenate([self.ids, np.asarray(ids, dtype=np.int64)])
        return start


def _as_dict(blocks) -> tuple[dict, dict]:
    """What the old dict index answered: last row wins, families by first sight."""
    loc, fams = {}, {}
    for kw in blocks:
        for row, eid in enumerate(kw.ids.tolist()):
            loc[(kw.kind, eid)] = (kw, row)
            lst = fams.setdefault(eid, [])
            if kw.kind not in lst:
                lst.append(kw.kind)
    return loc, fams


def _agrees(index: ElementIndex, blocks) -> None:
    loc, fams = _as_dict(blocks)
    assert len(index) == len(loc)
    assert dict(index.items()) == loc
    for (kind, eid), (kw, row) in loc.items():
        got_kw, got_row = index[(kind, eid)]
        assert got_kw is kw and got_row == row
    for eid, kinds in fams.items():
        assert index.families(eid) == kinds


def test_ids_shared_across_families_stay_apart() -> None:
    blocks = [_Block("shell", [5, 1, 3]), _Block("solid", [1, 7])]
    index = ElementIndex(blocks)
    _agrees(index, blocks)
    assert index[("solid", 1)] == (blocks[1], 0)
    assert index.get(("beam", 1)) is None and ("shell", 2) not in index
    with pytest.raises(KeyError):
        index[("shell", 2)]


def test_a_repeated_id_resolves_to_its_last_row_and_first_family() -> None:
    blocks = [_Block("solid", [9]), _Block("shell", [9, 4]), _Block("solid", [2, 9])]
    index = ElementIndex(blocks)
    _agrees(index, blocks)
    assert index[("solid", 9)] == (blocks[2], 1)
    assert index.families(9) == ["solid", "shell"]


def test_locate_places_a_whole_set_and_marks_the_missing() -> None:
    blocks = [_Block("shell", [10, 20]), _Block("shell", [30])]
    found, block, row = ElementIndex(blocks).locate("shell", [30, 99, 10])
    assert block.tolist() == [1, -1, 0] and row[[0, 2]].tolist() == [0, 0]
    assert found[1] is blocks[1]


def test_appended_rows_shadow_then_fold_into_the_columns(monkeypatch) -> None:
    monkeypatch.setattr(element_index, "_FOLD_AT", 3)
    blocks = [_Block("shell", [1, 2]), _Block("solid", [5])]
    index = ElementIndex(blocks)
    assert index.extend(blocks[0], blocks[0].grow(3))            # overflow only
    _agrees(index, blocks)
    assert index.extend(blocks[1], blocks[1].grow(2, 6, 7, 8))   # folds
    assert index._extra == {}
    _agrees(index, blocks)
    assert index.families(2) == ["shell", "solid"]
    found, block, _ = index.locate("solid", [8, 2])
    assert [found[b] for b in block.tolist()] == [blocks[1], blocks[1]]


def test_a_block_the_index_never_saw_is_refused() -> None:
    index = ElementIndex([_Block("shell", [1])])
    stranger = _Block("shell", [])
    assert not index.extend(stranger, stranger.grow(2))


def test_the_columns_are_small() -> None:
    n = 100_000
    index = ElementIndex([_Block("solid", np.arange(1, n + 1)),
                          _Block("shell", np.arange(n + 1, 2 * n + 1))])
    assert index.nbytes <= 2 * n * (4 + 2 + 4)       # int32 id, int16 block, int32 row
