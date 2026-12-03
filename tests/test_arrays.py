"""HBMToolbox._arrays.in_sorted: np.isin for sorted members, either way."""

from __future__ import annotations

import numpy as np
from HBMToolbox import _arrays
from HBMToolbox._arrays import in_sorted


def test_in_sorted_is_isin() -> None:
    rng = np.random.default_rng(1)
    members = np.unique(rng.integers(0, 1000, 300))
    values = rng.integers(-5, 1010, (40, 8))                  # 2-D, as connectivity
    np.testing.assert_array_equal(in_sorted(values, members), np.isin(values, members))
    assert in_sorted([members[-1], members[-1] + 1], members).tolist() == [True, False]


def test_in_sorted_of_no_members_is_nothing() -> None:
    assert in_sorted(np.arange(5), np.empty(0, np.int64)).tolist() == [False] * 5


def test_in_sorted_hashes_past_the_switch(monkeypatch) -> None:
    monkeypatch.setattr(_arrays, "_HASHED", 3)
    members = np.array([2, 4, 6])
    assert in_sorted(np.arange(8), members).tolist() == [
        False, False, True, False, True, False, True, False]


def test_sorted_unique_answers_what_np_unique_does() -> None:
    from HBMToolbox._arrays import sorted_unique
    rng = np.random.default_rng(2)
    cases = [np.array([], np.int64), np.array([3]), rng.integers(-5, 5, (4, 7)),
             rng.integers(0, 9, 100).astype(np.int32), np.array([True, False, True]),
             np.array(["b", "a", "b"]), [3, 1, 3], np.uint8([5, 5, 1])]
    for values in cases:
        got, want = sorted_unique(values), np.unique(values)
        assert np.array_equal(got, want) and got.dtype == want.dtype and got.ndim == 1
    floats = np.array([1.0, np.nan, np.nan, 1.0])          # NaN: np.unique's own way
    assert np.array_equal(sorted_unique(floats), np.unique(floats), equal_nan=True)
