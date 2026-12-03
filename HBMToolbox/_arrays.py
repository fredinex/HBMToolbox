"""Small array helpers the library shares (the deck model and the Tools)."""

from __future__ import annotations

import numpy as np

#: How many values a binary search is quicker for than np.isin's hash, whatever
#: the number of members (measured: 1 000 to 400 000 members).
_HASHED = 1_000_000


def in_sorted(values, members: np.ndarray) -> np.ndarray:
    """``np.isin(values, members)`` for ``members`` that are sorted and unique.

    A binary search per value instead of a hash of ``members`` per call: a loop
    over a deck's blocks (one per include file, per part ...) that asks the same
    ``members`` every time pays for them once, not once a block -- a 500-block
    deck checked against 30 000 ids takes 0.01 s rather than 1.5 s. Past
    :data:`_HASHED` values the hash is the cheaper again (one block of a whole
    body's solids), and that is what is used.
    """
    values = np.asarray(values)
    if not members.size:
        return np.zeros(values.shape, dtype=bool)
    if values.size > _HASHED:
        return np.isin(values, members)
    at = np.minimum(np.searchsorted(members, values), members.size - 1)
    return members[at] == values


def sorted_unique(values) -> np.ndarray:
    """``np.unique(values)``: the sorted distinct values, flattened.

    NumPy 2.3 and later find the distinct values of an integer array with a
    hash table, and that is the slow way for the ids a deck is made of:
    measured on NumPy 2.5, 1.48 s for 3 million int64 ids against 0.05 s for
    a sort and a mask over the neighbours -- and two to eight times slower
    from a hundred values up. Integer and bool arrays take the sort here;
    every other kind (floats, strings, objects) goes to ``np.unique`` as it
    is, which sorts those already and knows how to treat NaN.
    """
    values = np.asarray(values)
    if values.dtype.kind not in "iub":
        return np.unique(values)
    flat = np.sort(values, axis=None)
    if flat.size < 2:
        return flat
    keep = np.empty(flat.size, dtype=bool)
    keep[0] = True
    np.not_equal(flat[1:], flat[:-1], out=keep[1:])
    return flat[keep]


def rows_of(table, wanted, order=None) -> tuple[np.ndarray, np.ndarray]:
    """Where each of ``wanted`` is in ``table`` (unique ids, in any order).

    ``(rows, hit)``: ``table[rows[hit]] == wanted[hit]``, and ``hit`` is False
    for a value ``table`` does not hold (its row is then meaningless). One
    sort of ``table`` and a binary search per value -- ``order``, its
    ``argsort``, may be passed in when the same table is asked again.
    """
    table = np.asarray(table)
    wanted = np.asarray(wanted)
    if not table.size:
        return (np.zeros(wanted.shape, dtype=np.intp), np.zeros(wanted.shape, dtype=bool))
    if order is None:
        order = np.argsort(table, kind="stable")
    at = np.clip(np.searchsorted(table, wanted, sorter=order), 0, table.size - 1)
    rows = order[at]
    return rows, table[rows] == wanted
