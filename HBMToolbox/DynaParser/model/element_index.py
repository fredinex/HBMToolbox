"""Locate an element by ``(family, id)`` without a Python object per element.

:class:`ElementIndex` replaces a ``{(family, eid): (keyword, row)}`` dict, which on
a human body model (THUMS AM50 V7.1, ~2.5 million elements) held about half a
gigabyte -- a tuple key, a tuple value and two boxed ints per element -- and was
kept for the life of the graph. Here each family is three sorted numpy columns
(id, block, row), about 10 bytes an element, and a lookup is a ``searchsorted``.

The answers are the dict's:

* an id repeated inside one family resolves to its *last* row in deck order, as a
  dict filled in deck order would;
* :meth:`ElementIndex.families` lists the families carrying an id in the order of
  their first appearance in the deck, which is what the best-effort bare-id lookup
  in :meth:`ModelGraph._find_element` picks the first of.

Rows appended to a block already indexed (:meth:`ElementIndex.extend`) go into a
small overflow dict that shadows the arrays and is folded into them once it grows,
so a model-building pass does not re-sort the whole deck per batch.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

#: The overflow is folded into the sorted columns once it holds more than this, or
#: more than a quarter of what is already sorted, whichever is larger.
_FOLD_AT = 4096


class _Family:
    """One family's sorted columns: ``ids``, ``blocks``, ``rows``, ``first``.

    ``first`` is the deck-order block of the id's *first* occurrence in this family
    (``rows`` / ``blocks`` point at the last); it is the same array as ``blocks``
    unless an id repeats, so it costs nothing on a clean deck.
    """

    __slots__ = ("ids", "blocks", "rows", "first", "_lo", "_hi", "_cast", "_n")

    def __init__(self, ids, blocks, rows, first) -> None:
        order = np.argsort(ids, kind="stable")       # later rows sort after earlier
        ids = ids[order]
        blocks, rows, first = blocks[order], rows[order], first[order]
        if len(ids) and bool((ids[1:] == ids[:-1]).any()):
            starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
            last = np.r_[starts[1:] - 1, len(ids) - 1]
            first = np.minimum.reduceat(first, starts)
            ids, blocks, rows = ids[last], blocks[last], rows[last]
        self.ids = ids
        self.blocks = blocks
        self.rows = rows
        self.first = blocks if np.array_equal(first, blocks) else first
        info = np.iinfo(ids.dtype)                  # hoisted: find() is per element
        self._lo, self._hi = int(info.min), int(info.max)
        self._cast, self._n = ids.dtype.type, len(ids)

    def find(self, eid: int) -> int:
        """Position of ``eid`` in the columns, or ``-1``.

        The id is cast to the column's dtype first: a Python int against an int32
        column makes ``searchsorted`` convert the whole column per call (0.7 ms on
        two million ids, against well under a microsecond).
        """
        if not self._lo <= eid <= self._hi:
            return -1
        ids = self.ids
        i = int(ids.searchsorted(self._cast(eid)))
        return i if i < self._n and ids[i] == eid else -1

    def nbytes(self) -> int:
        extra = 0 if self.first is self.blocks else self.first.nbytes
        return self.ids.nbytes + self.blocks.nbytes + self.rows.nbytes + extra


def _small_int(values: np.ndarray) -> np.ndarray:
    """``values`` as int32 when it fits, int64 otherwise (ids are 10 columns wide)."""
    if len(values) and (int(values.max()) > np.iinfo(np.int32).max
                        or int(values.min()) < np.iinfo(np.int32).min):
        return values.astype(np.int64, copy=False)
    return values.astype(np.int32, copy=False)


class ElementIndex:
    """``(family, eid) -> (keyword, row)`` over every ``*ELEMENT_*`` block of a deck.

    Built from the element keywords in deck order. Supports ``get`` /
    ``[]`` / ``in`` / ``len`` / :meth:`items` like the dict it replaces, plus the
    batched :meth:`locate` the per-set callers use.
    """

    def __init__(self, keywords: Iterable) -> None:
        self._blocks: list = []                  # element keywords, in deck order
        self._position: dict[int, int] = {}      # id(keyword) -> index in _blocks
        parts: dict[str, list] = {}
        for kw in keywords:
            b = len(self._blocks)
            self._blocks.append(kw)
            self._position[id(kw)] = b
            ids = np.asarray(kw.ids)
            if len(ids):
                parts.setdefault(kw.kind, []).append((ids, b))
        self._families: dict[str, _Family] = {}
        for kind, chunks in parts.items():
            self._families[kind] = self._sorted(chunks, len(self._blocks))
        #: Appended rows not folded into the columns yet: ``kind -> {eid: (b, row, first)}``.
        self._extra: dict[str, dict[int, tuple[int, int, int]]] = {}
        self._extra_count = 0

    @staticmethod
    def _sorted(chunks, nblocks: int) -> _Family:
        ids = _small_int(np.concatenate([c[0] for c in chunks]))
        block_dtype = np.int16 if nblocks <= np.iinfo(np.int16).max else np.int32
        blocks = np.concatenate([np.full(len(c[0]), c[1], dtype=block_dtype) for c in chunks])
        rows = _small_int(np.concatenate([np.arange(len(c[0])) for c in chunks]))
        return _Family(ids, blocks, rows, blocks)

    # -- the dict interface ------------------------------------------------
    def get(self, key, default=None):
        kind, eid = key
        eid = int(eid)
        extra = self._extra.get(kind)
        if extra is not None and eid in extra:
            b, row, _ = extra[eid]
            return self._blocks[b], row
        fam = self._families.get(kind)
        if fam is None:
            return default
        i = fam.find(eid)
        if i < 0:
            return default
        return self._blocks[int(fam.blocks[i])], int(fam.rows[i])

    def __getitem__(self, key):
        loc = self.get(key)
        if loc is None:
            raise KeyError(key)
        return loc

    def __contains__(self, key) -> bool:
        return self.get(key) is not None

    def __len__(self) -> int:
        n = sum(len(f.ids) for f in self._families.values())
        for kind, extra in self._extra.items():
            fam = self._families.get(kind)
            n += sum(1 for eid in extra if fam is None or fam.find(eid) < 0)
        return n

    def items(self) -> Iterator[tuple[tuple[str, int], tuple[object, int]]]:
        """Every ``((family, eid), (keyword, row))``, family by family, ids ascending."""
        for kind in sorted(set(self._families) | set(self._extra)):
            fam = self._families.get(kind)
            extra = self._extra.get(kind, {})
            ids = fam.ids.tolist() if fam is not None else []
            for eid in sorted(set(ids) | set(extra)):
                yield (kind, eid), self[(kind, eid)]

    @property
    def nbytes(self) -> int:
        """Bytes held by the sorted columns (the overflow is small by design)."""
        return sum(f.nbytes() for f in self._families.values())

    # -- lookups the dict could not do cheaply --------------------------------
    def families(self, eid: int) -> list[str]:
        """The families carrying element ``eid``, in order of first appearance."""
        eid = int(eid)
        found: list[tuple[int, str]] = []
        extras = self._extra
        for kind, fam in self._families.items():
            extra = extras.get(kind)
            if extra is not None and eid in extra:
                found.append((extra[eid][2], kind))
                continue
            i = fam.find(eid)
            if i >= 0:
                found.append((int(fam.first[i]), kind))
        for kind, extra in extras.items():         # a family only appends have made
            if kind not in self._families and eid in extra:
                found.append((extra[eid][2], kind))
        if len(found) > 1:
            found.sort()
        return [kind for _, kind in found]

    def locate(self, kind: str, eids) -> tuple[list, np.ndarray, np.ndarray]:
        """Where the elements ``eids`` of ``kind`` are, all at once.

        Returns ``(blocks, block, row)``: ``blocks`` is the list of element keywords
        and ``block[i]`` / ``row[i]`` place ``eids[i]`` in it; ``block[i] == -1`` for
        an id this family does not have. One ``searchsorted`` for the lot, so a set
        of a hundred thousand shells costs what its ids cost, not a Python lookup each.
        """
        eids = np.asarray(eids, dtype=np.int64).reshape(-1)
        block = np.full(len(eids), -1, dtype=np.int64)
        row = np.zeros(len(eids), dtype=np.int64)
        fam = self._families.get(kind)
        if fam is not None and len(fam.ids) and len(eids):
            info = np.iinfo(fam.ids.dtype)
            fits = (eids >= info.min) & (eids <= info.max)
            # in the column's dtype, or searchsorted converts the column instead
            probe = np.where(fits, eids, 0).astype(fam.ids.dtype)
            pos = np.clip(fam.ids.searchsorted(probe), 0, len(fam.ids) - 1)
            hit = fits & (fam.ids[pos] == probe)
            block[hit] = fam.blocks[pos[hit]]
            row[hit] = fam.rows[pos[hit]]
        extra = self._extra.get(kind)
        if extra:
            for i, eid in enumerate(eids.tolist()):
                if eid in extra:
                    block[i], row[i] = extra[eid][0], extra[eid][1]
        return self._blocks, block, row

    # -- growing ---------------------------------------------------------------
    def extend(self, keyword, start: int) -> bool:
        """Learn the rows ``keyword`` grew by from row ``start`` on.

        Returns ``False`` -- the caller then drops the index -- for a keyword the
        index was not built over: its place in deck order is not known here, and
        the bare-id lookup depends on it.
        """
        b = self._position.get(id(keyword))
        if b is None or self._blocks[b] is not keyword:
            return False
        kind = keyword.kind
        extra = self._extra.setdefault(kind, {})
        fam = self._families.get(kind)
        for row, eid in enumerate(np.asarray(keyword.ids[start:]).tolist(), start):
            eid = int(eid)
            if eid in extra:
                first = extra[eid][2]
            else:
                i = fam.find(eid) if fam is not None else -1
                first = int(fam.first[i]) if i >= 0 else b
                self._extra_count += 1
            extra[eid] = (b, row, min(first, b))
        sorted_count = sum(len(f.ids) for f in self._families.values())
        if self._extra_count > max(_FOLD_AT, sorted_count // 4):
            self._fold()
        return True

    def _fold(self) -> None:
        """Merge the overflow into the sorted columns."""
        for kind, extra in self._extra.items():
            if not extra:
                continue
            new_ids = np.fromiter(extra.keys(), dtype=np.int64, count=len(extra))
            vals = np.array(list(extra.values()), dtype=np.int64).reshape(-1, 3)
            fam = self._families.get(kind)
            if fam is not None:
                ids = np.concatenate([fam.ids.astype(np.int64), new_ids])
                blocks = np.concatenate([fam.blocks.astype(np.int64), vals[:, 0]])
                rows = np.concatenate([fam.rows.astype(np.int64), vals[:, 1]])
                first = np.concatenate([fam.first.astype(np.int64), vals[:, 2]])
            else:
                ids, blocks, rows, first = new_ids, vals[:, 0], vals[:, 1], vals[:, 2]
            block_dtype = np.int16 if len(self._blocks) <= np.iinfo(np.int16).max else np.int32
            self._families[kind] = _Family(_small_int(ids), blocks.astype(block_dtype),
                                           _small_int(rows), first.astype(block_dtype))
        self._extra = {}
        self._extra_count = 0
