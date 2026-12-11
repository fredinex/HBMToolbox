"""Undo and redo for a deck that is edited in memory.

A program that lets its user change a deck -- a viewer, an editor -- hands the deck to a
:class:`DeckHistory` after every change. It keeps a snapshot per change that shares whatever
did not change with the one before (:func:`~HBMToolbox.DynaParser.share_unchanged`), so a
change costs what it touched, and nobody has to say *what* was edited: the snapshots are
compared exactly. A change that came to nothing makes no step.

* :meth:`~DeckHistory.undo` and :meth:`~DeckHistory.redo` go back and forth;
* :meth:`~DeckHistory.without` takes back one change further down and keeps the later ones,
  except where a later one changed the same value: that stays, and is named;
* :meth:`~DeckHistory.saved` notes what was written to disk, and
  :meth:`~DeckHistory.unsaved` names the files that differ from it, also after an undo.

The three that go somewhere else return a deck of its own to go on with; the one that was
edited is never touched.

Examples
--------
>>> from HBMToolbox.DynaParser import Deck
>>> deck = Deck()
>>> part = deck.add_part(1, "skin", secid=1, mid=1)
>>> history = DeckHistory(deck)
>>> part.title = "bone"
>>> history.commit(deck, "Rename part 1").title
'Rename part 1'
>>> _ = deck.add_part(2, "core", secid=1, mid=1)
>>> _ = history.commit(deck, "Add part 2")
>>> back, kept = history.without(history.steps[0])
>>> [back.part(i).title for i in (1, 2)], kept
(['skin', 'core'], [])
>>> history.undo().part(2) is None, history.undo_title, history.redo_title
(True, 'Rename part 1', 'Add part 2')
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..DynaParser.compare import (
    _SKIP_ATTRS,
    FileChanges,
    _by_identity,
    _file_pairs,
    _files_of,
    _identity,
    _same,
    changed_files,
    share_unchanged,
)
from ..DynaParser.core.keyword import Keyword
from ..DynaParser.core.table import TableBody

__all__ = ["DeckHistory", "HistoryStep"]

#: Bytes the changes may take (the first snapshot, the deck as it was opened, is not counted).
LIMIT = 256_000_000


@dataclass(eq=False)
class HistoryStep:
    """One change: what it was called, the files and kinds of keyword it touched
    (:class:`~HBMToolbox.DynaParser.compare.FileChanges`), and what its snapshot costs."""

    title: str
    changes: FileChanges
    bytes: int = 0
    _deck: object = field(default=None, repr=False)


class DeckHistory:
    """The changes of one deck (see the module docstring).

    Parameters
    ----------
    deck : Deck
        The deck as it is now, which is copied; the caller keeps its own.
    limit : int
        Bytes the changes may take. Beyond it the oldest ones cannot be undone any more
        (:attr:`dropped` counts them); the latest one is always kept.
    saved : bool
        Whether the deck is on disk as it is. False: every file counts as unsaved.
    """

    def __init__(self, deck, *, limit: int = LIMIT, saved: bool = True) -> None:
        self.limit = limit
        self.dropped = 0
        self.steps: list[HistoryStep] = []         # those done, and after them those undone
        self._at = 0                               # how many are done
        self._first = copy.deepcopy(deck)
        self._disk = {name: self._first for name, _ in _files_of(deck)} if saved else {}

    # -- where we are ----------------------------------------------------------------------

    @property
    def done(self) -> list[HistoryStep]:
        return self.steps[:self._at]

    @property
    def undo_title(self) -> str | None:
        """What :meth:`undo` would take back; None: nothing."""
        return self.steps[self._at - 1].title if self._at else None

    @property
    def redo_title(self) -> str | None:
        return self.steps[self._at].title if self._at < len(self.steps) else None

    @property
    def bytes(self) -> int:
        """What the changes take."""
        return sum(s.bytes for s in self.steps)

    def _state(self, at: int):
        return self.steps[at - 1]._deck if at else self._first

    # -- changes ---------------------------------------------------------------------------

    def commit(self, deck, title: str, *, copied: bool = False) -> HistoryStep | None:
        """Take ``deck`` as it is now as the next step; None if nothing changed.

        What had been undone cannot be redone after it. ``copied``: ``deck`` is a copy made
        for the history (:func:`copy.deepcopy`, the one part that needs the deck at rest; the
        rest may then run in another thread).
        """
        if not copied:
            deck = copy.deepcopy(deck)
        before = self._state(self._at)
        changes = changed_files(before, deck)
        if changes.equal:
            return None
        share_unchanged(before, deck)
        step = HistoryStep(str(title), changes, _own_bytes(before, deck), deck)
        self.steps[self._at:] = [step]
        self._at += 1
        while self._at > 1 and self.bytes > self.limit:
            self._first = self.steps.pop(0)._deck
            self._at -= 1
            self.dropped += 1
        return step

    def undo(self):
        """The deck without the latest step."""
        if not self._at:
            raise ValueError("nothing to undo")
        self._at -= 1
        return copy.deepcopy(self._state(self._at))

    def redo(self):
        """The deck with the step undone last."""
        if self._at == len(self.steps):
            raise ValueError("nothing to redo")
        self._at += 1
        return copy.deepcopy(self._state(self._at))

    def without(self, step: HistoryStep) -> tuple[object, list[str]]:
        """``(deck, kept)``: the deck as it is now, but for ``step``.

        ``kept`` names the keywords of which the step's values stay, as a later step changed
        the same ones. Nothing is recorded: commit the deck if it is taken. ``ValueError``
        when the step added, removed or renamed a file, or is not done.
        """
        if step not in self.done:
            raise ValueError("that step is not among those done")
        at = self.steps.index(step)
        deck = copy.deepcopy(self._state(self._at))
        before, after = _file_pairs(self._state(at), step._deck), _file_pairs(step._deck, deck)
        if before is None or after is None:
            raise ValueError("include files came, went or were renamed since")
        kept: list[str] = []
        files = {} if deck.includes is None else {inc.filename: inc for inc in deck.includes}
        for (name, old, new), (_, _, now) in zip(before, after, strict=True):
            old, new, now = _by_identity(old), _by_identity(new), _by_identity(now)
            for key in dict.fromkeys([*old, *new]):
                kept += _take_back(deck, files.get(name), old.get(key, []), new.get(key, []),
                                   now.get(key, []))
        deck.invalidate_graph()
        return deck, kept

    # -- what is on disk -------------------------------------------------------------------

    def saved(self, files=None) -> None:
        """Note that ``files`` (names; default: all) were written as the deck is now."""
        now = self._state(self._at)
        for name in [n for n, _ in _files_of(now)] if files is None else files:
            self._disk[name] = now

    def unsaved(self) -> set[str]:
        """Names of the files that are not on disk as the deck has them now."""
        now = self._state(self._at)
        out = {n for n, _ in _files_of(now) if n not in self._disk}
        for state in {id(s): s for s in self._disk.values()}.values():
            if state is not now:
                differ = changed_files(state, now).files
                out |= {n for n in differ if self._disk.get(n) is state}
        return out & {n for n, _ in _files_of(now)}


# ------------------------------------------------------------------------------------------
# memory
# ------------------------------------------------------------------------------------------

def _arrays(deck) -> dict[int, int]:
    """``{id: bytes}`` of every array the deck's keywords hold."""
    out: dict[int, int] = {}
    for kw in deck.keywords:
        for value in vars(kw).values():
            for each in value.columns.values() if isinstance(value, TableBody) else (value,):
                if isinstance(each, np.ndarray):
                    out[id(each)] = each.nbytes
    return out


def _own_bytes(before, after) -> int:
    shared = _arrays(before)
    return sum(n for key, n in _arrays(after).items() if key not in shared)


# ------------------------------------------------------------------------------------------
# taking one change back
# ------------------------------------------------------------------------------------------

class _ChangedSince(Exception):
    """A later change touched the same value."""


def _take_back(deck, file, old: list, new: list, now: list) -> list[str]:
    """Undo in ``deck`` what made the keywords ``old`` into ``new``, where ``now`` still has
    it; the names of those where it does not. All three are the keywords of one identity."""
    if len(old) != len(new) and len(now) != len(new):
        return [_name(k) for k in (new or old)[:1]]    # which is which cannot be told
    kept = []
    for a, b, c in zip(old, new, now, strict=False):
        if _same(a, b):
            continue
        if type(a) is not type(c) and _same(b, c):
            deck.remove(c)
            _put(deck, a, file)
            continue
        try:
            for key, value in _merged(_fields(a), _fields(b), _fields(c)).items():
                vars(c)[key] = value
        except _ChangedSince:
            kept.append(_name(c))
    if len(old) == len(new) and len(now) < len(new):
        kept += [_name(b) for a, b in zip(old[len(now):], new[len(now):], strict=True)
                 if not _same(a, b)]
    for a in old[len(new):]:                            # the step took it away
        _put(deck, a, file)
    if len(new) > len(old):                             # the step added it
        for b, c in zip(new[len(old):], now[len(old):], strict=True):
            if _same(b, c):
                deck.remove(c)
            else:
                kept.append(_name(c))
    return kept


def _fields(kw) -> dict:
    return {k: v for k, v in vars(kw).items() if k not in _SKIP_ATTRS - {"name"}}


def _merged(a, b, c):
    """``c`` with what went from ``a`` to ``b`` put back."""
    if _same(a, b):
        return c
    if _same(b, c):
        return copy.deepcopy(a)
    if isinstance(a, dict) and isinstance(b, dict) and isinstance(c, dict) \
            and a.keys() == b.keys() == c.keys():
        return {k: _merged(a[k], b[k], c[k]) for k in c}
    if isinstance(a, TableBody) and isinstance(b, TableBody) and isinstance(c, TableBody) \
            and len(a) == len(b) == len(c) and a.columns.keys() == b.columns.keys() \
            == c.columns.keys() and _rows_alike(b, c):
        return TableBody(c.fields, {k: _merged(a.columns[k], b.columns[k], c.columns[k])
                                    for k in c.columns}, len(c))
    if all(isinstance(x, np.ndarray) for x in (a, b, c)) and a.shape == b.shape == c.shape \
            and a.dtype == b.dtype == c.dtype:
        moved = _differ(a, b)
        if not (moved & _differ(b, c)).any():
            out = c.copy()
            out[moved] = a[moved]
            return out
    if all(isinstance(x, list) for x in (a, b, c)) and len(a) == len(b) == len(c):
        return [_merged(*each) for each in zip(a, b, c, strict=True)]
    raise _ChangedSince


def _rows_alike(b: TableBody, c: TableBody) -> bool:
    """Whether the rows of two tables are the same ones, by their first column."""
    first = next(iter(b.columns), None)
    return first is None or _same(b.columns[first], c.columns[first])


def _differ(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = x != y
    return out & ~((x != x) & (y != y))                # NaN is itself here


def _name(kw: Keyword) -> str:
    ident = _identity(kw, legacy=True)
    return kw.name if ident is None else f"{kw.name} {ident[-1]}"


def _put(deck, kw, file) -> None:
    new = copy.deepcopy(kw)
    new.source_include = None
    deck.add(new)
    if file is not None:
        deck.move(new, file)
