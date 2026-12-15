"""An index of the keywords in a deck's raw text -- for editors and quick overviews.

A text editor shows a deck as text and has to follow every keystroke; parsing
the whole deck for that is far too slow (seconds for a full body model) and
the parser does not take the half-typed states in between. This module works
on the bytes instead:

* :func:`keyword_index` finds every keyword line -- a byte scan, a twentieth of
  a second for a 230 MB deck with twelve thousand keywords;
* :func:`block_label` says what one keyword block defines (``*PART 1000
  Femur``): its ids and titles, parsed with the library from the block alone;
  :func:`label_blocks` does it for many, so a window can fill its overview a
  piece at a time.

Nothing here reads files, holds a deck or knows a window.

>>> text = b"*KEYWORD\\n*PART\\nFemur\\n      1000         1         1\\n*END\\n"
>>> index = keyword_index(text)
>>> index.names, index.lines.tolist()
(['*KEYWORD', '*PART', '*END'], [0, 1, 4])
>>> block_label(index.block(text, 1)).entries
((1000, 'Femur'),)
"""

from __future__ import annotations

import bisect
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

#: The keywords that frame a deck rather than define anything.
_MARKERS = frozenset({"*KEYWORD", "*END"})

#: A block larger than this is not parsed for its label: it is a bulk list
#: (nodes, elements) whose first record names nothing, and parsing it would
#: cost what the label is meant to save.
MAX_LABEL_BYTES = 64 * 1024


@dataclass
class KeywordIndex:
    """Where the keywords of a text are.

    ``offsets[i]`` is the byte offset of keyword ``i``'s line, ``lines[i]`` its
    line number (from 0), ``names[i]`` the keyword as written on that line,
    without what follows the first blank (``*KEYWORD LONG=Y`` gives
    ``*KEYWORD``) and in upper case. ``size`` is the length of the text, the
    end of the last block.
    """

    offsets: np.ndarray
    lines: np.ndarray
    names: list[str]
    size: int

    def __len__(self) -> int:
        return len(self.names)

    def at_line(self, line: int) -> int:
        """The keyword whose block holds ``line`` (from 0), or -1 before the first.

        >>> index = keyword_index(b"$ head\\n*PART\\nx\\n*END\\n")
        >>> index.at_line(0), index.at_line(2), index.at_line(9)
        (-1, 0, 1)
        """
        return bisect.bisect_right(self.lines, line) - 1

    def span(self, i: int) -> tuple[int, int]:
        """The byte range ``[start, end)`` of block ``i``: its keyword line up to
        the next keyword line (or the end of the text)."""
        end = int(self.offsets[i + 1]) if i + 1 < len(self.names) else self.size
        return int(self.offsets[i]), end

    def block(self, data: bytes, i: int) -> bytes:
        """Block ``i`` of ``data`` (the text the index was made from)."""
        start, end = self.span(i)
        return data[start:end]


def _keyword_name(line: bytes) -> str:
    """``*PART_INERTIA`` of a keyword line ``b"*part_inertia  $ c\\r"``."""
    head = line.split(None, 1)[0] if line.strip() else b"*"
    return head.decode("latin-1").upper()


def keyword_index(data: bytes) -> KeywordIndex:
    """Index the keyword lines of ``data`` -- a deck's text as bytes.

    A keyword line is one that starts with ``*`` in its first column, as
    LS-DYNA reads it. Line ends may be ``\\n`` or ``\\r\\n``.

    >>> index = keyword_index(b"*KEYWORD\\r\\n*node\\r\\n 1 0 0 0\\r\\n*END")
    >>> index.names, index.offsets.tolist(), index.lines.tolist(), len(index)
    (['*KEYWORD', '*NODE', '*END'], [0, 10, 27], [0, 1, 3], 3)
    """
    offsets: list[int] = [0] if data.startswith(b"*") else []
    find = data.find
    pos = 0
    while True:
        pos = find(b"\n*", pos)
        if pos < 0:
            break
        offsets.append(pos + 1)
        pos += 2
    lines: list[int] = []
    names: list[str] = []
    count = data.count
    line, last = 0, 0
    for offset in offsets:
        line += count(b"\n", last, offset)
        last = offset
        lines.append(line)
        end = find(b"\n", offset)
        names.append(_keyword_name(data[offset:end if end >= 0 else len(data)]))
    return KeywordIndex(np.asarray(offsets, dtype=np.int64),
                        np.asarray(lines, dtype=np.int64), names, len(data))


@dataclass(frozen=True)
class BlockLabel:
    """What a keyword block defines, for an overview.

    ``entries`` are ``(id, title)`` pairs, one per item the block defines (a
    ``*PART`` block may hold several parts): the id an integer, a
    ``&parameter`` as written (a string), or ``None``; the title a string or
    ``None``. ``rows`` is the number of lines after the keyword line, a title
    line included (comments and blank lines not counted).
    ``error`` is set when the block did not parse; ``entries`` is then empty.
    """

    entries: tuple[tuple[int | str | None, str | None], ...] = ()
    rows: int = 0
    error: str | None = None


def _rows(block: bytes) -> int:
    """Data lines of a block: its lines after the keyword line, less comments
    and blank lines."""
    lines = block.splitlines()[1:]
    return sum(1 for line in lines if line.strip() and not line.startswith(b"$"))


def _defined(kw) -> tuple[tuple[int | str | None, str | None], ...]:
    """The ``(id, title)`` of a parsed keyword: the first id it defines."""
    from .core.field import ParameterRef
    from .model.ids import DEFINES, refs_for

    title = getattr(kw, "title", None)
    title = title.strip() or None if isinstance(title, str) else None
    for ref in refs_for(kw) or ():
        if ref.role != DEFINES or not ref.scalar:
            continue
        values = getattr(kw, "values", None)     # a list on some keywords (a table)
        value = (values.get(getattr(ref, "name", None))
                 if isinstance(values, dict) else None)
        if isinstance(value, ParameterRef):
            return ((value.raw.strip(), title),)
        try:
            ident = ref.read_one(kw)
        except (AttributeError, KeyError, TypeError, ValueError):
            ident = None
        if ident is not None:
            return ((int(ident), title),)
    return ((None, title),) if title else ()


def block_label(block: bytes, *, max_bytes: int = MAX_LABEL_BYTES) -> BlockLabel:
    """The :class:`BlockLabel` of one keyword block (keyword line and body).

    The block is parsed alone, so a ``&parameter`` that decides its layout is
    not resolved; ids written as parameters are given as written. A block over
    ``max_bytes`` is only counted.

    >>> block_label(b"*SET_PART_LIST_TITLE\\nribs\\n        80\\n         1         2\\n")
    BlockLabel(entries=((80, 'ribs'),), rows=3, error=None)
    >>> block_label(b"*NODE\\n       1       0.0       0.0       0.0\\n").entries
    ()
    """
    rows = _rows(block)
    if len(block) > max_bytes:
        return BlockLabel(rows=rows)
    first = block.split(b"\n", 1)[0]
    if _keyword_name(first) in _MARKERS:
        return BlockLabel(rows=rows)
    from .io.reader import read_string

    text = block.decode("utf-8", errors="replace")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deck = read_string(text)
    except Exception as exc:  # noqa: BLE001 -- a half-typed block may break anything
        return BlockLabel(rows=rows, error=f"{type(exc).__name__}: {exc}")
    entries: list[tuple[int | str | None, str | None]] = []
    for kw in deck.keywords:
        if kw.name.upper() not in _MARKERS:
            entries.extend(_defined(kw))
    return BlockLabel(tuple(entries), rows)


def label_blocks(data: bytes, index: KeywordIndex, start: int = 0,
                 stop: int | None = None) -> Iterator[tuple[int, BlockLabel]]:
    """``(i, block_label(...))`` for the blocks ``start`` to ``stop`` of ``data``.

    A generator, so a caller can take a few hundred at a time between other
    work (a window's idle time); about 60 microseconds a block.
    """
    stop = len(index) if stop is None else min(stop, len(index))
    for i in range(start, stop):
        yield i, block_label(index.block(data, i))
