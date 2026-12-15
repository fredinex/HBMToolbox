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
import contextvars
import functools
import logging
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

#: The keywords that frame a deck rather than define anything.
_MARKERS = frozenset({"*KEYWORD", "*END"})

#: A mesh list (``*NODE``, ``*ELEMENT_...``) larger than this is not parsed for
#: its label: its first record names nothing, and parsing it would cost what
#: the label is meant to save.
MAX_LABEL_BYTES = 64 * 1024

#: The same for any other block: a ``*SECTION_BEAM`` repeated 850 times
#: (90 KB) defines 850 ids and is labelled in 15 ms.
MAX_LABEL_BYTES_OTHER = 16 * 1024 * 1024

_MESH_LISTS = ("*NODE", "*ELEMENT")


def label_limit(name: str, max_bytes: int = MAX_LABEL_BYTES) -> int:
    """The size above which a block of keyword ``name`` is only counted, not
    parsed for its label: ``max_bytes`` for a mesh list, else at least
    :data:`MAX_LABEL_BYTES_OTHER`.

    >>> label_limit("*NODE"), label_limit("*SECTION_BEAM") // 1024 ** 2
    (65536, 16)
    """
    if name.upper().startswith(_MESH_LISTS):
        return max_bytes
    return max(max_bytes, MAX_LABEL_BYTES_OTHER)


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
    ``kind`` is the kind of id the entries are (``"part"``, ``"curve"``, ...,
    the names of :mod:`~HBMToolbox.DynaParser.model.ids`), ``None`` when the
    block defines none.
    """

    entries: tuple[tuple[int | str | None, str | None], ...] = ()
    rows: int = 0
    error: str | None = None
    kind: str | None = None


def _rows(block: bytes) -> int:
    """Data lines of a block: its lines after the keyword line, less comments
    and blank lines."""
    lines = block.splitlines()[1:]
    return sum(1 for line in lines if line.strip() and not line.startswith(b"$"))


def _defined(kw) -> tuple[tuple[tuple[int | str | None, str | None], ...], str | None]:
    """``((id, title), ...), kind`` of a parsed keyword: the first id it defines."""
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
            return ((value.raw.strip(), title),), ref.kind
        try:
            ident = ref.read_one(kw)
        except (AttributeError, KeyError, TypeError, ValueError):
            ident = None
        if ident is not None:
            return ((int(ident), title),), ref.kind
    return (((None, title),) if title else ()), None


#: Set while a block is parsed alone: the reader's notes about it (an include
#: not followed, a parser fallback) are about the piece, not a deck, and stay
#: out of the log.
_QUIET = contextvars.ContextVar("textindex_quiet", default=False)


class _QuietFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _QUIET.get()


_FILTER = _QuietFilter()
for _name in ("HBMToolbox.DynaParser.io.reader", "HBMToolbox.DynaParser._backend"):
    logging.getLogger(_name).addFilter(_FILTER)


def _parse_block(block: bytes, long: bool = False) -> list:
    """The keywords of ``block`` parsed alone (``*KEYWORD`` / ``*END`` left out);
    what the reader raises comes through."""
    from .io.reader import read_string

    text = block.decode("utf-8", errors="replace")
    if long:
        text = "*KEYWORD LONG=Y\n" + text
    token = _QUIET.set(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deck = read_string(text)
    finally:
        _QUIET.reset(token)
    return [kw for kw in deck.keywords if kw.name.upper() not in _MARKERS]


def block_label(block: bytes, *, max_bytes: int = MAX_LABEL_BYTES) -> BlockLabel:
    """The :class:`BlockLabel` of one keyword block (keyword line and body).

    The block is parsed alone, so a ``&parameter`` that decides its layout is
    not resolved; ids written as parameters are given as written. A mesh list
    (``*NODE``, ``*ELEMENT_...``) over ``max_bytes`` is only counted, any other
    block over :func:`label_limit` likewise.

    >>> block_label(b"*SET_PART_LIST_TITLE\\nribs\\n        80\\n         1         2\\n")
    BlockLabel(entries=((80, 'ribs'),), rows=3, error=None, kind='part_set')
    >>> block_label(b"*NODE\\n       1       0.0       0.0       0.0\\n").entries
    ()
    """
    rows = _rows(block)
    end = block.find(b"\n", 0, 4096)
    name = _keyword_name(block[:end if end >= 0 else 4096])
    if len(block) > label_limit(name, max_bytes):
        return BlockLabel(rows=rows)
    if name in _MARKERS:
        return BlockLabel(rows=rows)
    try:
        keywords = _parse_block(block)
    except Exception as exc:  # noqa: BLE001 -- a half-typed block may break anything
        return BlockLabel(rows=rows, error=f"{type(exc).__name__}: {exc}")
    entries: list[tuple[int | str | None, str | None]] = []
    kind = None
    for kw in keywords:
        found, found_kind = _defined(kw)
        entries.extend(found)
        kind = kind or found_kind
    return BlockLabel(tuple(entries), rows, kind=kind)


# ---------------------------------------------------------------------------
# fields
# ---------------------------------------------------------------------------

#: An id-list column (``id1`` .. ``id8``): it names what the list holds.
_ID_COLUMN = re.compile(r"^id\d+$")

#: The parts of a block parsed for its fields: more is a bulk list whose rows
#: all have the layout of the first ones.
_FIELD_ROWS = 8


@dataclass(frozen=True)
class FieldInfo:
    """One field of a card line, where it stands and what it is.

    ``start`` and ``width`` are the columns (from 0) the field takes on its
    line -- in a free-format line (commas) those of its value. ``card`` is the
    line's number among the block's data lines (from 1; comments not counted).
    ``type`` is ``"integer"``, ``"real"``, ``"number"`` (either) or ``"text"``.
    ``description`` and ``default`` are the manual's (``""`` / ``None`` where
    it gives none); ``ref`` the kind of id the field names (``"part"``,
    ``"curve"``, ...) or ``None``, and ``defines`` whether the block defines
    that id rather than refers to it. ``ref_sign`` is ``"negative"`` for a
    field that names an id only by a negative value (a material's curve given
    as ``-LCID``, a number otherwise), ``"positive"`` likewise, else ``None``.
    """

    keyword: str
    name: str
    start: int
    width: int
    card: int
    type: str
    description: str = ""
    default: object = None
    ref: str | None = None
    defines: bool = False
    ref_sign: str | None = None


def _type_name(field) -> str:
    from .core.field import number

    kind = field.ftype
    if kind is number:
        return "number"
    if kind is int:
        return "integer"
    if kind is float:
        return "real"
    return "text"


def _references(kw) -> dict[str | None, tuple[str, bool, str | None]]:
    """``{field name: (id kind, defines, sign)}`` of a parsed keyword; the id
    list of a set under ``None``."""
    from .model.ids import DEFINES, ColumnRef, HeaderRef, ValueRef, refs_for

    out: dict[str | None, tuple[str, bool, str | None]] = {}
    try:
        refs = refs_for(kw) or ()
    except Exception:  # noqa: BLE001 -- a reference that needs more than the block
        refs = ()
    for ref in refs:
        name = getattr(ref, "name", None)
        named = isinstance(ref, (ValueRef, ColumnRef, HeaderRef)) or getattr(ref, "scalar", False)
        if not named or not isinstance(name, str):
            name = None                     # an id list (a set's members)
        if name not in out:
            sign = getattr(ref, "sign", None)
            out[name] = (ref.kind, ref.role == DEFINES,
                         sign if sign in ("negative", "positive") else None)
    return out


def _head_lines(block: bytes, count: int) -> list[tuple[int, bytes]]:
    """``(line number in the block, text)`` of the first ``count`` lines after
    the keyword line that are not comments -- found without splitting the whole
    block (a mesh block may be 100 MB)."""
    out: list[tuple[int, bytes]] = []
    pos = block.find(b"\n")
    lineno = 0
    while pos >= 0 and len(out) < count:
        start = pos + 1
        pos = block.find(b"\n", start)
        end = len(block) if pos < 0 else pos
        lineno += 1
        if start >= len(block):
            break
        line = block[start:end].rstrip(b"\r")
        if not line.startswith(b"$"):
            out.append((lineno, line))
    return out


def _line_of(block: bytes, line: int) -> bytes | None:
    """Line ``line`` (from 0) of ``block``, without its line end, or ``None``."""
    pos = 0
    for _ in range(line):
        pos = block.find(b"\n", pos)
        if pos < 0:
            return None
        pos += 1
    if pos > len(block) or (pos == len(block) and line):
        return None
    end = block.find(b"\n", pos)
    return block[pos:len(block) if end < 0 else end].rstrip(b"\r")


def _tokens(line: bytes, fields, spans) -> list[str]:
    """The values of ``line`` in the columns ``spans`` (stripped)."""
    if b"," in line:
        return [t.strip().decode("latin-1") for t in line.split(b",")]
    return [line[a:a + w].strip().decode("latin-1") for a, w in spans]


def _same(a: str, b: str) -> bool:
    """Two field texts with the same value: equal, both numbers of one value,
    or blank against zero (the writer puts a default where the input left none)."""
    if a == b:
        return True
    try:
        return float((a or "0").replace("d", "e").replace("D", "e")) \
            == float((b or "0").replace("d", "e").replace("D", "e"))
    except ValueError:
        return False


def _matches(source: bytes, written: str, fields) -> bool:
    """Whether the input line ``source`` is the card the writer wrote as ``written``.

    An id list's line is one of integers alone: the writer sorts the ids, so
    the values of a line need not come back on it."""
    mine = _tokens(source, fields, _spans(source, fields))
    if fields and all(_ID_COLUMN.match(f.name) for f in fields):
        return all(t.lstrip("-").isdigit() or t.startswith("&") or not t for t in mine)
    spans = _spans(written.encode("latin-1", "replace"), fields)
    theirs = _tokens(written.encode("latin-1", "replace"), fields, spans)
    n = max(len(mine), len(theirs))
    mine += [""] * (n - len(mine))
    theirs += [""] * (n - len(theirs))
    return all(_same(x, y) for x, y in zip(mine, theirs, strict=True))


def block_fields(block: bytes, *, long: bool = False,
                 max_rows: int = _FIELD_ROWS) -> dict[int, tuple[FieldInfo, ...]]:
    """The fields of each card line of one keyword block.

    ``{line number in the block (the keyword line is 0): fields left to right}``
    for every line whose layout is known; title lines, comments and lines the
    block's keyword does not read have none. The block is parsed alone and
    written back, noting which card each line comes from
    (:func:`~HBMToolbox.DynaParser.core.card.trace_cards`); each line of the
    block is then paired with the written card of the same values (a card the
    writer adds, defaults only, is passed over). A block that does not parse
    gives ``{}``. Of a long list (nodes, elements) only the first ``max_rows``
    data lines are read -- :func:`field_at` continues their pattern. ``long``
    reads the block as ``*KEYWORD LONG=Y`` does.

    >>> fields = block_fields(b"*MAT_ELASTIC\\n         1    7.8e-9     210.0       0.3\\n")
    >>> [(f.name, f.start, f.width, f.type) for f in fields[1]][:3]
    [('mid', 0, 10, 'integer'), ('ro', 10, 10, 'real'), ('e', 20, 10, 'real')]
    >>> fields[1][1].description
    'Mass density'
    """
    kept = _head_lines(block, max_rows)
    if not kept:
        return {}
    end = block.find(b"\n")
    head = (block if end < 0 else block[:end]).rstrip(b"\r")
    # what the result depends on: the keyword line, the lines read and where they stand
    # (a syntax check asks twice for each block, and the blocks of a list look alike)
    return dict(_fields_of(head, tuple(kept), long))


@functools.lru_cache(maxsize=512)
def _fields_of(head: bytes, kept: tuple, long: bool) -> dict[int, tuple[FieldInfo, ...]]:
    """:func:`block_fields` of the keyword line ``head`` and the lines ``kept`` (cached:
    the caller copies the dict, the values are immutable)."""
    from collections import defaultdict, deque

    from .core.card import trace_cards
    from .defaults import documented_defaults, documented_description
    from .io import formats

    text = head + b"\n" + b"\n".join(line for _, line in kept) + b"\n"
    try:
        keywords = _parse_block(text, long)
        with formats.format_mode("long" if long else "standard"), trace_cards() as trace:
            written = [line for kw in keywords for line in kw.write()]
    except Exception:  # noqa: BLE001 -- a half-typed block may break anything
        return {}
    if not keywords:
        return {}
    kw = keywords[0]
    name = kw.name.upper()
    refs = _references(kw)
    defaults = documented_defaults(type(kw))
    # the written data lines, each with the fields of the card that made it
    # (looked up by its text: a table writes its column groups one after the other)
    noted: dict[str, deque] = defaultdict(deque)
    for line, fields in trace:
        noted[line.rstrip()].append(fields)
    produced: list[tuple[str, tuple | None]] = []
    for line in written:
        if line.startswith(("*", "$")):
            continue
        queue = noted.get(line.rstrip())
        produced.append((line, queue.popleft() if queue else None))
    # each line of the block paired with the next written card of its values
    with formats.format_mode("long" if long else "standard"):   # the columns' widths
        return _pair(kept, produced, name, kw, refs, defaults, documented_description)


def _pair(kept, produced, name, kw, refs, defaults, describe) -> dict[int, tuple[FieldInfo, ...]]:
    """The block's lines (``kept``) each paired with the next written card
    (``produced``) of its values -- a few ahead at most."""
    out: dict[int, tuple[FieldInfo, ...]] = {}
    w = 0
    for card, (lineno, line) in enumerate(kept, start=1):
        for ahead in range(w, min(w + 4, len(produced))):
            text_w, fields = produced[ahead]
            if fields is None:
                if not line.strip() or text_w.strip() == line.decode("latin-1").strip():
                    w = ahead + 1           # a title or text line: no fields
                    break
                continue
            if _matches(line, text_w, fields):
                w = ahead + 1
                out[lineno] = _infos(name, type(kw), line, fields, card, refs, defaults,
                                     describe)
                break
    return out


def _infos(name, cls, line, fields, card, refs, defaults, describe) -> tuple[FieldInfo, ...]:
    infos = []
    for field, (start, width) in zip(fields, _spans(line, fields), strict=False):
        if getattr(field, "reserved", False) or field.name.startswith("_"):
            continue
        ref, defines, sign = refs.get(field.name, (None, False, None))
        if ref is None and _ID_COLUMN.match(field.name):
            ref, defines, sign = refs.get(None, (None, False, None))
        infos.append(FieldInfo(name, field.name, start, width, card, _type_name(field),
                               describe(cls, field.name), defaults.get(field.name),
                               ref, defines, sign))
    return tuple(infos)


def _spans(line: bytes, fields) -> list[tuple[int, int]]:
    """``(start, width)`` of each field on ``line``: the commas' values in free
    format, else the fields' columns (their widths in the current format)."""
    if b"," in line:
        spans, pos = [], 0
        for token in line.split(b","):
            spans.append((pos, len(token)))
            pos += len(token) + 1
        return spans + [(pos, 0)] * (len(fields) - len(spans))
    from .io import formats

    mode = formats.active_mode()
    spans, pos = [], 0
    for field in fields:
        hit = _WIDTHS.get((id(field), mode))
        if hit is not None and hit[0] is field:
            width = hit[1]
        else:
            width = len(field.format(None))
            if len(_WIDTHS) > _WIDTHS_MAX:
                _WIDTHS.clear()
            _WIDTHS[id(field), mode] = (field, width)   # the field kept: its id stays its own
        spans.append((pos, width))
        pos += width
    return spans


#: ``{(id(field), format mode): (field, width)}`` -- a field's blank column, looked up
#: for every line of every block checked.
_WIDTHS: dict[tuple[int, str], tuple[object, int]] = {}
_WIDTHS_MAX = 50_000


def _layout(fields: dict[int, tuple[FieldInfo, ...]], line: int):
    """The fields of ``line``: its own, or -- past the lines read -- those of the
    line the read ones' repeating pattern puts in its place (a list's rows, an
    element's two cards)."""
    if line in fields:
        return fields[line]
    if not fields:
        return None
    lines = sorted(fields)
    last = lines[-1]
    if line <= last:
        return None
    for period in range(1, len(lines) // 2 + 1):
        tail = lines[-2 * period:]
        if all(tail[k + period] - tail[k] == period
               and [f.name for f in fields[tail[k]]] == [f.name for f in fields[tail[k + period]]]
               for k in range(period)):
            base = line - period * -(-(line - last) // period)
            return _shifted(fields.get(base), line - base)
    return _shifted(fields[last], line - last)


def _shifted(infos, lines: int):
    """``infos`` of a line ``lines`` further down: the card numbers counted on
    (a list without comments between its rows)."""
    if not infos or not lines:
        return infos
    out = []
    for info in infos:                  # dataclasses.replace is seven times slower
        new = object.__new__(FieldInfo)
        new.__dict__.update(info.__dict__)
        new.__dict__["card"] = info.card + lines
        out.append(new)
    return tuple(out)


def field_at(block: bytes, line: int, column: int, *, long: bool = False,
             fields: dict[int, tuple[FieldInfo, ...]] | None = None,
             text: bytes | None = None) -> FieldInfo | None:
    """The field at ``column`` (from 0) of ``line`` (from 0, the keyword line
    being 0) of one keyword block, or ``None`` (a comment, a title, a column
    past the card). ``fields`` is :func:`block_fields` of the block, when the
    caller keeps it; ``text`` the line itself, when the caller has it (else it
    is looked up in ``block``). A line past the ones read for ``fields``
    continues their pattern: a list's rows are all alike.

    >>> block = b"*PART\\nFemur\\n      1000         1         7\\n"
    >>> f = field_at(block, 2, 25)
    >>> f.name, f.ref, f.defines, field_at(block, 2, 5).defines
    ('mid', 'material', False, True)
    >>> field_at(block, 1, 0) is None               # the title line
    True
    """
    if fields is None:
        fields = block_fields(block, long=long)
    if text is None:
        text = _line_of(block, line)
    if text is None or text.startswith(b"$") or not text.strip():
        return None
    infos = _layout(fields, line)
    if not infos:
        return None
    if b"," in text:                    # free format: the value the column is in
        index = text[:column].count(b",")
        ordered = sorted(infos, key=lambda f: f.start)
        return ordered[index] if index < len(ordered) else None
    for info in infos:
        if info.start <= column < info.start + info.width:
            return info
    return None


def header_line(fields: tuple[FieldInfo, ...] | list[FieldInfo]) -> str:
    """A ``$#`` comment naming ``fields`` above their columns, right-aligned as
    numbers are (the first one shortened by the two ``$#`` characters).

    >>> header_line(block_fields(b"*PART\\nx\\n         1         2         3\\n")[2])
    '$#     pid     secid       mid     eosid      hgid      grav    adpopt      tmid'
    """
    out = ""
    for info in sorted(fields, key=lambda f: f.start):
        if info.start < len(out):
            continue
        out = out.ljust(info.start)
        width = info.width - (2 if info.start == 0 else 0)
        text = info.name[:width].rjust(width)
        out = ("$#" + text) if info.start == 0 else out + text
    if not out.startswith("$#"):
        out = "$#" + out[2:]
    return out


def label_blocks(data: bytes, index: KeywordIndex, start: int = 0,
                 stop: int | None = None) -> Iterator[tuple[int, BlockLabel]]:
    """``(i, block_label(...))`` for the blocks ``start`` to ``stop`` of ``data``.

    A generator, so a caller can take a few hundred at a time between other
    work (a window's idle time); about 60 microseconds a block.
    """
    stop = len(index) if stop is None else min(stop, len(index))
    for i in range(start, stop):
        yield i, block_label(index.block(data, i))


# ---------------------------------------------------------------------------
# aligning a card, finding the fields that name an id
# ---------------------------------------------------------------------------


def _cut(line: bytes, infos) -> bool:
    """Whether ``line`` is typed out of its columns: a value runs across a field
    boundary (non-blank on both sides of a field's start), or one field holds
    two values."""
    for info in infos:
        if len(line[info.start:info.start + info.width].split()) > 1:
            return True
        p = info.start
        if 0 < p < len(line) and line[p - 1:p].strip() and line[p:p + 1].strip():
            return True
    return False


def align_card(line: bytes, fields) -> tuple[bytes, list[str]]:
    """``line`` (one card, without its line end) with each value put into the
    columns of its field: numbers right-justified, ``&parameter`` references
    and text left-justified, free format (commas) turned into fixed columns.

    The values are read by the fields' columns -- or, where one runs across a
    column boundary (typed out of place), by blanks, one per field in order.
    Returns the new line and what could not be placed: a value wider than its
    field (kept, so the line runs long), values past the last field.

    >>> fields = block_fields(b"*MAT_ELASTIC\\n         1       1.0       1.0\\n")[1]
    >>> align_card(b"1,7.8e-9,210.0,0.3", fields)
    (b'         1    7.8e-9     210.0       0.3', [])
    >>> align_card(b"  1 7.8e-9  210.0", fields)[0]
    b'         1    7.8e-9     210.0'
    >>> align_card(b"1,123456789012,1.0", fields)[1]
    ['ro: 123456789012 is wider than its 10 columns']
    """
    infos = sorted(fields, key=lambda f: f.start)
    if not infos:
        return line, []
    if b"," in line:
        tokens = [t.strip() for t in line.split(b",")]
    elif _cut(line, infos):
        tokens = line.split()
    else:
        tokens = [line[f.start:f.start + f.width].strip() for f in infos]
    problems: list[str] = []
    out = b""
    for info, token in zip(infos, tokens, strict=False):
        out = out.ljust(info.start)
        text = token.decode("latin-1")
        if len(token) > info.width:
            problems.append(f"{info.name}: {text} is wider than its {info.width} columns")
        left = info.type == "text" or text.lstrip("+-").startswith("&")
        out += token.ljust(info.width) if left else token.rjust(info.width)
    extra = tokens[len(infos):]
    if any(extra):
        problems.append("values past the last field: "
                        + " ".join(t.decode("latin-1") for t in extra if t))
        out += b" " + b" ".join(t for t in extra if t)
    return out.rstrip(), problems


@dataclass(frozen=True)
class Reference:
    """A field naming an id: block ``block`` of the index, ``line`` of the
    text (from 0), ``field`` the field (its columns on that line)."""

    block: int
    line: int
    field: FieldInfo


def _head(data: bytes, start: int, end: int, lines: int = 20) -> bytes:
    """The first ``lines`` lines of ``data[start:end]`` (a block's head), without
    copying the rest of a mesh block."""
    pos = start
    for _ in range(lines):
        nl = data.find(b"\n", pos, end)
        if nl < 0:
            return data[start:end]
        pos = nl + 1
    return data[start:pos]


def find_references(data: bytes, index: KeywordIndex, kind: str, ident: int, *,
                    long: bool = False, limit: int = 100_000) -> tuple[list[Reference], bool]:
    """The fields of ``data`` that name id ``ident`` of ``kind`` (``"material"``,
    ``"part"``, ``"curve"`` ...) -- the uses of an id, not where it is defined.

    Every occurrence of the digits is looked at (packed columns have no blank
    between two ids) and kept where the field there names that kind and holds
    exactly that id (or its negative: a curve given by sign). ``limit`` bounds
    the occurrences looked at; the second value says it was reached (the list
    is then incomplete).

    >>> text = (b"*PART\\nskin\\n        10         2         7\\n"
    ...         b"*MAT_ELASTIC\\n         7       1.0\\n*SECTION_SHELL\\n         7\\n")
    >>> refs, cut = find_references(text, keyword_index(text), "material", 7)
    >>> [(r.line, r.field.keyword, r.field.name) for r in refs], cut
    ([(2, '*PART', 'mid')], False)
    """
    needle = str(int(ident)).encode()
    offsets = index.offsets
    out: list[Reference] = []
    cache: dict[int, tuple[bytes, dict]] = {}
    seen_lines: set[tuple[int, int]] = set()
    pos, line, last = 0, 0, 0
    looked = 0
    while True:
        pos = data.find(needle, pos)
        if pos < 0:
            return out, False
        looked += 1
        if looked > limit:
            return out, True
        line += data.count(b"\n", last, pos)
        last = pos
        hit, pos = pos, pos + len(needle)
        start = data.rfind(b"\n", 0, hit) + 1
        if data[start:start + 1] in (b"$", b"*"):
            continue
        i = int(np.searchsorted(offsets, hit, side="right")) - 1
        if i < 0:
            continue
        if i not in cache:
            begin, end = index.span(i)
            head = _head(data, begin, end)
            cache[i] = (head, block_fields(head, long=long))
        head, fields = cache[i]
        end = data.find(b"\n", hit)
        text = data[start:len(data) if end < 0 else end].rstrip(b"\r")
        info = field_at(head, line - int(index.lines[i]), hit - start, fields=fields, text=text)
        if info is None or info.ref != kind or info.defines:
            continue
        if b"," in text:
            k = text[:hit - start].count(b",")
            token = text.split(b",")[k].strip()
        else:
            token = text[info.start:info.start + info.width].strip()
        try:
            value = int(token)
        except ValueError:
            continue
        if info.ref_sign == "negative" and value >= 0 or info.ref_sign == "positive" and value <= 0:
            continue                        # a number there, not an id
        if abs(value) == ident and (line, info.start) not in seen_lines:
            seen_lines.add((line, info.start))
            out.append(Reference(i, line, info))
