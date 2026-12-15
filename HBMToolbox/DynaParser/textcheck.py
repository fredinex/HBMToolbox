"""Checking and making keyword blocks as text.

Companions of :mod:`~HBMToolbox.DynaParser.textindex`, for an editor that holds
a deck as bytes and never builds the model:

* :func:`block_problems` finds what is wrong in one keyword block -- an unknown
  keyword, text where a number belongs, a value across a field boundary, a
  blank line that stops a list, a ``&name`` nobody defines -- as
  :class:`Problem` marks (line, column, width) a window can underline. A 2 KB
  block takes well under a millisecond; a block of 100 MB (a mesh) is checked
  by column on the bytes, without being parsed as keyword objects.
* :func:`keyword_template` makes a new block for a keyword -- its keyword
  line, title line, a ``$#`` header over every card and the cards as the
  writer writes a fresh keyword -- and :func:`keyword_names` lists the names
  it can be asked for, each with a one-line description.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import cache

import numpy as np

from .core.registry import _REGISTRY, resolve
from .lint import stray_blank
from .textindex import _layout, _parse_block, block_fields, header_line

#: A block above this many bytes, of a list keyword, is checked by column on the
#: bytes instead of by parsing it.
BULK_BYTES = 200_000

#: The most problems one call reports (a block of a million broken lines).
MAX_PROBLEMS = 1000

_INT = re.compile(rb"[+-]?\d+")
_REAL = re.compile(rb"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD]?[+-]?\d+)?")
_RUN = re.compile(rb"[^ \t\r]+")


@dataclass(frozen=True)
class Problem:
    """One thing wrong in a block.

    ``line`` counts from 0 in the block (the keyword line); ``column`` from 0;
    ``width`` is how many characters are marked (0 for a blank line). The
    ``severity`` is ``"error"`` (LS-DYNA or this reader will not take it as
    written) or ``"warning"`` (probably a slip).
    """

    line: int
    column: int
    width: int
    severity: str
    message: str


# ---------------------------------------------------------------------------
# checking a block
# ---------------------------------------------------------------------------


def _number_problems(i: int, start: int, tok: bytes, kind: str) -> Problem | None:
    """The problem of the text ``tok`` (stripped, non-empty) in a field of type
    ``kind`` starting at ``start``, or ``None``."""
    if kind == "integer":
        if _INT.fullmatch(tok):
            return None
        if _REAL.fullmatch(tok):
            return Problem(i, start, len(tok), "warning",
                           f"a real number ({tok.decode('latin-1')}) in an integer field")
    elif kind in ("real", "number"):
        if _REAL.fullmatch(tok) or (kind == "number" and _INT.fullmatch(tok)):
            return None
    else:
        return None
    return Problem(i, start, len(tok), "error",
                   f"'{tok.decode('latin-1')}' is not a number")


def _parameter(i: int, start: int, tok: bytes, parameters) -> Problem | None:
    """The problem of a ``&name`` value whose name no parameter defines."""
    name = tok.lstrip(b"+-")[1:].decode("latin-1").strip()
    if name and name not in parameters and name.lower() not in parameters:
        return Problem(i, start, len(tok), "error", f"parameter '{name}' is not defined")
    return None


def _check_line(i: int, line: bytes, infos, long: bool, parameters) -> list[Problem]:
    """The problems of card line ``i`` (``line``, without its line end) whose
    fields are ``infos``."""
    out: list[Problem] = []
    ordered = sorted(infos, key=lambda f: f.start)
    if b"," in line:                                  # free format: by commas
        pos = 0
        for k, text in enumerate(line.split(b",")):
            tok = text.strip()
            lead = len(text) - len(text.lstrip())
            if tok and k < len(ordered):
                if tok.lstrip(b"+-").startswith(b"&"):
                    found = _parameter(i, pos + lead, tok, parameters) \
                        if parameters is not None else None
                else:
                    found = _number_problems(i, pos + lead, tok, ordered[k].type)
                if found:
                    out.append(found)
            pos += len(text) + 1
        return out
    starts = {b.start for a, b in zip(ordered, ordered[1:], strict=False)
              if a.type != "text" and b.type != "text" and b.start}
    ends = {f.start + f.width for f in ordered}
    limit = max(160 if long else 80, max((f.start + f.width for f in ordered), default=0))
    touched: set[int] = set()
    for m in _RUN.finditer(line):                     # a value across a field boundary
        a, b = m.span()
        if a >= limit:
            out.append(Problem(i, a, len(line.rstrip()) - a, "warning",
                               f"nothing is read past column {limit}"))
            break
        crossed = [s for s in starts if a < s < b]
        if crossed and b not in ends:
            out.append(Problem(i, a, b - a, "error",
                               "a value runs across a field boundary"))
            touched.update(f.start for f in ordered if f.start < b and f.start + f.width > a)
    for info in ordered:
        if info.start in touched:
            continue
        seg = line[info.start:info.start + info.width]
        tok = seg.strip()
        if not tok:
            continue
        lead = len(seg) - len(seg.lstrip())
        if tok.lstrip(b"+-").startswith(b"&"):
            found = _parameter(i, info.start + lead, tok, parameters) \
                if parameters is not None else None
        elif info.type != "text" and len(seg.split()) > 1:
            found = Problem(i, info.start + lead, len(tok), "error",
                            "more than one value in the field")
        else:
            found = _number_problems(i, info.start + lead, tok, info.type)
        if found:
            out.append(found)
    return out


def _unreadable_line(lines: list[bytes], long: bool) -> int:
    """The first line of a block that does not parse (bisecting on how much of
    the block is read; the reader names the keyword, not the line)."""
    lo, hi = 1, len(lines)                            # lines[:hi] fails
    while lo < hi:
        mid = (lo + hi) // 2
        try:
            _parse_block(b"\n".join(lines[:mid]) + b"\n", long)
            lo = mid + 1
        except Exception:  # noqa: BLE001
            hi = mid
    return hi - 1


@cache
def _template_layout(head: str, long: bool) -> dict:
    """The fields of the cards a fresh keyword of this keyword line writes,
    by the card line's place among the block's lines (no comments)."""
    try:
        return _written(head, long)[1]
    except Exception:  # noqa: BLE001
        return {}


def _fallback(lines: list[bytes], layout: dict, template: dict) -> dict:
    """``layout`` with the lines it lacks filled from the ``template``, whose
    lines count no comments."""
    out = dict(layout)
    ordinal = 0
    for i, line in enumerate(lines[1:], 1):
        if line.startswith(b"$"):
            continue
        ordinal += 1
        if i not in out and not _layout(layout, i):
            infos = _layout(template, ordinal)
            if infos:
                out[i] = tuple(infos)
    return out


def _split(block: bytes) -> list[bytes]:
    lines = block.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return [line.rstrip(b"\r") for line in lines]


def block_problems(block: bytes, *, long: bool = False, parameters=None,
                   max_problems: int = MAX_PROBLEMS) -> list[Problem]:
    """What is wrong in one keyword block (its keyword line and body).

    Reported: an unknown keyword (warning); text in a number field, a value
    across a field boundary, two values in one field, a value past the card's
    last column; a real number in an integer field (warning); a blank line
    that stops a list keyword (see
    :func:`~HBMToolbox.DynaParser.lint.find_stray_empty_lines`); a block the
    reader cannot parse, at the line it fails on; and, when ``parameters``
    (the names of the defined ``*PARAMETER`` s, lower case; ``None`` skips the
    check) is given, a ``&name`` in a field that none defines. Free-format
    lines (with commas) are checked by value. At most ``max_problems`` are
    reported, in line order.

    A block over :data:`BULK_BYTES` of a list keyword (nodes, elements) is
    checked by column on the bytes, 139 MB in a few seconds, and its parse is
    not tried.

    >>> [(p.line, p.column, p.severity) for p in
    ...  block_problems(b"*MAT_ELASTIC\\n         1  7.8e-06       abc       0.3\\n")]
    [(1, 26, 'error')]
    >>> block_problems(b"*FOO_BAR\\n")[0].message
    'unknown keyword *FOO_BAR'
    """
    end = block.find(b"\n")
    head = (block if end < 0 else block[:end]).decode("utf-8", "replace").strip()
    if not head.startswith("*") or len(head.split()) == 0:
        return []
    cls, name = resolve(head)
    if cls is None:
        return [Problem(0, 0, len(head.split()[0]), "warning", f"unknown keyword {name}")]
    if name.startswith("*INCLUDE"):                   # the reader would open the file it names
        return []
    if len(block) > BULK_BYTES and (cls.LIST_TRUNCATES_ON_BLANK or cls.ACCEPTS_RAW):
        return _bulk_problems(block, cls, name, long, parameters, max_problems)
    lines = _split(block)
    problems: list[Problem] = []
    body = [line.decode("utf-8", "replace") for line in lines[1:]]
    found = stray_blank(cls, name, body)
    if found is not None:
        problems.append(Problem(found[0] + 1, 0, 0, "error",
                                f"blank line stops the list: {found[1]} following "
                                "record(s) are ignored"))
    layout = {}
    failed = -1
    try:
        _parse_block(block, long)
        layout = block_fields(block, long=long)
        if not cls.GROUPABLE:                         # one definition: the template's lines fit
            layout = _fallback(lines, layout, _template_layout(head, long))
    except Exception as exc:  # noqa: BLE001 -- whatever the reader raises
        failed = _unreadable_line(lines, long)
        reason = re.sub(r"^.*? at <string>:\d+: ", "", str(exc))
        template = _template_layout(head, long)
        good = block_fields(b"\n".join(lines[:max(failed, 1)]) + b"\n", long=long) or {}
        layout = _fallback(lines[:failed + 1], good, template)
    for i, line in enumerate(lines[1:], 1):
        if not line.strip() or line.startswith(b"$"):
            continue
        infos = _layout(layout, i)
        if infos and i not in layout and len(layout) < 2:
            infos = None                              # one card read: the rows after it are unknown
        found_here = _check_line(i, line, infos, long, parameters) if infos else []
        problems.extend(found_here)
        if i == failed and not any(p.line == i and p.severity == "error"
                                   for p in found_here):
            problems.append(Problem(i, 0, len(line.rstrip()), "error",
                                    f"cannot be read: {reason}"))
    if failed == 0:
        problems.append(Problem(0, 0, len(head), "error", "the keyword line cannot be read"))
    problems.sort(key=lambda p: (p.line, p.column))
    return problems[:max_problems]


#: The kinds of id :func:`id_problems` looks for by default.
ID_KINDS = ("part", "material", "section", "curve")


def id_problems(block: bytes, defined: dict[str, set[int]], *, long: bool = False,
                kinds=ID_KINDS) -> list[Problem]:
    """The fields of ``block`` that name an id of one of ``kinds`` -- a part,
    material, section or curve -- that ``defined`` (``{kind: ids}``, what the
    caller knows is defined) does not hold, as warnings. A zero is no id, a sign
    is dropped (a material's curve may be ``-LCID``; a field that names an id only by
    its sign is looked at when it has that sign) and a ``&parameter`` is not
    looked at. A block that does not parse, or is above :data:`BULK_BYTES`,
    gives none.

    >>> defined = {"material": {1}, "section": {1}, "part": set(), "curve": set()}
    >>> [(p.line, p.column, p.message) for p in
    ...  id_problems(b"*PART\\nx\\n         1         1         9\\n", defined)]
    [(2, 29, 'material 9 is not defined')]
    """
    if len(block) > BULK_BYTES:
        return []
    fields = block_fields(block, long=long)
    if not fields:
        return []
    out: list[Problem] = []
    for i, line in enumerate(_split(block)[1:], 1):
        if not line.strip() or line.startswith(b"$"):
            continue
        infos = _layout(fields, i)
        if not infos:
            continue
        ordered = sorted(infos, key=lambda f: f.start)
        free = b"," in line
        parts = line.split(b",") if free else None
        pos = 0
        spans = []
        if free:
            for text in parts:
                spans.append((pos + len(text) - len(text.lstrip()), text.strip()))
                pos += len(text) + 1
        for k, info in enumerate(ordered):
            if info.ref not in kinds or info.defines:
                continue
            if free:
                if k >= len(spans):
                    continue
                col, tok = spans[k]
            else:
                seg = line[info.start:info.start + info.width]
                tok, col = seg.strip(), info.start + len(seg) - len(seg.lstrip())
            if not _INT.fullmatch(tok):
                continue
            value = int(tok)
            if (info.ref_sign == "negative" and value >= 0
                    or info.ref_sign == "positive" and value <= 0):
                continue                              # a number there, not an id
            ident = abs(value)
            if ident and ident not in defined.get(info.ref, ()):
                out.append(Problem(i, col, len(tok), "warning",
                                   f"{info.ref} {ident} is not defined"))
    return out


#: The characters a field of each type holds, as a 256-entry lookup.
def _allowed(chars: bytes) -> np.ndarray:
    table = np.zeros(256, dtype=bool)
    table[np.frombuffer(chars, np.uint8)] = True
    return table


_INT_CHARS = _allowed(b" \t\r+-0123456789")
_REAL_CHARS = _allowed(b" \t\r+-.0123456789eEdD")
_SPACE = _allowed(b" \t\r")

_CHUNK = 100_000


def _shape(infos) -> tuple:
    return tuple((f.start, f.width, f.type) for f in sorted(infos, key=lambda f: f.start))


def _cards(layout: dict) -> list | None:
    """The cards of one record of a list block, in order -- the period of the
    layout's lines (``*ELEMENT_SHELL_THICKNESS``: connectivity, thickness) --
    or ``None`` when the lines read repeat no pattern."""
    keys = sorted(layout)
    if not keys:
        return None
    shapes = [_shape(layout[k]) for k in keys]
    for period in range(1, len(shapes) // 2 + 1):
        if all(shapes[i] == shapes[i % period] for i in range(len(shapes))):
            return [sorted(layout[keys[i]], key=lambda f: f.start) for i in range(period)]
    return None


def _screen(mat: np.ndarray, space: np.ndarray, ordered) -> np.ndarray:
    """The rows of ``mat`` (characters, one row per line) that fail the column
    screen of the card ``ordered``."""
    bad = np.zeros(len(mat), bool)
    prev_type = "text"
    for info in ordered:
        seg = mat[:, info.start:info.start + info.width]
        if info.type == "integer":
            bad |= ~_INT_CHARS[seg].all(axis=1)
        elif info.type in ("real", "number"):
            bad |= ~_REAL_CHARS[seg].all(axis=1)
        if info.type != "text" and info.width > 2:
            ns = ~space[:, info.start:info.start + info.width]
            bad |= (ns[:, :-2] & ~ns[:, 1:-1] & ns[:, 2:]).any(axis=1)
        if info.start and info.type != "text" and prev_type != "text":
            glued = ~space[:, info.start - 1] & ~space[:, info.start]
            bad |= glued & space[:, info.start:info.start + info.width].any(axis=1)
        prev_type = info.type
    return bad


def _bulk_problems(block: bytes, cls, name: str, long: bool, parameters,
                   max_problems: int) -> list[Problem]:
    """:func:`block_problems` of a long list block, by column on the bytes.

    The layout is the one of the first rows -- one card per record (nodes,
    elements), or several repeating (an element and its thickness card: data
    line ``k`` has card ``k mod n``, comment and blank lines not counted).
    Rows are screened in numpy -- characters a field cannot hold, two values in
    one field, a value glued across a field boundary, a line past the card --
    and only the rows that fail the screen are checked exactly.
    """
    head = block[:block.find(b"\n") + 1]
    cards = None
    for where in (0, 1, 2, 3):                       # the start, then a few places further in
        at = len(block) * where // 4
        at = block.find(b"\n", at) + 1 if where else len(head)
        cards = _cards(block_fields(head + block[at:at + 4000], long=long))
        if cards is not None:
            break
    if cards is None:                                 # not a plain list: its head only
        cut = block.find(b"\n", min(len(block), 100_000)) + 1 or len(block)
        return block_problems(block[:cut], long=long, parameters=parameters,
                              max_problems=max_problems)
    period = len(cards)
    limit = max(160 if long else 80, max(f.start + f.width for c in cards for f in c))
    data = np.frombuffer(block, np.uint8)
    nl = np.flatnonzero(data == 10)
    starts = np.concatenate(([0], nl + 1))
    ends = np.concatenate((nl, [len(data)]))
    keep = starts < len(data)                         # no line after a final newline
    starts, ends = starts[keep], ends[keep]
    cols = np.arange(limit + 1)
    problems: list[Problem] = []
    blank_rows: list[int] = []
    counted = 0                                       # data lines before this chunk
    for lo in range(1, len(starts), _CHUNK):
        time.sleep(0)                                 # let a window's thread have the interpreter
        s, e = starts[lo:lo + _CHUNK], ends[lo:lo + _CHUNK]
        idx = s[:, None] + cols
        mat = np.where(idx < e[:, None], data[np.minimum(idx, len(data) - 1)], 32)
        space = _SPACE[mat]
        comment = mat[:, 0] == 36
        blank = space.all(axis=1)
        blank_rows.extend((lo + np.flatnonzero(blank)).tolist())
        is_data = ~blank & ~comment
        card_of = (counted + np.cumsum(is_data) - 1) % period
        counted += int(is_data.sum())
        bad = (e - s - (data[np.maximum(e - 1, 0)] == 13)) > limit    # a trailing \r is no column
        for c, ordered in enumerate(cards):
            rows = np.flatnonzero(card_of == c) if period > 1 else slice(None)
            if period > 1:
                bad[rows] |= _screen(mat[rows], space[rows], ordered)
            else:
                bad |= _screen(mat, space, ordered)
        bad &= is_data
        for r in np.flatnonzero(bad):
            row = lo + int(r)
            line = block[int(starts[row]):int(ends[row])].rstrip(b"\r")
            problems.extend(_check_line(row, line, cards[int(card_of[r])], long, parameters))
        if len(problems) >= max_problems:
            break
    if counted % period:
        problems.append(Problem(len(starts) - 1, 0, 0, "error",
                                f"the last record has {counted % period} of its {period} cards"))
    if blank_rows and cls.LIST_TRUNCATES_ON_BLANK:
        body = [line.decode("utf-8", "replace") for line in _split(block)[1:]]
        found = stray_blank(cls, name, body)
        if found is not None:
            problems.append(Problem(found[0] + 1, 0, 0, "error",
                                    f"blank line stops the list: {found[1]} following "
                                    "record(s) are ignored"))
    problems.sort(key=lambda p: (p.line, p.column))
    return problems[:max_problems]


# ---------------------------------------------------------------------------
# making a block
# ---------------------------------------------------------------------------

#: Contact interface types, spelled out (the registry holds the family, not
#: its members); each also as ``..._ID`` and ``..._ID_TITLE``.
_CONTACT_TYPES = (
    "AUTOMATIC_SURFACE_TO_SURFACE", "AUTOMATIC_SINGLE_SURFACE", "AUTOMATIC_NODES_TO_SURFACE",
    "AUTOMATIC_GENERAL", "AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE",
    "AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK", "AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE_TIEBREAK",
    "AUTOMATIC_NODES_TO_SURFACE_TIEBREAK", "AUTOMATIC_SINGLE_SURFACE_TIED",
    "SURFACE_TO_SURFACE", "NODES_TO_SURFACE", "ONE_WAY_SURFACE_TO_SURFACE", "SINGLE_SURFACE",
    "TIED_SURFACE_TO_SURFACE", "TIED_NODES_TO_SURFACE", "TIED_SHELL_EDGE_TO_SURFACE",
    "TIED_SURFACE_TO_SURFACE_OFFSET", "TIED_NODES_TO_SURFACE_OFFSET",
    "TIED_SHELL_EDGE_TO_SURFACE_BEAM_OFFSET", "TIED_SURFACE_TO_SURFACE_CONSTRAINED_OFFSET",
    "TIED_NODES_TO_SURFACE_CONSTRAINED_OFFSET", "AUTOMATIC_SURFACE_TO_SURFACE_TIED_WELD",
    "ERODING_SURFACE_TO_SURFACE", "ERODING_SINGLE_SURFACE", "ERODING_NODES_TO_SURFACE",
    "CONSTRAINT_SURFACE_TO_SURFACE", "CONSTRAINT_NODES_TO_SURFACE",
    "RIGID_NODES_TO_RIGID_BODY", "RIGID_BODY_ONE_WAY_TO_RIGID_BODY",
    "RIGID_BODY_TWO_WAY_TO_RIGID_BODY", "AIRBAG_SINGLE_SURFACE", "FORCE_TRANSDUCER_PENALTY",
)


@cache
def _written(name: str, long: bool):
    """``(lines a fresh keyword writes, their fields, whether line 1 is a
    title)`` for a keyword name."""
    from .io import formats

    name = name.split()[0].upper()
    kws = _parse_block(name.encode() + b"\n", long)
    if not kws:
        raise ValueError(f"cannot make a block for {name}")
    with formats.format_mode("long" if long else "standard"):
        written = list(kws[0].write())
    cls, _ = resolve(name)
    titled = bool(cls is not None and (getattr(cls, "HAS_HEADING", False) or (
        getattr(cls, "HAS_TITLE_OPTION", False) and name.endswith("_TITLE"))))
    probe = list(written)
    if titled and len(probe) > 1:
        probe[1] = "x"                                # a blank title line is not paired
    fields = block_fields(("\n".join(probe) + "\n").encode(), long=long)
    return written, fields, titled


def keyword_template(name: str, *, long: bool = False, ident: int | None = None) -> bytes:
    """A new block for the registered keyword ``name`` (``*PART``,
    ``*SET_PART_LIST``, ``*MAT_ELASTIC_TITLE`` ...), as bytes with a final line
    end: the keyword line, a title line where the keyword has one, and each
    card the writer writes for a fresh keyword -- defaults as it writes them,
    blank where it leaves them blank -- under a ``$#`` header naming its
    fields. ``ident`` fills the field the keyword defines (a part's id, a
    material's, a set's ...), if it has one. ``long`` writes ``*KEYWORD
    LONG=Y`` widths. A name the registry cannot make raises ``ValueError``.

    >>> print(keyword_template("*MAT_ELASTIC", ident=7).decode())
    *MAT_ELASTIC
    $#     mid        ro         e        pr        da        db         k
             7       0.0       0.0       0.0       0.0       0.0       0.0
    <BLANKLINE>
    """
    written, fields, titled = _written(name, long)
    out = [written[0]]
    for i, line in enumerate(written[1:], 1):
        infos = fields.get(i)
        if infos:
            out.append(header_line(infos))
            if ident is not None:
                for info in infos:
                    if info.defines:
                        line = line.ljust(info.start + info.width)
                        line = (line[:info.start] + str(ident).rjust(info.width)
                                + line[info.start + info.width:]).rstrip()
                        ident = None
                        break
        elif i == 1 and titled:
            out.append("$#" + "title".rjust(78))
        out.append(line)
    return ("\n".join(out) + "\n").encode()


def _description(cls, name: str) -> str:
    """The first line of a keyword class's docstring, as a short sentence."""
    doc = (cls.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
    doc = re.sub(r"\s+", " ", doc).replace("``", "")
    if " -- " in doc:
        doc = doc.split(" -- ", 1)[1]
    else:
        # the name (and an alias in brackets) goes, with the comma after it
        doc = re.sub(r"^\*\S+(?:\s*\([^)]*\))?[\s,]*", "", doc)
    doc = doc.split(". ")[0].strip(" .;:")
    return doc[:100]


@cache
def keyword_names() -> list[tuple[str, str]]:
    """Every keyword name :func:`keyword_template` can make, as ``(name,
    description)`` sorted by name: each registered keyword, with its options
    spelled out one at a time (``_ID``, ``_TITLE`` and the others the keyword
    declares) and the contact interface types of the ``*CONTACT_`` family. The
    description is the first sentence of the keyword's documentation, ``""``
    where there is none.

    >>> names = dict(keyword_names())
    >>> "*SET_PART_LIST" in names and "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID" in names
    True
    """
    candidates: dict[str, type] = {}
    for base, cls in _REGISTRY.items():
        if base.rsplit("_", 1)[-1].isdigit():         # a numbered alias (*MAT_001)
            continue
        candidates[base] = cls
        for option in getattr(cls, "OPTIONS", ()) or ():
            candidates[base + option] = cls
        if getattr(cls, "HAS_TITLE_OPTION", False):
            candidates[base + "_TITLE"] = cls
    for kind in _CONTACT_TYPES:
        cls, _ = resolve(f"*CONTACT_{kind}")
        if cls is None:
            continue
        for suffix in ("", "_ID", "_ID_TITLE"):
            candidates[f"*CONTACT_{kind}{suffix}"] = cls
    out: list[tuple[str, str]] = []
    for name in sorted(candidates):
        resolved, _ = resolve(name)
        if resolved is None:
            continue
        try:
            keyword_template(name)
        except Exception:  # noqa: BLE001 -- not a keyword a block can be made for
            continue
        out.append((name, _description(candidates[name], name)))
    return out
