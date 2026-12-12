"""Label ranges of include files, and new ids drawn from them.

PRIMER reserves a block of ids (labels) for an include file with ``$`` comments
in that file::

    $PR_MIN_LABEL:        1000000
    $PR_MAX_LABEL:        1999999
    $PR_N_EL_MIN_LABEL:   5000000
    $PR_N_EL_MAX_LABEL:   5999999

``$PR_MIN_LABEL`` / ``$PR_MAX_LABEL`` hold for every kind of item, and the
``N_EL`` pair for nodes and elements, which usually need a wider range than
parts or materials; where only the general pair is given, nodes and elements
take it too. Either end may be left out (no ceiling, or a floor of 1). An item
added to the file, or renumbered in it, belongs inside the range -- which is
what :class:`IdAllocator` answers: the lowest id in range that nothing in the
model uses.

Where the markers live
----------------------
They are read from the lines a written file keeps: its header (the lines before
the first keyword, :attr:`~.includes.IncludeFile.preamble`, or the deck's own
for the master) and the body of its ``*KEYWORD`` card. A marker the reader found
anywhere else -- inside a ``*NODE`` block, whose comments a written file does
not keep -- is moved into the header (:func:`keep_markers`), so the range
survives a write. :func:`set_label_range` edits them there.

Which file's range
------------------
A file's own markers, else those of the file that includes it, up the chain to
the master: a file nested in a ranged one is part of that block. A model whose
files carry no markers allocates as before, one above the highest id in use --
except that it steps over every range some file reserved, so an item added to
an unranged file never lands in another file's block.

An ``*INCLUDE_TRANSFORM`` moves a file's ids by its IDxOFF offsets, and the
model holds them moved. Its markers are in the file's own numbering, so its
range is moved by the same offsets before it is used.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np

from ..._arrays import sorted_unique
from . import ids as idk

#: ``$PR_MIN_LABEL: 1000`` and friends: (``N_EL_`` or not, MIN/MAX, value).
_MARKER = re.compile(r"^\$PR_(N_EL_)?(MIN|MAX)_LABEL\s*:?\s*(-?\d+)\s*$", re.IGNORECASE)

#: The kinds the ``N_EL`` pair is for.
NODE_ELEMENT_KINDS = frozenset({idk.NODE, idk.ELEMENT})


@dataclass(frozen=True)
class LabelRange:
    """An inclusive id range; ``None`` at an end leaves that end open."""

    low: int | None = None
    high: int | None = None

    def __contains__(self, value: int) -> bool:
        return ((self.low is None or value >= self.low)
                and (self.high is None or value <= self.high))

    def outside(self, ids) -> np.ndarray:
        """The ``ids`` (an array) that lie outside the range, in their order."""
        ids = np.asarray(ids, dtype=np.int64)
        bad = np.zeros(ids.shape, dtype=bool)
        if self.low is not None:
            bad |= ids < self.low
        if self.high is not None:
            bad |= ids > self.high
        return ids[bad]

    def shifted(self, delta: int) -> LabelRange:
        return LabelRange(None if self.low is None else self.low + delta,
                          None if self.high is None else self.high + delta)

    def __str__(self) -> str:
        low = "" if self.low is None else str(self.low)
        high = "" if self.high is None else str(self.high)
        return f"{low}..{high}"


@dataclass(frozen=True)
class LabelRanges:
    """What one file's markers say: the general range and the nodes' and
    elements' (either ``None`` where the file does not give it)."""

    general: LabelRange | None = None
    nodes_elements: LabelRange | None = None

    def for_kind(self, kind: str) -> LabelRange | None:
        """The range an id of ``kind`` is drawn from (``N_EL`` before general)."""
        if kind in NODE_ELEMENT_KINDS and self.nodes_elements is not None:
            return self.nodes_elements
        return self.general

    def __bool__(self) -> bool:
        return self.general is not None or self.nodes_elements is not None


def parse_label_ranges(lines) -> LabelRanges:
    """The ranges the ``$PR_..._LABEL`` lines among ``lines`` give (later wins)."""
    ends: dict[tuple[bool, str], int] = {}
    for line in lines:
        m = _MARKER.match(line.strip())
        if m:
            ends[(bool(m.group(1)), m.group(2).upper())] = int(m.group(3))

    def pair(n_el: bool) -> LabelRange | None:
        low, high = ends.get((n_el, "MIN")), ends.get((n_el, "MAX"))
        return None if low is None and high is None else LabelRange(low, high)

    return LabelRanges(pair(False), pair(True))


def is_marker(line: str) -> bool:
    return bool(_MARKER.match(line.strip()))


# -- where a file keeps them ------------------------------------------------- #

def _header(deck, include) -> list[str]:
    return deck.preamble if include is None or include.is_master else include.preamble


def _keyword_cards(include) -> list:
    from ..keywords.control import KeywordMarker
    return [] if include is None else [kw for kw in include.keywords
                                       if isinstance(kw, KeywordMarker)]


def kept_lines(deck, include) -> list[str]:
    """The lines of ``include`` (``None``: the master) a written file keeps and
    the markers are read from: its header, and its ``*KEYWORD`` card's body."""
    lines = list(_header(deck, include))
    for card in _keyword_cards(include if include is not None else _master(deck)):
        lines.extend(card.body_lines)
    return lines


def keep_markers(deck, include, found: list[str]) -> None:
    """Move the markers ``found`` in a file's text that a write would drop into
    its header (called by the reader)."""
    kept = {line.strip() for line in kept_lines(deck, include) if is_marker(line)}
    lost = []
    for line in found:
        if line.strip() not in kept:
            kept.add(line.strip())            # a marker repeated in the body: once
            lost.append(line)
    _header(deck, include).extend(lost)


def set_label_range(deck, include, low: int | None, high: int | None, *,
                    nodes_elements: bool = False) -> None:
    """Write ``include``'s range (``None``: the master's) as its markers.

    ``nodes_elements`` sets the ``$PR_N_EL_...`` pair, else the general one. The
    pair's old markers go, wherever in the header or ``*KEYWORD`` card they were;
    an end given as ``None`` is left out. The new ones go at the end of the header.
    """
    if low is not None and high is not None and low > high:
        raise ValueError(f"label range {low}..{high} is empty")
    prefix = "$PR_N_EL_" if nodes_elements else "$PR_"
    target = include if include is not None else _master(deck)

    def other(line: str) -> bool:
        m = _MARKER.match(line.strip())
        return m is None or bool(m.group(1)) != nodes_elements

    head = _header(deck, include)
    head[:] = [line for line in head if other(line)]
    for card in _keyword_cards(target):
        card.body_lines[:] = [line for line in card.body_lines if other(line)]
    for end, value in (("MIN", low), ("MAX", high)):
        if value is not None:
            head.append(f"{prefix}{end}_LABEL: {int(value)}")


def _master(deck):
    return None if deck.includes is None else deck.includes.master


def _resolve_include(deck, include):
    """An :class:`~.includes.IncludeFile`, a file name, or ``None`` (the master)."""
    if include is None or not isinstance(include, str):
        return include
    found = None if deck.includes is None else deck.includes.by_name(include)
    if found is None:
        raise KeyError(f"no include file {include!r}")
    return found


def _offset(include, kind: str) -> int:
    """How far the model holds ``include``'s ids of ``kind`` from the file's own."""
    if include is None:
        return 0
    from ..keywords.include import OFFSET_KINDS
    total = 0
    for name, kinds in OFFSET_KINDS.items():
        value = include.frame.offsets.get(name)
        if kind in kinds and isinstance(value, (int, float)):
            total += int(value)
    return total


def label_range(deck, kind: str, include=None) -> LabelRange | None:
    """The range new ``kind`` ids in ``include`` (``None``: the master) are drawn
    from, in the model's numbering: the file's own markers, else the nearest
    including file's. ``None`` where no file up the chain gives one."""
    current = _resolve_include(deck, include)
    while True:
        found = parse_label_ranges(kept_lines(deck, current)).for_kind(kind)
        if found is not None:
            return found.shifted(_offset(current, kind))
        if current is None or current.parent is None:
            return None
        current = current.parent


def describe_ranges(deck, include=None) -> list[str]:
    """What ``include``'s label ranges are, a line each, for a reader: its own
    markers, else what it inherits and from which file; ``[]`` for none.

    In the model's numbering -- moved by an ``*INCLUDE_TRANSFORM``'s offsets,
    which the line then says."""
    include = _resolve_include(deck, include)
    current = include
    while True:
        own = parse_label_ranges(kept_lines(deck, current))
        if own:
            break
        if current is None or current.parent is None:
            return []
        current = current.parent
    source = "" if current is include else \
        f" (from {current.filename if current is not None else 'the master'})"
    lines = []
    for label, found, kind in (("Label range", own.general, idk.PART),
                               ("Nodes and elements", own.nodes_elements, idk.NODE)):
        if found is None:
            continue
        delta = _offset(current, kind)
        moved = f", {found} in the file" if delta else ""
        lines.append(f"{label}: {found.shifted(delta)}{moved}{source}")
    return lines


def _reserved(deck, kind: str) -> list[LabelRange]:
    """Every range any file gives for ``kind``, in the model's numbering."""
    files = [None] if deck.includes is None else list(deck.includes)
    out = []
    for inc in files:
        found = parse_label_ranges(kept_lines(deck, inc)).for_kind(kind)
        if found is not None:
            out.append(found.shifted(_offset(inc, kind)))
    return out


# -- what is taken ------------------------------------------------------------ #

def defined_ids_by_kind(keywords, kinds=None, *, resolve=None) -> dict[str, np.ndarray]:
    """``{kind: sorted unique ids}`` the ``keywords`` define (``*NODE``'s NID,
    ``*PART``'s PID ...), read through the id registry (:mod:`.ids`); only
    ``kinds`` when given.

    An id given as a ``&parameter`` is left out -- unless ``resolve`` (the raw
    field value -> the id, or ``None``) reads it: what is *taken* must count
    it, what can be *renumbered* must not (a parameter cannot be rewritten)."""
    found: dict[str, list] = {}
    for kw in keywords:
        refs = idk.refs_for(kw)
        if not refs:
            continue
        for ref in refs:
            if ref.role != idk.DEFINES or isinstance(ref, (idk.UnknownRef, idk.RangeRef)):
                continue
            if kinds is not None and ref.kind not in kinds:
                continue
            if ref.scalar:
                value = ref.read_one(kw)
                if value is None and resolve is not None:
                    from .graph import _raw_value
                    value = resolve(_raw_value(kw, ref))
                if value is not None:
                    found.setdefault(ref.kind, []).append(np.array([value], dtype=np.int64))
                continue
            values = ref.read(kw)
            if values is not None:
                found.setdefault(ref.kind, []).append(
                    np.asarray(values, dtype=np.int64).ravel())
    out = {}
    for kind, parts in found.items():
        flat = sorted_unique(np.concatenate(parts))
        out[kind] = flat[flat > 0]
    return out


def defined_ids(keywords, kind: str, *, resolve=None) -> np.ndarray:
    """Sorted unique ids of ``kind`` the ``keywords`` define."""
    return defined_ids_by_kind(keywords, (kind,), resolve=resolve).get(
        kind, np.empty(0, dtype=np.int64))


def taken_ids(deck, kind: str, keywords=None) -> np.ndarray:
    """Sorted unique ids of ``kind`` nothing new may take: every one the
    model's keywords (or ``keywords`` of it) define, those given as a
    ``&parameter`` by their value. A curve id also counts where a
    ``*DEFINE_TABLE`` owns the curve (its curves are no keywords of their own).
    Read from the keywords every time, so an id edited in place counts as it
    now is."""
    graph = deck.graph
    keywords = deck.keywords if keywords is None else list(keywords)
    ids = defined_ids(keywords, kind, resolve=graph._resolve_id)
    if kind == idk.CURVE:
        owned = [graph._resolve_id(curve.header.get("lcid"))
                 for kw in keywords for curve in getattr(kw, "curves", None) or ()
                 if hasattr(curve, "header")]
        owned = [c for c in owned if c]
        if owned:
            ids = np.union1d(ids, np.asarray(owned, dtype=np.int64))
    return ids


# -- ids outside their file's range ------------------------------------------- #

@dataclass(frozen=True)
class OutsideLabelRange:
    """The ``kind`` ids a file defines outside the label range it numbers in --
    the file's own or the one it inherits (a validation finding, not an error:
    LS-DYNA does not mind, but the next item numbered there will not match)."""

    include: str
    kind: str
    range: LabelRange
    count: int
    ids: tuple[int, ...]                 # the first few, ascending

    def __str__(self) -> str:
        shown = ", ".join(map(str, self.ids))
        more = f" (+{self.count - len(self.ids)} more)" if self.count > len(self.ids) else ""
        return (f"{self.include}: {self.count} {self.kind} id(s) outside its label range "
                f"{self.range}: {shown}{more}")


def _files(deck) -> list:
    return [None] if deck.includes is None else list(deck.includes)


def _any_markers(deck) -> bool:
    return any(is_marker(line) for inc in _files(deck) for line in kept_lines(deck, inc))


def ids_outside_ranges(deck, *, shown: int = 10) -> list[OutsideLabelRange]:
    """Every file's ids that lie outside the label range it numbers in, grouped
    per file and kind. ``[]`` at once for a model whose files carry no range."""
    if not _any_markers(deck):
        return []
    out = []
    for inc in _files(deck):
        ranges = {kind: label_range(deck, kind, inc) for kind in idk.ALL_KINDS}
        ranges = {k: r for k, r in ranges.items() if r is not None}
        if not ranges:
            continue
        keywords = deck.keywords if inc is None else inc.keywords
        for kind, ids in sorted(defined_ids_by_kind(keywords, ranges).items()):
            found = ranges[kind]
            bad = found.outside(ids)
            if len(bad):
                name = "the master file" if inc is None else inc.filename
                out.append(OutsideLabelRange(name, kind, found, int(len(bad)),
                                             tuple(int(i) for i in bad[:shown])))
    return out


def ids_outside(deck, keywords, include=None) -> dict[str, list[int]]:
    """``{kind: ids}`` the ``keywords`` define outside ``include``'s label range
    -- what moving them there would leave out of it. ``{}`` without a range."""
    include = _resolve_include(deck, include)
    out = {}
    for kind, ids in defined_ids_by_kind(list(keywords)).items():
        found = label_range(deck, kind, include)
        if found is not None:
            bad = found.outside(ids)
            if len(bad):
                out[kind] = bad.tolist()
    return out


# -- renumbering into a range ------------------------------------------------- #

@dataclass
class RangeRenumbering:
    """What :func:`renumber_into_range` did: ``{kind: {old: new}}``, and what it
    left -- an id another keyword defines as well, or a reference the id
    registry could not reach."""

    mapping: dict = None
    skipped: list = None

    def __post_init__(self) -> None:
        self.mapping = {} if self.mapping is None else self.mapping
        self.skipped = [] if self.skipped is None else self.skipped

    @property
    def count(self) -> int:
        return sum(len(m) for m in self.mapping.values())

    def __bool__(self) -> bool:
        return bool(self.count)


def renumber_into_range(deck, keywords, include=None, *, only=None) -> RangeRenumbering:
    """Give the ids ``keywords`` define that lie outside ``include``'s label
    range new ones inside it -- the lowest free -- and follow them everywhere
    they are used in the model.

    For a keyword moved into a ranged file, or a file's keywords brought in
    line; ``only`` (``{kind: ids}``) narrows it to those ids -- one row moved
    into a block. An id some keyword outside ``keywords`` defines too is left (an
    element id a shell and a solid share: renumbering one would carry the
    other's references along) and listed in ``skipped``; so is a kind without
    a range. Raises ``ValueError`` when the range has too few free ids left.
    """
    include = _resolve_include(deck, include)
    keywords = list(keywords)
    mine = {id(kw) for kw in keywords}
    own = defined_ids_by_kind(keywords)
    result = RangeRenumbering()
    plans = {}
    for kind, ids in own.items():
        found = label_range(deck, kind, include)
        if found is None:
            continue
        outside = found.outside(ids).tolist()
        if only is not None:
            wanted = {int(i) for i in only.get(kind, ())}
            outside = [i for i in outside if i in wanted]
        if not outside:
            continue
        others = taken_ids(
            deck, kind, [kw for kw in deck.keywords if id(kw) not in mine])
        shared = set(np.intersect1d(np.asarray(outside), others).tolist())
        for value in sorted(shared):
            result.skipped.append(f"{kind} {value}: defined by another keyword too")
        outside = [i for i in outside if i not in shared]
        if outside:
            plans[kind] = outside
    allocators = {kind: IdAllocator(deck, kind, include) for kind in plans}
    for kind, outside in plans.items():
        result.mapping[kind] = dict(zip(outside, allocators[kind].take(len(outside)),
                                        strict=True))
    for kind, mapping in result.mapping.items():
        report = idk.remap_ids(deck.keywords, idk.substitute(mapping), kinds=[kind])
        result.skipped.extend(str(s) for s in report.skipped)
    if result.mapping:
        deck.invalidate_graph()
    return result


class IdAllocator:
    """New ids of one kind for one include file, none of them in use.

    Within the file's label range when it has one (:func:`label_range`), the
    lowest free ids first; without one, above the highest id in use, stepping
    over every range another file reserved. Ids already handed out by this
    allocator count as taken, so one allocator gives a batch of distinct ids
    -- hold on to it while adding many items, since building it reads every
    id of the kind in the model.

    ``unseen`` names the blocks the reader kept verbatim that may define ids of
    this kind: their ids cannot be seen, and a warning says so once.

    ``start``: the ids begin there -- the lowest free ids from ``start`` on, ids in use
    stepped over (inside the label range, ``start`` has to lie in it; without one, ranges
    other files reserved are stepped over as well).

    Raises ``ValueError`` when the range has no free id left.
    """

    def __init__(self, deck, kind: str, include=None, *, taken: set | None = None,
                 warn: bool = True, start: int | None = None) -> None:
        if kind not in idk.ALL_KINDS:
            raise ValueError(f"unknown id kind {kind!r}")
        self.kind = kind
        self.include = _resolve_include(deck, include)
        self.range = label_range(deck, kind, self.include)
        # shared between the allocators of one pool (IdAllocators), so two files
        # numbering at once never hand out the same id
        self._taken = taken if taken is not None else set(
            taken_ids(deck, kind).tolist())
        self._highest = max(self._taken, default=0)
        # a range without a floor starts at 1 (the module docstring)
        self._reserved = [] if self.range is not None else sorted(
            (r if r.low is not None else LabelRange(1, r.high)
             for r in _reserved(deck, kind)),
            key=lambda r: r.low)
        prefixes = idk.DEFINING_KEYWORDS.get(kind, ())
        self.unseen = sorted({kw.name for kw in getattr(deck, "model_unsupported", ())
                              if kw.name.upper().startswith(prefixes)})
        if self.unseen and warn:
            warnings.warn(f"new {kind} ids cannot see the ids of "
                          f"{', '.join(self.unseen)} (kept verbatim)", stacklevel=3)
        self._next = (self.range.low if self.range is not None
                      and self.range.low is not None else None)
        if start is not None:
            start = int(start)
            if start < 1:
                raise ValueError(f"new {kind} ids start at 1 or above, not {start}")
            if self.range is not None:
                if start not in self.range:
                    where = getattr(self.include, "filename", "the file")
                    raise ValueError(f"{kind} ids from {start} on: outside the label range "
                                     f"{self.range} of {where}")
                self._next = max(start, self._next or 1)
            else:
                self._highest = start - 1

    def take(self, count: int = 1) -> list[int]:
        """``count`` new ids, ascending."""
        return [self.next() for _ in range(int(count))]

    def next(self) -> int:
        """One new id."""
        if self.range is not None:
            value = max(self._next if self._next is not None else 1, 1)
            high = self.range.high
            while value in self._taken and (high is None or value <= high):
                value += 1                     # past the ceiling: full, said below
            if value not in self.range:
                raise ValueError(f"no free {self.kind} id left in the label range "
                                 f"{self.range}")
            self._next = value + 1
        else:
            value = self._highest + 1
            moved = True
            while moved:                      # out of every reserved block, and free
                moved = False
                while value in self._taken:
                    value += 1
                for block in self._reserved:
                    if value in block:
                        if block.high is None:
                            raise ValueError(
                                f"every {self.kind} id above {value - 1} is reserved "
                                f"by a label range ({block})")
                        value, moved = block.high + 1, True
            self._highest = value
        self._taken.add(value)
        return value


class IdAllocators:
    """:class:`IdAllocator` s for several files and kinds at once, one per
    ``(kind, file)``, those of a kind sharing what is taken -- for an operation
    that numbers new items into more than one file (a mirrored copy)."""

    def __init__(self, deck) -> None:
        self._deck = deck
        self._taken: dict[str, set] = {}
        self._made: dict[tuple, IdAllocator] = {}

    def _kind_taken(self, kind: str) -> set:
        if kind not in self._taken:
            self._taken[kind] = set(taken_ids(self._deck, kind).tolist())
        return self._taken[kind]

    def reserve(self, kind: str, ids) -> None:
        """Count ``ids`` as taken too -- ones the registry cannot read as numbers
        (an id given by a ``&parameter``, resolved by the caller)."""
        self._kind_taken(kind).update(int(i) for i in ids)

    def __call__(self, kind: str, include=None) -> IdAllocator:
        include = _resolve_include(self._deck, include)
        key = (kind, id(include))
        if key not in self._made:
            first = not any(k == kind for k, _ in self._made)
            self._kind_taken(kind)
            self._made[key] = IdAllocator(self._deck, kind, include,
                                          taken=self._taken[kind], warn=first)
        return self._made[key]
