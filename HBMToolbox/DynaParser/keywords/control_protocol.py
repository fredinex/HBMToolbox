"""The base of the ``*CONTROL_*`` keywords: one protocol for their cards.

A control keyword keeps what it read as typed card rows (:attr:`_ControlKeyword.cards`,
see :class:`~HBMToolbox.DynaParser.core.cards.Cards`) and names the fields by
*declarations*: the cards a keyword has are described, the rows are read and
written through them. This module holds the base class and what it is built
from; ``control.py`` and the other ``control_*.py`` modules re-export what they
use. ``PROTOCOL`` in the class docstring of :class:`_ControlKeyword` says what a
keyword declares.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping, MutableSequence
from itertools import combinations

from ..core.card import Card
from ..core.cards import Cards
from ..core.field import Field, ParameterRef, number
from ..core.keyword import Keyword
from ..io import formats

__all__ = ["Choice", "_ControlKeyword", "_cf", "_row_has_value", "_text_card",
           "check_declaration", "control_classes", "declared_cards", "has_option",
           "unnamed_cards"]


# -- card helpers --------------------------------------------------------------

def _cf(*names: str, width: int = 10) -> Card:
    """A control card of ``number`` fields (int-or-real, format-preserving).

    ``width`` is the column width where it is not ten (``PM1..PM10`` of
    ``*CONTROL_SOLID`` are eight wide).
    """
    return Card(*(Field(n, number, width) for n in names))


def _text_card(name: str, width: int = 80) -> Card:
    """A card of one text field: a file name, a path, a word.

    Any card with a text (``str``) field -- or fields of different widths -- is
    read by the widths of its fields and written left justified, not cut into
    columns of ten and right justified as numbers are; this is the one-field
    case, ``Card(Field(name, str, 80))``.
    """
    return Card(Field(name, str, width))


def _is_field_card(card: Card) -> bool:
    """Whether ``card`` is read and written by its fields' own widths.

    So when it has a text field or fields of different widths. The other cards
    are columns of one width (ten, mostly) read as numbers.
    """
    widths = {f.base_width for f in card.fields}
    return len(widths) > 1 or any(f.ftype is str for f in card.fields)


def _card_width(card: Card | None) -> int | None:
    """The column width of a card of equal columns; ``None`` for a field card."""
    if card is None or not card.fields or _is_field_card(card):
        return None
    return card.fields[0].base_width


def _signature(card: Card) -> tuple:
    return tuple((f.name, f.base_width, f.ftype) for f in card.fields)


def _signature_of(card: Card | None):
    return None if card is None else _signature(card)


def _same_card(a: Card, b: Card) -> bool:
    return a is b or _signature(a) == _signature(b)


def _same_layout(a, b) -> bool:
    return len(a) == len(b) and all(_same_card(x, y) for x, y in zip(a, b, strict=True))


def _plain(value):
    """An integer code as an ``int``; ``None`` for what is no code (blank, reference)."""
    if isinstance(value, bool) or isinstance(value, ParameterRef):
        return None
    if isinstance(value, (int, float)) and value == int(value):
        return int(value)
    return value if isinstance(value, str) else None


def _row_has_value(row: list) -> bool:
    """Whether a typed card row carries a non-zero / non-blank entry.

    A row whose every column is blank (None) or a numeric zero has no value; any
    non-zero number, parameter reference or text token counts.
    """
    for token in row:
        if token is None:
            continue
        if isinstance(token, (int, float)) and not isinstance(token, bool):
            if token != 0:
                return True
        else:                       # ParameterRef or a text token (a flag/name)
            return True
    return False


def has_option(name: str, suffix: str) -> bool:
    """Whether the keyword ``name`` carries the option ``suffix`` (``"_SET"``).

    The suffix has to be a whole word of the name: ``_SET`` is in
    ``*CONTROL_EXPLICIT_SHADOW_SET`` and ``..._SET_POSITIVE``, not in ``..._SETTING``.

    Examples
    --------
    >>> has_option("*CONTROL_FORMING_AUTOPOSITION_PARAMETER_SET_POSITIVE", "_SET")
    True
    >>> has_option("*CONTROL_X_SETTING", "_SET")
    False
    """
    return re.search(re.escape(suffix.upper()) + r"(?=_|$)", name.upper()) is not None


class Choice:
    """A card of a repeated set whose layout the value in its own column picks.

    ``*CONTROL_FORMING_TIPPING``'s move cards are a rotation (first column 1) or
    a translation (first column 2): which fields the card has depends on what
    its own first column holds. ``variants`` maps that code to the card; a
    code not listed gets ``default`` (the first variant when none is given).
    Used in the tuple a keyword's :meth:`~_ControlKeyword.row_cards` returns --
    not as the first card of a set, and not among the fixed cards.
    """

    def __init__(self, column: int, variants: Mapping, default: Card | None = None) -> None:
        self.column = column
        self.variants = dict(variants)
        self.default = default if default is not None else next(iter(self.variants.values()))
        #: What the scans of a class's declarations (:func:`declared_cards`) walk.
        self.cards = [*self.variants.values(), self.default]

    def pick(self, row) -> Card:
        """The card for a stored row (positional values); ``default`` for none."""
        code = _plain(row[self.column]) if row is not None and len(row) > self.column else None
        return self.variants.get(code, self.default)

    def pick_values(self, values: Mapping) -> Card:
        """The card for a ``{field: value}`` dict (the selector under its own name)."""
        for card in self.cards:
            if len(card.fields) > self.column:
                code = _plain(values.get(card.fields[self.column].name))
                if code in self.variants:
                    return self.variants[code]
        return self.default


def _pick(slot, row) -> Card:
    return slot.pick(row) if isinstance(slot, Choice) else slot


def _pick_values(slot, values) -> Card:
    return slot.pick_values(values) if isinstance(slot, Choice) else slot


# -- reading and writing one row -----------------------------------------------

def _trim(row: list) -> list:
    while row and row[-1] is None:                   # trailing blanks carry no value
        row.pop()
    return row


def _parse_fields(card: Card, line: str) -> list:
    """A line read by the widths of ``card``'s fields: one value per field.

    A column that does not read as its field's type stays the text it is, as a
    column of a numeric card does.
    """
    row = []
    for f, raw in zip(card.fields, card.raw_columns(line), strict=False):
        try:
            row.append(f.parse(raw))
        except ValueError:
            row.append(raw.strip() or None)
    return _trim(row)


def _format_fields(card: Card, row: list, zero_blank: bool = False) -> str:
    """A row written by the widths of ``card``'s fields (text left justified)."""
    values = {}
    for j, f in enumerate(card.fields):
        value = row[j] if j < len(row) else None
        if isinstance(value, str) and f.ftype is not str:
            value = ParameterRef(name=value, raw=value) if len(value) <= f.width else value
        values[f.name] = value
    return card.format(values, zero_blank=zero_blank)


def _decode(card: Card, row: list) -> dict:
    """``{field: value}`` of one stored row, read through ``card``."""
    return {f.name: (row[j] if j < len(row) else None) for j, f in enumerate(card.fields)}


def _values_from(layout, rows) -> dict:
    """``{field: value}`` of the fixed cards ``layout`` over the stored ``rows``."""
    values: dict = {}
    for ci, card in enumerate(layout):
        if ci >= len(rows):
            break
        row = rows[ci]
        for j, f in enumerate(card.fields):
            if j < len(row) and row[j] is not None:
                values[f.name] = row[j]
    return values


def _encode(card: Card, values: Mapping) -> list:
    return _trim([values.get(f.name) for f in card.fields])


# -- the named-field view of the fixed cards -----------------------------------

class _CardValues:
    """A live ``{field: value}`` view over a control keyword's fixed cards.

    Addressed through the keyword's *active* layout
    (:meth:`_ControlKeyword.card_layout`: the option suffixes of its name and
    the values of its controlling fields decide which cards there are), so the
    editors can read/write named fields while the card storage (and its exact
    round-trip formatting) stays. Columns not covered by the cards are preserved.
    Setting a controlling field re-lays the cards: those whose layout changed
    are rebuilt from the named values (a field of the same name keeps its value,
    the others are blank), the rest stay as they are.
    """

    def __init__(self, kw: _ControlKeyword) -> None:
        self._kw = kw
        self._layout = kw.card_layout()
        self._pos: dict[str, tuple[int, int]] = {}
        for ci, card in enumerate(self._layout):
            for fj, field in enumerate(card.fields):
                self._pos[field.name] = (ci, fj)

    def get(self, name, default=None):
        loc = self._pos.get(name)
        if loc is None:
            return default
        ci, fj = loc
        rows = self._kw.cards.rows
        if ci < len(rows) and fj < len(rows[ci]) and rows[ci][fj] is not None:
            return rows[ci][fj]
        return default

    def __getitem__(self, name):
        return self.get(name)

    def __setitem__(self, name, value) -> None:
        self._apply({name: value}, strict=True)

    def __contains__(self, name) -> bool:
        return name in self._pos

    # Mapping protocol -- so ``dict(kw.values)`` yields a plain snapshot (the
    # editors take a carry-over copy this way).
    def keys(self):
        return self._pos.keys()

    def __iter__(self):
        return iter(self._pos)

    def __len__(self) -> int:
        return len(self._pos)

    def items(self):
        return [(name, self.get(name)) for name in self._pos]

    def values(self):  # noqa: A003 -- mapping method name
        return [self.get(name) for name in self._pos]

    def update(self, new) -> None:
        self._apply(new, strict=False)

    def _apply(self, new, strict: bool) -> None:
        kw = self._kw
        cls = type(kw)
        merged = {name: self.get(name) for name in self._pos}
        merged.update(new)
        layout = self._layout
        if cls.controlling_fields():
            for _ in range(5):
                again = cls.active_cards(merged, kw.name)
                if _same_layout(again, layout):
                    break
                layout = again
        names = {f.name for card in layout for f in card.fields}
        if strict:
            unknown = [k for k in new if k not in names]
            if unknown:
                raise KeyError(f"{kw.name} has no field {unknown[0]!r} here; "
                               f"fields: {', '.join(sorted(names))}")
        rows = kw.cards.rows
        old = self._layout
        if layout is not old and not _same_layout(layout, old):
            tail = rows[len(old):]
            fixed = []
            for ci, card in enumerate(layout):
                same = ci < len(old) and _same_card(old[ci], card)
                base = rows[ci] if same and ci < len(rows) else []
                row = [merged.get(f.name) if f.name in names else None for f in card.fields]
                row = _trim(row + base[len(card.fields):])
                fixed.append(row)
            rows[:] = fixed + tail
        else:
            for ci, card in enumerate(layout):
                n = len(card.fields)
                row = [merged.get(f.name) for f in card.fields]
                row += rows[ci][n:] if ci < len(rows) else []   # keep unmodeled columns
                _trim(row)
                if ci < len(rows):
                    rows[ci] = row
                else:
                    rows.append(row)
        kw._sync_widths()


# The id registry reads a keyword's ``values`` as a mapping (``isinstance`` of
# ``Mapping``); this view is one without being a ``dict``.
Mapping.register(_CardValues)


# -- the repeated cards -----------------------------------------------------------

class _RowValues(MutableMapping):
    """One repeated set of cards as a live ``{field: value}`` mapping.

    The keys are the fields of the cards the set has (a set of one card of a
    keyword whose sets may have two has no key of the second); a field set here
    is written into the keyword's card rows, a field that decides the layout of
    the set (``TYPE`` of a transformation) re-lays the set.
    """

    def __init__(self, view: _RowsView, index: int) -> None:
        self._view = view
        self._index = index

    def _span(self):
        return self._view._spans()[self._index]

    def _merged(self) -> dict:
        start, cards = self._span()
        rows = self._view._kw.cards.rows
        out: dict = {}
        for k, card in enumerate(cards):
            out.update(_decode(card, rows[start + k]))
        return out

    def __getitem__(self, name):
        merged = self._merged()
        if name not in merged:
            raise KeyError(name)
        return merged[name]

    def __iter__(self):
        return iter(self._merged())

    def __len__(self) -> int:
        return len(self._merged())

    def __setitem__(self, name, value) -> None:
        self.update({name: value})

    def __delitem__(self, name) -> None:
        raise TypeError("a field of a repeated card cannot be removed; set it to None")

    def update(self, new=(), **more) -> None:  # type: ignore[override]
        new = {**dict(new), **more}
        view = self._view
        kw = view._kw
        start, cards = self._span()
        merged = self._merged()
        unknown_here = [k for k in new if k not in merged]
        partial = len(cards) < len(kw._set_slots(merged))     # the data ended inside the set
        merged.update(new)
        slots = kw._set_slots(merged)
        again = [_pick_values(s, merged) for s in slots]
        if partial:
            again = again[: len(cards)]
        rows = kw.cards.rows
        if not _same_layout(again, cards):
            names = {f.name for card in again for f in card.fields}
            bad = [k for k in new if k not in names]
            if bad:
                raise KeyError(f"{kw.name} has no field {bad[0]!r} in this set")
            rows[start:start + len(cards)] = [_encode(card, merged) for card in again]
            view._cache = None
            kw._sync_widths()
            return
        if unknown_here:
            raise KeyError(f"{kw.name} has no field {unknown_here[0]!r} in this set")
        for k, card in enumerate(cards):
            n = len(card.fields)
            row = [merged.get(f.name) for f in card.fields]
            rows[start + k] = _trim(row + rows[start + k][n:])

    def __repr__(self) -> str:
        return repr(dict(self._merged()))


class _RowsView(MutableSequence):
    """The repeated sets of a keyword as a live list of :class:`_RowValues`.

    ``kw.rows`` returns one; ``append``, ``insert``, ``del``, item assignment
    take ``{field: value}`` dicts and write them into the keyword's cards.
    Rows that were not touched are written back as they were read. A keyword
    whose count is a field (``ROW_COUNT``) has the field kept in step.
    """

    def __init__(self, kw: _ControlKeyword) -> None:
        self._kw = kw
        self._cache = None

    def _spans(self) -> list:
        rows = self._kw.cards.rows
        stamp = len(rows)
        if self._cache is None or self._cache[0] != stamp:
            self._cache = (stamp, self._kw._plan()[1])
        return self._cache[1]

    def __len__(self) -> int:
        return len(self._spans())

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        n = len(self)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("row index out of range")
        return _RowValues(self, index)

    def _end(self) -> int:
        """The index in ``cards.rows`` just past the last set."""
        spans = self._spans()
        if not spans:
            return len(self._kw._plan()[0])
        start, cards = spans[-1]
        return start + len(cards)

    def _replace(self, first: int, count: int, new_rows: list, added: int) -> None:
        kw = self._kw
        rows = kw.cards.rows
        fixed = len(kw._plan()[0])
        while len(rows) < fixed:
            rows.append([])
        spans = self._spans()
        lo = spans[first][0] if first < len(spans) else self._end()
        hi = (spans[first + count - 1][0] + len(spans[first + count - 1][1])
              if count else lo)
        total = len(spans) - count + added
        rows[lo:hi] = new_rows
        self._cache = None
        kw._sync_count(total)
        kw._sync_widths()

    def __setitem__(self, index, value) -> None:
        if isinstance(index, slice):
            raise TypeError("assign rows one at a time")
        self._replace(index % len(self), 1, self._kw._encode_set(value), 1)

    def __delitem__(self, index) -> None:
        if isinstance(index, slice):
            for i in sorted(range(*index.indices(len(self))), reverse=True):
                del self[i]
            return
        self._replace(index % len(self), 1, [], 0)

    def insert(self, index, value) -> None:
        n = len(self)
        index = max(0, min(n, index if index >= 0 else index + n))
        self._replace(index, 0, self._kw._encode_set(value), 1)

    def __eq__(self, other) -> bool:
        try:
            return [dict(r) for r in self] == [dict(r) for r in other]
        except TypeError:
            return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return repr([dict(r) for r in self])


# -- the base class ------------------------------------------------------------------

class _ControlKeyword(Keyword):
    """Base for ``*CONTROL_*`` keywords: the cards a keyword declares, the rows it keeps.

    **Storage.** What was read is kept as typed rows in :attr:`cards` (one list
    of values per line, by field position; a number as ``int`` / ``float`` /
    ``ParameterRef``, text as ``str``, blank as ``None``) and written back from
    them, so a deck round-trips and a field set changes its column only.
    Everything below is a *declaration* over those rows.

    **Fixed cards.** :attr:`CARDS` are the cards every instance of the keyword
    has. The layout *of an instance* is :meth:`active_cards` ``(values, name)``:
    by default :attr:`CARDS` plus the cards :attr:`OPTION_CARDS` adds for the
    option suffixes in the name; a keyword whose cards follow a value (the
    ``ADPTYP`` of ``*CONTROL_ADAPTIVE``) overrides it, reads ``values`` (a
    ``{field: value}`` dict of the fields read so far) and lists the fields
    that decide in :attr:`CONTROLLING` (:meth:`controlling_fields`). The named
    view -- :attr:`values`, ``kw.<field>`` -- maps a field to its column through
    the layout of the instance, never through :attr:`CARDS`; setting a
    controlling field re-lays the cards. A card is read in columns of one width
    (ten unless its fields are of another width: ``_cf(..., width=8)``) unless it
    has a text field or fields of different widths -- then each field is read
    by its own width and text is written left justified (a file name is not
    cut up; see :func:`_text_card`).

    **Optional cards.** The first :attr:`REQUIRED` cards (plus
    :attr:`REQUIRED_BY_OPTION`, :meth:`required_cards`) are always written, the
    rest only up to the last one that holds a value (later cards are positional,
    so the ones before it are written too).

    **Repeated cards.** :attr:`ROW_CARDS` is one set of cards (a tuple of
    :class:`Card`) that repeats after the fixed cards -- to the next keyword, or
    :attr:`ROW_COUNT` (the name of a field with the number of sets), or
    :meth:`row_count`. :meth:`row_cards` ``(first, name)`` says which cards a
    set has when that depends on its first card (``first``: ``{field: value}``
    of it) or the name's options; a :class:`Choice` among them picks the card
    by its own first column. :attr:`rows` is the list of sets, each a live
    ``{field: value}`` mapping; assign a list of dicts, ``append`` /
    ``insert`` / ``del`` rows. Rows that were not touched are written back
    exactly. A keyword whose list is ended by a blank line sets
    :attr:`LIST_TRUNCATES_ON_BLANK` (a blank row is then written as zeros).

    **Flags and free text.** :attr:`NO_CARDS` marks a keyword that has no card
    (its presence is the setting); :attr:`FREE_TEXT` one whose body is text of a
    sub-language (:attr:`lines`, kept verbatim), not cards.

    **Options.** :attr:`OPTIONS` are the option suffixes the registry matches
    after the keyword name; :meth:`option_suffixes` the toggles of an editor
    (the same, by default).

    **Audit.** :func:`unnamed_cards` lists the written cards of an instance that
    no declaration names, :attr:`UNNAMED` says which cards of the manual a class
    does not name yet, :func:`check_declaration` checks a class's declarations.
    """

    #: Number of leading cards that are always written (the rest are optional).
    REQUIRED = 1

    #: ``{option suffix: number}`` of cards the option adds to the required ones.
    REQUIRED_BY_OPTION: dict = {}

    #: One per model: a later block replaces an earlier one.
    compare_singleton = True

    #: The fixed cards (list of :class:`Card`).
    CARDS: list = []

    #: ``{option suffix: [Card, ...]}`` of the cards an option appends to :attr:`CARDS`.
    OPTION_CARDS: dict = {}

    #: One set of repeated cards (see :meth:`row_cards`); empty: no repeated cards.
    ROW_CARDS: tuple = ()

    #: The field (of the fixed cards) that holds the number of repeated sets;
    #: ``None``: they run to the next keyword (or :meth:`row_count` says).
    ROW_COUNT: str | None = None

    #: The option suffixes (``"_SET"``): what the registry matches after the name.
    OPTIONS: tuple = ()

    #: The fields whose value decides which cards follow (see :meth:`active_cards`).
    CONTROLLING: tuple = ()

    #: ``{card index: base column width}`` of cards not 10 wide that have no
    #: declaration of their own (a named card carries its width).
    ROW_WIDTHS: dict = {}

    #: The keyword has no card by the manual: its presence is the setting.
    NO_CARDS = False

    #: The body is text of a sub-language, kept verbatim in :attr:`lines`.
    FREE_TEXT = False

    #: What of the manual this class does not name yet (card labels as the
    #: manual has them); empty when every card is named.
    UNNAMED: tuple = ()

    #: Whether the keyword has repeated cards (set by the class declarations).
    HAS_ROWS = False

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls.HAS_ROWS = bool(cls.ROW_CARDS) or (
            cls.row_cards.__func__ is not _ControlKeyword.row_cards.__func__)

    # -- the declarations a keyword overrides ----------------------------------

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        """The fixed cards a keyword called ``name`` has, given the field ``values``.

        :attr:`CARDS` plus the :attr:`OPTION_CARDS` of the options in ``name``;
        override where the cards follow a value (and name that value in
        :attr:`CONTROLLING`). ``values`` is a ``{field: value}`` dict of what
        has been read so far; do not assume a field is there.
        """
        cards = list(cls.CARDS)
        for suffix, more in cls.OPTION_CARDS.items():
            if has_option(name, suffix):
                cards += more
        return cards

    @classmethod
    def controlling_fields(cls) -> set[str]:
        """The fields whose value decides which cards the keyword has."""
        return set(cls.CONTROLLING)

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """The option suffixes an editor offers as toggles."""
        return list(cls.OPTIONS)

    @classmethod
    def required_cards(cls, values, name: str = "") -> int:
        """How many leading cards are always written."""
        return cls.REQUIRED + sum(n for suffix, n in cls.REQUIRED_BY_OPTION.items()
                                  if has_option(name, suffix))

    @classmethod
    def row_cards(cls, first: Mapping, name: str = "") -> tuple:
        """The cards of one repeated set, given the values of its first card.

        :attr:`ROW_CARDS` by default. Override where a set has more cards under
        a condition (``first['type']``) or where the cards follow an option in
        ``name``; ``first`` is ``{}`` when only the first card is asked for, so
        the first element must not depend on it. May hold :class:`Choice`
        slots (not first). Return ``()`` where the variant has no repeated cards.
        """
        return cls.ROW_CARDS

    @classmethod
    def row_count(cls, values: Mapping, name: str = "") -> int | None:
        """How many sets there are (``None``: to the next keyword).

        The value of :attr:`ROW_COUNT` by default; override for a count that
        is computed (``ceil(NPEXCL / 8)`` cards of eight ids).
        """
        if cls.ROW_COUNT is None:
            return None
        count = _plain(values.get(cls.ROW_COUNT))
        return count if isinstance(count, int) and count >= 0 else 0

    # -- construction ---------------------------------------------------------

    def __init__(self, name: str, cards=None) -> None:
        super().__init__(name)
        if self.FREE_TEXT:
            self.lines = [str(line) for line in (cards or ())]
            self.cards = Cards()
            return
        if isinstance(cards, Cards):
            self.cards = cards
        else:
            self.cards = Cards()
            self._load([str(line) for line in (cards or ())])
        self._sync_widths()

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> _ControlKeyword:
        if cls.FREE_TEXT:
            return cls(name, list(body_lines))
        # A blank line is a card (all its defaults), as LS-DYNA reads it: dropping
        # it moved the cards after it up one place. Trailing blank lines are none
        # -- beyond the required cards, which are written whatever they hold.
        data = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        keep = cls.required_cards({}, name)
        while len(data) > keep and not data[-1].strip():
            data.pop()
        return cls(name, data)

    def _load(self, lines: list[str]) -> None:
        """Read ``lines`` into :attr:`cards` through the declarations.

        The layout follows values read on the way, so the lines are first cut
        into plain columns, the layout is taken from those, and every line is
        read again by the card it belongs to -- until the two agree.
        """
        if self.LIST_TRUNCATES_ON_BLANK:
            lines = [ln for ln in lines if ln.strip()]
        rows = Cards.parse(lines, self.ROW_WIDTHS).rows
        for _ in range(4):
            per_row = self._plan(rows)[2]
            fresh = [self._read_line(line, per_row[i], i) for i, line in enumerate(lines)]
            if fresh == rows:
                break
            rows = fresh
        self.cards.rows = rows
        # What was written is written back as it was while the row is as read: a
        # real keeps its spelling (``1.0E+20``), a name its blanks.
        mode = formats.active_mode()
        per_row = self._plan(rows)[2]
        self._raw = {i: (line.rstrip(), list(rows[i]), _signature_of(per_row[i]), mode)
                     for i, line in enumerate(lines) if "$" not in line}

    def _read_line(self, line: str, card: Card | None, index: int) -> list:
        if card is not None and _is_field_card(card):
            return _parse_fields(card, line)
        width = _card_width(card) or self.ROW_WIDTHS.get(index, Cards.BASE_WIDTH)
        return Cards.parse([line], {0: width}).rows[0]

    # -- the layout of an instance --------------------------------------------------

    def card_layout(self, rows=None) -> list[Card]:
        """The fixed cards this instance has now (options and values applied)."""
        cls = type(self)
        rows = self.cards.rows if rows is None else rows
        layout = cls.active_cards({}, self.name)
        if not cls.controlling_fields():
            return layout
        for _ in range(5):
            again = cls.active_cards(_values_from(layout, rows), self.name)
            if _same_layout(again, layout):
                break
            layout = again
        return layout

    def _set_slots(self, first: Mapping) -> tuple:
        return tuple(type(self).row_cards(first, self.name))

    def _plan(self, rows=None):
        """``(fixed layout, [(start, cards) per set], card per row)`` of the rows."""
        rows = self.cards.rows if rows is None else rows
        layout = self.card_layout(rows)
        n = len(rows)
        per_row: list = [layout[i] if i < len(layout) else None for i in range(n)]
        spans: list = []
        cls = type(self)
        if cls.HAS_ROWS and n > len(layout):
            limit = cls.row_count(_values_from(layout, rows), self.name)
            start = len(layout)
            while start < n and (limit is None or len(spans) < limit):
                slots = self._set_slots({})
                if not slots:
                    break
                first = _decode(_pick(slots[0], rows[start]), rows[start])
                slots = self._set_slots(first) or slots
                cards = []
                for k, slot in enumerate(slots):
                    if start + k >= n:
                        break
                    card = _pick(slot, rows[start + k])
                    cards.append(card)
                    per_row[start + k] = card
                spans.append((start, tuple(cards)))
                start += len(cards)
        return layout, spans, per_row

    def _widths(self, per_row) -> dict:
        widths = {}
        for i, card in enumerate(per_row):
            width = _card_width(card) if card is not None else self.ROW_WIDTHS.get(i)
            if width is not None and width != Cards.BASE_WIDTH:
                widths[i] = width
        return widths

    def _sync_widths(self) -> None:
        """Give :attr:`cards` the widths of the rows' cards (rows have moved)."""
        if not self.FREE_TEXT:
            self.cards.widths = self._widths(self._plan()[2])

    def _sync_count(self, count: int) -> None:
        if self.ROW_COUNT is not None and self.ROW_COUNT in self.values:
            self.values.update({self.ROW_COUNT: count})

    # -- the named view and the rows ------------------------------------------------

    @property
    def values(self) -> _CardValues:
        """A live named-field view over the fixed cards (see :class:`_CardValues`)."""
        return _CardValues(self)

    @classmethod
    def _field_names(cls) -> frozenset:
        names = cls.__dict__.get("_FIELD_NAMES")
        if names is None:
            found = [*cls.CARDS, *(c for more in cls.OPTION_CARDS.values() for c in more)]
            options = cls.option_suffixes()
            for r in range(len(options) + 1):
                for combo in combinations(options, min(r, 3)):
                    found += cls.active_cards({}, cls.keyword + "".join(combo))
            names = frozenset(f.name for card in found for f in card.fields)
            cls._FIELD_NAMES = names
        return names

    # ``kw.endtim = 0.15`` reads and writes the card field, as ``part.secid`` and
    # ``mat.ro`` do -- without this it quietly set a Python attribute and the
    # deck kept its old value.
    def __getattr__(self, name):
        if not name.startswith("_"):
            cls = type(self)
            if name in cls._field_names() or (
                    cls.controlling_fields() and "cards" in self.__dict__
                    and name in self.values):          # a field of a conditional card
                return self.values.get(name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name, value) -> None:
        if not name.startswith("_") and name not in ("name", "cards"):
            cls = type(self)
            if name in cls._field_names() or (
                    cls.controlling_fields() and "cards" in self.__dict__
                    and name in self.values):
                self.values[name] = value
                return
        super().__setattr__(name, value)

    @property
    def rows(self) -> _RowsView:
        """The repeated sets of cards: a live list of ``{field: value}`` mappings.

        Assign a list of dicts to replace them; ``append`` / ``insert`` / ``del``
        / item assignment edit them. Only on a keyword with :attr:`ROW_CARDS`.
        """
        if not type(self).HAS_ROWS:
            raise AttributeError(f"{type(self).__name__!r} has no repeated cards")
        return _RowsView(self)

    @rows.setter
    def rows(self, new) -> None:
        if not type(self).HAS_ROWS:
            raise AttributeError(f"{type(self).__name__!r} has no repeated cards")
        view = _RowsView(self)
        sets = [self._encode_set(item) for item in new]
        view._replace(0, len(view), [row for one in sets for row in one], len(sets))

    def _encode_set(self, values: Mapping) -> list[list]:
        """The card rows of one set given as ``{field: value}``."""
        slots = self._set_slots({})
        if not slots:
            raise TypeError(f"{self.name} has no repeated cards")
        first = {f.name: values.get(f.name) for f in _pick_values(slots[0], values).fields}
        slots = self._set_slots(first) or slots
        cards = [_pick_values(slot, values) for slot in slots]
        names = {f.name for card in cards for f in card.fields}
        unknown = [k for k in values if k not in names]
        if unknown:
            raise KeyError(f"{self.name} has no field {unknown[0]!r} in a row; "
                           f"fields: {', '.join(sorted(names))}")
        return [_encode(card, values) for card in cards]

    def compare_schema(self) -> dict:
        """``{(row, column): name}`` the comparison names the cells of :attr:`cards` by."""
        layout, spans, _ = self._plan()
        found: dict = {}
        seen: set = set()
        for ci, card in enumerate(layout):
            for j, f in enumerate(card.fields):
                if f.name not in seen:
                    seen.add(f.name)
                    found[(ci, j)] = f.name
        for index, (start, cards) in enumerate(spans):
            for k, card in enumerate(cards):
                for j, f in enumerate(card.fields):
                    found[(start + k, j)] = f"rows[{index}].{f.name}"
        return found

    # -- writing --------------------------------------------------------------------

    def _kept(self):
        """``(number of rows written, layout, per-row cards)``."""
        layout, _spans, per_row = self._plan()
        rows = self.cards.rows
        if type(self).HAS_ROWS and len(rows) > len(layout):
            return len(rows), layout, per_row      # a list runs to the next keyword
        required = type(self).required_cards(_values_from(layout, rows), self.name)
        optional = rows[required:]
        last = max((i for i, row in enumerate(optional) if _row_has_value(row)), default=-1)
        return min(required, len(rows)) + last + 1, layout, per_row

    def write(self) -> list[str]:
        if self.FREE_TEXT:
            return [self.name, *self.lines]
        if self.LIST_TRUNCATES_ON_BLANK:
            self._complete_last_set()
        count, layout, per_row = self._kept()
        return [self.name, *self._lines(count, layout, per_row)]

    def _complete_last_set(self) -> None:
        """Give a last set that ends early the cards it lacks: written as zeros
        (a list ended by a blank line must not be cut short by a missing card)."""
        spans = self._plan()[1]
        if not spans:
            return
        start, cards = spans[-1]
        first = _decode(cards[0], self.cards.rows[start])
        wanted = len(self._set_slots(first))
        if len(cards) < wanted:
            self.cards.rows.extend([] for _ in range(wanted - len(cards)))
            self._sync_widths()

    def _lines(self, count: int, layout, per_row) -> list[str]:
        kept = self.cards.rows[:count]
        lines = Cards(kept, self._widths(per_row)).write()
        raw = getattr(self, "_raw", None) or {}
        mode = formats.active_mode()
        for i, row in enumerate(kept):
            card = per_row[i]
            was = raw.get(i)
            if was is not None and was[1] == row and was[2] == _signature_of(card) \
                    and was[3] == mode:
                lines[i] = was[0]
            elif card is not None and _is_field_card(card):
                zero = self.LIST_TRUNCATES_ON_BLANK and i >= len(layout)
                lines[i] = _format_fields(card, row, zero_blank=zero)
            elif (card is not None and not lines[i].strip() and self.LIST_TRUNCATES_ON_BLANK
                  and i >= len(layout)):
                lines[i] = card.format({}, zero_blank=True)
        return lines

    def unnamed_cards(self) -> list[tuple[int, str]]:
        """``(row index, written line)`` of the cards written that no declaration names."""
        return unnamed_cards(self)


# -- the audit ----------------------------------------------------------------------

def unnamed_cards(kw: _ControlKeyword) -> list[tuple[int, str]]:
    """The written cards of ``kw`` that have no field schema: ``(index, line)``.

    A card is named when it is one of the fixed cards of the instance's layout
    or belongs to a repeated set; a keyword that keeps further cards as read
    (a card its class does not declare, or one the data has beyond the layout)
    reports them here. ``[]`` means every written card is named (a free-text
    keyword reports nothing: it has no cards).
    """
    if kw.FREE_TEXT:
        return []
    count, layout, per_row = kw._kept()
    lines = kw._lines(count, layout, per_row)
    return [(i, lines[i]) for i in range(count) if per_row[i] is None]


def declared_cards(cls) -> list[Card]:
    """Every card a class declares, in any option or variant (class attributes
    and the cards it gets for each combination of its options)."""
    found: list[Card] = []
    seen: set = set()

    def walk(thing) -> None:
        if isinstance(thing, Card):
            if id(thing) not in seen:
                seen.add(id(thing))
                found.append(thing)
        elif isinstance(thing, Choice):
            walk(thing.cards)
        elif isinstance(thing, (list, tuple)):
            for item in thing:
                walk(item)
        elif isinstance(thing, dict):
            for item in thing.values():
                walk(item)

    for klass in cls.__mro__:
        for key, value in vars(klass).items():
            if not key.startswith("__"):
                walk(value)
    if issubclass(cls, _ControlKeyword) and cls.keyword:
        options = list(cls.option_suffixes())
        names = [cls.keyword]
        for r in range(1, min(len(options), 3) + 1):
            names += [cls.keyword + "".join(c) for c in combinations(options, r)]
        for name in names:
            walk(cls.active_cards({}, name))
            walk(list(cls.row_cards({}, name)))
    return found


def control_classes() -> list[type]:
    """Every registered ``*CONTROL_*`` keyword class, by keyword name."""
    from ..core import registry

    found = {cls for name, cls in registry._REGISTRY.items() if name.startswith("*CONTROL")}
    return sorted(found, key=lambda c: c.keyword)


def check_declaration(cls) -> list[str]:
    """What is inconsistent in the declarations of the control class ``cls``.

    ``[]`` when they are fine: a class has cards unless it is marked
    :attr:`~_ControlKeyword.NO_CARDS` or :attr:`~_ControlKeyword.FREE_TEXT`
    (and then has none); the two marks exclude each other; field names do not
    repeat within one layout (``unused_*`` placeholders aside); the controlling
    fields and the :attr:`~_ControlKeyword.ROW_COUNT` field exist.
    """
    problems = []
    cards = declared_cards(cls)
    marked = cls.NO_CARDS or cls.FREE_TEXT
    if cls.NO_CARDS and cls.FREE_TEXT:
        problems.append("NO_CARDS and FREE_TEXT together")
    if marked and cards:
        problems.append("marked NO_CARDS/FREE_TEXT but declares cards")
    if not marked and not cards:
        problems.append("declares no card (mark a switch NO_CARDS, a text block FREE_TEXT)")
    names = {f.name for card in cards for f in card.fields}
    for field in cls.controlling_fields():
        if field not in names:
            problems.append(f"controlling field {field!r} is no field")
    if cls.ROW_COUNT is not None and cls.ROW_COUNT not in names:
        problems.append(f"ROW_COUNT {cls.ROW_COUNT!r} is no field")
    if cls.ROW_COUNT is not None and not cls.HAS_ROWS:
        problems.append("ROW_COUNT without repeated cards")
    layouts = [cls.active_cards({}, cls.keyword)]
    layouts += [list(cls.row_cards({}, cls.keyword))]
    for layout in layouts:
        flat = [f.name for card in layout if isinstance(card, Card) for f in card.fields
                if not f.name.startswith(("unused", "_"))]
        dup = sorted({n for n in flat if flat.count(n) > 1})
        if dup:
            problems.append(f"field names repeat within a layout: {', '.join(dup)}")
    if cls.HAS_ROWS and not cls.row_cards({}, cls.keyword) and not cls.OPTIONS:
        problems.append("repeated cards declared but row_cards() gives none")
    return problems


