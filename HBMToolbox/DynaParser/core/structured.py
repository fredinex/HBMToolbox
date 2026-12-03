"""Bases for keywords defined by cards rather than by a bulk table.

:class:`CardKeyword` is the fixed-layout case; :class:`LayoutKeyword` the one
where the *number* of cards is a value on the first card rather than a property
of the keyword.

A subclass declares an ordered list of :class:`~HBMToolbox.DynaParser.core.card.Card` objects
(``CARDS``). Parsing reads one data line per card into a merged ``{field: value}``
mapping; writing renders them back. Two title conventions are supported:

* ``HAS_HEADING`` -- a mandatory heading line precedes the cards (e.g. ``*PART``).
* ``HAS_TITLE_OPTION`` -- the ``_TITLE`` option adds a leading title line; the
  registry resolves ``*NAME_TITLE`` to the base class (see registry.resolve).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .card import Card
from .keyword import FieldAccess, Keyword

#: A column written as a plain (optionally signed) whole number.
_INTEGRAL = re.compile(r"^[+-]?\d+$")


def _is_reference(token: str) -> bool:
    """True if a stripped column holds a ``*PARAMETER`` reference (``&name``)."""
    core = token[1:] if token[:1] in "+-" else token
    return core.startswith("&")


def _written_as_a_real(token: str, value: object) -> bool:
    """True if an *int* field's column text carries a decimal point or exponent.

    A zero is not evidence either way: some preprocessors write an integer flag
    as ``0.0``, so :func:`LayoutKeyword._card1_doubts` only calls this once the
    field's own value is known to be nonzero. A parameter reference (``&name``)
    is not a shape signal either.
    """
    token = token.strip()
    if not token or value == 0 or _is_reference(token):
        return False
    return not _INTEGRAL.match(token)


def _reals_written_whole(card: Card, line: str) -> bool:
    """True if a *data* card's ``float`` columns are all written as whole numbers.

    The mirror of :func:`_written_as_a_real`: a genuine data card is real-valued
    and usually shows a decimal point somewhere, so one that shows none -- and
    carries at least one nonzero column -- may be the next definition's card 1,
    taken as data because the count above it asked for one line too many. A
    ``.`` anywhere on the line is decisive and skips the per-column walk, since
    a genuine decimal already rules that reading out.

    On its own this is only half a signal: whole-numbered data cards are legal
    (an integration point at ``s = -1`` of weight ``1``). See
    :meth:`LayoutKeyword._looks_like_a_stolen_card1` for the other half.
    """
    if "." in line:
        return False
    seen_nonzero = False
    for token, field in zip(card.raw_columns(line), card.fields, strict=True):
        if field.ftype is not float:
            continue
        token = token.strip()
        if not token or _is_reference(token):
            continue
        if not _INTEGRAL.match(token):
            return False
        if float(token) != 0:
            seen_nonzero = True
    return seen_nonzero


@dataclass(frozen=True)
class Bound:
    """A card-1 field's documented range -- one more plausibility signal.

    Not a validation rule: a field outside its bound is reported, not refused,
    same as everything else :class:`LayoutKeyword` checks here. State only what
    a manual or the code already says; a subclass's ``CARD1_LIMITS`` says, for
    the fields left out, why a bound would be a guess.
    """

    lo: int | None = None
    hi: int | None = None
    choices: frozenset[int] | None = None
    multiple_of: int | None = None

    def holds(self, value: object) -> bool:
        if not isinstance(value, int):
            return True             # blank, or a parameter ref -- no evidence
        if self.choices is not None:
            return value in self.choices
        if self.multiple_of is not None and value % self.multiple_of:
            return False
        if self.lo is not None and value < self.lo:
            return False
        return self.hi is None or value <= self.hi


@dataclass(frozen=True)
class SuspectCard:
    """One line inside a :class:`LayoutKeyword` block that does not look right.

    Recorded, not refused: the signal is a heuristic (see
    :meth:`LayoutKeyword._looks_like_a_stolen_card1` and :class:`Bound`), so it
    belongs behind a check that reports rather than in the reader that raises --
    a check consults :attr:`LayoutKeyword.suspect_cards`.

    ``ordinal`` counts the cards *after* card 1, from 1, with ``0`` naming card 1
    itself; so the line's position within its definition, as a reader counting
    lines in the file would give it, is ``ordinal + 1``.
    """

    ordinal: int
    raw: str
    why: str


class CardKeyword(FieldAccess, Keyword):
    """Keyword defined by a fixed sequence of cards.

    Several definitions may appear under one keyword block (e.g. multiple sections
    under one ``*SECTION_SHELL``); :meth:`read_block` splits them into one object
    each, and the writer groups consecutive same-name objects back under a single
    keyword line (``GROUPABLE``).
    """

    CARDS: list[Card] = []
    HAS_TITLE_OPTION: bool = False
    HAS_HEADING: bool = False
    GROUPABLE = True

    def __init__(self, name: str, values: dict[str, object], title: str | None = None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.title = title

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        """Cards for a given keyword name.

        Defaults to ``cls.CARDS``; override to add option-dependent cards whose
        count is fixed by the keyword *name* (e.g. ``*SENSOR_DEFINE_FORCE_UPDATE``
        appends a card). Options whose card count depends on field *values* need a
        custom ``from_block``/``read_block`` instead (see ``*SECTION_SHELL``).
        """
        return cls.CARDS

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> CardKeyword:
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        title: str | None = None
        if cls.HAS_HEADING or (cls.HAS_TITLE_OPTION and name.upper().endswith("_TITLE")):
            title = data[index].rstrip() if index < len(data) else ""
            index += 1
        values: dict[str, object] = {}
        for card in cls._cards_for(name):
            line = data[index] if index < len(data) else ""
            values.update(card.parse(line))     # Card.parse cuts a "$" comment
            index += 1
        return cls(name, values, title)

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """Split a block into one keyword object per definition."""
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        wants_title = cls.HAS_HEADING or (cls.HAS_TITLE_OPTION and name.upper().endswith("_TITLE"))
        per = (1 if wants_title else 0) + len(cls._cards_for(name))
        if per <= 0 or not data:
            return [cls.from_block(keyword_line, name, data)]
        return [cls.from_block(keyword_line, name, data[i:i + per])
                for i in range(0, len(data), per)]

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def __setitem__(self, key: str, value: object) -> None:
        self.values[key] = value

    def get(self, key: str, default: object = None) -> object:
        return self.values.get(key, default)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        for card in self._cards_for(self.name):
            lines.append(card.format(self.values))
        return lines


class LayoutKeyword(FieldAccess, Keyword):
    """Keyword whose card list is derived per instance, not declared.

    Some keywords state how many cards they have: an ``*INITIAL_STRESS_SOLID``
    element carries one stress card per integration point, an
    ``*INTEGRATION_SHELL`` rule one card per point unless the points are equally
    spaced. :class:`CardKeyword` cannot express that -- its ``CARDS`` are fixed
    at class level -- so a subclass here parses :data:`CARD1` first and then asks
    :meth:`layout` what that card calls for.

    That is not a convenience. Several definitions commonly share one keyword
    block, and the derived layout is the only thing that says where one ends and
    the next begins: a count read wrong does not raise, it reads the next
    definition's first card as this one's last.

    A subclass states :data:`CARD1` and implements :meth:`layout`, returning
    ``(kind, card)`` pairs -- the *kind* being a label (``"stress"``, ``"point"``)
    that :meth:`rows` selects on, so a caller reaches the cards it wants without
    counting them.
    """

    GROUPABLE = True
    #: Cards run to the next keyword, so a stray blank line truncates them.
    LIST_TRUNCATES_ON_BLANK = True
    CARD1: Card = Card()
    #: Documented range per ``CARD1`` field name, for the fields it is honest to
    #: bound. See the subclass declarations for what was left out and why.
    CARD1_LIMITS: dict[str, Bound] = {}
    #: The fields deliberately left out of ``CARD1_LIMITS``, and why -- a *true*
    #: count (history variables, thermal points) or a reference (a user rule id,
    #: an AMMG group) rather than a bounded quantity. Declared rather than just
    #: absent so a check can say it did not look, instead of reading silence as
    #: "checked and fine": see ``Tools.cardcount``.
    CARD1_UNBOUNDED: dict[str, str] = {}
    #: What :meth:`read_block` doubted about this definition, if anything -- a
    #: class-level ``()`` so a clean instance (the overwhelming majority) adds
    #: nothing to its own ``__dict__``.
    suspect_cards: tuple[SuspectCard, ...] = ()
    #: The 1-based source line of the *block* this definition came from, stamped
    #: by the reader only when :attr:`suspect_cards` is non-empty (``read_block``
    #: works off a filtered, comment-stripped line list, so it has no file offset
    #: of its own to give a clean instance for free).
    suspect_line: int | None = None

    def __init__(self, name: str, values: dict, cards=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        #: One mapping per card after card 1, in file order. See :meth:`rows`.
        self.cards: list[dict] = [dict(card) for card in cards or ()]

    def layout(self) -> list[tuple[str, Card]]:
        """``(kind, card)`` for every card after card 1, in order."""
        raise NotImplementedError

    def rows(self, kind: str) -> list[dict]:
        """The cards of one kind, in order (``[]`` if this instance has none)."""
        return [row for (label, _card), row
                in zip(self.layout(), self.cards, strict=False) if label == kind]

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        from .table import as_lines

        data = [ln for ln in as_lines(body_lines)
                if ln.strip() and not ln.lstrip().startswith("$")]
        out: list[LayoutKeyword] = []
        # The earliest doubt raised anywhere in this block, kept because a count
        # that lies mid-block does not raise where it lies -- it surfaces later,
        # as a phantom definition running out of cards (see the raise below). The
        # first doubt is the closest thing to naming the actual cause.
        earliest: tuple[LayoutKeyword, SuspectCard] | None = None
        index = 0
        while index < len(data):
            card1_line = data[index]
            # Walk card 1's columns once: the typed values *and* the raw text are
            # both wanted, the second to ask whether this reads like a card 1.
            raw1 = cls.CARD1.raw_columns(card1_line)
            keyword = cls(name, cls.CARD1.parse_columns(raw1))
            doubts = cls._card1_doubts(keyword.values, raw1, card1_line)
            if doubts and earliest is None:
                # Registered before the card loop below, not after it: when the
                # *first* definition in a block is the bad one, the loop raises
                # before it would ever have been recorded, and the raise then
                # names no cause at all.
                earliest = (keyword, doubts[0])
            index += 1
            wanted = keyword.layout()
            for ordinal, (_kind, card) in enumerate(wanted, start=1):
                if index >= len(data):
                    # Card 1 asked for cards that are not there. Reading what is
                    # there would write back fewer cards than card 1 announces,
                    # and the next read would then take the following keyword's
                    # first card as this one's last -- a deck that comes back
                    # meaning something else, with nothing said. See the note on
                    # what this cannot catch.
                    cause = ""
                    if earliest is not None:
                        owner, doubt = earliest
                        cause = (
                            " -- the first line that looks wrong is "
                            f"{cls.label(owner)}'s card {doubt.ordinal + 1}, "
                            f'"{doubt.raw.strip()}" ({doubt.why}); a count at or '
                            "before it is probably the one that is wrong")
                    raise ValueError(
                        f"{cls.label(keyword)} asks for {len(wanted)} card(s) "
                        f"after its first and only {len(keyword.cards)} follow; "
                        "the counts on card 1 are what say how many there are"
                        + cause)
                row_line = data[index]
                keyword.cards.append(card.parse(row_line))
                if cls._looks_like_a_stolen_card1(card, row_line):
                    doubts.append(SuspectCard(
                        ordinal, row_line, "written like a card 1, not data"))
                    if earliest is None:
                        earliest = (keyword, doubts[-1])
                index += 1
            if doubts:
                keyword.suspect_cards = tuple(doubts)
            out.append(keyword)
        return out or [cls(name, cls.CARD1.parse(""))]

    @classmethod
    def _card1_doubts(cls, values: dict, raw: list[str], line: str) -> list[SuspectCard]:
        """Card 1 doesn't look like a card 1 -- an int field written as a real,
        or a value outside a documented :class:`Bound`. Heuristic, like
        :meth:`_looks_like_a_stolen_card1`: reported via :attr:`suspect_cards`,
        never refused here.
        """
        doubts: list[SuspectCard] = []
        has_decimal_marker = "." in line or "e" in line.lower()
        for token, field in zip(raw, cls.CARD1.fields, strict=True):
            if field.ftype is not int:
                continue
            value = values.get(field.name)
            if has_decimal_marker and _written_as_a_real(token, value):
                doubts.append(SuspectCard(
                    0, line, f"{field.name.upper()} is written as a real, "
                    "not a whole number"))
                break                            # one field is enough to doubt it
            bound = cls.CARD1_LIMITS.get(field.name)
            if bound is not None and not bound.holds(value):
                doubts.append(SuspectCard(
                    0, line, f"{field.name.upper()}={value} is outside its "
                    "documented range"))
        return doubts

    @classmethod
    def _looks_like_a_stolen_card1(cls, card: Card, line: str) -> bool:
        """True if this *data* card reads like the next definition's card 1.

        Two conditions, and the second is what keeps a legitimately whole-numbered
        data card from being doubted -- an ``*INTEGRATION_SHELL`` point at
        ``s = -1`` of weight ``1`` is written without a decimal anywhere and is
        perfectly ordinary. Every real column must be written whole
        (:func:`_reals_written_whole`) *and* the line must pass as a card 1 of
        this keyword. A line that could not be a card 1 is just data that happens
        to carry no decimals.
        """
        if not _reals_written_whole(card, line):
            return False
        raw = cls.CARD1.raw_columns(line)
        return not cls._card1_doubts(cls.CARD1.parse_columns(raw), raw, line)

    @classmethod
    def label(cls, keyword: LayoutKeyword) -> str:
        """How to name one definition in an error -- by its own id, if it has one.

        Public because a plausibility check outside this module names the same
        definitions the same way (see ``Tools.cardcount``).
        """
        fields = cls.CARD1.fields
        if not fields:
            return "this definition"
        first = fields[0].name
        return f"{first.upper()} {keyword.values.get(first)}"

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls.read_block(keyword_line, name, body_lines)[0]

    def write(self) -> list[str]:
        lines = [self.name, self.CARD1.format(self.values)]
        lines.extend(card.format(row) for (_kind, card), row
                     in zip(self.layout(), self.cards, strict=False))
        return lines
