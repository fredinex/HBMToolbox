"""The ``*SET_*`` keywords.

Most sets share a header card (``SID`` + four real attributes ``DA1..DA4`` + a
``SOLVER`` string; node and segment sets add ``ITS``, solid sets have ``SID,
SOLVER, ITS``) and support the ``_TITLE`` option. The body differs:

* ``*SET_NODE`` / ``*SET_PART`` / ``*SET_SHELL`` -- a flat list of entity ids,
  eight per line (I10), stored as a numpy array. ``*SET_xxx`` and
  ``*SET_xxx_LIST`` are the same class.
* ``*SET_xxx_GENERATE`` -- inclusive ``(BEG, END)`` id ranges.
* ``*SET_xxx_ADD`` -- a list of *other* set ids of the same kind.
* ``*SET_xxx_GENERAL`` -- ordered option cards that populate the set indirectly
  (``PART``, ``SET``, ``BOX``, ...), each an editable :class:`SetOption`.
* ``*SET_SEGMENT`` -- one segment per line (four node ids + four attributes).

Only the ``_LIST`` form holds its members outright; the rest are resolved against
the model by :class:`~HBMToolbox.DynaParser.model.graph.ModelGraph` (and through
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.evaluate_set`, which expands any of
them to explicit ids for a membership test).
"""

from __future__ import annotations

import numpy as np

from ..core.card import Card, note_lines, tracing
from ..core.field import Field
from ..core.keyword import Keyword
from ..core.registry import register
from ..core.table import TableBody
from ..io import formats

_HEADER = Card(
    Field("sid", int, 10),
    Field("da1", float, 10),
    Field("da2", float, 10),
    Field("da3", float, 10),
    Field("da4", float, 10),
    Field("solver", str, 10),
)
#: Card 1 of a node set and a segment set: the common header plus ITS, the
#: two-scale coupling type (R16 *SET_NODE, *SET_SEGMENT).
_ITS_HEADER = Card(*_HEADER.fields, Field("its", int, 10))
#: A solid set's card 1 is not the others': SOLVER sits in the second column,
#: where every other set has DA1, and ITS (the two-scale coupling type) in the
#: third (R16 *SET_SOLID). Read with the common header, ``MECH`` or ``EM`` there
#: is a number that does not parse.
_SOLID_HEADER = Card(Field("sid", int, 10), Field("solver", str, 10), Field("its", int, 10))
#: *SET_SOLID_ADD: SID and SOLVER only.
_SOLID_ADD_HEADER = Card(Field("sid", int, 10), Field("solver", str, 10))
_ENTRY_WIDTH = 10
_ENTRIES_PER_LINE = 8


def _format_id_lines(values, width: int) -> list[str]:
    """Render entity ids as ``I<width>`` cards, :data:`_ENTRIES_PER_LINE` per line.

    Every id is formatted once into a single blob which is then sliced at the card
    width, rather than joining a per-value f-string generator per line -- which
    tells on HBM decks carrying thousands of sets. The blob itself comes from one
    interpolation of an n-fold format string, so the per-id formatting runs in C
    rather than as a Python loop (~3x again). An id too wide for its column would
    desynchronise the slicing, so that case falls back to joining the cells line by
    line (the same output the per-line join always produced).

    Examples
    --------
    >>> _format_id_lines([1, 2, 3], 10)
    ['         1         2         3']
    """
    # .tolist() up front: numpy scalars format far more slowly than Python ints,
    # and the fallback below would otherwise pay for the conversion a second time.
    to_list = getattr(values, "tolist", None)
    ids = to_list() if to_list is not None else list(values)
    if not ids:
        return []
    cell = "%" + str(width) + "d"
    blob = (cell * len(ids)) % tuple(ids)
    if len(blob) != len(ids) * width:        # an id overran its column
        cells = [cell % v for v in ids]
        lines = ["".join(cells[i:i + _ENTRIES_PER_LINE])
                 for i in range(0, len(cells), _ENTRIES_PER_LINE)]
    else:
        row = width * _ENTRIES_PER_LINE
        lines = [blob[i:i + row] for i in range(0, len(blob), row)]
    if tracing() is not None:
        note_lines(lines, _id_fields(width))
    return lines


def _id_fields(width: int) -> tuple[Field, ...]:
    """The columns of an id-list card, ``id1`` .. ``id8`` (for the trace of
    :func:`~HBMToolbox.DynaParser.core.card.trace_cards`)."""
    return tuple(Field(f"id{k}", int, width) for k in range(1, _ENTRIES_PER_LINE + 1))


def sorted_ids(values) -> list[int]:
    """*values* (an array or a list of ids) as a list in ascending order,
    duplicates kept.

    Most sets are read sorted already: one pass finds that and skips the sort,
    and an unsorted one is sorted in C (``np.sort``) -- either way a fraction
    of what formatting the ids costs.

    Examples
    --------
    >>> sorted_ids(np.array([5, 2, 9, 2]))
    [2, 2, 5, 9]
    """
    ids = np.asarray(values, dtype=np.int64)
    if ids.size > 1 and (ids[1:] < ids[:-1]).any():
        ids = np.sort(ids, kind="stable")
    return ids.tolist()


class _SetBase(Keyword):
    """Shared header parsing for all sets."""

    aliases: list[str] = []
    HAS_TITLE_OPTION = True
    #: Card 1 (the one after the title). Every set but the solid ones.
    HEADER = _HEADER

    def __init__(self, name: str, header: dict[str, object], title: str | None = None) -> None:
        super().__init__(name)
        self.header = dict(header)
        self.title = title

    @property
    def sid(self) -> object:
        """The set id."""
        return self.header["sid"]

    @classmethod
    def _split_block(cls, name: str, body_lines: list[str], has_title: bool):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        title = None
        if has_title and name.upper().endswith("_TITLE"):
            title = data[index].rstrip() if index < len(data) else ""
            index += 1
        header = cls.HEADER.parse(data[index] if index < len(data) else "")
        return title, header, data[index + 1:]

    def _write_head(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.HEADER.format(self.header))
        return lines


class _SetListBase(_SetBase):
    """A set whose body is a flat list of entity ids."""

    #: header card then a flat id list read up to the next keyword -- a blank line
    #: in the list truncates it (see Keyword.LIST_TRUNCATES_ON_BLANK).
    LIST_TRUNCATES_ON_BLANK = True
    #: A set is a set: its order and any repeated id mean nothing (the writer
    #: sorts them anyway).
    compare_collections = {"ids": "set"}

    def __init__(self, name, header, ids: np.ndarray, title=None) -> None:
        super().__init__(name, header, title)
        self.ids = ids

    @property
    def collect(self) -> bool:
        """True for the ``_COLLECT`` option: blocks with the same SID add up to
        one set (``deck.graph`` unions them) instead of being duplicates."""
        return "_COLLECT" in self.name.upper()

    @property
    def compare_pool(self) -> str | None:
        """The ``_COLLECT`` blocks of one SID are one set (see :attr:`collect`)."""
        return "ids" if self.collect else None

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> _SetListBase:
        title, header, rest = cls._split_block(name, body_lines, cls.HAS_TITLE_OPTION)
        width = formats.eff_width(_ENTRY_WIDTH)
        ids: list[int] = []
        for line in rest:
            for raw in formats.split_card(line, width, _ENTRIES_PER_LINE):
                token = raw.strip()
                if token:
                    ids.append(int(token))
        return cls(name, header, np.array(ids, dtype=np.int64), title)

    def write(self) -> list[str]:
        """The set with its ids in ascending order -- whatever order they were
        read or added in (:attr:`ids` itself is left as it is)."""
        lines = self._write_head()
        lines.extend(_format_id_lines(sorted_ids(self.ids), formats.eff_width(_ENTRY_WIDTH)))
        return lines


class _SetGenerateBase(_SetBase):
    """A ``*SET_*_GENERATE`` set: header card + inclusive id-range pairs.

    Each range card holds up to four ``(BEG, END)`` pairs (eight I10 fields); the
    pairs (``self.ranges``) each add every id from ``BEG`` to ``END`` inclusive.
    """

    #: Compared as the ids the ranges cover, however they are cut up.
    compare_collections = {"ranges": "ranges"}

    def __init__(self, name, header, ranges, title=None) -> None:
        super().__init__(name, header, title)
        self.ranges = list(ranges)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, header, rest = cls._split_block(name, body_lines, cls.HAS_TITLE_OPTION)
        width = formats.eff_width(_ENTRY_WIDTH)
        flat: list[int] = []
        for line in rest:
            for raw in formats.split_card(line, width, _ENTRIES_PER_LINE):
                token = raw.strip()
                if token:
                    flat.append(int(token))
        ranges = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]
        if len(flat) % 2:  # a stray BEG with no END -> a single-id range
            ranges.append((flat[-1], flat[-1]))
        return cls(name, header, ranges, title)

    def write(self) -> list[str]:
        lines = self._write_head()
        flat = [int(v) for pair in self.ranges for v in pair]
        lines.extend(_format_id_lines(flat, formats.eff_width(_ENTRY_WIDTH)))
        return lines


#: Most option-card operands per card: the A10 option leaves seven I10 fields.
_MAX_OPERANDS = _ENTRIES_PER_LINE - 1


def _format_option_cards(option: str, ids, width: int | None = None) -> list[str]:
    """Render an option entry as one or more ``OPTION E1..E7`` cards.

    The option keyword is left-justified in the A10 field; the operands follow
    as I10 fields, split across cards at seven operands each (the LS-DYNA limit).
    An operand-less option (e.g. ``ALL``) is a single bare card.
    """
    if width is None:
        width = formats.eff_width(_ENTRY_WIDTH)
    opt = f"{option.strip().upper():<{width}}"
    ids = [int(i) for i in ids]
    if not ids:
        return [opt.rstrip()]
    cards = []
    for start in range(0, len(ids), _MAX_OPERANDS):
        chunk = ids[start:start + _MAX_OPERANDS]
        cards.append(opt + "".join(f"{v:>{width}d}" for v in chunk))
    return cards


class SetOption:
    """One option card of a ``*SET_*_GENERAL``: an option keyword and its operands.

    ``PART 3 5`` is ``SetOption("PART", [3, 5])``. Both halves are editable --
    assign to :attr:`option`, mutate or replace :attr:`ids` -- and the change is
    what the keyword writes out:

    >>> entry = SetOption("part", [3, 5])
    >>> entry.option                       # normalised on assignment
    'PART'
    >>> entry.ids.append(7)
    >>> entry.write(10)
    ['PART               3         5         7']

    It also reads as the ``(option, operands)`` pair it used to be -- it unpacks,
    indexes and compares equal to one -- so ``for option, operands in kw.options``
    and ``kw.options == [("PART", [3, 5])]`` still hold.

    Verbatim until touched
    ----------------------
    A parsed entry remembers the card text it came from and re-emits it unchanged,
    so a deck that writes its options in some other column style (right-justified,
    free format) round-trips byte for byte. The remembered text is used only while
    the entry still *says* what was parsed: change the option or the ids -- in
    place or by assignment -- and the card is rendered afresh in the canonical
    layout. That is the whole reason the comparison is against a snapshot of the
    values rather than a dirty flag, which ``entry.ids.append(7)`` would not trip.
    """

    #: An entry whose card could not be read as ``OPTION E1..E7`` (see
    #: :meth:`verbatim`) carries this as its option and is passed through on write.
    UNPARSED = ""

    def __init__(self, option: str, ids=(), source: list[str] | None = None) -> None:
        self.option = option
        #: The operand entity ids, editable in place.
        self.ids: list[int] = [int(i) for i in ids]
        self._source = list(source) if source is not None else None
        self._parsed = self._state() if self._source is not None else None

    @classmethod
    def verbatim(cls, line: str) -> SetOption:
        """An entry for a card that does not parse: carried through untouched.

        A card whose option column is blank, or whose operands are not integers
        (a ``&parameter`` reference, say), is kept as written rather than dropped
        -- the set is still exported exactly as it was read. It names no option,
        so it is left out of :attr:`~_SetGeneralBase.options` and no resolver or
        id remap acts on it.
        """
        return cls(cls.UNPARSED, (), source=[line])

    @property
    def option(self) -> str:
        """The option keyword (``PART`` / ``NODE`` / ``DNODE`` / ...), uppercased."""
        return self._option

    @option.setter
    def option(self, value: str) -> None:
        self._option = str(value).strip().upper()

    @property
    def removes(self) -> bool:
        """Whether this is a ``D``-prefixed *removal* (``DPART``, ``DNODE``, ...)."""
        return self._option.startswith("D") and len(self._option) > 1

    @property
    def base_option(self) -> str:
        """The option without its ``D`` removal prefix (``DPART`` -> ``PART``)."""
        return self._option[1:] if self.removes else self._option

    def _state(self):
        return (self._option, tuple(self.ids))

    def write(self, width: int) -> list[str]:
        """The card line(s) for this entry: as parsed if untouched, else rendered."""
        if self._source is not None and self._state() == self._parsed:
            return list(self._source)
        if not self._option:                      # nothing left to render it from
            return list(self._source or ())
        return _format_option_cards(self._option, self.ids, width)

    # -- reads as the (option, operands) pair it replaced ------------------
    def __iter__(self):
        return iter((self._option, self.ids))

    def __getitem__(self, index):
        return (self._option, self.ids)[index]

    def __len__(self) -> int:
        return 2

    def __eq__(self, other) -> bool:
        if isinstance(other, SetOption):
            return self._state() == other._state()
        if isinstance(other, tuple) and len(other) == 2:
            return (self._option, self.ids) == (other[0], list(other[1]))
        return NotImplemented

    __hash__ = None      # mutable, and equal to a plain tuple: not hashable

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"SetOption({self._option!r}, {self.ids!r})"


class _SetGeneralBase(_SetBase):
    """A ``*SET_*_GENERAL`` set: header card + ordered option cards.

    The set is *populated in order* by option entries -- ``OPTION E1..E7``, an
    A10 option keyword (``PART`` / ``NODE`` / ``ALL`` / ``DNODE`` / ...) followed
    by up to seven I10 entity ids -- so order matters (``PART`` then ``DNODE``
    adds the parts' content, then deletes nodes).

    :attr:`entries` is that list of :class:`SetOption` objects, and it is the set:
    append, insert, delete and reorder it, and edit an entry's option or operands
    in place. :attr:`options` (and its alias :attr:`items`) is the same list --
    the pair-like reading of it that older code expects -- and :meth:`add_item`
    appends one entry, chainably::

        kw.add_item("PART", [3, 5]).add_item("DNODE", [7])
        kw.entries[0].ids.remove(5)          # part 5 no longer contributes
        del kw.entries[1]                    # and nothing is deleted from it

    :attr:`cards` renders the entries as card text (and, assigned, parses text
    back into entries). An entry parsed from a deck re-emits its original card
    text until it is changed, so an untouched set round-trips verbatim.

    The graph resolves the entries to explicit ids -- ``graph.node_sets[sid].ids``
    and the element-set indices, or :meth:`~HBMToolbox.DynaParser.model.deck.Deck.evaluate_set`
    for a membership test.
    """

    #: Which entity kind each option's operands name, in the vocabulary of
    #: :mod:`~HBMToolbox.DynaParser.model.ids`. Declared per subclass; the
    #: ``D``-prefixed removals share their base option's kind, and an option that
    #: is absent names something not modelled as an id (``ALL`` names nothing at
    #: all; ``SALECPT``'s operands are mesh indices, not ids).
    OPTION_KINDS: dict[str, str] = {}
    #: ``PART`` then ``DNODE`` is not ``DNODE`` then ``PART``: the entries are a
    #: sequence.
    compare_collections = {"entries": "sequence"}

    def __init__(self, name, header, cards: list[str] | None = None, title=None) -> None:
        super().__init__(name, header, title)
        #: The ordered option entries (:class:`SetOption`), editable in place.
        self.entries: list[SetOption] = []
        if cards:
            self.cards = cards

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, header, rest = cls._split_block(name, body_lines, cls.HAS_TITLE_OPTION)
        return cls(name, header, rest, title)

    @classmethod
    def _parse_option_card(cls, line: str) -> SetOption:
        """Parse one option card into a :class:`SetOption`.

        A card that does not read as ``OPTION E1..E7`` -- a blank option column,
        or an operand that is not an integer -- becomes a
        :meth:`~SetOption.verbatim` entry instead of raising: the set still
        exports what it was given, and the unreadable card is simply not one the
        resolvers or an id remap will act on.
        """
        if formats.is_free_format(line):
            tokens = formats.split_free(line)
        else:
            width = formats.eff_width(_ENTRY_WIDTH)
            tokens = [t.strip() for t in formats.split_fixed(line, width, _ENTRIES_PER_LINE)]
        if not tokens or not tokens[0].strip():
            return SetOption.verbatim(line)
        operands: list[int] = []
        try:
            for tok in tokens[1:]:
                tok = tok.strip()
                if tok:
                    operands.append(int(tok))
        except ValueError:
            return SetOption.verbatim(line)
        return SetOption(tokens[0], operands, source=[line])

    @property
    def cards(self) -> list[str]:
        """The option cards as text -- as read where untouched, rendered where edited."""
        width = formats.eff_width(_ENTRY_WIDTH)
        return [line for entry in self.entries for line in entry.write(width)]

    @cards.setter
    def cards(self, lines) -> None:
        self.entries = [self._parse_option_card(line) for line in lines]

    @property
    def options(self) -> list[SetOption]:
        """The option entries, ``(OPTION, [operands])``-like and editable.

        The entries themselves (:attr:`entries`), minus any card that did not
        parse -- so editing one through this list edits the set. Appending to it
        does *not*: it is a filtered view, and a new entry belongs on
        :attr:`entries` or goes through :meth:`add_item`.
        """
        return [entry for entry in self.entries if entry.option]

    #: Alias for :attr:`options` -- the ordered option entries that populate the set.
    items = options

    def add_item(self, option: str, ids=()) -> _SetGeneralBase:
        """Append an option entry (e.g. ``add_item("PART", [3, 5])``); returns self."""
        self.entries.append(SetOption(option, ids))
        self._members_changed()
        return self

    def _members_changed(self) -> None:
        """Tell the decks holding this set that what it resolves to changed: their
        resolved sets -- this one and any set built on it -- are dropped."""
        from ..model.deck._common import owning_decks

        for deck in owning_decks([self]):
            deck._keyword_changed(self)

    def remove_item(self, option: str) -> int:
        """Drop every entry naming ``option``; returns how many were removed.

        Matched on the option alone, exclusively: ``remove_item("PART")`` leaves a
        ``DPART`` entry in place, because removing the removal would *add* members.
        """
        wanted = str(option).strip().upper()
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.option != wanted]
        removed = before - len(self.entries)
        if removed:
            self._members_changed()
        return removed

    def write(self) -> list[str]:
        return [*self._write_head(), *self.cards]


@register
class SetNodeKeyword(_SetListBase):
    """``*SET_NODE_LIST`` / ``*SET_NODE`` -- a node set.

    Made under ``*SET_NODE_LIST``: LS-DYNA asks the ``_LIST`` of node, shell
    and part sets (a solid set may go without). A set read as ``*SET_NODE``
    is written back as read."""

    keyword = "*SET_NODE_LIST"
    aliases = ["*SET_NODE", "*SET_NODE_COLLECT", "*SET_NODE_LIST_COLLECT"]
    HEADER = _ITS_HEADER

    def has_node(self, nid: int) -> bool:
        """True if node ``nid`` is listed in the set."""
        return int(nid) in self.ids


@register
class SetNodeGenerateKeyword(_SetGenerateBase):
    """``*SET_NODE_LIST_GENERATE`` -- a node set from inclusive node-id ranges."""

    keyword = "*SET_NODE_LIST_GENERATE"
    aliases = ["*SET_NODE_GENERATE"]
    HEADER = _ITS_HEADER


@register
class SetNodeAddKeyword(_SetListBase):
    """``*SET_NODE_ADD`` -- a node set built by combining other node-set ids."""

    keyword = "*SET_NODE_ADD"


@register
class SetNodeGeneralKeyword(_SetGeneralBase):
    """``*SET_NODE_GENERAL`` -- option-based node set.

    The nodes are named indirectly as often as directly: ``PART`` contributes the
    nodes of a part's elements, ``SET_SHELL`` / ``SET_SOLID`` those of an element
    set, ``SET_NODE`` the members of another node set, and ``BOX`` / ``VOL`` /
    ``BRANCH`` / ``SALECPT`` / ``SALEFAC`` select by geometry or mesh structure.
    Every one of them has a ``D``-prefixed form that removes instead.
    """

    keyword = "*SET_NODE_GENERAL"
    HEADER = _ITS_HEADER
    OPTION_KINDS = {"NODE": "node", "PART": "part", "BOX": "box",
                    "SET_NODE": "node_set", "SET_SHELL": "shell_set",
                    "SET_SOLID": "solid_set", "SET_BEAM": "beam_set",
                    "SET_DISCRETE": "discrete_set"}


@register
class SetPartKeyword(_SetListBase):
    """``*SET_PART_LIST`` -- a part set (list of part ids).

    ``_LIST`` is the minimal form; bare ``*SET_PART`` is accepted as a lenient
    alias. See :class:`SetPartGeneralKeyword` and :class:`SetPartAddKeyword` for
    the other forms.
    """

    keyword = "*SET_PART_LIST"
    aliases = ["*SET_PART", "*SET_PART_COLLECT", "*SET_PART_LIST_COLLECT"]

    def has_part(self, pid: int) -> bool:
        """True if part ``pid`` is listed in the set."""
        return int(pid) in self.ids


@register
class SetPartAddKeyword(_SetListBase):
    """``*SET_PART_ADD`` -- a part set built by combining other part-set ids."""

    keyword = "*SET_PART_ADD"


@register
class SetPartGeneralKeyword(_SetGeneralBase):
    """``*SET_PART_GENERAL`` -- option-based part set (``ALL`` / ``PART`` / ``SET``).

    ``SET`` names other *part sets* whose members are included; ``DPART`` /
    ``DSET`` remove. Order decides the answer -- ``SET 1`` then ``DSET 2`` is not
    the same set as ``DSET 2`` then ``SET 1``.
    """

    keyword = "*SET_PART_GENERAL"
    OPTION_KINDS = {"PART": "part", "SET": "part_set"}


@register
class SetPartTreeKeyword(_SetBase):
    """``*SET_PART_TREE`` -- a branch of the model's part tree.

    A branch is a part set built from parts and other branches: card 1 is the
    branch id (BRID), card 2 a mandatory heading, and the rest are signed
    components, eight per line -- ``COMPi > 0`` a sub-branch, ``< 0`` a part.
    :attr:`components` keeps them in their signed, written order; :attr:`parts`
    and :attr:`branches` read them apart. A contact names a branch with
    ``SURFATYP`` / ``SURFBTYP`` 7, and
    :meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.branch_parts` expands
    it to the parts below it.
    """

    keyword = "*SET_PART_TREE"
    HAS_TITLE_OPTION = False
    HEADER = Card(Field("brid", int, 10))
    LIST_TRUNCATES_ON_BLANK = True
    #: A branch is a set of signed components (parts and sub-branches).
    compare_collections = {"components": "set"}

    def __init__(self, name, header, heading: str, components, title=None) -> None:
        super().__init__(name, header, title)
        self.heading = heading
        self.components = np.asarray(components, dtype=np.int64)

    @property
    def sid(self) -> object:
        """The branch id (BRID) -- a branch is a part set, and read as one."""
        return self.header["brid"]

    @property
    def parts(self) -> np.ndarray:
        """The part ids listed directly in this branch."""
        return -self.components[self.components < 0]

    @property
    def branches(self) -> np.ndarray:
        """The sub-branch ids listed in this branch."""
        return self.components[self.components > 0]

    @classmethod
    def required_blank_lines(cls, name: str, body_lines: list[str]) -> set[int]:
        """The HEADING card, which may be blank: a blank there is a card, not the
        end of the component list (:func:`~HBMToolbox.DynaParser.lint.find_stray_empty_lines`)."""
        cards = [k for k, ln in enumerate(body_lines) if not ln.lstrip().startswith("$")]
        while cards and not body_lines[cards[0]].strip():
            cards.pop(0)
        return {cards[1]} if len(cards) > 1 else set()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        # Not _split_block: it drops blank lines, and a blank HEADING is a card --
        # dropping it would read the first component card as the heading.
        data = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        while data and not data[0].strip():
            data.pop(0)
        header = cls.HEADER.parse(data[0] if data else "")
        heading = data[1].rstrip() if len(data) > 1 else ""
        width = formats.eff_width(_ENTRY_WIDTH)
        components: list[int] = []
        for line in data[2:]:
            for raw in formats.split_card(line, width, _ENTRIES_PER_LINE):
                token = raw.strip()
                if token:
                    components.append(int(token))
        return cls(name, header, heading, components)

    def write(self) -> list[str]:
        lines = self._write_head()
        lines.append(self.heading)
        lines.extend(_format_id_lines(self.components, formats.eff_width(_ENTRY_WIDTH)))
        return lines


@register
class SetShellKeyword(_SetListBase):
    """``*SET_SHELL_LIST`` -- a shell-element set (bare ``*SET_SHELL`` aliased)."""

    keyword = "*SET_SHELL_LIST"
    aliases = ["*SET_SHELL", "*SET_SHELL_COLLECT", "*SET_SHELL_LIST_COLLECT"]


@register
class SetBeamKeyword(_SetListBase):
    """``*SET_BEAM`` -- a beam-element set (``*SET_BEAM_LIST`` accepted)."""

    keyword = "*SET_BEAM"
    aliases = ["*SET_BEAM_LIST", "*SET_BEAM_COLLECT", "*SET_BEAM_LIST_COLLECT"]


@register
class SetShellAddKeyword(_SetListBase):
    """``*SET_SHELL_ADD`` -- a shell set built from other shell-set ids."""

    keyword = "*SET_SHELL_ADD"


@register
class SetShellGeneralKeyword(_SetGeneralBase):
    """``*SET_SHELL_GENERAL`` -- option-based shell set (``ELEM`` / ``PART`` / ``SET``)."""

    keyword = "*SET_SHELL_GENERAL"
    OPTION_KINDS = {"ELEM": "element", "PART": "part", "SET": "shell_set",
                    "BOX": "box"}


@register
class SetSolidKeyword(_SetListBase):
    """``*SET_SOLID`` / ``*SET_SOLID_LIST`` -- a solid-element set."""

    keyword = "*SET_SOLID_LIST"
    aliases = ["*SET_SOLID", "*SET_SOLID_COLLECT", "*SET_SOLID_LIST_COLLECT"]
    HEADER = _SOLID_HEADER


@register
class SetSolidAddKeyword(_SetListBase):
    """``*SET_SOLID_ADD`` -- a solid set built from other solid-set ids."""

    keyword = "*SET_SOLID_ADD"
    HEADER = _SOLID_ADD_HEADER


@register
class SetSolidGeneralKeyword(_SetGeneralBase):
    """``*SET_SOLID_GENERAL`` -- option-based solid set (``ELEM`` / ``PART`` / ``SET``)."""

    keyword = "*SET_SOLID_GENERAL"
    HEADER = _SOLID_HEADER
    OPTION_KINDS = {"ELEM": "element", "PART": "part", "SET": "solid_set",
                    "BOX": "box"}


@register
class SetSegmentKeyword(_SetBase):
    """``*SET_SEGMENT`` -- a set of segments (four node ids + four attributes)."""
    #: A set of segments; a segment is its ordered node tuple (the orientation counts), so
    #: the rows are keyed by (n1, n2, n3, n4) and their attributes compared.
    compare_collections = {"segments": "keyed:n1,n2,n3,n4"}

    @property
    def id_value(self):
        """The set's id: the pool a segment row is compared in."""
        return self.header.get("sid")

    keyword = "*SET_SEGMENT"
    HEADER = _ITS_HEADER
    FIELDS = [
        Field("n1", int, 10),
        Field("n2", int, 10),
        Field("n3", int, 10),
        Field("n4", int, 10),
        Field("a1", float, 10),
        Field("a2", float, 10),
        Field("a3", float, 10),
        Field("a4", float, 10),
    ]

    def __init__(self, name, header, segments: TableBody, title=None) -> None:
        super().__init__(name, header, title)
        self.segments = segments

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> SetSegmentKeyword:
        title, header, rest = cls._split_block(name, body_lines, cls.HAS_TITLE_OPTION)
        return cls(name, header, TableBody.parse(cls.FIELDS, rest), title)

    def write(self) -> list[str]:
        # Drop the trailing all-zero attribute columns for compact output.
        fields = self.FIELDS
        end = len(fields)
        while end > 4:
            col = self.segments.column(fields[end - 1].name)
            if np.issubdtype(col.dtype, np.number) and not col.any():
                end -= 1
            else:
                break
        return [*self._write_head(), *self.segments.write(fields[:end])]
