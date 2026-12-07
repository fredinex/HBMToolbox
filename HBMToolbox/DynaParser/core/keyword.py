"""Base class for all keyword objects.

Every keyword (whether a fully-modelled class or the round-trip
:class:`~HBMToolbox.DynaParser.core.generic.GenericKeyword` fallback) exposes the same minimal
protocol: it knows its ``name``, it can be built from a raw block via
``from_block`` and it can serialise itself back to lines via ``write``.
"""

from __future__ import annotations

from collections.abc import Callable


class Keyword:
    """Common interface for keyword objects.

    Attributes
    ----------
    name : str
        The keyword name including the leading ``*`` (e.g. ``"*NODE"``).
    source_include : object or None
        The include file this keyword was read from (set in Phase 2).
    """

    #: Class-level keyword name for registered keyword classes ("" for the base).
    keyword: str = ""

    #: Whether consecutive same-name instances may be written under one keyword
    #: line (i.e. the keyword supports multiple definitions per block).
    GROUPABLE: bool = False

    @property
    def layout_key(self):
        """What the writer compares, with the name, before it puts two groupable
        keywords under one keyword line: the card layout the reader tells a block's
        layout from. A keyword with one layout has none to tell apart; one whose
        blocks differ in card layout (``*ELEMENT_SOLID``) returns it."""
        return None

    #: Whether ``read_block`` accepts the raw block body as ``bytes`` (the Rust
    #: read path hands bulk blocks their bytes directly, skipping the per-line
    #: ``str`` decode). Columnar keywords (``*NODE`` / ``*ELEMENT_*``) set this;
    #: everything else receives a decoded ``list[str]`` as before.
    ACCEPTS_RAW: bool = False

    #: Whether this keyword's body is kept as text the parser does not break
    #: into fields *and* may hold a physical quantity. A verbatim block is
    #: usually inert (``*KEYWORD``, ``*END``, a ``$`` comment), but one that is
    #: verbatim because its layout is not modelled yet can hold a length or a
    #: stress -- so anything walking a deck's numbers, the unit conversion above
    #: all, has to report it as unread rather than pass over it in silence.
    OPAQUE_VALUES: bool = False

    #: Whether this keyword's body is a variable-length *list* of records read up
    #: to the next ``*`` keyword (``*NODE``, ``*ELEMENT_*``, ``*SET_*_LIST``,
    #: ``*DEFINE_CURVE`` points, ...). For such keywords an accidental blank line
    #: mid-list makes LS-DYNA stop reading, silently dropping every record after
    #: it, so :func:`~HBMToolbox.DynaParser.lint.find_stray_empty_lines` flags it.
    #: Fixed-card keywords leave this False -- there a blank card just means "use
    #: the default values", which is legitimate.
    LIST_TRUNCATES_ON_BLANK: bool = False

    #: The input format this keyword was read in when that is not the deck's
    #: own -- from a ``+``, ``-`` or ``%`` after its name, or from an
    #: ``*INCLUDE`` carrying one -- else ``None``. The writer puts it back
    #: (suffix and widths), because some values only fit that format: a
    #: nine-digit node id read from ``*NODE %`` has no I8 field to go into.
    format_mode: str | None = None

    #: Whether the reader met this keyword after its file's ``*END``. LS-DYNA
    #: does not read what follows an ``*END`` (in an include file the parent
    #: goes on after its ``*INCLUDE``), so such a keyword is never model content:
    #: a keyword the writer places after the terminator anyway (LS-PrePost's
    #: ``*GROUP``, the PRIMER tree keywords) is read and flagged, any other one
    #: is kept verbatim (``deck.unsupported``) and written back after the ``*END``.
    after_end: bool = False

    #: Which card fields identify this keyword when two decks are compared
    #: (:func:`~HBMToolbox.DynaParser.compare.compare`). A modelled class gets its
    #: identity from the id registry (:mod:`~HBMToolbox.DynaParser.model.ids`),
    #: which says which scalar field *defines* an id of which kind (the id's
    #: namespace): keywords are paired by ``(kind, id)``, so a ``*MAT_ELASTIC 7``
    #: that became a ``*MAT_RIGID 7`` is one material. ``None`` leaves it to that
    #: (and, for a keyword the registry does not declare, to a heuristic: the first
    #: of a fixed list of id-like field names). A class states it here when the
    #: registry cannot: a field it knows only as a *reference* (``*MAT_ADD_EROSION``'s
    #: MID, a ``*PART_SENSOR``'s PID) or an id nothing refers to (a contact's CID) --
    #: the fields in priority order, paired as ``(keyword name, id)`` -- or ``()``
    #: for "has no id of its own" (it is then paired by content). When it names a
    #: field the registry defines, the registry's namespace is used.
    identity_fields: tuple[str, ...] | None = None

    #: How the comparison treats a *collection* a keyword holds, as
    #: ``{attribute: semantics}``; every attribute not named is compared field by
    #: field at its position. The semantics:
    #:
    #: ``"set"``
    #:     an id array whose order and multiplicity mean nothing (a ``*SET_*_LIST``);
    #:     reported as the ids only one side has.
    #: ``"ranges"``
    #:     inclusive ``(beg, end)`` id ranges (``*SET_*_GENERATE``), compared as the
    #:     id set they cover (merged, so the way they are cut up is not a difference).
    #: ``"sequence"``
    #:     an ordered list (curve points, ``*SET_*_GENERAL`` entries, function
    #:     text): order counts, but an inserted or deleted row is one difference,
    #:     not a difference at every later position.
    #: ``"keyed:<col>[,<col>]"``
    #:     a row table whose rows each carry their own id in the named column(s)
    #:     the rows of all blocks with the same name, id and header values (a
    #:     heading, a header card) are pooled -- how they are split over blocks
    #:     is layout -- and each row is compared as an entity of its own. Blocks
    #:     whose headers differ are pools of their own, paired by position. A set
    #:     of segments is ``keyed:n1,n2,n3,n4``: a segment is its ordered node
    #:     tuple, and the orientation counts.
    #: ``"position"``
    #:     an ordered collection whose index is its meaning, or whose meaning is
    #:     not known: compared entry by entry at its index, as every attribute not
    #:     named here is. Declared so that it is a decision (integration-point
    #:     angles, the cards a keyword keeps as text); a ``"sequence"`` is the
    #:     choice where an inserted row should be one difference.
    #:
    #: Every attribute holding a table, list or array (and a trailing ``extra``
    #: card list) must be named: ``tests/test_compare_identity.py`` fails for a
    #: registered class that holds one and does not say.
    compare_collections: dict[str, str] = {}

    #: For a ``keyed`` table shared by a node variant and its ``_SET`` variant:
    #: ``{key column: name in the set variant}`` (``{"nid": "nsid"}``). The
    #: table has one column, named after the node variant; in a ``_SET`` block
    #: its value is a set id, and a report labelling the row ``nid=<n>`` would
    #: say a node where there is a set.
    compare_set_columns: dict[str, str] = {}

    #: ``{field name: value}`` LS-DYNA documents as the default of a blank field
    #: that the keyword's :class:`~HBMToolbox.DynaParser.core.field.Field` does
    #: not carry (giving it one would change what a blank parses to and how it
    #: is written). The comparison reports a blank against this value as a
    #: *formal* difference, not a real one.
    compare_defaults: dict[str, object] = {}

    #: Field names whose explicit 0 the manual's text states to be the default
    #: ("EQ.0: default", "if zero, the default ..."), as a tuple. The comparison
    #: then reads a 0 in them as the default (*formal* against a blank or the
    #: default) without the ``zero_is_default`` profile; the manual's own
    #: statements are in ``HBMToolbox/DynaParser/defaults/r16.json``, this adds
    #: to them.
    compare_zero_means_default: tuple[str, ...] = ()

    #: Defaults that depend on the keyword's other values, as ``{field name:
    #: rule}``; ``rule(values, name)`` gets ``{field name: value}`` of this
    #: keyword (the last segment of each unindexed field path) and returns the
    #: default that holds for those values, or ``None`` if it cannot say (then
    #: ``compare_defaults`` / the manual's table decide). ``values["$name"]`` is
    #: the keyword's name, upper case (for a default that depends on the option
    #: in the keyword's name). A rule is evaluated per
    #: keyword and read in the deck whose field is blank: with ``ELFORM = 2`` on
    #: one side and ``ELFORM = 1`` on the other, a blank is compared against
    #: the default of its own side. Write each rule with the manual sentence it
    #: comes from.
    compare_default_rules: dict[str, Callable[[dict, str], object]] = {}

    #: The collection LS-DYNA accumulates over the blocks of this keyword, or
    #: ``None``: the blocks with the same name, id (if the keyword has one) and
    #: header values add up to one entity, whose collection is theirs joined in
    #: deck order (``*DATABASE_HISTORY_NODE`` written in two blocks, the
    #: ``_COLLECT`` blocks of a set). How they are split is layout. An instance
    #: may decide (a property: only a ``_COLLECT`` set pools).
    compare_pool: str | None = None

    #: The keyword is defined once per model: a later block replaces an earlier
    #: one, so only the last one is compared (``*CONTROL_TERMINATION`` written
    #: twice is the second one).
    compare_singleton: bool = False

    def __init__(self, name: str) -> None:
        self.name = name
        self.source_include = None

    @property
    def canonical_name(self) -> str:
        """The name as this parser writes it: where LS-DYNA takes option tokens
        in any order and the writer settles on one, the name in that order.

        What :func:`~HBMToolbox.DynaParser.compare.compare` pairs keywords by, so
        a keyword read back from its own output is the same keyword.
        """
        return self.name

    def __deepcopy__(self, memo):
        """Deep-copy the keyword without traversing ``source_include``.

        ``source_include`` is a *back-reference*: it points at the
        :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` this keyword
        belongs to, whose ``.keywords`` list in turn references every other
        keyword in that file (and, transitively, the whole model). A naive
        :func:`copy.deepcopy` therefore follows that link and deep-copies the
        *entire deck* for every single keyword copied -- catastrophic when a
        caller copies thousands of keywords (e.g. mirroring every part). The
        copy should share the same include reference (shallow), not duplicate
        the file tree, so we seed the memo with ``source_include`` mapped to
        itself before copying the rest.
        """
        import copy as _copy

        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        src = self.__dict__.get("source_include")
        if src is not None and id(src) not in memo:
            # Share (don't copy) the back-reference -- unless the file itself is
            # being copied, as in a whole-deck copy (Deck.__deepcopy__ copies the
            # include tree first): then the copy belongs to the copied file.
            memo[id(src)] = src
        for key, value in self.__dict__.items():
            new.__dict__[key] = (memo.get(id(value), value) if key == "source_include"
                                 else _copy.deepcopy(value, memo))
        return new

    @classmethod
    def read_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> list[Keyword]:
        """Build the keyword object(s) from a block.

        Defaults to a single object; keywords that allow several definitions
        under one block (e.g. ``*SECTION_*``) override this to return one object
        per definition.
        """
        return [cls.from_block(keyword_line, name, body_lines)]

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> Keyword:
        """Build a keyword instance from its raw block of lines.

        Parameters
        ----------
        keyword_line : str
            The full ``*...`` line as read (including any options/text after it).
        name : str
            The normalised keyword name (first token of ``keyword_line``).
        body_lines : list of str
            The lines following the keyword line, up to the next keyword.
        """
        raise NotImplementedError

    def write(self) -> list[str]:
        """Return the keyword serialised as a list of lines (no trailing newline)."""
        raise NotImplementedError

    def write_original(self) -> list[str]:
        """Serialise for *structured* (per-file) output.

        Identical to :meth:`write` for every keyword except ``*NODE`` carried by
        an ``*INCLUDE_TRANSFORM`` child: there it re-emits the *untransformed*
        coordinates, because the ``*INCLUDE_TRANSFORM`` in the parent file
        re-applies the transform when the file is read back.
        """
        return self.write()

    def write_original_differs(self) -> bool:
        """Whether :meth:`write_original` would differ from :meth:`write`.

        The writer's bulk fast path renders a block straight from its own table,
        which is only valid when the two agree; a block that says ``True`` here is
        rendered through :meth:`write_original` instead. Asking the keyword is the
        point -- the writer used to test one ``*NODE`` attribute directly, and
        silently took the fast path (writing *transformed* coordinates into the
        child file) once that attribute stopped being the whole story.
        """
        return False


class FieldAccess:
    """Expose a keyword's card fields as attributes proxied to ``self.values``.

    For any name declared as a :class:`~HBMToolbox.DynaParser.core.field.Field`
    in the keyword's cards, ``kw.<field>`` reads ``kw.values["<field>"]`` and
    ``kw.<field> = x`` writes it; every other attribute behaves normally. Mixed
    into the keyword classes that keep a ``values`` dict (``CardKeyword``,
    ``MaterialKeyword``), so a freshly built keyword can be tuned field by field::

        mat = deck.add_material_elastic(id=1, title="elastic")
        mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3
    """

    @classmethod
    def _field_names(cls) -> frozenset[str]:
        """Names of every Field declared in this class's cards (cached per class)."""
        cached = cls.__dict__.get("_FIELD_NAMES")
        if cached is not None:
            return cached
        from .card import Card

        names: set[str] = set()
        for klass in cls.__mro__:
            for value in vars(klass).values():
                cards = value if isinstance(value, (list, tuple)) else (value,)
                for card in cards:
                    if isinstance(card, Card):
                        names.update(field.name for field in card.fields)
        result = frozenset(names)
        cls._FIELD_NAMES = result
        return result

    def __getattr__(self, name: str):
        # Called only when normal attribute lookup fails -> try the values dict.
        try:
            values = object.__getattribute__(self, "values")
        except AttributeError:
            raise AttributeError(name) from None
        if name in values:
            return values[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value) -> None:
        if name in type(self)._field_names() and "values" in self.__dict__:
            self.values[name] = value
        else:
            object.__setattr__(self, name, value)
