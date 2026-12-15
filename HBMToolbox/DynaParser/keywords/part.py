"""The ``*PART`` keyword.

A part has a mandatory heading line followed by one card:
``PID, SECID, MID, EOSID, HGID, GRAV, ADPOPT, TMID`` (eight I10 fields). The
heading is exposed as ``keyword.title``.
"""

from __future__ import annotations

import re

import numpy as np

from ..core.card import Card
from ..core.cards import Cards
from ..core.field import Field, number, whole
from ..core.registry import register
from ..core.structured import CardKeyword
from ..core.table import TableBody
from ..io import formats

#: The ``*PART`` keyword options, in the manual's OPTION1..OPTION6 order. Only
#: ``_INERTIA``, ``_REPOSITION``, ``_CONTACT``, ``_PRINT``, ``_ATTACHMENT_NODES``
#: and ``_FIELD`` add cards; ``_AVERAGED`` adds none -- it only tells the solver
#: to average strain over a line of truss elements -- so it is a name-borne flag.
#: The options combine in any order (``*PART_CONTACT_INERTIA`` is
#: ``*PART_INERTIA_CONTACT``); the registry matches any run of them, and the
#: cards are written in the manual's card order whatever order the name has.
#: Declared as options rather than registered as one alias per ordering (the
#: count is factorial), and not as a blanket ``*PART_`` family, which would also
#: swallow the *separate* keywords ``*PART_MOVE``, ``*PART_COMPOSITE``,
#: ``*PART_DUPLICATE``, ``*PART_ANNEAL`` and friends, which have entirely
#: different layouts.
_PART_OPTIONS = ("_INERTIA", "_REPOSITION", "_CONTACT", "_PRINT",
                 "_ATTACHMENT_NODES", "_AVERAGED", "_FIELD")

#: LS-PrePost part-colour comment: ``$PR_PART_COL <pid> <colorcode>``. The pid is
#: a decimal id; the colour code is kept as a raw token (it may be hexadecimal,
#: e.g. ``7dddd570``) so it round-trips exactly.
_PART_COL_RE = re.compile(r"^\s*\$PR_PART_COL\s+(-?\d+)\s+(\S+)\s*$")

#: The literal every ``$PR_PART_COL`` line contains -- the cheap prefilter in
#: :func:`extract_part_colors` before the regex above is tried.
_PART_COL_MARK = "$PR_PART_COL"


@register
class PartKeyword(CardKeyword):
    """``*PART`` (+ ``_INERTIA`` / ``_REPOSITION`` / ``_CONTACT`` / ``_PRINT`` /
    ``_ATTACHMENT_NODES`` / ``_FIELD`` options).

    A part has a mandatory heading line (``keyword.title``) and the part card.
    The name-gated options add cards after it, in the LS-DYNA card order:

    * ``_INERTIA`` -- rigid-body mass properties: a centre-of-mass/mass card
      (``XC, YC, ZC, TM, IRCS, NODEID``), the inertia tensor (``IXX..IZZ``) and
      initial velocities (``VTX..VRZ``); plus a local-system card
      (``XL..ZLIP, CID``) when ``IRCS = 1``.
    * ``_REPOSITION`` -- one card (``CMSN, MDEP, MOVOPT``) tying the part to a
      CAL3D / MADYMO component that moves it.
    * ``_CONTACT`` -- a contact-parameters card (``FS, FD, DC, VC, OPTT, SFT,
      SSF, CPARM8``).
    * ``_PRINT`` -- a single print-flag card (``PRBF``) for rbdout / matsum.
    * ``_ATTACHMENT_NODES`` -- one card (``ANSID``), the node set whose nodes
      are the rigid body's attachment nodes.
    * ``_FIELD`` -- one card (``FIDBO``), the field of baseline orientation
      vectors; then the card ``NHV`` (column 2) with the number of history
      variables that are fields, and ``ceil(NHV / 4)`` cards of four pairs
      ``IHV1, FIDHV1`` .. ``IHV4, FIDHV4`` (the fields ``ihv1``, ``fidhv1``,
      ``ihv2`` ... numbered through all cards). The ``NHV`` card is taken as
      there when the line after ``FIDBO`` reads as one (blank first column,
      a count in the second) and is written when ``NHV`` is set, so a deck
      written with ``FIDBO`` alone stays as it is.
    * ``_AVERAGED`` -- a flag with **no card**: the part's truss elements act as
      one continuous "macro-element", with the average axial force applied to all
      of them and the time step taken from their total length.

    Options may combine (e.g. ``*PART_INERTIA_CONTACT``) and, as the manual
    allows, may appear in any order (``*PART_CONTACT_INERTIA`` is the same
    keyword); the registry matches any run of :data:`_PART_OPTIONS`.
    Detection is by name, and the cards are always emitted in LS-DYNA card order
    regardless of the order in the name. Any further cards are preserved
    verbatim.

    Examples
    --------
    >>> kw = PartKeyword.from_block("*PART", "*PART",
    ...     ["my part", "         1         2         3"])
    >>> kw.title, kw["pid"], kw["secid"], kw["mid"]
    ('my part', 1, 2, 3)
    """
    #: Cards after the part's own, kept as tokens.
    compare_collections = {"extra": "position"}

    keyword = "*PART"
    OPTIONS = _PART_OPTIONS
    HAS_HEADING = True
    # Each part is written under its own ``*PART`` keyword line (a part's
    # mandatory heading makes merging several under one header ambiguous).
    GROUPABLE = False
    CARDS = [
        Card(
            Field("pid", int, 10),
            Field("secid", int, 10),
            Field("mid", int, 10),
            Field("eosid", int, 10),
            Field("hgid", int, 10),
            Field("grav", int, 10),
            Field("adpopt", int, 10),
            Field("tmid", int, 10),
        )
    ]
    #: The three always-present ``_INERTIA`` cards (mass/CoG, inertia tensor,
    #: initial velocities); the local-system card follows only when IRCS = 1.
    INERTIA_CARDS = [
        Card(
            Field("xc", float, 10), Field("yc", float, 10), Field("zc", float, 10),
            Field("tm", float, 10), Field("ircs", int, 10), Field("nodeid", int, 10),
        ),
        Card(
            Field("ixx", float, 10), Field("ixy", float, 10), Field("ixz", float, 10),
            Field("iyy", float, 10), Field("iyz", float, 10), Field("izz", float, 10),
        ),
        Card(
            Field("vtx", float, 10), Field("vty", float, 10), Field("vtz", float, 10),
            Field("vrx", float, 10), Field("vry", float, 10), Field("vrz", float, 10),
        ),
    ]
    INERTIA_LOCAL_CARD = Card(
        Field("xl", float, 10), Field("yl", float, 10), Field("zl", float, 10),
        Field("xlip", float, 10), Field("ylip", float, 10), Field("zlip", float, 10),
        Field("cid", int, 10),
    )
    CONTACT_CARD = Card(
        Field("fs", float, 10),
        Field("fd", float, 10),
        Field("dc", float, 10),
        Field("vc", float, 10),
        Field("optt", float, 10),
        Field("sft", float, 10),
        Field("ssf", float, 10),
        # Column 8 of the manual's card 8. ``number`` rather than the F the
        # manual types it: CPARM8 is a flag with three documented values
        # (EQ.0 / EQ.1 / EQ.2) and decks write it as an integer, so a float
        # column would send "2" back out as "2.0" -- a round trip that edits
        # the file it was asked to preserve.
        Field("cparm8", number, 10),
    )
    PRINT_CARD = Card(Field("prbf", int, 10))
    REPOSITION_CARD = Card(Field("cmsn", int, 10), Field("mdep", int, 10),
                           Field("movopt", int, 10))
    ATTACHMENT_NODES_CARD = Card(Field("ansid", int, 10))
    FIELD_CARD = Card(Field("fidbo", int, 10))
    #: Card 12 of the ``_FIELD`` option: the number of history variables that are
    #: fields of the spatial coordinates (column 2); ``ceil(NHV / 4)`` cards
    #: ``IHVi, FIDHVi`` (four pairs each) follow when it is not zero.
    FIELD_NHV_CARD = Card(Field("unused_c1", int, 10), Field("nhv", int, 10))
    #: Editor metadata: which cards each option adds (in card order). The parser
    #: keys the options off the keyword *name* (see :attr:`is_inertia` /
    #: :attr:`is_contact` / :attr:`is_print` and :meth:`write`), so this is only
    #: read by the GUI's generic keyword editor.
    OPTION_CARDS = {"_INERTIA": INERTIA_CARDS, "_REPOSITION": [REPOSITION_CARD],
                    "_CONTACT": [CONTACT_CARD], "_PRINT": [PRINT_CARD],
                    "_ATTACHMENT_NODES": [ATTACHMENT_NODES_CARD],
                    "_FIELD": [FIELD_CARD, FIELD_NHV_CARD]}

    def __init__(self, name, values, title=None, extra=None, color=None) -> None:
        super().__init__(name, values, title)
        self.extra = extra if isinstance(extra, Cards) else Cards.parse(extra or [])
        #: LS-PrePost part colour code (raw token from ``$PR_PART_COL``, possibly
        #: hexadecimal), or None.
        self.color = color

    @classmethod
    def _nhv_of(cls, line: str) -> int | None:
        """``NHV`` when ``line`` reads as the field count card (column 1 blank,
        a non-negative count in column 2, nothing after it), else ``None``.

        Nothing may follow column 2: the next part's heading could otherwise
        pass for the card when it starts with ten blanks and a number."""
        text = formats.strip_comment(line)
        if not formats.is_free_format(text) and text[2 * formats.eff_width(10):].strip():
            return None
        try:
            row = cls.FIELD_NHV_CARD.parse(line)
        except ValueError:
            return None
        nhv = whole(row.get("nhv"))
        if row.get("unused_c1") is not None or not isinstance(nhv, int) or nhv < 0:
            return None
        return nhv

    @staticmethod
    def _hv_card(index: int) -> Card:
        """The ``index``-th card (from 0) of history variable pairs."""
        fields = []
        for k in range(4 * index + 1, 4 * index + 5):
            fields += [Field(f"ihv{k}", int, 10), Field(f"fidhv{k}", int, 10)]
        return Card(*fields)

    @classmethod
    def _record_length(cls, name: str, data: list[str], start: int) -> int:
        """How many lines one part takes from *start*: heading, card, option cards.

        The option cards are gated by the keyword *name* except the inertia
        local-system card, which the manual includes "if using the INERTIA
        option ... optional unless IRCS = 1" -- so IRCS has to be read out of
        the record itself before the record's length is known.
        """
        upper = name.upper()
        length = 2                                   # the heading and the part card
        if "_INERTIA" in upper:
            length += len(cls.INERTIA_CARDS)
            first = start + 2                        # the mass / centre-of-mass card
            if first < len(data) and \
                    whole(cls.INERTIA_CARDS[0].parse(data[first]).get("ircs")) == 1:
                length += 1
        for suffix in ("_REPOSITION", "_CONTACT", "_PRINT", "_ATTACHMENT_NODES", "_FIELD"):
            if suffix in upper:
                length += 1
        if "_FIELD" in upper and start + length < len(data):
            nhv = cls._nhv_of(data[start + length])
            if nhv is not None:
                length += 1 + -(-nhv // 4)
        return length

    @classmethod
    def _card_lines(cls, body_lines: list[str]) -> list[str]:
        """The block's card lines: comments and blank lines out -- but a heading.

        A part with no title writes its heading as a blank line. Dropped with
        the other blanks, the PID card was read as the title and the part came
        back with no id -- a deck built with ``add_part(1)`` did not survive its
        own round trip. So a blank line is kept, as an empty heading, when a
        part card follows it and it does not itself follow a heading (a text
        line that is no card): that is the one place a part's first card goes.
        """
        lines = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        data: list[str] = []
        for index, line in enumerate(lines):
            if line.strip():
                data.append(line)
                continue
            following = next((ln for ln in lines[index + 1:] if ln.strip()), None)
            after_heading = bool(data) and not cls._is_part_card(data[-1])
            if following is not None and cls._is_part_card(following) \
                    and not after_heading:
                data.append("")
        return data

    @staticmethod
    def _is_part_card(line: str) -> bool:
        """Whether *line* reads as a part card: a positive PID in column one."""
        try:
            pid = PartKeyword.CARDS[0].parse(line).get("pid")
        except ValueError:
            return False                         # a heading, not a card
        return isinstance(pid, int) and pid > 0

    @staticmethod
    def _starts_a_part(data: list[str], at: int) -> bool:
        """Whether *data[at:]* opens another part rather than trailing cards.

        A part is a heading line and then its card, so what settles it is the
        *second* line: a part card names a positive PID in its first column. A
        heading settles nothing -- it is free text and may read as anything --
        and the cards this class does not model (the manual's card 6 with
        IRCS != 1, say) do not carry a plausible id where a part card does, so
        they stay with the part they follow instead of being read as one.
        """
        if at + 1 >= len(data):
            return False
        pid = PartKeyword.CARDS[0].parse(data[at + 1]).get("pid")
        return isinstance(pid, int) and pid > 0

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """One part per card set, for as many as the block holds.

        LS-DYNA reads card sets until the next keyword -- the manual's own
        words are "Card Sets. Repeat as many sets of data cards as desired
        (Cards 1 through 10, depending on the keyword options)" -- and a deck
        that writes its parts under one ``*PART`` line is reading them all.
        Read as a single part, every one after the first never entered the
        model at all: it was not in :attr:`~...model.deck.Deck.parts`, not in
        the graph, and not renumbered with the rest, while its text sat in the
        first part's unmodelled cards and came back out re-indented.

        Part parsing is otherwise custom (heading, name-gated option cards,
        then whatever is left), so this splits the block itself rather than
        using the generic :class:`~..core.structured.CardKeyword` splitting.
        """
        data = cls._card_lines(body_lines)
        if not data:
            return [cls.from_block(keyword_line, name, [])]
        parts = []
        at = 0
        while at < len(data):
            if parts and not cls._starts_a_part(data, at):
                # Trailing lines that are not another part belong to the part
                # they follow, which is where ``from_block`` puts them.
                parts[-1].extra = Cards.parse(data[at:])
                break
            step = cls._record_length(name, data, at)
            parts.append(cls.from_block(keyword_line, name, data[at:at + step]))
            at += step
        return parts

    @property
    def is_contact(self) -> bool:
        return "_CONTACT" in self.name.upper()

    @property
    def is_inertia(self) -> bool:
        return "_INERTIA" in self.name.upper()

    @property
    def is_print(self) -> bool:
        return "_PRINT" in self.name.upper()

    @property
    def is_reposition(self) -> bool:
        return "_REPOSITION" in self.name.upper()

    @property
    def is_attachment_nodes(self) -> bool:
        return "_ATTACHMENT_NODES" in self.name.upper()

    @property
    def is_field(self) -> bool:
        return "_FIELD" in self.name.upper()

    @property
    def is_averaged(self) -> bool:
        """True for the ``_AVERAGED`` option (a flag; it carries no card)."""
        return "_AVERAGED" in self.name.upper()

    @property
    def material_ids(self) -> tuple[int, ...]:
        """The materials this part uses: its MID, or none. A composite part
        (:class:`PartCompositeKeyword`) answers with its layers' -- ask this
        rather than ``mid`` wherever a part's materials are what is wanted."""
        mid = self.values.get("mid")
        return (int(mid),) if isinstance(mid, int) and mid > 0 else ()

    @property
    def thermal_material_ids(self) -> tuple[int, ...]:
        tmid = self.values.get("tmid")
        return (int(tmid),) if isinstance(tmid, int) and tmid > 0 else ()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        # The $PR_PART_COL colour comment may appear anywhere in the file (not
        # just in this block); it is stripped by extract_part_colors and attached
        # by assign_part_colors afterwards, rather than parsed here.
        data = cls._card_lines(body_lines)        # an empty heading survives
        index = 0
        title = data[index].rstrip() if data else ""
        index += 1
        values = cls.CARDS[0].parse(data[index] if index < len(data) else "")
        index += 1

        def take(card):
            nonlocal index
            values.update(card.parse(data[index] if index < len(data) else ""))
            index += 1

        upper = name.upper()
        # Option cards follow in LS-DYNA card order: INERTIA (3-6), REPOSITION
        # (7), CONTACT (8), PRINT (9), ATTACHMENT_NODES (10), FIELD (11). The
        # local-system inertia card is present only when IRCS = 1.
        if "_INERTIA" in upper:
            for card in cls.INERTIA_CARDS:
                take(card)
            if whole(values.get("ircs")) == 1:
                take(cls.INERTIA_LOCAL_CARD)
        if "_REPOSITION" in upper:
            take(cls.REPOSITION_CARD)
        if "_CONTACT" in upper:
            take(cls.CONTACT_CARD)
        if "_PRINT" in upper:
            take(cls.PRINT_CARD)
        if "_ATTACHMENT_NODES" in upper:
            take(cls.ATTACHMENT_NODES_CARD)
        if "_FIELD" in upper:
            take(cls.FIELD_CARD)
            nhv = cls._nhv_of(data[index]) if index < len(data) else None
            if nhv is not None:
                take(cls.FIELD_NHV_CARD)
                values.pop("unused_c1", None)
                for k in range(-(-nhv // 4)):
                    take(cls._hv_card(k))
        return cls(name, values, title, data[index:])

    def write(self) -> list[str]:
        lines = [self.name]
        if self.color is not None:
            # LS-PrePost part colour, emitted right after the *PART line.
            lines.append(f"$PR_PART_COL {self.values.get('pid')} {self.color}")
        lines.append(self.title)
        lines.append(self.CARDS[0].format(self.values))
        if self.is_inertia:
            for card in self.INERTIA_CARDS:
                lines.append(card.format(self.values))
            if whole(self.values.get("ircs")) == 1:
                lines.append(self.INERTIA_LOCAL_CARD.format(self.values))
        if self.is_reposition:
            lines.append(self.REPOSITION_CARD.format(self.values))
        if self.is_contact:
            lines.append(self.CONTACT_CARD.format(self.values))
        if self.is_print:
            lines.append(self.PRINT_CARD.format(self.values))
        if self.is_attachment_nodes:
            lines.append(self.ATTACHMENT_NODES_CARD.format(self.values))
        if self.is_field:
            lines.append(self.FIELD_CARD.format(self.values))
            nhv = whole(self.values.get("nhv"))
            if self.values.get("nhv") is not None:
                lines.append(self.FIELD_NHV_CARD.format(self.values))
                for k in range(-(-nhv // 4) if isinstance(nhv, int) else 0):
                    lines.append(self._hv_card(k).format(self.values))
        lines.extend(self.extra.write())
        return lines


def _composite_aliases() -> list[str]:
    """``*PART_COMPOSITE{_TSHELL|_IGA_SHELL}{_LONG}{_CONTACT}``, in the manual's order."""
    return ["*PART_COMPOSITE" + one + two + three
            for one in ("", "_TSHELL", "_IGA_SHELL")
            for two in ("", "_LONG")
            for three in ("", "_CONTACT")]


#: A layer card (5a): two layers, MID / THICK / B / TMID each.
_LAYER_CARD = Card(Field("mid1", int, 10), Field("thick1", float, 10), Field("b1", float, 10),
                   Field("tmid1", int, 10), Field("mid2", int, 10), Field("thick2", float, 10),
                   Field("b2", float, 10), Field("tmid2", int, 10))
#: A layer card with the LONG option (5b): one layer, and its ply id and shear factor.
_LAYER_CARD_LONG = Card(Field("mid1", int, 10), Field("thick1", float, 10),
                        Field("b1", float, 10), Field("tmid1", int, 10),
                        Field("plyid1", int, 10), Field("shrfac1", float, 10))


@register
class PartCompositeKeyword(PartKeyword):
    """``*PART_COMPOSITE`` (+ ``_TSHELL`` / ``_IGA_SHELL``, ``_LONG``, ``_CONTACT``).

    A part whose shells (or thick shells) are a stack of layers, bottom-most
    first, each with its own material, thickness, angle and thermal material --
    in place of a ``*SECTION_SHELL`` and the part's single ``MID`` (R16 37-18).
    It *is* a part (:class:`PartKeyword`), so everything that looks for parts
    finds it: the part list, the graph, renumbering, colours, titles. What it
    does not have is a section or one material: ``secid``, ``mid``, ``eosid``,
    ``tmid`` and ``grav`` read ``None`` and cannot be set. Ask
    :attr:`material_ids` for the materials a part uses (every part has it) and
    :attr:`thickness` for the laminate's (the sum of the layers': "the thickness
    ... is given by summing the THICKi values").

    The layers are :attr:`plies`, a table with ``mid``, ``thick``, ``b``,
    ``tmid`` (and ``plyid``, ``shrfac`` with ``_LONG``). ``MID = -1`` with zero
    thickness is the manual's placeholder for a missing ply; it names no
    material. The part card is card 3a (thin shells), 3b (``_TSHELL``: ``TSHEAR``
    in place of ``NLOC`` ... ``THSHEL``) or 3c (``_IGA_SHELL``); ``_CONTACT``
    adds the contact card; an ``OPTCARD`` line before the part card sets
    ``IRPL``, the integration rule per layer.

    Examples
    --------
    >>> kw = PartCompositeKeyword.from_block("*PART_COMPOSITE", "*PART_COMPOSITE", [
    ...     "plate", "         7         2", "         1       0.5      45.0         0"
    ...     "         2       0.7     -45.0         0"])
    >>> kw.pid, kw.thickness, kw.material_ids
    (7, 1.2, (1, 2))
    """
    #: The plies from the bottom up: order is meaning.
    compare_collections = {"extra": "position", "plies": "sequence"}

    keyword = "*PART_COMPOSITE"
    aliases = _composite_aliases()[1:]
    #: Its options are spelled out in :attr:`aliases`; ``*PART``'s are not its own.
    OPTIONS = ()
    GROUPABLE = False
    SHELL_CARD = Card(Field("pid", int, 10), Field("elform", int, 10), Field("shrf", float, 10),
                      Field("nloc", float, 10), Field("marea", float, 10),
                      Field("hgid", int, 10), Field("adpopt", int, 10), Field("thshel", int, 10))
    TSHELL_CARD = Card(Field("pid", int, 10), Field("elform", int, 10), Field("shrf", float, 10),
                       Field("_r4", float, 10, reserved=True),
                       Field("_r5", float, 10, reserved=True), Field("hgid", int, 10),
                       Field("_r7", int, 10, reserved=True), Field("tshear", int, 10))
    IGA_CARD = Card(Field("pid", int, 10), Field("elform", int, 10), Field("shrf", float, 10),
                    Field("nloc", float, 10), Field("_r5", float, 10, reserved=True),
                    Field("irl", int, 10))
    OPT_CARD = Card(Field("optc", str, 10), Field("irpl", int, 10))
    CARDS = [SHELL_CARD]
    OPTION_CARDS = {"_CONTACT": [PartKeyword.CONTACT_CARD]}
    LAYER_FIELDS = [Field("mid", int, 10), Field("thick", float, 10), Field("b", float, 10),
                    Field("tmid", int, 10)]
    LAYER_FIELDS_LONG = [*LAYER_FIELDS, Field("plyid", int, 10), Field("shrfac", float, 10)]

    def __init__(self, name, values, title=None, plies=None, optcard=False,
                 color=None) -> None:
        super().__init__(name, values, title, None, color)
        fields = self.LAYER_FIELDS_LONG if self.is_long else self.LAYER_FIELDS
        #: The layers, bottom-most first (see the class docstring).
        self.plies = plies if plies is not None else TableBody.from_columns(
            fields, {f.name: [] for f in fields})
        #: Whether the block carries the irregular ``OPTCARD`` card (``IRPL``).
        self.optcard = bool(optcard)

    # -- what it is not ---------------------------------------------------------------
    #: The *PART fields a composite part does not have: read as None, never set.
    _ABSENT = ("secid", "mid", "eosid", "tmid", "grav")
    secid = property(lambda self: None)
    mid = property(lambda self: None)
    eosid = property(lambda self: None)
    tmid = property(lambda self: None)
    grav = property(lambda self: None)

    def __getitem__(self, key: str) -> object:
        if key in self._ABSENT:
            return None
        return self.values[key]

    # -- the options -------------------------------------------------------------------
    @property
    def is_tshell(self) -> bool:
        return "_TSHELL" in self.name.upper()

    @property
    def is_iga(self) -> bool:
        return "_IGA_SHELL" in self.name.upper()

    @property
    def is_long(self) -> bool:
        return "_LONG" in self.name.upper()

    @property
    def is_inertia(self) -> bool:
        return False

    @property
    def is_print(self) -> bool:
        return False

    @property
    def is_averaged(self) -> bool:
        return False

    is_reposition = is_attachment_nodes = is_field = is_averaged

    @classmethod
    def _part_card(cls, name: str) -> Card:
        upper = name.upper()
        if "_TSHELL" in upper:
            return cls.TSHELL_CARD
        if "_IGA_SHELL" in upper:
            return cls.IGA_CARD
        return cls.SHELL_CARD

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        return [cls._part_card(name)]

    #: IRPL alone, as an editor shows it: the ``OPTCARD`` card is written when it is set.
    IRPL_CARD = Card(Field("irpl", int, 10))

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """The options, in the order the name carries them (for a card editor)."""
        return ["_TSHELL", "_IGA_SHELL", "_LONG", "_CONTACT"]

    @classmethod
    def active_cards(cls, values: dict, name: str) -> list[Card]:
        """The cards of a part called ``name``, IRPL first (for a card editor);
        the layers are a table of their own."""
        cards = [cls.IRPL_CARD, cls._part_card(name)]
        if "_CONTACT" in name.upper():
            cards.append(cls.CONTACT_CARD)
        return cards

    # -- the layers ---------------------------------------------------------------------
    @property
    def thickness(self) -> float:
        """The laminate's thickness: the layers' summed."""
        return float(np.sum(self.plies.column("thick"))) if len(self.plies) else 0.0

    @property
    def material_ids(self) -> tuple[int, ...]:
        """The layers' materials, each once, bottom-most first (a missing ply's -1 left out)."""
        return _distinct_positive(self.plies.column("mid"))

    @property
    def thermal_material_ids(self) -> tuple[int, ...]:
        return _distinct_positive(self.plies.column("tmid"))

    # -- reading and writing -------------------------------------------------------------
    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """One part per block: its layer cards run to the next keyword."""
        return [cls.from_block(keyword_line, name, body_lines)]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._card_lines(body_lines)
        title = data[0].rstrip() if data else ""
        index = 1
        optcard = index < len(data) and data[index][:10].strip().upper().startswith("OPTCARD")
        values: dict = {}
        if optcard:
            values.update(cls.OPT_CARD.parse(data[index]))
            values.pop("optc", None)
            index += 1
        values.update(cls._part_card(name).parse(data[index] if index < len(data) else ""))
        index += 1
        if "_CONTACT" in name.upper():
            values.update(cls.CONTACT_CARD.parse(data[index] if index < len(data) else ""))
            index += 1
        long = "_LONG" in name.upper()
        card, slots = (_LAYER_CARD_LONG, (1,)) if long else (_LAYER_CARD, (1, 2))
        fields = cls.LAYER_FIELDS_LONG if long else cls.LAYER_FIELDS
        layers: dict[str, list] = {f.name: [] for f in fields}
        for line in data[index:]:
            parsed = card.parse(line)
            for i in slots:
                layer = {f.name: parsed.get(f"{f.name}{i}") for f in fields}
                if i > 1 and all(v is None for v in layer.values()):
                    continue                        # the empty second half of a card
                for f in fields:
                    default = 0 if f.ftype is int else 0.0
                    layers[f.name].append(default if layer[f.name] is None else layer[f.name])
        return cls(name, values, title, TableBody.from_columns(fields, layers), optcard)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.color is not None:
            lines.append(f"$PR_PART_COL {self.values.get('pid')} {self.color}")
        lines.append(self.title or "")
        if self.optcard:
            lines.append(self.OPT_CARD.format({**self.values, "optc": "OPTCARD"}))
        lines.append(self._part_card(self.name).format(self.values))
        if self.is_contact:
            lines.append(self.CONTACT_CARD.format(self.values))
        card, step = (_LAYER_CARD_LONG, 1) if self.is_long else (_LAYER_CARD, 2)
        columns = self.plies.columns
        names = [f.name for f in self.plies.fields]
        for start in range(0, len(self.plies), step):
            values = {f"{name}{k}": columns[name][p]
                      for k, p in enumerate(range(start, min(start + step, len(self.plies))), 1)
                      for name in names}
            lines.append(card.format(values))
        return lines


# The composite part's own card fields -- not *PART's SECID / MID, which it has not.
PartCompositeKeyword._FIELD_NAMES = frozenset(
    f.name for card in (PartCompositeKeyword.SHELL_CARD, PartCompositeKeyword.TSHELL_CARD,
                        PartCompositeKeyword.IGA_CARD, PartCompositeKeyword.OPT_CARD,
                        PartKeyword.CONTACT_CARD)
    for f in card.fields)


def _distinct_positive(column) -> tuple[int, ...]:
    out: list[int] = []
    for value in np.asarray(column).tolist():
        if isinstance(value, int) and value > 0 and value not in out:
            out.append(value)
    return tuple(out)


def extract_part_colors(lines: list[str]) -> tuple[list[str], dict[int, int]]:
    """Split ``$PR_PART_COL`` comment lines out of ``lines``.

    These colour comments may appear anywhere in the file. They are removed here
    (before block splitting, so they never attach to another keyword's block)
    and returned as a ``{pid: colorcode}`` map; :func:`assign_part_colors` then
    attaches them to the parts, and :meth:`PartKeyword.write` re-emits each one
    right after its ``*PART`` keyword line.
    """
    colors: dict[int, str] = {}
    kept: list[str] = []
    append = kept.append
    for line in lines:
        # The substring test first: it is a C-level scan, where the regex is an
        # engine call per line, and a deck has millions of lines against a
        # handful of colour comments (0.25s -> 0.10s over a 3M-line model).
        if _PART_COL_MARK in line:
            match = _PART_COL_RE.match(line)
            if match:
                colors[int(match.group(1))] = match.group(2)  # colour kept verbatim
                continue
        append(line)
    return kept, colors


def extract_part_colors_text(text: str) -> tuple[str, dict[int, str]]:
    """:func:`extract_part_colors` over a whole file's text rather than its lines.

    For the Rust read path, which scans the text itself, so a deck with PRIMER
    part colours need not be split into lines in Python. ``str.find`` jumps
    from one ``$PR_PART_COL`` to the next (a handful against millions of
    lines; a multi-line regex over the whole text cost half a second on a
    100 MB deck) and each line found is judged by the same pattern as there.
    """
    colors: dict[int, str] = {}
    find, size = text.find, len(text)
    pieces: list[str] = []
    kept_from = 0                       # start of the text not yet copied
    at = find(_PART_COL_MARK)
    while at >= 0:
        start = text.rfind("\n", 0, at) + 1
        end = find("\n", at)
        end = size if end < 0 else end + 1
        match = _PART_COL_RE.match(text[start:end].rstrip("\n"))
        if match:
            colors[int(match.group(1))] = match.group(2)  # colour kept verbatim
            pieces.append(text[kept_from:start])
            kept_from = end
        at = find(_PART_COL_MARK, end)
    if not pieces:
        return text, colors
    pieces.append(text[kept_from:])
    return "".join(pieces), colors


def assign_part_colors(keywords, colors: dict[int, str]) -> dict[int, str]:
    """Attach extracted ``$PR_PART_COL`` colours to parts, matched by part id.

    Returns the colours no part among *keywords* took: a colour line may stand
    anywhere in the deck, in another include file than its ``*PART`` (at the
    end of the master, say), and the reader hands those on to the whole deck.
    """
    if not colors:
        return {}
    left = dict(colors)
    for keyword in keywords:
        if isinstance(keyword, PartKeyword):
            pid = keyword.values.get("pid")
            if pid in left:
                color = left.pop(pid)
                if keyword.color is None:
                    keyword.color = color
    return left


@register
class PartMoveKeyword(CardKeyword):
    """``*PART_MOVE`` -- translate a part's nodes before the run starts.

    One card per part (or part set, when ``IFSET`` says so): the increment to
    move it by, and the system that increment is read in. ``CID`` carries two
    things at once -- positive it is a coordinate system the three components are
    given in, negative its magnitude is a ``*DEFINE_VECTOR`` id and ``ZMOV``
    alone is the distance along it.

    The move is applied to every node of the part, so a part sharing a boundary
    with one that stays put tears the mesh -- which is what ``IFSET`` is for: a
    part *set* moves together.

    Examples
    --------
    >>> kw = PartMoveKeyword.from_block("*PART_MOVE", "*PART_MOVE",
    ...     ["       7             0.0             0.0            25.0"])
    >>> kw.pid, kw.zmov
    (7, 25.0)
    """

    keyword = "*PART_MOVE"
    CARDS = [
        Card(
            Field("pid", int, 8),
            Field("xmov", float, 16),
            Field("ymov", float, 16),
            Field("zmov", float, 16),
            Field("cid", int, 8),
            Field("ifset", int, 8),
        )
    ]


@register
class PartMoveN2nKeyword(CardKeyword):
    """``*PART_MOVE_N2N`` -- translate a part by the vector from one node to another.

    One card per part (or part set, when ``IFSET`` says so): ``N1`` and ``N2``
    are the start and the end of the vector. ``DONOW`` says when the part moves:
    0 after all input is read (the vector is that of the transformed nodes), 1 at
    the point of the deck where this keyword stands (both nodes must be defined
    before it). Cards are eight columns wide.

    Examples
    --------
    >>> kw = PartMoveN2nKeyword.from_block("*PART_MOVE_N2N", "*PART_MOVE_N2N",
    ...     ["       7     101     102"])
    >>> kw.pid, kw.n1, kw.n2
    (7, 101, 102)
    """

    keyword = "*PART_MOVE_N2N"
    CARDS = [
        Card(
            Field("pid", int, 8),
            Field("n1", int, 8),
            Field("n2", int, 8),
            Field("ifset", int, 8),
            Field("donow", int, 8),
        )
    ]


@register
class PartSensorKeyword(CardKeyword):
    """``*PART_SENSOR`` -- a part switched on or off by a seat-belt sensor.

    One card per part: which ``*ELEMENT_SEATBELT_SENSOR`` controls it, and
    whether it starts active (and waits for the signal to stop) or starts
    inactive (and waits for the signal to start). Only discrete beams take it,
    which is what makes it a restraint-system keyword rather than a general one.

    Examples
    --------
    >>> kw = PartSensorKeyword.from_block("*PART_SENSOR", "*PART_SENSOR",
    ...     ["         7         3         1"])
    >>> kw.pid, kw.sida, kw.active
    (7, 3, 1)
    """

    keyword = "*PART_SENSOR"
    identity_fields = ("pid",)           # one activation sensor per part
    CARDS = [
        Card(
            Field("pid", int, 10),
            Field("sida", int, 10),
            Field("active", int, 10),
        )
    ]
