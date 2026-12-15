"""The ``*CONTACT_*`` family.

The contact family has hundreds of type variants that share the same three
standard cards, so one :class:`ContactKeyword` handles them all via family-prefix
resolution. The three cards are parsed into named fields, then the cards some
types carry before the optional ones (a TIEBREAK's or an ERODING contact's
Card 4, the THERMAL and ORTHO_FRICTION cards -- see :func:`type_cards`), then
Optional Cards A to G; the ``_ID`` and ``_TITLE`` options are handled, and
anything after Card G is preserved verbatim so nothing is lost on round-trip.

Option tokens are order-independent in LS-DYNA, so the ``_ID`` option is
recognised wherever it appears in the name (``..._ID_BEAM_OFFSET_MPP`` is the
same keyword as ``..._BEAM_OFFSET_MPP_ID``). On write the ``_ID`` option is
always emitted at the end of the keyword name.

The ``_MPP`` option inserts its card(s) *before* the standard cards: MPP Card 1
(always) and MPP Card 2 (only when the following line's first column is an
ampersand, ``&``). Because that ``&`` marker collides with parameter-reference
syntax, the MPP cards are kept verbatim and re-emitted in place.
"""

from __future__ import annotations

from ..core.card import Card, note_lines
from ..core.cards import Cards
from ..core.field import Field, number
from ..core.generic import RawBlockKeyword
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register_family


#: The optional cards, in the order LS-DYNA reads them. They are positional and
#: cumulative -- the manual's note on each is "if using Optional Card C, you
#: must define Optional Card B", and a card that has nothing to say is written
#: blank rather than left out -- so which card a line *is* follows from how many
#: came before it, and nothing else. That is also why the count read is the
#: count written: dropping a blank card A would make card B into card A and
#: quietly change every option after it.
#:
#: Card C's columns 3 and 4 carry two names apiece. They are DPRFAC and DTSTIF
#: on an ordinary contact and MPAR1 and MPAR2 on a Mortar one, which the
#: keyword's own name says; the non-Mortar spelling is used here, and the unit
#: catalog resolves which quantity is in the column.
#:
#: Every column is ``number`` -- int or real, whichever the deck wrote. The
#: manual types the flags I, and decks write ``0.0`` into them constantly; a
#: strict int column turns that into ``0`` on the way out, which is a round
#: trip that edits the file it was asked to preserve. The columns the manual
#: leaves unused are ordinary fields too, for the same reason: a *reserved*
#: column is written blank whatever the deck put in it, and that is a choice
#: for a keyword one can read whole, not for a family of hundreds of variants
#: where the cost of being wrong is every contact in every deck.
def _card_says_something(card, values) -> bool:
    """Whether any of ``card``'s fields holds a value other than blank or zero
    (a ``&parameter`` counts: it says something)."""
    for field in card.fields:
        value = values.get(field.name)
        if value is None or value == "":
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value != 0:
                return True
        else:
            return True
    return False


_OPTIONAL_CARDS = [
    Card(
        Field("soft", number, 10), Field("sofscl", number, 10),
        Field("lcidab", number, 10), Field("maxpar", number, 10),
        Field("sbopt", number, 10), Field("depth", number, 10),
        Field("bsort", number, 10), Field("frcfrq", number, 10),
    ),
    Card(
        Field("penmax", number, 10), Field("thkopt", number, 10),
        Field("shlthk", number, 10), Field("snlog", number, 10),
        Field("isym", number, 10), Field("i2d3d", number, 10),
        Field("sldthk", number, 10), Field("sldstf", number, 10),
    ),
    Card(
        Field("igap", number, 10), Field("ignore", number, 10),
        Field("dprfac", number, 10), Field("dtstif", number, 10),
        Field("edgek", number, 10), Field("unused_c6", number, 10),
        Field("flangl", number, 10), Field("cid_rcf", number, 10),
    ),
    Card(
        Field("q2tri", number, 10), Field("dtpchk", number, 10),
        Field("sfnbr", number, 10), Field("fnlscl", number, 10),
        Field("dnlscl", number, 10), Field("tcso", number, 10),
        Field("tiedid", number, 10), Field("shledg", number, 10),
    ),
    Card(
        Field("sharec", number, 10), Field("cparm8", number, 10),
        Field("ipback", number, 10), Field("srnde", number, 10),
        Field("fricsf", number, 10), Field("icor", number, 10),
        Field("ftorq", number, 10), Field("region", number, 10),
    ),
    Card(
        Field("pstiff", number, 10), Field("ignroff", number, 10),
        Field("unused_f3", number, 10), Field("fstol", number, 10),
        Field("2dbinr", number, 10), Field("ssftyp", number, 10),
        Field("swtpr", number, 10), Field("tetfac", number, 10),
    ),
    Card(
        Field("unused_g1", number, 10), Field("shloff", number, 10),
        Field("cspothin", number, 10), Field("ibeams2s", number, 10),
        Field("tie_opt", number, 10),
    ),
]

_CARDS = [
    Card(
        Field("surfa", int, 10), Field("surfb", int, 10),
        Field("surfatyp", int, 10), Field("surfbtyp", int, 10),
        Field("saboxid", int, 10), Field("sbboxid", int, 10),
        Field("sapr", int, 10), Field("sbpr", int, 10),
    ),
    Card(
        Field("fs", float, 10), Field("fd", float, 10),
        Field("dc", float, 10), Field("vc", float, 10),
        Field("vdc", float, 10), Field("penchk", int, 10),
        Field("bt", float, 10), Field("dt", float, 10),
    ),
    Card(
        Field("sfsa", float, 10), Field("sfsb", float, 10),
        Field("sast", float, 10), Field("sbst", float, 10),
        Field("sfsat", float, 10), Field("sfsbt", float, 10),
        Field("fsf", float, 10), Field("vsf", float, 10),
    ),
]


def _f(*names: str) -> Card:
    """A card of ``number`` columns, ten wide, named as the manual names them."""
    return Card(*(Field(name, number, 10) for name in names))


# --------------------------------------------------------------------------- #
# The cards some contact types carry between Card 3 and Optional Card A
# --------------------------------------------------------------------------- #
#
# R16 Vol I, *CONTACT: after the three mandatory cards come, in this order,
# the type's own "Card 4" (TIEBREAK, ERODING, DRAWBEAD, ... -- mandatory for
# the types that have one), the THERMAL cards, the ORTHO_FRICTION cards, and
# only then Optional Cards A to G. Read as Optional Card A, a TIEBREAK's
# OPTION landed in SOFT and its failure stresses in SOFSCL and LCIDAB, and
# every optional card after it moved one place: a deck that wrote SOFT = 2 on
# its real Card A read as a contact with Card B's PENMAX of 2.
#
# The columns are ``number`` for the reason Optional Card A's are. Two manual
# names collide with a name another card of the same keyword can carry: the
# ERODING card's ISYM with Optional Card B's, and the COMPOSITE card's D (a
# film thickness) with THERMAL Card 2's D (a curve id). Those two are
# ``isym_eroding`` and ``d_film`` here; every other column is the manual's
# name in lower case.

_TIEBREAK = _f("option", "nfls", "sfls", "param", "eraten", "erates", "ct2cn", "cn")
_TIEBREAK_DAMPING = _f("dmp_1", "dmp_2", "dmp_3")
_TIEBREAK_MODE_I = _f("g1c_0", "g1c_inf", "edot_g1", "t0", "t1", "edot_t", "fg1", "lcg1c")
_TIEBREAK_MODE_II = _f("g2c_0", "g2c_inf", "edot_g2", "s0", "s1", "edot_s", "fg2", "lcg2c")
_TIEBREAK_RFILTF = _f("rfiltf")
_TIEBREAK_USER = (
    _f("option", "nhv", "ct2cn", "cn", "offset", "nhmat", "nhwld"),
    _f(*(f"up{i}" for i in range(1, 9))),
    _f(*(f"up{i}" for i in range(9, 17))),
)
_COMPOSITE = _f("tfail", "model", "cidmu", "cideta", "d_film")
_SINGLE_SURFACE_TIED = _f("close")
_TIED_WELD = _f("temp", "close", "hclose", "ntprm", "nmhis", "nstwh", "nmtwh", "time")
_CONSTRAINT = _f("kpf")
_DRAWBEAD = _f("lcidrf", "lcidnf", "dbdth", "dfscl", "numint", "dbpid", "eloff", "nbead")
_DRAWBEAD_BENDING = _f("epm", "epscale", "ending")
_DRAWBEAD_INITIALIZE = _f("lceps", "tscale", "lceps2", "offset")
_DRAWBEAD_BEAD = _f("point1", "point2", "width", "effhgt")
_ERODING = _f("isym_eroding", "erosop", "iadj")
_INTERFERENCE = _f("lcid1", "lcid2")
_RIGID = _f("lcid", "fcm", "us", "unused_r4", "lcdc", "dsf", "unlcid")
_TIEBREAK_NODES = _f("nflf", "sflf", "nen", "mes")
_TIEBREAK_SURFACE = _f("nfls", "sfls", "tblcid", "thkoff")
_CONTRACTION_JOINT = _f("mtcj", "alpha", "beta", "tsvx", "tsvy", "tsvz")
_THERMAL = _f("k", "frad", "h0", "lmin", "lmax", "ftosa", "bc_flg", "algo")
_THERMAL_FRICTION = _f("lcfst", "lcfdt", "formula", "a", "b", "c", "d", "lch")
_ORTHO_FRICTION = (
    _f("fs1_sa", "fd1_sa", "dc1_sa", "vc1_sa", "lc1_sa", "oacs_sa", "lcfsa", "lcpsa"),
    _f("fs2_sa", "fd2_sa", "dc2_sa", "vc2_sa", "lc2_sa"),
    _f("fs1_sb", "fd1_sb", "dc1_sb", "vc1_sb", "lc1_sb", "oacs_sb", "lcfsb", "lcpsb"),
    _f("fs2_sb", "fd2_sb", "dc2_sb", "vc2_sb", "lc2_sb"),
)


def _numbered_cards(prefix: str, count) -> list[Card]:
    """``count`` user parameters, eight to a card (``prefix1`` ... ``prefixN``)."""
    try:
        count = int(count or 0)
    except (TypeError, ValueError):     # a &parameter: the count is not known
        return []
    count = abs(count)
    return [_f(*(f"{prefix}{i}" for i in range(start, min(start + 8, count + 1))))
            for start in range(1, count + 1, 8)]


def _as_int(value) -> int | None:
    """``value`` as an int when it is one (``11`` or ``11.0``), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _type_cards(tokens: tuple[str, ...], values: dict) -> list[Card]:
    """The type's own Card 4 (and the cards it brings), for ``values`` so far.

    ``tokens`` is the keyword name without ``*CONTACT_`` and without the
    ``ID`` / ``TITLE`` / ``MPP`` option tokens, split on ``_``."""
    name = "_".join(tokens)

    def has(*parts: str) -> bool:
        return all(part in tokens for part in parts)

    if has("TIEBREAK") and name.startswith("AUTOMATIC_"):
        if has("USER"):
            return list(_TIEBREAK_USER)
        cards = [_TIEBREAK]
        option = _as_int(values.get("option"))
        if option is not None and abs(option) in (9, 11) and has("DAMPING"):
            cards.append(_TIEBREAK_DAMPING)
        if option in (13, 14):
            cards += [_TIEBREAK_MODE_I, _TIEBREAK_MODE_II]
            param = values.get("param")
            if isinstance(param, (int, float)) and not isinstance(param, bool) and param < 0:
                cards.append(_TIEBREAK_RFILTF)      # PARAM < 0: a filter for the failure
        return cards
    if name.startswith("TIEBREAK_NODES_"):
        return [_TIEBREAK_NODES]
    if name.startswith("TIEBREAK_SURFACE_TO_SURFACE"):
        return [_TIEBREAK_SURFACE]
    if name.startswith("AUTOMATIC_SURFACE_TO_SURFACE") and (
            has("COMPOSITE") or has("LUBRICATION")):
        return [_COMPOSITE]
    if name.startswith("AUTOMATIC_SINGLE_SURFACE_TIED"):
        return [_SINGLE_SURFACE_TIED]
    if name.startswith("AUTOMATIC_SURFACE_TO_SURFACE") and "TIED_WELD" in name:
        cards = [_TIED_WELD]
        temp = values.get("temp")
        if isinstance(temp, (int, float)) and not isinstance(temp, bool) and temp < 0:
            cards += _numbered_cards("tprm", values.get("ntprm"))
        return cards
    if name.startswith(("CONSTRAINT_NODES_TO_SURFACE", "CONSTRAINT_SURFACE_TO_SURFACE")):
        return [_CONSTRAINT]
    if name.startswith("DRAWBEAD"):
        cards = [_DRAWBEAD]
        if has("BENDING"):
            cards.append(_DRAWBEAD_BENDING)
        if has("INITIALIZE"):
            cards.append(_DRAWBEAD_INITIALIZE)
        if values.get("nbead") not in (None, "", 0, 0.0):
            cards.append(_DRAWBEAD_BEAD)
        return cards
    if name.startswith("ERODING_"):
        return [_ERODING]
    if has("INTERFERENCE"):
        return [_INTERFERENCE]
    if name.startswith(("RIGID_NODES_TO_RIGID_BODY", "RIGID_BODY_ONE_WAY_TO_RIGID_BODY",
                        "RIGID_BODY_TWO_WAY_TO_RIGID_BODY")):
        return [_RIGID]
    if "CONTRACTION_JOINT" in name:
        return [_CONTRACTION_JOINT]
    return []


def _option_tokens(name: str) -> tuple[str, ...]:
    """The name's type and option tokens: without ``*CONTACT_`` and without the
    ``ID``, ``TITLE`` and ``MPP`` options, which bring no cards of this kind."""
    body = name.upper()
    if body.startswith("*CONTACT_"):
        body = body[len("*CONTACT_"):]
    return tuple(t for t in body.split("_") if t and t not in ("ID", "TITLE", "MPP"))


def type_cards(name: str, values: dict) -> list[Card]:
    """Every card a contact named ``name`` carries between Card 3 and Optional
    Card A, for the ``values`` read so far -- the type's Card 4 and what it
    brings, then the THERMAL cards, then the ORTHO_FRICTION cards (R16 Vol I,
    ``*CONTACT``). Some of them follow a value on an earlier one (a TIEBREAK's
    OPTION, a DRAWBEAD's NBEAD, a tied weld's NTPRM, THERMAL's FORMULA), so a
    reader asks again after each card it reads."""
    tokens = _option_tokens(name)
    joined = "_".join(tokens)
    cards = _type_cards(tokens, values)
    if "THERMAL" in tokens:
        cards.append(_THERMAL)
        if "THERMAL_FRICTION" in joined:
            cards.append(_THERMAL_FRICTION)
            formula = _as_int(values.get("formula"))
            if formula is not None and formula < 0:
                cards += _numbered_cards("uc", formula)
    if "ORTHO_FRICTION" in joined:
        cards += list(_ORTHO_FRICTION)
    return cards


#: The user parameters a tied weld (NTPRM) or a THERMAL_FRICTION formula
#: (-FORMULA) brings, eight to a card. Declared up to 64 so the unit catalog
#: and the field checks know the names; a count above that still reads (the
#: cards are made on demand), and its extra columns are unclassified.
_PARAMETER_LIMIT = 64

#: Every card :func:`type_cards` can return, for the field-name checks.
TYPE_CARDS: tuple[Card, ...] = (
    _TIEBREAK, _TIEBREAK_DAMPING, _TIEBREAK_MODE_I, _TIEBREAK_MODE_II, _TIEBREAK_RFILTF,
    *_TIEBREAK_USER,
    _COMPOSITE, _SINGLE_SURFACE_TIED, _TIED_WELD, _CONSTRAINT, _DRAWBEAD,
    _DRAWBEAD_BENDING, _DRAWBEAD_INITIALIZE, _DRAWBEAD_BEAD, _ERODING, _INTERFERENCE,
    _RIGID, _TIEBREAK_NODES, _TIEBREAK_SURFACE, _CONTRACTION_JOINT, _THERMAL,
    _THERMAL_FRICTION, *_ORTHO_FRICTION,
    *_numbered_cards("tprm", _PARAMETER_LIMIT), *_numbered_cards("uc", _PARAMETER_LIMIT),
)


#: The ``*CONTACT_*`` keywords that are *not* contact interfaces. Each has its
#: own cards -- ``*CONTACT_INTERIOR`` a list of part-set ids, ``*CONTACT_1D``
#: rebar slide lines, ``*CONTACT_ENTITY`` a geometric entity, and so on -- and
#: shares nothing with the three standard cards but the first nine characters
#: of its name. Prefixes rather than exact names so the ``_ID`` / ``_TITLE`` /
#: ``_SET`` spellings and the sub-families (``*CONTACT_2D_...``,
#: ``*CONTACT_GEBOD_...``) come with them; the registry gives the longest
#: matching family the keyword, so each of these wins over ``*CONTACT_``.
_NOT_AN_INTERFACE = (
    "*CONTACT_1D",                  # rebar slide lines
    "*CONTACT_2D_",                 # the whole 2D family
    "*CONTACT_ADD_WEAR",            # a wear model added to an interface
    "*CONTACT_AUTO_MOVE",           # move a surface before the run
    "*CONTACT_COUPLING",            # the MADYMO coupling surface
    "*CONTACT_ENTITY",              # an analytic geometric entity
    "*CONTACT_EXCLUDE_INTERACTION", # segment pairs excluded from an interface
    "*CONTACT_GEBOD",               # GEBOD dummy segments
    "*CONTACT_GUIDED_CABLE",        # 1D elements guided along a node set
    "*CONTACT_INTERIOR",            # part-set ids, for solids that may invert
    "*CONTACT_RIGID_SURFACE",       # a road surface
    "*CONTACT_SPG",                 # SPG particle contact
)


def _maxpar_default(values: dict, name: str):
    """MAXPAR's default by contact option -- R16 Vol I p. 11-90: "If zero, MAXPAR
    defaults to 1.025 for most contact options. The exceptions to this are listed in
    the table below" (the table, spelled out here). ``None`` for the options the
    table does not list (1.025, the static default)."""
    n = values.get("$name", "")
    constrained = "CONSTRAINED_OFFSET" in n
    offset = constrained or "_OFFSET" in n
    if "AUTOMATIC_GENERAL" in n:
        return 1.1
    if "SINGLE_EDGE" in n:
        return 1.3
    if "SPOTWELD" in n:
        if "BEAM_OFFSET" in n:
            return 1.05
        return 1.006 if constrained or "WITH_TORSION" in n else None
    if "TIED_NODES_TO_SURFACE" in n or "TIED_SURFACE_TO_SURFACE" in n:
        return 1.006 if offset else 1.07
    if "TIED_SHELL_EDGE_TO_SURFACE" in n:
        if "BEAM_OFFSET" in n:
            return 1.05
        return 1.006 if offset else None
    return None


@register_family("*CONTACT_")
class ContactKeyword(FieldAccess, Keyword):
    """``*CONTACT_*`` -- three standard cards, with verbatim extra cards preserved.

    Attributes
    ----------
    values : dict
        Parsed fields of the three standard cards and of the optional cards
        read. Each field is also an attribute (``cnt.fs``, ``cnt.dt``), an
        item (``cnt["dt"]``, the only way to reach ``2dbinr``) and a
        :meth:`get` key. Setting a field of an optional card -- by any of
        these routes, or in ``values`` directly -- makes :meth:`write` emit
        that card, with blank cards before it (they are positional).
    title : str or None
        Heading from the ``_ID`` / ``_TITLE`` option.
    cid : int or None
        Contact id from the ``_ID`` option.
    mpp : list of str
        The ``_MPP`` option card(s), preserved verbatim (before the standard cards).
    extra : list of str
        Any further (optional) cards, preserved verbatim.
    """
    #: The MPP option cards and the optional/extra cards are kept as text, in card order.
    compare_collections = {"mpp": "position", "extra": "position"}

    # Optional Card C, R16 Vol I p. 11-105 (Default row: IGAP 1, IGNORE 0, DPRFAC/DTSTIF/
    # MPAR1 0.0, MPAR2 0.0, EDGEK 0.0, FLANGL 0.0, CID_RCF 0). The extractor cannot
    # read this card (a column header printed over two lines).
    compare_default_rules = {"maxpar": _maxpar_default}
    compare_defaults = {"igap": 1, "ignore": 0, "dprfac": 0.0, "dtstif": 0.0,
                        "edgek": 0.0, "flangl": 0.0, "cid_rcf": 0}
    # DT = 0.0 means the default death time, 1e20: the contact stays active.
    compare_zero_means_default = ("dt",)

    keyword = "*CONTACT"
    #: The contact's own id (an ``_ID`` contact), and what the comparison pairs by.
    #: The id registry lists it as a kind of its own (``ids.CONTACT``): friction
    #: scaling and force sensors refer to it.
    identity_fields = ("cid",)
    CARDS = _CARDS
    OPTIONAL_CARDS = _OPTIONAL_CARDS
    #: The cards some types carry between Card 3 and Optional Card A; which of
    #: them a given contact has is :meth:`type_cards`.
    TYPE_CARDS = TYPE_CARDS

    def __init__(self, name, values, title=None, cid=None, extra=None, mpp=None,
                 optional: int = 0, typed: int | None = None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.title = title
        self.cid = cid
        self.mpp = list(mpp or [])
        #: How many of :data:`_OPTIONAL_CARDS` the deck carried. Written back
        #: unchanged: the cards are positional, so one fewer would make every
        #: option after it into a different one.
        self.optional = int(optional)
        #: How many of the type's own cards (:func:`type_cards`) the deck
        #: carried, or None for a contact made in code (all of them are
        #: written). Fewer than the type asks for only when the block ended
        #: early; such a block is written back as short as it was read.
        self.typed = typed
        self.extra = extra if isinstance(extra, Cards) else Cards.parse(extra or [])

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def __setitem__(self, key: str, value: object) -> None:
        self.values[key] = value

    def get(self, key: str, default: object = None) -> object:
        return self.values.get(key, default)

    @classmethod
    def active_cards(cls, values: dict, name: str = "") -> list:
        """The cards an editor shows for ``values``: the three a contact
        always has, then the optional cards (A, B, C ...) up to the last that
        holds a value other than zero, and one more to fill in -- Card A alone
        while they are all empty. What is written is not this: a card the deck
        carried is written back, zeros and all, as the cards are positional."""
        last = max((k for k, card in enumerate(cls.OPTIONAL_CARDS)
                    if _card_says_something(card, values)), default=-1)
        return (list(cls.CARDS) + type_cards(name, values)
                + list(cls.OPTIONAL_CARDS[:last + 2]))

    @classmethod
    def controlling_fields(cls) -> set[str]:
        """Every optional card's fields (a value given there brings the next
        card), and the type-card fields that decide which cards follow them."""
        return ({f.name for card in cls.OPTIONAL_CARDS for f in card.fields}
                | {"option", "nbead", "temp", "ntprm", "formula"})

    def _optional_count(self) -> int:
        """How many optional cards :meth:`write` emits: the ones read, or more
        when a field of a later card has been given a value."""
        needed = 0
        for index, card in enumerate(self.OPTIONAL_CARDS, start=1):
            if any(self.values.get(f.name) is not None for f in card.fields):
                needed = index
        return max(self.optional, needed)

    def type_cards(self) -> list[Card]:
        """The cards this contact's type carries between Card 3 and Optional
        Card A, for its current values (see :func:`type_cards`)."""
        return type_cards(self.name, self.values)

    def _type_cards_written(self) -> list[Card]:
        """What :meth:`write` emits of :meth:`type_cards`: all of them, unless
        the block was read short and nothing followed (a truncated deck is
        written back as it was, not padded with blank mandatory cards)."""
        cards = self.type_cards()
        if (self.typed is not None and self.typed < len(cards)
                and not self._optional_count() and not self.extra.write()):
            return cards[:self.typed]
        return cards

    @property
    def is_mpp(self) -> bool:
        """True when the ``_MPP`` option is present."""
        return "_MPP" in self.name.upper()

    @staticmethod
    def _has_id_option(name: str) -> bool:
        """Whether the ``_ID`` option appears anywhere in the keyword name.

        LS-DYNA accepts the option tokens in any order, so ``_ID`` may sit in
        the middle of the name (``..._ID_BEAM_OFFSET_MPP``) rather than at the
        end. The token is matched exactly (split on ``_``) so it is not confused
        with a base type that merely contains the letters (``RIGID``, ``SLIDING``).
        """
        return "ID" in name.upper().split("_")

    @property
    def canonical_name(self) -> str:
        """The name with ``_ID`` last, as :meth:`write` emits it."""
        return self._id_last(self.name) if self._has_id_option(self.name) else self.name

    @staticmethod
    def _id_last(name: str) -> str:
        """The keyword name with the ``_ID`` option moved to the end."""
        kept = [token for token in name.split("_") if token.upper() != "ID"]
        return "_".join(kept) + "_ID"

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        # Interior blank lines are kept: to LS-DYNA a blank line *is* a card,
        # and the manual says so outright ("Optional Card A may be a blank
        # card"). Dropped, a blank Card A would make Card B into Card A and
        # every option after it into a different one -- silently, because a
        # contact card of the wrong kind is still a contact card. Only
        # comments and a trailing run of blanks go, as they do for materials.
        data = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        while data and not data[-1].strip():
            data.pop()
        up = name.upper()
        index = 0
        title = None
        cid = None
        if cls._has_id_option(name):
            line = data[index] if index < len(data) else ""
            cid_text = line[:10].strip()
            cid = int(cid_text) if cid_text else None
            title = line[10:].rstrip()
            index += 1
        elif up.endswith("_TITLE"):
            title = data[index].rstrip() if index < len(data) else ""
            index += 1
        # _MPP option: MPP Card 1, then MPP Card 2 only if its first column is '&'.
        mpp: list[str] = []
        if "_MPP" in up and index < len(data):
            mpp.append(data[index])
            index += 1
            if index < len(data) and data[index].startswith("&"):
                mpp.append(data[index])
                index += 1
        values: dict[str, object] = {}
        for card in cls.CARDS:
            line = data[index] if index < len(data) else ""
            values.update(card.parse(line))
            index += 1
        # The type's own cards, asked for again after each one: a card may
        # follow a value on the card before it.
        typed = 0
        while index < len(data):
            cards = type_cards(name, values)
            if typed >= len(cards):
                break
            values.update(cards[typed].parse(data[index]))
            index += 1
            typed += 1
        optional = 0
        for card in cls.OPTIONAL_CARDS:
            if index >= len(data):
                break
            values.update(card.parse(data[index]))
            index += 1
            optional += 1
        return cls(name, values, title, cid, data[index:], mpp, optional, typed)

    def write(self) -> list[str]:
        # The _ID option is written at the end of the keyword name regardless of
        # where it appeared on input (LS-DYNA treats option order as free).
        if self._has_id_option(self.name):
            lines = [self._id_last(self.name)]
            cid = "" if self.cid is None else f"{self.cid:10d}"
            lines.append(f"{cid}{self.title or ''}".rstrip())
            note_lines(lines[-1:], (Field("cid", int, 10), Field("heading", str, 70)))
        else:
            lines = [self.name]
            if self.title is not None:
                lines.append(self.title)
        lines.extend(self.mpp)
        for card in self.CARDS:
            lines.append(card.format(self.values))
        for card in self._type_cards_written():
            lines.append(card.format(self.values))
        for card in self.OPTIONAL_CARDS[:self._optional_count()]:
            lines.append(card.format(self.values))
        lines.extend(self.extra.write())
        return lines


def _verbatim_contacts(cls):
    """Register *cls* for every prefix in :data:`_NOT_AN_INTERFACE`."""
    for prefix in _NOT_AN_INTERFACE:
        register_family(prefix)(cls)
    return cls


@_verbatim_contacts
class ContactVerbatimKeyword(RawBlockKeyword):
    """A ``*CONTACT_*`` keyword that is not a contact interface, kept as text.

    ``*CONTACT_`` is a family of hundreds of interface types that share three
    cards, which is why one class reads them all -- but a dozen keywords in the
    chapter are not interfaces at all and share only the prefix.
    ``*CONTACT_INTERIOR`` is the plainest case: its cards are part-set ids,
    "define as many cards as necessary", and read as an interface its second
    card of ids landed in FS, FD, DC, VC, BT and DT. That is not only the wrong
    names -- the values are then written back as reals, renumbered as the
    surface ids they are not, and *converted*, because the unit catalog knows
    what a contact's DC and BT are and had no reason to doubt the keyword. A
    kg-mm-ms to t-mm-s conversion turned part-set 207 into 0.207 and reported
    the deck fully converted.

    So these are kept verbatim: read as text, written back exactly, and named
    by nothing that claims to understand them. Modelling one properly is a
    matter of writing its class and taking its prefix out of
    :data:`_NOT_AN_INTERFACE`; until then the deck comes through unchanged,
    which is the one thing a parser owes a keyword it cannot read.

    ``OPAQUE_VALUES`` says the second thing it owes: several of these hold real
    quantities -- ``*CONTACT_ENTITY``'s geometry is lengths, ``*CONTACT_1D``'s
    SIGC a stress -- so a unit conversion names the block as unread instead of
    walking past a keyword with no fields and calling the deck complete.
    """

    OPAQUE_VALUES = True
