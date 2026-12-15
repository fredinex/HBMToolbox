"""The ``*CONSTRAINED_*`` keywords.

Implemented: ``*CONSTRAINED_NODAL_RIGID_BODY`` (+ ``_SPC`` / ``_INERTIA``),
``*CONSTRAINED_EXTRA_NODES_NODE`` / ``_SET``, ``*CONSTRAINED_RIGID_BODIES`` / ``_SET``, and
``*CONSTRAINED_JOINT_*`` (+ ``_ID``; the common joint subtypes share one card layout).
The ``_TITLE`` option is supported except for ``*CONSTRAINED_RIGID_BODIES``, which has
none.
"""

from __future__ import annotations

from ..core.card import Card, note_lines, tracing
from ..core.cards import Cards
from ..core.field import Field
from ..core.keyword import Keyword
from ..core.registry import register, register_family
from ..core.structured import CardKeyword


@register
class ConstrainedNodalRigidBodyKeyword(CardKeyword):
    """``*CONSTRAINED_NODAL_RIGID_BODY`` -- rigid body from a node set.

    ``_SPC`` adds a card that holds the body's centre of mass (CMO, CON1, CON2);
    ``_INERTIA`` three that give its mass and inertia instead of the nodes' (XC .. NOPT,
    IXX .. IZZ, VTX .. VRZ). One or the other, each with ``_TITLE``. A block whose lines
    do not divide into whole bodies is read as one body, the lines past its cards kept
    verbatim in :attr:`extra`.
    """

    keyword = "*CONSTRAINED_NODAL_RIGID_BODY"
    #: Lines past the cards, kept verbatim, in card order.
    compare_collections = {"extra": "position"}
    HAS_TITLE_OPTION = True
    OPTIONS = ("_SPC", "_INERTIA")
    SPC_CARD = Card(Field("cmo", float, 10), Field("con1", int, 10), Field("con2", int, 10))
    INERTIA_CARDS = [
        Card(Field("xc", float, 10), Field("yc", float, 10), Field("zc", float, 10),
             Field("tm", float, 10), Field("nopt", int, 10)),
        Card(*(Field(n, float, 10) for n in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))),
        Card(*(Field(n, float, 10) for n in ("vtx", "vty", "vtz", "vrx", "vry", "vrz"))),
    ]
    CARDS = [
        Card(
            Field("pid", int, 10),
            Field("cid", int, 10),
            Field("nsid", int, 10),
            Field("pnode", int, 10),
            Field("iprt", int, 10),
            Field("drflag", int, 10),
            Field("rrflag", int, 10),
        )
    ]

    def __init__(self, name, values, title=None, extra=None) -> None:
        super().__init__(name, values, title)
        #: Lines past the cards, kept as they were.
        self.extra = list(extra or [])

    @classmethod
    def options_supported(cls, name: str) -> bool:
        upper = name.upper()
        return not ("_SPC" in upper and "_INERTIA" in upper)

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        upper = name.upper()
        return [*cls.CARDS, *([cls.SPC_CARD] if "_SPC" in upper else []),
                *(cls.INERTIA_CARDS if "_INERTIA" in upper else [])]

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """The options a card editor toggles, each adding cards."""
        return list(cls.OPTIONS)

    @classmethod
    def active_cards(cls, values, name: str) -> list[Card]:
        return cls._cards_for(name)

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        per = name.upper().endswith("_TITLE") + len(cls._cards_for(name))
        if data and len(data) % per:
            body = cls.from_block(keyword_line, name, data[:per])
            body.extra = [ln.rstrip("\n") for ln in data[per:]]
            return [body]
        return super().read_block(keyword_line, name, body_lines)

    def write(self) -> list[str]:
        return [*super().write(), *self.extra]


@register
class ConstrainedExtraNodesNodeKeyword(CardKeyword):
    """``*CONSTRAINED_EXTRA_NODES_NODE`` -- add a node to a rigid body."""

    keyword = "*CONSTRAINED_EXTRA_NODES_NODE"
    #: PID names the rigid body the node joins; many keywords share it.
    identity_fields = ()
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(Field("pid", int, 10), Field("nid", int, 10), Field("iflag", int, 10))
    ]


@register
class ConstrainedExtraNodesSetKeyword(CardKeyword):
    """``*CONSTRAINED_EXTRA_NODES_SET`` -- add a node set to a rigid body."""

    keyword = "*CONSTRAINED_EXTRA_NODES_SET"
    identity_fields = ()
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(Field("pid", int, 10), Field("nsid", int, 10), Field("iflag", int, 10))
    ]


@register
class ConstrainedRigidBodiesKeyword(CardKeyword):
    """``*CONSTRAINED_RIGID_BODIES`` (+ ``_SET``) -- merge rigid bodies.

    Each line merges a constrained rigid body ``PIDC`` into a lead rigid body
    ``PIDL``; several merges are usually listed under one keyword. For the
    ``_SET`` option ``PIDC`` is a part-set id (see ``*SET_PART``). No ``_TITLE``.
    """

    keyword = "*CONSTRAINED_RIGID_BODIES"
    aliases = ["*CONSTRAINED_RIGID_BODIES_SET"]
    CARDS = [
        Card(Field("pidl", int, 10), Field("pidc", int, 10), Field("iflag", int, 10))
    ]

    @property
    def is_set(self) -> bool:
        """True when ``PIDC`` refers to a part set (the ``_SET`` option)."""
        return "_SET" in self.name.upper()


@register
class ConstrainedJointKeyword(CardKeyword):
    """``*CONSTRAINED_JOINT_*`` -- joints sharing the N1..N6, RPS, DAMP card.

    ``_ID`` puts a card before it: JID, the id a ``*CONSTRAINED_JOINT_STIFFNESS`` names the
    joint by, and HEADING. (``_LOCAL`` and ``_FAILURE`` are not modelled: such a joint is
    kept verbatim.)
    """

    keyword = "*CONSTRAINED_JOINT_SPHERICAL"
    aliases = [
        "*CONSTRAINED_JOINT_REVOLUTE",
        "*CONSTRAINED_JOINT_CYLINDRICAL",
        "*CONSTRAINED_JOINT_PLANAR",
        "*CONSTRAINED_JOINT_UNIVERSAL",
        "*CONSTRAINED_JOINT_TRANSLATIONAL",
        "*CONSTRAINED_JOINT_LOCKING",
    ]
    HAS_TITLE_OPTION = True
    OPTIONS = ("_ID",)
    ID_CARD = Card(Field("jid", int, 10), Field("heading", str, 70))
    CARDS = [
        Card(
            Field("n1", int, 10),
            Field("n2", int, 10),
            Field("n3", int, 10),
            Field("n4", int, 10),
            Field("n5", int, 10),
            Field("n6", int, 10),
            Field("rps", float, 10),
            Field("damp", float, 10),
        )
    ]

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        return [cls.ID_CARD, *cls.CARDS] if cls.is_id_name(name) else cls.CARDS

    @staticmethod
    def is_id_name(name: str) -> bool:
        return name.upper().removesuffix("_TITLE").endswith("_ID")

    @property
    def is_id(self) -> bool:
        """True with the ``_ID`` option: the joint has an id (JID)."""
        return self.is_id_name(self.name)

    @classmethod
    def option_suffixes(cls) -> list[str]:
        return list(cls.OPTIONS)

    @classmethod
    def active_cards(cls, values, name: str) -> list[Card]:
        return cls._cards_for(name)


@register
class ConstrainedInterpolationKeyword(Keyword):
    """``*CONSTRAINED_INTERPOLATION`` (+ ``_LOCAL``) -- interpolation constraint.

    Card 1 (``ICID, DNID, DDOF, CIDD, ITYP, IDNSW, FGM``) is parsed; the
    independent-node cards that follow (Card 2 ``INID, IDOF, TWGHTX ..
    RWGHTZ``, with ``_LOCAL`` each paired with a Card 3 ``CIDI``) vary in number
    and are kept as typed tokens in :attr:`extra`; :attr:`independent` reads and
    writes them as named records. ITYP = 1 makes INID a node set.
    """
    #: The independent-node cards (varying in number) are kept as tokens, in card order.
    compare_collections = {"extra": "position"}

    keyword = "*CONSTRAINED_INTERPOLATION"
    aliases = ["*CONSTRAINED_INTERPOLATION_LOCAL"]
    CARD1 = Card(
        Field("icid", int, 10),
        Field("dnid", int, 10),
        Field("ddof", int, 10),
        Field("cidd", int, 10),
        Field("ityp", int, 10),
        Field("idnsw", int, 10),
        Field("fgm", int, 10),
    )

    def __init__(self, name, values, extra=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.extra = extra if isinstance(extra, Cards) else Cards.parse(extra or [])

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    @property
    def is_local(self) -> bool:
        """True when the ``_LOCAL`` option is present."""
        return "_LOCAL" in self.name.upper()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        values = cls.CARD1.parse(data[0]) if data else cls.CARD1.parse("")
        return cls(name, values, data[1:])

    def write(self) -> list[str]:
        card1 = self.CARD1.format(self.values)          # noted first, as written
        extra = self.extra.write()
        if tracing() is not None:           # the independent-node cards' columns
            step = 2 if self.is_local else 1
            for i, line in enumerate(extra):
                names = self.INDEPENDENT_FIELDS if i % step == 0 else self.LOCAL_FIELDS
                note_lines([line], [Field(n, int if n in ("inid", "idof", "cidi") else float, 10)
                                    for n in names])
        return [self.name, card1, *extra]

    #: The columns of an independent-node card (Card 2), and of the local-system
    #: card that follows each with the ``_LOCAL`` option (Card 3).
    INDEPENDENT_FIELDS = ("inid", "idof", "twghtx", "twghty", "twghtz",
                          "rwghtx", "rwghty", "rwghtz")
    LOCAL_FIELDS = ("cidi",)

    @property
    def node_sets(self) -> bool:
        """True when INID names node sets (ITYP = 1), not nodes."""
        return self.values.get("ityp") == 1

    @property
    def independent(self) -> list[dict]:
        """The independent-node cards, one dict each: ``inid``, ``idof``, the six
        weights and -- with ``_LOCAL`` -- the paired card's ``cidi``. A blank
        column is ``None`` (LS-DYNA's default applies)."""
        rows = self.extra.rows
        fields = self.INDEPENDENT_FIELDS
        out = []
        step = 2 if self.is_local else 1
        for index in range(0, len(rows), step):
            row = rows[index]
            record = {f: (row[i] if i < len(row) else None) for i, f in enumerate(fields)}
            if self.is_local:
                local = rows[index + 1] if index + 1 < len(rows) else []
                record["cidi"] = local[0] if local else None
            out.append(record)
        return out

    @independent.setter
    def independent(self, records) -> None:
        rows = []
        for record in records:
            row = [record.get(f) for f in self.INDEPENDENT_FIELDS]
            while row and row[-1] is None:
                row.pop()
            rows.append(row)
            if self.is_local:
                # A blank card would be read as no card at all and pair the next
                # node with this one's system: 0 (the global system) instead.
                cidi = record.get("cidi")
                rows.append([0 if cidi is None else cidi])
        self.extra = Cards(rows)


def _i(*names: str) -> list[Field]:
    return [Field(n, int, 10) for n in names]


def _f(*names: str) -> list[Field]:
    return [Field(n, float, 10) for n in names]


@register_family("*CONSTRAINED_JOINT_STIFFNESS_")
class ConstrainedJointStiffnessKeyword(Keyword):
    """``*CONSTRAINED_JOINT_STIFFNESS_*`` -- joint stiffness (all subtypes).

    Card 1 (``JSID, PIDA, PIDB, CIDA, CIDB, JID, RPS``) plus the three
    subtype-specific stiffness cards are fully field-modelled: the load-curve /
    elastic-stiffness / stop-angle fields of the ``FLEXION-TORSION``,
    ``GENERALIZED``, ``TRANSLATIONAL`` and ``CYLINDRICAL`` options are exposed by
    name (``kw["lcidph"]`` ...). Trailing all-blank stiffness cards are omitted on
    write; any further unrecognised lines are preserved in :attr:`extra`. Supports
    the ``_TITLE`` option.
    """
    compare_collections = {"extra": "position"}

    keyword = "*CONSTRAINED_JOINT_STIFFNESS"
    HAS_TITLE_OPTION = True
    CARD1 = Card(*_i("jsid", "pida", "pidb", "cida", "cidb", "jid"),
                 Field("rps", float, 10))

    #: subtype -> the three stiffness cards (blank columns are reserved gaps).
    STIFFNESS_CARDS = {
        "FLEXION-TORSION": [
            Card(*_i("lcidal", "lcidg", "lcidbt", "dlcidal", "dlcidg", "dlcidbt")),
            Card(*_f("esal", "fmal", "esbt", "fmbt")),
            Card(*_f("saal", "nsabt", "psabt")),
        ],
        "GENERALIZED": [
            Card(*_i("lcidph", "lcidt", "lcidps", "dlcidph", "dlcidt", "dlcidps")),
            Card(*_f("esph", "fmph", "est", "fmt", "esps", "fmps")),
            Card(*_f("nsaph", "psaph", "nsat", "psat", "nsaps", "psaps")),
        ],
        "TRANSLATIONAL": [
            Card(*_i("lcidx", "lcidy", "lcidz", "dlcidx", "dlcidy", "dlcidz")),
            Card(*_f("esx", "ffx", "esy", "ffy", "esz", "ffz")),
            Card(*_f("nsdx", "psdx", "nsdy", "psdy", "nsdz", "psdz", "fs", "fd")),
        ],
        "CYLINDRICAL": [
            Card(Field("lcidr", int, 10), Field("_g0", int, 10),
                 *_i("lcidz", "dlcidr", "dlcidp", "dlcidz", "lcidt", "dlcidt")),
            Card(*_f("esr", "ffr"), Field("_g1", float, 10), Field("_g2", float, 10),
                 *_f("esz", "ffz", "rad1", "rad2")),
            Card(Field("_g3", float, 10), Field("psdr", float, 10),
                 Field("_g4", float, 10), Field("_g5", float, 10),
                 *_f("nsdz", "psdz", "fs", "fd")),
        ],
    }

    def __init__(self, name, values, title=None, extra=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.title = title
        self.extra = extra if isinstance(extra, Cards) else Cards.parse(extra or [])

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def __setitem__(self, key: str, value: object) -> None:
        self.values[key] = value

    def get(self, key: str, default: object = None) -> object:
        """The field's value, or ``default`` -- a card this subtype does not have
        carries no such field at all, so a reader that only wants one asks with this
        rather than knowing the subtype first."""
        return self.values.get(key, default)

    @property
    def subtype(self) -> str:
        """The option after ``*CONSTRAINED_JOINT_STIFFNESS_`` (e.g. ``GENERALIZED``)."""
        base = self.name.upper()
        if base.endswith("_TITLE"):
            base = base[:-6]
        return base[len("*CONSTRAINED_JOINT_STIFFNESS_"):]

    @classmethod
    def active_cards(cls, values, name: str) -> list[Card]:
        """The cards a joint stiffness named ``name`` has: card 1 and the
        three stiffness cards of its option (what a card editor shows)."""
        return [cls.CARD1, *cls._stiffness_cards(name)]

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """No option adds a card; the forms are names of their own
        (:meth:`variants`)."""
        return []

    @classmethod
    def variants(cls) -> list[str]:
        """The four forms, ``*CONSTRAINED_JOINT_STIFFNESS_<option>``."""
        return [cls.keyword + "_" + option for option in cls.STIFFNESS_CARDS]

    @classmethod
    def _stiffness_cards(cls, name: str) -> list[Card]:
        base = name.upper()
        if base.endswith("_TITLE"):
            base = base[:-6]
        return cls.STIFFNESS_CARDS.get(base[len("*CONSTRAINED_JOINT_STIFFNESS_"):], [])

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        # Keep interior blank lines so the positional card walk stays aligned: a
        # stiffness card may legitimately be blank (e.g. GENERALIZED card 2b.2
        # unused while 2b.3 carries the stop angles NSAPH/PSAPH/...). Only drop
        # comments and a trailing blank run.
        data = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        while data and not data[-1].strip():
            data.pop()
        index = 0
        title = None
        if name.upper().endswith("_TITLE"):
            title = data[index].rstrip() if data else ""
            index += 1
        values = cls.CARD1.parse(data[index]) if index < len(data) else cls.CARD1.parse("")
        index += 1
        for card in cls._stiffness_cards(name):
            line = data[index] if index < len(data) else ""
            values.update(card.parse(line))
            index += 1
        return cls(name, values, title, data[index:])

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.CARD1.format(self.values))
        cards = [card.format(self.values) for card in self._stiffness_cards(self.name)]
        last = max((i for i, line in enumerate(cards) if line), default=-1)
        lines.extend(cards[:last + 1])          # drop trailing all-blank cards
        lines.extend(self.extra.write())
        return lines


@register
class ConstrainedSpotweldKeyword(Keyword):
    """``*CONSTRAINED_SPOTWELD`` -- a massless rigid/deformable spot weld.

    Card 1 ties two nodes (N1, N2) with optional brittle-failure resultants
    (SN, SS, N, M), a failure time (TF) and rupture strain (EP). The ``_ID``
    option prepends a weld-id card (WID); the ``_FILTERED_FORCE`` option appends a
    force-filtering card (NF, TW). Option order in the name is arbitrary. Values
    are addressed with ``kw["n1"]`` etc.
    """

    keyword = "*CONSTRAINED_SPOTWELD"
    aliases = ["*CONSTRAINED_SPOTWELD_ID", "*CONSTRAINED_SPOTWELD_FILTERED_FORCE",
               "*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE",
               "*CONSTRAINED_SPOTWELD_FILTERED_FORCE_ID"]
    #: One weld per card set, however many the block holds -- and written back
    #: under one keyword line, which is how they arrive.
    GROUPABLE = True
    ID_CARD = Card(Field("wid", int, 10))
    CARD1 = Card(
        Field("n1", int, 10), Field("n2", int, 10), Field("sn", float, 10),
        Field("ss", float, 10), Field("n", float, 10), Field("m", float, 10),
        Field("tf", float, 10), Field("ep", float, 10))
    FILTER_CARD = Card(Field("nf", int, 10), Field("tw", float, 10))

    def __init__(self, name, values) -> None:
        super().__init__(name)
        self.values = dict(values)

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """The options a card editor toggles: each adds a card."""
        return ["_ID", "_FILTERED_FORCE"]

    @classmethod
    def active_cards(cls, values, name: str) -> list[Card]:
        """The cards a weld named ``name`` has, in the order they are written."""
        upper = name.upper()
        return ([cls.ID_CARD] if "_ID" in upper else []) + [cls.CARD1] + (
            [cls.FILTER_CARD] if "_FILTERED_FORCE" in upper else [])

    @property
    def is_id(self) -> bool:
        return "_ID" in self.name.upper()

    @property
    def is_filtered(self) -> bool:
        return "_FILTERED_FORCE" in self.name.upper()

    def __getitem__(self, key):
        return self.values[key]

    def get(self, key, default=None):
        return self.values.get(key, default)

    @classmethod
    def _cards_per_weld(cls, name: str) -> int:
        """How many lines one weld takes: card 1, plus each option's card."""
        upper = name.upper()
        return 1 + ("_ID" in upper) + ("_FILTERED_FORCE" in upper)

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """One weld per card set, for as many as the block holds.

        A spot weld is a nodal pair, and a deck has thousands of them -- LS-DYNA
        reads card sets until the next ``*``, and a pre-processor writes them
        under one keyword line. Read as a single weld, every one after the
        first was dropped on read and gone from the written deck, silently:
        nothing about a block of welds says how many there should have been.
        """
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        step = cls._cards_per_weld(name)
        if not data:
            return [cls.from_block(keyword_line, name, [])]
        return [cls.from_block(keyword_line, name, data[at:at + step])
                for at in range(0, len(data), step)]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        values: dict = {}
        upper = name.upper()
        if "_ID" in upper:
            values.update(cls.ID_CARD.parse(data[index] if index < len(data) else ""))
            index += 1
        values.update(cls.CARD1.parse(data[index] if index < len(data) else ""))
        index += 1
        if "_FILTERED_FORCE" in upper:
            values.update(cls.FILTER_CARD.parse(data[index] if index < len(data) else ""))
            index += 1
        return cls(name, values)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_id:
            lines.append(self.ID_CARD.format(self.values))
        lines.append(self.CARD1.format(self.values))
        if self.is_filtered:
            lines.append(self.FILTER_CARD.format(self.values))
        return lines
