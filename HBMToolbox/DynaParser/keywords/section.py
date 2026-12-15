"""The ``*SECTION_*`` keywords (10-column fields, ``_TITLE`` option supported).

Implemented: ``*SECTION_SOLID`` (one card, plus the ``_MISC`` option's COHTHK
card), ``*SECTION_SHELL`` (two cards, plus the ``_THERMAL`` option's ITHELFM card
and the ``_MISC`` option's THKSCL card), ``*SECTION_BEAM`` (card 1 + an
ELFORM-dependent card 2, plus card 3 for the warped beam ELFORM = 12),
``*SECTION_DISCRETE`` and ``*SECTION_SEATBELT``. The mesh-free options (``_EFG``,
``_SPG``, ``_XFEM``), the user-defined element cards (ELFORM 101-105) and the
rarer sections (``_FPD``, ``_ISPG``, ``_IGA_*``, ``_POINT_SOURCE``,
``_SOLID_PERI``, ``_BEAM_AISC``) are not modelled; they are kept verbatim.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, ParameterRef, number, whole
from ..core.registry import register
from ..core.structured import CardKeyword
from ..defaults.rules import same_as, when


class _LayeredSectionKeyword(CardKeyword):
    """A section whose ``ICOMP = 1`` form is followed by per-layer angle cards.

    ``*SECTION_SHELL`` and ``*SECTION_TSHELL`` share this: both give a material
    angle per through-thickness integration point when ICOMP is 1, eight to a
    card, and both default a blank NIP to 2. What differs is how many fixed
    cards come first, which is :attr:`CARDS`, so the reader below counts them
    rather than assuming two -- a block of these is split by *consuming* each
    definition, and a wrong count would run the split off into the next one.
    """

    # Angle card (ICOMP=1): up to eight material angles per card.
    ANGLE_CARD = Card(*[Field(f"b{i}", float, 10) for i in range(1, 9)])
    #: The cards the keyword options append, as ``(suffix, card)`` in the
    #: manual's card order -- whatever order the name carries them in. Empty when
    #: the section has no such option. Declared here rather than in the reader
    #: below so a subclass without one does not inherit a field it has no card
    #: for -- the unit catalog audits a class by the fields it declares.
    OPTION_CARDS: dict[str, list[Card]] = {}

    def __init__(self, name, values, title=None, angles=None) -> None:
        super().__init__(name, values, title)
        #: Material angles (one per integration point), when ICOMP = 1.
        self.angles = list(angles or [])

    @classmethod
    def _option_cards(cls, name: str) -> list[Card]:
        """The cards the options in ``name`` append, in card order."""
        upper = name.upper()
        return [card for suffix, cards in cls.OPTION_CARDS.items() if suffix in upper
                for card in cards]

    @property
    def is_misc(self) -> bool:
        """True when the ``_MISC`` option's card is present."""
        return "_MISC" in self.name.upper() and any(
            suffix == "_MISC" for suffix in self.OPTION_CARDS)

    @property
    def is_thermal(self) -> bool:
        """True when the ``_THERMAL`` option's card is present."""
        return "_THERMAL" in self.name.upper() and any(
            suffix == "_THERMAL" for suffix in self.OPTION_CARDS)

    @staticmethod
    def _effective_nip(values: dict) -> int:
        """Number of integration points. ``NIP`` of 0/blank means 2 (the LS-DYNA
        default for both shell kinds), which also governs how many angle values
        follow."""
        nip = whole(values.get("nip"))         # a &parameter resolved while read
        return nip if nip else 2

    @classmethod
    def _num_angle_cards(cls, values: dict) -> int:
        """Number of ICOMP=1 angle cards implied by ``ICOMP``/``NIP``."""
        if whole(values.get("icomp")) != 1:
            return 0
        return (cls._effective_nip(values) + 7) // 8

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        idx = 0
        title = None
        if cls.HAS_TITLE_OPTION and name.upper().endswith("_TITLE"):
            title = data[idx].rstrip() if idx < len(data) else ""
            idx += 1
        values: dict[str, object] = {}
        for card in cls.CARDS:          # however many the subclass declares
            values.update(card.parse(data[idx] if idx < len(data) else ""))
            idx += 1
        angles: list[object] = []
        ncards = cls._num_angle_cards(values)
        if ncards:
            for line in data[idx:idx + ncards]:
                parsed = cls.ANGLE_CARD.parse(line)
                angles.extend(parsed[f"b{i}"] for i in range(1, 9))
            angles = angles[:cls._effective_nip(values)]
            idx += ncards
        for card in cls._option_cards(name):
            values.update(card.parse(data[idx] if idx < len(data) else ""))
            idx += 1
        return cls(name, values, title, angles)

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """Split a block into one section per definition (angle cards vary in
        length, so consume each definition by its own ICOMP/NIP)."""
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        if not data:
            return [cls.from_block(keyword_line, name, data)]
        wants_title = cls.HAS_TITLE_OPTION and name.upper().endswith("_TITLE")
        optional = len(cls._option_cards(name))
        out, i, n = [], 0, len(data)
        while i < n:
            start = i
            if wants_title:
                i += 1
            card1 = cls.CARDS[0].parse(data[i]) if i < n else {}
            i += len(cls.CARDS)
            i += cls._num_angle_cards(card1)
            i += optional
            i = max(i, start + 1)  # never stall
            out.append(cls.from_block(keyword_line, name, data[start:i]))
        return out

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        for card in self.CARDS:
            lines.append(card.format(self.values))
        for begin in range(0, len(self.angles), 8):
            chunk = self.angles[begin:begin + 8]
            lines.append(self.ANGLE_CARD.format(
                {f"b{j + 1}": chunk[j] for j in range(len(chunk))}))
        for card in self._option_cards(self.name):
            lines.append(card.format(self.values))
        return lines


@register
class SectionSolidKeyword(CardKeyword):
    """``*SECTION_SOLID`` (+ ``_MISC``) -- SECID, ELFORM, AET, COHOFF, GASKETT.

    ``COHOFF`` places the cohesive layer of formulations 20 and 22 between the
    faces it connects (-1 bottom, +1 top) and ``GASKETT`` is the gasket thickness
    that turns formulations 19-22 into gasket elements. The ``_MISC`` option
    appends one card holding ``COHTHK``, the cohesive thickness that supersedes
    the material's own.
    """

    keyword = "*SECTION_SOLID"
    #: The element family (``*ELEMENT_SOLID``) a part with this section is made of.
    element_family = "solid"
    OPTIONS = ("_MISC",)
    HAS_TITLE_OPTION = True
    # R16 Vol I p. 41-83, ELFORM: "EQ.1: Constant stress solid element: default element type."
    compare_defaults = {"elform": 1}
    # R16 Vol I p. 41-86, AET: "EQ.4: Pressure inflow/outflow (default for ELFORM 7)".
    compare_default_rules = {"aet": when("elform", (7,), 4)}
    #: The ``_MISC`` option's card: COHTHK, the cohesive thickness.
    MISC_CARD = Card(Field("cohthk", float, 10))
    OPTION_CARDS = {"_MISC": [MISC_CARD]}
    CARDS = [
        Card(
            Field("secid", int, 10),
            Field("elform", int, 10),
            Field("aet", int, 10),
            Field("_r3", float, 10, reserved=True),
            Field("_r4", float, 10, reserved=True),
            Field("_r5", float, 10, reserved=True),
            Field("cohoff", float, 10),
            Field("gaskett", float, 10),
        )
    ]

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        upper = name.upper()
        return [*cls.CARDS, *(card for suffix, cards in cls.OPTION_CARDS.items()
                              if suffix in upper for card in cards)]


@register
class SectionShellKeyword(_LayeredSectionKeyword):
    """``*SECTION_SHELL`` (+ ``_THERMAL`` / ``_MISC``) -- shell formulation + nodal-thickness card.

    When ``ICOMP = 1`` (composite/anisotropic layup), card 2 is followed by
    *angle cards* giving the material angle at each of the ``NIP`` integration
    points: ``ceil(NIP / 8)`` cards of up to eight values each. These are parsed
    into :attr:`angles` and written back.

    The ``_THERMAL`` option appends one card holding ``ITHELFM`` (the thermal
    shell formulation) and the ``_MISC`` option one holding ``THKSCL`` (thickness
    scale factor); both may be named, in either order, and are written in the
    manual's card order (thermal first).
    """
    #: One angle per integration point: the index is meaning.
    compare_collections = {"angles": "position"}

    keyword = "*SECTION_SHELL"
    #: The element family (``*ELEMENT_SHELL``) a part with this section is made of.
    element_family = "shell"
    OPTIONS = ("_THERMAL", "_MISC")
    HAS_TITLE_OPTION = True
    # Defaults that depend on other values:
    # * R16 Vol I p. 41-65 (Card 2 Default row): T2, T3, T4 default to ``T1``.
    # * R16 Vol I p. 41-64/41-65, NIP: "Through thickness integration for
    #   two-dimensional elements (options 12-15, 43, 44, 52 and 55 above) and
    #   cohesive shells (option +-29) is not meaningful; consequently, the
    #   default is 1 integration point." (the table's 2 is for the others).
    # * R16 Vol I p. 41-66, IDOF: "EQ.2: ... This option applies to and is the
    #   default for element types 25, 26 and 27."
    # R16 Vol I p. 41-64, NIP: "EQ.0.0: Set to 2 integration points for shell elements."
    compare_zero_means_default = ("nip",)
    compare_default_rules = {
        "t2": same_as("t1"), "t3": same_as("t1"), "t4": same_as("t1"),
        "nip": when("elform", (12, 13, 14, 15, 43, 44, 52, 55, 29, -29), 1),
        "idof": when("elform", (25, 26, 27), 2.0),
    }
    #: ``_THERMAL``: ITHELFM, the thermal shell formulation (card 4b); ``_MISC``:
    #: THKSCL, a thickness scale factor (card 4d).
    THERMAL_CARD = Card(Field("ithelfm", int, 10))
    MISC_CARD = Card(Field("thkscl", float, 10))
    OPTION_CARDS = {"_THERMAL": [THERMAL_CARD], "_MISC": [MISC_CARD]}
    CARDS = [
        Card(
            Field("secid", int, 10),
            Field("elform", int, 10),
            Field("shrf", float, 10),
            Field("nip", int, 10),
            Field("propt", float, 10),
            # QR is a quadrature rule when positive (2.0, 3.0) and an
            # *INTEGRATION_SHELL id when negative, so it is read as whichever
            # of the two the deck wrote rather than forced to a real.
            Field("qr", number, 10),
            Field("icomp", int, 10),
            Field("setyp", int, 10),
        ),
        Card(
            Field("t1", float, 10),
            Field("t2", float, 10),
            Field("t3", float, 10),
            Field("t4", float, 10),
            Field("nloc", float, 10),
            Field("marea", float, 10),
            Field("idof", float, 10),
            Field("edgset", int, 10),
        ),
    ]
@register
class SectionTshellKeyword(_LayeredSectionKeyword):
    """``*SECTION_TSHELL`` -- thick-shell formulation and through-thickness rule.

    One card, then the same ``ICOMP = 1`` angle cards ``*SECTION_SHELL`` has:
    NIP material angles, eight to a card. ``ELFORM`` is what decides whether the
    elements on this section behave as extruded thin shells (1, 2, 6) or as
    layered solids with a 3D stress update (3, 5, 7) -- which is why a thick
    shell is its own family rather than a solid that happens to be thin.

    ``QR`` is read as whichever of the two it was written as: a quadrature rule
    when positive, and an ``*INTEGRATION_SHELL`` id when negative ("LT.0.0:
    absolute value is specified rule number"), exactly as on a shell section.

    Examples
    --------
    >>> kw = SectionTshellKeyword.from_block("*SECTION_TSHELL", "*SECTION_TSHELL",
    ...     ["         5         2     0.833         5"])
    >>> kw["secid"], kw["elform"], kw["nip"], kw["shrf"]
    (5, 2, 5, 0.833)
    """
    compare_collections = {"angles": "position"}

    keyword = "*SECTION_TSHELL"
    #: The element family (``*ELEMENT_TSHELL``) a part with this section is made of.
    element_family = "tshell"
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("secid", int, 10),
            Field("elform", int, 10),
            Field("shrf", float, 10),
            Field("nip", int, 10),
            Field("propt", int, 10),
            # Negative means an *INTEGRATION_SHELL id; see the class docstring.
            Field("qr", number, 10),
            Field("icomp", int, 10),
            Field("tshear", int, 10),
        ),
    ]


@register
class SectionBeamKeyword(CardKeyword):
    """``*SECTION_BEAM`` -- beam / truss / discrete-beam / cable cross sections.

    Card 1 is universal (``SECID, ELFORM, SHRF, QR/IRID, CST, SCOOR, NSM,
    NAUPD``). Card 2 carries the cross-section data and its column meaning
    depends on ``ELFORM``:

    ====== ===================================================================
    ELFORM Card-2 columns
    ====== ===================================================================
    1, 11  TS1 TS2 TT1 TT2 NSLOC NTLOC ITORM (integrated beam thicknesses)
    4, 5   TS1 TS2 TT1 TT2
    7, 8   TS1 TS2
    9      TS1 TS2 TT1 TT2 PRINT ITOFF (spot-weld beam)
    3      A RAMPT STRESS (truss)
    2, 13  A ISS ITT J SA IST ITORM (resultant beam)
    12     A ISS ITT J SA IST ITORM, then card 3: YS ZS IYR IZR IRR IW IWR
    6      VOL INER CID CA OFFSET RRCON SRCON TRCON (discrete beam/cable)
    14     PR IOVPR IPRSTR (elbow beam)
    ====== ===================================================================

    A resultant beam (``ELFORM`` 2, 3 or 12) may instead be given a standard
    cross section: a card 2 whose first seven characters spell ``SECTION`` is
    ``STYPE D1 D2 D3 D4 D5 D6 ITORM`` (``STYPE`` such as ``SECTION_09``), and
    for ``ELFORM = 2`` it may be followed by an ``OPTCARD`` line (``OPTC ASA``).
    Such a card is read under those names and has no card 3.

    Card-2/3 columns are stored with their natural type preserved (an integer
    token round-trips as an integer, a real as a real). ``ELFORM = 6`` with
    ``*MAT_146`` reads ``DOFN1 DOFN2`` where the other materials read ``CA
    OFFSET``; a section cannot see the material, so those two columns are
    always read as ``CA`` and ``OFFSET``.
    """

    keyword = "*SECTION_BEAM"
    #: The element family (``*ELEMENT_BEAM``) a part with this section is made of.
    element_family = "beam"
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("secid", int, 10),
            Field("elform", int, 10),
            Field("shrf", float, 10),
            Field("qr", number, 10),
            Field("cst", number, 10),
            Field("scoor", number, 10),
            Field("nsm", float, 10),
            Field("naupd", int, 10),
        )
    ]
    # Card-2 column names by ELFORM (the resultant forms 2/12/13 share a layout).
    _CARD2_FIELDS: dict[int, tuple[str, ...]] = {
        1: ("ts1", "ts2", "tt1", "tt2", "nsloc", "ntloc", "itorm"),
        11: ("ts1", "ts2", "tt1", "tt2", "nsloc", "ntloc", "itorm"),
        4: ("ts1", "ts2", "tt1", "tt2"),
        5: ("ts1", "ts2", "tt1", "tt2"),
        7: ("ts1", "ts2"),
        8: ("ts1", "ts2"),
        9: ("ts1", "ts2", "tt1", "tt2", "print", "itoff"),
        3: ("a", "rampt", "stress"),
        2: ("a", "iss", "itt", "j", "sas", "ist", "itorm", "sat"),
        13: ("a", "iss", "itt", "j", "sas", "ist", "itorm", "sat"),
        12: ("a", "iss", "itt", "j", "sas", "ist", "itorm", "sat"),
        6: ("vol", "iner", "cid", "ca", "offset", "rrcon", "srcon", "trcon"),
        14: ("pr", "iovpr", "iprstr"),
    }
    # Generic fallback when ELFORM is unknown (preserves an arbitrary card 2).
    _CARD2_GENERIC = tuple(f"p{i}" for i in range(1, 9))
    # Card 3, present only for the warped beam (ELFORM = 12).
    _CARD3_FIELDS = ("ys", "zs", "iyr", "izr", "irr", "iw", "iwr")
    #: Card 2b: a standard cross section (ELFORM 2, 3, 12) -- ``STYPE`` text, the
    #: dimensions, ``ITORM``.
    SHAPE_CARD = Card(Field("stype", str, 10),
                      *[Field(f"d{i}", number, 10) for i in range(1, 7)],
                      Field("itorm", number, 10))
    #: Card 2b.1 (ELFORM 2, after card 2b): ``OPTC`` holds the text ``OPTCARD``.
    OPTCARD_CARD = Card(Field("optc", str, 10), Field("asa", number, 10))
    #: ELFORM values whose card 2 may be a standard cross section.
    _SHAPE_ELFORMS = (2, 3, 12)

    @staticmethod
    def _elform(values: dict) -> int | None:
        """ELFORM as an int (blank: the LS-DYNA default of 1). A ``&parameter``
        is resolved while the deck is read or written; one that does not
        resolve gives None -- card 2 is then kept in the generic layout rather
        than read as a Hughes-Liu beam's."""
        value = values.get("elform")
        resolved = whole(value)
        if resolved is None:
            return None if isinstance(value, ParameterRef) else 1
        return resolved

    @classmethod
    def _is_shape(cls, values: dict) -> bool:
        """Whether card 2 is a standard cross section (``STYPE`` is set)."""
        stype = values.get("stype")
        return (isinstance(stype, str) and bool(stype.strip())
                and cls._elform(values) in cls._SHAPE_ELFORMS)

    @classmethod
    def _card2(cls, values: dict) -> Card:
        if cls._is_shape(values):
            return cls.SHAPE_CARD
        names = cls._CARD2_FIELDS.get(cls._elform(values), cls._CARD2_GENERIC)
        return Card(*[Field(name, number, 10) for name in names])

    @classmethod
    def _has_optcard(cls, values: dict) -> bool:
        return (cls._is_shape(values) and cls._elform(values) == 2
                and bool(str(values.get("optc") or "").strip()))

    @classmethod
    def _has_card3(cls, values: dict) -> bool:
        return cls._elform(values) == 12 and not cls._is_shape(values)

    @classmethod
    def _card3(cls) -> Card:
        return Card(*[Field(name, number, 10) for name in cls._CARD3_FIELDS])

    @classmethod
    def _read_one(cls, data, idx, name):
        """One section from ``data[idx:]``: ``(keyword, index after it)``."""
        title = None
        if cls.HAS_TITLE_OPTION and name.upper().endswith("_TITLE"):
            title = data[idx].rstrip() if idx < len(data) else ""
            idx += 1
        values: dict[str, object] = {}
        values.update(cls.CARDS[0].parse(data[idx] if idx < len(data) else ""))
        idx += 1
        line = data[idx] if idx < len(data) else ""
        if (cls._elform(values) in cls._SHAPE_ELFORMS
                and line[:10].strip().upper().startswith("SECTION")):
            values.update(cls.SHAPE_CARD.parse(line))
            idx += 1
            if (cls._elform(values) == 2 and idx < len(data)
                    and data[idx][:10].strip().upper().startswith("OPTCARD")):
                values.update(cls.OPTCARD_CARD.parse(data[idx]))
                idx += 1
        else:
            values.update(cls._card2(values).parse(line))
            idx += 1
            if cls._has_card3(values):
                values.update(cls._card3().parse(data[idx] if idx < len(data) else ""))
                idx += 1
        return cls(name, values, title), idx

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        return cls._read_one(data, 0, name)[0]

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """Split a block into one section per definition (card count varies with
        ELFORM, so each definition is consumed by its own cards)."""
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        if not data:
            return [cls.from_block(keyword_line, name, data)]
        out, i = [], 0
        while i < len(data):
            keyword, after = cls._read_one(data, i, name)
            out.append(keyword)
            i = max(after, i + 1)  # never stall
        return out

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.CARDS[0].format(self.values))
        lines.append(self._card2(self.values).format(self.values))
        if self._has_optcard(self.values):
            lines.append(self.OPTCARD_CARD.format({**self.values, "optc": "OPTCARD"}))
        if self._has_card3(self.values):
            lines.append(self._card3().format(self.values))
        return lines


@register
class SectionDiscreteKeyword(CardKeyword):
    """``*SECTION_DISCRETE`` -- discrete (spring/damper) section properties."""

    keyword = "*SECTION_DISCRETE"
    #: The element family (``*ELEMENT_DISCRETE``) a part with this section is made of.
    element_family = "discrete"
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("secid", int, 10),
            Field("dro", int, 10),
            Field("kd", float, 10),
            Field("v0", float, 10),
            Field("cl", float, 10),
            Field("fd", float, 10),
        ),
        Card(
            Field("cdl", float, 10),
            Field("tdl", float, 10),
        ),
    ]


@register
class SectionSeatbeltKeyword(CardKeyword):
    """``*SECTION_SEATBELT`` -- seat-belt section properties.

    Card: SECID, AREA, THICK. Only ``SECID`` is required; ``AREA`` (cross-section
    area for contact stiffness) and ``THICK`` (contact thickness) are optional and
    round-trip blank when omitted.
    """

    keyword = "*SECTION_SEATBELT"
    #: The element family (``*ELEMENT_SEATBELT``) a part with this section is made of.
    element_family = "seatbelt"
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("secid", int, 10),
            Field("area", float, 10),
            Field("thick", float, 10),
        )
    ]
