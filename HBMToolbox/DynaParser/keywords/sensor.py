"""The ``*SENSOR_*`` keywords (LS-DYNA R16, chapter 42).

A sensor deck is a small network: ``*SENSOR_DEFINE_*`` keywords measure
something (a node, an element, a force, a miscellaneous quantity) or combine
other sensors (``_CALC-MATH``, ``_FUNCTION``); ``*SENSOR_SWITCH`` compares a
sensor with a threshold and ``*SENSOR_SWITCH_CALC-LOGIC`` combines switches;
``*SENSOR_CONTROL`` turns something on and off by a stack of switches. The
network is read as a whole by :mod:`HBMToolbox.Tools.sensors`.

Implemented, each with the ``_TITLE`` option (one 80-character title line per
sensor, before its cards -- ``kw.title``) and several definitions per block:

* ``*SENSOR_CONTROL`` -- :class:`SensorControlKeyword`; card 1 has three forms
  chosen by ``TYPE`` (``TIMEOFF`` / ``DEFCV`` for a curve, a prescribed motion or
  orientation, a pressure; ``IDISCL`` / ``ESTYP`` for an element set).
* ``*SENSOR_DEFINE_CALC-MATH`` (+ ``_UPDATE``) -- :class:`SensorDefineCalcMathKeyword`.
* ``*SENSOR_DEFINE_ELEMENT`` (+ ``_SET``, ``_UPDATE``) -- :class:`SensorDefineElementKeyword`.
* ``*SENSOR_DEFINE_FORCE`` (+ ``_UPDATE``) -- :class:`SensorDefineForceKeyword`.
* ``*SENSOR_DEFINE_FUNCTION`` (+ ``_UPDATE``) -- :class:`SensorDefineFunctionKeyword`.
* ``*SENSOR_DEFINE_MISC`` (+ ``_UPDATE``) -- :class:`SensorDefineMiscKeyword`.
* ``*SENSOR_DEFINE_NODE`` (+ ``_SET``, ``_UPDATE``) -- :class:`SensorDefineNodeKeyword`.
* ``*SENSOR_SWITCH`` -- :class:`SensorSwitchKeyword`.
* ``*SENSOR_SWITCH_CALC-LOGIC`` -- :class:`SensorSwitchCalcLogicKeyword`.
* ``*SENSOR_SWITCH_SHELL_TO_VENT`` (+ ``_ID`` / ``_TITLE``) --
  :class:`SensorSwitchShellToVentKeyword`.

``*SENSOR_CPM_AIRBAG`` is not modelled; it is kept as text.

Where a definition's card count is not fixed by the keyword name, the block is
split by reading each definition in turn (:meth:`_SensorKeyword.read_block`):
a card past card 1 is taken as that definition's when its layout says so
(``SENS1`` of a function sensor, the optional ``SETOPT`` card, a ``+``
continuation line, a shell-to-vent time card), and everything else starts the
next definition. A line is never dropped.

Alphanumeric fields have a documented set of words; each class lists them in
:attr:`FIELD_CHOICES` (``{field: (word, ...)}``), and
:meth:`field_choices` answers for a field in the context of a keyword's other
values (``I0`` of a miscellaneous sensor depends on ``MTYPE``). They are
general knowledge of the keyword -- what a card editor offers -- and not a
validation: a deck may write any word, and it is kept as written.
"""

from __future__ import annotations

import re

from ..core.card import Card
from ..core.field import Field, Word, whole
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..core.structured import CardKeyword

#: Fields of the ``_UPDATE`` card, shared by every sensor definition.
_UPDATE_FIELDS = ("birth", "death", "dtupd")


_UPDATE_CARD = Card(Field("birth", float, 10), Field("death", float, 10),
                    Field("dtupd", float, 10))


def _update_card() -> Card:
    return _UPDATE_CARD


def _tokens(name: str) -> set[str]:
    """The ``_``-separated parts of a keyword name, upper case."""
    return set(name.upper().split("_"))


def _titled(name: str) -> bool:
    return name.upper().endswith("_TITLE")


def _word(values: dict, field: str) -> str:
    """A text field as an upper-case word ('' when blank or a number)."""
    value = values.get(field)
    return value.strip().upper() if isinstance(value, str) else ""


class _Choices:
    """``FIELD_CHOICES`` and :meth:`field_choices` -- the words a text field takes."""

    #: ``{field name: (word, ...)}`` for the alphanumeric fields. Documentation of
    #: the keyword, not validation: any word is read and kept.
    FIELD_CHOICES: dict[str, tuple[str, ...]] = {}

    @classmethod
    def field_choices(cls, field: str, values: dict | None = None) -> tuple[str, ...]:
        """The documented words of ``field`` (``()`` when it has none), for the
        keyword values ``values`` where the answer depends on them."""
        return tuple(cls.FIELD_CHOICES.get(field, ()))


# ---------------------------------------------------------------------------
# Words (Table 42-3 and the field descriptions)
# ---------------------------------------------------------------------------
FORCE_TYPES = ("AIRBAG", "CONTACT", "CONTACT2D", "CPM", "JOINT", "JOINTSTIF",
               "PRESC-MOT", "RWALL", "SPC", "SPOTWELD", "X-SECTION")
FORCE_VECTORS = ("X", "Y", "Z", "XL", "YL", "ZL", "M", "XMOMENT", "YMOMENT",
                 "ZMOMENT", "XLMOMENT", "YLMOMENT", "ZLMOMENT", "MMOMENT")
ELEMENT_TYPES = ("BEAM", "SHELL", "SOLID", "DISC-ELE", "SEATBELT", "TSHELL")
ELEMENT_COMPONENTS = ("XX", "YY", "ZZ", "XY", "YZ", "ZX", "HYDR", "MAXS", "PRIN1",
                      "PRIN2", "PRIN3", "VM", "AXIAL", "SHEARS", "SHEART")
ELEMENT_COMPONENT_NOTE = "or F<id> for a *DEFINE_FUNCTION of the six components"
ELEMENT_CTYPES = ("STRAIN", "STRESS", "FORCE", "MOMENT", "DLEN", "FAIL")
SET_OPTIONS = ("AVG", "MAX", "MIN", "SUM")
NODE_SET_OPTIONS = (*SET_OPTIONS, "NS2NSMIND")
NODE_CTYPES = ("ACC", "VEL", "COORD", "TEMP")
CALC_FUNCTIONS = ("ABSSUM", "MIN", "MAX", "MAXMAG", "MINMAG", "MULTIPLY", "SQRE",
                  "SQRTSQRE", "SQRT", "SUMABS", "SUM")
MISC_TYPES = ("ANGLE", "BNDOUT", "CURVE", "CVBAG", "ICVOL", "MATSUM", "NFAILE",
              "RETRACTOR", "RIGIDBODY", "SLIPRING", "TIME")
#: What ``I0`` of a miscellaneous sensor can be, by ``MTYPE``.
MISC_I0 = {
    "CVBAG": ("TEMP", "VOL"),
    "ICVOL": ("PRES", "VOL"),
    "MATSUM": ("ADDMASS", "ERODEIE", "ERODEKE", "INTERNAL", "KINETIC"),
    "NFAILE": ("SOLID", "SHELL", "TSHELL", "BEAM", "DISC"),
    "RETRACTOR": ("PULLRATE", "PULLOUT", "FORCE"),
    "SLIPRING": ("SLIP", "WRAP", "SKEW", "FC", "FN", "FSB1", "FSB2"),
}
#: ``I2`` .. ``I4`` of a rigid-body sensor: component, kinematics type, system.
RIGIDBODY_COMPONENTS = ("TX", "TY", "TZ", "RX", "RY", "RZ")
RIGIDBODY_KINEMATICS = ("D", "V", "A")
SWITCH_LOGICS = ("LT", "GT")
CONTROL_TYPES = (
    "AIRBAG", "BAGVENTPOP", "BELTPRET", "BELTRETRA", "BELTSLIP", "CONTACT",
    "CONTACT2D", "CONSTRL", "CNRB", "CPM", "DEF2RIG", "EM", "FUNCTION", "JOINT",
    "JOINTSTIF", "LOADTHM", "M PRESSURE", "POREAIR", "PZBC", "RWALL", "SPC",
    "SPOTWELD", "BPWPN",
    # the types of card 1b and card 1c
    "CURVE", "PRESC-MOT", "PRESC-ORI", "PRESSURE", "ELESET")
#: The ``TYPE`` values of card 1b (``TIMEOFF`` / ``DEFCV``).
CONTROL_CURVE_TYPES = ("CURVE", "PRESC-MOT", "PRESC-ORI", "PRESSURE")
CONTROL_ESTYPS = ("BEAM", "DISC", "SHELL", "SOLID", "TSHELL")
CONTROL_STATES = ("ON", "OFF")


# ---------------------------------------------------------------------------
# The base of the keywords that read definition by definition
# ---------------------------------------------------------------------------
class _SensorKeyword(_Choices, FieldAccess, Keyword):
    """A sensor keyword whose definitions are read one after the other.

    A definition is an optional title line, card 1 and the cards that card 1,
    the name's options and the optional-card rules say follow it: subclasses
    state card 1 (:attr:`CARD1` or :meth:`card1_for`) and what follows
    (:meth:`tail_cards`, :meth:`_read_tail`). Blank lines between definitions are
    skipped (as everywhere in the parser); inside a definition a card is the
    next line, blank or not, because a blank card is a card of defaults.

    ``kw.values`` holds every field of every card of the definition,
    ``kw.title`` its title (when the name has ``_TITLE``).
    """

    GROUPABLE = True
    HAS_TITLE_OPTION = True
    #: The options that add cards, for a card editor's toggles; the registry
    #: matches the names ``*BASE_<options in any order>`` against these.
    OPTIONS: tuple[str, ...] = ()
    CARD1: Card = Card()
    #: Whether the ``_TITLE`` option's line is read as a title line (the
    #: shell-to-vent keyword's is a card of its own instead).
    TITLE_LINE = True
    def __init__(self, name: str, values: dict | None = None, title: str | None = None) -> None:
        super().__init__(name)
        self.values = dict(values or {})
        self.title = title

    # -- layout --------------------------------------------------------------
    @classmethod
    def card1_for(cls, line: str) -> Card:
        """The card 1 layout for a first line (several forms: see ``*SENSOR_CONTROL``)."""
        return cls.CARD1

    def card1_of(self) -> Card:
        """The card 1 layout for this definition's own values."""
        return self.CARD1

    @classmethod
    def tail_cards(cls, name: str, values: dict) -> list[Card]:
        """The cards after card 1 that ``name`` and ``values`` call for."""
        return [_update_card()] if "UPDATE" in _tokens(name) else []

    @classmethod
    def active_cards(cls, values: dict, name: str) -> list[Card]:
        """The cards a definition named ``name`` with these values has, in file
        order (a card editor lays its form out from this)."""
        return [*cls._head_cards(name), cls._card1_for_values(values),
                *cls.tail_cards(name, values)]

    @classmethod
    def _head_cards(cls, name: str) -> list[Card]:
        return []

    @classmethod
    def _card1_for_values(cls, values: dict) -> Card:
        return cls.CARD1

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """The options a card editor toggles, each adding a card."""
        return list(cls.OPTIONS)

    @classmethod
    def controlling_fields(cls) -> set[str]:
        """Field names whose value changes which cards follow."""
        return set()

    # -- reading ---------------------------------------------------------------
    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        lines = [ln.rstrip("\r\n") for ln in body_lines if not ln.lstrip().startswith("$")]
        out: list[_SensorKeyword] = []
        pos = 0
        while True:
            while pos < len(lines) and not lines[pos].strip():
                pos += 1                        # blank lines between definitions
            if pos >= len(lines):
                break
            kw, pos = cls._read_one(name, lines, pos)
            out.append(kw)
        return out or [cls(name, {})]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls.read_block(keyword_line, name, body_lines)[0]

    @staticmethod
    def _line(lines: list[str], pos: int) -> str:
        return lines[pos] if pos < len(lines) else ""

    @classmethod
    def _read_one(cls, name: str, lines: list[str], pos: int):
        title = None
        head: dict = {}
        if cls.TITLE_LINE and _titled(name):
            title = cls._line(lines, pos).rstrip()
            pos += 1
        for card in cls._head_cards(name):
            head.update(card.parse(cls._line(lines, pos)))
            pos += 1
        first = cls._line(lines, pos)
        pos += 1
        kw = cls(name, {**head, **cls.card1_for(first).parse(first)}, title)
        return kw, kw._read_tail(lines, pos)

    def _read_tail(self, lines: list[str], pos: int) -> int:
        """Read the cards after card 1 into ``self.values``; return the new position."""
        for card in self.tail_cards(self.name, self.values):
            self.values.update(card.parse(self._line(lines, pos)))
            pos += 1
        return pos

    # -- writing ---------------------------------------------------------------
    def _tail_to_write(self) -> list[Card]:
        return self.tail_cards(self.name, self.values)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.TITLE_LINE and _titled(self.name):
            lines.append(self.title or "")
        lines.extend(card.format(self.values) for card in self._head_cards(self.name))
        lines.append(self.card1_of().format(self.values))
        lines.extend(card.format(self.values) for card in self._tail_to_write())
        return lines

    # -- values --------------------------------------------------------------
    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def __setitem__(self, key: str, value: object) -> None:
        self.values[key] = value

    def get(self, key: str, default: object = None) -> object:
        return self.values.get(key, default)

    @property
    def is_update(self) -> bool:
        """True with the ``_UPDATE`` option (the birth / death / update card)."""
        return "UPDATE" in _tokens(self.name)

    @property
    def is_set(self) -> bool:
        """True with the ``_SET`` option."""
        return "SET" in _tokens(self.name)


# ---------------------------------------------------------------------------
# *SENSOR_CONTROL
# ---------------------------------------------------------------------------
@register
class SensorControlKeyword(_SensorKeyword):
    """``*SENSOR_CONTROL`` -- what a stack of switches turns on and off.

    Card 1 has three forms, chosen by ``TYPE``: card 1a (``CNTLID, TYPE, TYPEID,
    -, NREP``) for most types, card 1b (``TIMEOFF`` in column 4, ``DEFCV`` in
    column 6) for ``CURVE``, ``PRESC-MOT``, ``PRESC-ORI`` and ``PRESSURE``, card 1c
    (``IDISCL`` in column 4, ``ESTYP`` in column 6) for ``ELESET``. Columns 4 and 6
    are blank in card 1a; what an older deck wrote there is kept as ``UNUSED4`` /
    ``UNUSED6``. Card 2 is ``INITSTT`` and up to seven switches ``SWIT1`` ..
    ``SWIT7`` (see :attr:`NREP` for the cycle count).

    ``TYPEID`` names an entity whose kind follows ``TYPE`` (``ELESET``: ``ESTYP``);
    ``FUNCTION`` and ``EM`` have none -- for ``FUNCTION`` it is the value
    ``SENSOR(cntlid)`` takes when the control is off.

    >>> kw = SensorControlKeyword.from_block("*SENSOR_CONTROL", "*SENSOR_CONTROL",
    ...     ["        10   CONTACT         5", "        ON       103"])
    >>> kw.type, kw.typeid, kw.initstt, kw.swit1
    ('CONTACT', 5, 'ON', 103)
    """

    keyword = "*SENSOR_CONTROL"
    CARD1A = Card(Field("cntlid", int, 10), Field("type", str, 10), Field("typeid", int, 10),
                  Word("unused4"), Field("nrep", int, 10), Word("unused6"),
                  Field("sidr", int, 10))
    CARD1B = Card(Field("cntlid", int, 10), Field("type", str, 10), Field("typeid", int, 10),
                  Field("timeoff", int, 10), Field("nrep", int, 10), Word("defcv"))
    CARD1C = Card(Field("cntlid", int, 10), Field("type", str, 10), Field("typeid", int, 10),
                  Field("idiscl", int, 10), Field("nrep", int, 10), Field("estyp", str, 10))
    CARD1 = CARD1A
    CARD2 = Card(Field("initstt", str, 10),
                 *(Field(f"swit{i}", int, 10) for i in range(1, 8)))
    FIELD_CHOICES = {
        "type": CONTROL_TYPES, "estyp": CONTROL_ESTYPS, "initstt": CONTROL_STATES,
        "defcv": ("LASTSTEP",),
    }

    @classmethod
    def form_of(cls, type_: object) -> str:
        """``"a"``, ``"b"`` or ``"c"``: which card 1 a ``TYPE`` has."""
        word = type_.strip().upper() if isinstance(type_, str) else ""
        return "b" if word in CONTROL_CURVE_TYPES else "c" if word == "ELESET" else "a"

    @classmethod
    def _form_card(cls, form: str) -> Card:
        return {"a": cls.CARD1A, "b": cls.CARD1B, "c": cls.CARD1C}[form]

    @classmethod
    def card1_for(cls, line: str) -> Card:
        raw = cls.CARD1A.raw_columns(line)
        return cls._form_card(cls.form_of(raw[1]))

    def card1_of(self) -> Card:
        return self._form_card(self.form_of(self.values.get("type")))

    @classmethod
    def _card1_for_values(cls, values: dict) -> Card:
        return cls._form_card(cls.form_of(values.get("type")))

    @classmethod
    def tail_cards(cls, name: str, values: dict) -> list[Card]:
        return [cls.CARD2]

    @classmethod
    def controlling_fields(cls) -> set[str]:
        return {"type"}

    @classmethod
    def field_choices(cls, field: str, values: dict | None = None) -> tuple[str, ...]:
        return tuple(cls.FIELD_CHOICES.get(field, ()))

    @property
    def switches(self) -> list[int]:
        """The switch ids of card 2 in order (blank and zero ones left out)."""
        return [v for i in range(1, 8)
                if isinstance(v := self.values.get(f"swit{i}"), int) and v]


# ---------------------------------------------------------------------------
# *SENSOR_DEFINE_*
# ---------------------------------------------------------------------------
@register
class SensorDefineCalcMathKeyword(_SensorKeyword):
    """``*SENSOR_DEFINE_CALC-MATH`` (+ ``_UPDATE``) -- a sensor computed from other sensors.

    ``CALC`` is one of :data:`CALC_FUNCTIONS` (Table 42-2); ``SENS1`` .. ``SENS6``
    are sensor ids, negative where ``MULTIPLY`` divides, ``SQRT`` and ``SUM``
    subtract. Sensors of a node or element *set* combined here must refer to the
    same set.
    """

    keyword = "*SENSOR_DEFINE_CALC-MATH"
    #: The ``_UPDATE`` card: birth, death, update interval (negative: a curve).
    UPDATE_CARD = _UPDATE_CARD
    OPTIONS = ("_UPDATE",)
    CARD1 = Card(Field("sensid", int, 10), Field("calc", str, 10),
                 *(Field(f"sens{i}", int, 10) for i in range(1, 7)))
    FIELD_CHOICES = {"calc": CALC_FUNCTIONS}


@register
class SensorDefineElementKeyword(_SensorKeyword):
    """``*SENSOR_DEFINE_ELEMENT`` (+ ``_SET``, ``_UPDATE``) -- a strain-gauge type element sensor.

    ``ELEMID`` is an element, or with ``_SET`` an element set of type ``ETYPE``
    (negative: one element of the set reaching the switch value is enough; with
    ``SETOPT`` it must be positive). ``LAYER`` is ``TOP``, ``BOT`` or the number
    of an integration point; ``COMP`` ``F<id>`` names a ``*DEFINE_FUNCTION``.

    The ``SETOPT`` card (``_SET``) may be left out for a single set sensor
    without ``_UPDATE``; otherwise it is required, blank or not. :attr:`setopt_card`
    says whether the definition carries it: read from the deck by its shape (a
    card with nothing past column 10, or a blank line), set by the caller for a
    definition built in code. The card is always written when it holds a value or
    with ``_UPDATE``.
    """

    keyword = "*SENSOR_DEFINE_ELEMENT"
    #: The ``_UPDATE`` card: birth, death, update interval (negative: a curve).
    UPDATE_CARD = _UPDATE_CARD
    OPTIONS = ("_SET", "_UPDATE")
    CARD1 = Card(Field("sensid", int, 10), Field("etype", str, 10), Field("elemid", int, 10),
                 Field("comp", str, 10), Field("ctype", str, 10), Word("layer"),
                 Field("sf", float, 10), Field("pwr", float, 10))
    SETOPT_CARD = Card(Field("setopt", str, 10))
    FIELD_CHOICES = {
        "etype": ELEMENT_TYPES, "comp": ELEMENT_COMPONENTS, "ctype": ELEMENT_CTYPES,
        "layer": ("BOT", "TOP"), "setopt": SET_OPTIONS,
    }

    def __init__(self, name: str, values: dict | None = None, title: str | None = None,
                 setopt_card: bool = False) -> None:
        super().__init__(name, values, title)
        #: Whether the SETOPT card is part of this definition (see the class text).
        self.setopt_card = bool(setopt_card)

    @classmethod
    def tail_cards(cls, name: str, values: dict) -> list[Card]:
        tokens = _tokens(name)
        return [*([cls.SETOPT_CARD] if "SET" in tokens else []),
                *([_update_card()] if "UPDATE" in tokens else [])]

    def _tail_to_write(self) -> list[Card]:
        cards = []
        if self.is_set and (self.setopt_card or self.is_update
                            or self.values.get("setopt") not in (None, "")):
            cards.append(self.SETOPT_CARD)
        if self.is_update:
            cards.append(_update_card())
        return cards

    @property
    def layout_key(self):
        """A set sensor written without its SETOPT card stands alone under its
        keyword line: in a block of several, LS-DYNA requires the card of each."""
        if self.is_set and self.SETOPT_CARD not in self._tail_to_write():
            return ("alone", id(self))
        return None

    @classmethod
    def _looks_like_setopt(cls, line: str) -> bool:
        """A SETOPT card has nothing past its first column; a card 1 has an ETYPE."""
        return not line.strip() or not line[10:].strip()

    def _read_tail(self, lines: list[str], pos: int) -> int:
        if self.is_set:
            line = self._line(lines, pos)
            if self.is_update or (pos < len(lines) and self._looks_like_setopt(line)):
                self.values.update(self.SETOPT_CARD.parse(line))
                self.setopt_card = True
                pos += 1
        if self.is_update:
            self.values.update(_update_card().parse(self._line(lines, pos)))
            pos += 1
        return pos

    @classmethod
    def controlling_fields(cls) -> set[str]:
        return {"setopt"}


@register
class SensorDefineForceKeyword(_Choices, CardKeyword):
    """``*SENSOR_DEFINE_FORCE`` (+ ``_UPDATE``) -- a force-transducer sensor.

    ``FTYPE`` and ``VID`` are alphanumeric (e.g. ``CONTACT`` / ``XMOMENT``), so
    they are kept as strings. The ``_UPDATE`` option appends the birth/death/
    update-frequency card; ``_TITLE`` puts a title line first.

    ``VID`` written as digits is a ``*DEFINE_VECTOR`` id: the id registry reads
    it as one (renumbering, validation) while the field stays text, so a word
    and a rewritten id both round-trip.
    """

    keyword = "*SENSOR_DEFINE_FORCE"
    aliases = ["*SENSOR_DEFINE_FORCE_UPDATE"]
    HAS_TITLE_OPTION = True
    OPTIONS = ("_UPDATE",)
    CARDS = [
        Card(
            Field("sensid", int, 10),
            Field("ftype", str, 10),
            Field("typeid", int, 10),
            Field("vid", str, 10),
            Field("crd", int, 10),
            Field("airbpid", int, 10),
        ),
    ]
    # Card 2, present only with the _UPDATE option.
    UPDATE_CARD = Card(
        Field("birth", float, 10),
        Field("death", float, 10),
        Field("dtupd", float, 10),
    )
    FIELD_CHOICES = {"ftype": FORCE_TYPES, "vid": FORCE_VECTORS}

    @property
    def is_update(self) -> bool:
        """True when the ``_UPDATE`` option (the birth/death card) is present."""
        return "_UPDATE" in self.name.upper()

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        if "_UPDATE" in name.upper():
            return [*cls.CARDS, cls.UPDATE_CARD]
        return cls.CARDS

    @classmethod
    def option_suffixes(cls) -> list[str]:
        return list(cls.OPTIONS)

    @classmethod
    def active_cards(cls, values: dict, name: str) -> list[Card]:
        return cls._cards_for(name)


@register
class SensorDefineFunctionKeyword(_SensorKeyword):
    """``*SENSOR_DEFINE_FUNCTION`` (+ ``_UPDATE``) -- a sensor computed by a ``*DEFINE_FUNCTION``.

    ``FUNC`` is the function; ``SENS1`` .. ``SENS6`` the sensors it takes. With
    ``SENS1 = -n`` the card holds ``n`` sensors (at most 15) in ``SENS2`` ..
    ``SENS6`` and the cards after it: one card of ``SENS7`` .. ``SENS14`` when
    ``n`` is 6 to 13, a second (``SENS15`` .. ``SENS22``) beyond. :attr:`sensors`
    is the list of ids either way.
    """

    keyword = "*SENSOR_DEFINE_FUNCTION"
    #: The ``_UPDATE`` card: birth, death, update interval (negative: a curve).
    UPDATE_CARD = _UPDATE_CARD
    OPTIONS = ("_UPDATE",)
    CARD1 = Card(Field("sensid", int, 10), Field("func", int, 10),
                 *(Field(f"sens{i}", int, 10) for i in range(1, 7)))
    EXTRA_CARDS = (
        Card(*(Field(f"sens{i}", int, 10) for i in range(7, 15))),
        Card(*(Field(f"sens{i}", int, 10) for i in range(15, 23))),
    )
    #: How many sensors a function takes at most.
    MAX_SENSORS = 15

    @classmethod
    def declared_count(cls, values: dict) -> int | None:
        """``n`` when ``SENS1 = -n`` states the number of sensors, else ``None``."""
        first = whole(values.get("sens1"))
        return -first if first is not None and first < 0 else None

    @classmethod
    def _extra_cards_for(cls, values: dict) -> int:
        count = cls.declared_count(values)
        if count is None or count <= 5:
            return 0
        return -(-(min(count, cls.MAX_SENSORS) - 5) // 8)

    @classmethod
    def tail_cards(cls, name: str, values: dict) -> list[Card]:
        return [*cls.EXTRA_CARDS[:cls._extra_cards_for(values)],
                *([_update_card()] if "UPDATE" in _tokens(name) else [])]

    def _tail_to_write(self) -> list[Card]:
        used = self._extra_cards_for(self.values)
        for index, card in enumerate(self.EXTRA_CARDS, start=1):
            if any(self.values.get(f.name) is not None for f in card.fields):
                used = max(used, index)
        return [*self.EXTRA_CARDS[:used], *([_update_card()] if self.is_update else [])]

    @classmethod
    def controlling_fields(cls) -> set[str]:
        return {"sens1"}

    @property
    def listed(self) -> list[int]:
        """Every sensor id written on the cards, whatever ``SENS1`` says it holds."""
        names = [f"sens{i}" for i in range(2 if self.declared_count(self.values) is not None
                                           else 1, 23)]
        return [v for n in names if isinstance(v := self.values.get(n), int) and v]

    @property
    def sensors(self) -> list[int]:
        """The sensor ids the function takes, in argument order."""
        count = self.declared_count(self.values)
        names = ([f"sens{i}" for i in range(2, 23)] if count is not None
                 else [f"sens{i}" for i in range(1, 7)])
        found = [v for n in names if isinstance(v := self.values.get(n), int) and v]
        return found[:count] if count is not None else found


@register
class SensorDefineMiscKeyword(_SensorKeyword):
    """``*SENSOR_DEFINE_MISC`` (+ ``_UPDATE``) -- a miscellaneous quantity.

    ``MTYPE`` says what is traced and what ``I0`` .. ``I5`` mean (a node, a
    curve, a component word ...; each is a number or a word, see :class:`Word`):
    ``ANGLE`` nodes ``I1``..``I4``; ``BNDOUT`` prescribed motion ``I1``; ``CURVE``
    ``I1``; ``CVBAG`` airbag ``I1`` and ``I0`` ``TEMP`` / ``VOL``; ``ICVOL``
    control volume ``I1`` and ``I0`` ``PRES`` / ``VOL``; ``MATSUM`` part set
    ``I1`` and ``I0``; ``NFAILE`` element set ``I1`` of the type ``I0``;
    ``RETRACTOR`` / ``SLIPRING`` seat belt device ``I1`` and ``I0``; ``RIGIDBODY``
    part ``I1`` with component ``I2``, kinematics ``I3`` and system ``I4``;
    ``TIME`` none.
    """

    keyword = "*SENSOR_DEFINE_MISC"
    #: The ``_UPDATE`` card: birth, death, update interval (negative: a curve).
    UPDATE_CARD = _UPDATE_CARD
    OPTIONS = ("_UPDATE",)
    CARD1 = Card(Field("sensid", int, 10), Field("mtype", str, 10),
                 *(Word(f"i{i}") for i in range(0, 6)))
    FIELD_CHOICES = {"mtype": MISC_TYPES}

    @classmethod
    def controlling_fields(cls) -> set[str]:
        return set()

    @classmethod
    def field_choices(cls, field: str, values: dict | None = None) -> tuple[str, ...]:
        mtype = _word(values or {}, "mtype")
        if field == "i0":
            return MISC_I0.get(mtype, ())
        if mtype == "RIGIDBODY" and field in ("i2", "i3"):
            return RIGIDBODY_COMPONENTS if field == "i2" else RIGIDBODY_KINEMATICS
        return tuple(cls.FIELD_CHOICES.get(field, ()))


@register
class SensorDefineNodeKeyword(_SensorKeyword):
    """``*SENSOR_DEFINE_NODE`` (+ ``_SET``, ``_UPDATE``) -- an accelerometer or temperature sensor.

    ``NODE1`` relative to ``NODE2`` along vector ``VID``; with ``_SET`` the nodes
    are node sets (``NODE1`` negative: one node reaching the switch value is
    enough; ``SETOPT`` makes it a single value and ``NODE1`` positive). Column 5
    is blank in R16; older decks wrote ``CRD`` (a coordinate system) there, kept
    as ``CRD``.
    """

    keyword = "*SENSOR_DEFINE_NODE"
    #: The ``_UPDATE`` card: birth, death, update interval (negative: a curve).
    UPDATE_CARD = _UPDATE_CARD
    OPTIONS = ("_SET", "_UPDATE")
    CARD1 = Card(Field("sensid", int, 10), Field("node1", int, 10), Field("node2", int, 10),
                 Field("vid", int, 10), Field("crd", int, 10), Field("ctype", str, 10),
                 Field("setopt", str, 10))
    FIELD_CHOICES = {"ctype": NODE_CTYPES, "setopt": NODE_SET_OPTIONS}


# ---------------------------------------------------------------------------
# *SENSOR_SWITCH and friends
# ---------------------------------------------------------------------------
@register
class SensorSwitchKeyword(_Choices, CardKeyword):
    """``*SENSOR_SWITCH`` -- a switch that flips when a sensor's value passes
    a threshold: ``SWITID``, ``SENSID``, ``LOGIC`` (``LT`` / ``GT``), ``VALUE``,
    ``FILTRID``, ``TIMWIN`` (how long the condition must hold) and ``TDELAY``
    (how long the flip waits then). Column 2 is unused in R16; older decks
    write ``SENSOR`` there, which is kept as ``TYPE``. ``VALUE`` is in the
    units of what the sensor measures. ``_TITLE`` puts a title line first."""

    keyword = "*SENSOR_SWITCH"
    identity_fields = ("switid",)
    GROUPABLE = False
    HAS_TITLE_OPTION = True
    CARDS = [Card(Field("switid", int, 10), Field("type", str, 10),
                  Field("sensid", int, 10), Field("logic", str, 10),
                  Field("value", float, 10), Field("filtrid", int, 10),
                  Field("timwin", float, 10), Field("tdelay", float, 10))]
    FIELD_CHOICES = {"logic": SWITCH_LOGICS}


@register
class SensorSwitchCalcLogicKeyword(_SensorKeyword):
    """``*SENSOR_SWITCH_CALC-LOGIC`` -- boolean logic over switches.

    ``SWIT1`` .. ``SWIT7`` combine: a positive id is ANDed, a negative one ORed
    (``SWIT1`` must be positive). More than seven switches go on continuation
    cards that start with ``+`` in column 1 (``SWIT8`` .. ``SWIT14`` on the
    first, then ``SWIT15`` ..), any number of them; ``kw.values`` holds
    ``swit8`` ... as they come, :attr:`continuations` counts the cards.
    :attr:`switches` lists them all.

    >>> kw = SensorSwitchCalcLogicKeyword.from_block("*SENSOR_SWITCH_CALC-LOGIC",
    ...     "*SENSOR_SWITCH_CALC-LOGIC", ["       101        11       -12       -13"])
    >>> kw.switid, kw.switches
    (101, [11, -12, -13])
    """

    keyword = "*SENSOR_SWITCH_CALC-LOGIC"
    CARD1 = Card(Field("switid", int, 10), *(Field(f"swit{i}", int, 10) for i in range(1, 8)))
    #: Fields per continuation card.
    PER_CARD = 7

    def __init__(self, name: str, values: dict | None = None, title: str | None = None,
                 continuations: int = 0) -> None:
        super().__init__(name, values, title)
        #: How many continuation cards the definition was read with (blank ones
        #: included); more are written when more switches are set.
        self.continuations = int(continuations)

    @classmethod
    def continuation_card(cls, index: int) -> Card:
        """Continuation card ``index`` (from 1): ``+`` and ``SWIT{7i+1}`` .. ``SWIT{7i+7}``."""
        first = cls.PER_CARD * index + 1
        return Card(Field("plus", str, 10),
                    *(Field(f"swit{first + k}", int, 10) for k in range(cls.PER_CARD)))

    @classmethod
    def _highest(cls, values: dict) -> int:
        """The number of the last switch field holding a value."""
        return max((int(m.group(1)) for k, v in values.items()
                    if v is not None and (m := re.fullmatch(r"swit(\d+)", k))), default=0)

    @classmethod
    def _cards_needed(cls, values: dict) -> int:
        return max(0, -(-(cls._highest(values) - 7) // cls.PER_CARD))

    @classmethod
    def tail_cards(cls, name: str, values: dict) -> list[Card]:
        return [cls.continuation_card(i)
                for i in range(1, max(cls._cards_needed(values), 0) + 1)]

    @classmethod
    def active_cards(cls, values: dict, name: str) -> list[Card]:
        """Card 1, the continuation cards in use and one more to fill in."""
        count = cls._cards_needed(values) + 1
        return [cls.CARD1, *(cls.continuation_card(i) for i in range(1, count + 1))]

    def _read_tail(self, lines: list[str], pos: int) -> int:
        index = 0
        while pos < len(lines) and lines[pos].startswith("+"):
            index += 1
            self.values.update(self.continuation_card(index).parse(lines[pos]))
            pos += 1
        self.continuations = index
        return pos

    def _tail_to_write(self) -> list[Card]:
        count = max(self.continuations, self._cards_needed(self.values))
        cards = []
        for index in range(1, count + 1):
            self.values.setdefault("plus", "+")
            cards.append(self.continuation_card(index))
        return cards

    def write(self) -> list[str]:
        values = self.values
        values["plus"] = "+"
        return super().write()

    @property
    def switches(self) -> list[int]:
        """Every switch id of the definition in order (blank ones left out)."""
        numbered = sorted((int(m.group(1)), v) for k, v in self.values.items()
                          if (m := re.fullmatch(r"swit(\d+)", k)) and isinstance(v, int) and v)
        return [v for _, v in numbered]


@register
class SensorSwitchShellToVentKeyword(_SensorKeyword):
    """``*SENSOR_SWITCH_SHELL_TO_VENT`` (+ ``_ID`` / ``_TITLE``) -- failed shells become vents.

    With ``_ID`` or ``_TITLE`` a card ``ABID, HEADING`` comes first (the title
    option's line is this card, so :attr:`title` is not used). Card 1 is ``ID``
    (a part, or a part set with ``ITYPE = 1``), ``ITYPE``, ``C23`` (the vent
    coefficient, a curve when negative) and ``AMAX``; up to fifteen optional
    cards ``SSID``, ``FTIME``, ``C23V`` follow, kept as ``ssid1``, ``ftime1``,
    ``c23v1`` .. ``ssid15`` .. :attr:`events` counts the cards read.

    A block that holds several definitions is split where a line cannot be an
    optional card (text past column 30, or a heading where numbers belong); a
    definition without the ID card followed by another one is not told apart
    from its optional cards.
    """

    keyword = "*SENSOR_SWITCH_SHELL_TO_VENT"
    OPTIONS = ("_ID",)
    TITLE_LINE = False
    ID_CARD = Card(Field("abid", int, 10), Field("heading", str, 70))
    CARD1 = Card(Field("id", int, 10), Field("itype", int, 10), Field("c23", float, 10),
                 Field("amax", float, 10))
    #: At most this many optional cards.
    MAX_EVENTS = 15
    EVENT_CARDS = [Card(Field(f"ssid{i}", int, 10), Field(f"ftime{i}", float, 10),
                        Field(f"c23v{i}", float, 10)) for i in range(1, 16)]

    _NUMERIC = re.compile(r"^\s*(?:[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?|&\w+)?\s*$")

    def __init__(self, name: str, values: dict | None = None, title: str | None = None,
                 events: int = 0) -> None:
        super().__init__(name, values, title)
        #: How many optional cards the definition was read with.
        self.events = int(events)

    @staticmethod
    def has_id_card(name: str) -> bool:
        tokens = _tokens(name)
        return "ID" in tokens or "TITLE" in tokens

    @classmethod
    def _head_cards(cls, name: str) -> list[Card]:
        return [cls.ID_CARD] if cls.has_id_card(name) else []

    @classmethod
    def tail_cards(cls, name: str, values: dict) -> list[Card]:
        return []

    @classmethod
    def active_cards(cls, values: dict, name: str) -> list[Card]:
        """The ID card (with the option), card 1, the optional cards in use and one more."""
        used = max((i for i, c in enumerate(cls.EVENT_CARDS, start=1)
                    if any(values.get(f.name) is not None for f in c.fields)), default=0)
        return [*cls._head_cards(name), cls.CARD1,
                *cls.EVENT_CARDS[:min(used + 1, cls.MAX_EVENTS)]]

    @classmethod
    def _is_event_card(cls, line: str) -> bool:
        """Three numbers and nothing else: an optional card, not another definition's line."""
        return bool(line.strip()) and not line[30:].strip() and all(
            cls._NUMERIC.match(line[i:i + 10]) for i in (0, 10, 20))

    def _read_tail(self, lines: list[str], pos: int) -> int:
        count = 0
        while (count < self.MAX_EVENTS and pos < len(lines)
               and self._is_event_card(lines[pos])):
            self.values.update(self.EVENT_CARDS[count].parse(lines[pos]))
            count += 1
            pos += 1
        self.events = count
        return pos

    def _tail_to_write(self) -> list[Card]:
        used = self.events
        for index, card in enumerate(self.EVENT_CARDS, start=1):
            if any(self.values.get(f.name) is not None for f in card.fields):
                used = max(used, index)
        return self.EVENT_CARDS[:used]

    @property
    def shell_sets(self) -> list[tuple[int, float | None, float | None]]:
        """``(SSID, FTIME, C23V)`` of every optional card that names a shell set."""
        out = []
        for i in range(1, self.MAX_EVENTS + 1):
            ssid = self.values.get(f"ssid{i}")
            if ssid:
                out.append((ssid, self.values.get(f"ftime{i}"), self.values.get(f"c23v{i}")))
        return out
