"""Selected ``*MAT_*`` material keywords.

Each material models its first card (the primary parameters: ``mid``, density,
moduli, yield, ...). The verbatim read of *unmodelled* trailing cards is
currently disabled, so any card past the modelled layout is dropped on read and
not written -- only the cards the material models round-trip. All support the
``_TITLE`` option and a numeric alias (e.g. ``*MAT_024`` ==
``*MAT_PIECEWISE_LINEAR_PLASTICITY``).
"""

from __future__ import annotations

import re
import warnings

from ..core.card import Card
from ..core.cards import Cards
from ..core.field import Field, layout_value, number
from ..core.keyword import FieldAccess, Keyword
from ..core.registry import register
from ..defaults.rules import divided


def _f(*names: str) -> Card:
    """Build a card of width-10 fields.

    Name prefixes select the field type: ``#`` -> integer, ``?`` -> ``number``
    (int or real, whichever was written), ``$`` -> text (a string kept verbatim,
    e.g. a card that may hold either a name or a number), otherwise float. A
    ``"."`` (or empty) name is a *reserved* column -- an unused gap in the card.
    It keeps the field positions aligned but carries no user value; its name is
    ``_r<index>`` so the editor can skip it (reserved names start with an underscore).
    Reserved columns are always written blank, whatever the source deck put there.
    """
    fields = []
    for index, name in enumerate(names):
        if name in (".", ""):
            fields.append(Field(f"_r{index}", float, 10, reserved=True))
        elif name.startswith("#"):
            fields.append(Field(name[1:], int, 10))
        elif name.startswith("?"):
            fields.append(Field(name[1:], number, 10))
        elif name.startswith("$"):
            fields.append(Field(name[1:], str, 10))
        else:
            fields.append(Field(name, float, 10))
    return Card(*fields)


def _num(token: object) -> float | None:
    """Numeric value of a parsed token, or ``None`` if blank / a parameter ref
    (resolved while a deck is read or written: :func:`~..core.field.layout_value`)."""
    token = layout_value(token)
    if isinstance(token, bool):
        return None
    if isinstance(token, (int, float)):
        return token
    return None                              # blank, text, or &parameter -> unknown


def _card_has_value(card: Card, values: dict) -> bool:
    """Whether any of ``card``'s fields holds a non-zero / non-blank value."""
    for field in card.fields:
        token = values.get(field.name)
        if token is None:
            continue
        if isinstance(token, (int, float)) and not isinstance(token, bool):
            if token != 0:
                return True
        else:                       # a parameter reference or text token
            return True
    return False


# --------------------------------------------------------------------------- #
# Card-layout rules
#
# A material's card layout is an ordered list of rules. Each rule knows how to
# (a) parse its cards from the remaining data lines, (b) write its cards, and
# (c) report which cards are currently active (for the editor). Rules compose
# the four patterns real materials need:
#
#   Req      - required card(s), always present / always written.
#   Option   - card(s) present iff the keyword name carries a suffix
#              (e.g. ``_WITH_FAILURE``); the editor renders a toggle for it.
#   When     - card(s) present iff a predicate over the values parsed *so far*
#              holds (value-conditional cards, e.g. *MAT_FABRIC card 4 when
#              FVOPT < 0). Predicates only look *back* at earlier cards.
#   OptTail  - trailing optional cards: parsed while data lines remain, written
#              only up to the last one that holds data (covers both the classic
#              "optional card" and variable-count repeats such as Prony series).
# --------------------------------------------------------------------------- #

class _Rule:
    #: Field names that can change which cards are active (so the editor knows
    #: when to re-render). Empty for unconditional rules.
    controls: tuple[str, ...] = ()

    def read(self, data: list[str], i: int, values: dict, name: str) -> int:
        raise NotImplementedError

    def write(self, values: dict, name: str) -> list[str]:
        raise NotImplementedError

    def active(self, values: dict, name: str) -> list[Card]:
        raise NotImplementedError


def _parse_cards(cards, data, i, values):
    for card in cards:
        values.update(card.parse(data[i] if i < len(data) else ""))
        i += 1
    return i


class Req(_Rule):
    """Required card(s): always parsed and always written."""

    def __init__(self, *cards: Card) -> None:
        self.cards = list(cards)

    def read(self, data, i, values, name):
        return _parse_cards(self.cards, data, i, values)

    def write(self, values, name):
        return [c.format(values, zero_blank=True) for c in self.cards]

    def active(self, values, name):
        return list(self.cards)


class When(_Rule):
    """Card(s) present iff ``predicate(values, name)`` (evaluated on look-back)."""

    def __init__(self, predicate, *cards: Card, controls=()) -> None:
        self.predicate = predicate
        self.cards = list(cards)
        self.controls = tuple(controls)

    def _on(self, values, name):
        return bool(self.predicate(values, name))

    def read(self, data, i, values, name):
        return _parse_cards(self.cards, data, i, values) if self._on(values, name) else i

    def write(self, values, name):
        if not self._on(values, name):
            return []
        return [c.format(values, zero_blank=True) for c in self.cards]

    def active(self, values, name):
        return list(self.cards) if self._on(values, name) else []


class Option(When):
    """Card(s) present iff the keyword name carries ``suffix`` (name-gated)."""

    def __init__(self, suffix: str, *cards: Card) -> None:
        self.suffix = suffix.upper()
        super().__init__(lambda v, n: self.suffix in n.upper(), *cards)


class AnyOption(When):
    """Card(s) present iff the name carries *any* of ``suffixes``.

    One card shared by several options (``*MAT_123``'s card 5, which the manual
    reads for PRESTRAIN, RATE *or* RTCL) -- separate :class:`Option` rules would
    emit it once per option when two are combined.
    """

    def __init__(self, suffixes, *cards: Card) -> None:
        self.suffixes = tuple(s.upper() for s in suffixes)
        super().__init__(
            lambda v, n: any(s in n.upper() for s in self.suffixes), *cards)


class OptTail(_Rule):
    """Trailing optional cards: parsed while lines remain, written up to the last
    card that holds data (so an omitted tail round-trips unchanged).

    ``when`` gates the whole tail on the name or on earlier values -- a tail that
    exists only under an option (``*MAT_SEATBELT``'s GAB card, which the manual
    reads only for the 2D option).

    Active (what an editor shows) are the cards up to the last that holds data
    and one more to fill in, and at least the first ``shown``: a run of cards
    of one kind appears one at a time -- ``*MAT_SIMPLIFIED_RUBBER``'s Prony
    pairs, the next once the one before holds something. So every tail field
    controls the layout.
    """

    def __init__(self, *cards: Card, when=None, controls=(), shown: int = 1) -> None:
        self.cards = list(cards)
        self.shown = shown
        self.when = when
        self.controls = tuple(controls) + tuple(
            f.name for card in self.cards for f in card.fields)

    def _on(self, values, name):
        return self.when is None or bool(self.when(values, name))

    def read(self, data, i, values, name):
        if not self._on(values, name):
            return i
        for card in self.cards:
            if i >= len(data):
                break
            values.update(card.parse(data[i]))
            i += 1
        return i

    def _last_filled(self, values) -> int:
        """The index of the last card holding data, -1 when none does."""
        return max((k for k, c in enumerate(self.cards) if _card_has_value(c, values)),
                   default=-1)

    def write(self, values, name):
        if not self._on(values, name):
            return []
        return [c.format(values, zero_blank=True)
                for c in self.cards[:self._last_filled(values) + 1]]

    def active(self, values, name):
        if not self._on(values, name):
            return []
        return list(self.cards[:max(self._last_filled(values) + 2, self.shown)])


def _damage_count(values) -> int:
    """``*MAT_ADD_EROSION`` IDAM as a number of card pairs: one GISSMO card for a
    positive value, |IDAM| DIEM pairs for a negative one, none for 0 / blank."""
    idam = values.get("idam")
    if isinstance(idam, float) and idam.is_integer():
        idam = int(idam)
    return idam if isinstance(idam, int) and not isinstance(idam, bool) else 0


class _ErosionTail(_Rule):
    """``*MAT_ADD_EROSION`` cards 3 and on.

    Card 3 is optional; R10 and before carried the damage model on it: IDAM > 0
    is GISSMO, with one more card, IDAM < 0 is |IDAM| DIEM card pairs. LS-DYNA
    still reads them (the R11+ manuals: "still available for backward
    compatibility", the fields now on ``*MAT_ADD_DAMAGE_GISSMO`` / ``_DIEM``).
    Those cards come right after card 3, then the optional cards 4 and 5. Card 3
    is written whenever a later card is -- blank, if need be -- so the others
    keep their places; the damage cards are written whenever IDAM asks for them.
    """

    def __init__(self, cls) -> None:
        self.owner = cls
        self.cards = [cls.DAMAGE_CARD, cls.GISSMO_CARD,
                      *(c for k in range(1, cls.DIEM_NAMED + 1) for c in cls.diem_cards(k)),
                      *cls.TAIL_CARDS]
        self.controls = tuple(f.name for c in [cls.DAMAGE_CARD, *cls.TAIL_CARDS]
                              for f in c.fields)

    def _damage_cards(self, values) -> list[Card]:
        n = _damage_count(values)
        if n > 0:
            return [self.owner.GISSMO_CARD]
        return [c for k in range(1, -n + 1) for c in self.owner.diem_cards(k)]

    def read(self, data, i, values, name):
        if i >= len(data):
            return i
        values.update(self.owner.DAMAGE_CARD.parse(data[i]))
        i = _parse_cards(self._damage_cards(values), data, i + 1, values)
        for card in self.owner.TAIL_CARDS:
            if i >= len(data):
                break
            values.update(card.parse(data[i]))
            i += 1
        return i

    def _tail_count(self, values) -> int:
        tail = self.owner.TAIL_CARDS
        return max((k + 1 for k, c in enumerate(tail) if _card_has_value(c, values)),
                   default=0)

    def write(self, values, name):
        damage = self._damage_cards(values)
        tail = self._tail_count(values)
        if not (damage or tail or _card_has_value(self.owner.DAMAGE_CARD, values)):
            return []
        # A card 3 held only for its place is written as before R11 dropped the
        # damage fields: IDAM and LCREGD zero, the old GISSMO columns blank (a
        # zero there would contradict DMGEXP's and FADEXP's default of 1.0).
        card3 = self.owner.DAMAGE_CARD
        first = (card3.format(values) if _card_has_value(card3, values)
                 else card3.format({"idam": 0, "lcregd": 0}))
        return [first, *(c.format(values, zero_blank=True)
                         for c in [*damage, *self.owner.TAIL_CARDS[:tail]])]

    def active(self, values, name):
        shown = min(self._tail_count(values) + 1, len(self.owner.TAIL_CARDS))
        return [self.owner.DAMAGE_CARD, *self._damage_cards(values),
                *self.owner.TAIL_CARDS[:shown]]


class MaterialKeyword(FieldAccess, Keyword):
    """Base for material keywords.

    Every card of every material is modelled as named fields, so all values are
    editable and round-trip losslessly. The card layout is either declared
    directly as :attr:`LAYOUT` (a list of rules -- for materials with
    conditional / variant / variable-count cards) or synthesised from the simpler
    :attr:`CARDS` / :attr:`OPTION_CARDS` / :attr:`OPTIONAL_CARDS` attributes.
    """
    #: Cards after the modelled ones, kept as tokens.
    compare_collections = {"extra": "position"}

    HAS_TITLE_OPTION = True
    #: The material's id, whatever load curve or table its first fields name.
    identity_fields = ("mid",)
    #: True for a card that *adds* to the material its MID names rather than
    #: defining one (``*MAT_ADD_EROSION``, ``*MAT_ADD_DAMAGE_GISSMO``). Such a
    #: card shares its MID with the material it extends, so an index of
    #: materials by id must not let it stand in for that material.
    EXTENDS_MATERIAL = False
    # LS-DYNA requires a separate ``*MAT_*`` keyword line per material, so each
    # material is written under its own header (not merged into one block).
    GROUPABLE = False
    #: The always-present leading cards (required properties).
    CARDS: list[Card] = []
    #: Cards that exist only when the keyword name carries an option suffix, e.g.
    #: ``{"_WITH_FAILURE": [failure_card]}``. Inserted after :attr:`CARDS` (and
    #: always written while the option is present).
    OPTION_CARDS: dict[str, list[Card]] = {}
    #: Trailing optional cards -- written only up to the last one that holds data,
    #: so a deck that omits them round-trips unchanged.
    OPTIONAL_CARDS: list[Card] = []
    #: How many of :attr:`OPTIONAL_CARDS` an editor shows while they are empty;
    #: the rest appear one at a time as the one before is filled.
    OPTIONAL_SHOWN: int = 1
    #: Explicit rule-based layout (:class:`Req` / :class:`Option` / :class:`When`
    #: / :class:`OptTail`). When ``None`` it is built from the three attributes
    #: above; set it directly for materials the simple form cannot express.
    LAYOUT: list[_Rule] | None = None
    #: Every keyword option the manual lists for this material, in its order,
    #: as name suffixes (``("_LOG_INTERPOLATION", "_STOCHASTIC", ...)``). This is
    #: what makes ``*MAT_024_MIDFAIL_2D`` resolve here: the registry matches any
    #: combination of these, in any order, so the combinations need no aliases.
    #: Options that add no card are listed too -- they still name the material.
    OPTIONS: tuple[str, ...] = ()
    aliases: list[str] = []

    @classmethod
    def _rules(cls) -> list[_Rule]:
        """The ordered card-layout rules for this material class."""
        if cls.LAYOUT is not None:
            return cls.LAYOUT
        rules: list[_Rule] = []
        if cls.CARDS:
            rules.append(Req(*cls.CARDS))
        for suffix, cards in cls.OPTION_CARDS.items():
            rules.append(Option(suffix, *cards))
        if cls.OPTIONAL_CARDS:
            rules.append(OptTail(*cls.OPTIONAL_CARDS, shown=cls.OPTIONAL_SHOWN))
        return rules

    @classmethod
    def _field_names(cls) -> frozenset[str]:
        """Names of every field in the layout (for the attribute proxy).

        Overrides :class:`FieldAccess`'s scan of the class namespace, which only
        finds cards held directly in a list -- a material that states its layout
        as :attr:`LAYOUT` keeps its cards inside the rules, so without this
        ``mat.ro = ...`` would set an ordinary attribute instead of the field.
        """
        cached = cls.__dict__.get("_FIELD_NAMES")
        if cached is not None:
            return cached
        result = frozenset(field.name
                           for rule in cls._rules()
                           for card in rule.cards
                           for field in card.fields)
        cls._FIELD_NAMES = result
        return result

    @classmethod
    def active_cards(cls, values: dict, name: str) -> list[Card]:
        """The cards currently active for the given field ``values`` and ``name``
        (used by the editor to lay out the form)."""
        out: list[Card] = []
        for rule in cls._rules():
            out.extend(rule.active(values, name))
        return out

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """Name-gated option suffixes (for the editor's toggle buttons).

        :attr:`OPTIONS` when the material declares it -- the manual's full list,
        card-adding or not -- otherwise just the suffixes its layout gates cards
        on.
        """
        if cls.OPTIONS:
            return list(cls.OPTIONS)
        return [r.suffix for r in cls._rules() if isinstance(r, Option)]

    @classmethod
    def controlling_fields(cls) -> set[str]:
        """Field names whose value can change which cards are active."""
        fields: set[str] = set()
        for rule in cls._rules():
            fields.update(rule.controls)
        return fields

    def __init__(self, name, values, title=None, extra=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        self.title = title
        #: Trailing (unmodelled) cards are *not* retained: a card past the
        #: modelled layout that is not the next material of the block is
        #: dropped on read -- with a warning naming it (see :meth:`read_block`).
        #: Kept as an (empty) :class:`Cards` so callers that inspect ``extra``
        #: (e.g. graph resolution) still work.
        self.extra = Cards.parse([])

    @property
    def mid(self) -> object:
        """The material id."""
        return self.values.get("mid")

    def __getitem__(self, key: str) -> object:
        return self.values[key]

    def __setitem__(self, key: str, value: object) -> None:
        self.values[key] = value

    def get(self, key: str, default: object = None) -> object:
        return self.values.get(key, default)

    @staticmethod
    def _data(body_lines) -> list[str]:
        # Keep interior blank lines (a required card may legitimately be blank,
        # e.g. *MAT_GENERAL_VISCOELASTIC card 2 when Prony cards follow) so the
        # positional walk stays aligned; only comments and a trailing blank run
        # are stripped.
        data = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        while data and not data[-1].strip():
            data.pop()
        return data

    @classmethod
    def _read_one(cls, data, index, name):
        """One material from ``data[index:]``: ``(keyword, index after it)``."""
        title = None
        if cls.HAS_TITLE_OPTION and name.upper().endswith("_TITLE"):
            title = data[index].rstrip() if index < len(data) else ""
            index += 1
        values: dict[str, object] = {}
        for rule in cls._rules():
            index = rule.read(data, index, values, name)
        return cls(name, values, title), index

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls._read_one(cls._data(body_lines), 0, name)[0]

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        """Every material of the block -- LS-DYNA reads a keyword's data in
        block form, so one ``*MAT_...`` line may carry several.

        After one material's cards, what is left starts the next only if it
        reads as one: its first field an id (a positive integer or a
        ``&parameter``), or, with ``_TITLE``, the line after the title. Anything
        else is a card this layout does not model, and is dropped with a
        warning rather than read as an invented material. Optional trailing
        cards are taken greedily, as the solver takes them, so a material whose
        layout ends in one only ever reads as one per block.
        """
        data = cls._data(body_lines)
        out: list[MaterialKeyword] = []
        index = 0
        while True:
            keyword, after = cls._read_one(data, index, name)
            out.append(keyword)
            index = after
            while index < len(data) and not data[index].strip():
                index += 1                      # blank lines between materials
            if index >= len(data):
                return out
            first = index + (1 if cls.HAS_TITLE_OPTION
                             and name.upper().endswith("_TITLE") else 0)
            if first >= len(data) or not _looks_like_id(data[first]):
                left = len([ln for ln in data[index:] if ln.strip()])
                warnings.warn(
                    f"{name} {keyword.values.get('mid')}: {left} card(s) past the "
                    f"modelled layout are not read and will not be written "
                    f"(first: {data[index].strip()[:40]!r})", stacklevel=2)
                return out

    def write(self) -> list[str]:
        # Each rule emits its cards: required cards are always written (a blank
        # one as zeros, which LS-DYNA requires between a keyword's cards);
        # conditional/optional cards only when active / filled.
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        for rule in type(self)._rules():
            lines.extend(rule.write(self.values, self.name))
        return lines


_ID_TOKEN = re.compile(r"\s*(&\w+|\+?[1-9]\d*)\s*$")


def _looks_like_id(line: str) -> bool:
    """Whether a card's first field is a material id: a positive integer or a
    ``&parameter`` -- not ``0.5``, not ``1.0E-9``, not blank."""
    first = line.split(",")[0] if "," in line else line[:10]
    return bool(_ID_TOKEN.match(first))


@register
class MatElastic(MaterialKeyword):
    """``*MAT_ELASTIC`` (001), with the ``_FLUID`` option.

    Card 1: MID, RO, E, PR, DA, DB, K.
    Card 1.1 (when ``E`` < 0): EFUNC, CNVT, ITERLM -- a negative E makes ``|E|`` a
    load curve of the modulus against the element variable EFUNC names, and the
    two numbers after it are the iteration controls for that. EFUNC is a *label*
    (the manual types it A, e.g. ``P`` for elemental pressure), so it is a text
    field kept verbatim.
    Card 2 (``_FLUID`` option): VC tensor viscosity coefficient, CP cavitation
    pressure.
    """

    keyword = "*MAT_ELASTIC"
    aliases = ["*MAT_001"]
    OPTIONS = ("_FLUID",)
    LAYOUT = [
        Req(_f("#mid", "ro", "e", "pr", "da", "db", "k")),
        When(lambda v, n: (_num(v.get("e")) or 0) < 0,
             _f("$efunc", "cnvt", "?iterlm"), controls=("e",)),
        Option("_FLUID", _f("vc", "cp")),
    ]

    @property
    def is_fluid(self) -> bool:
        return "_FLUID" in self.name.upper()


@register
class MatPiecewiseLinearPlasticity(MaterialKeyword):
    """``*MAT_PIECEWISE_LINEAR_PLASTICITY`` (024).

    All four cards are modelled: the properties, the rate/curve card, and the two
    (mandatory) stress-strain cards -- EPS1..EPS8 (effective plastic strain) and
    ES1..ES8 (the corresponding yield stress). The strain/stress cards are always
    emitted (blank when a load curve ``LCSS`` supplies the curve instead).
    """

    keyword = "*MAT_PIECEWISE_LINEAR_PLASTICITY"
    aliases = ["*MAT_024"]
    #: None of the four adds a card: LOG_INTERPOLATION interpolates the strain
    #: rate in table LCSS logarithmically, STOCHASTIC varies yield and failure
    #: in space, MIDFAIL checks failure only at the shell mid-plane and 2D asks
    #: for actual plane stress. They combine freely, in any order.
    OPTIONS = ("_LOG_INTERPOLATION", "_STOCHASTIC", "_MIDFAIL", "_2D")
    CARDS = [
        _f("#mid", "ro", "e", "pr", "sigy", "etan", "fail", "tdel"),
        _f("c", "p", "#lcss", "#lcsr", "vp", ".", "rfiltf"),
        _f("eps1", "eps2", "eps3", "eps4", "eps5", "eps6", "eps7", "eps8"),
        _f("es1", "es2", "es3", "es4", "es5", "es6", "es7", "es8"),
    ]


@register
class MatDamage2(MaterialKeyword):
    """``*MAT_DAMAGE_2`` (105) -- elastic viscoplastic with continuum damage.

    The elastoplastic part is ``*MAT_024``'s, so cards 1, 2, 4 and 5 match it (the
    properties, the rate/curve card and the mandatory EPS1..EPS8 / ES1..ES8
    stress-strain pair). Card 3 is the CDM addition: EPSD (damage threshold),
    S (damage material constant) and DC (critical damage). All five are required
    and always written; card 2 differs from ``*MAT_024`` in having no VP column.
    """

    keyword = "*MAT_DAMAGE_2"
    aliases = ["*MAT_105"]
    # R16 Vol II p. 2-737 (Card 3: Default "↓"): "S: Damage material constant S.
    # Default = sigma_0/200." sigma_0 is read as SIGY, the yield stress of Card 1;
    # with a stress-strain curve (LCSS) the yield stress comes from the curve,
    # so nothing is claimed then.
    compare_default_rules = {"s": divided("sigy", 200, unless="lcss")}
    CARDS = [
        _f("#mid", "ro", "e", "pr", "sigy", "etan", "fail", "tdel"),
        _f("c", "p", "#lcss", "#lcsr"),
        _f("epsd", "s", "dc"),
        _f("eps1", "eps2", "eps3", "eps4", "eps5", "eps6", "eps7", "eps8"),
        _f("es1", "es2", "es3", "es4", "es5", "es6", "es7", "es8"),
    ]


@register
class MatIsotropicElasticPlastic(MaterialKeyword):
    """``*MAT_ISOTROPIC_ELASTIC_PLASTIC`` (012) -- low-cost isotropic plasticity.

    A single card: shear modulus ``G``, yield stress ``SIGY``, plastic hardening
    modulus ``ETAN`` and bulk modulus ``BULK``. Note it is parameterised by G and
    BULK rather than the E/PR pair most other materials use.
    """

    keyword = "*MAT_ISOTROPIC_ELASTIC_PLASTIC"
    aliases = ["*MAT_012"]
    CARDS = [_f("#mid", "ro", "g", "sigy", "etan", "bulk")]


@register
class MatMuscle(MaterialKeyword):
    """``*MAT_MUSCLE`` (156) -- Hill-type muscle for truss elements.

    Card 1 carries the geometry/strength parameters (initial stretch ratio
    ``SNO``, maximum strain rate ``SRM``, peak isometric stress ``PIS``, strain at
    peak ``SSM``, exponential-rise constant ``CER`` and the parallel damper
    ``DMP``); card 2 the activation and the four dimensionless response terms.

    On card 2 a *negative* value is the absolute value of a load-curve id and a
    non-negative one a constant. The manual types those columns ``F``, but a deck
    writes the curve-id form as a plain integer, so they are modelled as ``number``
    (int or real, whichever was written) -- that keeps ``-100`` from round-tripping
    into ``-100.0`` while still carrying a real constant such as ``1.0``.
    """

    keyword = "*MAT_MUSCLE"
    aliases = ["*MAT_156"]
    CARDS = [
        _f("#mid", "ro", "sno", "srm", "pis", "ssm", "cer", "dmp"),
        _f("?alm", "?sfr", "?svs", "?svr", "?ssp", "#svrst"),
    ]


@register
class MatSimplifiedRubber(MaterialKeyword):
    """``*MAT_SIMPLIFIED_RUBBER/FOAM`` (181), with the ``_WITH_FAILURE`` option.

    Card 1: MID, RO, KM, MU, G, SIGF, REF, PRTEN
    Card 2: SGL, SW, ST, LC/TBID, TENSION, RTYPE, AVGOPT, PR
    Card 3: K, GAMA1, GAMA2, EH -- only with the ``_WITH_FAILURE`` option.
    Card 4 (optional): LCUNLD, HU, SHAPE, STOL, VISCO, HISOUT -- the unloading
    parameters. Written only when filled, and the manual requires it whenever
    card 5 is given, which is what makes the tail unambiguous positionally.
    Card 5 (optional, up to 12): Gi, BETAi, VFLAG -- one relaxation pair per
    card, VFLAG on the first only.

    The layout is the one in the R16 manual (Vol. II, ``*MAT_181``). It was
    previously guessed: card 3 was modelled as ``LCFAIL/DC/FAILTYPE/...``, card
    4 was missing altogether, and card 5 as two cards of eight pairs. A deck
    carrying the unloading card therefore read LCUNLD, HU and SHAPE into GI1,
    BETAI1 and GI2 -- silently, because the values stay in their columns on a
    round trip. It surfaced as a unit conversion: HU (a factor between 0 and 1)
    was scaled as a decay rate and SHAPE as a stress.
    """

    keyword = "*MAT_SIMPLIFIED_RUBBER"
    #: The manual spells the keyword ``*MAT_SIMPLIFIED_RUBBER/FOAM``; decks use
    #: either spelling.
    aliases = ["*MAT_181", "*MAT_SIMPLIFIED_RUBBER/FOAM"]
    #: ``_LOG_LOG_INTERPOLATION`` changes how LS-DYNA interpolates the strain
    #: rate in TBID; it adds no card, so it only needs to be recognised.
    OPTIONS = ("_WITH_FAILURE", "_LOG_LOG_INTERPOLATION")
    CARDS = [
        _f("#mid", "ro", "km", "mu", "g", "sigf", "ref", "prten"),
        _f("?sgl", "?sw", "?st", "?lctbid", "?tension", "?rtype", "?avgopt", "?pr"),
    ]
    #: Present only for ``*MAT_SIMPLIFIED_RUBBER_WITH_FAILURE`` (the failure card).
    OPTION_CARDS = {
        "_WITH_FAILURE": [
            _f("?k", "?gama1", "?gama2", "?eh"),
        ],
    }
    #: Card 4 (unloading), then card 5's up-to-12 relaxation pairs.
    OPTIONAL_CARDS = [
        _f("?lcunld", "?hu", "?shape", "?stol", "?visco", "?hisout"),
        _f("?gi1", "?betai1", "?vflag"),
        *[_f(f"?gi{i}", f"?betai{i}") for i in range(2, 13)],
    ]
    #: The unloading card and the first Prony pair, each to be filled on its
    #: own; the next pair appears once the one before holds a value.
    OPTIONAL_SHOWN = 2


@register
class MatFabric(MaterialKeyword):
    """``*MAT_FABRIC`` (034).

    Cards 1, 2, 3, 5 and 6 are always present. The interleaved cards are
    value-conditional (look-back on Card 3):

    * Card 4 (L, R, C1, C2, C3) -- present if FVOPT < 0
    * Card 7 (LCA..RL) -- present if FORM in {4, 14, -14, 24}
    * Card 8 (LCAA..TCOAT) -- present if FORM = -14

    Card 3's fields 2-3 are named FLC/FAC (they are X2/X3 for an alternate
    porosity form); both round-trip identically since they are ``number`` typed.
    """

    keyword = "*MAT_FABRIC"
    aliases = ["*MAT_034"]
    LAYOUT = [
        Req(_f("#mid", "ro", "ea", "eb", ".", "prba", "prab"),
            _f("gab", ".", ".", "cse", "el", "prl", "lratio", "damp"),
            _f("?aopt", "?flc", "?fac", "?ela", "lnrc", "?form", "?fvopt", "tsrfac")),
        When(lambda v, n: (_num(v.get("fvopt")) or 0) < 0,
             _f("l", "r", "c1", "c2", "c3"), controls=("fvopt",)),
        Req(_f(".", "rgbrth", "a0ref", "?a1", "?a2", "?a3", "?x0", "?x1"),
            _f("v1", "v2", "v3", ".", ".", ".", "beta", "?isrefg")),
        When(lambda v, n: _num(v.get("form")) in (4, 14, -14, 24),
             _f("?lca", "?lcb", "?lcab", "?lcua", "?lcub", "?lcuab", "?rl"),
             controls=("form",)),
        When(lambda v, n: _num(v.get("form")) == -14,
             _f("?lcaa", "?lcbb", "h", "dt", ".", "ecoat", "scoat", "tcoat"),
             controls=("form",)),
    ]


@register
class MatRigid(MaterialKeyword):
    """``*MAT_RIGID`` (020)."""

    keyword = "*MAT_RIGID"
    aliases = ["*MAT_020"]
    # R16 Vol II p. 2-228, Card 1 Default row: N 0, COUPLE 0, M 0 (MID, RO, E, PR: none).
    compare_defaults = {"n": 0.0, "couple": 0.0, "m": 0.0}
    # Three cards: properties, constraints, and the local-axis card (which may be
    # left blank). The blank third card is still emitted so the form stays valid.
    # CMO/CON1/CON2 and card 3's "LCO or A1" all switch between integer codes/ids
    # and reals depending on CMO, so they use the ``number`` type (?) to keep
    # whichever form the deck used. The trailing ALIAS (or RE) column holds either
    # a rigid-body alias *name* or a number, so it is a text field ($) kept verbatim.
    #
    # Card 2 runs the full width the manual gives it: for |CMO| = 2 the constraints
    # act at a point, either the coordinates XSPC/YSPC/ZSPC or (superseding them)
    # the initial position of node SPCNID. Those four columns used to be dropped,
    # so a rigid body constrained about a point lost where.
    CARDS = [
        _f("#mid", "ro", "e", "pr", "n", "couple", "m", "$alias"),
        _f("?cmo", "?con1", "?con2", "?spcnid", "xspc", "yspc", "zspc"),
        _f("?a1", "a2", "a3", "v1", "v2", "v3", "#bndlco"),
    ]


@register
class MatNull(MaterialKeyword):
    """``*MAT_NULL`` (009)."""

    keyword = "*MAT_NULL"
    aliases = ["*MAT_009"]
    CARDS = [_f("#mid", "ro", "pc", "mu", "terod", "cerod", "ym", "pr")]


@register
class MatPlasticKinematic(MaterialKeyword):
    """``*MAT_PLASTIC_KINEMATIC`` (003)."""

    keyword = "*MAT_PLASTIC_KINEMATIC"
    aliases = ["*MAT_003"]
    CARDS = [
        _f("#mid", "ro", "e", "pr", "sigy", "etan", "beta"),
        _f("src", "srp", "fs", "vp"),
    ]


@register
class MatKelvinMaxwellViscoelastic(MaterialKeyword):
    """``*MAT_KELVIN-MAXWELL_VISCOELASTIC`` (061)."""

    keyword = "*MAT_KELVIN-MAXWELL_VISCOELASTIC"
    aliases = ["*MAT_061"]
    CARDS = [_f("#mid", "ro", "bulk", "g0", "gi", "dc", "fo", "so")]


@register
class MatFuChangFoam(MaterialKeyword):
    """``*MAT_FU_CHANG_FOAM`` (083).

    Card 1: MID, RO, E, KCON, TC, FAIL, DAMP, TBID
    Card 2: BVFLAG, SFLAG, RFLAG, TFLAG, PVID, SRAF, REF, HU
    Card 3 depends on the ``_DAMAGE_DECAY`` option:

    * with it -- Card 3a: MINR, MAXR, SHAPE, BETAT, BETAC
    * without it -- Card 3b: D0, N0, N1, N2, N3, C0, C1, C2,
      then Card 4: C3, C4, C5, AIJ, SIJ, MINR, MAXR, SHAPE

    Card 5 (optional): EXPON, RIULD, PDOPT
    """

    keyword = "*MAT_FU_CHANG_FOAM"
    aliases = ["*MAT_083"]
    #: ``_LOG_LOG_INTERPOLATION`` (log-log strain-rate interpolation in TBID) and
    #: ``_PATH_DEPENDENT`` (an incremental 2nd Piola-Kirchhoff update, with TBID
    #: read as a 3D table) add no card; only ``_DAMAGE_DECAY`` changes card 3.
    OPTIONS = ("_DAMAGE_DECAY", "_LOG_LOG_INTERPOLATION", "_PATH_DEPENDENT")
    LAYOUT = [
        Req(_f("#mid", "ro", "e", "kcon", "tc", "fail", "damp", "?tbid"),
            _f("bvflag", "sflag", "rflag", "tflag", "?pvid", "sraf", "ref", "hu")),
        Option("_DAMAGE_DECAY", _f("minr", "maxr", "shape", "betat", "betac")),
        When(lambda v, n: "_DAMAGE_DECAY" not in n.upper(),
             _f("d0", "n0", "n1", "n2", "n3", "c0", "c1", "c2"),
             _f("c3", "c4", "c5", "aij", "sij", "minr", "maxr", "shape")),
        OptTail(_f("expon", "riuld", "pdopt")),
    ]


@register
class MatPlasticityCompressionTension(MaterialKeyword):
    """``*MAT_PLASTICITY_COMPRESSION_TENSION`` (124).

    Card 1: MID, RO, E, PR, C, P, FAIL, TDEL
    Card 2: LCIDC, LCIDT, LCSRC, LCSRT, SRFLAG, LCFAIL, EC, RPCT
    Card 3: PC, PT, PCUTC, PCUTT, PCUTF, --, --, SRFILT
    Card 4: K -- the optional bulk modulus of the viscoelastic material.
    Card 5 (optional, up to 6): Gi, BETAi -- one pair per line, written only
    when filled.

    The layout is the one in the R16 manual (Vol. II, ``*MAT_124``). Cards 3 and
    4 were previously guessed: card 3 ran ``PCUTF/SCUTF/IDAM/DGTYP`` over what
    are two blank columns and SRFILT, and card 4 was modelled as ``STINIT`` plus
    seven ``A`` terms where the manual has a single bulk modulus. A deck setting
    SRFILT or K therefore read it under another name.
    """

    keyword = "*MAT_PLASTICITY_COMPRESSION_TENSION"
    aliases = ["*MAT_124"]
    CARDS = [
        _f("#mid", "ro", "e", "pr", "c", "p", "fail", "tdel"),
        _f("?lcidc", "?lcidt", "?lcsrc", "?lcsrt", "?srflag", "?lcfail", "?ec", "?rpct"),
        _f("?pc", "?pt", "?pcutc", "?pcutt", "?pcutf", ".", ".", "?srfilt"),
        _f("?k"),
    ]
    #: Up to six optional viscoelastic terms, one (Gi, BETAi) pair per line.
    OPTIONAL_CARDS = [_f(f"?gi{i}", f"?betai{i}") for i in range(1, 7)]


@register
class MatSpringMuscle(MaterialKeyword):
    """``*MAT_SPRING_MUSCLE`` (S15) -- a discrete (spring) material.

    ``SV``, ``A``, ``TL``, ``TV`` and ``FPE`` are dual-typed: a positive value is
    a real, a negative value is a load-curve id (its absolute value). They use
    the ``number`` type so the written int/real form is preserved.
    """

    keyword = "*MAT_SPRING_MUSCLE"
    aliases = ["*MAT_S15"]
    CARDS = [
        _f("#mid", "l0", "vmax", "?sv", "?a", "fmax", "?tl", "?tv"),
        _f("?fpe", "lmax", "ksh"),
    ]


@register
class MatSpringElastic(MaterialKeyword):
    """``*MAT_SPRING_ELASTIC`` (S01) -- a linear discrete (spring) material.

    One card: MID and K (the elastic stiffness -- force/displacement, or
    moment/rotation for a rotational spring). Used by ``*ELEMENT_DISCRETE`` /
    ``*SECTION_DISCRETE``.
    """

    keyword = "*MAT_SPRING_ELASTIC"
    aliases = ["*MAT_S01"]
    CARDS = [_f("#mid", "k")]


@register
class MatSpringGeneralNonlinear(MaterialKeyword):
    """``*MAT_SPRING_GENERAL_NONLINEAR`` (S06) -- a general nonlinear spring.

    One card: MID, LCDL / LCDU (the loading / unloading load-curve or table ids),
    BETA (the hardening parameter), and TYI / CYI (the initial tensile /
    compressive yield forces). Used by ``*ELEMENT_DISCRETE``.
    """

    keyword = "*MAT_SPRING_GENERAL_NONLINEAR"
    aliases = ["*MAT_S06"]
    CARDS = [_f("#mid", "#lcdl", "#lcdu", "beta", "tyi", "cyi")]


@register
class MatDamperViscous(MaterialKeyword):
    """``*MAT_DAMPER_VISCOUS`` (S02) -- a linear viscous damper.

    One card: MID and DC (the damping constant). Used by ``*ELEMENT_DISCRETE``.
    """

    keyword = "*MAT_DAMPER_VISCOUS"
    aliases = ["*MAT_S02"]
    CARDS = [_f("#mid", "dc")]


@register
class MatLowDensityFoam(MaterialKeyword):
    """``*MAT_LOW_DENSITY_FOAM`` (057) -- a highly compressible low-density foam.

    Card 1 is the properties (MID, RO, E, LCID, TC, HU, BETA, DAMP); card 2 the
    shape/unloading parameters (SHAPE, FAIL, BVFLAG, ED, BETA1, KCON, REF). LCID
    and BVFLAG are ``number`` typed (a curve id / flag written as int or real).
    """

    keyword = "*MAT_LOW_DENSITY_FOAM"
    aliases = ["*MAT_057"]
    CARDS = [
        _f("#mid", "ro", "e", "?lcid", "tc", "hu", "beta", "damp"),
        _f("shape", "fail", "?bvflag", "ed", "beta1", "kcon", "ref"),
    ]


@register
class MatNonlinearPlasticDiscreteBeam(MaterialKeyword):
    """``*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM`` (068) -- a discrete-beam material.

    Six required cards: the translational/rotational stiffnesses (TKR..RKT, a
    negative value being a load-curve id), the damping and yield (TDR..RYLD), the
    plastic load curves (LCPDR..LCPMT), the force/moment and displacement/rotation
    failure limits (cards 4-5), and the preloads (FOR..MOT). Stiffness and
    load-curve fields are ``number`` typed to preserve their written int/real form.
    """

    keyword = "*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM"
    aliases = ["*MAT_068"]
    CARDS = [
        _f("#mid", "ro", "?tkr", "?tks", "?tkt", "?rkr", "?rks", "?rkt"),
        _f("tdr", "tds", "tdt", "rdr", "rds", "rdt", "?ryld"),
        _f("?lcpdr", "?lcpds", "?lcpdt", "?lcpmr", "?lcpms", "?lcpmt"),
        _f("ffailr", "ffails", "ffailt", "mfailr", "mfails", "mfailt"),
        _f("ufailr", "ufails", "ufailt", "tfailr", "tfails", "tfailt"),
        _f("for", "fos", "fot", "mor", "mos", "mot"),
    ]


@register
class MatSpringNonlinearElastic(MaterialKeyword):
    """``*MAT_SPRING_NONLINEAR_ELASTIC`` (S04) -- a nonlinear elastic spring.

    One card: MID, LCD (force/displacement or moment/rotation load curve or table
    id) and LCR (optional rate-scaling curve). Used by ``*ELEMENT_DISCRETE``.
    """

    keyword = "*MAT_SPRING_NONLINEAR_ELASTIC"
    aliases = ["*MAT_S04"]
    CARDS = [_f("#mid", "#lcd", "#lcr")]


@register
class MatSeatbelt(MaterialKeyword):
    """``*MAT_SEATBELT`` (B01), with the ``_2D`` option.

    Card 1 holds MPUL (mass per unit length), the loading / unloading curve ids
    (LLCID / ULCID) and, optionally, a Young's modulus E for a bending/compression
    stiffness. Card 2 (the bending/compression parameters A, I, J, AS, F, M, R) is
    present only when ``E > 0``.

    The ``_2D`` option models the belt with shells, which LS-DYNA translates into
    a ``*MAT_FABRIC``; it reads two more cards, both about that fabric. Card 3
    (P1DOFF, FORM, ECOAT, TCOAT, SCOAT, EB, PRBA, PRAB) comes with the option;
    card 4 (GAB, the ab shear modulus) is optional after it.
    """

    keyword = "*MAT_SEATBELT"
    aliases = ["*MAT_B01"]
    OPTIONS = ("_2D",)
    LAYOUT = [
        Req(_f("#mid", "mpul", "#llcid", "#ulcid", "lmin", "cse", "damp", "e")),
        When(lambda v, n: (_num(v.get("e")) or 0) > 0,
             _f("a", "i", "j", "as", "f", "m", "r"), controls=("e",)),
        Option("_2D",
               _f("?p1doff", "?form", "ecoat", "tcoat", "scoat", "eb",
                  "prba", "prab")),
        OptTail(_f("gab"), when=lambda v, n: "_2D" in n.upper()),
    ]


@register
class MatSpotweld(MaterialKeyword):
    """``*MAT_SPOTWELD`` (100), with the ``_DAMAGE-FAILURE`` and ``_UNIAXIAL`` options.

    Card 1 is the elastic-plastic properties (MID, RO, E, PR, SIGY, EH, DT,
    TFAIL) and card 2 the failure resultants (EFAIL, NRR, NRS, NRT, MRR, MSS,
    MTT, NF). The resultants are ``number`` typed (a negative value is a
    load-curve id), so the written int/real form is preserved.

    The manual gives card 2 eight variants (2a-2h) whose *names* follow OPT on
    card 3 -- the same eight columns hold SIGAX/SIGTAU, USRV1..USRV6 or the
    notch-stress terms instead of the resultants. They are one card here, under
    the resultant names: the variants are positionally identical, so every one of
    them round-trips, and the layout rules only ever look *back*, while OPT is
    read after card 2.

    ``_DAMAGE-FAILURE`` adds the damage card 3 (RS, OPT, FVAL, TRUE_T, ASFF,
    BETA, DMGOPT), and with it:

    * card 3.1 (FMODE, FFCAP, TTOPT) when DMGOPT = -1 on card 3, and
    * cards 4-5 (USRV7..USRV22) when OPT = 12 or 22.

    Card 3.1 restates DMGOPT in its first column -- card 3 carries -1 there only
    as the flag that this card follows, and the real option is on card 3.1 -- so
    the two columns are separate fields (``DMGOPT`` and ``DMGOPT31``); sharing
    one name would write card 3.1's value back into card 3 and lose the flag.

    ``_UNIAXIAL`` (transverse stresses and strains set to zero) adds no card.
    """

    keyword = "*MAT_SPOTWELD"
    aliases = ["*MAT_100"]
    OPTIONS = ("_DAMAGE-FAILURE", "_UNIAXIAL")
    LAYOUT = [
        Req(_f("#mid", "ro", "e", "pr", "sigy", "eh", "dt", "tfail"),
            _f("efail", "?nrr", "?nrs", "?nrt", "?mrr", "?mss", "?mtt", "?nf")),
        Option("_DAMAGE-FAILURE",
               _f("rs", "?opt", "fval", "true_t", "?asff", "beta", ".",
                  "?dmgopt")),
        When(lambda v, n: ("_DAMAGE-FAILURE" in n.upper()
                           and _num(v.get("dmgopt")) == -1),
             _f("?dmgopt31", "fmode", "ffcap", "?ttopt"),
             controls=("dmgopt",)),
        When(lambda v, n: ("_DAMAGE-FAILURE" in n.upper()
                           and _num(v.get("opt")) in (12, 22)),
             _f(*[f"usrv{i}" for i in range(7, 15)]),
             _f(*[f"usrv{i}" for i in range(15, 23)]),
             controls=("opt",)),
    ]


@register
class MatNonlinearElasticDiscreteBeam(MaterialKeyword):
    """``*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM`` (067) -- a discrete-beam material.

    Card 1-2 give the translational / rotational load-curve ids (force or moment
    as a function of displacement, then of velocity); card 3 the preload
    forces/moments (FOR..MOT). Cards 4-5 (the force / displacement failure limits)
    are optional -- written only when filled -- so a deck that omits them
    round-trips unchanged. The load-curve fields are ``number`` typed to preserve
    their written int/real form.

    Its number is 067. It was aliased as ``*MAT_066``, which is
    ``*MAT_LINEAR_ELASTIC_DISCRETE_BEAM`` -- same card shape, but stiffnesses
    where this one has curve ids, so a linear beam read as this class had its
    stiffnesses followed as curves.
    """

    keyword = "*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM"
    aliases = ["*MAT_067"]
    CARDS = [
        _f("#mid", "ro", "?lcidtr", "?lcidts", "?lcidtt", "?lcidrr", "?lcidrs", "?lcidrt"),
        _f("?lcidtdr", "?lcidtds", "?lcidtdt", "?lcidrdr", "?lcidrds", "?lcidrdt"),
        _f("for", "fos", "fot", "mor", "mos", "mot"),
    ]
    #: Optional failure cards 4-5 (force/moment then displacement/rotation limits).
    OPTIONAL_CARDS = [
        _f("ffailr", "ffails", "ffailt", "mfailr", "mfails", "mfailt"),
        _f("ufailr", "ufails", "ufailt", "tfailr", "tfails", "tfailt"),
    ]


@register
class MatModifiedPiecewiseLinearPlasticity(MaterialKeyword):
    """``*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY`` (123).

    Like ``*MAT_PIECEWISE_LINEAR_PLASTICITY`` (024) but card 2 adds the thinning /
    major-strain failure fields (EPSTHIN, EPSMAJ, NUMINT). Cards 1-4 are the
    properties, the rate/curve card and the two mandatory strain/stress cards
    (EPS1..EPS8 and ES1..ES8), always emitted (blank when a load curve LCSS
    supplies the curve instead).

    Card 5 (LCTSRF, EPS0, TRIAX, IPS, LCEMOD, BETA, RFILTF) is the RTCL/rate
    card, which the manual reads for the ``_PRESTRAIN``, ``_RATE`` and ``_RTCL``
    options -- one card however many of the three are on.
    """

    keyword = "*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY"
    aliases = ["*MAT_123"]
    #: ``_LOG_INTERPOLATION`` and ``_STOCHASTIC`` add no card; the other three
    #: share card 5.
    OPTIONS = ("_LOG_INTERPOLATION", "_PRESTRAIN", "_RATE", "_RTCL",
               "_STOCHASTIC")
    # LCSS / LCSR / NUMINT are typed F in the manual and are often written as a
    # real (e.g. "0.0" for no curve), so they use ``number`` (int or real,
    # whichever was written) rather than a strict integer -- ``int("0.0")`` fails.
    LAYOUT = [
        Req(_f("#mid", "ro", "e", "pr", "sigy", "etan", "fail", "tdel"),
            _f("c", "p", "?lcss", "?lcsr", "vp", "epsthin", "epsmaj", "?numint"),
            _f("eps1", "eps2", "eps3", "eps4", "eps5", "eps6", "eps7", "eps8"),
            _f("es1", "es2", "es3", "es4", "es5", "es6", "es7", "es8")),
        AnyOption(("_PRESTRAIN", "_RATE", "_RTCL"),
                  _f("?lctsrf", "eps0", "triax", "?ips", "?lcemod", "beta",
                     "rfiltf")),
    ]


@register
class MatViscoelastic(MaterialKeyword):
    """``*MAT_VISCOELASTIC`` (006) -- single Maxwell-element viscoelastic.

    Card 1: MID, RO, BULK, G0, GI, BETA (the full card; R16 defines no further
    fields on it).
    """

    keyword = "*MAT_VISCOELASTIC"
    aliases = ["*MAT_006"]
    CARDS = [_f("#mid", "ro", "bulk", "g0", "gi", "beta")]


@register
class MatViscousFoam(MaterialKeyword):
    """``*MAT_VISCOUS_FOAM`` (062).

    Card 1: MID, RO, E1, N1, V2, E2, N2, PR (a single card).
    """

    keyword = "*MAT_VISCOUS_FOAM"
    aliases = ["*MAT_062"]
    CARDS = [_f("#mid", "ro", "e1", "n1", "v2", "e2", "n2", "pr")]


@register
class MatCrushableFoam(MaterialKeyword):
    """``*MAT_CRUSHABLE_FOAM`` (063).

    Card 1: MID, RO, E, PR, LCID, TSC, DAMP, MODEL
    Card 2 (optional): PRP, K, RFILTF, BVFLAG, SRCRT, ESCAL, KT
    ``LCID`` is the load-curve id for nominal stress vs. volumetric strain.
    """

    keyword = "*MAT_CRUSHABLE_FOAM"
    aliases = ["*MAT_063"]
    CARDS = [_f("#mid", "ro", "e", "pr", "#lcid", "tsc", "damp", "?model")]
    OPTIONAL_CARDS = [
        _f("?prp", "k", "rfiltf", "?bvflag", "srcrt", "escal", "?kt"),
    ]


@register
class MatCableDiscreteBeam(MaterialKeyword):
    """``*MAT_CABLE_DISCRETE_BEAM`` (071).

    Card 1: MID, RO, E, LCID, F0, TMAXF0, TRAMP, IREAD
    Card 2 (optional): OUTPUT, TSTART, FRACL0, MXEPS, MXFRC
    A positive ``LCID`` defines force vs. engineering strain; negative defines
    force vs. true strain. ``E`` is used when ``LCID`` is zero.
    """

    keyword = "*MAT_CABLE_DISCRETE_BEAM"
    aliases = ["*MAT_071"]
    #: IREAD is the flag that says whether card 2 follows ("set to 1 to read the
    #: second line of input"), so the card is value-conditional rather than a
    #: trailing optional: an all-default card 2 under IREAD = 1 must still be
    #: written, or LS-DYNA reads the next keyword line in its place.
    LAYOUT = [
        Req(_f("#mid", "ro", "e", "#lcid", "f0", "tmaxf0", "tramp", "#iread")),
        When(lambda v, n: (_num(v.get("iread")) or 0) != 0,
             _f("?output", "tstart", "fracl0", "mxeps", "mxfrc"),
             controls=("iread",)),
    ]


@register
class MatGeneralViscoelastic(MaterialKeyword):
    """``*MAT_GENERAL_VISCOELASTIC`` (076) -- Prony-series viscoelastic.

    Card 1: MID, RO, BULK, PCF, EF, TREF, A, B.
    Card 2 (relaxation): LCID, NT, BSTART, TRAMP, LCIDK, NTK, BSTARTK, TRAMPK --
    may be left blank when the Prony-series cards are used instead.
    Card 3 (``_MOISTURE`` option): MREF, ALPHA, BETA, GAMMA, MST.
    Then up to 18 Prony-series cards, one (Gi, BETAi, Ki, BETAKi) term each,
    written only up to the last term that holds data.
    """

    keyword = "*MAT_GENERAL_VISCOELASTIC"
    aliases = ["*MAT_076"]
    OPTIONS = ("_MOISTURE",)
    LAYOUT = [
        Req(_f("#mid", "ro", "bulk", "pcf", "ef", "tref", "a", "b"),
            _f("?lcid", "#nt", "bstart", "tramp", "?lcidk", "#ntk",
               "bstartk", "trampk")),
        Option("_MOISTURE", _f("mref", "alpha", "beta", "gamma", "mst")),
        OptTail(*[_f(f"?gi{i}", f"?betai{i}", f"?ki{i}", f"?betaki{i}")
                  for i in range(1, 19)]),
    ]


@register
class MatOgdenRubber(MaterialKeyword):
    """``*MAT_OGDEN_RUBBER`` (077_O) -- Ogden rubber, optional linear viscoelasticity.

    Card 1 (required): MID, RO, PR, N, NV, G, SIGF, REF.
    Card 2 (included when PR < 0): TBHYS, LCBI, LCPL, WBI, WPL, D1, D2, D3.
    Then the fit is selected by N:

    * N > 0 -- least-squares fit card 3a: SGL, SW, ST, LCID1, DATA, LCID2,
      BSTART, TRAMP.
    * N = 0 or -1 -- direct material-parameter cards 3b.1 / 3b.2: MU1..MU8 then
      ALPHA1..ALPHA8 (for N = -1 the MUi/ALPHAi are load-curve ids giving the
      parameter as a function of temperature).

    Finally up to 12 optional viscoelastic-constant cards -- (Gi, BETAi) per
    term, with VFLAG on the first card only -- written up to the last term that
    holds data (so an omitted tail round-trips unchanged).
    """

    keyword = "*MAT_OGDEN_RUBBER"
    aliases = ["*MAT_077_O"]
    LAYOUT = [
        Req(_f("#mid", "ro", "pr", "#n", "#nv", "g", "sigf", "ref")),
        When(lambda v, n: (_num(v.get("pr")) or 0) < 0,
             _f("?tbhys", "?lcbi", "?lcpl", "wbi", "wpl", "d1", "d2", "d3"),
             controls=("pr",)),
        When(lambda v, n: (_num(v.get("n")) or 0) > 0,
             _f("sgl", "sw", "st", "?lcid1", "data", "?lcid2", "bstart", "tramp"),
             controls=("n",)),
        When(lambda v, n: (_num(v.get("n")) or 0) in (0, -1),
             _f("?mu1", "?mu2", "?mu3", "?mu4", "?mu5", "?mu6", "?mu7", "?mu8"),
             _f("?alpha1", "?alpha2", "?alpha3", "?alpha4",
                "?alpha5", "?alpha6", "?alpha7", "?alpha8"),
             controls=("n",)),
        OptTail(_f("gi1", "betai1", "#vflag"),
                *[_f(f"gi{i}", f"betai{i}") for i in range(2, 13)]),
    ]


@register
class MatPlasticityWithDamage(MaterialKeyword):
    """``*MAT_PLASTICITY_WITH_DAMAGE`` (081-082), with the ORTHO / RCDC options.

    Card 1: MID, RO, E, PR, SIGY, ETAN, EPPF, TDEL
    Card 2: C, P, LCSS, LCSR, EPPFR, VP, LCDM, NUMINT
    Card 3: EPS1..EPS8 (effective plastic strain points)
    Card 4: ES1..ES8 (corresponding yield stress)
    Card 5: ALPHA, BETA, GAMMA, D0, B, LAMBDA, DS, L -- the Wilkins (RCDC)
    damage constants, which the manual reads for ``_ORTHO_RCDC`` and
    ``_ORTHO_RCDC1980`` only. It used to be modelled as a trailing optional
    card, so the editor offered it under a plain ``*MAT_081``, which has no
    such card.

    ``_ORTHO`` (the orthotropic damage model) is ``*MAT_082``, and the two RCDC
    options are its variants, hence the ``*MAT_082`` aliases. ``_STOCHASTIC``
    (spatially varying yield and failure) adds no card.
    """

    keyword = "*MAT_PLASTICITY_WITH_DAMAGE"
    #: The manual's numeric names for the ORTHO variants: ``*MAT_082`` and, for
    #: the two Wilkins models, ``*MAT_082_RCDC`` / ``*MAT_082_RCDC1980``. They
    #: are registered rather than composed because ``_RCDC`` is not an option of
    #: ``*MAT_082`` -- it is part of that variant's name.
    aliases = ["*MAT_081", "*MAT_082", "*MAT_082_RCDC", "*MAT_082_RCDC1980"]
    #: Each named in full, so every combination the editor can build is a
    #: keyword LS-DYNA accepts (``_RCDC`` alone is not one).
    OPTIONS = ("_ORTHO", "_ORTHO_RCDC", "_ORTHO_RCDC1980", "_STOCHASTIC")
    LAYOUT = [
        Req(_f("#mid", "ro", "e", "pr", "sigy", "etan", "eppf", "tdel"),
            _f("c", "p", "?lcss", "?lcsr", "eppfr", "vp", "?lcdm", "#numint"),
            _f("eps1", "eps2", "eps3", "eps4", "eps5", "eps6", "eps7", "eps8"),
            _f("es1", "es2", "es3", "es4", "es5", "es6", "es7", "es8")),
        # "_RCDC" also matches "_RCDC1980", which reads the same card.
        Option("_RCDC",
               _f("alpha", "beta", "gamma", "d0", "b", "lambda", "ds", "l")),
    ]


@register
class MatAddErosion(MaterialKeyword):
    """``*MAT_ADD_EROSION`` -- add failure/erosion criteria to another material.

    Not a constitutive model: it references the material id ``mid`` it applies
    to. All cards are field-modelled -- the two required ones (the failure
    values) and the optional ones (the IDAM damage selector, the forming and
    strain criteria, and the thermal/flow criteria), each written only when
    filled. ``mid`` is exposed like any material.

    The damage model of R10 and before, which LS-DYNA still reads, is read and
    written when a deck uses it (R9 manual): card 3 then carries DMGTYP, LCSDG,
    ECRIT, DMGEXP, DCRIT and FADEXP; IDAM > 0 (GISSMO) adds the card SIZFLG,
    REFSZ, NAHSV, LCSRS, SHRF, BIAXF, and IDAM < 0 adds ``|IDAM|`` DIEM card pairs
    (``dityp_k, p1_k, p2_k, p3_k`` and ``detyp_k, dctyp_k, q1_k, q2_k``), all
    before cards 4 and 5 (see :class:`_ErosionTail`). R11 moved these to
    ``*MAT_ADD_DAMAGE_GISSMO`` / ``*MAT_ADD_DAMAGE_DIEM``.
    """

    keyword = "*MAT_ADD_EROSION"
    EXTENDS_MATERIAL = True
    CARDS = [
        _f("#mid", "excl", "mxpres", "mneps", "effeps", "voleps", "numfip", "ncs"),
        _f("mnpres", "sigp1", "sigvm", "mxeps", "epssh", "sigth", "impulse", "failtm"),
    ]
    #: Card 3 as R10 and before read it: IDAM, the GISSMO fields DMGTYP .. FADEXP
    #: (blank since R11, which moved them to ``*MAT_ADD_DAMAGE_GISSMO``), LCREGD.
    DAMAGE_CARD = _f("?idam", "?dmgtyp", "?lcsdg", "?ecrit", "dmgexp", "dcrit", "?fadexp",
                     "?lcregd")
    #: IDAM > 0 (GISSMO, R9 manual): element size, history output, rate and
    #: biaxial factors.
    GISSMO_CARD = _f("?sizflg", "refsz", "?nahsv", "?lcsrs", "shrf", "biaxf")
    #: Optional Cards 4-5 (forming and strain criteria; thermal and flow criteria).
    TAIL_CARDS = [
        _f("?lcfld", "nsff", "epsthin", "engcrt", "radcrt",
           "?lceps12", "?lceps13", "?lcepsmx"),
        _f("dteflt", "volfrac", "mxtmp", "dtmin", "?ffunc", "diagr", "edger"),
    ]
    #: How many DIEM card pairs (IDAM < 0) have named fields for the editor and
    #: the unit catalog; any number is read and written.
    DIEM_NAMED = 10

    @staticmethod
    def diem_cards(k: int) -> list[Card]:
        """The ``k``-th (from 1) DIEM card pair of IDAM < 0 (R9 manual Cards 5-6):
        damage initiation ``DITYP, P1, P2, P3`` and evolution ``DETYP, DCTYP, Q1,
        Q2``, fields suffixed ``_k``."""
        return [_f(f"?dityp_{k}", f"?p1_{k}", f"p2_{k}", f"p3_{k}"),
                _f(f"?detyp_{k}", f"?dctyp_{k}", f"?q1_{k}", f"q2_{k}")]

    @classmethod
    def _rules(cls) -> list[_Rule]:
        return [Req(*cls.CARDS), _ErosionTail(cls)]


@register
class MatAddDamageGissmo(MaterialKeyword):
    """``*MAT_ADD_DAMAGE_GISSMO`` (+ ``_STOCHASTIC``) -- GISSMO damage/failure.

    Adds the "generalized incremental stress-state dependent damage model" to
    another material (referenced by ``mid``); it is not a constitutive model of
    its own. The two required cards (damage driver / softening parameters) plus
    the two optional cards (rate & biaxiality, and the regularization triaxiality
    range) are fully field-modelled -- no verbatim. Fields that the manual allows
    to be a load-curve / table id or a signed value use the ``number`` type so an
    integer id and a real value both round-trip. The ``_STOCHASTIC`` option (see
    :attr:`is_stochastic`) adds no card; it selects spatially varying failure via
    ``*DEFINE_STOCHASTIC_VARIATION``.
    """

    keyword = "*MAT_ADD_DAMAGE_GISSMO"
    EXTENDS_MATERIAL = True
    OPTIONS = ("_STOCHASTIC",)
    # Card 1's second column is unused: the manual runs MID, --, DTYP, REFSZ,
    # NUMFIP, VOLFRAC. It was modelled without the gap, so every field after MID
    # sat one column early -- DTYP read REFSZ's number and VOLFRAC was dropped.
    CARDS = [
        _f("#mid", ".", "?dtyp", "refsz", "?numfip", "volfrac", "tetsf"),
        _f("?lcsdg", "?ecrit", "dmgexp", "dcrit", "?fadexp",
           "?lcregd", "?instf", "?lcsoft"),
    ]
    #: Optional Cards 3-4 (rate/biaxiality; regularization range), written when filled.
    OPTIONAL_CARDS = [
        _f("?lcsrs", "shrf", "biaxf", "?lcdlim", "?midfail", "?hisvn", "soft", "?lp2bi"),
        _f("rgtr1", "rgtr2"),
    ]

    @property
    def is_stochastic(self) -> bool:
        """True when the ``_STOCHASTIC`` option is present (spatially varying failure)."""
        return "_STOCHASTIC" in self.name.upper()
