"""The ``*RIGIDWALL_PLANAR`` keyword and its options.

A planar rigid wall is defined by two required cards -- the affected node set and
control flags (NSID, NSIDEX, BOXID, OFFSET, BIRTH, DEATH, RWKSF), then the tail
and head points of its normal plus friction (XT..ZH, FRIC, WVEL). Each option
adds cards after them, in a fixed order whatever order the options appear in the
name: ``_ORTHO`` two (orthotropic friction and the direction it is measured in),
``_FINITE`` one (the wall's extent), ``_MOVING`` one (its mass and initial
velocity) and ``_FORCES`` one (where the contact force is reported).

``_ID`` prepends a wall-id card and ``_DISPLAY`` adds none -- it asks LS-DYNA to
build a rigid body in the wall's shape so a moving wall can be seen.

The options combine and their order in the name is the user's, which is what
:data:`OPTIONS` is for: the combinations are matched rather than registered.
Until they were, every one of them was an unsupported keyword -- and an
unsupported keyword is dropped on write, so a moving wall left the deck.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, number
from ..core.keyword import Keyword
from ..core.registry import register


@register
class RigidwallPlanarKeyword(Keyword):
    """``*RIGIDWALL_PLANAR`` (+ ``_ID``) -- a stationary planar rigid wall.

    Values are addressed with ``kw["nsid"]``, ``kw["xt"]`` etc. The optional
    wall id (``_ID`` option) is ``kw["rwid"]``.
    """
    #: Lines the class does not model, kept as text.
    compare_collections = {"extra": "position"}

    keyword = "*RIGIDWALL_PLANAR"
    #: Every option the manual lists, in the order their cards are read. The
    #: registry matches any combination of them in any order (see
    #: :func:`~HBMToolbox.DynaParser.core.registry._resolve_options`), which is
    #: what the manual asks for: "the ordering of the options in the keyword
    #: name is unimportant".
    OPTIONS = ("_ORTHO", "_FINITE", "_MOVING", "_FORCES", "_DISPLAY", "_ID")
    ID_CARD = Card(Field("rwid", int, 10))
    CARD1 = Card(
        Field("nsid", int, 10), Field("nsidex", int, 10), Field("boxid", int, 10),
        Field("offset", float, 10), Field("birth", float, 10), Field("death", float, 10),
        Field("rwksf", float, 10))
    CARD2 = Card(
        Field("xt", float, 10), Field("yt", float, 10), Field("zt", float, 10),
        Field("xh", float, 10), Field("yh", float, 10), Field("zh", float, 10),
        Field("fric", float, 10), Field("wvel", float, 10))
    #: ``(option, cards)`` in the order the manual reads them. The order here is
    #: the card order, which is fixed; the order in the *name* is not, and does
    #: not reach this.
    OPTION_CARDS = (
        ("_ORTHO", (
            Card(Field("sfrica", float, 10), Field("sfricb", float, 10),
                 Field("dfrica", float, 10), Field("dfricb", float, 10),
                 Field("decaya", float, 10), Field("decayb", float, 10)),
            Card(Field("node1", number, 10), Field("node2", number, 10),
                 Field("d1", float, 10), Field("d2", float, 10),
                 Field("d3", float, 10)),
        )),
        ("_FINITE", (
            Card(Field("xhev", float, 10), Field("yhev", float, 10),
                 Field("zhev", float, 10), Field("lenl", float, 10),
                 Field("lenm", float, 10)),
        )),
        ("_MOVING", (
            Card(Field("mass", float, 10), Field("v0", float, 10)),
        )),
        ("_FORCES", (
            Card(Field("soft", number, 10), Field("ssid", number, 10),
                 Field("n1", number, 10), Field("n2", number, 10),
                 Field("n3", number, 10), Field("n4", number, 10)),
        )),
    )

    @classmethod
    def option_suffixes(cls) -> list[str]:
        """The options a card editor toggles (``_DISPLAY`` adds no card)."""
        return list(cls.OPTIONS)

    @classmethod
    def active_cards(cls, values, name: str) -> list[Card]:
        """The cards a wall named ``name`` has, in the order they are written."""
        return (([cls.ID_CARD] if "_ID" in name.upper() else [])
                + [cls.CARD1, cls.CARD2] + cls._option_cards(name))

    @classmethod
    def _option_cards(cls, name: str):
        """The option cards this wall carries, in card order."""
        upper = name.upper()
        return [card for option, cards in cls.OPTION_CARDS if option in upper
                for card in cards]

    def __init__(self, name, values, extra=None) -> None:
        super().__init__(name)
        self.values = dict(values)
        #: Any cards past the two base cards (ORTHO / FINITE / MOVING / FORCES),
        #: kept verbatim so those options round-trip even though they are unmodelled.
        self.extra = list(extra or [])

    @property
    def is_id(self) -> bool:
        return "_ID" in self.name.upper()

    def __getitem__(self, key):
        return self.values[key]

    def get(self, key, default=None):
        return self.values.get(key, default)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        index = 0
        values: dict = {}
        if "_ID" in name.upper():
            values.update(cls.ID_CARD.parse(data[index] if index < len(data) else ""))
            index += 1
        values.update(cls.CARD1.parse(data[index] if index < len(data) else ""))
        index += 1
        values.update(cls.CARD2.parse(data[index] if index < len(data) else ""))
        index += 1
        for card in cls._option_cards(name):
            values.update(card.parse(data[index] if index < len(data) else ""))
            index += 1
        return cls(name, values, data[index:])

    def write(self) -> list[str]:
        lines = [self.name]
        if self.is_id:
            lines.append(self.ID_CARD.format(self.values))
        lines.append(self.CARD1.format(self.values))
        lines.append(self.CARD2.format(self.values))
        for card in self._option_cards(self.name):
            lines.append(card.format(self.values))
        lines.extend(self.extra)
        return lines
