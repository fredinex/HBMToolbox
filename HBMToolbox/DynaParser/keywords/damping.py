"""The ``*DAMPING_*`` keywords."""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, whole
from ..core.registry import register
from ..core.structured import CardKeyword


@register
class DampingPartStiffnessKeyword(CardKeyword):
    """``*DAMPING_PART_STIFFNESS`` (+ ``_SET``) -- stiffness-proportional damping.

    Card: ``PID/PSID`` (a part id, or a part-set id with the ``_SET`` option) and
    the damping coefficient ``COEF``.
    """

    keyword = "*DAMPING_PART_STIFFNESS"
    aliases = ["*DAMPING_PART_STIFFNESS_SET"]
    identity_fields = ("pid",)           # one per part (or part set, under _SET)
    GROUPABLE = False
    CARDS = [Card(Field("pid", int, 10), Field("coef", float, 10))]

    @property
    def is_set(self) -> bool:
        """True when ``PID`` refers to a part set (the ``_SET`` option)."""
        return "_SET" in self.name.upper()


@register
class DampingGlobalKeyword(CardKeyword):
    """``*DAMPING_GLOBAL`` -- mass-weighted global system damping.

    Applies mass-weighted nodal damping to every deformable node and to the mass
    centre of each rigid body. Single card: ``LCID`` (a ``*DEFINE_CURVE`` giving
    the damping constant vs. time; ``0`` means the constant ``VALDMP`` is used
    instead), ``VALDMP`` (the constant damping constant Ds), and the per-direction
    scale factors ``STX/STY/STZ`` (translational) and ``SRX/SRY/SRZ`` (rotational).
    """

    keyword = "*DAMPING_GLOBAL"
    identity_fields = ()                 # LCID is a curve it refers to
    GROUPABLE = False
    CARDS = [
        Card(
            Field("lcid", int, 10),
            Field("valdmp", float, 10),
            Field("stx", float, 10),
            Field("sty", float, 10),
            Field("stz", float, 10),
            Field("srx", float, 10),
            Field("sry", float, 10),
            Field("srz", float, 10),
        )
    ]


@register
class DampingPartMassKeyword(CardKeyword):
    """``*DAMPING_PART_MASS`` (+ ``_SET``) -- mass-weighted damping of a part
    (or, with ``_SET``, of a part set).

    Card 1: ``PID/PSID``, ``LCID`` (the damping constant vs time), ``SF`` (its
    scale factor), ``FLAG`` and ``STRUCT`` (1: damp only the structural mass,
    not what ``*ELEMENT_MASS`` added); with ``FLAG = 1`` card 2 scales each direction
    (``STX .. SRZ``). Several definitions may share one block.

    >>> kw = DampingPartMassKeyword.read_block("*DAMPING_PART_MASS_SET",
    ...     "*DAMPING_PART_MASS_SET", ["         5       100", "         6       101"
    ...     "       1.0         1", "       1.0       1.0       0.0"])
    >>> [(k["pid"], k["lcid"], k["flag"]) for k in kw]
    [(5, 100, None), (6, 101, 1)]
    >>> kw[1].write()[-1]
    '       1.0       1.0       0.0'
    """

    keyword = "*DAMPING_PART_MASS"
    aliases = ["*DAMPING_PART_MASS_SET"]
    identity_fields = ("pid",)
    GROUPABLE = False
    CARDS = [Card(Field("pid", int, 10), Field("lcid", int, 10),
                  Field("sf", float, 10, default=1.0), Field("flag", int, 10),
                  Field("struct", int, 10))]
    #: Card 2, read and written only when ``FLAG = 1``.
    SCALE_CARD = Card(*(Field(n, float, 10) for n in ("stx", "sty", "stz",
                                                      "srx", "sry", "srz")))

    @property
    def is_set(self) -> bool:
        """True when ``PID`` refers to a part set (the ``_SET`` option)."""
        return "_SET" in self.name.upper()

    def _scaled(self) -> bool:
        return whole(self.values.get("flag")) == 1   # a &parameter resolved while read

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        from ..core.table import as_lines

        data = [ln for ln in as_lines(body_lines)
                if ln.strip() and not ln.lstrip().startswith("$")]
        out, i = [], 0
        while i < len(data):
            values = dict(cls.CARDS[0].parse(data[i]))
            i += 1
            kw = cls(name, values)
            if kw._scaled() and i < len(data):
                values.update(cls.SCALE_CARD.parse(data[i]))
                i += 1
                kw = cls(name, values)
            out.append(kw)
        return out or [cls(name, {})]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls.read_block(keyword_line, name, body_lines)[0]

    def write(self) -> list[str]:
        lines = [self.name, self.CARDS[0].format(self.values)]
        if self._scaled():
            lines.append(self.SCALE_CARD.format(self.values))
        return lines

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        # The editor shows both cards; card 2 is written only with FLAG = 1.
        return [*cls.CARDS, cls.SCALE_CARD]
