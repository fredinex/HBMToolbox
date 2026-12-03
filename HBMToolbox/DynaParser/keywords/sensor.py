"""The ``*SENSOR_*`` keywords.

Implemented: ``*SENSOR_DEFINE_FORCE`` (a force-transducer sensor) and
``*SENSOR_SWITCH`` (a threshold on a sensor). The ``_UPDATE``
option adds a second card (``BIRTH``, ``DEATH``, ``DTUPD``) controlling the value
update window/frequency. Several sensors may be listed under one keyword.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field
from ..core.registry import register
from ..core.structured import CardKeyword


@register
class SensorDefineForceKeyword(CardKeyword):
    """``*SENSOR_DEFINE_FORCE`` (+ ``_UPDATE``) -- a force-transducer sensor.

    ``FTYPE`` and ``VID`` are alphanumeric (e.g. ``CONTACT`` / ``XMOMENT``), so
    they are kept as strings. The ``_UPDATE`` option appends the birth/death/
    update-frequency card.

    ``VID`` written as digits is a ``*DEFINE_VECTOR`` id: the id registry reads
    it as one (renumbering, validation) while the field stays text, so a word
    and a rewritten id both round-trip.
    """

    keyword = "*SENSOR_DEFINE_FORCE"
    aliases = ["*SENSOR_DEFINE_FORCE_UPDATE"]
    CARDS = [
        Card(
            Field("sensid", int, 10),
            Field("ftype", str, 10),
            Field("typeid", int, 10),
            Field("vid", str, 10),
            Field("crd", int, 10),
        ),
    ]
    # Card 2, present only with the _UPDATE option.
    UPDATE_CARD = Card(
        Field("birth", float, 10),
        Field("death", float, 10),
        Field("dtupd", float, 10),
    )

    @property
    def is_update(self) -> bool:
        """True when the ``_UPDATE`` option (the birth/death card) is present."""
        return "_UPDATE" in self.name.upper()

    @classmethod
    def _cards_for(cls, name: str) -> list[Card]:
        if "_UPDATE" in name.upper():
            return [*cls.CARDS, cls.UPDATE_CARD]
        return cls.CARDS


@register
class SensorSwitchKeyword(CardKeyword):
    """``*SENSOR_SWITCH`` -- a switch that flips when a sensor's value passes
    a threshold: ``SWITID``, ``SENSID``, ``LOGIC`` (``LT`` / ``GT``), ``VALUE``,
    ``FILTRID``, ``TIMWIN`` (how long the condition must hold) and ``TDELAY``
    (how long the flip waits then). Column 2 is unused in R16; older decks
    write ``SENSOR`` there, which is kept as ``TYPE``. ``VALUE`` is in the
    units of what the sensor measures."""

    keyword = "*SENSOR_SWITCH"
    identity_fields = ("switid",)
    GROUPABLE = False
    CARDS = [Card(Field("switid", int, 10), Field("type", str, 10),
                  Field("sensid", int, 10), Field("logic", str, 10),
                  Field("value", float, 10), Field("filtrid", int, 10),
                  Field("timwin", float, 10), Field("tdelay", float, 10))]
