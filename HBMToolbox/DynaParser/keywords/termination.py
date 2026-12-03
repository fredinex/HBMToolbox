"""The ``*TERMINATION_*`` keywords.

Implemented: ``*TERMINATION_SENSOR`` -- the run ends when a ``*SENSOR_SWITCH``
flips.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field
from ..core.registry import register
from ..core.structured import CardKeyword


@register
class TerminationSensorKeyword(CardKeyword):
    """``*TERMINATION_SENSOR`` -- end the run when switch ``SWITID`` (a
    ``*SENSOR_SWITCH``) flips. Several may share one block.

    >>> [k["switid"] for k in TerminationSensorKeyword.read_block(
    ...     "*TERMINATION_SENSOR", "*TERMINATION_SENSOR", ["      1000", "      1001"])]
    [1000, 1001]
    """

    keyword = "*TERMINATION_SENSOR"
    identity_fields = ()
    GROUPABLE = False
    CARDS = [Card(Field("switid", int, 10))]
