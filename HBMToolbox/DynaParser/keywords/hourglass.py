"""The ``*HOURGLASS`` keyword (10-column fields, ``_TITLE`` option supported)."""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field
from ..core.registry import register
from ..core.structured import CardKeyword
from ..defaults.rules import same_as


@register
class HourglassKeyword(CardKeyword):
    """``*HOURGLASS`` -- HGID, IHQ, QM, IBQ, Q1, Q2, QB/VDC, QW."""

    keyword = "*HOURGLASS"
    HAS_TITLE_OPTION = True
    # R16 Vol I p. 24-119 (the *HOURGLASS Card 1 Default row: HGID 0, IHQ
    # "Rem 9", QM .10, IBQ "not used", Q1 1.5, Q2 0.06, QB/VDC "QM, 0.", QW "QM").
    # IHQ's default is a remark (it depends on the element type) and QB/VDC
    # share a column (QB for shells, VDC for solids: a different default each),
    # so neither is claimed.
    compare_defaults = {"qm": 0.1, "q1": 1.5, "q2": 0.06}
    # QW defaults to QM (same Default row), and QM itself to 0.10.
    compare_default_rules = {"qw": same_as("qm", fallback=0.1)}
    CARDS = [
        Card(
            Field("hgid", int, 10),
            Field("ihq", int, 10),
            Field("qm", float, 10),
            Field("ibq", int, 10),
            Field("q1", float, 10),
            Field("q2", float, 10),
            Field("qb", float, 10),
            Field("qw", float, 10),
        )
    ]
