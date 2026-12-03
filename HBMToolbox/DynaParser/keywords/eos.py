"""The ``*EOS_*`` equation-of-state keywords (10-column fields, ``_TITLE`` option).

Implemented: ``*EOS_GRUNEISEN`` (form 4). Other EOS forms can be added as needed.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field
from ..core.registry import register
from ..core.structured import CardKeyword


@register
class EosGruneisen(CardKeyword):
    """``*EOS_GRUNEISEN`` -- Gruneisen equation of state (form 4).

    Card 1: ``EOSID, C, S1, S2, S3, GAMMA0, A, E0``; Card 2: ``V0`` (field 1) and
    ``LCID`` (field 3; field 2 is unused), the energy-deposition-rate curve.
    """

    keyword = "*EOS_GRUNEISEN"
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("eosid", int, 10),
            Field("c", float, 10),
            Field("s1", float, 10),
            Field("s2", float, 10),
            Field("s3", float, 10),
            Field("gamma0", float, 10),
            Field("a", float, 10),
            Field("e0", float, 10),
        ),
        Card(
            Field("v0", float, 10),
            Field("unused", float, 10),  # column 2 is not used
            Field("lcid", int, 10),
        ),
    ]
