"""``*INTEGRATION_BEAM`` and ``*INTEGRATION_SHELL`` -- user integration rules.

A section says *how many* points it integrates over; these say *where* they are
and what weight each carries, which is how a layered composite, a tailored
thickness distribution or a standard structural profile is built. A rule is
named by its ``IRID`` and reached from the section that uses it -- a negative
``QR`` on ``*SECTION_SHELL``, a negative ``QR/IRID`` on ``*SECTION_BEAM`` --
which is the one place in the deck where the *sign* of a field says what kind of
thing the number is.

Both are a header card and then as many point cards as the header asks for, so
both are :class:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword`\\ s: the
count is a value (``NIP``), and under ``ESOP = 1`` or a standard cross section
there are no point cards at all.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, whole
from ..core.registry import register
from ..core.structured import Bound, LayoutKeyword


@register
class IntegrationShellKeyword(LayoutKeyword):
    """``*INTEGRATION_SHELL`` -- where a shell's through-thickness points sit.

    Card 1 names the rule and states how many points it has; each point card
    gives the point's normalised coordinate through the thickness, its weight
    (the fraction of the thickness it stands for) and, optionally, a part id of
    its own -- which is how a layered shell gives each layer its own material
    without giving it elements.

    ``ESOP = 1`` asks LS-DYNA to space the points equally instead, and then the
    point cards are not there to read.

    Examples
    --------
    >>> kw = IntegrationShellKeyword.from_block(
    ...     "*INTEGRATION_SHELL", "*INTEGRATION_SHELL",
    ...     ["         7         2",
    ...      "      -0.5       0.5        11",
    ...      "       0.5       0.5        12"])
    >>> kw.irid, kw.nip, [row["pid"] for row in kw.rows("point")]
    (7, 2, [11, 12])
    >>> kw.write()[2]
    '      -0.5       0.5        11'
    """
    compare_collections = {"cards": "position"}

    keyword = "*INTEGRATION_SHELL"
    CARD1 = Card(
        Field("irid", int, 10),
        Field("nip", int, 10),
        Field("esop", int, 10),
        Field("failopt", int, 10),
    )
    POINT = Card(Field("s", float, 10), Field("wf", float, 10), Field("pid", int, 10))
    CARD1_LIMITS = {"esop": Bound(0, 1)}
    CARD1_UNBOUNDED = {"nip": "a laminate's through-thickness point count runs past 100 plies"}

    def layout(self):
        if whole(self.values.get("esop"), 0) == 1:
            return []                          # equally spaced: nothing to read
        return [("point", self.POINT)] * whole(self.values.get("nip"), 0)


@register
class IntegrationBeamKeyword(LayoutKeyword):
    """``*INTEGRATION_BEAM`` -- where a beam's cross-section points sit.

    Card 1 names the rule, states how many integration points it has and, with
    ``ICST``, may instead select one of the manual's twenty-two standard
    cross sections -- an I-shape, a channel, a tube. Those two are alternatives:
    a standard section carries its dimensions on a card of its own (``D1``..
    ``D6``, plus the reference surfaces ``SREF`` / ``TREF``) and has no point
    cards, while a rule written out by hand has ``NIP`` of them, each giving a
    point's position in the cross section, the fraction of the area it stands for
    and an optional part id.

    Examples
    --------
    >>> kw = IntegrationBeamKeyword.from_block(
    ...     "*INTEGRATION_BEAM", "*INTEGRATION_BEAM",
    ...     ["         7         2       1.0",
    ...      "      -0.5      -0.5      0.25",
    ...      "       0.5       0.5      0.75"])
    >>> kw.irid, kw.nip, [row["wf"] for row in kw.rows("point")]
    (7, 2, [0.25, 0.75])
    >>> standard = IntegrationBeamKeyword.from_block(
    ...     "*INTEGRATION_BEAM", "*INTEGRATION_BEAM",
    ...     ["         8         0       0.0         1         2",
    ...      "      10.0       5.0       1.0       1.0"])
    >>> standard.icst, standard.rows("section")[0]["d1"]
    (1, 10.0)
    """
    #: Cards in the manual's order: an integration point per card.
    compare_collections = {"cards": "position"}

    keyword = "*INTEGRATION_BEAM"
    CARD1 = Card(
        Field("irid", int, 10),
        Field("nip", int, 10),
        Field("ra", float, 10),
        Field("icst", int, 10),
        Field("k", int, 10),
    )
    #: The standard cross section's dimensions, read when ICST is nonzero.
    SECTION = Card(
        Field("d1", float, 10), Field("d2", float, 10), Field("d3", float, 10),
        Field("d4", float, 10), Field("sref", float, 10), Field("tref", float, 10),
        Field("d5", float, 10), Field("d6", float, 10),
    )
    POINT = Card(Field("s", float, 10), Field("t", float, 10),
                 Field("wf", float, 10), Field("pid", int, 10))
    #: ICST selects one of the manual's twenty-two standard cross sections.
    CARD1_LIMITS = {"icst": Bound(0, 22)}

    def layout(self):
        if whole(self.values.get("icst"), 0) > 0:
            # A standard section states its shape instead of its points, and the
            # manual asks for NIP and the relative area to be zero with it.
            return [("section", self.SECTION)]
        return [("point", self.POINT)] * whole(self.values.get("nip"), 0)
