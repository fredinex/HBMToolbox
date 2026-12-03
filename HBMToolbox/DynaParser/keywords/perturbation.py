"""``*PERTURBATION_MAT`` / ``_NODE`` / ``_SHELL_THICKNESS`` -- a stochastic field.

A model built from a perfect mesh buckles in whatever direction round-off
chooses. These keywords put a small, *stated* imperfection on it instead -- a
harmonic ripple, a spectral field with a correlation structure, a random draw, or
a field read from a file -- so the instability it triggers is the one the analyst
described rather than the one the arithmetic happened to.

The three options differ only in what is perturbed and therefore in what card 1
names: a part's material parameter (``MAT``), the coordinates of a node set
(``NODE``) or the thickness of a shell set (``SHELL_THICKNESS``). They are three
classes here for that reason -- the id on card 1 is a part, a node set and a
shell set respectively, and a registry that called them all "the second field"
could not follow any of them through a renumber.

What follows card 1 is chosen by ``TYPE``, not by the keyword name, so these are
:class:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword`\\ s: a harmonic
field (1) takes as many amplitude cards as the deck writes, a fade (2) one, a
file name (3) one, a spectral field (4) a card plus one to three correlation
functions chosen by its correlation structure, and a random draw (8) one.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, whole
from ..core.registry import register
from ..core.structured import LayoutKeyword


class _PerturbationKeyword(LayoutKeyword):
    """Shared card-2 handling: which cards follow is a matter of ``TYPE``.

    A subclass states card 1, whose only difference between the three options is
    the id in its second column.
    """

    #: One perturbation per block: the harmonic form reads amplitude cards to
    #: the next keyword, so there is no second definition to find after it.
    GROUPABLE = False
    #: TYPE = 1, the harmonic field: amplitude, and a wavelength and offset per axis.
    HARMONIC = Card(
        Field("ampl", float, 10),
        Field("xwl", float, 10), Field("xoff", float, 10),
        Field("ywl", float, 10), Field("yoff", float, 10),
        Field("zwl", float, 10), Field("zoff", float, 10),
    )
    #: TYPE = 2: how far a faded perturbation fades over.
    FADE = Card(Field("fade", float, 10))
    #: TYPE = 3: the file the perturbations are read from.
    FILE = Card(Field("fname", str, 80))
    #: TYPE = 4: the correlation structure, its elliptic constants and the seed.
    SPECTRAL = Card(
        Field("cstype", int, 10), Field("ellip1", float, 10),
        Field("ellip2", float, 10), Field("rnd", int, 10),
    )
    #: TYPE = 4: one correlation function and its constants, per structure below.
    CORRELATION = Card(
        Field("cftype", int, 10), Field("cfc1", float, 10),
        Field("cfc2", float, 10), Field("cfc3", float, 10),
    )
    #: TYPE = 8: the amplitude of the random draw, and which distribution it is.
    RANDOM = Card(Field("ampl", float, 10), Field("dtype", float, 10))
    #: CSTYPE -> how many correlation-function cards follow it. A product field
    #: describes each axis with its own function; the 2D ones share one between
    #: two axes and give the third its own; the elliptic ones carry the ellipse
    #: on the spectral card and need one function.
    CORRELATION_CARDS = {1: 1, 2: 3, 3: 2, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1, 9: 1}

    #: How many harmonic cards were read. The manual takes "as many as
    #: necessary", so the deck says how many there are and this remembers it --
    #: nothing on the cards themselves marks the last one.
    harmonics = 1

    def __init__(self, name, values, cards=None, harmonics: int = 1) -> None:
        super().__init__(name, values, cards)
        self.harmonics = max(1, harmonics)

    @property
    def type(self) -> int:
        """The perturbation type: what card 2 is, and how many of it there are."""
        return whole(self.values.get("type"), 1)

    def layout(self):
        kind = self.type
        if kind == 1:
            return [("harmonic", self.HARMONIC)] * self.harmonics
        if kind == 2:
            return [("fade", self.FADE)]
        if kind == 3:
            return [("file", self.FILE)]
        if kind == 4:
            cstype = whole(self.values.get("cstype"), 0)
            return ([("spectral", self.SPECTRAL)]
                    + [("correlation", self.CORRELATION)]
                    * self.CORRELATION_CARDS.get(cstype, 1))
        if kind == 8:
            return [("random", self.RANDOM)]
        return []

    @classmethod
    def read_block(cls, keyword_line, name, body_lines):
        from ..core.table import as_lines

        data = [ln for ln in as_lines(body_lines)
                if ln.strip() and not ln.lstrip().startswith("$")]
        out: list[_PerturbationKeyword] = []
        index = 0
        while index < len(data):
            keyword = cls(name, cls.CARD1.parse(data[index]))
            index += 1
            if keyword.type == 1:
                # The harmonic field takes "as many cards as necessary", which
                # means to the end of the block: nothing on a card marks the
                # last one, so a second definition cannot follow one and every
                # remaining card is a harmonic of this one.
                keyword.harmonics = max(1, len(data) - index)
            elif keyword.type == 4 and index < len(data):
                # A spectral field's correlation-card count is on its own card
                # 2, which the layout needs before it can say what follows -- so
                # that card is read first and the layout grows around it.
                keyword.values.update(cls.SPECTRAL.parse(data[index]))
            for _kind, card in keyword.layout():
                if index >= len(data):
                    break                     # a truncated deck: read what is there
                keyword.cards.append(card.parse(data[index]))
                index += 1
            out.append(keyword)
        return out or [cls(name, cls.CARD1.parse(""))]

    def write(self) -> list[str]:
        lines = [self.name, self.CARD1.format(self.values)]
        for (kind, card), row in zip(self.layout(), self.cards, strict=False):
            # The spectral card's values live on card 1's mapping, because the
            # layout below it is chosen by CSTYPE.
            lines.append(card.format(self.values if kind == "spectral" else row))
        return lines


@register
class PerturbationNodeKeyword(_PerturbationKeyword):
    """``*PERTURBATION_NODE`` -- perturb the coordinates of a node set.

    ``NSID`` of zero means every node in the model, and ``CMP`` says which
    coordinates are moved -- one axis, a pair, or all three.

    Examples
    --------
    >>> kw = PerturbationNodeKeyword.from_block(
    ...     "*PERTURBATION_NODE", "*PERTURBATION_NODE",
    ...     ["         1         9       1.0         7",
    ...      "       0.1      10.0       0.0      10.0       0.0       0.0       0.0"])
    >>> kw.type, kw.nsid, kw.rows("harmonic")[0]["ampl"]
    (1, 9, 0.1)
    """
    compare_collections = {"cards": "position"}

    keyword = "*PERTURBATION_NODE"
    identity_fields = ()          # PID / CID refer to what is perturbed
    CARD1 = Card(
        Field("type", int, 10),
        Field("nsid", int, 10),
        Field("scl", float, 10),
        Field("cmp", int, 10),
        Field("icoord", int, 10),
        Field("cid", int, 10),
    )


@register
class PerturbationShellThicknessKeyword(_PerturbationKeyword):
    """``*PERTURBATION_SHELL_THICKNESS`` -- perturb the thickness of a shell set.

    ``EID`` is a shell *set* id despite the name (zero means every shell), which
    is the manual's own reading and the one the id registry follows.

    Examples
    --------
    >>> kw = PerturbationShellThicknessKeyword.from_block(
    ...     "*PERTURBATION_SHELL_THICKNESS", "*PERTURBATION_SHELL_THICKNESS",
    ...     ["         8         9      0.05", "       1.0       0.0"])
    >>> kw.type, kw.eid, kw.rows("random")[0]["ampl"]
    (8, 9, 1.0)
    """
    compare_collections = {"cards": "position"}

    keyword = "*PERTURBATION_SHELL_THICKNESS"
    identity_fields = ()          # PID / CID refer to what is perturbed
    CARD1 = Card(
        Field("type", int, 10),
        Field("eid", int, 10),
        Field("scl", float, 10),
        Field("cmp", int, 10),
        Field("icoord", int, 10),
        Field("cid", int, 10),
    )


@register
class PerturbationMatKeyword(_PerturbationKeyword):
    """``*PERTURBATION_MAT`` -- perturb a material parameter over a part.

    The one option that does not move the mesh: it varies a constitutive
    parameter (``CMP``, read by ``*MAT_238``) across the elements of a part, so
    the scatter is in the material rather than in the geometry. It takes neither
    the fade nor the random type -- the manual lists 1, 3 and 4 for it -- and
    this reads what the deck states either way.

    Examples
    --------
    >>> kw = PerturbationMatKeyword.from_block(
    ...     "*PERTURBATION_MAT", "*PERTURBATION_MAT",
    ...     ["         4         7       1.0         5         0         0",
    ...      "         2       1.0       1.0         0",
    ...      "         1       0.5       0.0       0.0",
    ...      "         1       0.5       0.0       0.0",
    ...      "         1       0.5       0.0       0.0"])
    >>> kw.pid, kw.cstype, len(kw.rows("correlation"))
    (7, 2, 3)
    """
    #: Cards in the keyword's own card order.
    compare_collections = {"cards": "position"}

    keyword = "*PERTURBATION_MAT"
    identity_fields = ()          # PID / CID refer to what is perturbed
    CARD1 = Card(
        Field("type", int, 10),
        Field("pid", int, 10),
        Field("scl", float, 10),
        Field("cmp", int, 10),
        Field("icoord", int, 10),
        Field("cid", int, 10),
    )
