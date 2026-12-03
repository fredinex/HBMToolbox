"""The ``*INITIAL_`` keywords that carry a *state* into a run.

A settling or forming run hands its result to the next run as a ``dynain`` file,
and this is what one is made of: the reference geometry a foam is stressed
against, and the strains and stresses of the elements themselves. (The
``*INITIAL_VELOCITY_*`` keywords, which initialise motion rather than state,
live in :mod:`~HBMToolbox.DynaParser.keywords.initial`.)

Implemented here: ``*INITIAL_STRAIN_BEAM`` / ``_SHELL`` / ``_SOLID`` (the last
two with ``_SET``), ``*INITIAL_STRESS_BEAM`` / ``_SHELL`` / ``_SOLID`` (again
with ``_SET``) and ``*INITIAL_STRESS_SECTION``.
``*INITIAL_FOAM_REFERENCE_GEOMETRY``, the other half of a dynain's state, was
already modelled beside the velocities and stays there.

**How many cards an element has is a value, not a layout.** Card 1 states how
many integration points the element carries, how many history variables each
one stores, whether the deck is written in the large (16-column) format and how
many thermal points follow -- and the cards after it are as many as those
numbers say. So these keywords cannot declare a fixed card list: each one
derives its own from card 1 -- the
:class:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword` contract -- which
is also what tells one element's set of cards from the next one's. Getting that count
wrong does not raise; it silently reads the next element's stress as this one's,
which is why the layouts are written out card by card here rather than guessed
at from the line count.

One keyword object per element (or per element set), so a dynain's data stays
attached to the element it belongs to through a renumber, a reduction or a
merge. That also means a dynain with a million elements is a million objects:
these are the heaviest keywords in the library, and a deck is only as big as
the state it carries.
"""

from __future__ import annotations

import math

from ..core.card import Card
from ..core.field import Field, layout_value
from ..core.registry import register
from ..core.structured import Bound, CardKeyword, LayoutKeyword


def _whole(value: object, default: int = 0) -> int:
    """A card value as a plain int -- blanks, text and ``&parameters`` as *default*."""
    try:
        return int(layout_value(value))       # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _cards_for(count: int, per_card: int) -> int:
    """How many cards hold ``count`` values at ``per_card`` values each."""
    return math.ceil(count / per_card) if count > 0 else 0


def _f(*names: str, width: int = 10) -> Card:
    """A card of float fields of one width (the state cards are all reals)."""
    return Card(*(Field(name, float, width) for name in names))


def _numbered(prefix: str, count: int, width: int) -> Card:
    """A card of ``count`` numbered float fields (``hisv1`` .. ``hisv8``)."""
    return _f(*(f"{prefix}{i}" for i in range(1, count + 1)), width=width)


@register
class InitialStrainBeamKeyword(CardKeyword):
    """``*INITIAL_STRAIN_BEAM`` -- a discrete beam's accumulated displacement.

    One card per beam: the displacement along and the rotation about each local
    axis. They do not affect the solution -- LS-DYNA carries them so that a
    multi-stage analysis can report the *accumulated* displacement of a discrete
    beam in ``disbout`` -- which is also why a dynain writes them automatically
    when a model has discrete beams and asks for that database.

    Examples
    --------
    >>> kw = InitialStrainBeamKeyword.from_block(
    ...     "*INITIAL_STRAIN_BEAM", "*INITIAL_STRAIN_BEAM",
    ...     ["       17       1.5       0.0       0.0       0.0       0.0       0.1"])
    >>> kw.eid, kw.rdisp, kw.trot
    (17, 1.5, 0.1)
    """

    keyword = "*INITIAL_STRAIN_BEAM"
    CARDS = [
        Card(
            Field("eid", int, 10),
            Field("rdisp", float, 10),
            Field("sdisp", float, 10),
            Field("tdisp", float, 10),
            Field("rrot", float, 10),
            Field("srot", float, 10),
            Field("trot", float, 10),
        )
    ]


@register
class InitialStressSectionKeyword(CardKeyword):
    """``*INITIAL_STRESS_SECTION`` -- preload normal to a cross section.

    The bolt-pretension keyword: a curve gives the stress against time, a
    ``*DATABASE_CROSS_SECTION`` gives the plane it acts on, and the
    initialisation ends when the curve does. Unlike every other keyword in this
    module it carries no state at all -- it asks for one to be built during the
    run -- which is why it is one card of ids and flags.

    Examples
    --------
    >>> kw = InitialStressSectionKeyword.from_block(
    ...     "*INITIAL_STRESS_SECTION", "*INITIAL_STRESS_SECTION",
    ...     ["         1         3        42         7         9"])
    >>> kw.issid, kw.csid, kw.lcid, kw.psid, kw.vid
    (1, 3, 42, 7, 9)
    """

    keyword = "*INITIAL_STRESS_SECTION"
    #: ISSID is its own id; LCID, the curve, is shared.
    identity_fields = ("issid",)
    CARDS = [
        Card(
            Field("issid", int, 10),
            Field("csid", int, 10),
            Field("lcid", int, 10),
            Field("psid", int, 10),
            Field("vid", int, 10),
            Field("izshear", int, 10),
            Field("istiff", int, 10),
        )
    ]


class _ElementStateKeyword(LayoutKeyword):
    """One element's (or element set's) initial state: card 1 and what it asks for.

    A :class:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword` whose counts
    are the ones a dynain writes: how many integration points the element
    carries, how many history variables each stores, and whether the deck is in
    the large format -- each of which adds cards, and all of which together are
    what separates one element's cards from the next one's.
    """

    @property
    def is_set(self) -> bool:
        """Whether the ``_SET`` option is on, making the id an element-*set* id."""
        return "_SET" in self.name.upper()

    @property
    def large(self) -> bool:
        """Whether LARGE is on -- every data field twice as wide, and more cards."""
        return _whole(self.values.get("large")) == 1


@register
class InitialStrainSolidKeyword(_ElementStateKeyword):
    """``*INITIAL_STRAIN_SOLID`` (+ ``_SET``) -- the strain tensor at a solid's centre.

    Two cards per element: its id, then the six global strain components. The
    strains are carried for post-processing only (LS-DYNA sets STRFLG on
    ``*DATABASE_EXTENT_BINARY`` itself when this keyword is present), which is
    what a multi-stage forming or settling run needs to keep the accumulated
    strain visible in the next stage.

    Examples
    --------
    >>> kws = InitialStrainSolidKeyword.read_block(
    ...     "*INITIAL_STRAIN_SOLID", "*INITIAL_STRAIN_SOLID",
    ...     ["       17", "     0.010     0.002     0.003       0.0       0.0       0.0",
    ...      "       18", "     0.020     0.004     0.006       0.0       0.0       0.0"])
    >>> [kw.eid for kw in kws]
    [17, 18]
    >>> kws[0].rows("strain")[0]["epsxx"]
    0.01
    """
    compare_collections = {"cards": "position"}

    keyword = "*INITIAL_STRAIN_SOLID"
    aliases = ["*INITIAL_STRAIN_SOLID_SET"]
    CARD1 = Card(Field("eid", int, 10))
    STRAIN = _f("epsxx", "epsyy", "epszz", "epsxy", "epsyz", "epszx")

    def layout(self):
        return [("strain", self.STRAIN)]


@register
class InitialStrainShellKeyword(_ElementStateKeyword):
    """``*INITIAL_STRAIN_SHELL`` (+ ``_SET``) -- strain per integration point.

    Card 1 gives the element (or shell-set) id and how many integration points
    were written: ``NPLANE`` in plane by ``NTHICK`` through the thickness. Left
    blank -- and always under the ``_SET`` option, which does not read them --
    it is the two points a shell is post-processed at, inner and outer. ``T`` on
    each card is the through-thickness parametric coordinate the strain belongs
    to, which is what lets LS-DYNA place points that do not match the element's
    own integration rule.

    ``LARGE`` splits each card in two and widens every field to sixteen columns;
    it changes the precision, not the data.

    Examples
    --------
    >>> kw = InitialStrainShellKeyword.from_block(
    ...     "*INITIAL_STRAIN_SHELL", "*INITIAL_STRAIN_SHELL",
    ...     ["       17",
    ...      "     0.010     0.002     0.003       0.0       0.0       0.0      -1.0",
    ...      "     0.012     0.002     0.003       0.0       0.0       0.0       1.0"])
    >>> kw.eid, len(kw.rows("strain"))
    (17, 2)
    >>> [row["t"] for row in kw.rows("strain")]
    [-1.0, 1.0]
    """
    #: Cards in the keyword's own card order (an element's data, then each integration point's).
    compare_collections = {"cards": "position"}

    keyword = "*INITIAL_STRAIN_SHELL"
    aliases = ["*INITIAL_STRAIN_SHELL_SET"]
    CARD1 = Card(
        Field("eid", int, 10),
        Field("nplane", int, 10),
        Field("nthick", int, 10),
        Field("large", int, 10),
        Field("_r5", str, 10, reserved=True),
        Field("_r6", str, 10, reserved=True),
        Field("_r7", str, 10, reserved=True),
        Field("ilocal", int, 10),
    )
    STRAIN = _f("epsxx", "epsyy", "epszz", "epsxy", "epsyz", "epszx", "t")
    #: LARGE -- the same seven values over two cards of 16-column fields.
    STRAIN_A = _f("epsxx", "epsyy", "epszz", "epsxy", "epsyz", width=16)
    STRAIN_B = _f("epszx", "t", width=16)
    CARD1_LIMITS = {"ilocal": Bound(0, 1)}

    @property
    def points(self) -> int:
        """How many integration points this element's cards cover.

        ``NPLANE x NTHICK`` when both are given and the id is an element; two --
        the inner and outer point -- when they are not, which is also the only
        reading available under ``_SET``, where the manual does not read them.
        """
        nplane = _whole(self.values.get("nplane"))
        nthick = _whole(self.values.get("nthick"))
        if self.is_set or not (nplane and nthick):
            return 2
        return nplane * nthick

    def layout(self):
        per = ([("strain", self.STRAIN_A), ("strain", self.STRAIN_B)] if self.large
               else [("strain", self.STRAIN)])
        return per * self.points


@register
class InitialStressSolidKeyword(_ElementStateKeyword):
    """``*INITIAL_STRESS_SOLID`` (+ ``_SET``) -- stress and history at each point.

    Card 1 states the element (or solid-set) id, how many integration points
    follow (``NINT``), how many history variables each carries (``NHISV``) and
    whether the large format is in use. The cards after it are as many as those
    say: one stress card per point in the small format; in the large format two
    cards per point -- the second carrying the first three history variables --
    plus a card per five further history variables, and then, for each of
    ``NTHINT`` thermal points, the cards holding its ``NTHHSV`` time history
    variables.

    ``NHISV`` is a count of *numbers*, not of meanings: what a history variable
    holds is the material's business, which is why they are read as values and
    left alone by a unit conversion rather than scaled as something they might
    not be.

    Examples
    --------
    >>> kw = InitialStressSolidKeyword.from_block(
    ...     "*INITIAL_STRESS_SOLID", "*INITIAL_STRESS_SOLID",
    ...     ["       17         1",
    ...      "     100.0      20.0      30.0       0.0       0.0       0.0     0.015"])
    >>> kw.eid, kw.nint, kw.rows("stress")[0]["sigxx"], kw.rows("stress")[0]["eps"]
    (17, 1, 100.0, 0.015)
    """
    compare_collections = {"cards": "position"}

    keyword = "*INITIAL_STRESS_SOLID"
    aliases = ["*INITIAL_STRESS_SOLID_SET"]
    CARD1 = Card(
        Field("eid", int, 10),
        Field("nint", int, 10),
        Field("nhisv", int, 10),
        Field("large", int, 10),
        Field("iveflg", int, 10),
        Field("ialegp", int, 10),
        Field("nthint", int, 10),
        Field("nthhsv", int, 10),
    )
    STRESS = _f("sigxx", "sigyy", "sigzz", "sigxy", "sigyz", "sigzx", "eps")
    #: LARGE -- the same values over two cards, the second carrying HISV1..HISV3.
    STRESS_A = _f("sigxx", "sigyy", "sigzz", "sigxy", "sigyz", width=16)
    STRESS_B = _f("sigzx", "eps", "hisv1", "hisv2", "hisv3", width=16)
    HISV = _numbered("hisv", 5, width=16)
    THHSV = _numbered("thhsv", 5, width=16)
    CARD1_LIMITS = {"iveflg": Bound(0, 1)}
    CARD1_UNBOUNDED = {
        "nhisv": "a user material's history-variable count runs to the hundreds",
        "nthint": "thermal points are model-dependent, not a fixed count",
        "nthhsv": "same as NHISV, for the thermal history variables",
        "ialegp": "an ALE multi-material group reference, not a count",
    }

    def layout(self):
        points = max(1, _whole(self.values.get("nint"), 1))
        if not self.large:
            return [("stress", self.STRESS)] * points
        # The large format carries three history variables on the stress card
        # itself; only what is left of NHISV needs cards of its own.
        extra = _cards_for(_whole(self.values.get("nhisv")) - 3, 5)
        per = [("stress", self.STRESS_A), ("stress", self.STRESS_B)]
        per += [("hisv", self.HISV)] * extra
        thermal = _cards_for(_whole(self.values.get("nthhsv")), 5) \
            * _whole(self.values.get("nthint"))
        return per * points + [("thermal", self.THHSV)] * thermal


@register
class InitialStressShellKeyword(_ElementStateKeyword):
    """``*INITIAL_STRESS_SHELL`` (+ ``_SET``) -- stress, history and tensor data.

    The shell's counterpart of ``*INITIAL_STRESS_SOLID``, with two differences
    that follow from what a shell is. The integration points are counted in two
    directions (``NPLANE`` in plane, ``NTHICK`` through the thickness) and each
    stress card carries the parametric coordinate ``T`` of the point it belongs
    to, so the points written need not be the points the element integrates at
    -- LS-DYNA interpolates. And ``NTENSR`` asks for tensor data taken from the
    history variables, six components at a time, which a shell material may
    store and a solid's card has no room for.

    Examples
    --------
    >>> kw = InitialStressShellKeyword.from_block(
    ...     "*INITIAL_STRESS_SHELL", "*INITIAL_STRESS_SHELL",
    ...     ["       17         1         2",
    ...      "      -1.0     100.0      20.0       0.0      10.0       0.0       0.0     0.015",
    ...      "       1.0     120.0      25.0       0.0      12.0       0.0       0.0     0.020"])
    >>> kw.eid, (kw.nplane, kw.nthick), len(kw.rows("stress"))
    (17, (1, 2), 2)
    >>> [row["sigxx"] for row in kw.rows("stress")]
    [100.0, 120.0]
    """
    compare_collections = {"cards": "position"}

    keyword = "*INITIAL_STRESS_SHELL"
    aliases = ["*INITIAL_STRESS_SHELL_SET"]
    CARD1 = Card(
        Field("eid", int, 10),
        Field("nplane", int, 10),
        Field("nthick", int, 10),
        Field("nhisv", int, 10),
        Field("ntensr", int, 10),
        Field("large", int, 10),
        Field("nthint", int, 10),
        Field("nthhsv", int, 10),
    )
    STRESS = _f("t", "sigxx", "sigyy", "sigzz", "sigxy", "sigyz", "sigzx", "eps")
    STRESS_A = _f("t", "sigxx", "sigyy", "sigzz", "sigxy", width=16)
    STRESS_B = _f("sigyz", "sigzx", "eps", width=16)
    HISV8 = _numbered("hisv", 8, width=10)
    HISV = _numbered("hisv", 5, width=16)
    TENSOR6 = _f("tenxx", "tenyy", "tenzz", "tenxy", "tenyz", "tenzx")
    #: LARGE -- a tensor is six values over a *pair* of cards, five then one.
    TENSOR_A = _f("tenxx", "tenyy", "tenzz", "tenxy", "tenyz", width=16)
    TENSOR_B = _f("tenzx", width=16)
    THHSV = _numbered("thhsv", 5, width=16)
    #: NTENSR is a count of six-component tensors, so it is a multiple of six or
    #: it is not a tensor count at all -- a shape rule, stronger than a bound.
    CARD1_LIMITS = {"ntensr": Bound(multiple_of=6)}
    CARD1_UNBOUNDED = {
        "nhisv": "a user material's history-variable count runs to the hundreds",
        "nthick": "a laminate's through-thickness point count runs past 100 plies",
        "nthint": "thermal points are model-dependent, not a fixed count",
        "nthhsv": "same as NHISV, for the thermal history variables",
    }

    @property
    def points(self) -> int:
        """``NPLANE x NTHICK``, the integration points this element's cards cover."""
        return max(1, _whole(self.values.get("nplane"), 1)
                   * _whole(self.values.get("nthick"), 1))

    def layout(self):
        nhisv = _whole(self.values.get("nhisv"))
        ntensr = _whole(self.values.get("ntensr"))
        if not self.large:
            per = [("stress", self.STRESS)]
            per += [("hisv", self.HISV8)] * _cards_for(nhisv, 8)
            per += [("tensor", self.TENSOR6)] * _cards_for(ntensr, 6)
            return per * self.points
        per = [("stress", self.STRESS_A), ("stress", self.STRESS_B)]
        per += [("hisv", self.HISV)] * _cards_for(nhisv, 5)
        # Six tensor components to a pair of cards, five on the first and the
        # sixth alone on the second -- so the pair is the unit, not the card.
        per += [("tensor", self.TENSOR_A), ("tensor", self.TENSOR_B)] \
            * _cards_for(ntensr, 6)
        thermal = _cards_for(_whole(self.values.get("nthhsv")), 5) \
            * _whole(self.values.get("nthint"))
        return per * self.points + [("thermal", self.THHSV)] * thermal


@register
class InitialStressBeamKeyword(_ElementStateKeyword):
    """``*INITIAL_STRESS_BEAM`` -- a beam's stresses, or its resultants.

    Card 1 gives the element, its integration rule and point count, whether the
    components are global or local, the format flag, how many history variables
    each point carries and whether the beam's local axes follow (``NAXES`` is 0
    or 12).

    The data cards hold **one of two things in the same columns**, and the
    keyword does not say which: for a Hughes-Liu or truss beam they are the six
    stress components and the effective plastic strain; for a Belytschko-Schwer
    resultant beam (and a discrete beam) they are the axial force, the torsional
    moment, four bending moments and a parameter. Which applies follows from
    ``ELFORM`` on the ``*SECTION_BEAM`` of the beam's part, not from anything
    here -- so the fields are named for the stress reading, the resultant
    reading is stated in the manual, and a unit conversion leaves these columns
    alone rather than scaling a moment as a stress.

    Examples
    --------
    >>> kw = InitialStressBeamKeyword.from_block(
    ...     "*INITIAL_STRESS_BEAM", "*INITIAL_STRESS_BEAM",
    ...     ["       17         2         4",
    ...      "     100.0       0.0       0.0       0.0       0.0       0.0     0.015",
    ...      "     110.0       0.0       0.0       0.0       0.0       0.0     0.016",
    ...      "     120.0       0.0       0.0       0.0       0.0       0.0     0.017",
    ...      "     130.0       0.0       0.0       0.0       0.0       0.0     0.018"])
    >>> kw.eid, kw.npts, len(kw.rows("stress"))
    (17, 4, 4)
    """
    compare_collections = {"cards": "position"}

    keyword = "*INITIAL_STRESS_BEAM"
    CARD1 = Card(
        Field("eid", int, 10),
        Field("rule", int, 10),
        Field("npts", int, 10),
        Field("local", int, 10),
        Field("large", int, 10),
        Field("nhisv", int, 10),
        Field("naxes", int, 10),
    )
    STRESS = _f("sig11", "sig22", "sig33", "sig12", "sig23", "sig31", "eps")
    STRESS_A = _f("sig11", "sig22", "sig33", "sig12", "sig23", width=16)
    STRESS_B = _f("sig31", "eps", "hisv1", "hisv2", "hisv3", width=16)
    HISV = _numbered("hisv", 5, width=16)
    #: NAXES = 12 -- the beam's local axes, twelve values over three cards.
    AXES_A = _numbered("ax", 5, width=16)
    AXES_B = _f("ax6", "ax7", "ax8", "ax9", "ax10", width=16)
    AXES_C = _f("ax11", "ax12", width=16)
    CARD1_LIMITS = {"local": Bound(0, 1), "naxes": Bound(choices=frozenset({0, 12}))}
    CARD1_UNBOUNDED = {
        "rule": "may be a user integration rule id, which is arbitrary",
        "nhisv": "a user material's history-variable count runs to the hundreds",
    }

    def layout(self):
        points = max(1, _whole(self.values.get("npts"), 1))
        if not self.large:
            cards = [("stress", self.STRESS)] * points
        else:
            per = [("stress", self.STRESS_A), ("stress", self.STRESS_B)]
            per += [("hisv", self.HISV)] * _cards_for(
                _whole(self.values.get("nhisv")) - 3, 5)
            cards = per * points
        if _whole(self.values.get("naxes")) == 12:
            cards += [("axes", self.AXES_A), ("axes", self.AXES_B),
                      ("axes", self.AXES_C)]
        return cards
