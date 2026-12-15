"""What each keyword field means dimensionally.

A deck's numbers carry no units, so converting one is only ever as good as
this table: it names, field by field, the physical quantity a column holds.
Everything else in the package is arithmetic.

Three kinds of entry appear:

* a :class:`~HBMToolbox.Tools.units.dimension.Dimension` -- the ordinary case,
  including :data:`~HBMToolbox.Tools.units.dimension.NONE` for a field that is
  genuinely dimensionless (a Poisson ratio, a strain, a friction coefficient,
  a flag, an id). Saying "dimensionless" explicitly is the point: it is what
  separates *looked at and needs no conversion* from *nobody has looked*.
* a **resolver** -- a callable ``(deck, keyword) -> Dimension | None`` for a
  field whose dimension depends on the model around it. A discrete spring's
  stiffness is force per length or moment per radian depending on the ``DRO``
  of the ``*SECTION_DISCRETE`` its part uses, and only the deck knows which.
* :data:`REVIEW` -- dimensional, but this table does not claim to know which
  dimension. The value is left alone and the conversion report names it, so
  an unestablished parameter shows up as a line to check rather than as a
  silently wrong number. Filling one in is a one-line change here.

Load curves are not in this table. A curve's points mean whatever the field
that *references* them means, so they are resolved from the reference side --
:data:`CURVE_USES` maps a referencing field to the ``(abscissa, ordinate)``
pair its curve carries, and :mod:`~HBMToolbox.Tools.units.convert` walks the
model graph to apply it.

Keys are the *canonical* keyword name (``type(keyword).keyword``), so aliases
(``*MAT_024``), the ``_TITLE`` option and the ``_SET`` variants all resolve to
one entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from ...DynaParser.core.card import Card
from ...DynaParser.core.field import Field, number, whole
from .dimension import (
    ACCELERATION,
    AREA,
    AREA_DENSITY,
    DAMPING,
    DENSITY,
    ENERGY,
    ENERGY_DENSITY,
    ENERGY_PER_DEGREE,
    FORCE,
    INERTIA,
    LENGTH,
    LINE_DENSITY,
    MASS,
    MOMENT,
    NONE,
    PER_VELOCITY,
    RATE,
    ROTARY_DAMPING,
    ROTARY_STIFFNESS,
    SECOND_MOMENT,
    SPECIFIC_HEAT,
    STIFFNESS,
    STRESS,
    STRESS_IMPULSE,
    TEMPERATURE,
    TIME,
    VELOCITY,
    VISCOSITY,
    VOLUME,
    Dimension,
)

__all__ = ["REVIEW", "FROM_USE", "CurveUse", "FIELD_DIMENSIONS", "CURVE_USES",
           "keyword_fields", "dimensional_fields", "dimension_of",
           "curve_use_of"]


class _Review:
    """Sentinel: dimensional, but this table does not claim to know which.

    Not an error and not a dimension -- a statement that the field carries a
    unit nobody here has established, so it must be left alone *and* said out
    loud. See the module docstring.
    """

    __slots__ = ()

    def __repr__(self) -> str:            # pragma: no cover - cosmetic
        return "REVIEW"


#: See :class:`_Review`.
REVIEW = _Review()


class _FromUse:
    """Sentinel: this number's dimension comes from wherever it is *used*.

    A load curve's points are the case: the same two columns are a stress
    against a strain in one material and a force against a time in another,
    and only the field pointing at the curve settles it. The converter
    resolves these through :data:`CURVE_USES` instead of reading a dimension
    off the curve itself.
    """

    __slots__ = ()

    def __repr__(self) -> str:            # pragma: no cover - cosmetic
        return "FROM_USE"


#: See :class:`_FromUse`.
FROM_USE = _FromUse()

# Short names, for the tables below. They are a wall of entries and the
# dimension is the thing to read on each line, so the long spellings would be
# the loudest thing on the page.
N, M, L, T, K = NONE, MASS, LENGTH, TIME, TEMPERATURE
A, VOL, I4 = AREA, VOLUME, SECOND_MOMENT
V, ACC, RT = VELOCITY, ACCELERATION, RATE
D, AD, LD = DENSITY, AREA_DENSITY, LINE_DENSITY
FRC, MOM, NRG, STR = FORCE, MOMENT, ENERGY, STRESS
STIF, RSTIF, DMP, RDMP = STIFFNESS, ROTARY_STIFFNESS, DAMPING, ROTARY_DAMPING
INER, VISC = INERTIA, VISCOSITY

#: An id -- of a curve, a table, a set, a coordinate system. Dimensionless
#: because it is a name rather than a quantity; spelled apart from ``N`` so a
#: reader can tell "this is a reference" from "this is a ratio".
ID = NONE


# --------------------------------------------------------------------------- #
# Resolvers: fields whose dimension the surrounding model decides
# --------------------------------------------------------------------------- #

def _discrete_rotary(deck, keyword) -> bool | None:
    """Whether the discrete element using this material rotates (``DRO`` = 1).

    A ``*MAT_SPRING_*`` / ``*MAT_DAMPER_*`` says nothing about whether it is a
    translational or a rotational element -- that is ``DRO`` on the
    ``*SECTION_DISCRETE`` of the ``*PART`` that uses the material, so its
    stiffness is a force per length in one model and a moment per radian in
    the next. Returns None when no part references it, or when its parts
    disagree, in which case the caller reports rather than guesses.
    """
    mid = whole(deck.resolve(keyword.values.get("mid")))
    return None if mid is None else _discrete_index(deck).get(mid)


def _discrete_index(deck) -> dict[int, bool]:
    """``{material id: rotates}`` over the deck's discrete parts.

    Built once and cached on the deck's model graph: a scan of the deck per
    spring material turns a model with a few hundred of them into quadratic
    work. It is dropped with the graph's own indices when the deck changes
    (:meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.invalidate`), so it
    cannot outlive the parts and sections it was derived from.
    """
    graph = deck.graph
    cached = getattr(graph, "_unit_discrete_index", None)
    if cached is not None:
        return cached
    sections = {whole(deck.resolve(section.values.get("secid"))): section
                for section in deck.filter("*SECTION_DISCRETE")}
    found: dict[int, set] = {}
    for part in deck.parts:
        section = sections.get(whole(deck.resolve(part.values.get("secid"))))
        mid = whole(deck.resolve(part.values.get("mid")))
        if section is None or mid is None:
            continue
        rotary = bool(whole(deck.resolve(section.values.get("dro"))))
        found.setdefault(mid, set()).add(rotary)
    index = {mid: next(iter(kinds)) for mid, kinds in found.items()
             if len(kinds) == 1}
    try:
        graph._unit_discrete_index = index
    except AttributeError:                # pragma: no cover - a graph with slots
        pass
    return index


def _start_time(deck, keyword):
    """``*INITIAL_VELOCITY_GENERATION_START_TIME`` STIME: a time, unless it is
    negative -- then ``|STIME|`` is a ``*SENSOR_SWITCH`` id, which never scales."""
    value = deck.resolve(keyword.values.get("stime"))
    return ID if isinstance(value, (int, float)) and value < 0 else T


def _sensor_switch_value(deck, keyword):
    """``*SENSOR_SWITCH`` VALUE: in the units of what its sensor measures.

    A ``*SENSOR_DEFINE_FORCE`` measures a force, or a moment when VID names
    one (``XMOMENT`` ... ``MMOMENT``). A ``FUNCTION`` switch, or a sensor this
    catalog does not model, does not settle it -- reported, not guessed.
    """
    if str(keyword.values.get("type") or "SENSOR").strip().upper() != "SENSOR":
        return None
    sensid = whole(deck.resolve(keyword.values.get("sensid")))
    for sensor in deck.filter("*SENSOR_DEFINE_FORCE"):
        if whole(deck.resolve(sensor.values.get("sensid"))) == sensid:
            return MOM if "MOMENT" in str(sensor.values.get("vid") or "").upper() else FRC
    return None


def _spring_stiffness(deck, keyword):
    """``*MAT_SPRING_ELASTIC`` K: force per length, or moment per radian."""
    rotary = _discrete_rotary(deck, keyword)
    return None if rotary is None else (RSTIF if rotary else STIF)


def _damper_constant(deck, keyword):
    """``*MAT_DAMPER_VISCOUS`` DC: force per velocity, or moment per rate."""
    rotary = _discrete_rotary(deck, keyword)
    return None if rotary is None else (RDMP if rotary else DMP)


def _spring_force(deck, keyword, row=None):
    """A discrete element's force / moment (``*MAT_SPRING_GENERAL_NONLINEAR``)."""
    rotary = _discrete_rotary(deck, keyword)
    return None if rotary is None else (MOM if rotary else FRC)


def _kelvin_maxwell_dc(deck, keyword):
    """``*MAT_KELVIN-MAXWELL_VISCOELASTIC`` DC: a decay constant, or a time.

    The manual gives one column two meanings and lets ``FO`` choose: with
    ``FO`` = 0 (Maxwell) DC is a decay constant, one over a time; with
    ``FO`` = 1 (Kelvin) it is a relaxation constant, a time. They convert by
    reciprocal factors, so reading the column without reading FO is not a small
    error -- kg-mm-ms to t-mm-s moves it by 1000 one way and 0.001 the other.
    """
    return T if whole(deck.resolve(keyword.values.get("fo"))) == 1 else RT


def _spotweld_rupture(deck, keyword):
    """``*MAT_SPOTWELD`` RS: a rupture strain, or a rupture time.

    The manual gives the damage card's first column two meanings and lets
    DMGOPT choose: for the time-based damage options (2 and 12) RS is a time,
    for the plastic-strain ones it is a strain, which is dimensionless. Reading
    it without reading DMGOPT scales a time by nothing, or a strain by a time
    factor.
    """
    return T if whole(deck.resolve(keyword.values.get("dmgopt"))) in (2, 12) else N


def _contact_dtstif(deck, keyword):
    """``*CONTACT`` Optional Card C column 4: a time step, or not a quantity.

    The column carries two names and three readings. On a Mortar contact it is
    MPAR2, a penetration depth where IGNORE is 4 and unused otherwise. On any
    other contact it is DTSTIF, the time step the SOFT = 1 / 2 stiffness is
    computed with -- and only its *positive* form is that: between -1 and
    -0.01 it is the fraction of a moving average, and at or below -1 the id of
    a curve giving DTSTIF over time.

    Which contact it is is in the keyword's own name, so this is answerable;
    what it must not do is scale a curve id or a fraction by a time factor.
    """
    value = _float(deck.resolve(keyword.values.get("dtstif")))
    if "MORTAR" in keyword.name.upper():
        ignore = whole(deck.resolve(keyword.values.get("ignore")))
        return LENGTH if ignore == 4 else NONE
    return TIME if value > 0 else NONE


def _tiebreak_quantity(dimension):
    """An AUTOMATIC TIEBREAK's NFLS / SFLS (a stress) or ERATEN / ERATES (an
    energy release rate, stress x length): the quantity, except for OPTION -9
    and -11, where the column is the id of a curve giving it against
    temperature (R16 Vol I p. 11-36). A TIEBREAK_SURFACE contact's NFLS /
    SFLS have no OPTION and are always the stress."""
    def resolve(deck, keyword):
        option = whole(deck.resolve(keyword.values.get("option")))
        return NONE if option in (-9, -11) else dimension
    return resolve


def _diem_q1(k):
    """``*MAT_ADD_EROSION`` DIEM pair ``k``'s Q1 (R9 manual): the plastic
    displacement at failure for DETYP = 0 -- negative, the id of a table of it --
    or the fracture energy (energy per area) for DETYP = 1."""
    def resolve(deck, keyword):
        detyp = whole(deck.resolve(keyword.values.get(f"detyp_{k}"))) or 0
        if detyp == 1:
            return NRG / A
        value = deck.resolve(keyword.values.get(f"q1_{k}"))
        return NONE if isinstance(value, (int, float)) and value < 0 else LENGTH
    return resolve


def _tiebreak_param(deck, keyword):
    """An AUTOMATIC TIEBREAK's PARAM: by OPTION a flag (2, 4), the critical
    distance CCRIT (6, 8), a friction angle in degrees (7, 10), the damage
    exponent (9, 11), or the tiebreak layer's thickness (13, 14) -- R16 Vol I
    p. 11-37. Only the distance and the thickness are lengths."""
    option = whole(deck.resolve(keyword.values.get("option")))
    return LENGTH if option in (6, 8, 13, 14) else NONE


def _contact_lch_abscissa(deck, keyword, row=None):
    """THERMAL_FRICTION's LCH: the heat transfer coefficient against time when
    the id is written positive, against temperature when negative (R16 Vol I,
    THERMAL Card 2)."""
    value = _float(deck.resolve(keyword.values.get("lch")))
    return TEMPERATURE if value < 0 else TIME


def _fabric_leakage_area(deck, keyword):
    """``*MAT_FABRIC`` ELA: a leakage area, or a curve id written negative."""
    value = _float(deck.resolve(keyword.values.get("ela")))
    return AREA if value >= 0 else NONE


def _airbag_exit_area(deck, keyword):
    """``*AIRBAG_SIMPLE_AIRBAG_MODEL`` AREA: an exit area, or a curve id.

    The manual gives one column two meanings and the sign chooses: ``AREA`` at
    or above zero is the hole, and below it ``|AREA|`` is the id of a curve
    giving the area against pressure. Scaling an id moves it to another curve,
    so only the area is a quantity.
    """
    value = _float(deck.resolve(keyword.values.get("area")))
    return AREA if value >= 0 else NONE


def _spring_rate(deck, keyword, row=None):
    """A discrete element's rate: a velocity, or an angular one.

    The companion of :func:`_spring_travel` for the curves that scale a force
    by how fast the element is moving -- rotational for the same reason and by
    the same ``DRO``.
    """
    rotary = _discrete_rotary(deck, keyword)
    return None if rotary is None else (RT if rotary else V)


def _discrete_travel(deck, keyword):
    """``*SECTION_DISCRETE`` deflections: a length, or an angle (dimensionless)."""
    rotary = whole(deck.resolve(keyword.values.get("dro")))
    return N if rotary else L


def _prescribed_motion(deck, keyword, row=None):
    """What ``*BOUNDARY_PRESCRIBED_MOTION``'s curve puts on its ordinate.

    ``VAD`` says which kinematic quantity is prescribed and ``DOF`` whether it
    is a translation or a rotation, so the same field is a velocity, an
    acceleration, a displacement or an angle depending on two other columns --
    which is exactly the kind of thing a fixed table gets wrong.
    """
    vad = whole(deck.resolve(keyword.values.get("vad"))) or 0
    dof = abs(whole(deck.resolve(keyword.values.get("dof"))) or 1)
    rotary = dof in (4, 5, 6, 7, 8, 9, 10, 11)
    if vad == 0:
        return RT if rotary else V
    if vad == 1:
        return RT ** 2 if rotary else ACC
    if vad in (2, 4):
        return N if rotary else L
    if vad == 3:
        # velocity against displacement: the ordinate is still a velocity, and
        # _motion_abscissa already puts the displacement on the other axis.
        return RT if rotary else V
    return None                       # anything VAD grows later


def _nodal_load(deck, keyword, row) -> Dimension:
    """``*LOAD_NODE`` / ``*LOAD_RIGID_BODY``: a force, or a moment for DOF 5-8.

    One ``*LOAD_NODE_POINT`` block is a table with a row per node, and the DOF
    that decides this sits in the row rather than in the keyword -- which is
    why a curve's dimensions are resolved against the row they were reached
    through and not against the block.
    """
    dof = abs(whole(deck.resolve((row or {}).get("dof"))) or 1)
    return MOM if dof in (5, 6, 7, 8) else FRC


def _rubber_test_curve(deck, keyword):
    """Whether ``*MAT_SIMPLIFIED_RUBBER`` / ``*MAT_OGDEN_RUBBER`` was given a
    specimen, in which case its curve is force against change in gauge length
    rather than engineering stress against strain.

    ``SGL``, ``SW`` and ``ST`` are the specimen's gauge length, width and
    thickness. When all three are set, LS-DYNA reads the test curve as raw
    test data (force vs. displacement) and normalises it itself; when they are
    zero the curve is already a stress-strain law. The two convert by
    different factors, so this is not a detail that can be skipped.
    """
    values = keyword.values
    return all(_float(deck.resolve(values.get(name))) for name in ("sgl", "sw", "st"))


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- #
# Load-curve usage
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CurveUse:
    """What the curve behind one field carries on each of its axes.

    Attributes
    ----------
    abscissa, ordinate : Dimension or callable
        The dimension of the curve's X and Y columns. A callable takes
        ``(deck, keyword, row)`` -- the keyword being the one that *references*
        the curve and ``row`` the table row it was reached through (empty for
        a card keyword) -- and returns a :class:`Dimension`, or None where the
        model does not settle it.
    what : str
        How the curve reads, e.g. ``"stress vs plastic strain"``. Shown in the
        report, so a conflict between two uses of one curve can be judged
        without opening the manual.
    table_abscissa : Dimension or callable, optional
        What a ``*DEFINE_TABLE`` in this field puts on its own abscissa (the
        value each owned curve is filed under). Rate dependence is what tables
        are for, so this defaults to a strain rate. A callable, like the axes,
        for a field whose sign changes it (GISSMO's LCREGD is filed by rate
        when positive and by triaxiality when negative).
    nested : dict, optional
        What each level of a *nest* of tables in this field is filed under,
        keyed by the nest's dimension -- 3 for a ``*DEFINE_TABLE_3D`` (or a
        ``*DEFINE_TABLE_COMPACT`` with NVAR = 3), 4 for a ``_4D``, and so on --
        as a tuple of the table levels from the outermost in, the way the
        manual lists them ("strain rate (TABLE_4D), temperature (TABLE_3D),
        Lode parameter (TABLE) and triaxiality (CURVE)"). One field can give a
        level a different meaning at a different depth -- a thermal
        viscoplastic LCSS files a 2D table by temperature and puts the rate
        under it in 3D -- which is why this is per dimension rather than one
        list. An entry may be a callable, like the axes, and None where the
        model does not settle it (a level that is a user history variable). A
        dimension not listed leaves the table in the source units, reported.
    only_when : callable, optional
        Whether the field's value names a curve at all, given the raw token.
        For the fields that hold *either* a quantity or a curve id -- LS-DYNA
        writes the id negative -- a positive value is the quantity, and
        claiming its curve would put a use on whatever load curve happens to
        carry that number. One claimed wrongly is worse than one missed: two
        uses that disagree make a *conflict*, and the curve is then left
        unconverted for a reason that is not in the deck.
    """

    abscissa: object
    ordinate: object
    what: str
    table_abscissa: Dimension = RATE
    only_when: object = None
    #: ``((dimension, levels), ...)`` -- a dict's items, kept as a tuple so
    #: the frozen dataclass stays hashable. Read it through :meth:`levels`.
    nested: tuple = ()

    def levels(self, dimension: int):
        """The ``nested`` entry for a nest of ``dimension``, or None."""
        return dict(self.nested).get(dimension)


def _curve(abscissa, ordinate, what, table_abscissa=RATE,
           only_when=None, nested=None) -> CurveUse:
    return CurveUse(abscissa, ordinate, what, table_abscissa, only_when,
                    tuple(sorted((nested or {}).items())))


def _at_or_below_minus_one(token) -> bool:
    """Whether *token* is a curve id in the ``LE.-1.0`` spelling.

    Three of ``*CONTACT``'s columns use it, and the band between -1 and 0 is
    *not* an id there -- it is a fraction, which is why the plain "negative"
    test is not the one to use.
    """
    return isinstance(token, (int, float)) and not isinstance(token, bool) \
        and token <= -1


def _positive_token(token) -> bool:
    """Whether *token* is a curve id written positive -- the one form of a
    column whose negative form names a curve of another kind."""
    return isinstance(token, (int, float)) and not isinstance(token, bool) \
        and token > 0


def _written_negative(token) -> bool:
    """Whether *token* is the negative number LS-DYNA writes a curve id as.

    The test for the fields that hold either a quantity or a curve: only the
    sign tells them apart, and a positive one is the quantity.
    """
    return isinstance(token, (int, float)) and not isinstance(token, bool) \
        and token < 0


def _rubber_abscissa(deck, keyword, row):
    return L if _rubber_test_curve(deck, keyword) else N


def _rubber_ordinate(deck, keyword, row):
    return FRC if _rubber_test_curve(deck, keyword) else STR


def _hysteresis_swapped(deck, row) -> bool:
    """Whether ``TBHYS``'s curves have their axes the other way round.

    The sign of the table id says which way the table is written: positive
    gives the stress-reduction factor as a function of the deviatoric strain
    energy density, negative "corresponds to swapping the load curve axes"
    (Remark 2 of ``*MAT_HYPERELASTIC_RUBBER``).
    """
    return _float(deck.resolve(row.get("tbhys"))) < 0


def _hysteresis_abscissa(deck, keyword, row):
    return N if _hysteresis_swapped(deck, row) else ENERGY_DENSITY


def _hysteresis_ordinate(deck, keyword, row):
    return ENERGY_DENSITY if _hysteresis_swapped(deck, row) else N


def _pretensioner_ordinate(deck, keyword, row):
    """``*ELEMENT_SEATBELT_PRETENSIONER`` PTLCID: pull-in, force, or energy.

    All of them against time; what the ordinate *is* follows SBPRTY. Types 1
    and 5 tabulate the pull-in, which is a length ("if a pull-in of 20 mm is
    specified ... 20 mm of belt will be pulled in"); 4, 6 and 7 a force as a
    function of time; 8 and 9 the pretension energy. Types 2 and 3 are springs
    and read no curve, so nothing is claimed for them and the report says so
    rather than the converter guessing.
    """
    return {1: L, 4: FRC, 5: L, 6: FRC, 7: FRC, 8: NRG, 9: NRG}.get(
        whole(deck.resolve(keyword.values.get("sbprty"))))


def _spring_travel(deck, keyword, row):
    rotary = _discrete_rotary(deck, keyword)
    return None if rotary is None else (N if rotary else L)


def _motion_abscissa(deck, keyword, row):
    """``*BOUNDARY_PRESCRIBED_MOTION``: time, except VAD 3 (against travel)."""
    vad = whole(deck.resolve(keyword.values.get("vad"))) or 0
    return L if vad == 3 else T


def _is_table(deck, row, name) -> bool:
    """Whether the id in *name* is a ``*DEFINE_TABLE`` rather than a curve."""
    from ...DynaParser.keywords.define_table import TableKeyword

    graph = deck.graph
    cid = graph._resolve_id(row.get(name))
    return isinstance(graph.curves.get(cid) if cid else None, TableKeyword)


def _negative(deck, row, name) -> bool:
    return _float(deck.resolve(row.get(name))) < 0


def _elastic_abscissa(deck, keyword, row):
    """``*MAT_ELASTIC`` |E|: the modulus against the element variable EFUNC.

    The manual lists one, ``P`` (elemental pressure), which is a stress; any
    other label is not a quantity this table can name, and says so.
    """
    efunc = row.get("efunc")
    return STR if isinstance(efunc, str) and efunc.strip().upper() == "P" else None


def _spotweld_opt(keyword) -> int | None:
    """``*MAT_SPOTWELD`` OPT, or None without ``_DAMAGE-FAILURE`` (card 2a)."""
    if "_DAMAGE-FAILURE" not in keyword.name.upper():
        return None
    value = keyword.values.get("opt")
    return 0 if value is None else whole(value)


def _spotweld_first_pair(force):
    """NRR / NRS: a resultant, SIGAX / SIGTAU (OPT = 1) or LCT / LCC (OPT = 11).

    Against the effective strain rate in the first two readings -- a force or a
    stress at failure -- and against the loading direction, in degrees, for
    OPT = 11, where the curve holds the failure force and a table files those
    curves by strain rate.
    """
    def abscissa(deck, keyword, row):
        return N if _spotweld_opt(keyword) == 11 else RT

    def ordinate(deck, keyword, row):
        return STR if _spotweld_opt(keyword) == 1 else force

    return abscissa, ordinate


#: ``*MAT_SPOTWELD`` card 2, NRR..MTT, per OPT (R16 cards 2a-2h). A card whose
#: trailing columns are blank has them as N -- nothing there to scale.
_SPOTWELD_CARD2 = {
    **dict.fromkeys((None, -2, -1, 0), (FRC, FRC, FRC, MOM, MOM, MOM)),
    1: (STR, STR, N, N, N, N),                   # SIGAX, SIGTAU
    # ZD, ZT, ZALP1..3, ZRRAD -- a notch diameter, a sheet thickness, three
    # correction factors and a notch root radius -- and for 5 ZD, ZT, ZT2.
    **dict.fromkeys((3, 4), (L, L, N, N, N, L)),
    5: (L, L, L, N, N, N),
    **dict.fromkeys((6, 7, 9, -9, 10), (N,) * 6),   # card 2g: EFAIL and NF only
    11: (ID, ID, N, N, N, N),                    # LCT, LCC
}


def _spotweld_card2(index: int):
    """The dimension of card 2's column *index* under this weld's OPT.

    User values (OPT = 2, 12, 22) and an OPT this table does not know resolve
    to None, which the converter reports rather than scaling.
    """
    def resolve(deck, keyword):
        dims = _SPOTWELD_CARD2.get(_spotweld_opt(keyword))
        return None if dims is None else dims[index]
    return resolve


def _spotweld_fval(deck, keyword):
    """FVAL: a function id for OPT 0 (and a data id for 10), a stress for 3 and
    5, a stress intensity factor for 4 (stress x sqrt(length)), a count for 6,
    9 and 12, and unused otherwise."""
    opt = _spotweld_opt(keyword)
    if opt in (3, 5):
        return STR
    if opt == 4:
        return STR * L ** 0.5
    return ID if opt in (0, 10) else N


def _gissmo_regularisation_filed_under(deck, keyword, row):
    """GISSMO LCREGD as a table: by effective rate, or -- negative -- triaxiality."""
    return N if _negative(deck, row, "lcregd") else RT


def _gissmo_rate_scale_abscissa(deck, keyword, row):
    """GISSMO LCSRS: the factor vs strain rate, or as a table vs triaxiality."""
    return N if _is_table(deck, row, "lcsrs") else RT


def _gissmo_third_level(deck, keyword, row):
    """GISSMO LCSDG / ECRIT as a 3D table: by temperature, or -- with HISVN set
    -- by that history variable, whose unit the deck does not state."""
    hisvn = whole(deck.resolve(keyword.values.get("hisvn")))
    return K if not hisvn else None


def _history_levels(dimension: int) -> tuple:
    """``*MAT_024`` LCSS with VP = 3: history variables 6 to 12 over the rate.

    "Yield stress can be a function of plastic strain, strain rate, and up to
    seven history variables" -- which the user initialises and so gives their
    meaning to (Remark 4). Their levels are None: the report names the table
    rather than the converter guessing a unit for a number it cannot read.
    """
    return (None,) * (dimension - 2) + (RT,)


def _fld_filed_under(deck, keyword, row):
    """``*MAT_ADD_EROSION`` LCFLD as a table: per strain rate, or -- negative --
    per shell thickness."""
    return L if _negative(deck, row, "lcfld") else RT


def _scrap_fall_ordinate(deck, keyword, row):
    """``*CONTROL_FORMING_SCRAP_FALL`` LCID: a velocity when positive, a
    displacement when negative (None where the sign cannot be read)."""
    token = row.get("lcid") if row else None
    if token is None:
        token = keyword.values.get("lcid") if hasattr(keyword, "values") else None
    if token is None:
        return None
    return L if _float(deck.resolve(token)) < 0 else V


#: Referencing field -> what its curve means. Keyed by canonical keyword name.
#: A curve reached from a field that is not here is reported as unresolved
#: rather than converted: a curve is raw numbers, and a wrong guess about its
#: axes is a wrong material law.
CURVE_USES: dict[str, dict[str, CurveUse]] = {
    "*MAT_PIECEWISE_LINEAR_PLASTICITY": {
        "lcss": _curve(N, STR, "stress vs effective plastic strain",
                       nested={d: _history_levels(d) for d in range(3, 10)}),
        "lcsr": _curve(RT, N, "yield scale factor vs strain rate"),
    },
    "*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY": {
        "lcss": _curve(N, STR, "stress vs effective plastic strain"),
        "lcsr": _curve(RT, N, "yield scale factor vs strain rate"),
        # Card 5, the _PRESTRAIN / _RATE / _RTCL card.
        "lctsrf": _curve(RT, N, "thinning strain at failure vs plastic strain rate"),
        "lcemod": _curve(RT, STR, "Young's modulus vs effective strain rate"),
    },
    "*MAT_PLASTICITY_WITH_DAMAGE": {
        "lcss": _curve(N, STR, "stress vs effective plastic strain"),
        "lcsr": _curve(RT, N, "yield scale factor vs strain rate"),
        "lcdm": _curve(N, N, "damage vs plastic strain"),
    },
    "*MAT_DAMAGE_2": {
        "lcss": _curve(N, STR, "stress vs effective plastic strain"),
        "lcsr": _curve(RT, N, "yield scale factor vs strain rate"),
    },
    "*MAT_PLASTICITY_COMPRESSION_TENSION": {
        "lcidc": _curve(N, STR, "compressive stress vs plastic strain"),
        "lcidt": _curve(N, STR, "tensile stress vs plastic strain"),
        "lcsrc": _curve(RT, N, "compressive scale factor vs strain rate"),
        "lcsrt": _curve(RT, N, "tensile scale factor vs strain rate"),
        "lcfail": _curve(RT, N, "failure strain vs strain rate"),
    },
    "*MAT_LOW_DENSITY_FOAM": {
        "lcid": _curve(N, STR, "nominal stress vs strain"),
        # DAMP written negative: the damping constant (a ratio) against the
        # maximum compressive strain.
        "damp": _curve(N, N, "damping constant vs maximum compressive strain"),
    },
    # Not a material either: the preload a *INITIAL_STRESS_SECTION ramps up. The
    # curve is the stress itself against time, and ISTIFF's is the fraction of
    # the material stiffness the ghost elements get -- a ratio, against time.
    "*INITIAL_STRESS_SECTION": {
        "lcid": _curve(T, STR, "preload stress vs time"),
        "istiff": _curve(T, N, "ghost-element stiffness fraction vs time"),
    },
    # Not a material: the two curves *DEFINE_FRICTION_ORIENTATION points at. The
    # angle is in degrees and the coefficient (and its scale factor) is a ratio,
    # so the only dimension in either is the pressure the second is read against.
    "*DEFINE_FRICTION_ORIENTATION": {
        "lcid": _curve(N, N, "friction coefficient vs orientation angle"),
        "lcidp": _curve(STR, N, "friction scale factor vs contact pressure"),
    },
    "*MAT_CRUSHABLE_FOAM": {
        "lcid": _curve(N, STR, "yield stress vs volumetric strain"),
    },
    "*MAT_FU_CHANG_FOAM": {
        # PATH_DEPENDENT's 3D table: the volumetric change 1 - J over the rate.
        "tbid": _curve(N, STR, "nominal stress vs strain, per strain rate",
                       nested={3: (N, RT)}),
        "pvid": _curve(N, STR, "unloading stress vs strain"),
    },
    "*MAT_SIMPLIFIED_RUBBER": {
        "lctbid": _curve(_rubber_abscissa, _rubber_ordinate,
                         "the test curve (force vs gauge change, or stress "
                         "vs strain when no specimen is given)"),
        # LCUNLD is the unloading half of the same cycle -- the manual requires
        # it to cover the range LC/TBID covers -- so its axes are that curve's.
        "lcunld": _curve(_rubber_abscissa, _rubber_ordinate,
                         "the unloading curve (the same axes as the test "
                         "curve it completes)"),
    },
    "*MAT_OGDEN_RUBBER": {
        "lcid1": _curve(_rubber_abscissa, _rubber_ordinate,
                        "the test curve (force vs gauge change, or stress "
                        "vs strain when no specimen is given)"),
        "lcid2": _curve(T, STR, "relaxation modulus vs time"),
        # The other two legs of the parameter fit. Unlike LCID1 these have only
        # the one reading: Remark 3 of *MAT_HYPERELASTIC_RUBBER has them as the
        # forces f_b and f_p against the displacements d_b and d_p measured on
        # an L x W x T specimen, so they are raw test data whatever SGL/SW/ST say.
        "lcbi": _curve(L, FRC, "biaxial test force vs displacement"),
        "lcpl": _curve(L, FRC, "planar test force vs displacement"),
        # The hysteresis table: curves of a stress-reduction factor (0 to 1)
        # over the deviatoric strain energy density, one per peak value of it,
        # so the table's own index is an energy density as well.
        "tbhys": _curve(_hysteresis_abscissa, _hysteresis_ordinate,
                        "stress reduction vs deviatoric strain energy density",
                        table_abscissa=ENERGY_DENSITY),
        # For N = -1 the fit's constants are curves of temperature instead.
        **{f"mu{i}": _curve(K, STR, "shear modulus vs temperature")
           for i in range(1, 9)},
        **{f"alpha{i}": _curve(K, N, "Ogden exponent vs temperature")
           for i in range(1, 9)},
    },
    "*MAT_GENERAL_VISCOELASTIC": {
        "lcid": _curve(T, STR, "shear relaxation modulus vs time"),
        "lcidk": _curve(T, STR, "bulk relaxation modulus vs time"),
        # The _MOISTURE card, where a *positive* value is the curve. ALPHA,
        # BETA and GAMMA go over the moisture, whose unit -- like theirs -- is
        # not established here; MST is the moisture over time. None of the
        # four is converted on a guess: the curve is reported unresolved.
        **{name: _curve(None, None, f"{name.upper()} vs moisture")
           for name in ("alpha", "beta", "gamma")},
        "mst": _curve(T, None, "moisture vs time"),
    },
    "*MAT_CABLE_DISCRETE_BEAM": {
        "lcid": _curve(N, FRC, "force vs engineering strain"),
    },
    "*MAT_SEATBELT": {
        "llcid": _curve(N, FRC, "loading force vs engineering strain"),
        "ulcid": _curve(N, FRC, "unloading force vs engineering strain"),
    },
    "*MAT_SPRING_NONLINEAR_ELASTIC": {
        "lcd": _curve(_spring_travel, _spring_force, "force vs displacement"),
        # Rotary like LCD, and for the same reason: a rotational spring scales
        # its moment by an *angular* velocity, which is not a velocity.
        "lcr": _curve(_spring_rate, N, "force scale factor vs rate"),
    },
    "*MAT_SPRING_GENERAL_NONLINEAR": {
        "lcdl": _curve(_spring_travel, _spring_force, "loading force vs displacement"),
        "lcdu": _curve(_spring_travel, _spring_force, "unloading force vs displacement"),
    },
    "*MAT_SPRING_MUSCLE": {
        "sv": _curve(T, N, "maximum-velocity scale factor vs time"),
        "a": _curve(T, N, "activation level vs time"),
        "tl": _curve(N, N, "active tension vs relative length"),
        "tv": _curve(N, N, "active tension vs relative velocity"),
        "fpe": _curve(N, N, "passive force vs relative length"),
    },
    "*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM": {
        **{name: _curve(L, FRC, "force vs displacement")
           for name in ("lcidtr", "lcidts", "lcidtt")},
        **{name: _curve(N, MOM, "moment vs rotation")
           for name in ("lcidrr", "lcidrs", "lcidrt")},
        **{name: _curve(V, FRC, "damping force vs velocity")
           for name in ("lcidtdr", "lcidtds", "lcidtdt")},
        **{name: _curve(RT, MOM, "damping moment vs rotational velocity")
           for name in ("lcidrdr", "lcidrds", "lcidrdt")},
    },
    "*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM": {
        **{name: _curve(L, FRC, "yield force vs plastic displacement")
           for name in ("lcpdr", "lcpds", "lcpdt")},
        **{name: _curve(N, MOM, "yield moment vs plastic rotation")
           for name in ("lcpmr", "lcpms", "lcpmt")},
        # Written negative, the stiffnesses are elastic force / moment curves
        # and the failure limits curves of the velocity along / about the axis.
        **{name: _curve(L, FRC, "elastic force vs relative displacement")
           for name in ("tkr", "tks", "tkt")},
        **{name: _curve(N, MOM, "elastic moment vs relative rotation")
           for name in ("rkr", "rks", "rkt")},
        **{f"ffail{d}": _curve(V, FRC, "failure force vs velocity") for d in "rst"},
        **{f"mfail{d}": _curve(RT, MOM, "failure moment vs rotational velocity")
           for d in "rst"},
        **{f"ufail{d}": _curve(V, L, "failure displacement vs velocity")
           for d in "rst"},
        **{f"tfail{d}": _curve(RT, N, "failure rotation vs rotational velocity")
           for d in "rst"},
    },
    "*MAT_FABRIC": {
        **{name: _curve(N, STR, "stress vs strain")
           for name in ("lca", "lcb", "lcab", "lcua", "lcub", "lcuab")},
        # FORM = -14's biaxial curves: the fibre stress against *biaxial*
        # strain, one per directional strain rate when given as a table.
        **{name: _curve(N, STR, "fibre stress vs biaxial strain")
           for name in ("lcaa", "lcbb")},
        # Card 3's four dual-purpose columns. Each holds a quantity or, when
        # written negative, the id of a curve giving that quantity over time
        # (or over pressure) -- and the curves were reached by nothing, so an
        # airbag fabric came out of a conversion with its leakage still on the
        # source system's clock.
        "flc": _curve(T, N, "porous leakage flow coefficient vs time",
                      only_when=_written_negative),
        "fac": _curve(STR, N, "characteristic fabric parameter vs pressure",
                      only_when=_written_negative),
        "ela": _curve(T, A, "effective leakage area vs time",
                      only_when=_written_negative),
        # TSRFAC needs no such test: the manual makes *every* value that reads
        # as an id one -- negative, or one and above by the alternate method --
        # and a factor is written between zero and one, which is not integral
        # and so is not an id (see Graph._resolve_id).
        "tsrfac": _curve(T, N, "strain restoration factor vs time"),
    },
    "*MAT_ADD_DAMAGE_GISSMO": {
        # As tables these two are filed by the Lode parameter, not by a rate:
        # "for each Lode parameter value ... a load curve ID giving the
        # equivalent plastic strain to failure as a function of triaxiality".
        # 3D: by temperature (or the history variable HISVN) over the Lode
        # parameter; 4D: by strain rate over both.
        "lcsdg": _curve(N, N, "failure strain vs triaxiality", table_abscissa=N,
                        nested={3: (_gissmo_third_level, N), 4: (RT, K, N)}),
        "ecrit": _curve(N, N, "critical plastic strain vs triaxiality",
                        table_abscissa=N,
                        nested={3: (_gissmo_third_level, N), 4: (RT, K, N)}),
        "lcregd": _curve(L, N, "mesh regularisation factor vs element size",
                         table_abscissa=_gissmo_regularisation_filed_under),
        # A curve over the strain rate; a table *filed* by strain rate over
        # curves of triaxiality.
        "lcsrs": _curve(_gissmo_rate_scale_abscissa, N,
                        "failure-strain scale factor vs strain rate"),
        "lcdlim": _curve(N, N, "damage limit vs triaxiality"),
        # As a table the crashfront factor goes over element size, not the rate.
        "lcsoft": _curve(N, N, "crashfront softening factor vs triaxiality",
                         table_abscissa=L),
        # The fading exponent against element size; as a table, filed by
        # triaxiality.
        "fadexp": _curve(L, N, "fading exponent vs element size",
                         table_abscissa=N, nested={3: (N, N)}),
    },
    "*MAT_ADD_EROSION": {
        # IDAM != 0 (R10 and before): the GISSMO curves as on *MAT_ADD_DAMAGE_GISSMO.
        "lcsdg": _curve(N, N, "failure strain vs triaxiality", table_abscissa=N),
        "ecrit": _curve(N, N, "critical plastic strain vs triaxiality", table_abscissa=N),
        "fadexp": _curve(L, N, "fading exponent vs element size"),
        "lcsrs": _curve(RT, N, "failure-strain scale factor vs strain rate"),
        "lcregd": _curve(L, N, "mesh regularisation factor vs element size"),
        "lcfld": _curve(N, N, "the forming limit diagram (strain vs strain)",
                        table_abscissa=_fld_filed_under),
        # The three strain limits go over the element size ("as a function of
        # element size", Remark 1j) -- a length, not the triaxiality they were
        # filed under before, which left the size axis in the source units.
        "lceps12": _curve(L, N, "in-plane shear strain limit vs element size"),
        "lceps13": _curve(L, N, "through-thickness shear strain limit vs element size"),
        "lcepsmx": _curve(L, N, "in-plane major strain limit vs element size"),
        # Written negative, the stress / strain limits of card 2 are curves
        # of the effective strain rate.
        "sigp1": _curve(RT, STR, "maximum principal stress at failure vs strain rate"),
        "sigvm": _curve(RT, STR, "equivalent stress at failure vs strain rate"),
        "mxeps": _curve(RT, N, "maximum principal strain at failure vs strain rate"),
    },
    # -- the value-or-curve columns: each is a curve only when the id registry
    # says the value names one (model.ids.NumberRef -- the sign, and for some
    # the option), so none of these needs an ``only_when`` of its own.
    "*MAT_ELASTIC": {
        "e": _curve(_elastic_abscissa, STR,
                    "Young's modulus vs the element variable EFUNC"),
    },
    "*MAT_MUSCLE": {
        "alm": _curve(T, N, "activation level vs time"),
        "sfr": _curve(N, N, "strain-rate maximum scale factor vs activation"),
        "svs": _curve(N, N, "active dimensionless stress vs stretch ratio"),
        "svr": _curve(N, N, "active dimensionless stress vs normalised strain rate"),
        # As a table, one curve per *normalised* strain rate -- a ratio.
        "ssp": _curve(N, N, "passive dimensionless stress vs stretch ratio",
                      table_abscissa=N),
    },
    "*MAT_VISCOELASTIC": {
        **{name: _curve(K, STR, "modulus vs temperature")
           for name in ("bulk", "g0", "gi")},
        "beta": _curve(K, RT, "decay constant vs temperature"),
    },
    "*MAT_SPOTWELD": {
        # A yield curve (stress vs plastic strain), or a table of them by rate.
        "sigy": _curve(N, STR, "yield stress vs effective plastic strain"),
        **{name: _curve(*_spotweld_first_pair(FRC),
                        "failure resultant (or stress, or force by direction)")
           for name in ("nrr", "nrs")},
        "nrt": _curve(RT, FRC, "failure force resultant vs strain rate"),
        **{name: _curve(RT, MOM, "failure moment resultant vs strain rate")
           for name in ("mrr", "mss", "mtt")},
    },
    # *CONSTRAINED_JOINT_STIFFNESS -- one keyword, four subtypes, and the
    # subtypes share column names where they mean the same thing: Z is a
    # translation along the axis in both TRANSLATIONAL and CYLINDRICAL, T a
    # rotation about it in both GENERALIZED and CYLINDRICAL. CYLINDRICAL's
    # radial columns (LCIDR / DLCIDR / DLCIDP) are left out on purpose -- see
    # the note beside ESR in FIELD_DIMENSIONS.
    "*CONSTRAINED_JOINT_STIFFNESS": {
        # the rotational subtypes: a moment against a rotation in radians
        **{name: _curve(N, MOM, "joint moment vs rotation")
           for name in ("lcidph", "lcidt", "lcidps",      # GENERALIZED
                        "lcidal", "lcidbt", "lcidg")},    # FLEXION-TORSION
        **{name: _curve(RT, MOM, "joint damping moment vs rotation rate")
           for name in ("dlcidph", "dlcidt", "dlcidps",
                        "dlcidal", "dlcidbt", "dlcidg")},
        # TRANSLATIONAL, and CYLINDRICAL's axial column
        **{name: _curve(L, FRC, "joint force vs displacement")
           for name in ("lcidx", "lcidy", "lcidz")},
        **{name: _curve(V, FRC, "joint damping force vs velocity")
           for name in ("dlcidx", "dlcidy", "dlcidz")},
    },
    "*BOUNDARY_PRESCRIBED_MOTION_NODE": {
        "lcid": _curve(_motion_abscissa, _prescribed_motion,
                       "the prescribed motion (what VAD selects) vs time"),
    },
    "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY": {
        # The header's default, and the per-node override of it.
        "lcidf": _curve(T, N, "the interpolation factor vs time"),
        "lcid": _curve(T, N, "the interpolation factor vs time"),
    },
    "*LOAD_NODE_POINT": {
        "lcid": _curve(T, _nodal_load, "the applied load vs time"),
    },
    "*LOAD_RIGID_BODY": {
        "lcid": _curve(T, _nodal_load, "the applied load vs time"),
    },
    "*LOAD_SHELL_ELEMENT": {
        "lcid": _curve(T, STR, "pressure vs time"),
    },
    "*LOAD_BODY_X": {
        "lcid": _curve(T, ACC, "base acceleration vs time"),
        "lciddr": _curve(T, ACC, "base acceleration vs time (dynamic relaxation)"),
    },
    "*ELEMENT_MASS_PART": {
        "lcid": _curve(T, N, "added-mass scale factor vs time"),
    },
    "*ELEMENT_SEATBELT_RETRACTOR": {
        "llcid": _curve(L, FRC, "pull-out force vs pull-out length"),
        "ulcid": _curve(L, FRC, "pull-in force vs pull-out length"),
        # The multi-level load limiter, and the one curve here whose abscissa is
        # not a quantity: it is a *SENSOR_SWITCH id, paired with the force limit
        # that switch arms. Saying so is what keeps the ids from being scaled.
        "lcfl": _curve(ID, FRC, "force limit vs *SENSOR_SWITCH id"),
    },
    "*ELEMENT_SEATBELT_SLIPRING": {
        # Both add to a Coulomb friction coefficient, as a function of the
        # normal force the belt presses on the ring with.
        "lcnffd": _curve(FRC, N, "dynamic friction addend vs normal force"),
        "lcnffs": _curve(FRC, N, "static friction addend vs normal force"),
    },
    "*CONTACT": {
        "lcidab": _curve(T, L, "airbag thickness vs time"),
        # Both of Card C's first two columns name a curve when written at or
        # below -1, and only then: above it they are a fraction, a set id or a
        # penetration depth. DPRFAC's curve gives the reduction factor and
        # DTSTIF's the time step, both against time.
        "dprfac": _curve(T, N, "penetration reduction factor vs time",
                         only_when=_at_or_below_minus_one),
        "dtstif": _curve(T, T, "contact stiffness time step vs time",
                         only_when=_at_or_below_minus_one),
        # RIGID_..._TO_RIGID_BODY Card 4: force against penetration, loading
        # and unloading (the other type-card curves are not classified yet,
        # so a conversion skips them and says so).
        "lcid": _curve(L, FRC, "rigid contact force vs penetration"),
        "unlcid": _curve(L, FRC, "rigid contact unloading force vs penetration"),
        "lcdc": _curve(V, DMP, "rigid contact damping coefficient vs penetration velocity"),
        # TIEBREAK OPTION 13/14 (the *MAT_240 columns): fracture energy against
        # the tiebreak layer's thickness.
        "lcg1c": _curve(L, STR * L, "mode I fracture energy vs layer thickness"),
        "lcg2c": _curve(L, STR * L, "mode II fracture energy vs layer thickness"),
        # DRAWBEAD: forces per unit bead length against displacement (LCIDRF
        # only when positive: negative it is a maximum bead force curve the
        # manual does not give the axes of), plastic strain through the
        # thickness against the parametric coordinate.
        "lcidrf": _curve(L, FRC / L, "draw bead bending force per length vs displacement",
                         only_when=_positive_token),
        "lcidnf": _curve(L, FRC / L, "draw bead normal force per length vs displacement"),
        "lceps": _curve(N, N, "plastic strain vs parametric thickness coordinate"),
        "lceps2": _curve(N, N, "plastic strain vs parametric thickness coordinate"),
        # INTERFERENCE: stiffness scale factors against time.
        "lcid1": _curve(T, N, "interference stiffness scale vs time (dynamic relaxation)"),
        "lcid2": _curve(T, N, "interference stiffness scale vs time"),
        # THERMAL_FRICTION: friction scale factors against temperature; the heat
        # transfer coefficient against time or temperature.
        "lcfst": _curve(K, N, "static friction scale factor vs temperature"),
        "lcfdt": _curve(K, N, "dynamic friction scale factor vs temperature"),
        "lch": _curve(_contact_lch_abscissa, NRG / (T * A * K),
                      "heat transfer coefficient vs time or temperature"),
        # ORTHO_FRICTION: a table of friction coefficient against interface
        # pressure, one curve per relative velocity (a 3D table adds
        # temperature outside); a coefficient against the direction of motion
        # in degrees; a scale factor against pressure.
        **{f"lc{n}_{side}": _curve(STR, N, "friction coefficient vs interface pressure",
                                   table_abscissa=V, nested={3: (K, V)})
           for n in (1, 2) for side in ("sa", "sb")},
        "lcfsa": _curve(N, N, "friction coefficient vs direction of motion (degrees)"),
        "lcfsb": _curve(N, N, "friction coefficient vs direction of motion (degrees)"),
        "lcpsa": _curve(STR, N, "friction scale factor vs interface pressure"),
        "lcpsb": _curve(STR, N, "friction scale factor vs interface pressure"),
    },
    "*ELEMENT_SEATBELT_PRETENSIONER": {
        "ptlcid": _curve(T, _pretensioner_ordinate,
                         "the pretensioner curve vs time after activation"),
    },
    "*AIRBAG_SIMPLE_AIRBAG_MODEL": {
        # The gas going in, against time; and the gas going out, against the
        # gauge pressure driving it through the vent.
        "lcid": _curve(T, M / T, "inflator mass flow rate vs time"),
        "lou": _curve(STR, M / T, "vent mass flow out vs gauge pressure"),
        # MU and AREA name a curve only when they are *negative*, and a
        # positive one is the quantity itself -- so reaching a curve through
        # them would take a shape factor of 1.0 for load curve 1. They are
        # left out for that reason rather than by oversight: a curve given
        # that way is reported as referenced by nothing, which is true of
        # everything this table can see.
    },
    "*DAMPING_GLOBAL": {
        "lcid": _curve(T, RT, "the damping constant vs time"),
    },
    "*DAMPING_PART_MASS": {
        "lcid": _curve(T, RT, "the damping constant vs time"),
    },
    # AX..AZ scale the curve as an acceleration; OMX..OMZ would make it an
    # angular velocity -- a curve used both ways is the conflict the report
    # names, and the translational reading is the one the load cases use.
    "*LOAD_BODY_GENERALIZED": {
        "lcid": _curve(T, ACC, "base acceleration vs time"),
        "drlcid": _curve(T, ACC, "base acceleration vs time (dynamic relaxation)"),
    },
    "*CONTROL_TIMESTEP": {
        "lctm": _curve(T, T, "the time-step size vs time"),
        "dt2mslc": _curve(T, T, "the mass-scaled time step DT2MS vs time"),
    },
    "*DATABASE_ABSTAT": {
        "lcur": _curve(T, T, "the output interval vs time"),
    },
    "*DATABASE_BINARY_D3PLOT": {
        "lcdt": _curve(T, T, "the output interval vs time"),
    },
    "*DATABASE_BINARY_INTFOR": {
        "lcdt": _curve(T, T, "the output interval vs time"),
    },
    # -- forming group (control_forming): curves ------------------------------
    "*CONTROL_FORMING_INITIAL_THICKNESS": {
        "lcid": _curve(L, L, "blank thickness vs distance along the vector"),
    },
    "*CONTROL_FORMING_ONESTEP": {
        "lcsdg": _curve(N, N, "plastic strain to failure vs stress triaxiality"),
    },
    "*CONTROL_FORMING_ONESTEP_DRAWBEAD": {
        "lcid": _curve(N, STR, "hardening: stress vs effective plastic strain"),
    },
    "*CONTROL_FORMING_SCRAP_FALL": {
        "lcid": _curve(T, _scrap_fall_ordinate,
                       "trim steel velocity (displacement if negative) vs time"),
    },
    "*CONTROL_FORMING_TEMPLATE": {
        "lcss": _curve(N, STR, "stress vs effective plastic strain"),
    },
    "*CONTROL_FORMING_USER": {
        "lcss": _curve(N, STR, "stress vs effective plastic strain"),
    },
    # *AIRBAG_SIMPLE_AIRBAG_MODEL's LCID is on card 2, which the parser keeps
    # verbatim rather than modelling -- there is no field here to reach it
    # through, so an entry for it would be one that can never fire. It belongs
    # here the day the card is modelled, and the test below is what will say so.
}

# --------------------------------------------------------------------------- #
# Field dimensions
# --------------------------------------------------------------------------- #

def _prony(count: int, moduli: str = "gi", decays: str = "betai") -> dict:
    """A Prony series: ``count`` (modulus, decay constant) pairs.

    The modulus is a stress and the decay constant is one over a time, which
    is the pair every viscoelastic material in the catalogue repeats.
    """
    out = {}
    for i in range(1, count + 1):
        out[f"{moduli}{i}"] = STR
        out[f"{decays}{i}"] = RT
    return out


def _stress_strain_points(count: int = 8) -> dict:
    """``EPS1..EPSn`` (strain, dimensionless) and ``ES1..ESn`` (stress)."""
    return {**{f"eps{i}": N for i in range(1, count + 1)},
            **{f"es{i}": STR for i in range(1, count + 1)}}


#: Canonical keyword name -> ``{field: Dimension | resolver | REVIEW}``.
#:
#: Only keywords that *have* a real (float / number) field need an entry; one
#: made entirely of ids and flags is covered by having nothing to convert.
#: ``test_every_dimensional_field_is_in_the_catalog`` is what says a keyword
#: or a field has been added without being classified here.
FIELD_DIMENSIONS: dict[str, dict[str, object]] = {

    # -- geometry and mesh -------------------------------------------------- #
    "*NODE": {"x": L, "y": L, "z": L},
    "*NODE_THICKNESS": {"thk": L},
    # _COMPOSITE's plies: a thickness and a material angle each. On a thick
    # shell the THICKs are "scaled to fit the element", so only their ratios
    # count -- scaling them all by one factor leaves those as they were.
    "*ELEMENT_SHELL": {**{f"thic{i}": L for i in range(1, 9)},
                       "beta": N,                     # a material angle
                       "offset": L,                   # along the normal
                       "thick": L, "b": N},
    # _ORTHO: the directions a and v (or BETA in A1) -- only where they point counts.
    "*ELEMENT_SOLID": {name: N for name in ("a1", "a2", "a3", "d1", "d2", "d3")},
    "*ELEMENT_TSHELL": {"beta": N, "thick": L, "b": N},
    "*ELEMENT_DISCRETE": {"s": N, "offset": L},
    "*ELEMENT_MASS": {"mass": M},
    "*ELEMENT_MASS_NODE_SET": {"mass": M},
    "*ELEMENT_MASS_PART": {"addmass": M, "finmass": M, "lcid": ID},
    "*ELEMENT_SEATBELT": {"slen": L},
    "*ELEMENT_SEATBELT_ACCELEROMETER": {"mass": M},
    "*INITIAL_FOAM_REFERENCE_GEOMETRY": {"x": L, "y": L, "z": L},
    "*AIRBAG_REFERENCE_GEOMETRY": {"x": L, "y": L, "z": L, "birth": T,
                                   "sx": N, "sy": N, "sz": N},
    "*AIRBAG_SHELL_REFERENCE_GEOMETRY": {"sx": N, "sy": N, "sz": N},
    "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY": {"x": L, "y": L, "z": L,
                                            "death": T, "deathd": T, "birth": T,
                                            "lcidf": ID, "lcid": ID},
    "*DEFINE_COORDINATE_SYSTEM": {name: L for name in
                                  ("xo", "yo", "zo", "xl", "yl", "zl",
                                   "xp", "yp", "zp")},
    # Two points -- on the x axis and in the xy plane, the origin being (0, 0, 0) --
    # of which only the directions matter: lengths, as XL and XP of the system
    # above are, and scaling them leaves the system as it was.
    "*DEFINE_COORDINATE_VECTOR": {name: L for name in
                                  ("xx", "yx", "zx", "xv", "yv", "zv")},
    # A vector is two points, so its components are lengths -- in CID's system
    # when one is named, which changes nothing about the dimension.
    "*DEFINE_VECTOR": {name: L for name in ("xt", "yt", "zt", "xh", "yh", "zh")},
    "*DEFINE_SD_ORIENTATION": {name: L for name in ("xt", "yt", "zt")},
    "*SET_SEGMENT": {"a1": REVIEW, "a2": REVIEW, "a3": REVIEW, "a4": REVIEW,
                     **{f"da{i}": REVIEW for i in range(1, 5)}},
    # A set's default attributes DA1..DA4: what they hold is up to the keyword
    # that reads them (a contact's failure data, a thickness...), so, as the
    # segment set's own A1..A4, they are the user's to convert. The solid sets'
    # card 1 has none (SID, SOLVER, ITS).
    **{name: {f"da{i}": REVIEW for i in range(1, 5)}
       for name in ("*SET_NODE_LIST", "*SET_NODE_LIST_GENERATE", "*SET_NODE_ADD",
                    "*SET_NODE_GENERAL", "*SET_PART_LIST", "*SET_PART_ADD",
                    "*SET_PART_GENERAL", "*SET_SHELL_LIST", "*SET_SHELL_ADD",
                    "*SET_SHELL_GENERAL", "*SET_BEAM")},

    # -- user integration rules ----------------------------------------------- #
    # Where a point sits and how much of the section it stands for are both
    # normalised -- the whole point of an integration rule is that it does not
    # know the size of what it integrates. The standard cross section's
    # dimensions are the exception: those are the shape itself.
    "*INTEGRATION_SHELL": {"s": N, "wf": N},
    "*INTEGRATION_BEAM": {
        "s": N, "t": N, "wf": N, "ra": N,
        **{f"d{i}": L for i in range(1, 7)},
        # SREF / TREF locate a reference surface the way NSLOC / NTLOC do on
        # *SECTION_BEAM: a position between -1 and 1, not a distance.
        "sref": N, "tref": N,
    },

    # -- moving and perturbing ------------------------------------------------ #
    "*PART_MOVE": {"xmov": L, "ymov": L, "zmov": L},
    # A perturbation field: an amplitude in the units of whatever it perturbs,
    # wavelengths and offsets in the space the model lives in, and a scale
    # factor over the top. The constants describing a *spectral* field's
    # correlation are not established here -- what a correlation constant means
    # follows the function it belongs to (CFTYPE) -- so they are reported rather
    # than converted, and so is the fade parameter, which the manual calls a
    # parameter controlling a distance rather than the distance.
    **{keyword: {
        "ampl": amplitude, "scl": N, "dtype": N,
        **{f"{axis}wl": L for axis in "xyz"},
        **{f"{axis}off": L for axis in "xyz"},
        "fade": REVIEW, "ellip1": REVIEW, "ellip2": REVIEW,
        **{f"cfc{i}": REVIEW for i in range(1, 4)},
    } for keyword, amplitude in (
        # A node is moved by a length and a shell thickness is one; what a
        # material parameter's amplitude is depends on the parameter (*MAT_238's
        # CMP), which this table does not claim to know.
        ("*PERTURBATION_NODE", L),
        ("*PERTURBATION_SHELL_THICKNESS", L),
        ("*PERTURBATION_MAT", REVIEW))},

    # -- sections ------------------------------------------------------------ #
    "*SECTION_SHELL": {
        "shrf": N, "propt": N, "qr": N, "nloc": N, "idof": N, "thkscl": N,
        "ithelfm": N,
        "t1": L, "t2": L, "t3": L, "t4": L, "marea": AD,
        **{f"b{i}": N for i in range(1, 9)},          # ply angles
    },
    "*SECTION_SOLID": {
        # COHOFF is a position between the faces (-1 to 1); the gasket and
        # cohesive thicknesses are lengths.
        "cohoff": N, "gaskett": L, "cohthk": L,
    },
    "*SECTION_TSHELL": {
        "shrf": N, "propt": N, "qr": N, "tshear": N,
        **{f"b{i}": N for i in range(1, 9)},          # ply angles
    },
    "*SECTION_BEAM": {
        "shrf": N, "qr": N, "cst": N, "scoor": N, "nsm": LD,
        # Card 2, whose columns depend on ELFORM. The names do not collide
        # across the forms, so one map covers all of them.
        "ts1": L, "ts2": L, "tt1": L, "tt2": L, "nsloc": N, "ntloc": N,
        # A standard cross section (STYPE): its dimensions, and the flag that
        # asks for the shear area to be worked out.
        **{f"d{i}": L for i in range(1, 7)}, "asa": N,
        "a": A, "iss": I4, "itt": I4, "j": I4, "sas": A, "sat": A, "ist": N, "itorm": N,
        "rampt": T, "stress": STR,
        "vol": VOL, "iner": INER, "ca": A, "offset": L,
        "rrcon": N, "srcon": N, "trcon": N,
        "print": N, "itoff": N, "pr": N, "iovpr": N, "iprstr": N,
        "ys": L, "zs": L, "iyr": I4, "izr": I4, "irr": I4,
        "iw": LENGTH ** 6, "iwr": LENGTH ** 6,
        # The generic fallback columns of an ELFORM this build does not model.
        **{f"p{i}": REVIEW for i in range(1, 9)},
    },
    "*SECTION_DISCRETE": {
        "kd": N,                       # dynamic magnification factor
        "v0": V, "cl": _discrete_travel, "fd": _discrete_travel,
        "cdl": _discrete_travel, "tdl": _discrete_travel,
    },
    "*SECTION_SEATBELT": {"area": A, "thick": L},

    # -- parts --------------------------------------------------------------- #
    "*PART": {
        # _INERTIA
        "xc": L, "yc": L, "zc": L, "tm": M,
        "ixx": INER, "ixy": INER, "ixz": INER,
        "iyy": INER, "iyz": INER, "izz": INER,
        "vtx": V, "vty": V, "vtz": V, "vrx": RT, "vry": RT, "vrz": RT,
        "xl": L, "yl": L, "zl": L, "xlip": L, "ylip": L, "zlip": L,
        # _CONTACT (the same columns as *CONTACT card 2/3)
        "fs": N, "fd": N, "dc": PER_VELOCITY, "vc": STR,
        "optt": L, "sft": N, "ssf": N, "cparm8": N,
    },

    # A composite part: its layers' thicknesses (a thick shell's are scaled to
    # fit the element, which one factor on all of them leaves as it was), their
    # angles, the shell's non-structural mass per area, and *PART's own options.
    "*PART_COMPOSITE": {
        "shrf": N, "nloc": N, "marea": AD, "thick": L, "b": N, "shrfac": N,
    },

    # -- contact and friction ------------------------------------------------ #
    "*CONTACT": {
        # The three standard cards.
        "fs": N, "fd": N, "dc": PER_VELOCITY, "vc": STR, "vdc": N,
        "bt": T, "dt": T,
        "sfsa": N, "sfsb": N, "sast": L, "sbst": L,
        "sfsat": N, "sfsbt": N, "fsf": N, "vsf": N,
        # Optional Card A -- flags, a curve id and two scale factors.
        "soft": N, "sofscl": N, "lcidab": ID, "maxpar": N, "sbopt": N,
        "depth": N, "bsort": N, "frcfrq": N,
        # Optional Card B. PENMAX is a penetration *distance*, SLDTHK a solid
        # element's contact thickness, and SLDSTF a stiffness that "overrides
        # the bulk modulus" -- so it is a stress.
        "penmax": L, "sldthk": L, "sldstf": STR,
        "thkopt": N, "shlthk": N, "snlog": N, "isym": N, "i2d3d": N,
        # Optional Card C. DPRFAC is a factor in every one of its readings (a
        # fraction, a *SET id, or a curve id written negative); DTSTIF is the
        # one that carries a unit, and only sometimes -- see the resolver.
        "igap": N, "ignore": N, "dprfac": N, "dtstif": _contact_dtstif,
        "edgek": N, "flangl": N, "cid_rcf": ID, "unused_c6": N,
        # Optional Card D. DTPCHK is a time interval between penetration
        # reports; DNLSCL is the distance the nonlinear force scaling runs over.
        "dtpchk": T, "dnlscl": L,
        "q2tri": N, "sfnbr": N, "fnlscl": N, "tcso": N, "tiedid": ID,
        "shledg": N,
        # Optional Cards E, F and G: flags, a friction scale factor, an angle
        # tolerance in degrees, and an offset flag.
        "sharec": N, "cparm8": N, "ipback": N, "srnde": N, "fricsf": N,
        "icor": N, "ftorq": N, "region": N,
        "pstiff": N, "ignroff": N, "fstol": N, "2dbinr": N, "ssftyp": N,
        "swtpr": N, "tetfac": N, "unused_f3": N,
        "shloff": N, "unused_g1": N, "cspothin": N, "ibeams2s": N, "tie_opt": N,
        # The cards some types carry before Optional Card A (contact.type_cards).
        # AUTOMATIC_..._TIEBREAK: failure stresses, energy release rates and a
        # normal stiffness per area (CN, "stress/length"); PARAM's meaning
        # follows OPTION (see the resolver).
        "option": N, "nfls": _tiebreak_quantity(STR), "sfls": _tiebreak_quantity(STR),
        "param": _tiebreak_param, "eraten": _tiebreak_quantity(STR * L),
        "erates": _tiebreak_quantity(STR * L), "ct2cn": N, "cn": STR / L,
        # Damping force per unit velocity per unit area.
        "dmp_1": DMP / A, "dmp_2": DMP / A, "dmp_3": DMP / A,
        # OPTION 13/14: fracture energies, rate parameters, peak tractions.
        "g1c_0": STR * L, "g1c_inf": STR * L, "edot_g1": REVIEW, "t0": STR, "t1": STR,
        "edot_t": REVIEW, "fg1": N, "lcg1c": ID,
        # PARAM < 0: a filter on the failure; the draft manual has no description of it.
        "rfiltf": REVIEW,
        "g2c_0": STR * L, "g2c_inf": STR * L, "edot_g2": REVIEW, "s0": STR, "s1": STR,
        "edot_s": REVIEW, "fg2": N, "lcg2c": ID,
        # ..._TIEBREAK_USER: counts and flags; the user parameters mean what the
        # user's subroutine says.
        "nhv": N, "offset": N, "nhmat": N, "nhwld": N,
        **{f"up{i}": REVIEW for i in range(1, 17)},
        # COMPOSITE / LUBRICATION: tensile failure traction, film thickness.
        "tfail": STR, "model": N, "cidmu": ID, "cideta": ID, "d_film": L,
        # SINGLE_SURFACE_TIED and TIED_WELD: a tying distance; TIED_WELD also a
        # welding temperature, a conductance and a time.
        "close": L, "temp": K, "hclose": NRG / (T * A * K), "ntprm": N, "nmhis": N,
        "nstwh": N, "nmtwh": N, "time": T,
        **{f"tprm{i}": REVIEW for i in range(1, 65)},
        # CONSTRAINT_..._TO_SURFACE: a penalty scale factor.
        "kpf": N,
        # DRAWBEAD: curves, a bead depth, counts, a truss part, bead geometry.
        "lcidrf": ID, "lcidnf": ID, "dbdth": L, "dfscl": N, "numint": N, "dbpid": ID,
        "eloff": N, "nbead": N, "epm": N, "epscale": N, "ending": L,
        "lceps": ID, "tscale": N, "lceps2": ID,
        "point1": ID, "point2": ID, "width": L, "effhgt": L,
        # ERODING: flags. INTERFERENCE: curves.
        "isym_eroding": N, "erosop": N, "iadj": N, "lcid1": ID, "lcid2": ID,
        # RIGID_..._TO_RIGID_BODY: force curves, an unloading stiffness.
        "lcid": ID, "fcm": N, "us": STIF, "unused_r4": N, "lcdc": ID, "dsf": N,
        "unlcid": ID,
        # TIEBREAK_NODES: failure forces and exponents. TIEBREAK_SURFACE: NFLS /
        # SFLS (above), a curve and a flag.
        "nflf": FRC, "sflf": FRC, "nen": N, "mes": N, "tblcid": ID, "thkoff": N,
        # CONTRACTION_JOINT: a key amplitude (a length), its frequency (per
        # length) and a direction.
        "mtcj": N, "alpha": L, "beta": L ** -1, "tsvx": N, "tsvy": N, "tsvz": N,
        # THERMAL: a conductivity, a radiation factor (Stefan-Boltzmann over the
        # emissivities), a conductance, two gap lengths, flags.
        "k": NRG / (T * L * K), "frad": NRG / (T * A * K ** 4),
        "h0": NRG / (T * A * K), "lmin": L, "lmax": L, "ftosa": N, "bc_flg": N,
        "algo": N,
        # THERMAL_FRICTION: curves, a formula number, user constants.
        "lcfst": ID, "lcfdt": ID, "formula": N, "a": ID, "b": ID, "c": ID, "d": ID,
        "lch": ID, **{f"uc{i}": REVIEW for i in range(1, 65)},
        # ORTHO_FRICTION: per direction and surface what Card 2 has for both.
        **{f"{name}{n}_{side}": dim
           for name, dim in (("fs", N), ("fd", N), ("dc", PER_VELOCITY), ("vc", STR),
                             ("lc", ID))
           for n in (1, 2) for side in ("sa", "sb")},
        "oacs_sa": N, "oacs_sb": N, "lcfsa": ID, "lcpsa": ID, "lcfsb": ID, "lcpsb": ID,
    },
    "*DEFINE_FRICTION": {
        "fs_d": N, "fd_d": N, "dc_d": PER_VELOCITY, "vc_d": STR,
        "fsij": N, "fdij": N, "dcij": PER_VELOCITY, "vcij": STR,
    },
    # Its two relatives are ratios and a direction: a friction coefficient is
    # dimensionless, the scale factors multiply one, and V1..V3 fix a direction
    # rather than a distance (the same reading *RIGIDWALL_PLANAR's D1..D3 get).
    "*DEFINE_FRICTION_ORIENTATION": {"v1": N, "v2": N, "v3": N,
                                     "lcid": ID, "lcidp": ID},
    "*DEFINE_FRICTION_SCALING": {"scalei": N, "scaleo": N, "cid": ID, "psid": ID},
    # Switching a part to rigid: when the switch may happen, the time step the
    # run is held to after it, and a contact thickness the switch has to clear.
    "*DEFORMABLE_TO_RIGID_AUTOMATIC": {"time1": T, "time2": T, "time3": T,
                                       "dtmax": T, "offset": L},
    # The properties LS-DYNA would otherwise recompute from the mesh.
    "*DEFORMABLE_TO_RIGID_INERTIA": {
        "xc": L, "yc": L, "zc": L, "tm": M,
        **{name: INER for name in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")},
    },
    "*RIGIDWALL_PLANAR": {
        "xt": L, "yt": L, "zt": L, "xh": L, "yh": L, "zh": L,
        "fric": N, "wvel": V, "birth": T, "death": T,
        "offset": L, "rwksf": N,
        # _ORTHO: friction coefficients per direction, and the decay constants
        # that take the dynamic one to the static one -- used as exp(-DECAY*v),
        # so one over a velocity, exactly as *CONTACT's DC is.
        "sfrica": N, "sfricb": N, "dfrica": N, "dfricb": N,
        "decaya": PER_VELOCITY, "decayb": PER_VELOCITY,
        # ... and the direction they are measured in: two nodes, or a vector.
        "node1": ID, "node2": ID, "d1": N, "d2": N, "d3": N,
        # _FINITE: the head of the wall's edge vector, and how long its edges are.
        "xhev": L, "yhev": L, "zhev": L, "lenl": L, "lenm": L,
        # _MOVING: a wall with a mass moves, and starts moving at V0.
        "mass": M, "v0": V,
        # _FORCES: where the contact force is reported. SOFT is a cycle count.
        "soft": N, "ssid": ID,
        **{f"n{i}": ID for i in range(1, 5)},
    },

    # -- constraints --------------------------------------------------------- #
    "*CONSTRAINED_JOINT_SPHERICAL": {"rps": N, "damp": N},
    # _SPC: CMO is a flag; _INERTIA: the body's centre, mass, inertia and initial velocities.
    "*CONSTRAINED_NODAL_RIGID_BODY": {
        "cmo": N, "xc": L, "yc": L, "zc": L, "tm": M,
        **{name: INER for name in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")},
        **{name: V for name in ("vtx", "vty", "vtz")},
        **{name: RT for name in ("vrx", "vry", "vrz")},
    },
    "*CONSTRAINED_SPOTWELD": {
        "sn": FRC, "ss": FRC, "n": N, "m": N, "tf": T, "ep": N, "tw": T,
    },
    "*CONSTRAINED_JOINT_STIFFNESS": {
        "rps": N,
        # Translational: stiffness against displacement, friction as a force.
        **{name: STIF for name in ("esx", "esy", "esz")},
        **{name: FRC for name in ("ffx", "ffy", "ffz", "ffr")},
        **{name: L for name in ("nsdx", "psdx", "nsdy", "psdy", "nsdz", "psdz",
                                "psdr", "rad1", "rad2")},
        "fs": N, "fd": N,
        # Rotational: stiffness against an angle, friction as a moment, and
        # the stop angles are angles -- dimensionless.
        #
        # ESR is CYLINDRICAL's radial column and sits here as a moment per
        # radian, while PSDR beside it is read as a displacement: the two
        # cannot both be right, and the manual's CYLINDRICAL card is what
        # settles it. Until someone does, LCIDR / DLCIDR / DLCIDP are left out
        # of CURVE_USES rather than converted on a guess.
        **{name: RSTIF for name in ("esal", "esbt", "esph", "esps", "est",
                                    "esr")},
        **{name: MOM for name in ("fmal", "fmbt", "fmph", "fmps", "fmt")},
        **{name: N for name in ("saal", "nsabt", "psabt", "nsaph", "psaph",
                                "nsaps", "psaps", "nsat", "psat")},
    },

    # -- initial and boundary conditions ------------------------------------- #
    "*INITIAL_VELOCITY": {
        **{name: V for name in ("vx", "vy", "vz", "vxe", "vye", "vze")},
        **{name: RT for name in ("vxr", "vyr", "vzr", "vxre", "vyre", "vzre")},
    },
    "*INITIAL_VELOCITY_NODE": {"vx": V, "vy": V, "vz": V,
                               "vxr": RT, "vyr": RT, "vzr": RT},
    "*INITIAL_VELOCITY_RIGID_BODY": {"vx": V, "vy": V, "vz": V,
                                     "vxr": RT, "vyr": RT, "vzr": RT},
    "*INITIAL_VELOCITY_GENERATION": {
        "omega": RT, "vx": V, "vy": V, "vz": V,
        "xc": L, "yc": L, "zc": L, "nx": N, "ny": N, "nz": N,
    },
    "*BOUNDARY_PRESCRIBED_MOTION_NODE": {
        "sf": N, "birth": T, "death": T,
        # The offset card: where the axis of a DOF 9/10/11 motion sits, and
        # the bodies and nodes a VAD 4 displacement is measured against.
        "offset1": L, "offset2": L,
        "lrb": ID, "node1": ID, "node2": ID,
    },

    # -- loads --------------------------------------------------------------- #
    "*LOAD_NODE_POINT": {"sf": N},
    "*LOAD_RIGID_BODY": {"sf": N},
    "*LOAD_SHELL_ELEMENT": {"sf": N, "at": T},
    "*LOAD_BODY_X": {"sf": N, "xc": L, "yc": L, "zc": L, "v1": N, "v2": N, "v3": N},

    # -- elements ------------------------------------------------------------ #
    # The beam's option cards. PARM1..PARM5 are the one place in this table
    # where the *column* does not fix the quantity: what each holds follows the
    # beam type on its *SECTION_BEAM (a thickness for type 1, an area for 2 and
    # 3, a volume and an inertia for 6), and the type is a property of the part,
    # so one block of beams can hold several readings of the same column. Left
    # as REVIEW rather than resolved through the part, because the resolver
    # answers per keyword and the answer is per row.
    "*ELEMENT_BEAM": {
        **{f"parm{i}": REVIEW for i in range(1, 6)},
        # SECTION: the dimensions of a standard resultant cross section.
        **{f"d{i}": L for i in range(1, 7)},
        # SCALAR / SCALR: the lumped volume and inertia of a type 6 or MAT_146
        # beam, which are what its time step is computed from.
        "vol": VOL, "iner": INER,
        # OFFSET: a vector per end node. ORIENTATION: a direction, not a place.
        **{f"w{axis}{end}": L for end in (1, 2) for axis in ("x", "y", "z")},
        "vx": N, "vy": N, "vz": N,
    },
    "*ELEMENT_BEAM_PULLEY": {
        # Coulomb coefficients and the decay that takes the static one to the
        # dynamic one -- used as exp(-DC*v), so one over a velocity, as on
        # *DEFINE_FRICTION -- plus the length below which the beam is remeshed.
        "fd": N, "fs": N, "dc": PER_VELOCITY, "lmin": L,
    },
    "*ELEMENT_INERTIA": {
        **{name: INER for name in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")},
        "mass": M, "x_off": L, "y_off": L, "z_off": L,
    },
    "*ELEMENT_SEATBELT_SENSOR": {
        # One entry per sensor type: an acceleration held over a time, a
        # pull-out rate (a length per time) held over a time, a time, a distance
        # band, a pull-out band. Pull-out is belt paid out -- a length.
        "acc": ACC, "atime": T, "pulrat": V, "pultim": T, "time": T,
        "dmx": L, "dmn": L, "pulmx": L, "pulmn": L,
    },

    # -- seatbelts ----------------------------------------------------------- #
    "*ELEMENT_SEATBELT_RETRACTOR": {
        "tdel": T, "pull": L, "lfed": L, "lcfl": ID, "flopt": N,
        "llcid": ID, "ulcid": ID,
    },
    "*ELEMENT_SEATBELT_PRETENSIONER": {
        # LMTPIN is a limiting *pull-in*, which is an amount of belt: a length,
        # beside LMTFRC's force. It was carried as unestablished.
        "time": T, "ptlcid": ID, "lmtfrc": FRC, "lmtpin": L,
    },
    "*ELEMENT_SEATBELT_SLIPRING": {
        "fc": N, "fcs": N, "ltime": T, "dc": T, "k": N,
        "funcid": ID, "lcnffd": ID, "lcnffs": ID,
    },

    # -- the state a dynain carries ------------------------------------------ #
    # A strain is dimensionless and a stress is a stress; the rest of what these
    # keywords hold is a number whose meaning belongs to the material that
    # stored it. A history variable can be anything -- a damage fraction, a back
    # stress, an initial volume -- so it is REVIEW rather than guessed at: the
    # conversion reports it and leaves it, which is the only reading that is
    # right for all of them.
    "*INITIAL_STRAIN_BEAM": {
        # Displacements along, and rotations about, the beam's local axes.
        "rdisp": L, "sdisp": L, "tdisp": L,
        "rrot": N, "srot": N, "trot": N,
    },
    "*INITIAL_STRAIN_SOLID": {name: N for name in
                              ("epsxx", "epsyy", "epszz", "epsxy", "epsyz", "epszx")},
    "*INITIAL_STRAIN_SHELL": {
        **{name: N for name in
           ("epsxx", "epsyy", "epszz", "epsxy", "epsyz", "epszx")},
        "t": N,                     # the point's parametric coordinate, -1..1
    },
    "*INITIAL_STRESS_SOLID": {
        **{name: STR for name in
           ("sigxx", "sigyy", "sigzz", "sigxy", "sigyz", "sigzx")},
        "eps": N,                   # effective plastic strain
        **{f"hisv{i}": REVIEW for i in range(1, 6)},
        **{f"thhsv{i}": REVIEW for i in range(1, 6)},
    },
    "*INITIAL_STRESS_SHELL": {
        **{name: STR for name in
           ("sigxx", "sigyy", "sigzz", "sigxy", "sigyz", "sigzx")},
        "eps": N, "t": N,
        **{f"hisv{i}": REVIEW for i in range(1, 9)},
        # Tensor data taken out of the history variables -- the same unknown.
        **{name: REVIEW for name in
           ("tenxx", "tenyy", "tenzz", "tenxy", "tenyz", "tenzx")},
        **{f"thhsv{i}": REVIEW for i in range(1, 6)},
    },
    # The beam's card is the one place where naming the column does not settle
    # the quantity: the same six columns are stresses for a Hughes-Liu or truss
    # beam and a force with five moments for a resultant beam, and which it is
    # follows from ELFORM on the part's *SECTION_BEAM. Scaling a moment as a
    # stress would be wrong by a length, so this table does not claim to know.
    "*INITIAL_STRESS_BEAM": {
        **{name: REVIEW for name in
           ("sig11", "sig22", "sig33", "sig12", "sig23", "sig31", "eps")},
        **{f"hisv{i}": REVIEW for i in range(1, 6)},
        **{f"ax{i}": REVIEW for i in range(1, 13)},
    },

    # -- curves, tables and transformations ---------------------------------- #
    # A curve's numbers are converted from the *use* of the curve, not from
    # here -- and the conversion goes into SFA and SFO rather than into the
    # points. LS-DYNA evaluates the curve as ``SFA x (value + OFFA)``, so one
    # factor per axis converts all of it, offsets included; the points then
    # stay the numbers somebody measured or digitised, which is what a curve
    # is for. The points and offsets are listed so that nothing else scales
    # them by mistake: they carry a dimension, and it is deliberately not
    # applied to them.
    "*DEFINE_CURVE": {"sfa": FROM_USE, "sfo": FROM_USE,
                      "a": FROM_USE, "o": FROM_USE,
                      "offa": FROM_USE, "offo": FROM_USE},
    "*DEFINE_CURVE_FUNCTION": {"sfa": N, "sfo": N,
                               "offa": FROM_USE, "offo": FROM_USE},
    # The table's own abscissa goes the same way its curves' do: through SFA.
    "*DEFINE_TABLE": {"sfa": FROM_USE, "offa": FROM_USE, "value": FROM_USE},
    # The rest of the table family is FROM_USE for the same reason -- a table's
    # numbers mean what the field referencing it means. A ``_2D`` names its
    # curves and a ``_3D`` / ``_{X}D`` its tables, so the conversion carries the
    # use down the nest, level by level, as CurveUse.nested states it for that
    # depth; a depth the field does not state is left alone whole and reported.
    "*DEFINE_TABLE_2D": {"sfa": FROM_USE, "offa": FROM_USE, "value": FROM_USE,
                         "curveid": ID},
    "*DEFINE_TABLE_3D": {"sfa": FROM_USE, "offa": FROM_USE, "value": FROM_USE,
                         "tableid": ID},
    # COMPACT's numbers are the table itself -- one ordinate and its NVAR
    # abscissa values per row -- plus the optional scale factors over them. The
    # history-variable numbers, the discretisation digits and LCINT are counts
    # and names, so they are not listed, as *DEFINE_CURVE's LCINT is not.
    "*DEFINE_TABLE_COMPACT": {
        "sfo": FROM_USE, **{f"sfa{i}": FROM_USE for i in range(1, 10)},
        "o": FROM_USE, **{f"a{i}": FROM_USE for i in range(1, 10)},
    },
    # MATRIX scales and offsets the numbers in a file this library never opens,
    # so its factors carry the dimensions of data that is not in the deck at all
    # -- and converting those factors converts the file.
    "*DEFINE_TABLE_MATRIX": {
        "nrow": N, "ncol": N,
        "srow": FROM_USE, "scol": FROM_USE, "sval": FROM_USE,
        "orow": FROM_USE, "ocol": FROM_USE, "oval": FROM_USE,
    },
    "*DEFINE_CURVE_SMOOTH": {"dist": L, "tstart": T, "tend": T, "trise": T,
                             "vmax": V},
    "*DEFINE_TRANSFORMATION": {**{f"a{i}": REVIEW for i in range(1, 8)},
                               **{f"m{r}{c}": REVIEW for r in range(1, 5)
                                  for c in range(1, 5)}},
    "*INCLUDE_TRANSFORM": {"fctmas": N, "fcttim": N, "fctlen": N, "fcttem": N, "fctchg": N},

    # -- control, database, damping ------------------------------------------ #
    "*CONTROL_TERMINATION": {
        "endtim": T, "endcyc": N, "dtmin": N, "endeng": N, "endmas": N,
        "nosol": N,
    },
    "*CONTROL_BULK_VISCOSITY": {"q1": N, "q2": N, "type": N, "btype": N,
                                "tstype": N},
    "*CONTROL_ACCURACY": {name: N for name in
                          ("osu", "inn", "pidosu", "iacc", "exacc", "srtflg")},
    "*CONTROL_MAT": {"maef": N, "unused_c2": N, "umchk": N, "oldintp": N, "impcont": N,
                     "unused_c6": N, "psmaef": ID, "rateset": ID},
    "*CONTROL_PARALLEL": {name: N for name in ("ncpu", "numrhs", "const", "para")},
    # UNLENG / UNTIME / UNFORC turn this deck's units into the coupled code's:
    # numbers whose right value follows the unit system -- to be reviewed.
    "*CONTROL_COUPLING": {"unleng": REVIEW, "untime": REVIEW, "unforc": REVIEW,
                          "timidl": T, **{name: N for name in
                                          ("flipx", "flipy", "flipz", "subcyl")}},
    "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION": {
        f"v{i}": REVIEW for i in range(1, 10)},       # meaning follows TYPE
    # -- mpp group (control_mpp) ----------------------------------------------
    # Ids, flags and cost factors are numbers; FREQ is a time interval when
    # positive and a count of redecompositions when negative -- to be reviewed.
    "*CONTROL_MPP_CONTACT_GROUPABLE": {"grp": N},
    "*CONTROL_MPP_DECOMPOSITION_ADJUST_MTYPE_COST": {
        "typeid": N, "a": N, "b": N},
    "*CONTROL_MPP_DECOMPOSITION_ADJUST_PART_COST": {"pid": ID, "a": N, "b": N},
    "*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS": {
        "id": ID, **{name: N for name in ("type", "nproc", "frstp", "nptot")}},
    "*CONTROL_MPP_DECOMPOSITION_BAGREF": {f"bagid{i}": ID for i in range(1, 9)},
    "*CONTROL_MPP_DECOMPOSITION_CONTACT_DISTRIBUTE": {
        f"id{i}": ID for i in range(1, 6)},
    "*CONTROL_MPP_DECOMPOSITION_CONTACT_ISOLATE": {f"id{i}": ID for i in range(1, 6)},
    "*CONTROL_MPP_DECOMPOSITION_DEFORMED_GEOMETRY": {"sph": N},
    "*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_ALE_ELEMENTS": {"overlap": N},
    "*CONTROL_MPP_DECOMPOSITION_ELCOST": {"itype": N},
    "*CONTROL_MPP_DECOMPOSITION_NUMPROC": {"n": N},
    "*CONTROL_MPP_DECOMPOSITION_OUTDECOMP": {"itype": N},
    "*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE": {f"id{i}": ID for i in range(1, 9)},
    "*CONTROL_MPP_DECOMPOSITION_PARTSET_DISTRIBUTE": {
        f"id{i}": ID for i in range(1, 9)},
    "*CONTROL_MPP_DECOMPOSITION_REDECOMPOSITION": {
        "freq": REVIEW, "defgeo": N, "weight": N, "remsph": N, "stime": T, "sampt": T},
    "*CONTROL_MPP_DECOMPOSITION_SCALE_CONTACT_COST": {
        "sf": N, **{f"id{i}": ID for i in range(1, 16)}},
    "*CONTROL_MPP_DECOMPOSITION_SCALE_FACTOR_SPH": {"sf": N},
    "*CONTROL_MPP_REBALANCE": {name: N for name in ("ncycle", "icoor", "icost", "thres")},
    # DX..EZ are ratios of the box dimensions; ID is -NTOTRF.
    "*CONTROL_REFINE_MPP_DISTRIBUTION": {
        "id": ID, **{name: N for name in ("dx", "dy", "dz", "ex", "ey", "ez")}},
    # -- forming group (control_forming) --------------------------------------
    # Ids, flags and counts are N / ID; the sheet-metal quantities are lengths
    # (tool travel, gaps, blank thickness, node coordinates), times and a
    # velocity / acceleration of the tool. Angles are degrees (N). The vectors
    # (VX..) are directions, not lengths. Y1/LCID, Y2/CIDT, NSKIP and DT/CYCLE
    # read as a quantity or a curve id / a count by sign -- to be reviewed.
    "*CONTROL_FORMING_AUTO_NET": {
        "idnet": ID, "itype": N, "idv": ID, "idp": ID, "x": L, "y": L, "z": L,
        "sx": L, "sy": L, "offset": L},
    "*CONTROL_FORMING_AUTOCHECK": {name: N for name in
                                   ("icheck", "igd", "ioffset", "ioutput", "ifsharp")},
    "*CONTROL_FORMING_AUTOPOSITION_PARAMETER": {
        "pid": ID, "cid": ID, "dir": N, "mpid": ID, "position": N,
        "premove": L, "thick": L},
    "*CONTROL_FORMING_BESTFIT": {
        "ifit": N, "nskip": REVIEW, "gaponly": N, "ifast": N, "ifset": ID,
        "nsets": ID, "nsett": ID},
    "*CONTROL_FORMING_HOME_GAP": {
        "psidu": ID, "psidl": ID, "gap": L, "mvinc": L, "istop": N},
    "*CONTROL_FORMING_INITIAL_THICKNESS": {
        "pid": ID, "lcid": ID, "x0": L, "y0": L, "z0": L, "vx": N, "vy": N, "vz": N},
    "*CONTROL_FORMING_MAXID": {
        "pid": ID, "maxidn": ID, "maxide": ID, "unused_c4": N, "i2dynain": N},
    "*CONTROL_FORMING_ONESTEP": {
        "option": N, "tsclmax": N, "autobd": N, "tsclmin": N, "epsmax": N,
        "unused_c6": N, "lcsdg": ID, "dmgexp": N},
    "*CONTROL_FORMING_ONESTEP_AUTO_CONSTRAINT": {
        "icon": N, "node1": ID, "node2": ID, "node3": ID, "padid": ID, "unused_c6": N,
        "idraw": ID},
    "*CONTROL_FORMING_ONESTEP_DRAWBEAD": {
        "ndset": ID, "lcid": ID, "th": L, "percnt": N},
    "*CONTROL_FORMING_ONESTEP_FRICTION": {"ndset": ID, "bdton": FRC, "frict": N},
    "*CONTROL_FORMING_ONESTEP_ORTHO": {"pid": ID, "node1": ID, "node2": ID},
    "*CONTROL_FORMING_OUTPUT": {
        "cid": ID, "nout": N, "tbeg": T, "tend": T, "y1_lcid": REVIEW,
        "y2_cidt": REVIEW, "y3": L, "y4": L},
    "*CONTROL_FORMING_PARAMETER_READ": {"method": N, "line": N, "begin": N, "end": N},
    "*CONTROL_FORMING_POSITION": {"pid": ID, "premove": L, "target": ID},
    "*CONTROL_FORMING_PRE_BENDING": {
        "pset": ID, "radius": L, "vx": N, "vy": N, "vz": N, "xc": L, "yc": L,
        "zc": L, "cid": ID},
    "*CONTROL_FORMING_PROJECTION": {
        "pidb": ID, "pidt": ID, "gap": L, "nrbst": N, "nrtst": N},
    "*CONTROL_FORMING_REMOVE_ADAPTIVE_CONSTRAINTS": {"pid": ID},
    "*CONTROL_FORMING_SCRAP_FALL": {
        "pid": ID, "vectid": ID, "ndset": ID, "lcid": ID, "depth": L, "dist": L,
        "idrgd": ID, "ifseed": N, "ndbead": ID, "seedx": L, "seedy": L, "seedz": L,
        "effset": L, "gap": L, "ipset": ID, "extend": L, "newid": ID},
    "*CONTROL_FORMING_SHELL_TO_TSHELL": {
        "pid": ID, "thick": L, "midsf": N, "idsegb": ID, "idsegt": ID},
    "*CONTROL_FORMING_STONING": {
        "istone": N, "length": L, "width": L, "step": L, "direct": N, "reverse": N,
        "method": N, "node1": ID, "node2": ID, "sid": ID, "itype": N,
        "v1": N, "v2": N, "v3": N},
    "*CONTROL_FORMING_STRAIN_RATIO_SMOOTH": {"dt_cycle": REVIEW, "weight": N},
    # E / DENSITY / K are in the unit system UNIT names when AL/FE is given.
    "*CONTROL_FORMING_TEMPLATE": {
        "idtemp": N, "blkid": ID, "dieid": ID, "pnch": ID, "bndu": ID, "bndl": ID,
        "type": N, "prebd": L, "lcss": ID, "r00": N, "r45": N, "r90": N, "e": STR,
        "density": D, "pr": N, "k": STR, "n": N, "mtyp": N, "unit": N, "thick": L,
        "gap": L, "fs": N, "patern": N, "vmax": V, "vx": N, "vy": N, "vz": N,
        "vid": ID, "amax": ACC, "lvlada": N, "sizeada": L, "timsada": N, "d3plt": N},
    # MOVE_CARDS: rotation (axis, point, angle in degrees), translation, points.
    "*CONTROL_FORMING_TIPPING": {
        "pid_sid": ID, "itype": N, "istrain": N, "ifstrss": N, "nmove": N,
        **{f"v{k}{i}": N for k in range(1, 13) for i in (1, 2, 3)},
        **{f"{c}0{k}": L for k in range(1, 13) for c in "xyz"},
        **{f"dista{k}": N for k in range(1, 13)},
        **{f"d{c}{k}": L for k in range(1, 13) for c in "xyz"},
        **{f"{c}{k}": L for k in range(1, 7) for c in "xyz"}},
    "*CONTROL_FORMING_TRAVEL": {
        "pid": ID, "vid": ID, "travel": L, "target": ID, "gap": L, "phase": N,
        "follow": ID},
    "*CONTROL_FORMING_TRIM_MERGE": {"imerge": N, "gapm": L},
    "*CONTROL_FORMING_TRIM_SOLID_REFINEMENT": {"irefine": N, "ilevel": N},
    "*CONTROL_FORMING_TRIMMING": {"psid": ID, "unused_c2": N, "ityp": N},
    "*CONTROL_FORMING_UNFLANGING": {
        "noption": N, "dvid": ID, "nunbend": N, "stfbend": N, "stfcnt": N,
        "iflimit": N, "dist": L, "ilinear": N, "nb1": ID, "nb2": ID, "nb3": ID,
        "charlen": L, "ndouter": ID},
    "*CONTROL_FORMING_UNFLANGING_OUTPUT": {"thmx": L, "thmn": L, "epsmx": N},
    "*CONTROL_FORMING_USER": {
        "blank": ID, "type": N, "thick": L, "r00": N, "r45": N, "r90": N, "unit": N,
        "lcss": ID, "k": STR, "n": N, "e": STR, "density": D, "pr": N, "fs": N,
        "mtype": N, "patern": N, "vmax": V, "amax": ACC, "lvlada": N, "sizeada": L,
        "adatims": N, "d3plt": N, "gap": L},
    "*DATABASE_ABSTAT": {"dt": T, "option1": N, "lcur": ID},
    "*DATABASE_BINARY_D3PLOT": {"dt": T, "lcdt": ID},
    "*DATABASE_BINARY_INTFOR": {"dt": T, "lcdt": ID},
    "*DATABASE_CROSS_SECTION_PLANE": {
        # ID names the section for *DATABASE_HISTORY, ITYPE selects what the
        # plane cuts -- both names rather than quantities.
        "id": ID, "itype": N,
        **{name: L for name in ("xct", "yct", "zct", "xch", "ych", "zch",
                                "radius", "xhev", "yhev", "zhev",
                                "lenl", "lenm")}},
    "*DAMPING_GLOBAL": {
        "valdmp": RT, "lcid": ID,
        **{name: N for name in ("stx", "sty", "stz", "srx", "sry", "srz")},
    },
    "*DAMPING_PART_STIFFNESS": {"coef": N},
    "*DAMPING_PART_MASS": {"sf": N, **{name: N for name in
                                       ("stx", "sty", "stz", "srx", "sry", "srz")}},
    "*INITIAL_VELOCITY_GENERATION_START_TIME": {"stime": _start_time},
    "*LOAD_BODY_GENERALIZED": {"xc": L, "yc": L, "zc": L, **{
        name: N for name in ("ax", "ay", "az", "omx", "omy", "omz")}},
    "*DEFINE_ELEMENT_DEATH_SOLID": {"time": T, "percent": N},
    "*SENSOR_SWITCH": {"value": _sensor_switch_value, "timwin": T, "tdelay": T},
    "*TERMINATION_SENSOR": {},
    "*HOURGLASS": {"qm": N, "q1": N, "q2": N, "qb": N, "qw": N},
    "*SENSOR_DEFINE_FORCE": {"birth": T, "death": T, "dtupd": T},
    "*SENSOR_DEFINE_CALC-MATH": {"birth": T, "death": T, "dtupd": T},
    "*SENSOR_DEFINE_FUNCTION": {"birth": T, "death": T, "dtupd": T},
    "*SENSOR_DEFINE_MISC": {"birth": T, "death": T, "dtupd": T},
    "*SENSOR_DEFINE_NODE": {"birth": T, "death": T, "dtupd": T},
    # SF and PWR shape the sensed value: [SF * value] ** PWR, no unit of their own.
    "*SENSOR_DEFINE_ELEMENT": {"birth": T, "death": T, "dtupd": T, "sf": N, "pwr": N},
    # C23 / C23V: a vent coefficient (a curve id when negative); AMAX an area.
    "*SENSOR_SWITCH_SHELL_TO_VENT": {
        "c23": N, "amax": AREA,
        **{f"ftime{i}": T for i in range(1, 16)},
        **{f"c23v{i}": N for i in range(1, 16)}},
    "*AIRBAG_SIMPLE_AIRBAG_MODEL": {
        # Card 1.
        "vsca": N, "psca": N, "vini": VOL, "mwd": NRG, "spsf": N,
        # Cards 2b.1 - 2b.3, the sensor an RBID < 0 inflator waits for: the
        # accelerations and how long they must be exceeded for, the velocity
        # change, and the displacement increment. A trigger left in the source
        # system's units is a bag that fires or does not, rather than one that
        # fires late.
        **{name: ACC for name in ("ax", "ay", "az", "amag")},
        "tdur": T,
        **{name: V for name in ("dvx", "dvy", "dvz", "dvmag")},
        **{name: L for name in ("ux", "uy", "uz", "umag")},
        # Card 3, the gas. CV and CP are "e.g. Joules/kg/K", which between the
        # two HBM systems is a factor of a million -- a heat capacity of 700
        # in kg-mm-ms is 7e8 in t-mm-s, and left alone it was a bag inflating
        # a million times too slowly.
        "cv": SPECIFIC_HEAT, "cp": SPECIFIC_HEAT,
        "t": K, "lcid": ID, "pe": STR, "ro": D,
        # MU is a shape factor, and a *negative* MU is the id of a curve
        # giving it. Dimensionless whichever it is, so nothing has to choose.
        "mu": N,
        # AREA is not: it is an exit area, and a negative one is a curve id
        # that must not be scaled. mm2 is mm2 in both HBM systems, so this
        # only matters against a third -- which is exactly when nobody would
        # be looking.
        "area": _airbag_exit_area,
        # Card 4a, read when CV is zero: the gas by its molar constants. The
        # mole is a count and does not scale, so what is left of "per mole" is
        # energy per degree -- and MW, "kg/mole", is a mass.
        "lou": ID, "t_ext": K, "mw": M,
        "a": ENERGY_PER_DEGREE, "gasc": ENERGY_PER_DEGREE,
        "b": ENERGY_PER_DEGREE / TEMPERATURE,
    },

    # -- equation of state --------------------------------------------------- #
    "*EOS_GRUNEISEN": {
        "c": V, "s1": N, "s2": N, "s3": N, "gamma0": N, "a": N,
        "e0": ENERGY_DENSITY, "v0": N, "unused": N,
    },
}


# --------------------------------------------------------------------------- #
# *CONTROL_* group "other" (keywords/control.py)
#
# Solver settings throughout: flags, counts, factors and ids are dimensionless;
# what is left is a time, a length, a pressure, a stiffness. A number that is
# a quantity only on one side of zero (a length, or a curve id when negative)
# has a resolver, one whose unit follows another field is REVIEW.
# --------------------------------------------------------------------------- #

def _by_sign(field, positive, negative):
    """A field that is ``positive`` as written and ``negative`` when below zero."""
    def resolve(deck, keyword):
        value = deck.resolve(keyword.values.get(field))
        return negative if isinstance(value, (int, float)) and value < 0 else positive
    return resolve


def _names(dimension, *names):
    return dict.fromkeys(names, dimension)


def _refine_removal(*extra):
    """The cards 2 and 3 of the ``*CONTROL_REFINE_*`` keywords (refinement, removal)."""
    return {
        **_names(N, "type", "nlvl", "ielout", "ntotrf", "ncycrf", "critrf", "layrf", "maxrm",
                 "ncycrm", "critrm", *extra),
        **_names(REVIEW, "valrf", "valrm"),                # the unit follows CRITRF / CRITRM
        **_names(T, "begrf", "endrf"),
        "begrm": _by_sign("begrm", T, N), "endrm": T,
    }


FIELD_DIMENSIONS.update({
    "*CONTROL_2D_REMESHING_REGION": {
        "ltyp": N, **_names(REVIEW, *(f"par{i}" for i in range(1, 8)))},   # follow LTYP
    "*CONTROL_ACOUSTIC": {"macdvp": N},
    "*CONTROL_ACOUSTIC_COUPLING": _names(N, "maccpl", "acecf1", "acecf2", "acecf3", "acecf4"),
    "*CONTROL_ACOUSTIC_SPECTRAL": _names(N, "maseord", "masehrf", "masekfl", "maseigx",
                                         "maseplt"),
    "*CONTROL_ADAPSTEP": {"factin": N, "dfactr": N},
    "*CONTROL_ADAPTIVE": {
        **_names(N, "adptol", "adptyp", "maxlvl", "ioflag", "adpd3p", "adpass", "ireflg",
                 "memory", "orient", "maxel", "adpscl", "adpdam", "adpmic", "adptgen", "dam1",
                 "iadpn90", "iadpgh", "ncfreq", "iadpcl", "adpctl", "d3trace", "ifsand", "adperr",
                 "iadpcf", "cnla", "mmm2d", "inmemry",
                 *(f"unused_c{i}" for i in (1, 2, 3, 4, 5, 7))),
        **_names(T, "adpfreq", "tbirth", "tdeath", "cbirth", "cdeath"),
        **_names(ID, "lcadp", "lclvl"),
        "adpsize": L, "adpene": L,
        "adpth": _by_sign("adpth", L, N),          # a thickness, or a ratio when negative
    },
    "*CONTROL_ADAPTIVE_CURVE": {"idset": ID, "itype": N, "n": N, "smin": L, "itriopt": N},
    "*CONTROL_AIRBAG": {"ckerr": N},
    "*CONTROL_ALE": {
        **_names(N, "dct", "nadv", "meth", "afac", "bfac", "cfac", "dfac", "efac", "aafac",
                 "vfact", "prit", "ebc", "ncpl", "nbkt", "imascl", "checkr", "beamin",
                 "mmgpref", "dtmufac", "optimpp", "ialedr", "bndflx", "minmas"),
        **_names(T, "start", "end"),
        **_names(STR, "pref", "pdifmx"),             # reference pressure, pressure difference
        "nsidebc": ID,
    },
    "*CONTROL_CHECK_SHELL": {"psid": ID, "ifauto": N, "convex": N, "adpt": N,
                             "aratio": N, "angle": N, "smin": L},
    "*CONTROL_COARSEN": {"icoarse": N, "angle": N, "nseed": N, "psid": ID, "smax": L,
                         **_names(ID, *(f"n{i}" for i in range(1, 9)))},
    "*CONTROL_CONSTRAINED": _names(N, "sprchk", "sprsmd", "sprsrch", "skpcnrb"),
    # TH is a thickness; EDC decays with velocity, VFC is a stress (as VC of *CONTACT).
    "*CONTROL_CONTACT": {
        **_names(N, "slsfac", "rwpnal", "islchk", "shlthk", "penopt", "thkchg", "orien",
                 "enmass", "usrstr", "usrfrc", "nsbcs", "interm", "xpene", "ssthk", "ecdt",
                 "tiedprj", "sfric", "dfric", "th_sf", "pen_sf", "ptscl", "ignore",
                 "frceng", "skiprwg", "outseg", "spotstp", "spotdel", "spothin", "dir_tie",
                 "isym", "nserod", "rwgaps", "rwksf", "icov", "swradf", "ithoff", "shledg",
                 "pstiff", "ithcnt", "tdcnof", "ftall", "unused_c6", "shltrw", "igactc",
                 "irevspt", "unused_c2", "cohtiem", "tieopt", "strobj"),
        "edc": PER_VELOCITY, "vfc": STR, "th": L, "rwgdth": T,
        "defblk": STR,                    # the default bulk modulus of the contact stiffness
    },
    "*CONTROL_CPG": _names(N, "ncpc", "verb", "nslip", "ibchk", "icorr", "iturb",
                           *(f"unused_c{i}" for i in (1, 3, 5))),
    "*CONTROL_CPM": _names(N, "cpmout", "np2p", "ncpmts", "cpmerr", "sffdc", "blkv", "cpmmf",
                           "p2pmix", "pmis"),
    # CPUTIM is seconds of machine time, not of the model's time unit.
    "*CONTROL_CPU": {"cputim": N, "iglst": N},
    "*CONTROL_DISCRETE_ELEMENT": {
        **_names(N, "ndamp", "tdamp", "frics", "fricr", "sheark", "cap", "vtk", "vol", "ang",
                 "ignore", "nbuf", "parallel", "fricd", "ncrb", "tfac", "idesoft", "sofscl",
                 "iskip", "maxnei", "unused_c3", "unused_c4", "unused_c5"),
        **_names(REVIEW, "normk", "gamma", "cp", "tc"),
        "gap": L, "lnorm": ID, "lshear": ID, "dc": PER_VELOCITY, "bt": T, "dt": T,
        # The convective heat transfer coefficient (W/(m2 K)) and the ambient temperature.
        "ht_coef": NRG / (T * A * K), "atm_tmp": K,
    },
    "*CONTROL_DYNAMIC_RELAXATION": {
        **_names(N, "nrcyck", "drtol", "drfctr", "tssfdr", "irelal", "edttl", "idrflg",
                 "nc", "np"),
        "drterm": T, "drtmin": T, "drpset": ID, "psid": ID, "vecid": ID,
    },
    "*CONTROL_EFG": _names(N, "ispline", "idila", "inint", "imlm", "etol", "ideb", "hsort",
                           "ssort"),
    "*CONTROL_ENERGY": _names(N, "hgen", "rwen", "slnten", "rylen", "irgen", "maten",
                              "drlen", "disen"),
    # CONM / CONL / CONT / CONP turn this deck's units into the library's: they
    # follow the unit system. The plot scale factors do not.
    "*CONTROL_EOS_USER_LIBRARY": {
        **_names(REVIEW, "conm", "conl", "cont", "conp"),
        **_names(N, "sclr", "sclt", "scle", "sclp")},
    "*CONTROL_EXPLOSIVE_SHADOW": {"setid": ID},
    "*CONTROL_HOURGLASS": {"ihq": N, "qh": N},
    "*CONTROL_LSDA": {"npexcl": N, **_names(ID, *(f"p{i}" for i in range(1, 9)))},
    "*CONTROL_NONLOCAL": {"mem": N},
    "*CONTROL_OUTPUT": {
        **_names(N, "npopt", "neecho", "nrefup", "iaccop", "ipnint", "ikedit", "iflush",
                 "iprtf", "ierode", "tet10s8", "msgmax", "ipcurv", "ip1dblt", "eocs",
                 "tolev", "newleg", "frfreq", "minfo", "solsig", "msgflg", "cdetol",
                 "igeom", "phschng", "demden", "icrfile", "spc2bnd", "penout", "shlsig",
                 "hisnout", "engout", "insf", "isolsf", "ibsf", "issf", "mlkbag", "kineng",
                 "isfcnt", "ielogkey", "ielogini", "ielogsol"),
        **_names(T, "opifs", "gmdt"),                # output intervals
    },
    "*CONTROL_PORE_AIR": {"air_rho": D, "air_p": STR, "eterm": T, "anamsg": N, "optapa": N,
                          "pa_dr": N},
    "*CONTROL_PORE_FLUID": {
        **_names(N, "atype", "unused_c2", "output", "tmf", "fmin", "fmax", "ftied", "conmax",
                 "therm", "etflag"),
        "wtable": L, "pf_rho": D, "grav": ACC, "pf_bulk": STR,
        "targ": L, "conv": L, "eterm": T,            # heads of water
    },
    "*CONTROL_PZELECTRIC": _names(N, "solver", "msgitr", "maxitr", "abstol", "reltol",
                                  "ndtrfk", "epzmsg"),
    "*CONTROL_REFERENCE_CONFIGURATION": {"maxiter": N, "method": N, "step": N, "tol": L},
    "*CONTROL_REFINE_ALE": {
        **_refine_removal(), "delayrf": T, "delayrm": T,
        "mmsid": ID, "id": ID, "ibox": ID, "mmsrm": _by_sign("mmsrm", ID, L)},
    "*CONTROL_REFINE_ALE2D": {
        **_refine_removal("initrn"), "id": ID, "ibox": ID, "mmsid": ID,
        "mmsrm": _by_sign("mmsrm", ID, L)},
    "*CONTROL_REFINE_SHELL": {**_refine_removal(), "id": ID, "ibox": ID},
    "*CONTROL_REFINE_SOLID": {**_refine_removal(), "id": ID, "ibox": ID},
    # RMIN < 0: |RMIN| is the curve of the minimum edge length.
    "*CONTROL_REMESHING": {
        **_names(N, "vf_loss", "mfrac", "icurv", "segang", "ivt", "iat", "iaat", "iconopt",
                 "mm", "iat1", "iat2", "iat3"),
        "rmin": _by_sign("rmin", L, ID), "rmax": L, "dt_min": T, "cid": ID},
    # The joint stiffness and damping added to all joints: rotary and translational.
    "*CONTROL_RIGID": {
        **_names(N, "lmf", "jntf", "orthmd", "partm", "sparse", "metalf", "plotel",
                 "rbsms", "norbic", "rcvlr2d"),
        "gjadstf": RSTIF, "gjadvsc": RDMP, "tjadstf": STIF, "tjadvsc": DMP},
    "*CONTROL_SEGMENTS_IN_ALE_COUPLING": {
        **_names(N, "rankey", "ncychk", "sym", "ninthk"), "segset": ID, "conthk": L},
    "*CONTROL_SHELL": _names(N, "wrpang", "esort", "irnxx", "istupd", "theory", "bwc",
                             "miter", "proj", "rotascl", "intgrd", "lamsht", "cstyp6",
                             "thshel", "pstupd", "sidt4tu", "cntco", "itsflg", "irquad",
                             "w_mode", "stretch", "icrq", "nfail1", "nfail4", "psnfail",
                             "keepcs", "delfr", "drcpsid", "drcprm", "intperr", "drcmth",
                             "lispsid", "nlocdt", "iswshl"),
    # PSFAIL limits negative-volume erosion to a part set; T10JTOL is a ratio.
    "*CONTROL_SOLID": {
        "psfail": ID,
        **_names(N, "esort", "fmatrx", "niptets", "swlocl", "t10jtol", "icoh", "tet13k",
                 *(f"pm{i}" for i in range(1, 11)), "tet13v", "rinrt", "coheqc")},
    "*CONTROL_SOLUTION": _names(N, "soln", "nlq", "isnan", "lcint", "lcacc", "ncdcf",
                                "nocopy", "crvp"),
    "*CONTROL_SPH": {
        **_names(N, "ncbs", "idim", "nmneigh", "form", "cont", "deriv", "ini", "ishow",
                 "ierod", "icont", "iavis", "isymp", "ithk", "istab", "ql", "unused_c4",
                 "sphsort", "ishift"),
        "boxid": ID, "dt": T, "start": T, "maxv": V},
    "*CONTROL_SPH_INCOMPRESSIBLE": {
        **_names(N, "ibndp", "tavg", "tmax", "rol", "ihtc", "imat", "irmv"), "acmp": REVIEW},
    "*CONTROL_SPOTWELD_BEAM": {
        **_names(ID, "lct", "lcs", "t_ort", "t_ors", "bmsid", "id_off"),
        "prtflg": N, "rpbhx": N},
    "*CONTROL_STAGED_CONSTRUCTION": {
        **_names(N, "stgs", "stge", "fact", "unused_c6", "dordel", "nopdel", "itime",
                 "unused_c2", "idynain"),
        "tstart": T, "accel": ACC},
    "*CONTROL_START": {"begtim": T},
    "*CONTROL_STEADY_STATE_ROLLING": {"imass": N, "lcdmu": ID, "lcdmur": ID, "ivel": N,
                                      "scl_k": N},
    "*CONTROL_SUBCYCLE_MASS_SCALED_PART": {"pid": ID, "ts": T},
    "*CONTROL_SUBCYCLE_MASS_SCALED_PART_SET": {"psid": ID, "ts": T},
    "*CONTROL_TIMESTEP": {
        "dtinit": T, "tssfac": N, "isdo": N, "tslimt": T, "dt2ms": T,
        "lctm": ID, "erode": N, "ms1st": N,
        # card 2: a factor, a curve, a part set, flags and a fraction
        "dt2msf": N, "dt2mslc": ID, "imscl": ID, "unused_c4": N, "unused_c5": N,
        "rmscl": N, "emscl": N, "ihdo": N,
        # card 3: the average rotational mass, a flag, the user time step, a flag
        "rmavg": INER, "igado": N, "dtusr": T, "dtdynv": N,
    },
    # The scale factors say what the named units are in SI: they follow the unit system.
    "*CONTROL_UNITS": _names(REVIEW, "length_scale", "time_scale", "mass_scale"),
})

CURVE_USES.update({
    "*CONTROL_ADAPTIVE": {
        "lcadp": _curve(T, T, "the adaptive interval vs time"),
        "lclvl": _curve(T, N, "the maximum refinement level vs time"),
        "ireflg": _curve(T, L, "the minimum element size vs time",
                         only_when=_written_negative),
    },
    "*CONTROL_REMESHING": {"rmin": _curve(T, L, "the minimum edge length vs time",
                                          only_when=_written_negative)},
    "*CONTROL_SPOTWELD_BEAM": {
        "lct": _curve(L, N, "the tension scale factor vs shell element size"),
        "lcs": _curve(L, N, "the shear scale factor vs shell element size"),
    },
    "*CONTROL_STEADY_STATE_ROLLING": {
        "lcdmu": _curve(T, N, "the friction scale factor vs time"),
        "lcdmur": _curve(T, N, "the friction scale factor vs time (dynamic relaxation)"),
    },
})


# --------------------------------------------------------------------------- #
# Materials
#
# The hard half of the table, and the reason the package exists: a material
# card mixes densities, moduli, stresses, rates, times and pure numbers in one
# row of eight columns, and a converter that scaled them all alike would
# produce a deck that reads fine and runs wrong. Each entry below is one
# material's card layout, in card order.
# --------------------------------------------------------------------------- #

FIELD_DIMENSIONS.update({

    "*MAT_ELASTIC": {
        "ro": D, "e": STR, "pr": N, "da": N, "db": N, "k": STR,
        "vc": N, "cp": STR,                          # the _FLUID option
        # Card 1.1 (E < 0): CNVT is a convergence tolerance on a normalised
        # residual and ITERLM an iteration count. EFUNC beside them is a label,
        # not a number, so it never reaches this table.
        "cnvt": N, "iterlm": N,
    },
    "*MAT_ISOTROPIC_ELASTIC_PLASTIC": {
        "ro": D, "g": STR, "sigy": STR, "etan": STR, "bulk": STR,
    },
    "*MAT_PLASTIC_KINEMATIC": {
        "ro": D, "e": STR, "pr": N, "sigy": STR, "etan": STR, "beta": N,
        "src": RT, "srp": N, "fs": N, "vp": N,       # Cowper-Symonds C and P
    },
    "*MAT_PIECEWISE_LINEAR_PLASTICITY": {
        "ro": D, "e": STR, "pr": N, "sigy": STR, "etan": STR, "fail": N,
        "tdel": T, "c": RT, "p": N, "lcss": ID, "lcsr": ID, "vp": N, "rfiltf": N,
        **_stress_strain_points(),
    },
    "*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY": {
        "ro": D, "e": STR, "pr": N, "sigy": STR, "etan": STR, "fail": N,
        "tdel": T, "c": RT, "p": N, "lcss": ID, "lcsr": ID, "vp": N,
        "epsthin": N, "epsmaj": N, "numint": N,
        **_stress_strain_points(),
        # Card 5 (the _PRESTRAIN / _RATE / _RTCL card): two curve ids, a run of
        # strains, a triaxiality, an integration-point flag and a filter weight,
        # all ratios -- and BETA, which the manual gives as [1/time].
        "lctsrf": ID, "lcemod": ID, "beta": RT,
        **{name: N for name in ("eps0", "triax", "ips", "rfiltf")},
    },
    "*MAT_PLASTICITY_WITH_DAMAGE": {
        "ro": D, "e": STR, "pr": N, "sigy": STR, "etan": STR, "eppf": N,
        "tdel": T, "c": RT, "p": N, "lcss": ID, "lcsr": ID, "eppfr": N,
        "vp": N, "lcdm": ID, "numint": N,
        **_stress_strain_points(),
        # The trailing damage card, whose constants this table does not claim.
        **{name: REVIEW for name in ("alpha", "beta", "gamma", "d0", "b",
                                     "lambda", "ds", "l")},
    },
    "*MAT_DAMAGE_2": {
        "ro": D, "e": STR, "pr": N, "sigy": STR, "etan": STR, "fail": N,
        "tdel": T, "c": RT, "p": N, "lcss": ID, "lcsr": ID,
        "epsd": N, "s": STR, "dc": N,
        **_stress_strain_points(),
    },
    "*MAT_PLASTICITY_COMPRESSION_TENSION": {
        "ro": D, "e": STR, "pr": N, "c": RT, "p": N, "fail": N, "tdel": T,
        "lcidc": ID, "lcidt": ID, "lcsrc": ID, "lcsrt": ID, "srflag": N,
        "lcfail": ID, "ec": STR, "rpct": N,
        "pc": STR, "pt": STR, "pcutc": STR, "pcutt": STR,
        # PCUTF is the flag that activates the cut-offs, not a pressure; SRFILT
        # is the weight of an exponential moving average over the strain rate,
        # between 0 and 1; K is the optional bulk modulus of the viscoelastic
        # part (manual card 4).
        "pcutf": N, "srfilt": N, "k": STR,
        **_prony(6),
    },
    "*MAT_RIGID": {
        "ro": D, "e": STR, "pr": N,
        **{name: N for name in ("n", "couple", "m", "cmo", "con1", "con2",
                                "a1", "a2", "a3", "v1", "v2", "v3")},
        # Where the |CMO| = 2 constraints act: a node id, or a point in space.
        "spcnid": ID, "xspc": L, "yspc": L, "zspc": L,
    },
    "*MAT_NULL": {
        "ro": D, "pc": STR, "mu": VISC, "terod": N, "cerod": N,
        "ym": STR, "pr": N,
    },
    "*MAT_SPOTWELD": {
        "ro": D, "e": STR, "pr": N, "sigy": STR, "eh": STR,
        "dt": T, "tfail": T, "efail": N,
        # Card 2's six columns are named for the resultants but hold what OPT
        # says (cards 2a-2h); see _spotweld_card2.
        **{name: _spotweld_card2(index) for index, name in
           enumerate(("nrr", "nrs", "nrt", "mrr", "mss", "mtt"))},
        "nf": N,
        # The _DAMAGE-FAILURE cards. BETA is the exponent on a damage variable
        # and ASFF, OPT, DMGOPT, TTOPT flags; FMODE and FFCAP are limits on
        # ratios of the (normalised) failure function.
        "rs": _spotweld_rupture, "true_t": L,
        **{name: N for name in ("opt", "asff", "beta", "dmgopt", "dmgopt31",
                                "fmode", "ffcap", "ttopt")},
        # FVAL is a function id, a notch stress, a stress intensity factor, a
        # structural stress or a count -- OPT decides. USRV7..USRV22 go straight
        # to a user subroutine.
        "fval": _spotweld_fval,
        **{f"usrv{i}": REVIEW for i in range(7, 23)},
    },
    "*MAT_VISCOELASTIC": {
        "ro": D, "bulk": STR, "g0": STR, "gi": STR, "beta": RT,
    },
    "*MAT_KELVIN-MAXWELL_VISCOELASTIC": {
        "ro": D, "bulk": STR, "g0": STR, "gi": STR,
        "dc": _kelvin_maxwell_dc,    # decay constant or relaxation time, by FO
        "fo": N,                     # the formulation switch: 0 Maxwell, 1 Kelvin
        "so": N,                     # the strain-output option
    },
    "*MAT_GENERAL_VISCOELASTIC": {
        "ro": D, "bulk": STR, "pcf": STR, "ef": N, "tref": K,
        "a": N, "b": K,                              # the WLF constants
        "lcid": ID, "nt": N, "bstart": RT, "tramp": T,
        "lcidk": ID, "ntk": N, "bstartk": RT, "trampk": T,
        **_prony(18), **_prony(18, "ki", "betaki"),
        **{name: REVIEW for name in ("mref", "alpha", "beta", "gamma", "mst")},
    },
    "*MAT_LOW_DENSITY_FOAM": {
        "ro": D, "e": STR, "lcid": ID, "tc": STR, "hu": N, "beta": RT,
        "damp": N, "shape": N, "fail": N, "bvflag": N, "ed": STR,
        "beta1": RT, "kcon": STR, "ref": N,
    },
    "*MAT_CRUSHABLE_FOAM": {
        "ro": D, "e": STR, "pr": N, "lcid": ID, "tsc": STR, "damp": N,
        "model": N, "prp": N, "rfiltf": N, "bvflag": N, "srcrt": N,
        "escal": N, "k": REVIEW, "kt": REVIEW,
    },
    "*MAT_VISCOUS_FOAM": {
        "ro": D, "e1": STR, "n1": N, "e2": STR, "n2": N, "pr": N,
        "v2": REVIEW,                                # the viscous coefficient
    },
    "*MAT_FU_CHANG_FOAM": {
        "ro": D, "e": STR, "kcon": STR, "tc": STR, "fail": N, "damp": N,
        "tbid": ID, "bvflag": N, "sflag": N, "rflag": N, "tflag": N,
        "pvid": ID, "sraf": N, "ref": N, "hu": N,
        "minr": N, "maxr": N, "shape": N, "betat": RT, "betac": RT,
        "expon": N, "riuld": N, "pdopt": N,
        # The Fu Chang constants proper: a fitted set whose units follow the
        # fit, not the card.
        **{name: REVIEW for name in
           ("d0", "n0", "n1", "n2", "n3", "c0", "c1", "c2", "c3", "c4", "c5",
            "aij", "sij")},
    },
    "*MAT_OGDEN_RUBBER": {
        "ro": D, "pr": N, "n": N, "nv": N, "g": STR, "sigf": STR, "ref": N,
        "sgl": L, "sw": L, "st": L, "lcid1": ID, "lcid2": ID, "data": N,
        "bstart": RT, "tramp": T, "vflag": N,
        **{f"mu{i}": STR for i in range(1, 9)},
        **{f"alpha{i}": N for i in range(1, 9)},
        **_prony(12),
        # The hysteresis card. TBHYS, LCBI and LCPL name a table and two curves,
        # so they are ids like any other reference -- carrying them as REVIEW
        # reported a reference as a unit nobody had established. WBI and WPL are
        # the relative weights of those two tests in the fit ("a value of 1.0
        # means it is of equal importance as the uniaxial test data").
        "tbhys": ID, "lcbi": ID, "lcpl": ID, "wbi": N, "wpl": N,
        # D1 - D3 are compression compliance constants, reciprocal to a stress.
        **{name: REVIEW for name in ("d1", "d2", "d3")},
    },
    "*MAT_SIMPLIFIED_RUBBER": {
        "ro": D, "km": STR, "mu": N, "g": STR, "sigf": STR, "ref": N,
        "prten": N, "sgl": L, "sw": L, "st": L, "lctbid": ID,
        "tension": N, "rtype": N, "avgopt": N, "pr": N,
        # Card 3 (_WITH_FAILURE). The criterion is written over the invariants
        # of the right Cauchy-Green tensor, which are stretches squared, so the
        # parameter K that bounds it and the coefficients GAMA1 / GAMA2 are all
        # dimensionless; EH is the fraction h of K at which damage starts
        # (manual Remark 2).
        "k": N, "gama1": N, "gama2": N, "eh": N,
        # Card 4 (unloading). A curve id and four numbers that are all ratios:
        # HU is between 0 and 1, SHAPE scales the dissipation, STOL is measured
        # against the bulk modulus (Remark 3), and VISCO / HISOUT are flags.
        # Nothing here scales with a unit system.
        "lcunld": ID, "hu": N, "shape": N, "stol": N, "visco": N, "hisout": N,
        # Card 5: up to twelve relaxation pairs, VFLAG on the first card only.
        "vflag": N, **_prony(12),
    },
    "*MAT_FABRIC": {
        "ro": AD,                    # areal density for the fabric forms
        "ea": STR, "eb": STR, "prba": N, "prab": N, "gab": STR,
        "cse": N, "el": STR, "prl": N, "lratio": N, "damp": N,
        "aopt": N, "flc": ID, "fac": ID, "lnrc": N, "form": N,
        "fvopt": N, "tsrfac": N,
        # An effective leakage area, or -- written negative -- the id of a
        # curve giving one. Scaling an id moves it to another curve, so only
        # the area is a quantity (the same shape as the airbag's AREA).
        "ela": _fabric_leakage_area,
        "rgbrth": T, "isrefg": N, "beta": N,
        **{name: N for name in ("a1", "a2", "a3", "x0", "x1",
                                "v1", "v2", "v3")},
        **{name: ID for name in ("lca", "lcb", "lcab", "lcua", "lcub",
                                 "lcuab", "lcaa", "lcbb", "rl")},
        "h": N, "dt": T,
        "ecoat": STR, "scoat": STR, "tcoat": L,
        # The porosity / leakage card and the reference area.
        **{name: REVIEW for name in ("l", "r", "c1", "c2", "c3", "a0ref")},
    },
    "*MAT_MUSCLE": {
        # From the R16 page: SNO is a stretch ratio, SRM the maximum strain
        # rate, PIS the peak isometric stress, SSM a strain, CER a constant of
        # the exponent, and DMP a damping constant in "stress x time units" --
        # it was filed dimensionless before, and so was never converted.
        "ro": D, "sno": N, "srm": RT, "pis": STR, "ssm": N, "cer": N,
        "dmp": STR * T,
        # Card 2 is normalised throughout -- an activation level and four
        # dimensionless factors. Written negative each is a curve id instead,
        # which the converter leaves alone and converts through CURVE_USES.
        **{name: N for name in ("alm", "sfr", "svs", "svr", "ssp")},
    },
    "*MAT_SEATBELT": {
        "mpul": LD, "llcid": ID, "ulcid": ID, "lmin": L, "cse": N,
        "damp": N, "e": STR,
        "a": A, "i": I4, "j": I4, "as": A,
        **{name: REVIEW for name in ("f", "m", "r")},
        # The _2D cards, which describe the *MAT_FABRIC the belt is translated
        # into. P1DOFF is a part-id offset and FORM the fabric's formulation
        # flag; ECOAT and EB are moduli, but each is a *ratio* when written
        # negative (and EB when zero), so neither may be scaled blind.
        "p1doff": N, "form": N, "prba": N, "prab": N,
        "tcoat": L, "scoat": STR, "gab": STR,
        **{name: REVIEW for name in ("ecoat", "eb")},
    },
    "*MAT_CABLE_DISCRETE_BEAM": {
        "ro": D, "e": STR, "lcid": ID, "f0": FRC, "tmaxf0": T, "tramp": T,
        "iread": N, "output": N, "tstart": T, "fracl0": N, "mxeps": N,
        "mxfrc": FRC,
    },
    "*MAT_SPRING_ELASTIC": {"k": _spring_stiffness},
    "*MAT_DAMPER_VISCOUS": {"dc": _damper_constant},
    "*MAT_SPRING_NONLINEAR_ELASTIC": {},              # two curve ids only
    "*MAT_SPRING_GENERAL_NONLINEAR": {
        "beta": N, "tyi": _spring_force, "cyi": _spring_force,
    },
    "*MAT_SPRING_MUSCLE": {
        "l0": L, "vmax": V, "fmax": FRC, "lmax": N, "ksh": N,
        "sv": ID, "a": ID, "tl": ID, "tv": ID, "fpe": ID,
    },
    "*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM": {
        "ro": D,
        **{name: ID for name in
           ("lcidtr", "lcidts", "lcidtt", "lcidrr", "lcidrs", "lcidrt",
            "lcidtdr", "lcidtds", "lcidtdt", "lcidrdr", "lcidrds", "lcidrdt")},
        **{name: FRC for name in ("for", "fos", "fot",
                                  "ffailr", "ffails", "ffailt")},
        **{name: MOM for name in ("mor", "mos", "mot",
                                  "mfailr", "mfails", "mfailt")},
        **{name: L for name in ("ufailr", "ufails", "ufailt")},
        **{name: T for name in ("tfailr", "tfails", "tfailt")},
    },
    "*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM": {
        "ro": D,
        **{name: STIF for name in ("tkr", "tks", "tkt")},
        **{name: RSTIF for name in ("rkr", "rks", "rkt")},
        **{name: DMP for name in ("tdr", "tds", "tdt")},
        **{name: RDMP for name in ("rdr", "rds", "rdt")},
        "ryld": REVIEW,
        **{name: ID for name in ("lcpdr", "lcpds", "lcpdt",
                                 "lcpmr", "lcpms", "lcpmt")},
        **{name: FRC for name in ("for", "fos", "fot",
                                  "ffailr", "ffails", "ffailt")},
        **{name: MOM for name in ("mor", "mos", "mot",
                                  "mfailr", "mfails", "mfailt")},
        **{name: L for name in ("ufailr", "ufails", "ufailt")},
        **{name: T for name in ("tfailr", "tfails", "tfailt")},
    },
    "*MAT_ADD_EROSION": {
        "excl": N,                   # the exclusion sentinel, not a quantity
        "mxpres": STR, "mnpres": STR, "sigp1": STR, "sigvm": STR,
        "sigth": STR, "impulse": STRESS_IMPULSE,
        "mneps": N, "mxeps": N, "effeps": N, "voleps": N, "epssh": N,
        "epsthin": N, "nsff": N, "numfip": N, "ncs": N, "idam": N,
        "failtm": T, "dteflt": T, "dtmin": T,
        "engcrt": NRG, "radcrt": L, "mxtmp": K, "volfrac": N,
        "ffunc": ID, "diagr": N, "edger": N,
        **{name: ID for name in ("lcregd", "lcfld", "lceps12", "lceps13",
                                 "lcepsmx")},
        # The damage model of R10 and before (IDAM != 0), as on
        # *MAT_ADD_DAMAGE_GISSMO: strains, exponents, factors -- and a size.
        "dmgtyp": N, "ecrit": N, "dmgexp": N, "dcrit": N, "fadexp": N,
        "sizflg": N, "refsz": L, "nahsv": N, "shrf": N, "biaxf": N,
        "lcsdg": ID, "lcsrs": ID,
        # DIEM pairs (IDAM < 0): P1 a curve; P2 a factor or a flag, P3 a flag;
        # Q1 a plastic displacement (DETYP = 0) or a fracture energy (1).
        **{name: value for k in range(1, 11) for name, value in (
            (f"dityp_{k}", N), (f"p1_{k}", ID), (f"p2_{k}", N), (f"p3_{k}", N),
            (f"detyp_{k}", N), (f"dctyp_{k}", N), (f"q1_{k}", _diem_q1(k)),
            (f"q2_{k}", N))},
    },
    "*MAT_ADD_DAMAGE_GISSMO": {
        "dtyp": N, "refsz": L, "numfip": N, "volfrac": N, "tetsf": N,
        "ecrit": N, "dmgexp": N, "dcrit": N, "fadexp": N, "instf": N,
        "shrf": N, "biaxf": N, "midfail": N, "hisvn": N, "soft": N,
        "lp2bi": N, "rgtr1": N, "rgtr2": N,
        **{name: ID for name in ("lcsdg", "lcregd", "lcsoft", "lcsrs",
                                 "lcdlim")},
    },
})


# -- implicit group (control_implicit): implicit, thermal, explicit thermal ------
def _id_if_negative(field, dim):
    """A field of ``*CONTROL_`` that is ``dim``, or when negative the id of a curve
    giving it (the manual's ``LT.0: Curve ID = (-FIELD)``): an id never scales."""
    def resolve(deck, keyword):
        value = deck.resolve(keyword.values.get(field))
        return ID if isinstance(value, (int, float)) and value < 0 else dim
    return resolve


def _length_if_negative(field):
    """``*CONTROL_IMPLICIT_SOLUTION`` NLNORM: a norm code, or when negative the
    characteristic length ``|NLNORM|`` that weighs the rotations."""
    def resolve(deck, keyword):
        value = deck.resolve(keyword.values.get(field))
        return L if isinstance(value, (int, float)) and value < 0 else N
    return resolve


def _unused(*columns):
    """The blank columns a card layout names ``unused_c<n>``."""
    return {f"unused_c{i}": N for i in columns}

FIELD_DIMENSIONS.update({
    # Explicit (finite volume) thermal: one row per set. A value that is a curve
    # id when its TYP field is 1 (DTOUT, CP, Kij) is in the unit of the quantity
    # otherwise, so the row decides -- to be reviewed.
    "*CONTROL_EXPLICIT_THERMAL_ALE_COUPLING": {"partset": ID, "mmgset": ID},
    "*CONTROL_EXPLICIT_THERMAL_BOUNDARY": {"segset": ID, "lcid": ID},
    "*CONTROL_EXPLICIT_THERMAL_CONTACT": {"partset": ID, "ncycle": N},
    "*CONTROL_EXPLICIT_THERMAL_INITIAL": {"id": ID, "idtyp": N, "tempini": K},
    "*CONTROL_EXPLICIT_THERMAL_OUTPUT": {"dtout": REVIEW, "dtoutyp": N, "setid": ID,
                                         "setyp": N},
    "*CONTROL_EXPLICIT_THERMAL_PROPERTIES": {
        "partset": ID, "cp": REVIEW, "cptyp": N, "vecid1": ID, "vecid2": ID, "local": N,
        **{f"k{ij}": REVIEW for ij in ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")},
        **{f"k{ij}typ": N for ij in ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")}},
    "*CONTROL_EXPLICIT_THERMAL_SOLVER": {"partset": ID, "dtfac": N},
    # CENTER, FMIN ... are frequencies (Hertz); "per time" scales as a rate.
    "*CONTROL_FREQUENCY_DOMAIN": {"refgeo": N, "mpn": M, "mcf": N},
    "*CONTROL_IMPLICIT_AUTO": {
        "iauto": N, "iteopt": N, "itewin": N, "dtmin": T,
        "dtmax": _id_if_negative("dtmax", T), "dtexp": _id_if_negative("dtexp", T),
        "kfail": N, "kcycle": N,
        # Mid-step tolerances: relative norms (HCMIN .. HMMAX), then absolute
        # nodal and rigid body norms of displacement (translation) and rotation.
        "hcmin": N, "hcmax": N, "hmmin": N, "hmmax": N, "hntmax": REVIEW,
        "hnrmax": REVIEW, "hrtmax": REVIEW, "hrrmax": REVIEW},
    "*CONTROL_IMPLICIT_BUCKLE": {"nmode": N, "bckmth": N},
    "*CONTROL_IMPLICIT_CONSISTENT_MASS": {"iflag": N},
    "*CONTROL_IMPLICIT_DYNAMICS": {
        "imass": N, "gamma": N, "beta": N, "tdybir": T, "tdydth": T, "tdybur": T,
        "irate": N, "alpha": N, "psid": ID, "angle": N},          # ANGLE in degrees
    # CENTER, LFTEND, RHTEND, SHFSCL are Hertz (the eigenvalue spectrum for buckling).
    "*CONTROL_IMPLICIT_EIGENVALUE": {
        "neig": N, "center": RT, "lflag": N, "lftend": RT, "rflag": N, "rhtend": RT,
        "eigmth": N, "shfscl": RT,
        "isolid": N, "ibeam": N, "ishell": N, "itshell": N, "mstres": N, "evdump": N,
        "mstrscl": N,
        # Cards 3a - 3e: counts, block sizes, node sets and a vector id; RPARM1 is
        # a factor, a tolerance or (Fast Lanczos) an eigenvalue -- by EIGMTH.
        "iparm1": N, "iparm2": N, "iparm3": ID, "iparm4": N, "iparm5": N, "iparm6": ID,
        "rparm1": REVIEW, "rparm2": N, "rparm4": N, "rotscl": N, "eigmscl": N,
        **_unused(1, 2, 4, 5, 6, 7)},
    "*CONTROL_IMPLICIT_FORMING": {
        "ioption": N, "nsmin": N, "nsmax": N, "birth": T, "death": T, "penchk": N, "dt0": T},
    "*CONTROL_IMPLICIT_GENERAL": {
        "imflag": N, "dt0": T, "imform": N, "nsbs": N, "igs": N, "cnstn": N, "form": N,
        "zero_v": N},
    # THRESH: the frequency below which a mode is a rigid body mode (Hertz).
    "*CONTROL_IMPLICIT_INERTIA_RELIEF": {
        "irflag": N, "thresh": RT, "ircnt": N, "mxmodes": N,
        **{f"mode{i}": N for i in range(1, 9)}},
    "*CONTROL_IMPLICIT_JOINTS": {"ispher": N, "irevol": N, "icylin": N},
    "*CONTROL_IMPLICIT_MODAL_DYNAMIC": {
        "mdflag": N, "zeta": N, "md_strs": N, "dtout": T, "integ": N, "nsid": ID},
    "*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING": {
        **{f"zeta{i}": N for i in range(1, 5)}, **{f"mid{i}": N for i in range(1, 5)},
        **{f"freq{i}": RT for i in range(1, 5)}},
    "*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE": {
        **{f"mid{i}": N for i in range(1, 9)},
        **{f"m{i}{end}": N for i in range(1, 5) for end in ("beg", "end")}},
    "*CONTROL_IMPLICIT_MODES": {
        "nsidc": ID, "nsida": ID, "neig": N, "ibase": N, "iresvec": N, "istress": N,
        "id3mode": N, "unitsc": N, "unused_c5": N, "bufsiz": N},
    "*CONTROL_IMPLICIT_ORDERING": {"order": N, "nmetis": N, "reuse": N},
    "*CONTROL_IMPLICIT_RESIDUAL_VECTOR": {"iresvec": N, "neig": N, "iformat": N},
    # OMEGA / OMEGADR: radians per time unit, or a curve id when negative.
    "*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS": {
        "sid": ID, "stype": N, "omega": _id_if_negative("omega", RT), "vid": ID, "nomeg": N,
        "iref": N, "omegadr": _id_if_negative("omegadr", RT), "istfns": N,
        **{f"omeg{i}": RT for i in range(1, 9)}},
    "*CONTROL_IMPLICIT_SOLUTION": {
        "nsolvr": N, "ilimit": N, "maxref": N, "dctol": N, "ectol": N, "rctol": N,
        "lstol": N, "abstol": REVIEW,
        "dnorm": N, "diverg": N, "istif": N, "nlprint": N,
        "nlnorm": _length_if_negative("nlnorm"), "d3itctl": N, "cpchk": N,
        # Card 2.1: three ratios, then absolute residuals of nodal force, nodal
        # moment, rigid body force and rigid body moment.
        "dmtol": N, "emtol": N, "rmtol": N, "nttol": FRC, "nrtol": MOM, "rttol": FRC,
        "rrtol": MOM,
        "arcctl": ID, "arcdir": N, "arclen": N, "arcmth": N, "arcdmp": N, "arcpsi": N,
        "arcalf": N, "arctim": T,
        "lsmtd": N, "lsdir": N, "irad": N, "srad": L, "awgt": N, "sred": N, "kssize": N,
        **_unused(4)},
    "*CONTROL_IMPLICIT_SOLVER": {
        "lsolvr": N, "lprint": N, "negev": N, "order": N, "drcm": N, "drcprm": N,
        "autospc": N, "autotol": N,
        "lcpack": N, "mtxdmp": N, "iparm1": N, "rparm1": N, "rparm2": N, "rparm4": N,
        "rparm5": N,
        "emxdmp": N, "rdcmem": N, "absmem": N, "isingle": N, "iblropt": N, "ispd": N,
        "memlvl": N, **_unused(6)},
    "*CONTROL_IMPLICIT_SSD_DIRECT": {
        "issflg": N, "fmin": RT, "fmax": RT, "nfreq": N, "loss": N, "fspace": N,
        "fractn": N},
    "*CONTROL_IMPLICIT_STABILIZATION": {"ias": N, "scale": N, "tstart": T, "tend": T},
    "*CONTROL_IMPLICIT_STATIC_CONDENSATION": {"sc_flag": N, "sc_nsid": ID, "sc_psid": ID},
    "*CONTROL_IMPLICIT_TERMINATION": {
        "deltau": N, "delta1": N, "ketol": NRG, "ietol": NRG, "tetol": NRG, "nstep": N,
        "abstol": L},
    "*CONTROL_THERMAL_EIGENVALUE": {"neig": N},
    # The same K .. ALGO of a thermal contact (see *CONTACT_..._THERMAL), and LMIN
    # is a curve id when negative.
    "*CONTROL_THERMAL_FORMING": {
        "its": T, "ptype": N, "tsf": N, "thshel": N, "ithoff": N, "solver": N, "fwork": N,
        "k": NRG / (T * L * K), "frad": NRG / (T * A * K ** 4), "h0": NRG / (T * A * K),
        "lmin": _id_if_negative("lmin", L), "lmax": L, "ftosa": N, "bc_flg": N, "algo": N,
        "lcfst": ID, "lcfdt": ID, "formula": N, "a": ID, "b": ID, "c": ID, "d": ID, "lch": ID},
    # TOL: a tolerance on the temperature, and a temperature is the same number in
    # every unit system of this package.
    "*CONTROL_THERMAL_NONLINEAR": {
        "refmax": N, "tol": K, "dcp": N, "lumpbc": N, "thlstl": N, "nlthpr": N,
        "phchpn": N},
    # SBC (the Stefan-Boltzmann constant, negative: smooth the view factors) is an
    # energy per time, area and temperature to the fourth, as FRAD of a contact.
    # ABSTOL is a 2-norm of a thermal residual: to be reviewed.
    "*CONTROL_THERMAL_SOLVER": {
        "atype": N, "ptype": N, "solver": N, "gpt": N, "eqheat": N, "fwork": N,
        "sbc": NRG / (T * A * K ** 4),
        "msglvl": N, "maxitr": N, "abstol": REVIEW, "reltol": N, "omega": N, "tsf": N,
        "ninner": N, "nouter": N,
        "mxdmp": N, "dtvf": T, "varden": N, "ncycl": N, **_unused(4, 6, 7)},
    "*CONTROL_THERMAL_TIMESTEP": {
        "ts": N, "tip": N, "its": T, "tmin": _id_if_negative("tmin", T),
        "tmax": _id_if_negative("tmax", T), "dtemp": _id_if_negative("dtemp", K),
        "tscp": N, "lcts": ID},
})

# The curves of the implicit group: a field that is a curve id when negative says
# what the curve holds (all are functions of time unless said otherwise).
CURVE_USES.update({
    "*CONTROL_EXPLICIT_THERMAL_BOUNDARY": {"lcid": _curve(T, K, "temperature vs time")},
    "*CONTROL_IMPLICIT_AUTO": {
        "iauto": _curve(T, T, "time step size vs time",
                      only_when=_written_negative),
        "dtmax": _curve(T, T, "maximum time step size vs time",
                      only_when=_written_negative),
        "dtexp": _curve(T, T, "explicit interval vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_BUCKLE": {"nmode": _curve(T, N, "number of buckling modes vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_DYNAMICS": {"imass": _curve(T, N, "dynamic effects (0 to 1) vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_EIGENVALUE": {"neig": _curve(T, N, "number of eigenvalues vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_GENERAL": {"imflag": _curve(T, N, "analysis type vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS": {
        "omega": _curve(T, RT, "rotating speed vs time",
                      only_when=_written_negative),
        "omegadr": _curve(T, RT, "rotating speed in dynamic relaxation vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_SOLUTION": {
        "ilimit": _curve(T, N, "reformation limit vs time",
                      only_when=_written_negative),
        "dctol": _curve(T, N, "displacement tolerance vs time",
                      only_when=_written_negative),
        "ectol": _curve(T, N, "energy tolerance vs time",
                      only_when=_written_negative),
        "rctol": _curve(T, N, "residual tolerance vs time",
                      only_when=_written_negative),
        "istif": _curve(T, N, "steps between reformations vs time",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_SSD_DIRECT": {
        "fspace": _curve(N, RT, "active frequency vs frequency number",
                      only_when=_written_negative)},
    "*CONTROL_IMPLICIT_STABILIZATION": {"scale": _curve(T, N, "stabilization scale vs time",
                      only_when=_written_negative)},
    "*CONTROL_THERMAL_FORMING": {
        "lcfst": _curve(K, N, "static friction scale vs temperature"),
        "lcfdt": _curve(K, N, "dynamic friction scale vs temperature"),
        "lmin": _curve(T, L, "minimum gap vs time",
                      only_when=_written_negative),
        "lch": _curve(_contact_lch_abscissa, NRG / (T * A * K),
                      "heat transfer coefficient vs time (vs temperature if negative)")},
    "*CONTROL_THERMAL_SOLVER": {
        "eqheat": _curve(T, N, "mechanical equivalent of heat vs time",
                      only_when=_written_negative),
        "tsf": _curve(T, N, "thermal speedup factor vs time",
                      only_when=_written_negative)},
    "*CONTROL_THERMAL_TIMESTEP": {
        "tmin": _curve(T, T, "minimum thermal time step vs time",
                      only_when=_written_negative),
        "tmax": _curve(T, T, "maximum thermal time step vs time",
                      only_when=_written_negative),
        "dtemp": _curve(T, K, "maximum temperature change vs time",
                      only_when=_written_negative),
        "lcts": _curve(T, T, "thermal time step vs time")},
})


# --------------------------------------------------------------------------- #
# Lookups
# --------------------------------------------------------------------------- #

@cache
def keyword_fields(cls) -> dict[str, Field]:
    """Every field a keyword class declares, by name.

    Cached per class: it walks the class's whole namespace, and a deck asks it
    once per keyword *object* -- which on a full HBM is hundreds of thousands
    of times for a few dozen distinct classes.

    Walks whatever the class holds -- ``CARDS``, a material's layout rules,
    the columnar ``FIELDS``, the option and variant cards -- because the
    parser's classes state their layout in several shapes and the catalog has
    to be checked against all of them.
    """
    from ...DynaParser.keywords.mat import MaterialKeyword

    out: dict[str, Field] = {}

    def add(card: Card) -> None:
        for fld in card.fields:
            out.setdefault(fld.name, fld)

    for attr in dir(cls):
        if not attr.isupper():
            continue
        try:
            value = getattr(cls, attr)
        except Exception:                     # pragma: no cover - odd class
            continue
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, Card):
                add(item)
            elif isinstance(item, Field):
                out.setdefault(item.name, item)
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
            elif isinstance(item, dict):
                stack.extend(item.values())
    if isinstance(cls, type) and issubclass(cls, MaterialKeyword):
        for rule in cls._rules():
            for card in getattr(rule, "cards", []):
                add(card)
    return out


# The composite part is a part: *PART's option fields (its _CONTACT card) as well.
FIELD_DIMENSIONS["*PART_COMPOSITE"] = {**FIELD_DIMENSIONS["*PART"],
                                       **FIELD_DIMENSIONS["*PART_COMPOSITE"]}


@cache
def dimensional_fields(cls) -> dict[str, Field]:
    """The fields of *cls* that hold a number rather than an id or a label.

    Integer columns are left out: an id, a flag and a formulation number are
    counts of nothing and never scale. ``number`` columns are in, because a
    field that may be written either way (``*CONTROL_TERMINATION`` ENDTIM) is
    a quantity that happened to be typed without a decimal point. So are the
    underscore-named gap columns, which are a card's unused space and carry
    no value at all (the parser's own convention -- see ``mat._f``).
    """
    return {name: fld for name, fld in keyword_fields(cls).items()
            if fld.ftype in (float, number) and not fld.reserved
            and not name.startswith("_")}


def dimension_of(keyword, field: str, deck=None):
    """The dimension of one field of one keyword instance.

    Returns a :class:`Dimension`, :data:`REVIEW`, or None when the keyword or
    the field is not in the catalog (an unclassified field, which the report
    lists rather than converting).
    """
    table = FIELD_DIMENSIONS.get(type(keyword).keyword)
    if table is None:
        return None
    entry = table.get(field)
    if callable(entry):
        return entry(deck, keyword) if deck is not None else None
    return entry


def curve_use_of(keyword, field: str) -> CurveUse | None:
    """The :class:`CurveUse` of one curve-referencing field, if it is known."""
    return CURVE_USES.get(type(keyword).keyword, {}).get(field)
