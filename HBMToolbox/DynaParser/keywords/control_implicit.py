"""*CONTROL_* keywords (implicit group): see control.py for the base class.

The implicit analysis keywords, the thermal solver keywords and the explicit
(finite volume) thermal keywords, plus ``*CONTROL_FREQUENCY_DOMAIN``. The cards
stay stored as read (``cards``); ``CARDS`` names the fields of the cards whose
place is fixed, ``active_cards`` those of a card that is there only under a
condition on another field (``*CONTROL_IMPLICIT_SOLUTION``'s strict-tolerance
card by DNORM, ``*CONTROL_IMPLICIT_EIGENVALUE``'s method card by EIGMTH,
``*CONTROL_THERMAL_SOLVER``'s card 2 by SOLVER ...). Every card of the manual
has names.

Left out: ``*CONTROL_IMPLICIT`` and ``*CONTROL_EXPLICIT_THERMAL`` -- their manual
sections only introduce the family and list its members.
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field, number
from ..core.registry import register
from .control import _cf, _ControlKeyword, _text_card
from .control_protocol import _plain


class _ImplicitKeyword(_ControlKeyword):
    """A control keyword of this group.

    ``OPTIONS`` are the option suffixes of its name (``_DYN``, ``_BINARY`` ...);
    the cards a file name or a condition adds are declared as the protocol of
    :class:`~.control_protocol._ControlKeyword` has it.
    """


def _text(name: str, width: int = 10) -> Field:
    return Field(name, str, width)


def _flag(values, name: str):
    """The integer in field ``name`` of ``values`` (0 when blank or not a number)."""
    code = _plain(values.get(name))
    return code if isinstance(code, int) else 0


# -- explicit (finite volume) thermal --------------------------------------------
@register
class ControlExplicitThermalAleCoupling(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_ALE_COUPLING`` (PARTSET, MMGSET)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_ALE_COUPLING"
    compare_singleton = False
    ROW_CARDS = (_cf("partset", "mmgset"),)


@register
class ControlExplicitThermalBoundary(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_BOUNDARY`` (SEGSET, LCID)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_BOUNDARY"
    compare_singleton = False
    ROW_CARDS = (_cf("segset", "lcid"),)


@register
class ControlExplicitThermalContact(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_CONTACT`` (PARTSET, NCYCLE)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_CONTACT"
    compare_singleton = False
    ROW_CARDS = (_cf("partset", "ncycle"),)


@register
class ControlExplicitThermalInitial(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_INITIAL`` (ID, IDTYP, TEMPINI)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_INITIAL"
    compare_singleton = False
    ROW_CARDS = (_cf("id", "idtyp", "tempini"),)


@register
class ControlExplicitThermalOutput(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_OUTPUT`` (DTOUT, DTOUTYP, SETID, SETYP)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_OUTPUT"
    compare_singleton = False
    ROW_CARDS = (_cf("dtout", "dtoutyp", "setid", "setyp"),)


@register
class ControlExplicitThermalProperties(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_PROPERTIES`` (four cards: heat capacity and
    the conductivity matrix rows)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_PROPERTIES"
    compare_singleton = False
    ROW_CARDS = (_cf("partset", "cp", "cptyp", "vecid1", "vecid2", "local"),
             _cf("kxx", "kxy", "kxz", "kxxtyp", "kxytyp", "kxztyp"),
             _cf("kyx", "kyy", "kyz", "kyxtyp", "kyytyp", "kyztyp"),
             _cf("kzx", "kzy", "kzz", "kzxtyp", "kzytyp", "kzztyp"),)


@register
class ControlExplicitThermalSolver(_ImplicitKeyword):
    """``*CONTROL_EXPLICIT_THERMAL_SOLVER`` (PARTSET, DTFAC)."""

    keyword = "*CONTROL_EXPLICIT_THERMAL_SOLVER"
    compare_singleton = False
    ROW_CARDS = (_cf("partset", "dtfac"),)


# -- frequency domain ------------------------------------------------------------
@register
class ControlFrequencyDomain(_ImplicitKeyword):
    """``*CONTROL_FREQUENCY_DOMAIN`` (REFGEO, MPN, MCF)."""

    keyword = "*CONTROL_FREQUENCY_DOMAIN"
    CARDS = [_cf("refgeo", "mpn", "mcf")]


# -- implicit --------------------------------------------------------------------
_PHASE = ("_DYN", "_SPR")


@register
class ControlImplicitAuto(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_AUTO[_DYN|_SPR]`` (card 2, the mid-step residual
    tolerances, is read for IAUTO = 3 only)."""

    keyword = "*CONTROL_IMPLICIT_AUTO"
    OPTIONS = _PHASE
    CARDS = [_cf("iauto", "iteopt", "itewin", "dtmin", "dtmax", "dtexp", "kfail", "kcycle")]
    MID_STEP = _cf("hcmin", "hcmax", "hmmin", "hmmax", "hntmax", "hnrmax", "hrtmax", "hrrmax")
    CONTROLLING = ("iauto",)

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        return [*cls.CARDS, *([cls.MID_STEP] if _flag(values, "iauto") == 3 else [])]


@register
class ControlImplicitBuckle(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_BUCKLE`` (NMODE, BCKMTH)."""

    keyword = "*CONTROL_IMPLICIT_BUCKLE"
    CARDS = [_cf("nmode", "bckmth")]


@register
class ControlImplicitConsistentMass(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_CONSISTENT_MASS`` (IFLAG)."""

    keyword = "*CONTROL_IMPLICIT_CONSISTENT_MASS"
    CARDS = [_cf("iflag")]


@register
class ControlImplicitDynamics(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_DYNAMICS[_DYN|_SPR]``.

    Card 1 is the integration; ALPHA <= -1 adds ``|ALPHA|`` rotational cards (PSID,
    ANGLE) after it, of which the first is named.
    """

    keyword = "*CONTROL_IMPLICIT_DYNAMICS"
    OPTIONS = _PHASE
    CARDS = [_cf("imass", "gamma", "beta", "tdybir", "tdydth", "tdybur", "irate", "alpha")]
    ROW_CARDS = (_cf("psid", "angle"),)

    @classmethod
    def row_count(cls, values, name: str = "") -> int:
        alpha = _flag(values, "alpha")
        return -alpha if alpha <= -1 else 0


@register
class ControlImplicitEigenvalue(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_EIGENVALUE``.

    Card 1 and card 2, then the card of the method EIGMTH picks (a blank EIGMTH
    is 2): 3a for 2, 3, 5, 6 (``LANCZOS``), 3b for 101 (``MCMS``), 3c for 102
    (``LOBPCG``), 3d for 103 (``FAST_LANCZOS``), 3e for 111 (``SECTORAL``); the
    last card is card 4 (ROTSCL, EIGMSCL).
    """

    keyword = "*CONTROL_IMPLICIT_EIGENVALUE"
    MODEL_WIDE = True            # a setting of the run, its set / node ids aside
    CARDS = [_cf("neig", "center", "lflag", "lftend", "rflag", "rhtend", "eigmth", "shfscl"),
             _cf("isolid", "ibeam", "ishell", "itshell", "mstres", "evdump", "mstrscl")]
    LANCZOS = _cf("unused_c1", "unused_c2", "iparm3", "unused_c4", "unused_c5", "unused_c6",
                  "unused_c7", "rparm4")
    MCMS = _cf("iparm1", "iparm2", "iparm3", "iparm4", "rparm1", "unused_c6", "unused_c7",
               "rparm4")
    LOBPCG = _cf("iparm1", "iparm2", "iparm3", "unused_c4", "rparm1", "rparm2", "unused_c7",
                 "rparm4")
    FAST_LANCZOS = _cf("iparm1", "iparm2", "iparm3", "unused_c4", "rparm1", "rparm2",
                       "unused_c7", "rparm4")
    SECTORAL = _cf("iparm1", "iparm2", "iparm3", "iparm4", "iparm5", "iparm6")
    SCALES = _cf("rotscl", "eigmscl")
    CONTROLLING = ("eigmth",)

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        method = _flag(values, "eigmth") or 2
        if method in (2, 3, 5, 6):
            method_card = [cls.LANCZOS]
        else:
            card = {101: cls.MCMS, 102: cls.LOBPCG, 103: cls.FAST_LANCZOS,
                    111: cls.SECTORAL}.get(method)
            method_card = [] if card is None else [card]
        return [*cls.CARDS, *method_card, cls.SCALES]


@register
class ControlImplicitForming(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_FORMING[_DYN|_SPR]``."""

    keyword = "*CONTROL_IMPLICIT_FORMING"
    OPTIONS = _PHASE
    CARDS = [_cf("ioption", "nsmin", "nsmax", "birth", "death", "penchk", "dt0")]


@register
class ControlImplicitGeneral(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_GENERAL[_DYN|_SPR]``."""

    keyword = "*CONTROL_IMPLICIT_GENERAL"
    MODEL_WIDE = True            # a setting of the run, its set / node ids aside
    OPTIONS = _PHASE
    CARDS = [_cf("imflag", "dt0", "imform", "nsbs", "igs", "cnstn", "form", "zero_v")]


@register
class ControlImplicitInertiaRelief(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_INERTIA_RELIEF``: card 1, then mode cards (MODE1..MODE8)
    to the next keyword."""

    keyword = "*CONTROL_IMPLICIT_INERTIA_RELIEF"
    CARDS = [_cf("irflag", "thresh", "ircnt", "mxmodes")]
    ROW_CARDS = (_cf("mode1", "mode2", "mode3", "mode4", "mode5", "mode6", "mode7", "mode8"),)


@register
class ControlImplicitJoints(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_JOINTS`` (ISPHER, IREVOL, ICYLIN)."""

    keyword = "*CONTROL_IMPLICIT_JOINTS"
    CARDS = [_cf("ispher", "irevol", "icylin")]


@register
class ControlImplicitModalDynamic(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_MODAL_DYNAMIC``.

    Card 1, then up to three file name cards by ``MDFLAG``: the eigenmodes
    (``FILENAME``, optional for 1, required even if blank for more), the
    constraint modes (``FILENAME2``, MDFLAG = 2 or 4) and the residual vectors
    (``FILENAME3``, MDFLAG = 3 or 4).
    """

    keyword = "*CONTROL_IMPLICIT_MODAL_DYNAMIC"
    CARDS = [_cf("mdflag", "zeta", "md_strs", "dtout", "integ", "nsid")]
    CONTROLLING = ("mdflag",)

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        flag = _flag(values, "mdflag")
        cards = list(cls.CARDS)
        if flag >= 1:
            cards.append(_text_card("filename"))
        if flag in (2, 4):
            cards.append(_text_card("filename2"))
        if flag in (3, 4):
            cards.append(_text_card("filename3"))
        return cards

    @classmethod
    def required_cards(cls, values, name: str = "") -> int:
        flag = _flag(values, "mdflag")
        return len(cls.active_cards(values, name)) if flag > 1 else 1


@register
class ControlImplicitModalDynamicDamping(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING[_SPECIFIC|_FREQUENCY_RANGE]``.

    One ZETA1 without option; with an option a list of cards (the repeated
    sets), four (mode or frequency, damping) pairs each, to the next keyword.
    """

    keyword = "*CONTROL_IMPLICIT_MODAL_DYNAMIC_DAMPING"
    OPTIONS = ("_SPECIFIC", "_FREQUENCY_RANGE")
    compare_singleton = True
    CARDS = [_cf("zeta1")]
    SPECIFIC = _cf("mid1", "zeta1", "mid2", "zeta2", "mid3", "zeta3", "mid4", "zeta4")
    RANGE = _cf("freq1", "zeta1", "freq2", "zeta2", "freq3", "zeta3", "freq4", "zeta4")

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        from .control_protocol import has_option

        if has_option(name, "_SPECIFIC") or has_option(name, "_FREQUENCY_RANGE"):
            return []
        return list(cls.CARDS)

    @classmethod
    def row_cards(cls, first, name: str = "") -> tuple:
        from .control_protocol import has_option

        if has_option(name, "_SPECIFIC"):
            return (cls.SPECIFIC,)
        if has_option(name, "_FREQUENCY_RANGE"):
            return (cls.RANGE,)
        return ()


@register
class ControlImplicitModalDynamicMode(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE_LIST`` (MID1..MID8) or ``_GENERATE``
    (M1BEG, M1END .. M4BEG, M4END): a list of cards (the repeated sets) to the
    next keyword."""

    keyword = "*CONTROL_IMPLICIT_MODAL_DYNAMIC_MODE"
    OPTIONS = ("_LIST", "_GENERATE")
    compare_singleton = False
    LIST = _cf("mid1", "mid2", "mid3", "mid4", "mid5", "mid6", "mid7", "mid8")
    GENERATE = _cf("m1beg", "m1end", "m2beg", "m2end", "m3beg", "m3end", "m4beg", "m4end")

    @classmethod
    def row_cards(cls, first, name: str = "") -> tuple:
        from .control_protocol import has_option

        return (cls.GENERATE,) if has_option(name, "_GENERATE") else (cls.LIST,)


@register
class ControlImplicitModes(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_MODES[_BINARY]``.

    Card 1, card 1.1 (the super element file name, there when one of
    SE_MASS .. SE_INERT is not blank, kept as the text it was written as) and
    card 2 (IRESVEC, ISTRESS, ID3MODE, UNITSC, BUFSIZ).
    """

    keyword = "*CONTROL_IMPLICIT_MODES"
    OPTIONS = ("_BINARY",)
    CARDS = [Card(Field("nsidc", number, 10), Field("nsida", number, 10),
                  Field("neig", number, 10), Field("ibase", number, 10),
                  _text("se_mass"), _text("se_damp"), _text("se_stiff"), _text("se_inert"))]
    RESIDUAL = _cf("iresvec", "istress", "id3mode", "unitsc", "unused_c5", "bufsiz")
    CONTROLLING = ("se_mass", "se_damp", "se_stiff", "se_inert")

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        named = any(values.get(f) is not None for f in cls.CONTROLLING)
        return [*cls.CARDS, *([_text_card("se_filename")] if named else []), cls.RESIDUAL]


@register
class ControlImplicitOrdering(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_ORDERING`` (ORDER, NMETIS, REUSE)."""

    keyword = "*CONTROL_IMPLICIT_ORDERING"
    CARDS = [_cf("order", "nmetis", "reuse")]


@register
class ControlImplicitResidualVector(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_RESIDUAL_VECTOR`` (IRESVEC, NEIG, IFORMAT), then the
    eigenmode file name card (when IFORMAT is not 0 with NEIG > 0, or IRESVEC is
    not 0 with NEIG = 0), kept as the text it was written as."""

    keyword = "*CONTROL_IMPLICIT_RESIDUAL_VECTOR"
    CARDS = [_cf("iresvec", "neig", "iformat")]
    CONTROLLING = ("iresvec", "neig", "iformat")

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        neig = _flag(values, "neig")
        wanted = _flag(values, "iformat") if neig > 0 else _flag(values, "iresvec")
        return [*cls.CARDS, *([_text_card("rv_filename")] if wanted else [])]


@register
class ControlImplicitRotationalDynamics(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS`` (one per rotating set).

    Card 1, then NOMEG rotating speeds (OMEG1..OMEG8 per card) to the next
    keyword; the first speed card is named.
    """

    keyword = "*CONTROL_IMPLICIT_ROTATIONAL_DYNAMICS"
    CARDS = [_cf("sid", "stype", "omega", "vid", "nomeg", "iref", "omegadr", "istfns")]
    ROW_CARDS = (_cf("omeg1", "omeg2", "omeg3", "omeg4", "omeg5", "omeg6", "omeg7", "omeg8"),)
    compare_singleton = False


@register
class ControlImplicitSolution(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_SOLUTION[_DYN|_SPR]``.

    Cards 1 and 2, card 2.1 (strict tolerances, there for DNORM < 0), card 3
    (arc length) and card 4 (line search).
    """

    keyword = "*CONTROL_IMPLICIT_SOLUTION"
    MODEL_WIDE = True            # a setting of the run, its set / node ids aside
    OPTIONS = _PHASE
    CARDS = [_cf("nsolvr", "ilimit", "maxref", "dctol", "ectol", "rctol", "lstol", "abstol"),
             _cf("dnorm", "diverg", "istif", "nlprint", "nlnorm", "d3itctl", "cpchk")]
    STRICT = _cf("dmtol", "emtol", "rmtol", "unused_c4", "nttol", "nrtol", "rttol", "rrtol")
    ARC_LENGTH = _cf("arcctl", "arcdir", "arclen", "arcmth", "arcdmp", "arcpsi", "arcalf",
                     "arctim")
    LINE_SEARCH = _cf("lsmtd", "lsdir", "irad", "srad", "awgt", "sred", "kssize")
    CONTROLLING = ("dnorm",)

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        strict = [cls.STRICT] if _flag(values, "dnorm") < 0 else []
        return [*cls.CARDS, *strict, cls.ARC_LENGTH, cls.LINE_SEARCH]


@register
class ControlImplicitSolver(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_SOLVER[_DYN|_SPR]`` (three cards, 2 and 3 optional)."""

    keyword = "*CONTROL_IMPLICIT_SOLVER"
    OPTIONS = _PHASE
    CARDS = [_cf("lsolvr", "lprint", "negev", "order", "drcm", "drcprm", "autospc", "autotol"),
             _cf("lcpack", "mtxdmp", "iparm1", "rparm1", "rparm2", "unused_c6", "rparm4",
                 "rparm5"),
             _cf("emxdmp", "rdcmem", "absmem", "isingle", "iblropt", "unused_c6", "ispd",
                 "memlvl")]


@register
class ControlImplicitSsdDirect(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_SSD_DIRECT`` (ISSFLG, FMIN, FMAX, NFREQ, LOSS, FSPACE, FRACTN)."""

    keyword = "*CONTROL_IMPLICIT_SSD_DIRECT"
    CARDS = [_cf("issflg", "fmin", "fmax", "nfreq", "loss", "fspace", "fractn")]


@register
class ControlImplicitStabilization(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_STABILIZATION[_DYN|_SPR]`` (IAS, SCALE, TSTART, TEND)."""

    keyword = "*CONTROL_IMPLICIT_STABILIZATION"
    OPTIONS = _PHASE
    CARDS = [_cf("ias", "scale", "tstart", "tend")]


@register
class ControlImplicitStaticCondensation(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_STATIC_CONDENSATION[_BINARY]`` (obsolete in R16).

    Card 1 is named; card 1.1 (the super element file name, there when one of
    SE_MASS, SE_STIFF, SE_INERT is not blank) is kept as the text it was written as.
    """

    keyword = "*CONTROL_IMPLICIT_STATIC_CONDENSATION"
    OPTIONS = ("_BINARY",)
    CARDS = [Card(Field("sc_flag", number, 10), Field("sc_nsid", number, 10),
                  Field("sc_psid", number, 10), _text("se_mass"), _text("se_stiff"),
                  _text("se_inert"))]
    CONTROLLING = ("se_mass", "se_stiff", "se_inert")

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        named = any(values.get(f) is not None for f in cls.CONTROLLING)
        return [*cls.CARDS, *([_text_card("se_filename")] if named else [])]


@register
class ControlImplicitTermination(_ImplicitKeyword):
    """``*CONTROL_IMPLICIT_TERMINATION`` (DELTAU, DELTA1, KETOL, IETOL, TETOL, NSTEP, ABSTOL)."""

    keyword = "*CONTROL_IMPLICIT_TERMINATION"
    CARDS = [_cf("deltau", "delta1", "ketol", "ietol", "tetol", "nstep", "abstol")]


# -- thermal ---------------------------------------------------------------------
@register
class ControlThermalEigenvalue(_ImplicitKeyword):
    """``*CONTROL_THERMAL_EIGENVALUE`` (NEIG)."""

    keyword = "*CONTROL_THERMAL_EIGENVALUE"
    CARDS = [_cf("neig")]


@register
class ControlThermalForming(_ImplicitKeyword):
    """``*CONTROL_THERMAL_FORMING``: card 1, then the optional pair of contact
    defaults, card 2.1 (K .. ALGO) and card 2.2 (LCFST, LCFDT, FORMULA, A .. D, LCH)."""

    keyword = "*CONTROL_THERMAL_FORMING"
    CARDS = [_cf("its", "ptype", "tsf", "thshel", "ithoff", "solver", "fwork"),
             _cf("k", "frad", "h0", "lmin", "lmax", "ftosa", "bc_flg", "algo"),
             _cf("lcfst", "lcfdt", "formula", "a", "b", "c", "d", "lch")]


@register
class ControlThermalNonlinear(_ImplicitKeyword):
    """``*CONTROL_THERMAL_NONLINEAR`` (REFMAX, TOL, DCP, LUMPBC, THLSTL, NLTHPR, PHCHPN)."""

    keyword = "*CONTROL_THERMAL_NONLINEAR"
    CARDS = [_cf("refmax", "tol", "dcp", "lumpbc", "thlstl", "nlthpr", "phchpn")]


@register
class ControlThermalSolver(_ImplicitKeyword):
    """``*CONTROL_THERMAL_SOLVER``: card 1, optional card 2 and card 3.

    Card 2 is card 2a (MSGLVL, MAXITR, ABSTOL, RELTOL, OMEGA, TSF) unless
    SOLVER = 17, the GMRES solver, which has card 2b (MSGLVL, NINNER, ABSTOL,
    RELTOL, NOUTER).
    """

    keyword = "*CONTROL_THERMAL_SOLVER"
    CARDS = [_cf("atype", "ptype", "solver", "unused_c4", "gpt", "eqheat", "fwork", "sbc")]
    ITERATIVE = _cf("msglvl", "maxitr", "abstol", "reltol", "omega", "unused_c6", "unused_c7",
                    "tsf")
    GMRES = _cf("msglvl", "ninner", "abstol", "reltol", "nouter")
    MATRIX = _cf("mxdmp", "dtvf", "varden", "unused_c4", "ncycl")
    CONTROLLING = ("solver",)

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        second = cls.GMRES if _flag(values, "solver") == 17 else cls.ITERATIVE
        return [*cls.CARDS, second, cls.MATRIX]


@register
class ControlThermalTimestep(_ImplicitKeyword):
    """``*CONTROL_THERMAL_TIMESTEP`` (TS, TIP, ITS, TMIN, TMAX, DTEMP, TSCP, LCTS)."""

    keyword = "*CONTROL_THERMAL_TIMESTEP"
    CARDS = [_cf("ts", "tip", "its", "tmin", "tmax", "dtemp", "tscp", "lcts")]
