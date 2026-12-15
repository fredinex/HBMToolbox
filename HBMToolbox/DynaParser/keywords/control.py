"""Control / global keywords.

Besides the trivial markers (``*KEYWORD``, ``*END``, ``*TITLE``) this module
implements a set of ``*CONTROL_*`` keywords.

Each ``*CONTROL_*`` keyword has one or more required leading cards followed by
optional trailing cards. Every card the manual defines is declared with named
fields (see :mod:`.control_protocol`): the rows are kept as read and written
back unchanged, the names are a schema over them. On write the optional cards
follow the LS-DYNA convention: an optional card is emitted only if it has a
non-zero / non-blank entry, and whenever a later optional card is written every
preceding optional card is written too (cards are positional and may not have
gaps).
"""

from __future__ import annotations

import re

from ..core.card import Card
from ..core.field import Field, number
from ..core.generic import RawBlockKeyword
from ..core.registry import register, register_family
from .control_protocol import (  # noqa: F401 -- the group modules import these from here
    Choice,
    _cf,
    _ControlKeyword,
    _plain,
    _row_has_value,
    _text_card,
    check_declaration,
    unnamed_cards,
)


@register
class KeywordMarker(RawBlockKeyword):
    """``*KEYWORD`` -- start-of-deck marker.

    Its options are kept as read -- a memory size, ``NCPU=`` -- except the two
    that say what format the cards below it are in: ``LONG=`` and ``I10=`` are
    written as the deck is being written (:func:`~..io.formats.active_mode`).
    Kept verbatim, a deck set to I10 or LONG after it was read (a merge whose
    ids no longer fit eight columns) came out in wide columns under a line
    announcing standard ones, and could not be read back.
    """

    keyword = "*KEYWORD"

    def write(self) -> list[str]:
        from ..io import formats

        mode = formats.active_mode()
        tokens = [t for t in _FORMAT_OPTION.sub(" ", self.keyword_line).split()]
        head, rest = tokens[:1] or ["*KEYWORD"], tokens[1:]
        keep_short = re.search(r"\bLONG\s*=\s*S\b", self.keyword_line, re.IGNORECASE)
        wanted = {"long": ["LONG=K"] if re.search(r"\bLONG\s*=\s*K\b", self.keyword_line,
                                                   re.IGNORECASE) else ["LONG=Y"],
                  "i10": ["I10=Y"]}.get(mode, ["LONG=S"] if keep_short else [])
        return [" ".join([*head, *rest, *wanted]), *self.body_lines]


#: ``LONG=...`` / ``I10=...`` on a ``*KEYWORD`` line (spaces around ``=`` allowed).
_FORMAT_OPTION = re.compile(r"\b(LONG|I10)\s*=\s*[A-Z]+", re.IGNORECASE)


@register
class EndMarker(RawBlockKeyword):
    """``*END`` -- end-of-input marker."""

    keyword = "*END"


@register
class TitleMarker(RawBlockKeyword):
    """``*TITLE`` -- model title (single heading line, preserved verbatim)."""

    keyword = "*TITLE"


@register
@register_family("*COMMENT")
class CommentKeyword(RawBlockKeyword):
    """``*COMMENT`` -- a commented-out keyword card, preserved verbatim.

    Preprocessors (e.g. Oasys PRIMER) comment a keyword card out by prefixing its
    line with ``*COMMENT`` on the *same line* -- ``*CONTACT_TIED_SHELL_...`` becomes
    ``*COMMENT*CONTACT_TIED_SHELL_...``. The whole card (that line plus all its data
    lines, up to the next keyword) is then a comment: LS-DYNA and preprocessors skip
    it, so it is *not* added to the model as live data. This keyword keeps the block
    verbatim and writes it back unchanged, so the commented-out card is not lost.

    The family prefix ``*COMMENT`` matches both the bare ``*COMMENT`` (a free-text
    comment block) and any glued ``*COMMENT*<KEYWORD>`` form.

    ``OPAQUE_VALUES`` says what a unit conversion owes such a block. Nothing in
    it is scaled -- LS-DYNA does not act on it, and neither should a conversion
    -- but that is exactly why it has to be *named*. A commented-out
    ``*SECTION_SHELL`` still holds a thickness, and it will be in the old units
    on the day somebody uncomments it; a free-text block reading "units of this
    model are mks" is a claim the conversion has just made false. So the block
    is reported as unread rather than walked past as a keyword with no fields,
    which would let the report call the deck complete.

    Examples
    --------
    >>> kw = CommentKeyword.from_block(
    ...     "*COMMENT*CONTACT_TIED_SURFACE_TO_SURFACE",
    ...     "*COMMENT*CONTACT_TIED_SURFACE_TO_SURFACE", ["         1         2"])
    >>> kw.write()
    ['*COMMENT*CONTACT_TIED_SURFACE_TO_SURFACE', '         1         2']
    """

    keyword = "*COMMENT"
    OPAQUE_VALUES = True


@register
class ControlAccuracy(_ControlKeyword):
    """``*CONTROL_ACCURACY`` (one card: OSU, INN, PIDOSU, IACC, EXACC, SRTFLG)."""

    keyword = "*CONTROL_ACCURACY"
    #: A run setting although PIDOSU names a part set (see ``merge.is_model_wide``).
    MODEL_WIDE = True
    CARDS = [_cf("osu", "inn", "pidosu", "iacc", "exacc", "srtflg")]


@register
class ControlBulkViscosity(_ControlKeyword):
    """``*CONTROL_BULK_VISCOSITY`` (one card: Q1, Q2, TYPE, BTYPE, TSTYPE)."""

    keyword = "*CONTROL_BULK_VISCOSITY"
    CARDS = [_cf("q1", "q2", "type", "btype", "tstype")]


@register
class ControlContact(_ControlKeyword):
    """``*CONTROL_CONTACT`` (cards 1-2 required, cards 3-7 optional).

    Card 3 the default friction and thickness values, card 4 flags (spot welds,
    rigid walls, directional tie), card 5 symmetry / rigid wall / thermal
    options, card 6 edge, penalty and thermal-contact options, card 7 the spot
    weld thinning and tied-contact mass options.
    """

    keyword = "*CONTROL_CONTACT"
    REQUIRED = 2
    CARDS = [
        _cf("slsfac", "rwpnal", "islchk", "shlthk", "penopt", "thkchg", "orien", "enmass"),
        _cf("usrstr", "usrfrc", "nsbcs", "interm", "xpene", "ssthk", "ecdt", "tiedprj"),
        _cf("sfric", "dfric", "edc", "vfc", "th", "th_sf", "pen_sf", "ptscl"),
        _cf("ignore", "frceng", "skiprwg", "outseg", "spotstp", "spotdel", "spothin",
            "dir_tie"),
        _cf("isym", "nserod", "rwgaps", "rwgdth", "rwksf", "icov", "swradf", "ithoff"),
        _cf("shledg", "pstiff", "ithcnt", "tdcnof", "ftall", "unused_c6", "shltrw",
            "igactc"),
        _cf("irevspt", "unused_c2", "cohtiem", "tieopt", "strobj", "defblk"),
    ]


def _code(values, name: str) -> int:
    """The integer in field ``name`` of ``values`` (0 when blank or not a number)."""
    code = _plain(values.get(name))
    return code if isinstance(code, int) else 0


@register
class ControlDynamicRelaxation(_ControlKeyword):
    """``*CONTROL_DYNAMIC_RELAXATION``.

    Card 1 (NRCYCK .. IDRFLG), then by ``IDRFLG``: the optional card 2a
    (``DRTMIN``, the minimum time) for 1, card 2b (``DRPSET``, a part set) for
    -3, 3 and 6, or card 2c (``NC``, ``NP``) for 2, followed by ``NP`` cards
    2c.1 (``PSID``, ``VECID``: the repeated sets of :attr:`rows`).
    """

    keyword = "*CONTROL_DYNAMIC_RELAXATION"
    CARDS = [_cf("nrcyck", "drtol", "drfctr", "drterm", "tssfdr",
                 "irelal", "edttl", "idrflg")]
    CONTROLLING = ("idrflg",)
    CARD_2A = _cf("drtmin")
    CARD_2B = _cf("drpset")
    CARD_2C = _cf("nc", "np")
    ROW_CARDS = (_cf("psid", "vecid"),)
    ROW_COUNT = "np"

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        flag = _code(values, "idrflg")
        if flag == 1:
            return [*cls.CARDS, cls.CARD_2A]
        if flag in (-3, 3, 6):
            return [*cls.CARDS, cls.CARD_2B]
        if flag == 2:
            return [*cls.CARDS, cls.CARD_2C]
        return list(cls.CARDS)

    @classmethod
    def row_count(cls, values, name: str = "") -> int:
        return max(_code(values, "np"), 0) if _code(values, "idrflg") == 2 else 0


@register
class ControlEnergy(_ControlKeyword):
    """``*CONTROL_ENERGY`` (one card: HGEN, RWEN, SLNTEN, RYLEN, IRGEN, MATEN, DRLEN, DISEN)."""

    keyword = "*CONTROL_ENERGY"
    CARDS = [_cf("hgen", "rwen", "slnten", "rylen", "irgen", "maten", "drlen", "disen")]


@register
class ControlHourglass(_ControlKeyword):
    """``*CONTROL_HOURGLASS[_936]`` (one card: IHQ, QH).

    ``_936`` switches the shell hourglass formulation to that of version 936.
    """

    keyword = "*CONTROL_HOURGLASS"
    OPTIONS = ("_936",)
    CARDS = [_cf("ihq", "qh")]


@register
class ControlMat(_ControlKeyword):
    """``*CONTROL_MAT`` (one card: MAEF, UMCHK, OLDINTP, IMPCONT, PSMAEF, RATESET; columns 2
    and 6 are blank).

    Global material-model controls: ``MAEF`` (=1 switches off all
    ``*MAT_ADD_EROSION`` / ``*MAT_ADD_DAMAGE_DIEM`` / ``*MAT_ADD_DAMAGE_GISSMO``
    globally), ``UMCHK`` (user-material check) and ``OLDINTP`` (old ``*MAT_024``
    table-interpolation behaviour).
    """

    keyword = "*CONTROL_MAT"
    CARDS = [_cf("maef", "unused_c2", "umchk", "oldintp", "impcont", "unused_c6", "psmaef",
                 "rateset")]


@register
class ControlMppIoLstcReduce(_ControlKeyword):
    """``*CONTROL_MPP_IO_LSTC_REDUCE`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MPP_IO_LSTC_REDUCE"
    NO_CARDS = True


@register
class ControlMppIoNobeamout(_ControlKeyword):
    """``*CONTROL_MPP_IO_NOBEAMOUT`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MPP_IO_NOBEAMOUT"
    NO_CARDS = True


@register
class ControlMppIoNodump(_ControlKeyword):
    """``*CONTROL_MPP_IO_NODUMP`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MPP_IO_NODUMP"
    NO_CARDS = True


@register
class ControlMppIoNod3dump(_ControlKeyword):
    """``*CONTROL_MPP_IO_NOD3DUMP`` -- flag only (no parameters): no ``d3dump``
    restart files are written."""

    keyword = "*CONTROL_MPP_IO_NOD3DUMP"
    NO_CARDS = True


@register
class ControlMppIoNofull(_ControlKeyword):
    """``*CONTROL_MPP_IO_NOFULL`` -- flag only (no parameters).

    Its mere presence suppresses the full-deck restart files ``d3full`` and
    ``runfull``.
    """

    keyword = "*CONTROL_MPP_IO_NOFULL"
    NO_CARDS = True


@register
class ControlMppDecompositionTransformation(_ControlKeyword):
    """``*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION`` -- decomposition transforms.

    The body is an arbitrary-length list of transformation operations, read up to
    the next ``*`` keyword. Each operation is one card -- ``TYPE`` (A10) plus
    ``V1``..``V6`` -- and, for the four types that use all nine parameters
    (:data:`TWO_CARD_TYPES`), a second card carrying ``V7``..``V9``.

    ``TYPE`` is one of ``RX``/``RY``/``RZ`` (rotation about an axis, angle in
    ``V1``), ``SX``/``SY``/``SZ`` (scaling, magnitude in ``V1``; the remaining
    parameters are ignored for these six), or ``VEC3``/``C2R``/``S2R``/``MAT``,
    which use ``V1``..``V9``. See Appendix O of the MPP user guide for the
    per-type meaning.

    The operations are the repeated sets of the keyword (:attr:`rows`; also
    :attr:`transformations`), so the count is not fixed by the layout and a set
    has the second card's fields only when its ``TYPE`` says so -- an example of
    a repeated set whose cards follow a value of its first card
    (:meth:`row_cards`).

    Examples
    --------
    >>> kw = ControlMppDecompositionTransformation.from_block(
    ...     "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION",
    ...     "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION",
    ...     ["RX              45.0"])
    >>> kw.transformations[0]["type"], kw.transformations[0]["v1"]
    ('RX', 45.0)
    """
    #: The transformations are applied one after the other: order is meaning.
    compare_collections = {"cards": "position"}

    keyword = "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION"
    compare_singleton = False
    #: The operation list runs to the next keyword, so a stray blank line inside
    #: it truncates the list for LS-DYNA (lint flags that).
    LIST_TRUNCATES_ON_BLANK = True
    CARD1 = Card(Field("type", str, 10),
                 *(Field(f"v{i}", float, 10) for i in range(1, 7)))
    CARD2 = Card(*(Field(f"v{i}", float, 10) for i in range(7, 10)))
    ROW_CARDS = (CARD1,)
    #: TYPE values whose operation carries the second (V7..V9) card.
    TWO_CARD_TYPES = frozenset({"VEC3", "C2R", "S2R", "MAT"})

    def __init__(self, name: str, transformations=None) -> None:
        if transformations is not None and not isinstance(transformations, (list, tuple)):
            transformations = None
        if transformations and isinstance(transformations[0], dict):
            super().__init__(name)
            self.rows = transformations
        else:
            super().__init__(name, transformations)

    @classmethod
    def row_cards(cls, first, name: str = "") -> tuple:
        if str(first.get("type") or "").strip().upper() in cls.TWO_CARD_TYPES:
            return (cls.CARD1, cls.CARD2)
        return (cls.CARD1,)

    @property
    def transformations(self):
        """The operations: the same list as :attr:`rows`."""
        return self.rows

    def add_transformation(self, type: str, *values: float
                           ) -> ControlMppDecompositionTransformation:
        """Append one operation: ``type`` plus up to nine ``V`` values; chainable.

        Values past ``V6`` are only written for the types that carry the second
        card, matching how the block is read back.
        """
        entry: dict[str, object] = {"type": str(type).upper()}
        limit = 9 if entry["type"] in self.TWO_CARD_TYPES else 6
        for i, value in enumerate(values[:limit], start=1):
            entry[f"v{i}"] = float(value)
        self.rows.append(entry)
        return self


@register
class ControlRequireRevision(_ControlKeyword):
    """``*CONTROL_REQUIRE_REVISION`` -- the oldest LS-DYNA allowed to run the deck.

    Any number of cards, read up to the next ``*`` keyword: ``RELEASE`` (A10, a
    string such as ``R6.1`` or ``R13.0``), ``SVNREV`` and ``GITREV`` (I10, the
    minimum SVN / git revision within that release). A card with ``RELEASE``
    blank admits any executable that split from the trunk after the revision
    given. Each card is one set of :attr:`rows` (also :attr:`revisions`).

    Examples
    --------
    >>> kw = ControlRequireRevision.from_block(
    ...     "*CONTROL_REQUIRE_REVISION", "*CONTROL_REQUIRE_REVISION",
    ...     ["R6.1           79315", "               78304"])
    >>> [(r["release"], r["svnrev"]) for r in kw.revisions]
    [('R6.1', 79315), (None, 78304)]
    """
    #: One requirement per entry, in the order written.
    compare_collections = {"cards": "position"}

    keyword = "*CONTROL_REQUIRE_REVISION"
    compare_singleton = False
    #: The card list runs to the next keyword, so a stray blank line inside it
    #: truncates the list for LS-DYNA (lint flags that).
    LIST_TRUNCATES_ON_BLANK = True
    CARD = Card(Field("release", str, 10), Field("svnrev", int, 10),
                Field("gitrev", int, 10))
    ROW_CARDS = (CARD,)

    def __init__(self, name: str = "*CONTROL_REQUIRE_REVISION", revisions=None) -> None:
        if revisions and isinstance(revisions[0], dict):
            super().__init__(name)
            self.rows = revisions
        else:
            super().__init__(name, revisions)

    @property
    def revisions(self):
        """The requirements: the same list as :attr:`rows`."""
        return self.rows

    def add_revision(self, release: str | None = None, svnrev: int | None = None,
                     gitrev: int | None = None) -> ControlRequireRevision:
        """Append one requirement; chainable. ``release=None`` means any branch."""
        self.rows.append({"release": release, "svnrev": svnrev, "gitrev": gitrev})
        return self


@register
class ControlCoupling(_ControlKeyword):
    """``*CONTROL_COUPLING`` (one card: UNLENG, UNTIME, UNFORC, ...)."""

    keyword = "*CONTROL_COUPLING"
    CARDS = [_cf("unleng", "untime", "unforc", "timidl", "flipx", "flipy", "flipz", "subcyl")]


@register
class ControlOutput(_ControlKeyword):
    """``*CONTROL_OUTPUT`` (card 1 required, cards 2-6 optional)."""

    keyword = "*CONTROL_OUTPUT"
    CARDS = [_cf("npopt", "neecho", "nrefup", "iaccop", "opifs", "ipnint",
                 "ikedit", "iflush"),
             _cf("iprtf", "ierode", "tet10s8", "msgmax", "ipcurv", "gmdt", "ip1dblt",
                 "eocs"),
             _cf("tolev", "newleg", "frfreq", "minfo", "solsig", "msgflg", "cdetol",
                 "igeom"),
             _cf("phschng", "demden", "icrfile", "spc2bnd", "penout", "shlsig",
                 "hisnout", "engout"),
             _cf("insf", "isolsf", "ibsf", "issf", "mlkbag", "kineng", "isfcnt"),
             _cf("ielogkey", "ielogini", "ielogsol")]


@register
class ControlParallel(_ControlKeyword):
    """``*CONTROL_PARALLEL`` (one card: NCPU, NUMRHS, CONST, PARA)."""

    keyword = "*CONTROL_PARALLEL"
    CARDS = [_cf("ncpu", "numrhs", "const", "para")]


@register
class ControlRigid(_ControlKeyword):
    """``*CONTROL_RIGID`` (card 1 required, card 2 optional: the stiffness and
    damping added to every joint, NORBIC, RCVLR2D)."""

    keyword = "*CONTROL_RIGID"
    CARDS = [_cf("lmf", "jntf", "orthmd", "partm", "sparse", "metalf", "plotel", "rbsms"),
             _cf("norbic", "gjadstf", "gjadvsc", "tjadstf", "tjadvsc", "rcvlr2d")]


@register
class ControlShell(_ControlKeyword):
    """``*CONTROL_SHELL`` (card 1 required, cards 2-5 optional)."""

    keyword = "*CONTROL_SHELL"
    CARDS = [_cf("wrpang", "esort", "irnxx", "istupd", "theory", "bwc", "miter", "proj"),
             _cf("rotascl", "intgrd", "lamsht", "cstyp6", "thshel"),
             _cf("pstupd", "sidt4tu", "cntco", "itsflg", "irquad", "w_mode", "stretch",
                 "icrq"),
             _cf("nfail1", "nfail4", "psnfail", "keepcs", "delfr", "drcpsid", "drcprm",
                 "intperr"),
             _cf("drcmth", "lispsid", "nlocdt", "iswshl")]


@register
class ControlSolid(_ControlKeyword):
    """``*CONTROL_SOLID`` (card 1 required, cards 2-3 optional)."""

    keyword = "*CONTROL_SOLID"
    #: Card 2 is the permutation vector PM1..PM10, ten columns of eight.
    CARDS = [_cf("esort", "fmatrx", "niptets", "swlocl", "psfail", "t10jtol", "icoh",
                 "tet13k"),
             _cf(*(f"pm{i}" for i in range(1, 11)), width=8),
             _cf("tet13v", "rinrt", "coheqc")]


@register
class ControlSolution(_ControlKeyword):
    """``*CONTROL_SOLUTION`` (one card: SOLN, NLQ, ISNAN, ..., CRVP)."""

    keyword = "*CONTROL_SOLUTION"
    CARDS = [_cf("soln", "nlq", "isnan", "lcint", "lcacc", "ncdcf", "nocopy", "crvp")]


@register
class ControlTermination(_ControlKeyword):
    """``*CONTROL_TERMINATION`` (one card: ENDTIM, ENDCYC, DTMIN, ...)."""

    keyword = "*CONTROL_TERMINATION"
    CARDS = [_cf("endtim", "endcyc", "dtmin", "endeng", "endmas", "nosol")]


@register
class ControlTimestep(_ControlKeyword):
    """``*CONTROL_TIMESTEP`` (card 1 required, cards 2-3 optional).

    Card 2 is the mass scaling's: DT2MSF (DT2MS as a factor of the initial
    step), DT2MSLC (DT2MS by a load curve over time), IMSCL (the parts mass
    scaled selectively), RMSCL, EMSCL and IHDO; its columns 4 and 5 are unused.
    Card 3 is RMAVG, IGADO, DTUSR and DTDYNV.
    """

    keyword = "*CONTROL_TIMESTEP"
    CARDS = [_cf("dtinit", "tssfac", "isdo", "tslimt", "dt2ms", "lctm", "erode", "ms1st"),
             _cf("dt2msf", "dt2mslc", "imscl", "unused_c4", "unused_c5", "rmscl", "emscl",
                 "ihdo"),
             _cf("rmavg", "igado", "dtusr", "dtdynv")]


# ---------------------------------------------------------------------------
# More ``*CONTROL_*`` keywords. Cards stay verbatim in ``cards``; ``CARDS`` names
# the fields of the fixed ones. Cards that repeat, or whose layout follows a
# value, are kept as written (see each class).
# ---------------------------------------------------------------------------

def _unused(count: int, start: int = 1) -> list[str]:
    """Placeholder names for blank columns."""
    return [f"unused_c{i}" for i in range(start, start + count)]


@register
class Control2dRemeshingRegion(_ControlKeyword):
    """``*CONTROL_2D_REMESHING_REGION`` -- a region of a 2D mesh to remesh.

    One region per keyword (several keywords give several regions). Cards, any
    number up to the next keyword: ``LTYP`` and ``PAR1``..``PAR7``; what the
    ``PAR`` values mean follows ``LTYP`` (a box, a part set, a node set, a shell
    set, a segment set or a curve id in ``PAR1``; paddings; ...). Every card is
    kept as read; ``CARDS`` names the first.
    """

    keyword = "*CONTROL_2D_REMESHING_REGION"
    #: Each keyword defines one region of its own.
    compare_singleton = False
    ROW_CARDS = (_cf("ltyp", *(f"par{i}" for i in range(1, 8))),)


@register
class ControlAcoustic(_ControlKeyword):
    """``*CONTROL_ACOUSTIC`` (one card: MACDVP)."""

    keyword = "*CONTROL_ACOUSTIC"
    CARDS = [_cf("macdvp")]


@register
class ControlAcousticCoupling(_ControlKeyword):
    """``*CONTROL_ACOUSTIC_COUPLING`` (one card: MACCPL, ACECF1..ACECF4)."""

    keyword = "*CONTROL_ACOUSTIC_COUPLING"
    CARDS = [_cf("maccpl", "acecf1", "acecf2", "acecf3", "acecf4")]


@register
class ControlAcousticSpectral(_ControlKeyword):
    """``*CONTROL_ACOUSTIC_SPECTRAL`` (one card: MASEORD, MASEHRF, MASEKFL, ...)."""

    keyword = "*CONTROL_ACOUSTIC_SPECTRAL"
    CARDS = [_cf("maseord", "masehrf", "masekfl", "maseigx", "maseplt")]


@register
class ControlAdapstep(_ControlKeyword):
    """``*CONTROL_ADAPSTEP`` (one card: FACTIN, DFACTR)."""

    keyword = "*CONTROL_ADAPSTEP"
    CARDS = [_cf("factin", "dfactr")]


def _adaptive_shell_layout(kw) -> bool:
    """Whether cards 2.. follow the h-adaptivity (ADPTYP 1, 2, 4) layout."""
    adptyp = kw.values.get("adptyp")
    if adptyp is None:
        return True                                 # default ADPTYP = 1
    return isinstance(adptyp, (int, float)) and abs(adptyp) in (1, 2, 4)


@register
class ControlAdaptive(_ControlKeyword):
    """``*CONTROL_ADAPTIVE`` -- adaptive meshing (sheet and bulk forming).

    The layout follows ``ADPTYP`` (card 1 holds it in column 3 in every form)
    and, for 7, ``ADPDAM``:

    * 1, 2, 4 (h-adaptivity of shells): cards 1a, 2a, 3a, then 4a (1, 2) or
      4b (4), then 5;
    * 7 (3D r-adaptive remeshing of solids): cards 1b, 2b, 2b.1 (when
      ``ADPDAM`` > 1, its ``DAM1``) or else the blank card 3b, then 4c, 5;
    * ``|ADPTYP| = 8`` (2D r-adaptive remeshing): cards 1c, 2c, the blank card 3b, 4d, 5.

    Any other ``ADPTYP`` is read as the h-adaptive layout (the first form).
    Cards 2.. are optional; a later card needs the ones before it. The curve
    ids ``LCADP``, ``LCLVL`` (card 3a) and ``IREFLG`` (card 2a, a curve when
    negative) are declared.
    """

    keyword = "*CONTROL_ADAPTIVE"
    CONTROLLING = ("adptyp", "adpdam")
    CARD_1A = _cf("adpfreq", "adptol", "adptyp", "maxlvl", "tbirth", "tdeath", "lcadp",
                  "ioflag")
    CARD_1B = _cf("adpfreq", "unused_c2", "adptyp", "unused_c4", "tbirth", "tdeath", "lcadp",
                  "adpd3p")
    CARD_1C = _cf("adpfreq", "adptol", "adptyp", "maxlvl", "tbirth", "tdeath", "lcadp")
    CARD_2A = _cf("adpsize", "adpass", "ireflg", "adpene", "adpth", "memory", "orient",
                  "maxel")
    CARD_2B = _cf("adpscl", "unused_c2", "unused_c3", "adpene", "adpdam", "memory", "adpmic",
                  "adptgen")
    CARD_2B1 = _cf("dam1")
    CARD_2C = _cf("adpsize", "adpass", "unused_c3", "unused_c4", "unused_c5", "memory",
                  "unused_c7", "maxel")
    CARD_3A = _cf("iadpn90", "iadpgh", "ncfreq", "iadpcl", "adpctl", "cbirth", "cdeath",
                  "lclvl")
    CARD_3B = Card()                                # optional and blank
    CARD_4A = _cf("unused_c1", "unused_c2", "unused_c3", "unused_c4", "unused_c5", "d3trace",
                  "unused_c7", "ifsand")
    CARD_4B = _cf("unused_c1", "unused_c2", "unused_c3", "unused_c4", "adperr", "d3trace")
    CARD_4C = _cf("unused_c1", "unused_c2", "unused_c3", "unused_c4", "unused_c5", "d3trace",
                  "iadpcf")
    CARD_4D = _cf("cnla", "unused_c2", "unused_c3", "mmm2d", "unused_c5", "d3trace")
    CARD_5 = _cf("inmemry")
    CARDS = [CARD_1A, CARD_2A, CARD_3A, CARD_4A, CARD_5]

    @classmethod
    def active_cards(cls, values, name: str = "") -> list:
        kind = abs(_code(values, "adptyp")) or 1          # blank = 1
        if kind == 7:
            damage = cls.CARD_2B1 if _code(values, "adpdam") > 1 else cls.CARD_3B
            return [cls.CARD_1B, cls.CARD_2B, damage, cls.CARD_4C, cls.CARD_5]
        if kind == 8:
            return [cls.CARD_1C, cls.CARD_2C, cls.CARD_3B, cls.CARD_4D, cls.CARD_5]
        return [cls.CARD_1A, cls.CARD_2A, cls.CARD_3A,
                cls.CARD_4B if kind == 4 else cls.CARD_4A, cls.CARD_5]


@register
class ControlAdaptiveCurve(_ControlKeyword):
    """``*CONTROL_ADAPTIVE_CURVE`` (one card: IDSET, ITYPE, N, SMIN, ITRIOPT).

    ``IDSET`` is a shell set (``ITYPE`` 1) or a part set (``ITYPE`` 2).
    """

    keyword = "*CONTROL_ADAPTIVE_CURVE"
    MODEL_WIDE = True
    CARDS = [_cf("idset", "itype", "n", "smin", "itriopt")]


@register
class ControlAirbag(_ControlKeyword):
    """``*CONTROL_AIRBAG`` (one card: CKERR)."""

    keyword = "*CONTROL_AIRBAG"
    CARDS = [_cf("ckerr")]


@register
class ControlAle(_ControlKeyword):
    """``*CONTROL_ALE`` -- global ALE / Eulerian controls (card 1 required, 2-4 optional).

    ``NSIDEBC`` names a node set excluded from the ``EBC`` constraints.
    """

    keyword = "*CONTROL_ALE"
    MODEL_WIDE = True
    CARDS = [
        _cf("dct", "nadv", "meth", "afac", "bfac", "cfac", "dfac", "efac"),
        _cf("start", "end", "aafac", "vfact", "prit", "ebc", "pref", "nsidebc"),
        _cf("ncpl", "nbkt", "imascl", "checkr", "beamin", "mmgpref", "pdifmx", "dtmufac"),
        _cf("optimpp", "ialedr", "bndflx", "minmas"),
    ]


@register
class ControlCheckShell(_ControlKeyword):
    """``*CONTROL_CHECK_SHELL`` -- check a trimmed shell mesh, one card per part.

    Cards, one for each part or part set, up to the next keyword: ``PSID``
    (a part id, or a part set id when negative; 0 checks nothing), ``IFAUTO``,
    ``CONVEX``, ``ADPT``, ``ARATIO``, ``ANGLE``, ``SMIN``. Every card is kept
    as read.
    """

    keyword = "*CONTROL_CHECK_SHELL"
    MODEL_WIDE = True
    compare_singleton = False
    ROW_CARDS = (_cf("psid", "ifauto", "convex", "adpt", "aratio", "angle", "smin"),)


@register
class ControlCoarsen(_ControlKeyword):
    """``*CONTROL_COARSEN`` -- coarsen a shell mesh.

    Card 1: ICOARSE, ANGLE, NSEED, PSID (a part set kept from coarsening),
    SMAX. Card 2 (optional): up to eight seed node ids ``N1``..``N8``.
    """

    keyword = "*CONTROL_COARSEN"
    MODEL_WIDE = True
    CARDS = [_cf("icoarse", "angle", "nseed", "psid", "smax"),
             _cf(*(f"n{i}" for i in range(1, 9)))]


@register
class ControlConstrained(_ControlKeyword):
    """``*CONTROL_CONSTRAINED`` (one card: SPRCHK, SPRSMD, SPRSRCH, SKPCNRB)."""

    keyword = "*CONTROL_CONSTRAINED"
    CARDS = [_cf("sprchk", "sprsmd", "sprsrch", "skpcnrb")]


@register
class ControlCpg(_ControlKeyword):
    """``*CONTROL_CPG`` (card 1: NCPC, VERB, NSLIP, IBCHK, ICORR; columns 1, 3, 5 blank;
    optional card 2: ITURB)."""

    keyword = "*CONTROL_CPG"
    CARDS = [_cf("unused_c1", "ncpc", "unused_c3", "verb", "unused_c5", "nslip",
                 "ibchk", "icorr"),
             _cf("iturb")]


@register
class ControlCpm(_ControlKeyword):
    """``*CONTROL_CPM`` (card 1 required: CPMOUT .. P2PMIX; card 2 optional: PMIS)."""

    keyword = "*CONTROL_CPM"
    CARDS = [_cf("cpmout", "np2p", "ncpmts", "cpmerr", "sffdc", "blkv", "cpmmf", "p2pmix"),
             _cf("pmis")]


@register
class ControlCpu(_ControlKeyword):
    """``*CONTROL_CPU`` (one card: CPUTIM, IGLST)."""

    keyword = "*CONTROL_CPU"
    CARDS = [_cf("cputim", "iglst")]


@register
class ControlDebug(_ControlKeyword):
    """``*CONTROL_DEBUG`` -- flag only (no parameters)."""

    keyword = "*CONTROL_DEBUG"
    NO_CARDS = True


@register
class ControlDiscreteElement(_ControlKeyword):
    """``*CONTROL_DISCRETE_ELEMENT`` -- discrete element spheres (card 1 required).

    Card 2 is the capillary card (blank when CAP = 0 but later cards follow),
    card 3 the stiffness curves, card 4 the thermal card, card 5 the soft
    contact card; each later card needs the ones before it.
    """

    keyword = "*CONTROL_DISCRETE_ELEMENT"
    CARDS = [
        _cf("ndamp", "tdamp", "frics", "fricr", "normk", "sheark", "cap", "vtk"),
        _cf("gamma", "vol", "ang", "gap", "unused_c5", "ignore", "nbuf", "parallel"),
        _cf("lnorm", "lshear", "unused_c3", "fricd", "dc", "ncrb", "bt", "dt"),
        _cf("cp", "tc", "tfac", "unused_c4", "ht_coef", "atm_tmp"),
        _cf("idesoft", "sofscl", "unused_c3", "iskip", "maxnei"),
    ]


@register
class ControlEfg(_ControlKeyword):
    """``*CONTROL_EFG`` -- mesh-free computation (card 1 required, card 2 optional)."""

    keyword = "*CONTROL_EFG"
    CARDS = [_cf("ispline", "idila", "inint"),
             _cf("imlm", "etol", "ideb", "hsort", "ssort")]


@register
class ControlEosUserLibrary(_ControlKeyword):
    """``*CONTROL_EOS_USER_LIBRARY[_ASCII]`` -- the user library ``seslib``.

    Card 1: ``PATH`` (A80; with ``_ASCII`` the name of the ASCII table file).
    Card 2 (optional): unit conversion CONM, CONL, CONT, CONP. Card 3
    (optional): plot scale factors SCLR, SCLT, SCLE, SCLP.
    """

    keyword = "*CONTROL_EOS_USER_LIBRARY"
    OPTIONS = ("_ASCII",)
    CARDS = [_text_card("path"),
             _cf("conm", "conl", "cont", "conp"),
             _cf("sclr", "sclt", "scle", "sclp")]


@register
class ControlExplosiveShadow(_ControlKeyword):
    """``*CONTROL_EXPLOSIVE_SHADOW[_SET]`` -- detonation times with shadowing.

    With ``_SET`` card 1 holds ``SETID`` (a ``*SET_SHELL`` or ``*SET_SOLID``);
    without it there is no card and every explosive element is shadowed.
    """

    keyword = "*CONTROL_EXPLOSIVE_SHADOW"
    OPTIONS = ("_SET",)
    MODEL_WIDE = True
    REQUIRED = 0
    REQUIRED_BY_OPTION = {"_SET": 1}
    OPTION_CARDS = {"_SET": [_cf("setid")]}


@register
class ControlLsda(_ControlKeyword):
    """``*CONTROL_LSDA`` -- what ``dynain.lsda`` files bring in.

    Card 1: NPEXCL, the number of parts left out; then as many cards of up to
    eight part ids ``P1``..``P8`` as NPEXCL needs (the sets of :attr:`rows`;
    the number of cards is computed from NPEXCL, so set it when rows change).
    """

    keyword = "*CONTROL_LSDA"
    MODEL_WIDE = True
    CARDS = [_cf("npexcl")]
    ROW_CARDS = (_cf(*(f"p{i}" for i in range(1, 9))),)

    @classmethod
    def row_count(cls, values, name: str = "") -> int:
        count = values.get("npexcl")
        return -(-count // 8) if isinstance(count, int) and count > 0 else 0


@register
class ControlMappingShiftByDt(_ControlKeyword):
    """``*CONTROL_MAPPING_SHIFT_BY_DT`` -- flag only (no parameters)."""

    keyword = "*CONTROL_MAPPING_SHIFT_BY_DT"
    NO_CARDS = True


@register
class ControlNonlocal(_ControlKeyword):
    """``*CONTROL_NONLOCAL`` (one card: MEM)."""

    keyword = "*CONTROL_NONLOCAL"
    CARDS = [_cf("mem")]


@register
class ControlPoreAir(_ControlKeyword):
    """``*CONTROL_PORE_AIR`` (one card: AIR_RHO, AIR_P, ETERM, ANAMSG, OPTAPA, PA_DR)."""

    keyword = "*CONTROL_PORE_AIR"
    CARDS = [_cf("air_rho", "air_p", "eterm", "anamsg", "optapa", "pa_dr")]


@register
class ControlPoreFluid(_ControlKeyword):
    """``*CONTROL_PORE_FLUID`` (cards 1-2 required, card 3 optional: ETFLAG)."""

    keyword = "*CONTROL_PORE_FLUID"
    REQUIRED = 2
    CARDS = [_cf("atype", "unused_c2", "wtable", "pf_rho", "grav", "pf_bulk", "output",
                 "tmf"),
             _cf("targ", "fmin", "fmax", "ftied", "conv", "conmax", "eterm", "therm"),
             _cf("etflag")]


@register
class ControlPzelectric(_ControlKeyword):
    """``*CONTROL_PZELECTRIC`` (one card: SOLVER .. EPZMSG)."""

    keyword = "*CONTROL_PZELECTRIC"
    CARDS = [_cf("solver", "msgitr", "maxitr", "abstol", "reltol", "ndtrfk", "epzmsg")]


@register
class ControlReferenceConfiguration(_ControlKeyword):
    """``*CONTROL_REFERENCE_CONFIGURATION[_ITER]`` -- find a reference geometry.

    Card 1: MAXITER (I10) and TARGETFILE (A70). Card 2: METHOD, STEP, TOL.
    Card 3, with ``_ITER`` only: ITERFILE (A80), the base name of the files
    that start or restart the iteration.
    """

    keyword = "*CONTROL_REFERENCE_CONFIGURATION"
    OPTIONS = ("_ITER",)
    REQUIRED = 2
    REQUIRED_BY_OPTION = {"_ITER": 1}
    CARDS = [Card(Field("maxiter", number, 10), Field("targetfile", str, 70)),
             _cf("method", "step", "tol")]
    OPTION_CARDS = {"_ITER": [_text_card("iterfile")]}


@register
class ControlRefineAle(_ControlKeyword):
    """``*CONTROL_REFINE_ALE`` -- local refinement of ALE hexahedra.

    Card 1: ID (a set or part, negative to hide parents; ``TYPE`` says which),
    TYPE, NLVL, MMSID, IBOX, IELOUT. Card 2 (optional): automatic refinement.
    Card 3 (optional): automatic refinement removal. One keyword per refined set.
    """

    keyword = "*CONTROL_REFINE_ALE"
    compare_singleton = False
    CARDS = [
        _cf("id", "type", "nlvl", "mmsid", "ibox", "ielout"),
        _cf("ntotrf", "ncycrf", "critrf", "valrf", "begrf", "endrf", "layrf", "delayrf"),
        _cf("maxrm", "ncycrm", "critrm", "valrm", "begrm", "endrm", "mmsrm", "delayrm"),
    ]


@register
class ControlRefineAle2d(_ControlKeyword):
    """``*CONTROL_REFINE_ALE2D`` -- local refinement of ALE quadrilaterals.

    As :class:`ControlRefineAle`, with ``INITRN`` on card 1 and no delay columns.
    """

    keyword = "*CONTROL_REFINE_ALE2D"
    compare_singleton = False
    CARDS = [
        _cf("id", "type", "nlvl", "mmsid", "ibox", "ielout", "initrn"),
        _cf("ntotrf", "ncycrf", "critrf", "valrf", "begrf", "endrf", "layrf"),
        _cf("maxrm", "ncycrm", "critrm", "valrm", "begrm", "endrm", "mmsrm"),
    ]


@register
class ControlRefineShell(_ControlKeyword):
    """``*CONTROL_REFINE_SHELL`` -- local refinement of quadrilateral shells.

    Card 1: ID (a part set, a part or a shell set by ``TYPE``), TYPE, NLVL,
    IBOX, IELOUT. Cards 2 and 3 (optional): automatic refinement and removal.
    """

    keyword = "*CONTROL_REFINE_SHELL"
    compare_singleton = False
    CARDS = [
        _cf("id", "type", "nlvl", "ibox", "ielout"),
        _cf("ntotrf", "ncycrf", "critrf", "valrf", "begrf", "endrf", "layrf"),
        _cf("maxrm", "ncycrm", "critrm", "valrm", "begrm", "endrm"),
    ]


@register
class ControlRefineSolid(_ControlKeyword):
    """``*CONTROL_REFINE_SOLID`` -- local refinement of hexahedra.

    Card 1: ID (a part set, a part or a solid set by ``TYPE``), TYPE, NLVL,
    IBOX, IELOUT. Cards 2 and 3 (optional): automatic refinement and removal.
    """

    keyword = "*CONTROL_REFINE_SOLID"
    compare_singleton = False
    CARDS = [
        _cf("id", "type", "nlvl", "ibox", "ielout"),
        _cf("ntotrf", "ncycrf", "critrf", "valrf", "begrf", "endrf", "layrf"),
        _cf("maxrm", "ncycrm", "critrm", "valrm", "begrm", "endrm"),
    ]


@register
class ControlRemeshing(_ControlKeyword):
    """``*CONTROL_REMESHING[_EFG]`` -- adaptive remeshing of solids.

    Card 1: RMIN (negative: ``|RMIN|`` is a curve), RMAX, VF_LOSS, MFRAC, DT_MIN,
    ICURV, CID (a coordinate system), SEGANG. Card 2 (optional; tetrahedral
    adaptivity and EFG): IVT, IAT, IAAT, ICONOPT, MM. Card 3 (optional, EFG):
    IAT1, IAT2, IAT3.
    """

    keyword = "*CONTROL_REMESHING"
    OPTIONS = ("_EFG",)
    CARDS = [_cf("rmin", "rmax", "vf_loss", "mfrac", "dt_min", "icurv", "cid", "segang"),
             _cf("ivt", "iat", "iaat", "iconopt", "mm")]
    OPTION_CARDS = {"_EFG": [_cf("iat1", "iat2", "iat3")]}


@register
class ControlSegmentsInAleCoupling(_ControlKeyword):
    """``*CONTROL_SEGMENTS_IN_ALE_COUPLING`` (two optional cards).

    Card 1: RANKEY, SEGSET (a segment set), NCYCHK, SYM. Card 2: NINTHK, CONTHK.
    """

    keyword = "*CONTROL_SEGMENTS_IN_ALE_COUPLING"
    REQUIRED = 0
    MODEL_WIDE = True
    CARDS = [_cf("rankey", "segset", "ncychk", "sym"), _cf("ninthk", "conthk")]


@register
class ControlSph(_ControlKeyword):
    """``*CONTROL_SPH`` (card 1 required, cards 2-3 optional)."""

    keyword = "*CONTROL_SPH"
    MODEL_WIDE = True
    CARDS = [
        _cf("ncbs", "boxid", "dt", "idim", "nmneigh", "form", "start", "maxv"),
        _cf("cont", "deriv", "ini", "ishow", "ierod", "icont", "iavis", "isymp"),
        _cf("ithk", "istab", "ql", "unused_c4", "sphsort", "ishift"),
    ]


@register
class ControlSphIncompressible(_ControlKeyword):
    """``*CONTROL_SPH_INCOMPRESSIBLE`` (one card: IBNDP .. ACMP)."""

    keyword = "*CONTROL_SPH_INCOMPRESSIBLE"
    CARDS = [_cf("ibndp", "tavg", "tmax", "rol", "ihtc", "imat", "irmv", "acmp")]


@register
class ControlSpotweldBeam(_ControlKeyword):
    """``*CONTROL_SPOTWELD_BEAM`` (one card: LCT, LCS, T_ORT, PRTFLG, T_ORS, RPBHX,
    BMSID, ID_OFF).

    ``LCT`` / ``LCS`` are curves, ``T_ORT`` / ``T_ORS`` tables, ``BMSID`` a beam set.
    """

    keyword = "*CONTROL_SPOTWELD_BEAM"
    MODEL_WIDE = True
    CARDS = [_cf("lct", "lcs", "t_ort", "prtflg", "t_ors", "rpbhx", "bmsid", "id_off")]


@register
class ControlStagedConstruction(_ControlKeyword):
    """``*CONTROL_STAGED_CONSTRUCTION`` (card 1 required, card 2 optional)."""

    keyword = "*CONTROL_STAGED_CONSTRUCTION"
    CARDS = [_cf("tstart", "stgs", "stge", "accel", "fact", "unused_c6", "dordel", "nopdel"),
             _cf("itime", "unused_c2", "idynain")]


@register
class ControlStart(_ControlKeyword):
    """``*CONTROL_START`` (one card: BEGTIM)."""

    keyword = "*CONTROL_START"
    CARDS = [_cf("begtim")]


@register
class ControlSteadyStateRolling(_ControlKeyword):
    """``*CONTROL_STEADY_STATE_ROLLING`` (one card: IMASS, LCDMU, LCDMUR, IVEL, SCL_K)."""

    keyword = "*CONTROL_STEADY_STATE_ROLLING"
    CARDS = [_cf("imass", "lcdmu", "lcdmur", "ivel", "scl_k")]


@register
class ControlStructured(_ControlKeyword):
    """``*CONTROL_STRUCTURED[_TERM]`` -- write ``dyna.str``; flag only.

    With ``_TERM`` the run ends once the structured deck is written.
    """

    keyword = "*CONTROL_STRUCTURED"
    OPTIONS = ("_TERM",)
    NO_CARDS = True


@register
class ControlSubcycle(_ControlKeyword):
    """``*CONTROL_SUBCYCLE`` and ``*CONTROL_SUBCYCLE_{K}_{L}`` -- subcycling.

    No card: the ratio of the largest to the smallest time step ``K`` and the
    force evaluation interval ``L`` (1, 2, 4, 8, 16, 32 or 64 each) are part of
    the keyword name. The mass scaled forms with part cards are
    :class:`ControlSubcycleMassScaledPart` and
    :class:`ControlSubcycleMassScaledPartSet`.
    """

    keyword = "*CONTROL_SUBCYCLE"
    OPTIONS = ("_1", "_2", "_4", "_8", "_16", "_32", "_64")
    NO_CARDS = True


@register
class ControlSubcycleMassScaledPart(_ControlKeyword):
    """``*CONTROL_SUBCYCLE_MASS_SCALED_PART`` -- parts run at a time step of their own.

    Cards, any number up to the next keyword: ``PID`` (a part) and ``TS`` (the
    step size they are mass scaled to). Every card is a set of :attr:`rows`.
    """

    keyword = "*CONTROL_SUBCYCLE_MASS_SCALED_PART"
    MODEL_WIDE = True
    compare_singleton = False
    ROW_CARDS = (_cf("pid", "ts"),)


@register
class ControlSubcycleMassScaledPartSet(_ControlKeyword):
    """``*CONTROL_SUBCYCLE_MASS_SCALED_PART_SET`` -- as the part form, by part set.

    Cards: ``PSID`` (a part set) and ``TS``; every card is a set of :attr:`rows`.
    """

    keyword = "*CONTROL_SUBCYCLE_MASS_SCALED_PART_SET"
    MODEL_WIDE = True
    compare_singleton = False
    ROW_CARDS = (_cf("psid", "ts"),)


@register
class ControlUnits(_ControlKeyword):
    """``*CONTROL_UNITS`` -- the units of the deck.

    Card 1 (text): LENGTH, TIME, MASS, TEMP, ten columns each. Card 2
    (optional, 20 columns each): LENGTH_SCALE, TIME_SCALE, MASS_SCALE for a unit
    the first card has no name for.
    """

    keyword = "*CONTROL_UNITS"
    CARDS = [Card(*(Field(n, str, 10) for n in ("length", "time", "mass", "temp"))),
             Card(*(Field(n, number, 20)
                    for n in ("length_scale", "time_scale", "mass_scale")))]
