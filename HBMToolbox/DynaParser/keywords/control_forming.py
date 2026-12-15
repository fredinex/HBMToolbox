"""*CONTROL_FORMING_* keywords: metal-forming controls.

Same protocol as :mod:`.control` -- the cards are kept as typed rows in
``cards`` and declared by ``CARDS`` / ``ROW_CARDS`` -- with these in use:

* a file name (``FILENAME``, ``FLATNAME``) is a text card (``_file_card``),
  left justified and not cut into columns;
* lists that repeat "up to the next keyword" (one card per part, per tool, per
  net) are the sets of ``rows``; ``*CONTROL_FORMING_SCRAP_FALL`` and
  ``*CONTROL_FORMING_TIPPING`` have sets of different length (``row_cards``),
  the move cards of the latter pick their layout by their own first column
  (``Choice``), and its three-point cards are written in ``I8, 3E16.0``.

Options: ``*..._AUTOPOSITION_PARAMETER`` takes ``_SET`` (the ids are part sets)
and ``_POSITIVE``; ``*..._BESTFIT`` takes ``_VECTOR``; ``*..._OUTPUT`` takes
``_INTFOR``; ``*..._PRE_BENDING`` takes ``_LOCAL`` (adds the CID card);
``*..._ONESTEP`` takes ``_TRIA``, ``_QUAD``, ``_QUAD2`` (same cards), while
``_AUTO_CONSTRAINT``, ``_DRAWBEAD``, ``_FRICTION`` and ``_ORTHO`` are keywords
with a card of their own; so is ``*..._UNFLANGING_OUTPUT``.

Field names are the manual's, lower case, with ``/`` as ``_``
(``y1_lcid``, ``al_fe``, ``pid_sid``).
"""

from __future__ import annotations

from ..core.card import Card
from ..core.field import Field
from ..core.registry import register
from .control import Choice, _cf, _ControlKeyword, _text_card
from .control_protocol import _plain


def _text(name: str, width: int = 10) -> Field:
    return Field(name, str, width)


def _file_card(name: str) -> Card:
    return _text_card(name)


class _FormingKeyword(_ControlKeyword):
    """A forming control keyword (several of them may be in one deck)."""

    compare_singleton = False


@register
class ControlFormingAutoNet(_FormingKeyword):
    """``*CONTROL_FORMING_AUTO_NET``: a pair of cards per net (IDNET ... Z, SX, SY, OFFSET)."""

    keyword = "*CONTROL_FORMING_AUTO_NET"
    ROW_CARDS = (_cf("idnet", "itype", "idv", "idp", "x", "y", "z"),
                 _cf("sx", "sy", "offset"))


@register
class ControlFormingAutocheck(_FormingKeyword):
    """``*CONTROL_FORMING_AUTOCHECK`` (one card: ICHECK, IGD, IOFFSET, IOUTPUT, IFSHARP)."""

    keyword = "*CONTROL_FORMING_AUTOCHECK"
    compare_singleton = True
    CARDS = [_cf("icheck", "igd", "ioffset", "ioutput", "ifsharp")]


@register
class ControlFormingAutopositionParameter(_FormingKeyword):
    """``*CONTROL_FORMING_AUTOPOSITION_PARAMETER[_SET][_POSITIVE]``.

    One card per part to position, up to the next keyword. With ``_SET`` PID
    and MPID are part sets. PORDER names the parameter that receives the
    distance (text).
    """

    keyword = "*CONTROL_FORMING_AUTOPOSITION_PARAMETER"
    OPTIONS = ("_SET", "_POSITIVE")
    ROW_CARDS = (Card(*_cf("pid", "cid", "dir", "mpid", "position", "premove", "thick").fields,
                      _text("porder")),)


@register
class ControlFormingBestfit(_FormingKeyword):
    """``*CONTROL_FORMING_BESTFIT[_VECTOR]``: card 1, then the target file name (A80)."""

    keyword = "*CONTROL_FORMING_BESTFIT"
    OPTIONS = ("_VECTOR",)
    compare_singleton = True
    REQUIRED = 2
    CARDS = [_cf("ifit", "nskip", "gaponly", "ifast", "ifset", "nsets", "nsett"),
             _file_card("filename")]


@register
class ControlFormingHomeGap(_FormingKeyword):
    """``*CONTROL_FORMING_HOME_GAP`` (PSIDU, PSIDL, GAP, MVINC, ISTOP)."""

    keyword = "*CONTROL_FORMING_HOME_GAP"
    compare_singleton = True
    CARDS = [_cf("psidu", "psidl", "gap", "mvinc", "istop")]


@register
class ControlFormingInitialThickness(_FormingKeyword):
    """``*CONTROL_FORMING_INITIAL_THICKNESS`` (PID, LCID, X0..Z0, VX..VZ)."""

    keyword = "*CONTROL_FORMING_INITIAL_THICKNESS"
    CARDS = [_cf("pid", "lcid", "x0", "y0", "z0", "vx", "vy", "vz")]


@register
class ControlFormingMaxid(_FormingKeyword):
    """``*CONTROL_FORMING_MAXID`` (PID, MAXIDN, MAXIDE, -, I2DYNAIN)."""

    keyword = "*CONTROL_FORMING_MAXID"
    CARDS = [_cf("pid", "maxidn", "maxide", "unused_c4", "i2dynain")]


@register
class ControlFormingOnestep(_FormingKeyword):
    """``*CONTROL_FORMING_ONESTEP`` (and ``_TRIA``, ``_QUAD``, ``_QUAD2``).

    Card 1a.1 and the file name card 1a.2 (FLATNAME; a blank line for
    OPTION = 7, which is kept).
    """

    keyword = "*CONTROL_FORMING_ONESTEP"
    aliases = ["*CONTROL_FORMING_ONESTEP_TRIA", "*CONTROL_FORMING_ONESTEP_QUAD",
               "*CONTROL_FORMING_ONESTEP_QUAD2"]
    compare_singleton = True
    REQUIRED = 2
    CARDS = [_cf("option", "tsclmax", "autobd", "tsclmin", "epsmax", "unused_c6",
                 "lcsdg", "dmgexp"),
             _file_card("flatname")]


@register
class ControlFormingOnestepAutoConstraint(_FormingKeyword):
    """``*CONTROL_FORMING_ONESTEP_AUTO_CONSTRAINT`` (ICON, NODE1, NODE2, NODE3, PADID, IDRAW)."""

    keyword = "*CONTROL_FORMING_ONESTEP_AUTO_CONSTRAINT"
    compare_singleton = True
    CARDS = [_cf("icon", "node1", "node2", "node3", "padid", "unused_c6", "idraw")]


@register
class ControlFormingOnestepDrawbead(_FormingKeyword):
    """``*CONTROL_FORMING_ONESTEP_DRAWBEAD`` (NDSET, LCID, TH, PERCNT); once per bead."""

    keyword = "*CONTROL_FORMING_ONESTEP_DRAWBEAD"
    CARDS = [_cf("ndset", "lcid", "th", "percnt")]


@register
class ControlFormingOnestepFriction(_FormingKeyword):
    """``*CONTROL_FORMING_ONESTEP_FRICTION`` (NDSET, BDTON, FRICT); once per node set."""

    keyword = "*CONTROL_FORMING_ONESTEP_FRICTION"
    CARDS = [_cf("ndset", "bdton", "frict")]


@register
class ControlFormingOnestepOrtho(_FormingKeyword):
    """``*CONTROL_FORMING_ONESTEP_ORTHO`` (PID, NODE1, NODE2)."""

    keyword = "*CONTROL_FORMING_ONESTEP_ORTHO"
    CARDS = [_cf("pid", "node1", "node2")]


@register
class ControlFormingOutput(_FormingKeyword):
    """``*CONTROL_FORMING_OUTPUT[_INTFOR]``: one card per tooling curve.

    Y1_LCID / Y2_CIDT are distances when positive and, negative, a curve id.
    """

    keyword = "*CONTROL_FORMING_OUTPUT"
    OPTIONS = ("_INTFOR",)
    ROW_CARDS = (_cf("cid", "nout", "tbeg", "tend", "y1_lcid", "y2_cidt", "y3", "y4"),)


@register
class ControlFormingParameterRead(_FormingKeyword):
    """``*CONTROL_FORMING_PARAMETER_READ``: the file name, then one card per parameter."""

    keyword = "*CONTROL_FORMING_PARAMETER_READ"
    CARDS = [_file_card("filename")]
    ROW_CARDS = (Card(_text("parname"), *_cf("method", "line", "begin", "end").fields),)


@register
class ControlFormingPosition(_FormingKeyword):
    """``*CONTROL_FORMING_POSITION``: one card per tool (PID, PREMOVE, TARGET)."""

    keyword = "*CONTROL_FORMING_POSITION"
    ROW_CARDS = (_cf("pid", "premove", "target"),)


@register
class ControlFormingPreBending(_FormingKeyword):
    """``*CONTROL_FORMING_PRE_BENDING[_LOCAL]``; ``_LOCAL`` adds the CID card."""

    keyword = "*CONTROL_FORMING_PRE_BENDING"
    OPTIONS = ("_LOCAL",)
    REQUIRED_BY_OPTION = {"_LOCAL": 1}
    CARDS = [_cf("pset", "radius", "vx", "vy", "vz", "xc", "yc", "zc")]
    OPTION_CARDS = {"_LOCAL": [_cf("cid")]}


@register
class ControlFormingProjection(_FormingKeyword):
    """``*CONTROL_FORMING_PROJECTION`` (PIDB, PIDT, GAP, NRBST, NRTST)."""

    keyword = "*CONTROL_FORMING_PROJECTION"
    compare_singleton = True
    CARDS = [_cf("pidb", "pidt", "gap", "nrbst", "nrtst")]


@register
class ControlFormingRemoveAdaptiveConstraints(_FormingKeyword):
    """``*CONTROL_FORMING_REMOVE_ADAPTIVE_CONSTRAINTS`` (PID)."""

    keyword = "*CONTROL_FORMING_REMOVE_ADAPTIVE_CONSTRAINTS"
    CARDS = [_cf("pid")]


@register
class ControlFormingScrapFall(_FormingKeyword):
    """``*CONTROL_FORMING_SCRAP_FALL``: a list of cards, up to the next keyword.

    Per scrap piece only card 1 (constraint release); per trim steel cards 1, 2
    and 3 (scrap trimming). The two forms mix freely; a set has three cards when
    the first holds ``IDRGD`` (the parent piece the trimming method needs, blank
    for the constraint release method, whose card 1 stops at column 6).
    """

    keyword = "*CONTROL_FORMING_SCRAP_FALL"
    CARD1 = _cf("pid", "vectid", "ndset", "lcid", "depth", "dist", "idrgd", "ifseed")
    CARD2 = _cf("ndbead", "seedx", "seedy", "seedz", "effset", "gap", "ipset", "extend")
    CARD3 = _cf("newid")
    ROW_CARDS = (CARD1,)

    @classmethod
    def row_cards(cls, first, name: str = "") -> tuple:
        if first.get("idrgd") not in (None, 0):
            return (cls.CARD1, cls.CARD2, cls.CARD3)
        return (cls.CARD1,)


@register
class ControlFormingShellToTshell(_FormingKeyword):
    """``*CONTROL_FORMING_SHELL_TO_TSHELL`` (PID, THICK, MIDSF, IDSEGB, IDSEGT)."""

    keyword = "*CONTROL_FORMING_SHELL_TO_TSHELL"
    CARDS = [_cf("pid", "thick", "midsf", "idsegb", "idsegt")]


@register
class ControlFormingStoning(_FormingKeyword):
    """``*CONTROL_FORMING_STONING``: card 1 (ISTONE ... METHOD), card 2 (NODE1 ... V3)."""

    keyword = "*CONTROL_FORMING_STONING"
    REQUIRED = 2
    CARDS = [_cf("istone", "length", "width", "step", "direct", "reverse", "method"),
             _cf("node1", "node2", "sid", "itype", "v1", "v2", "v3")]


@register
class ControlFormingStrainRatioSmooth(_FormingKeyword):
    """``*CONTROL_FORMING_STRAIN_RATIO_SMOOTH`` (DT/CYCLE, WEIGHT)."""

    keyword = "*CONTROL_FORMING_STRAIN_RATIO_SMOOTH"
    compare_singleton = True
    CARDS = [_cf("dt_cycle", "weight")]


@register
class ControlFormingTemplate(_FormingKeyword):
    """``*CONTROL_FORMING_TEMPLATE`` (five cards; deprecated in favour of the autoposition)."""

    keyword = "*CONTROL_FORMING_TEMPLATE"
    REQUIRED = 5
    CARDS = [_cf("idtemp", "blkid", "dieid", "pnch", "bndu", "bndl", "type", "prebd"),
             Card(*_cf("lcss").fields, _text("al_fe"),
                  *_cf("r00", "r45", "r90", "e", "density", "pr").fields),
             _cf("k", "n", "mtyp", "unit", "thick", "gap", "fs"),
             _cf("patern", "vmax", "vx", "vy", "vz", "vid", "amax"),
             _cf("lvlada", "sizeada", "timsada", "d3plt")]


def _move_card(k: int) -> Choice:
    """Move card ``k`` of a tipping set: a rotation (first column 1) or a translation (2)."""
    rotation = Card(Field(f"rot_tran{k}", int, 10),
                    *_cf(f"v{k}1", f"v{k}2", f"v{k}3", f"x0{k}", f"y0{k}", f"z0{k}",
                         f"dista{k}").fields)
    translation = Card(Field(f"rot_tran{k}", int, 10), *_cf(f"dx{k}", f"dy{k}", f"dz{k}").fields)
    return Choice(0, {1: rotation, 2: translation}, rotation)


#: How many moves per set the unit converter and ``MOVE_CARDS`` know by name
#: (the manual sets no limit; a longer set reads and round-trips all the same).
MAX_MOVES = 12


def _point_card(k: int) -> Card:
    """Point card ``k`` (1..6) of the three-point transformation: ``I8, 3E16.0``."""
    return Card(Field(f"p{k}", int, 8), Field(f"x{k}", float, 16), Field(f"y{k}", float, 16),
                Field(f"z{k}", float, 16))


@register
class ControlFormingTipping(_FormingKeyword):
    """``*CONTROL_FORMING_TIPPING``: sets of a tipping card and its move cards.

    Card 1 is ``PID/SID, ITYPE, ISTRAIN, IFSTRSS, NMOVE``; NMOVE move cards
    follow, each a rotation (``ROT/TRAN`` = 1: V11 V12 V13 X01 Y01 Z01 DISTA1)
    or a translation (= 2: DX DY DZ) -- the cards of move ``k`` are named with
    ``k`` in them (``v21``, ``x02``, ``dista2``, ``dx3``) -- or, for NMOVE = -6, six point cards in
    ``I8, 3E16.0`` (``p1 x1 y1 z1`` .. ``p6 x6 y6 z6``).
    """

    keyword = "*CONTROL_FORMING_TIPPING"
    ROW_CARDS = (_cf("pid_sid", "itype", "istrain", "ifstrss", "nmove"),)
    #: Every move card (and the point cards) up to ``MAX_MOVES`` -- not read
    #: from, only so that the field catalogue (units) can see their names.
    MOVE_CARDS = (*(card for k in range(1, MAX_MOVES + 1) for card in _move_card(k).cards),
                  *(_point_card(k) for k in range(1, 7)))

    @classmethod
    def row_cards(cls, first, name: str = "") -> tuple:
        nmove = _plain(first.get("nmove"))
        nmove = nmove if isinstance(nmove, int) else 0
        if nmove == -6:
            return (cls.ROW_CARDS[0], *(_point_card(k) for k in range(1, 7)))
        return (cls.ROW_CARDS[0], *(_move_card(k) for k in range(1, max(nmove, 0) + 1)))


@register
class ControlFormingTravel(_FormingKeyword):
    """``*CONTROL_FORMING_TRAVEL``: one card per tool and phase."""

    keyword = "*CONTROL_FORMING_TRAVEL"
    ROW_CARDS = (_cf("pid", "vid", "travel", "target", "gap", "phase", "follow"),)


@register
class ControlFormingTrimMerge(_FormingKeyword):
    """``*CONTROL_FORMING_TRIM_MERGE`` (IMERGE, GAPM)."""

    keyword = "*CONTROL_FORMING_TRIM_MERGE"
    compare_singleton = True
    CARDS = [_cf("imerge", "gapm")]


@register
class ControlFormingTrimSolidRefinement(_FormingKeyword):
    """``*CONTROL_FORMING_TRIM_SOLID_REFINEMENT`` (IREFINE, ILEVEL)."""

    keyword = "*CONTROL_FORMING_TRIM_SOLID_REFINEMENT"
    compare_singleton = True
    CARDS = [_cf("irefine", "ilevel")]


@register
class ControlFormingTrimming(_FormingKeyword):
    """``*CONTROL_FORMING_TRIMMING`` (PSID, -, ITYP)."""

    keyword = "*CONTROL_FORMING_TRIMMING"
    CARDS = [_cf("psid", "unused_c2", "ityp")]


@register
class ControlFormingUnflanging(_FormingKeyword):
    """``*CONTROL_FORMING_UNFLANGING``: card 1a.1 and card 1a.2 (NB1 ... NDOUTER)."""

    keyword = "*CONTROL_FORMING_UNFLANGING"
    compare_singleton = True
    REQUIRED = 2
    CARDS = [_cf("noption", "dvid", "nunbend", "stfbend", "stfcnt", "iflimit", "dist",
                 "ilinear"),
             _cf("nb1", "nb2", "nb3", "charlen", "ndouter")]


@register
class ControlFormingUnflangingOutput(_FormingKeyword):
    """``*CONTROL_FORMING_UNFLANGING_OUTPUT`` (THMX, THMN, EPSMX)."""

    keyword = "*CONTROL_FORMING_UNFLANGING_OUTPUT"
    compare_singleton = True
    CARDS = [_cf("thmx", "thmn", "epsmx")]


@register
class ControlFormingUser(_FormingKeyword):
    """``*CONTROL_FORMING_USER`` (three cards; deprecated in favour of the autoposition)."""

    keyword = "*CONTROL_FORMING_USER"
    compare_singleton = True
    REQUIRED = 3
    CARDS = [Card(*_cf("blank", "type", "thick", "r00", "r45", "r90").fields,
                  _text("al_fe"), *_cf("unit").fields),
             _cf("lcss", "k", "n", "e", "density", "pr", "fs", "mtype"),
             _cf("patern", "vmax", "amax", "lvlada", "sizeada", "adatims", "d3plt", "gap")]
