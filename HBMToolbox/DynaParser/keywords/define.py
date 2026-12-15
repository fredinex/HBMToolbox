"""The ``*DEFINE_*`` keywords.

Implemented here: ``*DEFINE_CURVE`` (header + (abscissa, ordinate) points),
``*DEFINE_CURVE_FUNCTION`` and ``*DEFINE_FUNCTION`` (function stored verbatim, never
evaluated), ``*DEFINE_COORDINATE_SYSTEM`` / ``_NODES``, ``*DEFINE_TRANSFORMATION``,
``*DEFINE_VECTOR`` and ``*DEFINE_VECTOR_NODES`` (the same vector from coordinates or
from two nodes), ``*DEFINE_STAGED_CONSTRUCTION_PART`` (+ ``_SET``), and the friction
definitions -- ``*DEFINE_FRICTION`` with its per-pair coefficients, plus
``*DEFINE_FRICTION_ORIENTATION`` and ``*DEFINE_FRICTION_SCALING``, which are separate
keywords rather than options of it and each carry their own card.

``*DEFINE_TABLE`` and the rest of the table family live in
:mod:`HBMToolbox.DynaParser.keywords.define_table`.
"""

from __future__ import annotations

import re
import warnings

import numpy as np

from ..core.card import Card
from ..core.field import Field, ParameterRef
from ..core.keyword import Keyword
from ..core.registry import register
from ..core.structured import CardKeyword
from ..core.table import TableBody


def split_titled(name: str, body_lines: list[str], has_title: bool) -> tuple[str | None, list[str]]:
    """Split a block into ``(title, data_lines)`` honouring the ``_TITLE`` option."""
    data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
    if has_title and name.upper().endswith("_TITLE"):
        title = data[0].rstrip() if data else ""
        return title, data[1:]
    return None, data



# One definition per keyword line. The writer gathers consecutive card keywords
# of one name under a single keyword line (CardKeyword.GROUPABLE); here that is
# left only to those whose R16 manual entry says the card repeats --
# *DEFINE_FRICTION_SCALING: "Include as many of Card 1 as desired". The others
# are GROUPABLE = False: the manual says so for the coordinate systems ("The
# keyword can be repeated for each new coordinate system"), shows nothing else
# in its examples, and a *DEFINE_CURVE_SMOOTH line takes one curve only (found
# in use). One keyword per definition is valid input for all of them, gathering
# only where it is allowed. Reading stays lenient: a block that holds several is
# read as several.


@register
class DefineCurveKeyword(Keyword):
    """``*DEFINE_CURVE`` -- a load curve (header card + (abscissa, ordinate) points)."""

    keyword = "*DEFINE_CURVE"
    HAS_TITLE_OPTION = True
    LIST_TRUNCATES_ON_BLANK = True  # point list read to next keyword; a blank truncates it
    compare_collections = {"points": "sequence"}
    HEADER = Card(
        Field("lcid", int, 10),
        Field("sidr", int, 10),
        Field("sfa", float, 10),
        Field("sfo", float, 10),
        Field("offa", float, 10),
        Field("offo", float, 10),
        Field("dattyp", int, 10),
        Field("lcint", int, 10),
    )
    POINT_FIELDS = [Field("a", float, 20), Field("o", float, 20)]

    def __init__(self, name, header, points: TableBody, title=None) -> None:
        super().__init__(name)
        self.header = dict(header)
        self.points = points
        self.title = title

    @property
    def lcid(self) -> object:
        return self.header["lcid"]

    @property
    def abscissa(self) -> np.ndarray:
        return self.points.column("a")

    @property
    def ordinate(self) -> np.ndarray:
        return self.points.column("o")

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        header = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        points = TableBody.parse(cls.POINT_FIELDS, data[1:])
        return cls(name, header, points, title)

    # -- point editing --------------------------------------------------- #

    @property
    def points_list(self) -> list[tuple[float, float]]:
        """The curve points as a list of ``(abscissa, ordinate)`` tuples."""
        return list(zip(self.abscissa.tolist(), self.ordinate.tolist(), strict=True))

    def _set_points(self, abscissa, ordinate) -> None:
        """Replace the point table from parallel abscissa / ordinate sequences."""
        self.points = TableBody.from_columns(
            self.POINT_FIELDS, {"a": list(abscissa), "o": list(ordinate)})

    def set_points(self, points) -> None:
        """Replace all points from an iterable of ``(x, y)`` pairs."""
        pairs = list(points)
        self._set_points([float(x) for x, _ in pairs], [float(y) for _, y in pairs])

    def add_point(self, x: float, y: float) -> None:
        """Append a point ``(x, y)`` to the curve."""
        self._set_points([*self.abscissa.tolist(), float(x)],
                         [*self.ordinate.tolist(), float(y)])

    def insert_point(self, index: int, x: float, y: float) -> None:
        """Insert a point ``(x, y)`` before position ``index``."""
        a, o = self.abscissa.tolist(), self.ordinate.tolist()
        a.insert(index, float(x))
        o.insert(index, float(y))
        self._set_points(a, o)

    def remove_point(self, index: int) -> None:
        """Remove the point at position ``index``."""
        a, o = self.abscissa.tolist(), self.ordinate.tolist()
        del a[index]
        del o[index]
        self._set_points(a, o)

    # -- scaling / offset factors (header card) -------------------------- #

    def scale_x(self, factor: float | None = None) -> object:
        """Get, or (when ``factor`` is given) set, the abscissa scale factor SFA."""
        if factor is not None:
            self.header["sfa"] = float(factor)
        return self.header.get("sfa")

    def scale_y(self, factor: float | None = None) -> object:
        """Get, or (when ``factor`` is given) set, the ordinate scale factor SFO."""
        if factor is not None:
            self.header["sfo"] = float(factor)
        return self.header.get("sfo")

    def offset_x(self, value: float | None = None) -> object:
        """Get, or (when ``value`` is given) set, the abscissa offset OFFA."""
        if value is not None:
            self.header["offa"] = float(value)
        return self.header.get("offa")

    def offset_y(self, value: float | None = None) -> object:
        """Get, or (when ``value`` is given) set, the ordinate offset OFFO."""
        if value is not None:
            self.header["offo"] = float(value)
        return self.header.get("offo")

    def scaled_abscissa(self) -> np.ndarray:
        """The abscissa after applying SFA and OFFA (``sfa * a + offa``; SFA 0.0 = 1.0)."""
        sfa = self.header.get("sfa")
        offa = self.header.get("offa")
        # blank or 0.0 means 1.0, as in LS-DYNA
        sfa = float(sfa) if isinstance(sfa, (int, float)) and sfa else 1.0
        offa = 0.0 if not isinstance(offa, (int, float)) else float(offa)
        return sfa * self.abscissa + offa

    def scaled_ordinate(self) -> np.ndarray:
        """The ordinate after applying SFO and OFFO (``sfo * o + offo``; SFO 0.0 = 1.0)."""
        sfo = self.header.get("sfo")
        offo = self.header.get("offo")
        # blank or 0.0 means 1.0, as in LS-DYNA
        sfo = float(sfo) if isinstance(sfo, (int, float)) and sfo else 1.0
        offo = 0.0 if not isinstance(offo, (int, float)) else float(offo)
        return sfo * self.ordinate + offo

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.HEADER.format(self.header))
        lines.extend(self.points.write())
        return lines


class _FunctionTextKeyword(Keyword):
    """Base for the ``*DEFINE_*`` keywords whose body is a verbatim expression.

    ``*DEFINE_CURVE_FUNCTION`` and ``*DEFINE_FUNCTION`` differ in their header card
    and in what they are *used* as -- a curve evaluated over time, a function called
    by name -- but not in the part that matters to a parser: an expression stored
    exactly as written and never evaluated, out of which the ids it names have to be
    read back with a regex, because no card field holds them.

    LS-DYNA gives both one id space with ``*DEFINE_CURVE`` and ``*DEFINE_TABLE``
    ("functions, tables and load curves may not share common IDs"), so a reference
    found in either text resolves against the same index -- which is what lets
    :meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.dangling_references` check
    an ``LC``, a ``TC`` and a ``FUNC`` reference the same way.

    A subclass states its header card (:data:`HEADER`) and which of its fields
    carries its own id (:data:`ID_FIELD`).
    """

    #: The function text is a sequence of lines.
    compare_collections = {"function_lines": "sequence"}
    #: The header field holding this keyword's own id (subclasses override).
    ID_FIELD = "lcid"
    #: Whether the keyword takes the ``_TITLE`` option (subclasses override).
    HAS_TITLE_OPTION = False

    def __init__(self, name, header, function_lines: list[str], title=None) -> None:
        super().__init__(name)
        self.header = dict(header)
        self.function_lines = list(function_lines)
        self.title = title

    #: A load-curve / table / function reference in the function text: a ``LC``,
    #: ``TC`` or ``FUNC`` prefix immediately followed by a numeric id (``LC601301``)
    #: or a ``&name`` parameter (``LC&HC601301``). The trailing class requires a
    #: digit or ``&`` so ``FUNC`` does not match the word ``FUNCTION`` and so on.
    _REF = re.compile(r"\b(?:LC|TC|FUNC)(&\w+|\d+)\b", re.IGNORECASE)
    #: A ``&name`` parameter reference in the function text. Names follow the
    #: LS-DYNA rule (a letter/underscore then word characters).
    _PARAM_REF = re.compile(r"&([A-Za-z_]\w*)")
    #: A ``SENSORD(n, ...)`` sensor reference: ``n`` (the first argument) is the
    #: ``*SENSOR_DEFINE`` id, a number (``SENSORD(7,...)``) or a ``&name`` parameter.
    _SENSOR_REF = re.compile(r"\bSENSORD\s*\(\s*(&\w+|\d+)", re.IGNORECASE)

    @property
    def function(self) -> str:
        """The function text (joined verbatim, never evaluated)."""
        return "\n".join(self.function_lines)

    @function.setter
    def function(self, value: str) -> None:
        self.function_lines = value.split("\n")

    @property
    def curve_refs(self) -> list[object]:
        """Curve / table / function ids referenced from the function text.

        Recognises the ``LCxxx`` (load curve), ``TCxxx`` (table) and ``FUNCxxx``
        (function) reference forms, each returned as an ``int`` or, for a
        ``&name`` form, a :class:`ParameterRef` -- ready to be resolved through
        the deck's ``*PARAMETER`` table. The function text itself is still stored
        verbatim and never evaluated.
        """
        refs: list[object] = []
        for token in self._REF.findall(self.function):
            if token.startswith("&"):
                refs.append(ParameterRef(name=token[1:], raw=token))
            else:
                refs.append(int(token))
        return refs

    @property
    def parameter_refs(self) -> list[ParameterRef]:
        """Every ``&name`` parameter reference in the function text.

        Covers both free-standing operands (``&gain``) and the parameter inside a
        ``LC&name`` curve reference, so the ``*PARAMETER`` definitions the
        function depends on can be pulled into a reduced deck. The function text
        is stored verbatim and never evaluated.
        """
        return [ParameterRef(name=m.group(1), raw=m.group(0))
                for m in self._PARAM_REF.finditer(self.function)]

    @property
    def sensor_refs(self) -> list[object]:
        """Sensor ids referenced via ``SENSORD(n, ...)`` in the function text.

        Each ``n`` is the id of a ``*SENSOR_DEFINE`` keyword, returned as an
        ``int`` or, for a ``&name`` form, a :class:`ParameterRef` -- ready to be
        resolved through the deck's ``*PARAMETER`` table. The function text is
        still stored verbatim and never evaluated.
        """
        refs: list[object] = []
        for token in self._SENSOR_REF.findall(self.function):
            if token.startswith("&"):
                refs.append(ParameterRef(name=token[1:], raw=token))
            else:
                refs.append(int(token))
        return refs

    #: A ``SENSOR(n)`` control reference: ``n`` is the ``*SENSOR_CONTROL`` id
    #: (``SENSORD(`` is the sensor value and does not match).
    _CONTROL_REF = re.compile(r"\bSENSOR\s*\(\s*(&\w+|\d+)", re.IGNORECASE)

    @property
    def control_refs(self) -> list[object]:
        """``*SENSOR_CONTROL`` ids referenced via ``SENSOR(n)`` in the function text.

        Each ``n`` is an ``int`` or, for a ``&name`` form, a
        :class:`ParameterRef`. The function text itself is never evaluated.
        """
        return [ParameterRef(name=t[1:], raw=t) if t.startswith("&") else int(t)
                for t in self._CONTROL_REF.findall(self.function)]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        header = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        return cls(name, header, data[1:], title)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.HEADER.format(self.header))
        lines.extend(self.function_lines)
        return lines


@register
class DefineCurveFunctionKeyword(_FunctionTextKeyword):
    """``*DEFINE_CURVE_FUNCTION`` -- the function is stored verbatim, not evaluated.

    A load curve whose ordinate is given as an expression instead of as points, so
    it carries a curve id (``LCID``) and the usual scale / offset header, and is
    referenced wherever a ``*DEFINE_CURVE`` would be.
    """

    keyword = "*DEFINE_CURVE_FUNCTION"
    HAS_TITLE_OPTION = True
    ID_FIELD = "lcid"
    HEADER = Card(
        Field("lcid", int, 10),
        Field("sidr", int, 10),
        Field("sfa", float, 10),
        Field("sfo", float, 10),
        Field("offa", float, 10),
        Field("offo", float, 10),
    )

    @property
    def lcid(self) -> object:
        return self.header["lcid"]


@register
class DefineFunctionKeyword(_FunctionTextKeyword):
    """``*DEFINE_FUNCTION`` -- a named function, stored verbatim and never evaluated.

    Card 1 is the function id and a heading; every card after it is the function
    body, kept exactly as written. The id shares one space with ``*DEFINE_CURVE``,
    ``*DEFINE_TABLE`` and ``*DEFINE_CURVE_FUNCTION``, which is why a ``FUNCxxx``
    reference out of a curve function resolves against the same curve index.

    ``*DEFINE_FUNCTION_TABULATED`` is a different card and stays unsupported: this
    class declares no options, so the registry will not resolve that name onto it.

    Examples
    --------
    >>> kw = DefineFunctionKeyword.from_block(
    ...     "*DEFINE_FUNCTION", "*DEFINE_FUNCTION",
    ...     ["       101my force", "f(t)=100.0*t"])
    >>> kw.fid, kw.function
    (101, 'f(t)=100.0*t')
    >>> kw.write()
    ['*DEFINE_FUNCTION', '       101my force', 'f(t)=100.0*t']
    """

    keyword = "*DEFINE_FUNCTION"
    ID_FIELD = "fid"
    HEADER = Card(
        Field("fid", int, 10),
        Field("heading", str, 70),
    )

    @property
    def fid(self) -> object:
        return self.header["fid"]


@register
class DefineCurveSmoothKeyword(CardKeyword):
    """``*DEFINE_CURVE_SMOOTH`` -- a smooth rise / dwell / fall curve from few params.

    Generates a smoothly varying curve (typically a tool velocity) from ``LCID,
    SIDR, DIST, TSTART, TEND, TRISE, VMAX``: it rises over ``TRISE`` from ``TSTART``,
    dwells, then falls back to zero by ``TEND``. Give either ``TEND`` or ``VMAX``;
    the other is computed from the required travel ``DIST``
    (:meth:`tend_and_vmax`). Takes the ``_TITLE`` option, as every ``*DEFINE``
    does unless the manual says otherwise, and its ``LCID`` is a load curve id
    like any ``*DEFINE_CURVE``'s: one id space with curves, tables and
    functions (:attr:`~HBMToolbox.DynaParser.model.graph.ModelGraph.curves`).

    Examples
    --------
    >>> kw = DefineCurveSmoothKeyword.from_block("*DEFINE_CURVE_SMOOTH",
    ...     "*DEFINE_CURVE_SMOOTH",
    ...     ["         9         0     100.0       0.0       0.0      0.01      50.0"])
    >>> kw.lcid, kw.dist, kw.trise
    (9, 100.0, 0.01)
    >>> kw.tend_and_vmax()
    (2.01, 50.0)
    """

    keyword = "*DEFINE_CURVE_SMOOTH"
    HAS_TITLE_OPTION = True
    GROUPABLE = False            # one per keyword line: see the note at the top
    CARDS = [
        Card(
            Field("lcid", int, 10),
            Field("sidr", int, 10),
            Field("dist", float, 10),
            Field("tstart", float, 10),
            Field("tend", float, 10),
            Field("trise", float, 10),
            Field("vmax", float, 10),
        )
    ]

    def tend_and_vmax(self) -> tuple[float, float] | None:
        """``(tend, vmax)``, the one of them left blank worked out from ``DIST``.

        The curve rises from zero to ``VMAX`` over ``TRISE`` after ``TSTART``,
        holds, and falls back to zero over ``TRISE`` ending at ``TEND``; the
        area under it is the travel ``DIST``. Each ramp is symmetric about its
        own midpoint -- the manual does not give its formula, but a ramp that
        is not would make "rise time" ambiguous -- so the two ramps together
        cover ``VMAX * TRISE`` and::

            DIST = VMAX * (TEND - TSTART - TRISE)

        ``None`` when that cannot be answered: neither or both of ``TEND`` and
        ``VMAX`` given (the manual: "input either TEND or VMAX"), a field that
        is a ``&parameter`` rather than a number, or a ``TEND`` that leaves no
        time for the two ramps.
        """
        values = []
        for name in ("dist", "tstart", "tend", "trise", "vmax"):
            value = self.values.get(name)
            if value is None:
                value = 0.0
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return None
            values.append(float(value))
        dist, tstart, tend, trise, vmax = values
        if (tend != 0.0) == (vmax != 0.0):
            return None
        if tend != 0.0:
            span = tend - tstart - trise
            return (tend, dist / span) if span > 0.0 else None
        return tstart + trise + dist / vmax, vmax


@register
class DefineCoordinateSystemKeyword(CardKeyword):
    """``*DEFINE_COORDINATE_SYSTEM`` -- origin + local axes from coordinates."""

    keyword = "*DEFINE_COORDINATE_SYSTEM"
    GROUPABLE = False            # one per keyword line: see the note at the top
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("cid", int, 10),
            Field("xo", float, 10),
            Field("yo", float, 10),
            Field("zo", float, 10),
            Field("xl", float, 10),
            Field("yl", float, 10),
            Field("zl", float, 10),
            Field("cidl", int, 10),
        ),
        Card(
            Field("xp", float, 10),
            Field("yp", float, 10),
            Field("zp", float, 10),
            Field("type", int, 10),
        ),
    ]


@register
class DefineCoordinateNodesKeyword(CardKeyword):
    """``*DEFINE_COORDINATE_NODES`` -- a coordinate system defined by three nodes."""

    keyword = "*DEFINE_COORDINATE_NODES"
    GROUPABLE = False            # one per keyword line: see the note at the top
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("cid", int, 10),
            Field("n1", int, 10),
            Field("n2", int, 10),
            Field("n3", int, 10),
            Field("flag", int, 10),
            Field("dir", str, 10),
            Field("type", int, 10),
        )
    ]


@register
class DefineCoordinateVectorKeyword(CardKeyword):
    """``*DEFINE_COORDINATE_VECTOR`` -- a coordinate system from two vectors.

    The origin is ``(0, 0, 0)``; ``(XX, YX, ZX)`` lies on the local x axis and
    ``(XV, YV, ZV)`` in the local xy plane, so ``z = x * v`` and ``y = z * x``.
    ``NID`` names a node whose rotation the system follows during the run; it
    does not place the system, which stays at the origin.

    Examples
    --------
    >>> kw = DefineCoordinateVectorKeyword.from_block(
    ...     "*DEFINE_COORDINATE_VECTOR", "*DEFINE_COORDINATE_VECTOR",
    ...     ["         3       1.0       0.0       0.0       0.0       1.0       0.0"])
    >>> kw.cid, kw.xx, kw.yv
    (3, 1.0, 1.0)
    """

    keyword = "*DEFINE_COORDINATE_VECTOR"
    GROUPABLE = False            # one per keyword line: see the note at the top
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("cid", int, 10),
            Field("xx", float, 10),
            Field("yx", float, 10),
            Field("zx", float, 10),
            Field("xv", float, 10),
            Field("yv", float, 10),
            Field("zv", float, 10),
            Field("nid", int, 10),
        )
    ]


@register
class DefineVectorKeyword(CardKeyword):
    """``*DEFINE_VECTOR`` -- a vector given as the two points it runs between.

    Tail ``(XT, YT, ZT)`` to head ``(XH, YH, ZH)``; with ``CID`` set, all six are
    read in that local system rather than in the global one, which is why the
    components are not a direction on their own. Several vectors may share one
    keyword block, one card each.

    Examples
    --------
    >>> kw = DefineVectorKeyword.from_block(
    ...     "*DEFINE_VECTOR", "*DEFINE_VECTOR",
    ...     ["         7       0.0       0.0       0.0       0.0       0.0     100.0"])
    >>> kw.vid, kw.zh
    (7, 100.0)
    >>> kw.write()[1]
    '         7       0.0       0.0       0.0       0.0       0.0     100.0'
    """

    keyword = "*DEFINE_VECTOR"
    GROUPABLE = False            # one per keyword line: see the note at the top
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("vid", int, 10),
            Field("xt", float, 10),
            Field("yt", float, 10),
            Field("zt", float, 10),
            Field("xh", float, 10),
            Field("yh", float, 10),
            Field("zh", float, 10),
            Field("cid", int, 10),
        )
    ]


@register
class DefineVectorNodesKeyword(CardKeyword):
    """``*DEFINE_VECTOR_NODES`` -- the same vector, given as two nodal points.

    Tail node to head node, so the vector follows the mesh instead of standing
    at fixed coordinates -- which is what makes it the form that survives a
    morph or a repositioning. It is a separate keyword rather than an option of
    ``*DEFINE_VECTOR``, with its own card, and shares the vector id space.

    Examples
    --------
    >>> kw = DefineVectorNodesKeyword.from_block(
    ...     "*DEFINE_VECTOR_NODES", "*DEFINE_VECTOR_NODES",
    ...     ["         7       101       205"])
    >>> kw.vid, kw.nodet, kw.nodeh
    (7, 101, 205)
    """

    keyword = "*DEFINE_VECTOR_NODES"
    GROUPABLE = False            # one per keyword line: see the note at the top
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("vid", int, 10),
            Field("nodet", int, 10),
            Field("nodeh", int, 10),
        )
    ]


@register
class DefineSdOrientationKeyword(CardKeyword):
    """``*DEFINE_SD_ORIENTATION`` -- the orientation vector of a discrete element.

    ``*ELEMENT_DISCRETE``'s VID names it. ``IOP`` says how the vector follows
    the element (0: it deforms with the nodes, 1: the vector rotates with the
    first node's rigid-body motion) and the vector itself is the fixed
    ``(XT, YT, ZT)`` or, when ``NID1`` and ``NID2`` are given, the line between
    those two nodes. Its id space is its own, apart from ``*DEFINE_VECTOR``.

    Examples
    --------
    >>> kw = DefineSdOrientationKeyword.from_block(
    ...     "*DEFINE_SD_ORIENTATION", "*DEFINE_SD_ORIENTATION",
    ...     ["         4         1       0.0       0.0       1.0       101       205"])
    >>> kw.vid, kw.iop, kw.zt, kw.nid2
    (4, 1, 1.0, 205)
    """

    keyword = "*DEFINE_SD_ORIENTATION"
    GROUPABLE = False            # one per keyword line: see the note at the top
    HAS_TITLE_OPTION = True
    CARDS = [
        Card(
            Field("vid", int, 10),
            Field("iop", int, 10),
            Field("xt", float, 10),
            Field("yt", float, 10),
            Field("zt", float, 10),
            Field("nid1", int, 10),
            Field("nid2", int, 10),
        )
    ]


@register
class DefineStagedConstructionPartKeyword(Keyword):
    """``*DEFINE_STAGED_CONSTRUCTION_PART`` (+ ``_SET``) -- when a part exists.

    One row per part -- per part *set* under the ``_SET`` option -- naming the
    construction stage the part is added at and the stage it is removed at.
    ``STGA = 0`` means it is there from the start and ``STGR = 0`` that it is
    still there at the end, so excavated soil reads as ``0, n`` and new
    construction as ``n, 0``. The stages themselves are
    ``*DEFINE_CONSTRUCTION_STAGES``, which is not modelled here, and LS-DYNA
    turns each row into the ``*LOAD_REMOVE_PART`` / ``*LOAD_GRAVITY_PART`` /
    ``*LOAD_STIFFEN_PART`` trio it is shorthand for.

    Examples
    --------
    >>> kw = DefineStagedConstructionPartKeyword.from_block(
    ...     "*DEFINE_STAGED_CONSTRUCTION_PART", "*DEFINE_STAGED_CONSTRUCTION_PART",
    ...     ["        17         0         3", "        18         3         0"])
    >>> kw.rows.column("pid").tolist(), kw.rows.column("stgr").tolist()
    ([17, 18], [3, 0])
    >>> kw.is_set
    False
    """
    #: One row per part (per part set under ``_SET``); a row is an entity of its own.
    compare_collections = {"rows": "keyed:pid"}
    compare_set_columns = {"pid": "psid"}

    keyword = "*DEFINE_STAGED_CONSTRUCTION_PART"
    aliases = ["*DEFINE_STAGED_CONSTRUCTION_PART_SET"]
    HAS_TITLE_OPTION = True   # enabled in R16; the title is for pre-processing only
    #: The rows run to the next keyword, so a stray blank line truncates them.
    LIST_TRUNCATES_ON_BLANK = True
    FIELDS = [
        Field("pid", int, 10),
        Field("stga", int, 10),
        Field("stgr", int, 10),
    ]

    def __init__(self, name, rows: TableBody, title=None) -> None:
        super().__init__(name)
        self.rows = rows
        self.title = title

    @property
    def is_set(self) -> bool:
        """True for the ``_SET`` option, where ``PID`` is a part-*set* id."""
        return "_SET" in self.name.upper()

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        return cls(name, TableBody.parse(cls.FIELDS, data), title)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.extend(self.rows.write(self.FIELDS))
        return lines


def _translation_matrix(dx: float, dy: float, dz: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = (dx, dy, dz)
    return matrix


def _scale_matrix(sx: float, sy: float, sz: float) -> np.ndarray:
    """Affine 4x4 scaling the global x, y and z by ``sx``, ``sy``, ``sz``.

    A factor of zero is a factor of one: the manual's "If zero, a default of
    unity is set", which is how a card that scales only x leaves y and z alone
    by writing nothing in their columns. Applied by the caller, since a blank
    operand reaches it as 0.0 and that is exactly the case the rule is for.
    """
    matrix = np.eye(4)
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = sx, sy, sz
    return matrix


def _mirror_matrix(point, toward) -> np.ndarray:
    """Affine 4x4 reflecting about a plane, per the ``MIRROR`` option.

    The plane contains ``point`` and has its normal pointing from ``point``
    toward ``toward`` -- two points, not a point and a normal, which is what the
    card gives (A1-A3 and A4-A6). The reflection is the Householder
    ``I - 2nn'`` about that normal, carried off the origin by the offset that
    puts the plane through ``point``.

    Degenerate when the two points coincide: there is no plane then, and the
    identity is the only answer that does not invent one.
    """
    p = np.asarray(point, dtype=np.float64)
    normal = np.asarray(toward, dtype=np.float64) - p
    norm = np.linalg.norm(normal)
    if norm == 0.0:
        return np.eye(4)
    normal = normal / norm
    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3) - 2.0 * np.outer(normal, normal)
    matrix[:3, 3] = 2.0 * float(np.dot(p, normal)) * normal
    return matrix


def _rotation_matrix(axis, point, angle_deg: float) -> np.ndarray:
    """Affine 4x4 rotating ``angle_deg`` about the axis ``axis`` through ``point``."""
    direction = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if norm == 0.0:
        return np.eye(4)
    ux, uy, uz = direction / norm
    theta = np.deg2rad(angle_deg)
    c, s, t = np.cos(theta), np.sin(theta), 1.0 - np.cos(theta)
    rot = np.array([
        [c + ux * ux * t, ux * uy * t - uz * s, ux * uz * t + uy * s],
        [uy * ux * t + uz * s, c + uy * uy * t, uy * uz * t - ux * s],
        [uz * ux * t - uy * s, uz * uy * t + ux * s, c + uz * uz * t],
    ])
    p = np.asarray(point, dtype=np.float64)
    matrix = np.eye(4)
    matrix[:3, :3] = rot
    matrix[:3, 3] = p - rot @ p   # rotate about the point, not the origin
    return matrix


def _triad(origin, along, in_plane) -> np.ndarray | None:
    """The right-handed orthonormal frame of three points, as column vectors.

    ``origin`` is where the frame sits, ``along`` fixes its first axis and
    ``in_plane`` the side the second one leans to; the third is their cross
    product. ``None`` when the three do not span a plane -- two of them
    coincide, or all three are collinear -- since there is no frame then.
    """
    origin = np.asarray(origin, dtype=np.float64)
    e1 = np.asarray(along, dtype=np.float64) - origin
    length = np.linalg.norm(e1)
    if length == 0.0:
        return None
    e1 = e1 / length
    e3 = np.cross(e1, np.asarray(in_plane, dtype=np.float64) - origin)
    length = np.linalg.norm(e3)
    if length == 0.0:
        return None
    e3 = e3 / length
    return np.column_stack((e1, np.cross(e3, e1), e3))


def _pos6p_matrix(source, target) -> np.ndarray | None:
    """Affine 4x4 taking the three points ``source`` onto the three ``target``.

    The ``POS6P`` option. It is a *rigid* placement, so only the first target
    point is reached exactly: the second fixes the direction from it and the
    third the plane they span, and any difference in the distances between the
    two triples is a difference between two triangles that no rotation can take
    out. ``None`` when either triple is degenerate (see :func:`_triad`).
    """
    frame_source = _triad(*source)
    frame_target = _triad(*target)
    if frame_source is None or frame_target is None:
        return None
    rot = frame_target @ frame_source.T
    matrix = np.eye(4)
    matrix[:3, :3] = rot
    matrix[:3, 3] = np.asarray(target[0], dtype=np.float64) - \
        rot @ np.asarray(source[0], dtype=np.float64)
    return matrix


#: An option line: the option name (TRANSL/ROTATE/...) plus up to 7 operands.
_OPTION_CARD = Card(Field("option", str, 10), *[Field(f"a{i}", float, 10) for i in range(1, 8)])
#: The operand fields, in card order -- used to build/compare an entry's state.
_OPTION_FIELDS = tuple(f"a{i}" for i in range(1, 8))


def _resolve_operand(value: object, params) -> float | None:
    """A transform operand as a plain float, or ``None`` if it cannot be one.

    A blank column (``None``) is 0.0, matching what an absent operand always
    meant here. A :class:`~HBMToolbox.DynaParser.core.field.ParameterRef`
    resolves against ``params`` (a
    :class:`~HBMToolbox.DynaParser.params.table.ParameterTable`) when one is
    given; with none, or a name it does not define, or an expression that does
    not evaluate, it cannot be resolved -- returned as ``None`` rather than
    raised, since the caller reports that as one more unsupported option
    instead of refusing the whole transform.
    """
    if value is None:
        return 0.0
    if isinstance(value, ParameterRef):
        if params is None:
            return None
        try:
            value = params.resolve_ref(value)      # keeps a "-&a"'s sign
        except (KeyError, ValueError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


#: The transform options :meth:`DefineTransformationKeyword.matrix` applies, and
#: how many operands each reads -- all of Table 17-61. ``POINT`` is absent
#: because it transforms nothing: it *defines* a point that the options below
#: refer to (see :meth:`DefineTransformationKeyword.points`), and is passed over
#: without a warning. ``MATRIX`` reads no operands, but the two cards that follow
#: it (:attr:`TransformOption.matrix`). POS6N, ROTATE3NA and TRANSL2ND name nodes
#: of the model, which the caller hands in (``matrix(nodes=...)``).
_APPLIED_OPTIONS = {"TRANSL": 3, "ROTATE": 7, "SCALE": 3, "MIRROR": 7, "POS6P": 6,
                    "POS6N": 6, "ROTATE3NA": 4, "TRANSL2ND": 3, "MATRIX": 0}

#: The options the manual allows once per definition ("Only 1 ... option is
#: permitted within a *DEFINE_TRANSFORMATION definition").
_ONCE_ONLY = ("POS6P", "POS6N", "ROTATE3NA", "TRANSL2ND")

#: The two cards after a ``MATRIX`` option: M11..M24, then M31..M44.
_MATRIX_FIELDS = tuple(f"m{r}{c}" for r in range(1, 5) for c in range(1, 5))
_MATRIX_CARDS = (Card(*[Field(name, float, 10) for name in _MATRIX_FIELDS[:8]]),
                 Card(*[Field(name, float, 10) for name in _MATRIX_FIELDS[8:]]))

#: ``POINT``'s operands: the point id, then its three coordinates.
_POINT_OPERANDS = 4


class _OptionNotApplied(Exception):
    """Why one transform option could not be applied.

    Raised by the per-option builders and turned into the one warning
    :meth:`DefineTransformationKeyword.matrix` emits, so that every "not
    applied" message leaves from the same place and points at the same caller.
    """


class TransformOption:
    """One option line of a ``*DEFINE_TRANSFORMATION``: an option keyword and
    its operands (``A1``..``A7``).

    ``TRANSL 10.0 0.0 0.0`` is ``TransformOption("TRANSL", [10.0, 0.0, 0.0])``.
    Both halves are editable -- assign to :attr:`option`, mutate or replace
    :attr:`operands` -- and the change is what the keyword writes out. Mirrors
    :class:`~HBMToolbox.DynaParser.keywords.set.SetOption`: a parsed entry
    remembers its card text and re-emits it unchanged until the option or an
    operand actually differs from what was parsed, so an untouched deck
    round-trips byte for byte in its own column style.

    A card whose option column is blank (a comment or blank line) or whose
    operands are not numbers is kept as written via :meth:`verbatim` rather
    than raising -- the block still exports exactly as it was read, and the
    entry names no option, so :meth:`DefineTransformationKeyword.matrix`
    passes over it.
    """

    #: An entry whose card could not be read as ``OPTION A1..A7`` carries this
    #: as its option and is passed through on write.
    UNPARSED = ""

    def __init__(self, option: str, operands=(), source: list[str] | None = None,
                 matrix=None) -> None:
        self.option = option
        #: Up to seven operand values, editable in place: ``float``, ``None``
        #: (blank), or a :class:`~HBMToolbox.DynaParser.core.field.ParameterRef`.
        self.operands: list[object] = list(operands)
        #: A ``MATRIX`` option's sixteen values M11..M44, row by row, from the
        #: two cards that follow it; ``None`` for every other option.
        self.matrix: list[object] | None = None if matrix is None else list(matrix)
        self._source = list(source) if source is not None else None
        self._parsed = self._state() if self._source is not None else None

    @classmethod
    def verbatim(cls, line: str) -> TransformOption:
        """An entry for a card that does not parse: carried through untouched."""
        return cls(cls.UNPARSED, (), source=[line])

    @property
    def option(self) -> str:
        """The option keyword (``TRANSL`` / ``ROTATE`` / ``SCALE`` / ...), uppercased."""
        return self._option

    @option.setter
    def option(self, value: str) -> None:
        self._option = str(value).strip().upper()

    def _state(self):
        return (self._option, tuple(self.operands),
                None if self.matrix is None else tuple(self.matrix))

    # -- reads and writes as a mapping over "option" / "a1".."a7" -----------
    #
    # Which is how the unit converter reaches an operand at all (it looks for
    # the mappings a keyword holds; see ``Tools.units.convert._value_dicts``).
    # ``a1..a7`` are declared ``REVIEW`` in its catalog, since what an operand
    # *means* depends on :attr:`option`, so today it only ever reports one --
    # but the write half is here rather than left to fail later, because a
    # half-mapping raises deep inside the converter the day a dimension *is*
    # established for one of them.

    def __getitem__(self, key: str):
        if key == "option":
            return self._option
        if key in _MATRIX_FIELDS and self.matrix is not None:
            return self.matrix[_MATRIX_FIELDS.index(key)]
        if key in _OPTION_FIELDS:
            index = _OPTION_FIELDS.index(key)
            return self.operands[index] if index < len(self.operands) else None
        raise KeyError(key)

    def __setitem__(self, key: str, value) -> None:
        if key == "option":
            self.option = value
            return
        if key in _MATRIX_FIELDS and self.matrix is not None:
            self.matrix[_MATRIX_FIELDS.index(key)] = value
            return
        if key not in _OPTION_FIELDS:
            raise KeyError(key)
        index = _OPTION_FIELDS.index(key)
        if index >= len(self.operands):       # a card written short of this one
            self.operands.extend([None] * (index + 1 - len(self.operands)))
        self.operands[index] = value

    def get(self, key: str, default=None):
        try:
            value = self[key]
        except KeyError:
            return default
        return default if value is None or value == "" else value

    def keys(self):
        if self.matrix is not None:
            return ("option", *_OPTION_FIELDS, *_MATRIX_FIELDS)
        return ("option", *_OPTION_FIELDS)

    def write(self) -> list[str]:
        """The card line for this entry: as parsed if untouched, else rendered."""
        if self._source is not None and self._state() == self._parsed:
            return list(self._source)
        if not self._option:                      # nothing left to render it from
            return list(self._source or ())
        values = {"option": self._option}
        values.update({name: (self.operands[i] if i < len(self.operands) else None)
                       for i, name in enumerate(_OPTION_FIELDS)})
        lines = [_OPTION_CARD.format(values).rstrip()]
        if self.matrix is not None:
            values = dict(zip(_MATRIX_FIELDS, self.matrix, strict=True))
            lines.extend(card.format(values).rstrip() for card in _MATRIX_CARDS)
        return lines

    def __eq__(self, other) -> bool:
        if isinstance(other, TransformOption):
            return self._state() == other._state()
        return NotImplemented

    __hash__ = None      # mutable: not hashable

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"TransformOption({self._option!r}, {self.operands!r})"


@register
class DefineTransformationKeyword(Keyword):
    """``*DEFINE_TRANSFORMATION`` -- TRANID + transform option lines.

    :attr:`transforms` is a list of editable :class:`TransformOption` entries
    (see there for the round-trip contract). :meth:`matrix` composes every
    option of the manual's Table 17-61 into a single 4x4 affine transform used by
    ``*INCLUDE_TRANSFORM``; the three that name nodes of the model (``POS6N``,
    ``ROTATE3NA``, ``TRANSL2ND``) need the caller to look them up, and warn
    without that.

    ``POINT`` defines a location local to this definition rather than
    transforming anything, and :meth:`points` reads those off; ``ROTATE``'s
    two-POINT form and ``POS6P`` refer to them. What a referring option sees is
    not the card's coordinates but where the options above *it* have carried
    them, which is the manual's rule -- see :meth:`matrix`.

    A reflecting transform -- ``MIRROR``, or a ``SCALE`` with an odd number of
    negative factors -- is applied to the geometry and to nothing else. Element
    connectivity is left exactly as the file wrote it, which is both what makes
    the per-file write-back exact (the affine inverts; a re-ordering would have
    to be undone as well) and what the deck actually says. The consequence is
    real and worth knowing: solid elements of a mirrored include come out with
    their nodes in the opposite orientation, which is the negative volume
    LS-DYNA terminates on. It is not silent --
    :class:`~HBMToolbox.Tools.quality.MeshQuality` measures it as an inverted
    element -- and the manual, which recommends ``MIRROR`` over a negative
    ``SCALE`` for mirroring, does not say the solver re-orders anything either.
    """
    #: The options are applied in order; an inserted option is one difference.
    compare_collections = {"transforms": "sequence"}

    keyword = "*DEFINE_TRANSFORMATION"
    HAS_TITLE_OPTION = True
    HEADER = Card(Field("tranid", int, 10))
    #: Alias of the module-level option-card layout, kept as a class attribute
    #: so introspection that walks a keyword's declared ``Card``\ s (e.g.
    #: :func:`HBMToolbox.Tools.units.catalog.keyword_fields`) still finds A1..A7.
    OPTION_CARD = _OPTION_CARD
    #: The two cards a ``MATRIX`` option carries, declared for the same reason.
    MATRIX_CARDS = _MATRIX_CARDS

    def __init__(self, name, header, transforms: list[TransformOption], title=None) -> None:
        super().__init__(name)
        self.header = dict(header)
        self.transforms = list(transforms)
        self.title = title

    @property
    def tranid(self) -> object:
        return self.header.get("tranid")

    def points(self, params=None) -> dict[int, np.ndarray]:
        """The ``POINT`` options of this definition as ``{id: [x, y, z]}``.

        ``POINT A1, A2, A3, A4`` defines point ``A1`` at ``A2/A3/A4``. It
        transforms nothing; it names a location that ``ROTATE``'s two-POINT form
        and ``POS6P`` refer to, and the id is local to this one
        ``*DEFINE_TRANSFORMATION`` -- not a node, and not shared with another
        definition. Where the card stands does not matter: a point may be
        defined below the option that uses it, because what moves it is fixed by
        the *referring* card rather than by its own position (see :meth:`matrix`).

        The coordinates come back exactly as the card writes them, which is why
        this is not the whole answer for a referring option -- :meth:`matrix`
        moves them first. A card whose id is zero or blank, or whose operands do
        not resolve (an unresolved ``*PARAMETER``), defines nothing and warns;
        the reference to it then warns in its turn.
        """
        points: dict[int, np.ndarray] = {}
        for entry in self.transforms:
            if entry.option != "POINT":
                continue
            padded = entry.operands + [None] * (_POINT_OPERANDS - len(entry.operands))
            a = [_resolve_operand(v, params) for v in padded[:_POINT_OPERANDS]]
            if any(v is None for v in a):
                warnings.warn(
                    f"*DEFINE_TRANSFORMATION {self.tranid}: a POINT operand could "
                    "not be resolved (an unresolved *PARAMETER reference, or a "
                    "non-numeric value); the point is not defined",
                    stacklevel=3,
                )
                continue
            pid = int(round(a[0]))
            if pid == 0:
                warnings.warn(
                    f"*DEFINE_TRANSFORMATION {self.tranid}: a POINT card carries "
                    "no id (A1 is zero or blank); the point is not defined",
                    stacklevel=3,
                )
                continue
            if pid in points:
                warnings.warn(
                    f"*DEFINE_TRANSFORMATION {self.tranid}: POINT {pid} is defined "
                    "more than once; the last definition is the one used",
                    stacklevel=3,
                )
            points[pid] = np.array(a[1:4], dtype=np.float64)
        return points

    def _placed(self, ids, points, above, option) -> list[np.ndarray]:
        """The POINTs ``ids`` name, moved to where the referring card sees them.

        A reference resolves against :meth:`points` and is then carried by
        ``above`` -- the transform composed from *every* option above the
        referring card, which is what the manual prescribes (Manual Vol. I R16,
        Table 17-61) and the reason a point cannot be placed once and looked up
        afterwards: the same POINT referred to from two cards is two locations.
        """
        placed = []
        for value in ids:
            pid = int(round(value))
            raw = points.get(pid)
            if raw is None:
                raise _OptionNotApplied(
                    f"{option} refers to POINT {pid}, which this definition does "
                    "not define; the option is not applied")
            placed.append((above @ np.append(raw, 1.0))[:3])
        return placed

    def _node_step(self, option: str, a: list[float], nodes) -> np.ndarray:
        """The 4x4 of an option that names nodes of the model (Table 17-61).

        The nodes are taken where the model defines them, not carried by the
        options above the card the way a ``POINT`` is: the manual says that of
        POINTs and not of nodes, and these options exist to position by absolute
        locations in the model.
        """
        count = {"POS6N": 6, "ROTATE3NA": 3, "TRANSL2ND": 2}[option]
        wanted = [int(round(v)) for v in a[:count]]
        if nodes is None:
            raise _OptionNotApplied(
                f"{option} names nodes of the model, which were not given; the "
                "option is not applied")
        try:
            xyz = np.asarray(nodes(wanted), dtype=np.float64).reshape(count, 3)
        except LookupError as reason:
            raise _OptionNotApplied(f"{option}: {reason}; the option is not "
                                    "applied") from None
        if option == "POS6N":
            step = _pos6p_matrix(xyz[:3], xyz[3:])
            if step is None:
                raise _OptionNotApplied(
                    f"{option} names a degenerate triple of nodes (two coincide, or "
                    "all three are collinear); the option is not applied")
            return step
        direction = xyz[1] - xyz[0]
        length = float(np.linalg.norm(direction))
        if length == 0.0:
            raise _OptionNotApplied(
                f"{option} names two nodes at the same location, which give no "
                "direction; the option is not applied")
        if option == "ROTATE3NA":
            # "The axis of rotation is defined by a vector going from the node with
            # ID a1 to the node with ID a2 and passing through the node with ID a3"
            return _rotation_matrix(direction, xyz[2], a[3])
        # TRANSL2ND: "If a3 is set to zero, then the distance between nodes a1 and
        # a2 is used directly for the translation."
        shift = direction if a[2] == 0.0 else direction / length * a[2]
        return _translation_matrix(*shift)

    def _step(self, option: str, a: list[float], points, above,
              nodes=None) -> np.ndarray:
        """The 4x4 of one option line, or raise :class:`_OptionNotApplied`.

        ``a`` holds the operands already resolved to floats, ``points`` the
        definition's :meth:`points` and ``above`` the transform composed from the
        options above this card -- which is what places the POINTs it refers to.
        """
        if option == "TRANSL":
            return _translation_matrix(a[0], a[1], a[2])
        if option in ("POS6N", "ROTATE3NA", "TRANSL2ND"):
            return self._node_step(option, a, nodes)
        if option == "SCALE":
            # Zero means unity here, so a card scaling only x can leave the
            # other two columns blank -- see :func:`_scale_matrix`.
            return _scale_matrix(*(1.0 if v == 0.0 else v for v in a[:3]))
        if option == "MIRROR":
            # A7 asks for the *coordinate system* to be reflected as well
            # (the mirrored local system turning left-handed). That is not a
            # property of this point transform -- a plane reflection moves a
            # point to the same place either way -- so it is read and left
            # to whatever applies local systems.
            return _mirror_matrix(a[0:3], a[3:6])
        if option == "POS6P":
            # A1..A3 are three POINTs on the part, A4..A6 the three they are to
            # land on (Manual Vol. I R16, Table 17-61).
            step = _pos6p_matrix(self._placed(a[0:3], points, above, option),
                                 self._placed(a[3:6], points, above, option))
            if step is None:
                raise _OptionNotApplied(
                    f"{option} names a degenerate triple of POINTs (two coincide, "
                    "or all three are collinear), which fixes no placement; the "
                    "option is not applied")
            return step
        # ROTATE. "If a4 through a7 are zero, then a1 and a2 are the IDs of two
        # POINTs, and a3 defines the rotation angle" (Manual Vol. I R16, Table
        # 17-61): the axis is the line through the two points. Read as the axis
        # form -- axis A1..A3, point A4..A6, angle A7 -- that card composed a
        # rotation of A7 = 0 degrees, which is nothing at all.
        if any(v != 0.0 for v in a[3:7]):
            return _rotation_matrix(a[0:3], a[3:6], a[6])
        first, second = self._placed(a[0:2], points, above, option)
        if np.array_equal(first, second):
            raise _OptionNotApplied(
                f"{option} names two POINTs at the same location, so they define "
                "no axis; the option is not applied")
        return _rotation_matrix(second - first, first, a[2])

    def matrix(self, params=None, nodes=None) -> np.ndarray:
        """Compose the option lines into a 4x4 affine matrix (identity if none).

        A point ``p`` is transformed as ``matrix @ [x, y, z, 1]``. Options are
        applied top to bottom -- each one onto the matrix built from those above
        it, so the order they stand in is part of what they mean (the manual's
        own advice is to scale first, then rotate, then translate). ``params``
        (a
        :class:`~HBMToolbox.DynaParser.params.table.ParameterTable`, typically
        ``deck.parameters``) resolves an operand written as a ``*PARAMETER``
        reference; without one, or when resolution fails, that option is left
        out of the affine and warned about -- the same treatment as an
        unsupported option, not a crash.

        An option that refers to a ``POINT`` -- ``ROTATE`` in its two-POINT form,
        or ``POS6P`` -- sees that point where the options *above its own card*
        have put it, not where :meth:`points` reads it off the card. That is the
        manual's rule and it is why this is a pass with a state rather than a
        table lookup: one POINT referred to from two cards is two locations.

        ``nodes`` looks up the nodes ``POS6N``, ``ROTATE3NA`` and ``TRANSL2ND``
        name: a callable taking a list of node ids and returning their ``(n, 3)``
        coordinates, raising :class:`LookupError` (with the reason) for one it
        cannot give. Without it those options are not applied, and warn.
        ``MATRIX`` is taken as the manual writes it -- a node transforms as the
        row ``(x, y, z, 1) M`` -- so it composes here as ``M`` transposed.
        """
        points = self.points(params)
        result = np.eye(4)
        seen: set[str] = set()
        for entry in self.transforms:
            option = entry.option
            if not option:
                continue                          # verbatim: nothing to apply
            if option == "POINT":
                continue                          # a definition; see points()
            if option in _ONCE_ONLY:
                if option in seen:
                    warnings.warn(
                        f"*DEFINE_TRANSFORMATION {self.tranid}: a second {option}; "
                        "the manual permits one per definition and LS-DYNA stops on "
                        "more -- only the first is applied", stacklevel=2)
                    continue
                seen.add(option)
            if option == "MATRIX":
                step = self._matrix_step(entry, params)
                if step is not None:
                    result = step @ result
                continue
            needed = _APPLIED_OPTIONS.get(option)
            if needed is None:
                warnings.warn(
                    f"*DEFINE_TRANSFORMATION {self.tranid}: transform option "
                    f"{option!r} is not applied (applied: "
                    f"{'/'.join(sorted(_APPLIED_OPTIONS))})",
                    stacklevel=2,
                )
                continue
            padded = entry.operands + [None] * (needed - len(entry.operands))
            a = [_resolve_operand(v, params) for v in padded[:needed]]
            if any(v is None for v in a):
                warnings.warn(
                    f"*DEFINE_TRANSFORMATION {self.tranid}: a {option} operand "
                    "could not be resolved (an unresolved *PARAMETER reference, "
                    "or a non-numeric value); the option is not applied",
                    stacklevel=2,
                )
                continue
            try:
                step = self._step(option, a, points, result, nodes)
            except _OptionNotApplied as reason:
                warnings.warn(
                    f"*DEFINE_TRANSFORMATION {self.tranid}: {reason}", stacklevel=2)
                continue
            result = step @ result
        return result

    def _matrix_step(self, entry: TransformOption, params) -> np.ndarray | None:
        """A ``MATRIX`` option's 4x4 for column vectors, or ``None`` (warned)."""
        values = entry.matrix or []
        m = [_resolve_operand(v, params) for v in values]
        if len(m) != 16 or any(v is None for v in m):
            warnings.warn(
                f"*DEFINE_TRANSFORMATION {self.tranid}: a MATRIX without its two "
                "cards of M11..M44, or with a value that does not resolve; the "
                "option is not applied", stacklevel=3)
            return None
        row = np.array(m, dtype=np.float64).reshape(4, 4)
        # The last column (M14, M24, M34, M44) is the projective part: "in most
        # cases M14 = M24 = M34 = 0 and M44 = 1.0". A blank M44 is read as that
        # 1 -- a zero there is no transform at all -- and anything else is not an
        # affine map of the geometry, so it is not applied rather than guessed at.
        if np.any(row[:3, 3] != 0.0) or row[3, 3] not in (0.0, 1.0):
            warnings.warn(
                f"*DEFINE_TRANSFORMATION {self.tranid}: a MATRIX with a projective "
                "part (M14, M24, M34 not zero, or M44 not 1) is not an affine "
                "transform of the geometry; the option is not applied", stacklevel=3)
            return None
        row[3, 3] = 1.0
        return row.T

    @classmethod
    def _parse_option_line(cls, line: str) -> TransformOption:
        if not line.strip() or line.lstrip().startswith("$"):
            return TransformOption.verbatim(line)
        try:
            values = _OPTION_CARD.parse(line)
        except ValueError as exc:
            warnings.warn(
                f"*DEFINE_TRANSFORMATION: could not read transform card "
                f"{line!r} ({exc}); it is carried through unread",
                stacklevel=2,
            )
            return TransformOption.verbatim(line)
        option = (values.get("option") or "").strip()
        if not option:                            # a blank option column
            return TransformOption.verbatim(line)
        operands = [values.get(name) for name in _OPTION_FIELDS]
        return TransformOption(option, operands, source=[line])

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = split_titled(name, body_lines, cls.HAS_TITLE_OPTION)
        header = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        transforms: list[TransformOption] = []
        lines = data[1:]
        k = 0
        while k < len(lines):
            entry = cls._parse_option_line(lines[k])
            k += 1
            if entry.option == "MATRIX":
                # Cards 3 and 4 belong to the option, not to the option list:
                # read as option lines they were two unknown options.
                consumed, cards = [], []
                while k < len(lines) and len(cards) < 2:
                    line = lines[k]
                    consumed.append(line)
                    k += 1
                    if line.strip() and not line.lstrip().startswith("$"):
                        cards.append(line)
                values: list[object] = []
                for layout, card in zip(_MATRIX_CARDS, cards, strict=False):
                    try:
                        parsed = layout.parse(card)
                    except ValueError:
                        parsed = {}
                    values.extend(parsed.get(name) for name in
                                  (field.name for field in layout.fields))
                entry = TransformOption("MATRIX", entry.operands,
                                        source=entry.write() + consumed,
                                        matrix=values if len(cards) == 2 else None)
            transforms.append(entry)
        return cls(name, header, transforms, title)

    def write(self) -> list[str]:
        lines = [self.name]
        if self.title is not None:
            lines.append(self.title)
        lines.append(self.HEADER.format(self.header))
        for entry in self.transforms:
            lines.extend(entry.write())
        return lines


@register
class DefineFrictionKeyword(Keyword):
    """``*DEFINE_FRICTION`` -- a friction coefficient table for contact.

    Header card 1 gives the table id and the default coefficients (FS_D, FD_D,
    DC_D, VC_D, ICNEP); each following card is one part(-set) pair with its own
    coefficients (PIDi, PIDj, FSij, FDij, DCij, VCij) and the two part-type flags
    (PTYPEi / PTYPEj, e.g. ``PART`` or ``PSET``). The pair list is read up to the
    next keyword and kept as ``pairs`` (a list of ``{field: value}`` dicts).

    The flags are not decoration: ``PSET`` makes the id beside them a
    ``*SET_PART`` id rather than a part id, per card, so one definition may name
    a part on one line and a part set on the next. ``model/ids.py`` resolves the
    two columns row by row for that reason -- a renumber that took them all for
    parts wrote a part's new id into a field naming a set.
    """
    #: Pairs are records whose order has no stated meaning (a later pair may override an
    #: earlier one); compared by position until that is known.
    compare_collections = {"pairs": "position"}

    keyword = "*DEFINE_FRICTION"
    HEADER = Card(
        Field("id", int, 10), Field("fs_d", float, 10), Field("fd_d", float, 10),
        Field("dc_d", float, 10), Field("vc_d", float, 10), Field("icnep", int, 10))
    PAIR = Card(
        Field("pidi", int, 10), Field("pidj", int, 10), Field("fsij", float, 10),
        Field("fdij", float, 10), Field("dcij", float, 10), Field("vcij", float, 10),
        Field("ptypei", str, 10), Field("ptypej", str, 10))

    def __init__(self, name, header, pairs) -> None:
        super().__init__(name)
        self.header = dict(header)
        self.pairs = [dict(pair) for pair in pairs]

    @property
    def id(self) -> object:
        return self.header.get("id")

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        header = cls.HEADER.parse(data[0]) if data else cls.HEADER.parse("")
        pairs = [cls.PAIR.parse(line) for line in data[1:]]
        return cls(name, header, pairs)

    def write(self) -> list[str]:
        lines = [self.name, self.HEADER.format(self.header)]
        lines.extend(self.PAIR.format(pair) for pair in self.pairs)
        return lines


@register
class DefineFrictionOrientationKeyword(CardKeyword):
    """``*DEFINE_FRICTION_ORIENTATION`` -- friction that depends on direction.

    For one part: ``LCID`` gives the coefficient against the angle (in degrees)
    to the vector ``(V1, V2, V3)``, which fixes the zero-degree direction, and
    ``LCIDP`` scales that coefficient with contact pressure. Both curves are
    used as given -- LS-DYNA does not extrapolate either beyond its last point
    -- so the range they cover is part of the definition.

    Written for sheet-metal forming (the rolling direction of a blank), and only
    read by the ``*CONTACT_FORMING_ONE_WAY_SURFACE_TO_SURFACE`` family, which is
    why the vector doubles as the direction the elements are re-oriented to.

    Examples
    --------
    >>> kw = DefineFrictionOrientationKeyword.from_block(
    ...     "*DEFINE_FRICTION_ORIENTATION", "*DEFINE_FRICTION_ORIENTATION",
    ...     ["         1        15        16       1.0       0.0       0.0"])
    >>> kw.pid, kw.lcid, kw.lcidp, kw.v1
    (1, 15, 16, 1.0)
    """

    keyword = "*DEFINE_FRICTION_ORIENTATION"
    identity_fields = ("pid",)           # one orientation per part
    GROUPABLE = False            # one per keyword line: see the note at the top
    CARDS = [
        Card(
            Field("pid", int, 10),
            Field("lcid", int, 10),
            Field("lcidp", int, 10),
            Field("v1", float, 10),
            Field("v2", float, 10),
            Field("v3", float, 10),
        )
    ]


@register
class DefineFrictionScalingKeyword(CardKeyword):
    """``*DEFINE_FRICTION_SCALING`` -- a friction scale factor per side of a shell.

    A fabric or a coated sheet has a different coefficient on each face, and a
    segment's two faces are told apart by the right-hand rule over its node
    order: ``SCALEI`` scales the inner, ``SCALEO`` the outer. The factors apply
    after the Coulomb coefficient has been worked out, so they compose with
    every other way of defining friction rather than replacing one; ``CID`` and
    ``PSID`` narrow them to one contact interface or to the parts of one set.
    Several definitions may share a keyword block, one card each.

    ``CID`` and ``PSID`` are read as ids, which is what they are -- a contact id
    and a part-set id -- although the manual's type row prints them as reals
    beside ``SCALEI`` and ``SCALEO``. ``FSID`` names the definition for output
    messages only.

    Examples
    --------
    >>> kw = DefineFrictionScalingKeyword.from_block(
    ...     "*DEFINE_FRICTION_SCALING", "*DEFINE_FRICTION_SCALING",
    ...     ["         3         0        12       1.0       0.6"])
    >>> kw.fsid, kw.psid, kw.scalei, kw.scaleo
    (3, 12, 1.0, 0.6)
    """

    keyword = "*DEFINE_FRICTION_SCALING"
    CARDS = [
        Card(
            Field("fsid", int, 10),
            Field("cid", int, 10),
            Field("psid", int, 10),
            Field("scalei", float, 10),
            Field("scaleo", float, 10),
        )
    ]


@register
class DefineElementDeathKeyword(CardKeyword):
    """``*DEFINE_ELEMENT_DEATH_{SOLID,SHELL,BEAM,THICK_SHELL}`` (+ ``_SET``) --
    remove an element, or the elements of a set, at a time.

    Card: ``EID`` (``SID`` under ``_SET``), ``TIME``, ``BOXID`` / ``INOUT`` (only
    the elements inside or outside a box), ``IDGRP`` (a group failing
    together), ``CID`` (the box's system) and ``PERCENT`` (of the group).
    Several definitions may share one block.
    """

    keyword = "*DEFINE_ELEMENT_DEATH_SOLID"
    aliases = [f"*DEFINE_ELEMENT_DEATH_{kind}{set_}"
               for kind in ("SOLID", "SHELL", "BEAM", "THICK_SHELL")
               for set_ in ("", "_SET")][1:]
    identity_fields = ()
    GROUPABLE = False
    CARDS = [Card(Field("eid", int, 10), Field("time", float, 10),
                  Field("boxid", int, 10), Field("inout", int, 10),
                  Field("idgrp", int, 10), Field("cid", int, 10),
                  Field("percent", float, 10))]

    @property
    def is_set(self) -> bool:
        """True when ``EID`` is a set id (the ``_SET`` option)."""
        return self.name.upper().endswith("_SET")
