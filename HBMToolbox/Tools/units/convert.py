"""Convert a whole deck from one unit system to another.

The arithmetic is :mod:`~HBMToolbox.Tools.units.dimension` and the knowledge
is :mod:`~HBMToolbox.Tools.units.catalog`; what is left -- and what this
module is -- is walking a model and applying the second through the first
without quietly getting anything wrong.

Four things make that more than a loop over fields:

**Load curves.** A curve is two columns of raw numbers whose meaning lives in
the field that points at them, so curves are converted from their *uses*. A
curve reached from a field the catalog does not classify is left alone and
reported; one reached from two fields that disagree is a conflict, reported
and left alone, because there is no factor that satisfies both.

**Parameters.** ``&name`` in a dimensional field means the number is in a
``*PARAMETER`` card, so the parameter is what has to be converted -- once,
and only if every field using it agrees on a dimension. An expression
parameter is never rewritten: it is arithmetic over other parameters, and
scaling it as well as its inputs would convert twice.

**Unit-transformed includes.** ``*INCLUDE_TRANSFORM`` carries FCTMAS / FCTTIM
/ FCTLEN, which is LS-DYNA's own unit conversion: the file's numbers are in
*its* units and are scaled on the way in. Converting such a file's contents
would then convert them twice, so what changes for those includes is the
factors -- exactly the fields that exist for it -- and their contents are
left as they are. This is the library's position on those factors, not just
this module's: the reader does not apply them either, and
``deck.validate()`` reports every marker that carries them, so a deck holding
a file in another system answers ``complete`` as False.

**Everything the catalog does not claim.** An unclassified field, a keyword
with no entry, a value marked for review: each is left as it stands and
recorded. A conversion report that says "clean" about a deck it only half
understood is the one failure mode this must not have, which is why the
report answers :attr:`~UnitConversionReport.ok` and
:attr:`~HBMToolbox.Tools.report.CheckReport.complete` separately.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools.units import convert_deck

    deck = read("model.k")
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    print(report.summary())
    deck.write_structured("converted/")
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ...DynaParser.core.field import ParameterRef
from ...DynaParser.core.table import TableBody
from ..report import CheckReport
from .catalog import (
    CURVE_USES,
    FIELD_DIMENSIONS,
    FROM_USE,
    REVIEW,
    dimensional_fields,
)
from .dimension import Dimension, UnitSystem, system

__all__ = ["CurveSite", "UnitConversionReport", "UnitConverter", "convert_deck"]

#: Why something was left alone, as the phrase the report groups by.
_UNCLASSIFIED = "field not in the dimension catalog"
_NO_KEYWORD = "keyword not in the dimension catalog"
_REVIEW = "dimension not established -- check by hand"
_UNRESOLVED_CURVE = "curve used by a field the catalog does not classify"
_UNUSED_CURVE = "curve referenced by nothing, so its axes are unknown"
#: A nest of tables (``*DEFINE_TABLE_3D`` / ``_{X}D`` / ``_COMPACT``) whose
#: levels the referencing field does not state for that depth -- see
#: :attr:`~.catalog.CurveUse.nested`. Converting the levels this knows and not
#: the rest would leave one table half in each system, so none of it moves.
_MULTIDIM_TABLE = ("a multi-dimensional table -- the referencing field does not "
                   "state what each of its levels holds")
#: A nest whose shape is not the one its referencing field's depth implies: a
#: ``_3D`` row naming a curve instead of a table, or a table where the nest
#: has already bottomed out.
_MALFORMED_NEST = "a table nest whose levels do not match its dimension"
_UNRESOLVED_MODEL = "the model does not settle the dimension"
_TRANSFORMED = "inside a unit-transformed *INCLUDE_TRANSFORM"
#: A keyword the reader does not support: kept as text and written back as it
#: was read, so its velocities, times or curves stay in the source units.
_UNSUPPORTED = "keyword the reader keeps as text -- its numbers are left in the source units"
#: A *COMMENT block. Not a gap in the catalog -- there is nothing to classify,
#: because LS-DYNA does not act on the block and neither does the conversion.
#: It is named so that a thickness inside a commented-out card, or a note
#: stating the model's units, is not left to be discovered after uncommenting.
_COMMENTED_OUT = "commented out -- its numbers are left in the source units"
_VERBATIM_POSITION = ("a stored position the reader could not model -- its centroids "
                      "are left in the source units")
#: An integer expression that nothing under it moved: the factor is a real,
#: and the product would be rounded back to something that is not it.
_INTEGER_EXPRESSION = ("an integer *PARAMETER_EXPRESSION that no converted "
                       "parameter reaches, so {where} did not convert either")


class CurveSite(NamedTuple):
    """One use of a curve or table: what its axes hold, and which field says so.

    ``filed_under`` is the table's own column (None for a curve), or for a
    ``*DEFINE_TABLE_COMPACT`` the tuple of every table level, outermost first.
    """

    abscissa: Dimension
    ordinate: Dimension
    filed_under: object
    what: str                       # the catalog's reading, e.g. "stress vs strain"
    referrer: str                   # the field, e.g. "*MAT_PIECEWISE_LINEAR_PLASTICITY 1 LCSS"


@dataclass
class UnitConversionReport(CheckReport):
    """What a conversion changed, and what it did not.

    ``ok and complete`` is the only combination that means the deck came
    through whole: :attr:`ok` says nothing contradicted itself, ``complete``
    (from :class:`~HBMToolbox.Tools.report.CheckReport`) says nothing was left
    behind. A deck of ordinary HBM materials converts complete; one with a
    curve shared between two different uses does not, and the conflict is the
    modelling question the conversion has surfaced.

    Attributes
    ----------
    source, target : UnitSystem
        What was converted from and to.
    values : int
        How many numbers were multiplied (a whole ``*NODE`` column counts as
        one per coordinate, not one per block).
    keywords : Counter
        Values changed, per keyword name.
    curves : Counter
        ``{"converted": n, "conflicting": n, "unresolved": n}``.
    parameters : list of str
        The ``*PARAMETER`` names whose value was converted, and what as.
    conflicts : list of str
        Curves (or parameters) used two incompatible ways. These are what make
        :attr:`ok` false: nothing was changed for them.
    transformed_includes : list of str
        Includes whose ``*INCLUDE_TRANSFORM`` factors were rescaled instead of
        their contents.
    """

    source: UnitSystem = None
    target: UnitSystem = None
    values: int = 0
    keywords: Counter = field(default_factory=Counter)
    curves: Counter = field(default_factory=Counter)
    parameters: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    transformed_includes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing in the deck contradicted itself.

        Note what it does not claim -- that everything was converted. That is
        ``complete``, and a deck using a keyword this catalog has never heard
        of is ``ok`` and incomplete.
        """
        return not self.conflicts

    def summary(self) -> str:
        """One paragraph: what changed, what did not, and whether to worry."""
        head = (f"{self.source} -> {self.target}: {self.values} values in "
                f"{len(self.keywords)} keyword types")
        if self.curves:
            head += (f", {self.curves['converted']} load curves")
        if self.parameters:
            head += f", {len(self.parameters)} parameters"
        lines = [head + "."]
        if self.transformed_includes:
            named = ", ".join(self.transformed_includes[:4])
            if len(self.transformed_includes) > 4:
                named += f", and {len(self.transformed_includes) - 4} more"
            lines.append(
                f"{len(self.transformed_includes)} include(s) are "
                f"unit-transformed ({named}): their *INCLUDE_TRANSFORM factors "
                "were rescaled and their contents left alone.")
        for conflict in self.conflicts:
            lines.append(f"CONFLICT: {conflict}")
        coverage = self.coverage()
        lines.append(coverage if coverage else "Nothing was left unconverted.")
        return "\n".join(lines)


class UnitConverter:
    """Converts one deck, in place, and says what it did.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model. It is modified in place -- read it twice, or deep-copy it,
        if the original is still wanted.
    source, target : str or UnitSystem
        The system the deck is written in, and the one to leave it in. Names
        are resolved through :func:`~HBMToolbox.Tools.units.dimension.system`,
        so ``"kg-mm-ms"``, ``"kgmmms"`` and the object all work.

    Notes
    -----
    Converting to the system a deck is already in is a no-op with every factor
    equal to one, not an error: it is a useful way to see what the catalog
    makes of a model before trusting it with a real conversion.
    """

    def __init__(self, deck, source, target) -> None:
        self.deck = deck
        self.source = system(source)
        self.target = system(target)
        self.report = UnitConversionReport(source=self.source,
                                           target=self.target)
        self._factors: dict[Dimension, float] = {}
        #: Parameter name -> the dimensions the deck uses it with.
        self._parameter_dims: dict[str, set[Dimension]] = defaultdict(set)
        #: Parameter name -> where those uses were, for the conflict message.
        self._parameter_uses: dict[str, set[str]] = defaultdict(set)
        #: ``id(keyword) -> why`` for the tables and curves of a nest that is
        #: left in the source units as a whole (see :meth:`_record_use`).
        self._left_alone: dict[int, str] = {}
        #: ``id(curve or table) -> [CurveSite, ...]``, filled beside the uses.
        self._sites: dict[int, list[CurveSite]] = defaultdict(list)
        #: The field being walked, for the sites (see :meth:`curve_sites`).
        self._referrer = ""

    # -- the run ------------------------------------------------------------ #

    def curve_sites(self) -> tuple[dict[int, list[CurveSite]], dict[int, str]]:
        """What every curve and table is used as, and from where -- converting nothing.

        Returns ``(sites, left_alone)``: ``sites`` maps ``id(keyword)`` of each
        curve / table reached from a classified field to the
        :class:`CurveSite` of every use, the use carried down any nest of
        tables; ``left_alone`` maps the ones a conversion would not touch to
        why. The walk a conversion does, without the conversion -- which is
        what a check needs to know which axis of which curve is a strain rate.
        """
        self._left_alone = {}
        self._sites = defaultdict(list)
        with self.deck.frozen_graph():
            self._collect_curve_uses(set())
        return dict(self._sites), dict(self._left_alone)

    def run(self) -> UnitConversionReport:
        """Convert the deck and return the report -- a parametrized NIP or
        FORM read as its value, so the cards it switches on are converted."""
        with self.deck.layout_parameters():
            return self._run()

    def _run(self) -> UnitConversionReport:
        from ...DynaParser.keywords.define import DefineTransformationKeyword

        skip = self._unit_transformed_keywords()
        with self.deck.frozen_graph():
            for keyword in self.deck.keywords:
                if id(keyword) in skip:
                    continue
                if isinstance(keyword, DefineTransformationKeyword):
                    self._convert_transformation(keyword)
                    continue
                self._convert_keyword(keyword)
            self._convert_curves(skip)
            self._convert_parameters()
        self._refresh_include_geometry()
        self._report_unsupported()
        self._restate_units()
        self._convert_tree(skip)
        return self.report

    def factor(self, dim: Dimension) -> float:
        """The multiplier for *dim*, cached (a deck asks for a dozen of them)."""
        try:
            return self._factors[dim]
        except KeyError:
            self._factors[dim] = self.source.factor(dim, self.target)
            return self._factors[dim]

    # -- includes LS-DYNA already converts ----------------------------------- #

    def _unit_transformed_keywords(self) -> set[int]:
        """Rescale unit-transformed includes' factors; return what to leave alone.

        An ``*INCLUDE_TRANSFORM`` with FCTMAS / FCTTIM / FCTLEN says the file
        behind it is written in some other system and LS-DYNA is to scale it on
        the way in. Its numbers are therefore *not* in the deck's units, and
        converting them would convert twice; what converts is the factors, and
        the file's contents stay as they are. Nested includes go with their
        parent -- the transform applies to the whole subtree.
        """
        from ...DynaParser.keywords.include import IncludeTransformKeyword

        skip: set[int] = set()
        self._transformed_files: set[int] = set()
        #: TRANIDs a unit-transformed include (or one inside it) refers to.
        self._unit_tranids: dict[object, str] = {}
        if self.deck.includes is None:
            return skip
        # The include markers live in the include tree rather than in
        # ``deck.keywords`` (the reader keeps them there and adds the child
        # file's keywords to the deck), so this walks the tree.
        markers = [keyword for include_file in self.deck.includes
                   for keyword in include_file.keywords
                   if isinstance(keyword, IncludeTransformKeyword)]
        for keyword in markers:
            if not keyword.has_unit_transform() or keyword.child is None:
                continue
            factors = dict(keyword.factors)
            new = {}
            for name, dim in (("fctmas", _MASS), ("fcttim", _TIME), ("fctlen", _LENGTH)):
                value = self._include_factor(keyword, name, factors.get(name))
                if value is None:
                    break
                new[name] = value * self.factor(dim)
            else:
                keyword.set_factors(**new)
                self.report.values += 3
                self.report.keywords["*INCLUDE_TRANSFORM"] += 3
            # Converted or a conflict, the file's contents are in the units its
            # factors name, never the deck's: they stay as they are either way.
            self._note_tranid(keyword)
            for include_file in _subtree(self.deck, keyword.child):
                for inner in include_file.keywords:
                    if isinstance(inner, IncludeTransformKeyword):
                        self._note_tranid(inner)
                self._transformed_files.add(id(include_file))
                self.report.transformed_includes.append(include_file.filename)
                for owned in include_file.keywords:
                    skip.add(id(owned))
                    self.report.skip(f"{owned.name} in {include_file.filename}",
                                     _TRANSFORMED)
        return skip

    def _note_tranid(self, marker) -> None:
        """Remember the TRANID a unit-transformed include's marker names."""
        tranid = self._resolved_tranid(marker.tranid)
        if tranid:
            self._unit_tranids.setdefault(tranid, marker.path_text)

    def _resolved_tranid(self, value):
        if isinstance(value, ParameterRef):
            try:
                value = self.deck.resolve(value)
            except Exception:  # noqa: BLE001 -- unresolved: compared as written
                return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    # -- *DEFINE_TRANSFORMATION ---------------------------------------------- #

    def _convert_transformation(self, keyword) -> None:
        """Scale the lengths among a transformation's operands, option by option.

        What an operand is depends on the option on its line (Manual Vol. I,
        Table 17-61, as :meth:`DefineTransformationKeyword.matrix` reads it): a
        TRANSL's three are lengths, a SCALE's are ratios, a ROTATE's axis form
        has a direction, a point and an angle, its POINT form two ids and an
        angle, and so on (:data:`_TRANSFORM_LENGTHS`). Everything about a line
        is settled before anything is written, so a transformation that cannot
        be read (an operand that does not resolve where the form hangs on it) is
        left whole and said.

        A transformation a unit-transformed include refers to is left alone and
        reported: whether LS-DYNA applies it in that file's units or the model's
        is not settled here, and converting it for the other includes using it
        would move that one.
        """
        tranid = self._resolved_tranid(keyword.tranid)
        what = f"*DEFINE_TRANSFORMATION {keyword.tranid}"
        used_by = self._unit_tranids.get(tranid)
        if used_by is not None:
            self.report.conflicts.append(
                f"{what} is used by the unit-transformed *INCLUDE_TRANSFORM "
                f"{used_by!r}: in which units LS-DYNA applies it there is not "
                "settled here, so it is left as it was")
            return
        factor = self.factor(_LENGTH)
        plan = []                                # (entry, index or matrix key)
        for entry in keyword.transforms:
            option = entry.option
            if not option:
                continue
            if option == "MATRIX":
                if entry.matrix is not None:
                    plan += [(entry, key) for key in ("m41", "m42", "m43")]
                continue
            lengths = _TRANSFORM_LENGTHS.get(option)
            if lengths is None:
                self.report.skip(f"{what} {option}", _REVIEW)
                continue
            if option == "ROTATE":
                # the axis form unless A4..A7 are all zero (then: two POINT ids)
                tail = [self._operand_value(entry, i) for i in range(3, 7)]
                if any(v is _UNREADABLE for v in tail):
                    self.report.conflicts.append(
                        f"{what} ROTATE: whether A1/A2 are POINT ids or an axis hangs "
                        "on A4..A7, which do not resolve; the transformation is left "
                        "as it was")
                    return
                lengths = (3, 4, 5) if any(v for v in tail) else ()
            plan += [(entry, i) for i in lengths]
        changed = 0
        for entry, at in plan:
            key = at if isinstance(at, str) else f"a{at + 1}"
            token = entry[key]
            if isinstance(token, ParameterRef):
                self._parameter_dims[token.name.lower()].add(_LENGTH)
                self._parameter_uses[token.name.lower()].add(
                    f"{what} {entry.option} {key.upper()}")
                continue
            if isinstance(token, bool) or not isinstance(token, (int, float)) \
                    or token == 0:
                continue
            entry[key] = float(token) * factor
            changed += 1
        if changed:
            self.report.values += changed
            self.report.keywords["*DEFINE_TRANSFORMATION"] += changed

    def _operand_value(self, entry, index: int):
        """Operand ``index`` as a number (None for blank), or :data:`_UNREADABLE`."""
        token = entry[f"a{index + 1}"]
        if isinstance(token, ParameterRef):
            try:
                token = self.deck.resolve(token)
            except Exception:  # noqa: BLE001 -- undefined, cyclic, a bad expression
                return _UNREADABLE
        if token is None:
            return 0.0
        if isinstance(token, bool) or not isinstance(token, (int, float)):
            return _UNREADABLE
        return float(token)

    def _refresh_include_geometry(self) -> None:
        """Give the include files the transforms their converted cards now make,
        and say which do not carry their file's coordinates to the model's."""
        from ...DynaParser.keywords.include import refresh_include_geometry

        for filename in refresh_include_geometry(self.deck):
            self.report.conflicts.append(
                f"{filename}: its *INCLUDE_TRANSFORM geometry no longer takes the "
                "file's coordinates to the model's -- a per-file write of it would "
                "not read back as this model (check its *DEFINE_TRANSFORMATION)")

    def _report_unsupported(self) -> None:
        """Name every keyword block the reader kept as text: nothing in it can
        be converted (``*INITIAL_VELOCITY_GENERATION_START_TIME``'s velocities,
        a ``*SENSOR_SWITCH``'s threshold), and a report that says complete
        without it would be wrong. One inside a unit-transformed include is
        LS-DYNA's to scale and already named as such."""
        for keyword in getattr(self.deck, "unsupported", ()) or ():
            include = getattr(keyword, "source_include", None)
            if include is not None and id(include) in self._transformed_files:
                continue
            where = f" in {include.filename}" if include is not None else ""
            self.report.skip(f"{keyword.name}{where}", _UNSUPPORTED)

    def _include_factor(self, keyword, name: str, value) -> float | None:
        """An ``*INCLUDE_TRANSFORM`` factor as a number (blank: 1).

        The OVTO load cases write FCTMAS and FCTTIM as ``&U_Scal``: resolved
        through the deck's parameters, the converted factor is written as a
        number (and said so), since the one parameter can stand for several
        factors that convert differently. One that does not resolve is a
        conflict -- nothing of that include is changed.
        """
        from ...DynaParser.core.field import ParameterRef

        if not isinstance(value, ParameterRef):
            return value or 1.0
        try:
            resolved = self.deck.resolve(value)
        except Exception:  # noqa: BLE001 -- undefined, cyclic, a bad expression
            resolved = None
        if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
            self.report.conflicts.append(
                f"*INCLUDE_TRANSFORM {keyword.path_text!r}: {name.upper()} "
                f"{value.raw} does not resolve to a number; its include is left as it was")
            return None
        self.report.parameters.append(
            f"{name.upper()} of *INCLUDE_TRANSFORM {keyword.path_text!r}: {value.raw} "
            f"(= {resolved:g}) written as the converted number")
        return float(resolved) or 1.0

    # -- one keyword --------------------------------------------------------- #

    def _convert_keyword(self, keyword) -> None:
        """Scale every classified field of one keyword."""
        name = type(keyword).keyword
        table = FIELD_DIMENSIONS.get(name)
        fields = dimensional_fields(type(keyword))
        if table is None:
            # ``OPAQUE_VALUES``: a keyword kept as text has no fields to look
            # up, and one that may hold a quantity has to be named rather than
            # passed over -- a report that calls a deck complete because a
            # block was unreadable is the one thing this must not do.
            if fields or type(keyword).OPAQUE_VALUES:
                from ...DynaParser.keywords.control import CommentKeyword

                self.report.skip(keyword.name,
                                 _COMMENTED_OUT if isinstance(keyword, CommentKeyword)
                                 else _NO_KEYWORD)
            return
        for field_name in self._candidates(keyword, table, fields):
            entry = table.get(field_name)
            if entry is FROM_USE:
                continue                      # curves: converted from their use
            if self._names_a_curve(keyword, field_name):
                # A column that holds the quantity *or* -- under one sign, or
                # one option -- the id of a curve giving it, and holds the id
                # here: ``*MAT_VISCOELASTIC`` BULK = -200 is curve 200, and
                # scaling it as a modulus would point the material at a curve
                # that is not there. The curve is converted from its use.
                continue
            if entry is REVIEW:
                if self._holds_a_value(keyword, field_name):
                    self.report.skip(f"{keyword.name} {field_name.upper()}",
                                     _REVIEW)
                continue
            if entry is None:
                if self._holds_a_value(keyword, field_name):
                    self.report.skip(f"{keyword.name} {field_name.upper()}",
                                     _UNCLASSIFIED)
                continue
            dim = entry(self.deck, keyword) if callable(entry) else entry
            if dim is None:
                if self._holds_a_value(keyword, field_name):
                    self.report.skip(f"{keyword.name} {field_name.upper()}",
                                     _UNRESOLVED_MODEL)
                continue
            if dim.dimensionless:
                continue
            self._scale_field(keyword, field_name, self.factor(dim), dim, name)

    @staticmethod
    def _candidates(keyword, table: dict, fields: dict) -> list[str]:
        """The fields of this keyword *object* the catalog might have to convert.

        The class's own dimensional fields, plus anything the object turns out
        to hold that the catalog classifies: ``*SECTION_BEAM`` builds card 2's
        columns from ELFORM at parse time, so its A / ISS / VOL are on the
        instance and not on the class, and reading only the class would leave
        every beam section unconverted.
        """
        present: set[str] = set()
        for values in _value_dicts(keyword):
            present.update(values.keys())
        for body in _tables(keyword):
            present.update(body.columns)
        return [*fields, *sorted((present & set(table)) - set(fields))]

    def _names_a_curve(self, keyword, field_name: str) -> bool | None:
        """Whether the field holds a curve id on this keyword, per the id registry.

        ``None`` when the registry declares no curve in that field, so the
        caller falls back to what the catalog says. The registry is the one
        place that knows which sign of ``*MAT_MUSCLE``'s ALM is a curve, and
        that ``*MAT_SPOTWELD``'s card 2 means something else under OPT = 12;
        a ``&parameter`` is resolved before the sign is read.
        """
        from ...DynaParser.model.ids import CURVE, NumberRef, refs_for

        refs = [ref for ref in refs_for(keyword) or ()
                if isinstance(ref, NumberRef) and ref.kind == CURVE
                and ref.name == field_name]
        if not refs:
            return None
        resolve = self.deck.parameters.resolve_ref
        return any(ref.id_in(keyword, resolve) is not None for ref in refs)

    def _holds_a_value(self, keyword, field_name: str) -> bool:
        """Whether the field is actually filled in.

        An unclassified column that every keyword in the deck leaves blank is
        not worth a line in the report -- it is a column nobody used.
        """
        for values in _value_dicts(keyword):
            token = values.get(field_name)
            if isinstance(token, ParameterRef):
                return True
            if isinstance(token, (int, float)) and not isinstance(token, bool) \
                    and token != 0:
                return True
        for body in _tables(keyword):
            if field_name in body.columns and _column_has_value(body.columns[field_name]):
                return True
        return False

    def _scale_field(self, keyword, field_name: str, factor: float,
                     dim: Dimension, keyword_name: str) -> None:
        """Multiply one field wherever it lives -- a card value or a column."""
        changed = 0
        for values in _value_dicts(keyword):
            token = values.get(field_name)
            if isinstance(token, ParameterRef):
                self._parameter_dims[token.name.lower()].add(dim)
                self._parameter_uses[token.name.lower()].add(
                    f"{keyword_name} {field_name.upper()}")
                continue
            if isinstance(token, bool) or not isinstance(token, (int, float)):
                continue
            if token == 0:
                continue                      # zero is zero in every system
            _set(values, field_name, float(token) * factor)
            changed += 1
        for body in _tables(keyword):
            column = body.columns.get(field_name)
            if column is None:
                continue
            changed += self._scale_column(column, factor, dim, keyword_name,
                                          field_name)
        _scale_include_frame(keyword, field_name, factor)
        if changed:
            self.report.values += changed
            self.report.keywords[keyword_name] += changed

    def _scale_column(self, column: np.ndarray, factor: float, dim: Dimension,
                      keyword_name: str, field_name: str) -> int:
        """Multiply a table column in place; returns how many values moved."""
        if column.dtype != object:
            nonzero = int(np.count_nonzero(column))
            if nonzero:
                column *= factor
            return nonzero
        changed = 0
        for index, token in enumerate(column):
            if isinstance(token, ParameterRef):
                self._parameter_dims[token.name.lower()].add(dim)
                self._parameter_uses[token.name.lower()].add(
                    f"{keyword_name} {field_name.upper()}")
            elif isinstance(token, (int, float)) and not isinstance(token, bool) \
                    and token != 0:
                column[index] = float(token) * factor
                changed += 1
        return changed

    # -- load curves --------------------------------------------------------- #

    def _convert_curves(self, skip: set[int]) -> None:
        """Convert every curve whose uses agree on what its axes mean."""
        from ...DynaParser.keywords.define import DefineCurveKeyword
        from ...DynaParser.keywords.define_table import (
            DefineTable2DKeyword,
            DefineTable3DKeyword,
            DefineTableCompactKeyword,
            DefineTableKeyword,
            DefineTableMatrixKeyword,
            TableKeyword,
        )

        uses = self._collect_curve_uses(skip)
        graph = self.deck.graph
        # A table's curves are converted with their table -- they take their
        # meaning from the field that referenced the *table* -- so they are
        # collected first rather than being skipped on the way past, which
        # would depend on the table coming before them in the deck.
        owned = {id(curve) for keyword in self.deck.keywords
                 if isinstance(keyword, DefineTableKeyword)
                 for curve in keyword.curves}
        for keyword in self.deck.keywords:
            if id(keyword) in skip:
                continue
            reason = self._left_alone.get(id(keyword))
            if reason is not None:
                self._report_unconverted_table(keyword, reason)
                continue
            if isinstance(keyword, DefineTableKeyword):
                self._convert_table(keyword, uses.get(id(keyword), []))
            elif isinstance(keyword, DefineTable2DKeyword):
                # It names its curves instead of owning them, and each was handed
                # this table's use in _collect_curve_uses -- so they are converted
                # in their own right below and only the table's column is scaled
                # here. Handing them over rather than converting them from here
                # is what makes a curve two tables share a *conflict* instead of
                # a value scaled twice.
                self._convert_table(keyword, uses.get(id(keyword), []), curves=())
            elif isinstance(keyword, DefineTable3DKeyword):
                # Its own column only: the tables it names are reached by the
                # use that travelled down to them, one level further in.
                self._convert_table(keyword, uses.get(id(keyword), []), curves=())
            elif isinstance(keyword, DefineTableMatrixKeyword):
                self._convert_matrix(keyword, uses.get(id(keyword), []))
            elif isinstance(keyword, DefineTableCompactKeyword):
                self._convert_compact(keyword, uses.get(id(keyword), []))
            elif isinstance(keyword, TableKeyword):
                self._report_unconverted_table(keyword, _MULTIDIM_TABLE)
            elif isinstance(keyword, DefineCurveKeyword) and id(keyword) not in owned:
                self._convert_curve(keyword, uses.get(id(keyword), []),
                                    f"*DEFINE_CURVE {_id_of(keyword, graph)}")

    def _collect_curve_uses(self, skip: set[int]) -> dict[int, list]:
        """``id(curve keyword) -> [(abscissa, ordinate, what), ...]``.

        Walks every field the catalog says holds a curve id and resolves it
        through the model graph, so a curve named by a parameter is found
        under its number like any other.
        """
        graph = self.deck.graph
        found: dict[int, list] = defaultdict(list)
        for keyword in self.deck.keywords:
            if id(keyword) in skip:
                continue
            table = CURVE_USES.get(type(keyword).keyword)
            if not table:
                continue
            for field_name, use in table.items():
                # The registry's answer, where it has one, is the whole answer:
                # it reads the sign *and* the option that decides whether the
                # column is a curve at all. ``only_when`` is for the fields it
                # does not declare.
                registry = self._names_a_curve(keyword, field_name)
                if registry is False:
                    continue
                for row in _rows_holding(keyword, field_name):
                    token = row.get(field_name)
                    if registry is None and use.only_when is not None \
                            and not use.only_when(token):
                        continue          # this one holds the quantity itself
                    curve = self._curve_at(graph, token)
                    if curve is None:
                        continue
                    self._referrer = _where(keyword, field_name)
                    abscissa, ordinate, what, filed_under = \
                        self._resolve_use(use, keyword, row)
                    depth = _depth(curve)
                    if depth is None:
                        levels = None
                    elif depth <= 2:
                        levels = () if depth == 1 else (filed_under,)
                    else:
                        levels = use.levels(depth)
                        if levels is not None:
                            levels = tuple(self._resolve_entry(entry, keyword, row)
                                           for entry in levels)
                    self._record_use(graph, curve, (abscissa, ordinate, what),
                                     levels, found)
        return found

    def _record_use(self, graph, target, axes: tuple, levels, found) -> None:
        """Hand one field's use to ``target`` and down through what it names.

        ``levels`` is what each table level from ``target`` inwards is filed
        under, outermost first -- empty for a curve, one entry for a plain table
        -- or None when the referencing field does not state them for a nest
        this deep. A use is recorded as ``(abscissa, ordinate, what,
        filed_under)``, ``filed_under`` being the target's own column (a tuple
        of every level for a ``_COMPACT``, which is the whole nest in one
        keyword).

        Down, because the use is stated once for the whole nest: a ``_3D``
        names tables, a ``_2D`` names curves, and nothing else in the deck
        references those -- so without this they are reached by nothing and
        come out in the source units beside the table that was converted. A
        plain ``*DEFINE_TABLE`` owns its curves and converts them itself.

        A nest that cannot be converted whole is left alone whole: every
        keyword of it goes in :attr:`_left_alone` with the reason.
        """
        from ...DynaParser.keywords.define_table import (
            DefineTable2DKeyword,
            DefineTable3DKeyword,
            DefineTableCompactKeyword,
        )

        if levels is None:
            self._leave_alone(graph, target, _MULTIDIM_TABLE)
            return
        if any(level is None for level in levels):
            # A level whose unit the model does not settle -- a history
            # variable, or a plain table whose filing follows an option this
            # deck leaves open. Scaling the curves and not that column was
            # what a plain table used to get, which is half a conversion.
            self._leave_alone(graph, target, _UNRESOLVED_MODEL)
            return
        if not self._fits(graph, target, len(levels)):
            self._leave_alone(graph, target, _MALFORMED_NEST)
            return
        abscissa, ordinate, what = axes
        filed_under = levels if isinstance(target, DefineTableCompactKeyword) \
            else (levels[0] if levels else None)
        found[id(target)].append((abscissa, ordinate, what, filed_under))
        self._sites[id(target)].append(
            CurveSite(abscissa, ordinate, filed_under, what, self._referrer))
        if isinstance(target, DefineTableCompactKeyword):
            return
        if isinstance(target, (DefineTable3DKeyword, DefineTable2DKeyword)):
            for ref in target.curve_refs:
                child = self._curve_at(graph, ref)
                if child is not None:
                    self._record_use(graph, child, axes, levels[1:], found)

    def _fits(self, graph, target, levels: int) -> bool:
        """Whether ``target`` is a nest of exactly ``levels`` table levels.

        Checked over the whole nest before any of it takes a use, so that a
        ``_3D`` row naming a curve leaves the ``_3D`` in the source units too,
        rather than converting its column and stopping one level down.
        """
        from ...DynaParser.keywords.define_table import (
            DefineTable2DKeyword,
            DefineTable3DKeyword,
            DefineTableCompactKeyword,
            TableKeyword,
        )

        if isinstance(target, DefineTable3DKeyword):
            if levels < 2 or (target.dimension or 3) != levels + 1:
                return False
        elif isinstance(target, DefineTableCompactKeyword):
            return target.variables == levels + 1
        elif isinstance(target, TableKeyword):
            if levels != 1:
                return False
            if not isinstance(target, DefineTable2DKeyword):
                return True
        else:
            return levels == 0
        children = (self._curve_at(graph, ref) for ref in target.curve_refs)
        return all(self._fits(graph, child, levels - 1)
                   for child in children if child is not None)

    def _leave_alone(self, graph, target, reason: str) -> None:
        """Mark ``target`` and everything it names as left in the source units."""
        from ...DynaParser.keywords.define_table import DefineTableKeyword

        if id(target) in self._left_alone:
            return
        self._left_alone[id(target)] = reason
        children = list(target.curves) if isinstance(target, DefineTableKeyword) else [
            self._curve_at(graph, ref) for ref in getattr(target, "curve_refs", ())]
        for child in children:
            if child is not None:
                self._leave_alone(graph, child, reason)

    def _curve_at(self, graph, token):
        """The curve / table keyword a field's value points at, if any.

        The absolute value: several keywords say "this is a curve" by writing
        the id negative (``FAIL`` on the plasticity materials, ``COEF`` on the
        damping cards), and the curve is still the positive id.
        """
        cid = graph._resolve_id(token)
        return graph.curves.get(cid) if cid else None

    def _resolve_use(self, use, keyword, row) -> tuple:
        """A :class:`~.catalog.CurveUse` with its callables evaluated."""
        def one(entry):
            return self._resolve_entry(entry, keyword, row)
        return (one(use.abscissa), one(use.ordinate), use.what,
                one(use.table_abscissa))

    def _resolve_entry(self, entry, keyword, row):
        """One catalog entry: a dimension as it stands, a callable evaluated."""
        return entry(self.deck, keyword, row) if callable(entry) else entry

    def _convert_curve(self, curve, uses: list, what: str) -> None:
        """Scale one curve through its own scale factors, if its uses agree.

        Through SFA and SFO rather than through the points, because that is
        where LS-DYNA already applies a factor: the curve evaluates as

            abscissa = SFA x (defined value + OFFA)
            ordinate = SFO x (defined value + OFFO)

        so multiplying the two factors converts the whole curve -- offsets
        included, since they sit *inside* the factor. The points come back out
        of the file as they were measured or digitised, which is what a curve
        is for; converting them rewrote the data to say something it had not
        been given, and a curve that had been through two conversions no
        longer resembled its source at all.

        A blank or zero factor means 1.0 (the manual's own default), so an
        unscaled curve arrives carrying the conversion and nothing else.
        """
        axes = self._agreed_axes(uses, what)
        if axes is None:
            return
        abscissa, ordinate = axes
        changed = 0
        for header_name, dim in (("sfa", abscissa), ("sfo", ordinate)):
            changed += self._scale_by_factor(curve.header, header_name, dim,
                                             "*DEFINE_CURVE")
        self.report.curves["converted"] += 1
        if changed:
            self.report.values += changed
            self.report.keywords["*DEFINE_CURVE"] += changed

    def _is_zero(self, token) -> bool:
        """Whether a ``&parameter`` resolves to the number 0."""
        try:
            resolved = self.deck.resolve(token)
        except Exception:  # noqa: BLE001 -- undefined, cyclic, a bad expression
            return False
        return (not isinstance(resolved, bool)
                and isinstance(resolved, (int, float)) and resolved == 0)

    def _scale_by_factor(self, header: dict, name: str, dim, keyword: str) -> int:
        """Fold this conversion into a scale factor. Returns what it changed.

        A parameter standing in the factor is scaled instead of the factor --
        the deck said "this curve is scaled by &s", and it still is; what
        changes is what &s is worth. It goes through the same collection every
        other parameter does, so a name used here and as a plain quantity
        elsewhere is checked for agreeing about which quantity it is, and one
        used for two is reported rather than scaled by one of them. A
        parameter worth 0 (the manual's 1.0) cannot carry a factor, so the
        field gets the converted number and the parameter stays as it was.
        """
        if dim.dimensionless:
            return 0
        factor = self.factor(dim)
        if factor == 1.0:
            # Nothing to fold in. Writing the 1.0 anyway would put a number in
            # a column the deck left blank and count as a change in the
            # report, for a conversion that converts nothing -- a millimetre
            # is a millimetre in both of these systems.
            return 0
        token = header.get(name)
        if isinstance(token, ParameterRef) and self._is_zero(token):
            # &p = 0.0 stands for 1.0, and scaling the parameter keeps it 0.0
            # -- the factor would be lost. Write it as a number instead.
            header[name] = factor
            self.report.parameters.append(
                f"{keyword} {name.upper()}: {token.raw} (= 0, i.e. 1.0) "
                f"written as the converted number {factor:g}")
            return 1
        if isinstance(token, ParameterRef):
            self._parameter_dims[token.name.lower()].add(dim)
            self._parameter_uses[token.name.lower()].add(
                f"{keyword} {name.upper()}")
            return 0
        # EQ.0.0 is the manual's way of writing "1.0", and so is a blank.
        current = (float(token)
                   if isinstance(token, (int, float))
                   and not isinstance(token, bool) and token else 1.0)
        header[name] = current * factor
        return 1

    def _convert_table(self, table, uses: list, curves=None) -> None:
        """Scale a table's own abscissa, then each of the curves under it.

        A table's values are the parameter its curves are filed under -- a
        strain rate, in every use the catalog knows -- and each curve under it
        carries the dimensions of the field that referenced the table.

        ``curves`` is which curves those are, defaulting to the ones a plain
        ``*DEFINE_TABLE`` owns. A ``*DEFINE_TABLE_2D`` passes none: it names its
        curves, they are converted where every other curve is, and this scales
        only its own column.
        """
        name = type(table).keyword
        curves = table.curves if curves is None else curves
        what = f"{name} {table.tbid}"
        axes = self._agreed_axes(uses, what)
        # A table carries a quantity its curves do not -- the parameter they are
        # filed under, which is the table's own column -- so agreeing about the
        # curves is not the whole of agreeing about the table. Two fields can
        # read the curves identically and that column differently: a rate table
        # and a hysteresis table both hold stress against a dimensionless
        # abscissa, and one is filed by strain rate and the other by a stress.
        # Taking the first use's answer picked between them by deck order, and
        # kg-mm-ms to kg-m-s puts a factor of a million between the two.
        filed_under = {use[3] for use in uses}
        if axes is not None and len(filed_under) > 1:
            self.report.curves["conflicting"] += 1
            self.report.conflicts.append(
                f"{what} is filed under " +
                " and under ".join(sorted(str(dim) for dim in filed_under)) +
                " -- no single factor converts both, so it was left alone")
            axes = None
        if axes is None:
            for curve in curves:
                self.report.curves["unresolved"] += 1
                self.report.skip(f"*DEFINE_CURVE {curve.lcid}", _UNRESOLVED_CURVE)
            return
        table_abscissa = next(iter(filed_under))
        if table_abscissa is not None:
            # Through the table's own SFA, for the reason the curves go through
            # theirs: a table scales as SFA x (value + OFFA) too, so the one
            # number converts every row and leaves the rates the deck states as
            # the deck states them.
            changed = self._scale_by_factor(table.header, "sfa",
                                            table_abscissa, name)
            self.report.values += changed
            self.report.keywords[name] += changed
        for curve in curves:
            self._convert_curve(curve, uses, f"*DEFINE_CURVE {curve.lcid}")

    def _convert_matrix(self, table, uses: list) -> None:
        """``*DEFINE_TABLE_MATRIX``: the three scale factors, never the file.

        The matrix is a ``*DEFINE_TABLE`` written as a grid: its column headers
        are the table's values, its row headers the curves' abscissa and its
        entries their ordinate (Remark 1) -- and every one of them is read as
        ``S x (value + O)``, so SCOL, SROW and SVAL convert the file's numbers
        without the file being opened. A negative NROW swaps rows and columns,
        and with them which of SROW / SCOL carries the table's values.
        """
        name = type(table).keyword
        what = f"{name} {table.tbid}"
        axes = self._agreed_filed_axes(uses, what)
        if axes is None:
            return
        (abscissa, ordinate), filed_under = axes
        rows, columns = (filed_under, abscissa) if table.transposed \
            else (abscissa, filed_under)
        changed = sum(self._scale_by_factor(table.values, factor, dim, name)
                      for factor, dim in (("srow", rows), ("scol", columns),
                                          ("sval", ordinate)))
        self.report.curves["converted"] += 1
        self.report.values += changed
        self.report.keywords[name] += changed

    def _convert_compact(self, table, uses: list) -> None:
        """``*DEFINE_TABLE_COMPACT``: SFO and one SFA per variable.

        The whole nest in one keyword, so the use recorded for it carries every
        level. Variable 1 is the curves' abscissa and variable 2 the innermost
        table's value, outwards from there (Remark 2: "the abscissa values of
        the first variable ... should increase first"); the levels were stated
        outermost first, so they are read backwards onto SFA2, SFA3, ...

        Through the scale card, which this switches on (ISCALE = 1) when the
        deck left it off -- a factor left blank on it is the manual's 1.0, so
        the variables that need none are not written.
        """
        name = type(table).keyword
        what = f"{name} {table.tbid}"
        axes = self._agreed_filed_axes(uses, what)
        if axes is None:
            return
        (abscissa, ordinate), levels = axes
        values = table.values
        if isinstance(values.get("iscale"), ParameterRef):
            self.report.curves["unresolved"] += 1
            self.report.skip(what, _UNRESOLVED_MODEL)
            return
        dims = {"sfo": ordinate, "sfa1": abscissa,
                **{f"sfa{i}": level for i, level in
                   enumerate(reversed(levels), start=2)}}
        if any(not dim.dimensionless and self.factor(dim) != 1.0
               for dim in dims.values()) and values.get("iscale") != 1:
            values["iscale"] = 1
        changed = sum(self._scale_by_factor(values, factor, dim, name)
                      for factor, dim in dims.items())
        self.report.curves["converted"] += 1
        self.report.values += changed
        self.report.keywords[name] += changed

    def _agreed_filed_axes(self, uses: list, what: str):
        """``((abscissa, ordinate), filed_under)`` every use agrees on, or None.

        :meth:`_agreed_axes` plus the table's own column, for the table forms
        that are converted in one piece -- the conflict is reported the way
        :meth:`_convert_table` reports it.
        """
        axes = self._agreed_axes(uses, what)
        if axes is None:
            return None
        filed_under = {use[3] for use in uses}
        if len(filed_under) > 1:
            self.report.curves["conflicting"] += 1
            self.report.conflicts.append(
                f"{what} is filed under two different sets of quantities -- no "
                "single factor converts both, so it was left alone")
            return None
        return axes, next(iter(filed_under))

    def _report_unconverted_table(self, table, reason: str) -> None:
        """Report a table (or a curve of its nest) as left in the source units.

        Said out loud rather than passed over: a table nobody converted is as
        wrong, in the deck that comes out, as a field nobody classified.
        """
        self.report.curves["unresolved"] += 1
        tid = getattr(table, "tbid", None)
        if tid is None:
            tid = getattr(table, "lcid", "")
        self.report.skip(f"{table.name} {tid}", reason)

    def _agreed_axes(self, uses: list, what: str):
        """The one ``(abscissa, ordinate)`` every use agrees on, or None.

        None is reported rather than guessed at, and the two ways of getting
        there are different findings: a curve nothing classifies is *skipped*
        (incomplete), a curve two fields read differently is a *conflict* (not
        ok). Only the second is a fault in the model.
        """
        if not uses:
            self.report.curves["unresolved"] += 1
            self.report.skip(what, _UNUSED_CURVE)
            return None
        pairs = {(abscissa, ordinate) for abscissa, ordinate, _what, _t in uses}
        if any(a is None or o is None for a, o in pairs):
            self.report.curves["unresolved"] += 1
            self.report.skip(what, _UNRESOLVED_CURVE)
            return None
        if len(pairs) > 1:
            self.report.curves["conflicting"] += 1
            self.report.conflicts.append(
                f"{what} is used as " +
                " and as ".join(sorted({use[2] for use in uses})) +
                " -- no single factor converts both, so it was left alone")
            return None
        return next(iter(pairs))

    # -- parameters ---------------------------------------------------------- #

    def _convert_parameters(self) -> None:
        """Convert the ``*PARAMETER`` values that stood in dimensional fields.

        The dimensions were collected as the fields were walked: a ``&name``
        in a field is a use of that parameter *as* that quantity. One
        dimension means the parameter converts by that factor; two mean the
        deck uses one number for two different quantities, which no factor
        satisfies.

        An expression is rewritten only when it has to be. Where it is computed
        from parameters that have themselves been converted it already carries
        the factor, and multiplying it again would apply the factor twice --
        so those are left exactly as the deck wrote them. Where *none* of its
        inputs moved it did not convert at all, and neither did the field it
        stands in, so the factor is appended to the expression itself:
        ``base*1.9`` becomes ``(base*1.9)*1000.0``.

        Parenthesised, always. ``a*b`` would survive a bare ``*1000.0`` and
        ``a+b`` would not, and the difference is a silently wrong number
        rather than a syntax error -- so the expression is wrapped whatever it
        looks like, which costs two characters and cannot be got wrong.
        """
        from ...DynaParser.keywords.parameter import _ParameterBase

        entries = [(keyword, entry) for keyword in self.deck.keywords
                   if isinstance(keyword, _ParameterBase)
                   for entry in keyword.entries]
        expressions = {entry.name.lower(): entry
                       for _kw, entry in entries if entry.is_expression}
        scaled: set[str] = set()
        deferred = []

        for keyword, entry in entries:
            dims = {dim for dim in self._parameter_dims.get(entry.name.lower(), ())
                    if not dim.dimensionless}
            if not dims:
                continue
            where = ", ".join(sorted(self._parameter_uses[entry.name.lower()]))
            if len(dims) > 1:
                self.report.conflicts.append(
                    f"&{entry.name} stands for {' and '.join(sorted(str(d) for d in dims))} "
                    f"({where}) -- no single factor converts both, so it "
                    f"was left alone")
                continue
            dim = next(iter(dims))
            if entry.is_expression:
                # Judged once every plain parameter has had its turn: an
                # expression may be written above the values it is computed
                # from, and whether it moved is a question about them.
                deferred.append((keyword, entry, dim, where))
                continue
            if entry.ptype.upper().startswith("I"):
                self.report.skip(f"&{entry.name}",
                                 "an integer *PARAMETER in a real field")
                continue
            try:
                value = float(entry.raw)
            except ValueError:
                self.report.skip(f"&{entry.name}", "not a number")
                continue
            if self.factor(dim) == 1.0:
                continue                # a length in mm stays as written, every digit
            entry.raw = _format_parameter(value * self.factor(dim))
            scaled.add(entry.name.lower())
            self.report.parameters.append(f"&{entry.name} as {dim}")
            self.report.values += 1
            self.report.keywords["*PARAMETER"] += 1

        for keyword, entry, dim, where in deferred:
            if _follows_a_converted_parameter(entry, expressions, scaled):
                # It is computed from something that moved, so it moved with
                # it. Named rather than counted: it is not a value this
                # conversion wrote, and the report's value count says what was
                # written.
                self.report.parameters.append(
                    f"&{entry.name} as {dim} (through the parameters it is "
                    f"computed from)")
                continue
            if entry.ptype.upper().startswith("I"):
                # The factor is a real, and an integer parameter cannot hold
                # the product without rounding it to something else.
                self.report.skip(f"&{entry.name}",
                                 _INTEGER_EXPRESSION.format(where=where))
                continue
            factor = self.factor(dim)
            if factor == 1.0:
                continue                # nothing to fold in
            entry.raw = f"({entry.raw})*{_expression_factor(factor)}"
            self.report.parameters.append(f"&{entry.name} as {dim}")
            self.report.values += 1
            self.report.keywords[type(keyword).keyword] += 1

        # The values were written into the entries themselves, so anything that
        # resolved a &name before now holds the pre-conversion number.
        self.deck.invalidate_graph()

    # -- what the deck says about itself -------------------------------------- #

    def _restate_units(self) -> None:
        """Update a PRIMER ``*UNITS`` card, which names the system in words.

        A dummy's ``*UNITS`` is the one place a deck says which system it is
        in. Leaving it saying "kg mm ms" after the conversion would make the
        deck contradict itself in the only line that claims anything.

        In the case the card already uses. PRIMER writes these upper case and
        the tree files in the wild are lower case, so the one thing not to do
        is pick: a converted file should differ from its source in the units
        it names and in nothing else.
        """
        from ...DynaParser.keywords.primer import UnitsKeyword

        if not self.target.primer_units:
            return
        for keyword in self.deck.keywords:
            if not isinstance(keyword, UnitsKeyword):
                continue
            named = _match_case(self.target.primer_units, keyword.mass)
            keyword.mass, keyword.length, keyword.time = named
            self.report.keywords["*UNITS"] += 1

    def _convert_tree(self, skip: set[int]) -> None:
        """Scale the PRIMER tree's coordinates by the length factor.

        ``*H_POINT``, ``*POINT_LOCATION`` and the centroids of ``*POSITION``
        are points in the model's length unit; direction cosines and angles
        are dimensionless and stay. A ``*POSITION`` the reader could not model
        (verbatim) cannot be scaled, and is recorded as left alone: a centroid
        silently left in the old unit is what this must not do.
        """
        from ...DynaParser.keywords.primer import (
            HPointKeyword,
            PointLocationKeyword,
            PositionKeyword,
        )

        factor = self.factor(_LENGTH)
        for keyword in self.deck.keywords:
            if id(keyword) in skip:
                continue
            if isinstance(keyword, HPointKeyword):
                keyword.hx, keyword.hy, keyword.hz = (
                    keyword.hx * factor, keyword.hy * factor, keyword.hz * factor)
            elif isinstance(keyword, PointLocationKeyword):
                keyword.px, keyword.py, keyword.pz = (
                    keyword.px * factor, keyword.py * factor, keyword.pz * factor)
            elif isinstance(keyword, PositionKeyword):
                if keyword.verbatim:
                    self.report.skip(keyword.name, _VERBATIM_POSITION)
                    continue
                for entry in keyword.positions:
                    entry.centroid = tuple(float(c) * factor for c in entry.centroid)
            else:
                continue
            self.report.keywords[type(keyword).keyword] += 1


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _match_case(names: tuple[str, str, str], sample: str) -> tuple[str, str, str]:
    """*names* in the case *sample* is written in, defaulting to lower.

    A sample with no letters -- an empty card -- settles nothing and leaves
    the canonical spelling alone.

    Examples
    --------
    >>> _match_case(("te", "mm", "s"), "KG")
    ('TE', 'MM', 'S')
    >>> _match_case(("te", "mm", "s"), "kg")
    ('te', 'mm', 's')
    >>> _match_case(("te", "mm", "s"), "")
    ('te', 'mm', 's')
    """
    upper = isinstance(sample, str) and sample.isupper() and sample.isalpha()
    return tuple(name.upper() if upper else name for name in names)


#: What reads as a parameter name inside a ``*PARAMETER_EXPRESSION``: LS-DYNA
#: writes them bare there, without the ``&`` a field would carry.
_NAME_IN_EXPRESSION = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def _follows_a_converted_parameter(entry, expressions: dict,
                                   scaled: set[str]) -> bool:
    """Whether *entry*'s value moved because something it is built from did.

    Transitively: an expression may be computed from another expression, and
    it is the plain parameter at the bottom that carries the factor. Function
    names in the expression are names too, and match nothing that was scaled,
    so they answer no by themselves.
    """
    seen: set[str] = set()
    pending = [entry]
    while pending:
        current = pending.pop()
        if current.name.lower() in seen:
            continue
        seen.add(current.name.lower())
        for name in _NAME_IN_EXPRESSION.findall(str(current.raw)):
            key = name.lower()
            if key in scaled:
                return True
            nested = expressions.get(key)
            if nested is not None:
                pending.append(nested)
    return False


#: The operands (0-based) of each ``*DEFINE_TRANSFORMATION`` option that are
#: lengths (Manual Vol. I, Table 17-61, as ``DefineTransformationKeyword.matrix``
#: reads it). ROTATE is the axis form -- direction A1..A3, point A4..A6, angle
#: A7 -- and has none in its two-POINT form (A4..A7 zero); MIRROR's are two
#: points; TRANSL2ND's A3 a distance (0: the nodes' own); POINT's A2..A4 a
#: location. SCALE's ratios and the ids of POS6P / POS6N / ROTATE3NA are none.
#: MATRIX is its translation row, M41..M43 (a node transforms as the row
#: ``(x, y, z, 1) M``), handled on its own.
_TRANSFORM_LENGTHS = {"TRANSL": (0, 1, 2), "ROTATE": (3, 4, 5), "MIRROR": tuple(range(6)),
                      "TRANSL2ND": (2,), "POINT": (1, 2, 3), "SCALE": (), "POS6P": (),
                      "POS6N": (), "ROTATE3NA": ()}

#: An operand that does not resolve to a number.
_UNREADABLE = object()

_MASS = Dimension(mass=1.0)
_LENGTH = Dimension(length=1.0)
_TIME = Dimension(time=1.0)


def _subtree(deck, include_file) -> list:
    """An include file and every file included from it, at any depth.

    Walked through ``parent`` rather than a child list, which is the direction
    the tree records: a unit transform applies to the whole subtree under the
    ``*INCLUDE_TRANSFORM``, so a nested include has to go with it.
    """
    out = [include_file]
    known = {id(include_file)}
    changed = True
    while changed:
        changed = False
        for candidate in deck.includes:
            if id(candidate) in known:
                continue
            if candidate.parent is not None and id(candidate.parent) in known:
                out.append(candidate)
                known.add(id(candidate))
                changed = True
    return out


def _is_mapping(value) -> bool:
    """Duck-typed ``dict``: a ``*CONTROL_*`` keyword's ``values`` is a live view
    over its verbatim cards (``control._CardValues``), and a
    :class:`~HBMToolbox.DynaParser.keywords.define.TransformOption` is a mapping
    over its own ``option``/``a1``..``a7`` -- neither is a ``dict`` outright."""
    return isinstance(value, dict) or (hasattr(value, "get") and hasattr(value, "keys"))


def _value_dicts(keyword) -> list:
    """The ``{field: value}`` mappings a keyword holds.

    ``values`` for the card keywords and the materials, ``header`` for the
    curve and table keywords -- a keyword may have both, and neither is
    guaranteed, so this is where "where does a value live" is answered once.
    """
    out = []
    for attr in ("values", "header"):
        holder = getattr(keyword, attr, None)
        if _is_mapping(holder):
            out.append(holder)
    # Card *lists*: a keyword whose body is a run of cards keeps one mapping per
    # card -- a ``*DEFINE_FRICTION`` pair, an ``*INITIAL_STRESS_SOLID``
    # integration point, a ``*DEFORMABLE_TO_RIGID_AUTOMATIC`` switch, a
    # ``*DEFINE_TRANSFORMATION`` option line. Those numbers are the keyword's
    # numbers: a friction decay constant and an initial stress are no less
    # dimensional for being on the tenth card.
    for value in vars(keyword).values():
        if isinstance(value, list) and value and all(_is_mapping(row) for row in value):
            out.extend(value)
    return out


def _scale_include_frame(keyword, field_name: str, factor: float) -> None:
    """Carry a ``*NODE`` coordinate's scaling into its ``*INCLUDE_TRANSFORM`` frame.

    A block in a geometry-transformed include holds the model's coordinates and
    two things to write its own file back with: the coordinates as the file had
    them (:attr:`~HBMToolbox.DynaParser.keywords.node.NodeKeyword.original_coords`)
    and the transform that took them there. The snapshot is lengths of the old
    system: left so, the child was written in it -- 1 m came back as 1, not
    1000 mm. It scales with the columns, axis by axis; the transform is built
    again from the converted ``*DEFINE_TRANSFORMATION``.
    """
    from ...DynaParser.keywords.node import NodeKeyword

    axis = {"x": 0, "y": 1, "z": 2}.get(field_name)
    if axis is None or not isinstance(keyword, NodeKeyword) or factor == 1.0:
        return
    if keyword.original_coords is not None:
        snapshot = np.array(keyword.original_coords, dtype=np.float64)
        snapshot[:, axis] *= factor
        keyword.original_coords = snapshot
    # (the transform itself is re-derived from the converted cards afterwards:
    # UnitConverter._refresh_include_geometry)


def _set(holder, name: str, value) -> None:
    """Write one field back, whichever way its holder accepts.

    A plain dict takes an item assignment; the control keywords' card view
    only takes :meth:`update`, because writing a field there means rewriting
    the verbatim card it sits in.
    """
    try:
        holder[name] = value
    except TypeError:
        holder.update({name: value})


def _tables(keyword) -> list[TableBody]:
    """Every columnar body a keyword holds (``*NODE``'s, a shell's thickness...)."""
    return [value for value in vars(keyword).values()
            if isinstance(value, TableBody)]


def _depth(target) -> int | None:
    """How many parameters the nest under ``target`` indexes, curve included.

    1 for a curve, 2 for the plain table forms, the X of a ``_{X}D`` and the
    NVAR of a ``_COMPACT`` -- None when that is a ``&parameter``.
    """
    from ...DynaParser.keywords.define_table import (
        DefineTable3DKeyword,
        DefineTableCompactKeyword,
        TableKeyword,
    )

    if isinstance(target, DefineTable3DKeyword):
        return target.dimension or 3
    if isinstance(target, DefineTableCompactKeyword):
        return target.variables
    return 2 if isinstance(target, TableKeyword) else 1


def _rows_holding(keyword, field_name: str) -> list[dict]:
    """Each place *field_name* appears in *keyword*, as a mapping.

    A card keyword answers with its values once; a table answers once per row,
    because a block of ``*LOAD_NODE_POINT`` rows may point at a different
    curve -- and at a different DOF -- on every line.
    """
    out = [values for values in _value_dicts(keyword) if field_name in values]
    for body in _tables(keyword):
        if field_name not in body.columns:
            continue
        columns = body.columns
        for index in range(len(body)):
            out.append({name: column[index] for name, column in columns.items()})
    return out


def _column_has_value(column: np.ndarray) -> bool:
    """Whether a column holds anything but zeros and blanks."""
    if column.dtype != object:
        return bool(np.count_nonzero(column))
    return any(token is not None and token != 0 for token in column)


def _where(keyword, field_name: str) -> str:
    """``"*MAT_... 7 LCSS"`` -- a field, named by its keyword and that keyword's id."""
    values = getattr(keyword, "values", None) or {}
    for name in ("mid", "pid", "secid", "cid", "id"):
        if values.get(name) is not None:
            return f"{type(keyword).keyword} {values[name]} {field_name.upper()}"
    return f"{type(keyword).keyword} {field_name.upper()}"


def _id_of(curve, graph) -> object:
    """A curve's id for a message, resolved through the parameters if need be."""
    return graph._resolve_id(curve.header.get("lcid")) or curve.header.get("lcid")


def _format_parameter(value: float, width: int = 10) -> str:
    """A converted parameter value: as many significant figures as the card's
    ten columns hold (up to 15, which drops the float noise of the product).

    >>> _format_parameter(-310.3454), _format_parameter(0.2 * 1000.0)
    ('-310.3454', '200')
    >>> _format_parameter(1.23456789e-9 * 1000.0)
    '1.2346e-06'
    """
    for digits in range(15, 0, -1):
        text = f"{value:.{digits}g}"
        if len(text) <= width:
            return text
    return f"{value:.1g}"


def _expression_factor(value: float) -> str:
    """The multiplier appended to an expression, always a *real* literal.

    ``1000`` and ``1000.0`` are the same number and not the same token: the
    first can be read as an integer, and an expression that goes integer
    part-way through divides like one. Six significant figures is what the
    factors need -- they are ratios of powers of ten -- and the decimal point
    is what says which kind of number this is.

    Examples
    --------
    >>> _expression_factor(1000.0)
    '1000.0'
    >>> _expression_factor(0.001)
    '0.001'
    >>> _expression_factor(1e-09)
    '1e-09'
    """
    text = f"{value:.6g}"
    return text if ("." in text or "e" in text or "E" in text) else f"{text}.0"


def convert_deck(deck, source, target) -> UnitConversionReport:
    """Convert *deck* in place from *source* units to *target* units.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model, modified in place.
    source, target : str or UnitSystem
        e.g. ``"kg-mm-ms"`` and ``"t-mm-s"``.

    Returns
    -------
    UnitConversionReport
        What was converted and what was left; read
        :attr:`~UnitConversionReport.ok` *and* ``complete`` before trusting
        the result.

    Examples
    --------
    >>> from HBMToolbox.DynaParser import read_string
    >>> deck = read_string(
    ...     "*KEYWORD\\n*MAT_ELASTIC\\n"
    ...     "         1  7.85E-06     210.0      0.30\\n*END\\n")
    >>> report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    >>> f'{deck.material(1)["ro"]:.3g}', deck.material(1)["e"]
    ('7.85e-09', 210000.0)
    >>> report.ok and report.complete
    True
    """
    return UnitConverter(deck, source, target).run()
