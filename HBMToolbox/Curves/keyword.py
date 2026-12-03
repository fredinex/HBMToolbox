"""LS-DYNA keyword decks as a curve source: their ``*DEFINE_CURVE`` / ``*DEFINE_TABLE`` cards."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.field import ParameterRef
from HBMToolbox.DynaParser.keywords.define import DefineCurveKeyword
from HBMToolbox.DynaParser.keywords.define_table import (
    DefineTable2DKeyword,
    DefineTable3DKeyword,
    DefineTableKeyword,
)

from .tree import BRANCH, COMPONENT, GROUP, Node

KEYWORD_SUFFIXES = frozenset((".k", ".key", ".dyn", ".kw", ".inc"))


def is_keyword(path: str | Path) -> bool:
    return Path(path).suffix.lower() in KEYWORD_SUFFIXES


class KeywordTree:
    """Curves and nested tables from one deck, including its include files."""

    bulk_noun = "curves"
    #: The x label of its curves: a deck's curve is of strain, displacement, ... -- not of
    #: time, the label of curves that say nothing.
    x_name = "abscissa"
    default_kind = "simulation"

    def __init__(self, path: str | Path):
        self.path = str(Path(path).resolve())
        self.name = Path(path).name
        self.root = Node(GROUP, self.name, ())
        self.deck = DynaParser.read(self.path, keywords=("*DEFINE_CURVE", "*DEFINE_TABLE",
                                                       "*PARAMETER", "*DEFINE_TRANSFORMATION"))
        self.params = self.deck.parameters
        self.curves: dict[str, DefineCurveKeyword] = {}
        self.tables = {}
        self.diagnostics: list[str] = []
        for kw in self.deck.keywords:
            if isinstance(kw, DefineCurveKeyword):
                self.curves[self._ref(kw.lcid)] = kw
            elif isinstance(kw, (DefineTableKeyword, DefineTable2DKeyword,
                                 DefineTable3DKeyword)):
                self.tables[self._ref(kw.tbid)] = kw
                if isinstance(kw, DefineTableKeyword):
                    for curve in kw.curves:
                        self.curves[self._ref(curve.lcid)] = curve
        self._roots = ([self._table_node(t) for t in self.tables.values()] +
                       [self._curve_node(c) for c in self.curves.values()
                        if not self._owned(c)])
        self._inspect_parameters()
        for table in self.tables.values():
            for i, (_, ref) in enumerate(table.entries):
                self._target(table, i, ref)

    @classmethod
    def open(cls, path):
        return cls(path)

    def close(self):
        pass

    def _owned(self, curve):
        return any(curve in t.curves for t in self.tables.values()
                   if isinstance(t, DefineTableKeyword))

    def _curve_node(self, curve, label=None):
        name = f"Curve {curve.lcid}"
        if curve.title:
            name += f"  {curve.title.strip()}"
        missing = [str(value) for value in (*curve.header.values(),
                                            *curve.abscissa, *curve.ordinate)
                   if isinstance(value, ParameterRef) and value.name not in self.params]
        if missing:
            name += "  [" + ", ".join(dict.fromkeys(missing)) + "]"
        return Node(COMPONENT, f"{label}: {name}" if label else name,
                    ("curve", self._ref(curve.lcid)))

    def _table_node(self, table, label=None):
        name = f"Table {table.tbid}"
        if table.title:
            name += f"  {table.title.strip()}"
        missing = [str(value) for value in table.header.values()
                   if isinstance(value, ParameterRef) and value.name not in self.params]
        if missing:
            name += "  [" + ", ".join(dict.fromkeys(missing)) + "]"
        return Node(BRANCH, f"{label}: {name}" if label else name,
                    ("table", self._ref(table.tbid)))

    def _value(self, value, context):
        try:
            resolved = self.params.resolve_ref(value)
            if isinstance(resolved, ParameterRef):
                raise ValueError(str(resolved))
            return float(resolved)
        except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
            name = str(value)
            message = f"{context}: unresolved parameter {name} ({exc})"
            if message not in self.diagnostics:
                self.diagnostics.append(message)
            return None

    def _scale(self, value, context):
        """A scale factor: blank or 0.0 means 1.0, as in LS-DYNA."""
        scale = self._value(1 if value is None else value, context)
        return 1.0 if scale == 0.0 else scale

    def _ref(self, value):
        if isinstance(value, ParameterRef):
            resolved = self._value(value, "Table reference")
            return str(int(resolved)) if resolved is not None else str(value)
        return str(value)

    def _table_label(self, table, value):
        number = self._value(value, f"Table {table.tbid} value")
        if number is None:
            return str(value)
        raw_scale = table.header.get("sfa")
        raw_offset = table.header.get("offa")
        scale = self._scale(raw_scale, f"Table {table.tbid} SFA")
        offset = self._value(0 if raw_offset is None else raw_offset, f"Table {table.tbid} OFFA")
        return (
            f"{scale * (number + offset):g}"
            if scale is not None and offset is not None
            else str(value)
        )

    def _inspect_parameters(self):
        for curve in self.curves.values():
            for key in ("lcid", "sfa", "sfo", "offa", "offo"):
                value = curve.header.get(key)
                if isinstance(value, ParameterRef):
                    self._value(value, f"Curve {curve.lcid} {key.upper()}")
            for value in (*curve.abscissa, *curve.ordinate):
                if isinstance(value, ParameterRef):
                    self._value(value, f"Curve {curve.lcid} point")
        for table in self.tables.values():
            for key in ("tbid", "sfa", "offa"):
                value = table.header.get(key)
                if isinstance(value, ParameterRef):
                    self._value(value, f"Table {table.tbid} {key.upper()}")
            for value, _ in table.entries:
                if isinstance(value, ParameterRef):
                    self._value(value, f"Table {table.tbid} value")

    def _target(self, table, index, ref):
        if isinstance(table, DefineTableKeyword):
            target = table.curves[index] if index < len(table.curves) else None
        else:
            collection = self.curves if isinstance(table, DefineTable2DKeyword) else self.tables
            target = collection.get(self._ref(ref))
        if target is None:
            kind = (
                "curve"
                if isinstance(table, (DefineTableKeyword, DefineTable2DKeyword))
                else "table"
            )
            message = f"Table {table.tbid}: missing {kind} {ref}"
            if message not in self.diagnostics:
                self.diagnostics.append(message)
        return target

    def children(self, node, text=""):
        if not node.path:
            kids = self._roots
        elif node.path[0] == "table":
            table = self.tables.get(node.path[1])
            kids = []
            if table is not None:
                for i, (value, ref) in enumerate(table.entries):
                    target = self._target(table, i, ref)
                    label = self._table_label(table, value)
                    if isinstance(target, DefineCurveKeyword):
                        kids.append(self._curve_node(target, label))
                    elif target is not None:
                        kids.append(self._table_node(target, label))
                    else:
                        kids.append(Node("missing", f"{label}: missing {ref}",
                                         ("missing", node.path[1], str(i))))
        else:
            kids = []
        return [n for n in kids if text.lower() in n.label.lower()] if text else kids

    def matching(self, text):
        words = text.lower().split()
        found = [n for n in self._roots if all(w in n.label.lower() for w in words)]
        return found[:2000], len(found) > 2000

    def entity_label(self, path, entity):
        return ""

    def entity_key(self, path, entity):
        return None

    def find_entity(self, path, key):
        return None

    def find_same(self, path, key):
        return (tuple(path), None) if len(path) == 2 and path[0] == "curve" \
            and path[1] in self.curves else None

    def is_table_node(self, node):
        return node.path[:1] == ("table",)

    def bulk(self, node):
        if not self.is_table_node(node):
            return None
        found = []
        def visit(table, seen):
            if self._ref(table.tbid) in seen:
                return
            seen = seen | {self._ref(table.tbid)}
            for i, (_, ref) in enumerate(table.entries):
                target = self._target(table, i, ref)
                if isinstance(target, DefineCurveKeyword):
                    found.append((("curve", self._ref(target.lcid)), None))
                elif target is not None:
                    visit(target, seen)
        table = self.tables.get(node.path[1])
        if table is not None:
            visit(table, set())
        return None, list(dict.fromkeys(found))

    def read_curve(self, path, entity=None):
        curve = self.curves[path[1]]
        def factor(key, default):
            raw = curve.header.get(key)
            if raw is None:
                return default
            value = self._value(raw, f"Curve {curve.lcid} {key.upper()}")
            if value is None:
                raise ValueError(f"unresolved {key.upper()} {raw} in curve {curve.lcid}")
            if key in ("sfa", "sfo") and value == 0.0:
                return 1.0  # LS-DYNA: a scale factor of 0.0 means 1.0
            return value
        def points(values):
            result = [self._value(value, f"Curve {curve.lcid} point") for value in values]
            if any(value is None for value in result):
                raise ValueError(f"unresolved point parameter in curve {curve.lcid}")
            return np.asarray(result, dtype=float)
        x = points(curve.abscissa)
        y = points(curve.ordinate)
        return (factor("sfa", 1) * x + factor("offa", 0),
                factor("sfo", 1) * y + factor("offo", 0))

    def read_all(self, path):
        raise ValueError("keyword curves have independent x arrays")

    def read_table_3d(self, path):
        """Return labelled XYZ lines, preserving each table entry and its scaling.

        Nested tables contribute their own curve-entry values on X.
        Legend labels contain only the scaled table value.
        """
        lines = []

        def visit(table, seen):
            key = self._ref(table.tbid)
            if key in seen:
                raise ValueError(f"Cyclic table reference at table {key}")
            for index, (value, ref) in enumerate(table.entries):
                target = self._target(table, index, ref)
                if target is None:
                    kind = "curve" if isinstance(table, (DefineTableKeyword,
                                                          DefineTable2DKeyword)) else "table"
                    raise ValueError(f"Table {key}: missing {kind} {ref}")
                label = self._table_label(table, value)
                if isinstance(target, DefineCurveKeyword):
                    raw = self._value(value, f"Table {key} value")
                    scale = table.header.get("sfa")
                    offset = table.header.get("offa")
                    scale = self._scale(scale, f"Table {key} SFA")
                    offset = self._value(0 if offset is None else offset, f"Table {key} OFFA")
                    if raw is None or scale is None or offset is None:
                        raise ValueError(f"Unresolved value or scaling in table {key}")
                    y, z = self.read_curve(("curve", self._ref(target.lcid)))
                    x = np.full(y.shape, scale * (raw + offset), dtype=float)
                    lines.append((label, x, y, z))
                else:
                    visit(target, seen | {key})

        visit(self.tables[path[1]], set())
        if not lines:
            raise ValueError("The table contains no curves")
        return lines
