"""HBMToolbox.Tools.summary -- what a deck holds, in a page rather than a model.

:func:`summarize` reduces a deck to what a reader needs first: which files it
is made of, how many nodes and elements of which kind, which parts carry the
mesh (with their section and material), which material and section types,
sets, contacts and constraints it uses, what the reader could not model, and
what could not be found. The result is a :class:`DeckSummary`, printable as
text (:meth:`DeckSummary.text`) and serialisable as plain data
(:meth:`DeckSummary.to_dict`).

It is **bounded by construction**. A whole-body HBM has thousands of parts,
and a part table that long is not a summary; every list here is cut to the
``top`` largest entries, and every cut says so -- ``parts_total`` beside the
rows shown, and the same for files, parameters and keyword names -- so a
truncated list is never read as the whole of it.

Two kinds of content are kept apart. **Names and ids** (file names, part ids
and titles, keyword names) are always in. **Values** -- the model's bounding
box, parameter values, the termination time -- are in only with
``values=True`` (the default). The summary is meant to be handed to readers
that should not see more of a model than they need, a language model among
them, and whether a value is disclosed is then a decision the caller makes in
one place.

Two things it reports because a count alone would hide them: elements whose
part id no ``*PART`` defines, and parts that own no element. Both are real
states of a deck under construction and both read as a smaller model than the
one intended; neither is an error this module decides about --
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate` does.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import summarize

    summary = summarize(read("main.k"), top=15)
    print(summary.text())
    summary.to_dict()          # plain dict / list / str / int / float, JSON-ready
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from ..DynaParser import Deck
from ..DynaParser.keywords.control import ControlTermination
from ..DynaParser.keywords.element import _ElementKeyword
from ..DynaParser.keywords.node import NodeKeyword
from ..DynaParser.keywords.part import PartCompositeKeyword

#: The default length of every list in a summary.
TOP = 20


@dataclass(frozen=True)
class PartRow:
    """One row of the part table.

    Attributes
    ----------
    pid : int
    title : str
        The part's heading line, stripped.
    elements : int
        How many elements carry this part id, over every element keyword.
    element_types : tuple of str
        The element keywords those come from (``*ELEMENT_SHELL``, ...).
    secid, mid : int or None
        As the ``*PART`` card writes them.
    section, material : str or None
        The keyword name of that section / material, or None where the deck
        does not define the id.
    layers : tuple of (mid, material name or None)
        A ``*PART_COMPOSITE``'s layer materials, each once (it has no section
        and no single MID: ``secid`` and ``mid`` are None).
    """

    pid: int
    title: str
    elements: int
    element_types: tuple[str, ...]
    secid: int | None
    section: str | None
    mid: int | None
    material: str | None
    layers: tuple = ()


@dataclass
class DeckSummary:
    """The result of :func:`summarize`; see the module docstring.

    Every ``*_total`` beside a list is the length the list would have had
    without the ``top`` cut. Counters (``elements``, ``materials``, ...) are
    ``{keyword name: count}`` and are never cut: there are few keyword names
    even where there are many keywords.
    """

    source: str | None = None
    top: int = TOP
    values_included: bool = True
    keywords: int = 0
    files: list[tuple[str, int]] = field(default_factory=list)
    files_total: int = 0
    unresolved_includes: list[tuple[str, str]] = field(default_factory=list)
    nodes: int = 0
    elements: dict[str, int] = field(default_factory=dict)
    parts: list[PartRow] = field(default_factory=list)
    parts_total: int = 0
    parts_without_elements: int = 0
    undefined_part_ids: list[int] = field(default_factory=list)
    undefined_part_elements: int = 0
    materials: dict[str, int] = field(default_factory=dict)
    sections: dict[str, int] = field(default_factory=dict)
    sets: dict[str, int] = field(default_factory=dict)
    contacts: dict[str, int] = field(default_factory=dict)
    constraints: dict[str, int] = field(default_factory=dict)
    curves: int = 0
    parameters: list[str] = field(default_factory=list)
    parameters_total: int = 0
    parameter_values: dict[str, object] = field(default_factory=dict)
    unsupported: dict[str, int] = field(default_factory=dict)
    keyword_names: list[tuple[str, int]] = field(default_factory=list)
    keyword_names_total: int = 0
    termination_time: float | None = None
    bounding_box: tuple[tuple[float, float, float],
                        tuple[float, float, float]] | None = None

    @property
    def element_count(self) -> int:
        """All elements, over every element keyword."""
        return sum(self.elements.values())

    def to_dict(self) -> dict:
        """The summary as plain data (dict, list, str, int, float, None) --
        ``json.dumps`` takes it as it is."""
        out = asdict(self)
        out["parts"] = [asdict(row) | {"element_types": list(row.element_types),
                                       "layers": [list(layer) for layer in row.layers]}
                        for row in self.parts]
        out["files"] = [list(item) for item in self.files]
        out["unresolved_includes"] = [list(item) for item in self.unresolved_includes]
        out["keyword_names"] = [list(item) for item in self.keyword_names]
        if self.bounding_box is not None:
            out["bounding_box"] = [list(corner) for corner in self.bounding_box]
        out["parameter_values"] = {name: _plain(value) for name, value
                                   in self.parameter_values.items()}
        return out

    def text(self) -> str:
        """A compact, sectioned text rendering -- the whole summary, one page."""
        lines = [f"deck: {self.source or '(not read from a file)'}"
                 f"  --  {self.keywords} keyword(s), {self.nodes} node(s), "
                 f"{self.element_count} element(s), {self.parts_total} part(s)"]
        if self.files_total > 1:
            lines.append(_heading("files", len(self.files), self.files_total))
            lines += [f"  {name}  ({count} keyword(s))" for name, count in self.files]
        if self.unresolved_includes:
            lines.append(f"not found: {len(self.unresolved_includes)} include(s)")
            lines += [f"  {path}  (asked for in {parent})"
                      for path, parent in self.unresolved_includes]
        if self.elements:
            lines.append("elements:")
            lines += [f"  {name:<40} {count}" for name, count in self.elements.items()]
        if self.parts_total:
            lines.append(_heading("parts, largest first", len(self.parts),
                                  self.parts_total))
            for row in self.parts:
                types = ", ".join(t.removeprefix("*ELEMENT_") for t in row.element_types)
                if row.layers:
                    props = (f"composite, mat {', '.join(_ref(m, n) for m, n in row.layers)}")
                else:
                    props = (f"sec {_ref(row.secid, row.section)}  "
                             f"mat {_ref(row.mid, row.material)}")
                lines.append(
                    f"  {row.pid:>9}  {row.title[:40]:<40} {row.elements:>8}  "
                    f"{types or '-'}  {props}")
        if self.parts_without_elements:
            lines.append(f"parts without elements: {self.parts_without_elements}")
        if self.undefined_part_ids:
            ids = ", ".join(str(p) for p in self.undefined_part_ids[:self.top])
            more = (f" ... ({len(self.undefined_part_ids)} in all)"
                    if len(self.undefined_part_ids) > self.top else "")
            lines.append(f"elements in undefined parts: {self.undefined_part_elements}"
                         f" (part id(s) {ids}{more})")
        for label, counter in (("materials", self.materials),
                               ("sections", self.sections), ("sets", self.sets),
                               ("contacts", self.contacts),
                               ("constraints", self.constraints),
                               ("not modelled here (kept verbatim)", self.unsupported)):
            if counter:
                lines.append(f"{label}:")
                lines += [f"  {name:<40} {count}" for name, count in counter.items()]
        if self.curves:
            lines.append(f"curves / tables: {self.curves}")
        if self.parameters_total:
            lines.append(_heading("parameters", len(self.parameters),
                                  self.parameters_total))
            for name in self.parameters:
                value = self.parameter_values.get(name)
                lines.append(f"  {name}" + (f" = {value}" if name in
                                            self.parameter_values else ""))
        if self.termination_time is not None:
            lines.append(f"termination time: {self.termination_time:g}")
        if self.bounding_box is not None:
            lo, hi = self.bounding_box
            lines.append("bounding box: (" + ", ".join(f"{v:.6g}" for v in lo)
                         + ") .. (" + ", ".join(f"{v:.6g}" for v in hi) + ")")
        if not self.values_included:
            lines.append("(values left out: no bounding box, parameter values or "
                         "termination time)")
        return "\n".join(lines)

    __str__ = text


def summarize(deck: Deck, *, top: int = TOP, values: bool = True) -> DeckSummary:
    """Summarise ``deck`` into a :class:`DeckSummary`.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
    top : int
        The length of every list (parts, files, parameters, keyword names).
        Counters of keyword names are never cut.
    values : bool
        Whether to include values -- bounding box, parameter values, the
        termination time -- beside the names and ids that are always in.
    """
    if not isinstance(deck, Deck):
        raise TypeError("summarize expects a Deck")
    if top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    graph = deck.graph
    out = DeckSummary(top=top, values_included=values, keywords=len(deck.keywords))

    _files(deck, out, top)
    _mesh(deck, graph, out, top)

    out.materials = _by_name(graph.materials.values())
    out.sections = _by_name(graph.sections.values())
    for label, sets in (("node", graph.node_sets), ("part", graph.part_sets),
                        ("shell", graph.shell_sets), ("solid", graph.solid_sets),
                        ("segment", graph.segment_sets)):
        if sets:
            out.sets[label] = len(sets)
    out.contacts = _by_name(deck.filter("*CONTACT"))
    out.constraints = _by_name(deck.filter("*CONSTRAINED"))
    out.curves = len(graph.curves)
    out.unsupported = _by_name(deck.model_unsupported)

    names = Counter(kw.name.upper() for kw in deck.keywords)
    out.keyword_names_total = len(names)
    out.keyword_names = sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))[:top]

    table = deck.parameters
    all_names = sorted(table.names())
    out.parameters_total = len(all_names)
    out.parameters = all_names[:top]
    if values:
        for name in out.parameters:
            try:
                out.parameter_values[name] = table.resolve(name)
            except (KeyError, ValueError):
                out.parameter_values[name] = "(does not resolve)"
        for kw in deck.keywords:
            if isinstance(kw, ControlTermination):
                endtim = graph.value(kw.values.get("endtim"))
                if isinstance(endtim, (int, float)):
                    out.termination_time = float(endtim)
        _, xyz = deck.geometry.node_coordinate_table()
        if len(xyz):
            out.bounding_box = (tuple(float(v) for v in xyz.min(0)),
                                tuple(float(v) for v in xyz.max(0)))
    return out


# -- the parts ------------------------------------------------------------------

def _files(deck, out: DeckSummary, top: int) -> None:
    if deck.includes is not None:
        master = deck.includes.master
        out.source = master.filename
        files = [(f.filename, sum(1 for kw in f.keywords)) for f in deck.includes]
        out.files_total = len(files)
        out.files = sorted(files, key=lambda item: -item[1])[:top]
    else:
        out.files_total = 1
    out.unresolved_includes = [(u.path_text, u.parent)
                               for u in deck.unresolved_includes][:top]


def _mesh(deck, graph, out: DeckSummary, top: int) -> None:
    """Nodes, elements by keyword, and the part table."""
    per_part: dict[int, int] = {}
    types: dict[int, set[str]] = {}
    elements: Counter = Counter()
    for kw in deck.keywords:
        if isinstance(kw, NodeKeyword):
            out.nodes += len(kw.table)
            continue
        if not isinstance(kw, _ElementKeyword) or not len(kw.table):
            continue
        elements[kw.name.upper()] += len(kw.table)
        if not any(f.name == "pid" for f in type(kw).FIELDS):
            continue                          # *ELEMENT_PLOTEL: no part
        pids, counts = np.unique(np.asarray(kw.table.column("pid"), dtype=np.int64),
                                 return_counts=True)
        for pid, count in zip(pids.tolist(), counts.tolist(), strict=True):
            per_part[pid] = per_part.get(pid, 0) + count
            types.setdefault(pid, set()).add(kw.name.upper())
    out.elements = dict(sorted(elements.items(), key=lambda kv: (-kv[1], kv[0])))

    parts = graph.parts
    undefined = sorted(p for p in per_part if p not in parts)
    out.undefined_part_ids = undefined
    out.undefined_part_elements = sum(per_part[p] for p in undefined)
    out.parts_total = len(parts)
    out.parts_without_elements = sum(1 for p in parts if p not in per_part)

    ranked = sorted(parts, key=lambda p: (-per_part.get(p, 0), _sort_key(p)))[:top]
    for pid in ranked:
        kw = parts[pid]
        secid, mid = (_as_id(graph.value(kw.get("secid"))),    # a &parameter too
                      _as_id(graph.value(kw.get("mid"))))
        section = graph.sections.get(secid) if secid is not None else None
        material = graph.materials.get(mid) if mid is not None else None
        out.parts.append(PartRow(
            pid=int(pid), title=(kw.title or "").strip(),
            elements=per_part.get(pid, 0),
            element_types=tuple(sorted(types.get(pid, ()))),
            secid=secid, section=None if section is None else _type_name(section),
            mid=mid, material=None if material is None else _type_name(material),
            layers=tuple((m, _type_name(graph.materials[m]) if m in graph.materials else None)
                         for m in kw.material_ids) if isinstance(kw, PartCompositeKeyword)
            else ()))


# -- helpers --------------------------------------------------------------------

def _type_name(kw) -> str:
    """The keyword's name without a ``_TITLE`` option: a title is how a card is
    presented, not what kind of material / section / contact it is."""
    return kw.name.upper().removesuffix("_TITLE")


def _by_name(keywords) -> dict[str, int]:
    """``{keyword name: count}``, most frequent first, ``_TITLE`` folded in."""
    counts = Counter(_type_name(kw) for kw in keywords)
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _as_id(value) -> int | None:
    if isinstance(value, float) and value.is_integer():   # an R parameter's value
        return int(value)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _sort_key(pid):
    """Order ids that may be ints or unresolved ``&parameters`` without raising."""
    return (0, pid, "") if isinstance(pid, (int, np.integer)) else (1, 0, str(pid))


def _ref(ident, name) -> str:
    if ident is None:
        return "-"
    return f"{ident} {name.removeprefix('*')}" if name else f"{ident} (undefined)"


def _heading(label: str, shown: int, total: int) -> str:
    return (f"{label}: {total}" if shown == total
            else f"{label}: {shown} of {total} shown")


def _plain(value):
    """A parameter value as JSON-ready data."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    return str(value)
