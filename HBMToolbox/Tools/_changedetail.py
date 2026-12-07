"""Where a difference lives -- the part of :mod:`HBMToolbox.Tools.change` that finds it.

A bare id list ("node 4711 moved") is not enough to *find* a change in a deck
split across a dozen include files. This module answers where each difference
sits and what it looks like:

* :func:`entity_kind` / :data:`SCOPES` -- the coarse kind of an entity (nodes,
  shells, materials, contacts, ...) and named bundles of kinds that reference
  each other, for restricting a check to part of the model;
* :func:`family_files` -- the include files holding a family's changed
  entities, and for mesh entities the part each belongs to;
* :class:`SourceIndex` -- ``file:line`` and the line itself, by re-reading the
  deck's files as text (the parser keeps a keyword's file, not its line);
* :func:`card_lines` -- a card as both decks hold it, only the lines that differ.

Formerly the body of ``scripts/compareModels.py``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .._arrays import sorted_unique

#: The coarse kinds of entity, in report order.
ENTITY_KINDS = ("nodes", "shells", "solids", "beams", "discretes", "masses",
                "parts", "materials", "sections", "hourglasses",
                "curves", "coordinates", "sets", "contacts", "parameters", "other")

#: Named bundles of kinds that reference each other -- a part its section,
#: hourglass and material, a material its curves, a contact its sets.
SCOPES = {
    "all": ENTITY_KINDS,
    "mesh": ("nodes", "shells", "solids", "beams", "discretes", "masses"),
    "materials": ("materials", "curves"),
    "parts": ("parts", "sections", "hourglasses", "materials"),
    "contacts": ("contacts", "sets"),
}

#: Element family (``kw.kind``, the head of an entity label) -> its kind.
ELEMENT_KIND = {"shell": "shells", "solid": "solids", "beam": "beams",
                "discrete": "discretes", "mass": "masses"}

#: File-structure markers, which the comparison leaves out as well.
STRUCTURAL_MARKERS = frozenset({"*KEYWORD", "*END"})

#: Keyword name -> ``(family, lines per entity)`` for the source scan; the
#: families match ``kw.kind``. ``*ELEMENT_SHELL_THICKNESS`` interleaves a second
#: card per element, so its rows are two lines apart.
SCAN_FAMILIES = {
    "*NODE": ("node", 1),
    "*ELEMENT_SOLID": ("solid", 1),
    "*ELEMENT_SHELL": ("shell", 1),
    "*ELEMENT_SHELL_THICKNESS": ("shell", 2),
    "*ELEMENT_BEAM": ("beam", 1),
    "*ELEMENT_DISCRETE": ("discrete", 1),
    "*ELEMENT_MASS": ("mass", 1),
    "*ELEMENT_PLOTEL": ("plotel", 1),
    "*ELEMENT_SEATBELT": ("seatbelt", 1),
}
_ROW_FAMILIES = {family for family, _ in SCAN_FAMILIES.values()}

#: Longest source line echoed before it is elided.
LINE_WIDTH = 110


def resolve_scope(names) -> list[str]:
    """Scope names and kinds -> the kinds, in report order; ``ValueError`` on an unknown one."""
    if names is None:
        return list(ENTITY_KINDS)
    if isinstance(names, str):
        names = names.replace(",", " ").split()
    wanted = [n.strip().lower() for n in names]
    unknown = [n for n in wanted if n not in SCOPES and n not in ENTITY_KINDS]
    if unknown:
        raise ValueError(f"unknown scope {', '.join(unknown)}; choose from "
                         f"{', '.join(SCOPES)} or a kind ({', '.join(ENTITY_KINDS)})")
    selected = {kind for n in wanted for kind in SCOPES.get(n, (n,))}
    return [k for k in ENTITY_KINDS if k in selected]


def keyword_name_kind(name: str) -> str:
    """The kind of a ``*KEYWORD``-named entity."""
    up = name.upper()
    for prefix, kind in (("*MAT", "materials"), ("*SECTION", "sections"),
                         ("*HOURGLASS", "hourglasses"), ("*PART", "parts"),
                         (("*DEFINE_CURVE", "*DEFINE_TABLE"), "curves"),
                         ("*DEFINE_COORDINATE", "coordinates"), ("*SET", "sets"),
                         ("*CONTACT", "contacts")):
        if up.startswith(prefix):
            return kind
    return "other"


def entity_kind(entity: str) -> str:
    """The kind of a :class:`~HBMToolbox.DynaParser.compare.Difference` entity label.

    Labels are ``"node <id>"``, ``"parameter <name>"``, ``"<family> <id>"`` for
    elements (``shell 5``) and ``"<*KEYWORD> <id>"`` for everything else.
    """
    head = entity.split(" ", 1)[0]
    if head == "node":
        return "nodes"
    if head == "parameter":
        return "parameters"
    if head in ELEMENT_KIND:
        return ELEMENT_KIND[head]
    if head.startswith("*"):
        return keyword_name_kind(head)
    return "other"          # a rarer element family (plotel, seatbelt, ...)


def keyword_kind(kw) -> str:
    """The kind of a keyword *object* -- the same split as for its entities."""
    from ..DynaParser.keywords.element import _ElementKeyword
    from ..DynaParser.keywords.node import NodeKeyword
    from ..DynaParser.keywords.parameter import _ParameterBase

    if isinstance(kw, NodeKeyword):
        return "nodes"
    if isinstance(kw, _ElementKeyword):
        return ELEMENT_KIND.get(kw.kind, "other")
    if isinstance(kw, _ParameterBase):
        return "parameters"
    return keyword_name_kind(kw.name)


def keyword_counts(deck, kinds) -> Counter:
    """How many blocks of each ``*KEYWORD`` name the deck holds, in ``kinds``."""
    kinds = set(kinds)
    return Counter(kw.name for kw in deck.keywords
                   if kw.name.upper() not in STRUCTURAL_MARKERS and keyword_kind(kw) in kinds)


def family_total(deck, family: str) -> int:
    """How many entities of a family (``node``, ``shell``, ``*MAT_ELASTIC``) the deck holds."""
    from ..DynaParser.keywords.element import _ElementKeyword
    from ..DynaParser.keywords.node import NodeKeyword
    from ..DynaParser.keywords.parameter import _ParameterBase

    total = 0
    for kw in deck.keywords:
        if family == "node":
            total += len(kw.table) if isinstance(kw, NodeKeyword) else 0
        elif family == "parameter":
            total += len(kw.entries) if isinstance(kw, _ParameterBase) else 0
        elif isinstance(kw, _ElementKeyword):
            total += len(kw.table) if kw.kind == family else 0
        elif family.startswith("*") and _strip_title(kw.name) == family:
            total += _entities_in(kw)
    return total


def _entities_in(kw) -> int:
    """How many entities a keyword block is: the rows of a keyed table (each row
    is one, ``*BOUNDARY_SPC_NODE nid=2``), else 1."""
    for attr, mode in (getattr(type(kw), "compare_collections", None) or {}).items():
        if mode.startswith("keyed"):
            rows = getattr(kw, attr, None)
            return len(rows) if rows is not None else 0
    return 1


def _strip_title(name: str) -> str:
    up = name.upper()
    return up[:-6] if up.endswith("_TITLE") else up


# -- where the entities of a family live -------------------------------------------- #

def source_file(kw) -> str | None:
    """The include file a keyword was read from (``None`` if unknown)."""
    include = getattr(kw, "source_include", None)
    return getattr(include, "filename", None) if include is not None else None


def title_of(kw) -> str:
    """A card's title, trimmed (``""`` when it has none)."""
    title = getattr(kw, "title", None)
    return title.strip() if isinstance(title, str) else ""


def part_label(deck, pid: int) -> str:
    """``"10201 femur cortical"`` -- a part id with its title, when it has one."""
    part = deck.part(pid)
    title = title_of(part) if part is not None else ""
    return f"{pid} {title}" if title else str(pid)


def member(sorted_ids: np.ndarray, values) -> np.ndarray:
    """``np.isin(values, sorted_ids)`` for sorted, unique ``sorted_ids``.

    For one id set asked against many blocks: ``np.isin`` sorts both sides on
    every call, and a model has a block per part -- over THUMS's 2366 blocks
    and a whole-model change that was minutes (147 s of a renumbering's check,
    15 min of a moved model's ``detail``). Searching the sorted set is
    ``O(len(values) log n)`` per block.
    """
    values = np.asarray(values, dtype=np.int64)
    if not len(sorted_ids):
        return np.zeros(values.shape, dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_ids, values), len(sorted_ids) - 1)
    return sorted_ids[pos] == values


def mesh_files(deck, family: str, ids) -> tuple[Counter, dict[int, int]]:
    """``(file counts, part of each id)`` for the ``family`` entities with these ids.

    A node has no part of its own; it is attributed through the elements using
    it, the first part found winning.
    """
    from ..DynaParser.keywords.element import _ElementKeyword
    from ..DynaParser.keywords.node import NodeKeyword

    files: Counter = Counter()
    part_of: dict[int, int] = {}
    if not ids:
        return files, part_of
    wanted = sorted_unique(np.fromiter(ids, dtype=np.int64, count=len(ids)))
    for kw in deck.keywords:
        if family == "node" and isinstance(kw, NodeKeyword):
            if len(kw.table):
                hits = member(wanted, kw.table.column("nid"))
                if hits.any():
                    files[source_file(kw) or "?"] += int(hits.sum())
        elif isinstance(kw, _ElementKeyword) and len(kw.table):
            has_pid = "pid" in {f.name for f in kw.FIELDS}
            if kw.kind == family:
                hits = member(wanted, kw.ids)
                if not hits.any():
                    continue
                files[source_file(kw) or "?"] += int(hits.sum())
                if has_pid:
                    for eid, pid in zip(kw.ids[hits].tolist(),
                                        kw.table.column("pid")[hits].tolist(), strict=True):
                        part_of[int(eid)] = int(pid)
            elif family == "node" and has_pid:
                # connectivity is rebuilt on every access: read it once
                conn = kw.connectivity
                hits = member(wanted, conn)
                if not hits.any():
                    continue
                rows, _ = np.nonzero(hits)
                pids = np.asarray(kw.table.column("pid"))[rows]
                for nid, pid in zip(conn[hits].tolist(), pids.tolist(), strict=True):
                    part_of.setdefault(int(nid), int(pid))
    return files, part_of


def parameter_files(deck, labels) -> Counter:
    """Include-file counts for ``parameter <name>`` entities."""
    from ..DynaParser.keywords.parameter import _ParameterBase

    files: Counter = Counter()
    for kw in deck.keywords:
        if isinstance(kw, _ParameterBase):
            for entry in kw.entries:
                if f"parameter {entry.name}" in labels:
                    files[source_file(kw) or "?"] += 1
    return files


def keyword_indexes(old, new) -> tuple[dict, dict]:
    """``{entity label: keyword}`` per deck for the card keywords.

    Uses the comparison's own index and id-less matching, so the labels are
    exactly those the differences carry and a ``#n`` block is the keyword it
    was matched with.
    """
    from ..DynaParser.compare import _keyword_index, _label, _match_unkeyed

    keyed_old, keyed_new = _keyword_index(old), _keyword_index(new)
    index_old: dict = {}
    index_new: dict = {}
    for ident, kw in keyed_old.items():
        # a keyword paired by id namespace is named after the new deck's keyword
        index_old[_label(ident, keyed_new.get(ident, kw))] = kw
    for ident, kw in keyed_new.items():
        index_new[_label(ident, kw)] = kw
    for label, kw_a, kw_b, _, _ in _match_unkeyed(old, new):
        if kw_a is not None:
            index_old[label] = kw_a
        if kw_b is not None:
            index_new[label] = kw_b
    return index_old, index_new


# -- file:line -------------------------------------------------------------------- #

class SourceIndex:
    """``entity -> (file, line, text)``, by scanning the deck's files as text.

    Only the entities in ``wanted`` are looked for. Bulk rows (``*NODE``,
    ``*ELEMENT_*``) by their leading id -- :data:`SCAN_FAMILIES` says how many
    lines a row spans; id-keyed cards by the first line of the block whose
    leading field is the id; ``*PARAMETER`` definitions by name. A repeated id
    keeps its last definition, as the comparison does. Entities matched by
    content (``#n``) are not located.
    """

    def __init__(self, deck, wanted) -> None:
        self.locations: dict[str, tuple[str, int, str]] = {}
        self._rows: dict[str, set[int]] = defaultdict(set)
        self._cards: dict[str, set[int]] = defaultdict(set)
        self._params: set[str] = set()
        for label in wanted:
            head, _, tail = label.rpartition(" ")
            if head == "parameter":
                self._params.add(tail)
                continue
            try:
                ident = int(tail)
            except ValueError:
                continue
            if head.startswith("*"):
                self._cards[head.upper()].add(ident)
            elif head in _ROW_FAMILIES:
                self._rows[head].add(ident)
        if not (self._rows or self._cards or self._params):
            return
        for include in getattr(deck, "includes", None) or ():
            path = getattr(include, "resolved", None)
            if path is None or not Path(path).is_file():
                continue
            try:
                text = Path(path).read_text(errors="replace")
            except OSError:
                continue
            self._scan(include.filename, text.splitlines())

    def get(self, entity: str):
        """``(file, line, text)`` for ``entity``, or ``None``."""
        return self.locations.get(entity)

    @staticmethod
    def _name_tokens(line: str) -> list[str]:
        """Candidate ``*PARAMETER`` names on a line, type flag stripped (``Rfac`` -> ``fac``)."""
        fields = line.replace(",", " ").split()
        fields += [line[i:i + 10].strip() for i in range(0, len(line), 10)]
        return [f[1:] for f in fields if len(f) > 1]

    @staticmethod
    def _leading_int(line: str, width: int) -> int | None:
        try:
            return int(line[:width])
        except ValueError:
            token = line.replace(",", " ").split()
            try:
                return int(token[0]) if token else None
            except ValueError:
                return None

    def _scan(self, filename: str, lines: list[str]) -> None:
        family, step, row, block = None, 1, 0, ""
        card_ids, param_block = None, False
        seen_in_block: set[int] = set()
        for index, line in enumerate(lines):
            if line.startswith("*"):
                block = line.strip().split()[0].upper()
                family, step = SCAN_FAMILIES.get(block, (None, 1))
                if family is not None and not self._rows.get(family):
                    family = None
                card_ids = self._cards.get(block)
                param_block = bool(self._params) and block.startswith("*PARAMETER")
                seen_in_block = set()
                row = 0
                continue
            if not line.strip() or line.lstrip().startswith("$"):
                continue
            if param_block:
                for name in self._name_tokens(line):
                    if name in self._params:
                        self.locations[f"parameter {name}"] = (filename, index + 1, line)
            elif family is not None:
                if row % step == 0:                # a row's first line carries the id
                    eid = self._leading_int(line, 8)
                    if eid is not None and eid in self._rows[family]:
                        self.locations[f"{family} {eid}"] = (filename, index + 1, line)
                row += 1
            elif card_ids:
                ident = self._leading_int(line, 10)
                if ident is not None and ident in card_ids and ident not in seen_in_block:
                    # the block's own card, not a later one of a multi-definition block
                    seen_in_block.add(ident)
                    self.locations[f"{block} {ident}"] = (filename, index + 1, line)


# -- one entity spelled out ---------------------------------------------------------- #

@dataclass
class Detail:
    """One changed, added or removed entity, spelled out.

    ``fields`` are ``(field, old, new)``; ``values`` what a whole-entity
    add/remove carried; ``where`` maps ``"old"``/``"new"`` to ``(file, line,
    text)``; ``card`` the card lines that differ, ``(side, text)``.
    """

    entity: str
    kind: str                                   # changed / added / removed
    note: str = ""                              # the part, or the card's title
    fields: list = field(default_factory=list)
    values: dict | None = None
    where: dict = field(default_factory=dict)
    card: list = field(default_factory=list)

    def lines(self, indent: str = "") -> list[str]:
        out = [f"{indent}{self.entity}" + (f"  [{self.note}]" if self.note else "")]
        inner = indent + "  "
        if self.fields:
            out += [f"{inner}{fld}: {old} -> {new}" for fld, old, new in self.fields]
        elif self.values:
            out.append(inner + _payload(self.values))
        if self.card:
            spots = [f"{loc[0]}:{loc[1]}" for loc in self.where.values()]
            if len(spots) == 2 and spots[0] == spots[1]:
                out.append(f"{inner}at   {spots[0]}  (both decks)")
            else:
                out += [f"{inner}{side}  {loc[0]}:{loc[1]}" for side, loc in self.where.items()]
            out += [f"{inner}{side} | {text}" for side, text in self.card]
        else:
            out += [_source_line(side, loc, inner) for side, loc in self.where.items()]
        return out


def _payload(values: dict, limit: int = 10) -> str:
    items = [(k, v) for k, v in values.items() if not k.startswith("*") and v is not None]
    text = ", ".join(f"{k}={v}" for k, v in items[:limit])
    return text + (", ..." if len(items) > limit else "")


def _source_line(side: str, location, indent: str) -> str:
    filename, lineno, text = location
    text = text.rstrip()
    if len(text) > LINE_WIDTH:
        text = text[:LINE_WIDTH - 3] + "..."
    return f"{indent}{side}  {filename}:{lineno} | {text}"


def _card_text(kw, limit: int = 40) -> list[str]:
    if kw is None:
        return []
    try:
        return [str(line) for line in kw.write()][:limit]
    except Exception:            # noqa: BLE001 -- a card that cannot be rendered is not
        return []                # worth failing a report over


def card_lines(old_kw, new_kw, limit: int = 6) -> list[tuple[str, str]]:
    """A card as both decks hold it: only the lines that differ, or all of a one-sided one.

    Rendered from the parsed keyword, since a changed field may sit several
    lines below the id line the source index anchors on.
    """
    old, new = _card_text(old_kw), _card_text(new_kw)
    if old and new:
        rows = [(a, b) for a, b in zip_longest(old, new, fillvalue="") if a != b]
        out = [pair for a, b in rows[:limit] for pair in (("old", a), ("new", b))]
        if len(rows) > limit:
            out.append(("   ", f"   ... (+{len(rows) - limit} more line(s))"))
        return out
    side, body = ("old", old) if old else ("new", new)
    out = [(side, line) for line in body[:limit]]
    if len(body) > limit:
        out.append(("   ", f"   ... (+{len(body) - limit} more line(s))"))
    return out
