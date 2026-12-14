"""Reduce a deck to a self-contained sub-model around a set of seed entities.

:class:`ModelReducer` (reached through :meth:`Deck.reduce`) extracts a small,
valid deck built around some seed parts and/or elements. The seed can be given
as parts, ``*SET_PART`` ids, typed elements (solids / shells / tshells /
discretes),
individual element ids, or shell/solid element-set ids; everything is normalised
to a kept *element* set (with their *nodes* and the *parts* those elements belong
to), so a part seed and an element seed flow through exactly the same machinery.

A **typed** element seed (``solids`` / ``shells`` / ``tshells`` / ``discretes``)
additionally
marks its owning parts *whole*, so the part's upstream references (sets, contacts,
cross sections) are admitted even though only the seed elements survive the
element subset -- the trimmed sets and the kept nodes then follow those elements.
A plain ``elements`` seed does not: it keeps the elements alone, the owning part
partial.

The traversal is **bidirectional** but deliberately asymmetric:

* **Downstream (transitive closure).** From the kept parts, pull in the
  ``*SECTION`` / ``*MAT`` / ``*HOURGLASS`` / ``*EOS`` they use, the
  ``*DEFINE_CURVE`` / ``*DEFINE_TABLE`` those reference, the kept elements, and
  the nodes those elements use. This must be complete -- the result has to be
  self-contained.
* **Upstream (one gated layer, then re-descend).** Keywords that point *at* the
  kept entities are admitted only when every entity they bind to is present (a
  reference to a *part* requires the *whole* part to be kept, since that is what
  a part reference means). Each referrer's structural bindings are read by
  :meth:`ModelReducer._structural_refs` off the id registry
  (:mod:`~HBMToolbox.DynaParser.model.ids`) as ``(kind, id)`` pairs -- so a
  ``*CONTACT`` surface follows its type code, a ``*PART_MOVE`` its part/part-set
  flag, an initial-state card binds to its element -- and admitted by the common
  rule in ``_admit``. Only the *entity* kinds count (``_BINDING_KINDS``);
  a curve or a material is a resource the survivor drags along, not a condition
  of its survival. A **membership** -- a bulk table's column, a list of cards, a
  flat id list or a list of record tuples, where each row/card/entry binds
  *independently* rather than the keyword binding once -- is instead *trimmed*
  to the rows whose bindings survive (:func:`_membership_refs` /
  :func:`_trim_membership`, reading the same registry's ``ColumnRef`` /
  ``PairsRef`` / ``ArrayRef`` / ``EntriesRef`` declarations), the way a list
  ``*SET_*`` already is. Trimming is refused for a keyword whose row *count* is
  itself a value elsewhere on the card
  (:class:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword`, e.g.
  ``*INTEGRATION_SHELL``'s ``NIP``) -- dropping a row there would leave the
  count lying about how many follow -- a card count that lies is its own class
  of bug (TODO.md), and this is not the place to add another way to cause one.
  Those keywords are still admitted or rejected as a whole. Each admitted
  referrer is then fed back through the downstream closure so its own curves /
  tables / parameters come along too. The upstream layer is *not* re-run on
  those pulled-in resources, which keeps the reduction bounded (otherwise a
  shared curve would drag in every material that uses it).

Finally the ``*PARAMETER`` / ``*PARAMETER_EXPRESSION`` definitions that any kept
keyword references (``&name``, expanded transitively) are pulled in, trimmed to
the needed entries. The output keeps the original deck order.

The membership work is vectorised (``numpy`` set operations over id arrays) and
the worklist runs over *keywords*, never over individual nodes/elements, so the
cost stays close to linear in the deck size on large models.
"""

from __future__ import annotations

import copy
import re
from collections import Counter

import numpy as np

from ..._arrays import in_sorted
from ..core.field import ParameterRef
from ..core.structured import LayoutKeyword
from ..core.table import TableBody
from ..keywords.define import DefineCurveFunctionKeyword
from ..keywords.element import _ElementKeyword
from ..keywords.node import NodeKeyword
from ..keywords.parameter import _ParameterBase
from ..keywords.part import PartKeyword
from ..keywords.set import (
    SetNodeAddKeyword,
    SetNodeGeneralKeyword,
    SetNodeKeyword,
    SetPartAddKeyword,
    SetPartGeneralKeyword,
    SetPartKeyword,
    SetPartTreeKeyword,
    SetSegmentKeyword,
    SetShellAddKeyword,
    SetShellGeneralKeyword,
    SetShellKeyword,
    SetSolidAddKeyword,
    SetSolidGeneralKeyword,
    SetSolidKeyword,
    _SetBase,
)
from . import ids

#: Identifier token in a ``*PARAMETER_EXPRESSION`` (to find its operands).
_IDENT = re.compile(r"[A-Za-z_]\w*")

#: An id kind (:mod:`~HBMToolbox.DynaParser.model.ids`) -> the kind this module
#: gates admission on. ``None`` marks an entity kind a reduction cannot keep (a
#: beam or discrete element set), so a non-zero reference to one blocks
#: admission, as it always has.
#:
#: What is *not* named here is not a binding: a curve, a material, a coordinate
#: system, a vector, a sensor are **resources**, pulled in downstream by the
#: keyword that survives rather than deciding whether it survives. That
#: distinction is the whole of the mapping -- everything else about what binds to
#: what is read off the registry, which is where it is written down.
_BINDING_KINDS = {
    ids.NODE: "node",
    ids.ELEMENT: "elem",
    ids.PART: "part",
    ids.PART_SET: "part_set",
    ids.NODE_SET: "node_set",
    ids.SHELL_SET: "shell_set",
    ids.SOLID_SET: "solid_set",
    ids.SEGMENT_SET: "seg_set",
    ids.PART_TREE: "part_tree",
    ids.BEAM_SET: None,
    ids.DISCRETE_SET: None,
}

#: The resource kinds :meth:`ModelReducer._resources` follows from a kept keyword
#: to the keyword defining the id. Curves have their own pass (it also reads a
#: function's text); entity kinds are never pulled in this way -- a kept keyword
#: naming a part it does not bind to is not a reason to keep the part.
_RESOURCE_KINDS = frozenset({
    ids.COORDINATE, ids.TRANSFORM, ids.VECTOR, ids.BOX, ids.FRICTION,
    ids.INTEGRATION, ids.SENSOR, ids.SENSOR_SWITCH, ids.SECTION, ids.MATERIAL, ids.HOURGLASS,
    ids.EOS,
})

#: Each ``*SET_*`` keyword class -> the reference *kind* its id lives in (so a
#: contact / cross section can match it). The ``_ADD`` / ``_GENERAL`` forms share
#: their kind with the list form (a ``*SET_NODE_ADD`` is itself a node set).
_SET_KIND = {
    SetPartKeyword: "part_set", SetPartAddKeyword: "part_set",
    SetPartGeneralKeyword: "part_set",
    SetNodeKeyword: "node_set", SetNodeAddKeyword: "node_set",
    SetNodeGeneralKeyword: "node_set",
    SetShellKeyword: "shell_set", SetShellAddKeyword: "shell_set",
    SetShellGeneralKeyword: "shell_set",
    SetSolidKeyword: "solid_set", SetSolidAddKeyword: "solid_set",
    SetSolidGeneralKeyword: "solid_set",
    SetSegmentKeyword: "seg_set",
    SetPartTreeKeyword: "part_tree",
}

#: ``*SET_*_ADD`` classes: their ``ids`` are *set* ids (of the same kind) to
#: union, not entity ids, so they are resolved against the surviving sets.
_SET_ADD_CLASSES = (SetNodeAddKeyword, SetPartAddKeyword,
                    SetShellAddKeyword, SetSolidAddKeyword)

#: The base (non-``_ADD``) list-set classes -> the kept-entity set their members
#: are trimmed against.
_LIST_SET_ENTITY = {
    SetPartKeyword: "part", SetNodeKeyword: "node",
    SetShellKeyword: "elem", SetSolidKeyword: "elem",
}

#: The id kinds a reduction can trim an option's operands against, mapped onto
#: the names the kept-entity tables use here. An option naming anything else (a
#: box, another set) has no kept-entity table to be checked against and is
#: carried through untouched.
_TRIMMABLE_KIND = {"node": "node", "part": "part", "element": "elem"}


def _general_option_kind(cls) -> dict[str, str]:
    """``option -> trimmable kind`` for one ``*SET_*_GENERAL`` class.

    Derived from the class's own ``OPTION_KINDS`` rather than restated here --
    which of a set's options name a part and which name an element is one fact,
    and it is declared on the keyword. Each option's ``D``-prefixed removal
    trims the same way: an operand naming a part that is gone is as dead in a
    ``DPART`` card as in a ``PART`` one.
    """
    kinds: dict[str, str] = {}
    for option, kind in cls.OPTION_KINDS.items():
        trim = _TRIMMABLE_KIND.get(kind)
        if trim is not None:
            kinds[option] = kinds["D" + option] = trim
    return kinds


#: ``*SET_*_GENERAL`` class -> the entity kind each of its options selects, used
#: to trim the option operands against the kept entities (the set stays general).
#: ``ALL`` / ``NALL`` (operand-less) and unknown options are carried unchanged.
_GENERAL_OPTION_KIND = {cls: _general_option_kind(cls) for cls in (
    SetNodeGeneralKeyword, SetPartGeneralKeyword,
    SetShellGeneralKeyword, SetSolidGeneralKeyword)}


def _admit(refs, kept_by_kind) -> bool:
    """True if every non-zero structural ref is kept and at least one names the seed.

    ``refs`` is a list of ``(kind, id)`` bindings; ``kept_by_kind`` maps a kind to
    the set of kept ids of that kind. A zero id is an unused slot (skipped); a
    non-zero id whose kind is missing / unsatisfiable blocks admission.
    """
    matched = False
    for kind, sid in refs:
        if not sid:
            continue
        if sid in kept_by_kind.get(kind, ()):
            matched = True
        else:
            return False
    return matched


#: Keyword classes a membership can never be trimmed on, over and above the
#: entity classes (``_structural_refs`` excludes the same set for the same
#: reason: they are handled by their own dedicated machinery elsewhere in this
#: module -- ``_reduced_sets`` for ``_SetBase``, ``_subset_elements`` /
#: ``_subset_nodes`` for the mesh, ``_parameters`` for ``_ParameterBase``).
#: ``LayoutKeyword`` is the one addition :func:`_membership_refs` needs beyond
#: that list: its row count is a *value* elsewhere on the card (``NIP`` on
#: ``*INTEGRATION_SHELL``'s card 1), not derived from the row list the way a
#: bulk table's or a plain card list's is -- so dropping a row would leave that
#: count lying, which :meth:`~ModelReducer` must never do to a keyword it kept.
_NOT_A_REFERRER = (PartKeyword, _ElementKeyword, NodeKeyword, _SetBase,
                   _ParameterBase, LayoutKeyword)


#: Registry ref type -> ``(shape, container attribute)`` for :func:`_membership_refs`.
#: ``"table"`` is a :class:`~HBMToolbox.DynaParser.model.ids.ColumnRef` (a
#: ``TableBody`` column, subset by boolean mask); ``"list"`` covers the other
#: three -- :class:`~..model.ids.PairsRef` (a list of ``{field: value}``
#: cards), :class:`~..model.ids.EntriesRef` (a list of tuples) and
#: :class:`~..model.ids.ArrayRef` (a flat list/array of bare ids) -- which all
#: trim the same way: filter the container to the positions that survive.
#: They differ only in how one *row*'s bindings are read, which
#: :func:`_row_bindings` gets from ``ref.read`` / ``ref.rows`` uniformly rather
#: than needing a branch per ref type.
_MEMBERSHIP_SHAPE = {ids.ColumnRef: ("table", "table"),
                     ids.PairsRef: ("list", "name"),
                     ids.EntriesRef: ("list", "name"),
                     ids.ArrayRef: ("list", "name")}


def _membership_refs(kw):
    """``{(shape, container): [ref, ...]}`` -- ``kw``'s trimmable bulk bindings.

    ``container`` is the attribute the refs read (``ColumnRef.table`` /
    ``PairsRef`` and ``EntriesRef`` and ``ArrayRef``'s ``.name``); see
    :data:`_MEMBERSHIP_SHAPE` for ``shape``. Refs are grouped by container
    because one keyword may carry more than one independently-sized bulk list
    (``*DEFORMABLE_TO_RIGID_AUTOMATIC``'s ``to_rigid`` and ``to_deformable``),
    and because more than one ref can address the *same* container under
    different keys or positions on the same row (``*DEFINE_FRICTION``'s
    ``pidi`` and ``pidj``, a coded pair split by
    :class:`~HBMToolbox.DynaParser.model.ids.CodedPairsRef` into one
    ``PairsRef`` per kind over disjoint row subsets, or ``*DATABASE_HISTORY_
    NODE_LOCAL``'s ``EntriesRef(NODE)`` beside its ``EntriesRef(COORDINATE,
    index=1)`` on the same tuple).

    Returns ``None`` for a keyword with no such binding -- including every
    class :func:`ModelReducer._structural_refs` also declines, and any whose
    only references are scalar (already handled there) or resources (a curve,
    a coordinate system: not gated on at all, which is why the COORDINATE
    ``EntriesRef`` above never reaches here on its own). This is the *only*
    place a membership is discovered; a class declared here and nowhere else
    in :mod:`~HBMToolbox.DynaParser.model.ids` was previously dropped from
    every reduction outright (see the module docstring).
    """
    if isinstance(kw, _NOT_A_REFERRER):
        return None
    refs = ids.refs_for(kw)
    if not refs:
        return None
    groups: dict[tuple[str, str], list] = {}
    for ref in refs:
        if ref.role != ids.REFERENCES or ref.kind not in _BINDING_KINDS:
            continue
        shape = _MEMBERSHIP_SHAPE.get(type(ref))
        if shape is not None:
            groups.setdefault((shape[0], getattr(ref, shape[1])), []).append(ref)
    return groups or None


def _row_bindings(kw, refs, n: int) -> list[list[tuple]]:
    """``row -> [(kind, id), ...]`` for a group of refs reading one container.

    Each ref's ``read(kw)`` gives one ndarray, in the order its own rows come
    in; ``ref.rows`` says which row of the *container* each entry belongs to
    (a :class:`~..model.ids.PairsRef` split by kind may cover only some of
    them) -- read directly as a public field rather than through the private
    ``_indices`` helper, since the two mean the same thing here. Every other
    ref type here has no ``rows`` of its own and covers the whole container in
    order, which ``getattr(ref, "rows", None)`` being ``None`` already means.
    """
    bindings: list[list[tuple]] = [[] for _ in range(n)]
    for ref in refs:
        values = ref.read(kw)          # None: unreadable column (e.g. &name refs)
        if values is None:
            continue
        rows = range(n) if getattr(ref, "rows", None) is None else ref.rows
        for row, value in zip(rows, values.tolist(), strict=True):
            if value:
                bindings[row].append((ref.kind, int(value)))
    return bindings


def _trim_list(items, keep: list[bool]):
    """``items`` filtered to ``keep``, preserving a list vs. an ndarray.

    Mirrors :meth:`~HBMToolbox.DynaParser.model.ids.ArrayRef.write`'s own rule
    for the same attribute (a list stays a list, an array stays an array of
    its dtype) rather than always producing a list -- an ``ArrayRef`` target
    that happens to be an ndarray must come back one, not silently change type
    under a reduction.
    """
    if isinstance(items, list):
        return [item for item, keep_it in zip(items, keep, strict=True) if keep_it]
    kept = np.asarray(items)[np.asarray(keep, dtype=bool)]
    return kept.astype(items.dtype, copy=False)


def _trim_membership(kw, groups, kept_by_kind):
    """Trim ``kw``'s bulk containers to the rows :func:`_admit` keeps, per row.

    ``groups`` is :func:`_membership_refs`'s result. Each container is trimmed
    independently -- a row survives iff every non-zero binding *that row*
    carries is satisfied, exactly :func:`_admit`'s rule applied per row instead
    of per keyword. Returns ``kw`` unchanged if nothing needed trimming, a
    cloned, trimmed copy if some rows (but not all, across every container)
    were dropped, or ``None`` if the keyword ends up with nothing left --
    the same three-way outcome :func:`_subset_set_list` gives for a set.
    """
    clone = None
    kept_any = False
    for (shape, container), refs in groups.items():
        items = getattr(kw, container)
        n = len(items)
        if n == 0:
            continue
        bindings = _row_bindings(kw, refs, n)
        keep = [_admit(b, kept_by_kind) for b in bindings]
        if any(keep):
            kept_any = True
        if all(keep):
            continue
        if clone is None:
            clone = copy.copy(kw)
        trimmed = (_subset_table(items, np.array(keep, dtype=bool)) if shape == "table"
                  else _trim_list(items, keep))
        setattr(clone, container, trimmed)
    if not kept_any:
        return None
    return kw if clone is None else clone


def _id_array(ids) -> np.ndarray:
    """A sorted unique ``int64`` array from any id iterable (empty-safe)."""
    if ids is None:
        return np.empty(0, dtype=np.int64)
    arr = np.fromiter({int(i) for i in ids}, dtype=np.int64)
    arr.sort()
    return arr


# -- row subsetting helpers ---------------------------------------------------

def _subset_table(table: TableBody, mask: np.ndarray) -> TableBody:
    """A copy of ``table`` keeping only the rows where ``mask`` is true."""
    columns = {name: col[mask] for name, col in table.columns.items()}
    return TableBody(table.fields, columns, int(mask.sum()))


def _subset_element(kw, mask: np.ndarray):
    """Clone an element keyword keeping only the masked rows.

    Every per-element option table goes with them -- a shell's thickness,
    offset and scalar-node cards, a beam's nine option cards, a thick shell's
    BETA: each is a :class:`TableBody` row for row with :attr:`table`, and one
    left whole would no longer pair with the connectivity it is written beside.
    """
    clone = copy.copy(kw)
    n = len(kw.table)
    for attr, value in vars(kw).items():
        if isinstance(value, TableBody) and attr != "plies" and len(value) == n:
            setattr(clone, attr, _subset_table(value, mask))
    if getattr(kw, "plies", None) is not None:      # _COMPOSITE ply stacks
        clone.plies, clone.ply_offsets = kw.select_plies(np.flatnonzero(mask))
    return clone


def _subset_node_keyword(kw, mask: np.ndarray):
    """Clone a *NODE keyword keeping only the masked rows."""
    clone = copy.copy(kw)
    clone.table = _subset_table(kw.table, mask)
    clone.original_coords = None   # the reduced deck is flat; coords are final
    return clone


def _subset_set_list(kw, keep):
    """Clone a list-form set keeping only the member ids in ``keep`` (or ``None``).

    ``keep`` -- ids, or already their :func:`_id_array`: a caller that trims
    thousands of sets against the same kept nodes builds that once."""
    keep_arr = keep if isinstance(keep, np.ndarray) else _id_array(keep)
    mask = in_sorted(kw.ids, keep_arr)
    if not mask.any():
        return None
    clone = copy.copy(kw)
    clone.ids = kw.ids[mask]
    return clone


def _subset_segment_set(kw, keep_nodes):
    """Clone a ``*SET_SEGMENT`` keeping segments whose nodes are all kept (or ``None``).

    ``keep_nodes`` -- ids, or already their :func:`_id_array`."""
    seg = kw.segments
    keep_arr = keep_nodes if isinstance(keep_nodes, np.ndarray) else _id_array(keep_nodes)
    mask = np.ones(len(seg), dtype=bool)
    for name in ("n1", "n2", "n3", "n4"):
        col = seg.column(name)
        mask &= (col == 0) | in_sorted(col, keep_arr)   # a zero node id is an unused slot
    if not mask.any():
        return None
    clone = copy.copy(kw)
    clone.segments = _subset_table(seg, mask)
    return clone


def parameter_names_used(keyword) -> set[str]:
    """Parameter names (``&name`` references) used anywhere in a keyword.

    Scans the card fields (``values``), the curve/table header (``header``), the
    columnar bodies (``table`` / ``thickness`` / ``points``), the verbatim
    function text of a ``*DEFINE_CURVE_FUNCTION`` (``parameter_refs``) and, for a
    ``*DEFINE_TABLE``, its owned curves -- so a curve id or scale factor written
    as ``&name`` is found.
    """
    names: set[str] = set()
    for dict_attr in ("values", "header"):
        mapping = getattr(keyword, dict_attr, None)
        if isinstance(mapping, dict):
            names.update(v.name for v in mapping.values() if isinstance(v, ParameterRef))
    for table_attr in ("table", "thickness", "points"):
        columns = getattr(getattr(keyword, table_attr, None), "columns", None)
        if columns:
            for col in columns.values():
                if col.dtype == object:
                    names.update(v.name for v in col if isinstance(v, ParameterRef))
    # *DEFINE_CURVE_FUNCTION keeps its &name operands in the verbatim function text.
    names.update(ref.name for ref in getattr(keyword, "parameter_refs", None) or [])
    for curve in getattr(keyword, "curves", None) or []:   # *DEFINE_TABLE owns curves
        names |= parameter_names_used(curve)
    return names


def _reduced_branches(deck, whole_parts, survived: set) -> list[tuple]:
    """``*SET_PART_TREE`` branches trimmed to the kept parts: ``(original, clone)``.

    A branch keeps the parts that are kept whole and the sub-branches that
    survive, in their written order; it survives when anything is left, which
    depends on its sub-branches -- so this iterates until no more survive, the
    way an ``_ADD`` set is resolved. ``survived`` is filled with the branch ids.
    """
    branches = [kw for kw in deck.keywords if isinstance(kw, SetPartTreeKeyword)]
    kept = {int(p) for p in whole_parts}
    changed = True
    while changed:
        changed = False
        for kw in branches:
            if kw.sid in survived:
                continue
            if (any(int(p) in kept for p in kw.parts.tolist())
                    or any(int(b) in survived for b in kw.branches.tolist())):
                survived.add(kw.sid)
                changed = True
    out = []
    for kw in branches:
        if kw.sid not in survived:
            continue
        components = [int(c) for c in kw.components.tolist()
                      if (c < 0 and -c in kept) or (c > 0 and c in survived)]
        out.append((kw, SetPartTreeKeyword(kw.name, dict(kw.header), kw.heading,
                                           components)))
    return out


class ModelReducer:
    """Builds a self-contained sub-deck around seed parts / elements.

    Create it over a :class:`~HBMToolbox.DynaParser.model.graph.ModelGraph`
    (``ModelReducer(deck.graph)``) and call :meth:`reduce`, or use the
    :meth:`Deck.reduce` convenience wrapper. See the module docstring for the
    traversal it performs.
    """

    def __init__(self, graph) -> None:
        self.graph = graph
        self.deck = graph._deck
        self._kept: dict[int, object] = {}

    # -- public API -------------------------------------------------------
    def reduce(self, parts=None, part_sets=None, elements=None, element_sets=None,
               solids=None, shells=None, tshells=None, discretes=None):
        """Return a self-contained :class:`Deck` around the seed entities.

        At least one seed must be given.

        * ``parts`` / ``part_sets`` keep the whole of those parts.
        * ``solids`` / ``shells`` / ``tshells`` / ``discretes`` keep exactly those
          elements but
          bring their owning parts in **whole** -- the part and everything that
          references it (sets, contacts, cross sections, ...) come along, then the
          part's other elements are trimmed away. Each list is matched against the
          element family it names, so an id shared by, say, a shell and a solid is
          unambiguous.
        * ``elements`` / ``element_sets`` also keep exactly those elements (and
          their nodes), but leave the owning part *partial*: its definition is
          pulled in downstream, not its part-level references.
        """
        self._kept = {}
        self._kept_rows: dict[int, np.ndarray] = {}
        typed_elems, elem_parts = self._resolve_typed(solids, shells, tshells,
                                                      discretes)
        whole_parts, kept_parts, kept_elems, kept_nodes = self._seed(
            parts, part_sets, elements, element_sets, elem_parts, typed_elems)
        self._keep_markers()
        self._downstream(kept_parts, kept_elems, kept_nodes)
        self._upstream(whole_parts, kept_elems, kept_nodes)
        self._sensors()
        self._sensor_controls()
        self._coordinate_systems()
        self._resources()
        self._parameters()
        return self._assemble()

    def _resolve_typed(self, solids, shells, tshells, discretes):
        """Resolve typed element seeds to ``({family: ids}, owning part ids)``.

        Each list is looked up in its own element family (``*ELEMENT_SOLID`` /
        ``_SHELL`` / ``_TSHELL`` / ``_DISCRETE``), so a bare id resolves to one element
        even when the id is shared across families. Raises ``KeyError`` for an id
        that has no element of the named family.
        """
        requested = {"solid": solids, "shell": shells, "tshell": tshells,
                     "discrete": discretes}
        seed_ids: dict[str, set[int]] = {}
        elem_parts: set[int] = set()
        for family, wanted in requested.items():     # ``ids`` is the registry here
            for eid in (wanted or []):
                loc = self.graph._find_element(int(eid), family)
                if loc is None:
                    raise KeyError(f"{family} element {eid} not found "
                                   f"(need a *ELEMENT_{family.upper()} with that id)")
                kw, row = loc
                if "pid" in {f.name for f in kw.FIELDS}:
                    elem_parts.add(int(kw.table.column("pid")[row]))
                seed_ids.setdefault(family, set()).add(int(eid))
        return seed_ids, elem_parts

    # -- bookkeeping ------------------------------------------------------
    def _keep(self, original, emit=None) -> None:
        """Record that ``original`` is kept, emitting ``emit`` (a trimmed clone) for it."""
        self._kept.setdefault(id(original), original if emit is None else emit)

    def _keep_markers(self) -> None:
        for kw in self.deck.keywords:
            if kw.name.upper() in ("*KEYWORD", "*END", "*TITLE"):
                self._keep(kw)

    def _assemble(self):
        from .deck import Deck
        reduced = Deck()
        reduced.long = self.deck.long
        reduced.i10 = self.deck.i10
        for kw in self.deck.keywords:
            emit = self._kept.get(id(kw))
            if emit is not None:
                reduced.add(emit)
        return reduced

    # -- seed normalisation ----------------------------------------------
    def _seed(self, parts, part_sets, elements, element_sets, elem_parts=frozenset(),
              typed=None):
        """Normalise the seed to ``(whole_parts, kept_parts, kept_elems, kept_nodes)``.

        ``whole_parts`` are parts a part-level reference to which is satisfiable:
        parts every element of which is kept, plus the ``elem_parts`` a typed
        element seed keeps whole *by request* (even though only some of their
        elements survive -- the trimmed sets, contacts and nodes then follow the
        kept elements, not the original part). ``kept_parts`` additionally includes
        parts only partially covered by an ``elements`` seed (their definition is
        still needed for the kept elements).
        """
        g = self.graph
        seed_parts = {int(p) for p in (parts or [])}
        for sid in (part_sets or []):
            s = g.part_sets.get(int(sid))
            if s is None:
                raise KeyError(f"part set {sid} not found (need a *SET_PART / *SET_PART_LIST)")
            seed_parts.update(int(p) for p in s.ids)
        seed_elems = {int(e) for e in (elements or [])}
        for sid in (element_sets or []):
            s = g.shell_sets.get(int(sid)) or g.solid_sets.get(int(sid))
            if s is None:
                raise KeyError(f"element set {sid} not found (need *SET_SHELL / *SET_SOLID)")
            seed_elems.update(int(e) for e in s.ids)
        typed = {fam: _id_array(ids) for fam, ids in (typed or {}).items()}
        if not seed_parts and not seed_elems and not elem_parts and not typed:
            raise ValueError("reduce() needs at least one seed part or element")

        seed_parts_arr = _id_array(seed_parts)
        seed_elems_arr = _id_array(seed_elems)
        kept_elems: set[int] = set()
        kept_nodes: set[int] = set()
        total_by_pid: Counter = Counter()
        kept_by_pid: Counter = Counter()
        for kw in self.deck.keywords:
            if not (isinstance(kw, _ElementKeyword) and len(kw.table)):
                continue
            if "pid" not in {f.name for f in kw.FIELDS}:
                continue
            pid_col = kw.table.column("pid")
            ids = kw.ids
            values, counts = np.unique(pid_col, return_counts=True)
            for v, c in zip(values.tolist(), counts.tolist(), strict=True):
                total_by_pid[int(v)] += int(c)
            mask = np.zeros(len(ids), dtype=bool)
            if seed_parts_arr.size:
                mask |= np.isin(pid_col, seed_parts_arr)
            if seed_elems_arr.size:
                mask |= np.isin(ids, seed_elems_arr)
            if kw.kind in typed:
                mask |= np.isin(ids, typed[kw.kind])
            if not mask.any():
                continue
            # The rows themselves, per block: element ids are unique per type
            # only, so shell 1 of a kept part must not keep solid 1 of another.
            self._kept_rows[id(kw)] = mask
            kept_elems.update(int(e) for e in ids[mask])
            kv, kc = np.unique(pid_col[mask], return_counts=True)
            for v, c in zip(kv.tolist(), kc.tolist(), strict=True):
                kept_by_pid[int(v)] += int(c)
            conn = kw.connectivity[mask]
            if conn.size:
                kept_nodes.update(int(n) for n in conn[conn != 0].ravel())

        whole_parts = set(seed_parts) | set(elem_parts)
        whole_parts.update(pid for pid, c in kept_by_pid.items()
                           if total_by_pid.get(pid, 0) == c)
        kept_parts = set(seed_parts) | set(elem_parts) | set(kept_by_pid)
        return whole_parts, kept_parts, kept_elems, kept_nodes

    # -- downstream -------------------------------------------------------
    def _downstream(self, kept_parts, kept_elems, kept_nodes) -> None:
        for pid in kept_parts:
            part = self.graph.parts.get(pid)
            if part is not None:
                self._keep(part)
        props = self._property_keywords(kept_parts)
        for kw in props:
            self._keep(kw)
        for kw in self._referenced_defines(props):
            self._keep(kw)
        self._subset_elements(kept_elems)
        self._subset_nodes(kept_nodes)

    def _property_keywords(self, pids) -> list:
        """The ``*SECTION`` / ``*MAT`` / ``*HOURGLASS`` / ``*EOS`` keywords the parts use."""
        secids, mids, hgids, eosids = set(), set(), set(), set()
        for pid in pids:
            part = self.graph.parts.get(pid)
            if part is None:
                continue
            for key, bucket in (("secid", secids), ("mid", mids),
                                ("hgid", hgids), ("eosid", eosids)):
                if part.get(key):
                    bucket.add(part[key])
            # a composite part's layers name their materials and thermal materials
            mids.update(part.material_ids, part.thermal_material_ids)
        out = []
        for kw in self.deck.keywords:
            up = kw.name.upper()
            values = getattr(kw, "values", None)
            if not isinstance(values, dict):
                continue
            if up.startswith("*SECTION_") and values.get("secid") in secids:
                out.append(kw)
            elif up.startswith("*MAT_") and values.get("mid") in mids:
                out.append(kw)
            elif up.startswith("*HOURGLASS") and values.get("hgid") in hgids:
                out.append(kw)
            elif up.startswith("*EOS_") and values.get("eosid") in eosids:
                out.append(kw)
        return out

    def _referenced_defines(self, keywords) -> list:
        """``*DEFINE_CURVE`` / ``*DEFINE_TABLE`` reachable from ``keywords`` (to a fixpoint).

        Delegates to ``graph.referenced_curves`` (which resolves parametrized
        curve ids and a ``*DEFINE_CURVE_FUNCTION``'s text references) and follows
        chains -- a curve referenced by a table that a material references.
        """
        out, seen = [], set()
        frontier = list(keywords)
        while frontier:
            nxt = []
            for kw in frontier:
                for target in self.graph.referenced_curves(kw):
                    if id(target) not in seen:
                        seen.add(id(target))
                        out.append(target)
                        nxt.append(target)
            frontier = nxt
        return out

    def _subset_elements(self, kept_elems) -> None:
        for kw in self.deck.keywords:
            if isinstance(kw, _ElementKeyword) and len(kw.table):
                mask = self._kept_rows.get(id(kw))
                if mask is not None and mask.any():
                    self._keep(kw, _subset_element(kw, mask))

    def _subset_nodes(self, kept_nodes) -> None:
        arr = _id_array(kept_nodes)
        for kw in self.deck.keywords:
            if isinstance(kw, NodeKeyword) and len(kw.table):
                mask = (np.isin(kw.table.column("nid"), arr) if arr.size
                        else np.zeros(len(kw.table), dtype=bool))
                if mask.any():
                    self._keep(kw, _subset_node_keyword(kw, mask))

    # -- upstream ---------------------------------------------------------
    def _upstream(self, whole_parts, kept_elems, kept_nodes) -> None:
        # Sets are *trimmed* to their surviving members (a distinct operation
        # from admit/reject), so they are handled first; the ids that survive
        # then form the kept-entity index every other referrer is gated against.
        sets, survived = self._reduced_sets(whole_parts, kept_elems, kept_nodes)
        for original, clone in sets:
            self._keep(original, clone)
        kept_by_kind = {
            "part": whole_parts,
            "part_set": survived["part_set"],
            "node_set": survived["node_set"],
            "shell_set": survived["shell_set"],
            "solid_set": survived["solid_set"],
            "seg_set": survived["seg_set"],
            "part_tree": survived["part_tree"],
            "elem_set": survived["shell_set"] | survived["solid_set"] | survived["seg_set"],
            "elem": kept_elems,
            "node": kept_nodes,
            None: frozenset(),               # an unsatisfiable reference kind
        }
        referrers = self._referrers(kept_by_kind)
        kept_referrers = []
        for original, emit in referrers:
            self._keep(original, emit)
            kept_referrers.append(original if emit is None else emit)
        # Re-descend: a referrer (e.g. a contact's friction curve) has its own
        # downstream resources, which would otherwise dangle.
        for kw in self._referenced_defines(kept_referrers):
            self._keep(kw)

    def _referrers(self, kept_by_kind) -> list[tuple]:
        """Upstream keywords admitted because every entity they bind to is kept.

        Returns ``(original, emit)`` pairs -- :meth:`_keep`'s own protocol --
        rather than a bare list: a keyword whose only bindings are scalar is
        admitted or rejected whole (``emit`` is ``None``, unchanged), but one
        that also (or only) carries a bulk membership
        (:func:`_membership_refs`) is trimmed to its surviving rows, and
        ``emit`` is the trimmed clone. A keyword with scalar bindings that fail
        :func:`_admit` is rejected outright, regardless of what its membership
        rows would otherwise keep -- the scalar bindings are what say this
        keyword names one specific thing (a contact's surface, a card's
        element), and a membership never overrides that.
        """
        out: list[tuple] = []
        for kw in self.deck.keywords:
            scalar = self._structural_refs(kw)
            groups = _membership_refs(kw)
            if scalar is None and groups is None:
                continue
            if scalar is not None and not _admit(scalar, kept_by_kind):
                continue
            emit = None
            if groups is not None:
                trimmed = _trim_membership(kw, groups, kept_by_kind)
                if trimmed is None:
                    continue
                emit = None if trimmed is kw else trimmed
            out.append((kw, emit))
        return out

    def _structural_refs(self, kw):
        """The ``(kind, id)`` structural bindings of ``kw``, or ``None`` if it is
        not an upstream referrer.

        Read off the id registry (:mod:`~HBMToolbox.DynaParser.model.ids`), which
        is where *what binds to what* is written down -- a contact surface whose
        kind follows its type code, a ``*PART_MOVE`` whose id is a part or a part
        set by a flag, an initial-state card bound to its element. This module
        used to keep its own table of those rules, with a last resort that read
        any field named ``pid`` as a part; that guessed by field name, which is
        wrong wherever the kind is not the name, and was silent about every
        binding it had no rule for.

        Two things it does *not* take from the registry. A reference to a
        **resource** -- a curve, a material, a coordinate system -- says nothing
        about whether the referrer survives, so only the kinds in
        :data:`_BINDING_KINDS` are gated on. And only a **scalar card field** is
        a binding *here*: a column or a list of cards is a *membership*,
        trimmed to its surviving rows by :func:`_membership_refs` /
        :func:`_trim_membership` (called alongside this from :meth:`_referrers`)
        rather than judged all-or-nothing.

        Trimmed sets and the downstream entity keywords are not referrers at all.
        """
        if isinstance(kw, (PartKeyword, _ElementKeyword, NodeKeyword, _SetBase,
                           _ParameterBase)):
            return None
        refs = ids.refs_for(kw)
        if not refs:
            return None
        out: list[tuple] = []
        for ref in refs:
            if ref.role != ids.REFERENCES or ref.kind not in _BINDING_KINDS:
                continue
            if isinstance(ref, ids.UnknownRef):
                # A binding the registry knows it cannot read (an unrecognised
                # contact type code). Unsatisfiable, so it blocks admission
                # rather than being passed over.
                out.append((None, 1))
            elif getattr(ref, "scalar", False) and (value := ref.read_one(kw)):
                out.append((_BINDING_KINDS[ref.kind], value))
        return out or None

    def _reduced_sets(self, whole_parts, kept_elems, kept_nodes):
        """Trim the sets to surviving members; return ``(pairs, survived_by_kind)``.

        ``pairs`` are ``(original, trimmed_clone)`` for each surviving set;
        ``survived_by_kind`` maps a kind (``"node_set"`` ...) to the ids of the
        sets of that kind that survived.

        A *list* set is trimmed to the kept entities -- part sets to the *whole*
        kept parts (a part reference means the whole part), node / element sets to
        the kept nodes / elements, segment sets to segments whose nodes are all
        kept. A ``*SET_*_GENERAL`` is resolved to explicit ids (its ``PART`` /
        ``ELEM`` / ``NODE`` / ``ALL`` options, exclusions honoured), trimmed, and
        materialised as the matching list set. A ``*SET_*_ADD`` lists *other set*
        ids of the same kind; it is trimmed to the sets that survive, iterated to
        a fixpoint so an ``_ADD`` of an ``_ADD`` resolves. The ``_GENERATE`` form
        and a ``_GENERAL`` ``BOX`` / set-reference option are not resolved.
        """
        # As sorted arrays once, not once per set: THUMS has thousands of sets,
        # and the kept nodes of a big reduction are hundreds of thousands.
        arrays: dict[str, np.ndarray] = {}
        sources = {"part": whole_parts, "node": kept_nodes, "elem": kept_elems}

        def entity(name: str) -> np.ndarray:
            if name not in arrays:
                arrays[name] = _id_array(sources[name])
            return arrays[name]

        survived = {kind: set() for kind in
                    ("part_set", "node_set", "shell_set", "solid_set", "seg_set",
                     "part_tree")}
        out = []
        add_sets = []
        for kw in self.deck.keywords:
            cls = type(kw)
            if isinstance(kw, SetSegmentKeyword):
                clone = _subset_segment_set(kw, entity("node"))
            elif cls in _LIST_SET_ENTITY:
                clone = _subset_set_list(kw, entity(_LIST_SET_ENTITY[cls]))
            elif cls in _GENERAL_OPTION_KIND:
                clone = self._general_clone(kw, cls, whole_parts, kept_elems, kept_nodes)
            elif isinstance(kw, _SET_ADD_CLASSES):
                add_sets.append(kw)
                continue
            else:
                continue
            if clone is not None:
                out.append((kw, clone))
                survived[_SET_KIND[cls]].add(clone.sid)

        # _ADD sets gather other sets of the same kind; resolve against the
        # surviving sets, iterating so an _ADD that references another _ADD is
        # picked up once that one survives. Membership only grows, so this ends.
        add_clone: dict[int, object] = {}
        changed = True
        while changed:
            changed = False
            for kw in add_sets:
                kind = _SET_KIND[type(kw)]
                clone = _subset_set_list(kw, survived[kind])
                new_ids = None if clone is None else clone.ids.tolist()
                old = add_clone.get(id(kw))
                old_ids = None if old is None else old.ids.tolist()
                if new_ids != old_ids:
                    add_clone[id(kw)] = clone
                    survived[kind].add(kw.sid)
                    changed = True
        out.extend((kw, add_clone[id(kw)]) for kw in add_sets
                   if add_clone.get(id(kw)) is not None)
        out.extend(_reduced_branches(self.deck, whole_parts, survived["part_tree"]))
        return out, survived

    def _general_clone(self, kw, cls, whole_parts, kept_elems, kept_nodes):
        """Trim a ``*SET_*_GENERAL`` to the selection *in place*, or ``None`` if empty.

        The set stays general: each option entry is kept, its operands trimmed to
        the kept entities of that option's kind (``PART`` -> whole parts, ``NODE``
        / ``DNODE`` -> kept nodes, ``ELEM`` -> kept elements). ``ALL`` / ``NALL``
        and any unrecognised option are carried unchanged (``ALL`` then means all
        of the *reduced* deck). The clone is dropped if nothing includes anything
        (only emptied includes / pure exclusions remain).
        """
        keep_for = {"part": whole_parts, "elem": kept_elems, "node": kept_nodes}
        option_kind = _GENERAL_OPTION_KIND[cls]
        clone = cls(kw.name, dict(kw.header), title=kw.title)
        includes = False
        for option, operands in kw.options:
            kind = option_kind.get(option)
            if kind is None:                       # ALL / NALL / BOX / unknown
                clone.add_item(option, operands)
                includes = includes or option in ("ALL", "NALL")
                continue
            keep = [o for o in operands if o in keep_for[kind]]
            if not keep:
                continue                           # emptied option card -> drop it
            clone.add_item(option, keep)
            includes = includes or not option.startswith("D")
        return clone if includes else None

    # -- sensors ----------------------------------------------------------
    def _sensors(self) -> None:
        """Pull in ``*SENSOR_DEFINE*`` keywords a kept curve function references.

        A ``*DEFINE_CURVE_FUNCTION`` may name sensors via ``SENSORD(n, ...)``;
        the referenced ``*SENSOR_DEFINE`` (e.g. ``_FORCE``) keywords are kept so
        the function does not dangle. The ``&name`` sensor ids resolve through the
        ``*PARAMETER`` table, and a parametrized id is also picked up by the
        function's ``parameter_refs`` in the subsequent parameter sweep.
        """
        wanted = {sid for kw in self._kept.values()
                  if isinstance(kw, DefineCurveFunctionKeyword)
                  for ref in kw.sensor_refs
                  if (sid := self.graph._resolve_id(ref)) is not None}
        if not wanted:
            return
        for kw in self.deck.keywords:
            if (kw.name.upper().startswith("*SENSOR_DEFINE")
                    and self.graph._resolve_id(getattr(kw, "values", {}).get("sensid")) in wanted):
                self._keep(kw)

    def _sensor_controls(self) -> None:
        """Keep the ``*SENSOR_CONTROL`` of what is kept, with its switch network.

        A control is kept when the entity it controls is kept (a contact, a rigid
        wall, an airbag, a part ...: its TYPEID, read off the id registry) or a
        kept curve function reads it as ``SENSOR(cntlid)``. Its switches, the
        logic over them and the sensors they watch follow as resources
        (:meth:`_resources`), so the controlled feature keeps working.
        """
        controls = [kw for kw in self.deck.keywords
                    if kw.name.upper().startswith("*SENSOR_CONTROL")]
        if not controls:
            return
        wanted = {cid for kw in self._kept.values()
                  if isinstance(kw, DefineCurveFunctionKeyword)
                  for ref in kw.control_refs
                  if (cid := self.graph._resolve_id(ref)) is not None}
        targets: dict[int, list[tuple[str, int]]] = {}
        for kw in controls:
            for ref in ids.refs_for(kw) or ():
                if (ref.role != ids.REFERENCES or ref.kind == ids.SENSOR_SWITCH
                        or isinstance(ref, ids.UnknownRef)):
                    continue
                values, _rows = self.graph._reference_ids(kw, ref)
                if values is not None:
                    targets.setdefault(id(kw), []).extend((ref.kind, int(v)) for v in values)
        needed = {pair for pairs in targets.values() for pair in pairs}
        defined: set[tuple[str, int]] = set()
        if needed:
            kinds = {kind for kind, _ in needed}
            for kw in self._kept.values():
                for ref in ids.refs_for(kw) or ():
                    if ref.role != ids.DEFINES or ref.kind not in kinds \
                            or isinstance(ref, ids.UnknownRef):
                        continue
                    values, _rows = self.graph._reference_ids(kw, ref)
                    if values is not None:
                        defined.update((ref.kind, int(v)) for v in values)
        for kw in controls:
            cid = self.graph._resolve_id(kw.values.get("cntlid"))
            if cid in wanted or any(pair in defined for pair in targets.get(id(kw), ())):
                self._keep(kw)

    # -- coordinate systems -----------------------------------------------
    def _coordinate_systems(self) -> None:
        """Pull in a ``*DEFINE_COORDINATE_*`` named by a kept cross section.

        A ``*DATABASE_CROSS_SECTION_{SET,PLANE}`` measures in a local system when
        ``ITYPE == 2``; its ``ID`` field then names a ``*DEFINE_COORDINATE_SYSTEM``
        / ``_NODES`` that must travel with it. (A node-defined system referenced
        this way is pulled in even if its nodes are not otherwise kept.)
        """
        wanted = {cid for kw in self._kept.values()
                  if kw.name.upper().startswith("*DATABASE_CROSS_SECTION")
                  and (kw.values.get("itype") or 0) == 2
                  and (cid := self.graph._resolve_id(kw.values.get("id"))) is not None}
        if not wanted:
            return
        for kw in self.deck.keywords:
            if (kw.name.upper().startswith("*DEFINE_COORDINATE")
                    and self.graph._resolve_id(getattr(kw, "values", {}).get("cid")) in wanted):
                self._keep(kw)

    # -- resources --------------------------------------------------------
    def _resources(self) -> None:
        """Pull in what a kept keyword names by id and cannot run without.

        Off the id registry, for the :data:`_RESOURCE_KINDS`: a
        ``*NODE_TRANSFORM``'s ``*DEFINE_TRANSFORMATION``, a joint's or a
        contact's coordinate system, a ``*DEFINE_BOX``, a section's integration
        rule. The curve pass above follows curves only, so the reduced deck
        kept the referrer and dropped what it pointed at -- a model LS-DYNA stops
        on, and one ``validate()`` now reports. Followed to a fixpoint (a
        transformation may be built on a vector) and then through the curve
        pass once more, for the curves the new arrivals use.
        """
        defining = self._resource_index()
        if not defining:
            return
        frontier = list(self._kept.values())
        added: list = []
        while frontier:
            nxt = []
            for kw in frontier:
                for ref in ids.refs_for(kw) or ():
                    if ref.role != ids.REFERENCES or ref.kind not in _RESOURCE_KINDS:
                        continue
                    values, _rows = self.graph._reference_ids(kw, ref)
                    if values is None:
                        continue
                    for value in values.tolist():
                        for target in defining.get((ref.kind, value), ()):
                            if id(target) not in self._kept:
                                self._keep(target)
                                added.append(target)
                                nxt.append(target)
            frontier = nxt
        for kw in self._referenced_defines(added):
            self._keep(kw)

    def _resource_index(self) -> dict[tuple, list]:
        """``(kind, id) -> [keywords defining it]`` over the resource kinds."""
        out: dict[tuple, list] = {}
        for kw in self.deck.keywords:
            for ref in ids.refs_for(kw) or ():
                if ref.role != ids.DEFINES or ref.kind not in _RESOURCE_KINDS:
                    continue
                values, _rows = self.graph._reference_ids(kw, ref)
                if values is None:
                    continue
                for value in values.tolist():
                    out.setdefault((ref.kind, value), []).append(kw)
        return out

    # -- parameters -------------------------------------------------------
    def _parameters(self) -> None:
        """Pull in the ``*PARAMETER`` definitions the kept keywords reference."""
        definitions = {entry.name: entry
                       for kw in self.deck.keywords if isinstance(kw, _ParameterBase)
                       for entry in kw.entries}
        needed: set[str] = set()
        queue = [name for kw in list(self._kept.values())
                 for name in parameter_names_used(kw)]
        while queue:
            name = queue.pop()
            if name in needed or name not in definitions:
                continue
            needed.add(name)
            entry = definitions[name]
            if entry.is_expression:    # an expression may reference other parameters
                queue.extend(tok for tok in _IDENT.findall(entry.raw) if tok in definitions)
        for kw in self.deck.keywords:
            if not isinstance(kw, _ParameterBase):
                continue
            entries = [entry for entry in kw.entries if entry.name in needed]
            if entries:
                clone = copy.copy(kw)
                clone.entries = entries
                self._keep(kw, clone)
