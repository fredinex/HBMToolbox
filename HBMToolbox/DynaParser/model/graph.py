"""Model graph: id indices, cross-references, and dangling-reference checks.

A :class:`ModelGraph` builds id lookups over a deck (nodes, elements, parts,
sections, hourglasses, materials, sets, curves) and resolves the relationships
between them (``part -> section / material / hourglass``, ``material -> curve /
table``, ``element -> nodes``, set membership). Indices are built lazily and
cached on first use.
Parametrized ids (``&name``) are resolved through the deck's ``*PARAMETER``
table, so a curve whose id is a parameter is still indexed by its numeric id.

A deck keeps one graph (:attr:`Deck.graph`) and the indices live as long as it
does: every deck edit that could move an id tells the graph what it invalidated
(:meth:`ModelGraph.invalidate`), so the next query rebuilds only that much.
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..._arrays import sorted_unique
from ..core.cards import Cards
from ..core.field import Field, ParameterRef
from ..io import formats
from ..keywords.define import (
    DefineCurveKeyword,
    DefineCurveSmoothKeyword,
    _FunctionTextKeyword,
)
from ..keywords.define_table import TableKeyword
from ..keywords.element import (
    ElementBeamKeyword,
    ElementShellKeyword,
    ElementSolidKeyword,
    _ElementKeyword,
)
from ..keywords.hourglass import HourglassKeyword
from ..keywords.node import NodeKeyword
from ..keywords.parameter import _ParameterBase
from ..keywords.part import PartCompositeKeyword, PartKeyword
from ..keywords.section import (
    SectionBeamKeyword,
    SectionDiscreteKeyword,
    SectionSeatbeltKeyword,
    SectionShellKeyword,
    SectionSolidKeyword,
    SectionTshellKeyword,
)
from ..keywords.set import (
    SetBeamKeyword,
    SetNodeAddKeyword,
    SetNodeGeneralKeyword,
    SetNodeGenerateKeyword,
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
    _SetGeneralBase,
)
from .element_index import ElementIndex


@dataclass(frozen=True)
class ElementNodeTable:
    """Every element of a deck with its nodes, flat (:meth:`ModelGraph.element_node_table`).

    One row per element, in the deck's keyword order: ``ids`` its element id,
    ``kind_of`` its family as an index into ``kinds`` (``"shell"``,
    ``"solid"``, ...), ``counts`` how many node entries it has.

    The entries follow one after another -- zeros left out, a node repeated by
    a degenerate element repeated -- as ``points``: an index into
    ``node_ids``, the deck's node ids sorted, so that a question about a set of
    nodes is a mask the size of the model's nodes rather than a lookup by id
    (ids run to the hundred millions). A node the deck has no ``*NODE`` for is
    ``len(node_ids)``, which no mask over ``node_ids`` holds. ``owner`` is the
    row each entry belongs to.
    """

    points: np.ndarray
    owner: np.ndarray
    node_ids: np.ndarray
    kinds: tuple[str, ...]
    kind_of: np.ndarray
    ids: np.ndarray
    counts: np.ndarray

    def mask(self, node_ids) -> np.ndarray:
        """``(len(points),)``: which entries are one of ``node_ids``."""
        wanted = np.asarray(node_ids, dtype=np.int64).ravel()
        held = np.zeros(len(self.node_ids) + 1, dtype=bool)   # + the absent node
        if len(wanted) and len(self.node_ids):
            pos = np.minimum(np.searchsorted(self.node_ids, wanted), len(self.node_ids) - 1)
            held[pos[self.node_ids[pos] == wanted]] = True
        return held[self.points]

#: Every modelled ``*SECTION_*``. The index used to hold only the solid, shell
#: and (in one of its three copies) thick-shell forms, so a beam, discrete or
#: seatbelt part had no section as far as the graph was concerned -- and
#: validate() reported each one's SECID as dangling: 1,183 of them on THUMS,
#: whose muscles are beams.
_SECTION_CLASSES = (SectionSolidKeyword, SectionShellKeyword, SectionTshellKeyword,
                    SectionBeamKeyword, SectionDiscreteKeyword, SectionSeatbeltKeyword)

#: The empty id array, shared by every resolution that comes back with nothing.
_NO_IDS = np.zeros(0, dtype=np.int64)


def _unique_in_order(names) -> tuple[str, ...]:
    """``names`` with duplicates dropped, first occurrence kept.

    A set can carry fifty ``BOX`` cards; the gap it leaves is one thing, said once.

    Examples
    --------
    >>> _unique_in_order(["BOX", "VOL", "BOX"])
    ('BOX', 'VOL')
    """
    return tuple(dict.fromkeys(names))

#: ``{element keyword class: does its family carry a part id?}``. ``FIELDS`` is a
#: class attribute, so the answer is the class's, not the keyword's -- and the
#: scans below ask it once per block on every call.
_HAS_PID: dict[type, bool] = {}


def _has_pid(kw) -> bool:
    """Whether ``kw``'s family has a ``pid`` column (``*ELEMENT_PLOTEL`` has none)."""
    cls = type(kw)
    known = _HAS_PID.get(cls)
    if known is None:
        known = _HAS_PID[cls] = any(f.name == "pid" for f in cls.FIELDS)
    return known


#: Integer fields that hold an entity's own/foreign id (a part, section, material
#: id, ...), not a load-curve reference; skipped when resolving the curves a
#: keyword references so they cannot be mistaken for a curve id.
_NON_CURVE_ID_FIELDS = frozenset(
    {"mid", "secid", "pid", "hgid", "eosid", "tmid", "cid", "pida", "pidb"})


#: The node-set and part-set classes whose members the dedicated pass checks.
_NODE_SET_CLASSES = (SetNodeKeyword, SetNodeGeneralKeyword, SetNodeGenerateKeyword,
                     SetNodeAddKeyword)
_PART_SET_CLASSES = (SetPartKeyword, SetPartGeneralKeyword, SetPartAddKeyword)


def _category(kw) -> str:
    """A keyword's written name, less the title option: ``*CONTACT_..._TITLE`` ->
    ``contact_...``."""
    return kw.name.upper().removesuffix("_TITLE").lstrip("*").lower()


def _raw_value(kw, ref):
    """The raw token a scalar reference reads (to resolve a ``&parameter``)."""
    name = getattr(ref, "name", None)
    for store in ("values", "header"):
        holder = getattr(kw, store, None)
        if isinstance(holder, Mapping) and name in holder:
            return holder[name]
    return getattr(kw, name, None) if name else None


class IdIndex(dict):
    """Keywords by id, an id given as a ``&parameter`` keyed by its value.

    A model that numbers its parts, sections or materials through
    ``*PARAMETER`` (``&pid_head``) has them under the number a referrer names
    -- ``graph.parts[1]`` -- and a lookup by the reference itself
    (``graph.parts[part["pid"]]``) resolves it the same way. An id whose
    parameter is undefined stays under the reference.
    """

    def __init__(self, key) -> None:
        super().__init__()
        self._key = key

    def __getitem__(self, k):
        return super().__getitem__(self._key(k))

    def __setitem__(self, k, value) -> None:
        super().__setitem__(self._key(k), value)

    def __contains__(self, k) -> bool:
        return super().__contains__(self._key(k))

    def __delitem__(self, k) -> None:
        super().__delitem__(self._key(k))

    def get(self, k, default=None):
        return super().get(self._key(k), default)

    def setdefault(self, k, default=None):
        return super().setdefault(self._key(k), default)

    def pop(self, k, *default):
        return super().pop(self._key(k), *default)


def _extends_material(kw) -> bool:
    """Whether ``kw`` adds to a material (``*MAT_ADD_*``) rather than defining one."""
    return bool(getattr(type(kw), "EXTENDS_MATERIAL", False))


def _material_id(kw):
    """A material card's MID, or None."""
    mid = getattr(kw, "mid", None)
    if mid is None and hasattr(kw, "values"):
        mid = kw.values.get("mid")
    return mid


@dataclass(frozen=True)
class DanglingRef:
    """A reference to an id that has no definition.

    Attributes
    ----------
    category : str
        What kind of referrer (e.g. ``"part"``, ``"element"``, ``"set_node"``).
    referrer : object
        The id of the referring entity.
    kind : str
        The referenced entity kind (e.g. ``"section"``, ``"node"``).
    missing_id : object
        The id that could not be resolved.
    """

    category: str
    referrer: object
    kind: str
    missing_id: object


@dataclass(frozen=True)
class UnverifiedRef:
    """A reference whose target is not in what was read -- and may be in what was not.

    The id is not defined by any keyword the reader parsed, but the deck holds
    a block kept verbatim whose name says it could define one (``because``):
    an unsupported ``*DEFINE_BOX`` for a box id. Reported apart from
    :class:`DanglingRef` because it is not a finding about the model, it is a
    limit of the read.
    """

    category: str
    referrer: object
    kind: str
    missing_id: object
    because: tuple[str, ...]


@dataclass(frozen=True)
class DuplicateId:
    """An id defined more than once within an entity category."""

    category: str
    id: object
    count: int


@dataclass
class ValidationReport:
    """Result of :meth:`ModelGraph.validate` / :meth:`Deck.validate`.

    Two questions, deliberately kept apart. :attr:`ok` is about the model that
    was read: nothing in it points at an id that is not there, and nothing
    defines one twice. :attr:`complete` is about whether that model is the whole
    deck, and in the units it claims -- an ``*INCLUDE`` that could not be found
    leaves a model which is perfectly consistent with itself and still missing a
    leg, and an ``*INCLUDE_TRANSFORM`` carrying unit factors leaves one whose
    numbers are consistent with each other but not all in the same system.

    Reading only ``ok`` is how a deck that was never fully read gets called
    clean, so a caller that is about to trust the answer wants both. The same
    split the check reports in :mod:`HBMToolbox.Tools` make
    (:class:`~HBMToolbox.Tools.report.CheckReport`); it is spelled out again
    here rather than inherited, because the model layer does not depend on
    ``Tools``.

    ``bool(report)`` stays :attr:`ok` alone: it is what the deck *contains* that
    a truth test has always meant here, and quietly folding coverage into it
    would change the answer for every caller that already asks.
    """

    dangling: list[DanglingRef]
    duplicates: list[DuplicateId]
    #: Every ``*INCLUDE`` the reader could not find (see
    #: :class:`~HBMToolbox.DynaParser.model.includes.UnresolvedInclude`).
    #: Defaulted, so a report built from the graph alone still constructs.
    unresolved_includes: list = field(default_factory=list)
    #: Every ``*INCLUDE_TRANSFORM`` whose unit factors are not applied (see
    #: :class:`~HBMToolbox.DynaParser.model.includes.UnitTransformedInclude`).
    unit_transformed_includes: list = field(default_factory=list)
    #: References to an id no parsed keyword defines, where a block kept
    #: verbatim may define it (see :class:`UnverifiedRef`).
    unverified: list = field(default_factory=list)
    #: Ids a file defines outside the label range it numbers in
    #: (``$PR_MIN_LABEL`` ...; see :class:`~.labels.OutsideLabelRange`). Neither
    #: :attr:`ok` nor :attr:`complete` reads it: LS-DYNA runs such a model, it
    #: only breaks the numbering the model's files agreed on.
    outside_label_range: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing in the model contradicts itself.

        Says nothing about whether the whole model was read -- that is
        :attr:`complete`, and the two are only the same answer for a deck that
        resolved every file it asked for.
        """
        return not self.dangling and not self.duplicates

    @property
    def complete(self) -> bool:
        """True when the whole deck was read, and all of it in one unit system.

        False for a file that could not be found (nothing of it was read) and
        for one pulled in by an ``*INCLUDE_TRANSFORM`` with unit factors (it was
        read, but its numbers are in the units *it* was written in). Both leave
        a model that is less than what the deck describes, which is the one
        thing :attr:`ok` cannot say. And False when a reference could not be
        checked because what it names may be in a block that was kept verbatim
        rather than read (:attr:`unverified`).
        """
        return (not self.unresolved_includes and not self.unit_transformed_includes
                and not self.unverified)

    def __bool__(self) -> bool:
        return self.ok


class ResolvedSet:
    """A ``*SET_*_GENERAL`` / ``_GENERATE`` / ``_ADD`` set resolved to explicit ids.

    Exposes the same ``sid`` / ``name`` / ``ids`` surface as a ``_LIST`` set, so
    ``graph.<kind>_sets[sid].ids`` works uniformly regardless of the set form.
    The wrapped keyword is preserved (``.keyword``), so its option cards still
    round-trip; ``ids`` is resolved lazily (and cached) via ``resolve(graph,
    keyword)``, so decks with unresolvable (e.g. ``BOX``-based) sets still build
    the index -- the cost is paid only for sets that are queried.

    Membership is tested with ``id in resolved_set`` or :meth:`has`; the
    kind-named aliases :meth:`has_node` / :meth:`has_part` / :meth:`has_element`
    read the same way for the corresponding set kinds. The test is against a
    member set built once with the ids, not a scan of the array, because the
    question this class exists to answer is usually asked about many ids in a row.

    What could not be resolved
    --------------------------
    A ``*SET_NODE_GENERAL`` may select by geometry (``BOX``, ``VOL``) or by an
    S-ALE mesh region, and none of that is derivable from the keyword deck alone.
    Those options are *not* silently dropped: :attr:`unresolved` names them and
    :attr:`complete` is False, so a False from :meth:`has` can be told apart from
    a False that only means "this library could not see that far". A set that
    resolves through another set inherits its gaps.
    """

    def __init__(self, graph: ModelGraph, keyword, resolve) -> None:
        self._graph = graph
        self.keyword = keyword
        self._resolve = resolve
        #: ``[mesh version, (ids, unresolved), members or None]`` of the last
        #: resolution, or None. Keyed by the version because what a set selects
        #: can change under it -- ``ALL`` nodes is a different set of ids once
        #: nodes have been added -- while the set index itself is still current.
        self._cache: list | None = None

    @property
    def name(self) -> str:
        return self.keyword.name

    @property
    def sid(self) -> object:
        return self.keyword.sid

    @property
    def _resolved(self) -> tuple[np.ndarray, tuple[str, ...]]:
        """``(ids, unresolved)``, guarded against a set that resolves through itself.

        A deck can name a set from inside that same set (directly, or around a
        ring of ``_ADD`` / ``SET`` references). Re-entering the resolution would
        recurse until the stack ran out, so the second entry stops and reports the
        cycle instead; the outer call completes normally and caches the real
        answer over the marker.

        Cached until the mesh moves under it (see :attr:`_cache`).
        """
        version = self._graph._mesh_version
        cached = self._cache
        if cached is not None and cached[0] == version:
            return cached[1]

        stack = self._graph._resolving
        token = id(self)
        if token in stack:
            return _NO_IDS, (f"{self.name} {self.sid} (cyclic reference)",)
        stack.add(token)
        try:
            resolved = self._resolve(self._graph, self.keyword)
        finally:
            stack.discard(token)
        self._cache = [version, resolved, None]
        return resolved

    @property
    def ids(self) -> np.ndarray:
        """The set's members as an explicit id array."""
        return self._resolved[0]

    @property
    def unresolved(self) -> tuple[str, ...]:
        """What the resolution could not account for (option names, missing sets)."""
        return self._resolved[1]

    @property
    def complete(self) -> bool:
        """True when every option of the set could be resolved."""
        return not self._resolved[1]

    @property
    def _members(self) -> frozenset:
        ids = self.ids                          # resolves, filling _cache ...
        cache = self._cache
        if cache is None or cache[0] != self._graph._mesh_version:
            # ... unless the resolution was the cyclic-reference stop, which
            # caches nothing. Answer for the ids in hand, do not keep them.
            return frozenset(ids.tolist())
        if cache[2] is None:
            cache[2] = frozenset(ids.tolist())
        return cache[2]

    def has(self, eid: int) -> bool:
        """True if ``eid`` is a member of the resolved set."""
        return int(eid) in self._members

    def __len__(self) -> int:
        return len(self._members)

    __contains__ = has
    has_node = has
    has_part = has
    has_element = has
    has_node_id = has
    has_part_id = has
    has_element_id = has


class EvaluatedSet:
    """A set of any form resolved to explicit ids, with O(1) membership tests.

    Holds the fully-expanded id array of a set regardless of its form -- ``_LIST``,
    ``_GENERATE`` (id ranges), ``_GENERAL`` (``PART`` / ``ELEM`` / ``ALL`` option
    cards, including the ``D``-prefixed *removals*) or ``_ADD`` (union of other
    sets). ``has_node_id`` / ``has_element_id`` / ``has_part_id`` are aliases of
    the generic :meth:`has` (a set holds one entity kind, so the member is just an
    id) and read naturally for the set's kind. Iterating yields the ids in order.

    :attr:`unresolved` carries anything the expansion could not account for --
    a ``BOX`` option, a set that does not exist -- and :attr:`complete` is False
    while it does. ``has`` returning False on an incomplete set means "not among
    the members that could be worked out", which is a weaker statement than "not
    in the set"; ``ok = ev.has(n)`` is only the second when ``ev.complete``.
    """

    def __init__(self, sid, name: str, ids: np.ndarray, unresolved=()) -> None:
        self.sid = sid
        self.name = name
        self.ids = np.asarray(ids, dtype=np.int64)
        #: Options / references the resolution could not account for.
        self.unresolved: tuple[str, ...] = tuple(unresolved)
        self._members = frozenset(int(i) for i in self.ids.tolist())

    @property
    def complete(self) -> bool:
        """True when nothing was left unresolved (see :attr:`unresolved`)."""
        return not self.unresolved

    def has(self, entity_id: int) -> bool:
        """True if ``entity_id`` is a member of the evaluated set."""
        return int(entity_id) in self._members

    __contains__ = has
    has_node_id = has
    has_element_id = has
    has_part_id = has

    def __iter__(self):
        return iter(self.ids.tolist())

    def __len__(self) -> int:
        return len(self._members)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        gaps = f", unresolved {list(self.unresolved)}" if self.unresolved else ""
        return f"EvaluatedSet({self.name} sid={self.sid}, {len(self)} ids{gaps})"


#: ``scope -> the cached indices an edit of that kind invalidates``, used by
#: :meth:`ModelGraph.invalidate`. Anything not listed here (``"all"``) clears
#: every index; these are the narrower drops, so that appending nodes mid-pass
#: does not also throw away the part / material / section indices standing
#: beside them -- mirroring a model adds nodes and elements between graph
#: queries, and dropping everything on each batch would put back the O(N)
#: rebuild this cache exists to remove.
#:
#: Each also moves the graph's mesh version, which is what a *resolved* set
#: watches: a ``*SET_NODE_GENERAL`` selecting ``ALL`` nodes has to answer for the
#: nodes added since it last resolved. The set *dicts* stay -- rebuilding them
#: would re-resolve every listed set as well, and a ``_LIST`` set's members are
#: written in the deck, not derived from the mesh.
#: ``part_of`` is an element's PID rewritten (:meth:`Deck.move_elements_to_part`):
#: no element moved block or id, so the element index stands.
_SCOPES = {
    "nodes": ("_node_loc",),
    "elements": ("_element_loc", "_part_element_cache",
                 "_part_rows", "_all_part_node_pairs"),
    "connectivity": (),
    "part_of": ("_part_element_cache", "_part_rows", "_all_part_node_pairs"),
}

#: ``index -> is this keyword one of the ones it is built from?`` Each index
#: builder reads exactly one family of keywords (``parts`` reads ``*PART``,
#: ``curves`` the define family, ``materials`` the ``*MAT_`` names), so a keyword
#: joining or leaving the deck need only cost the indices that would have seen
#: it: adding a part does not cost the element index its 25 000 entries.
#:
#: An index that is not listed is dropped by any keyword at all, which is the
#: safe answer and the one a *new* index gets for free -- this map is what has
#: been checked, not what happens to be cached today.
def _is_element(kw) -> bool:
    return isinstance(kw, _ElementKeyword)


_INDEX_FEEDS = {
    "_node_loc": lambda kw: isinstance(kw, NodeKeyword),
    "_element_loc": _is_element,
    "_part_element_cache": _is_element,
    "_part_rows": _is_element,
    "parts": lambda kw: isinstance(kw, PartKeyword),
    "sections": lambda kw: isinstance(kw, _SECTION_CLASSES),
    "hourglasses": lambda kw: isinstance(kw, HourglassKeyword),
    # *MAT_ is matched by name: so is the materials index -- the materials have
    # no one base class to test.
    "materials": lambda kw: kw.name.upper().startswith("*MAT_"),
    "node_sets": lambda kw: isinstance(kw, (SetNodeKeyword, SetNodeGeneralKeyword,
                                            SetNodeGenerateKeyword, SetNodeAddKeyword)),
    "part_sets": lambda kw: isinstance(kw, (SetPartKeyword, SetPartGeneralKeyword,
                                            SetPartAddKeyword)),
    "shell_sets": lambda kw: isinstance(kw, (SetShellKeyword, SetShellGeneralKeyword,
                                             SetShellAddKeyword)),
    "solid_sets": lambda kw: isinstance(kw, (SetSolidKeyword, SetSolidGeneralKeyword,
                                             SetSolidAddKeyword)),
    "beam_sets": lambda kw: isinstance(kw, SetBeamKeyword),
    "segment_sets": lambda kw: isinstance(kw, SetSegmentKeyword),
    "part_trees": lambda kw: isinstance(kw, SetPartTreeKeyword),
    "curves": lambda kw: isinstance(kw, (DefineCurveKeyword, DefineCurveSmoothKeyword,
                                         _FunctionTextKeyword, TableKeyword)),
    "_parameters": lambda kw: isinstance(kw, _ParameterBase),
}



class ModelGraph:
    """Lazily-built index and cross-reference resolver over a :class:`Deck`.

    Indices are cached on the instance and kept valid by the deck: every deck
    edit that could move an id calls :meth:`invalidate` with what it changed, so
    one graph can serve a deck for its whole lifetime (:attr:`Deck.graph`). Code
    that edits a keyword's table directly, behind the deck's back, has to say so
    with :meth:`Deck.invalidate_graph`.
    """

    #: Instance attributes that are state rather than cached indices, and so
    #: survive :meth:`invalidate`. Everything else in ``__dict__`` is an index.
    _STATE = frozenset({"_deck", "_resolving", "_mesh_version", "_table_lock",
                        "_table_slot"})

    def __init__(self, deck) -> None:
        self._deck = deck
        #: Bumped by every mesh edit; a :class:`ResolvedSet` re-resolves when it
        #: moves, which is cheaper than dropping and rebuilding the set indices.
        self._mesh_version = 0
        #: Sets currently being resolved, so one that references itself (around a
        #: ring of ``_ADD`` / ``SET`` references, or directly) stops instead of
        #: recursing -- see :meth:`ResolvedSet._resolved`.
        self._resolving: set[int] = set()
        #: Held while :meth:`element_node_table` builds, so that a caller asking
        #: while a thread builds it ahead waits for that one, not builds another.
        self._table_lock = threading.Lock()
        #: ``[(mesh_version, table)]`` once built. A slot made here and written
        #: into, not an attribute set when the table is done: that would add to
        #: ``__dict__`` from the thread building ahead while :meth:`invalidate`
        #: walks it on the window's ("dictionary changed size during
        #: iteration"). Valid while the version is the graph's.
        self._table_slot: list = [None]
        deck._register_graph(self)

    @property
    def mesh_version(self) -> int:
        """A number that changes with every edit that can change what the elements,
        parts and sets hold -- keywords added or removed, rows appended, an element's
        nodes rewritten, or an explicit :meth:`~.Deck.invalidate_graph`.

        For a caller that keeps a result of the mesh (the nodes of a selection,
        say) and wants to know when it may be stale: keep the number with it, and
        read it again before using the result.
        """
        return self._mesh_version

    def invalidate(self, scope: str = "all") -> None:
        """Drop the cached indices a deck edit of kind ``scope`` invalidated.

        ``scope`` is ``"nodes"`` / ``"elements"`` (rows appended to or removed
        from a ``*NODE`` / ``*ELEMENT`` block), ``"connectivity"`` (an element's
        nodes rewritten, no id moved) or ``"all"`` -- the keyword list itself
        changed, or the caller does not know. Dropped indices are rebuilt on the
        next query that needs one, so this is O(1): it forgets, it does not
        rebuild.
        """
        cache = self.__dict__
        names = _SCOPES.get(scope)
        if names is None:                       # "all", or a scope we don't know
            names = [name for name in cache if name not in self._STATE]
        for name in names:
            cache.pop(name, None)
        self._mesh_version += 1

    def keyword_changed(self, keyword) -> None:
        """Drop what a keyword joining or leaving the deck invalidated.

        The narrow form of :meth:`invalidate` for the one edit that names what
        changed: adding a ``*PART`` mid-pass leaves the node and element indices
        standing, because the part index is the only one built from ``*PART``
        keywords (see :data:`_INDEX_FEEDS`). Only what is built is even asked --
        a deck being filled in between queries has nothing to drop after the
        first keyword of a kind.
        """
        cache = self.__dict__
        if len(cache) > len(self._STATE):    # something is built; is it still true?
            if isinstance(keyword, _ParameterBase):
                # A parameter is a *value*, and every index that resolves a
                # ``&name`` id read it. Nothing survives that.
                self.invalidate()
                return
            for name in [n for n in cache if n not in self._STATE]:
                feeds = _INDEX_FEEDS.get(name)
                if feeds is None or feeds(keyword):
                    del cache[name]
        # A resolved set may have selected through what just changed -- ``ALL``
        # nodes, a part's shells -- so it re-resolves on next use.
        self._mesh_version += 1

    def rows_appended(self, keyword, start: int) -> None:
        """Index the rows ``keyword`` grew by, instead of dropping the index.

        ``start`` is the row the new rows begin at (the block's length before the
        append). A ``*NODE`` / ``*ELEMENT`` block that grows leaves every row
        already indexed where it was, so the location indices only have to learn
        the new ones -- which is the difference between a model-building pass
        costing what it adds and costing the whole deck per batch. Indices that
        are not built yet stay unbuilt; the rest of :meth:`invalidate`'s
        ``"nodes"`` / ``"elements"`` scope still applies.

        An id that the appended rows *repeat* now resolves to the appended row.
        A rebuild would give the last row in deck order, which is the same answer
        unless the block being grown is not the last one holding that id -- and a
        deck with an id in two blocks is one ``validate()`` reports as duplicate.
        """
        cache = self.__dict__
        if isinstance(keyword, NodeKeyword):
            index = cache.get("_node_loc")
            if index is not None:
                for row, nid in enumerate(keyword.ids[start:].tolist(), start):
                    index[nid] = (keyword, row)
        elif isinstance(keyword, _ElementKeyword):
            index = cache.get("_element_loc")
            if index is not None and not index.extend(keyword, start):
                del cache["_element_loc"]
            # Rows of one part sit at positions in a concatenation of every
            # element block, so an append renumbers them: rebuilt, not extended
            # (numpy, and an order of magnitude cheaper than the dicts above).
            cache.pop("_part_element_cache", None)
            # Per-block rows do not renumber on an append, but the appended rows
            # are not in the index yet, so it is rebuilt rather than extended.
            cache.pop("_part_rows", None)
            # Same story: the appended rows' (node, part) pairs are not in it yet.
            cache.pop("_all_part_node_pairs", None)
        else:                                   # not a block this indexes by row
            self.keyword_changed(keyword)
            return
        self._mesh_version += 1

    # -- id indices -------------------------------------------------------
    @cached_property
    def _parameters(self):
        """The deck's ``*PARAMETER`` table, built once (``_resolve_id`` is hot)."""
        return self._deck.parameters

    def value(self, value, default=None):
        """A field's value with a ``&parameter`` resolved: the number (or text)
        it stands for, ``default`` for one that is undefined or cyclic. Any
        other value passes through."""
        if not isinstance(value, ParameterRef):
            return value
        try:
            return self._parameters.resolve_ref(value)
        except Exception:        # noqa: BLE001 -- unknown/cyclic parameter
            return default

    def _id_key(self, value):
        """An id as an :class:`IdIndex` keys it: a ``&parameter`` by its value
        (an integral real as the int), anything else as it is."""
        if not isinstance(value, ParameterRef):
            return value
        resolved = self.value(value)
        if isinstance(resolved, (float, np.floating)) and float(resolved).is_integer():
            return int(resolved)
        if isinstance(resolved, (int, np.integer)) and not isinstance(resolved, bool):
            return int(resolved)
        return value

    def _id_index(self, pairs=()) -> IdIndex:
        out = IdIndex(self._id_key)
        for k, v in pairs:
            out[k] = v
        return out

    @cached_property
    def _node_loc(self) -> dict[int, tuple[NodeKeyword, int]]:
        index: dict[int, tuple[NodeKeyword, int]] = {}
        for kw in self._deck.keywords:
            if isinstance(kw, NodeKeyword):
                for row, nid in enumerate(kw.ids.tolist()):
                    index[nid] = (kw, row)
        return index

    @cached_property
    def _element_loc(self) -> ElementIndex:
        """Locate an element by its identity ``(family, eid)``.

        In LS-DYNA an element's identity is ``(family, id)`` -- a shell and a solid
        can both be element 5 -- so a bare id is not enough to find it. An
        :class:`~.element_index.ElementIndex`: sorted id columns per family rather
        than a dict, which on a human body model is tens of megabytes instead of
        half a gigabyte. :meth:`_find_element` does the lookup (exact when the
        family is known, best-effort from a bare id otherwise).
        """
        return ElementIndex(kw for kw in self._deck.keywords if isinstance(kw, _ElementKeyword))

    def _find_element(
        self, eid: int, kind: str | None = None
    ) -> tuple[_ElementKeyword, int] | None:
        """Locate ``(keyword, row)`` for element ``eid``, or ``None`` if absent.

        With ``kind`` the lookup is exact -- the one element of that family with that
        id. Without it the id is resolved best-effort to the first family carrying it
        in deck order; that is unambiguous unless the id collides across families, in
        which case there is no right answer without a family and the caller should
        pass one.
        """
        eid = int(eid)
        if kind is not None:
            return self._element_loc.get((kind, eid))
        fams = self._element_loc.families(eid)
        if not fams:
            return None
        return self._element_loc[(fams[0], eid)]

    @cached_property
    def parts(self) -> dict[int, PartKeyword]:
        return self._id_index((kw["pid"], kw) for kw in self._deck.keywords
                              if isinstance(kw, PartKeyword))

    @cached_property
    def sections(self) -> dict:
        return self._id_index((kw["secid"], kw) for kw in self._deck.keywords
                              if isinstance(kw, _SECTION_CLASSES))

    @cached_property
    def hourglasses(self) -> dict:
        return self._id_index((kw["hgid"], kw) for kw in self._deck.keywords
                              if isinstance(kw, HourglassKeyword))

    @cached_property
    def materials(self) -> dict:
        """Material definitions by id.

        A ``*MAT_ADD_EROSION`` / ``*MAT_ADD_DAMAGE_GISSMO`` is left out: it
        carries the MID of the material it extends, and indexed here it took
        that material's place -- a part's material came back as the erosion
        card, with no density, and the pair read as a duplicate id. Those are
        :attr:`material_extensions`.
        """
        out = self._id_index()
        for kw in self._deck.keywords:
            if kw.name.upper().startswith("*MAT_") and not _extends_material(kw):
                mid = _material_id(kw)
                if mid is not None:
                    out[mid] = kw
        return out

    @cached_property
    def material_extensions(self) -> dict:
        """``mid -> [cards]`` adding to material ``mid`` (``*MAT_ADD_*``), in order."""
        out = self._id_index()
        for kw in self._deck.keywords:
            if _extends_material(kw):
                mid = _material_id(kw)
                if mid is not None:
                    out.setdefault(mid, []).append(kw)
        return out

    @cached_property
    def node_sets(self) -> dict:
        """Node sets by id.

        The ``_LIST`` / bare forms map to their keyword (``.ids`` is the listed
        nodes); the ``_GENERAL`` / ``_GENERATE`` / ``_ADD`` forms map to a
        :class:`ResolvedSet` whose ``.ids`` expands them -- for ``_GENERAL``, the
        ``NODE`` / ``PART`` / ``SET_NODE`` / ``SET_SHELL`` / ``SET_SOLID`` / ``ALL``
        option cards and their ``D``-prefixed removals (the keyword itself still
        round-trips in its general form). Options selecting by geometry are
        reported through ``.unresolved`` rather than dropped.
        """
        out = self._id_index()
        for kw in self._deck.keywords:
            if isinstance(kw, SetNodeKeyword):
                self._put_list_set(out, kw)
            elif isinstance(kw, SetNodeGeneralKeyword):
                out[kw.sid] = ResolvedSet(self, kw, ModelGraph._resolve_general_node_set)
            elif isinstance(kw, SetNodeGenerateKeyword):
                out[kw.sid] = ResolvedSet(self, kw, ModelGraph._resolve_generate)
            elif isinstance(kw, SetNodeAddKeyword):
                out[kw.sid] = ResolvedSet(self, kw, ModelGraph._resolve_add("node_sets"))
        return out

    @staticmethod
    def _resolve_generate(graph: ModelGraph, keyword):
        """Expand a ``*SET_*_GENERATE`` set's inclusive ``(beg, end)`` ranges."""
        spans = [np.arange(int(b), int(e) + 1, dtype=np.int64)
                 for b, e in keyword.ranges if int(e) >= int(b)]
        return (sorted_unique(np.concatenate(spans)) if spans else _NO_IDS), ()

    @staticmethod
    def _resolve_add(member_attr: str):
        """A resolver for a ``*SET_*_ADD``: union the resolved ids of its member sets.

        ``*SET_*_ADD`` lists *other set ids* of the same kind; the union of their
        resolved ids is this set's content. Members are looked up in ``member_attr``
        (e.g. ``"node_sets"``) so nested ADD-of-ADD and ADD-of-GENERAL resolve too --
        and a member that is missing, or that has gaps of its own, is reported
        rather than quietly making the union smaller.
        """
        def resolve(graph: ModelGraph, keyword):
            ids, unresolved = graph._expand_sets(member_attr, keyword.ids)
            members = np.asarray(ids, dtype=np.int64)
            return (sorted_unique(members) if len(members) else _NO_IDS), unresolved
        return resolve

    def _expand_sets(self, member_attr: str, sids) -> tuple[list[int], list[str]]:
        """The ids of the sets ``sids``, and what could not be got from them.

        The one place a set is resolved *through* another set -- ``*SET_*_ADD``'s
        members and the ``SET`` / ``SET_NODE`` options of a ``_GENERAL``. A member
        that no set defines is reported as a gap: an undefined member makes the
        union smaller in exactly the way a genuinely empty one does, and the two
        must not read alike.
        """
        table = getattr(self, member_attr)
        kind = member_attr[:-1].replace("_", " ")
        ids: list[int] = []
        unresolved: list[str] = []
        for raw in sids:
            sid = int(raw)
            entry = table.get(sid)
            if entry is None:
                unresolved.append(f"{kind} {sid} (undefined)")
                continue
            ids.extend(int(i) for i in np.asarray(entry.ids, dtype=np.int64).tolist())
            unresolved.extend(getattr(entry, "unresolved", ()))
        return ids, unresolved

    @cached_property
    def part_sets(self) -> dict:
        """Part sets by id.

        The ``_LIST`` / bare forms map to their keyword (``.ids`` is the listed
        parts); ``*SET_PART_GENERAL`` sets map to a :class:`ResolvedSet` whose
        ``.ids`` expands the ``PART`` / ``SET`` / ``ALL`` option cards (the keyword
        itself still round-trips in its general form).
        """
        out = self._id_index()
        for kw in self._deck.keywords:
            if isinstance(kw, SetPartKeyword):
                self._put_list_set(out, kw)
            elif isinstance(kw, SetPartGeneralKeyword):
                out[kw.sid] = ResolvedSet(self, kw, ModelGraph._resolve_general_part_set)
            elif isinstance(kw, SetPartAddKeyword):
                out[kw.sid] = ResolvedSet(self, kw, ModelGraph._resolve_add("part_sets"))
        return out

    @cached_property
    def part_trees(self) -> dict:
        """``*SET_PART_TREE`` branches by branch id (BRID)."""
        return self._id_index((kw.sid, kw) for kw in self._deck.keywords
                              if isinstance(kw, SetPartTreeKeyword))

    def branch_parts(self, brid: int) -> tuple[list[int], list[str]]:
        """The parts at and below branch ``brid``, and what could not be followed.

        ``(part ids, unresolved)``: the parts listed in the branch and in every
        sub-branch under it, sorted, and a line per branch that is not defined or
        is reached twice on one path (a cycle, which the manual rules out: "a
        branch or part cannot belong to more than one branch"). An undefined
        branch makes the answer smaller, so it is said rather than dropped.
        """
        parts: set[int] = set()
        unresolved: list[str] = []

        def walk(branch: int, path: tuple[int, ...]) -> None:
            if branch in path:
                unresolved.append(f"branch {branch} (cycle)")
                return
            kw = self.part_trees.get(branch)
            if kw is None:
                unresolved.append(f"branch {branch} (undefined)")
                return
            parts.update(int(p) for p in kw.parts.tolist())
            for sub in kw.branches.tolist():
                walk(int(sub), (*path, branch))

        walk(int(brid), ())
        return sorted(parts), unresolved

    @cached_property
    def shell_sets(self) -> dict:
        """Shell-element sets by id.

        The ``_LIST`` / bare forms map to their keyword (``.ids`` is the listed
        elements); ``*SET_SHELL_GENERAL`` sets map to a :class:`ResolvedSet`
        whose ``.ids`` expands the ``PART`` / ``ELEM`` / ``SET`` / ``ALL`` option
        cards.
        """
        return self._element_sets(SetShellKeyword, SetShellGeneralKeyword,
                                  SetShellAddKeyword, ElementShellKeyword, "shell_sets")

    @cached_property
    def solid_sets(self) -> dict:
        """Solid-element sets by id (see :meth:`shell_sets` for the resolution)."""
        return self._element_sets(SetSolidKeyword, SetSolidGeneralKeyword,
                                  SetSolidAddKeyword, ElementSolidKeyword, "solid_sets")

    @cached_property
    def beam_sets(self) -> dict:
        """Beam-element sets by id (``*SET_BEAM``; there is no general or add
        form modelled for beams)."""
        return self._element_sets(SetBeamKeyword, (), (), ElementBeamKeyword, "beam_sets")

    def _put_list_set(self, out, kw) -> None:
        """Index list set ``kw`` by its SID. ``_COLLECT`` blocks with one SID
        are one set, their ids united (LS-DYNA's own reading of the option);
        any other repeated SID keeps the last, as before."""
        prev = out.get(kw.sid)
        blocks = getattr(prev, "_collected", None)
        if blocks is None and getattr(prev, "collect", False):
            blocks = [prev]
        if not getattr(kw, "collect", False) or blocks is None:
            out[kw.sid] = kw
            return
        blocks = [*blocks, kw]

        def union(_graph, _keyword, blocks=blocks):
            ids = np.concatenate([np.asarray(b.ids, dtype=np.int64) for b in blocks])
            return (sorted_unique(ids) if len(ids) else _NO_IDS), ()

        merged = ResolvedSet(self, blocks[0], union)
        merged._collected = blocks
        out[kw.sid] = merged

    def _element_sets(self, list_cls: type, general_cls: type, add_cls: type,
                      element_type: type, member_attr: str) -> dict:
        def resolve(graph, keyword):
            return graph._resolve_general_set(keyword, element_type, member_attr)
        add_resolve = ModelGraph._resolve_add(member_attr)
        out = self._id_index()
        for kw in self._deck.keywords:
            if isinstance(kw, list_cls):
                self._put_list_set(out, kw)
            elif isinstance(kw, general_cls):
                out[kw.sid] = ResolvedSet(self, kw, resolve)
            elif isinstance(kw, add_cls):
                out[kw.sid] = ResolvedSet(self, kw, add_resolve)
        return out

    # -- *SET_*_GENERAL resolution ---------------------------------------
    def _element_ids_of_type(self, element_type: type) -> list[int]:
        """All element ids of the given element keyword type, in deck order."""
        ids: list[int] = []
        for kw in self._deck.keywords:
            if isinstance(kw, element_type):
                ids.extend(kw.ids.tolist())
        return ids

    @cached_property
    def _part_element_cache(self) -> dict:
        """``{element_type: (eids, {pid: row indices})}``, filled on first use."""
        return {}

    def _part_element_index(self, element_type: type):
        """``(eids, {pid: row indices})`` for ``element_type``, built once and cached.

        ``eids`` holds every element id of that family in deck order; the mapping
        gives, per part, the rows it owns (ascending, i.e. still deck order). Built
        in one pass so a per-part query is a dict hit instead of a full rescan, and
        kept on the deck's graph, so the pass is shared across parts.
        """
        entry = self._part_element_cache.get(element_type)
        if entry is not None:
            return entry

        eid_blocks, pid_blocks = [], []
        for kw in self._deck.keywords:
            if not isinstance(kw, element_type):
                continue
            if not _has_pid(kw):
                continue
            eid_blocks.append(np.asarray(kw.ids, dtype=np.int64))
            pid_blocks.append(np.asarray(kw.table.column("pid"), dtype=np.int64))

        if eid_blocks:
            eids = np.concatenate(eid_blocks)
            pids = np.concatenate(pid_blocks)
            # stable sort by pid -> rows of each part stay in deck order
            order = np.argsort(pids, kind="stable")
            uniq, starts = np.unique(pids[order], return_index=True)
            by_pid = {int(p): rows for p, rows in
                      zip(uniq, np.split(order, starts[1:]), strict=True)}
        else:
            eids = np.zeros(0, dtype=np.int64)
            by_pid = {}

        entry = (eids, by_pid)
        self._part_element_cache[element_type] = entry
        return entry

    def _part_element_ids(self, pids, element_type: type) -> list[int]:
        """Element ids of ``element_type`` whose part id is in ``pids``, in deck order."""
        wanted = [int(p) for p in pids]
        if not wanted:
            return []
        eids, by_pid = self._part_element_index(element_type)
        blocks = [by_pid[p] for p in wanted if p in by_pid]
        if not blocks:
            return []
        # one part: already deck order; several: merge back into deck order
        rows = blocks[0] if len(blocks) == 1 else np.sort(np.concatenate(blocks))
        return [int(e) for e in eids[rows]]

    def _resolve_general(self, keyword: _SetGeneralBase, resolvers: dict):
        """Resolve a ``*SET_*_GENERAL`` set to ``(ids, unresolved)``.

        ``resolvers`` maps an option name to ``f(operands) -> (ids, unresolved)``;
        the option includes those ids, while a ``D``-prefixed option (``DPART`` for
        ``PART``, ...) excludes them. Option order is honoured -- an id re-added
        after exclusion stays in.

        An option with no resolver (``BOX`` and ``VOL``, which select by geometry;
        ``BRANCH``; the S-ALE mesh regions) is named in the returned ``unresolved``
        rather than passed over. It is the difference between a set this library
        worked out and one it only partly saw, and the caller cannot recover it
        afterwards: an ignored ``BOX`` leaves nothing behind in the id array.
        """
        selected: list[int] = []
        seen: set[int] = set()
        unresolved: list[str] = []

        def include(ids) -> None:
            for i in ids:
                i = int(i)
                if i not in seen:
                    seen.add(i)
                    selected.append(i)

        def exclude(ids) -> None:
            nonlocal selected, seen
            drop = {int(i) for i in ids}
            if not drop:
                return
            selected = [i for i in selected if i not in drop]
            seen = set(selected)

        for entry in keyword.options:
            option = entry.option
            if option in resolvers:
                resolver, removes = resolvers[option], False
            elif entry.removes and entry.base_option in resolvers:
                resolver, removes = resolvers[entry.base_option], True
            else:
                unresolved.append(option)
                continue
            ids, gaps = resolver(entry.ids)
            unresolved.extend(gaps)
            (exclude if removes else include)(ids)
        return np.array(selected, dtype=np.int64), _unique_in_order(unresolved)

    @cached_property
    def _part_rows(self) -> dict[int, list[tuple[_ElementKeyword, np.ndarray]]]:
        """``pid -> [(element keyword, its rows owned by that part), ...]``.

        One pass over the element blocks groups each block's rows by part id, so a
        part-scoped query reaches its own elements by dict hit instead of testing
        every element in the model against the wanted part. Kept per block rather
        than over a concatenation of all of them, so the rows it stores index
        straight into the block's columns -- which is what lets a caller gather
        just those rows (:meth:`_ElementKeyword.rows_connectivity`) instead of
        materialising the block.

        Costs one ``int64`` per element, against the ``k`` per element that
        holding the connectivity itself would.
        """
        index: dict[int, list[tuple[_ElementKeyword, np.ndarray]]] = {}
        for kw in self._deck.keywords:
            if not (isinstance(kw, _ElementKeyword) and len(kw.table) and _has_pid(kw)):
                continue
            pid_col = np.asarray(kw.table.column("pid"), dtype=np.int64)
            order = np.argsort(pid_col, kind="stable")      # rows stay in deck order
            uniq, starts = np.unique(pid_col[order], return_index=True)
            for pid, rows in zip(uniq, np.split(order, starts[1:]), strict=True):
                index.setdefault(int(pid), []).append((kw, rows))
        return index

    def _part_node_ids(self, pids) -> set[int]:
        """The node ids used by the elements of parts ``pids``."""
        wanted = [int(p) for p in pids]
        nodes: set[int] = set()
        if not wanted:
            return nodes
        index = self._part_rows
        for pid in wanted:
            for kw, rows in index.get(pid, ()):
                conn = kw.rows_connectivity(rows)
                nodes.update(conn[conn != 0].tolist())
        return nodes

    @cached_property
    def _all_part_node_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """``(node id, part id)`` for every used connectivity slot in the deck.

        One full pass over the element blocks -- the same work
        :meth:`part_node_pairs` and :meth:`adjacent_parts` used to repeat on
        *every* call, which made a caller that grows a part selection ring by
        ring (:meth:`adjacent_parts` chained a few times) rescan the whole
        element table once per ring. Built once and cached like the other
        element-derived indices above (dropped on the same ``"elements"``
        scope, see :data:`_SCOPES`): :meth:`part_node_pairs` filters it to the
        wanted parts, and :meth:`adjacent_parts` reads it the other way round
        -- which parts touch a given set of nodes -- which is what a per-part
        index (:attr:`_part_rows`) cannot answer without scanning every part.

        A node is repeated once per element that uses it (as
        :meth:`part_node_pairs` already documents), so this is as long as the
        deck's total connectivity, not its node count -- the same size trade
        the two methods already made when they built this per call.
        """
        nodes: list[np.ndarray] = []
        parts: list[np.ndarray] = []
        for kw in self._deck.keywords:
            if not (isinstance(kw, _ElementKeyword) and len(kw.table)):
                continue
            if not _has_pid(kw):
                continue
            pid = np.asarray(kw.table.column("pid"), dtype=np.int64)
            conn = kw.connectivity
            used = conn != 0
            if not used.any():
                continue
            nodes.append(conn[used])
            parts.append(np.repeat(pid, used.sum(axis=1)))
        if not nodes:
            return _NO_IDS, _NO_IDS
        return (np.concatenate(nodes).astype(np.int64, copy=False),
                np.concatenate(parts).astype(np.int64, copy=False))

    def _element_set_nodes(self, member_attr: str, sids, element_type: type):
        """The nodes of the elements of element sets ``sids`` (a node set's
        ``SET_SHELL`` / ``SET_SOLID`` option), and the sets' own gaps."""
        eids, unresolved = self._expand_sets(member_attr, sids)
        return sorted(self._element_node_ids(eids, element_type)), unresolved

    def _element_node_ids(self, eids, element_type: type) -> set[int]:
        """The node ids used by the elements ``eids`` of ``element_type``."""
        wanted = np.asarray([int(e) for e in eids], dtype=np.int64)
        nodes: set[int] = set()
        if not len(wanted):
            return nodes
        for kw in self._deck.keywords:
            if isinstance(kw, element_type) and len(kw.table):
                mask = np.isin(np.asarray(kw.ids, dtype=np.int64), wanted)
                if mask.any():
                    conn = kw.connectivity[mask]
                    nodes.update(conn[conn != 0].tolist())
        return nodes

    def _resolve_general_set(self, keyword: _SetGeneralBase, element_type: type,
                             member_attr: str):
        """Resolve a ``*SET_{SHELL,SOLID}_GENERAL`` to an element-id array.

        ``ELEM`` / ``PART`` / ``SET`` (other element sets of the same kind) /
        ``ALL``, each with its ``D``-prefixed removal.
        """
        return self._resolve_general(keyword, {
            "ELEM": lambda ops: (ops, ()),
            "PART": lambda ops: (self._part_element_ids(ops, element_type), ()),
            "SET": lambda ops: self._expand_sets(member_attr, ops),
            "ALL": lambda ops: (self._element_ids_of_type(element_type), ()),
        })

    def _resolve_general_node_set(self, keyword: _SetGeneralBase):
        """Resolve a ``*SET_NODE_GENERAL`` to a node-id array.

        ``NODE`` names nodes outright; every other resolvable option names them
        through something else -- ``PART`` the nodes of a part's elements,
        ``SET_NODE`` the members of another node set, ``SET_SHELL`` / ``SET_SOLID``
        the nodes of an element set's elements -- and ``ALL`` / ``NALL`` take the
        deck. Each has its ``D``-prefixed removal.
        """
        all_nodes = lambda ops: (sorted(self._node_loc), ())  # noqa: E731
        return self._resolve_general(keyword, {
            "NODE": lambda ops: (ops, ()),
            "PART": lambda ops: (sorted(self._part_node_ids(ops)), ()),
            "SET_NODE": lambda ops: self._expand_sets("node_sets", ops),
            "SET_SHELL": lambda ops: self._element_set_nodes(
                "shell_sets", ops, ElementShellKeyword),
            "SET_SOLID": lambda ops: self._element_set_nodes(
                "solid_sets", ops, ElementSolidKeyword),
            "ALL": all_nodes, "NALL": all_nodes,
        })

    def _resolve_general_part_set(self, keyword: _SetGeneralBase):
        """Resolve a ``*SET_PART_GENERAL`` to a part-id array (``PART`` / ``SET``
        -> the members of other part sets / ``ALL``, each with its ``D`` removal)."""
        return self._resolve_general(keyword, {
            "PART": lambda ops: (ops, ()),
            "SET": lambda ops: self._expand_sets("part_sets", ops),
            "ALL": lambda ops: (sorted(self.parts), ()),
        })

    @cached_property
    def segment_sets(self) -> dict:
        return self._id_index((kw.sid, kw) for kw in self._deck.keywords
                              if isinstance(kw, SetSegmentKeyword))

    @cached_property
    def curves(self) -> dict:
        """Curve / table / function keyword by *resolved* id.

        One index, because LS-DYNA gives them one id space: "functions, tables and
        load curves may not share common IDs". ``*DEFINE_CURVE``,
        ``*DEFINE_CURVE_FUNCTION`` and ``*DEFINE_CURVE_SMOOTH`` are keyed by their
        ``lcid``, ``*DEFINE_FUNCTION``
        by its ``fid``, and ``*DEFINE_TABLE`` by its ``tbid`` *and* by every owned
        curve's ``lcid`` (all pointing at the table, which owns and writes those
        curves). Parametrized ids (``&name``) are resolved through the deck's
        ``*PARAMETER`` table, so the key is the numeric id a referrer names.
        """
        out: dict = {}
        for kw in self._deck.keywords:
            if isinstance(kw, DefineCurveKeyword):
                cid = self._resolve_id(kw.header.get("lcid"))
                if cid is not None:
                    out.setdefault(cid, kw)
            elif isinstance(kw, DefineCurveSmoothKeyword):
                cid = self._resolve_id(kw.values.get("lcid"))
                if cid is not None:
                    out.setdefault(cid, kw)
            elif isinstance(kw, _FunctionTextKeyword):
                cid = self._resolve_id(kw.header.get(type(kw).ID_FIELD))
                if cid is not None:
                    out.setdefault(cid, kw)
            elif isinstance(kw, TableKeyword):
                tid = self._resolve_id(kw.tbid)
                if tid is not None:
                    out.setdefault(tid, kw)
                # Only the plain *DEFINE_TABLE owns curves; every other form
                # names them, and they are indexed as the curves they still are.
                for curve in getattr(kw, "curves", ()):
                    cid = self._resolve_id(curve.header.get("lcid"))
                    if cid is not None:
                        out.setdefault(cid, kw)
        return out

    def _resolve_id(self, value) -> int | None:
        """Resolve an id field (an int, or a ``&name`` reference) to ``abs(int)``.

        Returns None for non-numeric / unresolvable values. The absolute value is
        used because LS-DYNA writes a load-curve id as a negative number in the
        fields that may hold either a value or a curve id. An *integral* real is
        accepted too (a curve/table id is sometimes modelled as a float field, so
        it arrives as e.g. ``300.0``); a non-integral real is not an id.
        """
        try:
            resolved = self._parameters.resolve_ref(value)
        except Exception:        # noqa: BLE001 -- unknown/cyclic parameter: skip
            return None
        if isinstance(resolved, bool):
            return None
        if isinstance(resolved, (int, np.integer)):
            return int(abs(resolved))
        if isinstance(resolved, (float, np.floating)):
            magnitude = abs(float(resolved))
            if magnitude == int(magnitude):       # integral real -> an id
                return int(magnitude)
        return None

    def referenced_curves(self, keyword) -> list:
        """The ``*DEFINE_CURVE`` / ``*DEFINE_TABLE`` keywords ``keyword`` references.

        Every integer-valued field of ``keyword`` is resolved -- following
        ``&name`` parameter references and taking the absolute value -- and
        matched against the curve/table id index. Both the parsed card fields
        (``values``, excluding the own/foreign id fields in
        :data:`_NON_CURVE_ID_FIELDS`) and the verbatim trailing cards
        (``extra``) are scanned, so a curve/table id on a card the keyword does
        not model in named fields (e.g. ``LC/TBID`` on card 2 of
        ``*MAT_SIMPLIFIED_RUBBER``) is still found. For a
        ``*DEFINE_CURVE_FUNCTION`` or a ``*DEFINE_FUNCTION`` the references parsed
        out of its verbatim function text (``LCxxx`` / ``TCxxx`` / ``FUNCxxx``) are
        scanned too, and so are the row ids of a ``*DEFINE_TABLE_2D`` / ``_3D``:
        both answer ``curve_refs``, which is how an id that is not in a card
        field gets followed. The matching keywords are returned de-duplicated,
        in order.
        """
        index = self.curves
        if not index:
            return []
        candidate_ids: list[int] = []
        # Ids the keyword holds somewhere other than a card field, which it
        # answers for itself: a *DEFINE_CURVE_FUNCTION's are in its verbatim
        # function text (LCxxx / TCxxx / FUNCxxx), a *DEFINE_TABLE_2D / _3D's in
        # a row column. Both are invisible to the field scan below.
        candidate_ids.extend(
            cid for ref in getattr(keyword, "curve_refs", None) or []
            if (cid := self._resolve_id(ref)) is not None)
        values = getattr(keyword, "values", None)
        if isinstance(values, dict):
            candidate_ids.extend(
                cid for field, value in values.items()
                if field not in _NON_CURVE_ID_FIELDS
                and (cid := self._resolve_id(value)) is not None)
        extra = getattr(keyword, "extra", None)
        if isinstance(extra, Cards):       # typed trailing cards (e.g. materials)
            candidate_ids.extend(
                cid for token in extra.tokens()
                if (cid := self._resolve_id(token)) is not None)
        elif extra:                        # still-verbatim string cards
            candidate_ids.extend(self._ids_in_cards(extra))

        out: list = []
        seen: set[int] = set()
        for cid in candidate_ids:
            target = index.get(cid)
            if target is not None and id(target) not in seen:
                seen.add(id(target))
                out.append(target)
        return out

    def _ids_in_cards(self, lines) -> list[int]:
        """Resolve every integer-looking field of verbatim ``lines`` to abs(int)."""
        if not lines:
            return []
        field = Field("ref", int, 10)
        width = formats.eff_width(10)
        out: list[int] = []
        for line in lines:
            if not line.strip() or line.lstrip().startswith("$"):
                continue
            tokens = (formats.split_free(line) if formats.is_free_format(line)
                      else [line[i:i + width] for i in range(0, len(line), width)])
            for token in tokens:
                if not token.strip():
                    continue
                try:
                    value = field.parse(token)     # int or ParameterRef; floats raise
                except ValueError:
                    continue
                cid = self._resolve_id(value)
                if cid is not None:
                    out.append(cid)
        return out

    def curves_of_material(self, mid: int) -> list:
        """The curves / tables material ``mid`` references (``[]`` if unknown).

        Its own, then those of the ``*MAT_ADD_*`` cards extending it -- an
        erosion card's regularisation curve belongs to the material as much as
        its stress-strain curve does.
        """
        out: list = []
        seen: set[int] = set()
        for card in (self.materials.get(mid), *self.material_extensions.get(mid, ())):
            if card is None:
                continue
            for curve in self.referenced_curves(card):
                if id(curve) not in seen:
                    seen.add(id(curve))
                    out.append(curve)
        return out

    def curves_of_part(self, pid: int) -> list:
        """The curves / tables part ``pid`` depends on, through its properties.

        A part references a material (and a section / eos), each of which may
        reference a ``*DEFINE_CURVE`` / ``*DEFINE_TABLE`` (by a literal id or via
        a ``&name`` parameter). This resolves that chain and returns the distinct
        curve/table keywords, in property then field order.
        """
        if pid not in self.parts:
            return []
        out: list = []
        seen: set[int] = set()
        part = self.parts[pid]
        mids = part.material_ids or ((part["mid"],) if part["mid"] is not None else ())
        for prop in (*(self.materials.get(m) for m in mids),
                     *(ext for m in mids for ext in self.material_extensions.get(m, ())),
                     self.section_of_part(pid)):
            if prop is None:
                continue
            for curve in self.referenced_curves(prop):
                if id(curve) not in seen:
                    seen.add(id(curve))
                    out.append(curve)
        return out

    # -- queries ----------------------------------------------------------
    def has_node(self, nid: int) -> bool:
        return nid in self._node_loc

    def node_coordinates(self, nid: int) -> np.ndarray:
        """Return the ``(3,)`` coordinates of node ``nid``.

        For *many* nodes at once use :meth:`node_coordinates_of` -- one vectorised
        lookup rather than a Python loop over this (~12x faster on 100k nodes).
        """
        kw, row = self._node_loc[nid]
        cols = kw.table.columns
        return np.array([cols["x"][row], cols["y"][row], cols["z"][row]])

    def node_coordinates_of(self, node_ids, *, missing: str = "raise"):
        """The ``(M, 3)`` coordinates of ``node_ids``, in the order given.

        The bulk form of :meth:`node_coordinates`; see
        :meth:`.Geometry.coordinates_of`, which it delegates to.
        """
        return self._deck.geometry.coordinates_of(node_ids, missing=missing)

    def element_nodes(self, eid: int, kind: str | None = None) -> list[int]:
        """The (nonzero) node ids of element ``eid``.

        ``kind`` names the element family (``"shell"``, ``"solid"``, ...) and makes
        the lookup exact when an id is shared across families; without it the id is
        resolved best-effort (see :meth:`_find_element`). Raises ``KeyError`` if no
        such element exists.
        """
        loc = self._find_element(eid, kind)
        if loc is None:
            raise KeyError((kind, int(eid)) if kind is not None else int(eid))
        kw, row = loc
        columns = kw.table.columns          # one dict, not a call per node field
        nodes = [int(columns[name][row]) for name in kw.NODE_FIELDS]
        return [n for n in nodes if n != 0]

    def elements_nodes(self, eids, kind: str) -> list[list[int]]:
        """The (nonzero) node ids of each element ``eids`` of family ``kind``.

        :meth:`element_nodes` for a whole set at once: one sorted lookup for the
        lot and one gather per element block, where a loop over
        :meth:`element_nodes` pays a lookup and a column read per element.
        Raises ``KeyError`` naming the first id the family does not have.
        """
        eids = np.asarray(eids, dtype=np.int64).reshape(-1)
        blocks, block, row = self._element_loc.locate(kind, eids)
        missing = np.flatnonzero(block < 0)
        if len(missing):
            raise KeyError((kind, int(eids[missing[0]])))
        out: list[list[int]] = [[] for _ in range(len(eids))]
        for b in sorted_unique(block).tolist():
            at = np.flatnonzero(block == b)
            conn = blocks[b].rows_connectivity(row[at]).tolist()
            for i, nodes in zip(at.tolist(), conn, strict=True):
                out[i] = [n for n in nodes if n != 0]
        return out

    def element_node_table(self) -> ElementNodeTable:
        """Every element's nodes as one flat table (:class:`ElementNodeTable`).

        For a question asked of every element at once -- which ones a set of
        nodes holds partly, wholly -- that would otherwise be a loop over the
        element blocks, a body model's two thousand of them, each one a
        connectivity built and scanned. Built once and kept while the mesh is
        the same (:attr:`mesh_version`): moving nodes does not change it, so a
        tool that moves them asks it again for nothing.

        May be built ahead on a thread (a third of a second to most of a second
        on a body model): a call meanwhile waits for it.
        """
        with self._table_lock:
            cached = self._table_slot[0]
            if cached is not None and cached[0] == self._mesh_version:
                return cached[1]
            return self._build_element_node_table()

    def element_node_table_current(self) -> bool:
        """Whether :meth:`element_node_table` would answer without building."""
        cached = self._table_slot[0]
        return cached is not None and cached[0] == self._mesh_version

    def _build_element_node_table(self) -> ElementNodeTable:
        # The version the build starts from is the one it is kept under: an
        # edit while it runs leaves it stale, and the next call builds again.
        version = self._mesh_version
        nodes: list[np.ndarray] = []
        owners: list[np.ndarray] = []
        kinds: list[str] = []
        kind_of: list[np.ndarray] = []
        ids: list[np.ndarray] = []
        start = 0
        for kw in self._deck.keywords:
            if not isinstance(kw, _ElementKeyword) or not len(kw.table):
                continue
            conn = np.asarray(kw.connectivity)
            rows, columns = np.nonzero(conn)
            nodes.append(conn[rows, columns])
            owners.append(rows + start)
            if kw.kind not in kinds:
                kinds.append(kw.kind)
            kind_of.append(np.full(len(conn), kinds.index(kw.kind), dtype=np.int16))
            ids.append(np.asarray(kw.ids, dtype=np.int64))
            start += len(conn)

        def joined(parts, dtype):
            return np.concatenate(parts).astype(dtype, copy=False) if parts \
                else np.empty(0, dtype)

        owner = joined(owners, np.int32)
        entries = joined(nodes, np.int64)
        known = np.sort(np.concatenate(
            [kw.ids for kw in self._deck.keywords if isinstance(kw, NodeKeyword)]
            or [np.empty(0, np.int64)]).astype(np.int64, copy=False))
        if len(known):
            pos = np.minimum(np.searchsorted(known, entries), len(known) - 1)
            points = np.where(known[pos] == entries, pos, len(known)).astype(np.int32)
        else:
            points = np.zeros(len(entries), dtype=np.int32)
        table = ElementNodeTable(
            points=points, owner=owner, node_ids=known, kinds=tuple(kinds),
            kind_of=joined(kind_of, np.int16), ids=joined(ids, np.int64),
            counts=np.bincount(owner, minlength=start).astype(np.int32))
        self._table_slot[0] = (version, table)
        return table

    def part_mesh(self, pids) -> tuple[list[int], list[int], dict[str, int]]:
        """The mesh of parts ``pids``: ``(element_ids, node_ids, {keyword: count})``.

        Reads the per-part row index (:attr:`_part_rows`, shared with
        :meth:`~ModelGraph._part_node_ids` and built once for the whole deck) --
        so a call touches only the rows of the wanted parts, not every element
        in the model, and repeated calls with a *different* ``pids`` each time
        (a caller that grows a selection with :meth:`adjacent_parts`) do not
        each rescan it.
        """
        wanted = sorted({int(p) for p in pids})
        element_ids: list[int] = []
        node_ids: set[int] = set()
        by_type: dict[str, int] = {}
        index = self._part_rows
        for pid in wanted:
            for kw, rows in index.get(pid, ()):
                element_ids.extend(kw.ids[rows].tolist())
                by_type[kw.name] = by_type.get(kw.name, 0) + len(rows)
                conn = kw.rows_connectivity(rows)
                node_ids.update(conn[conn != 0].tolist())
        return element_ids, sorted(node_ids), by_type

    def part_node_pairs(self, pids) -> tuple[np.ndarray, np.ndarray]:
        """``(node id, part id)`` for every node an element of ``pids`` uses.

        The grouped form of :meth:`part_mesh`'s node list: it says *which* part
        each node came from, and it says it for all the parts at once. A caller
        that wants a node set per part -- which assembly of a dummy tree carries
        which node, say -- would otherwise call :meth:`part_mesh` once per part and
        walk the whole element table each time.

        Filters the whole-deck ``(node, part)`` pair index
        (:attr:`_all_part_node_pairs`, built once and shared with
        :meth:`adjacent_parts`) down to the wanted parts, so this no longer
        walks the element keywords itself: the pairs come back unsorted and
        with repeats (a node is paired with every part whose elements use it),
        exactly as before.

        That repeats-property is what it costs: the result is as long as the
        selected elements' connectivity, not as long as their node set -- a
        million hexahedra give eight million pairs, so two arrays of 64 MB.
        Deduplicating would mean sorting, which is the caller's job to do once
        over all the parts rather than this method's to do per part.
        """
        wanted = sorted_unique(np.asarray(sorted({int(p) for p in pids}), dtype=np.int64))
        if not len(wanted):
            return _NO_IDS, _NO_IDS
        all_nodes, all_parts = self._all_part_node_pairs
        mask = np.isin(all_parts, wanted)
        return all_nodes[mask], all_parts[mask]

    def parts_of_nodes(self, node_ids) -> list[int]:
        """The ids of the parts whose elements use any of ``node_ids``, sorted.

        Reads the whole-deck ``(node, part)`` pair index (built once, shared with
        :meth:`part_node_pairs`), so it is one membership test over the
        connectivity and not a pass over the parts. A node on an interface
        belongs to every part that touches it.
        """
        from .geometry import membership, sorted_unique

        wanted = sorted_unique(node_ids)
        all_nodes, all_parts = self._all_part_node_pairs
        if not len(wanted) or not len(all_nodes):
            return []
        return sorted_unique(all_parts[membership(wanted)(all_nodes)]).tolist()

    def adjacent_parts(self, pids) -> list[int]:
        """Parts (other than ``pids``) that share at least one node with parts ``pids``.

        The directly-meshed neighbours of ``pids``: any part whose elements use a node
        also used by an element of ``pids``. Reads the same whole-deck
        ``(node, part)`` pair index :meth:`part_node_pairs` filters
        (:attr:`_all_part_node_pairs`, built once for the deck and cached) in
        the other direction -- which parts touch a given node -- rather than
        walking the element keywords again: growing a selection ring by ring
        (chaining this a few times) used to rescan every element per ring.
        """
        seed_arr = np.array(sorted({int(p) for p in pids}), dtype=np.int64)
        if not len(seed_arr):
            return []
        all_nodes, all_parts = self._all_part_node_pairs
        seed_mask = np.isin(all_parts, seed_arr)
        if not seed_mask.any():
            return []
        seed_nodes = sorted_unique(all_nodes[seed_mask])
        cand = np.isin(all_nodes, seed_nodes) & ~np.isin(all_parts, seed_arr)
        return sorted(int(p) for p in sorted_unique(all_parts[cand]))

    def section_of_part(self, pid: int):
        """The section referenced by part ``pid`` (or ``None``)."""
        return self.sections.get(self.parts[pid]["secid"])

    def material_of_part(self, pid: int):
        """The material referenced by part ``pid`` (or ``None``).

        A ``*PART_COMPOSITE`` has one only if all its layers share it; ask
        :meth:`materials_of_part` for every material a part uses.
        """
        mids = self.parts[pid].material_ids
        if not mids and self.parts[pid]["mid"] is not None:
            return self.materials.get(self.parts[pid]["mid"])    # a &parameter, say
        return self.materials.get(mids[0]) if len(mids) == 1 else None

    def materials_of_part(self, pid: int) -> list:
        """Every material part ``pid`` uses -- a composite part's layers' -- that is defined."""
        return [self.materials[m] for m in self.parts[pid].material_ids if m in self.materials]

    def hourglass_of_part(self, pid: int):
        """The hourglass formulation referenced by part ``pid`` (or ``None``)."""
        hgid = self.parts[pid]["hgid"]
        return self.hourglasses.get(hgid) if hgid else None

    # -- validation -------------------------------------------------------
    def dangling_references(self) -> list[DanglingRef]:
        """Return references to ids that have no definition in the deck.

        What :meth:`validate` reports as ``dangling``; the references it could
        not decide are in its ``unverified``.
        """
        return self._checked_references()[0]

    def _checked_references(self) -> tuple[list[DanglingRef], list[UnverifiedRef]]:
        """``(dangling, unverified)`` over every reference the deck holds."""
        issues: list[DanglingRef] = []

        for pid, part in self.parts.items():
            if part["secid"] is not None and part["secid"] not in self.sections:
                issues.append(DanglingRef("part", pid, "section", part["secid"]))
            hgid = part["hgid"]
            if hgid and hgid not in self.hourglasses:
                issues.append(DanglingRef("part", pid, "hourglass", hgid))
            # a composite part names a material per layer, and no section
            mids = (part.material_ids or (None,)) if isinstance(part, PartCompositeKeyword) \
                else (part["mid"],)
            for mid in mids:
                if self.materials and mid not in self.materials:
                    issues.append(DanglingRef("part", pid, "material", mid))

        # Elements -> nodes: a single masked pass over the connectivity locates every
        # (element, undefined node) at once. (Scanning the connectivity per missing id
        # was O(missing_nodes x elements) and blew up on decks with many bad ids.)
        # Sorted once and searched per block: ``np.isin`` against the unsorted
        # node ids re-hashed all of them for every element block, which on a
        # THUMS deck (2,349 blocks, a million and a half nodes) took eight
        # minutes of a validate() whose every other check takes two seconds.
        # And one node column at a time rather than over ``kw.connectivity``,
        # which copies the whole block into a fresh (N, k) matrix: on THUMS's
        # 1.7-million-solid block that copy and its same-sized search arrays were
        # most of a 330 MB peak, for a check that needs one column in hand.
        node_ids = np.sort(np.fromiter(self._node_loc.keys(), dtype=np.int64)) \
            if self._node_loc else np.empty(0, dtype=np.int64)
        last = len(node_ids) - 1
        for kw in self._deck.keywords:
            if not isinstance(kw, _ElementKeyword) or not len(kw.table):
                continue
            found: list[np.ndarray] = []
            for name in kw.NODE_FIELDS:
                column = np.asarray(kw.table.column(name), dtype=np.int64)
                if last >= 0:
                    pos = np.searchsorted(node_ids, column)
                    np.minimum(pos, last, out=pos)
                    bad = node_ids[pos] != column
                    del pos
                    bad &= column != 0
                else:
                    bad = column != 0
                rows = np.flatnonzero(bad)
                if rows.size:
                    found.append(np.stack([rows, column[rows]], axis=1))
            if not found:
                continue
            # one ref per (element row, node id): unique() drops a repeat of the
            # same missing node across a degenerate element's collapsed slots.
            eids = kw.ids
            pairs = np.unique(np.concatenate(found), axis=0)
            for r, nid in pairs.tolist():
                issues.append(DanglingRef("element", int(eids[r]), "node", int(nid)))

        # Node sets -> nodes; part sets -> parts.
        for sid, sset in self.node_sets.items():
            for nid in sset.ids.tolist():
                if nid not in self._node_loc:
                    issues.append(DanglingRef("set_node", sid, "node", nid))
        for sid, pset in self.part_sets.items():
            for pid in pset.ids.tolist():
                if pid not in self.parts:
                    issues.append(DanglingRef("set_part", sid, "part", pid))

        # The ids a keyword holds outside its card fields, which it answers for
        # itself through ``curve_refs``: a ``*DEFINE_CURVE_FUNCTION``'s are
        # ``LC601`` / ``TC7`` / ``FUNC3`` written into an expression, a
        # ``*DEFINE_TABLE_2D`` / ``_3D``'s are a column of its rows. Nothing else
        # in this pass would see either, and naming an id the deck never defines
        # runs into an LS-DYNA error rather than anything this could call a
        # value. All of them are checked against the one :attr:`curves` index,
        # which is what they share: LS-DYNA's own rule is that functions, tables
        # and load curves may not have common ids, so ``*DEFINE_FUNCTION`` and
        # every table form being indexed there is what keeps a ``FUNCxxx`` -- or
        # a sub-table id -- from reading as dangling when it is not.
        curve_index = self.curves
        for kw in self._deck.keywords:
            refs = getattr(kw, "curve_refs", None)
            if not refs:
                continue
            # The *written* name, less the title option: a ``*DEFINE_TABLE_4D``
            # shares its class with ``_3D`` and should not be reported as one.
            category = kw.name.upper().removesuffix("_TITLE").lstrip("*").lower()
            own = getattr(kw, "header", {}).get(type(kw).ID_FIELD)
            referrer = self._resolve_id(own)
            for ref in refs:
                # An unresolvable ``&name`` is not a missing curve, it is an
                # unknown id -- the parameter sweep's business, not this one's.
                cid = self._resolve_id(ref)
                if cid is not None and cid not in curve_index:
                    issues.append(DanglingRef(
                        category, own if referrer is None else referrer, "curve", cid))

        # Everything else, off the id registry: every reference a keyword
        # declares -- a contact's surfaces, a joint's nodes, a weld's parts, a
        # material's curves (the sign and option that make a column one are the
        # registry's to say), a *MAT_ADD_* card's material -- checked against
        # every id the deck defines of that kind.
        unverified = self._registry_references(issues)
        return issues, unverified

    def _registry_references(self, issues: list[DanglingRef]) -> list[UnverifiedRef]:
        """Check every declared reference; append the dangling, return the unverified.

        Skips what the passes above already check their own way (a part's
        section / material / hourglass, an element's nodes, a node or part set's
        resolved members, the ids a keyword answers for through ``curve_refs``),
        so nothing is reported twice. A ``&parameter`` is resolved; one that
        cannot be is not a missing id and is left to the parameter sweep, as
        above.
        """
        from . import ids as registry

        defined = self._defined_ids()
        verbatim = self._verbatim_kinds()
        unverified: list[UnverifiedRef] = []
        ordinal: Counter = Counter()
        for kw in self._deck.keywords:
            category = _category(kw)
            ordinal[category] += 1
            refs = registry.refs_for(kw)
            if not refs:
                continue
            own = None
            for ref in refs:
                if (ref.role != registry.REFERENCES
                        or isinstance(ref, (registry.UnknownRef, registry.RangeRef))
                        or self._checked_elsewhere(kw, ref)):
                    continue
                kind = ref.kind
                # As for a part's material above: a deck with no materials at
                # all is a geometry file, not a model missing every one of them.
                if kind == registry.MATERIAL and not self.materials:
                    continue
                # Likewise a mesh with no *PART at all: an include of elements
                # whose parts live in the file that includes it.
                if (kind == registry.PART and isinstance(kw, _ElementKeyword)
                        and not self.parts):
                    continue
                values, rows = self._reference_ids(kw, ref)
                if values is None or not len(values):
                    continue
                known = defined.get(kind, _NO_IDS)
                pos = np.clip(np.searchsorted(known, values), 0, max(len(known) - 1, 0))
                missing = (known[pos] != values) if len(known) else np.ones(len(values), bool)
                if not missing.any():
                    continue
                if own is None:
                    own = self._referrer(kw, refs, ordinal[category])
                row_ids = None if rows is None else rows[missing]
                for index, value in enumerate(values[missing].tolist()):
                    referrer = own if row_ids is None else int(row_ids[index])
                    because = verbatim.get(kind)
                    if because:
                        unverified.append(UnverifiedRef(category, referrer, kind,
                                                        value, because))
                    else:
                        issues.append(DanglingRef(category, referrer, kind, value))
        return unverified

    def _defined_ids(self) -> dict[str, np.ndarray]:
        """``kind -> sorted unique ids`` the parsed deck defines."""
        from . import ids as registry

        found: dict[str, list] = defaultdict(list)
        for kw in self._deck.keywords:
            for ref in registry.refs_for(kw) or ():
                if ref.role != registry.DEFINES or isinstance(ref, registry.UnknownRef):
                    continue
                values, _rows = self._reference_ids(kw, ref)
                if values is not None and len(values):
                    found[ref.kind].append(values)
        # The indices this graph already keeps are the authority where they
        # exist: curves include the ones a *DEFINE_TABLE owns and the
        # *DEFINE_FUNCTIONs that share their ids, and nodes are every *NODE.
        found[registry.CURVE].append(np.fromiter(
            (cid for cid in self.curves if isinstance(cid, (int, np.integer))),
            dtype=np.int64))
        found[registry.NODE].append(np.fromiter(self._node_loc.keys(), dtype=np.int64))
        return {kind: sorted_unique(np.abs(np.concatenate(arrays)).astype(np.int64))
                for kind, arrays in found.items()}

    def _verbatim_kinds(self) -> dict[str, tuple[str, ...]]:
        """``kind -> names of verbatim blocks`` that may define ids of that kind."""
        from .ids import DEFINING_KEYWORDS

        names = sorted({kw.name.upper() for kw in self._deck.model_unsupported})
        out: dict[str, tuple[str, ...]] = {}
        for kind, prefixes in DEFINING_KEYWORDS.items():
            matched = tuple(name for name in names if name.startswith(prefixes))
            if matched:
                out[kind] = matched
        return out

    def _reference_ids(self, kw, ref) -> tuple[np.ndarray | None, np.ndarray | None]:
        """``(ids, owning row ids or None)`` one reference holds, zeros dropped.

        Positive -- a sign is how a field is spelled, not part of the id -- and
        through ``&parameter`` references where the value is one.
        """
        from . import ids as registry

        if isinstance(ref, registry.NumberRef):
            value = ref.id_in(kw, self._parameters.resolve_ref)
            return (None, None) if value is None else (np.array([value]), None)
        if ref.scalar:
            value = ref.read_one(kw)
            if value is None:
                value = self._resolve_id(_raw_value(kw, ref))
            if not value:
                return None, None
            return np.array([abs(int(value))], dtype=np.int64), None
        values = ref.read(kw)
        if values is None:
            return None, None
        values = np.abs(np.asarray(values, dtype=np.int64).ravel())
        rows = self._owning_rows(kw, ref, len(values))
        keep = values != 0
        return values[keep], (None if rows is None else rows[keep])

    @staticmethod
    def _owning_rows(kw, ref, count: int) -> np.ndarray | None:
        """The ids of the rows a table column belongs to, when the table has one."""
        from . import ids as registry

        if not isinstance(ref, registry.ColumnRef):
            return None
        for other in registry.refs_for(kw) or ():
            if (isinstance(other, registry.ColumnRef) and other.role == registry.DEFINES
                    and other.table == ref.table):
                rows = other.read(kw)
                if rows is not None and len(rows) == count:
                    return np.asarray(rows, dtype=np.int64)
        return None

    def _referrer(self, kw, refs, ordinal: int):
        """The keyword's own id, else its title, else its place among its name."""
        from . import ids as registry

        for ref in refs:
            if ref.role == registry.DEFINES and ref.scalar:
                value = ref.read_one(kw)
                if value is None:
                    value = self._resolve_id(_raw_value(kw, ref))
                if value:
                    return value
        title = getattr(kw, "title", None)
        return title if title else f"#{ordinal}"

    @staticmethod
    def _checked_elsewhere(kw, ref) -> bool:
        """Whether one of the dedicated passes already checks this reference."""
        from . import ids as registry

        if isinstance(kw, PartKeyword):
            return ref.name in ("secid", "mid", "hgid")
        if isinstance(kw, _ElementKeyword):
            # The connectivity pass checks the node columns -- not a node an
            # option card names (a shell's scalar nodes, a beam's warpage nodes).
            return (ref.kind == registry.NODE and getattr(ref, "table", None) == "table"
                    and getattr(ref, "name", None) in kw.NODE_FIELDS)
        if isinstance(kw, _NODE_SET_CLASSES):
            return ref.kind == registry.NODE          # resolved members
        if isinstance(kw, _PART_SET_CLASSES):
            return ref.kind == registry.PART
        return ref.kind == registry.CURVE and bool(getattr(kw, "curve_refs", None))

    def duplicate_ids(self) -> list[DuplicateId]:
        """Return ids defined more than once within a category.

        Elements are counted per *family*, under the categories ``element_shell``,
        ``element_solid`` and so on. An element's identity in LS-DYNA is
        ``(family, id)`` -- a shell and a solid may both be element 5 -- so pooling
        every family into one id space reported a duplicate for each id a deck
        happened to reuse across families, which is most decks that number each
        family from 1. :func:`~HBMToolbox.DynaParser.compare.compare` already
        matches elements on ``(family, id)``; this now agrees with it.
        """
        issues: list[DuplicateId] = []

        def collect(category: str, arrays: list[np.ndarray]) -> None:
            if not arrays:
                return
            ids = np.concatenate(arrays)
            values, counts = np.unique(ids, return_counts=True)
            for value, count in zip(values[counts > 1], counts[counts > 1],
                                    strict=True):
                issues.append(DuplicateId(category, int(value), int(count)))

        collect("node", [kw.ids for kw in self._deck.keywords if isinstance(kw, NodeKeyword)])
        by_family: dict[str, list[np.ndarray]] = {}
        for kw in self._deck.keywords:
            if isinstance(kw, _ElementKeyword) and len(kw.table):
                by_family.setdefault(kw.kind, []).append(kw.ids)
        for family, arrays in sorted(by_family.items()):
            collect(f"element_{family}", arrays)
        for category in ("part", "section", "material", "hourglass"):
            # Deliberately not self.parts / self.sections / ...: those mappings are
            # keyed by id and so have already dropped the duplicates this is looking
            # for. An id field may be a &name parameter reference, so resolve it to
            # its numeric value (skipping the unresolvable ones) rather than
            # int()-ing the raw token.
            ids = []
            for kw in self._deck.keywords:
                raw = self._entity_id(kw, category)
                if raw is None:
                    continue
                resolved = self._resolve_id(raw)
                if resolved is not None:
                    ids.append(resolved)
            collect(category, [np.array(ids, dtype=np.int64)] if ids else [])
        return issues

    @staticmethod
    def _entity_id(kw, category: str):
        names = {
            "part": (PartKeyword, "pid"),
            "section": (_SECTION_CLASSES, "secid"),
            "hourglass": (HourglassKeyword, "hgid"),
        }
        if category == "material":
            # an extension shares the MID of what it extends: not a second definition
            return (getattr(kw, "mid", None)
                    if kw.name.upper().startswith("*MAT_") and not _extends_material(kw)
                    else None)
        cls, key = names[category]
        return kw[key] if isinstance(kw, cls) else None

    def validate(self) -> ValidationReport:
        """Return a :class:`ValidationReport` of dangling references + duplicate ids.

        The coverage half comes off the deck rather than out of the graph. An
        index over the keywords could not find either of them: one describes
        keywords that never arrived, the other the include markers, which live
        in the include tree rather than in ``deck.keywords``.
        """
        from ..keywords.include import unit_transformed_markers

        dangling, unverified = self._checked_references()
        return ValidationReport(dangling, self.duplicate_ids(),
                                list(self._deck.unresolved_includes),
                                unit_transformed_markers(self._deck), unverified)
