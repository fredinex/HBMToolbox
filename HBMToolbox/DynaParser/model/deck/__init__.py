"""The Deck: an ordered collection of keyword objects plus model-level API.

The deck retains every keyword in insertion order. Insertion order is used only
as a tie-break within a keyword type; the *write* order across keyword types is
the canonical export order (planning.txt section 6), applied by the writer.

The class is put together from topic mixins, one module each; a method lives
in the one its topic names::

    _control.py   title, *CONTROL_ cards, *PARAMETER
    _lookup.py    parts, sections, materials, curves, constraints, elements
    _sets.py      *SET_ keywords: by id or name, evaluated, added
    _build.py     adding parts, sections, ..., groups; removing parts; PRIMER
    _mesh.py      nodes and elements: add, edit, transform
    _ids.py       new ids within an include's label range
    _files.py     include files, writing, merging, comparing

What stays here is the deck itself: the keyword list and its indexes, the
graph, add / remove / replace.
"""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Iterator
from contextlib import contextmanager

from ...core.keyword import Keyword
from ..includes import SearchPath
from ._build import BuildMixin
from ._common import _LIVE_DECKS, Element, owning_decks, set_kind, set_title
from ._control import ControlMixin
from ._files import FilesMixin, _file_into
from ._ids import IdsMixin
from ._lookup import LookupMixin
from ._mesh import MeshMixin
from ._sets import SetsMixin

__all__ = ["Deck", "Element", "owning_decks", "set_kind", "set_title"]

# Documented (and pickled) as this module's, where they were defined before the
# split -- not as the private _common's.
for _name in ("Element", "owning_decks", "set_kind", "set_title"):
    globals()[_name].__module__ = __name__
del _name


class Deck(ControlMixin, LookupMixin, SetsMixin, BuildMixin, MeshMixin, IdsMixin,
           FilesMixin):
    """A parsed LS-DYNA model.

    Attributes
    ----------
    keywords : list of Keyword
        All *supported* keyword objects, in insertion order. Only these are
        exported.
    unsupported : list of Keyword
        Keywords kept verbatim rather than parsed: those with no registered
        class, and those a partial read left out. Written back unchanged on
        export (``keep_unsupported=False`` leaves them out) -- but nothing in
        them is known to the deck, so a transform, a renumbering or a query
        does not see them. The reader warns about the first kind. Blocks that
        stood after their file's ``*END`` are in it too, flagged ``after_end``
        (see :attr:`after_end_blocks`): LS-DYNA does not read them either, so
        no report of unsupported keywords counts them.
    preamble : list of str
        Raw lines appearing before the first keyword (preserved verbatim).
    include_paths : SearchPath
        The directories an ``*INCLUDE`` is searched for in when it is not beside
        its parent -- what the deck's ``*INCLUDE_PATH`` keywords declared, plus
        anything the caller passed to :func:`HBMToolbox.DynaParser.read`. Empty
        for a deck that declared none.
    """


    def __init__(self) -> None:
        self._keywords: list[Keyword] = []
        self.unsupported: list[Keyword] = []
        self.preamble: list[str] = []
        #: The include-file tree (set by the reader).
        self.includes = None
        #: Directories to search for an ``*INCLUDE`` that is not beside its
        #: parent, filled in by the reader from ``*INCLUDE_PATH`` (and from the
        #: caller's ``include_paths=``). Kept on the deck rather than thrown away
        #: after the read: it is how the model was assembled, and a writer or a
        #: second read of the same tree needs the same answer.
        self.include_paths = SearchPath()
        #: Every ``*INCLUDE`` whose file could not be found, as
        #: :class:`~HBMToolbox.DynaParser.model.includes.UnresolvedInclude`
        #: records (filled in by the reader). What is *not* here is as much of
        #: the point as what is: an include left out by request and one that
        #: closes a cycle are decisions, not gaps, and neither is recorded.
        #: Read through :meth:`validate` rather than directly when the question
        #: is whether the deck can be trusted.
        self.unresolved_includes: list = []
        #: LONG-format flag from ``*KEYWORD LONG=`` ("Y"/"S"/"K"), or None.
        self.long = None
        #: Whether ``*KEYWORD I10=Y`` is set (8-wide fields read as 10).
        self.i10 = False
        #: ``{type(kw): [kw, ...]}`` index over ``keywords``, maintained by
        #: :meth:`add`, so the exact-type block lookups (element-block append,
        #: parameter/element getters) are O(1) instead of an O(N) scan.
        self._by_type: dict[type, list[Keyword]] = {}
        #: ``{id(kw): kw}`` membership index over ``keywords`` + ``unsupported``,
        #: so :meth:`contains` is O(1) instead of an O(N) ``in`` scan. Holds a
        #: strong reference to every member, so an id can never be reused by a
        #: different live keyword while it is indexed.
        self._present: dict[int, Keyword] = {}
        #: The deck's :class:`ModelGraph`, built on first use of :attr:`graph` and
        #: then reused: its id indices are kept valid by the edit methods below
        #: (see :meth:`invalidate_graph`), so they survive between queries instead
        #: of being rebuilt per call.
        self._graph = None
        #: Every live graph over this deck -- the one above plus any a caller built
        #: itself -- so an edit can invalidate all of them. Weak, so a graph the
        #: caller has dropped is not kept alive by the deck.
        self._graphs: weakref.WeakSet = weakref.WeakSet()
        #: Whether a graph was ever built over this deck. Never cleared: it only
        #: guards the notification, and a deck that has answered one question is
        #: assumed to be asked more.
        self._graphed = False
        _LIVE_DECKS.add(self)

    def __deepcopy__(self, memo):
        """A copy of the whole deck that is a deck of its own.

        Snapshots of a model (:class:`~HBMToolbox.Tools.MemoryWorkspace`, undo)
        are whole-deck copies, and the default one was not a deck: the
        membership indexes (``_present`` here, each include file's) are keyed
        by ``id()``, so the copy's named the *original's* keywords; and a
        keyword's ``source_include`` is shared rather than copied
        (``Keyword.__deepcopy__``), so the copy's keywords belonged to the
        original's files. Here the include tree is copied first -- its files
        are then in ``memo``, and every keyword copied after maps its
        ``source_include`` to the copy -- and the id-keyed indexes and the
        graphs are built anew for the copy.
        """
        import copy as _copy

        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        state = self.__dict__
        derived = {"_present", "_by_type", "_graph", "_graphs", "_graphed"}
        for name in ("includes", *(k for k in state if k != "includes")):
            if name in state and name not in derived:
                new.__dict__[name] = _copy.deepcopy(state[name], memo)
        new._graph = None
        new._graphs = weakref.WeakSet()
        new._graphed = False
        new._reindex()
        if new.includes is not None:
            for included in new.includes:
                included.invalidate()
        _LIVE_DECKS.add(new)
        return new

    @property
    def keywords(self) -> list[Keyword]:
        """All *supported* keyword objects, in insertion order."""
        return self._keywords

    @keywords.setter
    def keywords(self, value) -> None:
        # Wholesale replacement (the usual way keywords are dropped, e.g. when a
        # script splits a deck) rebuilds the indexes -- they are derived from this
        # list, so leaving them alone would leave removed keywords indexed.
        #
        # A keyword that leaves is also unlinked from its include file, as
        # :meth:`remove` does: the structured writer renders the files' lists, and
        # a dropped card left there would come back on the next export.
        new = list(value)
        kept = {id(kw) for kw in new}
        dropped = [kw for kw in self._keywords if id(kw) not in kept]
        self._keywords = new
        self._reindex()
        for keyword in dropped:
            source = getattr(keyword, "source_include", None)
            if source is not None:
                source.discard(keyword)
                keyword.source_include = None

    def _reindex(self) -> None:
        """Rebuild the ``_by_type`` / ``_present`` indexes from the keyword lists."""
        self._by_type = {}
        for keyword in self._keywords:
            self._by_type.setdefault(type(keyword), []).append(keyword)
        self._present = {id(kw): kw for kw in self._keywords}
        self._present.update((id(kw), kw) for kw in self.unsupported)
        self._graphs_changed()

    def _register_graph(self, graph) -> None:
        """Record a :class:`ModelGraph` built over this deck, so edits reach it."""
        self._graphs.add(graph)
        self._graphed = True

    def _graphs_changed(self, scope: str = "all") -> None:
        """Tell every live graph that an edit of kind ``scope`` happened.

        The scopes are :meth:`ModelGraph.invalidate`'s; the narrow ones matter
        because a model-building pass (mirroring, meshing) adds nodes and elements
        between graph queries, and a blanket drop would rebuild the part / material
        / section indices on every batch.

        The flag is checked first because every edit calls this and most decks are
        built before anything asks a question of them: iterating an empty
        :class:`weakref.WeakSet` is not free, and reading a deck is one ``add``
        per keyword.
        """
        if not self._graphed:
            return
        for graph in self._graphs:
            graph.invalidate(scope)

    def _keyword_changed(self, keyword: Keyword) -> None:
        """Tell every live graph that ``keyword`` joined or left the deck."""
        if not self._graphed:
            return
        for graph in self._graphs:
            graph.keyword_changed(keyword)

    def _rows_appended(self, keyword: Keyword, start: int) -> None:
        """Tell every live graph that ``keyword`` grew rows from ``start`` on.

        The narrowest edit there is, and the one a model-building pass makes most:
        see :meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.rows_appended`.
        Every append comes through here, so it is also where a block's per-element
        option cards (a shell's ``_OFFSET``, ``_DOF``...) are padded to the new
        rows -- a blank card, which leaves the element as its part defines it.
        """
        sync = getattr(keyword, "sync_option_rows", None)
        if sync is not None:
            sync()
        if not self._graphed:
            return
        for graph in self._graphs:
            graph.rows_appended(keyword, start)

    def invalidate_graph(self) -> None:
        """Discard the cached graph indices; they are rebuilt on the next query.

        The deck does this itself for every edit made through its own API. Call it
        after editing a keyword's table *directly* -- rewriting ``kw.table``,
        changing an id in place, appending rows to a block by hand -- because the
        deck cannot see those, and :attr:`graph` would go on answering from indices
        that no longer describe the deck.

        It also releases them: the node index holds an entry per node, so this is
        how a script hands that memory back after the pass that needed it.
        """
        self._graphs_changed()

    def contains(self, keyword: Keyword) -> bool:
        """Whether ``keyword`` is in this deck (as supported or unsupported).

        Identity, not equality, and O(1): a ``keyword in deck.keywords`` scan is
        O(N), which turns a loop that adds N keywords into quadratic work.
        """
        return id(keyword) in self._present

    def add(self, keyword: Keyword) -> None:
        """Append a supported keyword to the deck."""
        self._keywords.append(keyword)
        self._by_type.setdefault(type(keyword), []).append(keyword)
        self._present[id(keyword)] = keyword
        self._rows_appended(keyword, 0)       # a whole block is rows from row 0

    def remove(self, keyword: Keyword) -> None:
        """Remove ``keyword`` from the deck and unlink it from its include file.

        A no-op for a keyword that is not here. Prefer this over mutating
        :attr:`keywords` directly, which leaves the lookup indexes stale.

        Still O(N) -- a plain list has no faster way to drop one element and
        keep the rest in order -- but only ever *one* such scan (of whichever
        list actually holds it), not the four the ``any()`` pre-check plus
        ``list.remove()`` over both ``_keywords`` and ``unsupported`` used to
        cost even to remove nothing. ``_present`` (O(1)) answers "is it here at
        all" up front, so the common no-op case -- a keyword already removed,
        or one that was never added -- touches neither list.
        """
        if id(keyword) not in self._present:
            return
        for group in (self._keywords, self.unsupported):
            try:
                group.remove(keyword)
                break
            except ValueError:
                continue
        siblings = self._by_type.get(type(keyword))
        if siblings is not None:
            with contextlib.suppress(ValueError):
                siblings.remove(keyword)
        del self._present[id(keyword)]
        self._keyword_changed(keyword)
        source = getattr(keyword, "source_include", None)
        if source is not None:
            source.discard(keyword)
            keyword.source_include = None

    def replace(self, old: Keyword, new: Keyword) -> None:
        """Swap ``old`` for ``new`` in place, keeping its position and include file.

        Patches ``_by_type`` / ``_present`` for the one keyword that changed
        rather than calling :meth:`_reindex` -- which rebuilt both indexes from
        every keyword in the deck for a swap that touches one of them. The
        graphs are told narrowly too (:meth:`_keyword_changed`, the same hook
        :meth:`remove` uses), so a deck whose graph is already built does not
        rebuild indices that ``old``'s and ``new``'s types never fed.
        """
        self._keywords[self._keywords.index(old)] = new
        old_type, new_type = type(old), type(new)
        if old_type is new_type:
            siblings = self._by_type.get(old_type)
            if siblings is not None:
                with contextlib.suppress(ValueError):
                    siblings[siblings.index(old)] = new
        else:
            siblings = self._by_type.get(old_type)
            if siblings is not None:
                with contextlib.suppress(ValueError):
                    siblings.remove(old)
            self._by_type.setdefault(new_type, []).append(new)
        del self._present[id(old)]
        self._present[id(new)] = new
        self._reframe(old, new)
        self._keyword_changed(old)
        self._keyword_changed(new)
        source = getattr(old, "source_include", None)
        if source is not None and source.contains(old):
            source.swap(old, new)    # its slot, its index entry and its read-order place
            _file_into(new, source)  # also puts a *NODE block into the file's frame
            old.source_include = None

    def _reframe(self, old: Keyword, new: Keyword) -> None:
        """Put ``new`` where ``old`` stood in any ``*HASH`` / ``*VENDOR_BEGIN`` block.

        A block lists what it frames by identity; left alone, a replaced member
        would be written outside it -- for a vendor block, outside its license.
        """
        from ...core.framing import FramingKeyword

        for cls, heads in self._by_type.items():
            if not issubclass(cls, FramingKeyword):
                continue
            for head in heads:
                head.members = [new if kw is old else kw for kw in head.members]
                if head.end is old:
                    head.end = new

    def add_unsupported(self, keyword: Keyword) -> None:
        """Record a keyword kept verbatim (written back unchanged on export)."""
        self.unsupported.append(keyword)
        self._present[id(keyword)] = keyword

    @property
    def encrypted(self) -> list[Keyword]:
        """The PGP-encrypted keyword sections in the deck, in insertion order.

        Each is an
        :class:`~HBMToolbox.DynaParser.core.generic.EncryptedBlock` -- opaque
        ciphertext (typically a material and its curves) that cannot be parsed but
        is preserved verbatim and written back out. An empty list means the deck
        has no encrypted content.
        """
        from ...core.generic import EncryptedBlock

        return [kw for kw in self.keywords if isinstance(kw, EncryptedBlock)]

    @property
    def hash_blocks(self) -> list[Keyword]:
        """The ``*HASH`` blocks in the deck, in reading order.

        Each is a
        :class:`~HBMToolbox.DynaParser.keywords.hash_block.HashKeyword`, which
        knows the keywords it frames (``members``) and the ``*HASH_END`` that
        closed it. Asking for them by name would not do: ``filter("*HASH")``
        matches ``*HASH_END`` too, and an end whose beginning is elsewhere would
        come back as a block.
        """
        from ...keywords.hash_block import HashKeyword

        return [kw for kw in self.keywords if isinstance(kw, HashKeyword)]

    @property
    def vendor_blocks(self) -> list[Keyword]:
        """The ``*VENDOR_BEGIN`` blocks in the deck, in reading order.

        Each is a
        :class:`~HBMToolbox.DynaParser.keywords.vendor.VendorBeginKeyword`, which
        knows its vendor name and string, the keywords it frames (``members``,
        those read through an ``*INCLUDE`` inside it included) and the
        ``*VENDOR_END`` that closed it.
        """
        from ...keywords.vendor import VendorBeginKeyword

        return [kw for kw in self.keywords if isinstance(kw, VendorBeginKeyword)]

    @property
    def model_unsupported(self) -> list[Keyword]:
        """:attr:`unsupported` without the blocks read after an ``*END``.

        What LS-DYNA never reads is not part of the model, so a report of what
        the deck holds that this reader does not understand leaves it out.
        """
        return [kw for kw in self.unsupported if not kw.after_end]

    @property
    def after_end_blocks(self) -> list[Keyword]:
        """The verbatim blocks that stood after their file's ``*END`` (with
        ``read(after_end="keep")``), in the order read. LS-DYNA does not read
        them; they are written back after the ``*END``."""
        return [kw for kw in self.unsupported if kw.after_end]

    @property
    def unsupported_names(self) -> list[str]:
        """Sorted unique names of unsupported keywords encountered (not
        counting the blocks after an ``*END``, see :attr:`after_end_blocks`)."""
        return sorted({kw.name for kw in self.model_unsupported})

    @property
    def parameters(self):
        """A :class:`~HBMToolbox.DynaParser.params.table.ParameterTable` of all parameters.

        Aggregates every ``*PARAMETER`` / ``*PARAMETER_EXPRESSION`` keyword in
        the deck. Rebuilt on each access so it reflects the current keywords --
        including an entry edited in place, which no cache would notice.

        Built from the type index rather than by walking every keyword: a
        :meth:`resolve` per part over a deck of 10,000 parts took 330 ms per
        thousand calls that way, and takes 5 ms this way. The index keeps each
        keyword type's list in insertion order but not the two lists' order
        against each other, which decides which of two definitions of one
        name wins -- the later one in the deck. So a deck that defines a name
        twice is read the old way, in deck order.
        """
        from ...keywords.parameter import _ParameterBase
        from ...params.table import ParameterTable

        entries = [entry for cls, keywords in self._by_type.items()
                   if issubclass(cls, _ParameterBase)
                   for keyword in keywords for entry in keyword.entries]
        if len({entry.name for entry in entries}) != len(entries):
            entries = [entry for keyword in self.keywords
                       if isinstance(keyword, _ParameterBase)
                       for entry in keyword.entries]
        table = ParameterTable()
        for entry in entries:
            table.add(entry)
        return table

    def resolve(self, value: object) -> object:
        """Resolve a parameter reference against the deck's parameters.

        Non-reference values pass through unchanged.
        """
        return self.parameters.resolve_ref(value)

    def layout_parameters(self):
        """A context in which a ``&parameter`` in a field that decides a card
        layout (NIP, ICOMP, FORM, FLAG ...) is read as its value -- what the
        reader, the writer and the unit conversion run under, so the cards a
        parametrized count asks for are read and written. Resolved against
        the parameters the deck holds at the time (while reading: those read
        so far, the order LS-DYNA reads them in)."""
        from ...core.field import layout_parameters

        return layout_parameters(lambda ref: self.parameters.resolve_ref(ref))

    @property
    def graph(self):
        """The :class:`~HBMToolbox.DynaParser.model.graph.ModelGraph` over this deck.

        One graph per deck, built on first access and kept: its id indices
        (nodes, elements, parts, materials, sets, ...) are built lazily on first
        use and reused by every later query, so ``part()`` / ``material()`` /
        ``evaluate_set()`` / ``get_part_nodes()`` / ``set_node_coordinate()`` cost
        one O(N) index build in total rather than one each.

        The indices stay correct across edits: every deck method that could move
        an id (:meth:`add`, :meth:`remove`, :meth:`replace`, :meth:`add_nodes`,
        the ``add_element_*`` family, :meth:`set_parameter`, ...) drops what it
        invalidated, and only that -- adding nodes mid-pass costs the node index,
        not the part or material ones. Editing a keyword's table *directly*, past
        the deck's API, is the one case the deck cannot see: say so with
        :meth:`invalidate_graph`.

        Editing values that move no id (:meth:`set_node_coordinate`, a
        :class:`~HBMToolbox.DynaParser.model.geometry.Geometry` transform) keeps
        the indices, by design -- coordinates are read from the keyword tables,
        which the index only points into.
        """
        graph = self._graph
        if graph is None:
            from ..graph import ModelGraph

            graph = self._graph = ModelGraph(self)
        return graph

    @contextmanager
    def frozen_graph(self):
        """Yield the deck's :attr:`graph` for a block of queries::

            with deck.frozen_graph() as g:
                for pid in part_ids:
                    prt = deck.part(pid)     # O(1) after the first index build

        Kept for the callers written when :attr:`graph` returned a fresh graph on
        every access and this was the only way to reuse one. It no longer buys
        anything -- the deck caches its graph -- and, unlike the version that
        pinned a graph regardless of what happened to the deck, editing inside the
        block is now safe: the indices an edit invalidates are dropped and rebuilt
        on the next query.
        """
        yield self.graph

    def validate(self):
        """Return a validation report over this deck.

        The report answers two separate questions -- whether the model
        contradicts itself (``ok``: dangling references, duplicate ids) and
        whether it is all there (``complete``: every ``*INCLUDE`` was found).
        A deck assembled from files that could not all be located is routinely
        the first and not the second; see
        :class:`~HBMToolbox.DynaParser.model.graph.ValidationReport`. Its
        ``outside_label_range`` lists the ids a file defines outside its label
        range (``$PR_MIN_LABEL`` ...), which neither question counts.
        """
        from ..labels import ids_outside_ranges

        report = self.graph.validate()
        report.outside_label_range = ids_outside_ranges(self)
        return report

    def __iter__(self) -> Iterator[Keyword]:
        return iter(self.keywords)

    def __len__(self) -> int:
        return len(self.keywords)

    def filter(self, name: str) -> list[Keyword]:
        """Return all keywords whose name matches ``name`` (case-insensitive).

        Matching is by prefix, so ``filter("*CONTROL")`` returns every control
        keyword.
        """
        name = name.upper()
        return [kw for kw in self.keywords if kw.name.upper().startswith(name)]
