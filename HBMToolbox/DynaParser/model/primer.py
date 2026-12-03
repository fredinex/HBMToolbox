"""A structured view over a deck's PRIMER "tree file" (dummy positioning).

PRIMER writes dummy/HBM positioning data after the ``*END`` terminator, framed by
``*DUMMY_START`` ... ``*DUMMY_END`` (see
:mod:`HBMToolbox.DynaParser.keywords.primer`). :class:`PrimerTreeFile` groups
those keywords -- as they were read, in order -- into one :class:`PrimerDummy`
per ``*DUMMY_START`` frame, and exposes each dummy's H-point, units, assemblies
and positioning points.

Obtain it from a deck with :meth:`~HBMToolbox.DynaParser.model.deck.Deck.get_primer_treefile`
(and :meth:`~HBMToolbox.DynaParser.model.deck.Deck.have_primer_treefile`). The
underlying keyword objects are shared with the deck, so the tree still writes back
through the normal exporter (after ``*END``).

The view also **edits**: :meth:`PrimerTreeFile.add_dummy` /
:meth:`PrimerTreeFile.remove_dummy`, :meth:`PrimerDummy.add_assembly` /
:meth:`PrimerDummy.remove_assembly`, :meth:`PrimerDummy.set_h_point` /
:meth:`PrimerDummy.set_units`, and :meth:`Assembly.add_child` /
:meth:`Assembly.set_child` / :meth:`Assembly.remove_child`. Between them they are
enough to build a tree for a model that has none, which is what a tree editor
needs and what no caller should have to assemble out of keyword objects by hand.

Three rules they keep, so nobody else has to remember them:

* an assembly label is unique **within its dummy**, and a dummy label within the
  model (Primer23UsersManual, 20.2.1 "Rules for Tree Files");
* a new card is inserted **inside** its ``*DUMMY_START`` ... ``*DUMMY_END`` frame
  and attached to the master include, so it exports after ``*END`` in frame order;
* removing an assembly removes the child rows that name it, so no hinge is left
  pointing at a body that is gone -- and *reports* the ``*POINT_LOCATION`` /
  ``*POINT_NODE`` cards attached to it rather than deleting them, because a
  positioning point is the user's.

A deck with no tree at all has no view to reach these from, so the way in is
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.add_primer_dummy`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..keywords.primer import (
    AssemblyChild,
    AssemblyKeyword,
    AxesKeyword,
    DummyEndKeyword,
    DummyStartKeyword,
    DynaPositionKeyword,
    HPointKeyword,
    PointLocationKeyword,
    PointNodeKeyword,
    PositionKeyword,
    UnitsKeyword,
    _PrimerKeyword,
)

#: "Leave this field alone" for :meth:`Assembly.set_child` -- ``None`` cannot mean
#: it, because clearing a field to blank is a thing a caller legitimately wants.
_KEEP = object()


class Child:
    """A child row of an :class:`Assembly` (a live view over one child record).

    Attribute writes go straight to the underlying ``*ASSEMBLY`` card, so remapping
    ``_node1`` / ``_node2`` on a child updates the deck.
    """

    def __init__(self, data: AssemblyChild) -> None:
        self._data = data

    @property
    def _child(self):
        return self._data.child

    @_child.setter
    def _child(self, value):
        self._data.child = value

    @property
    def _jstf(self):
        return self._data.jstf

    @_jstf.setter
    def _jstf(self, value):
        self._data.jstf = value

    @property
    def _node1(self):
        return self._data.node_a

    @_node1.setter
    def _node1(self, value):
        self._data.node_a = value

    @property
    def _node2(self):
        return self._data.node_b

    @_node2.setter
    def _node2(self, value):
        self._data.node_b = value

    @property
    def _dofs(self):
        return self._data.dofs

    @_dofs.setter
    def _dofs(self, value):
        self._data.dofs = value

    @property
    def _soft(self):
        """The six positioning stop angles, or ``None`` when the row carries none."""
        return self._data.soft

    @_soft.setter
    def _soft(self, value):
        self._data.soft = tuple(float(v) for v in value) if value is not None else None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Child(child={self._child!r}, node1={self._node1!r}, node2={self._node2!r})"


class Assembly:
    """A positionable assembly of a dummy tree (a live view over ``*ASSEMBLY``).

    The underscore attributes read and write the wrapped
    :class:`~HBMToolbox.DynaParser.keywords.primer.AssemblyKeyword` directly:
    ``_label`` / ``_title``; the id-reference sets ``_parts`` (``*PART`` ids),
    ``_set_parts`` (``*SET_PART`` ids) and ``_set_nodes`` (``*SET_NODE`` ids);
    ``_children`` (a list of :class:`Child`); and the LS-DYNA positioning fields
    ``_dynapos`` (flag), ``_dpnodes`` (the whole id list) and ``_dpnode1`` /
    ``_dpnode2`` / ``_dpnode3`` (which read ``None`` past the end of a short list).
    The ids are ``*NODE`` labels -- or, when bit 8 of the flag is set, one
    ``*SET_NODE`` label (``AssemblyKeyword.dyna_pos_is_node_set``);
    these accessors only move the numbers and assume neither.
    Assigning a new set/list replaces the members; the ``_parts`` / ``_children``
    getters return fresh containers, so mutating what they return does *not* reach
    the deck -- assign back, or use :meth:`add_child` / :meth:`append_child`.
    """

    def __init__(self, keyword: AssemblyKeyword) -> None:
        self._kw = keyword

    def getID(self) -> int | None:
        """The assembly's label."""
        return self._kw.label

    @property
    def _label(self):
        return self._kw.label

    @_label.setter
    def _label(self, value):
        self._kw.label = value

    @property
    def _title(self):
        return self._kw.title

    @_title.setter
    def _title(self, value):
        self._kw.title = value

    @property
    def _parts(self) -> set:
        return set(self._kw.parts)

    @_parts.setter
    def _parts(self, value):
        self._kw.parts = [int(v) for v in value]

    @property
    def _set_parts(self) -> set:
        return set(self._kw.set_parts)

    @_set_parts.setter
    def _set_parts(self, value):
        self._kw.set_parts = [int(v) for v in value]

    @property
    def _set_nodes(self) -> set:
        return set(self._kw.set_nodes)

    @_set_nodes.setter
    def _set_nodes(self, value):
        self._kw.set_nodes = [int(v) for v in value]

    @property
    def _children(self) -> list:
        return [Child(c) for c in self._kw.children]

    def add_child(self, child, jstf=None, node1=None, node2=None, dofs=None) -> Child:
        """Append a child assembly link and return its :class:`Child` view."""
        record = AssemblyChild(child=child, jstf=jstf, node_a=node1,
                               node_b=node2, dofs=dofs)
        self._kw.children.append(record)
        return Child(record)

    def set_child(self, child, *, jstf=_KEEP, node1=_KEEP, node2=_KEEP,
                  dofs=_KEEP, soft=_KEEP) -> Child:
        """Change one hinge's fields, addressed by the child's label.

        Only the fields given are touched, so ``set_child(9, dofs=13)`` re-codes
        that hinge and leaves its pivot alone. ``None`` is a value like any other
        (it clears a field); "leave it as it is" is saying nothing at all.

        Raises
        ------
        KeyError
            If this assembly has no child with that label.
        """
        record = self._find_child(child)
        if record is None:
            raise KeyError(f"assembly {self._label} has no child {int(child)}")
        for name, value in (("jstf", jstf), ("node_a", node1), ("node_b", node2),
                            ("dofs", dofs)):
            if value is not _KEEP:
                setattr(record, name, value)
        if soft is not _KEEP:
            record.soft = tuple(float(v) for v in soft) if soft is not None else None
        return Child(record)

    def remove_child(self, child) -> Child | None:
        """Unhook the child with that label; returns its :class:`Child`, or ``None``."""
        record = self._find_child(child)
        if record is None:
            return None
        self._kw.children.remove(record)
        return Child(record)

    def _find_child(self, child):
        """The raw child row with that label, or ``None``."""
        wanted = int(child)
        return next((c for c in self._kw.children
                     if c.child is not None and int(c.child) == wanted), None)

    def append_child(self, child: Child) -> Child:
        """Append an existing :class:`Child` (e.g. a copy of another assembly's).

        :attr:`_children` rebuilds its list on every read, so appending to it does
        not reach the deck -- use this to add a child that already exists.
        """
        self._kw.children.append(child._data)
        return child

    @property
    def _dynapos(self):
        return self._kw.dyna_pos

    @_dynapos.setter
    def _dynapos(self, value):
        self._kw.dyna_pos = int(value)

    @property
    def _dpnodes(self) -> list:
        """The LS-DYNA positioning ids, in card order: nodes, or one node set (flag bit 8)."""
        return list(self._kw.dyna_pos_nodes)

    @_dpnodes.setter
    def _dpnodes(self, value):
        self._kw.dyna_pos_nodes = [int(v) for v in value]

    def _dp(self, index):
        nodes = self._kw.dyna_pos_nodes
        return nodes[index] if index < len(nodes) else None

    def _set_dp(self, index, value):
        nodes = self._kw.dyna_pos_nodes
        while len(nodes) <= index:
            nodes.append(0)
        nodes[index] = int(value)

    @property
    def _dpnode1(self):
        return self._dp(0)

    @_dpnode1.setter
    def _dpnode1(self, value):
        self._set_dp(0, value)

    @property
    def _dpnode2(self):
        return self._dp(1)

    @_dpnode2.setter
    def _dpnode2(self, value):
        self._set_dp(1, value)

    @property
    def _dpnode3(self):
        return self._dp(2)

    @_dpnode3.setter
    def _dpnode3(self, value):
        self._set_dp(2, value)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Assembly(label={self._label!r}, title={self._title!r})"


class PrimerDummy:
    """One dummy tree: a ``*DUMMY_START`` frame and the keywords within it."""

    def __init__(self, keywords: list, tree=None) -> None:
        #: Every keyword in this dummy, in order (incl. ``*DUMMY_START`` / ``*DUMMY_END``).
        self.keywords = list(keywords)
        #: The :class:`PrimerTreeFile` this frame belongs to -- what the editing
        #: methods reach the deck through. ``None`` for a frame built by hand.
        self._tree = tree

    def _first(self, cls):
        return next((kw for kw in self.keywords if isinstance(kw, cls)), None)

    def _all(self, cls) -> list:
        return [kw for kw in self.keywords if isinstance(kw, cls)]

    @property
    def start(self):
        """The ``*DUMMY_START`` keyword, or ``None``."""
        return self._first(DummyStartKeyword)

    @property
    def label(self) -> int | None:
        """The dummy's label (from ``*DUMMY_START``)."""
        start = self.start
        return start.label if start is not None else None

    @property
    def title(self) -> str:
        """The dummy's title (from ``*DUMMY_START``)."""
        start = self.start
        return start.title if start is not None else ""

    @property
    def h_point(self):
        """The dummy's ``*H_POINT`` keyword, or ``None``."""
        return self._first(HPointKeyword)

    @property
    def units(self):
        """The dummy's ``*UNITS`` keyword, or ``None``."""
        return self._first(UnitsKeyword)

    @property
    def axes(self):
        """The dummy's ``*AXES`` keyword, or ``None``."""
        return self._first(AxesKeyword)

    @property
    def dyna_position(self):
        """The dummy's ``*DYNA_POSITION`` keyword, or ``None``."""
        return self._first(DynaPositionKeyword)

    @property
    def assemblies(self) -> list:
        """The dummy's ``*ASSEMBLY`` keywords, in order."""
        return self._all(AssemblyKeyword)

    @property
    def points(self) -> list:
        """The dummy's ``*POINT_LOCATION`` / ``*POINT_NODE`` keywords, in order."""
        return [kw for kw in self.keywords
                if isinstance(kw, (PointLocationKeyword, PointNodeKeyword))]

    @property
    def positions(self) -> list:
        """The dummy's ``*POSITION`` keywords, in order."""
        return self._all(PositionKeyword)

    def position(self, title: str):
        """The ``*POSITION`` with that title, or ``None``.

        Stored positions are referenced by name, not by number (the manual is
        explicit that this is what makes them portable between contexts), so this
        is the lookup that matches how PRIMER uses them. The comparison ignores
        surrounding whitespace.
        """
        wanted = str(title).strip()
        return next((p for p in self.positions if p.title.strip() == wanted), None)

    @property
    def reference_position(self):
        """The first stored ``*POSITION`` -- PRIMER's "reference" one, or ``None``.

        It records where the model currently stands and every other position is
        stored relative to it, so it is the one a writer must leave alone
        (Primer23UsersManual, 20.4.2).
        """
        return self.positions[0] if self.positions else None

    def assembly(self, label: int):
        """The ``*ASSEMBLY`` with ``label`` in this dummy, or ``None`` (also for
        no label at all)."""
        if label is None:
            return None
        return next((a for a in self.assemblies if a.label == int(label)), None)

    # -- editing ---------------------------------------------------------- #

    @property
    def include(self):
        """The include file this frame lives in, or ``None`` before it is placed.

        Everything added to the dummy follows it. A tree is framed by
        ``*DUMMY_START`` ... ``*DUMMY_END`` and is read as one thing, so splitting
        a frame across two files would produce two halves that are each nonsense.
        """
        start = self.start
        return getattr(start, "source_include", None) if start is not None else None

    def _require_tree(self):
        """The tree this frame belongs to, or a refusal that says what is missing."""
        if self._tree is None or self._tree._deck is None:
            raise ValueError(
                "this dummy is not attached to a deck, so nothing can be added to "
                "it; reach it through deck.get_primer_treefile()")
        return self._tree

    def add_assembly(self, label: int, title: str = ""):
        """Create an ``*ASSEMBLY`` in this frame and return its :class:`Assembly`.

        The card goes just before this dummy's ``*DUMMY_END``, so it stays inside
        the frame, and is registered on the deck and its master include -- which
        is what makes it export after ``*END`` with the rest of the tree.

        Raises
        ------
        ValueError
            If the dummy is not attached to a deck, or already has an assembly
            with that label (they are unique within a dummy, though two dummies
            may each have one).
        """
        tree = self._require_tree()
        if self.assembly(label) is not None:
            raise ValueError(
                f"dummy {self.label} already has an assembly {int(label)}; "
                "assembly labels are unique within a dummy")
        keyword = AssemblyKeyword("*ASSEMBLY", int(label), title or "")
        tree._insert(keyword, self)
        return Assembly(keyword)

    def adopt(self, keyword) -> None:
        """Take an existing tree card into this frame.

        What an *import* is made of: the cards come from another deck (or another
        file), and adopting them puts each one inside this frame, on this frame's
        include file, in every view of the deck. They are not copied -- the deck
        they came from is not expected to outlive the import.

        Raises
        ------
        ValueError
            If the dummy is not attached to a deck.
        """
        self._require_tree()._insert(keyword, self)

    def remove_assembly(self, label: int) -> list:
        """Delete an ``*ASSEMBLY`` and unhook it from the tree.

        Every child row naming it is removed as well, so no hinge is left pointing
        at a body that is gone.

        Returns the ``*POINT_LOCATION`` / ``*POINT_NODE`` cards that were attached
        to it -- they name an assembly too, and would now name nothing. They are
        *reported* rather than deleted: a positioning point is the user's, and
        losing one silently to a body they were re-organising is the worse
        outcome. Move them to another assembly, or delete them, having been told.

        Raises
        ------
        KeyError
            If this dummy has no assembly with that label.
        """
        tree = self._require_tree()
        keyword = self.assembly(label)
        if keyword is None:
            raise KeyError(f"dummy {self.label} has no assembly {int(label)}")

        wanted = int(label)
        for other in self.assemblies:
            if other is keyword:
                continue
            other.children = [c for c in other.children
                              if c.child is None or int(c.child) != wanted]
        tree._remove(keyword, self)
        return [p for p in self.points
                if p.assembly_id is not None and int(p.assembly_id) == wanted]

    def relabel_assembly(self, old: int, new: int) -> None:
        """Renumber an assembly, and take everything that names it along.

        A label is a name, and three other things use it: the child rows that
        hinge it to a parent, the ``*POINT_LOCATION`` / ``*POINT_NODE`` cards
        attached to it, and ``*H_POINT``'s root assembly. Renumbering the card
        alone leaves all three pointing at a body that no longer answers to that
        number -- which is why this is one call and not four.

        Raises
        ------
        KeyError
            If this dummy has no assembly with the old label.
        ValueError
            If the new label is already taken in this dummy.
        """
        old, new = int(old), int(new)
        keyword = self.assembly(old)
        if keyword is None:
            raise KeyError(f"dummy {self.label} has no assembly {old}")
        if old == new:
            return
        if self.assembly(new) is not None:
            raise ValueError(
                f"dummy {self.label} already has an assembly {new}; "
                "assembly labels are unique within a dummy")

        keyword.label = new
        for other in self.assemblies:
            for row in other.children:
                if row.child is not None and int(row.child) == old:
                    row.child = new
        for point in self.points:
            if point.assembly_id is not None and int(point.assembly_id) == old:
                point.assembly_id = new
        h_point = self.h_point
        if (h_point is not None and h_point.root_assembly is not None
                and int(h_point.root_assembly) == old):
            h_point.root_assembly = new

    def set_h_point(self, xyz, *, root=None, angles=None, cosines=None):
        """Set (or create) this dummy's ``*H_POINT``; returns the card.

        The H-point is the origin a child rotates about when its hinge names no
        node of its own, so a tree wants one even when nothing else about the
        dummy is filled in yet.
        """
        card = self.h_point
        if card is None:
            card = HPointKeyword("*H_POINT")
            self._require_tree()._insert(card, self, after=self.start)
        card.hx, card.hy, card.hz = (float(v) for v in xyz)
        if root is not None:
            card.root_assembly = int(root)
        if angles is not None:
            card.angles = tuple(float(a) for a in angles)
        if cosines is not None:
            card.cosines = [tuple(float(v) for v in row) for row in cosines]
        return card

    def set_units(self, mass: str, length: str, time: str):
        """Set (or create) this dummy's ``*UNITS`` card; returns it.

        The names are PRIMER's own (``te``, ``mm``, ``s`` ...): the card records
        what the *model* is in, and nothing here converts anything.
        """
        card = self.units
        if card is None:
            card = UnitsKeyword("*UNITS")
            self._require_tree()._insert(card, self, after=self.h_point or self.start)
        card.mass, card.length, card.time = str(mass), str(length), str(time)
        return card

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"PrimerDummy(label={self.label!r}, title={self.title!r}, "
                f"{len(self.assemblies)} assemblies)")


class PrimerTreeFile:
    """The PRIMER tree of a deck: one :class:`PrimerDummy` per ``*DUMMY_START``."""

    def __init__(self, keywords: list, deck=None) -> None:
        #: Every PRIMER tree keyword, in deck order.
        self.keywords = list(keywords)
        self.dummies: list[PrimerDummy] = self._group(self.keywords)
        self._deck = deck

    def _group(self, keywords: list) -> list:
        """Split the keyword stream into one :class:`PrimerDummy` per frame."""
        groups: list[list] = []
        current: list | None = None
        for kw in keywords:
            if isinstance(kw, DummyStartKeyword):
                current = [kw]
                groups.append(current)
            else:
                if current is None:                 # keyword before any *DUMMY_START
                    current = []
                    groups.append(current)
                current.append(kw)
        return [PrimerDummy(group, tree=self) for group in groups]

    def dummy(self, label: int):
        """The :class:`PrimerDummy` with ``label``, or ``None``."""
        return next((d for d in self.dummies if d.label == int(label)), None)

    # -- assembly access (across all dummies of the tree) ------------------ #

    def getAssemblies(self) -> dict:
        """All assemblies of the tree as a ``{label: Assembly}`` mapping.

        Aggregated across every dummy frame. Labels are unique within a dummy; if
        two dummies reuse a label the later one wins (rare -- a model usually has a
        single dummy).
        """
        return {a.label: Assembly(a)
                for dummy in self.dummies for a in dummy.assemblies}

    def getAssembly(self, label: int):
        """The :class:`Assembly` with ``label`` (searching all dummies), or ``None``."""
        for dummy in self.dummies:
            kw = dummy.assembly(label)
            if kw is not None:
                return Assembly(kw)
        return None

    def addAssembly(self, label: int, title: str = ""):
        """Create an ``*ASSEMBLY`` in the tree's **last** dummy frame.

        The one-dummy shorthand for :meth:`PrimerDummy.add_assembly`, which is
        where the work is done and which a caller with more than one dummy should
        use instead.
        """
        if not self.dummies:
            raise ValueError("tree file has no *DUMMY_START frame to add to")
        return self.dummies[-1].add_assembly(label, title)

    def add_dummy(self, label: int, title: str = "", *, include=None) -> PrimerDummy:
        """Frame a new dummy (``*DUMMY_START`` ... ``*DUMMY_END``); return it.

        The frame goes at the end of the tree, after any dummy already there, and
        starts empty -- :meth:`PrimerDummy.set_h_point`,
        :meth:`~PrimerDummy.set_units` and :meth:`~PrimerDummy.add_assembly` fill
        it. For a deck with no tree at all there is no view to call this on; use
        :meth:`~HBMToolbox.DynaParser.model.deck.Deck.add_primer_dummy`, which
        makes one.

        ``include`` is the file the frame goes in; the master by default, which is
        where PRIMER puts it. Everything added to the dummy afterwards follows the
        frame, so it cannot end up split across two files.

        An include file is a perfectly good place for one. Post-``*END`` keywords
        -- the tree cards, ``*GROUP`` -- may live in any file of a deck: they are
        read as what they are wherever they turn up, and the writer puts them at
        the *end* of the file they belong to, after its solver keywords, which is
        what their export rank already does for the deck as a whole.

        Raises
        ------
        ValueError
            If the tree is not attached to a deck, or the model already has a
            dummy with that label (they are unique within a model).
        """
        self._require_deck()
        if self.dummy(label) is not None:
            raise ValueError(
                f"the model already has a dummy {int(label)}; "
                "dummy labels are unique within a model")
        dummy = PrimerDummy([], tree=self)
        self.dummies.append(dummy)
        target = include if include is not None else self._master()
        self._insert(DummyStartKeyword("*DUMMY_START", int(label), title or ""),
                     dummy, include=target)
        self._insert(DummyEndKeyword("*DUMMY_END"), dummy, include=target)
        return dummy

    def remove_dummy(self, label: int) -> None:
        """Delete a whole dummy frame and everything in it.

        Raises
        ------
        KeyError
            If the model has no dummy with that label.
        """
        self._require_deck()
        dummy = self.dummy(label)
        if dummy is None:
            raise KeyError(f"the model has no dummy {int(label)}")
        for keyword in list(dummy.keywords):
            self._remove(keyword, dummy)
        self.dummies.remove(dummy)

    # -- keeping four views of one keyword list in step -------------------- #

    def _require_deck(self):
        """The deck behind this view, or a refusal that says what is missing."""
        if self._deck is None:
            raise ValueError("tree file is not attached to a deck; use "
                             "deck.get_primer_treefile()")
        return self._deck

    def _targets(self, dummy: PrimerDummy, include) -> list:
        """The four lists a tree keyword lives in, in the order they are updated.

        The deck's own keyword list is what the writer walks; the include file's is
        what a structured export (or a single-file save) writes; and this view and
        the frame are what the caller reads back. A card that reached only some of
        them is a card that exists in one of those answers and not the others.
        """
        return [self._deck.keywords,
                include.keywords if include is not None else None,
                self.keywords, dummy.keywords]

    def _master(self):
        """The master include file, or ``None`` for a deck without includes."""
        includes = getattr(self._deck, "includes", None)
        return includes.master if includes is not None else None

    def _insert(self, keyword, dummy: PrimerDummy, *, after=None, include=None) -> None:
        """Add ``keyword`` inside ``dummy``'s frame, in every view of the deck.

        Before the frame's ``*DUMMY_END`` by default -- which is what keeps a new
        card *inside* the frame rather than after it, where LS-DYNA's reader and
        PRIMER would both stop looking for it. ``after`` puts it directly behind a
        card instead, for the ones the manual writes at the head of a frame.

        The file is the frame's own (:attr:`PrimerDummy.include`) unless one is
        named: a frame that is half in one file and half in another is two halves
        of nothing.
        """
        if include is None:
            include = dummy.include if dummy.include is not None else self._master()
        from .deck._files import _file_into

        _file_into(keyword, include)
        if after is not None:
            anchor, offset = after, 1
        else:
            end = next((k for k in dummy.keywords if isinstance(k, DummyEndKeyword)),
                       None)
            if end is not None:
                anchor, offset = end, 0
            else:                                   # an unterminated frame: append
                anchor, offset = (dummy.keywords[-1] if dummy.keywords else None), 1
        for target in self._targets(dummy, include):
            if target is None:
                continue
            if anchor is not None and anchor in target:
                target.insert(target.index(anchor) + offset, keyword)
            else:
                target.append(keyword)

    def _remove(self, keyword, dummy: PrimerDummy) -> None:
        """Take ``keyword`` out of every view of the deck it is in."""
        include = getattr(keyword, "source_include", None) or dummy.include
        for target in self._targets(dummy, include):
            if target is not None and keyword in target:
                target.remove(keyword)

    def text(self) -> str:
        """Render just the tree keywords back to text (in order)."""
        lines: list[str] = []
        for kw in self.keywords:
            lines.extend(kw.write())
        return "\n".join(lines) + "\n" if lines else ""

    def __iter__(self):
        return iter(self.dummies)

    def __len__(self) -> int:
        return len(self.dummies)

    def __bool__(self) -> bool:
        return bool(self.keywords)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"PrimerTreeFile({len(self.dummies)} dummies)"


def primer_keywords(deck) -> list:
    """Every PRIMER tree keyword in ``deck``, in order."""
    return [kw for kw in deck.keywords if isinstance(kw, _PrimerKeyword)]


# ******************************************************************************
# Moving the tree with the model

@dataclass
class TreeMove:
    """What :func:`move_tree` did: how many cards it moved, and how to undo it."""

    cards: int = 0
    undo: Callable[[], None] = field(default=lambda: None, repr=False, compare=False)


def _similarity(linear: np.ndarray):
    """``(scale, Q)`` when ``linear = scale * Q`` with ``Q`` orthogonal, else ``None``.

    ``scale`` is ``abs(det)**(1/3)``; a reflection has ``det Q = -1``.
    """
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or det == 0.0:
        return None
    scale = abs(det) ** (1.0 / 3.0)
    q = linear / scale
    if not np.allclose(q @ q.T, np.eye(3), atol=1e-9):
        return None
    return scale, q


def _rows(values) -> list:
    return [tuple(float(x) for x in row) for row in values]


def move_tree(deck, linear, translation=(0.0, 0.0, 0.0)) -> TreeMove:
    """Move the PRIMER tree of ``deck`` by the affine ``x -> linear @ x + translation``.

    The tree carries geometry the mesh does not know about -- ``*H_POINT``, the
    ``*POINT_LOCATION`` coordinates and the centroid and axes of each stored
    ``*POSITION`` -- so a whole-model move that leaves it behind leaves the
    positioner working on a model that is no longer there. Every dummy of the
    deck is moved. Returns a :class:`TreeMove`; its ``undo()`` puts the cards
    back exactly.

    * **Points** (H-point, point location, position centroids) take the whole
      affine.
    * A **translation or a uniform scale** leaves every cosine matrix alone.
    * For a **rotation** (``linear`` a similarity, ``det > 0``) the cosine rows
      -- the dummy's or assembly's axes in model coordinates -- become
      ``rows @ Q.T``; for a **reflection** an ``*H_POINT`` does the same, and a
      ``*POSITION`` takes ``Q @ rows @ Q.T``, which keeps it a proper rotation.
      A ``*H_POINT`` only carries cosines when they are not a unit matrix, so
      one that comes out unit is dropped. Its angles are offsets applied when a
      dummy is *positioned*, and stay.
    * Every stored ``*POSITION`` is moved, the first "reference" one too, by the
      same transform. PRIMER retrieves a position by undoing the reference and
      applying the stored one -- ``R_stored^T R_ref (x - c_ref) + c_stored`` in
      rows -- so moving all of them keeps the retrieved posture right in the
      moved model, where moving only the reference would send a retrieved
      position back to where the model used to be.
    * A **non-similarity** (a non-uniform scale, a shear, a flattening) moves
      the points and leaves the cosines, with a warning: no rotation of the
      axes describes it.
    * A **verbatim** ``*POSITION`` (one the reader could not model) cannot be
      moved; it stays, with a warning.
    """
    linear = np.asarray(linear, dtype=float).reshape(3, 3)
    shift = np.asarray(translation, dtype=float).reshape(3)
    keywords = primer_keywords(deck)
    saved: list = []        # (object, attribute, old value)
    cards = 0

    def put(obj, attr, value) -> None:
        saved.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)

    def point(p) -> tuple:
        return tuple(float(x) for x in linear @ np.asarray(p, dtype=float) + shift)

    sim = _similarity(linear)
    q = sim[1] if sim else None
    spins = sim is not None and not np.allclose(q, np.eye(3), atol=1e-12)
    reflects = spins and np.linalg.det(q) < 0.0
    cosines_stay = False
    for kw in keywords:
        if isinstance(kw, HPointKeyword):
            hx, hy, hz = point((kw.hx, kw.hy, kw.hz))
            put(kw, "hx", hx)
            put(kw, "hy", hy)
            put(kw, "hz", hz)
            if spins:
                rows = np.eye(3) if kw.cosines is None else np.asarray(kw.cosines, float)
                rows = rows @ q.T
                put(kw, "cosines",
                    None if np.allclose(rows, np.eye(3), atol=1e-10) else _rows(rows))
            elif sim is None and kw.cosines is not None:
                cosines_stay = True
            cards += 1
        elif isinstance(kw, PointLocationKeyword):
            px, py, pz = point((kw.px, kw.py, kw.pz))
            put(kw, "px", px)
            put(kw, "py", py)
            put(kw, "pz", pz)
            cards += 1
        elif isinstance(kw, PositionKeyword):
            if kw.verbatim:
                warnings.warn(f"{kw.name} {kw.title!r} could not be modelled, so its "
                              "centroids and axes were not moved with the model",
                              stacklevel=2)
                continue
            moved = []
            for entry in kw.positions:
                rows = np.asarray(entry.cosines, dtype=float)
                if spins:
                    rows = q @ rows @ q.T if reflects else rows @ q.T
                moved.append(replace(entry, centroid=point(entry.centroid),
                                     cosines=_rows(rows) if spins
                                     else list(entry.cosines)))
            if sim is None and kw.positions:
                cosines_stay = True
            put(kw, "positions", moved)
            cards += 1
    if cosines_stay:
        warnings.warn("the transformation is not a rotation, reflection and uniform "
                      "scale (a non-uniform scale or a shear): the tree's points "
                      "moved but its direction cosines were left as they were",
                      stacklevel=2)

    def undo() -> None:
        for obj, attr, old in reversed(saved):
            setattr(obj, attr, old)

    return TreeMove(cards, undo)
