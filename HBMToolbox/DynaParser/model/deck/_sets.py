"""Deck methods: ``*SET_`` keywords: found by id or by name, evaluated, added.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations

import numpy as np

from ...core.keyword import Keyword
from ._common import _kind_key, set_kind, set_title


class SetsMixin:
    """``*SET_`` keywords: found by id or by name, evaluated, added."""

    def get_sets(self, kind: str) -> dict[int, Keyword]:
        """Sets of ``kind`` as a ``{sid: SetKeyword}`` mapping.

        ``kind`` names the entity, e.g. ``"NODE"``, ``"SHELL"``, ``"SOLID"``,
        ``"PART"`` or ``"SEGMENT"`` (the leading ``*SET_`` is optional). Every
        variant of that entity is returned -- the plain ``_LIST`` set as well as
        the ``_GENERATE`` / ``_ADD`` / ``_GENERAL`` forms -- keyed by set id.
        """
        key = _kind_key(kind)
        return {self._as_key(self._field_id(kw, "sid")): kw
                for kw in self.keywords if set_kind(kw.name) == key}

    def find_sets(self, title: str, kind: str | None = None) -> list[Keyword]:
        """Every set named ``title``, in deck order.

        The name is a set's ``_TITLE`` line (a ``*SET_PART_TREE`` branch's
        heading), compared without surrounding whitespace and ignoring case.
        ``kind`` -- ``"node"``, ``"part"``, ``"shell"``, ``"solid"``,
        ``"segment"``, ``"beam"``, ``"discrete"``, ``"tshell"``, ``"part_tree"``
        or any other ``*SET_<kind>`` -- keeps to sets of that kind; every form of
        it counts (``_LIST``, ``_GENERATE``, ``_ADD``, ``_GENERAL`` ...).

        Sets the reader keeps verbatim (``*SET_BEAM``, ``*SET_DISCRETE`` ... see
        :attr:`unsupported`) are found too, as the raw keyword: their name can
        be read, their members cannot. Titles need not be unique in LS-DYNA,
        hence a list; :meth:`get_set` wants exactly one.
        """
        target = str(title).strip().casefold()
        key = None if kind is None else _kind_key(kind)
        found = []
        for kw in (*self.keywords, *self.model_unsupported):
            found_kind = set_kind(kw.name)
            if found_kind is None or (key is not None and found_kind != key):
                continue
            name = set_title(kw)
            if name is not None and name.strip().casefold() == target:
                found.append(kw)
        return found

    def get_set(self, title: str, kind: str | None = None) -> Keyword | None:
        """The set named ``title`` (of ``kind``), or ``None`` if there is none.

        See :meth:`find_sets` for how names and kinds are matched. Raises
        ``ValueError`` when several sets have the name -- give ``kind`` when the
        same name is used for, say, a node set and a part set. ``.sid`` is the
        set's id, :meth:`evaluate_set` its members::

            ns = deck.get_node_set("head nodes")
            members = deck.evaluate_set(ns.sid, kind="node").ids
        """
        found = self.find_sets(title, kind)
        if len(found) > 1:
            listed = ", ".join(
                f"{kw.name} {self._field_id(kw, 'sid') or ''}".rstrip() for kw in found)
            raise ValueError(f"{len(found)} sets are named {title!r}: {listed}")
        return found[0] if found else None

    def get_node_set(self, title: str) -> Keyword | None:
        """The node set named ``title`` (:meth:`get_set` with ``kind="node"``)."""
        return self.get_set(title, "node")

    def get_part_set(self, title: str) -> Keyword | None:
        """The part set named ``title`` (:meth:`get_set`; not a part tree branch)."""
        return self.get_set(title, "part")

    def get_shell_set(self, title: str) -> Keyword | None:
        """The shell set named ``title`` (:meth:`get_set` with ``kind="shell"``)."""
        return self.get_set(title, "shell")

    def get_solid_set(self, title: str) -> Keyword | None:
        """The solid set named ``title`` (:meth:`get_set` with ``kind="solid"``)."""
        return self.get_set(title, "solid")

    def get_segment_set(self, title: str) -> Keyword | None:
        """The segment set named ``title`` (:meth:`get_set` with ``kind="segment"``)."""
        return self.get_set(title, "segment")

    def get_beam_set(self, title: str) -> Keyword | None:
        """The beam set named ``title`` (:meth:`get_set`; kept verbatim, see there)."""
        return self.get_set(title, "beam")

    def get_discrete_set(self, title: str) -> Keyword | None:
        """The discrete set named ``title`` (:meth:`get_set`; kept verbatim, see there)."""
        return self.get_set(title, "discrete")

    def get_tshell_set(self, title: str) -> Keyword | None:
        """The thick-shell set named ``title`` (:meth:`get_set`; kept verbatim, see there)."""
        return self.get_set(title, "tshell")

    def get_part_tree(self, title: str) -> Keyword | None:
        """The ``*SET_PART_TREE`` branch whose heading is ``title`` (:meth:`get_set`)."""
        return self.get_set(title, "part_tree")

    _SET_TABLES = {"node": "node_sets", "part": "part_sets",
                   "shell": "shell_sets", "solid": "solid_sets", "beam": "beam_sets"}

    def evaluate_set(self, sid, kind: str | None = None):
        """Resolve the set ``sid`` to explicit ids for membership tests.

        Returns an
        :class:`~HBMToolbox.DynaParser.model.graph.EvaluatedSet` -- with ``.ids``
        and ``has_node_id`` / ``has_element_id`` / ``has_part_id`` -- for the set
        with that id, or ``None`` if no such set exists. Every form is expanded:
        a ``*SET_NODE_GENERAL`` built from parts, element sets or other node sets
        (and its ``D``-prefixed removals), a ``_GENERATE`` id range, a ``_LIST``
        or an ``_ADD`` union.

        ``kind`` (``"node"`` / ``"part"`` / ``"shell"`` / ``"solid"``) restricts
        the search to that entity; the default scans them in that order and returns
        the first match. Example::

            ns = deck.evaluate_set(10, kind="node")
            if ns and ns.has_node_id(42): ...

        A general set may also select by geometry (``BOX``, ``VOL``), which no
        reading of the deck can expand. Those options come back in
        ``.unresolved`` and turn ``.complete`` False -- consult it before reading
        a False from ``has_node_id`` as "not in the set".
        """
        graph = self.graph
        if kind is not None:
            key = str(kind).lower()
            if key not in self._SET_TABLES:
                raise ValueError(
                    f"unknown set kind {kind!r}; expected one of "
                    f"{sorted(self._SET_TABLES)}")
            order = [key]
        else:
            order = list(self._SET_TABLES)

        from ..graph import EvaluatedSet

        for key in order:
            table = getattr(graph, self._SET_TABLES[key])
            for cand in (sid, self._as_key(sid)):
                if cand in table:
                    entry = table[cand]
                    return EvaluatedSet(entry.sid, entry.name, entry.ids,
                                        getattr(entry, "unresolved", ()))
        return None

    def add_set_shell_general(self, sid: int, title: str | None = None) -> Keyword:
        """Add a ``*SET_SHELL_GENERAL`` with id ``sid``; return the set object.

        Passing ``title`` emits the ``_TITLE`` variant. The set is created empty;
        populate it via the returned object's ``add_item`` (chainable), e.g.
        ``s.add_item("PART", [3, 5]).add_item("ALL")``.
        """
        from ...keywords.set import SetShellGeneralKeyword

        name = "*SET_SHELL_GENERAL_TITLE" if title is not None else "*SET_SHELL_GENERAL"
        keyword = SetShellGeneralKeyword(name, {"sid": int(sid)}, title=title)
        self.add(keyword)
        return keyword

    def add_set_solid_general(self, sid: int, title: str | None = None) -> Keyword:
        """Add a ``*SET_SOLID_GENERAL`` with id ``sid``; return the set object.

        Passing ``title`` emits the ``_TITLE`` variant. The set is created empty;
        populate it via the returned object's ``add_item`` (chainable), e.g.
        ``s.add_item("PART", [3, 5]).add_item("ELEM", [7])`` -- ``DPART`` / ``DELEM``
        options remove members.
        """
        from ...keywords.set import SetSolidGeneralKeyword

        name = "*SET_SOLID_GENERAL_TITLE" if title is not None else "*SET_SOLID_GENERAL"
        keyword = SetSolidGeneralKeyword(name, {"sid": int(sid)}, title=title)
        self.add(keyword)
        return keyword

    def add_set_node_general(self, sid: int, title: str | None = None) -> Keyword:
        """Add a ``*SET_NODE_GENERAL`` with id ``sid``; return the set object.

        Passing ``title`` emits the ``_TITLE`` variant. The set is created empty;
        populate it via the returned object's ``add_item`` (chainable), e.g.
        ``s.add_item("PART", [3, 5]).add_item("NODE", [7])`` -- ``DPART`` / ``DNODE``
        options remove members. Resolve it to explicit node ids with
        :meth:`evaluate_set`.
        """
        from ...keywords.set import SetNodeGeneralKeyword

        name = "*SET_NODE_GENERAL_TITLE" if title is not None else "*SET_NODE_GENERAL"
        keyword = SetNodeGeneralKeyword(name, {"sid": int(sid)}, title=title)
        self.add(keyword)
        return keyword

    def _add_list_set(self, keyword_cls, sid: int, title: str | None, ids) -> Keyword:
        """Create a ``_LIST`` set of ``keyword_cls`` with ``ids``; add and return it.

        Passing ``title`` emits the ``_TITLE`` variant. The returned object's
        ``ids`` array is mutable, so more members can be appended afterwards.
        """
        name = keyword_cls.keyword + ("_TITLE" if title is not None else "")
        if ids is None:
            arr = np.empty(0, dtype=np.int64)
        elif isinstance(ids, np.ndarray):
            # Already an id array (a caller mapping one set onto another): take it
            # wholesale. The per-item int() below would be an O(N) Python loop, and
            # `ids or []` cannot even be evaluated on a multi-element array.
            arr = ids.astype(np.int64, copy=True).ravel()
        else:
            arr = np.array([int(i) for i in (ids or [])], dtype=np.int64)
        keyword = keyword_cls(name, {"sid": int(sid)}, arr, title=title)
        self.add(keyword)
        return keyword

    def add_set_node(self, sid: int, title: str | None = None, node_ids=None) -> Keyword:
        """Add a ``*SET_NODE_LIST`` node set with ``node_ids``; return it.

        Passing ``title`` emits the ``_TITLE`` variant. ``node_ids`` defaults to an
        empty set; append more via the returned object's ``ids``.
        """
        from ...keywords.set import SetNodeKeyword

        return self._add_list_set(SetNodeKeyword, sid, title, node_ids)

    def add_set_part(self, sid: int, title: str | None = None, part_ids=None) -> Keyword:
        """Add a ``*SET_PART_LIST`` part set with ``part_ids``; return it."""
        from ...keywords.set import SetPartKeyword

        return self._add_list_set(SetPartKeyword, sid, title, part_ids)

    def add_set_shell(self, sid: int, title: str | None = None, shell_ids=None) -> Keyword:
        """Add a ``*SET_SHELL_LIST`` shell-element set with ``shell_ids``; return it."""
        from ...keywords.set import SetShellKeyword

        return self._add_list_set(SetShellKeyword, sid, title, shell_ids)

    def add_set_solid(self, sid: int, title: str | None = None, solid_ids=None) -> Keyword:
        """Add a ``*SET_SOLID_LIST`` solid-element set with ``solid_ids``; return it."""
        from ...keywords.set import SetSolidKeyword

        return self._add_list_set(SetSolidKeyword, sid, title, solid_ids)
