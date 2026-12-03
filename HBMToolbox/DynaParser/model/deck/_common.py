"""Module-level helpers shared by the Deck and its mixins: set names, the
live-deck registry, the :class:`Element` view."""

from __future__ import annotations

import weakref
from dataclasses import dataclass

from ...core.keyword import Keyword

#: The option words of a ``*SET_`` keyword's name; the words before the first
#: of them name what the set holds (``*SET_NODE_LIST_GENERATE`` -> node).
_SET_OPTIONS = frozenset({"LIST", "TITLE", "GENERATE", "ADD", "GENERAL", "ADVANCED",
                          "COLLECT", "SMOOTH", "INCREMENT", "INTERSECT"})


def set_kind(name: str) -> str | None:
    """What a ``*SET_`` keyword of this name holds, lower case: ``"node"``,
    ``"part"``, ``"beam"``, ``"part_tree"`` ...; ``None`` for no set keyword.

    Examples
    --------
    >>> set_kind("*SET_NODE_LIST_TITLE"), set_kind("*SET_SHELL_GENERAL")
    ('node', 'shell')
    >>> set_kind("*SET_PART_TREE"), set_kind("*SET_MULTI_MATERIAL_GROUP_LIST")
    ('part_tree', 'multi_material_group')
    >>> set_kind("*SECTION_SHELL") is None
    True
    """
    upper = str(name).upper()
    if not upper.startswith("*SET_"):
        return None
    words = []
    for word in upper.removeprefix("*SET_").split("_"):
        if word in _SET_OPTIONS:
            break
        words.append(word)
    return "_".join(words).lower() or None


def _kind_key(kind) -> str:
    """``"NODE"``, ``"node"``, ``"*SET_NODE"`` and ``"SET_NODE"`` alike -> ``"node"``."""
    return str(kind).strip().upper().lstrip("*").removeprefix("SET_").lower()


def set_title(keyword) -> str | None:
    """A set's name: its ``_TITLE`` line, a ``*SET_PART_TREE`` branch's heading,
    and for a set the reader keeps verbatim (``*SET_BEAM_TITLE`` ...) the first
    line of its block. ``None`` for a set without one."""
    title = getattr(keyword, "title", None)
    if title is not None:
        return title
    heading = getattr(keyword, "heading", None)
    if heading is not None and set_kind(keyword.name) == "part_tree":
        return heading
    if keyword.name.upper().endswith("_TITLE"):
        for line in getattr(keyword, "body_lines", ()):
            if line.strip() and not line.lstrip().startswith("$"):
                return line.rstrip()
    return None

#: Every live deck. A tool that rewrites ids straight in the keyword tables
#: (:func:`~HBMToolbox.DynaParser.model.ids.remap_ids`) is handed a list of
#: keywords, not the deck they came from; this is how it finds the deck whose
#: cached indices those ids just invalidated. Weak, so a deck is not kept alive
#: by being listed here.
_LIVE_DECKS: weakref.WeakSet = weakref.WeakSet()


def owning_decks(keywords) -> list:
    """The live decks that hold any of ``keywords`` (usually none or one).

    For code that edits keywords it was handed rather than a deck it was given,
    and has to tell the owner its id indices are stale.

    Walks the keywords rather than the decks, dropping each deck from the search
    as soon as one of them proves it an owner: the usual case -- one deck, whose
    very first keyword is its own -- stops after that keyword instead of scanning
    a whole model per deck.
    """
    pending = list(_LIVE_DECKS)
    owners: list = []
    for keyword in keywords:
        if not pending:
            break
        rest = []
        for deck in pending:
            (owners if deck.contains(keyword) else rest).append(deck)
        pending = rest
    return owners


@dataclass(frozen=True)
class Element:
    """One element, located by id **within its family**.

    Returned by :meth:`Deck.get_shell`, :meth:`~Deck.get_solid`,
    :meth:`~Deck.get_beam`, :meth:`~Deck.get_discrete` and :meth:`~Deck.get_mass`.
    Elements of different families may share an id (a shell and a solid can both be
    element 5), so an element is identified by ``(kind, id)``; these accessors take
    the family from the method name, so what they return is never ambiguous.

    Attributes
    ----------
    id : int
        The element id.
    kind : str
        Its family (``"shell"``, ``"solid"``, ``"tshell"``, ``"beam"``,
        ``"discrete"``, ``"mass"``).
    pid : int or None
        Its part id (``None`` for a family without one, e.g. ``*ELEMENT_PLOTEL``).
    nodes : list of int
        Its connectivity, trailing zero padding removed (a triangular shell yields
        three ids, a quad four).
    keyword : Keyword
        The owning ``*ELEMENT_*`` block, and ``row`` its index within it -- for
        callers that need to read or edit the underlying table.
    row : int
    """

    id: int
    kind: str
    pid: int | None
    nodes: list[int]
    keyword: Keyword
    row: int


