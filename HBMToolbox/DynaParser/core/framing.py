"""Keywords whose meaning is *which keywords stand between them and their end*.

Two pairs in a deck are like that: ``*HASH`` / ``*HASH_END`` (a block the
solver checksums) and ``*VENDOR_BEGIN`` / ``*VENDOR_END`` (a block a vendor's
license key is bound to). Neither says much on its own cards; what matters is
the block it frames, and that makes them the one place in this library where
the writer's canonical export order is not the last word. A deck is re-sorted
on write -- materials to the materials slot, parts to the parts slot -- which
would leave the two markers standing around nothing and scatter the block
through the file.

So the head of such a block **records what it frames**
(:attr:`FramingKeyword.members`), and the writer emits those keywords inside it,
in the order they were read. Membership is recorded, not moved: the framed
keywords stay in ``deck.keywords``, and everything that walks a deck -- the model
graph, ``validate()``, a renumber, the unit conversion -- still sees them.
"""

from __future__ import annotations

from .keyword import Keyword

#: Markers of a file, never a member of a block: a child file's ``*KEYWORD`` and
#: ``*END`` are its own, and dragged into a block they would be written there.
_MARKERS = frozenset({"*KEYWORD", "*END"})


class FramingKeyword(Keyword):
    """The head of a block: its card, and the keywords it frames.

    A subclass names the keyword class that closes it (:attr:`END`) and says
    whether keywords read out of an ``*INCLUDE`` inside the block belong to it
    (:attr:`SPANS_INCLUDES`).
    """

    #: The keyword class that closes the block (set by each subclass).
    END: type[Keyword] | None = None
    #: Whether keywords an ``*INCLUDE`` inside the block reads in are members.
    #: The ``*INCLUDE`` card itself is one either way: it stands in the block.
    SPANS_INCLUDES = False

    def __init__(self, name: str, members=None, end=None) -> None:
        super().__init__(name)
        #: The keywords this block frames, in the order they were read. They are
        #: *also* the deck's keywords; this list says where they belong.
        self.members: list[Keyword] = list(members or [])
        #: The keyword that closes this block, or None if none was found.
        self.end: Keyword | None = end

    @property
    def is_open(self) -> bool:
        """Whether the block ran to the end of its file without its terminator.

        It still frames what follows it here -- dropping the membership would be
        the one reading that is certainly wrong -- and this is how a caller can
        see that it does.
        """
        return self.end is None


def couple_frames(reading, head: type[FramingKeyword]) -> None:
    """Record which keywords each ``head`` block in ``reading`` frames.

    ``reading`` is every keyword in the order the reader met it -- include cards,
    verbatim-kept keywords and encrypted sections included, a child file's
    keywords right after the ``*INCLUDE`` that read them.

    A block runs from its head to the next ``head.END`` **in the same file**.
    Keywords read out of another file are members only where the block
    :attr:`~FramingKeyword.SPANS_INCLUDES`; that file's ``*KEYWORD`` / ``*END``
    never are.

    Nesting a block in one of its own kind is not a thing: a second head inside
    an open block becomes a member of it rather than opening one. A block of
    another kind inside one is a member like any keyword, and frames its own.

    ``*END`` closes an open block whatever else happens. It is where the solver
    stops reading, and what a preprocessor writes *after* it -- an LS-PrePost
    ``*GROUP``, a PRIMER dummy tree -- is written after it again, which is a
    place an unterminated block must not be able to drag them out of.
    """
    open_block: FramingKeyword | None = None
    for keyword in reading:
        name = keyword.name.upper()
        if open_block is not None and keyword.source_include is not open_block.source_include:
            if open_block.SPANS_INCLUDES and name not in _MARKERS:
                open_block.members.append(keyword)
            continue
        if open_block is not None and name == "*END":
            open_block = None
        elif open_block is not None and isinstance(keyword, head.END):
            open_block.end = keyword
            open_block = None
        elif open_block is None and isinstance(keyword, head):
            open_block = keyword
        elif open_block is not None and name not in _MARKERS:
            open_block.members.append(keyword)
