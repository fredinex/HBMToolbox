"""``*HASH`` / ``*HASH_END`` -- a block of input the solver checksums.

LS-DYNA hashes everything between the two markers -- the ``*HASH`` card's own
title line included -- with SHA256 and lists the result at the bottom of
``d3hsp`` (with the ``hash`` command-line option). The point is confirmation
that a block of input has not been modified, which makes these two keywords
unlike every other one here: what they say is not on their cards, it is *which
keywords stand between them*.

The block is a :class:`~HBMToolbox.DynaParser.core.framing.FramingKeyword`: a
``*HASH`` records what it frames (:attr:`HashKeyword.members`) and the writer
emits those keywords inside it rather than in their own export slots.

What this does **not** do is compute or check the hash. LS-DYNA hashes the text
of the file it read; a deck written back out here is re-rendered from its cards,
so a checksum over the output would differ from one over the input for reasons
that have nothing to do with whether the model changed -- a re-padded column is
enough. A block whose certificate has to stand up must keep the file it came in.
"""

from __future__ import annotations

from ..core.framing import FramingKeyword, couple_frames
from ..core.generic import RawBlockKeyword
from ..core.registry import register


@register
class HashKeyword(FramingKeyword):
    """``*HASH`` -- the head of a checksummed block, and the block's membership.

    Card 1 is a title, and that is the whole card. Everything from it to the
    next ``*HASH_END`` in the same file is what the keyword is actually about:
    those keywords are this block's :attr:`members`, and they are written back
    inside it rather than in their own export slots.

    Examples
    --------
    >>> kw = HashKeyword.from_block("*HASH", "*HASH", ["supplier restraint model"])
    >>> kw.title
    'supplier restraint model'
    >>> kw.write()
    ['*HASH', 'supplier restraint model']
    """
    #: The keywords the block frames, in order (they are compared as keywords of the deck too).
    compare_collections = {"members": "position"}

    keyword = "*HASH"

    def __init__(self, name: str, title: str = "", members=None, end=None) -> None:
        super().__init__(name, members, end)
        #: The title card -- a descriptive string, hashed with the rest.
        self.title = title

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.lstrip().startswith("$")]
        return cls(name, data[0].rstrip() if data else "")

    def write(self) -> list[str]:
        # The members and the terminator are placed by the writer, which is
        # where the ordering of a whole deck is decided; this writes the card.
        return [self.name, self.title] if self.title else [self.name]


@register
class HashEndKeyword(RawBlockKeyword):
    """``*HASH_END`` -- the end of a ``*HASH`` block. No cards.

    Kept as a keyword of its own rather than emitted by the block, so that one
    standing on its own -- an end whose beginning is in another file, or a deck
    edited down to it -- still round-trips instead of disappearing.
    """

    keyword = "*HASH_END"


HashKeyword.END = HashEndKeyword


def couple_hash_blocks(reading) -> None:
    """Record which keywords each ``*HASH`` block in ``reading`` frames.

    See :func:`~HBMToolbox.DynaParser.core.framing.couple_frames`. A block runs
    to the next ``*HASH_END`` in the same file: an ``*INCLUDE`` inside it
    contributes its *card* to the hashed text, not the file it names, so the
    keywords read out of that file are passed over here rather than claimed.
    LS-DYNA hashes to the terminator, so a block without one is a deck saying
    something it did not finish saying (:attr:`~HashKeyword.is_open`).
    """
    couple_frames(reading, HashKeyword)
