"""``*VENDOR_BEGIN`` / ``*VENDOR_END`` -- a block bound to a vendor's license.

Not in the keyword manual. ``*VENDOR_BEGIN`` takes one card: the first ten
characters are the vendor's name, the rest of the line the vendor string. Every
keyword between it and ``*VENDOR_END`` may then use a license key bound to that
string -- which makes the block order-dependent: a keyword written outside it
loses its license.

So the block is a :class:`~HBMToolbox.DynaParser.core.framing.FramingKeyword`,
like ``*HASH``: a ``*VENDOR_BEGIN`` records what it frames
(:attr:`VendorBeginKeyword.members`) and the writer emits those keywords inside
it, in the order they were read, rather than in their own export slots. An
encrypted section, an ``*INCLUDE`` card, a keyword this reader does not know --
whatever stands in the block is written back in it.

Unlike a hash, the block **spans includes**: the license is the solver's state
while it reads the block, and a file an ``*INCLUDE`` inside the block reads in is
read while it holds. On a flat write that file's keywords are written inside the
block; on a structured one they stay in their own file, under the ``*INCLUDE``
card the block keeps.
"""

from __future__ import annotations

from ..core.framing import FramingKeyword, couple_frames
from ..core.generic import RawBlockKeyword
from ..core.registry import register

#: Width of the vendor-name field at the start of the card.
VENDOR_WIDTH = 10


@register
class VendorBeginKeyword(FramingKeyword):
    """``*VENDOR_BEGIN`` -- the head of a vendor block, and the block's membership.

    One card: columns 1-10 are the vendor name (:attr:`vendor`), the rest of the
    line the vendor string (:attr:`vendor_string`), kept verbatim -- a license
    key is bound to it, so it is never re-padded or trimmed.

    Examples
    --------
    >>> kw = VendorBeginKeyword.from_block(
    ...     "*VENDOR_BEGIN", "*VENDOR_BEGIN", ["$ vendor", "ACME      key-bound string"])
    >>> kw.vendor, kw.vendor_string
    ('ACME', 'key-bound string')
    >>> kw.write()
    ['*VENDOR_BEGIN', 'ACME      key-bound string']
    """
    compare_collections = {"members": "position"}

    keyword = "*VENDOR_BEGIN"
    SPANS_INCLUDES = True

    def __init__(self, name: str = "*VENDOR_BEGIN", vendor: str = "",
                 vendor_string: str = "", members=None, end=None) -> None:
        super().__init__(name, members, end)
        #: The vendor's name (columns 1-10, blanks around it removed).
        self.vendor = vendor
        #: Everything after column 10, verbatim.
        self.vendor_string = vendor_string
        #: The name field as read, so an unchanged name is written back as it
        #: stood (right-aligned, say) rather than re-padded.
        self._vendor_field: str | None = None

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = [ln for ln in body_lines if ln.strip() and not ln.startswith("$")]
        line = data[0].rstrip("\r\n") if data else ""
        field = line[:VENDOR_WIDTH]
        keyword = cls(name, field.strip(), line[VENDOR_WIDTH:])
        keyword._vendor_field = field
        return keyword

    def write(self) -> list[str]:
        # The members and the terminator are placed by the writer, which is
        # where the ordering of a whole deck is decided; this writes the card.
        field = self._vendor_field
        if field is None or field.strip() != self.vendor:
            if len(self.vendor) > VENDOR_WIDTH:
                raise ValueError(f"*VENDOR_BEGIN: vendor name {self.vendor!r} is longer "
                                 f"than {VENDOR_WIDTH} characters")
            field = self.vendor.ljust(VENDOR_WIDTH) if self.vendor_string else self.vendor
        return [self.name, field + self.vendor_string]


@register
class VendorEndKeyword(RawBlockKeyword):
    """``*VENDOR_END`` -- the end of a ``*VENDOR_BEGIN`` block. No cards.

    Kept as a keyword of its own rather than emitted by the block, so that one
    standing on its own still round-trips instead of disappearing.
    """

    keyword = "*VENDOR_END"


VendorBeginKeyword.END = VendorEndKeyword


def couple_vendor_blocks(reading) -> None:
    """Record which keywords each ``*VENDOR_BEGIN`` block in ``reading`` frames.

    See :func:`~HBMToolbox.DynaParser.core.framing.couple_frames`: a block runs
    to the next ``*VENDOR_END`` in its own file, and takes in the keywords an
    ``*INCLUDE`` inside it reads.
    """
    couple_frames(reading, VendorBeginKeyword)
