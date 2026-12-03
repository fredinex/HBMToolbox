"""Raw keyword storage and the unsupported-keyword marker.

:class:`RawBlockKeyword` stores a keyword line and its body verbatim. It backs
two distinct cases:

* a *supported* keyword that simply has no structured card layout to model yet
  (e.g. ``*KEYWORD``, ``*END``) -- it is exported normally; and
* an *unsupported* keyword (:class:`GenericKeyword`) -- collected on the deck so
  callers know what to implement next, and written back unchanged on export
  (the reader warns that it is not read; ``keep_unsupported=False`` on the
  writer leaves it out, which is what every export used to do).
"""

from __future__ import annotations

from .keyword import Keyword


class RawBlockKeyword(Keyword):
    """A keyword stored as raw, unparsed text and written back verbatim.

    Examples
    --------
    >>> kw = RawBlockKeyword.from_block("*END", "*END", [])
    >>> kw.write()
    ['*END']
    """

    #: The input format the block was read in (``"standard"``, ``"long"`` or
    #: ``"i10"``): the deck's own, or what a suffix on its keyword line or on an
    #: ``*INCLUDE`` asked for. The text is not parsed, so nothing else records
    #: how its columns are cut; a comparison needs it (``None``: not read from
    #: a file, the format active at the time is used).
    read_mode: str | None = None

    #: The keyword this block followed in its file, among the ones the deck
    #: holds (``None``: it came first, or none is left): the writer puts the
    #: block back after it wherever it sorts that keyword, instead of piling
    #: every verbatim block up before ``*END``. A block read after the file's
    #: ``*END`` has none (:attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.after_end`).
    anchor: Keyword | None = None

    def __init__(self, name: str, keyword_line: str, body_lines: list[str]) -> None:
        super().__init__(name)
        self.keyword_line = keyword_line
        self.body_lines = list(body_lines)

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> RawBlockKeyword:
        return cls(name, keyword_line, body_lines)

    def write(self) -> list[str]:
        return [self.keyword_line, *self.body_lines]


class GenericKeyword(RawBlockKeyword):
    """An unsupported keyword: kept verbatim and written back unchanged.

    Encountered keywords with no registered class are collected on the deck
    (``deck.unsupported``) so they can be implemented later. The writer puts
    them back where it ranks an unknown name, just before ``*END``: a model read
    and written again used to lose them without a word.
    """


#: The armor delimiters of an encrypted (PGP) keyword section.
PGP_BEGIN = "-----BEGIN PGP MESSAGE-----"
PGP_END = "-----END PGP MESSAGE-----"


class EncryptedBlock(Keyword):
    """A PGP-encrypted keyword section, kept verbatim and re-emitted unchanged.

    LS-DYNA can encrypt keywords -- typically materials and the load curves they
    reference -- so that neither their id, name nor definition is readable. A
    merged deck carries the ciphertext inline as a block bracketed by
    ``-----BEGIN PGP MESSAGE-----`` / ``-----END PGP MESSAGE-----`` (the content
    of a standalone ``.asc`` include, inlined). The block cannot be parsed, so it
    is stored opaque: captured as one verbatim run, excluded from the model graph
    and reported via :attr:`Deck.encrypted`, but written back out unchanged so a
    deck round-trips with its encrypted parts intact. A deck may hold several,
    one per encrypted source.

    Examples
    --------
    >>> block = EncryptedBlock([PGP_BEGIN, "hQEMA...", PGP_END])
    >>> block.write()
    ['-----BEGIN PGP MESSAGE-----', 'hQEMA...', '-----END PGP MESSAGE-----']
    """

    #: Synthetic name: an encrypted block has no readable keyword line, and this
    #: sorts it just before ``*END`` on export (like any unranked keyword).
    name = PGP_BEGIN

    def __init__(self, lines: list[str]) -> None:
        super().__init__(PGP_BEGIN)
        #: Every line of the section verbatim, including the BEGIN/END markers.
        self.lines = list(lines)

    def write(self) -> list[str]:
        return list(self.lines)
