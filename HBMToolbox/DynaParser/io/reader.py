"""Read LS-DYNA keyword decks into a :class:`~HBMToolbox.DynaParser.model.deck.Deck`.

The reader splits the input into keyword *blocks*: each block begins at a line
starting with ``*`` (column 1) and runs up to the next such line. Lines before
the first keyword are kept as the deck preamble. Each block is resolved to a
keyword class via the registry; unknown keywords are kept verbatim as
unsupported, warned about once per read, and written back unchanged on export.

``*INCLUDE`` files are resolved relative to the including file and parsed too;
every keyword records the :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` it came
from (``keyword.source_include``). One that is *not* beside its parent is looked
for on the deck's :class:`~HBMToolbox.DynaParser.model.includes.SearchPath` --
the directories its ``*INCLUDE_PATH`` keywords declare, plus any the caller
passed as ``include_paths``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import posixpath
import re
from pathlib import Path

from .. import _backend
from ..core.generic import PGP_BEGIN, PGP_END, EncryptedBlock, GenericKeyword
from ..core.registry import is_post_end, resolve
from ..io import formats
from ..model.deck import Deck
from ..model.includes import IncludeFile, IncludeTree, SearchPath, UnresolvedInclude

logger = logging.getLogger(__name__)


#: What ``read(after_end=...)`` takes: keep the blocks past a file's ``*END``
#: verbatim, or drop them.
AFTER_END_MODES = ("keep", "drop")


def _keyword_filter(keywords):
    """Build a ``name -> bool`` predicate selecting which keywords to parse fully.

    ``keywords`` is an iterable of keyword-name prefixes (e.g. ``{"*NODE",
    "*ELEMENT", "*PART"}``); a keyword is parsed structurally when its name equals
    or starts with one of them. ``*INCLUDE`` / ``*INCLUDE_TRANSFORM`` are always
    kept (so includes are still followed). Returns ``None`` when ``keywords`` is
    ``None`` (parse everything -- the monolithic read).

    Keywords that are filtered out are collected raw (as :class:`GenericKeyword`),
    exactly like unsupported keywords, so a partial read is cheap: it skips the
    per-keyword structured parsing that dominates a keyword-heavy deck. This backs
    the two-step GUI read (mesh first, the rest in the background).
    """
    if keywords is None:
        return None
    prefixes = tuple(str(k).upper() for k in keywords)

    def keep(name: str) -> bool:
        upper = name.upper()
        if upper.startswith(("*INCLUDE", "*INCLUDE_TRANSFORM")):
            return True
        return any(upper == p or upper.startswith(p) for p in prefixes)

    return keep


_UTF8_BOM = b"\xef\xbb\xbf"


def read_deck_text(path: Path) -> str:
    """Read a keyword file as text, tolerating a deck that is not UTF-8.

    LS-DYNA decks are byte-oriented, not encoded: a part title, an ``*INCLUDE``
    path or a ``$`` comment written on a Latin-1 workstation (``Rückenlehne``)
    is not valid UTF-8, and decoding it strictly aborts the read of an otherwise
    perfectly good model. UTF-8 is tried first -- it is what the writer emits, so
    a round-tripped deck decodes exactly -- and anything it rejects is re-read as
    Latin-1, which maps every byte to a character and so cannot fail.

    The card columns are unaffected either way: both encodings are ASCII on the
    ASCII range, which is all a numeric field can hold.
    """
    data = path.read_bytes()
    if data.startswith(_UTF8_BOM):
        data = data[len(_UTF8_BOM):]      # (else latin-1 would keep it as three letters)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("%s is not valid UTF-8; reading it as latin-1", path)
        return data.decode("latin-1")


_KEYWORD_OPTION = re.compile(r"\b(LONG|I10)\s*=\s*([A-Z]+)", re.IGNORECASE)


def _detect_format(text: str) -> tuple[str | None, bool]:
    """``(LONG mode, I10)`` from a leading ``*KEYWORD`` line.

    The LONG mode is ``"Y"``, ``"S"`` or ``"K"`` (``YES`` is ``Y``), or None;
    I10 is whether ``I10=Y`` (or ``YES``) is set. Spaces around the ``=`` are
    allowed -- LS-DYNA's own release notes spell it ``*KEYWORD long = yes``,
    which a split on whitespace used to miss, reading a long deck as standard.

    Only the head of the file is looked at, a line at a time: the answer is
    the first line that is not a comment, and splitting the whole text to
    find it held a second copy of a deck in memory -- 20 MiB more for an
    11 MB file -- on the Rust path, which never splits it otherwise.
    """
    start, size = (1 if text.startswith("\ufeff") else 0), len(text)  # (a BOM)
    while start <= size:
        end = text.find("\n", start)
        if end < 0:
            end = size
        line = text[start:end].strip()
        start = end + 1
        if not line or line.startswith("$"):
            continue
        if line.upper().startswith("*KEYWORD"):
            long, i10 = None, False
            for option, value in _KEYWORD_OPTION.findall(line[len("*KEYWORD"):]):
                value = value.upper()
                if option.upper() == "LONG":
                    value = "Y" if value == "YES" else value
                    long = value if value in ("Y", "S", "K") else None
                else:
                    i10 = value in ("Y", "YES")
            return long, i10
        return None, False   # *KEYWORD must come first to set the format
    return None, False


def _detect_long(text: str) -> str | None:
    """The LONG mode (Y/S/K) of a leading ``*KEYWORD LONG=`` line, else None."""
    return _detect_format(text)[0]


def _suffixed(keyword_line: str):
    """The format context a keyword line's ``+``/``-``/``%`` asks for.

    A null context for a line without one; otherwise the mode as an
    *override* (:func:`formats.format_mode`), so what is read under it knows
    it is not in the deck's own format and is written back the same way.
    """
    mode = formats.suffix_mode(keyword_line)
    return (formats.format_mode(mode, override=True) if mode
            else contextlib.nullcontext())


#: Keywords the reader skips entirely: not parsed, not warned about, not kept on
#: the deck -- so not written back either. For keywords that carry nothing a
#: model needs. An entry matches the keyword itself and its ``_``-options
#: (``*SUBSET`` also matches ``*SUBSET_PART``).
#:
#: ``*SUBSET`` is Primer's bookkeeping, not LS-DYNA input.
IGNORED_KEYWORDS: frozenset[str] = frozenset({"*SUBSET"})


def _ignored(name: str) -> bool:
    """Whether *name* is on :data:`IGNORED_KEYWORDS`, itself or an option of one."""
    upper = name.upper()
    return any(upper == entry or upper.startswith(entry + "_")
               for entry in IGNORED_KEYWORDS)


def _keep_raw(deck: Deck, include_file: IncludeFile, cls, keyword,
              after_end: bool = False) -> None:
    """Keep a keyword the reader does not parse, verbatim, in the file it came from.

    Two kinds arrive here: one this reader has no class for, and one it does but
    a partial read (``keywords=`` / ``keep``) left out. Both are written back
    unchanged; only the first is *unsupported*, and only it is warned about
    (:func:`_warn_unsupported`). The file is recorded so a structured export
    puts it back where it was read from.

    An unsupported keyword on :data:`IGNORED_KEYWORDS` is dropped here instead.

    ``after_end``: the block stood after its file's ``*END``, which LS-DYNA does
    not read. It is kept all the same, flagged, and written back after the
    terminator; otherwise it is anchored to the keyword it followed, so the
    writer can put it back there.
    """
    if cls is None and _ignored(keyword.name):
        return
    keyword.source_include = include_file
    keyword.after_end = after_end
    keyword.anchor = None if after_end else include_file._anchor
    keyword.left_out = cls is not None
    keyword.read_mode = formats.suffix_mode(keyword.keyword_line) or formats.active_mode()
    deck.add_unsupported(keyword)
    _note(deck, keyword)


def _note(deck: Deck, keyword) -> None:
    """Log ``keyword`` in the order the read met it, for :func:`_finalize` and
    its file's :attr:`~HBMToolbox.DynaParser.model.includes.IncludeFile.source_order`.

    ``deck.keywords`` is not that order: an ``*INCLUDE`` card is not in it, nor is
    a keyword kept verbatim, and a block that frames what follows it --
    ``*HASH``, ``*VENDOR_BEGIN`` -- frames those too.
    """
    reading = deck.__dict__.get("_reading")
    if reading is not None:
        reading.append(keyword)
    include_file = keyword.source_include
    include_file.record(keyword)
    # What a verbatim block that follows is anchored to: a keyword the deck
    # holds. An *INCLUDE line is not one (a flat export drops it), a verbatim
    # block is not placed itself.
    if not isinstance(keyword, GenericKeyword) \
            and keyword.name not in ("*INCLUDE", "*INCLUDE_TRANSFORM"):
        include_file._anchor = keyword


def _warn_unsupported(deck: Deck, filename: str) -> None:
    """Say, once per read, which keywords were kept without being read.

    They are written back as they were (:func:`~HBMToolbox.DynaParser.io.writer.write_string`),
    which keeps the file whole -- but nothing in them is known to the deck: a
    node in one is not moved by a transform, an id in one is not renumbered, a
    part it names is not found by a query. That is worth knowing before
    positioning or renumbering a model, and it is invisible otherwise.
    """
    counts: dict[str, int] = {}
    for keyword in deck.unsupported:
        if not getattr(keyword, "left_out", False) and not keyword.after_end:
            counts[keyword.name] = counts.get(keyword.name, 0) + 1
    if not counts:
        return
    listed = ", ".join(f"{name} ({n})" if n > 1 else name
                       for name, n in sorted(counts.items()))
    logger.warning(
        "%s: %d keyword block(s) of %d kind(s) this reader does not support are "
        "kept verbatim and written back unchanged, but not read -- transforms, "
        "id renumbering and queries do not see them: %s",
        filename, sum(counts.values()), len(counts), listed)


def _past_end(deck: Deck, include_file: IncludeFile, cls, name: str, keep,
              after_end: str, block) -> bool:
    """Deal with a block that stands after its file's ``*END``; True if dealt with.

    LS-DYNA reads nothing past an ``*END`` -- in an include file that ends the
    file, and the parent goes on after its ``*INCLUDE``. So the block is not
    model content: it is kept verbatim (as ``block``), flagged
    ``after_end``, and an ``*INCLUDE`` among them is not followed -- unless
    ``after_end="drop"``, which discards it.

    False for the keywords that live there by design (:func:`is_post_end`:
    ``*GROUP``, the PRIMER tree): the caller reads those as usual and flags them.
    A repeated ``*END`` says nothing and is skipped.
    """
    if name == "*END":
        return True
    structured = cls is not None and is_post_end(name)
    if structured and (keep is None or keep(name)):
        return False
    if structured or after_end == "keep":
        _keep_raw(deck, include_file, cls, block, after_end=True)
    return True


def _mark_format(keyword, keyword_line: str) -> None:
    """Record on *keyword* the format it was read in, where not the deck's."""
    keyword.format_mode = formats.suffix_mode(keyword_line) or formats.override_mode()


#: Marks an exception as being about the *deck's content* rather than the read
#: path that hit it. The keyword classes are shared Python code that both
#: backends run on the same lines, so reading again under Python raises exactly
#: the same thing: :func:`_read` re-raises these instead of falling back, which
#: would otherwise re-read the whole file to reach the identical error behind a
#: warning blaming Rust for a deck Rust read correctly.
DECK_ERROR = "_hbmtoolbox_deck_error"


def _located(exc: Exception, name: str, where: str, *,
             deck_error: bool = False) -> Exception:
    """``exc`` restated with the keyword and line it came from.

    The original type is kept where it can be rebuilt from a single message --
    which is what a caller catching ``ValueError`` or ``KeyError`` around a read
    relies on. Not every exception can: one whose constructor takes more than a
    message (``UnicodeDecodeError`` and friends) raises ``TypeError`` from inside
    the handler and loses the real error entirely, so those are wrapped in a plain
    :class:`ValueError` instead. Either way the cause is chained.

    ``deck_error`` tags the result with :data:`DECK_ERROR`; see there.

    Examples
    --------
    >>> raise _located(ValueError("bad float"), "*NODE", "skull.k:12")
    Traceback (most recent call last):
        ...
    ValueError: while reading *NODE at skull.k:12: bad float
    >>> type(_located(UnicodeDecodeError("utf-8", b"\\xff", 0, 1, "bad"),
    ...               "*PART", "skull.k:3")).__name__
    'ValueError'
    >>> getattr(_located(ValueError("x"), "*PART", "a.k:1", deck_error=True),
    ...         DECK_ERROR)
    True
    """
    message = f"while reading {name} at {where}: {exc}"
    try:
        located: Exception = type(exc)(message)
    except Exception:            # noqa: BLE001 -- constructor needs more than a message
        located = ValueError(message)
    if deck_error:
        setattr(located, DECK_ERROR, True)
    return located


def _split_lines(text: str) -> list[str]:
    """Split text into lines, dropping the trailing empty element from a final
    newline so writing can re-append exactly one."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _excluded(path_text: str, exclude) -> bool:
    """True if an ``*INCLUDE`` path is named in the ``exclude`` set.

    An entry without a directory part (``"boundary.k"``) matches any include
    with that file name, so it skips ``incl/boundary.k`` too. An entry with one
    (``"a/common.k"``) matches only that path, so ``b/common.k`` is still read;
    both sides are compared normalized, backslashes as ``/``, and the entry's kind
    is decided after that: ``"./common.k"`` and ``"a/../common.k"`` are bare names.
    """
    if not exclude or not path_text:
        return False
    path = posixpath.normpath(path_text.replace("\\", "/"))
    base = posixpath.basename(path)
    for name in exclude:
        entry = posixpath.normpath(str(name).replace("\\", "/"))
        if "/" not in entry:
            if entry == base:
                return True
        elif entry == path:
            return True
    return False


def _parse(text: str, deck: Deck, include_file: IncludeFile, base_dir: Path | None,
           keep=None, exclude=None, after_end: str = "keep") -> None:
    """Parse ``text`` into ``deck``, attributing keywords to ``include_file``.

    Dispatches to the Rust block scanner when the active backend is ``"rust"`` and
    the deck has no encrypted (PGP) blocks (which need a Python pre-pass);
    otherwise the pure-Python line scan below. ``$PR_PART_COL`` colour comments
    are taken out of the text beforehand and put on the parts afterwards.
    ``keep`` (see :func:`_keyword_filter`) optionally restricts which keywords
    are parsed structurally; ``exclude`` (a set of file names) skips the
    matching ``*INCLUDE`` children. ``after_end`` is what
    becomes of the blocks past the file's ``*END`` (:func:`_past_end`).
    """
    # A byte-order mark (an editor's, before *KEYWORD) is no part of the deck: left
    # in, the first line is not "*KEYWORD LONG=Y" and a long deck is read in the
    # standard columns -- ids and coordinates out of the wrong fields, silently.
    if text.startswith("\ufeff"):
        text = text[1:]
    # Encrypted (PGP) blocks need a Python pre-pass the Rust block scanner does
    # not do, so fall to Python when one is present (rare). $PR_PART_COL colours
    # (every PRIMER-saved deck) are pulled out of the text in one regex pass,
    # as the Python path pulls them out of its lines, and stay on the fast path.
    if _backend.active() == "rust" and PGP_BEGIN not in text:
        rust = _backend.rust_module()
        if rust is not None:
            from ..keywords.part import assign_part_colors, extract_part_colors_text

            scanned, part_colors = extract_part_colors_text(text)
            _parse_rust(rust, scanned, deck, include_file, base_dir, keep, exclude,
                        after_end)
            _hand_on_colors(deck, assign_part_colors(include_file.keywords, part_colors))
            _keep_label_markers(text, deck, include_file)
            return
    _parse_python(text, deck, include_file, base_dir, keep, exclude, after_end)
    _keep_label_markers(text, deck, include_file)


def _keep_label_markers(text: str, deck: Deck, include_file: IncludeFile) -> None:
    """The file's ``$PR_..._LABEL`` range markers, wherever they sit, kept where a
    written file keeps them (see :mod:`~..model.labels`). Rare: a substring test
    spares a line scan of every file that has none."""
    if "_LABEL" not in text:
        return
    from ..model.labels import is_marker, keep_markers

    found = [line for line in _split_lines(text) if line.startswith("$") and is_marker(line)]
    if found:
        keep_markers(deck, include_file, found)


def _parse_rust(rust, text: str, deck: Deck, include_file: IncludeFile,
                base_dir: Path | None, keep=None, exclude=None,
                after_end: str = "keep") -> None:
    """Parse ``text`` using the Rust block scanner (the fast read path).

    Rust does the whole-file ``*``-boundary scan in one pass and returns each
    block's body as RAW bytes, so bulk blocks (``*NODE`` / ``*ELEMENT_*``) reach
    the Rust column parser without the per-line Python ``str`` split or the block
    re-join; the long tail is decoded to ``list[str]`` on demand. Produces the
    SAME Deck as :func:`_parse_python`.
    """
    from ..core.table import as_lines

    preamble, keyword_lines, keyword_linenos, body_counts, body_blobs = rust.scan_blocks(text)
    # The master's leading lines are the deck's preamble (what a flat export
    # emits); a child's stay with the file, so a structured export puts each
    # file's own header back at its top instead of dropping it.
    if include_file.is_master:
        deck.preamble.extend(preamble)
    else:
        include_file.preamble.extend(preamble)

    ended = False
    for keyword_line, keyword_lineno, count, blob in zip(
            keyword_lines, keyword_linenos, body_counts, body_blobs, strict=True):
        cls, name = resolve(keyword_line)
        late = ended
        ended = ended or name == "*END"
        if late and _past_end(
                deck, include_file, cls, name, keep, after_end,
                GenericKeyword.from_block(keyword_line, name, as_lines(blob, count))):
            continue
        if cls is None or (keep is not None and not keep(name)):
            # unsupported, or filtered out of a partial read -> kept raw and cheap
            _keep_raw(deck, include_file, cls,
                      GenericKeyword.from_block(keyword_line, name, as_lines(blob, count)),
                      after_end=late)
            continue

        body = blob if cls.ACCEPTS_RAW else as_lines(blob, count)
        try:
            with _suffixed(keyword_line):
                keywords = cls.read_block(keyword_line, name, body)
        except Exception as exc:  # noqa: BLE001 -- re-raised with context below
            where = f"{include_file.filename}:{keyword_lineno}"
            # A bulk keyword took the *Rust* column parser (ACCEPTS_RAW, raw
            # bytes), so its failure may be Rust's and the Python retry is worth
            # having. Every other keyword just ran shared Python code over a
            # decoded line list, and a retry only reaches the same error again.
            raise _located(exc, name, where,
                           deck_error=not cls.ACCEPTS_RAW) from exc

        for keyword in keywords:
            keyword.source_include = include_file
            keyword.after_end = late
            _mark_format(keyword, keyword_line)
            if getattr(keyword, "suspect_cards", None):
                # Only when a doubt was raised: read_block works off a filtered
                # line list with no file offset of its own, so this is the one
                # place a per-definition location can still be attached -- and
                # only a suspect instance needs one.
                keyword.suspect_line = keyword_lineno
            if name in ("*INCLUDE", "*INCLUDE_TRANSFORM"):
                include_file.keywords.append(keyword)
                _note(deck, keyword)
                # "*INCLUDE +" / "-": the whole included file is long / standard.
                with _suffixed(keyword_line):
                    _resolve_child(keyword, deck, include_file, base_dir, keep, exclude,
                                   after_end)
            else:
                if name.startswith("*INCLUDE_PATH"):
                    _declare_search_path(keyword, deck, base_dir)
                deck.add(keyword)
                include_file.keywords.append(keyword)
                _note(deck, keyword)


def _extract_encrypted(lines: list[str]) -> tuple[list[str], list[tuple[int, EncryptedBlock]]]:
    """Pull PGP-encrypted sections out of ``lines`` before block splitting.

    Each run from ``-----BEGIN PGP MESSAGE-----`` to ``-----END PGP MESSAGE-----``
    (inclusive) is removed and captured verbatim as an :class:`EncryptedBlock`, so
    the ciphertext -- whose lines start with neither ``*`` nor a comment -- never
    attaches to a neighbouring keyword's block. A BEGIN with no matching END runs
    to the end of the file. Returns the remaining lines and the blocks in order,
    each with the number of keyword lines that stood before it: a block framing
    what it stands in (``*VENDOR_BEGIN``) has to know which side it was on.
    """
    kept: list[str] = []
    blocks: list[tuple[int, EncryptedBlock]] = []
    keywords_before = 0
    index, total = 0, len(lines)
    while index < total:
        if lines[index].strip() == PGP_BEGIN:
            start = index
            index += 1
            while index < total and lines[index].strip() != PGP_END:
                index += 1
            index = index + 1 if index < total else total  # take the END line too
            blocks.append((keywords_before, EncryptedBlock(lines[start:index])))
        else:
            if lines[index].startswith("*"):
                keywords_before += 1
            kept.append(lines[index])
            index += 1
    return kept, blocks


def _parse_python(text: str, deck: Deck, include_file: IncludeFile,
                  base_dir: Path | None, keep=None, exclude=None,
                  after_end: str = "keep") -> None:
    """Parse ``text`` into ``deck``, attributing keywords to ``include_file``."""
    from ..keywords.part import extract_part_colors

    lines = _split_lines(text)
    encrypted: list[tuple[int, EncryptedBlock]] = []
    if PGP_BEGIN in text:
        lines, encrypted = _extract_encrypted(lines)
        encrypted.reverse()                   # popped from the end, in order

    def add_encrypted(keywords_before: int) -> None:
        """Add the encrypted blocks that stood before keyword line ``keywords_before``."""
        while encrypted and encrypted[-1][0] <= keywords_before:
            block = encrypted.pop()[1]
            block.source_include = include_file
            deck.add(block)
            include_file.keywords.append(block)
            _note(deck, block)
    # Pull $PR_PART_COL colour comments out before block splitting (they may sit
    # anywhere in the file); they are re-attached to the parts after parsing. The
    # marker is rare, so a whole-text substring check avoids a regex over every
    # line of a large deck when there are no part colours.
    if "$PR_PART_COL" in text:
        lines, part_colors = extract_part_colors(lines)
    else:
        part_colors = {}
    index, total = 0, len(lines)

    # See _parse_rust: the master's leading lines are the deck preamble, a
    # child's belong to that file and are written back at its top.
    head = deck.preamble if include_file.is_master else include_file.preamble
    while index < total and not lines[index].startswith("*"):
        head.append(lines[index])
        index += 1

    keyword_count = 0
    ended = False
    while index < total:
        add_encrypted(keyword_count)
        keyword_count += 1
        keyword_lineno = index + 1  # 1-based line of the keyword line
        keyword_line = lines[index]
        index += 1
        body_start = index
        while index < total and not lines[index].startswith("*"):
            index += 1

        body: list[str] = lines[body_start:index]  # slice, not a per-line append

        cls, name = resolve(keyword_line)
        late = ended
        ended = ended or name == "*END"
        if late and _past_end(
                deck, include_file, cls, name, keep, after_end,
                GenericKeyword.from_block(keyword_line, name, body)):
            continue
        if cls is None or (keep is not None and not keep(name)):
            # unsupported, or filtered out of a partial read -> kept raw and cheap
            _keep_raw(deck, include_file, cls,
                      GenericKeyword.from_block(keyword_line, name, body),
                      after_end=late)
            continue

        try:
            with _suffixed(keyword_line):
                keywords = cls.read_block(keyword_line, name, body)
        except Exception as exc:  # noqa: BLE001 -- re-raised with context below
            where = f"{include_file.filename}:{keyword_lineno}"
            # This *is* the Python path, so a retry under it is the same code.
            raise _located(exc, name, where, deck_error=True) from exc

        for keyword in keywords:
            keyword.source_include = include_file
            keyword.after_end = late
            _mark_format(keyword, keyword_line)
            if getattr(keyword, "suspect_cards", None):
                keyword.suspect_line = keyword_lineno
            if name in ("*INCLUDE", "*INCLUDE_TRANSFORM"):
                # The marker stays in the include tree only (dropped on flat
                # export); the child file's keywords are added to the deck.
                include_file.keywords.append(keyword)
                _note(deck, keyword)
                # "*INCLUDE +" / "-": the whole included file is long / standard.
                with _suffixed(keyword_line):
                    _resolve_child(keyword, deck, include_file, base_dir, keep, exclude,
                                   after_end)
            else:
                if name.startswith("*INCLUDE_PATH"):
                    _declare_search_path(keyword, deck, base_dir)
                deck.add(keyword)
                include_file.keywords.append(keyword)
                _note(deck, keyword)

    add_encrypted(keyword_count)
    # Attach the $PR_PART_COL colours (extracted above) to the parts by id.
    from ..keywords.part import assign_part_colors

    _hand_on_colors(deck, assign_part_colors(include_file.keywords, part_colors))


def _hand_on_colors(deck: Deck, left: dict[int, str]) -> None:
    """Keep the ``$PR_PART_COL`` colours whose part is not in their own file for
    :func:`_finalize`, which matches them against the whole deck: the comment
    may stand anywhere, in another include than its ``*PART``. The first file
    read that names a part keeps its colour, as within one file the part's own
    colour does."""
    if left:
        pending = deck.__dict__.setdefault("_part_colors", {})
        for pid, color in left.items():
            pending.setdefault(pid, color)


def _ancestor_of(include_file: IncludeFile, resolved: Path) -> bool:
    """Whether ``resolved`` is already open further up the include chain.

    An ``*INCLUDE`` cycle (``a.k`` -> ``b.k`` -> ``a.k``) otherwise recurses until
    the interpreter's stack gives out -- twice over, since a ``RecursionError``
    under the Rust backend is retried under Python. Only the *chain* is checked,
    not every file read: a deck legitimately includes the same file from two
    different parents, and that is not a cycle.
    """
    node: IncludeFile | None = include_file
    while node is not None:
        if node.resolved is not None and node.resolved == resolved:
            return True
        node = node.parent
    return False


def _declare_search_path(keyword, deck: Deck, base_dir: Path | None) -> None:
    """Add an ``*INCLUDE_PATH``'s directories to the deck's search path.

    Called as the keyword is read, so the directories are on the path for every
    ``*INCLUDE`` *after* it -- which is the order LS-DYNA reads a deck in, and the
    order the writer emits it in (``*INCLUDE_PATH`` sorts before ``*INCLUDE`` in
    the canonical export order for exactly this reason). A path declared below the
    includes that need it does not help them, in the solver or here.
    """
    deck.include_paths.extend(keyword.directories(base_dir))


def _resolve_child(keyword, deck: Deck, parent: IncludeFile, base_dir: Path | None,
                   keep=None, exclude=None, after_end: str = "keep") -> None:
    """Resolve and parse the file referenced by an ``*INCLUDE`` keyword.

    The file is looked for beside its parent first, then on the deck's
    :class:`~HBMToolbox.DynaParser.model.includes.SearchPath`; an unresolved
    include is left unresolved (the marker stays, the child is simply not read)
    and recorded on ``deck.unresolved_includes``, so ``deck.validate()`` can say
    the deck is short of a file rather than reporting on the part of the model
    it happened to be handed.
    """
    path_text = keyword.path_text.strip()
    if not path_text:
        return
    if _excluded(path_text, exclude):
        return  # excluded by request: keep the *INCLUDE marker, don't read the child
    child_path = deck.include_paths.locate(path_text, base_dir)
    if child_path is None:
        # Leave unresolved: the structure is preserved and the child is simply
        # not read. Recorded and warned about rather than passed over, because
        # nothing downstream can tell the resulting model from a complete one --
        # the keywords that file would have contributed are not missing, they
        # were never there to miss.
        deck.unresolved_includes.append(
            UnresolvedInclude(path_text=path_text, parent=parent.filename))
        logger.warning("*INCLUDE %r (in %s) could not be found on the include "
                       "search path; it is not read and the model is short of "
                       "whatever it holds", path_text, parent.filename)
        return
    resolved = child_path.resolve()
    if _ancestor_of(parent, resolved):
        # A cycle: the marker stays (so the structure round-trips) but the file is
        # not read a second time. Warned about rather than raised -- one bad
        # reference should not cost the whole model.
        logger.warning("*INCLUDE cycle: %s already open further up the include "
                       "chain; not read again", path_text)
        return
    child = IncludeFile(filename=path_text, resolved=resolved, parent=parent)
    deck.includes.add(child)
    keyword.child = child
    _parse(read_deck_text(child_path), deck, child, child_path.parent,
           keep, exclude, after_end)


def _finalize(deck: Deck) -> None:
    """Post-parse passes that need the whole deck (e.g. table/curve coupling)."""
    from ..keywords.define_table import couple_tables
    from ..keywords.hash_block import couple_hash_blocks
    from ..keywords.include import apply_include_transforms
    from ..keywords.vendor import couple_vendor_blocks

    # Transforms first: an ``*INCLUDE_TRANSFORM``'s IDNOFF/IDEOFF/... move the
    # included ids into the space the assembled model uses, and coupling matches
    # by id -- run the other way round, a ``*DEFINE_TABLE`` in an offset include
    # would be coupled to whichever curve happened to hold its pre-offset id.
    reading = deck.__dict__.pop("_reading", None)
    if reading is None:
        reading = deck.keywords
    # Colours whose *PART is in another file, matched by the ids as written --
    # before the transforms below move a part to its offset id.
    pending = deck.__dict__.pop("_part_colors", None)
    if pending:
        from ..keywords.part import assign_part_colors

        assign_part_colors(reading, pending)
    apply_include_transforms(deck)
    couple_tables(deck)
    couple_hash_blocks(reading)
    couple_vendor_blocks(reading)


def _build(text: str, *, filename: str, resolved: Path | None,
           base_dir: Path | None, keep=None, exclude=None, include_paths=None,
           after_end: str = "keep") -> Deck:
    """Assemble a :class:`Deck` from ``text`` under the active backend."""
    deck = Deck()
    # Seeded before the parse, so the caller's directories are searched ahead of
    # the ones the deck declares: passing include_paths= is pointing the reader at
    # where the files actually are, which is an override of what the deck claims.
    deck.include_paths = SearchPath(include_paths or ())
    deck.long, deck.i10 = _detect_format(text)
    master = IncludeFile(filename=filename, resolved=resolved, is_master=True)
    deck.includes = IncludeTree(master)
    deck._reading = []            # every keyword as met, for _finalize (see _note)
    with formats.format_mode(formats.deck_mode(deck.long, deck.i10)), \
            deck.layout_parameters():
        _parse(text, deck, master, base_dir, keep, exclude, after_end)
    _finalize(deck)
    _warn_unsupported(deck, filename)
    return deck


def _read(text: str, *, filename: str, resolved: Path | None,
          base_dir: Path | None, backend: str | None, keep=None, exclude=None,
          include_paths=None, after_end: str = "keep") -> Deck:
    """Build a Deck under the resolved backend, falling back to Python on failure.

    When the active backend is ``"rust"`` (and not ``rust:strict``) any error from
    the Rust read path -- an exception OR a Rust panic surfaced by PyO3 -- is
    caught and the read is retried under Python (§9 policy: rust by default, fall
    back to python if it fails). ``rust:strict`` and ``python`` never fall back.
    A fallback logs a warning so a silently diverging Rust path stays visible.

    An error about the *deck* rather than the backend (:data:`DECK_ERROR`) is not
    retried: the fallback is resilience for an unhandled Rust edge case, and a
    deck the shared keyword code refuses is refused just as firmly by Python --
    re-reading the whole file to raise it a second time, behind a warning naming
    Rust as the failure, only buries the one message that says what is wrong.
    """
    if after_end not in AFTER_END_MODES:
        raise ValueError(f"after_end must be one of {AFTER_END_MODES}, not {after_end!r}")
    with _backend.use(backend) as (name, strict):
        try:
            return _build(text, filename=filename, resolved=resolved,
                          base_dir=base_dir, keep=keep, exclude=exclude,
                          include_paths=include_paths, after_end=after_end)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 -- includes PyO3 PanicException
            if name != "rust" or strict or getattr(exc, DECK_ERROR, False):
                raise
            logger.warning(
                "rust parser failed on %s (%s); falling back to the python parser",
                filename, exc)
    with _backend.use("python"):
        return _build(text, filename=filename, resolved=resolved,
                      base_dir=base_dir, keep=keep, exclude=exclude,
                      include_paths=include_paths, after_end=after_end)


def read_string(text: str, *, backend: str | None = None, keywords=None,
                include_paths=None, after_end: str = "keep") -> Deck:
    """Parse keyword-deck text into a :class:`Deck`.

    ``*INCLUDE`` children have no base directory to resolve against, so they are
    followed only when there is a search path to find them on: ``include_paths``
    (an iterable of directories) or an ``*INCLUDE_PATH`` in the text itself. With
    neither -- the usual case -- the markers are kept and nothing is read; use
    :func:`read` or :func:`read_text` to follow includes properly. ``backend``
    selects the parser
    (``"python"`` / ``"rust"`` / ``"rust:strict"``); the default is resolved from
    :func:`HBMToolbox.DynaParser.set_backend` / the ``HBMTOOLBOX_BACKEND`` env var
    and is ``"rust"`` when the extension is built. Both
    backends produce an identical :class:`Deck`; a Rust failure transparently
    falls back to Python (unless ``backend="rust:strict"``).

    Examples
    --------
    >>> deck = read_string("*KEYWORD\\n*EM_CONTROL\\n         1\\n*END\\n")
    >>> [kw.name for kw in deck]              # electromagnetics is not modelled
    ['*KEYWORD', '*END']
    >>> deck.unsupported_names
    ['*EM_CONTROL']

    ``keywords`` optionally restricts *structured* parsing to the given keyword-name
    prefixes (e.g. ``{"*NODE", "*ELEMENT", "*PART"}``); every other keyword is kept
    raw (in ``deck.unsupported``) instead of being parsed into a typed object. This
    is a fast *partial* read for GUIs -- parse the mesh first, the rest later -- and
    is ``None`` (parse everything) for the normal monolithic read.

    ``after_end`` is what becomes of the blocks that follow an ``*END``, which
    LS-DYNA does not read: ``"keep"`` (default) keeps them verbatim, flagged
    ``after_end``, and writes them back after the ``*END``; ``"drop"`` discards
    them. LS-PrePost's ``*GROUP`` and the PRIMER tree keywords are read as usual
    either way. In a file read through ``*INCLUDE`` the ``*END`` ends that file
    only; the parent goes on after its ``*INCLUDE``.
    """
    return _read(text, filename="<string>", resolved=None, base_dir=None,
                 backend=backend, keep=_keyword_filter(keywords),
                 include_paths=include_paths, after_end=after_end)


def read(path: str | os.PathLike[str], *, backend: str | None = None,
         keywords=None, exclude=None, include_paths=None,
         after_end: str = "keep") -> Deck:
    """Read an LS-DYNA keyword file from ``path`` into a :class:`Deck`.

    Any ``*INCLUDE`` files are resolved relative to ``path`` and parsed too. One
    that is not there is looked for on the deck's search path -- the directories
    its ``*INCLUDE_PATH`` keywords declare, and the ``include_paths`` given here
    (an iterable of directories, searched first, for pointing the reader at a
    component library the deck names but cannot find). The path that was actually
    used is left on ``deck.include_paths``.
    ``backend`` selects the parser (see :func:`read_string`). ``keywords`` optionally
    restricts structured parsing to the given keyword-name prefixes for a fast
    partial read (see :func:`read_string`); the default ``None`` parses everything.

    ``exclude`` is an optional set/iterable of include-file names to skip: any
    ``*INCLUDE`` whose referenced file matches (by bare name or full path) is not
    read -- its ``*INCLUDE`` marker is still kept in the tree (so structured export
    re-emits the reference), but the file's keywords are left out of the deck. The
    match is by file name or the exact ``*INCLUDE`` path, so
    ``exclude={"boundary.k"}`` skips a reference to ``incl/boundary.k``.

    ``after_end`` (``"keep"`` / ``"drop"``) is what becomes of the blocks after a
    file's ``*END`` -- see :func:`read_string`.
    """
    path = Path(path)
    text = read_deck_text(path)
    return _read(text, filename=path.name, resolved=path.resolve(),
                 base_dir=path.parent, backend=backend,
                 keep=_keyword_filter(keywords), exclude=exclude,
                 include_paths=include_paths, after_end=after_end)


def read_text(text: str, *, base_dir: str | os.PathLike[str], filename: str = "<memory>",
              backend: str | None = None, keywords=None, exclude=None,
              include_paths=None, after_end: str = "keep") -> Deck:
    """Parse in-memory keyword-deck ``text``, following ``*INCLUDE`` under ``base_dir``.

    Like :func:`read_string`, but (like :func:`read`) resolves ``*INCLUDE``
    children -- against ``base_dir`` rather than a source file's own parent
    directory. Use this to parse a text buffer that was edited in memory (e.g. a
    substituted copy of a file's contents) without writing it to disk first.
    ``keywords`` / ``exclude`` / ``include_paths`` / ``after_end`` behave exactly
    as in :func:`read`.
    """
    return _read(text, filename=filename, resolved=None, base_dir=Path(base_dir),
                 backend=backend, keep=_keyword_filter(keywords), exclude=exclude,
                 include_paths=include_paths, after_end=after_end)
