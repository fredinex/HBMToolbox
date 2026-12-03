"""Include-file structure of a model.

A model may be split across files via ``*INCLUDE``. On read, each keyword
records which :class:`IncludeFile` it came from (``keyword.source_include``), and
the files form an :class:`IncludeTree` rooted at the master deck. This lets the
writer either re-emit the structure (``write_structured``) or inline everything
into one file (``write_flat``), and lets keywords be moved between files.

:class:`Frame` is what an ``*INCLUDE_TRANSFORM`` does to the file below it -- id
offsets, a geometry transform, unit factors -- composed down the chain, so every
file carries the *total* transform between what stands in it and what the
assembled model holds (``include_file.frame``).

:class:`SearchPath` is the other half of *finding* those files: the directories
a deck's ``*INCLUDE_PATH`` keywords declare, in which an ``*INCLUDE`` that is not
beside its parent is looked for. When that search comes up empty the marker is
kept and the file is simply not read, which leaves the model short of whatever
stood in it -- so the miss is recorded as an :class:`UnresolvedInclude` on the
deck rather than passed over.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, eq=False)
class Frame:
    """The total transform between a file's own contents and the assembled model.

    An ``*INCLUDE_TRANSFORM`` states three things about the file it pulls in: its
    ids are offset (IDNOFF / IDEOFF / ...), its geometry is moved by a
    ``*DEFINE_TRANSFORMATION``, and its numbers are in other units (FCTMAS /
    FCTLEN / FCTTIM). A file nested below another inherits its parent's frame as
    well -- a plain ``*INCLUDE`` inside a transformed one is transformed too, and
    a transform inside a transform applies both -- so the frame a file actually
    sits in is its own composed with every one above it (:meth:`compose`).

    That composition is why this is one object rather than three fields on the
    keyword: the reader applies a file's *composed* frame to that file's own
    keywords once, and the per-file writer undoes it once, which is what makes a
    nested transform come out right in both directions.

    Attributes
    ----------
    offsets : dict
        ``{idnoff: n, ideoff: n, ...}`` -- the id offsets in force, summed down
        the chain. The mapping from these fields onto the id *kinds* they move
        lives with the keyword that declares them
        (:data:`~HBMToolbox.DynaParser.keywords.include.OFFSET_KINDS`).
    matrix : numpy.ndarray or None
        The composed 4x4 affine applied to the file's nodes, or ``None``.
    factors : dict
        ``{fctmas: f, fctlen: f, fcttim: f}`` -- the unit factors in force,
        multiplied down the chain. Recorded, not applied: LS-DYNA scales the
        file on the way in, and a partly-applied conversion would leave the
        model silently inconsistent rather than uniformly in the child's units,
        so the whole of it is left to
        :func:`~HBMToolbox.Tools.units.convert.convert_deck` and the factors are
        surfaced by :meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate`.

        These three and no others. ``*INCLUDE_TRANSFORM`` also carries FCTTEM,
        which is not a factor but the *name* of a temperature conversion
        (``FtoC``), and INCOUT1, which is an output flag -- neither composes by
        multiplication, and holding them here meant two nested transforms
        multiplied one string by another.
    """

    offsets: dict = field(default_factory=dict)
    matrix: object | None = None
    factors: dict = field(default_factory=dict)

    #: The unit factors, in the order they sit on the card. A blank or zero one
    #: means "not converted", which is a factor of 1.
    FACTOR_FIELDS = ("fctmas", "fcttim", "fctlen")

    @property
    def is_identity(self) -> bool:
        """Whether this frame changes nothing (the usual case: a plain include)."""
        return (self.matrix is None
                and not any(self.offsets.values())
                and not self.has_unit_factors)

    @property
    def has_unit_factors(self) -> bool:
        """Whether any unit factor is set to something other than 1."""
        return any(self.factors.get(name) not in (None, 0.0, 1.0)
                   for name in self.FACTOR_FIELDS)

    def compose(self, inner: Frame) -> Frame:
        """This frame with ``inner`` -- the frame of a file *nested inside* it.

        Offsets add (an id offset by the inner card is offset again by the outer
        one), the geometry transforms multiply outside-in (``self @ inner``: the
        inner transform places the file within its parent, the outer one places
        the parent), and the unit factors multiply.

        Examples
        --------
        >>> outer = Frame(offsets={"idnoff": 1000})
        >>> outer.compose(Frame(offsets={"idnoff": 7, "ideoff": 3})).offsets
        {'idnoff': 1007, 'ideoff': 3}
        """
        offsets = dict(self.offsets)
        for name, value in inner.offsets.items():
            offsets[name] = offsets.get(name, 0) + value
        if self.matrix is None:
            matrix = inner.matrix
        elif inner.matrix is None:
            matrix = self.matrix
        else:
            matrix = self.matrix @ inner.matrix
        factors = dict(self.factors)
        for name, value in inner.factors.items():
            if value in (None, 0.0):
                continue
            outer = factors.get(name)
            factors[name] = value if outer in (None, 0.0) else outer * value
        return Frame(offsets, matrix, factors)


@dataclass
class IncludeFile:
    """One physical file in the model.

    Appending to and removing from ``keywords`` directly is supported (the reader
    does it); :meth:`contains` notices and rebuilds its index. Replacing an entry
    *in place* is the one mutation it cannot see, since the list length does not
    change -- call :meth:`invalidate` after doing that, or go through
    :meth:`Deck.replace`.

    Attributes
    ----------
    filename : str
        The name used to reference the file (and to write it under).
    resolved : Path or None
        The absolute path it was read from (``None`` for string-built decks).
    parent : IncludeFile or None
        The file whose ``*INCLUDE`` referenced this one (``None`` for the master).
    keywords : list
        The keywords physically in this file, in read order. Includes the
        ``*INCLUDE`` markers that point to child files.
    is_master : bool
        Whether this is the root (master) file.
    frame : Frame
        The total ``*INCLUDE_TRANSFORM`` transform this file sits under -- its
        own and every one above it (see :class:`Frame`). Identity for the master
        and for any file no transform reaches. Filled in by
        :func:`~HBMToolbox.DynaParser.keywords.include.apply_include_transforms`
        after the whole tree is read; the per-file writer undoes its id offsets
        again so the file is written as it stands, not as the model holds it.
    preamble : list of str
        The file's leading lines before its first keyword -- in practice a ``$``
        comment header (provenance, units, a preprocessor stamp). Kept per file
        so a structured export writes each one back where it was; the master's
        preamble lives on the :class:`~HBMToolbox.DynaParser.model.deck.Deck`
        instead, since that is what a flat export emits.
    source_order : list (read-only property)
        Every keyword as the reader met it in this file, in file order: supported
        ones, verbatim blocks, ``*INCLUDE`` lines, the ``*KEYWORD`` / ``*END``
        markers. A snapshot of the read -- not updated by edits, except that a
        keyword removed from the file drops out (so it is not kept alive).
    """

    filename: str
    resolved: Path | None = None
    parent: IncludeFile | None = None
    keywords: list = field(default_factory=list)
    is_master: bool = False
    preamble: list[str] = field(default_factory=list)
    frame: Frame = field(default_factory=Frame)

    def __post_init__(self) -> None:
        #: The read order behind :attr:`source_order`; a keyword removed since
        #: leaves ``None`` in its slot (see :meth:`discard`).
        self._order: list = []
        #: ``{id(kw): slot}`` over ``_order`` and ``{id(anchor): [verbatim
        #: blocks]}``, built on demand and valid only for the list whose id is in
        #: ``_order_key``. They make :meth:`discard` O(1): a scan of ``_order`` per
        #: removal made remove_parts of a few thousand parts quadratic.
        self._slots: dict[int, int] | None = None
        self._anchored: dict[int, list] | None = None
        self._order_key: int = 0
        #: The last deck keyword the reader met here (reader bookkeeping): what
        #: a verbatim block that follows is anchored to.
        self._anchor = None
        #: ``{id(kw): kw}`` over ``keywords``, built on demand by :meth:`contains`
        #: and rebuilt whenever the list length no longer matches ``_index_len``.
        #: A scan of ``keywords`` per membership test makes moving many keywords
        #: into one file quadratic, which a large model does hit.
        self._index: dict[int, object] | None = None
        self._index_len: int = -1

    def __getstate__(self) -> dict:
        # The indexes are keyed by id(): a copy (deepcopy, pickle) would carry the
        # original's ids, so it is sent without them and builds its own.
        state = self.__dict__.copy()
        state.update(_index=None, _index_len=-1, _slots=None, _anchored=None, _order_key=0)
        return state

    def invalidate(self) -> None:
        """Drop the membership index (call after replacing entries in place).

        The read-order indexes stay: they cover ``_order``, not ``keywords``, a
        copy builds its own (:meth:`__getstate__`, ``_order_key``), and
        :meth:`replace_in_order` keeps them in step -- dropping them here made
        every :meth:`Deck.replace` rebuild them over the whole file.
        """
        self._index = None
        self._index_len = -1

    @property
    def source_order(self) -> list:
        """Every keyword as the reader met it in this file, in file order.

        Supported ones, verbatim blocks, ``*INCLUDE`` lines and the ``*KEYWORD`` /
        ``*END`` markers. A snapshot of the read -- not updated by edits, except
        that a removed keyword drops out and a replacement takes its place -- and
        empty for a file made since. A new list per access: change the file
        through the deck, not through this.
        """
        return [kw for kw in self._order if kw is not None]

    def record(self, keyword) -> None:
        """Log ``keyword`` as the next one the reader met (reader bookkeeping)."""
        self._order.append(keyword)
        if self._slots is not None and self._order_key == id(self._order):
            self._slots[id(keyword)] = len(self._order) - 1
            anchor = getattr(keyword, "anchor", None)
            if anchor is not None:
                self._anchored.setdefault(id(anchor), []).append(keyword)

    def _order_index(self) -> tuple[dict[int, int], dict[int, list]]:
        """The slot and anchor indexes over ``_order``, built when missing or
        when they belong to another list (a copy's), never trusted by length."""
        if self._slots is None or self._anchored is None \
                or self._order_key != id(self._order):
            slots: dict[int, int] = {}
            anchored: dict[int, list] = {}
            for i, kw in enumerate(self._order):
                if kw is None:
                    continue
                slots[id(kw)] = i
                anchor = getattr(kw, "anchor", None)
                if anchor is not None:
                    anchored.setdefault(id(anchor), []).append(kw)
            self._slots, self._anchored = slots, anchored
            self._order_key = id(self._order)
        return self._slots, self._anchored

    def swap(self, old, new) -> None:
        """Put ``new`` in ``old``'s place (:meth:`Deck.replace`): in
        :attr:`keywords`, in the membership index and in :attr:`source_order`.

        The index is patched rather than dropped: rebuilt over the whole file on
        the next :meth:`contains`, it made replacing every keyword of a file
        quadratic.
        """
        self.keywords[self.keywords.index(old)] = new
        if self._index is not None and self._index_len == len(self.keywords):
            self._index.pop(id(old), None)
            self._index[id(new)] = new
        else:
            self.invalidate()
        self.replace_in_order(old, new)

    def replace_in_order(self, old, new) -> None:
        """Put ``new`` where ``old`` stands in :attr:`source_order`, and anchor
        the verbatim blocks that followed ``old`` to it (:meth:`Deck.replace`)."""
        slots, anchored = self._order_index()
        slot = slots.pop(id(old), None)
        if slot is not None:
            self._order[slot] = new
            slots[id(new)] = slot
        blocks = anchored.pop(id(old), None)
        if blocks:
            for block in blocks:
                block.anchor = new
            anchored.setdefault(id(new), []).extend(blocks)

    def contains(self, keyword) -> bool:
        """Whether ``keyword`` is in this file, by identity and in O(1)."""
        if self._index is None or self._index_len != len(self.keywords):
            self._index = {id(kw): kw for kw in self.keywords}
            self._index_len = len(self.keywords)
        return id(keyword) in self._index

    def append(self, keyword) -> None:
        """Append ``keyword`` unless it is already here; keeps the index in step."""
        if self.contains(keyword):
            return
        self.keywords.append(keyword)
        self._index[id(keyword)] = keyword
        self._index_len += 1

    def discard(self, keyword) -> None:
        """Remove ``keyword`` if present; keeps the index in step.

        It also leaves :attr:`source_order`, and a verbatim block anchored to it
        loses that anchor (and is written where an anchor that is gone puts it):
        both held it, and a removed element block would otherwise stay in memory
        as long as the deck does. A verbatim block is in the read order but not
        in :attr:`keywords`; it leaves the read order all the same.
        """
        if self.contains(keyword):
            self.keywords.remove(keyword)
            del self._index[id(keyword)]
            self._index_len -= 1
        if self._order:
            slots, anchored = self._order_index()
            slot = slots.pop(id(keyword), None)
            if slot is not None:
                self._order[slot] = None
            for block in anchored.pop(id(keyword), ()):
                block.anchor = None
            # a verbatim block itself: its anchor's list holds it too
            anchor = getattr(keyword, "anchor", None)
            followers = anchored.get(id(anchor)) if anchor is not None else None
            if followers:
                anchored[id(anchor)] = [b for b in followers if b is not keyword]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"IncludeFile({self.filename!r}, keywords={len(self.keywords)})"


@dataclass(frozen=True)
class UnitTransformedInclude:
    """An ``*INCLUDE_TRANSFORM`` whose unit factors are not applied.

    FCTMAS / FCTTIM / FCTLEN are LS-DYNA's own unit conversion: they say the
    file behind the marker is written in some other system and is to be scaled
    on the way in. This library does not scale it. Applying the factors would
    mean knowing each field's *dimension*, and doing that for only the fields
    whose dimension is established would leave the model silently inconsistent
    -- part of it converted, part not -- which is worse than a model that is
    uniformly in the child's units and says so.

    So the numbers stand as the file wrote them, and the discrepancy is reported
    here instead. The conversion itself belongs to
    :func:`~HBMToolbox.Tools.units.convert.convert_deck`, which knows the
    dimensions and reports what it could not classify.

    Attributes
    ----------
    path_text : str
        The file the marker names.
    parent : str
        The include file the marker stands in.
    factors : dict
        Only the factors actually in force, by their card names -- so the
        report says *how* far off the file is, not merely that it is. FCTTEM
        appears here when set: it is a named temperature conversion rather than
        a factor, and it is no more applied than the other three.
    """

    path_text: str
    parent: str
    factors: dict


@dataclass(frozen=True)
class UnresolvedInclude:
    """An ``*INCLUDE`` whose file could not be found, and the file asking for it.

    Not an error the reader can act on: LS-DYNA resolves include paths against
    the directories *it* is run from, so a deck that is incomplete here may well
    be complete on the machine that solves it. What would be wrong is to let
    that possibility hide the other case -- a genuinely missing file -- behind a
    deck that reads without complaint. So the marker keeps its place in the tree
    (the structure still round-trips), the child is not read, and the miss is
    recorded here and surfaced by
    :meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate`, which answers
    ``complete`` over it.

    Attributes
    ----------
    path_text : str
        The path exactly as the ``*INCLUDE`` wrote it -- not a resolved one,
        since resolving is what failed.
    parent : str
        The filename of the include file the marker stands in, so a miss deep
        in a tree names where to look for it.
    """

    path_text: str
    parent: str


class IncludeTree:
    """The collection of :class:`IncludeFile` objects rooted at the master."""

    def __init__(self, master: IncludeFile) -> None:
        self.master = master
        self.files: list[IncludeFile] = [master]
        #: ``{filename: IncludeFile}`` index, so a lookup by name is O(1) instead
        #: of a linear scan of ``files``. First registration wins on a duplicate
        #: name (matching the old ``next(...)`` scan). Rebuilt by :meth:`reindex`
        #: after a rename changes a file's ``filename``.
        self._by_name: dict[str, IncludeFile] = {master.filename: master}

    def add(self, include_file: IncludeFile) -> None:
        """Register an include file with the tree."""
        self.files.append(include_file)
        self._by_name.setdefault(include_file.filename, include_file)

    def by_name(self, filename: str) -> IncludeFile | None:
        """The registered include file named ``filename`` (O(1)), or ``None``."""
        return self._by_name.get(filename)

    def reindex(self) -> None:
        """Rebuild the name index after files were renamed in place."""
        index: dict[str, IncludeFile] = {}
        for inc in self.files:
            index.setdefault(inc.filename, inc)
        self._by_name = index

    def __iter__(self) -> Iterator[IncludeFile]:
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)


class SearchPath:
    """Where the reader looks for an ``*INCLUDE`` that is not beside its parent.

    This is LS-DYNA's ``*INCLUDE_PATH``: a file an ``*INCLUDE`` names but the
    solver cannot open where it stands is looked for in each declared directory,
    in the order the directories were declared. It is what lets a deck reference
    a shared component library -- a dummy, a barrier, a seat -- by bare name
    instead of by a path that only exists on the machine the deck was built on.

    A deck's path is on :attr:`~HBMToolbox.DynaParser.model.deck.Deck.include_paths`
    and is filled in as the deck is read: directories passed to
    :func:`~HBMToolbox.DynaParser.read` come first (a caller pointing the reader
    at where the files actually are is overriding the deck), then every
    ``*INCLUDE_PATH`` the deck declares, in read order. Reading it back afterwards
    says where the model was assembled from.

    Order matters and duplicates do not: a directory already on the path is not
    added again, so re-declaring one in three include files does not make the
    search three times as long.

    Examples
    --------
    >>> path = SearchPath(["/lib/dummies", "/lib/barriers", "/lib/dummies"])
    >>> [str(p) for p in path]
    ['/lib/dummies', '/lib/barriers']
    >>> len(path)
    2
    """

    def __init__(self, directories=()) -> None:
        #: The directories to search, in search order.
        self.directories: list[Path] = []
        self.extend(directories)

    def add(self, directory) -> bool:
        """Append ``directory`` to the path unless it is already on it.

        Returns whether it was added, so a caller can tell a new directory from
        one the deck had already declared.
        """
        path = Path(directory)
        if path in self.directories:
            return False
        self.directories.append(path)
        return True

    def extend(self, directories) -> None:
        """Append each of ``directories``, skipping the ones already on the path."""
        for directory in directories:
            self.add(directory)

    def locate(self, path_text: str, base_dir: Path | None = None) -> Path | None:
        """The file ``path_text`` refers to, or ``None`` when it is nowhere.

        Looked for beside the including file first (``base_dir``), then in each
        directory of the path in turn -- the reader's equivalent of LS-DYNA
        trying the working directory before the ``*INCLUDE_PATH`` entries.

        An **absolute** ``path_text`` is only ever tried as it stands: joining it
        onto a search directory yields the same absolute path again, and matching
        it by bare file name instead would silently bind ``/scratch/mesh.k`` to a
        different ``mesh.k`` that happens to be on the path. A deck that carries
        absolute includes from another machine therefore still needs them edited
        (:meth:`~HBMToolbox.DynaParser.keywords.include.IncludeKeyword.set_path`);
        the search path cannot rescue it, and pretending otherwise would be worse
        than leaving the include unresolved.

        A name written with Windows separators (``_env\\01_Table.k``) is tried
        as written first and then with ``/`` -- on Linux a backslash is a
        character of the file name, and a deck made on Windows means a
        separator by it.
        """
        name = path_text.strip()
        if not name:
            return None
        for candidate in _spellings(name):
            if candidate.is_absolute():
                if candidate.is_file():
                    return candidate
                continue
            if base_dir is not None:
                beside = base_dir / candidate
                if beside.is_file():
                    return beside
            for directory in self.directories:
                target = directory / candidate
                if target.is_file():
                    return target
        return None

    def __iter__(self) -> Iterator[Path]:
        return iter(self.directories)

    def __len__(self) -> int:
        return len(self.directories)

    def __bool__(self) -> bool:
        return bool(self.directories)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"SearchPath({[str(p) for p in self.directories]!r})"


def _spellings(name: str) -> list[Path]:
    """``name`` as written, then with ``\\`` as ``/`` when that differs and this
    system's separator is ``/`` (on Windows ``Path`` reads both already)."""
    import os

    out = [Path(name)]
    if "\\" in name and os.sep == "/":
        out.append(Path(name.replace("\\", "/")))
    return out


def portable_path(path: Path) -> Path:
    """``path``, or its Windows spelling read with ``/`` when only that one is
    a directory here: ``*INCLUDE_PATH_RELATIVE`` entries like ``.\\_env`` from
    a deck made on Windows.

    >>> portable_path(Path("no/such/dir")) == Path("no/such/dir")
    True
    """
    text = str(path)
    if "\\" not in text or path.is_dir():
        return path
    other = _spellings(text)[-1]
    return other if other.is_dir() else path
