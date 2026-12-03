"""Deck methods: include files and output: writing (flat, structured, one include),
moving keywords between files, reading or merging another deck in,
comparing decks.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from ...core.keyword import Keyword

if TYPE_CHECKING:
    from . import Deck


class FilesMixin:
    """Include files and output: writing (flat, structured, one include),
    moving keywords between files, reading or merging another deck in,
    comparing decks."""

    def write(self, path: str | os.PathLike[str], section_comments: bool = False,
              separators: bool = False, keep_unsupported: bool = True) -> None:
        """Write the deck to ``path`` flat (includes inlined), in canonical order.

        If ``section_comments`` is True, a ``$`` comment banner is written before
        each keyword section (parts, nodes, elements, ...). If ``separators`` is
        True, a single ``$`` comment line is written after each keyword block.
        Keywords this reader does not support are written back verbatim unless
        ``keep_unsupported`` is False (see :attr:`unsupported`).
        """
        from ...io.writer import write

        with self.layout_parameters():
            write(self, path, section_comments, separators, keep_unsupported)

    def write_string(self, section_comments: bool = False,
                     separators: bool = False, keep_unsupported: bool = True) -> str:
        """Return the deck serialised to a single (flat) string, canonical order.

        If ``section_comments`` is True, a ``$`` comment banner is written before
        each keyword section. If ``separators`` is True, a single ``$`` comment
        line is written after each keyword block. Unsupported keywords are kept,
        verbatim, unless ``keep_unsupported`` is False.
        """
        from ...io.writer import write_string

        with self.layout_parameters():
            return write_string(self, section_comments, separators, keep_unsupported)

    def rename_includes(self, rename) -> dict[str, str]:
        """Rename include files in place, rewriting the ``*INCLUDE`` references.

        ``rename`` is either a ``{old_filename: new_filename}`` mapping or a
        callable ``filename -> new_filename`` (return the same name, ``None`` or
        ``""`` to leave a file unchanged). Each renamed
        :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` gets its
        ``filename`` updated *and* every ``*INCLUDE`` / ``*INCLUDE_TRANSFORM``
        marker that points at it has its path rewritten to match, so the tree stays
        consistent. Returns the applied ``{old: new}`` mapping.
        """
        from ...keywords.include import IncludeKeyword, IncludeTransformKeyword

        if self.includes is None:
            raise ValueError("deck has no include tree")
        files = {f.filename: f for f in self.includes}

        if callable(rename):
            mapping = {name: rename(name) for name in files}
        else:
            mapping = dict(rename)
        mapping = {old: new for old, new in mapping.items() if new and new != old}
        if not mapping:
            return {}

        missing = [old for old in mapping if old not in files]
        if missing:
            raise KeyError(f"no include file named {missing[0]!r}")
        final = [mapping.get(f.filename, f.filename) for f in self.includes]
        if len(set(final)) != len(final):
            raise ValueError("rename would collapse two include files onto one name")

        renamed = set()
        for old, new in mapping.items():
            files[old].filename = new
            renamed.add(id(files[old]))
        self.includes.reindex()          # filenames changed -> refresh name index
        for inc_file in self.includes:
            for kw in inc_file.keywords:
                if isinstance(kw, (IncludeKeyword, IncludeTransformKeyword)) \
                        and kw.child is not None and id(kw.child) in renamed:
                    kw.set_path(kw.child.filename)
        return mapping

    def write_structured(self, out_dir: str | os.PathLike[str], rename=None,
                         keep_unsupported: bool = True) -> list:
        """Write each include file separately under ``out_dir`` (structure kept),
        and return each include file with the path it was written to.

        ``rename`` optionally renames include files as they are written (a
        ``{old: new}`` mapping or a ``filename -> new_filename`` callable); the
        parent ``*INCLUDE`` references are rewritten to match in the same step.
        This mutates the deck's include tree (see :meth:`rename_includes`).
        """
        from ...io.writer import write_structured

        if rename is not None:
            self.rename_includes(rename)
        with self.layout_parameters():
            return write_structured(self, out_dir, keep_unsupported=keep_unsupported)

    def write_in_place(self, includes=None, separators: bool = False,
                       keep_unsupported: bool = True) -> list:
        """Write include files back over the files they were read from.

        ``includes``: the
        :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` objects to
        write (default every one); the ``*INCLUDE`` tree on disk stays as it
        is. A file added since the read is written beside the master under its
        ``*INCLUDE`` name. Returns each file with the path written; see
        :func:`~HBMToolbox.DynaParser.io.writer.write_in_place`.

        >>> deck.write_in_place([inc for inc in deck.includes if inc.filename == "mesh.k"])
        ... # doctest: +SKIP
        """
        from ...io.writer import write_in_place

        with self.layout_parameters():
            return write_in_place(self, includes, separators=separators,
                                  keep_unsupported=keep_unsupported)

    def write_include(self, include, path: str | os.PathLike[str],
                      separators: bool = False, keep_unsupported: bool = True) -> None:
        """Write a single include file's keywords to ``path`` (canonical order).

        ``include`` is either an
        :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` from
        ``deck.includes`` or the ``filename`` of one. Only that file's keywords
        are written (not its children); use :meth:`write_structured` for the whole
        tree. The deck's LONG-format flag is applied, so one file saved on its own
        gets the same column widths as the whole tree.
        """
        from ...io import formats
        from ...io.writer import export_include
        from ..includes import IncludeFile

        if not isinstance(include, IncludeFile):
            if self.includes is None:
                raise ValueError("deck has no include tree")
            match = self.includes.by_name(include)
            if match is None:
                raise KeyError(f"no include file named {include!r}")
            include = match
        raw = ([kw for kw in self.unsupported if kw.source_include is include]
               if keep_unsupported else [])
        with self.layout_parameters():
            export_include(include, path, separators=separators,
                           mode=formats.deck_mode(self.long, self.i10), unsupported=raw)

    def compare(self, other: Deck, *, eps: float | None = None,
                rtol: float | None = None, atol: float = 0.0,
                zero_is_default: bool = False):
        """Compare this deck with ``other`` on the value level.

        Returns a :class:`~HBMToolbox.DynaParser.compare.ComparisonReport` --
        truthy only when ``status`` is ``"equal"``; ``"different"`` lists every
        added / removed / changed entry, ``"indeterminate"`` the blanks set to
        zero that nothing can interpret. Integers and text are compared exactly,
        node coordinates within ``eps`` (absolute) and every other real within
        ``abs(a - b) <= atol + rtol * max(abs(a), abs(b))``, so cosmetic
        reformatting on write does not count as a change. ``eps=0, rtol=0``
        compares exactly. ``None`` is the default of
        :func:`~HBMToolbox.DynaParser.compare.compare` (``DEFAULT_EPS``,
        ``DEFAULT_RTOL``). ``zero_is_default=True`` reads an explicit 0 as the
        field's known default (for decks from pre-processors that write every
        card as zeros); see :func:`~HBMToolbox.DynaParser.compare.compare`.
        """
        from ...compare import DEFAULT_EPS, DEFAULT_RTOL, compare

        return compare(self, other, eps=DEFAULT_EPS if eps is None else eps,
                       rtol=DEFAULT_RTOL if rtol is None else rtol, atol=atol,
                       zero_is_default=zero_is_default)

    def add_deck(self, other: Deck, include=None) -> list[Keyword]:
        """Append another deck's keywords to this one; return the added keywords.

        Every supported keyword of ``other`` is added (the ``*KEYWORD`` / ``*END``
        markers are skipped, so the merged deck keeps a single pair), and its
        unsupported keywords are carried over too. When this deck has an include
        tree the added keywords are attached to ``include`` (a file or its name),
        by default its master file, so they appear in both flat and structured
        export. Ids are not re-numbered -- de-duplicate or offset first if the
        decks share ids.
        """
        from ..labels import _resolve_include

        master = _resolve_include(self, include)
        if master is None and self.includes is not None:
            master = self.includes.master
        added: list[Keyword] = []
        for keyword in other.keywords:
            if keyword.name.upper() in ("*KEYWORD", "*END"):
                continue
            self.add(keyword)
            if master is not None:
                _file_into(keyword, master)
                master.keywords.append(keyword)
            added.append(keyword)
        for keyword in other.unsupported:
            self.add_unsupported(keyword)
            # The structured writer finds a verbatim keyword by its file
            # alone; still naming ``other``'s, it was in a flat export and in
            # no file of a structured one.
            if master is not None:
                keyword.source_include = master
        return added

    def merge(self, other: Deck, offsets="auto", *, step: int | None = None,
              strict: bool = True, include=None, widen: bool = False, plan=None):
        """Add ``other`` to this deck, moving its ids clear of this deck's first.

        :meth:`add_deck` with the renumbering it leaves to the caller: per id
        kind, ``other``'s own ids move by an offset that clears this deck's
        (``"auto"``, an int for every kind, or ``{kind: offset}``); references
        to ids ``other`` does not define are left as written and reported. A
        clash, an id that no longer fits its field, or (with ``strict``) an id
        that could not be moved refuses the merge with a
        :class:`~HBMToolbox.DynaParser.model.merge.MergeError` and leaves both
        decks as they were. ``other`` is consumed. Returns a
        :class:`~HBMToolbox.DynaParser.model.merge.MergeReport`; see
        :func:`~HBMToolbox.DynaParser.model.merge.merge_decks`. ``include`` is
        the file ``other``'s keywords go into (the master by default); an
        automatic offset lands each kind inside that file's label range.

        ``other``'s model-wide cards (``*TITLE``, ``*CONTROL_``, the global
        ``*DATABASE_`` cards) give way to this deck's own, and a ``*PARAMETER``
        defined in both must agree; ``widen=True`` lets ids that do not fit
        8 digits switch this deck to ``*KEYWORD I10=Y``; ``plan`` applies a
        :meth:`plan_merge` result. All in the report.
        """
        from ..merge import merge_decks

        return merge_decks(self, other, offsets, step=step, strict=strict,
                           include=include, widen=widen, plan=plan)

    def plan_merge(self, other: Deck, offsets="auto", *, step: int | None = None,
                   strict: bool = True, include=None, widen: bool = False):
        """What :meth:`merge` would do with ``other``, changing neither deck.

        The same offsets and checks, returned as the
        :class:`~HBMToolbox.DynaParser.model.merge.MergeReport` a merge returns:
        per id kind the source range, the offset and the new range, the clashes,
        the ids that overflow (and whether I10 would hold them), the cards
        dropped, the "all parts" places that will span both models. See
        :func:`~HBMToolbox.DynaParser.model.merge.plan_merge`.
        """
        from ..merge import plan_merge

        return plan_merge(self, other, offsets, step=step, strict=strict,
                          include=include, widen=widen)

    def add_from_file(self, path, *, backend: str | None = None,
                      exclude=None) -> list[Keyword]:
        """Read ``path`` (following its ``*INCLUDE`` files) and add its keywords here.

        A convenience over :func:`HBMToolbox.DynaParser.read` +
        :meth:`add_deck`: the other file is parsed into a temporary deck and its
        keywords are appended to this one (returned). ``backend`` selects the
        parser and ``exclude`` skips named include files (see
        :func:`HBMToolbox.DynaParser.read`). Ids are not re-numbered.

        A relative ``path`` is resolved against this deck's own :attr:`base_dir`
        (the folder its master file was read from), not the process working
        directory; a deck with no file provenance falls back to the cwd.
        """
        from pathlib import Path

        from ...io.reader import read

        path = Path(path)
        base = self.base_dir
        if base is not None and not path.is_absolute():
            path = base / path
        other = read(path, backend=backend, exclude=exclude)
        return self.add_deck(other)

    @property
    def base_dir(self):
        """The directory the master file was read from, or ``None``.

        This is the deck's own base directory -- the folder holding the master
        ``.k`` file, against which ``*INCLUDE`` and :meth:`add_from_file` relative
        paths resolve. ``None`` for a deck built from a string or from scratch
        (no file provenance), in which case relative paths fall back to the
        process working directory.
        """
        master = self.includes.master if self.includes is not None else None
        resolved = getattr(master, "resolved", None) if master is not None else None
        return resolved.parent if resolved is not None else None

    def move(self, keyword: Keyword, target, *, into_range: bool = False):
        """Move ``keyword`` to the ``target`` include file, updating provenance.

        Its ids stay as they are -- unless ``into_range``: then the ones outside
        ``target``'s label range get new ones inside it, references following,
        and the :class:`~.labels.RangeRenumbering` is returned (``None`` without).
        :func:`~.labels.ids_outside` says beforehand which ids a move would
        leave outside the range.

        ``source_include`` alone does not decide this: a keyword produced by
        :func:`copy.deepcopy` shares the original's include reference without being
        in that file's list (see ``Keyword.__deepcopy__``), so a copy may name
        ``target`` as its source and still need appending. Membership is therefore
        asked of the file itself -- O(1) via its own index.
        """
        source = keyword.source_include
        if source is not None and source is not target:
            source.discard(keyword)
        target.append(keyword)
        if source is not target:
            _file_into(keyword, target)
        if into_range:
            return self.renumber_into_range([keyword], target)
        return None

    @staticmethod
    def row_movable(keyword: Keyword) -> bool:
        """Whether one row of ``keyword`` (a ``*NODE`` or ``*ELEMENT_*`` block)
        can be moved on its own by :meth:`move_row`: not one carrying a card per
        row besides its table (a shell's ``THICKNESS``) or a transform's
        snapshot of the original coordinates."""
        return (getattr(keyword, "table", None) is not None
                and getattr(keyword, "thickness", None) is None
                and getattr(keyword, "original_coords", None) is None)

    def move_row(self, keyword: Keyword, row: int, target) -> Keyword:
        """Move row ``row`` of the bulk keyword ``keyword`` (a ``*NODE`` or
        ``*ELEMENT_*`` block) to the ``target`` include file; the block it is in
        there is returned.

        A row is not a keyword, so it cannot simply be re-parented: it is
        appended to the block of the same kind already in ``target`` (or a new
        one), and dropped from this block -- which is removed when that was its
        last row. Its id stays as it is; :meth:`renumber_into_range` brings it
        into ``target``'s label range if wanted.

        Raises ``ValueError`` for a keyword :meth:`row_movable` refuses, a row
        out of range, or ``target`` being the file the keyword is in already.
        """
        import numpy as np

        from ...core.table import TableBody

        if not self.row_movable(keyword):
            raise ValueError(f"a row of this {keyword.name} cannot be moved on its own")
        n_rows = len(keyword.table)
        if not 0 <= row < n_rows:
            raise ValueError(f"row {row} out of range: {keyword.name} has {n_rows}")
        if getattr(keyword, "source_include", None) is target:
            raise ValueError(f"the {keyword.name} is in that file already")
        fields = keyword.table.fields
        moved = {f.name: [keyword.table.columns[f.name][row]] for f in fields}
        dest = next((k for k in self.keywords
                     if type(k) is type(keyword) and k.name == keyword.name
                     and getattr(k, "source_include", None) is target), None)
        if dest is None:
            dest = type(keyword)(keyword.name, TableBody.from_columns(fields, moved))
            self.add(dest)
            self.move(dest, target)
        else:
            dest.table = dest.table.appended(moved)
        if n_rows == 1:                               # that row was all it held
            self.remove(keyword)
        else:
            keyword.table = TableBody.from_columns(
                fields, {f.name: np.delete(keyword.table.columns[f.name], row)
                         for f in fields})
        self.invalidate_graph()                        # the tables changed in place
        return dest

    def get_file_of_keyword(self, keyword: Keyword):
        """The include file a keyword belongs to, or ``None`` if untracked.

        Returns the
        :class:`~HBMToolbox.DynaParser.model.includes.IncludeFile` recorded on the
        keyword when the deck was read (``keyword.source_include``); its
        ``.filename`` is the file name. ``None`` for a keyword added to a deck that
        was not read from a file, or one not yet assigned to a file.
        """
        return getattr(keyword, "source_include", None)

    def _create_include_file(self, filename: str):
        """Register a new include file and reference it with an ``*INCLUDE`` marker."""
        from ...keywords.include import IncludeKeyword
        from ..includes import IncludeFile

        master = self.includes.master
        new_file = IncludeFile(filename=filename, parent=master)
        self.includes.add(new_file)
        marker = IncludeKeyword("*INCLUDE", filename)
        marker.child = new_file
        marker.source_include = master
        master.keywords.append(marker)
        return new_file

    def add_keyword_to_file(self, keyword: Keyword, filename: str,
                            create: bool = True):
        """Add ``keyword`` to the include file named ``filename``.

        The keyword is added to the deck (if not already present) and its
        provenance is set to ``filename``, so :meth:`write_structured` writes it
        into that file. When ``filename`` is not an existing include file and
        ``create`` is true (the default), a new include file is created and
        referenced by an ``*INCLUDE`` marker in the master; with ``create=False``
        an unknown name raises ``KeyError``. Returns the target ``IncludeFile``.
        """
        if self.includes is None:
            raise ValueError(
                "deck has no include tree; read the model from a file first")
        target = self.includes.by_name(filename)
        if target is None:
            if not create:
                raise KeyError(f"no include file named {filename!r}")
            target = self._create_include_file(filename)

        if not self.contains(keyword):
            self.add(keyword)
        self.move(keyword, target)
        return target


def _file_into(keyword: Keyword, include_file) -> None:
    """Record ``keyword`` as ``include_file``'s, in that file's frame.

    The ids need nothing: the deck holds the assembled model's, and the
    writer takes each file's own offsets off them (``export_include``). A
    ``*NODE`` block's coordinates are another matter -- the block carries the
    transform it was read under, and is written back through it -- so it is
    told which transform it is under now (:meth:`NodeKeyword.adopt_frame`).
    """
    from ...keywords.node import NodeKeyword

    keyword.source_include = include_file
    if isinstance(keyword, NodeKeyword):
        frame = getattr(include_file, "frame", None)
        keyword.adopt_frame(None if frame is None else frame.matrix)
