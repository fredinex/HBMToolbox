"""The ``*INCLUDE`` keyword family.

``*INCLUDE`` and ``*INCLUDE_TRANSFORM`` are modelled fully: the reader resolves
and parses their child files, and each marker carries the referenced path.
``*INCLUDE_TRANSFORM`` additionally carries id offsets, unit factors and a
``TRANID`` referencing a
:class:`~HBMToolbox.DynaParser.keywords.define.DefineTransformationKeyword`;
after the deck is parsed, :func:`apply_include_transforms` puts every included
file in the :class:`~HBMToolbox.DynaParser.model.includes.Frame` its transforms
give it -- the geometry transform (translation / rotation) applied to its nodes,
and the IDNOFF / IDEOFF / ... offsets applied to its ids, so the deck holds the
ids the assembled model has. :data:`OFFSET_KINDS` is the table saying which
IDxOFF field moves which kind of id. Unit factors are recorded but still not
applied.
``*INCLUDE_PATH`` declares the directories an ``*INCLUDE`` that is not beside
its parent is searched for in; the reader collects them onto the deck's
:class:`~HBMToolbox.DynaParser.model.includes.SearchPath`.
"""

from __future__ import annotations

import warnings
from collections import Counter
from types import MappingProxyType

import numpy as np

from ..core.card import Card
from ..core.field import Field, ParameterRef
from ..core.generic import RawBlockKeyword
from ..core.keyword import Keyword
from ..core.registry import register
from ..model import ids
from ..model.ids import IdRemapReport, offset, remap_ids
from ..model.includes import Frame, UnitTransformedInclude
from .define import DefineTransformationKeyword
from .node import NodeKeyword


@register
class IncludeKeyword(Keyword):
    """``*INCLUDE`` -- pull another keyword file into the model.

    Attributes
    ----------
    path_text : str
        The referenced file path (the line following ``*INCLUDE``).
    child : IncludeFile or None
        The included file once resolved by the reader.
    extra : list of str
        Any further lines in the block (comments/blanks), preserved verbatim.
    """
    #: Lines after the path, kept as text.
    compare_collections = {"extra": "position"}

    keyword = "*INCLUDE"

    def __init__(self, name: str, path_text: str, extra: list[str] | None = None) -> None:
        super().__init__(name)
        self.path_text = path_text
        self.extra = list(extra or [])
        self.child = None

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> IncludeKeyword:
        path_text = ""
        extra: list[str] = []
        for line in body_lines:
            if path_text == "" and line.strip() and not line.lstrip().startswith("$"):
                path_text = line.rstrip()
            else:
                extra.append(line)
        return cls(name, path_text, extra)

    def set_path(self, new_path: str) -> None:
        """Rewrite the referenced file path."""
        self.path_text = new_path

    def write(self) -> list[str]:
        return [self.name, self.path_text, *self.extra]


@register
class IncludePathKeyword(RawBlockKeyword):
    """``*INCLUDE_PATH`` -- directories to search for included files.

    Each non-comment body line is one directory. A file an ``*INCLUDE`` names
    but that is not beside its parent is looked for in these, in the order they
    are declared; the reader collects them onto the deck's
    :class:`~HBMToolbox.DynaParser.model.includes.SearchPath` as it reads.

    The block is kept verbatim and written back unchanged -- the directories are
    read off it (:meth:`directories`), never rewritten -- so a deck round-trips
    with its search path intact whether or not the files were found.

    ``_RELATIVE`` is LS-DYNA's option for directories given relative to the input
    file rather than to the working directory the solver was started in. The
    reader has no working directory to speak of: it resolves every relative
    entry, option or not, against the directory of the file that declared it,
    which is the only anchor that makes a split model portable. The two forms
    therefore behave identically here, and :attr:`relative` says which was
    written so the distinction survives the round trip.

    Attributes
    ----------
    relative : bool
        Whether the ``_RELATIVE`` option was used.
    paths : list of str
        The declared directories as written, comments and blank lines dropped.
    """

    keyword = "*INCLUDE_PATH"
    OPTIONS = ("_RELATIVE",)

    @property
    def relative(self) -> bool:
        """Whether this is ``*INCLUDE_PATH_RELATIVE``."""
        return self.name.upper().endswith("_RELATIVE")

    @property
    def paths(self) -> list[str]:
        """The declared directories, as written."""
        return [line.strip() for line in self.body_lines
                if line.strip() and not line.lstrip().startswith("$")]

    def directories(self, base_dir=None) -> list:
        """The declared directories as :class:`~pathlib.Path`, ready to search.

        A relative entry is resolved against ``base_dir`` -- the directory of the
        file this keyword was read from -- and an absolute one is taken as it
        stands. With ``base_dir=None`` (a deck built from a string, which has no
        file to be relative to) the relative entries are returned unchanged, and
        so end up resolved against the process working directory when searched.
        A Windows entry (``.\\_env``) is read with ``/`` on a system that has no
        such directory as written (:func:`~HBMToolbox.DynaParser.model.includes.portable_path`).
        """
        from pathlib import Path

        from ..model.includes import portable_path

        out = []
        for text in self.paths:
            path = Path(text)
            if not path.is_absolute() and base_dir is not None:
                path = Path(base_dir) / path
            out.append(portable_path(path))
        return out


#: Position (0 = filename) of each card among the block's non-comment lines,
#: per LS-DYNA's fixed order. Card 2 holds IDROFF, PREFIX and SUFFIX.
_OFFSETS, _PREFIX_SUFFIX, _FACTORS, _TRANID = 1, 2, 3, 4

_OFFSET_FIELDS = ("idnoff", "ideoff", "idpoff", "idmoff", "idsoff", "idfoff",
                  "iddoff", "idroff")
#: Card 2b.1 holds the first seven; IDROFF is on card 2b.2, with PREFIX / SUFFIX.
_OFFSET_CARD_FIELDS = _OFFSET_FIELDS[:7]
_ROFF_FIELDS = ("idroff", "prefix", "suffix")
_FACTOR_FIELDS = ("fctmas", "fcttim", "fctlen", "fcttem", "incout1", "fctchg")
_TRANID_FIELDS = ("tranid",)


@register
class IncludeTransformKeyword(Keyword):
    """``*INCLUDE_TRANSFORM`` -- include a file and transform its contents.

    :attr:`body_lines` is the block exactly as read (including comments); the
    id offsets, unit factors and ``TRANID`` are held as typed values in
    :attr:`values` and exposed through :attr:`offsets` / :attr:`factors` /
    :attr:`tranid`. :meth:`write` re-renders only the positional cards whose
    values have actually changed, so an untouched keyword round-trips its
    ``body_lines`` byte for byte -- the same contract as
    :class:`~HBMToolbox.DynaParser.keywords.set.SetOption`, applied to a fixed
    sequence of distinct cards rather than a list of like ones.

    After the file referenced by :attr:`path_text` is resolved (``child``), the
    geometry of the ``*DEFINE_TRANSFORMATION`` named by :attr:`tranid` is
    applied to its nodes and the id offsets to its ids (see
    :func:`apply_include_transforms`). The unit factors are parsed for
    inspection but **not** applied; ``deck.validate()`` reports every marker
    that carries them (see :func:`unit_transformed_markers`), so a deck holding
    a file in another unit system answers ``complete`` as False rather than
    warning once at read time and then looking clean.

    The cards after the filename are positional (per LS-DYNA): offsets, then
    prefix/suffix, then unit factors, then ``TRANID``; comment lines are skipped
    but blank cards are kept so the positions stay aligned.
    """
    #: The block as written; the typed offsets and factors are in ``values``.
    compare_collections = {"body_lines": "position"}

    keyword = "*INCLUDE_TRANSFORM"
    OFFSET_CARD = Card(*(Field(name, int, 10) for name in _OFFSET_CARD_FIELDS))
    #: Card 2b.2: IDROFF spans two columns of ten, then PREFIX and SUFFIX.
    ROFF_CARD = Card(Field("idroff", int, 20), Field("prefix", str, 10),
                     Field("suffix", str, 10))
    FACTOR_CARD = Card(
        Field("fctmas", float, 10), Field("fcttim", float, 10),
        Field("fctlen", float, 10), Field("fcttem", str, 10), Field("incout1", int, 10),
        Field("fctchg", float, 10),
    )
    TRANID_CARD = Card(Field("tranid", int, 10))

    def __init__(self, name: str, body_lines: list[str]) -> None:
        super().__init__(name)
        #: The block exactly as read -- the template :meth:`write` patches
        #: changed cards into, so an untouched comment or prefix/suffix card is
        #: never disturbed.
        self.body_lines = list(body_lines)
        self.child = None
        #: Set once :func:`apply_include_transforms` has read :attr:`offsets`
        #: into the child's :class:`~HBMToolbox.DynaParser.model.includes.Frame`
        #: -- after that, editing them would leave the file's ids and the card
        #: that says how to shift them back disagreeing, since the writer undoes
        #: the offset it finds on ``child.frame``, never on this keyword.
        self._offsets_applied = False
        cards = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        self.path_text = cards[0].rstrip() if cards else ""
        #: Typed values merged from the offset, factor and TRANID cards.
        self.values: dict[str, object] = {}
        self.values.update(self.OFFSET_CARD.parse(self._raw_card(cards, _OFFSETS)))
        self.values.update(self.ROFF_CARD.parse(self._raw_card(cards, _PREFIX_SUFFIX)))
        self.values.update(self.FACTOR_CARD.parse(self._raw_card(cards, _FACTORS)))
        self.values.update(self.TRANID_CARD.parse(self._raw_card(cards, _TRANID)))
        #: Snapshot of :attr:`values` as parsed, for the untouched-card check.
        self._parsed = dict(self.values)

    @staticmethod
    def _raw_card(cards: list[str], position: int) -> str:
        return cards[position] if position < len(cards) else ""

    @classmethod
    def from_block(cls, keyword_line: str, name: str,
                   body_lines: list[str]) -> IncludeTransformKeyword:
        return cls(name, body_lines)

    def set_path(self, new_path: str) -> None:
        """Rewrite the referenced file path (the first non-comment body line)."""
        for i, line in enumerate(self.body_lines):
            if line.strip() and not line.lstrip().startswith("$"):
                self.body_lines[i] = new_path
                break
        else:
            self.body_lines.insert(0, new_path)
        self.path_text = new_path

    @property
    def offsets(self):
        """The id-offset fields (IDNOFF, IDEOFF, ...) as a read-only mapping.

        Read-only rather than silently ignoring an assignment: once
        :func:`apply_include_transforms` has run, an offset can no longer be
        changed here (see :attr:`_offsets_applied`) -- use :meth:`set_offsets`,
        which enforces exactly that, on a keyword that has not been applied yet.
        """
        return MappingProxyType({name: self.values.get(name) for name in _OFFSET_FIELDS})

    @staticmethod
    def _only_fields_of(given: dict, allowed: tuple[str, ...], card: str) -> None:
        """Refuse a name that is not on the card this setter writes.

        Every field of every card shares one ``values`` dict, so a setter that
        passed an unknown name through would write it there anyway -- a typo
        would land silently on *another* card, and ``set_factors`` would be a
        way around :meth:`set_offsets`'s guard. One setter, one card.
        """
        unknown = sorted(set(given) - set(allowed))
        if unknown:
            raise TypeError(
                f"{', '.join(unknown)}: not on the {card} card, which holds "
                f"{', '.join(allowed)}")

    def set_offsets(self, **offsets) -> dict:
        """Rewrite the id-offset card (IDNOFF, IDEOFF, ...). Unnamed offsets
        keep the value they had. Returns the merged offsets as a plain dict.

        Raises
        ------
        ValueError
            If :func:`apply_include_transforms` has already applied the current
            offsets to the included file's ids -- see :attr:`_offsets_applied`.
            Safe on a freshly read or freshly built keyword, before the deck is
            finalised.
        TypeError
            If a name is not an offset field.
        """
        self._only_fields_of(offsets, _OFFSET_FIELDS, "id-offset")
        if self._offsets_applied:
            raise ValueError(
                f"*INCLUDE_TRANSFORM {self.path_text!r}: offsets already "
                "applied to the included file's ids; editing them now would "
                "leave the file's ids and its own offset card disagreeing")
        self.values.update({k: v for k, v in offsets.items() if v is not None})
        return {name: self.values.get(name) for name in _OFFSET_FIELDS}

    @property
    def factors(self):
        """The unit-factor fields (FCTMAS, FCTTIM, FCTLEN, ...) as a read-only
        mapping -- edit through :meth:`set_factors`."""
        return MappingProxyType({name: self.values.get(name) for name in _FACTOR_FIELDS})

    @property
    def tranid(self) -> object:
        """The referenced ``*DEFINE_TRANSFORMATION`` id (0 if none)."""
        value = self.values.get("tranid")
        return 0 if value is None else value

    def has_offsets(self) -> bool:
        """True when any non-zero id offset is set."""
        return any(bool(v) for v in self.offsets.values())

    def has_unit_transform(self) -> bool:
        """True when any unit-conversion factor is set (none are applied)."""
        factors = self.factors
        return any(factors.get(k) not in (0.0, 1.0, None)
                   for k in ("fctmas", "fcttim", "fctlen"))

    def set_factors(self, **factors) -> dict:
        """Rewrite the unit-factor card (FCTMAS, FCTTIM, FCTLEN, FCTTEM).

        Unnamed factors keep the value they had. Returns the merged factors as
        a plain dict.

        Written for unit conversion (:mod:`HBMToolbox.Tools.units`): these
        factors are LS-DYNA's own way of saying "this file is in other units",
        so a model that changes system changes them rather than the numbers in
        the file behind them.

        Raises
        ------
        TypeError
            If a name is not a unit-factor field.
        """
        self._only_fields_of(factors, _FACTOR_FIELDS, "unit-factor")
        self.values.update({k: v for k, v in factors.items() if v is not None})
        return {name: self.values.get(name) for name in _FACTOR_FIELDS}

    def _patch_card(self, lines: list[str], position: int, card: Card, field_names) -> None:
        """Re-render one positional card into ``lines`` if any of its fields
        changed since it was parsed; leave the source line alone otherwise."""
        if all(self.values.get(f) == self._parsed.get(f) for f in field_names):
            return
        rendered = card.format({f: self.values.get(f) for f in field_names}).rstrip()
        index = -1
        for i, line in enumerate(lines):
            if line.lstrip().startswith("$"):
                continue
            index += 1
            if index == position:
                lines[i] = rendered
                return
        while index < position - 1:               # pad missing cards before it
            lines.append("")
            index += 1
        lines.append(rendered)

    def write(self) -> list[str]:
        lines = list(self.body_lines)
        self._patch_card(lines, _OFFSETS, self.OFFSET_CARD, _OFFSET_CARD_FIELDS)
        self._patch_card(lines, _PREFIX_SUFFIX, self.ROFF_CARD, _ROFF_FIELDS)
        self._patch_card(lines, _FACTORS, self.FACTOR_CARD, _FACTOR_FIELDS)
        self._patch_card(lines, _TRANID, self.TRANID_CARD, _TRANID_FIELDS)
        return [self.name, *lines]


# -- id offsets ---------------------------------------------------------------
#
# LS-DYNA's eight IDxOFF fields each move a *group* of entity kinds. The manual
# names seven of them by what they offset -- node, element, part, "material and
# equation-of-state", set, "function, table and curve", and "any id defined
# through *DEFINE except the FUNCTION, TABLE and CURVE options" -- and calls the
# eighth, IDROFF, the offset to *other* ids. So the eight are a partition of
# every id a deck holds, and that is how they are written here: seven named
# groups, and IDROFF taking every kind `model/ids.py` declares that none of the
# seven claimed (contacts, constraints, rigid walls, sensors, cross sections,
# seat-belt devices, sections, hourglass and integration rules).
#
# A kind added to ``ids.py`` therefore falls into IDROFF rather than out of the
# table: a new kind moves with the include by default instead of silently
# keeping the id it had in the file it came from. ``ids.ALL_KINDS`` is what makes
# that checkable, and the partition is asserted by the test suite.
_NAMED_OFFSET_KINDS: dict[str, frozenset] = {
    "idnoff": frozenset({ids.NODE}),
    "ideoff": frozenset({ids.ELEMENT}),
    "idpoff": frozenset({ids.PART}),
    "idmoff": frozenset({ids.MATERIAL, ids.EOS}),
    "idsoff": ids.SET_KINDS,
    "idfoff": frozenset({ids.CURVE}),
    "iddoff": frozenset({ids.TRANSFORM, ids.COORDINATE, ids.VECTOR, ids.BOX,
                         ids.FRICTION}),
}

#: ``IDxOFF field -> the id kinds it moves``. The whole of
#: :data:`~HBMToolbox.DynaParser.model.ids.ALL_KINDS`, partitioned.
OFFSET_KINDS: dict[str, frozenset] = {
    **_NAMED_OFFSET_KINDS,
    "idroff": ids.ALL_KINDS - frozenset().union(*_NAMED_OFFSET_KINDS.values()),
}


def offset_groups(offsets, sign: int = 1) -> list[tuple[int, frozenset]]:
    """``[(delta, kinds), ...]`` -- the remaps one set of IDxOFF values asks for.

    Grouped by *delta* rather than by field, because a deck almost always offsets
    everything by the same number: the common card becomes one walk of the
    keywords instead of eight. ``sign=-1`` inverts them, which is what the
    per-file writer needs to put a file's ids back the way the file holds them.

    A field that is blank, zero, or a ``&parameter`` reference contributes
    nothing -- the parameter case is the caller's to report, since only it knows
    which include the card belongs to.

    Examples
    --------
    >>> [(delta, sorted(kinds)) for delta, kinds
    ...  in offset_groups({"idnoff": 100, "ideoff": 100, "idpoff": 7})]
    [(100, ['element', 'node']), (7, ['part'])]
    """
    by_delta: dict[int, set] = {}
    for name, kinds in OFFSET_KINDS.items():
        value = offsets.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or not value:
            continue
        by_delta.setdefault(sign * value, set()).update(kinds)
    return [(delta, frozenset(kinds)) for delta, kinds in by_delta.items()]


def unresolved_offsets(offsets) -> list[str]:
    """The IDxOFF fields holding something other than a number (a ``&parameter``)."""
    return [name for name, value in offsets.items()
            if value is not None and value != ""
            and (not isinstance(value, int) or isinstance(value, bool))]


def apply_include_transforms(deck) -> None:
    """Put every include file in the :class:`Frame` its ``*INCLUDE_TRANSFORM`` gives it.

    Each file's frame is its own transform composed with every one above it
    (:meth:`~HBMToolbox.DynaParser.model.includes.Frame.compose`), so a nested
    include is moved and offset once, by the total -- not once per ancestor. The
    frame is then applied to that file's **own** keywords:

    * the ``*DEFINE_TRANSFORMATION`` named by ``TRANID`` becomes a 4x4 affine and
      moves the file's ``*NODE`` blocks, each of which keeps its untransformed
      coordinates in ``original_coords`` so the file still writes back faithfully;
    * the IDNOFF / IDEOFF / ... offsets are applied to every id reference the file
      holds, through :func:`~HBMToolbox.DynaParser.model.ids.remap_ids` over
      :data:`OFFSET_KINDS`, so the deck's ids are the ones the assembled model
      has. :func:`~HBMToolbox.DynaParser.io.writer.export_include` subtracts them
      again when the file is written on its own.

    A warning is raised when an offset cannot be applied in full (a keyword class
    with no id declaration, a ``&parameter`` in an IDxOFF field), when unit
    factors are present (still not applied), or when ``TRANID`` names a
    ``*DEFINE_TRANSFORMATION`` the deck does not have.
    """
    if deck.includes is None:
        return
    if any(not inc.frame.is_identity for inc in deck.includes):
        # Already done. The geometry transform is idempotent (each block keeps
        # its untransformed coordinates), but an id offset is not: applied twice
        # it moves every id twice as far, and the file it came from would then
        # write back wrong. This pass belongs to the reader's finalisation and
        # runs once per deck; the frames a file already carries say it has.
        return
    transformations = {tr.tranid: tr for tr in deck.keywords
                       if isinstance(tr, DefineTransformationKeyword)}
    # ``deck.parameters`` walks every keyword to rebuild the table, and only a
    # *DEFINE_TRANSFORMATION* operand can need it -- a deck with none (the
    # common case, including every deck of plain *INCLUDEs) should not pay for
    # the walk.
    params = deck.parameters if transformations else None
    _frame_children(deck.includes.master, transformations, params)
    for include_file in deck.includes:
        frame = include_file.frame
        if frame.is_identity:                 # the master, and every plain include
            continue
        if frame.matrix is not None:
            for node_kw in include_file.keywords:
                if isinstance(node_kw, NodeKeyword):
                    _transform_nodes(node_kw, frame.matrix)
        _apply_offsets(include_file)


def refresh_include_geometry(deck, *, rtol: float = 1e-9) -> list[str]:
    """Re-derive every include's geometry transform from its cards, as they now are.

    The reader composes each file's frame once (:func:`apply_include_transforms`).
    A pass that rewrites the ``*DEFINE_TRANSFORMATION`` operands -- a unit
    conversion that turns TRANSL 10 m into 10000 mm -- leaves those frames, and
    the matrix each ``*NODE`` block of the file writes itself back with, as the
    cards were. This builds the matrices afresh from the current cards (composed
    down the tree as on reading) and gives them to the files and their node
    blocks. Only the geometry: the id offsets were applied on reading and stay,
    as do the frames' unit factors.

    Returns the files whose nodes the new transform does not carry from their
    untransformed coordinates (:attr:`NodeKeyword.original_coords`) to where the
    model has them, within ``rtol`` of the model's size: the cards and the model
    disagree there (an operand the conversion could not convert, say), and the
    file would not read back as the model it was written from.
    """
    if deck.includes is None:
        return []
    transformations = {tr.tranid: tr for tr in deck.keywords
                       if isinstance(tr, DefineTransformationKeyword)}
    params = deck.parameters if transformations else None
    matrices: dict[int, object] = {}

    def walk(include_file, matrix) -> None:
        for keyword in include_file.keywords:
            if not isinstance(keyword, (IncludeKeyword, IncludeTransformKeyword)):
                continue
            if keyword.child is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # said once, on reading
                own = _marker_frame(keyword, transformations, params).matrix
            composed = (own if matrix is None else
                        matrix if own is None else matrix @ own)
            matrices[id(keyword.child)] = composed
            walk(keyword.child, composed)

    walk(deck.includes.master, None)
    disagree: list[str] = []
    for include_file in deck.includes:
        if id(include_file) not in matrices:
            continue
        matrix = matrices[id(include_file)]
        frame = include_file.frame
        include_file.frame = Frame(offsets=dict(frame.offsets), matrix=matrix,
                                   factors=dict(frame.factors))
        for node_kw in include_file.keywords:
            if not isinstance(node_kw, NodeKeyword):
                continue
            node_kw.transform_matrix = None if matrix is None else np.asarray(matrix)
            snapshot = node_kw.original_coords
            if snapshot is None or len(snapshot) != len(node_kw.table) or not len(snapshot):
                continue
            current = node_kw.coordinates
            placed = snapshot if matrix is None else (
                np.column_stack([snapshot, np.ones(len(snapshot))]) @ np.asarray(matrix).T
            )[:, :3]
            size = max(1.0, float(np.abs(current).max()))
            if not np.allclose(placed, current, rtol=0.0, atol=rtol * size):
                disagree.append(include_file.filename)
                break
    return disagree


def _frame_children(include_file, transformations, params) -> None:
    """Give every file below ``include_file`` its composed frame, depth first."""
    for keyword in include_file.keywords:
        if not isinstance(keyword, (IncludeKeyword, IncludeTransformKeyword)):
            continue
        if keyword.child is None:
            continue                      # unresolved, excluded, or a cycle
        keyword.child.frame = include_file.frame.compose(
            _marker_frame(keyword, transformations, params))
        _frame_children(keyword.child, transformations, params)


def unit_transformed_markers(deck) -> list[UnitTransformedInclude]:
    """Every ``*INCLUDE_TRANSFORM`` in ``deck`` whose unit factors are not applied.

    Reported per *marker* rather than per affected file: the factors carry down
    the whole subtree below a marker, so naming the files would repeat one fact
    once per file and bury where it was declared. The marker is where a reader
    of the report has to go to act on it.

    Derived on each call rather than recorded at read time, because the factors
    are editable and one caller edits them:
    :func:`~HBMToolbox.Tools.units.convert.convert_deck` rescales them when a
    deck changes unit system, and a snapshot taken by the reader would still be
    naming the old ones.
    """
    if deck.includes is None:
        return []
    out: list[UnitTransformedInclude] = []
    for include_file in deck.includes:
        for keyword in include_file.keywords:
            if not isinstance(keyword, IncludeTransformKeyword):
                continue
            factors = {name: value for name, value in keyword.factors.items()
                       if name != "incout1" and _factor_in_force(value)}
            if factors:
                out.append(UnitTransformedInclude(
                    path_text=keyword.path_text, parent=include_file.filename,
                    factors=factors))
    return out


def _factor_in_force(value) -> bool:
    """Whether a unit-factor field actually asks for a conversion.

    A blank, a zero and a 1.0 all mean "not converted" on this card. FCTTEM is a
    string (``FtoC``), so "in force" is non-blank rather than not-one -- which is
    why this is one predicate over both rather than a numeric comparison.
    """
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return value not in (0.0, 1.0)


def _node_lookup(marker):
    """The node lookup a ``*DEFINE_TRANSFORMATION`` needs for POS6N / ROTATE3NA /
    TRANSL2ND: ``ids -> (n, 3)`` coordinates, raising :class:`LookupError`.

    A node is taken where its file writes it, which is where the model has it
    only if no ``*INCLUDE_TRANSFORM`` moves that file -- and this runs before any
    of them is applied. So a node in a transformed file is not guessed at: the
    lookup refuses it, and the option is reported as not applied. The manual's
    advice is the case that works: "we advise defining the 6 nodes referred to by
    POS6N and the *DEFINE_TRANSFORMATION in the same file".
    """
    deck_files = marker.child
    root = deck_files
    while root is not None and root.parent is not None:
        root = root.parent

    def lookup(wanted):
        wanted = [int(n) for n in wanted]
        found: dict[int, tuple] = {}
        for include_file in _files(root):
            for kw in include_file.keywords:
                if not (isinstance(kw, NodeKeyword) and len(kw.table)):
                    continue
                ids = np.asarray(kw.ids, dtype=np.int64)
                hit = np.flatnonzero(np.isin(ids, wanted))
                if len(hit):
                    xyz = kw.coordinates
                    for r in hit.tolist():
                        found[int(ids[r])] = (xyz[r], include_file)
        missing = [n for n in wanted if n not in found]
        if missing:
            raise LookupError(f"node(s) {missing} not defined in the model")
        moved = [n for n in wanted if _under_transform(found[n][1])]
        if moved:
            raise LookupError(f"node(s) {moved} lie in a file an *INCLUDE_TRANSFORM "
                              "moves, where the file's coordinates are not the "
                              "model's")
        return np.array([found[n][0] for n in wanted])

    return lookup


def _files(root):
    """``root`` and every file below it, depth first."""
    if root is None:
        return
    yield root
    for kw in root.keywords:
        child = getattr(kw, "child", None)
        if child is not None and child is not root:
            yield from _files(child)


def _under_transform(include_file) -> bool:
    """Whether an ``*INCLUDE_TRANSFORM`` with a TRANID sits above ``include_file``."""
    node = include_file
    while node is not None and node.parent is not None:
        parent = node.parent
        marker = next((kw for kw in parent.keywords
                       if getattr(kw, "child", None) is node), None)
        if isinstance(marker, IncludeTransformKeyword) and marker.tranid:
            return True
        node = parent
    return False


def _resolved_id(value, params):
    """An id field's value with a ``&parameter`` resolved through ``params``
    (``*INCLUDE_TRANSFORM``'s TRANID ``&TID``, a ``*PARAMETER_EXPRESSION``):
    an ``int`` when it resolves to a whole number, else the reference itself."""
    if not isinstance(value, ParameterRef) or params is None:
        return value
    try:
        resolved = params.resolve_ref(value)
    except Exception:  # noqa: BLE001 -- undefined, cyclic, a bad expression: unresolved
        return value
    if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
        return value
    return int(resolved) if float(resolved).is_integer() else value


def _marker_frame(keyword, transformations, params) -> Frame:
    """The frame one ``*INCLUDE`` / ``*INCLUDE_TRANSFORM`` marker puts its child in.

    Identity for a plain ``*INCLUDE``: it still inherits whatever frame its
    parent sits in, which is the composition the caller does. ``params`` (the
    deck's :class:`~HBMToolbox.DynaParser.params.table.ParameterTable`) lets a
    ``*DEFINE_TRANSFORMATION`` operand written as a ``&parameter`` resolve
    instead of only warning; see :meth:`DefineTransformationKeyword.matrix`.
    """
    if not isinstance(keyword, IncludeTransformKeyword):
        return Frame()
    offsets = keyword.offsets
    # This is the one read of ``offsets`` a nested include ever needs: it is
    # baked into the child's frame below and the writer undoes it from there,
    # never from this keyword again -- so editing it after this point would
    # leave the two disagreeing (see IncludeTransformKeyword.set_offsets).
    keyword._offsets_applied = True
    unresolved = unresolved_offsets(offsets)
    if unresolved:
        warnings.warn(
            f"*INCLUDE_TRANSFORM {keyword.path_text!r}: "
            f"{', '.join(sorted(unresolved)).upper()} holds a *PARAMETER "
            "reference; that offset is not applied.", stacklevel=2)
    matrix = None
    tranid = _resolved_id(keyword.tranid, params)
    if isinstance(tranid, ParameterRef):
        warnings.warn(
            f"*INCLUDE_TRANSFORM {keyword.path_text!r}: TRANID {tranid.raw} is a "
            "*PARAMETER that does not resolve to an id; the transformation is not "
            "applied.", stacklevel=2)
    elif tranid:
        transformation = transformations.get(tranid)
        if transformation is None:
            warnings.warn(
                f"*INCLUDE_TRANSFORM {keyword.path_text!r}: references unknown "
                f"TRANID {tranid}.", stacklevel=2)
        else:
            matrix = transformation.matrix(params, nodes=_node_lookup(keyword))
    # Only the three multiplicative factors: FCTTEM is the name of a temperature
    # conversion and INCOUT1 an output flag, and a Frame composes its factors by
    # multiplying them -- which, for two nested transforms both naming a
    # temperature conversion, meant multiplying one string by another.
    factors = {name: keyword.factors.get(name) for name in Frame.FACTOR_FIELDS}
    return Frame(offsets={name: value for name, value in offsets.items()
                          if isinstance(value, int) and not isinstance(value, bool)},
                 matrix=matrix, factors=factors)


def _apply_offsets(include_file) -> None:
    """Offset every id in ``include_file`` by the frame it sits in.

    The file's *own* keywords only: a nested include carries its own composed
    frame and is offset with it, so nothing is offset twice.
    """
    groups = offset_groups(include_file.frame.offsets)
    if not groups:
        return
    report = IdRemapReport()
    for delta, kinds in groups:
        remap_ids(include_file.keywords, offset(delta), kinds=kinds, report=report)
    if not report.complete:
        # Not a detail: a reference left behind here still names the id the file
        # was written with, while the entity it names has moved. The file itself
        # is unharmed -- the writer subtracts the same offsets from the same
        # references -- so what is wrong is what this deck answers about the
        # assembled model, which is exactly the thing worth hearing about.
        reasons = Counter(skip.why for skip in report.skipped)
        detail = "; ".join(f"{count} x {why}" for why, count in sorted(reasons.items()))
        warnings.warn(
            f"*INCLUDE_TRANSFORM {include_file.filename!r}: id offsets applied to "
            f"{report.total} id(s), but {len(report.skipped)} reference(s) could "
            f"not be rewritten ({detail}) and still name the ids the file was "
            "written with.", stacklevel=2)


def _transform_nodes(node_kw, matrix) -> None:
    """Apply the 4x4 ``matrix`` to ``node_kw``, preserving the original coords.

    The block keeps both the untransformed snapshot (so an *unedited* file writes
    back byte-for-byte) and the matrix itself (so an *edited* one can still be
    written back, by inverting it -- see
    :meth:`~HBMToolbox.DynaParser.keywords.node.NodeKeyword.untransformed_coordinates`).
    ``_set_coordinates`` rather than ``set_coordinates``: this moves the block
    between spaces, it does not edit the model, so the snapshot stays valid.
    """
    base = node_kw.original_coords if node_kw.original_coords is not None \
        else node_kw.coordinates
    if node_kw.original_coords is None:
        node_kw.original_coords = base.copy()
    node_kw.transform_matrix = matrix
    homogeneous = np.column_stack([base, np.ones(len(base))])
    node_kw._set_coordinates((homogeneous @ matrix.T)[:, :3])
