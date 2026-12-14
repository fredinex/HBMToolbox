"""Value-level comparison of two decks.

The writer may legitimately reformat a value (a real re-emitted through Python's
shortest repr, a node coordinate shifted by a rounding error, a field re-padded),
so comparing two decks as *text* is misleading. This module compares them on the
*value* level instead: keywords are matched by identity (a part by its id, a node
by its id, a parameter by its name, ...), then their entries are compared field
by field. A keyword's identity is the id it *defines* in the id registry
(:mod:`~HBMToolbox.DynaParser.model.ids`): ``(namespace, id)``, so a material
whose type changed (``*MAT_ELASTIC 7`` to ``*MAT_RIGID 7``) is one entity, and a
contact that gained its ``_ID`` option one contact that was given an id.

Values are *typed*: text (a title, a flag, an unparsed token) is
compared as text and never read as a number, integers exactly, reals within a
tolerance profile (:class:`Tolerance`): ``eps`` is the absolute tolerance of a
node's coordinates (they are lengths), every other real is equal when
``abs(a - b) <= atol + rtol * max(abs(a), abs(b))``. ``eps=0, rtol=0, atol=0``
is exact.

Nor is the *layout* of a deck part of the model: where a keyword has no id at all
it is matched by its content (:func:`_match_unkeyed`), so two such blocks written
in the other order compare equal. How definitions are grouped into blocks does not
matter either, since the reader already yields one keyword per definition.

Where a keyword holds a *collection*, the way it is compared follows what the
collection means (:attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.compare_collections`):
a set's ids as a set, the rows of a table whose rows carry their own id (one
``*BOUNDARY_SPC_NODE`` row per node) as entities of their own, pooled over the
blocks they are written in, and a curve's points as a sequence aligned with
:mod:`difflib`, so an inserted point is one difference and not a difference at
every later position. Keywords the parser does not model are compared too, on
the tokens of their cards.

The result is a :class:`ComparisonReport` with one of three outcomes
(:attr:`ComparisonReport.status`): ``"different"`` (a difference is known),
``"indeterminate"`` (no known difference, but a blank field stands against an
explicit zero and nothing says what the blank means: the field has no known
default, or the keyword is one the parser does not model) and ``"equal"``. It is
*truthy only when equal*, so ``assert deck_a.compare(deck_b)`` reads naturally in
tests and an undecided comparison does not pass for a proof. A blank field
against its *known* default -- the manual's (``HBMToolbox.DynaParser.defaults``,
:attr:`ComparisonReport.defaults` names the release), a field's own, or the
keyword's ``compare_defaults`` -- is listed apart as *formal* and counts as
equal (:attr:`ComparisonReport.formal`). What the comparison had to guess -- an
identity given up because it collided, blocks paired by similarity or position --
is listed in :attr:`ComparisonReport.diagnostics` and does not change the status.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import math
import re
from collections import Counter, deque
from dataclasses import dataclass, fields, is_dataclass
from dataclasses import field as _field
from difflib import SequenceMatcher

import numpy as np

from .._arrays import in_sorted, sorted_unique
from .core.cards import Cards
from .core.field import ParameterRef
from .core.generic import EncryptedBlock, RawBlockKeyword
from .core.keyword import Keyword
from .core.table import TableBody
from .defaults import DEFAULTS_VERSION
from .io import formats
from .keywords.element import _ElementKeyword
from .keywords.mat import MaterialKeyword
from .keywords.node import NodeKeyword
from .keywords.parameter import _ParameterBase

#: Default absolute tolerance of a node's coordinates (lengths), ``abs(a - b) <= eps``.
DEFAULT_EPS = 1e-6

#: Default relative tolerance of every other real, ``abs(a - b) <= atol + rtol *
#: max(abs(a), abs(b))``. The smallest round value for which a body model written
#: and read back compares equal (the writer re-emits reals through a fixed-width
#: field, which rounds). Relative, because the scale of a real is that of its
#: unit: a density of 1e-9 t/mm^3 would vanish in any absolute tolerance.
DEFAULT_RTOL = 1e-9


@dataclass(frozen=True)
class Tolerance:
    """The tolerance profile of a comparison: how close two reals must be.

    ``eps`` is absolute and applies to node coordinates only; every other real
    is equal when ``abs(a - b) <= atol + rtol * max(abs(a), abs(b))``. Integers
    and text are always exact. Equal infinities and two NaNs count as equal,
    anything else non-finite does not.
    """

    eps: float = DEFAULT_EPS
    rtol: float = DEFAULT_RTOL
    atol: float = 0.0
    #: Read an explicit 0 as the field's *known* default (as a blank is), for
    #: every field that has one -- for decks from pre-processors that write
    #: every card out as zeros. Off, a 0 against a blank or the default is
    #: *indeterminate*, except in the fields whose manual text says that 0
    #: means the default (``zero_means_default``).
    zero_is_default: bool = False

    def real_equal(self, a: float, b: float, coordinate: bool = False) -> bool:
        if a == b or (a != a and b != b):
            return True
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        limit = self.eps if coordinate else self.atol + self.rtol * max(abs(a), abs(b))
        return abs(a - b) <= limit

#: Card-field names that identify a keyword, in priority order (a ``*PART`` has
#: several id fields -- ``pid`` must win over the ``mid`` it references). The
#: *heuristic*: used only for a keyword the id registry has no declaration for
#: (one the parser does not model), and by the exact comparison helpers
#: (:func:`changed_files`, :func:`share_unchanged`).
_ID_FIELDS = ("pid", "secid", "hgid", "eosid", "sid", "lcid", "tbid", "tranid",
              "gid", "cid", "mid", "sensid")

#: Keywords with no single id field, identified instead by a *tuple* of card
#: fields (keyed by the uppercased keyword name). ``*CONSTRAINED_RIGID_BODIES``
#: merges a constrained part ``pidc`` into a lead part ``pidl``; the lead repeats,
#: so the pair tells the merges apart and keeps the match order-independent.
_COMPOSITE_ID_FIELDS = {
    "*CONSTRAINED_RIGID_BODIES": ("pidl", "pidc"),
    "*CONSTRAINED_RIGID_BODIES_SET": ("pidl", "pidc"),
}

#: Instance attributes that are provenance / wiring / layout, not comparable
#: data. ``optional`` (a contact's count of optional cards read) and
#: ``has_offset`` (whether a prescribed motion's offset card was there) only
#: record how many cards the deck wrote: the values on them are compared as
#: fields, and a card of zeros is the same as no card. ``suspect_*`` are the
#: reader's doubts about a block, not its content. ``format_mode`` is the input
#: format the keyword was read in (``+`` after its name, or an ``*INCLUDE +``): the
#: same values written in the long format are the same model.
_SKIP_ATTRS = frozenset({"name", "source_include", "child", "original_coords",
                         "optional", "has_offset", "suspect_cards", "suspect_line",
                         "format_mode"})

#: Above this many leftover id-less blocks of one name, :func:`_match_unkeyed`
#: skips its similarity pass and falls back to order of appearance: the search is
#: quadratic, and a deck holding hundreds of interchangeable same-name blocks is
#: exactly where pairing them by content pays off least.
_SIMILARITY_LIMIT = 32

#: Above this many rows a ``"sequence"`` collection is no longer aligned with
#: :class:`difflib.SequenceMatcher` (worst case quadratic) but compared position
#: by position, with the rows one side has beyond the other reported as added /
#: removed. A curve of that many points is machine-generated anyway.
_SEQUENCE_LIMIT = 5000

#: Longest id list :meth:`Difference.__str__` spells out; the rest is counted.
_SHOWN_IDS = 8

#: Structural markers excluded from the comparison. They delimit a *file*, not
#: model content: every include file carries its own pair, so two decks that hold
#: the same model split differently across includes have different numbers of
#: them. They also have no id, so they would be matched by order of appearance --
#: making the surplus markers of the more deeply split deck show up as added or
#: removed entities, which says nothing about the model.
_STRUCTURAL_MARKERS = frozenset({"*KEYWORD", "*END"})


@dataclass(frozen=True)
class Difference:
    """One value-level difference between two decks.

    ``kind`` is ``"added"`` (only in the new deck), ``"removed"`` (only in the
    old), ``"changed"``, ``"formal"`` -- a blank field against its known default,
    which counts as equal -- or ``"indeterminate"`` -- a blank field against an
    explicit zero where nothing says what the blank stands for.
    ``entity`` names the keyword/node/parameter, ``field`` the entry within it
    (``None`` for whole-entity add/remove). An ``"added"`` / ``"removed"`` with a
    ``field`` is a *member* of a collection that only one side has (an id of a
    set -- ``old`` / ``new`` then hold the ids -- or a row of a curve), not the
    entity itself.
    """

    kind: str
    entity: str
    field: str | None
    old: object
    new: object

    def __str__(self) -> str:
        if self.kind in ("added", "removed"):
            sign = "+" if self.kind == "added" else "-"
            if self.field is None:
                return f"{sign} {self.entity}"
            member = self.new if self.kind == "added" else self.old
            return f"{sign} {self.entity}.{self.field}: {_shown(member)}"
        where = f"{self.entity}.{self.field}" if self.field else self.entity
        sign = "?" if self.kind == "indeterminate" else "~"
        return f"{sign} {where}: {self.old!r} -> {self.new!r}"


def _shown(value) -> str:
    """A collection member for a report line: long id lists are counted past a few."""
    if isinstance(value, list) and len(value) > _SHOWN_IDS:
        head = ", ".join(repr(v) for v in value[:_SHOWN_IDS])
        return f"[{head}, ... ({len(value)} in all)]"
    return repr(value)


@dataclass
class ComparisonReport:
    """Result of :func:`compare` -- the differences plus the tolerance used.

    ``differences`` holds the real ones (added / removed / changed);
    ``indeterminate`` the entries whose meaning cannot be decided -- a blank
    field (or a card left out) against an explicit zero, where the field has no
    known default or the keyword is not modeled; ``formal`` the differences
    that are only a blank field against its *known* default. ``diagnostics``
    names what the comparison had to guess (identities given up on a collision,
    blocks paired by similarity or by position); it never changes the
    :attr:`status`.

    The status is ``"different"`` with any difference, else ``"indeterminate"``
    with any undecided entry, else ``"equal"``. A report is truthy only when
    equal: an undecided comparison is not a proof.
    """

    differences: list[Difference]
    eps: float
    formal: list[Difference] = _field(default_factory=list)
    indeterminate: list[Difference] = _field(default_factory=list)
    diagnostics: list[str] = _field(default_factory=list)
    rtol: float = DEFAULT_RTOL
    atol: float = 0.0
    #: The manual release the documented field defaults come from (they are
    #: used for the releases back to R12: they hardly change between them).
    defaults: str = DEFAULTS_VERSION
    #: Whether an explicit 0 was read as the known default (``zero_is_default``).
    zero_is_default: bool = False

    @property
    def status(self) -> str:
        """``"different"``, ``"indeterminate"`` or ``"equal"``."""
        if self.differences:
            return "different"
        return "indeterminate" if self.indeterminate else "equal"

    @property
    def equal(self) -> bool:
        """True when the decks are proven equal (formal differences aside)."""
        return self.status == "equal"

    def __bool__(self) -> bool:
        # Truthy when equal, so ``assert a.compare(b)`` passes when they match
        # and fails on an undecided comparison.
        return self.equal

    def __str__(self) -> str:
        profile = (f"eps={self.eps:g}, rtol={self.rtol:g}, atol={self.atol:g}, "
                   f"defaults={self.defaults}"
                   + (", zero_is_default" if self.zero_is_default else ""))
        lines = []
        if self.differences:
            lines.append(f"different: {len(self.differences)} difference(s) ({profile}):")
            lines.extend(f"  {d}" for d in self.differences)
        elif self.indeterminate:
            lines.append(f"indeterminate: no known difference ({profile}):")
        else:
            lines.append(f"decks are equal ({profile})")
        if self.indeterminate:
            lines.append(f"{len(self.indeterminate)} indeterminate "
                         "(a zero against a blank or the default: meaning undecided):")
            lines.extend(f"  {d}" for d in self.indeterminate)
        if self.formal:
            lines.append(f"{len(self.formal)} formal difference(s) "
                         "(blank vs known default, or the same written otherwise):")
            lines.extend(f"  {d}" for d in self.formal)
        if self.diagnostics:
            lines.append(f"{len(self.diagnostics)} diagnostic(s):")
            lines.extend(f"  {d}" for d in self.diagnostics)
        return "\n".join(lines)


# -- scalar comparison --------------------------------------------------------- #

def _as_number(value):
    """Return ``(number, is_integer)`` for an int / float, else ``(None, False)``.

    Text is never a number here -- ``"001"`` and ``"1"`` are two titles -- and
    neither is a bool or a ``&parameter`` reference.
    """
    if isinstance(value, (bool, np.bool_)):
        return None, False
    if isinstance(value, (int, np.integer)):
        return int(value), True
    if isinstance(value, (float, np.floating)):
        return float(value), False
    return None, False


def _scalar_equal(a, b, tol: Tolerance, coordinate: bool = False) -> bool:
    """Compare two scalars: text and integers exactly, reals within ``tol``.

    A string against a number is different; a ``&name`` reference is compared
    by its text.
    """
    if isinstance(a, ParameterRef) or isinstance(b, ParameterRef):
        return str(a) == str(b)
    na, a_int = _as_number(a)
    nb, b_int = _as_number(b)
    if na is not None and nb is not None:
        if a_int and b_int:
            return na == nb                   # exact for integers
        return tol.real_equal(float(na), float(nb), coordinate)
    if na is not None or nb is not None:
        return False                          # a number against something else
    return a == b


# -- names ------------------------------------------------------------------------ #

def _material_name(cls, name: str) -> str:
    """``name`` of a material in the one spelling its class stands for.

    ``*MAT_024`` and ``*MAT_PIECEWISE_LINEAR_PLASTICITY`` are one keyword, and
    LS-DYNA takes the options after either in any order: the base becomes the
    class's own name and the options follow in the order the class lists them.
    A name that does not come apart this way is left as it is.
    """
    bases = sorted((n.upper() for n in (cls.keyword, *getattr(cls, "aliases", ()))),
                   key=len, reverse=True)
    for base in bases:
        if name == base or name.startswith(base + "_"):
            rest = name[len(base):]
            break
    else:
        return name
    options = tuple(getattr(cls, "OPTIONS", ()))
    found: list[str] = []
    while rest:
        for option in sorted(options, key=len, reverse=True):
            if rest == option or rest.startswith(option + "_"):
                found.append(option)
                rest = rest[len(option):]
                break
        else:
            return name                    # not a run of declared options
    found.sort(key=options.index)
    return cls.keyword.upper() + "".join(found)


def _compare_name(keyword) -> str:
    """The name a keyword is paired by: its canonical name, minus what is data.

    ``_TITLE`` is not part of the identity -- the title is compared as a field,
    so a title added to a keyword is one difference and not a keyword removed
    and another added -- and a material's numeric alias is its long name. This
    is the comparison's own spelling; :attr:`Keyword.canonical_name` stays the
    one the writer settles on.
    """
    name = keyword.canonical_name.strip().upper()
    if name.endswith("_TITLE") and (getattr(keyword, "HAS_TITLE_OPTION", False)
                                    or hasattr(keyword, "title")):
        name = name[:-len("_TITLE")]
    if isinstance(keyword, MaterialKeyword):
        name = _material_name(type(keyword), name)
    if getattr(keyword, "collect", None) is True:
        # a _COLLECT block is a part of its set, not another kind of set
        name = name.replace("_COLLECT", "", 1)
    return name


# -- generic field view of a keyword ------------------------------------------- #

def _collections_of(keyword) -> dict:
    """``{attribute: semantics}`` the keyword declares (all of them, ``"position"`` too)."""
    return getattr(type(keyword), "compare_collections", None) or {}


def _apart(keyword) -> dict:
    """The declared collections that are compared apart from the field view.

    Every semantics but ``"position"``, which *is* the field view's way (each
    entry at its index) and is declared only to say that the order is meant.
    """
    return {a: m for a, m in _collections_of(keyword).items() if m != "position"}


def _is_keyed(keyword) -> bool:
    return any(mode.startswith("keyed") for mode in _collections_of(keyword).values())


def _field_view(keyword, *, collections: bool = False) -> dict:
    """Flatten a keyword's comparable entries to a ``{path: scalar}`` mapping.

    The attributes the keyword declares as collections
    (:attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.compare_collections`) are
    left out unless ``collections`` is set -- they are compared by
    :func:`_diff_collections`, and flattened by position they would turn an
    inserted row into a difference at every row after it.
    """
    if isinstance(keyword, RawBlockKeyword):
        return _raw_view(keyword)
    if isinstance(keyword, EncryptedBlock):
        return {"lines": "\n".join(keyword.lines)}      # ciphertext: exact text
    skip = _SKIP_ATTRS if collections else _SKIP_ATTRS | _apart(keyword).keys()
    view: dict = {}
    for attr, value in vars(keyword).items():
        if attr in skip or attr.startswith("_"):
            continue
        schema = None
        if attr == "cards" and isinstance(value, Cards):
            own = getattr(keyword, "compare_schema", None)
            schema = own() if own is not None else _card_schema(type(keyword))
        if schema:
            _flatten_named(attr, value, schema, view)
        else:
            _flatten(attr, value, view)
    return view


_SCHEMAS: dict = {}


def _card_schema(cls) -> dict:
    """``{(card, column): field name}`` of a keyword that keeps its cards verbatim.

    A ``*CONTROL_*`` keyword stores its cards as written (:attr:`cards`) and
    names their fields in a ``CARDS`` schema; compared by position they would
    be ``cards[0][4]``, a name no default is known by. Empty where there is no
    schema (the keyword is then compared by position).
    """
    found = _SCHEMAS.get(cls)
    if found is None:
        found = {}
        for i, card in enumerate(getattr(cls, "CARDS", None) or ()):
            for j, f in enumerate(getattr(card, "fields", None) or ()):
                if getattr(f, "name", None):
                    found.setdefault((i, j), f.name)
        if len(set(found.values())) != len(found):
            found = {}                        # a name twice: positions stay unambiguous
        _SCHEMAS[cls] = found
    return found


def _flatten_named(path: str, cards: Cards, schema: dict, view: dict) -> None:
    """The cells of verbatim ``cards`` by field name (``cards.endmas``), the rest by position."""
    for i, row in enumerate(cards.rows):
        for j, token in enumerate(row):
            name = schema.get((i, j))
            view[f"{path}.{name}" if name else f"{path}[{i}][{j}]"] = token
    for (i, j), name in schema.items():
        # a card or column left out is a blank field: say so by name, so a
        # value the other side wrote there meets the field's default
        if i >= len(cards.rows) or j >= len(cards.rows[i]):
            view.setdefault(f"{path}.{name}", None)


def _raw_view(keyword) -> dict:
    """The cards of a keyword kept as text, as ``{body[row][column]: token}``.

    An unsupported keyword has no fields to compare by, but its text is still
    the model: comparing it line by line would call ``1,3.`` and ``1, 3.0``
    different, so the lines are broken into tokens like any card is
    (:meth:`Cards.parse`: fixed width, free or long) and compared as numbers
    (within the tolerance) or text. Comment lines and trailing blank lines are
    layout; blank columns carry nothing. The columns are cut in the format the
    block was *read* in (:attr:`RawBlockKeyword.read_mode`), not the one that
    happens to be active now: a block of a LONG deck is 20 wide whatever the
    other deck it is compared with was read in.
    """
    lines = [str(line).rstrip("\r\n") for line in keyword.body_lines]
    lines = [line for line in lines if not line.lstrip().startswith("$")]
    while lines and not lines[-1].strip():
        lines.pop()
    view: dict = {}
    mode = getattr(keyword, "read_mode", None)
    with formats.format_mode(mode) if mode else contextlib.nullcontext():
        rows = Cards.parse(lines).rows
    for i, row in enumerate(rows):
        for j, token in enumerate(row):
            if token is not None:
                view[f"body[{i}][{j}]"] = token
    return view


def _flatten(path: str, value, view: dict) -> None:
    if isinstance(value, ParameterRef):
        view[path] = value
    elif isinstance(value, Cards):
        for i, row in enumerate(value.rows):
            for j, token in enumerate(row):
                view[f"{path}[{i}][{j}]"] = token
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("_"):
                continue            # a card's unused column (``_r3``, ``_gap``)
            _flatten(f"{path}.{key}", item, view)
    elif isinstance(value, TableBody):
        reserved = {f.name for f in value.fields if f.reserved}
        for name, col in value.columns.items():
            if name in reserved or name.startswith("_"):
                continue            # written blank whatever it held
            for i, cell in enumerate(col.tolist()):
                view[f"{path}.{name}[{i}]"] = cell
    elif isinstance(value, np.ndarray):
        for i, cell in enumerate(value.tolist()):
            view[f"{path}[{i}]"] = cell
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _flatten(f"{path}[{i}]", item, view)
    elif isinstance(value, Keyword):                     # nested (table's curves)
        for key, item in _field_view(value, collections=True).items():
            view[f"{path}.{key}"] = item
    elif is_dataclass(value):                            # e.g. a Parameter entry
        for f in fields(value):
            view[f"{path}.{f.name}"] = getattr(value, f.name)
    else:
        view[path] = value


def _nothing(value) -> bool:
    """A field left blank (as opposed to written as zero)."""
    return value is None or (isinstance(value, str) and not value.strip())


def _zero(value) -> bool:
    """An explicit numeric zero."""
    number, _ = _as_number(value)
    return number is not None and number == 0


# -- defaults ----------------------------------------------------------------------- #

_DEFAULTS: dict = {}
_AMBIGUOUS = object()


def _collect_defaults(thing, out: dict) -> None:
    """Gather ``{field name: default}`` from the cards/fields/rules ``thing`` holds."""
    from .core.card import Card
    from .core.field import Field

    if isinstance(thing, Field):
        fields_ = [thing]
    elif isinstance(thing, Card):
        fields_ = thing.fields
    elif isinstance(thing, (list, tuple)):
        for item in thing:
            _collect_defaults(item, out)
        return
    elif isinstance(thing, dict):
        for item in thing.values():
            _collect_defaults(item, out)
        return
    elif isinstance(getattr(thing, "cards", None), list):      # a material layout rule
        _collect_defaults(thing.cards, out)
        return
    else:
        return
    for f in fields_:
        if f.default is None or f.reserved:
            continue
        if out.setdefault(f.name, f.default) != f.default:
            out[f.name] = _AMBIGUOUS        # same name, different defaults: no claim


def _defaults_of(cls) -> dict:
    """What a blank field of ``cls`` stands for, by field name.

    In increasing priority: the defaults the keyword manual documents
    (``HBMToolbox.DynaParser.defaults``, verified against the class's
    cards), those the keyword's :class:`~HBMToolbox.DynaParser.core.field.Field`
    objects carry, and its ``compare_defaults``. A field none of them names has
    no known default: a blank against zero is then *indeterminate*.

    The dict also holds, under the key ``(ZERO, name)``, a ``True`` for every
    field whose text in the manual says that an explicit 0 means the default
    (``zero_means_default``; the class's ``compare_zero_means_default`` adds
    to them).
    """
    found = _DEFAULTS.get(cls)
    if found is None:
        from .defaults import documented_defaults, documented_zero_means_default
        found = {}
        for klass in cls.__mro__:
            for name, value in vars(klass).items():
                if not name.startswith("__") and name not in _DECLARATIONS:
                    _collect_defaults(value, found)
        found = {k: v for k, v in found.items() if v is not _AMBIGUOUS}
        found = {**documented_defaults(cls), **found,
                 **(getattr(cls, "compare_defaults", None) or {})}
        zeros = set(documented_zero_means_default(cls))
        zeros.update(getattr(cls, "compare_zero_means_default", ()) or ())
        found.update(((_ZERO, name), True) for name in zeros)
        _DEFAULTS[cls] = found
    return found


#: The class attributes that declare comparison behaviour: not cards to read defaults from.
_DECLARATIONS = frozenset({"compare_defaults", "compare_zero_means_default",
                           "compare_default_rules", "compare_collections",
                           "compare_set_columns", "compare_pool", "compare_singleton"})
#: Marks a ``(ZERO, field name)`` entry of :func:`_defaults_of`.
_ZERO = "zero means default"


def _default_for(path: str, defaults: dict):
    name = re.sub(r"\[.*$", "", path.rsplit(".", 1)[-1])
    return defaults.get(name)


def _zero_means_default(path: str, defaults: dict) -> bool:
    """Whether the manual's text says that an explicit 0 in this field is the default."""
    name = re.sub(r"\[.*$", "", path.rsplit(".", 1)[-1])
    return (_ZERO, name) in defaults


def _values_of(view: dict) -> dict:
    """``{field name: value}`` of a keyword's view -- what a default rule reads.

    The last segment of each unindexed path (``values.elform`` is ``elform``);
    for a name on several cards, the first. (:func:`_rule_defaults` adds the
    keyword's own name, upper case, as ``"$name"``.)
    """
    values: dict = {}
    for path, value in view.items():
        if "[" not in path:
            values.setdefault(path.rsplit(".", 1)[-1], value)
    return values


def _rule_defaults(keyword, view: dict) -> dict:
    """The value-dependent defaults of ``keyword``: ``{field name: default}``.

    Each rule of the class's ``compare_default_rules`` is called with the
    keyword's values (:func:`_values_of`) and the field name; it returns the
    default that holds for *these* values, or ``None`` when it cannot say.
    """
    rules = getattr(type(keyword), "compare_default_rules", None)
    if not rules:
        return {}
    values = _values_of(view)
    values["$name"] = str(getattr(keyword, "name", "")).upper()
    found = {}
    for name, rule in rules.items():
        try:
            value = rule(values, name)
        except (TypeError, ValueError, KeyError):
            value = None
        if value is not None:
            found[name] = value
    return found


def _plain_number(value):
    """``value`` as a float when it is a plain number (not a blank, text or ``&ref``)."""
    number, _ = _as_number(value)
    return None if number is None else float(number)


_THICKNESS_FIELD = re.compile(r"(?:^|\.)thic([1-4])$")


class _DeckContext:
    """What a blank field of one deck stands for where *another* keyword decides it.

    A field's own default and the rules of its keyword (:func:`_rule_defaults`)
    are read from the keyword alone. A few blanks the manual leaves to another
    keyword of the deck, and are read here, in the deck the blank is in:

    * ``*SECTION_SHELL`` ELFORM: "A nonzero value of ELFORM ... overrides the
      element formulation specified by THEORY in *CONTROL_SHELL" -- a blank or
      zero is THEORY (itself 2 by default);
    * ``*HOURGLASS`` IHQ: "EQ.0: See Remark 9" -- the IHQ of
      ``*CONTROL_HOURGLASS``; where that is not set either, the default
      depends on the element type and nothing is claimed;
    * a shell element's THIC1..THIC4: "If a THIC value is omitted or input as
      zero, the thickness will default to the value on the *SECTION_SHELL
      card" of its part (T2..T4 blank there are T1).
    """

    def __init__(self, deck) -> None:
        self.deck = deck
        self._controls: dict | None = None
        self._thickness: dict = {}

    def control(self, cls, field: str):
        """The value of ``field`` in the deck's (last) control keyword of class ``cls``,
        its documented default where blank, ``None`` where neither is a number."""
        if self._controls is None:
            self._controls = {}
            for kw in self.deck.keywords:
                if getattr(kw, "compare_singleton", False):
                    self._controls[type(kw)] = kw          # the last one counts
        kw = self._controls.get(cls)
        value = kw.values.get(field) if kw is not None else None
        if value is None:
            value = _defaults_of(cls).get(field)
        return _plain_number(value)

    def keyword_defaults(self, keyword) -> dict:
        """``{field: default}`` (and the ``(ZERO, field)`` marks) of ``keyword`` here."""
        from .keywords.control import ControlHourglass, ControlShell
        from .keywords.hourglass import HourglassKeyword
        from .keywords.section import SectionShellKeyword

        found: dict = {}
        if isinstance(keyword, SectionShellKeyword):
            theory = self.control(ControlShell, "theory")
            if theory:
                found["elform"] = int(theory)
            found[(_ZERO, "elform")] = True
        elif isinstance(keyword, HourglassKeyword):
            ihq = self.control(ControlHourglass, "ihq")
            if ihq:
                found["ihq"] = int(ihq)
            found[(_ZERO, "ihq")] = True
        return found

    def shell_thickness(self, pid, node: int):
        """The thickness at corner ``node`` (1..4) of the section of part ``pid``."""
        key = (pid, node)
        if key not in self._thickness:
            value = None
            part = self.deck.part(pid)
            section = self.deck.shell_section(getattr(part, "secid", None)) \
                if part is not None else None
            if section is not None:
                values = section.values
                t1 = _plain_number(values.get("t1"))
                value = _plain_number(values.get(f"t{node}")) if node > 1 else t1
                if not value:
                    value = t1
            self._thickness[key] = value
        return self._thickness[key]

    def element_default(self, family: str, column: str, columns: dict, row: int):
        """The default of one element's ``column`` here, as ``(default, zero)``, or ``None``."""
        match = _THICKNESS_FIELD.search(column)
        if family != "shell" or match is None or "pid" not in columns:
            return None
        pid = _int_of(_py(columns["pid"][row]))
        value = None if pid is None else self.shell_thickness(pid, int(match.group(1)))
        return None if value is None else (value, True)


def _classify(a, b, default, tol: Tolerance, coordinate: bool = False, zero: bool = False):
    """How two values differ: ``None`` (they do not), or ``"formal"`` /
    ``"indeterminate"`` / ``"changed"``.

    A blank (nothing at all, a field or a whole card the other side has and this
    one lacks) stands for the field's default in LS-DYNA, so against a value it
    depends on what the default is:

    * the default is known: the value equal to it is *formal* -- the same
      model; an explicit zero against a non-zero default is *indeterminate*
      (LS-DYNA reads a blank numeric field as 0 and puts the default in for it
      in most fields, so a 0 usually means the default -- but not in every
      field: a seatbelt slipring's LTIME 0 may be meant literally); any other
      value is *changed*;
    * the default is not known: an explicit zero is *indeterminate* -- most
      defaults are zero, but nothing here says this one is -- and any other
      value is *changed*.

    For the same reason two explicit values, a zero and the field's known
    non-zero default, are *indeterminate* rather than changed.

    Where an explicit zero *is* the default -- ``zero`` (the manual's text says
    so for this field) or ``tol.zero_is_default`` (the profile says so for
    every field) -- and the default is known and not zero, a zero is read as
    the default: the pair is then equal as far as that reading goes, which is
    *formal*, and otherwise judged as above with the default in place of the 0.
    """
    if _nothing(a) and _nothing(b):
        return None
    if _scalar_equal(a, b, tol, coordinate):
        return None
    if default is not None and (zero or tol.zero_is_default) and not _zero(default):
        a2 = default if _zero(a) else a
        b2 = default if _zero(b) else b
        if a2 is not a or b2 is not b:
            return _classify(a2, b2, default, tol, coordinate) or "formal"
    for blank, other in ((a, b), (b, a)):
        if _nothing(blank):
            if default is not None:
                if _scalar_equal(other, default, tol):
                    return "formal"
                return "indeterminate" if _zero(other) else "changed"
            return "indeterminate" if _zero(other) else "changed"
    if default is not None and not _zero(default):
        for zero_side, other in ((a, b), (b, a)):
            if _zero(zero_side) and _scalar_equal(other, default, tol):
                return "indeterminate"
    return "changed"


def _diff_views(va: dict, vb: dict, entity: str, tol: Tolerance, out: list,
                defaults: dict | None = None, prefix: str = "",
                defaults_b: dict | None = None) -> None:
    """Compare two ``{path: scalar}`` views; a path on one side only is blank on the other.

    A field one side lacks is a card (or column) it does not have, which LS-DYNA
    reads as blank -- so it is judged like a blank (:func:`_classify`): no
    difference when the present side is blank too, formal against a known
    default, indeterminate against an explicit zero, changed otherwise. Nothing
    is dropped for being zero.

    ``defaults`` are those of the old side, ``defaults_b`` of the new one when
    they differ (value-dependent defaults, :func:`_rule_defaults`): the default
    that counts is that of the side whose value is blank, or the zero one when
    both are written -- the blank (or zero) is read in *its* deck's context.
    """
    defaults = defaults or {}
    for key in sorted(va.keys() | vb.keys()):
        a, b = va.get(key), vb.get(key)
        default = _default_for(key, defaults)
        if defaults_b is not None:
            default = _pick_default(a, b, default, _default_for(key, defaults_b))
        kind = _classify(a, b, default, tol, False, _zero_means_default(key, defaults))
        if kind:
            out.append(Difference(kind, entity, prefix + key, a, b))


# -- identity ------------------------------------------------------------------------ #

_IDS = None


def _ids():
    """The id registry module (imported on first use: it imports every keyword module)."""
    global _IDS
    if _IDS is None:
        from .model import ids
        _IDS = ids
    return _IDS


def _int_of(value):
    return int(value) if isinstance(value, (int, np.integer)) and not isinstance(value, bool) \
        else None


def _heuristic_identity(keyword, name):
    """``(name, id, field)`` from the first id-like field (:data:`_ID_FIELDS`), else ``None``.

    Only for a keyword the id registry has no declaration for (one the parser
    does not model); a modelled class states its identity.
    """
    sources = (getattr(keyword, "values", None), getattr(keyword, "header", None))
    for source in sources:
        if isinstance(source, dict):
            for field in _ID_FIELDS:
                value = _int_of(source.get(field))
                if value is not None:
                    return (name, value), field
    for attr in ("sid", "lcid", "tbid", "gid", "cid"):   # set/curve/table/group/contact
        value = _int_of(getattr(keyword, attr, None))
        if value is not None:
            return (name, value), attr
    return None


def _declared_identity(keyword, name, fields):
    """``((name, id), field)`` from the first of ``fields`` the keyword holds, else ``None``."""
    sources = (getattr(keyword, "values", None), getattr(keyword, "header", None))
    for source in sources:
        if isinstance(source, dict):
            for field in fields:
                value = _int_of(source.get(field))
                if value is not None:
                    return (name, value), field
    for field in fields:
        value = _int_of(getattr(keyword, field, None))
        if value is not None:
            return (name, value), field
    return None


def _resolve_identity(keyword):
    """``(identity, id field)`` of a keyword for matching it across decks, or ``None``.

    In order of precedence:

    1. a composite rule (:data:`_COMPOSITE_ID_FIELDS`): ``(name, (id, id))``;
    2. ``identity_fields == ()``: the class says it has no id of its own;
    3. the id registry (:mod:`~HBMToolbox.DynaParser.model.ids`), which says
       which scalar field *defines* an id of which kind: ``(kind, id)``. The
       kind is the id's namespace, shared by every keyword that defines it --
       a ``*MAT_ELASTIC 7`` that became a ``*MAT_RIGID 7`` is one material,
       whose type changed, and ``*SET_NODE 1`` is not ``*SET_PART 1``. When the
       class also declares ``identity_fields``, the defining field named there
       wins (the first listed);
    4. the class's own ``identity_fields``: ``(name, id)``, for a field the
       registry knows only as a reference (``*MAT_ADD_EROSION``'s MID) or a
       contact's CID, which nothing refers to;
    5. for a keyword the registry has no declaration for (not modelled): the
       first id-like field of :data:`_ID_FIELDS`.

    Bulk definitions (nodes, elements) and keywords that define no id have none.
    """
    name = _compare_name(keyword)
    composite = _COMPOSITE_ID_FIELDS.get(name.upper())
    if composite is not None:
        for source in (getattr(keyword, "values", None), getattr(keyword, "header", None)):
            if isinstance(source, dict):
                key = tuple(source.get(field) for field in composite)
                if all(isinstance(v, (int, np.integer)) for v in key):
                    return (name, tuple(int(v) for v in key)), composite[0]
        return None
    declared = keyword.identity_fields
    if declared is not None and not declared:
        return None
    refs = _ids().refs_for(keyword)
    if refs is None:
        if declared is None:
            return _heuristic_identity(keyword, name)
        return _declared_identity(keyword, name, declared)
    defines = [r for r in refs if r.role == _ids().DEFINES and r.scalar]
    if defines:
        if declared is not None:
            defines.sort(key=lambda r: declared.index(r.name) if r.name in declared
                         else len(declared))
            defines = [r for r in defines if r.name in declared]
        for ref in defines:
            value = ref.read_one(keyword)
            if value is not None:
                return (ref.kind, value), ref.name
    if declared is not None:
        return _declared_identity(keyword, name, declared)
    return None


def _identity(keyword, *, legacy: bool = False):
    """A ``(namespace, id)`` key for matching a keyword across decks, or ``None``.

    See :func:`_resolve_identity`. ``legacy`` is the exact-comparison helpers'
    reading (:func:`changed_files`): the writer's canonical name and the
    heuristic alone, unchanged.
    """
    if legacy:
        return _legacy_identity(keyword)
    found = _resolve_identity(keyword)
    return None if found is None else found[0]


def _label(ident, keyword) -> str:
    """The report label of an identity: ``<compare name> <id>`` of this keyword.

    A pairing by id namespace can join two keywords of different names (a
    material whose type changed): the label is that of the keyword it is made
    from, the new one where there is one.
    """
    return f"{_compare_name(keyword)} {ident[1]}"


def _legacy_identity(keyword):
    """The identity :func:`changed_files` / :func:`share_unchanged` use (exact, heuristic)."""
    name = keyword.canonical_name
    composite = _COMPOSITE_ID_FIELDS.get(name.upper())
    sources = (getattr(keyword, "values", None), getattr(keyword, "header", None))
    if composite is not None:
        for source in sources:
            if isinstance(source, dict):
                key = tuple(source.get(field) for field in composite)
                if all(isinstance(v, (int, np.integer)) for v in key):
                    return (name, tuple(int(v) for v in key))
        return None
    for source in sources:
        if isinstance(source, dict):
            for field in _ID_FIELDS:
                value = source.get(field)
                if isinstance(value, (int, np.integer)):
                    return (name, int(value))
    for attr in ("sid", "lcid", "tbid", "gid", "cid"):
        value = getattr(keyword, attr, None)
        if isinstance(value, (int, np.integer)):
            return (name, int(value))
    return None


# -- per-category comparison --------------------------------------------------- #

def _py(value):
    """Convert a numpy scalar to a plain Python scalar (for clean diffs)."""
    return value.item() if isinstance(value, np.generic) else value


#: The ``*NODE`` columns compared (besides the id itself).
_NODE_FIELDS = ("x", "y", "z", "tc", "rc")


def _stack_columns(blocks: list[dict], names) -> tuple[dict, set]:
    """Concatenate each named column across ``blocks``; keep field order.

    Returns ``(columns, partial)`` where ``partial`` names the columns some block
    lacked (a plain ``*ELEMENT_SHELL`` among ``_THICKNESS`` ones). Those are
    filled with ``None``, not zero: the record dicts this replaces simply had no
    such key there, so ``fa.get(field)`` compared as ``None`` -- which differs
    from a real 0.0 and must keep doing so. ``partial`` lets the add/remove
    payload drop them again, so it lists exactly the fields the old dict had.
    """
    out: dict = {}
    partial: set = set()
    for name in names:
        present = [name in b for b in blocks]
        if not any(present):
            continue
        if all(present):
            out[name] = np.concatenate([b[name] for b in blocks])
        else:
            partial.add(name)
            out[name] = np.concatenate([
                np.asarray(b[name], dtype=object) if name in b
                else np.full(b["__n__"], None, dtype=object)
                for b in blocks])
    return out, partial


def _dedupe_last(ids: np.ndarray, cols: dict) -> tuple[np.ndarray, dict]:
    """Keep each id's LAST row, preserving row order (the dict-fill semantics).

    How many rows were dropped is ``len(ids)`` before minus after: the caller
    reports it, a repeated node or element id is not a model LS-DYNA accepts.

    In numpy: the first occurrence of each id in the *reversed* array is its
    last in the original. It was a Python loop over every node and element of
    the deck -- 2.2 million iterations to find, usually, that no id repeats.
    """
    if not len(ids):
        return ids, cols
    _, first_in_reversed = np.unique(ids[::-1], return_index=True)
    rows = np.sort(len(ids) - 1 - first_in_reversed)
    if len(rows) == len(ids):
        return ids, cols                   # nothing repeated: nothing to take
    return ids[rows], {n: c[rows] for n, c in cols.items()}


def _node_groups(deck) -> dict:
    """``{"node": (keys, columns, partial)}`` over every ``*NODE`` block."""
    blocks = []
    for kw in deck.keywords:
        if isinstance(kw, NodeKeyword) and len(kw.table):
            cols = kw.table.columns
            block = {n: cols[n] for n in _NODE_FIELDS if n in cols}
            block["__n__"] = len(kw.table)
            block["__ids__"] = np.asarray(cols["nid"], dtype=np.int64)
            blocks.append(block)
    if not blocks:
        return {}
    ids = np.concatenate([b["__ids__"] for b in blocks])
    cols, partial = _stack_columns(blocks, _NODE_FIELDS)
    rows = len(ids)
    ids, cols = _dedupe_last(ids, cols)
    return {"node": (ids, cols, partial, int, _defaults_of(NodeKeyword), rows - len(ids))}


#: The ``*NODE`` columns that are lengths, compared within the absolute ``eps``.
_COORDINATES = frozenset({"x", "y", "z"})


#: Column prefix per shell option table; the thickness card keeps the ``thic.``
#: it has always had.
_OPTION_PREFIX = {"thickness": "thic", "thickness_midside": "thic"}


def _element_groups(deck) -> dict:
    """``{family: (keys, columns, partial)}`` over every element block.

    Grouped by element *family* -- the identity is ``(family, id)`` -- so a beam's
    record never picks up a shell's columns. The keyword name rides along as the
    ``*type`` column and the shell's interleaved option cards as columns of
    their own (``thic.*``, ``offset.*``, ``scalar_nodes.*``), so every
    comparable value is a column and the comparison stays vectorised. Field
    order follows the keyword's own ``FIELDS``, so the add/remove payload reads
    as it did when it was built row by row.
    """
    by_family: dict = {}
    classes: dict = {}
    for kw in deck.keywords:
        if not (isinstance(kw, _ElementKeyword) and len(kw.table)):
            continue
        n = len(kw.table)
        block = {"*type": np.full(n, kw.name, dtype=object)}
        for f in kw.FIELDS:
            block[f.name] = kw.table.column(f.name)
        option_tables = getattr(kw, "option_tables", None)
        for attr, body in (option_tables() if option_tables else {}).items():
            prefix = _OPTION_PREFIX.get(attr, attr)
            for f in body.fields:
                if not f.reserved:
                    block[f"{prefix}.{f.name}"] = body.column(f.name)
        block["__n__"] = n
        block["__ids__"] = np.asarray(kw.ids, dtype=np.int64)
        by_family.setdefault(kw.kind, []).append(block)
        classes.setdefault(kw.kind, set()).add(type(kw))

    groups: dict = {}
    for family, blocks in by_family.items():
        names: list = []
        for b in blocks:                       # union, first-seen order
            names.extend(k for k in b if not k.startswith("__") and k not in names)
        ids = np.concatenate([b["__ids__"] for b in blocks])
        cols, partial = _stack_columns(blocks, names)
        rows = len(ids)
        ids, cols = _dedupe_last(ids, cols)
        groups[family] = (ids, cols, partial,
                          lambda e, family=family: (family, e),
                          _shared_defaults(classes[family]), rows - len(ids))
    return groups


def _shared_defaults(classes) -> dict:
    """The defaults of several keyword classes, minus the fields they disagree on."""
    found: dict = {}
    for cls in sorted(classes, key=lambda c: c.__name__):
        for name, value in _defaults_of(cls).items():
            if found.setdefault(name, value) != value:
                found[name] = _AMBIGUOUS
    return {k: v for k, v in found.items() if v is not _AMBIGUOUS}


#: Element keyword options that only say which data cards follow; the data is
#: compared column by column, so a block written with or without them is the
#: same element. (``_BETA`` and ``_MCID`` are not: they say what the shared
#: column means, and ``_BETA`` reads a blank angle otherwise than ``_THICKNESS``.)
_DATA_OPTIONS = frozenset({"THICKNESS", "OFFSET"})


def _element_type(name) -> tuple:
    """An element keyword's name without :data:`_DATA_OPTIONS` (and ``_TITLE``)."""
    return tuple(p for p in str(name).upper().split("_")
                 if p not in _DATA_OPTIONS and p != "TITLE")


def _pick_default(a, b, default_a, default_b):
    """The default a pair of values is judged by: that of the side that is blank,
    or the zero one when both are written -- a blank is read in its own deck."""
    if default_a != default_b and (_nothing(b) or (_zero(b) and not _nothing(a))):
        return default_b
    return default_a


def _parameter_value(entry):
    """What a ``*PARAMETER`` definition holds: its number, else its text.

    The parameter keeps its value as the text it was written with, but an
    ``R`` / ``I`` definition *declares* it a number, so ``1.0`` and ``1.00``
    are one value. An expression, a ``C`` parameter and a value that does not
    read as its declared type stay text.
    """
    if not entry.is_expression:
        try:
            if entry.ptype.upper() == "I":
                return int(entry.raw)
            if entry.ptype.upper() == "R":
                return float(entry.raw)
        except ValueError:
            pass
    return entry.raw


def _duplication_flag(deck) -> int:
    """DFLAG of the deck's ``*PARAMETER_DUPLICATION`` (the last one), else 1."""
    flag = 1
    for kw in (*deck.keywords, *deck.model_unsupported):
        if kw.name.strip().upper() != "*PARAMETER_DUPLICATION":
            continue
        for line in getattr(kw, "body_lines", ()):
            text = str(line).split("$", 1)[0].replace(",", " ").split()
            if text:
                with contextlib.suppress(ValueError):
                    flag = int(float(text[0]))
                break
    return flag


def _parameter_records(deck, notes: list | None = None) -> tuple[dict, dict]:
    """``({NAME: record}, {NAME: name as written})`` of the ``*PARAMETER`` definitions.

    The input is case insensitive, so a parameter is its name in upper case. A
    name defined twice keeps the definition LS-DYNA keeps: the first ("EQ.1:
    issue a warning and ignore the new definition (default)"), or the last
    where ``*PARAMETER_DUPLICATION`` accepts the new one (DFLAG 2 or 4);
    ``notes`` receives a line for each such name. (``*PARAMETER_LOCAL`` and
    ``_MUTABLE`` are not modelled: their blocks are compared as text.)
    """
    later_wins = _duplication_flag(deck) in (2, 4)
    records: dict = {}
    names: dict = {}
    repeated: Counter = Counter()
    for kw in deck.keywords:
        if isinstance(kw, _ParameterBase):
            for entry in kw.entries:
                key = entry.name.strip().upper()
                if key in records:
                    repeated[key] += 1
                    if not later_wins:
                        continue
                names[key] = entry.name.strip()
                records[key] = {"ptype": str(entry.ptype).upper(),
                                "raw": _parameter_value(entry),
                                "is_expression": entry.is_expression}
    if notes is not None:
        for key, n in sorted(repeated.items()):
            notes.append(f"parameter {names[key]}: defined {n + 1} times, the "
                         + ("last" if later_wins else "first") + " one counts")
    return records, names


def _column_unequal(a: np.ndarray, b: np.ndarray, tol: Tolerance,
                    coordinate: bool = False) -> np.ndarray:
    """Boolean mask of the rows where columns ``a`` and ``b`` differ.

    Mirrors :func:`_scalar_equal` a whole column at a time: exact for integers
    and text, the tolerance profile for reals (``eps`` for a ``coordinate``
    column). Object columns (parameter references, text) fall back to the
    per-cell rule, which is what they need anyway -- they are rare, so the loop
    is not on the hot path.
    """
    if a.dtype == object or b.dtype == object:
        # `a == b` implies _scalar_equal (exact equality satisfies every rule),
        # so only the cells that differ *raw* can still need the scalar rule --
        # two reals within the tolerance. Screening with numpy first keeps the
        # Python loop off the equal-deck path entirely.
        candidates = np.nonzero(np.asarray(a != b, dtype=bool))[0]
        mask = np.zeros(len(a), dtype=bool)
        for i in candidates.tolist():
            mask[i] = not _scalar_equal(a[i], b[i], tol, coordinate)
        return mask
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
        fa, fb = a.astype(np.float64), b.astype(np.float64)
        with np.errstate(invalid="ignore"):
            if coordinate:
                close = np.abs(fa - fb) <= tol.eps
            else:
                close = np.abs(fa - fb) <= tol.atol + tol.rtol * np.maximum(np.abs(fa),
                                                                             np.abs(fb))
        return ~(close | (fa == fb) | (np.isnan(fa) & np.isnan(fb)))
    return a != b


def _row_payload(cols: dict, partial: set, i: int) -> dict:
    """One row as the ``{field: value}`` dict the add/remove diffs carry.

    Fields the row's own block never had (``partial``, filled with ``None`` to
    keep the columns rectangular) are dropped again, so the payload lists exactly
    the keys the per-row dict used to hold.
    """
    return {name: _py(col[i]) for name, col in cols.items()
            if not (name in partial and col[i] is None)}


def _compare_column_groups(groups_a: dict, groups_b: dict, label, tol: Tolerance,
                           out: list, coordinates=frozenset(), context=None,
                           notes: list | None = None) -> None:
    """Compare two ``{group: (ids, columns, partial, key, defaults, repeated)}`` sets
    of columnar records.

    *ids* is the group's ``int64`` id array, aligned with *columns*; *key* turns
    one id into the record's identity (a node's id itself, an element's
    ``(family, id)``), which is what the report names and orders by.

    Vectorised end to end: matching the two sides is ``intersect1d`` / ``isin``
    over the id arrays and each field is one numpy comparison. Only the rows
    that end up *in* the report become Python objects -- they used to be built
    for every node and element of both decks (a list of keys, a dict of
    positions and two sets, 2.2 million entries a side), and every common id
    was sorted by its string form to fix an order that only the differing
    rows need.

    Emission order is unchanged: all removed, then all added, then all
    changed, each with the ids sorted by the string form of their identity and,
    within an id, the fields sorted by name. Iterating the groups in sorted
    order reproduces that global order, because a group's name leads its keys'
    string form (``"('beam', 17)"`` sorts before ``"('shell', 2)"``).

    ``coordinates`` names the columns compared within ``tol.eps`` (a node's
    ``x`` / ``y`` / ``z``); the others follow the relative profile. A cell that
    differs is classified like any field (:func:`_classify`), against the
    group's ``defaults`` (those of its keyword classes): a blank (a column one
    side lacks, a block without the option card) against the default is
    formal, against a zero indeterminate. ``context(side, group, column,
    columns, row)`` (``side`` 0 for ``groups_a``) may name a default that
    depends on the rest of that side's deck, as ``(default, zero means
    default)``, or ``None``. The ``*type`` column (an element's keyword) differs
    formally where the names differ by :data:`_DATA_OPTIONS` alone.

    ``repeated`` counts the rows dropped for an id that occurs twice (the last
    one is kept); ``notes`` receives a line for each group that had any.
    """
    families = sorted(set(groups_a) | set(groups_b))
    none = np.empty(0, dtype=np.int64)

    prepared = {}
    for side, groups in (("old", groups_a), ("new", groups_b)):
        for fam, group in sorted(groups.items()):
            if group[5] and notes is not None:
                notes.append(f"{side} deck: {fam}: {group[5]} row(s) dropped for a "
                             "repeated id, the last one counts")
    for fam in families:
        ia, ca, pa, key_a, da, _ = groups_a.get(fam, (none, {}, set(), None, {}, 0))
        ib, cb, pb, key_b, db, _ = groups_b.get(fam, (none, {}, set(), None, {}, 0))
        prepared[fam] = (ia, ca, pa, ib, cb, pb, key_a or key_b, {**db, **da})

    def in_report_order(ids: np.ndarray, rows: np.ndarray, key) -> list:
        """``(identity, row)`` for *rows*, ordered by the identity's string form."""
        keyed = [(key(v), r) for v, r in zip(ids[rows].tolist(), rows.tolist(),
                                             strict=True)]
        keyed.sort(key=lambda pair: str(pair[0]))
        return keyed

    for fam in families:
        ia, ca, pa, ib, _, _, key, _ = prepared[fam]
        gone = np.nonzero(~np.isin(ia, ib, assume_unique=True))[0]
        for identity, row in in_report_order(ia, gone, key):
            out.append(Difference("removed", label(identity), None,
                                  _row_payload(ca, pa, row), None))
    for fam in families:
        ia, _, _, ib, cb, pb, key, _ = prepared[fam]
        new = np.nonzero(~np.isin(ib, ia, assume_unique=True))[0]
        for identity, row in in_report_order(ib, new, key):
            out.append(Difference("added", label(identity), None, None,
                                  _row_payload(cb, pb, row)))

    for fam in families:
        ia, ca, _, ib, cb, _, key, defaults = prepared[fam]
        common, take_a, take_b = np.intersect1d(ia, ib, assume_unique=True,
                                                return_indices=True)
        if not len(common):
            continue

        # One vectorised pass per field; masks[field][i] says whether row i differs.
        # A field present on only one side differs everywhere, as the dict form's
        # `fa.get(field)` vs `fb.get(field)` (None against a value) also reported.
        masks: dict[str, np.ndarray] = {}
        for name in sorted(set(ca) | set(cb)):
            if name in ca and name in cb:
                masks[name] = _column_unequal(ca[name][take_a], cb[name][take_b], tol,
                                              name in coordinates)
            else:
                # Present on one side only. The dict form compared fa.get(name)
                # against fb.get(name), so this differs exactly where the side
                # that has the column holds a real value -- a row that never had
                # the field (None on both sides) was no difference at all.
                col = ca[name][take_a] if name in ca else cb[name][take_b]
                masks[name] = np.array([v is not None for v in col], dtype=bool)
        if not masks:
            continue

        any_diff = np.zeros(len(common), dtype=bool)
        for mask in masks.values():
            any_diff |= mask
        for identity, i in in_report_order(common, np.nonzero(any_diff)[0], key):
            entity = label(identity)
            for name in sorted(masks):
                if not masks[name][i]:
                    continue
                va = _py(ca[name][take_a[i]]) if name in ca else None
                vb = _py(cb[name][take_b[i]]) if name in cb else None
                if name == "*type":
                    kind = "formal" if _element_type(va) == _element_type(vb) else "changed"
                    out.append(Difference(kind, entity, name, va, vb))
                    continue
                default = _default_for(name, defaults)
                zero = _zero_means_default(name, defaults)
                if context is not None:
                    found = (context(0, fam, name, ca, take_a[i]),
                             context(1, fam, name, cb, take_b[i]))
                    if found[0] or found[1]:
                        da, za = found[0] or (default, zero)
                        db, zb = found[1] or (default, zero)
                        default, zero = _pick_default(va, vb, da, db), za or zb
                kind = _classify(va, vb, default, tol, name in coordinates, zero)
                if kind:
                    out.append(Difference(kind, entity, name, va, vb))


def _compare_records(old: dict, new: dict, label, tol: Tolerance, out: list) -> None:
    """Compare two ``{id: {field: value}}`` maps (nodes / elements / parameters)."""
    for key in sorted(old.keys() - new.keys(), key=str):
        out.append(Difference("removed", label(key), None, old[key], None))
    for key in sorted(new.keys() - old.keys(), key=str):
        out.append(Difference("added", label(key), None, None, new[key]))
    for key in sorted(old.keys() & new.keys(), key=str):
        fa, fb = old[key], new[key]
        for field in sorted(set(fa) | set(fb)):
            kind = _classify(fa.get(field), fb.get(field), None, tol)
            if kind:
                out.append(Difference(kind, label(key), field,
                                      fa.get(field), fb.get(field)))


def _entries(deck, notes: list | None = None) -> list:
    """``[(keyword, identity or None)]`` for the card keywords, in deck order.

    Every keyword but the bulk ones (nodes, elements, parameters: compared
    column-wise), the structural markers (:data:`_STRUCTURAL_MARKERS`) and the
    keyed-row tables (:func:`_compare_keyed_rows`). The keywords the parser
    does not model (``deck.unsupported``) are in: their text is compared.
    Blocks that LS-DYNA reads together are joined and a replaced definition is
    left out (:func:`_pooled`; ``notes`` receives what was done).
    """
    keywords = []
    for kw in (*deck.keywords, *deck.model_unsupported):
        if isinstance(kw, (NodeKeyword, _ElementKeyword, _ParameterBase)):
            continue
        if kw.name.upper() in _STRUCTURAL_MARKERS or _is_keyed(kw):
            continue
        keywords.append(kw)
    return [(kw, _identity(kw)) for kw in _pooled(keywords, notes)]


def _pooled(keywords: list, notes: list | None = None) -> list:
    """``keywords`` as LS-DYNA reads them together, in deck order.

    Of a keyword defined once per model (``compare_singleton``) only the last
    block counts. The blocks of a keyword whose collection accumulates
    (``compare_pool``) -- with the same name and id, or, without an id, the
    same header values -- become one keyword, a copy of the first block holding
    the collections of all of them in deck order. ``notes`` receives a line for
    each replaced definition and each joined keyword whose blocks' headers differ.
    """
    singles: dict = {}
    for i, kw in enumerate(keywords):
        if getattr(kw, "compare_singleton", False):
            singles.setdefault(_compare_name(kw), []).append(i)
    dropped: set = set()
    for name, where in singles.items():
        if len(where) > 1:
            dropped.update(where[:-1])
            if notes is not None:
                notes.append(f"{name}: defined {len(where)} times, the last one counts")

    pools: dict = {}
    order: list = []
    for i, kw in enumerate(keywords):
        if i in dropped:
            continue
        attr = getattr(kw, "compare_pool", None)
        if not attr:
            order.append(kw)
            continue
        ident = _identity(kw)
        key = (_compare_name(kw), attr, ident) if ident is not None else \
            (_compare_name(kw), attr, None, _signature(_field_view(kw)))
        if key not in pools:
            pools[key] = []
            order.append(key)
        pools[key].append(kw)
    out = []
    for item in order:
        if not isinstance(item, tuple):
            out.append(item)
            continue
        blocks = pools[item]
        out.append(_joined(blocks, item[1]))
        if len(blocks) > 1 and notes is not None and \
                len({_signature(_field_view(b)) for b in blocks}) > 1:
            label = item[0] if item[2] is None else f"{item[0]} {item[2][1]}"
            notes.append(f"{label}: {len(blocks)} blocks joined, their headers differ; "
                         "the first block's is compared")
    return out


def _joined(blocks: list, attr: str):
    """One keyword holding the ``attr`` collections of ``blocks`` in order (a copy)."""
    if len(blocks) == 1:
        return blocks[0]
    parts = [getattr(b, attr) for b in blocks]
    if all(isinstance(p, np.ndarray) for p in parts):
        value = np.concatenate(parts)
    else:
        value = [item for part in parts for item in part]
    joined = copy.copy(blocks[0])
    vars(joined)[attr] = value
    return joined


def _collisions(*entry_lists) -> frozenset:
    """The identities that more than one keyword of a deck has.

    A reference taken for an id, or a deck that repeats one, makes keywords
    collide. They must not be paired by that identity -- the index would keep
    one of them and the comparison never look at the rest -- and since the
    other deck's keyword with the same identity cannot tell which of them it
    answers to, the identity is given up on both sides: its keywords are
    matched by content, like those that have no id.
    """
    out: set = set()
    for entries in entry_lists:
        counts = Counter(ident for _, ident in entries if ident is not None)
        out.update(ident for ident, n in counts.items() if n > 1)
    return frozenset(out)


def _keyword_index(deck, skip=frozenset()) -> dict:
    """Index the id-keyed non-node/element/parameter keywords by identity.

    Keywords with no id are left out -- they cannot be matched one deck at a time;
    see :func:`_match_unkeyed`. ``*KEYWORD`` / ``*END`` are left out too: see
    :data:`_STRUCTURAL_MARKERS`. So are the identities in ``skip`` and any this
    deck has more than once: those keywords are matched by content as well, and
    none is ever overwritten.
    """
    entries = _entries(deck)
    skip = skip | _collisions(entries)
    return {ident: kw for kw, ident in entries if ident is not None and ident not in skip}


def _unkeyed_groups(deck, skip=frozenset()) -> dict:
    """``{name: [keyword, ...]}`` for the keywords with no id, in deck order."""
    entries = _entries(deck)
    skip = skip | _collisions(entries)
    groups: dict = {}
    for kw, ident in entries:
        if ident is None or ident in skip:
            groups.setdefault(_compare_name(kw), []).append(kw)
    return groups


def _canonical(value):
    """``value`` with numpy scalars as plain ones, containers as tuples (for a digest)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(v) for v in value)
    return value


def _digest(value) -> str:
    """A digest of ``value`` that does not depend on the process.

    Python's ``hash()`` of text is salted per process (``PYTHONHASHSEED``), so a
    fingerprint built on it is not one that survives a restart; this is a
    SHA-256 over the canonical ``repr``.
    """
    return hashlib.sha256(repr(_canonical(value)).encode("utf-8")).hexdigest()


def _signature(view: dict, keyword=None) -> tuple:
    """A hashable fingerprint of a field view, for pairing identical blocks.

    With the ``keyword`` the view came from, its collections are in the
    fingerprint too (the view leaves them out), as a digest of their content.
    The fingerprint is the same in every process (:func:`_digest`).
    """
    items = [(key, str(_py(value))) for key, value in view.items()]
    if keyword is not None:
        for attr, mode in _apart(keyword).items():
            items.append((f"~{attr}", _digest(_collection_content(keyword, attr, mode))))
    return tuple(sorted(items))


def _pair_by_similarity(left_old, left_new, sigs_old, sigs_new, pair) -> tuple:
    """Pair leftover blocks by how many field values they share, best pair first.

    Quadratic in the leftovers, hence :data:`_SIMILARITY_LIMIT`; a pair sharing
    nothing at all is not paired here, it is left to the positional fallback.
    """
    items_old = {i: set(sigs_old[i]) for i in left_old}
    items_new = {j: set(sigs_new[j]) for j in left_new}
    scored = sorted((-len(items_old[i] & items_new[j]), i, j)
                    for i in left_old for j in left_new)
    used_old: set = set()
    used_new: set = set()
    for score, i, j in scored:
        if score == 0 or i in used_old or j in used_new:
            continue
        pair[i] = j
        used_old.add(i)
        used_new.add(j)
    return ([i for i in left_old if i not in used_old],
            [j for j in left_new if j not in used_new])


def _pair_blocks(sigs_old: list, sigs_new: list, name: str, notes: list | None,
                 positional: bool = True) -> list:
    """Pair the same-named blocks of two decks by content: ``pair[i]`` is the index in
    the new list of old block ``i`` (``None`` when it has no partner).

    The three passes of :func:`_match_unkeyed`: identical fingerprints, the
    leftovers by similarity, then (unless ``positional`` is false) what is still
    left in order of appearance. ``notes`` receives a line for each guessing pass.
    """
    pair: list = [None] * len(sigs_old)
    by_signature: dict = {}
    for j, sig in enumerate(sigs_new):
        by_signature.setdefault(sig, deque()).append(j)
    for i, sig in enumerate(sigs_old):
        queue = by_signature.get(sig)
        if queue:
            pair[i] = queue.popleft()

    taken = {j for j in pair if j is not None}
    left_old = [i for i, j in enumerate(pair) if j is None]
    left_new = [j for j in range(len(sigs_new)) if j not in taken]
    if left_old and left_new and \
            max(len(left_old), len(left_new)) <= _SIMILARITY_LIMIT:
        before = len(left_old)
        left_old, left_new = _pair_by_similarity(left_old, left_new,
                                                 sigs_old, sigs_new, pair)
        # a single leftover on each side has no other partner to be confused with
        if notes is not None and len(left_old) < before and \
                not len(sigs_old) == len(sigs_new) == 1:
            notes.append(f"{name}: {before - len(left_old)} block(s) paired by similarity")
    if positional:
        # strict=False: these are the leftovers on each side and their counts
        # differ whenever the two decks gained/lost different numbers of blocks;
        # pairing as many as possible is the point.
        for i, j in zip(left_old, left_new, strict=False):
            pair[i] = j
        if notes is not None and left_old and left_new:
            notes.append(f"{name}: {min(len(left_old), len(left_new))} block(s) "
                         "paired by position")
    return pair


def _match_unkeyed(old, new, notes: list | None = None) -> list:
    """Match the id-less keywords of two decks: ``[(label, kw_a, kw_b, va, vb)]``.

    A keyword with no id (``*CONTROL_*``, an unsupported block, a keyword whose
    identity collides with another's, ...) has nothing to be matched by but its
    *content* and its position --
    and position is not part of the model: the same two blocks written in the
    other order describe the same thing, so matching them by ordinal alone reports
    both of them as changed, which is noise. Same-named blocks are therefore
    paired in three passes:

    1. **identical content** -- fingerprints present on both sides are paired off
       whatever their positions, so a pure reordering cancels out;
    2. **the leftovers by similarity** -- the pair sharing the most field values
       first, so a block that was both moved *and* edited still meets its
       counterpart and reports the edited field rather than a wholesale rewrite;
    3. **whatever is still left, in order of appearance** -- the old behaviour,
       which is all there is to go on once content says nothing.

    ``kw_a`` / ``kw_b`` is ``None`` for a block only the new / only the old deck
    has; ``va`` / ``vb`` are their field views (already built here, so the caller
    need not build them again). The label keeps the ``<name> #<n>`` form, ``n``
    counting within the name, by position in the old deck where there is one.

    Pairs made by the second and third pass are guesses; ``notes`` (when given)
    receives one line for each name and pass that made any.
    """
    skip = _collisions(_entries(old), _entries(new))
    groups_old, groups_new = _unkeyed_groups(old, skip), _unkeyed_groups(new, skip)
    matches: list = []
    for name in sorted(set(groups_old) | set(groups_new)):
        old_list = groups_old.get(name, [])
        new_list = groups_new.get(name, [])
        views_old = [_field_view(kw) for kw in old_list]
        views_new = [_field_view(kw) for kw in new_list]
        sigs_old = [_signature(v, kw) for v, kw in zip(views_old, old_list, strict=True)]
        sigs_new = [_signature(v, kw) for v, kw in zip(views_new, new_list, strict=True)]

        pair = _pair_blocks(sigs_old, sigs_new, name, notes)

        matched = {j for j in pair if j is not None}
        for i, j in enumerate(pair):
            matches.append((f"{name} #{i}", old_list[i],
                            None if j is None else new_list[j],
                            views_old[i], None if j is None else views_new[j]))
        extra = [j for j in range(len(new_list)) if j not in matched]
        for k, j in enumerate(extra):
            matches.append((f"{name} #{len(old_list) + k}", None, new_list[j],
                            None, views_new[j]))
    return matches


# -- collections --------------------------------------------------------------------- #

def _merged_ranges(ranges) -> list:
    """Inclusive ``(beg, end)`` ranges merged to the fewest that cover the same ids."""
    spans = sorted((min(int(b), int(e)), max(int(b), int(e))) for b, e in ranges)
    merged: list = []
    for beg, end in spans:
        if merged and beg <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((beg, end))
    return merged


def _table_rows(table: TableBody) -> tuple:
    """``(column names, [row tuple, ...])`` of a table, minus the unused columns."""
    reserved = {f.name for f in table.fields if f.reserved}
    names = [n for n in table.columns if n not in reserved and not n.startswith("_")]
    return names, list(zip(*(table.columns[n].tolist() for n in names), strict=True))


def _sequence_rows(value) -> tuple:
    """``(column names or None, rows, items)`` for a ``"sequence"`` collection.

    A table has named columns; a list has one entry per row and no names -- a
    set option becomes ``(option, ids)``, a transformation option ``(option,
    operands...)``, a tuple its values, a text line ``(line,)``, a nested
    keyword (a table's curve) the sorted ``(path, value)`` pairs of its fields.
    ``items`` are the entries themselves where a row is a keyword (so that two
    paired ones can be compared field by field), else ``None``.
    """
    if isinstance(value, TableBody):
        names, rows = _table_rows(value)
        return names, rows, None
    rows = []
    items = list(value) if any(isinstance(v, Keyword) for v in value) else None
    for item in value:
        if isinstance(item, Keyword):
            rows.append(tuple(sorted(_field_view(item, collections=True).items(),
                                     key=lambda kv: kv[0])))
        elif hasattr(item, "option") and hasattr(item, "ids"):         # a SetOption
            if item.option:
                rows.append((item.option, tuple(item.ids)))
            else:                       # a card that did not parse: its text is all there is
                rows.append(("", *item.write(10)))
        elif hasattr(item, "option") and hasattr(item, "operands"):    # a TransformOption
            rows.append((item.option, *item.operands))
        elif isinstance(item, str):
            rows.append((item.rstrip(),))
        elif isinstance(item, (tuple, list)):
            rows.append(tuple(item))
        else:
            rows.append((item,))
    return None, rows, items


def _collection_content(keyword, attr: str, mode: str):
    """The content of a collection reduced to what its semantics compares (hashable)."""
    value = getattr(keyword, attr, None)
    if value is None:
        return None
    if mode == "set":
        return tuple(sorted_unique(np.asarray(value, dtype=np.int64)).tolist())
    if mode == "ranges":
        return tuple(_merged_ranges(value))
    return tuple(_sequence_rows(value)[1])


def _row_key(row, tol: Tolerance) -> tuple:
    """A row as something to align on: reals rounded to the tolerance, the rest exact.

    Rounding is only to *find* the alignment (to as many significant digits as
    ``rtol`` asks for, else to the ``atol`` grid); two values within the
    tolerance that fall either side of a rounding step align as a replaced row
    and are then judged by :func:`_scalar_equal`, so the alignment never decides
    equality.
    """
    digits = None
    if tol.rtol > 0:
        digits = max(1, int(-math.log10(tol.rtol)))
    out = []
    for v in row:
        if isinstance(v, float):
            if v != v:
                out.append("nan")
            elif v in (float("inf"), float("-inf")) or (digits is None and tol.atol <= 0):
                out.append(v)
            elif digits is not None:
                out.append(float(f"{v:.{digits}g}"))
            else:
                out.append(round(v / tol.atol))
        elif isinstance(v, ParameterRef):
            out.append(str(v))
        else:
            out.append(v)
    return tuple(out)


def _same_table(a: TableBody, b: TableBody, tol: Tolerance) -> bool:
    """Whether two tables hold the same values (the fast path, a numpy pass per column)."""
    if len(a) != len(b) or a.columns.keys() != b.columns.keys():
        return False
    reserved = {f.name for f in a.fields if f.reserved}
    for name, col in a.columns.items():
        if name in reserved or name.startswith("_"):
            continue
        if _column_unequal(col, b.columns[name], tol).any():
            return False
    return True


def _diff_sequence(attr: str, old, new, entity: str, tol: Tolerance, out: list,
                   defaults: dict) -> None:
    """Compare two ordered collections, aligned so an inserted row is one difference.

    Rows are aligned with :class:`difflib.SequenceMatcher`; equal runs are
    skipped, a replaced run is compared field by field at the new positions
    (the rows of the shorter side first, the rest added / removed), an insertion
    or deletion is one added / removed difference per row, ``field`` being
    ``<attr>[<index>]`` (old index for a removed row, new for an added one).
    Past :data:`_SEQUENCE_LIMIT` rows the alignment is skipped: everything is
    one replaced run, position by position.
    """
    if isinstance(old, TableBody) and isinstance(new, TableBody) and _same_table(old, new, tol):
        return
    names_a, rows_a, items_a = _sequence_rows(old)
    names_b, rows_b, items_b = _sequence_rows(new)
    names = names_b or names_a
    keys_a = [_row_key(r, tol) for r in rows_a]
    keys_b = [_row_key(r, tol) for r in rows_b]
    if keys_a == keys_b:
        return
    if max(len(rows_a), len(rows_b)) > _SEQUENCE_LIMIT:
        ops = [("replace", 0, len(rows_a), 0, len(rows_b))]
    else:
        ops = SequenceMatcher(None, keys_a, keys_b, autojunk=False).get_opcodes()

    def payload(row):
        if items_a is not None or items_b is not None:      # a nested keyword's fields
            return dict(row)
        if names is not None:
            return dict(zip(names, row, strict=False))
        return row[0] if len(row) == 1 else row

    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        paired = min(i2 - i1, j2 - j1) if tag == "replace" else 0
        for k in range(paired):
            ra, rb, j = rows_a[i1 + k], rows_b[j1 + k], j1 + k
            if items_a is not None and items_b is not None:      # nested keywords
                ka, kb = items_a[i1 + k], items_b[j1 + k]
                _diff_views(_field_view(ka, collections=True),
                            _field_view(kb, collections=True), entity, tol, out,
                            {**_defaults_of(type(ka)), **_defaults_of(type(kb))},
                            prefix=f"{attr}[{j}].")
                continue
            for c in range(max(len(ra), len(rb))):
                va = ra[c] if c < len(ra) else None
                vb = rb[c] if c < len(rb) else None
                if names is not None:
                    path = f"{attr}.{names[c]}[{j}]"
                else:
                    path = f"{attr}[{j}]" + (f"[{c}]" if max(len(ra), len(rb)) > 1 else "")
                kind = _classify(va, vb, _default_for(path, defaults), tol, False,
                                 _zero_means_default(path, defaults))
                if kind:
                    out.append(Difference(kind, entity, path, va, vb))
        for i in range(i1 + paired, i2):
            out.append(Difference("removed", entity, f"{attr}[{i}]", payload(rows_a[i]), None))
        for j in range(j1 + paired, j2):
            out.append(Difference("added", entity, f"{attr}[{j}]", None, payload(rows_b[j])))


def _diff_ranges(a: list, b: list, attr: str, entity: str, out: list) -> None:
    """Two merged range lists: the ids only one side covers, as ranges."""
    if a == b:
        return
    only_a, only_b = _range_minus(a, b), _range_minus(b, a)
    if only_a:
        out.append(Difference("removed", entity, attr, only_a, None))
    if only_b:
        out.append(Difference("added", entity, attr, None, only_b))


def _range_minus(a: list, b: list) -> list:
    """The parts of merged inclusive ranges ``a`` that merged ranges ``b`` do not cover."""
    out = []
    j = 0
    for beg, end in a:
        while j < len(b) and b[j][1] < beg:
            j += 1
        k = j
        while beg <= end:
            if k >= len(b) or b[k][0] > end:
                out.append((beg, end))
                break
            if b[k][0] > beg:
                out.append((beg, b[k][0] - 1))
            beg = b[k][1] + 1
            k += 1
    return out


def _collection_views(keyword, attrs) -> dict:
    """The collections ``attrs`` of ``keyword`` flattened by position (``{path: scalar}``)."""
    view: dict = {}
    for attr in attrs:
        value = getattr(keyword, attr, None)
        if value is not None:
            _flatten(attr, value, view)
    return view


def _id_ranges(ids) -> list:
    """Sorted ids as the fewest inclusive ``(beg, end)`` ranges that hold them."""
    ids = sorted_unique(np.asarray(ids, dtype=np.int64))
    if not ids.size:
        return []
    cuts = np.nonzero(np.diff(ids) != 1)[0]
    begins = np.concatenate(([ids[0]], ids[cuts + 1]))
    ends = np.concatenate((ids[cuts], [ids[-1]]))
    return list(zip(begins.tolist(), ends.tolist(), strict=True))


def _member_attrs(kw_a, kw_b):
    """``(attr_a, mode_a, attr_b, mode_b)`` where one keyword lists the members of a
    set and the other gives them as ranges (``*SET_NODE_LIST`` and
    ``*SET_NODE_LIST_GENERATE`` of one id), else ``None``. Not for ``_ADD``,
    whose ids are those of other sets."""
    if "_ADD" in _compare_name(kw_a) or "_ADD" in _compare_name(kw_b):
        return None
    found = []
    for kw in (kw_a, kw_b):
        members = [(a, m) for a, m in _apart(kw).items() if m in ("set", "ranges")]
        if len(members) != 1:
            return None
        found.extend(members[0])
    # one attribute with two meanings is no shared one: compared by position
    return tuple(found) if found[1] != found[3] and found[0] != found[2] else None


def _as_ranges(keyword, attr: str, mode: str) -> list:
    value = getattr(keyword, attr, None)
    if value is None:
        return []
    return _merged_ranges(value) if mode == "ranges" else _id_ranges(value)


def _diff_collections(kw_a, kw_b, entity: str, tol: Tolerance, out: list) -> None:
    """Compare the collections two matched keywords declare (see ``compare_collections``).

    A collection one side does not hold is empty there. Members given as a list
    on one side and as ranges on the other are compared as the ids they cover,
    reported as ranges.
    """
    modes = _apart(kw_a)
    members = _member_attrs(kw_a, kw_b) if type(kw_a) is not type(kw_b) else None
    if members is not None:
        attr_a, mode_a, attr_b, mode_b = members
        a, b = _as_ranges(kw_a, attr_a, mode_a), _as_ranges(kw_b, attr_b, mode_b)
        _diff_ranges(a, b, "ranges" if mode_b == "ranges" else attr_b, entity, out)
        rest_a = {k: m for k, m in _apart(kw_a).items() if k != attr_a}
        rest_b = {k: m for k, m in _apart(kw_b).items() if k != attr_b}
        _diff_views(_collection_views(kw_a, rest_a), _collection_views(kw_b, rest_b),
                    entity, tol, out)
        return
    if type(kw_a) is not type(kw_b):
        # Paired by name or id namespace but read into different classes (a raw
        # block against a modeled one, a material of another type): what both
        # declare with the same semantics is compared by it, the rest has no
        # shared meaning, so it is compared by position rather than not at all.
        modes_b = _apart(kw_b)
        modes = {a: m for a, m in modes.items() if modes_b.get(a) == m}
        _diff_views(_collection_views(kw_a, _apart(kw_a).keys() - modes.keys()),
                    _collection_views(kw_b, modes_b.keys() - modes.keys()),
                    entity, tol, out)
    defaults = _defaults_of(type(kw_a))
    for attr, mode in modes.items():
        old, new = getattr(kw_a, attr, None), getattr(kw_b, attr, None)
        if old is None and new is None:
            continue
        if old is None or new is None:            # not there is empty
            empty = new if old is None else old
            empty = empty[:0] if isinstance(empty, (np.ndarray, TableBody)) else []
            old, new = (empty, new) if old is None else (old, empty)
        if mode == "set":
            a = sorted_unique(np.asarray(old, dtype=np.int64))
            b = sorted_unique(np.asarray(new, dtype=np.int64))
            only_a, only_b = a[~in_sorted(a, b)], b[~in_sorted(b, a)]
            if only_a.size:
                out.append(Difference("removed", entity, attr, only_a.tolist(), None))
            if only_b.size:
                out.append(Difference("added", entity, attr, None, only_b.tolist()))
        elif mode == "ranges":
            _diff_ranges(_merged_ranges(old), _merged_ranges(new), attr, entity, out)
        elif mode == "sequence":
            _diff_sequence(attr, old, new, entity, tol, out, defaults)


def _label_columns(keyword, columns: tuple) -> tuple:
    """The names a keyed row is labelled by: the columns, spelled as the variant says.

    A ``_SET`` variant shares the node variant's table, whose key column is
    called ``nid``; there the value is a set id, and the report names it as
    LS-DYNA does (``nsid``) through the class's ``compare_set_columns``.
    """
    renamed = getattr(type(keyword), "compare_set_columns", None) or {}
    if not renamed or "_SET" not in keyword.name.upper():
        return columns
    return tuple(renamed.get(c, c) for c in columns)


def _same_header(view_a: dict, view_b: dict, defaults: dict, tol: Tolerance) -> bool:
    """Whether two block headers are the same values: within the tolerance, a
    blank equal to its known default."""
    found: list = []
    _diff_views(view_a, view_b, "", tol, found, defaults)
    return all(d.kind == "formal" for d in found)


def _keyed_pools(deck, tol: Tolerance) -> dict:
    """``{(name, id_value): [[header view, key columns, tables, first keyword], ...]}``.

    The rows of every block with the same name, the same id (for an ``_ID``
    block) *and the same header* are one pool: how rows are divided into blocks
    is layout, what the block itself holds (a heading, a header card) is not,
    so blocks that differ in it are pools of their own and are never compared on
    their first block alone. Headers are the same as values are
    (:func:`_same_header`), not as text. The pools of one name and id are in
    deck order.
    """
    pools: dict = {}
    for kw in deck.keywords:
        if not _is_keyed(kw):
            continue
        for attr, mode in _collections_of(kw).items():
            if mode.startswith("keyed"):
                group = pools.setdefault((_compare_name(kw), getattr(kw, "id_value", None)), [])
                view = _field_view(kw)
                defaults = _defaults_of(type(kw))
                for pool in group:
                    if _same_header(pool[0], view, defaults, tol):
                        break
                else:
                    columns = tuple(mode.partition(":")[2].split(","))
                    pool = [view, columns, [], kw]
                    group.append(pool)
                pool[2].append(getattr(kw, attr))
    return pools


def _pair_pools(pools_old: list, pools_new: list, label: str, notes: list,
                tol: Tolerance) -> list:
    """``[(old pool or None, new pool or None)]`` for the pools of one name and id.

    Pools with the same header (:func:`_same_header`) meet; the leftovers, whose
    headers differ, are paired in order -- the header is then reported as
    changed, not every row as removed and added again -- and say so in ``notes``.
    """
    paired: list = [None] * len(pools_old)
    taken: set = set()
    for i, pool in enumerate(pools_old):
        defaults = _defaults_of(type(pool[3]))
        for j, other in enumerate(pools_new):
            if j not in taken and _same_header(pool[0], other[0], defaults, tol):
                paired[i] = j
                taken.add(j)
                break
    left_new = deque(j for j in range(len(pools_new)) if j not in taken)
    for i, j in enumerate(paired):
        if j is None and left_new:
            paired[i] = left_new.popleft()
            notes.append(f"{label}: blocks with different headers paired by position")
    pairs = [(pool, None if j is None else pools_new[j])
             for pool, j in zip(pools_old, paired, strict=True)]
    pairs.extend((None, pools_new[j]) for j in left_new)
    return pairs


def _keyed_rows(blocks: list, key_columns: tuple) -> tuple:
    """``(key tuples, {column: values})`` pooled over ``blocks``, as Python lists."""
    names = [n for n in _table_rows(blocks[0])[0] if n not in key_columns] if blocks else []
    keys: list = []
    cols: dict = {n: [] for n in names}
    for block in blocks:
        n_rows = len(block)
        if n_rows:
            keys.extend(zip(*(block.columns[c].tolist() for c in key_columns), strict=True))
        for n in names:
            cols[n].extend(block.columns[n].tolist() if n in block.columns
                           else [None] * n_rows)
    return keys, cols


def _by_key(keys: list, cols: dict) -> dict:
    """``{(key, occurrence): {column: value}}`` -- a repeated key keeps every row.

    The rows of a repeated key are numbered in the order of their content, not
    of the deck: two constraints on one node written the other way round are
    the same model, so they must meet their counterparts.
    """
    seen: Counter = Counter()
    rows: dict = {}
    order = range(len(keys))
    if len(set(keys)) != len(keys):
        order = sorted(order, key=lambda i: (repr(keys[i]), tuple(
            repr(_py(col[i])) for col in cols.values())))
    for i in order:
        key = keys[i]
        rows[(key, seen[key])] = {n: col[i] for n, col in cols.items()}
        seen[key] += 1
    return rows


def _compare_by_column(blocks_a: list, blocks_b: list, key: str, label,
                       tol: Tolerance, out: list, defaults: dict | None = None) -> bool:
    """The vectorised path of :func:`_compare_keyed_rows`; False when it does not apply.

    It applies when the key is an integer column in every block and no key is
    repeated on either side -- which a table of a million initial velocities
    nearly always is. Then it is the node comparison.
    """
    groups = []
    for blocks in (blocks_a, blocks_b):
        if not all(key in b.columns and b.columns[key].dtype.kind in "iu" for b in blocks):
            return False
        if not blocks:
            groups.append({})
            continue
        names = [n for n in _table_rows(blocks[0])[0] if n != key]
        parts = []
        for b in blocks:
            block = {n: b.columns[n] for n in names if n in b.columns}
            block["__n__"] = len(b)
            block["__ids__"] = np.asarray(b.columns[key], dtype=np.int64)
            parts.append(block)
        ids = np.concatenate([p["__ids__"] for p in parts])
        if len(sorted_unique(ids)) != len(ids):
            return False
        cols, partial = _stack_columns(parts, names)
        groups.append({"rows": (ids, cols, partial, lambda v: v, defaults or {}, 0)})
    _compare_column_groups(groups[0], groups[1], label, tol, out)
    return True


def _compare_keyed_rows(old, new, tol: Tolerance, out: list, notes: list) -> None:
    """Compare the rows of the keyed tables, each row an entity named by its key.

    Pooled over blocks (:func:`_keyed_pools`); a key that occurs twice keeps
    both rows (the later ones get ``#<n>``). A table whose key is one integer
    column that no row repeats is compared a column at a time, like nodes.
    """
    pools_old, pools_new = _keyed_pools(old, tol), _keyed_pools(new, tol)
    for group in sorted(set(pools_old) | set(pools_new), key=str):
        name, id_value = group
        base = name if id_value is None else f"{name} {id_value}"
        pairs = _pair_pools(pools_old.get(group, []), pools_new.get(group, []), base, notes,
                            tol)
        for n, (entry_a, entry_b) in enumerate(pairs):
            prefix = base if n == 0 else f"{base} #{n}"
            _, columns, _, first = entry_a or entry_b
            names = _label_columns(first, columns)
            defaults = _defaults_of(type(first))

            if entry_a and entry_b:        # what the block itself holds (heading, ...)
                _diff_views(_field_view(entry_a[3]), _field_view(entry_b[3]),
                            prefix, tol, out, defaults)

            def label(key, prefix=prefix, names=names) -> str:
                key = key if isinstance(key, tuple) else (key,)
                return f"{prefix} " + ",".join(f"{c}={v}" for c, v in zip(names, key,
                                                                          strict=True))

            blocks_a = entry_a[2] if entry_a else []
            blocks_b = entry_b[2] if entry_b else []
            if len(columns) == 1 and _compare_by_column(blocks_a, blocks_b, columns[0],
                                                        label, tol, out, defaults):
                continue
            keys_a, cols_a = _keyed_rows(blocks_a, columns)
            keys_b, cols_b = _keyed_rows(blocks_b, columns)
            rows_a, rows_b = _by_key(keys_a, cols_a), _by_key(keys_b, cols_b)

            def numbered(ident, label=label) -> str:
                key, occurrence = ident
                return label(key) + (f" #{occurrence}" if occurrence else "")

            for ident in sorted(rows_a.keys() - rows_b.keys(), key=str):
                out.append(Difference("removed", numbered(ident), None, rows_a[ident], None))
            for ident in sorted(rows_b.keys() - rows_a.keys(), key=str):
                out.append(Difference("added", numbered(ident), None, None, rows_b[ident]))
            for ident in sorted(rows_a.keys() & rows_b.keys(), key=str):
                _diff_views(rows_a[ident], rows_b[ident], numbered(ident), tol, out,
                            defaults)


_ID_OPTION = re.compile(r"_ID(?=_|$)")


def _pair_id_option(removed: list, added: list, compare_pair, diffs: list,
                    notes: list) -> tuple:
    """Pair a removed with an added keyword that differ by the ``_ID`` option.

    A contact that gained (or lost) its ``_ID`` is the same contact that was
    given an id (or had it taken away), not one removed and another added. Among
    the keywords left over -- ``removed`` / ``added`` are ``[(label, keyword)]``
    -- those of one family (the name without ``_ID``) and one class, one with the
    option and one without, are paired by content as :func:`_match_unkeyed` does
    (identical, then most alike; never by position, since a leftover that shares
    nothing is not the same keyword). The pair is one entity named after the
    keyword that has the id, with a ``changed`` difference on the id field
    (``cid``: ``None`` -> id, or the reverse) and the differences of every other
    field. Returns the ``(removed, added)`` that found no partner.
    """
    by_family: dict = {}
    for side, items in ((0, removed), (1, added)):
        for index, (_, kw) in enumerate(items):
            name = _compare_name(kw)
            by_family.setdefault(_ID_OPTION.sub("", name, count=1), []).append(
                (side, index, bool(_ID_OPTION.search(name)), kw))
    gone_old: set = set()
    gone_new: set = set()
    for family in sorted(by_family):
        members = by_family[family]
        for with_id_old in (False, True):        # the old side lacks / has the option
            lefts = [m for m in members if m[0] == 0 and m[2] == with_id_old]
            rights = [m for m in members if m[0] == 1 and m[2] != with_id_old]
            if not lefts or not rights:
                continue
            classes = {type(m[3]) for m in lefts} & {type(m[3]) for m in rights}
            for klass in sorted(classes, key=lambda c: c.__name__):
                lefts_k = [m for m in lefts if type(m[3]) is klass]
                rights_k = [m for m in rights if type(m[3]) is klass]
                _pair_family(family, lefts_k, rights_k, with_id_old, compare_pair,
                             diffs, notes, gone_old, gone_new)
    return ([item for i, item in enumerate(removed) if i not in gone_old],
            [item for i, item in enumerate(added) if i not in gone_new])


def _pair_family(family: str, lefts: list, rights: list, with_id_old: bool, compare_pair,
                 diffs: list, notes: list, gone_old: set, gone_new: set) -> None:
    """One class of :func:`_pair_id_option`: ``lefts`` (old) against ``rights`` (new)."""
    found = {}
    for member in (*lefts, *rights):
        id_side = member[0] == 0 if with_id_old else member[0] == 1
        if id_side:
            resolved = _resolve_identity(member[3])
            if resolved is None:
                return                      # no id value to report: leave them as they are
            found[(member[0], member[1])] = resolved

    field = next(iter(found.values()))[1]       # one class: one id field

    def view_of(member):
        view = _field_view(member[3])
        for key in (field, f"values.{field}", f"header.{field}"):
            view.pop(key, None)
        return view

    views_l = [view_of(m) for m in lefts]
    views_r = [view_of(m) for m in rights]
    sigs_l = [_signature(v, m[3]) for v, m in zip(views_l, lefts, strict=True)]
    sigs_r = [_signature(v, m[3]) for v, m in zip(views_r, rights, strict=True)]
    pair = _pair_blocks(sigs_l, sigs_r, family, None, positional=False)
    count = 0
    for i, j in enumerate(pair):
        if j is None:
            continue
        left, right = lefts[i], rights[j]
        ident = (found[(left[0], left[1])] if with_id_old else found[(right[0], right[1])])[0]
        keyword = left[3] if with_id_old else right[3]
        label = _label(ident, keyword)
        old_id, new_id = (ident[1], None) if with_id_old else (None, ident[1])
        diffs.append(Difference("changed", label, field, old_id, new_id))
        compare_pair(label, left[3], right[3], views_l[i], views_r[j])
        gone_old.add(left[1])
        gone_new.add(right[1])
        count += 1
    if count:
        notes.append(f"{family}: {count} keyword(s) paired by content across the "
                     "_ID option")


def compare(old, new, *, eps: float = DEFAULT_EPS, rtol: float = DEFAULT_RTOL,
            atol: float = 0.0, zero_is_default: bool = False) -> ComparisonReport:
    """Compare two decks on the value level; see the module docstring.

    Parameters
    ----------
    old, new : Deck
        The decks to compare.
    eps : float
        Absolute tolerance of node coordinates (``abs(a - b) <= eps``); they are
        lengths, so one number fits them all. Defaults to :data:`DEFAULT_EPS`.
    rtol, atol : float
        Tolerance of every other real: equal when ``abs(a - b) <= atol + rtol *
        max(abs(a), abs(b))``. Relative by default (:data:`DEFAULT_RTOL`),
        because a density in t/mm^3 and a Young's modulus in MPa live eleven
        orders of magnitude apart; ``atol`` defaults to 0. Integers and text
        are always exact, and ``eps=0, rtol=0, atol=0`` compares everything
        exactly.
    zero_is_default : bool
        Read an explicit 0 as the field's known default, like a blank, for every
        field that has one (decks from pre-processors that write all cards as
        zeros). Off (the default), a 0 stands for the default only where the
        manual's text says so (``zero_means_default``); elsewhere a 0 against a
        blank or the default is *indeterminate*. A 0 read this way against a
        blank or the default is listed as *formal*.
    """
    tol = Tolerance(eps, rtol, atol, zero_is_default)
    diffs: list[Difference] = []
    notes: list[str] = []
    contexts = (_DeckContext(old), _DeckContext(new))

    # Nodes and elements are the bulk of a deck and live in numpy columns, so they
    # are compared column-wise (see _compare_columns) rather than a dict per row.
    _compare_column_groups(_node_groups(old), _node_groups(new),
                           lambda nid: f"node {nid}", tol, diffs, _COORDINATES, notes=notes)
    _compare_column_groups(
        _element_groups(old), _element_groups(new), lambda key: f"{key[0]} {key[1]}",
        tol, diffs, notes=notes,
        context=lambda side, *args: contexts[side].element_default(*args))
    read_old, read_new = [], []
    params_old, names_old = _parameter_records(old, read_old)
    params_new, names_new = _parameter_records(new, read_new)
    notes.extend(f"old deck: {n}" for n in read_old)
    notes.extend(f"new deck: {n}" for n in read_new)
    _compare_records(params_old, params_new,
                     lambda key: f"parameter {names_new.get(key) or names_old[key]}",
                     tol, diffs)

    read_old, read_new = [], []
    skip = _collisions(_entries(old, read_old), _entries(new, read_new))
    notes.extend(f"old deck: {n}" for n in read_old)
    notes.extend(f"new deck: {n}" for n in read_new)
    for ident in sorted(skip, key=str):
        notes.append(f"{ident[0]} {ident[1]}: the identity occurs more than once, "
                     "its keywords are matched by content")
    index_old, index_new = _keyword_index(old, skip), _keyword_index(new, skip)
    # the id-less blocks cannot be indexed per deck -- they are matched between
    # the decks by content, so that reordering them is not a difference
    unkeyed = _match_unkeyed(old, new, notes)

    def compare_pair(name, kw_a, kw_b, view_a, view_b) -> None:
        # a value-dependent default is read in the context of the side that is blank
        base = {**_defaults_of(type(kw_a)), **_defaults_of(type(kw_b))}
        rules_a = {**_rule_defaults(kw_a, view_a), **contexts[0].keyword_defaults(kw_a)}
        rules_b = {**_rule_defaults(kw_b, view_b), **contexts[1].keyword_defaults(kw_b)}
        _diff_views(view_a, view_b, name, tol, diffs, {**base, **rules_a},
                    defaults_b={**base, **rules_b} if (rules_a or rules_b) else None)
        _diff_collections(kw_a, kw_b, name, tol, diffs)

    removed = [(_label(key, index_old[key]), index_old[key])
               for key in sorted(index_old.keys() - index_new.keys(), key=str)]
    removed += [(name, kw_a) for name, kw_a, kw_b, _, _ in unkeyed if kw_b is None]
    added = [(_label(key, index_new[key]), index_new[key])
             for key in sorted(index_new.keys() - index_old.keys(), key=str)]
    added += [(name, kw_b) for name, kw_a, kw_b, _, _ in unkeyed if kw_a is None]
    removed, added = _pair_id_option(removed, added, compare_pair, diffs, notes)

    for name, _ in removed:
        diffs.append(Difference("removed", name, None, None, None))
    for name, _ in added:
        diffs.append(Difference("added", name, None, None, None))

    for key in sorted(index_old.keys() & index_new.keys(), key=str):
        kw_a, kw_b = index_old[key], index_new[key]
        name = _label(key, kw_b)
        if _compare_name(kw_a) != _compare_name(kw_b):
            # one id namespace, so one entity whose keyword changed (a material
            # of another type): the views are then compared as far as they go.
            # A set listed on one side and generated on the other is the same
            # set written otherwise: its members decide.
            kind = "formal" if _member_attrs(kw_a, kw_b) else "changed"
            diffs.append(Difference(kind, name, "keyword",
                                    _compare_name(kw_a), _compare_name(kw_b)))
        compare_pair(name, kw_a, kw_b, _field_view(kw_a), _field_view(kw_b))
    for name, kw_a, kw_b, view_a, view_b in unkeyed:
        if kw_a is not None and kw_b is not None:
            compare_pair(name, kw_a, kw_b, view_a, view_b)
    _compare_keyed_rows(old, new, tol, diffs, notes)

    def of_kind(*kinds) -> list:
        return [d for d in diffs if d.kind in kinds]

    return ComparisonReport(
        [d for d in diffs if d.kind not in ("formal", "indeterminate")], eps,
        of_kind("formal"), of_kind("indeterminate"), notes, rtol, atol,
        zero_is_default=zero_is_default)


# -- which files and which kinds of keyword changed ------------------------------ #

@dataclass
class FileChanges:
    """What :func:`changed_files` found: where two versions of a deck differ.

    ``files`` names the include files (``""`` for a deck without an include
    tree) whose keywords differ; ``kinds`` says of what sort -- ``"node"``,
    ``"element"`` (connectivity, part ids, thicknesses: what a drawing is built
    from), or the keyword's name for everything else (``"*PART"``,
    ``"*MAT_ELASTIC"``). ``aligned`` is False when the two decks could not be
    walked side by side (a file added, removed or renamed): then every file of
    either deck is in ``files`` and ``kinds`` holds ``"node"`` and ``"element"``,
    so a caller that redraws on less rebuilds instead.
    """

    files: set = _field(default_factory=set)
    kinds: set = _field(default_factory=set)
    aligned: bool = True

    @property
    def equal(self) -> bool:
        return not self.files

    @property
    def geometry(self) -> bool:
        """Whether the elements (and so the drawing's cells) differ, not only values."""
        return "element" in self.kinds

    @property
    def nodes(self) -> bool:
        return "node" in self.kinds


def changed_files(old, new) -> FileChanges:
    """Which include files of ``new`` differ from ``old``, and in what sort of keyword.

    For two versions of one deck -- a copy (:func:`copy.deepcopy`) that was
    changed, or a deck read back from what one was written to: the files are
    paired by name, their keywords by id (a part by its pid) or else by name
    and order (the node and element blocks), and compared **exactly** (a node
    moved by 1e-9 differs). The order of keywords within a file is not
    compared: the writer settles on its own. Linear in the model and vectorised over the node and
    element tables -- a fraction of a second on a body model, where
    :func:`compare` builds one :class:`Difference` per changed value.
    """
    out = FileChanges()
    pairs = _file_pairs(old, new)
    if pairs is None:
        out.aligned = False
        out.files = {f for deck in (old, new) for f, _ in _files_of(deck)}
        out.kinds = {"node", "element"}
        return out
    for name, kws_a, kws_b in pairs:
        kws_a = [kw for kw in kws_a if kw.name.upper() not in _STRUCTURAL_MARKERS]
        kws_b = [kw for kw in kws_b if kw.name.upper() not in _STRUCTURAL_MARKERS]
        changed = set()
        by_key_a, by_key_b = _by_identity(kws_a), _by_identity(kws_b)
        for key in by_key_a.keys() | by_key_b.keys():
            list_a, list_b = by_key_a.get(key, []), by_key_b.get(key, [])
            for kw_a, kw_b in zip(list_a, list_b, strict=False):
                if not _same(kw_a, kw_b):
                    changed |= {_kind(kw_a), _kind(kw_b)}
            for kw in list_a[len(list_b):] + list_b[len(list_a):]:
                changed.add(_kind(kw))
        if changed:
            out.files.add(name)
            out.kinds |= changed
    return out


def _files_of(deck) -> list:
    tree = getattr(deck, "includes", None)
    if tree is None:
        return [("", list(deck.keywords))]
    files = [(inc, list(inc.keywords)) for inc in tree]
    # A keyword just added (deck.add) is in no file yet; the writer puts it into
    # the master, so it counts as the master's.
    filed = {id(kw) for _, keywords in files for kw in keywords}
    loose = [kw for kw in deck.keywords if id(kw) not in filed]
    return [(inc.filename, keywords + loose if inc is tree.master else keywords)
            for inc, keywords in files]


def _file_pairs(old, new):
    files_a, files_b = _files_of(old), _files_of(new)
    if [f for f, _ in files_a] != [f for f, _ in files_b]:
        return None
    return [(f, a, b) for (f, a), (_, b) in zip(files_a, files_b, strict=True)]


def _by_identity(keywords) -> dict:
    """``{identity or name: [keyword, ...]}``, each list in the file's order."""
    out: dict = {}
    for kw in keywords:
        out.setdefault(_identity(kw, legacy=True) or kw.canonical_name, []).append(kw)
    return out


def _kind(keyword) -> str:
    if isinstance(keyword, NodeKeyword):
        return "node"
    if isinstance(keyword, _ElementKeyword):
        return "element"
    return keyword.name.upper()


def _same(a, b) -> bool:
    """Exact equality of two keywords' values, arrays compared whole."""
    if a is b:                                     # an array two versions share
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        try:
            return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
        except TypeError:                          # an object column
            return all(_same(x, y) for x, y in zip(a.tolist(), b.tolist(), strict=True))
    if isinstance(a, TableBody):
        return (len(a) == len(b) and a.columns.keys() == b.columns.keys()
                and all(_same(a.columns[k], b.columns[k]) for k in a.columns))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return a == b or (a != a and b != b)       # NaN is itself here
    if hasattr(a, "__dict__") and not isinstance(a, type):
        skip = _SKIP_ATTRS - {"name"} if isinstance(a, Keyword) else ()
        va = {k: v for k, v in vars(a).items() if k not in skip}
        vb = {k: v for k, v in vars(b).items() if k not in skip}
        return _same(va, vb)
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def share_unchanged(old, new) -> int:
    """Let ``new`` use ``old``'s arrays wherever they hold the same values; the bytes saved.

    For two versions of one deck kept side by side (a workspace's snapshots):
    keywords paired as :func:`changed_files` pairs them, and every node,
    element, layer or other table column -- and any other array a keyword
    holds -- that is equal in both becomes one array. A version of a body model
    then costs what changed in it, not the whole deck again (a copy of 5 x
    THUMS is 0.9 GB).

    The shared arrays are made **read-only**: the two decks must not be changed
    in place any more -- a change would land in both. Take a
    :func:`copy.deepcopy` to change one (its arrays are writable again).
    """
    before = dict(_files_of(old))                  # a file that came or went: the others' still
    saved = 0
    for name, kws_b in _files_of(new):
        kws_a = before.get(name, ())
        by_key_a, by_key_b = _by_identity(kws_a), _by_identity(kws_b)
        for key, list_b in by_key_b.items():
            for kw_a, kw_b in zip(by_key_a.get(key, ()), list_b, strict=False):
                if type(kw_a) is type(kw_b):
                    saved += _share_arrays(vars(kw_a), vars(kw_b))
    return saved


def _share_arrays(a: dict, b: dict) -> int:
    saved = 0
    for name, value_b in b.items():
        value_a = a.get(name)
        if isinstance(value_a, TableBody) and isinstance(value_b, TableBody):
            saved += _share_arrays(value_a.columns, value_b.columns)
        elif (isinstance(value_a, np.ndarray) and isinstance(value_b, np.ndarray)
              and value_a is not value_b and value_a.shape == value_b.shape
              and value_a.dtype == value_b.dtype and _same(value_a, value_b)):
            value_a.setflags(write=False)
            b[name] = value_a
            saved += value_b.nbytes
    return saved
