"""Every keyword the parser knows, by family, and what of each a deck holds.

The keyword manager of a viewer asks three things of a deck, and this module
answers them without a window:

* :func:`known_rows` -- every keyword the parser reads into a class of its own,
  grouped by *family*, the first token of the name (``CONTROL``, ``DATABASE``,
  ``ELEMENT``, ``CONTACT``, ``INITIAL``, ``LOAD``, ``MAT`` ...);
* :func:`catalogue` -- those families and keywords with how many of each a
  deck defines, the deck's own keywords added where the parser knows them only
  by their family (``*CONTACT_...``) or not at all;
* :func:`entries` -- the keywords of one row, sorted by their own id.

**A row is a keyword, its options left to its editor.** A keyword the parser
reads into a class of its own is one row, whatever options its name carries:
the names the same class reads that *begin* with the class's keyword are its
options (``*NODE_THICKNESS_SET_GENERATE``, ``*PART_CONTACT_INERTIA``,
``*ELEMENT_SHELL_THICKNESS`` and ``*SET_NODE_LIST_TITLE`` are rows
``*NODE_THICKNESS``, ``*PART``, ``*ELEMENT_SHELL``, ``*SET_NODE``). The
several names one class reads are one row too where they share more than
their family -- the joint types are the row ``*CONSTRAINED_JOINT``,
``*BOUNDARY_SPC_NODE`` / ``_SET`` the row ``*BOUNDARY_SPC``, the type an
option chosen in the editor (:func:`row_variants`) -- and so are
``*CONSTRAINED_EXTRA_NODES_NODE`` / ``_SET``, two classes
(:data:`JOINED_ROWS`). Not the names that share only their family
(``*DATABASE_GLSTAT`` and ``*DATABASE_ELOUT`` are output files of their own),
nor names whose common
part is another keyword (``*DEFINE_TABLE_3D`` .. ``_9D``). A material's number is
its name (``*MAT_024`` is ``*MAT_PIECEWISE_LINEAR_PLASTICITY``). A family the
parser reads by prefix alone (``*CONTACT_``) keeps its types apart, losing only
``_ID`` and ``_TITLE``, as does a name the parser does not know.

**Materials, sections and control cards are one row each**
(:data:`ONE_ROW_FAMILIES`): a material's type -- ``ELASTIC``,
``PIECEWISE_LINEAR_PLASTICITY`` -- is chosen like an option, and a model's
materials are looked at as one list, so every ``*MAT_<type>`` is the row
``*MAT``, every ``*SECTION_<type>`` the row ``*SECTION`` and every
``*CONTROL_<topic>`` the row ``*CONTROL``, the type left in the entry's
``options``. The additions to a
material (``*MAT_ADD_EROSION``, ``*MAT_ADD_DAMAGE_GISSMO``) are no material
type and keep rows of their own.

**Sets are one row per kind of member** (:func:`set_row`): ``*SET_NODE_LIST``,
``*SET_NODE_LIST_GENERATE``, ``*SET_NODE_ADD`` and ``*SET_NODE_GENERAL`` are the
row ``*SET_NODE``, their form the entry's ``options`` (``_LIST_GENERATE``) -- a
model's node sets are looked at as one list, whatever form each is written in.

**An entry's id** is the one the keyword defines (:data:`~.ids.DEFINES`), read
through the id registry (:func:`~.ids.refs_for`): a part's PID, a set's SID,
a curve's LCID. A bulk block -- ``*NODE``, ``*ELEMENT_SOLID`` -- defines many
ids in a column and has no own one; it is an entry of its own, after the ones
with an id, with its number of rows.

Examples
--------
>>> from HBMToolbox import DynaParser
>>> deck = DynaParser.read_string(
...     "*KEYWORD\\n*PART\\nbody\\n         7         1         1\\n"
...     "*PART\\nhead\\n         2         1         1\\n*END\\n")
>>> catalogue(deck)["PART"]["*PART"]
2
>>> [(e.id, e.title) for e in entries(deck_rows(deck)["*PART"])]
[(2, 'head'), (7, 'body')]
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

#: Keywords that frame a file or open or close a block rather than define
#: anything: not listed. ``*HASH`` / ``*VENDOR_BEGIN`` are a flag on the
#: keywords they enclose (checksummed, a vendor's), which the writer puts
#: between them and their ``_END`` again -- no keyword to edit on its own.
FRAMING = frozenset({"*KEYWORD", "*END", "*COMMENT", "*VENDOR_BEGIN", "*VENDOR_END",
                     "*DUMMY_END", "*HASH", "*HASH_END"})

#: The families of a PRIMER tree file (``*DUMMY_START`` ... ``*DUMMY_END``,
#: ``*ASSEMBLY``, ``*AXES``, ``*DYNA_POSITION``, ``*GROUP``, ``*H_POINT``,
#: ``*POINT_LOCATION`` / ``_NODE``, ``*POSITION``, ``*UNITS``; see
#: :mod:`HBMToolbox.DynaParser.keywords.primer`): the dummy's tree, edited as
#: a tree (positioning), not keyword by keyword. Kept in the catalogue, for a
#: view that wants every keyword; a keyword overview leaves them out.
PRIMER_TREE_FAMILIES = frozenset({"ASSEMBLY", "AXES", "DUMMY", "DYNA", "GROUP", "H",
                                  "POINT", "POSITION", "UNITS"})

#: The option tokens that name the same keyword (an id or a title card more).
OPTION_TOKENS = frozenset({"ID", "TITLE"})


#: Families listed as one row -- every type of them one keyword with options
#: (see the module text) -- and the names that are not one of their types.
ONE_ROW_FAMILIES = {"MAT": ("*MAT", ("*MAT_ADD_",)), "SECTION": ("*SECTION", ()),
                    "CONTROL": ("*CONTROL", ())}

#: A material named by its number: ``*MAT_024``, ``*MAT_077_O``, ``*MAT_S01``.
_MAT_NUMBER = re.compile(r"^\*MAT_[A-Z]?\d")

#: Families the parser reads by their prefix alone, so the registry names none
#: of their keywords: the ones a body model is set up with, listed so the
#: family is not empty before a deck brings its own.
OPEN_FAMILIES: dict[str, tuple[str, ...]] = {
    "*CONTACT_": (
        "*CONTACT_AUTOMATIC_GENERAL",
        "*CONTACT_AUTOMATIC_NODES_TO_SURFACE",
        "*CONTACT_AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE",
        "*CONTACT_AUTOMATIC_SINGLE_SURFACE",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK",
        "*CONTACT_ERODING_SINGLE_SURFACE",
        "*CONTACT_ERODING_SURFACE_TO_SURFACE",
        "*CONTACT_NODES_TO_SURFACE",
        "*CONTACT_ONE_WAY_SURFACE_TO_SURFACE",
        "*CONTACT_SINGLE_SURFACE",
        "*CONTACT_SPOTWELD",
        "*CONTACT_SURFACE_TO_SURFACE",
        "*CONTACT_TIED_NODES_TO_SURFACE",
        "*CONTACT_TIED_NODES_TO_SURFACE_OFFSET",
        "*CONTACT_TIED_SHELL_EDGE_TO_SOLID",
        "*CONTACT_TIED_SHELL_EDGE_TO_SURFACE",
        "*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_OFFSET",
        "*CONTACT_TIED_SURFACE_TO_SURFACE",
        "*CONTACT_TIED_SURFACE_TO_SURFACE_OFFSET",
    ),
    # The joint stiffness forms the class knows the cards of (STIFFNESS_CARDS).
    "*CONSTRAINED_JOINT_STIFFNESS_": (
        "*CONSTRAINED_JOINT_STIFFNESS_CYLINDRICAL",
        "*CONSTRAINED_JOINT_STIFFNESS_FLEXION-TORSION",
        "*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED",
        "*CONSTRAINED_JOINT_STIFFNESS_TRANSLATIONAL",
    ),
}


#: Rows made of keywords of several classes that are one keyword with an option
#: (each name a variant): ``{row: its names}``.
JOINED_ROWS: dict[str, tuple[str, ...]] = {
    "*CONSTRAINED_EXTRA_NODES": ("*CONSTRAINED_EXTRA_NODES_NODE",
                                 "*CONSTRAINED_EXTRA_NODES_SET"),
}

#: Families whose classes' several names keep rows of their own (see above).
_NAMES_APART = frozenset({"DATABASE", "SET", "MAT", "SECTION", "CONTROL"})


def family_of(name: str) -> str:
    """The family a keyword is filed under: the first token of its name.

    >>> family_of("*ELEMENT_SOLID"), family_of("*NODE")
    ('ELEMENT', 'NODE')
    """
    return name.strip().lstrip("*").split("_", 1)[0].upper()


def row_name(name: str, cls=None) -> str:
    """The row a keyword named ``name`` (read into ``cls``) is counted in.

    >>> from HBMToolbox.DynaParser.core.registry import resolve
    >>> [row_name(n, resolve(n)[0]) for n in ("*NODE_THICKNESS_SET_GENERATE",
    ...                                       "*SET_NODE_LIST_TITLE", "*DATABASE_GLSTAT")]
    ['*NODE_THICKNESS', '*SET_NODE', '*DATABASE_GLSTAT']
    >>> row_name("*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE")   # no class: _ID / _TITLE only
    '*CONSTRAINED_SPOTWELD_FILTERED_FORCE'
    """
    return _one_row(_joined(_row_name(name, cls)))


@cache
def _joined_rows() -> dict[str, str]:
    """``{row of a name: the row it is listed in}`` for the names that are
    variants of one keyword: the names one class reads that share a prefix
    beyond their family, and :data:`JOINED_ROWS`."""
    from HBMToolbox.DynaParser.core import registry

    by_class: dict[type, set[str]] = {}
    for name, cls in registry._REGISTRY.items():
        by_class.setdefault(cls, set()).add(_row_name(name.upper(), cls))
    out: dict[str, str] = {}
    for cls, rows in by_class.items():
        if len(rows) < 2:
            continue
        tokens = [r.split("_") for r in rows]
        common = []
        for parts in zip(*tokens, strict=False):
            if len(set(parts)) != 1:
                break
            common.append(parts[0])
        if len(common) < 2 or family_of(common[0]) in _NAMES_APART:
            continue
        joined = "_".join(common)
        other = registry.resolve(joined)[0]
        if joined in rows or (other is not None and other is not cls):
            continue                                 # the prefix is a keyword itself
        out.update({r: joined for r in rows})
    for row, names in JOINED_ROWS.items():
        out.update({name: row for name in names})
    return out


def _joined(row: str) -> str:
    return _joined_rows().get(row, row)


@cache
def row_variants(row: str) -> tuple[str, ...]:
    """The names a row of variants (:func:`row_name`) is made of, sorted --
    ``("*CONSTRAINED_JOINT_CYLINDRICAL", ...)`` for ``*CONSTRAINED_JOINT`` --
    or ``()`` for a row that is one keyword.

    >>> row_variants("*BOUNDARY_SPC")
    ('*BOUNDARY_SPC_NODE', '*BOUNDARY_SPC_SET')
    """
    from HBMToolbox.DynaParser.core import registry

    if row not in set(_joined_rows().values()):
        return ()
    # The names themselves, _ID / _TITLE left out -- not their rows: the row of
    # *DEFINE_ELEMENT_DEATH_SOLID_SET is its class's *..._SOLID, but _SOLID_SET
    # is a variant of its own (a choice of _SOLID would drop its _SET).
    names = {_bare(name.upper()) for name, cls in registry._REGISTRY.items()
             if _joined(_row_name(name.upper(), cls)) == row}
    names.update(JOINED_ROWS.get(row, ()))
    return tuple(sorted(names))


def set_row(row: str) -> str:
    """The row of a set keyword's row: ``*SET_`` and its kind of member.

    >>> set_row("*SET_NODE_LIST_GENERATE"), set_row("*SET_SEGMENT"), set_row("*PART")
    ('*SET_NODE', '*SET_SEGMENT', '*PART')
    """
    head, *tokens = row.split("_")
    if head != "*SET" or len(tokens) < 2:
        return row
    return f"{head}_{tokens[0]}"


def _one_row(row: str) -> str:
    """``row``, or the one row of its family where that is listed as one."""
    if family_of(row) == "SET":
        return set_row(row)
    group = ONE_ROW_FAMILIES.get(family_of(row))
    if group is None:
        return row
    single, apart = group
    return row if row.startswith(apart) and apart else single


@cache
def _class_rows() -> dict[type, str]:
    """``{class: its keyword}`` for the classes registered under names of their
    own -- not those a family prefix alone reaches (``*CONTACT_``), whose
    keyword is the prefix and would swallow every type."""
    from HBMToolbox.DynaParser.core import registry

    out = {}
    for cls in registry._REGISTRY.values():
        keyword = (getattr(cls, "keyword", "") or "").upper()
        if keyword and not keyword.endswith("_"):
            out[cls] = keyword
    return out


def _bare(name: str) -> str:
    """``name`` without its ``_ID`` / ``_TITLE``."""
    head, *tokens = name.split("_")
    return "_".join([head, *(t for t in tokens if t not in OPTION_TOKENS)])


@cache
def _aliases(cls) -> frozenset[str]:
    """The other spellings of ``cls``'s keyword: the aliases whose tokens are
    all its own (``*SET_PART`` of ``*SET_PART_LIST``) -- one keyword, its row
    the class's name. Not an alias that is a keyword of its own read by the
    same class (``*DATABASE_GLSTAT`` of ``*DATABASE_ABSTAT``)."""
    own = (getattr(cls, "keyword", "") or "").upper().split("_")
    head, tokens = own[0], set(own[1:])
    out = set()
    for alias in getattr(cls, "aliases", ()) or ():
        a_head, *a_tokens = alias.upper().split("_")
        if a_head == head and set(a_tokens) < tokens:
            out.add(alias.upper())
    return frozenset(out)


@cache
def _row_name(name: str, cls) -> str:
    """:func:`row_name`, kept per name and class: a deck repeats a few hundred
    names over its keywords, and every change of it asks again."""
    name = name.strip().upper()
    base = _class_rows().get(cls) if cls is not None else None
    if base and (name == base or name.startswith(base + "_")):
        return base                                  # the rest are its options
    if base and _bare(name) in _aliases(cls):
        return base                                  # another spelling: *SET_PART
    if cls is not None and _MAT_NUMBER.match(name):
        named = getattr(cls, "keyword", "") or ""
        if named and not _MAT_NUMBER.match(named.upper()):
            return named.upper()
    head, *tokens = name.split("_")
    kept = [t for t in tokens if t not in OPTION_TOKENS]
    row = "_".join([head, *kept])
    return _orders().get(_order_key(row), row)


def _order_key(row: str) -> tuple[str, frozenset]:
    """The row as its tokens, the order of all but the first left out:
    ``*PART_INERTIA_CONTACT`` and ``*PART_CONTACT_INERTIA`` are one key. (No
    two keywords the registry tells apart by class share a key -- checked
    when this was written; the map below only joins names it lists.)"""
    tokens = row.split("_")
    return tokens[0], frozenset(tokens[1:])


@cache
def _orders() -> dict[tuple, str]:
    """``{order key: the row}`` for the registry's names that differ only in
    the order of their options: the first of them in sort order."""
    from HBMToolbox.DynaParser.core import registry

    seen: dict[tuple, str] = {}
    for name in sorted(registry._REGISTRY):
        head, *tokens = name.upper().split("_")
        row = "_".join([head, *(t for t in tokens if t not in OPTION_TOKENS)])
        seen.setdefault(_order_key(row), row)
    return seen


@cache
def known_rows() -> dict[str, tuple[str, ...]]:
    """``{family: rows}`` for every keyword the parser reads into a class of
    its own, and the :data:`OPEN_FAMILIES` ones -- families and rows sorted."""
    from HBMToolbox.DynaParser.core import registry

    rows: dict[str, set[str]] = {}
    for name, cls in registry._REGISTRY.items():
        row = row_name(name, cls)
        if row not in FRAMING:
            rows.setdefault(family_of(row), set()).add(row)
    for names in OPEN_FAMILIES.values():
        for name in names:
            rows.setdefault(family_of(name), set()).add(row_name(name))
    return {fam: tuple(sorted(rows[fam])) for fam in sorted(rows)}


def deck_rows(deck) -> dict[str, list]:
    """``{row: keywords}`` of ``deck``, each row's keywords in deck order --
    the ones the reader keeps verbatim (``deck.unsupported``) too: they are in
    the deck, and written back with it."""
    out: dict[str, list] = {}
    for kw in (*getattr(deck, "keywords", ()), *getattr(deck, "unsupported", ())):
        row = row_name(kw.name, type(kw))
        if row not in FRAMING:
            out.setdefault(row, []).append(kw)
    return out


def catalogue(deck=None, rows: dict[str, list] | None = None) -> dict[str, dict[str, int]]:
    """``{family: {row: count}}``: every known row with the number of keywords
    of it ``deck`` defines (0 without a deck), and the deck's rows the parser
    does not name. Families and rows sorted. ``rows``, :func:`deck_rows` of
    the deck where the caller has it already, spares the pass over the deck."""
    if rows is None:
        rows = deck_rows(deck) if deck is not None else {}
    counts = {row: len(kws) for row, kws in rows.items()}
    table: dict[str, dict[str, int]] = {}
    for fam, rows in known_rows().items():
        table[fam] = {row: counts.get(row, 0) for row in rows}
    for row, n in counts.items():
        table.setdefault(family_of(row), {})[row] = n
    return {fam: dict(sorted(table[fam].items())) for fam in sorted(table)}


def creatable(row: str) -> bool:
    """Whether the parser can make a keyword of ``row`` -- it reads it into a
    class of its own, or its family's; one it only keeps verbatim it cannot.

    >>> creatable("*PART"), creatable("*CONTACT_AUTOMATIC_SINGLE_SURFACE"), creatable("*FOO")
    (True, True, False)
    """
    from HBMToolbox.DynaParser.core.registry import resolve

    if any(row == single for single, _apart in ONE_ROW_FAMILIES.values()):
        return True                                  # its editor asks for the type
    if row_variants(row):
        return True                                  # made as its first variant
    return resolve(row)[0] is not None


@dataclass(frozen=True)
class Entry:
    """One keyword of a row, as a list shows it."""

    keyword: object
    id: int | None          #: the id it defines; None for a bulk block
    title: str              #: its heading / title, "" without one
    file: str               #: the include file it is in
    rows: int | None        #: a bulk block's number of rows, else None
    order: int              #: its place in the deck, for ties
    options: str = ""       #: what its name carries beyond its row: ``_SET_GENERATE``
    ref: str = ""           #: the ``&parameter`` its id is written as, "" for a number


def own_id(kw, resolve=None) -> int | None:
    """The id ``kw`` defines -- one card field, a set's header -- or None.

    A bulk block defines its ids in a column (``*NODE``'s NID, an element
    block's EID) and has no own id. An id written as a ``&parameter`` is the
    number ``resolve`` (``Deck.resolve_id``) gives for it; without one, None.
    """
    from HBMToolbox.DynaParser.model import ids

    ref = _id_parameter(kw)
    if ref is not None:
        return resolve(ref) if resolve is not None else None
    refs = ids.refs_for(kw) or ()
    bulk = (ids.ColumnRef, ids.ArrayRef, ids.RecordRef, ids.ConnectivityRef)
    for ref in refs:
        if ref.role != ids.DEFINES or isinstance(ref, bulk):
            continue
        try:
            values = ref.read(kw)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if values is not None and len(values) == 1:
            return int(values[0])
    return None


def _id_parameter(kw):
    """The ``ParameterRef`` ``kw``'s own id field holds, or None."""
    from HBMToolbox.DynaParser.core.field import ParameterRef
    from HBMToolbox.DynaParser.model import ids

    values = getattr(kw, "values", None)
    for ref in ids.refs_for(kw) or ():
        if (ref.role == ids.DEFINES and isinstance(ref, ids.ValueRef)
                and isinstance(values, Mapping)):
            value = values.get(ref.name)
            if isinstance(value, ParameterRef):
                return value
    return None


def _rows_of(kw) -> int | None:
    table = getattr(kw, "table", None)
    if table is not None:
        try:
            return len(table)
        except TypeError:
            return None
    found = getattr(kw, "ids", None)
    return len(found) if found is not None and hasattr(found, "__len__") else None


def entries(keywords, resolve=None) -> list[Entry]:
    """The keywords of a row, sorted by their own id; those without one (bulk
    blocks) after them, in deck order. Each says the options its name carries
    beyond the row (``*NODE_THICKNESS_SET`` in the row ``*NODE_THICKNESS``:
    ``_SET``). ``resolve`` (``Deck.resolve_id``) gives an id written as a
    ``&parameter`` its number (:attr:`Entry.ref` keeps the name)."""
    out = []
    for order, kw in enumerate(keywords):
        ident = own_id(kw, resolve)
        parameter = _id_parameter(kw)
        title = getattr(kw, "title", None) or getattr(kw, "heading", None) or ""
        include = getattr(kw, "source_include", None)
        name = kw.name.strip().upper()
        typed = _row_name(name, type(kw))            # its own keyword: *MAT_ELASTIC
        row = _one_row(_joined(typed))
        if row != typed and name.startswith(row) and _joined(typed) == row:
            options = name[len(row):]                # a variant: all its name says
        elif row != typed:                           # a material / section: its type
            options = typed[len(row):]
        elif name.startswith(row):
            options = name[len(row):]
        else:                                        # another spelling: what it adds
            have = set(row.split("_")[1:])
            options = "".join(f"_{t}" for t in name.split("_")[1:] if t not in have)
        # _ID / _TITLE are the id and title columns, no option to show.
        options = "".join(f"_{t}" for t in options.split("_") if t and t not in OPTION_TOKENS)
        out.append(Entry(kw, ident, str(title).strip(), getattr(include, "filename", "") or "",
                         None if ident is not None or parameter is not None else _rows_of(kw),
                         order, options,
                         parameter.raw.strip() if parameter is not None else ""))
    out.sort(key=lambda e: (e.id is None, e.id if e.id is not None else 0, e.order))
    return out


# -- the columns of a keyword's list ---------------------------------------------------------

@dataclass(frozen=True)
class Column:
    """One column of a keyword's list: ``key`` says what fills it --
    ``"id"``, ``"title"``, ``"options"``, ``"count"``, ``"file"`` or
    ``"field:<name>"`` (a card field) -- and ``label`` is its heading."""

    key: str
    label: str
    numeric: bool = False


#: Reference columns at most, and card-value columns at most.
MAX_REFERENCE_COLUMNS = 4
MAX_VALUE_COLUMNS = 6


def _field_value(kw, name: str):
    """A card field's value: from ``values``, a set's ``header``, or itself."""
    for attr in ("values", "header"):
        mapping = getattr(kw, attr, None)
        if isinstance(mapping, dict) and name in mapping:
            return mapping[name]
    return getattr(kw, name, None) if name.isidentifier() else None


def _shows(value) -> bool:
    """Whether a value says something: not blank, not a zero id."""
    if value is None or value == "":
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    return True


def cell_text(value) -> str:
    """A value as a list cell: a parameter as written (``&rho``), a number as
    short as it reads."""
    if value is None:
        return ""
    raw = getattr(value, "raw", None)
    if raw is not None:
        return str(raw)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value).strip()


def _own_id_label(classes) -> str | None:
    """The heading of the id column -- the field that defines the id (PID,
    MID, SECID, LCID, SID ...) -- or None when the keyword defines none."""
    from HBMToolbox.DynaParser.model import ids

    bulk = (ids.ColumnRef, ids.ArrayRef, ids.RecordRef, ids.ConnectivityRef)
    for cls in classes:
        refs, _dynamic = ids._resolve(cls)
        for ref in refs or ():
            if ref.role == ids.DEFINES and not isinstance(ref, bulk):
                name = getattr(ref, "name", None)
                return name.upper() if name else "ID"
    return None


def _reference_fields(classes) -> list[str]:
    """The fields naming one other thing by its id -- a part's SECID and MID,
    a contact's SURFA and SURFB -- in card order. Not the bulk ones (a column
    of node ids) and not the fields that are a number or an id
    (``NumberRef``: a material's E may name a curve)."""
    from HBMToolbox.DynaParser.model import ids

    skip = (ids.ColumnRef, ids.ArrayRef, ids.RecordRef, ids.ConnectivityRef,
            ids.NumberRef, ids.VariantRef, ids.UnknownRef)
    out: list[str] = []
    for cls in classes:
        refs, _dynamic = ids._resolve(cls)
        for ref in refs or ():
            name = getattr(ref, "name", None)
            if ref.role == ids.REFERENCES and name and not isinstance(ref, skip) \
                    and getattr(ref, "scalar", True) and name not in out:
                out.append(name)
    return out


def _card_fields(classes) -> list[str]:
    """The first card's fields of a card keyword, blanks and spacers left
    out -- what a ``*CONTROL_TERMINATION`` is listed by."""
    for cls in classes:
        active = getattr(cls, "active_cards", None)
        cards = (active({}, getattr(cls, "keyword", "")) if active is not None
                 else list(getattr(cls, "CARDS", None) or [])
                 or [c for c in (getattr(cls, "CARD1", None),) if c is not None])
        cards = cards or list(getattr(cls, "ROW_CARDS", None) or [])
        if cards:
            return [f.name for f in cards[0].fields if not f.name.startswith("_")]
    return []


def _count_of(kw) -> tuple[str, int] | None:
    """``(heading, number)`` of what a keyword holds many of: a set's or an id
    list's ids, a curve's points, a block's rows -- None when nothing."""
    for attr in ("table", "rows"):                  # a block: *NODE, *BOUNDARY_SPC
        table = getattr(kw, attr, None)
        if table is not None and hasattr(table, "__len__") and not callable(table):
            return "Rows", len(table)
    points = getattr(kw, "points", None)
    if points is not None and hasattr(points, "__len__"):
        return "Points", len(points)
    found = getattr(kw, "ids", None)
    if found is not None and hasattr(found, "__len__") and not isinstance(found, str):
        label = "Members" if type(kw).__name__.startswith("Set") else "IDs"
        return label, len(found)
    return None


def _title_possible(cls) -> bool:
    from HBMToolbox.DynaParser.keywords.part import PartKeyword

    return bool(getattr(cls, "HAS_TITLE_OPTION", False)) or issubclass(cls, PartKeyword)


def columns(row: str, listed) -> list[Column]:
    """The columns of keyword ``row``'s list, for its ``listed`` entries.

    What the keyword has, and nothing it has not: its id under the name of
    the field that defines it (no id column for one that defines none), a
    title where the keyword can carry one, its options or type where an entry
    has any, the ids it refers to that are set in any entry (a part's SECID,
    MID, HGID), the count of what it holds many of, and its file. A card
    keyword without an id of its own -- a ``*CONTROL_`` card, an
    ``*INITIAL_VELOCITY`` -- shows its first card's values instead of the
    references.

    >>> from HBMToolbox import DynaParser
    >>> deck = DynaParser.read_string("*KEYWORD\\n*PART\\nhead\\n         2         1"
    ...                               "         1\\n*END\\n")
    >>> [c.label for c in columns("*PART", entries(deck_rows(deck)["*PART"]))]
    ['PID', 'Title', 'SECID', 'MID', 'File']
    """
    from HBMToolbox.DynaParser.core.registry import resolve

    listed = list(listed)
    classes = list(dict.fromkeys(type(e.keyword) for e in listed))
    if not classes:
        names = row_variants(row) or ((row,) if row else ())   # a row of variants: theirs
        classes = list(dict.fromkeys(c for c in (resolve(n)[0] for n in names)
                                     if c is not None))
    out: list[Column] = []
    id_label = _own_id_label(classes)
    if id_label:
        out.append(Column("id", id_label, numeric=True))
    if any(_title_possible(c) for c in classes) or any(e.title for e in listed):
        out.append(Column("title", "Title"))
    if any(e.options for e in listed):
        typed = row in {s for s, _ in ONE_ROW_FAMILIES.values()} or family_of(row) == "SET"
        out.append(Column("options", "Type" if typed else "Options"))
    card = [] if id_label or len(classes) > 1 else _card_fields(classes)
    if not id_label and len(classes) > 1:
        # Keywords of several kinds without an id (the *CONTROL_ cards): no
        # card's fields fit them all -- what each has set, in one column.
        out.append(Column("summary", "Values"))
    elif card:
        out += [Column(f"field:{n}", n.upper()) for n in card[:MAX_VALUE_COLUMNS]]
    else:
        shown = [n for n in _reference_fields(classes)
                 if any(_shows(_field_value(e.keyword, n)) for e in listed)]
        out += [Column(f"field:{n}", n.upper(), numeric=True)
                for n in shown[:MAX_REFERENCE_COLUMNS]]
    counts = [_count_of(e.keyword) for e in listed]
    label = next((c[0] for c in counts if c), None)
    if label:
        out.append(Column("count", label, numeric=True))
    out.append(Column("file", "File"))
    return out


def summary(kw, limit: int = 4) -> str:
    """What ``kw``'s first card has set, as ``ENDTIM=0.1, DTMIN=0.5``: the
    values of a keyword listed among others of other kinds."""
    fields = _card_fields([type(kw)])
    shown = [(n, _field_value(kw, n)) for n in fields]
    shown = [f"{n.upper()}={cell_text(v)}" for n, v in shown if _shows(v)]
    return ", ".join(shown[:limit]) + (" ..." if len(shown) > limit else "")


def cells(entry: Entry, cols) -> list[str]:
    """The texts of ``entry`` under ``cols`` (see :func:`columns`)."""
    out = []
    for col in cols:
        if col.key == "id":                          # "12", "12 (&pid)", "&pid"
            shown = "" if entry.id is None else str(entry.id)
            if entry.ref:
                shown = f"{shown} ({entry.ref})" if shown else entry.ref
            out.append(shown)
        elif col.key == "title":
            out.append(entry.title)
        elif col.key == "options":
            out.append(entry.options)
        elif col.key == "count":
            found = _count_of(entry.keyword)
            out.append("" if found is None else str(found[1]))
        elif col.key == "file":
            out.append(entry.file)
        elif col.key == "summary":
            out.append(summary(entry.keyword))
        else:
            out.append(cell_text(_field_value(entry.keyword, col.key.split(":", 1)[1])))
    return out
