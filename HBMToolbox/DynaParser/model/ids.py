"""Where entity ids live in a deck, and how to rewrite them.

Several jobs need the same knowledge -- *which fields of which keyword hold an
id of which kind*:

* applying an ``*INCLUDE_TRANSFORM``'s IDNOFF/IDEOFF/... offsets (and undoing
  them when the include file is written back out);
* renumbering one deck's id ranges so it can be merged into another without
  clashes;
* node equivalencing, which merges coincident nodes and must repoint every
  reference to a merged node (:class:`~HBMToolbox.Tools.equivalence.NodeEquivalencer`);
* reporting dangling references (:meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate`).

Each of those grew its own partial answer. This module is the single one: a
declarative registry of :class:`IdRef` descriptors keyed by keyword class, and
an engine (:func:`remap_ids`) that walks it and applies a transform.

Completeness is the whole point
-------------------------------
A remap that misses one keyword family does not fail -- it silently leaves a
reference pointing at an id that has moved, which is the same class of bug as a
writer that emits a mis-columned card. So a keyword class is either *declared*
(it lists its id references, possibly none) or *undeclared*, and the engine
reports every undeclared class it walked past in
:attr:`IdRemapReport.skipped` rather than assuming it was safe.
:func:`undeclared_classes` lists what is still missing.

Kinds and roles
---------------
A reference names a *kind* (``NODE``, ``PART``, ``NODE_SET``, ...) and a *role*:
:data:`DEFINES` for the field that introduces the entity (``*NODE``'s NID),
:data:`REFERENCES` for one that points at it (an element's N1..N8). A uniform
offset rewrites both alike; a merge rewrites references and drops definitions,
which is why the two are distinguished.

The kinds are deliberately finer than LS-DYNA's offset fields -- a node set and
a part set are both "sets" to IDSOFF but not to a tool that merges nodes. The
grouping back onto the offset fields belongs with ``*INCLUDE_TRANSFORM``, not
here.

Examples
--------
>>> from HBMToolbox import DynaParser
>>> deck = DynaParser.read_string(
...     "*KEYWORD\\n*NODE\\n"
...     "       1             0.0             0.0             0.0\\n"
...     "       2             1.0             0.0             0.0\\n"
...     "*ELEMENT_BEAM\\n"
...     "       1       1       1       2       0\\n*END\\n")
>>> report = remap_ids(deck.keywords, offset(1000), kinds=[NODE])
>>> deck.filter("*NODE")[0].ids.tolist()
[1001, 1002]
>>> deck.filter("*ELEMENT_BEAM")[0].table.column("n1").tolist()   # followed along
[1001]
>>> report.rewritten[NODE]      # two NID definitions + the beam's N1 and N2
4
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..._arrays import in_sorted, sorted_unique
from ..core.field import ParameterRef

# -- kinds -------------------------------------------------------------------
#: An entity kind an id can name. Finer than LS-DYNA's offset fields on purpose
#: (see the module docstring).
NODE = "node"
ELEMENT = "element"
PART = "part"
MATERIAL = "material"
SECTION = "section"
CURVE = "curve"
COORDINATE = "coordinate"
TRANSFORM = "transform"
VECTOR = "vector"
BOX = "box"
EOS = "eos"
HOURGLASS = "hourglass"
#: A seat-belt *device* id -- a retractor, a pretensioner, a slip ring, a sensor
#: or an accelerometer. One kind rather than five: LS-DYNA numbers each of them
#: separately, so a uniform offset moves all of them together and every
#: reference with them, while a *substitution* aimed at one device's id would
#: reach the others. That is the case this kind is too coarse for, and splitting
#: it is what to do if one ever arises.
SEATBELT = "seatbelt"
SENSOR = "sensor"
#: A ``*SENSOR_SWITCH`` id (SWITID): what ``*TERMINATION_SENSOR`` and a
#: retractor's load limiter name. Numbered apart from the sensors it watches.
SENSOR_SWITCH = "sensor_switch"
#: A ``*SENSOR_CONTROL`` id (CNTLID): what ``SENSOR(cntlid)`` in a
#: ``*DEFINE_CURVE_FUNCTION`` names. Numbered apart from sensors and switches.
SENSOR_CONTROL = "sensor_control"
CROSS_SECTION = "cross_section"
NODE_SET = "node_set"
PART_SET = "part_set"
SHELL_SET = "shell_set"
SOLID_SET = "solid_set"
BEAM_SET = "beam_set"
SEGMENT_SET = "segment_set"
DISCRETE_SET = "discrete_set"
#: A ``*SET_PART_TREE`` branch id (BRID). "A branch is basically a part set", so
#: it is a set kind -- moved with the set ids -- but numbered as a branch: a
#: contact names it with SURFATYP 7, not 2.
PART_TREE = "part_tree"
WELD = "weld"
#: A joint's id: the JID of a ``*CONSTRAINED_JOINT_REVOLUTE_ID`` (and the other types with
#: ``_ID``), what a joint stiffness's JID and a force sensor of FTYPE JOINT name. A joint
#: without ``_ID`` has none.
JOINT = "joint"
#: A ``*CONSTRAINED_JOINT_STIFFNESS`` id (JSID), what a force sensor's JOINTSTIF and a PRIMER
#: assembly's JSTF name. Numbered apart from the joints.
JOINT_STIFFNESS = "joint_stiffness"
CONSTRAINT = "constraint"
FRICTION = "friction"
RIGIDWALL = "rigidwall"
#: A ``*DEFORMABLE_TO_RIGID_AUTOMATIC`` switch set (SWSET), which another set
#: names as its related switch (RELSW) to pair the two.
SWITCH_SET = "switch_set"
#: An ``*ELEMENT_BEAM_PULLEY`` id. Its own numbering, like a seat-belt device's.
PULLEY = "pulley"
#: An ``*INITIAL_STRESS_SECTION`` id (ISSID) -- the preload on a cross section,
#: which is numbered apart from the section it acts on.
PRELOAD = "preload"
#: An ``*INTEGRATION_BEAM`` / ``*INTEGRATION_SHELL`` rule id (IRID), which a
#: section reaches by writing its QR *negative*.
INTEGRATION = "integration"
#: An ``*AIRBAG_..._ID`` bag id (ABID), numbered apart from the sets and parts
#: the bag is built on.
AIRBAG = "airbag"
#: A ``*CONTACT_..._ID`` contact id (CID of the title card). A contact without
#: the ``_ID`` option has none and defines nothing.
CONTACT = "contact"
#: A ``*DEFINE_SD_ORIENTATION`` id (VID), the orientation vector of a discrete
#: element (``*ELEMENT_DISCRETE``'s VID). Numbered apart from ``*DEFINE_VECTOR``.
SD_ORIENTATION = "sd_orientation"

#: Every set kind, for callers that mean "any ``*SET_*`` id" (LS-DYNA's IDSOFF).
SET_KINDS = frozenset({NODE_SET, PART_SET, SHELL_SET, SOLID_SET, BEAM_SET,
                       SEGMENT_SET, DISCRETE_SET, PART_TREE})

#: Every kind declared above. A caller that has to *partition* the kinds needs to
#: know when it has covered them all -- ``*INCLUDE_TRANSFORM`` maps each of its
#: eight IDxOFF fields onto a group of kinds, and a kind in no group is one whose
#: ids an include's offsets would quietly leave behind
#: (:data:`~HBMToolbox.DynaParser.keywords.include.OFFSET_KINDS`).
ALL_KINDS = frozenset({
    NODE, ELEMENT, PART, MATERIAL, SECTION, CURVE, COORDINATE, TRANSFORM,
    VECTOR, BOX, EOS, HOURGLASS, SEATBELT, SENSOR, SENSOR_SWITCH, SENSOR_CONTROL, CROSS_SECTION,
    WELD, JOINT, JOINT_STIFFNESS,
    CONSTRAINT, FRICTION, RIGIDWALL, SWITCH_SET, PULLEY, PRELOAD, INTEGRATION,
    AIRBAG, CONTACT, SD_ORIENTATION,
}) | SET_KINDS

#: Kind -> the keyword-name prefixes a definition of it can be written under.
#: What :meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.validate` needs
#: when an id is not found: if the deck holds a block of a matching name that
#: was kept verbatim -- not read -- the id may well be defined in it, and the
#: honest answer is "could not check", not "dangling". Deliberately wide
#: (``*CONSTRAINED`` for a weld): a prefix that matches too much turns a
#: finding into an unchecked one, which is reported too; one that matches too
#: little turns a definition the reader skipped into a false alarm.
DEFINING_KEYWORDS: dict[str, tuple[str, ...]] = {
    NODE: ("*NODE",), ELEMENT: ("*ELEMENT",), PART: ("*PART",),
    MATERIAL: ("*MAT",), SECTION: ("*SECTION",),
    CURVE: ("*DEFINE_CURVE", "*DEFINE_TABLE", "*DEFINE_FUNCTION"),
    COORDINATE: ("*DEFINE_COORDINATE",), TRANSFORM: ("*DEFINE_TRANSFORMATION",),
    VECTOR: ("*DEFINE_VECTOR",), BOX: ("*DEFINE_BOX",), EOS: ("*EOS",),
    HOURGLASS: ("*HOURGLASS",), SEATBELT: ("*ELEMENT_SEATBELT",),
    SENSOR: ("*SENSOR",), SENSOR_SWITCH: ("*SENSOR_SWITCH",),
    SENSOR_CONTROL: ("*SENSOR_CONTROL",),
    CROSS_SECTION: ("*DATABASE_CROSS_SECTION",),
    NODE_SET: ("*SET_NODE",), PART_SET: ("*SET_PART",),
    SHELL_SET: ("*SET_SHELL",), SOLID_SET: ("*SET_SOLID",),
    BEAM_SET: ("*SET_BEAM",), SEGMENT_SET: ("*SET_SEGMENT",),
    DISCRETE_SET: ("*SET_DISCRETE",), PART_TREE: ("*SET_PART_TREE",),
    WELD: ("*CONSTRAINED",),
    JOINT: ("*CONSTRAINED_JOINT",), JOINT_STIFFNESS: ("*CONSTRAINED_JOINT_STIFFNESS",),
    CONSTRAINT: ("*CONSTRAINED",),
    FRICTION: ("*DEFINE_FRICTION",), RIGIDWALL: ("*RIGIDWALL",),
    SWITCH_SET: ("*DEFORMABLE_TO_RIGID",), PULLEY: ("*ELEMENT_BEAM_PULLEY",),
    PRELOAD: ("*INITIAL_STRESS_SECTION",), INTEGRATION: ("*INTEGRATION",),
    AIRBAG: ("*AIRBAG",), CONTACT: ("*CONTACT",),
    SD_ORIENTATION: ("*DEFINE_SD_ORIENTATION",),
}

# -- roles -------------------------------------------------------------------
#: The field that introduces the entity (``*NODE``'s NID, ``*PART``'s PID).
DEFINES = "defines"
#: A field pointing at an entity defined elsewhere (an element's N1..N8).
REFERENCES = "references"


@dataclass(frozen=True)
class Skip:
    """One thing :func:`remap_ids` walked past without rewriting."""

    what: str
    why: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.what}: {self.why}"


@dataclass
class IdRemapReport:
    """What :func:`remap_ids` did, and what it could not do.

    Attributes
    ----------
    rewritten : collections.Counter
        ``{kind: n}`` -- how many id values actually changed, per kind.
    visited : int
        How many keywords were walked.
    skipped : list of Skip
        Everything left un-rewritten: keyword classes with no declaration, and
        fields holding a ``&parameter`` reference rather than a number. An empty
        list (:attr:`complete`) means every id the deck contains was accounted
        for -- **not** merely that nothing raised.
    """

    rewritten: Counter = field(default_factory=Counter)
    visited: int = 0
    skipped: list[Skip] = field(default_factory=list)
    #: Set by ``remap_ids(dry_run=True)``: counted and reported, nothing written.
    dry_run: bool = False

    @property
    def complete(self) -> bool:
        """True when nothing was left un-rewritten (see :attr:`skipped`)."""
        return not self.skipped

    def skip(self, what: str, why: str) -> None:
        self.skipped.append(Skip(str(what), why))

    @property
    def total(self) -> int:
        """Total number of id values rewritten across every kind."""
        return sum(self.rewritten.values())

    def summary(self) -> str:
        """A one- or two-line textual summary."""
        kinds = ", ".join(f"{n} {kind}" for kind, n in sorted(self.rewritten.items()))
        head = f"id remap: rewrote {self.total} id(s)" + (f" ({kinds})" if kinds else "")
        if not self.complete:
            reasons = Counter(s.why for s in self.skipped)
            detail = ", ".join(f"{n} {why}" for why, n in sorted(reasons.items()))
            head += f"\n  ({len(self.skipped)} not rewritten: {detail})"
        return head


# -- reference descriptors ---------------------------------------------------
class IdRef:
    """One place an id of a given kind lives on a keyword.

    Subclasses say *how* to reach it: a scalar card field (:class:`ValueRef`), a
    set header (:class:`HeaderRef`), a bulk-table column (:class:`ColumnRef`), a
    flat id array (:class:`ArrayRef`), a plain scalar attribute
    (:class:`AttrRef`), a named field of each record in a list
    (:class:`RecordRef`), an element block's connectivity columns
    (:class:`ConnectivityRef`), or a curve id in a column that may hold a
    number instead (:class:`NumberRef`).

    ``read`` returns the ids as an ``int64`` array (``None`` when the keyword
    does not actually carry this field, e.g. a blank optional column); ``write``
    stores a rewritten array back.
    """

    kind: str
    role: str

    #: Whether the ids are stored with a sign that is not part of the id (-id
    #: is the id as a curve, say). :func:`find_references` then matches on the
    #: magnitude; :func:`remap_ids` already moves the magnitude and keeps the
    #: sign. A ``bool`` field on :class:`ValueRef`, a class constant elsewhere.
    signed = False

    def read(self, kw) -> np.ndarray | None:
        raise NotImplementedError

    def write(self, kw, values: np.ndarray) -> None:
        raise NotImplementedError

    def label(self, kw) -> str:
        raise NotImplementedError

    #: Whether this reference holds exactly one id, reachable without numpy.
    #: A card field is one integer, and wrapping it in an array to run four
    #: vectorised operations over it costs far more than the work -- most of a
    #: deck's keywords are scalar cards, so :func:`remap_ids` takes
    #: :meth:`read_one` / :meth:`write_one` for those and keeps the array path
    #: for the bulk tables it was meant for.
    scalar = False

    def read_one(self, kw) -> int | None:
        """The single id, or ``None`` when absent / not a plain integer."""
        raise NotImplementedError

    def write_one(self, kw, value: int) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class ValueRef(IdRef):
    """An id in a scalar card field (``kw.values[name]``).

    ``optional`` marks a field that lives on a card the deck need not write --
    a ``*ELEMENT_SEATBELT_SLIPRING``'s second, friction-model card. Absent, such
    a field is nothing to report: the usual reading of a declared field that is
    not on the keyword is that the declaration has drifted from the class, and
    that is worth hearing about, so the two cases are told apart here rather
    than by leaving the field undeclared.
    """

    kind: str
    name: str
    role: str = REFERENCES
    scalar: bool = True
    optional: bool = False
    #: Set by :class:`SignedRef` for the sign that names the entity (a negative
    #: ``QR``): the value is read with its sign, and a search matches the magnitude.
    signed: bool = False

    def read(self, kw):
        value = self.read_one(kw)
        return None if value is None else np.array([value], dtype=np.int64)

    def read_one(self, kw):
        values = getattr(kw, "values", None)
        if not isinstance(values, Mapping):
            return None
        return _as_id(values.get(self.name))

    def write(self, kw, values: np.ndarray) -> None:
        kw.values[self.name] = int(values[0])

    def write_one(self, kw, value: int) -> None:
        kw.values[self.name] = value

    def label(self, kw) -> str:
        return f"{kw.name} field {self.name!r}"


@dataclass(frozen=True)
class TextIdRef(ValueRef):
    """An id in a character field that may also hold a word.

    ``*SENSOR_DEFINE_FORCE``'s VID is read as text because it is often a
    direction name (``X``, ``XMOMENT``); written as digits it is a
    ``*DEFINE_VECTOR`` id. Only an all-digit value is a reference, and a
    rewritten one is written back as text.
    """

    def read_one(self, kw):
        values = getattr(kw, "values", None)
        if not isinstance(values, Mapping):
            return None
        raw = values.get(self.name)
        if isinstance(raw, str):
            raw = raw.strip()
            return int(raw) if raw.isascii() and raw.isdigit() else None
        return _as_id(raw)

    def write(self, kw, values: np.ndarray) -> None:
        self.write_one(kw, int(values[0]))

    def write_one(self, kw, value: int) -> None:
        kw.values[self.name] = str(value) if isinstance(
            kw.values.get(self.name), str) else value


@dataclass(frozen=True)
class HeaderRef(IdRef):
    """An id in a ``*SET_*`` header card (``kw.header[name]``)."""

    kind: str
    name: str
    role: str = REFERENCES
    scalar: bool = True

    def read(self, kw):
        value = self.read_one(kw)
        return None if value is None else np.array([value], dtype=np.int64)

    def read_one(self, kw):
        header = getattr(kw, "header", None)
        if not isinstance(header, dict):
            return None
        return _as_id(header.get(self.name))

    def write(self, kw, values: np.ndarray) -> None:
        kw.header[self.name] = int(values[0])

    def write_one(self, kw, value: int) -> None:
        kw.header[self.name] = value

    def label(self, kw) -> str:
        return f"{kw.name} header {self.name!r}"


@dataclass(frozen=True)
class ColumnRef(IdRef):
    """An id column of a bulk table (``kw.<table>.columns[name]``).

    ``positive_only`` is for a column where a negative value is a flag rather
    than a signed id: a composite ply's ``MID = -1`` marks the ply missing from
    that element and names no material, so it is neither read nor rewritten.
    """

    kind: str
    name: str
    role: str = REFERENCES
    table: str = "table"
    positive_only: bool = False

    def read(self, kw):
        body = getattr(kw, self.table, None)
        if body is None or self.name not in body.columns:
            return None
        column = _column(body.columns[self.name])
        if column is None or not self.positive_only:
            return column
        column = column[column > 0]
        return column if column.size else None

    def write(self, kw, values: np.ndarray) -> None:
        body = getattr(kw, self.table)
        column = body.columns[self.name]
        if self.positive_only:
            merged = column.copy()
            merged[column > 0] = values
            values = merged
        # copy=False: the transform already returned a fresh array, so this is a
        # no-op whenever the column is already int64 (the usual case).
        body.columns[self.name] = values.astype(column.dtype, copy=False)

    def label(self, kw) -> str:
        return f"{kw.name} column {self.name!r}"


@dataclass(frozen=True)
class ArrayRef(IdRef):
    """An id array reached by attribute (a ``*SET_*_LIST``'s ``ids``)."""

    kind: str
    name: str
    role: str = REFERENCES

    def read(self, kw):
        current = getattr(kw, self.name, None)
        if isinstance(current, list) and any(map(_is_parameter, current)):
            # ``*DATABASE_HISTORY_NODE`` with ``&n_head`` among its ids: the
            # numbers are ids as ever; the references are reported, not lost.
            return _column([v for v in current if not _is_parameter(v)])
        return _column(current)

    def write(self, kw, values: np.ndarray) -> None:
        current = getattr(kw, self.name)
        if isinstance(current, list):
            setattr(kw, self.name, _merge_around_parameters(current, values.tolist()))
        else:
            setattr(kw, self.name, values.astype(np.int64))

    def parameters(self, kw) -> int:
        """How many of the ids are ``&parameter`` references."""
        current = getattr(kw, self.name, None)
        return sum(map(_is_parameter, current)) if isinstance(current, list) else 0

    def label(self, kw) -> str:
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class AttrRef(IdRef):
    """A single id held as a plain attribute (a ``*DYNA_POSITION``'s ``node1``).

    :class:`ValueRef` reaches a scalar through ``kw.values``, which is how a
    card-modelled keyword stores its fields. The PRIMER tree keywords
    (:mod:`~HBMToolbox.DynaParser.keywords.primer`) are hand-tokenised -- their
    cards are free-format, not fixed columns -- and keep each field as its own
    attribute, so there is no dict to look in. Same contract otherwise: one id,
    read and written without numpy.
    """

    kind: str
    name: str
    role: str = REFERENCES
    scalar: bool = True

    def read(self, kw):
        value = self.read_one(kw)
        return None if value is None else np.array([value], dtype=np.int64)

    def read_one(self, kw):
        return _as_id(getattr(kw, self.name, None))

    def write(self, kw, values: np.ndarray) -> None:
        setattr(kw, self.name, int(values[0]))

    def write_one(self, kw, value: int) -> None:
        setattr(kw, self.name, value)

    def label(self, kw) -> str:
        return f"{kw.name} {self.name!r}"


@dataclass(frozen=True)
class RangeRef(IdRef):
    """The inclusive ``(begin, end)`` pairs of a ``*SET_*_GENERATE``.

    A generated range only survives an offset (which preserves the spacing);
    an arbitrary substitution would have to split the range, so
    :func:`remap_ids` reports it instead of silently mangling it.
    """

    kind: str
    name: str = "ranges"
    role: str = REFERENCES

    def read(self, kw):
        ranges = getattr(kw, self.name, None)
        if not ranges:
            return None
        return np.asarray(ranges, dtype=np.int64).reshape(-1)

    def write(self, kw, values: np.ndarray) -> None:
        setattr(kw, self.name, [tuple(int(v) for v in pair)
                                for pair in values.reshape(-1, 2)])

    def label(self, kw) -> str:
        return f"{kw.name} ranges"


@dataclass(frozen=True)
class ConnectivityRef(IdRef):
    """An element block's connectivity columns, taken from ``kw.NODE_FIELDS``.

    Which columns those are varies per element type, so it is resolved from the
    instance rather than fixed in the registry (see :func:`refs_for`).
    """

    kind: str = NODE
    role: str = REFERENCES

    def expand(self, kw) -> list[ColumnRef]:
        return [ColumnRef(self.kind, name, self.role)
                for name in getattr(kw, "NODE_FIELDS", ())]

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("ConnectivityRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} connectivity"


@dataclass(frozen=True)
class UnknownRef(IdRef):
    """A field known to hold an id whose kind or storage is *not* resolved here.

    Declaring part of a keyword's ids and staying silent about the rest is the
    failure this module exists to prevent: the class would look fully covered
    while a reference quietly kept a stale id. Listing an ``UnknownRef`` makes
    the gap explicit -- :func:`remap_ids` reports it every time, so a caller can
    see that its remap was not total.
    """

    kind: str
    name: str
    why: str
    role: str = REFERENCES
    #: Optional ``kw -> ndarray | None`` returning the ids this reference holds
    #: but cannot rewrite. When given, the gap is reported only if the remap
    #: actually touches one of them; without it, every remap reports it.
    probe: object | None = None

    def read(self, kw):
        return None

    def affected(self, kw, transform) -> bool:
        """Whether this un-rewritable reference is one ``transform`` would move."""
        if self.probe is None:
            return True
        values = _column(self.probe(kw))
        if values is None:
            return False
        affects = getattr(transform, "affects", None)
        return affects(values) if affects is not None else True

    def label(self, kw) -> str:
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class EntriesRef(IdRef):
    """An id in each tuple of a list of records (``*DATABASE_HISTORY_*_ID``).

    ``kw.entries`` is ``[(id, heading), ...]``; ``index`` picks the id out of the
    tuple and the rest of each record is carried through untouched.
    """

    kind: str
    name: str = "entries"
    index: int = 0
    role: str = REFERENCES

    def read(self, kw):
        entries = getattr(kw, self.name, None)
        if not entries:
            return None
        return _column([record[self.index] for record in entries
                        if not _is_parameter(record[self.index])])

    def write(self, kw, values: np.ndarray) -> None:
        new = iter(values.tolist())
        out = []
        for record in getattr(kw, self.name):
            record = list(record)
            if not _is_parameter(record[self.index]):     # a &parameter stays as written
                record[self.index] = int(next(new))
            out.append(tuple(record))
        setattr(kw, self.name, out)

    def parameters(self, kw) -> int:
        """How many of the records' ids are ``&parameter`` references."""
        return sum(_is_parameter(record[self.index])
                   for record in getattr(kw, self.name, None) or ())

    def label(self, kw) -> str:
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class RecordRef(IdRef):
    """An id in one *named field* of each record in a list of records.

    :class:`EntriesRef` picks an id out of a tuple by position and
    :class:`PairsRef` out of a dict by key; this reaches an attribute of a
    dataclass, which is how an ``*ASSEMBLY`` models its contact and child rows
    (:class:`~HBMToolbox.DynaParser.keywords.primer.AssemblyContact`,
    :class:`~HBMToolbox.DynaParser.keywords.primer.AssemblyChild`). One record
    holds several ids of different kinds, so a row is named once per kind and
    each reference walks the same list.

    A blank field reads as 0 -- it names nothing, exactly as a 0 does -- and is
    written back only if the remap actually gave it an id, so a row that had no
    second node keeps not having one.
    """

    kind: str
    name: str
    field: str
    role: str = REFERENCES

    def read(self, kw):
        records = getattr(kw, self.name, None)
        if not records:
            return None
        values = []
        for record in records:
            value = getattr(record, self.field, None)
            if value is None:
                value = 0
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
                return None       # a non-integer here is not an id to rewrite
            values.append(value)
        return _column(values)

    def write(self, kw, values: np.ndarray) -> None:
        records = getattr(kw, self.name)
        for record, new in zip(records, values.tolist(), strict=True):
            if new == 0 and getattr(record, self.field, None) is None:
                continue          # it was blank and still names nothing
            setattr(record, self.field, int(new))

    def label(self, kw) -> str:
        return f"{kw.name} {self.name}.{self.field}"


@dataclass(frozen=True)
class ExtraRowsRef(IdRef):
    """An id in one column of the typed trailing cards ``kw.extra`` (``Cards``).

    ``*CONSTRAINED_INTERPOLATION`` lists its independent nodes there, one card
    each -- or, with the ``_LOCAL`` option, a node card followed by a card of its
    local system, so ``alternate`` (the keyword's own test for that) makes it
    read every other row. A blank column names nothing and a row whose id is
    not an integer (a ``&parameter``) makes the whole column unreadable, as for
    :class:`PairsRef`.
    """

    kind: str
    name: str = "extra"
    column: int = 0
    role: str = REFERENCES
    #: ``kw -> bool``: read every other row (the ``_LOCAL`` form).
    alternate: object | None = None

    def _indices(self, kw) -> range:
        rows = getattr(getattr(kw, self.name, None), "rows", None) or ()
        step = 2 if self.alternate is not None and self.alternate(kw) else 1
        return range(0, len(rows), step)

    def read(self, kw):
        indices = self._indices(kw)
        if not len(indices):
            return None
        rows = getattr(kw, self.name).rows
        values = []
        for index in indices:
            row = rows[index]
            value = row[self.column] if len(row) > self.column else None
            if value is None:
                value = 0
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
                return None
            values.append(value)
        return _column(values)

    def write(self, kw, values: np.ndarray) -> None:
        rows = getattr(kw, self.name).rows
        for index, new in zip(self._indices(kw), values.tolist(), strict=True):
            row = rows[index]
            if new == 0 and (len(row) <= self.column or row[self.column] is None):
                continue         # it was blank and still names nothing
            row.extend([None] * (self.column + 1 - len(row)))
            row[self.column] = int(new)

    def label(self, kw) -> str:
        return f"{kw.name} {self.name}[{self.column}]"


@dataclass(frozen=True)
class CardRowsRef(IdRef):
    """The ids in some fields of every repeated set of a control keyword's ``kw.rows``.

    For the ``*CONTROL_*`` keywords whose cards repeat to the next keyword (one
    card per part, per tool, a pair per net ...): ``fields`` name the fields of a
    row that hold the ids (the rows are read through the keyword's protocol, so
    a set of several cards or of a layout that follows a value is one row);
    ``sign`` says which ids count -- ``"+"`` the positive ones, ``"-"`` the
    ones written negative (a part set in a list of parts; the sign is kept, as
    for :class:`SignedArrayRef`), ``"both"`` either; ``where`` = ``(field,
    codes)`` takes a row only when the integer in that field is one of
    ``codes`` (a blank reads 0: the TYPE that says whether ID is a part or a
    part set); ``variants`` -- ``(suffix, kind)`` pairs -- give the kind by the
    option in the keyword's name (``*..._SET``: the id is a part set), the way
    :class:`VariantRef` does. A float with a whole value counts and is written
    back as a float; blanks and ``&parameter`` references name nothing.
    """

    kind: str
    fields: tuple[str, ...]
    sign: str = "+"
    where: tuple[str, tuple[int, ...]] | None = None
    variants: tuple[tuple[str, str], ...] = ()
    role: str = REFERENCES

    @property
    def signed(self) -> bool:                 # type: ignore[override]
        return self.sign != "+"

    def expand(self, kw) -> list[IdRef]:
        if not self.variants:
            return [self]
        upper = kw.name.upper()
        kind = next((matched for suffix, matched in self.variants if suffix in upper),
                    self.kind)
        return [CardRowsRef(kind, self.fields, self.sign, self.where, (), self.role)]

    def _slots(self, kw) -> list[tuple[int, str, int]]:
        rows = getattr(kw, "rows", None)
        if rows is None:
            return []
        out = []
        for index, row in enumerate(rows):
            data = dict(row)
            if self.where is not None:
                field, codes = self.where
                code = _integral(data.get(field))
                if (0 if code is None else code) not in codes:
                    continue
            for field in self.fields:
                value = _integral(data.get(field))
                if value and (value > 0 if self.sign == "+" else
                              value < 0 if self.sign == "-" else True):
                    out.append((index, field, value))
        return out

    def read(self, kw):
        slots = self._slots(kw)
        if not slots:
            return None
        return np.array([value for _i, _f, value in slots], dtype=np.int64)

    def write(self, kw, values: np.ndarray) -> None:
        rows = kw.rows
        for (index, fname, _old), new in zip(self._slots(kw), values.tolist(), strict=True):
            row = rows[index]
            row[fname] = float(new) if isinstance(row[fname], float) else int(new)

    def label(self, kw) -> str:
        return f"{kw.name} rows {list(self.fields)}"


@dataclass(frozen=True)
class CodedExtraRowsRef(IdRef):
    """An :class:`ExtraRowsRef` whose kind another field's code chooses.

    ``*CONSTRAINED_INTERPOLATION``'s independent cards name nodes when ITYP is
    0 (or blank) and node *sets* when it is 1 -- THUMS V7.1 uses sets in every
    one of its 2 778. Resolved per keyword in :func:`refs_for`, as a
    :class:`CodedRef` is; a code the table does not list becomes an
    :class:`UnknownRef` rather than a guess.
    """

    code_name: str
    codes: tuple[tuple[object, str], ...]
    kind: str = NODE
    role: str = REFERENCES
    name: str = "extra"
    column: int = 0
    alternate: object | None = None

    def expand(self, kw) -> list[IdRef]:
        code = kw.values.get(self.code_name)
        code = 0 if code is None else code
        for value, kind in self.codes:
            if code == value:
                return [ExtraRowsRef(kind, name=self.name, column=self.column,
                                     role=self.role, alternate=self.alternate)]
        return [UnknownRef(self.kind, f"{self.name}[{self.column}]",
                           f"{self.code_name.upper()} = {code} is not a code this "
                           "registry knows")]


@dataclass(frozen=True)
class PairsRef(IdRef):
    """An id in each dict of a list of cards (``*DEFINE_FRICTION``'s pairs).

    ``rows`` selects which of those cards, by index, and defaults to all of
    them. It exists because one column of a pair list can hold two *kinds* at
    once -- a ``*DEFINE_FRICTION`` pair's PIDi is a part or a part set depending
    on the PTYPEi written beside it, row by row -- so :class:`CodedPairsRef`
    expands into one of these per kind, each naming the rows that are of it.
    """

    kind: str
    key: str
    name: str = "pairs"
    role: str = REFERENCES
    rows: tuple[int, ...] | None = None

    def _indices(self, pairs) -> tuple[int, ...]:
        return tuple(range(len(pairs))) if self.rows is None else self.rows

    def read(self, kw):
        pairs = getattr(kw, self.name, None)
        if not pairs:
            return None
        values = []
        for index in self._indices(pairs):
            value = pairs[index].get(self.key)
            if value is None:
                value = 0        # a blank id column names nothing, as a 0 does
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
                return None      # a &parameter -- arithmetic cannot touch it
            values.append(value)
        return _column(values)

    def write(self, kw, values: np.ndarray) -> None:
        pairs = getattr(kw, self.name)
        for index, new in zip(self._indices(pairs), values.tolist(), strict=True):
            if new == 0 and pairs[index].get(self.key) is None:
                continue         # it was blank and still names nothing
            pairs[index][self.key] = int(new)

    def label(self, kw) -> str:
        return f"{kw.name} {self.name}[{self.key!r}]"


@dataclass(frozen=True)
class CodedPairsRef(IdRef):
    """A pair-list id whose kind is chosen by a type field on the *same row*.

    ``*DEFINE_FRICTION`` states friction between two parts -- or between two
    part *sets*, or one of each, which PTYPEi / PTYPEj say per card. The kind
    therefore cannot be fixed in the table and cannot even be fixed per keyword
    the way a ``*CONTACT`` surface's is (:class:`CodedRef`): one friction
    definition may name a part on one line and a part set on the next. So this
    resolves per instance in :func:`refs_for` and expands into a
    :class:`PairsRef` per kind, each carrying the rows of that kind.

    Declaring the column as one kind instead came out right whenever parts and
    part sets happened to move by the same amount -- a whole-deck offset -- and
    wrote a part set's id where a part's belonged for anything else.

    An unrecognised spelling becomes an :class:`UnknownRef` rather than a guess,
    as everywhere else here: LS-DYNA reads anything that is not ``PSET`` as a
    part, but a column this registry does not recognise is one it should not be
    quietly rewriting either.
    """

    key: str
    type_key: str
    kind: str = PART
    role: str = REFERENCES
    name: str = "pairs"
    #: Spelling -> kind, defaulting to :data:`CodedRef.PART_TYPE` (the same
    #: PART / PSET reading a ``*DEFORMABLE_TO_RIGID`` card's PTYPE gets).
    codes: tuple[tuple[object, str], ...] = ()

    def expand(self, kw) -> list[IdRef]:
        pairs = getattr(kw, self.name, None)
        if not pairs:
            return []
        codes = dict(self.codes or CodedRef.PART_TYPE)
        rows: dict[str, list[int]] = {}
        unknown: dict[str, int] = {}
        for index, pair in enumerate(pairs):
            code = pair.get(self.type_key)
            code = code.strip().upper() if isinstance(code, str) else ""
            kind = codes.get(code)
            if kind is None:
                unknown.setdefault(code, index)
                continue
            rows.setdefault(kind, []).append(index)
        out: list[IdRef] = [
            PairsRef(kind, self.key, self.name, self.role, tuple(indices))
            for kind, indices in rows.items()]
        out += [UnknownRef(self.kind, f"{self.name}[{index}] {self.key!r}",
                           f"{self.type_key.upper()}={code!r} is not a part type "
                           "this registry knows")
                for code, index in unknown.items()]
        return out

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("CodedPairsRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.name}[{self.key!r}]"


@dataclass(frozen=True)
class OptionOperandRef(IdRef):
    """The operands of one ``*SET_*_GENERAL`` option card.

    ``PART 3 5`` on a ``*SET_NODE_GENERAL`` holds two *part* ids, while the
    ``NODE`` card beside it holds node ids -- so the kind belongs to the option,
    not to the keyword, and each card gets its own reference. Produced by
    :class:`GeneralOptionsRef`, which reads the kinds off the keyword class.
    """

    kind: str
    index: int
    option: str
    role: str = REFERENCES

    def _entry(self, kw):
        return kw.entries[self.index]

    def read(self, kw):
        return _column(self._entry(kw).ids)

    def write(self, kw, values: np.ndarray) -> None:
        self._entry(kw).ids = [int(v) for v in values.tolist()]

    def label(self, kw) -> str:
        return f"{kw.name} option {self.option!r} operands"


@dataclass(frozen=True)
class GeneralOptionsRef(IdRef):
    """Expands to one reference per option card of a ``*SET_*_GENERAL``.

    Which cards a general set has, and therefore which kinds it references, is a
    property of the *instance* -- so this resolves per keyword in
    :func:`refs_for`, the way :class:`ConnectivityRef` and :class:`CodedRef` do.
    The option-to-kind mapping is declared on the keyword class
    (``OPTION_KINDS``); an option missing from it is one whose operands are not
    entity ids this library models -- ``SALECPT``'s are S-ALE mesh indices, and
    offsetting those would corrupt the set rather than move it -- so it becomes an
    :class:`UnknownRef` and is reported instead of rewritten. An option with no
    operands at all (``ALL``) references nothing and is passed over in silence.
    """

    kind: str
    role: str = REFERENCES

    def expand(self, kw) -> list[IdRef]:
        kinds = getattr(kw, "OPTION_KINDS", {})
        out: list[IdRef] = []
        for index, entry in enumerate(getattr(kw, "entries", ())):
            if not entry.option:
                out.append(UnknownRef(self.kind, f"card {index + 1}",
                                      "the option card could not be parsed"))
                continue
            kind = kinds.get(entry.option)
            if kind is None and entry.removes:
                kind = kinds.get(entry.base_option)
            if kind is not None:
                out.append(OptionOperandRef(kind, index, entry.option, self.role))
            elif entry.ids:
                out.append(UnknownRef(
                    self.kind, f"option {entry.option!r} operands",
                    f"{entry.option} operands are not entity ids",
                    probe=_operands_of(index)))
        return out

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("GeneralOptionsRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} option cards"


def _operands_of(index: int):
    """A probe returning the operands of option card ``index`` (see :class:`UnknownRef`)."""
    def probe(kw):
        return kw.entries[index].ids
    return probe


@dataclass(frozen=True)
class CodedRef(IdRef):
    """An id whose *kind* is chosen by another field's type code.

    ``*CONTACT``'s SURFA names a part, a part set, a segment set, a shell-element
    set or a node set depending on SURFATYP; ``*INITIAL_VELOCITY_GENERATION``'s ID
    likewise follows STYP. The kind therefore cannot be fixed in the table -- it
    is resolved per instance in :func:`refs_for`, and an unrecognised code
    becomes an :class:`UnknownRef` rather than a guess.
    """

    name: str
    code_name: str
    codes: tuple[tuple[object, str], ...]
    kind: str = PART
    role: str = REFERENCES
    #: What a blank code field means. A numeric one reads as 0, the way LS-DYNA
    #: reads any blank fixed-format integer; a character one (PTYPE) as "".
    blank: object = 0
    #: The kind for a code the table does not list. ``None`` -- the default --
    #: reports an unlisted code as a gap, which is right where the manual gives
    #: an enumeration (SURFATYP is 0 to 7 and nothing else). Some fields are not
    #: enumerated: an airbag's SIDTYP is "EQ.0: segment, NE.0: part set ID", so
    #: every other value has a documented meaning and reporting it would be
    #: inventing a gap.
    default: str | None = None

    #: A code whose id field the manual says is *ignored* ("include all
    #: non-spot-weld parts (SURFA field is ignored)"): it names nothing, which is
    #: not the same as a code nobody knows.
    IGNORED = "ignored"

    #: SURFATYP / SURFBTYP code -> the kind a ``*CONTACT`` surface id names. 6 is the
    #: part set of *exempted* parts -- still a part set id.
    CONTACT_SURFACE = ((0, SEGMENT_SET), (1, SHELL_SET), (2, PART_SET),
                       (3, PART), (4, NODE_SET), (5, IGNORED), (6, PART_SET),
                       (7, PART_TREE))
    #: STYP code -> the kind an ``*INITIAL_VELOCITY_GENERATION`` ID names.
    VELOCITY_TARGET = ((1, PART_SET), (2, PART), (3, NODE_SET))
    #: FTYPE -> the kind a ``*SENSOR_DEFINE_FORCE`` TYPEID names (Table 42-3).
    FORCE_SENSOR_TARGET = (("AIRBAG", AIRBAG), ("CONTACT", CONTACT),
                           ("JOINT", JOINT), ("JOINTSTIF", JOINT_STIFFNESS),
                           ("RWALL", RIGIDWALL), ("X-SECTION", CROSS_SECTION))
    #: PTYPE spelling -> the kind the id beside it names, on a
    #: ``*DEFORMABLE_TO_RIGID`` card and a ``*DEFINE_FRICTION`` pair alike. Both
    #: spellings the manual gives, and the blank the field defaults to.
    PART_TYPE = (("", PART), ("PART", PART), ("PSET", PART_SET))

    def expand(self, kw) -> list[IdRef]:
        values = getattr(kw, "values", None)
        if not isinstance(values, Mapping) or not values.get(self.name):
            return []                          # blank / 0: names nothing
        code = values.get(self.code_name)
        if code is None:
            code = self.blank
        if isinstance(code, str):
            code = code.strip().upper()
        kind = dict(self.codes).get(code if isinstance(code, (int, str)) else None,
                                    self.default)
        if kind is None:
            return [UnknownRef(self.kind, self.name,
                               f"{self.code_name.upper()}={code!r} is not a type "
                               "code this registry knows")]
        if kind == self.IGNORED:
            return []
        return [ValueRef(kind, self.name, self.role)]

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("CodedRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class SignedRef(IdRef):
    """An id whose kind follows its own *sign*.

    LS-DYNA overloads a column by sign in several places: ``*PART_MOVE``'s CID
    is a coordinate system when positive and a ``*DEFINE_VECTOR`` when negative,
    and a section's QR is a quadrature *rule number* when positive and an
    ``*INTEGRATION_*`` id when negative. Neither reading can be fixed in the
    table, and taking one of them for both would move an id of the kind it is
    not -- so the sign is read per instance, here.

    ``positive`` or ``negative`` given as None says that sign does not name an
    entity at all (a quadrature rule is a number, not an id), and the reference
    then contributes nothing rather than a guess. The sign itself survives a
    remap: :func:`offset` moves a negative id's magnitude and keeps its sign.
    """

    name: str
    positive: str | None = None
    negative: str | None = None
    role: str = REFERENCES
    kind: str = PART

    def expand(self, kw) -> list[IdRef]:
        values = getattr(kw, "values", None)
        value = _as_id(values.get(self.name)) if isinstance(values, Mapping) else None
        if not value:
            return []                          # blank, 0, or not a plain integer
        kind = self.positive if value > 0 else self.negative
        return ([ValueRef(kind, self.name, self.role, signed=value < 0)]
                if kind is not None else [])

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("SignedRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class SignedArrayRef(IdRef):
    """The ids of one sign in a signed id array.

    ``*SET_PART_TREE`` lists its components in one column, a sub-branch when
    positive and a part when negative. The ids are read *with* their sign, as
    :class:`SignedRef` reads one, so :func:`offset` and :func:`substitute` move
    the magnitude and keep the sign; and written back into the same slots.
    """

    kind: str
    name: str
    negative: bool = False
    role: str = REFERENCES
    signed = True

    def _slots(self, kw) -> tuple[np.ndarray, np.ndarray] | None:
        values = _column(getattr(kw, self.name, None))
        if values is None:
            return None
        return values, (values < 0) if self.negative else (values > 0)

    def read(self, kw):
        slots = self._slots(kw)
        if slots is None or not slots[1].any():
            return None
        values, mask = slots
        return values[mask].astype(np.int64)

    def write(self, kw, values: np.ndarray) -> None:
        current, mask = self._slots(kw)
        current = current.astype(np.int64).copy()
        current[mask] = values
        setattr(kw, self.name, current)

    def label(self, kw) -> str:
        return f"{kw.name} {self.name} ({'negative' if self.negative else 'positive'})"


@dataclass(frozen=True)
class VariantRef(IdRef):
    """An id whose kind is chosen by the keyword's own name suffix.

    ``*BOUNDARY_PRESCRIBED_MOTION_NODE`` constrains a node,
    ``..._SET`` a node set and ``..._RIGID`` a part -- one field, three kinds,
    told apart by the option in the keyword name. Also used for a field that
    only *exists* under an option (``_ID``'s WID): with the option absent the
    field is absent, and that is not a gap.

    ``suffixes`` are matched by containment and in order, so list the more
    specific token first when two overlap.
    """

    name: str
    suffixes: tuple[tuple[str, str], ...]
    kind: str = NODE
    role: str = REFERENCES
    store: str = "values"
    #: Kind to use when no option token matches. ``None`` means the field only
    #: exists *under* one of the options (``_ID``'s WID), so its absence is
    #: normal and its presence without a match is a gap worth reporting.
    default: str | None = None

    def expand(self, kw) -> list[IdRef]:
        upper = kw.name.upper()
        kind = self.default
        for suffix, matched in self.suffixes:
            # containment, not endswith: LS-DYNA option tokens compose in any
            # order (``*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE`` still has WID).
            if suffix in upper:
                kind = matched
                break
        if kind is not None:
            return [ValueRef(kind, self.name, self.role) if self.store == "values"
                    else ColumnRef(kind, self.name, self.role, self.store)]
        store = getattr(kw, self.store, None)
        if isinstance(store, Mapping) and self.name not in store:
            return []              # the option that carries this field is absent
        return [UnknownRef(self.kind, self.name,
                           f"{kw.name} is not an option this registry knows")]

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("VariantRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class DynaPosNodesRef(IdRef):
    """An ``*ASSEMBLY``'s ``<DYNA_POS_NODES>``: up to three nodes, or one node set.

    Primer23UsersManual 20.2: the card is "3-nodes or 1-node_set", and bit 8 of
    ``<dyna_pos>`` -- "cable attachment nodes are kept in a SET_NODE" -- says
    which. The kind is a property of the instance, so this is expanded by
    :func:`refs_for` into an :class:`ArrayRef` of the right kind.
    """

    name: str = "dyna_pos_nodes"
    kind: str = NODE
    role: str = REFERENCES

    def expand(self, kw) -> list[IdRef]:
        kind = NODE_SET if (kw.dyna_pos or 0) & 8 else NODE
        return [ArrayRef(kind, self.name, self.role)]

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("DynaPosNodesRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.name}"


@dataclass(frozen=True)
class PrefixedTextIdRef(TextIdRef):
    """An id written in a character field after a letter: ``F1000``.

    ``*SENSOR_DEFINE_ELEMENT``'s COMP names a ``*DEFINE_FUNCTION`` as ``F`` and
    its id. Any other word (``XX``, ``VM``) names nothing; a rewritten id is
    written back with its prefix.
    """

    prefix: str = "F"

    def read_one(self, kw):
        values = getattr(kw, "values", None)
        raw = values.get(self.name) if isinstance(values, Mapping) else None
        if isinstance(raw, str):
            raw = raw.strip()
            head, rest = raw[:len(self.prefix)], raw[len(self.prefix):]
            if head.upper() == self.prefix.upper() and rest.isascii() and rest.isdigit():
                return int(rest)
        return None

    def write_one(self, kw, value: int) -> None:
        kw.values[self.name] = f"{self.prefix}{value}"


@dataclass(frozen=True)
class PatternRef(IdRef):
    """Every field whose name matches ``pattern``, each an id of ``kind``.

    For a keyword that grows fields with its cards (``*SENSOR_SWITCH_CALC-LOGIC``
    adds ``SWIT8`` .. on continuation cards). Resolved per keyword in
    :func:`refs_for`; a blank field names nothing.
    """

    kind: str
    pattern: str
    role: str = REFERENCES
    signed: bool = False

    def expand(self, kw) -> list[IdRef]:
        values = getattr(kw, "values", None)
        if not isinstance(values, Mapping):
            return []
        return [ValueRef(self.kind, name, self.role, signed=self.signed, optional=True)
                for name in values if re.fullmatch(self.pattern, name)]

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("PatternRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.pattern}"


#: What a :class:`ComputedRef` chooser answers when the kind cannot be told.
UNDECIDED = "undecided"


@dataclass(frozen=True)
class ComputedRef(IdRef):
    """An id whose kind a function of the keyword's other values chooses.

    ``choose(kw)`` returns a kind, ``None`` for a value that names nothing this
    registry numbers (a type with no kind of its own, a flag), or
    :data:`UNDECIDED` where the cards do not say -- reported as a gap, as an
    unrecognised code is for :class:`CodedRef`. A blank or zero field names
    nothing. ``signed``: the sign is not part of the id (a negative ELEMID).
    """

    name: str
    choose: object
    why: str = "the kind of this id depends on values this registry cannot read"
    kind: str = PART
    role: str = REFERENCES
    signed: bool = False

    def expand(self, kw) -> list[IdRef]:
        values = getattr(kw, "values", None)
        if not isinstance(values, Mapping) or not values.get(self.name):
            return []
        kind = self.choose(kw)
        if kind is None:
            return []
        if kind == UNDECIDED:
            return [UnknownRef(self.kind, self.name, self.why)]
        return [ValueRef(kind, self.name, self.role, signed=self.signed, optional=True)]

    def read(self, kw):                       # pragma: no cover - always expanded
        raise NotImplementedError("ComputedRef is expanded by refs_for()")

    def label(self, kw) -> str:               # pragma: no cover - always expanded
        return f"{kw.name} {self.name}"


# -- when a value-or-curve field names a curve -------------------------------
#: A curve or table id field. The sign is an option of the curve rather than a
#: switch between readings (a negative LCSR asks for a binary search, a negative
#: LCREGD for a table over triaxiality), so any non-zero value is the id.
ANY_SIGN = "any"
#: ``LT.0: |value| is a load curve ID`` -- the column holds the quantity itself
#: otherwise. The common spelling on a material card (``*MAT_MUSCLE``'s ALM..SSP,
#: ``*MAT_VISCOELASTIC``'s moduli, a discrete beam's stiffnesses).
NEGATIVE = "negative"
#: ``GT.0: a curve ID, LT.0: the negative of a constant value`` -- the other way
#: round, which is how ``*MAT_GENERAL_VISCOELASTIC``'s moisture card reads.
POSITIVE = "positive"
#: Negative, or one and above: ``*MAT_FABRIC``'s TSRFAC is a factor between zero
#: and one, a curve id when negative, and a curve id "using an alternate method"
#: from one up.
NEGATIVE_OR_ONE_UP = "negative_or_one_up"

_SIGN_TESTS = {
    ANY_SIGN: lambda value: True,
    NEGATIVE: lambda value: value < 0,
    POSITIVE: lambda value: value > 0,
    NEGATIVE_OR_ONE_UP: lambda value: value < 0 or value >= 1,
}


@dataclass(frozen=True)
class NumberRef(IdRef):
    """An id in a card field that may also hold a number -- mostly a curve.

    ``kind`` is CURVE unless said otherwise: a curve or table id is by far the
    common case, but the same shape holds a coordinate system (``*MAT_FABRIC``'s
    AOPT, "LT.0.0: the absolute value of AOPT is a coordinate system ID") or a
    node (``*MAT_RIGID``'s SPCNID, typed F on some decks).

    A ``*MAT_*`` card types most of its curve columns F, and a deck writes them
    either way -- ``100`` or ``100.0`` -- so the field arrives as an int or a
    float and :class:`ValueRef`, which only takes an int, would pass the float
    over in silence. Many of them are also *two* fields in one: the quantity,
    or, written with the sign ``sign`` names, the id of a curve giving it. Only
    that sign makes it a reference; the other is a modulus or a factor, and
    offsetting it would change the material.

    So a value is an id here when it is integral and passes the sign test, and a
    rewritten id is written back in the form it was read in (a float stays a
    float, and its sign stays put -- :func:`offset` moves the magnitude). A
    non-integral value is a quantity, whatever its sign, and is left alone.

    ``when`` is an optional ``kw -> bool`` for a column whose meaning follows
    another field: ``*MAT_OGDEN_RUBBER``'s MUi are curve ids only for N = -1,
    and ``*MAT_SPOTWELD``'s card 2 reads as failure resultants, stresses, user
    values or notch geometry depending on OPT. Where it says no, the column is
    not a reference at all.

    The fields are on cards a material need not write, so an absent field is
    not reported as a drifted declaration; the test suite checks every name
    against its class instead.
    """

    name: str
    sign: str = ANY_SIGN
    when: object | None = None
    kind: str = CURVE
    role: str = REFERENCES
    scalar: bool = True
    signed = True

    def applies(self, kw) -> bool:
        """Whether the column is a reference at all on this instance."""
        return self.when is None or bool(self.when(kw))

    def read_one(self, kw):
        return self._signed(kw, None)

    def id_in(self, kw, resolve=None) -> int | None:
        """The id this field names on ``kw``, or ``None``.

        Positive -- the sign is how the field is spelled, not part of the id.
        ``resolve`` turns a raw value into a number first, so a caller holding
        the deck's parameters can see through a ``&parameter``; one it cannot
        resolve names nothing here.
        """
        value = self._signed(kw, resolve)
        return None if value is None else abs(value)

    def _signed(self, kw, resolve) -> int | None:
        values = getattr(kw, "values", None)
        if not isinstance(values, Mapping) or not self.applies(kw):
            return None
        raw = values.get(self.name)
        if resolve is not None:
            try:
                raw = resolve(raw)
            except Exception:  # noqa: BLE001 -- unknown / cyclic parameter
                return None
        value = _integral(raw)
        if not value or not _SIGN_TESTS[self.sign](value):
            return None
        return value

    def read(self, kw):
        value = self.read_one(kw)
        return None if value is None else np.array([value], dtype=np.int64)

    def write_one(self, kw, value: int) -> None:
        old = kw.values.get(self.name)
        kw.values[self.name] = float(value) if isinstance(old, float) else value

    def write(self, kw, values: np.ndarray) -> None:
        self.write_one(kw, int(values[0]))

    def label(self, kw) -> str:
        return f"{kw.name} field {self.name!r}"


def _integral(value) -> int | None:
    """A card value as an ``int`` when it is a whole number, else ``None``.

    Unlike :func:`_as_id` this takes an integral float too: a curve column typed
    F carries its id as ``100.0`` as often as ``100``.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return None


def _as_id(value) -> int | None:
    """A card value as a plain ``int``, or ``None`` if it does not name an id.

    A blank field (``None``) names nothing. A
    :class:`~HBMToolbox.DynaParser.core.field.ParameterRef` (``&nid``) *is* an id
    but cannot be rewritten arithmetically -- it returns ``None`` too and is
    reported by the caller.
    """
    if type(value) is int:                     # the overwhelmingly common case
        return value
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _column(col) -> np.ndarray | None:
    """An id column as int64, or ``None`` when it is absent or not integral."""
    if col is None:
        return None
    col = np.asarray(col)
    if col.size == 0 or not np.issubdtype(col.dtype, np.integer):
        return None
    return col


def _is_parameter(value) -> bool:
    """Whether a card value is an unresolvable ``&parameter`` reference."""
    return isinstance(value, ParameterRef)


def _merge_around_parameters(current: list, values: list) -> list:
    """``current`` with its plain ids replaced by ``values`` in order, its
    ``&parameter`` references left where they were."""
    new = iter(values)
    return [v if _is_parameter(v) else next(new) for v in current]


def _report_parameters(kw, ref: IdRef, report: IdRemapReport) -> None:
    """Report the ``&parameter`` ids of a list reference: real ids no
    arithmetic can move (or match), so a gap of the walk."""
    count = getattr(ref, "parameters", None)
    if count is not None and (n := count(kw)):
        report.skip(ref.label(kw), f"{n} id(s) are &parameter references")


# -- transforms --------------------------------------------------------------
class Transform:
    """How a remap rewrites ids, and what it can say about itself.

    A bare ``ndarray -> ndarray`` callable is enough for a column, but not for a
    ``*SET_*_GENERATE`` range: ``(1, 10)`` stands for ten ids the array never
    holds, so rewriting its ends is only correct if the transform shifts every id
    in between by the same amount. :attr:`uniform_shift` says whether it does,
    and :meth:`affects_range` answers the other case -- whether an id *inside*
    the range moved -- which is what makes the range a reportable gap rather than
    a silent one.
    """

    #: The constant added to every id, or ``None`` when the remap is not a shift.
    uniform_shift: int | None = None

    def __call__(self, values: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def affects_range(self, begin: int, end: int) -> bool:
        """Whether any id in the inclusive range ``begin..end`` is rewritten."""
        return True                            # unknown domain: assume it does

    def affects(self, values: np.ndarray) -> bool:
        """Whether any of ``values`` is rewritten.

        Lets a reference the engine cannot *rewrite* still say whether it is
        actually affected -- so a gap is reported when it matters and stays quiet
        when the remap misses it entirely.
        """
        return True                            # unknown domain: assume it does

    def one(self, value: int) -> int:
        """The remap of a single id, without going through numpy.

        Card fields hold one integer each and make up most of a deck's keywords;
        the array form spends more on building a 1-element array and running four
        vectorised passes over it than on the arithmetic. Subclasses that cannot
        answer scalar-wise leave this as the array call.
        """
        return int(self(np.array([value], dtype=np.int64))[0])


class _Offset(Transform):
    """See :func:`offset`."""

    def __init__(self, delta: int) -> None:
        self.uniform_shift = int(delta)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        # sign() is 0 at 0, so this leaves "names nothing" alone and moves a
        # negative id's magnitude while keeping its sign -- no boolean mask and
        # no fancy indexing, which is ~2.7x faster over a bulk column.
        return values + np.sign(values) * self.uniform_shift

    def affects_range(self, begin: int, end: int) -> bool:
        return self.uniform_shift != 0

    def affects(self, values: np.ndarray) -> bool:
        return self.uniform_shift != 0 and bool(np.any(values != 0))

    def one(self, value: int) -> int:
        # 0 names nothing; a negative id keeps its sign, its magnitude moves.
        if value > 0:
            return value + self.uniform_shift
        return value - self.uniform_shift if value < 0 else 0


class _Substitute(Transform):
    """See :func:`substitute`."""

    def __init__(self, mapping: dict[int, int]) -> None:
        #: The map itself, for the scalar path -- one dict hit beats building a
        #: 1-element array and searchsorting it.
        self.mapping = {int(k): int(v) for k, v in mapping.items()}
        self.keys = np.fromiter(sorted(int(k) for k in mapping), dtype=np.int64,
                                count=len(mapping))
        self.vals = np.array([int(mapping[int(k)]) for k in self.keys],
                             dtype=np.int64)
        if not mapping:
            self.uniform_shift = 0             # an empty map moves nothing

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if not len(self.keys):
            return values
        magnitude = np.abs(values)
        pos = np.clip(np.searchsorted(self.keys, magnitude), 0, len(self.keys) - 1)
        hit = self.keys[pos] == magnitude
        return np.where(hit, np.sign(values) * self.vals[pos], values)

    def affects_range(self, begin: int, end: int) -> bool:
        lo, hi = (begin, end) if begin <= end else (end, begin)
        return bool(np.searchsorted(self.keys, hi, "right")
                    > np.searchsorted(self.keys, lo, "left"))

    def affects(self, values: np.ndarray) -> bool:
        return bool(len(self.keys)) and bool(np.isin(np.abs(values), self.keys).any())

    def one(self, value: int) -> int:
        if value == 0:                         # 0 names nothing, even if mapped
            return 0
        mapped = self.mapping.get(value if value > 0 else -value)
        if mapped is None:
            return value
        return mapped if value > 0 else -mapped


class _ShiftMembers(Transform):
    """See :func:`shift_members`."""

    def __init__(self, members, delta: int) -> None:
        self.keys = sorted_unique(np.abs(np.asarray(members, dtype=np.int64)))
        self.keys = self.keys[self.keys != 0]
        self.delta = int(delta)
        if not len(self.keys) or not self.delta:
            self.uniform_shift = 0             # nothing moves

    def _hit(self, magnitude: np.ndarray) -> np.ndarray:
        if not len(self.keys):
            return np.zeros(magnitude.shape, dtype=bool)
        pos = np.clip(np.searchsorted(self.keys, magnitude), 0, len(self.keys) - 1)
        return self.keys[pos] == magnitude

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return np.where(self._hit(np.abs(values)), values + np.sign(values) * self.delta,
                        values)

    def affects_range(self, begin: int, end: int) -> bool:
        lo, hi = (begin, end) if begin <= end else (end, begin)
        return bool(np.searchsorted(self.keys, hi, "right")
                    > np.searchsorted(self.keys, lo, "left"))

    def range_shift(self, begin: int, end: int) -> int | None:
        """The shift a generated range ``begin..end`` takes whole, or None.

        Every id in it a member: the range moves by ``delta``. None of them: it
        stays. Some: it cannot be kept a range, and the caller reports it.
        """
        lo, hi = (begin, end) if begin <= end else (end, begin)
        inside = int(np.searchsorted(self.keys, hi, "right")
                     - np.searchsorted(self.keys, lo, "left"))
        if inside == 0:
            return 0
        return self.delta if inside == hi - lo + 1 else None

    def affects(self, values: np.ndarray) -> bool:
        return bool(self.delta) and bool(self._hit(np.abs(values)).any())

    def one(self, value: int) -> int:
        if value == 0 or not self._hit(np.array([abs(value)]))[0]:
            return value
        return value + self.delta if value > 0 else value - self.delta


def shift_members(members, delta: int) -> Transform:
    """A transform adding ``delta`` to the ids in ``members`` and to no other.

    What a merge wants: the source deck's *own* entities move out of the way,
    and a reference to one it does not define -- a seat contact naming the
    body's part set -- is left pointing where it pointed. Sign-preserving like
    :func:`offset`; held as a sorted array, so a million node ids cost eight
    megabytes rather than a dict. A ``*SET_*_GENERATE`` range moves when every
    id in it is a member and stays when none is (:meth:`_ShiftMembers.range_shift`).

    Examples
    --------
    >>> shift_members([1, 2, 5], 100)(np.array([1, 3, -5, 0])).tolist()
    [101, 3, -105, 0]
    """
    return _ShiftMembers(members, delta)


def offset(delta: int) -> Transform:
    """A transform adding ``delta`` to every non-zero id (the LS-DYNA IDxOFF rule).

    Zero means "none" in almost every LS-DYNA id field (an unset optional
    reference, a triangle's fourth node slot) and is left alone. A negative id
    keeps its sign and has its *magnitude* offset -- a negated load-curve id
    still names the same curve.

    Examples
    --------
    >>> offset(1000)(np.array([1, 0, -2, 5])).tolist()
    [1001, 0, -1002, 1005]
    """
    return _Offset(delta)


def substitute(mapping: dict[int, int]) -> Transform:
    """A transform replacing ids per ``mapping``; ids absent from it pass through.

    Sign-preserving like :func:`offset`, so a negated reference follows its
    entity. Vectorised through a sorted lookup table rather than a per-id dict
    hit, which matters on a million-row connectivity column.

    Examples
    --------
    >>> substitute({5: 3})(np.array([4, 5, 0, -5])).tolist()
    [4, 3, 0, -3]
    """
    return _Substitute(mapping)


# -- the registry ------------------------------------------------------------
_REGISTRY: dict[type, tuple[IdRef, ...]] | None = None
#: ``class -> (references, any needs the instance)``, filled by :func:`refs_for`
#: and dropped whenever the registry is rebuilt.
_RESOLVED: dict[type, tuple[tuple[IdRef, ...] | None, bool]] = {}


def _spotweld_opt(kw) -> int | None:
    """``*MAT_SPOTWELD``'s OPT, or ``None`` without ``_DAMAGE-FAILURE``.

    Without the option there is no card 3 and card 2 is 2a, the resultants. A
    blank OPT is 0, as LS-DYNA reads any blank; one that is not a plain number (a
    ``&parameter``) is returned as ``None`` too, so card 2 is read the default
    way -- the resultants -- rather than not at all.
    """
    if "_DAMAGE-FAILURE" not in kw.name.upper():
        return None
    value = kw.values.get("opt")
    return 0 if value is None else _integral(value)


def _spotweld_resultants(kw) -> bool:
    """Card 2a / 2b: NRR..MTT are failure resultants, a curve when negative."""
    return _spotweld_opt(kw) in (None, -2, -1, 0)


def _spotweld_stresses(kw) -> bool:
    """Card 2b or 2c: the first two columns are a resultant or SIGAX / SIGTAU,
    a curve when negative either way."""
    return _spotweld_resultants(kw) or _spotweld_opt(kw) == 1


def _spotweld_direction_curves(kw) -> bool:
    """Card 2h (OPT = 11): the first two columns are LCT / LCC, curve ids."""
    return _spotweld_opt(kw) == 11


def _spotweld_function(kw) -> bool:
    """Card 3's FVAL is a ``*DEFINE_FUNCTION`` id for OPT = 0, a value otherwise."""
    return "_DAMAGE-FAILURE" in kw.name.upper() and _spotweld_opt(kw) == 0


def _diem_plastic_displacement(k: int):
    """``*MAT_ADD_EROSION`` DIEM pair ``k``: Q1 is the plastic displacement at
    failure (negative: a table of it) for DETYP = 0, a fracture energy for 1."""
    def when(kw) -> bool:
        return (_integral(kw.values.get(f"detyp_{k}")) or 0) == 0
    return when


def _ogden_curves(kw) -> bool:
    """``*MAT_OGDEN_RUBBER``'s MUi / ALPHAi are curves of temperature for N = -1."""
    return _integral(kw.values.get("n")) == -1


def _tiebreak_curves(kw) -> bool:
    """An AUTOMATIC TIEBREAK's NFLS / SFLS / ERATEN / ERATES are curves of
    temperature for OPTION = -9 or -11 (Mortar only) -- R16 Vol I p. 11-36."""
    return _integral(kw.values.get("option")) in (-9, -11)


def _fabric_curve_columns(kw) -> bool:
    """``*MAT_FABRIC`` card 3's second and third columns are FLC / FAC.

    Except under card 3a -- ``0 < X0 < 1`` -- where they are X2 / X3, the
    porosity coefficients of Anagonye and Wang, and no curve at all. An X0 that
    is not a plain number is read as the default card, 3b.
    """
    x0 = kw.values.get("x0")
    if isinstance(x0, bool) or not isinstance(x0, (int, float)):
        return True
    return not 0 < x0 < 1


def _material_curves(mat) -> dict[type, tuple[NumberRef, ...]]:
    """The curve and table ids each modelled ``*MAT_*`` holds, per the R16 manual.

    A material not listed holds none beside its MID. Where a column is a curve id
    only under one sign, or only under another field's value, the reference says
    so (:class:`NumberRef`); a function id (``*DEFINE_FUNCTION``) is of kind CURVE
    too, since functions, tables and curves share one id space.
    """
    def refs(sign, *names, when=None):
        return tuple(NumberRef(name, sign, when) for name in names)

    rate_curves = refs(ANY_SIGN, "lcss", "lcsr")
    return {
        # LT.0: |E| is a curve of the modulus against EFUNC's variable.
        mat.MatElastic: refs(NEGATIVE, "e"),
        mat.MatPiecewiseLinearPlasticity: rate_curves,
        mat.MatDamage2: rate_curves,
        mat.MatModifiedPiecewiseLinearPlasticity:
            rate_curves + refs(ANY_SIGN, "lctsrf", "lcemod"),
        mat.MatPlasticityWithDamage: rate_curves + refs(ANY_SIGN, "lcdm"),
        mat.MatPlasticityCompressionTension:
            refs(ANY_SIGN, "lcidc", "lcidt", "lcsrc", "lcsrt", "lcfail"),
        # Each of card 2's five is "LT.0.0: Absolute value gives load curve ID"
        # and a constant otherwise (SSP: or a table, and 0 the exponential).
        mat.MatMuscle: refs(NEGATIVE, "alm", "sfr", "svs", "svr", "ssp"),
        mat.MatSpringMuscle: refs(NEGATIVE, "sv", "a", "tl", "tv", "fpe"),
        mat.MatSimplifiedRubber: refs(ANY_SIGN, "lctbid", "lcunld"),
        mat.MatOgdenRubber: (
            refs(ANY_SIGN, "tbhys", "lcbi", "lcpl", "lcid1", "lcid2")
            + refs(ANY_SIGN, *(f"mu{i}" for i in range(1, 9)),
                   *(f"alpha{i}" for i in range(1, 9)), when=_ogden_curves)),
        mat.MatViscoelastic: refs(NEGATIVE, "bulk", "g0", "gi", "beta"),
        # LCID / LCIDK are relaxation curves; the _MOISTURE card is the one
        # place a *positive* value is the curve ("LT.0.0: Specifies the
        # negative of a constant value").
        mat.MatGeneralViscoelastic: (refs(ANY_SIGN, "lcid", "lcidk")
                                     + refs(POSITIVE, "alpha", "beta", "gamma", "mst")),
        mat.MatLowDensityFoam: refs(ANY_SIGN, "lcid") + refs(NEGATIVE, "damp"),
        mat.MatCrushableFoam: refs(ANY_SIGN, "lcid"),
        mat.MatFuChangFoam: refs(ANY_SIGN, "tbid", "pvid"),
        # A negative LCID is a curve too -- force against true strain.
        mat.MatCableDiscreteBeam: refs(ANY_SIGN, "lcid"),
        mat.MatSeatbelt: refs(ANY_SIGN, "llcid", "ulcid"),
        mat.MatSpringNonlinearElastic: refs(ANY_SIGN, "lcd", "lcr"),
        mat.MatSpringGeneralNonlinear: refs(ANY_SIGN, "lcdl", "lcdu"),
        mat.MatNonlinearElasticDiscreteBeam: refs(
            ANY_SIGN, *(f"lcid{axis}{d}" for axis in ("t", "r", "td", "rd")
                        for d in "rst")),
        mat.MatNonlinearPlasticDiscreteBeam: (
            refs(NEGATIVE, "tkr", "tks", "tkt", "rkr", "rks", "rkt")
            + refs(ANY_SIGN, *(f"lcp{q}{d}" for q in "dm" for d in "rst"))
            + refs(NEGATIVE, *(f"{q}fail{d}" for q in "fmut" for d in "rst"))),
        mat.MatFabric: (
            refs(NEGATIVE, "flc", "fac", when=_fabric_curve_columns)
            + refs(NEGATIVE, "ela")
            + refs(NEGATIVE_OR_ONE_UP, "tsrfac")
            + refs(ANY_SIGN, "lca", "lcb", "lcab", "lcua", "lcub", "lcuab",
                   "lcaa", "lcbb")),
        # SIGY LT.0 is a yield curve or table. Card 2's columns are named for the
        # resultants but hold what OPT says; see the _spotweld_* predicates.
        mat.MatSpotweld: (
            refs(NEGATIVE, "sigy")
            + refs(NEGATIVE, "nrr", "nrs", when=_spotweld_stresses)
            + refs(NEGATIVE, "nrt", "mrr", "mss", "mtt", when=_spotweld_resultants)
            + refs(ANY_SIGN, "nrr", "nrs", when=_spotweld_direction_curves)
            + refs(ANY_SIGN, "fval", when=_spotweld_function)),
        mat.MatAddErosion: (
            refs(NEGATIVE, "sigp1", "sigvm", "mxeps")
            + refs(ANY_SIGN, "lcregd", "lcfld", "lceps12", "lceps13", "lcepsmx",
                   "ffunc")               # FFUNC: a *DEFINE_FUNCTION, which shares the curve ids
            # The damage model of R10 and before (IDAM != 0): GISSMO's curves as on
            # *MAT_ADD_DAMAGE_GISSMO, and per DIEM pair P1 (always a curve or
            # table) and Q1 (negative: a table, for DETYP = 0).
            + refs(ANY_SIGN, "lcsdg", "lcsrs")
            + refs(NEGATIVE, "ecrit", "fadexp")
            + tuple(ref for k in range(1, mat.MatAddErosion.DIEM_NAMED + 1)
                    for ref in refs(ANY_SIGN, f"p1_{k}")
                    + refs(NEGATIVE, f"q1_{k}", when=_diem_plastic_displacement(k)))),
        # LCSDG negative is a *DEFINE_FUNCTION id, which shares the curve ids.
        mat.MatAddDamageGissmo: (
            refs(ANY_SIGN, "lcsdg", "lcregd", "lcsoft", "lcsrs", "lcdlim")
            + refs(NEGATIVE, "ecrit", "fadexp")),
    }


# -- the *SENSOR_* ids ---------------------------------------------------------
#: ``*SENSOR_CONTROL`` TYPE -> the kind its TYPEID names. ``None``: it names
#: nothing (``FUNCTION``: the value ``SENSOR(cntlid)`` takes when off; ``EM``) or
#: names something this registry has no kind for -- listed in
#: :data:`CONTROL_TARGET_UNNUMBERED`. ``ELESET`` follows its ESTYP instead
#: (:data:`ELEMENT_SET_KINDS`). A boundary condition, a moving pressure, a
#: constrained-local or a pore-pressure boundary has no id of its own here; a
#: ``*LOAD_SEGMENT_SET`` is taken by the segment set it loads.
CONTROL_TARGET_KINDS: dict[str, str | None] = {
    "AIRBAG": AIRBAG, "BAGVENTPOP": AIRBAG, "CPM": AIRBAG,
    "BELTPRET": SEATBELT, "BELTRETRA": SEATBELT, "BELTSLIP": SEATBELT,
    "CONTACT": CONTACT, "CONTACT2D": CONTACT,
    "CNRB": PART,                       # the nodal rigid body is numbered as a part
    "DEF2RIG": SWITCH_SET, "JOINT": JOINT, "JOINTSTIF": JOINT_STIFFNESS,
    "LOADTHM": NODE_SET, "POREAIR": PART, "RWALL": RIGIDWALL, "SPOTWELD": WELD,
    "CURVE": CURVE, "PRESSURE": SEGMENT_SET,
    "EM": None, "FUNCTION": None,
    "CONSTRL": None, "M PRESSURE": None, "PZBC": None, "SPC": None, "BPWPN": None,
    "PRESC-MOT": None, "PRESC-ORI": None,
}
#: The TYPEs of :data:`CONTROL_TARGET_KINDS` whose id is real but has no kind here.
CONTROL_TARGET_UNNUMBERED = frozenset({"CONSTRL", "M PRESSURE", "PZBC", "SPC", "BPWPN",
                                       "PRESC-MOT", "PRESC-ORI"})
#: Element type word (ESTYP, ``*SENSOR_DEFINE_MISC`` I0, ETYPE) -> the kind of
#: its element set. Thick shells and seat belt elements have none.
ELEMENT_SET_KINDS: dict[str, str] = {
    "BEAM": BEAM_SET, "DISC": DISCRETE_SET, "DISC-ELE": DISCRETE_SET,
    "SHELL": SHELL_SET, "SOLID": SOLID_SET,
}
_ELEMENT_WORDS = frozenset({*ELEMENT_SET_KINDS, "TSHELL", "SEATBELT"})
#: ``*SENSOR_DEFINE_MISC`` MTYPE -> the kind of I1 (ANGLE: I1 .. I4). BNDOUT
#: (a prescribed motion) and ICVOL (a control volume) have none here; NFAILE
#: follows I0.
MISC_TARGET_KINDS: dict[str, str | None] = {
    "ANGLE": NODE, "CURVE": CURVE, "CVBAG": AIRBAG, "MATSUM": PART_SET,
    "RETRACTOR": SEATBELT, "SLIPRING": SEATBELT, "RIGIDBODY": PART,
    "BNDOUT": None, "ICVOL": None, "TIME": None,
}


def _word(kw, name: str) -> str:
    value = kw.values.get(name)
    return value.strip().upper() if isinstance(value, str) else ""


def _control_target(kw):
    word = _word(kw, "type")
    if word == "ELESET":
        estyp = _word(kw, "estyp")
        return ELEMENT_SET_KINDS.get(estyp, None if estyp in _ELEMENT_WORDS else UNDECIDED)
    if word in CONTROL_TARGET_KINDS:
        return CONTROL_TARGET_KINDS[word]
    return UNDECIDED


def _is_set(kw) -> bool:
    return "SET" in kw.name.upper().split("_")


def _element_sensor_target(kw):
    if not _is_set(kw):
        return ELEMENT
    etype = _word(kw, "etype")
    return ELEMENT_SET_KINDS.get(etype, None if etype in _ELEMENT_WORDS else UNDECIDED)


def _node_sensor_node1(kw):
    return NODE_SET if _is_set(kw) else NODE


def _node_sensor_node2(kw):
    # With SET and SETOPT, NODE2 is a node set of NODE1's length; without
    # SETOPT it may be a node or a node set and the card does not say which --
    # a gap, reported, rather than a guess.
    if not _is_set(kw):
        return NODE
    return NODE_SET if _word(kw, "setopt") else UNDECIDED


def _misc_target(index: int):
    def choose(kw):
        word = _word(kw, "mtype")
        if word == "ANGLE":
            return NODE if 1 <= index <= 4 else None
        if index != 1:
            return None
        if word == "NFAILE":
            etype = _word(kw, "i0")
            return ELEMENT_SET_KINDS.get(etype, None if etype in _ELEMENT_WORDS else UNDECIDED)
        return MISC_TARGET_KINDS.get(word, UNDECIDED if word else None)
    return choose


def _rigid_local_constraints(kw) -> bool:
    """``*MAT_RIGID`` CON1 is a coordinate system id for CMO < 0.

    For CMO > 0 it is a code for which global translations are held.
    """
    cmo = kw.values.get("cmo")
    return isinstance(cmo, (int, float)) and not isinstance(cmo, bool) and cmo < 0


def _rigid_output_system(kw) -> bool:
    """``*MAT_RIGID`` card 3's first column is LCO unless A1..V3 give the axes.

    The manual names the column "LCO or A1" and states no rule. The alternative
    defines the axes by two vectors a and v and takes c = a x v, so it needs v
    and at least a second component of a -- a card with nothing past its first
    column can only be the coordinate system id.
    """
    return not any(kw.values.get(name) for name in ("a2", "a3", "v1", "v2", "v3"))


def _material_other_ids(mat) -> dict[type, tuple[NumberRef, ...]]:
    """The node and coordinate-system ids a modelled ``*MAT_*`` holds (R16)."""
    return {
        # "LT.0.0: The absolute value of AOPT is a coordinate system ID number";
        # 0, 2 and 3 are the axis options.
        mat.MatFabric: (NumberRef("aopt", NEGATIVE, kind=COORDINATE),),
        mat.MatRigid: (
            # "For |CMO| = 2.0, the constraint coordinates are the (initial)
            # coordinates of the node with this ID."
            NumberRef("spcnid", kind=NODE),
            # "If CMO < 0.0, then specify the local coordinate system ID."
            NumberRef("con1", kind=COORDINATE, when=_rigid_local_constraints),
            NumberRef("a1", kind=COORDINATE, when=_rigid_output_system),
        ),
    }


def _build_registry() -> dict[type, tuple[IdRef, ...]]:
    """The class -> references table (built once, on first use).

    Keyed by the most general class that holds for every subclass -- so all 33
    ``*MAT_*`` classes are covered by one ``MaterialKeyword`` entry, and only
    the ones carrying an extra curve id need their own. :func:`refs_for` resolves
    a keyword through its MRO, so a specific entry wins over an inherited one.
    """
    from ..core.framing import FramingKeyword
    from ..core.generic import RawBlockKeyword
    from ..keywords import (
        airbag,
        boundary,
        constrained,
        contact,
        control,
        control_forming,
        control_mpp,
        damping,
        database,
        define,
        define_table,
        deformable,
        element,
        eos,
        group,
        hourglass,
        include,
        initial,
        initial_state,
        integration,
        load,
        mat,
        node,
        parameter,
        part,
        perturbation,
        primer,
        rigidwall,
        section,
        sensor,
        termination,
    )
    from ..keywords import set as set_kw
    from ..keywords.control import _ControlKeyword

    table: dict[type, tuple[IdRef, ...]] = {}

    # -- entities ------------------------------------------------------------
    table[node.NodeKeyword] = (ColumnRef(NODE, "nid", DEFINES),)
    table[node.NodeTransformKeyword] = (EntriesRef(TRANSFORM, index=0),
                                        EntriesRef(NODE_SET, index=1))
    table[element._ElementKeyword] = (ColumnRef(ELEMENT, "eid", DEFINES),
                                      ColumnRef(PART, "pid"),
                                      ConnectivityRef())
    # _COMPOSITE: every ply names its own material (absent without the option).
    for cls in (element.ElementShellKeyword, element.ElementTshellKeyword):
        table[cls] = (*table[element._ElementKeyword],
                      ColumnRef(MATERIAL, "mid", table="plies", positive_only=True))
    # The shell's MCID (card 2 in place of BETA) and its DOF card's scalar nodes.
    table[element.ElementShellKeyword] += (
        ColumnRef(COORDINATE, "mcid", table="thickness"),
        *(ColumnRef(NODE, f"ns{i}", table="scalar_nodes") for i in range(1, 5)))
    # The solid's DOF card: up to eight scalar nodes.
    table[element.ElementSolidKeyword] = (
        *table[element._ElementKeyword],
        *(ColumnRef(NODE, f"ns{i}", table="scalar_nodes") for i in range(1, 9)))
    # ``_INERTIA``: NODEID is the node that defines the centre of mass (0 =
    # none) and the local-system card's CID a *DEFINE_COORDINATE_* (0 = none);
    # ``_ATTACHMENT_NODES``: ANSID is a *SET_NODE; all of them live on cards
    # the part need not carry.
    table[part.PartKeyword] = (ValueRef(PART, "pid", DEFINES),
                               ValueRef(SECTION, "secid"),
                               ValueRef(MATERIAL, "mid"),
                               ValueRef(EOS, "eosid"),
                               ValueRef(HOURGLASS, "hgid"),
                               ValueRef(MATERIAL, "tmid"),
                               ValueRef(NODE, "nodeid", optional=True),
                               ValueRef(NODE_SET, "ansid", optional=True),
                               ValueRef(COORDINATE, "cid", optional=True))
    # A composite part has no section and no single material: each layer names
    # its own (MID = -1 marks a missing ply, TMID = 0 none).
    table[part.PartCompositeKeyword] = (
        ValueRef(PART, "pid", DEFINES), ValueRef(HOURGLASS, "hgid"),
        ColumnRef(MATERIAL, "mid", table="plies", positive_only=True),
        ColumnRef(MATERIAL, "tmid", table="plies", positive_only=True))
    table[mat.MaterialKeyword] = (ValueRef(MATERIAL, "mid", DEFINES),)
    table[section.SectionSolidKeyword] = (ValueRef(SECTION, "secid", DEFINES),)
    # A thick shell's QR is a quadrature rule when positive and an
    # *INTEGRATION_SHELL id when negative, as on a shell section.
    table[section.SectionTshellKeyword] = (
        ValueRef(SECTION, "secid", DEFINES),
        SignedRef("qr", negative=INTEGRATION))
    for cls in (section.SectionDiscreteKeyword, section.SectionSeatbeltKeyword):
        table[cls] = (ValueRef(SECTION, "secid", DEFINES),)
    # A shell's or beam's QR is a quadrature rule *number* when positive and an
    # *INTEGRATION_* id when negative -- the only place a *SECTION_* card holds
    # an id that is not its own.
    for cls in (section.SectionShellKeyword, section.SectionBeamKeyword):
        table[cls] = (ValueRef(SECTION, "secid", DEFINES),
                      SignedRef("qr", negative=INTEGRATION, kind=INTEGRATION))
    table[eos.EosGruneisen] = (ValueRef(EOS, "eosid", DEFINES),
                               ValueRef(CURVE, "lcid"))
    table[hourglass.HourglassKeyword] = (ValueRef(HOURGLASS, "hgid", DEFINES),)

    # ``*MAT_*`` variants that additionally point at a curve or table, or at
    # a node or a coordinate system. A ``*MAT_ADD_*`` card's MID *references*
    # the material it extends: an offset moves it either way, but a merge
    # drops definitions, and it is not one.
    curves, others = _material_curves(mat), _material_other_ids(mat)
    for cls in {*curves, *others}:
        mid = ValueRef(MATERIAL, "mid",
                       REFERENCES if cls.EXTENDS_MATERIAL else DEFINES)
        table[cls] = (mid, *curves.get(cls, ()), *others.get(cls, ()))

    # -- sets ----------------------------------------------------------------
    # A set's own id is its kind; its *members* are whatever the set collects --
    # and an ``_ADD`` set collects other set ids, not entities.
    members = {
        set_kw.SetNodeKeyword: NODE, set_kw.SetPartKeyword: PART,
        set_kw.SetShellKeyword: ELEMENT, set_kw.SetSolidKeyword: ELEMENT,
        set_kw.SetBeamKeyword: ELEMENT,
    }
    own = {
        set_kw.SetNodeKeyword: NODE_SET, set_kw.SetPartKeyword: PART_SET,
        set_kw.SetShellKeyword: SHELL_SET, set_kw.SetSolidKeyword: SOLID_SET,
        set_kw.SetBeamKeyword: BEAM_SET,
    }
    for cls, member_kind in members.items():
        table[cls] = (HeaderRef(own[cls], "sid", DEFINES),
                      ArrayRef(member_kind, "ids"))
    for cls, set_kind, member_kind in (
            (set_kw.SetNodeAddKeyword, NODE_SET, NODE_SET),
            (set_kw.SetPartAddKeyword, PART_SET, PART_SET),
            (set_kw.SetShellAddKeyword, SHELL_SET, SHELL_SET),
            (set_kw.SetSolidAddKeyword, SOLID_SET, SOLID_SET)):
        table[cls] = (HeaderRef(set_kind, "sid", DEFINES),
                      ArrayRef(member_kind, "ids"))
    table[set_kw.SetPartTreeKeyword] = (
        HeaderRef(PART_TREE, "brid", DEFINES),
        SignedArrayRef(PART_TREE, "components"),
        SignedArrayRef(PART, "components", negative=True))
    # ``*SET_NODE_GENERATE`` is the only ``_GENERATE`` form modelled today.
    table[set_kw.SetNodeGenerateKeyword] = (HeaderRef(NODE_SET, "sid", DEFINES),
                                            RangeRef(NODE))
    table[set_kw.SetSegmentKeyword] = (
        HeaderRef(SEGMENT_SET, "sid", DEFINES),
        *(ColumnRef(NODE, f"n{i}", table="segments") for i in range(1, 5)))
    # ``*SET_*_GENERAL`` holds its members in option cards, one kind per option:
    # a ``*SET_NODE_GENERAL``'s NODE card names nodes and its PART card names
    # parts. GeneralOptionsRef expands that per instance off the class's
    # OPTION_KINDS; the kind named here is only the fallback for a card that does
    # not parse. Options whose operands are not entity ids at all (SALECPT) stay
    # an explicit gap.
    _general_members = {set_kw.SetNodeGeneralKeyword: NODE,
                        set_kw.SetPartGeneralKeyword: PART,
                        set_kw.SetShellGeneralKeyword: ELEMENT,
                        set_kw.SetSolidGeneralKeyword: ELEMENT}
    for cls, member_kind in _general_members.items():
        table[cls] = (HeaderRef(_general_kind(cls, set_kw), "sid", DEFINES),
                      GeneralOptionsRef(member_kind))

    # -- referrers -----------------------------------------------------------
    table[contact.ContactKeyword] = (
        AttrRef(CONTACT, "cid", DEFINES),
        CodedRef("surfa", "surfatyp", CodedRef.CONTACT_SURFACE),
        CodedRef("surfb", "surfbtyp", CodedRef.CONTACT_SURFACE),
        ValueRef(BOX, "saboxid"), ValueRef(BOX, "sbboxid"),
        # Optional cards A and C: LCIDAB (airbag thickness over time, contact
        # type a13) and CID_RCF (the system rcforc / ncforc are written in).
        # The columns are typed ``number`` (a flag may be written ``0.0``).
        NumberRef("lcidab"), NumberRef("cid_rcf", kind=COORDINATE),
        # The cards some types carry before Optional Card A (contact.type_cards):
        # curves and tables of a TIEBREAK, COMPOSITE, DRAWBEAD, INTERFERENCE,
        # RIGID, TIEBREAK_SURFACE, THERMAL_FRICTION or ORTHO_FRICTION card, a
        # DRAWBEAD's truss part and bead nodes. A field is on its card only, so
        # on every other contact it is absent and names nothing. NFLS, SFLS,
        # ERATEN and ERATES are curves of temperature for OPTION -9 / -11 only;
        # otherwise they are the strengths and energy release rates themselves.
        *(NumberRef(name) for name in (
            "lcg1c", "lcg2c", "cidmu", "cideta", "lcidrf", "lcidnf", "lceps",
            "lceps2", "lcid1", "lcid2", "lcid", "lcdc", "unlcid", "tblcid",
            "lcfst", "lcfdt", "a", "b", "c", "d", "lch",
            "lc1_sa", "lc2_sa", "lcfsa", "lcpsa", "lc1_sb", "lc2_sb", "lcfsb", "lcpsb")),
        *(NumberRef(name, when=_tiebreak_curves)
          for name in ("nfls", "sfls", "eraten", "erates")),
        NumberRef("dbpid", kind=PART),
        NumberRef("point1", kind=NODE), NumberRef("point2", kind=NODE))
    # LCDT: "optional load curve ID specifying the output time interval", for
    # D3PLOT and INTFOR alike. PSETID is D3PART / D3PLOT only, and CID belongs to
    # FSIFOR / FSILNK, which no class here covers -- so neither is read for
    # INTFOR, and CID for neither.
    table[database.DatabaseBinaryD3plot] = (ValueRef(CURVE, "lcdt"),
                                            ValueRef(PART_SET, "psetid"))
    table[database.DatabaseBinaryIntfor] = (ValueRef(CURVE, "lcdt"),)
    table[database.DatabaseCrossSectionPlane] = (ValueRef(CROSS_SECTION, "id", DEFINES),
                                                 ValueRef(PART_SET, "psid"))
    table[database.DatabaseCrossSectionSet] = (ValueRef(CROSS_SECTION, "id", DEFINES),
                                               ValueRef(NODE_SET, "nsid"),
                                               ValueRef(SHELL_SET, "hsid"),
                                               ValueRef(BEAM_SET, "bsid"),
                                               ValueRef(SHELL_SET, "ssid"),
                                               ValueRef(SOLID_SET, "tsid"),
                                               ValueRef(DISCRETE_SET, "dsid"))
    table[define.DefineCurveKeyword] = (HeaderRef(CURVE, "lcid", DEFINES),)
    table[define.DefineCurveSmoothKeyword] = (ValueRef(CURVE, "lcid", DEFINES),)
    table[define.DefineCurveFunctionKeyword] = (
        HeaderRef(CURVE, "lcid", DEFINES),
        UnknownRef(CURVE, "function expression",
                   "LCxxx / TCxxx / FUNCxxx references live in the function text"))
    table[define.DefineFunctionKeyword] = (
        # One id space with the curves and tables ("functions, tables and load
        # curves may not share common IDs"), so the kind is CURVE here too.
        HeaderRef(CURVE, "fid", DEFINES),
        UnknownRef(CURVE, "function expression",
                   "LCxxx / TCxxx / FUNCxxx references live in the function text"))
    # Every ``*DEFINE_TABLE*`` id is of kind CURVE: LS-DYNA gives tables, curves
    # and functions one id space, so a renumber has to move them together or a
    # shifted table lands on a curve. The ``_2D`` / ``_3D`` forms name their
    # curves (sub-tables) in a row column rather than a card field, which is what
    # the ColumnRef reaches; the plain form owns its curves, and those are
    # rewritten as the ``*DEFINE_CURVE`` keywords they still are.
    table[define_table.DefineTableKeyword] = (HeaderRef(CURVE, "tbid", DEFINES),)
    table[define_table.DefineTable2DKeyword] = (
        HeaderRef(CURVE, "tbid", DEFINES), ColumnRef(CURVE, "curveid", table="rows"))
    table[define_table.DefineTable3DKeyword] = (
        HeaderRef(CURVE, "tbid", DEFINES), ColumnRef(CURVE, "tableid", table="rows"))
    # COMPACT holds its whole nest in its own rows -- ordinates and abscissa
    # values, no ids -- and MATRIX holds a file name, so each defines an id and
    # references nothing.
    table[define_table.DefineTableCompactKeyword] = (ValueRef(CURVE, "tbid", DEFINES),)
    table[define_table.DefineTableMatrixKeyword] = (ValueRef(CURVE, "tbid", DEFINES),)
    table[define.DefineTransformationKeyword] = (HeaderRef(TRANSFORM, "tranid", DEFINES),)
    # Its own TRANID is the only id here: the IDxOFF fields are the deltas an
    # enclosing transform's offset applies to *other* keywords' ids, never ids
    # themselves, and the unit factors are not ids either.
    table[include.IncludeTransformKeyword] = (ValueRef(TRANSFORM, "tranid"),)
    table[define.DefineCoordinateSystemKeyword] = (ValueRef(COORDINATE, "cid", DEFINES),
                                                    ValueRef(COORDINATE, "cidl"))
    table[define.DefineCoordinateVectorKeyword] = (ValueRef(COORDINATE, "cid", DEFINES),
                                                   ValueRef(NODE, "nid"))
    table[define.DefineCoordinateNodesKeyword] = (
        ValueRef(COORDINATE, "cid", DEFINES),
        *(ValueRef(NODE, f"n{i}") for i in ("1", "2", "3")))
    table[define.DefineVectorKeyword] = (ValueRef(VECTOR, "vid", DEFINES),
                                         ValueRef(COORDINATE, "cid"))
    table[define.DefineSdOrientationKeyword] = (
        ValueRef(SD_ORIENTATION, "vid", DEFINES),
        ValueRef(NODE, "nid1"), ValueRef(NODE, "nid2"))
    table[define.DefineVectorNodesKeyword] = (ValueRef(VECTOR, "vid", DEFINES),
                                              ValueRef(NODE, "nodet"),
                                              ValueRef(NODE, "nodeh"))
    table[define.DefineStagedConstructionPartKeyword] = (
        VariantRef("pid", (("_SET", PART_SET),), default=PART, store="rows"),)
    table[boundary.BoundarySpcKeyword] = (
        VariantRef("nid", (("_SET", NODE_SET),), default=NODE, store="rows"),
        ColumnRef(COORDINATE, "cid", table="rows"))
    # "PID: Part ID of the nodal rigid body" -- the body's own id, in the part
    # id space, and no *PART is written for it; *CONSTRAINED_EXTRA_NODES and
    # *CONSTRAINED_RIGID_BODIES then name it like a rigid part. Declared as a
    # reference, every NRB read as naming a missing part, and a reduction kept
    # one only if some *PART happened to share its id.
    table[constrained.ConstrainedNodalRigidBodyKeyword] = (
        ValueRef(PART, "pid", DEFINES), ValueRef(COORDINATE, "cid"),
        ValueRef(NODE_SET, "nsid"), ValueRef(NODE, "pnode"))
    table[constrained.ConstrainedExtraNodesNodeKeyword] = (ValueRef(PART, "pid"),
                                                           ValueRef(NODE, "nid"))
    table[constrained.ConstrainedExtraNodesSetKeyword] = (ValueRef(PART, "pid"),
                                                          ValueRef(NODE_SET, "nsid"))
    # With _SET, PIDC is a part set ("For the _SET option PIDC is a part-set
    # id"); read as a part, a renumber moved it as the wrong kind.
    table[constrained.ConstrainedRigidBodiesKeyword] = (
        ValueRef(PART, "pidl"),
        VariantRef("pidc", (("_SET", PART_SET),), default=PART))
    table[constrained.ConstrainedJointKeyword] = (
        ValueRef(JOINT, "jid", DEFINES, optional=True),
        *(ValueRef(NODE, f"n{i}") for i in range(1, 7)))
    table[initial.InitialVelocityNodeKeyword] = (
        VariantRef("nid", (("_SET", NODE_SET),), default=NODE, store="rows"),
        ColumnRef(COORDINATE, "icid", table="rows"))
    table[initial.InitialVelocityRigidBodyKeyword] = (
        ColumnRef(PART, "pid", table="rows"),
        ColumnRef(COORDINATE, "icid", table="rows"))
    table[initial.InitialFoamReferenceGeometryKeyword] = (
        ColumnRef(NODE, "nid", table="rows"),)
    # ``*AIRBAG_SIMPLE_AIRBAG_MODEL`` overloads four of its eight card-1 and
    # card-3 columns, each in a different way (Manual Vol. I R16, 3-3/3-13).
    table[airbag.AirbagSimpleAirbagModel] = (
        # ABID exists only under the ``_ID`` option, and is an attribute rather
        # than a card field. Without the option it is None, which AttrRef reads
        # as a blank column -- absent by design, not a gap.
        AttrRef(AIRBAG, "abid", role=DEFINES),
        # "EQ.0: segment, NE.0: part set ID" -- not an enumeration, so every
        # code but 0 is a part set rather than something to report.
        CodedRef("sid", "sidtyp", ((0, SEGMENT_SET),),
                 kind=PART_SET, default=PART_SET),
        # A rigid body part id either way; the sign picks the sensor subroutine
        # (LT.0 built in, GT.0 user supplied), and ``offset`` keeps it.
        SignedRef("rbid", positive=PART, negative=PART),
        # Cards 3 and 4 are only read when the block actually carries them, so
        # their fields are optional: absent is a short deck, not drift.
        ValueRef(CURVE, "lcid", optional=True),
        ValueRef(CURVE, "lou", optional=True),
        # MU and AREA are reals that name a curve when written *negative*
        # ("LT.0.0: |A| is the load curve number ..."), and the quantity itself
        # otherwise.
        NumberRef("mu", NEGATIVE),
        NumberRef("area", NEGATIVE),
    )
    # NIDO (the origin node) exists only under ``_ID`` and is blank for "the
    # first node of the keyword".
    table[airbag.AirbagReferenceGeometryKeyword] = (
        ColumnRef(NODE, "nid", table="rows"),
        ValueRef(NODE, "nido", optional=True))
    # The rows name shells ``*ELEMENT_SHELL`` defines (a reference, not a new
    # element), a PID LS-DYNA ignores (0 = none), and the four reference nodes.
    # NID (the origin node) exists only under ``_ID`` and is blank for "the
    # first node here".
    table[airbag.AirbagShellReferenceGeometryKeyword] = (
        ColumnRef(ELEMENT, "eid", table="rows"),
        ColumnRef(PART, "pid", table="rows"),
        *(ColumnRef(NODE, f"n{i}", table="rows") for i in range(1, 5)),
        ValueRef(NODE, "nid", optional=True))
    table[load.LoadBodyKeyword] = (ValueRef(CURVE, "lcid"), ValueRef(CURVE, "lciddr"),
                                   ValueRef(COORDINATE, "cid"))
    table[load.LoadBodyPartsKeyword] = (ValueRef(PART_SET, "psid"),)
    table[load.LoadNodeKeyword] = (
        VariantRef("nid", (("_SET", NODE_SET),), default=NODE, store="rows"),
        ColumnRef(CURVE, "lcid", table="rows"),
        ColumnRef(COORDINATE, "cid", table="rows"))
    table[load.LoadRigidBodyKeyword] = (
        ColumnRef(PART, "pid", table="rows"),
        ColumnRef(CURVE, "lcid", table="rows"),
        ColumnRef(COORDINATE, "cid", table="rows"))
    table[load.LoadShellKeyword] = (
        VariantRef("eid", (("_SET", SHELL_SET),), default=ELEMENT, store="rows"),
        ColumnRef(CURVE, "lcid", table="rows"))
    # With the _SET option the id is a part set ("PSID"), not a part -- read as
    # a part it was a renumber moving the wrong kind and, on THUMS, two false
    # dangling parts in validate().
    table[damping.DampingPartStiffnessKeyword] = (
        VariantRef("pid", (("_SET", PART_SET),), default=PART),)
    table[damping.DampingGlobalKeyword] = (ValueRef(CURVE, "lcid"),)
    table[damping.DampingPartMassKeyword] = (
        VariantRef("pid", (("_SET", PART_SET),), default=PART),
        ValueRef(CURVE, "lcid"))
    # N1 is a node, or under _SET_NODE / _SET_PART the set; N2 closes the node
    # range and is unused (0) with a set.
    table[load.LoadBodyGeneralizedKeyword] = (
        VariantRef("n1", (("_SET_NODE", NODE_SET), ("_SET_PART", PART_SET)),
                   default=NODE),
        ValueRef(NODE, "n2"), ValueRef(CURVE, "lcid"), ValueRef(CURVE, "drlcid"),
        ValueRef(COORDINATE, "cid"))     # card 2's CID
    # EID, or under _SET the set of that family. A thick-shell set is not a
    # kind this registry numbers, so it is a reported gap rather than a guess.
    table[define.DefineElementDeathKeyword] = (
        VariantRef("eid", (("_THICK_SHELL_SET", None), ("_SOLID_SET", SOLID_SET),
                           ("_SHELL_SET", SHELL_SET), ("_BEAM_SET", BEAM_SET)),
                   default=ELEMENT),
        ValueRef(BOX, "boxid"), ValueRef(COORDINATE, "cid"))
    table[sensor.SensorSwitchKeyword] = (ValueRef(SENSOR_SWITCH, "switid", DEFINES),
                                         ValueRef(SENSOR, "sensid"),
                                         # no kind numbers *DEFINE_FILTER: FILTRID is not followed
                                         )
    # *SENSOR_DEFINE_*: one sensor id space. DTUPD of the UPDATE card is the
    # update interval, or the curve giving it when negative (the field is absent
    # without the option, hence NumberRef).
    update_curve = NumberRef("dtupd", NEGATIVE)
    table[sensor.SensorDefineCalcMathKeyword] = (
        ValueRef(SENSOR, "sensid", DEFINES),
        *(ValueRef(SENSOR, f"sens{i}", signed=True) for i in range(1, 7)),
        update_curve)
    table[sensor.SensorDefineFunctionKeyword] = (
        ValueRef(SENSOR, "sensid", DEFINES), ValueRef(CURVE, "func"),
        # SENS1 < 0 is the number of sensors, not an id.
        SignedRef("sens1", positive=SENSOR),
        *(ValueRef(SENSOR, f"sens{i}", optional=True) for i in range(2, 23)),
        update_curve)
    table[sensor.SensorDefineElementKeyword] = (
        ValueRef(SENSOR, "sensid", DEFINES),
        ComputedRef("elemid", _element_sensor_target, signed=True,
                    why="ETYPE is not a word this registry knows"),
        PrefixedTextIdRef(CURVE, "comp", prefix="F"),
        update_curve)
    table[sensor.SensorDefineNodeKeyword] = (
        ValueRef(SENSOR, "sensid", DEFINES),
        ComputedRef("node1", _node_sensor_node1, signed=True),
        ComputedRef("node2", _node_sensor_node2, kind=NODE_SET,
                    why="NODE2 of a node-set sensor without SETOPT is a node or a "
                        "node set, and the card does not say which"),
        ValueRef(VECTOR, "vid"), ValueRef(COORDINATE, "crd"),
        update_curve)
    table[sensor.SensorDefineMiscKeyword] = (
        ValueRef(SENSOR, "sensid", DEFINES),
        *(ComputedRef(f"i{i}", _misc_target(i), why="MTYPE / I0 is not a word this "
                                                    "registry knows") for i in range(1, 5)),
        update_curve)
    table[sensor.SensorSwitchCalcLogicKeyword] = (
        ValueRef(SENSOR_SWITCH, "switid", DEFINES),
        # positive: AND, negative: OR -- the id is the magnitude
        PatternRef(SENSOR_SWITCH, r"swit\d+", signed=True))
    table[sensor.SensorSwitchShellToVentKeyword] = (
        CodedRef("id", "itype", ((0, PART), (1, PART_SET)), blank=0),
        NumberRef("c23", NEGATIVE),
        *(ValueRef(SHELL_SET, f"ssid{i}", optional=True) for i in range(1, 16)),
        *(NumberRef(f"c23v{i}", NEGATIVE) for i in range(1, 16)))
    table[sensor.SensorControlKeyword] = (
        ValueRef(SENSOR_CONTROL, "cntlid", DEFINES),
        ComputedRef("typeid", _control_target,
                    why="TYPE (or ESTYP) is not a word this registry knows"),
        *(ValueRef(SENSOR_SWITCH, f"swit{i}") for i in range(1, 8)))
    table[termination.TerminationSensorKeyword] = (ValueRef(SENSOR_SWITCH, "swid"),)
    # A negative STIME is |STIME| as a *SENSOR_SWITCH id; positive, a time.
    table[initial.InitialVelocityGenerationStartTimeKeyword] = (
        SignedRef("stime", negative=SENSOR_SWITCH, kind=SENSOR_SWITCH),)
    # TYPEID is an id "defined in the associated KEYWORD" -- which one follows
    # FTYPE (Table 42-3). Only the types whose id this registry moves are
    # listed; the others (CONTACT2D, PRESC-MOT, SPC, CPM, SPOTWELD: a weld element,
    # not the *CONSTRAINED_SPOTWELD id) name nothing here. CRD is the coordinate
    # system VID is attached to; a numeric VID is a *DEFINE_VECTOR.
    table[sensor.SensorDefineForceKeyword] = (
        ValueRef(SENSOR, "sensid", DEFINES),
        CodedRef("typeid", "ftype", CodedRef.FORCE_SENSOR_TARGET, kind=SENSOR,
                 default=CodedRef.IGNORED),
        ValueRef(COORDINATE, "crd"),
        TextIdRef(VECTOR, "vid"),
        ValueRef(PART, "airbpid"),             # a CPM or CPG airbag part; 0: its pressure
        NumberRef("dtupd", NEGATIVE))

    table[database.DatabaseAsciiKeyword] = (ValueRef(CURVE, "lcur"),)
    # ``*DATABASE_HISTORY_*``: the entity ids are the block's whole payload. Which
    # entity depends on the concrete class, so each says so itself.
    # The LOCAL forms additionally name a *DEFINE_COORDINATE_* in field 2 of each
    # record, so they declare a second reference into the same entries list.
    table[database.DatabaseHistoryNode] = (ArrayRef(NODE, "ids"),)
    table[database.DatabaseHistoryNodeId] = (EntriesRef(NODE),)
    table[database.DatabaseHistoryNodeLocal] = (EntriesRef(NODE),
                                                EntriesRef(COORDINATE, index=1))
    table[database.DatabaseHistoryNodeLocalId] = (EntriesRef(NODE),
                                                  EntriesRef(COORDINATE, index=1))
    table[database.DatabaseHistoryNodeSet] = (ArrayRef(NODE_SET, "ids"),)
    table[database.DatabaseHistoryNodeSetLocal] = (EntriesRef(NODE_SET),
                                                   EntriesRef(COORDINATE, index=1))
    table[database.DatabaseHistoryShell] = (ArrayRef(ELEMENT, "ids"),)
    table[database.DatabaseHistoryShellId] = (EntriesRef(ELEMENT),)
    table[database.DatabaseHistoryShellSet] = (ArrayRef(SHELL_SET, "ids"),)
    table[database.DatabaseHistorySolid] = (ArrayRef(ELEMENT, "ids"),)
    table[database.DatabaseHistorySolidId] = (EntriesRef(ELEMENT),)
    table[database.DatabaseHistorySolidSet] = (ArrayRef(SOLID_SET, "ids"),)
    table[database.DatabaseHistoryBeam] = (ArrayRef(ELEMENT, "ids"),)
    table[database.DatabaseHistoryBeamId] = (EntriesRef(ELEMENT),)
    table[database.DatabaseHistoryBeamSet] = (ArrayRef(BEAM_SET, "ids"),)
    table[database.DatabaseHistoryDiscrete] = (ArrayRef(ELEMENT, "ids"),)
    table[database.DatabaseHistoryDiscreteId] = (EntriesRef(ELEMENT),)
    table[database.DatabaseHistoryDiscreteSet] = (ArrayRef(DISCRETE_SET, "ids"),)
    table[constrained.ConstrainedSpotweldKeyword] = (VariantRef("wid", (("_ID", WELD),),
                                                                kind=WELD, role=DEFINES),
                                                     ValueRef(NODE, "n1"),
                                                     ValueRef(NODE, "n2"))
    # The curve columns (stiffness LCID*, damping DLCID*) exist per subtype, so
    # they are optional; a friction moment / force FM* / FF* is a real that names
    # a curve or table when written negative ("-FMAL is the load curve or table
    # ID").
    table[constrained.ConstrainedJointStiffnessKeyword] = (
        ValueRef(JOINT_STIFFNESS, "jsid", DEFINES), ValueRef(PART, "pida"),
        ValueRef(PART, "pidb"), ValueRef(COORDINATE, "cida"),
        ValueRef(COORDINATE, "cidb"), ValueRef(JOINT, "jid"),
        *(ValueRef(CURVE, name, optional=True) for name in (
            "lcidal", "lcidg", "lcidbt", "dlcidal", "dlcidg", "dlcidbt",
            "lcidph", "lcidt", "lcidps", "dlcidph", "dlcidt", "dlcidps",
            "lcidx", "lcidy", "lcidz", "dlcidx", "dlcidy", "dlcidz",
            "lcidr", "dlcidr", "dlcidp")),
        *(NumberRef(name, NEGATIVE) for name in (
            "fmal", "fmbt", "fmph", "fmt", "fmps", "ffx", "ffy", "ffz", "ffr")))
    table[constrained.ConstrainedInterpolationKeyword] = (
        ValueRef(CONSTRAINT, "icid", DEFINES), ValueRef(NODE, "dnid"),
        ValueRef(COORDINATE, "cidd"),
        CodedExtraRowsRef("ityp", ((0, NODE), (1, NODE_SET)),
                          alternate=lambda kw: kw.is_local))
    table[boundary.BoundaryPrescribedMotionKeyword] = (
        VariantRef("typeid", (("_NODE", NODE), ("_SET", NODE_SET),
                              ("_RIGID", PART), ("_RIGID_LOCAL", PART))),
        ValueRef(CURVE, "lcid"), ValueRef(VECTOR, "vid"))
    table[boundary.BoundaryPrescribedFinalGeometryKeyword] = (
        ValueRef(CONSTRAINT, "bpfgid", DEFINES), ValueRef(CURVE, "lcidf"),
        ColumnRef(NODE, "nid", table="nodes"),
        ColumnRef(CURVE, "lcid", table="nodes"))
    table[initial.InitialVelocityKeyword] = (
        ValueRef(NODE_SET, "nsid"), ValueRef(NODE_SET, "nsidex"),
        ValueRef(BOX, "boxid"), ValueRef(PART, "irigid"),
        ValueRef(COORDINATE, "icid"))
    table[initial.InitialVelocityGenerationKeyword] = (
        CodedRef("id", "styp", CodedRef.VELOCITY_TARGET),
        ValueRef(COORDINATE, "icid"), ValueRef(PART, "irigid"))
    table[node.NodeThicknessKeyword] = (
        VariantRef("id1", (("_SET", NODE_SET),), default=NODE, store="table"),
        VariantRef("id2", (("_SET", NODE_SET),), default=NODE, store="table"))
    # A friction pair names two parts, or two part sets, or one of each --
    # PTYPEi / PTYPEj decide per card, so the kind is resolved per row.
    table[define.DefineFrictionKeyword] = (HeaderRef(FRICTION, "id", DEFINES),
                                           CodedPairsRef("pidi", "ptypei"),
                                           CodedPairsRef("pidj", "ptypej"))
    table[define.DefineFrictionOrientationKeyword] = (ValueRef(PART, "pid"),
                                                      ValueRef(CURVE, "lcid"),
                                                      ValueRef(CURVE, "lcidp"))
    # FSID names a friction *scaling* definition, which LS-DYNA uses for output
    # messages only; it is carried as FRICTION so a renumber moves it with the
    # friction definitions rather than leaving it behind. CID names a
    # ``*CONTACT_..._ID`` interface (0 = every contact).
    table[define.DefineFrictionScalingKeyword] = (ValueRef(FRICTION, "fsid", DEFINES),
                                                  ValueRef(CONTACT, "cid"),
                                                  ValueRef(PART_SET, "psid"))
    # Switching a part to rigid names it the way a friction pair does -- PTYPE
    # says part or part set -- so the same coded reading applies, per card here
    # and per row in the automatic form's two switch lists. ENTNO is the one id
    # on these keywords that cannot follow a remap at all: for a rigid wall it is
    # a *position* in the deck rather than an id, and for a contact it is an id
    # of a kind nothing here moves, so it is reported when it holds anything.
    table[deformable.DeformableToRigidKeyword] = (
        CodedRef("pid", "ptype", CodedRef.PART_TYPE, blank=""),
        ValueRef(PART, "lrb"))
    table[deformable.DeformableToRigidAutomaticKeyword] = (
        ValueRef(SWITCH_SET, "swset", DEFINES),
        ValueRef(SWITCH_SET, "relsw"),
        CodedPairsRef("pid", "ptype", name="to_rigid"),
        PairsRef(PART, "lrb", name="to_rigid"),
        CodedPairsRef("pid", "ptype", name="to_deformable"),
        UnknownRef(RIGIDWALL, "entno",
                   "a rigid wall's ordinal position in the deck, or a contact id "
                   "-- neither is an id this registry moves",
                   probe=lambda kw: [kw.values.get("entno")]))
    table[deformable.DeformableToRigidInertiaKeyword] = (ValueRef(PART, "pid"),)
    # The state a dynain carries. Each keyword names the element it belongs to,
    # or -- under _SET -- the element set, which is the same VariantRef reading
    # a *BOUNDARY_SPC's NID gets. Nothing else on these cards is an id: a
    # history variable is a number whose meaning belongs to the material.
    table[initial_state.InitialStrainBeamKeyword] = (ValueRef(ELEMENT, "eid"),)
    table[initial_state.InitialStressBeamKeyword] = (ValueRef(ELEMENT, "eid"),)
    table[initial_state.InitialStrainSolidKeyword] = (
        VariantRef("eid", (("_SET", SOLID_SET),), default=ELEMENT),)
    table[initial_state.InitialStressSolidKeyword] = (
        VariantRef("eid", (("_SET", SOLID_SET),), default=ELEMENT),)
    table[initial_state.InitialStrainShellKeyword] = (
        VariantRef("eid", (("_SET", SHELL_SET),), default=ELEMENT),)
    table[initial_state.InitialStressShellKeyword] = (
        VariantRef("eid", (("_SET", SHELL_SET),), default=ELEMENT),)
    # The odd one out: it initialises nothing itself, it asks for a preload to be
    # built during the run, so it is all references. ISTIFF is a curve id too --
    # written negative to ask for the preload to be adjusted, which is a sign an
    # offset keeps.
    table[initial_state.InitialStressSectionKeyword] = (
        ValueRef(PRELOAD, "issid", DEFINES), ValueRef(CROSS_SECTION, "csid"),
        ValueRef(CURVE, "lcid"), ValueRef(PART_SET, "psid"),
        ValueRef(VECTOR, "vid"), ValueRef(CURVE, "istiff"))
    # A user integration rule names itself, and each of its points may name a
    # part of its own -- which is how a layered shell gives a layer a material
    # without giving it elements.
    for cls in (integration.IntegrationShellKeyword, integration.IntegrationBeamKeyword):
        table[cls] = (ValueRef(INTEGRATION, "irid", DEFINES),
                      PairsRef(PART, "pid", name="cards"))
    table[part.PartMoveKeyword] = (
        CodedRef("pid", "ifset", ((0, PART), (1, PART_SET))),
        SignedRef("cid", positive=COORDINATE, negative=VECTOR))
    table[part.PartMoveN2nKeyword] = (
        CodedRef("pid", "ifset", ((0, PART), (1, PART_SET))),
        ValueRef(NODE, "n1"), ValueRef(NODE, "n2"))
    table[part.PartSensorKeyword] = (ValueRef(PART, "pid"), ValueRef(SEATBELT, "sida"))
    # A perturbation names what it perturbs, and the three options differ in
    # nothing else: a part's material, a node set's coordinates, a shell set's
    # thickness. Which is why they are three classes -- one field named three
    # ways is one field a renumber cannot follow.
    table[perturbation.PerturbationMatKeyword] = (ValueRef(PART, "pid"),
                                                  ValueRef(COORDINATE, "cid"))
    table[perturbation.PerturbationNodeKeyword] = (ValueRef(NODE_SET, "nsid"),
                                                   ValueRef(COORDINATE, "cid"))
    table[perturbation.PerturbationShellThicknessKeyword] = (
        ValueRef(SHELL_SET, "eid"), ValueRef(COORDINATE, "cid"))
    # _ORTHO's NODE1 / NODE2 give the friction direction, _FORCES' SSID the
    # segment set the force is output over and N1-N4 the visualisation nodes;
    # typed ``number`` and on cards the wall need not carry.
    table[rigidwall.RigidwallPlanarKeyword] = (VariantRef("rwid", (("_ID", RIGIDWALL),),
                                                          kind=RIGIDWALL, role=DEFINES),
                                               ValueRef(NODE_SET, "nsid"),
                                               ValueRef(NODE_SET, "nsidex"),
                                               ValueRef(BOX, "boxid"),
                                               NumberRef("ssid", kind=SEGMENT_SET),
                                               *(NumberRef(name, kind=NODE) for name in (
                                                   "node1", "node2", "n1", "n2", "n3", "n4")))
    # PIDOSU (a part set) and LCTM (a curve) sit in ``number`` columns of the
    # verbatim control cards, read through their live ``values`` view.
    table[control.ControlAccuracy] = (NumberRef("pidosu", kind=PART_SET),)
    # IMSCL < 0: |IMSCL| is the part set that is mass scaled selectively.
    table[control.ControlTimestep] = (NumberRef("lctm"), NumberRef("dt2mslc"),
                                      NumberRef("imscl", NEGATIVE, kind=PART_SET))
    # -- other group: ALE / refinement / sets of parts (control.py) -----------
    # What a code column says the id names; a code the manual does not list is
    # reported as a gap rather than guessed at.
    def _by_code(field_name, codes):
        def choose(kw):
            code = kw.values.get(field_name)
            code = 0 if code is None else code
            if isinstance(code, float) and code == int(code):
                code = int(code)
            return codes.get(code, UNDECIDED)
        return choose

    table[control.Control2dRemeshingRegion] = (       # PAR1 by LTYP
        CardRowsRef(BOX, ("par1",), where=("ltyp", (1, 4))),
        CardRowsRef(PART_SET, ("par1",), where=("ltyp", (2, 6, 9))),
        CardRowsRef(NODE_SET, ("par1",), where=("ltyp", (5,))),
        CardRowsRef(SHELL_SET, ("par1",), where=("ltyp", (7,))),
        CardRowsRef(SEGMENT_SET, ("par1",), where=("ltyp", (8,))),
        CardRowsRef(CURVE, ("par1",), where=("ltyp", (10,))))
    # IREFLG < 0: |IREFLG| is the curve of the minimum element size (card 2a only).
    table[control.ControlAdaptive] = (
        NumberRef("lcadp"),
        NumberRef("lclvl", when=control._adaptive_shell_layout),
        NumberRef("ireflg", NEGATIVE, when=control._adaptive_shell_layout))
    table[control.ControlAdaptiveCurve] = (
        ComputedRef("idset", _by_code("itype", {1: SHELL_SET, 2: PART_SET}),
                    why="IDSET names a shell set or a part set by ITYPE"),)
    # NBKT and MMGPREF < 0: |value| is a curve (or function).
    table[control.ControlAle] = (NumberRef("nsidebc", kind=NODE_SET),
                                 NumberRef("nbkt", NEGATIVE), NumberRef("mmgpref", NEGATIVE))
    # ISYM < 0: |ISYM| is the node set on the symmetry boundary.
    table[control.ControlContact] = (NumberRef("isym", NEGATIVE, kind=NODE_SET),)
    table[control.ControlDynamicRelaxation] = (
        NumberRef("drpset", kind=PART_SET),
        CardRowsRef(PART_SET, ("psid",)), CardRowsRef(VECTOR, ("vecid",)))
    # |PSTUPD| is a part set (negative selects the other thickness update);
    # DRCPRM < 0: |DRCPRM| is a *DEFINE_FUNCTION id.
    table[control.ControlShell] = (
        NumberRef("pstupd", kind=PART_SET), NumberRef("sidt4tu", kind=PART_SET),
        NumberRef("psnfail", kind=PART_SET), NumberRef("drcpsid", kind=PART_SET),
        NumberRef("lispsid", kind=PART_SET), NumberRef("drcprm", NEGATIVE))
    table[control.ControlSolid] = (NumberRef("psfail", kind=PART_SET),)
    # PSID of a card: a part, or a part set when negative.
    table[control.ControlCheckShell] = (
        CardRowsRef(PART, ("psid",)), CardRowsRef(PART_SET, ("psid",), sign="-"))
    table[control.ControlCoarsen] = (NumberRef("psid", kind=PART_SET),
                                     *(NumberRef(f"n{i}", kind=NODE) for i in range(1, 9)))
    # PSMAEF < 0: MAEF applies to the parts *not* in set |PSMAEF|; RATESET: the parts
    # IRATE of *CONTROL_IMPLICIT_DYNAMICS applies to.
    table[control.ControlMat] = (NumberRef("psmaef", kind=PART_SET),
                                 NumberRef("rateset", kind=PART_SET))
    table[control.ControlDiscreteElement] = (NumberRef("lnorm"), NumberRef("lshear"))
    table[control.ControlExplosiveShadow] = (       # a shell set or a solid set
        ComputedRef("setid", lambda kw: UNDECIDED if "_SET" in kw.name.upper() else None,
                    why="SETID is a *SET_SHELL (2D) or a *SET_SOLID (3D) the deck does not say"),)
    table[control.ControlLsda] = (CardRowsRef(PART, tuple(f"p{i}" for i in range(1, 9))),)
    table[control.ControlRefineAle] = (
        ComputedRef("id", _by_code("type", {0: PART_SET, 1: PART, 2: PART_SET, 3: PART,
                                            4: SHELL_SET, 5: SOLID_SET}), signed=True),
        NumberRef("ibox", kind=BOX))
    table[control.ControlRefineAle2d] = (
        ComputedRef("id", _by_code("type", {0: PART_SET, 1: PART, 2: PART_SET, 3: PART,
                                            4: BEAM_SET, 5: SHELL_SET}), signed=True),
        NumberRef("ibox", kind=BOX))
    table[control.ControlRefineShell] = (
        ComputedRef("id", _by_code("type", {0: PART_SET, 1: PART, 2: SHELL_SET}),
                    signed=True),
        NumberRef("ibox", kind=BOX))
    table[control.ControlRefineSolid] = (
        ComputedRef("id", _by_code("type", {0: PART_SET, 1: PART, 2: SOLID_SET}),
                    signed=True),
        NumberRef("ibox", kind=BOX))
    table[control.ControlRemeshing] = (NumberRef("rmin", NEGATIVE),
                                       NumberRef("cid", kind=COORDINATE))
    table[control.ControlSegmentsInAleCoupling] = (NumberRef("segset", kind=SEGMENT_SET),)
    table[control.ControlSph] = (NumberRef("boxid", kind=BOX),)
    table[control.ControlSpotweldBeam] = (NumberRef("lct"), NumberRef("lcs"),
                                          NumberRef("t_ort"), NumberRef("t_ors"),
                                          NumberRef("bmsid", kind=BEAM_SET))
    table[control.ControlSteadyStateRolling] = (NumberRef("lcdmu"), NumberRef("lcdmur"))
    table[control.ControlSubcycleMassScaledPart] = (CardRowsRef(PART, ("pid",)),)
    table[control.ControlSubcycleMassScaledPartSet] = (CardRowsRef(PART_SET, ("psid",)),)
    # -- mpp group: the decomposition lists (control_mpp) --------------------
    # Part ids positive / part set ids negative in PARTS_DISTRIBUTE; ARRANGE_PARTS
    # says by TYPE (0, 10, 20: part; 1, 11, 21: part set). Interface ids of the
    # contact lists are CONTACT ids (when a deck gives none, the number counts
    # the interfaces in input order -- that reading is not an id and is left).
    ids8 = tuple(f"id{i}" for i in range(1, 9))
    table[control_mpp.ControlMppDecompositionAdjustPartCost] = (
        CardRowsRef(PART, ("pid",)),)
    table[control_mpp.ControlMppDecompositionArrangeParts] = (
        CardRowsRef(PART, ("id",), where=("type", (0, 10, 20))),
        CardRowsRef(PART_SET, ("id",), where=("type", (1, 11, 21))))
    table[control_mpp.ControlMppDecompositionContactDistribute] = (
        CardRowsRef(CONTACT, ids8[:5]),)
    table[control_mpp.ControlMppDecompositionContactIsolate] = (
        CardRowsRef(CONTACT, ids8[:5]),)
    table[control_mpp.ControlMppDecompositionPartsDistribute] = (
        CardRowsRef(PART, ids8), CardRowsRef(PART_SET, ids8, sign="-"))
    table[control_mpp.ControlMppDecompositionPartsetDistribute] = (
        CardRowsRef(PART_SET, ids8),)
    table[control_mpp.ControlMppDecompositionScaleContactCost] = (
        *(NumberRef(f"id{i}", kind=CONTACT) for i in range(1, 8)),
        CardRowsRef(CONTACT, tuple(f"id{i}" for i in range(8, 16))))
    # -- forming group (control_forming) -------------------------------------
    # Lists keep one set of cards per part / tool / net (``kw.rows``).
    forming = control_forming
    table[forming.ControlFormingAutoNet] = (
        CardRowsRef(VECTOR, ("idv",)), CardRowsRef(PART, ("idp",)))
    table[forming.ControlFormingAutopositionParameter] = (
        CardRowsRef(PART, ("pid", "mpid"), variants=(("_SET", PART_SET),)),
        CardRowsRef(COORDINATE, ("cid",)), CardRowsRef(VECTOR, ("cid",), sign="-"))
    table[forming.ControlFormingBestfit] = (NumberRef("ifset", kind=NODE_SET),
                                            ValueRef(NODE_SET, "nsets"),
                                            ValueRef(NODE_SET, "nsett"))
    table[forming.ControlFormingHomeGap] = (ValueRef(PART_SET, "psidu"),
                                            ValueRef(PART_SET, "psidl"))
    table[forming.ControlFormingInitialThickness] = (ValueRef(PART, "pid"),
                                                     ValueRef(CURVE, "lcid"))
    table[forming.ControlFormingMaxid] = (ValueRef(PART, "pid"),)
    table[forming.ControlFormingOnestep] = (ValueRef(CURVE, "lcsdg"),)
    # PADID: the shell set of the binder region; IDRAW > 0: the vector of the draw direction.
    table[forming.ControlFormingOnestepAutoConstraint] = (
        *(ValueRef(NODE, name) for name in ("node1", "node2", "node3")),
        ValueRef(SHELL_SET, "padid"), NumberRef("idraw", POSITIVE, kind=VECTOR))
    table[forming.ControlFormingOnestepDrawbead] = (ValueRef(NODE_SET, "ndset"),
                                                    ValueRef(CURVE, "lcid"))
    table[forming.ControlFormingOnestepFriction] = (ValueRef(NODE_SET, "ndset"),)
    table[forming.ControlFormingOnestepOrtho] = (
        ValueRef(PART, "pid"), ValueRef(NODE, "node1"), ValueRef(NODE, "node2"))
    table[forming.ControlFormingOutput] = (
        CardRowsRef(CURVE, ("cid",)), CardRowsRef(CURVE, ("y1_lcid", "y2_cidt"), sign="-"))
    table[forming.ControlFormingPosition] = (
        CardRowsRef(PART, ("pid",)), CardRowsRef(PART, ("target",)))
    table[forming.ControlFormingPreBending] = (ValueRef(PART_SET, "pset"),
                                               ValueRef(COORDINATE, "cid"))
    table[forming.ControlFormingProjection] = (ValueRef(PART, "pidb"),
                                               ValueRef(PART, "pidt"))
    table[forming.ControlFormingRemoveAdaptiveConstraints] = (ValueRef(PART, "pid"),)
    table[forming.ControlFormingScrapFall] = (
        CardRowsRef(PART, ("pid", "idrgd", "newid")), CardRowsRef(VECTOR, ("vectid",)),
        CardRowsRef(NODE_SET, ("ndset", "ndbead")), CardRowsRef(CURVE, ("lcid",), sign="both"),
        CardRowsRef(PART_SET, ("ipset",)))
    table[forming.ControlFormingShellToTshell] = (
        ValueRef(PART, "pid"),
        NumberRef("idsegb", kind=SEGMENT_SET, role=DEFINES),
        NumberRef("idsegt", kind=SEGMENT_SET, role=DEFINES))
    table[forming.ControlFormingStoning] = (
        ValueRef(NODE, "node1"), ValueRef(NODE, "node2"),
        CodedRef("sid", "itype", ((0, NODE_SET), (1, NODE_SET), (2, SHELL_SET))))
    table[forming.ControlFormingTemplate] = (
        *(CodedRef(name, "type", ((0, PART), (1, PART_SET)))
          for name in ("blkid", "dieid", "pnch", "bndu", "bndl")),
        ValueRef(CURVE, "lcss"), ValueRef(VECTOR, "vid"))
    table[forming.ControlFormingTipping] = (
        CardRowsRef(PART, ("pid_sid",), where=("itype", (0, 1))),
        CardRowsRef(PART_SET, ("pid_sid",), where=("itype", (2,))))
    table[forming.ControlFormingTravel] = (
        CardRowsRef(PART, ("pid", "target", "follow")), CardRowsRef(VECTOR, ("vid",)))
    table[forming.ControlFormingTrimming] = (ValueRef(PART_SET, "psid"),)
    table[forming.ControlFormingUnflanging] = tuple(
        ValueRef(NODE, name) for name in ("nb1", "nb2", "nb3", "ndouter"))
    table[forming.ControlFormingUser] = (
        CodedRef("blank", "type", ((0, PART), (1, PART_SET))), ValueRef(CURVE, "lcss"))
    table[group.GroupKeyword] = (RangeRef(PART, "part_ranges"),
                                 RangeRef(PART, "removed_ranges"))

    # -- the PRIMER dummy tree ----------------------------------------------
    # A "tree" file (Primer23UsersManual 20.2) sits after *END and describes how
    # a dummy's assemblies hang together. Most of its labels are PRIMER's own
    # numbering -- the dummy's <Label>, an <assembly id> -- and are deliberately
    # *not* declared: they name nothing in the deck, so an *INCLUDE_TRANSFORM's
    # IDxOFF moving them would break the tree's internal references against a
    # model that never had those ids. What is declared is where the tree points
    # into the deck: coordinate systems and nodes.
    #
    # Reached with AttrRef rather than ValueRef: these cards are free-format and
    # hand-tokenised, so each field is an attribute and there is no ``values``.
    table[primer.AxesKeyword] = (AttrRef(COORDINATE, "csys"),)
    table[primer.DynaPositionKeyword] = (AttrRef(NODE, "node1"),
                                         AttrRef(NODE, "node2"))
    # Both point cards carry the optional local system a restraint is given in;
    # the base entry covers *POINT_LOCATION, whose other fields are coordinates.
    # Not ids, though they read like them: <restrained DoFs> is a permutation of
    # 123456, and <h_pt> is the flag "this point is the dummy's H-point".
    table[primer._PointKeyword] = (AttrRef(COORDINATE, "csys"),)
    table[primer.PointNodeKeyword] = (AttrRef(COORDINATE, "csys"),
                                      AttrRef(NODE, "node_id"))

    # ``*ASSEMBLY`` is the one tree block that reaches into the deck in bulk:
    # the parts and sets it positions, the systems and nodes it turns about, and
    # the contacts it suppresses while it moves (Primer23UsersManual 20.2).
    # Its own <label> and its children's stay put with the rest of PRIMER's
    # numbering; JSTF names a *CONSTRAINED_JOINT_STIFFNESS (JOINT_STIFFNESS).
    # <locked>, <dyna_pos>, the dof codes, the soft-stop angles, a contact's
    # thickness factor and its active flag are not ids.
    table[primer.AssemblyKeyword] = (
        ArrayRef(PART_SET, "set_parts"),
        ArrayRef(PART, "parts"),
        ArrayRef(NODE_SET, "set_nodes"),
        DynaPosNodesRef(),             # nodes, or a node set when dyna_pos & 8
        AttrRef(COORDINATE, "csys"),
        RecordRef(PART_SET, "contacts", "part_set"),
        RecordRef(BOX, "contacts", "box"),
        RecordRef(JOINT_STIFFNESS, "children", "jstf"),
        RecordRef(NODE, "children", "node_a"),
        RecordRef(NODE, "children", "node_b"),
    )

    # -- declared to hold none ----------------------------------------------
    # ``*CONTROL_*`` is solver settings throughout: no entity ids at all.
    table[_ControlKeyword] = ()
    table[control.ControlMppDecompositionTransformation] = ()
    table[control.ControlRequireRevision] = ()       # release / revisions
    # -- *CONTROL_* implicit / thermal group (keywords/control_implicit.py) --
    from ..keywords import control_implicit as ci

    def _sectoral(kw):                        # card 3e: EIGMTH = 111
        return _integral(kw.values.get("eigmth")) == 111

    def _rows_typed(name, flag):              # a field that is a curve id when FLAG is 1
        return CardRowsRef(CURVE, (name,), sign="both", where=(flag, (1,)))

    table[ci._ImplicitKeyword] = ()           # the rest: settings, no ids
    table[ci.ControlExplicitThermalAleCoupling] = (CardRowsRef(PART_SET, ("partset",)),)
    table[ci.ControlExplicitThermalBoundary] = (CardRowsRef(SEGMENT_SET, ("segset",)),
                                                CardRowsRef(CURVE, ("lcid",)))
    table[ci.ControlExplicitThermalContact] = (CardRowsRef(PART_SET, ("partset",)),)
    table[ci.ControlExplicitThermalInitial] = (     # ID: a set (> 0) or an element (< 0)
        CardRowsRef(SOLID_SET, ("id",), where=("idtyp", (1,))),
        CardRowsRef(SHELL_SET, ("id",), where=("idtyp", (2,))),
        CardRowsRef(BEAM_SET, ("id",), where=("idtyp", (3,))),
        CardRowsRef(ELEMENT, ("id",), sign="-"))
    table[ci.ControlExplicitThermalOutput] = (
        _rows_typed("dtout", "dtoutyp"),
        CardRowsRef(SOLID_SET, ("setid",), where=("setyp", (1,))),
        CardRowsRef(SHELL_SET, ("setid",), where=("setyp", (2,))),
        CardRowsRef(BEAM_SET, ("setid",), where=("setyp", (3,))))
    table[ci.ControlExplicitThermalProperties] = (
        CardRowsRef(PART_SET, ("partset",)), _rows_typed("cp", "cptyp"),
        CardRowsRef(VECTOR, ("vecid1", "vecid2")),
        *(_rows_typed(f"k{ij}", f"k{ij}typ") for ij in
          ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")))
    table[ci.ControlExplicitThermalSolver] = (CardRowsRef(PART_SET, ("partset",)),)
    table[ci.ControlImplicitAuto] = (NumberRef("iauto", NEGATIVE), NumberRef("dtmax", NEGATIVE),
                                     NumberRef("dtexp", NEGATIVE))
    table[ci.ControlImplicitBuckle] = (NumberRef("nmode", NEGATIVE),)
    table[ci.ControlImplicitDynamics] = (NumberRef("imass", NEGATIVE),)
    # IPARM1 / IPARM2 / IPARM3 / IPARM6 of card 3e (EIGMTH = 111) are the node sets
    # of the sector and the axis vector; IPARM3 of the other method cards is the
    # node set that reduces the eigenvector output.
    table[ci.ControlImplicitEigenvalue] = (
        NumberRef("neig", NEGATIVE),
        NumberRef("iparm3", POSITIVE, kind=NODE_SET),
        *(NumberRef(name, POSITIVE, kind=NODE_SET, when=_sectoral)
          for name in ("iparm1", "iparm2")),
        NumberRef("iparm6", POSITIVE, kind=VECTOR, when=_sectoral))
    table[ci.ControlImplicitGeneral] = (NumberRef("imflag", NEGATIVE),
                                        NumberRef("igs", NEGATIVE, kind=PART_SET))
    table[ci.ControlImplicitModalDynamic] = (ValueRef(NODE_SET, "nsid"),)
    table[ci.ControlImplicitModes] = (ValueRef(NODE_SET, "nsidc"), ValueRef(NODE_SET, "nsida"))
    table[ci.ControlImplicitRotationalDynamics] = (
        CodedRef("sid", "stype", ((0, PART), (1, PART_SET))),
        NumberRef("omega", NEGATIVE), ValueRef(VECTOR, "vid"), NumberRef("omegadr", NEGATIVE))
    table[ci.ControlImplicitSolution] = (
        *(NumberRef(name, NEGATIVE) for name in ("ilimit", "dctol", "ectol", "rctol", "istif")),
        ValueRef(NODE, "arcctl", optional=True))
    table[ci.ControlImplicitSsdDirect] = (NumberRef("fspace", NEGATIVE),)
    table[ci.ControlImplicitStabilization] = (NumberRef("scale", NEGATIVE),)
    table[ci.ControlImplicitStaticCondensation] = (ValueRef(NODE_SET, "sc_nsid"),
                                                   ValueRef(PART_SET, "sc_psid"))
    table[ci.ControlThermalForming] = (
        *(ValueRef(CURVE, name, optional=True)
          for name in ("lcfst", "lcfdt", "a", "b", "c", "d")),
        NumberRef("lmin", NEGATIVE), NumberRef("lch"))
    table[ci.ControlThermalSolver] = (NumberRef("eqheat", NEGATIVE), NumberRef("tsf", NEGATIVE))
    table[ci.ControlThermalTimestep] = (
        NumberRef("tmin", NEGATIVE), NumberRef("tmax", NEGATIVE), NumberRef("dtemp", NEGATIVE),
        ValueRef(CURVE, "lcts"))
    table[database.DatabaseFormatKeyword] = ()
    table[database._DatabaseCard1Keyword] = ()      # d3plot / extent option cards
    # Markers and verbatim blocks (``*KEYWORD``, ``*END``, ``$`` comments,
    # ``*INCLUDE_PATH``) carry text, never an entity id.
    table[RawBlockKeyword] = ()
    # A *HASH / *VENDOR_BEGIN carries a title or a vendor and a membership
    # list; the keywords it frames are the deck's own and are walked in their
    # own right.
    table[FramingKeyword] = ()
    table[include.IncludeKeyword] = ()
    # A ``*PARAMETER`` defines a name, not an entity.
    table[parameter._ParameterBase] = ()
    # The rest of the PRIMER tree. ``*UNITS`` holds three unit *names*
    # ("kg", "mm", "s"); ``*DUMMY_END`` no data at all; ``*DUMMY_START`` the
    # dummy's own label and the flag saying whether cross-section planes travel
    # with an assembly. ``*H_POINT`` is a coordinate plus optional angles and
    # cosines, and its one label -- the root assembly -- is PRIMER's, not the
    # deck's. ``*POSITION`` stores where each assembly stands: a centroid and
    # direction cosines, named by assembly label, which its own docstring has
    # said from the start references nothing that gets renumbered.
    table[primer.UnitsKeyword] = ()
    table[primer.DummyStartKeyword] = ()
    table[primer.DummyEndKeyword] = ()
    table[primer.HPointKeyword] = ()
    table[primer.PositionKeyword] = ()

    # The element-family specialisations that carry ids beyond eid/pid/NODE_FIELDS.
    table[element.ElementMassNodeSetKeyword] = (ColumnRef(ELEMENT, "eid", DEFINES),
                                                ColumnRef(PART, "pid"),
                                                ColumnRef(NODE_SET, "nsid"))
    table[element.ElementMassPartKeyword] = (ValueRef(ELEMENT, "id", DEFINES),
                                             ValueRef(CURVE, "lcid"))
    # A beam's option cards each add a column of their own. The one id not
    # declared here is the THICKNESS card's PARM3: it is a local coordinate id
    # for a type 6 (discrete) beam and a *thickness* for every other type, and
    # which it is lives on the part's *SECTION_BEAM -- so a remap that moved it
    # would corrupt a length on every other beam in the block.
    table[element.ElementBeamKeyword] = (
        ColumnRef(ELEMENT, "eid", DEFINES), ColumnRef(PART, "pid"), ConnectivityRef(),
        ColumnRef(PART, "pid1", table="weld_parts"),
        ColumnRef(PART, "pid2", table="weld_parts"),
        ColumnRef(COORDINATE, "cid", table="scalar"),
        ColumnRef(COORDINATE, "cid1", table="scalr"),
        ColumnRef(COORDINATE, "cid2", table="scalr"),
        ColumnRef(NODE, "sn1", table="warpage"),
        ColumnRef(NODE, "sn2", table="warpage"),
        ColumnRef(NODE, "mn", table="elbow"))
    # _LCO: the curves that ramp the offset in (absent without the option).
    table[element.ElementDiscreteKeyword] = (
        *table[element._ElementKeyword],
        ColumnRef(SD_ORIENTATION, "vid"),
        ColumnRef(CURVE, "lcid", table="lco"), ColumnRef(CURVE, "lciddr", table="lco"))
    table[element.ElementBeamPulleyKeyword] = (ValueRef(PULLEY, "puid", DEFINES),
                                               ValueRef(ELEMENT, "bid1"),
                                               ValueRef(ELEMENT, "bid2"),
                                               ValueRef(NODE, "pnid"))
    table[element.ElementInertiaKeyword] = (ValueRef(ELEMENT, "eid", DEFINES),
                                            ValueRef(NODE, "nid"),
                                            ValueRef(COORDINATE, "csid"))
    # The seat-belt family. The belt element carries the id of the retractor
    # feeding it; the five devices name each other, their nodes and their curves.
    table[element.ElementSeatbeltKeyword] = (
        ColumnRef(ELEMENT, "eid", DEFINES), ColumnRef(PART, "pid"), ConnectivityRef(),
        ColumnRef(SEATBELT, "sbrid"))
    table[element.ElementSeatbeltAccelerometer] = (
        ColumnRef(SEATBELT, "sbacid", DEFINES), ConnectivityRef())
    table[element.ElementSeatbeltRetractorKeyword] = (
        ValueRef(SEATBELT, "sbrid", DEFINES), ValueRef(NODE, "sbrnid"),
        ValueRef(ELEMENT, "sbid"),
        *(ValueRef(SEATBELT, f"sid{i}") for i in range(1, 5)),
        ValueRef(SEATBELT, "dsid"),
        ValueRef(CURVE, "llcid"), ValueRef(CURVE, "ulcid"), ValueRef(CURVE, "lcfl"))
    table[element.ElementSeatbeltPretensionerKeyword] = (
        ValueRef(SEATBELT, "sbprid", DEFINES),
        *(ValueRef(SEATBELT, f"sbsid{i}") for i in range(1, 5)),
        ValueRef(SEATBELT, "sbrid"), ValueRef(CURVE, "ptlcid"))
    table[element.ElementSeatbeltSlipringKeyword] = (
        ValueRef(SEATBELT, "sbsrid", DEFINES),
        ValueRef(ELEMENT, "sbid1"), ValueRef(ELEMENT, "sbid2"),
        ValueRef(NODE, "sbrnid"), ValueRef(NODE, "onid"),
        # ... and card 2's, which a plain slip ring does not write at all.
        ValueRef(CURVE, "funcid", optional=True),
        ValueRef(CURVE, "lcnffd", optional=True),
        ValueRef(CURVE, "lcnffs", optional=True))
    # A sensor's second card is chosen by SBSTYP, so which ids it holds is a
    # property of the instance: CodedRef resolves each of them against the type
    # and, for a type whose card does not carry that field, finds nothing to
    # declare rather than reporting an absence as a gap.
    table[element.ElementSeatbeltSensorKeyword] = (
        ValueRef(SEATBELT, "sbsid", DEFINES),
        CodedRef("nid", "sbstyp", ((1, NODE),), kind=NODE),
        CodedRef("nid1", "sbstyp", ((4, NODE),), kind=NODE),
        CodedRef("nid2", "sbstyp", ((4, NODE),), kind=NODE),
        CodedRef("sbrid", "sbstyp", ((2, SEATBELT), (5, SEATBELT)), kind=SEATBELT))
    return table


def _general_kind(cls, set_kw) -> str:
    """The set kind of a ``*SET_*_GENERAL`` class."""
    return {set_kw.SetNodeGeneralKeyword: NODE_SET,
            set_kw.SetPartGeneralKeyword: PART_SET,
            set_kw.SetShellGeneralKeyword: SHELL_SET,
            set_kw.SetSolidGeneralKeyword: SOLID_SET}[cls]


def registry() -> dict[type, tuple[IdRef, ...]]:
    """The keyword-class -> id-reference table (built on first call)."""
    global _REGISTRY
    if _REGISTRY is None:
        _RESOLVED.clear()
        _REGISTRY = _build_registry()
    return _REGISTRY


def refs_for(kw) -> tuple[IdRef, ...] | None:
    """The id references of ``kw``, or ``None`` when its class is undeclared.

    Resolved through the MRO, so a specific class wins over the family default
    (``ElementMassPartKeyword`` over ``_ElementKeyword``). References that depend
    on the *instance* -- a :class:`ConnectivityRef` (which columns hold
    connectivity varies by element type), a :class:`CodedRef`, a
    :class:`VariantRef` -- are expanded here.

    The MRO walk and that expansion are per class, not per keyword, so both are
    cached: a class with no instance-dependent reference (the great majority)
    returns the stored tuple untouched.
    """
    cls = type(kw)
    entry = _RESOLVED.get(cls)
    if entry is None:
        entry = _RESOLVED[cls] = _resolve(cls)
    refs, dynamic = entry
    if refs is None or not dynamic:
        return refs
    out: list[IdRef] = []
    for ref in refs:
        expand = getattr(ref, "expand", None)
        out.extend(expand(kw)) if expand else out.append(ref)
    return tuple(out)


def _resolve(cls) -> tuple[tuple[IdRef, ...] | None, bool]:
    """``(declared references, any needs the instance)`` for a keyword class."""
    table = registry()
    for base in cls.__mro__:
        refs = table.get(base)
        if refs is not None:
            return refs, any(hasattr(ref, "expand") for ref in refs)
    return None, False


def undeclared_classes() -> list[type]:
    """Registered keyword classes with no id-reference declaration.

    The audit behind :attr:`IdRemapReport.complete`: anything listed here would
    be walked past by :func:`remap_ids` and reported as skipped. Shrinking this
    list is how the remap becomes trustworthy for a wider deck.
    """
    from ..core.registry import registered_classes

    table = registry()
    out = {c for c in registered_classes().values()
           if not any(base in table for base in c.__mro__)}
    return sorted(out, key=lambda c: (c.__module__, c.__name__))


# -- the engine --------------------------------------------------------------
def remap_ids(keywords, transform, *, kinds=None, roles=None,
              report: IdRemapReport | None = None,
              dry_run: bool = False) -> IdRemapReport:
    """Rewrite every declared id reference in ``keywords`` through ``transform``.

    Parameters
    ----------
    keywords : iterable
        The keywords to walk (a whole deck, or one include file's keywords).
    transform : callable
        ``ndarray -> ndarray``, applied to each reference's ids. Use
        :func:`offset` for an ``*INCLUDE_TRANSFORM`` id offset or a renumbering,
        :func:`substitute` for a merge.
    kinds : iterable of str, optional
        Restrict to these kinds (e.g. ``[NODE]`` to renumber only nodes, or
        ``SET_KINDS`` for every set id). ``None`` (default) means every kind.
    roles : iterable of str, optional
        Restrict to :data:`DEFINES` or :data:`REFERENCES`. ``None`` means both,
        which is what a uniform offset wants.
    report : IdRemapReport, optional
        Accumulate into an existing report instead of a fresh one.
    dry_run : bool
        Walk and count as usual -- ``rewritten`` and ``skipped`` come out as
        they would -- but write no id back: the keywords are left as they were.

    Returns
    -------
    IdRemapReport
        Check :attr:`~IdRemapReport.complete` before trusting the result: a
        keyword class with no declaration is *reported*, not skipped silently.
    """
    kinds = None if kinds is None else frozenset(kinds)
    roles = None if roles is None else frozenset(roles)
    report = report if report is not None else IdRemapReport()
    report.dry_run = dry_run
    undeclared: set[str] = set()
    keywords = keywords if isinstance(keywords, (list, tuple)) else list(keywords)
    rewritten_before = report.total

    for kw in keywords:
        report.visited += 1
        refs = refs_for(kw)
        if refs is None:
            if kw.name not in undeclared:
                undeclared.add(kw.name)
                report.skip(kw.name, "keyword has no id-reference declaration")
            continue
        for ref in refs:
            if kinds is not None and ref.kind not in kinds:
                continue
            if roles is not None and ref.role not in roles:
                continue
            _apply_ref(kw, ref, transform, report)

    # The ids were rewritten in the keyword tables themselves, so a deck holding
    # them is now indexed under ids that have moved. A walk that rewrote nothing
    # -- an offset of zero, a ``kinds`` filter nothing matched -- moved no id, and
    # a deck that would have to rebuild its indices for that is a deck this
    # function slowed down for nothing.
    if report.total != rewritten_before and not dry_run:
        from .deck import owning_decks

        for deck in owning_decks(keywords):
            deck.invalidate_graph()
    return report


def _apply_ref(kw, ref: IdRef, transform, report: IdRemapReport) -> None:
    """Apply ``transform`` to one reference, counting or reporting the outcome."""
    if isinstance(ref, UnknownRef):
        if ref.affected(kw, transform):
            report.skip(ref.label(kw), ref.why)
        return
    if ref.scalar:
        value = ref.read_one(kw)
        if value is None:
            _report_unreadable(kw, ref, report)
            return
        new_value = transform.one(value)
        if new_value != value:
            if not report.dry_run:
                ref.write_one(kw, new_value)
            report.rewritten[ref.kind] += 1
        return
    _report_parameters(kw, ref, report)
    values = ref.read(kw)
    if values is None:
        if not getattr(ref, "parameters", lambda _kw: 0)(kw):
            _report_unreadable(kw, ref, report)
        return
    if isinstance(ref, RangeRef):
        _apply_ranges(kw, ref, transform, values, report)
        return
    new = transform(values)
    changed = int(np.count_nonzero(new != values))
    if changed:
        if not report.dry_run:
            ref.write(kw, new)
        report.rewritten[ref.kind] += changed


def _report_unreadable(kw, ref: IdRef, report: IdRemapReport) -> None:
    """Report a declared reference that could not be read as ids.

    Two cases matter and one does not: a ``&parameter`` in the field is a real id
    that arithmetic cannot touch, and a declared field the keyword does not
    actually have means the declaration has drifted from the class -- both are
    reported. A field that is simply blank or ``0`` names nothing and is silent.
    """
    if isinstance(ref, NumberRef):
        # Blank, a quantity, or a card that is not there: nothing to rewrite. A
        # ``&parameter`` is the one case that is not silent -- whether it holds a
        # curve id or the quantity is only known once it is resolved.
        values = getattr(kw, "values", None)
        if (isinstance(values, Mapping) and _is_parameter(values.get(ref.name))
                and ref.applies(kw)):
            report.skip(ref.label(kw), "field holds a &parameter reference"
                        if ref.sign == ANY_SIGN else
                        "field holds a &parameter reference, which may be an id")
        return
    if isinstance(ref, AttrRef):
        # A PRIMER keyword sets every one of its fields in ``__init__``, so the
        # attribute missing means the declaration no longer matches the class.
        # Present and ``None`` is just a blank column, and says nothing.
        if not hasattr(kw, ref.name):
            report.skip(ref.label(kw), "declared attribute is not on this keyword")
        return
    if not isinstance(ref, (ValueRef, HeaderRef)):
        return
    store = getattr(kw, "values" if isinstance(ref, ValueRef) else "header", None)
    if not isinstance(store, Mapping):
        report.skip(ref.label(kw), "declared field is not on this keyword")
    elif ref.name not in store:
        if not getattr(ref, "optional", False):   # an optional card's field
            report.skip(ref.label(kw), "declared field is not on this keyword")
    elif _is_parameter(store[ref.name]):
        report.skip(ref.label(kw), "field holds a &parameter reference")


def _apply_ranges(kw, ref: RangeRef, transform, values: np.ndarray,
                  report: IdRemapReport) -> None:
    """Rewrite a ``*SET_*_GENERATE``'s ranges, or report why they cannot move.

    A range stores ``(begin, end)`` standing for every id between them -- ids the
    array never holds. Only a uniform shift preserves that meaning. Anything else
    would have to expand the range into a list, a change of representation the
    caller has to ask for, so it is reported instead: once per range that
    actually contains a rewritten id, and silently ignored when it does not.
    """
    if getattr(transform, "uniform_shift", None) is not None:
        shifted = transform(values)
        changed = int(np.count_nonzero(shifted != values))
        if changed:
            if not report.dry_run:
                ref.write(kw, shifted)
            report.rewritten[ref.kind] += changed
        return
    pairs = values.reshape(-1, 2).tolist()
    range_shift = getattr(transform, "range_shift", None)
    if range_shift is not None:
        # A transform that can say, range by range, whether the range moves
        # whole: those move, the ones it would split are reported.
        shifted = values.reshape(-1, 2).copy()
        changed = 0
        for i, (begin, end) in enumerate(pairs):
            delta = range_shift(begin, end)
            if delta is None:
                report.skip(ref.label(kw), "a generated id range only partly "
                            "remapped cannot stay a range")
            elif delta:
                shifted[i] = (begin + delta, end + delta)
                changed += 2
        if changed:
            if not report.dry_run:
                ref.write(kw, shifted.reshape(values.shape))
            report.rewritten[ref.kind] += changed
        return
    # Not a shift: report only if an id the range covers actually moved. A bare
    # callable cannot say, so it is assumed to have moved one.
    affects = getattr(transform, "affects_range", None)
    if affects is None or any(affects(begin, end) for begin, end in pairs):
        report.skip(ref.label(kw),
                    "a generated id range cannot follow a non-uniform remap")


# -- finding references ---------------------------------------------------------

@dataclass(frozen=True)
class Reference:
    """One place that holds some of the ids :func:`find_references` looked for.

    Attributes
    ----------
    keyword : Keyword
        The keyword holding them.
    owner : str
        The keyword as a reader names it: its name, its id, its title
        (``"*SET_PART_LIST 89000001"``, ``"*ASSEMBLY 5 'right upper leg'"``).
    where : str
        The field, as :meth:`IdRef.label` names it (``"*CONTACT_... surfa"``).
    role : str
        :data:`DEFINES` or :data:`REFERENCES`.
    ids : tuple of int
        Which of the ids it holds, sorted.
    count : int
        How many times they occur there (an element block's ``pid`` column
        holds a part id once per element).
    """

    keyword: object
    owner: str
    where: str
    role: str
    ids: tuple[int, ...]
    count: int

    def __str__(self) -> str:
        shown = ", ".join(map(str, self.ids[:8])) + (" ..." if len(self.ids) > 8 else "")
        times = f" ({self.count}x)" if self.count > len(self.ids) else ""
        field_ = self.where.removeprefix(self.keyword.name).strip()
        return f"{self.owner} {field_}: {shown}{times}"


#: Card fields that name a keyword's own id, in the order they are tried.
_OWN_ID_FIELDS = ("sid", "cid", "pid", "secid", "mid", "lcid", "tbid", "hgid", "eosid",
                  "id", "sensid", "gid")


def describe_keyword(kw) -> str:
    """``"<name> <own id> '<title>'"`` as far as the keyword has them.

    Bulk blocks (``*NODE``, ``*ELEMENT_*``) have no own id and are just their name.
    """
    ident = None
    header = getattr(kw, "header", None)
    if isinstance(header, dict) and header.get("sid") is not None:
        ident = header["sid"]
    elif getattr(kw, "label", None) is not None:
        ident = kw.label
    elif not hasattr(kw, "table"):
        values = getattr(kw, "values", None)
        if isinstance(values, dict):
            ident = next((values[f] for f in _OWN_ID_FIELDS if values.get(f) not in (None, 0)),
                         None)
    title = getattr(kw, "title", None) or getattr(kw, "heading", None)
    text = kw.name + (f" {ident}" if ident is not None else "")
    return text + (f" {str(title).strip()!r}" if title and str(title).strip() else "")


@dataclass
class ReferenceReport:
    """What :func:`find_references` found, and what it could not look at.

    ``complete`` is False when a keyword had no id-reference declaration, a
    field held a ``&parameter``, or an id-holding field is declared but not
    resolvable -- each a place one of the ids may hide unseen.
    """

    kind: str
    ids: frozenset
    references: list[Reference] = field(default_factory=list)
    skipped: list[Skip] = field(default_factory=list)
    visited: int = 0

    @property
    def complete(self) -> bool:
        return not self.skipped

    def of_keyword(self, name_prefix: str) -> list[Reference]:
        """The references whose keyword name starts with ``name_prefix``."""
        prefix = name_prefix.upper()
        return [r for r in self.references if r.keyword.name.upper().startswith(prefix)]

    def summary(self) -> str:
        head = (f"{len(self.references)} place(s) hold {self.kind} id(s) of "
                f"{len(self.ids)} asked for")
        if not self.complete:
            reasons = Counter(s.why for s in self.skipped)
            head += " -- not complete: " + ", ".join(
                f"{n} {why}" for why, n in sorted(reasons.items()))
        return head


def find_references(keywords, kind: str, ids, *, roles=(REFERENCES,)) -> ReferenceReport:
    """Every declared place in ``keywords`` that holds one of ``ids`` as a ``kind`` id.

    The reading half of :func:`remap_ids`: the same declarations, walked the
    same way, but nothing is rewritten. Answers "what uses part 12?" --
    elements' ``pid``, part sets, contacts naming the part directly, a
    ``*CONSTRAINED_RIGID_BODIES`` -- and "what uses node set 7?" alike.

    Parameters
    ----------
    keywords : iterable
        Usually ``deck.keywords``.
    kind : str
        The id kind (:data:`PART`, :data:`NODE`, :data:`PART_SET`, ...).
    ids : iterable of int
    roles : iterable of str
        :data:`REFERENCES` only by default -- the places that *point at* the
        ids, not the ``*PART`` that defines one. Add :data:`DEFINES` for both.

    Returns
    -------
    ReferenceReport
        One :class:`Reference` per keyword field that holds any of the ids.
        Only direct references: a contact on a part *set* that contains the
        part is found by asking again for the set's id.
    """
    wanted = np.fromiter({int(i) for i in ids}, dtype=np.int64)
    wanted.sort()
    report = ReferenceReport(kind, frozenset(wanted.tolist()))
    gaps = IdRemapReport()                    # collects _report_unreadable's skips
    undeclared: set[str] = set()
    roles = set(roles)
    keywords = keywords if isinstance(keywords, (list, tuple)) else list(keywords)

    wanted_set = set(wanted.tolist())

    def hit(kw, ref, values: np.ndarray) -> None:
        if ref.signed:                        # -id is the id too (a curve by sign)
            values = np.abs(values)
        # np.isin hashes ``wanted`` on every call; for the many one-value and
        # few-value fields a set lookup, for the rest a binary search into the
        # sorted ``wanted``, is what keeps a node search on a whole-body model
        # at a fraction of a second rather than ten.
        if len(values) <= 64:
            found = [v for v in values.tolist() if v in wanted_set]
            if not found:
                return
            found_ids, count = tuple(sorted(set(found))), len(found)
        else:
            mask = in_sorted(values, wanted)
            if not mask.any():
                return
            found_ids, count = tuple(sorted_unique(values[mask]).tolist()), int(mask.sum())
        report.references.append(Reference(kw, describe_keyword(kw), ref.label(kw), ref.role,
                                           found_ids, count))

    for kw in keywords:
        report.visited += 1
        refs = refs_for(kw)
        if refs is None:
            if kw.name not in undeclared:
                undeclared.add(kw.name)
                gaps.skip(kw.name, "keyword has no id-reference declaration")
            continue
        for ref in refs:
            if ref.kind != kind or ref.role not in roles:
                continue
            if isinstance(ref, UnknownRef):
                probe = None if ref.probe is None else _column(ref.probe(kw))
                if probe is None or in_sorted(probe, wanted).any():
                    gaps.skip(ref.label(kw), ref.why)
                continue
            if ref.scalar:
                value = ref.read_one(kw)
                if value is None:
                    _report_unreadable(kw, ref, gaps)
                else:
                    hit(kw, ref, np.array([value], dtype=np.int64))
                continue
            _report_parameters(kw, ref, gaps)
            values = ref.read(kw)
            if values is None:
                if not getattr(ref, "parameters", lambda _kw: 0)(kw):
                    _report_unreadable(kw, ref, gaps)
            elif isinstance(ref, RangeRef):
                covered = [w for begin, end in values.reshape(-1, 2).tolist()
                           for w in wanted[(wanted >= begin) & (wanted <= end)].tolist()]
                if covered:
                    hit(kw, ref, np.asarray(covered, dtype=np.int64))
            else:
                hit(kw, ref, np.asarray(values, dtype=np.int64).ravel())
    report.skipped = gaps.skipped
    return report


# -- definitions nothing refers to ----------------------------------------------

#: The kinds :func:`unreferenced` looks at by default: what is defined to be used by
#: something else -- a material by a part, a curve by a material, a set by a contact.
#: Left out: nodes and elements (a mesh's own business, and millions of them), and what
#: acts by being there (a contact, a joint, a sensor, a cross section).
UNUSED_KINDS = frozenset({
    PART, MATERIAL, SECTION, CURVE, EOS, HOURGLASS, COORDINATE, TRANSFORM, VECTOR, BOX,
    FRICTION, SD_ORIENTATION, INTEGRATION,
}) | SET_KINDS


@dataclass
class Unreferenced:
    """What :func:`unreferenced` found for one kind of id.

    ``ids`` maps each id that is defined but never referred to onto the keyword that
    defines it. ``defined`` counts the ids of the kind that are defined. ``skipped``
    lists the places a reference may hide unseen (a ``&parameter``, a field that could
    not be read, a keyword with no id-reference declaration): while there are any the
    list is not a proof (:attr:`complete`).
    """

    kind: str
    ids: dict = field(default_factory=dict)
    defined: int = 0
    skipped: list[Skip] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.skipped


def unreferenced(keywords, kinds=UNUSED_KINDS, *, unread=()) -> dict[str, Unreferenced]:
    """The ids of ``kinds`` that ``keywords`` define but nothing among them refers to.

    One walk over the same declarations :func:`find_references` reads: a material no
    part names, a curve no material, load or table names, a part without elements and
    in no set or contact, a set nothing uses. Only direct references count, so a part
    named only by a set that nothing uses is still used (by the set).

    Parameters
    ----------
    keywords : iterable
        Usually ``deck.keywords`` (with its includes, or the answer says too much).
    kinds : iterable of str
        The id kinds to look at; :data:`UNUSED_KINDS` by default.
    unread : iterable of str
        The names of blocks the reader kept without reading them
        (``deck.unsupported_names``): any of them may name an id, so each is listed in
        every kind's ``skipped``.

    Returns
    -------
    dict
        ``{kind: Unreferenced}`` for each kind asked for that the keywords define.

    Examples
    --------
    >>> from HBMToolbox import DynaParser
    >>> deck = DynaParser.read_string(
    ...     "*KEYWORD\\n*PART\\nskin\\n         1         1         7\\n"
    ...     "*MAT_ELASTIC\\n         7    7.8e-9     210.0       0.3\\n"
    ...     "*MAT_ELASTIC\\n         8    7.8e-9     210.0       0.3\\n*END\\n")
    >>> found = unreferenced(deck.keywords, {MATERIAL})
    >>> sorted(found[MATERIAL].ids), found[MATERIAL].defined
    ([8], 2)
    """
    kinds = set(kinds)
    defined: dict[str, dict[int, object]] = {}
    used: dict[str, list[np.ndarray]] = {}
    ranges: dict[str, list[tuple[int, int]]] = {}
    gaps: dict[str, IdRemapReport] = {kind: IdRemapReport() for kind in kinds}
    undeclared: set[str] = set()
    for kw in keywords:
        refs = refs_for(kw)
        if refs is None:
            undeclared.add(kw.name)
            continue
        for ref in refs:
            kind = ref.kind
            if kind not in kinds:
                continue
            if isinstance(ref, UnknownRef):
                if ref.role == REFERENCES:
                    gaps[kind].skip(ref.label(kw), ref.why)
                continue
            if ref.scalar:
                value = ref.read_one(kw)
                if value is None:
                    _report_unreadable(kw, ref, gaps[kind])
                    continue
                values = np.array([value], dtype=np.int64)
            else:
                _report_parameters(kw, ref, gaps[kind])
                values = ref.read(kw)
                if values is None:
                    if not getattr(ref, "parameters", lambda _kw: 0)(kw):
                        _report_unreadable(kw, ref, gaps[kind])
                    continue
                values = np.asarray(values, dtype=np.int64)
                if isinstance(ref, RangeRef):
                    pairs = [tuple(pair) for pair in values.reshape(-1, 2).tolist()]
                    if ref.role == REFERENCES:          # every id from begin to end is named
                        ranges.setdefault(kind, []).extend(pairs)
                        continue
                    values = np.concatenate([np.arange(b, e + 1, dtype=np.int64)
                                             for b, e in pairs] or [np.empty(0, dtype=np.int64)])
                values = values.ravel()
            if ref.role == DEFINES:
                own = defined.setdefault(kind, {})
                for ident in values.tolist():
                    if ident > 0:
                        own.setdefault(ident, kw)
            else:
                used.setdefault(kind, []).append(np.abs(values) if ref.signed else values)
    out: dict[str, Unreferenced] = {}
    for kind, own in defined.items():
        ids = np.fromiter(own, dtype=np.int64, count=len(own))
        ids.sort()
        free = np.ones(len(ids), dtype=bool)
        if used.get(kind):
            free &= ~in_sorted(ids, sorted_unique(np.concatenate(used[kind])))
        for begin, end in ranges.get(kind, ()):
            free &= ~((ids >= min(begin, end)) & (ids <= max(begin, end)))
        report = Unreferenced(kind, {int(i): own[int(i)] for i in ids[free].tolist()},
                              len(ids), list(gaps[kind].skipped))
        report.skipped += [Skip(name, "keyword has no id-reference declaration")
                           for name in sorted(undeclared)]
        report.skipped += [Skip(name, "block kept unread") for name in sorted(set(unread))]
        out[kind] = report
    return out
