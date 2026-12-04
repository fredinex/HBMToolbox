"""PRIMER "tree file" keywords (dummy / HBM positioning).

These are **not** LS-DYNA solver keywords: Oasys PRIMER writes them *after* the
``*END`` terminator to record how a dummy / HBM is decomposed into positionable
assemblies (Documentations/primer.pdf, section 20.2 "Tree" files, p. 2929+). A
tree is framed by ``*DUMMY_START`` ... ``*DUMMY_END`` and, between them, carries
``*H_POINT``, ``*UNITS``, ``*AXES``, ``*DYNA_POSITION``, ``*ASSEMBLY``,
``*POINT_LOCATION`` / ``*POINT_NODE`` and ``*POSITION`` cards in any order.

Every card is **field-modelled** (not stored verbatim) so callers can read and
edit the referenced ids -- part / part-set / node-set / node / coordinate ids --
which a positioning or mirroring routine needs to remap. Writing regenerates the
cards in canonical fixed (I10 / E10.0) format, a blank optional field staying
blank (``None``), never turning into ``0``. Cards are *read* by :func:`_fields`:
by column where the line sits on the manual's field boundaries (so a blank field
or packed numbers read right), as comma- or whitespace-separated values otherwise.
A card of the wrong shape (a cosine matrix of one or two rows, an ``*ASSEMBLY``
count above what follows) warns and is read as far as it goes; an unparseable
value raises. Descriptive ``$`` comments PRIMER
interleaves between cards are not preserved. ``*POSITION`` is modelled too: it
carries no model ids, but it does carry *geometry* -- a centroid and an
orientation per assembly -- which is what a solved posture is written into and
read back from. A ``*POSITION`` block that does not parse keeps its lines
verbatim, so an unusual file still round-trips.

All tree keywords share one export rank *above* ``*GROUP`` (see
:func:`~HBMToolbox.DynaParser.core.registry.export_rank`), so the writer keeps
them after ``*END`` and, because the sort is stable, in their original order --
which preserves the ``*DUMMY_START`` ... ``*DUMMY_END`` framing across dummies.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

from ..core.field import parse_float
from ..core.keyword import Keyword
from ..core.registry import register
from ..io import formats

# ---------------------------------------------------------------------------
# fixed-format helpers (PRIMER tree files are I10 / E10.0 / 3E20.0 / A10)
# ---------------------------------------------------------------------------

def _i10(value) -> str:
    """An I10 field; ``None`` is ten blanks (omitted), ``0`` stays ``0``."""
    return " " * 10 if value is None else f"{int(value):10d}"


def _e10(value) -> str:
    """An E10.0 field; ``None`` is ten blanks."""
    if value is None:
        return " " * 10
    return formats.fit_float(float(value), 10).rjust(10)


def _e20(values) -> str:
    """Three reals in the 20-column form the ``*POSITION`` cards use."""
    return "".join(formats.fit_float(float(v), 20).rjust(20) for v in values)


_TOKEN = re.compile(r"\S+")


def _fields(line: str, count: int | None = None, width: int = 10,
            text: bool = False) -> list[str | None]:
    """The raw field strings of one card line, ``None`` for a blank field.

    The manual defines columns (``I10``, ``E10.0``, ``3E20.0``, ``A10``), but
    tree files in the wild are also written free-format, so the line decides:

    1. an inline ``$`` comment goes (columns kept);
    2. a comma splits it, a blank between commas being an omitted field;
    3. numeric (default): the columns are read when **every token ends exactly
       on a field boundary** -- right-justified, as PRIMER writes them. A token
       may span several fields (packed ``-1234.5678-2345.6789``). The test is
       about where tokens *end* because the manual's own examples print
       ``         3          0           5`` and ``       0.0        0.0        0.0``,
       which are whitespace-separated values that merely look aligned; a check
       that no token crosses a boundary would read the first as ``3, blank, 0, 5``;
    4. ``text=True`` (``*UNITS``): a name may sit "anywhere in the A10 field",
       so the columns are read when no token crosses a boundary and no field
       holds two;
    5. otherwise the whitespace-separated tokens in order.

    ``count`` pads (``None``) or cuts to that many fields; ``None`` returns them
    all (an id row).

    Examples
    --------
    >>> _fields("         1                   3", 3)
    ['1', None, '3']
    >>> _fields("1 2 3", 3)
    ['1', '2', '3']
    >>> _fields("-1234.5678-2345.6789", 2)
    ['-1234.5678', '-2345.6789']
    """
    line = formats.strip_comment(line).rstrip()
    if "," in line:
        out = [part.strip() or None for part in line.split(",")]
    else:
        spans = [m.span() for m in _TOKEN.finditer(line)]
        if text:
            fixed = (all(a // width == (b - 1) // width for a, b in spans)
                     and len({a // width for a, _ in spans}) == len(spans))
        else:
            fixed = all(b % width == 0 for _, b in spans)
        if fixed:
            out = [line[i:i + width].strip() or None for i in range(0, len(line), width)]
        else:
            out = [m.group() for m in _TOKEN.finditer(line)]
    if count is not None:
        out = (out + [None] * count)[:count]
    return out


def _int(value) -> int | None:
    """An integer from a field: ``None`` for blank, ``7.0`` accepted, else ``ValueError``."""
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        number = parse_float(value)
        if number != number or number in (float("inf"), float("-inf")) \
                or not float(number).is_integer():
            raise ValueError(f"not an integer: {value!r}") from None
        return int(number)


def _float(value) -> float | None:
    """A real from a field (Fortran ``D`` exponents too); ``None`` for blank."""
    return None if value is None else parse_float(value)


def _label_and_title(line: str) -> tuple[int | None, str]:
    """``<Label> <Title>`` (I10, A70) of a ``*DUMMY_START`` or ``*ASSEMBLY``.

    By column when the first ten hold a label or nothing. Otherwise the leading
    digits are the label: the manual's own example starts
    ``1This is a test DUMMY definiton``, in column one, and a tree card LS-DYNA
    never reads is no reason to refuse a deck.

    Examples
    --------
    >>> _label_and_title("         7Neck")
    (7, 'Neck')
    >>> _label_and_title("1This is a test")
    (1, 'This is a test')
    """
    head = line[:10].strip()
    if not head:
        return None, line[10:].rstrip()
    if head.isdigit():
        return int(head), line[10:].rstrip()
    found = re.match(r"\s*(\d+)\s*(.*)", line)
    if found is None:
        raise ValueError(f"no label in {line.rstrip()!r}")
    return int(found.group(1)), found.group(2).rstrip()


def _row(*fields: str) -> str:
    """Joined card fields with the trailing blanks dropped."""
    return "".join(fields).rstrip()


class _PrimerKeyword(Keyword):
    """Base for PRIMER tree-file keywords (field-modelled, non-groupable)."""

    GROUPABLE = False

    @staticmethod
    def _data(body_lines: list[str]) -> list[str]:
        """Body lines that carry data (``$...`` comments and blanks dropped)."""
        return [ln for ln in body_lines
                if ln.strip() and not ln.lstrip().startswith("$")]

    @staticmethod
    def _titled(body_lines: list[str]) -> tuple[list[str], bool]:
        """``(rows, blank_first)`` of a card whose first line is an A80 title.

        ``rows`` are the non-blank, non-``$`` lines. :meth:`_data` cannot say
        which of them is the title, because the title is a whole line and may be
        blank: ``blank_first`` records that the first line after the comments
        is, so a caller counting the rows can tell "blank title, then data" from
        "title, then data".
        """
        lines = [ln for ln in body_lines if not ln.lstrip().startswith("$")]
        rows = [ln for ln in lines if ln.strip()]
        return rows, bool(lines) and not lines[0].strip()

    @classmethod
    def _title_and_data(cls, body_lines: list[str]) -> tuple[str, list[str]]:
        """Title and data rows of a point card (title, then one data card).

        Two or more rows: the first is the title. Exactly one: it is the data
        card when a blank title line came before it, else a title with no data
        card (what a bare ``*POINT_NODE`` with a title looked like before).
        """
        rows, blank_first = cls._titled(body_lines)
        if len(rows) >= 2 or (len(rows) == 1 and not blank_first):
            return rows[0].rstrip(), rows[1:]
        return "", rows


@register
class DummyStartKeyword(_PrimerKeyword):
    """``*DUMMY_START`` -- begins a dummy tree (``<Label> <Title>`` + optional flag)."""

    keyword = "*DUMMY_START"

    def __init__(self, name: str, label: int | None = None, title: str = "",
                 move_xsec: int | None = None) -> None:
        super().__init__(name)
        self.label = label
        self.title = title
        self.move_xsec = move_xsec          # move *DATABASE_CROSS_SECTION_PLANE (r12+)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._data(body_lines)
        if not data:
            return cls(name)
        label, title = _label_and_title(data[0])
        move = _int(_fields(data[1], 1)[0]) if len(data) > 1 else None
        return cls(name, label, title, move)

    def write(self):
        lines = [self.name, f"{int(self.label or 0):10d}{self.title}"]
        if self.move_xsec is not None:
            lines.append(_i10(self.move_xsec))
        return lines


@register
class DummyEndKeyword(_PrimerKeyword):
    """``*DUMMY_END`` -- terminates a dummy tree (no data)."""

    keyword = "*DUMMY_END"

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls(name)

    def write(self):
        return [self.name]


@register
class HPointKeyword(_PrimerKeyword):
    """``*H_POINT`` -- the dummy H-point and optional root orientation.

    ``<Hx> <Hy> <Hz> [root assembly] [root X/Y/Z angle]`` on card 1, followed by
    an optional 3x3 orientation-cosine matrix (three rows).
    """

    keyword = "*H_POINT"

    def __init__(self, name: str, hx: float = 0.0, hy: float = 0.0, hz: float = 0.0,
                 root_assembly: int | None = None, angles=None, cosines=None) -> None:
        super().__init__(name)
        self.hx, self.hy, self.hz = float(hx), float(hy), float(hz)
        self.root_assembly = root_assembly
        self.angles = tuple(angles) if angles else None          # (ax, ay, az)
        self.cosines = [tuple(r) for r in cosines] if cosines else None  # 3 rows of 3

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._data(body_lines)
        if not data:
            return cls(name)
        f = _fields(data[0], 7)
        coords = [_float(v) or 0.0 for v in f[:3]]
        angles = [_float(v) for v in f[4:7]]
        angles = (tuple(a or 0.0 for a in angles)
                  if any(a is not None for a in angles) else None)
        cosines = None
        if len(data) >= 4:
            cosines = [tuple(_float(v) or 0.0 for v in _fields(data[i], 3, 20))
                       for i in (1, 2, 3)]
        elif len(data) > 1:
            warnings.warn(f"{name}: {len(data) - 1} row(s) of direction cosines where "
                          "three are needed -- the matrix is ignored", stacklevel=2)
        return cls(name, *coords, _int(f[3]), angles, cosines)

    @property
    def coordinates(self) -> tuple[float, float, float]:
        """The H-point ``(Hx, Hy, Hz)``."""
        return (self.hx, self.hy, self.hz)

    def write(self):
        card = _e10(self.hx) + _e10(self.hy) + _e10(self.hz) + _i10(self.root_assembly)
        if self.angles is not None:
            card += "".join(_e10(a) for a in self.angles)
        lines = [self.name, card.rstrip()]
        if self.cosines is not None:
            lines += ["".join(formats.fit_float(float(x), 20).rjust(20) for x in row)
                      for row in self.cosines]
        return lines


@register
class UnitsKeyword(_PrimerKeyword):
    """``*UNITS`` -- the dummy's ``<mass> <length> <time>`` unit names (A10 each)."""

    keyword = "*UNITS"

    def __init__(self, name: str, mass: str = "", length: str = "", time: str = "") -> None:
        super().__init__(name)
        self.mass, self.length, self.time = mass, length, time

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._data(body_lines)
        tok = _fields(data[0], 3, text=True) if data else [None] * 3
        return cls(name, *(t or "" for t in tok))

    @property
    def units(self) -> tuple[str, str, str]:
        """The ``(mass, length, time)`` unit names."""
        return (self.mass, self.length, self.time)

    def write(self):
        if not (self.mass or self.length or self.time):
            return [self.name]          # a blank row would be lost on reading
        return [self.name, f"{self.mass:>10}{self.length:>10}{self.time:>10}".rstrip()]


@register
class AxesKeyword(_PrimerKeyword):
    """``*AXES`` -- optional local reference axis (a ``*DEFINE_COORDINATE`` id)."""

    keyword = "*AXES"

    def __init__(self, name: str, csys: int | None = None) -> None:
        super().__init__(name)
        self.csys = csys

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._data(body_lines)
        return cls(name, _int(_fields(data[0], 1)[0]) if data else None)

    def write(self):
        if self.csys is None:
            return [self.name]          # a blank row would be lost on reading
        return [self.name, _i10(self.csys)]


@register
class DynaPositionKeyword(_PrimerKeyword):
    """``*DYNA_POSITION`` -- the two nodes used by "Dyna method" positioning."""

    keyword = "*DYNA_POSITION"

    def __init__(self, name: str, node1: int | None = None, node2: int | None = None) -> None:
        super().__init__(name)
        self.node1, self.node2 = node1, node2

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._data(body_lines)
        tok = _fields(data[0], 2) if data else [None, None]
        return cls(name, _int(tok[0]), _int(tok[1]))

    @property
    def nodes(self) -> tuple[int | None, int | None]:
        """The ``(node_1, node_2)`` labels (neck base / hip)."""
        return (self.node1, self.node2)

    def write(self):
        row = _row(_i10(self.node1), _i10(self.node2))
        return [self.name, row] if row else [self.name]


@dataclass
class AssemblyChild:
    """A child assembly of an ``*ASSEMBLY`` (a row in its children list)."""

    child: int | None = None            # child assembly label
    jstf: int | None = None             # *CONSTRAINED_..._STIFFNESS id (0/None = free)
    node_a: int | None = None           # parent node the child rotates about
    dofs: int | None = None             # dof code (123 etc., or -1/-2/-3 pin/hinge/line)
    node_b: int | None = None           # optional second node (rotation axis NA-NB)
    soft: tuple | None = None           # optional (minX,maxX,minY,maxY,minZ,maxZ) angles


@dataclass
class AssemblyContact:
    """A contact row of an ``*ASSEMBLY`` (part set vs fixed structure)."""

    part_set: int | None = None
    box: int | None = None
    tk_factor: float | None = None
    active: int | None = None


@register
class AssemblyKeyword(_PrimerKeyword):
    """``*ASSEMBLY`` -- one positionable assembly (fully field-modelled).

    Exposes every referenced id so a positioning / mirroring routine can remap
    them: :attr:`set_parts` (``*SET_PART`` ids), :attr:`parts` (``*PART`` ids),
    :attr:`set_nodes` (``*SET_NODE`` ids), :attr:`contacts`, :attr:`children` and
    :attr:`dyna_pos_nodes` (up to three ``*NODE`` ids, or one ``*SET_NODE`` id
    when bit 8 of :attr:`dyna_pos` is set: :attr:`dyna_pos_is_node_set`).
    :attr:`locked`, :attr:`csys` and the
    :attr:`dyna_pos` flag are the remaining header fields.
    """
    #: Membership lists are sets of ids; contacts and children are records read in order.
    compare_collections = {"set_parts": "set", "parts": "set", "set_nodes": "set",
                           "dyna_pos_nodes": "set", "contacts": "position",
                           "children": "position"}

    keyword = "*ASSEMBLY"

    def __init__(self, name: str, label: int | None = None, title: str = "") -> None:
        super().__init__(name)
        self.label = label
        self.title = title
        self.set_parts: list[int] = []
        self.parts: list[int] = []
        self.set_nodes: list[int] = []
        self.locked: int = 0
        self.csys: int | None = None
        self.dyna_pos: int = 0                       # bitfield flag (see manual)
        self.contacts: list[AssemblyContact] = []
        self.children: list[AssemblyChild] = []
        self.dyna_pos_nodes: list[int] = []

    @staticmethod
    def _read_ids(data: list[str], idx: int, count: int,
                  name: str = "*ASSEMBLY") -> tuple[list[int], int]:
        """Consume whole lines (8 ids each) until ``count`` ids are read."""
        ids: list[int] = []
        while len(ids) < count and idx < len(data):
            ids.extend(_int(v) for v in _fields(data[idx]) if v is not None)
            idx += 1
        if len(ids) < count:
            warnings.warn(f"{name}: {count} ids announced, {len(ids)} found", stacklevel=2)
        return ids[:count], idx

    @property
    def dyna_pos_is_node_set(self) -> bool:
        """Whether :attr:`dyna_pos_nodes` names a ``*SET_NODE`` (bit 8 of ``dyna_pos``)."""
        return bool((self.dyna_pos or 0) & 8)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data = cls._data(body_lines)
        obj = cls(name)
        if not data:
            return obj
        obj.label, obj.title = _label_and_title(data[0])
        counts = [_int(v) or 0 for v in _fields(data[1], 8)] if len(data) > 1 else [0] * 8
        n_sp, n_p, n_ch, n_sn, locked, csys, n_con, dyna = counts
        obj.locked, obj.csys, obj.dyna_pos = locked, (csys or None), dyna

        idx = 2
        obj.set_parts, idx = cls._read_ids(data, idx, n_sp, name)
        obj.parts, idx = cls._read_ids(data, idx, n_p, name)
        obj.set_nodes, idx = cls._read_ids(data, idx, n_sn, name)

        for _ in range(n_con):
            if idx >= len(data):
                warnings.warn(f"{name}: {n_con} contact rows announced, "
                              f"{len(obj.contacts)} found", stacklevel=2)
                break
            f = _fields(data[idx], 4)
            idx += 1
            obj.contacts.append(AssemblyContact(
                part_set=_int(f[0]), box=_int(f[1]), tk_factor=_float(f[2]),
                active=_int(f[3])))

        for _ in range(n_ch):
            if idx >= len(data):
                warnings.warn(f"{name}: {n_ch} child rows announced, "
                              f"{len(obj.children)} found", stacklevel=2)
                break
            f = _fields(data[idx], 6)
            idx += 1
            child = AssemblyChild(child=_int(f[0]), jstf=_int(f[1]), node_a=_int(f[2]),
                                  dofs=_int(f[3]), node_b=_int(f[4]))
            if _int(f[5]) == 1:
                if idx < len(data):
                    child.soft = tuple(_float(v) or 0.0 for v in _fields(data[idx], 6))
                    idx += 1
                else:
                    warnings.warn(f"{name}: a child row announces soft stops, none "
                                  "follow", stacklevel=2)
            obj.children.append(child)

        if dyna and idx < len(data):
            # 0 is "no node" (what write() puts on the card of an empty list)
            obj.dyna_pos_nodes = [n for n in (_int(v) for v in _fields(data[idx])
                                              if v is not None) if n]
        return obj

    def write(self):
        lines = [self.name, f"{int(self.label or 0):10d}{self.title}"]
        counts = [len(self.set_parts), len(self.parts), len(self.children),
                  len(self.set_nodes), self.locked or 0, self.csys or 0,
                  len(self.contacts), self.dyna_pos or 0]
        last = max((i for i, v in enumerate(counts) if v), default=0)
        lines.append("".join(_i10(v) for v in counts[:last + 1]))

        for group in (self.set_parts, self.parts, self.set_nodes):
            for start in range(0, len(group), 8):
                lines.append("".join(_i10(v) for v in group[start:start + 8]))

        for c in self.contacts:
            # a wholly blank row would be lost on reading: keep it as part set 0
            lines.append(_row(_i10(c.part_set), _i10(c.box), _e10(c.tk_factor),
                              _i10(c.active)) or _i10(0))

        for ch in self.children:
            row = _row(_i10(ch.child), _i10(ch.jstf), _i10(ch.node_a), _i10(ch.dofs),
                       _i10(ch.node_b), _i10(1 if ch.soft is not None else None))
            lines.append(row or _i10(0))
            if ch.soft is not None:
                lines.append("".join(_e10(x) for x in ch.soft))

        if self.dyna_pos or 0:
            # PRIMER reads this card whenever dyna_pos is non-zero, so it is
            # always written; with no nodes it is a 0 (a blank row would be lost)
            lines.append("".join(_i10(v) for v in self.dyna_pos_nodes) or _i10(0))
        return lines


class _PointKeyword(_PrimerKeyword):
    """Shared parsing for the ``*POINT_LOCATION`` / ``*POINT_NODE`` cards."""

    def __init__(self, name: str, title: str = "", assembly_id: int | None = None,
                 dofs: int | None = None, csys: int | None = None,
                 h_pt: int | None = None) -> None:
        super().__init__(name)
        self.title = title
        self.assembly_id = assembly_id
        self.dofs = dofs
        self.csys = csys
        self.h_pt = h_pt

    def _lines(self, card: str) -> list[str]:
        """Keyword, title and data row; a card with nothing to say drops its
        blank rows (the reader would lose them and misalign what follows)."""
        if card:
            return [self.name, self.title, card]
        return [self.name, self.title] if self.title else [self.name]


@register
class PointLocationKeyword(_PointKeyword):
    """``*POINT_LOCATION`` -- a positioning point given by coordinates.

    Card 1 is the title (A80); card 2 is
    ``<assembly id> <px> <py> <pz> <restrained DoFs> (<csys>) (<h_pt>)``.
    """

    keyword = "*POINT_LOCATION"

    def __init__(self, name, title="", assembly_id=None, px=0.0, py=0.0, pz=0.0,
                 dofs=None, csys=None, h_pt=None):
        super().__init__(name, title, assembly_id, dofs, csys, h_pt)
        self.px, self.py, self.pz = float(px), float(py), float(pz)

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = cls._title_and_data(body_lines)
        if not data and not title:
            return cls(name)
        f = _fields(data[0], 7) if data else [None] * 7
        return cls(name, title, _int(f[0]), _float(f[1]) or 0.0, _float(f[2]) or 0.0,
                   _float(f[3]) or 0.0, _int(f[4]), _int(f[5]), _int(f[6]))

    @property
    def location(self) -> dict:
        """The ``assembly_id`` / ``px`` / ``py`` / ``pz`` / ``dofs`` of card 2."""
        return {"assembly_id": self.assembly_id, "px": self.px, "py": self.py,
                "pz": self.pz, "dofs": self.dofs}

    def write(self):
        card = _row(_i10(self.assembly_id), _e10(self.px), _e10(self.py), _e10(self.pz),
                    _i10(self.dofs), _i10(self.csys), _i10(self.h_pt))
        if self.assembly_id is None and not any((self.px, self.py, self.pz, self.dofs,
                                                 self.csys, self.h_pt)):
            card = ""           # no data: a row of zeros would read back as data
        return self._lines(card)


@register
class PointNodeKeyword(_PointKeyword):
    """``*POINT_NODE`` -- a positioning point taken from a node.

    Card 1 is the title (A80); card 2 is
    ``<assembly id> <node id> <restrained DoFs> (<csys>) (<h_pt>)``.
    """

    keyword = "*POINT_NODE"

    def __init__(self, name, title="", assembly_id=None, node_id=None,
                 dofs=None, csys=None, h_pt=None):
        super().__init__(name, title, assembly_id, dofs, csys, h_pt)
        self.node_id = node_id

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        title, data = cls._title_and_data(body_lines)
        if not data and not title:
            return cls(name)
        f = [_int(v) for v in (_fields(data[0], 5) if data else [None] * 5)]
        return cls(name, title, *f)

    @property
    def node(self) -> dict:
        """The ``assembly_id`` / ``node_id`` / ``dofs`` of card 2."""
        return {"assembly_id": self.assembly_id, "node_id": self.node_id,
                "dofs": self.dofs}

    def write(self):
        return self._lines(_row(_i10(self.assembly_id), _i10(self.node_id),
                                _i10(self.dofs), _i10(self.csys), _i10(self.h_pt)))


@dataclass
class AssemblyPosition:
    """Where one assembly sits in a stored ``*POSITION``.

    Attributes
    ----------
    label : int or None
        The assembly this places.
    centroid : tuple of float
        Its *notional* centroid -- the centre of its bounding box, which PRIMER
        assigns once and remembers, not a centre of gravity (Primer23UsersManual,
        20.4.4). It is the origin the orientation turns about.
    cosines : list of tuple of float
        The three rows of direction cosines: the assembly's local X, Y and Z axes
        in model coordinates. The identity is the model as the positioner first
        saw it.
    """

    label: int | None = None
    centroid: tuple = (0.0, 0.0, 0.0)
    cosines: list = field(default_factory=lambda: [(1.0, 0.0, 0.0),
                                                   (0.0, 1.0, 0.0),
                                                   (0.0, 0.0, 1.0)])


@register
class PositionKeyword(_PrimerKeyword):
    """``*POSITION`` -- a stored dummy/mechanism position.

    A title (A80) followed, per assembly, by its label (I10), its notional
    centroid (3E20.0) and three rows of direction cosines (3D20.0) --
    Primer23UsersManual, 20.4.1. :attr:`positions` holds them in card order as
    :class:`AssemblyPosition` records.

    Two things about stored positions the manual is explicit about, and neither is
    enforced here (this class reads and writes; it does not manage the tree):

    * the **first** stored position is the "reference" one. It is PRIMER's record
      of where the model currently stands, is updated whenever positioning
      happens, and every other position is stored relative to it -- so a new
      posture is written as a *further* ``*POSITION``, never over that one.
    * positions reference no part / node / set ids, so nothing here needs
      remapping when a deck is renumbered or merged. The centroid *is* geometry,
      though: it follows a whole-model move, mirror and unit conversion through
      :func:`~HBMToolbox.DynaParser.model.primer.move_tree` and the unit
      converter, not on its own -- and a verbatim block cannot follow at all.

    A blank title is read as an empty one and written back as a blank line, so a
    deck without titles keeps its positions. A block whose lines do not fit the
    format (trailing data nobody documents, a missing line) is kept verbatim in
    :attr:`body_lines` and written back unchanged -- reading a file must never
    lose what it could not model.
    """
    #: Stored positions in card order (the first is the reference one).
    compare_collections = {"positions": "position", "body_lines": "position"}

    keyword = "*POSITION"

    def __init__(self, name: str, title: str = "", positions=None,
                 body_lines: list[str] | None = None) -> None:
        super().__init__(name)
        self.title = title
        #: One :class:`AssemblyPosition` per assembly, in card order.
        self.positions: list[AssemblyPosition] = list(positions or [])
        #: The original lines, kept only when the block could not be modelled.
        self.body_lines: list[str] = list(body_lines or [])

    @property
    def verbatim(self) -> bool:
        """True when the block could not be modelled and is written back as read."""
        return bool(self.body_lines)

    @staticmethod
    def _triple(line: str) -> tuple | None:
        """Three reals from a card line: whitespace-split, else fixed 20-column.

        Read with :func:`~HBMToolbox.DynaParser.core.field.parse_float`, not
        ``float``: the manual writes these columns as ``3D20.0``, and a Fortran D
        edit descriptor prints its exponent as ``D`` -- ``0.10000000000000D+01``,
        which ``float`` will not take.
        """
        tokens = formats.split_tokens(line)
        if len(tokens) != 3:
            tokens = [line[i:i + 20] for i in (0, 20, 40)]
        try:
            return tuple(parse_float(tok) for tok in tokens)
        except (ValueError, AttributeError):
            return None

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        data, blank_first = cls._titled(body_lines)
        if not data:
            return cls(name)
        # The manual makes the title required, but a deck without one must not
        # lose its positions: with every line a row and a blank line first, the
        # title is the blank one.
        if len(data) % 5 == 1:
            title, rows = data[0].rstrip(), data[1:]
        elif len(data) % 5 == 0 and blank_first:
            title, rows = "", data
        else:
            return cls(name, body_lines=body_lines)      # not the documented shape

        positions = []
        for start in range(0, len(rows), 5):
            label = formats.split_tokens(rows[start])
            values = [cls._triple(rows[start + i]) for i in range(1, 5)]
            if len(label) != 1 or any(v is None for v in values):
                return cls(name, body_lines=body_lines)  # keep what we cannot model
            try:
                positions.append(AssemblyPosition(int(label[0]), values[0], values[1:]))
            except ValueError:
                return cls(name, body_lines=body_lines)
        return cls(name, title, positions)

    def position_of(self, label: int) -> AssemblyPosition | None:
        """The :class:`AssemblyPosition` of assembly ``label``, or ``None``."""
        return next((p for p in self.positions if p.label == int(label)), None)

    def write(self):
        if self.verbatim:
            return [self.name, *self.body_lines]
        if not self.title and not self.positions:
            return [self.name]          # nothing to say; not even a blank title line
        lines = [self.name, self.title]
        for entry in self.positions:
            lines.append(_i10(entry.label))
            lines.append(_e20(entry.centroid))
            lines.extend(_e20(row) for row in entry.cosines)
        return lines
