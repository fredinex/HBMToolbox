"""A CSV (or text) file as a curve source, beside a binout.

:class:`CsvTree` offers a file of columns the way :class:`~HBMToolbox.Curves.tree.BinoutTree`
offers a binout: a root group, and one leaf per y column, in file order, with the first
column as x. The file is parsed whole when it is opened (:func:`parse_text`), so open it
in a worker thread. :func:`open_source` picks the source by the file's suffix.

**Format** (detected, nothing to configure):

* utf-8 (a BOM is fine), else latin-1; any line ends. Numbers may have a Fortran
  ``D`` exponent (``1.0D+03``).
* Blank lines and lines starting with ``#``, ``$``, ``%`` or ``//`` are ignored anywhere.
* The delimiter is the one of ``;``, tab, ``,`` and whitespace under which most of the
  cells are numbers (or empty); on a tie the one giving more columns, then in that
  order. A comma is a decimal comma only when it is not the delimiter (``1,5;2,5``,
  ``1,5 2,5``); ``1,5,2,5`` is four integers, and ``1,5`` alone two. No thousands
  separators. Quoted fields are read as the ``csv`` module does.
* The data block starts at the first row with a number in its first column and as
  many fields as most of the rows with numbers have. The header is the last row before
  it of that width; with two such rows and a second made of units (``kN;rad/s``, or
  anything short in brackets) it is the units: ``force`` + ``kN`` is ``force [kN]``.
  A comment line right above the data can be the header too (``# time force``).
  Without a header the columns are ``col 1``, ``col 2``, ... (the file's column).
  Duplicate names become ``force``, ``force (2)``.
* The first column is x, the others y. With one column x is the sample number
  (named ``sample``). A cell that is empty or not a number is a NaN gap in y; a row
  whose x is not a number is dropped; a short row is padded with NaN, a long one cut.
  x is not sorted or changed.
* No number in the first column is a ``ValueError``.

The x name (:attr:`CsvTree.x_name`) is the first column's; the sheet uses it as the
x label of a plot whose visible curves all share it, and ``time`` otherwise.
"""

from __future__ import annotations

import csv
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..malloc import trim
from .tree import GROUP, VARIABLE, Node

#: File suffixes read as CSV (lower case); anything else is taken for a binout.
CSV_SUFFIXES = (".csv", ".txt", ".tsv", ".dat")

_COMMENTS = ("#", "$", "%", "//")
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
#: The delimiters tried, in the order that breaks a tie.
_DELIMITERS = (";", "\t", ",", " ")
_UNITS_MAX = 8
#: What a units row is made of, alone or combined (``rad/s``, ``m/s^2``, ``kN*mm``).
_UNITS = frozenset("s ms us µs min h mm cm m km in ft kg g G mg lb N kN MN lbf Pa kPa MPa GPa "
                   "bar J kJ mJ W kW rad deg ° Hz kHz V mV A % - 1".split())


@dataclass
class CsvTable:
    """What a file holds: the column names (x first) and the numbers, row by column."""

    names: list[str]
    data: np.ndarray

    @property
    def x_name(self) -> str:
        return "sample" if len(self.names) == 1 else self.names[0]


def _number(text: str, decimal_comma: bool) -> float | None:
    text = text.strip()
    if decimal_comma:
        text = text.replace(",", ".")
    return float(text.replace("d", "e").replace("D", "e")) if _NUMBER.match(text) else None


def _split(line: str, delimiter: str) -> list[str]:
    if delimiter == " ":
        line = line.replace("\t", " ")
    try:
        row = next(csv.reader([line], delimiter=delimiter, skipinitialspace=True))
    except (csv.Error, StopIteration) as exc:
        raise ValueError(f"not a text file with columns: {exc}") from exc
    row = [f.strip() for f in row]
    if delimiter == " ":
        row = [f for f in row if f]
    return row


def _detect(lines: list[str]) -> str:
    best, best_score, best_total = _DELIMITERS[0], -1.0, 0
    for delimiter in _DELIMITERS:
        good = total = 0
        for line in lines[:400]:
            for field in _split(line, delimiter):
                total += 1
                good += (not field) or _number(field, delimiter != ",") is not None
        score = good / total if total else 0.0
        # ``0,1`` scores the same as one decimal number under ``;``: more columns win.
        if score > best_score + 1e-12 or (score > best_score - 1e-12 and total > best_total):
            best, best_score, best_total = delimiter, score, total
    return best


def _unit_like(field: str) -> bool:
    """A field that names a unit: known ones combined, or anything short in brackets."""
    if field[:1] in "[(" and field[-1:] in "])":
        return len(field) - 2 <= _UNITS_MAX
    return all(token in _UNITS for token in re.split(r"[/*·^]|\d", field) if token)


def _unique(names: list[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        candidate, n = name, 1
        while candidate in out:
            n += 1
            candidate = f"{name} ({n})"
        out.append(candidate)
    return out


def _plain_line(delimiter: str) -> re.Pattern:
    """A line of fields made of digits, signs, points and ``e`` alone: its fields are
    numbers by :data:`_NUMBER` exactly when ``float`` takes them (no ``d`` exponent,
    decimal comma, quotes, ``inf``, ``nan`` or ``1_000`` in it), and splitting it at the
    delimiter is what :func:`_split` does."""
    return re.compile(r"[0-9eE+\-.\s" + re.escape(delimiter) + "]*")


def _row_values(line: str, delimiter: str, cut: int, width: int, comma: bool,
                plain: re.Pattern) -> list[float]:
    """The numbers of a data row, padded or cut to *width*; NaN where a field is none.
    *cut*: drop the (empty) last field."""
    if plain.fullmatch(line):
        row = line.split() if delimiter == " " else [f.strip() for f in line.split(delimiter)]
        row = (row[:-1] if cut else row) + [""] * width
        try:
            return [float(f) if f else np.nan for f in row[:width]]
        except ValueError:                      # ``1e``, ``-`` ...: field by field
            pass
    row = _split(line, delimiter)
    row = ((row[:-1] if cut else row) + [""] * width)[:width]
    out = []
    for f in row:
        number = _number(f, comma)
        out.append(np.nan if number is None else number)
    return out


def _plain_block(lines: list[str], delimiter: str, cut: int, width: int,
                 plain: re.Pattern) -> np.ndarray | None:
    """The data rows *lines* as one array, converted at once -- or ``None`` where any of
    them needs :func:`_row_values` (a field that is not plain, a row of another width,
    an empty field, ``1e``): then nothing is taken from here.

    A measured file of numbers is this case, and one conversion of all its fields is
    about three times as quick as a row at a time."""
    if not lines or not all(plain.fullmatch(line) for line in lines):
        return None
    if delimiter == " ":
        rows = [line.split() for line in lines]
        if any(len(row) != width for row in rows):
            return None
        fields = [f for row in rows for f in row]
    else:
        if cut:
            if not all(line.endswith(delimiter) for line in lines):
                return None
            lines = [line[:-1] for line in lines]
        if any(line.count(delimiter) != width - 1 for line in lines):
            return None
        fields = delimiter.join(lines).split(delimiter)
    try:
        return np.array(fields, dtype=float).reshape(len(lines), width)
    except ValueError:                          # an empty or odd field: row by row
        return None


def parse_text(text: str) -> CsvTable:
    """Parse the text of a file (see the module's description); ``ValueError``
    when there is no number in it.

    The lines are split twice rather than held split: once for the shape of the file
    (widths, which rows have numbers), once for the data rows, straight into the array.
    A large file then needs about its own size beside the numbers, not ten times that."""
    return _parse_lines(*_text_lines(text))


def _text_lines(text: str) -> tuple[list[str], dict[int, str]]:
    """The non-blank, non-comment lines of *text*, stripped, and the comment line right
    above each line that has one (by line number)."""
    lines: list[str] = []
    comment_above: dict[int, str] = {}
    comment = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(_COMMENTS):
            comment = line
        elif line:
            if comment is not None:
                comment_above[len(lines)] = comment
            comment = None
            lines.append(line)
    return lines, comment_above


def _parse_lines(lines: list[str], comment_above: dict[int, str]) -> CsvTable:
    """:func:`parse_text` of the lines :func:`_text_lines` gave."""
    if not lines:
        raise ValueError("the file is empty (no data, only blank or comment lines)")
    delimiter = _detect(lines)
    comma = delimiter != ","

    def numeric(row) -> bool:
        return any(_number(f, comma) is not None for f in row)

    # The shape, one row at a time: (width, has a number, first field is a number).
    # A line of plain number characters is split as _row_values splits it (the same
    # fields as _split's, without a csv reader per line: most of a large file).
    plain = _plain_line(delimiter)
    shape = []
    trailing = True                             # a delimiter ends every line
    for line in lines:
        if plain.fullmatch(line):
            row = (line.split() if delimiter == " "
                   else [f.strip() for f in line.split(delimiter)])
        else:
            row = _split(line, delimiter)
        trailing = trailing and bool(row) and not row[-1]
        shape.append((len(row), numeric(row), bool(row) and _number(row[0], comma) is not None))
    cut = 1 if trailing else 0

    def split(i: int) -> list[str]:
        row = _split(lines[i], delimiter)
        return row[:-1] if cut else row

    if cut:                                     # the empty last field is no number
        shape = [(n - 1, has, first and n > 1) for n, has, first in shape]
    widths = [n for n, has, _first in shape if has]
    start = None
    if widths:
        # the usual width of the rows with numbers (the first one on a tie). The row
        # needs its x: a preamble such as ``Date: 2024;12`` has a number but no x.
        usual = max(dict.fromkeys(widths), key=widths.count)
        start = next((i for i, (n, _has, first) in enumerate(shape)
                      if n == usual and first), None)
    if start is None:
        raise ValueError("no numbers in the file's first column: it has no data rows "
                         "(a header alone, or not a table of numbers)")
    width = shape[start][0]
    names = [f"col {i + 1}" for i in range(width)]
    before = sum(1 for n, _has, _first in shape[:start] if n == width)
    head = split(start - 1) if start >= 1 and shape[start - 1][0] == width else None
    if head is not None and not numeric(head):
        names = [h or f"col {i + 1}" for i, h in enumerate(head)]
        prior = split(start - 2) if start >= 2 and shape[start - 2][0] == width else None
        if (prior is not None and not numeric(prior) and before >= 2
                and all(_unit_like(f) for f in head)):
            units = [f.strip("[]() ") for f in head]
            names = [f"{p} [{u}]" if u and p else (p or f"col {i + 1}")
                     for i, (p, u) in enumerate(zip(prior, units, strict=True))]
    elif head is None and start in comment_above:
        above = _split(comment_above[start].lstrip("#$%/ \t"), delimiter)
        above = above[:-1] if above and not above[-1] else above
        if len(above) == width and not numeric(above):
            names = [h or f"col {i + 1}" for i, h in enumerate(above)]
    data = _plain_block(lines[start:], delimiter, cut, width, plain)
    if data is None:
        data = np.empty((len(lines) - start, width), dtype=float)
        for k, line in enumerate(lines[start:]):
            data[k] = _row_values(line, delimiter, cut, width, comma, plain)
    if width == 1:
        data = np.column_stack([np.arange(len(data), dtype=float), data[:, 0]])
        names = ["sample", names[0]]
    else:
        data = data[np.isfinite(data[:, 0])]
    return CsvTable(_unique(names) if width > 1 else names, data)


def read_text(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


class CsvTree:
    """A parsed CSV file with the interface of :class:`~HBMToolbox.Curves.tree.BinoutTree`."""

    #: What "all" of the tree's curves are called in the window's menu.
    bulk_noun = "columns"
    #: A measurement file is test data (the window can say it is a simulation export).
    default_kind = "test"

    def __init__(self, table: CsvTable, path: str = "") -> None:
        self.table = table
        self.path = path
        self._lock = threading.Lock()
        self._shared_x: dict[int, np.ndarray] = {}
        self.root = Node(GROUP, self.name, ())
        # an export of curves with different x: ``x: a, a, x: b, b`` --
        # each column takes the x column before it, not the file's first
        names = table.names
        self.paired = len(names) > 2 and names[0].startswith(PAIR_X) and any(
            n.startswith(PAIR_X) for n in names[2:])
        self._x_column: dict[tuple[str, ...], int] = {}
        x_column, kept = 0, []
        for i, name in enumerate(names[1:], start=1):
            if self.paired and name.startswith(PAIR_X):
                x_column = i
                continue
            kept.append((name, i, x_column))
        self._columns = [Node(VARIABLE, n, (n,), None, components=1) for n, _i, _x in kept]
        self._data_column = {(n,): i for n, i, _x in kept}
        self._x_column = {(n,): x for n, _i, x in kept}
        self._index = {n.path: i for i, n in enumerate(self._columns)}

    @classmethod
    def open(cls, path: str | Path) -> CsvTree:
        # The text goes before the numbers come: it is let go when its lines are made.
        lines, comments = _text_lines(read_text(path))
        try:
            table = _parse_lines(lines, comments)
        finally:
            del lines
            trim()                              # the lines' memory: back to the system
        return cls(table, str(path))

    def close(self) -> None:
        pass

    def __enter__(self) -> CsvTree:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def name(self) -> str:
        p = Path(self.path)
        return p.stem or p.name

    @property
    def x_name(self) -> str:
        return "time" if self.paired else self.table.x_name

    def kind_of(self, path: tuple[str, ...]) -> str:
        return GROUP if not path else VARIABLE

    def children(self, node: Node, text: str = "") -> list[Node]:
        if node.kind != GROUP:
            return []
        if text.strip():
            hits = {n.path for n in self.matching(text)[0]}
            return [n for n in self._columns if n.path in hits]
        return list(self._columns)

    def matching(self, text: str) -> tuple[list[Node], bool]:
        words = text.lower().split()
        return [n for n in self._columns if all(w in n.label.lower() for w in words)], False

    def entity_label(self, path: tuple[str, ...], entity: int | None) -> str:
        return ""

    def entity_key(self, path: tuple[str, ...], entity: int | None) -> str | None:
        return None

    def find_entity(self, path: tuple[str, ...], key: str | None) -> int | None:
        return None

    def find_same(self, path: tuple[str, ...], key: str | None
                  ) -> tuple[tuple[str, ...], int | None] | None:
        """The column called like the one at *path* in another source, ``(path, None)``, or
        ``None`` if this file has no such column."""
        return (tuple(path), None) if tuple(path) in self._index else None

    def _column(self, path) -> int:
        try:
            return self._data_column[tuple(path)]
        except KeyError:
            raise KeyError(f"no column {'/'.join(path)!r}") from None

    def read_curve(self, path: tuple[str, ...], entity: int | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
        column = self._column(path)
        x_column = self._x_column[tuple(path)]
        x = self._x(x_column)
        y = self.table.data[:, column]
        if len(x) != len(y):                     # a pair's padding rows left out
            y = y[~np.isnan(self.table.data[:, x_column])]
        return x, y.copy()

    def _x(self, column: int = 0) -> np.ndarray:
        """The x column, one read-only copy for all curves: the curves of a long
        measurement would hold one each (100 columns of 200000 rows: 160 MB). An x
        column of a pair (:attr:`paired`) leaves out the empty rows that pad it."""
        with self._lock:
            if column not in self._shared_x:
                x = self.table.data[:, column]
                x = x[~np.isnan(x)] if self.paired else x.copy()
                x.flags.writeable = False
                self._shared_x[column] = x
            return self._shared_x[column]

    def read_all(self, path: tuple[str, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
        """``(x, y)`` with every y column; *path* is not used."""
        data = self.table.data
        return data[:, 0].copy(), data[:, 1:].copy()

    def bulk(self, node: Node):
        """What a "plot all" of *node* reads: ``(read path, [(path, entity), ...])``,
        or ``None`` when *node* is not one of several curves."""
        if node.kind == VARIABLE and len(self._columns) > 1:
            # pairs have no one x: read column by column
            return (None if self.paired else ()), [(c.path, None) for c in self._columns]
        return None


#: The header of an x column of an export of curves with different x.
PAIR_X = "x: "


def is_csv(path: str | Path) -> bool:
    return Path(str(path)).suffix.lower() in CSV_SUFFIXES


def open_source(path: str | Path):
    """A :class:`CsvTree` for ``.csv`` / ``.txt``, else a binout's :class:`BinoutTree`."""
    if is_csv(path):
        return CsvTree.open(path)
    from .tree import BinoutTree

    return BinoutTree.open(path)
