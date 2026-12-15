"""Columnar (numpy-backed) card body for high-cardinality keywords.

For bulk keywords such as ``*NODE`` and ``*ELEMENT_*`` a deck may hold millions
of rows. Storing one Python object per row is prohibitively heavy, so a
:class:`TableBody` keeps each field as a typed numpy array instead. The same
:class:`~HBMToolbox.DynaParser.core.field.Field` layout that drives the scalar
:class:`~HBMToolbox.DynaParser.core.card.Card` drives the columnar path here.

Columns that contain a parameter reference (``&name``) fall back to an
``object`` array so the reference is preserved; the common all-numeric case
stays a compact ``int64`` / ``float64`` array.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

from .. import _backend
from ..io import formats
from .field import Field, parse_float

#: When set (any non-empty value), :meth:`TableBody.write` prints, for each large
#: table, whether it took the Rust fast path or fell back to the slow numpy path
#: (and why), plus how long it took. A diagnostic for chasing slow writes.
_WRITE_DEBUG = os.environ.get("DYNAPARSER_WRITE_DEBUG")
#: only report tables at least this big (small tables are noise / never the cost)
_WRITE_DEBUG_MIN_ROWS = 10_000


def _rust_reject_reason(fields: list[Field], body: TableBody) -> str:
    """Why the Rust fast path was skipped for this table (diagnostics only)."""
    if _backend.active() != "rust":
        return f"backend is {_backend.active()!r}, not 'rust'"
    if _backend.rust_module() is None:
        return "rust module not importable"
    for field in fields:
        col = body.columns[field.name]
        if field.ftype is int and col.dtype == np.int64:
            continue
        if field.ftype is float and col.dtype == np.float64:
            continue
        return (f"field {field.name!r} ({field.ftype.__name__}) has dtype "
                f"{col.dtype} -> numpy/object path")
    return "unknown (rust call returned None)"


def _check_column(col: np.ndarray, field: Field) -> None:
    """Raise if a numeric column holds a value its column cannot represent.

    Both failures write a deck that reports success and is then misread -- an
    over-wide integer shifts every following field of the line, and a ``nan`` /
    ``inf`` coordinate is read straight back as a number (LS-DYNA accepts
    neither). The scalar :class:`~HBMToolbox.DynaParser.core.field.Field` path
    catches them per value in
    :func:`~HBMToolbox.DynaParser.io.formats.format_fixed`; a bulk table is
    checked here in one vectorised pass, before either the numpy or the Rust
    formatter runs. Non-numeric (object / parameter) columns are left to the
    per-value path.

    Raises
    ------
    ~HBMToolbox.DynaParser.io.formats.FieldWriteError
        Naming the field and the first offending row.
    """
    if col.size == 0:
        return
    width = field.width
    if np.issubdtype(col.dtype, np.integer):
        # Bounds, not text: "-9999999" is the widest 8-column integer. Clamped to
        # the dtype so a wide field (LONG format) cannot overflow the comparison.
        info = np.iinfo(col.dtype)
        hi = min(10 ** width - 1, int(info.max))
        lo = max(-(10 ** (width - 1) - 1), int(info.min))
        if hi == info.max and lo == info.min:
            return                       # column cannot hold anything too wide
        if int(col.max()) > hi or int(col.min()) < lo:
            row = int(np.flatnonzero((col > hi) | (col < lo))[0])
            formats.check_int_width(int(col[row]), width, field.name, row)
    elif np.issubdtype(col.dtype, np.floating):
        if not np.isfinite(col).all():
            row = int(np.flatnonzero(~np.isfinite(col))[0])
            formats.check_finite(float(col[row]), width, field.name, row)


def _format_column(col: np.ndarray, field: Field) -> np.ndarray:
    """Format a whole column to a right-justified fixed-width string array.

    Numeric columns are formatted by numpy in C; floats whose shortest repr
    overruns the field width are re-fitted per cell (matching
    :func:`~HBMToolbox.DynaParser.io.formats.fit_float`). Object columns (e.g. parameter
    references) fall back to the scalar :meth:`Field.format`.
    """
    width = field.width
    if np.issubdtype(col.dtype, np.integer):
        _check_column(col, field)
        return np.char.rjust(col.astype("U"), width)
    if np.issubdtype(col.dtype, np.floating):
        _check_column(col, field)
        text = col.astype("U")  # numpy uses the same shortest repr as fit_float
        overruns = np.char.str_len(text) > width
        if overruns.any():
            out = text.tolist()
            for i in np.nonzero(overruns)[0]:
                out[i] = formats.fit_float(float(col[i]), width, field.name)
            text = np.array(out, dtype="U")
        return np.char.rjust(text, width)
    out = []
    for row, value in enumerate(col):
        try:
            out.append(field.format(value, width))
        except formats.FieldWriteError as exc:
            exc.row = row                # the per-value path cannot know it
            raise
    return np.array(out, dtype="U")


def _uncommented(raw: list[str]) -> list[str]:
    """Strip a numeric column's cells, cutting any inline ``$`` comment.

    Only reached once numpy's own conversion has failed, so the scan for ``$``
    costs nothing on a clean column (see :func:`_convert`).
    """
    stripped = [s.strip() for s in raw]
    if any("$" in s for s in stripped):
        stripped = [formats.strip_comment(s).strip() for s in stripped]
    return stripped


def _convert(raw: list[str], field: Field) -> np.ndarray:
    """Convert a column of raw field strings to a typed numpy array.

    The common all-numeric, fully-populated column is converted by numpy in C
    (numpy parses whitespace-padded tokens directly). Columns with blanks,
    parameter references (``&name``) or Fortran exponents fall back to a
    per-cell Python path.

    ``int``, ``float`` and ``str`` columns are handled; any other field type
    raises rather than falling through (see the ``number`` note at the end).
    """
    if field.ftype is int:
        try:
            return np.array(raw, dtype=np.int64)
        except (ValueError, OverflowError):
            pass
        stripped = _uncommented(raw)
        if any("&" in s for s in stripped):
            return np.array([field.parse(s) for s in raw], dtype=object)
        default = int(field.default or 0)
        try:
            return np.array([int(s) if s else default for s in stripped], dtype=np.int64)
        except ValueError:
            # An integer column written in float form ("0.0") or with a Fortran
            # exponent: read it through the float parser and truncate, exactly as
            # the scalar Field.parse (and the Rust backend) do. Without this the
            # Python backend rejects a deck the Rust one accepts.
            return np.array([int(parse_float(s)) if s else default for s in stripped],
                            dtype=np.int64)
    if field.ftype is float:
        try:
            return np.array(raw, dtype=np.float64)
        except (ValueError, OverflowError):
            pass
        stripped = _uncommented(raw)
        if any("&" in s for s in stripped):
            return np.array([field.parse(s) for s in raw], dtype=object)
        default = float(field.default or 0.0)
        try:
            return np.array([float(s) if s else default for s in stripped], dtype=np.float64)
        except ValueError:
            return np.array([parse_float(s) if s else default for s in stripped],
                            dtype=np.float64)
    if field.ftype is str:
        return np.array([s.strip() for s in raw], dtype=object)
    # Anything else -- today that means a ``number`` column (int *or* real,
    # resolved per token by Field.parse) -- has no bulk conversion here. It used
    # to fall through to the line above and come back as an object column of raw
    # *strings*: typed as text, compared as text, arithmetic on it a TypeError at
    # some distance from here, and the value silently different from what the
    # scalar Card path yields for the same column. No ``number`` field sits on a
    # bulk-table path today (they are all on scalar Card keywords -- materials,
    # control, section, database), so this is a gap to close if one ever is, not a
    # value to guess at: a column type this cannot read says so.
    raise NotImplementedError(
        f"column {field.name!r}: a {getattr(field.ftype, '__name__', field.ftype)} "
        "column is not supported on the bulk-table path (int / float / str only)")


def _rust_layout(fields: list[Field]):
    """Field offsets/widths/is_int for the Rust parser, or ``None`` to defer.

    Defers (``None``) unless every field is a plain int/float column with a zero
    default -- i.e. the clean bulk case (``*NODE`` / ``*ELEMENT_*``). String /
    ``number`` / parameter columns and non-zero defaults stay on the Python path.
    """
    offsets: list[int] = []
    widths: list[int] = []
    is_int: list[bool] = []
    start = 0
    for field in fields:
        if field.ftype is int:
            is_int.append(True)
        elif field.ftype is float:
            is_int.append(False)
        else:
            return None
        if field.default:            # non-zero default -> Python (Rust uses 0/0.0)
            return None
        offsets.append(start)
        widths.append(field.width)
        start += field.width
    return offsets, widths, is_int


def as_lines(body: list[str] | bytes | bytearray, count: int | None = None) -> list[str]:
    """Decode a Rust block body (raw bytes) to ``list[str]``; pass lists through.

    ``count`` is the body's line count from :func:`scan_blocks` (it disambiguates
    an empty body ``[]`` from a single blank line ``[""]``, which both encode as
    empty bytes). For a list input ``body`` is returned unchanged.
    """
    if isinstance(body, (bytes, bytearray)):
        if not body:
            return [] if count == 0 else [""]
        return bytes(body).decode("utf-8").split("\n")
    return body


def _rust_parse_block(fields: list[Field], body: list[str] | bytes | bytearray):
    """Filter + free-detect + fixed-parse a block via Rust, or ``None`` to defer.

    Hands the RAW block body to Rust, which drops comment/blank lines, detects
    free format and parses the clean numeric case in one pass -- so the Python
    comment filter and per-line free-format scan are skipped entirely on the hot
    path. ``body`` is the raw bytes from :func:`scan_blocks` (the fast read path,
    no Python ``str`` per line) or a ``list[str]`` (joined + encoded here).
    Returns the column dict (numpy arrays) on success, else ``None`` so the caller
    runs the Python path (Rust returns that for free format or any non-numeric
    cell). Only used when the active backend is ``"rust"``.

    The arrays come straight back from Rust, which allocated them: each column
    is written once, into the array this keeps. It used to arrive as ``bytes``
    and be read back with ``np.frombuffer(...).copy()``, which meant the block
    existed three times over -- as Rust's buffer, as the ``bytes``, and as the
    array -- for data that was already in the right layout. Their memory belongs
    to Rust and is freed with them; they are writable but cannot be resized in
    place, which nothing here does.
    """
    if _backend.active() != "rust":
        return None
    rust = _backend.rust_module()
    if rust is None:
        return None
    layout = _rust_layout(fields)
    if layout is None:
        return None
    offsets, widths, is_int = layout
    if isinstance(body, (bytes, bytearray)):
        blob = bytes(body)           # already the Rust scan's raw block bytes
    else:
        try:
            blob = "\n".join(body).encode("latin-1")
        except UnicodeEncodeError:
            return None
    status, raw = rust.parse_block(blob, offsets, widths, is_int)
    if status != 0:                  # 1 = free format, 2 = non-numeric -> Python
        return None
    return {field.name: column for field, column in zip(fields, raw, strict=True)}


def _rust_columns(fields: list[Field], body: TableBody):
    """``(columns, widths, is_float)`` for the Rust formatter, or ``None``.

    ``None`` -- so the caller runs the numpy path -- unless the active backend is
    ``"rust"``, the table is non-empty and every selected field is a plain
    ``int64`` / ``float64`` column (``object``/parameter columns stay on numpy).

    The columns are handed over as the arrays themselves. Rust borrows them
    read-only for the length of the call, so nothing is copied: a human model's
    ``*ELEMENT_SOLID`` is hundreds of megabytes of int64, and serialising that
    to ``bytes`` allocated all of it twice -- once here and once again as PyO3
    read the bytes back into a ``Vec`` -- for data that was already contiguous
    and in the right layout. ``ascontiguousarray`` stays: it is a no-op for a
    column that is already contiguous, which is the usual case, and a copy for
    the one that is not, which is what makes the borrow on the Rust side legal.
    """
    if _backend.active() != "rust" or body._n == 0:
        return None
    if _backend.rust_module() is None:
        return None
    columns = []
    widths = []
    is_float = []
    for field in fields:
        col = body.columns[field.name]
        if field.ftype is int and col.dtype == np.int64:
            is_float.append(False)
        elif field.ftype is float and col.dtype == np.float64:
            is_float.append(True)
        else:                        # object/parameter or mismatched dtype -> numpy
            return None
        _check_column(col, field)    # Rust formats blind; refuse a corrupt deck here
        columns.append(np.ascontiguousarray(col))
        widths.append(field.width)
    return columns, widths, is_float


def _rust_format_text(fields: list[Field], body: TableBody):
    """The table's card lines as ONE newline-joined string via Rust, or ``None``.

    The same formatting :func:`_rust_format_rows` does, minus a Python string per
    row: for a human model's ``*ELEMENT_SOLID`` those 1.7M allocations cost more
    than the formatting, and they happen with the GIL held -- which is what froze
    the viewer while a save ran on a worker thread. The writer joins the lines
    anyway (see io.writer._render).
    """
    prepared = _rust_columns(fields, body)
    if prepared is None:
        return None
    rust = _backend.rust_module()
    if not hasattr(rust, "format_table_text"):   # older compiled backend
        return None
    try:
        return rust.format_table_text(*prepared)
    except Exception:                # noqa: BLE001 -- never let a Rust hiccup break write
        return None


def _rust_format_rows(fields: list[Field], body: TableBody):
    """Format a fixed int/float table to card lines via Rust, or ``None``.

    Defers (``None``) -- so the caller runs the numpy path -- unless the active
    backend is ``"rust"``, the table is non-empty and every selected field is a
    plain ``int64`` / ``float64`` column (``object``/parameter columns stay on
    numpy). Rust reproduces the numpy formatting byte-for-byte: ints are
    unambiguous and floats reproduce ``repr`` + ``fit_float``'s ``%g`` (see
    rust/src/lib.rs, verified against numpy across millions of values). A Rust
    failure falls back to the numpy path.
    """
    prepared = _rust_columns(fields, body)
    if prepared is None:
        return None
    try:
        return _backend.rust_module().format_table_rows(*prepared)
    except Exception:                # noqa: BLE001 -- never let a Rust hiccup break write
        return None


class TableBody:
    """A set of equal-length typed columns parsed from repeating card lines.

    Examples
    --------
    >>> from HBMToolbox.DynaParser.core.field import Field
    >>> fields = [Field("nid", int, 8), Field("x", float, 8)]
    >>> body = TableBody.parse(fields, ["       1     1.5", "       2     2.5"])
    >>> len(body)
    2
    >>> body.column("nid").tolist()
    [1, 2]
    >>> body.write()
    ['       1     1.5', '       2     2.5']
    """

    def __init__(self, fields: list[Field], columns: dict[str, np.ndarray], n: int) -> None:
        self.fields = list(fields)
        self.columns = columns
        self._n = n

    def __len__(self) -> int:
        return self._n

    def column(self, name: str) -> np.ndarray:
        """Return the column array for ``name``."""
        return self.columns[name]

    @classmethod
    def from_columns(cls, fields: list[Field],
                     columns: dict[str, object]) -> TableBody:
        """Build a body from per-field column sequences (for decks built from scratch).

        ``columns`` maps a field name to a sequence (list or numpy array) of
        values. Each sequence is converted to a typed numpy array following its
        field's type (``int`` -> ``int64``, ``float`` -> ``float64``, else an
        ``object`` array, unless an object array is passed through as-is for
        parameter references). All supplied columns must be the same length;
        fields with no column are filled with their default. Prefer this over the
        low-level ``TableBody(...)`` constructor, which trusts its inputs blindly.

        Examples
        --------
        >>> from HBMToolbox.DynaParser.core.field import Field
        >>> fields = [Field("nid", int, 8), Field("x", float, 16)]
        >>> body = TableBody.from_columns(fields, {"nid": [1, 2], "x": [1.5, 2.5]})
        >>> body.column("nid").tolist()
        [1, 2]
        """
        by_name = {field.name: field for field in fields}
        arrays: dict[str, np.ndarray] = {}
        n: int | None = None
        for name, values in columns.items():
            arr = np.asarray(values)
            field = by_name.get(name)
            if field is not None and arr.dtype != object:
                if field.ftype is int:
                    arr = arr.astype(np.int64)
                elif field.ftype is float:
                    arr = arr.astype(np.float64)
            if n is None:
                n = len(arr)
            elif len(arr) != n:
                raise ValueError(
                    f"from_columns: column {name!r} has length {len(arr)}, "
                    f"expected {n}")
            arrays[name] = arr
        if n is None:
            raise ValueError("from_columns: no columns given")

        for field in fields:
            if field.name in arrays:
                continue
            if field.ftype is int:
                arrays[field.name] = np.full(n, int(field.default or 0), dtype=np.int64)
            elif field.ftype is float:
                arrays[field.name] = np.full(n, float(field.default or 0.0), dtype=np.float64)
            else:
                arrays[field.name] = np.array([field.default or ""] * n, dtype=object)
        return cls(fields, arrays, n)

    def appended(self, columns: dict[str, object]) -> TableBody:
        """Return a new body with ``columns`` appended -- ONE concatenate per column.

        ``columns`` maps a field name to the sequence of values to add; every
        supplied sequence must be the same length, and fields left out are filled
        with their default. Each column is grown in a single
        :func:`numpy.concatenate`, so appending *k* rows costs one copy of the
        table rather than *k* of them.

        Prefer this over calling a per-row helper in a loop: ``np.append`` copies
        the whole column every call, which makes such a loop quadratic in the
        number of rows (seconds rather than milliseconds once the table reaches
        tens of thousands of rows).

        Examples
        --------
        >>> from HBMToolbox.DynaParser.core.field import Field
        >>> fields = [Field("nid", int, 8), Field("x", float, 16)]
        >>> body = TableBody.from_columns(fields, {"nid": [1], "x": [1.5]})
        >>> body.appended({"nid": [2, 3], "x": [2.5, 3.5]}).column("nid").tolist()
        [1, 2, 3]
        """
        if not columns:
            return self
        extra = TableBody.from_columns(self.fields, columns)
        if extra._n == 0:
            return self
        merged = {f.name: np.concatenate([self.columns[f.name], extra.columns[f.name]])
                  for f in self.fields}
        return TableBody(self.fields, merged, self._n + extra._n)

    @classmethod
    def parse(cls, fields: list[Field], lines: list[str] | bytes | bytearray,
              free: bool | None = None) -> TableBody:
        """Parse repeating card lines into columns (ignoring comments/blanks).

        ``lines`` is a ``list[str]`` or, on the Rust read path, the raw block
        bytes from :func:`scan_blocks` (handed straight to Rust, decoded here only
        if the Rust path defers).
        """
        # Rust fast path (backend=rust, free auto-detect): filter + free-detect +
        # parse in one pass, skipping the Python per-line scans below.
        if free is None:
            columns = _rust_parse_block(fields, lines)
            if columns is not None:
                return cls(fields, columns, len(next(iter(columns.values()))) if columns else 0)

        lines = as_lines(lines)      # Rust deferred (or Python backend): need str lines
        # Comment lines are dropped; a comment written *after* a row's fields is
        # cut off the line, since it would otherwise spill into the next columns
        # (a table row is all data -- no titles here).
        data = [formats.strip_comment(ln) if "$" in ln else ln
                for ln in lines if ln.strip() and not ln.lstrip().startswith("$")]
        if free is None:
            free = bool(data) and any(formats.is_free_format(ln) for ln in data)

        columns: dict[str, np.ndarray] = {}
        if free:
            rows = [formats.split_free(ln) for ln in data]
            for index, field in enumerate(fields):
                raw = [row[index] if index < len(row) else "" for row in rows]
                columns[field.name] = _convert(raw, field)
        else:
            start = 0
            for field in fields:
                width = field.width  # hoisted: constant per field, avoid per-row lookup
                raw = [ln[start:start + width] for ln in data]
                columns[field.name] = _convert(raw, field)
                start += width
        return cls(fields, columns, len(data))

    def write_text(self, fields: list[Field] | None = None) -> str | None:
        r"""The card lines as ONE newline-joined string, or ``None`` if unavailable.

        Only the Rust fixed-format path can build it (see
        :func:`_rust_format_text`); everything else -- free format, parameter
        columns, the numpy fallback -- returns ``None``, and the caller falls back
        to :meth:`write`. Byte-for-byte ``"\n".join(self.write(fields))``.
        """
        from .card import tracing

        if tracing() is not None:           # noted row by row in write
            return None
        fields = self.fields if fields is None else fields
        return _rust_format_text(fields, self)

    def write(self, fields: list[Field] | None = None, free: bool = False) -> list[str]:
        """Render the columns back to card lines."""
        from .card import tracing

        lines = self._write(fields, free)
        trace = tracing()
        if trace is not None:
            row_fields = self.fields if fields is None else fields
            trace.extend((line, row_fields) for line in lines)
        return lines

    def _write(self, fields: list[Field] | None, free: bool) -> list[str]:
        fields = self.fields if fields is None else fields
        if self._n == 0:                    # empty table -> no data lines
            return []
        if free:
            return [",".join(
                field.format(self.columns[field.name][i]).strip() for field in fields)
                for i in range(self._n)]
        debug = _WRITE_DEBUG and self._n >= _WRITE_DEBUG_MIN_ROWS
        t0 = time.perf_counter() if debug else 0.0
        # Rust fast path: a fixed int/float table (the *NODE / *ELEMENT_* bulk
        # write) is formatted byte-identically in Rust, skipping the numpy
        # astype/rjust/add chain (repr + fit_float reproduced; see _rust_format_rows).
        rows = _rust_format_rows(fields, self)
        if rows is not None:
            if debug:
                print(f"[write-debug] {self._n:>10,} rows  rust    "
                      f"{time.perf_counter() - t0:6.2f}s", file=sys.stderr)
            return rows
        if debug:
            reason = _rust_reject_reason(fields, self)
        # Fixed format: format each column once (vectorised) then concatenate.
        cols = [_format_column(self.columns[field.name], field) for field in fields]
        if not cols:
            return ["" for _ in range(self._n)]
        out = cols[0]
        for col in cols[1:]:
            out = np.char.add(out, col)
        result = np.char.rstrip(out).tolist()
        if debug:
            print(f"[write-debug] {self._n:>10,} rows  numpy   "
                  f"{time.perf_counter() - t0:6.2f}s  ({reason})", file=sys.stderr)
        return result
