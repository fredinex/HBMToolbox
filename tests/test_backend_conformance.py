"""Conformance: the Rust parser backend yields the SAME Deck as Python.

The gate that earns the Rust default: for every keyfile in
the corpus, reading under ``backend="rust:strict"`` must produce a Deck whose
``write_string()`` is byte-identical to the Python read, and the bulk arrays must
be equal element-by-element. Skipped entirely when the Rust extension is absent.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser import _backend
from HBMToolbox.DynaParser.io import formats
from HBMToolbox.DynaParser.keywords.node import NodeKeyword

DATA = Path(__file__).parent / "data"
CASES = sorted(DATA.rglob("*.k"))

pytestmark = pytest.mark.skipif(
    not DynaParser.rust_available(), reason="Rust backend not built (run rust/build.sh)")


def _bulk_arrays_equal(dp: DynaParser.Deck, dr: DynaParser.Deck) -> None:
    """Every *NODE/*ELEMENT_* block's columns must match between backends."""
    for name in ("*NODE", "*ELEMENT_SOLID", "*ELEMENT_SHELL"):
        py_blocks, rs_blocks = dp.filter(name), dr.filter(name)
        assert len(py_blocks) == len(rs_blocks)
        for a, b in zip(py_blocks, rs_blocks, strict=True):
            if not hasattr(a, "table"):
                continue          # prefix match caught a non-columnar kw (*NODE_TRANSFORM)
            for field in a.table.fields:
                assert np.array_equal(a.table.column(field.name),
                                      b.table.column(field.name)), f"{name}.{field.name}"
            if isinstance(a, NodeKeyword):
                assert a.coordinates.dtype == b.coordinates.dtype == np.float64
                assert a.ids.dtype == b.ids.dtype == np.int64


@pytest.mark.parametrize("path", CASES, ids=lambda p: str(p.relative_to(DATA)))
def test_rust_read_matches_python(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    dp = DynaParser.read_string(text, backend="python")
    dr = DynaParser.read_string(text, backend="rust:strict")
    with _backend.use("python"):
        assert dr.write_string() == dp.write_string()
    _bulk_arrays_equal(dp, dr)


@pytest.mark.parametrize("path", CASES, ids=lambda p: str(p.relative_to(DATA)))
def test_rust_write_matches_numpy(path: Path) -> None:
    # The Rust integer writer (all-int *ELEMENT_* tables) must be byte-identical
    # to the numpy formatter. Drive the SAME deck through both write backends.
    deck = DynaParser.read_string(path.read_text(encoding="utf-8"), backend="python")
    with _backend.use("python"):
        numpy_out = deck.write_string()
    with _backend.use("rust:strict"):
        rust_out = deck.write_string()
    assert rust_out == numpy_out


@pytest.mark.parametrize("path", CASES, ids=lambda p: str(p.relative_to(DATA)))
def test_bulk_write_path_matches_rendering_the_rows_singly(path: Path,
                                                           monkeypatch) -> None:
    """The writer hands bulk blocks over as one string; it must change nothing.

    ``write_body_text`` exists so a million-row ``*ELEMENT_SOLID`` is not turned
    into a million Python strings (which happens with the GIL held, freezing a
    GUI while a save runs). Disabling the hook must produce the same bytes.
    """
    from HBMToolbox.DynaParser.keywords.element import _ElementKeyword

    deck = DynaParser.read_string(path.read_text(encoding="utf-8"), backend="python")
    with _backend.use("rust:strict"):
        bulk = deck.write_string()
        # write_body_text formats at the field's *effective* width, so it has to
        # be asked under the same LONG-format context the writer establishes --
        # outside it a LONG deck's ids are formatted into half-width columns.
        with formats.long_format() if deck.long else contextlib.nullcontext():
            used = [kw for kw in deck.keywords
                    if isinstance(kw, (NodeKeyword, _ElementKeyword))
                    and kw.write_body_text() is not None]
        for cls in (NodeKeyword, _ElementKeyword):
            monkeypatch.setattr(cls, "write_body_text", lambda self: None)
        assert deck.write_string() == bulk
    if any(len(kw.table) for kw in deck.keywords
           if isinstance(kw, (NodeKeyword, _ElementKeyword))):
        assert used, "no bulk block took the one-string path"


def test_bulk_write_text_equals_the_row_list() -> None:
    text = "\n".join(["*KEYWORD", "*NODE"]
                     + [f"{i:8d}{i * 1.5:16.1f}{-i:16.1f}{1e-7:16g}" for i in range(1, 40)]
                     + ["*END", ""])
    deck = DynaParser.read_string(text, backend="python")
    kw = next(k for k in deck.keywords if isinstance(k, NodeKeyword))
    with _backend.use("rust:strict"):
        assert kw.write_body_text() == "\n".join(kw.write()[1:])
    with _backend.use("python"):
        assert kw.write_body_text() is None          # numpy path: no fast form


def test_rust_write_negatives_match_numpy() -> None:
    # Values that fill their field exactly, negatives included (the sign counts
    # toward the width), must format identically under both backends.
    from HBMToolbox.DynaParser.core.field import Field
    from HBMToolbox.DynaParser.core.table import TableBody

    fields = [Field("a", int, 8), Field("b", int, 8), Field("c", int, 8)]
    body = TableBody.from_columns(fields, {
        "a": np.array([1, -5, 12345678, -1234567, 0], dtype=np.int64),
        "b": np.array([-1, 99999999, 2, -2, 0], dtype=np.int64),
        "c": np.array([7, 8, -9, 10, 0], dtype=np.int64),
    })
    with _backend.use("python"):
        numpy_out = body.write(fields)
    with _backend.use("rust:strict"):
        rust_out = body.write(fields)
    assert rust_out == numpy_out
    assert all(len(line) == 24 for line in rust_out)


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
def test_int_wider_than_its_field_is_refused_by_both_backends(backend: str) -> None:
    # An over-wide id shifts every following column of the line, so neither
    # writer may emit it -- the deck would report success and be misread.
    from HBMToolbox.DynaParser.core.field import Field
    from HBMToolbox.DynaParser.core.table import TableBody

    fields = [Field("nid", int, 8), Field("x", float, 16)]
    body = TableBody.from_columns(fields, {
        "nid": np.array([1, 123456789], dtype=np.int64),
        "x": np.array([0.0, 1.0], dtype=np.float64),
    })
    with _backend.use(backend), pytest.raises(formats.FieldOverflowError) as excinfo:
        body.write(fields)
    assert excinfo.value.field == "nid"
    assert excinfo.value.row == 1


def test_rust_large_node_block_matches_python() -> None:
    # exercises the Rust bulk path on many rows (and the tc/rc default-0 columns)
    n = 50_000
    lines = ["*KEYWORD", "*NODE"]
    lines += [f"{i:8d}{i * 0.5:16.6f}{i * -0.25:16.6f}{i + 0.125:16.6f}"
              for i in range(1, n + 1)]
    lines.append("*END")
    text = "\n".join(lines) + "\n"
    dp = DynaParser.read_string(text, backend="python")
    dr = DynaParser.read_string(text, backend="rust:strict")
    assert dr.write_string() == dp.write_string()
    assert np.array_equal(dp.filter("*NODE")[0].coordinates,
                          dr.filter("*NODE")[0].coordinates)


@pytest.mark.parametrize("text", [
    "*KEYWORD\n*FOOBAR\n*END\n",                       # unsupported, empty body []
    "*KEYWORD\n*FOOBAR\n\n*END\n",                     # unsupported, single blank [""]
    "*KEYWORD\n*FOOBAR\n\n\n\n*END\n",                 # several blank lines
    "*KEYWORD\n*FOOBAR_OPT\nsome text\nmore\n*END\n",  # unsupported text body
    "*KEYWORD\n*NODE\n*END\n",                         # empty bulk block
    "*KEYWORD\r\n*NODE\r\n       1             0.0"
    "             1.0             2.0\r\n*END\r\n",     # CRLF line endings
    "*KEYWORD\n$ rib café\n*NODE\n       1        "
    "     0.0             1.0             2.0\n*END\n",  # unicode comment
    "*KEYWORD\n*NODE\n       1             0.0"
    "             1.0             2.0\n*END",            # no trailing newline
], ids=["empty-body", "single-blank", "blanks", "text-body", "empty-bulk",
        "crlf", "unicode-comment", "no-final-newline"])
def test_rust_scan_edge_cases_match_python(text: str) -> None:
    # The Rust block scanner must reproduce the Python line scan byte-for-byte:
    # the [] vs [""] body disambiguation, CRLF, unicode comments and a missing
    # final newline all round-trip identically under both backends.
    dp = DynaParser.read_string(text, backend="python")
    dr = DynaParser.read_string(text, backend="rust:strict")
    assert dr.write_string() == dp.write_string()


@pytest.mark.parametrize("width", [8, 10, 16, 20])
def test_rust_float_writer_matches_numpy(width: int) -> None:
    # Property gate for the Rust float writer (P3): across a deterministic mix of
    # random + edge doubles at several field widths, the Rust column formatter
    # (repr + fit_float, with round-half-to-even ties) must equal numpy's
    # astype("U") + fit_float byte-for-byte. Covers the shortest-repr halfway tie
    # (e.g. 1059438285926254.25 -> ...254.2) and the fit_float overrun path.
    import random
    import struct

    from HBMToolbox.DynaParser.core.field import Field
    from HBMToolbox.DynaParser.core.table import TableBody

    rng = random.Random(20240624)
    vals = [0.0, -0.0, 1.0, -1.0, 0.1, 1e-7, 1e16, 1e17, 9.999999999999999e15,
            0.30000000000000004, 123456789.123456789, 2.5e-323, 5e-324,
            1059438285926254.25, 1.7976931348623157e308]
    vals += [struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
             for _ in range(60_000)]
    # nan / inf have no LS-DYNA literal and are refused by both writers (see
    # test_non_finite_is_refused_by_both_backends); a random bit pattern hits
    # one every few thousand draws, so they are filtered out here.
    arr = np.array(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    field = Field("v", float, width)
    body = TableBody.from_columns([field], {"v": arr})
    with _backend.use("python"):
        numpy_out = body.write([field])
    with _backend.use("rust:strict"):
        rust_out = body.write([field])
    assert rust_out == numpy_out


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")],
                         ids=["nan", "inf", "-inf"])
def test_non_finite_is_refused_by_both_backends(backend: str, bad: float) -> None:
    # A degenerate morph / kriging coordinate must not reach the deck: it would
    # be written as the literal "nan" and read straight back as a number.
    from HBMToolbox.DynaParser.core.field import Field
    from HBMToolbox.DynaParser.core.table import TableBody

    fields = [Field("nid", int, 8), Field("x", float, 16)]
    body = TableBody.from_columns(fields, {
        "nid": np.array([1, 2], dtype=np.int64),
        "x": np.array([0.0, bad], dtype=np.float64),
    })
    with _backend.use(backend), pytest.raises(formats.NonFiniteValueError) as excinfo:
        body.write(fields)
    assert excinfo.value.field == "x"
    assert excinfo.value.row == 1


def test_rust_read_falls_back_to_python(monkeypatch, caplog) -> None:
    # When the Rust read path fails, backend="rust" (non-strict) must transparently
    # retry under Python and log a warning; "rust:strict" must re-raise (P2/§9).
    from HBMToolbox.DynaParser.io import reader

    def boom(*args, **kwargs):
        raise RuntimeError("simulated rust failure")

    monkeypatch.setattr(reader, "_parse_rust", boom)
    text = "*KEYWORD\n*NODE\n       1             0.0             1.0             2.0\n*END\n"

    with caplog.at_level("WARNING"):
        deck = DynaParser.read_string(text, backend="rust")
    assert deck.filter("*NODE")[0].ids.tolist() == [1]
    assert any("falling back" in rec.getMessage() for rec in caplog.records)

    with pytest.raises(RuntimeError, match="simulated rust failure"):
        DynaParser.read_string(text, backend="rust:strict")


def test_a_broken_deck_is_not_re_read_under_python(monkeypatch, caplog) -> None:
    # The fallback is resilience for an unhandled *Rust* edge case. A deck the
    # shared keyword code refuses is refused just as firmly by Python, so
    # retrying only re-reads the whole file to raise the same error a second
    # time -- behind a warning blaming Rust for a deck it read correctly.
    from HBMToolbox.DynaParser.io import reader

    calls = []
    original = reader._parse_python
    monkeypatch.setattr(reader, "_parse_python",
                        lambda *a, **k: (calls.append(1), original(*a, **k))[1])

    text = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
            "        17         2\n"                     # says two points ...
            "     100.0      20.0      30.0       0.0       0.0       0.0     0.015\n"
            "        18         1\n"                     # ... gives one
            "     200.0      40.0      60.0       0.0       0.0       0.0      0.03\n"
            "*END\n")
    with caplog.at_level("WARNING"), pytest.raises(ValueError, match="asks for"):
        DynaParser.read_string(text, backend="rust")
    assert calls == []                                    # never re-read
    assert not any("falling back" in rec.getMessage() for rec in caplog.records)


def test_rust_reads_a_fortran_exponent() -> None:
    # A Fortran exponent ("1.0-3" == 1.0e-3) is read by Rust itself now rather
    # than sending the block back to Python. Either way the result must match
    # the Python backend exactly (and be parsed, not zeroed) -- which is what
    # this asserts; that it stays on the fast path is
    # test_rust_stays_on_the_fast_path_for_fortran_exponents below.
    z = f"{'1.0-3':>16}"
    text = (f"*KEYWORD\n*NODE\n       1{0.0:16.6f}{1.0:16.6f}{z}\n*END\n")
    dp = DynaParser.read_string(text, backend="python")
    dr = DynaParser.read_string(text, backend="rust:strict")
    assert dr.write_string() == dp.write_string()
    assert dr.filter("*NODE")[0].coordinates[0, 2] == pytest.approx(1.0e-3)


# -- staying on the fast path ----------------------------------------------- #
#
# Both of these were correctness-neutral and speed-fatal: Rust returned "not my
# case" and the whole keyword block was re-parsed by Python, silently giving up
# the speedup on decks that look nothing unusual. The status code is what says
# which path ran -- 0 is "Rust parsed it", 1 "free format", 2 "non-numeric" --
# so these assert on it directly rather than on a timing.

def _parse_block(body: str, offsets, widths, is_int):
    """``(status, columns)`` straight from the Rust entry point.

    The columns arrive as the numpy arrays Rust allocated -- already int64 or
    float64 per ``is_int``, with no buffer to read back.
    """
    rust = _backend.rust_module()
    status, columns = rust.parse_block(body.encode("latin-1"), offsets, widths, is_int)
    if columns is None:
        return status, None
    return status, [c.tolist() for c in columns]


def test_parse_block_hands_over_the_arrays_themselves() -> None:
    """The read path allocates once, in Rust, and Python keeps what it got.

    The columns used to come back as ``bytes`` that ``np.frombuffer(...).copy()``
    read into an array, so the block existed three times over. They are arrays
    now: of the field's own dtype, writable (the table edits them in place) and
    holding Rust's allocation rather than a copy of it.
    """
    rust = _backend.rust_module()
    status, columns = rust.parse_block(
        b"       1     2.5\n       2    -0.5", [0, 8], [8, 8], [True, False])
    assert status == 0
    ids, values = columns
    assert (ids.dtype, values.dtype) == (np.dtype(np.int64), np.dtype(np.float64))
    assert ids.tolist() == [1, 2] and values.tolist() == [2.5, -0.5]
    assert ids.flags.writeable and ids.flags.c_contiguous
    assert not ids.flags.owndata          # numpy did not allocate it: Rust did
    ids[0] = 99                           # writable in place, not a frozen buffer
    assert ids.tolist() == [99, 2]


def test_a_layout_whose_lists_disagree_is_refused() -> None:
    """Indexed in step: a disagreement used to panic partway through a block."""
    rust = _backend.rust_module()
    with pytest.raises(ValueError, match="differ in length"):
        rust.parse_block(b"       1       2", [0, 8], [8, 8], [True])


def test_an_empty_block_still_comes_back_typed() -> None:
    """No rows is not no columns -- and an empty float column is not int64."""
    rust = _backend.rust_module()
    status, columns = rust.parse_block(b"", [0, 8], [8, 8], [True, False])
    assert status == 0
    assert [c.tolist() for c in columns] == [[], []]
    assert [c.dtype for c in columns] == [np.dtype(np.int64), np.dtype(np.float64)]


def test_rust_stays_on_the_fast_path_for_a_comma_in_a_comment() -> None:
    """A comma inside a trailing ``$`` comment is not free format.

    Python cuts the comment and only then looks for a comma; Rust looked at the
    raw line, so ``1  2 $ element, part`` read as comma-separated and sent the
    block back -- over a comma that was never data.
    """
    status, columns = _parse_block("       1       2 $ element, part",
                                   [0, 8], [8, 8], [True, True])
    assert status == 0
    assert columns == [[1], [2]]


def test_a_comma_outside_a_comment_is_still_free_format() -> None:
    assert _parse_block("1,2", [0, 8], [8, 8], [True, True])[0] == 1


def test_a_comment_reaching_into_a_column_is_cut_not_read() -> None:
    """The cut line is what the columns are read from, as on the Python side."""
    status, columns = _parse_block("       1$ x  9", [0, 8], [8, 8], [True, True])
    assert status == 0
    assert columns == [[1], [0]]           # field 2 is blank, not "x  9"


@pytest.mark.parametrize("token,value", [
    ("1.0-3", 1.0e-3),            # the exponent letter left out
    ("-1.5-2", -1.5e-2),          # ... on a negative mantissa
    (".5-3", 0.5e-3),             # ... on a bare .digits mantissa
    ("2.5D+02", 250.0),           # a D exponent marker
    ("2.5d2", 250.0),             # ... in lower case
    ("1.0e-3", 1.0e-3),           # and the ordinary spelling still works
])
def test_rust_stays_on_the_fast_path_for_fortran_exponents(token, value) -> None:
    status, columns = _parse_block(f"{token:>16}", [0], [16], [False])
    assert status == 0
    assert columns == [[value]]


@pytest.mark.parametrize("token", ["abc", "1.0-", "1.0-3x", "--3", "1.0-3.5", "1.2.3"])
def test_rust_still_defers_what_it_cannot_read(token) -> None:
    """Deferring is the safe direction: Python then decides what the token means.

    Rust must never accept a token Python would reject, so the rule it applies
    is the same anchored one -- mantissa, then a signed exponent, to the end.
    """
    assert _parse_block(f"{token:>16}", [0], [16], [False])[0] == 2


def test_the_two_agree_on_every_shape_of_float_token() -> None:
    """Rust's reading of a cell and ``parse_float``'s must not differ anywhere.

    Cross-checked over the product of mantissa and tail spellings, including the
    malformed ones: where Python raises, Rust has to defer rather than invent a
    value.
    """
    from HBMToolbox.DynaParser.core.field import parse_float

    mantissas = ["1", "1.", "1.0", ".5", "0.0", "12.25", "-1.0", "+2.5", "",
                 ".", "1.2.3", "-"]
    tails = ["", "-3", "+3", "e-3", "E+2", "D2", "d-2", "-", "-3.5", "x", "--2", "+"]
    for mantissa in mantissas:
        for tail in tails:
            token = mantissa + tail
            # A leading constant field, so an all-blank token still leaves a line.
            status, columns = _parse_block(f"{1:>8}{token:>20}",
                                           [0, 8], [8, 20], [True, False])
            got = columns[1][0] if status == 0 else None
            try:
                want = parse_float(token) if token.strip() else 0.0
            except ValueError:
                want = None
            assert got == want, (token, got, want)


# -- the columns are borrowed, not copied ----------------------------------- #
#
# The write path hands Rust the table's own int64/float64 arrays. Nothing is
# serialised, so nothing checks the bytes on the way in either -- which is why
# the cases Rust must *refuse* are worth pinning: read through the wrong type or
# off the end of a non-contiguous buffer, it would not fail, it would format
# whatever was in memory.


def _format(columns, widths, is_float):
    return _backend.rust_module().format_table_rows(columns, widths, is_float)


def test_a_borrowed_column_formats_the_values_it_holds() -> None:
    rows = _format([np.array([1, 2], dtype=np.int64),
                    np.array([0.5, -1.25], dtype=np.float64)], [8, 16], [False, True])
    assert rows == ["       1             0.5", "       2           -1.25"]


def test_a_column_of_the_wrong_dtype_is_refused() -> None:
    """``is_float`` says how to read the buffer; the array has to agree.

    Nothing converts here -- reading an f64 buffer as i64 would format the bit
    pattern as an integer and write a deck of nonsense.
    """
    with pytest.raises((TypeError, ValueError)):
        _format([np.array([1.0, 2.0], dtype=np.float64)], [8], [False])
    with pytest.raises((TypeError, ValueError)):
        _format([np.array([1, 2], dtype=np.int64)], [8], [True])


def test_a_non_contiguous_column_is_refused() -> None:
    """The Python side copies one contiguous first; this is the backstop.

    A strided view has its values every other element in memory, so borrowing it
    as a flat slice would format the values in between.
    """
    strided = np.arange(10, dtype=np.int64)[::2]
    assert not strided.flags["C_CONTIGUOUS"]
    with pytest.raises((TypeError, ValueError)):
        _format([strided], [8], [False])


def test_the_old_bytes_calling_convention_is_refused() -> None:
    """Bytes are no longer what this takes, and must not be read as an array."""
    with pytest.raises((TypeError, ValueError)):
        _format([np.array([1, 2], dtype=np.int64).tobytes()], [8], [False])


@pytest.mark.parametrize("columns,widths,is_float", [
    # Every way the three lists can disagree. Zipping them would take the
    # shorter and quietly format fewer columns than the caller asked for --
    # a deck that still looks written, with a field missing from every row.
    ([np.array([1], dtype=np.int64)], [8, 8], [False, True]),
    ([np.array([1], dtype=np.int64)] * 2, [8], [False, False]),
    ([np.array([1], dtype=np.int64)] * 2, [8, 8], [False]),
    ([np.array([1], dtype=np.int64)], [8, 8], [False]),
])
def test_the_three_lists_must_agree_in_length(columns, widths, is_float) -> None:
    with pytest.raises((TypeError, ValueError)):
        _format(columns, widths, is_float)


def test_columns_of_different_lengths_are_refused() -> None:
    """Rows are read across the columns by index.

    A short column would be an out-of-bounds panic, raised with the GIL
    released -- a worse thing to have than an exception.
    """
    with pytest.raises((TypeError, ValueError)):
        _format([np.array([1, 2], dtype=np.int64), np.array([1], dtype=np.int64)],
                [8, 8], [False, False])


def test_the_write_path_copies_nothing_into_python(monkeypatch) -> None:
    """What the fix was for: the arrays reach Rust without being serialised.

    A human model's ``*ELEMENT_SOLID`` is hundreds of megabytes of int64, and
    every byte of it used to be allocated twice on the way out. Asserting the
    handover *is* the array is what holds that: a timing would not.
    """
    from HBMToolbox.DynaParser.core.table import _rust_columns

    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SOLID\n"
        "       1       1       1       2       3       4       5       6       7       8\n"
        "*END\n", backend="rust")
    table = deck.filter("*ELEMENT_SOLID")[0].table

    with _backend.use("rust"):
        columns, _widths, _is_float = _rust_columns(table.fields, table)
    for column, field in zip(columns, table.fields, strict=True):
        assert isinstance(column, np.ndarray)
        # The very array the table holds, not a copy of it.
        assert column is table.columns[field.name]


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
@pytest.mark.parametrize("token", ["nan", "inf", "-inf", "1e20"])
def test_an_id_that_is_no_integer_is_refused_by_both_backends(backend: str,
                                                              token: str) -> None:
    # Rust cast the float form with ``as i64``, which saturates: NaN became
    # node 0 and inf / 1e20 node 9223372036854775807, where Python refuses.
    text = f"*KEYWORD\n*NODE\n{token:>8}             0.0             0.0             0.0\n*END\n"
    with pytest.raises((ValueError, OverflowError)):
        DynaParser.read_string(text, backend=backend)


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
def test_an_id_in_float_form_is_truncated_by_both_backends(backend: str) -> None:
    text = ("*KEYWORD\n*NODE\n     3.0             0.0             0.0             0.0\n"
            "    -2.0             0.0             0.0             0.0\n*END\n")
    deck = DynaParser.read_string(text, backend=backend)
    assert deck.filter("*NODE")[0].ids.tolist() == [3, -2]


def _long_node(token: str) -> str:
    return (f"*KEYWORD LONG=Y\n*NODE\n{token:>20}{0.0:>20}{0.0:>20}{0.0:>20}\n"
            "*END\n")


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
@pytest.mark.parametrize("token", ["-9223372036854775809", "-9223372036854775900",
                                   "9223372036854775808"])
def test_an_integer_past_i64_is_refused_by_both_backends(backend: str,
                                                         token: str) -> None:
    # Rust read an integer literal that overflowed through f64, which rounds:
    # -9223372036854775809 came out as exactly i64::MIN -- in range, so it
    # passed as another id.
    with pytest.raises(OverflowError):
        DynaParser.read_string(_long_node(token), backend=backend)


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
@pytest.mark.parametrize("token", ["-9223372036854775808", "9223372036854775807"])
def test_the_ends_of_i64_are_read_by_both_backends(backend: str, token: str) -> None:
    deck = DynaParser.read_string(_long_node(token), backend=backend)
    assert deck.filter("*NODE")[0].ids.tolist() == [int(token)]


_PART = "*PART\npart one\n         1         1         1\n"
_NODES = "*NODE\n       1             0.0             1.0             2.0\n"


@pytest.mark.parametrize("text", [
    "*KEYWORD\n" + _PART + "$PR_PART_COL 1 7dddd570\n" + _NODES + "*END\n",
    # far from its part, inside a bulk block, indented, at the very end
    "*KEYWORD\n" + _NODES + "$PR_PART_COL 1 78045570\n" + _PART + "*END\n",
    "*KEYWORD\n" + _PART + _NODES + "  $PR_PART_COL   1   f8005564  \n*END\n",
    "*KEYWORD\n" + _PART + "*END\n$PR_PART_COL 1 f8005564",
    "*KEYWORD\n" + _PART + "$PR_PART_COL 2 f8005564\n$PR_PART_COL 1 7dddd570\n*END\n",
    # CRLF, and a line the regex does not take (kept as a comment by both)
    ("*KEYWORD\n" + _PART + "$PR_PART_COL 1 7dddd570\n" + _NODES
     + "*END\n").replace("\n", "\r\n"),
    "*KEYWORD\n" + _PART + "$PR_PART_COL x 7dddd570\n" + _NODES + "*END\n",
], ids=["after-part", "before-part", "in-nodes-indented", "last-line", "two-in-a-row", "crlf",
        "not-a-colour"])
def test_part_colours_read_alike_and_stay_on_the_rust_path(text, monkeypatch) -> None:
    """PRIMER part colours (every PRIMER-saved deck) no longer send a file to
    the Python line scan: the Rust read takes them out of the text first."""
    from HBMToolbox.DynaParser.io import reader

    dp = DynaParser.read_string(text, backend="python")

    def no_python(*args, **kwargs):
        raise AssertionError("read under Python")

    monkeypatch.setattr(reader, "_parse_python", no_python)
    dr = DynaParser.read_string(text, backend="rust:strict")
    with _backend.use("python"):
        assert dr.write_string() == dp.write_string()
    assert dr.filter("*PART")[0].color == dp.filter("*PART")[0].color


@pytest.mark.parametrize("backend", ["python", "rust:strict"])
def test_a_byte_order_mark_does_not_hide_long_format(backend, tmp_path) -> None:
    """A UTF-8 BOM before ``*KEYWORD LONG=Y`` hid the format: node 0 at
    (123456789, 1, 0), read without a word -- from a string, a file and an include."""
    node = f"{123456789:20d}{1.0:20.1f}{2.0:20.1f}{3.0:20.1f}\n"
    text = "\ufeff*KEYWORD LONG=Y\n*NODE\n" + node + "*END\n"
    (tmp_path / "main.k").write_bytes(text.encode("utf-8"))
    (tmp_path / "child.k").write_bytes(
        b"\xef\xbb\xbf*KEYWORD\n*NODE\n" + f"{7:20d}{4.0:20.1f}{5.0:20.1f}{6.0:20.1f}\n"
        .encode() + b"*END\n")
    (tmp_path / "top.k").write_bytes(b"\xef\xbb\xbf*KEYWORD LONG=Y\n*INCLUDE\nchild.k\n*END\n")
    for deck in (DynaParser.read_string(text, backend=backend),
                 DynaParser.read(tmp_path / "main.k", backend=backend)):
        kw = deck.filter("*NODE")[0]
        assert kw.ids.tolist() == [123456789]
        assert kw.coordinates.tolist() == [[1.0, 2.0, 3.0]]
    deck = DynaParser.read(tmp_path / "top.k", backend=backend)
    assert deck.graph.node_coordinates(7).tolist() == [4.0, 5.0, 6.0]

