//! Rust backend for HBMToolbox.DynaParser -- the switchable second parser.
//!
//! Scaffolding stage: an importable PyO3 module that the Python package can load
//! behind a guard. Built abi3 (stable ABI, py3.10+) so one .so works on the
//! project's Python 3.14. The actual scan + bulk-table parse lands here next.

mod gridmesh;
mod tetmesh;

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use std::fmt::Write as _; // write!(String, ...) -- the allocation-free float path
use std::num::IntErrorKind;

/// The project version, injected by build.rs from the repo-root VERSION file so
/// the Rust backend always reports the SAME number as the package (VERSION ->
/// pyproject [project].version / __init__.__version__). build.rs registers
/// VERSION with rerun-if-changed, so a bump reliably forces a rebuild.
const VERSION: &str = env!("DYNAPARSER_VERSION");

/// Backend identity string -- a sentinel that the module loaded and runs; the
/// version tracks the VERSION file (see above).
#[pyfunction]
fn version() -> String {
    format!("dynaparser_rs {VERSION}")
}

#[inline]
fn trim(b: &[u8]) -> &[u8] {
    let mut s = 0;
    let mut e = b.len();
    while s < e && b[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && b[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    &b[s..e]
}

/// Slice `[off, off+width)` of a line, clamped to its length (mirrors Python's
/// ``line[start:start+width]``: out-of-range yields a shorter/empty slice).
#[inline]
fn cell<'a>(line: &'a [u8], off: usize, width: usize) -> &'a [u8] {
    if off >= line.len() {
        return &line[0..0];
    }
    let end = (off + width).min(line.len());
    &line[off..end]
}

/// Parse an LS-DYNA float, mirroring ``core.field.parse_float`` exactly.
///
/// Two Fortran spellings reach a keyword file and neither is valid Rust (or
/// Python) float syntax:
///
/// * a `D`/`d` exponent marker -- `2.5D+02`. Replaced globally, as the Python
///   side replaces it, before anything else looks at the token.
/// * an exponent with the `E` left out -- `1.0-3` meaning `1.0e-3`. Recognised
///   only when the *whole* token is mantissa + signed exponent, which is what
///   Python's anchored regex requires: mantissa is an optional sign then either
///   digits with an optional fractional part or a bare `.digits`, and the
///   exponent is a sign and at least one digit, to the end.
///
/// `None` for anything else, which sends the block back to Python -- the one
/// direction that is safe, since Python then decides what the token means.
fn parse_lsdyna_f64(token: &[u8]) -> Option<f64> {
    let s = std::str::from_utf8(token).ok()?.trim();
    // The D -> E rewrite only allocates for the tokens that need it.
    let owned;
    let s = if s.as_bytes().iter().any(|&c| c == b'D' || c == b'd') {
        owned = s
            .chars()
            .map(|c| match c {
                'D' => 'E',
                'd' => 'e',
                other => other,
            })
            .collect::<String>();
        owned.as_str()
    } else {
        s
    };
    if let Ok(value) = s.parse::<f64>() {
        return Some(value);
    }
    split_fortran_exponent(s).and_then(|(mantissa, exponent)| {
        format!("{mantissa}e{exponent}").parse::<f64>().ok()
    })
}

/// Split `1.0-3` into `("1.0", "-3")`, or `None` when the token is not exactly
/// mantissa + signed exponent. Mirrors the anchored regex on the Python side,
/// so the two agree on what is *not* one of these as well.
fn split_fortran_exponent(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    // The mantissa carries at most a leading sign, so the exponent starts at
    // the first further sign.
    let cut = (1..bytes.len()).find(|&i| bytes[i] == b'+' || bytes[i] == b'-')?;
    let (mantissa, exponent) = (&s[..cut], &s[cut..]);
    if !is_fortran_mantissa(mantissa.as_bytes()) {
        return None;
    }
    // exponent: a sign, then digits, and nothing after them.
    let digits = &exponent.as_bytes()[1..];
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some((mantissa, exponent))
}

/// `[+-]?(?:\d+\.?\d*|\.\d+)` -- digits with an optional fractional part, or
/// a bare `.digits`.
fn is_fortran_mantissa(b: &[u8]) -> bool {
    let b = match b.first() {
        Some(&c) if c == b'+' || c == b'-' => &b[1..],
        _ => b,
    };
    let (before, after) = match b.iter().position(|&c| c == b'.') {
        Some(i) => (&b[..i], &b[i + 1..]),
        None => (b, &b[0..0]),
    };
    if !before.iter().all(u8::is_ascii_digit) || !after.iter().all(u8::is_ascii_digit) {
        return false;
    }
    // "digits[.digits]" needs a leading digit; ".digits" needs a trailing one.
    if before.is_empty() { !after.is_empty() } else { true }
}

/// Parse one fixed-width cell to an `i64`. Empty -> 0; any non-plain-numeric
/// token -> None (signals Python fallback).
#[inline]
fn parse_cell_int(t: &[u8]) -> Option<i64> {
    if t.is_empty() {
        return Some(0);
    }
    let s = std::str::from_utf8(t).ok()?.trim();
    // Some preprocessors write integer flags in float form ("0.0", and
    // "1.0-3" is just as legal there); fall back to the float parser
    // and truncate, as LS-DYNA and the Python backend both do.
    match s.parse::<i64>() {
        Ok(n) => Some(n),
        // An integer literal too big for an i64 is refused here, not read as
        // a float: through f64 it rounds, and -9223372036854775809 rounds to
        // exactly i64::MIN -- in range, so it passed as a different id.
        Err(e) if matches!(e.kind(), IntErrorKind::PosOverflow | IntErrorKind::NegOverflow) => {
            None
        }
        Err(_) => float_cell_as_int(parse_lsdyna_f64(t)?),
    }
}

/// A float-form integer cell, truncated -- or `None` (the Python fallback)
/// when it is not a number an `i64` can hold. `as i64` saturates rather than
/// failing: NaN came out as 0 and `inf` or `1e20` as `i64::MAX`, ids the deck
/// then went on to use, where the Python parser refuses the same cell.
#[inline]
fn float_cell_as_int(f: f64) -> Option<i64> {
    // 2^63 is the first value past i64::MAX; it is exactly representable,
    // while i64::MAX itself is not, so compare against it with `<`.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if f.is_finite() && f >= -LIMIT && f < LIMIT {
        Some(f as i64)
    } else {
        None
    }
}

/// Parse one fixed-width cell to an `f64`. Empty -> 0.0; any non-plain-numeric
/// token -> None (signals Python fallback).
#[inline]
fn parse_cell_float(t: &[u8]) -> Option<f64> {
    if t.is_empty() {
        return Some(0.0);
    }
    parse_lsdyna_f64(t)
}

/// One parsed column, in the element type its field asked for.
///
/// It *owns* its values, which is what distinguishes it from the write path's
/// `Column`: that one borrows the caller's arrays, this one becomes them. The
/// values are collected as `i64`/`f64` rather than as their native-endian bytes
/// because the `Vec` is the array Python keeps -- `IntoPyArray` hands the
/// allocation to numpy (see [`parse_block`]), and a byte buffer would have to
/// be read back into shape on the other side.
enum ParsedColumn {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

impl ParsedColumn {
    fn empty(is_int: bool) -> Self {
        if is_int {
            ParsedColumn::Int(Vec::new())
        } else {
            ParsedColumn::Float(Vec::new())
        }
    }

    /// Hand the column's own allocation to numpy -- no copy, no second buffer.
    fn into_array(self, py: Python<'_>) -> Py<PyAny> {
        match self {
            ParsedColumn::Int(v) => v.into_pyarray(py).into_any().unbind(),
            ParsedColumn::Float(v) => v.into_pyarray(py).into_any().unbind(),
        }
    }
}

/// Filter comment/blank lines, detect free format, and fixed-parse a bulk block
/// in ONE pass over the raw body bytes -- replacing the Python comment filter +
/// per-line free-format scan + column parse. `body` is the raw block body (lines
/// joined by ``\n``, NOT pre-filtered). Returns ``(status, columns)``:
///   * (0, [ndarray per field]) -- fixed-parsed; int64/float64 per the field,
///   * (1, None)              -- FREE format detected; the Python path handles it,
///   * (2, None)              -- a non-numeric cell; the Python fixed path handles.
/// The comment/blank filter matches Python exactly: drop a line whose trimmed
/// form is empty or starts with ``$``.
///
/// The columns come back as the arrays themselves, not as `bytes`: each `Vec`
/// is moved into numpy (`IntoPyArray`), which takes over the allocation, so the
/// values are written exactly once -- where they stay. Handing over `bytes`
/// copied the block twice more, once into the `bytes` and once again as the
/// caller read it back into the array it keeps. The arrays own Rust memory and
/// are writable, but cannot be resized in place; nothing in the package does.
#[pyfunction]
fn parse_block(
    py: Python<'_>,
    body: &Bound<'_, PyBytes>,
    offsets: Vec<usize>,
    widths: Vec<usize>,
    is_int: Vec<bool>,
) -> PyResult<(i32, Option<Py<PyList>>)> {
    // Indexed in step, so a disagreement was an out-of-bounds panic partway
    // through a block. The write path refuses the same shape of call for the
    // same reason: nothing else looks at the layout on the way in.
    if offsets.len() != widths.len() || offsets.len() != is_int.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "offsets, widths and is_int differ in length",
        ));
    }
    let data = body.as_bytes();

    // The cell loop is pure byte work over an immutable Python bytes object, so
    // it runs with the GIL released: a bulk block is megabytes of table, and
    // holding the GIL for all of it stalls every other thread in the process
    // (the GUI thread of a viewer reading a model in the background, say).
    let parsed = py.detach(|| parse_columns(data, &offsets, &widths, &is_int));
    let cols = match parsed {
        Ok(cols) => cols,
        Err(code) => return Ok((code, None)),   // 1 = free format, 2 = non-numeric
    };

    let out = PyList::empty(py);
    for c in cols {
        out.append(c.into_array(py))?;
    }
    Ok((0, Some(out.unbind())))
}

/// The GIL-free half of :func:`parse_block`: fixed-width cells -> column bytes.
///
/// `Err(1)` means the block is free format (comma separated) and `Err(2)` that a
/// cell is not numeric; both send the caller back to the Python parser.
fn parse_columns(
    data: &[u8],
    offsets: &[usize],
    widths: &[usize],
    is_int: &[bool],
) -> Result<Vec<ParsedColumn>, i32> {
    let nf = offsets.len();
    let mut cols: Vec<ParsedColumn> =
        (0..nf).map(|f| ParsedColumn::empty(is_int[f])).collect();
    if data.is_empty() {
        return Ok(cols);
    }
    for raw in data.split(|&c| c == b'\n') {
        let t = trim(raw);
        if t.is_empty() || t[0] == b'$' {
            continue; // comment / blank -> filtered out (matches Python)
        }
        // Cut a trailing ``$`` comment BEFORE anything else reads the line.
        // Python cuts first and only then tests for a comma, so a comma inside
        // a comment ("1  2 $ element, part") is not free format -- testing the
        // raw line sent the whole block back to Python over a comma that is not
        // data. The columns are read from the cut line for the same reason: a
        // comment reaching into a field is not a value.
        let line = match raw.iter().position(|&c| c == b'$') {
            Some(cut) => &raw[..cut],
            None => raw,
        };
        if line.contains(&b',') {
            return Err(1); // free format -> Python (is_free_format == comma)
        }
        for (f, col) in cols.iter_mut().enumerate() {
            let t = trim(cell(line, offsets[f], widths[f]));
            match col {
                ParsedColumn::Int(v) => match parse_cell_int(t) {
                    Some(n) => v.push(n),
                    None => return Err(2), // non-numeric -> Python fixed path
                },
                ParsedColumn::Float(v) => match parse_cell_float(t) {
                    Some(x) => v.push(x),
                    None => return Err(2),
                },
            }
        }
    }
    Ok(cols)
}

/// The GIL-free half of :func:`scan_blocks`: byte ranges, no Python objects.
///
/// Returns `(preamble line ranges, keyword line ranges, 1-based keyword line
/// numbers, body line counts, body blob ranges)`, all as `[start, end)` byte
/// offsets into `data`.
type ByteRange = (usize, usize);
type ScanResult = (
    Vec<ByteRange>,
    Vec<ByteRange>,
    Vec<usize>,
    Vec<usize>,
    Vec<ByteRange>,
);

fn scan_ranges(data: &[u8]) -> ScanResult {
    // Line offsets [start, end) with end exclusive of the '\n' (mirrors split).
    let mut lines: Vec<ByteRange> = Vec::new();
    let mut start = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push((start, i));
            start = i + 1;
        }
    }
    lines.push((start, data.len())); // split always yields a final part
    if let Some(&(s, e)) = lines.last() {
        if s == e {
            lines.pop(); // drop the trailing "" from a final newline (_split_lines)
        }
    }

    let is_star = |&(s, e): &ByteRange| e > s && data[s] == b'*';
    let first_star = lines.iter().position(|l| is_star(l)).unwrap_or(lines.len());
    let preamble: Vec<ByteRange> = lines[..first_star].to_vec();

    let mut keyword_ranges: Vec<ByteRange> = Vec::new();
    let mut keyword_linenos: Vec<usize> = Vec::new();
    let mut body_counts: Vec<usize> = Vec::new();
    let mut blob_ranges: Vec<ByteRange> = Vec::new();

    let mut i = first_star;
    while i < lines.len() {
        keyword_ranges.push(lines[i]);
        keyword_linenos.push(i + 1); // 1-based line of the keyword (matches Python)
        let body_start = i + 1;
        let mut j = body_start;
        while j < lines.len() && !is_star(&lines[j]) {
            j += 1;
        }
        let count = j - body_start;
        body_counts.push(count);
        // join(body) == bytes from the first body line's start to the last body
        // line's end (the internal '\n' separators are included).
        blob_ranges.push(if count == 0 {
            (0, 0)
        } else {
            (lines[body_start].0, lines[j - 1].1)
        });
        i = j;
    }
    (preamble, keyword_ranges, keyword_linenos, body_counts, blob_ranges)
}

/// Split `text` into keyword blocks in ONE Rust pass over the file bytes --
/// replacing the Python whole-file ``text.split('\n')`` + per-line
/// ``startswith('*')`` block scan + per-block re-join. A block begins at a line
/// whose first byte is ``*`` (column 1, matching Python's un-stripped
/// ``startswith('*')``) and runs to the next such line. Returns:
///   * ``preamble``      -- the lines before the first ``*`` line (the caller
///                          keeps them only for the master file),
///   * ``keyword_lines`` -- each block's ``*...`` line,
///   * ``keyword_linenos`` -- each keyword line's 1-based line number (for error
///                          messages identical to the Python path),
///   * ``body_counts``   -- each block body's line count (disambiguates an empty
///                          body ``[]`` from a single blank line ``[""]``),
///   * ``body_blobs``    -- each block body as RAW bytes == ``"\n".join(body)``
///                          (no trailing newline); bulk blocks hand this straight
///                          to :func:`parse_block` with no Python ``str`` per line.
/// Line splitting mirrors Python exactly: ``text.split('\n')`` then drop one
/// trailing empty element from a final newline (``io.reader._split_lines``).
#[pyfunction]
fn scan_blocks(
    py: Python<'_>,
    text: &str,
) -> PyResult<(Vec<String>, Vec<String>, Vec<usize>, Vec<usize>, Py<PyList>)> {
    let data = text.as_bytes();

    // The scan itself touches no Python object, so it runs with the GIL
    // released -- on a 200 MB deck it is a tenth of a second in which every
    // other thread in the process would otherwise be frozen. Only the objects
    // built from its ranges below need the GIL back.
    let (preamble_r, keyword_r, keyword_linenos, body_counts, blob_r) =
        py.detach(|| scan_ranges(data));

    let preamble: Vec<String> = preamble_r
        .iter()
        .map(|&(s, e)| text[s..e].to_string())
        .collect();
    let keyword_lines: Vec<String> = keyword_r
        .iter()
        .map(|&(s, e)| text[s..e].to_string())
        .collect();
    let blobs = PyList::empty(py);
    for &(s, e) in &blob_r {
        blobs.append(PyBytes::new(py, &data[s..e]))?;
    }

    Ok((preamble, keyword_lines, keyword_linenos, body_counts, blobs.unbind()))
}

/// ``"00010203...9899"`` -- the two decimal digits of every value 0..=99, so the
/// integer formatter emits two digits per division instead of one.
const TWO_DIGITS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Append `v` to `out` as a right-justified decimal in `width` (space-padded on
/// the left; never truncated -- a value wider than the field overflows it, exactly
/// like ``np.char.rjust(col.astype("U"), width)``).
#[inline]
fn fmt_int_into(out: &mut Vec<u8>, v: i64, width: usize) {
    // Render right-to-left into a stack buffer, then blit the padding and the
    // digits with two `extend_from_slice` calls -- byte-at-a-time `push` in the
    // per-cell hot loop cost more than the division itself. `unsigned_abs` is
    // correct for i64::MIN (u64, not u128: `/ 10` on u64 is a multiply-shift).
    let mut tmp = [0u8; 20];
    let neg = v < 0;
    let mut uv: u64 = v.unsigned_abs();
    let mut n = tmp.len();
    while uv >= 100 {
        let d = ((uv % 100) as usize) * 2;
        uv /= 100;
        n -= 2;
        tmp[n] = TWO_DIGITS[d];
        tmp[n + 1] = TWO_DIGITS[d + 1];
    }
    if uv < 10 {
        n -= 1;
        tmp[n] = b'0' + uv as u8;
    } else {
        let d = (uv as usize) * 2;
        n -= 2;
        tmp[n] = TWO_DIGITS[d];
        tmp[n + 1] = TWO_DIGITS[d + 1];
    }
    if neg {
        n -= 1;
        tmp[n] = b'-';
    }
    pad_to(out, tmp.len() - n, width);
    out.extend_from_slice(&tmp[n..]);
}

/// Left-pad `out` with spaces so a field of `len` bytes ends up `width` wide
/// (``np.char.rjust``); a value wider than the field is left alone.
#[inline]
fn pad_to(out: &mut Vec<u8>, len: usize, width: usize) {
    const SPACES: [u8; 64] = [b' '; 64];
    let mut pad = width.saturating_sub(len);
    while pad > SPACES.len() {
        out.extend_from_slice(&SPACES);
        pad -= SPACES.len();
    }
    out.extend_from_slice(&SPACES[..pad]);
}

/// Scratch buffers reused across every value of a bulk float write.
///
/// The float formatters below are called once per cell (millions of times for a
/// big ``*NODE`` block), so each one writes into these buffers instead of
/// returning a fresh `String`. That removes ~6 heap allocations per value, which
/// dominated the write path (see `format_table_rows`). `text` holds the result.
#[derive(Default)]
struct FloatBuf {
    text: String,   // the formatted value (the output of fit_float_into)
    sci: String,    // scratch for the std ``{:e}`` / ``{:.*e}`` rendering
    digits: String, // significant digits of `sci`, point stripped
}

/// Append `n` copies of `'0'` to `out` (a non-allocating ``"0".repeat(n)``).
#[inline]
fn push_zeros(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push('0');
    }
}

/// Append an exponent suffix ``e+NN`` / ``e-NN`` (sign always, at least two
/// digits) -- the non-allocating form of ``format!("e{}{:02}", sign, e.abs())``.
#[inline]
fn push_exponent(out: &mut String, e: i64) {
    out.push('e');
    out.push(if e >= 0 { '+' } else { '-' });
    let a = e.unsigned_abs();
    if a < 10 {
        out.push('0');
    }
    let _ = write!(out, "{}", a);
}

/// Split std's ``{:e}`` / ``{:.*e}`` rendering `s` into its sign, significant
/// digits (written into `digits`, point stripped) and the exponent of the first
/// digit -- e.g. ``"1.2345e3"`` -> (false, "12345", 3). `s` must be finite and
/// non-zero. The non-allocating form of the old ``shortest_digits``.
#[inline]
fn split_sci(s: &str, digits: &mut String) -> (bool, i64) {
    let neg = s.as_bytes()[0] == b'-';
    let s = if neg { &s[1..] } else { s };
    let epos = s.find('e').unwrap();
    let exp: i64 = s[epos + 1..].parse().unwrap();
    digits.clear();
    for c in s[..epos].bytes() {
        if c != b'.' {
            digits.push(c as char);
        }
    }
    (neg, exp)
}

/// Reproduce Python ``repr(float)`` / numpy ``float64.astype("U")`` byte-for-byte
/// (verified equal across 1e6 random + edge doubles) into ``buf.text``. Shortest
/// digits come from std ``{:e}``; the LAYOUT applies CPython's repr rules:
/// scientific when the decimal point falls at ``<= -4`` or ``> 16``, else
/// positional with at least one fractional digit (so ``1`` prints ``1.0``);
/// scientific exponents carry a sign and at least two digits.
fn py_repr_into(x: f64, buf: &mut FloatBuf) {
    buf.text.clear();
    if x.is_nan() {
        buf.text.push_str("nan");
        return;
    }
    if x.is_infinite() {
        buf.text.push_str(if x < 0.0 { "-inf" } else { "inf" });
        return;
    }
    if x == 0.0 {
        buf.text.push_str(if x.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    // std's shortest formatter ({:e}) gives the right NUMBER of significant
    // digits but breaks an exact halfway tie on the last digit differently from
    // CPython (which is round-half-to-EVEN). Take the shortest digit COUNT from
    // it, then RE-ROUND to that many digits with the fixed-precision formatter
    // ({:.*e}), which does round half-to-even (verified == C "%g"). This yields
    // CPython's repr digits exactly (e.g. 1059438285926254.25 -> ...254.2).
    buf.sci.clear();
    let _ = write!(buf.sci, "{:e}", x);
    split_sci(&buf.sci, &mut buf.digits);
    let short = buf.digits.len();
    buf.sci.clear();
    let _ = write!(buf.sci, "{:.*e}", short - 1, x);
    let (neg, exp) = split_sci(&buf.sci, &mut buf.digits);
    let decpt = exp + 1; // position of the decimal point within `digits`
    if neg {
        buf.text.push('-');
    }
    let digits = &buf.digits;
    let out = &mut buf.text;
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        push_exponent(out, decpt - 1);
    } else if decpt <= 0 {
        out.push_str("0.");
        push_zeros(out, (-decpt) as usize);
        out.push_str(digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(digits);
        push_zeros(out, decpt as usize - digits.len());
        out.push_str(".0"); // repr keeps one fractional digit
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
}

/// Reproduce C ``"%.{p}g" % x`` byte-for-byte (verified equal across 5e5 random
/// value/precision pairs) into ``buf.text``: round to `p` significant digits via
/// std ``{:.*e}``, then lay out in ``%f`` form when the exponent is in
/// ``[-4, p)`` else ``%e``, stripping trailing zeros and a trailing point.
/// `x` must be finite, `p >= 1`.
fn c_format_g_into(x: f64, p: usize, buf: &mut FloatBuf) {
    buf.text.clear();
    buf.sci.clear();
    let _ = write!(buf.sci, "{:.*e}", p - 1, x);
    let (neg, exp) = split_sci(&buf.sci, &mut buf.digits);
    if neg {
        buf.text.push('-');
    }
    let digits = &buf.digits;
    let out = &mut buf.text;
    let body = out.len(); // start of the sign-less body (what gets trimmed)
    if exp >= -4 && exp < p as i64 {
        let decpt = exp + 1;
        if decpt <= 0 {
            out.push_str("0.");
            push_zeros(out, (-decpt) as usize);
            out.push_str(digits);
        } else if decpt as usize >= digits.len() {
            out.push_str(digits);
            push_zeros(out, decpt as usize - digits.len());
        } else {
            out.push_str(&digits[..decpt as usize]);
            out.push('.');
            out.push_str(&digits[decpt as usize..]);
        }
        if out[body..].contains('.') {
            let kept = out[body..].trim_end_matches('0').trim_end_matches('.').len();
            out.truncate(body + kept);
        }
    } else {
        let rest = digits[1..].trim_end_matches('0');
        out.push_str(&digits[..1]);
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        push_exponent(out, exp);
    }
}

/// Whether `text` already reads as a real -- it carries a point or an exponent.
fn reads_as_real(text: &str) -> bool {
    text.contains('.') || text.contains('e') || text.contains('E')
}

/// Mirror ``io.formats.fit_float`` into ``buf.text``: the plain shortest repr when
/// it fits `width`, else reduce precision through ``%g`` until it fits (this is
/// the rare overrun path; typical deck values fit untouched).
///
/// What comes out always reads as a real, as on the Python side: reducing the
/// precision of a large round number lands on an integer literal (``1e9`` at ten
/// columns is ``1000000000``), and a real column that says integer is one the
/// next reader has to guess about. A point goes back where the column has room,
/// and where it has not the next (shorter) candidate is taken instead -- which
/// is scientific notation, and unambiguous by construction.
fn fit_float_into(x: f64, width: usize, buf: &mut FloatBuf) {
    py_repr_into(x, buf);
    if buf.text.len() <= width {
        return;
    }
    if x.is_nan() || x.is_infinite() {
        return; // "%g" of non-finite is also "nan"/"inf"; nothing to reduce
    }
    let start = width.clamp(1, 17);
    for p in (1..=start).rev() {
        c_format_g_into(x, p, buf);
        if reads_as_real(&buf.text) {
            if buf.text.len() <= width {
                return;
            }
        } else if buf.text.len() < width {
            buf.text.push('.');
            return;
        }
    }
    c_format_g_into(x, 1, buf);
}

/// One column of the table, borrowed from the caller's numpy array.
///
/// No bytes are copied to get here: the table's columns are already contiguous
/// ``int64`` / ``float64`` arrays, and a human model's ``*ELEMENT_SOLID`` is
/// hundreds of megabytes of them -- which used to be serialised to Python
/// ``bytes`` and then copied a second time into a ``Vec<u8>`` on the way in.
enum Column<'a> {
    Int(&'a [i64]),
    Float(&'a [f64]),
}

impl Column<'_> {
    fn len(&self) -> usize {
        match self {
            Column::Int(values) => values.len(),
            Column::Float(values) => values.len(),
        }
    }
}

/// Borrow each column as a typed slice, ``is_float`` saying which it is.
///
/// The readonly guards must outlive the slices, so the caller holds them: they
/// are what keeps the arrays alive and unwritten for the length of the call.
/// A non-contiguous or wrongly-typed array is an error rather than a silent
/// reinterpretation -- the Python side already refuses those, and this is the
/// backstop for the day it stops.
fn borrow_columns<'a>(
    guards: &'a [ColumnGuard<'a>],
    widths: &[usize],
) -> PyResult<Vec<Column<'a>>> {
    // Checked here, once, rather than left to the row loop. Nothing serialises
    // the table any more, so a caller that hands over three columns and two
    // widths gets no complaint from the way in -- and zipping the two would
    // then drop a column from every row of a deck that still looks written.
    if guards.len() != widths.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "columns and widths differ in length",
        ));
    }
    let mut out = Vec::with_capacity(guards.len());
    for guard in guards {
        out.push(match guard {
            ColumnGuard::Int(array) => Column::Int(array.as_slice().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("int column is not contiguous")
            })?),
            ColumnGuard::Float(array) => Column::Float(array.as_slice().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("float column is not contiguous")
            })?),
        });
    }
    // The rows are read across the columns by index, so a short one would be an
    // out-of-bounds panic -- raised with the GIL released, where a panic is a
    // worse thing to have than an exception.
    if let Some(first) = out.first() {
        let n = first.len();
        if out.iter().any(|column| column.len() != n) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "columns differ in length",
            ));
        }
    }
    Ok(out)
}

/// The readonly borrow of one column, held for the length of the call.
enum ColumnGuard<'py> {
    Int(PyReadonlyArray1<'py, i64>),
    Float(PyReadonlyArray1<'py, f64>),
}

/// Take the caller's arrays as readonly borrows, typed by ``is_float``.
fn column_guards<'py>(
    columns: &[Bound<'py, PyAny>],
    is_float: &[bool],
) -> PyResult<Vec<ColumnGuard<'py>>> {
    // Zipping two lists of different lengths silently takes the shorter, which
    // here would mean quietly formatting fewer columns than the caller asked
    // for; say so instead.
    if columns.len() != is_float.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "columns and is_float differ in length",
        ));
    }
    columns
        .iter()
        .zip(is_float)
        .map(|(column, &float)| {
            Ok(if float {
                ColumnGuard::Float(column.extract::<PyReadonlyArray1<f64>>()?)
            } else {
                ColumnGuard::Int(column.extract::<PyReadonlyArray1<i64>>()?)
            })
        })
        .collect()
}

/// Format a fixed-width int/float table to its card lines -- the bulk
/// ``*NODE`` / ``*ELEMENT_*`` write path. `columns` are the table's own numpy
/// arrays (one per field, all length n): ``int64`` when ``is_float`` is false,
/// else ``float64``, and borrowed rather than copied.
/// Each row concatenates the right-justified fields and is right-trimmed of
/// spaces, reproducing ``TableBody.write`` byte-for-byte (the numpy
/// ``astype("U")`` -> ``fit_float`` overrun fix -> ``rjust`` -> ``char.add`` ->
/// ``rstrip`` chain): ints are unambiguous, floats reproduce ``repr`` + ``%g``.
#[pyfunction]
fn format_table_rows(
    py: Python<'_>,
    columns: Vec<Bound<'_, PyAny>>,
    widths: Vec<usize>,
    is_float: Vec<bool>,
) -> PyResult<Vec<String>> {
    let guards = column_guards(&columns, &is_float)?;
    let borrowed = borrow_columns(&guards, &widths)?;
    // The formatting itself touches no Python object, so it runs with the GIL
    // released: a save of a human model spends seconds in here, and holding the
    // GIL through it froze the GUI even though the write was on a worker thread.
    Ok(py.detach(|| format_rows(&borrowed, &widths)))
}

/// The same formatting, handed back as ONE string with the rows joined by
/// newlines. Building 1.7M Python strings for a human model's ``*ELEMENT_SOLID``
/// costs more than formatting them -- and it happens with the GIL held, since
/// every one of them is a Python object. The caller joins the lines anyway.
#[pyfunction]
fn format_table_text(
    py: Python<'_>,
    columns: Vec<Bound<'_, PyAny>>,
    widths: Vec<usize>,
    is_float: Vec<bool>,
) -> PyResult<String> {
    let guards = column_guards(&columns, &is_float)?;
    let borrowed = borrow_columns(&guards, &widths)?;
    Ok(py.detach(|| format_rows(&borrowed, &widths).join("\n")))
}

fn format_rows(columns: &[Column<'_>], widths: &[usize]) -> Vec<String> {
    if columns.is_empty() {
        return Vec::new();
    }
    let n = columns[0].len();
    let row_width: usize = widths.iter().sum();
    // Per-field (column, width) hoisted out of the row loop: the inner loop is
    // entered n*nf times, and bounds-checked index operations per cell
    // measurably outweighed the formatting for int columns.
    // Lengths are checked in borrow_columns, so this pairs them off one to one.
    let layout: Vec<(&Column<'_>, usize)> =
        columns.iter().zip(widths).map(|(c, &w)| (c, w)).collect();
    let mut rows: Vec<String> = Vec::with_capacity(n);
    let mut buf: Vec<u8> = Vec::with_capacity(row_width + 8);
    let mut fbuf = FloatBuf::default();
    for r in 0..n {
        buf.clear();
        for &(column, width) in &layout {
            match column {
                Column::Float(values) => {
                    // fit_float_into starts from the plain repr and only reduces
                    // precision when that overruns the field -- the old two-step
                    // "py_repr, then fit_float if too long" without the repeated work.
                    fit_float_into(values[r], width, &mut fbuf);
                    pad_to(&mut buf, fbuf.text.len(), width);
                    buf.extend_from_slice(fbuf.text.as_bytes());
                }
                Column::Int(values) => fmt_int_into(&mut buf, values[r], width),
            }
        }
        while buf.last() == Some(&b' ') {
            buf.pop(); // rstrip trailing spaces (np.char.rstrip)
        }
        // all bytes are ASCII (digits, '-', '.', 'e', space) -> valid UTF-8.
        // `take` hands the buffer to the String rather than copying it; the
        // replacement starts at row width so the next row never reallocates.
        let row = std::mem::replace(&mut buf, Vec::with_capacity(row_width + 8));
        rows.push(String::from_utf8(row).unwrap());
    }
    rows
}

#[pymodule]
fn _dynaparser_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(parse_block, m)?)?;
    m.add_function(wrap_pyfunction!(scan_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(format_table_rows, m)?)?;
    m.add_function(wrap_pyfunction!(format_table_text, m)?)?;
    tetmesh::register(m)?;
    gridmesh::register(m)?;
    Ok(())
}
