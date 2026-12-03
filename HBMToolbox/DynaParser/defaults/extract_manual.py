"""Extract the documented field defaults from the LS-DYNA keyword manuals.

The deck comparison (:mod:`HBMToolbox.DynaParser.compare`) needs to know what a
blank field stands for. The manual says: every card has a table of its
variables with a ``Default`` row. This script reads those tables from the
text of the manual PDFs and writes ``r16.json`` next to it -- only the facts
(keyword, field, value), never the manual's text.

Run by hand when a new manual version arrives (never at import; it needs
``pdftotext`` from poppler)::

    python -m HBMToolbox.DynaParser.defaults.extract_manual \\
        Documentations/LS-DYNA_Manual_Vol_I_R16.pdf \\
        Documentations/LS-DYNA_Manual_Vol_II_R16.pdf

``--version R17`` names another release (and ``--output`` the file); a ``.txt``
argument is taken as already-extracted ``pdftotext -layout`` output.

What goes in -- only what could be verified:

* A table is read as ``Card N / Variable / Type / Default`` rows; each default
  is assigned to the variable nearest to it by character position (the mean of
  the Variable and the Type entry of a column). The assignment has to be
  one-to-one, in order, with a clear margin to the next variable, and the Type
  row must have as many entries as the Variable row -- else the card is skipped
  (``ambiguous alignment``). ``LCO or A1`` and ``I, F or C`` are one column; a
  default made of words only (``required``, ``not used``) is no number and
  takes no part in the alignment.
* The keyword is the one(s) named in the page header. The card must be one of
  *our* cards of that keyword's class: the manual's variable names (lowercased,
  renamed by :data:`ALIASES` where checked) and the card's field names have to
  agree, in order, over the shorter of the two (gaps -- ``reserved`` and
  ``unused*`` fields -- do not count). Otherwise the card is counted as a
  mismatch and nothing is taken from it.
* Only plain numbers are defaults (``0``, ``0.0``, ``1.E+20``, ``-1``); ``none``,
  ``Rem 3``, ``see ...``, ``T1`` and every other text are not. The value gets the
  type of our field (int, real). A power of ten the text lost its raised exponent
  of (``1020`` for 10^20) is recovered from the PDF's word boxes
  (:func:`_page_powers`) when the input is a PDF, else not taken.
* A card the Card Summary makes conditional on a value (``Include this card if
  ELFORM = 2``) is taken too: its default says what the field is when blank
  wherever the field is read. A field with different defaults on several cards
  of one keyword is dropped (no claim). Contact cards numbered 4 and up belong
  to single contact types and are skipped.
* Where the table has no ``Default`` row or ``↓`` (Appendix V of the manual: "see
  the variable list"), the variable list is read: one value line labelled
  ``(default)``, or an unconditional sentence "The default is <n>" (see
  :func:`_default_in_text`).
* ``zero_means_default``: a field whose variable text says that an explicit 0 is
  read as the default (:func:`says_zero_is_default`); stored beside the
  defaults, ``--phrases FILE`` writes the phrases for review.

The result is ``{"manual": {...header...}, "keywords": {"*MAT_001": {"pr": 0.0,
...}}, "zero_means_default": {"*DEFINE_CURVE": ["sfa", "sfo"]}}``, keys sorted, so a
rerun gives an identical file.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from . import card_fields

DEFAULTS_DIR = Path(__file__).resolve().parent

_FOOTER = re.compile(r"R16@\w+ \(|R\d+@\w+ \(")
_TABLE_START = re.compile(r"^\s*Card\s+(.+?)\s+1\s+2(?:\s|$)")
_SUMMARY = re.compile(r"^Card\s+([0-9][0-9A-Za-z.]*|[A-Z])\.\s+(.*)$")
_NUMBER = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?$")
_KEYWORD_TOKEN = re.compile(r"\*[A-Z0-9][A-Z0-9_\-]*")
# A power of ten the PDF lost the superscript of ("1020" is 10^20, "10-8" is 10^-8): no
# number at all. 100 and 1000 are what they look like.
_LOST_POWER = re.compile(r"^[+-]?10\d{1,2}$")
_RELATION = re.compile(r"[=<>≠≥≤]|\b(?:GT|LT|GE|LE|EQ|NE)\.")


# -- text ---------------------------------------------------------------------- #

def pdf_text(path: Path) -> list[str]:
    """The ``pdftotext -layout`` lines of a PDF (a ``.txt`` is read as it is).

    The layout text prints a power of ten without its raised exponent
    (``10`` and a superscript ``20`` come out as ``1020``). For a PDF the word
    boxes (``pdftotext -bbox-layout``) tell them apart -- the exponent is a
    smaller word standing right after the ``10`` -- and a ``Default`` row's
    ``1020`` is rewritten as ``1E20`` (same width, so the columns stay), see
    :func:`_recover_powers`.
    """
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf8").split("\n")
    with tempfile.TemporaryDirectory() as tmp:
        out, boxes = Path(tmp) / "manual.txt", Path(tmp) / "boxes.html"
        subprocess.run(["pdftotext", "-layout", str(path), str(out)], check=True)
        subprocess.run(["pdftotext", "-bbox-layout", str(path), str(boxes)], check=True)
        pages = out.read_text(encoding="utf8").split("\f")
        powers = _page_powers(boxes.read_text(encoding="utf8"))
    if len(powers) != len(pages) and len(powers) != len(pages) - 1:
        return "\f".join(pages).split("\n")           # the pages do not line up: no recovery
    pages = [_recover_powers(page, powers[i] if i < len(powers) else None)
             for i, page in enumerate(pages)]
    return "\f".join(pages).split("\n")


_BOX_WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" '
                       r'yMax="([\d.]+)">([^<]*)</word>')
_EXPONENT = re.compile(r"^[-\u2212]?\d{1,3}$")


def _page_powers(html: str) -> list[tuple[dict, set]]:
    """Per page: ``({"1020": "1E20", ...}, {plain words that look like a lost power})``.

    A power of ten is a word ``10`` followed at once (a gap of at most two points)
    by a word of at most 80 % of its height standing higher. The exponent must be
    digits (a minus sign allowed). A string that also occurs as an ordinary word
    on the page (a genuine 1020) is ambiguous and recovered nowhere on it.
    """
    result = []
    for page in html.split("<page ")[1:]:
        words = [(float(a), float(b), float(c), float(d), t)
                 for a, b, c, d, t in _BOX_WORD.findall(page)]
        found: dict[str, str] = {}
        plain: set[str] = set()
        for i, (_x0, y0, x1, y1, text) in enumerate(words):
            if _LOST_POWER_TEXT.match(text) or re.match(r"^10[-\u2212]\d{1,2}$", text):
                plain.add(text.replace("\u2212", "-"))
            if text != "10" or i + 1 >= len(words):
                continue
            nx0, ny0, nx1, ny1, exp = words[i + 1]
            if (_EXPONENT.match(exp) and abs(nx0 - x1) <= 2.0
                    and (ny1 - ny0) <= 0.8 * (y1 - y0) and ny0 <= y0 + 0.5 and ny1 < y1):
                exp = exp.replace("\u2212", "-")
                found["10" + exp] = f"1E{exp}"
        result.append((found, plain))
    return result


_LOST_POWER_TEXT = re.compile(r"^[+-]?10\d{1,2}$")


def _power_of(token: str, usable: dict) -> str:
    sign = token[0] if token[0] in "+-" else ""
    return sign + usable.get(token.lstrip("+-"), token.lstrip("+-"))


def _recover_powers(page: str, powers) -> str:
    """The page with each ``Default`` row's lost power of ten written as ``1E<exp>``."""
    if not powers or not powers[0]:
        return page
    found, plain = powers
    usable = {k: v for k, v in found.items() if k not in plain}
    if not usable:
        return page
    lines = page.split("\n")
    for i, line in enumerate(lines):
        if re.match(r"^\s*Defaults?\b", line):
            lines[i] = re.sub(r"(?<![\w.])[-+]?10[-]?\d{1,3}(?![\w.])",
                              lambda m: _power_of(m.group(), usable), line)
    return "\n".join(lines)


# -- parsing the manual -------------------------------------------------------- #

def _header_names(line: str) -> tuple[str, ...]:
    """The specific keyword names of a page header (``*MAT_001   *MAT_ELASTIC``).

    The family on the other side (``*SECTION`` beside ``*SECTION_BEAM``) is
    dropped: a name that is the start of another name of the header.
    """
    if "RESTART INPUT DATA" in line:
        return ()
    names = _KEYWORD_TOKEN.findall(line)
    return tuple(sorted(n for n in set(names)
                        if not any(m != n and m.startswith(n + "_") for m in names)))


def _condition(text: str) -> str:
    """``"always"``, ``"option"`` or ``"value"`` for a Card Summary sentence."""
    first = re.split(r"(?<=[a-z0-9)])\.\s", text + " ", maxsplit=1)[0]
    if re.match(r"^This card is (required|optional)\b", first) and not re.search(
            r"\b(if|when|for|only|read)\b", first):
        return "always"
    if _RELATION.search(first) or re.search(r"\b(Include|Card)\b.*\b(for|as many|sets)\b", first):
        return "value"
    if re.search(r"\b(keyword|option)\b", first, re.I):
        return "option"
    return "value"


def _tokens(line: str, label_end: int) -> list[tuple[int, int, str]]:
    """``(start, end, text)`` of the words of a table row after its label."""
    masked = " " * label_end + line[label_end:]
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", masked)]


def _join_slashes(tokens: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """``QR / IRID`` is one variable name (two names of one column)."""
    out: list[list] = []
    glue = False
    for start, end, text in tokens:
        if out and (glue or text.startswith("/")):
            out[-1][1], out[-1][2] = end, out[-1][2] + text
        else:
            out.append([start, end, text])
        glue = text.endswith("/")
    return [tuple(t) for t in out]


def _join_or(tokens: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """``LCO or A1`` / ``I, F or C`` is one name (one column): joined with a slash."""
    out: list[list] = []
    glue = False
    for start, end, text in tokens:
        if out and (glue or text == "or"):
            if text == "or":
                out[-1][1] = end
                glue = True
                continue
            out[-1][1], out[-1][2] = end, out[-1][2].rstrip(",") + "/" + text
            glue = False
        else:
            if out and out[-1][2].endswith(",") and not glue and text in ("F", "I", "A", "C"):
                out[-1][1], out[-1][2] = end, out[-1][2].rstrip(",") + "/" + text
            else:
                out.append([start, end, text])
            glue = False
    return [tuple(t) for t in out]


def _groups(tokens: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Join words one space apart when one of them is not a number (``all nodes``)."""
    out: list[list] = []
    for start, end, text in tokens:
        if out and start - out[-1][1] == 1 and not (
                _NUMBER.match(text) and _NUMBER.match(out[-1][2])):
            out[-1][1], out[-1][2] = end, out[-1][2] + " " + text
        else:
            out.append([start, end, text])
    return [tuple(g) for g in out]


def _align(variables, defaults, types=None, words=False) -> list[str | None] | None:
    """The default text of each variable, or ``None`` if the alignment is not clear.

    A column is located by its Variable name and, when the Type row has one
    entry per variable, by the mean of the two (a long name and a one-letter
    type sit differently in their column; both are centred on it). A default
    made of words only (``required``, ``not used``, ``inactive``) states no
    number, so where it sits does not matter and it is left out of the
    alignment: the numbers around it are aligned on their own.
    """
    centres = [(s + e) / 2 for s, e, _ in variables]
    if types is not None and len(types) == len(variables):
        centres = [(c + (t[0] + t[1]) / 2) / 2 for c, t in zip(centres, types, strict=True)]
    defaults = defaults if words else [d for d in defaults
                if re.search(r"\d", d[2]) or d[2] in ("↓",) or re.match(r"^Rem\b", d[2])]
    if len(centres) > 1:
        pitch = statistics.median(b - a for a, b in zip(centres, centres[1:], strict=False))
    else:
        pitch = 10.0
    pitch = max(pitch, 6.0)
    cells: list[str | None] = [None] * len(variables)
    last = -1
    for s, e, text in defaults:
        if " " in text and any(_NUMBER.match(w) for w in text.split()) and not re.search(
                r"Rem|×", text):
            return None                      # a number glued to a word: which column?
        c = (s + e) / 2
        dist = sorted((abs(c - v), i) for i, v in enumerate(centres))
        best, index = dist[0]
        if best > 0.45 * pitch:
            return None
        if len(dist) > 1 and dist[1][0] - best < 0.25 * pitch:
            return None
        if index <= last or cells[index] is not None:
            return None
        cells[index] = text
        last = index
    return cells


def parse_tables(lines: list[str], stats: Counter, rejected: list | None = None) -> list[dict]:
    """Every ``Card / Variable / Default`` table: names, label, condition, defaults."""
    tables = []
    names: tuple[str, ...] = ()
    summary: dict[str, str | None] = {}
    seen_names: tuple[str, ...] = ()
    i = 0
    while i < len(lines):
        line = lines[i]
        if _FOOTER.search(line):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines):
                names = _header_names(lines[j])
                if names != seen_names:
                    summary = {}
                    seen_names = names
            i += 1
            continue
        m = _SUMMARY.match(line)
        if m:
            text, j = m.group(2), i + 1
            while j < len(lines) and lines[j].strip() and not lines[j].startswith("Card "):
                text += " " + lines[j].strip()
                j += 1
            label = m.group(1)
            summary[label] = None if label in summary else _condition(text)
            i += 1
            continue
        m = _TABLE_START.match(line)
        if not m:
            i += 1
            continue
        label = m.group(1).strip()
        start = i
        var = typ = dflt = None
        j = i + 1
        while j < len(lines) and j < i + 14:
            row = lines[j]
            if re.match(r"^\s*Variable\b", row) and var is None:
                var = row
            elif re.match(r"^\s*Type\b", row) and var is not None and typ is None:
                typ = row
            elif re.match(r"^\s*Defaults?\b", row) and var is not None:
                dflt = row
                break
            elif re.match(r"^\s*(VARIABLE|Card\s)", row):
                break
            j += 1
        i = max(j, i + 1)
        stats["tables"] += 1
        if not names:
            stats["skipped: no keyword in page header (restart data etc.)"] += 1
            continue
        if var is None or typ is None:
            stats["skipped: no Variable/Type rows"] += 1
            continue
        variables = _join_or(_join_slashes(_tokens(var, re.match(r"^\s*Variable", var).end())))
        types = _join_or(_tokens(typ, re.match(r"^\s*Type", typ).end()))
        # The row of defaults is often missing (Appendix V of the manual): the
        # variable list then states them, or none.
        defaults = (_groups(_tokens(dflt, re.match(r"^\s*Defaults?", dflt).end()))
                    if dflt is not None else [])
        if not variables or len(types) != len(variables):
            stats["skipped: ambiguous alignment (variable/type rows differ)"] += 1
            if rejected is not None:
                rejected.append({"names": names, "label": label, "line": start, "why": "types",
                                 "variables": variables, "types": types, "defaults": defaults})
            continue
        cells = _align(variables, defaults, types)
        if cells is None:
            stats["skipped: ambiguous alignment"] += 1
            if rejected is not None:
                rejected.append({"names": names, "label": label, "line": start, "why": "align",
                                 "variables": variables, "types": types, "defaults": defaults})
            continue
        if not summary:
            condition = "nosummary"
        else:
            condition = summary.get(label) or "unknown"
        # what the card states in words too ("none", "required"), where that can be
        # told apart: only to notice that another card gives the field another default
        said = _align(variables, defaults, types, words=True)
        tables.append({"names": names, "label": label, "condition": condition,
                       "has_row": dflt is not None,
                       "variables": [v[2] for v in variables], "cells": cells,
                       "said": cells if said is None else said, "line": start})
    return tables


# -- what the variable list says -------------------------------------------------------- #

_ENTRY = re.compile(r"^ {0,12}([A-Z][A-Z0-9_]*(?:\s*[/,]\s*[A-Z][A-Z0-9_]*)*)\s{2,}(\S.*)$")
_STOP = re.compile(r"^\s*(Remarks?\b|Revision information\b)")


def _descriptions(lines: list[str],
                  across_pages: bool = False) -> dict[tuple, dict[str, list[str]]]:
    """``{keyword names: {VARIABLE: [text, ...]}}`` of every variable list in the manual.

    A variable list (``VARIABLE  DESCRIPTION``) follows its card table, or -- for
    a keyword with many cards (the contacts) -- the whole group of tables. It is
    therefore filed by keyword, not by table; a name described more than once
    (on two cards) keeps every text. ``across_pages``: the repeated ``VARIABLE
    DESCRIPTION`` heading at the top of a page does not end the entry it
    continues, nor does an indented line starting with "Remark" (``See\n
    Remark 10.``) (the option lists need whole entries; the defaults keep the old
    reading).
    """
    pool: dict[tuple, dict[str, list[str]]] = {}
    names: tuple[str, ...] = ()
    reading = False
    current: list[str] | None = None
    column = None                       # where the texts of this list start
    i = 0
    while i < len(lines):
        line = lines[i].lstrip("\f")
        i += 1
        if _FOOTER.search(line):
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines):
                new = _header_names(lines[j].lstrip("\f"))
                if new != names:
                    reading = False
                names = new
            continue
        if re.match(r"^\s*VARIABLE\s+DESCRIPTION\b", line):
            reading, column = True, None
            if not across_pages:
                current = None
            continue
        if _TABLE_START.match(line) or (
                _STOP.match(line) and not (across_pages and line.startswith("   "))
        ) or re.match(
                r"^\s*(Card Summary|Data Card Def)", line):
            reading, current = False, None
            continue
        if not reading or not names or not line.strip() or re.match(r"^\*[A-Z]", line):
            continue
        m = _ENTRY.match(line)
        if m and len(line) - len(line.lstrip()) < 12 and m.start(2) >= 10 and (
                column is None or abs(m.start(2) - column) <= 2):
            column = m.start(2) if column is None else column
            current = [m.group(2).strip()]
            for name in (n.strip() for n in re.split(r"[/,]", m.group(1))):
                pool.setdefault(names, {}).setdefault(name, []).append(current)
        elif current is not None:
            current.append(line.strip())
    return {n: {v: [" ".join(t) for t in texts] for v, texts in entries.items()}
            for n, entries in pool.items()}


_NUM_IN_TEXT = re.compile(r"(?<![\w.])[-+]?(?:10[-\u2212]\d+|\d+\.?\d*(?:[eE][-+]?\d+)?)(?![\w])")
_EQ_ZERO = re.compile(r"\bEQ\.0(?:\.0*)?\s*:\s*(.*?)(?=\s(?:EQ|GT|LT|GE|LE|NE)\.[-\d]|$)")
_IF_ZERO = re.compile(r"\b(?:[Ii]f|[Ww]hen)\s+(?:set\s+to\s+|input\s+as\s+|specified\s+as\s+|"
                      r"defined\s+as\s+|left\s+blank\s+or\s+|blank\s+or\s+)?(?:zero|0|0\.0)\b"
                      r"\s*[,;]?\s*(?:then\s+)?(.*?)(?:\.(?=\s+[A-Z(]|\s*$)|$)")
# "the default is used / defaults to X / default value X / use the default"
_SAYS_DEFAULT = re.compile(
    r"\b(?:defaults?\s+to|defaulted\s+to|default\s+is\s+(?:used|applied|set)|the\s+default"
    r"\s+(?:value\s+)?(?:is|of|=)|the\s+default\s+value\s+(?=[-+\d])|default\s+values?\s+"
    r"(?:is|are)\s+(?:used|applied)|(?:use|uses|used|using)\s+(?:the\s+)?default\s+(?:value\b)?|"
    r"set\s+to\s+(?:the\s+)?default|(?:reset|set)\s+to\s+(?:the\s+)?default|default\s+set\s+to|"
    r"default\s+(?:value\s+)?=)", re.I)
_IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")


def _numbers(text: str) -> list[float]:
    found = []
    for token in _NUM_IN_TEXT.findall(text):
        t = token.replace("\u2212", "-")
        if re.match(r"^[-+]?10-\d+$", t):
            found.append(10.0 ** -int(t.split("-")[1]))
        else:
            try:
                found.append(float(t))
            except ValueError:
                pass
    return found


def says_zero_is_default(description: str, field: str, default: float) -> str | None:
    """The phrase of a field's variable text that makes an explicit 0 the default, else ``None``.

    Accepted, and nothing else:

    * an ``EQ.0:`` (or ``EQ.0.0:``) value line saying the default is used
      (``Default to 1.0``, ``Use default value 10-6``, ``Default values are used``);
      a plain ``(default)`` label does not -- it says 0 is the default, not
      that it is read as one;
    * a sentence ``If zero, ...`` / ``If set to zero, ...`` / ``If left blank or
      zero, ...`` whose clause says the default is used (``the default is 6``,
      ``MAXPAR defaults to 1.025``, ``use the default``).

    In both, any number the clause names must be the table's default, no other
    variable name may occur in it (``the default curve ID LCIDF``), and the
    statement must be unqualified (``for most ...``, ``the exceptions are ...``
    is not).
    """
    text = re.sub(r"(\w)- (\w)", r"\1\2", description)
    clauses = [(m.group(1), text[m.start():m.end() + 150]) for m in _EQ_ZERO.finditer(text)]
    clauses += [(m.group(1), text[m.start():m.end() + 150]) for m in _IF_ZERO.finditer(text)]
    for clause, around in clauses:
        if not _SAYS_DEFAULT.search(clause):
            continue
        if re.search(r"\bmost\b|\bexcept|\bexception", around, re.I):
            continue                     # "for most contact options; the exceptions are ..."
        if any(name != field.upper() for name in _IDENTIFIER.findall(clause)
               if name not in ("EQ", "GT", "LT", "GE", "LE", "NE")):
            continue
        numbers = _numbers(clause)
        if numbers and not any(abs(n - default) <= 1e-9 * max(1.0, abs(default)) for n in numbers):
            continue
        return clause.strip()
    return None


_VALUE_LINE = re.compile(r"\bEQ\.(-?\d+(?:\.\d*)?)\s*:\s*(.*?)(?=\s(?:EQ|GT|LT|GE|LE|NE)\.[-\d]|$)")
_DEFAULT_LABEL = re.compile(
    r"\((?:the\s+)?default\)|[,;]\s*default\.?\s*$|^(?:the\s+)?default(?:\.\s|\.?$)", re.I)
_PROSE_NUMBER = r"(zero|[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)(?![\w.]*\d|\w)"
_PROSE_DEFAULT = re.compile(
    r"(?:\bthe\s+)?\bdefault(?:\s+value)?\s*(?:is|=|:|of)\s*(?:set\s+to\s+)?" + _PROSE_NUMBER
    + r"|\bdefaults?\s+to\s+" + _PROSE_NUMBER
    + r"|\(default\s*(?:=|is)?\s*" + _PROSE_NUMBER + r"\s*\)", re.I)
_CONDITIONAL = re.compile(r"\b(?:if|when|unless|except|otherwise|depend\w*|whichever|or|for|"
                          r"only|and|but|than)\b", re.I)


def _default_in_text(text: str, field: str) -> str | None:
    """The default one variable's text states, as the number's text, else ``None``.

    The variable list is where the manual states a default the table has no row
    for (Appendix V, "Default Values for Data Cards", point 1). Only the plain,
    unconditional statements are taken:

    * exactly one value line ``EQ.<n>: ...`` carries the label ``(default)``
      (``EQ.0.0: Do not eliminate compressive stresses (default).``) -- the
      value ``<n>``;
    * else a sentence that is no more than ``The default is <n>.`` /
      ``Default = <n>`` / ``defaults to <n>`` / ``(default = <n>)`` -- no
      condition in it (``if``, ``for``, ``or``, ``and``, ``only``, ...) and no
      other variable name.

    Two statements that name different values, or anything else, give ``None``.
    """
    if len(text) > 1500:
        return None                      # a long list of options: which default is which?
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)
    labelled = {m.group(1) for m in _VALUE_LINE.finditer(text)
                if _DEFAULT_LABEL.search(m.group(2).strip())}
    found: set[str] = set()
    if len(labelled) == 1:
        found.update(labelled)
    elif len(labelled) > 1:
        return None
    for sentence in re.split(r"(?<=[a-z0-9\)])\.\s+(?=[A-Z])", text):
        for m in _PROSE_DEFAULT.finditer(sentence):
            value = next(g for g in m.groups() if g)
            before = sentence[:m.start()]
            after = sentence[m.end():]
            if _CONDITIONAL.search(before) or _CONDITIONAL.search(after):
                continue
            if any(name != field.upper() for name in _IDENTIFIER.findall(sentence)):
                continue
            found.add("0" if value.lower() == "zero" else value)
    if len(found) != 1:
        return None
    value = found.pop()
    return None if _LOST_POWER.match(value) and value != "100" else value


def description_default(texts: list[str], field: str) -> str | None:
    """:func:`_default_in_text` over every text a name has (two cards): they must agree."""
    values = {_default_in_text(t, field) for t in texts} - {None}
    return values.pop() if len(values) == 1 else None


# -- matching our cards -------------------------------------------------------- #

def _our_names(card) -> list[str]:
    return [f.name for f in card_fields.real_fields(card)]


#: Where the manual's variable name is not ours: ``{keyword: {manual name: our field}}``.
#: Only renames checked against the manual -- the same position on the card, the same
#: meaning (the contact manual calls the slave/master side "A" and "B", our contact
#: keeps the classic ``ssid``/``msid``, ``sfs``/``sfm`` spelling). Never a guess.
ALIASES: dict[str, dict[str, str]] = {
    "*CONTACT_": {
        "surfa": "ssid", "surfb": "msid",
        "surfatyp": "sstyp", "surfbtyp": "mstyp",
        "saboxid": "sboxid", "sbboxid": "mboxid", "sapr": "spr", "sbpr": "mpr",
        "sfsa": "sfs", "sfsb": "sfm", "sast": "sst", "sbst": "mst",
        "sfsat": "sfst", "sfsbt": "sfmt",
    },
}


def _name_matches(manual: str, ours: str, aliases: dict | None = None) -> bool:
    aliases = aliases or {}
    manual, ours = manual.lower(), ours.lower()
    manual = "/".join(aliases.get(part, part) for part in manual.split("/"))
    return manual == ours or ours in manual.split("/")


def _find_card(cls, variables: list[str], aliases: dict | None = None):
    """Our card whose real fields agree with the manual's variables, in order."""
    found = None
    for card, kind in card_fields.cards_with_kind(cls):
        ours = _our_names(card)
        n = min(len(ours), len(variables))
        if n == 0 or (n < 2 and len(ours) != len(variables)):
            continue
        if all(_name_matches(v, o, aliases) for v, o in zip(variables[:n], ours[:n], strict=True)):
            if found is None or len(ours) == len(variables):
                found = (card, kind)
    return found


def _typed(text: str, field):
    """The number ``text`` stands for as a ``field`` value, or ``None``."""
    from ..core.field import number
    t = text.replace("D", "E").replace("d", "e")
    if not _NUMBER.match(text) or (_LOST_POWER.match(text) and text not in ("100",)):
        return None
    try:
        value = float(t)
    except ValueError:
        return None
    integral = re.match(r"^[+-]?\d+$", text) is not None
    if field.ftype is int:
        return int(value) if value == int(value) else None
    if field.ftype is float:
        return value
    if field.ftype is number:
        return int(value) if integral else value
    return None


def extract(lines: list[str], stats: Counter | None = None,
            mismatches: list | None = None, zeros: dict | None = None) -> dict[str, dict]:
    """``{keyword name: {field: default}}`` from the text of a manual.

    ``zeros``, if given, is filled with ``{keyword name: {field: phrase}}``: the
    fields whose text proves that an explicit 0 means the default
    (:func:`says_zero_is_default`).
    """
    from ..core import registry
    stats = Counter() if stats is None else stats
    collected: dict[str, dict] = {}
    tables = parse_tables(lines, stats)
    described = _descriptions(lines)
    for table in tables:
        table["said"] = list(table["said"])
        for index, (variable, cell) in enumerate(zip(table["variables"], table["cells"],
                                                       strict=True)):
            if cell is None or cell == "\u2193":
                texts = _description_of(described.get(table["names"], {}), variable)
                value = description_default(texts, variable.split("/")[0]) if texts else None
                if value is not None:
                    table["cells"][index] = table["said"][index] = value
                    stats["default stated by the variable list"] += 1
    # Every default the manual states for a field name of a keyword, on any card
    # (conditional ones too): a name the keyword gives two defaults has none.
    claims: dict[str, dict[str, set]] = {}
    for table in tables:
        for name in table["names"]:
            seen = claims.setdefault(_store_name(name), {})
            for variable, text in zip(table["variables"], table["said"], strict=True):
                if text is None:
                    continue
                norm = ("n", float(text.replace("D", "E"))) if (
                    _NUMBER.match(text) and not _LOST_POWER.match(text)) else ("t", text)
                for part in variable.lower().split("/"):
                    seen.setdefault(part, set()).add(norm)
    for table in tables:
        # A card read only for some value (``ELFORM = 2``) is taken like any other: its
        # default says what the field is when blank wherever the field is read, as far
        # as the field means the same on every card of the keyword (the pool below drops
        # a field with different defaults on several cards) and one of our cards has
        # the manual's fields.
        if table["condition"] == "unknown":
            stats["skipped: card not in the Card Summary"] += 1
            continue
        matched_any = False
        for name in table["names"]:
            cls, _ = registry.resolve(name)
            if cls is None:
                stats["skipped: keyword not supported"] += 1
                continue
            aliases = ALIASES.get(_store_name(name))
            found = _find_card(cls, table["variables"], aliases)
            if found is None:
                stats["mismatched: no card of ours has these fields"] += 1
                if mismatches is not None:
                    mismatches.append((name, table["label"], table["variables"],
                                       table["cells"], cls))
                continue
            card, kind = found
            if table["condition"] == "nosummary" and name.startswith("*CONTACT_OPTION1_"):
                # one generic contact section: cards 1 to 3 and A to G are read for
                # every contact type, the cards numbered 4 and up belong to single types
                if table["label"] not in _CONTACT_CARDS:
                    stats["skipped: contact card of a single contact type"] += 1
                    continue
            matched_any = True
            fields = {f.name.lower(): f for f in _fields_of(card)}
            pool = collected.setdefault(_store_name(name), {})
            for variable, text in zip(table["variables"], table["cells"], strict=True):
                field = _field_for(variable, fields, aliases)
                if field is None or text is None:
                    continue
                value = _typed(text, field)
                if value is None:
                    stats["field default not a plain number"] += 1
                    continue
                key = field.name.lower()
                if key in pool and pool[key] != value:
                    pool[key] = _AMBIGUOUS
                else:
                    pool.setdefault(key, value)
                if zeros is not None and value != 0:
                    texts = _description_of(described.get(table["names"], {}), variable)
                    phrases = [says_zero_is_default(t, key, float(value)) for t in texts]
                    phrase = phrases[0] if texts and all(phrases) else None
                    if phrase:
                        zeros.setdefault(_store_name(name), {})[key] = phrase
        stats["matched cards" if matched_any else "unmatched cards"] += 1
        if matched_any and table["condition"] == "value":
            stats["  of them conditional on a value (taken)"] += 1
    result = {}
    for name, pool in collected.items():
        said = claims.get(name, {})
        clean = {k: v for k, v in sorted(pool.items())
                 if v is not _AMBIGUOUS and len(said.get(k, ())) <= 1}
        stats["dropped: same field, different defaults on several cards"] += (
            len(pool) - len(clean))
        if clean:
            result[name] = clean
    if zeros is not None:
        for name in list(zeros):
            kept = {k: v for k, v in zeros[name].items() if k in result.get(name, {})}
            if kept:
                zeros[name] = kept
            else:
                del zeros[name]
    return result


_AMBIGUOUS = object()


def _description_of(descriptions: dict, variable: str) -> list[str]:
    for part in variable.split("/"):
        if part.upper() in descriptions:
            return descriptions[part.upper()]
    return []

#: The contact manual states one generic ``*CONTACT_OPTION1_{OPTION2}...``: the
#: three mandatory cards and optional cards A to G (the cards numbered 4 and up
#: belong to single contact types) read for every contact type.
_CONTACT_CARDS = frozenset("1 2 3 A B C D E F G".split())


def _store_name(name: str) -> str:
    """The name a keyword's defaults are filed under (``*CONTACT_OPTION1_`` is ``*CONTACT_``,
    which the registry resolves to the contact family)."""
    return re.sub(r"OPTION\d*_?$", "", name)


def _fields_of(card):
    return card_fields.real_fields(card)


def _field_for(variable: str, fields: dict, aliases: dict | None = None):
    aliases = aliases or {}
    v = "/".join(aliases.get(part, part) for part in variable.lower().split("/"))
    if v in fields:
        return fields[v]
    for part in v.split("/"):
        if part in fields:
            return fields[part]
    return None


# -- main ---------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("manuals", nargs="+", type=Path,
                        help="manual PDFs (or pdftotext -layout .txt files)")
    parser.add_argument("--version", default="R16")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--phrases", type=Path, default=None,
                        help="write the manual phrases behind zero_means_default here (to review)")
    args = parser.parse_args(argv)
    output = args.output or DEFAULTS_DIR / f"{args.version.lower()}.json"

    import HBMToolbox.DynaParser  # noqa: F401  (registers the keyword classes)

    stats: Counter = Counter()
    keywords: dict[str, dict] = {}
    zero_phrases: dict[str, dict] = {}
    for path in args.manuals:
        zeros: dict[str, dict] = {}
        for name, fields in extract(pdf_text(path), stats, zeros=zeros).items():
            keywords.setdefault(name, {}).update(fields)
        for name, fields in zeros.items():
            zero_phrases.setdefault(name, {}).update(fields)
    keywords = dict(sorted(keywords.items()))
    zero_means_default = {name: sorted(fields) for name, fields in sorted(zero_phrases.items())}
    if args.phrases:
        args.phrases.write_text(
            json.dumps(zero_phrases, indent=1, sort_keys=True, ensure_ascii=False),
            encoding="utf8")
    data = {
        "manual": {
            "version": args.version,
            "sources": sorted(p.name for p in args.manuals),
            "extracted": datetime.date.today().isoformat(),
            "keywords": len(keywords),
            "fields": sum(len(v) for v in keywords.values()),
            "zero_means_default_fields": sum(len(v) for v in zero_means_default.values()),
            "statistics": dict(sorted(stats.items())),
        },
        "keywords": keywords,
        "zero_means_default": zero_means_default,
    }
    output.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf8")
    print(f"{output}: {data['manual']['keywords']} keywords, "
          f"{data['manual']['fields']} fields")
    for key, value in sorted(stats.items()):
        print(f"  {value:6d}  {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
