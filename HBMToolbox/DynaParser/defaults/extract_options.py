"""Extract the option lists of coded fields from the LS-DYNA keyword manual.

Many fields are codes: the variable description lists the values (``EQ.0: INID
is a node ID``, ``GT.0: Part ID``). A GUI offers them in a context menu. This
reads the variable lists exactly as :mod:`.extract_manual` does (same card
tables, same matching of manual variables to *our* fields) and writes
``options_r16.json`` next to it. Run by hand, never at import (needs
``pdftotext``)::

    python -m HBMToolbox.DynaParser.defaults.extract_options \\
        Documentations/LS-DYNA_Manual_Vol_I_R16.pdf

What goes in:

* a field with at least two ``EQ`` entries, or one ``EQ`` and one relation entry
  (``GT``, ``LT``, ``GE``, ``LE``, ``NE``);
* the code as the manual writes the value (``"0"``, ``"-1"``, ``"2.0"``) for
  ``EQ``, ``"GT.0"`` for a relation;
* only a short label per entry (:func:`shorten`): the first clause, at most
  :data:`MAX_LABEL` characters -- not the manual's text.

A field that two cards of the keyword describe differently gets no entry.
The file is ``{"manual": {...}, "keywords": {"*NAME": {"field": [[code,
text], ...]}}}``, keys sorted.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from . import card_fields
from . import extract_manual as em

#: Longest label, the ellipsis included.
MAX_LABEL = 60

_ENTRY = re.compile(r"(?<![\w.])(EQ|GT|LT|GE|LE|NE)\.\s*([-+]?\d+(?:\.\d*)?)(?:\.0*)?\s*:\s*")
_NEXT_RELATION = re.compile(r"(?<![\w.])(?:EQ|GT|LT|GE|LE|NE)\.-?[a-z]\b")   # "EQ.-n:" and the like
# a word the manual broke at the line end ("in-" "tegration"); after an axis
# the hyphen is the word's own ("xy-plane", "x- and y-axis")
_SOFT_HYPHEN = re.compile(r"(?<![A-Za-z])([xyzrstXYZRST]{1,2})-\s+(?:(and|or)\b)?"
                          r"|(?<=[a-z])-\s+(?=[a-z])|(?<=[A-Z])-\s+(?=[A-Z])")


def _join_hyphen(m: re.Match) -> str:
    if not m.group(1):
        return ""
    return m.group(1) + ("- " + m.group(2) if m.group(2) else "-")


_CLAUSE_END = re.compile(r"\.\s+(?=[A-Z(])|;\s|\s:\s")
# a heading the text ran into ("On Hysteresis Card", "Active Additional card for
# FORM = 4", "On Material Formulation: ..."); "reading of Card 8" is no heading
_HEADING = re.compile(r"\s+(?:[A-Z][a-z]+\s+){1,2}(?:Card\b(?!\s*\d)|card for\b|Formulation:)")


def shorten(text: str, limit: int = MAX_LABEL) -> str:
    """A short label: the first clause of ``text``, whitespace collapsed, cut at a word."""
    text = _SOFT_HYPHEN.sub(_join_hyphen, " ".join(unicodedata.normalize("NFKC", text).split()))
    m = _HEADING.search(text)
    if m:
        text = text[:m.start()]
    m = _NEXT_RELATION.search(text)
    if m:
        text = text[:m.start()]
    for m in _CLAUSE_END.finditer(text):
        if text.count("(", 0, m.start()) <= text.count(")", 0, m.start()):   # not inside ( )
            text = text[:m.start()]
            break
    text = text.strip().rstrip(".;:,").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0] if " " in text[:limit - 1] else text[:limit - 1]
    return cut.rstrip(" ,;:(-") + "\u2026"


def split_entries(description: str) -> list[tuple[str, str]]:
    """``[(code, short label)]`` of the ``EQ.n:`` / ``GT.n:`` ... entries of a variable text.

    An entry runs to the next one; the first of a repeated code wins.
    """
    found = list(_ENTRY.finditer(description))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(description)
        rel, num = m.group(1), m.group(2).lstrip("+")
        if num.endswith("."):
            num += "0"                                   # "EQ.1.:" is 1.0
        code = num if rel == "EQ" else f"{rel}.{num}"
        label = shorten(description[m.end():end])
        if label and all(code != c for c, _ in out):
            out.append((code, label))
    return out


def _qualifies(entries: list[tuple[str, str]]) -> bool:
    eq = sum(1 for c, _ in entries if not re.match(r"[A-Z]{2}\.", c))
    return eq >= 2 or (eq == 1 and len(entries) >= 2)


def _fields_of_class(cls) -> dict:
    """``{lowercase name: field}`` over every card of ``cls`` (the first card wins)."""
    fields: dict = {}
    for card in card_fields.cards_of(cls):
        for f in em._fields_of(card):
            fields.setdefault(f.name.lower(), f)
    return fields


def _resolve(name: str):
    """``(class, name to file it under)``; a manual name without its option
    (``*BOUNDARY_PRESCRIBED_MOTION``) is taken for the class that all registered
    names starting with it share, if there is exactly one."""
    from ..core import registry
    cls, _ = registry.resolve(name)
    if cls is not None:
        return cls, em._store_name(name)
    stems = sorted(k for k in registry._REGISTRY if k.startswith(name + "_"))
    classes = {registry._REGISTRY[k] for k in stems}
    if len(classes) == 1:
        return classes.pop(), stems[0]
    return None, name


def extract_options(lines: list[str], stats: Counter | None = None) -> dict[str, dict]:
    """``{keyword name: {field: [[code, label], ...]}}`` from the text of a manual.

    Every variable list of the manual is filed under the keyword names of its page
    header; a variable is matched to one of *our* fields of that keyword's class
    by name (:func:`.extract_manual._field_for`, with its aliases), on any card.
    """
    stats = Counter() if stats is None else stats
    pool: dict[str, dict] = {}
    for names, variables in em._descriptions(lines, across_pages=True).items():
        for name in names:
            cls, filed = _resolve(name)
            if cls is None:
                stats["variable lists of a keyword we do not support"] += 1
                continue
            aliases = em.ALIASES.get(em._store_name(name))
            fields = _fields_of_class(cls)
            into = pool.setdefault(filed, {})
            for variable, texts in variables.items():
                lists = [e for e in (split_entries(t) for t in texts) if _qualifies(e)]
                if not lists:
                    continue
                field = em._field_for(variable, fields, aliases)
                if field is None:
                    stats["variable without a field of ours (skipped)"] += 1
                    continue
                key = field.name.lower()
                for entries in lists:
                    listed = [list(e) for e in entries]
                    if key in into and into[key] is not None and into[key] != listed:
                        into[key] = None                 # two lists: no claim
                        stats["dropped: two different lists"] += 1
                    else:
                        into.setdefault(key, listed)
    result = {}
    for name, fields in sorted(pool.items()):
        clean = {k: v for k, v in sorted(fields.items()) if v}
        if clean:
            result[name] = clean
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("manuals", nargs="+", type=Path)
    parser.add_argument("--version", default="R16")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or em.DEFAULTS_DIR / f"options_{args.version.lower()}.json"

    import HBMToolbox.DynaParser  # noqa: F401  (registers the keyword classes)

    stats: Counter = Counter()
    keywords: dict[str, dict] = {}
    for path in args.manuals:
        for name, fields in extract_options(em.pdf_text(path), stats).items():
            keywords.setdefault(name, {}).update(fields)
    keywords = dict(sorted(keywords.items()))
    data = {
        "manual": {
            "version": args.version,
            "sources": sorted(p.name for p in args.manuals),
            "extracted": datetime.date.today().isoformat(),
            "keywords": len(keywords),
            "fields": sum(len(v) for v in keywords.values()),
            "statistics": dict(sorted(stats.items())),
        },
        "keywords": keywords,
    }
    output.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                      encoding="utf8")
    print(f"{output}: {data['manual']['keywords']} keywords, {data['manual']['fields']} fields")
    for key, value in sorted(stats.items()):
        print(f"  {value:6d}  {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
