"""Extract a short description per field from the LS-DYNA keyword manual.

A GUI shows it as a tooltip. This reads the variable lists exactly as
:mod:`.extract_options` does (same card tables, same matching of manual
variables to *our* fields) and writes ``descriptions_r16.json`` next to it. Run
by hand, never at import (needs ``pdftotext``)::

    python -m HBMToolbox.DynaParser.defaults.extract_descriptions \\
        Documentations/LS-DYNA_Manual_Vol_I_R16.pdf Documentations/LS-DYNA_Manual_Vol_II_R16.pdf

What goes in: for each field of ours that the manual's variable list describes,
the first sentence or clause of the description (:func:`describe`), cleaned of
soft hyphens, page furniture, headings run into the text and ``EQ.x:`` option
lists, at most :data:`MAX_DESCRIPTION` characters with the ellipsis -- a short
text, not the manual's wording. A field that two cards of the keyword describe
differently (after cleaning) gets none. The file is ``{"manual": {...},
"keywords": {"*NAME": {"field": "text"}}}``, keys sorted.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import extract_manual as em
from . import extract_options as eo

#: Longest description, the ellipsis included.
MAX_DESCRIPTION = 120

# page furniture that may run into the text of the last entry on a page
_FURNITURE = re.compile(
    r"\s*(?:LS-DYNA\s+R\d+\S*\s*(?:\(r:\d+\))?|\(r:\d+\)|\bVARIABLE\s+DESCRIPTION\b|"
    r"\bVolume\s+I+\b|\bKeyword\s+Manual\b).*$")
_PAGE_NO = re.compile(r"\s+\d+-\d+\s*(?:\([A-Z_ ]+\))?\s*$")
_OPTION_LIST = re.compile(r"(?<![\w.])(?:EQ|GT|LT|GE|LE|NE)\.\s*[-+]?[\w.]+\s*:")
_SEE = re.compile(r"^(?:See|Refer to)\b", re.I)
# formulas the PDF text turns to symbols: the description ends before them
_MATH = re.compile(r"[\u2044\u2215\u22ee\u2211\u221a\u2264\u2265\u221e\u2206\u2032=<>]")
_TAIL_SEE = re.compile(r"\s*(?:[,;(]\s*)?\(?\bsee\b[^()]*\)?$", re.I)
# A heading the text ran into: "... Inertia Card 3", "... Shell Element ID
# Cards", "... Optional Local Axes Cards for NAXES" (capitalised words before
# Card -- "on Card 2" is the text's own), and the next variable's row run in
# ("... HISVn Define the nth history variable"); "... Table ID Load Curve".
_RUN_IN = re.compile(r"\s+[A-Z][a-z]+(?:\s+[A-Z][A-Za-z]*){0,3}\s+Cards?\b.*$"
                     r"|\s+[A-Z]{2,}\w*\s+Define\s+the\b.*$"
                     r"|(?<=\bID)\s+Load\s+Curve$"
                     r"|\s+[A-Z]+\d+\s*-\s*[A-Z]+\d+\s+[A-Z].*$"     # "... N5 - N8 Mid-side nodes"
                     r"|\s+[A-Z]{2,}i\s+[A-Z][a-z].*$")                # "... MIDi Material ID of"
_HANGING = re.compile(r"\s+(?:and|or|the|of|a|an|to|for|in|if|with)$")   # a clause left hanging
# a field that two cards describe differently, where only one text is the one of our field
PREFER: dict[tuple[str, str], str] = {
    ("*CONTACT_", "fs"): r"^Static coe",
}


def describe(text: str, limit: int = MAX_DESCRIPTION) -> str:
    """The short description of a variable's manual text; ``""`` if nothing usable is left."""
    text = unicodedata.normalize("NFKC", text)        # math italics, ligatures
    text = re.sub(r"_-\s+", "_", text)                 # *DEFINE_- CURVE
    text = _FURNITURE.sub("", text)
    text = _PAGE_NO.sub("", text)
    m = _OPTION_LIST.search(text)
    if m:
        text = text[:m.start()]
    text = re.sub(r"\s*\((?:see|refer to)\b[^()]*\)", "", text, flags=re.I)
    m = re.search(r":\s", text)                      # "Radiation factor: sigma frad = ..."
    if m:
        text = text[:m.start()]
    m = _MATH.search(text)
    if m:
        text = text[:m.start()].rstrip(" ,(")
        head, comma, tail = text.rpartition(",")
        if comma and len(tail) <= 14 or text.count("(") > text.count(")"):
            text = head if comma else text.rsplit("(", 1)[0]
    text = _RUN_IN.sub("", text)
    text = _RUN_IN.sub("", eo.shorten(text, limit))      # and where the clause ends
    text = _TAIL_SEE.sub("", text).rstrip(" ,;:(")
    text = _HANGING.sub("", text)
    if re.search(r"\b(?:EQ|GT|LT|GE|LE|NE)\.", text):
        return ""
    if len(text) < 3 or _SEE.match(text) or not re.search(r"[A-Za-z]{3}", text):
        return ""
    return text


def _fields_of(cls) -> dict:
    """``{lowercase name: field}`` of ``cls``: its cards' fields -- and, for a
    bulk keyword read as columns (``*NODE``, ``*ELEMENT_*``), which has no
    cards, the columns its ``*_FIELDS`` lists name (``FIELDS``,
    ``THICKNESS_FIELDS``, ...), less the ``blank`` placeholders."""
    fields = dict(eo._fields_of_class(cls))
    for klass in cls.__mro__:
        for attr, value in vars(klass).items():
            if not (attr.endswith("FIELDS") and isinstance(value, (list, tuple))):
                continue
            for item in value:                  # names, or the fields themselves
                name = item if isinstance(item, str) else getattr(item, "name", None)
                if isinstance(name, str) and not name.lower().startswith("blank"):
                    fields.setdefault(name.lower(), SimpleNamespace(name=name))
    return fields


def _keys_for(variable: str, fields: dict, aliases) -> list[str]:
    """The fields of ours a manual variable describes: the one it names, or --
    for a variable standing for a numbered run (``Ni``: "Node i") -- each of
    ``n1``, ``n2``, ..."""
    field = em._field_for(variable, fields, aliases)
    if field is not None:
        return [field.name.lower()]
    m = re.fullmatch(r"([A-Za-z]+)i", variable.strip())
    if m:
        run = re.compile(re.escape(m.group(1).lower()) + r"\d+")
        return sorted((k for k in fields if run.fullmatch(k)), key=lambda k: (len(k), k))
    return []


def _file(into: dict, key: str, texts, prefer, stats: Counter) -> None:
    """Put the short form of ``texts`` (the variable's texts, one a card) under
    ``key`` -- none when two cards say different things."""
    if prefer:
        texts = [t for t in texts if re.search(prefer, t)] or texts
    for text in texts:
        short = describe(text)
        if not short:
            stats["variable text without a usable first clause"] += 1
            continue
        if key in into and into[key] is not None and into[key] != short:
            into[key] = None                         # two cards, two texts: no claim
            stats["dropped: two different texts"] += 1
        else:
            into.setdefault(key, short)


def extract_descriptions(lines: list[str], stats: Counter | None = None) -> dict[str, dict]:
    """``{keyword name: {field: text}}`` from the text of a manual (see :mod:`.extract_options`)."""
    stats = Counter() if stats is None else stats
    pool: dict[str, dict] = {}
    for names, variables in em._descriptions(lines, across_pages=True).items():
        for name in names:
            cls, filed = eo._resolve(name)
            if cls is None:
                continue
            aliases = em.ALIASES.get(em._store_name(name))
            fields = _fields_of(cls)
            into = pool.setdefault(filed, {})
            for variable, texts in variables.items():
                keys = _keys_for(variable, fields, aliases)
                if not keys:
                    stats["variable without a field of ours (skipped)"] += 1
                    continue
                for key in keys:
                    _file(into, key, texts, PREFER.get((filed, key)), stats)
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
    output = args.output or em.DEFAULTS_DIR / f"descriptions_{args.version.lower()}.json"

    import HBMToolbox.DynaParser  # noqa: F401  (registers the keyword classes)

    stats: Counter = Counter()
    keywords: dict[str, dict] = {}
    for path in args.manuals:
        for name, fields in extract_descriptions(em.pdf_text(path), stats).items():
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
