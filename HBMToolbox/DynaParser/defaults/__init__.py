"""Documented field defaults of the LS-DYNA keyword manual.

What a blank field of a keyword stands for, as the manual's tables state it
(``Default`` row of each card), for the fields where that is a plain number.
:mod:`~HBMToolbox.DynaParser.compare` reads them to tell a blank field from an
explicit value that is the same thing (a *formal* difference).

The data is ``r16.json``, written by :mod:`.extract_manual` from the R16
manuals and checked in; it is read once, on first use. The defaults are facts
of one solver version: :data:`DEFAULTS_VERSION` names it.

Examples
--------
>>> documented_defaults("*MAT_ELASTIC")["pr"]
0.0
>>> "ro" in documented_defaults("*MAT_ELASTIC")
False
"""

from __future__ import annotations

import json
from pathlib import Path

#: The manual release the defaults come from.
DEFAULTS_VERSION = "R16"

_FILE = Path(__file__).with_name("r16.json")
_BY_NAME: dict[str, dict] | None = None
_ZERO_BY_NAME: dict[str, list] | None = None
_BY_CLASS: dict | None = None
_ZERO_BY_CLASS: dict | None = None
_MISSING = object()

_OPTIONS_FILE = Path(__file__).with_name("options_r16.json")
_OPTIONS_BY_CLASS: dict | None = None

_DESCRIPTIONS_FILE = Path(__file__).with_name("descriptions_r16.json")
_DESCRIPTIONS_BY_CLASS: dict | None = None


def _load() -> dict[str, dict]:
    global _BY_NAME
    if _BY_NAME is None:
        try:
            _BY_NAME = json.loads(_FILE.read_text(encoding="utf8"))["keywords"]
        except (OSError, ValueError, KeyError):
            _BY_NAME = {}
    return _BY_NAME


def _load_zero() -> dict[str, list]:
    global _ZERO_BY_NAME
    if _ZERO_BY_NAME is None:
        try:
            _ZERO_BY_NAME = json.loads(_FILE.read_text(encoding="utf8"))["zero_means_default"]
        except (OSError, ValueError, KeyError):
            _ZERO_BY_NAME = {}
    return _ZERO_BY_NAME


def manual_info() -> dict:
    """The header of the data file: version, sources, date, counts."""
    try:
        return dict(json.loads(_FILE.read_text(encoding="utf8"))["manual"])
    except (OSError, ValueError, KeyError):
        return {}


def _index() -> dict:
    """``{keyword class: {field: default}}`` -- every manual name to the class it resolves to."""
    global _BY_CLASS
    if _BY_CLASS is None:
        from ..core import registry
        index: dict = {}
        for name, fields in _load().items():
            cls, _ = registry.resolve(name)
            if cls is None:
                continue
            into = index.setdefault(cls, {})
            for field, value in fields.items():
                if into.setdefault(field, value) != value:
                    into[field] = _MISSING          # two names, two defaults: no claim
        _BY_CLASS = {cls: {k: v for k, v in fields.items() if v is not _MISSING}
                     for cls, fields in index.items()}
    return _BY_CLASS


def documented_defaults(keyword) -> dict:
    """``{field name: default}`` the manual documents for a keyword class or name.

    A keyword name (``"*MAT_024"``, ``"*MAT_PIECEWISE_LINEAR_PLASTICITY_RATE"``)
    is resolved to its class first, so every spelling of a keyword gives the
    same answer. Fields without a plain numeric default are not in it; an
    unknown keyword gives ``{}``.
    """
    if isinstance(keyword, str):
        from ..core import registry
        keyword, _ = registry.resolve(keyword)
    return dict(_index().get(keyword, {}))


def documented_zero_means_default(keyword) -> list:
    """The fields of a keyword class or name whose manual text makes an explicit 0 the default.

    ("EQ.0: ... default", "if zero, the default ...", ...: the phrasings the
    extractor accepts are listed in :mod:`.extract_manual`.) Only fields that
    also have a documented default are in it. An unknown keyword gives ``[]``.
    """
    global _ZERO_BY_CLASS
    if isinstance(keyword, str):
        from ..core import registry
        keyword, _ = registry.resolve(keyword)
    if _ZERO_BY_CLASS is None:
        from ..core import registry
        index: dict = {}
        for name, fields in _load_zero().items():
            cls, _ = registry.resolve(name)
            if cls is not None:
                index.setdefault(cls, set()).update(fields)
        _ZERO_BY_CLASS = index
    return sorted(_ZERO_BY_CLASS.get(keyword, ()))


def _options_index() -> dict:
    """``{keyword class: {field: [(code, text), ...]}}`` from ``options_r16.json``."""
    global _OPTIONS_BY_CLASS
    if _OPTIONS_BY_CLASS is None:
        from ..core import registry
        try:
            raw = json.loads(_OPTIONS_FILE.read_text(encoding="utf8"))["keywords"]
        except (OSError, ValueError, KeyError):
            raw = {}
        index: dict = {}
        for name, fields in raw.items():
            cls, _ = registry.resolve(name)
            if cls is None:
                continue
            into = index.setdefault(cls, {})
            for field, options in fields.items():
                into.setdefault(field, [(str(code), str(text)) for code, text in options])
        _OPTIONS_BY_CLASS = index
    return _OPTIONS_BY_CLASS


def documented_options(keyword, field: str | None = None):
    """The values of coded fields as the manual lists them: ``(code, short label)``.

    ``keyword`` is a class or a keyword name (resolved as for
    :func:`documented_defaults`; of several manual names of one class the first
    name's list wins per field). With ``field``: ``[(code, text), ...]`` of that
    field, ``[]`` if it has none. Without: ``{field: [(code, text), ...]}``. An
    unknown keyword gives ``[]`` / ``{}``.

    ``code`` is the value as the manual writes it (``"0"``, ``"-1"``, ``"2.0"``)
    or a relation (``"GT.0"``, ``"LT.0"``; see :func:`is_choice_code`); the text
    is a short label (60 characters at most), not the manual's wording. Only
    fields with at least two entries are in it. The data is
    ``options_r16.json``, written by :mod:`.extract_options`.

    >>> documented_options("*CONSTRAINED_INTERPOLATION", "ityp")[0]
    ('0', 'INID is a node ID')
    """
    if isinstance(keyword, str):
        from ..core import registry
        keyword, _ = registry.resolve(keyword)
    fields = _options_index().get(keyword, {})
    if field is None:
        return {name: list(options) for name, options in fields.items()}
    return list(fields.get(field.lower(), ()))


def _descriptions_index() -> dict:
    """``{keyword class: {field: text}}`` from ``descriptions_r16.json``."""
    global _DESCRIPTIONS_BY_CLASS
    if _DESCRIPTIONS_BY_CLASS is None:
        from ..core import registry
        try:
            raw = json.loads(_DESCRIPTIONS_FILE.read_text(encoding="utf8"))["keywords"]
        except (OSError, ValueError, KeyError):
            raw = {}
        index: dict = {}
        for name, fields in raw.items():
            cls, _ = registry.resolve(name)
            if cls is None:
                continue
            into = index.setdefault(cls, {})
            for field, text in fields.items():
                into.setdefault(field, str(text))
        _DESCRIPTIONS_BY_CLASS = index
    return _DESCRIPTIONS_BY_CLASS


def documented_description(keyword, field: str | None = None):
    """The manual's short description of a field, for a tooltip.

    ``keyword`` is a class or a keyword name (resolved as for
    :func:`documented_defaults`; of several manual names of one class the first
    name's text wins per field). With ``field``: the text, ``""`` if the field
    has none. Without: ``{field: text}``. An unknown keyword gives ``""`` /
    ``{}``.

    The text is the first sentence or clause of the manual's variable
    description, 120 characters at most (an ellipsis marks a cut), not the
    manual's wording. The data is ``descriptions_r16.json``, written by
    :mod:`.extract_descriptions`.

    >>> documented_description("*MAT_ELASTIC", "ro")
    'Mass density'
    """
    if isinstance(keyword, str):
        from ..core import registry
        keyword, _ = registry.resolve(keyword)
    fields = _descriptions_index().get(keyword, {})
    if field is None:
        return dict(fields)
    return fields.get(field.lower(), "")


def is_choice_code(code: str) -> bool:
    """True for a plain value (``"0"``, ``"-1"``, ``"2.0"``), False for a relation (``"GT.0"``)."""
    return not (len(code) > 2 and code[:2].isalpha() and code[2] == ".")
