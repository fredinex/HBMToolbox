"""Helpers for the round-trip test corpus (planning.txt section 10).

A faithful parser may legitimately re-pad fields or regenerate comment headers,
so the default fidelity check is *normalized* rather than byte-exact: trailing
whitespace, line endings and trailing blank lines are ignored. The writer is
additionally required to be idempotent (byte-stable on re-export).
"""

from __future__ import annotations

from HBMToolbox import DynaParser


def normalize(text: str) -> str:
    """Return a normalized form of keyword text for cosmetic-insensitive compare.

    Examples
    --------
    >>> normalize("*KEYWORD  \\r\\n*END\\n\\n")
    '*KEYWORD\\n*END\\n'
    """
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n" if lines else ""


def roundtrip_text(text: str) -> str:
    """Read keyword text into a deck and write it back out."""
    return DynaParser.read_string(text).write_string()
