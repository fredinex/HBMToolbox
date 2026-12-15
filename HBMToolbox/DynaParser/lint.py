"""Text-level linting of keyword decks: catch stray (accidental) blank lines.

LS-DYNA reads a *list* keyword's records -- ``*NODE``, ``*ELEMENT_*``,
``*SET_*_LIST``, ``*DEFINE_CURVE`` points, ... -- up to the next ``*`` keyword. An
accidental blank line in the middle of such a list makes the reader stop there, so
*every record after the blank is silently ignored*. This is trivial to introduce
with a stray newline while hand-editing and painful to find (the model just loads
with too few nodes/elements).

:func:`find_stray_empty_lines` reports these blank lines. It deliberately does
*not* flag:

* blank cards inside fixed-card keywords (materials, sections, contacts, control,
  ...), where a blank card legitimately means "use the default values"; only
  keywords whose class sets
  :attr:`~HBMToolbox.DynaParser.core.keyword.Keyword.LIST_TRUNCATES_ON_BLANK` are
  checked; and
* a trailing blank line with nothing but comments/whitespace before the next
  keyword -- it truncates nothing.

The check works on the raw text (the parser skips blank lines, so the parsed deck
no longer shows them), which also lets it report exact line numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core.registry import resolve


@dataclass(frozen=True)
class StrayEmptyLine:
    """A blank line that truncates a list keyword's data.

    Attributes
    ----------
    filename : str
        The file the blank line is in.
    lineno : int
        Its 1-based line number.
    keyword : str
        The keyword whose block the blank line falls in (e.g. ``"*NODE"``).
    ignored : int
        How many data records after it LS-DYNA would ignore.
    """

    filename: str
    lineno: int
    keyword: str
    ignored: int

    def __str__(self) -> str:
        return (f"{self.filename}:{self.lineno}: blank line in {self.keyword} block "
                f"stops LS-DYNA reading -- {self.ignored} following record(s) ignored")


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("$")


def stray_blank(cls, name: str, body: list[str]) -> tuple[int, int] | None:
    """The first blank line in the ``body`` lines of a ``name`` block (class
    ``cls``) that truncates the list, as ``(index in body, records ignored)``;
    ``None`` where there is none (not a list keyword, no blank, or nothing
    after it)."""
    if cls is None or not cls.LIST_TRUNCATES_ON_BLANK:
        return None                                  # not a list keyword: blanks are fine
    # A blank line some option form reads as a card (the shell's mid-side
    # thickness card "may be left blank") does not end the list.
    cards = getattr(cls, "required_blank_lines", None)
    allowed = set(cards(name, body)) if cards is not None else set()
    if name.endswith("_TITLE") or getattr(cls, "HAS_HEADING", False):
        # a title may be left blank: the first line that is not a comment
        allowed.add(next((k for k, line in enumerate(body) if not _is_comment(line)), 0))
    blank = next((k for k, line in enumerate(body)
                  if _is_blank(line) and k not in allowed), None)
    if blank is None:
        return None
    ignored = sum(1 for line in body[blank + 1:]
                  if not _is_blank(line) and not _is_comment(line))
    return (blank, ignored) if ignored else None


def find_stray_empty_lines(text: str, *, filename: str = "<deck>") -> list[StrayEmptyLine]:
    """Report accidental blank lines that truncate list keywords in ``text``.

    ``text`` is the raw content of one keyword file; ``filename`` labels it in the
    findings. Returns one :class:`StrayEmptyLine` per affected keyword block (the
    first truncating blank -- everything after it is already ignored), ordered by
    line number. See the module docstring for what is and isn't flagged.
    """
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()                                  # a trailing newline is not a line
    stars = [i for i, line in enumerate(lines) if line.startswith("*")]
    findings: list[StrayEmptyLine] = []
    for b, start in enumerate(stars):
        end = stars[b + 1] if b + 1 < len(stars) else len(lines)
        cls, name = resolve(lines[start])
        found = stray_blank(cls, name, lines[start + 1:end])
        if found is not None:                        # records after the blank are lost
            blank, ignored = found
            findings.append(StrayEmptyLine(filename, start + 2 + blank, name, ignored))
    return findings
