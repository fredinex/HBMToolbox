"""HBMToolbox.Tools.cardcount -- doubts about a value-derived card count.

Some keywords state their own card count in a *value* on card 1
(``*INITIAL_STRESS_*``, ``*INITIAL_STRAIN_*``, ``*INTEGRATION_*`` -- see
:class:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword`). A count that is
wrong but still leaves enough lines in the block is not refused while reading:
the reader takes the next definition's first card as this one's last, and every
card after it shifts by one. Nothing about that is visible line by line -- the
deck round-trips, meaning something else.

``LayoutKeyword.read_block`` already flags each such doubt as it reads
(:attr:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword.suspect_cards`),
using two heuristics -- a card 1 written like a data card, or a data card
written like a card 1, plus a documented range where one exists -- because a
raw line is only available at read time. This module turns those doubts, and
the fields no subclass can honestly bound
(:attr:`~HBMToolbox.DynaParser.core.structured.LayoutKeyword.CARD1_UNBOUNDED`),
into a :class:`CardCountReport`.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import CardCountCheck

    report = CardCountCheck(read("dynain.k")).run()
    if not report.ok:
        print(report.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..DynaParser.core.structured import LayoutKeyword
from ..DynaParser.model.deck import Deck
from .report import CheckReport


@dataclass(frozen=True)
class CardCountDoubt:
    """One definition whose card count :meth:`~LayoutKeyword.read_block` did
    not fully trust -- the *first* doubt raised about it, since one is enough
    to say the definition is not to be trusted blindly."""

    keyword: str    # the keyword name, e.g. "*INITIAL_STRESS_SOLID"
    label: str      # how the definition names itself, e.g. "EID 17"
    where: str      # "file.k:123", or "" when the source line is not known
    ordinal: int    # 0 names card 1 itself; N its Nth card after that
    raw: str        # the raw line that looks wrong
    why: str

    def __str__(self) -> str:
        at = f" at {self.where}" if self.where else ""
        return (f"{self.keyword} {self.label}{at}, card {self.ordinal + 1}: "
                f'{self.why} ("{self.raw.strip()}")')


@dataclass
class CardCountReport(CheckReport):
    """The result of :meth:`CardCountCheck.run`.

    :attr:`~.CheckReport.skipped` carries the ``CARD1_UNBOUNDED`` fields this deck
    actually *uses*: a value there could be just as wrong as one this check does
    catch, it is only that no documented range exists to catch it by. A field
    left at zero or blank is not reported -- there is nothing to range-check, so
    nothing went unchecked.
    """

    doubts: list[CardCountDoubt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no definition's card count was doubted."""
        return not self.doubts

    def summary(self) -> str:
        header = f"card count: {len(self.doubts)} doubtful definition(s)"
        if not self.complete:
            header += f" ({self.coverage()})"
        if self.ok:
            return header + " -- OK"
        lines = [header + ":"]
        lines.extend(f"  {doubt}" for doubt in self.doubts)
        return "\n".join(lines)


class CardCountCheck:
    """Doubts about value-derived card counts, across a deck.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to check.
    """

    def __init__(self, deck: Deck) -> None:
        if not isinstance(deck, Deck):
            raise TypeError("CardCountCheck expects a Deck")
        self.deck = deck

    def run(self) -> CardCountReport:
        report = CardCountReport()
        declared: set[tuple[type, str]] = set()
        for kw in self.deck.keywords:
            if not isinstance(kw, LayoutKeyword):
                continue
            for field_name, why in type(kw).CARD1_UNBOUNDED.items():
                value = kw.values.get(field_name)
                if not isinstance(value, int) or value == 0:
                    continue        # not in use here: nothing went unchecked
                key = (type(kw), field_name)
                if key not in declared:
                    declared.add(key)
                    report.skip(f"{kw.name} {field_name.upper()}",
                                f"no documented range: {why}")
            if not kw.suspect_cards:
                continue
            first = kw.suspect_cards[0]
            where = (f"{kw.source_include.filename}:{kw.suspect_line}"
                     if kw.source_include is not None and kw.suspect_line is not None
                     else "")
            report.doubts.append(CardCountDoubt(
                keyword=kw.name, label=type(kw).label(kw), where=where,
                ordinal=first.ordinal, raw=first.raw, why=first.why))
        return report
