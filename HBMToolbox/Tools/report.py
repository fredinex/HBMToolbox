"""HBMToolbox.Tools.report -- the shared contract for what a check did *not* look at.

A check has two answers to give, and they are not the same one: what it found, and
what it never read. Collapsing them is how a checker comes to say "clean" about a
model it did not look at -- an element whose nodes the deck does not define, a
contact whose side it cannot triangulate. The silence then reads as a pass, which is
the one failure mode a gate must not have.

So a report carries its :class:`Skip` list beside its findings, and answers the two
questions separately:

:attr:`~CheckReport.ok`
    Did I find anything to flag?
:attr:`~CheckReport.complete`
    Did I look at everything I was pointed at?

``ok and complete`` is the only combination that means "clean". :meth:`summary`
always states both, so a caller that consults nothing but ``ok`` is still told.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Skip:
    """One thing a check could not look at, and why."""

    what: str                # the element / contact that was not checked
    why: str                 # why it could not be, in a few words

    def __str__(self) -> str:
        return f"{self.what}: {self.why}"


@dataclass
class CheckReport:
    """Base for the checks' reports: the findings, and the coverage behind them.

    A subclass adds its own findings and defines :attr:`ok` over them; everything
    about what went *unchecked* is handled here.
    """

    #: What the check could not look at. Keyword-only, so a subclass's own fields
    #: keep their positional order.
    skipped: list[Skip] = field(default_factory=list, kw_only=True)

    @property
    def ok(self) -> bool:
        """True when the check found nothing to flag.

        Note what this does *not* claim: that everything was looked at. That is
        :attr:`complete`, and the two are only the same answer when the check could
        read the whole model.
        """
        raise NotImplementedError

    @property
    def complete(self) -> bool:
        """True when nothing was skipped -- the check saw all it was pointed at."""
        return not self.skipped

    def skip(self, what, why: str) -> None:
        """Record something this check could not look at (see :class:`Skip`)."""
        self.skipped.append(Skip(str(what), why))

    def coverage(self) -> str:
        """The skips as one clause for a summary line (``""`` when complete).

        Grouped by reason, since the interesting number is how many of *each* kind
        went unread, not the list -- which :attr:`skipped` still has in full.
        """
        if self.complete:
            return ""
        reasons = Counter(s.why for s in self.skipped)
        if len(reasons) == 1:
            why, count = next(iter(reasons.items()))
            return f"{count} skipped: {why}"
        detail = ", ".join(f"{n} {why}" for why, n in sorted(reasons.items()))
        return f"{len(self.skipped)} skipped: {detail}"


def skip_lines(skipped, limit: int = 20, prefix: str = "    not checked -- ") -> list[str]:
    """``skipped`` as printable lines, at most ``limit`` and a count of the rest.

    For the command-line scripts, which each used to decide for themselves
    whether -- and how -- to say what a tool left out.
    """
    lines = [f"{prefix}{skip}" for skip in list(skipped)[:limit]]
    if len(skipped) > limit:
        lines.append(f"{prefix}... and {len(skipped) - limit} more")
    return lines
