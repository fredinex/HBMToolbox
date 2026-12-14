"""HBMToolbox.Tools.change -- one verdict about a change to a deck.

A script changed a model; was it the change that was asked for, and is the
result still a model? :class:`ChangeCheck` answers both from two decks,
*before* and *after*:

* **What changed**, readable. :func:`~HBMToolbox.DynaParser.compare` lists
  every difference -- for a morph of 100 000 nodes, 100 000 lines. The report
  groups them per keyword family (``node``, ``shell``, ``*SECTION_SHELL``,
  ...) and per part, with counts and the largest change, so the one extra part
  a wrong title match dragged in stands out instead of drowning.
* **What kind of change it was** (:attr:`ChangeReport.categories`): geometry,
  connectivity, thickness, material, ids, ... -- and from that, **which audits
  it calls for**: moved nodes want mesh quality and penetration, a thicker
  shell wants penetration and mass, a new material the material audit, and
  every change a validation.
* **Only what the change introduced counts.** A whole-body model arrives with
  findings of its own -- a warped element, a dangling reference nobody minds.
  Each audit runs on *before* and *after* over the same scope, and only the
  findings *after* has and *before* had not make the verdict fail. (A
  renumbering changes the keys findings are matched by; for those kinds the
  comparison falls back to counts per finding kind.)

The verdict follows the contract of every check here
(:class:`~HBMToolbox.Tools.report.CheckReport`): ``ok`` -- nothing new was
found -- and ``complete`` -- every audit that was called for ran and saw all
it was pointed at. Mass is reported, not judged: a thicker shell *should* be
heavier, and whether by the right amount is the reader's call.

**Tolerance.** Reals are compared relative to their size (``rel``, default
1e-9) and, if given, within the absolute ``eps`` -- one profile for every real,
node coordinates included; :func:`~HBMToolbox.DynaParser.compare` is called with
its own relative tolerance off. In t-mm-s a density is ~1e-9, and an absolute
1e-6 would call any change of it equal. A blank set to zero (or a card of
zeros added) that the comparison cannot interpret is reported as a change.

**Cost.** On THUMS AM50 V4.1 a check of a moved, thickened part took ~45 s,
of which the penetration check was ~17 s per deck (its global contact spans the
whole body, so there is no cheaper scope to give it); that check now takes ~4 s
(2026-09-30). ``audits=`` runs a chosen subset instead.

What it cannot say is whether the change is what the user *meant*. That is
what the grouping is for: the report is written to be read, and it is short
enough to be.

Typical use::

    from HBMToolbox.Tools import ChangeCheck

    report = ChangeCheck("before/main.k", "after/main.k", units="t-mm-s").run()
    print(report.text())
    report.ok and report.complete

or, on a :class:`~HBMToolbox.Tools.runner.Workspace`, ``ws.check()``.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections import Counter
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from .._arrays import sorted_unique
from . import _changedetail as _detail
from ._changedetail import ENTITY_KINDS, SCOPES, Detail  # noqa: F401 -- SCOPES for callers
from .report import CheckReport

#: Default relative tolerance for reals.
REL = 1e-9

#: Width the lists of entities in :meth:`Group.lines` are wrapped to.
_WIDTH = 100


def _field_name(name) -> str:
    """A field as a report names it: without the container it sits in
    (``values.ro`` -> ``ro``, ``cards.endtim`` -> ``endtim``)."""
    return str(name).removeprefix("values.").removeprefix("cards.").removeprefix("header.")


#: Categories a change can fall into, in the order they are reported.
CATEGORIES = ("geometry", "nodes", "connectivity", "elements", "element parts",
              "element options", "thickness", "section", "material", "parts",
              "renumbered", "contacts", "constraints", "sets", "curves", "parameters",
              "sensors", "control", "other")

_NODE_FIELDS = re.compile(r"^n\d+$")
_THICKNESS_FIELDS = re.compile(r"^(values\.)?(t[1-4]|thic\d+|thick?|nloc)$")
_ELEMENT_FAMILIES = {"shell", "solid", "beam", "discrete", "mass", "tshell",
                     "inertia", "seatbelt"}

#: The topics :meth:`ChangeReport.text` sorts the keyword families under, in
#: order: ``(heading, keyword name prefixes)``. The mesh is the node and element
#: families; what matches no prefix is "Other".
TOPICS = (
    ("Mesh", ()),
    ("Parts, sections, materials", ("*PART", "*SECTION", "*MAT", "*HOURGLASS", "*EOS")),
    ("Sets", ("*SET",)),
    ("Contacts", ("*CONTACT",)),
    ("Constraints and connections", ("*CONSTRAINED", "*ELEMENT", "*AIRBAG")),
    ("Loads, boundary and initial conditions", ("*BOUNDARY", "*LOAD", "*INITIAL",
                                                 "*RIGIDWALL")),
    ("Curves, tables, coordinate systems", ("*DEFINE",)),
    ("Parameters", ("parameter", "*PARAMETER")),
    ("Control and output", ("*CONTROL", "*DATABASE", "*TITLE")),
)


def topic(family: str) -> int:
    """The index in :data:`TOPICS` of a keyword family (``len(TOPICS)``: other)."""
    if family == "node" or family in _ELEMENT_FAMILIES:
        return 0
    upper = family.upper()
    for index, (_, prefixes) in enumerate(TOPICS):
        if any(upper.startswith(prefix.upper()) for prefix in prefixes):
            return index
    return len(TOPICS)


# ******************************************************************************
# Report types

@dataclass
class Group:
    """The differences of one keyword family (``node``, ``*PART``, ...).

    Attributes
    ----------
    family : str
    added, removed, changed : int
        Entities only in *after*, only in *before*, and in both but different.
    fields : Counter
        How often each field changed.
    largest : str or None
        The largest numeric change, as ``entity.field: old -> new``.
    examples : list of str
        The first few entities concerned.
    before_total, after_total : int or None
        How many entities of the family each deck holds.
    displacement : tuple of float or None
        For ``node``: the largest, median and smallest move.

    With ``ChangeCheck(detail=...)`` also, per deck side, the include files
    holding the entities (``files_before`` / ``files_after``), every entity
    label (``ids``, by ``added`` / ``removed`` / ``changed``), card titles
    (``titles``), and a few entities spelled out (``details``).
    """

    family: str
    added: int = 0
    removed: int = 0
    changed: int = 0
    fields: Counter = field(default_factory=Counter)
    largest: str | None = None
    examples: list[str] = field(default_factory=list)
    before_total: int | None = None
    after_total: int | None = None
    displacement: tuple[float, float, float] | None = None
    files_before: Counter = field(default_factory=Counter)
    files_after: Counter = field(default_factory=Counter)
    ids: dict[str, list[str]] = field(default_factory=dict)
    titles: dict[str, str] = field(default_factory=dict)
    details: list[Detail] = field(default_factory=list)
    _largest_size: float = field(default=-1.0, repr=False)

    @property
    def total(self) -> int:
        return self.added + self.removed + self.changed

    def line(self) -> str:
        """``family (count): n changed [fields]; largest ...`` -- the count is the
        family's size in the decks (``old -> new`` where it differs)."""
        parts = [f"{n} {what}" for n, what in ((self.changed, "changed"),
                                              (self.added, "added"),
                                              (self.removed, "removed")) if n]
        size = ""
        if self.before_total is not None:
            size = f" ({self.before_total})" if self.before_total == self.after_total \
                else f" ({self.before_total} -> {self.after_total})"
        text = f"{self.family}{size}: {', '.join(parts)}"
        if self.fields:
            top = ", ".join(f"{name} x{n}" if n > 1 else name
                            for name, n in self.fields.most_common(6))
            more = len(self.fields) - 6
            text += f" [{top}{f', +{more} more' if more > 0 else ''}]"
        if self.largest:
            text += f"; largest {self.largest}"
        return text

    def lines(self, top: int = 10, full: bool = False, files: bool = True) -> list[str]:
        """The group line, then what is known about where it lives, indented.

        ``files`` false leaves out the include files (a deck of one file).
        """
        out = [self.line()]
        if self.displacement is not None:
            big, median, small = self.displacement
            out.append(f"  displacement: max {big:.6g}, median {median:.6g}, min {small:.6g}")
        if files and (self.files_before or self.files_after):
            if self.files_before == self.files_after:
                out.append(f"  files: {_counts(self.files_before)}")
            else:
                for side, held in (("old", self.files_before), ("new", self.files_after)):
                    if held:
                        out.append(f"  files ({side}): {_counts(held)}")
        for kind in ("removed", "added", "changed"):
            ids = self.ids.get(kind)
            if ids:
                shown = ids if full else ids[:top]
                text = ", ".join(f"{e} ({self.titles[e]})" if self.titles.get(e) else e
                                 for e in shown)
                if len(ids) > len(shown):
                    text += f", ... (+{len(ids) - len(shown)} more)"
                word = "moved" if kind == "changed" and self.family == "node" else kind
                out += textwrap.wrap(f"{word}: {text}", _WIDTH, initial_indent="  ",
                                     subsequent_indent="    ", break_on_hyphens=False)
        if self.details:
            total = self.total
            note = "" if len(self.details) == total else f" ({len(self.details)} of {total})"
            out.append(f"  detail{note}:")
            for d in self.details:
                out += d.lines("    ")
        return out


@dataclass
class PartChange:
    """What happened to one part (by its id in *after*, or *before* if removed)."""

    pid: int
    title: str | None = None
    status: str = "changed"          # "changed" / "added" / "removed"
    nodes_moved: int = 0
    max_displacement: float = 0.0
    elements_changed: int = 0
    cards: list[str] = field(default_factory=list)
    mass_before: float | None = None
    mass_after: float | None = None

    def line(self) -> str:
        head = f"part {self.pid}" + (f" {self.title!r}" if self.title else "")
        if self.status != "changed":
            # A new part has no mass to compare, but its mass is worth knowing.
            added = (f"; mass {self.mass_after:.6g}"
                     if self.status == "added" and self.mass_after is not None else "")
            return f"{head}: {self.status}{added}"
        bits = []
        if self.nodes_moved:
            bits.append(f"{self.nodes_moved} node(s) moved, up to {self.max_displacement:.4g}")
        if self.elements_changed:
            bits.append(f"{self.elements_changed} element(s) changed")
        bits += self.cards[:4]
        if len(self.cards) > 4:
            bits.append(f"+{len(self.cards) - 4} more card changes")
        if self.mass_before is not None and self.mass_after is not None and self.mass_before:
            delta = (self.mass_after - self.mass_before) / self.mass_before
            if abs(delta) >= 5e-5:                    # below that it prints as 0.00%
                bits.append(f"mass {delta:+.2%}")
        return f"{head}: " + "; ".join(bits)


@dataclass
class AuditOutcome:
    """One audit run on *before* and *after* over the same scope."""

    name: str
    reason: str                      # why the change called for it
    scope: str                       # what it was pointed at
    before: object = None            # the report on *before*
    after: object = None             # the report on *after*
    new: list = field(default_factory=list)   # findings *after* has and *before* had not
    by_count: bool = False           # matched by count per kind, not by key

    @property
    def ok(self) -> bool:
        return not self.new

    @property
    def complete(self) -> bool:
        return getattr(self.after, "complete", True)

    def line(self) -> str:
        state = "nothing new" if self.ok else f"{len(self.new)} new finding(s)"
        if not self.complete:
            state += f" ({self.after.coverage()})"
        return f"{self.name} on {self.scope} ({self.reason}): {state}"


@dataclass
class ChangeReport(CheckReport):
    """The verdict of :class:`ChangeCheck` (see the module docstring).

    Attributes
    ----------
    differences : list of Difference
        Every difference, beyond the relative tolerance.
    groups : list of Group
        Per keyword family, largest first.
    parts : dict[int, PartChange]
        Per part touched, in id order.
    categories : list of str
        What kind of change it was (see :data:`CATEGORIES`).
    audits : list of AuditOutcome
        The audits the change called for, validation first.
    mass_before, mass_after : float or None
        The total mass of the touched parts present in both versions, when
        mass was called for.
    mass_added : float or None
        The total mass of the parts the change added (reported, not compared:
        they have no mass before), when mass was called for.
    counts : dict[str, tuple[int, int]]
        Keyword names whose block count differs: ``(before, after)``.
    notes : list of str
        What the comparison had to decide or guess (a keyword defined twice, a
        repeated id, blocks paired by content): its ``diagnostics``.
    audited : bool
        False for a comparison without audits (``ChangeCheck(audits=())``),
        which is then never ``complete`` as a verdict.
    scope : list of str
        The kinds of entity compared (see :data:`SCOPES`).
    """

    differences: list = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    parts: dict[int, PartChange] = field(default_factory=dict)
    categories: list[str] = field(default_factory=list)
    audits: list[AuditOutcome] = field(default_factory=list)
    mass_before: float | None = None
    mass_after: float | None = None
    mass_added: float | None = None
    counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    audited: bool = True
    scope: list[str] = field(default_factory=lambda: list(ENTITY_KINDS))

    @property
    def equal(self) -> bool:
        """True when nothing changed at all (in the scope compared)."""
        return not self.differences and not self.counts

    @property
    def ok(self) -> bool:
        """True when no audit found anything the change introduced."""
        return all(a.ok for a in self.audits)

    @property
    def complete(self) -> bool:
        """True when every audit called for ran, and saw all it was pointed at."""
        return self.audited and not self.skipped and all(a.complete for a in self.audits)

    def summary(self) -> str:
        """One line: what changed, and the verdict with its coverage."""
        if self.equal:
            return "no change"
        if not self.audited:
            return (f"{len(self.differences)} difference(s) in {len(self.parts)} part(s) "
                    f"[{', '.join(self.categories)}]: not audited")
        verdict = "ok" if self.ok else "NEW FINDINGS"
        gaps = [f"{a.name} ({a.after.coverage()})" for a in self.audits if not a.complete]
        gaps += [str(s) for s in self.skipped]
        cov = "" if self.complete else " -- INCOMPLETE: " + "; ".join(gaps)
        return (f"{len(self.differences)} difference(s) in {len(self.parts)} part(s) "
                f"[{', '.join(self.categories)}]: {verdict}{cov}")

    def text(self, top: int = 10, *, full: bool = False) -> str:
        """The report as a bounded page: summary, keyword families by topic,
        parts, audits, mass, notes -- each section under its heading.

        ``top`` caps every list (the families shown are the ``top`` largest, in
        topic order); ``full`` lifts the caps.
        """
        if full:
            top = 1 << 30
        lines = [self.summary()]
        if self.equal:
            lines += self._notes()
            return "\n".join(lines)
        if self.counts:
            width = max(map(len, self.counts))
            lines += ["", "Keyword blocks whose number changed:"]
            lines += [f"  {name.ljust(width)}  {a:>6} -> {b:>6}  ({b - a:+d})"
                      for name, (a, b) in self.counts.items()]
        if self.groups:
            lines += ["", f"By keyword family ({len(self.groups)}):"]
            shown = sorted(self.groups, key=lambda g: g.total, reverse=True)[:top]
            files = len({f for g in self.groups for f in g.files_before}) > 1 or \
                len({f for g in self.groups for f in g.files_after}) > 1
            spelled = any(g.details for g in shown)
            current = None
            for g in sorted(shown, key=lambda g: (topic(g.family), g.family.lower())):
                index = topic(g.family)
                if index != current:
                    current = index
                    lines += ["", f"  {TOPICS[index][0] if index < len(TOPICS) else 'Other'}"]
                elif spelled:
                    lines.append("")
                lines += [f"    {line}" for line in g.lines(top, full, files)]
            if len(self.groups) > top:
                lines += ["", f"  ... {len(self.groups) - top} more keyword families"]
        if self.parts:
            lines += ["", f"By part ({len(self.parts)}):"]
            shown = sorted(self.parts.values(), key=_part_weight, reverse=True)[:top]
            lines += [f"  {p.line()}" for p in sorted(shown, key=lambda p: p.pid)]
            if len(self.parts) > top:
                lines.append(f"  ... {len(self.parts) - top} more parts")
        if self.audited:
            lines += ["", "Audits:"]
        for audit in self.audits:
            lines.append(f"  {audit.line()}")
            for finding in audit.new[:5]:
                lines.append(f"    new: {_finding_text(finding)}")
            if len(audit.new) > 5:
                lines.append(f"    ... {len(audit.new) - 5} more")
        for skip in self.skipped[:top]:
            lines.append(f"  not checked -- {skip}")
        masses = []
        if self.mass_before is not None and self.mass_after is not None:
            delta = self.mass_after - self.mass_before
            rel = f" ({delta / self.mass_before:+.2%})" if self.mass_before else ""
            masses.append(f"mass of the touched parts: {self.mass_before:.6g} -> "
                          f"{self.mass_after:.6g}{rel}")
        if self.mass_added is not None:
            masses.append(f"mass of the added parts: {self.mass_added:.6g}")
        if masses:
            lines += ["", *masses]
        lines += self._notes(top)
        return "\n".join(lines)

    def _notes(self, top: int = 1 << 30) -> list[str]:
        if not self.notes:
            return []
        out = ["", "Notes:", *(f"  {n}" for n in self.notes[:top])]
        if len(self.notes) > top:
            out.append(f"  ... {len(self.notes) - top} more")
        return out


# ******************************************************************************
# The check

class ChangeCheck:
    """Compare *before* and *after*, and run the audits the change calls for.

    Parameters
    ----------
    before, after : Deck or path
        The decks, or their master files (read with
        :func:`~HBMToolbox.DynaParser.read`).
    rel : float
        Relative tolerance for reals: ``|a - b| <= rel * max(|a|, |b|)`` is
        equal.
    eps : float
        Absolute tolerance for every real (default 0): ``|a - b| <= eps`` is
        equal -- :func:`~HBMToolbox.DynaParser.compare`'s ``eps`` (for node
        coordinates) and ``atol`` (for the rest); its relative tolerance is
        off, ``rel`` takes its place.
    audits : iterable of str, optional
        Run exactly these (``"validation"``, ``"quality"``, ``"penetration"``,
        ``"connections"``, ``"materials"``, ``"sensors"``, ``"mass"``) instead of deciding
        from the change; validation always runs with any of them. An empty
        one (``audits=()``) compares only: nothing is audited, and the report
        is not a verdict.
    scope : str or iterable of str, optional
        Compare only these kinds of entity: a bundle from :data:`SCOPES`
        (``"mesh"``, ``"materials"``, ``"parts"``, ``"contacts"``) or a kind
        from :data:`ENTITY_KINDS` (``"nodes"``, ``"sections"``, ...).
    detail : int
        Spell out this many entities per keyword family -- changed fields,
        part or title, ``file:line`` in each deck, the card lines that differ
        -- and name every entity and the include files holding them. ``-1``
        spells out all; ``0`` (the default) none of it. The largest node moves
        come first.
    locate : bool
        Resolve ``file:line`` for the spelled-out entities (it re-reads both
        decks' files as text).
    units : str or UnitSystem, optional
        The decks' unit system (``"kg-mm-ms"``, ``"t-mm-s"``), for the
        material audit; without it that audit cannot judge card values and
        says so, which leaves the report incomplete.
    units_after : str or UnitSystem, optional
        *after*'s unit system when the change converted it (default:
        ``units``) -- judged in the old system, every converted density
        looks a thousand times off.
    baseline : dict, optional
        A cache of *before*'s audit results, kept by the caller between checks
        of the same *before* -- a workspace checks every version against
        version 0, which never changes, so its validation, penetration,
        connection and material audits are run once, not once per check. The
        caller must hand a fresh dict for another *before*.
    """

    def __init__(self, before, after, *, rel: float = REL, eps: float = 0.0, audits=None,
                 units=None, units_after=None, scope=None, detail: int = 0,
                 locate: bool = True, baseline: dict | None = None) -> None:
        from ..DynaParser import read

        self.before = read(before) if isinstance(before, (str, Path)) else before
        self.after = read(after) if isinstance(after, (str, Path)) else after
        self.rel = rel
        self.eps = eps
        self.units = units
        self.units_after = units if units_after is None else units_after
        self.audited = audits is None or bool(list(audits))
        self.requested = (None if audits is None or not self.audited
                          else set(audits) | {"validation"})
        self.scope = _detail.resolve_scope(scope)
        self.detail = detail
        self.locate = locate
        self.baseline = baseline
        self._moved: dict[int, float] = {}

    def run(self) -> ChangeReport:
        """Compare, classify, audit; return the :class:`ChangeReport`."""
        from ..DynaParser import compare

        kinds = set(self.scope)
        # A member of a collection that only one side has (an id of a set, a row of
        # a curve) is added / removed with a field; the entity it belongs to is
        # changed, which is how everything below reads ``kind``. A blank set to
        # zero (or a zero card dropped) that the comparison cannot interpret is
        # not hidden either: whoever made the change should see it, as a change.
        # ``eps`` is this check's absolute tolerance for every real, so it goes in
        # as ``atol`` (``rel`` is applied below); the comparison's own relative
        # tolerance is off, or ``rel=0`` would still forgive 1e-9.
        found = compare(self.before, self.after, eps=self.eps, atol=self.eps, rtol=0.0)
        diffs = [replace(d, kind="changed")
                 if d.kind == "indeterminate" or (d.field and d.kind != "changed") else d
                 for d in (*found.differences, *found.indeterminate)
                 if not _within(d, self.rel) and _detail.entity_kind(d.entity) in kinds]
        report = ChangeReport(differences=diffs, audited=self.audited, scope=list(self.scope),
                              notes=[n for n in found.diagnostics if _note_in(n, kinds)])
        a = _detail.keyword_counts(self.before, kinds)
        b = _detail.keyword_counts(self.after, kinds)
        report.counts = {n: (a[n], b[n]) for n in sorted(set(a) | set(b)) if a[n] != b[n]}
        if not diffs:
            return report
        report.groups = _groups(diffs)
        report.categories = _categories(diffs)
        report.parts = self._parts(diffs)
        for g in report.groups:
            g.before_total = _detail.family_total(self.before, g.family)
            g.after_total = _detail.family_total(self.after, g.family)
            if g.family == "node" and self._moved:
                moves = sorted(self._moved.values())
                g.displacement = (moves[-1], moves[len(moves) // 2], moves[0])
        if self.detail:
            self._describe(report)
        if self.audited:
            self._audit(report)
        return report

    # -- where it lives -----------------------------------------------------------------

    def _describe(self, report: ChangeReport) -> None:
        """Every entity by name, the files holding them, and a few spelled out."""
        before, after = self.before, self.after
        by_entity: dict[str, list] = {}
        for d in report.differences:
            by_entity.setdefault(d.entity, []).append(d)
        indexes = None
        chosen: list[tuple[Group, list[str]]] = []
        owners: dict[str, dict[int, tuple[object, int]]] = {}     # family -> id -> (deck, pid)
        for g in report.groups:
            members = [e for e, ds in by_entity.items() if _family(e)[0] == g.family]
            kinds = {e: by_entity[e][0].kind for e in members}
            for kind in ("added", "removed", "changed"):
                ids = sorted((e for e in members if kinds[e] == kind), key=_natural_key)
                if ids:
                    g.ids[kind] = ids
            old_side = [e for e in members if kinds[e] != "added"]
            new_side = [e for e in members if kinds[e] != "removed"]
            order = g.ids.get("changed", [])
            if g.family == "node":
                order = sorted(order, key=lambda e: -self._moved.get(int(e.split()[1]), 0.0))
            order = order + g.ids.get("removed", []) + g.ids.get("added", [])
            chosen.append((g, order if self.detail < 0 else order[:self.detail]))

            part_of = owners.setdefault(g.family, {})
            if g.family == "parameter":
                g.files_before = _detail.parameter_files(before, set(old_side))
                g.files_after = _detail.parameter_files(after, set(new_side))
            elif not g.family.startswith("*"):
                for deck, side, attr in ((before, old_side, "files_before"),
                                         (after, new_side, "files_after")):
                    ids = {int(t) for t in (e.rpartition(" ")[2] for e in side)
                           if re.fullmatch(r"-?\d+", t)}
                    files, of = _detail.mesh_files(deck, g.family, ids)
                    setattr(g, attr, files)
                    for ident, pid in of.items():
                        part_of.setdefault(ident, (deck, pid))
            else:
                if indexes is None:
                    indexes = _detail.keyword_indexes(before, after)
                for index, side, attr in ((indexes[0], old_side, "files_before"),
                                          (indexes[1], new_side, "files_after")):
                    files = Counter()
                    for e in side:
                        kw = index.get(e)
                        if kw is not None:
                            files[_detail.source_file(kw) or "?"] += 1
                            title = _detail.title_of(kw)
                            if title:
                                g.titles[e] = title
                    setattr(g, attr, files)

        if self.locate:
            wanted_old = {e for g, es in chosen for e in es if e not in g.ids.get("added", ())}
            wanted_new = {e for g, es in chosen for e in es if e not in g.ids.get("removed", ())}
            sources = (_detail.SourceIndex(before, wanted_old),
                       _detail.SourceIndex(after, wanted_new))
        else:
            sources = None
        for g, entities in chosen:
            for e in entities:
                ds = by_entity[e]
                d = Detail(e, ds[0].kind)
                if d.kind == "changed":
                    d.fields = [(_field_name(x.field), x.old, x.new)
                                for x in ds if x.field is not None]
                else:
                    payload = ds[0].old if d.kind == "removed" else ds[0].new
                    d.values = payload if isinstance(payload, dict) else None
                tail = e.rpartition(" ")[2]
                if g.family.startswith("*"):
                    d.note = g.titles.get(e, "")
                    pair = (indexes[0].get(e), indexes[1].get(e))
                    if pair != (None, None):
                        d.card = _detail.card_lines(*pair)
                elif re.fullmatch(r"-?\d+", tail) and int(tail) in owners[g.family]:
                    deck, pid = owners[g.family][int(tail)]
                    d.note = f"part {_detail.part_label(deck, pid)}"
                if sources is not None:
                    for side, index in zip(("old", "new"), sources, strict=True):
                        loc = index.get(e)
                        if loc is not None:
                            d.where[side] = loc
                g.details.append(d)

    # -- per part -----------------------------------------------------------------------

    def _parts(self, diffs) -> dict[int, PartChange]:
        before, after = self.before, self.after
        parts: dict[int, PartChange] = {}

        def part(pid, deck=after, status="changed"):
            pid = int(pid)
            if pid not in parts:
                kw = deck.part(pid)
                parts[pid] = PartChange(pid, getattr(kw, "title", None), status)
            elif status != "changed":
                parts[pid].status = status
            return parts[pid]

        moved: dict[int, float] = {}
        elements: dict[int, set] = {}                 # pid -> {(family, eid)}
        touched: dict[str, set[int]] = {}             # element family -> ids
        new_nodes = old_nodes = None
        for d in diffs:
            family, ident = _family(d.entity)
            if family == "node" and d.kind == "changed" and d.field in ("x", "y", "z"):
                if new_nodes is None:
                    new_nodes, old_nodes = after.get_nodes(), before.get_nodes()
                nid = int(ident)
                if nid not in moved:
                    moved[nid] = float(np.linalg.norm(np.subtract(new_nodes[nid], old_nodes[nid])))
            elif family in _ELEMENT_FAMILIES and ident is not None:
                touched.setdefault(family, set()).add(int(ident))
            elif _is_part_family(family) and ident is not None:
                if d.kind == "added":
                    part(ident, after, "added")
                elif d.kind == "removed":
                    part(ident, before, "removed")
                else:
                    part(ident).cards.append(_card_text(d))
            elif family.startswith("*SECTION") and ident is not None:
                for kw in after.parts:
                    if kw.secid == int(ident):
                        part(kw.pid).cards.append(_card_text(d))
            elif family.startswith("*MAT") and ident is not None:
                for kw in after.parts:              # a composite's layers too
                    if int(ident) in kw.material_ids or int(ident) in kw.thermal_material_ids:
                        part(kw.pid).cards.append(_card_text(d))

        # Element ids are unique per type only ("shell 1" and "solid 1" coexist),
        # so parts are looked up per type -- all at once, not per difference: a
        # renumbering changes every element, and one lookup each is millions.
        for family, eids in touched.items():
            wanted = np.fromiter(eids, dtype=np.int64, count=len(eids))
            found = np.zeros(len(wanted), dtype=bool)
            for deck in (after, before):
                pids = _element_parts(deck, family, wanted[~found])
                for eid, pid in pids.items():
                    part(pid, deck)
                    elements.setdefault(pid, set()).add((family, eid))
                if pids:
                    found |= np.isin(wanted, np.fromiter(pids, dtype=np.int64))
        self._moved = moved
        for pid, touched_rows in elements.items():
            parts[pid].elements_changed = len(touched_rows)
        if moved:
            pids = [kw.pid for kw in after.parts]
            nids, owners = after.graph.part_node_pairs(pids)
            ids = np.fromiter(moved, dtype=np.int64, count=len(moved))
            mask = np.isin(nids, ids)
            # The pairs repeat a node once per element that uses it; count it once.
            pairs = np.unique(np.stack([nids[mask], owners[mask]], axis=1), axis=0)
            for nid, pid in pairs.tolist():
                p = part(pid)
                p.nodes_moved += 1
                p.max_displacement = max(p.max_displacement, moved[nid])
        return dict(sorted(parts.items()))

    # -- audits -------------------------------------------------------------------------

    #: The audits whose result on *before* does not depend on the change asked about
    #: (quality looks at the changed parts only, so it is run each time).
    _WHOLE_MODEL = ("validation", "penetration", "connections", "materials", "sensors")

    def _focus_points(self) -> np.ndarray:
        """Where the moved nodes were and are: ``(2 K, 3)``."""
        ids = np.fromiter(self._moved, dtype=np.int64, count=len(self._moved))
        return np.vstack([self.before.graph.node_coordinates_of(ids),
                          self.after.graph.node_coordinates_of(ids)])

    def _before(self, name: str, run, parts=None):
        """``run(self.before)`` -- from :attr:`baseline` when an earlier check made it.

        ``parts``: the audit looks at these parts only (quality, mass), so they are
        part of what the result is kept under.
        """
        if self.baseline is None or (name not in self._WHOLE_MODEL and parts is None):
            return run(self.before)
        key = ((name, str(self.units)) if name == "materials"
               else (name, tuple(sorted(parts))) if parts is not None else name)
        if key not in self.baseline:
            self.baseline[key] = run(self.before)
        return self.baseline[key]

    def _audit(self, report: ChangeReport) -> None:
        cats = set(report.categories)
        touched = [pid for pid, p in report.parts.items() if p.status == "changed"]
        # Mass is compared part by part, so only over ids both decks have.
        weighed = [pid for pid in touched
                   if self.before.part(pid) is not None and self.after.part(pid) is not None]
        # A part the change added has no "before" to compare, but its mesh is as
        # much the change's as a moved node: a model built from scratch is all
        # added parts, and an inverted solid in it must be found here.
        added = [pid for pid, p in report.parts.items()
                 if p.status == "added" and self.after.part(pid) is not None]
        mesh_parts = [pid for pid, p in report.parts.items()
                      if p.status == "added"
                      or (p.status == "changed" and (p.nodes_moved or p.elements_changed))]
        renumbered = "renumbered" in cats

        wanted = {"validation": "every change"}
        if cats & {"geometry", "connectivity", "elements", "nodes"} and mesh_parts:
            wanted["quality"] = "nodes or elements changed"
        if cats & {"geometry", "connectivity", "elements", "thickness", "contacts", "section"}:
            wanted["penetration"] = "geometry, thickness or contacts changed"
        if cats & {"contacts", "constraints", "sets", "geometry", "renumbered"}:
            wanted["connections"] = "contacts, constraints, sets or geometry changed"
        if "sensors" in cats:
            wanted["sensors"] = "sensors changed"
        if cats & {"material", "curves"}:
            wanted["materials"] = "materials or curves changed"
        if (cats & {"thickness", "material", "section", "geometry", "elements", "parts"}
                and (weighed or added)):
            wanted["mass"] = "thickness, material or mesh changed"
        if self.requested is not None:
            wanted = {k: wanted.get(k, "requested") for k in self.requested}

        from . import (
            ConnectionAudit,
            MassProperties,
            MaterialAudit,
            MeshQuality,
            PenetrationChecker,
        )
        from .sensors import SensorCheck

        runs = {
            "validation": ("whole model",
                           lambda d: _Validation(d.validate(), repeated_cards(d))),
            "quality": (f"{len(mesh_parts)} part(s)",
                        lambda d: MeshQuality(d, parts=_present(d, mesh_parts)).run()),
            "penetration": ("every contact", lambda d: PenetrationChecker(d).run()),
            # only nodes moved: measured where they moved, the rest as before was
            "penetration_after": lambda before: PenetrationChecker(self.after).run(
                focus=self._focus_points(), baseline=before),
            "connections": ("whole model", lambda d: ConnectionAudit(d).run()),
            "sensors": ("whole model", lambda d: SensorCheck(d).run()),
            "materials": ("whole model", lambda d: MaterialAudit(
                d, units=self.units if d is self.before else self.units_after).run()),
        }
        focused = (self.baseline is not None and bool(self._moved)
                   and all(_position_only(d) for d in report.differences))
        for name in ("validation", "quality", "penetration", "connections", "materials",
                     "sensors"):
            if name not in wanted:
                # Elements came or changed but no part to audit them was found (and
                # no removed part explains it): an audit that should have run, said.
                if (name == "quality" and cats & {"elements", "connectivity"} and not mesh_parts
                        and self.requested is None
                        and not any(p.status == "removed" for p in report.parts.values())):
                    report.skip("quality", "elements changed, but no part of them was found")
                continue
            if name == "quality" and not mesh_parts:
                report.skip("quality", "no changed or added part with a mesh to check")
                continue
            scope, run = runs[name]
            outcome = AuditOutcome(name, wanted[name], scope)
            try:
                outcome.before = self._before(
                    name, run, parts=mesh_parts if name == "quality" else None)
                if name == "penetration" and focused:
                    outcome.scope += ", measured near the moved nodes"
                    outcome.after = runs["penetration_after"](outcome.before)
                else:
                    outcome.after = run(self.after)
            except Exception as exc:  # noqa: BLE001 -- an audit that fails is a gap, said so
                report.skip(name, f"the audit raised {type(exc).__name__}: {exc}")
                continue
            outcome.new, outcome.by_count = _new_findings(outcome.before, outcome.after,
                                                          renumbered)
            report.audits.append(outcome)

        if "mass" in wanted:
            if not (weighed or added):
                report.skip("mass", "no part to weigh (none present in both versions, none added)")
                return
            try:
                if weighed:
                    before = self._before(
                        "mass", lambda d: MassProperties(d, parts=weighed).run(), parts=weighed)
                    after = MassProperties(self.after, parts=weighed).run()
                new = MassProperties(self.after, parts=added).run() if added else None
            except Exception as exc:  # noqa: BLE001
                report.skip("mass", f"MassProperties raised {type(exc).__name__}: {exc}")
                return
            if weighed:
                for pid in weighed:
                    if pid in before.parts:
                        report.parts[pid].mass_before = float(before.parts[pid].mass)
                    if pid in after.parts:
                        report.parts[pid].mass_after = float(after.parts[pid].mass)
                report.mass_before = float(sum(b.mass for b in before.parts.values()))
                report.mass_after = float(sum(b.mass for b in after.parts.values()))
                for skip in after.skipped:
                    report.skip(f"mass: {skip.what}", skip.why)
            if new is not None:
                for pid in added:
                    if pid in new.parts:
                        report.parts[pid].mass_after = float(new.parts[pid].mass)
                report.mass_added = float(sum(b.mass for b in new.parts.values()))
                for skip in new.skipped:
                    report.skip(f"mass: {skip.what}", skip.why)


# ******************************************************************************
# Helpers

#: Cards LS-DYNA reads once: a second one overrides the first, whichever the
#: reader meets last -- so one more of them is a change nobody should make by
#: accident (an agent that "adds the end time" beside the two THUMS has).
ONCE_ONLY_CARDS = (
    "*CONTROL_ACCURACY", "*CONTROL_BULK_VISCOSITY", "*CONTROL_CONTACT",
    "*CONTROL_CPU", "*CONTROL_ENERGY", "*CONTROL_HOURGLASS", "*CONTROL_OUTPUT",
    "*CONTROL_PARALLEL", "*CONTROL_SHELL", "*CONTROL_SOLID", "*CONTROL_SOLUTION",
    "*CONTROL_TERMINATION", "*CONTROL_TIMESTEP", "*DATABASE_BINARY_D3PLOT",
    "*DATABASE_BINARY_D3THDT", "*DATABASE_BINARY_INTFOR", "*DATABASE_EXTENT_BINARY",
)


@dataclass(frozen=True)
class RepeatedCard:
    """A card LS-DYNA reads once, present ``count`` times: the last one read wins."""

    keyword: str
    count: int

    def __str__(self) -> str:
        return (f"{self.keyword} {self.count} times -- LS-DYNA reads it once, the last "
                "one read wins")


def repeated_cards(deck) -> list[RepeatedCard]:
    """Every card of :data:`ONCE_ONLY_CARDS` that ``deck`` holds more than once."""
    counts: dict[str, int] = {}
    for kw in deck.keywords:
        name = kw.name.upper()
        if name in ONCE_ONLY_CARDS:
            counts[name] = counts.get(name, 0) + 1
    return [RepeatedCard(n, c) for n, c in sorted(counts.items()) if c > 1]


@dataclass
class _Validation:
    """A :class:`ValidationReport` seen through the audits' interface, with the
    once-only cards that appear more than once."""

    report: object
    repeated: list = field(default_factory=list)

    @property
    def issues(self) -> list:
        return [*self.report.dangling, *self.report.duplicates, *self.repeated,
                *self.report.outside_label_range]

    @property
    def complete(self) -> bool:
        return self.report.complete

    def coverage(self) -> str:
        missing = len(self.report.unresolved_includes)
        return f"{missing} include(s) not found" if missing else "units not uniform"


_KEY_FIELDS = {
    "QualityIssue": ("kind", "element"),
    "Penetration": ("contact", "node", "edge"),
    "CoincidentSolid": ("contact_index", "elements"),
    "Intersection": ("contact", "edge", "facet"),
    "ConnectionIssue": ("kind", "where"),
    "MaterialIssue": ("kind", "where"),
    "DuplicateId": ("category", "id"),
    "OutsideLabelRange": ("include", "kind", "count"),
}


def _findings(report) -> list:
    for attr in ("issues", "penetrations"):
        if hasattr(report, attr):
            return [*getattr(report, attr), *getattr(report, "intersections", ()),
                    *getattr(report, "coincident_solids", ())]
    return []


def _key(finding):
    names = _KEY_FIELDS.get(type(finding).__name__)
    if names:
        return (type(finding).__name__, *(getattr(finding, n) for n in names))
    if is_dataclass(finding):
        return (type(finding).__name__,
                *(getattr(finding, f.name) for f in fields(finding)
                  if not isinstance(getattr(finding, f.name), float)))
    return (type(finding).__name__, str(finding))


def _kind(finding) -> str:
    return f"{type(finding).__name__}:{getattr(finding, 'kind', getattr(finding, 'category', ''))}"


def _new_findings(before, after, renumbered: bool) -> tuple[list, bool]:
    """Findings of ``after`` not in ``before``: by key, or by count after a renumbering."""
    old, new = _findings(before), _findings(after)
    if renumbered:
        counts = Counter(_kind(f) for f in old)
        out = []
        for f in new:
            if counts[_kind(f)] > 0:
                counts[_kind(f)] -= 1
            else:
                out.append(f)
        return out, True
    seen = {_key(f) for f in old}
    return [f for f in new if _key(f) not in seen], False


def _element_parts(deck, family: str, eids: np.ndarray) -> dict[int, int]:
    """``{element id: part id}`` for the ``family`` elements of ``deck`` among ``eids``."""
    from ..DynaParser.keywords.element import _ElementKeyword

    out: dict[int, int] = {}
    if not len(eids):
        return out
    wanted = sorted_unique(np.asarray(eids, dtype=np.int64))   # sorted once, see member()
    for kw in deck.keywords:
        if not (isinstance(kw, _ElementKeyword) and kw.kind == family and len(kw.table)
                and "pid" in kw.table.columns):
            continue
        hit = _detail.member(wanted, kw.ids)
        if hit.any():
            out.update(zip(kw.ids[hit].tolist(),
                           np.asarray(kw.table.column("pid"))[hit].tolist(), strict=True))
    return out


def _present(deck, pids) -> list[int]:
    return [pid for pid in pids if deck.part(pid) is not None]


def _within(diff, rel: float) -> bool:
    """True when a 'changed' difference is two reals equal within ``rel``."""
    if diff.kind != "changed":
        return False
    a, b = diff.old, diff.new
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return False
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= rel * max(abs(a), abs(b))


@cache
def _is_part_family(family: str) -> bool:
    """Whether ``family`` names a part card: ``*PART``, its options, ``*PART_COMPOSITE``."""
    from ..DynaParser.core.registry import resolve
    from ..DynaParser.keywords.part import PartKeyword

    cls, _ = resolve(family)
    return cls is not None and issubclass(cls, PartKeyword)


def _family(entity: str) -> tuple[str, str | None]:
    """``"*SECTION_SHELL 2"`` -> ``("*SECTION_SHELL", "2")``, ``"node 11"`` -> ``("node", "11")``.

    An id-less block matched by content (``"*CONTROL_TERMINATION #0"``) is its
    keyword's family, with ``None``; any other entity without a trailing id is
    its own family.
    """
    # String methods, not re: called for every difference, three times -- 5.8 M
    # calls on a THUMS renumbering, where the regular expressions cost 17 s.
    head, _, tail = entity.rpartition(" ")
    if head and tail.startswith("#"):
        return head, None
    if head == "parameter":
        return head, tail
    if "=" in tail:
        # a keyed row, "*BOUNDARY_SPC_NODE nid=2" (or "... 5 nid=2"): its keyword's
        name, _, rest = entity.partition(" ")
        return name.removesuffix("_TITLE"), rest
    digits = tail[1:] if tail.startswith("-") else tail
    if head and digits.isascii() and digits.isdigit():
        # "*MAT_ELASTIC_TITLE 1" and "*MAT_ELASTIC 1" are one family.
        return head.removesuffix("_TITLE"), tail
    return entity, None


def _card_text(diff) -> str:
    family, ident = _family(diff.entity)
    name = f"{family} {ident}" if ident else family
    if diff.kind != "changed":
        return f"{name} {diff.kind}"
    fld = (diff.field or "").removeprefix("values.")
    return f"{name} {fld} {_short(diff.old)} -> {_short(diff.new)}"


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _groups(diffs) -> list[Group]:
    groups: dict[str, Group] = {}
    seen: dict[str, set] = {}
    for d in diffs:
        family, _ = _family(d.entity)
        g = groups.setdefault(family, Group(family))
        entities = seen.setdefault(family, set())
        if d.kind == "added":
            g.added += 1
        elif d.kind == "removed":
            g.removed += 1
        else:
            if d.entity not in entities:
                g.changed += 1
            if d.field:
                g.fields[_field_name(d.field)] += 1
            size = _size(d.old, d.new)
            if size > g._largest_size:
                g._largest_size = size
                fld = _field_name(d.field or "")
                # the family heads the line already: the id and the field say which
                who = d.entity.removeprefix(f"{family} ") if family != d.entity else d.entity
                g.largest = f"{who}.{fld}: {_short(d.old)} -> {_short(d.new)}"
                if family != "node" and isinstance(d.old, float) and d.old \
                        and isinstance(d.new, (int, float)) and not isinstance(d.new, bool):
                    g.largest += f" ({(d.new - d.old) / abs(d.old):+.1%})"
        if d.entity not in entities and len(g.examples) < 3:
            g.examples.append(d.entity)
        entities.add(d.entity)
    return sorted(groups.values(), key=lambda g: g.total, reverse=True)


def _note_in(note: str, kinds) -> bool:
    """Whether a comparison note concerns the kinds compared (an unknown one does)."""
    text = note.removeprefix("old deck: ").removeprefix("new deck: ")
    kind = _detail.entity_kind(text.split(": ", 1)[0].split(" ", 1)[0].rstrip(":"))
    return kind == "other" or kind in kinds


def _size(old, new) -> float:
    if isinstance(old, bool) or isinstance(new, bool):
        return -1.0
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return abs(float(new) - float(old))
    return -1.0


def _position_only(diff) -> bool:
    """Whether ``diff`` leaves the penetration check with nothing but moved nodes.

    A node's coordinates, a material or a curve (no thickness among them), a
    part's title: after changes of only these kinds the check may measure near
    the moved nodes only (:meth:`PenetrationChecker.run`'s ``focus``).
    """
    family, _ = _family(diff.entity)
    if family == "node":
        return diff.kind == "changed" and diff.field in ("x", "y", "z", "tc", "rc")
    if family.startswith(("*MAT", "*DEFINE_CURVE", "*DEFINE_TABLE")):
        return True
    return (_is_part_family(family) and diff.kind == "changed"
            and diff.field in ("title", "heading"))


def _categories(diffs) -> list[str]:
    cats: set[str] = set()
    added: Counter = Counter()
    removed: Counter = Counter()
    for d in diffs:
        family, _ = _family(d.entity)
        fld = (d.field or "").removeprefix("values.")
        if d.kind == "added":
            added[family] += 1
        elif d.kind == "removed":
            removed[family] += 1
        if family == "node":
            cats.add("geometry" if d.kind == "changed" else "nodes")
        elif family in _ELEMENT_FAMILIES:
            # Option-table fields come prefixed with their table ("thic.thic1",
            # "thic.beta"); "*type" is the block's keyword form (_THICKNESS, ...).
            table, _, leaf = fld.rpartition(".")
            if d.kind != "changed":
                cats.add("elements")
            elif table == "thic" or _THICKNESS_FIELDS.match(leaf):
                cats.add("thickness")
            elif fld == "*type":
                cats.add("element options")
            elif _NODE_FIELDS.match(fld):
                cats.add("connectivity")
            elif fld == "pid":
                cats.add("element parts")
            elif _THICKNESS_FIELDS.match(fld):
                cats.add("thickness")
            else:
                cats.add("other")
        elif family == "*PART":
            if d.kind != "changed":
                cats.add("parts")
            elif fld == "secid":
                cats.add("section")
            elif fld == "mid":
                cats.add("material")
            else:
                cats.add("parts")
        elif family.startswith("*SECTION"):
            cats.add("thickness" if _THICKNESS_FIELDS.match(fld) else "section")
        elif family == "*NODE_THICKNESS" or family.startswith("*NODE_THICKNESS"):
            cats.add("thickness")
        elif family.startswith(("*MAT", "*EOS")):
            cats.add("material")
        elif family.startswith("*CONTACT"):
            cats.add("contacts")
        elif family.startswith(("*CONSTRAINED", "*JOINT")):
            cats.add("constraints")
        elif family.startswith("*SET"):
            cats.add("sets")
        elif family.startswith(("*DEFINE_CURVE", "*DEFINE_TABLE")):
            cats.add("curves")
        elif family.startswith("*PARAMETER") or family.startswith("parameter"):
            cats.add("parameters")
        elif family.startswith("*SENSOR"):
            cats.add("sensors")
        elif family.startswith(("*CONTROL", "*DATABASE")):
            cats.add("control")
        else:
            cats.add("other")
    # The same family losing some ids and gaining others is what a renumbering
    # (or a replacement) looks like from outside.
    if any(added[f] and removed[f] for f in added):
        cats.add("renumbered")
    return [c for c in CATEGORIES if c in cats]


def _natural_key(entity: str):
    """``node 2`` before ``node 10``."""
    head, _, tail = entity.rpartition(" ")
    try:
        return (head, 0, int(tail), "")
    except ValueError:
        return (head, 1, 0, tail)


def _counts(counts: Counter, limit: int = 6) -> str:
    """``"a.k (120), b.k (5)"`` -- biggest first."""
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    text = ", ".join(f"{name} ({n})" for name, n in ranked[:limit])
    return text + (f", ... (+{len(ranked) - limit} more)" if len(ranked) > limit else "")


def _part_weight(p: PartChange) -> tuple:
    return (p.status != "changed", p.nodes_moved + p.elements_changed + len(p.cards))


def _finding_text(finding) -> str:
    text = str(finding)
    if text.startswith(type(finding).__name__ + "("):
        items = []
        for f in fields(finding) if is_dataclass(finding) else ():
            value = getattr(finding, f.name)
            items.append(f"{f.name}={_short(value)}")
        text = f"{type(finding).__name__}({', '.join(items)})"
    return text if len(text) <= 160 else text[:157] + "..."
