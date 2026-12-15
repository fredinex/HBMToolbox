"""Merge one deck into another without an id clash: :func:`plan_merge`, :func:`merge_decks`.

``deck.add_deck(other)`` appends keywords and leaves the ids alone, and
``ids.remap_ids`` moves ids; putting a seat, a belt and a body into one model
needs the step between -- which ids to move, by how much, and whether the
result can still be written. That is this module:

1. **Per id kind, an offset.** For every kind the source *defines* (nodes,
   elements, parts, curves, each set kind, ...) the smallest round offset that
   clears the master's ids of that kind -- none at all when the two do not
   collide. A block of its own is preferred, interleaving into the master's
   unused numbers is the fallback, and neither may push an id past what the
   master's 8-column fields hold (:func:`free_offset`). A multiple of a power
   of ten keeps the ids' trailing digits, so an HBM-style numbering still
   reads the way it was written. Explicit offsets can be given instead, per
   kind or for all.
2. **Only the source's own ids move.** A reference to an id the source does not
   define -- a seat contact naming the body's part set -- is *external*: it is
   left as written, reported, and checked against the master (it should
   resolve there, or it is dangling either way).
3. **Refused, not half-done.** The source's remap must come back complete (no
   undeclared keyword, no ``&parameter`` id, no generated range split in two),
   the shifted ids must not collide with the master's, and every shifted
   keyword must still *write* in the master's format -- the 8-column fields an
   HBM's 8-digit ids already fill are exactly where an offset overflows. Any
   of those, and the source is put back as it was and :class:`MergeError`
   says why; nothing is added to the master.

:func:`plan_merge` takes every one of those decisions -- and the next ones --
and changes nothing; :func:`merge_decks` is the same planning followed by the
rewrite. Besides the ids:

* **I10.** Ids that no longer fit 8 digits can switch the master to
  ``*KEYWORD I10=Y`` (``widen=True``); the plan says when that would help.
* **The master's model-wide cards stay.** A ``*TITLE`` / ``*CONTROL_`` /
  global ``*DATABASE_`` card the master has is dropped from the source, one
  only the source has is kept (:func:`is_model_wide` draws the line);
  ``*PARAMETER`` s defined alike are merged, defined differently are refused.
* **"All parts" is warned about**, in either deck: a contact side or set that
  now spans both models.

Verbatim (unsupported) blocks are where this cannot see: a master's may hold
ids that clash, a source's are carried over with their ids unmoved. Both are
listed in the report's ``skipped`` -- the coverage contract of
:class:`~HBMToolbox.Tools.report.CheckReport`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..._arrays import sorted_unique
from ..io import formats
from . import ids as registry


class MergeError(ValueError):
    """A merge that was refused; ``report`` says why, and nothing was changed."""

    def __init__(self, message: str, report: MergeReport) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class MergeNote:
    """One thing the merge names without it being an error: ``what``, ``why``."""

    what: str
    why: str

    def __str__(self) -> str:
        return f"{self.what}: {self.why}"


_Skip = MergeNote      # what ``skipped`` holds, under its old name


@dataclass(frozen=True)
class ScopeWarning:
    """A place that means "all parts" and so spans both models once merged."""

    deck: str          # "master" or "source"
    keyword: str       # the keyword as a reader names it
    why: str

    def __str__(self) -> str:
        return f"{self.deck}: {self.keyword}: {self.why}"


@dataclass(frozen=True)
class KindPlan:
    """What the merge does to one id kind: the source's range, the shift, the result."""

    kind: str
    count: int          # ids of this kind the source defines
    low: int            # the source's smallest and largest
    high: int
    offset: int
    new_low: int        # ... and where they end up
    new_high: int


@dataclass
class MergeReport:
    """What :func:`plan_merge` decided or :func:`merge_decks` did, and what it
    could not vouch for.

    Attributes
    ----------
    kinds : dict
        ``kind -> KindPlan``: per id kind the source defines, how many ids, their
        range, the offset and the range they land in.
    offsets : dict
        ``kind -> offset`` applied to the source's own ids (0: left as they were).
    moved : dict
        ``kind -> how many id values were rewritten`` (counted by a plan too).
    external : dict
        ``kind -> ids the source references but does not define``, left as
        written. :attr:`unresolved` holds those the master does not define either.
    clashes : dict
        ``kind -> ids`` the source would have duplicated in the master.
    overflow : list of str
        Ids that no longer fit their column: a plan's estimate (the largest id
        of a node, element or part against the narrowest, I8, column), a merge's
        verdict from writing every shifted keyword.
    needs_i10 : bool
        Some shifted id does not fit the master's current id columns but would
        in I10 (10-digit ids). :attr:`i10` says the merge goes there.
    i10 : bool
        The master is (or, for a plan, will be) switched to ``*KEYWORD I10=Y``:
        needed, and asked for with ``widen=True``.
    dropped : list of MergeNote
        The source's model-wide cards (and ``*PARAMETER`` definitions) not carried
        over because the master has its own.
    from_source : list of MergeNote
        Model-wide cards only the source has, kept: the master gains them.
    parameter_conflicts : dict
        ``name -> (master value, source value)`` for a ``*PARAMETER`` defined in
        both with different values: refused.
    spans_both : list of ScopeWarning
        Contact sides and sets that mean "all parts" -- in either deck -- and
        will now take in the other model's parts too. A warning, not a refusal.
    skipped : list
        What could not be checked or moved: see the module docstring.
    refusal : str or None
        Why the merge would be (or was) refused, from what is known without
        writing; ``None`` when nothing in the way. Writing the shifted keywords
        is the last check and only a merge does it.
    added : int
        Keywords added to the master (0 for a plan, or a refused merge).
    """

    kinds: dict[str, KindPlan] = field(default_factory=dict)
    offsets: dict[str, int] = field(default_factory=dict)
    moved: dict[str, int] = field(default_factory=dict)
    external: dict[str, list[int]] = field(default_factory=dict)
    unresolved: dict[str, list[int]] = field(default_factory=dict)
    clashes: dict[str, list[int]] = field(default_factory=dict)
    overflow: list[str] = field(default_factory=list)
    needs_i10: bool = False
    i10: bool = False
    dropped: list[MergeNote] = field(default_factory=list)
    from_source: list[MergeNote] = field(default_factory=list)
    parameter_conflicts: dict[str, tuple[str, str]] = field(default_factory=dict)
    spans_both: list[ScopeWarning] = field(default_factory=list)
    skipped: list[MergeNote] = field(default_factory=list)
    refusal: str | None = None
    added: int = 0

    @property
    def ok(self) -> bool:
        """No clash, overflow or parameter conflict, no reference left dangling
        by the merge."""
        return not (self.clashes or self.overflow or self.unresolved
                    or self.parameter_conflicts)

    @property
    def complete(self) -> bool:
        return not self.skipped

    def skip(self, what, why: str) -> None:
        self.skipped.append(MergeNote(str(what), why))

    def summary(self) -> str:
        moved = ", ".join(f"{kind} +{off}" for kind, off in sorted(self.offsets.items())
                          if off) or "no ids moved"
        lines = [f"merge: {self.added} keywords added; {moved}"]
        if self.i10:
            lines.append("  the master is switched to I10 (10-digit ids)")
        elif self.needs_i10:
            lines.append("  the ids do not fit 8 digits; I10 would hold them")
        if self.external:
            n = sum(len(v) for v in self.external.values())
            lines.append(f"  {n} external reference(s) left as written"
                         + (f", {sum(len(v) for v in self.unresolved.values())} "
                            "resolve in neither deck" if self.unresolved else
                            ", all resolved by the master"))
        for kind, clash in sorted(self.clashes.items()):
            lines.append(f"  clash: {len(clash)} {kind} id(s), e.g. {clash[:5]}")
        for what in self.overflow[:10]:
            lines.append(f"  overflow: {what}")
        for name, (mine, theirs) in sorted(self.parameter_conflicts.items()):
            lines.append(f"  parameter {name}: {mine!r} in the master, {theirs!r} in the source")
        for note in self.dropped[:10]:
            lines.append(f"  dropped -- {note}")
        for note in self.from_source[:10]:
            lines.append(f"  kept from the source -- {note}")
        for warning in self.spans_both[:10]:
            lines.append(f"  spans both models -- {warning}")
        for skip in self.skipped[:10]:
            lines.append(f"  not checked -- {skip}")
        return "\n".join(lines)


def free_offset(taken: np.ndarray, ids: np.ndarray, step: int | None = None,
                limit: int | None = None, *, tries: int = 2000) -> int | None:
    """The smallest round offset moving ``ids`` clear of ``taken``, or None.

    0 when the two sets do not share an id at all. Otherwise, in order of
    preference, and never taking an id above ``limit`` (the largest the id
    columns can hold -- ``99 999 999`` for the 8-column fields of the standard
    format):

    1. **A block of its own.** The whole shifted range ``[min + d, max + d]``
       in a gap of ``taken``, ``d`` a multiple of ``step`` -- by default the
       power of ten above the source's span, so a source numbered 1..5 000
       moves in steps of 10 000 and keeps its trailing digits. Smaller powers
       of ten are tried when that runs past ``limit``.
    2. **Interleaved.** A source spread over the same range as the master (an
       HBM's parts numbered across 80 million ids) has no gap that size; then
       any multiple of a power of ten that duplicates no id will do, the ids
       landing in the master's unused numbers. ``tries`` bounds the candidates
       per power of ten.

    None when neither finds one under ``limit``.

    Examples
    --------
    >>> free_offset(np.array([1, 2, 3]), np.array([5, 6]))
    0
    >>> free_offset(np.array([1, 2, 3, 15]), np.array([1, 2]))
    10
    >>> free_offset(np.arange(1, 200), np.array([1, 2]), step=1000)
    1000
    >>> free_offset(np.array([1, 2, 3, 11, 12]), np.array([1, 2, 3]), limit=30)
    20
    >>> free_offset(np.array([1, 2, 3, 11, 12]), np.array([1, 2, 3]), limit=20)
    3
    >>> free_offset(np.array([1, 2, 3, 5, 7, 9]), np.array([1, 3]), limit=8)
    3
    """
    taken = sorted_unique(np.asarray(taken, dtype=np.int64))
    ids = sorted_unique(np.asarray(ids, dtype=np.int64))
    if not len(taken) or not len(ids):
        return 0
    if not _hits(taken, ids):
        return 0
    lo, hi = int(ids[0]), int(ids[-1])
    limit = np.iinfo(np.int64).max // 2 if limit is None else int(limit)
    steps = [step] if step is not None else \
        [10 ** k for k in range(len(str(hi - lo + 1)), -1, -1)]
    for s in steps:                                    # 1. a block of its own
        d = s
        while hi + d <= limit:
            i = int(np.searchsorted(taken, lo + d, "left"))
            if i == len(taken) or int(taken[i]) > hi + d:
                return d
            j = int(np.searchsorted(taken, hi + d, "right")) - 1
            d = -(-(int(taken[j]) + 1 - lo) // s) * s          # past the blocker
    sample = ids[::max(1, len(ids) // 256)]
    for s in steps:                                    # 2. interleaved
        for k in range(1, tries + 1):
            d = k * s
            if hi + d > limit:
                break
            # a few ids first: most candidates fail there, and a full test of
            # millions of ids per candidate is what made this search slow
            if _hits(taken, sample + d) or _hits(taken, ids + d):
                continue
            return d
    return None


#: Kinds that always sit in 8-wide columns (a node or element id, the PID of an
#: element); the others mostly sit in 10-wide ones, which an offset may use.
_NARROW_KINDS = ("node", "element", "part")
_WIDE_LIMIT = 10 ** 10 - 1             # the 10-digit id columns of I10 format
_CAP = 2 ** 62                         # LONG format's 20 digits do not fit an int64


@dataclass
class _Decision:
    """What the planning step hands the applying one (internal)."""

    own: dict
    moves: dict
    base_mode: str
    can_widen: bool
    drops: list           # (keyword, entries or None): the source's to leave out


def plan_merge(master, source, offsets="auto", *, step: int | None = None,
               strict: bool = True, include=None, widen: bool = False) -> MergeReport:
    """What :func:`merge_decks` would do, changing nothing -- in either deck.

    The same decisions and checks, taken by the same code: the offset of every
    id kind and the range it lands in (:attr:`MergeReport.kinds`), clashes, ids
    that no longer fit their column (and whether I10 would hold them), the
    references left external, the model-wide cards and ``*PARAMETER`` s that
    would be dropped, the places that mean "all parts", what could not be
    moved. The id rewrites are counted in a dry run, so :attr:`~MergeReport.moved`
    and ``skipped`` are what the merge reports.

    Overflow is judged from the largest ids against the narrowest column of the
    master's format -- node, element and part ids sit in 8-wide fields; the
    other kinds only when an automatic offset had no room elsewhere. The merge
    itself writes every shifted keyword as the last check, so a plan with no
    :attr:`~MergeReport.refusal` can still be refused there, for an id in a
    narrow field the estimate did not know of.

    Parameters are those of :func:`merge_decks`; ``strict`` decides whether an
    incomplete remap is a refusal.
    """
    report, ctx = _decide(master, source, offsets, step, include, widen)
    remap = registry.IdRemapReport()
    for kind, d in ctx.moves.items():
        registry.remap_ids(source.keywords, registry.shift_members(ctx.own[kind], d),
                           kinds=[kind], report=remap, dry_run=True)
    _after_remap(source, report, remap, ctx.moves, strict)
    return report


def _hits(taken: np.ndarray, moved: np.ndarray) -> bool:
    """Whether any of ``moved`` is in the sorted ``taken``."""
    pos = np.clip(np.searchsorted(taken, moved), 0, len(taken) - 1)
    return bool((taken[pos] == moved).any())


def _common(ids: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The sorted ``ids`` that are in the sorted ``base`` -- what
    ``np.intersect1d`` gives for two sorted unique arrays, without sorting
    them both again (two seconds a plan of two body models)."""
    if not len(ids) or not len(base):
        return ids[:0]
    pos = np.clip(np.searchsorted(base, ids), 0, len(base) - 1)
    return ids[base[pos] == ids]


def merge_decks(master, source, offsets="auto", *, step: int | None = None,
                strict: bool = True, include=None, widen: bool = False,
                plan: MergeReport | None = None) -> MergeReport:
    """Move ``source``'s ids clear of ``master``'s, then add it to ``master``.

    :func:`plan_merge` says first what this will do; both take their decisions
    from the same code.

    Parameters
    ----------
    master, source : Deck
        ``source`` is consumed: its keywords move into ``master``.
    offsets : "auto", int or dict
        ``"auto"`` picks one per kind (:func:`free_offset`); an int applies to
        every kind the source defines; a dict ``{kind: offset}`` fixes some and
        leaves the rest ``"auto"``.
    step : int, optional
        The rounding of an automatic offset (see :func:`free_offset`).
    strict : bool
        Refuse an incomplete remap (default). With ``False`` it is merged and
        the gaps listed in ``skipped``. A clash or an overflow is always refused.
    include : IncludeFile or str, optional
        The file of ``master`` the source's keywords go into (default: the
        master file). Where it has a label range for a kind (``$PR_MIN_LABEL``
        ...), an automatic offset puts the source's ids of that kind inside it:
        left as they are when they already fit without a clash, else moved to
        start at the range's low end and on from there; one that cannot fit
        is a clash.
    widen : bool
        Allow the master to go to ``*KEYWORD I10=Y`` (10-digit ids) when the
        shifted ids do not fit its 8-digit columns: an automatic offset may then
        use the room up to 9 999 999 999, and a shifted keyword that does not
        write in 8 digits is tried in 10. The merge is verified by writing in
        the format it ends in. Without it a deck in standard format stays so
        and :attr:`MergeReport.needs_i10` says when I10 would have held the ids.
    plan : MergeReport, optional
        A plan from :func:`plan_merge`: its offsets (and its I10) are applied
        instead of choosing again.

    Raises
    ------
    MergeError
        With the report, when the merge was refused. ``source`` is then as it
        was, and ``master`` too.
    """
    if plan is not None:
        offsets = dict(plan.offsets)
        widen = widen or plan.i10
    report, ctx = _decide(master, source, offsets, step, include, widen)
    if report.refusal:
        raise MergeError(report.refusal, report)

    remap = registry.IdRemapReport()
    for kind, d in ctx.moves.items():
        registry.remap_ids(source.keywords, registry.shift_members(ctx.own[kind], d),
                           kinds=[kind], report=remap)
    _after_remap(source, report, remap, ctx.moves, strict)

    def undo(message: str):
        for kind, d in ctx.moves.items():
            registry.remap_ids(source.keywords,
                               registry.shift_members(ctx.own[kind] + d, -d),
                               kinds=[kind])
        report.moved = {}
        raise MergeError(message, report)

    if report.refusal:
        undo(report.refusal)
    # Writing is the last check: every shifted keyword must still fit its
    # columns in the format the master ends up in.
    modes = ["i10"] if report.i10 else [ctx.base_mode]
    if ctx.can_widen and widen and not report.i10:
        modes.append("i10")
    if ctx.moves or formats.deck_mode(source.long, source.i10) != ctx.base_mode:
        for mode in modes:
            bad = _write_overflows(source.keywords, mode)
            if not bad:
                if mode == "i10" and not report.i10:
                    report.i10 = report.needs_i10 = True
                report.overflow = []
                break
            report.overflow = bad
        if report.overflow:
            undo("a shifted id no longer fits its field in the master's format")
    if report.i10:
        master.i10 = True

    for keyword, entries in ctx.drops:
        if entries is None:
            source.remove(keyword)
        else:
            gone = {id(e) for e in entries}
            keyword.entries = [e for e in keyword.entries if id(e) not in gone]
            if not keyword.entries:
                source.remove(keyword)
    report.added = len(master.add_deck(source, include))
    return report


def _write_overflows(keywords, mode: str) -> list[str]:
    """The keywords that do not write in ``mode``, with the field."""
    out = []
    with formats.format_mode(mode):
        for kw in keywords:
            try:
                kw.write()
            except formats.FieldOverflowError as exc:
                out.append(f"{kw.name}: {exc}")
    return out


def _after_remap(source, report: MergeReport, remap, moves: dict, strict: bool) -> None:
    """Take a (dry or real) remap's outcome into the report."""
    report.moved = dict(remap.rewritten)
    for skip in remap.skipped:
        report.skip(skip.what, skip.why)
    if moves:
        for name in sorted({kw.name for kw in source.model_unsupported}):
            report.skip(name, "kept verbatim, its ids were not moved")
    if strict and not remap.complete and not report.refusal:
        report.refusal = "the source's ids could not all be moved (see report.skipped)"


def _decide(master, source, offsets, step, include, widen: bool):
    """The offsets and every check that needs no id rewritten: ``(report, decision)``.

    Reads both decks and changes neither. ``report.refusal`` is set when a
    clash, an overflow or a parameter conflict already rules the merge out.
    """
    report = MergeReport()
    taken = master.graph._defined_ids()
    own = source.graph._defined_ids()
    base_mode = formats.deck_mode(master.long, master.i10)
    # The narrowest id column is an I8 (a node, an element, an element's PID);
    # in the master's format that is the ceiling an automatic offset stays under.
    with formats.format_mode(base_mode):
        limit = min(10 ** formats.eff_width(8) - 1, _CAP)
    can_widen = base_mode == "standard"
    wide = _WIDE_LIMIT if can_widen else limit
    past: dict[str, int] = {}          # kind -> its new largest id, past `limit`

    for kind, ids in sorted(own.items()):
        if not len(ids):
            continue
        chosen = offsets.get(kind, "auto") if isinstance(offsets, dict) else offsets
        base = taken.get(kind, np.empty(0, dtype=np.int64))
        low, high = int(ids.min()), int(ids.max())
        forced = False
        if chosen == "auto":
            found = master.label_range(kind, include)
            d = _auto_offset(found, base, ids, step, limit)
            if d is None and can_widen:
                # none in 8 digits: has I10 the room?
                room = _auto_offset(found, base, ids, step, wide)
                report.needs_i10 = report.needs_i10 or room is not None
                if widen:
                    d, forced = room, room is not None
            if d is None:
                report.clashes[kind] = [int(i) for i in _common(ids, base)[:1000]]
                report.offsets[kind] = 0
                report.kinds[kind] = KindPlan(kind, len(ids), low, high, 0, low, high)
                continue
        else:
            d = int(chosen)
        report.offsets[kind] = d
        report.kinds[kind] = KindPlan(kind, len(ids), low, high, d, low + d, high + d)
        if high + d > limit and (forced or kind in _NARROW_KINDS):
            past[kind] = high + d
        clash = _common(ids + d, base)
        if len(clash):
            report.clashes[kind] = [int(i) for i in clash[:1000]]

    if past:
        fits = can_widen and max(past.values()) <= wide
        report.needs_i10 = report.needs_i10 or fits
        if fits and widen:
            report.i10 = True
        else:
            for kind, top in sorted(past.items()):
                report.overflow.append(
                    f"{kind} ids would reach {top}, past the {len(str(limit))}-digit "
                    f"columns" + (" (I10 would hold them)" if fits else ""))

    _externals(master, source, taken, report)
    for kind, names in master.graph._verbatim_kinds().items():
        if kind in report.offsets:
            report.skip(", ".join(names), f"kept verbatim in the master, may hold "
                                          f"{kind} ids not checked for a clash")
    drops = _model_wide(master, source, report)
    report.spans_both = _spans_both(master, "master") + _spans_both(source, "source")

    if report.clashes:
        report.refusal = ("the shifted ids clash with the master's (or no offset "
                          "under the column limit clears them)")
    elif report.overflow:
        report.refusal = "a shifted id no longer fits its field in the master's format"
    elif report.parameter_conflicts:
        report.refusal = ("a *PARAMETER is defined in both decks with different "
                          "values: " + ", ".join(sorted(report.parameter_conflicts)))
    moves = {kind: d for kind, d in report.offsets.items() if d}
    return report, _Decision(own, moves, base_mode, can_widen, drops)


def _auto_offset(found, base, ids, step, top: int) -> int | None:
    """The automatic offset of one kind under ``top``: into its label range
    ``found`` when it has one, else :func:`free_offset`."""
    if found is None:
        return free_offset(base, ids, step, top)
    return _offset_into(found, base, ids, step, top)


# -- model-wide cards -------------------------------------------------------------
def is_model_wide(kw) -> bool:
    """Whether ``kw`` is a setting of the whole run, not content of the model.

    ``*TITLE``; a ``*CONTROL_`` card; a ``*DATABASE_`` card. The last two are
    settings *unless they point at something in the model*: a keyword of those
    families whose class declares an id reference to anything but a load curve
    (the output-interval curve of ``*DATABASE_GLSTAT``, say) is content --
    ``*DATABASE_HISTORY_NODE`` names nodes, ``*DATABASE_CROSS_SECTION_PLANE``
    defines a section other cards refer to -- and is kept and renumbered like any
    other. A class with no declaration is content too: nothing is dropped that
    might hold ids. Keywords kept verbatim have no class to ask, so only their
    names do: ``*TITLE`` and ``*CONTROL_*`` count, ``*DATABASE_*`` does not.
    """
    name = kw.name.upper()
    if name == "*TITLE":
        return True
    if not name.startswith(("*CONTROL_", "*DATABASE_")):
        return False
    refs = registry.refs_for(kw)
    if refs is None:
        return name.startswith("*CONTROL_") and not hasattr(kw, "values")
    # A class can say it is a setting whatever it points at: d3plot's PSETID
    # names the parts left out of the output, which is not model content.
    return getattr(kw, "MODEL_WIDE", False) or all(
        ref.kind == registry.CURVE for ref in refs)


def _model_wide(master, source, report: MergeReport) -> list:
    """Decide the source's model-wide cards and ``*PARAMETER`` s; return the drops.

    A card the master has too is dropped from the source (listed in
    ``report.dropped``); one only the source has is kept (``report.from_source``).
    A parameter defined in both with the same value is dropped, with a different
    one it is a conflict.
    """
    from ..keywords.parameter import ParameterExpressionKeyword, ParameterKeyword

    drops: list = []
    mine = {kw.name.upper() for kw in (*master.keywords, *master.model_unsupported)
            if is_model_wide(kw)}
    seen: set[str] = set()
    for kw in (*source.keywords, *source.model_unsupported):
        name = kw.name.upper()
        if name in ("*KEYWORD", "*END") or not is_model_wide(kw):
            continue
        if name in mine:
            drops.append((kw, None))
            report.dropped.append(MergeNote(name, "the master has its own"))
        elif name not in seen:
            seen.add(name)
            report.from_source.append(MergeNote(name, "only the source has it"))

    defined = {entry.name: entry
               for cls in (ParameterKeyword, ParameterExpressionKeyword)
               for kw in master._by_type.get(cls, ()) for entry in kw.entries}
    for cls in (ParameterKeyword, ParameterExpressionKeyword):
        for kw in source._by_type.get(cls, ()):
            gone = []
            for entry in kw.entries:
                other = defined.get(entry.name)
                if other is None:
                    continue
                if _same_parameter(other, entry):
                    gone.append(entry)
                    report.dropped.append(MergeNote(
                        f"{kw.name} {entry.name}", "defined the same in the master"))
                else:
                    report.parameter_conflicts[entry.name] = (
                        f"{other.ptype}{other.raw.strip()}", f"{entry.ptype}{entry.raw.strip()}")
            if gone:
                drops.append((kw, gone))
    return drops


def _same_parameter(a, b) -> bool:
    if a.ptype.upper() != b.ptype.upper() or a.is_expression != b.is_expression:
        return False
    x, y = a.raw.strip(), b.raw.strip()
    if x == y:
        return True
    try:
        return float(x.lower().replace("d", "e")) == float(y.lower().replace("d", "e"))
    except ValueError:
        return False


# -- "all parts" ------------------------------------------------------------------
def _spans_both(deck, label: str) -> list[ScopeWarning]:
    """Contact sides and sets of ``deck`` that mean "all parts".

    After a merge they take in the other model's parts too: a contact side of
    SURFATYP / SURFBTYP 5 (every non-spot-weld part) or 6 (all but an exempted part
    set), a blank SURFA on a single-surface contact (a blank SURFB, and SURFB
    not of type 5), ``*SET_PART_ALL``-like sets, and a ``*SET_*_GENERAL`` with an
    ``ALL`` (or ``NALL``) option card.
    """
    import re

    from ..keywords.contact import ContactKeyword
    from ..keywords.set import _SetGeneralBase

    out: list[ScopeWarning] = []

    def warn(kw, why: str) -> None:
        out.append(ScopeWarning(label, registry.describe_keyword(kw), why))

    def num(value):
        return int(value) if isinstance(value, (int, np.integer)) and not isinstance(
            value, bool) else None

    for kw in (*deck.keywords, *deck.unsupported):
        if isinstance(kw, ContactKeyword):
            values = getattr(kw, "values", None)
            if not isinstance(values, dict):
                continue
            surfa, surfb = num(values.get("surfa")) or 0, num(values.get("surfb")) or 0
            surfatyp, surfbtyp = num(values.get("surfatyp")), num(values.get("surfbtyp"))
            for side, styp in (("SURFA", surfatyp), ("SURFB", surfbtyp)):
                if styp == 5:
                    warn(kw, f"{side} type 5: every non-spot-weld part")
                elif styp == 6:
                    warn(kw, f"{side} type 6: every part but an exempted part set")
            if not surfb and surfbtyp != 5 and not surfa and surfatyp not in (5, 6):
                warn(kw, "blank SURFA on a single-surface contact: every part")
        elif isinstance(kw, _SetGeneralBase):
            if any(str(e.option).upper() in ("ALL", "NALL") for e in kw.entries):
                warn(kw, "an ALL option takes in every entity of its kind")
        elif re.match(r"\*SET_\w*_ALL\b", kw.name.upper()):
            warn(kw, "a set of everything")
    return out


def _offset_into(found, base: np.ndarray, ids: np.ndarray, step, limit: int) -> int | None:
    """An offset putting all of ``ids`` inside the label range ``found`` and
    clear of ``base``: 0 when they already are, else the smallest from the
    range's low end on (:func:`free_offset` past that start); ``None`` when
    the range cannot take them."""
    low = 1 if found.low is None else found.low
    high = limit if found.high is None else min(int(found.high), limit)
    lo, hi = int(ids.min()), int(ids.max())
    if low <= lo and hi <= high and not (len(base) and _hits(base, ids)):
        return 0
    start = low - lo
    if hi + start > high:
        return None
    more = free_offset(base, ids + start, step, high)
    return None if more is None else start + more


def _externals(master, source, taken: dict, report: MergeReport) -> None:
    """The source's references to ids it does not define, and whether the master does."""
    external: dict[str, set[int]] = defaultdict(set)
    for item in source.validate().dangling:
        if isinstance(item.missing_id, (int, np.integer)):   # not a &parameter
            external[item.kind].add(int(item.missing_id))
    for kind, ids in external.items():
        report.external[kind] = sorted(ids)
        base = taken.get(kind)
        missing = [i for i in sorted(ids)
                   if base is None or not _contains(base, i)]
        if missing:
            report.unresolved[kind] = missing


def _contains(sorted_ids: np.ndarray, value: int) -> bool:
    i = int(np.searchsorted(sorted_ids, value))
    return i < len(sorted_ids) and int(sorted_ids[i]) == value
