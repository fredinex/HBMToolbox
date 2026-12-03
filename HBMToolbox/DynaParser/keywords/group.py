"""The ``*GROUP`` keyword (LS-PrePost / PRIMER group definitions).

``*GROUP`` blocks are not native LS-DYNA solver keywords: PRIMER and LS-PrePost
write them *after* the ``*END`` terminator to record how the model is divided
into named groups. Each block carries a group name, a group id (optionally
followed by visual attributes) and one or more entity lines describing what
belongs to the group (primer.pdf section 9.24, "Group Format")::

    *GROUP
    occupant
    1
    PART 100:199

Entities are added in three ways (and any type -- ``PART``, ``SHELL``, ``NODE``,
...): as a **range** (``PART 100:199``), as an explicit **list**
(``PART 100 200 300``) or as **all** of a type (``PART ALL``); an optional
``BOX n`` suffix restricts a line to a box, and a leading ``-`` (``-PART ...``)
removes entities instead of adding them.

Because the format is rich -- and PRIMER strongly recommends not editing groups
by hand -- a parsed block is kept **verbatim** and written back unchanged, so it
round-trips exactly regardless of which forms it uses. The group name, id and the
parts it adds and removes are parsed out for querying
(:meth:`GroupKeyword.contains_part`) and editing
(:meth:`GroupKeyword.add_parts` / :meth:`GroupKeyword.remove_parts`); an edited
block rewrites only those lines and keeps everything else as read. The writer
emits the blocks after ``*END`` (their canonical export rank is the highest in
the deck).
"""

from __future__ import annotations

from ..core.keyword import Keyword
from ..core.registry import register
from ..io import formats

#: Ids per synthesised ``PART`` list line, so a written line stays readable.
_IDS_PER_LINE = 10


def _has_box(spec: str) -> bool:
    """Whether an entity line's ids end in a ``BOX n`` filter."""
    tokens = formats.split_tokens(spec)
    return len(tokens) >= 2 and tokens[-2].upper() == "BOX"


def _part_ranges_from_spec(spec: str) -> list[tuple[int, int]]:
    """Parse the ids after ``PART`` into inclusive ``(lo, hi)`` ranges.

    Handles a single id (``5`` -> ``(5, 5)``), an explicit list
    (``100 200 300`` -> three point ranges) and a colon range
    (``100:199`` -> ``(100, 199)``), optionally followed by a ``BOX n`` filter
    (dropped). Non-numeric tokens such as ``ALL`` are skipped -- they cannot be
    resolved to ids here -- so the line is preserved but adds no queryable range.
    """
    tokens = formats.split_tokens(spec)
    if len(tokens) >= 2 and tokens[-2].upper() == "BOX":
        tokens = tokens[:-2]                      # drop a trailing "BOX <n>" filter
    ranges: list[tuple[int, int]] = []
    for token in tokens:
        lo, sep, hi = token.partition(":")
        if sep and lo.lstrip("+-").isdigit() and hi.lstrip("+-").isdigit():
            ranges.append((int(lo), int(hi)))
        elif not sep and token.lstrip("+-").isdigit():
            ranges.append((int(token), int(token)))
        # else: ALL / a keyword / a box token -> not an id range, skip it
    return ranges


def _is_all(spec: str) -> bool:
    tokens = formats.split_tokens(spec)
    return bool(tokens) and tokens[0].upper() == "ALL"


def _merged(ranges) -> list[tuple[int, int]]:
    """``ranges`` sorted, with overlapping and touching ones joined."""
    out: list[tuple[int, int]] = []
    for lo, hi in sorted((min(a, b), max(a, b)) for a, b in ranges):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _without(ranges, ids) -> list[tuple[int, int]]:
    """``ranges`` (merged) with every id of ``ids`` cut out."""
    out = _merged(ranges)
    for pid in sorted(set(ids)):
        cut: list[tuple[int, int]] = []
        for lo, hi in out:
            if lo <= pid <= hi:
                cut.extend(r for r in ((lo, pid - 1), (pid + 1, hi)) if r[0] <= r[1])
            else:
                cut.append((lo, hi))
        out = cut
    return out


def _in(ranges, pid: int) -> bool:
    return any(lo <= pid <= hi for lo, hi in ranges)


def _entity_lines(entity: str, ranges) -> list[str]:
    """The ``PART`` (or ``-PART``) lines for ``ranges``: a run of three ids or
    more as a range (``PART 10:20``), the rest as id lists (``PART 3 5 7``)."""
    lines: list[str] = []
    singles: list[int] = []
    for lo, hi in _merged(ranges):
        if hi - lo >= 2:
            lines.append(f"{entity} {lo}:{hi}")
        else:
            singles.extend(range(lo, hi + 1))
    for i in range(0, len(singles), _IDS_PER_LINE):
        lines.append(f"{entity} " + " ".join(str(v) for v in singles[i:i + _IDS_PER_LINE]))
    return lines


def _is_part_line(upper: str) -> bool:
    """A ``PART`` / ``-PART`` entity line (not ``PART_...`` or another entity)."""
    head = upper.split(None, 1)[0] if upper.split() else ""
    return head in ("PART", "-PART")


@register
class GroupKeyword(Keyword):
    """``*GROUP`` -- a named, id'd group (a post-``*END`` LS-PrePost/PRIMER block).

    Membership follows the manual's order of calculation: every adding line
    first, then every removing one -- so a part is in the group when ``PART
    ALL`` or an added range holds it and no ``-PART`` range takes it out
    (:meth:`contains_part`). A ``BOX`` restricts a line to a box, which only the
    geometry can resolve: an added boxed range counts as in (the part is, in
    part), a removed boxed range does not take anything out.

    Attributes
    ----------
    group_name : str
        The group's display name (its first non-comment line).
    gid : int
        The group's id (the first token of the id line; a PRIMER id line may
        carry visual attributes after it, e.g. ``1 R255G000B000 50 ...``).
    part_ranges : list of (int, int)
        Inclusive ``(lo, hi)`` part-id ranges *added* to the group by its
        positive ``PART`` lines -- a range (``PART 100:199``), a list
        (``PART 100 200 300``, one point range each) or a bare id. Removal lines
        (``-PART``), ``PART ALL`` and non-part entities do not contribute here,
        nor do boxed lines (see ``box_part_ranges``).
    removed_ranges : list of (int, int)
        The part-id ranges its ``-PART`` lines (without a box) take out.
    all_parts : bool
        Whether a ``PART ALL`` line (without a box) adds every part.
    box_part_ranges : list of (int, int)
        Ranges added by ``PART ... BOX n`` lines; kept verbatim on write.
    body_lines : list of str or None
        The block body (everything after the ``*GROUP`` line) verbatim, used to
        re-emit the block unchanged. ``None`` for a group built programmatically
        via :meth:`~HBMToolbox.DynaParser.model.deck.Deck.add_group`, whose output
        is synthesised from ``group_name`` / ``gid`` / the ranges. Once the parsed
        name, id or part membership is changed, the block is written with those
        lines rewritten and every other line (comments, the id line's visual
        attributes, boxed and non-part entities) kept as read.
    """
    #: Part-id ranges as the ids they cover; ``body_lines`` is the block as written.
    compare_collections = {"part_ranges": "ranges", "removed_ranges": "ranges",
                           "box_part_ranges": "ranges", "body_lines": "position"}

    keyword = "*GROUP"
    identity_fields = ("gid",)

    def __init__(self, name: str, group_name: str = "", gid: int = 0,
                 part_ranges=None, body_lines: list[str] | None = None, *,
                 removed_ranges=None, all_parts: bool = False,
                 box_part_ranges=None) -> None:
        super().__init__(name)
        self.group_name = group_name
        self.gid = int(gid)
        self.part_ranges = [(int(lo), int(hi)) for lo, hi in (part_ranges or [])]
        self.removed_ranges = [(int(lo), int(hi)) for lo, hi in (removed_ranges or [])]
        self.all_parts = bool(all_parts)
        self.box_part_ranges = [(int(lo), int(hi)) for lo, hi in (box_part_ranges or [])]
        self.body_lines = None if body_lines is None else list(body_lines)
        self._as_read = self._state()

    def _state(self) -> tuple:
        return (self.group_name, self.gid, tuple(self.part_ranges),
                tuple(self.removed_ranges), self.all_parts)

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> GroupKeyword:
        group_name = ""
        gid = 0
        added: list[tuple[int, int]] = []
        removed: list[tuple[int, int]] = []
        boxed: list[tuple[int, int]] = []
        all_parts = False
        # Positional data lines (comments/blanks skipped): the first is the group
        # name, the second the id line; entity lines follow. The whole body is kept
        # verbatim on the instance, so parsing here only needs to feed the queryable
        # fields and must never raise on a form it does not model.
        seen_name = seen_id = False
        for line in body_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("$"):
                continue
            upper = stripped.upper()
            if seen_id and _is_part_line(upper):
                negative = upper.startswith("-")
                spec = stripped[len("-PART" if negative else "PART"):]
                if _has_box(spec):
                    if not negative:              # in the box: in, in part
                        boxed.extend(_part_ranges_from_spec(spec))
                elif _is_all(spec):
                    all_parts = all_parts or not negative
                else:
                    (removed if negative else added).extend(_part_ranges_from_spec(spec))
                continue
            if not seen_name:
                group_name = line.rstrip()
                seen_name = True
            elif not seen_id:
                # first token; tolerate a visual tail or a trailing "$" comment
                gid = int(formats.split_tokens(stripped)[0])
                seen_id = True
            # other entity lines (SHELL / NODE / ... ) are preserved verbatim only
        return cls(name, group_name, gid, added, body_lines=body_lines,
                   removed_ranges=removed, all_parts=all_parts, box_part_ranges=boxed)

    # -- membership ---------------------------------------------------------- #

    def contains_part(self, pid: int) -> bool:
        """Whether part ``pid`` is in the group (adds first, then removals)."""
        pid = int(pid)
        if _in(self.box_part_ranges, pid):
            return not _in(self.removed_ranges, pid)
        return ((self.all_parts or _in(self.part_ranges, pid))
                and not _in(self.removed_ranges, pid))

    def members(self, pids) -> list[int]:
        """The ids of ``pids`` in the group, in the order given."""
        return [pid for pid in pids if self.contains_part(pid)]

    def add_parts(self, pids) -> None:
        """Put parts ``pids`` in the group (out of its removals, too)."""
        pids = {int(p) for p in pids}
        self.removed_ranges = _without(self.removed_ranges, pids)
        self.part_ranges = _merged([*self.part_ranges,
                                    *((p, p) for p in pids if not self.contains_part(p))])

    def remove_parts(self, pids) -> None:
        """Take parts ``pids`` out of the group: off its ranges, and -- where
        ``PART ALL`` or a boxed line would still hold them -- onto a ``-PART``."""
        pids = {int(p) for p in pids}
        self.part_ranges = _without(self.part_ranges, pids)
        still = [p for p in pids if self.contains_part(p)]
        if still:
            self.removed_ranges = _merged([*self.removed_ranges, *((p, p) for p in still)])

    # -- writing ------------------------------------------------------------- #

    def _part_lines(self) -> list[str]:
        return ((["PART ALL"] if self.all_parts else [])
                + _entity_lines("PART", self.part_ranges)
                + _entity_lines("-PART", self.removed_ranges))

    def write(self) -> list[str]:
        if self.body_lines is None:
            return [self.name, self.group_name, str(self.gid), *self._part_lines()]
        if self._state() == self._as_read:
            return [self.name, *self.body_lines]   # verbatim: exact round-trip
        return [self.name, *self._edited_body()]

    def _edited_body(self) -> list[str]:
        """The read body with the name, the id and the plain part lines as they
        are now; everything else as it was read."""
        out: list[str] = []
        seen_name = seen_id = placed = False
        for line in self.body_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("$"):
                out.append(line)
                continue
            upper = stripped.upper()
            if seen_id and _is_part_line(upper):
                spec = stripped[len("-PART" if upper.startswith("-") else "PART"):]
                if _has_box(spec):
                    out.append(line)                 # a box only PRIMER resolves
                elif not placed:
                    out.extend(self._part_lines())   # where the part lines were
                    placed = True
                continue
            if not seen_name:
                out.append(self.group_name)
                seen_name = True
            elif not seen_id:
                tail = formats.split_tokens(stripped)[1:]
                rest = stripped.split(None, 1)[1] if tail else ""
                out.append(f"{self.gid} {rest}".rstrip())
                seen_id = True
            else:
                out.append(line)
        if not seen_name:
            out.append(self.group_name)
        if not seen_id:
            out.append(str(self.gid))
        if not placed:
            out.extend(self._part_lines())
        return out
