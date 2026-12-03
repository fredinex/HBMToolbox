"""HBMToolbox.Tools.references -- what in a deck depends on some of its parts.

Before a part is deleted, renumbered, replaced or moved, the question is what
else points at it. :func:`part_references` answers it from the library's
id-reference declarations (:func:`~HBMToolbox.DynaParser.model.ids.find_references`)
rather than a list of field names, so a keyword family added to the parser is
covered as soon as its ids are declared -- and a keyword whose ids are not
declared is named as a gap instead of passed over.

Four groups, because they mean different things to the one about to change the
parts:

* **mesh** -- the parts' own elements, counted per block;
* **sets** -- part, node, element and segment sets holding the parts, their
  nodes or their elements;
* **direct** -- everything else that names a part id or one of the parts'
  nodes or elements: contacts on the part, rigid-body merges, dampings,
  assemblies, boundary conditions and history output on its nodes, ...;
* **via sets** -- what uses those sets, one level up: the contact defined on a
  part set, the boundary condition on a node set.

A node the parts share with a neighbour is one of *their* nodes too, so a set
or boundary condition on it is listed; the neighbour's elements are not.
Keywords the reader kept verbatim (``deck.unsupported_names``) cannot be
searched and make the result incomplete.

Typical use::

    from HBMToolbox.Tools import part_references

    refs = part_references(deck, [81000101])
    print(refs.text())
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from ..DynaParser.keywords.element import _ElementKeyword
from ..DynaParser.model import ids as _ids
from .report import CheckReport


@dataclass
class PartReferences(CheckReport):
    """What :func:`part_references` found (see the module docstring).

    ``ok`` is always True -- a reference is not a finding; ``complete`` is False
    when a keyword with undeclared ids, or a ``&parameter`` in an id field,
    may hide one more.
    """

    parts: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)
    mesh: Counter = field(default_factory=Counter)
    sets: list = field(default_factory=list)
    direct: list = field(default_factory=list)
    via_sets: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return True

    def summary(self) -> str:
        head = (f"parts {', '.join(map(str, self.parts))}: "
                f"{sum(self.mesh.values())} element(s), {len(self.sets)} set(s), "
                f"{len(self.direct)} direct reference(s), {len(self.via_sets)} via sets")
        if self.missing:
            head += f"; not in the deck: {', '.join(map(str, self.missing))}"
        return head + ("" if self.complete else f" -- {self.coverage()}")

    def text(self, top: int = 20) -> str:
        """The summary, then each group, at most ``top`` lines per group."""
        lines = [self.summary()]
        if self.mesh:
            lines.append("mesh: " + ", ".join(f"{name} {n}" for name, n in self.mesh.items()))
        for title, refs in (("sets", self.sets), ("direct", self.direct),
                            ("via sets", self.via_sets)):
            if not refs:
                continue
            lines.append(f"{title}:")
            lines += [f"  {r}" for r in refs[:top]]
            if len(refs) > top:
                lines.append(f"  ... {len(refs) - top} more")
        for skip in self.skipped[:top]:
            lines.append(f"  not checked -- {skip}")
        return "\n".join(lines)


def part_references(deck, parts) -> PartReferences:
    """Everything in ``deck`` that depends on ``parts`` (ids), grouped.

    See the module docstring for the four groups. Parts not in the deck are
    listed in ``missing`` and otherwise ignored.
    """
    keywords = deck.keywords
    wanted = [int(p) for p in parts]
    report = PartReferences(parts=[p for p in wanted if deck.part(p) is not None],
                            missing=[p for p in wanted if deck.part(p) is None])
    if not report.parts:
        return report
    pids = np.asarray(report.parts, dtype=np.int64)

    nodes: set[int] = set()
    elements: dict[str, set[int]] = {}           # element family -> ids of the parts
    for kw in keywords:
        if not (isinstance(kw, _ElementKeyword) and len(kw.table)):
            continue
        mask = np.isin(np.asarray(kw.table.column("pid"), dtype=np.int64), pids)
        if mask.any():
            report.mesh[kw.name] += int(mask.sum())
            elements.setdefault(kw.kind, set()).update(kw.ids[mask].tolist())
            conn = kw.connectivity[mask]
            nodes.update(int(n) for n in sorted_unique(conn) if n)

    searches = [_ids.find_references(keywords, _ids.PART, report.parts)]
    if nodes:
        searches.append(_ids.find_references(keywords, _ids.NODE, nodes))
    for family, eids in elements.items():
        found = _ids.find_references(keywords, _ids.ELEMENT, eids)
        # Element ids are unique per type only: keep what names this family.
        found.references = [r for r in found.references
                            if family.upper() in r.keyword.name.upper()]
        searches.append(found)

    seen: set[tuple[int, str]] = set()
    set_ids: dict[str, set[int]] = {}
    for found in searches:
        for skip in found.skipped:
            report.skip(skip.what, skip.why)
        for ref in found.references:
            kw = ref.keyword
            if isinstance(kw, _ElementKeyword):
                continue                         # the mesh, counted above
            key = (id(kw), ref.where)
            if key in seen:
                continue
            seen.add(key)
            defined = _defined_set(kw)
            if defined is not None:
                report.sets.append(ref)
                set_ids.setdefault(defined[0], set()).add(defined[1])
            else:
                report.direct.append(ref)

    for kind, sids in set_ids.items():
        found = _ids.find_references(keywords, kind, sids)
        for skip in found.skipped:
            report.skip(skip.what, skip.why)
        report.via_sets += [r for r in found.references if (id(r.keyword), r.where) not in seen]
    # Blocks the reader kept verbatim are not in ``deck.keywords`` at all; any of
    # them may name the parts, and nothing above would say so.
    for name in deck.unsupported_names:
        report.skip(name, "not parsed (kept verbatim): its ids are not searched")
    _dedupe_skips(report)
    return report


def _defined_set(kw) -> tuple[str, int] | None:
    """``(set kind, id)`` when ``kw`` defines a set, else ``None``."""
    for ref in _ids.refs_for(kw) or ():
        if ref.role == _ids.DEFINES and ref.kind in _ids.SET_KINDS and ref.scalar:
            value = ref.read_one(kw)
            if value is not None:
                return ref.kind, int(value)
    return None


def _dedupe_skips(report: PartReferences) -> None:
    """The same gap found by several searches is one gap."""
    unique = {}
    for skip in report.skipped:
        unique.setdefault((skip.what, skip.why), skip)
    report.skipped = list(unique.values())
