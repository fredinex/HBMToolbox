"""Removing parts from a deck -- the part, and what belonged to it alone.

:meth:`Deck.remove_parts <HBMToolbox.DynaParser.model.deck.Deck.remove_parts>`
deletes, for each part id:

* its elements, from every element block (a block left empty goes too);
* its ``*PART`` card;
* its id from ``*SET_*_LIST`` part sets, and its elements' ids from element
  sets -- a list member that names something gone is a dangling reference;
* its section, material and hourglass card, when no remaining part uses them
  and nothing else refers to them;
* the nodes only its elements used, when nothing else refers to them (a
  boundary condition, a node set, a history output on one keeps it).

What it cannot decide is left and reported: a contact, a constraint or a rigid
body that names the part directly, and ``*SET_*_GENERATE`` ranges covering it.
Those need a person's answer -- drop the contact, or move it to another part --
not a silent edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..._arrays import in_sorted, sorted_unique
from . import ids as _ids


@dataclass
class PartRemoval:
    """What :meth:`Deck.remove_parts` removed, and what still names the parts."""

    parts: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)
    elements: int = 0
    nodes: int = 0
    cards: list[str] = field(default_factory=list)      # sections, materials, ... removed
    set_members: int = 0                                  # ids dropped from list sets
    remaining: list = field(default_factory=list)         # References still naming the parts
    skipped: list = field(default_factory=list)           # what could not be searched

    @property
    def complete(self) -> bool:
        """True when nothing names the removed parts any more and the search saw it all."""
        return not self.remaining and not self.skipped

    def summary(self) -> str:
        text = (f"removed part(s) {', '.join(map(str, self.parts)) or 'none'}: "
                f"{self.elements} element(s), {self.nodes} node(s), {len(self.cards)} "
                f"card(s), {self.set_members} set member(s)")
        if self.missing:
            text += f"; not in the deck: {', '.join(map(str, self.missing))}"
        if self.remaining:
            text += f"; STILL NAMED BY {len(self.remaining)} place(s): " + "; ".join(
                f"{r.owner} {r.where}" for r in self.remaining[:5])
        if self.skipped:
            text += f"; not searched: {len(self.skipped)}"
        return text


def remove_parts(deck, parts) -> PartRemoval:
    """Remove ``parts`` and what belonged to them alone (see the module docstring)."""
    from ..keywords.element import _ElementKeyword
    from ..keywords.node import NodeKeyword
    from ..keywords.set import _SetListBase
    from .reduce import _subset_element

    # One lookup per id, before anything is removed: every deck.remove drops the
    # part index, so asking deck.part again afterwards rebuilt it once per part.
    wanted = list(dict.fromkeys(int(p) for p in parts))
    by_pid = {p: deck.part(p) for p in wanted}
    report = PartRemoval(parts=[p for p in wanted if by_pid[p] is not None],
                         missing=[p for p in wanted if by_pid[p] is None])
    if not report.parts:
        return report
    pids = np.asarray(report.parts, dtype=np.int64)
    keywords = list(deck.keywords)

    # 1. the elements, and the nodes they use
    gone_elements: dict[str, set[int]] = {}
    used_by_gone: set[int] = set()
    for kw in keywords:
        if not (isinstance(kw, _ElementKeyword) and len(kw.table)
                and "pid" in kw.table.columns):
            continue
        hit = np.isin(np.asarray(kw.table.column("pid"), dtype=np.int64), pids)
        if not hit.any():
            continue
        gone_elements.setdefault(kw.kind, set()).update(kw.ids[hit].tolist())
        conn = kw.connectivity[hit]
        used_by_gone.update(int(n) for n in sorted_unique(conn) if n)
        report.elements += int(hit.sum())
        if hit.all():
            deck.remove(kw)
        else:
            kept = _subset_element(kw, ~hit)
            for attr, value in vars(kept).items():
                setattr(kw, attr, value)

    # 2. the part cards, and their own section / material / hourglass
    cards = {}
    for pid in report.parts:
        part = by_pid[pid]
        for kind, ids_ in _part_cards(part).items():
            cards.setdefault(kind, set()).update(ids_)
        deck.remove(part)
    # kind -> the card ids the remaining parts still use
    kept_by_parts: dict[str, set[int]] = {}
    for part in deck.parts:
        for kind, ids_ in _part_cards(part, thermal=True).items():
            kept_by_parts.setdefault(kind, set()).update(ids_)
    for kind in (_ids.SECTION, _ids.MATERIAL, _ids.HOURGLASS):
        cards[kind] = cards.get(kind, set()) - kept_by_parts.get(kind, set())

    # 3. list-set members that name what is gone
    for kind, ids_gone, family in [(_ids.PART, set(report.parts), None)] + [
            (_ids.ELEMENT, eids, fam) for fam, eids in gone_elements.items()]:
        found = _ids.find_references(deck.keywords, kind, ids_gone)
        report.skipped += found.skipped
        gone_arr = sorted_unique(np.fromiter(ids_gone, dtype=np.int64))   # once, not per set
        for ref in found.references:
            kw = ref.keyword
            if not isinstance(kw, _SetListBase):
                continue
            if family is not None and family.upper() not in kw.name.upper():
                continue
            keep = ~in_sorted(kw.ids, gone_arr)
            report.set_members += int((~keep).sum())
            kw.ids = kw.ids[keep]

    # 4. section / material / hourglass cards nothing refers to any more
    for kind, card_ids in cards.items():
        if not card_ids:
            continue
        found = _ids.find_references(deck.keywords, kind, card_ids)
        report.skipped += found.skipped
        referenced = {i for ref in found.references for i in ref.ids}
        for cid in sorted(card_ids - referenced):
            for kw in _defining(deck, kind, cid):
                report.cards.append(f"{kw.name} {cid}")
                deck.remove(kw)

    # 5. nodes no remaining element uses and nothing else refers to
    in_use: set[int] = set()
    for kw in deck.keywords:
        if isinstance(kw, _ElementKeyword) and len(kw.table):
            conn = kw.connectivity
            in_use.update(sorted_unique(conn[conn != 0]).tolist())
    orphans = used_by_gone - in_use
    if orphans:
        found = _ids.find_references(deck.keywords, _ids.NODE, orphans)
        report.skipped += found.skipped
        orphans -= {i for ref in found.references for i in ref.ids}
    if orphans:
        drop = np.fromiter(orphans, dtype=np.int64)
        for kw in list(deck.keywords):
            if isinstance(kw, NodeKeyword) and len(kw.table):
                hit = np.isin(np.asarray(kw.table.column("nid"), dtype=np.int64), drop)
                if hit.any():
                    report.nodes += int(hit.sum())
                    if hit.all():
                        deck.remove(kw)
                    else:
                        kw.table = _subset_rows(kw.table, ~hit)

    # 6. what still names the parts
    found = _ids.find_references(deck.keywords, _ids.PART, report.parts)
    report.remaining = found.references
    report.skipped += found.skipped
    deck.invalidate_graph()
    return report


def _defining(deck, kind: str, cid: int) -> list:
    """The keywords that define ``cid`` as a ``kind`` id."""
    found = _ids.find_references(deck.keywords, kind, [cid], roles=(_ids.DEFINES,))
    return [ref.keyword for ref in found.references]


def _subset_rows(table, mask):
    from .reduce import _subset_table

    return _subset_table(table, mask)


def _part_cards(part, *, thermal: bool = False) -> dict:
    """``{kind: ids}`` of the section, materials and hourglass card ``part`` names --
    a composite part's layers' materials, and with ``thermal`` the thermal ones too."""
    out = {}
    for kind, attr in ((_ids.SECTION, "secid"), (_ids.HOURGLASS, "hgid")):
        value = part.values.get(attr)
        if isinstance(value, int) and value:
            out[kind] = {value}
    mids = set(part.material_ids) | (set(part.thermal_material_ids) if thermal else set())
    if mids:
        out[_ids.MATERIAL] = mids
    return out
