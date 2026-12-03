"""HBMToolbox.Tools.material_edit -- change a material value for some parts only.

A material is often shared: THUMS's left and right pia mater use one
``*MAT_ELASTIC``, so doubling "the right pia's" Young's modulus on that card
doubles the left one's too. :func:`set_material_value` makes the change the
request asked for -- to the parts named, and to no other:

* when every part using the material is among the parts named, the card itself
  changes;
* when others use it too, the named parts get a copy of the card under a new
  id (its ``*MAT_ADD_*`` cards copied with it, in the same include file) and
  the copy changes; the original stays as it was for the rest.

Typical use::

    from HBMToolbox.Tools import set_material_value

    edit = set_material_value(deck, [88000110], "e", factor=2.0)
    print(edit.text())
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field


@dataclass
class MaterialChange:
    """One material card changed: its id, the parts it now serves, the value."""

    mid: int
    parts: list[int]
    field: str
    old: float
    new: float
    copied_from: int | None = None     # the shared card this one was copied from
    left_with: list[int] = field(default_factory=list)   # parts still on the original


@dataclass
class MaterialEdit:
    """What :func:`set_material_value` changed."""

    changes: list[MaterialChange] = field(default_factory=list)

    def text(self) -> str:
        lines = []
        for c in self.changes:
            old = "blank" if math.isnan(c.old) else f"{c.old:g}"
            line = (f"*MAT {c.mid} {c.field}: {old} -> {c.new:g} "
                    f"for part(s) {', '.join(map(str, c.parts))}")
            if c.copied_from is not None:
                line += (f" -- a copy of material {c.copied_from}, which part(s) "
                         f"{', '.join(map(str, c.left_with))} keep unchanged")
            lines.append(line)
        return "\n".join(lines)


def _numeric_mid(deck, key) -> int | None:
    return deck._mid_as_int(key, deck.parameters)


def set_material_value(deck, parts, field: str, *, factor: float | None = None,
                       value: float | None = None) -> MaterialEdit:
    """Set (``value``) or scale (``factor``) the material field ``field`` for ``parts``.

    ``field`` is the card's field name in lower case, as LS-DYNA's manual names
    it (``ro``, ``e``, ``pr``, ...). Parts outside ``parts`` keep their values:
    a card shared with them is copied first (see the module docstring).

    Everything is checked before anything changes. Raises :class:`KeyError` for
    a part id with no ``*PART`` or no material, or a field the card does not
    have, and :class:`ValueError` for a field defined by a ``*PARAMETER``
    (changing that changes every user of the parameter) or one with no value to
    scale.
    """
    if (factor is None) == (value is None):
        raise ValueError("give either factor or value")
    field = field.lower()
    pids = [int(p) for p in parts]
    missing = [p for p in pids if deck.part(p) is None]
    if missing:
        raise KeyError(f"no *PART with id {', '.join(map(str, missing))}")

    # the requested parts by the material they use
    groups: dict[int, tuple] = {}
    for pid in pids:
        layers = getattr(deck.part(pid), "plies", None)
        if layers is not None:
            raise ValueError(
                f"part {pid} is a *PART_COMPOSITE: each of its {len(layers)} layers has "
                f"its own material (mid {', '.join(map(str, deck.part(pid).material_ids))})"
                " -- ask which layer's material is meant")
        mat = deck.material(deck.part(pid).mid)
        if mat is None:
            raise KeyError(f"part {pid} has no material (mid {deck.part(pid).mid})")
        groups.setdefault(id(mat), (mat, []))[1].append(pid)
    for mat, _ in groups.values():
        if field not in mat.values:
            fields = ", ".join(k for k in mat.values if k != "mid")
            raise KeyError(f"{mat.name} {mat.values.get('mid')} has no field {field!r}; "
                           f"it has {fields}")
        old = mat.values[field]
        if not isinstance(old, (int, float)) or isinstance(old, bool):
            if old is not None and not (isinstance(old, str) and not old.strip()):
                raise ValueError(f"{field} of material {mat.values.get('mid')} is {old!r}, "
                                 "set by a *PARAMETER -- change the parameter instead, "
                                 "for every part that uses it")
            if factor is not None:
                raise ValueError(f"{field} of material {mat.values.get('mid')} is blank "
                                 "(the default); give a value instead of a factor")

    users: dict[int, list[int]] = {id(mat): [] for mat, _ in groups.values()}
    for part in deck.parts:
        # a composite part's layers use materials too: a shared one is copied
        for mid in part.material_ids or (part.mid,):
            mat = deck.material(mid)
            if mat is not None and id(mat) in users:
                pid = deck.resolve_id(part.pid)                   # a &parameter too
                if pid is not None:
                    users[id(mat)].append(pid)

    # A copy's id: free, and inside the label range of the file it goes into
    # (the original's), as any new item's ($PR_MIN_LABEL ...).
    from ..DynaParser.model.labels import IdAllocators

    allocators = IdAllocators(deck)
    allocators.reserve("material", [m for m in (_numeric_mid(deck, k)
                                                for k in deck.graph.materials)
                                    if m is not None])
    extensions = deck.graph.material_extensions
    result = MaterialEdit()
    for key, (mat, asked) in groups.items():
        others = [p for p in users[key] if p not in asked]
        old_mid = _numeric_mid(deck, mat.values.get("mid"))
        target, copied_from = mat, None
        if others:
            target, copied_from = copy.deepcopy(mat), old_mid
            next_mid = allocators("material", mat.source_include
                                  if deck.includes is not None else None).next()
            target.mid = next_mid
            cards = [target]
            for ext in extensions.get(mat.values.get("mid"), ()):
                twin = copy.deepcopy(ext)
                twin.mid = next_mid
                cards.append(twin)
            for card in cards:
                deck.add(card)
                if deck.includes is not None and mat.source_include is not None:
                    deck.move(card, mat.source_include)
            for pid in asked:
                deck.part(pid).mid = next_mid
        old = target.values[field]
        old = float(old) if isinstance(old, (int, float)) else math.nan
        new = old * float(factor) if factor is not None else float(value)
        setattr(target, field, new)
        result.changes.append(MaterialChange(
            _numeric_mid(deck, target.values["mid"]), sorted(asked), field, old, new,
            copied_from, others))
    deck.invalidate_graph()
    return result
