"""HBMToolbox.Tools.thickness -- resolve shell thickness across a deck.

The shell thickness that drives (contact) behaviour can come from three places, in
increasing precedence:

1. ``*SECTION_SHELL`` -- the nodal thicknesses ``T1..T4`` of the element's section
   (scaled by ``THKSCL`` of the ``_MISC`` option); the usual uniform-thickness case.
2. ``*ELEMENT_SHELL_THICKNESS`` -- per-element nodal thicknesses ``THIC1..THIC4``,
   overriding the section for that element.
3. ``*NODE_THICKNESS`` -- a per-node thickness override (incl. ``_GENERATE`` ranges
   and ``_SET`` node sets), overriding whatever the element/section gave at that node.

:func:`scale_shell_thickness` changes it: it scales chosen parts' shell
thickness in a whole deck, leaving every other part's cards as they were (see
there).

:class:`ShellThickness` resolves all of this to a per-node thickness (a node shared
by several shells gets the mean of its incident elements' nodal thicknesses, before
any ``*NODE_THICKNESS`` override). This is the geometric thickness; a contact may
further override or scale it (handled by the penetration checker).

A node the deck says nothing about -- one no shell references, or one whose part has
no usable ``*SECTION_SHELL`` thickness -- has no resolved thickness at all, which is
not the same answer as a thickness of zero (an explicit ``*NODE_THICKNESS`` of 0 is
a stated zero). The two are indistinguishable in the number, so the number is not
where the difference is kept: :meth:`ShellThickness.of_nodes_resolved` hands back a
mask beside the thicknesses saying which nodes were actually resolved. A caller that
*divides* on the thickness -- the penetration check does, on the contact half-gap --
has to ask, or it reads "nothing known" as "zero thick" and quietly stops finding
penetrations on that side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from ..DynaParser import Deck
from ..DynaParser.core.field import ParameterRef
from ..DynaParser.core.table import TableBody
from ..DynaParser.keywords.element import ElementShellKeyword
from ..DynaParser.keywords.node import NodeThicknessKeyword
from ..DynaParser.keywords.part import PartCompositeKeyword
from ._parameters import ParameterReader, int_column


def node_thickness_overrides(
    deck: Deck, reader: ParameterReader | None = None,
) -> tuple[dict[int, float], list[str]]:
    """The deck's ``*NODE_THICKNESS`` overrides as ``(node id -> thickness, notes)``.

    A plain row sets THK at node ID1, a ``_SET`` row at every node of set
    ID1. A ``_GENERATE`` row ignores THK: the nodes ID1 + INC, ID1 + 2 INC,
    ... short of ID2 get a linear distribution between the thicknesses ID1
    and ID2 have from rows of their own -- for ``_SET_GENERATE``, member by
    member of the two sets. Plain rows go first, so a generate row finds
    its ends wherever it stands in the deck; one whose ends have no
    thickness is left out and said so in the notes. A deck without the
    keyword returns ``({}, [])`` at once.

    A row whose THK or ids are a ``&parameter`` that cannot be resolved is left
    out. With a ``reader`` the unresolved names stay in it, for its caller to
    report; without, they are added to the notes.
    """
    own = reader is None
    reader = reader or ParameterReader(deck)
    overrides: dict[int, float] = {}
    notes: list[str] = []
    rows_kw = [kw for kw in deck.keywords
               if isinstance(kw, NodeThicknessKeyword) and len(kw.table)]
    if not rows_kw:
        return overrides, notes
    node_sets = deck.graph.node_sets

    def members(set_id: int) -> list[int]:
        nset = node_sets.get(int(set_id))
        return [] if nset is None else [int(n) for n in nset.ids.tolist()]

    generated = []
    for kw in rows_kw:
        name = kw.name.upper()
        is_set = "_SET" in name
        columns = [reader.column(kw.table, c, ints=c != "thk")
                   for c in ("id1", "thk", "id2", "inc")]
        for id1, thk, id2, inc in zip(*columns, strict=True):
            if "_GENERATE" in name:
                generated.append((is_set, int(id1), int(id2), int(inc) or 1))
                continue
            if thk != thk or int(id1) == 0:            # unresolved parameter
                continue
            for nid in members(int(id1)) if is_set else [int(id1)]:
                overrides[nid] = float(thk)
    for is_set, id1, id2, step in generated:
        ends = (list(zip(members(id1), members(id2), strict=False))
                if is_set else [(id1, id2)])
        if is_set and len(members(id1)) != len(members(id2)):
            notes.append(f"*NODE_THICKNESS_SET_GENERATE {id1} -> {id2}: the sets "
                         "differ in size; paired as far as they go")
        for first, last in ends:
            t0, t1 = overrides.get(first), overrides.get(last)
            if t0 is None or t1 is None or last <= first:
                notes.append(f"*NODE_THICKNESS_GENERATE {first} -> {last}: "
                             + ("an end has no thickness of its own"
                                if last > first else "the end is not after the start")
                             + "; not applied")
                continue
            for nid in range(first + step, last, step):
                overrides[nid] = t0 + (t1 - t0) * (nid - first) / (last - first)
    if own:
        notes.extend(reader.notes())
    return overrides, notes


#: Where a shell's thickness comes from (:meth:`ShellThickness.element_sources`),
#: by code: none at all, its ``*SECTION_SHELL``, its ``*ELEMENT_SHELL_THICKNESS``
#: row, its plies (``*ELEMENT_SHELL_COMPOSITE`` / ``*PART_COMPOSITE``), or a
#: ``*NODE_THICKNESS`` at one of its nodes (which wins over the rest there).
SOURCES = ("none", "section", "element", "plies", "node")


class ShellThickness:
    """Per-node shell thickness resolved over a whole :class:`Deck`.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to resolve thicknesses for.

    Attributes
    ----------
    node_thickness : dict[int, float]
        Resolved thickness at each shell node.
    """

    def __init__(self, deck: Deck) -> None:
        self.deck = deck
        self.graph = deck.graph
        self._reader = ParameterReader(deck)
        self._section_thk = self._section_thicknesses()
        #: Per shell keyword: (element ids, (M, 4) node ids, (M, 4) nodal thickness).
        self._elements: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        #: Per shell keyword, beside :attr:`_elements`: each element's
        #: :data:`SOURCES` code before any ``*NODE_THICKNESS``.
        self._sources: list[np.ndarray] = []
        self._overrides: dict[int, float] = {}
        #: What the deck asked for and could not be applied, in words.
        self.notes: list[str] = []
        self.node_thickness = self._resolve()

    def of_elements(self) -> tuple[np.ndarray, np.ndarray]:
        """``(element ids, thickness)`` of every shell: the mean of its own nodal thicknesses.

        The element's own -- its section's, its ``*ELEMENT_SHELL_THICKNESS``
        row's, its plies' sum -- and not the node means :attr:`node_thickness`
        holds, which blur a step between two parts into the elements on either
        side of it. A ``*NODE_THICKNESS`` override replaces the element's value
        at that node. NaN for a shell the deck gives no thickness at all.
        """
        if not self._elements:
            return np.empty(0, np.int64), np.empty(0)
        if self._overrides:
            ids = np.fromiter(self._overrides, np.int64, len(self._overrides))
            order = np.argsort(ids)
            ids = ids[order]
            vals = np.fromiter(self._overrides.values(), float, len(self._overrides))[order]
        eids, out = [], []
        for eid, conn, thic in self._elements:
            thic = thic.astype(float, copy=True)
            if self._overrides:
                pos = np.clip(np.searchsorted(ids, conn), 0, ids.size - 1)
                hit = ids[pos] == conn
                thic[hit] = vals[pos[hit]]
            used = (conn != 0) & (thic > 0.0)
            count = used.sum(axis=1)
            total = np.where(used, thic, 0.0).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append(np.where(count > 0, total / np.maximum(count, 1), np.nan))
            eids.append(np.asarray(eid, np.int64))
        return np.concatenate(eids), np.concatenate(out)

    def element_sources(self) -> tuple[np.ndarray, np.ndarray]:
        """``(element ids, codes)``: where each shell's thickness comes from, as
        indices into :data:`SOURCES` -- in the order of :meth:`of_elements`.

        ``"node"`` when a ``*NODE_THICKNESS`` sets one of its nodes; otherwise
        its ``*ELEMENT_SHELL_THICKNESS`` row (``"element"``, a row with a
        thickness above zero -- an all-zero row falls back to the section),
        its plies (``"plies"``, a composite element or a ``*PART_COMPOSITE``),
        its section (``"section"``), or ``"none"`` with no thickness at all.
        """
        if not self._elements:
            return np.empty(0, np.int64), np.empty(0, np.int8)
        ids = (np.sort(np.fromiter(self._overrides, np.int64, len(self._overrides)))
               if self._overrides else None)
        node = SOURCES.index("node")
        eids, out = [], []
        for (eid, conn, _thic), codes in zip(self._elements, self._sources, strict=True):
            codes = codes.copy()
            if ids is not None:
                pos = np.clip(np.searchsorted(ids, conn), 0, ids.size - 1)
                hit = (ids[pos] == conn) & (conn != 0)
                codes[hit.any(axis=1)] = node
            eids.append(np.asarray(eid, np.int64))
            out.append(codes)
        return np.concatenate(eids), np.concatenate(out)

    def of_node(self, nid: int, default: float = 0.0) -> float:
        """Resolved thickness at node ``nid`` (``default`` if it is not a shell node)."""
        return self.node_thickness.get(int(nid), default)

    def of_nodes(self, nids) -> np.ndarray:
        """Resolved thickness for an iterable of node ids (0.0 where unknown).

        0.0 is not a distinguishable answer here -- it is what an unresolved node
        gets *and* what an explicit zero override states. Use
        :meth:`of_nodes_resolved` when the difference matters.
        """
        return self.of_nodes_resolved(nids)[0]

    def of_nodes_resolved(self, nids) -> tuple[np.ndarray, np.ndarray]:
        """``(thickness, resolved)`` for an iterable of node ids.

        ``resolved`` is False wherever the deck gave the node no thickness at all
        (see the module docstring); its thickness is then 0.0, the same number a
        stated zero has, which is why the mask is returned rather than a sentinel
        in the array -- ``nan`` would silently propagate through the contact
        arithmetic and out of every comparison, turning a missed penetration into
        an unmissed one nobody can see.

        Both are built from a single walk of ``nids``: a contact side is hundreds
        of thousands of nodes, and the dict lookup is the cost.
        """
        values = [self.node_thickness.get(int(n)) for n in nids]
        thickness = np.fromiter((0.0 if v is None else v for v in values),
                                float, len(values))
        resolved = np.fromiter((v is not None for v in values), bool, len(values))
        return thickness, resolved

    # -- resolution -----------------------------------------------------------
    def _section_thicknesses(self) -> dict[int, float]:
        """Map each ``*SECTION_SHELL`` id to its (mean, THKSCL-scaled) nodal thickness.

        Also fills :attr:`_section_scale` (secid -> THKSCL), which applies to an
        ``*ELEMENT_SHELL_THICKNESS`` row as well: "Shell thicknesses for all
        elements of this section including those with thickness specified using
        *ELEMENT_SHELL_THICKNESS are scaled by THKSCL" (``*SECTION_SHELL``,
        Card 4d).
        """
        out: dict[int, float] = {}
        self._section_scale: dict[int, float] = {}
        number = self._reader.number
        for secid, sec in self.graph.sections.items():
            if type(sec).__name__ != "SectionShellKeyword":
                continue
            if not isinstance(secid, int):           # an undefined &parameter
                continue
            raw = [sec["thkscl"] if "thkscl" in getattr(sec, "values", {}) else None,
                   *(sec[f"t{i}"] for i in range(1, 5))]
            vals = [number(v) for v in raw]
            if any(isinstance(r, ParameterRef) and v is None
                   for r, v in zip(raw, vals, strict=True)):
                continue                      # an unresolved &parameter: no thickness
            scale = vals[0]
            self._section_scale[secid] = float(scale) if scale else 1.0
            ts = [float(t) for t in vals[1:] if t is not None]
            if not ts or max(ts) <= 0.0:
                continue
            thk = float(np.mean([t for t in ts if t > 0.0]))
            out[secid] = thk * self._section_scale[secid]
        return out

    def _resolve(self) -> dict[int, float]:
        """Mean nodal thickness at every shell node, before ``*NODE_THICKNESS``.

        Each shell contributes its four nodal thicknesses to the nodes it names;
        a node shared by several shells ends up with their mean. Accumulated with
        ``bincount`` over the concatenated ``(node, thickness)`` pairs rather than
        a dict per node -- an HBM's shells make that inner loop a million
        ``dict.get`` calls, which is most of the resolve.
        """
        nids: list[np.ndarray] = []
        thks: list[np.ndarray] = []
        for kw in self.deck.keywords:
            if not (isinstance(kw, ElementShellKeyword) and len(kw.table)):
                continue
            conn = self._connectivity(kw)                # (M, 4) node ids
            pid = self._reader.column(kw.table, "pid", ints=True)
            code = np.full(len(kw.table), SOURCES.index("section"), np.int8)
            if kw.is_composite and kw.plies is not None:
                # "The thickness of each shell is the summation of the
                # integration point thicknesses" -- the section's is overruled,
                # its THKSCL is not.
                thic = np.repeat((kw.ply_sum() * self._element_section_thk(pid, scale=True))
                                 [:, None], 4, axis=1)
                code[:] = SOURCES.index("plies")
            elif kw.is_thickness and kw.thickness is not None:
                thic = np.column_stack([self._reader.column(kw.thickness, f"thic{i}")
                                        for i in range(1, 5)])
                code[(thic > 0.0).any(axis=1)] = SOURCES.index("element")
                # A zero element-thickness slot falls back to the section
                # thickness (*ELEMENT_SHELL, remark 1); a given one is THKSCL-scaled.
                sec_thk = self._element_section_thk(pid)
                scale = self._element_section_thk(pid, scale=True)
                unknown = np.isnan(thic)             # an unresolved &parameter: no thickness
                thic = np.where(thic > 0.0, thic * scale[:, None], sec_thk[:, None])
                thic[unknown] = 0.0
            else:
                thic = np.repeat(self._element_section_thk(pid)[:, None], 4, axis=1)
            # A triangle repeats N3 as N4; its fourth thickness is not one, and
            # counting it would put the section's value on N3 a second time.
            conn = np.array(conn, np.int64)
            conn[conn[:, 2] == conn[:, 3], 3] = 0
            eid = self._reader.column(kw.table, "eid", ints=True)
            composite = self._composite_parts(pid)
            code[composite & (code == SOURCES.index("section"))] = SOURCES.index("plies")
            code[~(np.asarray(thic, float) > 0.0).any(axis=1)] = SOURCES.index("none")
            self._elements.append((eid, conn, np.asarray(thic, float)))
            self._sources.append(code)
            # An unused connectivity slot (a triangle's fourth node) is 0, and a
            # part with no usable section gives 0.0 -- neither contributes.
            flat_nid, flat_thk = conn.reshape(-1), thic.reshape(-1)
            keep = (flat_nid != 0) & (flat_thk > 0.0)
            nids.append(flat_nid[keep])
            thks.append(flat_thk[keep])

        node_thk: dict[int, float] = {}
        if nids:
            all_nid = np.concatenate(nids)
            all_thk = np.concatenate(thks)
            uniq, inverse = np.unique(all_nid, return_inverse=True)
            total = np.bincount(inverse, weights=all_thk, minlength=len(uniq))
            count = np.bincount(inverse, minlength=len(uniq))
            node_thk = dict(zip(uniq.tolist(), (total / count).tolist(), strict=True))
        self._apply_node_thickness(node_thk)
        return node_thk

    def _connectivity(self, kw) -> np.ndarray:
        """The first four node ids of a shell block, parameters resolved."""
        return np.column_stack([self._reader.column(kw.table, n, ints=True)
                                for n in kw.NODE_FIELDS[:4]])

    def _composite_parts(self, pid_column: np.ndarray) -> np.ndarray:
        """Whether each element's part is a ``*PART_COMPOSITE`` (its plies give
        the thickness, not a section)."""
        pid_column = np.asarray(pid_column)
        uniq = sorted_unique(pid_column)
        if not len(uniq):
            return np.zeros(len(pid_column), bool)
        flags = np.array([isinstance(self.graph.parts.get(int(p)), PartCompositeKeyword)
                          for p in uniq.tolist()], bool)
        return flags[np.searchsorted(uniq, pid_column)]

    def _element_section_thk(self, pid_column: np.ndarray, *, scale: bool = False) -> np.ndarray:
        """The section thickness for each element (by its part's section), 0 if none --
        or, with ``scale``, its section's THKSCL (1 if none).

        Resolved once per *distinct* part rather than once per element: a deck has
        thousands of times more shells than parts, and the part lookup plus the
        ``secid`` field access is what made this the bulk of the resolve.
        """
        uniq, inverse = np.unique(pid_column, return_inverse=True)
        source, default = (self._section_scale, 1.0) if scale else (self._section_thk, 0.0)
        by_part = np.full(len(uniq), default)
        for i, pid in enumerate(uniq.tolist()):
            part = self.graph.parts.get(int(pid))
            if part is None:
                continue
            if isinstance(part, PartCompositeKeyword):
                # no section: the layers' summed thickness, and nothing to scale it
                by_part[i] = 1.0 if scale else (part.thickness or default)
                continue
            secid = self.graph._id_key(part["secid"])
            by_part[i] = (source.get(int(secid), default)
                          if isinstance(secid, (int, np.integer)) else default)
        return by_part[inverse]

    def _apply_node_thickness(self, node_thk: dict[int, float]) -> None:
        """Apply the deck's ``*NODE_THICKNESS`` overrides (see
        :func:`node_thickness_overrides`); unusable generate rows go to :attr:`notes`."""
        overrides, notes = node_thickness_overrides(self.deck, self._reader)
        self._overrides.update(overrides)
        node_thk.update(overrides)
        self.notes.extend(notes)
        self.notes.extend(self._reader.notes())


# ******************************************************************************
# Scaling

@dataclass
class ThicknessScaling:
    """What :func:`scale_shell_thickness` did, part by part.

    Attributes
    ----------
    factors : dict[int, float]
        The factors asked for, by part id.
    scaled : list of int
        Parts whose shells already carried nodal (or ply) thicknesses, now scaled.
    converted : list of int
        Parts whose shells took their thickness from ``*SECTION_SHELL``; they now
        carry it per element (``*ELEMENT_SHELL_THICKNESS``), scaled.
    failed : dict[int, str]
        Parts that were not scaled, and why.
    split : int
        Element blocks split so that only the asked-for parts' rows changed form.
    notes : list of str
        What the caller should know besides (``*NODE_THICKNESS`` overrides).
    """

    factors: dict[int, float]
    scaled: list[int] = field(default_factory=list)
    converted: list[int] = field(default_factory=list)
    failed: dict[int, str] = field(default_factory=dict)
    split: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every part asked for was scaled."""
        return not self.failed

    def summary(self) -> str:
        """One line per outcome."""
        lines = []
        if self.scaled:
            lines.append(f"scaled {len(self.scaled)} part(s): "
                         + ", ".join(f"{p} x{self.factors[p]:g}" for p in self.scaled))
        if self.converted:
            lines.append(f"converted {len(self.converted)} part(s) to per-element thickness "
                         "and scaled: "
                         + ", ".join(f"{p} x{self.factors[p]:g}" for p in self.converted))
        for pid, why in self.failed.items():
            lines.append(f"part {pid} NOT scaled: {why}")
        lines += self.notes
        return "\n".join(lines) if lines else "nothing asked for"


_UNRESOLVED = "a thickness is a &parameter that does not resolve"


def section_thickness(deck: Deck, pid: int) -> tuple[float, float, float, float] | None:
    """The ``*SECTION_SHELL`` nodal thicknesses ``(t1, t2, t3, t4)`` of part ``pid``.

    ``None`` when the part, its shell section or a positive ``T1`` is missing.
    A blank or zero ``T2..T4`` is ``T1`` (LS-DYNA's default). A
    ``*PART_COMPOSITE`` has no section; its laminate's thickness stands for it.
    """
    part = deck.part(pid)
    if part is None:
        return None
    if isinstance(part, PartCompositeKeyword):
        return (part.thickness,) * 4 if part.thickness > 0.0 else None
    section = deck.shell_section(part.values.get("secid"))
    if section is None:
        return None
    def t(i: int) -> float:
        value = deck.graph.value(section.values.get(f"t{i}"))
        return float(value) if isinstance(value, (int, float)) and value else 0.0

    t1 = t(1)
    if t1 <= 0.0:
        return None
    return tuple(t(i) or t1 for i in range(1, 5))


def scale_shell_thickness(deck: Deck, factors: dict) -> ThicknessScaling:
    """Scale the shell thickness of the parts in ``factors`` (``{pid: factor}``), in place.

    The part is the unit, not its section: a section is often shared with parts
    nobody asked about, so it is left alone. Instead:

    * shells that carry nodal thicknesses (``*ELEMENT_SHELL_THICKNESS``) have
      ``THIC1..4`` (and ``THIC5..8`` of eight-node shells) multiplied; a zero
      ``THICi`` means the section's and is scaled as that;
    * ``_COMPOSITE`` shells have every ply's thickness multiplied;
    * a ``*PART_COMPOSITE`` part's plain shells have no section: the part's
      own layers are multiplied (it is not shared);
    * plain shells, whose thickness is their section's, get it per element --
      ``T1..T4`` times the factor -- and the ``_THICKNESS`` option. When their
      block also holds other parts' shells, the asked-for rows are split into a
      block of their own (in the same include file), so the other parts' rows
      keep their form.

    Every other part's shells come out as they went in. ``*NODE_THICKNESS``
    overrides win over element thickness in LS-DYNA and are not touched; the
    result's ``notes`` say when the deck has any.

    Returns
    -------
    ThicknessScaling
        Read ``ok`` (every part scaled) and ``failed`` (why not).
    """
    from ..DynaParser.model.reduce import _subset_element

    factors = {int(p): float(f) for p, f in factors.items()}
    result = ThicknessScaling(dict(factors))
    if not factors:
        return result
    wanted = np.fromiter(factors, dtype=np.int64, count=len(factors))
    sections: dict[int, tuple | None] = {}
    seen: set[int] = set()
    scaled: set[int] = set()
    converted: set[int] = set()

    reader = ParameterReader(deck)

    def scaled_column(table, name, factor, mask):
        """The column times ``factor``; in a column holding ``&parameter`` entries,
        only the ``mask`` rows change -- the others keep their reference."""
        column = table.column(name)
        if column.dtype != object:
            return np.asarray(column, dtype=float) * factor
        out = column.copy()
        out[mask] = (reader.column(table, name) * factor)[mask]
        return out

    def section(pid: int):
        if pid not in sections:
            sections[pid] = section_thickness(deck, pid)
        return sections[pid]

    def fail(pids, why: str) -> None:
        for pid in pids:
            result.failed.setdefault(int(pid), why)

    # A composite part's laminate thickness stands in for a section: read before
    # its layers are scaled, or a zero THICi below would be scaled twice.
    for pid in factors:
        if isinstance(deck.part(pid), PartCompositeKeyword):
            section(pid)

    for kw in list(deck.keywords):
        if not (isinstance(kw, ElementShellKeyword) and len(kw.table)):
            continue
        pid_col = int_column(deck, kw.table, "pid")
        sel = np.isin(pid_col, wanted)
        if not sel.any():
            continue
        pids = sorted({int(p) for p in pid_col[sel]})
        seen.update(pids)
        factor = np.ones(len(pid_col))
        factor[sel] = [factors[int(p)] for p in pid_col[sel]]

        if kw.is_composite:
            if kw.plies is not None:
                ply_sel = sel[kw.ply_rows]
                unknown = np.isnan(reader.column(kw.plies, "thick")) & ply_sel
                if unknown.any():
                    bad = {int(p) for p in pid_col[np.unique(kw.ply_rows[unknown])]}
                    fail(sorted(bad), _UNRESOLVED)
                    ply_sel &= ~np.isin(pid_col[kw.ply_rows], sorted(bad))
                kw.plies.columns["thick"] = scaled_column(
                    kw.plies, "thick", factor[kw.ply_rows], ply_sel)
                scaled.update(set(pids) - set(result.failed))
            else:
                fail(pids, "composite shells without plies")
            continue

        if kw.thickness is not None:
            thic = np.column_stack([reader.column(kw.thickness, f"thic{j}")
                                    for j in range(1, 5)])
            unknown = sel & np.isnan(thic).any(axis=1)
            if unknown.any():
                bad = sorted({int(p) for p in pid_col[unknown]})
                fail(bad, _UNRESOLVED)
                keep = np.isin(pid_col, bad)
                sel &= ~keep
                factor[keep] = 1.0
                thic[keep] = 1.0                 # nothing of it is written (not in sel)
            zero = sel & (thic <= 0.0).any(axis=1)
            missing = sorted({int(p) for p in pid_col[zero]} - {p for p in pids if section(p)})
            if missing:
                fail(missing, "a shell has a zero nodal thickness and the part's "
                              "*SECTION_SHELL gives none to take it from")
                keep = np.isin(pid_col, missing)
                sel &= ~keep
                factor[keep] = 1.0
                zero &= ~keep
            if zero.any():
                sec = np.array([section(int(p)) for p in pid_col[zero]], dtype=float)
                thic[zero] = np.where(thic[zero] > 0.0, thic[zero], sec)
            for j in range(1, 5):
                column = kw.thickness.column(f"thic{j}")
                if column.dtype == object:       # keep the &parameter of a row left alone
                    new = column.copy()
                    new[sel] = (thic[:, j - 1] * factor)[sel]
                    kw.thickness.columns[f"thic{j}"] = new
                else:
                    kw.thickness.columns[f"thic{j}"] = thic[:, j - 1] * factor
            if kw.thickness_midside is not None:
                for j in range(5, 9):
                    kw.thickness_midside.columns[f"thic{j}"] = scaled_column(
                        kw.thickness_midside, f"thic{j}", factor, sel)
            scaled.update(int(p) for p in pid_col[sel])
            continue

        # A composite part's plain shells take the laminate's thickness: its
        # layers are the part's own, so they are scaled where they are.
        layered = [p for p in pids if isinstance(deck.part(p), PartCompositeKeyword)]
        for pid in layered:
            if pid not in scaled:
                part = deck.part(pid)
                if np.isnan(reader.column(part.plies, "thick")).any():
                    fail([pid], _UNRESOLVED)
                    continue
                part.plies.columns["thick"] = scaled_column(
                    part.plies, "thick", factors[pid], np.ones(len(part.plies), bool))
                scaled.add(pid)
        if layered:
            sel &= ~np.isin(pid_col, layered)
            if not sel.any():
                continue
            pids = [p for p in pids if p not in layered]

        # Plain shells: the thickness is the section's, so it is materialised.
        missing = [p for p in pids if section(p) is None]
        if missing:
            fail(missing, "plain *ELEMENT_SHELL and no usable *SECTION_SHELL thickness "
                          "to convert from")
            sel &= ~np.isin(pid_col, missing)
            if not sel.any():
                continue
        target = kw
        if not sel.all():
            target, rest = _subset_element(kw, sel), _subset_element(kw, ~sel)
            deck.replace(kw, rest)
            deck.add(target)
            if deck.includes is not None and kw.source_include is not None:
                deck.move(target, kw.source_include)
            result.split += 1
        tpid = int_column(deck, target.table, "pid")
        uniq, inv = np.unique(tpid, return_inverse=True)
        thic = (np.array([section(int(p)) for p in uniq], dtype=float)[inv]
                * np.array([factors[int(p)] for p in uniq])[inv][:, None])
        columns = {f"thic{j + 1}": thic[:, j] for j in range(4)}
        columns["beta"] = np.zeros(len(tpid))
        target.thickness = TableBody.from_columns(ElementShellKeyword.THICKNESS_FIELDS, columns)
        # The writer interleaves the cards the name asks for; an _OFFSET or
        # _DOF block keeps its own options.
        target.name += "_THICKNESS"
        converted.update(int(p) for p in uniq)

    deck.invalidate_graph()
    fail(sorted(set(factors) - seen), "no shell elements")
    result.scaled = sorted(scaled - set(result.failed))
    result.converted = sorted(converted - set(result.failed))
    result.notes.extend(reader.notes())
    if any(isinstance(kw, NodeThicknessKeyword) and len(kw.table) for kw in deck.keywords):
        result.notes.append("the deck has *NODE_THICKNESS: nodes it names keep that "
                            "thickness, whatever their shells now say")
    return result
