"""HBMToolbox.Tools.equivalence -- merge coincident nodes ("node equivalencing").

Two meshes that share a boundary but were built separately meet at pairs of nodes
that sit on top of each other without being the *same* node -- so the parts are
geometrically flush but topologically disconnected. :class:`NodeEquivalencer`
stitches them: it finds nodes within a tolerance of each other, keeps one of each
coincident group (the lowest id) and rewrites every element that referenced the
others onto it, then removes the now-redundant ``*NODE`` rows.

Coincidence is transitive -- if A is within ``tol`` of B and B of C, all three
merge -- so ``tol`` should be smaller than the shortest element edge you want to
keep, or a chain of close nodes could collapse an element. The grouping uses the
same k-d tree approach as the kriging snap
(:class:`~HBMToolbox.Tools.kriging.KrigingInterpolator`).

Scope
-----
Every node *reference* the deck declares is repointed onto the surviving node,
through the shared id-reference registry
(:func:`~HBMToolbox.DynaParser.model.ids.remap_ids`): element connectivity for
every element family, ``*SET_NODE`` lists, and the constraint / boundary / load /
coordinate cards. The merged ``*NODE`` rows are then deleted.

What the registry cannot follow is *reported* rather than passed over --
a ``*SET_NODE_GENERATE`` range or ``*SET_NODE_GENERAL`` option card that names a
merged node, and any keyword family that has no id-reference declaration at all
(:func:`~HBMToolbox.DynaParser.model.ids.undeclared_classes`). Those land in
:attr:`~EquivalenceReport.skipped`, so :attr:`~EquivalenceReport.complete`
answers "was every node reference repointed?" and not merely "did it run?".
Running :meth:`~HBMToolbox.DynaParser.model.deck.Deck.validate` afterwards is
still worthwhile as an independent check.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import NodeEquivalencer

    report = NodeEquivalencer(deck, tol=1e-4).run()
    print(report.summary())            # e.g. "merged 214 node(s) into 107 group(s)"
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..DynaParser import Deck
from ..DynaParser.core.table import TableBody
from ..DynaParser.keywords.node import NodeKeyword
from ..DynaParser.keywords.set import SetNodeKeyword
from ..DynaParser.model import ids as idrefs
from .report import Skip


@dataclass
class EquivalenceReport:
    """The result of :meth:`NodeEquivalencer.run`.

    Attributes
    ----------
    merged : int
        Number of ``*NODE`` rows removed (the non-survivors of every group).
    groups : int
        Number of coincident groups collapsed (each left one surviving node).
    remap : dict[int, int]
        The applied ``removed-node-id -> surviving-node-id`` map.
    skipped : list[~HBMToolbox.Tools.report.Skip]
        Node references that were not rewritten: a ``*SET_NODE_GENERATE`` range or
        ``*SET_NODE_GENERAL`` option card naming a merged node, a field holding a
        ``&parameter``, and any keyword family with no id-reference declaration.
        When this is empty (:attr:`complete`) every node reference in the deck was
        repointed.
    """

    merged: int = 0
    groups: int = 0
    remap: dict[int, int] = field(default_factory=dict)
    skipped: list[Skip] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when nothing was left un-rewritten (see :attr:`skipped`)."""
        return not self.skipped

    def skip(self, what, why: str) -> None:
        self.skipped.append(Skip(str(what), why))

    def summary(self) -> str:
        """A one-line (or two-line, if anything was skipped) textual summary."""
        head = (f"node equivalencing: merged {self.merged} node(s) "
                f"into {self.groups} group(s)")
        if not self.complete:
            reasons = Counter(s.why for s in self.skipped)
            detail = ", ".join(f"{n} {why}" for why, n in sorted(reasons.items()))
            head += f"\n  ({len(self.skipped)} not rewritten: {detail})"
        return head


class NodeEquivalencer:
    """Merge coincident nodes of a deck within a tolerance.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model to stitch (edited in place by :meth:`run`).
    tol : float
        Nodes within this distance of each other are merged (default ``1e-6``).
    parts : sequence of int, optional
        Only consider nodes used by these parts' elements; ``None`` (default)
        considers every node in the deck. Restrict it to stitch a chosen interface
        without risking merges elsewhere.
    coordinate : {"keep", "average"}
        Where the surviving node ends up: ``"keep"`` (default) leaves it at its own
        coordinate; ``"average"`` moves it to the mean of its group.
    """

    def __init__(self, deck: Deck, *, tol: float = 1e-6,
                 parts: Sequence[int] | None = None,
                 coordinate: str = "keep") -> None:
        if not isinstance(deck, Deck):
            raise TypeError("NodeEquivalencer expects a Deck")
        if coordinate not in ("keep", "average"):
            raise ValueError(f"coordinate must be 'keep' or 'average', got {coordinate!r}")
        if tol <= 0.0:
            raise ValueError(f"tol must be positive, got {tol}")
        self.deck = deck
        self.tol = float(tol)
        self._parts = None if parts is None else {int(p) for p in parts}
        self.coordinate = coordinate

    def run(self) -> EquivalenceReport:
        """Merge coincident nodes and return an :class:`EquivalenceReport`."""
        node_ids, xyz = self._candidate_nodes()
        remap, groups, survivor_xyz = self._group(node_ids, xyz)
        report = EquivalenceReport(merged=len(remap), groups=groups, remap=remap)
        if not remap:
            return report

        self._repoint_references(remap, report)
        if self.coordinate == "average" and survivor_xyz:
            self.deck.geometry.overlay(survivor_xyz)
        self._remove_nodes(np.fromiter(sorted(remap), dtype=np.int64,
                                       count=len(remap)))
        # Node rows dropped and node references rewritten straight in the keyword
        # tables: the deck's cached id indices describe the deck as it was.
        self.deck.invalidate_graph()
        return report

    # -- grouping -------------------------------------------------------------
    def _candidate_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        ids, xyz = self.deck.geometry.node_coordinate_table()
        if self._parts is not None and len(ids):
            part_nodes = np.array(sorted(self.deck.graph.part_mesh(self._parts)[1]),
                                  dtype=np.int64)
            keep = np.isin(ids, part_nodes)
            ids, xyz = ids[keep], xyz[keep]
        return ids, xyz

    def _group(self, ids: np.ndarray, xyz: np.ndarray):
        """Coincident groups -> (``remap``, ``group_count``, ``survivor -> mean xyz``).

        ``remap`` maps every non-survivor id to its group's surviving id (the lowest
        id in the group). The survivor-coordinate map is filled only for
        ``coordinate="average"``.
        """
        remap: dict[int, int] = {}
        survivor_xyz: dict[int, list[float]] = {}
        if len(ids) < 2:
            return remap, 0, survivor_xyz

        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        pairs = cKDTree(xyz).query_pairs(r=self.tol, output_type="ndarray")
        if len(pairs) == 0:
            return remap, 0, survivor_xyz

        n = len(ids)
        graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                           shape=(n, n))
        _, labels = connected_components(graph, directed=False, return_labels=True)

        # Split the node indices into their label groups in one O(n log n) pass.
        order = np.argsort(labels, kind="stable")
        boundaries = np.flatnonzero(np.diff(labels[order])) + 1
        groups = 0
        for members in np.split(order, boundaries):
            if len(members) < 2:
                continue
            groups += 1
            group_ids = ids[members]
            survivor = int(group_ids.min())
            for nid in group_ids.tolist():
                if int(nid) != survivor:
                    remap[int(nid)] = survivor
            if self.coordinate == "average":
                survivor_xyz[survivor] = xyz[members].mean(axis=0).tolist()
        return remap, groups, survivor_xyz

    # -- application ----------------------------------------------------------
    def _repoint_references(self, remap: dict, report: EquivalenceReport) -> None:
        """Rewrite every node *reference* in the deck onto its group's survivor.

        The walk is
        :func:`~HBMToolbox.DynaParser.model.ids.remap_ids` over the shared
        id-reference registry, so it reaches every family that declares a node
        reference -- element connectivity and ``*SET_NODE`` lists as before, plus
        the constraint / boundary / load / coordinate cards this tool used to
        leave pointing at a merged node. ``roles=REFERENCES`` keeps the ``*NODE``
        blocks themselves untouched; the merged rows are removed afterwards by
        :meth:`_remove_nodes`.

        Whatever the registry could *not* follow is folded into the report, so a
        stitch still answers "did I repoint everything?" rather than only "did I
        raise?".
        """
        sets_before = {id(kw): np.asarray(kw.ids, dtype=np.int64).copy()
                       for kw in self.deck.keywords if isinstance(kw, SetNodeKeyword)}
        result = idrefs.remap_ids(self.deck.keywords, idrefs.substitute(remap),
                                  kinds=[idrefs.NODE], roles=[idrefs.REFERENCES])
        for skip in result.skipped:
            report.skip(skip.what, skip.why)
        self._dedupe_node_sets(sets_before)

    def _dedupe_node_sets(self, sets_before: dict) -> None:
        """Drop the duplicates a merge leaves behind in a ``*SET_NODE`` list.

        Two members of one coincident group listed in the same set both become the
        survivor, so the set now names it twice. First occurrence wins, keeping the
        original order. Only sets the remap actually changed are touched -- a
        duplicate that was already in the deck is the deck's business.
        """
        for kw in self.deck.keywords:
            if not isinstance(kw, SetNodeKeyword):
                continue
            before = sets_before.get(id(kw))
            current = np.asarray(kw.ids, dtype=np.int64)
            if before is None or np.array_equal(before, current):
                continue
            _, first = np.unique(current, return_index=True)
            if len(first) != len(current):
                kw.ids = current[np.sort(first)]

    def _remove_nodes(self, keys: np.ndarray) -> None:
        """Drop the merged (non-survivor) ``*NODE`` rows."""
        for kw in self.deck.keywords:
            if not (isinstance(kw, NodeKeyword) and len(kw.table)):
                continue
            keep = ~np.isin(kw.ids, keys)
            if keep.all():
                continue
            cols = {name: col[keep] for name, col in kw.table.columns.items()}
            kw.table = TableBody(kw.FIELDS, cols, int(keep.sum()))
            if kw.original_coords is not None:
                kw.original_coords = kw.original_coords[keep]
