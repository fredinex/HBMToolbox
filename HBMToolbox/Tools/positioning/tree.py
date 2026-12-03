"""The PRIMER assembly tree as a kinematic structure: who is hinged to whom, and
which nodes each assembly carries.

A tree file (:mod:`HBMToolbox.DynaParser.keywords.primer`) says how a dummy or HBM
is decomposed into positionable ``*ASSEMBLY`` bodies and how each is hinged to its
parent. :class:`AssemblyTree` turns that description into the two things a
positioner needs before it can move anything:

* **the topology** -- parent/child links, roots, a topological order, and the
  cycles or second parents that make the description something other than a tree;
* **the ownership** -- the node ids each assembly carries rigidly, with the nodes
  two assemblies both claim resolved, and the nodes nobody claims counted.

Neither answer involves geometry, so this module is pure structure: it reads the
tree and the model graph, and moves nothing. :mod:`~HBMToolbox.Tools.positioning.kinematics`
builds the joints on top of it.

The awkward cases are reported rather than guessed. A node claimed by two
assemblies is the normal case at a joint, not an error -- it goes to the assembly
**deeper** in the tree, so the interface follows the child, and ties go to the
lower label. A node claimed by none is not an error either: it is what the morph
in :mod:`~HBMToolbox.Tools.positioning.apply` is for. Both are counted, and both
reach the caller as :class:`~HBMToolbox.Tools.report.Skip` entries through
:meth:`AssemblyTree.skips`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..._arrays import sorted_unique
from ..report import Skip


@dataclass(frozen=True)
class Link:
    """One parent -> child hinge of the tree, as the tree file records it.

    The raw ``*ASSEMBLY`` child row, paired with the labels at both of its ends.
    What the fields *mean* kinematically -- the pivot, the axes, the limits -- is
    :class:`~HBMToolbox.Tools.positioning.kinematics.Joint`'s job; this is the
    record it is built from.

    Attributes
    ----------
    parent, child : int
        The assembly labels at each end.
    jstf : int or None
        The ``*CONSTRAINED_JOINT_STIFFNESS`` id (``JSID``) governing the hinge, or
        ``None`` / 0 when the child rotates freely about the dummy axes.
    pivot_node : int or None
        The node **on the parent** the child rotates about (``node_a``), or
        ``None`` -- in which case the manual's fallback is the dummy H-point.
    dofs : int or None
        The degree-of-freedom code: a permutation of the digits 1/2/3 (rotation
        about local X/Y/Z), or -1/-2/-3 for PIN/HINGE/LINE. ``None`` or 0 permits
        no rotation at all.
    axis_node : int or None
        The optional second node (``node_b``); with it the rotation axis is the
        vector ``pivot_node - axis_node``.
    soft : tuple of float or None
        The six "soft" stop angles ``(minX, maxX, minY, maxY, minZ, maxZ)`` in
        degrees, used during positioning in place of the joint stiffness's true
        stop angles, or ``None`` when the row carries none.
    """

    parent: int
    child: int
    jstf: int | None = None
    pivot_node: int | None = None
    dofs: int | None = None
    axis_node: int | None = None
    soft: tuple | None = None

    def __str__(self) -> str:
        return f"assembly {self.child} <- {self.parent}"


class AssemblyTree:
    """The assemblies of one dummy, their hinges, and the nodes each carries.

    Parameters
    ----------
    deck : ~HBMToolbox.DynaParser.model.deck.Deck
        The model. It must carry a PRIMER tree (``deck.have_primer_treefile()``).
    dummy : int, optional
        Which ``*DUMMY_START`` frame, by label. Omit it when the deck holds a
        single dummy (the usual case); with several, the label is required.

    Raises
    ------
    ValueError
        If the deck has no tree, if ``dummy`` names no frame, if the deck holds
        several dummies and none was named, or if the parent/child links form a
        cycle (a tree that is not one cannot be walked).

    Examples
    --------
    >>> from HBMToolbox import DynaParser
    >>> from HBMToolbox.Tools.positioning import AssemblyTree
    >>> deck = DynaParser.read_string(
    ...     "*KEYWORD\\n*END\\n*DUMMY_START\\n         1Demo\\n"
    ...     "*ASSEMBLY\\n         1Pelvis\\n         0         0         1\\n"
    ...     "         2         0        17       123\\n"
    ...     "*ASSEMBLY\\n         2Femur\\n*DUMMY_END\\n")
    >>> tree = AssemblyTree(deck)
    >>> tree.roots, tree.order()
    ([1], [1, 2])
    >>> tree.parent(2), tree.children(1), tree.depth(2)
    (1, [2], 1)
    """

    def __init__(self, deck, *, dummy: int | None = None) -> None:
        if not deck.have_primer_treefile():
            raise ValueError(
                "the deck carries no PRIMER tree file (*DUMMY_START ... *DUMMY_END "
                "after *END); there is nothing to position")
        self.deck = deck
        self._tree = deck.get_primer_treefile()
        self.dummy = self._pick_dummy(self._tree, dummy)

        #: ``{label: *ASSEMBLY keyword}`` of this dummy, in card order.
        self.assemblies: dict[int, object] = {
            int(a.label): a for a in self.dummy.assemblies if a.label is not None}

        #: What could not be accounted for -- undefined sets, children outside the
        #: dummy. Filled while the topology and the ownership are built, and by
        #: :meth:`part_ids`, which a caller may ask repeatedly: the same gap is
        #: recorded once rather than once per call.
        self._unresolved: list[Skip] = []
        self._noted: set[tuple[str, str]] = set()

        self._links: list[Link] = []
        self._extra: list[Link] = []
        self._children: dict[int, list[int]] = {}
        self._parents: dict[int, list[int]] = {}
        self._build_topology()

        self._order: list[int] = self._topological_order()
        self._depth: dict[int, int] = self._depths()

        # node ownership, built on first use (it walks the whole element table)
        self._unowned: np.ndarray | None = None
        self._undefined: np.ndarray | None = None
        self._owner_ids: np.ndarray | None = None
        self._owner_labels: np.ndarray | None = None
        self._conflicts: list[tuple[int, list[int]]] | None = None
        self._conflict_count = 0
        self._conflict_rows: tuple[np.ndarray, np.ndarray] | None = None

    def _note(self, what, why: str) -> None:
        """Record something that could not be resolved, once."""
        key = (str(what), why)
        if key not in self._noted:
            self._noted.add(key)
            self._unresolved.append(Skip(*key))

    # -- construction ---------------------------------------------------------

    @staticmethod
    def _pick_dummy(treefile, label):
        """The requested :class:`~HBMToolbox.DynaParser.model.primer.PrimerDummy`."""
        if label is not None:
            found = treefile.dummy(int(label))
            if found is None:
                known = [d.label for d in treefile.dummies]
                raise ValueError(f"no *DUMMY_START with label {label!r} (have {known})")
            return found
        framed = [d for d in treefile.dummies if d.start is not None]
        if len(framed) == 1:
            return framed[0]
        if not framed:
            raise ValueError("the tree file has no *DUMMY_START frame")
        raise ValueError(
            f"the deck holds {len(framed)} dummies {[d.label for d in framed]}; "
            "name one with dummy=<label>")

    def _build_topology(self) -> None:
        """Collect the child rows into links, keeping the first parent as *the* parent."""
        for label, keyword in self.assemblies.items():
            for row in keyword.children:
                child = row.child
                if child is None:
                    continue
                child = int(child)
                link = Link(parent=label, child=child,
                            jstf=(int(row.jstf) if row.jstf else None),
                            pivot_node=(int(row.node_a) if row.node_a else None),
                            dofs=(int(row.dofs) if row.dofs is not None else None),
                            axis_node=(int(row.node_b) if row.node_b else None),
                            soft=(tuple(float(a) for a in row.soft) if row.soft else None))
                if child not in self.assemblies:
                    self._note(link, f"child assembly {child} is not in this dummy")
                    continue
                self._parents.setdefault(child, []).append(label)
                if len(self._parents[child]) > 1:      # a mechanism, not a tree
                    self._extra.append(link)
                    continue
                self._children.setdefault(label, []).append(child)
                self._links.append(link)

    def _topological_order(self) -> list[int]:
        """Parents before children; raises on a cycle."""
        order: list[int] = []
        seen: set[int] = set()
        stack = [(label, False) for label in reversed(self.roots)]
        on_path: set[int] = set()
        while stack:
            label, done = stack.pop()
            if done:
                on_path.discard(label)
                continue
            if label in seen:
                continue
            if label in on_path:
                raise ValueError(f"the assembly tree has a cycle through assembly {label}")
            seen.add(label)
            on_path.add(label)
            stack.append((label, True))
            for child in reversed(self._children.get(label, [])):
                stack.append((child, False))
            order.append(label)
        missing = set(self.assemblies) - seen
        if missing:                                     # only reachable through a cycle
            raise ValueError(
                f"assemblies {sorted(missing)} are not reachable from a root; "
                "the parent/child links form a cycle")
        return order

    def _depths(self) -> dict[int, int]:
        """Distance from the root, over the spanning tree."""
        depth = {label: 0 for label in self.roots}
        for label in self._order:
            for child in self._children.get(label, []):
                depth[child] = depth[label] + 1
        return depth

    # -- topology -------------------------------------------------------------

    @property
    def roots(self) -> list[int]:
        """The assemblies that are nobody's child, the root first, the rest ascending.

        A well-formed dummy has one. ``*H_POINT``'s ``root_assembly`` names it
        when the card carries one that is such an assembly of this dummy. When it
        is omitted -- or is ``0``, absent from the dummy, or a child -- the
        manual's rule holds (Primer23UsersManual, 20.2, ``*H_POINT``): "the
        H-Point will be assigned automatically to the lowest numbered assembly
        that has no parent", so the lowest label leads, not the first on the card.
        The others follow in ascending order.
        """
        found = sorted(label for label in self.assemblies if label not in self._parents)
        named = getattr(self.dummy.h_point, "root_assembly", None)
        if named is not None and int(named) in found:
            found.remove(int(named))
            found.insert(0, int(named))
        return found

    @property
    def links(self) -> list[Link]:
        """The hinges of the spanning tree, one per parent -> child link."""
        return list(self._links)

    @property
    def extra_links(self) -> list[Link]:
        """Links to an assembly that already has a parent -- a mechanism loop.

        PRIMER 17 and later allow an assembly several parents (the PIN / HINGE dof
        codes). The positioner walks a spanning tree and keeps the first link, so
        these are recorded and reported, not enforced.
        """
        return list(self._extra)

    def children(self, label: int) -> list[int]:
        """The child assemblies of ``label``, in card order."""
        return list(self._children.get(int(label), []))

    def parents(self, label: int) -> list[int]:
        """Every assembly naming ``label`` as a child (more than one is a mechanism)."""
        return list(self._parents.get(int(label), []))

    def parent(self, label: int) -> int | None:
        """The spanning-tree parent of ``label`` (the first), or ``None`` for a root."""
        found = self._parents.get(int(label))
        return found[0] if found else None

    def link_to(self, label: int) -> Link | None:
        """The hinge that attaches ``label`` to its parent, or ``None`` for a root."""
        return next((link for link in self._links if link.child == int(label)), None)

    def order(self) -> list[int]:
        """The assembly labels, parents before children (a forward-kinematics pass)."""
        return list(self._order)

    def depth(self, label: int) -> int:
        """How many hinges lie between ``label`` and its root (0 for a root)."""
        return self._depth[int(label)]

    # -- ownership ------------------------------------------------------------

    def part_ids(self, label: int) -> list[int]:
        """The ``*PART`` ids assembly ``label`` carries, direct and through its sets."""
        keyword = self.assemblies[int(label)]
        pids = {int(p) for p in keyword.parts}
        for sid in keyword.set_parts:
            resolved = self.deck.evaluate_set(int(sid), "part")
            if resolved is None:
                self._note(f"assembly {label}", f"*SET_PART {int(sid)} is not defined")
                continue
            pids.update(int(p) for p in resolved.ids)
        return sorted(pids)

    def _set_nodes_of(self, label: int) -> np.ndarray:
        """The node ids assembly ``label`` claims through its ``set_nodes``."""
        keyword = self.assemblies[int(label)]
        claimed: list[np.ndarray] = []
        for sid in keyword.set_nodes:
            resolved = self.deck.evaluate_set(int(sid), "node")
            if resolved is None:
                self._note(f"assembly {label}", f"*SET_NODE {int(sid)} is not defined")
                continue
            claimed.append(np.asarray(resolved.ids, dtype=np.int64).ravel())
        return (np.concatenate(claimed) if claimed
                else np.empty(0, dtype=np.int64))

    def _build_ownership(self) -> None:
        """Resolve every claim into one owner per node: deepest wins, then lowest label.

        One pass over the element table for *all* the assemblies together (their
        parts are gathered first, and
        :meth:`~HBMToolbox.DynaParser.model.graph.ModelGraph.part_node_pairs` says
        which part each node came from), then one lexsort to pick a winner per
        node. Nothing here loops over nodes in Python: on a model of any size that
        is the difference between the tree being free and being the slowest step
        of a positioning run.
        """
        # part -> assembly, for every part any assembly carries
        part_label: dict[int, list[int]] = {}
        for label in self._order:
            for pid in self.part_ids(label):
                part_label.setdefault(pid, []).append(label)

        # Each claim carries its own depth rather than looking one up in a table
        # indexed by assembly label: a label is a name, not a small number, and
        # PRIMER allows any positive integer -- sizing anything by the largest of
        # them turns a two-assembly tree with a nine-digit label into an eight
        # gigabyte allocation.
        node: list[np.ndarray] = []
        label_of: list[np.ndarray] = []
        depth_of: list[np.ndarray] = []

        def claim(ids: np.ndarray, label: int) -> None:
            node.append(ids)
            label_of.append(np.full(len(ids), label, dtype=np.int64))
            depth_of.append(np.full(len(ids), self._depth[label], dtype=np.int64))

        if part_label:
            nodes, parts = self.deck.graph.part_node_pairs(part_label)
            pid_keys = np.array(sorted(part_label), dtype=np.int64)
            owners = np.array([part_label[int(k)][0] for k in pid_keys], dtype=np.int64)
            depths = np.array([self._depth[int(v)] for v in owners], dtype=np.int64)
            position = np.searchsorted(pid_keys, parts)
            node.append(nodes)
            label_of.append(owners[position])
            depth_of.append(depths[position])
            # a part named by two assemblies is rare; expand those claims separately
            for pid, labels in part_label.items():
                for extra in labels[1:]:
                    claim(nodes[parts == pid], extra)

        for label in self._order:
            from_sets = self._set_nodes_of(label)
            if len(from_sets):
                claim(from_sets, label)

        if not node:
            self._owner_ids = np.empty(0, dtype=np.int64)
            self._owner_labels = np.empty(0, dtype=np.int64)
            return

        node = np.concatenate(node)
        label = np.concatenate(label_of)
        depth = np.concatenate(depth_of)

        # Sort by node, then deepest first, then lowest label: the first row of
        # each node's group is its owner. The pairs arrive with repeats -- a node is
        # paired with a part once per element that uses it -- so "more than one row"
        # is not yet a conflict; "more than one distinct label" is.
        order = np.lexsort((label, -depth, node))
        node, label = node[order], label[order]

        new_node = np.ones(len(node), dtype=bool)
        new_node[1:] = node[1:] != node[:-1]
        self._owner_ids = node[new_node]
        self._owner_labels = label[new_node]

        new_claim = new_node.copy()
        new_claim[1:] |= label[1:] != label[:-1]
        group = np.cumsum(new_node) - 1
        claimants = np.bincount(group, weights=new_claim).astype(np.int64)

        # Keep only the rows of the groups that really are contested -- on a body
        # that is the interface at each joint, and the list of them is something a
        # caller may never ask for. skips() wants the count, which is here already.
        contested = np.flatnonzero(claimants > 1)
        self._conflict_count = int(len(contested))
        if self._conflict_count:
            rows = np.isin(group, contested)
            self._conflict_rows = (node[rows], label[rows])

    def _ownership(self) -> tuple[np.ndarray, np.ndarray]:
        """The ``(node ids, owning label)`` arrays, sorted by node id."""
        if self._owner_ids is None:
            self._build_ownership()
        return self._owner_ids, self._owner_labels

    def nodes_of(self, label: int) -> np.ndarray:
        """The node ids assembly ``label`` carries rigidly, sorted.

        Conflicts are already resolved, so the assemblies' node sets are disjoint
        and together they are :meth:`owned_nodes`.
        """
        ids, owners = self._ownership()
        return ids[owners == int(label)]

    def ownership(self) -> tuple[np.ndarray, np.ndarray]:
        """``(node ids, owning assembly)``, sorted by node id.

        The whole answer in two parallel arrays. A caller that wants every
        assembly's nodes -- to read their coordinates, or to write them back --
        should take this and mask it, rather than calling :meth:`nodes_of` per
        assembly: each of those is a separate pass over the deck's node table.
        """
        ids, owners = self._ownership()
        return ids, owners

    def owned_nodes(self) -> np.ndarray:
        """Every node id some assembly carries, sorted."""
        return self._ownership()[0]

    def owner_of(self, node_ids) -> np.ndarray:
        """The owning assembly label of each of ``node_ids`` (0 where none)."""
        wanted = np.asarray(node_ids, dtype=np.int64).ravel()
        ids, owners = self._ownership()
        out = np.zeros(len(wanted), dtype=np.int64)
        if len(ids) and len(wanted):
            pos = np.clip(np.searchsorted(ids, wanted), 0, len(ids) - 1)
            hit = ids[pos] == wanted
            out[hit] = owners[pos[hit]]
        return out

    def unowned_nodes(self) -> np.ndarray:
        """The deck's node ids that no assembly carries, sorted.

        In an HBM this is the soft tissue spanning the joints and anything outside
        the tree altogether -- the seat, the belt, a barrier. It is the input to the
        blend, not an error.

        Held once asked for: which nodes an assembly carries does not change over
        a tree's life, and the sort behind this is a pass over every node id in
        the model -- 24 ms of a 47 ms solve when a caller solves repeatedly, as an
        interactive drag does.
        """
        if self._unowned is None:
            self._divide()
        return self._unowned

    def undefined_nodes(self) -> np.ndarray:
        """The node ids an assembly claims that the deck does not define, sorted.

        A ``*SET_NODE`` member or a stale id in a node set: nothing the positioner
        can move, since there is no coordinate to move. :func:`owned_coordinates`
        drops them; :meth:`skips` counts them, so the drop is not silent.
        """
        if self._undefined is None:
            self._divide()
        return self._undefined

    def _divide(self) -> None:
        """Split the model's node ids against the owned ones, both ways, once."""
        every = sorted_unique(self.deck.geometry.node_ids())
        owned = self.owned_nodes()
        self._unowned = np.setdiff1d(every, owned, assume_unique=True)
        self._undefined = np.setdiff1d(owned, every, assume_unique=True)

    @property
    def conflicts(self) -> list[tuple[int, list[int]]]:
        """The nodes more than one assembly claimed, as ``(node id, [labels])``.

        Resolved by the deeper-wins rule; listed so a caller can see where the
        assemblies overlap (normally the shared node at each joint). Built on the
        first ask -- :meth:`skips` needs only how many there are.
        """
        self._ownership()
        if self._conflicts is None:
            self._conflicts = []
            if self._conflict_rows is not None:
                node, label = self._conflict_rows
                start = np.ones(len(node), dtype=bool)
                start[1:] = node[1:] != node[:-1]
                bounds = np.append(np.flatnonzero(start), len(node))
                for i in range(len(bounds) - 1):
                    lo, hi = bounds[i], bounds[i + 1]
                    self._conflicts.append(
                        (int(node[lo]), sorted({int(v) for v in label[lo:hi]})))
        return list(self._conflicts)

    # -- coverage -------------------------------------------------------------

    def skips(self) -> list[Skip]:
        """What this tree could not account for, in
        :class:`~HBMToolbox.Tools.report.Skip` form.

        The mechanism links that are not enforced, the sets and child assemblies
        that are not defined, the nodes two assemblies claimed, the count of
        claimed nodes the deck does not define, and the count of nodes no
        assembly carries. A positioner folds these into its own report so
        "the model moved" is never confused with "all of the model moved".
        """
        found = list(self._unresolved)
        found += [Skip(str(link), "second parent not enforced (mechanism loop)")
                  for link in self._extra]
        self._ownership()
        if self._conflict_count:
            found.append(Skip(f"{self._conflict_count} node(s)",
                              "claimed by two assemblies (given to the deeper one)"))
        undefined = len(self.undefined_nodes())
        if undefined:
            found.append(Skip(f"{undefined} node(s)",
                              "claimed by an assembly but not defined (not moved)"))
        unowned = len(self.unowned_nodes())
        if unowned:
            found.append(Skip(f"{unowned} node(s)", "carried by no assembly"))
        return found

    def summary(self) -> str:
        """One line: assemblies, hinges, and how the model's nodes are divided."""
        owned = len(self.owned_nodes())
        unowned = len(self.unowned_nodes())
        return (f"dummy {self.dummy.label}: {len(self.assemblies)} assemblies, "
                f"{len(self._links)} hinges, {owned} node(s) carried, "
                f"{unowned} not carried")

    def __len__(self) -> int:
        return len(self.assemblies)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"AssemblyTree(dummy={self.dummy.label!r}, "
                f"{len(self.assemblies)} assemblies, {len(self._links)} hinges)")
