"""Deck methods: nodes and elements: adding them (one at a time or vectorised), editing
connectivity and coordinates, transforming the geometry.

Mixed into :class:`~HBMToolbox.DynaParser.model.deck.Deck`; see there.
"""

from __future__ import annotations

import numpy as np

from ...._arrays import sorted_unique
from ...core.keyword import Keyword


class MeshMixin:
    """Nodes and elements: adding them (one at a time or vectorised), editing
    connectivity and coordinates, transforming the geometry."""

    def add_element_solid(self, id: int, pid: int, nodes) -> Keyword:
        """Add an ``*ELEMENT_SOLID`` (eid ``id``, part ``pid``); return it.

        ``nodes`` is the connectivity (4 for a tet, 6 for a pentahedron, 8 for a
        hexahedron). A pentahedron's six are the quad face N1-N4 and then the edge
        N5-N6 opposite, N5 beside N1 and N2. Fewer than eight nodes are padded to
        the degenerate-hex form (the last node repeated). Appended to the deck's existing
        ``*ELEMENT_SOLID`` block if it has one, otherwise a new one is created.

        Adding many? Use :meth:`add_element_solids` -- this one regrows the block's
        columns on every call, so a loop over it is quadratic in the row count.
        """
        from ...keywords.element import ElementSolidKeyword

        return self._add_element(ElementSolidKeyword, id, pid, nodes, keep=8)

    def add_element_shell(self, id: int, pid: int, nodes, thickness=None) -> Keyword:
        """Add an ``*ELEMENT_SHELL`` (eid ``id``, part ``pid``); return it.

        ``nodes`` is the connectivity (3 for a tri, 4 for a quad; up to 8). A tri
        is padded to the degenerate-quad form (the last node repeated). Pass
        ``thickness`` -- a single value or one per node -- to emit the
        ``*ELEMENT_SHELL_THICKNESS`` variant with a nodal-thickness card.
        Appended to the deck's existing matching ``*ELEMENT_SHELL[_THICKNESS]``
        block if it has one, otherwise a new one is created.

        Adding many? Use :meth:`add_element_shells` -- this one regrows the block's
        columns on every call, so a loop over it is quadratic in the row count.
        """
        from ...keywords.element import ElementShellKeyword

        name = "*ELEMENT_SHELL_THICKNESS" if thickness is not None else "*ELEMENT_SHELL"
        return self._add_element(ElementShellKeyword, id, pid, nodes, keep=4,
                                 name=name, thickness=thickness)

    def add_element_discrete(self, id: int, pid: int, nodes, *,
                             vid: int = 0, s: float = 0.0) -> Keyword:
        """Add an ``*ELEMENT_DISCRETE`` (a discrete spring/damper); return it.

        ``id`` is the element id, ``pid`` the ``*SECTION_DISCRETE`` part and
        ``nodes`` the two connected nodes ``[n1, n2]`` (``n2`` may be ``0`` for a
        ground connection). ``vid`` is the optional orientation vector and ``s``
        the scale factor. Appended to the deck's existing ``*ELEMENT_DISCRETE``
        block if it has one, otherwise a new one is created.
        """
        from ...keywords.element import ElementDiscreteKeyword

        ids = [int(n) for n in nodes]
        if not ids:
            raise ValueError("a discrete element needs at least one node")
        n1 = ids[0]
        n2 = ids[1] if len(ids) > 1 else 0
        return self._append_element_row(ElementDiscreteKeyword, {
            "eid": int(id), "pid": int(pid), "n1": n1, "n2": n2,
            "vid": int(vid), "s": float(s)})

    def add_element_mass(self, id: int, nid: int, mass: float, pid: int = 0) -> Keyword:
        """Add an ``*ELEMENT_MASS`` (a lumped mass on a node); return it.

        ``id`` is the element id, ``nid`` the node the mass sits on, ``mass`` the
        lumped mass value and ``pid`` the optional part id. Appended to the deck's
        existing ``*ELEMENT_MASS`` block if it has one, otherwise a new one is
        created.
        """
        from ...keywords.element import ElementMassKeyword

        return self._append_element_row(ElementMassKeyword, {
            "eid": int(id), "nid": int(nid), "mass": float(mass), "pid": int(pid)})

    @staticmethod
    def _element_entries(entries):
        """Normalize a batch spec to a list of ``(eid, pid, nodes, *extra)`` tuples.

        Accepts a ``{eid: (pid, nodes, ...)}`` mapping (the value carries
        everything after the id) or an iterable of ``(eid, pid, nodes, ...)``
        tuples. ``*extra`` is the per-type tail (shell thickness, discrete
        ``vid``/``s``).
        """
        if hasattr(entries, "items"):
            return [(eid, *rest) for eid, rest in entries.items()]
        return [tuple(entry) for entry in entries]

    @staticmethod
    def _pad_nodes(ids, keep: int, width: int = 8):
        """Pad a connectivity list to ``width`` slots (degenerate + zero-fill).

        Nodes past ``width`` are dropped; a list shorter than ``keep`` is padded
        to the degenerate form (its last node repeated) up to ``keep``, then the
        remaining slots are zero-filled. Six nodes of a solid (``keep`` 8) are a
        pentahedron, written ``N1 N2 N3 N4 N5 N5 N6 N6``.
        """
        if keep == 8 and len(ids) == 6:
            ids = [*ids[:4], ids[4], ids[4], ids[5], ids[5]]
        filled = ids[:width]
        while len(filled) < keep:
            filled.append(ids[-1])         # degenerate element: repeat last node
        filled += [0] * (width - len(filled))
        return filled

    @staticmethod
    def _pad_connectivity(arr, keep: int, width: int):
        """Pad an ``(n, k)`` connectivity matrix to ``(n, width)``, vectorized.

        Columns past ``width`` are dropped; with ``k < keep`` the last node is
        repeated up to ``keep`` (the degenerate element), the rest zero-filled;
        a six-node solid as in :meth:`_pad_nodes`.
        """
        if keep == 8 and arr.shape[1] == 6:
            arr = arr[:, [0, 1, 2, 3, 4, 4, 5, 5]]
        n, k = arr.shape
        if k >= width:
            return arr[:, :width]
        out = np.zeros((n, width), dtype=np.int64)
        out[:, :k] = arr
        if k < keep:                                            # degenerate: repeat last
            out[:, k:keep] = arr[:, k - 1:k]
        return out

    def add_element_arrays(self, kind: str, eids, pids, nodes, *, include=None):
        """Add elements of one ``kind`` from arrays, with no per-row Python.

        ``kind`` is ``"shell"``, ``"solid"`` or ``"beam"``; ``eids`` and ``pids``
        are length-``n`` integer arrays and ``nodes`` an ``(n, k)`` integer array
        of user node ids. Gives the same blocks and columns as
        :meth:`add_element_shells` / :meth:`add_element_solids` /
        :meth:`add_element_beams` for the same data (a solid is padded to 8
        nodes, a shell to 4 into plain ``*ELEMENT_SHELL``, both degenerate; a
        beam takes 2 or 3 nodes) and appends to an existing block the same way.
        Returns the block. The fast path for a mesh that already lives in
        arrays, e.g. :meth:`~HBMToolbox.Tools.d3plot.D3plot.to_deck`. ``include``
        keeps the rows in that file, as in :meth:`add_element_shells`.
        """
        from ...keywords.element import ElementBeamKeyword, ElementShellKeyword, ElementSolidKeyword

        eids = np.asarray(eids)
        pids = np.asarray(pids)
        nodes = np.asarray(nodes)
        if kind not in ("shell", "solid", "beam"):
            raise ValueError(
                f"add_element_arrays: kind must be 'shell', 'solid' or 'beam', not {kind!r}")
        if nodes.ndim != 2 or eids.ndim != 1 or pids.ndim != 1:
            raise ValueError("add_element_arrays: eids and pids must be 1-D, nodes 2-D")
        n = len(eids)
        if not n:
            raise ValueError(f"add_element_{kind}s: no elements given")
        if len(pids) != n or len(nodes) != n:
            raise ValueError(
                f"add_element_arrays: {n} eids, {len(pids)} pids, {len(nodes)} node rows")
        if nodes.shape[1] < 1:
            raise ValueError("an element needs at least one node")
        nodes = nodes.astype(np.int64, copy=False)
        columns = {"eid": eids.astype(np.int64, copy=False),
                   "pid": pids.astype(np.int64, copy=False)}
        if kind == "beam":
            if not 2 <= nodes.shape[1] <= 3:
                raise ValueError(
                    f"beam: two or three nodes, not {nodes.shape[1]}")
            conn = np.zeros((n, 3), dtype=np.int64)
            conn[:, :nodes.shape[1]] = nodes
            columns.update(n1=conn[:, 0], n2=conn[:, 1], n3=conn[:, 2])
            return self._append_element_columns(
                ElementBeamKeyword, "*ELEMENT_BEAM", columns, n, include=include)
        conn = self._pad_connectivity(nodes, keep=8 if kind == "solid" else 4, width=8)
        columns.update({f"n{i}": conn[:, i - 1] for i in range(1, 9)})
        if kind == "solid":
            return self._append_element_columns(
                ElementSolidKeyword, "*ELEMENT_SOLID", columns, n, include=include)
        return self._append_element_columns(
            ElementShellKeyword, "*ELEMENT_SHELL", columns, n, include=include)

    @staticmethod
    def _connectivity_array(node_lists, keep: int, width: int):
        """Build the ``(n, width)`` connectivity matrix for a batch of elements.

        When every element has the same node count (the common case -- a block of
        all-hex or all-quad elements) the whole matrix is built with a single
        ``np.array`` call and padded with vectorized numpy ops. Mixed node counts
        (e.g. tets among hexes) fall back to per-row :meth:`_pad_nodes`.
        """
        n = len(node_lists)
        first = len(node_lists[0])
        if first and all(len(nodes) == first for nodes in node_lists):
            return MeshMixin._pad_connectivity(
                np.array(node_lists, dtype=np.int64), keep, width)

        out = np.zeros((n, width), dtype=np.int64)              # mixed node counts
        for row, nodes in enumerate(node_lists):
            ids = [int(v) for v in nodes]
            if not ids:
                raise ValueError("an element needs at least one node")
            out[row] = MeshMixin._pad_nodes(ids, keep, width)
        return out

    def add_element_solids(self, solids, *, include=None) -> Keyword:
        """Add several ``*ELEMENT_SOLID`` rows in one batch; return the block.

        ``solids`` is a ``{eid: (pid, nodes)}`` mapping or an iterable of
        ``(eid, pid, nodes)`` tuples, where ``nodes`` is the connectivity (4 for
        a tet, 6 for a pentahedron, ordered as in :meth:`add_element_solid`, 8 for a
        hexahedron; shorter lists are padded to the degenerate-hex form). Appended
        to the deck's existing ``*ELEMENT_SOLID`` block if it has one, otherwise
        a new one is created.
        Builds the whole batch as one table instead of one row at a time.
        ``include`` keeps the rows in that file, as in :meth:`add_element_shells`.
        """
        from ...keywords.element import ElementSolidKeyword

        entries = self._element_entries(solids)
        if not entries:
            raise ValueError("add_element_solids: no elements given")
        n = len(entries)
        conn = self._connectivity_array([e[2] for e in entries], keep=8, width=8)
        columns = {
            "eid": np.fromiter((int(e[0]) for e in entries), np.int64, n),
            "pid": np.fromiter((int(e[1]) for e in entries), np.int64, n),
            **{f"n{i}": conn[:, i - 1] for i in range(1, 9)},
        }
        return self._append_element_columns(
            ElementSolidKeyword, "*ELEMENT_SOLID", columns, n, include=include)

    def add_element_shells(self, shells, *, include=None) -> list[Keyword]:
        """Add several ``*ELEMENT_SHELL`` rows in one batch; return the block(s).

        ``shells`` is a ``{eid: (pid, nodes)}`` / ``{eid: (pid, nodes, thickness)}``
        mapping or an iterable of ``(eid, pid, nodes[, thickness])`` tuples.
        ``nodes`` is the connectivity (3 for a tri, 4 for a quad; up to 8; a tri
        is padded to the degenerate-quad form). Entries carrying ``thickness`` (a
        single value or one per node) go to the ``*ELEMENT_SHELL_THICKNESS``
        block, the rest to plain ``*ELEMENT_SHELL``; either block is appended to
        if it already exists, otherwise created. Returns the list of block
        keyword(s) the rows were added to (one, or two when the batch mixes plain
        and thickness shells). Builds each block as one table.

        ``include`` (an include file or its name) keeps the rows in that file:
        they are appended to a block of the file, or a new block is made there
        -- never one of another file. Without it, the deck's first matching
        block takes them.
        """
        from ...keywords.element import ElementShellKeyword

        entries = self._element_entries(shells)
        if not entries:
            raise ValueError("add_element_shells: no elements given")

        # split once: a 3-tuple has no thickness, a 4-tuple carries it
        plain_e = [e for e in entries if len(e) < 4]
        thick_e = [e for e in entries if len(e) >= 4]

        def shell_columns(group):
            n = len(group)
            conn = self._connectivity_array([e[2] for e in group], keep=4, width=8)
            return n, {
                "eid": np.fromiter((int(e[0]) for e in group), np.int64, n),
                "pid": np.fromiter((int(e[1]) for e in group), np.int64, n),
                **{f"n{i}": conn[:, i - 1] for i in range(1, 9)},
            }

        blocks = []
        if plain_e:
            n, columns = shell_columns(plain_e)
            blocks.append(self._append_element_columns(
                ElementShellKeyword, "*ELEMENT_SHELL", columns, n, include=include))
        if thick_e:
            n, columns = shell_columns(thick_e)
            thic = self._thickness_array([e[3] for e in thick_e])   # (n, 4)
            thickness_columns = {f"thic{i}": thic[:, i - 1] for i in range(1, 5)}
            thickness_columns["beta"] = np.zeros(n, dtype=np.float64)
            blocks.append(self._append_element_columns(
                ElementShellKeyword, "*ELEMENT_SHELL_THICKNESS", columns, n,
                thickness_columns=thickness_columns, include=include))
        return blocks

    @staticmethod
    def _thickness_array(thicknesses):
        """Build the ``(n, 4)`` nodal-thickness matrix for a batch of shells.

        Each entry is a scalar (applied to all four nodes) or a per-node list
        (padded to four by repeating its last value). An all-scalar batch is
        broadcast in one vectorized step.
        """
        if all(isinstance(t, (int, float)) for t in thicknesses):
            return np.repeat(
                np.asarray(thicknesses, dtype=np.float64)[:, None], 4, axis=1)
        rows = []
        for t in thicknesses:
            if isinstance(t, (int, float)):
                rows.append([float(t)] * 4)
            else:
                values = [float(v) for v in t]
                rows.append((values + [values[-1]] * 4)[:4])
        return np.asarray(rows, dtype=np.float64)

    def add_element_beams(self, beams) -> Keyword:
        """Add several ``*ELEMENT_BEAM`` rows in one batch; return the block.

        ``beams`` is a ``{eid: (pid, nodes)}`` mapping or an iterable of
        ``(eid, pid, nodes)`` tuples, where ``nodes`` is ``[n1, n2]`` or
        ``[n1, n2, n3]`` (``n3`` the orientation node). Appended to the deck's
        existing plain ``*ELEMENT_BEAM`` block if it has one, otherwise a new
        one is created. Builds the whole batch as one table.
        """
        from ...keywords.element import ElementBeamKeyword

        entries = self._element_entries(beams)
        if not entries:
            raise ValueError("add_element_beams: no elements given")
        n = len(entries)
        conn = np.zeros((n, 3), dtype=np.int64)
        for row, entry in enumerate(entries):
            ids = [int(v) for v in entry[2]]
            if not 2 <= len(ids) <= 3:
                raise ValueError(f"beam {int(entry[0])}: two or three nodes, not {len(ids)}")
            conn[row, :len(ids)] = ids
        columns = {
            "eid": np.fromiter((int(e[0]) for e in entries), np.int64, n),
            "pid": np.fromiter((int(e[1]) for e in entries), np.int64, n),
            "n1": conn[:, 0], "n2": conn[:, 1], "n3": conn[:, 2],
        }
        return self._append_element_columns(
            ElementBeamKeyword, "*ELEMENT_BEAM", columns, n)

    def add_element_discretes(self, discretes) -> Keyword:
        """Add several ``*ELEMENT_DISCRETE`` rows in one batch; return the block.

        ``discretes`` is a ``{eid: (pid, nodes)}`` / ``{eid: (pid, nodes, vid, s)}``
        mapping or an iterable of ``(eid, pid, nodes[, vid, s])`` tuples.
        ``nodes`` is ``[n1, n2]`` (``n2`` may be omitted for a ground
        connection), ``vid`` the optional orientation vector and ``s`` the scale
        factor. Appended to the deck's existing ``*ELEMENT_DISCRETE`` block if it
        has one, otherwise a new one is created. Builds the whole batch as one
        table instead of one row at a time.
        """
        from ...keywords.element import ElementDiscreteKeyword

        entries = self._element_entries(discretes)
        if not entries:
            raise ValueError("add_element_discretes: no elements given")
        n = len(entries)
        conn = self._connectivity_array([e[2] for e in entries], keep=1, width=2)
        columns = {
            "eid": np.fromiter((int(e[0]) for e in entries), np.int64, n),
            "pid": np.fromiter((int(e[1]) for e in entries), np.int64, n),
            "n1": conn[:, 0],
            "n2": conn[:, 1],
            "vid": np.fromiter((int(e[3]) if len(e) > 3 else 0 for e in entries),
                               np.int64, n),
            "s": np.fromiter((float(e[4]) if len(e) > 4 else 0.0 for e in entries),
                             np.float64, n),
        }
        return self._append_element_columns(
            ElementDiscreteKeyword, "*ELEMENT_DISCRETE", columns, n)

    def add_element_masses(self, masses) -> Keyword:
        """Add several ``*ELEMENT_MASS`` rows in one batch; return the block.

        ``masses`` is a ``{eid: (nid, mass)}`` / ``{eid: (nid, mass, pid)}``
        mapping or an iterable of ``(eid, nid, mass[, pid])`` tuples, where
        ``nid`` is the node the lumped ``mass`` sits on and ``pid`` the optional
        part id. Appended to the deck's existing ``*ELEMENT_MASS`` block if it has
        one, otherwise a new one is created. Builds the whole batch as one table
        instead of one row at a time.
        """
        from ...keywords.element import ElementMassKeyword

        entries = self._element_entries(masses)
        if not entries:
            raise ValueError("add_element_masses: no elements given")
        n = len(entries)
        columns = {
            "eid": np.fromiter((int(e[0]) for e in entries), np.int64, n),
            "nid": np.fromiter((int(e[1]) for e in entries), np.int64, n),
            "mass": np.fromiter((float(e[2]) for e in entries), np.float64, n),
            "pid": np.fromiter((int(e[3]) if len(e) > 3 else 0 for e in entries),
                               np.int64, n),
        }
        return self._append_element_columns(
            ElementMassKeyword, "*ELEMENT_MASS", columns, n)

    def _append_element_columns(self, keyword_cls, name: str, columns: dict,
                                count: int, *, thickness_columns: dict | None = None,
                                include=None) -> Keyword:
        """Append a batch of pre-built column arrays to a matching block or create one.

        ``columns`` maps field names to length-``count`` sequences; fields with no
        entry default to their field default. ``thickness_columns`` (shell
        ``_THICKNESS`` option) likewise covers ``THICKNESS_FIELDS`` and is kept
        parallel. A single :class:`~...core.table.TableBody` is built per block.
        ``include``: only a block of that file takes the rows, and a new block
        is put in it.
        """
        from ...core.table import TableBody
        from ..labels import _resolve_include

        include = _resolve_include(self, include)

        def default_array(field, n):
            if field.ftype is int:
                return np.full(n, int(field.default or 0), dtype=np.int64)
            if field.ftype is float:
                return np.full(n, float(field.default or 0.0), dtype=np.float64)
            return np.array([field.default or ""] * n, dtype=object)

        def merged(fields, cols, old):
            out = {}
            for field in fields:
                base = old.columns[field.name]
                tail = (np.asarray(cols[field.name], dtype=base.dtype)
                        if field.name in cols else default_array(field, count))
                out[field.name] = np.concatenate([base, tail])
            return out

        fields = keyword_cls.FIELDS
        for keyword in self._by_type.get(keyword_cls, ()):
            if keyword.name == name and (include is None
                                         or keyword.source_include is include):
                m = len(keyword.table)
                own = keyword.FIELDS          # a 10-node tet block has n9, n10 besides
                keyword.table = TableBody(own, merged(own, columns, keyword.table), m + count)
                if thickness_columns is not None:
                    tfields = keyword_cls.THICKNESS_FIELDS
                    keyword.thickness = TableBody(
                        tfields, merged(tfields, thickness_columns, keyword.thickness), m + count)
                self._rows_appended(keyword, m)
                return keyword

        table = TableBody.from_columns(fields, columns)
        if thickness_columns is None:
            keyword = keyword_cls(name, table)
        else:
            tfields = keyword_cls.THICKNESS_FIELDS
            thickness_table = TableBody.from_columns(tfields, thickness_columns)
            keyword = keyword_cls(name, table, thickness_table)
        self.add(keyword)
        if include is not None:
            self.move(keyword, include)
        return keyword

    def _append_element_row(self, keyword_cls, row: dict, name: str | None = None) -> Keyword:
        """Append one ``{field: value}`` row to a matching block or create one.

        Generic over the keyword's ``FIELDS`` (unlike :meth:`_add_element`, which
        assumes the ``eid``/``pid``/``n1..n8`` shell/solid layout). Missing fields
        default to 0 and every value is coerced to its field's type.
        """
        from ...core.table import TableBody

        name = name or keyword_cls.keyword
        fields = keyword_cls.FIELDS

        def coerce(field, value):
            if field.ftype is int:
                return int(value)
            if field.ftype is float:
                return float(value)
            return value

        full = {f.name: coerce(f, row.get(f.name, 0)) for f in fields}

        for keyword in self._by_type.get(keyword_cls, ()):
            if keyword.name == name:
                old, m = keyword.table, len(keyword.table)
                keyword.table = TableBody(
                    fields,
                    {f.name: np.append(old.columns[f.name],
                                       np.array([full[f.name]], dtype=old.columns[f.name].dtype))
                     for f in fields},
                    m + 1)
                self._rows_appended(keyword, m)
                return keyword

        table = TableBody.from_columns(fields, {f.name: [full[f.name]] for f in fields})
        keyword = keyword_cls(name, table)
        self.add(keyword)
        return keyword

    def _add_element(self, keyword_cls, eid: int, pid: int, nodes, keep: int,
                     *, name: str | None = None, thickness=None) -> Keyword:
        """Append one element row to a matching block of ``keyword_cls`` or add one.

        ``keep`` is the number of node slots always written (so a shorter
        connectivity is padded by repeating its last node up to ``keep``, then
        zero-filled to the eight ``n1..n8`` columns). ``thickness`` (for the shell
        ``_THICKNESS`` option) is a value or per-node list written to a parallel
        nodal-thickness card; blocks are matched by keyword ``name`` so plain and
        ``_THICKNESS`` shells stay separate.
        """
        from ...core.table import TableBody

        name = name or keyword_cls.keyword
        ids = [int(n) for n in nodes]
        if not ids:
            raise ValueError("an element needs at least one node")
        filled = self._pad_nodes(ids, keep, width=8)

        fields = keyword_cls.FIELDS
        row = {"eid": int(eid), "pid": int(pid)}
        row.update({f"n{i}": filled[i - 1] for i in range(1, 9)})

        thic_row = None
        if thickness is not None:
            values = ([float(thickness)] * 4 if isinstance(thickness, (int, float))
                      else [float(v) for v in thickness])
            values = (values + [values[-1]] * 4)[:4]   # one thickness per quad node
            thic_row = {f"thic{i}": values[i - 1] for i in range(1, 5)}
            thic_row["beta"] = 0.0

        for keyword in self._by_type.get(keyword_cls, ()):
            if keyword.name == name:
                old, m = keyword.table, len(keyword.table)
                own = keyword.FIELDS          # a 10-node tet block has n9, n10 besides
                keyword.table = TableBody(
                    own, {f.name: np.append(old.columns[f.name], row.get(f.name, 0))
                          for f in own}, m + 1)
                if thic_row is not None:
                    tfields, told = keyword_cls.THICKNESS_FIELDS, keyword.thickness
                    keyword.thickness = TableBody(
                        tfields, {f.name: np.append(told.columns[f.name], thic_row[f.name])
                                  for f in tfields}, m + 1)
                self._rows_appended(keyword, m)
                return keyword

        table = TableBody.from_columns(fields, {f.name: [row[f.name]] for f in fields})
        if thic_row is None:
            keyword = keyword_cls(name, table)
        else:
            tfields = keyword_cls.THICKNESS_FIELDS
            thickness_table = TableBody.from_columns(
                tfields, {f.name: [thic_row[f.name]] for f in tfields})
            keyword = keyword_cls(name, table, thickness_table)
        self.add(keyword)
        return keyword

    def set_node_coordinate(self, nid: int, x: float | None = None,
                            y: float | None = None, z: float | None = None) -> None:
        """Set one node's coordinates; ``None`` components are left unchanged.

        Updates the ``*NODE`` row for ``nid`` in place. Raises ``KeyError`` if the
        deck has no such node. E.g. ``deck.set_node_coordinate(5, z=0.0)`` snaps
        node 5 onto the ``z = 0`` plane while keeping its X/Y.
        """
        loc = self.graph._node_loc.get(int(nid))
        if loc is None:
            raise KeyError(f"no node with id {nid}")
        keyword, row = loc
        columns = keyword.table.columns
        for axis, value in (("x", x), ("y", y), ("z", z)):
            if value is not None:
                columns[axis][row] = float(value)

    def _set_element_nodes(self, eid: int, new_nodes, keyword_cls, keep: int) -> None:
        """Rewrite one element's connectivity in place (shared by the setters below)."""
        loc = self.graph._find_element(int(eid), keyword_cls.family())
        if loc is None:
            raise KeyError(f"no {keyword_cls.keyword} element with id {eid}")
        keyword, row = loc
        node_fields = keyword_cls.NODE_FIELDS
        ids = [int(n) for n in new_nodes]
        if not ids:
            raise ValueError("an element needs at least one node")
        filled = self._pad_nodes(ids, keep, width=len(node_fields))
        columns = keyword.table.columns
        for i, name in enumerate(node_fields):
            columns[name][row] = filled[i]
        # No id moved, so the node / element location indices still hold; a set that
        # resolved through this element's nodes (a node set selecting a shell set)
        # cached ids that may not.
        self._graphs_changed("connectivity")

    def move_elements_to_part(self, kind: str, eids, pid: int) -> int:
        """Give the ``kind`` elements ``eids`` to part ``pid`` (their PID field).

        ``kind`` is the element family (``"shell"``, ``"solid"``, ``"beam"``,
        ...): an element's identity is its family and id. The rows stay where
        they are, in their own ``*ELEMENT_*`` block and file; only the PID
        changes, and the graph's part <-> element indices with it. Returns how
        many elements changed part (one already in ``pid`` is no change).

        Raises ``KeyError`` for an id the family does not have, ``ValueError``
        for a part the deck does not define -- checked before anything is
        written, so a refused call leaves the deck as it was. The section is
        not checked: :meth:`part_element_family` says what fits.
        """
        pid = int(pid)
        if self.graph.parts.get(pid) is None:
            raise ValueError(f"the deck has no part {pid}")
        # Distinct: an id given twice is one element, counted once.
        eids = sorted_unique(np.asarray([int(e) for e in np.atleast_1d(eids)],
                                        dtype=np.int64))
        if not eids.size:
            return 0
        blocks, block, row = self.graph._element_loc.locate(kind, eids)
        missing = np.flatnonzero(block < 0)
        if missing.size:
            raise KeyError((kind, int(eids[missing[0]])))
        moved = 0
        for b in sorted_unique(block).tolist():
            keyword = blocks[b]
            column = keyword.table.columns["pid"]
            rows = row[block == b]
            moved += int((column[rows] != pid).sum())
            column[rows] = pid
        if moved:
            # No element moved block or id: the element index stands, the part
            # <-> element ones (and every set resolved through a part) do not.
            self._graphs_changed("part_of")
        return moved

    def add_shells_on_faces(self, pid: int, faces, include=None) -> list[int]:
        """Put a shell of part ``pid`` on each of ``faces``; return the new ids.

        ``faces`` are node-id sequences, three or four corners each in the order
        the shell's normal should follow (a solid's face as seen from outside,
        say). The shells share the face's nodes -- no node is added -- and get
        element ids nothing uses, inside ``include``'s label range when it has
        one, and in a block of ``include`` (:meth:`add_element_shells`). A face
        part ``pid`` has a shell on already (the same corners, any
        order), or one given twice, gets none: calling again adds nothing.

        Raises ``ValueError`` for a part the deck does not define or a face
        that is not three or four distinct nodes, before anything is written.
        The section is not checked: :meth:`part_element_family` says what fits.
        """
        from ...keywords.element import ElementShellKeyword

        pid = int(pid)
        if self.graph.parts.get(pid) is None:
            raise ValueError(f"the deck has no part {pid}")
        wanted, keys = [], set()
        for face in faces:
            nodes = [int(n) for n in face]
            if len(nodes) not in (3, 4) or len(set(nodes)) != len(nodes):
                raise ValueError(f"a face is three or four distinct nodes, not {nodes}")
            key = frozenset(nodes)
            if key not in keys:
                keys.add(key)
                wanted.append((key, nodes))
        have = set()
        for kw, rows in self.graph._part_rows.get(pid, ()):
            if isinstance(kw, ElementShellKeyword):
                for row in kw.rows_connectivity(rows)[:, :4].tolist():
                    have.add(frozenset(n for n in row if n))
        new = [nodes for key, nodes in wanted if key not in have]
        if not new:
            return []
        eids = self.get_new_ids("element", len(new), include)
        self.add_element_shells([(eid, pid, nodes) for eid, nodes in zip(eids, new,
                                                                         strict=True)],
                                include=include)
        return [int(e) for e in eids]

    def set_shell_nodes(self, eid: int, new_nodes) -> None:
        """Set the connectivity of ``*ELEMENT_SHELL`` ``eid`` (3 or 4 nodes) in place.

        A 3-node list is padded to the degenerate-quad form (last node repeated);
        raises ``KeyError`` if the deck has no shell element with that id.
        """
        from ...keywords.element import ElementShellKeyword

        self._set_element_nodes(eid, new_nodes, ElementShellKeyword, keep=4)

    def set_solid_nodes(self, eid: int, new_nodes) -> None:
        """Set the connectivity of ``*ELEMENT_SOLID`` ``eid`` (4-8 nodes) in place.

        Fewer than eight nodes are padded to the degenerate-hex form (last node
        repeated); raises ``KeyError`` if there is no solid element with that id.
        """
        from ...keywords.element import ElementSolidKeyword

        self._set_element_nodes(eid, new_nodes, ElementSolidKeyword, keep=8)

    def set_discrete_nodes(self, eid: int, new_nodes) -> None:
        """Set the two nodes of ``*ELEMENT_DISCRETE`` ``eid`` in place.

        ``new_nodes`` is ``[n1, n2]`` (``n2`` may be omitted for a ground
        connection); raises ``KeyError`` if there is no discrete element with that id.
        """
        from ...keywords.element import ElementDiscreteKeyword

        self._set_element_nodes(eid, new_nodes, ElementDiscreteKeyword, keep=1)

    def add_node(self, nid: int, co, *, tc: int = 0, rc: int = 0) -> Keyword:
        """Add a single ``*NODE`` at coordinate ``co = [x, y, z]``.

        The node is appended to the deck's existing ``*NODE`` block if it has
        one, otherwise a new ``*NODE`` is created. Returns the ``*NODE`` keyword.

        Adding many? Use :meth:`add_nodes` -- this one regrows the block's
        columns on every call, so a loop over it is quadratic in the row count.
        """
        return self.add_nodes({nid: co}, tc=tc, rc=rc)

    def add_nodes(self, nodes, *, tc: int = 0, rc: int = 0, include=None) -> Keyword:
        """Add several ``*NODE`` rows from a ``{nid: [x, y, z]}`` mapping.

        Appends to the deck's existing ``*NODE`` block if it has one, otherwise
        creates a new ``*NODE``. ``tc`` / ``rc`` set the translational /
        rotational constraint code for all the added nodes. Returns the ``*NODE``
        keyword the rows were added to.

        ``include`` (an include file or its name) keeps the nodes in that file:
        they are appended to a ``*NODE`` block of the file, or a new one is made
        there. Without it, the deck's first block takes them, whichever file
        that is in. The coordinates are the assembled model's in either case.

        Callers that already hold ``nid`` / ``x`` / ``y`` / ``z`` as numpy
        arrays (e.g. built from another deck's own node columns) should use
        :meth:`_append_node_columns` instead -- it skips the dict-of-tuples
        this method builds arrays from, which for millions of nodes is both a
        real time and memory cost.
        """
        items = list(nodes.items()) if hasattr(nodes, "items") else list(nodes)
        if not items:
            raise ValueError("add_nodes: no nodes given")
        coords = np.asarray([co for _, co in items], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("each node coordinate must be [x, y, z]")
        nid = np.asarray([int(n) for n, _ in items], dtype=np.int64)
        return self._append_node_columns(nid, coords[:, 0], coords[:, 1], coords[:, 2],
                                         tc=tc, rc=rc, include=include)

    def _append_node_columns(self, nid: np.ndarray, x: np.ndarray, y: np.ndarray,
                             z: np.ndarray, *, tc: int = 0, rc: int = 0,
                             include=None) -> Keyword:
        """Append ``*NODE`` rows straight from numpy columns; return the block.

        Same merge-into-the-existing-``*NODE``-block behaviour as
        :meth:`add_nodes`, for callers that already have vectorised
        ``nid``/``x``/``y``/``z`` arrays and want to skip the dict-of-tuples
        round trip ``add_nodes`` would otherwise build them back out of.
        """
        from ...core.table import TableBody
        from ...keywords.node import NodeKeyword
        from ..labels import _resolve_include

        include = _resolve_include(self, include)
        n = len(nid)
        new_cols = {
            "nid": np.asarray(nid, dtype=np.int64),
            "x": np.asarray(x, dtype=np.float64),
            "y": np.asarray(y, dtype=np.float64),
            "z": np.asarray(z, dtype=np.float64),
            "tc": np.full(n, int(tc), dtype=np.int64),
            "rc": np.full(n, int(rc), dtype=np.int64),
        }

        for keyword in self.keywords:
            if isinstance(keyword, NodeKeyword) and (include is None
                                                     or keyword.source_include is include):
                old, m = keyword.table, len(keyword.table)
                merged = {
                    name: np.concatenate([old.columns.get(
                        name, np.zeros(m, dtype=col.dtype)), col])
                    for name, col in new_cols.items()
                }
                keyword.table = TableBody.from_columns(NodeKeyword.FIELDS, merged)
                # the untransformed snapshot of an *INCLUDE_TRANSFORM file is of
                # the rows it had: the grown block is written back through the
                # inverse transform instead
                keyword.original_coords = None
                self._rows_appended(keyword, m)
                return keyword

        keyword = NodeKeyword("*NODE", TableBody.from_columns(NodeKeyword.FIELDS, new_cols))
        self.add(keyword)
        if include is not None:
            self.move(keyword, include)
        return keyword

    @property
    def geometry(self):
        """A :class:`~HBMToolbox.DynaParser.model.geometry.Geometry` helper over this deck."""
        from ..geometry import Geometry

        return Geometry(self)

    def translate(self, offset, node_ids=None) -> None:
        """Translate nodes by ``offset`` (shorthand for ``deck.geometry.translate``)."""
        self.geometry.translate(offset, node_ids)

    def scale(self, factor, center=(0.0, 0.0, 0.0), node_ids=None) -> None:
        """Scale nodes about ``center`` (shorthand for ``deck.geometry.scale``)."""
        self.geometry.scale(factor, center, node_ids)

    def rotate(self, angle=None, axis=None, matrix=None, center=(0.0, 0.0, 0.0),
               node_ids=None) -> None:
        """Rotate nodes about ``center`` (shorthand for ``deck.geometry.rotate``)."""
        self.geometry.rotate(angle, axis, matrix, center, node_ids)

    def transform(self, matrix, node_ids=None) -> None:
        """Apply a 4x4 affine to nodes (shorthand for ``deck.geometry.transform``)."""
        self.geometry.transform(matrix, node_ids)

    def mirror(self, axis: str, plane: float = 0.0, node_ids=None,
               keep_original: bool = False, id_offset: int | None = None,
               merge_tol: float = 1e-6) -> None:
        """Mirror nodes across a plane, flipping shell/solid winding.

        Shorthand for ``deck.geometry.mirror``. Reflects node coordinates about
        ``<axis> = plane`` and reverses the reflected elements' connectivity so
        normals / Jacobians stay valid. ``keep_original=False`` (default) mirrors
        in place; ``keep_original=True`` keeps the originals and appends a reflected
        duplicate with ids offset by ``id_offset`` -- without one, new ids from
        the label range of the file they go into, else +100 000 000 (a symmetric
        mesh; nodes within ``merge_tol`` of the plane are shared, not duplicated). This mirrors
        geometry only -- it does not duplicate sets, contacts or part cards.
        """
        self.geometry.mirror(axis, plane, node_ids, keep_original, id_offset,
                             merge_tol)
