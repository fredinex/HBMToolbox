"""The ``*NODE`` and ``*NODE_THICKNESS`` keywords.

``*NODE`` card: ``NID`` (I8), ``X``/``Y``/``Z`` (F16 each), ``TC``/``RC`` (I8
each). Nodes are stored columnar (a :class:`~HBMToolbox.DynaParser.core.table.TableBody`);
the coordinates are exposed as an ``(N, 3)`` numpy array for vectorised geometry.
The trailing constraint fields are omitted on write when every node leaves them
zero (the common case), matching typical LS-DYNA output.

``*NODE_THICKNESS`` (+ ``_SET`` / ``_GENERATE``) overrides nodal shell thickness;
its card (``ID1, THK, ID2, INC``) is stored the same columnar way.
"""

from __future__ import annotations

import numpy as np

from ..core.card import Card
from ..core.field import Field
from ..core.keyword import Keyword
from ..core.registry import register
from ..core.table import TableBody


@register
class NodeKeyword(Keyword):
    """``*NODE`` -- nodal coordinates and constraints.

    Examples
    --------
    >>> kw = NodeKeyword.from_block("*NODE", "*NODE",
    ...     ["       1             0.0             1.0             2.0"])
    >>> kw.ids.tolist()
    [1]
    >>> kw.coordinates.tolist()
    [[0.0, 1.0, 2.0]]
    """

    keyword = "*NODE"
    GROUPABLE = True
    ACCEPTS_RAW = True  # *NODE is bulk: read_block takes the raw block bytes (Rust path)
    LIST_TRUNCATES_ON_BLANK = True  # one node per line; a blank truncates the list
    FIELDS = [
        Field("nid", int, 8),
        Field("x", float, 16),
        Field("y", float, 16),
        Field("z", float, 16),
        Field("tc", int, 8),
        Field("rc", int, 8),
    ]

    def __init__(self, name: str, table: TableBody) -> None:
        super().__init__(name)
        self.table = table
        #: Untransformed coordinates ``(N, 3)`` when this block sits in an
        #: ``*INCLUDE_TRANSFORM`` child (``table`` then holds the transformed
        #: coordinates); ``None`` when no transform applies *or* the coordinates
        #: have been edited since (see :meth:`set_coordinates`), which makes the
        #: snapshot stale.
        self.original_coords = None
        #: The 4x4 affine an ``*INCLUDE_TRANSFORM`` applied to this block, kept so
        #: the untransformed position can be re-derived after an edit; ``None``
        #: when no transform applies.
        self.transform_matrix = None

    @classmethod
    def from_block(cls, keyword_line: str, name: str, body_lines: list[str]) -> NodeKeyword:
        return cls(name, TableBody.parse(cls.FIELDS, body_lines))

    @classmethod
    def from_arrays(cls, ids, coords, *, tc: int = 0, rc: int = 0,
                    name: str = "*NODE") -> NodeKeyword:
        """Build a ``*NODE`` block from an id array and an ``(N, 3)`` coordinate array.

        ``ids`` is any sequence of node ids; ``coords`` is an ``(N, 3)`` array of
        ``[x, y, z]`` rows. ``tc`` / ``rc`` set the translational / rotational
        constraint code applied to every node. A convenience constructor for
        decks built from scratch, so callers need not assemble the columnar
        :class:`~HBMToolbox.DynaParser.core.table.TableBody` by hand.

        Examples
        --------
        >>> kw = NodeKeyword.from_arrays([1, 2], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        >>> kw.ids.tolist()
        [1, 2]
        >>> kw.coordinates.tolist()
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        """
        ids = np.asarray(ids, dtype=np.int64)
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"coords must have shape (N, 3), got {coords.shape}")
        if len(ids) != len(coords):
            raise ValueError(
                f"ids and coords must be the same length, got {len(ids)} and {len(coords)}")
        n = len(ids)
        table = TableBody.from_columns(cls.FIELDS, {
            "nid": ids,
            "x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2],
            "tc": np.full(n, int(tc), dtype=np.int64),
            "rc": np.full(n, int(rc), dtype=np.int64),
        })
        return cls(name, table)

    @property
    def ids(self) -> np.ndarray:
        """The node ids as an ``(N,)`` int array."""
        return self.table.column("nid")

    @property
    def coordinates(self) -> np.ndarray:
        """The nodal coordinates as an ``(N, 3)`` float64 array (a copy)."""
        cols = self.table.columns
        return np.column_stack([cols["x"], cols["y"], cols["z"]])

    def set_coordinates(self, xyz: np.ndarray) -> None:
        """Write an ``(N, 3)`` coordinate array back into the X/Y/Z columns.

        Any :attr:`original_coords` snapshot is dropped: it recorded where these
        nodes sat *before* an ``*INCLUDE_TRANSFORM`` was applied, and once the
        coordinates move it no longer describes them. :meth:`write_original`
        then re-derives the untransformed position by inverting
        :attr:`transform_matrix` instead of replaying a stale snapshot (which
        silently wrote the pre-edit model back over an edited include file).
        """
        self._set_coordinates(xyz)
        self.original_coords = None

    def adopt_frame(self, matrix) -> None:
        """Belong to a file whose ``*INCLUDE_TRANSFORM`` geometry is ``matrix``.

        The coordinates stay where they are in the model -- that is what a
        move between files must not change -- and what changes is how they
        are written back: :attr:`transform_matrix` becomes the new file's
        (``None`` for an untransformed one) and the :attr:`original_coords`
        snapshot, which recorded the *old* file's numbers, is dropped. Kept, a
        node moved out of a transformed include was written with its old
        file's untransformed coordinates (x=10 came back as x=0), and one
        added to a transformed include with none at all, so reading it back
        transformed it a second time.
        """
        self.transform_matrix = None if matrix is None else np.asarray(matrix)
        self.original_coords = None

    def _set_coordinates(self, xyz: np.ndarray) -> None:
        """Write the X/Y/Z columns *without* invalidating the snapshot.

        For the two callers that move the coordinates between the transformed
        and untransformed space rather than editing the model: applying an
        ``*INCLUDE_TRANSFORM`` and :meth:`write_original`'s temporary swap.
        """
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.shape != (len(self.table), 3):
            raise ValueError(f"expected shape {(len(self.table), 3)}, got {xyz.shape}")
        self.table.columns["x"] = xyz[:, 0].copy()
        self.table.columns["y"] = xyz[:, 1].copy()
        self.table.columns["z"] = xyz[:, 2].copy()

    def _write_fields(self) -> list:
        """The columns this block writes: TC/RC are dropped when all zero."""
        tc, rc = self.table.column("tc"), self.table.column("rc")
        return self.FIELDS if (tc.any() or rc.any()) else self.FIELDS[:4]

    def write(self) -> list[str]:
        if len(self.table) == 0:
            return [self.name]
        return [self.name, *self.table.write(self._write_fields())]

    def write_body_text(self) -> str | None:
        """This block's cards as one string, for the writer's bulk path.

        ``None`` means "no fast path here" -- the writer then renders the block
        line by line as usual. See :meth:`TableBody.write_text`.
        """
        if len(self.table) == 0:
            return None
        return self.table.write_text(self._write_fields())

    def untransformed_coordinates(self) -> np.ndarray | None:
        """The coordinates as they belong in this block's own file, or ``None``.

        ``None`` when no ``*INCLUDE_TRANSFORM`` applies, in which case the stored
        coordinates already are the file's own. Otherwise the untransformed
        position, taken from :attr:`original_coords` when that snapshot is still
        valid -- so an unedited block round-trips byte-for-byte -- and otherwise
        re-derived as ``inv(transform_matrix) @ current``, which is what keeps an
        *edited* include file saving the edit rather than the snapshot.
        """
        if self.original_coords is not None and len(self.original_coords) == len(self.table):
            return self.original_coords
        # (a snapshot of another row count is of the block before rows were
        # added or removed: it describes nothing any more)
        if self.transform_matrix is None:
            return None
        try:
            inverse = np.linalg.inv(self.transform_matrix)
        except np.linalg.LinAlgError as exc:      # a degenerate SCALE, say
            raise ValueError(
                f"{self.name}: the *INCLUDE_TRANSFORM geometry transform is not "
                "invertible, so the untransformed coordinates cannot be recovered "
                "for a per-file write") from exc
        current = self.coordinates
        homogeneous = np.column_stack([current, np.ones(len(current))])
        return (homogeneous @ inverse.T)[:, :3]

    def write_original_differs(self) -> bool:
        """True when an ``*INCLUDE_TRANSFORM`` applies, snapshot or not."""
        return self.original_coords is not None or self.transform_matrix is not None

    def write_original(self) -> list[str]:
        """Like :meth:`write` but emits the untransformed coordinates when this
        block was transformed by an ``*INCLUDE_TRANSFORM`` (else identical)."""
        original = self.untransformed_coordinates()
        if original is None:
            return self.write()
        transformed = self.coordinates
        self._set_coordinates(original)
        try:
            return self.write()
        finally:
            self._set_coordinates(transformed)


@register
class NodeThicknessKeyword(Keyword):
    """``*NODE_THICKNESS`` (+ ``_SET`` / ``_GENERATE``) -- nodal thickness override.

    One ``ID1, THK, ID2, INC`` card per row overrides the thickness otherwise taken
    from ``*SECTION_SHELL`` / ``*PART_COMPOSITE`` / ``*ELEMENT_SHELL_THICKNESS``.
    With ``_SET`` the ids are node-set ids; with ``_GENERATE`` a linear thickness
    distribution is generated from a start (``ID1``) to an end (``ID2``) node/set in
    steps of ``INC`` (``THK`` is then ignored). The trailing ``ID2`` / ``INC``
    columns are dropped on write when unused (the non-``_GENERATE`` case).

    Examples
    --------
    >>> kw = NodeThicknessKeyword.from_block("*NODE_THICKNESS", "*NODE_THICKNESS",
    ...     ["       100       2.0"])
    >>> kw.table.column("id1").tolist(), kw.table.column("thk").tolist()
    ([100], [2.0])
    >>> kw.write()
    ['*NODE_THICKNESS', '       100       2.0']
    """
    #: A later row overrides an earlier one: order counts.
    compare_collections = {"table": "sequence"}

    keyword = "*NODE_THICKNESS"
    aliases = ["*NODE_THICKNESS_SET", "*NODE_THICKNESS_GENERATE",
               "*NODE_THICKNESS_SET_GENERATE"]
    FIELDS = [
        Field("id1", int, 10),
        Field("thk", float, 10),
        Field("id2", int, 10),
        Field("inc", int, 10),
    ]
    MIN_KEEP = 2                                          # id1, thk

    def __init__(self, name: str, table: TableBody) -> None:
        super().__init__(name)
        self.table = table

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        return cls(name, TableBody.parse(cls.FIELDS, body_lines))

    @property
    def is_set(self) -> bool:
        """True for the ``_SET`` option (``ID1`` / ``ID2`` are node-set ids)."""
        return "_SET" in self.name.upper()

    @property
    def is_generate(self) -> bool:
        """True for the ``_GENERATE`` option (linear distribution ``ID1``->``ID2``)."""
        return "_GENERATE" in self.name.upper()

    def write(self) -> list[str]:
        end = len(self.FIELDS)
        while end > self.MIN_KEEP:
            col = self.table.column(self.FIELDS[end - 1].name)
            if col.dtype != object and not col.any():
                end -= 1
            else:
                break
        return [self.name, *self.table.write(self.FIELDS[:end])]


_NODE_TRANSFORM_CARD = Card(
    Field("trsid", int, 10), Field("nsid", int, 10), Field("immed", int, 10))


@register
class NodeTransformKeyword(Keyword):
    """``*NODE_TRANSFORM`` -- transform a node set via a ``*DEFINE_TRANSFORMATION``.

    A variable-length list of ``(TRSID, NSID, IMMED)`` cards, read up to the next
    keyword: ``TRSID`` is a ``*DEFINE_TRANSFORMATION`` id, ``NSID`` a ``*SET_NODE``
    id, and ``IMMED`` an optional flag (0 = transform after all input is read,
    1 = immediately). Stored as :attr:`entries`, one ``(trsid, nsid, immed)``
    tuple per card; ``immed`` is ``None`` when the field was left blank, so the
    card round-trips whether or not it was written.

    Examples
    --------
    >>> kw = NodeTransformKeyword.from_block("*NODE_TRANSFORM", "*NODE_TRANSFORM",
    ...     ["         3         7"])
    >>> kw.entries
    [(3, 7, None)]
    """
    #: The transformations are applied in the order written.
    compare_collections = {"entries": "sequence"}

    keyword = "*NODE_TRANSFORM"
    CARD = _NODE_TRANSFORM_CARD

    def __init__(self, name: str, entries) -> None:
        super().__init__(name)
        self.entries = [tuple(entry) for entry in entries]

    @classmethod
    def from_block(cls, keyword_line, name, body_lines):
        entries = []
        for line in body_lines:
            if not line.strip() or line.lstrip().startswith("$"):
                continue
            values = cls.CARD.parse(line)
            entries.append((values.get("trsid"), values.get("nsid"), values.get("immed")))
        return cls(name, entries)

    def write(self) -> list[str]:
        lines = [self.name]
        for trsid, nsid, immed in self.entries:
            lines.append(self.CARD.format(
                {"trsid": trsid, "nsid": nsid, "immed": immed}))
        return lines
