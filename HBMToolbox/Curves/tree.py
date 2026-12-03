"""The structure of a binout, as a tree that is read when it is opened.

A binout is a directory tree: *branches* (``glstat``, ``rcforc``, ``elout``),
some of them split once more into sub-branches (``elout/solid``), each holding
*result variables* (``x_force``), which hold one value per *entity* (a node, a
contact, an element id) per output state. :class:`BinoutTree` offers that as
four levels -- group or branch, variable, component -- and builds a level only
when it is asked for, from the symbol table the file already carries: no result
variable is read to find out what it is. ::

    tree = BinoutTree.open("run42/binout0000")      # the whole family
    for node in tree.children(tree.root):           # glstat, rcforc, ...
        ...
    time, y = tree.read_curve(("rcforc", "x_force"), entity=0)

Nothing here imports a window toolkit, and a tree can be used from a worker
thread: the structure it builds is cached under a lock, and the reads go
through :class:`~HBMToolbox.Tools.binout.Binout`, which several threads may
share (``tests/test_binout.py``).

What is hidden from the result list: a branch's metadata (everything in its
``metadata`` directory), ``time``, ``ids`` and the other names that label
entities rather than measure them (:data:`HIDDEN`, anything ending in ``ids``),
and every variable that is text.

**Entity names.** The ids come from the first state's ``ids``. A binout is
believed to carry ``legend`` and ``legend_ids`` in a branch's metadata as well
-- a title for each id -- but that was not checked against a file LS-DYNA
wrote, so it is used when it parses (:func:`parse_legend`) and ignored when it
does not or is not there; the ids alone label the entities then. ``rcforc``
labels its ids ``s`` / ``m`` by the ``side`` variable, as
:meth:`Binout.as_df <HBMToolbox.Tools.binout.Binout.as_df>` does.

**Principal values.** A branch with the six components of a tensor (``sig_xx``,
``sig_yy``, ``sig_zz``, ``sig_xy``, ``sig_yz``, ``sig_zx``; the same for ``eps_`` and for
the ``lower_`` / ``upper_`` surfaces of shells) shows three more variables, its
eigenvalues ``sig_principal_1`` >= ``sig_principal_2`` >= ``sig_principal_3``
(:data:`PRINCIPAL`). They are not in the file: a read of one reads the six components
of just the entities asked for and solves the 3x3 eigenvalue problem in closed form
(:func:`principal_values`). The shear components are taken as the tensor's own
off-diagonals, as LS-DYNA writes them to ``elout``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from HBMToolbox.Tools.binout import Binout, expand_family

#: Node kinds, top to bottom.
GROUP = "group"
BRANCH = "branch"
VARIABLE = "variable"
COMPONENT = "component"

#: Names that describe the entities or the run rather than measure them.
HIDDEN = frozenset({
    "title", "date", "version", "time", "ids", "id", "legend", "legend_ids",
    "side", "metadata", "revision", "pid", "mid",
})

#: Variable data types of the file that are numbers (LSDA ``I2`` ... ``R8``).
_NUMERIC = frozenset(range(2, 11))

#: The most nodes :meth:`BinoutTree.matching` returns.
MATCH_LIMIT = 2000

#: The components of a symmetric tensor, in the order :func:`principal_values` takes them.
TENSOR_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx")
#: The names of a tensor's eigenvalues after its stem (``sig_principal_1``), largest first.
PRINCIPAL = ("principal_1", "principal_2", "principal_3")
#: The most values (states x entities x 3) of principal values kept for the next read: the
#: three of one selection are read one after the other, and share one solve.
_PRINCIPAL_CACHE_VALUES = 1 << 22


def principal_values(xx, yy, zz, xy, yz, zx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The eigenvalues of the symmetric tensors with these six component arrays (of one
    shape), largest first: ``(first, second, third)``. Closed form (Cardano), elementwise;
    a NaN in a component gives NaN there. ::

        >>> import numpy as np
        >>> xx, yy, zz, xy, yz, zx = np.array([[1.], [2.], [3.], [0.], [0.], [0.]])
        >>> [round(float(v[0]), 9) for v in principal_values(xx, yy, zz, xy, yz, zx)]
        [3.0, 2.0, 1.0]
    """
    from HBMToolbox.InjuryExtractor.criteria import principal_extremes_from_components

    comps = [np.asarray(c, dtype=float) for c in (xx, yy, zz, xy, yz, zx)]
    first, third = principal_extremes_from_components(*comps)
    with np.errstate(invalid="ignore", over="ignore"):
        second = comps[0] + comps[1] + comps[2] - first - third   # the trace is their sum
    # rounding can push the middle one a hair past an outer one
    second = np.minimum(np.maximum(second, third), first)
    return first, second, third


def _principal_variables(variables: dict[str, int]) -> dict[str, tuple[str, int]]:
    """``{name: (stem, k)}`` of the principal values a branch with *variables* gets: one
    triple per stem whose six :data:`TENSOR_COMPONENTS` are all there, of one length."""
    out: dict[str, tuple[str, int]] = {}
    for name in sorted(variables):
        if not name.endswith("_xx"):
            continue
        stem = name[:-3]
        lengths = {variables.get(f"{stem}_{c}") for c in TENSOR_COMPONENTS}
        if None in lengths or len(lengths) != 1:
            continue
        for k, suffix in enumerate(PRINCIPAL):
            derived = f"{stem}_{suffix}"
            if derived not in variables:
                out[derived] = (stem, k)
    return out


@dataclass(frozen=True)
class Node:
    """One row of the tree.

    ``path`` is the binout path (``("elout", "solid", "x")``); ``entity`` the
    column of a component (an index into the branch's ids, which is not the
    id: ``rcforc`` holds one id twice, for its two sides), ``None`` for a
    variable with no entities.
    """

    kind: str
    label: str
    path: tuple[str, ...]
    entity: int | None = None
    #: Components below a variable; children of a group / branch are counted
    #: only when asked for.
    components: int = 0

    @property
    def is_curve(self) -> bool:
        """Whether the node is one curve: a variable that has at most one
        entity, or a component."""
        return self.kind == COMPONENT or (self.kind == VARIABLE and self.components <= 1)

    @property
    def expandable(self) -> bool:
        return self.kind in (GROUP, BRANCH) or (self.kind == VARIABLE and self.components > 1)

    @property
    def result_name(self) -> str:
        """The variable's name: the last element of a variable or component path."""
        return self.path[-1] if self.path else ""

    @property
    def branch(self) -> tuple[str, ...]:
        """The branch path (without the variable), of any node below one."""
        return self.path if self.kind in (GROUP, BRANCH) else self.path[:-1]


def parse_legend(text: str, ids, legend_ids=None) -> dict[int, str]:
    """``{id: title}`` from a branch's ``legend`` text, or ``{}`` if it does not parse.

    The layout was not verified against a file LS-DYNA wrote, so two are
    tried: one title per line, or titles of one fixed width written one after
    the other. They are taken to belong to ``legend_ids`` if there are some, to
    *ids* otherwise, and only when their count is the count of those.
    """
    if not isinstance(text, str):
        return {}
    try:
        keys = [int(i) for i in (legend_ids if legend_ids is not None else ids)]
        text = str(text).replace("\x00", "")
        n = len(keys)
        if n == 0 or not text.strip():
            return {}
        lines = text.splitlines()
        if len(lines) == n:
            titles = lines
        elif len(text) % n == 0 and len(text) >= n:
            width = len(text) // n
            titles = [text[i * width:(i + 1) * width] for i in range(n)]
        else:
            return {}
        return {key: t.strip() for key, t in zip(keys, titles, strict=True) if t.strip()}
    except (TypeError, ValueError):
        return {}


class _Branch:
    """What is known about one branch: its variables and its entities."""

    def __init__(self, variables: dict[str, int], ids: np.ndarray | None,
                 sides: np.ndarray | None, titles: dict[int, str],
                 derived: dict[str, tuple[str, int]] | None = None) -> None:
        self.variables = variables          # name -> entries per state, derived ones too
        self.derived = derived or {}        # name -> (tensor stem, eigenvalue index)
        self.ids = ids
        self.sides = sides
        self.titles = titles
        self._labels: list[str] | None = None
        self._keys: dict[int, tuple[list[str], dict[str, int]]] = {}

    @property
    def n_ids(self) -> int:
        return 0 if self.ids is None else len(self.ids)

    def labels(self, count: int) -> list[str]:
        """The component names of a variable with *count* entries."""
        if self._labels is None:
            self._labels = self._make_labels()
        if count == len(self._labels):
            return self._labels
        return [f"#{i}" for i in range(count)]      # entries that are not one per id

    def keys(self, count: int) -> list[str]:
        """What names each entity of a variable with *count* entries without its
        position: its id (and ``s`` / ``m`` side), ``#i`` when entries are not one per id.
        Built once per count (the list is shared: do not change it)."""
        return self._keys_of(count)[0]

    def key_index(self, count: int) -> dict[str, int]:
        """``{key: column}`` of :meth:`keys` (the first column of a key that repeats)."""
        return self._keys_of(count)[1]

    def _keys_of(self, count: int) -> tuple[list[str], dict[str, int]]:
        cached = self._keys.get(count)
        if cached is None:
            ids = self.ids
            if ids is None or count != len(ids):
                keys = [f"#{i}" for i in range(count)]
            else:
                sides = (self.sides if self.sides is not None and len(self.sides) == len(ids)
                         else None)
                keys = [str(int(e)) + ("" if sides is None else "m" if sides[i] else "s")
                        for i, e in enumerate(ids)]
            index: dict[str, int] = {}
            for i, key in enumerate(keys):
                index.setdefault(key, i)
            cached = self._keys[count] = (keys, index)
        return cached

    def _make_labels(self) -> list[str]:
        out = []
        for i, entity in enumerate(self.ids if self.ids is not None else []):
            name = str(int(entity))
            if self.sides is not None and len(self.sides) == len(self.ids):
                name += "m" if self.sides[i] else "s"
            title = self.titles.get(int(entity))
            out.append(f"{name} {title}" if title else name)
        return out


class CurveSource(Protocol):
    """What the window needs of a file it shows as a tree: a binout's
    :class:`BinoutTree` and a CSV's :class:`~HBMToolbox.Curves.csvfile.CsvTree`."""

    path: str
    root: Node
    name: str
    x_name: str
    bulk_noun: str
    #: ``"simulation"`` or ``"test"``: what curves read from it are, unless the user says
    #: otherwise (a binout is a simulation, a CSV file a test).
    default_kind: str

    def close(self) -> None: ...
    def children(self, node: Node, text: str = "") -> list[Node]: ...
    def matching(self, text: str) -> tuple[list[Node], bool]: ...
    def entity_label(self, path: tuple[str, ...], entity: int | None) -> str: ...
    def entity_key(self, path: tuple[str, ...], entity: int | None) -> str | None: ...
    def find_entity(self, path: tuple[str, ...], key: str | None) -> int | None: ...
    def find_same(self, path: tuple[str, ...], key: str | None
                  ) -> tuple[tuple[str, ...], int | None] | None: ...
    def read_curve(self, path: tuple[str, ...], entity: int | None = None
                   ) -> tuple[np.ndarray, np.ndarray]: ...
    def read_all(self, path: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]: ...
    def bulk(self, node: Node): ...


class BinoutTree:
    """One opened binout (or family of files) as a lazily built tree.

    The window uses a source through ``open``, ``close``, ``path``, ``name``,
    ``root``, ``children``, ``matching``, ``read_curve``, ``entity_label``,
    ``x_name``, ``bulk_noun`` and :meth:`bulk` only, so
    :class:`~HBMToolbox.Curves.csvfile.CsvTree` stands in for it.
    """

    #: What "all" of a node's curves are called in the window's menu.
    bulk_noun = "curves"
    #: The name of the x axis; a binout's is the sheet's own ``time``.
    x_name = ""
    default_kind = "simulation"

    def __init__(self, binout: Binout, path: str = "") -> None:
        self.binout = binout
        self.path = path
        self._lock = threading.RLock()
        self._branches: dict[tuple[str, ...], _Branch] = {}
        self._kinds: dict[tuple[str, ...], str] = {}
        self._matches: dict[str, tuple[list[Node], bool]] = {}
        self._principal_cache: tuple | None = None
        self.root = Node(GROUP, self.name, ())

    @classmethod
    def open(cls, path: str | Path) -> BinoutTree:
        """Open *path*; one member of a split family opens all of it."""
        path = str(path)
        return cls(Binout(expand_family(path)), path)

    def close(self) -> None:
        self.binout.close()

    def __enter__(self) -> BinoutTree:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def name(self) -> str:
        """The run's name: its directory for a file called ``binout...``, else
        the file's own."""
        p = Path(self.path)
        if p.name.lower().startswith("binout") and p.parent.name:
            return p.parent.name
        return p.stem or p.name

    # -- the structure -------------------------------------------------------

    def _symbol(self, path: tuple[str, ...]):
        symbol = self.binout.lsda_root
        for name in path:
            symbol = symbol.children.get(name)
            if symbol is None:
                raise KeyError("/".join(path))
        return symbol

    @staticmethod
    def _is_branch(symbol) -> bool:
        """A directory of output states (it has metadata, or states holding variables)."""
        if "metadata" in symbol.children:
            return True
        for child in symbol.children.values():
            if child.type == 0:
                return any(v.type != 0 for v in child.children.values())
        return False

    def kind_of(self, path: tuple[str, ...]) -> str:
        """``"branch"`` or ``"group"`` for the directory at *path*."""
        with self._lock:
            kind = self._kinds.get(path)
            if kind is None:
                kind = BRANCH if self._is_branch(self._symbol(path)) else GROUP
                self._kinds[path] = kind
            return kind

    def children(self, node: Node, text: str = "") -> list[Node]:
        """The rows below *node*; with *text*, only those leading to a match
        (see :meth:`matching`)."""
        if node.kind in (GROUP, BRANCH):
            if node.kind == BRANCH:
                nodes = self._variables(node.path)
            else:
                nodes = self._directories(node.path)
        elif node.kind == VARIABLE:
            nodes = self._components(node)
        else:
            return []
        if text.strip():
            hits, _truncated = self.matching(text)
            nodes = [n for n in nodes if any(_leads_to(n, h) for h in hits)]
            if node.kind == VARIABLE:
                nodes = nodes[:MATCH_LIMIT]
        return nodes

    def _directories(self, path: tuple[str, ...]) -> list[Node]:
        out = []
        directories = {name: symbol for name, symbol in self._symbol(path).children.items()
                       if symbol.type == 0 and name != "metadata"}
        for name, _symbol in sorted(directories.items(), key=lambda item: str(item[0])):
            sub = (*path, name)
            kind = self.kind_of(sub)
            out.append(Node(kind, name, sub))
        return out

    def branch_info(self, path: tuple[str, ...]) -> _Branch:
        """The variables, ids and legend of the branch at *path* (cached)."""
        with self._lock:
            info = self._branches.get(path)
            if info is None:
                info = self._build_branch(path)
                self._branches[path] = info
            return info

    def _build_branch(self, path: tuple[str, ...]) -> _Branch:
        symbol = self._symbol(path)
        meta = symbol.children.get("metadata")
        meta_names = {n.decode("utf-8", "replace") if isinstance(n, bytes) else str(n)
                      for n in meta.children} if meta else set()
        variables: dict[str, int] = {}
        first_ids = None
        first_side = None
        states = [s for name, s in symbol.children.items() if name != "metadata" and s.type == 0]
        for state in states:
            for raw, var in state.children.items():
                name = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                if var.type == 0:
                    continue
                if name == "ids" and first_ids is None:
                    first_ids = state
                if name == "side" and first_side is None:
                    first_side = state
                if name in variables or name in HIDDEN or name.endswith("ids"):
                    continue
                if var.type in _NUMERIC and name not in meta_names:
                    variables[name] = int(var.length)
        ids = self._first("ids", path, meta_names, first_ids)
        sides = self._first("side", path, meta_names, first_side) if ids is not None else None
        titles = self._titles(path, meta_names, ids)
        derived = _principal_variables(variables)
        for name, (stem, _k) in derived.items():
            variables[name] = variables[f"{stem}_xx"]
        return _Branch(variables, ids, sides, titles, derived)

    def _first(self, name: str, path, meta_names, state_with) -> np.ndarray | None:
        try:
            if name in meta_names or state_with is not None:
                data = self.binout.read_first(*path, name)
                return np.asarray(data).ravel()
        except Exception:                        # noqa: BLE001 -- a label is never worth a failure
            return None
        return None

    def _titles(self, path, meta_names, ids) -> dict[int, str]:
        if ids is None or "legend" not in meta_names:
            return {}
        try:
            text = self.binout.read(*path, "legend")
            legend_ids = None
            if "legend_ids" in meta_names:
                legend_ids = np.asarray(self.binout.read(*path, "legend_ids")).ravel()
            if not isinstance(text, str):
                return {}
            return parse_legend(text, ids, legend_ids)
        except Exception:                        # noqa: BLE001
            return {}

    def _variables(self, path: tuple[str, ...]) -> list[Node]:
        info = self.branch_info(path)
        out = []
        for name, length in sorted(info.variables.items()):
            if length < 1:
                continue
            if length == 1:
                # one entity (or none): the variable is the curve
                out.append(Node(VARIABLE, name, (*path, name),
                                entity=0 if info.n_ids == 1 else None, components=1))
            else:
                out.append(Node(VARIABLE, name, (*path, name), components=length))
        return out

    def _components(self, node: Node) -> list[Node]:
        info = self.branch_info(node.branch)
        labels = info.labels(node.components)
        return [Node(COMPONENT, label, node.path, entity=i) for i, label in enumerate(labels)]

    def entity_label(self, path: tuple[str, ...], entity: int | None) -> str:
        """The name of entity *entity* of variable *path* (``""`` for none)."""
        if entity is None:
            return ""
        info = self.branch_info(tuple(path[:-1]))
        count = info.variables.get(path[-1], 0)
        labels = info.labels(max(count, 1))
        return labels[entity] if 0 <= entity < len(labels) else str(entity)

    # -- curves --------------------------------------------------------------

    def _entity_count(self, path: tuple[str, ...]) -> int:
        return max(self.branch_info(tuple(path[:-1])).variables.get(path[-1], 0), 1)

    def entity_key(self, path: tuple[str, ...], entity: int | None) -> str | None:
        """The id (with ``s`` / ``m`` side) of entity *entity* of variable *path*, which
        names it when its column moves; ``None`` for a variable without entities."""
        if entity is None:
            return None
        keys = self.branch_info(tuple(path[:-1])).keys(self._entity_count(path))
        return keys[entity] if 0 <= entity < len(keys) else None

    def find_entity(self, path: tuple[str, ...], key: str | None) -> int | None:
        """The column of the entity named *key* (:meth:`entity_key`) now, or ``None``
        when it is not there any more (or the variable is not)."""
        if key is None:
            return None
        try:
            index = self.branch_info(tuple(path[:-1])).key_index(self._entity_count(path))
        except KeyError:
            return None
        return index.get(key)

    def find_same(self, path: tuple[str, ...], key: str | None
                  ) -> tuple[tuple[str, ...], int | None] | None:
        """The curve of this binout that is the same as one of another: the variable at
        *path* and the entity named *key* (:meth:`entity_key` of the other; ``None`` for a
        variable without entities). Returns ``(path, entity)`` to read, or ``None`` when
        this file has no such variable or entity (an id that is not there is not matched
        by position)."""
        path = tuple(path)
        try:
            info = self.branch_info(path[:-1])
        except KeyError:
            return None
        count = info.variables.get(path[-1], 0)
        if count < 1:
            return None
        if key is None:
            return (path, 0 if info.n_ids == 1 else None) if count == 1 else None
        entity = self.find_entity(path, key)
        return None if entity is None else (path, entity)

    def bulk(self, node: Node):
        """What a "plot all" of *node* reads: ``(read path, [(path, entity), ...])``,
        or ``None`` when *node* is not a variable of several entities."""
        if node.kind == VARIABLE and node.components > 1:
            return node.path, [(node.path, i) for i in range(node.components)]
        return None

    def n_states(self, path: tuple[str, ...]) -> int | None:
        """The states a curve of the variable at *path* has: the length of its branch's
        ``time``, ``None`` when that cannot be read. For the size of a read before it."""
        try:
            return int(np.size(self.binout.read(*tuple(path)[:-1], "time")))
        except Exception:                        # noqa: BLE001 -- no time: unknown
            return None

    def read_curve(self, path: tuple[str, ...], entity: int | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
        """``(time, y)`` of the variable at *path*, for one entity.

        Only that entity's column is read (``columns=``). A branch of one
        entity reads back one-dimensional and is taken whole; a state without
        the variable is a NaN; a variable that stopped early is padded with NaN
        to the time vector's length. A branch without ``time`` is plotted
        against the state number.
        """
        path = tuple(path)
        branch, name = path[:-1], path[-1]
        info = self.branch_info(branch)
        count = info.variables.get(name, 1)
        columns = [int(entity)] if entity is not None and count > 1 else None
        y = self._read_raw(branch, name, columns)
        if y.dtype == object:
            raise ValueError(f"{'/'.join(path)} has rows of different lengths")
        if y.ndim > 1:
            y = y[:, 0] if y.shape[1] == 1 else y[:, int(entity or 0)]
        y = y.astype(float, copy=False)
        try:
            t = np.asarray(self.binout.read(*branch, "time"), dtype=float).ravel()
        except Exception:                        # noqa: BLE001 -- no time: use the state number
            t = np.arange(len(y), dtype=float)
        if len(t) != len(y):
            if len(y) < len(t):
                y = np.concatenate([y, np.full(len(t) - len(y), np.nan)])
            else:
                y = y[:len(t)]
        return t, y

    def read_all(self, path: tuple[str, ...], columns=None) -> tuple[np.ndarray, np.ndarray]:
        """``(time, y)`` of every entity of a variable at once; ``y`` is
        ``(states, entities)``. One read of the variable, which is cheaper than
        a read per entity when many of them are wanted.

        *columns* (entity indices, ascending) reads only those, in that order, while
        the states are read: a few nodes of a large ``nodout`` do not build the
        full-width array. A variable of one entry per state is read whole."""
        path = tuple(path)
        branch, name = path[:-1], path[-1]
        if columns is not None and self.branch_info(branch).variables.get(name, 1) > 1:
            columns = [int(c) for c in columns]
        else:
            columns = None
        y = self._read_raw(branch, name, columns)
        if y.dtype == object:
            raise ValueError(f"{'/'.join(path)} has rows of different lengths")
        y = y.astype(float, copy=False)
        if y.ndim == 1:
            y = y[:, None]
        try:
            t = np.asarray(self.binout.read(*branch, "time"), dtype=float).ravel()
        except Exception:                        # noqa: BLE001
            t = np.arange(len(y), dtype=float)
        if len(y) < len(t):
            y = np.vstack([y, np.full((len(t) - len(y), y.shape[1]), np.nan)])
        return t, y[:len(t)]

    def _read_raw(self, branch: tuple[str, ...], name: str, columns) -> np.ndarray:
        """The variable *name* of *branch* as the file has it (only *columns*, unless
        ``None``), a principal value computed from its tensor's components."""
        derived = self.branch_info(branch).derived.get(name)
        if derived is None:
            if columns is None:
                return np.asarray(self.binout.read(*branch, name))
            return np.asarray(self.binout.read(*branch, name, columns=columns))
        stem, k = derived
        return self._principal(branch, stem, columns)[k].copy()   # the kept solve stays as it is

    def _principal(self, branch: tuple[str, ...], stem: str, columns
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The three principal values of tensor *stem* in *branch* for *columns*, solved
        once for the three: the last solve is kept while it is small."""
        key = (branch, stem, None if columns is None else tuple(columns))
        with self._lock:
            cached = self._principal_cache
            if cached is not None and cached[0] == key:
                return cached[1]
        # One pass over the states for the six (Binout.read_many), not one each.
        names = [f"{stem}_{c}" for c in TENSOR_COMPONENTS]
        got = self.binout.read_many(*branch, names=names, columns=columns)
        comps = []
        for name in names:
            raw = np.asarray(got.pop(name))
            if raw.dtype == object:
                raise ValueError(f"{'/'.join((*branch, name))} has rows of different lengths")
            comps.append(raw)
        states = min(len(c) for c in comps)              # a component that stopped early
        values = principal_values(*(c[:states] for c in comps))
        del comps
        with self._lock:
            small = 3 * values[0].size <= _PRINCIPAL_CACHE_VALUES
            self._principal_cache = (key, values) if small else None
        return values

    # -- filtering -----------------------------------------------------------

    def matching(self, text: str) -> tuple[list[Node], bool]:
        """The curves (variables, components) that match *text*, and whether
        the list was cut at :data:`MATCH_LIMIT`.

        *text* is split into words; each must occur (case-insensitive) in the
        curve's path (``elout/solid/x``) or its entity's name (id and legend).
        A variable whose own path satisfies every word matches as one node; one
        that needs an entity to do so matches by those components.
        """
        key = " ".join(text.lower().split())
        with self._lock:
            cached = self._matches.get(key)
        if cached is not None:
            return cached
        words = key.split()
        hits: list[Node] = []
        truncated = False
        for branch in self._all_branches():
            if truncated:
                break
            # The variables of a branch share its entities: one search per what is
            # still to be found, not one per variable.
            found: dict[tuple, list[tuple[int, str]]] = {}
            for var in self._variables(branch):
                haystack = "/".join(var.path).lower()
                rest = [w for w in words if w not in haystack]
                if not rest:
                    hits.append(var)
                elif var.components > 1:
                    search = (var.components, tuple(rest))
                    matches = found.get(search)
                    if matches is None:
                        labels = self.branch_info(branch).labels(var.components)
                        matches = [(i, label) for i, label in enumerate(labels)
                                   if all(w in label.lower() for w in rest)]
                        found[search] = matches
                    for i, label in matches:
                        hits.append(Node(COMPONENT, label, var.path, entity=i))
                        if len(hits) >= MATCH_LIMIT:
                            truncated = True
                            break
                elif var.components == 1 and var.entity is not None:
                    label = self.branch_info(branch).labels(1)[0].lower()
                    if all(w in label for w in rest):
                        hits.append(var)
                if len(hits) >= MATCH_LIMIT:
                    truncated = True
                    break
        with self._lock:
            self._matches[key] = (hits, truncated)
        return hits, truncated

    def branches(self) -> list[tuple[str, ...]]:
        """The paths of all branches (the directories that hold output states)."""
        return self._all_branches()

    def _all_branches(self) -> list[tuple[str, ...]]:
        found: list[tuple[str, ...]] = []
        stack = [n for n in reversed(self._directories(()))]
        while stack:
            node = stack.pop()
            if node.kind == BRANCH:
                found.append(node.path)
            else:
                stack.extend(reversed(self._directories(node.path)))
        return found


def _leads_to(node: Node, hit: Node) -> bool:
    """Whether *hit* is *node* or lies below it."""
    if node.kind == COMPONENT:
        return hit.kind == COMPONENT and hit.path == node.path and hit.entity == node.entity
    if node.kind == VARIABLE:
        return hit.path == node.path
    return hit.path[:len(node.path)] == node.path


#: How many sources :func:`map_sources` reads at once.
SOURCE_THREADS = 4


def map_sources(fn, items) -> list:
    """``[fn(item) for item in items]``, several items at once: one per source (file)
    of a parameter study, whose reads are independent -- each its own
    :class:`~HBMToolbox.Tools.binout.Binout` -- and wait on the disk or the network
    rather than on Python. The results are in the order of *items*; *fn* should catch
    what it wants to report, an exception it raises is raised here."""
    items = list(items)
    if len(items) <= 1:
        return [fn(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(SOURCE_THREADS, len(items))) as pool:
        return list(pool.map(fn, items))


def read_curves(tree, targets) -> list:
    """``(time, y)`` -- or the exception that read raised -- for each ``(path, entity)``
    of *targets*, in their order, from the source *tree*.

    Where *tree* is a binout (or wraps one, ``tree.source``), the entities of one variable
    are read at once (:meth:`BinoutTree.read_all` of just those columns) and copied out one
    by one: a read per entity goes through every state of the file again. A variable's
    array is let go after its last target, so one is held at a time when the targets come
    variable by variable. A single entity, and other sources, are read one by one
    (``read_curve``); so is a variable whose read at once failed, which then says which
    entity is the trouble. ::

        for (path, entity), got in zip(targets, read_curves(tree, targets)):
            if isinstance(got, Exception): ...
    """
    targets = [(tuple(p), e) for p, e in targets]
    binout = isinstance(tree, BinoutTree) or isinstance(getattr(tree, "source", None),
                                                        BinoutTree)
    wanted: dict[tuple, set] = {}
    last: dict[tuple, int] = {}
    for i, (path, entity) in enumerate(targets):
        last[path] = i
        if binout and entity is not None:
            wanted.setdefault(path, set()).add(int(entity))
    blocks: dict[tuple, tuple | None] = {}
    out: list = []
    for i, (path, entity) in enumerate(targets):
        if path not in blocks and len(wanted.get(path, ())) >= 2:
            columns = sorted(wanted[path])
            try:
                t, block = tree.read_all(path, columns=columns)
                blocks[path] = (t, block, {c: k for k, c in enumerate(columns)})
            except Exception:                    # noqa: BLE001 -- one by one says which
                blocks[path] = None
        try:
            data = blocks.get(path)
            if data is None:
                out.append(tree.read_curve(path, entity))
            else:
                t, block, column = data
                k = column[int(entity)] if block.shape[1] > 1 else 0
                out.append((t, np.array(block[:, k])))
        except Exception as exc:                 # noqa: BLE001 -- the caller reports it
            out.append(exc)
        if last[path] == i:
            blocks.pop(path, None)               # done with this variable: let it go
    return out
