"""HBMToolbox.Tools.d3plot_states -- a d3plot's node coordinates, read once and kept.

An animation shows every state's node coordinates, and on a body model a state
is ten megabytes and more of them. :class:`~.d3plot.D3plot` hands a state out as
a view on its memory map, so the first time it is shown it comes off the disk
-- slowly on a network share or a cold run directory, and on the thread that
draws -- and whether the next playing finds it still in memory is up to the
operating system's page cache.

:class:`StateCache` reads them **ahead, on a thread of its own, and keeps
them**: started as the results are opened, it reads state after state from just
ahead of the one on screen (:meth:`StateCache.follow`), so the first playing
mostly finds its frames already read and every later one finds all of them.
The reads go through :meth:`~.d3plot.D3plot.read_node_coordinates`, which waits
on the disk without holding Python's lock. Each state is kept as ``float32``,
only the rows asked for (the nodes a view maps), with its bounding box.

:class:`ReferenceFrame` shows the states relative to one node (held in place) or
to the frame of three (the first node held, their plane and the line from the
first to the second kept as they were): a rigid motion per state, taken from
where those nodes stood when they were picked.

A memory budget caps what is kept (:func:`default_budget`: half of what the
machine has available, at most 4 GiB). States past it are not kept; asking for
one reads it there and then, as before.

    cache = StateCache(D3plot("run/d3plot"))
    cache.start()
    xyz, box = cache.get(12)        # (n, 3) float32 and its (2, 3) box

:class:`FieldCache` does the same for what a fringe and a view of eroded
elements need: one quantity per element (:func:`~.fields.d3plot_field`) and
which elements are still there, per state, in one fixed element order, so that
a view maps the order onto its cells once and then every state is a gather.
"""

from __future__ import annotations

import os
import threading
from typing import NamedTuple

import numpy as np

from .._arrays import rows_of

#: The most a cache keeps by default, bytes.
MAX_BUDGET = 4 << 30


def available_memory() -> int:
    """Bytes the machine can still give without swapping (``MemAvailable``),
    or a guess where that cannot be read."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return 2 << 30


def default_budget() -> int:
    """Half of the memory available now, at most :data:`MAX_BUDGET`."""
    return int(min(MAX_BUDGET, available_memory() // 2))


def field_budget() -> int:
    """What a :class:`FieldCache` keeps by default: half of
    :func:`default_budget`, at most 2 GiB."""
    return int(min(default_budget() // 2, 2 << 30))


def _box(xyz: np.ndarray) -> np.ndarray:
    """``(2, 3)`` min and max -- per column: numpy's ``min(axis=0)`` over a
    narrow ``(n, 3)`` array is eight times slower."""
    if len(xyz) == 0:
        return np.zeros((2, 3))
    return np.array([[xyz[:, k].min() for k in range(3)],
                     [xyz[:, k].max() for k in range(3)]], dtype=np.float64)


class StateCache:
    """The node coordinates of a d3plot's states, read ahead and kept.

    ``rows`` are the node rows to keep (all of them when left out), in the
    order wanted; ``budget`` the bytes it may keep (:func:`default_budget`);
    ``offset`` a ``(3,)`` shift added to every state's coordinates (and its
    box) -- the results of a model drawn elsewhere than it was run, beside
    another run. Thread-safe: :meth:`get` may be called while the reader runs.
    """

    def __init__(self, d3, rows=None, *, budget: int | None = None, offset=None) -> None:
        self.d3 = d3
        #: The shift added to every state (``None``: none).
        self.offset = (None if offset is None or not np.any(offset)
                       else np.asarray(offset, dtype=np.float32).reshape(3))
        self.n_states = int(d3.n_states)
        self.rows = None if rows is None else np.asarray(rows, dtype=np.intp)
        n = int(d3.header.n_nodes) if self.rows is None else len(self.rows)
        #: Bytes one kept state takes.
        self.state_bytes = max(1, n * 3 * 4)
        budget = default_budget() if budget is None else int(budget)
        self._budget = budget
        #: How many states are kept at most.
        self.capacity = (min(self.n_states, budget // self.state_bytes)
                         if d3.header.has_disp else 0)
        self._coords: list[np.ndarray | None] = [None] * self.n_states
        self._boxes: list[np.ndarray | None] = [None] * self.n_states
        self._kept = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cursor = 0
        #: What stopped the reader, when something did.
        self.error: BaseException | None = None

    # -- what it holds -------------------------------------------------------- #

    @property
    def kept(self) -> int:
        """How many states are in memory."""
        return self._kept

    @property
    def complete(self) -> bool:
        """Whether every state it may keep is kept."""
        return self._kept >= self.capacity

    @property
    def nbytes(self) -> int:
        return self._kept * self.state_bytes

    @property
    def reading(self) -> bool:
        """Whether the reader is still at work."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def has(self, state: int) -> bool:
        """Whether ``state`` is kept (:meth:`get` answers it without a read)."""
        return self._coords[int(state)] is not None

    def get(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        """``(xyz, box)`` of ``state``: ``(n, 3)`` float32 -- the cache's own
        array, not to be written -- and its ``(2, 3)`` bounding box. Read now
        when not kept yet (and kept, when there is room)."""
        state = int(state)
        coords = self._coords[state]
        if coords is not None:
            return coords, self._boxes[state]
        coords, box = self._read(state)
        self._keep(state, coords, box)
        return coords, box

    def grow(self) -> int:
        """Take in the states the reader has since counted
        (:meth:`~.d3plot.D3plot.refresh`); how many were added.

        What is kept stays -- a state once written does not change -- and the
        reader goes on to the new ones, started again if it had finished.
        The budget is the one the cache was made with.
        """
        n = int(self.d3.n_states)
        added = n - self.n_states
        if added <= 0:
            return 0
        with self._lock:
            self._coords.extend([None] * added)
            self._boxes.extend([None] * added)
            self.capacity = (min(n, self._budget // self.state_bytes)
                             if self.d3.header.has_disp else 0)
            # Last: the reader walks range(n_states), and must not walk into
            # entries that are not there yet.
            self.n_states = n
        if not self._stop.is_set() and not self.reading:
            self._thread = None             # finished: free to start again
            self.start()
        return added

    def follow(self, state: int) -> None:
        """``state`` is on screen: read on from just after it."""
        if self.n_states:
            self._cursor = (int(state) + 1) % self.n_states

    # -- the reader ----------------------------------------------------------- #

    def start(self) -> None:
        """Read the states ahead on a thread of its own, until all it may keep
        are kept or :meth:`stop`. Idempotent."""
        if self._thread is not None or self.complete:
            return
        self._thread = threading.Thread(target=self._run, name="d3plot-states",
                                        daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop reading ahead (what is kept stays)."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the reader to finish; whether it has."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _run(self) -> None:
        try:
            while not self._stop.is_set() and not self.complete:
                state = self._next_missing()
                if state is None:
                    return
                coords, box = self._read(state)
                self._keep(state, coords, box)
        except BaseException as exc:  # noqa: BLE001 -- kept for the caller to report
            self.error = exc

    def _next_missing(self) -> int | None:
        start = self._cursor
        for k in range(self.n_states):
            state = (start + k) % self.n_states
            if self._coords[state] is None:
                return state
        return None

    def _read(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        # A reader without the lock-free read (another one, a stand-in) is
        # read through the one every reader has.
        read = getattr(self.d3, "read_node_coordinates", None)
        raw = read(state) if read is not None else np.asarray(self.d3.node_coordinates_at(state))
        if raw.shape[1] > 3:
            raw = raw[:, :3]
        elif raw.shape[1] < 3:                     # 2-D results: flat in z
            raw = np.column_stack([raw, np.zeros((len(raw), 3 - raw.shape[1]))])
        if self.rows is not None:
            raw = raw[self.rows]
        coords = np.ascontiguousarray(raw, dtype=np.float32)
        if self.offset is not None:
            coords = coords + self.offset            # a new array: never the reader's
        return coords, _box(coords)

    def _keep(self, state: int, coords: np.ndarray, box: np.ndarray) -> None:
        with self._lock:
            if self._coords[state] is None and self._kept < self.capacity:
                coords.setflags(write=False)
                self._coords[state] = coords
                self._boxes[state] = box
                self._kept += 1


class ReferenceFrame:
    """The rigid motion that shows a state relative to one or three nodes.

    *One node*: every state is moved so that the node stands where it stood
    when it was picked (``target``) -- a translation. *Three nodes*: every
    state is moved and turned so that their frame -- origin the first node,
    x towards the second, z square to the plane of all three -- lies as it lay
    when they were picked: the first node fixed, the plane constant, and the
    line from the first to the second keeping its direction in it.

    ``rows`` index the points the frame is read from (a view's point array);
    ``target`` is where those rows stood when picked, ``(len(rows), 3)``.

        frame = ReferenceFrame([12], picked_points)
        shown = frame.apply(points_at_state)
    """

    def __init__(self, rows, target) -> None:
        self.rows = np.asarray(rows, dtype=np.intp).ravel()
        if len(self.rows) not in (1, 3):
            raise ValueError(f"a reference is one node or three, not {len(self.rows)}")
        self.target = np.asarray(target, dtype=np.float64).reshape(len(self.rows), 3)
        self._target_axes = self._axes(self.target) if len(self.rows) == 3 else None
        if len(self.rows) == 3 and self._target_axes is None:
            raise ValueError("the three nodes make no plane: two are one node, "
                             "or all lie on one line")

    @property
    def kind(self) -> str:
        return "node" if len(self.rows) == 1 else "plane"

    @staticmethod
    def _axes(p: np.ndarray) -> np.ndarray | None:
        """Rows x, y, z of the frame of three points, or ``None`` when they
        make none (two at one place, or all on a line)."""
        x, b = p[1] - p[0], p[2] - p[0]
        z = np.cross(x, b)
        nx, nb, nz = np.linalg.norm(x), np.linalg.norm(b), np.linalg.norm(z)
        # On a line when the angle at the first node is next to nothing --
        # relative, so float32 coordinates rounded off it do not pass for a plane.
        if nx == 0.0 or nb == 0.0 or nz < 1e-6 * nx * nb:
            return None
        x, z = x / nx, z / nz
        return np.array([x, np.cross(z, x), z])

    def motion(self, points) -> tuple[np.ndarray, np.ndarray]:
        """``(R, t)`` for the state at *points*: shown = points @ R.T + t. A
        state where the three nodes make no frame is only moved, not turned."""
        # The rows first: converting a million float32 points to read three
        # was most of a frame's cost.
        p = np.asarray(np.asarray(points)[self.rows], dtype=np.float64)
        rotation = np.eye(3)
        if self._target_axes is not None:
            axes = self._axes(p)
            if axes is not None:
                rotation = self._target_axes.T @ axes
        return rotation, self.target[0] - rotation @ p[0]

    def apply(self, points, motion=None, *, out=None) -> np.ndarray:
        """*points* moved into the frame, as a float64 array -- a new one, or
        *out* (``(n, 3)`` float64, not *points*) -- by *motion*,
        :meth:`motion`'s answer for them, when already asked.

        Into *out* is what a d3plot playing wants: a million points are 24 MB,
        and a fresh array of that every frame costs more than the motion."""
        rotation, shift = self.motion(points) if motion is None else motion
        moved = np.empty(np.shape(points), dtype=np.float64) if out is None else out
        if self.kind == "node":
            moved[...] = points
        else:
            np.matmul(np.asarray(points, dtype=np.float64), rotation.T, out=moved)
        np.add(moved, shift, out=moved)
        return moved

    def box(self, box, motion) -> np.ndarray:
        """The ``(2, 3)`` box around a ``(2, 3)`` *box* moved by *motion*
        (:meth:`motion`'s ``(R, t)``) -- its eight corners, turned."""
        rotation, shift = motion
        lo, hi = np.asarray(box, dtype=np.float64)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        moved = corners @ rotation.T + shift
        return np.array([moved.min(axis=0), moved.max(axis=0)])


#: The families in the order the alive masks of a :class:`FieldCache` run: the
#: order of :attr:`~.d3plot.D3plot.element_alive`'s rows is each family's own.
ALIVE_FAMILIES = ("shell", "solid", "beam", "tshell")


class FieldFrame(NamedTuple):
    """One state of a :class:`FieldCache`."""

    #: The quantity per element, float32, in :attr:`FieldCache.layout` order
    #: (NaN: no value -- or deleted); ``None`` when no quantity was asked for.
    values: np.ndarray | None
    #: Which elements are still there, in :attr:`FieldCache.alive_layout`
    #: order; ``None`` when the d3plot has no deletion table.
    alive: np.ndarray | None
    #: The smallest and largest finite value (NaN when there is none).
    low: float
    high: float


class FieldCache:
    """One quantity of every state of a d3plot per element, and which elements
    are alive, read ahead on a thread and kept (the design of :class:`StateCache`).

    ``quantity`` is a key of :data:`~.fields.D3PLOT_QUANTITIES` or ``None``
    for the alive masks alone (a d3plot with no deletion table and no quantity
    has nothing to keep); ``layer`` as :func:`~.fields.d3plot_field`.

    The element order is fixed by the d3plot's geometry and the quantity, and
    known before any state is read: :attr:`layout` (``[(family, element ids)]``,
    the order of a frame's ``values``) and :attr:`alive_layout` (the order of its
    ``alive``) -- :meth:`values_by_family` / :meth:`alive_by_family` give them
    as the ``(ids, row numbers)`` a view maps onto its cells once.
    A state's values are float32, which is half what a fringe is read in.

    ``against`` compares with a second run of the same mesh (``other``, a
    d3plot, at the same state number -- its last when it has fewer): with a
    ``quantity`` the values are this run's less ``other``'s
    (``against="difference"``), with ``against="distance"`` and no quantity
    they are the distance between the runs
    (:func:`~.fields.d3plot_run_distance`). The layout is this run's
    either way; an element the other run lacks has no value.

    The budget is shared out as :class:`StateCache` does; the default is
    :func:`field_budget`. Thread-safe.
    """

    def __init__(self, d3, quantity: str | None = None, layer="max", *,
                 budget: int | None = None, engineering_shear: bool = False,
                 other=None, against: str | None = None) -> None:
        from .fields import d3plot_layout

        if against not in (None, "difference", "distance"):
            raise ValueError(f"against is 'difference' or 'distance', not {against!r}")
        self.other = other if against is not None else None
        self.against = against if other is not None else None
        #: The other run's state count the kept frames were read against: a
        #: state past its last was compared with its last, and is read again
        #: once it has more (:meth:`_other_grown`).
        self._other_n = int(self.other.n_states) if self.other is not None else 0
        self.d3 = d3
        self.quantity = quantity
        self.layer = layer
        self.engineering_shear = bool(engineering_shear)
        self.n_states = int(d3.n_states)
        laid_out = "displacement" if self.against == "distance" else quantity
        self.layout: list[tuple[str, np.ndarray]] = (
            [] if laid_out is None else list(d3plot_layout(d3, laid_out).items()))
        self.alive_layout: list[tuple[str, np.ndarray]] = []
        if getattr(d3, "has_deletion", False):
            for kind in ALIVE_FAMILIES:
                ids = np.asarray(getattr(d3, f"element_{kind}_ids", ()))
                if len(ids):
                    self.alive_layout.append((kind, ids))
        self.n_values = sum(len(ids) for _k, ids in self.layout)
        self.n_alive = sum(len(ids) for _k, ids in self.alive_layout)
        #: Bytes one kept state takes.
        self.state_bytes = max(1, self.n_values * 4 + self.n_alive)
        budget = field_budget() if budget is None else int(budget)
        self._budget = budget
        #: How many states are kept at most (none when there is nothing to keep).
        self.capacity = (min(self.n_states, budget // self.state_bytes)
                         if (self.n_values or self.n_alive) else 0)
        self._frames: list[FieldFrame | None] = [None] * self.n_states
        self._kept = 0
        self._lock = threading.Lock()
        #: Where another run's element ids go in this one's order, per family.
        self._placed: dict = {}
        #: How the two runs' elements pair up in a difference, per family
        #: (:meth:`~.fields.ElementField.minus`): the same every state.
        self._pairs: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cursor = 0
        #: What stopped the reader, when something did.
        self.error: BaseException | None = None

    # -- the element order ---------------------------------------------------- #

    @staticmethod
    def _by_family(layout) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out, start = {}, 0
        for kind, ids in layout:
            out[kind] = (ids, np.arange(start, start + len(ids), dtype=np.float64))
            start += len(ids)
        return out

    def values_by_family(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``{family: (element ids, row in a frame's values)}``."""
        return self._by_family(self.layout)

    def alive_by_family(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``{family: (element ids, row in a frame's alive mask)}``."""
        return self._by_family(self.alive_layout)

    # -- what it holds -------------------------------------------------------- #

    @property
    def kept(self) -> int:
        return self._kept

    @property
    def complete(self) -> bool:
        """Whether every state it may keep is kept."""
        return self._kept >= self.capacity

    @property
    def nbytes(self) -> int:
        return self._kept * self.state_bytes

    @property
    def reading(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def has(self, state: int) -> bool:
        return self._frames[int(state)] is not None

    def get(self, state: int) -> FieldFrame:
        """The :class:`FieldFrame` of ``state`` -- the cache's own arrays, not
        to be written. Read now when not kept yet (and kept, when there is room)."""
        state = int(state)
        self._other_grown()
        frame = self._frames[state]
        if frame is not None:
            return frame
        frame, other_n = self._read(state)
        self._keep(state, frame, other_n)
        return frame

    def grow(self) -> int:
        """Take in the states the reader has since counted
        (:meth:`~.d3plot.D3plot.refresh`); how many were added. What is kept
        stays; the reader goes on to the new ones."""
        n = int(self.d3.n_states)
        added = n - self.n_states
        if added <= 0:
            return 0
        with self._lock:
            self._frames.extend([None] * added)
            self.capacity = (min(n, self._budget // self.state_bytes)
                             if (self.n_values or self.n_alive) else 0)
            self.n_states = n
        self._restart()
        return added

    def _restart(self) -> None:
        """Start the reader again if it had finished (and was not stopped)."""
        if not self._stop.is_set() and not self.reading:
            self._thread = None
            self.start()

    def _other_grown(self) -> None:
        """The run compared with has more states now (it is still going): the
        kept frames past its old last state were compared with that last one,
        and are dropped to be read again against their own."""
        if self.other is None:
            return
        n = int(self.other.n_states)
        if n <= self._other_n:
            return
        with self._lock:
            for state in range(max(self._other_n, 0), self.n_states):
                if self._frames[state] is not None:
                    self._frames[state] = None
                    self._kept -= 1
            self._other_n = n
        self._restart()

    def follow(self, state: int) -> None:
        """``state`` is on screen: read on from just after it."""
        if self.n_states:
            self._cursor = (int(state) + 1) % self.n_states

    # -- the reader ----------------------------------------------------------- #

    def start(self) -> None:
        """Read the states ahead on a thread of its own, until all it may keep
        are kept or :meth:`stop`. Idempotent."""
        if self._thread is not None or self.complete:
            return
        self._thread = threading.Thread(target=self._run, name="d3plot-fields",
                                        daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop reading ahead (what is kept stays)."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the reader to finish; whether it has."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _run(self) -> None:
        try:
            while not self._stop.is_set() and not self.complete:
                self._other_grown()
                state = self._next_missing()
                if state is None:
                    return
                self._keep(state, *self._read(state))
        except BaseException as exc:  # noqa: BLE001 -- kept for the caller to report
            self.error = exc

    def _next_missing(self) -> int | None:
        start = self._cursor
        for k in range(self.n_states):
            state = (start + k) % self.n_states
            if self._frames[state] is None:
                return state
        return None

    def _read(self, state: int) -> tuple[FieldFrame, int]:
        """The frame of ``state``, and the other run's state count it was
        compared against (0 without one) -- what :meth:`_keep` checks."""
        other_n = int(self.other.n_states) if self.other is not None else 0
        values = alive = None
        low = high = float("nan")
        if self.quantity is not None or self.against == "distance":
            field = self._field(state, other_n)
            values = np.full(self.n_values, np.nan, dtype=np.float32)
            start = 0
            for kind, ids in self.layout:
                got = field.families.get(kind)
                if got is not None and len(got[1]) == len(ids) and np.array_equal(got[0], ids):
                    values[start:start + len(ids)] = got[1]
                elif got is not None and len(got[0]):
                    # The other run has other elements: the values go where
                    # their ids are in this run's order, the rest stay empty.
                    # The same ids come every state: placed once, then reused.
                    key = (kind, len(got[0]))
                    placed = self._placed.get(key)
                    if placed is None or not np.array_equal(placed[0], got[0]):
                        placed = (np.array(got[0]), *rows_of(ids, got[0]))
                        self._placed[key] = placed
                    _eids, rows, hit = placed
                    values[start + rows[hit]] = np.asarray(got[1])[hit]
                start += len(ids)
            finite = values[np.isfinite(values)]
            if finite.size:
                low, high = float(finite.min()), float(finite.max())
        if self.alive_layout:
            alive = np.concatenate([np.asarray(self.d3.element_alive(kind, state), dtype=bool)
                                    for kind, _ids in self.alive_layout])
        return FieldFrame(values, alive, low, high), other_n

    def _field(self, state: int, other_n: int = 0):
        """The :class:`~.fields.ElementField` of ``state``: the quantity, its
        difference to the other run's, or the distance between the runs."""
        from .fields import d3plot_field, d3plot_run_distance

        if self.against is None:
            return d3plot_field(self.d3, self.quantity, state, layer=self.layer,
                                engineering_shear=self.engineering_shear)
        theirs = max(0, min(int(state), other_n - 1))
        if self.against == "distance":
            return d3plot_run_distance(self.d3, state, self.other, theirs)
        mine = d3plot_field(self.d3, self.quantity, state, layer=self.layer,
                            engineering_shear=self.engineering_shear)
        other = d3plot_field(self.other, self.quantity, theirs, layer=self.layer,
                             engineering_shear=self.engineering_shear)
        return mine.minus(other, pairs=self._pairs)

    def _keep(self, state: int, frame: FieldFrame, other_n: int = 0) -> None:
        with self._lock:
            if (self.other is not None and state >= other_n
                    and other_n < int(self.other.n_states)):
                # Compared with the other run's last state of then, and it has
                # the state now: a frame :meth:`_other_grown` may already have
                # cleared the way for -- not kept, read again against its own.
                return
            if self._frames[state] is None and self._kept < self.capacity:
                for array in (frame.values, frame.alive):
                    if array is not None:
                        array.setflags(write=False)
                self._frames[state] = frame
                self._kept += 1
