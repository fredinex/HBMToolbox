"""The result files of the open runs, each read once and shared.

The time bar needs a run's state times, the 3D view its mesh and the
coordinates of every state, the fringe one quantity per element -- and all of
it comes out of one d3plot family. :class:`Results` opens each run's d3plot
**once** and hands the same reader to every one who asks; a reader is
memory-mapped and safe across threads (:func:`HBMToolbox.Tools.d3plot.reader_lock`),
so the worker that reads the times, the one that builds the mesh and the
state cache reading ahead all share it.

:class:`RunGeometry` is what the 3D view draws: the run's mesh as a
:class:`HBMToolbox.GlView.Model` (rebuilt from the d3plot's own geometry, so
it always matches the states) and :class:`StateMap`, which puts a state's
node coordinates in the model's point order and keeps them read ahead
(:class:`~HBMToolbox.Tools.StateCache`). Nothing here draws or needs a GL
context: the model is plain arrays, built in a worker.

The mapping: resolve the model's nodes against the d3plot's node table by
user id once; then a state is a gather, or nothing at all where the two
tables are the same.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from .run import Run
from .states import StateTimes, state_times

#: The share of :func:`~HBMToolbox.Tools.d3plot_states.default_budget` the
#: read-ahead caches of every run drawn keep together, for the states and for
#: the fringe each: one run drawn keeps half for its states and half for its
#: fringe, four runs an eighth each (:func:`cache_budget`).
CACHE_SHARE = 0.5


def cache_budget(views: int = 1) -> int:
    """Bytes one run's state cache -- or its fringe cache -- may keep while
    *views* runs are drawn at once."""
    from HBMToolbox.Tools.d3plot_states import default_budget

    return int(default_budget() * CACHE_SHARE / max(int(views), 1))


class StateMap:
    """The states of a d3plot in a model's point order, read ahead and kept.

    *node_ids* are the model's points' node ids, *base* their coordinates as
    built; points the d3plot does not carry keep *base* in every state.
    """

    def __init__(self, d3, node_ids, base, *, budget: int | None = None) -> None:
        from HBMToolbox.Tools import StateCache

        self.d3 = d3
        self._node_ids = node_ids
        self.n_states = int(d3.n_states)
        #: Whether the states move anything (a d3plot written without nodal
        #: displacements has results but no deformed geometry).
        self.animated = bool(d3.header.has_disp)
        self.base = np.ascontiguousarray(base, dtype=np.float64)
        view_ids = np.asarray(node_ids, dtype=np.int64)
        src_ids = np.asarray(d3.node_ids, dtype=np.int64)
        if src_ids.size and view_ids.size:
            order = np.argsort(src_ids, kind="stable")
            at = np.clip(np.searchsorted(src_ids[order], view_ids), 0, src_ids.size - 1)
            rows = order[at]
            hit = src_ids[rows] == view_ids
        else:
            rows = np.zeros(view_ids.size, dtype=np.int64)
            hit = np.zeros(view_ids.size, dtype=bool)
        #: How many of the model's points a state moves.
        self.n_mapped = int(np.count_nonzero(hit))
        self._src = rows[hit]
        self._dst = np.flatnonzero(hit)
        self._identity = (self.n_mapped == view_ids.size == src_ids.size
                          and np.array_equal(self._src, self._dst))
        #: What the cache may keep, bytes.
        self.budget = cache_budget() if budget is None else int(budget)
        self.cache = StateCache(d3, rows=None if self._identity else self._src,
                                budget=self.budget)
        self._lock = threading.Lock()

    def start(self) -> None:
        """Read the states ahead on the cache's own thread."""
        if self.animated and self.n_mapped:
            self.cache.start()

    def stop(self) -> None:
        """Stop reading ahead (what is kept stays)."""
        self.cache.stop()

    def grow(self) -> int:
        """Take in the states the d3plot counted since (a run still going); how many."""
        added = self.cache.grow()
        self.n_states = int(self.d3.n_states)
        return added

    def with_budget(self, budget: int) -> StateMap:
        """The same mapping over a new cache of *budget* bytes (this one stopped)."""
        self.stop()
        fresh = StateMap(self.d3, self._node_ids, self.base, budget=budget)
        fresh.start()
        return fresh

    def coords(self, state: int) -> np.ndarray:
        """The ``(n, 3)`` float64 coordinates of the model's points at *state*
        (a new array: the scene keeps what it is given)."""
        state = min(max(int(state), 0), max(self.n_states - 1, 0))
        if not self.animated or not self.n_mapped or self.n_states == 0:
            return self.base.copy()
        with self._lock:
            xyz, _box = self.cache.get(state)
        self.cache.follow(state)
        if self._identity:
            return np.asarray(xyz, dtype=np.float64)
        out = self.base.copy()
        out[self._dst] = xyz
        return out


@dataclass(frozen=True)
class DeckLook:
    """What a run's deck says about how its parts look: ``{pid: rgb}`` (PRIMER's
    ``$PR_PART_COL``, else the place among the parts, as
    :func:`HBMToolbox.GlView.model.part_colors` colours the same deck) and ``{pid: title}``."""

    colours: dict
    names: dict


def read_deck_look(path) -> DeckLook:
    """The part colours and titles of the deck at *path* (its includes read too).

    The deck is parsed whole and let go again: only what it says about its
    parts is kept.
    """
    from HBMToolbox.DynaParser import read
    from HBMToolbox.GlView.model import part_colors
    from HBMToolbox.malloc import trim

    deck = read(str(path))
    try:
        colours, names = part_colors(deck)
    finally:
        del deck
        trim()                 # the parse's many small objects go back to the system
    return DeckLook(colours, names)


@dataclass
class RunGeometry:
    """What the 3D view draws of one run: its mesh and its states."""

    key: str
    model: object                     # HBMToolbox.GlView.Model
    states: StateMap
    #: The triangles the model shows (HBMToolbox.GlView.surface.Surface),
    #: extracted here rather than by the scene: it is the slow half of a set_model.
    surface: object = None
    #: What was read but could not be drawn, for the status line.
    notes: list[str] = field(default_factory=list)
    #: The part titles the d3plot carries -- what the names go back to when a
    #: deck's are taken away again (a view writes a deck's into ``model.part_name``).
    own_names: dict = field(default_factory=dict)


def build_geometry(key: str, d3, *, name: str = "", budget: int | None = None) -> RunGeometry:
    """The mesh *d3* carries as a GlView model, with its states mapped onto it.

    Beams come along as beams (discrete elements and seatbelts are written in
    the same block, with nothing to tell them apart: a line beats nothing).

    Raises
    ------
    ValueError
        If the d3plot holds no element to draw.
    """
    from HBMToolbox.GlView import surface as surface_mod
    from HBMToolbox.GlView.model import build

    deck = d3.to_deck(beams=True)
    model = build(deck, name=name or key)
    if model.n_cells == 0:
        raise ValueError("the d3plot holds no shell, solid or beam to draw")
    states = StateMap(d3, model.node_ids, model.points, budget=budget)
    return RunGeometry(key, model, states, surface_mod.extract(model), list(model.notes),
                       dict(model.part_name))


@dataclass(frozen=True)
class Refreshed:
    """What :meth:`Results.refresh` found: how many states came, the run's state
    times now (its own units; ``None`` when they could not be read), and whether
    the run was started again (its reader is no longer to be used: forget it and
    open it afresh)."""

    added: int = 0
    times: np.ndarray | None = None
    restarted: bool = False


class RunForgotten(RuntimeError):
    """The run was forgotten (closed) while its results were being read."""


class Results:
    """The result readers of the open runs, opened once each and shared.

    Thread-safe: each run has a lock, so two workers asking for the same run
    open it once. :meth:`forget` closes a run's readers (it was closed, or its
    files changed); :meth:`close` all of them. A worker still reading for a run
    that is forgotten meanwhile keeps nothing: what it opened is closed again
    and it raises :class:`RunForgotten` -- no reader, and no thread reading
    ahead, outlives the run.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._d3plots: dict[str, object] = {}
        self._geometry: dict[str, RunGeometry] = {}
        self._directories: dict[str, object] = {}
        self._looks: dict[str, tuple[object, DeckLook]] = {}
        self._trees: dict[str, object] = {}
        #: run key -> how often it was forgotten: a worker that began before a
        #: forget finds the count moved on and keeps nothing.
        self._generation: dict[str, int] = {}
        #: How many runs are drawn at once: the caches share the budget.
        self.views = 1

    def set_views(self, views: int) -> None:
        """*views* runs are drawn at once now: every built run's state cache is
        made again with its share of the budget (what it kept is read again)."""
        views = max(int(views), 1)
        if views == self.views:
            return
        self.views = views
        budget = cache_budget(views)
        for built in list(self._geometry.values()):
            if built.states.budget != budget:
                built.states = built.states.with_budget(budget)

    def _run_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault(key, threading.Lock())

    def _check(self, run: Run) -> None:
        """A run under the same key from another directory: what was read is stale."""
        if self._directories.get(run.key, run.files.directory) != run.files.directory:
            self.forget(run.key)
        self._directories[run.key] = run.files.directory

    def generation(self, key: str) -> int:
        """How often run *key* was forgotten so far: what a caller notes when it
        schedules a read, and hands over as ``since`` (a read scheduled before a
        forget then keeps nothing, however late it starts)."""
        return self._generation.get(key, 0)

    def _stale(self, key: str, since: int | None) -> None:
        if since is not None and self._generation.get(key, 0) != since:
            raise RunForgotten(f"{key} was closed before its results were read")

    def d3plot(self, run: Run, *, since: int | None = None):
        """The run's d3plot reader, opened on first asking (``None`` without one).
        *since*: :meth:`generation` when the read was scheduled.

        Raises
        ------
        HBMToolbox.Tools.D3plotError
            If the d3plot cannot be read.
        RunForgotten
            If the run was forgotten since *since*, or while it was opened.
        """
        if run.files.d3plot is None:
            return None
        with self._run_lock(run.key):
            self._stale(run.key, since)
            self._check(run)
            d3 = self._d3plots.get(run.key)
            if d3 is None:
                from HBMToolbox.Tools import D3plot

                began = self._generation.get(run.key, 0) if since is None else since
                d3 = D3plot(str(run.files.d3plot))
                if self._generation.get(run.key, 0) != began:
                    d3.close()
                    raise RunForgotten(f"{run.key} was closed while its d3plot was opened")
                self._d3plots[run.key] = d3
            return d3

    def times(self, run: Run, *, since: int | None = None) -> StateTimes | None:
        """The run's state times: the shared d3plot reader's, else the binout's
        (:func:`~HBMToolbox.Results.states.state_times`, with its fallback)."""
        if run.files.d3plot is not None:
            try:
                d3 = self.d3plot(run, since=since)
            except RunForgotten:
                raise
            except Exception:                    # noqa: BLE001 -- state_times says why
                return state_times(run.files)
            return StateTimes(np.array(d3.times, dtype=np.float64), "d3plot")
        return state_times(run.files)

    def geometry(self, run: Run, *, since: int | None = None) -> RunGeometry:
        """The run's mesh and states, built on first asking (the slow part).

        Raises
        ------
        ValueError
            If the run has no d3plot, or it holds nothing to draw.
        HBMToolbox.Tools.D3plotError
            If the d3plot cannot be read.
        """
        began = self._generation.get(run.key, 0) if since is None else since
        d3 = self.d3plot(run, since=began)
        if d3 is None:
            raise ValueError(f"{run.key} has no d3plot: nothing to show in 3D")
        with self._run_lock(run.key):
            built = self._geometry.get(run.key)
            if built is None:
                built = build_geometry(run.key, d3, name=run.label,
                                       budget=cache_budget(self.views))
                if self._generation.get(run.key, 0) != began:
                    built.states.stop()
                    raise RunForgotten(f"{run.key} was closed while its mesh was built")
                built.states.start()
                self._geometry[run.key] = built
            return built

    def binout_tree(self, run: Run, *, since: int | None = None):
        """The run's binout as a :class:`~HBMToolbox.Curves.tree.BinoutTree`,
        opened on first asking (``None`` without a binout). Thread-safe: the tree
        builds its structure under a lock and its reads may be shared.

        Raises
        ------
        OSError
            If the binout cannot be opened.
        RunForgotten
            If the run was forgotten since *since*, or while it was opened.
        """
        if not run.files.binout:
            return None
        with self._run_lock(run.key):
            self._stale(run.key, since)
            self._check(run)
            tree = self._trees.get(run.key)
            if tree is None:
                from HBMToolbox.Curves.tree import BinoutTree

                began = self._generation.get(run.key, 0) if since is None else since
                tree = BinoutTree.open(run.files.binout[0])
                if self._generation.get(run.key, 0) != began:
                    tree.close()
                    raise RunForgotten(f"{run.key} was closed while its binout was opened")
                self._trees[run.key] = tree
            return tree

    def test_tree(self, test, *, since: int | None = None):
        """Test file *test*'s columns as a :class:`~HBMToolbox.Curves.csvfile.CsvTree`,
        parsed on first asking (the whole file: ask off the GUI thread). A file
        put in the slot in place of another is read anew.

        Raises
        ------
        OSError, ValueError
            If the file cannot be read, or holds no numbers.
        RunForgotten
            If the test was removed since *since*, or while it was read.
        """
        with self._run_lock(test.key):
            self._stale(test.key, since)
            if self._directories.get(test.key, test.path) != test.path:
                self.forget(test.key)
            self._directories[test.key] = test.path
            tree = self._trees.get(test.key)
            if tree is None:
                from HBMToolbox.Curves.csvfile import CsvTree

                began = self._generation.get(test.key, 0) if since is None else since
                tree = CsvTree.open(test.path)
                if self._generation.get(test.key, 0) != began:
                    raise RunForgotten(f"{test.key} was removed while it was read")
                self._trees[test.key] = tree
            return tree

    def open_tree(self, key: str):
        """Run *key*'s binout tree (or test *key*'s columns) when it is open
        already, else ``None`` (it is not opened here: a window asks
        :meth:`binout_tree` / :meth:`test_tree` off its GUI thread)."""
        return self._trees.get(key)

    def reopen_binout(self, key: str) -> None:
        """Close run *key*'s binout tree, so the next asking opens it again -- a
        running job's binout has grown (the d3plot and the rest are kept)."""
        with self._run_lock(key):
            tree = self._trees.pop(key, None)
        if tree is not None:
            try:
                tree.close()
            except Exception:                    # noqa: BLE001 -- a reader may still hold it
                pass

    def deck_look(self, run: Run) -> DeckLook | None:
        """The part colours and titles of the run's deck (``None`` without one),
        read on first asking and kept while the deck stays the same.

        Raises
        ------
        Exception
            Whatever reading the deck raises (a deck that does not parse).
        """
        deck = run.files.deck
        if deck is None:
            return None
        with self._run_lock(run.key):
            self._check(run)
            kept = self._looks.get(run.key)
            if kept is not None and kept[0] == deck:
                return kept[1]
        look = read_deck_look(deck)               # slow: not under the run's lock
        with self._run_lock(run.key):
            self._looks[run.key] = (deck, look)
        return look

    def refresh(self, run: Run, known: int) -> Refreshed:
        """Take in what a run still going wrote since: the d3plot's new states
        (its mesh's caches grow with it), or -- for a run read only through its
        binout -- the glstat times again. *known* is how many states the caller
        has; nothing came when the count is the same.

        A d3plot that is no longer the run that was opened (started again, its
        files replaced) answers ``restarted``: the caller lets go of what it
        shows of the run and then calls :meth:`forget` (on its own thread -- the
        views may be reading from it until then).
        """
        from HBMToolbox.Tools import D3plotRestarted

        d3 = self._d3plots.get(run.key)
        if d3 is not None:
            try:
                added = d3.refresh()
            except D3plotRestarted:
                return Refreshed(restarted=True)
            built = self._geometry.get(run.key)
            if built is not None and added:
                built.states.grow()
            times = np.array(d3.times, dtype=np.float64)
            return Refreshed(max(times.size - known, 0), times)
        if run.files.d3plot is not None:
            return Refreshed()                     # not opened yet: nothing to follow
        found = state_times(run.files)
        if found is None:
            return Refreshed()
        return Refreshed(max(found.times.size - known, 0), found.times)

    def built_geometry(self, key: str) -> RunGeometry | None:
        """Run *key*'s mesh when it is built already, else ``None`` (never builds one:
        that is the slow part, :meth:`geometry`)."""
        return self._geometry.get(key)

    def has_geometry(self, key: str) -> bool:
        """Whether run *key*'s mesh is built already."""
        return key in self._geometry

    def forget(self, key: str) -> None:
        """Close what was read of run *key* (and make a worker still reading for it
        keep nothing)."""
        with self._lock:
            self._generation[key] = self._generation.get(key, 0) + 1
        built = self._geometry.pop(key, None)
        if built is not None:
            built.states.stop()
        d3 = self._d3plots.pop(key, None)
        self._directories.pop(key, None)
        self._looks.pop(key, None)
        tree = self._trees.pop(key, None)
        if tree is not None:
            try:
                tree.close()
            except Exception:                    # noqa: BLE001 -- a reader may still hold it
                pass
        if d3 is not None:
            try:
                d3.close()
            except Exception:                    # noqa: BLE001 -- a view may still hold arrays
                pass

    def close(self) -> None:
        """Close every reader."""
        for key in list(set(self._d3plots) | set(self._geometry) | set(self._looks)
                        | set(self._trees)):
            self.forget(key)
