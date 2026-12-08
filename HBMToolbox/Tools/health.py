"""Solver health: what the global output says about whether the run is sound.

A finished LS-DYNA run is not the same thing as a trustworthy one. The model can
reach termination while quietly generating energy at a bad contact, carrying a
tenth of its internal energy as hourglass, or running on mass that was scaled in
to keep the timestep up. None of that shows in the injury numbers; it shows in
``glstat`` and ``matsum``, which everyone reads by hand and in the same fixed
order. :class:`SolverHealth` reads them in that order instead.

What it looks at, and against what:

* **energy balance** -- the ratio of total to initial-plus-input energy, which
  should sit at 1;
* **hourglass energy** -- globally against peak internal energy, and per part
  from ``matsum``, since one bad part is invisible in the global number;
* **sliding-interface energy** -- magnitude against internal energy, and its
  *sign*, a negative value being energy a contact generated rather than absorbed;
* **added mass** -- how much mass scaling put in, and *when*. This is the one
  that usually matters: with mass scaling switched on the timestep is held
  constant by construction, so a flat timestep says nothing and the mass is
  where the trouble shows. Mass added at initialisation is a modelling choice;
  mass still going in halfway through the run is elements distorting until the
  solver has to scale them, and the two are the same number at the end of the
  run;
* **timestep** -- how far it collapsed from its initial value, and which element
  was controlling it when it did. Informative only where mass scaling is *off*;
* **eroded energy** -- how much energy left with deleted elements.

The coverage contract
---------------------
Every one of those depends on a channel the deck had to ask for. A missing
``*DATABASE_MATSUM`` must not read as "no part has an hourglass problem", so a
channel that is not in the binout is recorded as a :class:`~.report.Skip` and
:attr:`~.report.CheckReport.complete` goes False -- the same contract the mesh
checks state. ``ok and complete`` is the only combination that means the run
looks sound.

The evaluation window
---------------------
Every energy fraction is measured against the *peak* internal energy, which is
the right normaliser for a single impact and the wrong one for a run with
distinct phases: a settling pass followed by a crash puts the peak in the crash
and then judges the settling pass against it, so hourglass energy worth a tenth
of the settling pass's own internal energy disappears into a percent of the
crash's. The energy checks therefore take a window --
``SolverHealth(binout, window=(t0, t1))``, or ``run(window=...)`` to walk one run
phase by phase -- and everything they read, normalise by and report is restricted
to it, the way :mod:`HBMToolbox.ObjectiveRatings` takes its interval of
evaluation. The default is the whole run, and ``None`` at either end means "from
the first state" / "to the last".

Only the energy checks are windowed. Added mass and the timestep are statements
about the run as a whole -- the mass a window could report is the mass that had
gone in by its end, which is the total again -- so they keep reading the full
history, and :attr:`HealthReport.window` records what the energy checks actually
covered. Eroded energy is cumulative in the same way but *is* windowed, because
what it is worth as a fraction of internal energy is a question about a phase:
a window measures what had eroded by its end against that phase's internal
energy.

The curves behind the numbers
-----------------------------
Every metric here is one number off a history, and the history is what says
whether the number is the whole story -- a part at 11 % from the first
millisecond and one climbing there over the run are the same number and different
problems. The global histories are kept whole on :attr:`HealthReport.curves`; the
per-part energies cannot be, because an HBM is a thousand parts and keeping all
of them would mean holding a large fraction of ``matsum`` on a report that is
otherwise a page of numbers. So :attr:`HealthReport.part_curves` keeps a bounded
set -- the parts the verdict named, then the largest by internal energy up to
``part_curves`` of them -- together with how many parts it is *not* carrying, so
nothing reads as "these are the parts" when it is "these are the ones worth
drawing".

Two failures are outside what a binout can answer at all: **negative volumes** and
**error terminations**, which live in ``d3hsp``, ``messag`` and an MPP run's
``mes*`` files. A run that died on a negative volume can leave a binout whose
every channel looks reasonable up to the moment it stopped. Pass the run's
messages (:func:`HBMToolbox.Results.messages.read_messages`) as
``SolverHealth(binout, messages=...)`` and the report flags an error
termination, a missing termination line, every negative volume, out-of-range
forces or velocities and a NaN as issues. Without them
:meth:`HealthReport.summary` names both failures as not covered --
:attr:`~.report.CheckReport.complete` is about channels this check was pointed
at, and would stop meaning anything if a limitation of the input were folded
into it. Messages that were asked for but the run has no file of are a skip.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .report import CheckReport

#: Channel names to try, per quantity. LS-DYNA has renamed several of these
#: between releases, and a deck can be written by any of them; the first name
#: present in the binout wins, and none present is a skip, never a pass.
_ALIASES = {
    "time": ("time",),
    "internal_energy": ("internal_energy",),
    "kinetic_energy": ("kinetic_energy",),
    "hourglass_energy": ("hourglass_energy",),
    "sliding_energy": ("sliding_interface_energy", "sliding_energy",
                       "contact_energy"),
    "external_work": ("external_work", "external_energy"),
    "total_energy": ("total_energy",),
    "energy_ratio": ("energy_ratio", "ratio"),
    "spring_energy": ("spring_and_damper_energy", "spring_energy"),
    "damping_energy": ("system_damping_energy", "damping_energy"),
    "time_step": ("time_step", "timestep", "time_step_size", "dt"),
    "controlling_element": ("element_id", "controlling_element", "nzc"),
    "added_mass": ("added_mass",),
    "mass_increase": ("percent_increase", "percent_mass_increase",
                      "mass_increase_percent"),
    "eroded_internal_energy": ("eroded_internal_energy",),
    "eroded_kinetic_energy": ("eroded_kinetic_energy",),
    "ids": ("ids",),
}

#: What each issue kind means, for the summary block.
_KIND_DESC = {
    "energy_balance": "energy ratio away from 1 (energy created or lost)",
    "hourglass": "hourglass energy high against internal energy",
    "part_hourglass": "one part's hourglass energy high against its own internal energy",
    "sliding_energy": "sliding-interface energy high against internal energy",
    "negative_sliding": "negative sliding-interface energy (a contact generating energy)",
    "added_mass": "mass scaling added more mass than allowed",
    "added_mass_growth": "mass was still being scaled in during the run",
    "timestep_collapse": "timestep fell far below its initial value",
    "erosion": "energy lost with eroded elements",
    "short_run": "run stopped before its termination time",
    "error_termination": "the run ended in an error termination",
    "no_termination": "no termination line (the run was killed, or is still running)",
    "negative_volume": "an element's volume went negative",
    "out_of_range": "out-of-range forces or velocities at nodes",
    "nan": "NaN detected by the solver",
}


@dataclass(frozen=True)
class HealthLimits:
    """What counts as a finding. Defaults are the customary review thresholds.

    None of these is a standard. They are the numbers a crash analyst reaches for
    -- hourglass under 10 % of internal energy, mass scaling under 5 %, energy
    balance within 10 % -- and a house rule may well be stricter. Pass your own.

    Attributes
    ----------
    energy_ratio : float
        Tolerated ``|energy_ratio - 1|``.
    hourglass_fraction : float
        Tolerated peak hourglass energy as a fraction of peak internal energy.
    part_hourglass_fraction : float
        The same per part. It sits at the global figure rather than below it: one
        part hourglassing a tenth of *its own* internal energy is the same
        severity of finding as the model doing so, and a part is only reached by
        this check at all once the global number has been judged separately.
    part_energy_floor : float
        Below this fraction of the model's peak internal energy, a part is judged
        against the *model* rather than against itself: its own ratio would be
        two small numbers dividing into noise, but its hourglass energy can still
        matter to the model. No part goes unjudged either way.
    sliding_fraction : float
        Tolerated peak ``|sliding energy|`` as a fraction of peak internal energy.
    added_mass_percent : float
        Tolerated total percentage mass increase from mass scaling.
    added_mass_growth_percent : float
        Tolerated mass increase *after the first state*, in percentage points.
        Separate from the total because the two mean different things: mass
        put in at initialisation was asked for, mass still going in during the
        run was not.
    timestep_collapse : float
        Smallest tolerated ``min(dt) / dt[0]``.
    eroded_fraction : float
        Tolerated eroded energy as a fraction of peak internal energy.
    """

    energy_ratio: float = 0.10
    hourglass_fraction: float = 0.10
    part_hourglass_fraction: float = 0.10
    part_energy_floor: float = 0.01
    sliding_fraction: float = 0.10
    added_mass_percent: float = 5.0
    added_mass_growth_percent: float = 1.0
    timestep_collapse: float = 0.5
    eroded_fraction: float = 0.05


#: How many parts' energy histories :attr:`HealthReport.part_curves` keeps by
#: default. Not a :class:`HealthLimits` field: it decides nothing about the
#: verdict, only how much of the evidence behind it is carried out of the read.
#: Enough for the parts a review actually looks at, small enough that a
#: thousand-part model does not put a slab of ``matsum`` on the report.
PART_CURVES = 8


@dataclass
class PartCurves:
    """The per-part energies behind the ``matsum`` verdict, for the parts worth
    drawing.

    Every array runs over the states the check judged -- windowed with it, so
    what is drawn is what was measured. The parts are ordered as they are worth
    reading: the flagged ones first, worst first, then the largest by internal
    energy.

    Attributes
    ----------
    time : numpy.ndarray
        ``matsum``'s own time, ``(n_states,)``. Its output interval is its own
        and need not be ``glstat``'s.
    ids : numpy.ndarray
        The part ids kept, ``(n_drawn,)``.
    internal, hourglass : numpy.ndarray
        Their energies, ``(n_states, n_drawn)``.
    limit : numpy.ndarray
        The hourglass energy each part would have been flagged at, ``(n_drawn,)``
        -- the line the verdict actually drew. Which of the two rules produced it
        is :attr:`by_own`, and carrying the number rather than the rule is what
        lets a drawing of this be a drawing of the verdict.
    by_own : numpy.ndarray
        Whether the part was judged on its own internal energy (True) or on the
        model's, which is what happens below
        :attr:`HealthLimits.part_energy_floor`.
    flagged : numpy.ndarray
        Whether the part is one the report raised an issue for.
    n_parts : int
        How many parts ``matsum`` held -- which is not how many are here.
    """

    time: np.ndarray
    ids: np.ndarray
    internal: np.ndarray
    hourglass: np.ndarray
    limit: np.ndarray
    by_own: np.ndarray
    flagged: np.ndarray
    n_parts: int

    @property
    def n_drawn(self) -> int:
        return int(np.size(self.ids))

    @property
    def n_hidden(self) -> int:
        """Parts in ``matsum`` that are not carried here."""
        return max(0, int(self.n_parts) - self.n_drawn)

    def part(self, index: int) -> dict:
        """One part as a flat mapping -- id, its two histories, and how it was
        judged. The shape a drawing wants, without it indexing four arrays."""
        return {"id": int(self.ids[index]),
                "internal": self.internal[:, index],
                "hourglass": self.hourglass[:, index],
                "limit": float(self.limit[index]),
                "by_own": bool(self.by_own[index]),
                "flagged": bool(self.flagged[index])}


@dataclass(frozen=True)
class HealthIssue:
    """One thing the run did that it should not have.

    Attributes
    ----------
    kind : str
        Which check flagged it (see :data:`_KIND_DESC` for the set).
    value : float
        The measured quantity.
    limit : float
        What it was measured against.
    time : float or None
        When the worst value occurred, where the quantity is a history.
    part : int or None
        The part id, for per-part findings.
    detail : str
        The finding in words, already carrying the numbers.
    """

    kind: str
    value: float
    limit: float
    time: float | None = None
    part: int | None = None
    detail: str = ""

    def __str__(self) -> str:
        where = f" at t={self.time:g}" if self.time is not None else ""
        who = f" (part {self.part})" if self.part is not None else ""
        return f"{self.kind}{who}: {self.detail}{where}"


@dataclass
class HealthReport(CheckReport):
    """The result of :meth:`SolverHealth.run`.

    :attr:`metrics` holds the headline numbers whether or not anything was
    flagged -- a report that says "OK" is more useful when it also says what the
    energy ratio and the hourglass fraction actually were. Anything that could
    not be read is in :attr:`~.CheckReport.skipped`, never folded into
    :attr:`metrics` as a zero.
    """

    issues: list[HealthIssue] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    n_states: int = 0
    end_time: float | None = None
    #: ``(time, percent)`` for the mass scaling put in, or None where the deck
    #: did not write the channel. The *curve*, not a number: when the mass went
    #: in is the question a single percentage cannot answer, and with the
    #: timestep held constant by mass scaling it is the one worth asking.
    added_mass_history: tuple[np.ndarray, np.ndarray] | None = None
    #: The global histories the checks were computed from, by quantity name (the
    #: keys of :data:`_ALIASES`, plus ``energy_ratio`` even where it had to be
    #: derived). A quantity the binout did not carry is simply absent -- never a
    #: row of zeros. Kept because every metric here is one number off a curve,
    #: and the curve is what says whether that number is the whole story: a
    #: hourglass fraction of 9 % reached in the first millisecond and one reached
    #: at the end of a long run are the same metric and different models. Always
    #: the *whole* run, even where the checks were windowed: what says whether the
    #: window was the right one is what lies outside it.
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    #: What the run was judged against, so the report can be read -- or drawn --
    #: without the caller having to still hold the :class:`SolverHealth`.
    limits: HealthLimits = field(default_factory=HealthLimits)
    #: ``(t_start, t_end)`` the energy checks were evaluated over -- the states
    #: actually covered, not the window as asked for -- or None where they took
    #: the whole run. Every energy metric here, the peak internal energy they are
    #: measured against included, is a number about this interval and no other.
    window: tuple[float, float] | None = None
    #: How many states fell in that window; 0 where there is none, the whole run
    #: being :attr:`n_states`. Worth reading next to :attr:`window`: a window
    #: holding three states is one drawn too tight, and the metrics off it say
    #: little.
    window_states: int = 0
    #: The per-part energies behind the ``matsum`` verdict
    #: (:class:`PartCurves`), or None where there was no per-part check or no
    #: time to place it against. The one check whose history :attr:`curves`
    #: cannot hold, because there is one of it per part.
    part_curves: PartCurves | None = None
    #: The run's messages (:class:`~HBMToolbox.Results.messages.RunMessages`)
    #: the termination and negative-volume findings came from, or None where
    #: none were passed.
    messages: object | None = None

    def curve(self, quantity: str):
        """``(time, values)`` for one quantity, or ``None`` if it was not read.

        ``None`` covers both halves of "there is nothing to draw": the channel
        was absent, or it was present but does not line up with the time vector.
        """
        time = self.curves.get("time")
        values = self.curves.get(quantity)
        if time is None or values is None or np.shape(values) != np.shape(time):
            return None
        return time, values

    @property
    def ok(self) -> bool:
        """True if nothing was flagged -- which is not "the run is sound" unless
        :attr:`~.CheckReport.complete` too."""
        return not self.issues

    def by_kind(self, kind: str) -> list[HealthIssue]:
        """All issues of one ``kind``."""
        return [i for i in self.issues if i.kind == kind]

    def counts(self) -> dict[str, int]:
        """Number of issues per kind (only non-zero kinds)."""
        out: dict[str, int] = {}
        for issue in self.issues:
            out[issue.kind] = out.get(issue.kind, 0) + 1
        return out

    def worst(self, kind: str, n: int = 10) -> list[HealthIssue]:
        """The ``n`` issues of ``kind`` furthest past their limit."""
        def excess(i: HealthIssue) -> float:
            if i.limit == 0.0:
                return abs(i.value)
            return abs(i.value) / abs(i.limit)
        return sorted(self.by_kind(kind), key=excess, reverse=True)[:n]

    def summary(self) -> str:
        """A one-block textual summary: the headline numbers, then the findings."""
        end = f", ending at t={self.end_time:g}" if self.end_time is not None else ""
        header = f"solver health: {self.n_states} state(s){end}"
        if self.window is not None:
            header += (f"; energy over t={self.window[0]:g}..{self.window[1]:g} "
                       f"({self.window_states} state(s))")
        if not self.complete:
            header += f" ({self.coverage()})"
        lines = [header + (" -- OK" if self.ok
                           else f" -- {len(self.issues)} issue(s):")]
        for kind, count in sorted(self.counts().items()):
            lines.append(f"  {count:>7d}  {_KIND_DESC.get(kind, kind)}")
        if self.metrics:
            lines.append("  measured:")
            for name, value in sorted(self.metrics.items()):
                lines.append(f"    {name:<28} {value:.6g}")
        if self.messages is None or not self.messages.files:
            lines.append("  not covered by a binout: negative volumes, error "
                         "termination (d3hsp / messag)")
        else:
            lines.append(f"  messages: {self.messages.ending()}, "
                         f"{len(self.messages.errors)} error and "
                         f"{len(self.messages.warnings)} warning numbers")
        return "\n".join(lines)

    def warn(self, log=print) -> bool:
        """Emit a ``WARNING`` + :meth:`summary` when the run is flagged *or*
        incomplete, and return True; a clean and complete report logs nothing and
        returns False."""
        if self.ok and self.complete:
            return False
        log("WARNING: " + self.summary())
        return True


#: Passed as ``run(window=...)``'s default so that ``run()`` keeps the window the
#: instance was built with and ``run(window=None)`` can still say "the whole run".
_KEEP_WINDOW = object()


@dataclass(frozen=True)
class _Span:
    """The states an energy check looks at, and how to cut a channel down to them.

    A span with no window is the whole run, and :meth:`clip` is then the identity
    -- which is what keeps the windowed and unwindowed paths one path.

    The selection is by *time value*, not by index: ``matsum`` carries its own
    ``DT``, so the state numbers that bracket 20..60 ms in ``glstat`` are not the
    ones that bracket it in ``matsum``. Each branch therefore builds its own span
    over its own time channel.
    """

    #: The window as asked for, already normalised to floats (``-inf``/``inf``
    #: for an open end), or None for the whole run.
    window: tuple[float, float] | None
    #: The time channel the span cuts, or None where the branch has none.
    time: np.ndarray | None
    #: Which of those states fall in the window; None where there is nothing to
    #: select with, or where the whole run is taken.
    mask: np.ndarray | None

    @classmethod
    def build(cls, window, time) -> _Span:
        """A span over *time*, which may be None (a branch with no time channel)."""
        time = None if time is None else np.asarray(time, dtype=float).ravel()
        if window is None or time is None or time.size == 0:
            return cls(window, time, None)
        lo, hi = window
        return cls(window, time, (time >= lo) & (time <= hi))

    @property
    def whole_run(self) -> bool:
        return self.window is None

    @property
    def label(self) -> str:
        """The window in words, for a skip that has to say which one it was."""
        if self.window is None:
            return "the whole run"
        lo, hi = self.window
        start = "the first state" if lo == -np.inf else f"t={lo:g}"
        end = "the last state" if hi == np.inf else f"t={hi:g}"
        return f"{start} to {end}"

    @property
    def times(self):
        """The time vector the clipped channels are on, or None."""
        if self.time is None or self.whole_run or self.mask is None:
            return self.time
        return self.time[self.mask]

    @property
    def n_selected(self) -> int:
        if self.whole_run or self.mask is None:
            return 0 if self.time is None else int(self.time.size)
        return int(np.count_nonzero(self.mask))

    @property
    def covered(self):
        """``(t_first, t_last)`` of the states selected, or None if there are none."""
        times = self.times
        if times is None or times.size == 0:
            return None
        return float(times[0]), float(times[-1])

    def clip(self, values):
        """*values* restricted to the window, or None if it cannot be.

        None is never "nothing was wrong with it": the caller turns it into a
        skip, with :meth:`why` for the reason.
        """
        if values is None or self.whole_run:
            return values
        if self.mask is None or not self.mask.any():
            return None
        values = np.asarray(values)
        if values.shape[0] != self.mask.size:
            return None
        return values[self.mask]

    def why(self, values) -> str:
        """Why :meth:`clip` gave nothing back, in the words a skip wants."""
        if self.mask is None:
            return (f"no time channel to place the states in, so the evaluation "
                    f"window ({self.label}) cannot be applied")
        if not self.mask.any():
            return (f"no state falls in the evaluation window ({self.label}); "
                    f"the run covers t={self.time[0]:g} to t={self.time[-1]:g}")
        return (f"{np.shape(values)[0]} value(s) against the branch's "
                f"{self.mask.size} state(s), so the evaluation window "
                f"({self.label}) cannot be applied to it")


class SolverHealth:
    """Read a run's global output and say whether it looks sound.

    Parameters
    ----------
    binout : HBMToolbox.Tools.binout.Binout
        The run's binout. ``glstat`` carries almost everything; ``matsum`` adds
        the per-part breakdown, and its absence is reported, not assumed away.
    limits : HealthLimits, optional
        Thresholds; the defaults are the customary review values.
    window : tuple of float, optional
        ``(t_start, t_end)`` in model time units: the interval the *energy*
        checks are evaluated over, peak internal energy included. ``None`` -- the
        default -- is the whole run, and ``None`` for either end leaves that end
        where the run has it. Added mass and the timestep are not windowed; see
        the module docstring for why.
    messages : HBMToolbox.Results.messages.RunMessages, optional
        The run's message files, read. Flags an error termination, a missing
        termination line, each negative volume and a NaN; ``None`` (the
        default) leaves those two failures named as not covered.
    part_curves : int, optional
        How many parts' energy histories to keep on
        :attr:`HealthReport.part_curves` -- the flagged parts first, then the
        largest by internal energy. :data:`PART_CURVES` by default; 0 keeps
        none, which is what a caller that only wants the verdict wants on a
        thousand-part model.

    Raises
    ------
    ValueError
        If *window* is not two values, or does not run forwards.

    Examples
    --------
    ::

        from HBMToolbox.Tools import Binout, SolverHealth

        report = SolverHealth(Binout("binout*")).run()
        report.warn()                       # nothing printed if sound and complete
        report.metrics["hourglass_fraction"]

    A run with a settling pass in front of the impact, judged phase by phase
    rather than everything against the impact's peak::

        health = SolverHealth(Binout("binout*"))
        settling = health.run(window=(0.0, 0.02))
        impact = health.run(window=(0.02, None))
    """

    def __init__(self, binout, limits: HealthLimits | None = None,
                 window: tuple | None = None,
                 part_curves: int = PART_CURVES, messages=None) -> None:
        self.binout = binout
        self.messages = messages
        self.limits = limits or HealthLimits()
        self.window = self._as_window(window)
        self.part_curves = int(part_curves)

    @staticmethod
    def _as_window(window):
        """*window* as ``(lo, hi)`` floats, ``-inf``/``inf`` for an open end.

        Validated here rather than at the first comparison, so that a window the
        wrong way round is an error about the window and not an energy check that
        quietly found no states in it.
        """
        if window is None:
            return None
        try:
            lo, hi = window
        except (TypeError, ValueError):
            raise ValueError(
                f"window must be (t_start, t_end), got {window!r}") from None
        lo = -np.inf if lo is None else float(lo)
        hi = np.inf if hi is None else float(hi)
        if not lo < hi:
            raise ValueError(f"window ({lo:g}, {hi:g}) is empty: "
                             f"t_start must come before t_end")
        return lo, hi

    # -- reading -------------------------------------------------------------

    def _branches(self) -> list[str]:
        listing = self.binout.read()
        return list(listing) if isinstance(listing, Sequence) else []

    def _channels(self, branch: str) -> list[str]:
        try:
            listing = self.binout.read(branch)
        except (ValueError, KeyError, OSError):
            return []
        return [str(c) for c in listing] if isinstance(listing, Sequence) else []

    def _read(self, branch: str, quantity: str, available: Sequence[str]):
        """The first aliased channel for *quantity* as a 1-D float array.

        Returns ``None`` when the deck asked for none of them -- the caller turns
        that into a skip. Never a zero.
        """
        for name in _ALIASES.get(quantity, (quantity,)):
            if name in available:
                try:
                    data = np.asarray(self.binout.read(branch, name), dtype=float)
                except (ValueError, KeyError, OSError, TypeError):
                    continue
                return data.ravel() if data.ndim == 1 else data
        return None

    def _collect_curves(self, report, glstat: Sequence[str]) -> None:
        """Put every global history the checks read onto the report.

        One pass over the same ``_read`` the checks use, so what is drawn is what
        was judged and not a second reading of the file that might resolve a
        different alias. A quantity the binout does not carry is left out rather
        than stored empty -- the same rule the metrics follow.

        ``energy_ratio`` is added even when the channel is absent and the check
        had to derive it, because the derived ratio is the one the verdict came
        from; the skip that says it was derived is already on the report.
        """
        for quantity in _ALIASES:
            if quantity == "ids":
                continue
            values = self._read("glstat", quantity, glstat)
            if values is not None and np.ndim(values) == 1:
                report.curves[quantity] = np.asarray(values, dtype=float)
        if "energy_ratio" not in report.curves:
            derived = self._derive_energy_ratio(glstat)
            if derived is not None and np.ndim(derived) == 1:
                report.curves["energy_ratio"] = np.asarray(derived, dtype=float)

    # -- the checks ----------------------------------------------------------

    def _check_messages(self, report: HealthReport) -> None:
        """Termination, negative volumes and NaN from the run's message files."""
        messages = self.messages
        if messages is None:
            return
        report.messages = messages
        if not messages.files:
            report.skip("messages", "the run has no d3hsp, messag or mes* file")
            return
        end = messages.end_time
        if messages.termination == "error":
            first = messages.errors[0] if messages.errors else None
            why = f"; first error {first.line()}" if first else ""
            report.issues.append(HealthIssue(
                "error_termination", 1.0, 0.0, time=end,
                detail=f"error termination {messages.terminated_at}".rstrip() + why))
        elif messages.termination is None:
            report.issues.append(HealthIssue(
                "no_termination", 1.0, 0.0, time=end,
                detail="no file has a termination line"))
        for volume in messages.negative_volumes:
            report.issues.append(HealthIssue(
                "negative_volume", 1.0, 0.0, time=volume.time,
                detail=f"negative volume in {volume.line()} ({volume.where})"))
        for oor in messages.out_of_range:
            report.issues.append(HealthIssue(
                "out_of_range", float(len(oor.nodes)), 0.0, time=oor.time,
                detail=f"out-of-range {oor.kind} at {oor.line()} ({oor.where})"))
        if messages.nan:
            report.issues.append(HealthIssue(
                "nan", float(messages.nan), 0.0, time=end,
                detail=f"{messages.nan} 'NaN detected' line(s)"))

    #: What no binout can answer, named in every summary so that a clean report
    #: is not read as a wider claim than it makes.
    NOT_COVERED = ("negative volumes", "error termination")

    def run(self, window=_KEEP_WINDOW) -> HealthReport:
        """Run every check and return the :class:`HealthReport`.

        Parameters
        ----------
        window : tuple of float, optional
            Evaluate the energy checks over this interval instead of the one the
            instance was built with -- one run read phase by phase without
            re-opening the binout. ``None`` means the whole run explicitly.
        """
        window = (self.window if window is _KEEP_WINDOW
                  else self._as_window(window))
        report = HealthReport()
        self._check_messages(report)
        branches = self._branches()

        if "glstat" not in branches:
            report.skip("glstat", "branch not in the binout "
                                  "(no *DATABASE_GLSTAT in the deck)")
            self._check_parts(report, branches, peak_internal=None, window=window)
            return report

        glstat = self._channels("glstat")
        report.limits = self.limits
        self._collect_curves(report, glstat)
        time = self._read("glstat", "time", glstat)
        if time is None or time.size == 0:
            report.skip("glstat/time", "no time channel; nothing can be placed in time")
            time = None
        else:
            time = np.asarray(time, dtype=float).ravel()
            report.n_states = int(time.size)
            report.end_time = float(time[-1])

        # The energy checks run on the window; added mass and the timestep run
        # on the whole `time` vector, which is why both are carried from here.
        span = _Span.build(window, time)
        if window is not None:
            report.window = span.covered
            report.window_states = span.n_selected

        internal = self._read("glstat", "internal_energy", glstat)
        peak_internal = None
        if internal is None:
            report.skip("glstat/internal_energy",
                        "channel not in the binout; every energy fraction is "
                        "measured against it")
        else:
            internal = self._windowed(report, "glstat/internal_energy",
                                      internal, span)
        if internal is not None:
            peak_internal = float(np.max(np.abs(internal)))
            report.metrics["peak_internal_energy"] = peak_internal
            if peak_internal == 0.0:
                report.skip("glstat/internal_energy",
                            f"internal energy is zero over {span.label}; energy "
                            f"fractions would divide by it")
                peak_internal = None

        self._check_energy_balance(report, glstat, span)
        self._check_hourglass(report, glstat, span, peak_internal)
        self._check_sliding(report, glstat, span, peak_internal)
        self._check_added_mass(report, glstat, time)
        self._check_timestep(report, glstat, time)
        self._check_erosion(report, glstat, span, peak_internal)
        self._check_parts(report, branches, peak_internal, window)
        return report

    @staticmethod
    def _windowed(report, what: str, values, span: _Span):
        """*values* cut down to *span*, or None with the reason recorded.

        The one place the window turns into a skip: a channel that cannot be
        placed in the window is a channel this run did not judge, and the
        coverage contract says so rather than judging it over the whole run.
        """
        clipped = span.clip(values)
        if clipped is None:
            report.skip(what, span.why(values))
        return clipped

    @staticmethod
    def _as_part_history(data, n_parts: int):
        """Reshape a matsum channel to ``(n_states, n_parts)``, or None if it
        cannot be: the part axis is defined by the id count, not by the shape."""
        data = np.asarray(data, dtype=float)
        if n_parts <= 0 or data.size == 0 or data.size % n_parts:
            return None
        return data.reshape(-1, n_parts)

    @staticmethod
    def _at(time, index: int) -> float | None:
        return None if time is None or index >= time.size else float(time[index])

    def _check_energy_balance(self, report, glstat, span) -> None:
        """Total energy against what went in. Should be 1 and stay there.

        Derived first and windowed after, where it has to be derived at all: the
        ratio is referenced to what the *run* started with, and a window moves
        where the worst deviation is looked for, not what unity means.
        """
        ratio = self._read("glstat", "energy_ratio", glstat)
        derived = False
        if ratio is None:
            ratio = self._derive_energy_ratio(glstat)
            derived = ratio is not None
        if ratio is None:
            report.skip("energy balance",
                        "no energy_ratio channel, and the energies it would be "
                        "derived from are not all present")
            return
        ratio = self._windowed(report, "energy balance", ratio, span)
        if ratio is None:
            return

        worst = int(np.argmax(np.abs(ratio - 1.0)))
        deviation = float(abs(ratio[worst] - 1.0))
        report.metrics["energy_ratio_final"] = float(ratio[-1])
        report.metrics["energy_ratio_worst"] = float(ratio[worst])
        if derived:
            report.skip("glstat/energy_ratio",
                        "channel absent; the ratio was derived from the energy "
                        "channels instead, which omits any term not output")
        if deviation > self.limits.energy_ratio:
            report.issues.append(HealthIssue(
                "energy_balance", float(ratio[worst]), 1.0,
                self._at(span.times, worst), None,
                f"energy ratio reached {ratio[worst]:.4f}, "
                f"{deviation:.1%} from unity "
                f"(limit {self.limits.energy_ratio:.1%})"))

    def _derive_energy_ratio(self, glstat):
        """``total / (total[0] + external work)``, when the channels allow it."""
        parts = [self._read("glstat", q, glstat) for q in
                 ("kinetic_energy", "internal_energy")]
        if any(p is None for p in parts):
            return None
        # The two required channels have to line up before anything is added.
        # A channel that stops early -- a run that died mid-write, restarts
        # concatenated -- is not a ratio that can be derived, and saying so
        # leaves the "energy balance" skip to report it. Adding them anyway
        # raises a broadcast ValueError out of the whole check.
        if parts[0].shape != parts[1].shape:
            return None
        total = sum(p for p in parts)
        for optional in ("hourglass_energy", "sliding_energy", "spring_energy",
                         "damping_energy"):
            extra = self._read("glstat", optional, glstat)
            if extra is not None and extra.shape == total.shape:
                total = total + extra
        external = self._read("glstat", "external_work", glstat)
        # Shape-guarded like the optional energies above. A channel that stops
        # early -- a run that died mid-write, restarts concatenated -- would
        # otherwise broadcast against the total and take the whole check down
        # with a ValueError. Dropping it is what the absent-channel case already
        # does, and the derived-path skip already says the ratio "omits any term
        # not output" -- which is what a channel that stopped early amounts to.
        if external is not None and external.shape != total.shape:
            external = None
        base = total[0] + (external if external is not None else 0.0)
        base = np.where(np.abs(base) < 1e-30, np.nan, base)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = total / base
        return None if not np.any(np.isfinite(ratio)) else np.nan_to_num(ratio, nan=1.0)

    def _check_hourglass(self, report, glstat, span, peak_internal) -> None:
        hourglass = self._read("glstat", "hourglass_energy", glstat)
        if hourglass is None:
            report.skip("glstat/hourglass_energy",
                        "channel not in the binout; hourglass control was not "
                        "checked, not found sound")
            return
        hourglass = self._windowed(report, "glstat/hourglass_energy",
                                   hourglass, span)
        if hourglass is None:
            return
        if peak_internal is None:
            report.skip("hourglass fraction",
                        "no internal energy to measure hourglass against")
            return
        worst = int(np.argmax(np.abs(hourglass)))
        fraction = float(abs(hourglass[worst]) / peak_internal)
        report.metrics["hourglass_fraction"] = fraction
        if fraction > self.limits.hourglass_fraction:
            report.issues.append(HealthIssue(
                "hourglass", fraction, self.limits.hourglass_fraction,
                self._at(span.times, worst), None,
                f"hourglass energy peaked at {fraction:.1%} of peak internal "
                f"energy (limit {self.limits.hourglass_fraction:.1%})"))

    def _check_sliding(self, report, glstat, span, peak_internal) -> None:
        sliding = self._read("glstat", "sliding_energy", glstat)
        if sliding is None:
            report.skip("glstat/sliding_interface_energy",
                        "channel not in the binout; contact energy was not checked")
            return
        sliding = self._windowed(report, "glstat/sliding_interface_energy",
                                 sliding, span)
        if sliding is None:
            return
        if peak_internal is None:
            report.skip("sliding fraction",
                        "no internal energy to measure contact energy against")
            return
        worst = int(np.argmax(np.abs(sliding)))
        fraction = float(abs(sliding[worst]) / peak_internal)
        report.metrics["sliding_fraction"] = fraction
        most_negative = int(np.argmin(sliding))
        report.metrics["sliding_energy_min"] = float(sliding[most_negative])
        if fraction > self.limits.sliding_fraction:
            report.issues.append(HealthIssue(
                "sliding_energy", fraction, self.limits.sliding_fraction,
                self._at(span.times, worst), None,
                f"sliding-interface energy peaked at {fraction:.1%} of peak "
                f"internal energy (limit {self.limits.sliding_fraction:.1%})"))
        # Sign matters on its own: a contact that gives energy back is wrong in a
        # way that a merely large positive contact energy is not.
        threshold = -self.limits.sliding_fraction * peak_internal
        if sliding[most_negative] < threshold:
            report.issues.append(HealthIssue(
                "negative_sliding", float(sliding[most_negative]), threshold,
                self._at(span.times, most_negative), None,
                f"sliding-interface energy went to {sliding[most_negative]:.4g}, "
                f"energy generated by a contact rather than absorbed"))

    def _check_added_mass(self, report, glstat, time) -> None:
        """How much mass scaling added, and when it added it.

        Two findings, because there are two things to be wrong. The *total* is
        a modelling question -- a model standing on 8% added mass is not the
        model that was meshed. The *growth after the first state* is a
        behavioural one: mass put in at initialisation was asked for, and mass
        still going in at 60 ms is elements distorting until the solver has to
        scale them. At the end of the run the two are the same number, which is
        why the single percentage everyone quotes cannot tell them apart.
        """
        percent = self._read("glstat", "mass_increase", glstat)
        added = self._read("glstat", "added_mass", glstat)
        if added is not None:
            report.metrics["added_mass_final"] = float(added[-1])
        if percent is None:
            report.skip("glstat/percent_increase",
                        "channel not in the binout; mass scaling was not checked "
                        "(it is only written when mass scaling is switched on)")
            return
        if time is not None and time.size == percent.size:
            report.added_mass_history = (time, percent)

        initial, final = float(percent[0]), float(percent[-1])
        worst = int(np.argmax(np.abs(percent)))
        growth = final - initial
        report.metrics["added_mass_percent"] = float(percent[worst])
        report.metrics["added_mass_percent_initial"] = initial
        report.metrics["added_mass_percent_final"] = final
        report.metrics["added_mass_percent_growth"] = growth

        if abs(percent[worst]) > self.limits.added_mass_percent:
            report.issues.append(HealthIssue(
                "added_mass", float(percent[worst]),
                self.limits.added_mass_percent, self._at(time, worst), None,
                f"mass scaling added {percent[worst]:.2f}% mass "
                f"(limit {self.limits.added_mass_percent:.2f}%)"))
        if growth > self.limits.added_mass_growth_percent:
            report.issues.append(HealthIssue(
                "added_mass_growth", growth,
                self.limits.added_mass_growth_percent,
                self._at(time, self._crossed(percent, initial, growth)), None,
                f"{growth:.2f}% mass went in *during* the run, on top of the "
                f"{initial:.2f}% added at initialisation "
                f"(limit {self.limits.added_mass_growth_percent:.2f}%) -- "
                f"elements distorting rather than a mass-scaling setting"))

    @staticmethod
    def _crossed(percent, initial: float, growth: float) -> int:
        """Where the run-time growth was half done -- when the mass went in.

        The midpoint rather than the end: the end is always the last state, and
        says nothing about whether the mass arrived in one event or all the way
        through.
        """
        half = initial + 0.5 * growth
        reached = np.nonzero(percent >= half)[0]
        return int(reached[0]) if reached.size else int(percent.size - 1)

    def _check_timestep(self, report, glstat, time) -> None:
        dt = self._read("glstat", "time_step", glstat)
        if dt is None:
            report.skip("glstat/time_step",
                        "channel not in the binout; timestep collapse was not checked")
            return
        dt = np.abs(dt)
        initial = float(dt[0])
        smallest = int(np.argmin(dt))
        report.metrics["timestep_initial"] = initial
        report.metrics["timestep_min"] = float(dt[smallest])
        if initial <= 0.0:
            report.skip("timestep collapse",
                        "initial timestep is zero; there is nothing to compare against")
            return
        ratio = float(dt[smallest] / initial)
        report.metrics["timestep_ratio"] = ratio
        if ratio < self.limits.timestep_collapse:
            element = self._read("glstat", "controlling_element", glstat)
            who = ""
            if element is not None and smallest < element.size:
                who = f", controlled by element {int(element[smallest])}"
            report.issues.append(HealthIssue(
                "timestep_collapse", ratio, self.limits.timestep_collapse,
                self._at(time, smallest), None,
                f"timestep fell to {ratio:.1%} of its initial value "
                f"({dt[smallest]:.4g} from {initial:.4g}){who}"))

    def _check_erosion(self, report, glstat, span, peak_internal) -> None:
        """What left with deleted elements, against the internal energy it left.

        The channels are cumulative, so over a window this is what had eroded by
        its end rather than what eroded inside it -- measured against the window's
        own internal energy, which is the comparison that was worth windowing.
        """
        eroded = None
        for quantity in ("eroded_internal_energy", "eroded_kinetic_energy"):
            channel = self._read("glstat", quantity, glstat)
            if channel is None:
                continue
            eroded = channel if eroded is None else eroded + channel
        if eroded is None:
            report.skip("glstat eroded energy",
                        "no eroded-energy channels; element deletion was not checked")
            return
        eroded = self._windowed(report, "glstat eroded energy", eroded, span)
        if eroded is None:
            return
        if peak_internal is None:
            report.skip("eroded fraction",
                        "no internal energy to measure eroded energy against")
            return
        fraction = float(np.max(np.abs(eroded)) / peak_internal)
        report.metrics["eroded_fraction"] = fraction
        if fraction > self.limits.eroded_fraction:
            report.issues.append(HealthIssue(
                "erosion", fraction, self.limits.eroded_fraction, None, None,
                f"eroded elements carried off {fraction:.1%} of peak internal "
                f"energy (limit {self.limits.eroded_fraction:.1%})"))

    def _check_parts(self, report, branches, peak_internal, window=None) -> None:
        """Per-part hourglass, which the global figure can hide entirely.

        Windowed against ``matsum``'s *own* time channel: the branch carries its
        own output interval, so the states that bracket an interval here are not
        the ones that bracket it in ``glstat``, and a window applied by index
        would be a different window on each branch.
        """
        if "matsum" not in branches:
            report.skip("matsum", "branch not in the binout (no *DATABASE_MATSUM "
                                  "in the deck); no part was checked individually")
            return
        matsum = self._channels("matsum")
        ids = self._read("matsum", "ids", matsum)
        internal = self._read("matsum", "internal_energy", matsum)
        hourglass = self._read("matsum", "hourglass_energy", matsum)
        if ids is None or internal is None or hourglass is None:
            report.skip("matsum per-part hourglass",
                        "matsum lacks ids, internal_energy or hourglass_energy")
            return
        # A branch with one part comes back 1-D, so the part axis has to be put
        # back from the id count rather than guessed from the shape -- atleast_2d
        # would make a single part's history into one state of many parts.
        internal = self._as_part_history(internal, ids.size)
        hourglass = self._as_part_history(hourglass, ids.size)
        if internal is None or hourglass is None or internal.shape != hourglass.shape:
            report.skip("matsum per-part hourglass",
                        f"matsum arrays do not line up with the {ids.size} part id(s)")
            return

        # Read whether or not there is a window: the per-part curves are placed
        # against it, and matsum's output interval is its own.
        span = _Span.build(window, self._read("matsum", "time", matsum))
        clipped = [span.clip(values) for values in (internal, hourglass)]
        if any(values is None for values in clipped):
            # One skip, not one per channel: both fail for the same reason.
            report.skip("matsum per-part hourglass", span.why(internal))
            return
        internal, hourglass = clipped
        if window is not None and report.window is None:
            # No glstat to record it (`run` does that): matsum's span is then the
            # only account of what the window actually came to.
            report.window, report.window_states = span.covered, span.n_selected

        part_internal = np.max(np.abs(internal), axis=0)
        part_hourglass = np.max(np.abs(hourglass), axis=0)
        model_peak = peak_internal if peak_internal else float(part_internal.max())
        if model_peak <= 0.0:
            report.skip("matsum per-part hourglass",
                        "every part's internal energy is zero")
            return

        floor = self.limits.part_energy_floor * model_peak
        carries_energy = part_internal >= floor
        report.metrics["parts_total"] = float(ids.size)
        report.metrics["parts_above_energy_floor"] = float(
            np.count_nonzero(carries_energy))

        # A part carrying real energy is judged on its own ratio. One that is not
        # is judged on what its hourglass energy is worth to the *model*, so a
        # stiff little part quietly hourglassing is still caught -- and no part
        # goes unjudged, which on an HBM would mean hundreds of them.
        with np.errstate(divide="ignore", invalid="ignore"):
            own = np.where(carries_energy, part_hourglass / part_internal, 0.0)
        own = np.nan_to_num(own, nan=0.0, posinf=0.0)
        of_model = part_hourglass / model_peak

        own_flagged = carries_energy & (own > self.limits.part_hourglass_fraction)
        model_flagged = ~carries_energy & (of_model > self.limits.hourglass_fraction)
        for index in np.nonzero(own_flagged)[0]:
            report.issues.append(HealthIssue(
                "part_hourglass", float(own[index]),
                self.limits.part_hourglass_fraction, None, int(ids[index]),
                f"hourglass energy is {own[index]:.1%} of this part's own "
                f"internal energy "
                f"(limit {self.limits.part_hourglass_fraction:.1%})"))
        for index in np.nonzero(model_flagged)[0]:
            report.issues.append(HealthIssue(
                "part_hourglass", float(of_model[index]),
                self.limits.hourglass_fraction, None, int(ids[index]),
                f"hourglass energy is {of_model[index]:.1%} of the model's peak "
                f"internal energy, while the part itself carries almost none "
                f"(limit {self.limits.hourglass_fraction:.1%})"))
        if ids.size:
            report.metrics["part_hourglass_worst"] = float(
                np.maximum(own, np.where(carries_energy, 0.0, of_model)).max())

        # The energy each part would have been flagged at -- the line the verdict
        # drew, carried as a number so that a drawing of these curves is a
        # drawing of the verdict and not a second derivation of it.
        limit = np.where(carries_energy,
                         self.limits.part_hourglass_fraction * part_internal,
                         self.limits.hourglass_fraction * model_peak)
        # How far past its own limit each part is, which is what orders the
        # flagged ones when there are more of them than there is room for.
        # Guarded because a house rule may set a limit of zero, and then every
        # part is flagged and none of them has a finite excess.
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = np.where(
                carries_energy, own / self.limits.part_hourglass_fraction,
                of_model / self.limits.hourglass_fraction)
        excess = np.nan_to_num(excess, nan=0.0, posinf=np.finfo(float).max)
        report.part_curves = self._part_curves(
            span, ids, internal, hourglass, part_internal,
            limit, carries_energy, own_flagged | model_flagged, excess)

    def _part_curves(self, span, ids, internal, hourglass, part_internal,
                     limit, carries_energy, flagged, excess):
        """The histories of the parts worth drawing, or None if there is no time.

        A thousand-part HBM cannot carry a thousand histories out of the read, so
        this keeps the parts the verdict *named* -- worst first -- and then fills
        up to :attr:`part_curves` with the largest by internal energy, which are
        the ones a reader checks next. :attr:`PartCurves.n_hidden` says how many
        are not here, so the set never reads as the whole model.

        None where ``matsum`` carries no usable time channel: a history that
        cannot be placed in time is not one anything can draw, and it is no more
        a finding than an absent channel is.
        """
        time = span.times
        if self.part_curves <= 0 or time is None or time.size != internal.shape[0]:
            return None
        keep = self._parts_to_draw(flagged, excess, part_internal,
                                   self.part_curves)
        return PartCurves(
            time=np.asarray(time, dtype=float),
            # Back to integers: a part id is an id, and every caller that prints
            # one would otherwise have to undo the float the binout read gives.
            ids=np.asarray(ids, dtype=int)[keep],
            internal=internal[:, keep], hourglass=hourglass[:, keep],
            limit=np.asarray(limit, dtype=float)[keep],
            by_own=np.asarray(carries_energy, dtype=bool)[keep],
            flagged=np.asarray(flagged, dtype=bool)[keep],
            n_parts=int(np.size(ids)))

    @staticmethod
    def _parts_to_draw(flagged, excess, part_internal, budget: int):
        """Which parts to keep histories for: the flagged, then the largest.

        Two different questions in one list, and the order says which is which.
        A flagged part is there because the verdict named it, worst first -- and
        past the budget the *worst* flagged ones are the ones kept, not the first
        by id. The rest are the largest by internal energy: they are where a
        problem would matter most if the thresholds turned out to be generous,
        and they are what a reader compares the flagged ones against.
        """
        order = sorted(np.nonzero(flagged)[0].tolist(),
                       key=lambda i: -float(excess[i]))[:budget]
        if len(order) < budget:
            room = budget - len(order)
            order += [int(i) for i in np.argsort(-part_internal)
                      if not flagged[i]][:room]
        return np.asarray(order, dtype=int)
