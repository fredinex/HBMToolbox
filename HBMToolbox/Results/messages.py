"""A run's messages: how it ended, and what the solver complained about.

LS-DYNA says what went wrong in text files beside the results: ``d3hsp`` (the
whole printout, input echo included), ``messag`` from an SMP run, and
``mes0000``, ``mes0001`` ... -- one per process -- from an MPP run. Two
failures show nowhere else: a run that died on a **negative volume** or ended
in an **error termination** can leave a binout whose every channel looks
reasonable up to the moment it stopped.

:func:`read_messages` reads those files for the lines whose form is the same
across releases and reports what it found as :class:`RunMessages`:

* the **termination** line, ``N o r m a l    t e r m i n a t i o n`` or
  ``E r r o r   t e r m i n a t i o n``, with its time stamp -- and its
  absence, which means the run was killed or is still running;
* the numbered **messages**, ``*** Error 10144 (KEY+144)`` or
  ``*** Warning ...``, with the indented text under them, grouped by number;
* **negative volumes**: ``negative volume in solid element # 474 cycle 5857
  time 1.9296E-01``;
* ``NaN detected``;
* where the run got to: ``Problem time`` / ``Problem cycle`` of the closing
  statistics, else the last progress line (``37004 t 3.0001E+01 dt ...``), and
  the elapsed time.

Everything else in ``d3hsp`` -- the part table, the timestep listing -- has a
layout that changes between releases and is not read. A line that announces an
error or a negative volume but does not parse is not guessed at: it is kept on
:attr:`RunMessages.unrecognised`, so a format this reader does not know shows
up rather than reading as a clean run.

The same message reaches several files: ``d3hsp`` repeats what ``messag`` says,
and an MPP run's processes each write their own. Counts are therefore taken per
family -- ``d3hsp``, ``messag``, the ``mes`` files together -- and the largest
family's count is reported, so a message is not counted twice for being
written twice.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .run import RunFiles

#: How many distinct texts of one message number are kept as examples.
EXAMPLES = 3
#: How many continuation lines a message's text may have; past that the block
#: is taken to have ended (``d3hsp`` follows a message with anything).
MAX_TEXT_LINES = 12
#: How many unrecognised lines are kept (the count is kept in full).
MAX_UNRECOGNISED = 20

_TERMINATION = re.compile(r"^\s*(N o r m a l|E r r o r)\s+t e r m i n a t i o n\b\s*(.*)$")
_HEADER = re.compile(r"^\s*\*\*\*\s*(Error|Warning)\s+(\d+)\s*(?:\((\w+\+\d+)\))?\s*(.*)$",
                     re.IGNORECASE)
_HEADER_LIKE = re.compile(r"^\s*\*\*\*\s*(error|warning)\b", re.IGNORECASE)
_TIME_REACHED = re.compile(r"\*\*\*\s*termination time reached\s*\*\*\*", re.IGNORECASE)
_NEGATIVE = re.compile(
    r"negative volume in (\w+) element\s*(?:#|no\.?|number)?\s*(\d+)"
    r"(?:\s+cycle\s+(\d+))?(?:\s+time\s+([-+.\dEe]+))?", re.IGNORECASE)
_PROBLEM_TIME = re.compile(r"^\s*Problem time\s*=\s*([-+.\dEe]+)")
_PROBLEM_CYCLE = re.compile(r"^\s*Problem cycle\s*=\s*(\d+)")
_PROGRESS = re.compile(r"^\s*(\d+)\s+t\s+([-+.\dEe]+)\s+dt\s+([-+.\dEe]+)")
_ELAPSED = re.compile(r"^\s*Elapsed time\s+(\d+)\s+second")
_STAMP = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}:\d{2}")
_MES = re.compile(r"mes\d{4,}")


def _float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class Message:
    """One numbered message, with every time it was written.

    Attributes
    ----------
    severity : str
        ``"error"`` or ``"warning"``.
    number : int
        The message number (``10144``).
    code : str
        The code in brackets (``"KEY+144"``), ``""`` where none was written.
    count : int
        How often it was written (see the module docstring for how families
        are counted).
    texts : tuple of str
        Up to :data:`EXAMPLES` distinct texts, in the order first met; a text
        is the indented lines under the header, joined by spaces.
    where : str
        ``file:line`` of its first occurrence.
    """

    severity: str
    number: int
    code: str
    count: int
    texts: tuple[str, ...]
    where: str

    @property
    def text(self) -> str:
        """The first text written for it (``""`` if none was)."""
        return self.texts[0] if self.texts else ""

    def line(self) -> str:
        """One line: number, code, count and the first text."""
        code = f" ({self.code})" if self.code else ""
        times = f" x{self.count}" if self.count > 1 else ""
        return f"{self.number}{code}{times}: {self.text or '(no text)'}"


@dataclass(frozen=True)
class NegativeVolume:
    """An element whose volume went negative.

    ``kind`` is the element type as written (``"solid"``, ``"shell"`` ...);
    ``cycle`` and ``time`` are ``None`` where the line did not give them.
    """

    element: int
    kind: str
    cycle: int | None
    time: float | None
    where: str

    def line(self) -> str:
        when = []
        if self.cycle is not None:
            when.append(f"cycle {self.cycle}")
        if self.time is not None:
            when.append(f"t={self.time:g}")
        return f"{self.kind} element {self.element}" + (f" at {', '.join(when)}" if when else "")


@dataclass(frozen=True)
class RunMessages:
    """What a run's message files say; see the module docstring.

    Attributes
    ----------
    files : tuple of Path
        The files read. Empty means there was nothing to read, and nothing here
        is a statement about the run.
    termination : str or None
        ``"normal"``, ``"error"``, or ``None`` when no file has a termination
        line (the run was killed, or is still running). One error termination
        in any file makes it ``"error"``.
    terminated_at : str
        The time stamp on that line, as written.
    time_reached : bool
        Whether ``*** termination time reached ***`` was written.
    problem_time, problem_cycle : float, int or None
        From the closing statistics.
    last_cycle : tuple or None
        ``(cycle, time)`` of the last progress line.
    elapsed : float or None
        Seconds, from ``Elapsed time``.
    messages : tuple of Message
        Errors first, then warnings, each by number.
    negative_volumes : tuple of NegativeVolume
        One per element and cycle, in the order met.
    nan : int
        How many ``NaN detected`` lines there were.
    unrecognised : tuple of str
        Up to :data:`MAX_UNRECOGNISED` ``file:line: text`` lines that look like
        an error or a negative volume but did not parse.
    n_unrecognised : int
        How many such lines there were in all.
    """

    files: tuple[Path, ...] = ()
    termination: str | None = None
    terminated_at: str = ""
    time_reached: bool = False
    problem_time: float | None = None
    problem_cycle: int | None = None
    last_cycle: tuple[int, float] | None = None
    elapsed: float | None = None
    messages: tuple[Message, ...] = ()
    negative_volumes: tuple[NegativeVolume, ...] = ()
    nan: int = 0
    unrecognised: tuple[str, ...] = ()
    n_unrecognised: int = 0

    @property
    def errors(self) -> tuple[Message, ...]:
        return tuple(m for m in self.messages if m.severity == "error")

    @property
    def warnings(self) -> tuple[Message, ...]:
        return tuple(m for m in self.messages if m.severity == "warning")

    @property
    def end_time(self) -> float | None:
        """Where the run got to: ``Problem time``, else the last progress line."""
        if self.problem_time is not None:
            return self.problem_time
        return self.last_cycle[1] if self.last_cycle else None

    @property
    def ok(self) -> bool:
        """Normal termination, no error message, no negative volume, no NaN.

        False too when no file was read: nothing here then says the run is sound.
        """
        return (bool(self.files) and self.termination == "normal" and not self.errors
                and not self.negative_volumes and not self.nan)

    def ending(self) -> str:
        """How the run ended, in words."""
        if not self.files:
            return "no message files"
        if self.termination is None:
            how = "no termination line (killed, or still running)"
        else:
            how = f"{self.termination} termination"
            if self.terminated_at:
                how += f" {self.terminated_at}"
        where = []
        if self.end_time is not None:
            where.append(f"t={self.end_time:g}")
        cycle = (self.problem_cycle if self.problem_cycle is not None
                 else self.last_cycle[0] if self.last_cycle else None)
        if cycle is not None:
            where.append(f"cycle {cycle}")
        return how + (f" at {', '.join(where)}" if where else "")

    def summary(self, limit: int = 10) -> str:
        """A block of text: the ending, then errors, negative volumes, warnings."""
        names = ", ".join(f.name for f in self.files[:4])
        if len(self.files) > 4:
            names += f", ... ({len(self.files)} files)"
        head = f"run messages ({names or 'none'}): {self.ending()}"
        lines = [head + (" -- OK" if self.ok else "")]
        errors, warnings = self.errors, self.warnings
        if errors:
            lines.append(f"  errors ({sum(m.count for m in errors)}):")
            lines += [f"    {m.line()}" for m in errors[:limit]]
            if len(errors) > limit:
                lines.append(f"    ... {len(errors) - limit} more numbers")
        if self.negative_volumes:
            nv = self.negative_volumes
            lines.append(f"  negative volumes ({len(nv)}):")
            lines += [f"    {v.line()}" for v in nv[:limit]]
            if len(nv) > limit:
                lines.append(f"    ... {len(nv) - limit} more")
        if self.nan:
            lines.append(f"  NaN detected ({self.nan} lines)")
        if warnings:
            frequent = sorted(warnings, key=lambda m: -m.count)
            lines.append(f"  warnings ({sum(m.count for m in warnings)} of "
                         f"{len(warnings)} numbers, most frequent first):")
            lines += [f"    {m.line()}" for m in frequent[:limit]]
            if len(frequent) > limit:
                lines.append(f"    ... {len(frequent) - limit} more numbers")
        if self.n_unrecognised:
            lines.append(f"  not recognised ({self.n_unrecognised} lines):")
            lines += [f"    {u}" for u in self.unrecognised[:limit]]
        if self.elapsed is not None:
            lines.append(f"  elapsed {self.elapsed:g} s")
        return "\n".join(lines)


# -- reading ---------------------------------------------------------------------


@dataclass
class _Tally:
    """What one file family said: counts and first sightings."""

    counts: dict[tuple[str, int], int] = field(default_factory=dict)
    negative: dict[tuple[int, int | None], NegativeVolume] = field(default_factory=dict)
    nan: int = 0


@dataclass
class _State:
    termination: str | None = None
    terminated_at: str = ""
    time_reached: bool = False
    problem_time: float | None = None
    problem_cycle: int | None = None
    last_cycle: tuple[int, float] | None = None
    elapsed: float | None = None
    codes: dict[tuple[str, int], str] = field(default_factory=dict)
    texts: dict[tuple[str, int], list[str]] = field(default_factory=dict)
    first: dict[tuple[str, int], str] = field(default_factory=dict)
    unrecognised: list[str] = field(default_factory=list)
    n_unrecognised: int = 0

    def odd(self, where: str, text: str) -> None:
        self.n_unrecognised += 1
        if len(self.unrecognised) < MAX_UNRECOGNISED:
            self.unrecognised.append(f"{where}: {text.strip()}")


def _family(path: Path) -> str:
    return "mes" if _MES.fullmatch(path.name) else path.name


def _scan(path: Path, state: _State, tally: _Tally) -> None:
    """Read one file into *state* (run-wide) and *tally* (its family's counts)."""
    name = path.name
    open_key: tuple[str, int] | None = None   # the message whose text is being read
    body: list[str] = []

    def close() -> None:
        nonlocal open_key, body
        if open_key is not None:
            text = " ".join(body)
            known = state.texts.setdefault(open_key, [])
            if text and text not in known and len(known) < EXAMPLES:
                known.append(text)
        open_key, body = None, []

    with open(path, encoding="latin-1", errors="replace") as fh:
        for number, line in enumerate(fh, 1):
            stripped = line.strip()
            if open_key is not None:
                # The text of a message: the lines up to a blank line (once there
                # is text), the next header, a termination or progress line, or
                # MAX_TEXT_LINES. A text line is still read for what it says (a
                # negative volume, NaN), so nothing below is skipped for it.
                if "***" in line or _TERMINATION.match(line) or _PROGRESS.match(line):
                    close()
                elif not stripped:
                    if body:
                        close()
                    continue
                elif len(body) < MAX_TEXT_LINES:
                    body.append(stripped)
                else:
                    close()
            if not stripped:
                continue
            where = f"{name}:{number}"
            if "***" in line:
                if m := _HEADER.match(line):
                    key = (m[1].lower(), int(m[2]))
                    tally.counts[key] = tally.counts.get(key, 0) + 1
                    state.first.setdefault(key, where)
                    if m[3]:
                        state.codes.setdefault(key, m[3])
                    open_key, body = key, ([m[4].strip()] if m[4].strip() else [])
                    continue
                if _TIME_REACHED.search(line):
                    state.time_reached = True
                    continue
                if _HEADER_LIKE.match(line):
                    state.odd(where, line)
                    continue
            if "t e r m i n a t i o n" in line and (m := _TERMINATION.match(line)):
                kind = "normal" if m[1].startswith("N") else "error"
                if state.termination != "error":
                    state.termination = kind
                    stamp = _STAMP.search(m[2])
                    state.terminated_at = stamp[0] if stamp else m[2].strip()
                continue
            lowered = line.lower()
            if "negative volume" in lowered:
                if m := _NEGATIVE.search(line):
                    cycle = int(m[3]) if m[3] else None
                    key = (int(m[2]), cycle)
                    tally.negative.setdefault(key, NegativeVolume(
                        element=int(m[2]), kind=m[1].lower(), cycle=cycle,
                        time=_float(m[4]), where=where))
                else:
                    state.odd(where, line)
                continue
            if "nan detected" in lowered:
                tally.nan += 1
                continue
            if stripped[0].isdigit():
                if " dt " in line and (m := _PROGRESS.match(line)):
                    # the furthest one: every file of a run has its own
                    time, cycle = _float(m[2]), int(m[1])
                    if time is not None and (state.last_cycle is None
                                             or cycle >= state.last_cycle[0]):
                        state.last_cycle = (cycle, time)
                continue
            if stripped.startswith("Problem "):
                if m := _PROBLEM_TIME.match(line):
                    state.problem_time = _float(m[1])
                elif m := _PROBLEM_CYCLE.match(line):
                    state.problem_cycle = int(m[1])
                continue
            if stripped.startswith("Elapsed time") and (m := _ELAPSED.match(line)):
                state.elapsed = float(m[1])
    close()


def _paths(source) -> tuple[Path, ...]:
    """The message files of *source*: a RunFiles, a directory, a file, or paths."""
    from .run import RunFiles, discover

    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.is_file() and (path.name in ("d3hsp", "messag") or _MES.fullmatch(path.name)):
            return (path,)
        source = discover(path)
    if isinstance(source, RunFiles):
        found = [source.d3hsp, source.messag, *source.mes]
        return tuple(p for p in found if p is not None)
    return tuple(Path(p).expanduser() for p in source)


def read_messages(source: RunFiles | str | Path | Iterable[str | Path]) -> RunMessages:
    """Read a run's message files.

    Parameters
    ----------
    source
        A :class:`~HBMToolbox.Results.run.RunFiles`, a run directory (or any
        file in it: its ``d3hsp``, ``messag`` and ``mes*`` are read), one
        message file, or a list of files to read.

    Returns
    -------
    RunMessages
        With ``files`` empty when the run has none.

    Raises
    ------
    FileNotFoundError
        If a path does not exist.
    """
    paths = _paths(source)
    state = _State()
    tallies: dict[str, _Tally] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        _scan(path, state, tallies.setdefault(_family(path), _Tally()))

    # Each family states the same messages: the largest count of any family.
    counts: dict[tuple[str, int], int] = {}
    negative: dict[tuple[int, int | None], NegativeVolume] = {}
    for tally in tallies.values():
        for key, n in tally.counts.items():
            counts[key] = max(counts.get(key, 0), n)
        for key, volume in tally.negative.items():
            negative.setdefault(key, volume)
    order = {"error": 0, "warning": 1}
    messages = tuple(
        Message(severity=sev, number=num, code=state.codes.get((sev, num), ""),
                count=counts[(sev, num)], texts=tuple(state.texts.get((sev, num), ())),
                where=state.first[(sev, num)])
        for sev, num in sorted(counts, key=lambda k: (order.get(k[0], 2), k[1])))
    return RunMessages(
        files=paths,
        termination=state.termination,
        terminated_at=state.terminated_at,
        time_reached=state.time_reached,
        problem_time=state.problem_time,
        problem_cycle=state.problem_cycle,
        last_cycle=state.last_cycle,
        elapsed=state.elapsed,
        messages=messages,
        negative_volumes=tuple(negative.values()),
        nan=max((t.nan for t in tallies.values()), default=0),
        unrecognised=tuple(state.unrecognised),
        n_unrecognised=state.n_unrecognised,
    )
