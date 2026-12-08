"""A run: the result files of one simulation, its unit system and its time.

LS-DYNA writes a run into one directory, and the names say what is what --
``d3plot`` with ``d3plot01``, ``d3plot02`` ... after it, ``binout`` or, from an
MPP run, ``binout0000``, ``binout0001`` ..., ``d3hsp``, ``messag`` or (MPP)
``mes0000``, ``mes0001`` .... The input
deck is the one thing whose name is the user's. :func:`discover` reads a
directory (or a file in it) for all of them; what it cannot decide -- several
keyword files and nothing saying which one ran -- it leaves open and lists.

The numbers in the results state no units. A run in kg-mm-ms counts time in
ms, one in t-mm-s in s, and the same 60 is two different moments. A
:class:`Run` therefore carries its :class:`~HBMToolbox.Tools.units.UnitSystem`
-- said by the user, it cannot be read off the files -- and a time shift, and
turns its own times into seconds and back, so runs in different unit systems
can share one physical time.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from HBMToolbox.Tools.units.dimension import UnitSystem, system

#: Suffixes of a keyword deck.
DECK_SUFFIXES = (".k", ".key", ".dyn", ".kw")
#: Suffixes of a curve file (test data, exported curves).
CURVE_SUFFIXES = (".csv", ".txt")
#: The unit system a run is taken to be in when nobody says otherwise.
DEFAULT_UNITS = "kg-mm-ms"
#: How many lines of ``d3hsp`` are searched for the name of the input deck.
D3HSP_HEAD_LINES = 400

_D3PLOT = re.compile(r"d3plot(\d{2,})?")
_BINOUT = re.compile(r"binout(\d+)?")
_MES = re.compile(r"mes\d{4,}")


def _natural_key(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


@dataclass(frozen=True)
class RunFiles:
    """The files of one run; ``None`` / empty where the run has none.

    ``d3plot`` is the family's base member and ``d3plot_members`` the whole
    family in read order; ``binout`` the binout family. ``deck`` is the input
    deck when it could be decided, ``deck_candidates`` every keyword file of
    the directory (so a window can ask when ``deck`` is ``None``).
    ``d3plot`` is ``cpr_d3plot`` where the run has no ``d3plot`` but a
    compressed copy of one. ``mes`` are an MPP run's message files, one per process
    (:func:`HBMToolbox.Results.messages.read_messages` reads them with
    ``d3hsp`` and ``messag``).
    """

    directory: Path
    deck: Path | None = None
    deck_candidates: tuple[Path, ...] = ()
    d3plot: Path | None = None
    d3plot_members: tuple[Path, ...] = ()
    binout: tuple[Path, ...] = ()
    d3hsp: Path | None = None
    messag: Path | None = None
    curves: tuple[Path, ...] = ()
    mes: tuple[Path, ...] = ()

    @property
    def has_results(self) -> bool:
        """Whether there is anything to post-process (a d3plot or a binout)."""
        return self.d3plot is not None or bool(self.binout)

    def summary(self) -> str:
        """One line: what was found."""
        parts = []
        if self.deck:
            parts.append(f"deck {self.deck.name}")
        elif self.deck_candidates:
            parts.append(f"deck ? ({len(self.deck_candidates)} keyword files)")
        if self.d3plot:
            parts.append(f"d3plot ({_files(len(self.d3plot_members))})")
        if self.binout:
            parts.append(f"binout ({_files(len(self.binout))})")
        if self.curves:
            parts.append(f"{len(self.curves)} curve {'file' if len(self.curves) == 1 else 'files'}")
        return ", ".join(parts) or "no result files"


def _files(n: int) -> str:
    return "1 file" if n == 1 else f"{n} files"


def _d3plot_family(files: list[Path]) -> tuple[Path, ...]:
    """``d3plot`` and its continuations; where there is none, ``cpr_d3plot``
    and its own (the family the compressor writes)."""
    for prefix in ("", "cpr_"):
        base = [f for f in files if f.name == prefix + "d3plot"]
        if base:
            members = [f for f in files if f.name.startswith(prefix)
                       and (m := _D3PLOT.fullmatch(f.name[len(prefix):])) and m[1]]
            return (base[0], *sorted(members, key=_natural_key))
    return ()


def _binout_family(files: list[Path]) -> tuple[Path, ...]:
    # binout, or binout0000, binout0001 ... (``%nnn`` continuations are the
    # reader's: Lsda opens them beside each member it is given)
    return tuple(sorted((f for f in files if _BINOUT.fullmatch(f.name)), key=_natural_key))


def _deck_from_d3hsp(d3hsp: Path | None, candidates: tuple[Path, ...]) -> Path | None:
    """The one candidate whose name the head of ``d3hsp`` mentions, if exactly one is."""
    if d3hsp is None or not candidates:
        return None
    try:
        with open(d3hsp, encoding="latin-1", errors="replace") as fh:
            head = "".join(itertools.islice(fh, D3HSP_HEAD_LINES))
    except OSError:
        return None
    named = [c for c in candidates
             if re.search(r"(?<![\w.-])" + re.escape(c.name) + r"(?![\w.-])", head)]
    return named[0] if len(named) == 1 else None


def discover(path: str | Path) -> RunFiles:
    """The files of the run in *path* -- a directory, or any file in one.

    A keyword file given as *path* is the deck; so is the only keyword file of
    the directory, or the one ``d3hsp`` names. Otherwise ``deck`` stays
    ``None`` and ``deck_candidates`` lists them. Only the directory itself is
    searched, not its subdirectories.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    given = Path(path).expanduser()
    if not given.exists():
        raise FileNotFoundError(f"no such file or directory: {given}")
    directory = given if given.is_dir() else given.parent
    files = sorted((f for f in directory.iterdir() if f.is_file()), key=_natural_key)
    lower = {f: f.suffix.lower() for f in files}
    candidates = tuple(f for f in files if lower[f] in DECK_SUFFIXES)
    d3hsp = next((f for f in files if f.name == "d3hsp"), None)
    if given.is_file() and lower.get(given) in DECK_SUFFIXES:
        deck = given
    elif len(candidates) == 1:
        deck = candidates[0]
    else:
        deck = _deck_from_d3hsp(d3hsp, candidates)
    d3plot = _d3plot_family(files)
    return RunFiles(
        directory=directory,
        deck=deck,
        deck_candidates=candidates,
        d3plot=d3plot[0] if d3plot else None,
        d3plot_members=d3plot,
        binout=_binout_family(files),
        d3hsp=d3hsp,
        messag=next((f for f in files if f.name == "messag"), None),
        curves=tuple(f for f in files if lower[f] in CURVE_SUFFIXES),
        mes=tuple(f for f in files if _MES.fullmatch(f.name)),
    )


def _same_shape(values: np.ndarray):
    """A 0-d result as a float, any other as the array."""
    return float(values) if values.ndim == 0 else values


def time_unit(units: str | UnitSystem) -> str:
    """The name of the time unit of *units*: ``"ms"`` for kg-mm-ms, ``"s"`` for t-mm-s."""
    seconds = system(units).time
    for name, size in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if np.isclose(seconds, size, rtol=1e-9, atol=0.0):
            return name
    return f"{seconds:g} s"


def format_time(seconds: float, units: str | UnitSystem, digits: int = 4) -> str:
    """*seconds* as the time unit of *units* says it: ``format_time(0.0625, "kg-mm-ms")``
    is ``"62.5 ms"``, and a small value is written out (``"0.00005 s"``), not as
    ``5e-05``."""
    value = float(seconds) / system(units).time
    text = np.format_float_positional(value, precision=digits, unique=True,
                                      fractional=False, trim="-")
    return f"{text} {time_unit(units)}"


@dataclass(frozen=True)
class Run:
    """One run: its key (``"R1"``), a label, its files, unit system and time shift.

    ``time_shift`` is in seconds and is added to every time of the run once it
    is in seconds -- it aligns runs whose zero is not the same moment (a sled
    pulse started later, a test's trigger). Times *of the run* are in its own
    unit system's time unit, as its files hold them.

    ``id_offset`` is what to add to a model id to reach the id the run's
    result files use (``InjuryExtractor.id_offset``): the run may have
    included the human body model with an ``*INCLUDE_TRANSFORM``. Like the
    unit system it is a statement about the run's files, not about an
    evaluation -- evaluations hold model ids, and each run adds its offset
    to every one of them.

    ``model`` is the human body model file on its own (the keyword deck the
    evaluations' model ids belong to) -- not the
    run's input deck (``files.deck``), which includes it, maybe at an offset.

    ``occupant`` is who the run's model is (an id of
    :mod:`~HBMToolbox.InjuryExtractor.occupants`: ``"M50"``, ``"F05"``, ...),
    a statement about its files too: two runs of a study may be different
    models, and each is assessed against its own body's limits.

    ``key`` names the run among others (``"R1"``): what results read from it
    are filed under. How a viewer shows a run is the viewer's to add, in a
    subclass (a frozen dataclass: the ``with_*`` methods keep the subclass).
    """

    key: str
    files: RunFiles
    units: UnitSystem = field(default_factory=lambda: system(DEFAULT_UNITS))
    label: str = ""
    time_shift: float = 0.0
    id_offset: int = 0
    occupant: str = ""
    model: Path | None = None

    def __post_init__(self) -> None:
        from HBMToolbox.InjuryExtractor.occupants import DEFAULT, OCCUPANTS

        object.__setattr__(self, "units", system(self.units))
        object.__setattr__(self, "id_offset", int(self.id_offset))
        occupant = self.occupant or DEFAULT
        if occupant not in {o.id for o in OCCUPANTS}:
            raise ValueError(f"no occupant {occupant!r}; one of "
                             + ", ".join(o.id for o in OCCUPANTS))
        object.__setattr__(self, "occupant", occupant)
        if self.model is not None:
            object.__setattr__(self, "model", Path(self.model))
        if not self.label:
            object.__setattr__(self, "label", self.files.directory.name)

    @property
    def tag(self) -> str:
        """``"R1;"``: what goes before an id of this run (``R1;Pid 55000``)."""
        return f"{self.key};"

    def to_seconds(self, times):
        """The run's own *times* (a float, or an array for an array) as physical seconds."""
        return _same_shape(np.asarray(times, dtype=np.float64) * self.units.time
                           + self.time_shift)

    def from_seconds(self, seconds):
        """Physical *seconds* (a float, or an array for an array) as the run's own times."""
        return _same_shape((np.asarray(seconds, dtype=np.float64) - self.time_shift)
                           / self.units.time)

    def with_units(self, units: str | UnitSystem) -> Run:
        """This run said to be in *units* (the files are not touched)."""
        return replace(self, units=system(units))

    def with_time_shift(self, seconds: float) -> Run:
        """This run with its zero moved by *seconds*."""
        return replace(self, time_shift=float(seconds))

    def with_id_offset(self, offset: int) -> Run:
        """This run with model ids at *offset* in its result files."""
        return replace(self, id_offset=int(offset))

    def with_occupant(self, occupant: str) -> Run:
        """This run's model said to be *occupant* (``ValueError`` for an unknown one)."""
        return replace(self, occupant=occupant)

    def with_model(self, model: str | Path | None) -> Run:
        """This run with *model* as its human body model file."""
        return replace(self, model=Path(model) if model else None)

    def with_deck(self, deck: str | Path | None) -> Run:
        """This run with *deck* as its input deck (one of the candidates, or any file)."""
        return replace(self, files=replace(self.files, deck=Path(deck) if deck else None))
