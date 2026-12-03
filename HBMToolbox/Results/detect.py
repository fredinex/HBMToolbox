"""What a run's files suggest about it before it is added: its unit system.

The numbers in the results state no units (:mod:`~HBMToolbox.Results.run`), so the
unit system is always the user's to say. What the files can do is **propose**
one, and say why -- the Add Run dialog shows the proposal and its reason, and
the user accepts or changes it:

1. The human body model's own PRIMER ``*UNITS`` card (``kg mm ms``), where it
   has one (:func:`stated_units`). Found by a byte search over the model file,
   not by parsing it: a whole HBM takes seconds to parse, the search a blink.
   Only the file itself is searched, not what it includes.
2. Otherwise the run's end time (:func:`units_from_end_time`): a crash or sled
   run lasts some 50 to 300 ms, so an end above 1 is counted in ms (kg-mm-ms)
   and one at or below 1 in s -- taken as t-mm-s, the usual system in seconds.
   kg-m-s is also in seconds, and the time alone cannot tell the two apart:
   the reason says so.
"""

from __future__ import annotations

import mmap
import re
from dataclasses import dataclass
from pathlib import Path

from HBMToolbox.Tools.units.dimension import SYSTEMS

#: The ``*UNITS`` card and its first data line (comment lines skipped).
_UNITS = re.compile(rb"(?im)^\*UNITS[^\n]*\n(?:\$[^\n]*\n)*([^\n]*)")


@dataclass(frozen=True)
class Proposal:
    """A unit system proposed for a run (``None``: none could be) and why."""

    units: str | None
    reason: str


def stated_units(model: str | Path | None) -> str | None:
    """The unit system a PRIMER ``*UNITS`` card in *model* names (a name of
    :data:`~HBMToolbox.Tools.units.dimension.SYSTEMS`), or ``None``."""
    if model is None:
        return None
    path = Path(model)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            found = _UNITS.search(data)
            line = found.group(1).decode("latin-1") if found else ""
    except (OSError, ValueError):
        return None
    if not line:
        return None
    fields = (line[0:10], line[10:20], line[20:30]) if "," not in line else line.split(",")[:3]
    names = tuple(f.strip().lower() for f in fields)
    for name, candidate in SYSTEMS.items():
        if tuple(u.lower() for u in candidate.primer_units) == names:
            return name
    return None


def units_from_end_time(end: float | None) -> str | None:
    """The unit system a run ending at *end* (in its own time unit) is most
    likely in: kg-mm-ms above 1, t-mm-s at or below; ``None`` for no end."""
    if end is None or not end > 0:
        return None
    return "kg-mm-ms" if end > 1.0 else "t-mm-s"


def propose_units(files, model: str | Path | None = None) -> Proposal:
    """The unit system to propose for the run *files* describe (a
    :class:`~HBMToolbox.Results.run.RunFiles`), with the HBM *model* file if one is
    named -- see the module's docstring for the order."""
    stated = stated_units(model)
    if stated is not None:
        return Proposal(stated, f"stated by the model's *UNITS card ({Path(model).name})")
    from .states import state_times

    try:
        found = state_times(files)
    except Exception as exc:                       # noqa: BLE001 -- a proposal, not a read
        return Proposal(None, f"not proposed: the state times could not be read ({exc})")
    if found is None or found.times.size == 0:
        return Proposal(None, "not proposed: no state times (no d3plot, no glstat)")
    end = float(found.times[-1])
    units = units_from_end_time(end)
    if units is None:
        return Proposal(None, f"not proposed: the run ends at {end:g}")
    if units == "kg-mm-ms":
        return Proposal(units, f"guessed: the run ends at {end:g} ({found.source}), in ms")
    return Proposal(units, f"guessed: the run ends at {end:g} ({found.source}), in s -- "
                           "t-mm-s or kg-m-s? The time cannot tell")
