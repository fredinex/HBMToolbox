"""The state times of a run: what its track on the shared time is made of.

A run with a d3plot is stepped through the d3plot's states -- what the 3D view
can show. One with only a binout gets the times of ``glstat`` (every run
writes it when it writes a binout at all), so its curves still have a time to
follow. The times are the run's own, in its unit system:
:meth:`~HBMToolbox.Results.run.Run.to_seconds` turns them into seconds.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass

import numpy as np

from .run import RunFiles


@dataclass(frozen=True)
class StateTimes:
    """The times of a run's states (its own units) and where they came from."""

    times: np.ndarray
    source: str          # "d3plot" or "binout"
    #: Why the source is not the d3plot although the run has one ("" otherwise).
    note: str = ""


def binout_pattern(files: RunFiles) -> str | None:
    """The glob :class:`~HBMToolbox.Tools.Binout` opens the run's binout family with."""
    if not files.binout:
        return None
    if len(files.binout) == 1 and files.binout[0].name == "binout":
        return glob.escape(str(files.binout[0]))
    return glob.escape(str(files.directory)) + "/binout[0-9]*"


def state_times(files: RunFiles) -> StateTimes | None:
    """The state times of the run *files* describe, or ``None`` if it has no results.

    The d3plot's when there is one, else the binout's ``glstat`` times. A
    d3plot the reader cannot read (an SPH or airbag-particle run, a truncated
    file) falls back to the binout, and :attr:`StateTimes.note` says why --
    the curves of such a run still have a time to follow.

    Raises
    ------
    HBMToolbox.Tools.D3plotError
        If the d3plot cannot be read and there is no binout to fall back to.
    OSError, KeyError
        If the binout cannot be read or holds no ``glstat``.
    """
    note = ""
    if files.d3plot is not None:
        from HBMToolbox.Tools import D3plot, D3plotError

        try:
            with D3plot(str(files.d3plot)) as d3:
                return StateTimes(np.array(d3.times, dtype=np.float64), "d3plot")
        except (D3plotError, OSError, ValueError) as exc:
            if not files.binout:
                raise
            note = f"the d3plot could not be read ({exc})"
    pattern = binout_pattern(files)
    if pattern is None:
        return None
    from HBMToolbox.Tools import Binout

    with Binout(pattern) as binout:
        if "glstat" not in binout.read():
            raise KeyError("the binout holds no glstat, so it has no state times")
        return StateTimes(np.array(binout.read("glstat", "time"), dtype=np.float64).ravel(),
                          "binout", note)
