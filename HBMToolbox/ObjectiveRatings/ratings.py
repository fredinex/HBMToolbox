"""The shape a rating has, whichever metric produced it.

An objective rating is one number, and the number is the least interesting thing
about it. A rating of 0.83 is not a fact about two curves; it is a fact about two
curves *over an interval*, *at a sampling rate*, *under a set of constants*, and a
reader who is handed only the 0.83 cannot tell a good correlation from a good
choice of interval. So :class:`Rating` carries the number together with everything
that produced it -- the sub-scores and their weights, the interval actually rated,
how many samples that was -- and :attr:`Rating.notes` records where the result is
known to depart from the reference implementation it was verified against.

That last part is the same contract :mod:`HBMToolbox.Tools.report` states for the
mesh checks. A check must say what it did not look at; a rating must say what it
could not reproduce. Both fail the same way otherwise: silence read as a pass.

Metrics register themselves here, so adding one is a module that calls
:func:`register` -- see :mod:`~HBMToolbox.ObjectiveRatings.iso18571`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SubScore:
    """One component of a rating, with the weight it carried into the total.

    Attributes
    ----------
    name : str
        Short identifier (``"corridor"``, ``"phase"``, ...).
    value : float
        The sub-score, on 0..1 for every metric implemented here.
    weight : float
        Its weight in the overall rating. ``0.0`` marks a component that was
        computed for information but not combined.
    detail : dict
        Whatever the component wants to expose about how it got there -- the
        corridor half-widths, the phase shift and its correlation, an error
        ratio. Diagnostic only; nothing reads it back.
    """

    name: str
    value: float
    weight: float = 0.0
    detail: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.name} {self.value:.4f} (w={self.weight:g})"


@dataclass
class Rating:
    """What a metric returns: the number, and the grounds for it.

    Attributes
    ----------
    method : str
        Registered name of the metric that produced this (``"iso18571"``).
    value : float
        The overall rating, 0..1.
    grade : str or None
        The metric's verbal band for :attr:`value` (ISO 18571: ``"Excellent"`` /
        ``"Good"`` / ``"Fair"`` / ``"Poor"``), or ``None`` if it defines none.
    subscores : tuple of SubScore
        The components, in the order the metric combines them.
    interval : tuple of float
        ``(t_min, t_max)`` actually rated -- not necessarily what was asked for,
        since the interval is clipped to the domain both curves share.
    n_samples : int
        Number of samples in that interval, both curves being on one grid.
    notes : list of str
        Known departures and caveats -- an interval that had to be clipped, a
        component whose reference behaviour could not be reproduced exactly.
        Empty is the claim that nothing needed saying.

    Examples
    --------
    >>> r = Rating("demo", 0.9, "Good", (SubScore("corridor", 0.9, 1.0),),
    ...            (0.0, 1.0), 11)
    >>> r["corridor"].value
    0.9
    >>> r.complete
    True
    """

    method: str
    value: float
    grade: str | None
    subscores: tuple[SubScore, ...]
    interval: tuple[float, float]
    n_samples: int
    notes: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> SubScore:
        """The sub-score called *name* (``KeyError`` if the metric has none)."""
        for s in self.subscores:
            if s.name == name:
                return s
        raise KeyError(name)

    @property
    def complete(self) -> bool:
        """True when nothing had to be noted about how the rating was reached.

        Note what this does *not* claim: that the rating is good. That is
        :attr:`value`. This says only that the number means what the metric says
        it means -- cf. :attr:`HBMToolbox.Tools.report.CheckReport.complete`.
        """
        return not self.notes

    def summary(self) -> str:
        """One line: the total, the grade, the components and any caveat."""
        parts = ", ".join(f"{s.name} {s.value:.4f}" for s in self.subscores)
        grade = f" [{self.grade}]" if self.grade else ""
        t0, t1 = self.interval
        line = (f"{self.method} {self.value:.4f}{grade} -- {parts} "
                f"over [{t0:g}, {t1:g}] ({self.n_samples} samples)")
        if self.notes:
            line += f" -- {len(self.notes)} note(s): {'; '.join(self.notes)}"
        return line


#: Registered metrics, by name. Populated by :func:`register` at import.
_METHODS: dict[str, Callable[..., Rating]] = {}


def register(name: str, fn: Callable[..., Rating]) -> None:
    """Make *fn* available as ``method=name`` to :func:`rate`.

    Raises
    ------
    ValueError
        If *name* is already registered. Metrics are identities, not defaults:
        silently replacing one would change what a stored rating means.
    """
    if name in _METHODS:
        raise ValueError(f"objective rating method {name!r} is already registered")
    _METHODS[name] = fn


def methods() -> tuple[str, ...]:
    """The registered metric names, sorted.

    Examples
    --------
    >>> "iso18571" in methods()
    True
    """
    return tuple(sorted(_METHODS))


def rate(test, cae, method: str = "iso18571", **kwargs) -> Rating:
    """Rate *cae* against reference *test* with the named metric.

    Parameters
    ----------
    test, cae : tuple of array_like
        ``(time, value)`` for the reference (test) and the analysed (CAE) curve.
    method : str
        A name from :func:`methods`.
    **kwargs
        Passed through to the metric (interval, constants, ...).

    Returns
    -------
    Rating

    Raises
    ------
    KeyError
        If *method* is not registered -- the message lists what is.
    """
    try:
        fn = _METHODS[method]
    except KeyError:
        raise KeyError(
            f"unknown objective rating method {method!r}; "
            f"registered: {', '.join(methods()) or '(none)'}"
        ) from None
    return fn(test, cae, **kwargs)
