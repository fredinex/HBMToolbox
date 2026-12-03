"""Injury criteria of curves, by the library's own functions -- nothing is implemented here.

:func:`hic_of` and :func:`bric_of` hand the *shown* data of curves (filters, transforms and
calculations applied) to :func:`HBMToolbox.InjuryExtractor.criteria.hic` and ``bric``, which
are imported only then. What this adds is what a curve does not carry: its **units**. A binout
or a CSV file states none, and HIC and BrIC depend on them -- so the caller names the unit
system the numbers are in (``kg-mm-ms``, the HBM default the library documents, ``t-mm-s`` or
``kg-m-s``, :func:`HBMToolbox.Tools.units.system_names`) and the constants the library asks
for follow from it through the library's own unit factors: one *g* in model units, the length
of a time unit in seconds, and BrIC's critical angular velocities (documented in rad/ms)
in the system's rate unit. The result says which it used.

The criteria are defined on filtered signals, by SAE J211 per *component*: filter the
components first (CFC 1000 for a head acceleration, CFC 180 for angular velocity), then form
the resultant -- ``Calculate / Resultant`` makes it from the filtered components, since a
calculation takes the shown data -- and rate that. A filter on the resultant is not the same
curve. The library has no a3ms (3 ms clip) criterion, so none is offered.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .crossplot import rediscretize_many

#: The unit system HIC and BrIC are computed in unless told otherwise (the library's default).
DEFAULT_SYSTEM = "kg-mm-ms"
#: Window lengths of the HIC variants, in milliseconds.
HIC_WINDOWS = {"HIC15": 15.0, "HIC36": 36.0}
#: Acceleration already in g, as test data usually is, and the seconds in its time unit. No
#: unit system has g as its acceleration unit, so these are offered beside the systems.
G_UNITS = {"acceleration in g, time in ms": 1e-3, "acceleration in g, time in s": 1.0}


#: The coarsest sampling step HIC is computed on without a warning, as a fraction of the
#: window: 0.1 ms for HIC15. SAE J211 asks for 10 kHz and more for a head acceleration.
HIC_FINEST_STEP = 1 / 150


def _resolution_notes(t: np.ndarray, window: float, window_ms: float) -> list[str]:
    """A note when the record is too coarse for a HIC of *window* (its time units)."""
    coarsest = float(np.max(np.diff(t)))
    if coarsest <= HIC_FINEST_STEP * window:
        return []
    return [f"The time resolution is not sufficient: the samples are up to {coarsest:g} time "
            f"units apart, more than {HIC_FINEST_STEP * window:g} ({HIC_FINEST_STEP:.4g} of "
            f"the {window_ms:g} ms window). The record is taken as linear between its "
            f"samples, which a measured or filtered pulse is not."]


def _resampled_note(times, t) -> list[str]:
    """A note when the curves were put on common points."""
    if all(len(x) == len(t) and np.array_equal(x, t) for x in times):
        return []
    return [f"The curves were put on common points: the samples of all of them over the "
            f"range they share ({len(t)} points, {t[0]:g} .. {t[-1]:g}); no sample is lost."]


@dataclass
class CriterionResult:
    """A criterion's value with the grounds for it."""

    name: str
    value: float
    system: str
    lines: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The result as text for a dialog or the clipboard."""
        out = [f"{self.name} = {self.value:.6g}", "", *self.lines, "",
               f"Units:       {self.system}"]
        out += ["", "Notes:", f"  The numbers of the curves are taken to be in {self.system}."]
        out += [f"  {n}" for n in self.notes]
        return "\n".join(out)


def unit_systems() -> list[str]:
    """The unit systems the criteria can be asked in."""
    from HBMToolbox.Tools import units

    return units.system_names()


def hic_units() -> list[str]:
    """What the numbers of an acceleration curve can be in: a unit system, or g."""
    return [*unit_systems(), *G_UNITS]


def constants(system_name: str = DEFAULT_SYSTEM) -> dict:
    """What the library's functions are given for a unit system: ``g`` (one *g* in
    acceleration units), ``time_unit`` (seconds in one time unit) and ``rate`` (the factor
    from rad/ms, the unit BrIC's critical values are documented in, to rad per time unit).
    For :data:`G_UNITS` ``g`` is 1 and there is no ``rate``: they say nothing of a rate."""
    from HBMToolbox.Tools import units

    if system_name in G_UNITS:
        return {"g": 1.0, "time_unit": G_UNITS[system_name], "rate": None, "name": system_name}
    target = units.system(system_name)
    return {"g": 9.81 * units.system("kg-m-s").factor(units.ACCELERATION, target),
            "time_unit": target.time,
            "rate": units.system("kg-mm-ms").factor(units.RATE, target),
            "name": target.name}


def hic_of(curve, window_ms: float = 15.0, system_name: str = DEFAULT_SYSTEM
           ) -> CriterionResult:
    """HIC of *curve* -- the **resultant** head acceleration -- over a window of
    *window_ms* milliseconds (15 for HIC15, 36 for HIC36), in unit system *system_name*.

    ``ValueError`` from the library if the curve is not a non-negative finite resultant or its
    time does not increase."""
    from HBMToolbox.InjuryExtractor.criteria import hic

    c = constants(system_name)
    window = window_ms * 1e-3 / c["time_unit"]
    t, a = np.asarray(curve.shown_x, float), np.asarray(curve.shown_y, float)
    result = hic(t, a, window=window, g=c["g"], time_unit=c["time_unit"])
    name = f"HIC{window_ms:g}"
    return CriterionResult(name, result.value, c["name"], [
        f"Interval:    t1 = {result.t1:g}, t2 = {result.t2:g}  (length {result.t2 - result.t1:g})",
        f"Window:      {window_ms:g} ms = {window:g} time units",
        f"One g:       {c['g']:.6g} acceleration units",
        f"Time unit:   {c['time_unit']:g} s", f"Samples:     {len(t)}"],
        ["The curve is taken as the resultant acceleration, filtered as the standard asks "
         "(components first), as shown.", *_resolution_notes(t, window, window_ms)])


def hic_of_components(curves, window_ms: float = 15.0, system_name: str = DEFAULT_SYSTEM
                      ) -> CriterionResult:
    """HIC of the resultant of three acceleration components (*curves*, each as shown:
    filter and transform applied first, as SAE J211 asks), put on common points first.
    A single measured channel with noise below zero is refused by :func:`hic_of`; its three
    components give the resultant the criterion is defined on."""
    from HBMToolbox.InjuryExtractor.criteria import hic

    curves = list(curves)
    if len(curves) != 3:
        raise ValueError("the resultant needs three components")
    c = constants(system_name)
    window = window_ms * 1e-3 / c["time_unit"]
    times = [np.asarray(x.shown_x, float) for x in curves]
    t, m = rediscretize_many(times, [np.asarray(x.shown_y, float) for x in curves])
    resultant = np.sqrt(np.sum(m * m, axis=1))
    result = hic(t, resultant, window=window, g=c["g"], time_unit=c["time_unit"])
    name = f"HIC{window_ms:g}"
    notes = ["The resultant of the three curves, each as shown (filtered first, as the "
             "standard asks)."]
    notes += _resampled_note(times, t) + _resolution_notes(t, window, window_ms)
    return CriterionResult(name, result.value, c["name"], [
        f"Interval:    t1 = {result.t1:g}, t2 = {result.t2:g}  (length {result.t2 - result.t1:g})",
        f"Window:      {window_ms:g} ms = {window:g} time units",
        f"One g:       {c['g']:.6g} acceleration units",
        f"Peak:        {np.nanmax(resultant):.6g}",
        f"Time unit:   {c['time_unit']:g} s", f"Samples:     {len(t)}"], notes)


def bric_of(omega_x, omega_y, omega_z, system_name: str = DEFAULT_SYSTEM) -> CriterionResult:
    """BrIC of three angular-velocity curves (about x, y, z, in that order), in unit system
    *system_name*. The curves are put on common points first (the samples of all three over
    the range they share, so that no component's peak is lost between the points of the
    others), and the result says so when that changed anything."""
    from HBMToolbox.InjuryExtractor.criteria import BRIC_CRITICAL, bric

    c = constants(system_name)
    if c["rate"] is None:
        raise ValueError(f"BrIC needs a unit system for its angular velocities, not "
                         f"{system_name!r}")
    curves = [omega_x, omega_y, omega_z]
    times = [np.asarray(x.shown_x, float) for x in curves]
    t, m = rediscretize_many(times, [np.asarray(x.shown_y, float) for x in curves])
    critical = tuple(v * c["rate"] for v in BRIC_CRITICAL)
    value = bric(m[:, 0], m[:, 1], m[:, 2], critical=critical)
    peaks = np.nanmax(np.abs(m), axis=0)
    lines = [f"Peak |w| about {axis}:  {p:.6g}  (critical {crit:.6g}, ratio {p / crit:.4f})"
             for axis, p, crit in zip("xyz", peaks, critical, strict=True)]
    lines.append(f"Samples:     {len(t)}")
    notes = _resampled_note(times, t)
    notes.append("The curves are taken as angular velocity about x, y and z, filtered as the "
                 "standard asks (CFC 180), in rad per time unit of the unit system.")
    return CriterionResult("BrIC", value, c["name"], lines, notes)
