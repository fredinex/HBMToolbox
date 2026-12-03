"""The signals of a run, as a case's configuration asks for them.

A case file's ``[signals.<name>]`` tables say what to read from a run's binout
and how to make one curve of it; this module does it, with nothing specific to
a case. A signal is read from one branch (``rcforc``, ``nodout``, ``secforc``,
``glstat``, ``matsum``) for the object one or two roles name, its components
combined (``resultant``, ``sum``, ``distance`` between two objects, or the one
component as it is), optionally made relative to its first value, signed, and
filtered.

The catalogue's filter
----------------------

``filter = { cfc = 180, method = "catalogue" }`` reproduces what the
catalogue's notebooks get from Dynasaur, checked against the CFC180 curves
shipped with Bouquet 1994 to 1e-14 of the peak: the SAE J211 two-pole
Butterworth run forward and backward, on the signal extended by 10 ms at either
end (before the start: the first 10 ms turned about the origin, i.e. reversed
and negated; after the end: point-reflected about the last sample), the
resultant filtered rather than its components -- and the result **one sample
early**: the value at sample *k* is the filtered value of sample *k + 1*
(the prefix is one sample shorter than the crop assumes). At the 0.1 ms output
interval of Bouquet that is 0.1 ms, and the peak force of the shipped THUMS
runs differs from a correctly aligned filter by 1.3-2.5 %. ``method = "j211"``
is the library's :func:`~HBMToolbox.InjuryExtractor.filters.cfc_filter`
(aligned, scipy's own end padding) for an evaluation that need not match
Dynasaur.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Branches a signal can be read from, and the id variable each carries.
BRANCHES = ("rcforc", "nodout", "secforc", "glstat", "matsum")
COMBINE = ("none", "resultant", "sum", "distance")
FILTERS = ("catalogue", "j211")

#: How far the catalogue's filter extends a signal at either end, in seconds.
EXTENSION_S = 0.010


@dataclass(frozen=True)
class SignalSpec:
    """One ``[signals.<name>]`` table of a case file.

    Attributes
    ----------
    name : str
    branch : str
        One of :data:`BRANCHES`.
    objects : tuple of str
        The roles of the objects it is read for: one, or two for ``distance``;
        none for ``glstat``.
    components : tuple of str
        Binout variables read (``x_force``, ...).
    combine : str
        One of :data:`COMBINE`. ``none`` needs one component; for ``matsum``
        an object is a group of parts, summed.
    quantity : str
        What it is (``force``, ``length``, ``time``, ``mass``, ``energy``,
        ``dimensionless``), for the unit conversion.
    zero : bool
        Subtract the first value.
    sign : float
        Multiply by this (``-1``: a distance that shrinks reads positive).
    cfc : int or None
        Filter class, ``None`` unfiltered.
    method : str
        One of :data:`FILTERS`.
    when : str or None
        Only for setups whose ``criteria`` name this.
    """

    name: str
    branch: str
    objects: tuple[str, ...] = ()
    components: tuple[str, ...] = ()
    combine: str = "none"
    quantity: str = "dimensionless"
    zero: bool = False
    sign: float = 1.0
    cfc: int | None = None
    method: str = "catalogue"
    when: str | None = None

    def applies(self, criteria) -> bool:
        return self.when is None or self.when in criteria


_SIGNAL_KEYS = {"branch", "object", "objects", "components", "combine", "quantity", "zero",
                "sign", "filter", "when"}


def signal_spec(name: str, table: dict, where: str) -> SignalSpec:
    """A :class:`SignalSpec` from its table, refusing unknown keys and values."""
    unknown = set(table) - _SIGNAL_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    branch = table.get("branch")
    if branch not in BRANCHES:
        raise ValueError(f"{where}: branch must be one of {', '.join(BRANCHES)}, got {branch!r}")
    objects = table.get("objects", [table["object"]] if "object" in table else [])
    objects = tuple(str(o) for o in objects)
    combine = table.get("combine", "none")
    if combine not in COMBINE:
        raise ValueError(f"{where}: combine must be one of {', '.join(COMBINE)}")
    components = tuple(str(c) for c in table.get("components", ()))
    if not components:
        raise ValueError(f"{where}: no components")
    if combine == "none" and len(components) != 1:
        raise ValueError(f"{where}: combine = 'none' takes one component")
    if (combine == "distance") != (len(objects) == 2):
        raise ValueError(f"{where}: 'distance' and two objects go together")
    if branch != "glstat" and not objects:
        raise ValueError(f"{where}: a {branch} signal needs an object")
    filt = table.get("filter")
    cfc, method = None, "catalogue"
    if filt is not None:
        if not isinstance(filt, dict) or "cfc" not in filt:
            raise ValueError(f"{where}: filter must be a table with cfc")
        cfc, method = int(filt["cfc"]), str(filt.get("method", "catalogue"))
        if method not in FILTERS:
            raise ValueError(f"{where}: filter method must be one of {', '.join(FILTERS)}")
    return SignalSpec(name, branch, objects, components, combine,
                      str(table.get("quantity", "dimensionless")), bool(table.get("zero", False)),
                      float(table.get("sign", 1.0)), cfc, method, table.get("when"))


# -- filtering ------------------------------------------------------------------ #

def _j211_coefficients(cfc: int, dt_s: float):
    wd = 2.0 * np.pi * cfc * 2.0775
    wa = np.tan(wd * dt_s / 2.0)
    den = 1.0 + np.sqrt(2.0) * wa + wa * wa
    a0 = wa * wa / den
    return ([a0, 2.0 * a0, a0],
            [1.0, 2.0 * (wa * wa - 1.0) / den, (1.0 - np.sqrt(2.0) * wa + wa * wa) / den])


def catalogue_cfc(time, values, cfc: int, *, time_unit: float = 1.0) -> np.ndarray:
    """CFC-filter *values* the way the catalogue's notebooks (Dynasaur) do.

    See the module docstring: J211 Butterworth forward and backward on the
    signal extended by 10 ms either side, and the result one sample early.
    *time_unit* is the length of one *time* unit in seconds. The sample interval
    is the first one, as there.
    """
    from scipy.signal import filtfilt

    t = np.asarray(time, dtype=float) * time_unit
    x = np.asarray(values, dtype=float)
    if t.ndim != 1 or x.shape != t.shape or len(t) < 3:
        raise ValueError("catalogue_cfc takes one signal of at least 3 samples, as long as time")
    dt = t[1] - t[0]
    after = np.nonzero(t > t[0] + EXTENSION_S)[0]
    if not len(after):
        raise ValueError(f"the signal is shorter than the {EXTENSION_S * 1e3:g} ms the "
                         "catalogue's filter extends it by")
    s = int(after[0])
    if s + 1 > len(x):
        raise ValueError("the signal is too short to extend")
    pre = -x[1:s][::-1]
    post = (2.0 * x[-1] - x[-(s + 1):-1])[::-1]
    b, a = _j211_coefficients(cfc, dt)
    y = filtfilt(b, a, np.concatenate([pre, x, post]))
    return y[s:s + len(x)]


def filter_signal(time, values, spec: SignalSpec, time_unit: float) -> np.ndarray:
    if spec.cfc is None:
        return np.asarray(values, dtype=float)
    if spec.method == "catalogue":
        return catalogue_cfc(time, values, spec.cfc, time_unit=time_unit)
    from ..InjuryExtractor.filters import cfc_filter

    return cfc_filter(time, values, spec.cfc, time_unit=time_unit)


# -- what the evaluation does with them ------------------------------------------ #

def onset_index(values, threshold: float) -> int:
    """The sample *before* the signal first reaches *threshold* -- where the
    notebooks put the start of the loading. ``-1`` if it never does or does
    at the first sample."""
    reached = np.nonzero(np.asarray(values) >= threshold)[0]
    if not len(reached) or reached[0] == 0:
        return -1
    return int(reached[0]) - 1


def align(time, values, index: int) -> np.ndarray:
    """``(n, 2)``: the curve from *index* on, time and value relative to it."""
    t = np.asarray(time, dtype=float)[index:]
    v = np.asarray(values, dtype=float)[index:]
    return np.column_stack((t - t[0], v - v[0]))


def first_nonzero_time(time, values) -> float | None:
    """The time of the first sample that is not 0 (``None`` if none is)."""
    nz = np.nonzero(np.asarray(values) != 0.0)[0]
    return float(np.asarray(time)[nz[0]]) if len(nz) else None


@dataclass(frozen=True)
class Level:
    """One deflection level and the window it closes."""

    level: float
    index: int          #: first sample at or above the level
    t_end: float        #: the time of the sample after it -- so the sample is in the window


def levels_reached(time, values, levels) -> list[Level]:
    """The levels the signal reaches, in order, as the notebooks find them.

    Stops at the first level not reached, or reached only at the first or the
    last sample (the window would need the sample after it).
    """
    t = np.asarray(time, dtype=float)
    v = np.asarray(values, dtype=float)
    out = []
    for level in levels:
        hit = np.nonzero(v >= level)[0]
        if not len(hit) or hit[0] == 0 or hit[0] == len(v) - 1:
            break
        out.append(Level(float(level), int(hit[0]), float(t[hit[0] + 1])))
    return out


def level_values(top: float, step: float, count: int) -> list[float]:
    """*count* levels up to *top* in *step*, the positive ones only.

    >>> level_values(80.0, 5.0, 10)
    [35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
    """
    values = np.linspace(top - (count - 1) * step, top, num=count)
    return [float(v) for v in values if v > 0.0]
