"""Element strains of a run and the risk functions on them, as a case file says.

``[strains.<name>]`` says how a part group's shell strains become one value
per part (per rib): which principal strain, how the shell's two surfaces are
combined, how the elements of a part are reduced. ``[risk.<name>]`` says which
risk function turns each part's value into a probability, at which ages, and
how many fractures are counted. Nothing here is specific to a case; the
reductions are the catalogue's (Dynasaur's), checked against its source:

* **Parts from the binout.** An element belongs to the part its ``elout``
  ``mat`` entry names (``part_from = "mat"``), so no deck is needed.
* **Principal strains per surface** from the six tensor components at the lower
  and upper surface (``lower_eps_xx`` ...), the off-diagonals used as written.
* **The surfaces** (``integration_point``): ``max`` / ``mean`` / ``min`` taken
  per principal component over the two surfaces, *before* the components are
  compared.
* **The measure**: ``tension`` is the largest principal strain;
  ``overall`` the larger magnitude of the largest and the smallest one --
  after the surface reduction, so with ``max`` the compressive strain enters
  only as its value at the less compressed surface.
* **The window**: from the first sample at or after its start to the last at
  or before its end, that last one *excluded*; the whole run is a window too,
  without its last sample.
* **The elements of a part** (``element``): ``max`` (MPS100) or ``percentile``
  -- the element at index ``ceil(p * n)`` of the ascending list, capped at
  ``1 - 1/n``, no interpolation.
* **The count of fractures**: the Poisson-binomial over the parts, ``P(0)`` ...
  ``P(k-1)`` and ``P(k+)`` for ``fractures = k``.

Elements whose strain is not finite (deleted) are left out of a part; Dynasaur
would make such a part's value NaN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_COMPONENTS = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
MEASURES = ("tension", "overall")
IP_REDUCTIONS = ("max", "mean", "min")
ELEMENT_REDUCTIONS = ("max", "percentile")
FUNCTIONS = ("larsson", "weibull")
WINDOWS = ("run", "levels")

#: Shells read at a time: what one chunk of the twelve components costs.
CHUNK = 2000


@dataclass(frozen=True)
class StrainSpec:
    """A ``[strains.<name>]`` table."""

    name: str
    object: str
    branch: str = "shell"
    measure: str = "tension"
    integration_point: str = "max"
    element: str = "max"
    percentile: float = 0.95
    part_from: str = "mat"


@dataclass(frozen=True)
class RiskSpec:
    """A ``[risk.<name>]`` table."""

    name: str
    strain: str
    function: str
    coefficients: dict
    ages: tuple[float, ...]
    fractures: int = 3
    windows: tuple[str, ...] = ("run",)
    when: str | None = None
    reference: str | None = None

    def applies(self, criteria) -> bool:
        return self.when is None or self.when in criteria

    def risk(self, strain, age: float) -> np.ndarray:
        from ..InjuryExtractor.criteria import (
            LarssonCoeffs,
            WeibullCoeffs,
            larsson_rib_risk,
            weibull_rib_risk,
        )

        if self.function == "larsson":
            coeffs = LarssonCoeffs(**self.coefficients) if self.coefficients else LarssonCoeffs()
            return larsson_rib_risk(strain, age, coeffs=coeffs)
        coeffs = WeibullCoeffs(**self.coefficients)
        return weibull_rib_risk(strain, age, coeffs=coeffs)


def _choice(table, key, choices, default, where):
    value = table.get(key, default)
    if value not in choices:
        raise ValueError(f"{where}: {key} must be one of {', '.join(choices)}, got {value!r}")
    return value


_STRAIN_KEYS = {"object", "branch", "measure", "integration_point", "element", "percentile",
                "part_from"}
_RISK_KEYS = {"strain", "function", "alpha", "beta_0", "beta_1", "ages", "fractures",
              "windows", "when", "reference"}


def strain_spec(name: str, table: dict, where: str) -> StrainSpec:
    unknown = set(table) - _STRAIN_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    if "object" not in table:
        raise ValueError(f"{where}: needs an object (a role)")
    if table.get("branch", "shell") != "shell":
        raise ValueError(f"{where}: only shell strains are read (branch = 'shell')")
    if table.get("part_from", "mat") != "mat":
        raise ValueError(f"{where}: parts come from the binout's 'mat' (part_from = 'mat')")
    p = float(table.get("percentile", 0.95))
    if not 0.0 < p <= 1.0:
        raise ValueError(f"{where}: percentile is a fraction in (0, 1]")
    return StrainSpec(name, str(table["object"]), "shell",
                      _choice(table, "measure", MEASURES, "tension", where),
                      _choice(table, "integration_point", IP_REDUCTIONS, "max", where),
                      _choice(table, "element", ELEMENT_REDUCTIONS, "max", where), p)


def risk_spec(name: str, table: dict, where: str) -> RiskSpec:
    unknown = set(table) - _RISK_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    if "strain" not in table:
        raise ValueError(f"{where}: needs a strain (a [strains] table)")
    function = _choice(table, "function", FUNCTIONS, "larsson", where)
    coeffs = {k: float(table[k]) for k in ("alpha", "beta_0", "beta_1") if k in table}
    if coeffs and len(coeffs) != 3:
        raise ValueError(f"{where}: give all of alpha, beta_0, beta_1 or none")
    if function == "weibull" and not coeffs:
        raise ValueError(f"{where}: a weibull risk needs alpha, beta_0 and beta_1")
    ages = tuple(float(a) for a in table.get("ages", ()))
    if not ages:
        raise ValueError(f"{where}: no ages")
    windows = tuple(table.get("windows", ("run",)))
    bad = set(windows) - set(WINDOWS)
    if bad:
        raise ValueError(f"{where}: windows must be among {', '.join(WINDOWS)}")
    fractures = int(table.get("fractures", 3))
    if fractures < 1:
        raise ValueError(f"{where}: fractures is at least 1")
    return RiskSpec(name, str(table["strain"]), function, coeffs, ages, fractures, windows,
                    table.get("when"), table.get("reference"))


# -- reductions --------------------------------------------------------------------- #

def catalogue_percentile(values, p: float) -> float:
    """The catalogue's percentile of *values*: index ``ceil(p n)`` of the ascending
    list, capped at ``1 - 1/n``, no interpolation; non-finite values left out.

    >>> catalogue_percentile(list(range(20)), 0.95)    # 20 elements: the largest
    19.0
    >>> catalogue_percentile(list(range(100)), 0.95)
    95.0
    """
    v = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    n = len(v)
    if n == 0:
        return float("nan")
    q = min(p, 1.0 - 1.0 / n)
    return v[int(math.ceil(q * n))].item()


def window_slice(time, start: float | None, end: float | None) -> slice:
    """The catalogue's window: first sample at or after *start* to the last at or
    before *end*, that last one excluded. ``None`` is open."""
    t = np.asarray(time, dtype=float)
    lo = 0 if start is None else int(np.searchsorted(t, start, side="left"))
    inside = np.nonzero(t <= end)[0] if end is not None else np.arange(len(t))
    hi = int(inside[-1]) if len(inside) else 0
    return slice(lo, max(hi, lo))


def _measure(lower, upper, spec: StrainSpec) -> np.ndarray:
    from ..InjuryExtractor.criteria import principal_extremes_from_components

    hi_l, lo_l = principal_extremes_from_components(*lower)
    hi_u, lo_u = principal_extremes_from_components(*upper)
    reduce = {"max": np.fmax, "min": np.fmin,
              "mean": lambda a, b: 0.5 * (a + b)}[spec.integration_point]
    hi, lo = reduce(hi_l, hi_u), reduce(lo_l, lo_u)
    if spec.measure == "tension":
        return hi
    return np.fmax(np.abs(lo), np.abs(hi))


def part_strains(binout, part_ids, spec: StrainSpec, windows) -> np.ndarray:
    """``(n_windows, n_parts)``: each part's strain value in each window.

    *windows* are ``(start, end)`` pairs in model time (``None`` open). A part
    without elements in ``elout`` is NaN.
    """
    path = ("elout", spec.branch)
    time = np.asarray(binout.read(*path, "time"), dtype=float).ravel()
    mat = np.asarray(binout.read_first(*path, "mat")).astype(np.int64).ravel()
    slices = [window_slice(time, a, b) for a, b in windows]
    cols_of = {int(p): np.nonzero(mat == int(p))[0] for p in part_ids}
    wanted = np.concatenate([c for c in cols_of.values()]) if cols_of else np.zeros(0, int)
    wanted = np.unique(wanted)
    peaks = np.full((len(slices), len(wanted)), np.nan)
    names = [f"{side}_{c}" for side in ("lower", "upper") for c in _COMPONENTS]
    for start in range(0, len(wanted), CHUNK):
        cols = wanted[start:start + CHUNK]
        data = binout.read_many(*path, names=names, columns=cols)
        lower = [np.asarray(data[f"lower_{c}"], dtype=float).reshape(len(time), -1)
                 for c in _COMPONENTS]
        upper = [np.asarray(data[f"upper_{c}"], dtype=float).reshape(len(time), -1)
                 for c in _COMPONENTS]
        m = _measure(lower, upper, spec)
        for w, s in enumerate(slices):
            part = m[s]
            if part.shape[0]:
                with np.errstate(all="ignore"):
                    finite = np.where(np.isfinite(part), part, -np.inf)
                    best = finite.max(axis=0)
                peaks[w, start:start + len(cols)] = np.where(np.isfinite(best), best, np.nan)
    index = {int(c): i for i, c in enumerate(wanted)}
    out = np.full((len(slices), len(cols_of)), np.nan)
    for j, cols in enumerate(cols_of.values()):
        if not len(cols):
            continue
        sel = [index[int(c)] for c in cols]
        for w in range(len(slices)):
            values = peaks[w, sel]
            if not np.isfinite(values).any():
                continue
            out[w, j] = (np.nanmax(values) if spec.element == "max"
                         else catalogue_percentile(values, spec.percentile))
    return out


def fracture_counts(probabilities, fractures: int) -> np.ndarray:
    """``[P(0), ..., P(k-1), P(k+)]`` of the Poisson-binomial over *probabilities*."""
    from ..InjuryExtractor.criteria import poisson_binomial_pmf

    pmf = poisson_binomial_pmf(np.asarray(probabilities, dtype=float))
    head = pmf[:fractures]
    if len(head) < fractures:
        head = np.concatenate([head, np.zeros(fractures - len(head))])
    return np.concatenate([head, [1.0 - head.sum()]])


@dataclass(frozen=True)
class RiskResult:
    """One risk function, one window, one age."""

    risk: str
    window: str          #: ``"run"`` or ``"level <value>"``
    step: int            #: 0 for the run, k for the k-th level
    age: float
    counts: np.ndarray   #: ``[P(0), ..., P(k+)]``
    part_strain: np.ndarray
    part_risk: np.ndarray

    def __str__(self) -> str:
        k = len(self.counts) - 1
        cells = ", ".join(f"P({i}) {p:.3g}" for i, p in enumerate(self.counts[:-1]))
        return (f"{self.risk} {self.window} age {self.age:g}: {cells}, "
                f"P({k}+) {self.counts[-1]:.3g}")
