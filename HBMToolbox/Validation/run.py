"""A run of a load case: its signals, its alignment, its levels, its checks.

:func:`evaluate_run` reads what a setup's configuration asks for from the
run's binout and prepares it as the case's notebook does -- with nothing in the
code that is specific to a case:

* every ``[signals.<name>]`` that applies to the setup, in model units;
* the **score curve**: ``[score].signal`` in the tests' units, from the sample
  before ``[score].onset`` first reaches the setup's ``force_threshold``, time
  and value relative to that sample (what :meth:`.LoadCase.rate` wants);
* the **levels**: the times ``[levels].signal`` reaches each level, each
  closing a window that starts where ``[levels].start`` first is not zero --
  the windows the rib strains are taken over;
* the **checks**: the run lasted the setup's minimum duration (less a
  tolerance), and the added mass stayed under its limit.

The binout is read once, through :class:`~HBMToolbox.Tools.binout.Binout`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import units
from .signals import (
    Level,
    SignalSpec,
    align,
    filter_signal,
    first_nonzero_time,
    level_values,
    levels_reached,
    onset_index,
)
from .strains import RiskResult, fracture_counts, part_strains


@dataclass(frozen=True)
class Check:
    """One pass/fail statement about a run."""

    name: str
    ok: bool
    value: float
    limit: float
    unit: str = ""
    message: str = ""

    def __str__(self) -> str:
        mark = "ok" if self.ok else "FAILED"
        return (f"{self.name}: {mark} ({self.value:g} vs {self.limit:g} {self.unit}) "
                f"{self.message}").strip()


@dataclass
class RunResult:
    """What :func:`evaluate_run` found.

    Attributes
    ----------
    setup : str
    signals : dict
        Name -> ``(time, values)`` in model units, as configured.
    units : dict
        Name -> the unit of its values.
    score_curve : ndarray or None
        ``(n, 2)`` in the tests' units, aligned on the onset.
    onset_time : float or None
        Model time of the aligned curve's first sample.
    levels : list of Level
        The levels reached, with the end of each window (model time).
    window_start : float or None
        Model time the level windows start at.
    checks : list of Check
    risks : list of RiskResult
        Every ``[risk]`` that applies, per window and age.
    notes : list of str
        What could not be done, and why.
    """

    setup: str
    signals: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    score_curve: np.ndarray | None = None
    onset_time: float | None = None
    levels: list[Level] = field(default_factory=list)
    window_start: float | None = None
    checks: list[Check] = field(default_factory=list)
    risks: list[RiskResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def risk(self, name: str, age: float, step: int = 0) -> RiskResult:
        """The result of risk *name* at *age* in window *step* (0: the run)."""
        for r in self.risks:
            if r.risk == name and r.age == age and r.step == step:
                return r
        raise KeyError(f"no risk {name!r} at age {age:g} in window {step}")

    @property
    def ok(self) -> bool:
        """Every check passed and nothing had to be noted."""
        return all(c.ok for c in self.checks) and not self.notes


class _Reader:
    """The binout of one run, read the way the signals need it."""

    def __init__(self, binout, lc):
        from ..Tools.binout import Binout

        self.lc = lc
        if isinstance(binout, (str, Path)):
            path = Path(binout)
            binout = Binout(str(path / "binout*") if path.is_dir() else str(path))
        self.binout = binout

    def _columns(self, branch: str, role: str) -> np.ndarray:
        obj = self.lc.role(role)
        ids = np.asarray(self.binout.read_first(branch, "ids")).astype(np.int64).ravel()
        if branch == "matsum" and obj.id_range is not None:
            cols = np.nonzero((ids >= obj.id_range[0]) & (ids <= obj.id_range[1]))[0]
        elif branch == "matsum":
            cols = np.nonzero(np.isin(ids, obj.ids))[0]
        else:
            if len(obj.ids) != 1:
                raise ValueError(f"{role}: a {branch} signal needs one id, {obj.name} has "
                                 f"{len(obj.ids) or 'a range of'}")
            hit = ids == obj.ids[0]
            if branch == "rcforc" and obj.side:
                hit &= self._rcforc_master() == (obj.side == "m")
            cols = np.nonzero(hit)[0]
            if len(cols) > 1:
                raise ValueError(f"{role}: id {obj.ids[0]} is in {branch} {len(cols)} times")
        if not len(cols):
            raise KeyError(f"{role}: {obj.name} is not in {branch}")
        return cols

    def _rcforc_master(self) -> np.ndarray:
        names = self.binout.read("rcforc")
        n = len(np.asarray(self.binout.read_first("rcforc", "ids")).ravel())
        if "side" in names:
            return np.asarray(self.binout.read_first("rcforc", "side")).ravel() != 0
        # without a side variable, Dynasaur takes the entries in pairs, master first
        return np.arange(n) % 2 == 0

    def component(self, branch: str, role: str | None, name: str):
        time = np.asarray(self.binout.read(branch, "time"), dtype=float).ravel()
        if branch == "glstat":
            return time, np.asarray(self.binout.read(branch, name), dtype=float).ravel()
        cols = self._columns(branch, role)
        data = np.asarray(self.binout.read(branch, name), dtype=float)
        if data.ndim == 1:
            data = data[:, None]
        values = data[:, cols]
        return time, (values.sum(axis=1) if branch == "matsum" else values[:, 0])

    def signal(self, spec: SignalSpec):
        roles = spec.objects or (None,)
        parts = []
        for role in roles:
            comps = [self.component(spec.branch, role, c) for c in spec.components]
            time = comps[0][0]
            parts.append(np.column_stack([v for _t, v in comps]))
        if spec.combine == "distance":
            values = np.linalg.norm(parts[0] - parts[1], axis=1)
        elif spec.combine == "resultant":
            values = np.linalg.norm(parts[0], axis=1)
        elif spec.combine == "sum":
            values = parts[0].sum(axis=1)
        else:
            values = parts[0][:, 0]
        if spec.zero:
            values = values - values[0]
        values = spec.sign * values
        return time, filter_signal(time, values, spec, self.lc.characteristics.time_unit)


def _to_test_units(lc, spec: SignalSpec, time, values):
    system = lc.characteristics.unit_system
    t = units.convert(np.asarray(time), "time", units.model_unit(system, "time"),
                      lc.tests_spec.time_unit or "ms")
    v = np.asarray(values)
    if lc.tests_spec.value_unit:
        v = units.convert(v, spec.quantity, units.model_unit(system, spec.quantity),
                          lc.tests_spec.value_unit)
    return t, v


def evaluate_run(lc, binout=None) -> RunResult:
    """Read and prepare a run of setup *lc* (a :class:`.LoadCase`).

    *binout* is a :class:`~HBMToolbox.Tools.binout.Binout`, a binout file, a
    directory holding ``binout*``, or ``None`` for the setup's own
    ``sim_results/<setup>``.
    """
    reader = _Reader(binout if binout is not None else lc.results_dir, lc)
    out = RunResult(lc.name)
    system = lc.characteristics.unit_system
    specs = {n: s for n, s in lc.signals.items() if s.applies(lc.criteria)}
    for name, spec in specs.items():
        try:
            out.signals[name] = reader.signal(spec)
            out.units[name] = units.model_unit(system, spec.quantity)
        except (KeyError, ValueError) as exc:
            out.notes.append(f"signal {name!r}: {exc}")

    # the score curve
    score = lc.evaluation.get("score", {})
    if score:
        sig, onset = score.get("signal"), score.get("onset", score.get("signal"))
        if sig in out.signals and onset in out.signals:
            t_on, v_on = _to_test_units(lc, specs[onset], *out.signals[onset])
            index = onset_index(v_on, lc.force_threshold)
            if index < 0:
                out.notes.append(f"{onset!r} never reaches {lc.force_threshold:g} "
                                 f"{lc.tests_spec.value_unit} after its first sample")
            else:
                t_s, v_s = _to_test_units(lc, specs[sig], *out.signals[sig])
                start = int(np.argmax(t_s >= t_on[index + 1])) - 1 if sig != onset else index
                out.score_curve = align(t_s, v_s, max(start, 0))
                out.onset_time = float(out.signals[sig][0][max(start, 0)])

    # the levels
    lv = lc.evaluation.get("levels", {})
    if lv and (lv.get("when") is None or lv["when"] in lc.criteria):
        sig, start = lv.get("signal"), lv.get("start")
        if sig in out.signals:
            t, v = out.signals[sig]
            unit = lv.get("unit")
            if unit:
                v = units.convert(v, specs[sig].quantity, out.units[sig], unit)
            out.levels = levels_reached(t, v, level_values(float(lv["top"]), float(lv["step"]),
                                                           int(lv["count"])))
            if not out.levels:
                out.notes.append(f"{sig!r} reaches none of the levels")
        if start in out.signals:
            out.window_start = first_nonzero_time(*out.signals[start])

    # the checks
    checks = lc.evaluation.get("checks", {})
    sig = checks.get("duration_signal")
    if sig in out.signals:
        tol_ms = float(checks.get("duration_tolerance_ms", 0.0))
        t_end = float(out.signals[sig][0][-1])
        tol = tol_ms * 1e-3 / lc.characteristics.time_unit
        out.checks.append(Check("duration", t_end > lc.min_duration - tol, t_end,
                                lc.min_duration, units.model_unit(system, "time"),
                                "the run must last settling + loading"))
    added = checks.get("added_mass")
    if added and added.get("signal") in out.signals:
        t, m = out.signals[added["signal"]]
        at = added.get("at", "max")
        value = float(m[0] if at == "first" else m[-1] if at == "last" else np.max(m))
        kg = units.convert(value, "mass", out.units[added["signal"]], "kg")
        percent = 100.0 * kg / lc.characteristics.mass
        limit = float(added.get("limit_percent", 5.0))
        out.checks.append(Check("added_mass", percent < limit, percent, limit, "%",
                                f"{kg:.4g} kg ({at}) of the HBM's {lc.characteristics.mass:g} kg"))
    _risks(lc, reader, out)
    for name in (lc.evaluation.get("required") or ()):
        if name in specs and name not in out.signals:
            out.checks.append(Check(f"signal {name}", False, 0.0, 1.0, "", "not in the binout"))
    return out


def _risks(lc, reader, out: RunResult) -> None:
    """Every ``[risk]`` that applies: the part strains in each window, the risk."""
    risks = {n: r for n, r in lc.evaluation.get("risk", {}).items() if r.applies(lc.criteria)}
    if not risks:
        return
    strains = lc.evaluation.get("strains", {})
    cache: dict[str, np.ndarray] = {}
    for name, risk in risks.items():
        windows = []
        if "run" in risk.windows:
            windows.append(("run", 0, (None, None)))
        if "levels" in risk.windows:
            if out.window_start is None and out.levels:
                out.notes.append(f"risk {name!r}: the level windows have no start")
            else:
                windows += [(f"level {lv.level:g}", k, (out.window_start, lv.t_end))
                            for k, lv in enumerate(out.levels, 1)]
        if not windows:
            continue
        spec = strains[risk.strain]
        key = (risk.strain, tuple(w for _n, _k, w in windows))
        try:
            obj = lc.role(spec.object)
            if key not in cache:
                cache[key] = part_strains(reader.binout, obj.ids, spec,
                                          [w for _n, _k, w in windows])
        except (KeyError, ValueError) as exc:
            out.notes.append(f"risk {name!r}: {exc}")
            continue
        values = cache[key]
        if np.isnan(values).all():
            out.notes.append(f"risk {name!r}: no strain of {obj.name} in elout")
            continue
        ids = list(dict.fromkeys(int(p) for p in obj.ids))   # the columns of part_strains
        for row, (label, step, _w) in enumerate(windows):
            missing = [p for p, v in zip(ids, values[row], strict=True) if np.isnan(v)]
            if missing:                  # a risk over fewer ribs is no risk of the case
                out.notes.append(f"risk {name!r} {label}: no strain of part(s) "
                                 f"{', '.join(map(str, missing))} of {obj.name}")
                continue
            for age in risk.ages:
                probs = np.asarray(risk.risk(values[row], age), dtype=float)
                out.risks.append(RiskResult(name, label, step, age,
                                            fracture_counts(probs, risk.fractures),
                                            values[row].copy(), probs))
