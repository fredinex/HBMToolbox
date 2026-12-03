"""Checking a run's signals against Dynasaur's evaluation of the same run.

The catalogue notebooks write what Dynasaur computed into
``Dynasaur_diagram_output_<HBM>.csv`` (``;``-separated, a four-row header:
group, name, column, unit). Run the original notebook on a run, evaluate the
same binout with :func:`~.run.evaluate_run`, and :func:`compare_reference`
puts the two side by side, signal by signal -- the check that the library
reads, combines and filters as the case does. Which column belongs to which
signal is the case file's ``[reference]`` table:

.. code-block:: toml

   [reference]
   file = "data/processed/sim_results/{setup}/Dynasaur_diagram_output_{hbm}.csv"
   force = "CONTACT/Contactforce_HBM_to_hub_CFC180/force"

Dynasaur writes in the model's units, so values are compared as they are.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SignalComparison:
    """One signal against its reference column.

    *problem* says why a comparison the case file asks for could not be made
    (the signal not in the run, the column not in the file); such a row is
    never ok.
    """

    signal: str
    column: str
    samples: int             #: samples compared: the shorter of run and reference
    max_abs: float           #: largest absolute difference library - reference
    peak: float              #: largest absolute value of the reference
    time_offset: float       #: largest absolute time difference of paired samples
    run_samples: int = 0
    reference_samples: int = 0
    time_span: float = 0.0   #: largest absolute time of the reference
    problem: str = ""

    @property
    def relative(self) -> float:
        return self.max_abs / self.peak if self.peak else (0.0 if self.max_abs == 0 else np.inf)

    def ok(self, tolerance: float = 1e-6) -> bool:
        """Agreement within *tolerance*: of the reference's peak in value, of its
        end time in time, and over every sample of both."""
        if self.problem or self.samples == 0:
            return False
        if not self.run_samples == self.reference_samples == self.samples:
            return False                             # one of the two is cut short
        return (self.relative <= tolerance
                and self.time_offset <= tolerance * max(self.time_span, 0.0))

    def __str__(self) -> str:
        if self.problem:
            return f"{self.signal:20s} {self.problem} <- {self.column}"
        counts = (f"{self.samples} samples" if self.run_samples == self.reference_samples
                  else f"run {self.run_samples} samples, reference {self.reference_samples}")
        shift = f", time off {self.time_offset:.3g}" if self.time_offset else ""
        return (f"{self.signal:20s} {self.relative:10.2e} of peak {self.peak:.6g} "
                f"({counts}{shift}) <- {self.column}")


def reference_file(lc) -> Path | None:
    """The reference CSV of setup *lc*, as its case file names it (may not exist)."""
    ref = lc.evaluation.get("reference")
    if not ref or "file" not in ref:
        return None
    return Path(lc.root) / ref["file"].format(setup=lc.name, hbm=lc.hbm, **lc.parameters)


def read_reference(path):
    """The CSV as a pandas frame with its four header rows as column levels."""
    import pandas as pd

    return pd.read_csv(path, delimiter=";", na_values="-", header=[0, 1, 2, 3]).sort_index(axis=1)


def _column(frame, spec: str):
    group, name, column = spec.split("/")
    block = frame[group][name]
    values = block[column].dropna().to_numpy()[:, 0]
    time = block["time"].dropna().to_numpy()[:, 0] if "time" in block else None
    return time, values


def compare_reference(lc, run, path=None) -> list[SignalComparison]:
    """Every signal the case file maps to a reference column, against it.

    *path* overrides the file the case file names. Each mapping gives a row: a
    signal that does not apply to the setup is left out, one the run lacks and a
    column the file lacks give a row with a :attr:`~SignalComparison.problem`
    (never ok) -- a comparison asked for and not made is not passed.
    """
    ref = dict(lc.evaluation.get("reference", {}))
    ref.pop("file", None)
    path = Path(path) if path is not None else reference_file(lc)
    if path is None:
        raise ValueError(f"{lc.case or lc.name}: no [reference] file in the case file")
    frame = read_reference(path)
    out = []
    for signal, spec in ref.items():
        sig_spec = lc.signals.get(signal)
        if sig_spec is not None and not sig_spec.applies(lc.criteria):
            continue
        if signal not in run.signals:
            out.append(_missing(signal, spec, "not in the run"))
            continue
        try:
            t_ref, v_ref = _column(frame, spec)
        except KeyError:
            out.append(_missing(signal, spec, f"no such column in {path.name}"))
            continue
        t, v = run.signals[signal]
        n = min(len(v), len(v_ref))
        if n == 0:
            out.append(SignalComparison(signal, spec, 0, np.inf, 0.0, np.inf,
                                        len(v), len(v_ref)))
            continue
        if t_ref is not None and len(t_ref) >= n:
            offset = float(np.abs(np.asarray(t[:n]) - t_ref[:n]).max())
            span = float(np.abs(t_ref).max())
        else:                                        # no time column: none to check
            offset, span = 0.0, 0.0
        diff = np.abs(np.asarray(v[:n]) - v_ref[:n])
        out.append(SignalComparison(signal, spec, n, float(diff.max()),
                                    float(np.abs(v_ref[:n]).max()), offset,
                                    len(v), len(v_ref), span))
    return out


def _missing(signal, column, why) -> SignalComparison:
    return SignalComparison(signal, column, 0, np.inf, 0.0, np.inf, problem=why)


@dataclass(frozen=True)
class RiskComparison:
    """One risk result against its reference column (the fracture counts).

    *problem* says why it could not be compared (the result not in the run,
    the column not in the file, a different number of counts); such a row is
    never ok.
    """

    risk: str
    window: str
    age: float
    column: str
    max_abs: float
    problem: str = ""

    def ok(self, tolerance: float = 1e-6) -> bool:
        return not self.problem and self.max_abs <= tolerance

    def __str__(self) -> str:
        what = self.problem or f"{self.max_abs:.2e}"
        return f"{self.risk} {self.window} age {self.age:g}: {what} <- {self.column}"


def _age_text(age: float) -> str:
    return str(int(age)) if float(age).is_integer() else f"{age:g}"


def compare_risks(lc, run, path=None) -> list[RiskComparison]:
    """Every risk result the case file asks for, against its reference column.

    A ``[risk]`` table that applies and names a ``reference`` column template
    (``{age}``, ``{step}``: ``""`` for the run, ``"_Step<k>"`` for the k-th
    level) asks for one comparison per age and window: the run if its windows
    hold ``"run"``, each level the run reached if they hold ``"levels"`` -- and
    the reference must not have reached a level more. Each row holds the
    largest absolute difference of the fracture-count probabilities, or the
    :attr:`~RiskComparison.problem` that kept it from being compared.
    """
    path = Path(path) if path is not None else reference_file(lc)
    if path is None:
        raise ValueError(f"{lc.case or lc.name}: no [reference] file in the case file")
    frame = read_reference(path)
    out = []
    for name, spec in lc.evaluation.get("risk", {}).items():
        template = getattr(spec, "reference", None)
        if not template or not spec.applies(lc.criteria):
            continue
        steps = ([0] if "run" in spec.windows else []) + (
            list(range(1, len(run.levels) + 1)) if "levels" in spec.windows else [])
        for age in spec.ages:
            for step in steps:
                out.append(_compare_risk(frame, path, run, name, age, step, template))
            if "levels" in spec.windows:             # a level the run did not reach
                extra = len(run.levels) + 1
                column = template.format(age=_age_text(age), step=f"_Step{extra}")
                if _risk_column(frame, column) is not None:
                    out.append(RiskComparison(name, f"level step {extra}", age, column, np.inf,
                                              "the reference reached a level the run did not"))
    return out


def _risk_column(frame, column):
    group, name, col = column.split("/")
    try:
        return frame[group][name][col].dropna().to_numpy()[:, 0]
    except KeyError:
        return None


def _compare_risk(frame, path, run, name, age, step, template) -> RiskComparison:
    column = template.format(age=_age_text(age), step="" if step == 0 else f"_Step{step}")
    window = "run" if step == 0 else f"level {run.levels[step - 1].level:g}"
    try:
        result = run.risk(name, age, step)
    except KeyError:
        return RiskComparison(name, window, age, column, np.inf, "not in the run")
    values = _risk_column(frame, column)
    if values is None:
        return RiskComparison(name, window, age, column, np.inf,
                              f"no such column in {path.name}")
    if len(values) != len(result.counts):
        return RiskComparison(name, window, age, column, np.inf,
                              f"{len(values)} counts in the reference, {len(result.counts)} "
                              "in the run")
    return RiskComparison(name, window, age, column,
                          float(np.abs(values - result.counts).max()))
