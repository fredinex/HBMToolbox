"""One call that evaluates a run of a load case, and what it hands back.

:func:`evaluate` reads the run as the case file says (:func:`~.run.evaluate_run`),
rates the aligned score curve with the case's own score
(:meth:`~.LoadCase.rate`), and returns a :class:`CaseReport`: the checks, the
levels, the rib-fracture risks, the score, and everything that could not be
done. :meth:`CaseReport.write` puts it in a directory as ``report.json`` and,
with matplotlib, three figures: the score curve against the tests and the
corridor, the energies, and the fracture-count risks.

Nothing here is specific to a case; what a figure shows follows from the case
file (which signals are energies, which risks there are).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .run import RunResult


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass
class CaseReport:
    """The evaluation of one run of one setup.

    Attributes
    ----------
    case, setup, hbm : str
    version : str or None
        The case version its master deck states.
    run : RunResult
    rating : Rating or None
        The case's score of the aligned curve, ``None`` without one.
    notes : list of str
        What :func:`evaluate` itself could not do (the score), beside the run's.
    """

    case: str
    setup: str
    hbm: str
    version: str | None
    run: RunResult
    rating: object = None
    notes: list[str] = field(default_factory=list)
    load_case: object = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        """Every check passed, nothing was noted, and the score was computed completely."""
        rated = self.rating is None or self.rating.complete
        return self.run.ok and not self.notes and rated

    @property
    def score(self) -> float | None:
        return None if self.rating is None else self.rating.value

    @property
    def score_dtw(self) -> float | None:
        if self.rating is None:
            return None
        names = [s.name for s in self.rating.subscores]
        return self.rating["ellipse_dtw"].value if "ellipse_dtw" in names else None

    def to_dict(self) -> dict:
        """Everything in plain JSON types (curves left out; their peaks kept)."""
        run = self.run
        return {
            "case": self.case, "setup": self.setup, "hbm": self.hbm, "version": self.version,
            "ok": self.ok,
            "checks": [{"name": c.name, "ok": c.ok, "value": _number(c.value),
                        "limit": _number(c.limit), "unit": c.unit, "message": c.message}
                       for c in run.checks],
            "score": {"ES": _number(self.score), "DALW": _number(self.score_dtw),
                      "notes": list(self.rating.notes) if self.rating is not None else []},
            "onset_time": _number(run.onset_time),
            "levels": [{"level": lv.level, "t_end": lv.t_end} for lv in run.levels],
            "window_start": _number(run.window_start),
            "risks": [{"risk": r.risk, "window": r.window, "step": r.step, "age": r.age,
                       "counts": [_number(p) for p in r.counts],
                       "part_strain": [_number(v) for v in r.part_strain]}
                      for r in run.risks],
            "signals": {name: {"unit": run.units.get(name, ""),
                               "peak": _number(np.nanmax(np.abs(v))) if len(v) else None,
                               "end_time": _number(t[-1]) if len(t) else None}
                        for name, (t, v) in run.signals.items()},
            "notes": run.notes + self.notes,
        }

    def summary(self) -> str:
        """A few lines for a terminal."""
        lines = [f"{self.case} / {self.setup} (HBM {self.hbm}, case {self.version}): "
                 f"{'ok' if self.ok else 'NOT ok'}"]
        lines += [f"  {c}" for c in self.run.checks]
        if self.score is not None:
            dtw = f", DTW {self.score_dtw:.2f}" if self.score_dtw is not None else ""
            lines.append(f"  score {self.score:.2f}{dtw}")
        if self.run.levels:
            reached = ", ".join(f"{lv.level:g}" for lv in self.run.levels)
            lines.append(f"  levels reached: {reached}")
        lines += [f"  {r}" for r in self.run.risks if r.step == 0]
        lines += [f"  note: {n}" for n in self.run.notes + self.notes]
        return "\n".join(lines)

    # -- writing ------------------------------------------------------------------ #

    def write(self, directory, *, figures: bool = True) -> list[Path]:
        """``report.json`` and, with matplotlib and ``figures``, the figures.

        Returns the paths written. The directory is created. A figure that
        cannot be drawn (its data missing -- a report of a failed evaluation is
        written all the same) is left out and named in the JSON's
        ``figure_errors``; the JSON is written last, so it says so.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        written, errors = [], {}
        if figures:
            try:
                import matplotlib  # noqa: F401
            except ImportError:
                figures = False
        if figures:
            for name, draw in (("score", self._figure_score), ("energies", self._figure_energies),
                               ("risks", self._figure_risks)):
                try:
                    fig = draw()
                    if fig is None:
                        continue
                    target = out / f"{name}.png"
                    fig.savefig(target, dpi=120, bbox_inches="tight")
                except (OSError, ValueError, KeyError, IndexError, ImportError) as exc:
                    errors[name] = f"{type(exc).__name__}: {exc}"
                    continue
                written.append(target)
        data = self.to_dict()
        if errors:
            data["figure_errors"] = errors
        path = out / "report.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return [path, *written]

    def _figure_score(self):
        if self.run.score_curve is None or self.load_case is None:
            return None
        from matplotlib.figure import Figure

        lc = self.load_case
        fig = Figure(figsize=(7, 5))
        ax = fig.add_subplot()
        for i, test in enumerate(lc.tests()):
            ax.plot(test[:, 0], test[:, 1], "--", color="0.4", lw=0.8,
                    label="tests" if i == 0 else None)
        try:
            import pandas as pd

            arc = pd.read_csv(lc.arcgen_path)
            if {"char_avg_x", "char_avg_y"} <= set(arc.columns):
                ax.plot(arc["char_avg_x"], arc["char_avg_y"], color="tab:cyan",
                        label="ARCGen average")
            for k, colour in (("inner", "tab:green"), ("outer", "tab:red")):
                for j in (1, 2):
                    x, y = f"corridor_{k}_{j}_x", f"corridor_{k}_{j}_y"
                    if {x, y} <= set(arc.columns):
                        ax.plot(arc[x], arc[y], color=colour, lw=0.8,
                                label=f"{k} corridor" if j == 1 else None)
        except (OSError, ValueError, ImportError):
            pass
        curve = self.run.score_curve
        label = lc.hbm if self.score is None else f"{lc.hbm} (score {self.score:.2f})"
        ax.plot(curve[:, 0], curve[:, 1], color="tab:blue", lw=1.5, label=label)
        ax.axvline(lc.t_max, color="0.6", lw=0.6)
        ax.set_xlim(0.0, lc.t_max * 1.3)
        ax.set_xlabel(f"time / {lc.tests_spec.time_unit}")
        ax.set_ylabel(lc.tests_spec.value_unit or "value")
        ax.set_title(f"{self.case} -- {self.setup}")
        ax.grid(True, lw=0.3)
        ax.legend(fontsize=8)
        return fig

    def _figure_energies(self):
        lc = self.load_case
        names = [n for n, spec in (lc.signals.items() if lc is not None else ())
                 if spec.quantity == "energy" and n in self.run.signals]
        if not names:
            return None
        from matplotlib.figure import Figure

        fig = Figure(figsize=(7, 4.5))
        ax = fig.add_subplot()
        for name in names:
            t, v = self.run.signals[name]
            ax.plot(t, v, label=name)
        ax.set_xlabel("time (model units)")
        ax.set_ylabel(f"energy / {self.run.units.get(names[0], '')}")
        ax.set_title(f"{self.case} -- {self.setup}: energies")
        ax.grid(True, lw=0.3)
        ax.legend(fontsize=8)
        return fig

    def _figure_risks(self):
        whole = [r for r in self.run.risks if r.step == 0]
        if not whole:
            return None
        from matplotlib.figure import Figure

        names = list(dict.fromkeys(r.risk for r in whole))
        fig = Figure(figsize=(6 * len(names), 4.5))
        for i, name in enumerate(names):
            ax = fig.add_subplot(1, len(names), i + 1)
            rows = [r for r in whole if r.risk == name]
            k = len(rows[0].counts) - 1
            labels = [f"NFR={j}" for j in range(k)] + [f"NFR={k}+"]
            width = 0.8 / len(rows)
            for j, r in enumerate(rows):
                x = np.arange(len(labels)) + j * width
                ax.bar(x, 100.0 * np.asarray(r.counts), width, label=f"{r.age:g} y")
            ax.set_xticks(np.arange(len(labels)) + 0.4 - width / 2, labels)
            ax.set_ylim(0, 105)
            ax.set_ylabel("risk / %")
            ax.set_title(f"{name} (whole run)")
            ax.legend(fontsize=8)
        return fig


def evaluate(lc, binout=None, *, dtw: bool = True) -> CaseReport:
    """Evaluate a run of setup *lc* completely: read it, rate it, report it.

    *binout* as for :func:`~.run.evaluate_run` (``None``: the setup's own
    ``sim_results/<setup>``).
    """
    run = lc.evaluate_run(binout)
    report = CaseReport(lc.case or lc.name, lc.name, lc.hbm, lc.version, run, load_case=lc)
    if run.score_curve is not None:
        try:
            report.rating = lc.rate(run.score_curve, dtw=dtw)
        except (OSError, ValueError, ImportError) as exc:
            report.notes.append(f"score: {exc}")
    elif lc.evaluation.get("score"):
        report.notes.append("score: no aligned curve to rate")
    return report
