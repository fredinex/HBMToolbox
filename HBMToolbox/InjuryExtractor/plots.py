"""Matplotlib plots for the injury criteria.

``matplotlib`` is optional (the ``[tools]`` extra) and imported lazily, so the
rest of the package needs only numpy. Each function draws onto a given
:class:`matplotlib.axes.Axes` (creating one if ``ax`` is ``None``) and returns it,
so plots compose into subplot grids.
"""

from __future__ import annotations

import numpy as np

from .criteria import BRIC_CRITICAL, DAMAGE_MODIFIER, HicResult, bric


def _axes(ax):
    """Return ``ax`` or a freshly created Axes (lazy matplotlib import)."""
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    return ax


def plot_hic(time, accel, result: HicResult, g: float = 9.81e-3, ax=None):
    """Plot the resultant acceleration (in *g*) and shade the HIC window.

    Parameters
    ----------
    time, accel : array_like
        Time vector and resultant acceleration (model units).
    result : HicResult
        Output of :func:`.criteria.hic`; its ``t1``/``t2`` interval is shaded and
        its value is shown in the title.
    g : float
        Value of one *g* in the acceleration units (to scale the y-axis to *g*).
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    accel = np.asarray(accel, dtype=float)
    ax.plot(time, accel / g, color="C0", label="|a|")
    ax.axvspan(result.t1, result.t2, color="C1", alpha=0.25,
               label=f"Window {result.t1:g}–{result.t2:g}")
    ax.set_xlabel("time")
    ax.set_ylabel("acceleration [g]")
    ax.set_title(f"HIC = {result.value:.1f}")
    ax.legend(loc="best")
    return ax


def plot_bric(time, omega_x, omega_y, omega_z, critical=BRIC_CRITICAL, ax=None):
    """Plot the three angular-velocity components and mark their peaks.

    The BrIC value (computed with ``critical``) is shown in the title.
    """
    ax = _axes(ax)
    for w, name, color in zip((omega_x, omega_y, omega_z), "xyz",
                              ("C0", "C1", "C2"), strict=True):
        w = np.asarray(w, dtype=float)
        ax.plot(time, w, color=color, label=rf"$\omega_{name}$")
        peak = int(np.argmax(np.abs(w)))
        ax.plot(np.asarray(time)[peak], w[peak], "o", color=color)
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.set_xlabel("time")
    ax.set_ylabel("angular velocity")
    ax.set_title(f"BrIC = {bric(omega_x, omega_y, omega_z, critical):.3f}")
    ax.legend(loc="best")
    return ax


def plot_damage(result, bands=DAMAGE_MODIFIER, ax=None):
    """Plot the DAMAGE response: the scaled displacement magnitude over time.

    ``result.magnitude`` is ``beta |delta(t)|``, scaled so its peak *is* the
    criterion -- which is what lets the curve be read against Euro NCAP's
    point-modifier thresholds directly. Those are drawn as dotted lines (one per
    ``(threshold, points)`` of ``bands``), the peak is marked, and a rated
    window, when the result carries one, is shaded. The title gives the value
    and its AIS2+ risk.

    Parameters
    ----------
    result : DamageResult
        Output of :func:`.criteria.damage` / :meth:`.InjuryExtractor.damage`;
        must carry its ``time`` and ``magnitude`` histories.
    bands : sequence of (float, int)
        The modifier thresholds to draw, as :data:`.criteria.DAMAGE_MODIFIER`.
    ax : matplotlib.axes.Axes, optional
    """
    if result.time is None or result.magnitude is None:
        raise ValueError("this DamageResult carries no response history to plot")
    ax = _axes(ax)
    time = np.asarray(result.time, dtype=float)
    ax.plot(time, np.asarray(result.magnitude, dtype=float), color="C0",
            label=r"$\beta\,|\delta(t)|$")
    ax.plot([result.t_peak], [result.value], "o", color="C1", label="Peak")
    if result.window is not None:
        ax.axvspan(*result.window, color="C1", alpha=0.12,
                   label=f"Window {result.window[0]:g}–{result.window[1]:g}")
    bands = sorted(bands)
    for index, (level, points) in enumerate(bands):
        ax.axhline(level, color="0.45", ls=":", lw=1.0)
        # 0.42 and 0.47 are close: the lowest label hangs below its line and
        # the rest sit above theirs, so the two never print over each other
        ax.annotate(f"{points:+d} point{'s' if abs(points) > 1 else ''} ({level:g})",
                    xy=(0.995, level), xycoords=("axes fraction", "data"),
                    ha="right", va="top" if index == 0 and len(bands) > 1 else "bottom",
                    fontsize="small", color="0.35")
    ax.set_xlabel("time")
    ax.set_ylabel("DAMAGE")
    ax.set_ylim(bottom=0.0)
    ax.set_title(f"DAMAGE = {result.value:.3f}  (AIS2+ risk {result.risk_ais2:.1%})")
    ax.legend(loc="upper left")
    return ax


def plot_damage_input(result, ax=None):
    """Plot the head angular acceleration that drove the DAMAGE model.

    The three components of ``result.alpha`` (rad/s^2 in every unit system --
    the model is SI whatever the deck is in) over ``result.time``: the model's
    own input, which is what to read the response of :func:`plot_damage`
    against.
    """
    if result.time is None or result.alpha is None:
        raise ValueError("this DamageResult carries no angular acceleration")
    ax = _axes(ax)
    alpha = np.asarray(result.alpha, dtype=float)
    for index, (name, color) in enumerate(zip("xyz", ("C0", "C1", "C2"),
                                              strict=True)):
        ax.plot(result.time, alpha[:, index], color=color,
                label=rf"$\alpha_{name}$")
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.set_xlabel("time")
    ax.set_ylabel(r"angular acceleration [rad/s$^2$]")
    ax.set_title("head angular acceleration")
    ax.legend(loc="best")
    return ax


def plot_ribfx(results, ax=None):
    """Bar-plot the rib-fracture risk for each requested NFR endpoint.

    ``results`` is a single :class:`.criteria.RibFractureResult` or a list of
    them (one per occupant age). The endpoints (e.g. ``P(NFR=1)``, ``P(NFR=2)``,
    ``P(NFR>=3)``) form the bar groups on the x-axis; within each group there is
    one bar per result/age. For a single result the probabilities are annotated
    above the bars and the expected NFR is shown in the title; for several ages
    each age is a legend entry (with its expected NFR).
    """
    from .criteria import RibFractureResult

    if isinstance(results, RibFractureResult):
        results = [results]
    ax = _axes(ax)
    labels = [label for label, _ in results[0].endpoints]
    groups = np.arange(len(labels))
    n = len(results)
    width = 0.8 / n
    for j, result in enumerate(results):
        probs = [float(prob) for _, prob in result.endpoints]
        offset = (j - (n - 1) / 2) * width
        age = getattr(result, "age", None)
        legend = (f"age {age:g}  (E[NFR]={result.expected_nfr:.2f})"
                  if age is not None else None)
        bars = ax.bar(groups + offset, probs, width, label=legend)
        if n == 1:                              # annotate only when uncluttered
            for bar, prob in zip(bars, probs, strict=True):
                ax.annotate(f"{prob:.3f}",
                            (bar.get_x() + bar.get_width() / 2, prob),
                            ha="center", va="bottom", fontsize="small")
    ax.set_xticks(groups)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("fracture probability")
    if n == 1:
        ax.set_title(f"rib fracture risk  (expected NFR = {results[0].expected_nfr:.2f})")
    else:
        ax.set_title("rib fracture risk by age")
        ax.legend(loc="best", fontsize="small")
    return ax


def plot_mps(time, history, mps_value: float, threshold=None,
             mps_filter: str = "none", ax=None):
    """Plot the running peak MPS over time with the criterion value and threshold.

    ``history`` is the per-state running maximum MPS (max over elements,
    accumulated), as stored on :class:`.criteria.MpsResult`. The criterion
    value (after ``mps_filter``) is drawn as a dash-dot line; when ``threshold``
    is given a dashed threshold line is added and the title notes pass / fail.

    Parameters
    ----------
    time : array_like
        Time vector.
    history : array_like
        Running max MPS per state, shape ``(n_states,)``.
    mps_value : float
        MPS criterion value (``mps_filter``-reduced).
    threshold : float, optional
        Comparison threshold.
    mps_filter : str
        Filter label for the legend (``"none"``, ``"MPS95"``, ``"MPS98"``).
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    history = np.asarray(history, dtype=float)
    ax.plot(time, history, color="C2", label="Peak MPS")
    filter_label = mps_filter if mps_filter != "none" else "max"
    ax.axhline(mps_value, color="C0", ls="-.", lw=1.2,
               label=f"MPS ({filter_label}) {mps_value:.4f}")
    if threshold is not None:
        ax.axhline(threshold, color="C3", ls="--", lw=1.0,
                   label=f"Threshold {threshold:g}")
    ax.set_xlabel("time")
    ax.set_ylabel("MPS (running max)")
    title = f"MPS ({filter_label}) = {mps_value:.4f}"
    if threshold is not None:
        status = "PASS" if mps_value <= threshold else "FAIL"
        title += f"  [{status}]"
    ax.set_title(title)
    ax.legend(loc="best")
    return ax


def plot_pvp(time, history, pvp_value: float, threshold=None,
             mps_filter: str = "none", variant: str = "tensor", ax=None):
    """Plot the running peak virtual power over time with the criterion value.

    ``history`` is the per-state running maximum virtual power density (max over
    elements, accumulated), as stored on :class:`.criteria.PvpResult`. The
    criterion value (after ``mps_filter``) is drawn as a dash-dot line; when
    ``threshold`` is given a dashed threshold line is added and the title notes
    pass / fail.

    Parameters
    ----------
    time : array_like
        Time vector.
    history : array_like
        Running max virtual power per state, shape ``(n_states,)``.
    pvp_value : float
        PVP criterion value (``mps_filter``-reduced), in model units.
    threshold : float, optional
        Comparison threshold, in model units.
    mps_filter : str
        Filter label for the legend (``"none"``, ``"MPS95"``, ``"MPS98"``).
    variant : str
        PVP formulation label (``"tensor"`` or ``"principal"``).
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    history = np.asarray(history, dtype=float)
    ax.plot(time, history, color="C4", label="Peak power")
    filter_label = mps_filter if mps_filter != "none" else "max"
    ax.axhline(pvp_value, color="C0", ls="-.", lw=1.2,
               label=f"PVP ({variant}, {filter_label}) {pvp_value:.4g}")
    if threshold is not None:
        ax.axhline(threshold, color="C3", ls="--", lw=1.0,
                   label=f"Threshold {threshold:g}")
    ax.set_xlabel("time")
    ax.set_ylabel("virtual power density (running max)")
    title = f"PVP ({variant}, {filter_label}) = {pvp_value:.4g}"
    if threshold is not None:
        status = "PASS" if pvp_value <= threshold else "FAIL"
        title += f"  [{status}]"
    ax.set_title(title)
    ax.legend(loc="best")
    return ax


def plot_tibia_index(result, ax=None):
    """Plot the Tibia Index over time with a pass/fail limit line at 1.0.

    The TI history ``|F_axial|/Fc + M_bending/Mc`` is drawn over time; a
    dash-dot line marks the peak TI value and a dashed line marks the 1.0
    threshold. The title shows PASS / FAIL.

    Parameters
    ----------
    result : TibiaIndexResult
        Output of :meth:`.InjuryExtractor.tibia_index`.
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    history = np.asarray(result.history, dtype=float)
    time = np.asarray(result.time, dtype=float)
    ax.plot(time, history, color="C2", label="Tibia Index")
    ax.axhline(result.value, color="C0", ls="-.", lw=1.2,
               label=f"TI {result.value:.4f}")
    ax.axhline(1.0, color="C3", ls="--", lw=1.0, label="Limit 1.0")
    status = "PASS" if result.passed else "FAIL"
    ax.set_title(f"Tibia Index = {result.value:.4f}  [{status}]"
                 f"  (section {result.section_id})")
    ax.set_xlabel("time")
    ax.set_ylabel("Tibia Index")
    ax.legend(loc="best")
    return ax


def plot_secforc(result, ax=None):
    """Plot cross-section resultant force and moment over time with limit lines.

    The resultant force ``sqrt(Fx^2+Fy^2+Fz^2)`` is drawn on the left axis and
    the resultant moment ``sqrt(Mx^2+My^2+Mz^2)`` on a twin right axis. When
    ``force_limit`` / ``moment_limit`` are set, dashed threshold lines are added
    and the title notes pass / fail per quantity.

    Parameters
    ----------
    result : SecforcResult
        Output of :meth:`.InjuryExtractor.secforc`; carries the full component
        histories and limits.
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    time = np.asarray(result.time, dtype=float)
    force = np.asarray(result.force, dtype=float)   # (n_states, 3)
    moment = np.asarray(result.moment, dtype=float)  # (n_states, 3)
    f_res = np.sqrt((force ** 2).sum(axis=1))
    m_res = np.sqrt((moment ** 2).sum(axis=1))

    ax.plot(time, f_res, color="C0", label="|F|")
    if result.force_limit is not None:
        ax.axhline(result.force_limit, color="C0", ls="--", lw=1.0,
                   label=f"Force limit {result.force_limit:g}")
    ax.set_xlabel("time")
    ax.set_ylabel("force")

    ax2 = ax.twinx()
    ax2.plot(time, m_res, color="C1", label="|M|")
    if result.moment_limit is not None:
        ax2.axhline(result.moment_limit, color="C1", ls="--", lw=1.0,
                    label=f"Moment limit {result.moment_limit:g}")
    ax2.set_ylabel("moment")

    parts = [f"section {result.section_id}",
             f"|F| = {result.peak_resultant_force:.4g}"]
    if result.force_passed is not None:
        parts.append(f"[{'PASS' if result.force_passed else 'FAIL'}]")
    parts.append(f"|M| = {result.peak_resultant_moment:.4g}")
    if result.moment_passed is not None:
        parts.append(f"[{'PASS' if result.moment_passed else 'FAIL'}]")
    ax.set_title("  ".join(parts))

    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="best")
    return ax


def plot_csdm(time, damaged_volume, csdm_fraction, threshold: float = 0.15,
              total_volume: float | None = None, ax=None):
    """Plot cumulative damaged volume and the CSDM fraction over time.

    The damaged volume (absolute) is drawn on the left axis and the CSDM fraction
    on a twin right axis; both come from :func:`.criteria.csdm_history`. When
    ``total_volume`` is given, the total brain volume is shown as a dashed line on
    the left axis for reference.
    """
    ax = _axes(ax)
    damaged_volume = np.asarray(damaged_volume, dtype=float)
    csdm_fraction = np.asarray(csdm_fraction, dtype=float)

    ax.plot(time, damaged_volume, color="C3", label="damaged volume")
    if total_volume is not None:
        ax.axhline(total_volume, color="C3", ls="--", lw=1.0,
                   label="Brain volume")
    ax.set_xlabel("time")
    ax.set_ylabel("damaged volume")

    ax2 = ax.twinx()
    ax2.plot(time, csdm_fraction, color="C0", label="CSDM")
    ax2.set_ylabel("CSDM (fraction)")
    ax2.set_ylim(0.0, 1.0)

    final = float(csdm_fraction[-1]) if csdm_fraction.size else 0.0
    ax.set_title(f"CSDM = {final:.3f}  (threshold {threshold:g})")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="best")
    return ax


def plot_chest_deflection(result, ax=None):
    """Plot each measuring point's chest deflection over time.

    One line per point, compression positive; the point that set the value is
    drawn heavier and its peak marked, and a dashed line marks the limit where
    the result has one. The title shows the value and, with a limit,
    PASS / FAIL.

    Parameters
    ----------
    result : ChestDeflectionResult
        Output of :meth:`.InjuryExtractor.chest_deflection`.
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    time = np.asarray(result.time, dtype=float)
    deflection = np.asarray(result.deflection, dtype=float).reshape(len(time), -1)
    worst = result.worst
    for i, label in enumerate(result.labels):
        ax.plot(time, deflection[:, i], color=f"C{i}",
                lw=2.0 if i == worst else 1.2, label=str(label))
    ax.plot([result.peak_time[worst]], [result.peak[worst]], "o",
            color=f"C{worst}", ms=5)
    title = f"Chest deflection = {result.value:.4g}"
    if result.n_points > 1:
        title += f" ({result.worst_label})"
    if result.limit is not None:
        ax.axhline(result.limit, color="C3", ls="--", lw=1.0,
                   label=f"Limit {result.limit:g}")
        title += f"  [{'PASS' if result.passed else 'FAIL'}]"
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_ylabel("deflection")
    ax.legend(loc="best")
    return ax


#: How the first and the second reference curve of a nodal history are drawn:
#: both black, told apart by the line.
_REFERENCE_STYLES = ({"ls": "-"}, {"ls": "-."})


def plot_nodal_history(result, references=(), ax=None):
    """Plot a node's history, one line per component, and reference curves.

    The axis components are drawn dashed, the resultant solid and heavier; the
    component with the largest peak magnitude has its peak marked. Reference
    curves -- a test, another model -- are drawn in black, the first solid and
    any after it dash-dotted.

    Parameters
    ----------
    result : NodalHistoryResult
        Output of :meth:`.InjuryExtractor.nodal_history`.
    references : sequence of (label, time, values)
        Curves to hold the history up to, in the result's units.
    ax : matplotlib.axes.Axes, optional
    """
    ax = _axes(ax)
    time = np.asarray(result.time, dtype=float)
    history = np.asarray(result.history, dtype=float).reshape(len(time), -1)
    for i, name in enumerate(result.components):
        style = ({"lw": 1.8, "ls": "-"} if name == "resultant"
                 else {"lw": 1.0, "ls": "--"})
        ax.plot(time, history[:, i], color=f"C{i}", label=str(name), **style)
    worst = result.worst
    ax.plot([result.peak_time[worst]], [result.peak[worst]], "o",
            color=f"C{worst}", ms=5)
    for index, (label, x, y) in enumerate(references):
        style = _REFERENCE_STYLES[min(index, len(_REFERENCE_STYLES) - 1)]
        ax.plot(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                color="black", lw=1.4, label=str(label), **style)
    ax.set_title(f"Node {result.node} {result.quantity}: peak "
                 f"{result.peak[worst]:.4g} ({result.worst_label})")
    ax.set_xlabel("time")
    ax.set_ylabel(result.quantity)
    ax.legend(loc="best")
    return ax
