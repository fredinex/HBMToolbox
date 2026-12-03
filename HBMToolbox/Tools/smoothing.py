"""HBMToolbox.Tools.smoothing -- clean up a surface mesh, and find how.

Two defects make a surface mesh bad, and they want different treatment:

* **nodes pushed out of the surface** -- a spike, a dent, an angular step where
  one node sits off its neighbours. :meth:`MeshSmoother.remove_spikes` puts
  exactly those nodes back; ordinary (Taubin) smoothing would only spread them
  into a bump, since it keeps the volume.
* **distorted elements** -- high skew, warped quads, one node far off centre,
  on a surface that is itself right. ``MeshSmoother.run(tangential=True)``
  moves the nodes within the surface only and puts them back onto it.

Unevenness longer than a node -- a kink over a few elements -- is what Taubin
smoothing is for, set by a length (``MeshSmoother.run(length=...)``).

:func:`smooth_surface` runs the three in that order and measures the result;
:func:`calibrate_smoothing` tries combinations and returns the one that leaves
the fewest element-quality findings and the smoothest surface while every node
it did not take for a spike stays within ``tolerance`` of where it was -- or,
given a reference mesh with the same node ids, the one that comes closest to it.

Sharp edges of the geometry are kept only with a feature ``angle`` (see
:class:`~HBMToolbox.Tools.MeshSmoother`); on an angular surface give one.

Typical use::

    from HBMToolbox.Tools import calibrate_smoothing, smooth_surface

    fit = calibrate_smoothing(deck, [700], angle=45.0)     # changes nothing
    print(fit.text())
    report = smooth_surface(deck, [700], **fit.plan)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .._arrays import sorted_unique
from .report import CheckReport

#: The quality findings a smoothing is judged by (see :class:`MeshQuality`).
QUALITY_KINDS = ("angle", "warpage", "aspect_ratio", "degenerate", "jacobian",
                 "negative_volume")


@dataclass
class SurfaceState:
    """How a surface mesh looks: quality findings, roughness, distance moved."""

    findings: dict[str, int] = field(default_factory=dict)
    roughness: float = 0.0           # RMS of the nodes' excess offset / edge length
    roughest: float = 0.0            # the largest excess offset / edge length
    deviation: float = 0.0           # largest normal move of a node not taken for a spike
    reference_rms: float | None = None   # RMS distance to the reference, when given

    @property
    def issues(self) -> int:
        return sum(self.findings.values())

    def line(self) -> str:
        found = ", ".join(f"{k} {n}" for k, n in sorted(self.findings.items())) or "none"
        text = (f"findings: {found}; roughness {self.roughness:.3g} "
                f"(worst {self.roughest:.3g} edge lengths)")
        if self.deviation:
            text += f"; moved off the surface up to {self.deviation:.4g}"
        if self.reference_rms is not None:
            text += f"; RMS to the reference {self.reference_rms:.4g}"
        return text


@dataclass
class SmoothingReport(CheckReport):
    """What :func:`smooth_surface` did, and the surface before and after."""

    plan: dict = field(default_factory=dict)
    spikes: int = 0                  # nodes put back into the surface
    moved: int = 0                   # nodes the smoothing passes moved
    before: SurfaceState = field(default_factory=SurfaceState)
    after: SurfaceState = field(default_factory=SurfaceState)
    tolerance: float | None = None

    @property
    def ok(self) -> bool:
        """No new quality findings, and the shape kept within ``tolerance``."""
        within = self.tolerance is None or self.after.deviation <= self.tolerance
        return within and self.after.issues <= self.before.issues

    def summary(self) -> str:
        text = (f"{self.spikes} spike node(s) put back, {self.moved} node(s) smoothed; "
                f"findings {self.before.issues} -> {self.after.issues}, roughness "
                f"{self.before.roughness:.3g} -> {self.after.roughness:.3g}")
        if not self.ok:
            text += " -- NOT OK"
        return text + ("" if self.complete else f" -- {self.coverage()}")

    def text(self) -> str:
        plan = ", ".join(f"{k}={v}" for k, v in self.plan.items())
        return "\n".join([self.summary(), f"  plan: {plan}",
                          f"  before: {self.before.line()}", f"  after:  {self.after.line()}"]
                         + [f"  not smoothed -- {s}" for s in self.skipped])


@dataclass
class SmoothingFit(CheckReport):
    """What :func:`calibrate_smoothing` found: the best plan and how it does."""

    plan: dict = field(default_factory=dict)
    result: SmoothingReport | None = None
    tried: int = 0
    feasible: int = 0                # plans that kept the shape within tolerance
    tolerance: float | None = None
    edge: float = 0.0                # mean edge length of the surfaces

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.ok

    def summary(self) -> str:
        plan = ", ".join(f"{k}={v}" for k, v in self.plan.items())
        if self.result is None:
            return f"no plan kept the shape within {self.tolerance:.4g} ({self.tried} tried)"
        return (f"best of {self.tried} plans ({self.feasible} within tolerance "
                f"{self.tolerance:.4g}): {plan} -- " + self.result.summary())

    def text(self) -> str:
        lines = [self.summary()]
        if self.result is not None:
            lines += [f"  before: {self.result.before.line()}",
                      f"  after:  {self.result.after.line()}"]
        return "\n".join(lines + [f"  not smoothed -- {s}" for s in self.skipped])


def smooth_surface(deck, parts, *, angle: float | None = None, spikes: float | None = 0.1,
                   length: float | None = None, iterations: int = 0,
                   tangential: int = 0, lam: float = 0.5, reference=None,
                   tolerance: float | None = None) -> SmoothingReport:
    """Clean up the surfaces of ``parts`` in place, in three steps; measure before and after.

    Parameters
    ----------
    angle : float, optional
        Feature angle (degrees): edges sharper than this are kept. Give one on
        an angular surface; without it a shell part's whole surface is smoothed.
    spikes : float or None
        Put back nodes standing out of the surface by more than this many edge
        lengths beyond their neighbours (:meth:`MeshSmoother.remove_spikes`);
        ``None`` skips the step.
    length, iterations
        Then Taubin-smooth ``iterations`` passes, removing unevenness shorter
        than ``length`` (model units); ``iterations=0`` skips the step.
    tangential : int
        Then this many in-surface passes to even out distorted elements.
    reference : Deck, optional
        A mesh with the same node ids to measure the distance to.
    tolerance : float, optional
        How far a node not taken for a spike may move off the surface for the
        report to be ``ok``.
    """
    from .smoother import MeshSmoother

    parts = [int(p) for p in parts]
    smoother = MeshSmoother(deck, parts=parts, angle=angle)
    report = SmoothingReport(plan=_plan(angle, spikes, length, iterations, tangential),
                             tolerance=tolerance)
    probe = _Probe(smoother, reference)
    report.before = probe.state(deck, parts)
    if spikes is not None:
        report.spikes = smoother.remove_spikes(spikes)
    spiked = probe.moved()
    if iterations:
        report.moved = smoother.run(iterations=iterations, lam=lam, length=length)
    if tangential:
        report.moved = max(report.moved, smoother.run(iterations=tangential, lam=lam,
                                                      tangential=True))
    report.after = probe.state(deck, parts, exclude=spiked)
    report.skipped = list(smoother.skipped)
    return report


def calibrate_smoothing(deck, parts, *, angle: float | None = None, reference=None,
                        tolerance: float | None = None, lengths=(3.0, 6.0),
                        iterations=(5, 20), tangential=(0, 5, 20),
                        spikes=(None, 0.1), lam: float = 0.5,
                        apply: bool = False) -> SmoothingFit:
    """Try smoothing plans on ``parts`` and return the best (the deck is left as it was).

    Every combination of ``spikes`` thresholds, Taubin steps (no step, or each
    of ``lengths`` -- in edge lengths -- with each count in ``iterations``) and
    ``tangential`` pass counts is run and measured. Without ``reference`` the
    best plan keeps every node not taken for a spike within ``tolerance``
    (default a tenth of the mean edge length) of the surface, and among those
    leaves the fewest quality findings, then the smoothest surface, then does
    the least. With ``reference`` (same node ids) it is the plan closest to it.

    ``apply=True`` leaves the best plan applied.
    """
    from .smoother import MeshSmoother, mean_edge_length

    parts = [int(p) for p in parts]
    smoother = MeshSmoother(deck, parts=parts, angle=angle)
    surfaces = smoother.surfaces()
    edge = float(np.mean([mean_edge_length(c, t) for _, t, c, _, _ in surfaces])) \
        if surfaces else 0.0
    if tolerance is None:
        tolerance = 0.1 * edge
    fit = SmoothingFit(tolerance=tolerance, edge=edge, skipped=list(smoother.skipped))
    if not surfaces:
        return fit

    nids = sorted_unique(np.concatenate([t.nid for _, t, _, _, _ in surfaces]))
    original = deck.geometry.coordinates_of(nids)
    taubin = [(None, 0)] + [(float(f"{f * edge:.4g}"), n) for f in lengths for n in iterations]
    best, best_key = None, None
    for threshold in spikes:
        for length, count in taubin:
            for slide in tangential:
                if threshold is None and not count and not slide:
                    continue
                try:
                    report = smooth_surface(deck, parts, angle=angle, spikes=threshold,
                                            length=length, iterations=count,
                                            tangential=slide, lam=lam,
                                            reference=reference,
                                            tolerance=None if reference is not None
                                            else tolerance)
                finally:
                    deck.geometry.overlay(nids, original)
                fit.tried += 1
                within = report.after.deviation <= tolerance
                fit.feasible += within
                work = (threshold is not None) + count + slide
                if reference is not None:
                    key = (report.after.reference_rms, work)
                elif within:
                    key = (report.after.issues, round(report.after.roughness, 4), work)
                else:
                    continue
                if best_key is None or key < best_key:
                    best, best_key = report, key
    if best is not None:
        fit.plan, fit.result = best.plan, best
        if apply:
            smooth_surface(deck, parts, **best.plan, lam=lam)
    return fit


# -- measuring ------------------------------------------------------------------------ #

def _plan(angle, spikes, length, iterations, tangential) -> dict:
    return {"angle": angle, "spikes": spikes, "length": length,
            "iterations": iterations, "tangential": tangential}


class _Probe:
    """Measures the surfaces of a smoother's parts against their state at creation."""

    def __init__(self, smoother, reference) -> None:
        from .smoother import _node_normals

        self.smoother = smoother
        self.reference = reference
        self.start = []
        for _, topo, coords, _, _ in smoother.surfaces():
            self.start.append((topo, coords.copy(), _node_normals(coords, topo)))

    def moved(self) -> set[int]:
        """Node ids moved since creation (the spikes, when asked right after that step)."""
        out: set[int] = set()
        for topo, coords, _ in self.start:
            now = self.smoother._coordinates(topo.nid)
            out |= set(topo.nid[(now != coords).any(axis=1)].tolist())
        return out

    def state(self, deck, parts, exclude=()) -> SurfaceState:
        from .quality import MeshQuality

        state = SurfaceState()
        counts = MeshQuality(deck, parts=parts).run().counts()
        state.findings = {k: n for k, n in counts.items() if k in QUALITY_KINDS and n}
        excess, worst, deviation, ref_sq, ref_n = [], 0.0, 0.0, 0.0, 0
        exclude = np.fromiter(exclude, dtype=np.int64) if exclude else np.zeros(0, np.int64)
        for (_kind, topo, coords, fixed, crease), (_, start, normals) in zip(
                self.smoother.surfaces(), self.start, strict=True):
            e = _excess(coords, topo, fixed, crease)
            excess.append(e)
            worst = max(worst, float(e.max()) if len(e) else 0.0)
            keep = ~np.isin(topo.nid, exclude)
            off = np.abs(np.einsum("ij,ij->i", coords - start, normals))[keep]
            deviation = max(deviation, float(off.max()) if len(off) else 0.0)
            if self.reference is not None:
                ref, found = self.reference.geometry.coordinates_of(topo.nid, missing="mask")
                ref_sq += float(((coords[found] - ref[found]) ** 2).sum())
                ref_n += int(found.sum())
        allx = np.concatenate(excess) if excess else np.zeros(0)
        state.roughness = float(np.sqrt((allx ** 2).mean())) if len(allx) else 0.0
        state.roughest = worst
        state.deviation = deviation
        if self.reference is not None:
            if not ref_n:
                raise ValueError("the reference shares no node id with the smoothed parts")
            state.reference_rms = float(np.sqrt(ref_sq / ref_n))
        return state


def _excess(coords, topo, fixed, crease) -> np.ndarray:
    """Per free node: how far it stands out of the surface beyond its neighbours,
    in edge lengths -- the quantity :meth:`MeshSmoother.remove_spikes` acts on."""
    from .smoother import _node_normals

    on_crease = np.zeros(len(coords), dtype=bool)
    on_crease[[i for i, nb in crease.items() if len(nb) == 2]] = True
    free = ~fixed & ~on_crease & (topo.ring_deg > 0)
    mask = topo.ring_mask[..., 0] > 0
    deg = np.maximum(mask.sum(axis=1), 1)
    edge = (np.linalg.norm(coords[topo.ring_idx] - coords[:, None], axis=2)
            * mask).sum(axis=1) / deg
    normals = _node_normals(coords, topo)
    centroid = (coords[topo.ring_idx] * topo.ring_mask).sum(axis=1) / deg[:, None]
    offset = np.einsum("ij,ij->i", coords - centroid, normals)
    measure = mask & free[topo.ring_idx]
    some = measure.any(axis=1)
    typical = np.zeros(len(coords))
    around = np.where(measure, offset[topo.ring_idx], np.nan)
    typical[some] = np.nanmedian(around[some], axis=1)
    use = free & some & (edge > 0)
    return np.abs(offset - typical)[use] / edge[use]
