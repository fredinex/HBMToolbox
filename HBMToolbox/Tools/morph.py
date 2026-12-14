"""HBMToolbox.Tools.morph -- deform a model to a target, kriging chosen parts.

A deformed variant of a model (a *target*: the same mesh after a positioning
run, a simulation, a scaling tool) gives new coordinates for every node. Most
parts should simply take them; some should not -- a flesh part the target
distorted, a ligament whose route the target does not know. :func:`morph_to_target`
does both in one step:

1. per **kriging group** (connected parts kriged together), the control points:
   the nodes the group shares with the rest of the model (its *interface*),
   optionally the master nodes of its ``*CONTACT_TIED_*`` and any nodes named
   explicitly -- initial position from the model, current from the target;
2. every other node the target defines takes the target's coordinates -- before
   the morph, so contact enforcement meets the partners where the target put them;
3. each group is morphed by its dual-kriging field from its initial positions,
   so its interface lands exactly on the target and its interior follows smoothly
   (optionally in increments that keep it out of its sliding-contact partners);
4. optionally, nodes the field carried into named **obstacle parts** are pushed
   back out to a clearance and the correction is relaxed over the mesh
   (:class:`~HBMToolbox.Tools.ClearanceProjector`).

The deck is changed in place; the returned :class:`TargetMorph` says what was
done and whether the result may be written: ``ok`` is False when the clearance
pass did not converge or breached a stated quality limit, or when the kriged
parts penetrate a contact as they did not before -- the mesh then still
penetrates, or is damaged, and must not be written as if finished.

Whether they penetrate is asked of :class:`~HBMToolbox.Tools.PenetrationChecker`,
not of the morph (:class:`ContactChange`): the contacts round the kriged nodes
are measured before anything moves and again at the end, and what the kriged
parts take part in that is new, deeper or newly crossed decides. The morph's
own count of nodes it could not free is reported beside it; it is the
enforcement's working figure -- it has read 19 where the checker found 10 -- and
it knows nothing of crossed edges.

Typical use::

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import morph_to_target

    deck = read("model.k")
    report = morph_to_target(deck, read("target.k"), [[5]], use_tied=True,
                             obstacles=[[12, 13]], clearance=0.3)
    print(report.text())
    if report.ok:
        deck.write("morphed.k")

The builder classes underneath (:class:`~HBMToolbox.Tools.KrigingInterpolator`,
:class:`~HBMToolbox.Tools.KrigingControlPoints`) remain the way to anything this
workflow does not cover -- control points from arrays, a field evaluated
elsewhere, a morph without a target deck.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .report import CheckReport


@dataclass
class KrigingStep:
    """One kriging group of :func:`morph_to_target`."""

    parts: list[int]
    interface: int = 0               # control points from shared nodes
    tied: int = 0                    # control points from tied contacts
    given: int = 0                   # control points named by the caller
    decimated_to: int | None = None  # control points left after decimation
    nodes: int = 0                   # nodes the field moved
    contacts_unconverged: int = 0    # substeps whose contact active set never settled
    contacts_penetrating: int = 0    # nodes still inside a contact's required gap

    @property
    def control_points(self) -> int:
        return self.interface + self.tied + self.given

    def line(self) -> str:
        sources = [f"{n} {what}" for n, what in ((self.interface, "interface"),
                                                 (self.tied, "tied"),
                                                 (self.given, "given")) if n]
        text = (f"parts {', '.join(map(str, self.parts))}: {self.nodes} node(s) morphed "
                f"from {self.control_points} control point(s) ({', '.join(sources)})")
        if self.decimated_to is not None:
            text += f", decimated to {self.decimated_to}"
        if self.contacts_penetrating:
            text += (f"; enforcement could not free {self.contacts_penetrating} "
                     "node(s)")
        if self.contacts_unconverged:
            text += (f"; {self.contacts_unconverged} contact substep(s) hit max_iter "
                     "before the active set settled")
        return text


@dataclass
class ContactChange:
    """What the kriged parts take part in, in the model's contacts, that they did
    not before the morph -- as :class:`~HBMToolbox.Tools.PenetrationChecker`
    measures it, round the kriged nodes (their places before and after).

    A finding *touches* the kriged parts when its node, its edge or the facet it
    struck has a kriged node. ``new`` are the penetrations among those that were
    not there before, ``deeper`` the ones that were and have gone deeper than the
    checker's own tolerance, ``crossed`` the edge intersections that were not
    there. ``coincident_solids`` lists new coincident element pairs touching a
    kriged node. ``before`` and ``after`` count penetrations and crossed edges.
    """

    new: list = field(default_factory=list)
    deeper: list = field(default_factory=list)
    crossed: list = field(default_factory=list)
    before: tuple[int, int] = (0, 0)
    after: tuple[int, int] = (0, 0)
    coincident_solids: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.new or self.deeper or self.crossed or self.coincident_solids)

    def summary(self) -> str:
        counts = (f"{self.before[0]} -> {self.after[0]} penetration(s), "
                  f"{self.before[1]} -> {self.after[1]} crossed edge(s) touching the "
                  "kriged parts")
        if self.ok:
            return f"contact check: nothing new ({counts})"
        found = [f"{len(x)} {what}" for x, what in (
            (self.new, "new penetration(s)"), (self.deeper, "deeper"),
            (self.crossed, "new crossed edge(s)"),
            (self.coincident_solids, "new coincident solid pair(s)")) if x]
        deepest = max((p.depth for p in (*self.new, *self.deeper)), default=None)
        return ("CONTACTS VIOLATED: " + ", ".join(found)
                + ("" if deepest is None else f", deepest {deepest:.4g}")
                + f" ({counts})")


@dataclass
class TargetMorph(CheckReport):
    """What :func:`morph_to_target` did (see the module docstring).

    ``ok`` is False when the clearance pass did not converge or breached a
    quality limit, or when the kriged parts penetrate a contact as they did not
    before (:attr:`contacts`, measured by
    :class:`~HBMToolbox.Tools.PenetrationChecker`; without that check, when
    contact enforcement counted nodes it could not free). Substeps that hit
    ``max_iter`` are reported, not judged. ``complete`` is False when a tied or
    sliding contact could not be followed (``skipped``).
    """

    steps: list[KrigingStep] = field(default_factory=list)
    surrounding: int = 0             # nodes that took the target's coordinates
    clearance: object = None         # the ClearanceReport, when obstacles were named
    #: The :class:`ContactChange`, when the contacts were checked (``check_contacts``).
    contacts: ContactChange | None = None

    @property
    def contacts_ok(self) -> bool:
        """False when the kriged parts penetrate a contact as they did not before
        (:attr:`contacts`) -- or, where that was not checked, when contact
        enforcement counted nodes still inside a contact's required gap."""
        if self.contacts is not None:
            return self.contacts.ok
        return not any(s.contacts_penetrating for s in self.steps)

    @property
    def ok(self) -> bool:
        return (self.clearance is None or self.clearance.ok) and self.contacts_ok

    def summary(self) -> str:
        morphed = sum(s.nodes for s in self.steps)
        text = (f"morphed {morphed} node(s) in {len(self.steps)} kriging group(s); "
                f"{self.surrounding} other node(s) took the target's coordinates")
        inside = sum(st.contacts_penetrating for st in self.steps)
        unsettled = sum(st.contacts_unconverged for st in self.steps)
        if self.contacts is not None:
            text += "; " + self.contacts.summary()
            if inside:
                text += f" (the enforcement's own count: {inside} node(s))"
        elif inside:
            text += f"; contact enforcement left {inside} node(s) still penetrating"
        if unsettled:
            text += (f"; {unsettled} contact substep(s) hit max_iter before the active "
                     "set settled")
        if self.clearance is not None:
            text += "; " + self.clearance.summary()
        if not self.complete:
            text += f" -- {self.coverage()}"
        return text

    def text(self) -> str:
        lines = [self.summary()] + [f"  {s.line()}" for s in self.steps]
        lines += [f"  not followed -- {skip}" for skip in self.skipped]
        return "\n".join(lines)


def morph_to_target(deck, target, groups, *, use_tied: bool = False,
                    control_nodes: Sequence[int] | None = None,
                    kernel: str = "linear", drift: str = "linear", nugget: float = 0.0,
                    scale: float | None = None,
                    distance: str = "euclidean", decimate: float | None = None,
                    enforce_contacts: bool = False, substeps: int = 10,
                    contact_tol: float = 1e-4, contact_offset: float = 0.0,
                    contact_thickness: bool = True,
                    check_contacts: bool | None = None,
                    obstacles: Sequence[Sequence[int]] | None = None,
                    clearance: float = 0.0, clearance_from_thickness: bool = False,
                    attachment_transition: float = 0.0, activation_band: float = 0.0,
                    relax_iterations: int = 20, max_step: float | None = None,
                    clearance_max_iter: int = 20, min_jacobian: float | None = None,
                    max_edge_change: float | None = None,
                    verbose: bool = False) -> TargetMorph:
    """Deform ``deck`` in place to ``target``, kriging ``groups`` of parts.

    Parameters
    ----------
    deck : Deck
        The model at its initial coordinates; changed in place.
    target : Deck
        A deformed variant of the same model; only its nodal coordinates are used.
    groups : sequence of sequences of int
        Kriging groups: the parts of one group are kriged together, the groups in
        turn. A flat list of ids is one group.
    use_tied : bool
        Also take control points from ``*CONTACT_TIED_*`` on a group's parts (the
        nearest master node of each tied slave).
    control_nodes : sequence of int, optional
        Further control nodes (initial from ``deck``, current from ``target``);
        only with a single group, since they anchor one field.
    kernel, drift, nugget, scale, distance
        The field (see :meth:`KrigingInterpolator.setCovariance` /
        :meth:`~KrigingInterpolator.setDistance`). ``scale`` is the shape length
        or Wendland support radius of the kernels that have one (``gaussian``,
        ``wendland_c2``, ...); ``None`` for the others.
    decimate : float, optional
        Thin the control points to those needed to reproduce the motion within
        this length -- the gap that may open at a dropped control point.
    enforce_contacts, substeps, contact_tol, contact_offset, contact_thickness
        Morph in ``substeps`` increments, keeping the kriged parts out of their
        non-tied contact partners (:meth:`KrigingInterpolator.enforceContacts`);
        ``contact_thickness`` (default on) keeps their contact thickness as well
        as the offset; off, the nodes rest on the mid-surfaces.
    check_contacts : bool, optional
        Measure the contacts round the kriged nodes before and after with
        :class:`~HBMToolbox.Tools.PenetrationChecker` and let what is new decide
        ``ok`` (:class:`ContactChange`, :attr:`TargetMorph.contacts`). Default:
        as ``enforce_contacts``. On without enforcement it says what a plain
        morph did to the contacts. Two focused checks: seconds on a body model.
    obstacles : sequence of sequences of int, optional
        Obstacle part groups the kriged parts must stay out of, corrected after
        the morph; the remaining ``clearance*``, ``attachment_transition``,
        ``activation_band``, ``relax_iterations``, ``max_step``,
        ``clearance_max_iter``, ``min_jacobian`` and ``max_edge_change`` go to
        :class:`~HBMToolbox.Tools.ClearanceProjector`.
    verbose : bool
        Progress messages on stdout.

    Raises
    ------
    ValueError
        No groups, ``control_nodes`` with several groups, a control node missing
        from either deck, or a group with no control point at all.
    """
    from . import ClearanceProjector, KrigingControlPoints, KrigingInterpolator

    groups = _groups(groups)
    control_nodes = sorted({int(n) for n in control_nodes or ()})
    if control_nodes and len(groups) > 1:
        raise ValueError(f"control_nodes anchor one field, but {len(groups)} groups were given")
    report = TargetMorph()

    # 1. every group's control points from the pristine model, before anything moves
    prepared = []
    kriged: set[int] = set()
    for group in groups:
        step = KrigingStep(parts=group)
        control = KrigingControlPoints()
        control.addMeshedPoints(deck.graph, group, current=target.graph)
        step.interface = len(control.interface_nodes)
        if use_tied:
            control.addTiedPoints(deck, group, target.graph)
            step.tied = len(control.tied_nodes)
            report.skipped += control.skipped
        if control_nodes:
            for source, name in ((deck, "model"), (target, "target")):
                _, found = source.graph.node_coordinates_of(control_nodes, missing="mask")
                if not found.all():
                    absent = np.asarray(control_nodes)[~found].tolist()
                    raise ValueError(f"control node(s) {absent} not in the {name}")
            current, _ = target.graph.node_coordinates_of(control_nodes, missing="mask")
            control.add_nodes(deck.graph, control_nodes, current)
            step.given = len(control_nodes)
        if not control:
            hint = "" if use_tied else " (use_tied=True may find some)"
            raise ValueError(f"no control points for parts {group}{hint}")
        nodes = set(deck.graph.part_mesh(group)[1])
        prepared.append((step, control, nodes))
        kriged |= nodes

    if check_contacts is None:
        check_contacts = enforce_contacts
    kriged_ids = np.fromiter(sorted(kriged), dtype=np.int64, count=len(kriged))
    start = deck.geometry.coordinates_of(kriged_ids) if check_contacts else None
    before = _touching(deck, kriged_ids, start) if check_contacts else None

    # 2. the surrounding structure takes the target's shape first, so contact
    #    enforcement meets the partners where the target puts them
    t_ids, t_xyz = target.geometry.node_coordinate_table()
    keep = ~np.isin(t_ids, np.fromiter(kriged, dtype=np.int64, count=len(kriged)))
    # ... but which side of a partner a kriged node started on is a fact about the
    # pristine model, so remember where those partners were
    reference = (deck.geometry.coordinates_of(t_ids[keep], missing="nan")
                 if enforce_contacts else None)
    if reference is not None:
        found = ~np.isnan(reference).any(axis=1)
        reference = (t_ids[keep][found], reference[found])
    report.surrounding = int(deck.geometry.overlay(t_ids[keep], t_xyz[keep]))
    _say(verbose, f"applied the target to {report.surrounding} surrounding node(s)")

    # 3. each group by its own field; no step moves another group's nodes, so
    #    every field is evaluated at the initial coordinates
    for step, control, nodes in prepared:
        _say(verbose, f"kriging parts {step.parts} ...")
        krig = KrigingInterpolator(deck, control=control, verbose=verbose, progress=verbose)
        krig.addParts(step.parts)
        krig.setCovariance(kernel, drift=drift, nugget=nugget, scale=scale)
        krig.setDistance(distance)
        if decimate is not None:
            krig.decimateControlPoints(decimate)
            step.decimated_to = len(krig.control)
        if enforce_contacts:
            krig.enforceContacts(substeps=substeps, tol=contact_tol, offset=contact_offset,
                                 thickness=contact_thickness,
                                 reference=reference, check=False)
        krig.morph(deck, node_ids=nodes)
        step.nodes = len(nodes)
        if enforce_contacts:
            step.contacts_unconverged = krig.contacts_unconverged
            step.contacts_penetrating = krig.contacts_penetrating
        report.skipped += krig.contacts_skipped
        report.steps.append(step)

    # 4. the field knows nothing of the bone between its control points
    if obstacles:
        projector = (ClearanceProjector(deck, verbose=verbose)
                     .addParts(sorted({pid for g in groups for pid in g}))
                     .setClearance(clearance, from_thickness=clearance_from_thickness)
                     .setAttachment(transition=attachment_transition)
                     .setActivation(activation_band)
                     .setRelaxation(relax_iterations)
                     .setLimits(max_step=max_step, max_iter=clearance_max_iter,
                                min_jacobian=min_jacobian, max_edge_change=max_edge_change))
        for obstacle in _groups(obstacles):
            projector.addObstacleParts(obstacle)
        report.clearance = projector.run()
        report.skipped += report.clearance.skipped

    # 5. what the kriged parts now take part in that they did not: the verdict
    if check_contacts:
        _say(verbose, "checking the contacts round the kriged parts ...")
        end = deck.geometry.coordinates_of(kriged_ids)
        after = _touching(deck, kriged_ids, np.vstack([start, end]))
        report.contacts = _contact_change(before, after, graph=deck.graph,
                                          tol=contact_tol if enforce_contacts else 0.0)
    return report


#: A penetration is *deeper* when it grew by more than the checker's own relative
#: tolerance of its contact distance (:meth:`PenetrationChecker.run`'s ``rel_tol``)
#: -- or its absolute floor, whichever is larger.
_DEEPER_REL, _DEEPER_TOL = 1e-3, 1e-6


def _touching(deck, nodes: np.ndarray, focus: np.ndarray) -> tuple[dict, dict, dict]:
    """Penetrations, crossed edges and coincident solids touching ``nodes`` (sorted
    ids), measured round ``focus`` (their coordinates), each by a key
    that is the same before and after a morph."""
    from .._arrays import in_sorted
    from .penetration import PenetrationChecker, PenetrationReport

    found = PenetrationChecker(deck).run(focus=focus, baseline=PenetrationReport())

    def touches(*ids) -> bool:
        return bool(in_sorted(np.asarray(ids, dtype=np.int64), nodes).any())

    pens: dict = {}
    for p in found.penetrations:
        if not touches(p.node, *(p.edge or ()), *(p.against or ())):
            continue
        key = (p.contact_index, p.node, p.edge)
        if key not in pens or p.depth > pens[key].depth:
            pens[key] = p
    crossed = {(x.contact_index, x.edge, x.facet): x for x in found.intersections
               if touches(*x.edge, *x.facet)}
    coincident = {(x.contact_index, x.elements): x for x in found.coincident_solids
                  if touches(*x.nodes[0], *x.nodes[1])}
    return pens, crossed, coincident


def _contact_change(before, after, *, tol: float = 0.0, graph=None) -> ContactChange:
    """What ``after`` holds that ``before`` did not (both from :func:`_touching`).
    With ``tol`` (and the ``graph`` the findings were made in) a penetration no
    deeper than ``tol``, and an edge crossing a facet with an end no farther than
    ``tol`` from its plane, are a touch within the enforcement's own tolerance,
    not a new finding."""
    pens0, crossed0, coincident0 = before
    pens1, crossed1, coincident1 = after
    if tol > 0.0:
        pens1 = {k: p for k, p in pens1.items() if p.depth > tol}
        crossed1 = {k: x for k, x in crossed1.items() if _clear_by(x, graph, tol)}
    change = ContactChange(before=(len(pens0), len(crossed0)),
                           after=(len(pens1), len(crossed1)))
    for key, pen in pens1.items():
        was = pens0.get(key)
        if was is None:
            change.new.append(pen)
        elif pen.depth > was.depth + max(
                _DEEPER_TOL,
                _DEEPER_REL * 0.5 * (pen.slave_thickness + pen.master_thickness)):
            change.deeper.append(pen)
    change.coincident_solids = [x for k, x in coincident1.items() if k not in coincident0]
    change.crossed = [x for key, x in crossed1.items() if key not in crossed0]
    for found in (change.new, change.deeper):
        found.sort(key=lambda p: -p.depth)
    return change


def _clear_by(crossing, graph, tol: float) -> bool:
    """Whether both ends of the crossing's edge lie farther than ``tol`` from the
    plane of the facet it crosses."""
    a, b, c = graph.node_coordinates_of(list(crossing.facet))
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal)
    if length == 0.0:
        return True
    ends = graph.node_coordinates_of(list(crossing.edge))
    return bool((np.abs((ends - a) @ (normal / length)) > tol).all())


def _groups(groups) -> list[list[int]]:
    """``[5, 7]`` -> ``[[5, 7]]``; ``[[1, 2], [5]]`` stays; empty groups are an error."""
    groups = list(groups)
    if groups and not isinstance(groups[0], (list, tuple, set, np.ndarray)):
        groups = [groups]
    out = [[int(p) for p in g] for g in groups]
    if not out or not all(out):
        raise ValueError("at least one non-empty group of part ids is needed")
    return out


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(message, flush=True)
