"""The :class:`InjuryExtractor` -- injury criteria straight from a binout.

Wraps a :class:`HBMToolbox.Tools.Binout` (and, for CSDM, a DynaParser deck) and
pulls the right channels for a given node / set of parts, then defers the maths
to :mod:`HBMToolbox.InjuryExtractor.criteria`.
"""

from __future__ import annotations

import logging
import warnings
from time import perf_counter as _now

import numpy as np

from .._arrays import sorted_unique
from ..DynaParser.keywords.element import ElementShellKeyword
from .criteria import (
    CHEST_DEFLECTION_CFC,
    CHEST_POINTS_1,
    CHEST_POINTS_4,
    DAMAGE_BETA,
    DAMAGE_WINDOW_MS,
    KG_MM_MS,
    NODAL_COMPONENTS,
    NODAL_QUANTITIES,
    STRAIN_MEASURES,
    BricResult,
    ChestDeflectionResult,
    CsdmResult,
    DamageResult,
    HicResult,
    MpsResult,
    NodalHistoryResult,
    PvpResult,
    RibFractureResult,
    RibRiskCoeffs,
    SecforcResult,
    TibiaFilterWarning,
    TibiaIndexResult,
    UnitSystem,
    _csdm_curves,
    _up_to_erosion,
    bric,
    chest_deflection,
    damage,
    damage_window,
    hic,
    max_principal_from_components,
    mps_reduce,
    normalise_strain_plane,
    principal_extremes_from_components,
    resolve_rib_processing,
    resultant,
    signed_peaks,
    virtual_power,
)
from .criteria import rib_fracture as _rib_fracture
from .filters import cfc_filter, cfc_filter_up_to_erosion
from .plots import (
    plot_bric,
    plot_chest_deflection,
    plot_csdm,
    plot_damage,
    plot_hic,
    plot_mps,
    plot_nodal_history,
    plot_pvp,
    plot_ribfx,
    plot_secforc,
    plot_tibia_index,
)
from .specs import (
    BricSpec,
    ChestDeflectionSpec,
    CsdmSpec,
    DamageSpec,
    HicSpec,
    MpsSpec,
    NodalHistorySpec,
    PvpSpec,
    RibfxSpec,
    SecforcSpec,
    TibiaIndexSpec,
)

logger = logging.getLogger(__name__)

#: Bytes one rib-strain piece may hold at once (see ``_chunked_surface_peaks``).
_RIB_CHUNK_BUDGET = 256 * 1024 * 1024

#: ``nodout`` channel names for translational acceleration (x, y, z).
NODOUT_ACCEL = ("x_acceleration", "y_acceleration", "z_acceleration")

#: ``nodout`` channel names for angular (rotational) velocity about x, y, z.
NODOUT_RVEL = ("rx_velocity", "ry_velocity", "rz_velocity")

#: ``nodout`` channel names for the current nodal position (x, y, z).
NODOUT_COORD = ("x_coordinate", "y_coordinate", "z_coordinate")

#: ``nodout`` channel names for nodal displacement (x, y, z) -- the fallback
#: where a run wrote no coordinates; the position is then the deck's ``*NODE``
#: plus this.
NODOUT_DISP = ("x_displacement", "y_displacement", "z_displacement")

#: ``nodout`` channel names for translational velocity (x, y, z).
NODOUT_VEL = ("x_velocity", "y_velocity", "z_velocity")

#: The ``nodout`` channels each of :data:`.criteria.NODAL_QUANTITIES` is read
#: from, x, y, z.
NODOUT_CHANNELS = {"displacement": NODOUT_DISP, "velocity": NODOUT_VEL,
                   "acceleration": NODOUT_ACCEL}

#: ``elout`` strain-component channel names (xx, yy, zz, xy, yz, zx). The exact
#: naming depends on the LS-DYNA version and ``STRFLG``; override via the
#: ``strain_vars`` argument of :meth:`InjuryExtractor.csdm` if it differs.
ELOUT_STRAIN = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")

#: ``elout`` stress-component channel names (xx, yy, zz, xy, yz, zx), read by the
#: PVP criterion alongside the strains. Unlike the strains (which need
#: ``STRFLG=1``) these are written by default. Override via the ``stress_vars``
#: argument of :meth:`InjuryExtractor.pvp` if a deck spells them differently.
ELOUT_STRESS = ("sig_xx", "sig_yy", "sig_zz", "sig_xy", "sig_yz", "sig_zx")

#: ``secforc`` channel names for the three force components (x, y, z). Override
#: per call via ``force_vars`` if a deck / LS-DYNA version spells them differently.
SECFORC_FORCE = ("x_force", "y_force", "z_force")

#: ``secforc`` channel names for the three moment components (x, y, z).
SECFORC_MOMENT = ("x_moment", "y_moment", "z_moment")

#: ``elout/shell`` strain-component channel names for the two outer surfaces
#: (xx, yy, zz, xy, yz, zx). ``lower`` / ``upper`` are the strains at the lower /
#: upper outermost integration points. The rib-fracture criterion uses the shell
#: MID-PLANE (membrane) strain, which LS-DYNA does *not* write directly -- it is
#: the mean of these two surfaces (bending cancels). Override the names per call
#: via ``strain_vars`` if a deck / ``STRFLG`` spells them differently.
ELOUT_SHELL_STRAIN = {
    "lower": ("lower_eps_xx", "lower_eps_yy", "lower_eps_zz",
              "lower_eps_xy", "lower_eps_yz", "lower_eps_zx"),
    "upper": ("upper_eps_xx", "upper_eps_yy", "upper_eps_zz",
              "upper_eps_xy", "upper_eps_yz", "upper_eps_zx"),
}


def _unique_ids(eids: list[int], label: str) -> list[int]:
    """*eids* with each id once, in the order first given.

    An element named twice -- a repeated id, overlapping ranges, a part listed
    twice -- is one element: counted twice its volume weighs double in CSDM's
    total and damaged volume alike, and the fraction moves.
    """
    unique = list(dict.fromkeys(eids))
    if len(unique) != len(eids):
        logger.info("%s: %d repeated element id(s) counted once",
                    label, len(eids) - len(unique))
    return unique


def _eroded_during_run(values: np.ndarray) -> np.ndarray:
    """Per element: finite at the first state, non-finite at some later one."""
    bad = ~np.isfinite(values)
    return bad.any(axis=0) & ~bad[0]


def _peak_over_states(strain1: np.ndarray) -> np.ndarray:
    """Per-element peak (max) over the state axis, up to the element's erosion.

    A deleted/eroded shell shows up as ``NaN`` / ``inf`` (also the f32 overflow
    of huge sentinel strains) from the state it is deleted at; its strain counts
    only up to that state (:func:`_up_to_erosion`), so neither the element nor
    its rib turns non-finite, and a value after the deletion cannot count. An
    element non-finite from the first state stays ``-inf`` (unmeasured) and is
    dropped by the per-rib reduction. If LS-DYNA writes zeros or freezes the
    last value instead of a non-finite one, the max over time is the strain up
    to erosion all the same. The all-finite case takes a fast path with no copy.
    """
    return np.max(_up_to_erosion(strain1), axis=0)


def _unmeasured(peak, criterion: str, fate: str) -> int:
    """How many elements of a peak-over-time array never had a finite value.

    Non-finite states are set to ``-inf`` before the peak is taken (see
    :func:`_peak_over_states`), so an element non-finite in *every* state ends at
    ``-inf`` -- deleted from the start, or not written at all. The criterion runs
    without it; this is the count that says so, on the result and in the log.
    """
    if peak is None:
        return 0
    count = int(np.count_nonzero(~np.isfinite(np.asarray(peak, dtype=float))))
    if count:
        logger.warning("%s: %d of %d element(s) have no finite result in any "
                       "state (deleted/eroded, or not written) and are %s",
                       criterion, count, np.size(peak), fate)
    return count


class _Components:
    """The six components of a tensor, produced one at a time.

    A sequence rather than a list: :func:`~.criteria.virtual_power` contracts
    stress against strain rate component by component and needs one pair at
    once, so indexing it is what lets ``prepare_pvp`` read a component out of
    the binout at the moment it is wanted and let go of it again. A brain-sized
    selection is a couple of hundred megabytes per component, and PVP is the
    one criterion that reads two tensors -- twelve of those in memory together
    is what made it the expensive one.

    ``__len__`` and ``__getitem__`` are the whole protocol ``virtual_power``
    uses, so a plain list of arrays still works there and costs nothing.
    """

    __slots__ = ("_names", "_read")

    def __init__(self, names, read) -> None:
        self._names = tuple(names)
        self._read = read

    def __len__(self) -> int:
        return len(self._names)

    def __getitem__(self, index):
        return self._read(self._names[index])


class InjuryExtractor:
    """Compute HIC, BrIC and CSDM directly from LS-DYNA results.

    Parameters
    ----------
    binout : Binout
        An open :class:`HBMToolbox.Tools.Binout`.
    deck : ~HBMToolbox.DynaParser.Deck, optional
        A DynaParser deck. Required for :meth:`csdm` (it supplies the brain
        element membership and the per-element volumes); not needed for HIC/BrIC.
    id_offset : int, optional
        What to add to a **model** id to reach the one the solver wrote into
        the binout. An HBM included into a larger model with
        ``*INCLUDE_TRANSFORM`` has its nodes, elements and sections shifted by
        ``IDNOFF`` / ``IDEOFF`` / ..., and that shift is applied by the solver
        rather than written back into the file the deck was read from -- so
        the two disagree by exactly this, and nothing in either says by how
        much. Default 0: the deck was run as it stands.

        Every id passed to this class is a model id, and every id it hands
        back is one. The offset is added in one place only, where an id is
        turned into a binout column, so a selection, a cache's
        ``element_ids`` and anything drawn against the deck geometry all stay
        in the model's own numbering. Part and ``*SET`` ids are never offset:
        they are resolved through the deck, and only the elements they expand
        to are looked up.

    Examples
    --------
    ::

        from HBMToolbox.Tools import Binout
        from HBMToolbox.InjuryExtractor import InjuryExtractor
        from HBMToolbox import DynaParser

        inj = InjuryExtractor(Binout("binout*"), deck=DynaParser.read("model.k"))
        inj.hic(node_id=100000).value          # HIC15, kg-mm-ms defaults
        inj.bric(node_id=100000)
        inj.csdm(part_ids=[700, 701], threshold=0.25)

        # The same model, included into a vehicle with an offset of 10M:
        inj = InjuryExtractor(binout, deck=deck, id_offset=10_000_000)
        inj.csdm(part_ids=[700, 701])      # still the deck's own part ids

    Defaults assume the kg-mm-ms unit system (see
    :mod:`HBMToolbox.InjuryExtractor.criteria`).
    """

    def __init__(self, binout, deck=None,
                 unit_system: UnitSystem = KG_MM_MS,
                 id_offset: int = 0) -> None:
        self.binout = binout
        self.deck = deck
        self.unit_system = unit_system
        self.id_offset = int(id_offset)
        if self.id_offset:
            # Said out loud for the reason the unit system would be: it
            # silently changes which channel every criterion reads.
            logger.info("Model ids are offset by %+d to reach the binout.",
                        self.id_offset)

    # -- single-pass orchestration ------------------------------------------ #

    def run(self, specs) -> Report:
        """Compute several metrics in one extraction pass.

        ``specs`` is a sequence of request objects
        (:class:`~HBMToolbox.InjuryExtractor.specs.HicSpec`, ``BricSpec``,
        ``DamageSpec``, ``CsdmSpec``, ``RibfxSpec``). HIC, BrIC and DAMAGE
        requested for the *same* head node share a single ``nodout`` read;
        CSDM and rib fracture read their (disjoint) ``elout`` branches once
        each. Returns a :class:`Report` bundling the results in spec order, which can also plot them
        straight from the stored curves (no re-reading).
        """
        specs = list(specs)

        # Group head metrics by node so the shared nodout channels are read once.
        head_need: dict[int, list[bool]] = {}
        for spec in specs:
            if isinstance(spec, HicSpec):
                head_need.setdefault(spec.node, [False, False])[0] = True
            elif isinstance(spec, (BricSpec, DamageSpec)):
                head_need.setdefault(spec.node, [False, False])[1] = True
        shared_started = _now()
        head_raw = {
            node: self._head_raw(node, want_accel=na, want_rvel=nr)
            for node, (na, nr) in head_need.items()
        }
        shared_read_seconds = _now() - shared_started

        results = []
        timings = []
        for spec in specs:
            spec_started = _now()
            if isinstance(spec, HicSpec):
                us = self.unit_system
                time_unit = us.time_unit if spec.time_unit is None else spec.time_unit
                g = us.g if spec.g is None else spec.g
                window = us.hic_window if spec.window is None else spec.window
                time, accel_comps, _ = head_raw[spec.node]
                accel = self._resultant_accel(time, accel_comps, spec.cfc, time_unit)
                results.append(self._hic_result(time, accel, window, g, time_unit))
            elif isinstance(spec, BricSpec):
                us = self.unit_system
                time_unit = us.time_unit if spec.time_unit is None else spec.time_unit
                critical = us.bric_critical if spec.critical is None else spec.critical
                time, _, rvel_comps = head_raw[spec.node]
                omegas = self._omegas(time, rvel_comps, spec.cfc, time_unit)
                results.append(self._bric_result(time, omegas, critical))
            elif isinstance(spec, DamageSpec):
                us = self.unit_system
                time_unit = us.time_unit if spec.time_unit is None else spec.time_unit
                time, _, rvel_comps = head_raw[spec.node]
                omegas = self._omegas(time, rvel_comps, spec.cfc, time_unit)
                window, basis = spec.window, None
                if spec.euroncap_window:
                    window, basis = self._euroncap_window(
                        spec.node, spec.neck_section, spec.head_mass,
                        spec.neck_cfc, time_unit)
                result = damage(time, *omegas, time_unit=time_unit,
                                window=window, beta=spec.beta)
                result.window_basis = basis or (
                    "given" if window is not None else None)
                results.append(result)
            elif isinstance(spec, CsdmSpec):
                results.append(self.csdm(
                    part_ids=spec.part_ids, element_ids=spec.element_ids,
                    threshold=spec.threshold, strain_vars=spec.strain_vars,
                    branch=spec.branch))
            elif isinstance(spec, RibfxSpec):
                results.extend(self.rib_fracture_ages(
                    spec.age_list(), spec.rib_sets, rib_parts=spec.rib_parts,
                    mps_filter=spec.mps_filter,
                    endpoints=spec.endpoints, strain_plane=spec.strain_plane,
                    strain_measure=spec.strain_measure,
                    model=spec.model, strain_vars=spec.strain_vars,
                    branch=spec.branch, coeffs=spec.coeffs))
            elif isinstance(spec, MpsSpec):
                results.append(self.mps(
                    part_ids=spec.part_ids, element_ids=spec.element_ids,
                    threshold=spec.threshold, mps_filter=spec.mps_filter,
                    strain_vars=spec.strain_vars, branch=spec.branch))
            elif isinstance(spec, PvpSpec):
                results.append(self.pvp(
                    part_ids=spec.part_ids, element_ids=spec.element_ids,
                    threshold=spec.threshold, mps_filter=spec.mps_filter,
                    variant=spec.variant, strain_vars=spec.strain_vars,
                    stress_vars=spec.stress_vars, cfc=spec.cfc,
                    branch=spec.branch))
            elif isinstance(spec, SecforcSpec):
                results.append(self.secforc(
                    spec.section_id, force_limit=spec.force_limit,
                    moment_limit=spec.moment_limit, force_vars=spec.force_vars,
                    moment_vars=spec.moment_vars, cfc=spec.cfc,
                    time_unit=spec.time_unit))
            elif isinstance(spec, TibiaIndexSpec):
                results.append(self.tibia_index(
                    spec.section_id, spec.force_critical, spec.moment_critical,
                    axial_index=spec.axial_index,
                    bending_indices=spec.bending_indices,
                    force_vars=spec.force_vars, moment_vars=spec.moment_vars,
                    cfc=spec.cfc, time_unit=spec.time_unit))
            elif isinstance(spec, ChestDeflectionSpec):
                results.append(self.chest_deflection(
                    spec.points, labels=spec.labels, limit=spec.limit,
                    cfc=spec.cfc, time_unit=spec.time_unit))
            elif isinstance(spec, NodalHistorySpec):
                results.append(self.nodal_history(
                    spec.node, spec.quantity, spec.components, cfc=spec.cfc,
                    time_unit=spec.time_unit))
            else:
                raise TypeError(f"unknown injury spec {type(spec).__name__}")
            timings.append(_now() - spec_started)
        return Report(results, timings=timings,
                      shared_read_seconds=shared_read_seconds if head_need else 0.0)

    # -- HIC / BrIC --------------------------------------------------------- #

    def hic(self, node_id: int, window: float | None = None,
            g: float | None = None, time_unit: float | None = None,
            cfc: int | None = None) -> HicResult:
        """HIC for the head node ``node_id`` (see :func:`.criteria.hic`).

        ``window``, ``g``, and ``time_unit`` default to ``None``, meaning "use
        the extractor's ``unit_system``". Pass explicit values to override.
        ``cfc`` optionally CFC-filters the acceleration first (``1000`` is the
        usual class for head acceleration). Each *component* is filtered and the
        resultant is formed from them, which is the order SAE J211 specifies and
        not the same number as filtering the resultant -- see
        :meth:`_resultant_accel`.
        """
        us = self.unit_system
        window = us.hic_window if window is None else window
        g = us.g if g is None else g
        time_unit = us.time_unit if time_unit is None else time_unit
        logger.info("Computing HIC for node %s (window=%g)", node_id, window)
        time, accel = self._head_accel(node_id, cfc, time_unit)
        result = self._hic_result(time, accel, window, g, time_unit)
        logger.info("HIC node %s = %.1f over [%g, %g]",
                    node_id, result.value, result.t1, result.t2)
        return result

    def bric(self, node_id: int, critical=None,
             cfc: int | None = None, time_unit: float | None = None) -> BricResult:
        """BrIC for the head node ``node_id`` (see :func:`.criteria.bric`).

        ``critical`` and ``time_unit`` default to ``None``, meaning "use the
        extractor's ``unit_system``". ``cfc`` optionally filters each angular-
        velocity channel first.

        Returns a :class:`.criteria.BricResult` carrying the value, the per-axis
        peaks and the angular-velocity histories (use ``.value`` for the scalar).
        """
        us = self.unit_system
        critical = us.bric_critical if critical is None else critical
        time_unit = us.time_unit if time_unit is None else time_unit
        logger.info("Computing BrIC for node %s", node_id)
        time, omegas = self._head_omega(node_id, cfc, time_unit)
        result = self._bric_result(time, omegas, critical)
        logger.info("BrIC node %s = %.4f", node_id, result.value)
        return result

    def damage(self, node_id: int, *, cfc: int | None = 60,
               window=None, time_unit: float | None = None,
               beta: float = DAMAGE_BETA, euroncap_window: bool = False,
               neck_section: int | None = None,
               head_mass: float | None = None,
               neck_cfc: int | None = 1000) -> DamageResult:
        """DAMAGE for the head node ``node_id`` (see :func:`.criteria.damage`).

        Reads the node's angular velocity, filters it and hands it to the
        criterion, which differentiates it into the angular acceleration the
        model is driven by.

        ``cfc`` defaults to **60**, which is what Euro NCAP TB 035 prescribes
        for this criterion and is *not* the default elsewhere in this class --
        DAMAGE is driven by a derivative, and a derivative of an unfiltered
        velocity is mostly noise. Pass ``cfc=None`` to filter nothing.

        ``window`` is ``(t_start, t_end)`` in model time units; see
        :func:`.criteria.damage_window` for the interval the protocol asks for.
        The default is the whole history, which is not the protocol -- a late
        secondary head contact would otherwise contribute its own peak.

        ``euroncap_window=True`` finds that interval from the run instead
        (``window`` is then ignored): the head node's x acceleration (nodout,
        converted to m/s^2 from the unit system) and the x force of the
        upper-neck cross-section ``neck_section`` (secforc, converted to N)
        are filtered at ``neck_cfc`` and handed to
        :func:`.criteria.damage_window` with ``head_mass`` (kg, required: the
        HBM's own head, 4.2 for THOR). ``neck_cfc`` defaults to 1000, the class
        Euro NCAP TB 021 (v4.1, section 2.2, THOR) gives both the head
        acceleration and the upper-neck forces. The result's ``window`` and
        ``window_basis`` say what was used and why it ended.

        TB 035's x is the **head's local x**. nodout accelerations are global
        unless the node's output is in a local system, and the secforc force is
        in the section's own system, so the user must make sure both are the
        head-fixed axes; otherwise the contact is judged along the wrong axis.

        Returns a :class:`.criteria.DamageResult` carrying the value, the AIS2+
        risk, Euro NCAP's point modifier and the displacement history.
        """
        us = self.unit_system
        time_unit = us.time_unit if time_unit is None else time_unit
        logger.info("Computing DAMAGE for node %s", node_id)
        time, omegas = self._head_omega(node_id, cfc, time_unit)
        basis = "given" if window is not None else None
        if euroncap_window:
            window, basis = self._euroncap_window(
                node_id, neck_section, head_mass, neck_cfc, time_unit)
        result = damage(time, *omegas, time_unit=time_unit, window=window,
                        beta=beta)
        result.window_basis = basis
        logger.info("DAMAGE node %s = %.4f (AIS2+ risk %.1f%%, modifier %d)",
                    node_id, result.value, 100.0 * result.risk_ais2,
                    result.modifier)
        return result

    def _euroncap_window(self, node_id, neck_section, head_mass, cfc,
                         time_unit):
        """Euro NCAP's DAMAGE window and how it ended, from the run.

        Returns ``((t_start, t_end), basis)``, ``basis`` being
        ``"euroncap contact"`` when a secondary head contact ended it,
        ``"euroncap 200 ms"`` when the time limit did and
        ``"euroncap run end"`` when the run was shorter than that, and
        ``"euroncap neck force end"`` when the neck force (``secforc``) ended
        before either: the window is cut where a contact can no longer be told,
        and it is incomplete.
        """
        if neck_section is None:
            raise ValueError("the Euro NCAP window needs neck_section, the "
                             "cross-section id of the upper neck")
        if head_mass is None or not head_mass > 0:
            raise ValueError("the Euro NCAP window needs head_mass (kg), the "
                             "head's mass: it is no constant for an HBM")
        us = self.unit_system
        time, accel, _ = self._head_raw(node_id, want_accel=True,
                                        want_rvel=False)
        run_end = float(time[-1])
        ax = accel[0]
        if cfc:
            ax = cfc_filter(time, ax, cfc, time_unit)
        # Model acceleration -> m/s^2 through g (one g is 9.81 m/s^2).
        ax = ax * (9.81 / us.g)
        path = ("secforc",)
        col = self._column_for_id(path, neck_section)
        (fx,) = self._channels(path, (SECFORC_FORCE[0],), columns=[col])
        fx = np.asarray(fx[:, 0], dtype=float)
        stime = np.asarray(self.binout.read(*path, "time"))
        if cfc:
            fx = cfc_filter(stime, fx, cfc, time_unit)
        fx = fx * us.force_unit
        if stime.shape != time.shape or not np.allclose(stime, time):
            # Only where both were written: np.interp holds a channel's last value
            # past its end, and a contact could then not be seen there.
            lo = max(float(time[0]), float(stime[0]))
            hi = min(float(time[-1]), float(stime[-1]))
            pad = 1e-9 * max(abs(lo), abs(hi), 1.0)
            keep = (time >= lo - pad) & (time <= hi + pad)
            if np.count_nonzero(keep) < 2:
                raise ValueError(
                    f"the Euro NCAP window needs the head acceleration and the "
                    f"neck force over the same time: nodout covers "
                    f"[{time[0]:g}, {time[-1]:g}], secforc [{stime[0]:g}, "
                    f"{stime[-1]:g}]")
            if lo > float(time[0]) + pad:
                # T0 is where the window opens: with the neck force starting
                # later, that is not the start of the run any more
                logger.warning(
                    "DAMAGE: the neck force (secforc) starts at %g, after the head "
                    "acceleration (%g): the Euro NCAP window opens there, not at "
                    "the start of the run", lo, float(time[0]))
            time, ax = time[keep], ax[keep]
            fx = np.interp(time, stime, fx)
        start, end = damage_window(time, ax, fx, head_mass=head_mass,
                                   time_unit=time_unit)
        limit = start + DAMAGE_WINDOW_MS * 1e-3 / time_unit
        tiny = 1e-9 * max(abs(limit), 1.0)
        if end >= min(limit, float(time[-1])) - tiny:
            if end >= limit - tiny:
                return (start, end), "euroncap 200 ms"
            if float(stime[-1]) < run_end - tiny:
                # the neck force ends before the run (and before 200 ms): past it
                # a contact cannot be told, so the window is cut there -- short
                logger.warning(
                    "DAMAGE: the neck force (secforc) ends at %g, before the run "
                    "(%g) and the 200 ms limit: the window ends there, incomplete",
                    float(stime[-1]), run_end)
                return (start, end), "euroncap neck force end"
            return (start, end), "euroncap run end"
        return (start, end), "euroncap contact"

    @staticmethod
    def _hic_result(time, accel, window, g, time_unit) -> HicResult:
        """Build a :class:`HicResult`, attaching the curve for plotting."""
        result = hic(time, accel, window=window, g=g, time_unit=time_unit)
        result.time, result.accel, result.g = time, accel, g
        return result

    @staticmethod
    def _bric_result(time, omegas, critical) -> BricResult:
        """Build a :class:`BricResult` from the angular-velocity histories."""
        value = bric(*omegas, critical=critical)
        peak = tuple(float(np.max(np.abs(w))) for w in omegas)
        return BricResult(value=value, peak=peak, critical=tuple(critical),
                          time=time, omega=tuple(omegas))

    def plot_hic(self, node_id: int, *, window: float | None = None,
                 g: float | None = None, time_unit: float | None = None,
                 cfc: int | None = None, ax=None):
        """Plot the HIC acceleration curve with the maximising window.

        See :func:`.plots.plot_hic`; returns the matplotlib Axes.
        ``window``, ``g``, and ``time_unit`` default to the extractor's ``unit_system``.
        """
        us = self.unit_system
        window = us.hic_window if window is None else window
        g = us.g if g is None else g
        time_unit = us.time_unit if time_unit is None else time_unit
        time, accel = self._head_accel(node_id, cfc, time_unit)
        result = hic(time, accel, window=window, g=g, time_unit=time_unit)
        return plot_hic(time, accel, result, g=g, ax=ax)

    def plot_bric(self, node_id: int, *, critical=None,
                  cfc: int | None = None, time_unit: float | None = None, ax=None):
        """Plot the BrIC angular-velocity curves (see :func:`.plots.plot_bric`).

        ``critical`` and ``time_unit`` default to the extractor's ``unit_system``.
        """
        us = self.unit_system
        critical = us.bric_critical if critical is None else critical
        time_unit = us.time_unit if time_unit is None else time_unit
        time, omegas = self._head_omega(node_id, cfc, time_unit)
        return plot_bric(time, *omegas, critical=critical, ax=ax)

    def plot_damage(self, node_id: int, *, cfc: int | None = 60, window=None,
                    time_unit: float | None = None, ax=None):
        """Plot the DAMAGE response of head node ``node_id`` against Euro NCAP's
        modifier thresholds (see :func:`.plots.plot_damage`; the arguments are
        :meth:`damage`'s). Returns the matplotlib Axes."""
        result = self.damage(node_id, cfc=cfc, window=window, time_unit=time_unit)
        return plot_damage(result, ax=ax)

    # -- CSDM --------------------------------------------------------------- #

    def csdm(self, *, part_ids=None, element_ids=None, threshold: float = 0.15,
             strain_vars=None, branch=("elout", "solid")) -> CsdmResult:
        """CSDM over the brain elements (see :func:`.criteria.csdm`).

        Brain elements are taken from a *set of parts* (``part_ids``) -- each
        expanded via the deck geometry -- or from an explicit ``element_ids``
        list. Strain time histories come from the ``branch`` of the binout and
        per-element volumes from the deck.

        Parameters
        ----------
        part_ids : sequence of int, optional
            Part ids whose solid elements make up the brain.
        element_ids : sequence of int, optional
            Explicit element ids (alternative to ``part_ids``).
        threshold : float
            Maximum-principal-strain threshold; 0.15 (CSDM-15) by default.
        strain_vars : sequence of str, optional
            Override the six strain-component channel names (:data:`ELOUT_STRAIN`
            by default).
        branch : str or sequence of str
            Binout path to the element results. ``elout`` is split by element
            class, so solids are at ``("elout", "solid")`` (the default); pass
            e.g. ``("elout", "tshell")`` for thick-shell brains.

        Returns
        -------
        .criteria.CsdmResult
            The final fraction, the total brain volume and the cumulative
            damaged-volume / fraction histories (use ``.value`` for the scalar).

        Notes
        -----
        One-shot over :meth:`prepare_csdm`; to sweep the threshold interactively,
        call ``prepare_csdm(...)`` once and ``.evaluate(threshold)`` per change
        (no binout re-read, no principal-strain recompute).
        """
        return self.prepare_csdm(
            part_ids=part_ids, element_ids=element_ids,
            strain_vars=strain_vars, branch=branch).evaluate(threshold)

    def prepare_csdm(self, *, part_ids=None, element_ids=None, strain_vars=None,
                     branch=("elout", "solid")) -> CsdmCache:
        """Read the brain strains and reduce to a per-element running peak ONCE.

        Does the expensive work -- read the strain channels, compute max
        principal strain, accumulate the running peak-over-time -- a single time
        and returns a :class:`CsdmCache`. Re-running CSDM at another threshold is
        then a cheap array comparison (:meth:`CsdmCache.evaluate`), with no
        binout re-read. The element selection / strain channels are fixed at
        prepare time; change those by preparing again. Arguments mirror
        :meth:`csdm` (minus ``threshold``).
        """
        eids, volumes = self._brain_elements_and_volumes(part_ids, element_ids)
        path = self._as_path(branch)
        names = tuple(strain_vars) if strain_vars else ELOUT_STRAIN
        logger.debug("Reading strain channels %s from '%s'", names, "/".join(path))
        cols = self._columns_for_ids(path, eids)
        comps = self._strain_components(path, cols, names)
        strain1 = max_principal_from_components(*comps)        # (n_states, n_elem)
        # An eroded element (non-finite strain) counts only up to its erosion;
        # from then on it is -inf, so it never crosses the threshold and a NaN
        # cannot poison the running max of the later states.
        strain1 = _up_to_erosion(strain1, inplace=True)
        running_peak = np.maximum.accumulate(strain1, axis=0)
        time = np.asarray(self.binout.read(*path, "time"))
        logger.info("CSDM: prepared %d states, %d elements from '%s'",
                    time.size, len(eids), "/".join(path))
        return CsdmCache(time, running_peak, volumes, eids)

    def brain_volume(self, *, part_ids=None, element_ids=None) -> float:
        """Total volume of the brain elements (from the deck geometry).

        Uses the same element selection as :meth:`csdm` (``part_ids`` or
        ``element_ids``); needs the deck, not the binout.
        """
        if self.deck is None:
            raise ValueError("brain_volume requires a deck")
        eids, volumes = self._brain_elements_and_volumes(part_ids, element_ids)
        total = float(volumes.sum())
        logger.info("Brain volume = %g (%d elements)", total, len(eids))
        return total

    def plot_csdm(self, *, part_ids=None, element_ids=None, threshold: float = 0.15,
                  strain_vars=None, branch=("elout", "solid"), ax=None):
        """Plot cumulative damaged volume and CSDM over time.

        See :func:`.plots.plot_csdm`; arguments mirror :meth:`csdm`. Returns the
        matplotlib Axes.
        """
        result = self.prepare_csdm(
            part_ids=part_ids, element_ids=element_ids,
            strain_vars=strain_vars, branch=branch).evaluate(threshold)
        return plot_csdm(result.time, result.damaged_volume, result.fraction,
                         threshold=threshold, total_volume=result.total_volume,
                         ax=ax)

    # -- MPS criterion ------------------------------------------------------ #

    def mps(self, *, part_ids=None, element_ids=None, threshold=None,
            mps_filter: str = "none", strain_vars=None,
            branch=("elout", "solid")) -> MpsResult:
        """MPS criterion: peak first principal strain over the selected elements.

        Evaluates the maximum first principal strain across all selected elements
        and time states, optionally filtered with ``mps_filter`` to reduce
        sensitivity to single-element outliers.

        Parameters
        ----------
        part_ids : sequence of int, optional
            Part ids whose solid elements are included (needs the deck).
        element_ids : sequence of int, optional
            Explicit element ids (alternative to ``part_ids``).
        threshold : float, optional
            Comparison threshold. When given, ``result.threshold`` is set and
            the plot marks a pass/fail line. There is no default and no
            universal value: published thresholds run from 0.13 to 0.27
            depending on the head model, the region and the injury endpoint --
            see the *Reference values* table in :doc:`/guide/injury`, and pick
            one that was fitted on the model you are running.
        mps_filter : str
            Element-peak reduction: ``"none"`` (the maximum), ``"MPS95"`` or
            ``"MPS98"`` (95th / 98th percentile). Case-insensitive. It has to
            match the post-processing the threshold was fitted with -- the risk
            functions shift with the percentile (Fahlstedt et al., 2022).
        strain_vars : sequence of str, optional
            Override the six strain-component channel names (:data:`ELOUT_STRAIN`
            by default).
        branch : str or sequence of str
            Binout path to the element results (default ``("elout", "solid")``).

        Returns
        -------
        MpsResult
            The criterion value, filter, threshold, and per-element / history
            arrays for plotting (use ``.value`` for the scalar).

        Notes
        -----
        One-shot over :meth:`prepare_mps`; to sweep the threshold or filter
        interactively, call ``prepare_mps(...)`` once and ``.evaluate(...)`` per
        change (no binout re-read, no principal-strain recompute).
        """
        return self.prepare_mps(
            part_ids=part_ids, element_ids=element_ids,
            strain_vars=strain_vars, branch=branch
        ).evaluate(threshold, mps_filter)

    def prepare_mps(self, *, part_ids=None, element_ids=None, strain_vars=None,
                    branch=("elout", "solid")) -> MpsCache:
        """Read the element strains and reduce to per-element peak ONCE.

        Does the expensive work -- read the strain channels, compute max
        principal strain, take the running max over time -- a single time and
        returns a :class:`MpsCache`. Re-evaluating at a different threshold /
        filter is then cheap (:meth:`MpsCache.evaluate`), with no binout re-read
        and no principal-strain recompute. Arguments mirror :meth:`mps` (minus
        ``threshold`` and ``mps_filter``).
        """
        eids = self._selected_elements(part_ids, element_ids, "MPS")
        path = self._as_path(branch)
        names = tuple(strain_vars) if strain_vars else ELOUT_STRAIN
        logger.debug("Reading strain channels %s from '%s'", names, "/".join(path))
        cols = self._columns_for_ids(path, eids)
        comps = self._strain_components(path, cols, names)
        strain1 = max_principal_from_components(*comps)        # (n_states, n_elem)
        # an eroded element counts only up to its erosion (-inf afterwards)
        strain1 = _up_to_erosion(strain1, inplace=True)
        peak_per_element = np.max(strain1, axis=0)             # (n_elem,)
        history = np.maximum.accumulate(np.max(strain1, axis=1))  # (n_states,)
        time = np.asarray(self.binout.read(*path, "time"))
        logger.info("MPS: prepared %d states, %d elements from '%s'",
                    time.size, len(eids), "/".join(path))
        return MpsCache(time, peak_per_element, history, eids)

    def _selected_elements(self, part_ids, element_ids, label: str) -> list[int]:
        """The element ids of a ``part_ids`` / ``element_ids`` selection (exactly one)."""
        if (part_ids is None) == (element_ids is None):
            raise ValueError("pass exactly one of part_ids or element_ids")
        if element_ids is not None:
            eids = _unique_ids([int(e) for e in element_ids], label)
            logger.info("%s: %d explicit elements", label, len(eids))
            return eids
        if self.deck is None:
            raise ValueError(f"{label.lower()} requires a deck when using part_ids")
        geometry = self.deck.geometry
        eids = []
        for pid in part_ids:
            eids.extend(geometry.element_ids_of_part(pid).tolist())
        if not eids:
            raise ValueError(f"no elements selected for {label}")
        eids = _unique_ids(eids, label)
        logger.info("%s: %d elements from parts %s", label, len(eids), list(part_ids))
        return eids

    # -- PVP (peak virtual power) ------------------------------------------- #

    def pvp(self, *, part_ids=None, element_ids=None, threshold=None,
            mps_filter: str = "none", variant: str = "tensor",
            strain_vars=None, stress_vars=None, cfc: int | None = None,
            branch=("elout", "solid")) -> PvpResult:
        """PVP criterion: peak virtual power over the selected elements.

        The virtual power density is the rate of mechanical work per unit volume in
        the tissue; PVP is its peak over all selected elements and time states,
        optionally reduced with ``mps_filter`` to damp single-element outliers.

        Parameters
        ----------
        part_ids : sequence of int, optional
            Part ids whose solid elements are included (needs the deck).
        element_ids : sequence of int, optional
            Explicit element ids (alternative to ``part_ids``).
        threshold : float, optional
            Comparison threshold **in model units** (see ``PvpResult.value_si`` to
            compare a literature value in W/m³ instead).
        mps_filter : str
            Element-peak reduction: ``"none"`` (the maximum), ``"MPS95"`` or
            ``"MPS98"`` (95th / 98th percentile). Case-insensitive.
        variant : {'tensor', 'principal'}
            The PVP formulation: the full ``σ:ε̇`` contraction, or the
            principal-strain form ``σ₁·ε̇₁`` (see :func:`~.criteria.virtual_power`).
            Chosen *before* the read, because it decides what the stresses and
            strains are reduced to -- unlike ``threshold`` / ``mps_filter``, it
            cannot be varied on a prepared cache.
        strain_vars, stress_vars : sequence of str, optional
            Override the six strain / stress channel names (:data:`ELOUT_STRAIN`
            and :data:`ELOUT_STRESS` by default).
        cfc : int, optional
            CFC-filter the strains before differentiating them (e.g. ``180``).
            ``elout`` has no strain-rate channel, so the rate is differentiated
            from the strain history -- which amplifies whatever noise is on it.
        branch : str or sequence of str
            Binout path to the element results (default ``("elout", "solid")``).

        Returns
        -------
        PvpResult
            The criterion value (``.value`` in model units, ``.value_si`` in W/m³),
            variant, filter, threshold and the per-element / history arrays.

        Notes
        -----
        One-shot over :meth:`prepare_pvp`; to sweep the threshold or filter, call
        ``prepare_pvp(...)`` once and ``.evaluate(...)`` per change (no re-read).
        The value is only as good as the binout output interval: a coarse ``dt``
        under-resolves the strain rate and depresses PVP.
        """
        return self.prepare_pvp(
            part_ids=part_ids, element_ids=element_ids, variant=variant,
            strain_vars=strain_vars, stress_vars=stress_vars, cfc=cfc,
            branch=branch,
        ).evaluate(threshold, mps_filter)

    def prepare_pvp(self, *, part_ids=None, element_ids=None,
                    variant: str = "tensor", strain_vars=None, stress_vars=None,
                    cfc: int | None = None,
                    branch=("elout", "solid")) -> PvpCache:
        """Read the element stresses and strains and reduce to per-element peak ONCE.

        Does the expensive work -- read both tensors, differentiate the strains,
        contract them into the virtual power density and take the peak over time --
        a single time, and returns a :class:`PvpCache`. Re-evaluating at another
        threshold / filter is then cheap (:meth:`PvpCache.evaluate`).

        The ``variant`` is fixed here, not at evaluate time: it decides *how* the
        two tensors are reduced to the scalar power density, so changing it means
        reading them again. Arguments otherwise mirror :meth:`pvp` (minus
        ``threshold`` and ``mps_filter``).
        """
        eids = self._selected_elements(part_ids, element_ids, "PVP")
        path = self._as_path(branch)
        e_names = tuple(strain_vars) if strain_vars else ELOUT_STRAIN
        s_names = tuple(stress_vars) if stress_vars else ELOUT_STRESS
        logger.debug("Reading stress %s and strain %s from '%s'",
                     s_names, e_names, "/".join(path))
        cols = self._columns_for_ids(path, eids)
        time = np.asarray(self.binout.read(*path, "time"))

        # Read one component at a time rather than twelve up front. The tensor
        # contraction is a sum over components and needs one (stress, strain)
        # pair at once; a brain-sized selection is a couple of hundred
        # megabytes per component, so listing all twelve *is* this criterion's
        # memory cost -- and it is the one criterion that reads two tensors.
        # The principal variant does need all six of each, and asks for them.
        time_unit = self.unit_system.time_unit
        if cfc:
            logger.info("PVP: strains CFC%d filtered before differentiation", cfc)

        short: set[int] = set()

        def one(name, filtered=False):
            column = self._channel(path, name, columns=cols)
            if not (filtered and cfc):
                return column
            # per element up to its erosion: filtering across it carries the
            # deleted states' NaN back over the whole history
            out, n_short = cfc_filter_up_to_erosion(time, column, cfc, time_unit)
            if n_short:
                short.add(n_short)
            return out

        strain = _Components(e_names, lambda n: one(n, filtered=True))
        stress = _Components(s_names, one)

        power = virtual_power(time, stress, strain, variant=variant)
        del stress, strain
        if short:
            logger.warning(
                "PVP: %d element(s) eroded within 9 states of the start: too short "
                "to CFC%d-filter, so not evaluable (left out)", max(short), cfc)
        # deleted / eroded elements write non-finite values; from the first one
        # on the element is -inf, so its power counts only up to its erosion
        # (mps_reduce then ignores an always-unmeasured element entirely)
        # (in place: a copy would be one more of the largest array here)
        power = _up_to_erosion(power, inplace=True)
        peak_per_element = power.max(axis=0)                    # (n_elem,)
        history = np.maximum.accumulate(power.max(axis=1))      # (n_states,)
        logger.info("PVP: prepared %d states, %d elements from '%s' (%s variant)",
                    time.size, len(eids), "/".join(path), variant)
        return PvpCache(time, peak_per_element, history, eids, variant,
                        self.unit_system.power_unit)

    def plot_pvp(self, *, part_ids=None, element_ids=None, threshold=None,
                 mps_filter: str = "none", variant: str = "tensor",
                 strain_vars=None, stress_vars=None, cfc: int | None = None,
                 branch=("elout", "solid"), ax=None):
        """Plot the running peak virtual power over time (mirrors :meth:`pvp`)."""
        result = self.pvp(
            part_ids=part_ids, element_ids=element_ids, threshold=threshold,
            mps_filter=mps_filter, variant=variant, strain_vars=strain_vars,
            stress_vars=stress_vars, cfc=cfc, branch=branch)
        return plot_pvp(result.time, result.history, result.value,
                        threshold=result.threshold, mps_filter=result.mps_filter,
                        variant=result.variant, ax=ax)

    # -- cross-section forces / moments ------------------------------------- #

    def secforc(self, section_id: int, *, force_limit=None, moment_limit=None,
                force_vars=None, moment_vars=None, cfc: int | None = None,
                time_unit: float | None = None) -> SecforcResult:
        """Cross-section force and moment criterion from ``secforc`` in the binout.

        Reads the three force and three moment components for ``section_id`` from
        the ``secforc`` database, computes the peak resultant magnitudes over all
        time states and compares them against optional limits.

        Parameters
        ----------
        section_id : int
            Cross-section id (``*DATABASE_CROSS_SECTION`` in the input deck).
        force_limit : float, optional
            Limit on the peak resultant force magnitude. The criterion *passes*
            when ``peak_resultant_force <= force_limit``.
        moment_limit : float, optional
            Limit on the peak resultant moment magnitude.
        force_vars : sequence of str, optional
            Override the three force-component channel names
            (:data:`SECFORC_FORCE` by default).
        moment_vars : sequence of str, optional
            Override the three moment-component channel names
            (:data:`SECFORC_MOMENT` by default).
        cfc : int, optional
            Channel Frequency Class to filter the force and moment components at
            before the peaks are taken. ``None`` (the default) takes the peak of
            the raw channels.

            A cross-section force is a sum of element forces, so it carries the
            ringing of the mesh it was summed over, and a peak over states is the
            one reduction that keeps all of it: whatever the highest-frequency
            content reaches, the criterion reports. The regulated criteria built
            on these channels therefore all name a class -- CFC 600 for tibia
            loads (the Tibia Index; SAE J211 / FMVSS 208), CFC 1000 for a
            general force -- and a number quoted against a limit without one is
            not the number the limit was drawn for. It is left off by default so
            that an existing call keeps returning what it returned before; pass
            the class the criterion you are evaluating asks for.
        time_unit : float, optional
            Duration of one time unit in seconds, for ``cfc``; defaults to the
            extractor's ``unit_system``.

        Returns
        -------
        SecforcResult
            Peak resultants, per-component peaks, limits, the CFC class used (if
            any), and the full force / moment time histories for plotting.

        Notes
        -----
        One-shot over :meth:`prepare_secforc`; to sweep limits interactively,
        call ``prepare_secforc(...)`` once and ``.evaluate(...)`` per change
        (no binout re-read). ``cfc`` belongs to the read, not to the evaluation:
        it changes the histories the peaks come from, so it is set once at
        prepare time and every ``evaluate`` off that cache shares it.
        """
        return self.prepare_secforc(
            section_id, force_vars=force_vars, moment_vars=moment_vars,
            cfc=cfc, time_unit=time_unit,
        ).evaluate(force_limit=force_limit, moment_limit=moment_limit)

    def prepare_secforc(self, section_id: int, *, force_vars=None,
                        moment_vars=None, cfc: int | None = None,
                        time_unit: float | None = None) -> SecforcCache:
        """Read cross-section forces and moments ONCE; evaluate limits cheaply.

        Does the binout read for ``section_id`` a single time, returning a
        :class:`SecforcCache` whose :meth:`~SecforcCache.evaluate` re-applies
        any force/moment limits without re-reading. Arguments mirror
        :meth:`secforc` (minus ``force_limit`` / ``moment_limit``).

        ``cfc`` filters every force and moment component at that channel class
        before anything is reduced, so the cache holds the filtered histories and
        the peaks taken from them; ``None`` (the default) filters nothing and
        leaves the raw channels, which is the behaviour this had before the
        parameter existed. See :meth:`secforc` for which class to ask for and
        why a cross-section usually wants one.
        """
        path = ("secforc",)
        col = self._column_for_id(path, section_id)
        fnames = tuple(force_vars) if force_vars else SECFORC_FORCE
        mnames = tuple(moment_vars) if moment_vars else SECFORC_MOMENT
        logger.debug("Reading force channels %s and moment channels %s from 'secforc'",
                     fnames, mnames)
        time = np.asarray(self.binout.read(*path, "time"))
        both = self._channels(path, (*fnames, *mnames), columns=[col])
        force = np.stack([c[:, 0] for c in both[:len(fnames)]], axis=1)
        moment = np.stack([c[:, 0] for c in both[len(fnames):]], axis=1)
        if cfc:
            # Per component, along the state axis -- the resultants and the
            # bending magnitude are formed from the filtered components, for the
            # reason spelled out in _resultant_accel.
            time_unit = (self.unit_system.time_unit if time_unit is None
                         else time_unit)
            force = cfc_filter(time, force, cfc, time_unit, axis=0)
            moment = cfc_filter(time, moment, cfc, time_unit, axis=0)
            logger.debug("SecForc: filtered section %d at CFC %d", section_id, cfc)
        logger.info("SecForc: prepared section %d, %d states (cfc=%s)",
                    section_id, time.size, cfc)
        return SecforcCache(time, force, moment, section_id, cfc=cfc)

    def tibia_index(self, section_id: int, force_critical: float,
                    moment_critical: float, *, axial_index: int = 2,
                    bending_indices=(0, 1), force_vars=None,
                    moment_vars=None, cfc: int | None = None,
                    time_unit: float | None = None) -> TibiaIndexResult:
        """Tibia Index from a cross-section (see :class:`.criteria.TibiaIndexResult`).

        Evaluates ``TI(t) = |F_axial(t)| / Fc + M_bending(t) / Mc`` at each
        state and returns the peak over time. The cross-section forces and
        moments are read from the ``secforc`` database.

        Parameters
        ----------
        section_id : int
            Cross-section id from ``*DATABASE_CROSS_SECTION``.
        force_critical : float
            Critical axial force ``Fc`` (model force units: kN in kg-mm-ms, N in t-mm-s).
        moment_critical : float
            Critical bending moment ``Mc`` (model moment units: kN·mm = N·m in kg-mm-ms,
            N·mm in t-mm-s).
        axial_index : int
            Index of the axial force component in ``[Fx, Fy, Fz]`` (default 2 = z).
        bending_indices : sequence of int
            Two indices of the bending moment components in ``[Mx, My, Mz]``
            (default ``(0, 1)`` = x and y, excluding torsion).
        force_vars, moment_vars : sequence of str, optional
            Override the force / moment channel names (:data:`SECFORC_FORCE` /
            :data:`SECFORC_MOMENT` by default).
        cfc : int, optional
            Channel Frequency Class for the cross-section loads. **The Tibia
            Index is defined on CFC 600 channels** (SAE J211 / FMVSS 208), so
            ``cfc=600`` is what reproduces the criterion. The default ``None``
            evaluates the raw channels and reads high by however much the
            section rings; nothing in this package filters unless asked, so what
            marks that reading as the undefined one is a
            :class:`~.criteria.TibiaFilterWarning` rather than a changed default.
        time_unit : float, optional
            Duration of one time unit in seconds, for ``cfc``; defaults to the
            extractor's ``unit_system``.

        Returns
        -------
        TibiaIndexResult
            Peak TI, critical values, per-quantity peaks, the CFC class used (if
            any), and TI history for plotting.

        Warns
        -----
        TibiaFilterWarning
            If ``cfc`` is None -- see
            :meth:`SecforcCache.evaluate_tibia_index`.

        Notes
        -----
        One-shot over :meth:`prepare_secforc`; to change ``Fc`` / ``Mc``
        interactively call
        ``prepare_secforc(section_id, cfc=600).evaluate_tibia_index(...)``
        (no binout re-read). ``cfc`` belongs to the read rather than the
        evaluation -- it changes the histories TI is formed from.
        """
        return self.prepare_secforc(
            section_id, force_vars=force_vars, moment_vars=moment_vars,
            cfc=cfc, time_unit=time_unit,
        ).evaluate_tibia_index(force_critical, moment_critical,
                               axial_index=axial_index,
                               bending_indices=bending_indices)

    # -- chest deflection --------------------------------------------------- #

    def chest_deflection(self, points, *, labels=None,
                         limit: float | None = None,
                         cfc: int | None = CHEST_DEFLECTION_CFC,
                         time_unit: float | None = None) -> ChestDeflectionResult:
        """Chest deflection from chest-to-spine node pairs in ``nodout``.

        Parameters
        ----------
        points : sequence of (int, int)
            One ``(chest_node, spine_node)`` pair per measuring point: the
            chest node on the sternum or a rib, the spine node on the vertebra
            at the same level. One pair measures as a Hybrid III does, four
            as THOR's IR-TRACCs do (:data:`.criteria.CHEST_POINTS_4`).
        labels : sequence of str, optional
            Name of each point. Defaults to ``("sternum",)`` for one pair and
            THOR's four names for four, else ``"point 1"`` ...
        limit : float, optional
            Limit on the peak deflection, in model length units.
        cfc : int, optional
            Channel Frequency Class the deflection is filtered at. Defaults to
            **180**, the class chest deflection is defined on (SAE J211);
            ``None`` takes the peak of the raw signal. The *deflection* is
            filtered, not the coordinates: it is what a dummy's transducer
            measures and what the class is specified for.
        time_unit : float, optional
            Duration of one time unit in seconds, for ``cfc``; defaults to the
            extractor's ``unit_system``.

        Returns
        -------
        .criteria.ChestDeflectionResult
            The peak over all points, each point's peak, its initial chest
            depth and its history.

        Notes
        -----
        Positions come from the ``*_coordinate`` channels. A run that wrote
        only ``*_displacement`` is read as the deck's ``*NODE`` position plus
        the displacement, which needs the deck -- and needs the deck's
        geometry to be the run's: an HBM included with a *rotating*
        ``*INCLUDE_TRANSFORM`` has its displacements in a frame its ``*NODE``
        cards are not in. Write the coordinates.
        """
        pairs = [(int(c), int(s)) for c, s in points]
        if not pairs:
            raise ValueError("chest deflection needs at least one node pair")
        names = self._chest_labels(len(pairs), labels)
        nodes = sorted({n for pair in pairs for n in pair})
        time, xyz = self._node_positions(nodes)
        index = {node: i for i, node in enumerate(nodes)}
        chest = xyz[:, [index[c] for c, _ in pairs], :]
        spine = xyz[:, [index[s] for _, s in pairs], :]
        deflection, initial = chest_deflection(chest, spine)
        if cfc:
            time_unit = self.unit_system.time_unit if time_unit is None else time_unit
            deflection = cfc_filter(time, deflection, cfc, time_unit, axis=0)
        peak_rows = np.argmax(deflection, axis=0)
        peak = deflection[peak_rows, np.arange(len(pairs))]
        result = ChestDeflectionResult(
            value=float(peak.max()), labels=names,
            chest_nodes=tuple(c for c, _ in pairs),
            spine_nodes=tuple(s for _, s in pairs),
            peak=peak, peak_time=np.asarray(time)[peak_rows],
            initial_length=initial, limit=limit, time=np.asarray(time),
            deflection=deflection, cfc=cfc or None)
        logger.info("Chest deflection: %.4g at %s over %d point(s) (cfc=%s)",
                    result.value, result.worst_label, len(pairs), cfc)
        return result

    @staticmethod
    def _chest_labels(count: int, labels) -> tuple[str, ...]:
        """The names of *count* measuring points, given or by layout."""
        if labels is not None:
            labels = tuple(str(label) for label in labels)
            if len(labels) != count:
                raise ValueError(f"{len(labels)} label(s) for {count} point(s)")
            return labels
        if count == len(CHEST_POINTS_1):
            return CHEST_POINTS_1
        if count == len(CHEST_POINTS_4):
            return CHEST_POINTS_4
        return tuple(f"point {i + 1}" for i in range(count))

    def _node_positions(self, node_ids) -> tuple[np.ndarray, np.ndarray]:
        """``(time, positions)`` of nodes from ``nodout``, positions
        ``(n_states, n_nodes, 3)`` in the order of *node_ids* (model ids).

        The ``*_coordinate`` channels where the run wrote them, else the
        deck's ``*NODE`` positions plus ``*_displacement`` -- see
        :meth:`chest_deflection` for when that fallback is not the same thing.
        """
        cols = [self._column_for_id("nodout", node) for node in node_ids]
        time = np.asarray(self.binout.read("nodout", "time"))
        try:
            xyz = self._channels("nodout", NODOUT_COORD, columns=cols)
        except KeyError:
            if self.deck is None:
                raise KeyError(
                    "nodout carries no *_coordinate channels; reading the "
                    "positions from *_displacement needs the keyword deck for "
                    "the *NODE positions they are added to") from None
            base = self.deck.geometry.coordinates_of(list(node_ids))
            disp = self._channels("nodout", NODOUT_DISP, columns=cols)
            xyz = [base[:, axis][None, :] + d for axis, d in enumerate(disp)]
            logger.debug("nodout: positions from the deck plus displacement")
        return time, np.stack([np.asarray(c, dtype=float) for c in xyz], axis=-1)

    def plot_chest_deflection(self, points, *, labels=None, limit=None,
                              cfc: int | None = CHEST_DEFLECTION_CFC,
                              time_unit: float | None = None, ax=None):
        """Plot each point's deflection over time (see
        :func:`.plots.plot_chest_deflection`; the arguments are
        :meth:`chest_deflection`'s). Returns the matplotlib Axes."""
        result = self.chest_deflection(points, labels=labels, limit=limit,
                                       cfc=cfc, time_unit=time_unit)
        return plot_chest_deflection(result, ax=ax)

    # -- a node's history --------------------------------------------------- #

    def nodal_history(self, node_id: int, quantity: str = "acceleration",
                      components=NODAL_COMPONENTS, *, cfc: int | None = None,
                      time_unit: float | None = None) -> NodalHistoryResult:
        """A node's displacement, velocity or acceleration from ``nodout``.

        Parameters
        ----------
        node_id : int
            The node (model id); it has to be written to ``nodout``
            (``*DATABASE_HISTORY_NODE``).
        quantity : str
            ``"displacement"``, ``"velocity"`` or ``"acceleration"``
            (:data:`.criteria.NODAL_QUANTITIES`).
        components : sequence of str
            Any of ``"x"``, ``"y"``, ``"z"`` and ``"resultant"``, in the order
            the result holds them. Default all four.
        cfc : int, optional
            Channel Frequency Class the three components are filtered at
            (SAE J211) before the resultant is formed from them; ``None``
            reads them raw.
        time_unit : float, optional
            Duration of one time unit in seconds, for ``cfc``; defaults to the
            extractor's ``unit_system``.

        Returns
        -------
        .criteria.NodalHistoryResult
            Each component's history and its signed peak.

        Notes
        -----
        All three axis channels are read whichever components are asked for:
        the resultant needs them, and one read of a node's three columns is
        what a later choice of other components is then answered from
        (:meth:`.criteria.NodalHistoryResult.select`).
        """
        quantity = str(quantity)
        if quantity not in NODOUT_CHANNELS:
            raise ValueError(f"unknown quantity {quantity!r}; expected one of "
                             f"{NODAL_QUANTITIES}")
        names = tuple(str(c) for c in components)
        unknown = [c for c in names if c not in NODAL_COMPONENTS]
        if unknown or not names:
            raise ValueError(f"unknown component(s) {unknown or '()'}; expected "
                             f"any of {NODAL_COMPONENTS}")
        time = np.asarray(self.binout.read("nodout", "time"), dtype=float)
        col = self._column_for_id("nodout", node_id)
        axes = [np.asarray(c[:, 0], dtype=float)
                for c in self._channels("nodout", NODOUT_CHANNELS[quantity],
                                        columns=[col])]
        if cfc:
            time_unit = self.unit_system.time_unit if time_unit is None else time_unit
            axes = [cfc_filter(time, a, cfc, time_unit) for a in axes]
        every = dict(zip(("x", "y", "z"), axes, strict=True))
        every["resultant"] = resultant(*axes)
        history = np.stack([every[c] for c in names], axis=1)
        peak, peak_time = signed_peaks(time, history)
        result = NodalHistoryResult(node=int(node_id), quantity=quantity,
                                    components=names, peak=peak,
                                    peak_time=peak_time, time=time,
                                    history=history, cfc=cfc or None)
        logger.info("Node %d %s: peak %.4g (%s, cfc=%s)", result.node, quantity,
                    result.peak[result.worst], result.worst_label, cfc)
        return result

    def plot_nodal_history(self, node_id: int, quantity: str = "acceleration",
                           components=NODAL_COMPONENTS, *, cfc: int | None = None,
                           time_unit: float | None = None, references=(),
                           ax=None):
        """Plot a node's history (see :func:`.plots.plot_nodal_history`; the
        arguments are :meth:`nodal_history`'s). Returns the matplotlib Axes."""
        result = self.nodal_history(node_id, quantity, components, cfc=cfc,
                                    time_unit=time_unit)
        return plot_nodal_history(result, references=references, ax=ax)

    # -- rib fracture ------------------------------------------------------- #

    def rib_fracture(self, rib_sets=None, age: float = 0.0, *, rib_parts=None,
                     model=None, mps_filter=None,
                     endpoints=(1, 2, "3+"), strain_plane=None,
                     strain_measure=None,
                     strain_vars=None, branch=("elout", "shell"),
                     coeffs: RibRiskCoeffs | None = None):
        """Rib-fracture criterion (Larsson or Heo model-specific risk function).

        Each rib is defined either by an element *set* (``rib_sets``) or directly
        by the part id(s) of its cortical bone (``rib_parts``); the cortical-bone
        shells of the rib are reduced to a single principal strain (the
        ``strain_measure`` principal strain at the ``strain_plane`` location,
        reduced over the rib's shells by the ``mps_filter``), mapped to a fracture
        probability by the ``coeffs`` risk function, and aggregated over the ribs
        into the expected number of fractured ribs and the requested count
        endpoints (see :func:`.criteria.rib_fracture`). Needs the deck (for the
        rib element sets / parts), not just the binout.

        The strain measure, plane, filter and coefficients are model-specific and
        inseparable -- each IRF is calibrated on one particular strain -- so
        ``model`` sets all four at once (:func:`.criteria.resolve_rib_processing`)
        and is the way to pick a risk function::

            inj.rib_fracture(rib_parts=ribs, age=45.0, model="GHBMC6")

        ``coeffs`` on its own also brings its model's processing with it, so the
        two can no longer drift apart silently. The individual processing
        arguments still override, and a value that contradicts the model warns.
        The default is the Larsson (2021a) model (tensile principal strain at
        the element centre, unfiltered).

        A shell that erodes is ignored from the moment it does (it writes a
        non-finite value to ``elout``): its strain counts only up to then, and
        erosion is not taken as a fracture. How many shells of each rib eroded
        is on the result as ``eroded_shells``; a rib whose shells all eroded is
        still scored on their strains up to erosion, with a warning. A rib
        without any measured strain gets ``NaN`` probability (and so do the
        aggregates), flagged as ``unmeasured``.

        Parameters
        ----------
        rib_sets : sequence of int or mapping, optional
            One ``*SET`` id per rib (``*SET_SHELL`` -> elements directly, or
            ``*SET_PART`` -> its parts' elements). Pass a ``{label: set_id}``
            mapping to label the per-rib output.
        rib_parts : sequence or mapping, optional
            Per-rib cortical-bone part id(s): each entry is one rib, given as a
            single part id or a list/tuple of part ids (typically 1, sometimes 2
            or 3). Pass a ``{label: part_ids}`` mapping to label the output.
            Combined with ``rib_sets`` -- every entry of either is one rib.
        age : float
            Occupant age in years; see :data:`.criteria.RIB_AGE_RANGE` (25-80),
            outside which the risk is an extrapolation and warns.
        model : str or RibRiskModel, optional
            The rib-fracture model -- ``"Larsson21"``, ``"PMHS"``, ``"THUMS41"``,
            ``"GHBMC6"`` and the ``_frontal`` / ``_lateral`` variants (see
            :data:`.criteria.RIB_RISK_MODELS`). Supplies the risk function *and*
            the strain processing it was calibrated on. Defaults to Larsson
            (2021).
        mps_filter : str, optional
            Per-rib strain reduction: ``"none"`` (max), ``"MPS95"`` or
            ``"MPS98"`` (95th / 98th percentile over the rib's elements).
            ``None`` (default) takes the model's.
        endpoints : sequence
            Count endpoints to report; ``k`` -> ``P(NFR=k)``, ``"k+"`` ->
            ``P(NFR>=k)`` (default ``(1, 2, "3+")``).
        strain_plane : str, optional
            Which shell strain to use; ``None`` (default) takes the model's.
            ``"mid"`` is the mid-plane
            (membrane) strain -- the mean of the lower and upper outer surfaces,
            since LS-DYNA writes no mid surface (bending cancels); this is the
            element-centre strain. ``"lower"`` / ``"upper"`` read those outer
            integration-point surfaces directly. (``"center"``, ``"mid_average"``
            and ``"average"`` are accepted aliases of ``"mid"``.)
        strain_measure : {'abs', 'tensile'}, optional
            Which per-element principal strain feeds the risk function
            (:func:`.criteria.principal_strain_measure`); ``None`` (default)
            takes the model's. ``"tensile"`` is the maximum (algebraically
            largest) principal strain, which every built-in model uses;
            ``"abs"`` is the maximum *absolute* principal strain, older practice
            that Heo (2026) argued against (cortical bone is stronger in
            compression than in tension) and no model selects.
        strain_vars : sequence of str, optional
            Override the six strain-component channel names (otherwise taken
            from :data:`ELOUT_SHELL_STRAIN` for ``strain_plane``).
        branch : str or sequence of str
            Binout path to the element results (default ``("elout", "shell")``).
        coeffs : LarssonCoeffs or WeibullCoeffs, optional
            Risk-function coefficients, as an alternative to ``model``; a known
            set brings its model's strain processing with it. Prefer ``model``,
            which says the same thing in one word. Passing both ``model`` and
            *different* ``coeffs`` raises.

        Returns
        -------
        ~HBMToolbox.InjuryExtractor.criteria.RibFractureResult

        One-shot over :meth:`prepare_rib_strains`; to sweep ``age`` /
        ``mps_filter`` / ``strain_plane`` interactively, call
        ``prepare_rib_strains(...)`` once and ``.evaluate(...)`` per change.
        """
        cache = self.prepare_rib_strains(rib_sets, rib_parts=rib_parts,
                                         strain_vars=strain_vars, branch=branch)
        return cache.evaluate(age, model=model, mps_filter=mps_filter,
                              strain_plane=strain_plane,
                              strain_measure=strain_measure, endpoints=endpoints,
                              coeffs=coeffs)

    def rib_fracture_ages(self, ages, rib_sets=None, *, rib_parts=None,
                          model=None, mps_filter=None, endpoints=(1, 2, "3+"),
                          strain_plane=None, strain_measure=None,
                          strain_vars=None, branch=("elout", "shell"),
                          coeffs: RibRiskCoeffs | None = None):
        """Rib fracture evaluated at several occupant ages (see :meth:`rib_fracture`).

        The per-rib strains depend only on the model, not on age, so they are
        extracted once and the risk function is applied for each age in ``ages``.
        Returns a list of :class:`.criteria.RibFractureResult`, one per age (each
        tagged with its ``age``), in input order.
        """
        cache = self.prepare_rib_strains(rib_sets, rib_parts=rib_parts,
                                         strain_vars=strain_vars, branch=branch)
        return cache.evaluate_ages(ages, model=model, mps_filter=mps_filter,
                                   strain_plane=strain_plane,
                                   strain_measure=strain_measure,
                                   endpoints=endpoints, coeffs=coeffs)

    def prepare_rib_strains(self, rib_sets=None, *, rib_parts=None,
                            strain_vars=None,
                            branch=("elout", "shell")) -> RibStrainCache:
        """Read each rib's shell strains and reduce to per-surface peaks ONCE.

        Does the expensive work -- read the shell strain channels and compute the
        per-element peak-over-time max principal strain -- a single time, for
        every candidate surface (``lower`` / ``upper`` / ``mid``) unless
        ``strain_vars`` pins a custom one. Returns a :class:`RibStrainCache` whose
        :meth:`~RibStrainCache.evaluate` re-runs rib fracture at any ``age`` /
        ``mps_filter`` / ``strain_plane`` cheaply (no binout re-read, no
        principal-strain recompute). The rib selection / strain channels are fixed
        at prepare time. Arguments mirror :meth:`rib_fracture` (minus ``age`` /
        ``mps_filter`` / ``strain_plane`` / ``endpoints`` / ``coeffs``).

        The element ids are kept alongside the peaks
        (:attr:`RibStrainCache.element_ids`), so the per-element field can be
        mapped back onto a mesh -- a viewer colours cells, which know element
        ids and not which rib they came from.
        """
        if self.deck is None:
            raise ValueError("rib_fracture requires a deck (for the rib element sets / parts)")
        path = self._as_path(branch)
        wanted = self._iter_ribs(rib_sets, rib_parts)
        if not wanted:
            raise ValueError("no rib sets or rib parts given")
        # Every rib's columns first (a rib that is not in the binout is said
        # before anything is read), then ONE read of their union per channel,
        # split per rib afterwards: 24 ribs x 12 channels was 288 passes over
        # the states.
        rib_cols = [np.asarray(self._columns_for_ids(path, eids), dtype=np.int64)
                    for _, eids in wanted]
        union = sorted_unique(np.concatenate(rib_cols))
        union_peaks = self._chunked_surface_peaks(path, union, strain_vars)
        ribs: list[tuple[str, dict[str, np.ndarray]]] = []
        ids: list[np.ndarray] = []
        for (label, eids), cols in zip(wanted, rib_cols, strict=True):
            at = np.searchsorted(union, cols)
            peaks = {surface: {m: v[at] for m, v in measures.items()}
                     for surface, measures in union_peaks.items()}
            logger.info("Rib '%s': prepared %d shells (%s)",
                        label, len(eids), ", ".join(sorted(peaks)))
            ribs.append((label, peaks))
            ids.append(np.asarray(eids, dtype=np.int64))
        return RibStrainCache(ribs, element_ids=np.concatenate(ids))

    def _chunked_surface_peaks(self, path, cols, strain_vars):
        """:meth:`_rib_surface_peaks` over *cols* in pieces that fit a memory budget.

        One piece holds ``lower`` + ``upper`` + ``mid`` components (18 arrays of
        ``n_states x n_elements``) and the principal-strain temporaries at once,
        so a whole rib cage at 200 states would be gigabytes. The peaks are per
        element, so cutting the columns changes nothing in them; a budget that
        fits everything stays one pass per channel.
        """
        if cols.size == 0:
            return self._rib_surface_peaks(path, cols, strain_vars)
        probe_name = (strain_vars[0] if strain_vars is not None
                      else ELOUT_SHELL_STRAIN["lower"][0])
        probe = self._channel(path, probe_name, columns=cols[:1])
        n_states, itemsize = probe.shape[0], probe.dtype.itemsize
        # 18 held component arrays, plus the kernel's temporaries (q, p, det,
        # den, r, phi, the two results, and the per-state abs measure), which
        # numpy may widen to float64.
        per_element = n_states * (18 * itemsize + 9 * 8)
        step = max(1, _RIB_CHUNK_BUDGET // max(per_element, 1))
        pieces = [self._rib_surface_peaks(path, cols[i:i + step], strain_vars)
                  for i in range(0, cols.size, step)]
        logger.debug("rib strains read in %d piece(s) of up to %d shells", len(pieces), step)
        if len(pieces) == 1:
            return pieces[0]
        return {surface: {m: np.concatenate([piece[surface][m] for piece in pieces])
                          for m in pieces[0][surface]}
                for surface in pieces[0]}

    def _rib_surface_peaks(self, path, cols, strain_vars) -> dict[str, dict[str, np.ndarray]]:
        """Per-element peak-over-time principal strain for each shell surface.

        *cols* are the columns of however many elements the caller wants at
        once (all the ribs', for rib fracture): a peak is per element, so one
        call over their union gives each element what a call per rib would.

        Returns ``{surface: {strain_measure: per-element peak}}``. Both principal
        measures (``"tensile"`` and ``"abs"``) are precomputed for every surface,
        and (unless ``strain_vars`` pins a single ``"custom"`` surface) so are the
        ``lower`` / ``upper`` / ``mid`` surfaces (mid = mean of the outer surfaces,
        since LS-DYNA writes no mid surface). Evaluation can then switch surface or
        measure for free.
        """
        if strain_vars is not None:
            comps = self._strain_components(path, cols, tuple(strain_vars))
            return {"custom": self._measure_peaks(comps)}
        lower = self._strain_components(path, cols, ELOUT_SHELL_STRAIN["lower"])
        upper = self._strain_components(path, cols, ELOUT_SHELL_STRAIN["upper"])
        mid = [0.5 * (lo + up) for lo, up in zip(lower, upper, strict=True)]
        return {
            "lower": self._measure_peaks(lower),
            "upper": self._measure_peaks(upper),
            "mid": self._measure_peaks(mid),
        }

    @staticmethod
    def _measure_peaks(comps) -> dict[str, np.ndarray]:
        """Per-element peak-over-time strain (up to erosion) for each principal measure.

        Also ``"_eroded"``: per element, True where it was finite at the first
        state and eroded (turned non-finite) during the run.
        """
        eps_max, eps_min = principal_extremes_from_components(*comps)
        peaks = {"tensile": _peak_over_states(eps_max),
                 "abs": _peak_over_states(np.maximum(eps_max, -eps_min))}
        out = {m: peaks[m] for m in STRAIN_MEASURES}
        out["_eroded"] = _eroded_during_run(eps_max)
        return out

    def _iter_ribs(self, rib_sets, rib_parts):
        """Yield ``(label, element_ids)`` for each rib from sets and/or parts.

        Set-defined ribs come first (in input order), then part-defined ribs, so
        the two inputs may be used together (each entry is one rib).
        """
        ribs: list[tuple[str, list[int]]] = []
        for label, set_id in self._iter_rib_sets(rib_sets or []):
            ribs.append((label, self._rib_set_element_ids(set_id)))
        for label, pids in self._iter_rib_parts(rib_parts or []):
            ribs.append((label, self._rib_part_element_ids(pids)))
        self._reject_shared_shells(ribs)
        return ribs

    @staticmethod
    def _reject_shared_shells(ribs) -> None:
        """Raise ``ValueError`` if a shell is counted twice, in two ribs or in one.

        Each rib is one trial of the number-of-fractured-ribs count; the same
        shells under two ribs (``rib_parts=[100, 100]``, a set and a part over
        the same shells) would count that bone twice.
        """
        if len(ribs) == 0:
            return
        ids = np.concatenate([np.asarray(e, dtype=np.int64).ravel() for _, e in ribs])
        owner = np.concatenate([np.full(len(e), i, dtype=np.int64)
                                for i, (_, e) in enumerate(ribs)])
        order = np.argsort(ids, kind="stable")
        ids, owner = ids[order], owner[order]
        dup = ids[1:] == ids[:-1]
        if not dup.any():
            return
        both = np.flatnonzero(dup)
        shared = sorted_unique(ids[both])
        affected = sorted_unique(np.concatenate([owner[both], owner[both + 1]]))
        names = [f"{ribs[int(i)][0]!r}" for i in affected]
        who = (names[0] if len(names) == 1 else
               ", ".join(names[:-1]) + " and " + names[-1])
        raise ValueError(
            f"rib{'s' if len(names) > 1 else ''} {who} share {shared.size} shell "
            "element(s); each rib must be counted once")

    @staticmethod
    def _iter_rib_sets(rib_sets):
        """Yield ``(label, set_id)`` pairs from a set-id sequence or mapping."""
        if isinstance(rib_sets, dict):
            return [(str(k), v) for k, v in rib_sets.items()]
        return [(f"rib{int(s)}", int(s)) for s in rib_sets]

    @staticmethod
    def _iter_rib_parts(rib_parts):
        """Yield ``(label, part_ids)`` pairs from a part-group sequence or mapping.

        Each entry of the sequence is one rib: a single part id, or a list/tuple
        of part ids. A mapping ``{label: part_ids}`` labels the per-rib output.
        """
        def as_pids(value) -> list[int]:
            if isinstance(value, (int, np.integer)):
                return [int(value)]
            return [int(p) for p in value]

        if isinstance(rib_parts, dict):
            return [(str(k), as_pids(v)) for k, v in rib_parts.items()]
        return [("rib" + "+".join(map(str, pids)), pids)
                for pids in (as_pids(entry) for entry in rib_parts)]

    def _part_shell_ids(self, pid: int) -> list[int]:
        """The *shell* element ids of part ``pid`` (``*ELEMENT_SHELL`` only).

        A part id may also be named by non-structural elements -- a lumped
        ``*ELEMENT_MASS`` or a connector ``*ELEMENT_BEAM`` / ``*ELEMENT_DISCRETE``
        attached to the part -- which are not cortical bone and carry no shell
        strain in ``elout/shell``. Rib fracture is a shell-strain criterion, so
        only the shell elements are taken; otherwise their ids would be looked
        up in ``elout/shell`` and (correctly) not found there.
        """
        shells: list[int] = []
        skipped: dict[str, int] = {}
        for kw, row in self.deck.geometry.elements_of_part(int(pid)):
            if isinstance(kw, ElementShellKeyword):
                shells.append(int(kw.ids[row]))
            else:
                skipped[kw.name] = skipped.get(kw.name, 0) + 1
        logger.debug("part %d -> %d shell element(s)", int(pid), len(shells))
        if skipped:
            # e.g. lumped *ELEMENT_MASS / connector beams attached to the part id;
            # not cortical bone, no shell strain in elout -- excluded by design.
            logger.debug("part %d: skipped %s non-shell element(s) attached to the "
                         "part id", int(pid),
                         ", ".join(f"{n}x{name}" for name, n in skipped.items()))
        return shells

    def _rib_part_element_ids(self, pids) -> list[int]:
        """Resolve a rib's cortical part id(s) to their shell element ids."""
        graph = self.deck.graph
        missing = [int(p) for p in pids if int(p) not in graph.parts]
        if missing:
            raise KeyError(f"rib part(s) {missing} not found in the deck")
        eids = [eid for pid in pids for eid in self._part_shell_ids(pid)]
        if not eids:
            raise ValueError(f"rib parts {list(pids)} selected no shell elements")
        return eids

    def _rib_set_element_ids(self, set_id) -> list[int]:
        """Resolve a rib *SET id to its shell element ids (via the deck graph)."""
        graph = self.deck.graph
        if set_id in graph.shell_sets:
            eids = [int(e) for e in graph.shell_sets[set_id].ids]
        elif set_id in graph.part_sets:
            eids = [eid for pid in graph.part_sets[set_id].ids
                    for eid in self._part_shell_ids(int(pid))]
        else:
            raise KeyError(
                f"rib set {set_id} not found among *SET_SHELL / *SET_PART"
            )
        if not eids:
            raise ValueError(f"rib set {set_id} selected no shell elements")
        return eids

    def _strain_components(self, path, cols, names) -> list[np.ndarray]:
        """The six strain-component channels as a list of (n_states, n_elem) arrays.

        Each is a contiguous slice of the requested element columns. Kept as
        separate components (not stacked into a strided ``(.., 6)`` tensor) so
        :func:`~...criteria.max_principal_from_components` reads them contiguously
        -- several times faster than the strided stack on the bulk strain arrays.

        The columns are taken *as the states are read*, not from a finished
        full-width array: a branch carries every element the deck asked output
        for, and a criterion wants one organ out of it. Slicing afterwards
        built the whole thing once per channel and threw most of it away.
        """
        return self._channels(path, names, columns=cols)

    # -- data helpers ------------------------------------------------------- #

    def _head_raw(self, node_id, *, want_accel, want_rvel):
        """Read a head node's ``nodout`` channels once (the shared read).

        Returns ``(time, accel_components, rvel_components)`` where the component
        lists are ``None`` when not requested -- only the needed channels are
        read, so a node that outputs only translation can still be used for HIC.
        :meth:`run` reads each node once here and feeds both HIC and BrIC.
        """
        time = np.asarray(self.binout.read("nodout", "time"))
        col = self._column_for_id("nodout", node_id)
        wanted = ((*NODOUT_ACCEL,) if want_accel else ()) \
            + ((*NODOUT_RVEL,) if want_rvel else ())
        got = self._channels("nodout", wanted, columns=[col]) if wanted else []
        got = [c[:, 0] for c in got]
        accel = got[:len(NODOUT_ACCEL)] if want_accel else None
        rvel = got[len(NODOUT_ACCEL) if want_accel else 0:] if want_rvel else None
        return time, accel, rvel

    @staticmethod
    def _resultant_accel(time, accel_components, cfc, time_unit):
        """Resultant of the acceleration components, each CFC-filtered first.

        The order is the one SAE J211 specifies, and it is not a detail: the
        *components* are filtered, and the resultant is formed from the filtered
        components. A resultant is a norm, so the two orders are not
        interchangeable -- taking it first rectifies the raw channel noise
        through the square root, turning a zero-mean fluctuation into a positive
        one, and the filter then smooths that bias rather than removing it. The
        error is therefore always upward and scales with how noisy the raw
        channels are: on nodal accelerations straight out of a binout, enough to
        move HIC by tens of percent. :meth:`_omegas` filters per channel for the
        same reason.

        It also leaves the resultant non-negative by construction, which is what
        :func:`~.criteria._check_hic_accel` asks of it -- filtering a formed
        resultant can ring it below zero, and HIC of a negative mean is not a
        number.
        """
        if cfc:
            accel_components = [cfc_filter(time, a, cfc, time_unit)
                                for a in accel_components]
        return resultant(*accel_components)

    @staticmethod
    def _omegas(time, rvel_components, cfc, time_unit):
        """Angular-velocity components, optionally CFC-filtered per channel."""
        if cfc:
            return [cfc_filter(time, w, cfc, time_unit) for w in rvel_components]
        return list(rvel_components)

    def _head_accel(self, node_id, cfc, time_unit=1e-3):
        """Time vector and resultant head acceleration for ``node_id``."""
        time, accel_components, _ = self._head_raw(node_id, want_accel=True,
                                                   want_rvel=False)
        return time, self._resultant_accel(time, accel_components, cfc, time_unit)

    def _head_omega(self, node_id, cfc, time_unit=1e-3):
        """Time vector and (wx, wy, wz) angular velocities for ``node_id``."""
        time, _, rvel_components = self._head_raw(node_id, want_accel=False,
                                                  want_rvel=True)
        return time, self._omegas(time, rvel_components, cfc, time_unit)

    def _brain_element_ids(self, part_ids, element_ids) -> list[int]:
        """Resolve the brain element ids from ``part_ids`` or ``element_ids``."""
        if self.deck is None:
            raise ValueError("csdm requires a deck (for element volumes)")
        if (part_ids is None) == (element_ids is None):
            raise ValueError("pass exactly one of part_ids or element_ids")

        if element_ids is None:
            geometry = self.deck.geometry
            eids: list[int] = []
            for pid in part_ids:
                eids.extend(geometry.element_ids_of_part(pid).tolist())
            logger.info("CSDM: %d elements from parts %s", len(eids), list(part_ids))
        else:
            eids = [int(e) for e in element_ids]
            logger.info("CSDM: %d explicit elements", len(eids))
        if not eids:
            raise ValueError("no elements selected for CSDM")
        return _unique_ids(eids, "CSDM")

    def _brain_elements_and_volumes(self, part_ids, element_ids):
        """``(element ids, per-element volumes)`` for the brain selection.

        The volumes come from the deck geometry once and are reused within a
        single :meth:`csdm` call for both the total brain volume and the
        damaged-volume sum.
        """
        eids = self._brain_element_ids(part_ids, element_ids)
        logger.debug("Computing element volumes for %d elements", len(eids))
        volumes = self.deck.geometry.solid_volumes(eids)
        return eids, volumes

    # -- binout access helpers --------------------------------------------- #

    @staticmethod
    def _as_path(branch) -> tuple[str, ...]:
        """Normalise a branch given as a string or a sequence to a path tuple."""
        return (branch,) if isinstance(branch, str) else tuple(branch)

    def _channel(self, branch, name: str, columns=None) -> np.ndarray:
        """Read ``branch/name``, raising a clear error if the channel is absent.

        *columns* narrows it to those entity columns as the states are read,
        which is what keeps a whole-body ``elout`` from being materialised to
        get at one organ (see :meth:`.Binout.read`).
        """
        path = self._as_path(branch)
        data = self.binout.read(*path, name, columns=columns)
        if not isinstance(data, np.ndarray) or data.size == 0:
            available = self.binout.read(*path)
            raise KeyError(
                f"channel '{name}' not found in '{'/'.join(path)}'. "
                f"Available: {available}"
            )
        return data

    def _channels(self, branch, names, columns=None) -> list[np.ndarray]:
        """Several channels of one branch, read together (``_channel`` each).

        One :meth:`.Binout.read_many`, so the bytes of all the channels over all
        states come in a few large reads instead of one pass over the states
        per channel -- what matters when the binout is on a network drive.
        A reader without ``read_many`` (a stand-in in a test) is asked one
        channel at a time.
        """
        names = list(names)
        path = self._as_path(branch)
        read_many = getattr(self.binout, "read_many", None)
        if read_many is None or len(set(names)) != len(names):
            return [self._channel(branch, v, columns=columns) for v in names]
        got = read_many(*path, names=names, columns=columns)
        out = []
        for v in names:
            data = got[v]
            if not isinstance(data, np.ndarray) or data.size == 0:
                available = self.binout.read(*path)
                raise KeyError(
                    f"channel '{v}' not found in '{'/'.join(path)}'. "
                    f"Available: {available}"
                )
            out.append(data)
        return out

    def _id_array(self, path) -> np.ndarray:
        """Read ``path/ids`` as a 1-D id vector.

        Some branches (e.g. ``elout``) store ``ids`` per output state, so the
        reader returns a 2-D ``(n_states, n_ids)`` array of identical rows; the
        ids are constant in time, so the first row is taken.
        """
        # Only the first state's: the ids are the same in every one, and on a
        # branch that repeats them per state reading them all is an
        # (n_states, n_ids) array over *every* element the branch carries --
        # the whole body's, to look up one organ's columns. A reader without
        # read_first (a stand-in in a test) is asked the old way.
        read_first = getattr(self.binout, "read_first", None)
        ids = (read_first(*path, "ids") if read_first is not None
               else self.binout.read(*path, "ids"))
        if not isinstance(ids, np.ndarray) or ids.size == 0:
            raise KeyError(
                f"no id list at '{'/'.join(path)}/ids'; available here: "
                f"{self.binout.read(*path)}"
            )
        return np.asarray(ids[0] if ids.ndim > 1 else ids)

    def _offset_note(self) -> str:
        """The clause an error adds to say what an id was looked up as.

        ``" looked up at +10,000,000"``, and empty when there is no offset:
        at 0 the sentence would be noise on the ordinary failure, which is a
        database that was written without the element.
        """
        return f" looked up at {self.id_offset:+,d}" if self.id_offset else ""

    def _column_for_id(self, branch, entity_id: int) -> int:
        """The column index of ``entity_id`` within ``branch``'s id list.

        *entity_id* is a **model** id; :attr:`id_offset` is added to reach the
        one the solver wrote. The error names the model id, which is what the
        caller chose and the only one they can recognise.
        """
        path = self._as_path(branch)
        ids = self._id_array(path)
        matches = np.nonzero(ids == int(entity_id) + self.id_offset)[0]
        if matches.size == 0:
            raise KeyError(f"id {int(entity_id)} not found in "
                           f"'{'/'.join(path)}/ids'{self._offset_note()}")
        return int(matches[0])

    def _id_lookup(self, path) -> tuple[np.ndarray, np.ndarray]:
        """``(sorted ids, their columns)`` of ``path/ids``, built once per binout.

        A branch can carry a whole body's elements, and sorting its ids costs
        0.07 s on 657 000 shells -- paid once per rib before it was kept. Held
        on the :class:`.Binout` (else on this extractor, for a reader that takes
        no attributes), so it is gone with the file it was built from and shared
        by every extractor the session makes over it. A repeated id keeps its
        last column, as a ``{id: column}`` dict would.
        """
        holder = self.binout
        store = getattr(holder, "_hbm_id_lookups", None)
        if store is None:
            store = {}
            try:
                holder._hbm_id_lookups = store
            except AttributeError:               # slots / a frozen stand-in
                holder = self
                store = self.__dict__.setdefault("_hbm_id_lookups", {})
        lookup = store.get(path)
        if lookup is None:
            ids = np.asarray(self._id_array(path)).astype(np.int64, copy=False)
            order = np.argsort(ids, kind="stable")
            lookup = (ids[order], order)
            store[path] = lookup
        return lookup

    def _columns_for_ids(self, branch, entity_ids) -> list[int]:
        """The column indices of ``entity_ids`` within ``branch``'s id list.

        Model ids in, columns out, with :attr:`id_offset` bridging the two --
        see :meth:`_column_for_id`.
        """
        path = self._as_path(branch)
        sorted_ids, order = self._id_lookup(path)
        wanted = np.fromiter((int(e) for e in entity_ids), dtype=np.int64)
        target = wanted + self.id_offset
        last = np.searchsorted(sorted_ids, target, side="right") - 1
        found = (last >= 0) & (sorted_ids[np.maximum(last, 0)] == target)
        if not found.all():
            missing = [int(e) for e in wanted[~found]]
            where = "/".join(path)
            logger.debug("%d of %d requested element(s) absent from '%s/ids' "
                         "(%d available)%s; missing e.g. %s",
                         len(missing), wanted.size, where, sorted_ids.size,
                         self._offset_note(), missing[:10])
            # Every id missing at once, with an offset in play, is very much
            # more likely to be the wrong offset than a database that was
            # written without them -- so that reading is offered first. With
            # no offset set the sentence is the one this always raised.
            if self.id_offset and len(missing) == wanted.size:
                reason = ("Either the id offset is wrong for this binout, or "
                          "these elements are not written to the database "
                          "(check *DATABASE_HISTORY_SHELL / "
                          "*DATABASE_EXTENT_BINARY).")
            else:
                reason = ("Either these elements are not written to the "
                          "database (check *DATABASE_HISTORY_SHELL / "
                          "*DATABASE_EXTENT_BINARY), or the selection "
                          "includes elements that are not output here.")
            raise KeyError(
                f"{len(missing)} of {wanted.size} element(s) not found in "
                f"'{where}/ids' (e.g. {missing[:5]}){self._offset_note()}. "
                f"{reason}"
            )
        return order[last].tolist()


class CsdmCache:
    """Prepared CSDM strains -- the read + max-principal-strain done once.

    Built by :meth:`InjuryExtractor.prepare_csdm`. Holds the per-element running
    peak-over-time max principal strain, so re-evaluating CSDM at a different
    threshold (:meth:`evaluate`) is a cheap array comparison -- no binout re-read
    and no principal-strain recompute. The element selection / strain channels
    are fixed at prepare time; change them by preparing again.
    """

    def __init__(self, time, running_peak, volumes, element_ids) -> None:
        self.time = time
        #: ``(n_states, n_elem)`` cumulative max of the max principal strain.
        self._running_peak = running_peak
        self.volumes = np.asarray(volumes, dtype=float)
        self.total_volume = float(self.volumes.sum())
        self.element_ids = list(element_ids)
        # counted (and said) once: a threshold sweep evaluates many times
        self.n_unmeasured = _unmeasured(
            running_peak[-1] if np.size(running_peak) else None, "CSDM",
            "counted as undamaged")

    def to_mps(self) -> MpsCache:
        """The MPS cache of the same elements, derived without a second read.

        Both are reductions of one ``(n_states, n_elem)`` max-principal-strain
        array, and this one keeps the running peak of it, which holds what
        MPS keeps: an element's peak over the run is its last row, and the
        running maximum over elements is the row-wise maximum -- the largest
        running peak at a state is the largest strain any element reached up
        to it. So an MPS over the parts a CSDM was prepared for costs two
        reductions instead of a binout read and a principal-strain pass,
        and answers exactly what :meth:`InjuryExtractor.prepare_mps` would.
        The other way does not work: MPS keeps the peaks and not when they
        were reached.
        """
        peak = self._running_peak
        if not np.size(peak):
            return MpsCache(self.time, np.empty(0), np.empty(0), self.element_ids)
        return MpsCache(self.time, peak[-1], np.max(peak, axis=1), self.element_ids)

    def evaluate(self, threshold: float = 0.15) -> CsdmResult:
        """CSDM at ``threshold`` from the prepared strains (cheap; no re-read).

        An element is damaged from the first state its max principal strain
        reaches ``threshold`` (hence the running peak), so both returned curves
        are non-decreasing and the final fraction is the CSDM value.
        """
        damaged_volume, fraction, onset = _csdm_curves(
            self._running_peak, self.volumes, threshold)
        value = float(fraction[-1]) if fraction.size else 0.0
        logger.info("CSDM = %.4f (threshold=%g, %d elements)",
                    value, threshold, self.volumes.size)
        final_peak = self._running_peak[-1] if self._running_peak.size else None
        # When each element crosses the threshold, as a state index (-1 for
        # never): carrying this instead of the whole (n_states, n_elem) array is
        # what lets a caller replay the damage over time.
        onset = onset.astype(np.int32) if self._running_peak.size else None
        return CsdmResult(value=value, threshold=threshold,
                          total_volume=self.total_volume,
                          n_elements=int(self.volumes.size), time=self.time,
                          damaged_volume=damaged_volume, fraction=fraction,
                          peak_per_element=final_peak,
                          element_ids=list(self.element_ids),
                          damaged_state=onset, n_unmeasured=self.n_unmeasured)


class MpsCache:
    """Prepared MPS strains -- the read + max-principal-strain done once.

    Built by :meth:`InjuryExtractor.prepare_mps`. Holds the per-element
    peak-over-time max principal strain and the running-max history, so
    re-evaluating at a different threshold / filter (:meth:`evaluate`) is
    cheap -- no binout re-read and no principal-strain recompute.
    """

    def __init__(self, time, peak_per_element, history, element_ids) -> None:
        self.time = time
        #: ``(n_elem,)`` peak-over-time max principal strain per element.
        self.peak_per_element = np.asarray(peak_per_element, dtype=float)
        #: ``(n_states,)`` running max MPS over time (max over elements, accumulated).
        self.history = np.asarray(history, dtype=float)
        self.element_ids = list(element_ids)
        self.n_unmeasured = _unmeasured(self.peak_per_element, "MPS", "left out")

    def evaluate(self, threshold: float | None = None,
                 mps_filter: str = "none") -> MpsResult:
        """MPS criterion value from the prepared strains (cheap; no re-read).

        Parameters
        ----------
        threshold : float, optional
            Comparison threshold attached to the result for reference / plotting.
        mps_filter : str
            ``"none"`` (element-wise maximum), ``"MPS95"`` or ``"MPS98"``
            (95th / 98th percentile of per-element peak strains).
        """
        value = mps_reduce(self.peak_per_element, mps_filter)
        logger.info("MPS (%s) = %.4f  (%d elements)",
                    mps_filter, value, self.peak_per_element.size)
        return MpsResult(
            value=value, mps_filter=mps_filter, threshold=threshold,
            n_elements=int(self.peak_per_element.size),
            time=self.time, peak_per_element=self.peak_per_element,
            history=self.history,
            element_ids=list(self.element_ids),
            n_unmeasured=self.n_unmeasured,
        )


class PvpCache:
    """Prepared PVP data -- the read, differentiation and contraction done once.

    Built by :meth:`InjuryExtractor.prepare_pvp`. Holds the per-element
    peak-over-time virtual power and the running-max history, so re-evaluating at
    a different threshold / filter (:meth:`evaluate`) is cheap.

    The ``variant`` is *not* re-evaluable: it decides how the stress and strain
    tensors are reduced to the power density, which happens at prepare time. Use a
    second ``prepare_pvp(variant=...)`` to compare the two formulations.
    """

    def __init__(self, time, peak_per_element, history, element_ids,
                 variant: str, power_unit: float = 1.0) -> None:
        self.time = time
        #: ``(n_elem,)`` peak-over-time virtual power density per element.
        self.peak_per_element = np.asarray(peak_per_element, dtype=float)
        #: ``(n_states,)`` running max virtual power (max over elements, accumulated).
        self.history = np.asarray(history, dtype=float)
        self.element_ids = list(element_ids)
        self.variant = variant
        self.power_unit = float(power_unit)
        self.n_unmeasured = _unmeasured(self.peak_per_element, "PVP", "left out")

    def evaluate(self, threshold: float | None = None,
                 mps_filter: str = "none") -> PvpResult:
        """PVP criterion value from the prepared power density (cheap; no re-read).

        Parameters
        ----------
        threshold : float, optional
            Comparison threshold (model units) attached to the result.
        mps_filter : str
            ``"none"`` (element-wise maximum), ``"MPS95"`` or ``"MPS98"``
            (95th / 98th percentile of the per-element peaks).
        """
        value = mps_reduce(self.peak_per_element, mps_filter)
        logger.info("PVP (%s, %s) = %.6g model units = %.4g W/m^3  (%d elements)",
                    self.variant, mps_filter, value, value * self.power_unit,
                    self.peak_per_element.size)
        return PvpResult(
            value=value, variant=self.variant, mps_filter=mps_filter,
            threshold=threshold, n_elements=int(self.peak_per_element.size),
            power_unit=self.power_unit, time=self.time,
            peak_per_element=self.peak_per_element, history=self.history,
            element_ids=list(self.element_ids),
            n_unmeasured=self.n_unmeasured,
        )


class SecforcCache:
    """Prepared cross-section data -- the binout read done once.

    Built by :meth:`InjuryExtractor.prepare_secforc`. Holds the full force and
    moment component histories so re-evaluating at different limits
    (:meth:`evaluate`) is cheap -- no binout re-read. The section id, the channel
    names and the CFC class are fixed at prepare time: filtering changes the
    histories the peaks are taken from, so it cannot be varied per evaluation the
    way a limit can.
    """

    def __init__(self, time, force, moment, section_id, *,
                 cfc: int | None = None) -> None:
        self.time = np.asarray(time, dtype=float)
        #: ``(n_states, 3)`` force component histories ``[Fx, Fy, Fz]``.
        self.force = np.asarray(force, dtype=float)
        #: ``(n_states, 3)`` moment component histories ``[Mx, My, Mz]``.
        self.moment = np.asarray(moment, dtype=float)
        self.section_id = int(section_id)
        #: CFC class the histories were filtered at, or ``None`` for raw.
        self.cfc = None if cfc is None else int(cfc)
        # Pre-compute peaks once (cheap array ops).
        f_res = np.sqrt((self.force ** 2).sum(axis=1))   # (n_states,)
        m_res = np.sqrt((self.moment ** 2).sum(axis=1))   # (n_states,)
        self._peak_resultant_force = float(f_res.max())
        self._peak_resultant_moment = float(m_res.max())
        self._peak_forces = np.max(np.abs(self.force), axis=0)    # (3,)
        self._peak_moments = np.max(np.abs(self.moment), axis=0)  # (3,)

    def evaluate(self, force_limit=None, moment_limit=None) -> SecforcResult:
        """Force/moment criterion from the prepared data (cheap; no re-read).

        Parameters
        ----------
        force_limit : float, optional
            Limit on the peak resultant force magnitude.
        moment_limit : float, optional
            Limit on the peak resultant moment magnitude.
        """
        logger.info("SecForc section %d: |F|=%.4g  |M|=%.4g",
                    self.section_id, self._peak_resultant_force,
                    self._peak_resultant_moment)
        return SecforcResult(
            section_id=self.section_id,
            peak_resultant_force=self._peak_resultant_force,
            peak_resultant_moment=self._peak_resultant_moment,
            peak_forces=self._peak_forces,
            peak_moments=self._peak_moments,
            force_limit=force_limit,
            moment_limit=moment_limit,
            time=self.time,
            force=self.force,
            moment=self.moment,
            cfc=self.cfc,
        )

    def evaluate_tibia_index(self, force_critical: float, moment_critical: float,
                             *, axial_index: int = 2,
                             bending_indices=(0, 1)) -> TibiaIndexResult:
        """Tibia Index from the prepared force/moment data (cheap; no re-read).

        ``TI(t) = |F_axial(t)| / Fc + M_bending(t) / Mc`` is computed at each
        state; the peak over time is the criterion value (passes when ≤ 1.0).

        Parameters
        ----------
        force_critical : float
            Critical axial force ``Fc``.
        moment_critical : float
            Critical bending moment ``Mc``.
        axial_index : int
            Column of :attr:`force` that is the axial component (default 2 = z).
        bending_indices : sequence of int
            Two columns of :attr:`moment` that are the bending components
            (default ``(0, 1)`` = x and y, excluding torsion at index 2).

        Warns
        -----
        TibiaFilterWarning
            If the cache holds unfiltered channels. The criterion is defined on
            CFC 600; unfiltered is the default here and everywhere else in this
            package, so the warning is what keeps the number from passing for the
            defined one. Prepare with ``cfc=600`` to evaluate the criterion as
            specified, or filter the category out for a deliberate raw reading.
        """
        if self.cfc is None:
            warnings.warn(
                f"Tibia Index on section {self.section_id} evaluated on "
                f"unfiltered cross-section loads. The criterion is defined on "
                f"CFC 600 channels (SAE J211 / FMVSS 208), and a section force "
                f"is a sum of element forces, so its unfiltered peak carries "
                f"the mesh's ringing and reads high. Pass cfc=600.",
                TibiaFilterWarning, stacklevel=2)
        axial = np.abs(self.force[:, axial_index])                           # (n_states,)
        m_bending = np.sqrt(sum(self.moment[:, i] ** 2 for i in bending_indices))
        history = axial / force_critical + m_bending / moment_critical       # (n_states,)
        value = float(history.max())
        logger.info("TibiaIndex section %d: TI=%.4f (Fc=%g, Mc=%g)",
                    self.section_id, value, force_critical, moment_critical)
        return TibiaIndexResult(
            section_id=self.section_id,
            value=value,
            force_critical=force_critical,
            moment_critical=moment_critical,
            peak_axial_force=float(axial.max()),
            peak_bending_moment=float(m_bending.max()),
            time=self.time,
            history=history,
            cfc=self.cfc,
        )


class RibStrainCache:
    """Prepared rib strains -- the read + per-surface max principal strain once.

    Built by :meth:`InjuryExtractor.prepare_rib_strains`. For each rib it holds
    the per-element peak-over-time max principal strain at each candidate shell
    surface (``lower`` / ``upper`` / ``mid``), so re-evaluating at a different
    ``age`` / ``mps_filter`` / ``strain_plane`` (:meth:`evaluate`) is cheap -- no
    binout re-read and no principal-strain recompute. When ``strain_vars`` was
    given at prepare time a single ``"custom"`` surface is stored and
    ``strain_plane`` is ignored. The rib selection is fixed at prepare time.

    The peaks are kept per element (:meth:`peak_per_element`) as well as
    reduced per rib, with the element ids beside them, so the field the risk
    function was given can be drawn on a mesh.
    """

    def __init__(self, ribs, element_ids=None) -> None:
        #: list of ``(label, {surface -> {strain_measure -> per-element peak}})``.
        self._ribs = list(ribs)
        #: The elements behind the peaks, over all ribs in rib order.
        self.element_ids = (None if element_ids is None
                            else np.asarray(element_ids, dtype=np.int64))

    def peak_per_element(self, *, model=None, mps_filter=None,
                         strain_plane=None, strain_measure=None,
                         coeffs=None) -> np.ndarray:
        """Per-element peak strain over all the ribs, aligned with :attr:`element_ids`.

        ``model`` / ``coeffs`` and the processing arguments resolve exactly as in
        :meth:`evaluate` (``None`` = the model's), so the field a viewer draws is
        the one the risk function was actually given.

        The same numbers :meth:`reduced_strains` reduces per rib, one level
        down: what a viewer needs to colour the ribs by the strain the risk
        function was given, rather than by a recomputation beside it.

        ``mps_filter`` filters the field the way it filters the rib. A
        percentile filter exists to discard the hottest elements of a rib --
        with ``mps95`` the top 5% are deliberately not what the rib is judged
        on -- so those elements come back as ``nan`` rather than as the value
        the criterion threw away. What is left is what the risk function was
        given, element by element, and a viewer can draw the discarded ones as
        having no value instead of as the hottest thing on the model.
        ``"none"`` is the 100th percentile, i.e. the maximum, so it discards
        nothing.
        """
        m = self._resolve(model, coeffs, strain_measure, strain_plane, mps_filter)
        mps_filter, strain_plane, strain_measure = (
            m.mps_filter, m.strain_plane, m.strain_measure)
        out = []
        for _, peaks in self._ribs:
            peak = self._peak(peaks, strain_plane, strain_measure)
            value = mps_reduce(peak, mps_filter)
            # A rib whose elements are all non-finite reduces to non-finite;
            # filtering against that would erase the rib rather than trim it.
            if np.isfinite(value):
                peak = np.where(peak > value, np.nan, peak)
            out.append(peak)
        return np.concatenate(out)

    @property
    def has_custom_surface(self) -> bool:
        """``True`` when ``strain_vars`` pinned one surface, so ``strain_plane`` cannot apply."""
        return bool(self._ribs) and "custom" in self._ribs[0][1]

    @staticmethod
    def _peak(peaks: dict, strain_plane: str, strain_measure: str = "abs") -> np.ndarray:
        plane = normalise_strain_plane(strain_plane)
        if "custom" in peaks:
            by_measure = peaks["custom"]
        elif plane == "mid":
            by_measure = peaks["mid"]
        elif plane in ("lower", "upper"):
            by_measure = peaks[plane]
        else:
            raise ValueError(
                f"unknown strain_plane {strain_plane!r}; use 'mid' / 'center' "
                "(mean of the outer surfaces), 'lower' or 'upper'")
        m = str(strain_measure).lower()
        m = "abs" if m == "absolute" else m
        try:
            return by_measure[m]
        except KeyError:
            raise ValueError(
                f"unknown strain_measure {strain_measure!r}; use one of "
                f"{', '.join(STRAIN_MEASURES)}") from None

    def reduced_strains(self, *, mps_filter: str = "none",
                        strain_plane: str = "mid", strain_measure: str = "abs"):
        """Per-rib ``(labels, strains)`` for one filter/surface/measure (cheap; no re-read)."""
        labels: list[str] = []
        strains: list[float] = []
        for label, peaks in self._ribs:
            peak = self._peak(peaks, strain_plane, strain_measure)
            n_bad = int((~np.isfinite(peak)).sum())
            if n_bad:
                logger.info(
                    "Rib '%s': %d of %d shell(s) have no measured strain (not "
                    "finite before any deletion, or not written), ignored",
                    label, n_bad, peak.size)
            value = mps_reduce(peak, mps_filter)
            if not np.isfinite(value):
                logger.info(
                    "Rib '%s': none of its %d shell(s) has a measured strain "
                    "(missing data, not erosion) -> strain NaN, so the rib's "
                    "probability and the aggregates over the ribs are NaN",
                    label, peak.size)
            else:
                logger.info("Rib '%s': %s strain = %.4g", label, mps_filter, value)
            labels.append(label)
            strains.append(value)
        return labels, np.asarray(strains)

    def unmeasured_shells(self, *, strain_plane: str = "mid",
                          strain_measure: str = "abs") -> np.ndarray:
        """Per rib, how many shells have no measured strain at all.

        A shell is unmeasured when it has no finite value before any deletion
        (non-finite from the first state, or never written).
        """
        return np.array([
            int(np.count_nonzero(~np.isfinite(
                self._peak(peaks, strain_plane, strain_measure))))
            for _label, peaks in self._ribs], dtype=np.int64)

    def eroded_shells(self, *, strain_plane: str = "mid") -> np.ndarray:
        """Per rib, how many shells eroded during the run.

        Finite at the first state and non-finite at a later one: they count up
        to the state they were deleted at and not after.
        """
        out = []
        for _label, peaks in self._ribs:
            by_measure = (peaks["custom"] if "custom" in peaks
                          else peaks[normalise_strain_plane(strain_plane)])
            flag = by_measure.get("_eroded")
            out.append(0 if flag is None else int(np.count_nonzero(flag)))
        return np.array(out, dtype=np.int64)

    def _log_erosion(self, labels, eroded: np.ndarray) -> None:
        """Say how many shells of each rib eroded; warn for a rib that lost all."""
        for (label, peaks), n in zip(self._ribs, eroded, strict=True):
            if not n:
                continue
            total = next(iter(next(iter(peaks.values())).values())).size
            logger.info("Rib '%s': %d of %d shell(s) eroded during the run "
                        "(counted up to their erosion)", label, n, total)
            if n >= total:
                logger.warning(
                    "Rib '%s': all %d shell(s) eroded; scored on strains up to "
                    "erosion; a fully eroded rib should not happen -- check the model",
                    label, total)

    def _resolve(self, model, coeffs, strain_measure, strain_plane, mps_filter):
        """Pair the risk function with its strain processing (see
        :func:`.criteria.resolve_rib_processing`); ``strain_plane`` is not
        checked when a custom ``strain_vars`` surface makes it inapplicable."""
        return resolve_rib_processing(
            model, coeffs=coeffs, strain_measure=strain_measure,
            strain_plane=strain_plane, mps_filter=mps_filter,
            check_plane=not self.has_custom_surface)

    def evaluate(self, age: float, *, model=None, mps_filter=None,
                 strain_plane=None, strain_measure=None,
                 endpoints=(1, 2, "3+"), coeffs: RibRiskCoeffs | None = None
                 ) -> RibFractureResult:
        """Rib fracture at one ``age`` from the prepared strains (cheap; no re-read).

        ``model`` / ``coeffs`` and the strain processing are resolved together,
        so a risk function always gets the strain it was calibrated on; see
        :meth:`InjuryExtractor.rib_fracture`.
        """
        return self.evaluate_ages(
            (age,), model=model, mps_filter=mps_filter,
            strain_plane=strain_plane, strain_measure=strain_measure,
            endpoints=endpoints, coeffs=coeffs)[0]

    def evaluate_ages(self, ages, *, model=None, mps_filter=None,
                      strain_plane=None, strain_measure=None,
                      endpoints=(1, 2, "3+"), coeffs: RibRiskCoeffs | None = None):
        """Rib fracture at several ages -- the per-rib strains are reduced once."""
        m = self._resolve(model, coeffs, strain_measure, strain_plane, mps_filter)
        labels, strains = self.reduced_strains(mps_filter=m.mps_filter,
                                               strain_plane=m.strain_plane,
                                               strain_measure=m.strain_measure)
        unmeasured = self.unmeasured_shells(strain_plane=m.strain_plane,
                                            strain_measure=m.strain_measure)
        eroded = self.eroded_shells(strain_plane=m.strain_plane)
        self._log_erosion(labels, eroded)
        results = []
        for age in ages:
            result = _rib_fracture(strains, age, coeffs=m.coeffs,
                                   endpoints=endpoints, labels=labels)
            result.unmeasured_shells = unmeasured.copy()
            result.eroded_shells = eroded.copy()
            result.model = m.name
            result.strain_measure = m.strain_measure
            result.strain_plane = m.strain_plane
            result.mps_filter = m.mps_filter
            self._log_result(result, age, labels, m)
            results.append(result)
        return results

    @staticmethod
    def _log_result(result, age, labels, model) -> None:
        """Log the aggregate."""
        logger.info("Rib fracture (%s | %s, %s, %s) age %g: expected NFR = %.3f "
                    "over %d ribs", model.name, model.strain_measure,
                    model.strain_plane, model.mps_filter, age,
                    result.expected_nfr, len(labels))


class Report:
    """The results of one :meth:`InjuryExtractor.run` pass.

    Holds the metric results in spec order (:attr:`results`) with
    by-type accessors (:attr:`hic`, :attr:`bric`, :attr:`csdm`, :attr:`ribfx`,
    each the first result of that kind or ``None``). :meth:`plot` draws the
    plottable metrics straight from the stored curves, so plotting never
    re-reads the binout.
    """

    def __init__(self, results, timings=None, shared_read_seconds: float = 0.0) -> None:
        self.results = list(results)
        #: Seconds each spec took in :meth:`InjuryExtractor.run`, in spec order
        #: (a rib spec asked for several ages is one entry). The ``nodout``
        #: read the head metrics share is not in these; it is
        #: :attr:`shared_read_seconds`.
        self.timings = list(timings) if timings is not None else []
        self.shared_read_seconds = shared_read_seconds

    def _first(self, cls):
        return next((r for r in self.results if isinstance(r, cls)), None)

    @property
    def hic(self) -> HicResult | None:
        return self._first(HicResult)

    @property
    def bric(self) -> BricResult | None:
        return self._first(BricResult)

    @property
    def damage(self) -> DamageResult | None:
        return self._first(DamageResult)

    @property
    def csdm(self) -> CsdmResult | None:
        return self._first(CsdmResult)

    @property
    def ribfx(self) -> RibFractureResult | None:
        return self._first(RibFractureResult)

    @property
    def mps(self) -> MpsResult | None:
        return self._first(MpsResult)

    @property
    def pvp(self) -> PvpResult | None:
        return self._first(PvpResult)

    @property
    def secforc(self) -> SecforcResult | None:
        return self._first(SecforcResult)

    @property
    def tibia(self) -> TibiaIndexResult | None:
        return self._first(TibiaIndexResult)

    @property
    def chest(self) -> ChestDeflectionResult | None:
        return self._first(ChestDeflectionResult)

    @property
    def nodal(self) -> NodalHistoryResult | None:
        return self._first(NodalHistoryResult)

    def plot(self):
        """Draw each plottable metric (HIC, BrIC, DAMAGE, CSDM, rib fracture, ...)
        into a stacked figure.

        Returns ``(figure, axes)``; ``(None, [])`` if nothing is plottable.
        Renders from the result objects' stored curves / values -- no binout access.
        """
        series = [r for r in self.results
                  if isinstance(r, (HicResult, BricResult, CsdmResult, MpsResult,
                                    PvpResult, SecforcResult, TibiaIndexResult,
                                    ChestDeflectionResult, NodalHistoryResult))
                  or (isinstance(r, DamageResult) and r.magnitude is not None)]
        ribfx = [r for r in self.results if isinstance(r, RibFractureResult)]
        # All rib-fracture results (one per age) share a single grouped-bar panel.
        n_panels = len(series) + (1 if ribfx else 0)
        if n_panels == 0:
            return None, []
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(n_panels, 1, figsize=(8, 3.4 * n_panels),
                                 squeeze=False, constrained_layout=True)
        flat = list(axes.ravel())
        # strict=False: `flat` has one extra panel when there are rib-fracture
        # results, which share a single grouped-bar axes filled in below.
        for result, ax in zip(series, flat, strict=False):
            if isinstance(result, HicResult):
                plot_hic(result.time, result.accel, result, g=result.g, ax=ax)
            elif isinstance(result, BricResult):
                plot_bric(result.time, *result.omega, critical=result.critical,
                          ax=ax)
            elif isinstance(result, MpsResult):
                plot_mps(result.time, result.history, result.value,
                         threshold=result.threshold,
                         mps_filter=result.mps_filter, ax=ax)
            elif isinstance(result, PvpResult):
                plot_pvp(result.time, result.history, result.value,
                         threshold=result.threshold,
                         mps_filter=result.mps_filter, variant=result.variant,
                         ax=ax)
            elif isinstance(result, SecforcResult):
                plot_secforc(result, ax=ax)
            elif isinstance(result, TibiaIndexResult):
                plot_tibia_index(result, ax=ax)
            elif isinstance(result, ChestDeflectionResult):
                plot_chest_deflection(result, ax=ax)
            elif isinstance(result, NodalHistoryResult):
                plot_nodal_history(result, ax=ax)
            elif isinstance(result, DamageResult):
                plot_damage(result, ax=ax)
            else:  # CsdmResult
                plot_csdm(result.time, result.damaged_volume, result.fraction,
                          threshold=result.threshold,
                          total_volume=result.total_volume, ax=ax)
        if ribfx:
            plot_ribfx(ribfx, ax=flat[len(series)])
        return fig, flat
