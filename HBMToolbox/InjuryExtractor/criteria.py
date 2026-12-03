"""Brain-injury criteria as pure functions on numpy arrays.

These functions have no knowledge of the binout; they operate on plain numpy
arrays so they can be unit-tested and reused directly. The Binout-driven
:class:`HBMToolbox.InjuryExtractor.extractor.InjuryExtractor` builds on them.

Defaults assume the **kg-mm-ms** consistent unit system (the LS-DYNA HBM
standard): time in ms, acceleration in mm/ms^2 (so ``g = 9.81e-3``), angular
velocity in rad/ms. Pass the relevant arguments to work in other unit systems.
"""

from __future__ import annotations

import logging
import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np

#: Vectorised complementary error function (numpy has no native ``erfc``). The
#: rib count is tiny (~24), so ``np.vectorize(math.erfc)`` is more than fast
#: enough and keeps the core path numpy/stdlib-only -- no scipy import (cf.
#: filters.py). ``erfc`` rather than ``1 + erf`` keeps the small-probability tail.
_erfc = np.vectorize(math.erfc, otypes=[float])

#: BrIC critical angular velocities about x, y, z -- Takhounts et al. (2013),
#: 50th-percentile values. Expressed in **rad/ms** (kg-mm-ms system) to match
#: the angular velocity read from a binout; the literature rad/s values are
#: ``(66.25, 56.45, 42.87)`` (i.e. these x1000).
BRIC_CRITICAL = (0.06625, 0.05645, 0.04287)

#: DAMAGE lumped-mass model, Euro NCAP TB 035 section 2.1.5 (after Gabler,
#: Crandall and Panzer, 2019). **SI throughout** -- the model is defined in
#: kg / N / m / s and none of it scales with the deck's unit system, so the
#: angular acceleration driving it is converted to rad/s^2 first.
#:
#: Mass per axis, kg. Unity, which is what makes the stiffnesses read as
#: squared natural frequencies.
DAMAGE_MASS = 1.0
#: Spring rates ``(kxx, kyy, kzz, kxy, kyz, kxz)`` in N/m. The off-diagonal
#: pair is the coupling between axes: only x-z is non-zero, which is why a
#: pure-y pulse stays on y and a pure-x pulse does not.
DAMAGE_STIFFNESS = (32142.0, 23493.0, 16935.0, 0.0, 0.0, 1636.3)
#: Damping is proportional to stiffness, ``[c] = a1 * [k]``; *a1* in seconds
#: (TB 035 gives 5.9148 ms). Stiffness-proportional damping is
#: ``zeta_i = a1 * omega_i / 2``, so it rises with mode frequency rather than
#: being equal across them: 40%, 45% and 55% of critical on the model's three
#: modes (21.6, 24.4, 29.3 Hz). Well damped throughout, which is what makes the
#: integration undemanding.
DAMAGE_A1 = 5.9148e-3
#: Scale factor from peak displacement magnitude to the criterion, 1/m.
DAMAGE_BETA = 2.9903
#: AIS2+ risk curve, ``(D, c, exp_a, inv_b)`` -- TB 035 section 2.3.
DAMAGE_RISK_AIS2 = (0.957, 0.017, 0.459, 3.875)
#: Euro NCAP head-assessment modifier: ``(threshold, points)``, worst first.
DAMAGE_MODIFIER = ((0.47, -2), (0.42, -1))
#: Euro NCAP's calculation window (TB 035 section 2.4): from T0 to at most this
#: many **milliseconds**, cut short by a secondary head contact.
DAMAGE_WINDOW_MS = 200.0
#: THOR head mass (kg) and the external-force limit (N) that ends the window.
DAMAGE_HEAD_MASS = 4.2
DAMAGE_CONTACT_FORCE = -500.0

logger = logging.getLogger(__name__)


@dataclass
class UnitSystem:
    """Consistent unit system for LS-DYNA result extraction.

    Captures the unit-specific conversion factors needed by the injury criteria
    that have absolute reference values in SI units (HIC, BrIC). Strain-based
    criteria (CSDM, MPS, RibFx) and force/moment criteria (SecForc, TibiaIndex)
    are dimensionally self-consistent and not affected by this choice.

    Attributes
    ----------
    name : str
        Human-readable label (e.g. ``"kg-mm-ms"``).
    g : float
        One *g* in model acceleration units (length / time²).
    time_unit : float
        Seconds per model time unit (used for HIC window scaling and the
        optional CFC filter). ``1e-3`` for ms, ``1.0`` for s.
    hic_window : float
        Default HIC15 window duration in model time units.
    bric_critical : tuple of float
        Critical angular velocities (x, y, z) in model angular-velocity units
        (rad / model-time-unit) for BrIC normalisation; see :data:`BRIC_CRITICAL`.
    power_unit : float
        W/m³ per model unit of virtual power density (stress x strain rate), used
        to report PVP in SI alongside the model-unit value. kg-mm-ms gives stress
        in GPa and rate in 1/ms, so ``1e9 Pa / 1e-3 s = 1e12``; t-mm-s gives MPa
        and 1/s, so ``1e6``.
    force_unit : float
        Newtons per model force unit. Force is mass x length / time², so
        kg-mm-ms gives ``kg·mm/ms² = kN`` (``1e3``) and t-mm-s gives
        ``t·mm/s² = N`` (``1.0``). Needed wherever a criterion is compared
        against a force stated in SI -- the Tibia Index's critical values are
        published in kN, and 35.9 of them is ``35.9`` in one system and
        ``35900`` in the other.
    moment_unit : float
        Newton-metres per model moment unit: ``kN·mm = N·m`` (``1.0``) for
        kg-mm-ms and ``N·mm`` (``1e-3``) for t-mm-s. The companion of
        ``force_unit``, for the same reason.
    """

    name: str
    g: float
    time_unit: float
    hic_window: float
    bric_critical: tuple
    power_unit: float = 1.0
    force_unit: float = 1.0
    moment_unit: float = 1.0


#: kg-mm-ms consistent unit system (LS-DYNA HBM standard).
#: Time in ms, acceleration in mm/ms², angular velocity in rad/ms.
KG_MM_MS = UnitSystem(
    name="kg-mm-ms",
    g=9.81e-3,
    time_unit=1e-3,
    hic_window=15.0,
    bric_critical=BRIC_CRITICAL,
    power_unit=1e12,        # GPa/ms -> W/m³
    force_unit=1e3,         # kg·mm/ms² = kN -> N
    moment_unit=1.0,        # kN·mm = N·m
)

#: t-mm-s consistent unit system (alternative LS-DYNA configuration).
#: Time in s, acceleration in mm/s², angular velocity in rad/s.
T_MM_S = UnitSystem(
    name="t-mm-s",
    g=9810.0,
    time_unit=1.0,
    hic_window=0.015,
    bric_critical=(66.25, 56.45, 42.87),
    power_unit=1e6,         # MPa/s -> W/m³
    force_unit=1.0,         # t·mm/s² = N
    moment_unit=1e-3,       # N·mm -> N·m
)


@dataclass
class HicResult:
    """Result of a :func:`hic` evaluation.

    Attributes
    ----------
    value : float
        The HIC value.
    t1, t2 : float
        Start and end times of the maximising interval.
    time, accel : numpy.ndarray, optional
        Time vector and resultant acceleration the HIC was computed from. The
        pure :func:`hic` leaves these unset; the extractor attaches them so the
        curve can be plotted from the result without re-reading the binout.
    g : float, optional
        Value of one *g* in the acceleration units (to scale the plot to *g*).
    """

    value: float
    t1: float
    t2: float
    time: np.ndarray | None = None
    accel: np.ndarray | None = None
    g: float | None = None


@dataclass
class BricResult:
    """Result of a BrIC evaluation (see :meth:`.InjuryExtractor.bric`).

    Carries the value alongside the provenance and the angular-velocity time
    histories, so it can be inspected or plotted without re-reading the binout.
    Built by the extractor (the pure :func:`bric` returns the bare float).

    Attributes
    ----------
    value : float
        The BrIC value.
    peak : tuple of float
        Peak absolute angular velocity about x, y, z.
    critical : tuple of float
        Critical angular velocities used to normalise (see :data:`BRIC_CRITICAL`).
    time : numpy.ndarray, optional
        Time vector for the angular-velocity histories.
    omega : tuple of numpy.ndarray, optional
        The (possibly CFC-filtered) angular-velocity histories about x, y, z.
    """

    value: float
    peak: tuple[float, float, float]
    critical: tuple[float, float, float]
    time: np.ndarray | None = None
    omega: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass
class DamageResult:
    """Result of a :func:`damage` evaluation.

    Attributes
    ----------
    value : float
        DAMAGE, dimensionless.
    t_peak : float
        Time of the peak displacement magnitude, in the input's time units.
    risk_ais2 : float
        Probability of an AIS2+ brain injury (:func:`damage_risk`).
    modifier : int
        Euro NCAP's head-assessment point modifier for this value
        (:func:`damage_modifier`): ``0``, ``-1`` or ``-2``.
    window : tuple of float or None
        The interval actually evaluated, when one was applied.
    window_basis : str or None
        How the window was found: ``"given"`` (the caller's), ``"euroncap
        200 ms"``, ``"euroncap contact"`` or ``"euroncap run end"`` (Euro NCAP's,
        ended by the time limit, a secondary head contact or the end of the run),
        or ``"euroncap neck force end"`` -- an incomplete window, cut where the
        neck force channel ended; ``None`` without a window.
    time : numpy.ndarray, optional
        Time vector the response was computed on.
    displacement : numpy.ndarray, optional
        The ``(n, 3)`` relative displacement history the criterion is the peak
        magnitude of -- the model's whole answer, not just its maximum.
    magnitude : numpy.ndarray, optional
        ``|delta(t)|`` scaled by beta, so its peak *is* the criterion and the
        curve can be read against the 0.42 / 0.47 thresholds directly.
    alpha : numpy.ndarray, optional
        The ``(n, 3)`` angular acceleration in rad/s^2 that drove the model.
    """

    value: float
    t_peak: float
    risk_ais2: float
    modifier: int
    window: tuple[float, float] | None = None
    window_basis: str | None = None
    time: np.ndarray | None = None
    displacement: np.ndarray | None = None
    magnitude: np.ndarray | None = None
    alpha: np.ndarray | None = None


@dataclass
class CsdmResult:
    """Result of a CSDM evaluation (see :meth:`.InjuryExtractor.csdm`).

    Carries the final fraction alongside the total brain volume and the
    cumulative damaged-volume / fraction histories, so the curve can be plotted
    without re-reading the strains. Built by the extractor (the pure
    :func:`csdm` returns the bare fraction).

    Attributes
    ----------
    value : float
        CSDM at the final state (the peak-over-time damaged-volume fraction).
    threshold : float
        Maximum-principal-strain threshold used.
    total_volume : float
        Total volume of the selected brain elements.
    n_elements : int
        Number of brain elements.
    time : numpy.ndarray, optional
        Time vector for the histories.
    damaged_volume : numpy.ndarray, optional
        Cumulative damaged volume per state (see :func:`csdm_history`).
    fraction : numpy.ndarray, optional
        Cumulative damaged-volume fraction per state.
    peak_per_element : numpy.ndarray, optional
        Peak-over-time max principal strain per element, in ``element_ids``
        order.
    element_ids : list, optional
        The elements the criterion was measured over.
    n_unmeasured : int
        Elements without a finite strain in *any* state (deleted from the start,
        or never written): counted as undamaged while their volume stays in
        :attr:`total_volume`, so they can only pull the fraction down. Nonzero
        means the value is a lower bound for the elements that were measured.
    damaged_state : numpy.ndarray, optional
        Index of the first state at which each element counts as damaged,
        ``-1`` for one that never does. Damage is cumulative, so this is the
        whole per-element history in one ``(n_elem,)`` array: element *i* is
        damaged at state *s* exactly when ``0 <= damaged_state[i] <= s``.
        Keeping the crossing state rather than the full ``(n_states, n_elem)``
        running peak is what makes that history small enough to carry.
    """

    value: float
    threshold: float
    total_volume: float
    n_elements: int
    time: np.ndarray | None = None
    damaged_volume: np.ndarray | None = None
    fraction: np.ndarray | None = None
    peak_per_element: np.ndarray | None = None
    element_ids: list | None = None
    damaged_state: np.ndarray | None = None
    n_unmeasured: int = 0


@dataclass
class MpsResult:
    """Result of an MPS criterion evaluation (see :meth:`.InjuryExtractor.mps`).

    Attributes
    ----------
    value : float
        MPS criterion value: the ``mps_filter``-reduced peak first principal
        strain over all selected elements and time states.
    mps_filter : str
        The filter applied: ``"none"`` (the element-wise maximum), ``"mps95"``
        (95th percentile) or ``"mps98"`` (98th percentile). Percentile filters
        damp single-element outliers / mesh sensitivity.
    threshold : float or None
        Comparison threshold (if given). The criterion *passes* when
        ``value <= threshold``.
    n_elements : int
        Number of selected elements.
    time : numpy.ndarray, optional
        Time vector for ``history``.
    peak_per_element : numpy.ndarray, optional
        Per-element peak-over-time maximum principal strain, shape ``(n_elem,)``.
        The ``mps_filter`` is applied to this array to produce ``value``.
    history : numpy.ndarray, optional
        Running maximum MPS over time (per-state max over elements, accumulated),
        shape ``(n_states,)``; its final value equals the unfiltered (``"none"``)
        MPS. Used for plotting.
    n_unmeasured : int
        Of :attr:`n_elements`, those without a finite strain in *any* state
        (deleted from the start, or never written). They are left out of the
        reduction, so :attr:`value` is over ``n_elements - n_unmeasured``.
    """

    value: float
    mps_filter: str
    threshold: float | None
    n_elements: int
    time: np.ndarray | None = None
    peak_per_element: np.ndarray | None = None
    history: np.ndarray | None = None
    element_ids: list | None = None
    n_unmeasured: int = 0


@dataclass
class PvpResult:
    """Result of a PVP evaluation (see :meth:`.InjuryExtractor.pvp`).

    Attributes
    ----------
    value : float
        Peak Virtual Power in **model units** (stress x strain rate, e.g. GPa/ms
        in kg-mm-ms): the ``mps_filter``-reduced peak virtual power density over
        all selected elements and time states. Use :attr:`value_si` to compare
        against a literature threshold in W/m³.
    variant : str
        The formulation used: ``"tensor"`` (the full σ:ε̇ contraction) or
        ``"principal"`` (σ₁·ε̇₁); see :func:`virtual_power`. Fixed when the
        stresses and strains are read -- it decides what is reduced -- so unlike
        ``threshold`` / ``mps_filter`` it cannot be changed on a prepared cache.
    mps_filter : str
        The element-peak reduction applied: ``"none"`` (the maximum), ``"mps95"``
        or ``"mps98"`` (95th / 98th percentile). Percentile filters damp a single
        distorted element dominating the value.
    threshold : float or None
        Comparison threshold in model units (if given). The criterion *passes*
        when ``value <= threshold``.
    n_elements : int
        Number of selected elements.
    power_unit : float
        W/m³ per model power-density unit (:attr:`UnitSystem.power_unit`).
    time : numpy.ndarray, optional
        Time vector for ``history``.
    peak_per_element : numpy.ndarray, optional
        Per-element peak-over-time virtual power, shape ``(n_elem,)``. The
        ``mps_filter`` is applied to this array to produce ``value``.
    history : numpy.ndarray, optional
        Running maximum virtual power over time, shape ``(n_states,)``; its final
        value equals the unfiltered (``"none"``) PVP. Used for plotting.
    n_unmeasured : int
        Of :attr:`n_elements`, those without a finite power in *any* state; left
        out of the reduction, as for :class:`MpsResult`.
    """

    value: float
    variant: str
    mps_filter: str
    threshold: float | None
    n_elements: int
    power_unit: float = 1.0
    time: np.ndarray | None = None
    peak_per_element: np.ndarray | None = None
    history: np.ndarray | None = None
    element_ids: list | None = None
    n_unmeasured: int = 0

    @property
    def value_si(self) -> float:
        """The PVP in W/m³ (``value`` x :attr:`power_unit`)."""
        return self.value * self.power_unit


@dataclass
class SecforcResult:
    """Result of a cross-section force/moment evaluation (see :meth:`.InjuryExtractor.secforc`).

    Attributes
    ----------
    section_id : int
        Cross-section identifier (as written to ``secforc/ids``).
    peak_resultant_force : float
        Peak resultant force magnitude ``sqrt(Fx^2+Fy^2+Fz^2)`` over all states.
    peak_resultant_moment : float
        Peak resultant moment magnitude ``sqrt(Mx^2+My^2+Mz^2)`` over all states.
    peak_forces : numpy.ndarray, shape (3,)
        Peak absolute value of each force component ``[Fx, Fy, Fz]`` over time.
    peak_moments : numpy.ndarray, shape (3,)
        Peak absolute value of each moment component ``[Mx, My, Mz]`` over time.
    force_limit : float or None
        Limit on the peak resultant force; the criterion *passes* when
        ``peak_resultant_force <= force_limit``.
    moment_limit : float or None
        Limit on the peak resultant moment.
    time : numpy.ndarray, optional
        Time vector for the histories.
    force : numpy.ndarray, optional
        Force component histories, shape ``(n_states, 3)``.
    moment : numpy.ndarray, optional
        Moment component histories, shape ``(n_states, 3)``.
    cfc : int or None
        CFC class the channels were filtered at before the peaks were taken, or
        ``None`` for raw channels. Carried because a peak cross-section load is
        not comparable to a limit -- or to another run -- without it.
    """

    section_id: int
    peak_resultant_force: float
    peak_resultant_moment: float
    peak_forces: np.ndarray
    peak_moments: np.ndarray
    force_limit: float | None = None
    moment_limit: float | None = None
    time: np.ndarray | None = None
    force: np.ndarray | None = None
    moment: np.ndarray | None = None
    cfc: int | None = None

    @property
    def force_passed(self) -> bool | None:
        """``True`` if peak resultant force ≤ ``force_limit``, ``None`` if no limit set."""
        if self.force_limit is None:
            return None
        return bool(self.peak_resultant_force <= self.force_limit)

    @property
    def moment_passed(self) -> bool | None:
        """``True`` if peak resultant moment ≤ ``moment_limit``, ``None`` if no limit set."""
        if self.moment_limit is None:
            return None
        return bool(self.peak_resultant_moment <= self.moment_limit)

    @property
    def passed(self) -> bool | None:
        """``True`` if all given limits are satisfied, ``None`` if no limits were set."""
        checks = [r for r in (self.force_passed, self.moment_passed) if r is not None]
        return all(checks) if checks else None


class TibiaFilterWarning(UserWarning):
    """A Tibia Index was evaluated on unfiltered cross-section loads.

    The criterion is defined on CFC 600 channels (SAE J211, and FMVSS 208 behind
    it). A cross-section force is a sum of element forces, so it arrives carrying
    the ringing of the mesh it was summed over, and the Tibia Index is a peak
    over states -- the one reduction that keeps all of it. An unfiltered index is
    therefore not a conservative reading of the same quantity, it is a different
    one, and it reads high by however much the section rings.

    Unfiltered stays the *default* (nothing here filters unless asked), so the
    warning is how the number says which of the two it is. Silence it, for a
    deliberate look at the raw channels, with::

        warnings.filterwarnings("ignore", category=TibiaFilterWarning)

    See :meth:`.InjuryExtractor.tibia_index`.
    """


@dataclass
class TibiaIndexResult:
    """Result of a Tibia Index evaluation (see :meth:`.InjuryExtractor.tibia_index`).

    The Tibia Index at each time state is::

        TI(t) = |F_axial(t)| / Fc + M_bending(t) / Mc

    where ``M_bending(t) = sqrt(M_a(t)^2 + M_b(t)^2)`` is the resultant of the
    two bending moment components (excluding torsion). The criterion value is the
    peak of TI over all time states; the criterion *passes* when ``value <= 1.0``.

    Attributes
    ----------
    section_id : int
        Cross-section identifier.
    value : float
        Peak Tibia Index over all time states.
    force_critical : float
        Critical (limit) axial force ``Fc`` used to normalise.
    moment_critical : float
        Critical (limit) bending moment ``Mc`` used to normalise.
    peak_axial_force : float
        Peak absolute axial force ``|F_axial|`` over time.
    peak_bending_moment : float
        Peak resultant bending moment over time.
    time : numpy.ndarray, optional
        Time vector for ``history``.
    history : numpy.ndarray, optional
        Tibia Index per state, shape ``(n_states,)``; its maximum equals ``value``.
    cfc : int or None
        CFC class the cross-section loads were filtered at, or ``None`` for raw
        channels. The criterion is defined on CFC 600; a value carrying anything
        else -- ``None`` included -- is not the Tibia Index as specified, which
        is why the number says which it is.
    """

    section_id: int
    value: float
    force_critical: float
    moment_critical: float
    peak_axial_force: float
    peak_bending_moment: float
    time: np.ndarray | None = None
    history: np.ndarray | None = None
    cfc: int | None = None

    @property
    def passed(self) -> bool:
        """``True`` when ``value <= 1.0``."""
        return bool(self.value <= 1.0)


#: The measuring points of a four-point chest, in the order they are asked for
#: and reported: THOR's IR-TRACC layout, upper pair over lower pair.
CHEST_POINTS_4 = ("upper left", "upper right", "lower left", "lower right")

#: The one measuring point of a single-point chest (Hybrid III style).
CHEST_POINTS_1 = ("sternum",)

#: CFC class chest deflection is defined on (SAE J211, and FMVSS 208 / UN R94
#: behind it). The deflection is a displacement, so CFC 180 rather than the
#: 1000 an acceleration takes.
CHEST_DEFLECTION_CFC = 180


@dataclass
class ChestDeflectionResult:
    """Result of a chest-deflection evaluation (see :meth:`.InjuryExtractor.chest_deflection`).

    Each measuring point is a pair of nodes -- one on the anterior chest wall
    (sternum or rib), one on the spine at the same level -- and its deflection
    is how much shorter the distance between them got::

        D(t) = |x_chest(0) - x_spine(0)| - |x_chest(t) - x_spine(t)|

    so compression is positive. The distance is invariant under any rigid
    motion of the thorax, which is why it is measured rather than one
    coordinate: an occupant that rotates in the seat moves both nodes, and a
    global axis stops pointing through the chest. What it does not see is a
    rib moving *sideways* relative to the spine at constant distance -- the
    length change of the IR-TRACC, not its angle.

    Attributes
    ----------
    value : float
        Peak deflection over every point and state (model length units) -- the
        single-point deflection, or Dmax over four points.
    labels : tuple of str
        Name of each measuring point, in column order.
    chest_nodes, spine_nodes : tuple of int
        The node pair of each point (model ids).
    peak : numpy.ndarray, shape (n_points,)
        Peak deflection of each point.
    peak_time : numpy.ndarray, shape (n_points,)
        When each point reached its peak.
    initial_length : numpy.ndarray, shape (n_points,)
        Chest-to-spine distance of each point at the first state.
    limit : float or None
        Limit on ``value``; the criterion *passes* when ``value <= limit``.
    time : numpy.ndarray, optional
        Time vector for ``deflection``.
    deflection : numpy.ndarray, optional
        Deflection histories, shape ``(n_states, n_points)``.
    cfc : int or None
        CFC class the deflection was filtered at, or ``None`` for raw. The
        criterion is defined on CFC 180, and a peak of an unfiltered
        displacement keeps whatever the two nodes ring at.
    """

    value: float
    labels: tuple
    chest_nodes: tuple
    spine_nodes: tuple
    peak: np.ndarray
    peak_time: np.ndarray
    initial_length: np.ndarray
    limit: float | None = None
    time: np.ndarray | None = None
    deflection: np.ndarray | None = None
    cfc: int | None = None

    @property
    def n_points(self) -> int:
        return len(self.labels)

    @property
    def worst(self) -> int:
        """Column of the point that set :attr:`value`."""
        return int(np.argmax(self.peak))

    @property
    def worst_label(self) -> str:
        return str(self.labels[self.worst])

    @property
    def ratio(self) -> float:
        """:attr:`value` as a fraction of that point's initial chest depth.

        The deflection a dummy limit is stated in is absolute (mm), but chests
        differ in depth -- an F05's is shallower than an M95's -- and the
        compression ratio is what the older thoracic criteria (and VC) use.
        """
        depth = float(self.initial_length[self.worst])
        return float(self.value / depth) if depth > 0.0 else float("nan")

    @property
    def passed(self) -> bool | None:
        """``True`` if ``value <= limit``, ``None`` if no limit was set."""
        if self.limit is None:
            return None
        return bool(self.value <= self.limit)


def chest_deflection(chest_xyz, spine_xyz) -> tuple[np.ndarray, np.ndarray]:
    """Deflection histories of chest-to-spine node pairs.

    Parameters
    ----------
    chest_xyz, spine_xyz : array_like, shape (n_states, n_points, 3)
        Positions of each point's chest node and spine node over time.

    Returns
    -------
    (deflection, initial_length)
        ``deflection`` of shape ``(n_states, n_points)``, compression positive
        (see :class:`ChestDeflectionResult`), and the ``(n_points,)``
        chest-to-spine distance at the first state it is measured from.

    Examples
    --------
    >>> chest = [[[100.0, 0, 0]], [[80.0, 0, 0]]]
    >>> spine = [[[0.0, 0, 0]], [[0.0, 0, 0]]]
    >>> d, length = chest_deflection(chest, spine)
    >>> d[:, 0].tolist(), length.tolist()
    ([0.0, 20.0], [100.0])
    """
    chest = np.asarray(chest_xyz, dtype=float)
    spine = np.asarray(spine_xyz, dtype=float)
    if chest.shape != spine.shape or chest.ndim != 3 or chest.shape[-1] != 3:
        raise ValueError(
            f"chest and spine positions must both be (n_states, n_points, 3); "
            f"got {chest.shape} and {spine.shape}")
    if chest.shape[0] == 0:
        raise ValueError("no states to measure a deflection over")
    length = np.linalg.norm(chest - spine, axis=-1)          # (n_states, n_points)
    initial = length[0].copy()
    if np.any(initial <= 0.0):
        bad = [int(i) for i in np.nonzero(initial <= 0.0)[0]]
        raise ValueError(f"point(s) {bad}: the chest and spine node coincide, "
                         f"so there is no distance to shorten")
    return initial[None, :] - length, initial


#: What a node's history can be read as: the three ``nodout`` quantities of a
#: translation (see :meth:`.InjuryExtractor.nodal_history`).
NODAL_QUANTITIES = ("displacement", "velocity", "acceleration")

#: The components a nodal history is reported in: the three global axes, and
#: the resultant formed from them.
NODAL_COMPONENTS = ("x", "y", "z", "resultant")


@dataclass
class NodalHistoryResult:
    """A node's displacement, velocity or acceleration over time (see
    :meth:`.InjuryExtractor.nodal_history`).

    Not a criterion: there is no published limit to hold it to. It is the
    channel itself -- a head's acceleration, a pelvis' excursion -- for a
    curve to be compared against, or a peak to be read off.

    Attributes
    ----------
    node : int
        The node (model id).
    quantity : str
        One of :data:`NODAL_QUANTITIES`.
    components : tuple of str
        The components held, in column order -- each one of
        :data:`NODAL_COMPONENTS`.
    peak : numpy.ndarray, shape (n_components,)
        Each component's value of largest magnitude, *with its sign*: a node
        that moves 40 mm backwards peaks at -40, not at 40. The resultant is
        never negative.
    peak_time : numpy.ndarray, shape (n_components,)
        When each component reached it.
    time : numpy.ndarray, optional
        Time vector for ``history``.
    history : numpy.ndarray, optional
        The histories, shape ``(n_states, n_components)``.
    cfc : int or None
        CFC class the components were filtered at, or ``None`` for raw. The
        resultant is formed from the filtered components (SAE J211's order),
        not filtered after it.
    """

    node: int
    quantity: str
    components: tuple
    peak: np.ndarray
    peak_time: np.ndarray
    time: np.ndarray | None = None
    history: np.ndarray | None = None
    cfc: int | None = None

    @property
    def worst(self) -> int:
        """Column of the component with the largest peak magnitude."""
        return int(np.argmax(np.abs(self.peak)))

    @property
    def worst_label(self) -> str:
        return str(self.components[self.worst])

    @property
    def value(self) -> float:
        """The largest peak magnitude over the components held."""
        return float(np.abs(self.peak).max())

    def select(self, components) -> NodalHistoryResult:
        """The same history, holding *components* only, in that order.

        For a caller that read every component once and is asked for some of
        them: what is held is the read, and choosing among it reads nothing.
        """
        names = tuple(str(c) for c in components)
        missing = [c for c in names if c not in self.components]
        if missing or not names:
            raise ValueError(f"components {missing or '()'} are not among "
                             f"{self.components}")
        columns = [self.components.index(c) for c in names]
        history = (None if self.history is None
                   else np.asarray(self.history)[:, columns])
        return NodalHistoryResult(
            node=self.node, quantity=self.quantity, components=names,
            peak=np.asarray(self.peak)[columns],
            peak_time=np.asarray(self.peak_time)[columns], time=self.time,
            history=history, cfc=self.cfc)


def signed_peaks(time, history) -> tuple[np.ndarray, np.ndarray]:
    """Each column's value of largest magnitude, with its sign, and when.

    Parameters
    ----------
    time : array_like, shape (n_states,)
    history : array_like, shape (n_states, n_columns)

    Examples
    --------
    >>> peak, at = signed_peaks([0.0, 1.0, 2.0], [[0.0, 1.0], [-3.0, 2.0], [1.0, 0.5]])
    >>> peak.tolist(), at.tolist()
    ([-3.0, 2.0], [1.0, 1.0])
    """
    values = np.asarray(history, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"expected a non-empty (n_states, n_columns) history, "
                         f"got shape {values.shape}")
    rows = np.argmax(np.abs(values), axis=0)
    columns = np.arange(values.shape[1])
    return values[rows, columns], np.asarray(time, dtype=float)[rows]


#: Tolerance of :func:`check_uniform_time`, as a fraction of the mean step.
#: Deliberately loose. LS-DYNA writes a database entry at the first solver step
#: at or after each output interval, so the interval it actually writes jitters
#: by up to one timestep -- a fraction of a percent on a finely stepped HBM, but
#: tens of percent when the output interval is only a few steps long. Rejecting
#: that would reject most real binouts. What this is pointed at is the interval
#: *changing*: a second ``*DATABASE_BINARY`` interval, or two runs concatenated,
#: which moves the step by a factor rather than by a step.
UNIFORM_TIME_RTOL = 0.5


def check_monotonic_time(time, *, what: str = "time") -> np.ndarray:
    """Return ``time`` as a float array, having checked that it strictly increases.

    Criteria that index or differentiate against time presume it rises: HIC
    locates its window with a binary search (:func:`numpy.searchsorted`), the
    strain rate differentiates against it, DAMAGE integrates over it. A binout
    where it does not is not exotic -- restarts are concatenated into one file,
    so a run continued from a dump re-emits the states between that dump and the
    point it had stopped, and the channel arrives with time stepping backwards in
    the middle of it.

    Nothing about that is loud. A binary search over an unsorted vector returns
    an index, so the window is simply the wrong length; a repeated instant
    divides by zero and poisons one interval with a NaN, and a NaN loses every
    comparison it takes part in, so it is dropped rather than propagated. The
    criterion still returns a number in both cases, which is why this is a hard
    error and not a warning.

    Parameters
    ----------
    time : array_like
        The time vector to check.
    what : str
        What to call it in the error message.

    Returns
    -------
    numpy.ndarray
        ``time`` as a 1-D float array.

    Raises
    ------
    ValueError
        If ``time`` is not 1-D, is not all finite, or does not strictly increase.

    Examples
    --------
    >>> check_monotonic_time([0.0, 1.0, 2.0])
    array([0., 1., 2.])
    >>> try:
    ...     check_monotonic_time([0.0, 2.0, 1.0])
    ... except ValueError as exc:
    ...     print(str(exc).split(":")[0])
    time must be strictly increasing
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1:
        raise ValueError(f"{what} must be a 1-D array, got {time.ndim}-D")
    if time.size < 2:
        return time
    if not np.all(np.isfinite(time)):
        raise ValueError(f"{what} must be all finite")
    steps = np.diff(time)
    bad = np.flatnonzero(steps <= 0.0)
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{what} must be strictly increasing: it steps back at index "
            f"{i + 1} ({time[i]:g} -> {time[i + 1]:g}), at {bad.size} "
            f"place(s) in all. Concatenated restarts are the usual cause -- a "
            f"run continued from a dump re-emits the states it had already "
            f"written, so the overlap has to be dropped before the channel is "
            f"rated."
        )
    return time


def check_uniform_time(time, *, what: str = "time",
                       rtol: float = UNIFORM_TIME_RTOL) -> np.ndarray:
    """Return ``time`` as a float array, having checked it is uniformly sampled.

    Strictly increasing first (:func:`check_monotonic_time`), then evenly
    stepped. What needs this is anything that reduces the vector to a single
    ``dt`` -- the CFC filter's coefficients are derived from one sample interval,
    and a mean step taken over a record whose rate changed halfway is not the
    rate of either half, so the cutoff it tunes to is a frequency neither part of
    the signal was sampled at.

    ``rtol`` is a fraction of the mean step and defaults to
    :data:`UNIFORM_TIME_RTOL`; see there for why it is loose.

    Raises
    ------
    ValueError
        If ``time`` does not strictly increase, or its step varies by more than
        ``rtol`` of the mean.

    Examples
    --------
    >>> check_uniform_time([0.0, 1.0, 2.0, 3.0])
    array([0., 1., 2., 3.])
    >>> try:
    ...     check_uniform_time([0.0, 1.0, 2.0, 9.0])
    ... except ValueError as exc:
    ...     print(str(exc).split(":")[0])
    time is not uniformly sampled
    """
    time = check_monotonic_time(time, what=what)
    if time.size < 3:
        return time
    steps = np.diff(time)
    lo, hi, mean = float(steps.min()), float(steps.max()), float(steps.mean())
    if hi - lo > rtol * mean:
        raise ValueError(
            f"{what} is not uniformly sampled: the step ranges over "
            f"[{lo:g}, {hi:g}] about a mean of {mean:g}, a spread of "
            f"{(hi - lo) / mean:.0%} (tolerance {rtol:.0%}). A changed output "
            f"interval or two runs concatenated is the usual cause; resample "
            f"onto one grid, or rate the parts separately."
        )
    return time


def resultant(ax, ay, az) -> np.ndarray:
    """Resultant (Euclidean norm) of three component signals.

    Examples
    --------
    >>> float(resultant(3.0, 4.0, 0.0))
    5.0
    """
    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)
    az = np.asarray(az, dtype=float)
    return np.sqrt(ax * ax + ay * ay + az * az)


#: How far below zero a HIC acceleration may sit and still be read as filter
#: undershoot rather than as the wrong channel, as a fraction of the record's
#: peak. Zero-phase filtering a genuine resultant can ring slightly negative at a
#: sharp edge; that is real, and far smaller than this.
HIC_ACCEL_RTOL = 1e-6


def _check_hic_accel(accel: np.ndarray) -> np.ndarray:
    """Validate a HIC acceleration record, clipping negligible undershoot.

    HIC is defined on the *resultant* acceleration, which cannot be negative --
    and the criterion has no way to say so on its own. ``abar ** 2.5`` of a
    negative mean is a NaN, and a NaN loses every comparison in the window search
    below, so a signed channel is not rejected there: the intervals that happen
    to average positive still compete, and the result is the HIC of those, which
    is a smaller number and an entirely plausible-looking one. A NaN anywhere in
    the record does the same thing through the cumulative integral, except that
    it takes every interval after it with it.

    Two mistakes produce a negative record, and both are worth naming: a single
    signed axis passed where the resultant belongs, and a resultant that was
    CFC-filtered as one signal instead of per component (SAE J211 filters the
    components and forms the resultant from them -- see
    :meth:`.InjuryExtractor._resultant_accel`).

    Undershoot from filtering a true resultant is real but tiny, so anything
    within :data:`HIC_ACCEL_RTOL` of zero is taken as that and clipped to zero,
    which is the value it stands for. Anything further is an error.
    """
    if not np.all(np.isfinite(accel)):
        bad = int(np.count_nonzero(~np.isfinite(accel)))
        raise ValueError(
            f"accel must be all finite: {bad} of {accel.size} value(s) are not. "
            f"A non-finite sample silently removes every window that contains "
            f"it from the HIC search rather than failing."
        )
    smallest = float(accel.min(initial=0.0))
    if smallest >= 0.0:
        return accel
    peak = float(np.max(np.abs(accel)))
    if smallest < -HIC_ACCEL_RTOL * peak:
        raise ValueError(
            f"accel must be the non-negative resultant acceleration, but it "
            f"reaches {smallest:g} ({abs(smallest) / peak:.1%} of the peak "
            f"{peak:g}). HIC of a negative mean is undefined and would be "
            f"dropped from the search rather than reported, giving a plausible "
            f"but too-small value. Pass the resultant of the three components "
            f"(criteria.resultant), and CFC-filter the components before the "
            f"resultant is formed, not after (SAE J211)."
        )
    return np.maximum(accel, 0.0)


def hic(time, accel, window: float = 15.0, g: float = 9.81e-3,
        time_unit: float = 1e-3) -> HicResult:
    """Head Injury Criterion over a sliding time window.

    HIC is the maximum over all intervals ``[t1, t2]`` with ``t2 - t1 <= window``
    of ``(t2 - t1) * abar ** 2.5``, where ``abar`` is the mean resultant
    acceleration over the interval expressed in *g*.

    The intervals searched run from sample to sample and, at the full window
    length, from a sample to a point between two samples (or back from one):
    the record is taken as linear between its samples, so the integral to such a
    point is exact and a coarse record is not rated over shorter windows than it
    has. An interval with both ends between samples is not searched; for records
    sampled as finely as the standard asks (10 kHz and more) that difference is
    negligible.

    Defaults are for the **kg-mm-ms** system (time in ms, ``g`` in mm/ms^2).

    Parameters
    ----------
    time : array_like
        Monotonically increasing time vector.
    accel : array_like
        Resultant head acceleration in model units. Must be non-negative and
        finite -- it is the resultant, and a signed or gappy channel is rejected
        rather than quietly dropped from the search (see :func:`_check_hic_accel`).
    window : float
        Maximum interval length in the same unit as ``time``; ``15`` -> HIC15,
        ``36`` -> HIC36 (ms).
    g : float
        Value of one *g* in the model's acceleration units (default
        ``9.81e-3`` = mm/ms^2; mm-s decks pass ``g=9810``, SI ``g=9.81``).
    time_unit : float
        Duration of one ``time`` unit in **seconds** (``1e-3`` for ms, ``1.0``
        for s). HIC's leading ``(t2 - t1)`` factor is defined in seconds, so this
        rescales it; the acceleration ratio is already unit-independent.

    Returns
    -------
    HicResult
        The HIC value and the maximising ``(t1, t2)`` interval (in ``time``'s
        unit).

    Raises
    ------
    ValueError
        If ``time`` does not strictly increase (:func:`check_monotonic_time` --
        concatenated restarts), or ``accel`` is not a non-negative finite
        resultant (:func:`_check_hic_accel`). Both are conditions the search
        below would otherwise absorb into a smaller HIC instead of reporting.

    Examples
    --------
    A constant resultant of one *g* over a 10 ms record (shorter than the
    window) gives ``HIC = T_seconds * 1 ** 2.5 = 0.01``:

    >>> import numpy as np
    >>> t = np.linspace(0.0, 10.0, 101)          # ms
    >>> r = hic(t, np.full_like(t, 100.0), g=100.0)   # window 15 ms, ms time unit
    >>> round(r.value, 6)
    0.01
    """
    time = np.asarray(time, dtype=float)
    accel = np.asarray(accel, dtype=float)
    if time.shape != accel.shape or time.ndim != 1:
        raise ValueError("time and accel must be 1-D arrays of equal length")
    if time.size < 2:
        return HicResult(0.0, float(time[0]) if time.size else 0.0,
                         float(time[0]) if time.size else 0.0)
    # The window is located with a binary search, which needs a rising vector.
    time = check_monotonic_time(time, what="time")
    accel = _check_hic_accel(accel)

    # Cumulative trapezoid integral J(t) = integral_0^t a dt, one pass.
    integ = np.concatenate(([0.0], np.cumsum(0.5 * (accel[1:] + accel[:-1])
                                             * np.diff(time))))

    n = time.size
    index = np.arange(n)
    # furthest end index still within the window, per start (exclusive upper bound)
    jmax = np.searchsorted(time, time + window, side="right")
    most = int((jmax - index).max()) - 1          # the most samples a window spans

    # Windows of the full length whose other end lies between two samples: from each
    # sample to sample + window, and from sample - window to each sample. The record is
    # linear between samples, so the integral up to such an end is exact; without these
    # a coarsely sampled record loses its longest windows (a constant 100 g sampled
    # every 4 ms would be rated over 12 ms, not 15).
    full, ft1, ft2 = 0.0, float(time[0]), float(time[0])
    for start, end in ((time, time + window), (time - window, time)):
        inside = (start >= time[0]) & (end <= time[-1])
        start, end = start[inside], end[inside]
        if start.size == 0:
            continue
        value = (window * time_unit) * np.power(
            np.maximum(_integral_at(time, accel, integ, end)
                       - _integral_at(time, accel, integ, start), 0.0) / window / g, 2.5)
        k = int(np.argmax(value))
        if value[k] > full * (1.0 + 1e-12):     # a tie is kept by the earlier family
            full, ft1, ft2 = float(value[k]), float(start[k]), float(end[k])

    # Sample-to-sample intervals, one offset k (end = start + k samples) at a time over
    # a slice of starts: as many numpy passes as a window holds samples, not as the
    # record has starts. Only starts that can reach the best value are searched: no
    # interval from a start is longer than the window or averages more than the
    # largest sample within it, and the longest intervals found so far are a lower
    # bound. Per start the first offset with the largest value is kept, and of the
    # starts the first: the interval a scan by start and then by end would find.
    last = jmax[:-1] - 1                           # the longest sample window per start
    dt = time[last] - time[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        abar = np.where(dt > 0, (integ[last] - integ[:-1]) / dt / g, 0.0)
    lower = max(full, float(((dt * time_unit) * np.power(abar, 2.5)).max(initial=0.0)))
    bound = (window * time_unit) * np.power(_window_peak(accel, jmax, most) / g, 2.5)
    searched = np.flatnonzero(bound[:-1] >= lower * (1.0 - 1e-9))
    best, bt1, bt2 = 0.0, float(time[0]), float(time[0])
    if searched.size:
        r0, r1 = int(searched[0]), int(searched[-1]) + 1
        start_best = np.zeros(r1 - r0)
        start_end = np.zeros(r1 - r0, dtype=np.intp)
        for k in range(1, most + 1):
            stop = min(r1, n - k)                  # starts r0 .. stop-1, ends + k
            if stop <= r0:
                break
            m = stop - r0
            dt = time[r0 + k:stop + k] - time[r0:stop]
            abar = (integ[r0 + k:stop + k] - integ[r0:stop]) / dt / g   # mean accel in g
            vals = (dt * time_unit) * (abar * abar * np.sqrt(abar))     # abar ** 2.5, s
            vals[jmax[r0:stop] <= index[r0 + k:stop + k]] = 0.0          # beyond the window
            better = vals > start_best[:m]
            np.copyto(start_best[:m], vals, where=better)
            np.copyto(start_end[:m], index[r0 + k:stop + k], where=better)
        i = int(np.argmax(start_best))
        if start_best[i] > 0.0:
            best = float(start_best[i])
            bt1, bt2 = float(time[r0 + i]), float(time[start_end[i]])
    if full > best * (1.0 + 1e-12):               # a tie is kept on the samples
        best, bt1, bt2 = full, ft1, ft2
    return HicResult(best, bt1, bt2)


def _window_peak(accel: np.ndarray, jmax: np.ndarray, most: int) -> np.ndarray:
    """Per start ``i``, at least the largest of ``accel[i:jmax[i]]`` (a bound, by blocks
    of about a quarter window: a few passes over the record, no table per sample)."""
    n = accel.size
    size = max(1, (most + 1) // 4)
    blocks = -(-n // size)
    padded = np.full(blocks * size, -np.inf)
    padded[:n] = accel
    peak = padded.reshape(blocks, size).max(axis=1)
    first = np.arange(n) // size
    final = (np.maximum(jmax, np.arange(n) + 1) - 1) // size
    out = peak[first]
    for step in range(1, int((final - first).max(initial=0)) + 1):
        np.maximum(out, peak[np.minimum(first + step, final)], out=out)
    return out


def _integral_at(time: np.ndarray, accel: np.ndarray, integ: np.ndarray,
                 at: np.ndarray) -> np.ndarray:
    """The cumulative integral *integ* of the piecewise-linear *accel* at the times *at*
    (within ``time[0] .. time[-1]``), exact between samples."""
    k = np.clip(np.searchsorted(time, at, side="right") - 1, 0, time.size - 2)
    h = time[k + 1] - time[k]
    d = at - time[k]
    return integ[k] + accel[k] * d + 0.5 * (accel[k + 1] - accel[k]) / h * d * d


def _finite_omegas(omega_x, omega_y, omega_z) -> list[np.ndarray]:
    """The three angular-velocity histories as float arrays, all finite.

    A NaN makes a peak -- and BrIC with it -- NaN, which a risk curve or a band
    then reads as no load at all: so it is refused here, naming the axis.
    """
    out = [np.asarray(w, dtype=float) for w in (omega_x, omega_y, omega_z)]
    for axis, w in zip("xyz", out, strict=True):
        if not np.all(np.isfinite(w)):
            bad = int(np.count_nonzero(~np.isfinite(w)))
            raise ValueError(
                f"angular velocity about {axis} must be all finite: {bad} of "
                f"{w.size} value(s) are not, and BrIC of it would be NaN")
    return out


def bric(omega_x, omega_y, omega_z, critical=BRIC_CRITICAL) -> float:
    """Brain Injury Criterion from peak angular velocities.

    ``BrIC = sqrt(sum_i (wmax_i / wcrit_i) ** 2)`` where ``wmax_i`` is the peak
    absolute angular velocity about axis ``i``.

    Parameters
    ----------
    omega_x, omega_y, omega_z : array_like
        Angular-velocity time histories about x, y, z (rad/ms in kg-mm-ms).
    critical : sequence of float
        Critical angular velocities about x, y, z (default :data:`BRIC_CRITICAL`).

    Raises
    ------
    ValueError
        If a history is not all finite (the message names the axis).

    Examples
    --------
    A peak about x equal to its critical value gives a single-axis BrIC of 1
    (here in rad/ms, the kg-mm-ms default):

    >>> round(bric([0.06625, 0.0], [0.0, 0.0], [0.0, 0.0]), 6)
    1.0
    """
    peaks = [np.max(np.abs(w)) for w in _finite_omegas(omega_x, omega_y, omega_z)]
    return float(np.sqrt(sum((p / c) ** 2
                            for p, c in zip(peaks, critical, strict=True))))


def bric_history(omega_x, omega_y, omega_z,
                 critical=BRIC_CRITICAL) -> np.ndarray:
    """BrIC as it builds up over the histories, one value per state.

    BrIC is a peak criterion, so it is only ever one number for a run -- but
    the peaks it is made of arrive at particular instants, and the value at
    state *k* is :func:`bric` of everything up to and including *k*. That
    series rises, never falls, and ends at the BrIC of the whole run: what it
    shows is *when* the criterion was decided, and whether it was decided by
    one event or by several on different axes.

    Parameters
    ----------
    omega_x, omega_y, omega_z : array_like
        Angular-velocity time histories about x, y, z (rad/ms in kg-mm-ms).
    critical : sequence of float
        Critical angular velocities about x, y, z (default :data:`BRIC_CRITICAL`).

    Returns
    -------
    numpy.ndarray
        Running BrIC, the same length as the histories.

    Examples
    --------
    The last value is the criterion itself, and the series never decreases:

    >>> series = bric_history([0.0, 0.06625, 0.03], [0.0] * 3, [0.0] * 3)
    >>> [round(float(v), 6) for v in series]
    [0.0, 1.0, 1.0]
    """
    running = [np.maximum.accumulate(np.abs(w))
               for w in _finite_omegas(omega_x, omega_y, omega_z)]
    squares = [(peaks / c) ** 2
               for peaks, c in zip(running, critical, strict=True)]
    return np.sqrt(sum(squares))


def damage_matrices(stiffness=DAMAGE_STIFFNESS, a1: float = DAMAGE_A1,
                    mass: float = DAMAGE_MASS):
    """The DAMAGE model's ``(M, C, K)`` matrices.

    The stiffness matrix is assembled from the six spring rates the way TB 035
    writes it: each diagonal term carries its own axis plus the couplings that
    leave it, and each off-diagonal term is minus the coupling between the two.
    That is a spring network, not a fitted matrix -- which is why it comes out
    symmetric without being made so.

    Parameters
    ----------
    stiffness : sequence of float
        ``(kxx, kyy, kzz, kxy, kyz, kxz)`` in N/m.
    a1 : float
        Stiffness-proportional damping coefficient, in seconds.
    mass : float
        Mass per axis, kg.

    Returns
    -------
    tuple of numpy.ndarray
        ``(M, C, K)``, each ``(3, 3)``.

    Examples
    --------
    >>> M, C, K = damage_matrices()
    >>> [round(float(v), 1) for v in K.diagonal()]
    [33778.3, 23493.0, 18571.3]
    >>> bool(np.allclose(K, K.T))
    True
    """
    kxx, kyy, kzz, kxy, kyz, kxz = (float(v) for v in stiffness)
    k = np.array([
        [kxx + kxy + kxz, -kxy, -kxz],
        [-kxy, kxy + kyy + kyz, -kyz],
        [-kxz, -kyz, kxz + kyz + kzz],
    ], dtype=float)
    return np.eye(3) * float(mass), float(a1) * k, k


def _newmark(time_s: np.ndarray, force: np.ndarray, m, c, k) -> np.ndarray:
    """Newmark average-acceleration solve of ``M u'' + C u' + K u = force``.

    Unconditionally stable and second-order accurate, which is the safe choice
    when the caller's sample rate is whatever the binout was written at. The
    model is well damped and its fastest mode is around 30 Hz, so at any rate a
    crash run is sampled at the integration error is far below the difference
    between two meshes.

    A non-uniform time vector is handled by rebuilding the effective stiffness
    when the step changes, rather than by resampling behind the caller's back.
    """
    n = time_s.size
    disp = np.zeros((n, 3))
    vel = np.zeros(3)
    # u = u' = 0 at t0, so the initial acceleration is whatever the force asks
    # for on its own.
    acc = np.linalg.solve(m, force[0])
    step = disp[0].copy()

    gamma, beta = 0.5, 0.25          # average acceleration
    last_dt = None
    inv_keff = b0 = b1 = b2 = b3 = b4 = b5 = None
    for i in range(1, n):
        dt = float(time_s[i] - time_s[i - 1])
        if dt <= 0.0:
            raise ValueError("time must be strictly increasing to integrate "
                             "the DAMAGE model")
        if last_dt is None or abs(dt - last_dt) > 1e-12 * max(dt, last_dt):
            # The standard Newmark constants, written out rather than folded
            # down to their gamma=1/2, beta=1/4 values: the mass term takes
            # 1/(beta*dt) and the damping term gamma/(beta*dt), and those are
            # not the same number.
            b0 = 1.0 / (beta * dt * dt)
            b1 = gamma / (beta * dt)
            b2 = 1.0 / (beta * dt)
            b3 = 1.0 / (2.0 * beta) - 1.0
            b4 = gamma / beta - 1.0
            b5 = 0.5 * dt * (gamma / beta - 2.0)
            inv_keff = np.linalg.inv(k + b0 * m + b1 * c)
            last_dt = dt
        rhs = (force[i]
               + m @ (b0 * step + b2 * vel + b3 * acc)
               + c @ (b1 * step + b4 * vel + b5 * acc))
        new = inv_keff @ rhs
        new_acc = b0 * (new - step) - b2 * vel - b3 * acc
        vel = vel + dt * ((1.0 - gamma) * acc + gamma * new_acc)
        step, acc = new, new_acc
        disp[i] = step
    return disp


def damage_response(time_s, alpha, stiffness=DAMAGE_STIFFNESS,
                    a1: float = DAMAGE_A1, mass: float = DAMAGE_MASS):
    """The model's relative-displacement history for an angular acceleration.

    Parameters
    ----------
    time_s : array_like
        Time in **seconds**, strictly increasing.
    alpha : array_like
        ``(n, 3)`` angular acceleration about x, y, z in **rad/s^2**.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` relative displacement.
    """
    time_s = np.asarray(time_s, dtype=float).ravel()
    alpha = np.asarray(alpha, dtype=float)
    if alpha.shape != (time_s.size, 3):
        raise ValueError(f"alpha must be (n, 3) to match {time_s.size} times, "
                         f"got {alpha.shape}")
    m, c, k = damage_matrices(stiffness, a1, mass)
    return _newmark(time_s, alpha @ m.T, m, c, k)


def damage_risk(value: float, coeffs=DAMAGE_RISK_AIS2) -> float:
    """Probability of an AIS2+ brain injury at this DAMAGE value.

    TB 035 section 2.3 writes it as
    ``1 - exp(-exp((1/b)*ln(D*d + c) - a/b))``; with ``exp(a)`` given rather
    than ``a`` that is the same Weibull curve as
    ``1 - exp(-((D*d + c)/exp(a))**(1/b))``, which is what is evaluated here --
    no logarithm of a quantity that can go negative, and no exponential of a
    large positive number.

    Examples
    --------
    The bulletin's own anchor: 0.42 is the 50% AIS2 point.

    >>> round(damage_risk(0.42), 3)
    0.504
    >>> round(damage_risk(0.0), 6)
    0.0
    """
    from .risk import RiskCurve

    # The curve itself is the risk layer's (risk.DAMAGE_AIS2); *coeffs* stays
    # for a caller with coefficients of its own. Zero at DAMAGE = 0, though
    # c > 0 leaves a small risk there: the curve is a fit, and reporting a risk
    # for a head that never moved would be reading it too far.
    big_d, c, exp_a, inv_b = coeffs
    curve = RiskCurve("damage", "AIS2+", "weibull", (big_d, c, exp_a, inv_b),
                      source="caller")
    return curve.probability(value)


def damage_modifier(value: float, bands=DAMAGE_MODIFIER) -> int:
    """Euro NCAP's head-assessment point modifier for a DAMAGE value.

    ``-2`` at or above 0.47, ``-1`` from 0.42, ``0`` below (TB 035 section 2.2).

    Examples
    --------
    >>> damage_modifier(0.30), damage_modifier(0.42), damage_modifier(0.50)
    (0, -1, -2)
    """
    for threshold, points in bands:
        if value >= threshold:
            return int(points)
    return 0


def damage_window(time, head_accel_x, neck_upper_fx, *,
                  head_mass: float = DAMAGE_HEAD_MASS,
                  limit: float = DAMAGE_CONTACT_FORCE,
                  t_max: float = DAMAGE_WINDOW_MS,
                  time_unit: float = 1e-3) -> tuple[float, float]:
    """Euro NCAP's calculation window (TB 035 section 2.4).

    DAMAGE is evaluated over the loading and early rebound phases, from T0 to at
    most 200 ms -- and cut short of that if a *secondary* head contact happens
    first. The contact is detected from the external force on the head,
    ``F = -m_head * a_head_x + F_neck_upper_x``, ending the window where that
    drops below -500 N.

    This matters more than it looks: without the window a head that bounces off
    the interior late in the run contributes its second impact to the criterion,
    and the criterion is a peak.

    Parameters
    ----------
    time : array_like
        Time vector, in model time units.
    head_accel_x : array_like
        Head x acceleration, in **m/s^2**.
    neck_upper_fx : array_like
        Upper-neck x force, in **N**.
    head_mass : float
        Head mass in kg (4.2 for THOR; an HBM head is its own).
    limit : float
        External force below which the window ends, N.
    t_max : float
        The window never runs past this many milliseconds after T0.
    time_unit : float
        Seconds per model time unit (``1e-3`` for ms).

    Returns
    -------
    tuple of float
        ``(t_start, t_end)`` in model time units.
    """
    time = np.asarray(time, dtype=float).ravel()
    external = (-float(head_mass) * np.asarray(head_accel_x, dtype=float).ravel()
                + np.asarray(neck_upper_fx, dtype=float).ravel())
    end = float(time[0]) + t_max * 1e-3 / time_unit
    contact = np.nonzero(external < limit)[0]
    if contact.size:
        end = min(end, float(time[contact[0]]))
    return float(time[0]), min(end, float(time[-1]))


def damage(time, omega_x, omega_y, omega_z, *, time_unit: float = 1e-3,
           window=None, beta: float = DAMAGE_BETA,
           stiffness=DAMAGE_STIFFNESS, a1: float = DAMAGE_A1,
           mass: float = DAMAGE_MASS) -> DamageResult:
    """DAMAGE -- Diffuse Axonal Multi-Axis General Evaluation.

    A three-degree-of-freedom mass-spring-damper standing in for the brain
    inside the skull, driven by the head's angular acceleration; the criterion
    is the peak magnitude of its relative displacement, scaled. Unlike BrIC it
    reads the whole history rather than three peaks, so a pulse's *shape* and
    the coupling between axes both tell -- and its risk curves were fitted
    against strain from a human FE model, which is what makes it an HBM
    criterion rather than a dummy one.

    The input is angular **velocity**, as Euro NCAP prescribes: TB 035 asks for
    head rotational velocity filtered at CFC 60, from which the rotational
    acceleration is generated. The differentiation happens here (central
    differences); the filtering is the caller's, and
    :class:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor` does it.

    Parameters
    ----------
    time : array_like
        Time vector in model time units, strictly increasing.
    omega_x, omega_y, omega_z : array_like
        Angular velocity about x, y, z, in **rad per model time unit**
        (rad/ms in the kg-mm-ms default).
    time_unit : float
        Seconds per model time unit. The model is defined in SI and does not
        scale with the deck, so getting this wrong scales the angular
        acceleration by its square -- a factor of a million between ms and s.
    window : tuple of float, optional
        ``(t_start, t_end)`` in model time units to take the peak over; see
        :func:`damage_window` for the one Euro NCAP prescribes. The model is
        still driven from the first sample, so a head already rotating at
        ``t_start`` carries that state in. Default is the whole history, which
        is *not* the protocol.
    beta : float
        Displacement-to-criterion scale factor, 1/m.

    Returns
    -------
    DamageResult

    Examples
    --------
    A head that never rotates scores zero:

    >>> t = np.linspace(0.0, 100.0, 1001)
    >>> zero = np.zeros_like(t)
    >>> damage(t, zero, zero, zero).value
    0.0

    A y-axis pulse produces a y-axis response and nothing else, because the
    model couples only x with z:

    >>> omega = 0.02 * np.sin(np.pi * t / 50.0) * (t <= 50.0)
    >>> r = damage(t, zero, omega, zero)
    >>> bool(np.allclose(r.displacement[:, [0, 2]], 0.0))
    True
    >>> r.value > 0.0
    True
    """
    time = np.asarray(time, dtype=float).ravel()
    axes = [np.asarray(w, dtype=float).ravel()
            for w in (omega_x, omega_y, omega_z)]
    # Checked before stacking, so a mismatch is reported as the mismatch it is
    # rather than as numpy's complaint about concatenation axes.
    for name, values in zip("xyz", axes, strict=True):
        if values.size != time.size:
            raise ValueError(f"angular velocity about {name} has {values.size} "
                             f"samples for {time.size} times")
    omegas = np.column_stack(axes)
    if time.size < 3:
        raise ValueError(f"need at least 3 samples to differentiate, "
                         f"got {time.size}")

    # The window restricts where the peak is looked for, not what the model is
    # driven by: slicing before the integration would start the brain at rest
    # at t_start, and a head that is already swinging by then -- a secondary
    # impact after the excursion -- would score low. So integrate from the
    # first sample up to the window's end (nothing after it can reach back),
    # then read the peak inside it.
    keep = slice(None)
    if window is not None:
        lo, hi = (float(v) for v in window)
        inside = (time >= lo) & (time <= hi)
        if np.count_nonzero(inside) < 3:
            raise ValueError(f"window ({lo:g}, {hi:g}) holds fewer than 3 samples")
        first, last = np.flatnonzero(inside)[[0, -1]]
        time, omegas = time[:last + 1], omegas[:last + 1]
        keep = slice(first, None)
        window = (float(time[first]), float(time[last]))

    # Both halves of the conversion, and they are easy to write as one: the
    # angular velocity is rad per *model* time unit, so it needs dividing by
    # time_unit as well as differentiating with respect to seconds. Miss the
    # second factor and every DAMAGE comes out 1000x small in kg-mm-ms --
    # small enough to look like a well-restrained occupant.
    if not np.all(np.isfinite(omegas)):
        bad = int(np.count_nonzero(~np.isfinite(omegas)))
        raise ValueError(
            f"angular velocity must be all finite: {bad} of {omegas.size} value(s) "
            f"are not. A non-finite sample makes the response NaN, and a NaN "
            f"DAMAGE would read as no risk and no penalty.")
    time_s = time * float(time_unit)
    alpha = np.gradient(omegas, time_s, axis=0) / float(time_unit)
    disp = damage_response(time_s, alpha, stiffness, a1, mass)
    time, disp, alpha = time[keep], disp[keep], alpha[keep]
    magnitude = beta * np.linalg.norm(disp, axis=1)
    peak = int(np.argmax(magnitude))
    value = float(magnitude[peak])
    return DamageResult(
        value=value, t_peak=float(time[peak]), risk_ais2=damage_risk(value),
        modifier=damage_modifier(value), window=window, time=time,
        displacement=disp, magnitude=magnitude, alpha=alpha)


def principal_max_strain(eps) -> np.ndarray:
    """Maximum principal strain from engineering strain components.

    Parameters
    ----------
    eps : array_like
        Strain components with the last axis ordered ``(xx, yy, zz, xy, yz, zx)``;
        the shear terms are the *tensor* strains (as written to the binout), used
        as the off-diagonal entries directly. Any leading shape is preserved,
        e.g. ``(n_states, n_elem, 6)``.

    Returns
    -------
    numpy.ndarray
        Largest principal (tensor) strain, with the trailing length-6 axis
        removed.

    Examples
    --------
    >>> import numpy as np
    >>> # uniaxial strain of 0.2 along x
    >>> float(principal_max_strain(np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])))
    0.2
    """
    eps = np.asarray(eps)
    if eps.shape[-1] != 6:
        raise ValueError("last axis must hold 6 strain components")
    if not np.issubdtype(eps.dtype, np.floating):
        eps = eps.astype(float)
    # eps[..., i] are strided views; the contiguous-component entry point below is
    # what the extractor feeds for the (n_states, n_elem) bulk case.
    return max_principal_from_components(*(eps[..., i] for i in range(6)))


#: Arrays at least this large use the numexpr fast path (when numexpr is
#: importable); smaller arrays stay on numpy, where numexpr's per-call dispatch
#: overhead would not pay off. Set ``HBMTOOLBOX_NO_NUMEXPR=1`` to force numpy.
_NUMEXPR_MIN_SIZE = 50_000

_UNSET = object()
_NUMEXPR = _UNSET


def _numexpr():
    """Return the ``numexpr`` module if usable, else ``None``.

    Lazy + cached: importing :mod:`...criteria` never requires numexpr. The
    ``HBMTOOLBOX_NO_NUMEXPR`` env var (checked each call) forces the numpy path
    -- used by the differential test and the §9 backend switch.
    """
    if os.environ.get("HBMTOOLBOX_NO_NUMEXPR"):
        return None
    global _NUMEXPR
    if _NUMEXPR is _UNSET:
        try:
            import numexpr as _mod
            _NUMEXPR = _mod
        except ImportError:
            _NUMEXPR = None
    return _NUMEXPR


def _principal_numexpr(ne, xx, yy, zz, xy, yz, zx, want_min):
    """numexpr (fused, multithreaded) implementation of the kernel below.

    ~8x faster than the numpy path on large f32 arrays. Constants are passed as
    scalars of the inputs' dtype so f32 stays f32 (numexpr promotes on float
    literals). Returns the same result as the numpy path to ~1e-6. Returns
    ``(eps_max, eps_min)``; ``eps_min`` is ``None`` unless *want_min*.
    """
    c = xx.dtype.type                       # keep the inputs' precision
    ld = {"xx": xx, "yy": yy, "zz": zz, "xy": xy, "yz": yz, "zx": zx,
          "c13": c(1.0 / 3.0), "c16": c(1.0 / 6.0), "two": c(2.0),
          "zero": c(0.0), "neg1": c(-1.0), "one": c(1.0),
          "c23pi": c(2.0 * math.pi / 3.0)}
    ld["q"] = ne.evaluate("(xx + yy + zz) * c13", ld)
    ld["p"] = ne.evaluate(
        "sqrt(((xx-q)*(xx-q) + (yy-q)*(yy-q) + (zz-q)*(zz-q)"
        " + two*(xy*xy + yz*yz + zx*zx)) * c16)", ld)
    ld["det"] = ne.evaluate(
        "(xx-q)*((yy-q)*(zz-q) - yz*yz) - xy*(xy*(zz-q) - yz*zx)"
        " + zx*(xy*yz - (yy-q)*zx)", ld)
    # 2p^3 underflows to zero long before p does (below p ~ 1e-15 in f32), and
    # det underflows with it, so the plain quotient is 0/0 = NaN -- see the numpy
    # path for why r = 0 is the right value there.
    ld["den"] = ne.evaluate("two*p*p*p", ld)
    ld["r"] = ne.evaluate("where(den > zero, det / den, zero)", ld)
    if not want_min:
        return ne.evaluate(
            "where(p == zero, q,"
            " q + two*p*cos(arccos(where(r < neg1, neg1, where(r > one, one, r)))"
            " * c13))", ld), None
    ld["phi"] = ne.evaluate(
        "arccos(where(r < neg1, neg1, where(r > one, one, r))) * c13", ld)
    emax = ne.evaluate("where(p == zero, q, q + two*p*cos(phi))", ld)
    emin = ne.evaluate("where(p == zero, q, q + two*p*cos(phi + c23pi))", ld)
    return emax, emin


def _principal_kernel(comps, want_min):
    """Shared Cardano / Smith kernel: ``(eps_max, eps_min or None)``."""
    comps = [np.asarray(c) for c in comps]
    out_shape = comps[0].shape
    if not np.issubdtype(comps[0].dtype, np.floating):
        comps = [c.astype(float) for c in comps]

    if comps[0].size >= _NUMEXPR_MIN_SIZE:
        ne = _numexpr()
        if ne is not None:
            emax, emin = _principal_numexpr(ne, *comps, want_min)
            return (emax.reshape(out_shape),
                    None if emin is None else emin.reshape(out_shape))

    # Work on >=1-D arrays so the in-place out= ops are valid (numpy collapses
    # 0-d arithmetic to immutable scalars); restore the input shape on return.
    xx, yy, zz, xy, yz, zx = (np.atleast_1d(c) for c in comps)

    # Non-finite inputs (NaN), and the f32 overflow of huge sentinel strains from
    # deleted/eroded shells, propagate to a non-finite result here -- by design:
    # the injury reductions then drop those elements (see mps_reduce). Overflow /
    # invalid / divide warnings are expected for such data, so silence them.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Deviatoric diagonal b = diag - mean; q = mean of the normal strains.
        q = xx + yy + zz
        q = q * (1.0 / 3.0)
        b00 = xx - q
        b11 = yy - q
        b22 = zz - q

        # p^2 = ||b||^2 + 2(xy^2+yz^2+zx^2); accumulate in place to cut temporaries.
        p2 = b00 * b00
        p2 += b11 * b11
        p2 += b22 * b22
        shear = xy * xy
        shear += yz * yz
        shear += zx * zx
        shear *= 2.0
        p2 += shear
        del shear
        p2 *= (1.0 / 6.0)
        p = np.sqrt(p2, out=p2)             # reuse p2's buffer; p2 no longer needed

        # det of the deviatoric tensor, built in place:
        #   det = b00(b11 b22 - yz^2) - xy(xy b22 - yz zx) + zx(xy yz - b11 zx)
        det = b11 * b22
        det -= yz * yz
        det *= b00
        term = xy * b22
        term -= yz * zx
        term *= xy
        det -= term
        term = xy * yz
        term -= b11 * zx
        term *= zx
        det += term
        del term, b00, b11, b22

        denom = p * p
        denom *= p
        denom *= 2.0
        # 2p^3 underflows to zero well before p does -- in f32 (the binout's
        # dtype) already around p ~ 1e-15 -- and det, which scales with p^3,
        # underflows with it. The plain quotient is then 0/0 = NaN for elements
        # that merely carry a tiny strain, and the p > 0.0 fallback below does
        # not catch them because p itself is still non-zero. Whatever r is, the
        # three roots lie within O(p) of q when p is that small, so r = 0 is
        # exact to well past f32 precision there.
        ok = denom > 0.0
        r = np.divide(det, denom, out=det, where=ok)   # det / (2 p^3)
        r[~ok] = 0.0
        np.clip(r, -1.0, 1.0, out=r)
        np.arccos(r, out=r)
        r *= (1.0 / 3.0)                    # phi
        emin = None
        if want_min:
            emin = r + (2.0 * math.pi / 3.0)
            np.cos(emin, out=emin)          # cos(phi + 2 pi/3): smallest root
            emin *= p
            emin *= 2.0
            emin += q
        np.cos(r, out=r)                    # cos(phi)
        r *= p
        r *= 2.0
        r += q                              # q + 2 p cos(phi) = largest root
        # where p == 0 the tensor is isotropic and every root equals q. The test
        # is p == 0, not p > 0: a NaN component makes p NaN, and that must reach
        # the result (r is NaN there) instead of falling back to q.
        emax = np.where(p == 0.0, q, r).reshape(out_shape)
        if want_min:
            emin = np.where(p == 0.0, q, emin).reshape(out_shape)
        return emax, emin


def max_principal_from_components(xx, yy, zz, xy, yz, zx) -> np.ndarray:
    """Maximum principal (tensor) strain from the six component arrays.

    The fast entry point behind :func:`principal_max_strain`: pass the six
    equal-shaped component arrays ``(xx, yy, zz, xy, yz, zx)`` -- the *tensor*
    shear strains as written to the binout, used directly as the off-diagonals.
    Prefer CONTIGUOUS, single-precision (the binout's ``f4``) arrays: the kernel
    computes in the inputs' dtype and contiguous f4 inputs run several times
    faster than f8 / strided ones, which dominates the interactive recompute.
    The inputs are not modified.

    On large arrays, uses :mod:`numexpr` (fused, multithreaded; ~8x faster) when
    it is installed, falling back to the numpy implementation otherwise -- both
    give the same result to ~1e-6.

    Largest eigenvalue of the symmetric 3x3 strain tensor in closed form
    (Cardano / Smith), vectorised over the leading axes and written with minimal
    temporaries (in-place ``out=`` ops) -- far lighter than building
    ``(..., 3, 3)`` tensors and calling ``eigvalsh`` when only the maximum
    principal strain is needed.

    Examples
    --------
    >>> import numpy as np
    >>> z = np.zeros(())
    >>> float(max_principal_from_components(np.array(0.2), z, z, z, z, z))
    0.2
    """
    return _principal_kernel((xx, yy, zz, xy, yz, zx), False)[0]


def principal_extremes_from_components(xx, yy, zz, xy, yz, zx) -> tuple[np.ndarray, np.ndarray]:
    """Largest and smallest principal strain ``(eps_max, eps_min)`` in one pass.

    Same inputs and kernel as :func:`max_principal_from_components` (including
    the numexpr fast path), but the closed-form Cardano / Smith solution also
    yields the smallest root, ``q + 2 p cos(phi + 2 pi/3)``, from the same
    ``q, p, det, r, phi``. Cheaper than two kernel passes (e.g. on ``T`` and
    ``-T``) when both the tensile and the compressive principal are needed.

    Examples
    --------
    >>> import numpy as np
    >>> z = np.zeros(())
    >>> hi, lo = principal_extremes_from_components(np.array(0.2), np.array(-0.1), z, z, z, z)
    >>> round(float(hi), 6), round(float(lo), 6)
    (0.2, -0.1)
    """
    return _principal_kernel((xx, yy, zz, xy, yz, zx), True)


def abs_max_principal_from_components(xx, yy, zz, xy, yz, zx) -> np.ndarray:
    """Maximum *absolute* principal (tensor) strain from the six components.

    The largest-magnitude principal strain, ``max(|eps_max|, |eps_min|)`` -- the
    spectral radius of the symmetric strain tensor. Unlike
    :func:`max_principal_from_components` (the algebraically largest, i.e. the
    *tensile* principal), this keeps whichever of the most-tensile or
    most-compressive principal strain is larger in magnitude.

    Computed as ``max(eps_max, -eps_min) = max(|eps_max|, |eps_min|)`` (always
    >= 0) from the largest and smallest roots of one pass of
    :func:`principal_extremes_from_components` (including its numexpr fast path).

    NOT what any built-in rib model uses: Larsson (2021a) fed its risk function
    "peak first principal strains" and Heo (2026) argues explicitly for the
    tensile component, since cortical bone is stronger in compression than in
    tension. Kept for ``strain_measure="abs"``, which reproduces the older
    practice Heo describes as having been "explored" in past studies.

    Examples
    --------
    >>> import numpy as np
    >>> z = np.zeros(())
    >>> # uniaxial compression of -0.3 -> abs principal 0.3
    >>> float(abs_max_principal_from_components(np.array(-0.3), z, z, z, z, z))
    0.3
    """
    eps_max, eps_min = principal_extremes_from_components(xx, yy, zz, xy, yz, zx)
    return np.maximum(eps_max, -eps_min)


#: Per-element principal-strain measures for rib fracture. ``"tensile"`` is the
#: algebraically largest (maximum) principal strain; ``"abs"`` is the
#: largest-magnitude principal strain (spectral radius). Heo et al. (2026) use
#: ``"tensile"``, and so does Larsson et al. (2021a) ("peak first principal
#: strains"); ``"abs"`` is older practice, kept for reproducing it.
STRAIN_MEASURES = ("tensile", "abs")


def principal_strain_measure(components, measure: str = "tensile") -> np.ndarray:
    """Reduce the six strain components to one principal-strain scalar per element.

    ``measure`` selects which principal strain: ``"tensile"`` -> the maximum
    (algebraically largest) principal strain
    (:func:`max_principal_from_components`); ``"abs"`` (alias ``"absolute"``) ->
    the maximum absolute principal strain
    (:func:`abs_max_principal_from_components`).

    Parameters
    ----------
    components : sequence of array_like
        The six strain components ``(xx, yy, zz, xy, yz, zx)`` (tensor shears).
    measure : {'tensile', 'abs'}
        The principal-strain measure, see above.
    """
    m = str(measure).lower()
    if m == "tensile":
        return max_principal_from_components(*components)
    if m in ("abs", "absolute"):
        return abs_max_principal_from_components(*components)
    raise ValueError(
        f"unknown strain measure {measure!r}; use one of {', '.join(STRAIN_MEASURES)}")


def _up_to_erosion(values: np.ndarray, *, inplace: bool = False) -> np.ndarray:
    """*values* (states x elements) with every state from an element's erosion on set to ``-inf``.

    An eroded element is ignored from the moment it erodes: LS-DYNA writes
    ``NaN`` / ``inf`` (or the f32 overflow of a huge sentinel) for a deleted
    element, and its strain counts only up to that moment. Everything from the
    FIRST non-finite state of an element onward is masked, not just the
    non-finite states themselves, so a value that reappears after the deletion
    cannot count. An element non-finite from state 0 is ``-inf`` throughout
    (unmeasured). Erosion is NOT a fracture here; nothing is assumed about it.

    All-finite input -- the common case -- is returned as it is, with no copy.
    ``inplace`` overwrites *values* (for arrays the caller owns and that are
    large) instead of copying.
    """
    bad = ~np.isfinite(values)
    if not bad.any():
        return values
    np.logical_or.accumulate(bad, axis=0, out=bad)
    out = values if inplace else values.copy()
    out[bad] = -np.inf
    return out


def _csdm_curves(running_peak, volumes, threshold: float):
    """``(damaged volume, fraction, onset)`` per state of a CSDM, from the
    ``(n_states, n_elem)`` running peak of the max principal strain.

    The one computation behind :func:`csdm`, :func:`csdm_history` and
    :meth:`~HBMToolbox.InjuryExtractor.extractor.CsdmCache.evaluate`. ``onset`` is
    the first state each element reaches *threshold* (``-1`` for never). The
    running peak does not fall, so that state is found by bisection on each
    column, and the damaged volume is each element's volume from its onset on: a
    cumulative sum over the onsets, not an ``(n_states, n_elem)`` comparison and
    product.
    """
    running_peak = np.asarray(running_peak)
    volumes = np.asarray(volumes, dtype=float)
    n_states = running_peak.shape[0]
    n_elem = running_peak.shape[1] if running_peak.ndim == 2 else 0
    lo = np.zeros(n_elem, dtype=np.int64)
    hi = np.full(n_elem, n_states, dtype=np.int64)
    cols = np.arange(n_elem)
    while True:
        live = lo < hi
        if not live.any():
            break
        mid = (lo + hi) // 2
        reached = np.zeros(n_elem, dtype=bool)
        reached[live] = running_peak[mid[live], cols[live]] >= threshold
        hi = np.where(live & reached, mid, hi)
        lo = np.where(live & ~reached, mid + 1, lo)
    onset = np.where(lo < n_states, lo, -1)
    hit = onset >= 0
    damaged_volume = np.cumsum(np.bincount(onset[hit], weights=volumes[hit],
                                           minlength=n_states))[:n_states]
    total = float(volumes.sum())
    fraction = damaged_volume / total if total else np.zeros_like(damaged_volume)
    return damaged_volume, fraction, onset


def _csdm_running_peak(strain1, volumes) -> np.ndarray:
    """The running peak of *strain1* up to each element's erosion (checked)."""
    strain1 = np.asarray(strain1, dtype=float)
    volumes = np.asarray(volumes, dtype=float)
    if strain1.ndim != 2 or strain1.shape[1] != volumes.shape[0]:
        raise ValueError("strain1 must be (n_states, n_elem) matching volumes")
    # an eroded element's strain is non-finite from its erosion on: it keeps the
    # damage it took before, as the extractor's CSDM does (a NaN peak read as 0)
    return np.maximum.accumulate(_up_to_erosion(strain1), axis=0)


def csdm(strain1, volumes, threshold: float = 0.15) -> float:
    """Cumulative Strain Damage Measure.

    Fraction of total volume held by elements whose peak-over-time maximum
    principal strain reaches ``threshold``.

    Parameters
    ----------
    strain1 : array_like
        Maximum principal strain, shape ``(n_states, n_elem)``.
    volumes : array_like
        Per-element volume, shape ``(n_elem,)``.
    threshold : float
        Strain level above which an element is counted as damaged. Defaults
        to 0.15 -- CSDM-15, the level the scale in the user guide is written
        for; SIMon's 0.25 is the other value in common use.

    Examples
    --------
    >>> import numpy as np
    >>> s = np.array([[0.1, 0.3], [0.2, 0.3]])   # 2 states, 2 elements
    >>> csdm(s, np.array([1.0, 3.0]), threshold=0.25)
    0.75

    An element counts only up to its erosion (its first non-finite strain), and
    keeps the damage it took before it.
    """
    _volume, fraction, _onset = _csdm_curves(
        _csdm_running_peak(strain1, volumes), volumes, threshold)
    return float(fraction[-1]) if fraction.size else 0.0


def csdm_history(strain1, volumes, threshold: float = 0.15):
    """Cumulative damaged volume and CSDM fraction at each state.

    An element counts as damaged from the first state its maximum principal
    strain reaches ``threshold`` and stays damaged thereafter, so both returned
    curves are non-decreasing and the final CSDM equals
    ``csdm(strain1, volumes, threshold)``.

    Parameters
    ----------
    strain1 : array_like
        Maximum principal strain, shape ``(n_states, n_elem)``.
    volumes : array_like
        Per-element volume, shape ``(n_elem,)``.
    threshold : float
        Strain level above which an element is counted as damaged. Defaults
        to 0.15 -- CSDM-15, the level the scale in the user guide is written
        for; SIMon's 0.25 is the other value in common use.

    Returns
    -------
    damaged_volume : numpy.ndarray
        Cumulative damaged volume per state, shape ``(n_states,)``.
    csdm : numpy.ndarray
        Damaged-volume fraction per state, shape ``(n_states,)``.

    Examples
    --------
    >>> import numpy as np
    >>> s = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]])  # elem0 then elem1 fail
    >>> dv, frac = csdm_history(s, np.array([1.0, 3.0]), threshold=0.25)
    >>> dv.tolist()
    [0.0, 1.0, 4.0]
    >>> [round(float(f), 3) for f in frac]
    [0.0, 0.25, 1.0]
    """
    damaged_volume, fraction, _onset = _csdm_curves(
        _csdm_running_peak(strain1, volumes), volumes, threshold)
    return damaged_volume, fraction


# -- rib fracture (Forman framework + Larsson risk function) --------------- #


@dataclass(frozen=True)
class LarssonCoeffs:
    """Coefficients of the log-normal rib-fracture risk function.

    The risk is the CDF of a log-normal in strain whose log-mean is
    ``beta_0 + beta_1 * age`` and whose log-sd is ``alpha``. Defaults are the
    Larsson et al. (2021a) age-dependent fit for rib cortical-bone first
    principal strain, Table 1 of:

        Larsson, Blennow, Iraeus, Pipkorn, Lubbe (2021a) "Rib Cortical Bone
        Fracture Risk as a Function of Age and Rib Strain: Updated Injury
        Prediction Using Finite Element Human Body Models", Front. Bioeng.
        Biotechnol. 9:677768.

    Not to be confused with the companion coupon-data paper, Larsson et al.
    (2021b) "Age-dependent ultimate strain distribution of human rib cortical
    bone", J. Mech. Behav. Biomed. Mater. 115:104287, which is what Heo (2026)
    re-expressed as the ``pmhs`` Weibull (:data:`RIB_WEIBULL_PRESETS`).

    That paper fed the framework the **first principal** (tensile) strain, at
    its per-rib *peak* -- which is why :data:`RIB_RISK_MODELS` pairs these
    coefficients with ``strain_measure="tensile"`` and ``mps_filter="none"``.
    """

    alpha: float = 0.3026
    beta_0: float = -2.9866
    beta_1: float = -0.0130

    def risk(self, strain, age: float):
        """Per-rib fracture probability, see :func:`larsson_rib_risk`."""
        return larsson_rib_risk(strain, age, coeffs=self)


#: Default Larsson (2021) coefficients (overridable per call).
LARSSON_COEFFS = LarssonCoeffs()


def larsson_rib_risk(strain, age: float, *, coeffs: LarssonCoeffs = LARSSON_COEFFS):
    """Probability a rib fractures, from its peak strain and the occupant age.

    Log-normal (probit on ``ln(strain)``) risk function::

        risk = 0.5 + 0.5 * erf( (ln(strain) - (beta_0 + beta_1*age))
                                / (sqrt(2) * alpha) )

    where ``ln`` is the natural logarithm and ``erf`` the Gauss error function;
    i.e. the CDF of a log-normal with log-mean ``beta_0 + beta_1*age`` and
    log-sd ``alpha``. Monotonic increasing in ``strain``; with the default
    ``beta_1 < 0`` the risk also rises with ``age``.

    Parameters
    ----------
    strain : array_like
        Rib (first principal) strain, > 0. Non-positive values map to risk 0;
        ``NaN`` (a rib without any measured strain, see :func:`rib_fracture`) maps
        to ``NaN``, NOT to zero.
    age : float
        Occupant age in years.
    coeffs : LarssonCoeffs
        Risk-function coefficients (default :data:`LARSSON_COEFFS`).

    Returns
    -------
    numpy.ndarray
        Fracture probability in ``[0, 1]``, broadcast over ``strain``, or
        ``NaN`` where ``strain`` is ``NaN``.

    Examples
    --------
    At ``strain = exp(beta_0)`` and ``age = 0`` the log-argument is the median,
    so the risk is one half:

    >>> import numpy as np
    >>> round(float(larsson_rib_risk(np.exp(-2.9866), 0.0)), 3)
    0.5
    """
    strain = np.asarray(strain, dtype=float)
    mu = coeffs.beta_0 + coeffs.beta_1 * age
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.log(strain) - mu) / (math.sqrt(2.0) * coeffs.alpha)
    # NaN is "unknown", not "no load": it marks a rib without any measured
    # strain, and mapping it through the `strain > 0.0` branch would silently
    # score it as the safest rib. Keep it NaN; rib_fracture propagates it.
    risk = np.where(strain > 0.0, 0.5 * _erfc(-z), 0.0)
    risk = np.where(np.isnan(strain), np.nan, risk)
    return np.clip(risk, 0.0, 1.0)


@dataclass(frozen=True)
class WeibullCoeffs:
    """Coefficients of the Weibull rib-fracture risk function.

    The risk is a two-parameter Weibull CDF in strain whose shape is ``alpha``
    and whose scale is ``exp(beta_0 + beta_1 * age)`` (see
    :func:`weibull_rib_risk`). Defaults are the GHBMC v6.0 *combined*
    (frontal + lateral) fit of Heo et al. (IRCOBI 2026), which that study
    recommends applying across all loading directions and ages.

    Named fits from Table II of the paper are collected in
    :data:`RIB_WEIBULL_PRESETS`; ``name`` carries the source label for reporting.
    The shape ``alpha`` is not fit per model -- it is fixed at the Larsson et al.
    (2021b) rib cortical-bone value (3.3562) for every row of that table.

        Heo, Gepner, Sun, Hallman, Forman (2026) "Tuned Rib Fracture Risk
        Functions for Human Body Models in Frontal and Side Impacts",
        IRC-26-51, IRCOBI Conference 2026, Munich.

    Predictor is the 95th-percentile peak **tensile** principal strain of the
    cortical rib shells; Table II is headed "BASED ON MPS95 TENSILE STRAIN".
    The study reports greatest confidence in the **age range 55-80 years**,
    where most of the underlying PMHS data lie; outside it the frontal and
    lateral fits diverge.

    These supersede the earlier frontal-only fits of Forman et al. (2022,
    IRC-22-97). Do not mix the two: that paper's curves were described as MPS95
    but were in fact **MPS100** (corrected by erratum), so its coefficients do
    not belong with an MPS95 strain.
    """

    alpha: float = 3.3562
    beta_0: float = -3.21057
    beta_1: float = -0.01598
    name: str = "GHBMC v6.0 combined (Heo 2026)"

    def risk(self, strain, age: float):
        """Per-rib fracture probability, see :func:`weibull_rib_risk`."""
        return weibull_rib_risk(strain, age, coeffs=self)


#: Fitted Weibull rib-fracture IRFs from Table II of Heo et al. (IRC-26-51,
#: IRCOBI 2026), keyed ``<model>_<direction>``. ``alpha`` is fixed at the Larsson
#: (2021b) rib cortical-bone shape (3.3562) for every row; only the scale
#: coefficients (``beta_0``, ``beta_1``) are model/direction specific. The
#: ``pmhs`` entry is the underlying Larsson coupon curve re-expressed as a
#: Weibull (Table II, top row), NOT tied to any HBM. The study recommends the
#: *combined* fits for all directions, and reports greatest confidence in the
#: age range 55-80 years. Every row is an MPS95 *tensile* strain predictor.
RIB_WEIBULL_PRESETS = {
    "pmhs":            WeibullCoeffs(3.3562, -2.9236,  -0.0114,   "PMHS (Larsson 2021)"),
    "thums_frontal":   WeibullCoeffs(3.3562, -3.84176, -0.01007,  "THUMS v4.1 frontal (Heo 2026)"),
    "ghbmc_frontal":   WeibullCoeffs(3.3562, -3.64109, -0.0101,   "GHBMC v6.0 frontal (Heo 2026)"),
    "thums_lateral":   WeibullCoeffs(3.3562, -2.28625, -0.03108,  "THUMS v4.1 lateral (Heo 2026)"),
    "ghbmc_lateral":   WeibullCoeffs(3.3562, -2.58437, -0.02494,  "GHBMC v6.0 lateral (Heo 2026)"),
    "thums_combined":  WeibullCoeffs(3.3562, -2.91049, -0.02239,  "THUMS v4.1 combined (Heo 2026)"),
    "ghbmc_combined":  WeibullCoeffs(3.3562, -3.21057, -0.01598,  "GHBMC v6.0 combined (Heo 2026)"),
}

#: Default Weibull coefficients: GHBMC v6.0 combined, the paper's recommended
#: general-purpose fit (overridable per call). Mirrors :data:`LARSSON_COEFFS`.
WEIBULL_COEFFS = RIB_WEIBULL_PRESETS["ghbmc_combined"]


def weibull_rib_risk(strain, age: float, *, coeffs: WeibullCoeffs = WEIBULL_COEFFS):
    """Probability a rib fractures (Weibull IRF of Heo et al., IRCOBI 2026).

    Age-dependent two-parameter Weibull risk function::

        risk = 1 - exp( -(strain / exp(beta_0 + beta_1*age)) ** alpha )

    i.e. a Weibull CDF in ``strain`` with constant shape ``alpha`` and an
    age-dependent scale ``exp(beta_0 + beta_1*age)``. Monotonic increasing in
    ``strain``; with the fitted ``beta_1 < 0`` the risk also rises with ``age``.

    This is the strain-based, HBM-specific rib IRF developed by Heo et al. by
    tuning THUMS v4.1 and GHBMC v6.0 against PMHS tests, superseding the log-normal
    Larsson formulation (:func:`larsson_rib_risk`) for those models. The intended
    predictor is the 95th-percentile peak tensile (maximum) principal strain of
    the cortical rib shells (``mps_filter="mps95"``); the paper does not pin the
    shell integration-point layer, so the choice of ``strain_plane`` is left open.

    Parameters
    ----------
    strain : array_like
        Rib (maximum/tensile principal) strain, > 0. Non-positive values map to
        risk 0; ``NaN`` (a rib without any measured strain, see
        :func:`rib_fracture`) maps to ``NaN``, NOT to zero.
    age : float
        Occupant age in years.
    coeffs : WeibullCoeffs
        Risk-function coefficients (default :data:`WEIBULL_COEFFS`, GHBMC v6.0
        combined). See :data:`RIB_WEIBULL_PRESETS` for the other fitted models.

    Returns
    -------
    numpy.ndarray
        Fracture probability in ``[0, 1]``, broadcast over ``strain``, or
        ``NaN`` where ``strain`` is ``NaN``.

    Examples
    --------
    At ``strain`` equal to the age-0 scale ``exp(beta_0)`` the Weibull argument is
    1, so the risk is ``1 - exp(-1) ~= 0.632``:

    >>> import numpy as np
    >>> c = WeibullCoeffs(alpha=3.3562, beta_0=-3.21057, beta_1=0.0)
    >>> round(float(weibull_rib_risk(np.exp(-3.21057), 0.0, coeffs=c)), 3)
    0.632
    """
    strain = np.asarray(strain, dtype=float)
    scale = math.exp(coeffs.beta_0 + coeffs.beta_1 * age)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = np.where(strain > 0.0, strain / scale, 0.0)
        risk = -np.expm1(-np.power(ratio, coeffs.alpha))
    # NaN stays NaN -- see larsson_rib_risk for why it must not fall through to 0.
    risk = np.where(strain > 0.0, risk, 0.0)
    risk = np.where(np.isnan(strain), np.nan, risk)
    return np.clip(risk, 0.0, 1.0)


#: A rib IRF coefficient set: either the log-normal Larsson or the Weibull (Heo)
#: family. Both expose ``.risk(strain, age)``, so the rib-fracture machinery is
#: agnostic to which is passed.
RibRiskCoeffs = LarssonCoeffs | WeibullCoeffs


@dataclass(frozen=True)
class RibRiskModel:
    """A named rib-fracture model: a risk function plus its strain processing.

    The rib IRFs are model-specific -- the Larsson (2021) and the Heo (2026)
    THUMS/GHBMC fits are calibrated on *different* rib strains (absolute vs.
    tensile principal) at a *different* shell location, so the risk function and
    the way strain is reduced must match. A model bundles the two, together with
    the recommended per-element filter, so selecting one (see
    :data:`RIB_RISK_MODELS`, :func:`rib_risk_model` and
    :meth:`.specs.RibfxSpec.set_risk_function`) sets consistent defaults that all
    remain individually overridable.

    Attributes
    ----------
    name : str
        Human-readable label (e.g. ``"Larsson (2021)"``).
    coeffs : LarssonCoeffs or WeibullCoeffs
        The risk-function coefficients.
    strain_measure : {'tensile', 'abs'}
        Which per-element principal strain feeds the risk function
        (:func:`principal_strain_measure`). Every built-in model uses
        ``"tensile"``; ``"abs"`` reproduces older practice that Heo (2026)
        argued against (see :data:`RIB_RISK_MODELS`).
    strain_plane : str
        Which shell strain location to use; ``"mid"`` (the default) is the
        membrane / element-centre strain (accepts the ``"center"`` alias),
        ``"lower"`` / ``"upper"`` the outer integration-point surfaces.
    mps_filter : str
        Per-rib percentile reduction over the rib's shells
        (:data:`MPS_FILTERS`). Heo recommends ``"mps95"``.
    """

    name: str
    coeffs: RibRiskCoeffs
    strain_measure: str = "tensile"
    strain_plane: str = "mid"
    mps_filter: str = "mps95"


def _heo_model(name: str, preset: str) -> RibRiskModel:
    """A Heo (2026) Weibull fit with that paper's strain processing."""
    return RibRiskModel(name, RIB_WEIBULL_PRESETS[preset],
                        strain_measure="tensile", strain_plane="mid",
                        mps_filter="mps95")


#: Named, ready-to-use rib-fracture models -- one entry for EVERY published fit
#: in :data:`RIB_WEIBULL_PRESETS`, so a fit is never selected by setting
#: ``coeffs`` alone (which would leave the strain processing on the previous
#: model's, see :func:`resolve_rib_processing`). ``larsson21`` is the log-normal
#: Larsson (2021a) IRF on the *tensile* (first) principal strain at the element
#: centre, unfiltered -- the "peak first principal strains" that paper fed the
#: framework. ``pmhs`` is the same PMHS curve re-expressed as a Weibull by Heo
#: (2026), and takes that paper's MPS95 tensile processing with it.
#: ``thums41`` / ``ghbmc6`` are the Heo (2026) HBM-tuned Weibull IRFs, also on
#: the tensile principal strain, MPS95 filtered; the bare names are the combined
#: frontal+lateral fit that the paper recommends for all directions, and the
#: ``_frontal`` / ``_lateral`` variants are its per-direction fits. Every default
#: here is overridable per call / on the spec.
#:
#: NONE of these use the *absolute* principal strain. Heo (2026) considered it
#: and argued against it -- "unlike some other past studies, where the absolute
#: value of the strain had been explored [...] it may be more appropriate to
#: consider just the tensile strain [...] because cortical bone exhibits higher
#: strength and stiffness under compressive loading than under tensile loading".
#: ``strain_measure="abs"`` therefore remains available, but only as an explicit
#: override reproducing that older practice.
RIB_RISK_MODELS = {
    # Larsson fed the framework "peak first principal strains" (Larsson 2021a,
    # Results) -- the TENSILE principal, not the absolute one; "peak" is the
    # plain per-rib maximum, hence mps_filter="none".
    "larsson21": RibRiskModel("Larsson (2021)", LARSSON_COEFFS,
                              strain_measure="tensile", strain_plane="mid",
                              mps_filter="none"),
    # The same PMHS curve as larsson21, re-expressed as a Weibull (Heo Table II,
    # top row) -- and that table is headed "BASED ON MPS95 TENSILE STRAIN", so
    # it carries the Heo processing, not Larsson's unfiltered peak.
    "pmhs": RibRiskModel("PMHS coupon (Larsson 2021, Weibull form)",
                         RIB_WEIBULL_PRESETS["pmhs"],
                         strain_measure="tensile", strain_plane="mid",
                         mps_filter="mps95"),
    "thums41": _heo_model("THUMS v4.1 (Heo 2026, combined)", "thums_combined"),
    "thums41_frontal": _heo_model("THUMS v4.1 (Heo 2026, frontal)", "thums_frontal"),
    "thums41_lateral": _heo_model("THUMS v4.1 (Heo 2026, lateral)", "thums_lateral"),
    "ghbmc6": _heo_model("GHBMC v6.0 (Heo 2026, combined)", "ghbmc_combined"),
    "ghbmc6_frontal": _heo_model("GHBMC v6.0 (Heo 2026, frontal)", "ghbmc_frontal"),
    "ghbmc6_lateral": _heo_model("GHBMC v6.0 (Heo 2026, lateral)", "ghbmc_lateral"),
}

#: Extra names accepted by :func:`rib_risk_model` (case-insensitive; separators
#: and spaces are stripped before lookup), mapping to :data:`RIB_RISK_MODELS`.
_RIB_MODEL_ALIASES = {
    "larsson": "larsson21", "larsson2021": "larsson21",
    "thums": "thums41", "thums4.1": "thums41", "thumsv4.1": "thums41",
    "ghbmc": "ghbmc6", "ghbmc6.0": "ghbmc6", "ghbmcv6.0": "ghbmc6",
    # the RIB_WEIBULL_PRESETS keys, so a preset name selects the whole model
    "thumscombined": "thums41", "thumsfrontal": "thums41_frontal",
    "thumslateral": "thums41_lateral", "thums41frontal": "thums41_frontal",
    "thums41lateral": "thums41_lateral",
    "ghbmccombined": "ghbmc6", "ghbmcfrontal": "ghbmc6_frontal",
    "ghbmclateral": "ghbmc6_lateral", "ghbmc6frontal": "ghbmc6_frontal",
    "ghbmc6lateral": "ghbmc6_lateral",
}


def rib_risk_model(model) -> RibRiskModel:
    """Resolve a rib-risk model by name (case-insensitive, alias-aware).

    Accepts a :class:`RibRiskModel` (returned unchanged) or a name such as
    ``"Larsson21"``, ``"THUMS41"`` or ``"GHBMC6"`` (see :data:`RIB_RISK_MODELS`
    and :data:`_RIB_MODEL_ALIASES`).
    """
    if isinstance(model, RibRiskModel):
        return model
    key = str(model).strip().lower().replace(" ", "").replace("_", "")
    key = _RIB_MODEL_ALIASES.get(key, key)
    try:
        return RIB_RISK_MODELS[key]
    except KeyError:
        known = ", ".join(sorted(RIB_RISK_MODELS))
        raise ValueError(
            f"unknown rib risk model {model!r}; use one of {known}") from None


#: Occupant ages (years) the rib IRFs are meant to be evaluated at. The fits are
#: age-extrapolations, not age-free, so the range is a real limit and not a
#: formality. The upper bound is where the PMHS data stop; below the lower bound
#: the frontal and lateral fits of Heo et al. (2026) diverge sharply, because
#: there is almost no young-subject data to hold them together.
#:
#: Heo et al. report their *greatest* confidence over roughly 55-80 years, where
#: the bulk of the PMHS data lie -- that is a confidence band, not the admissible
#: range. Larsson et al. (2021b) fit the underlying coupon data across 17-99
#: years, so evaluating a 30-year-old is meaningful; evaluating a newborn (the
#: age a forgotten ``age=`` argument produces) is not.
RIB_AGE_RANGE = (25.0, 80.0)


class RibAgeWarning(UserWarning):
    """A rib fracture risk was asked for outside :data:`RIB_AGE_RANGE`.

    Own category, so a deliberate age sweep past the ends can silence exactly
    this::

        warnings.filterwarnings("ignore", category=RibAgeWarning)
    """


class RibProcessingWarning(UserWarning):
    """A rib risk function is being used with strain processing it was not fit on.

    Its own category so a deliberate sweep can silence exactly this and nothing
    else::

        warnings.filterwarnings("ignore", category=RibProcessingWarning)
    """


#: ``strain_plane`` spellings that all mean the shell mid-plane (membrane)
#: strain, i.e. the mean of the two outer surfaces.
_PLANE_ALIASES = ("mid", "mid_average", "average", "center", "centre")


def normalise_strain_plane(plane: str) -> str:
    """Canonical ``strain_plane`` name (``"center"`` etc. -> ``"mid"``)."""
    p = str(plane).strip().lower()
    return "mid" if p in _PLANE_ALIASES else p


def normalise_strain_measure(measure: str) -> str:
    """Canonical ``strain_measure`` name (``"absolute"`` -> ``"abs"``)."""
    m = str(measure).strip().lower()
    return "abs" if m == "absolute" else m


def _model_for_coeffs(coeffs) -> RibRiskModel | None:
    """The named model a coefficient set belongs to, or ``None`` if it is custom.

    The coefficient dataclasses are frozen and compare by value, and every entry
    of :data:`RIB_RISK_MODELS` carries a distinct set, so this is a 1:1 lookup.
    """
    for model in RIB_RISK_MODELS.values():
        if type(coeffs) is type(model.coeffs) and coeffs == model.coeffs:
            return model
    return None


def resolve_rib_processing(model=None, *, coeffs=None, strain_measure=None,
                           strain_plane=None, mps_filter=None,
                           check_plane: bool = True) -> RibRiskModel:
    """Resolve a rib model and any explicit overrides into ONE consistent model.

    The rib IRFs are calibrated on a specific strain: which principal measure, at
    which shell surface, reduced by which percentile. Choosing a risk function
    and leaving the processing behind silently evaluates one model's IRF on
    another model's strain -- the Heo (2026) Weibull fit on the Larsson (2021)
    absolute-principal maximum, say, which is a different number entirely and a
    different fracture probability. This is the single place that pairs the two,
    so no caller has to remember to.

    Resolution order:

    1. ``model`` (a name or a :class:`RibRiskModel`) supplies everything.
    2. Otherwise ``coeffs``, if they belong to a known model
       (:data:`RIB_RISK_MODELS`), bring **that model's** processing with them --
       this is what stops ``coeffs=WEIBULL_COEFFS`` from inheriting Larsson's.
       Custom coefficients fall back to the Larsson processing.
    3. Otherwise the Larsson (2021) model.

    Any of ``strain_measure`` / ``strain_plane`` / ``mps_filter`` that is not
    ``None`` overrides the resolved model. Overriding is legitimate (a
    sensitivity study is exactly that), so a contradiction raises
    :class:`RibProcessingWarning` rather than an error -- but it does warn,
    because the overwhelmingly likelier cause is that the processing was simply
    forgotten. Filter that category to sweep quietly.

    Parameters
    ----------
    model : str or RibRiskModel, optional
        The named model, see :func:`rib_risk_model`.
    coeffs : LarssonCoeffs or WeibullCoeffs, optional
        Risk-function coefficients. Passing both ``model`` and *different*
        ``coeffs`` is an outright contradiction and raises.
    strain_measure, strain_plane, mps_filter : str, optional
        Explicit overrides; ``None`` means "take the model's".
    check_plane : bool
        Set ``False`` when ``strain_plane`` cannot apply anyway (a custom
        ``strain_vars`` surface), so it is not reported as a mismatch.

    Returns
    -------
    RibRiskModel
        The effective model: the coefficients plus the processing actually to be
        used. ``name`` carries the source model, marked when overridden.

    Examples
    --------
    Coefficients bring their own processing:

    >>> m = resolve_rib_processing(coeffs=WEIBULL_COEFFS)
    >>> m.strain_measure, m.mps_filter
    ('tensile', 'mps95')

    A name works the same way. An override is kept, and warns -- filtering
    :class:`RibProcessingWarning` is how a deliberate sweep stays quiet:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", RibProcessingWarning)
    ...     m = resolve_rib_processing("larsson21", mps_filter="mps95")
    >>> m.strain_measure, m.mps_filter
    ('tensile', 'mps95')
    """
    if model is not None:
        base = rib_risk_model(model)
        if coeffs is not None and not (type(coeffs) is type(base.coeffs)
                                       and coeffs == base.coeffs):
            raise ValueError(
                f"rib model {base.name!r} and the given coeffs disagree; pass "
                "one or the other (the model already carries its coefficients)")
    elif coeffs is not None:
        base = _model_for_coeffs(coeffs)
        if base is None:                    # custom fit: nothing to inherit from
            larsson = RIB_RISK_MODELS["larsson21"]
            base = RibRiskModel("custom coefficients", coeffs,
                                strain_measure=larsson.strain_measure,
                                strain_plane=larsson.strain_plane,
                                mps_filter=larsson.mps_filter)
    else:
        base = RIB_RISK_MODELS["larsson21"]

    effective = {
        "strain_measure": (base.strain_measure if strain_measure is None
                           else normalise_strain_measure(strain_measure)),
        "strain_plane": (base.strain_plane if strain_plane is None
                         else normalise_strain_plane(strain_plane)),
        "mps_filter": (base.mps_filter if mps_filter is None
                       else str(mps_filter).strip().lower()),
    }
    # Compare canonically, so "center" vs "mid" is not reported as a mismatch.
    canon = {"strain_measure": normalise_strain_measure,
             "strain_plane": normalise_strain_plane,
             "mps_filter": lambda v: str(v).strip().lower()}
    checked = {"strain_measure": strain_measure is not None,
               "strain_plane": strain_plane is not None and check_plane,
               "mps_filter": mps_filter is not None}
    mismatched = [
        f"{key}={effective[key]!r} (the model uses {getattr(base, key)!r})"
        for key, given in checked.items()
        if given and effective[key] != canon[key](getattr(base, key))
    ]
    name = base.name
    if mismatched:
        name = f"{base.name} [overridden]"
        warnings.warn(
            f"rib risk function {base.name!r} is calibrated on "
            f"strain_measure={base.strain_measure!r}, "
            f"strain_plane={base.strain_plane!r}, "
            f"mps_filter={base.mps_filter!r}, but this call overrides "
            + "; ".join(mismatched)
            + ". The IRF and its strain processing belong together -- if this "
              "is not a deliberate sensitivity study, pass model=... and let it "
              "set both; to sweep on purpose, filter RibProcessingWarning.",
            RibProcessingWarning, stacklevel=3)
    return RibRiskModel(name, base.coeffs, **effective)


#: Per-rib strain-reduction filters: name -> percentile over the rib's elements
#: (``"none"`` is the plain maximum, i.e. the 100th percentile).
MPS_FILTERS = {"none": 100.0, "mps99": 99.0, "mps98": 98.0, "mps95": 95.0,
               "mps90": 90.0, "mps80": 80.0}


def mps_reduce(peak_per_element, mps_filter: str = "none") -> float:
    """Reduce a rib's per-element peak strains to one value.

    Parameters
    ----------
    peak_per_element : array_like
        Per-element peak (over time) maximum principal strain for one rib.
    mps_filter : str
        A key of :data:`MPS_FILTERS`, case-insensitive: ``"none"`` (the maximum,
        i.e. the 100th percentile), or ``"MPS99"`` / ``"MPS98"`` / ``"MPS95"`` /
        ``"MPS90"`` / ``"MPS80"`` for that percentile. The percentile filters
        damp single-element outliers / mesh sensitivity; which one is right is
        set by whatever the risk function or published threshold was derived
        with, not by preference.

    Non-finite element peaks (``NaN`` / ``inf``) are IGNORED -- they come from
    shells without any measured strain (see ``unmeasured_shells``) or sentinel
    values written to ``elout``, and a single one must not poison the whole rib.
    Returns ``NaN`` only if *every* element is non-finite.

    Examples
    --------
    >>> mps_reduce([0.1, 0.2, 0.3], "none")
    0.3
    >>> round(mps_reduce([0.1, 0.2, 0.3, 0.4, 0.5], "MPS95"), 3)
    0.48
    >>> mps_reduce([0.04, float("nan"), 0.03], "none")   # NaN element ignored
    0.04
    """
    peak = np.asarray(peak_per_element, dtype=float)
    if peak.size == 0:
        raise ValueError("no elements to reduce")
    pct = MPS_FILTERS.get(str(mps_filter).lower())
    if pct is None:
        raise ValueError(
            f"unknown mps_filter {mps_filter!r}; use one of "
            f"{', '.join(sorted(MPS_FILTERS))}"
        )
    finite = peak[np.isfinite(peak)]
    if finite.size == 0:
        return float("nan")     # every element non-finite (e.g. all deleted)
    return float(finite.max() if pct >= 100.0 else np.percentile(finite, pct))


#: The two Peak Virtual Power formulations, see :func:`virtual_power`.
PVP_VARIANTS = ("tensor", "principal")


def strain_rate(time, strain) -> np.ndarray:
    """Time derivative of a strain history, ``d(strain)/dt``, along the state axis.

    ``elout`` carries no strain-rate channel, so the rate has to be differentiated
    from the strain history: central differences in the interior, one-sided at the
    ends, on the (possibly non-uniform) ``time`` vector.

    The result is therefore only as good as the binout output interval -- a coarse
    ``dt`` under-resolves the rate and quietly depresses any criterion built on it.
    Differentiation also amplifies noise, which is why
    :meth:`.InjuryExtractor.prepare_pvp` offers to CFC-filter the strain first.

    Parameters
    ----------
    time : array_like
        Time vector, shape ``(n_states,)``.
    strain : array_like
        Strain history, shape ``(n_states, ...)``; differentiated along axis 0.

    Examples
    --------
    >>> import numpy as np
    >>> strain_rate([0.0, 1.0, 2.0], np.array([[0.0], [0.2], [0.4]])).ravel()
    array([0.2, 0.2, 0.2])
    """
    strain = np.asarray(strain, dtype=float)
    # Non-uniform is fine here (the formula takes the vector itself), but not
    # non-monotonic: a repeated instant divides by zero, and a step backwards
    # flips the sign of the rate over that span. Neither announces itself.
    time = check_monotonic_time(time, what="time")
    if time.size < 2:
        return np.zeros_like(strain)
    time = np.asarray(time, dtype=float)
    rate = _gradient_states(strain, time)
    # An eroded element is non-finite from its erosion on, and the central
    # difference at its last state reaches into that: the backward difference
    # there instead, so the rate -- and PVP -- keeps the state the element was
    # last measured in. And a state without a strain has no rate, whatever its
    # neighbours (a value written again after the deletion) would make of it.
    edge = ~np.isfinite(rate)
    if edge.any():
        measured = np.isfinite(strain)
        rate[~measured] = np.nan
        edge &= measured
        edge[0] = False
        at = np.nonzero(edge)
        if len(at[0]):
            before = (at[0] - 1, *at[1:])
            rate[at] = (strain[at] - strain[before]) / np.diff(time)[at[0] - 1]
    return rate


def _gradient_states(f: np.ndarray, time: np.ndarray) -> np.ndarray:
    """``np.gradient(f, time, axis=0)``, bit for bit, with fewer temporaries.

    The same formula in the same order -- the uniform spacing branch when every
    step is exactly equal, the second-order non-uniform stencil otherwise, and
    first-order one-sided ends (``edge_order=1``) -- so the result is identical
    to numpy's, which the tests hold it to. What differs is that numpy builds
    the interior as ``a*f0 + b*f1 + c*f2`` in one expression, five full-size
    temporaries of an ``(n_states, n_elem)`` array; this writes into the output
    and keeps one. On a 100 000-element brain that is half the time of PVP's
    differentiation, and the difference between it fitting in memory or not
    once the output interval is fine.
    """
    out = np.empty_like(f)
    dx = np.diff(time)
    if f.shape[0] > 2:
        mid = out[1:-1]
        if np.all(dx == dx[0]):
            np.subtract(f[2:], f[:-2], out=mid)
            mid /= 2.0 * dx[0]
        else:
            dx1, dx2 = dx[:-1], dx[1:]
            shape = (-1,) + (1,) * (f.ndim - 1)
            a = (-(dx2) / (dx1 * (dx1 + dx2))).reshape(shape)
            b = ((dx2 - dx1) / (dx1 * dx2)).reshape(shape)
            c = (dx1 / (dx2 * (dx1 + dx2))).reshape(shape)
            np.multiply(a, f[:-2], out=mid)
            term = b * f[1:-1]
            mid += term
            np.multiply(c, f[2:], out=term)
            mid += term
    out[0] = (f[1] - f[0]) / dx[0]
    out[-1] = (f[-1] - f[-2]) / dx[-1]
    return out


def virtual_power(time, stress, strain, *, variant: str = "tensor",
                  engineering_shear: bool = False) -> np.ndarray:
    """Virtual power density -- the rate of mechanical work per unit volume.

    The quantity behind the Peak Virtual Power (PVP) criterion of Neal-Sturgess
    ("The relationship of AIS to Peak Virtual Power", IRCOBI 2001; "A thermomechanical
    theory of impact trauma", Proc. IMechE Part D 216(D11), 2002). Trauma is treated
    as a dissipative process on an irreversible-thermodynamics footing, and the
    criterion follows from the rate-dependent 2nd law: injury severity is proportional
    to the peak rate of entropy production, i.e. the peak of the virtual power
    (:func:`pvp`) -- not a peak strain. Bastien, Neal-Sturgess et al. carried it into
    FE human body models and calibrated it to AIS in the Organ Trauma Model (OTM).

    This returns the power *density*; mapping it to an AIS score is the OTM
    calibration, which is not implemented here.

    Two formulations, chosen with *variant*:

    ``"tensor"`` (default)
        The full double contraction of the stress and strain-rate tensors::

            p = σ:ε̇ = σxx·ε̇xx + σyy·ε̇yy + σzz·ε̇zz
                      + 2·(σxy·ε̇xy + σyz·ε̇yz + σzx·ε̇zx)

        i.e. the complete stress power, including the shear work.

    ``"principal"``
        The principal-strain form: the maximum principal stress times the rate of
        the maximum principal strain, ``p = σ₁·ε̇₁``. ``ε̇₁`` is the derivative of
        the max-principal-strain history (the MPS rate), not the max principal of
        the rate tensor. Ignores the shear work and any misalignment between the
        principal stress and strain directions, so it is not the same number as
        the tensor form -- pick the one your reference threshold was derived with.

    Positive where the tissue is being loaded, negative while it unloads.

    Parameters
    ----------
    time : array_like
        Time vector, shape ``(n_states,)``.
    stress, strain : sequence of array_like
        The six components ``(xx, yy, zz, xy, yz, zx)``, each ``(n_states, n_elem)``,
        as written to ``elout``.
    variant : {'tensor', 'principal'}
        The formulation, see above.
    engineering_shear : bool
        Set when the *strain* off-diagonals are engineering shears ``γ = 2ε``
        rather than tensor components (halves them first). Only affects
        ``"tensor"``; ``elout`` writes tensor components, so the default is False.

    Returns
    -------
    numpy.ndarray
        Virtual power density, shape ``(n_states, n_elem)``, in the model's units
        (stress x rate -- e.g. GPa/ms in kg-mm-ms; see
        :attr:`UnitSystem.power_unit` to scale to W/m³).

    Examples
    --------
    >>> import numpy as np
    >>> t = np.array([0.0, 1.0])
    >>> z = np.zeros((2, 1))
    >>> sxx = np.array([[2.0], [2.0]])          # constant uniaxial stress
    >>> exx = np.array([[0.0], [0.1]])          # strain ramping at 0.1 / time unit
    >>> virtual_power(t, (sxx, z, z, z, z, z), (exx, z, z, z, z, z)).ravel()
    array([0.2, 0.2])
    """
    if variant not in PVP_VARIANTS:
        raise ValueError(f"unknown PVP variant {variant!r}; "
                         f"use one of {', '.join(PVP_VARIANTS)}")
    if len(stress) != 6 or len(strain) != 6:
        raise ValueError("stress and strain each need the six components "
                         "(xx, yy, zz, xy, yz, zx)")

    if variant == "principal":
        # Both tensors whole: a principal value is a property of all six
        # components at once, so there is nothing to stream here.
        sigma1 = max_principal_from_components(
            *[np.asarray(c, dtype=float) for c in stress])
        eps1 = max_principal_from_components(
            *[np.asarray(c, dtype=float) for c in strain])
        return sigma1 * strain_rate(time, eps1)

    # accumulate component by component, so only one strain-rate array is live at
    # a time -- the brain arrays are (n_states, n_elem) and holding six of them on
    # top of the stresses and strains is what makes this criterion memory-hungry.
    #
    # *stress* and *strain* are indexed rather than listed up front, so a caller
    # that can produce a component on demand -- prepare_pvp reads one straight
    # out of the binout -- never has twelve of them in memory at once. A plain
    # list of arrays still works and costs nothing extra.
    #
    # And each component is worked in blocks of elements, as it arrives: the
    # rate, the product with the stress and the sum all happen on a block the
    # size of a cache rather than on the whole (n_states, n_elem) array, and
    # the component is only ever held in the precision it was read in. The
    # arithmetic per element is the loop below unchanged -- an element's power
    # does not depend on any other element's -- so the result is too; what
    # goes is the six float64 copies of a float32 binout and their temporaries,
    # which were most of this criterion's time and nearly all of its memory.
    time = check_monotonic_time(time, what="time")
    power = None
    for i in range(6):
        eps = np.asarray(strain[i])
        sig = np.asarray(stress[i])
        if power is None:
            power = np.empty(np.broadcast_shapes(eps.shape, sig.shape),
                             dtype=float)
        width = _block_width(power)
        for start in range(0, power.shape[-1] if power.ndim > 1 else 1, width):
            block = (np.s_[:, start:start + width] if power.ndim > 1
                     else np.s_[:])
            term = (strain_rate(time, eps[block]) if time.size >= 2
                    else np.zeros(eps[block].shape))
            if engineering_shear and i >= 3:
                term *= 0.5
            term *= sig[block]
            if i >= 3:
                term *= 2.0                 # σxy·ε̇xy appears twice in σ:ε̇
            if i == 0:
                power[block] = term
            else:
                power[block] += term
        del eps, sig                # before the next component is read
    return power


#: How many values of one ``(n_states, n_elem)`` component :func:`virtual_power`
#: works on at a time -- a float64 block of 4 MB, which stays in cache through
#: the rate, the product and the sum.
_POWER_BLOCK_VALUES = 1 << 19


def _block_width(power: np.ndarray) -> int:
    """How many element columns of *power* make one block (at least one)."""
    if power.ndim < 2:
        return 1
    return max(1, _POWER_BLOCK_VALUES // max(power.shape[0], 1))


def pvp(power, mps_filter: str = "none") -> float:
    """Peak Virtual Power: the peak of a virtual-power density over time and elements.

    Takes each element's peak over time, then reduces those with ``mps_filter``
    (:func:`mps_reduce`): ``"none"`` is the plain maximum, ``"MPS95"`` / ``"MPS98"``
    the 95th / 98th percentile, which damp a single distorted element dominating
    the result.

    Parameters
    ----------
    power : array_like
        Virtual power density, shape ``(n_states, n_elem)`` (:func:`virtual_power`).
    mps_filter : str
        Element-peak reduction, see :func:`mps_reduce`.

    Examples
    --------
    >>> import numpy as np
    >>> p = np.array([[1.0, 5.0], [2.0, 4.0]])     # 2 states, 2 elements
    >>> pvp(p)
    5.0
    """
    power = np.asarray(power, dtype=float)
    if power.ndim != 2:
        raise ValueError("power must be (n_states, n_elem)")
    peak = np.where(np.isfinite(power), power, -np.inf).max(axis=0)
    return mps_reduce(peak, mps_filter)


def poisson_binomial_pmf(probs) -> np.ndarray:
    """PMF of the number of successes among independent Bernoulli trials.

    Each rib fractures independently with its own probability ``probs[i]``, so
    the rib count follows the Poisson-binomial distribution (a plain binomial
    only if all ``probs`` are equal). Computed exactly by convolving the per-rib
    ``(1 - p, p)`` mass functions.

    The independence is an ASSUMPTION OF THE FRAMEWORK, not of this function,
    and its own authors flag it -- Heo et al. (2026): "the joint probability
    model employed here [...] inherently assumes that each fracture is an
    independent event. In reality, the probability of fracture in any individual
    rib is likely related to the probability of fracture elsewhere in the
    ribcage, via the intra-subject bone strength as well as the structural
    integrity of the ribcage." There is no accepted alternative, so this is what
    the criterion computes; treat the spread of the count distribution as the
    part that assumption most affects.

    Parameters
    ----------
    probs : array_like
        Per-rib fracture probabilities, shape ``(n,)``. A ``NaN`` probability (a
        rib without a measured strain) makes the whole PMF ``NaN`` -- an unknown
        trial leaves every count unknown.

    Returns
    -------
    numpy.ndarray
        ``pmf[k] = P(exactly k fractures)`` for ``k = 0 .. n``; sums to 1
        (all ``NaN`` if a probability is).

    Examples
    --------
    >>> poisson_binomial_pmf([0.5, 0.5]).tolist()
    [0.25, 0.5, 0.25]
    """
    probs = np.atleast_1d(np.asarray(probs, dtype=float))
    if np.isnan(probs).any():
        return np.full(probs.size + 1, np.nan)
    pmf = np.zeros(probs.size + 1)
    pmf[0] = 1.0
    for p in probs:
        # new[k] = old[k]*(1-p) + old[k-1]*p; RHS evaluated before assignment
        pmf[1:] = pmf[1:] * (1.0 - p) + pmf[:-1] * p
        pmf[0] *= 1.0 - p
    return pmf


def _parse_endpoint(ep) -> tuple[str, int, bool]:
    """Resolve an endpoint spec entry to ``(label, k, is_tail)``.

    ``3`` / ``"3"`` -> exact count ``P(NFR=3)``; ``"3+"`` or ``(3, "+")`` ->
    the tail ``P(NFR>=3)``. A count is not negative: ``ValueError`` otherwise
    (a negative ``k`` would index the PMF from its end).
    """
    if isinstance(ep, str):
        s = ep.strip()
        if s.endswith("+"):
            k, tail = int(s[:-1]), True
        else:
            k, tail = int(s), False
    elif isinstance(ep, (tuple, list)):
        k = int(ep[0])
        tail = len(ep) > 1 and str(ep[1]).strip() in ("+", ">=")
    else:
        k, tail = int(ep), False
    if k < 0:
        raise ValueError(f"rib-fracture endpoint {ep!r}: the count must be >= 0")
    return ((f"P(NFR>={k})" if tail else f"P(NFR={k})"), k, tail)


def endpoint_probabilities(pmf, endpoints=(1, 2, "3+")) -> list[tuple[str, float]]:
    """Pick point / tail probabilities out of a count PMF.

    Each entry of ``endpoints`` is an exact count (``k`` -> ``P(NFR=k)``) or a
    ``"k+"`` tail (-> ``P(NFR>=k)``). Returns ``(label, probability)`` pairs.
    """
    pmf = np.asarray(pmf, dtype=float)
    n = pmf.size - 1
    out: list[tuple[str, float]] = []
    unknown = bool(np.isnan(pmf).any())      # an unmeasured rib: every count is unknown
    for ep in endpoints:
        label, k, tail = _parse_endpoint(ep)
        if unknown:
            prob = float("nan")
        elif tail:
            prob = float(pmf[k:].sum()) if k <= n else 0.0
        else:
            prob = float(pmf[k]) if 0 <= k <= n else 0.0
        out.append((label, prob))
    return out


@dataclass
class RibFractureResult:
    """Result of a :func:`rib_fracture` evaluation.

    Attributes
    ----------
    probabilities : numpy.ndarray
        Per-rib fracture probability ``p_i``.
    expected_nfr : float
        Expected number of fractured ribs (``sum_i p_i``).
    pmf : numpy.ndarray
        ``P(NFR = k)`` for ``k = 0 .. n_ribs``.
    endpoints : list of (str, float)
        Requested count endpoints as ``(label, probability)`` pairs.
    labels : list of str, optional
        Per-rib labels aligned with ``probabilities`` / ``strains``.
    strains : numpy.ndarray, optional
        Per-rib reduced strain that fed the risk function. ``NaN`` for a rib
        without any measured strain (see ``unmeasured``).
    age : float, optional
        Occupant age the risk was evaluated at (for labelling sweeps).
    unmeasured : numpy.ndarray of bool, optional
        Per-rib flag: ``True`` where no shell of the rib has a finite strain
        (missing data, not erosion), so its strain, probability and every
        aggregate over the ribs are ``NaN``. ``n_unmeasured`` counts them.
    unmeasured_shells : numpy.ndarray of int, optional
        Per rib, the shells without a measured strain (no finite value before
        any deletion, or never written). A rib with some of them is judged on
        the rest; one with all of them is ``unmeasured``. Set by the extractor,
        which is what sees the shells; :func:`rib_fracture` is handed one strain
        per rib.
    eroded_shells : numpy.ndarray of int, optional
        Per rib, the shells that eroded during the run (finite, then
        non-finite). They count up to their erosion and not after; erosion is
        not a fracture. A rib whose shells all eroded is still scored on those
        strains. Set by the extractor.
    model : str, optional
        Name of the risk model the strains were processed and scored with (see
        :func:`resolve_rib_processing`), marked ``[overridden]`` when the strain
        processing was not the model's own. Provenance: the same rib strains
        mean different probabilities under different IRFs, so a reported number
        is not interpretable without it.
    strain_measure, strain_plane, mps_filter : str, optional
        The strain processing actually applied, resolved from ``model``. Carried
        so a caller can label the number without re-deriving what the model
        would have chosen -- mirrors :class:`MpsResult`.
    """

    probabilities: np.ndarray
    expected_nfr: float
    pmf: np.ndarray
    endpoints: list = field(default_factory=list)
    labels: list | None = None
    strains: np.ndarray | None = None
    age: float | None = None
    unmeasured: np.ndarray | None = None
    unmeasured_shells: np.ndarray | None = None
    eroded_shells: np.ndarray | None = None
    model: str | None = None
    strain_measure: str | None = None
    strain_plane: str | None = None
    mps_filter: str | None = None

    @property
    def n_unmeasured(self) -> int:
        """How many ribs have no measured strain, so their probability is ``NaN``."""
        return 0 if self.unmeasured is None else int(np.count_nonzero(self.unmeasured))

    def risk_of_exactly(self, k: int) -> float:
        """``P(NFR = k)``."""
        return float(self.pmf[k]) if 0 <= k < self.pmf.size else 0.0

    def risk_of_at_least(self, k: int) -> float:
        """``P(NFR >= k)`` (1 for ``k <= 0``)."""
        k = max(int(k), 0)
        return float(self.pmf[k:].sum()) if k < self.pmf.size else 0.0


def rib_fracture(strain_per_rib, age: float, *, coeffs: RibRiskCoeffs = LARSSON_COEFFS,
                 endpoints=(1, 2, "3+"), labels=None) -> RibFractureResult:
    """Number-of-fractured-ribs criterion from per-rib strains (Forman framework).

    Maps each rib's strain through the risk function of ``coeffs`` (the
    log-normal :func:`larsson_rib_risk` for :class:`LarssonCoeffs`, or the Weibull
    :func:`weibull_rib_risk` for :class:`WeibullCoeffs`) to a fracture
    probability, then aggregates over the ribs as independent Bernoulli trials
    (the Poisson-binomial distribution) into the expected number of fractured
    ribs and the requested count endpoints. That independence is an assumption
    the framework's own authors flag as unrealistic -- see
    :func:`poisson_binomial_pmf`; ``expected_nfr`` is unaffected by it (a sum of
    probabilities needs no independence), the count endpoints are not.

    Parameters
    ----------
    strain_per_rib : array_like
        One (reduced, maximum/tensile principal) strain per rib, shape ``(n_ribs,)``.
    age : float
        Occupant age in years. Outside :data:`RIB_AGE_RANGE` (25-80) the result
        is an extrapolation and raises :class:`RibAgeWarning`.
    coeffs : LarssonCoeffs or WeibullCoeffs
        Risk-function coefficients. Defaults to the log-normal Larsson fit; pass a
        :class:`WeibullCoeffs` (e.g. :data:`WEIBULL_COEFFS`) for the Heo (2026)
        HBM-tuned Weibull IRF.
    endpoints : sequence
        Count endpoints to report; ``k`` -> ``P(NFR=k)``, ``"k+"`` ->
        ``P(NFR>=k)`` (default ``(1, 2, "3+")``).
    labels : sequence of str, optional
        Per-rib labels, kept on the result for reporting.

    Notes
    -----
    A rib whose strain is ``NaN`` has no measured strain (no shell with a finite
    value -- missing data, not erosion; an eroded shell counts up to its
    erosion, see the extractor). Its probability is ``NaN``, and so are
    ``expected_nfr``, the PMF and the endpoints, with a warning naming the rib.
    Scoring it 0 would call the least-known rib the safest, scoring it 1 would
    invent a fracture. It is flagged on the result as ``unmeasured``.

    Returns
    -------
    RibFractureResult

    Examples
    --------
    >>> import numpy as np
    >>> r = rib_fracture([0.02, 0.03, 0.05], age=45.0)
    >>> round(r.expected_nfr, 3) == round(float(r.probabilities.sum()), 3)
    True
    >>> round(float(r.pmf.sum()), 6)
    1.0

    A rib without any measured strain makes the aggregates ``NaN``:

    >>> r = rib_fracture([0.02, float("nan")], age=45.0)
    >>> bool(np.isnan(r.expected_nfr)), r.n_unmeasured
    (True, 1)
    """
    lo, hi = RIB_AGE_RANGE
    if not lo <= float(age) <= hi:
        warnings.warn(
            f"rib fracture evaluated at age {float(age):g}, outside the "
            f"{lo:g}-{hi:g} year range the IRFs are meant for; the risk is an "
            "extrapolation of the fit rather than a reading of it"
            + (" (age defaults to 0 -- was it meant to be set?)"
               if float(age) == 0.0 else ""),
            RibAgeWarning, stacklevel=2)
    strain_per_rib = np.atleast_1d(np.asarray(strain_per_rib, dtype=float))
    probs = np.atleast_1d(coeffs.risk(strain_per_rib, age))
    unmeasured = np.isnan(strain_per_rib)
    if unmeasured.any():
        probs = np.where(unmeasured, np.nan, probs)
        names = [(labels[i] if labels is not None and i < len(labels) else f"#{i}")
                 for i in np.flatnonzero(unmeasured)]
        logger.warning(
            "Rib fracture: %d rib(s) without any measured strain (%s): their "
            "probability, the expected NFR and the endpoints are NaN",
            len(names), ", ".join(map(str, names)))
    pmf = poisson_binomial_pmf(probs)
    return RibFractureResult(
        probabilities=probs,
        expected_nfr=float(probs.sum()),
        pmf=pmf,
        endpoints=endpoint_probabilities(pmf, endpoints),
        labels=list(labels) if labels is not None else None,
        strains=strain_per_rib,
        age=float(age),
        unmeasured=unmeasured,
    )
