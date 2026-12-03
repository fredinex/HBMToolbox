"""Request specs for :meth:`InjuryExtractor.run` -- one per injury metric.

Each spec is a small dataclass bundling the parameters of one metric, so a
caller describes *what* to compute once and :meth:`InjuryExtractor.run` does a
single extraction pass over the binout, returning the matching result objects
(:class:`~HBMToolbox.InjuryExtractor.criteria.HicResult` etc.) in a
:class:`~HBMToolbox.InjuryExtractor.extractor.Report`.

Defaults assume the kg-mm-ms unit system (see
:mod:`HBMToolbox.InjuryExtractor.criteria`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .criteria import (
    CHEST_DEFLECTION_CFC,
    DAMAGE_BETA,
    NODAL_COMPONENTS,
    RibRiskCoeffs,
    rib_risk_model,
)


@dataclass
class HicSpec:
    """Request a HIC evaluation for a head node (see :meth:`.InjuryExtractor.hic`).

    ``window``, ``g``, and ``time_unit`` default to ``None``, meaning "inherit
    from the :class:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor`'s
    ``unit_system``". Pass explicit values to override the unit system for this
    spec only.
    """

    node: int
    window: float | None = None
    g: float | None = None
    time_unit: float | None = None
    cfc: int | None = None


@dataclass
class BricSpec:
    """Request a BrIC evaluation for a head node (see :meth:`.InjuryExtractor.bric`).

    ``critical`` and ``time_unit`` default to ``None``, meaning "inherit from
    the :class:`~HBMToolbox.InjuryExtractor.extractor.InjuryExtractor`'s
    ``unit_system``". Pass explicit values to override.
    """

    node: int
    critical: tuple | None = None
    cfc: int | None = None
    time_unit: float | None = None


@dataclass
class DamageSpec:
    """Request a DAMAGE evaluation for a head node (see :meth:`.InjuryExtractor.damage`).

    ``cfc`` defaults to **60**, which Euro NCAP TB 035 prescribes for this
    criterion: DAMAGE is driven by the derivative of the angular velocity, and
    the derivative of an unfiltered velocity is mostly noise.

    ``window`` is ``(t_start, t_end)`` in model time units. The default rates
    the whole history, which is *not* the protocol -- see
    :func:`~HBMToolbox.InjuryExtractor.criteria.damage_window` for the interval
    Euro NCAP asks for and why a late secondary head contact matters.

    ``euroncap_window=True`` asks for that interval instead: the extractor
    reads the head node's x acceleration and the upper-neck cross-section's x
    force (``neck_section``, a ``*DATABASE_CROSS_SECTION`` id), filters both at
    ``neck_cfc`` and finds the window with ``damage_window``. It then needs
    ``neck_section`` and ``head_mass`` (kg, the HBM's own head) and ignores
    ``window``. The x axes are the head's local x (TB 035): the node output
    and the section must be in that system, or the contact is judged along
    the wrong axis. ``neck_cfc`` defaults to 1000, the class Euro NCAP TB 021
    (v4.1, section 2.2) gives THOR's head acceleration and upper-neck forces.
    """

    node: int
    cfc: int | None = 60
    window: tuple | None = None
    time_unit: float | None = None
    beta: float = DAMAGE_BETA
    euroncap_window: bool = False
    neck_section: int | None = None
    head_mass: float | None = None
    neck_cfc: int | None = 1000


@dataclass
class CsdmSpec:
    """Request a CSDM evaluation over brain elements (see :meth:`.InjuryExtractor.csdm`)."""

    part_ids: list | None = None
    element_ids: list | None = None
    threshold: float = 0.15
    strain_vars: tuple | None = None
    branch: tuple = ("elout", "solid")


@dataclass
class RibfxSpec:
    """Request a rib-fracture evaluation (see :meth:`.InjuryExtractor.rib_fracture`).

    A rib may be defined either by a shell/part ``*SET`` id (``rib_sets``) or
    directly by the part id(s) of its cortical bone (``rib_parts``); usually one
    part defines a rib, but two or three may be given. The two inputs may be
    mixed (each entry is one rib) and both are aggregated together.

    The rib IRF is model-specific -- each is calibrated on one particular strain
    -- so set ``model`` and the risk function and its strain processing arrive
    together (:func:`.criteria.resolve_rib_processing`)::

        RibfxSpec(rib_parts=ribs, age=45.0, model="GHBMC6")

    The processing fields below default to ``None``, meaning "take the model's";
    setting one overrides it, and a value that contradicts the model warns.
    :meth:`set_risk_function` is the older, equivalent spelling. With neither,
    the model is Larsson (2021).
    """

    rib_sets: list = field(default_factory=list)
    rib_parts: list = field(default_factory=list)
    #: Occupant age in years; see :data:`.criteria.RIB_AGE_RANGE` (25-80).
    age: float = 0.0
    #: Occupant ages to evaluate. When more than one is given the risk is
    #: computed for each (sharing a single strain extraction), yielding one
    #: result per age. Defaults to the single ``age`` above.
    ages: tuple | None = None
    #: The rib-fracture model -- ``"Larsson21"``, ``"PMHS"``, ``"THUMS41"``,
    #: ``"GHBMC6"`` and the ``_frontal`` / ``_lateral`` variants (see
    #: :data:`.criteria.RIB_RISK_MODELS`). Supplies the risk function *and* the
    #: strain processing it was calibrated on. ``None`` -> Larsson (2021).
    model: str | None = None
    #: Per-rib strain reduction; ``None`` takes the model's.
    mps_filter: str | None = None
    endpoints: tuple = (1, 2, "3+")
    #: Shell strain location; ``None`` takes the model's.
    strain_plane: str | None = None
    #: Per-element principal-strain measure: ``"tensile"`` (every built-in
    #: model) or ``"abs"`` (older practice, no model selects it). ``None`` takes
    #: the model's. See :func:`.criteria.principal_strain_measure`.
    strain_measure: str | None = None
    strain_vars: tuple | None = None
    branch: tuple = ("elout", "shell")
    #: Risk-function coefficients, as an alternative to ``model``: the
    #: log-normal :class:`.criteria.LarssonCoeffs` or a Weibull
    #: :class:`.criteria.WeibullCoeffs` (Heo 2026 HBM fit). A known set brings
    #: its model's strain processing with it. Prefer ``model``.
    coeffs: RibRiskCoeffs | None = None

    def age_list(self) -> tuple:
        """The ages to evaluate (``ages`` if given, else the single ``age``)."""
        return tuple(self.ages) if self.ages else (self.age,)

    def set_risk_function(self, model) -> RibfxSpec:
        """Configure this spec from a named rib-risk model.

        Equivalent to passing ``model=`` to the constructor, kept because it
        chains. ``model`` is a name -- ``"Larsson21"``, ``"PMHS"``, ``"THUMS41"``,
        ``"GHBMC6"``, or a ``_frontal`` / ``_lateral`` variant (case-insensitive,
        see :data:`.criteria.RIB_RISK_MODELS`) -- or a
        :class:`.criteria.RibRiskModel`. Sets ``coeffs``, ``strain_measure``,
        ``strain_plane`` and ``mps_filter`` to the model's recommended defaults;
        each remains individually overridable afterwards. Returns ``self`` so it
        can be chained. Example::

            spec = RibfxSpec(rib_parts=[...]).set_risk_function("GHBMC6")
            spec.mps_filter = "none"      # override just the filter (warns)
        """
        m = rib_risk_model(model)
        self.model = m
        self.coeffs = m.coeffs
        self.strain_measure = m.strain_measure
        self.strain_plane = m.strain_plane
        self.mps_filter = m.mps_filter
        return self


@dataclass
class MpsSpec:
    """Request an MPS criterion evaluation (see :meth:`.InjuryExtractor.mps`).

    The MPS criterion is the peak first principal strain over all selected
    elements and time states, optionally reduced with ``mps_filter`` (``"none"``
    = element-wise maximum; ``"MPS95"`` / ``"MPS98"`` = 95th/98th percentile of
    per-element peak strains, see :data:`.criteria.MPS_FILTERS`).
    """

    part_ids: list | None = None
    element_ids: list | None = None
    threshold: float | None = None
    mps_filter: str = "none"
    strain_vars: tuple | None = None
    branch: tuple = ("elout", "solid")


@dataclass
class PvpSpec:
    """Request a PVP evaluation (see :meth:`.InjuryExtractor.pvp`).

    Peak Virtual Power: the peak rate of mechanical work per unit volume over the
    selected elements and time states, optionally reduced with ``mps_filter``
    (``"none"`` = element-wise maximum; ``"MPS95"`` / ``"MPS98"`` = 95th / 98th
    percentile, see :data:`.criteria.MPS_FILTERS`).

    ``variant`` picks the formulation -- ``"tensor"`` for the full ``σ:ε̇``
    contraction, ``"principal"`` for ``σ₁·ε̇₁`` -- and applies at read time, since
    it decides what the stress and strain tensors are reduced to.

    ``cfc`` CFC-filters the strains before they are differentiated into a rate;
    ``threshold`` is in model units (compare ``result.value_si`` for W/m³).
    """

    part_ids: list | None = None
    element_ids: list | None = None
    threshold: float | None = None
    mps_filter: str = "none"
    variant: str = "tensor"
    strain_vars: tuple | None = None
    stress_vars: tuple | None = None
    cfc: int | None = None
    branch: tuple = ("elout", "solid")


@dataclass
class SecforcSpec:
    """Request a cross-section force/moment evaluation (see :meth:`.InjuryExtractor.secforc`).

    Reads the three force and three moment components from ``secforc`` in the
    binout for the specified cross-section and compares peak resultant magnitudes
    against optional limits. The cross-section must be defined with
    ``*DATABASE_CROSS_SECTION_*`` and its output requested with
    ``*DATABASE_SECFORC`` in the LS-DYNA input deck.

    ``cfc`` filters the components before the peaks are taken; see
    :meth:`.InjuryExtractor.secforc` for which class a cross-section wants and
    why the default is not one.
    """

    section_id: int
    force_limit: float | None = None
    moment_limit: float | None = None
    #: Override the three force-component channel names (default: ``SECFORC_FORCE``
    #: from :mod:`~HBMToolbox.InjuryExtractor.extractor`).
    force_vars: tuple | None = None
    #: Override the three moment-component channel names (default: ``SECFORC_MOMENT``).
    moment_vars: tuple | None = None
    #: CFC class for the force/moment channels; ``None`` leaves them raw.
    cfc: int | None = None
    #: Seconds per time unit for ``cfc``; ``None`` takes the unit system's.
    time_unit: float | None = None


@dataclass
class TibiaIndexSpec:
    """Request a Tibia Index evaluation from a cross-section
    (see :meth:`.InjuryExtractor.tibia_index`).

    The Tibia Index is computed from the axial force and resultant bending moment
    at the cross-section, normalised by their respective critical values:

    ``TI(t) = |F_axial(t)| / Fc + M_bending(t) / Mc``

    The criterion passes when the peak over time is ≤ 1.0.  The cross-section
    forces and moments are read from ``secforc`` (requires ``*DATABASE_SECFORC``
    and ``*DATABASE_CROSS_SECTION_*`` in the LS-DYNA input deck).
    """

    section_id: int
    #: Critical (limit) axial compressive force ``Fc`` in model force units.
    force_critical: float
    #: Critical (limit) bending moment ``Mc`` in model moment units.
    moment_critical: float
    #: Index of the axial force component in the force array ``[Fx, Fy, Fz]``.
    #: Defaults to 2 (z-component) -- the tibia axis in most HBM orientations.
    axial_index: int = 2
    #: Indices of the two bending moment components in ``[Mx, My, Mz]``.
    #: The two non-torsional moments; defaults to ``(0, 1)`` (x and y).
    bending_indices: tuple = (0, 1)
    #: CFC class for the cross-section loads. The Tibia Index is **defined on
    #: CFC 600** (SAE J211 / FMVSS 208); ``None`` evaluates the raw channels,
    #: reads high by however much the section rings, and warns
    #: (:class:`.criteria.TibiaFilterWarning`) -- the default is unfiltered, as
    #: it is everywhere in this package, and the warning is what says so.
    cfc: int | None = None
    #: Seconds per time unit for ``cfc``; ``None`` takes the unit system's.
    time_unit: float | None = None
    force_vars: tuple | None = None
    moment_vars: tuple | None = None


@dataclass
class ChestDeflectionSpec:
    """Request a chest-deflection evaluation (see :meth:`.InjuryExtractor.chest_deflection`).

    ``points`` is one ``(chest_node, spine_node)`` pair per measuring point:
    one pair for a single-point chest (sternum to spine, as a Hybrid III
    measures it), four for THOR's upper/lower, left/right layout
    (:data:`.criteria.CHEST_POINTS_4`). Any other number works too; ``labels``
    names them, and defaults to those two layouts' names where it can.

    Both nodes have to be written to ``nodout``
    (``*DATABASE_HISTORY_NODE``), with ``*_coordinate`` channels -- or, given
    a deck, ``*_displacement`` channels added to its ``*NODE`` positions.

    ``cfc`` defaults to **180**, the class chest deflection is defined on;
    ``limit`` is in model length units.
    """

    points: tuple
    labels: tuple | None = None
    limit: float | None = None
    cfc: int | None = CHEST_DEFLECTION_CFC
    #: Seconds per time unit for ``cfc``; ``None`` takes the unit system's.
    time_unit: float | None = None


@dataclass
class NodalHistorySpec:
    """Request a node's history (see :meth:`.InjuryExtractor.nodal_history`).

    ``quantity`` is ``"displacement"``, ``"velocity"`` or ``"acceleration"``;
    ``components`` any of ``"x"``, ``"y"``, ``"z"`` and ``"resultant"``. The
    node has to be written to ``nodout`` (``*DATABASE_HISTORY_NODE``).
    Unfiltered unless ``cfc`` is given.
    """

    node: int
    quantity: str = "acceleration"
    components: tuple = NODAL_COMPONENTS
    cfc: int | None = None
    #: Seconds per time unit for ``cfc``; ``None`` takes the unit system's.
    time_unit: float | None = None
