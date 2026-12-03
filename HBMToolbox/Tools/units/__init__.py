"""HBMToolbox.Tools.units -- convert an LS-DYNA model between unit systems.

A keyword deck states no units. Every number in it is a pure number, and what
it means comes from the (mass, length, time) system the analyst worked in --
so ``210.0`` is Young's modulus of steel in ``kg-mm-ms`` and a rubber in
``t-mm-s``, and converting a model is multiplying each value by the factor its
*dimension* implies. The dimensions are the whole problem: a
``*MAT_PIECEWISE_LINEAR_PLASTICITY`` card holds a density, two stresses, a
strain, a time and a strain rate in eight columns, and each converts by a
different factor.

    >>> from HBMToolbox.DynaParser import read                  # doctest: +SKIP
    >>> from HBMToolbox.Tools.units import convert_deck         # doctest: +SKIP
    >>> deck = read("model.k")                                  # doctest: +SKIP
    >>> report = convert_deck(deck, "kg-mm-ms", "t-mm-s")       # doctest: +SKIP
    >>> print(report.summary())                                 # doctest: +SKIP
    >>> deck.write_structured("converted/")                     # doctest: +SKIP

The three pieces
----------------

:mod:`~HBMToolbox.Tools.units.dimension`
    :class:`Dimension` (exponents over mass, length, time and temperature),
    :class:`UnitSystem` and the named systems. Pure arithmetic.
:mod:`~HBMToolbox.Tools.units.catalog`
    Which dimension each keyword field has, and what the curve behind each
    curve-referencing field carries on its axes. All of the knowledge, none of
    the machinery -- and the file to edit when a field needs classifying.
:mod:`~HBMToolbox.Tools.units.convert`
    :func:`convert_deck`, which walks a model applying the second through the
    first, and the report saying what it did not touch.

What it will not do
-------------------
Guess. A load curve reached from a field the catalog does not classify, a
parameter used as two different quantities, a material constant whose units
follow its fit rather than its card -- each is left exactly as it was and
named in the report. Read
:attr:`~HBMToolbox.Tools.units.convert.UnitConversionReport.ok` (nothing
contradicted itself) *and*
:attr:`~HBMToolbox.Tools.report.CheckReport.complete` (nothing was left
behind) before trusting a converted deck; ``report.summary()`` states both.
"""

from __future__ import annotations

from .catalog import (
    CURVE_USES,
    FIELD_DIMENSIONS,
    FROM_USE,
    REVIEW,
    CurveUse,
    curve_use_of,
    dimension_of,
    dimensional_fields,
    keyword_fields,
)
from .convert import UnitConversionReport, UnitConverter, convert_deck
from .dimension import (
    ACCELERATION,
    AREA,
    AREA_DENSITY,
    DAMPING,
    DENSITY,
    ENERGY,
    ENERGY_DENSITY,
    ENERGY_PER_DEGREE,
    FORCE,
    INERTIA,
    LENGTH,
    LINE_DENSITY,
    MASS,
    MOMENT,
    NONE,
    PER_VELOCITY,
    RATE,
    ROTARY_DAMPING,
    ROTARY_STIFFNESS,
    SECOND_MOMENT,
    SPECIFIC_HEAT,
    STIFFNESS,
    STRESS,
    STRESS_IMPULSE,
    SYSTEMS,
    TEMPERATURE,
    TIME,
    VELOCITY,
    VISCOSITY,
    VOLUME,
    Dimension,
    UnitSystem,
    system,
    system_names,
)

__all__ = [
    "convert_deck", "UnitConverter", "UnitConversionReport",
    "Dimension", "UnitSystem", "SYSTEMS", "system", "system_names",
    "FIELD_DIMENSIONS", "CURVE_USES", "CurveUse", "REVIEW", "FROM_USE",
    "keyword_fields", "dimensional_fields", "dimension_of", "curve_use_of",
    "NONE", "MASS", "LENGTH", "TIME", "TEMPERATURE", "AREA", "VOLUME",
    "SECOND_MOMENT", "VELOCITY", "ACCELERATION", "RATE", "DENSITY",
    "AREA_DENSITY", "LINE_DENSITY", "FORCE", "MOMENT", "ENERGY", "STRESS",
    "STIFFNESS", "ROTARY_STIFFNESS", "DAMPING", "ROTARY_DAMPING", "INERTIA",
    "VISCOSITY", "STRESS_IMPULSE", "ENERGY_DENSITY", "PER_VELOCITY",
    "SPECIFIC_HEAT", "ENERGY_PER_DEGREE",
]
