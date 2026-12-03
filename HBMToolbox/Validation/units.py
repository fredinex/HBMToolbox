"""The unit systems the catalogue names, and conversion between their units.

A case states the model's unit system in ``HBM_characteristics_<HBM>.csv``
(``s_mm_ton``, ``ms_mm_kg``) and the tests' units in its configuration (ms,
kN, mm). This is the little table between the two; it knows the quantities the
evaluation handles (time, length, force, mass, energy) and nothing else.

>>> convert(1.0, "force", "N", "kN")
0.001
>>> model_unit("ms_mm_kg", "force")
'kN'
"""

from __future__ import annotations

#: Size of each unit in SI, by quantity.
_SI = {
    "time": {"s": 1.0, "ms": 1e-3},
    "length": {"m": 1.0, "mm": 1e-3},
    "force": {"N": 1.0, "kN": 1e3},
    "mass": {"kg": 1.0, "t": 1e3, "g": 1e-3},
    "energy": {"J": 1.0, "mJ": 1e-3, "kJ": 1e3},
    "dimensionless": {"": 1.0, "-": 1.0, "%": 1.0},
}

#: The model units of each unit system the catalogue uses.
UNIT_SYSTEMS = {
    "s_mm_ton": {"time": "s", "length": "mm", "force": "N", "mass": "t", "energy": "mJ"},
    "ms_mm_kg": {"time": "ms", "length": "mm", "force": "kN", "mass": "kg", "energy": "J"},
}

QUANTITIES = tuple(_SI)


def model_unit(unit_system: str, quantity: str) -> str:
    """The unit of *quantity* in *unit_system*."""
    try:
        system = UNIT_SYSTEMS[unit_system]
    except KeyError:
        raise ValueError(f"unit system {unit_system!r} is not one of "
                         f"{', '.join(UNIT_SYSTEMS)}") from None
    if quantity == "dimensionless":
        return ""
    try:
        return system[quantity]
    except KeyError:
        raise ValueError(f"no {quantity!r} in the unit systems; "
                         f"known: {', '.join(QUANTITIES)}") from None


def factor(quantity: str, source: str, target: str) -> float:
    """What a value in *source* units is multiplied by to be in *target* units."""
    try:
        table = _SI[quantity]
    except KeyError:
        raise ValueError(f"unknown quantity {quantity!r}; known: {', '.join(QUANTITIES)}") from None
    for unit in (source, target):
        if unit not in table:
            raise ValueError(f"unknown {quantity} unit {unit!r}; known: {', '.join(table)}")
    return table[source] / table[target]


def convert(value, quantity: str, source: str, target: str):
    """*value* (scalar or array) from *source* to *target* units."""
    return value * factor(quantity, source, target)
