"""Unit conversion of curves, by the library's own unit systems.

``HBMToolbox.Tools.units`` knows three consistent systems (``kg-mm-ms``, ``t-mm-s``,
``kg-m-s``) and the dimension of each physical quantity; the factor between two systems for a
quantity is :meth:`UnitSystem.factor`. This only picks a quantity and two systems and hands
the library's factor back -- no table of factors is kept here, and the library is imported
only when asked. All three systems measure temperature in the same degree, so no
conversion with an offset exists and none is offered.
"""

from __future__ import annotations

import re

#: Quantity names offered, and the name of the library's dimension each stands for.
QUANTITIES = {
    "Length": "LENGTH", "Time": "TIME", "Mass": "MASS", "Velocity": "VELOCITY",
    "Acceleration": "ACCELERATION", "Angular velocity / rate": "RATE", "Force": "FORCE",
    "Moment": "MOMENT", "Energy": "ENERGY", "Stress / pressure": "STRESS",
}


def systems() -> list[str]:
    """The unit systems a conversion can start from or end in."""
    from HBMToolbox.Tools import units

    return units.system_names()


def factor(quantity: str, source: str, target: str) -> float:
    """The number a value of *quantity* in system *source* is multiplied by to be in *target*
    (``KeyError`` for an unknown quantity or system)."""
    from HBMToolbox.Tools import units

    if quantity not in QUANTITIES:
        raise KeyError(f"unknown quantity {quantity!r}; known: {', '.join(QUANTITIES)}")
    return float(units.system(source).factor(getattr(units, QUANTITIES[quantity]),
                                             units.system(target)))


def convert_curve(curve, axis: str, quantity: str, source: str, target: str) -> float:
    """Multiply the library's factor into the transform of *curve* on *axis* (``"x"`` or
    ``"y"``): scale and offset both, since the shown value is ``raw * scale + offset``.
    Returns the factor (1.0, and nothing done, for the same system on both sides)."""
    f = factor(quantity, source, target)
    if f == 1.0:
        return f
    values = [curve.x_scale, curve.x_offset, curve.y_scale, curve.y_offset]
    index = 0 if axis == "x" else 2
    values[index] *= f
    values[index + 1] *= f
    curve.set_transform(*values)
    return f


#: A result variable's name token and the quantity it is, the first token found
#: deciding ("dimensionless" converts by 1). Known weakness:
#: ``rx_velocity`` (an angular velocity in nodout) contains "veloc".
Y_QUANTITIES = (("angular_velocity", "Angular velocity / rate"),
                ("accel", "Acceleration"), ("veloc", "Velocity"),
                ("strain", "dimensionless"), ("eps_", "dimensionless"),
                ("displacement", "Length"), ("force", "Force"), ("moment", "Moment"),
                ("energy", "Energy"), ("stress", "Stress / pressure"),
                ("sig", "Stress / pressure"), ("pressure", "Stress / pressure"),
                ("mass", "Mass"))


def y_quantity(name: str) -> str | None:
    """The quantity of a result variable called *name* (a key of :data:`QUANTITIES`,
    or ``"dimensionless"``), or ``None`` when its name does not say.

    >>> y_quantity("x_force"), y_quantity("kinetic_energy"), y_quantity("eps_xx")
    ('Force', 'Energy', 'dimensionless')
    >>> y_quantity("time_step") is None
    True
    """
    name = name.lower()
    return next((quantity for token, quantity in Y_QUANTITIES if token in name), None)


#: A unit in brackets at the end of a column or curve name: ``HEAD_AX [g]``.
_BRACKET_UNIT = re.compile(r"\[\s*([^\]]+?)\s*\]\s*$")


def y_unit(name: str, system: str) -> str | None:
    """What the numbers of a curve called *name* are in, as a short text to compare: the
    unit in brackets at the end of the name (``[g]``, a test channel's), else the quantity
    its name says in the unit system *system*; ``None`` when neither says.

    >>> y_unit("HEAD_AX [g]", "kg-mm-ms"), y_unit("x_acceleration", "kg-mm-ms")
    ('g', 'Acceleration in kg-mm-ms')
    >>> y_unit("eps_xx", "t-mm-s"), y_unit("time_step", "kg-mm-ms") is None
    ('dimensionless', True)
    """
    match = _BRACKET_UNIT.search(name)
    if match:
        return match.group(1)
    quantity = y_quantity(name)
    if quantity is None:
        return None
    return quantity if quantity == "dimensionless" else f"{quantity} in {system}"


def mixed_y_units(curves) -> list[str]:
    """The different units (:func:`y_unit`) of *curves* on one y axis, when there are two or
    more -- a test channel in g beside a simulation in mm/ms², two runs read in different unit
    systems: numbers that look comparable and are not. Empty when they agree or say nothing.
    *curves* are (name, unit system) pairs."""
    seen: dict[str, None] = {}
    for name, system in curves:
        unit = y_unit(name, system)
        if unit is not None:
            seen.setdefault(unit, None)
    return list(seen) if len(seen) > 1 else []
