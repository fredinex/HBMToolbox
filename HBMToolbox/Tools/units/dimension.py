"""Physical dimensions and unit systems for LS-DYNA decks.

An LS-DYNA deck carries no units. Every number in it is a pure number whose
meaning comes from the (mass, length, time) system the analyst chose, so
converting a model between systems is not a matter of relabelling anything --
it is multiplying each value by the factor its *dimension* implies, and the
whole difficulty is knowing which dimension each field has.

This module is the arithmetic half of that: :class:`Dimension` is an exponent
tuple over the four independent bases (mass, length, time, temperature), and
:class:`UnitSystem` is a set of base units expressed in SI. A value of
dimension ``M^a L^b T^c K^d`` converts from system *S* to system *T* by

.. math::

    v_T = v_S \\left(\\frac{m_S}{m_T}\\right)^{a}
              \\left(\\frac{l_S}{l_T}\\right)^{b}
              \\left(\\frac{t_S}{t_T}\\right)^{c}
              \\left(\\frac{k_S}{k_T}\\right)^{d}

which is all :meth:`UnitSystem.factor` does. Nothing here knows about
keywords; :mod:`~HBMToolbox.Tools.units.catalog` says which field has which
dimension, and :mod:`~HBMToolbox.Tools.units.convert` applies it to a deck.

The named systems
-----------------

============  ======  ======  ====  =========================================
Name          Mass    Length  Time  Stress / force / density read as
============  ======  ======  ====  =========================================
``kg-mm-ms``  kg      mm      ms    GPa / kN / kg mm\\ :sup:`-3`
``t-mm-s``    tonne   mm      s     MPa / N  / t mm\\ :sup:`-3`
``kg-m-s``    kg      m       s     Pa  / N  / kg m\\ :sup:`-3`
============  ======  ======  ====  =========================================

The first two are the systems HBMs are built in; ``kg-m-s`` (plain SI) is
here because the machinery is dimensional rather than a hard-coded pair of
factor tables, and a third system costs one line. Anything else is a
:class:`UnitSystem` away.

Examples
--------
>>> from HBMToolbox.Tools.units import STRESS, DENSITY, system
>>> kgmmms, tmms = system("kg-mm-ms"), system("t-mm-s")
>>> kgmmms.factor(STRESS, tmms)          # 210 GPa -> 210000 MPa
1000.0
>>> kgmmms.factor(DENSITY, tmms)         # 7.85e-6 -> 7.85e-9
0.001
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "Dimension", "UnitSystem", "SYSTEMS", "system", "system_names",
    "NONE", "MASS", "LENGTH", "TIME", "TEMPERATURE", "AREA", "VOLUME",
    "SECOND_MOMENT", "VELOCITY", "ACCELERATION", "RATE", "DENSITY",
    "AREA_DENSITY", "LINE_DENSITY", "FORCE", "MOMENT", "ENERGY", "STRESS",
    "STIFFNESS", "ROTARY_STIFFNESS", "DAMPING", "ROTARY_DAMPING", "INERTIA",
    "VISCOSITY", "STRESS_IMPULSE", "ENERGY_DENSITY", "PER_VELOCITY",
    "SPECIFIC_HEAT", "ENERGY_PER_DEGREE",
]


@dataclass(frozen=True)
class Dimension:
    """The exponents of one physical quantity over the four bases.

    Dimensionless is the zero tuple (:data:`NONE`) and is a perfectly good
    answer -- a Poisson ratio, a friction coefficient, a strain and a flag are
    all of them, and saying so explicitly is what separates "this field needs
    no conversion" from "nobody has looked at this field yet".

    Attributes
    ----------
    mass, length, time, temperature : float
        The exponent of each base unit. Floats rather than ints so a
        square-root dimension stays expressible.

    Examples
    --------
    >>> FORCE / AREA == STRESS
    True
    >>> (LENGTH ** 3) == VOLUME
    True
    """

    mass: float = 0.0
    length: float = 0.0
    time: float = 0.0
    temperature: float = 0.0

    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(self.mass + other.mass, self.length + other.length,
                         self.time + other.time,
                         self.temperature + other.temperature)

    def __truediv__(self, other: Dimension) -> Dimension:
        return Dimension(self.mass - other.mass, self.length - other.length,
                         self.time - other.time,
                         self.temperature - other.temperature)

    def __pow__(self, power: float) -> Dimension:
        return Dimension(self.mass * power, self.length * power,
                         self.time * power, self.temperature * power)

    @property
    def dimensionless(self) -> bool:
        """Whether every exponent is zero (the value converts unchanged)."""
        return not (self.mass or self.length or self.time or self.temperature)

    def __str__(self) -> str:
        if self.dimensionless:
            return "1"
        parts = []
        for symbol, power in (("M", self.mass), ("L", self.length),
                              ("T", self.time), ("K", self.temperature)):
            if power:
                power = int(power) if power == int(power) else power
                parts.append(symbol if power == 1 else f"{symbol}^{power}")
        return ".".join(parts)


#: Dimensionless -- a ratio, a flag, a strain, a Poisson ratio, an exponent.
NONE = Dimension()

# The four bases.
MASS = Dimension(mass=1.0)
LENGTH = Dimension(length=1.0)
TIME = Dimension(time=1.0)
TEMPERATURE = Dimension(temperature=1.0)

# Geometry.
AREA = LENGTH ** 2
VOLUME = LENGTH ** 3
#: Second moment of area (a beam's ISS / ITT / J), L^4.
SECOND_MOMENT = LENGTH ** 4

# Kinematics.
VELOCITY = LENGTH / TIME
ACCELERATION = LENGTH / TIME ** 2
#: One over time: a frequency, an angular velocity, a strain rate, and the
#: decay constant of a Prony term -- all the same dimension, all converted
#: alike. Named for the general case because the fields that carry it are as
#: often a Cowper-Symonds *C* as a frequency.
RATE = TIME ** -1

# Mass distributions.
DENSITY = MASS / VOLUME
#: Non-structural mass per unit area (``*SECTION_SHELL`` MAREA).
AREA_DENSITY = MASS / AREA
#: Mass per unit length (``*MAT_SEATBELT`` MPUL, ``*SECTION_BEAM`` NSM).
LINE_DENSITY = MASS / LENGTH

# Statics.
FORCE = MASS * ACCELERATION
#: A moment, and equally an energy -- the two are the same dimension, and a
#: rotational stiffness (moment per radian) is a third name for it, radians
#: being dimensionless.
MOMENT = FORCE * LENGTH
ENERGY = MOMENT
STRESS = FORCE / AREA
#: Force per unit displacement (a translational spring).
STIFFNESS = FORCE / LENGTH
#: Moment per radian (a rotational spring).
ROTARY_STIFFNESS = MOMENT
#: Force per unit velocity (a translational dashpot).
DAMPING = FORCE / VELOCITY
#: Moment per unit angular velocity (a rotational dashpot).
ROTARY_DAMPING = MOMENT * TIME
#: Mass moment of inertia (``*PART_INERTIA`` IXX, ``*SECTION_BEAM`` INER).
INERTIA = MASS * AREA
#: Dynamic viscosity (``*MAT_NULL`` MU).
VISCOSITY = STRESS * TIME
#: The Tuler-Butcher stress impulse (``*MAT_ADD_EROSION`` IMPULSE, K\ :sub:`f`).
#:
#: Stress *squared* times time, not stress times time: the criterion is
#: ``integral( max(0, sigma_1 - sigma_th) ** 2 ) dt >= K_f``, and it is the
#: square inside the integral that fixes the dimension. Read as a plain stress
#: times time it converts by the wrong power, and kg-mm-ms to t-mm-s is exactly
#: where that hides: the two errors cancel to a factor of 1, so the value came
#: through the conversion unchanged and looked converted.
STRESS_IMPULSE = STRESS ** 2 * TIME
#: Energy per unit volume -- which is the dimension of a stress, but the two
#: are worth telling apart when reading a table (``*EOS_GRUNEISEN`` E0).
ENERGY_DENSITY = ENERGY / VOLUME
#: Time per unit length (``*CONTACT`` DC, the exponential decay coefficient,
#: is used as ``exp(-DC * v)`` so it is one over a velocity).
PER_VELOCITY = VELOCITY ** -1
#: Energy per unit mass per degree -- a specific heat (``*AIRBAG`` CV / CP,
#: "e.g. Joules/kg/K"). It reduces to a velocity squared over a temperature,
#: and the two HBM systems put a factor of a million between them: a heat
#: capacity of 700 in kg-mm-ms is 7e8 in t-mm-s, which is the sort of number
#: that looks like a typo and is not.
SPECIFIC_HEAT = ENERGY / MASS / TEMPERATURE
#: Energy per degree -- the molar heat-capacity coefficients of an inflator
#: gas (``*AIRBAG`` A, GASC), whose "per mole" is a count and does not scale.
ENERGY_PER_DEGREE = ENERGY / TEMPERATURE


@dataclass(frozen=True)
class UnitSystem:
    """A consistent (mass, length, time, temperature) system, stated in SI.

    Parameters
    ----------
    name : str
        How the system is written and asked for, e.g. ``"kg-mm-ms"``.
    mass, length, time : float
        The size of one base unit in SI (kg, m, s). ``kg-mm-ms`` is therefore
        ``mass=1.0, length=1e-3, time=1e-3``.
    temperature : float, optional
        The size of one degree, in kelvin. Both HBM systems use kelvin (or
        celsius, which is the same *size* of degree), so this is 1.0 and the
        temperature exponent falls out of every factor -- it is carried
        because ``*MAT_ADD_EROSION`` MXTMP and ``*INCLUDE_TRANSFORM`` FCTTEM
        exist, and a dimension system that cannot say "temperature" would
        have to call them dimensionless, which is a different claim.
    primer_units : tuple of str, optional
        What PRIMER's ``*UNITS`` keyword calls this system's three base units,
        so a deck carrying one can be updated rather than left lying. PRIMER's
        own spellings: the tonne is ``te``, not ``tonne`` or ``t``. Written in
        whichever case the card being updated already uses (see
        :meth:`~HBMToolbox.Tools.units.convert._Conversion._restate_units`).
    """

    name: str
    mass: float
    length: float
    time: float
    temperature: float = 1.0
    primer_units: tuple[str, str, str] = ()

    def factor(self, dim: Dimension, target: UnitSystem) -> float:
        """The number a value of dimension *dim* is multiplied by to reach *target*.

        Examples
        --------
        >>> system("kg-mm-ms").factor(TIME, system("t-mm-s"))   # 20 ms -> 0.02 s
        0.001
        >>> system("kg-mm-ms").factor(NONE, system("t-mm-s"))   # a ratio stays put
        1.0
        """
        return ((self.mass / target.mass) ** dim.mass
                * (self.length / target.length) ** dim.length
                * (self.time / target.time) ** dim.time
                * (self.temperature / target.temperature) ** dim.temperature)

    def __str__(self) -> str:
        return self.name


#: The systems that can be named. Keyed by their canonical name; :func:`system`
#: also accepts the spellings without separators (``kgmmms``, ``tmms``).
SYSTEMS: dict[str, UnitSystem] = {
    sys.name: sys for sys in (
        UnitSystem("kg-mm-ms", mass=1.0, length=1e-3, time=1e-3,
                   primer_units=("kg", "mm", "ms")),
        UnitSystem("t-mm-s", mass=1e3, length=1e-3, time=1.0,
                   primer_units=("te", "mm", "s")),
        UnitSystem("kg-m-s", mass=1.0, length=1.0, time=1.0,
                   primer_units=("kg", "m", "s")),
    )
}

#: Spellings that mean one of :data:`SYSTEMS`, so a command line can take the
#: name with or without its separators and in either case.
_ALIASES = {
    "kgmmms": "kg-mm-ms", "kg_mm_ms": "kg-mm-ms", "kgmms": "kg-mm-ms",
    "tmms": "t-mm-s", "t_mm_s": "t-mm-s", "tonne-mm-s": "t-mm-s",
    "tonnemms": "t-mm-s", "kgms": "kg-m-s", "kg_m_s": "kg-m-s", "si": "kg-m-s",
}


def system_names() -> list[str]:
    """The canonical names, in the order they are defined."""
    return list(SYSTEMS)


def system(name: str | UnitSystem) -> UnitSystem:
    """Look up a unit system by name (a :class:`UnitSystem` passes through).

    Raises
    ------
    KeyError
        If the name is not one of :func:`system_names` or their aliases -- with
        the known names in the message, since the usual cause is a spelling.
    """
    if isinstance(name, UnitSystem):
        return name
    key = str(name).strip().lower()
    key = _ALIASES.get(key, key)
    try:
        return SYSTEMS[key]
    except KeyError:
        raise KeyError(f"unknown unit system {name!r}; "
                       f"known: {', '.join(SYSTEMS)}") from None
