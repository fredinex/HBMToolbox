"""Which body the model is, and the limits published for it.

An injury limit is not a property of a criterion. The Tibia Index passes at
1.0 for everyone, but the forces it normalises by are the tibia's, and a
95th-percentile male tibia carries a quarter more than a 50th-percentile one
before it breaks -- so the *same* evaluation on the *same* section is a pass
on one body model and a fail on another. Reading a criterion without knowing
which occupant it was measured on is reading half of it.

So the occupant is a session-level choice, beside the unit system, and for
much the same reason: both are statements about what the numbers in the deck
*mean*, and neither can be read off the results.

**It is a label and a seed, not a conversion.** An assessment does not switch
bodies: a percentile is a different model, whose node and part ids are its
own, so an M95 run is a different keyword deck and a different assessment file
-- ``M50-eval.json``, ``M95-eval.json`` -- rather than the same one
read differently. Each therefore carries **one** set of limits and thresholds,
like any other parameter. What this choice does is say which body the document
is about, and fill a *new* evaluation in with that body's published limits so
they do not have to be looked up.

Those limits are stated in SI -- newtons and newton-metres -- and converted
into the model's units on the way in (:func:`profile_values`). A critical
force of 35.9 kN is ``35.9`` in kg-mm-ms and ``35900`` in t-mm-s, and the
table should say the physical value once rather than one number per system.

"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class Occupant:
    """One body the criteria can be read against."""

    #: Key stored in a template and in the session.
    id: str
    #: What the picker shows.
    label: str
    #: The longer reading, for the tooltip.
    description: str
    #: ``{criterion id: {parameter: value in SI}}``. Empty for a criterion
    #: this occupant has no published limits for -- which is not the same as
    #: a limit of zero, and is why an absent entry fills nothing in.
    limits: dict[str, dict[str, float]] = dataclasses.field(default_factory=dict)


#: Critical axial force and bending moment for the Tibia Index, in N and N·m.
#: The three in general circulation; F50 is not among them -- see
#: :data:`OCCUPANTS`.
_TIBIA = {
    "M50": {"force_critical": 35.9e3, "moment_critical": 225.0},
    "M95": {"force_critical": 44.2e3, "moment_critical": 307.0},
    "F05": {"force_critical": 22.9e3, "moment_critical": 115.0},
}


#: The occupants a session can be about, in the order the picker shows them:
#: the mid-size male first, because it is what most studies are run on and
#: what a new session should start as.
#:
#: **F50 carries no tibia limits.** The three that do are the values in
#: general circulation; there is no equally established pair for the average
#: female, and inventing one would be worse than asking -- a critical force is
#: what a criterion divides by, so a plausible guess produces a plausible
#: wrong verdict. A Tibia Index added on an F50 session therefore starts with
#: its two critical values empty and says it cannot run until they are typed
#: in. They are then saved in that assessment's own file, where they can be
#: seen and reviewed.
OCCUPANTS: tuple[Occupant, ...] = (
    Occupant("M50", "M50 — mid-size male",
             "50th-percentile male: the body most published limits are "
             "stated for.",
             limits={"tibia": _TIBIA["M50"]}),
    Occupant("M95", "M95 — large male",
             "95th-percentile male.",
             limits={"tibia": _TIBIA["M95"]}),
    Occupant("F50", "F50 — mid-size female",
             "50th-percentile female. No tibia limits are filled in for it: "
             "there is no equally established pair, so they are asked for "
             "rather than guessed.",
             limits={}),
    Occupant("F05", "F05 — small female",
             "5th-percentile female.",
             limits={"tibia": _TIBIA["F05"]}),
)

#: What a session starts as.
DEFAULT = OCCUPANTS[0].id

_OCCUPANT_BY_ID = {occupant.id: occupant for occupant in OCCUPANTS}


#: Which model-unit factor each published limit is divided by to reach model
#: units. Named here rather than worked out where it is used, so that a limit
#: added to the table above without a factor fails loudly on the next test run
#: instead of silently arriving as a number in newtons.
_SI_UNIT: dict[str, str] = {
    "force_critical": "force_unit", "moment_critical": "moment_unit",
}


def occupant_by_id(occupant_id: str) -> Occupant:
    """The occupant named *occupant_id*, falling back to :data:`DEFAULT`."""
    return _OCCUPANT_BY_ID.get(occupant_id, _OCCUPANT_BY_ID[DEFAULT])


def occupant_choices() -> tuple[tuple[str, str], ...]:
    """``(value, label)`` pairs for the picker."""
    return tuple((occupant.id, occupant.label) for occupant in OCCUPANTS)


def profile_values(criterion_id: str, occupant_id: str,
                   unit_system) -> dict[str, float]:
    """*criterion_id*'s published limits for *occupant_id*, in model units.

    What a *new* evaluation of it starts filled in with. Empty where the
    occupant has no limits for that criterion, which is the ordinary case:
    most criteria have none at all, and F50 has none for the one that does.
    An empty answer fills nothing in and overwrites nothing.

    Examples
    --------
    >>> from HBMToolbox.InjuryExtractor import KG_MM_MS, T_MM_S
    >>> profile_values("tibia", "M50", KG_MM_MS)
    {'force_critical': 35.9, 'moment_critical': 225.0}
    >>> profile_values("tibia", "M50", T_MM_S)
    {'force_critical': 35900.0, 'moment_critical': 225000.0}
    >>> profile_values("tibia", "F50", KG_MM_MS)
    {}
    >>> profile_values("hic", "M50", KG_MM_MS)
    {}
    """
    limits = occupant_by_id(occupant_id).limits.get(criterion_id)
    if not limits:
        return {}
    return {name: value / getattr(unit_system, _SI_UNIT[name])
            for name, value in limits.items()}
