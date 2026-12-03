"""Set or scale a material value (density, Young's modulus, ...) for some parts only.

Parameters
----------
parts : list of int
    Part ids -- the parts whose material should change.
field : str
    The material card's field, lower case as in the LS-DYNA manual: ``ro``
    density, ``e`` Young's modulus, ``pr`` Poisson's ratio, ... A wrong name
    fails and lists the card's fields.
factor : float
    Multiply the current value (1.1 for "10 % more"). Give this or ``value``.
value : float
    The new value, in the model's units.

A material shared with parts not named is not changed for them: the named
parts get a copy of it under a new id, and the copy changes. The output says
which. Fails (the run makes no version) on an unknown part or field, or a
value set by a *PARAMETER -- ask the user whether to change the parameter,
which changes every part that uses it.
"""

from HBMToolbox.Tools import set_material_value


def run(deck, *, parts, field, factor=None, value=None):
    if not parts:
        raise SystemExit("no parts given -- nothing to change")
    try:
        edit = set_material_value(deck, parts, field, factor=factor, value=value)
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"{exc.args[0]} -- the run fails and makes no version") from None
    print(edit.text())
