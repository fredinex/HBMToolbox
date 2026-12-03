"""Convert the whole model from one unit system to another.

Parameters
----------
source : str
    The model's units now, e.g. ``"kg-mm-ms"``.
target : str
    The units wanted, e.g. ``"t-mm-s"``.

Fails (the run makes no version) unless every value could be converted.
Afterwards call check with units set to the target, or the material audit
judges the converted values in the old units.
"""

from HBMToolbox.Tools import convert_deck


def run(deck, *, source, target):
    report = convert_deck(deck, source, target)
    print(report.summary())
    print(f"now in {target}: call check(units={target!r})")
    if not (report.ok and report.complete):
        raise SystemExit("the conversion is not complete -- the run fails and makes no version")
