"""Scale the shell thickness of parts by a factor, leaving every other part as it was.

Parameters
----------
parts : list of int
    Part ids.
factor : float
    The factor, e.g. 1.2 for 20 % thicker.

Scales per part, not per section: a section shared with other parts is left
alone, and the parts asked for get per-element thickness
(``*ELEMENT_SHELL_THICKNESS``) instead. Fails (the run makes no version) when a
part has no shells or no thickness to scale.
"""

from HBMToolbox.Tools import scale_shell_thickness


def run(deck, *, parts, factor):
    report = scale_shell_thickness(deck, {int(p): float(factor) for p in parts})
    print(report.summary())
    if not report.ok:
        raise SystemExit("not every part could be scaled -- the run fails and makes no version")
