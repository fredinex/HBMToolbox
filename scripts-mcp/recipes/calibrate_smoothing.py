"""Find smoothing settings for parts: try plans, report the best (changes nothing).

Parameters
----------
parts : list of int
    Part ids.
angle : float or None
    Feature angle in degrees: edges sharper than this are kept. Give one for an
    angular surface (e.g. 45).
tolerance : float or None
    How far a node that is not a spike may move off the surface, in model
    units (default a tenth of the mean edge length).
reference : str or None
    Path of a mesh with the same node ids: the plan closest to it wins.

The best plan's values go to smooth_parts as they are printed.
"""


def run(deck, *, parts, angle=None, tolerance=None, reference=None):
    from pathlib import Path

    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import calibrate_smoothing

    ref = None
    if reference is not None:
        path = Path(reference).expanduser()
        if not path.is_file():
            raise SystemExit(f"no reference deck at {path}")
        ref = read(path)
    fit = calibrate_smoothing(deck, [int(p) for p in parts],
                              angle=None if angle is None else float(angle),
                              tolerance=None if tolerance is None else float(tolerance),
                              reference=ref)
    print(fit.text())
    if fit.result is not None:
        plan = {k: v for k, v in fit.plan.items()}
        print(f"smooth_parts params: {dict(parts=list(parts), **plan)}")
