"""Clean up part surfaces: put back nodes pushed out of the surface, even out distorted elements.

Parameters
----------
parts : list of int
    Part ids (shell or solid; a solid's free surface is smoothed).
angle : float or None
    Feature angle in degrees: edges sharper than this are kept. Give one for an
    angular surface (e.g. 45); without it a shell part is smoothed as a whole.
spikes : float or None
    Put back nodes standing out of the surface by more than this many edge
    lengths beyond their neighbours (0.1 is a good start); null skips it.
length : float or None
    With iterations: remove unevenness shorter than this (model units).
iterations : int
    Taubin smoothing passes (0 skips them).
tangential : int
    In-surface passes that even out skewed or warped elements without changing
    the shape (10 is a good start).

Run calibrate_smoothing first to find the values. Prints element-quality
findings before and after; fails, and makes no version, when the result has
more findings than the input.
"""


def run(deck, *, parts, angle=None, spikes=0.1, length=None, iterations=0, tangential=10):
    from HBMToolbox.Tools import smooth_surface

    try:
        report = smooth_surface(deck, [int(p) for p in parts],
                                angle=None if angle is None else float(angle),
                                spikes=None if spikes is None else float(spikes),
                                length=None if length is None else float(length),
                                iterations=int(iterations), tangential=int(tangential))
    except ValueError as exc:
        raise SystemExit(f"{exc} -- the run fails and makes no version") from None
    print(report.text())
    if report.after.issues > report.before.issues:
        raise SystemExit("the smoothing added quality findings -- the run fails and makes "
                         "no version")
