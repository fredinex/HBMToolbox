"""Translate, rotate or scale parts, elements or nodes, in the global axes or a local system.

Parameters
----------
operation : str
    ``"translate"``, ``"rotate"`` (three angles), ``"rotate_about"`` (one angle
    about a vector) or ``"scale"``.
values : list of float
    translate: ``[dx, dy, dz]`` in model units. rotate: ``[rx, ry, rz]`` in
    degrees, about the fixed X, then Y, then Z axis. scale: ``[sx, sy, sz]``,
    all positive (a negative factor is a reflection, which this does not do).
axis : list of float
    rotate_about: the direction ``[ax, ay, az]`` of the line (any length).
angle : float
    rotate_about: degrees, right-handed about ``axis``.
parts : list of int
    Part ids to move.
elements : dict
    Element ids by family, ``{"shell": [1, 2], "solid": [7]}``.
nodes : list of int
    Node ids to move.
centre : list of float
    The **global** point rotate, rotate_about and scale work about (default the
    origin).
csys : int
    A ``*DEFINE_COORDINATE_*`` id whose axes the directions -- the offset, the
    angles' axes, ``axis``, the factors -- are given in; 0 is the global one.
radius : float
    Radius of influence in model units (0: none). With one, the nodes within it
    of a moved node take a share of the same move, fading to nothing at the
    radius -- a transition zone, so the move does not stretch the elements at
    its edge.
same_part : bool
    With ``radius``: only interpolate nodes of the parts that contain the moved
    nodes (for ``parts`` selected: those parts), not a neighbour that merely
    lies within the radius.

Moves every node the parts, elements and nodes use. A node shared with
something not selected moves too, and that is stretched: the count is printed,
and it is where a smoothing step is wanted. A beam's global offset and
orientation vectors turn and scale with it, and a local system defined by nodes
moves with them.
"""

from HBMToolbox.Tools import (
    coordinate_system,
    orient,
    rotation,
    rotation_about,
    scaling,
    selection_nodes,
    translation,
)

_OPERATIONS = ("translate", "rotate", "rotate_about", "scale")


def run(deck, *, operation, values=None, axis=None, angle=None, parts=(), elements=None,
        nodes=(), centre=(0.0, 0.0, 0.0), csys=0, radius=0.0, same_part=False):
    if operation not in _OPERATIONS:
        raise SystemExit(f"operation is one of {', '.join(_OPERATIONS)}, not {operation!r}")
    frame = None
    if csys:
        try:
            frame = coordinate_system(deck, int(csys))
        except (KeyError, ValueError) as exc:
            raise SystemExit(f"coordinate system {csys}: {exc}") from None
    centre = [float(v) for v in centre]
    if operation == "rotate_about":
        if axis is None or angle is None:
            raise SystemExit("rotate_about needs axis and angle")
        matrix = rotation_about([float(v) for v in axis], float(angle), centre=centre,
                                frame=frame)
    else:
        if values is None:
            raise SystemExit(f"{operation} needs values (three numbers)")
        values = [float(v) for v in values]
        matrix = {"translate": lambda: translation(values, frame=frame),
                  "rotate": lambda: rotation(values, centre=centre, frame=frame),
                  "scale": lambda: scaling(values, centre=centre, frame=frame)}[operation]()
    try:
        chosen = selection_nodes(deck, parts=[int(p) for p in parts], elements=elements,
                                 nodes=[int(n) for n in nodes])
        if not len(chosen):
            raise ValueError("nothing is selected: give parts, elements or nodes")
        zone = {"radius": float(radius),
                "same_part": [int(p) for p in parts] if same_part and parts and not nodes
                and not elements else bool(same_part)} if radius else {}
        report = orient(deck, matrix, chosen.node_ids, **zone)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    where = f" in coordinate system {csys}" if csys else ""
    print(f"{operation}{where}: {chosen.describe()}")
    print(report.summary())
