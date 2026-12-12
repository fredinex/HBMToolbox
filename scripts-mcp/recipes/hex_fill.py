"""Fill the body a closed set of shell parts encloses with hexahedra (overlay grid, pillow layer).

Parameters
----------
hull_parts : list of int
    The shell parts that together close one body. Their shells and nodes stay.
size : float
    Edge length of the elements wanted, e.g. 5. The body needs to be a few elements thick:
    walls under about 2 sizes get no element.
part : int or None
    An existing solid part the hexahedra join. Null makes a new part, which needs material
    and gets a section of its own.
material : int or None
    Id of the new part's material, already in the deck. The hull's is not taken for it.
title : str or None
    Title of the new part.
margin : float
    Depth of the inner grid below the surface, in sizes (the pillow layer's thickness).
axis : list of 3 floats or None
    A direction one grid axis follows, e.g. a muscle's fibre direction. Null: the body's
    principal axes, so a long body is meshed along its length.
wedges : bool
    Merge outer nodes that crowd together where the body is thin or sharp, so that the poor
    hexahedra there become pentahedra -- only in closed rings, never pyramids. Default on.
accept_quality : bool
    Take a mesh whose smallest scaled Jacobian is under 0.3 -- only when the user says so.
ids_from : int or None
    Where the new node and element ids begin, e.g. 12000000: the lowest free ids from there
    on (ids in use are stepped over). Null: the usual new ids.

The elements have nodes of their own, not the shells'. Sharp convex edges and thin rims are not
captured well: the report says when the mesh does not follow the body (volume, faces), and the
deck is then not changed. Fails, and makes no version, when the parts do not close one body (the
message names the shells at fault) or no cell fits in it at this size.
"""


def run(deck, *, hull_parts, size, part=None, material=None, title=None, margin=0.3,
        wedges=True, axis=None, accept_quality=False, ids_from=None):
    from HBMToolbox.Tools.gridmesh import compute_fill
    from HBMToolbox.Tools.tetmesh.fill import check_target

    try:
        check_target(deck, part, material=material, title=title, beside=int(hull_parts[0]))
        fill = compute_fill(deck, hull_parts, float(size), margin=float(margin),
                            wedges=bool(wedges),
                            frame="principal" if axis is None else [float(a) for a in axis])
        report = fill.apply(deck, part, material=material, title=title,
                            accept_quality=bool(accept_quality), ids_from=ids_from)
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{exc}\n-- the run fails and makes no version") from None
    print(fill.text())
    print(report.text())
