"""Fill the body a closed set of shell parts encloses with tetrahedra.

Parameters
----------
hull_parts : list of int
    The shell parts that together close one body. Their shells and nodes stay.
part : int or None
    An existing solid part the tets join. Null makes a new part, which needs
    material and gets a section of its own (ELFORM 13).
material : int or None
    Id of the new part's material, already in the deck. The hull's is not taken for it.
title : str or None
    Title of the new part.
size : float or None
    Edge length of the elements wanted, e.g. 5: the surface is meshed anew in triangles of
    that size first, then the body filled at the same size. The tets then have nodes of
    their own, not the shells'. Null: they stand on the shells as they are.
max_volume : float or None
    Largest tet wanted (model length unit cubed); null: the size follows size or the hull.
min_dihedral : float
    Smallest dihedral angle wanted, degrees.
max_seconds : float
    Time for the meshing: 50000 tets to a size take about 15 s. Standing on the shells, a
    hull of 5000 triangles takes a minute or two, a regular one (cylinder, box) far longer:
    give those a size. The viewer is busy meanwhile.
accept_quality : bool
    Take a mesh that misses max_volume or min_dihedral -- only when the user says so.
    A mesh with gaps, overlaps or inverted elements is never taken.
ids_from : int or None
    Where the new node and element ids begin, e.g. 12000000: the lowest free ids from there
    on (ids in use are stepped over). Null: the usual new ids.

Fails, and makes no version, when the parts do not close one body: the message names
the shells at fault (open edges, crossings ...), which are to be repaired first.
"""


def run(deck, *, hull_parts, part=None, material=None, title=None, size=None,
        max_volume=None, min_dihedral=10.0, max_seconds=120.0, accept_quality=False,
        ids_from=None):
    from HBMToolbox.Tools.tetmesh import compute_fill
    from HBMToolbox.Tools.tetmesh.fill import check_target

    try:
        check_target(deck, part, material=material, title=title, beside=int(hull_parts[0]))
        fill = compute_fill(deck, hull_parts, max_volume=max_volume,
                            size=None if size is None else float(size),
                            min_dihedral=float(min_dihedral), max_seconds=float(max_seconds))
        report = fill.apply(deck, part, material=material, title=title,
                            accept_quality=bool(accept_quality), ids_from=ids_from)
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{exc}\n-- the run fails and makes no version") from None
    print(fill.text())
    print(report.text())
