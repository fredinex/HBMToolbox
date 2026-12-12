"""Mesh a beam, plate, tube or cylinder in hexahedra or tets: a section swept along an axis.

Parameters
----------
section : dict or list
    {"rectangle": [width, height]}, {"circle": diameter}, {"tube": [outer, inner
    diameter]}, {"i_section": [height, width, web, flange, fillet radius]}, each about the
    origin; or a list of [u, v] points, any closed outline.
length : float
    Along the axis.
size : float
    Edge length of the elements. A wall thinner than this gets one element: for bending
    take a third of the thinnest wall.
material : int or None
    Id of the new part's material, already in the deck (add_elastic_material makes one).
part : int or None
    An existing solid part to add to, instead of material and title.
title : str or None
    Title of the new part.
holes : list
    [u, v, diameter] of round holes through the section, along the axis.
layers : int or None
    Elements along the axis; null: length / size. For hexahedra only.
elements : str
    "hexa" (with pentahedra where the outline asks for them) or "tetra": the surface is
    meshed in triangles of the size first, then the body filled.
max_seconds : float
    Time for the tets: 50000 take about 15 s, 120000 a minute and a half. The viewer is busy
    meanwhile.
axis : str
    "x", "y" or "z". The section's u, v are then y, z / z, x / x, y.
origin : list of float
    Where the section's origin goes; the body runs from there along the axis.
elform : int or None
    Element formulation of the new part's section; null: 1 for hexahedra, 13 for tets.
ids_from : int or None
    Where the new node and element ids begin, e.g. 12000000: the lowest free ids from there
    on (ids in use are stepped over). Null: the usual new ids.

The new nodes are the body's own, not joined to anything the deck has. For other shapes (a
revolved body, several blocks, shell walls) or to share nodes with parts that are there
(onto=) write a script with Tools.blockmesh.
"""


def run(deck, *, section, length, size, material=None, part=None, title=None, holes=(),
        layers=None, elements="hexa", max_seconds=300.0, axis="z", origin=(0.0, 0.0, 0.0),
        elform=None, ids_from=None):
    from HBMToolbox.Tools import blockmesh, tetmesh
    from HBMToolbox.Tools.tetmesh.fill import check_target

    if elements not in ("hexa", "tetra"):
        raise SystemExit(f'elements is "hexa" or "tetra", not {elements!r}')
    try:
        face = blockmesh.section_face(section, float(size), holes)
        layers = max(1, round(float(length) / float(size))) if layers is None else int(layers)
        mesh = blockmesh.extrude(face, float(length), layers).along(axis).moved(origin)
        if elements == "tetra":
            check_target(deck, part, material=material, title=title)
            fill = tetmesh.compute_body(mesh.points, mesh.skin(), float(size),
                                        max_seconds=float(max_seconds))
            made = fill.text()
            report = fill.apply(deck, part, material=material, title=title,
                                elform=13 if elform is None else int(elform),
                                ids_from=ids_from)
        else:
            made = mesh.check().text()
            report = blockmesh.add_mesh(deck, mesh, part, material=material, title=title,
                                        elform=1 if elform is None else int(elform),
                                        ids_from=ids_from)
    except ValueError as exc:
        raise SystemExit(f"{exc}\n-- the run fails and makes no version") from None
    print(made)
    print(report.text())
