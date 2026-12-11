"""Mesh a beam, plate, tube or cylinder in hexahedra: a section swept along an axis.

Parameters
----------
section : dict or list
    {"rectangle": [width, height]}, {"circle": diameter}, {"tube": [outer, inner
    diameter]}, {"i_section": [height, width, web, flange, fillet radius]}, each about the
    origin; or a list of [u, v] points, any closed outline.
length : float
    Along the axis.
size : float
    Element size in the section. A wall thinner than this gets one element: for bending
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
    Elements along the axis; null: length / size.
axis : str
    "x", "y" or "z". The section's u, v are then y, z / z, x / x, y.
origin : list of float
    Where the section's origin goes; the body runs from there along the axis.
elform : int
    Element formulation of the new part's section.

Where the outline asks for it there are a few pentahedra among the hexahedra. The new nodes
are the body's own, not joined to anything the deck has. For other shapes (a revolved
body, several blocks) write a script with Tools.blockmesh.
"""


def run(deck, *, section, length, size, material=None, part=None, title=None, holes=(),
        layers=None, axis="z", origin=(0.0, 0.0, 0.0), elform=1):
    from HBMToolbox.Tools import blockmesh

    try:
        face = blockmesh.section_face(section, float(size), holes)
        layers = max(1, round(float(length) / float(size))) if layers is None else int(layers)
        mesh = blockmesh.extrude(face, float(length), layers).along(axis).moved(origin)
        report = blockmesh.add_mesh(deck, mesh, part, material=material, title=title,
                                    elform=int(elform))
    except ValueError as exc:
        raise SystemExit(f"{exc}\n-- the run fails and makes no version") from None
    print(mesh.check().text())
    print(report.text())
