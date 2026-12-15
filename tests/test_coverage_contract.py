"""The Tools that used to return a default for input they could not handle now say so.

One test per finding of the coverage audit (TODO: "Audit the rest of the Tools
against the coverage contract"): each builds the input that was dropped in
silence and checks the tool's ``skipped`` names it.
"""

from __future__ import annotations

import numpy as np
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import (
    ClearanceProjector,
    KrigingControlPoints,
    KrigingInterpolator,
    MeshSmoother,
    Node2ShellProjector,
    SurfaceMesh,
)


def _node(nid, x, y, z) -> str:
    return f"{nid:>8}{float(x):>16}{float(y):>16}{float(z):>16}\n"


_QUAD = ("*NODE\n" + _node(1, 0, 0, 0) + _node(2, 1, 0, 0) + _node(3, 1, 1, 0)
         + _node(4, 0, 1, 0) + _node(5, 0, 0, 1) + _node(6, 1, 0, 1) + _node(7, 1, 1, 1)
         + _node(8, 0, 1, 1))


# -- SurfaceMesh ----------------------------------------------------------------------
def test_a_thick_shell_part_gets_a_surface() -> None:
    deck = read_string("*KEYWORD\n" + _QUAD + "*ELEMENT_TSHELL\n"
                       "       1       3       1       2       3       4       5       6"
                       "       7       8\n*END\n")
    mesh = SurfaceMesh.from_deck(deck)
    assert mesh.n_faces == 6 and mesh.complete
    assert set(mesh.face_kind.tolist()) == {SurfaceMesh.TSHELL}


def test_what_has_no_surface_is_named_not_dropped() -> None:
    deck = read_string("*KEYWORD\n" + _QUAD
                       + "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
                       "       2       1       1       2       3      99\n"
                       + "*ELEMENT_BEAM\n       5       2       1       2\n*END\n")
    mesh = SurfaceMesh.from_deck(deck, parts=[1, 2, 42])
    assert mesh.n_faces == 1
    reasons = {s.what: s.why for s in mesh.skipped}
    assert "does not define" in reasons["part 1: 1 face(s)"]
    assert reasons["part 2"] == "no surface: its elements are beam"
    assert reasons["part 42"] == "has no elements in the deck"


def test_a_state_missing_vertices_is_said_to_be_partial() -> None:
    deck = read_string("*KEYWORD\n" + _QUAD
                       + "*ELEMENT_SHELL\n       1       1       1       2       3       4\n*END\n")
    mesh = SurfaceMesh.from_deck(deck)
    moved = mesh.with_coordinates([1, 2], np.zeros((2, 3)))
    assert not moved.complete and "2 vertex" in moved.skipped[0].what
    assert mesh.with_coordinates([1, 2, 3, 4], np.zeros((4, 3))).complete


# -- MeshSmoother / Node2ShellProjector ----------------------------------------------
def test_the_smoother_names_the_parts_it_left_alone() -> None:
    deck = read_string("*KEYWORD\n" + _QUAD
                       + "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
                       + "*ELEMENT_BEAM\n       5       2       5       6\n*END\n")
    smoother = MeshSmoother(deck, parts=[1, 2, 42])
    smoother.run(iterations=1)
    assert [(s.what, s.why) for s in smoother.skipped] == [
        ("part 2", "only beam elements, not smoothed"),
        ("part 42", "has no elements in the deck")]


def test_the_projector_names_the_nodes_it_could_not_place() -> None:
    deck = read_string("*KEYWORD\n" + _QUAD
                       + "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
                       "*PART\nsurface\n         5\n*END\n")
    proj = Node2ShellProjector(deck).add_nodes([5, 6, 999]).setProjectionPart(5)
    proj.run()
    assert sorted(proj.projected) == [5, 6]
    assert proj.skipped[0].what == "1 node(s)"


# -- kriging contacts -------------------------------------------------------------------
_TIED = ("*KEYWORD\n" + _QUAD
         + "*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
         "       2       4       5       6       7       8\n"
         "*PART\nslave\n         5\n*PART\nmaster\n         4\n"
         "*CONTACT_TIED_SURFACE_TO_SURFACE\n         5         4         5         3\n"
         "\n\n*END\n")


def test_a_tied_contact_with_an_unresolved_side_is_reported() -> None:
    model = read_string(_TIED)
    cp = KrigingControlPoints().addTiedPoints(model, [5], model.graph)
    assert cp.tied_nodes == []
    assert "SURFATYP 5" in cp.skipped[0].why


def test_an_unresolved_surfb_is_not_mistaken_for_a_single_surface() -> None:
    """An SURFBTYP that does not resolve (a part tree branch the deck does not define;
    SURFBTYP 5 is resolved now) must not read as a blank SURFB, a self contact."""
    tied = "*CONTACT_TIED_SURFACE_TO_SURFACE\n         5         4         5         3\n"
    text = _TIED.replace(tied,
                         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
                         "         5         9         3         7\n")
    assert "AUTOMATIC" in text
    model = read_string(text)
    krig = KrigingInterpolator(model).add_part(5).enforceContacts()
    assert krig._build_contact_surfaces() == []
    [skip] = krig.contacts_skipped
    assert "SURFB (type 7)" in skip.why and "not enforced" in skip.why


# -- ClearanceProjector -------------------------------------------------------------------
def test_an_obstacle_shell_without_thickness_is_reported() -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n" + _node(1, 0, 0, -0.5) + _node(2, 0, 1, -0.5)
        + _node(3, 1, 0, -0.5) + _node(4, 1, 1, -0.5)
        + _node(100, -4, -4, 0) + _node(101, -4, 5, 0) + _node(102, 6, -4, 0)
        + _node(103, 6, 5, 0)
        + "*ELEMENT_SHELL\n       1       1       1       3       4       2\n"
        "      10       2     100     102     103     101\n"
        "*SECTION_SHELL\n         1         2       0.0         3\n"
        "       0.4       0.4       0.4       0.4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "*PART\nstrip\n         1         1\n*PART\nplate\n         2         2\n*END\n")
    report = (ClearanceProjector(deck).addParts([1]).addObstacleParts([2])
              .setClearance(0.2, from_thickness=True).setAttachment([1]).run())
    assert any(s.what.startswith("obstacle [2]") for s in report.skipped)
