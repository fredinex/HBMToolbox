"""The surface extraction: what is drawn, and why.

The rules, stated on meshes small enough to count by hand: which faces are
outside, what blanking exposes, what a beam or a bare node passes through as.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox._arrays import sorted_unique
from HBMToolbox.GlView import model as M
from HBMToolbox.GlView import surface as S

from .decks import TWO_HEXES, TWO_HEXES_TWO_PARTS, deck_from, nodes


def _faces(surface: S.Surface) -> set[frozenset[int]]:
    """The triangles as node sets, so a diagonal's direction does not matter."""
    return {frozenset(int(i) for i in tri) for tri in surface.tris}


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #

def test_the_face_between_two_solids_of_one_part_is_not_drawn():
    surface = S.extract(deck_from(TWO_HEXES))
    # Ten outside quadrilaterals, two triangles each. The shared face 5-6-7-8
    # is interior and contributes nothing.
    assert surface.n_tris == 20
    assert frozenset((4, 5, 6)) not in _faces(surface)


def test_the_face_between_two_parts_is_drawn_from_both_sides():
    model = deck_from(TWO_HEXES_TWO_PARTS)
    surface = S.extract(model)
    # Twelve quadrilaterals now: each part is closed on its own. Blanking one
    # part must leave the other's face standing, which is why the comparison
    # never crosses a part boundary.
    assert surface.n_tris == 24
    assert len(surface.part_range) == 2
    for pid in (1, 2):
        first, last = surface.part_range[pid]
        assert last - first == 12


def test_a_shell_lying_on_a_solid_face_survives_and_so_does_the_face():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))}
*PART
skin over a volume
       1       1       1
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
      11       1       5       6       7       8
*END
""")
    surface = S.extract(model)
    # Six faces of the hexahedron plus the shell on top of one of them.
    assert surface.n_tris == 14
    families = model.cell_family[surface.tri_cell]
    assert (families == M.SHELL).sum() == 2
    assert (families == M.SOLID).sum() == 12


def test_a_shell_and_the_solid_face_under_it_are_the_same_two_triangles():
    """Numbered from another corner and the other way round, a shell over a
    solid's face still splits along the same diagonal into the same triangles,
    point for point -- or the two fight for the depth in patches."""
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))}
*PART
flesh
         1         1         1
*PART
skin
         2         2         2
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
      11       2       6       5       8       7
      12       2       7       8       5       6
*END
""")
    surface = S.extract(model)
    family = model.cell_family[surface.tri_cell]
    shells = {tuple(t) for t in surface.tris[family == M.SHELL].tolist()}
    solid_top = {tuple(t) for t in surface.tris[family == M.SOLID].tolist()
                 if set(t) <= {4, 5, 6, 7}}
    assert len(shells) == 2 and shells == solid_top


def test_the_parts_with_shells_are_laid_out_first():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))}
*PART
flesh
         1         1         1
*PART
skin
         2         2         2
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
      11       2       5       6       7       8
*END
""")
    surface = S.extract(model)
    assert surface.part_range == {2: (0, 2), 1: (2, 14)}
    assert surface.shelled_tris == 2


def test_a_single_tetrahedron_shows_all_four_of_its_faces():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))}
*PART
tet
       1       1       1
*ELEMENT_SOLID
       1       1       1       2       3       4       4       4       4       4
*END
""")
    surface = S.extract(model)
    assert model.types.tolist() == [M.TETRA]
    assert surface.n_tris == 4
    assert len(_faces(surface)) == 4


def test_a_wedge_shows_two_triangles_and_three_quadrilaterals():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1))}
*PART
wedge
       1       1       1
*ELEMENT_SOLID
       1       1       1       2       3       3       4       5       6       6
*END
""")
    surface = S.extract(model)
    assert model.types.tolist() == [M.WEDGE]
    assert surface.n_tris == 2 + 3 * 2


@pytest.mark.parametrize("row", [
    "       1       1       1       2       3       4       5       5       6       6",
    "       1       1       1       2       5       5       4       3       6       6",
], ids=["LS-DYNA's n1 n2 n3 n4 n5 n5 n6 n6", "n1 n2 n3 n3 n4 n5 n6 n6"])
def test_a_pentahedron_in_any_layout_shows_its_own_five_faces(row):
    # A prism over the triangle 1-2-5 (y=0) to 4-3-6 (y=1): LS-DYNA writes it
    # with the top edge 5-6 doubled. Read through the fixed columns of the other
    # layout it was a cell with node 5 twice and 4 missing, and no face of it
    # matched a real one.
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1))}
*PART
wedge
       1       1       1
*ELEMENT_SOLID
{row}
*END
""")
    surface = S.extract(model)
    assert model.types.tolist() == [M.WEDGE]
    faces = [frozenset(f) for f in
             ((1, 2, 5), (4, 3, 6), (1, 2, 3, 4), (2, 3, 6, 5), (1, 4, 6, 5))]
    drawn = [frozenset(int(n) for n in model.node_ids[tri]) for tri in surface.tris]
    assert len(drawn) == 2 + 3 * 2
    # every triangle lies on one face, and together they cover each face
    assert all(sum(tri <= face for face in faces) == 1 for tri in drawn)
    assert all(frozenset().union(*(t for t in drawn if t <= face)) == face
               for face in faces)


def test_every_triangle_names_the_cell_it_came_from():
    model = deck_from(TWO_HEXES_TWO_PARTS)
    surface = S.extract(model)
    assert surface.tri_cell.min() >= 0
    assert surface.tri_cell.max() < model.n_cells
    # A triangle's part is its cell's part, and the part ranges must agree.
    for pid, (first, last) in surface.part_range.items():
        assert set(model.cell_pid[surface.tri_cell[first:last]].tolist()) == {pid}


def test_only_nodes_on_the_skin_are_offered_for_picking():
    # A 2x2x2 block of hexes has one node in the middle that no outside face
    # touches; picking must not be able to reach it.
    coords = [(x, y, z) for z in (0, 1, 2) for y in (0, 1, 2) for x in (0, 1, 2)]

    def nid(x, y, z):
        return z * 9 + y * 3 + x + 1

    elements = []
    for n, (x, y, z) in enumerate(
            [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], start=1):
        corners = [nid(x, y, z), nid(x + 1, y, z), nid(x + 1, y + 1, z), nid(x, y + 1, z),
                   nid(x, y, z + 1), nid(x + 1, y, z + 1), nid(x + 1, y + 1, z + 1),
                   nid(x, y + 1, z + 1)]
        elements.append(f"{n:8d}{1:8d}" + "".join(f"{c:8d}" for c in corners))
    model = deck_from("*KEYWORD\n" + nodes(*coords) + """
*PART
block
       1       1       1
*ELEMENT_SOLID
""" + "\n".join(elements) + "\n*END\n")

    surface = S.extract(model)
    assert model.n_cells == 8
    centre = nid(1, 1, 1)
    used_ids = model.node_ids[surface.points_used()]
    assert centre not in used_ids.tolist()
    assert len(used_ids) == 26                    # 27 nodes less the middle one


# --------------------------------------------------------------------------- #
# The element mesh
# --------------------------------------------------------------------------- #

def _edge_set(surface: S.Surface) -> set[frozenset[int]]:
    return {frozenset(int(i) for i in edge) for edge in surface.edges}


def test_a_quadrilateral_gives_four_edges_and_not_its_diagonal():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))}
*PART
one quad
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       4
*END
""")
    surface = S.extract(model)
    assert surface.n_tris == 2, "it is still drawn as two triangles"
    # But the mesh over it is the element's own four sides. The diagonal the
    # triangulation introduced is nowhere in the deck.
    assert surface.n_edges == 4
    assert frozenset((0, 2)) not in _edge_set(surface)
    assert frozenset((1, 3)) not in _edge_set(surface)


def test_neighbouring_elements_share_the_line_between_them():
    # Two quads side by side: seven edges, not eight -- the one they share is
    # drawn once.
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (0, 1, 0))}
*PART
two quads
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       5       6
       2       1       2       3       4       5
*END
""")
    surface = S.extract(model)
    assert surface.n_edges == 7


def test_a_stack_of_two_hexahedra_has_the_edges_its_surface_has():
    # Euler on the drawn skin: 12 points, 10 quadrilaterals, so 20 edges.
    surface = S.extract(deck_from(TWO_HEXES))
    assert surface.n_edges == 20
    assert len(_edge_set(surface)) == 20


def test_hiding_an_element_gives_the_cut_face_its_own_outline():
    model = deck_from(TWO_HEXES)
    surface = S.extract(model)
    assert surface.n_edges == 20
    visible = np.array([True, False])
    surface.rebuild(model, visible, [1])
    # One hexahedron left: twelve edges, and every one of them an element edge.
    assert surface.n_tris == 12
    assert surface.n_edges == 12


def test_two_parts_that_touch_each_keep_their_own_outline():
    # The shared face belongs to both, so its four edges are drawn twice --
    # hide one part and the other's outline has to survive.
    surface = S.extract(deck_from(TWO_HEXES_TWO_PARTS))
    assert surface.n_edges == 12 + 12


def test_a_model_with_nothing_to_draw_extracts_an_empty_surface():
    surface = S.extract(M.Model())
    assert surface.n_tris == 0
    assert surface.part_range == {}
    assert surface.points_used().size == 0


# --------------------------------------------------------------------------- #
# Beams and bare nodes: no face, passed straight through
# --------------------------------------------------------------------------- #

def test_a_beam_has_no_face_and_no_triangle_but_is_still_a_line():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0))}
*PART
strut
       1       1       1
*ELEMENT_BEAM
       1       1       1       2       0
*END
""")
    surface = S.extract(model)
    assert surface.n_tris == 0
    assert surface.n_edges == 0, "a line has no element edge of its own"
    assert surface.n_lines == 1
    assert surface.lines.tolist() == [[0, 1]]
    assert surface.line_cell.tolist() == [0]
    assert surface.points_used().tolist() == [0, 1], "its own nodes are pickable"


def test_a_part_of_shells_and_beams_together_keeps_both():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))}
*PART
plate with an edge beam
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       4
*ELEMENT_BEAM
       2       1       1       2       0
*END
""")
    surface = S.extract(model)
    assert surface.n_tris == 2, "the quad is still drawn as two triangles"
    assert surface.n_lines == 1
    # In the same part range's shadow: a beam does not perturb the triangle
    # bookkeeping it shares a part with.
    first, last = surface.part_range[1]
    assert last - first == 2


def test_hiding_a_beam_is_a_flag_write_the_same_as_any_other_cell():
    model = deck_from(f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0))}
*PART
strut
       1       1       1
*ELEMENT_BEAM
       1       1       1       2       0
*END
""")
    surface = S.extract(model)
    assert surface.n_lines == 1
    surface.rebuild(model, np.array([False]), [1])
    assert surface.n_lines == 0, "hidden, and re-skinning drops it like any cell"


def test_a_vertex_cloud_extracts_to_points_and_nothing_else():
    builder = M.Builder(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))
    builder.add(M.VERTEX, np.array([[0], [1]]), part_id=5, family=M.NODE)
    model = builder.finish()

    surface = S.extract(model)
    assert surface.n_tris == 0 and surface.n_lines == 0
    assert surface.n_verts == 2
    assert sorted(surface.verts.tolist()) == [0, 1]
    assert surface.points_used().tolist() == [0, 1]


def test_showing_a_part_again_reuses_its_whole_surface():
    model = deck_from(TWO_HEXES)
    surface = S.extract(model)
    whole = surface.parts[1]
    visible = np.ones(model.n_cells, bool)
    visible[0] = False
    surface.rebuild(model, visible, [1])
    assert surface.parts[1] is not whole
    visible[:] = True
    surface.rebuild(model, visible, [1])
    assert surface.parts[1] is whole, "nothing to work out: it was kept"


def test_a_forgotten_part_is_worked_out_again():
    model = deck_from(TWO_HEXES)
    surface = S.extract(model)
    whole = surface.parts[1]
    surface.forget([1])
    surface.rebuild(model, np.ones(model.n_cells, bool), [1])
    assert surface.parts[1] is not whole
    assert np.array_equal(surface.parts[1][0], whole[0])


def test_threaded_and_serial_extraction_agree(monkeypatch):
    # Many small parts, so the threaded path is the one taken; forced serial
    # for the second reading. The same triangles either way, in the same order.
    lines = ["*KEYWORD", "*NODE"]
    n = 1
    for part in range(40):
        for corner in ((0, 0), (1, 0), (1, 1), (0, 1)):
            lines.append(f"{n:8d}{float(corner[0] + 2 * part):16.1f}"
                         f"{float(corner[1]):16.1f}{0.0:16.1f}")
            n += 1
    lines.append("*ELEMENT_SHELL")
    for part in range(40):
        first = 4 * part + 1
        lines.append(f"{part + 1:8d}{part + 1:8d}"
                     + "".join(f"{first + k:8d}" for k in range(4)))
    for part in range(40):
        lines += ["*PART", f"p{part + 1}", f"{part + 1:10d}{1:10d}{1:10d}"]
    lines.append("*END")
    model = deck_from("\n".join(lines) + "\n")
    assert len(model.part_ids) >= S._THREADED_FROM, "the threaded path is taken"
    threaded = S.extract(model)
    monkeypatch.setattr(S, "_THREADED_FROM", 10_000)
    serial = S.extract(model)
    assert np.array_equal(threaded.tris, serial.tris)
    assert np.array_equal(threaded.tri_cell, serial.tri_cell)
    assert threaded.n_tris == 80


# --------------------------------------------------------------------------- #
# element_mesh: a few selected elements, all of each
# --------------------------------------------------------------------------- #

def test_element_mesh_keeps_the_face_two_selected_solids_share():
    model = deck_from(TWO_HEXES)
    tris, segments, nodes = S.element_mesh(model, np.arange(model.n_cells))
    assert len(tris) == 2 * 6 * 2              # every face of both, the shared one twice
    assert len(segments) == 20                 # 12 + 12, the 4 shared ones once
    assert sorted(nodes.tolist()) == list(range(12))


def test_element_mesh_of_one_solid_and_of_nothing():
    model = deck_from(TWO_HEXES)
    tris, segments, nodes = S.element_mesh(model, [0])
    assert (len(tris), len(segments), len(nodes)) == (12, 12, 8)
    tris, segments, nodes = S.element_mesh(model, [])
    assert (tris.shape, segments.shape, nodes.shape) == ((0, 3), (0, 2), (0,))


_ODD_HEXES = f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
       (3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 0, 1), (4, 0, 1), (4, 1, 1))}
*PART
odd
         1         1         1
*ELEMENT_SOLID
       1       1       5       6       7       8       1       2       3       4
       2       1       9      10      11      11      12      13      14      14
*END
"""


def test_solid_faces_point_out_of_inverted_and_collapsed_hexes():
    # Element 1 is numbered top first (inside out); element 2 is a wedge written
    # as a hexahedron (the third corner repeated): five faces, two of them triangles.
    model = deck_from(_ODD_HEXES)
    surface = S.extract(model)
    faces = S.solid_faces(model, surface.tris, surface.tri_cell)
    by_cell = {}
    for cell, corners in faces:
        by_cell.setdefault(cell, []).append(corners)
    shapes = sorted(sorted(len(c) for c in faces_of) for faces_of in by_cell.values())
    assert shapes == [[3, 3, 4, 4, 4], [4] * 6]
    for cell, corners in faces:
        p = model.points[corners]
        middle = model.points[sorted_unique(model.conn[model.offsets[cell]:
                                                       model.offsets[cell + 1]])].mean(axis=0)
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        assert normal @ (p.mean(axis=0) - middle) > 0


def test_a_rebuilt_model_carries_the_surfaces_of_unchanged_parts():
    model = deck_from(TWO_HEXES_TWO_PARTS)
    old = S.extract(model)
    again = deck_from(TWO_HEXES_TWO_PARTS)
    carried = S.extract(again, reuse=(model, old))
    fresh = S.extract(again)
    for pid in fresh.parts:
        assert carried.parts[pid][0] is old.parts[pid][0]        # taken, not worked out
        for mine, theirs in zip(carried.parts[pid], fresh.parts[pid], strict=True):
            assert np.array_equal(mine, theirs)


def test_a_changed_part_is_extracted_again():
    model = deck_from(TWO_HEXES_TWO_PARTS)
    old = S.extract(model)
    edited = deck_from(TWO_HEXES_TWO_PARTS)
    edited.conn[:4] = edited.conn[:4][::-1].copy()           # the first cell rewired
    pid = int(edited.cell_pid[0])
    carried = S.extract(edited, reuse=(model, old))
    assert carried.parts[pid][0] is not old.parts[pid][0]
    fresh = S.extract(edited)
    assert np.array_equal(carried.tris, fresh.tris)


_SHELLS_BOTH_WAYS = f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0))}
*PART
plate
       1       1       1
*ELEMENT_SHELL
       1       1       1       2       3       4
       2       1       2       6       5       5
*END
"""


def test_face_normals_follow_shell_numbering_and_point_out_of_solids():
    shells = deck_from(_SHELLS_BOTH_WAYS)       # shell 1 up (+z), shell 2 down
    surface = S.extract(shells)
    oriented, centres, normals, sizes = S.face_normals(shells, surface.tris,
                                                       surface.tri_cell)
    assert len(centres) == 2 and len(oriented) == 3      # a quad's two triangles, one tri
    by_x = np.argsort(centres[:, 0])
    np.testing.assert_allclose(normals[by_x], [[0, 0, 1], [0, 0, -1]], atol=1e-12)
    np.testing.assert_allclose(centres[by_x[0]], [0.5, 0.5, 0.0])
    np.testing.assert_allclose(sizes[by_x], [1.0, np.sqrt(0.5)])
    p = shells.points[oriented]
    tri_normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (tri_normal[:, 2] > 0).sum() == 2 and (tri_normal[:, 2] < 0).sum() == 1

    model = deck_from(TWO_HEXES)               # the stack 0..2 in z
    surface = S.extract(model)
    oriented, centres, normals, sizes = S.face_normals(model, surface.tris,
                                                       surface.tri_cell)
    assert len(centres) == 10 and len(oriented) == 20     # ten quads, one arrow each
    middle = np.array([0.5, 0.5, 1.0])
    assert (np.einsum("ij,ij->i", normals, centres - middle) > 0).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    p = model.points[oriented]
    out = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                    p.mean(axis=1) - middle)
    assert (out > 0).all()
    empty = S.face_normals(model, surface.tris[:0], surface.tri_cell[:0])
    assert all(len(a) == 0 for a in empty)
