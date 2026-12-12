"""scripts-mcp: the recipes, run the way the MCP server runs them.

Every recipe runs in a Workspace through ``Recipe.code`` and its result is
judged with ChangeCheck -- the recipe must do what its summary says and touch
nothing else. A recipe without a case in ``CASES`` fails the suite, so none
goes in untested.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox.Tools import Workspace

_ROOT = Path(__file__).resolve().parent.parent / "scripts-mcp"
_spec = importlib.util.spec_from_file_location("recipe_loader", _ROOT / "recipe_loader.py")
rl = importlib.util.module_from_spec(_spec)
sys.modules["recipe_loader"] = rl          # dataclasses look their module up there
_spec.loader.exec_module(rl)

# Solid block, two plates sharing section 2 and one shell block; plate 2
# shares nodes 6 and 7 with the block; all three share material 1. Units t-mm-s.
_DECK = """*KEYWORD
*CONTROL_TERMINATION
       0.1
*SECTION_SOLID
         1         1
*SECTION_SHELL
         2         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
block
         1         1         1
*PART
Plate_Left
         2         2         1
*PART
Plate_Right
         3         2         1
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
       5             0.0             0.0            10.0
       6            10.0             0.0            10.0
       7            10.0            10.0            10.0
       8             0.0            10.0            10.0
      11            20.0             0.0            10.0
      12            20.0            10.0            10.0
      21            30.0             0.0            10.0
      22            30.0            10.0            10.0
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
       1       2       6      11      12       7
       2       3      11      21      22      12
*END
"""

#: recipe -> (parameters, text stdout must hold, categories of the change or
#: None for a recipe that changes nothing, the parts the change may touch)
CASES = {
    "find_parts": ({"pattern": "plate"}, "2 part(s) match", None, None),
    # reduce keeps what the parts need: the control cards stay behind
    "extract_parts": ({"parts": [2]}, "the model is now 1 part(s)",
                      ["nodes", "elements", "section", "parts", "control"], [1, 3]),
    # _THICKNESS added to the block is formal: the values on its card are the change
    "scale_thickness": ({"parts": [2], "factor": 1.5}, "2 x1.5", ["thickness"], [2]),
    "translate_parts": ({"parts": [3], "offset": [0, 0, 1]}, "also belong to other parts",
                        ["geometry"], [2, 3]),
    "colour_parts": ({"parts": [2], "colour": "grey"}, "code 7c445560", ["parts"], [2]),
    "rotate_parts": ({"parts": [1], "axis": [0, 0, 1], "angle": 90, "center": [5, 5, 0]},
                     "rotated 8 node(s) by 90 deg", ["geometry"], [1, 2]),
    # plate 2 shares nodes 6 and 7 with the block, which are the block's: it is stretched
    "orient": ({"operation": "rotate_about", "axis": [0, 0, 1], "angle": 90,
                "centre": [5, 5, 0], "parts": [1]},
               "8 nodes moved", ["geometry"], [1, 2]),
    # this model's files carry no label range: nothing to fit (see below for one)
    "fit_label_ranges": ({}, "nothing to do", None, None),
    "renumber": ({"offset": 1000, "kinds": ["part"]}, "part", ["element parts", "parts",
                                                              "renumbered"], None),
    "convert_units": ({"source": "t-mm-s", "target": "kg-mm-ms"}, "", ["material", "control"],
                      None),
    "mesh_quality": ({"parts": [2, 3]}, "", None, None),
    "part_references": ({"parts": [2]}, "*ELEMENT_SHELL 1", None, None),
    "mass": ({}, "", None, None),
    # the target (written by the ws fixture) lifts plate 3's free edge by 1
    # the plates have no interior node, so nothing moves -- the recipes' plumbing
    # is what is tested here; the smoothing itself in test_smoothing.py
    "smooth_parts": ({"parts": [2, 3]}, "0 spike node(s) put back", None, None),
    "calibrate_smoothing": ({"parts": [2, 3]}, "smooth_parts params:", None, None),
    "set_material_value": ({"parts": [2], "field": "ro", "factor": 2.0},
                           "a copy of material 1, which part(s) 1, 3 keep", ["material"], [2]),
    "rename_part": ({"part": 2, "title": "Plate_Middle"}, "'Plate_Left' -> 'Plate_Middle'",
                    ["parts"], [2]),
    "delete_parts": ({"parts": [3]}, "removed part(s) 3: 1 element(s), 2 node(s)",
                     ["nodes", "elements", "parts"], [3]),
    "add_elastic_material": ({"title": "foam", "density": 1e-10, "youngs_modulus": 5.0},
                             "material 2: foam", ["material"], []),
    "mesh_extrusion": ({"section": {"rectangle": [20, 10]}, "length": 40, "size": 5,
                        "material": 1, "title": "bar", "axis": "x", "origin": [0, 0, 50]},
                       "64 hexahedra; volume 8000",
                       ["nodes", "elements", "section", "parts"], [4]),
    # part 4, a closed box of shells, is added by _box_deck
    "fill_with_tets": ({"hull_parts": [4], "material": 1, "title": "core"}, "new part 5",
                       ["nodes", "elements", "section", "parts"], [5]),
    "hex_fill": ({"hull_parts": [4], "size": 4, "material": 1, "title": "core"},
                 "hexahedra", ["nodes", "elements", "section", "parts"], [5]),
    # part 4, a cube of hexahedra, is added by _cube_deck
    "remesh_part": ({"part": 4, "size": 10, "accept_quality": True}, "tetrahedra added",
                    ["nodes", "elements", "section", "renumbered"], [4]),
    "end_time": ({"end_time": 0.15}, "endtim -> 0.15 on 1 card(s)", ["control"], []),
    "morph_to_target": ({"target": "{tmp}/target.k", "parts": [2]}, "morphed 4 node(s)",
                        ["geometry"], [3]),
}

_TARGET = _DECK.replace("      21            30.0             0.0            10.0",
                        "      21            30.0             0.0            11.0") \
               .replace("      22            30.0            10.0            10.0",
                        "      22            30.0            10.0            11.0")


@pytest.fixture
def ws(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "main.k").write_text(_DECK)
    (tmp_path / "target.k").write_text(_TARGET)
    return Workspace(src / "main.k", tmp_path / "ws")


def test_every_recipe_has_a_case():
    assert sorted(rl.recipes()) == sorted(CASES)


def _box_deck() -> str:
    """The model with part 4 added: a closed 20 mm box of shells beside the plates."""
    from HBMToolbox.DynaParser import read_string
    from HBMToolbox.Tools import blockmesh as bm
    from HBMToolbox.Tools._faces import _compact, _face_keys, _solid_faces

    deck = read_string(_DECK)
    box = bm.extrude(bm.grid([0, 10, 20], [0, 10, 20]), 20, 2).moved([0, 0, 60])
    faces = _compact(_solid_faces(box.cells + 1))
    _, first, count = np.unique(_face_keys(faces), axis=0, return_index=True,
                                return_counts=True)
    skin = faces[first[count == 1]]
    used, index = np.unique(skin, return_inverse=True)
    deck.add_part(4, "box", secid=2, mid=1)
    deck.add_nodes({101 + k: box.points[n - 1] for k, n in enumerate(used)})
    deck.add_element_arrays("shell", np.arange(len(skin)) + 101, np.full(len(skin), 4),
                            index.reshape(-1, 4) + 101)
    return deck.write_string()


def _cube_deck() -> str:
    """The deck with part 4, a 40 mm cube of 4 x 4 x 4 hexahedra."""
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_DECK)
    grid = np.stack(np.meshgrid(*[np.arange(5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    index = {tuple(g): k for k, g in enumerate(grid)}
    cells = [[index[(i + a, j + b, k + c)] for c, b, a in
              ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1),
               (1, 1, 0))] for i in range(4) for j in range(4) for k in range(4)]
    deck.add_solid_section(3).elform = 1
    deck.add_part(4, "cube", secid=3, mid=1)
    deck.add_nodes({1001 + k: 10.0 * g + [0, 0, 100] for k, g in enumerate(grid)})
    deck.add_element_arrays("solid", np.arange(64) + 1001, np.full(64, 4),
                            np.asarray(cells) + 1001)
    return deck.write_string()


@pytest.mark.parametrize("name", sorted(CASES))
def test_recipe(name, ws, tmp_path):
    if name in ("fill_with_tets", "hex_fill", "remesh_part"):
        (tmp_path / "box").mkdir()
        (tmp_path / "box" / "main.k").write_text(
            _cube_deck() if name == "remesh_part" else _box_deck())
        ws = Workspace(tmp_path / "box" / "main.k", tmp_path / "ws-box")
    params, expect, categories, parts = CASES[name]
    tmp = ws.root.parent
    params = {k: v.format(tmp=tmp) if isinstance(v, str) else v for k, v in params.items()}
    result = ws.run(rl.get(name).code(**params))
    assert result.ok, result.stderr
    assert expect in result.stdout
    report = ws.check(units="t-mm-s")
    if categories is None:
        assert not result.changed and report.equal
        return
    assert result.changed
    assert report.categories == categories
    if parts is not None:
        assert sorted(report.parts) == parts
    assert report.audits[0].name == "validation" and report.audits[0].ok


def test_orient_says_what_it_cannot_do_and_makes_no_version(ws):
    for params, message in (
            ({"operation": "mirror", "parts": [1]}, "operation is one of"),
            ({"operation": "scale", "values": [-1, 1, 1], "parts": [1]}, "reflects or flattens"),
            ({"operation": "translate", "values": [1, 0, 0]}, "nothing is selected"),
            ({"operation": "translate", "values": [1, 0, 0], "parts": [1], "csys": 9},
             "coordinate system 9"),
            ({"operation": "translate", "values": [1, 0, 0], "parts": [9]}, "no such part")):
        result = ws.run(rl.get("orient").code(**params))
        assert not result.ok and ws.version == 0, params
        assert message in result.error + result.stdout, params


def test_orient_can_fade_the_move_out_over_a_radius_and_keep_it_to_the_part(ws):
    """Part 1 is moved; the plate's other nodes lie within the radius: they follow
    -- unless the zone is kept to the part that was moved."""
    base = {"operation": "translate", "values": [0, 0, 1], "parts": [1]}
    plain = ws.run(rl.get("orient").code(**base))
    assert plain.ok and "interpolated" not in plain.stdout
    near = ws.run(rl.get("orient").code(**base, radius=100.0))
    assert near.ok and "more interpolated within 100" in near.stdout
    kept = ws.run(rl.get("orient").code(**base, radius=100.0, same_part=True))
    # part 1 itself is all moved: nothing of it is left to interpolate, and it says so
    assert kept.ok and "NO other node within 100 to interpolate" in kept.stdout
    bad = ws.run(rl.get("orient").code(**base, radius=-1.0, same_part=True))
    assert not bad.ok or "radius of influence" in bad.error + bad.stdout


def test_a_failing_recipe_makes_no_version(ws):
    result = ws.run(rl.get("scale_thickness").code(parts=[1, 2], factor=2.0))
    assert not result.ok and ws.version == 0
    assert "part 1 NOT scaled: no shell elements" in result.stdout
    assert result.error == "SystemExit: not every part could be scaled -- the run fails " \
                           "and makes no version"


def test_the_mesh_recipes_make_tets_of_a_size(tmp_path):
    (tmp_path / "box").mkdir()
    (tmp_path / "box" / "main.k").write_text(_box_deck())
    ws = Workspace(tmp_path / "box" / "main.k", tmp_path / "ws")
    bar = {"section": {"rectangle": [20, 10]}, "length": 40, "size": 5, "material": 1}
    result = ws.run(rl.get("mesh_extrusion").code(**bar, elements="tetra"))
    assert result.ok and "surface mesh of size 5" in result.stdout, result.stderr
    result = ws.run(rl.get("fill_with_tets").code(hull_parts=[4], material=1, size=3))
    assert result.ok and "surface mesh of size 3" in result.stdout, result.stderr
    assert "share no node with the tets" in result.stdout
    assert not ws.run(rl.get("mesh_extrusion").code(**bar, elements="wedge")).ok


def test_the_mesh_recipes_fail_in_words_and_make_no_version(ws):
    for name, params, why in (
            ("fill_with_tets", {"hull_parts": [2], "material": 1}, "open_edges"),
            ("fill_with_tets", {"hull_parts": [2]}, "needs a material"),
            ("mesh_extrusion", {"section": {"hexagon": 5}, "length": 1, "size": 1,
                                "material": 1}, "unknown shape"),
            ("mesh_extrusion", {"section": {"circle": 5}, "length": 1, "size": 1,
                                "material": 7}, "no material 7"),
            ("add_elastic_material", {"title": "x", "density": 0, "youngs_modulus": 1},
             "positive")):
        result = ws.run(rl.get(name).code(**params))
        assert not result.ok and why in result.stderr and "Traceback" not in result.stderr
    assert ws.version == 0


def test_end_time_asks_which_of_several_cards(ws):
    src = ws.root.parent / "model" / "main.k"
    src.write_text(_DECK.replace("*END", "*CONTROL_TERMINATION\n      0.01\n*END"))
    ws = Workspace(src, ws.root.parent / "ws2")
    result = ws.run(rl.get("end_time").code(end_time=0.15))
    assert not result.ok and ws.version == 0
    assert "endtim 0.1\n" in result.stdout and "endtim 0.01\n" in result.stdout
    assert "ask the user which is meant" in result.error
    assert ws.run(rl.get("end_time").code(end_time=0.15, all_cards=True)).ok


def test_set_material_value_refuses_before_changing(ws):
    result = ws.run(rl.get("set_material_value").code(parts=[2], field="youngs", factor=2))
    assert not result.ok and ws.version == 0
    assert "has no field 'youngs'; it has ro, e, pr" in result.error


def test_parameters_are_checked_before_anything_runs():
    recipe = rl.get("scale_thickness")
    with pytest.raises(TypeError, match="needs factor"):
        recipe.code(parts=[2])
    with pytest.raises(TypeError, match="takes no parameter scale"):
        recipe.code(parts=[2], factor=1.2, scale=2)
    with pytest.raises(ValueError, match="plain JSON"):
        recipe.code(parts={2}, factor=1.2)


def test_find_and_describe():
    assert [r.name for r in rl.find("thickness")] == ["scale_thickness"]
    assert [r.name for r in rl.find("parts move")] == ["translate_parts"]
    assert len(rl.find()) == len(CASES)
    recipe = rl.get("rotate_parts")
    assert recipe.signature() == "rotate_parts(parts, axis, angle, center=(0.0, 0.0, 0.0))"
    assert "Degrees, right-handed" in recipe.help()
    with pytest.raises(KeyError, match="no recipe 'nope'; there are "):
        rl.get("nope")


def test_a_malformed_recipe_is_refused(tmp_path):
    (tmp_path / "bad.py").write_text('"""Summary."""\n\ndef run(model, *, x):\n    pass\n')
    with pytest.raises(ValueError, match="run must be run"):
        rl.recipes(tmp_path)
    (tmp_path / "bad.py").write_text("def run(deck, *, x):\n    pass\n")
    with pytest.raises(ValueError, match="first line is the summary"):
        rl.recipes(tmp_path)


def test_run_here():
    from HBMToolbox import DynaParser

    deck = DynaParser.read_string(_DECK)
    rl.run_here("scale_thickness", deck, parts=[3], factor=0.5)
    shells = [kw for kw in deck.filter("*ELEMENT_SHELL_THICKNESS")]
    assert [list(kw.table.column("pid")) for kw in shells] == [[3]]


def test_fit_label_ranges_moves_ids_into_the_file_s_range(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "main.k").write_text("$PR_MIN_LABEL: 100\n$PR_MAX_LABEL: 199\n" + _DECK)
    ws = Workspace(src / "main.k", tmp_path / "ws")
    result = ws.run(rl.get("fit_label_ranges").code())
    assert result.ok, result.stderr
    assert "part id(s) renumbered: 1->100, 2->101, 3->102" in result.stdout
    assert "still outside" not in result.stdout
    report = ws.check(units="t-mm-s")
    assert report.audits[0].name == "validation" and report.audits[0].ok
