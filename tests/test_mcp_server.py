"""scripts-mcp/server.py -- the MCP server, driven through an MCP client."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp", reason="the MCP SDK is an optional dependency ([mcp])")
pytest.importorskip("mcp.server.mcpserver", reason="needs the MCP SDK 2.2 or later "
                    "(pip install -U 'mcp>=2.2'); 1.x called the server FastMCP")

_ROOT = Path(__file__).resolve().parent.parent / "scripts-mcp"
sys.path.insert(0, str(_ROOT))
from HBMToolbox.Tools.sandbox import available  # noqa: E402
from server import build_server  # noqa: E402

_DECK = """*KEYWORD
*SECTION_SHELL
         2         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
Plate_Left
         2         2         1
*PART
Plate_Right
         3         2         1
*NODE
       6            10.0             0.0            10.0
       7            10.0            10.0            10.0
      11            20.0             0.0            10.0
      12            20.0            10.0            10.0
      21            30.0             0.0            10.0
      22            30.0            10.0            10.0
*ELEMENT_SHELL
       1       2       6      11      12       7
       2       3      11      21      22      12
*END
"""


@pytest.fixture(autouse=True)
def no_real_viewer(tmp_path, monkeypatch):
    """No test may find the viewer the user has open (the default address file)."""
    monkeypatch.setenv("HBMTOOLBOX_VIEWER", str(tmp_path / "no-viewer-here.json"))


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "main.k").write_text(_DECK)
    return src / "main.k"


def _session(tmp_path, steps, **options):
    """Run ``steps`` (tool, arguments) through a client; return (is_error, text) per step.

    The viewer address is the test's own unless a test gives one: a viewer the
    user has open at the default address must not be found -- and driven.
    """
    options.setdefault("viewer_file", tmp_path / "no-viewer.json")
    server = build_server(root=tmp_path / "workspaces", units="t-mm-s", **options)

    async def go():
        out = []
        async with mcp.Client(server) as client:
            for tool, args in steps:
                result = await client.call_tool(tool, args)
                out.append((result.is_error, result.content[0].text))
        return out

    return asyncio.run(go())


def _tools(**options) -> list[str]:
    async def go():
        async with mcp.Client(build_server(**options)) as client:
            return sorted(t.name for t in (await client.list_tools()).tools)
    return asyncio.run(go())


def test_the_tools():
    assert _tools() == ["api_help", "api_reference", "check", "find_parts", "find_recipe",
                        "get_selection", "get_visible_parts", "inspect_deck", "new_deck",
                        "open_deck",
                        "open_viewer", "render", "run_recipe", "run_script", "show",
                        "show_change", "status", "undo", "write_result"]
    assert "run_script" not in _tools(allow_scripts=False)
    assert not {"open_viewer", "show", "get_visible_parts"} & set(_tools(viewer=False))
    assert "render" in _tools(viewer=False)


def test_the_workflow(tmp_path, source):
    before = source.read_bytes()
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("find_parts", {"pattern": "left"}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("write_result", {"path": str(tmp_path / "out")}),
        ("check", {}),
        ("write_result", {"path": str(tmp_path / "out")}),
    ])
    assert [err for err, _ in out] == [False, False, False, True, False, False]
    assert "2 part(s)" in out[0][1] and "values left out" in out[0][1]
    assert "1 part(s) match 'left'" in out[1][1]
    assert "now version 1" in out[2][1]
    assert "has not been checked" in out[3][1]
    assert "part 2 'Plate_Left'" in out[4][1] and "part 3" not in out[4][1]
    assert "wrote version 1" in out[5][1]
    assert "*ELEMENT_SHELL_THICKNESS" in (tmp_path / "out" / "main.k").read_text()
    assert source.read_bytes() == before


def test_a_failed_check_blocks_the_write_until_accepted(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_script", {"code": "deck.set_shell_nodes(2, [11, 21, 22, 999])"}),
        ("check", {}),
        ("write_result", {"path": str(tmp_path / "out")}),
        ("write_result", {"path": str(tmp_path / "out"), "accept_findings": True}),
        ("write_result", {"path": str(tmp_path / "out"), "accept_findings": True,
                          "user_accepted": "yes, write it anyway"}),
    ])
    assert "NEW FINDINGS" in out[2][1]
    assert out[3][0] and "user_accepted quoting their words" in out[3][1]
    assert out[4][0] and "not on your own judgement" in out[4][1]      # no quote, no write
    assert not out[5][0]
    assert "WRITTEN WITH THE CHECK NOT PASSED" in out[5][1]
    readme = (tmp_path / "out" / "hbmtoolbox-session").rglob("*")
    assert any("yes, write it anyway" in p.read_text() for p in readme
               if p.is_file() and p.suffix in (".md", ".txt"))


def test_a_server_can_refuse_every_write_past_the_check(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_script", {"code": "deck.set_shell_nodes(2, [11, 21, 22, 999])"}),
        ("check", {}),
        ("write_result", {"path": str(tmp_path / "out"), "accept_findings": True,
                          "user_accepted": "yes"}),
    ], accept_findings=False)
    assert out[3][0] and "writes only a version that passed" in out[3][1]


def test_a_new_version_needs_a_new_check(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("check", {}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [3], "factor": 1.5}}),
        ("status", {}),
        ("write_result", {"path": str(tmp_path / "out")}),
        ("undo", {}),
        ("write_result", {"path": str(tmp_path / "out")}),
    ])
    assert "version 2 (not checked)" in out[4][1]
    assert out[5][0] and "version 2 has not been checked" in out[5][1]
    assert out[6][1] == "now at version 1"
    assert not out[7][0]                               # version 1 was checked


def test_a_check_belongs_to_the_version_not_to_its_number(tmp_path, source):
    # Undo and a new run make a new version 1; the check of the old one is not its check.
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("check", {}),
        ("undo", {}),
        ("run_script", {"code": "deck.set_shell_nodes(2, [11, 21, 22, 999])"}),
        ("status", {}),
        ("write_result", {"path": str(tmp_path / "out")}),
    ])
    assert "version 1 (not checked)" in out[5][1]
    assert out[6][0] and "version 1 has not been checked" in out[6][1]
    assert not (tmp_path / "out").exists()


def test_errors_are_readable(tmp_path, source):
    out = _session(tmp_path, [
        ("inspect_deck", {}),
        ("open_deck", {"path": str(tmp_path / "nope.k")}),
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "nope", "params": {}}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2]}}),
        ("api_help", {"name": "Deck.reducee"}),
        ("write_result", {"path": str(tmp_path / "out")}),
        ("write_result", {"path": str(source.parent / "inside")}),
    ])
    errors = [text for err, text in out if err]
    assert len(errors) == 7
    assert "no deck is open; call open_deck(path) first" in out[0][1]
    assert "no such file" in out[1][1]
    assert "no recipe 'nope'; there are " in out[3][1]
    assert "scale_thickness needs factor" in out[4][1]
    assert "did you mean reduce" in out[5][1]
    assert "nothing has changed" in out[6][1]


def test_values_only_when_asked(tmp_path, source):
    out = _session(tmp_path, [("open_deck", {"path": str(source)})], values=True)
    assert "bounding box: (10, 0, 10) .. (30, 10, 10)" in out[0][1]


def test_the_instructions_list_every_recipe():
    import recipe_loader

    text = build_server(sandbox="off", viewer=False).instructions
    for name in recipe_loader.recipes():
        assert f"- {name}(" in text


def test_the_instructions_fit_what_clients_keep():
    """Claude Code cuts them at 4096 characters, unannounced: the last recipes went missing."""
    from server import INSTRUCTIONS_LIMIT

    assert len(build_server(sandbox="off", viewer=False).instructions) <= INSTRUCTIONS_LIMIT


def test_a_model_from_nothing(tmp_path):
    out = _session(tmp_path, [
        ("new_deck", {"title": "Steel beam, 1 m", "units": "t-mm-s"}),
        ("run_recipe", {"name": "add_elastic_material", "params": {
            "title": "steel", "density": 7.85e-9, "youngs_modulus": 210000.0}}),
        ("run_recipe", {"name": "mesh_extrusion", "params": {
            "section": {"i_section": [200, 100, 8, 10, 12]}, "length": 1000, "size": 8,
            "layers": 50, "material": 1, "title": "beam", "axis": "x"}}),
        ("inspect_deck", {}),
        ("check", {}),
        ("write_result", {"path": str(tmp_path / "out"), "request": "a steel beam"}),
    ], sandbox="off")
    assert not any(error for error, _ in out), out
    assert "steel_beam_1_m.k as version 0" in out[0][1]
    assert "pentahedra" in out[2][1] and "version 2" in out[2][1]
    assert "beam" in out[3][1]
    assert (tmp_path / "out" / "steel_beam_1_m.k").is_file()
    assert "before.png" not in out[5][1]                 # there was nothing before


def test_new_deck_wants_a_usable_title(tmp_path):
    out = _session(tmp_path, [("new_deck", {"title": "*NODE", "units": "t-mm-s"}),
                              ("new_deck", {"title": "  ", "units": "t-mm-s"}),
                              ("status", {})])
    assert out[0][0] and out[1][0] and "no deck is open" in out[2][1]


def test_max_runs_stops_the_loop_and_says_so(tmp_path, source):
    run = ("run_recipe", {"name": "rename_part", "params": {"part": 2, "title": "A"}})
    out = _session(tmp_path, [("open_deck", {"path": str(source)}), run, run,
                              ("find_parts", {"pattern": "plate"}), ("status", {}),
                              ("open_deck", {"path": str(source)}), run],
                   max_runs=1, sandbox="off")
    assert not out[1][0]
    assert out[2][0] and "run limit reached: 1 scripts and recipes" in out[2][1]
    assert not out[3][0]                                 # looking is not a run
    assert "runs 1 of 1" in out[4][1]
    assert not out[6][0]                                 # a new deck starts again


def test_recipes_and_the_reference_are_reachable(tmp_path):
    out = _session(tmp_path, [("find_recipe", {"query": ""}),
                              ("find_recipe", {"query": "unit system"}),
                              ("api_reference", {})])
    assert "scale_thickness(parts, factor) -- " in out[0][1]
    assert out[1][1].startswith("convert_units(source, target)\n")
    assert out[2][1].startswith("# HBMToolbox -- API reference")


def test_the_server_runs_over_stdio(tmp_path):
    params = mcp.StdioServerParameters(
        command=sys.executable, args=[str(_ROOT / "server.py"), "--no-scripts",
                                      "--root", str(tmp_path)])

    async def go():
        async with mcp.Client(params) as client:
            return sorted(t.name for t in (await client.list_tools()).tools)

    tools = asyncio.run(go())
    assert "open_deck" in tools and "run_script" not in tools


def test_units_come_with_the_deck(tmp_path, source):
    server = build_server(root=tmp_path / "ws")

    async def go():
        async with mcp.Client(server) as client:
            unknown = await client.call_tool("open_deck", {"path": str(source)})
            known = await client.call_tool("open_deck", {"path": str(source), "units": "t-mm-s"})
            await client.call_tool("run_script", {"code": "deck.material(1).ro = 8e-9"})
            return unknown.content[0].text, known.content[0].text, \
                (await client.call_tool("check", {})).content[0].text

    unknown, known, check = asyncio.run(go())
    assert "units unknown" in unknown and "units unknown" not in known
    assert "materials on whole model (materials or curves changed): nothing new" in check


def test_check_can_locate_the_change(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_script", {"code": "deck.translate([0, 0, 1], node_ids=[21])"}),
        ("check", {"detail": 1}),
    ])
    assert "node 21  [part 3 Plate_Right]" in out[2][1]
    assert "main.k:" in out[2][1]


def test_check_judges_a_converted_deck_in_its_new_units(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "convert_units",
                        "params": {"source": "t-mm-s", "target": "kg-mm-ms"}}),
        ("check", {}),
        ("check", {"units": "kg-mm-ms"}),
    ])
    assert "call check(units='kg-mm-ms')" in out[1][1]
    assert "materials on whole model" in out[2][1] and "NEW FINDINGS" in out[2][1]
    assert "NEW FINDINGS" not in out[3][1]


@pytest.mark.parametrize("sandbox", ["off", "on"])
def test_render_returns_a_picture_and_its_legend(tmp_path, source, sandbox, monkeypatch):
    if sandbox == "on" and available() is not None:
        pytest.skip(available())
    # As an X11 session (Rocky 9) or a sandbox (no session at all) hands it over:
    # no PYOPENGL_PLATFORM, so PyOpenGL would take GLX for the EGL context.
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    server = build_server(root=tmp_path / "ws", units="t-mm-s", sandbox=sandbox)

    async def go():
        async with mcp.Client(server) as client:
            await client.call_tool("open_deck", {"path": str(source)})
            return await client.call_tool("render", {"parts": [2], "view": "top",
                                                     "width": 200, "height": 150})

    result = asyncio.run(go())
    if result.is_error:
        text = result.content[0].text
        # PyOpenGL on the wrong platform is a bug, not a machine without GL
        if "no valid context" not in text and ("Offscreen" in text or "OpenGL" in text
                                               or "EGL" in text):
            pytest.skip(f"no offscreen GL here: {text}")
        raise AssertionError(text)
    legend, image = result.content
    assert "1 part(s) shown" in legend.text and "2 Plate_Left #" in legend.text
    assert image.type == "image" and image.mime_type == "image/png"
    assert (tmp_path / "ws").exists() and "saved as" in legend.text


@pytest.mark.skipif(available() is not None, reason=str(available()))
def test_the_sandbox_runs_recipes_and_keeps_them_in(tmp_path, source):
    outside = tmp_path / "elsewhere" / "target.k"
    outside.parent.mkdir()
    outside.write_text(_DECK)
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("status", {}),
        ("find_parts", {"pattern": "plate"}),
        ("run_recipe", {"name": "morph_to_target",
                        "params": {"target": str(outside), "parts": [2]}}),
        ("run_script", {"code": f"import os\nprint(os.path.exists({str(source)!r}))"}),
    ], sandbox="on")
    assert "sandbox on (bubblewrap" in out[1][1]
    assert "Plate_Left" in out[2][1]
    assert out[3][0] and "--sandbox-read" in out[3][1]
    assert ": ok," in out[4][1] and out[4][1].endswith("False")


def test_sandbox_auto_says_why_not(tmp_path, source, monkeypatch):
    import server as server_mod  # noqa: F401 -- build_server imports available lazily
    from HBMToolbox.Tools import sandbox

    monkeypatch.setattr(sandbox, "available", lambda bwrap="bwrap": "bwrap not found (test)")
    out = _session(tmp_path, [("open_deck", {"path": str(source)}), ("status", {})],
                   sandbox="auto")
    assert "sandbox off: bwrap not found (test)" in out[1][1]


# --------------------------------------------------------------------------- #
# The live window, through a stand-in viewer that answers as a real one does
# --------------------------------------------------------------------------- #

@pytest.fixture
def viewer(tmp_path):
    """A listener at the address file the server is pointed at, recording each command."""
    from HBMToolbox.GlView import remote

    state = {"deck": "", "label": "", "calls": []}

    def handle(command, args):
        state["calls"].append((command, args))
        if command == "load":
            state["deck"], state["label"] = args["path"], args["label"]
        elif command == "compare":
            state["deck"], state["label"] = args["after"], args["label"]
            return {**status(), "change": "1 part(s) moved, up to 2"}
        elif command == "show":
            return {"shown": [[2, "Plate_Left", [10, 20, 30]]], "ghosted": 1, "missing": [],
                    "view": args.get("view") or "iso", "colour_by": args["colour_by"]}
        elif command == "selection":
            return {"parts": [[3, "Plate_Right"]], "elements": {"shell": [2]},
                    "element_count": 1, "deck": state["deck"], "label": state["label"]}
        elif command == "visible":
            return {"parts": [[2, "Plate_Left"]], "of": 2,
                    "deck": state["deck"], "label": state["label"]}
        elif command == "picture":
            return {"png": "iVBORw0KGgo=", "width": 1, "height": 1}
        return status()

    def status():
        return {"deck": state["deck"], "label": state["label"], "loading": False,
                "parts": 2, "elements": 2, "change": None, "selected_parts": 0}

    listener = remote.Listener(handle, path=tmp_path / "viewer.json").start()
    yield state
    listener.close()


def _calls(state, command):
    return [args for name, args in state["calls"] if name == command]


def test_open_viewer_finds_the_running_one_and_puts_the_deck_in_it(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("status", {}),
    ], viewer_file=tmp_path / "viewer.json")
    assert not any(err for err, _ in out)
    # A window already open gets the deck at open_deck; open_viewer then finds it there.
    assert "now shows version 0" in out[0][1]
    assert "viewer open" in out[1][1] and "shows version 0" in out[1][1]
    assert _calls(viewer, "load")[0]["label"] == "version 0"
    assert viewer["deck"].endswith("/000/deck/main.k")
    assert "viewer open, showing" in out[2][1]


def test_show_forwards_renders_parameters_and_says_what_is_shown(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("show", {"parts": [2], "view": "front", "highlight": [2]}),
    ], viewer_file=tmp_path / "viewer.json")
    assert not out[2][0]
    assert _calls(viewer, "show")[-1] == {"parts": [2], "ghost_rest": True, "view": "front",
                                           "colour_by": "part", "highlight": [2],
                                           "fringe_file": None, "fringe_range": None}
    assert "front view): 1 part(s)" in out[2][1] and "2 Plate_Left #0a141e" in out[2][1]
    assert len(_calls(viewer, "load")) == 1                # it showed version 0 already


def test_the_viewer_follows_each_new_version(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("find_parts", {"pattern": "left"}),
        ("undo", {}),
    ], viewer_file=tmp_path / "viewer.json")
    assert "the viewer now shows version 1" in out[2][1]
    assert "viewer" not in out[3][1]                          # only looked: no version
    assert "the viewer now shows version 0" in out[4][1]
    assert [a["label"] for a in _calls(viewer, "load")] == ["version 0", "version 1",
                                                            "version 0"]


def test_show_change_names_the_card_changes_the_check_found(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("run_script", {"code": "deck.shell_section(2).t1 = 3.0"}),
        ("show_change", {}),
        ("check", {}),
        ("show_change", {"picture": True}),
    ], viewer_file=tmp_path / "viewer.json")
    first, second = _calls(viewer, "compare")
    assert first["cards"] == [] and "not checked yet" in out[3][1]
    assert sorted(second["cards"]) == [2, 3]                   # both plates share section 2
    assert first["before"].endswith("/000/deck/main.k")
    assert "version 1 against version 0: 1 part(s) moved" in out[5][1]


def test_get_selection_says_what_the_user_picked(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("get_selection", {}),
    ], viewer_file=tmp_path / "viewer.json")
    assert "1 part(s), 1 element(s) selected in version 0" in out[2][1]
    assert "  3 Plate_Right" in out[2][1] and "shell elements: 2" in out[2][1]


def test_get_visible_parts_says_what_is_on_screen(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("get_visible_parts", {}),
    ], viewer_file=tmp_path / "viewer.json")
    assert "1 of 2 part(s) shown in version 0" in out[2][1]
    assert "  2 Plate_Left" in out[2][1] and "note:" not in out[2][1]


def test_colour_parts_recipe_puts_the_code_on_the_part_card(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "colour_parts", "params": {"parts": [2, 3], "colour": "grey"}}),
        ("check", {}),
        ("write_result", {"path": str(tmp_path / "out")}),
        ("run_recipe", {"name": "colour_parts", "params": {"parts": [9], "colour": "grey"}}),
    ])
    assert [err for err, _ in out[:4]] == [False] * 4
    assert "2 part(s) coloured 'grey': $PR_PART_COL code 7c445560" in out[1][1]
    assert "*PART 2 color None -> '7c445560'" in out[2][1]
    text = (tmp_path / "out" / "main.k").read_text()
    assert "$PR_PART_COL 2 7c445560" in text and "$PR_PART_COL 3 7c445560" in text
    assert "FAILED" in out[4][1] and "no *PART with id 9" in out[4][1]


def test_without_a_viewer_the_view_tools_say_how_to_get_one(tmp_path, source, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("show", {"parts": [2]}),
        ("open_viewer", {}),
    ], viewer_file=tmp_path / "none.json")
    assert out[1][0] and "call open_viewer first" in out[1][1]
    assert out[2][0] and "no display here" in out[2][1]


def test_the_written_deck_comes_with_how_it_was_made(tmp_path, source):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("check", {}),
        ("write_result", {"path": str(tmp_path / "out"), "request": "left plate 50 % thicker"}),
    ])
    assert "how it was made" in out[3][1]
    record = tmp_path / "out" / "hbmtoolbox-session"
    assert "left plate 50 % thicker" in (record / "README.txt").read_text()
    assert "scale_thickness" in (record / "01-run001.py").read_text() or \
        "factor" in (record / "01-run001.py").read_text()
    assert "Plate_Left" in (record / "check.txt").read_text()


def test_show_draws_a_named_fringe_worked_out_once_per_version(tmp_path, source, viewer):
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("show", {"fringe": "thickness"}),
        ("show", {"fringe": "thickness", "fringe_range": [0, 5]}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("show", {"fringe": "thickness_change"}),
    ], viewer_file=tmp_path / "viewer.json")
    assert not any(err for err, _ in out), out
    shows = _calls(viewer, "show")
    assert shows[0]["fringe_file"].endswith("fringe.npz")
    assert shows[1]["fringe_file"] == shows[0]["fringe_file"]        # not worked out again
    assert shows[1]["fringe_range"] == [0, 5]
    assert "shell thickness [length]: 2 to 2 over 2 shell" in out[2][1]
    from HBMToolbox.Tools import ElementField

    change = ElementField.load(shows[2]["fringe_file"])
    eids, values = change.families["shell"]
    # part 2 went from 2.0 to 3.0
    assert dict(zip(eids.tolist(), values.tolist(), strict=True)) == {1: 1.0, 2: 0.0}


def test_a_fringe_is_a_known_quantity_or_a_file_of_the_workspace(tmp_path, source, viewer):
    stray = tmp_path / "stray.npz"
    stray.write_bytes(b"")
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("show", {"fringe": "stiffness"}),
        ("show", {"fringe": str(stray)}),
        ("run_script", {"code": 'f = Tools.ElementField("x", "", {"shell": ([1, 2], [1, 2])})'
                                '\nprint(f.save("mine.npz"))'}),
    ], viewer_file=tmp_path / "viewer.json")
    assert out[2][0] and "unknown fringe 'stiffness'" in out[2][1]
    assert out[3][0] and "must be one a run in the workspace wrote" in out[3][1]
    mine = out[4][1].strip().splitlines()[-1]
    again = _session(tmp_path / "second", [
        ("open_deck", {"path": str(source)}),
        ("open_viewer", {}),
        ("show", {"fringe": mine}),
    ], viewer_file=tmp_path / "viewer.json")
    # A file of another session's workspace is not this one's.
    assert again[2][0] and "must be one a run in the workspace wrote" in again[2][1]


def test_render_draws_a_fringe(tmp_path, source, monkeypatch):
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    server = build_server(root=tmp_path / "ws", units="t-mm-s")

    async def go():
        async with mcp.Client(server) as client:
            await client.call_tool("open_deck", {"path": str(source)})
            return await client.call_tool("render", {"fringe": "thickness", "width": 200,
                                                     "height": 150})

    result = asyncio.run(go())
    text = result.content[0].text
    if result.is_error and ("Offscreen" in text or "EGL" in text):
        pytest.skip(f"no offscreen GL here: {text}")
    assert not result.is_error, text
    assert "fringe: shell thickness [length] from 2" in text


def test_many_parts_changed_at_once_are_asked_about(tmp_path, source, monkeypatch):
    import server

    monkeypatch.setattr(server, "MANY_PARTS", 1)
    out = _session(tmp_path, [
        ("open_deck", {"path": str(source)}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
        ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2, 3],
                                                              "factor": 1.5}}),
        ("check", {}),
    ])
    assert "(note:" not in out[1][1]
    assert "2 parts were changed by this run" in out[2][1] and "the ribs" in out[2][1]
    assert "2 parts differ from version 0" in out[3][1]


def test_the_licence_notice_goes_to_stderr_at_start():
    import subprocess

    server_py = Path(__file__).resolve().parent.parent / "scripts-mcp" / "server.py"
    proc = subprocess.run([sys.executable, str(server_py), "--no-scripts"], input="",
                          capture_output=True, text=True, timeout=60)
    assert "what leaves this machine" in proc.stderr and "licence" in proc.stderr
    assert "--no-scripts switches it off" not in proc.stderr    # the notice follows the flags
    assert proc.stdout == ""                                    # stdout is the MCP channel


def test_write_result_refuses_a_version_edited_by_hand_after_the_check(tmp_path, source):
    """A viewer folds a hand edit into a new version at the start of ws_export: the
    check is of the version before, so the export is refused (nothing written)."""
    import recipe_loader
    from HBMToolbox import DynaParser
    from HBMToolbox.GlView import remote
    from HBMToolbox.Tools.workspace_service import WS_COMMANDS, WorkspaceService

    service = WorkspaceService(lambda name, params: recipe_loader.get(name).code(**params))
    edit_before = {"command": None}

    def handle(command, args):
        if command == edit_before["command"]:             # the user, at the worst moment
            edit_before["command"] = None
            deck = service.workspace.working_copy()
            deck.part(3).title = "By_Hand"
            service.workspace.commit(deck, "edited by hand")
        if command == "ws_open":
            return service.open(DynaParser.read(args["path"]), source=args["path"],
                                root=args["root"], units=args["units"])
        if command in WS_COMMANDS:
            return service.command(command, args)
        return {"deck": "", "label": "", "loading": False, "parts": 2, "elements": 2,
                "change": None, "selected_parts": 0}

    listener = remote.Listener(handle, path=tmp_path / "viewer.json").start()
    try:
        edit_before["command"] = "ws_export"
        out = _session(tmp_path, [
            ("open_viewer", {}),
            ("open_deck", {"path": str(source)}),
            ("run_recipe", {"name": "scale_thickness", "params": {"parts": [2], "factor": 1.5}}),
            ("check", {}),
            ("write_result", {"path": str(tmp_path / "out")}),
            ("write_result", {"path": str(tmp_path / "out")}),
        ], viewer_file=tmp_path / "viewer.json")
    finally:
        listener.close()
    assert not any(err for err, _ in out[:4]), out
    assert out[4][0] and "changed the model since the last check" in out[4][1]
    assert "call check again" in out[4][1]
    assert not (tmp_path / "out").exists()
    assert service.workspace.version == 2
    assert out[5][0] and "has not been checked" in out[5][1]   # the new version needs its check


def test_a_script_run_while_the_model_changed_is_not_committed(tmp_path, source):
    """The script ran on version 0; the user edits by hand meanwhile (version 1). Its
    result must not go on top: nothing is committed, the run says why, its output stays."""
    import recipe_loader
    from HBMToolbox import DynaParser
    from HBMToolbox.Tools.workspace_service import WorkspaceService
    from remote_workspace import RemoteWorkspace

    service = WorkspaceService(lambda name, params: recipe_loader.get(name).code(**params))
    service.open(DynaParser.read(source), source=str(source), root=str(tmp_path / "mem"))
    during = {"edit": True}

    def call(command, **args):
        if command == "ws_commit_file" and during["edit"]:     # the user, while it ran
            during["edit"] = False
            deck = service.workspace.working_copy()
            deck.part(3).title = "By_Hand"
            service.workspace.commit(deck, "edited by hand")
        return service.command(command, args)

    remote = RemoteWorkspace(call, service.status(), tmp_path / "scripts")
    code = "deck.part(2).title = 'By_Script'"
    result = remote.run(code, timeout=60)
    assert not result.ok and not result.changed and result.version is None
    assert "changed while the script ran" in result.error and "Run the script again" in result.error
    assert (tmp_path / "scripts" / "001" / "deck" / "main.k").is_file()    # kept
    assert service.workspace.version == 1                                  # only the hand edit
    assert service.workspace.deck().part(3).title == "By_Hand"
    assert service.workspace.deck().part(2).title != "By_Script"
    assert remote.known_version == 0                  # last answer: the materialize
    # run again on the current version: committed
    again = remote.run(code, timeout=60)
    assert again.ok and again.changed and again.version == 2
    assert (remote.known_version, remote.known_key) == (2, service.workspace.key())
    assert service.workspace.deck().part(3).title == "By_Hand"
    assert service.workspace.deck().part(2).title == "By_Script"


def test_open_viewer_without_a_viewer_says_so(monkeypatch, tmp_path):
    """A library checkout has no viewer: the error names how to give one, and
    render as the way without."""
    import server
    from mcp.server.mcpserver.exceptions import ToolError

    monkeypatch.delenv(server.VIEWER_ENV, raising=False)
    with pytest.raises(ToolError, match="no viewer is installed.*render"):
        server.viewer_command(None)
    with pytest.raises(ToolError, match="does not exist"):
        server.viewer_command(str(tmp_path / "missing.py"))
    script = tmp_path / "viewer.py"
    script.write_text("")
    assert server.viewer_command(str(script)) == [sys.executable, str(script)]
    # a relative path is made absolute: the viewer starts in another directory
    monkeypatch.chdir(tmp_path.parent)
    relative = f"{tmp_path.name}/viewer.py"
    assert server.viewer_command(relative) == [sys.executable, str(script.resolve())]
    monkeypatch.setenv(server.VIEWER_ENV, str(script))
    assert server.default_viewer() == str(script)
