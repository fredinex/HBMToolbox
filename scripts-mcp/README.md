# scripts-mcp

The MCP server, and what it runs for recurring tasks:
reviewed, parameterised scripts ("recipes") that a language model calls by name
instead of writing a script of its own. A recipe call is one tool call — no script to write,
no error-fix turns — and its output is known in advance, which is what a strict
names-only disclosure mode can allow when free `run_script` is switched off.

- `server.py` — the MCP server.
- `recipes/` — one file per recipe.
- `recipe_loader.py` — lists, searches and describes the recipes, and turns a call
  into the script text for `HBMToolbox.Tools.Workspace.run`.

## The server

Needs the MCP SDK (`pip install "mcp>=2.2"`, the `[mcp]` extra). The repository's
`.mcp.json` registers it for **Claude Code**, which asks once whether to enable
it. For **GitHub Copilot** in VS Code, put this in `.vscode/mcp.json`:

```json
{
  "servers": {
    "hbmtoolbox": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/bin/python",
      "args": ["${workspaceFolder}/scripts-mcp/server.py"]
    }
  }
}
```

For **Gemini CLI**, the repository's `.gemini/settings.json` registers it the
same way (`gemini mcp list` in the repository shows it connected); elsewhere,
`gemini mcp add --scope user hbmtoolbox /path/to/.venv/bin/python
/path/to/scripts-mcp/server.py`.

Then ask in the chat: *"open ~/models/thums/main.k, units t-mm-s; list the parts
with femur in the title; scale the thickness of R_FEMUR_NULL1 by 1.2; check it"*.

| Tool | Does |
| --- | --- |
| `open_deck(path, units=None)` | a new working copy of the deck, and its summary |
| `new_deck(title, units)` | an empty deck to build a model in, as the working copy |
| `inspect_deck(top=20)` | the current version's summary |
| `find_parts(pattern, limit=50)` | parts by title (regex) |
| `find_recipe(query)` / `run_recipe(name, params)` | the recipes below |
| `run_script(code)` | a generated script on a copy (off with `--no-scripts`) |
| `api_reference()` / `api_help(name)` | the library, for writing scripts |
| `render(parts=None, view='iso', ghost_rest=True, colour_by='part', ...)` | a picture drawn offscreen, with a legend of the shown parts' colours; ids written at the parts |
| `check(detail=0)` | the verdict on the current version: what changed, what is new; `detail` locates entities (`file:line`) |
| `undo()`, `status()` | step back; where things stand |
| `write_result(path, accept_findings=False, user_accepted=None, request=None)` | the current version out -- only after a passing `check`, or with the user's words accepting the findings quoted in `user_accepted` -- with `hbmtoolbox-session/` beside it: the scripts that made it, the check, a picture of the changed parts before and after |
| `open_viewer()` | the live 3D window beside the chat (a viewer, see below), on the current version; it follows each new version |
| `show(parts=None, ghost_rest=True, view=None, colour_by='part', highlight=None, picture=False)` | `render`'s parameters, on the user's screen; `picture` also returns what the window shows |
| `show_change(version=None, picture=False)` | the change against version 0 in the window: moved parts as a fringe of their displacement with the original ghosted, card-only changes violet, added parts gold |
| `get_selection()` | the parts the user selected in the window |
| `get_visible_parts()` | the parts shown solid in the window, not hidden or ghosted: "the active parts" |

The deck is read and changed on this machine only; the model sees what the tools
return. `--no-scripts` leaves recipes only, whose output is known in advance;
`--values` adds bounding box and parameter values to summaries (default: names
and ids only). Scripts and file-workspace recipes run in a process of their own with the
timeout and memory cap; recipes run in the viewer's memory (with `open_viewer`) run in
its process without timeout, memory cap or bubblewrap -- `limits` in the result
says which applied. Scripts, recipes and renders in their own process run under bubblewrap where it works
(`--sandbox auto`, the default): no network, no API keys from the environment,
the workspace read-only, only the run directory writable, the rest of the home
directory absent. `--sandbox on` refuses to start without it -- the setting for
a confidential model; `status` says which is in force. A recipe that reads a
file outside the workspace (a morph target) needs `--sandbox-read DIR`.
`--wrapper` puts a further layer (`systemd-run`) in front of every run. See the
module docstring of `server.py`.

The live window is a viewer: a program that speaks `HBMToolbox.GlView.remote`
and takes `--listen PATH`, named by `--viewer PROGRAM` or `$HBMTOOLBOX_VIEWER_PROGRAM`
(a `.py` runs with the server's Python). The library ships none; without one,
`open_viewer` says so and `render` draws pictures as before. `open_viewer` starts
it (or finds one the user started that way) and drives it over
`HBMToolbox.GlView.remote` -- `127.0.0.1` only, a random key in a file only the
user can read (`$XDG_RUNTIME_DIR/hbmtoolbox/viewer.json`), JSON view commands and
nothing else. It reads the workspace's decks and writes nothing; it runs outside
the sandbox, as it needs the display.

## Using the recipes without the server

```python
import sys; sys.path.insert(0, "scripts-mcp")
import recipe_loader as rl
from HBMToolbox.Tools import Workspace

for r in rl.find("thickness"):
    print(r.line())                  # scale_thickness(parts, factor) -- Scale the ...

ws = Workspace("model/main.k")
result = ws.run(rl.get("scale_thickness").code(parts=[81000101], factor=1.2))
print(result.text())
print(ws.check(units="t-mm-s").text())
ws.export("model_thicker/")
```

## The recipes

| Recipe | Does | Changes the model |
| --- | --- | --- |
| `find_parts(pattern, limit=50)` | parts whose title matches a regex, with section, material, size | no |
| `mass(parts=None, limit=20)` | mass, CoG, inertia | no |
| `mesh_quality(parts=None, limit=20)` | element quality findings | no |
| `part_references(parts, limit=20)` | elements, sets and everything else that depends on parts | no |
| `add_elastic_material(title, density, youngs_modulus, poisson=0.3)` | a `*MAT_ELASTIC` for parts made from scratch | yes |
| `mesh_extrusion(section, length, size, material=None, ...)` | a beam, plate, tube or cylinder as a new part, in hexahedra (a few pentahedra) or with `elements="tetra"` in tets | yes |
| `fill_with_tets(hull_parts, part=None, material=None, size=None, ...)` | tetrahedra in the body a closed set of shell parts encloses; with `size` its surface is meshed to that edge length first | yes |
| `hex_fill(hull_parts, size, part=None, material=None, ...)` | hexahedra in the body a closed set of shell parts encloses (overlay grid and a pillow layer); nodes of their own, sharp edges rounded | yes |
| `remesh_part(part, size, elements="tetra", surface=None, neighbours="refuse", ...)` | a solid part meshed anew in place, in tetrahedra (surface kept or new) or hexahedra; coats on the surface made anew, neighbours refused or tied, a fitting section | yes |
| `extract_parts(parts)` | the parts as a self-contained model: the new version is the sub-deck | yes |
| `scale_thickness(parts, factor)` | per-part shell thickness, other parts untouched | yes |
| `translate_parts(parts, offset)` | move parts; reports nodes shared with others | yes |
| `rotate_parts(parts, axis, angle, center=(0, 0, 0))` | rotate parts, angle in degrees | yes |
| `colour_parts(parts, colour, alpha=255)` | display colour as the PRIMER `$PR_PART_COL` code on each `*PART` (name, `#rrggbb` or RGB) | yes (comment only) |
| `set_material_value(parts, field, factor=None, value=None)` | a material field (`ro`, `e`, ...) for these parts only; a shared material is copied for them | yes |
| `orient(operation, values=None, axis=None, angle=None, parts=(), ...)` | translate, rotate or scale parts, elements or nodes, globally or in a local system | yes |
| `fit_label_ranges(files=None)` | renumber ids outside their include file's label range into it | yes |
| `rename_part(part, title)` | a new title on the `*PART` | yes |
| `delete_parts(parts)` | the parts and what belonged to them alone; lists what still names them | yes |
| `end_time(end_time, all_cards=False)` | `ENDTIM` of `*CONTROL_TERMINATION`; with several cards, lists them and asks | yes |
| `renumber(offset, kinds=None)` | add an offset to ids of some or all kinds | yes |
| `convert_units(source, target)` | convert the whole model between unit systems | yes |
| `smooth_parts(parts, angle=None, spikes=0.1, ...)` | put back spike nodes, even out distorted elements | yes |
| `calibrate_smoothing(parts, angle=None, tolerance=None, reference=None)` | find smoothing settings | no |
| `morph_to_target(target, parts, use_tied=False, ...)` | deform to a target deck, kriging the parts to follow their interface | yes |

## Writing a recipe

A recipe is a file `recipes/<name>.py`:

```python
"""One line: what it does -- this is what find() searches and lists.

Parameters
----------
parts : list of int
    Part ids.
factor : float
    ...

Anything the caller should know: what it leaves alone, when it fails.
"""

from HBMToolbox.Tools import scale_shell_thickness


def run(deck, *, parts, factor):
    report = scale_shell_thickness(deck, {int(p): float(factor) for p in parts})
    print(report.summary())
    if not report.ok:
        raise SystemExit("not every part could be scaled -- the run fails and makes no version")
```

The rules, and why:

- **`run(deck, *, ...)`, keyword-only parameters, literal defaults.** The loader
  reads the signature without importing the file, and calls are made with JSON
  values — numbers, strings, lists — so a model can fill them in.
- **The work is a library call.** The operation belongs in `HBMToolbox`, tested
  there and usable from the command-line scripts and any application; the recipe only
  translates parameters and prints the outcome. If the library has no function
  for it yet, write that first.
- **Change `deck` in place, or return a new one.** A recipe that builds a
  different deck (a sub-deck) returns it; it becomes the next version, so
  `check` and `write_result` work on it like on any change.
- **Print a short result, and fail loudly.** What a recipe prints is what the
  model reads. When it cannot do all it was asked, it raises `SystemExit` with a
  one-line reason: the Workspace then makes no version, and nothing half-done
  reaches the model's next step.
- **Parts by id.** Selecting by title is `find_parts`' job, and its list is
  meant to be looked at before anything acts on it.
- **A short first phrase.** The server's instructions list every recipe by its
  required parameters and its summary up to the first colon, bracket or comma;
  clients cut them off at 4096 characters, so a test keeps them below 4000.
- **Tested.** `tests/test_recipes.py` runs every recipe in a Workspace and judges
  the result with `ChangeCheck`: the change it makes must be the one it names,
  touching the parts expected and nothing else. A recipe without a case there
  fails the suite.
