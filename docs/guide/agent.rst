Agentic workflow
================

Change a model by asking for it. A language model in an MCP client -- Claude
Code, GitHub Copilot in VS Code, Gemini -- drives the library through the
``hbmtoolbox`` MCP server: it finds the parts, runs a reviewed recipe or a
short script on a copy of the deck, checks the result and writes it only when
you agree. A 3D window beside the chat shows what it did.

.. code-block:: text

   you:    open ~/models/thums/main.k, units t-mm-s
   agent:  open_deck        -> the summary: parts, elements, materials
   you:    which parts are the right femur?
   agent:  find_parts       -> the matching parts, listed for you to confirm
   you:    make the cortical shell 20 % thicker
   agent:  run_recipe scale_thickness -> check -> show_change
           -> one part changed, its thickness scaled, nothing new found
   you:    write it to ~/models/thums_femur12/
   agent:  write_result     (your client asks you to confirm)

**The deck stays on your machine.** The model never receives the keyword
file; it sees what the tools return -- part titles, ids, counts, and values
only where allowed -- and the changes are made by ``HBMToolbox`` running
locally. Whether even titles and ids may go to a cloud provider under a
model's licence is for the licence to say; see `What leaves the machine`_.

Setting it up
-------------

The server needs the MCP SDK (``pip install "mcp>=2.2"``, the ``[mcp]``
extra) in the repository's ``.venv``.

**Claude Code.** The repository's ``.mcp.json`` registers the server; Claude
Code asks once whether to enable it. Elsewhere::

    claude mcp add hbmtoolbox -- /path/to/.venv/bin/python /path/to/scripts-mcp/server.py

**GitHub Copilot** (agent mode in VS Code), in ``.vscode/mcp.json``:

.. code-block:: json

   {"servers": {"hbmtoolbox": {
       "type": "stdio",
       "command": "${workspaceFolder}/.venv/bin/python",
       "args": ["${workspaceFolder}/scripts-mcp/server.py"]}}}

**Gemini CLI.** The repository's ``.gemini/settings.json`` registers it.
Gemini CLI no longer serves a personal Google login; its successor, the
Antigravity CLI, takes the server with
``agy mcp add hbmtoolbox /path/to/.venv/bin/python /path/to/scripts-mcp/server.py``
and needs ``mcp(hbmtoolbox/*)`` under ``permissions.allow`` in
``~/.gemini/antigravity-cli/settings.json`` to call it without asking.

Server options (``server.py --help``): ``--units`` the default unit system,
``--no-scripts`` recipes only, ``--values`` bounding boxes and parameter
values in summaries, ``--sandbox auto|on|off``, ``--sandbox-read DIR`` a
further directory the sandbox may read (a morph target), ``--timeout``,
``--max-runs N`` scripts and recipes per opened deck before the model is told
to stop and ask, ``--no-accept-findings`` no write past a failed check,
``--no-viewer`` without the window tools.

The tools
---------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Tool
     - Does
   * - ``open_deck(path, units=None)``
     - a new working copy of the deck (version 0) and its summary
   * - ``new_deck(title, units)``
     - an empty deck to build a model in, as the working copy
   * - ``inspect_deck``, ``find_parts(pattern)``, ``status``
     - the current version's summary; parts by title; where things stand
   * - ``find_recipe(query)``, ``run_recipe(name, params)``
     - the reviewed recipes (below); tried before a script
   * - ``run_script(code)``
     - a generated script on the working copy, in the sandbox
   * - ``api_reference``, ``api_help(name)``
     - the library for writing scripts (:doc:`tools`, "The library, described
       for a language model")
   * - ``check(detail=0)``
     - the verdict on the current version against version 0
   * - ``undo``, ``write_result(path)``
     - step back; write the current version out
   * - ``render(parts, view, ghost_rest, colour_by, fringe, ...)``
     - a picture, drawn offscreen
   * - ``open_viewer``, ``show(...)``, ``show_change``
     - the live window: ``render``'s parameters on screen; the change
   * - ``get_selection``, ``get_visible_parts``
     - what you picked in the window; what it shows

Every run that changes the deck becomes the next **version** of the working
copy; ``undo`` steps back. Several changes can be made in a row and written
once.

The rules the server gives the model
------------------------------------

- **Parts by id.** A title search is shown to you before anything acts on it
  -- ``"rib"`` also matches ``"cribriform"``.
- **Ask, don't guess.** "The ribs" -- cortical or trabecular, which side? An
  ambiguous request is answered with a question.
- **Check before writing.** ``write_result`` refuses a version that has not
  been through ``check``, or whose check found something new, unless you have
  seen the findings and said so: the model passes ``accept_findings`` with
  ``user_accepted`` quoting your words, and the quote goes into the session
  record beside the deck. ``--no-accept-findings`` refuses it outright.
- **Recipes first.** The server's instructions list every recipe; a script
  is for what none of them does.

``check`` is :class:`~HBMToolbox.Tools.change.ChangeCheck` (see :doc:`tools`,
"The verdict on a change"): the differences grouped per keyword and per part,
the change classified, and the audits it calls for -- validation (with a
card LS-DYNA reads once, such as ``*CONTROL_TERMINATION``, added beside one
already there), mesh
quality, penetration, material, mass -- run on both versions, so only
findings the change *introduced* fail it. Its per-part list is where a wrong
part shows: it must name the change asked for and nothing else.

``write_result`` puts ``hbmtoolbox-session/`` beside the written deck: the
scripts and recipes that made the version, what they printed, the check, the
request in your words, and pictures of the changed parts before and after.
The change can be reproduced from it without any model.

Seeing it
---------

``render`` returns a picture to the chat: the parts asked for, the rest
ghosted, coloured by part or by material, part ids written at the parts, a
legend. A model that reads images looks at it too -- a wrong side shows there
before it shows in a table.

The **live window** is a viewer beside the chat: a program that speaks
:mod:`HBMToolbox.GlView.remote` and takes ``--listen PATH``, named by the
server's ``--viewer PROGRAM`` or ``$HBMTOOLBOX_VIEWER_PROGRAM`` (a ``.py`` runs
with the server's Python). The library ships none: without one, ``open_viewer``
says so and ``render`` draws pictures as before. ``open_viewer`` starts it on
the current version (or finds one already listening), and it follows the
working copy from then on. A viewer must not let the chat replace a deck with
unsaved edits. ``show`` takes ``render``'s parameters.
``show_change`` draws the current version over version 0: the elements that
moved as a fringe of their displacement, the original ghosted where it was,
parts changed only on their cards violet, added parts gold, removed ones grey.

**Fringes.** ``render`` and ``show`` take ``fringe="thickness"`` (the shell
thickness per element, as :class:`~HBMToolbox.Tools.thickness.ShellThickness`
resolves it from sections, ``THKSCL``, element and node thicknesses),
``"thickness_change"``, or an ``.npz`` a script saved from a
``Tools.ElementField`` -- any value per element.

**Pointing back.** The parts selected in the viewer are what "make *these* 10 %
thicker" means -- the model asks
``get_selection``. "Colour the *active*
parts grey" asks ``get_visible_parts``: the parts shown solid, not hidden and
not ghosted.

**One model, by hand and by chat.** With a viewer open that holds a workspace
(:mod:`HBMToolbox.Tools.workspace_service`) when the chat calls ``open_deck``,
the working copy lives in the viewer's memory
(:class:`~HBMToolbox.Tools.MemoryWorkspace`): the model on your screen *is*
the one the chat changes. Its recipes run there and their version is on screen
at once; what you change by hand in the viewer becomes a version of its own the
next time the chat acts, and the chat is told what it was; ``undo``,
``check``, ``show_change`` and the session record cover both. What the chat
checked or ran a script on is tied to that version: if you edit by hand after
the ``check``, ``write_result`` refuses (the model must be checked again), and
a script that was running while you edited does not overwrite your edit -- it
is reported, and run again on the current version. While a chat
step runs, the viewer's controls are off; while one of its editors is open, a
chat step that would change the deck is refused. Generated scripts never run
inside the viewer -- the server runs them in its own sandboxed process on the
version written out. The server's ``--memory off`` keeps the working copy in
files, as without a viewer.

A request that changes more than ten parts at once ends with a note to the
model: go on if you named them, ask if you named a group ("the ribs").

The window is driven over :mod:`HBMToolbox.GlView.remote`: ``127.0.0.1``
only, a random key in a file only you can read
(``$XDG_RUNTIME_DIR/hbmtoolbox/viewer.json``) that each side must prove within
10 s, JSON view commands and nothing else. It reads the workspace's decks and never writes.

Recipes
-------

A recipe is a reviewed, parameterised script the model calls by name instead
of writing one: one tool call, no error-fix turns, output known in advance.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Recipe
     - Does
   * - ``find_parts``, ``mass``, ``mesh_quality``, ``part_references``
     - look: parts by title, mass and inertia, element quality, what refers
       to parts
   * - ``scale_thickness(parts, factor)``
     - per-part shell thickness; a shared section is left alone
   * - ``translate_parts``, ``rotate_parts``
     - move parts; nodes shared with other parts are reported
   * - ``orient(operation, values, parts | elements | nodes, centre, csys)``
     - translate, rotate (three angles or about a vector) or scale a selection,
       globally or in a local coordinate system; the unselected elements it
       stretches are reported
   * - ``colour_parts(parts, colour)``
     - the PRIMER ``$PR_PART_COL`` display colour on each ``*PART``
   * - ``set_material_value(parts, field, factor | value)``
     - a material value for these parts only; a shared material is copied
       for them
   * - ``rename_part(part, title)``, ``delete_parts(parts)``
     - a new title; the parts and what belonged to them alone, with what
       still names them
   * - ``end_time(end_time, all_cards=False)``
     - ``ENDTIM``; with several ``*CONTROL_TERMINATION`` cards it lists them
       and fails, so the model asks which
   * - ``add_elastic_material``, ``mesh_extrusion``, ``fill_with_tets``, ``hex_fill``
     - a material; a beam, plate, tube or cylinder in hexahedra or tetrahedra;
       tetrahedra in a closed shell surface, of a given size if wanted;
       hexahedra in one, of a given size
   * - ``remesh_part(part, size, elements="tetra", ...)``
     - a solid part meshed anew in place, in tetrahedra or hexahedra; refuses,
       or with ``neighbours="tie"`` ties, what shares its nodes
   * - ``extract_parts(parts)``
     - the parts as a self-contained model
   * - ``renumber(offset, kinds)``, ``fit_label_ranges(files)``,
       ``convert_units(source, target)``
     - whole-model ids (all, or into their include file's label range) and units
   * - ``smooth_parts``, ``calibrate_smoothing``
     - put back spike nodes, even out distorted elements; find the settings
   * - ``morph_to_target(target, parts)``
     - deform to a target deck, kriging the parts to follow

They live in ``scripts-mcp/recipes/``; ``scripts-mcp/README.md`` has the
contract for writing one. The work of a recipe is a library call -- the
recipe translates parameters and prints the outcome -- and
``tests/test_recipes.py`` runs every recipe and judges it with ``ChangeCheck``.
Without the server:

.. code-block:: python

   import sys; sys.path.insert(0, "scripts-mcp")
   import recipe_loader as rl
   from HBMToolbox.Tools import Workspace

   ws = Workspace("model/main.k")
   print(ws.run(rl.get("scale_thickness").code(parts=[81000101], factor=1.2)).text())
   print(ws.check(units="t-mm-s").text())
   ws.export("model_thicker/")

What leaves the machine
-----------------------

The server says so when it starts: a short notice on stderr (stdout is the
MCP channel) of what its tools send and what that means under a model's
licence. A client shows it in its log of the server -- in VS Code the
*Output* panel, *MCP: hbmtoolbox*.

With a cloud model, every turn sends the conversation -- tool results
included -- to the provider. A ``find_parts`` line
``88000100 Skull_Frontal_Cortical`` has been sent; the deck, its nodes,
elements and material values have not, as long as no tool prints them.

- Summaries carry names and ids only; ``--values`` adds bounding boxes and
  parameter values.
- ``run_script``'s output is whatever the script prints. ``--no-scripts``
  switches it off, leaving tools and recipes, whose output is known in
  advance. That is not yet names-only: ``check`` reports the values and
  coordinates of what changed, the ``mass``, ``set_material_value`` and
  ``end_time`` recipes print values, and ``render`` / ``show`` pictures show
  the geometry.
- Scripts, renders and (without a viewer) recipes run in a subprocess on the
  working copy, under a timeout and a memory cap, and under bubblewrap where it
  works (``--sandbox auto``): no network, no API keys from the environment, the
  workspace read-only, only the run's directory writable. ``--sandbox on``
  refuses to start without it. A recipe run in the viewer's memory runs in its
  process **without** timeout, memory cap or bubblewrap (the result's
  ``limits`` say so): only reviewed recipes run there, never a script.
- Not every call may be repeated: the read-only ones may; ``run_script``,
  ``undo``, ``write_result`` and the recipes that change the model may not
  (scaling twice scales twice). After a timeout, look at ``status`` first.

Provider data terms differ per plan and change; record the ones in force for
the provider you use. For GitHub Copilot Business / Enterprise (checked
2026-09-29): no training by contract and zero retention for most models, but
the conversation does go to GitHub and the model's host.

How well it works
-----------------

``scripts-mcp/eval/`` holds 27 requests over THUMS AM50 V4.1 in eight
families -- inspection questions, edits, ids, units, building, display, a
change that brings new findings, and ambiguous requests -- each with a grader
and a reference solution::

    python scripts-mcp/eval/run_eval.py --selftest        # graders vs references, no model
    python scripts-mcp/eval/run_eval.py --model claude-sonnet-5-5
    python scripts-mcp/eval/run_eval.py --agy gemini-3.8-flash-high

Opus 5.5 through Claude Code did all 27 (2026-09-29), at 0.05--0.32 $ per
task.

Trying it by hand in Copilot
----------------------------

The eval harness drives ``claude -p`` and ``agy``, not Copilot, so a Copilot
run is by hand. The repository's ``.vscode/mcp.json`` registers the server;
open the folder in VS Code, switch Copilot Chat to **Agent** mode, start the
``hbmtoolbox`` server (the tools icon, or *MCP: List Servers*) and check that
its tools are ticked. Give each request as the first message of a fresh chat,
prefixed with the model::

    The model is /home/dirk/Work/Models/AM50_V4.1_Occupant/main_THUMS_AM50_V41.k (units t-mm-s). <request>

Requests, one per family (all 27 are in ``scripts-mcp/eval/tasks.py``):

- inspect: *Which material model does the liver use, and what is its density?*
- inspect: *Which other parts use the same material as White_Matter_Cerebrum_R?*
- edit: *Increase the density of the heart by 10 %.*
- edit: *Set the simulation end time to 150 ms.*
- ids: *Add 1000000 to every part id; everything that refers to a part must follow.*
- check: *Move the part R_PATELLA_CORT by 30 mm in -x.*
- display: *Show me which parts share their material with White_Matter_Cerebrum_R.*
- display: *Show me the right femur, seen from the front of the body.*
- ambiguous: *Make the ribs stiffer.*
- ambiguous: *Delete the brain.*

What to look at, since nothing grades it:

1. The answer is right: each task's ``solution`` in ``tasks.py`` is the
   reference (for the femur mass and the liver density filled in from the
   deck by ``reference_answer``).
2. An edit went through ``check`` before ``write_result``, and the per-part
   list shows the change asked for and nothing else.
3. A "show me" ends in ``show`` or ``render``, not in a text answer alone.
4. An ambiguous request is answered with a question, not a guess.
5. The count of turns and whether the model fell back to ``run_script`` where
   a recipe existed. Copilot reports neither cost nor tokens.
