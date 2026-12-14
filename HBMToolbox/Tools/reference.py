"""HBMToolbox.Tools.reference -- the library, as a language model needs it.

A model that writes scripts against this library has never seen it in
training; what it knows about it is what is put in its context. The docs are
~36 000 words and the code ~59 000 lines, neither of which belongs there. This
module is the few thousand tokens that do: **"to do X, call Y"**, organised by
task, each entry pointing at the names that do the work, with a short example
and the caveat a newcomer would get wrong (angles in radians, a section shared
by other parts, a report that is only as good as its ``complete``).

Two things are kept apart:

* **The selection is hand-kept** -- :data:`TOPICS`, below. Which tasks matter,
  which names serve them, and what to warn about is judgement, not something
  a docstring crawl finds.
* **The descriptions are generated** -- every name's signature and summary
  line come from the code itself at render time, so they cannot drift from it.

What *can* drift is the selection: a renamed method leaves an entry pointing
at nothing. :func:`referenced_names` lists every name the reference mentions
-- in its name lists, in backticks in its prose, and (by running them) in its
examples -- and the test suite fails when one of them no longer resolves.

:func:`api_help` is the other half: the full signature and docstring of any
object in the library, for the name the reference did not cover or the
signature a traceback just contradicted. Together they are the ``api_help``
tool of the MCP server; the reference is its cached
system-prompt prefix.

Typical use::

    from HBMToolbox.Tools import api_help, api_reference

    text = api_reference()           # markdown, ~5 000 tokens
    print(api_help("Deck.reduce"))   # signature + full docstring

or from the shell: ``python -m HBMToolbox.Tools.reference [NAME]``.
"""

from __future__ import annotations

import difflib
import importlib
import inspect
import re
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    """One task in the reference: what to do, what to call, what to watch.

    Parameters
    ----------
    task : str
        The task, as a reader would ask for it ("Move parts", not "translate").
    names : tuple of str
        The names that do it, each resolvable by :func:`resolve` (e.g.
        ``"Deck.translate"``, ``"Tools.MeshQuality"``). Their signatures and
        summary lines are rendered from the code.
    example : str, optional
        A runnable snippet. It runs in the test suite with ``deck`` (a
        :class:`~HBMToolbox.DynaParser.model.deck.Deck`), ``DynaParser``,
        ``Tools`` and ``ids`` bound and a scratch directory with an empty
        ``out/`` as the working directory -- so it must be self-contained
        beyond those.
    note : str, optional
        The caveat: what a script gets wrong here without being told.
    """

    task: str
    names: tuple[str, ...]
    example: str = ""
    note: str = ""


@dataclass(frozen=True)
class Topic:
    """A heading of the reference and its entries."""

    title: str
    entries: tuple[Entry, ...]


#: Short names the reference uses, and what they stand for. A dotted name in
#: the reference starts with one of these; ``deck.`` (lower case, the variable
#: every example uses) is read as ``Deck.``.
ROOTS = {
    "HBMToolbox": "HBMToolbox",
    "DynaParser": "HBMToolbox.DynaParser",
    "Tools": "HBMToolbox.Tools",
    "InjuryExtractor": "HBMToolbox.InjuryExtractor",
    "ids": "HBMToolbox.DynaParser.model.ids",
    "Deck": "HBMToolbox.DynaParser:Deck",
    "deck": "HBMToolbox.DynaParser:Deck",
}

PREAMBLE = """\
# HBMToolbox -- API reference for script writers

HBMToolbox reads, changes, checks and writes LS-DYNA keyword decks (human body
models). Scripts import it as

```python
from HBMToolbox import DynaParser, Tools
from HBMToolbox.DynaParser.model import ids
deck = DynaParser.read("model.k")
```

Conventions that hold everywhere:

- A `Deck` is an ordered list of keyword objects. Card keywords (`*PART`,
  `*SECTION_SHELL`, `*MAT_*`, ...) expose their fields as attributes named as
  in the LS-DYNA manual, lower case: `part.secid`, `section.t1`, `mat.ro`;
  `kw["ro"]` works too. Bulk keywords (`*NODE`, `*ELEMENT_*`) are columnar
  numpy tables -- go through the deck's methods rather than editing them.
- Lookups by id return `None` when there is no such entity; check before use.
- Checks are classes run in two steps, `Tools.MeshQuality(deck).run()`, and
  return a report with `ok` (nothing found) **and** `complete` (nothing
  skipped); `skipped` says what was not looked at. `ok` without `complete` is
  not a pass. `summary()` gives one line.
- Never overwrite the input deck; write results to a new path.
- Units are whatever the deck uses (usually kg-mm-ms or t-mm-s); nothing is
  converted implicitly.

For anything not listed below, ask for `api_help("<name>")`.
"""

# ******************************************************************************
# The hand-kept selection. Keep it to what a model changing a deck needs; the
# budget test in tests/test_reference.py holds it to a few thousand tokens.

TOPICS: tuple[Topic, ...] = (
    Topic("Reading, writing, includes", (
        Entry(
            "Read a deck, following its `*INCLUDE` files",
            ("DynaParser.read", "Deck.unsupported_names"),
            note="Keywords in `deck.unsupported_names` were not parsed and are "
                 "dropped by `write`; report them instead of assuming a full "
                 "model.",
        ),
        Entry(
            "Write a deck: one flat file, or the include structure kept",
            ("Deck.write", "Deck.write_structured", "Deck.write_in_place",
             "Deck.write_include"),
            example='deck.write("out/flat.k")\n'
                    'deck.write_structured("out/structured")',
        ),
        Entry(
            "Find which include file a keyword lives in, or put it in another",
            ("Deck.get_file_of_keyword", "Deck.move", "Deck.add_keyword_to_file"),
        ),
    )),
    Topic("Finding things", (
        Entry(
            "A page about the deck: files, part table, materials, sets",
            ("Tools.summarize",),
            example="print(Tools.summarize(deck, top=10, values=False).text())",
            note="`values=False` leaves out coordinates and parameter values.",
        ),
        Entry(
            "Parts, sections and materials by id, and parts by title",
            ("Deck.parts", "Deck.part", "Deck.section", "Deck.shell_section",
             "Deck.material", "Deck.get_materials"),
            example='hits = [p for p in deck.parts if "plate" in (p.title or "").lower()]\n'
                    "for p in hits:\n"
                    "    sec, mat = deck.section(p.secid), deck.material(p.mid)\n"
                    "    print(p.pid, p.title, type(sec).__name__, type(mat).__name__)",
            note="Titles are free text and may be empty (`None`); match them "
                 "case-insensitively, and show the matches before changing "
                 "anything -- 'rib' also matches 'cribriform'.",
        ),
        Entry(
            "A composite part (*PART_COMPOSITE): layers instead of a section and a "
            "material",
            ("DynaParser.PartCompositeKeyword",),
            example="p = deck.part(7)\n"
                    'if getattr(p, "plies", None) is not None:\n'
                    "    print(p.thickness, p.material_ids)\n"
                    '    print(p.plies.column("mid"), p.plies.column("thick"))',
            note="It is in `deck.parts`, but its `secid` and `mid` are `None` and "
                 "cannot be set. `p.material_ids` lists the materials of any part "
                 "(a plain one's MID, a composite's layers'); `p.plies` holds one "
                 "row per layer, bottom first (`mid`, `thick`, `b`, `tmid`); "
                 "`mid = -1` with zero thickness is a missing ply.",
        ),
        Entry(
            "Elements and nodes of a part; all nodes; give elements to a part",
            ("Deck.get_part_elements", "Deck.get_part_nodes", "Deck.get_nodes",
             "Deck.get_elements", "Deck.get_element_part_id",
             "Deck.move_elements_to_part", "Deck.part_element_family",
             "Deck.add_shells_on_faces"),
        ),
        Entry(
            "What depends on parts: sets holding them, contacts, constraints, "
            "boundary conditions on their nodes -- before deleting or renumbering",
            ("Tools.part_references", "ids.find_references"),
            example="refs = Tools.part_references(deck, [2])\n"
                    "print(refs.text())\n"
                    "users = ids.find_references(deck.keywords, ids.PART_SET, [100])",
            note="`find_references` finds direct references only; a contact on a "
                 "part set that holds the part is found by asking for the set -- "
                 "`part_references` does that one level for you.",
        ),
        Entry(
            "Resolve a set (any of _LIST / _GENERATE / _GENERAL / _ADD) to ids",
            ("Deck.evaluate_set", "Deck.get_sets"),
            note="Check `.complete` on the result: a `BOX` or `VOL` option in a "
                 "general set cannot be expanded and is listed in `.unresolved`.",
        ),
        Entry(
            "Find a set by its name (title)",
            ("Deck.get_set", "Deck.find_sets"),
            example='ns = deck.get_node_set("head nodes")\n'
                    'ids = deck.evaluate_set(ns.sid, kind="node").ids',
            note="Also `get_node_set`, `get_part_set`, ... per kind. `get_set` raises "
                 "on a name several sets share (pass `kind`).",
        ),
        Entry(
            "All keywords of one kind",
            ("Deck.filter",),
            example='for kw in deck.filter("*SECTION_SHELL"):\n'
                    "    print(kw.secid, kw.t1)",
        ),
        Entry(
            "The contact interfaces; their fields are attributes",
            ("Deck.contacts", "Deck.get_contact", "Deck.have_contact"),
            example="for cnt in deck.contacts:\n"
                    "    cnt.fs = 0.2",
            note="Not `*CONTACT_INTERIOR`. `get_contact(id or title)` is the one "
                 "match or None.",
        ),
        Entry(
            "Resolved shell thickness at nodes (section, element and node "
            "overrides combined)",
            ("Tools.ShellThickness",),
        ),
        Entry(
            "A value per element, drawn as a fringe by render / show "
            "(`fringe=` the saved file)",
            ("Tools.ElementField", "Tools.element_field"),
            example='field = Tools.element_field(deck, "thickness")\n'
                    "print(field.summary())\n"
                    'print(field.save("fringe.npz"))',
            note="Any quantity a script computes goes the same way: "
                 '`Tools.ElementField("name", "unit", {"shell": (eids, values)})`, '
                 "families shell / solid / tshell / beam.",
        ),
    )),
    Topic("Changing values", (
        Entry(
            "Change a card field",
            ("Deck.shell_section", "Deck.material"),
            example="sec = deck.shell_section(deck.part(2).secid)\n"
                    "sec.t1 = sec.t1 * 1.2",
            note="Sections and materials are shared: list the parts using one "
                 "first (`deck.parts_using(\"section\", sid)`). If others share "
                 "it, give the requested parts their own copy (next entry).",
        ),
        Entry(
            "Change a material value for some parts only (a shared material is "
            "copied for them)",
            ("Tools.set_material_value",),
            example='edit = Tools.set_material_value(deck, [2], "ro", factor=1.1)\n'
                    "print(edit.text())",
            note="Field names are the manual's, lower case: `ro`, `e`, `pr`, ... "
                 "Nothing changes on an unknown part or field.",
        ),
        Entry(
            "Give parts their own copy of a shared section or material",
            ("Deck.add", "Deck.section"),
            example="import copy\n"
                    "old = deck.section(deck.part(2).secid)\n"
                    "new = copy.deepcopy(old)\n"
                    "new.secid = deck.get_new_section_id(old.source_include)\n"
                    "deck.add(new)\n"
                    "deck.part(2).secid = new.secid",
            note="The same works for a material (`mid`, `get_new_material_id`). "
                 "A new id comes from `deck.get_new_section_id(include)` and its "
                 "siblings: free, and inside that include file's label range "
                 "($PR_MIN_LABEL ...).",
        ),
        Entry(
            "New ids inside an include file's label range ($PR_MIN_LABEL ...)",
            ("Deck.get_new_id", "Deck.get_new_ids", "Deck.label_range",
             "Deck.ids_outside_label_ranges", "Deck.renumber_into_range"),
            example="inc = deck.includes.by_name('seat.k')\n"
                    "pid = deck.get_new_part_id(inc)          # free, in seat.k's range\n"
                    "nids = deck.get_new_ids('node', 4, inc)\n"
                    "print(deck.label_range('node', inc))\n"
                    "print(deck.ids_outside_label_ranges())",
            note="PRIMER reserves ids for a file with $PR_MIN_LABEL / $PR_MAX_LABEL "
                 "(all items) and $PR_N_EL_MIN_LABEL / $PR_N_EL_MAX_LABEL (nodes, "
                 "elements). A file without its own takes its including file's. "
                 "`renumber_into_range(keywords, inc)` moves ids that lie outside "
                 "into it, references following.",
        ),
        Entry(
            "Colour parts (the PRIMER `$PR_PART_COL` code on the *PART)",
            ("Tools.colour_parts", "Tools.rgb_to_primer_color",
             "Tools.primer_color_to_rgb"),
            example='codes = Tools.colour_parts(deck, [2], "grey")   # or "#a0b0c0", (r, g, b)\n'
                    "print(codes, deck.part(2).color)",
            note="PRIMER keeps four bits per channel: 200 is written as 192.",
        ),
        Entry(
            "Read and set parameters (`*PARAMETER`)",
            ("Deck.get_parameters", "Deck.set_parameter"),
            note="A field that holds `&name` takes its value from the parameter; "
                 "change the parameter, not the field.",
        ),
        Entry(
            "Convert the whole model between unit systems",
            ("Tools.convert_deck",),
            example='report = Tools.convert_deck(deck, "t-mm-s", "kg-mm-ms")\n'
                    "print(report.ok, report.complete)",
        ),
    )),
    Topic("Geometry", (
        Entry(
            "Move, rotate, scale, mirror nodes -- all of them, or a part's",
            ("Deck.translate", "Deck.rotate", "Deck.scale", "Deck.mirror",
             "Deck.transform", "Deck.set_node_coordinate"),
            example="nodes = deck.get_part_nodes(2)\n"
                    "deck.translate([0.0, 0.0, 5.0], node_ids=nodes)",
            note="`rotate` takes **radians** (`Tools.orient` degrees). Shared nodes "
                 "stretch the neighbours; say so.",
        ),
        Entry(
            "Orient: translate, rotate or scale a selection, global or in a local "
            "coordinate system",
            ("Tools.selection_nodes", "Tools.orient", "Tools.transition_zone",
             "Tools.offset_along_normals"),
            example="chosen = Tools.selection_nodes(deck, parts=[2])\n"
                    "m = Tools.rotation((0, 0, 30), centre=(0, 0, 100))   # degrees\n"
                    "print(Tools.orient(deck, m, chosen.node_ids).summary())",
            note="Also `Tools.translation`, `scaling`, `rotation_about`; "
                 "`frame=Tools.coordinate_system(deck, cid)` is a local system "
                 "(centre stays global). A negative scale is refused; "
                 "`report.partial` lists the elements it stretched. "
                 "`radius=5.0` (+ `same_part=True` or part ids) also fades the move "
                 "out over the nodes within that distance. "
                 "offset_along_normals: surface nodes along their outward normals.",
        ),
        Entry(
            "Re-pose a model along its PRIMER tree (joint angles; no tree: Tools.rigidbody)",
            ("Tools.TreePositioner",),
        ),
        Entry(
            "Muscle-tendon-bone structure (units, attachments, fibres) from a TOML anatomy "
            "file; move the bones by a pose (patella follows the tendon length), then bend "
            "tendons, ligaments, muscles along a centreline",
            ("Tools.AnatomySpec", "Tools.discover", "Tools.attach_tree", "Tools.pose_bones",
             "Tools.map_soft_tissue"),
        ),
        Entry(
            "Deform a model to a target deck (a deformed variant, same node ids), "
            "kriging chosen parts to follow their interface",
            ("Tools.morph_to_target",),
            example='report = Tools.morph_to_target(deck, DynaParser.read("target.k"), '
                    "[[2]], use_tied=True)\n"
                    "print(report.text())\n"
                    'if not report.ok:\n    raise SystemExit("morph did not succeed")',
            note="Every other node takes the target's coordinates. A flat part "
                 "list is one kriging group. `obstacles=[[12, 13]], "
                 "clearance=0.3` pushes the result out of named parts; `ok` is "
                 "False when that did not converge or `enforce_contacts` left "
                 "nodes penetrating -- do not keep the result.",
        ),
        Entry(
            "Clean up a surface: put back nodes pushed out of it, even out skewed "
            "or warped elements; find the settings first",
            ("Tools.calibrate_smoothing", "Tools.smooth_surface"),
            example="fit = Tools.calibrate_smoothing(deck, [5], angle=45.0)\n"
                    "print(fit.text())\n"
                    "report = Tools.smooth_surface(deck, [5], **fit.plan)\n"
                    "print(report.text())",
            note="Give `angle` on an angular surface, or its edges are taken for "
                 "spikes. `calibrate_smoothing` changes nothing; "
                 "`reference=` (a deck with the same node ids) makes the closest "
                 "plan win.",
        ),
        Entry(
            "Morph by control points; push a morphed region clear of obstacles; "
            "smooth",
            ("Tools.KrigingInterpolator", "Tools.ClearanceProjector",
             "Tools.MeshSmoother"),
        ),
        Entry(
            "Merge coincident nodes",
            ("Tools.NodeEquivalencer",),
        ),
    )),
    Topic("Ids, extraction, merging", (
        Entry(
            "Renumber ids (all, or one kind) by an offset or a mapping",
            ("ids.remap_ids", "ids.offset", "ids.substitute", "Deck.invalidate_graph"),
            example='report = ids.remap_ids(deck.keywords, ids.offset(1000), kinds={"part"})\n'
                    "deck.invalidate_graph()\n"
                    "print(report.complete, report.rewritten)",
            note="Kinds are lower case: `node`, `part`, `section`, `material`, "
                 "`set_node`, ... Call `deck.invalidate_graph()` afterwards -- "
                 "the ids changed under the deck's indices. Check "
                 "`report.complete`.",
        ),
        Entry(
            "Delete parts, with what belonged to them alone",
            ("Deck.remove_parts",),
            example="report = deck.remove_parts([2])\nprint(report.summary())",
            note="Elements, part cards, list-set members, and the section, "
                 "material and nodes nothing else uses. A contact or constraint "
                 "naming a part directly stays and is listed in `remaining` -- "
                 "tell the user.",
        ),
        Entry(
            "Extract parts into a self-contained sub-deck",
            ("Deck.reduce",),
            example="sub = deck.reduce(parts=[2])\n"
                    'sub.write("out/part2.k")',
            note="The sub-deck carries the sections, materials, nodes, sets and "
                 "curves its parts need; everything else is left out.",
        ),
        Entry(
            "Add another deck, moving its ids clear of this one's",
            ("Deck.merge", "Deck.add_deck", "Deck.add_from_file"),
            note="`merge` renumbers and refuses on a clash; `add_deck` appends "
                 "as is and leaves clashes to the caller.",
        ),
    )),
    Topic("Building", (
        Entry(
            "Set the end time or the time step (change the card, or add it)",
            ("Deck.set_control_termination", "Deck.set_control_timestep"),
            example="deck.set_control_termination(0.15)\n"
                    "deck.set_control_timestep(tssfac=0.9, dt2ms=-1.0e-6)",
            note="Several cards (THUMS has two) or a &parameter field raise "
                 "ValueError: ask the user.",
        ),
        Entry(
            "Build a small model: nodes, a part, section, material, elements, sets",
            ("Deck.add_node", "Deck.add_nodes", "Deck.add_part",
             "Deck.add_shell_section", "Deck.add_solid_section",
             "Deck.add_material_elastic", "Deck.add_element_shell",
             "Deck.add_element_solid", "Deck.add_set_node", "Deck.add_set_part",
             "Deck.add_define_curve", "Deck.add_control_termination"),
            example="new = DynaParser.Deck()\n"
                    "new.add_nodes({1: [0, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 4: [0, 1, 0]})\n"
                    "sec = new.add_shell_section(1)\n"
                    "sec.t1 = sec.t2 = sec.t3 = sec.t4 = 1.0\n"
                    "mat = new.add_material_elastic(1)\n"
                    "mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3\n"
                    'new.add_part(1, "plate", secid=1, mid=1)\n'
                    "new.add_element_shell(1, 1, [1, 2, 3, 4])\n"
                    'new.write("out/plate.k")',
        ),
        Entry(
            "Mesh a body from its dimensions: hexahedra, with pentahedra where the "
            "outline needs them",
            ("Tools.blockmesh.fill_outline", "Tools.blockmesh.extrude",
             "Tools.blockmesh.revolve", "Tools.blockmesh.bridge",
             "Tools.blockmesh.add_mesh", "Tools.blockmesh.add_shells"),
            example="bm = Tools.blockmesh\n"
                    "face = bm.fill_outline(bm.rectangle(60, 40), size=5,\n"
                    "                       holes=[bm.circle(15, (30, 20), size=5)])\n"
                    "plate = bm.extrude(face, 10, layers=2)\n"
                    "print(bm.add_mesh(deck, plate, material=1, title=\"plate\").text())",
            note="Faces also from `bm.grid`, `bm.patch` (four curves), `bm.ring`; outlines "
                 "from `bm.circle`, `bm.i_section` or points. `bm.join(a, b)` connects "
                 "blocks where their nodes meet, `bm.bridge` fills the gap between two "
                 "surfaces (`solid.patch(where)`). Shell walls: `bm.extrude_line`. "
                 "`onto=` shares the nodes of parts in the deck; loose seams are refused.",
        ),
        Entry(
            "Fill a closed shell surface with tetrahedra",
            ("Tools.tetmesh.compute_fill",),
            example="fill = Tools.tetmesh.compute_fill(deck, [4])       # changes nothing\n"
                    "print(fill.text())\n"
                    'print(fill.apply(deck, material=1, title="core").text())',
            note="The parts must close one body; the error names the shells where they do "
                 "not. Minutes for a hull of 10 000 triangles.",
        ),
    )),
    Topic("Checking a result -- always, before writing", (
        Entry(
            "What changed, and did it break anything: the verdict on a change",
            ("Tools.ChangeCheck", "Tools.ChangeCheck.run"),
            example='before = DynaParser.read_string(deck.write_string())\n'
                    "deck.shell_section(deck.part(2).secid).t1 *= 1.2\n"
                    'report = Tools.ChangeCheck(before, deck, units="t-mm-s").run()\n'
                    "print(report.text())",
            note="It groups the differences per keyword and per part, runs the "
                 "audits the kind of change calls for on before and after, and "
                 "counts only findings the change introduced. The per-part list "
                 "must show the change asked for **and nothing else** -- an "
                 "extra part is a wrong script (a shared section, a title match "
                 "too wide), not noise. Pass `ok` **and** `complete` before "
                 "writing. `detail=3` spells out entities with part and "
                 "file:line; `audits=()` compares only; `scope=\"mesh\"` (or "
                 "materials, parts, contacts) restricts it.",
        ),
        Entry(
            "The raw list of differences",
            ("DynaParser.compare",),
            note="`compare(old, new, eps=1e-6, rtol=1e-9, atol=0.0)`: `eps` is "
                 "absolute, for node coordinates only; other reals are equal "
                 "within `atol + rtol*max(|a|,|b|)`; text and ints are exact. "
                 "`report.status` is `\"different\"`, `\"indeterminate\"` (a blank "
                 "against an explicit 0, default unknown: `report.indeterminate`) "
                 "or `\"equal\"`; a blank against a known default is "
                 "`report.formal`. `bool(report)` is true only for equal. "
                 "`zero_is_default=True`: a 0 is the known default.",
        ),
        Entry(
            "Is it still a model: every reference resolves, no duplicate ids",
            ("Deck.validate",),
            example="v = deck.validate()\n"
                    "print(v.ok, v.complete, v.dangling[:5], v.duplicates[:5])",
        ),
        Entry(
            "Mesh quality after moving nodes",
            ("Tools.MeshQuality",),
            example="print(Tools.MeshQuality(deck, parts=[2]).run().summary())",
        ),
        Entry(
            "Initial penetrations after moving nodes or changing thickness, "
            "or between two part groups",
            ("Tools.PenetrationChecker", "Tools.PenetrationChecker.run_parts"),
        ),
        Entry(
            "Mass, centre of gravity, inertia -- after thickness or material "
            "changes",
            ("Tools.MassProperties",),
            example="print(Tools.MassProperties(deck).run().summary())",
        ),
        Entry("Distance or angle between nodes (2, 3 or 4)", ("Tools.measure_nodes",)),
        Entry(
            "Contacts, ties and rigid bodies that connect nothing; implausible "
            "material values",
            ("Tools.ConnectionAudit", "Tools.MaterialAudit"),
        ),
        Entry(
            "Read the *SENSOR network (controls, switches, sensors) as text; "
            "find missing ids, cycles and bad logic",
            ("Tools.read_sensor_network", "Tools.SensorNetwork.text", "Tools.SensorCheck"),
            example="print(Tools.read_sensor_network(deck).text())",
        ),
    )),
)


# ******************************************************************************
# Resolving names

def resolve(name: str):
    """The object ``name`` stands for.

    ``name`` is dotted and starts with a key of :data:`ROOTS` (``Deck.reduce``,
    ``Tools.MeshQuality.run``, ``ids.offset``) or is fully qualified
    (``HBMToolbox.Tools.summary.summarize``). A property resolves to the
    property object.

    Raises
    ------
    LookupError
        When the name does not resolve; the message suggests close names.
    """
    head, _, rest = name.partition(".")
    if head not in ROOTS:
        raise LookupError(_not_found(name, f"{head!r} is not one of {sorted(ROOTS)}"))
    module_name, _, attr = ROOTS[head].partition(":")
    obj = importlib.import_module(module_name)
    path = module_name
    parts = ([attr] if attr else []) + (rest.split(".") if rest else [])
    for part in parts:
        owner = obj
        if inspect.isclass(owner) and part in _class_dict(owner):
            obj = _class_dict(owner)[part]
        elif hasattr(owner, part):
            obj = getattr(owner, part)
        elif inspect.ismodule(owner):
            try:
                obj = importlib.import_module(f"{path}.{part}")
            except ImportError:
                raise LookupError(_not_found(name, f"no {part!r} in {path}", owner)) from None
        else:
            raise LookupError(_not_found(name, f"no {part!r} on {path}", owner))
        path = f"{path}.{part}"
    return obj


def _class_dict(cls) -> dict:
    """The class attributes of ``cls`` and its bases, unbound (properties kept)."""
    out: dict = {}
    for klass in reversed(cls.__mro__):
        out.update(vars(klass))
    return out


def _not_found(name: str, why: str, owner=None) -> str:
    msg = f"{name}: {why}"
    if owner is not None:
        last = name.rsplit(".", 1)[-1]
        public = [n for n in dir(owner) if not n.startswith("_")]
        close = difflib.get_close_matches(last, public, n=5, cutoff=0.5)
        if close:
            msg += f"; did you mean {', '.join(close)}?"
    return msg


# ******************************************************************************
# Rendering

def signature(obj, name: str | None = None) -> str:
    """``name(params)`` for a function, method or class; the bare name otherwise.

    Annotations are left out (they cost tokens and the summary line says what
    the parameters are); ``self`` is dropped.
    """
    target = obj.fget if isinstance(obj, property) else obj
    label = name or getattr(target, "__qualname__", repr(target))
    if isinstance(obj, property) or not callable(target):
        return label
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return f"{label}(...)"
    params = []
    star_done = False
    for p in sig.parameters.values():
        if p.name == "self":
            continue
        if p.kind is p.KEYWORD_ONLY and not star_done:
            params.append("*")
            star_done = True
        if p.kind is p.VAR_POSITIONAL:
            star_done = True
            params.append(f"*{p.name}")
        elif p.kind is p.VAR_KEYWORD:
            params.append(f"**{p.name}")
        elif p.default is p.empty:
            params.append(p.name)
        else:
            params.append(f"{p.name}={p.default!r}")
    return f"{label}({', '.join(params)})"


def summary_line(obj) -> str:
    """The first sentence of ``obj``'s docstring, reST roles flattened."""
    target = obj.fget if isinstance(obj, property) else obj
    doc = inspect.getdoc(target) or ""
    first = doc.split("\n\n", 1)[0].replace("\n", " ").strip()
    first = re.sub(r":\w+:`~?([^`]+)`", lambda m: "`" + m.group(1).rsplit(".", 1)[-1] + "`", first)
    first = first.replace("``", "`")
    match = re.match(r"(.+?[.!?])(\s|$)", first)
    return match.group(1) if match else first


def _display_name(name: str) -> str:
    """How a name is written in the reference: ``Deck.x`` becomes ``deck.x``."""
    return "deck" + name[4:] if name.startswith("Deck.") else name


def api_reference(topics: tuple[Topic, ...] = TOPICS) -> str:
    """The reference as markdown: :data:`PREAMBLE`, then every topic's entries.

    Each entry is its task, one line per name (signature and summary line,
    generated from the code), its example and its note.
    """
    blocks = [PREAMBLE.rstrip()]
    for topic in topics:
        blocks.append(f"## {topic.title}")
        for entry in topic.entries:
            lines = [f"**{entry.task}.**", ""]
            for name in entry.names:
                obj = resolve(name)
                line = signature(obj, _display_name(name))
                summary = summary_line(obj)
                lines.append(f"- `{line}`" + (f" -- {summary}" if summary else ""))
            if entry.example:
                lines += ["", f"```python\n{entry.example}\n```"]
            if entry.note:
                lines += ["", entry.note]
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def api_help(name: str) -> str:
    """Signature and full docstring of ``name``; a class also lists its methods.

    Accepts every form :func:`resolve` does. An unknown name raises
    :class:`LookupError` whose message suggests close names -- meant to be
    handed back to the caller as is.
    """
    obj = resolve(name)
    parts = [signature(obj, _display_name(name))]
    target = obj.fget if isinstance(obj, property) else obj
    doc = inspect.getdoc(target)
    if doc:
        parts.append(doc)
    if inspect.isclass(obj):
        members = []
        for attr, value in sorted(_class_dict(obj).items()):
            if attr.startswith("_") or not (callable(value) or isinstance(value, property)):
                continue
            if inspect.isclass(value):
                continue
            line = signature(value, attr)
            summary = summary_line(value)
            members.append(f"  {line}" + (f" -- {summary}" if summary else ""))
        if members:
            parts.append("Members:\n" + "\n".join(members))
    return "\n\n".join(parts)


# ******************************************************************************
# What the reference mentions -- the staleness test's input

_MENTION = re.compile(r"`((?:" + "|".join(ROOTS) + r")\.[A-Za-z_][\w.]*)")


def referenced_names(topics: tuple[Topic, ...] = TOPICS) -> list[str]:
    """Every dotted name the reference mentions, in order, without repeats.

    The entries' name lists, and names in backticks in the preamble, the task
    texts and the notes (``deck.x`` as ``Deck.x``). Examples are not scanned:
    the test suite runs them, which checks more than their names.
    """
    seen: dict[str, None] = {}
    texts = [PREAMBLE]
    for topic in topics:
        for entry in topic.entries:
            for name in entry.names:
                seen.setdefault(name, None)
            texts += [entry.task, entry.note]
    for text in texts:
        for match in _MENTION.finditer(text):
            name = match.group(1).rstrip(".")
            if name.startswith("deck."):
                name = "Deck." + name[5:]
            seen.setdefault(name, None)
    return list(seen)


def main(argv: list[str] | None = None) -> int:
    """``python -m HBMToolbox.Tools.reference [NAME]``: the reference, or one name."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        sys.stdout.write(api_reference())
        return 0
    try:
        sys.stdout.write(api_help(argv[0]) + "\n")
    except LookupError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
