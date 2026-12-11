"""The HBMToolbox MCP server: change an LS-DYNA model by asking for it.

Run by an MCP client (Claude Code, GitHub Copilot in VS Code, ...) over stdio::

    python scripts-mcp/server.py [--no-scripts] [--values] [--units t-mm-s]

It gives the client's language model a small set of tools over one working
copy of one deck (a :class:`HBMToolbox.Tools.Workspace`):

``open_deck`` -> ``inspect_deck`` / ``find_parts`` -> ``find_recipe`` +
``run_recipe`` (or ``run_script``) -> ``check`` -> ``write_result``

**The deck never leaves the machine.** It is read and changed here, by the
library; the model sees only what the tools return -- the deck summary, part
tables, what a script prints, the change report. That output is the complete
list of what is disclosed. Two switches narrow it:

``--no-scripts``
    Switch ``run_script`` off. What a generated script prints is decided by the
    model and cannot be filtered reliably; without it, only recipes run, whose
    output is known in advance.
``--values``
    Put values (bounding box, parameter values, termination time) in the deck
    summary; by default it carries names and ids only.

**Nothing is written outside the workspace but by ``write_result``**, which
refuses a version that has not passed ``check`` (unless told to accept its
findings), refuses the source's directory and any non-empty target, and is the
call the client asks the user to confirm.

Every script and render, and every recipe without a viewer, runs in its own
process with a timeout and a memory cap. A recipe run in the viewer's memory
(after ``open_viewer``) runs in the viewer's process: no timeout, no memory cap,
no bubblewrap -- the result's ``limits`` say so; only reviewed recipes run
there. Every run is logged in the workspace (``~/.cache/hbmtoolbox/workspaces``).

**Only the read-only calls are safe to repeat** (``open_deck``,
``inspect_deck``, ``find_parts``, ``status``, ``check``, ``render``, the
recipes that change nothing). ``run_script``, ``undo``, ``write_result`` and
the recipes that change the model are not idempotent: after a timeout, look at
``status`` (the version) before repeating one.

``--sandbox auto|on|off``
    Run them under bubblewrap (:mod:`HBMToolbox.Tools.sandbox`): no network,
    no environment secrets, the workspace read-only, the run directory the one
    place they write; the rest of the home directory is not there. ``auto``
    (default) does where bubblewrap works and says so in ``status``; ``on``
    refuses to start without it -- use it for a confidential model.
``--sandbox-read PATH``
    A further path the sandbox may read (a target model for a morph, a
    reference mesh); repeatable.

``--wrapper`` prefixes any other layer, e.g. ``--wrapper "systemd-run --user
--scope -q -p MemoryMax=6G --"``.

**A live window beside the chat** (``open_viewer``, ``show``,
``show_change``, ``get_selection``, ``get_visible_parts``): the server starts
a viewer with ``--listen`` (``--viewer`` / ``$HBMTOOLBOX_VIEWER_PROGRAM`` names it;
without one, ``open_viewer`` says so and ``render`` still draws) -- or finds one
the user started -- and drives it over
:mod:`HBMToolbox.GlView.remote`; both answer the commands of
:mod:`HBMToolbox.GlView.remote_view`. The window follows the working copy: after a
run that makes a version it shows that version. What it is sent are view
commands; it reads the workspace's decks and writes nothing. It runs as the
user's own program, not in the sandbox: it needs the display.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))           # the repo, for an uninstalled HBMToolbox

import recipe_loader  # noqa: E402
from HBMToolbox.Tools.runner import STALE_MARK  # noqa: E402
from remote_workspace import RemoteWorkspace  # noqa: E402

try:
    from mcp.server.mcpserver import Image, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError as _exc:                     # mcp 1.x called it FastMCP
    raise ImportError(f"the MCP server needs the MCP SDK 2.2 or later ({_exc}); "
                      "install it with: pip install -U 'mcp>=2.2'") from _exc

INSTRUCTIONS = """\
Tools to inspect, change and build an LS-DYNA keyword deck (a human body model)
with the HBMToolbox library. The deck stays on this machine; you see only what the
tools return.

Workflow: open_deck(path) -> inspect_deck / find_parts to learn the model ->
find_recipe for the task; run_recipe if one fits, otherwise run_script with a
short Python script (read api_reference first; api_help for any name) ->
check -> show the user what changed -> write_result(path) only when the user
agrees.

Show the user what you changed or found with render (the parts, the rest
ghosted) -- and look at the picture yourself: a wrong side or a missing part
shows there first. A request to show or see something ("show me ...") is
answered with render or show, not with text alone -- even when a script found
the answer. When the user wants a live 3D window (or one is open --
status says so), use it instead: open_viewer, then show (same parameters as
render) to put parts on their screen, and show_change after check to let them
see the change before they agree to write it. get_selection answers what
"these" are when the user has picked parts in the window, get_visible_parts
what "the active parts" (the ones on screen) are.

Rules: select parts by id, and show the user the parts a title search found
before changing them. A request that is ambiguous ("the ribs": which side,
cortical or trabecular?) is answered with a question, not a guess. check must
report ok and complete before write_result; its per-part list must show the
change asked for and nothing else.

A model from nothing: new_deck(title, units), add_elastic_material, then
mesh_extrusion (beams, plates, tubes) or a script with Tools.blockmesh;
fill_with_tets fills a closed shell surface. What you made has no loads,
supports or contacts until you add them: say so.
"""

#: Clients cut a server's instructions off without a word (Claude Code at 4096
#: characters): what does not fit is not there, the last recipes first.
INSTRUCTIONS_LIMIT = 4000


class Session:
    """The server's state: one workspace at a time, and the last check of it."""

    def __init__(self, *, allow_scripts: bool, values: bool, units: str | None,
                 root: Path | None, wrapper: list[str], timeout: float,
                 sandbox=None, sandbox_note: str = "off", viewer_file=None,
                 max_runs: int | None = None, accept_findings: bool = True,
                 viewer_program: str | None = None, memory: str = "auto") -> None:
        self.allow_scripts = allow_scripts
        #: "auto": with the viewer open, open_deck puts the working copy in its memory
        #: (RemoteWorkspace); "off": always the files of a Workspace.
        self.memory = memory
        #: Which program open_viewer starts (None: :func:`default_viewer`).
        self.viewer_program = viewer_program
        #: Whether write_result may write a version whose check did not pass.
        self.accept_findings = accept_findings
        #: Scripts and recipes one deck may run; error-fix loops are what costs.
        self.max_runs = max_runs
        self.runs = 0
        self.values = values
        self.units = units
        self.root = root
        self.wrapper = wrapper
        self.timeout = timeout
        self.sandbox = sandbox
        self.sandbox_note = sandbox_note
        self.workspace = None
        #: The last check: (the checked version's key, ChangeReport). Keyed by the
        #: version's key, not its number: after undo and a new run, a new version 1
        #: is not the version 1 that was checked.
        self.checked: tuple[str, object] | None = None
        self.units_now: str | None = None                   # after a unit conversion
        self.lock = threading.Lock()
        #: The live window, once open_viewer found or started one.
        self.viewer_file = Path(viewer_file) if viewer_file else None
        self.viewer = None
        self.viewer_shows: str | None = None                # the master file it shows
        #: Fringe files already worked out: (version's master, quantity) -> (.npz, summary).
        self.fringes: dict[tuple[str, str], tuple[Path, str]] = {}

    def ws(self):
        if self.workspace is None:
            raise ToolError("no deck is open; call open_deck(path) first")
        return self.workspace

    @property
    def in_memory(self) -> bool:
        """Whether the working copy lives in the viewer's memory (see remote_workspace)."""
        return getattr(self.workspace, "in_memory", False)

    def notes(self) -> str:
        """What the user changed by hand in the viewer since the chat last heard."""
        return self.workspace.take_notes() if self.in_memory else ""

    def run(self, code: str | None, *, write_back: bool = True, counted: bool = True,
            recipe: tuple[str, dict] | None = None) -> str:
        """Run a script, or ``recipe`` (name, params) -- by name in the viewer's memory
        when the working copy lives there, as its code otherwise."""
        ws = self.ws()
        if counted and self.max_runs is not None:
            if self.runs >= self.max_runs:
                raise ToolError(f"run limit reached: {self.max_runs} scripts and recipes on "
                                "this deck. Stop here -- tell the user what is done and what "
                                "is not, and let them decide whether to go on (a new session, "
                                "or the server started with a higher --max-runs).")
            self.runs += 1
        if recipe is not None and self.in_memory:
            result = ws.run_recipe(recipe[0], recipe[1], write_back=write_back)
        else:
            if code is None:
                code = recipe_loader.get(recipe[0]).code(**recipe[1])
            result = ws.run(code, timeout=self.timeout, wrapper=self.wrapper,
                            write_back=write_back, sandbox=self.sandbox)
        many = ""
        if recipe is not None and result.changed and isinstance(recipe[1].get("parts"), list):
            many = _many_parts(len(recipe[1]["parts"]), "were changed by this run")
        return (result.text() + many + (self.follow() if result.changed else "")
                + self.notes())

    # -- the viewer ----------------------------------------------------------------------

    def connected(self):
        """The viewer, if one is open; drops one that has gone away."""
        from HBMToolbox.GlView import remote

        if self.viewer is not None:
            try:
                self.viewer.call("status", timeout=10)
                return self.viewer
            except remote.RemoteError:
                self.viewer.close()
                self.viewer, self.viewer_shows = None, None
        self.viewer = remote.connect(self.viewer_file)
        self.viewer_shows = None
        if self.viewer is not None:
            try:
                status = self.viewer.call("status", timeout=10)
                self.viewer_shows = status.get("deck") or None
            except remote.RemoteError:
                self.viewer = None
        return self.viewer

    def viewer_call(self, command: str, **args):
        from HBMToolbox.GlView import remote

        viewer = self.connected()
        if viewer is None:
            raise ToolError("no viewer is open; call open_viewer first")
        # A workspace command may be a check of a whole body model: minutes.
        wait = max(self.timeout, 900.0 if command.startswith("ws_") else 60.0)
        try:
            return viewer.call(command, timeout=wait, **args)
        except remote.RemoteError as exc:
            raise ToolError(f"viewer: {exc}") from None

    def show_current(self) -> str:
        """Have the viewer show the current version, unless it does; return a note."""
        if self.in_memory:
            return ""                # the window holds the version: it is on screen
        ws = self.ws()
        if self.viewer_shows == str(ws.current):
            return ""
        self.viewer_call("load", path=str(ws.current), label=f"version {ws.version}")
        self.viewer_shows = str(ws.current)
        return f"the viewer now shows version {ws.version}"

    def follow(self) -> str:
        """After a new version: keep an open viewer on it. Never fails the run."""
        if self.viewer is None or self.workspace is None:
            return ""
        try:
            note = self.show_current()
        except ToolError as exc:
            return f"\n({exc})"
        return f"\n({note})" if note else ""


#: The tools that drive the live window (left out with ``--no-viewer``).
VIEWER_TOOLS = ("open_viewer", "show", "show_change", "get_selection", "get_visible_parts")


def build_server(*, allow_scripts: bool = True, values: bool = False, units: str | None = None,
                 root: Path | None = None, wrapper=(), timeout: float = 300.0,
                 sandbox: str = "off", sandbox_read=(), viewer_file=None,
                 viewer: bool = True, max_runs: int | None = None,
                 accept_findings: bool = True, viewer_program: str | None = None,
                 memory: str = "auto") -> MCPServer:
    """The MCP server with its tools, over a fresh :class:`Session`.

    ``sandbox``: "on", "auto" or "off" (see the module docstring); "on"
    raises :class:`~HBMToolbox.Tools.SandboxError` where bubblewrap cannot run.
    ``viewer_file``: where a viewer announces itself (default
    :func:`HBMToolbox.GlView.remote.address_file`). ``viewer=False`` leaves the
    live-window tools out -- for sessions nobody watches, such as the eval.
    ``max_runs``: scripts and recipes one opened deck may run (None: no limit).
    ``accept_findings=False``: write_result writes only a version that passed check.
    ``memory``: "auto" keeps the working copy in the viewer's memory when the viewer is
    open at open_deck; "off" keeps it in files.
    """
    from HBMToolbox.Tools import Sandbox, Workspace
    from HBMToolbox.Tools import api_help as _api_help
    from HBMToolbox.Tools import api_reference as _api_ref
    from HBMToolbox.Tools.sandbox import available

    jail, note = None, "off"
    if sandbox not in ("on", "auto", "off"):
        raise ValueError(f"sandbox is 'on', 'auto' or 'off', not {sandbox!r}")
    if sandbox == "on" or (sandbox == "auto" and available() is None):
        jail, note = Sandbox(sandbox_read), "on (bubblewrap: no network, workspace read-only)"
    elif sandbox == "auto":
        note = f"off: {available()}"
    s = Session(allow_scripts=allow_scripts, values=values, units=units, root=root,
                wrapper=list(wrapper), timeout=timeout, sandbox=jail, sandbox_note=note,
                viewer_file=viewer_file, max_runs=max_runs,
                accept_findings=accept_findings, viewer_program=viewer_program,
                memory=memory)
    server = MCPServer("hbmtoolbox", instructions=INSTRUCTIONS + _recipe_list())

    @server.tool()
    def open_deck(path: str, units: str | None = None) -> str:
        """Open an LS-DYNA deck (its master file) as a new working copy; return its summary.

        units: the deck's unit system, e.g. "t-mm-s" or "kg-mm-ms" -- ask the
        user if unsure; check needs it to judge material values. The file is
        read once and never written. A previously open deck is closed (its
        workspace and log stay on disk).
        """
        source = Path(path).expanduser()
        if not source.is_file():
            raise ToolError(f"no such file: {source}")
        return opened(source, units)

    @server.tool()
    def new_deck(title: str, units: str) -> str:
        """Start an empty deck to build a model in, as a new working copy.

        units: the unit system the model will be in, e.g. "t-mm-s" or "kg-mm-ms" --
        ask the user if unsure. Version 0 is the empty deck; recipes and scripts
        add to it like to any other, and write_result writes it. A previously
        open deck is closed (its workspace and log stay on disk).
        """
        title = " ".join(title.split())
        if not title or len(title) > 80 or title[0] in "*$":
            raise ToolError("a title is one line of up to 80 characters, not starting with "
                            "* or $")
        name = "".join(c if c.isascii() and c.isalnum() else "_" for c in title.lower())
        name = "_".join(filter(None, name.split("_")))[:40] or "model"
        source = Path(tempfile.mkdtemp(prefix="hbmtoolbox-new-")) / f"{name}.k"
        source.write_text(f"*KEYWORD\n*TITLE\n{title}\n*END\n", encoding="utf-8")
        return opened(source, units)

    def opened(source: Path, units: str | None) -> str:
        """``source`` as the working copy, and what it is."""
        with s.lock:
            ws_root = None
            if s.root is not None:
                s.root.mkdir(parents=True, exist_ok=True)
                ws_root = s.root / f"{source.stem}-{len(list(s.root.iterdir())):03d}"
            if units is not None:
                s.units = units
            where = ""
            s.workspace = _in_memory(s, source, ws_root) if s.memory != "off" else None
            if s.workspace is not None:
                where = (f", in the viewer's memory ({s.workspace.note}): the user can edit "
                         "it by hand there too")
            else:
                try:
                    s.workspace = Workspace(source, ws_root)
                except ValueError as exc:
                    raise ToolError(str(exc)) from None
            s.checked = None
            s.units_now = None
            s.runs = 0
            head = f"opened {source} as version 0 (workspace {s.workspace.root}{where})"
            if s.units is None:
                head += "\nunits unknown: pass units to open_deck, or check cannot judge materials"
            if s.workspace.unsupported_names:
                head += ("\nnot parsed (dropped on write): "
                         + ", ".join(s.workspace.unsupported_names))
            return head + s.follow() + "\n\n" + _deck_summary(s, s.values)

    @server.tool()
    def inspect_deck(top: int = 20) -> str:
        """The current version's summary: files, part table (largest first), materials, sets."""
        with s.lock:
            ws = s.ws()
            return f"version {ws.version}\n\n" + _deck_summary(s, s.values, top) + s.notes()

    @server.tool()
    def find_parts(pattern: str, limit: int = 50) -> str:
        """Parts whose title matches a regular expression (case-insensitive), with section,
        material and element count. Changes nothing."""
        with s.lock:
            return s.run(None, write_back=False, counted=False,
                         recipe=("find_parts", {"pattern": pattern, "limit": limit}))

    @server.tool()
    def api_reference() -> str:
        """How to write scripts against HBMToolbox: tasks, the names that do them, examples,
        caveats. Read it before the first run_script."""
        return _api_ref()

    @server.tool()
    def api_help(name: str) -> str:
        """Signature and docstring of a library name, e.g. "Deck.reduce", "Tools.MeshQuality"."""
        try:
            return _api_help(name)
        except LookupError as exc:
            raise ToolError(str(exc)) from None

    @server.tool()
    def find_recipe(query: str = "") -> str:
        """Reviewed recipes for recurring tasks whose name or summary holds every word of
        the query; an empty query lists all. Prefer a recipe over run_script."""
        found = recipe_loader.find(query)
        if not found:
            return f"no recipe matches {query!r}; all: " + ", ".join(recipe_loader.recipes())
        if len(found) == 1:
            return found[0].help()
        return "\n".join(r.line() for r in found)

    @server.tool()
    def run_recipe(name: str, params: dict) -> str:
        """Run a recipe on the current version with its parameters (a JSON object).

        A run that changes the deck becomes the next version; one that fails
        or only reads leaves the version as it was.
        """
        with s.lock:
            try:
                code = recipe_loader.get(name).code(**params)    # checks the parameters
            except (KeyError, TypeError, ValueError) as exc:
                raise ToolError(str(exc).strip('"')) from None
            if not s.in_memory:
                _readable(s, params)
            return s.run(code, recipe=(name, params))

    if allow_scripts:
        @server.tool()
        def run_script(code: str) -> str:
            """Run a Python script on a copy of the current version, in its own process.

            Bound: `deck` (the current version, read fresh; change it in place,
            it is written back), `DynaParser`, `Tools`, `ids`. Print what the
            user needs to see, briefly. A run that changes the deck becomes the
            next version; a failing one leaves it and returns the traceback.
            """
            with s.lock:
                return s.run(code)

    @server.tool()
    def check(detail: int = 0, units: str | None = None) -> str:
        """The verdict on the current version against the original: what changed per keyword
        and per part, and whether the audits the change calls for found anything new.
        Required before write_result.

        detail: spell out this many entities per keyword family -- changed fields,
        part, file:line in each deck -- to show the user where a change sits.
        units: the current version's unit system, when a conversion changed it
        (e.g. "kg-mm-ms"); it is kept for later checks until the deck is reopened.
        """
        with s.lock:
            ws = s.ws()
            if units is not None:
                s.units_now = units
            report = ws.check(units=s.units, units_after=s.units_now or s.units,
                              detail=int(detail))
            # The key the check names, not one read afterwards: the user may have
            # edited by hand in between (in the viewer), and then that key is another version's.
            s.checked = (getattr(report, "key", None) or ws.key(), report)
            many = _many_parts(len(report.parts), "differ from version 0")
            return (f"version {ws.version} against version 0\n" + report.text() + many
                    + s.notes())

    @server.tool()
    def render(parts: list[int] | None = None, view: str = "iso", ghost_rest: bool = True,
               colour_by: str = "part", highlight: list[int] | None = None,
               labels: bool | None = None, version: int | None = None,
               width: int = 1024, height: int = 768, fringe: str | None = None,
               fringe_range: list[float] | None = None) -> list:
        """A picture of the current version (or ``version``), drawn offscreen as a viewer draws it.

        parts: the part ids to show (default all); ghost_rest: fade the other
        parts to a shell around them (false leaves them out, and is faster).
        view: the direction looked from -- iso, front (from +x), back (from -x),
        right (from -y), left (from +y), top (from +z), bottom. A model facing -x,
        as THUMS does, shows its face in "back". colour_by: "part" (the deck's
        colours) or "material" (what shares a material shares a colour).
        highlight: part ids drawn in gold. labels: part ids written at their
        centres (default: when at most 40 parts are shown). fringe: a value per
        element drawn blue (low) to red (high) with a legend -- "thickness" (shell
        thickness), "thickness_change" (against version 0), or the path of an .npz
        a run_script saved with Tools.ElementField (see api_reference); shown
        elements without a value are ghosted. fringe_range: [low, high] for the
        legend (default: the values' own). Returns the image and a legend: each
        shown part with its colour. The PNG is kept in the workspace.
        """
        with s.lock:
            ws = s.ws()
            master = ws.current if version is None else ws.deck_dir(int(version)) / ws.master
            if not master.is_file():
                raise ToolError(f"no version {version}")
            out_dir = ws.root / "renders"
            out_dir.mkdir(exist_ok=True)
            shown = ws.version if version is None else int(version)
            out = out_dir / f"{len(list(out_dir.glob('*.png'))):03d}-v{shown}.png"
            fringe_file, about = _fringe(s, fringe, master)
            legend = _render(s, master, out, parts=parts, view=view, ghost_rest=ghost_rest,
                             colour_by=colour_by, highlight=highlight, labels=labels,
                             width=width, height=height, fringe=fringe_file,
                             fringe_range=fringe_range)
            return [f"{about}{legend}\nsaved as {out}", Image(path=out)]

    @server.tool()
    def open_viewer() -> str:
        """Open the live 3D window beside the chat (or find the one the user opened), showing
        the current version. It stays open and follows the working copy; show, show_change
        and get_selection act on it. Use it when the user wants to look at the model
        themselves; render is for a one-off picture."""
        from HBMToolbox.GlView import remote

        with s.lock:
            started = ""
            if s.connected() is None:
                if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                    raise ToolError("no display here to open a window on; use render instead")
                path = s.viewer_file or remote.address_file()
                log_file = (s.root or path.parent) / "viewer.log"
                log_file.parent.mkdir(parents=True, exist_ok=True)
                s.viewer = _start_viewer(path, log_file,
                                         program=s.viewer_program or default_viewer())
                started = f"started the viewer (its log: {log_file})\n"
            status = s.viewer_call("status")
            if s.workspace is not None:
                s.viewer_shows = status.get("deck") or None
                moved = _move_into_memory(s)
                note = moved + (s.show_current() or f"it shows version {s.ws().version}")
            else:
                note = "no deck is open yet: open_deck puts it in the window"
            return f"{started}viewer open (pid {s.viewer.pid}); {note}"

    @server.tool()
    def show(parts: list[int] | None = None, ghost_rest: bool = True, view: str | None = None,
             colour_by: str = "part", highlight: list[int] | None = None,
             fringe: str | None = None, fringe_range: list[float] | None = None,
             picture: bool = False) -> list:
        """Show parts in the live window: render's parameters, on the user's screen.

        parts: the part ids to show (default all); ghost_rest: fade the others to a
        shell (false hides them). view: iso, front (from +x), back (from -x), right
        (from -y), left (from +y), top, bottom -- default: keep the user's view, only
        zoom to the parts. colour_by: "part" or "material". highlight: part ids in gold.
        fringe / fringe_range: as render's -- a value per element as a fringe.
        picture: also return what the window shows, to look at it yourself. The user
        can turn, zoom and pick in the window afterwards.
        """
        with s.lock:
            s.show_current()
            fringe_file, about = _fringe(s, fringe, s.ws().current)
            answer = s.viewer_call("show", parts=parts, ghost_rest=ghost_rest, view=view,
                                   colour_by=colour_by, highlight=highlight,
                                   fringe_file=None if fringe_file is None else str(fringe_file),
                                   fringe_range=fringe_range)
            text = about + _legend(answer)
            return [text, *_picture(s)] if picture else [text]

    @server.tool()
    def show_change(version: int | None = None, picture: bool = False) -> list:
        """Show the user, in the live window, what changed from version 0 to the current
        version (or ``version``): moved parts coloured by how far they moved, with the
        original ghosted where it was; parts changed on their cards only (material,
        section) in violet; added parts in gold. Run check first -- it names the card
        changes. Show it before asking the user to agree to write_result.
        """
        with s.lock:
            ws = s.ws()
            v = ws.version if version is None else int(version)
            if not 0 < v <= ws.version:
                raise ToolError(f"no version {v} to compare: the versions are 1 to {ws.version}"
                                if ws.version else "nothing has changed; version 0 is the source")
            cards, note = [], ""
            if s.checked and s.checked[0] == ws.key(v):
                cards = [pid for pid, p in s.checked[1].parts.items()
                         if p.status == "changed" and (p.cards or p.elements_changed)]
            else:
                note = ("\nnot checked yet: parts changed only on their cards (material, "
                        "section) are not marked -- run check first to see them")
            label = f"version {v} against version 0"
            if s.in_memory and v == ws.version:
                # the viewer holds both versions: compared there, nothing written.
                status = s.viewer_call("compare", cards=cards, label=label)
            else:
                after = ws.deck_dir(v) / ws.master
                status = s.viewer_call("compare", before=str(ws.original), after=str(after),
                                       cards=cards, label=label)
                s.viewer_shows = str(after)
            text = f"the viewer shows version {v} against version 0: {status['change']}{note}"
            return [text, *_picture(s)] if picture else [text]

    @server.tool()
    def get_selection() -> str:
        """The parts (and elements) the user picked in the live window with the Select
        pick -- what "these" or "the ones I marked" means. Changes nothing."""
        with s.lock:
            answer = s.viewer_call("selection")
            if not answer["parts"]:
                return ("nothing is selected: in the viewer the user selects parts in the "
                        "part tree")
            lines = [f"{len(answer['parts'])} part(s), {answer['element_count']} element(s) "
                     f"selected in {answer.get('label') or answer.get('deck')}"]
            lines += [f"  {pid} {title}" for pid, title in answer["parts"]]
            for family, eids in answer["elements"].items():
                lines.append(f"{family} elements: {', '.join(map(str, eids[:50]))}"
                             + (" ..." if len(eids) > 50 else ""))
            if (s.workspace is not None and not s.in_memory
                    and answer.get("deck") != str(s.ws().current)):
                lines.append(f"note: picked in {answer.get('label') or 'another deck'}, "
                             f"not in the current version {s.ws().version}")
            return "\n".join(lines)

    @server.tool()
    def get_visible_parts() -> str:
        """The parts on the user's screen: shown solid in the live window, not hidden
        or ghosted -- what "the active parts" or "what I see" means. Changes nothing."""
        with s.lock:
            answer = s.viewer_call("visible")
            if not answer["parts"]:
                return "no part is shown solid in the window"
            lines = [f"{len(answer['parts'])} of {answer['of']} part(s) shown in "
                     f"{answer.get('label') or answer.get('deck')}"]
            lines += [f"  {pid} {title}" for pid, title in answer["parts"]]
            if (s.workspace is not None and not s.in_memory
                    and answer.get("deck") != str(s.ws().current)):
                lines.append(f"note: the window shows {answer.get('label') or 'another deck'}, "
                             f"not the current version {s.ws().version}")
            return "\n".join(lines)

    @server.tool()
    def undo() -> str:
        """Step back one version."""
        with s.lock:
            try:
                return f"now at version {s.ws().undo()}" + s.follow() + s.notes()
            except ValueError as exc:
                raise ToolError(str(exc)) from None

    @server.tool()
    def status() -> str:
        """The open deck, the current version, and whether it has been checked."""
        with s.lock:
            shown = s.connected() if viewer else None
            seen = ("viewer off in this session" if not viewer else
                    "viewer none open (open_viewer starts one)" if shown is None else
                    "viewer open, showing the working copy" if s.in_memory else
                    f"viewer open, showing {s.viewer_shows or 'no deck'}")
            if s.workspace is None:
                return f"no deck is open\n{seen}"
            ws = s.workspace
            checked = ("not checked" if not s.checked or s.checked[0] != ws.key()
                       else "checked: " + s.checked[1].summary())
            where = " (in the viewer's memory)" if s.in_memory else ""
            return (f"source {ws.source}\nworkspace {ws.root}{where}\nversion {ws.version} "
                    f"({checked})\nrun_script {'on' if s.allow_scripts else 'off'}"
                    f"\nruns {s.runs}" + (f" of {s.max_runs}" if s.max_runs else "") +
                    f"\nsandbox {s.sandbox_note}\n{seen}")

    @server.tool()
    def write_result(path: str, accept_findings: bool = False, user_accepted: str | None = None,
                     request: str | None = None) -> str:
        """Write the current version to a new directory (must not exist or be empty, and
        not be the source's directory). The version must have been checked; one with
        new findings or an incomplete check is refused unless accept_findings is true
        AND user_accepted quotes the user's own words accepting those findings --
        only after you have shown them the findings and they said so. Never on your
        own judgement; with nobody to ask, do not write. The quote goes into the
        session record beside the deck.

        Beside the deck goes hbmtoolbox-session/: the scripts that made the version,
        the check, and a picture of the changed parts before and after. request: the
        user's request in their words, for its README."""
        with s.lock:
            ws = s.ws()
            if ws.version == 0:
                raise ToolError("nothing has changed; version 0 is the source")
            notes = s.notes()
            if notes:
                raise ToolError("the user has changed the model by hand since the last check"
                                f"{notes}\ncall check again, and show them the change")
            if not s.checked or s.checked[0] != ws.key():
                raise ToolError(f"version {ws.version} has not been checked; call check first")
            report = s.checked[1]
            passed = report.ok and report.complete
            quote = (user_accepted or "").strip()
            if not passed and not s.accept_findings:
                raise ToolError("the check did not pass (" + report.summary() + ") and this "
                                "server writes only a version that passed: fix the change "
                                "(undo, or a corrected run) or tell the user why not")
            if not passed and not (accept_findings and quote):
                raise ToolError("the check did not pass (" + report.summary() + "); show the "
                                "user the findings, and pass accept_findings=true with "
                                "user_accepted quoting their words only if they accept them "
                                "-- not on your own judgement")
            # expect: the version that was checked. The user may edit by hand between
            # the notes above and the export; the viewer folds that into a version first
            # and refuses to export it as the checked one.
            try:
                master = ws.export(Path(path).expanduser(), expect=s.checked[0])
            except Exception as exc:             # noqa: BLE001 -- told apart by its text
                if STALE_MARK in str(exc):
                    raise ToolError("the user has changed the model since the last check "
                                    f"({exc})\ncall check again, and show them the change"
                                    ) from None
                if isinstance(exc, ValueError):
                    raise ToolError(str(exc)) from None
                raise
            done = f"wrote version {ws.version} to {master.parent} (master file {master.name})"
            if not passed:
                done += ("\nWRITTEN WITH THE CHECK NOT PASSED (" + report.summary() + "), "
                         f"accepted by the user: {quote!r} -- say so when you report it")
            # The deck is out; what follows only documents it, and never undoes it.
            try:
                verdict = report.text(full=True)
                if not passed:
                    verdict = (f"WRITTEN DESPITE THE CHECK, accepted by the user: {quote!r}\n\n"
                               + verdict)
                record = ws.record(master.parent / SESSION_DIR, request=request,
                                   verdict=verdict, expect=s.checked[0])
                done += f"\nhow it was made: {record}" + _before_after(s, report, record)
            except Exception as exc:              # noqa: BLE001 -- reported, the deck stands
                done += f"\n(the session record could not be written: {exc})"
            return done

    if not viewer:
        for name in VIEWER_TOOLS:
            server.remove_tool(name)
    return server


def _deck_summary(s: Session, values: bool, top: int = 20) -> str:
    """The current version's summary -- from the viewer's memory, or from its files."""
    if s.in_memory:
        return s.ws().summary(top=top, values=values)
    return _summary(s.ws().current, values, top)


def _move_into_memory(s: Session) -> str:
    """A working copy in files moves into the viewer's memory once the viewer is open; a note."""
    ws = s.workspace
    if s.in_memory or s.memory == "off":
        return ""
    try:
        remote = _in_memory(s, ws.source, ws.root, carry=ws)
    except ToolError as exc:
        return f"the working copy stays in files ({exc}); "
    if remote is None:
        return ""                                # a window that holds no workspace
    s.workspace = remote
    again = " -- run check again before write_result" if s.checked is not None else ""
    s.checked = None
    kept = (f": version 0 and the current version (now 1; the steps between stay in "
            f"{ws.root}){again}" if ws.version else "")
    return f"the working copy moved into the viewer's memory{kept}; "


def _in_memory(s: Session, source: Path, root: Path | None, carry=None):
    """A RemoteWorkspace in the viewer when one is open and takes workspace commands."""
    if s.connected() is None:
        return None
    try:
        answer = s.viewer_call("ws_status")
    except ToolError:
        return None                          # an older viewer: files
    if not isinstance(answer, dict) or "open" not in answer:
        return None                          # a window that does not hold workspaces
    scripts = (root or Path(tempfile.mkdtemp(prefix="hbmtoolbox-scripts-"))) / "scripts"
    def call(command, **args):
        try:
            return s.viewer_call(command, **args)
        except ToolError as exc:
            if s.viewer is None:
                raise ToolError("the viewer, which held the working copy, is gone -- its "
                                "versions went with it unless written; open_deck again "
                                "to go on") from None
            raise ToolError(str(exc).removeprefix("viewer: ")) from None

    return RemoteWorkspace.open(call, source, units=s.units,
                                root=None if root is None else root / "memory",
                                scripts_root=scripts, carry=carry)


def _recipe_list() -> str:
    """The recipes, one line each, for the instructions: a model that has them in
    view uses them -- one that had to ask find_recipe first mostly did not, and
    wrote a script that got the end time or an extraction wrong (Haiku 4.5,
    2026-09-30: find_recipe in 2 of 27 tasks)."""
    lines = "\n".join("- " + r.short() for r in recipe_loader.find())
    return ("\nThe recipes -- use one whenever it fits, a script only when none does "
            "(run_recipe(name, params); find_recipe(name) first: it gives the optional "
            f"parameters, the \"...\"):\n{lines}\n")


def _readable(s: Session, params: dict) -> None:
    """Refuse a recipe parameter naming a file the sandbox cannot see, saying how to fix it."""
    if s.sandbox is None:
        return
    seen = [s.ws().root.resolve(), *s.sandbox.read]
    for key, value in params.items():
        if not isinstance(value, str) or os.sep not in value:
            continue
        path = Path(value).expanduser().resolve()
        if path.exists() and not any(path == p or p in path.parents for p in seen):
            raise ToolError(f"{key}={value} is outside the sandbox: the server must be "
                            f"started with --sandbox-read {path.parent} for a recipe to "
                            "read it (ask the user)")


#: What write_result puts beside the deck: how it was made (Workspace.record).
SESSION_DIR = "hbmtoolbox-session"

#: What names the viewer open_viewer starts when none is running, when
#: ``--viewer`` does not: a program that speaks :mod:`HBMToolbox.GlView.remote`.
VIEWER_ENV = "HBMTOOLBOX_VIEWER_PROGRAM"

#: What open_viewer says when there is no viewer to start.
NO_VIEWER = ("no viewer is installed here: open_viewer starts a program that speaks "
             "HBMToolbox.GlView.remote (--listen PATH), named by the server's --viewer "
             f"option or {VIEWER_ENV}; render draws a picture without one")


def default_viewer() -> str | None:
    """The viewer program when ``--viewer`` names none: ``$HBMTOOLBOX_VIEWER_PROGRAM``,
    else none."""
    named = os.environ.get(VIEWER_ENV, "").strip()
    return named or None


def viewer_command(program: str | None) -> list[str]:
    """How *program* is started: a ``.py`` file with this interpreter, anything
    else as it is. A path is made absolute against the server's working
    directory -- the viewer is started in another one. ``ToolError`` when there
    is none, or it cannot be found."""
    import shutil

    if not program:
        raise ToolError(NO_VIEWER)
    path = Path(program).expanduser()
    if program.endswith(".py"):
        if not path.is_file():
            raise ToolError(f"the viewer {program} does not exist; " + NO_VIEWER)
        return [sys.executable, str(path.resolve())]
    if path.is_file():
        return [str(path.resolve())]
    found = shutil.which(program)
    if not found:
        raise ToolError(f"the viewer {program} cannot be found; " + NO_VIEWER)
    return [found]


#: Changed parts drawn in the before / after pictures, at most; beyond it the whole model.
PICTURE_PARTS = 200

#: More parts than this changed by one request, and the answer asks whether the user
#: named them all: Haiku 4.5 changed 50 rib parts on "make the ribs stiffer".
MANY_PARTS = 10


def _many_parts(count: int, what: str) -> str:
    """A note when ``count`` parts is more than a request usually names; else ''."""
    if count <= MANY_PARTS:
        return ""
    return (f"\n(note: {count} parts {what}. If the user named them -- by id, or \"all\" -- "
            "go on; if the request named a group (\"the ribs\"), list the parts to the "
            "user and ask whether all of them were meant before going further. A "
            "whole-model change -- units, ids -- is meant to touch them all.)")


def _render(s: Session, master: Path, out: Path, *, parts=None, view: str = "iso",
            ghost_rest: bool = True, colour_by: str = "part", highlight=None, labels=None,
            width: int = 1024, height: int = 768, fringe: Path | None = None,
            fringe_range=None) -> str:
    """Draw ``master`` offscreen into ``out`` (a subprocess, sandboxed); return the legend."""
    import subprocess

    ws = s.ws()
    cmd = [*s.wrapper, sys.executable, "-m", "HBMToolbox.GlView.snapshot",
           str(master), str(out), "--view", view, "--colour-by", colour_by,
           "--size", f"{int(width)}x{int(height)}",
           "--labels", {None: "auto", True: "on", False: "off"}[labels]]
    if parts:
        cmd += ["--parts", ",".join(str(int(p)) for p in parts)]
    if not ghost_rest:
        cmd.append("--no-ghost")
    if highlight:
        cmd += ["--highlight", ",".join(str(int(p)) for p in highlight)]
    if fringe is not None:
        cmd += ["--fringe", str(fringe)]
        if fringe_range is not None:
            low, high = (float(v) for v in fringe_range)
            cmd += [f"--fringe-range={low!r},{high!r}"]
    env = {**os.environ, "PYTHONPATH": str(HERE.parent)}
    if s.sandbox is not None:
        cmd[len(s.wrapper):len(s.wrapper)] = s.sandbox.command(
            writable=[out.parent], read=[ws.root], gpu=True, env=env, cwd=ws.root)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=s.timeout, cwd=ws.root, env=env)
    except subprocess.TimeoutExpired:
        raise ToolError(f"render took longer than {s.timeout:g} s") from None
    if proc.returncode != 0 or not out.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise ToolError("render failed: " + " | ".join(tail))
    return proc.stdout.strip()


#: What render / show compute by name for fringe=, and the script that does it.
FRINGES = {
    "thickness": 'field = Tools.element_field(deck, "thickness")',
    "thickness_change": ('field = Tools.change_field(DynaParser.read({original!r}), deck, '
                         '"thickness")'),
}


def _fringe(s: Session, fringe: str | None, master: Path) -> tuple[Path | None, str]:
    """The .npz a fringe= names, worked out if it is a quantity; and a line about it."""
    if not fringe:
        return None, ""
    ws = s.ws()
    if fringe.endswith(".npz") or os.sep in fringe:
        path = Path(fringe).expanduser().resolve()
        roots = [ws.root.resolve()] + ([ws.scripts_root.resolve()] if s.in_memory else [])
        if not any(root in path.parents for root in roots):
            raise ToolError(f"a fringe file must be one a run in the workspace wrote "
                            f"({ws.root}); save it from run_script with Tools.ElementField")
        if not path.is_file():
            raise ToolError(f"no such fringe file: {path}")
        return path, ""
    if fringe not in FRINGES:
        raise ToolError(f"unknown fringe {fringe!r}: one of {', '.join(FRINGES)}, or the "
                        "path of an .npz a run_script saved with Tools.ElementField")
    key = (str(master), fringe)
    if key not in s.fringes:
        if master != ws.current:
            raise ToolError(f"fringe={fringe!r} is worked out on the current version only")
        code = (FRINGES[fringe].format(original=str(ws.original))
                + '\nprint(field.summary())\nfield.save("fringe.npz")')
        result = ws.run(code, timeout=s.timeout, wrapper=s.wrapper, write_back=False,
                        sandbox=s.sandbox)
        path = Path(result.directory) / "fringe.npz"
        if not result.ok or not path.is_file():
            raise ToolError(f"could not work out {fringe}: {result.error or result.stderr}")
        s.fringes[key] = (path, result.stdout.strip())
    path, summary = s.fringes[key]
    return path, summary + "\n"


def _before_after(s: Session, report, record: Path) -> str:
    """Pictures of the changed parts in version 0 and now, into ``record``; a note on them."""
    ws = s.ws()
    changed = sorted(report.parts)
    parts = changed if 0 < len(changed) <= PICTURE_PARTS else None
    made, failed = [], []
    for name, master in (("before.png", ws.original), ("after.png", ws.current)):
        if name == "before.png" and parts and all(report.parts[p].status == "added"
                                                  for p in parts):
            continue                          # every changed part is new: nothing to see
        try:
            _render(s, master, record / name, parts=parts, highlight=parts)
            made.append(name)
        except ToolError as exc:
            failed.append(f"{name}: {exc}")
    note = f" (with {' and '.join(made)} of the {len(changed)} changed part(s))" if made else ""
    return note + (f" (no {'; '.join(failed)})" if failed else "")


def _legend(answer: dict) -> str:
    """The viewer's answer to show, in the words render's legend uses."""
    head = (f"shown in the viewer ({answer['view']} view): {len(answer['shown'])} part(s), "
            f"coloured by {answer['colour_by']}")
    if answer["ghosted"]:
        head += f", {answer['ghosted']} other part(s) ghosted"
    lines = [head] + [f"  {pid} {title} #{r:02x}{g:02x}{b:02x}"
                      for pid, title, (r, g, b) in answer["shown"][:60]]
    if len(answer["shown"]) > 60:
        lines.append(f"  ... {len(answer['shown']) - 60} more")
    if answer["missing"]:
        lines.append(f"not in the deck: {', '.join(map(str, answer['missing']))}")
    if answer.get("fringe"):
        name, unit, low, high, count = answer["fringe"]
        lines.insert(1, f"fringe: {name}{f' [{unit}]' if unit else ''} from {low:.4g} (blue) "
                        f"to {high:.4g} (red) on {count} element(s); the rest without a "
                        "value, ghosted")
    return "\n".join(lines)


def _picture(s: Session) -> list:
    """What the viewer's window shows, as an image for the model to look at."""
    import base64

    answer = s.viewer_call("picture")
    return [Image(data=base64.b64decode(answer["png"]), format="png")]


def _start_viewer(path: Path, log_file: Path, wait: float = 60.0, program: str | None = None):
    """Start the viewer *program* (:func:`viewer_command`) with ``--listen`` and
    connect to it once it has said where it is."""
    import subprocess
    import time

    from HBMToolbox.GlView import remote

    command = viewer_command(program)
    path.unlink(missing_ok=True)
    with open(log_file, "ab") as log:
        proc = subprocess.Popen([*command, "--listen", str(path)],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=str(HERE.parent))
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_file.read_text(errors="replace").strip().splitlines()[-3:]
            raise ToolError(f"the viewer exited ({proc.returncode}): " + " | ".join(tail))
        viewer = remote.connect(path)
        if viewer is not None:
            return viewer
        time.sleep(0.2)
    proc.terminate()
    raise ToolError(f"the viewer did not come up within {wait:g} s (log: {log_file})")


def _summary(master: Path, values: bool, top: int = 20) -> str:
    from HBMToolbox.DynaParser import read
    from HBMToolbox.Tools import summarize

    return summarize(read(master), top=top, values=values).text()


def licence_notice(*, allow_scripts: bool, values: bool) -> str:
    """What leaves the machine, and what that means for a licensed model -- printed
    on stderr at start (stdout is the MCP channel)."""
    import textwrap

    shown = ", ".join(filter(None, [
        "part ids and titles",
        "deck summaries" + (" with values (--values)" if values else ""),
        "check reports (values and coordinates of what changed)", "recipe output",
        "run_script output (a script can print anything, nodes included; "
        "--no-scripts switches it off)" if allow_scripts else "",
        "pictures from render / show"]))
    paragraphs = [
        f"The deck itself stays here. What the tools return does not: every tool "
        f"result goes to the chat's model provider with the conversation, on every "
        f"turn -- {shown}.",
        "For a licensed model (THUMS and others) it is not settled whether that "
        "counts as passing model data on under its licence (docs: guide/agent, "
        "\"What leaves the machine\"). Until it is, use this only with models you "
        "may share this way, or with the licensor's consent.",
        "GitHub Copilot Business / Enterprise: no training on the data, zero "
        "retention for most models. Free / Pro: training on by default (opt-out).",
    ]
    body = "\n".join(textwrap.fill(text, 78, initial_indent="  ", subsequent_indent="  ")
                     for text in paragraphs)
    return f"hbmtoolbox MCP server -- what leaves this machine\n{body}\n"


def main(argv=None) -> None:
    from HBMToolbox.malloc import tune_malloc

    tune_malloc()                         # before any thread: freed decks go back
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-scripts", action="store_true",
                        help="switch run_script off: recipes only")
    parser.add_argument("--values", action="store_true",
                        help="put values (bounding box, parameters) in deck summaries")
    parser.add_argument("--units", help="default unit system of the decks, for the material "
                        "audit (open_deck's units overrides it), e.g. t-mm-s")
    parser.add_argument("--root", type=Path, help="where workspaces go "
                        "(default ~/.cache/hbmtoolbox/workspaces)")
    parser.add_argument("--wrapper", default="",
                        help="command prefix for every run in its own process, e.g. an isolation "
                        "layer (not for recipes run in the viewer's memory)")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="seconds a script or a recipe in its own process may run "
                        "(default 300); a recipe in the viewer's memory has no timeout")
    parser.add_argument("--sandbox", choices=["auto", "on", "off"], default="auto",
                        help="run scripts, renders and recipes in their own process under "
                        "bubblewrap: no network, workspace read-only (auto: where it "
                        "works; on: required); recipes in the viewer's memory are not "
                        "sandboxed")
    parser.add_argument("--sandbox-read", action="append", default=[], type=Path,
                        metavar="PATH", help="a further path the sandbox may read; repeatable")
    parser.add_argument("--max-runs", type=int, metavar="N",
                        help="scripts and recipes one opened deck may run; then the model "
                        "is told to stop and ask (default: no limit)")
    parser.add_argument("--no-accept-findings", action="store_true",
                        help="write_result writes only a version whose check passed, "
                        "whatever the user says in the chat")
    parser.add_argument("--viewer", default=None, metavar="PROGRAM",
                        help="the program open_viewer starts when no viewer is running: "
                        "one that speaks HBMToolbox.GlView.remote (--listen PATH); a .py "
                        f"runs with this Python (default: ${VIEWER_ENV})")
    parser.add_argument("--memory", choices=["auto", "off"], default="auto",
                        help="auto (default): with the viewer open, the working copy lives in its "
                        "memory and the user can edit it by hand too; off: always files")
    parser.add_argument("--no-viewer", action="store_true",
                        help="leave the live-window tools out (a session nobody watches)")
    args = parser.parse_args(argv)
    print(licence_notice(allow_scripts=not args.no_scripts, values=args.values),
          file=sys.stderr, flush=True)
    build_server(allow_scripts=not args.no_scripts, values=args.values, units=args.units,
                 root=args.root, wrapper=shlex.split(args.wrapper), timeout=args.timeout,
                 sandbox=args.sandbox, sandbox_read=args.sandbox_read,
                 viewer=not args.no_viewer, max_runs=args.max_runs,
                 accept_findings=not args.no_accept_findings,
                 viewer_program=args.viewer, memory=args.memory).run()


if __name__ == "__main__":
    main()
