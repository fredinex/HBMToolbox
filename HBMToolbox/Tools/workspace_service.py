"""HBMToolbox.Tools.workspace_service -- a MemoryWorkspace answered over a wire.

A viewer holds the model the user is working on; the MCP server, a process of
its own, is what the chat's tools reach. :class:`WorkspaceService` is the part
of a viewer that holds a :class:`~HBMToolbox.Tools.MemoryWorkspace` over the
deck on screen and answers the server's workspace commands with plain,
JSON-able dicts -- written without a toolkit, so it is tested without a window
and the viewer adds only the threads, the lock and the drawing.

**No code comes over the wire.** A recipe is asked for by name and parameters,
and resolved here by the ``recipes`` callable the host gives (name, params ->
the recipe's code); a generated script is run by the server, in its own
sandboxed process, on the version written out (:meth:`materialize`), and only
the deck it wrote comes back (:meth:`commit_file`). A key that leaked could
run reviewed recipes against the model, commit a deck file it names (read from
this machine's disk, refused when it is a link or includes files from outside its
directory) and export a version to a directory (never into the source's); it could
not make this process run a script.

**Which version an answer is about.** Every answer that concerns a version carries
``version`` and ``key`` (a check: the version it checked; a materialize: the one
it wrote out; a recipe, undo, commit or export: the resulting / exported one), so
the server never reads a key separately afterwards. The user may edit the model
by hand at any time, and the host folds such edits into a new version before
each command: a key read after the fact could name a version nobody checked.
``ws_export``, ``ws_record`` and ``ws_commit_file`` therefore take an optional
``expect``, the key the caller checked / materialized, and refuse (nothing
exported, recorded or committed) when the current version has another. The
comparison is made by :meth:`export` / :meth:`record` / :meth:`commit_file`
themselves; a host that folds hand edits in before a command checks
it a second time right after the fold, on its GUI thread, before the command is
handed to a worker.

The commands are :data:`WS_COMMANDS`; each is a method of that name without
the ``ws_`` prefix.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

#: What the server may ask of a workspace held in another process.
WS_COMMANDS = ("ws_open", "ws_status", "ws_summary", "ws_recipe", "ws_check", "ws_undo",
               "ws_materialize", "ws_commit_file", "ws_export", "ws_record")

#: The commands that take seconds on a body model: a host runs them off its GUI thread.
SLOW = ("ws_recipe", "ws_check", "ws_commit_file", "ws_export", "ws_record",
        "ws_materialize", "ws_summary")

#: The commands after which the deck on screen is another version.
CHANGES_VERSION = ("ws_recipe", "ws_undo", "ws_commit_file")


class WorkspaceService:
    """The workspace commands over one :class:`~HBMToolbox.Tools.MemoryWorkspace`."""

    def __init__(self, recipes) -> None:
        #: name, params -> the recipe's code (:meth:`recipe_loader.Recipe.code`).
        self.recipes = recipes
        self.workspace = None
        self.units: str | None = None

    def command(self, name: str, args: dict):
        if name not in WS_COMMANDS:
            raise ValueError(f"unknown workspace command {name!r}")
        return getattr(self, name.removeprefix("ws_"))(**args)

    def _ws(self):
        if self.workspace is None:
            raise ValueError("no workspace is open in this window; the server opens one "
                             "with open_deck")
        return self.workspace

    # -- the commands ------------------------------------------------------------------

    def open(self, deck, source: str | None = None, root: str | None = None,
             units: str | None = None) -> dict:
        """A new workspace whose version 0 is ``deck`` (called by the host, not the wire:
        the host decides which deck that is)."""
        from .memory_workspace import MemoryWorkspace

        self.workspace = MemoryWorkspace(deck, source=source, root=root)
        self.units = units
        return self.status()

    def status(self) -> dict:
        ws = self.workspace
        if ws is None:
            return {"open": False}
        return {"open": True, "version": ws.version, "key": ws.key(),
                "source": str(ws.source or ""), "root": str(ws.root), "master": ws.master,
                "unsupported": list(ws.unsupported_names),
                "steps": [step.kind for step in ws.steps()]}

    def summary(self, top: int = 20, values: bool = False) -> dict:
        from .summary import summarize

        ws = self._ws()
        return {"version": ws.version, "text": summarize(ws.deck(), top=top,
                                                         values=values).text()}

    def recipe(self, name: str, params: dict, write_back: bool = True) -> dict:
        code = self.recipes(name, params)
        result = self._ws().run(code, in_process=True, write_back=write_back,
                                recipe={"name": name, "params": params})
        # ``version`` is the result's own: None for a run that failed.
        return {**asdict(result), "key": self._ws().key()}

    def check(self, units: str | None = None, units_after: str | None = None,
              detail: int = 0) -> dict:
        ws = self._ws()
        report = ws.check(units=units, units_after=units_after or units, detail=int(detail))
        return report_dict(report, ws)

    def undo(self) -> dict:
        ws = self._ws()
        ws.undo()
        return self.status()

    def materialize(self, version: int | None = None) -> dict:
        ws = self._ws()
        return {"path": str(ws.materialize(version)), "version": ws.version if version is None
                else version, "key": ws.key(version)}

    def commit_file(self, path: str, code: str = "", stdout: str = "",
                    expect: str | None = None) -> dict:
        """The deck a script wrote at ``path`` becomes the next version.

        ``expect``: the key of the version the script ran on (``materialize``'s
        answer); when the model moved on meanwhile its result is not committed.
        """
        from ..DynaParser import read
        from .runner import check_expect, vet_deck

        ws = self._ws()
        check_expect(ws, expect, "committed")      # before the read of a whole deck
        master = Path(path)
        # The file is named by the client: the same refusal as for a run's deck
        # (no links, no includes from outside the deck's directory).
        refused = vet_deck(master)
        if refused:
            raise ValueError(refused)
        ws.commit(read(path), kind="script", code=code, stdout=stdout, master=Path(path),
                  expect=expect)
        return self.status()

    def export(self, target: str, version: int | None = None,
               expect: str | None = None) -> dict:
        ws = self._ws()
        master = ws.export(target, version, expect=expect)
        return {"master": str(master), "version": ws.version if version is None else version,
                "key": ws.key(version)}

    def record(self, directory: str, request: str | None = None,
               verdict: str | None = None, expect: str | None = None) -> dict:
        ws = self._ws()
        path = ws.record(directory, request=request, verdict=verdict, expect=expect)
        return {"path": str(path), "version": ws.version, "key": ws.key()}


def report_dict(report, ws) -> dict:
    """A :class:`~HBMToolbox.Tools.change.ChangeReport` as what a server needs of it."""
    return {"version": ws.version, "key": ws.key(),
            "summary": report.summary(), "text": report.text(),
            "full_text": report.text(full=True), "ok": report.ok,
            "complete": report.complete,
            "parts": {str(pid): {"status": p.status, "cards": list(p.cards),
                                 "nodes_moved": p.nodes_moved,
                                 "elements_changed": p.elements_changed}
                      for pid, p in report.parts.items()}}


class ReportView:
    """A :func:`report_dict` seen as the report it was made from (the server's side)."""

    def __init__(self, data: dict) -> None:
        from types import SimpleNamespace

        self.data = data
        #: The version this report is about and its key (what the check answer named).
        self.version: int | None = data.get("version")
        self.key: str | None = data.get("key")
        self.ok = bool(data["ok"])
        self.complete = bool(data["complete"])
        self.parts = {int(pid): SimpleNamespace(pid=int(pid), **p)
                      for pid, p in data["parts"].items()}

    def summary(self) -> str:
        return self.data["summary"]

    def text(self, full: bool = False) -> str:
        return self.data["full_text" if full else "text"]
