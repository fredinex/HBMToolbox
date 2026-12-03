"""The server's side of a workspace the viewer holds in memory.

With the viewer open when the chat opens a deck, the working copy lives in
the viewer (:mod:`HBMToolbox.Tools.workspace_service`): the model the user sees
and edits is the one the chat changes. :class:`RemoteWorkspace` is what the
server's tools then hold instead of a :class:`~HBMToolbox.Tools.Workspace` --
the same interface (``version``, ``key``, ``check``, ``undo``, ``export``,
``record``, ``current`` ...), each answered by a command to the viewer.

Two things it does itself:

* **A generated script runs here**, never in the viewer: in its own process, under
  the server's timeout, memory cap and sandbox (:func:`HBMToolbox.Tools.runner.execute`),
  on the current version written out once by the viewer; the deck it wrote goes
  back as a file (``ws_commit_file``). Recipes go by name and parameters.
* **A result is committed only on the version it was made from.** The script
  runs for a while; the user may edit by hand meanwhile (the viewer makes that a
  version). ``ws_materialize`` names the key of the version written out, and
  ``ws_commit_file`` is asked to take the script's deck only if that is still
  the current one (``expect``); otherwise nothing is committed, the run says
  so, and the script is to be run again on the current version.
* **Edits by hand are passed on.** An answer that says the user changed the
  model by hand since the last version (``by_hand``) is kept, and the next tool
  result tells the chat (:meth:`take_notes`).
"""

from __future__ import annotations

import shutil
from dataclasses import fields
from pathlib import Path

from HBMToolbox.Tools.runner import MEMORY, STALE_MARK, RunResult, _cut, execute, vet_run
from HBMToolbox.Tools.workspace_service import ReportView

_RUN_FIELDS = {f.name for f in fields(RunResult)}


class RemoteWorkspace:
    """A :class:`~HBMToolbox.Tools.Workspace` look-alike over the viewer's workspace."""

    in_memory = True

    def __init__(self, call, status: dict, scripts_root: Path) -> None:
        #: command, **args -> answer; raises the server's ToolError on failure.
        self._call = call
        self._status = status
        self.scripts_root = Path(scripts_root)
        self.scripts_root.mkdir(parents=True, exist_ok=True)
        self._runs = 0
        self._notes: list[str] = []
        #: The current version's number and key as the last answer that named them
        #: said (None until one did); ``version`` / ``key()`` still ask the viewer.
        self.known_version: int | None = status.get("version")
        self.known_key: str | None = status.get("key")
        self.note = status.get("note", "")

    @classmethod
    def open(cls, call, path, *, units=None, root=None, scripts_root: Path, carry=None):
        """the viewer's workspace over ``path``. ``carry``: a file
        :class:`~HBMToolbox.Tools.Workspace` of that deck to go on from -- its
        version 0 is the file on disk, and its current version becomes version 1
        (the steps between stay in its directory)."""
        status = call("ws_open", path=str(path), units=units,
                      root=None if root is None else str(root), exact=carry is not None)
        if carry is not None and carry.version > 0:
            status = call("ws_commit_file", path=str(carry.current), stdout="",
                          code=f"# versions 1-{carry.version} were made in files before "
                               f"the viewer was opened: their scripts and log are in "
                               f"{carry.root}\n")
        return cls(call, status, scripts_root)

    def _ask(self, command: str, **args):
        answer = self._call(command, **args)
        if isinstance(answer, dict) and answer.get("by_hand"):
            self._notes.append(answer["by_hand"])
        if isinstance(answer, dict):
            self._remember(command, args, answer)
        return answer

    def _remember(self, command: str, args: dict, answer: dict) -> None:
        """Keep the key / version of the current version from an answer that names it
        (not one about an older version: materialize or export of ``version=n``)."""
        if "key" not in answer or args.get("version") is not None:
            return
        self.known_key = answer["key"]
        if answer.get("version") is not None:
            self.known_version = int(answer["version"])

    def take_notes(self) -> str:
        """What the user changed by hand since the chat last heard, as a line to show."""
        notes, self._notes = self._notes, []
        return "".join(f"\n(by hand -- {n})" for n in notes)

    # -- state ------------------------------------------------------------------------

    def _state(self) -> dict:
        self._status = self._ask("ws_status")
        return self._status

    @property
    def version(self) -> int:
        return int(self._state()["version"])

    def key(self, version: int | None = None) -> str:
        if version is None:
            return self._state()["key"]
        return self._ask("ws_materialize", version=int(version))["key"]

    @property
    def root(self) -> Path:
        return Path(self._status["root"])

    @property
    def source(self) -> Path:
        return Path(self._status["source"])

    @property
    def master(self) -> str:
        return self._status["master"]

    @property
    def unsupported_names(self) -> list[str]:
        return list(self._status.get("unsupported", []))

    def materialize(self, version: int | None = None) -> Path:
        args = {} if version is None else {"version": int(version)}
        return Path(self._ask("ws_materialize", **args)["path"])

    def deck_dir(self, version: int | None = None) -> Path:
        return self.materialize(version).parent

    @property
    def current(self) -> Path:
        return self.materialize()

    @property
    def original(self) -> Path:
        return self.materialize(0)

    def summary(self, top: int = 20, values: bool = False) -> str:
        return self._ask("ws_summary", top=int(top), values=bool(values))["text"]

    # -- changing it ----------------------------------------------------------------

    def run_recipe(self, name: str, params: dict, *, write_back: bool = True) -> RunResult:
        answer = self._ask("ws_recipe", name=name, params=params, write_back=write_back)
        return RunResult(**{k: v for k, v in answer.items() if k in _RUN_FIELDS})

    def run(self, code: str, *, timeout: float, memory: int | None = MEMORY,
            write_back: bool = True, output_limit: int = 20_000, wrapper=(),
            sandbox=None) -> RunResult:
        """A generated script: in its own process here, on the version written out."""
        self._runs += 1
        run = self._runs
        made_from = self._ask("ws_materialize")
        base = Path(made_from["path"]).parent
        run_dir = self.scripts_root / f"{run:03d}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        shutil.copytree(base, run_dir / "deck")
        # It may read the viewer's workspace (the versions written out -- version 0,
        # for a fringe against it) and writes only its run directory.
        done = execute(run_dir, self.master, code, read=self.root, timeout=timeout,
                       memory=memory, write_back=write_back, wrapper=wrapper, sandbox=sandbox,
                       max_bytes=output_limit)
        written, refused = vet_run(run_dir, base)
        ok = done.ok and refused is None
        changed = ok and write_back and any(w.startswith("deck/") for w in written)
        version = None
        if changed:
            try:
                version = self._ask("ws_commit_file", path=str(run_dir / "deck" / self.master),
                                    code=code, stdout=done.stdout,
                                    expect=made_from["key"])["version"]
            except Exception as exc:             # noqa: BLE001 -- told apart by its text
                if STALE_MARK not in str(exc):
                    raise
                changed, ok, version = False, False, None
                refused = (f"the model changed while the script ran (it ran on version "
                           f"{made_from['version']}; {exc}). Its result was not committed -- "
                           f"its output stays in {run_dir}. Run the script again on the "
                           "current version")
        elif ok:
            version = self.version
        cut_out, cut_err = _cut(done.stdout, output_limit), _cut(done.stderr, output_limit)
        return RunResult(run=run, ok=ok, changed=changed, version=version,
                         error=refused or done.error, returncode=done.returncode, stdout=cut_out,
                         stderr=cut_err, truncated=(done.truncated or cut_out != done.stdout
                                                    or cut_err != done.stderr),
                         timed_out=done.timed_out, duration=round(done.duration, 3),
                         written=written, directory=str(run_dir),
                         limits={"timeout": timeout, "memory": done.memory,
                                 "wrapper": list(wrapper), "sandbox": sandbox is not None})

    def check(self, **options) -> ReportView:
        return ReportView(self._ask("ws_check", units=options.get("units"),
                                    units_after=options.get("units_after"),
                                    detail=int(options.get("detail", 0))))

    def undo(self) -> int:
        return int(self._ask("ws_undo")["version"])

    def export(self, target, version: int | None = None, *, expect: str | None = None) -> Path:
        args = {"target": str(target)}
        if version is not None:
            args["version"] = int(version)
        if expect is not None:
            args["expect"] = expect
        return Path(self._ask("ws_export", **args)["master"])

    def record(self, directory, version: int | None = None, *, request: str | None = None,
               verdict: str | None = None, expect: str | None = None) -> Path:
        return Path(self._ask("ws_record", directory=str(directory), request=request,
                              verdict=verdict, expect=expect)["path"])
