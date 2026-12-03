"""HBMToolbox.Tools.memory_workspace -- the working copy and its versions, in memory.

:class:`~HBMToolbox.Tools.runner.Workspace` keeps every version as files: a
run reads the current one, changes it, writes it back. That costs a write and
a read of the whole model per step -- 2.7 s on THUMS, 5 s on two, and on with
the model -- and a window beside it reads each version once more to show it.
:class:`MemoryWorkspace` keeps the versions as decks in memory instead, for a
program that holds the model anyway (a viewer, with the chat and the user's
hands changing the same deck).

**Versions** are snapshots: :func:`copy.deepcopy` of a deck (0.1 s for THUMS,
0.7 s for five). A copy is a whole deck again -- 0.9 GB for five THUMS -- so
each new version is made to share every array that did not change with the
one before (:func:`~HBMToolbox.DynaParser.share_unchanged`): a version costs
what changed in it. The shared arrays are read-only, which is the contract
anyway: a version is read, never changed (:meth:`~MemoryWorkspace.deck`); a
deck to change is a :meth:`~MemoryWorkspace.working_copy`. Version 0 is the
deck the workspace was made from.

**Three ways to a new version:**

* :meth:`~MemoryWorkspace.run` with ``in_process=True`` -- a reviewed recipe:
  run in this process on a copy of the current version, no write, no read.
  There is no timeout and no memory cap here (a Python thread cannot be
  stopped), which is why this is for reviewed code only.
* :meth:`~MemoryWorkspace.run` otherwise -- a generated script: exactly as
  :meth:`Workspace.run <HBMToolbox.Tools.runner.Workspace.run>` runs it (its
  own process, the timeout, the memory cap, the sandbox), on the current
  version written out once, and read back when it changed.
* :meth:`~MemoryWorkspace.commit` -- a deck changed some other way (the user's
  hands in an editor), taken as the next version with a note of what it was.

Everything else is :class:`Workspace`'s interface, so a caller need not know
which it has: ``version``, ``check``, ``undo``, ``export``, ``record``, and
``current`` / ``original`` / ``deck_dir`` -- those three as files, written
the first time a caller asks (:meth:`~MemoryWorkspace.materialize`) and kept.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .runner import (
    MEMORY,
    OUTPUT_LIMIT,
    TIMEOUT,
    RunResult,
    _cut,
    check_expect,
    default_root,
    execute,
    vet_run,
    write_text_new,
)

_DECK_DIR = "deck"
#: Characters of stdout / stderr the record of an in-process run keeps (each).
RECORD_LIMIT = 1_000_000
#: One in-process run at a time holds sys.stdout.
_STDOUT_LOCK = threading.Lock()


@dataclass
class Step:
    """How a version came about."""

    kind: str                  # "recipe", "script" or "hand"
    code: str = ""             # what ran; empty for an edit by hand
    stdout: str = ""
    note: str = ""             # for an edit by hand: what it was


class MemoryWorkspace:
    """A working copy of a deck in memory, versioned (see the module docstring).

    Parameters
    ----------
    deck : Deck
        The model as it is now; version 0 is a snapshot of it. The caller
        keeps its own object -- the workspace never changes it.
    source : path, optional
        Where the deck came from, for the record and for :meth:`export`'s
        refusal to write into the source's directory.
    root : path, optional
        Where versions written out, script runs and the log go (default: a
        new directory under :func:`~HBMToolbox.Tools.runner.default_root`).
    """

    def __init__(self, deck, *, source=None, root=None) -> None:
        self.source = Path(source).resolve() if source else None
        if root is None:
            base = default_root()
            base.mkdir(parents=True, exist_ok=True)
            stem = self.source.stem if self.source else "memory"
            root = tempfile.mkdtemp(prefix=f"{stem}-", dir=base)
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.master = self.source.name if self.source else "main.k"
        self.unsupported_names = list(getattr(deck, "unsupported_names", ()))
        self._decks = [copy.deepcopy(deck)]
        self._steps: list[Step | None] = [None]
        self._keys = [uuid.uuid4().hex[:12]]
        self._files: dict[str, Path] = {}          # key -> master file written out
        self._baseline: dict = {}                  # version 0's audits (ChangeCheck)
        self._runs = 0
        self._log(run=0, ok=True, version=0, source=str(self.source or ""),
                  in_memory=True)

    # -- state ----------------------------------------------------------------------

    @property
    def version(self) -> int:
        return len(self._decks) - 1

    def key(self, version: int | None = None) -> str:
        """A name for a version that no later version reuses (undo, then a new run)."""
        return self._keys[self.version if version is None else version]

    def deck(self, version: int | None = None):
        """A version's deck -- the workspace's own: read it, never change it."""
        return self._decks[self.version if version is None else version]

    def working_copy(self, version: int | None = None):
        """A deck of a version to change (a snapshot of it, cheap)."""
        return copy.deepcopy(self.deck(version))

    def steps(self, version: int | None = None) -> list[Step]:
        """How each version up to ``version`` (default: the current one) came about."""
        version = self.version if version is None else version
        return [s for s in self._steps[1:version + 1] if s is not None]

    # -- files, when a caller wants them -------------------------------------------------

    def materialize(self, version: int | None = None) -> Path:
        """The version's master file, written out the first time it is asked for."""
        version = self.version if version is None else version
        key = self.key(version)
        if key not in self._files:
            target = self.root / f"v{version:03d}-{key}" / _DECK_DIR
            master = _write(self._decks[version], target, self.master)
            self._files[key] = master
        return self._files[key]

    def deck_dir(self, version: int | None = None) -> Path:
        return self.materialize(version).parent

    @property
    def current(self) -> Path:
        return self.materialize()

    @property
    def original(self) -> Path:
        return self.materialize(0)

    # -- new versions --------------------------------------------------------------------

    def commit(self, deck, note: str = "", *, kind: str = "hand", code: str = "",
               stdout: str = "", master: Path | None = None,
               expect: str | None = None) -> int:
        """Take ``deck`` (changed some other way) as the next version; return its number.

        ``kind`` "hand" (the default) is an edit by hand, ``note`` saying what it
        was; "script" is a script run elsewhere (``code``, what it printed), whose
        deck is on disk already as ``master`` -- kept as this version's files.
        ``expect``: the key of the version the deck was made from; refused when
        the current version has another (see :func:`.runner.check_expect`).
        """
        check_expect(self, expect, "committed")
        self._runs += kind != "hand"
        self._push(copy.deepcopy(deck), Step(kind, code, stdout, note))
        if master is not None:
            self._files[self.key()] = Path(master)
        self._log(run=None, **{kind: note or code[:200]}, version=self.version)
        return self.version

    def run(self, code: str, *, in_process: bool = False, timeout: float = TIMEOUT,
            memory: int | None = MEMORY, write_back: bool = True,
            output_limit: int = OUTPUT_LIMIT, wrapper=(), sandbox=None,
            recipe: dict | None = None) -> RunResult:
        """Run ``code`` against a copy of the current version; see the module docstring.

        ``recipe`` (name and parameters, when ``code`` is a recipe's) goes into
        the run's record. Every run, whatever it came to, leaves its directory
        ``root / NNN`` with ``script.py``, ``stdout.txt``, ``stderr.txt`` and
        ``result.json``.
        """
        self._runs += 1
        if in_process:
            return self._run_here(code, write_back, output_limit, recipe)
        return self._run_apart(code, timeout=timeout, memory=memory, write_back=write_back,
                               output_limit=output_limit, wrapper=wrapper, sandbox=sandbox)

    def _run_here(self, code: str, write_back: bool, output_limit: int,
                  recipe: dict | None = None) -> RunResult:
        from .. import DynaParser, Tools
        from ..DynaParser import changed_files
        from ..DynaParser.model import ids

        run = self._runs
        before = self.deck()
        work = copy.deepcopy(before)
        out = io.StringIO()
        namespace = {"__name__": "__main__", "__file__": "recipe.py", "deck": work,
                     "DynaParser": DynaParser, "Tools": Tools, "ids": ids,
                     "DECK_PATH": None}
        start = time.monotonic()
        error, err_text = None, ""
        try:
            # sys.stdout for the length of the run: a recipe prints from its own
            # module (runpy), which a `print` put into this namespace would miss.
            with _STDOUT_LOCK, contextlib.redirect_stdout(out):
                exec(compile(code, "recipe.py", "exec"), namespace)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                error = err_text = f"SystemExit: {exc.code}"
        except BaseException as exc:  # noqa: BLE001 -- everything is the code's failure
            err_text = "".join(traceback.format_exception(type(exc), exc,
                                                          exc.__traceback__.tb_next))
            error = err_text.strip().splitlines()[-1]
        result_deck = namespace.get("deck")
        if error is None and write_back and not isinstance(result_deck, DynaParser.Deck):
            error = err_text = (f"RuntimeError: `deck` is a {type(result_deck).__name__} "
                                "after the code, not a Deck")
        ok = error is None
        changed = False
        if ok and write_back:
            # Exactly: compare() forgives a relative 1e-9 and a node moved by 1e-6,
            # a change this must keep; changed_files is exact, and a tenth of
            # compare's time on a body model.
            changed = (result_deck is not work
                       or not changed_files(before, result_deck).equal)
            if changed:
                self._push(result_deck, Step("recipe", code, out.getvalue()))
        return self._result(run, ok, changed, error, out.getvalue(), err_text,
                            time.monotonic() - start, output_limit,
                            {"in_process": True, "timeout": None, "memory": None,
                             "wrapper": [], "sandbox": False},
                            code=code, recipe=recipe)

    def _run_apart(self, code: str, *, timeout, memory, write_back, output_limit,
                   wrapper, sandbox) -> RunResult:
        from ..DynaParser import read

        run = self._runs
        run_dir = self.root / f"{run:03d}"
        base = self.deck_dir()
        shutil.copytree(base, run_dir / _DECK_DIR)
        done = execute(run_dir, self.master, code, read=self.root, timeout=timeout,
                       memory=memory, write_back=write_back, wrapper=wrapper, sandbox=sandbox,
                       max_bytes=output_limit)
        written, refused = vet_run(run_dir, base)
        ok = done.ok and refused is None
        changed = ok and write_back and any(w.startswith(f"{_DECK_DIR}/") for w in written)
        if changed:
            master = run_dir / _DECK_DIR / self.master
            deck = read(master)
            self._push(deck, Step("script", code, done.stdout))
            self._files[self.key()] = master            # already on disk: keep it
        else:
            shutil.rmtree(run_dir / _DECK_DIR, ignore_errors=True)
        return self._result(run, ok, changed, refused or done.error, done.stdout, done.stderr,
                            done.duration, output_limit,
                            {"in_process": False, "timeout": timeout, "memory": done.memory,
                             "wrapper": list(wrapper), "sandbox": sandbox is not None},
                            returncode=done.returncode, timed_out=done.timed_out,
                            written=written, directory=str(run_dir), code=code,
                            truncated=done.truncated)

    def _result(self, run, ok, changed, error, stdout, stderr, duration, output_limit,
                limits, *, returncode=None, timed_out=False, written=(),
                directory="", code="", recipe=None, truncated=False) -> RunResult:
        cut_out, cut_err = _cut(stdout, output_limit), _cut(stderr, output_limit)
        run_dir = self.root / f"{run:03d}"
        result = RunResult(
            run=run, ok=ok, changed=changed, version=self.version if ok else None,
            error=error, returncode=returncode if not limits["in_process"] else (0 if ok else 1),
            stdout=cut_out, stderr=cut_err,
            truncated=(truncated or cut_out != stdout or cut_err != stderr),
            timed_out=timed_out, duration=round(duration, 3), written=list(written),
            directory=directory or str(run_dir), limits=limits)
        record = asdict(result)
        record.pop("stdout")
        record.pop("stderr")
        if limits["in_process"]:
            # No process, so no files from one: the run is stored here, whether or
            # not it made a version -- a failed or reading recipe's output is
            # nowhere else. (A separate process's run directory has them already.)
            run_dir.mkdir(parents=True, exist_ok=True)
            write_text_new(run_dir / "script.py", code)
            write_text_new(run_dir / "stdout.txt", _note_cut(stdout, RECORD_LIMIT))
            write_text_new(run_dir / "stderr.txt", _note_cut(stderr, RECORD_LIMIT))
        if recipe:
            record["recipe"] = recipe
        write_text_new(run_dir / "result.json", json.dumps(record, indent=2, default=str))
        self._log(**record)
        return result

    def _push(self, deck, step: Step) -> None:
        from ..DynaParser import share_unchanged

        share_unchanged(self._decks[-1], deck)       # a version costs what changed
        if len(self._decks) > 1:
            # The version before is history now: its graph's indices -- an entry per
            # node, 1.3 GB on five THUMS -- go; version 0's stay, every check uses them.
            self._decks[-1].invalidate_graph()
        self._decks.append(deck)
        self._steps.append(step)
        self._keys.append(uuid.uuid4().hex[:12])

    # -- the rest of Workspace's interface ---------------------------------------------

    def check(self, version: int | None = None, **options):
        """A :class:`~HBMToolbox.Tools.change.ChangeReport` of version 0 against ``version``."""
        from .change import ChangeCheck

        # Version 0 never changes: its whole-model audits run once per workspace.
        return ChangeCheck(self.deck(0), self.deck(version), baseline=self._baseline,
                           **options).run()

    def undo(self) -> int:
        """Step back one version; return the new current one."""
        if self.version == 0:
            raise ValueError("already at version 0")
        self._decks.pop()
        self._steps.pop()
        dropped = self._keys.pop()
        self._log(run=None, undo=dropped, version=self.version)
        return self.version

    def export(self, target, version: int | None = None, *, expect: str | None = None) -> Path:
        """Write a version (default: the current one) to ``target`` (see Workspace.export)."""
        check_expect(self, expect, "exported")
        target = Path(target).resolve()
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"export target {target} is not empty")
        if self.source is not None:
            src_dir = self.source.parent
            if target == src_dir or src_dir in target.parents:
                raise ValueError(f"export target {target} lies inside the source's directory "
                                 f"{src_dir}; choose a directory beside it")
        exported = self.version if version is None else version
        master = _write(self._decks[exported], target, self.master)
        self._log(run=None, export=str(target), version=exported)
        return master

    def record(self, directory, version: int | None = None, *, request: str | None = None,
               verdict: str | None = None, expect: str | None = None) -> Path:
        """Write down how a version came about (see Workspace.record); the edits by
        hand are steps too, with their note."""
        check_expect(self, expect, "recorded")
        version = self.version if version is None else version
        out = Path(directory)
        if out.exists() and any(out.iterdir()):
            raise ValueError(f"record directory {out} is not empty")
        out.mkdir(parents=True, exist_ok=True)
        lines = [f"source   {self.source or '(a deck in memory)'}",
                 f"version  {version} of the workspace {self.root} (in memory)",
                 f"written  {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
        if request:
            lines += ["request", *("  " + line for line in request.strip().splitlines()), ""]
        lines.append("steps (each made the next version)")
        for number, step in enumerate(self.steps(version), start=1):
            name = f"{number:02d}-{step.kind}"
            if step.kind == "hand":
                (out / f"{name}.txt").write_text(step.note.rstrip() + "\n", encoding="utf-8")
                lines.append(f"  version {number}: edited by hand -- {name}.txt")
                continue
            (out / f"{name}.py").write_text(step.code, encoding="utf-8")
            printed = f" (printed: {name}.out.txt)" if step.stdout.strip() else ""
            if printed:
                (out / f"{name}.out.txt").write_text(step.stdout, encoding="utf-8")
            lines.append(f"  version {number}: {name}.py{printed}")
        if version == 0:
            lines.append("  none -- version 0 is the source's copy")
        if verdict:
            (out / "check.txt").write_text(verdict.rstrip() + "\n", encoding="utf-8")
            lines += ["", "check.txt  the verdict on this version against the source"]
        shutil.copyfile(self.root / "log.jsonl", out / "log.jsonl")
        lines.append("log.jsonl  every run in the workspace, failed and inspecting ones too")
        (out / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._log(run=None, record=str(out), version=version)
        return out

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _log(self, **entry) -> None:
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
        with open(self.root / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")


def _note_cut(text: str, limit: int) -> str:
    """``text``, or its head and tail with a note when it is longer than ``limit``."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (f"{text[:half]}\n... [{len(text) - 2 * half} characters cut from the record "
            f"(limit {limit} each)] ...\n{text[-half:]}")


def _write(deck, directory: Path, master: str) -> Path:
    """A deck into ``directory``: its include structure kept, or one file if it has none."""
    directory = Path(directory)
    if deck.includes is None:
        directory.mkdir(parents=True, exist_ok=True)
        deck.write(directory / master)
    else:
        deck.write_structured(directory)
    return directory / master
