"""HBMToolbox.Tools.runner -- run a script against a copy of a deck, and keep the record.

:class:`Workspace` is "try this script on a copy": it takes a deck, makes a
working copy of it, and runs Python scripts against that copy in a separate
process -- with a timeout, a memory cap and a log -- one **version** per
successful run. The input deck is read once and never opened for writing;
everything happens under the workspace's own directory until
:meth:`Workspace.export` copies a version out.

It is the runner core of the MCP server: the part of
``run_script`` that is useful without any language model. A script written by
hand runs the same way, and the log it leaves is the same record.

**Versions.** The workspace starts at version 0, the input written out with
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.write_structured` (include
structure kept; files an absolute or ``..`` include path pointed at land
beside the master). Each :meth:`Workspace.run` copies the current version into
a new run directory, runs the script there, and -- if the script finished
cleanly -- writes the deck back; if that changed a deck file, the run becomes
the new current version. A script that only looked (nothing changed) leaves the
version where it was, and so does a run that failed; either run's directory
stays, for reading. :meth:`Workspace.undo` steps back one version.

**What a script sees.** It runs with these names bound:

``deck``
    The current version, read fresh (a :class:`~HBMToolbox.DynaParser.model.deck.Deck`).
    Change it in place; it is written back when the script ends. A script
    that rebinds ``deck`` has the new object written back.
``DynaParser``, ``Tools``, ``ids``
    As in :func:`~HBMToolbox.Tools.reference.api_reference`, whose examples
    therefore run here unchanged.
``DECK_PATH``
    The current version's master file, for a script that wants to read it
    itself.

Its working directory is the run directory, so files it writes under a
relative path (a reduced sub-deck, a CSV) land there and are listed in the
result's ``written``, beside the deck files the write-back changed.

**Limits, and what they are not.** The timeout kills the script's whole
process group. The memory cap is ``RLIMIT_AS`` -- address space, not resident
memory, so it binds earlier than the number suggests and cannot usefully be
set below about 1 GiB (numpy's BLAS reserves that much at import); on a
platform without :mod:`resource` it is not applied, and the result says so.
Neither is isolation: without more, a script can read and write any file
its user can and reach the network. ``sandbox=`` (a
:class:`~HBMToolbox.Tools.sandbox.Sandbox`) runs it under bubblewrap instead:
no network, the workspace read-only, the run directory the one place it
writes. ``wrapper`` prefixes any other layer (``systemd-run``, a container)
to the command line.

**What the parent trusts.** The script can write anywhere in its run
directory, including over the names the parent reads. So the output comes
through descriptors the parent holds (bounded, head and tail), and after the
run :func:`vet_run` refuses -- the run fails, nothing becomes a version -- when
it left a symbolic link or wrote a deck file whose ``*INCLUDE`` cards leave the
run's ``deck/`` directory.

**The log.** Every run directory keeps ``script.py``, ``stdout.txt``,
``stderr.txt`` and ``result.json`` -- and a ``deck/`` only when the run became
a version, since every version is a full copy of the model on disk;
``log.jsonl`` in the workspace root has one line per run. The script *is* the
record of the change: run it again on the input and the same version comes
out.

Typical use::

    from HBMToolbox.Tools import Workspace

    ws = Workspace("model/main.k")                 # root: a new temporary directory
    result = ws.run('''
    for p in deck.parts:
        if "skull" in (p.title or "").lower():
            print(p.pid, p.title)
    ''')
    print(result.text())                           # ok, output, what it wrote
    ws.export("model_scaled/")                     # the current version, out
"""

from __future__ import annotations

import filecmp
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: Default wall-clock limit of a run, in seconds.
TIMEOUT = 120.0
#: Default address-space cap of a run, in bytes (see the module docstring).
MEMORY = 4 * 2**30
#: Default number of characters of stdout / stderr a result carries.
OUTPUT_LIMIT = 20_000

_BOOKKEEPING = {"script.py", "stdout.txt", "stderr.txt", "result.json"}
_DECK_DIR = "deck"
#: Room kept for the note a cut output carries, so that the whole stays within its limit.
_CUT_NOTE = 90


@dataclass
class RunResult:
    """What one :meth:`Workspace.run` did.

    Attributes
    ----------
    run : int
        The run's number (its directory is ``root / f"{run:03d}"``).
    ok : bool
        The script finished without an exception, within its limits, and the
        deck was written back (if asked to).
    changed : bool
        The run changed a deck file and so became a new version.
    version : int or None
        The current version after the run -- this run's if ``changed``, the
        unchanged one otherwise; ``None`` when the run failed.
    error : str or None
        One line on why it failed: the exception, the timeout, the signal.
    returncode : int or None
        The process's exit status (negative: killed by that signal); ``None``
        after a timeout.
    stdout, stderr : str
        The script's output, cut to the result's limit in the middle (the full
        text is in the run directory; the process's output is read bounded, so
        a huge one is never held whole). A traceback in ``stderr`` starts at the
        script's own frames.
    truncated : bool
        Whether either was cut.
    timed_out : bool
    duration : float
        Wall-clock seconds, process start to end.
    written : list of str
        Files that are new or changed against the version the run started
        from, relative to the run directory (deck files under ``deck/``).
    directory : str
        The run directory.
    limits : dict
        The limits in force: ``timeout``, ``memory`` (``None`` when the cap
        could not be applied), ``wrapper``, ``sandbox`` (whether it ran under one).
    """

    run: int
    ok: bool
    changed: bool
    version: int | None
    error: str | None
    returncode: int | None
    stdout: str
    stderr: str
    truncated: bool
    timed_out: bool
    duration: float
    written: list[str] = field(default_factory=list)
    directory: str = ""
    limits: dict = field(default_factory=dict)

    def text(self) -> str:
        """The result as a few lines of text -- what to hand back to a caller."""
        if not self.ok:
            head = f"run {self.run}: FAILED -- {self.error}"
        elif self.changed:
            head = f"run {self.run}: ok, now version {self.version}"
        else:
            head = f"run {self.run}: ok, deck unchanged (version {self.version})"
        lines = [f"{head} ({self.duration:.1f} s)"]
        if self.written:
            lines.append("written: " + ", ".join(self.written))
        if self.stdout:
            lines += ["stdout:", self.stdout.rstrip()]
        if self.stderr:
            lines += ["stderr:", self.stderr.rstrip()]
        if self.limits.get("in_process"):
            lines.append("note: a reviewed recipe, run in memory (no process of its own)")
        elif self.limits.get("memory") is None:
            lines.append("note: no memory cap was applied on this platform")
        return "\n".join(lines)


#: What every refusal of a stale ``expect`` says, so a client that only sees the
#: message (the MCP server, over the wire) can tell it from other refusals.
STALE_MARK = "the model changed since version"


class StaleVersion(ValueError):
    """An ``expect`` key that is no longer the current version's."""


def check_expect(ws, expect: str | None, doing: str) -> None:
    """Refuse ``doing`` when the workspace's current version is not the one ``expect`` names.

    The caller checked or ran a script on a version; if the model moved on since
    (by hand, another step), that verdict or that result is about another model.
    """
    if expect is not None and ws.key() != expect:
        raise StaleVersion(f"{STALE_MARK} it was checked or read (by hand, or by another step): "
                           f"it is now version {ws.version} (key {ws.key()}, expected "
                           f"{expect}); nothing was {doing}")


class Workspace:
    """A working copy of a deck, versioned by the scripts run against it.

    Parameters
    ----------
    source : path
        The deck's master file. Read once, here; never written.
    root : path, optional
        Where the workspace lives. Must not exist or be empty. The default is
        a new directory under :func:`default_root` -- on disk, not in the
        system temporary directory, which is often a RAM-backed ``tmpfs``
        where every version of a whole-body model would hold ~200 MB of
        memory. It is *not* removed on exit (the log is the point of it);
        :meth:`cleanup` does that.
    include_paths : sequence of path, optional
        Passed to :func:`~HBMToolbox.DynaParser.read` for the source.
    verify : bool, optional
        Re-read version 0 and :func:`~HBMToolbox.DynaParser.compare` it with
        the source (default). A difference -- or a comparison that cannot
        decide (``indeterminate``) -- means the copy is not proven to be the
        model the source is, and the workspace refuses to start.

    Raises
    ------
    ValueError
        When ``root`` is not empty, lies inside the source's directory tree,
        or version 0 does not compare equal to the source.
    """

    def __init__(self, source, root=None, *, include_paths=None, verify: bool = True) -> None:
        from ..DynaParser import compare, read

        self.source = Path(source).resolve()
        if root is None:
            base = default_root()
            base.mkdir(parents=True, exist_ok=True)
            root = tempfile.mkdtemp(prefix=f"{Path(source).stem}-", dir=base)
        self.root = Path(root).resolve()
        if self.root.exists() and any(self.root.iterdir()):
            raise ValueError(f"workspace root {self.root} is not empty")
        if self.root == self.source.parent or self.source.parent in self.root.parents:
            raise ValueError(f"workspace root {self.root} lies inside the source's "
                             f"directory {self.source.parent}")
        deck = read(self.source, include_paths=include_paths)
        self.master = self.source.name
        self.unsupported_names = list(deck.unsupported_names)
        target = self.root / "000" / _DECK_DIR
        deck.write_structured(target)
        if verify:
            report = compare(deck, read(target / self.master))
            if not report.equal:
                # "indeterminate" is not equal either: a blank the copy wrote as
                # zero (or the reverse) is the writer not keeping the model.
                found = [*report.differences, *report.indeterminate]
                shown = "; ".join(str(d) for d in found[:5])
                raise ValueError(f"version 0 differs from the source ({len(found)} "
                                 f"differences, {report.status}, e.g. {shown})")
        self._versions: list[int] = [0]
        self._runs = 0
        self._log(run=0, ok=True, version=0, source=str(self.source),
                  unsupported=self.unsupported_names)

    # -- state --------------------------------------------------------------------------

    @property
    def version(self) -> int:
        """The current version's number (0 is the source's copy)."""
        return len(self._versions) - 1

    def deck_dir(self, version: int | None = None) -> Path:
        """The directory holding a version's deck files (default: the current one)."""
        version = self.version if version is None else version
        return self.root / f"{self._versions[version]:03d}" / _DECK_DIR

    def key(self, version: int | None = None) -> str:
        """A name for a version that no later version reuses (its run's number)."""
        version = self.version if version is None else version
        return f"run{self._versions[version]:03d}"

    @property
    def current(self) -> Path:
        """The current version's master file."""
        return self.deck_dir() / self.master

    @property
    def original(self) -> Path:
        """Version 0's master file -- the source as the workspace copied it."""
        return self.deck_dir(0) / self.master

    def check(self, version: int | None = None, **options):
        """A :class:`~HBMToolbox.Tools.change.ChangeReport` of version 0 against ``version``.

        Default: the current version. ``options`` go to
        :class:`~HBMToolbox.Tools.change.ChangeCheck` (``units``, ``audits``,
        ``rel``). Runs in this process: the decks are the workspace's own
        copies, and the audits run no generated code.
        """
        from ..DynaParser import read
        from .change import ChangeCheck

        # Version 0 never changes: read once, and its whole-model audits run once.
        if getattr(self, "_original_deck", None) is None:
            self._original_deck, self._baseline = read(self.original), {}
        target = self.deck_dir(version) / self.master
        return ChangeCheck(self._original_deck, target, baseline=self._baseline,
                           **options).run()

    def undo(self) -> int:
        """Step back one version (its run directory stays); return the new current one."""
        if self.version == 0:
            raise ValueError("already at version 0")
        dropped = self._versions.pop()
        self._log(run=None, undo=dropped, version=self.version)
        return self.version

    # -- running ------------------------------------------------------------------------

    def run(self, code: str, *, timeout: float = TIMEOUT, memory: int | None = MEMORY,
            write_back: bool = True, output_limit: int = OUTPUT_LIMIT,
            wrapper=(), sandbox=None) -> RunResult:
        """Run ``code`` against a copy of the current version.

        Parameters
        ----------
        code : str
            Python source (see the module docstring for what it sees).
        timeout : float
            Seconds before the run's process group is killed.
        memory : int or None
            Address-space cap in bytes; ``None`` for none.
        write_back : bool
            Write ``deck`` back when the script ends cleanly (default). With
            ``False`` a run is an inspection: it never becomes a version, and
            it saves the write.
        output_limit : int
            Characters of stdout and of stderr the result carries.
        wrapper : sequence of str
            Command-line prefix for an isolation layer, e.g.
            ``["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "--"]``.
        sandbox : Sandbox or None
            Run under bubblewrap (:mod:`.sandbox`): the script reads the
            workspace and writes only its run directory, with no network.

        Returns
        -------
        RunResult
        """
        self._runs += 1
        run = self._runs
        run_dir = self.root / f"{run:03d}"
        base = self.deck_dir()
        shutil.copytree(base, run_dir / _DECK_DIR)
        out = execute(run_dir, self.master, code, read=self.root, timeout=timeout,
                      memory=memory, write_back=write_back, wrapper=wrapper, sandbox=sandbox,
                      max_bytes=output_limit)
        written, refused = vet_run(run_dir, base)
        ok, stdout, stderr, applied = out.ok and refused is None, out.stdout, out.stderr, out.memory
        changed = ok and write_back and any(w.startswith(f"{_DECK_DIR}/") for w in written)
        error, returncode, timed_out, duration = (refused or out.error, out.returncode,
                                                  out.timed_out, out.duration)
        if changed:
            self._versions.append(run)
        else:
            # Only versions keep a deck: a failed or unchanged run's copy is a
            # whole model's worth of disk that nothing will read again.
            shutil.rmtree(run_dir / _DECK_DIR, ignore_errors=True)
        version = self.version if ok else None
        cut_out, cut_err = _cut(stdout, output_limit), _cut(stderr, output_limit)
        result = RunResult(
            run=run, ok=ok, changed=changed, version=version, error=error, returncode=returncode,
            stdout=cut_out, stderr=cut_err,
            truncated=(out.truncated or cut_out != stdout or cut_err != stderr),
            timed_out=timed_out, duration=round(duration, 3), written=written,
            directory=str(run_dir),
            limits={"timeout": timeout, "memory": applied, "wrapper": list(wrapper),
                    "sandbox": sandbox is not None})
        record = asdict(result)
        record.pop("stdout")
        record.pop("stderr")
        write_text_new(run_dir / "result.json", json.dumps(record, indent=2))
        self._log(**record)
        return result

    # -- out ----------------------------------------------------------------------------

    def export(self, target, version: int | None = None, *, expect: str | None = None) -> Path:
        """Copy a version's deck files (default: the current one) to ``target``.

        ``expect``: the key the caller checked; refused when the current version has
        another (see :func:`check_expect`).

        ``target`` must not exist or be empty, and must not be the source's
        directory or lie inside it -- this is the one way out of the workspace,
        and it does not overwrite. Returns the exported master file.
        """
        check_expect(self, expect, "exported")
        target = Path(target).resolve()
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"export target {target} is not empty")
        src_dir = self.source.parent
        if target == src_dir or src_dir in target.parents:
            raise ValueError(f"export target {target} lies inside the source's directory "
                             f"{src_dir}; choose a directory beside it")
        shutil.copytree(self.deck_dir(version), target, dirs_exist_ok=True)
        exported = self.version if version is None else version
        self._log(run=None, export=str(target), version=exported)
        return target / self.master

    def record(self, directory, version: int | None = None, *, request: str | None = None,
               verdict: str | None = None, expect: str | None = None) -> Path:
        """Write down how a version (default: the current one) came about.

        ``expect``: as for :meth:`export`.

        Into ``directory`` (created; must not exist or be empty): the script
        of every run that made a version on the way there -- a recipe's too,
        as the code it became -- numbered in order, with what it printed; the
        workspace's whole ``log.jsonl``; ``verdict`` (a check's text) as
        ``check.txt``; and a ``README.txt`` saying what the source was, what
        was asked (``request``, in the words of whoever asked) and which file
        is which. What goes beside a changed deck, so that whoever opens it
        later can see what was done to it and that it was checked. Returns
        ``directory``.
        """
        check_expect(self, expect, "recorded")
        version = self.version if version is None else version
        out = Path(directory)
        if out.exists() and any(out.iterdir()):
            raise ValueError(f"record directory {out} is not empty")
        out.mkdir(parents=True, exist_ok=True)
        lines = [f"source   {self.source}",
                 f"version  {version} of the workspace {self.root}",
                 f"written  {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
        if request:
            lines += ["request", *("  " + line for line in request.strip().splitlines()), ""]
        lines.append("steps (each made the next version)")
        for step, run in enumerate(self._versions[1:version + 1], start=1):
            run_dir = self.root / f"{run:03d}"
            name = f"{step:02d}-run{run:03d}"
            (out / f"{name}.py").write_text(_read_own(run_dir / "script.py"), encoding="utf-8")
            printed = _read_own(run_dir / "stdout.txt")
            if printed.strip():
                (out / f"{name}.out.txt").write_text(printed, encoding="utf-8")
            lines.append(f"  version {step}: {name}.py" + (f" (printed: {name}.out.txt)"
                                                           if printed.strip() else ""))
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
        """Remove the workspace directory, log and all."""
        shutil.rmtree(self.root, ignore_errors=True)

    def _log(self, **entry) -> None:
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
        with open(self.root / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


@dataclass
class Execution:
    """What running one script in its own process came to (see :func:`execute`)."""

    ok: bool
    error: str | None
    returncode: int | None
    stdout: str                        # at most ``max_bytes`` of it (head and tail)
    stderr: str
    timed_out: bool
    duration: float
    memory: int | None                 # the address-space cap applied, or None
    truncated: bool = False            # whether stdout or stderr was cut to ``max_bytes``


def execute(run_dir: Path, master: str, code: str, *, read: Path, timeout: float = TIMEOUT,
            memory: int | None = MEMORY, write_back: bool = True, wrapper=(),
            sandbox=None, max_bytes: int = OUTPUT_LIMIT) -> Execution:
    """Run ``code`` in a process of its own on the deck in ``run_dir / "deck" / master``.

    The part of :meth:`Workspace.run` that is not bookkeeping, shared with
    :class:`~HBMToolbox.Tools.memory_workspace.MemoryWorkspace`: the script is
    written to ``run_dir / "script.py"``, run by :mod:`._runner_child` with the
    deck bound (and written back in place when ``write_back``), under the
    timeout, the memory cap, ``wrapper`` and ``sandbox`` -- which may read
    ``read`` and write only ``run_dir``.

    The script can write anywhere in ``run_dir``, so nothing there is trusted
    by name afterwards: its output is read through the descriptors this process
    opened for it (the script cannot swap those for a symlink to another file),
    at most ``max_bytes`` of each, head and tail; the full text is then copied
    to ``stdout.txt`` / ``stderr.txt`` *as new files*, and ``script.py`` and
    ``result.json`` are this process's own again. What else the script left
    behind is for :func:`vet_run`.
    """
    run_dir = Path(run_dir)
    (run_dir / "script.py").write_text(code, encoding="utf-8")
    master_path = run_dir / _DECK_DIR / master
    applied = memory if (memory is not None and _can_cap_memory()) else None
    env = dict(os.environ)
    package_parent = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_parent, env.get("PYTHONPATH")) if p)
    jail = [] if sandbox is None else sandbox.command(
        writable=[run_dir], read=[read], env=env, cwd=run_dir)
    cmd = [*wrapper, *jail, sys.executable, "-m", "HBMToolbox.Tools._runner_child",
           str(master_path), str(run_dir / "script.py"), "1" if write_back else "0"]

    start = time.monotonic()
    timed_out = False
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            cmd, cwd=run_dir, stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env,
            start_new_session=True,
            preexec_fn=(lambda: _cap_memory(applied)) if applied else None)
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            returncode = None
        else:
            _kill_group(proc, wait=False)    # whatever the script left running
        duration = time.monotonic() - start
        stdout, cut_out = _read_bounded(out, max_bytes)
        stderr, cut_err = _read_bounded(err, max_bytes)
        for name, handle in (("stdout.txt", out), ("stderr.txt", err)):
            _keep_copy(run_dir / name, handle)
    write_text_new(run_dir / "script.py", code)
    _remove(run_dir / "result.json")
    if jail and returncode is not None and returncode > 128:
        returncode = 128 - returncode        # bubblewrap reports a signal as 128 + n

    ok = returncode == 0 and not timed_out
    error = None
    if timed_out:
        error = f"timed out after {timeout:g} s"
    elif returncode and returncode < 0:
        error = f"killed by signal {-returncode} ({_signal_name(-returncode)})"
        if applied and -returncode in (signal.SIGKILL, signal.SIGSEGV):
            error += f"; the memory cap was {applied / 2**30:.1f} GiB"
    elif returncode:
        error = _last_line(stderr) or f"exit status {returncode}"
        if "MemoryError" in error and applied:
            error += f" (memory cap {applied / 2**30:.1f} GiB)"
    return Execution(ok=ok, error=error, returncode=returncode, stdout=stdout, stderr=stderr,
                     timed_out=timed_out, duration=duration, memory=applied,
                     truncated=cut_out or cut_err)


def _read_bounded(handle, max_bytes: int) -> tuple[str, bool]:
    """What the file object ``handle`` holds, at most ``max_bytes``: head and tail.

    Read through the descriptor, from the start; returns the text and whether
    something in the middle was left out.
    """
    size = os.fstat(handle.fileno()).st_size
    handle.seek(0)
    if size <= max_bytes:
        return handle.read().decode("utf-8", errors="replace"), False
    half = max((max_bytes - _CUT_NOTE) // 2, 1)      # the note counts against the limit
    head = handle.read(half)
    handle.seek(size - half)
    tail = handle.read(half)
    gone = size - 2 * half
    return (f"{head.decode('utf-8', errors='replace')}\n... [{gone} bytes cut; the full "
            f"text is in the run directory] ...\n{tail.decode('utf-8', errors='replace')}",
            True)


def _remove(path: Path) -> None:
    """``path`` gone, whatever the script made of it (a file, a symlink, a directory)."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _keep_copy(path: Path, handle) -> None:
    """``handle``'s content as a new file ``path`` -- the name the script may have taken over
    is removed first, and the copy is streamed (the output can be large)."""
    _remove(path)
    handle.seek(0)
    with open(path, "xb") as target:
        shutil.copyfileobj(handle, target)


def write_text_new(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` without following a symlink the script may have put there."""
    _remove(Path(path))
    Path(path).write_text(text, encoding="utf-8")


# ******************************************************************************
# What a run leaves in its directory

_INCLUDE_CARD = re.compile(rb"^\*INCLUDE[^\r\n]*[\r\n]+((?:[^*\r\n][^\r\n]*(?:[\r\n]+|\Z))*)",
                           re.MULTILINE | re.IGNORECASE)


def vet_run(run_dir: Path, base: Path) -> tuple[list[str], str | None]:
    """What a run wrote, and why that cannot be taken, if it cannot.

    ``(written, refusal)``. The script ran in ``run_dir`` and could write
    anything there, so before the parent reads a file from it (to commit a deck,
    to list what was written) this refuses -- ``written`` is then ``[]`` and
    ``refusal`` says why, one line -- when

    * anything under ``run_dir`` is a symbolic link (it could lead to any file
      the user can read; a legitimate run makes none), or
    * a deck file the run wrote or changed (against ``base``, the version it
      started from) has an ``*INCLUDE`` / ``*INCLUDE_PATH`` card naming a
      path that resolves outside ``run_dir / "deck"``: the reader follows
      absolute paths, ``..`` and search paths, so such a master would pull a
      file from anywhere into the model.

    The include check reads the cards as text, before the deck is parsed: the
    parser would already have read the file by the time it could be asked.
    Files the run did not change are the version's own and are not looked at.
    """
    run_dir = Path(run_dir).resolve()
    refusal = _find_link(run_dir)
    if refusal:
        return [], refusal
    written = _written(run_dir, Path(base))
    deck_root = run_dir / _DECK_DIR
    for rel in written:
        if not rel.startswith(f"{_DECK_DIR}/"):
            continue
        refusal = _include_escape(run_dir / rel, deck_root)
        if refusal:
            return [], f"refused: {rel} {refusal}"
    return written, None


def vet_deck(master: Path) -> str | None:
    """Why a deck at ``master`` (a path a client named) must not be read, or ``None``.

    The whole directory of ``master``, not only what changed: no symbolic links
    in it (or ``master`` itself, or its directory), and no include card in any
    file leaving it. For a reader that did not run the script itself.
    """
    master = Path(master)
    if master.is_symlink() or master.parent.is_symlink():
        return f"refused: {master} is (in) a symbolic link"
    if not master.is_file():
        return f"refused: {master} is not a file"
    refusal = _find_link(master.parent.resolve())
    if refusal:
        return refusal
    root = master.parent.resolve()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            escape = _include_escape(path, root)
            if escape:
                return f"refused: {path.relative_to(root).as_posix()} {escape}"
    return None


def _find_link(directory: Path) -> str | None:
    """A refusal naming the first symbolic link under ``directory``, or ``None``."""
    for here, dirs, files in os.walk(directory, followlinks=False):
        for name in (*dirs, *files):
            if os.path.islink(os.path.join(here, name)):
                rel = os.path.relpath(os.path.join(here, name), directory)
                return f"refused: the run left a symbolic link ({rel}) in its directory"
    return None


def _include_escape(path: Path, deck_root: Path) -> str | None:
    """Why a deck file's include cards leave ``deck_root``, or ``None``."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        return f"cannot be read ({exc.strerror or exc})"
    if b"*" not in data:
        return None
    root = deck_root.resolve()
    for card in _INCLUDE_CARD.finditer(data):
        for raw in card.group(1).decode("utf-8", errors="replace").splitlines():
            text = raw.strip()
            if not text or text.startswith("$"):
                continue
            for base in (path.parent, root):
                if not (base / text).resolve().is_relative_to(root):
                    return f"includes {text!r}, which is outside the run's deck directory"
    return None


# ******************************************************************************
# Helpers

def default_root() -> Path:
    """Where workspaces go by default: ``$XDG_CACHE_HOME/hbmtoolbox/workspaces``.

    ``~/.cache/hbmtoolbox/workspaces`` without ``XDG_CACHE_HOME``;
    ``HBMTOOLBOX_WORKSPACES`` overrides both.
    """
    explicit = os.environ.get("HBMTOOLBOX_WORKSPACES")
    if explicit:
        return Path(explicit)
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "hbmtoolbox" / "workspaces"


def _can_cap_memory() -> bool:
    try:
        import resource  # noqa: F401
    except ImportError:
        return False
    return os.name == "posix"


def _cap_memory(limit: int) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _kill_group(proc: subprocess.Popen, wait: bool = True) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        if wait:
            proc.kill()
    if wait:
        proc.wait()


def _signal_name(num: int) -> str:
    try:
        return signal.Signals(num).name
    except ValueError:
        return "unknown"


def _read_own(path: Path) -> str:
    """A bookkeeping file of a run directory as text; empty for anything but a plain file
    (the run's script could have made it a link)."""
    if path.is_symlink() or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def _cut(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters in the middle, saying how much went."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (f"{text[:half]}\n... [{len(text) - 2 * half} characters cut; "
            f"the full text is in the run directory] ...\n{text[-half:]}")


def _written(run_dir: Path, base: Path) -> list[str]:
    """Files under ``run_dir`` new or changed against the version ``base``."""
    out = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(run_dir)
        if len(rel.parts) == 1 and rel.name in _BOOKKEEPING:
            continue
        if rel.parts[0] == _DECK_DIR:
            before = base.joinpath(*rel.parts[1:])
            if before.is_file() and filecmp.cmp(path, before, shallow=False):
                continue
        out.append(rel.as_posix())
    return out
