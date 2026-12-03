"""HBMToolbox.Tools.runner -- scripts against a versioned working copy of a deck."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import RunResult, Workspace
from HBMToolbox.Tools.runner import _can_cap_memory
from HBMToolbox.Tools.sandbox import Sandbox, available

_MAIN = """*KEYWORD
*INCLUDE
mesh.k
*SECTION_SHELL
         2         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
Plate_Left
         2         2         1
*END
"""

_MESH = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
*ELEMENT_SHELL
       1       2       1       2       3       4
*END
"""


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "main.k").write_text(_MAIN)
    (src / "mesh.k").write_text(_MESH)
    return src / "main.k"


@pytest.fixture
def ws(source, tmp_path):
    return Workspace(source, tmp_path / "ws")


def _snapshot(directory: Path) -> dict:
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def test_version_zero_is_the_source_with_its_includes(ws, source):
    assert ws.version == 0
    assert ws.current == ws.original
    assert sorted(p.name for p in ws.deck_dir().iterdir()) == ["main.k", "mesh.k"]
    assert DynaParser.compare(DynaParser.read(source), DynaParser.read(ws.current)).equal


def test_a_script_that_only_looks_makes_no_version(ws):
    result = ws.run("for p in deck.parts:\n    print(p.pid, p.title)")
    assert isinstance(result, RunResult)
    assert result.ok and not result.changed
    assert result.version == 0 and ws.version == 0
    assert result.stdout == "2 Plate_Left\n"
    assert result.stderr == ""                              # no runpy warning, no noise
    assert result.written == []
    assert "deck unchanged (version 0)" in result.text()


def test_a_change_becomes_a_version(ws):
    result = ws.run("deck.shell_section(2).t1 = 2.4\nopen('note.txt', 'w').write('x')")
    assert result.ok and result.changed
    assert result.version == 1 and ws.version == 1
    assert result.written == ["deck/main.k", "note.txt"]      # mesh.k was not touched
    report = DynaParser.compare(DynaParser.read(ws.original), DynaParser.read(ws.current))
    assert [(d.entity, d.field, d.new) for d in report.differences] == [
        ("*SECTION_SHELL 2", "values.t1", 2.4)]
    assert "now version 1" in result.text()


def test_runs_build_on_each_other_and_undo_steps_back(ws):
    ws.run("deck.shell_section(2).t1 = 3.0")
    ws.run("deck.shell_section(2).t2 = 4.0")
    sec = DynaParser.read(ws.current).shell_section(2)
    assert (sec.t1, sec.t2, ws.version) == (3.0, 4.0, 2)
    assert ws.undo() == 1
    sec = DynaParser.read(ws.current).shell_section(2)
    assert (sec.t1, sec.t2) == (3.0, 2.0)
    ws.undo()
    with pytest.raises(ValueError, match="version 0"):
        ws.undo()


def test_a_failing_script_leaves_the_version_and_names_its_line(ws):
    ws.run("deck.shell_section(2).t1 = 3.0")
    result = ws.run("x = 1\ndeck.reducee(parts=[2])")
    assert not result.ok and not result.changed and result.version is None
    assert ws.version == 1
    assert result.error.startswith("AttributeError: 'Deck' object has no attribute 'reducee'")
    assert result.stderr.startswith("Traceback (most recent call last):\n"
                                    '  File "script.py", line 2, in <module>\n'
                                    "    deck.reducee(parts=[2])")
    assert "runner.py" not in result.stderr                 # the runner's own frame is cut
    assert Path(result.directory, "script.py").read_text().startswith("x = 1")


def test_nothing_is_written_back_on_request(ws):
    result = ws.run("deck.shell_section(2).t1 = 9.0\nprint('looked')", write_back=False)
    assert result.ok and not result.changed and ws.version == 0
    assert result.written == []


def test_deck_rebound_to_something_else_fails(ws):
    result = ws.run("deck = None")
    assert not result.ok
    assert "`deck` is a NoneType" in result.error


def test_sys_exit_zero_is_fine_and_nonzero_is_not(ws):
    assert ws.run("import sys\nsys.exit(0)").ok
    result = ws.run("import sys\nsys.exit('no parts matched')")
    assert not result.ok and result.error == "SystemExit: no parts matched"


def test_timeout_kills_the_run(ws):
    result = ws.run("import subprocess, time\n"
                    "subprocess.Popen(['sleep', '30'])\n"
                    "time.sleep(30)", timeout=1.0)
    assert not result.ok and result.timed_out and result.returncode is None
    assert result.error == "timed out after 1 s"
    assert result.duration < 10


@pytest.mark.skipif(not _can_cap_memory(), reason="no RLIMIT_AS on this platform")
def test_memory_cap(ws):
    result = ws.run("x = bytearray(3 * 2**30)", memory=2**31)
    assert not result.ok
    assert result.error == "MemoryError (memory cap 2.0 GiB)"
    assert result.limits["memory"] == 2**31


def test_output_is_cut_in_the_middle_but_kept_in_full(ws):
    result = ws.run("print('a' * 5000)\nprint('z' * 5000)", output_limit=1000)
    assert result.truncated
    assert result.stdout.startswith("a" * 400) and result.stdout.rstrip().endswith("z" * 400)
    assert "bytes cut" in result.stdout
    assert len(Path(result.directory, "stdout.txt").read_text()) == 10002


def test_wrapper_prefixes_the_command(ws):
    result = ws.run("import os\nprint(os.environ['HBM_WRAPPED'])",
                    wrapper=["env", "HBM_WRAPPED=yes"])
    assert result.ok and result.stdout == "yes\n"
    assert result.limits["wrapper"] == ["env", "HBM_WRAPPED=yes"]


def test_reference_examples_run_here(ws):
    # The reference's examples assume the same names the runner binds.
    result = ws.run("sub = deck.reduce(parts=[2])\nsub.write('part2.k')\n"
                    "print(Tools.MassProperties(deck).run().ok)")
    assert result.ok, result.stderr
    assert result.written == ["part2.k"]


def test_only_versions_keep_a_deck(ws):
    ws.run("print(1)")
    ws.run("raise ValueError")
    ws.run("deck.shell_section(2).t1 = 3.0")
    assert [p.name for p in sorted(ws.root.glob("*/deck"))] == ["deck", "deck"]
    assert sorted(p.parent.name for p in ws.root.glob("*/deck")) == ["000", "003"]


def test_default_root_is_not_the_temp_dir(source, tmp_path, monkeypatch):
    monkeypatch.setenv("HBMTOOLBOX_WORKSPACES", str(tmp_path / "cache"))
    ws = Workspace(source)
    assert ws.root.parent == (tmp_path / "cache").resolve()
    assert ws.root.name.startswith("main-")
    monkeypatch.delenv("HBMTOOLBOX_WORKSPACES")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    from HBMToolbox.Tools.runner import default_root
    assert default_root() == tmp_path / "xdg" / "hbmtoolbox" / "workspaces"


def test_the_log(ws):
    ws.run("print(1)")
    ws.run("raise ValueError('bad')")
    lines = [json.loads(line) for line in (ws.root / "log.jsonl").read_text().splitlines()]
    assert [line["run"] for line in lines] == [0, 1, 2]
    assert lines[2]["ok"] is False and lines[2]["error"] == "ValueError: bad"
    assert "stdout" not in lines[1]                        # outputs stay in the run directory
    record = json.loads((ws.root / "002" / "result.json").read_text())
    assert record["error"] == "ValueError: bad"


def test_the_source_is_never_written(ws, source):
    before = _snapshot(source.parent)
    ws.run("deck.shell_section(2).t1 = 3.0")
    ws.run("deck.part(2).title = 'renamed'")
    ws.export(source.parent.parent / "result")
    assert _snapshot(source.parent) == before


def test_export(ws, source, tmp_path):
    ws.run("deck.shell_section(2).t1 = 3.0")
    master = ws.export(tmp_path / "out")
    assert master == (tmp_path / "out" / "main.k").resolve()
    assert DynaParser.read(master).shell_section(2).t1 == 3.0
    assert DynaParser.read(ws.export(tmp_path / "v0", version=0)).shell_section(2).t1 == 2.0
    with pytest.raises(ValueError, match="not empty"):
        ws.export(tmp_path / "out")
    with pytest.raises(ValueError, match="inside the source's directory"):
        ws.export(source.parent / "sub")


def test_the_record_says_how_a_version_came_about(ws, tmp_path):
    ws.run("deck.shell_section(2).t1 = 3.0\nprint('t1 now 3')")
    ws.run("print(len(deck.parts))", write_back=False)            # looks only: no step
    ws.run("deck.shell_section(2).t2 = 4.0")
    ws.run("deck.shell_section(2).t3 = 5.0")
    ws.undo()                                                      # the third is undone
    out = ws.record(tmp_path / "record", request="thicker, please", verdict="ok\n")
    names = sorted(p.name for p in out.iterdir())
    assert names == ["01-run001.out.txt", "01-run001.py", "02-run003.py", "README.txt",
                     "check.txt", "log.jsonl"]
    assert "t1 = 3.0" in (out / "01-run001.py").read_text()
    readme = (out / "README.txt").read_text()
    assert "thicker, please" in readme and "version 2: 02-run003.py" in readme
    assert (out / "check.txt").read_text() == "ok\n"
    with pytest.raises(ValueError, match="not empty"):
        ws.record(out)


def test_root_must_be_empty_and_outside_the_source(source, tmp_path):
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("")
    with pytest.raises(ValueError, match="not empty"):
        Workspace(source, busy)
    with pytest.raises(ValueError, match="inside the source's directory"):
        Workspace(source, source.parent / "ws")



def test_a_script_may_replace_the_deck_with_a_new_one(ws):
    # deck.reduce() returns a flat deck with no include tree; it becomes the
    # version as one file, and the old include file goes
    result = ws.run("deck = deck.reduce(parts=[2])")
    assert result.ok and result.changed, result.stderr
    assert sorted(p.name for p in ws.deck_dir().iterdir()) == ["main.k"]
    assert [p.pid for p in DynaParser.read(ws.current).parts] == [2]


needs_bwrap = pytest.mark.skipif(available() is not None, reason=str(available()))


@needs_bwrap
def test_a_sandboxed_run_changes_the_deck_as_ever(ws):
    result = ws.run("deck.shell_section(2).t1 = 3.0\nopen('note.txt', 'w').write('x')",
                    sandbox=Sandbox())
    assert result.ok and result.changed, result.stderr
    assert result.written == ["deck/main.k", "note.txt"]
    assert result.limits["sandbox"] is True
    assert DynaParser.read(ws.current).shell_section(2).t1 == 3.0


@needs_bwrap
def test_the_sandbox_hides_the_machine(ws, source, monkeypatch):
    monkeypatch.setenv("SOME_API_TOKEN", "secret")
    # Of the home directory only the way to the checkout (and venv) is there.
    home, repo = Path.home(), Path(DynaParser.__file__).resolve().parents[2]
    allowed = [repo.relative_to(home).parts[0]] if home in repo.parents else []
    code = f"""
import os, pathlib, socket
print("source", pathlib.Path({str(source)!r}).exists())
print("home", sorted(os.listdir(os.path.expanduser("~"))) == {allowed!r})
print("token", os.environ.get("SOME_API_TOKEN"))
print("original", pathlib.Path({str(ws.original)!r}).exists())
try:
    open({str(ws.original)!r}, "a")
    print("original writable")
except OSError:
    print("original read-only")
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2)
    print("network")
except OSError:
    print("no network")
"""
    result = ws.run(code, sandbox=Sandbox(), write_back=False)
    assert result.ok, result.stderr
    assert result.stdout.splitlines() == ["source False", "home True", "token None",
                                          "original True", "original read-only", "no network"]


@needs_bwrap
def test_a_sandboxed_run_still_names_the_signal(ws):
    result = ws.run("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)", sandbox=Sandbox())
    assert not result.ok and result.returncode == -9
    assert result.error.startswith("killed by signal 9 (SIGKILL)")


@needs_bwrap
def test_a_sandboxed_run_times_out(ws):
    result = ws.run("import time\ntime.sleep(30)", sandbox=Sandbox(), timeout=1.0)
    assert result.timed_out and result.duration < 10


@needs_bwrap
def test_the_sandbox_finds_a_python_behind_a_symlink(ws, tmp_path, monkeypatch):
    # A venv reached through a link (an NFS home, a linked directory) is called
    # by the linked name; the sandbox must have it under that name too.
    import sys

    link = tmp_path / "linked-venv"
    link.symlink_to(Path(sys.prefix).resolve(), target_is_directory=True)
    exe = link / "bin" / Path(sys.executable).name
    monkeypatch.setattr(sys, "executable", str(exe))
    result = ws.run("import sys\nprint(sys.executable)", sandbox=Sandbox(), write_back=False)
    assert result.ok, result.stderr
    assert result.stdout.strip() == str(exe)


@needs_bwrap
def test_the_sandbox_follows_the_interpreters_link_chain(ws, tmp_path, monkeypatch):
    # A venv elsewhere whose python links to the installation by a name that is
    # itself a link: venv/bin/python -> install-link/bin/python3.x -> the real one.
    import sys

    real = Path(sys.executable).resolve()
    install_link = tmp_path / "install-link"
    install_link.symlink_to(real.parent.parent, target_is_directory=True)
    venv = tmp_path / "other" / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text((Path(sys.prefix) / "pyvenv.cfg").read_text())
    (venv / "lib").symlink_to(Path(sys.prefix).resolve() / "lib", target_is_directory=True)
    exe = venv / "bin" / "python"
    exe.symlink_to(install_link / real.parent.name / real.name)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "prefix", str(venv))
    result = ws.run("print('ran')", sandbox=Sandbox(), write_back=False)
    assert result.ok, result.stderr
    assert result.stdout.strip() == "ran"


# -- what the parent reads from a directory the script can write in --------------------

_SECRET = "TOP-SECRET-CONTENT-OF-A-FILE-OUTSIDE"


@pytest.fixture
def secret(tmp_path):
    path = tmp_path / "outside.txt"
    path.write_text(_SECRET)
    return path


def test_output_is_not_read_from_names_the_script_replaced(ws, secret):
    # The script owns its run directory: it can swap stdout.txt for a link to a
    # file elsewhere. The output is read through the descriptors the parent holds.
    result = ws.run(f"""
import os
print("honest output")
for name in ("stdout.txt", "stderr.txt"):
    if os.path.lexists(name):
        os.remove(name)
    os.symlink({str(secret)!r}, name)
""")
    assert _SECRET not in result.stdout + result.stderr
    assert "honest output" in result.stdout
    run_dir = Path(result.directory)
    assert not (run_dir / "stdout.txt").is_symlink()
    assert (run_dir / "stdout.txt").read_text() == "honest output\n"


def test_a_deck_file_that_is_a_link_is_refused(ws, secret):
    before = ws.version
    result = ws.run(f"""
import os
path = os.path.join(os.path.dirname(DECK_PATH), "main.k")
os.remove(path)
os.symlink({str(secret)!r}, path)
deck = None
""", write_back=False)
    assert not result.ok and "symbolic link" in result.error
    assert result.written == [] and ws.version == before
    assert not Path(result.directory, "deck").exists()


def test_a_deck_that_includes_a_file_from_outside_is_refused(ws, secret):
    before = ws.version
    result = ws.run(f"""
import os
path = os.path.join(os.path.dirname(DECK_PATH), "main.k")
text = open(path).read().replace("mesh.k", {str(secret)!r})
open(path, "w").write(text)
""", write_back=False)
    assert not result.ok and "outside the run's deck directory" in result.error
    assert ws.version == before


def test_a_deck_that_includes_through_dotdot_or_a_search_path_is_refused(ws, secret):
    before = ws.version
    result = ws.run("""
import os
path = os.path.join(os.path.dirname(DECK_PATH), "main.k")
text = open(path).read().replace(
    "*INCLUDE\\nmesh.k", "*INCLUDE_PATH\\n/etc\\n*INCLUDE\\n../../../x.k")
open(path, "w").write(text)
""", write_back=False)
    assert not result.ok and "outside" in result.error
    assert ws.version == before


def test_a_large_output_is_bounded_and_marked_truncated(ws):
    result = ws.run("import sys\nsys.stdout.write('x' * 5_000_000)", output_limit=2000)
    assert result.ok and result.truncated
    assert len(result.stdout) < 2200 and "bytes cut" in result.stdout
    assert Path(result.directory, "stdout.txt").stat().st_size == 5_000_000


def test_a_small_output_is_not_truncated(ws):
    result = ws.run("print('small')")
    assert result.ok and not result.truncated and result.stdout == "small\n"
