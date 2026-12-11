"""MemoryWorkspace: the versions in memory, with Workspace's interface."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import MemoryWorkspace, Workspace

_ROOT = Path(__file__).resolve().parent.parent / "scripts-mcp"
_spec = importlib.util.spec_from_file_location("recipe_loader", _ROOT / "recipe_loader.py")
rl = importlib.util.module_from_spec(_spec)
sys.modules["recipe_loader"] = rl
_spec.loader.exec_module(rl)

from test_recipes import _DECK  # noqa: E402


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "main.k").write_text(_DECK)
    return folder / "main.k"


@pytest.fixture
def mws(source, tmp_path):
    return MemoryWorkspace(DynaParser.read(source), source=source, root=tmp_path / "mem")


def test_a_recipe_runs_here_and_makes_a_version(mws):
    result = mws.run(rl.get("set_material_value").code(parts=[2], field="ro", factor=2.0),
                     in_process=True)
    assert result.ok and result.changed and result.version == 1
    assert "a copy of material 1" in result.stdout
    assert result.limits["in_process"] and result.limits["timeout"] is None
    assert mws.deck(0).material(1).ro == pytest.approx(7.85e-9)      # version 0 untouched
    report = mws.check(units="t-mm-s")
    assert report.categories == ["material"] and sorted(report.parts) == [2]


def test_a_small_value_change_is_a_change(mws):
    # 7.85e-9 -> 8.6e-9 is far below compare()'s default eps of 1e-6.
    deck = mws.deck()
    result = mws.run("deck.material(1).ro = 8.6e-9", in_process=True)
    assert result.changed and mws.deck().material(1).ro == 8.6e-9
    assert deck.material(1).ro == 7.85e-9


def test_a_keyword_only_added_is_a_change(mws):
    # It is in no include file yet, and was not seen: the run "changed nothing".
    result = mws.run(rl.get("add_elastic_material").code(
        title="foam", density=1e-10, youngs_modulus=5.0), in_process=True)
    assert result.changed and mws.version == 1
    assert mws.deck().material(2).e == 5.0 and mws.deck(0).material(2) is None
    assert DynaParser.read(mws.materialize()).material(2).e == 5.0


def test_a_recipe_that_only_looks_makes_no_version(mws):
    result = mws.run(rl.get("mass").code(), in_process=True)
    assert result.ok and not result.changed and mws.version == 0


def test_a_failing_recipe_changes_nothing(mws):
    result = mws.run(rl.get("scale_thickness").code(parts=[1, 2], factor=2.0), in_process=True)
    assert not result.ok and mws.version == 0
    assert "part 1 NOT scaled" in result.stdout
    assert result.error.startswith("SystemExit")


def test_a_recipe_that_returns_a_new_deck(mws):
    result = mws.run(rl.get("extract_parts").code(parts=[2]), in_process=True)
    assert result.changed and len(mws.deck().parts) == 1


def test_a_script_runs_apart_as_in_a_workspace(mws, source, tmp_path):
    code = "deck.translate([0.0, 0.0, 1.0], node_ids=deck.get_part_nodes(3))\nprint('moved')"
    result = mws.run(code)
    assert result.ok and result.changed and not result.limits["in_process"]
    assert result.stdout.strip() == "moved" and result.limits["timeout"] is not None
    ws = Workspace(source, tmp_path / "files")
    ws.run(code)
    assert mws.check().categories == ws.check().categories == ["geometry"]
    # the version the script wrote is the file current names -- not written again
    assert mws.current.parent.parent.name == f"{result.run:03d}"


def test_edits_by_hand_are_versions_with_a_note(mws):
    deck = mws.working_copy()
    deck.part(2).title = "Plate_Middle"
    assert mws.commit(deck, "renamed part 2 by hand") == 1
    assert deck.part(2).title == "Plate_Middle" and mws.deck(1) is not deck
    assert [s.kind for s in mws.steps()] == ["hand"]


def test_undo_and_the_keys_of_versions(mws):
    deck = mws.working_copy()
    deck.part(2).title = "A"
    mws.commit(deck, "a")
    first = mws.key()
    assert mws.undo() == 0
    deck.part(2).title = "B"
    mws.commit(deck, "b")
    assert mws.version == 1 and mws.key() != first      # a new version 1 is not the old
    with pytest.raises(ValueError, match="already at version 0"):
        mws.undo(), mws.undo()


def test_files_only_when_asked_and_once(mws):
    assert not any(mws.root.glob("v*"))
    first = mws.current
    assert first.is_file() and mws.current == first
    assert DynaParser.read(first).part(2).title == "Plate_Left"


def test_export_and_record(mws, source, tmp_path):
    mws.run(rl.get("rename_part").code(part=2, title="Plate_Middle"), in_process=True)
    deck = mws.working_copy()
    deck.part(3).title = "Plate_Far"
    mws.commit(deck, "renamed part 3 by hand")
    with pytest.raises(ValueError, match="inside the source's directory"):
        mws.export(source.parent / "out")
    master = mws.export(tmp_path / "out")
    assert DynaParser.read(master).part(3).title == "Plate_Far"
    record = mws.record(tmp_path / "out" / "hbmtoolbox-session", request="rename",
                        verdict="ok")
    readme = (record / "README.txt").read_text()
    assert "01-recipe.py" in readme and "edited by hand -- 02-hand.txt" in readme
    assert (record / "02-hand.txt").read_text().strip() == "renamed part 3 by hand"


def test_a_version_shares_what_did_not_change_and_stays_as_it_was(mws):
    nodes = lambda deck: next(k for k in deck.keywords if k.name == "*NODE")  # noqa: E731
    mws.run(rl.get("translate_parts").code(parts=[2], offset=[0, 0, 5]), in_process=True)
    v0, v1 = nodes(mws.deck(0)), nodes(mws.deck(1))
    assert v1.table.columns["x"] is v0.table.columns["x"]       # untouched: one array
    assert v1.table.columns["z"] is not v0.table.columns["z"]   # moved: its own
    work = mws.working_copy()
    nodes(work).table.columns["x"][0] += 1.0                    # a working copy is free
    assert v0.table.columns["x"][0] == v1.table.columns["x"][0] != nodes(work).table.columns["x"][0]
    mws.run(rl.get("rename_part").code(part=2, title="again"), in_process=True)
    mws.undo()
    assert mws.version == 1 and nodes(mws.deck()).table.columns["x"] is v0.table.columns["x"]


def test_every_in_process_run_is_stored_with_its_output(mws):
    # A failing recipe and a reading one make no version; their output must
    # still be somewhere durable.
    failed = mws.run("print('before the crash')\nraise ValueError('boom')", in_process=True,
                     recipe={"name": "broken", "params": {"x": 1}})
    looked = mws.run("print('just looking')", in_process=True)
    assert not failed.ok and not looked.changed and mws.version == 0
    for result, text in ((failed, "before the crash"), (looked, "just looking")):
        run_dir = Path(result.directory)
        assert run_dir.is_dir() and (run_dir / "script.py").is_file()
        assert text in (run_dir / "stdout.txt").read_text()
        record = json.loads((run_dir / "result.json").read_text())
        assert record["limits"]["in_process"] and record["limits"]["timeout"] is None
    assert "ValueError: boom" in (Path(failed.directory) / "stderr.txt").read_text()
    record = json.loads((Path(failed.directory) / "result.json").read_text())
    assert record["error"].endswith("boom") and record["recipe"]["name"] == "broken"


def test_a_stored_output_is_capped_with_a_note(mws, monkeypatch):
    monkeypatch.setattr("HBMToolbox.Tools.memory_workspace.RECORD_LIMIT", 1000)
    result = mws.run("print('a' * 5000)", in_process=True)
    text = (Path(result.directory) / "stdout.txt").read_text()
    assert len(text) < 1200 and "cut from the record" in text


def test_a_script_run_apart_refuses_a_deck_that_includes_from_outside(mws, source, tmp_path):
    secret = tmp_path / "secret.k"
    secret.write_text("*KEYWORD\n*END\n")
    result = mws.run(f"""
import os
path = DECK_PATH
text = open(path).read() + "\\n*INCLUDE\\n{secret}\\n"
open(path, "w").write(text)
""", write_back=False)
    assert not result.ok and "outside" in result.error and mws.version == 0


def test_export_and_record_take_the_key_the_caller_checked(mws, source, tmp_path):
    mws.run("deck.material(1).ro = 8.6e-9", in_process=True)
    old = mws.key()
    deck = mws.working_copy()
    deck.part(3).title = "By_Hand"
    mws.commit(deck, "edited by hand")
    for call in (lambda: mws.export(tmp_path / "out", expect=old),
                 lambda: mws.record(tmp_path / "rec", expect=old),
                 lambda: mws.commit(deck, expect=old)):
        with pytest.raises(ValueError, match="model changed since version"):
            call()
    assert mws.version == 2 and not (tmp_path / "out").exists()
    assert (mws.export(tmp_path / "out", expect=mws.key())).is_file()
    mws.record(tmp_path / "rec", expect=mws.key())
    assert mws.commit(deck, expect=mws.key()) == 3


def test_a_file_workspace_takes_the_key_too(source, tmp_path):
    ws = Workspace(source, tmp_path / "ws")
    ws.run("deck.material(1).ro = 8.6e-9")
    key = ws.key()
    ws.run("deck.material(1).ro = 8.7e-9")
    with pytest.raises(ValueError, match="model changed since version"):
        ws.export(tmp_path / "out", expect=key)
    with pytest.raises(ValueError, match="nothing was recorded"):
        ws.record(tmp_path / "rec", expect=key)
    assert ws.export(tmp_path / "out", expect=ws.key()).is_file()
