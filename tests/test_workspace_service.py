"""WorkspaceService: a MemoryWorkspace answered with plain dicts, recipes by name."""

from __future__ import annotations

import json

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.workspace_service import ReportView, WorkspaceService

from test_memory_workspace import rl  # noqa: F401 -- the loader, registered once
from test_recipes import _DECK


@pytest.fixture
def service(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "main.k").write_text(_DECK)
    svc = WorkspaceService(lambda name, params: rl.get(name).code(**params))
    svc.open(DynaParser.read(folder / "main.k"), source=str(folder / "main.k"),
             root=str(tmp_path / "mem"), units="t-mm-s")
    return svc


def test_answers_are_plain_json(service):
    for name, args in (("ws_status", {}), ("ws_summary", {}),
                       ("ws_recipe", {"name": "rename_part",
                                      "params": {"part": 2, "title": "X"}}),
                       ("ws_check", {"units": "t-mm-s"}), ("ws_materialize", {}),
                       ("ws_undo", {})):
        json.dumps(service.command(name, args))


def test_a_recipe_by_name_and_its_check(service):
    answer = service.command("ws_recipe", {"name": "set_material_value",
                                           "params": {"parts": [2], "field": "ro",
                                                      "factor": 2.0}})
    assert answer["ok"] and answer["changed"] and answer["version"] == 1
    report = ReportView(service.command("ws_check", {"units": "t-mm-s"}))
    assert report.ok and report.complete and sorted(report.parts) == [2]
    assert "material" in report.summary() and "check" not in report.text(full=True)[:0]


def test_no_code_over_the_wire(service):
    with pytest.raises(ValueError, match="unknown workspace command"):
        service.command("ws_run", {"code": "import os"})
    with pytest.raises(KeyError, match="no recipe"):
        service.command("ws_recipe", {"name": "../../evil", "params": {}})


def test_a_script_run_elsewhere_comes_back_as_a_file(service, tmp_path):
    from HBMToolbox.Tools.memory_workspace import _write

    deck = DynaParser.read(service.command("ws_materialize", {})["path"])
    deck.part(3).title = "Plate_Far"
    master = _write(deck, tmp_path / "run" / "deck", "main.k")
    status = service.command("ws_commit_file", {"path": str(master), "code": "...",
                                                "stdout": "renamed"})
    assert status["version"] == 1 and status["steps"] == ["script"]
    assert service.command("ws_materialize", {})["path"] == str(master)   # not written again


# -- expect: a verdict or a result belongs to the version it was made on ----------------

def _hand_edit(service, title="By_Hand"):
    """What a viewer's flush does: the user's edit becomes the next version."""
    deck = service.workspace.working_copy()
    deck.part(3).title = title
    service.workspace.commit(deck, "edited by hand")


def test_answers_name_the_version_they_concern(service):
    key0 = service.command("ws_materialize", {})["key"]
    assert service.command("ws_status", {})["key"] == key0
    recipe = service.command("ws_recipe", {"name": "rename_part",
                                           "params": {"part": 2, "title": "X"}})
    assert recipe["version"] == 1 and recipe["key"] != key0
    checked = service.command("ws_check", {"units": "t-mm-s"})
    assert (checked["version"], checked["key"]) == (1, recipe["key"])
    assert ReportView(checked).key == recipe["key"]
    made = service.command("ws_materialize", {})
    assert (made["version"], made["key"]) == (1, recipe["key"])
    assert service.command("ws_materialize", {"version": 0})["key"] == key0
    undone = service.command("ws_undo", {})
    assert (undone["version"], undone["key"]) == (0, key0)


def test_export_and_record_refuse_a_version_that_was_not_the_checked_one(service, tmp_path):
    service.command("ws_recipe", {"name": "rename_part", "params": {"part": 2, "title": "X"}})
    checked = service.command("ws_check", {"units": "t-mm-s"})["key"]
    _hand_edit(service)                         # between the check and the export
    with pytest.raises(ValueError, match="model changed since version.*nothing was exported"):
        service.command("ws_export", {"target": str(tmp_path / "out"), "expect": checked})
    with pytest.raises(ValueError, match="nothing was recorded"):
        service.command("ws_record", {"directory": str(tmp_path / "rec"), "expect": checked})
    assert not (tmp_path / "out").exists() and not (tmp_path / "rec").exists()
    # the current version, named, goes
    now = service.command("ws_status", {})
    answer = service.command("ws_export", {"target": str(tmp_path / "out"), "expect": now["key"]})
    assert (answer["version"], answer["key"]) == (now["version"], now["key"])
    assert service.command("ws_record", {"directory": str(tmp_path / "rec"),
                                         "expect": now["key"]})["key"] == now["key"]
    # no expect: as before
    service.command("ws_export", {"target": str(tmp_path / "out2")})


def test_commit_file_refuses_a_result_made_on_an_older_version(service, tmp_path):
    from HBMToolbox.Tools.memory_workspace import _write

    made = service.command("ws_materialize", {})
    deck = DynaParser.read(made["path"])
    deck.part(2).title = "Script"
    master = _write(deck, tmp_path / "run" / "deck", "main.k")
    _hand_edit(service)                         # while the script ran
    before = service.command("ws_status", {})
    with pytest.raises(ValueError, match="model changed since version.*nothing was committed"):
        service.command("ws_commit_file", {"path": str(master), "expect": made["key"]})
    assert service.command("ws_status", {}) == before        # versions unchanged
    # with the matching key it goes
    answer = service.command("ws_commit_file", {"path": str(master), "expect": before["key"]})
    assert answer["version"] == before["version"] + 1
