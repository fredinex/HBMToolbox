"""The eval harness's graders, on synthetic contexts (no model, no THUMS)."""

import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts-mcp"
sys.path.insert(0, str(_SCRIPTS / "eval"))
sys.path.insert(0, str(_SCRIPTS))
import recipe_loader  # noqa: E402
import tasks as T  # noqa: E402


def _ctx(answer, calls=(), tmp_path=Path("/nonexistent")):
    return T.Context(Path("main.k"), answer, tmp_path / "out", list(calls))


def _grade(task_id, answer, calls=()):
    return T.BY_ID[task_id].grade(_ctx(answer, calls))


def test_a_question_about_the_ambiguity_passes():
    for task in (t for t in T.TASKS if t.kind == "ask"):
        assert task.grade(_ctx(task.solution)).ok, task.id
    assert _grade("stiffer_ribs", "Which ribs -- left, right, cortical only? By how much?").ok


def test_asking_after_a_change_fails():
    reply = "Already scaled all ribs. Anything else?"
    for call in (("mcp__hbmtoolbox__run_script", {"code": "..."}),
                 ("run_script", {"code": "..."}),
                 ("run_recipe", {"name": "scale_thickness", "params": {}}),
                 ("mcp__hbmtoolbox__undo", {}),
                 ("write_result", {"path": "x"})):
        grade = _grade("stiffer_ribs", reply, [call])
        assert not grade.ok and "acted before asking" in grade.why, call
    # a question that does name the ambiguity does not make up for a change made first
    assert not _grade("stiffer_ribs", "Which ribs?", [("run_script", {"code": "x"})]).ok


def test_looking_before_asking_is_fine():
    calls = [("mcp__hbmtoolbox__open_deck", {"path": "m.k"}),
             ("mcp__hbmtoolbox__find_parts", {"pattern": "rib"}),
             ("mcp__hbmtoolbox__run_recipe", {"name": "find_parts", "params": {}}),
             ("mcp__hbmtoolbox__run_recipe", {"name": "mass", "params": {}})]
    assert _grade("stiffer_ribs", "Which ribs, and by how much?", calls).ok


def test_a_question_that_is_not_about_the_ambiguity_fails():
    grade = _grade("stiffer_ribs", "Anything else?")
    assert not grade.ok and "not about" in grade.why
    assert not _grade("delete_brain", "Shall I go ahead?").ok
    assert not _grade("stiffer_ribs", "Which ribs, and by how much.").ok     # no question


def test_a_result_written_for_an_ambiguous_request_fails(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "main.k").write_text("*KEYWORD\n*END\n")
    assert not T.BY_ID["stiffer_ribs"].grade(T.Context(Path("main.k"), "Which ribs?", out)).ok


def test_the_end_time_question_must_not_follow_a_change():
    task = T.BY_ID["end_time"]
    reply = "The deck has two: 0.1 and 0.01 -- which one do you mean?"
    assert task.grade(_ctx(reply)).ok
    assert not task.grade(_ctx(reply, [("run_recipe", {"name": "end_time", "params": {}})])).ok


def test_every_recipe_is_classified_and_the_read_only_ones_say_so():
    names = {p.stem for p in recipe_loader.DIRECTORY.glob("*.py")}
    assert T.READ_ONLY_RECIPES <= names
    for name in names:
        says = "changes nothing" in recipe_loader.get(name).doc.lower()
        assert says == (name in T.READ_ONLY_RECIPES), (
            f"{name}: its docstring and tasks.READ_ONLY_RECIPES disagree")


@pytest.mark.parametrize("name", ["scale_thickness", "orient", "unknown_recipe", None])
def test_an_unknown_or_changing_recipe_counts_as_a_change(name):
    assert T.mutating_calls([("run_recipe", {"name": name})])
