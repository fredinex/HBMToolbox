"""Tools.history: undo, redo, taking one change back, and what is on disk."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read, read_string
from HBMToolbox.Tools import DeckHistory
from HBMToolbox.Tools import history as history_module

DECK = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
*ELEMENT_SHELL
       1       1       1       2       3       4
*PART
plate
         1         1         1
*SECTION_SHELL
         1         2
       1.0       1.0       1.0       1.0
*MAT_ELASTIC
         1   7.8e-9  210000.       0.3
*END
"""


def _move(deck, node: int, x: float) -> None:
    deck.geometry.overlay(np.array([node]), np.array([[x, 0.0, 5.0]]))


def _x(deck, node: int) -> float:
    return float(deck.geometry.coordinates_of(np.array([node]))[0, 0])


def test_undo_and_redo_go_back_and_forth_and_leave_the_edited_deck_alone() -> None:
    deck = read_string(DECK)
    history = DeckHistory(deck)
    assert history.commit(deck, "nothing") is None and history.undo_title is None
    _move(deck, 2, 11.0)
    step = history.commit(deck, "Move node 2")
    assert step.changes.kinds == {"node"}
    back = history.undo()
    assert _x(back, 2) == 10.0 and _x(deck, 2) == 11.0
    assert (history.undo_title, history.redo_title) == (None, "Move node 2")
    _move(back, 2, 99.0)                                  # its own deck, writable
    assert _x(history.redo(), 2) == 11.0
    history.undo()
    _move(back, 3, 1.0)
    history.commit(back, "Something else")
    assert history.redo_title is None
    with pytest.raises(ValueError, match="nothing to redo"):
        history.redo()


def test_one_change_is_taken_back_and_the_later_ones_stay() -> None:
    deck = read_string(DECK)
    history = DeckHistory(deck)
    _move(deck, 2, 11.0)
    moved = history.commit(deck, "Move node 2")
    _move(deck, 3, 12.0)
    history.commit(deck, "Move node 3")
    deck.material(1)["e"] = 70000.0
    stiff = history.commit(deck, "Change E")
    deck.material(1)["pr"] = 0.4
    history.commit(deck, "Change nu")
    back, kept = history.without(moved)
    assert (_x(back, 2), _x(back, 3), kept) == (10.0, 12.0, [])
    back, kept = history.without(stiff)
    assert (back.material(1)["e"], back.material(1)["pr"], kept) == (210000.0, 0.4, [])
    assert _x(back, 2) == 11.0 and len(history.done) == 4


def test_what_a_later_change_wrote_over_is_kept_and_named() -> None:
    deck = read_string(DECK)
    history = DeckHistory(deck)
    deck.material(1)["e"] = 70000.0
    first = history.commit(deck, "E once")
    deck.material(1)["e"] = 80000.0
    history.commit(deck, "E twice")
    back, kept = history.without(first)
    assert back.material(1)["e"] == 80000.0 and kept == ["*MAT_ELASTIC 1"]


def test_added_and_removed_keywords_go_and_come_back() -> None:
    deck = read_string(DECK)
    history = DeckHistory(deck)
    deck.add_part(2, "new", secid=1, mid=1)
    added = history.commit(deck, "Add part 2")
    deck.remove(deck.material(1))
    removed = history.commit(deck, "Delete material 1")
    _move(deck, 2, 11.0)
    history.commit(deck, "Move node 2")
    back, kept = history.without(added)
    assert back.part(2) is None and back.part(1) is not None and kept == []
    back, kept = history.without(removed)
    assert back.material(1)["e"] == 210000.0 and kept == [] and _x(back, 2) == 11.0
    deck.part(2).title = "renamed"
    history.commit(deck, "Rename part 2")
    back, kept = history.without(added)
    assert back.part(2) is not None and kept == ["*PART 2"]


def test_the_files_on_disk_are_followed_past_a_save(tmp_path) -> None:
    (tmp_path / "mesh.k").write_text(DECK)
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nmesh.k\n*CONTROL_TERMINATION\n"
                                     "      10.0\n*END\n")
    deck = read(tmp_path / "main.k")
    history = DeckHistory(deck)
    assert history.unsaved() == set()
    _move(deck, 2, 11.0)
    history.commit(deck, "Move node 2")
    assert history.unsaved() == {"mesh.k"}
    history.saved()
    assert history.unsaved() == set()
    back = history.undo()
    assert history.unsaved() == {"mesh.k"}                # the disk has the moved node
    assert all(kw.source_include in list(back.includes) for kw in back.keywords)
    history.redo()
    assert history.unsaved() == set()
    assert DeckHistory(deck, saved=False).unsaved() == {"mesh.k", "main.k"}


def test_a_removed_keyword_returns_to_its_file(tmp_path) -> None:
    (tmp_path / "mesh.k").write_text(DECK)
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nmesh.k\n*END\n")
    deck = read(tmp_path / "main.k")
    history = DeckHistory(deck)
    deck.remove(deck.material(1))
    gone = history.commit(deck, "Delete material 1")
    _move(deck, 2, 11.0)
    history.commit(deck, "Move node 2")
    back, _ = history.without(gone)
    assert back.material(1).source_include.filename == "mesh.k"
    assert "*MAT_ELASTIC" in back.write_string()


def test_the_oldest_changes_go_when_the_limit_is_reached() -> None:
    deck = read_string(DECK)
    history = DeckHistory(deck, limit=40)                 # a step that moves x: 4 x 8 bytes
    for k in range(4):
        _move(deck, 2, 20.0 + k)
        assert history.commit(deck, f"Move {k}").bytes > 0
    assert history.dropped == 3 and [s.title for s in history.done] == ["Move 3"]
    assert _x(history.undo(), 2) == 22.0


@pytest.mark.parametrize("seed", range(6))
def test_any_order_of_steps_comes_all_the_way_back(seed) -> None:
    """Random edits, undos and redos: every state is the one recorded for it."""
    rng = np.random.default_rng(seed)
    deck = read_string(DECK)
    history = DeckHistory(deck)
    texts, at = [deck.write_string()], 0
    for n in range(30):
        what = rng.integers(5)
        if what == 3 and at:
            deck, at = history.undo(), at - 1
        elif what == 4 and at < len(texts) - 1:
            deck, at = history.redo(), at + 1
        else:
            if what == 0:
                _move(deck, int(rng.integers(1, 5)), float(n))
            elif what == 1:
                deck.part(1).title = f"plate {n}"
            else:
                deck.add_part(100 + n, f"p{n}", secid=1, mid=1)
            assert history.commit(deck, str(n)) is not None
            texts[at + 1:] = [deck.write_string()]
            at += 1
        assert deck.write_string() == texts[at]
    while at:
        deck, at = history.undo(), at - 1
    assert deck.write_string() == texts[0] and history_module.LIMIT > history.bytes


def test_a_new_file_does_not_make_the_step_a_second_copy_of_the_deck(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.includes import IncludeFile

    (tmp_path / "mesh.k").write_text(DECK)
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nmesh.k\n*END\n")
    deck = read(tmp_path / "main.k")
    history = DeckHistory(deck)
    deck.includes.add(IncludeFile(filename="more.k", parent=deck.includes.master,
                                  keywords=[], is_master=False))
    step = history.commit(deck, "Add a file")
    assert step.bytes == 0 and not step.changes.aligned
    assert history.unsaved() >= {"more.k"}
