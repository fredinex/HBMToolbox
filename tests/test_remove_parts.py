"""Deck.remove_parts -- a part, and what belonged to it alone."""

from __future__ import annotations

from HBMToolbox.DynaParser import read_string

_DECK = """*KEYWORD
*SECTION_SHELL
         2         2
       2.0       2.0       2.0       2.0
*SECTION_SHELL
         3         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*MAT_ELASTIC
         2   7.85e-9  210000.0       0.3
*PART
a
         2         2         1
*PART
b
         3         3         2
*SET_PART_LIST
         7
         2         3
*NODE
       6            10.0             0.0            10.0
       7            10.0            10.0            10.0
      11            20.0             0.0            10.0
      12            20.0            10.0            10.0
      21            30.0             0.0            10.0
      22            30.0            10.0            10.0
*ELEMENT_SHELL
       1       2       6      11      12       7
       2       3      11      21      22      12
*END
"""


def test_the_part_and_what_only_it_used_go():
    deck = read_string(_DECK)
    report = deck.remove_parts([3])
    assert report.complete and report.parts == [3]
    assert (report.elements, report.nodes, report.set_members) == (1, 2, 1)
    assert sorted(report.cards) == ["*MAT_ELASTIC 2", "*SECTION_SHELL 3"]
    assert deck.part(3) is None and deck.part(2) is not None
    assert sorted(deck.get_nodes()) == [6, 7, 11, 12]          # 11, 12 are shared
    assert deck.filter("*SET_PART_LIST")[0].ids.tolist() == [2]
    assert not deck.validate().dangling


def test_what_names_the_part_directly_is_kept_and_reported():
    text = _DECK.replace("*END", "*CONSTRAINED_EXTRA_NODES_NODE\n         3        21\n*END")
    deck = read_string(text)
    report = deck.remove_parts([3, 99])
    assert report.missing == [99]
    assert not report.complete and report.remaining
    assert "*CONSTRAINED_EXTRA_NODES_NODE" in report.summary()
    assert 21 in deck.get_nodes()                               # still referenced


def test_a_shared_section_stays():
    deck = read_string(_DECK.replace("         3         3         2",
                                     "         3         2         1"))
    report = deck.remove_parts([3])
    assert report.cards == [] and deck.shell_section(2) is not None


def test_duplicate_ids_remove_once_and_parts_are_looked_up_before_any_removal():
    deck = read_string(_DECK)
    events = []
    part, remove = deck.part, deck.remove
    deck.part = lambda pid: events.append("part") or part(pid)
    deck.remove = lambda kw: events.append("remove") or remove(kw)
    report = deck.remove_parts([2, 3, 2, 3])
    # One lookup per id, all before the first removal (each removal drops the
    # part index, so a later lookup would rebuild it).
    assert events.index("remove") == events.count("part") == 2
    assert report.parts == [2, 3] and report.missing == []
    assert part(2) is None and part(3) is None
