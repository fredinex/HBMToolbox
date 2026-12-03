"""A deepcopy of a whole deck is a deck of its own (snapshots, undo, MemoryWorkspace)."""

from __future__ import annotations

import copy

from HBMToolbox import DynaParser

_MAIN = """*KEYWORD
*INCLUDE
parts.k
*CONTROL_TERMINATION
       0.1
*END
"""

_PARTS = """*KEYWORD
*SECTION_SHELL
         1         2
       1.0       1.0       1.0       1.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
plate
         1         1         1
*PART
other
         2         1         1
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*ELEMENT_SHELL
       1       1       1       2       3       4
*END
"""


def _deck(tmp_path):
    (tmp_path / "main.k").write_text(_MAIN)
    (tmp_path / "parts.k").write_text(_PARTS)
    return DynaParser.read(tmp_path / "main.k")


def test_the_copys_keywords_belong_to_the_copys_files(tmp_path):
    deck = _deck(tmp_path)
    twin = copy.deepcopy(deck)
    files = {id(f) for f in twin.includes}
    assert all(id(kw.source_include) in files for kw in twin.keywords
               if kw.source_include is not None)
    assert not any(id(kw.source_include) in {id(f) for f in deck.includes}
                   for kw in twin.keywords)


def test_the_copy_edits_like_a_deck_and_leaves_the_original(tmp_path):
    deck = _deck(tmp_path)
    twin = copy.deepcopy(deck)
    twin.remove(twin.part(2))                       # the id-keyed index names the copy's
    twin.material(1).ro = 1e-9
    twin.translate([0.0, 0.0, 5.0])
    assert twin.part(2) is None and deck.part(2) is not None
    assert deck.material(1).ro == 7.85e-9
    assert deck.get_nodes()[1][2] == 0.0 and twin.get_nodes()[1][2] == 5.0
    twin.write_structured(tmp_path / "out")
    back = DynaParser.read(tmp_path / "out" / "main.k")
    assert back.part(2) is None and back.material(1).ro == 1e-9
    assert "*PART" not in (tmp_path / "out" / "main.k").read_text()   # parts stay in parts.k


def test_a_keyword_copied_alone_still_shares_its_file(tmp_path):
    deck = _deck(tmp_path)
    part = deck.part(1)
    assert copy.deepcopy(part).source_include is part.source_include
