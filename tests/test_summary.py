"""HBMToolbox.Tools.summarize -- a bounded page about a deck."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from HBMToolbox.DynaParser import read, read_string
from HBMToolbox.Tools import DeckSummary, summarize

_DECK = """*KEYWORD
*PARAMETER
R   thick       1.5
*CONTROL_TERMINATION
     120.0
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0             5.0             0.0
       4             0.0             5.0            -2.0
*ELEMENT_SHELL
       1       1       1       2       3       4
       2       1       1       2       3       4
       3       2       1       2       3       4
       4      99       1       2       3       4
*PART
big
         1         1         1
*PART
small
         2         1         1
*PART
empty
         3         1         1
*SECTION_SHELL_TITLE
shell sec
         1         2
       1.0       1.0       1.0       1.0
*MAT_ELASTIC_TITLE
steel
         1    7.8e-6     210.0       0.3
*END
"""


def test_counts_and_the_part_table_largest_first() -> None:
    s = summarize(read_string(_DECK))
    assert s.nodes == 4 and s.element_count == 4
    assert s.elements == {"*ELEMENT_SHELL": 4}
    assert s.parts_total == 3
    assert [row.pid for row in s.parts] == [1, 2, 3]        # by element count
    big = s.parts[0]
    assert (big.title, big.elements, big.element_types) == ("big", 2, ("*ELEMENT_SHELL",))
    # the _TITLE option is how a card is presented, not what kind it is
    assert (big.section, big.material) == ("*SECTION_SHELL", "*MAT_ELASTIC")
    assert s.materials == {"*MAT_ELASTIC": 1}


def test_what_a_count_alone_would_hide_is_reported() -> None:
    s = summarize(read_string(_DECK))
    assert s.parts_without_elements == 1                    # part 3
    assert s.undefined_part_ids == [99] and s.undefined_part_elements == 1
    text = s.text()
    assert "parts without elements: 1" in text
    assert "elements in undefined parts: 1 (part id(s) 99)" in text


def test_a_cut_list_says_how_long_it_was() -> None:
    s = summarize(read_string(_DECK), top=1)
    assert len(s.parts) == 1 and s.parts_total == 3
    assert "parts, largest first: 1 of 3 shown" in s.text()


def test_values_are_in_by_default_and_out_on_request() -> None:
    with_values = summarize(read_string(_DECK))
    assert with_values.termination_time == 120.0
    assert with_values.parameter_values == {"thick": 1.5}
    assert with_values.bounding_box == ((0.0, 0.0, -2.0), (10.0, 5.0, 0.0))

    names_only = summarize(read_string(_DECK), values=False)
    assert names_only.parameters == ["thick"]               # the name stays
    assert names_only.parameter_values == {}
    assert names_only.termination_time is None and names_only.bounding_box is None
    text = names_only.text()
    assert "values left out" in text and "120" not in text and "1.5" not in text


def test_to_dict_is_plain_data() -> None:
    data = summarize(read_string(_DECK)).to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["parts"][0]["element_types"] == ["*ELEMENT_SHELL"]
    assert data["bounding_box"] == [[0.0, 0.0, -2.0], [10.0, 5.0, 0.0]]


def test_include_files_and_a_missing_one(tmp_path: Path) -> None:
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE\npart.k\n*INCLUDE\nnowhere.k\n*END\n", encoding="utf-8")
    s = summarize(read(tmp_path / "main.k"))      # the miss is logged, not raised
    assert s.source == "main.k" and s.files_total == 2 and s.nodes == 1
    assert s.unresolved_includes == [("nowhere.k", "main.k")]
    assert "not found: 1 include(s)" in s.text()


def test_an_empty_deck_summarises_to_nothing_much() -> None:
    s = summarize(read_string("*KEYWORD\n*END\n"))
    assert isinstance(s, DeckSummary)
    assert s.nodes == 0 and s.parts_total == 0 and s.bounding_box is None
    assert s.text().startswith("deck: ")


def test_bad_arguments() -> None:
    with pytest.raises(TypeError):
        summarize("main.k")
    with pytest.raises(ValueError):
        summarize(read_string(_DECK), top=0)
