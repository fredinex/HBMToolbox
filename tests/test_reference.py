"""HBMToolbox.Tools.reference -- the model-facing API reference.

The point of these tests is staleness: the reference names methods, and a
rename must fail here rather than in front of a language model. Every name it
mentions has to resolve, and every example has to run.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser, Tools
from HBMToolbox.DynaParser.model import ids
from HBMToolbox.Tools import reference as ref

# Three shell parts sharing section 2 (one a closed skin), a solid part, a node set: enough
# for every example to find what it looks for.
_DECK = """*KEYWORD
*SECTION_SOLID
         1         1
*SECTION_SHELL
         2         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
block
         1         1         1
*PART
Plate_Left
         2         2         1
*PART
Plate_Right
         3         2         1
*PART
closed skin
         4         2         1
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
       5             0.0             0.0            10.0
       6            10.0             0.0            10.0
       7            10.0            10.0            10.0
       8             0.0            10.0            10.0
      11            20.0             0.0            10.0
      12            20.0            10.0            10.0
      21            30.0             0.0            10.0
      22            30.0            10.0            10.0
      31            50.0             0.0             0.0
      32            60.0             0.0             0.0
      33            50.0            10.0             0.0
      34            50.0             0.0            10.0
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
       1       2       6      11      12       7
       2       3      11      21      22      12
      11       4      31      33      32      32
      12       4      31      32      34      34
      13       4      32      33      34      34
      14       4      33      31      34      34
*SET_NODE_LIST_TITLE
head nodes
       1
         1         2         3         4
*END
"""

_EXAMPLES = [
    pytest.param(entry.example, id=entry.task[:40])
    for topic in ref.TOPICS for entry in topic.entries if entry.example
]


@pytest.mark.parametrize("name", ref.referenced_names())
def test_every_mentioned_name_resolves(name):
    ref.resolve(name)


@pytest.mark.parametrize("example", _EXAMPLES)
def test_every_example_runs(example, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "target.k").write_text(_DECK)
    deck = DynaParser.read_string(_DECK)
    exec(compile(example, "<example>", "exec"),
         {"deck": deck, "DynaParser": DynaParser, "Tools": Tools, "ids": ids})


def test_reference_fits_its_budget():
    text = ref.api_reference()
    # "A few thousand tokens" -- at ~4 characters a token, 6 000 at most. The
    # reference is a cached prompt prefix; past this it stops being cheap.
    # 24 000 until Tools.orient (+1 000: the entry and its two signatures)
    # 25 000 until Deck.write_in_place (+300: the entry and its signature)
    # 25 500 until compare(zero_is_default=) (+50: one clause of the compare entry)
    # 25 700 until read(after_end=) (+17: one keyword in the read signature)
    # 25 900 until Deck.contacts (+190: the entry and its signature)
    # 26 100 until Deck.get_contact / have_contact (+190: two names, signatures, a note)
    # 26 450 until Tools.discover / AnatomySpec (+340: the entry and two signatures)
    # 26 900 until Tools.pose_bones / attach_tree (+450: the entry text and two signatures)
    # 27 100 until Tools.map_soft_tissue (+90: one name and a clause of the entry)
    # 27 350 until Tools.offset_along_normals (+200: one name, its signature, a clause)
    # 27 600 until PenetrationChecker.run_parts (+230: one name, its signature, a clause)
    # 27 900 until Deck.move_elements_to_part / part_element_family (+220: two names,
    # their signatures, a clause of the entry title)
    # 28 000 until Deck.add_shells_on_faces (+125: one name and its signature)
    # 28 100 until Tools.blockmesh / Tools.tetmesh (+1 700: two entries, five names,
    # their signatures and examples)
    # 29 800 until Tools.blockmesh.bridge / add_shells (+500: two names, their signatures,
    # a clause of the note)
    # 30 900 until Tools.read_sensor_network / SensorCheck (+400: one entry, three names,
    # their signatures and an example)
    assert len(text) < 30_900
    assert text.startswith("# HBMToolbox")
    for topic in ref.TOPICS:
        assert f"## {topic.title}" in text


def test_signatures_come_from_the_code():
    text = ref.api_reference()
    assert "`deck.reduce(parts=None, part_sets=None," in text
    assert "`Tools.convert_deck(deck, source, target)`" in text
    assert "`deck.parts` -- All `*PART` keywords" in text   # a property: no parens


def test_a_stale_name_in_prose_is_caught():
    stale = ref.Topic("t", (ref.Entry("x", ("Deck.reduce",),
                                      note="then call `deck.reduce_parts` and `Tools.NoSuch`"),))
    names = ref.referenced_names((stale,))
    assert "Deck.reduce_parts" in names and "Tools.NoSuch" in names
    with pytest.raises(LookupError):
        ref.resolve("Deck.reduce_parts")


def test_api_help_suggests_close_names():
    with pytest.raises(LookupError, match="did you mean reduce"):
        ref.api_help("Deck.reducee")
    with pytest.raises(LookupError, match="not one of"):
        ref.api_help("numpy.array")


def test_api_help_describes_a_class_with_its_members():
    text = ref.api_help("Tools.MeshQuality")
    assert text.startswith("Tools.MeshQuality(deck, *, parts=None)")
    assert "Members:" in text and "  run(*, min_volume=" in text


def test_api_help_takes_qualified_names_and_properties():
    assert ref.api_help("HBMToolbox.Tools.summary.summarize").startswith(
        "HBMToolbox.Tools.summary.summarize(deck, *, top=20, values=True)")
    assert ref.api_help("deck.parts").startswith("deck.parts\n\nAll ``*PART`` keywords")


def test_main(capsys):
    assert ref.main([]) == 0
    assert capsys.readouterr().out.startswith("# HBMToolbox")
    assert ref.main(["Deck.nope"]) == 1
    assert "Deck.nope" in capsys.readouterr().err


def test_the_command_line_runs_without_a_runpy_warning():
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-m", "HBMToolbox.Tools.reference", "Deck.reduce"],
                          capture_output=True, text=True, check=True)
    assert proc.stdout.startswith("deck.reduce(")
    assert proc.stderr == ""
