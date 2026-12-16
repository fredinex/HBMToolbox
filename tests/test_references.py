"""find_references (DynaParser.model.ids) and Tools.part_references."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids
from HBMToolbox.Tools import part_references

_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*SECTION_SOLID\n        13         1\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\nrib cortical\n         3        12         7\n"
    "*PART\nrib trabecular\n         5        13         7\n"
    "*PART\nother\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             0.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "       6             3.0             0.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      20       3       2       5       3       4\n"
    "*ELEMENT_SOLID\n"
    "      10       5       1       2       3       4       1       2       3       4\n"
    "*ELEMENT_SHELL\n     200       9       5       6       6       5\n"
    "*SET_PART_LIST\n       100\n         3         5\n"
    "*SET_SHELL_LIST\n       200\n        10        20\n"
    "*SET_SOLID\n       201\n        10\n"
    "*SET_NODE_LIST\n       300\n         1         2\n"
    "*SET_NODE_GENERATE\n       301\n         4         6\n"
    "*SET_NODE_LIST\n       302\n         6\n"
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID\n         1contact on rib\n"
    "         3         0         3         0\n"
    "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n         2on the set\n"
    "       100                   2\n"
    "*BOUNDARY_SPC_SET\n       300         0         1         1         1\n"
    "*BOUNDARY_SPC_SET\n       302         0         1         1         1\n"
    "*DAMPING_PART_STIFFNESS\n         3       0.1\n"
    "*CONSTRAINED_RIGID_BODIES\n         5         3\n"
    "*END\n"
)


def _deck():
    return DynaParser.read_string(_MODEL)


def test_find_references_names_each_place():
    found = ids.find_references(_deck().keywords, ids.PART, [3])
    lines = sorted(str(r) for r in found.references)
    assert lines == sorted([
        "*ELEMENT_SHELL column 'pid': 3 (2x)",
        "*SET_PART_LIST 100 ids: 3",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID 'contact on rib' field 'surfa': 3",
        "*DAMPING_PART_STIFFNESS 3 field 'pid': 3",
        "*CONSTRAINED_RIGID_BODIES field 'pidc': 3",
    ])
    assert found.complete
    assert "5 place(s) hold part id(s) of 1 asked for" == found.summary()


def test_find_references_defines_only_on_request():
    deck = _deck()
    assert not any(r.keyword.name == "*PART"
                   for r in ids.find_references(deck.keywords, ids.PART, [3]).references)
    both = ids.find_references(deck.keywords, ids.PART, [3], roles=(ids.DEFINES, ids.REFERENCES))
    assert [r.owner for r in both.references if r.role == ids.DEFINES] == ["*PART 3 'rib cortical'"]


def test_find_references_reads_generated_ranges():
    found = ids.find_references(_deck().keywords, ids.NODE, [5])
    assert "*SET_NODE_GENERATE 301 ranges: 5" in {str(r) for r in found.references}


def test_part_references_groups_everything():
    refs = part_references(_deck(), [3, 5, 77])
    assert refs.parts == [3, 5] and refs.missing == [77]
    assert dict(refs.mesh) == {"*ELEMENT_SHELL": 2, "*ELEMENT_SOLID": 1}
    assert sorted(r.owner for r in refs.sets) == [
        "*SET_NODE_GENERATE 301", "*SET_NODE_LIST 300", "*SET_PART_LIST 100",
        "*SET_SHELL_LIST 200", "*SET_SOLID 201"]
    assert sorted(r.owner for r in refs.direct) == [
        "*CONSTRAINED_RIGID_BODIES", "*CONSTRAINED_RIGID_BODIES",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID 'contact on rib'",
        "*DAMPING_PART_STIFFNESS 3"]
    via = {str(r) for r in refs.via_sets}
    assert "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID 'on the set' field 'surfa': 100" in via
    assert any(r.startswith("*BOUNDARY_SPC_SET") and r.endswith(": 300") for r in via)
    assert refs.complete and refs.ok
    assert refs.summary().endswith("not in the deck: 77")


def test_a_neighbours_node_set_is_not_ours():
    # Node 6 belongs to part 9 only: set 302 and its boundary are not listed.
    refs = part_references(_deck(), [3, 5])
    assert "*SET_NODE_LIST 302" not in {r.owner for r in refs.sets}
    assert not any(r.endswith(": 302") for r in map(str, refs.via_sets))


def test_element_ids_are_per_type():
    # shell 10 and solid 10 coexist; set 201 (solids) holds part 5's solid,
    # set 200 (shells) part 3's shells -- neither is matched by the other type.
    only_shells = part_references(_deck(), [3])
    assert {r.owner for r in only_shells.sets} >= {"*SET_SHELL_LIST 200"}
    assert "*SET_SOLID 201" not in {r.owner for r in only_shells.sets}


def test_unparsed_keywords_are_a_gap():
    deck = DynaParser.read_string(_MODEL.replace(
        "*END\n", "*SET_PART_LIST_GENERATE\n       400\n         1         4\n*END\n"))
    refs = part_references(deck, [3])
    assert not refs.complete
    assert "*SET_PART_LIST_GENERATE: not parsed (kept verbatim)" in refs.text()


# -- unreferenced ---------------------------------------------------------------

_UNUSED = """*KEYWORD
*PART
skin
         1         1         7         0         3
*SECTION_SHELL
         1
       1.0
*SECTION_SHELL
         2
       1.0
*MAT_PIECEWISE_LINEAR_PLASTICITY
         7    7.8e-9     210.0       0.3     0.2       0.0       0.0       0.0
       0.0       0.0       100         0
*HOURGLASS
         3         4
*HOURGLASS
         9         4
*DEFINE_TABLE
       100
                 0.0
                 1.0
*DEFINE_CURVE
       101
                 0.0                 0.0
                 1.0                 1.0
*DEFINE_CURVE
       102
                 0.0                 0.0
                 1.0                 1.0
*DEFINE_CURVE
       200
                 0.0                 0.0
*SET_NODE_LIST
        50
         1
*SET_NODE_LIST_GENERATE
        60
         5         6
*PART
unused part
         4         1         7
*ELEMENT_SHELL
       1       1       1       2       3       4
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             2.0             0.0             0.0
       6             3.0             0.0             0.0
       7             4.0             0.0             0.0
*END
"""


def test_unreferenced_lists_the_definitions_nothing_names():
    deck = DynaParser.read_string(_UNUSED)
    found = ids.unreferenced(deck.keywords)
    assert sorted(found[ids.SECTION].ids) == [2]
    assert sorted(found[ids.HOURGLASS].ids) == [9]
    assert sorted(found[ids.CURVE].ids) == [200]          # the table's curves are its own
    assert sorted(found[ids.NODE_SET].ids) == [50, 60]
    assert sorted(found[ids.PART].ids) == [4]
    assert found[ids.MATERIAL].ids == {} and found[ids.MATERIAL].defined == 1
    assert found[ids.SECTION].ids[2].name == "*SECTION_SHELL"
    assert all(r.complete for r in found.values())
    nodes = ids.unreferenced(deck.keywords, {ids.NODE})[ids.NODE]
    assert sorted(nodes.ids) == [7]                       # 5 and 6 are in the range 5-6


def test_unreferenced_is_no_proof_past_a_block_kept_unread():
    text = _UNUSED.replace("*END\n", "*NOT_A_KEYWORD_ANYONE_READS\n         2\n*END\n")
    deck = DynaParser.read_string(text)
    found = ids.unreferenced(deck.keywords, {ids.SECTION}, unread=deck.unsupported_names)
    assert sorted(found[ids.SECTION].ids) == [2] and not found[ids.SECTION].complete
    assert found[ids.SECTION].skipped[0].what == "*NOT_A_KEYWORD_ANYONE_READS"


def test_unreferenced_says_when_a_parameter_may_hide_a_use():
    text = _UNUSED.replace("*PART\nskin\n         1         1         7",
                           "*PARAMETER\nI sec    2\n*PART\nskin\n         1     &sec         7")
    found = ids.unreferenced(DynaParser.read_string(text).keywords, {ids.SECTION})
    assert not found[ids.SECTION].complete
    assert "parameter" in found[ids.SECTION].skipped[0].why
