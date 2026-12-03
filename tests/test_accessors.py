"""Deck id-lookup accessors: hourglass() and the split shell/solid sections."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser

_MODEL = """*KEYWORD
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*MAT_ELASTIC_TITLE
steel B
         2   7.85e-9  200000.0       0.3
*MAT_RIGID
         3   7.85e-9  210000.0       0.3
*PART
part one
         1         1         1
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*ELEMENT_SHELL
      10       1       1       2       3       4
      11       1       1       2       3
*ELEMENT_SOLID
     100       1       1       2       3       4       1       2       3       4
*ELEMENT_DISCRETE
     200       1       2       3       0             2.5
*END
"""


def _deck():
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    deck.add_solid_section(1)
    deck.add_shell_section(2)
    deck.add_hourglass(5)
    return deck


def test_hourglass_lookup() -> None:
    deck = _deck()
    assert deck.hourglass(5) is not None
    assert deck.hourglass(5)["hgid"] == 5
    assert deck.hourglass(99) is None
    assert [h["hgid"] for h in deck.hourglasses] == [5]


def test_split_section_lookup() -> None:
    deck = _deck()
    # section() returns either kind; the split accessors are type-specific.
    assert deck.section(1) is not None and deck.section(2) is not None
    assert deck.solid_section(1) is not None
    assert deck.solid_section(2) is None          # 2 is a shell section
    assert deck.shell_section(2) is not None
    assert deck.shell_section(1) is None          # 1 is a solid section
    assert [s["secid"] for s in deck.solid_sections] == [1]
    assert [s["secid"] for s in deck.shell_sections] == [2]


def test_get_nodes_returns_id_to_coordinate_map() -> None:
    deck = DynaParser.read_string(_MODEL)
    nodes = deck.get_nodes()
    assert nodes[2] == [1.0, 0.0, 0.0]
    assert set(nodes) == {1, 2, 3, 4}


def test_get_parts_returns_id_to_part_map() -> None:
    deck = DynaParser.read_string(_MODEL)
    parts = deck.get_parts()
    assert set(parts) == {1}
    assert parts[1].title == "part one"


def test_get_elements_by_kind() -> None:
    deck = DynaParser.read_string(_MODEL)
    # trailing zero padding of the degenerate tri is stripped (3 nodes, not 4)
    assert deck.get_elements("shell") == {10: [1, 2, 3, 4], 11: [1, 2, 3]}
    assert deck.get_elements("solid") == {100: [1, 2, 3, 4, 1, 2, 3, 4]}
    assert deck.get_elements("discrete") == {200: [2, 3]}
    assert deck.get_elements("beam") == {}
    with pytest.raises(ValueError):
        deck.get_elements("brick")


def test_get_materials_by_type() -> None:
    deck = DynaParser.read_string(_MODEL)
    elastic = deck.get_materials("MAT_ELASTIC")
    assert set(elastic) == {1, 2}                     # titled and untitled both matched
    assert elastic[2].name == "*MAT_ELASTIC_TITLE"
    assert set(deck.get_materials("*MAT_RIGID")) == {3}   # leading * accepted
    assert deck.get_materials("MAT_FOAM") == {}


_MODEL2 = """*KEYWORD
*PARAMETER
R  rho     7.85e-9
I  nel           4
*PARAMETER_EXPRESSION
R  mass    rho*10.0
*SET_NODE_LIST
         1
         1         2         3
*SET_SHELL_LIST
        10
       100       101
*SET_SOLID_LIST
        20
       200
*CONSTRAINED_INTERPOLATION
         5      1000
*CONSTRAINED_JOINT_STIFFNESS_GENERALIZED
         7        11        12
*CONSTRAINED_RIGID_BODIES
        31        32
        31        33
*DEFINE_CURVE
        99
             0.0             0.0
             1.0             2.0
*DEFINE_COORDINATE_SYSTEM
         3       0.0       0.0       0.0       1.0       0.0       0.0
*END
"""


def test_get_sets_by_entity() -> None:
    deck = DynaParser.read_string(_MODEL2)
    assert set(deck.get_sets("NODE")) == {1}
    assert set(deck.get_sets("SHELL")) == {10}
    assert set(deck.get_sets("SOLID")) == {20}
    assert deck.get_sets("NODE")[1].ids.tolist() == [1, 2, 3]
    assert deck.get_sets("SEGMENT") == {}                 # none defined


def test_get_parameters_and_expressions() -> None:
    deck = DynaParser.read_string(_MODEL2)
    params = deck.get_parameters()
    assert set(params) == {"rho", "nel"}                  # expressions excluded
    assert params["nel"].ptype == "I" and params["nel"].raw == "4"
    exprs = deck.get_parameter_expression()
    assert set(exprs) == {"mass"} and exprs["mass"].raw == "rho*10.0"


def test_get_constrained_by_kind() -> None:
    deck = DynaParser.read_string(_MODEL2)
    assert set(deck.get_constrained("INTERPOLATION")) == {5}
    assert set(deck.get_constrained("JOINT_STIFFNESS")) == {7}
    # each rigid-body merge is keyed by the constrained part PIDC
    assert set(deck.get_constrained("RIGID_BODY")) == {32, 33}
    with pytest.raises(ValueError):
        deck.get_constrained("FOO")


def test_get_constrained_nodal_rigid_body_and_extra_nodes() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*CONSTRAINED_NODAL_RIGID_BODY\n         7         0        50\n"
        "*CONSTRAINED_NODAL_RIGID_BODY_TITLE\nhead\n         8         0        51\n"
        "*CONSTRAINED_EXTRA_NODES_NODE\n         7       100\n"
        "*CONSTRAINED_EXTRA_NODES_NODE\n         7       101\n"
        "*CONSTRAINED_EXTRA_NODES_SET\n         8       200\n*END\n")
    # nodal rigid bodies key by PID (incl. the _TITLE variant)
    nrb = deck.get_constrained("NODAL_RIGID_BODY")
    assert set(nrb) == {7, 8}
    assert nrb[8].name == "*CONSTRAINED_NODAL_RIGID_BODY_TITLE"
    # extra-nodes group by rigid-body PID (many cards per body, _NODE and _SET)
    ext = deck.get_constrained("EXTRA_NODES")
    assert sorted(ext) == [7, 8]
    assert [k.values["nid"] for k in ext[7]] == [100, 101]
    assert ext[8][0].name == "*CONSTRAINED_EXTRA_NODES_SET"


def test_get_curves_and_coordinates() -> None:
    deck = DynaParser.read_string(_MODEL2)
    assert set(deck.get_curves()) == {99}
    assert set(deck.get_coordinates()) == {3}


_MODEL3 = """*KEYWORD
*PART
p1
         1         1         1
*PART
p2
         2         1         1
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             2.0             0.0             0.0
*ELEMENT_SHELL
      10       1       1       2       3       4
      11       1       1       2       3
*ELEMENT_SOLID
     100       2       1       2       3       4       5       2       3       4
*END
"""


def test_cross_reference_helpers() -> None:
    deck = DynaParser.read_string(_MODEL3)
    # part -> elements / nodes
    assert deck.get_part_elements(1) == [10, 11]
    assert deck.get_part_elements(2) == [100]
    assert deck.get_part_nodes(1) == [1, 2, 3, 4]
    # element -> nodes (tri padding stripped) / part
    assert deck.get_element_nodes(10) == [1, 2, 3, 4]
    assert deck.get_element_nodes(11) == [1, 2, 3]
    assert deck.get_element_part_id(100) == 2
    assert deck.get_element_part_id(10) == 1
    # unknown ids are lenient
    assert deck.get_element_nodes(999) == [] and deck.get_element_part_id(999) is None
    assert deck.get_part_elements(7) == [] and deck.get_part_nodes(7) == []


# A shell and a solid sharing element id 1 -- the (family, id) collision that the
# bare-id _element_loc used to resolve last-wins (silently returning the wrong one).
_COLLISION = """*KEYWORD
*PART
shell part
         3         1         1
*PART
solid part
         4         1         1
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             0.0             0.0             1.0
       6             1.0             0.0             1.0
       7             1.0             1.0             1.0
       8             0.0             1.0             1.0
*ELEMENT_SHELL
       1       3       1       2       3       4
*ELEMENT_SOLID
       1       4       1       2       3       4       5       6       7       8
*END
"""


def test_colliding_element_ids_resolve_by_family() -> None:
    deck = DynaParser.read_string(_COLLISION)
    graph = deck.graph

    # Family-scoped lookups pick the right element even though the id is shared.
    assert graph.element_nodes(1, "shell") == [1, 2, 3, 4]
    assert graph.element_nodes(1, "solid") == [1, 2, 3, 4, 5, 6, 7, 8]
    assert graph._element_loc.families(1) == ["shell", "solid"]

    # The typed getters and the geometry (which knows its family) are not conflated.
    assert deck.get_shell(1).pid == 3
    assert deck.get_solid(1).pid == 4
    assert deck.geometry.shell_area(1) == pytest.approx(1.0)
    assert deck.geometry.solid_volume(1) == pytest.approx(1.0)

    # A family-scoped setter retargets only its own element, leaving the twin alone.
    # (Before the fix this raised KeyError: the bare-id index held the solid.)
    deck.set_shell_nodes(1, [4, 3, 2, 1])
    assert graph.element_nodes(1, "shell") == [4, 3, 2, 1]
    assert graph.element_nodes(1, "solid") == [1, 2, 3, 4, 5, 6, 7, 8]


def test_part_nodes_sees_elements_added_after_the_first_query() -> None:
    """The part -> rows index is dropped by an append, not left behind.

    ``get_part_nodes`` reaches a part's elements through a cached ``pid -> rows``
    index rather than re-testing every element in the model. An append adds rows
    that index has never seen, so the query has to rebuild it -- answering out of
    the stale index is the failure this guards, and it is invisible until the
    model is edited between two queries (which is what a mirror pass does).
    """
    deck = DynaParser.read_string(_MODEL3)
    assert deck.get_part_nodes(1) == [1, 2, 3, 4]      # builds the index

    deck.add_node(9, [9.0, 0.0, 0.0])
    deck.add_element_shell(12, 1, [1, 2, 3, 9])
    assert deck.get_part_nodes(1) == [1, 2, 3, 4, 9]
    assert deck.get_part_elements(1) == [10, 11, 12]

    # A second part added after the index was built resolves too.
    deck.add_element_shell(13, 2, [2, 3, 4, 9])
    assert deck.get_part_nodes(2) == [1, 2, 3, 4, 5, 9]


_NAMED_SETS = """*KEYWORD
*SET_NODE_LIST_TITLE
An Example Node Set
         5
         1         2
*SET_NODE_LIST_GENERATE_TITLE
generated
         6
        10        20
*SET_PART_LIST_TITLE
  Head Parts
         3
         1
*SET_SHELL_LIST_TITLE
shared name
         7
       100
*SET_SOLID_GENERAL_TITLE
shared name
         8
PART             1
*SET_BEAM_TITLE
my beams
        12
         1         2
*SET_NODE_LIST
         9
         1
*SET_PART_TREE
         3
head branch
        -1
*END
"""


def test_a_set_is_found_by_its_title_of_any_kind() -> None:
    deck = DynaParser.read_string(_NAMED_SETS)
    assert deck.get_node_set("an example node set").sid == 5        # case ignored
    assert deck.get_node_set("generated").sid == 6                  # a _GENERATE too
    assert deck.get_part_set("head parts").sid == 3                  # blanks ignored
    assert deck.get_shell_set("shared name").sid == 7
    assert deck.get_solid_set("shared name").sid == 8
    assert deck.get_part_tree("head branch").sid == 3
    # kept verbatim: found by name, as the raw keyword
    assert deck.get_beam_set("my beams").name == "*SET_BEAM_TITLE"
    assert deck.get_set("my beams", "*SET_BEAM") is deck.get_beam_set("my beams")
    assert deck.get_node_set("no such set") is None
    assert deck.get_node_set("my beams") is None                    # another kind
    assert deck.get_part_set("head branch") is None                 # a branch is no part set


def test_a_name_two_sets_share_needs_a_kind() -> None:
    deck = DynaParser.read_string(_NAMED_SETS)
    assert [kw.sid for kw in deck.find_sets("Shared Name")] == [7, 8]
    with pytest.raises(ValueError, match="2 sets are named"):
        deck.get_set("shared name")
    assert deck.get_set("shared name", kind="SOLID").sid == 8


def test_get_sets_of_parts_leaves_the_part_tree_out() -> None:
    # a branch shares the PART prefix: branch 3 replaced part set 3
    deck = DynaParser.read_string(_NAMED_SETS)
    assert type(deck.get_sets("PART")[3]).__name__ == "SetPartKeyword"
    assert set(deck.get_sets("part_tree")) == {3}
    assert set(deck.get_sets("*SET_NODE")) == {5, 6, 9}


def test_resolve_id_takes_numbers_and_parameters_and_nothing_else() -> None:
    import numpy as np
    from HBMToolbox.DynaParser import read_string

    deck = read_string("*KEYWORD\n*PARAMETER\nI pid     7\nR half    1.5\nR whole   3.0\n"
                       "C word    abc\n*END\n")
    assert deck.resolve_id(5) == 5 and deck.resolve_id(np.int64(5)) == 5
    assert deck.resolve_id(5.0) == 5 and deck.resolve_id("12") == 12
    assert deck.resolve_id("&pid") == 7 and deck.resolve_id("&whole") == 3
    for no_id in (None, True, 1.5, "&half", "&word", "&undefined", "abc", ""):
        assert deck.resolve_id(no_id) is None, no_id


_TWO_PARTS = """*KEYWORD
*PART
shells
         1         2         1
*PART
solids
         2         1         1
*PART_COMPOSITE
layers
         3         2       1.0       0.0     0.001
         1       0.5      45.0         0
*SECTION_SOLID
         1
*SECTION_SHELL
         2
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             2.0             0.0             0.0
       6             2.0             1.0             0.0
*ELEMENT_SHELL
      10       1       1       2       3       4
      11       1       2       5       6       3
*ELEMENT_SOLID
      10       2       1       2       3       4       1       2       3       4
*SET_SHELL_GENERAL
         7
      PART         1
*END
"""


def test_part_element_family_follows_the_section() -> None:
    deck = DynaParser.read_string(_TWO_PARTS)
    assert deck.part_element_family(1) == "shell"
    assert deck.part_element_family(2) == "solid"
    assert deck.part_element_family(3) == "shell"            # a composite
    assert deck.part_element_family(99) is None


def test_moving_elements_to_a_part_rewrites_the_pid_and_the_graph() -> None:
    deck = DynaParser.read_string(_TWO_PARTS)
    deck.add_part(4, secid=2, mid=1, title="new")
    assert sorted(deck.get_part_elements(1)) == [10, 11]       # the indices are built
    assert deck.graph.shell_sets[7].ids.tolist() == [10, 11]
    assert deck.move_elements_to_part("shell", [11], 4) == 1
    assert deck.get_shell(11).pid == 4
    assert deck.get_solid(10).pid == 2                         # the solid twin untouched
    assert sorted(deck.get_part_elements(1)) == [10]
    assert sorted(deck.get_part_elements(4)) == [11]
    assert sorted(deck.get_part_nodes(4)) == [2, 3, 5, 6]
    assert deck.graph.shell_sets[7].ids.tolist() == [10]       # resolved again
    assert deck.move_elements_to_part("shell", [11], 4) == 0   # already there


def test_moving_elements_refuses_before_writing() -> None:
    deck = DynaParser.read_string(_TWO_PARTS)
    with pytest.raises(ValueError):
        deck.move_elements_to_part("shell", [10], 99)
    with pytest.raises(KeyError):
        deck.move_elements_to_part("shell", [10, 12], 2)
    assert deck.get_shell(10).pid == 1


def test_shells_go_on_faces_once() -> None:
    deck = DynaParser.read_string(_TWO_PARTS)
    deck.add_part(4, secid=2, mid=1, title="skin")
    faces = [[1, 2, 3, 4], [2, 5, 6], [4, 3, 2, 1]]          # the third is the first again
    eids = deck.add_shells_on_faces(4, faces)
    assert len(eids) == 2 and not set(eids) & {10, 11}
    assert deck.get_shell(eids[0]).pid == 4
    assert deck.get_element_nodes(eids[0]) == [1, 2, 3, 4]
    assert deck.get_element_nodes(eids[1])[:3] == [2, 5, 6]          # a tri (padded)
    assert sorted(deck.get_part_elements(4)) == sorted(eids)
    assert deck.add_shells_on_faces(4, [[3, 4, 1, 2]]) == []  # on already
    with pytest.raises(ValueError):
        deck.add_shells_on_faces(4, [[1, 1, 2]])
    with pytest.raises(ValueError):
        deck.add_shells_on_faces(99, [[1, 2, 3]])


def test_shells_on_faces_stay_in_the_include_named(tmp_path) -> None:
    # The master has a shell block; the part lives in the include, which has
    # none: the new shells go into a block of the include, not the master's.
    text = _TWO_PARTS.replace("*END\n", "")
    (tmp_path / "skin.k").write_text("*KEYWORD\n*PART\nskin\n         4         2         1\n"
                                     "*END\n")
    (tmp_path / "main.k").write_text(text + "*INCLUDE\nskin.k\n*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    include = deck.part(4).source_include
    master_block = deck.graph._find_element(10, "shell")[0]
    assert include is not None and master_block.source_include is not include
    first = deck.add_shells_on_faces(4, [[1, 2, 3, 4]], include=include)
    block = deck.graph._find_element(first[0], "shell")[0]
    assert block is not master_block and block.source_include is include
    assert len(master_block.table) == 2                        # untouched
    second = deck.add_shells_on_faces(4, [[2, 5, 6]], include="skin.k")
    assert deck.graph._find_element(second[0], "shell")[0] is block   # appended there
    assert sorted(deck.get_part_elements(4)) == sorted(first + second)


def test_moving_an_element_named_twice_counts_it_once() -> None:
    deck = DynaParser.read_string(_TWO_PARTS)
    deck.add_part(4, secid=2, mid=1, title="new")
    assert deck.move_elements_to_part("shell", [11, 11], 4) == 1
