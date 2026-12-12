"""Include label ranges ($PR_MIN_LABEL ...) and new ids drawn from them."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model.labels import (
    LabelRange,
    LabelRanges,
    parse_label_ranges,
)

_NODE = "{:8d}             0.0             0.0             0.0\n"


def _model(root: Path, child_head: str, child_body: str = "", *,
           master_extra: str = "", grandchild: str | None = None) -> Path:
    """main.k (node 1) including child.k (``child_head`` above ``*KEYWORD``,
    ``child_body`` after it), which may include grandchild.k."""
    (root / "child.k").write_text(
        child_head + "*KEYWORD\n" + child_body
        + ("*INCLUDE\ngrandchild.k\n" if grandchild is not None else "") + "*END\n")
    if grandchild is not None:
        (root / "grandchild.k").write_text("*KEYWORD\n" + grandchild + "*END\n")
    master = root / "main.k"
    master.write_text("*KEYWORD\n" + master_extra + "*INCLUDE\nchild.k\n*NODE\n"
                      + _NODE.format(1) + "*END\n")
    return master


def test_the_markers_read_as_two_ranges() -> None:
    ranges = parse_label_ranges(["$PR_MIN_LABEL: 1000", "$pr_max_label:   1999",
                                 "$PR_N_EL_MIN_LABEL:5000", "$ a comment"])
    assert ranges == LabelRanges(LabelRange(1000, 1999), LabelRange(5000, None))
    assert ranges.for_kind("node") == ranges.for_kind("element") == LabelRange(5000, None)
    assert ranges.for_kind("part") == LabelRange(1000, 1999)
    # without the N_EL pair, nodes and elements take the general range
    assert parse_label_ranges(["$PR_MAX_LABEL: 99"]).for_kind("node") == LabelRange(None, 99)
    assert not parse_label_ranges(["$PR_PART_COL: 1"])


def test_new_ids_are_the_lowest_free_in_the_file_s_range(tmp_path) -> None:
    body = "*NODE\n" + _NODE.format(5000) + _NODE.format(5002)
    deck = DynaParser.read(_model(tmp_path, "$PR_N_EL_MIN_LABEL: 5000\n"
                                            "$PR_N_EL_MAX_LABEL: 5005\n"
                                            "$PR_MIN_LABEL: 300\n", body))
    assert deck.get_new_node_id("child.k") == 5001
    assert deck.get_new_ids("node", 3, "child.k") == [5001, 5003, 5004]
    assert deck.get_new_shell_id("child.k") == 5000          # no element there yet
    assert deck.get_new_part_id("child.k") == 300
    with pytest.raises(ValueError, match="no free node id left"):
        deck.get_new_ids("node", 5, "child.k")


def test_a_file_without_markers_takes_its_including_file_s(tmp_path) -> None:
    deck = DynaParser.read(_model(tmp_path, "$PR_MIN_LABEL: 7000\n",
                                  grandchild="*NODE\n" + _NODE.format(7000)))
    assert deck.label_range("node", "grandchild.k") == LabelRange(7000, None)
    assert deck.get_new_node_id("grandchild.k") == 7001


def test_an_unranged_file_steps_over_every_reserved_range(tmp_path) -> None:
    deck = DynaParser.read(_model(tmp_path, "$PR_MIN_LABEL: 2\n$PR_MAX_LABEL: 10\n"))
    # node 1 is the highest; 2..10 belong to child.k
    assert deck.label_range("node") is None
    assert deck.get_new_node_id() == 11
    assert deck.get_new_ids("node", 2) == [11, 12]


def test_a_marker_in_a_data_block_is_kept_through_a_write(tmp_path) -> None:
    # A comment inside *NODE is not written back; the marker must survive
    body = "*NODE\n$PR_N_EL_MAX_LABEL: 5999\n" + _NODE.format(5001)
    deck = DynaParser.read(_model(tmp_path, "$PR_N_EL_MIN_LABEL: 5000\n", body))
    assert deck.label_range("node", "child.k") == LabelRange(5000, 5999)
    out = tmp_path / "out"
    deck.write_structured(out)
    again = DynaParser.read(out / "main.k")
    assert again.label_range("node", "child.k") == LabelRange(5000, 5999)
    assert (out / "child.k").read_text().count("$PR_N_EL_MAX_LABEL") == 1


def test_a_marker_after_the_keyword_card_counts_and_stays_put(tmp_path) -> None:
    deck = DynaParser.read(_model(tmp_path, "", "$PR_MIN_LABEL: 40\n"))
    assert deck.get_new_part_id("child.k") == 40
    assert deck.includes.by_name("child.k").preamble == []    # not moved: it is kept


def test_set_label_range_writes_the_markers(tmp_path) -> None:
    deck = DynaParser.read(_model(tmp_path, "$PR_MIN_LABEL: 40\n$PR_MAX_LABEL: 50\n"))
    deck.set_label_range("child.k", 100, 200)
    deck.set_label_range("child.k", 9000, None, nodes_elements=True)
    assert deck.label_range("part", "child.k") == LabelRange(100, 200)
    assert deck.label_range("node", "child.k") == LabelRange(9000, None)
    out = tmp_path / "out"
    deck.write_structured(out)
    text = (out / "child.k").read_text()
    assert "$PR_MIN_LABEL: 40" not in text and "$PR_MIN_LABEL: 100" in text
    assert "$PR_N_EL_MIN_LABEL: 9000" in text
    with pytest.raises(ValueError, match="empty"):
        deck.set_label_range("child.k", 5, 4)


def test_a_transformed_include_s_range_moves_with_its_ids(tmp_path) -> None:
    (tmp_path / "part.k").write_text("$PR_N_EL_MIN_LABEL: 1\n*KEYWORD\n*NODE\n"
                                     + _NODE.format(1) + "*END\n")
    master = tmp_path / "main.k"
    master.write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        "    100000         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         0\n*END\n")
    deck = DynaParser.read(master)
    assert deck.filter("*NODE")[0].ids.tolist() == [100001]       # held offset
    assert deck.label_range("node", "part.k") == LabelRange(100001, None)
    assert deck.get_new_node_id("part.k") == 100002


def test_a_deck_with_no_files_numbers_above_the_highest() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*NODE\n" + _NODE.format(7) + _NODE.format(3)
                                  + "*END\n")
    assert deck.get_new_node_id() == 8
    assert deck.get_new_set_id("node") == 1
    with pytest.raises(ValueError, match="unknown id kind"):
        deck.get_new_id("widget")


def test_an_allocator_numbers_a_batch_without_repeating(tmp_path) -> None:
    deck = DynaParser.read(_model(tmp_path, "$PR_MIN_LABEL: 10\n"))
    alloc = deck.id_allocator("material", "child.k")
    assert [alloc.next(), alloc.next()] == [10, 11]
    assert alloc.take(2) == [12, 13]


def test_ids_in_a_block_kept_verbatim_are_said_to_be_unseen() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*NODE_NOT_A_REAL_KEYWORD\n 1\n*END\n")
    assert any(kw.name.startswith("*NODE_NOT") for kw in deck.unsupported)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alloc = deck.id_allocator("node")
    assert alloc.unseen == ["*NODE_NOT_A_REAL_KEYWORD"]
    assert any("cannot see" in str(w.message) for w in caught)


def test_a_file_s_ranges_are_described_own_or_inherited(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.labels import describe_ranges
    deck = DynaParser.read(_model(tmp_path, "$PR_MIN_LABEL: 7000\n$PR_N_EL_MAX_LABEL: 99\n",
                                  grandchild=""))
    assert describe_ranges(deck, "child.k") == ["Label range: 7000..",
                                                "Nodes and elements: ..99"]
    assert describe_ranges(deck, "grandchild.k") == [
        "Label range: 7000.. (from child.k)", "Nodes and elements: ..99 (from child.k)"]
    assert describe_ranges(deck) == []                     # the master has none


def test_a_transformed_file_s_range_is_described_as_the_model_holds_it(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.labels import describe_ranges
    (tmp_path / "part.k").write_text("$PR_N_EL_MIN_LABEL: 1\n*KEYWORD\n*END\n")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        "       100         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         0\n*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    assert describe_ranges(deck, "part.k") == ["Nodes and elements: 101.., 1.. in the file"]


# -- ids outside a range, and moving them in --------------------------------------- #

_PLATE = """*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*SECTION_SHELL
         1
       1.0
*MAT_ELASTIC
         1     7.8-9  210000.0       0.3
*PART
plate
         5         1         1
*ELEMENT_SHELL
       1       5       1       2       3       4
*SET_PART_LIST
         9
         5
"""


def _plates(root: Path, child_head: str) -> Path:
    """main.k holding a plate (part 5, nodes 1-4, shell 1, section 1, mat 1, a
    part set naming it) and including child.k, empty but for ``child_head``."""
    (root / "child.k").write_text(child_head + "*KEYWORD\n*END\n")
    (root / "main.k").write_text("*KEYWORD\n*INCLUDE\nchild.k\n" + _PLATE + "*END\n")
    return root / "main.k"


def test_validation_names_the_ids_a_file_has_outside_its_range(tmp_path) -> None:
    (tmp_path / "main.k").write_text("$PR_MIN_LABEL: 3\n*KEYWORD\n" + _PLATE + "*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    found = {(o.kind, o.ids) for o in deck.validate().outside_label_range}
    assert found == {("node", (1, 2)), ("element", (1,)), ("section", (1,)),
                     ("material", (1,))}                   # part 5 and set 9 fit
    assert deck.validate().ok                               # not a contradiction
    assert "2 node id(s) outside its label range 3..: 1, 2" in str(
        next(o for o in deck.validate().outside_label_range if o.kind == "node"))
    plain = DynaParser.read_string("*KEYWORD\n" + _PLATE + "*END\n")
    assert plain.validate().outside_label_range == []


def test_a_part_moved_into_a_ranged_file_is_renumbered_with_its_users(tmp_path) -> None:
    deck = DynaParser.read(_plates(tmp_path, "$PR_MIN_LABEL: 700\n"))
    child = deck.includes.by_name("child.k")
    part = deck.part(5)
    done = deck.move(part, child, into_range=True)
    assert done.mapping == {"part": {5: 700}}
    assert deck.part(700) is part
    shells = deck.filter("*ELEMENT_SHELL")[0]
    assert shells.table.column("pid").tolist() == [700]       # the users follow
    assert deck.filter("*SET_PART")[0].ids.tolist() == [700]
    assert deck.validate().ok and not deck.ids_outside_label_ranges()


def test_a_plain_move_keeps_the_ids_and_validation_says_so(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.labels import ids_outside
    deck = DynaParser.read(_plates(tmp_path, "$PR_MIN_LABEL: 700\n"))
    child = deck.includes.by_name("child.k")
    assert ids_outside(deck, [deck.part(5)], child) == {"part": [5]}
    assert deck.move(deck.part(5), child) is None
    assert [(o.include, o.kind) for o in deck.ids_outside_label_ranges()] == [
        ("child.k", "part")]


def test_only_the_ids_asked_for_are_renumbered(tmp_path) -> None:
    deck = DynaParser.read(_plates(tmp_path, "$PR_N_EL_MIN_LABEL: 500\n"))
    child = deck.includes.by_name("child.k")
    nodes = deck.filter("*NODE")[0]
    deck.move(nodes, child)
    done = deck.renumber_into_range([nodes], child, only={"node": [3]})
    assert done.mapping == {"node": {3: 500}}
    assert sorted(nodes.ids.tolist()) == [1, 2, 4, 500]
    assert deck.filter("*ELEMENT_SHELL")[0].table.column("n3").tolist() == [500]


def test_an_id_another_keyword_defines_too_is_left(tmp_path) -> None:
    deck = DynaParser.read(_plates(tmp_path, "$PR_MIN_LABEL: 700\n"))
    child = deck.includes.by_name("child.k")
    twin = DynaParser.read_string("*KEYWORD\n*PART\ntwin\n         5         1         1\n"
                                  "*END\n").filter("*PART")[0]
    deck.add(twin)
    done = deck.move(twin, child, into_range=True)
    assert not done and done.skipped == ["part 5: defined by another keyword too"]


def test_a_full_range_refuses_the_renumbering(tmp_path) -> None:
    deck = DynaParser.read(_plates(tmp_path, "$PR_N_EL_MIN_LABEL: 10\n"
                                             "$PR_N_EL_MAX_LABEL: 11\n"))
    child = deck.includes.by_name("child.k")
    nodes = deck.filter("*NODE")[0]
    deck.move(nodes, child)
    with pytest.raises(ValueError, match="no free node id left"):
        deck.renumber_into_range([nodes], child)


# -- merge and mirror into a ranged file ---------------------------------------- #

def _source() -> DynaParser.Deck:
    return DynaParser.read_string("*KEYWORD\n" + _PLATE + "*END\n")


def test_a_merge_into_a_ranged_file_lands_its_ids_in_the_range(tmp_path) -> None:
    deck = DynaParser.read(_plates(tmp_path, "$PR_MIN_LABEL: 2000\n$PR_MAX_LABEL: 2999\n"
                                             "$PR_N_EL_MIN_LABEL: 50000\n"))
    report = deck.merge(_source(), include="child.k")
    assert report.offsets["part"] == 1995 and report.offsets["node"] == 49999
    child = deck.includes.by_name("child.k")
    assert any(kw.name == "*PART" for kw in child.keywords)
    assert not [o for o in deck.ids_outside_label_ranges() if o.include == "child.k"]
    assert deck.validate().ok


def test_a_merge_that_fits_its_range_already_moves_nothing(tmp_path) -> None:
    deck = DynaParser.read(_plates(tmp_path, "$PR_MIN_LABEL: 1\n$PR_MAX_LABEL: 99\n"))
    source = DynaParser.read_string("*KEYWORD\n*PART\nnew\n        77         1         1\n"
                                    "*END\n")
    report = deck.merge(source, include="child.k")
    assert report.offsets["part"] == 0 and deck.part(77) is not None


def test_a_merge_too_big_for_the_range_is_refused(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.merge import MergeError
    deck = DynaParser.read(_plates(tmp_path, "$PR_N_EL_MIN_LABEL: 10\n"
                                             "$PR_N_EL_MAX_LABEL: 12\n"))
    with pytest.raises(MergeError):
        deck.merge(_source(), include="child.k")             # four nodes, three ids
    assert deck.includes.by_name("child.k").keywords[-1].name == "*END"


def test_a_mirrored_copy_takes_its_ids_from_the_file_s_range(tmp_path) -> None:
    (tmp_path / "main.k").write_text("$PR_N_EL_MIN_LABEL: 900\n*KEYWORD\n" + _PLATE
                                     + "*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    deck.mirror("x", plane=-1.0, keep_original=True)
    assert sorted(deck.filter("*NODE")[0].ids.tolist()) == [1, 2, 3, 4, 900, 901, 902, 903]
    assert deck.filter("*ELEMENT_SHELL")[0].ids.tolist() == [1, 900]
    plain = _source()
    plain.mirror("x", plane=-1.0, keep_original=True)       # no range: as before
    assert plain.filter("*ELEMENT_SHELL")[0].ids.tolist() == [1, 100_000_001]


def test_allocators_of_one_pool_never_hand_out_the_same_id(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.labels import IdAllocators
    deck = DynaParser.read(_plates(tmp_path, ""))
    pool = IdAllocators(deck)
    one, two = pool("node", None), pool("node", "child.k")   # neither file has a range
    assert [one.next(), two.next(), one.next()] == [5, 6, 7]
    pool.reserve("material", [2])
    assert pool("material").next() == 3


def test_a_copied_material_takes_its_id_from_the_file_s_range(tmp_path) -> None:
    from HBMToolbox.Tools.material_edit import set_material_value
    second = "*PART\nother\n         6         1         1\n"
    (tmp_path / "main.k").write_text("$PR_MIN_LABEL: 40\n*KEYWORD\n" + _PLATE + second
                                     + "*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    set_material_value(deck, [5], "ro", factor=2.0)          # part 6 keeps material 1
    assert deck.part(5).mid == 40 and deck.part(6).mid == 1


def test_a_range_without_a_floor_is_stepped_over_from_1(tmp_path) -> None:
    # child.k reserves ..50 (no floor: 1..50); the master's node 1 sits in it
    deck = DynaParser.read(_model(tmp_path, "$PR_MAX_LABEL: 50\n"))
    assert deck.get_new_node_id() == 51


def test_a_full_range_is_said_so_without_walking_every_id_above_it(tmp_path) -> None:
    body = "*NODE\n" + "".join(_NODE.format(i) for i in range(5000, 5003))
    deck = DynaParser.read(_model(tmp_path, "$PR_N_EL_MIN_LABEL: 5000\n"
                                            "$PR_N_EL_MAX_LABEL: 5001\n", body))
    with pytest.raises(ValueError, match="no free node id left"):
        deck.get_new_node_id("child.k")


def test_a_marker_repeated_in_a_data_block_lands_in_the_header_once(tmp_path) -> None:
    body = "*NODE\n$PR_MIN_LABEL: 40\n" + _NODE.format(41) + "$PR_MIN_LABEL: 40\n"
    deck = DynaParser.read(_model(tmp_path, "", body))
    assert deck.includes.by_name("child.k").preamble.count("$PR_MIN_LABEL: 40") == 1


def test_a_pool_warns_of_unseen_ids_once_per_kind(tmp_path) -> None:
    from HBMToolbox.DynaParser.model.labels import IdAllocators

    deck = DynaParser.read_string("*KEYWORD\n*NODE_NOT_A_REAL_KEYWORD\n 1\n*END\n")
    pool = IdAllocators(deck)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pool("node", None)
        pool("node", deck.includes.master)
    assert sum("cannot see" in str(w.message) for w in caught) == 1


def test_a_curve_added_is_taken_by_the_next_request() -> None:
    deck = DynaParser.Deck()
    first = deck.get_new_curve_id()
    deck.add_define_curve(first, points=[(0, 0), (1, 1)])
    _ = deck.graph.curves                      # an index built in between
    second = deck.get_new_curve_id()
    deck.add_define_curve(second, points=[(0, 0)])
    assert (first, second, deck.get_new_curve_id()) == (1, 2, 3)
    # an id edited in place counts as it now is
    deck.filter("*DEFINE_CURVE")[1].header["lcid"] = 7
    assert deck.get_new_curve_id() == 8


def test_an_id_given_as_a_parameter_is_taken() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*PARAMETER\nIlc,1\nIpp,1\n*DEFINE_CURVE\n"
                                  "&lc\n0,0\n*PART\np\n&pp,1,1\n*END\n")
    assert deck.get_new_curve_id() == 2
    assert deck.get_new_part_id() == 2


def test_the_curves_a_table_owns_are_taken() -> None:
    deck = DynaParser.read_string(
        "$PR_MIN_LABEL: 30\n*KEYWORD\n*DEFINE_TABLE\n         3\n       1.0\n       2.0\n"
        "*DEFINE_CURVE\n        31\n0,0\n*DEFINE_CURVE\n        32\n0,0\n*END\n")
    assert deck.get_new_ids("curve", 3) == [30, 33, 34]


def test_a_contact_moved_into_a_ranged_file_is_renumbered_with_its_users(tmp_path) -> None:
    def card(*values):
        return "".join(f"{v:>10}" for v in values) + "\n"

    contact = ("*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n" + card(5) + card(0, 0, 0, 0)
               + card(0.1, 0.1) + card())
    sensor = "*SENSOR_DEFINE_FORCE\n" + f"{1:>10}{'CONTACT':<10}{5:>10}{'X':<10}{0:>10}\n"
    scaling = "*DEFINE_FRICTION_SCALING\n" + card(3, 5, 0).rstrip("\n") + "       1.0       1.0\n"
    (tmp_path / "child.k").write_text("$PR_MIN_LABEL: 700\n*KEYWORD\n*END\n")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nchild.k\n" + contact + sensor
                                     + scaling + "*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    child = deck.includes.by_name("child.k")
    done = deck.move(deck.filter("*CONTACT")[0], child, into_range=True)
    assert done.mapping == {"contact": {5: 700}}
    assert deck.filter("*CONTACT")[0].cid == 700
    assert deck.filter("*SENSOR_DEFINE_FORCE")[0]["typeid"] == 700
    assert deck.filter("*DEFINE_FRICTION_SCALING")[0].cid == 700
    assert deck.validate().ok and not deck.ids_outside_label_ranges()


def test_new_ids_from_a_start_are_the_lowest_free_ones_there() -> None:
    nodes = "".join(_NODE.format(n) for n in (7, 12_000_000, 12_000_002))
    deck = DynaParser.read_string("*KEYWORD\n*NODE\n" + nodes + "*END\n")
    assert deck.get_new_ids("node", 3, start=12_000_000) == [12_000_001, 12_000_003,
                                                              12_000_004]
    assert deck.get_new_ids("node", 2, start=100) == [100, 101]      # below the highest too
    assert deck.get_new_id("element", start=12_000_000) == 12_000_000
    with pytest.raises(ValueError, match="at 1 or above"):
        deck.get_new_id("node", start=0)


def test_a_start_inside_a_file_s_range_is_kept_and_one_outside_refused(tmp_path) -> None:
    body = "*NODE\n" + _NODE.format(5003)
    deck = DynaParser.read(_model(tmp_path, "$PR_N_EL_MIN_LABEL: 5000\n"
                                            "$PR_N_EL_MAX_LABEL: 5009\n", body))
    assert deck.get_new_ids("node", 2, "child.k", start=5002) == [5002, 5004]
    with pytest.raises(ValueError, match="outside the label range"):
        deck.get_new_ids("node", 1, "child.k", start=12_000_000)


def test_an_unranged_file_s_start_steps_over_reserved_ranges(tmp_path) -> None:
    deck = DynaParser.read(_model(tmp_path, "$PR_MIN_LABEL: 2\n$PR_MAX_LABEL: 10\n"))
    assert deck.get_new_ids("node", 2, start=5) == [11, 12]
