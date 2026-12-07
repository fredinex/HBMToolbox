"""HBMToolbox.Tools.change -- one verdict about a change to a deck."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids
from HBMToolbox.Tools import ChangeCheck, ChangeReport, Workspace

# A solid block with two shell plates on its top face; the plates share
# section 2, and plate 2 shares nodes 6 and 7 with the block.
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
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
*ELEMENT_SHELL
       1       2       6      11      12       7
       2       3      11      21      22      12
*END
"""


def _pair():
    return DynaParser.read_string(_DECK), DynaParser.read_string(_DECK)


def _audit(report: ChangeReport, name: str):
    return next((a for a in report.audits if a.name == name), None)


def test_no_change():
    before, after = _pair()
    report = ChangeCheck(before, after).run()
    assert report.equal and report.ok and report.complete
    assert report.summary() == "no change" == report.text()
    assert report.audits == []


def test_a_shared_section_shows_the_second_part():
    # The classic wrong script: thicken Plate_Left through its section, which
    # Plate_Right shares. The report must name both parts.
    before, after = _pair()
    after.shell_section(after.part(2).secid).t1 = 2.4
    report = ChangeCheck(before, after, units="t-mm-s").run()
    assert report.categories == ["thickness"]
    assert sorted(report.parts) == [2, 3]
    assert report.parts[3].cards == ["*SECTION_SHELL 2 t1 2 -> 2.4"]
    assert [g.family for g in report.groups] == ["*SECTION_SHELL"]
    assert {a.name for a in report.audits} == {"validation", "penetration"}
    assert report.parts[2].mass_after > report.parts[2].mass_before
    assert report.ok and report.complete
    assert "part 3 'Plate_Right': *SECTION_SHELL 2 t1 2 -> 2.4" in report.text()


def test_moved_nodes_are_counted_once_per_part_with_the_largest_move():
    before, after = _pair()
    after.translate([0.0, 0.0, 1.5], node_ids=after.get_part_nodes(2))
    report = ChangeCheck(before, after).run()
    assert report.categories == ["geometry"]
    assert report.parts[2].nodes_moved == 4
    assert report.parts[2].max_displacement == pytest.approx(1.5)
    assert report.parts[3].nodes_moved == 2          # 11 and 12 are shared
    assert report.parts[1].nodes_moved == 2          # 6 and 7 belong to the block too
    assert report.groups[0].line() == "node (12): 4 changed [z x4]; largest 11.z: 10 -> 11.5"
    assert report.groups[0].displacement == pytest.approx((1.5, 1.5, 1.5))
    assert {"validation", "quality", "penetration", "connections"} <= {
        a.name for a in report.audits}


def test_a_density_change_is_seen_despite_its_size():
    # an absolute tolerance of 1e-6 would be blind to 7.85e-9 -> 8e-9; neither
    # compare()'s relative one nor ChangeCheck's is.
    before, after = _pair()
    after.material(1).ro = 8e-9
    assert not DynaParser.compare(before, after).equal
    report = ChangeCheck(before, after, units="t-mm-s").run()
    assert not report.equal
    assert report.categories == ["material"]
    assert sorted(report.parts) == [1, 2, 3]
    assert report.mass_after / report.mass_before == pytest.approx(8e-9 / 7.85e-9)
    assert _audit(report, "materials").complete


def test_a_blank_set_to_zero_is_shown_as_a_change():
    # compare() cannot say what the blank meant (status "indeterminate"); the
    # person who set it to 0 should still see it
    # (RO has no documented default; DA, documented as 0.0, would be formal)
    before, after = _pair()
    before.material(1).values["ro"] = None
    after.material(1).values["ro"] = 0.0
    assert DynaParser.compare(before, after).status == "indeterminate"
    report = ChangeCheck(before, after, audits=()).run()
    assert not report.equal
    assert [(d.kind, d.field) for d in report.differences] == [("changed", "values.ro")]


def test_reals_within_the_relative_tolerance_are_equal():
    before, after = _pair()
    after.shell_section(2).t1 = 2.0 * (1 + 1e-12)
    assert ChangeCheck(before, after).run().equal
    assert not ChangeCheck(before, after, rel=0.0).run().equal


def test_a_new_finding_fails_and_an_old_one_does_not():
    before, after = _pair()
    before.set_shell_nodes(1, [6, 11, 12, 99])          # already broken before
    after.set_shell_nodes(1, [6, 11, 12, 99])
    after.set_shell_nodes(2, [11, 21, 22, 98])          # the change breaks another one
    report = ChangeCheck(before, after).run()
    validation = _audit(report, "validation")
    assert [f.missing_id for f in validation.new] == [98]
    assert not report.ok
    assert report.summary().startswith("1 difference(s) in 1 part(s) [connectivity]: "
                                       "NEW FINDINGS")
    assert "new: DanglingRef(" in report.text()


def test_one_more_once_only_card_is_a_new_finding():
    # THUMS carries two *CONTROL_TERMINATION; an agent that "adds the end time"
    # makes three, and which one LS-DYNA takes is the last it reads.
    two = _DECK.replace("*END", "*CONTROL_TERMINATION\n       0.1\n"
                                "*CONTROL_TERMINATION\n      0.01\n*END")
    before = DynaParser.read_string(two)
    edited, added = DynaParser.read_string(two), DynaParser.read_string(two)
    edited.filter("*CONTROL_TERMINATION")[1].endtim = 0.15
    added.add_control_termination(0.15)
    assert ChangeCheck(before, edited).run().ok           # two stay two: old, not new
    report = ChangeCheck(before, added).run()
    assert not report.ok
    assert [str(f) for f in _audit(report, "validation").new] == [
        "*CONTROL_TERMINATION 3 times -- LS-DYNA reads it once, the last one read wins"]


def test_an_incomplete_audit_makes_the_report_incomplete():
    before, after = _pair()
    after.material(1).ro = 8e-9
    report = ChangeCheck(before, after).run()           # no units: material audit skips
    assert report.ok and not report.complete
    assert "INCOMPLETE: materials (" in report.summary()


def test_element_ids_are_per_type():
    # shell 1 and solid 1 coexist; a change to shell 1 is part 2's, not the block's.
    before, after = _pair()
    after.set_shell_nodes(1, [6, 11, 12, 7][::-1])
    report = ChangeCheck(before, after).run()
    assert list(report.parts) == [2]
    assert report.parts[2].elements_changed == 1


def test_a_renumbering_is_recognised_and_findings_are_matched_by_count():
    before, after = _pair()
    before.set_shell_nodes(1, [6, 11, 12, 99])
    after.set_shell_nodes(1, [6, 11, 12, 99])
    ids.remap_ids(after.keywords, ids.offset(100), kinds={"part"})
    after.invalidate_graph()
    report = ChangeCheck(before, after).run()
    assert "renumbered" in report.categories
    assert {p.status for p in report.parts.values()} == {"added", "removed"}
    validation = _audit(report, "validation")
    assert validation.by_count and validation.ok        # the old dangling node, renumbered
    assert report.mass_before is None                    # no part in both decks to weigh


def test_requested_audits_replace_the_decision():
    before, after = _pair()
    after.translate([0.0, 0.0, 1.0], node_ids=after.get_part_nodes(2))
    report = ChangeCheck(before, after, audits=["quality"]).run()
    assert [a.name for a in report.audits] == ["validation", "quality"]


def test_an_audit_that_raises_is_a_gap(monkeypatch):
    from HBMToolbox.Tools import penetration

    def boom(self, **_):
        raise RuntimeError("no facets")

    monkeypatch.setattr(penetration.PenetrationChecker, "run", boom)
    before, after = _pair()
    after.shell_section(2).t1 = 3.0
    report = ChangeCheck(before, after).run()
    assert not report.complete
    assert "penetration: the audit raised RuntimeError: no facets" in report.summary()


def test_paths_and_the_workspace(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "main.k").write_text(_DECK)
    ws = Workspace(src / "main.k", tmp_path / "ws")
    assert ws.check().equal
    ws.run("deck.part(3).title = 'Plate_Right_2'")
    report = ws.check()
    assert report.categories == ["parts"]
    assert report.parts[3].cards == ["*PART 3 title 'Plate_Right' -> 'Plate_Right_2'"]
    assert ChangeCheck(ws.original, ws.current).run().summary() == report.summary()
    assert ws.check(version=0).equal


# -- the comparison options (formerly scripts/compareModels.py) ----------------------


def test_audits_off_compares_only_and_is_no_verdict():
    before, after = _pair()
    after.translate([0.0, 0.0, 1.0], node_ids=[21, 22])
    report = ChangeCheck(before, after, audits=()).run()
    assert report.audits == [] and not report.audited
    assert not report.complete                       # a comparison is not a verdict
    assert report.summary().endswith(": not audited")
    assert "audits:" not in report.text()


def test_scope_restricts_the_differences_and_the_counts():
    before, after = _pair()
    after.material(1).e = 200000.0
    after.translate([0.0, 0.0, 1.0], node_ids=[21])
    assert [g.family for g in ChangeCheck(before, after, audits=(),
                                          scope="mesh").run().groups] == ["node"]
    assert [g.family for g in ChangeCheck(before, after, audits=(),
                                          scope=["materials"]).run().groups] == ["*MAT_ELASTIC"]
    with pytest.raises(ValueError, match="unknown scope frob"):
        ChangeCheck(before, after, scope="frob")


def test_eps_is_an_absolute_tolerance_on_top_of_rel():
    before, after = _pair()
    after.translate([0.0, 0.0, 1e-4], node_ids=[21])
    assert not ChangeCheck(before, after, audits=()).run().equal
    assert ChangeCheck(before, after, audits=(), eps=1e-3).run().equal


def test_detail_names_entities_parts_and_card_lines():
    before, after = _pair()
    after.translate([0.0, 0.0, 2.0], node_ids=[22])
    after.translate([0.0, 0.0, 1.0], node_ids=[21])
    after.material(1).e = 200000.0
    report = ChangeCheck(before, after, audits=(), detail=1).run()
    nodes = next(g for g in report.groups if g.family == "node")
    assert nodes.ids == {"changed": ["node 21", "node 22"]}
    assert nodes.displacement == pytest.approx((2.0, 2.0, 1.0))
    [d] = nodes.details                              # the largest move first
    assert (d.entity, d.note, d.fields) == ("node 22", "part 3 Plate_Right",
                                            [("z", 10.0, 12.0)])
    mat = next(g for g in report.groups if g.family == "*MAT_ELASTIC")
    assert mat.details[0].fields == [("e", 210000.0, 200000.0)]
    assert [side for side, _ in mat.details[0].card] == ["old", "new"]
    text = report.text()
    assert "detail (1 of 2):" in text and "moved: node 21, node 22" in text


def test_a_changed_keyword_count_is_a_difference():
    before, after = _pair()
    after.remove(after.filter("*ELEMENT_SOLID")[0])
    report = ChangeCheck(before, after, audits=()).run()
    assert report.counts == {"*ELEMENT_SOLID": (1, 0)}
    assert "*ELEMENT_SOLID       1 ->      0  (-1)" in report.text()


def test_member_is_isin_for_a_sorted_id_set():
    import numpy as np
    from HBMToolbox.Tools._changedetail import member

    ids = np.array([-5, 2, 7, 1000], dtype=np.int64)
    values = np.array([[7, 8, -5], [1001, 0, 2]])
    assert (member(ids, values) == np.isin(values, ids)).all()
    assert member(ids[:0], values).shape == values.shape and not member(ids[:0], values).any()


# A model built from scratch: every part is "added". Its one solid has the top
# face's nodes where the bottom face's belong, so its volume is negative.
_SCRATCH = """*KEYWORD
*SECTION_SOLID
         1         1
*MAT_ELASTIC
         1   7.85e-9  210000.0       0.3
*PART
inverted
         1         1         1
*NODE
       1             0.0             0.0             0.0
       2            10.0             0.0             0.0
       3            10.0            10.0             0.0
       4             0.0            10.0             0.0
       5             0.0             0.0            10.0
       6            10.0             0.0            10.0
       7            10.0            10.0            10.0
       8             0.0            10.0            10.0
*ELEMENT_SOLID
       1       1       5       6       7       8       1       2       3       4
*END
"""


def test_a_model_built_from_scratch_is_audited_for_mesh_quality():
    # Every part is added, none "changed": the quality audit used to look at
    # changed parts only, and a from-scratch model passed with ok and complete.
    empty = DynaParser.read_string("*KEYWORD\n*END\n")
    built = DynaParser.read_string(_SCRATCH)
    report = ChangeCheck(empty, built, units="t-mm-s").run()
    assert report.parts[1].status == "added"
    quality = _audit(report, "quality")
    assert quality is not None, report.text()
    assert quality.new, "the inverted solid is a finding"
    assert not report.ok
    assert "quality" in report.text()
    # mass is not compared for a part with no "before", but it is reported
    assert report.mass_added == pytest.approx(7.85e-9 * 1000)
    assert report.parts[1].mass_after == pytest.approx(report.mass_added)
    assert "mass of the added parts" in report.text()


def test_a_requested_audit_that_has_nothing_to_look_at_is_a_gap():
    before, after = _pair()
    after.shell_section(after.part(2).secid).t1 = 2.4          # no node or element changed
    report = ChangeCheck(before, after, audits=("quality",)).run()
    assert not report.complete
    assert any(s.what == "quality" for s in report.skipped)


def test_the_report_text_sorts_families_by_topic_and_ends_with_the_notes():
    from HBMToolbox.Tools.change import ChangeReport, Group, topic

    assert topic("node") == topic("shell") == 0
    assert topic("*MAT_ELASTIC") < topic("*SET_NODE_LIST") < topic("*CONTACT_AUTOMATIC")
    assert topic("*CONTROL_TERMINATION") > topic("parameter")
    assert topic("*FOO_BAR") == len(__import__("HBMToolbox.Tools.change",
                                               fromlist=["TOPICS"]).TOPICS)
    groups = [Group("*CONTROL_TERMINATION", changed=1), Group("node", changed=5),
              Group("*MAT_ELASTIC", changed=2, before_total=3, after_total=3),
              Group("solid", removed=1, before_total=1, after_total=0)]
    report = ChangeReport(differences=[object()], groups=groups, audited=False,
                          notes=["old deck: *CONTROL_TERMINATION: defined 2 times, "
                                 "the last one counts"])
    text = report.text()
    order = [text.index(s) for s in ("  Mesh", "    node: 5 changed", "    solid (1 -> 0)",
                                     "  Parts, sections, materials",
                                     "    *MAT_ELASTIC (3): 2 changed",
                                     "  Control and output", "Notes:", "defined 2 times")]
    assert order == sorted(order)


def test_a_family_names_its_files_only_where_a_deck_has_several():
    from collections import Counter

    from HBMToolbox.Tools.change import Group

    g = Group("node", changed=2, files_before=Counter({"a.k": 2}),
              files_after=Counter({"a.k": 2}))
    assert g.lines()[1:] == ["  files: a.k (2)"]
    g.files_after = Counter({"b.k": 2})
    assert g.lines()[1:] == ["  files (old): a.k (2)", "  files (new): b.k (2)"]
    assert g.lines(files=False) == [g.line()]
