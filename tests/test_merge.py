"""Deck.merge: renumber the source clear of the master, or refuse and change nothing."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids
from HBMToolbox.DynaParser.model.merge import MergeError, free_offset


def _plate(nid0: int = 1, eid: int = 1, pid: int = 7, sec: int = 3, mid: int = 5,
           extra: str = "") -> str:
    n = [nid0 + i for i in range(4)]
    return ("*KEYWORD\n*NODE\n"
            + "".join(f"{v:>8}{float(i):>16}{0.0:>16}{0.0:>16}\n" for i, v in enumerate(n))
            + f"*ELEMENT_SHELL\n{eid:>8}{pid:>8}" + "".join(f"{v:>8}" for v in n) + "\n"
            + f"*PART\nplate\n{pid:>10}{sec:>10}{mid:>10}\n"
            + f"*SECTION_SHELL\n{sec:>10}{2:>10}{1.0:>10}\n"
            + f"*MAT_ELASTIC\n{mid:>10}{'7.85E-9':>10}{210000.0:>10}{0.3:>10}\n"
            + "*SET_NODE_LIST\n        90\n" + "".join(f"{v:>10}" for v in n[:2]) + "\n"
            + extra + "*END\n")


def _read(text: str):
    return DynaParser.read_string(text)


# -- choosing the offset -------------------------------------------------------------
def test_no_clash_means_no_offset() -> None:
    assert free_offset(np.array([1, 2, 3]), np.array([10, 11])) == 0


def test_the_offset_is_a_round_step_clear_of_the_masters_block() -> None:
    taken = np.concatenate([np.arange(1, 5000), np.arange(10_000, 10_500)])
    assert free_offset(taken, np.arange(1, 100)) == 5000       # the gap after the block
    assert free_offset(taken, np.arange(1, 6000)) == 20_000    # too big for the gap
    assert free_offset(taken, np.arange(1, 100), step=10_000) == 20_000


def test_without_a_free_block_under_the_limit_the_ids_interleave() -> None:
    taken = np.array([1, 2, 3, 5, 7, 9])
    assert free_offset(taken, np.array([1, 3]), limit=8) == 3      # 4 and 6 are free
    assert free_offset(taken, np.array([1, 2, 3]), limit=5) is None


def test_no_offset_under_the_limit_is_a_refused_merge() -> None:
    master = _read(_plate(nid0=99_999_996))
    source = _read(_plate(nid0=99_999_996))
    with pytest.raises(MergeError, match="column limit") as info:
        master.merge(source)
    assert info.value.report.clashes["node"] == [99_999_996, 99_999_997,
                                                 99_999_998, 99_999_999]


# -- merging --------------------------------------------------------------------------
def test_a_clashing_source_moves_every_kind_it_defines() -> None:
    master, source = _read(_plate()), _read(_plate())
    report = master.merge(source)
    assert report.ok and report.complete
    assert report.offsets["node"] == 10 and report.offsets["part"] == 10
    assert sorted(master.graph.parts) == [7, 17]
    assert sorted(master.graph.materials) == [5, 15]
    part = master.graph.parts[17]
    assert (part["secid"], part["mid"]) == (13, 15)
    assert master.validate().ok
    assert sorted(master.graph.node_sets) == [90, 100]
    assert master.graph.node_sets[100].ids.tolist() == [11, 12]


def test_ids_that_do_not_clash_stay_as_they_are() -> None:
    master = _read(_plate())
    source = _read(_plate(nid0=101, eid=101, pid=107, sec=103, mid=105))
    report = master.merge(source)
    assert {k: v for k, v in report.offsets.items() if v} == {"node_set": 10}
    assert sorted(master.graph.parts) == [7, 107]


def test_a_reference_the_source_does_not_define_is_left_for_the_master() -> None:
    """A seat contact names the body's part: the link must survive the merge."""
    contact = ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
               f"{7:>10}{7:>10}{3:>10}{3:>10}\n" + f"{0.0:>10}\n" + f"{1.0:>10}\n")
    master = _read(_plate())
    source = _read(_plate(nid0=1, eid=1, pid=8, sec=4, mid=6).replace(
        "*END\n", contact.replace(f"{7:>10}{7:>10}", f"{8:>10}{7:>10}", 1) + "*END\n"))
    report = master.merge(source)
    assert report.external == {"part": [7]} and report.unresolved == {}
    contact_kw = next(kw for kw in master.keywords if kw.name.startswith("*CONTACT"))
    assert contact_kw.values["surfa"] == 8 + report.offsets.get("part", 0)
    assert contact_kw.values["surfb"] == 7                     # still the master's part


def test_an_explicit_offset_that_clashes_is_refused_and_nothing_changes() -> None:
    master, source = _read(_plate()), _read(_plate())
    before = source.write_string()
    with pytest.raises(MergeError, match="clash") as info:
        master.merge(source, offsets={"node": 2})             # 3..6 against 1..4
    assert info.value.report.clashes["node"] == [3, 4]
    assert source.write_string() == before
    assert len(master.graph.parts) == 1


def test_a_uniform_offset_applies_to_every_kind() -> None:
    master, source = _read(_plate()), _read(_plate())
    report = master.merge(source, offsets=1000)
    assert set(report.offsets.values()) == {1000}
    assert sorted(master.graph.parts) == [7, 1007]


def test_an_offset_that_overflows_the_column_is_refused_and_undone() -> None:
    master, source = _read(_plate()), _read(_plate())
    before = source.write_string()
    with pytest.raises(MergeError, match="no longer fits") as info:
        master.merge(source, offsets={"node": 99_999_999})     # 8-column node ids
    assert info.value.report.overflow
    assert source.write_string() == before                     # put back
    assert len(master.graph.parts) == 1                        # nothing added


def test_an_id_held_by_a_parameter_refuses_a_strict_merge() -> None:
    master = _read(_plate())
    text = _plate().replace("*PART\nplate\n         7         3",
                            "*PARAMETER\nI sec       3\n*PART\nplate\n         7     &sec")
    source = _read(text)
    with pytest.raises(MergeError, match="could not all be moved"):
        master.merge(source)
    lenient = master.merge(_read(text), strict=False)
    assert not lenient.complete and lenient.added


def test_a_generated_range_moves_whole_or_is_reported() -> None:
    gen = "*SET_NODE_GENERATE\n        91\n         1         4\n"
    master, source = _read(_plate()), _read(_plate(extra=gen))
    master.merge(source)
    moved = master.graph.node_sets[101]
    assert sorted(moved.ids.tolist()) == [11, 12, 13, 14]


def test_members_only_shift_leaves_other_ids_alone() -> None:
    t = ids.shift_members([1, 2, 5], 100)
    assert t(np.array([1, 3, -5, 0])).tolist() == [101, 3, -105, 0]
    assert (t.range_shift(1, 2), t.range_shift(1, 3), t.range_shift(6, 9)) == (100, None, 0)


# -- the interpolation constraint's independent nodes ---------------------------------
@pytest.mark.parametrize("local", [False, True])
def test_interpolation_independent_nodes_are_moved_with_the_nodes(local: bool) -> None:
    option = "_LOCAL" if local else ""
    cards = ("         1         1    123456\n"
             "         2    123456       1.0\n" + ("         5\n" if local else "")
             + "         3    123456       1.0\n" + ("         5\n" if local else ""))
    text = _plate(extra=f"*CONSTRAINED_INTERPOLATION{option}\n" + cards)
    master, source = _read(_plate()), _read(text)
    report = master.merge(source)
    assert report.ok and report.complete, report.summary()
    ci = master.filter("*CONSTRAINED_INTERPOLATION")[0]
    assert ci["dnid"] == 11
    rows = ci.extra.rows
    assert [r[0] for r in rows[::2 if local else 1]] == [12, 13]
    if local:
        assert [r[0] for r in rows[1::2]] == [5, 5]            # the system is not a node
    assert master.validate().ok


def test_interpolation_independent_node_sets_move_with_the_sets() -> None:
    """ITYP = 1: the independent cards name node sets (THUMS V7.1 throughout),
    so they follow the sets' offset, not the nodes'."""
    cards = ("         1         1    123456                   1\n"
             "        90    123456       1.0\n")
    source = _read(_plate(extra="*CONSTRAINED_INTERPOLATION\n" + cards))
    master = _read(_plate())
    report = master.merge(source, {"node": 10, "node_set": 1000})
    assert report.ok and report.complete, report.summary()
    ci = master.filter("*CONSTRAINED_INTERPOLATION")[0]
    assert ci["dnid"] == 11 and ci.extra.rows[0][0] == 1090
    assert master.validate().ok


def test_an_unknown_ityp_is_a_gap_not_a_guess() -> None:
    cards = ("         1         1    123456                   7\n"
             "         2    123456       1.0\n")
    with pytest.raises(MergeError):
        _read(_plate()).merge(_read(_plate(extra="*CONSTRAINED_INTERPOLATION\n" + cards)))


def test_interpolation_round_trips_unchanged() -> None:
    text = ("*KEYWORD\n*CONSTRAINED_INTERPOLATION\n         1         1    123456\n"
            "         2    123456       1.0\n*END\n")
    assert _read(text).write_string() == text


# -- plan_merge: the same decisions, nothing changed -----------------------------------
def _state(deck):
    return (deck.write_string(), len(deck.keywords), deck.i10,
            {k: v.tolist() for k, v in deck.graph._defined_ids().items()})


def test_a_plan_changes_neither_deck() -> None:
    master, source = _read(_plate()), _read(_plate())
    before = _state(master), _state(source)
    plan = master.plan_merge(source)
    assert (_state(master), _state(source)) == before
    assert plan.refusal is None and plan.added == 0
    node = plan.kinds["node"]
    assert (node.count, node.low, node.high) == (4, 1, 4)
    assert (node.offset, node.new_low, node.new_high) == (10, 11, 14)
    assert plan.moved["node"] > 0


def test_a_plan_is_what_the_merge_does() -> None:
    master, source = _read(_plate()), _read(_plate())
    plan = master.plan_merge(source)
    report = master.merge(source)
    assert plan.offsets == report.offsets and plan.kinds == report.kinds
    assert plan.moved == report.moved and plan.skipped == report.skipped
    assert plan.dropped == report.dropped and plan.spans_both == report.spans_both
    assert report.added > 0


def test_a_plan_can_be_applied() -> None:
    master, source = _read(_plate()), _read(_plate())
    plan = master.plan_merge(source)
    report = master.merge(source, plan=plan)
    assert report.offsets == plan.offsets
    assert sorted(master.graph.parts) == [7, 17]


def test_a_plan_names_a_clash_and_changes_nothing() -> None:
    master, source = _read(_plate()), _read(_plate())
    before = _state(source)
    plan = master.plan_merge(source, offsets={"node": 0})
    assert plan.clashes["node"] and "clash" in plan.refusal
    assert _state(source) == before


def test_a_plan_judges_overflow_without_moving_anything() -> None:
    master, source = _read(_plate()), _read(_plate())
    plan = master.plan_merge(source, offsets={"node": 99_999_999})
    assert plan.overflow and plan.needs_i10 and not plan.i10
    assert plan.kinds["node"].new_high == 100_000_003
    assert plan.refusal


# -- I10 -------------------------------------------------------------------------------
def _high() -> str:
    return _plate(nid0=99_999_996)


def test_ids_that_do_not_fit_8_digits_are_refused_but_i10_is_named() -> None:
    master, source = _read(_high()), _read(_high())
    plan = master.plan_merge(source)
    assert plan.needs_i10 and not plan.i10 and plan.refusal
    with pytest.raises(MergeError):
        master.merge(source)
    assert not master.i10


def test_widen_switches_the_master_to_i10_and_it_writes() -> None:
    master, source = _read(_high()), _read(_high())
    plan = master.plan_merge(source, widen=True)
    assert plan.i10 and plan.refusal is None
    assert max(k.new_high for k in plan.kinds.values()) > 99_999_999
    report = master.merge(source, widen=True)
    assert report.i10 and master.i10
    text = master.write_string()
    assert "I10=Y" in text.upper().replace(" ", "")
    again = _read(text)
    assert again.i10 and len(again.graph.parts) == 2
    assert max(again.graph._defined_ids()["node"]) == 100_000_009


def test_widen_is_not_used_when_the_ids_fit() -> None:
    master, source = _read(_plate()), _read(_plate())
    assert not master.merge(source, widen=True).i10 and not master.i10


def test_widen_also_rescues_an_explicit_offset() -> None:
    master, source = _read(_plate()), _read(_plate())
    report = master.merge(source, offsets={"node": 99_999_999}, widen=True)
    assert report.i10 and master.i10


# -- model-wide cards ------------------------------------------------------------------
_GLOBAL_A = ("*TITLE\nbody\n*CONTROL_TERMINATION\n" + f"{10.0:>10}\n"
             "*DATABASE_GLSTAT\n" + f"{0.1:>10}\n"
             "*DATABASE_BINARY_D3PLOT\n" + f"{1.0:>10}\n")


def test_the_masters_model_wide_cards_win() -> None:
    other = _GLOBAL_A.replace("body", "seat").replace("10.0", "99.0") \
        + "*CONTROL_ENERGY\n         2\n"
    master, source = _read(_plate(extra=_GLOBAL_A)), _read(_plate(extra=other))
    plan = master.plan_merge(source)
    names = {n.what for n in plan.dropped}
    assert names == {"*TITLE", "*CONTROL_TERMINATION", "*DATABASE_GLSTAT",
                     "*DATABASE_BINARY_D3PLOT"}
    assert [n.what for n in plan.from_source] == ["*CONTROL_ENERGY"]
    assert len(source.keywords) == len(_read(_plate(extra=other)).keywords)   # untouched
    master.merge(source)
    assert master.title == "body"
    assert len(master.filter("*CONTROL_TERMINATION")) == 1
    assert master.filter("*CONTROL_TERMINATION")[0].endtim == 10.0
    assert len(master.filter("*CONTROL_ENERGY")) == 1


def test_database_content_is_kept_and_renumbered() -> None:
    hist = ("*DATABASE_HISTORY_NODE\n" + "".join(f"{n:>10}" for n in (1, 2)) + "\n"
            "*DATABASE_GLSTAT\n" + f"{0.1:>10}\n")
    master, source = _read(_plate(extra=hist)), _read(_plate(extra=hist))
    master.merge(source)
    kept = master.filter("*DATABASE_HISTORY_NODE")
    assert [kw.ids for kw in kept] == [[1, 2], [11, 12]]
    assert len(master.filter("*DATABASE_GLSTAT")) == 1


def test_which_database_cards_are_settings() -> None:
    from HBMToolbox.DynaParser.model.merge import is_model_wide

    deck = _read("*KEYWORD\n*DATABASE_HISTORY_NODE\n         1\n*DATABASE_GLSTAT\n"
                 f"{0.1:>10}\n*DATABASE_CROSS_SECTION_PLANE\n"
                 f"{1:>10}\n*CONTROL_TERMINATION\n{1.0:>10}\n*END\n")
    assert {kw.name: is_model_wide(kw) for kw in deck.keywords
            if kw.name not in ("*KEYWORD", "*END")} == {
        "*DATABASE_HISTORY_NODE": False, "*DATABASE_GLSTAT": True,
        "*DATABASE_CROSS_SECTION_PLANE": False, "*CONTROL_TERMINATION": True}


# -- *PARAMETER ---------------------------------------------------------------------------
def _param(name: str, value: str) -> str:
    return f"{name:<10}{value:>10}\n"


def test_a_parameter_defined_alike_in_both_is_dropped_from_the_source() -> None:
    a = "*PARAMETER\n" + _param("Rrho", "7.85e-9") + _param("In", "4")
    b = "*PARAMETER\n" + _param("Rrho", "7.850e-9") + _param("Im", "9")
    master, source = _read(_plate(extra=a)), _read(_plate(extra=b))
    plan = master.plan_merge(source)
    assert [n.what for n in plan.dropped] == ["*PARAMETER rho"]
    master.merge(source)
    assert sorted(master.get_parameters()) == ["m", "n", "rho"]


def test_a_parameter_with_two_values_refuses_the_merge() -> None:
    master = _read(_plate(extra="*PARAMETER\n" + _param("Rrho", "7.85e-9")))
    source = _read(_plate(extra="*PARAMETER\n" + _param("Rrho", "2.70e-9")))
    plan = master.plan_merge(source)
    assert list(plan.parameter_conflicts) == ["rho"] and plan.refusal
    with pytest.raises(MergeError, match="rho"):
        master.merge(source)
    assert master.get_parameters()["rho"].raw.strip() == "7.85e-9"


# -- "all parts" ---------------------------------------------------------------------------
def _contact(name: str, surfa=0, surfb=0, surfatyp=0, surfbtyp=0) -> str:
    return (f"*CONTACT_{name}\n" + "".join(f"{v:>10}" for v in (surfa, surfb, surfatyp, surfbtyp))
            + "\n" + f"{0.1:>10}\n\n")


def test_all_parts_places_are_warned_about_in_either_deck() -> None:
    master = _read(_plate(extra=_contact("AUTOMATIC_SINGLE_SURFACE")))        # blank SURFA
    source = _read(_plate(
        extra=_contact("AUTOMATIC_SURFACE_TO_SURFACE", 7, 7, 3, 5)
        + _contact("AUTOMATIC_SURFACE_TO_SURFACE", 7, 7, 3, 3)
        + "*SET_PART_GENERAL\n        50\nALL\n"))
    plan = master.plan_merge(source)
    where = sorted((w.deck, w.why.split(":")[0]) for w in plan.spans_both)
    assert where == [("master", "blank SURFA on a single-surface contact"),
                     ("source", "SURFB type 5"),
                     ("source", "an ALL option takes in every entity of its kind")]
    assert plan.refusal is None                 # a warning only
    assert "SET_PART_GENERAL" in str(plan.spans_both[-1])


def test_a_contact_between_named_sets_is_no_warning() -> None:
    deck = _read(_plate(extra=_contact("SURFACE_TO_SURFACE", 7, 7, 3, 3)
                        + _contact("AUTOMATIC_SINGLE_SURFACE", 7, 0, 3, 0)))
    assert _read(_plate()).plan_merge(deck).spans_both == []


def test_control_cards_naming_a_set_stay_settings() -> None:
    # *CONTROL_ACCURACY's PIDOSU names a part set, yet the card is a setting of
    # the run: a merge keeps the master's, it is not added a second time.
    from HBMToolbox.DynaParser.model.merge import is_model_wide

    deck = _read("*KEYWORD\n*CONTROL_ACCURACY\n         1         2         5\n*END\n")
    assert is_model_wide(deck.filter("*CONTROL_ACCURACY")[0])
