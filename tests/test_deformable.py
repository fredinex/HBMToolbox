"""``*DEFORMABLE_TO_RIGID`` and its automatic / inertia forms."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids


def _c10(*values) -> str:
    """One card of ten-column fields; an empty string leaves a column blank."""
    return "".join(f"{value:>10}" for value in values).rstrip() + "\n"


_SRC = (
    "*KEYWORD\n"
    "*DEFORMABLE_TO_RIGID\n"
    "        17        20PART\n"
    "        18         0PSET\n"
    "*DEFORMABLE_TO_RIGID_AUTOMATIC\n"
    + _c10(20, 2, "", "", "", 3, 10, 1)       # switch on contact 3, paired with 10
    + _c10(0, 0, 0, "", 2, 1)                 # two parts to rigid, one back
    + "        17        20PART\n"
    + "        18         0PSET\n"
    + "        30PSET\n"
    + "*DEFORMABLE_TO_RIGID_INERTIA\n"
    + _c10(17)
    + _c10(10.0, 0.0, 100.0, 2.5)
    + _c10(150.0, 0.0, 0.0, 200.0, 0.0, 250.0)
    + "*END\n"
)


def _switches(deck) -> list:
    """The plain ``*DEFORMABLE_TO_RIGID`` cards (``filter`` matches by prefix)."""
    return [kw for kw in deck.keywords if kw.name == "*DEFORMABLE_TO_RIGID"]


def test_the_three_forms_are_read_and_round_trip() -> None:
    deck = DynaParser.read_string(_SRC)
    assert deck.unsupported_names == []
    assert [(s.pid, s.lrb, s.ptype) for s in _switches(deck)] == [
        (17, 20, "PART"), (18, 0, "PSET")]
    inertia = deck.filter("*DEFORMABLE_TO_RIGID_INERTIA")[0]
    assert (inertia.pid, inertia.tm, inertia.izz) == (17, 2.5, 250.0)
    assert deck.write_string() == _SRC


def test_the_automatic_form_reads_as_many_cards_as_its_counts_claim() -> None:
    # D2R and R2D are card counts, so they are what says where one list ends and
    # the next begins -- there is nothing on the cards themselves to tell them
    # apart (a rigid-to-deformable card is a deformable-to-rigid one short a
    # column, and a blank LRB reads the same way).
    auto = DynaParser.read_string(_SRC).filter("*DEFORMABLE_TO_RIGID_AUTOMATIC")[0]
    assert (auto.swset, auto.code, auto.entno, auto.relsw, auto.paired) == (20, 2, 3, 10, 1)
    assert auto.to_rigid == [{"pid": 17, "lrb": 20, "ptype": "PART"},
                        {"pid": 18, "lrb": 0, "ptype": "PSET"}]
    assert auto.to_deformable == [{"pid": 30, "ptype": "PSET"}]
    assert auto.extra == []


def test_an_appended_switch_moves_the_count_that_describes_it() -> None:
    # The count is not data: left behind, it would have the next reader take the
    # card after the list as part of it.
    deck = DynaParser.read_string(_SRC)
    auto = deck.filter("*DEFORMABLE_TO_RIGID_AUTOMATIC")[0]
    auto.to_rigid.append({"pid": 99, "lrb": 0, "ptype": "PART"})
    out = deck.write_string()
    assert "         3         1" in out                     # D2R is 3 now
    reread = DynaParser.read_string(out).filter("*DEFORMABLE_TO_RIGID_AUTOMATIC")[0]
    assert reread.d2r == 3 and reread.to_rigid[-1]["pid"] == 99


def test_a_blank_count_over_an_empty_list_stays_blank() -> None:
    # The restart case: one card, no switches, which is how a deck asks for the
    # memory a later restart needs. Writing a 0 where the deck left a blank would
    # be a change made for nothing.
    src = ("*KEYWORD\n*DEFORMABLE_TO_RIGID_AUTOMATIC\n"
           + _c10(20, 0) + _c10(0, 0, 0) + "*END\n")
    deck = DynaParser.read_string(src)
    auto = deck.filter("*DEFORMABLE_TO_RIGID_AUTOMATIC")[0]
    assert auto.to_rigid == [] and auto.to_deformable == []
    assert deck.write_string() == src


def test_a_switch_names_a_part_or_a_part_set_by_its_ptype() -> None:
    # Per card, as on a *DEFINE_FRICTION pair: PART moves with the parts, PSET
    # with the part sets, and neither with the other.
    deck = DynaParser.read_string(_SRC)
    auto = deck.filter("*DEFORMABLE_TO_RIGID_AUTOMATIC")[0]
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART])
    assert [(s.pid, s.lrb) for s in _switches(deck)] == [(117, 120), (18, 0)]
    assert [row["pid"] for row in auto.to_rigid] == [117, 18]
    assert [row["pid"] for row in auto.to_deformable] == [30]
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.PART_SET])
    assert [row["pid"] for row in auto.to_rigid] == [117, 1018]
    assert [row["pid"] for row in auto.to_deformable] == [1030]


def test_a_switch_set_id_and_the_set_it_is_paired_with_move_together() -> None:
    deck = DynaParser.read_string(_SRC)
    auto = deck.filter("*DEFORMABLE_TO_RIGID_AUTOMATIC")[0]
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.SWITCH_SET])
    assert (auto.swset, auto.relsw) == (1020, 1010)


def test_entno_is_reported_because_it_cannot_follow_a_remap() -> None:
    # For a rigid wall it is a position in the deck rather than an id, and for a
    # contact an id of a kind nothing here moves -- so a merge can invalidate it
    # and no arithmetic can fix it. Said, rather than passed over.
    deck = DynaParser.read_string(_SRC)
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert not report.complete
    assert any("entno" in s.what for s in report.skipped)
    # ... and a switch set that watches nothing is silent about it.
    quiet = DynaParser.read_string(
        "*KEYWORD\n*DEFORMABLE_TO_RIGID_AUTOMATIC\n"
        + _c10(20, 0) + _c10(0, 0, 0) + "*END\n")
    assert ids.remap_ids(quiet.keywords, ids.offset(1000)).complete
