"""The protocol of the ``*CONTROL_*`` keywords (control_protocol.py): conditional
cards, repeated rows, text cards, flags, free text, options, the audit."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords import control_forming as forming
from HBMToolbox.DynaParser.keywords import control_mpp as mpp
from HBMToolbox.DynaParser.keywords.control import (
    Choice,
    ControlMppDecompositionTransformation,
    ControlRequireRevision,
    _cf,
    _ControlKeyword,
    _text_card,
)
from HBMToolbox.DynaParser.keywords.control_protocol import (
    check_declaration,
    control_classes,
    has_option,
    unnamed_cards,
)


def c(*values, width=10) -> str:
    return "".join(" " * width if v is None else f"{v:>{width}}" for v in values).rstrip()


# -- synthetic keywords, one per feature -------------------------------------------

class Conditional(_ControlKeyword):
    """Card 2 follows MODE: 1 -> (a, b), 2 -> (x, y, z), else none."""

    keyword = "*CONTROL_T_COND"
    CARDS = [_cf("mode", "common")]
    CONTROLLING = ("mode",)

    @classmethod
    def active_cards(cls, values, name=""):
        mode = values.get("mode")
        extra = {1: [_cf("a", "b")], 2: [_cf("x", "y", "z")]}.get(mode, [])
        return [*cls.CARDS, *extra]


class Listing(_ControlKeyword):
    """A count card, then PAIRS sets of one card each; one more set card kind by TYPE."""

    keyword = "*CONTROL_T_LIST"
    CARDS = [_cf("n")]
    ROW_COUNT = "n"
    ROW_CARDS = (_cf("kind", "v1", "v2"),)
    CARD_B = _cf("w1", "w2")

    @classmethod
    def row_cards(cls, first, name=""):
        return (*cls.ROW_CARDS, cls.CARD_B) if first.get("kind") == 9 else cls.ROW_CARDS


class ToTheEnd(_ControlKeyword):
    keyword = "*CONTROL_T_END"
    compare_singleton = False
    ROW_CARDS = (_cf("pid", "ts"),)


class Texts(_ControlKeyword):
    keyword = "*CONTROL_T_TEXT"
    OPTIONS = ("_ITER",)
    REQUIRED_BY_OPTION = {"_ITER": 1}
    CARDS = [_text_card("path"), _cf("tol")]
    OPTION_CARDS = {"_ITER": [_text_card("iterfile")]}
    REQUIRED = 1


class Switch(_ControlKeyword):
    keyword = "*CONTROL_T_SWITCH"
    NO_CARDS = True


class Prose(_ControlKeyword):
    keyword = "*CONTROL_T_PROSE"
    FREE_TEXT = True


class Picking(_ControlKeyword):
    """Sets of a head card and moves; a move is a rotation (1) or a translation (2)."""

    keyword = "*CONTROL_T_PICK"
    ROW_CARDS = (_cf("pid", "nmove"),)

    @classmethod
    def row_cards(cls, first, name=""):
        def move(k):
            return Choice(0, {1: _cf(f"t{k}", f"ax{k}", f"ay{k}"), 2: _cf(f"t{k}", f"dx{k}")})

        return (cls.ROW_CARDS[0], *(move(k) for k in range(1, (first.get("nmove") or 0) + 1)))


def read(cls, *lines, name=None):
    name = name or cls.keyword
    return cls.from_block(name, name, list(lines))


# -- conditional cards ---------------------------------------------------------------

def test_the_layout_follows_a_value_and_names_the_cards_per_variant() -> None:
    kw = read(Conditional, c(1, 5), c(7, 8))
    assert (kw.mode, kw.common, kw.a, kw.b) == (1, 5, 7, 8)
    kw = read(Conditional, c(2, 5), c(7, 8, 9))
    assert (kw.x, kw.y, kw.z) == (7, 8, 9)
    assert "a" not in kw.values                           # the card of another variant
    with pytest.raises(AttributeError):
        kw.a  # noqa: B018
    assert read(Conditional, c(3, 5)).write() == ["*CONTROL_T_COND", c(3, 5)]


def test_the_cards_are_read_as_their_variant_when_the_line_is_text() -> None:
    kw = read(Conditional, c(1, 5), c(7, 8))
    assert unnamed_cards(kw) == []
    assert unnamed_cards(read(Conditional, c(3, 5), c(7, 8))) == [(1, c(7, 8))]


def test_changing_a_controlling_value_relays_the_cards() -> None:
    kw = read(Conditional, c(1, 5), c(7, 8))
    kw.mode = 2
    assert kw.values.get("x") is None and kw.common == 5
    kw.x, kw.z = 1.5, 2.5
    assert kw.write() == ["*CONTROL_T_COND", c(2, 5), c(1.5, None, 2.5)]
    kw.mode = 3
    assert kw.write() == ["*CONTROL_T_COND", c(3, 5)]
    both = read(Conditional, c(1, 5), c(7, 8))
    both.values.update({"mode": 2, "x": 4})                 # new layout, its field in one go
    assert both.write()[2] == c(4)
    with pytest.raises(KeyError):
        both.values["a"] = 1                                # not in this layout


def test_unchanged_cards_are_written_as_read() -> None:
    lines = [c(1, "1.0E+20"), "       7.0     8e-3"]
    kw = read(Conditional, *lines)
    assert kw.write() == ["*CONTROL_T_COND", *lines]
    kw.common = 2.5
    assert kw.write()[1] == c(1, 2.5) and kw.write()[2] == lines[1]


def test_field_names_of_the_active_layout_only_decide_getattr() -> None:
    kw = read(Conditional, c(2, 5), c(7, 8, 9))
    assert kw.values.keys() == {"mode": 0, "common": 0, "x": 0, "y": 0, "z": 0}.keys()
    with pytest.raises(AttributeError):
        kw.nonsense  # noqa: B018


# -- repeated cards ------------------------------------------------------------------

def test_rows_run_to_the_next_keyword_and_are_dicts() -> None:
    kw = read(ToTheEnd, c(1, 0.5), c(2, 0.25))
    assert kw.rows == [{"pid": 1, "ts": 0.5}, {"pid": 2, "ts": 0.25}]
    assert len(kw.rows) == 2 and kw.rows[1]["ts"] == 0.25
    assert kw.write() == ["*CONTROL_T_END", c(1, 0.5), c(2, 0.25)]


def test_rows_are_settable_appendable_and_removable() -> None:
    kw = read(ToTheEnd, c(1, 0.5), c(2, 0.25))
    kw.rows[0]["ts"] = 0.75
    kw.rows.append({"pid": 3})
    kw.rows.insert(1, {"pid": 9, "ts": 1.0})
    del kw.rows[2]
    assert kw.write() == ["*CONTROL_T_END", c(1, 0.75), c(9, 1.0), c(3)]
    kw.rows = [{"pid": 4, "ts": 2.0}]
    assert kw.write() == ["*CONTROL_T_END", c(4, 2.0)]
    with pytest.raises(KeyError):
        kw.rows.append({"nope": 1})
    with pytest.raises(KeyError):
        kw.rows[0]["nope"] = 1
    assert read(ToTheEnd).rows == []


def test_untouched_rows_are_written_as_read() -> None:
    lines = [c(1, "5.0E-3"), c(2, 0.0), c(0, 0.0)]
    kw = read(ToTheEnd, *lines)
    kw.rows[1]["pid"] = 5
    assert kw.write()[1:] == [lines[0], c(5, 0.0), lines[2]]        # an all-zero last row stays


def test_the_count_is_a_field_and_extra_cards_are_unnamed() -> None:
    kw = read(Listing, c(2), c(1, 2.0, 3.0), c(2, 4.0), c(5, 6))
    assert len(kw.rows) == 2 and kw.rows[1] == {"kind": 2, "v1": 4.0, "v2": None}
    assert unnamed_cards(kw) == [(3, c(5, 6))]
    assert kw.write() == ["*CONTROL_T_LIST", c(2), c(1, 2.0, 3.0), c(2, 4.0), c(5, 6)]
    kw.rows.append({"kind": 3})
    assert kw.n == 3                                                 # the count follows


def test_a_set_may_have_more_cards_when_its_first_says_so() -> None:
    kw = read(Listing, c(2), c(9, 1.0, 2.0), c(7, 8), c(3, 5.0))
    assert [dict(r) for r in kw.rows] == [
        {"kind": 9, "v1": 1.0, "v2": 2.0, "w1": 7, "w2": 8}, {"kind": 3, "v1": 5.0, "v2": None}]
    kw.rows[1]["kind"] = 9                      # the set grows a card
    assert "w1" in kw.rows[1]
    kw.rows[1]["w2"] = 4
    assert kw.write()[1:] == [c(2), c(9, 1.0, 2.0), c(7, 8), c(9, 5.0), c(None, 4)]
    kw.rows[0]["kind"] = 1                      # and the first one loses its card
    assert "w1" not in kw.rows[0] and len(kw.rows) == 2
    assert kw.write()[1:] == [c(2), c(1, 1.0, 2.0), c(9, 5.0), c(None, 4)]


def test_a_choice_picks_the_card_by_its_own_first_column() -> None:
    kw = read(Picking, c(1, 2), c(1, 0.1, 0.2), c(2, 5.0))
    assert kw.rows[0] == {"pid": 1, "nmove": 2, "t1": 1, "ax1": 0.1, "ay1": 0.2,
                          "t2": 2, "dx2": 5.0}
    kw.rows[0]["t2"] = 1                        # a rotation now: its fields are other ones
    assert "dx2" not in kw.rows[0] and "ax2" in kw.rows[0]
    assert kw.write()[1:] == [c(1, 2), c(1, 0.1, 0.2), c(1)]


def test_rows_can_be_added_to_a_choice_keyword() -> None:
    kw = read(Picking)
    kw.rows.append({"pid": 4, "nmove": 1, "t1": 2, "dx1": 9.0})
    assert kw.write() == ["*CONTROL_T_PICK", c(4, 1), c(2, 9.0)]


# -- text cards, flags, free text, options ----------------------------------------------

def test_a_text_card_is_not_cut_into_columns() -> None:
    path = "/run 1/with spaces/a long file name.dat"
    kw = read(Texts, path, c(0.5))
    assert kw.path == path and kw.tol == 0.5
    assert kw.write() == ["*CONTROL_T_TEXT", path, c(0.5)]
    kw.path = "other file.k"
    assert kw.write()[1] == "other file.k"


def test_option_cards_and_the_options_toggles() -> None:
    assert Texts.option_suffixes() == ["_ITER"]
    assert len(Texts.active_cards({}, "*CONTROL_T_TEXT")) == 2
    assert len(Texts.active_cards({}, "*CONTROL_T_TEXT_ITER")) == 3
    kw = read(Texts, "a.k", c(0.5), "iter base", name="*CONTROL_T_TEXT_ITER")
    assert kw.iterfile == "iter base"
    assert kw.write()[3] == "iter base"
    assert Texts.required_cards({}, "*CONTROL_T_TEXT_ITER") == 2
    assert has_option("*X_SET_POSITIVE", "_SET") and not has_option("*X_SETTING", "_SET")


def test_a_flag_has_no_cards_and_free_text_is_kept_verbatim() -> None:
    assert read(Switch).write() == ["*CONTROL_T_SWITCH"]
    body = ["a { b }", "  $ comment", "", "c"]
    kw = read(Prose, *body)
    assert kw.lines == body and kw.write() == ["*CONTROL_T_PROSE", *body]
    assert unnamed_cards(kw) == []


# -- the protocol in the real keywords ---------------------------------------------------

def test_the_transformation_list_is_rows_with_a_second_card_by_type() -> None:
    kw = ControlMppDecompositionTransformation.from_block(
        "*X", "*X", ["RX              45.0", "C2R              0.0",
                     "       0.0       0.0       1.0"])
    assert [r["type"] for r in kw.rows] == ["RX", "C2R"]
    assert kw.transformations[1]["v9"] == 1.0 and "v7" not in kw.transformations[0]
    kw.rows[0]["type"] = "MAT"                  # a two-card type: the card appears
    assert "v9" in kw.rows[0]
    assert all(line.strip() for line in kw.write())
    kw.add_transformation("SX", 2.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0)
    assert "v7" not in kw.rows[2]


def test_the_revision_list_is_rows() -> None:
    kw = ControlRequireRevision().add_revision("R16.0", gitrev=7).add_revision()
    assert kw.revisions == [{"release": "R16.0", "svnrev": None, "gitrev": 7},
                            {"release": None, "svnrev": None, "gitrev": None}]
    assert all(line.strip() for line in kw.write())


def test_tipping_sets_pick_their_move_cards() -> None:
    kw = forming.ControlFormingTipping.from_block(
        "*X", "*X", [c(1, 1, 1, 1, 2), c(1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 23.0),
                     c(2, 12.0, -6.0, 91.0), c(2, 2, 0, 0, -6)]
        + [f"{k:8d}{1.5:16.4f}{2.5:16.4f}{3.5:16.4f}" for k in range(1, 7)])
    first, second = kw.rows
    assert first["dista1"] == 23.0 and first["dx2"] == 12.0 and "p1" not in first
    assert second["p6"] == 6 and second["z3"] == 3.5
    second["nmove"] = 0
    assert len(kw.write()) == 1 + 3 + 1


def test_mpp_text_and_pfile() -> None:
    kw = mpp.ControlMppDecompositionFile.from_block("*X", "*X", ["  decomp file.bin"])
    assert kw.name == "*X" and kw.values["name"] == "decomp file.bin"
    assert kw.write() == ["*X", "  decomp file.bin"]
    pfile = mpp.ControlMppPfile.from_block("*X", "*X", ["a", "", "b"])
    assert pfile.FREE_TEXT and pfile.lines == ["a", "", "b"]


def test_a_deck_with_rows_round_trips_and_edits() -> None:
    text = ("*KEYWORD\n*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS\n"
            + c(7, 0, 4, 2, 16) + "\n" + c(3, 11) + "\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.keywords[1]
    assert deck.write_string() == text
    kw.rows[1]["nproc"] = 8
    assert kw.write()[2] == c(3, 11, 8)


# -- the audit -----------------------------------------------------------------------------

def test_every_control_class_declares_its_cards_consistently() -> None:
    problems = {cls.__name__: check_declaration(cls) for cls in control_classes()}
    assert {k: v for k, v in problems.items() if v} == {}


def test_every_control_class_is_on_the_protocol() -> None:
    off = [cls.__name__ for cls in control_classes() if not issubclass(cls, _ControlKeyword)]
    assert off == []


def test_the_audit_catches_a_class_without_cards() -> None:
    class Bare(_ControlKeyword):
        keyword = "*CONTROL_T_BARE"

    class Both(_ControlKeyword):
        keyword = "*CONTROL_T_BOTH"
        NO_CARDS = True
        CARDS = [_cf("a")]

    assert check_declaration(Bare) and check_declaration(Both)
    assert check_declaration(Switch) == [] and check_declaration(Prose) == []


def test_every_control_keyword_reads_empty_and_writes_its_name() -> None:
    for cls in control_classes():
        kw = cls.from_block(cls.keyword, cls.keyword, [])
        assert kw.write()[0] == cls.keyword, cls.__name__
        assert unnamed_cards(kw) == []


def test_the_audit_lists_cards_no_declaration_names() -> None:
    """A card beyond the declared ones shows up in ``unnamed_cards``; a named one does not."""
    from HBMToolbox.DynaParser.keywords.control import ControlSolid

    kw = ControlSolid.from_block("*X", "*X", [c(1), c(1, 2, 3, width=8), c(1, 2, 3)])
    assert unnamed_cards(kw) == []                      # cards 1-3 are all named now
    kw = ControlSolid.from_block("*X", "*X", [c(1), c(1, 2, 3, width=8), c(1, 2, 3), c(7)])
    assert [i for i, _ in unnamed_cards(kw)] == [3]
