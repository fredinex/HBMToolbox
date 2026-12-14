"""*CONTROL_* keywords: support, verbatim cards, and the optional-card write rule."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_control_keywords_supported() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*CONTROL_TERMINATION\n      30.0\n"
        "*CONTROL_ACCURACY\n         1         1\n"
        "*CONTROL_PARALLEL\n         4\n*END\n"
    )
    assert deck.unsupported_names == []
    assert {kw.name for kw in deck if kw.name.startswith("*CONTROL_")} == {
        "*CONTROL_TERMINATION", "*CONTROL_ACCURACY", "*CONTROL_PARALLEL",
    }
    assert deck.filter("*CONTROL_TERMINATION")[0].cards.rows == [[30.0]]


def test_flag_only_control_keywords() -> None:
    # *CONTROL_MPP_IO_* keywords carry no card data. Input order is scrambled;
    # the writer emits them in the canonical export order (section 6).
    src = (
        "*KEYWORD\n"
        "*CONTROL_MPP_IO_NODUMP\n"
        "*CONTROL_MPP_IO_LSTC_REDUCE\n"
        "*CONTROL_MPP_IO_NOBEAMOUT\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    assert deck.filter("*CONTROL_MPP_IO_NODUMP")[0].cards.rows == []
    assert deck.write_string() == (
        "*KEYWORD\n"
        "*CONTROL_MPP_IO_LSTC_REDUCE\n"
        "*CONTROL_MPP_IO_NOBEAMOUT\n"
        "*CONTROL_MPP_IO_NODUMP\n*END\n"
    )


def test_control_mat_fields() -> None:
    # the manual's card: MAEF, a blank column, UMCHK, OLDINTP
    src = "*KEYWORD\n*CONTROL_MAT\n         1                   0         1\n*END\n"
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    cm = deck.filter("*CONTROL_MAT")[0]
    assert (cm.values["maef"], cm.values["umchk"], cm.values["oldintp"]) == (1, 0, 1)
    assert deck.write_string() == src


def test_set_title_creates_and_updates() -> None:
    # set_title adds a *TITLE when absent...
    deck = DynaParser.read_string("*KEYWORD\n*CONTROL_TERMINATION\n      30.0\n*END\n")
    assert deck.title is None
    deck.set_title("crash model A")
    assert deck.title == "crash model A"
    # the writer emits *TITLE in its canonical slot (just after *KEYWORD)
    assert deck.write_string() == (
        "*KEYWORD\n*TITLE\ncrash model A\n"
        "*CONTROL_TERMINATION\n      30.0\n*END\n"
    )
    # ...and updates the existing one in place (no duplicate *TITLE)
    deck.set_title("crash model B")
    assert deck.title == "crash model B"
    assert sum(kw.name == "*TITLE" for kw in deck) == 1


def test_set_title_overwrites_parsed_title() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*TITLE\nold heading\n*END\n")
    assert deck.title == "old heading"
    deck.set_title("new heading")
    assert deck.write_string() == "*KEYWORD\n*TITLE\nnew heading\n*END\n"


def test_required_cards_always_written() -> None:
    # *CONTROL_CONTACT keeps its two required cards even when all-zero.
    src = (
        "*KEYWORD\n*CONTROL_CONTACT\n"
        "       0.1       0.0\n"
        "         0         0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.write_string() == src


def test_trailing_zero_optional_card_dropped() -> None:
    # An all-zero optional card at the end is not written.
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_SHELL\n"
        "      20.0         0        -1\n"   # card 1 (required)
        "         0         0\n"             # card 2 (optional, all zero) -> dropped
        "*END\n"
    )
    assert deck.write_string() == (
        "*KEYWORD\n*CONTROL_SHELL\n      20.0         0        -1\n*END\n"
    )


def test_preceding_optional_cards_written_when_later_card_has_value() -> None:
    # Card 2 is all-zero but card 3 has a value, so card 2 must be written too.
    src = (
        "*KEYWORD\n*CONTROL_OUTPUT\n"
        "         0         3\n"   # card 1 (required)
        "         0         0\n"   # card 2 (optional, all zero) -> kept (card 3 follows)
        "       5.0\n"             # card 3 (optional, has value)
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.write_string() == src


def test_control_mpp_io_nofull_is_a_flag() -> None:
    text = "*KEYWORD\n*CONTROL_MPP_IO_NOFULL\n*END\n"
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    assert deck.filter("*CONTROL_MPP_IO_NOFULL")[0].name == "*CONTROL_MPP_IO_NOFULL"
    assert deck.write_string() == text          # no parameters: presence is the flag


def test_control_mpp_decomposition_transformation_list() -> None:
    # An arbitrary-length operation list; only VEC3/C2R/S2R/MAT carry the V7..V9
    # card, so the parser must not swallow the next operation as a second card.
    text = ("*KEYWORD\n*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION\n"
            "RX              45.0\n"
            "SY               2.0\n"
            "C2R              0.0       0.0       0.0       1.0       0.0       0.0\n"
            "       0.0       0.0       1.0\n"
            "RZ              90.0\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    kw = deck.filter("*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION")[0]
    assert [t["type"] for t in kw.transformations] == ["RX", "SY", "C2R", "RZ"]
    assert kw.transformations[0]["v1"] == 45.0
    assert kw.transformations[1]["v1"] == 2.0
    # the two-card type keeps V7..V9, the single-card ones never gained them
    assert (kw.transformations[2]["v7"], kw.transformations[2]["v8"],
            kw.transformations[2]["v9"]) == (0.0, 0.0, 1.0)
    assert "v7" not in kw.transformations[3]
    assert kw.transformations[3]["v1"] == 90.0     # RZ was not eaten as a V7 card
    assert deck.write_string() == text


def test_control_mpp_decomposition_transformation_builder() -> None:
    from HBMToolbox.DynaParser.keywords.control import (
        ControlMppDecompositionTransformation as T,
    )

    kw = T("*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION")
    kw.add_transformation("rx", 45.0).add_transformation(
        "C2R", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert [t["type"] for t in kw.transformations] == ["RX", "C2R"]   # upper-cased
    lines = kw.write()
    assert len(lines) == 4                       # keyword + RX + C2R + its V7..V9 card
    deck = DynaParser.read_string("*KEYWORD\n" + "\n".join(lines) + "\n*END\n")
    back = deck.filter("*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION")[0]
    assert [t["type"] for t in back.transformations] == ["RX", "C2R"]
    assert back.transformations[1]["v9"] == 1.0


def test_control_mpp_decomposition_transformation_never_writes_a_blank_card() -> None:
    # A two-card TYPE whose V7..V9 card is missing (truncated deck, or built by
    # hand) must still emit a real card: an empty line would terminate this
    # keyword's operation list and silently drop everything after it.
    text = ("*KEYWORD\n*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION\n"
            "RX              45.0\n"
            "C2R              1.0\n*END\n")
    out = DynaParser.read_string(text).write_string()
    assert not any(not line.strip() for line in out.splitlines())
    assert "       0.0       0.0       0.0" in out       # zero-filled, not blank
    # and the result still reads back as the same two operations, idempotently
    deck = DynaParser.read_string(out)
    kw = deck.filter("*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION")[0]
    assert [t["type"] for t in kw.transformations] == ["RX", "C2R"]
    assert deck.write_string() == out


def test_a_control_field_is_read_and_written_as_an_attribute():
    # ``kw.endtim = 0.15`` used to set a Python attribute and leave the card as
    # it was -- the deck then wrote the old end time without a word
    from HBMToolbox.DynaParser import read_string

    deck = read_string("*KEYWORD\n*CONTROL_TERMINATION\n      0.01\n*END\n")
    kw = deck.filter("*CONTROL_TERMINATION")[0]
    assert kw.endtim == 0.01
    kw.endtim = 0.15
    kw.values["dtmin"] = 0.1
    assert kw.values["endtim"] == 0.15 and "0.15" in deck.write_string()
    import pytest

    with pytest.raises(KeyError, match="has no field 'frob'"):
        kw.values["frob"] = 1
    with pytest.raises(AttributeError):
        _ = kw.frob


def test_control_require_revision_list() -> None:
    # Any number of cards; a blank RELEASE admits every branch split off later.
    text = ("*KEYWORD\n*CONTROL_REQUIRE_REVISION\n"
            "R6.1           79315\n"
            "R7.0           78310\n"
            "               78304\n"
            "R13.0                      123\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    kw = deck.filter("*CONTROL_REQUIRE_REVISION")[0]
    assert [(r["release"], r["svnrev"], r["gitrev"]) for r in kw.revisions] == [
        ("R6.1", 79315, None), ("R7.0", 78310, None), (None, 78304, None),
        ("R13.0", None, 123)]
    assert deck.write_string() == text


def test_control_require_revision_free_format_and_builder() -> None:
    from HBMToolbox.DynaParser.keywords.control import ControlRequireRevision

    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_REQUIRE_REVISION\nR6.1,79315\n,,1234\n*END\n")
    kw = deck.filter("*CONTROL_REQUIRE_REVISION")[0]
    assert [(r["release"], r["svnrev"], r["gitrev"]) for r in kw.revisions] == [
        ("R6.1", 79315, None), (None, None, 1234)]
    built = ControlRequireRevision().add_revision("R16.0", gitrev=7).add_revision()
    lines = built.write()
    assert lines[1] == "R16.0".ljust(10) + " " * 10 + "7".rjust(10)
    assert all(line.strip() for line in lines)       # an empty card would end the list
    back = DynaParser.read_string("*KEYWORD\n" + "\n".join(lines) + "\n*END\n")
    assert len(back.filter("*CONTROL_REQUIRE_REVISION")[0].revisions) == 2


def _curves(*ids: int) -> str:
    return "".join(f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"
                   for i in ids)


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)

def test_control_timestep_lctm_and_accuracy_pidosu_are_references() -> None:
    def build(lctm, pidosu) -> str:
        return ("*KEYWORD\n" + _curves(7)
                + "*SET_PART_LIST\n" + _card(4) + _card(1) + "*PART\nx\n" + _card(1, 1, 1)
                + "*CONTROL_TIMESTEP\n" + _card(0.0, 0.9, 0, 0, 0, lctm)
                + "*CONTROL_ACCURACY\n" + _card(0, 0, pidosu) + "*END\n")
    deck = DynaParser.read_string(build(7, 4))
    deck.renumber_references("curve", 7, 70)
    deck.renumber_references("part_set", 4, 40)
    assert deck.filter("*CONTROL_TIMESTEP")[0].values["lctm"] == 70
    assert deck.filter("*CONTROL_ACCURACY")[0].values["pidosu"] == 40
    assert _missing(build(99, 0), "curve") == [99]
    assert _missing(build(7, 98), "part_set") == [98]
    assert _missing(build(7, 4), "curve") == []
    assert _missing(build(0, 0), "curve") == []
    assert _missing(build(0, 0), "part_set") == []


def test_control_references_are_moved_by_remap_ids() -> None:
    from HBMToolbox.DynaParser.model import ids
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTROL_TIMESTEP\n" + _card(0.0, 0.9, 0, 0, 0, 7) + "*END\n")
    kw = deck.filter("*CONTROL_TIMESTEP")[0]
    ids.remap_ids([kw], ids.offset(100), kinds=[ids.CURVE])
    assert kw.values["lctm"] == 107
