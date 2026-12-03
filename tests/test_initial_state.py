"""``*INITIAL_STRAIN_*`` / ``*INITIAL_STRESS_*`` -- the state a dynain carries."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids


def _c(*values, width: int = 10) -> str:
    """One card of fixed-width fields; an empty string leaves a column blank."""
    return "".join(f"{value:>{width}}" for value in values).rstrip() + "\n"


def test_a_solid_stress_block_splits_into_one_keyword_per_element() -> None:
    # The card counts on card 1 are what separates one element's cards from the
    # next one's; nothing in the cards themselves says where the boundary is.
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
           + _c(17, 2) + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + _c(110.0, 22.0, 33.0, 0.0, 0.0, 0.0, 0.016)
           + _c(18, 1) + _c(200.0, 40.0, 60.0, 0.0, 0.0, 0.0, 0.030)
           + "*END\n")
    deck = DynaParser.read_string(src)
    first, second = deck.filter("*INITIAL_STRESS_SOLID")
    assert (first.eid, first.nint) == (17, 2)
    assert [row["sigxx"] for row in first.rows("stress")] == [100.0, 110.0]
    assert (second.eid, second.rows("stress")[0]["sigxx"]) == (18, 200.0)
    assert deck.write_string() == src


def test_the_large_format_reads_history_variables_off_their_own_cards() -> None:
    # LARGE puts the first three history variables on the second stress card and
    # five per card after that, so NHISV decides how many cards an element has.
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
           + _c(17, 1, 6, 1)                                   # nint 1, nhisv 6, large
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, width=16)
           + _c(0.0, 0.015, 1.0, 2.0, 3.0, width=16)
           + _c(4.0, 5.0, 6.0, width=16)
           + _c(18, 1) + _c(200.0, 40.0, 60.0, 0.0, 0.0, 0.0, 0.03)
           + "*END\n")
    deck = DynaParser.read_string(src)
    large, small = deck.filter("*INITIAL_STRESS_SOLID")
    assert large.rows("stress")[0]["sigxx"] == 100.0
    assert large.rows("stress")[1]["hisv1"] == 1.0
    assert [row["hisv3"] for row in large.rows("hisv")] == [6.0]
    assert small.eid == 18                                    # the split held
    assert deck.write_string() == src


def test_a_shell_block_counts_its_points_in_two_directions() -> None:
    src = ("*KEYWORD\n*INITIAL_STRESS_SHELL\n"
           + _c(17, 1, 3)                                      # nplane 1 x nthick 3
           + _c(-1.0, 100.0, 20.0, 0.0, 10.0, 0.0, 0.0, 0.015)
           + _c(0.0, 110.0, 22.0, 0.0, 11.0, 0.0, 0.0, 0.016)
           + _c(1.0, 120.0, 24.0, 0.0, 12.0, 0.0, 0.0, 0.017)
           + "*END\n")
    deck = DynaParser.read_string(src)
    shell = deck.filter("*INITIAL_STRESS_SHELL")[0]
    assert shell.points == 3
    assert [row["t"] for row in shell.rows("stress")] == [-1.0, 0.0, 1.0]
    assert deck.write_string() == src


def test_a_shell_strain_block_defaults_to_the_inner_and_outer_point() -> None:
    # NPLANE and NTHICK blank -- and always under _SET, where they are not read
    # -- means the two points a shell is post-processed at.
    src = ("*KEYWORD\n*INITIAL_STRAIN_SHELL_SET\n" + _c(9)
           + _c(0.01, 0.002, 0.003, 0.0, 0.0, 0.0, -1.0)
           + _c(0.012, 0.002, 0.003, 0.0, 0.0, 0.0, 1.0)
           + "*END\n")
    deck = DynaParser.read_string(src)
    strain = deck.filter("*INITIAL_STRAIN_SHELL")[0]
    assert strain.is_set and strain.points == 2
    assert [row["epsxx"] for row in strain.rows("strain")] == [0.01, 0.012]
    assert deck.write_string() == src


def test_a_beam_stress_block_reads_its_axes_cards() -> None:
    src = ("*KEYWORD\n*INITIAL_STRESS_BEAM\n"
           + _c(17, 2, 1, 0, 0, 0, 12)                         # npts 1, naxes 12
           + _c(100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.015)
           + _c(1.0, 0.0, 0.0, 0.0, 1.0, width=16)
           + _c(0.0, 0.0, 0.0, 1.0, 0.0, width=16)
           + _c(0.0, 0.0, width=16)
           + "*END\n")
    deck = DynaParser.read_string(src)
    beam = deck.filter("*INITIAL_STRESS_BEAM")[0]
    assert beam.naxes == 12
    assert len(beam.rows("axes")) == 3 and beam.rows("axes")[0]["ax1"] == 1.0
    assert deck.write_string() == src


def test_the_element_a_state_belongs_to_follows_a_renumber() -> None:
    # The point of one keyword object per element: a dynain's state stays
    # attached to the element it initialises.
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n" + _c(17, 1)
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + "*INITIAL_STRESS_SOLID_SET\n" + _c(3, 1)
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + "*END\n")
    deck = DynaParser.read_string(src)
    element, by_set = deck.filter("*INITIAL_STRESS_SOLID")
    report = ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.ELEMENT])
    assert report.complete
    assert (element.eid, by_set.eid) == (117, 3)              # the set id stayed
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.SOLID_SET])
    assert (element.eid, by_set.eid) == (117, 1003)


def test_a_preload_section_names_its_section_curve_set_and_vector() -> None:
    src = ("*KEYWORD\n*INITIAL_STRESS_SECTION\n" + _c(1, 3, 42, 7, 9) + "*END\n")
    deck = DynaParser.read_string(src)
    preload = deck.filter("*INITIAL_STRESS_SECTION")[0]
    assert (preload.issid, preload.csid, preload.lcid) == (1, 3, 42)
    assert deck.write_string() == src
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert report.complete
    assert (preload.csid, preload.lcid, preload.psid, preload.vid) == (103, 142, 107, 109)


def test_a_foam_reference_geometry_reads_its_ramp_card() -> None:
    src = ("*KEYWORD\n*INITIAL_FOAM_REFERENCE_GEOMETRY_RAMP\n" + _c(10)
           + "       1             1.0             0.0             0.0\n*END\n")
    deck = DynaParser.read_string(src)
    foam = deck.filter("*INITIAL_FOAM_REFERENCE_GEOMETRY")[0]
    assert foam.is_ramp and foam.ndtrrg == 10
    assert foam.rows.column("x").tolist() == [1.0]
    assert deck.write_string() == src


def test_initial_stresses_are_converted_and_history_variables_reported() -> None:
    # A stress is a stress; a history variable is whatever the material stored,
    # so it is reported rather than scaled as something it might not be.
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string(
        "*KEYWORD\n*INITIAL_STRESS_SOLID\n" + _c(17, 1, 1, 1)
        + _c(100.0, 20.0, 30.0, 0.0, 0.0, width=16)
        + _c(0.0, 0.015, 7.0, 0.0, 0.0, width=16)
        + "*END\n")
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    solid = deck.filter("*INITIAL_STRESS_SOLID")[0]
    assert solid.rows("stress")[0]["sigxx"] == 0.1            # t-mm-s -> kg-mm-ms
    assert solid.rows("stress")[1]["eps"] == 0.015            # a strain is a ratio
    assert solid.rows("stress")[1]["hisv1"] == 7.0            # left alone ...
    assert any("HISV1" in s.what for s in report.skipped)     # ... and said so


def test_a_count_that_asks_for_cards_that_are_not_there_is_refused() -> None:
    """A deck whose counts do not match its cards is refused while reading.

    Reading what is there would write back fewer cards than card 1 announces,
    and the next read would take the following element's first card as this
    one's last -- a deck that comes back meaning something else, with nothing
    said. The field-level errors are already refused this way, with the keyword
    and the line named; a card that is not there is the same kind of broken
    input.
    """
    import pytest

    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n" + _c(17, 2)     # says two points
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)         # ... gives one
           + _c(18, 1) + _c(200.0, 40.0, 60.0, 0.0, 0.0, 0.0, 0.03)
           + "*END\n")
    with pytest.raises(ValueError) as raised:
        DynaParser.read_string(src)
    message = str(raised.value)
    assert "*INITIAL_STRESS_SOLID" in message          # which keyword ...
    assert "asks for" in message and "follow" in message
    # The phantom the reader ran out of cards on is named "EID 200" -- but 200
    # is element 18's own stress data, read as a card 1 because EID 17's count
    # was wrong. The message should name the actual cause, not just the symptom.
    assert "EID 200" in message
    assert "EID 17" in message


def test_the_cause_is_named_even_when_the_first_definition_is_the_bad_one() -> None:
    """The doubt about a definition's *own* card 1 has to be registered before
    its cards are read, not after: when the first definition in a block is the
    bad one, the read runs out of cards before anything would have been
    recorded, and the refusal then names no cause at all.

    Here the block starts mid-element -- the first line is a stress card, read
    as a card 1 giving the nonexistent "EID 100" -- so there is no earlier
    definition to blame and the card 1 itself is the only evidence there is.
    """
    import pytest

    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n"
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)
           + _c(110.0, 22.0)
           + "*END\n")
    with pytest.raises(ValueError) as raised:
        DynaParser.read_string(src)
    message = str(raised.value)
    assert "EID is written as a real" in message      # ... and why it is doubted
    assert "card 1" in message


def test_a_count_that_is_wrong_but_leaves_enough_lines_is_not_caught_silently() -> None:
    """A count that overshoots by exactly the next element's card count does not
    raise -- the reader re-syncs on a real card 1 two elements later -- but the
    element in between vanishes, its card 1 absorbed as data. This is the case
    the refusal above cannot catch; :mod:`Tools.cardcount` is what surfaces it.
    """
    src = ("*KEYWORD\n*INITIAL_STRESS_SOLID\n" + _c(17, 3)     # says three points
           + _c(100.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.015)         # ... gives one
           + _c(18, 1) + _c(200.0, 40.0, 60.0, 0.0, 0.0, 0.0, 0.03)
           + _c(19, 1) + _c(300.0, 50.0, 70.0, 0.0, 0.0, 0.0, 0.04)
           + "*END\n")
    deck = DynaParser.read_string(src)                 # no exception
    eids = [kw.eid for kw in deck.filter("*INITIAL_STRESS_SOLID")]
    assert eids == [17, 19]                             # element 18 is gone
    first = deck.filter("*INITIAL_STRESS_SOLID")[0]
    assert first.suspect_cards                          # ... but not unnoticed
    assert "18" in first.suspect_cards[0].raw


def _settled_deck() -> str:
    """Two solid elements, one per part, each carrying an initial stress."""
    return ("*KEYWORD\n*NODE\n"
            + "".join(f"{i:>8}{0.0:>16}{0.0:>16}{0.0:>16}\n" for i in range(1, 9))
            + "*ELEMENT_SOLID\n"
            + "".join(f"{v:>8}" for v in (1, 1, 1, 2, 3, 4, 5, 6, 7, 8)) + "\n"
            + "".join(f"{v:>8}" for v in (2, 2, 1, 2, 3, 4, 5, 6, 7, 8)) + "\n"
            + "*PART\np1\n" + _c(1, 1, 1) + "*PART\np2\n" + _c(2, 1, 1)
            + "*SECTION_SOLID\n" + _c(1, 1)
            + "*MAT_ELASTIC\n" + _c(1, 7.85e-9, 210000.0, 0.3)
            + "*INITIAL_STRESS_SOLID\n" + _c(1, 1)
            + _c(100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
            + "*INITIAL_STRESS_SOLID\n" + _c(2, 1)
            + _c(200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02)
            + "*END\n")


def test_a_reduction_keeps_the_state_of_the_elements_it_keeps() -> None:
    # A state card is bound to its element, not to a part -- read as a keyword
    # with no part id it was dropped, and a sub-model pulled out of a settled
    # deck came out with its geometry and without the stresses it was settled
    # into, silently.
    reduced = DynaParser.read_string(_settled_deck()).reduce(parts=[1])
    states = [kw for kw in reduced.keywords if kw.name == "*INITIAL_STRESS_SOLID"]
    assert [kw.eid for kw in states] == [1]                   # element 2 is gone
    assert states[0].rows("stress")[0]["sigxx"] == 100.0


def test_a_preload_curve_carries_a_stress_against_time() -> None:
    # *INITIAL_STRESS_SECTION names the curve that ramps the preload up. Without
    # a stated use the curve is reached by nothing and stays in the old units.
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string(
        "*KEYWORD\n*INITIAL_STRESS_SECTION\n" + _c(1, 3, 42)
        + "*DEFINE_CURVE\n" + _c(42) + "                 0.0               500.0\n"
        + "*END\n")
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    assert report.skipped == []
    curve = deck.filter("*DEFINE_CURVE")[0]
    assert curve.header["sfo"] == 0.001          # a stress, t-mm-s -> kg-mm-ms
    assert curve.header["sfa"] == 1000.0         # ... against a time, s -> ms
