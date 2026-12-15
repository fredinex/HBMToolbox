"""*ELEMENT_* columnar connectivity and trailing-zero suppression."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.element import (
    ElementShellKeyword,
    ElementSolidKeyword,
)


def test_shell_connectivity_and_dtype() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SHELL\n"
        "       1       7       1       2       3       4\n*END\n"
    )
    shell = deck.filter("*ELEMENT_SHELL")[0]
    assert shell.ids.tolist() == [1]
    assert shell.connectivity.dtype == np.int64
    # 4-node shell: N5..N8 present in storage as zeros...
    assert shell.connectivity.tolist() == [[1, 2, 3, 4, 0, 0, 0, 0]]
    # ...but dropped on write.
    assert deck.write_string().count("       0") == 0


def test_shell_thickness_option() -> None:
    src = (
        "*KEYWORD\n*ELEMENT_SHELL_THICKNESS\n"
        "      10       1       1       2       3       4\n"
        "             1.5             1.5             1.5             1.5             0.0\n"
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    shell = deck.filter("*ELEMENT_SHELL")[0]
    assert shell.is_thickness
    assert shell.ids.tolist() == [10]
    assert shell.thickness.column("thic1").tolist() == [1.5]
    assert deck.unsupported_names == []
    # Connectivity and thickness cards are interleaved on write.
    assert deck.write_string() == src


def test_element_discrete() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_DISCRETE\n"
        "       1       3       1       2       0             2.5       0             0.0\n"
        "*END\n"
    )
    disc = deck.filter("*ELEMENT_DISCRETE")[0]
    assert disc.ids.tolist() == [1]
    assert disc.connectivity.tolist() == [[1, 2]]
    assert disc.table.column("s").tolist() == [2.5]
    assert deck.unsupported_names == []


def test_solid_keeps_all_node_slots() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SOLID\n"
        "       1       2       1       2       3       4       4       4       4       4\n"
        "*END\n"
    )
    solid = deck.filter("*ELEMENT_SOLID")[0]
    assert solid.connectivity.shape == (1, 8)
    # A degenerate (tet) solid keeps its repeated trailing nodes on write.
    assert solid.write()[1].split() == ["1", "2", "1", "2", "3", "4", "4", "4", "4", "4"]


def test_element_beam_base() -> None:
    src = (
        "*KEYWORD\n*ELEMENT_BEAM\n"
        "       1       2       1       2       3\n*END\n"
    )
    deck = DynaParser.read_string(src)
    beam = deck.filter("*ELEMENT_BEAM")[0]
    assert beam.ids.tolist() == [1]
    # N1, N2 and the orientation node N3.
    assert beam.connectivity.tolist() == [[1, 2, 3]]
    assert deck.unsupported_names == []
    # A plain beam drops its trailing (release/local) zero columns on write.
    assert deck.write_string() == src


def test_element_beam_keeps_local_flag() -> None:
    # LOCAL = 2 is a non-zero trailing column, so the release columns before it
    # are kept too.
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_BEAM\n"
        "       2       2      10      20       0       0       0       0       0       2\n*END\n"
    )
    beam = deck.filter("*ELEMENT_BEAM")[0]
    assert beam.connectivity.tolist() == [[10, 20, 0]]
    assert beam.table.column("local").tolist() == [2]
    assert beam.write()[1].split() == ["2", "2", "10", "20", "0", "0", "0", "0", "0", "2"]


def test_element_seatbelt_accelerometer_fields() -> None:
    # I10 fields (not the 8-column mesh format), MASS in F10.
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SEATBELT_ACCELEROMETER\n"
        "         1        10        20        30         0         0       0.5\n*END\n"
    )
    assert deck.unsupported_names == []
    kw = deck.filter("*ELEMENT_SEATBELT_ACCELEROMETER")[0]
    assert kw.ids.tolist() == [1]
    assert kw.connectivity.tolist() == [[10, 20, 30]]
    assert kw.table.column("mass").tolist() == [0.5]


def test_element_seatbelt_two_node() -> None:
    # A plain 2-node belt round-trips to EID PID N1 N2 (trailing zeros dropped);
    # the *SEATBELT keyword must not be shadowed by *SEATBELT_ACCELEROMETER.
    src = "*KEYWORD\n*ELEMENT_SEATBELT\n       1       5      10      11\n*END\n"
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    kw = deck.filter("*ELEMENT_SEATBELT")[0]
    assert type(kw).__name__ == "ElementSeatbeltKeyword"
    assert kw.ids.tolist() == [1]
    assert kw.connectivity.tolist() == [[10, 11, 0, 0]]
    assert deck.write_string() == src


def test_element_seatbelt_shell_four_node() -> None:
    # N3/N4 (shell belt) plus retractor id and slack length; SLEN is an F16 field.
    src = ("*KEYWORD\n*ELEMENT_SEATBELT\n"
           "       2       5      11      12       7             1.5      20      21\n*END\n")
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    kw = deck.filter("*ELEMENT_SEATBELT")[0]
    assert kw.connectivity.tolist() == [[11, 12, 20, 21]]
    assert kw.table.column("sbrid").tolist() == [7]
    assert kw.table.column("slen").tolist() == [1.5]
    assert deck.write_string() == src


def test_section_seatbelt_sid_only_and_full() -> None:
    # Only SECID required; AREA/THICK optional and blank when omitted.
    sid_only = "*KEYWORD\n*SECTION_SEATBELT\n       111\n*END\n"
    deck = DynaParser.read_string(sid_only)
    assert deck.unsupported_names == []
    sec = deck.filter("*SECTION_SEATBELT")[0]
    assert sec["secid"] == 111
    assert deck.write_string() == sid_only

    full = ("*KEYWORD\n*SECTION_SEATBELT_TITLE\nbelt sec\n"
            "       111      0.01       2.0\n*END\n")
    deck2 = DynaParser.read_string(full)
    sec2 = deck2.filter("*SECTION_SEATBELT")[0]
    assert sec2.title == "belt sec" and (sec2["area"], sec2["thick"]) == (0.01, 2.0)
    assert deck2.write_string() == full


def test_element_plotel_no_part_field() -> None:
    text = "*KEYWORD\n*ELEMENT_PLOTEL\n       1       3       7\n*END\n"
    deck = DynaParser.read_string(text)
    kw = deck.filter("*ELEMENT_PLOTEL")[0]
    assert kw.ids.tolist() == [1]
    assert kw.connectivity.tolist() == [[3, 7]]
    assert "pid" not in {f.name for f in kw.FIELDS}      # PLOTEL carries no part
    assert deck.write_string() == text


def test_element_mass_node_set_is_distinct_from_node_mass() -> None:
    from HBMToolbox.DynaParser.keywords.element import (
        ElementMassKeyword,
        ElementMassNodeSetKeyword,
    )
    text = ("*KEYWORD\n*ELEMENT_MASS_NODE_SET\n"
            "       1     100             2.5       9\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*ELEMENT_MASS_NODE_SET")[0]
    assert type(kw) is ElementMassNodeSetKeyword
    assert not isinstance(kw, ElementMassKeyword)        # kept out of the mesh-element family
    assert kw.NODE_FIELDS == []                          # nsid is a set id, not a node
    assert kw.table.column("nsid").tolist() == [100]
    assert deck.write_string() == text


def test_element_mass_part_and_set() -> None:
    text = ("*KEYWORD\n*ELEMENT_MASS_PART\n"
            "       3             0.5             0.0               0       0\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*ELEMENT_MASS_PART")[0]
    assert kw.id == 3 and kw.addmass == 0.5 and not kw.is_set
    assert deck.write_string() == text

    set_text = ("*KEYWORD\n*ELEMENT_MASS_PART_SET\n"
                "       7             0.0            12.0               8       1\n*END\n")
    kw = DynaParser.read_string(set_text).filter("*ELEMENT_MASS_PART_SET")[0]
    assert kw.is_set and kw.finmass == 12.0 and kw.mwd == 1


def _mixed_family_deck():
    """shell / solid / discrete / mass all sharing the element id 1."""
    deck = DynaParser.Deck()
    deck.add(DynaParser.KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    deck.add_nodes({i: [float(i), 0.0, 0.0] for i in range(1, 10)})
    deck.add_element_shell(1, 10, [1, 2, 3, 4])
    deck.add_element_solid(1, 20, [1, 2, 3, 4, 5, 6, 7, 8])
    deck.add_element_discrete(1, 30, [1, 2])
    deck.add_element_mass(1, 5, 2.5, pid=40)
    deck.add(DynaParser.EndMarker.from_block("*END", "*END", []))
    return deck


def test_element_kind_is_the_family_not_the_keyword_name() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SHELL_THICKNESS\n"
        "       1       1       1       2       3       4\n"
        "             1.0             1.0             1.0             1.0\n*END\n")
    (shell,) = [kw for kw in deck.keywords if kw.name.startswith("*ELEMENT_SHELL")]
    # the _THICKNESS option is the same family as a plain shell
    assert shell.kind == "shell"


def test_per_family_getters_resolve_colliding_ids() -> None:
    deck = _mixed_family_deck()
    shell, solid = deck.get_shell(1), deck.get_solid(1)
    discrete, mass = deck.get_discrete(1), deck.get_mass(1)

    assert (shell.kind, shell.pid, shell.nodes) == ("shell", 10, [1, 2, 3, 4])
    assert (solid.kind, solid.pid, solid.nodes) == ("solid", 20, [1, 2, 3, 4, 5, 6, 7, 8])
    assert (discrete.kind, discrete.pid, discrete.nodes) == ("discrete", 30, [1, 2])
    assert (mass.kind, mass.pid, mass.nodes) == ("mass", 40, [5])   # attached to nid 5

    # the row handle points at the right table row
    assert int(solid.keyword.ids[solid.row]) == 1


def test_per_family_getters_return_none_when_absent() -> None:
    deck = _mixed_family_deck()
    assert deck.get_beam(1) is None            # no beam with that id
    assert deck.get_shell(999) is None         # no shell with that id


# -- single-row and row-selection connectivity accessors ---------------------
# ``connectivity`` builds the block's whole (N, k) matrix; these two exist so a
# by-id lookup and a part-scoped query cost their own rows instead of the block's.

def test_row_nodes_reads_one_element_without_building_the_block() -> None:
    kw = ElementShellKeyword.from_block("*ELEMENT_SHELL", "*ELEMENT_SHELL", [
        "       1       1       1       2       3       4",
        "       2       1       5       6       7",          # tri: n4 padded to 0
    ])
    assert kw.row_nodes(0) == [1, 2, 3, 4]
    assert kw.row_nodes(1) == [5, 6, 7]                       # padding dropped
    # Same answer as the matrix path it replaces, for every row.
    for row in range(len(kw.table)):
        assert kw.row_nodes(row) == [int(n) for n in kw.connectivity[row] if n != 0]


def test_rows_connectivity_gathers_a_selection() -> None:
    kw = ElementSolidKeyword.from_block("*ELEMENT_SOLID", "*ELEMENT_SOLID", [
        "       1       1       1       2       3       4       5       6       7       8",
        "       2       1      11      12      13      14      15      16      17      18",
        "       3       1      21      22      23      24      25      26      27      28",
    ])
    picked = kw.rows_connectivity(np.array([0, 2]))
    assert picked.shape == (2, 8)
    assert picked.tolist() == kw.connectivity[[0, 2]].tolist()
    # An empty selection keeps the column count, so callers can filter it blindly.
    assert kw.rows_connectivity(np.array([], dtype=int)).shape == (0, 8)


# --------------------------------------------------------------------------- #
# The option cards, and the keywords that hang off the element families
# --------------------------------------------------------------------------- #

def _c(*values, width: int = 10) -> str:
    """One card of fixed-width fields; an empty string leaves a column blank."""
    return "".join(f"{value:>{width}}" for value in values).rstrip() + "\n"


def test_a_beam_option_card_is_read_per_element() -> None:
    from HBMToolbox import DynaParser

    src = ("*KEYWORD\n*ELEMENT_BEAM_OFFSET\n"
           + _c(1, 1, 10, 11, width=8) + _c(0.0, 0.0, 2.5, 0.0, 0.0, 2.5)
           + _c(2, 1, 11, 12, width=8) + _c(0.0, 0.0, 1.5, 0.0, 0.0, 1.5)
           + "*END\n")
    deck = DynaParser.read_string(src)
    beams = deck.filter("*ELEMENT_BEAM")[0]
    assert beams.ids.tolist() == [1, 2]
    assert beams.offset.column("wz1").tolist() == [2.5, 1.5]
    assert beams.orientation is None                    # an option it does not carry
    assert deck.write_string() == src


def test_two_beam_options_are_read_in_the_manual_s_card_order() -> None:
    # LS-DYNA lets several options sit on one keyword, each adding a card per
    # element, so a beam here is three lines and the order is the manual's.
    from HBMToolbox import DynaParser

    src = ("*KEYWORD\n*ELEMENT_BEAM_OFFSET_ORIENTATION\n"
           + _c(1, 1, 10, 11, width=8)
           + _c(0.0, 0.0, 2.5, 0.0, 0.0, 2.5)
           + _c(1.0, 0.0, 0.0)
           + "*END\n")
    deck = DynaParser.read_string(src)
    beam = deck.filter("*ELEMENT_BEAM")[0]
    assert [option for option, _attr, _fields in beam.option_cards] == [
        "OFFSET", "ORIENTATION"]
    assert beam.orientation.column("vx").tolist() == [1.0]
    assert deck.write_string() == src


def test_a_beam_option_card_s_ids_follow_a_remap() -> None:
    from HBMToolbox import DynaParser
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_BEAM_WARPAGE\n"
        + _c(1, 1, 10, 11, width=8) + _c(201, 202) + "*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.NODE])
    assert report.complete
    beam = deck.filter("*ELEMENT_BEAM")[0]
    assert beam.connectivity[0].tolist() == [1010, 1011, 0]
    assert beam.warpage.column("sn1").tolist() == [1201]     # the scalar nodes too


_DISCRETE_LCO = ("*KEYWORD\n*NODE\n"
                 "       1             0.0             0.0             1.0\n"
                 "       2             1.0             0.0             1.0\n"
                 "*ELEMENT_DISCRETE_LCO\n"
                 "       1       5       1       2       0"
                 "             1.0       0             0.5\n"
                 + _c(12, 13) +
                 "       2       5       2       0       0"
                 "             1.0       0             0.0\n"
                 + _c(14, 0) + "*END\n")


def test_discrete_lco_reads_a_curve_card_per_element() -> None:
    # R16 19-31: _LCO adds LCID / LCIDDR (I10) after each element card.
    deck = DynaParser.read_string(_DISCRETE_LCO)
    assert deck.unsupported_names == []
    kw = deck.filter("*ELEMENT_DISCRETE_LCO")[0]
    assert kw.ids.tolist() == [1, 2]
    assert kw.connectivity.tolist() == [[1, 2], [2, 0]]
    assert kw.lco.column("lcid").tolist() == [12, 14]
    assert kw.lco.column("lciddr").tolist() == [13, 0]
    assert deck.write_string() == _DISCRETE_LCO


def test_a_plain_discrete_block_has_no_lco_table() -> None:
    src = ("*KEYWORD\n*ELEMENT_DISCRETE\n"
           "       3       5       3       4       0             1.0       0             0.0\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    assert deck.filter("*ELEMENT_DISCRETE")[0].lco is None
    assert deck.write_string() == src


def test_discrete_lco_missing_its_curve_card_is_refused() -> None:
    src = ("*KEYWORD\n*ELEMENT_DISCRETE_LCO\n"
           "       1       5       1       2       0             1.0       0             0.5\n"
           "*END\n")
    with pytest.raises(ValueError, match="LCO"):
        DynaParser.read_string(src)


def test_discrete_lco_curves_follow_a_remap() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(_DISCRETE_LCO)
    report = ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.CURVE])
    assert report.complete
    kw = deck.filter("*ELEMENT_DISCRETE_LCO")[0]
    assert kw.lco.column("lcid").tolist() == [112, 114]
    assert kw.lco.column("lciddr").tolist() == [113, 0]     # 0 names no curve


def test_a_mirrored_copy_of_discrete_lco_keeps_its_curves() -> None:
    deck = DynaParser.read_string(_DISCRETE_LCO)
    deck.mirror("x", plane=5.0, keep_original=True, id_offset=100)
    kw = deck.filter("*ELEMENT_DISCRETE_LCO")[0]
    assert kw.ids.tolist() == [1, 2, 101, 102]
    assert kw.lco.column("lcid").tolist() == [12, 14, 12, 14]
    again = DynaParser.read_string(deck.write_string())
    assert again.filter("*ELEMENT_DISCRETE_LCO")[0].lco.column("lciddr").tolist() == [
        13, 0, 13, 0]


def test_a_beam_pulley_names_its_two_beams_and_its_node() -> None:
    from HBMToolbox import DynaParser

    src = "*KEYWORD\n*ELEMENT_BEAM_PULLEY\n" + _c(3, 11, 12, 501, 0.2) + "*END\n"
    deck = DynaParser.read_string(src)
    pulley = deck.filter("*ELEMENT_BEAM_PULLEY")[0]
    assert (pulley.puid, pulley.bid1, pulley.bid2, pulley.pnid) == (3, 11, 12, 501)
    assert pulley.fd == 0.2
    assert deck.write_string() == src


def test_element_inertia_reads_its_offset_card_only_under_the_option() -> None:
    from HBMToolbox import DynaParser

    plain = ("*KEYWORD\n*ELEMENT_INERTIA\n" + _c(7, 101, 0, width=8)
             + _c(150.0, 0.0, 0.0, 200.0, 0.0, 250.0, 2.5) + "*END\n")
    deck = DynaParser.read_string(plain)
    inertia = deck.filter("*ELEMENT_INERTIA")[0]
    assert (inertia.eid, inertia.nid, inertia.ixx, inertia.mass) == (7, 101, 150.0, 2.5)
    assert deck.write_string() == plain

    offset = ("*KEYWORD\n*ELEMENT_INERTIA_OFFSET\n" + _c(7, 101, 0, width=8)
              + _c(150.0, 0.0, 0.0, 200.0, 0.0, 250.0, 2.5)
              + _c(0.0, 10.0, 0.0) + "*END\n")
    deck = DynaParser.read_string(offset)
    assert deck.filter("*ELEMENT_INERTIA")[0].y_off == 10.0
    assert deck.write_string() == offset


def test_a_seatbelt_sensor_reads_the_card_its_type_asks_for() -> None:
    from HBMToolbox import DynaParser

    src = ("*KEYWORD\n*ELEMENT_SEATBELT_SENSOR\n"
           + _c(1, 1, 0) + _c(101, 3, 5.0, 0.001)     # type 1: acceleration at a node
           + _c(2, 3) + _c(0.02)                       # type 3: a time
           + _c(3, 4) + _c(201, 202, 5.0, 1.0)         # type 4: a distance band
           + "*END\n")
    deck = DynaParser.read_string(src)
    sensors = deck.filter("*ELEMENT_SEATBELT_SENSOR")
    assert [(s.sbsid, s.sbstyp) for s in sensors] == [(1, 1), (2, 3), (3, 4)]
    assert (sensors[0].nid, sensors[0].acc) == (101, 5.0)
    assert sensors[1].time == 0.02
    assert (sensors[2].nid1, sensors[2].dmx) == (201, 5.0)
    assert deck.write_string() == src


def test_a_sensor_s_ids_are_the_ones_its_type_carries() -> None:
    # The second card follows SBSTYP, so which ids a sensor holds is a property
    # of the instance: a type-3 sensor has no node to move and that is not a gap.
    from HBMToolbox import DynaParser
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SEATBELT_SENSOR\n"
        + _c(1, 1, 0) + _c(101, 3, 5.0, 0.001)
        + _c(2, 3) + _c(0.02) + "*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert report.complete, report.summary()
    by_node, by_time = deck.filter("*ELEMENT_SEATBELT_SENSOR")
    assert (by_node.sbsid, by_node.nid) == (1001, 1101)
    assert (by_time.sbsid, by_time.time) == (1002, 0.02)


def test_a_slip_ring_without_its_second_card_is_not_a_gap() -> None:
    # The friction-model card is optional, so its curve fields are simply absent
    # -- which must not read as a declaration that has drifted from the class.
    from HBMToolbox import DynaParser
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SEATBELT_SLIPRING\n"
        + _c(1, 100, 101, 0.3, 500) + "*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert report.complete, report.summary()
    ring = deck.filter("*ELEMENT_SEATBELT_SLIPRING")[0]
    assert (ring.sbsrid, ring.sbid1, ring.sbrnid) == (1001, 1100, 1500)


def test_an_interleaved_block_that_is_not_whole_elements_is_refused() -> None:
    # An option card is paired with its connectivity by position, so a block cut
    # off mid-element cannot be written back at all -- the missing card can be
    # neither invented nor dropped without losing the element. Refused while the
    # file and the line are still known, rather than by the writer later.
    import pytest
    from HBMToolbox import DynaParser

    for src in (
        "*KEYWORD\n*ELEMENT_SHELL_THICKNESS\n"
        "       1       1       1       2       3       4\n"
        "             1.0             1.0             1.0             1.0\n"
        "       2       1       5       6       7       8\n*END\n",
        "*KEYWORD\n*ELEMENT_BEAM_OFFSET\n"
        "       1       1      10      11\n"
        "       0.0       0.0       2.5       0.0       0.0       2.5\n"
        "       2       1      11      12\n*END\n",
    ):
        with pytest.raises(ValueError) as raised:
            DynaParser.read_string(src)
        assert "cards per element" in str(raised.value)


# -- thick shells ----------------------------------------------------------- #
#
# An eight-node bending element: four nodes on the bottom face, four on the top.
# Its card is the solid's, but it is a family of its own -- ids may repeat
# across families, and *SECTION_TSHELL's ELFORM decides whether it behaves as an
# extruded thin shell or a layered solid.

_TSHELL_DECK = (
    "*KEYWORD\n*NODE\n"
    + "".join(f"{i:>8}{x:>16}{y:>16}{z:>16}\n" for i, (x, y, z) in enumerate(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, .1), (1, 0, .1), (1, 1, .1), (0, 1, .1)], start=1))
    + "*ELEMENT_TSHELL\n"
      "       1       1       1       2       3       4       5       6       7       8\n"
      "*PART\ncartilage\n         1         5         1\n"
      "*SECTION_TSHELL_TITLE\nthick shell\n"
      "         5         2     0.833         5         1       0.0         1         0\n"
      "       0.0      45.0      90.0     135.0     180.0\n"
      "*MAT_ELASTIC\n         1  7.85E-06     210.0      0.30\n*END\n"
)


def test_a_thick_shell_deck_is_supported_end_to_end() -> None:
    deck = DynaParser.read_string(_TSHELL_DECK)

    assert deck.unsupported_names == []
    element = deck.filter("*ELEMENT_TSHELL")[0]
    assert element.kind == "tshell"
    assert element.connectivity.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert deck.get_elements("tshell") == {1: [1, 2, 3, 4, 5, 6, 7, 8]}

    # The *PART's SECID resolves, so nothing reads as a dangling reference.
    assert deck.validate().ok

    written = deck.write_string()
    assert DynaParser.read_string(written).write_string() == written


def test_a_thick_shell_section_reads_its_layer_angles() -> None:
    """ICOMP = 1 gives one material angle per integration point, eight to a card."""
    section = DynaParser.read_string(_TSHELL_DECK).tshell_section(5)

    assert section["elform"] == 2 and section["nip"] == 5
    assert section.angles == [0.0, 45.0, 90.0, 135.0, 180.0]
    assert section.title == "thick shell"


def test_a_thick_shell_section_is_neither_a_shell_nor_a_solid_one() -> None:
    """Its formulation is not interchangeable with either, so nor is the accessor."""
    deck = DynaParser.read_string(_TSHELL_DECK)

    assert deck.shell_section(5) is None
    assert deck.solid_section(5) is None
    assert deck.section(5) is deck.tshell_section(5)       # but it is a section
    assert [s["secid"] for s in deck.tshell_sections] == [5]


def test_the_beta_option_interleaves_one_angle_card_per_element() -> None:
    """``*ELEMENT_TSHELL_BETA``: the angle sits in the card's tenth column."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_TSHELL_BETA\n"
        "       1       1       1       2       3       4       5       6       7       8\n"
        "                                                                            30.0\n"
        "       2       1       5       6       7       8       9      10      11      12\n"
        "                                                                            45.0\n"
        "*END\n")
    element = deck.filter("*ELEMENT_TSHELL")[0]

    assert element.is_beta
    assert element.ids.tolist() == [1, 2]
    assert element.beta.column("beta").tolist() == [30.0, 45.0]

    written = deck.write_string()
    assert DynaParser.read_string(written).write_string() == written


_HEX = "       1       1       1       2       3       4       5       6       7       8\n"
_ORTHO_DECK = (
    "*KEYWORD\n*ELEMENT_SOLID_ORTHO\n"
    + _HEX
    + f"{1.0:>16}{1.0:>16}{0.0:>16}\n" + f"{0.0:>16}{0.0:>16}{1.0:>16}\n"
    + _HEX.replace("       1       1", "       2       2", 1)
    + f"{30.0:>16}{0.0:>16}{0.0:>16}\n" + f"{0.0:>16}{1.0:>16}{0.0:>16}\n"
    + "*END\n")


def test_the_ortho_option_reads_two_direction_cards_per_solid() -> None:
    """``*ELEMENT_SOLID_ORTHO``: vector a (or BETA in A1) and vector v per element."""
    deck = DynaParser.read_string(_ORTHO_DECK)
    assert deck.unsupported_names == []
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert isinstance(solid, ElementSolidKeyword) and solid.is_ortho
    assert solid.ids.tolist() == [1, 2]
    assert solid.ortho.column("a1").tolist() == [1.0, 30.0]
    assert solid.ortho.column("a2").tolist() == [1.0, 0.0]
    assert solid.ortho.column("d3").tolist() == [1.0, 0.0]
    assert deck.get_solid(2) is not None
    assert deck.write_string() == _ORTHO_DECK


def test_a_plain_solid_block_has_no_ortho_table() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*ELEMENT_SOLID\n" + _HEX + "*END\n")
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.ortho is None and not solid.is_ortho


def test_an_ortho_block_cut_off_mid_element_is_refused() -> None:
    with pytest.raises(ValueError):
        DynaParser.read_string(
            "*KEYWORD\n*ELEMENT_SOLID_ORTHO\n" + _HEX + f"{1.0:>16}\n*END\n")


def test_removing_a_part_takes_its_ortho_cards_along() -> None:
    deck = DynaParser.read_string(_ORTHO_DECK.replace(
        "*KEYWORD\n", "*KEYWORD\n*PART\none\n         1\n*PART\ntwo\n         2\n", 1))
    deck.remove_parts([1])
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.ids.tolist() == [2]
    assert solid.ortho.column("a1").tolist() == [30.0]
    assert solid.write()[1:] == [_HEX.replace("       1       1", "       2       2", 1)
                                 .rstrip("\n"),
                                 f"{30.0:>16}{0.0:>16}{0.0:>16}",
                                 f"{0.0:>16}{1.0:>16}{0.0:>16}"]


def test_a_block_cut_off_mid_element_is_refused() -> None:
    """An interleaved option pairs its cards with the connectivity by position."""
    with pytest.raises(ValueError):
        DynaParser.read_string(
            "*KEYWORD\n*ELEMENT_TSHELL_BETA\n"
            "       1       1       1       2       3       4       5       6       7       8\n"
            "*END\n")


def test_a_composite_thick_shell_is_read() -> None:
    """``_COMPOSITE`` was kept verbatim and not read; its plies are read now
    (see tests/test_element_composite.py for the stack itself)."""
    card = "       1       1       1       2       3       4       5       6       7       8"
    plies = "         1       0.5       0.0                   2       0.5      90.0"
    text = f"*KEYWORD\n*ELEMENT_TSHELL_COMPOSITE\n{card}\n{plies}\n*END\n"
    deck = DynaParser.read_string(text)

    assert "*ELEMENT_TSHELL_COMPOSITE" not in deck.unsupported_names
    [kw] = [k for k in deck.keywords if k.name == "*ELEMENT_TSHELL_COMPOSITE"]
    assert kw.kind == "tshell" and kw.ply_offsets.tolist() == [0, 2]
    assert f"*ELEMENT_TSHELL_COMPOSITE\n{card}\n{plies}\n" in deck.write_string()


def test_mesh_quality_measures_thick_shells() -> None:
    """Skipping a whole family would let "N checked -- OK" cover what nobody read."""
    from HBMToolbox.Tools.quality import MeshQuality

    report = MeshQuality(DynaParser.read_string(_TSHELL_DECK)).run()
    assert report.solids_checked == 1          # measured as the hexahedron it is
    assert report.ok and report.complete

    # Invert it, and the finding names the family it came from.
    inverted = _TSHELL_DECK.replace(
        "       1       1       1       2       3       4       5       6       7       8\n",
        "       1       1       5       6       7       8       1       2       3       4\n")
    issues = MeshQuality(DynaParser.read_string(inverted)).run().worst("negative_volume", 3)
    assert [(i.element, i.element_type) for i in issues] == [(1, "tshell")]


def test_every_slip_ring_of_a_block_is_read() -> None:
    # THUMS AM50 V7.1 holds its 96 slip rings in one block; read as one, the
    # other 95 were gone on the first write. Card 2 is optional per ring and is
    # told from the next ring's card 1 by its unused fifth column (SBRNID there).
    from HBMToolbox import DynaParser

    src = ("*KEYWORD\n*ELEMENT_SEATBELT_SLIPRING\n"
           + _c(1, 100, 101, 0.3, 500) + _c(0.0, 0, 0, 0.0, "", 0, 0)
           + _c(2, 102, 103, 0.3, 501)
           + _c(3, 104, 105, 0.2, 502) + _c(0.5, 0, 12, 0.0, "", 0, 0) + "*END\n")
    rings = DynaParser.read_string(src).filter("*ELEMENT_SEATBELT_SLIPRING")
    assert [r.sbsrid for r in rings] == [1, 2, 3]
    assert [r.card2 for r in rings] == [True, False, True]
    assert rings[2].values["direct"] == 12
    back = DynaParser.read_string(DynaParser.read_string(src).write_string())
    assert [len(r.write()) for r in back.filter("*ELEMENT_SEATBELT_SLIPRING")] == [3, 2, 3]


# -- *ELEMENT_SOLID in the manual's two-card layout (EID, PID / N1..N10) ----------
_I8 = "{:>8}"


def _card(*values) -> str:
    return "".join(_I8.format(v) for v in values)


_TWO_CARD = (
    "*KEYWORD\n*ELEMENT_SOLID\n"
    + _card(1, 1) + "\n" + _card(1, 2, 3, 4, 5, 6, 7, 8) + "\n"
    + "$ a comment between elements\n"
    + _card(2, 3) + "\n" + _card(2, 3, 4, 5, 9, 9, 9, 9) + "\n*END\n")
_TET10 = (
    "*KEYWORD\n*ELEMENT_SOLID\n"
    + _card(5, 1) + "\n" + _card(1, 2, 3, 4, 4, 4, 4, 4, 11, 12) + "\n"
    + _card(6, 1) + "\n" + _card(2, 3, 4, 5, 5, 5, 5, 5, 13, 14) + "\n*END\n")


def test_a_two_card_solid_is_read_and_written_back_two_card() -> None:
    deck = DynaParser.read_string(_TWO_CARD)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.two_card
    assert solid.ids.tolist() == [1, 2]
    assert solid.table.column("pid").tolist() == [1, 3]
    assert solid.connectivity.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8],
                                           [2, 3, 4, 5, 9, 9, 9, 9]]
    written = deck.write_string()
    assert _card(1, 1) + "\n" + _card(1, 2, 3, 4, 5, 6, 7, 8) + "\n" in written
    again = DynaParser.read_string(written).filter("*ELEMENT_SOLID")[0]
    assert again.two_card and again.connectivity.tolist() == solid.connectivity.tolist()
    assert DynaParser.read_string(written).write_string() == written


def test_a_one_card_solid_stays_one_card() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*ELEMENT_SOLID\n" + _HEX + "*END\n")
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert not solid.two_card and solid.connectivity.shape == (1, 8)
    assert deck.write_string() == "*KEYWORD\n*ELEMENT_SOLID\n" + _HEX + "*END\n"


def test_a_ten_node_tet_has_ten_connectivity_columns_that_renumber() -> None:
    deck = DynaParser.read_string(_TET10)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.connectivity.shape == (2, 10)
    assert solid.row_nodes(0) == [1, 2, 3, 4, 4, 4, 4, 4, 11, 12]
    assert deck.write_string() == _TET10
    deck.renumber_references("node", 12, 120)
    deck.renumber_references("node", 13, 130)
    assert solid.connectivity[:, 9].tolist() == [120, 14]
    assert solid.connectivity[:, 8].tolist() == [11, 130]
    out = DynaParser.read_string(deck.write_string()).filter("*ELEMENT_SOLID")[0]
    assert out.connectivity.tolist() == solid.connectivity.tolist()


def test_the_tet_keeps_its_ten_columns_when_a_part_is_removed() -> None:
    deck = DynaParser.read_string(
        _TET10.replace("*KEYWORD\n", "*KEYWORD\n*PART\none\n         1\n"
                       "*PART\ntwo\n         2\n", 1).replace(_card(6, 1), _card(6, 2)))
    deck.remove_parts([1])
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.ids.tolist() == [6] and solid.two_card
    assert solid.connectivity.tolist() == [[2, 3, 4, 5, 5, 5, 5, 5, 13, 14]]
    assert solid.write()[1:] == [_card(6, 2), _card(2, 3, 4, 5, 5, 5, 5, 5, 13, 14)]


def test_a_two_card_ortho_solid_has_four_lines_per_element() -> None:
    src = ("*KEYWORD\n*ELEMENT_SOLID_ORTHO\n"
           + _card(1, 1) + "\n" + _card(1, 2, 3, 4, 5, 6, 7, 8) + "\n"
           + f"{1.0:>16}{1.0:>16}{0.0:>16}\n{0.0:>16}{0.0:>16}{1.0:>16}\n"
           + _card(2, 2) + "\n" + _card(2, 3, 4, 5, 6, 7, 8, 9) + "\n"
           + f"{30.0:>16}{0.0:>16}{0.0:>16}\n{0.0:>16}{1.0:>16}{0.0:>16}\n*END\n")
    deck = DynaParser.read_string(src)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.ids.tolist() == [1, 2] and solid.two_card
    assert solid.ortho.column("a1").tolist() == [1.0, 30.0]
    assert solid.ortho.column("d3").tolist() == [1.0, 0.0]
    assert deck.write_string() == src


def test_a_free_format_two_card_solid() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*ELEMENT_SOLID\n1,7\n1,2,3,4,5,6,7,8\n2, 7,\n2,3,4,5,5,5,5,5,9,10\n*END\n")
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.two_card and solid.ids.tolist() == [1, 2]
    assert solid.connectivity.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8, 0, 0],
                                           [2, 3, 4, 5, 5, 5, 5, 5, 9, 10]]


def test_a_two_card_solid_in_long_format() -> None:
    src = ("*KEYWORD\n*ELEMENT_SOLID +\n" + "".join(f"{v:>20}" for v in (1, 4)) + "\n"
           + "".join(f"{v:>20}" for v in range(1, 9)) + "\n*END\n")
    deck = DynaParser.read_string(src)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.two_card and solid.format_mode == "long"
    assert solid.connectivity.tolist() == [list(range(1, 9))]
    assert deck.write_string() == src


@pytest.mark.parametrize("body", [
    # odd number of lines: the last element has no node card
    [_card(1, 1), _card(1, 2, 3, 4, 5, 6, 7, 8), _card(2, 1)],
    # a node list where the second element's card 1 belongs
    [_card(1, 1), _card(1, 2, 3, 4, 5, 6, 7, 8), _card(2, 1, 1, 2, 3, 4, 5, 6, 7, 8),
     _card(2, 3, 4, 5, 6, 7, 8, 9)],
])
def test_a_malformed_two_card_block_is_refused(body) -> None:
    with pytest.raises(ValueError):
        DynaParser.read_string("*KEYWORD\n*ELEMENT_SOLID\n" + "\n".join(body) + "\n*END\n")


def _dof_card(*nodes: int) -> str:
    return " " * 16 + "".join(f"{n:>8}" for n in nodes)


def test_the_dof_option_reads_a_scalar_node_card_per_solid() -> None:
    src = ("*KEYWORD\n*ELEMENT_SOLID_DOF\n"
           + _card(1, 1, 1, 2, 3, 4, 5, 6, 7, 8) + "\n"
           + _dof_card(101, 102, 103, 104, 105, 106, 107, 108) + "\n"
           + _card(2, 1, 1, 2, 3, 4, 5, 6, 7, 8) + "\n" + _dof_card(201, 202) + "\n*END\n")
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.is_dof and solid.ids.tolist() == [1, 2]
    assert solid.scalar_nodes.column("ns1").tolist() == [101, 201]
    assert solid.scalar_nodes.column("ns8").tolist() == [108, 0]
    assert solid.ortho is None
    # a short card is written whole: the unused scalar nodes as zeros
    assert deck.write_string().splitlines()[-2] == _dof_card(201, 202, 0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("name", ["*ELEMENT_SOLID_ORTHO_DOF", "*ELEMENT_SOLID_DOF_ORTHO"])
def test_ortho_and_dof_stack_in_the_manuals_card_order(name) -> None:
    src = (f"*KEYWORD\n{name}\n" + _card(1, 1, 1, 2, 3, 4, 5, 6, 7, 8) + "\n"
           + f"{1.0:>16}{0.0:>16}{0.0:>16}\n{0.0:>16}{1.0:>16}{0.0:>16}\n"
           + _dof_card(101, 102, 103, 104, 105, 106, 107, 108) + "\n*END\n")
    deck = DynaParser.read_string(src)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.ortho.column("d2").tolist() == [1.0]
    assert solid.scalar_nodes.column("ns3").tolist() == [103]
    assert deck.write_string() == src


def test_a_two_card_dof_solid_and_its_scalar_nodes_are_node_references() -> None:
    src = ("*KEYWORD\n*ELEMENT_SOLID_DOF\n" + _card(1, 1) + "\n" + _card(1, 2, 3, 4, 5, 6, 7, 8)
           + "\n" + _dof_card(101, 102, 103, 104, 105, 106, 107, 108) + "\n*END\n")
    deck = DynaParser.read_string(src)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.two_card and solid.scalar_nodes.column("ns2").tolist() == [102]
    assert deck.write_string() == src


def test_a_dof_block_cut_off_mid_element_is_refused() -> None:
    with pytest.raises(ValueError):
        DynaParser.read_string("*KEYWORD\n*ELEMENT_SOLID_DOF\n"
                               + _card(1, 1, 1, 2, 3, 4, 5, 6, 7, 8) + "\n*END\n")


def test_an_unregistered_solid_option_is_kept_raw() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*ELEMENT_SOLID_H20\n" + _card(1, 1) + "\n"
                                  + _card(1, 2, 3, 4, 5, 6, 7, 8) + "\n*END\n")
    assert deck.unsupported_names == ["*ELEMENT_SOLID_H20"]
    assert "*ELEMENT_SOLID_H20\n" + _card(1, 1) in deck.write_string()


@pytest.mark.skipif(not DynaParser.rust_available(), reason="Rust backend not built")
@pytest.mark.parametrize("src", [_TWO_CARD, _TET10])
def test_the_backends_read_a_two_card_solid_alike(src) -> None:
    from HBMToolbox.DynaParser import _backend
    py = DynaParser.read_string(src, backend="python")
    rs = DynaParser.read_string(src, backend="rust:strict")
    a, b = py.filter("*ELEMENT_SOLID")[0], rs.filter("*ELEMENT_SOLID")[0]
    assert a.connectivity.tolist() == b.connectivity.tolist()
    assert a.ids.tolist() == b.ids.tolist() and a.two_card == b.two_card
    with _backend.use("python"):
        assert rs.write_string() == py.write_string()
        assert "$ a comment" not in rs.write_string()


def test_a_mirror_flips_a_ten_node_tet_with_its_mid_edge_nodes() -> None:
    from HBMToolbox.DynaParser.model.geometry import flip_solid
    conn = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],        # tet10
                     [1, 2, 3, 4, 4, 4, 4, 4, 0, 0]])        # tet4 beside it
    out = flip_solid(conn)
    assert out[0].tolist() == [1, 3, 2, 4, 7, 6, 5, 9, 8, 10]   # Figure 19-31 edges
    assert out[1].tolist() == [1, 3, 2, 4, 4, 4, 4, 4, 0, 0]


_SOLID_NODES = "*NODE\n" + "".join(
    f"{i:8d}{0.0:16.1f}{0.0:16.1f}{0.0:16.1f}\n" for i in range(1, 11))
_MIX_ONE = ("*ELEMENT_SOLID\n       1       1       1       2       3       4"
            "       5       6       7       8\n")
_MIX_TWO = ("*ELEMENT_SOLID\n       2       1\n"
            "       1       2       3       4       5       6       7       8\n")
_MIX_TET10 = ("*ELEMENT_SOLID\n       3       1\n       1       2       3       4       5       6"
              "       7       8       9      10\n")


def _solids(deck):
    from HBMToolbox.DynaParser.keywords.element import ElementSolidKeyword

    out = []
    for kw in deck.keywords:
        if isinstance(kw, ElementSolidKeyword):
            # padded: merged into a ten-node block, an 8-node row reads N9 / N10 as 0
            out.extend((eid, [*row, *[0] * (10 - len(row))]) for eid, row
                       in zip(kw.ids.tolist(), kw.connectivity.tolist(), strict=True))
    return sorted(out)


@pytest.mark.parametrize("backend", ["python", pytest.param(
    "rust:strict", marks=pytest.mark.skipif(
        not DynaParser.rust_available(), reason="Rust backend not built"))])
@pytest.mark.parametrize("blocks", [(_MIX_ONE, _MIX_TWO), (_MIX_TWO, _MIX_ONE),
                                    (_MIX_TWO, _MIX_TET10), (_MIX_ONE, _MIX_TWO, _MIX_TET10)])
def test_solid_blocks_of_different_layouts_round_trip(blocks, backend) -> None:
    text = "*KEYWORD\n" + _SOLID_NODES + "".join(blocks) + "*END\n"
    deck = DynaParser.read_string(text, backend=backend)
    back = DynaParser.read_string(deck.write_string(), backend=backend)
    assert _solids(back) == _solids(deck)
    assert len(_solids(back)) == len(blocks)
    again = DynaParser.read_string(back.write_string(), backend=backend)
    assert again.write_string() == back.write_string()      # stable from the second write on


def test_a_flat_write_of_includes_in_different_layouts_reads_back_the_same(tmp_path) -> None:
    (tmp_path / "a.k").write_text("*KEYWORD\n" + _MIX_ONE + "*END\n")
    (tmp_path / "b.k").write_text("*KEYWORD\n" + _MIX_TWO + "*END\n")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n" + _SOLID_NODES + "*INCLUDE\na.k\n*INCLUDE\nb.k\n*END\n")
    deck = DynaParser.read(tmp_path / "main.k")
    flat = DynaParser.read_string(deck.write_string())
    assert _solids(flat) == _solids(deck)
    assert len(_solids(flat)) == 2


def _discrete_with_orientation(vid: int) -> str:
    return ("*KEYWORD\n*DEFINE_SD_ORIENTATION\n"
            + f"{4:>10}{1:>10}{0.0:>10}{0.0:>10}{1.0:>10}{0:>10}{0:>10}\n"
            + "*ELEMENT_DISCRETE\n"
            + f"{1:>8}{3:>8}{1:>8}{2:>8}{vid:>8}{2.5:>16}{0:>8}{0.0:>16}\n*END\n")


def test_element_discrete_vid_is_an_sd_orientation_reference() -> None:
    def missing(text):
        report = DynaParser.read_string(text).validate()
        return sorted(d.missing_id for d in report.dangling if d.kind == "sd_orientation")

    assert missing(_discrete_with_orientation(4)) == []
    assert missing(_discrete_with_orientation(9)) == [9]
    assert missing(_discrete_with_orientation(0)) == []         # 0: no orientation
    deck = DynaParser.read_string(_discrete_with_orientation(4))
    deck.renumber_references("sd_orientation", 4, 40)
    assert deck.filter("*ELEMENT_DISCRETE")[0].table.column("vid").tolist() == [40]
    other = DynaParser.read_string(_discrete_with_orientation(4))
    other.renumber_references("vector", 4, 40)                    # a different kind
    assert other.filter("*ELEMENT_DISCRETE")[0].table.column("vid").tolist() == [4]
    text = _discrete_with_orientation(4)
    written = DynaParser.read_string(text).write_string()
    assert all(line in written for line in text.splitlines())


def test_define_sd_orientation_is_read_with_its_nodes() -> None:
    kw = DynaParser.read_string(_discrete_with_orientation(4)).filter(
        "*DEFINE_SD_ORIENTATION")[0]
    assert (kw.vid, kw.iop, kw.zt, kw.nid1, kw.nid2) == (4, 1, 1.0, 0, 0)


def test_dof_solid_scalar_nodes_are_node_references() -> None:
    src = ("*KEYWORD\n*NODE\n" + "".join(f"{n:>8}{0.0:>16}{0.0:>16}{0.0:>16}\n"
                                          for n in (1, 2, 3, 4, 5, 6, 7, 8, 101))
           + "*ELEMENT_SOLID_DOF\n" + _card(1, 1, 1, 2, 3, 4, 5, 6, 7, 8) + "\n"
           + _dof_card(101) + "\n*END\n")
    deck = DynaParser.read_string(src)
    deck.renumber_references("node", 101, 1101)
    [solid] = deck.filter("*ELEMENT_SOLID")
    assert solid.scalar_nodes.column("ns1").tolist() == [1101]
