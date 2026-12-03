"""Keywords the OVTO load cases use and the reader kept as text until now:
read into fields, written back, their ids in the registry, their quantities
in the unit catalog.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids
from HBMToolbox.Tools.units import convert_deck

DECK = """*KEYWORD
*CONTROL_MPP_IO_NOD3DUMP
*DAMPING_PART_MASS_SET
         5       100       1.0         1
       1.0       1.0       0.5       0.0       0.0       0.0
*DAMPING_PART_MASS
         7       100
*DEFINE_CURVE
       100
                 0.0                0.05
                10.0                0.05
*INITIAL_VELOCITY_GENERATION_START_TIME
      0.35
*LOAD_BODY_GENERALIZED_SET_PART
         5         0         1         0      10.0       0.0       0.0
         0         0         1         0         0         0         0      CENT
*DEFINE_CURVE
         1
                 0.0             0.00981
               100.0             0.00981
*DEFINE_ELEMENT_DEATH_BEAM_SET
        40      50.0
*DEFINE_ELEMENT_DEATH_SHELL
       100      20.0
*SET_BEAM
        40
       401       402
*SENSOR_DEFINE_FORCE
      1000   CONTACT  11004000         Z
*SENSOR_SWITCH
      1000    SENSOR      1000        GT       0.1         0       1.0       2.0
*TERMINATION_SENSOR
      1000
*SET_PART_LIST_COLLECT
         5
         1         2
*SET_PART_LIST_COLLECT
         5
         3
*END
"""


def _deck():
    return DynaParser.read_string(DECK)


def _one(deck, name):
    return next(k for k in deck.keywords if k.name.upper() == name)


def test_nothing_is_kept_as_text_and_a_rewrite_reads_the_same() -> None:
    deck = _deck()
    assert not deck.unsupported
    again = DynaParser.read_string(deck.write_string())
    assert again.compare(deck)
    assert again.write_string() == deck.write_string()


def test_the_fields_are_where_the_manual_puts_them() -> None:
    deck = _deck()
    scaled = _one(deck, "*DAMPING_PART_MASS_SET")
    assert (scaled["pid"], scaled["lcid"], scaled["flag"], scaled["stz"]) == (5, 100, 1, 0.5)
    plain = _one(deck, "*DAMPING_PART_MASS")
    assert len(plain.write()) == 2                   # no FLAG, no card 2
    assert _one(deck, "*INITIAL_VELOCITY_GENERATION_START_TIME")["stime"] == 0.35
    body = _one(deck, "*LOAD_BODY_GENERALIZED_SET_PART")
    assert (body["n1"], body["lcid"], body["az"], body["angtyp"]) == (5, 1, 1.0, "CENT")
    death = _one(deck, "*DEFINE_ELEMENT_DEATH_BEAM_SET")
    assert (death["eid"], death["time"], death.is_set) == (40, 50.0, True)
    switch = _one(deck, "*SENSOR_SWITCH")
    assert (switch["switid"], switch["logic"], switch["value"]) == (1000, "GT", 0.1)
    assert _one(deck, "*TERMINATION_SENSOR")["switid"] == 1000


def test_a_beam_set_and_collected_part_sets_are_in_the_graph() -> None:
    deck = _deck()
    assert deck.graph.beam_sets[40].ids.tolist() == [401, 402]
    assert deck.evaluate_set(40, kind="beam").ids.tolist() == [401, 402]
    # Two _COLLECT blocks with SID 5 are one set of three parts, not the last.
    assert deck.graph.part_sets[5].ids.tolist() == [1, 2, 3]


def test_a_renumbering_reaches_every_new_reference() -> None:
    deck = _deck()
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert _one(deck, "*DAMPING_PART_MASS_SET")["pid"] == 1005        # a part set
    assert _one(deck, "*DAMPING_PART_MASS_SET")["lcid"] == 1100
    assert _one(deck, "*LOAD_BODY_GENERALIZED_SET_PART")["n1"] == 1005
    assert _one(deck, "*DEFINE_ELEMENT_DEATH_BEAM_SET")["eid"] == 1040
    assert _one(deck, "*SET_BEAM").ids.tolist() == [1401, 1402]
    assert _one(deck, "*SENSOR_SWITCH")["switid"] == 2000
    assert _one(deck, "*SENSOR_SWITCH")["sensid"] == 2000
    assert _one(deck, "*TERMINATION_SENSOR")["switid"] == 2000
    assert report.complete


def test_a_switch_and_its_termination_are_found_by_their_id() -> None:
    deck = _deck()
    assert deck.definition(ids.SENSOR_SWITCH, 1000).name == "*SENSOR_SWITCH"
    report = deck.graph.validate()
    assert not [d for d in report.dangling if d.kind in (ids.SENSOR_SWITCH, ids.SENSOR)]
    assert not report.duplicates                     # _COLLECT blocks are one set
    broken = DynaParser.read_string(DECK.replace("*TERMINATION_SENSOR\n      1000",
                                                 "*TERMINATION_SENSOR\n      1001"))
    assert [d.missing_id for d in broken.graph.validate().dangling
            if d.kind == ids.SENSOR_SWITCH] == [1001]


def test_kg_mm_ms_to_t_mm_s_converts_every_new_quantity() -> None:
    deck = _deck()
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert report.ok and report.complete, report.summary()
    assert _one(deck, "*INITIAL_VELOCITY_GENERATION_START_TIME")["stime"] == pytest.approx(3.5e-4)
    assert _one(deck, "*DEFINE_ELEMENT_DEATH_BEAM_SET")["time"] == pytest.approx(0.05)
    assert _one(deck, "*SENSOR_SWITCH")["value"] == pytest.approx(100.0)   # kN -> N
    assert _one(deck, "*SENSOR_SWITCH")["timwin"] == pytest.approx(1e-3)
    assert _one(deck, "*SENSOR_SWITCH")["tdelay"] == pytest.approx(2e-3)
    assert _one(deck, "*LOAD_BODY_GENERALIZED_SET_PART")["xc"] == 10.0       # mm stays
    curves = {k.lcid: k for k in deck.keywords if k.name == "*DEFINE_CURVE"}
    damping, gravity = curves[100].header, curves[1].header
    assert (damping["sfa"], damping["sfo"]) == (pytest.approx(1e-3), pytest.approx(1e3))
    assert (gravity["sfa"], gravity["sfo"]) == (pytest.approx(1e-3), pytest.approx(1e6))


def test_a_negative_start_time_is_a_switch_id_and_stays_one() -> None:
    deck = DynaParser.read_string(DECK.replace("      0.35\n", "     -1000\n"))
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert _one(deck, "*INITIAL_VELOCITY_GENERATION_START_TIME")["stime"] == -1000
    assert report.complete
    ids.remap_ids(deck.keywords, ids.offset(1000))
    assert _one(deck, "*INITIAL_VELOCITY_GENERATION_START_TIME")["stime"] == -2000
    assert _one(deck, "*SENSOR_SWITCH")["switid"] == 2000


def test_a_switch_on_a_moment_sensor_converts_as_a_moment() -> None:
    deck = DynaParser.read_string(DECK.replace("         Z\n", "   XMOMENT\n"))
    convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert _one(deck, "*SENSOR_SWITCH")["value"] == pytest.approx(100.0)   # kN*mm -> N*mm


def test_a_switch_whose_sensor_is_unknown_is_reported() -> None:
    deck = DynaParser.read_string(DECK.replace("      1000   CONTACT", "      1001   CONTACT"))
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert not report.complete
    assert any("*SENSOR_SWITCH" in s.what for s in report.skipped)
    assert _one(deck, "*SENSOR_SWITCH")["value"] == 0.1
