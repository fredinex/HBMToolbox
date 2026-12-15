"""The *SENSOR_* keywords: round trip, options, several definitions, ids."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords import sensor as sk
from HBMToolbox.DynaParser.model import ids


def card(*values) -> str:
    """One fixed-format line: text left, numbers right, ten columns each."""
    out = ""
    for v in values:
        if v is None:
            out += " " * 10
        elif isinstance(v, str) and not v.lstrip("+-").isdigit():
            out += f"{v:<10}"
        else:
            out += f"{v:>10}"
    return out.rstrip() + "\n"


def read(body: str):
    return DynaParser.read_string("*KEYWORD\n" + body + "*END\n")


def roundtrip(body: str):
    deck = read(body)
    assert deck.unsupported_names == []
    assert deck.write_string() == "*KEYWORD\n" + body + "*END\n"
    return deck


def only(deck, name: str):
    found = deck.filter(name)
    assert len(found) == 1
    return found[0]


# -- round trips ----------------------------------------------------------------
CONTROL = ("*SENSOR_CONTROL\n" + card(10, "CONTACT", 5) + card("ON", 103, 104)
           + card(11, "CURVE", 7, 1, 2, "LASTSTEP") + card("OFF", 105)
           + card(12, "PRESSURE", 7, 0, 0, 0.5) + card("ON", 105)
           + card(13, "ELESET", 8, 1, -1, "SHELL") + card("ON", 106, 107, 108))


def test_control_three_card_forms_round_trip() -> None:
    deck = roundtrip(CONTROL)
    a, b, p, c = deck.filter("*SENSOR_CONTROL")
    assert (a.cntlid, a.type, a.typeid, a.initstt, a.swit1, a.swit2) == (
        10, "CONTACT", 5, "ON", 103, 104)
    assert (b.timeoff, b.nrep, b.defcv) == (1, 2, "LASTSTEP")
    assert p.defcv == 0.5                         # text or number
    assert (c.idiscl, c.nrep, c.estyp) == (1, -1, "SHELL")
    assert c.switches == [106, 107, 108]
    assert sk.SensorControlKeyword.form_of("PRESC-MOT") == "b"
    assert sk.SensorControlKeyword.form_of("eleset") == "c"


def test_control_card_one_a_keeps_what_an_older_deck_wrote_in_the_blank_columns() -> None:
    body = "*SENSOR_CONTROL\n" + card(1, "CONTACT", 5, 9, 0, "X") + card("ON", 3)
    kw = only(roundtrip(body), "*SENSOR_CONTROL")
    assert (kw["unused4"], kw["unused6"]) == (9, "X")


@pytest.mark.parametrize("name", [
    "*SENSOR_CONTROL", "*SENSOR_DEFINE_CALC-MATH", "*SENSOR_DEFINE_ELEMENT",
    "*SENSOR_DEFINE_FORCE", "*SENSOR_DEFINE_FUNCTION", "*SENSOR_DEFINE_MISC",
    "*SENSOR_DEFINE_NODE", "*SENSOR_SWITCH", "*SENSOR_SWITCH_CALC-LOGIC",
    "*SENSOR_SWITCH_SHELL_TO_VENT_TITLE"])
def test_every_keyword_resolves_with_title_and_empty(name: str) -> None:
    from HBMToolbox.DynaParser.core.registry import resolve
    cls, _ = resolve(name)
    assert cls is not None
    if not name.endswith("_TITLE"):
        cls2, _ = resolve(name + "_TITLE")
        assert cls2 is cls
    assert cls.read_block(name, name, [])      # an empty block reads


def test_title_option_on_every_keyword() -> None:
    # in the order the writer puts them
    body = (
        "*SENSOR_DEFINE_NODE_TITLE\nnode\n" + card(5, 1, 2, 0, None, "ACC")
        + "*SENSOR_DEFINE_ELEMENT_TITLE\nstrain\n" + card(1, "SOLID", 5, "XX", "STRAIN")
        + "*SENSOR_DEFINE_FORCE_TITLE\nforce\n" + card(2, "CONTACT", 5, "X", 0)
        + "*SENSOR_DEFINE_MISC_TITLE\nmisc\n" + card(4, "TIME")
        + "*SENSOR_DEFINE_CALC-MATH_TITLE\nmath\n" + card(104, "SUM", 1, 2)
        + "*SENSOR_DEFINE_FUNCTION_TITLE\nfunc\n" + card(3, 7, 1, 2)
        + "*SENSOR_SWITCH_TITLE\nswitch\n" + card(6, "SENSOR", 1, "GT", 1.0, 0, 0.0, 0.0)
        + "*SENSOR_SWITCH_CALC-LOGIC_TITLE\nlogic\n" + card(7, 6, -6)
        + "*SENSOR_SWITCH_SHELL_TO_VENT_TITLE\n" + card(9, "bag") + card(3, 1, 0.7, 1.0)
        + "*SENSOR_CONTROL_TITLE\nthe control\n" + card(10, "CONTACT", 5) + card("ON", 103))
    deck = roundtrip(body)
    titles = {kw.name: getattr(kw, "title", None) for kw in deck.keywords
              if kw.name.startswith("*SENSOR")}
    assert titles["*SENSOR_CONTROL_TITLE"] == "the control"
    assert titles["*SENSOR_DEFINE_NODE_TITLE"] == "node"
    assert titles["*SENSOR_SWITCH_TITLE"] == "switch"
    vent = only(deck, "*SENSOR_SWITCH_SHELL_TO_VENT_TITLE")
    assert (vent.abid, vent.heading, vent["id"]) == (9, "bag", 3)


def test_title_with_options_in_the_name() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT_SET_UPDATE_TITLE\nt\n"
            + card(1, "SHELL", 5, "XX", "STRAIN", "TOP", 1.0, 1.0) + card("AVG")
            + card(0.0, 1e20, 0.1))
    kw = only(roundtrip(body), "*SENSOR_DEFINE_ELEMENT_SET_UPDATE_TITLE")
    assert (kw.title, kw.setopt, kw.layer, kw.dtupd) == ("t", "AVG", "TOP", 0.1)


def test_several_definitions_in_one_block() -> None:
    body = ("*SENSOR_DEFINE_MISC\n" + card(1, "RIGIDBODY", 0, 7, "TX", "V", 0)
            + card(2, "CVBAG", "TEMP", 3) + card(3, "TIME")
            + "*SENSOR_DEFINE_CALC-MATH_UPDATE\n"
            + card(104, "SQRTSQRE", 91, 92, 93) + card(0.0, 1.0, 0.1)
            + card(105, "SUM", 91, -92) + card(0.0, 2.0, 0.2))
    deck = roundtrip(body)
    assert [k["sensid"] for k in deck.filter("*SENSOR_DEFINE_CALC-MATH")] == [104, 105]
    first, second = deck.filter("*SENSOR_DEFINE_CALC-MATH")
    assert (first.sens3, first.death, second.sens2, second.dtupd) == (93, 1.0, -92, 0.2)
    misc = deck.filter("*SENSOR_DEFINE_MISC")
    assert [m.mtype for m in misc] == ["RIGIDBODY", "CVBAG", "TIME"]
    assert misc[0].i2 == "TX" and misc[0].i1 == 7 and misc[1].i0 == "TEMP"


def test_blank_update_card_stays_a_card() -> None:
    body = ("*SENSOR_DEFINE_NODE_UPDATE\n" + card(1, 5, 0, 0, None, "ACC") + "\n"
            + card(2, 6, 0, 0, None, "VEL") + card(0.0, 1.0, 0.1))
    deck = DynaParser.read_string("*KEYWORD\n" + body + "*END\n")
    nodes = deck.filter("*SENSOR_DEFINE_NODE")
    assert [n.sensid for n in nodes] == [1, 2]
    assert nodes[1].dtupd == 0.1 and nodes[0].dtupd is None


def test_node_sensor_keeps_the_crd_column_older_decks_wrote() -> None:
    body = "*SENSOR_DEFINE_NODE_SET\n" + card(40, 5, 12, 1, 99, "COORD", "AVG")
    kw = only(roundtrip(body), "*SENSOR_DEFINE_NODE_SET")
    assert (kw.crd, kw.ctype, kw.setopt) == (99, "COORD", "AVG")


# -- element: the optional SETOPT card ----------------------------------------------
def test_element_set_setopt_card_is_optional_without_update() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT_SET\n" + card(1, "SHELL", 5, "XX", "STRAIN")
            + "*SENSOR_DEFINE_ELEMENT_SET\n" + card(2, "SHELL", 6, "YY", "STRAIN"))
    deck = roundtrip(body)
    kws = deck.filter("*SENSOR_DEFINE_ELEMENT_SET")
    assert [k.sensid for k in kws] == [1, 2]
    assert not kws[0].setopt_card


def test_element_set_setopt_card_with_value_or_blank() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT_SET\n"
            + card(1, "SHELL", 5, "XX", "STRAIN") + card("MAX")
            + card(2, "SHELL", -6, "YY", "STRAIN") + "\n"
            + card(3, "SOLID", 7, "VM", "STRESS"))
    deck = DynaParser.read_string("*KEYWORD\n" + body + "*END\n")
    one, two, three = deck.filter("*SENSOR_DEFINE_ELEMENT_SET")
    assert (one.setopt, one.setopt_card, two.setopt_card, three.setopt_card) == (
        "MAX", True, True, False)
    assert [k.sensid for k in (one, two, three)] == [1, 2, 3]
    again = DynaParser.read_string(deck.write_string())
    assert [k.sensid for k in again.filter("*SENSOR_DEFINE_ELEMENT_SET")] == [1, 2, 3]


def test_element_set_update_needs_the_setopt_card() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT_SET_UPDATE\n"
            + card(1, "SHELL", 5, "XX", "STRAIN") + "\n" + card(0.0, 1.0, 0.1))
    kw = only(roundtrip_blank_ok(body), "*SENSOR_DEFINE_ELEMENT_SET_UPDATE")
    assert kw.setopt is None and kw.death == 1.0


def roundtrip_blank_ok(body: str):
    deck = read(body)
    assert DynaParser.read_string(deck.write_string()).write_string() == deck.write_string()
    return deck


def test_element_layer_is_text_or_an_integration_point() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT\n" + card(1, "SHELL", 5, "XX", "STRESS", "TOP")
            + card(2, "SHELL", 5, "XX", "STRESS", 3) + card(3, "SOLID", 5, "F1000", "STRESS"))
    one, two, three = roundtrip(body).filter("*SENSOR_DEFINE_ELEMENT")
    assert (one.layer, two.layer, three.comp) == ("TOP", 3, "F1000")


# -- function sensors -----------------------------------------------------------------
def test_function_with_more_than_five_sensors() -> None:
    body = ("*SENSOR_DEFINE_FUNCTION\n"
            + card(1, 7, -7, 11, 12, 13, 14, 15) + card(16, 17)
            + card(2, 7, 11, 12))
    deck = roundtrip(body)
    big, small = deck.filter("*SENSOR_DEFINE_FUNCTION")
    assert big.sensors == [11, 12, 13, 14, 15, 16, 17]
    assert small.sensors == [11, 12]
    assert small.sensid == 2


def test_function_fifteen_sensors_use_two_extra_cards() -> None:
    body = ("*SENSOR_DEFINE_FUNCTION_UPDATE\n"
            + card(1, 7, -15, 2, 3, 4, 5, 6) + card(7, 8, 9, 10, 11, 12, 13, 14)
            + card(15, 16) + card(0.0, 5.0, 0.1))
    kw = only(roundtrip(body), "*SENSOR_DEFINE_FUNCTION_UPDATE")
    assert kw.sensors == list(range(2, 17)) and kw.dtupd == 0.1


def test_function_extra_cards_follow_the_count_when_it_is_edited() -> None:
    kw = only(read("*SENSOR_DEFINE_FUNCTION\n" + card(1, 7, 2, 3)), "*SENSOR_DEFINE_FUNCTION")
    kw["sens1"] = -7
    for i, v in enumerate((2, 3, 4, 5, 6, 7, 8), start=2):
        kw[f"sens{i}"] = v
    assert len(kw.write()) == 3                      # keyword name, card 1, one more
    assert kw.sensors == [2, 3, 4, 5, 6, 7, 8]


# -- calc-logic ----------------------------------------------------------------------------
def test_calc_logic_continuation_cards() -> None:
    body = ("*SENSOR_SWITCH_CALC-LOGIC\n"
            + card(101, 1, 2, 3, 4, 5, 6, 7) + card("+", 8, -9, 10, 11, 12, 13, 14)
            + card("+", 15, -16)
            + card(102, 1, -2))
    deck = roundtrip(body)
    long, short = deck.filter("*SENSOR_SWITCH_CALC-LOGIC")
    assert long.switches == [1, 2, 3, 4, 5, 6, 7, 8, -9, 10, 11, 12, 13, 14, 15, -16]
    assert long.continuations == 2 and short.switches == [1, -2]
    assert long["swit15"] == 15


def test_calc_logic_many_continuations() -> None:
    cards = "".join(card("+", *range(9 + 7 * i, 16 + 7 * i)) for i in range(5))
    body = "*SENSOR_SWITCH_CALC-LOGIC\n" + card(1, *range(2, 9)) + cards
    kw = only(roundtrip(body), "*SENSOR_SWITCH_CALC-LOGIC")
    assert kw.continuations == 5 and kw.switches == list(range(2, 44))


def test_calc_logic_adding_a_switch_adds_a_card() -> None:
    kw = only(read("*SENSOR_SWITCH_CALC-LOGIC\n" + card(1, 1, 2, 3, 4, 5, 6, 7)),
              "*SENSOR_SWITCH_CALC-LOGIC")
    kw["swit8"] = -9
    assert kw.write()[2].startswith("+") and kw.switches[-1] == -9


# -- shell to vent ---------------------------------------------------------------------------
def test_shell_to_vent_optional_cards() -> None:
    body = ("*SENSOR_SWITCH_SHELL_TO_VENT_ID\n"
            + card(5, "front bag") + card(3, 1, 0.7, 1.0)
            + card(10, 0.01, 0.5) + card(11, 0.02, -4.0)
            + card(6, "rear bag") + card(2, 0, 0.7))
    deck = roundtrip(body)
    front, rear = deck.filter("*SENSOR_SWITCH_SHELL_TO_VENT_ID")
    assert front.events == 2 and front.shell_sets == [(10, 0.01, 0.5), (11, 0.02, -4.0)]
    assert (rear.abid, rear.heading, rear.events) == (6, "rear bag", 0)


def test_shell_to_vent_without_option_and_up_to_fifteen_cards() -> None:
    cards = "".join(card(100 + i, float(i), 0.5) for i in range(1, 16))
    body = "*SENSOR_SWITCH_SHELL_TO_VENT\n" + card(3, 0, 0.7) + cards
    kw = only(roundtrip(body), "*SENSOR_SWITCH_SHELL_TO_VENT")
    assert kw.events == 15 and kw["ssid15"] == 115


def test_shell_to_vent_splits_a_sixteenth_card_off() -> None:
    cards = "".join(card(100 + i, float(i), 0.5) for i in range(1, 17))
    deck = read("*SENSOR_SWITCH_SHELL_TO_VENT\n" + card(3, 0, 0.7) + cards)
    assert len(deck.filter("*SENSOR_SWITCH_SHELL_TO_VENT")) == 2


# -- force and switch (existing) keep their ways -----------------------------------------------
def test_force_sensor_still_reads_update_and_title() -> None:
    body = ("*SENSOR_DEFINE_FORCE_UPDATE_TITLE\nt\n" + card(1, "CONTACT", 5, "X", 0)
            + card(0.0, 1.0, 0.1))
    kw = only(roundtrip(body), "*SENSOR_DEFINE_FORCE_UPDATE_TITLE")
    assert kw.title == "t" and kw.is_update and kw.dtupd == 0.1


def test_switch_title() -> None:
    body = "*SENSOR_SWITCH_TITLE\nhead acceleration\n" + card(
        6, "SENSOR", 1, "GT", 100.0, 0, 0.001, 0.0)
    kw = only(roundtrip(body), "*SENSOR_SWITCH_TITLE")
    assert kw.title == "head acceleration" and kw.value == 100.0


# -- choices --------------------------------------------------------------------------------------
def test_field_choices() -> None:
    assert "CONTACT" in sk.SensorControlKeyword.field_choices("type")
    assert sk.SensorControlKeyword.field_choices("estyp") == sk.CONTROL_ESTYPS
    assert sk.SensorSwitchKeyword.field_choices("logic") == ("LT", "GT")
    assert "SQRTSQRE" in sk.SensorDefineCalcMathKeyword.field_choices("calc")
    assert sk.SensorDefineElementKeyword.field_choices("layer") == ("BOT", "TOP")
    assert "NS2NSMIND" in sk.SensorDefineNodeKeyword.field_choices("setopt")
    assert "MAX" not in sk.SensorDefineElementKeyword.field_choices("etype")
    misc = sk.SensorDefineMiscKeyword
    assert misc.field_choices("i0", {"mtype": "CVBAG"}) == ("TEMP", "VOL")
    assert misc.field_choices("i0", {"mtype": "nfaile"})[0] == "SOLID"
    assert misc.field_choices("i2", {"mtype": "RIGIDBODY"}) == sk.RIGIDBODY_COMPONENTS
    assert misc.field_choices("i0", {"mtype": "TIME"}) == ()
    assert "XMOMENT" in sk.SensorDefineForceKeyword.field_choices("vid")
    assert sk.SensorDefineCalcMathKeyword.field_choices("nothing") == ()


def test_card_editor_hooks() -> None:
    cls = sk.SensorDefineElementKeyword
    assert cls.option_suffixes() == ["_SET", "_UPDATE"]
    names = [[f.name for f in c.fields][0]
             for c in cls.active_cards({}, "*SENSOR_DEFINE_ELEMENT_SET_UPDATE")]
    assert names == ["sensid", "setopt", "birth"]
    ctl = sk.SensorControlKeyword
    assert [f.name for f in ctl.active_cards({"type": "CURVE"}, "*SENSOR_CONTROL")[0].fields][3] \
        == "timeoff"
    assert "type" in ctl.controlling_fields()
    vent = sk.SensorSwitchShellToVentKeyword
    assert len(vent.active_cards({"ssid1": 4}, "*SENSOR_SWITCH_SHELL_TO_VENT_ID")) == 4


# -- ids -------------------------------------------------------------------------------------------
def renumber(body: str, kind: str, old: int, new: int):
    deck = read(body)
    deck.renumber_references(kind, old, new)
    return deck


def test_sensors_of_every_define_keyword_share_the_sensor_ids() -> None:
    body = ("*SENSOR_DEFINE_NODE\n" + card(1, 5, 0, 0, None, "ACC")
            + "*SENSOR_DEFINE_ELEMENT\n" + card(2, "SHELL", 5, "XX", "STRAIN")
            + "*SENSOR_DEFINE_FORCE\n" + card(3, "CONTACT", 5, "X")
            + "*SENSOR_DEFINE_MISC\n" + card(4, "TIME")
            + "*SENSOR_DEFINE_CALC-MATH\n" + card(5, "SUM", 1, -2, 3)
            + "*SENSOR_DEFINE_FUNCTION\n" + card(6, 7, 4, 5))
    deck = read(body)
    for sid in range(1, 7):
        assert deck.definition(ids.SENSOR, sid) is not None
    assert deck.definition(ids.SENSOR, 7) is None
    deck.renumber_references(ids.SENSOR, 2, 20)
    math = only(deck, "*SENSOR_DEFINE_CALC-MATH")
    assert math.sens2 == -20           # the sign stays


def test_calc_math_function_and_switch_references_follow_a_renumbering() -> None:
    body = ("*SENSOR_DEFINE_CALC-MATH\n" + card(5, "MULTIPLY", 1, -2)
            + "*SENSOR_DEFINE_FUNCTION\n" + card(6, 7, -7, 1, 2, 3, 4, 5) + card(8, 9)
            + "*SENSOR_SWITCH\n" + card(50, None, 5, "GT", 1.0))
    deck = read(body)
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.SENSOR])
    math = only(deck, "*SENSOR_DEFINE_CALC-MATH")
    func = only(deck, "*SENSOR_DEFINE_FUNCTION")
    assert (math.sensid, math.sens1, math.sens2) == (105, 101, -102)
    # SENS1 = -7 is a count, not an id; the sensors after it move
    assert (func.sens1, func.sens2, func.sens6, func.sens7, func.sens9) == (-7, 101, 105, 108, None)
    assert func.sens8 == 109
    assert only(deck, "*SENSOR_SWITCH").sensid == 105


def test_logic_switches_move_with_their_signs() -> None:
    body = ("*SENSOR_SWITCH_CALC-LOGIC\n" + card(101, 11, -12, -13, 14, 15, 16, 17)
            + card("+", 18, -19) + card(102, 101, 11))
    deck = read(body)
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.SENSOR_SWITCH])
    long, short = deck.filter("*SENSOR_SWITCH_CALC-LOGIC")
    assert long.switid == 1101 and long.switches == [1011, -1012, -1013, 1014, 1015, 1016,
                                                    1017, 1018, -1019]
    assert short.switches == [1101, 1011]
    assert deck.definition(ids.SENSOR_SWITCH, 1102) is short


def test_control_ids_and_switches() -> None:
    deck = read("*SENSOR_CONTROL\n" + card(10, "CONTACT", 5) + card("ON", 103, 104))
    assert deck.definition(ids.SENSOR_CONTROL, 10) is not None
    deck.renumber_references(ids.SENSOR_SWITCH, 104, 204)
    kw = only(deck, "*SENSOR_CONTROL")
    assert kw.swit2 == 204 and kw.swit1 == 103
    ids.remap_ids(deck.keywords, ids.offset(5), kinds=[ids.SENSOR_CONTROL])
    assert kw.cntlid == 15


CONTROL_TARGETS = {
    "AIRBAG": ids.AIRBAG, "BAGVENTPOP": ids.AIRBAG, "BELTPRET": ids.SEATBELT,
    "BELTRETRA": ids.SEATBELT, "BELTSLIP": ids.SEATBELT, "CONTACT": ids.CONTACT,
    "CONTACT2D": ids.CONTACT, "CNRB": ids.PART, "CPM": ids.AIRBAG,
    "DEF2RIG": ids.SWITCH_SET, "JOINT": ids.JOINT, "JOINTSTIF": ids.JOINT_STIFFNESS,
    "LOADTHM": ids.NODE_SET, "POREAIR": ids.PART, "RWALL": ids.RIGIDWALL,
    "SPOTWELD": ids.WELD, "CURVE": ids.CURVE, "PRESSURE": ids.SEGMENT_SET,
}


@pytest.mark.parametrize("word,kind", sorted(CONTROL_TARGETS.items()))
def test_control_typeid_kind_follows_type(word: str, kind: str) -> None:
    body = "*SENSOR_CONTROL\n" + card(1, word, 5) + card("ON", 9)
    deck = renumber(body, kind, 5, 50)
    assert only(deck, "*SENSOR_CONTROL").typeid == 50
    other = renumber(body, ids.NODE, 5, 50)             # another kind: untouched
    assert only(other, "*SENSOR_CONTROL").typeid == 5


@pytest.mark.parametrize("word", ["FUNCTION", "EM", "SPC", "PRESC-MOT", "PRESC-ORI",
                                  "CONSTRL", "M PRESSURE", "PZBC", "BPWPN"])
def test_control_types_without_an_id_kind_name_nothing(word: str) -> None:
    body = "*SENSOR_CONTROL\n" + card(1, word, -2) + card("ON", 9)
    deck = read(body)
    refs = [r for r in ids.refs_for(only(deck, "*SENSOR_CONTROL"))
            if getattr(r, "name", "") == "typeid"]
    assert refs == []


def test_every_control_type_is_mapped_or_declared_unnumbered() -> None:
    for word in sk.CONTROL_TYPES:
        if word == "ELESET":
            continue
        assert word in ids.CONTROL_TARGET_KINDS, word
    assert ids.CONTROL_TARGET_UNNUMBERED <= set(ids.CONTROL_TARGET_KINDS)


def test_eleset_kind_follows_estyp() -> None:
    for estyp, kind in (("SHELL", ids.SHELL_SET), ("SOLID", ids.SOLID_SET),
                        ("BEAM", ids.BEAM_SET), ("DISC", ids.DISCRETE_SET)):
        body = "*SENSOR_CONTROL\n" + card(1, "ELESET", 5, 0, 0, estyp) + card("ON", 9)
        assert only(renumber(body, kind, 5, 50), "*SENSOR_CONTROL").typeid == 50
    gap = read("*SENSOR_CONTROL\n" + card(1, "ELESET", 5, 0, 0, "NONSENSE") + card("ON", 9))
    report = ids.remap_ids(gap.keywords, ids.offset(1), kinds=[ids.PART])
    assert any("TYPE (or ESTYP)" in s.why for s in report.skipped)


def test_element_sensor_references() -> None:
    plain = "*SENSOR_DEFINE_ELEMENT\n" + card(1, "SHELL", 5, "F1000", "STRESS")
    deck = renumber(plain, ids.ELEMENT, 5, 50)
    assert only(deck, "*SENSOR_DEFINE_ELEMENT").elemid == 50
    deck = renumber(plain, ids.CURVE, 1000, 2000)             # the function in COMP
    assert only(deck, "*SENSOR_DEFINE_ELEMENT").comp == "F2000"
    for etype, kind in (("SHELL", ids.SHELL_SET), ("SOLID", ids.SOLID_SET),
                        ("BEAM", ids.BEAM_SET), ("DISC-ELE", ids.DISCRETE_SET)):
        body = ("*SENSOR_DEFINE_ELEMENT_SET\n" + card(1, etype, -5, "XX", "STRAIN"))
        kw = only(renumber(body, kind, 5, 50), "*SENSOR_DEFINE_ELEMENT_SET")
        assert kw.elemid == -50, etype                     # the sign stays
    kw = only(renumber("*SENSOR_DEFINE_ELEMENT\n" + card(1, "SHELL", 5, "XX", "STRESS"),
                       ids.SHELL_SET, 5, 50), "*SENSOR_DEFINE_ELEMENT")
    assert kw.elemid == 5


def test_node_sensor_references() -> None:
    plain = "*SENSOR_DEFINE_NODE\n" + card(1, 5, 6, 3, 9, "ACC")
    deck = read(plain)
    for kind, field, new in ((ids.NODE, "node1", 50), (ids.NODE, "node2", 60),
                             (ids.VECTOR, "vid", 30), (ids.COORDINATE, "crd", 90)):
        probe = read(plain)
        ids.remap_ids(probe.keywords, ids.substitute({5: 50, 6: 60, 3: 30, 9: 90}),
                      kinds=[kind])
        assert only(probe, "*SENSOR_DEFINE_NODE")[field] == new, field
    assert only(deck, "*SENSOR_DEFINE_NODE").node1 == 5
    sets = "*SENSOR_DEFINE_NODE_SET\n" + card(1, -5, 6, 0, None, "COORD", "AVG")
    kw = only(renumber(sets, ids.NODE_SET, 5, 50), "*SENSOR_DEFINE_NODE_SET")
    assert (kw.node1, kw.node2) == (-50, 6)
    kw = only(renumber(sets, ids.NODE_SET, 6, 60), "*SENSOR_DEFINE_NODE_SET")
    assert kw.node2 == 60                                  # a set when SETOPT is given
    free = "*SENSOR_DEFINE_NODE_SET\n" + card(1, -5, 6, 0, None, "COORD")
    gap = ids.remap_ids(read(free).keywords, ids.offset(1), kinds=[ids.NODE_SET])
    assert any("NODE2" in s.why for s in gap.skipped)      # a node or a set: reported


def test_misc_sensor_references_follow_mtype() -> None:
    cases = [
        (("ANGLE", None, 1, 2, 3, 4), ids.NODE, ("i1", "i2", "i3", "i4")),
        (("CURVE", None, 1), ids.CURVE, ("i1",)),
        (("CVBAG", "TEMP", 1), ids.AIRBAG, ("i1",)),
        (("MATSUM", "KINETIC", 1), ids.PART_SET, ("i1",)),
        (("NFAILE", "SOLID", 1), ids.SOLID_SET, ("i1",)),
        (("NFAILE", "SHELL", 1), ids.SHELL_SET, ("i1",)),
        (("NFAILE", "BEAM", 1), ids.BEAM_SET, ("i1",)),
        (("NFAILE", "DISC", 1), ids.DISCRETE_SET, ("i1",)),
        (("RETRACTOR", "FORCE", 1), ids.SEATBELT, ("i1",)),
        (("SLIPRING", "SLIP", 1), ids.SEATBELT, ("i1",)),
        (("RIGIDBODY", 0, 1, "TX", "V", 0), ids.PART, ("i1",)),
    ]
    for values, kind, fields in cases:
        probe = read("*SENSOR_DEFINE_MISC\n" + card(1, *values))
        ids.remap_ids(probe.keywords, ids.offset(100), kinds=[kind])
        kw = only(probe, "*SENSOR_DEFINE_MISC")
        for f in fields:
            assert isinstance(kw[f], int) and kw[f] > 100, (values, f)
        if values[0] == "RIGIDBODY":
            assert (kw.i2, kw.i3) == ("TX", "V")
    for values in (("BNDOUT", None, 7), ("ICVOL", "VOL", 7), ("TIME",)):
        probe = read("*SENSOR_DEFINE_MISC\n" + card(1, *values))
        ids.remap_ids(probe.keywords, ids.offset(100), kinds=[ids.PART, ids.CURVE, ids.AIRBAG])
        assert only(probe, "*SENSOR_DEFINE_MISC").i1 in (7, None)


def test_shell_to_vent_references() -> None:
    body = ("*SENSOR_SWITCH_SHELL_TO_VENT\n" + card(3, 0, -4.0) + card(10, 0.1, -5.0)
            + card(11, 0.2, 0.5))
    deck = read(body)
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART])
    assert only(deck, "*SENSOR_SWITCH_SHELL_TO_VENT")["id"] == 103
    deck = read(body)
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART_SET])
    assert only(deck, "*SENSOR_SWITCH_SHELL_TO_VENT")["id"] == 3     # ITYPE 0: a part
    deck = read(body.replace(card(3, 0, -4.0), card(3, 1, -4.0)))
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART_SET, ids.SHELL_SET, ids.CURVE])
    kw = only(deck, "*SENSOR_SWITCH_SHELL_TO_VENT")
    assert (kw["id"], kw.ssid1, kw.ssid2) == (103, 110, 111)
    assert (kw.c23, kw.c23v1, kw.c23v2) == (-104, -105, 0.5)         # negative: curves


def test_update_interval_curve_and_function_ids() -> None:
    body = ("*SENSOR_DEFINE_MISC_UPDATE\n" + card(1, "TIME") + card(0.0, 1.0, -9)
            + "*SENSOR_DEFINE_FUNCTION\n" + card(2, 7, 1))
    deck = read(body)
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.CURVE])
    assert only(deck, "*SENSOR_DEFINE_MISC_UPDATE").dtupd == -109.0
    assert only(deck, "*SENSOR_DEFINE_FUNCTION").func == 107


def test_the_new_kind_is_a_kind() -> None:
    assert ids.SENSOR_CONTROL in ids.ALL_KINDS
    assert ids.DEFINING_KEYWORDS[ids.SENSOR_CONTROL] == ("*SENSOR_CONTROL",)
    from HBMToolbox.DynaParser.keywords.include import OFFSET_KINDS
    assert sum(ids.SENSOR_CONTROL in k for k in OFFSET_KINDS.values()) == 1


def test_curve_function_names_a_control() -> None:
    deck = read("*DEFINE_CURVE_FUNCTION\n         1\n2+3*sensor(101) + SENSORD(7,0.0)\n")
    fn = only(deck, "*DEFINE_CURVE_FUNCTION")
    assert fn.control_refs == [101]
    assert fn.sensor_refs == [7]


def test_all_sensor_classes_are_declared_for_ids() -> None:
    declared = {c.__name__ for c in ids.undeclared_classes()}
    assert not [n for n in declared if n.startswith("Sensor")]




def test_a_set_sensor_without_its_setopt_card_keeps_its_own_block() -> None:
    """Two element set sensors under one keyword line need a SETOPT card each:
    one read without it is written alone, so no card is taken for another's."""
    body = ("*SENSOR_DEFINE_ELEMENT_SET\n" + card(1, "SOLID", 2, "XX", "STRAIN") + card("MAX")
            + "*SENSOR_DEFINE_ELEMENT_SET\n" + card(2, "SOLID", 2, "YY", "STRAIN")
            + "*SENSOR_DEFINE_ELEMENT_SET\n" + card(3, "SOLID", 3, "YY", "STRAIN") + card("AVG"))
    text = read(body).write_string()
    assert "STRAIN\n*SENSOR_DEFINE_ELEMENT_SET\n         3" in text      # 2 stands alone
    again = DynaParser.read_string(text).filter("*SENSOR_DEFINE_ELEMENT_SET")
    assert sorted((k.sensid, k.get("setopt")) for k in again) == [(1, "MAX"), (2, None), (3, "AVG")]


def test_misc_choices_keep_mtype_words_for_a_rigid_body() -> None:
    rigid = {"mtype": "RIGIDBODY"}
    misc = sk.SensorDefineMiscKeyword
    assert "RIGIDBODY" in misc.field_choices("mtype", rigid)
    assert "TX" in misc.field_choices("i2", rigid) and "A" in misc.field_choices("i3", rigid)


def test_sensor_control_sidr_and_force_airbag_part_of_the_draft_manual() -> None:
    body = ("*SENSOR_DEFINE_FORCE\n" + card(7, "CPG", 9, "X", 0, 40)
            + "*SENSOR_CONTROL\n" + card(1, "AIRBAG", 5, None, 2, None, 1) + card("ON", 3))
    deck = roundtrip(body)
    control = only(deck, "*SENSOR_CONTROL")
    assert (control["nrep"], control["sidr"]) == (2, 1)
    force = only(deck, "*SENSOR_DEFINE_FORCE")
    assert (force["crd"], force["airbpid"]) == (0, 40)
