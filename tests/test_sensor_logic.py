"""The sensor network read from a deck, its text, its checks, and the reduction."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.Tools import SensorCheck, read_sensor_network
from HBMToolbox.Tools.sensors import SensorReport
from tests.test_sensor_keywords import card


def deck_of(body: str):
    return DynaParser.read_string("*KEYWORD\n" + body + "*END\n")


def kinds(report: SensorReport) -> list[str]:
    return sorted(i.kind for i in report.issues)


FUNCTION_TEXT = "*DEFINE_FUNCTION\n" + card(7, "f") + "f(a,b)=a+b\n"

# the manual's example: switch 103 = (11 or 12 or 13) and (14 or 15)
MANUAL = (
    "*SENSOR_DEFINE_NODE\n" + card(1, 5, 0, 0, None, "ACC")
    + "*SENSOR_DEFINE_FORCE\n" + card(2, "CONTACT", 5, "X")
    + "*SENSOR_SWITCH\n"
    + "".join(card(n, None, 1, "GT", 1.0, 0, 0.0, 0.0) for n in (11, 12, 13, 14, 15))
    + "*SENSOR_SWITCH_CALC-LOGIC\n" + card(101, 11, -12, -13) + card(102, 14, -15)
    + card(103, 101, 102)
    + "*SENSOR_CONTROL\n" + card(10, "CONTACT", 5) + card("ON", 103))


def test_network_is_read() -> None:
    net = read_sensor_network(deck_of(MANUAL))
    assert sorted(net.sensors) == [1, 2] and sorted(net.controls) == [10]
    assert sorted(net.switches) == [11, 12, 13, 14, 15, 101, 102, 103]
    control = net.controls[10]
    assert (control.type, control.target, control.initial, control.switches) == (
        "CONTACT", 5, True, (103,))
    assert net.sensors[1].kind == "NODE" and net.sensors[2].kind == "FORCE"


def test_logic_expression_of_the_manual_example() -> None:
    net = read_sensor_network(deck_of(MANUAL))
    assert net.expression(101) == "11 or 12 or 13"
    assert net.expression(103) == "(11 or 12 or 13) and (14 or 15)"
    assert net.expression(11) == "11"
    assert net.basic_switches(103) == [11, 12, 13, 14, 15]
    assert net.switch_sensors(103) == [1]


def test_mixed_operators_are_parenthesized_left_to_right() -> None:
    net = read_sensor_network(deck_of(
        "*SENSOR_SWITCH_CALC-LOGIC\n" + card(9, 1, 2, -3, 4)))
    assert net.expression(9) == "((1 and 2) or 3) and 4"


def test_text_form() -> None:
    text = read_sensor_network(deck_of(MANUAL)).text()
    first = text.splitlines()[0]
    assert first == "control 10: CONTACT 5, on at start"
    assert "switch 1 of 1: switch 103 = (11 or 12 or 13) and (14 or 15)" in text
    assert "sensor 1: ACC of node 5" in text
    assert str(read_sensor_network(deck_of(MANUAL))) == text


def test_text_names_repeat_and_off_start() -> None:
    body = ("*SENSOR_CONTROL\n" + card(1, "RWALL", 3, 0, -1) + card("OFF", 11, 12)
            + card(2, "FUNCTION", -2) + card("ON", 11))
    text = read_sensor_network(deck_of(body)).text()
    assert "control 1: RWALL 3, off at start, cycle repeated forever" in text
    assert "control 2: FUNCTION (off value -2), on at start" in text
    assert "switch 1 of 2: switch 11 (not defined)" in text


def test_sources_through_calc_math_and_function() -> None:
    body = ("*SENSOR_DEFINE_NODE\n" + card(1, 5, 0, 0, None, "ACC")
            + "*SENSOR_DEFINE_FORCE\n" + card(2, "CONTACT", 5, "X")
            + "*SENSOR_DEFINE_CALC-MATH\n" + card(3, "SUM", 1, -2)
            + "*SENSOR_DEFINE_FUNCTION\n" + card(4, 7, 3, 1))
    net = read_sensor_network(deck_of(body))
    assert net.sources(4) == [1, 2]
    assert net.sources(1) == [1]
    assert "SUM of sensors 1, -2" in net.describe_sensor(3)
    assert "NODE" in net.describe_sensor(4)


def test_a_clean_network_is_ok() -> None:
    report = SensorCheck(deck_of(MANUAL)).run()
    assert report.ok, report.summary()
    assert "OK" in report.summary() and "1 control" in report.summary()


def test_missing_ids() -> None:
    body = ("*SENSOR_DEFINE_CALC-MATH\n" + card(3, "SUM", 1, 9)
            + "*SENSOR_DEFINE_FUNCTION\n" + card(4, 7, 3, 8) + FUNCTION_TEXT
            + "*SENSOR_SWITCH\n" + card(11, None, 3, "GT", 1.0) + card(12, None, 77, "LT", 1.0)
            + "*SENSOR_SWITCH_CALC-LOGIC\n" + card(101, 11, -55)
            + "*SENSOR_CONTROL\n" + card(10, "CONTACT", 5) + card("ON", 101, 66)
            + "*DEFINE_CURVE_FUNCTION\n" + card(2) + "sensor(99)+sensor(10)\n")
    report = SensorCheck(deck_of(body)).run()
    text = report.summary()
    assert "uses sensor 1, which is not defined" in text or "sensor 1" in text
    sensors = sorted(i.message for i in report.by_kind("missing sensor"))
    assert any("sensor 9" in m for m in sensors) and any("sensor 8" in m for m in sensors)
    assert any("sensor 77" in m for m in sensors) and any("sensor 1," in m for m in sensors)
    switches = [i.message for i in report.by_kind("missing switch")]
    assert any("switch 55" in m for m in switches) and any("switch 66" in m for m in switches)
    assert [i.message for i in report.by_kind("missing control")] == [
        "SENSOR(99) names a control that is not defined"]
    assert not report.by_kind("missing function")


def test_missing_function_and_termination_switch() -> None:
    body = ("*SENSOR_DEFINE_NODE\n" + card(1, 5)
            + "*SENSOR_DEFINE_FUNCTION\n" + card(4, 70, 1)
            + "*TERMINATION_SENSOR\n" + card(33))
    report = SensorCheck(deck_of(body)).run()
    assert report.by_kind("missing function")
    assert any("switch 33" in i.message for i in report.by_kind("missing switch"))


def test_cycles() -> None:
    body = ("*SENSOR_DEFINE_CALC-MATH\n" + card(1, "SUM", 2) + card(2, "SUM", 3)
            + card(3, "SUM", 1) + card(4, "SUM", 4)
            + "*SENSOR_SWITCH_CALC-LOGIC\n" + card(10, 11) + card(11, 10))
    report = SensorCheck(deck_of(body)).run()
    cycles = [i.message for i in report.by_kind("cycle")]
    assert any("1 -> 2 -> 3 -> 1" in m for m in cycles)
    assert any("4 -> 4" in m for m in cycles)
    assert any("switches combine" in m and "10 -> 11 -> 10" in m for m in cycles)


def test_a_function_that_names_itself_is_a_cycle() -> None:
    body = ("*SENSOR_DEFINE_FUNCTION\n" + card(5, 7, 6) + card(6, 7, 5) + FUNCTION_TEXT)
    assert SensorCheck(deck_of(body)).run().by_kind("cycle")


def test_swit1_negative() -> None:
    report = SensorCheck(deck_of("*SENSOR_SWITCH_CALC-LOGIC\n" + card(9, -1, 2))).run()
    assert [i.message for i in report.by_kind("logic sign")] == [
        "SWIT1 = -1 is negative; it must be positive"]


def test_unknown_calc() -> None:
    report = SensorCheck(deck_of("*SENSOR_DEFINE_CALC-MATH\n"
                                 + card(3, "AVERAGE", 1) + card(4, "SUM", 3))).run()
    assert [i.where for i in report.by_kind("calc")] == ["sensor 3"]
    assert "Table 42-2" in report.by_kind("calc")[0].message


def test_function_count() -> None:
    body = ("*SENSOR_DEFINE_NODE\n" + "".join(card(i, 5) for i in range(1, 9))
            + FUNCTION_TEXT
            + "*SENSOR_DEFINE_FUNCTION\n"
            + card(20, 7, -7, 1, 2, 3, 4, 5) + card(6, 7)         # right: seven
            + card(21, 7, -7, 1, 2, 3, 4, 5) + card(6)            # one short
            + card(22, 7, -3, 1, 2, 3, 4)                         # one too many
            + card(23, 7, -18, 1, 2, 3, 4, 5) + card(6, 7, 8) + card(1, 2, 3))
    report = SensorCheck(deck_of(body)).run()
    where = {i.where: i.message for i in report.by_kind("function count")}
    assert set(where) == {"sensor 21", "sensor 22", "sensor 23"}
    assert "says 7" in where["sensor 21"] and "hold 6" in where["sensor 21"]
    assert "limit is 15" in where["sensor 23"]


def test_set_sensors_combined_must_use_one_set() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT_SET\n"
            + card(91, "SOLID", -2, "XX", "STRAIN") + card(92, "SOLID", -2, "YY", "STRAIN")
            + card(93, "SOLID", -3, "ZZ", "STRAIN")
            + "*SENSOR_DEFINE_CALC-MATH\n" + card(104, "SQRTSQRE", 91, 92)
            + card(105, "SUM", 91, 93)
            + "*SENSOR_DEFINE_NODE_SET\n" + card(95, -4, 0, 0, None, "ACC")
            + card(96, 4, 0, 0, None, "ACC", "AVG")
            + "*SENSOR_DEFINE_FORCE\n" + card(97, "CONTACT", 1, "X")
            + "*SENSOR_DEFINE_CALC-MATH\n" + card(106, "SUM", 95, 97) + card(107, "SUM", 96, 93))
    report = SensorCheck(deck_of(body)).run()
    assert [i.where for i in report.by_kind("set mismatch")] == ["sensor 105"]
    assert "solid_set 2, solid_set 3" in report.by_kind("set mismatch")[0].message


def test_setopt_with_negative_id() -> None:
    body = ("*SENSOR_DEFINE_ELEMENT_SET\n" + card(1, "SHELL", -5, "XX", "STRAIN") + card("AVG")
            + "*SENSOR_DEFINE_NODE_SET\n" + card(2, -5, 0, 0, None, "ACC", "MAX")
            + card(3, 5, 0, 0, None, "ACC", "MAX"))
    report = SensorCheck(deck_of(body)).run()
    assert sorted(i.where for i in report.by_kind("setopt")) == ["sensor 1", "sensor 2"]


def test_switch_logic() -> None:
    body = ("*SENSOR_DEFINE_NODE\n" + card(1, 5)
            + "*SENSOR_SWITCH\n" + card(11, None, 1, "GE", 1.0) + card(12, None, 1, None, 1.0)
            + card(13, None, 1, "LT", 1.0))
    report = SensorCheck(deck_of(body)).run()
    assert [i.where for i in report.by_kind("switch logic")] == ["switch 11", "switch 12"]
    assert "'GE'" in report.by_kind("switch logic")[0].message


def test_control_without_switch_or_state() -> None:
    body = ("*SENSOR_CONTROL\n" + card(1, "CONTACT", 5) + card("ON")
            + card(2, "CONTACT", 6) + card("MAYBE", 3))
    report = SensorCheck(deck_of(body)).run()
    assert [i.where for i in report.by_kind("no switch")] == ["control 1"]
    assert [i.where for i in report.by_kind("initial state")] == ["control 2"]


def test_duplicate_ids() -> None:
    body = ("*SENSOR_DEFINE_NODE\n" + card(1, 5) + "*SENSOR_DEFINE_MISC\n" + card(1, "TIME")
            + "*SENSOR_SWITCH\n" + card(11, None, 1, "GT", 1.0) + card(11, None, 1, "LT", 1.0))
    report = SensorCheck(deck_of(body)).run()
    assert sorted(i.where for i in report.by_kind("duplicate id")) == ["sensor 1", "switch 11"]


def test_parameters_are_resolved() -> None:
    body = ("*PARAMETER\nI isens    1\n"
            "*SENSOR_DEFINE_NODE\n" + card("&isens", 5)
            + "*SENSOR_SWITCH\n" + card(11, None, "&isens", "GT", 1.0))
    report = SensorCheck(deck_of(body)).run()
    assert not report.by_kind("missing sensor")


def test_change_check_audits_sensors() -> None:
    from HBMToolbox.Tools import ChangeCheck
    before = deck_of(MANUAL)
    after = deck_of(MANUAL.replace(card(10, "CONTACT", 5) + card("ON", 103),
                                   card(10, "CONTACT", 5) + card("ON", 104)))
    report = ChangeCheck(before, after, audits=["sensors"]).run()
    assert "sensors" in report.categories
    audit = next(a for a in report.audits if a.name == "sensors")
    assert audit.new and audit.new[0].kind == "missing switch"


# -- reduce ---------------------------------------------------------------------------------
def _model() -> str:
    node = lambda n, x: f"{n:>8}{x:>16}{0.0:>16}{0.0:>16}\n"          # noqa: E731
    return (
        "*PART\npart 1\n" + card(1, 1, 1) + "*PART\npart 2\n" + card(2, 1, 1)
        + "*SECTION_SHELL\n" + card(1, 2) + card(1.0, 1.0, 1.0, 1.0)
        + "*MAT_ELASTIC\n" + card(1, 1e-9, 1000.0, 0.3)
        + "*NODE\n" + node(1, 0.0) + node(2, 1.0) + node(3, 2.0) + node(4, 3.0)
        + "*ELEMENT_SHELL\n" + card(1, 1, 1, 2, 3, 3) + card(2, 2, 2, 3, 4, 4)
        + "*RIGIDWALL_PLANAR_ID\n" + card(5, "wall") + card(0, 0, 0) + card(0, 0, 0, 0, 0, 1)
        + "*SENSOR_DEFINE_NODE\n" + card(1, 1, 2, 0, None, "ACC") + card(8, 3, 4, 0, None, "ACC")
        + "*SENSOR_DEFINE_CALC-MATH\n" + card(2, "SUM", 1)
        + "*SENSOR_SWITCH\n" + card(11, None, 2, "GT", 1.0) + card(12, None, 8, "GT", 1.0)
        + "*SENSOR_SWITCH_CALC-LOGIC\n" + card(13, 11, -12)
        + "*SENSOR_CONTROL\n" + card(20, "RWALL", 5) + card("ON", 13)
        + card(21, "RWALL", 9) + card("ON", 12))


def test_reduce_keeps_the_control_of_a_kept_entity_with_its_network() -> None:
    body = _model() + "*SENSOR_CONTROL\n" + card(30, "POREAIR", 1) + card("ON", 13) \
        + card(31, "POREAIR", 2) + card("ON", 12)
    reduced = deck_of(body).reduce(parts=[1])
    controls = sorted(k.cntlid for k in reduced.keywords if k.name == "*SENSOR_CONTROL")
    assert controls == [30]                    # part 1 is kept, part 2 and the wall are not
    for switch in (11, 12, 13):                # its switches and the logic over them
        assert reduced.definition("sensor_switch", switch) is not None
    for sensor in (1, 2, 8):                   # and what they watch, through CALC-MATH too
        assert reduced.definition("sensor", sensor) is not None
    assert not SensorCheck(reduced).run().by_kind("missing switch")
