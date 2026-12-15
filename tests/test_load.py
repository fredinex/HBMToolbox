"""The ``*LOAD_*`` keywords: body / node / rigid-body / shell loads."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser import read_string
from HBMToolbox.DynaParser.keywords.load import (
    LoadBodyKeyword,
    LoadBodyPartsKeyword,
    LoadNodeKeyword,
    LoadRigidBodyKeyword,
    LoadShellKeyword,
)


def _i(v):
    return f"{int(v):>10d}"


def _f(v):
    return f"{float(v):>10}"


def _only(deck, kind):
    return next(kw for kw in deck.keywords if type(kw) is kind)


def _roundtrip(text):
    return read_string(text).write_string()


def test_load_body_direction_card() -> None:
    text = "*KEYWORD\n*LOAD_BODY_RX\n" + _i(7) + _f(2.0) + _i(0) + _f(1.0) + _f(2.0) \
        + _f(3.0) + _i(5) + "\n*END\n"
    kw = _only(read_string(text), LoadBodyKeyword)
    assert kw.lcid == 7 and kw.sf == 2.0 and kw.cid == 5
    assert (kw.xc, kw.yc, kw.zc) == (1.0, 2.0, 3.0)        # centre of rotation
    assert _roundtrip(text) == text


def test_load_body_parts_is_part_set() -> None:
    text = "*KEYWORD\n*LOAD_BODY_PARTS\n" + _i(200) + "\n*END\n"
    kw = _only(read_string(text), LoadBodyPartsKeyword)
    assert kw.psid == 200
    assert _roundtrip(text) == text


def test_load_node_point_and_set_rows() -> None:
    text = ("*KEYWORD\n*LOAD_NODE_POINT\n"
            + _i(101) + _i(3) + _i(8) + _f(2.0) + "\n"
            + _i(102) + _i(1) + _i(8) + _f(1.0) + "\n*END\n")
    kw = _only(read_string(text), LoadNodeKeyword)
    assert kw.rows.column("nid").tolist() == [101, 102]
    assert kw.rows.column("dof").tolist() == [3, 1]
    assert kw.rows.column("sf").tolist() == [2.0, 1.0]
    assert not kw.is_set
    assert _roundtrip(text) == text


def test_load_node_set_follower_keeps_orientation_nodes() -> None:
    # DOF 4 (follower force) uses M1..M3; the trailing node columns must survive
    text = ("*KEYWORD\n*LOAD_NODE_SET\n"
            + _i(5) + _i(4) + _i(9) + _f(1.0) + _i(0) + _i(11) + _i(12) + _i(13)
            + "\n*END\n")
    kw = _only(read_string(text), LoadNodeKeyword)
    assert kw.is_set
    assert [kw.rows.column(c)[0] for c in ("m1", "m2", "m3")] == [11, 12, 13]
    assert _roundtrip(text) == text


def test_load_rigid_body_card() -> None:
    text = "*KEYWORD\n*LOAD_RIGID_BODY\n" + _i(27) + _i(2) + _i(12) + _f(-1.0) + "\n*END\n"
    kw = _only(read_string(text), LoadRigidBodyKeyword)
    assert kw.rows.column("pid").tolist() == [27]
    assert kw.rows.column("sf").tolist() == [-1.0]
    assert _roundtrip(text) == text


def test_load_shell_element_rows() -> None:
    text = ("*KEYWORD\n*LOAD_SHELL_ELEMENT\n"
            + _i(30001) + _i(3) + _f(-1.0) + "\n"
            + _i(30002) + _i(3) + _f(-1.0) + "\n*END\n")
    kw = _only(read_string(text), LoadShellKeyword)
    assert kw.rows.column("eid").tolist() == [30001, 30002]
    assert not kw.has_id and not kw.is_set
    assert _roundtrip(text) == text


def test_load_shell_set_id_with_heading() -> None:
    text = ("*KEYWORD\n*LOAD_SHELL_SET_ID\n"
            + _i(42) + " blast pressure\n"
            + _i(7) + _i(3) + _f(-2.0) + _f(0.001) + "\n*END\n")
    kw = _only(read_string(text), LoadShellKeyword)
    assert kw.has_id and kw.is_set
    assert kw.id_value == 42 and kw.heading == " blast pressure"
    assert kw.rows.column("at").tolist() == [0.001]
    assert _roundtrip(text) == text          # heading round-trips verbatim


def test_add_load_shell_set_helper() -> None:
    """Deck.add_load_shell_set creates a *LOAD_SHELL_SET_ID and returns it."""
    deck = read_string("*KEYWORD\n*END\n")
    kw = deck.add_load_shell_set(42, esid=501, lcid=7, sf=-1.5, at=0.01,
                              heading="holder pressure")
    assert type(kw) is LoadShellKeyword
    assert kw.name == "*LOAD_SHELL_SET_ID" and kw.has_id and kw.is_set
    assert kw.id_value == 42 and kw.heading == "holder pressure"
    assert kw.rows.column("eid").tolist() == [501]
    assert kw.rows.column("lcid").tolist() == [7]
    assert kw.rows.column("sf").tolist() == [-1.5]
    assert kw.rows.column("at").tolist() == [0.01]
    assert deck.filter("*LOAD_SHELL")[0] is kw
    # defaults: at 0.0, empty heading
    kw2 = deck.add_load_shell_set(43, 502, 8, 2.0)
    assert kw2.rows.column("at").tolist() == [0.0] and kw2.heading == ""
    out = deck.write_string()
    assert read_string(out).write_string() == out          # round-trips


def test_load_body_vector_reads_its_direction_card() -> None:
    text = ("*KEYWORD\n*LOAD_BODY_VECTOR\n"
            + _i(9) + _f(1.0) + _i(0) + _f(0.0) + _f(0.0) + _f(0.0) + _i(0) + "\n"
            + _f(-1.0) + _f(2.0) + _f(3.0) + "\n*END\n")
    deck = read_string(text)
    kw = _only(deck, LoadBodyKeyword)
    assert "*LOAD_BODY_VECTOR" not in deck.unsupported_names
    assert (kw.lcid, kw.sf, kw.v1, kw.v2, kw.v3) == (9, 1.0, -1.0, 2.0, 3.0)
    assert deck.write_string().splitlines()[2:4] == text.splitlines()[2:4]
    assert read_string(deck.write_string()).write_string() == deck.write_string()


def test_load_body_without_vector_has_no_direction_card() -> None:
    kw = _only(read_string("*KEYWORD\n*LOAD_BODY_Z\n" + _i(9) + _f(1.0) + "\n*END\n"),
               LoadBodyKeyword)
    assert kw.get("v1") is None and len(kw.write()) == 2


def _curves(*ids: int) -> str:
    return "".join(f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"
                   for i in ids)


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)

def test_load_body_lciddr_is_a_curve_reference() -> None:
    def build(lciddr) -> str:
        return ("*KEYWORD\n" + _curves(7, 8) + "*LOAD_BODY_Z\n"
                + _card(7, 1.0, lciddr) + "*END\n")
    deck = read_string(build(8))
    kw = deck.filter("*LOAD_BODY_Z")[0]
    deck.renumber_references("curve", 8, 80)
    assert (kw["lcid"], kw["lciddr"]) == (7, 80)
    assert _missing(build(99), "curve") == [99]
    assert _missing(build(0), "curve") == []
    assert _missing(build(8), "curve") == []
