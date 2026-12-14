"""*CONTROL_FORMING_*: every keyword reads, round-trips, names its columns, and
its ids are found and renumbered."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.control_protocol import unnamed_cards
from HBMToolbox.DynaParser.model import ids

I10 = "{:>10}"


def row(*values, width=10) -> str:
    return "".join(str(v).rjust(width) for v in values).rstrip()


DECKS = {
    "*CONTROL_FORMING_AUTO_NET": [row(1, "", 89, 5, 2209.82, -33.6, 1782.48),
                                  row(15.0, 15.0, -4.0),
                                  row(2, "", 89, 5, 3.0, 4.0, 5.0), row(1.0, 2.0, 3.0)],
    "*CONTROL_FORMING_AUTOCHECK": [row(1, "", 1, 3, 1)],
    "*CONTROL_FORMING_AUTOPOSITION_PARAMETER_SET_POSITIVE": [
        row(1, "", 3, 9999, 1, "", 1.6, "blankmv"),
        row(3, -7, 3, 1, 1, "", 1.6, "updiemv")],
    "*CONTROL_FORMING_AUTOPOSITION_PARAMETER": [row(2, 0, 3, 1, -1, 0.5, 0.0, "updiemv")],
    "*CONTROL_FORMING_AUTOPOSITION_PARAMETER_SET": [row(1, "", 3, 2, 1, "", 1.6, "&p")],
    "*CONTROL_FORMING_BESTFIT": [row(1, 5, 1, 1, -4, 7, 8), "t.k"],
    "*CONTROL_FORMING_BESTFIT_VECTOR": [row(1, -3, 0, 1, 0, 5, 6), "target.k"],
    "*CONTROL_FORMING_HOME_GAP": [row(3, 4, 1.1, 0.5, 1)],
    "*CONTROL_FORMING_INITIAL_THICKNESS": [row(1, 1012, -295.0, -607.0, -43.0, 524.0,
                                               607.0, 0.0)],
    "*CONTROL_FORMING_MAXID": [row(4, 5921980, 8790292, "", 1)],
    "*CONTROL_FORMING_ONESTEP": [row(6, 1.1, 0.0, 0.8, 1.0), "flat.k"],
    "*CONTROL_FORMING_ONESTEP_QUAD": [row(-7), ""],
    "*CONTROL_FORMING_ONESTEP_TRIA": [row(7), ""],
    "*CONTROL_FORMING_ONESTEP_QUAD2": [row(7, "", 0.5, 0.8, 0.3, "", 90, 2.0), ""],
    "*CONTROL_FORMING_ONESTEP_AUTO_CONSTRAINT": [row(1, 11, 12, 13)],
    "*CONTROL_FORMING_ONESTEP_DRAWBEAD": [row(22, 200, 1.6, 0.45)],
    "*CONTROL_FORMING_ONESTEP_FRICTION": [row(22, 10000.0, 0.1)],
    "*CONTROL_FORMING_ONESTEP_ORTHO": [row(1, 5, 6)],
    "*CONTROL_FORMING_OUTPUT": [row(1113, 13, "", 0.01, 5.0, 10.0, 15.0, 20.0)],
    "*CONTROL_FORMING_OUTPUT_INTFOR": [row(1113, 13, "", 0.01, -3213, "", "", ""),
                                       row(1114, 5, "", 0.02, 10.0, -3214)],
    "*CONTROL_FORMING_PARAMETER_READ": ["data.k", row("updiep", 1, 5, 30, 30),
                                        row("punchp", 1, 6, 30, 30)],
    "*CONTROL_FORMING_POSITION": [row(3, 10.0, 5), row(2, 5.0, 3)],
    "*CONTROL_FORMING_PRE_BENDING": [row(5, -1000.0, 1.0, 1.0, "", 234.0, 161.0, 81.6)],
    "*CONTROL_FORMING_PRE_BENDING_LOCAL": [row(5, -1000.0, 1.0, 1.0, "", "", "", ""),
                                           row(8)],
    "*CONTROL_FORMING_PROJECTION": [row(1, 2, 0.1, 0, 1)],
    "*CONTROL_FORMING_REMOVE_ADAPTIVE_CONSTRAINTS": [row(1)],
    "*CONTROL_FORMING_SCRAP_FALL": [row(1, 2, 3, 4, 1.0, 2.0, 5, 0),
                                    row(6, 0.0, 0.0, 0.0, 1.0, 1.0, 7, 0.0), row(9),
                                    row(10, "", 3, 4)],
    "*CONTROL_FORMING_SHELL_TO_TSHELL": [row(100, 2, 0, -41, 42)],
    "*CONTROL_FORMING_STONING": [row(1, 150.0, 4.0, 1.0, 9, 0, 0),
                                 row(101, 102, 5, 2)],
    "*CONTROL_FORMING_STRAIN_RATIO_SMOOTH": [row(-0.001, 0.35)],
    "*CONTROL_FORMING_TEMPLATE": [row(1, 10, 11, 12, 13, 14, 1, 0.0),
                                  row(92, "F", 1.5, 1.6, 1.4, 2.0e5, 7.8e-9, 0.28),
                                  row(500.0, 0.2, 37, 1, 1.0, 1.1, 0.1),
                                  row(1, 1000.0, 0, 0, -1.0, 6, 5e5),
                                  row(1, 0.5, 20, 10)],
    "*CONTROL_FORMING_TIPPING": [
        row(1, 1, 1, 1, 2), row(1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 23.0),
        row(2, 12.0, -6.0, 91.0),
        row(2, 2, 1, 1, -6),
        "       4         20.1878        -55.4753        -30.5631",
        "       5      0.00092581        -55.4871        -30.5094",
        "       6      7.61563E-4        -76.1135        -33.6276",
        "       1         20.1878        -55.4753        -30.5631",
        "       2      0.00925064        -55.5290        -30.5749",
        "       3     0.000757217        -52.4108        -51.2013",
        row(3, 0, 0, 0, 0)],
    "*CONTROL_FORMING_TIPPING_MOVES": [
        row(7, 1, 0, 1, 3), row(1, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 12.5),
        row(2, 100.0, 0.0, -5.0), row(1, 1.0, 0.0, 0.0, 1.0, 2.0, 3.0, -4.0)],
    "*CONTROL_FORMING_TRAVEL": [row(3, 1, "", 5, 1.1, 1, 4), row(2, 1, 10.0, "", "", 2)],
    "*CONTROL_FORMING_TRIM_MERGE": [row(1, 2.39)],
    "*CONTROL_FORMING_TRIM_SOLID_REFINEMENT": [row(1, 2)],
    "*CONTROL_FORMING_TRIMMING": [row(11, "", 1)],
    "*CONTROL_FORMING_UNFLANGING": [row(1, "", 50, 1.0, 1.0, 100, "", 2),
                                    row(21, 22, 23, 150.0, 24)],
    "*CONTROL_FORMING_UNFLANGING_OUTPUT": [row(1020, 0.0, 1020)],
    "*CONTROL_FORMING_USER": [row(1, 0, 0.76, 1.5, 1.6, 1.4, "F", 1),
                              row(90903, "", "", "", "", "", 0.1, 37),
                              row(1, 5000.0, 5e5, 5, 0.9, 20, 15, 1.1)],
}


KEYWORD_OF = {"*CONTROL_FORMING_TIPPING_MOVES": "*CONTROL_FORMING_TIPPING"}


def col(line: str, index: int) -> str:
    return line[10 * index: 10 * index + 10].strip()


def read(name: str):
    written = KEYWORD_OF.get(name, name)
    deck = DynaParser.read_string("\n".join(["*KEYWORD", written, *DECKS[name], "*END"]))
    return deck, next(k for k in deck.keywords if k.name.upper() == written)


@pytest.mark.parametrize("name", sorted(DECKS))
def test_reads_and_round_trips_exactly(name) -> None:
    _deck, kw = read(name)
    assert type(kw).__name__.startswith("ControlForming")
    assert kw.write() == [KEYWORD_OF.get(name, name), *DECKS[name]]
    assert unnamed_cards(kw) == []


def test_named_columns() -> None:
    _d, kw = read("*CONTROL_FORMING_ONESTEP_QUAD2")
    assert (kw.option, kw.autobd, kw.lcsdg, kw.dmgexp) == (7, 0.5, 90, 2.0)
    _d, kw = read("*CONTROL_FORMING_BESTFIT_VECTOR")
    assert (kw.nskip, kw.nsett, kw.filename) == (-3, 6, "target.k")
    _d, kw = read("*CONTROL_FORMING_OUTPUT_INTFOR")
    assert (kw.rows[0]["cid"], kw.rows[0]["y1_lcid"]) == (1113, -3213)
    _d, kw = read("*CONTROL_FORMING_TEMPLATE")
    assert (kw.al_fe, kw.mtyp, kw.d3plt, kw.vz) == ("F", 37, 10, -1.0)
    _d, kw = read("*CONTROL_FORMING_USER")
    assert (kw.al_fe, kw.mtype, kw.gap) == ("F", 37, 1.1)
    _d, kw = read("*CONTROL_FORMING_PARAMETER_READ")
    assert (kw.filename, kw.rows[0]["parname"], kw.rows[0]["end"]) == ("data.k", "updiep", 30)
    _d, kw = read("*CONTROL_FORMING_AUTOPOSITION_PARAMETER_SET_POSITIVE")
    assert (kw.rows[0]["pid"], kw.rows[0]["mpid"], kw.rows[0]["porder"]) == (1, 9999, "blankmv")
    _d, kw = read("*CONTROL_FORMING_STONING")
    assert (kw.direct, kw.sid, kw.itype) == (9, 5, 2)


def test_setting_a_field_keeps_the_rest() -> None:
    _d, kw = read("*CONTROL_FORMING_HOME_GAP")
    kw.gap = 2.0
    assert kw.write()[1] == row(3, 4, 2.0, 0.5, 1)


def test_pre_bending_local_adds_the_cid_card() -> None:
    cls = type(read("*CONTROL_FORMING_PRE_BENDING_LOCAL")[1])
    assert len(cls.active_cards({}, "*CONTROL_FORMING_PRE_BENDING")) == 1
    assert len(cls.active_cards({}, "*CONTROL_FORMING_PRE_BENDING_LOCAL")) == 2
    plain = DynaParser.read_string("*KEYWORD\n*CONTROL_FORMING_PRE_BENDING\n"
                                   + row(5, -1000.0) + "\n*END")
    assert plain.keywords[1].pset == 5


def test_onestep_options_resolve_to_one_class() -> None:
    classes = {type(read(n)[1]) for n in ("*CONTROL_FORMING_ONESTEP_QUAD2",)}
    deck = DynaParser.read_string("*KEYWORD\n*CONTROL_FORMING_ONESTEP_TRIA\n"
                                  + row(6) + "\nflat.k\n*END")
    assert {type(deck.keywords[1])} == classes
    assert deck.keywords[1].flatname == "flat.k"
    assert deck.keywords[1].write()[2] == "flat.k"


def _refs(name, kind):
    deck, kw = read(name)
    found = ids.find_references(deck.keywords, kind, range(1, 10_000_000))
    return deck, kw, found


def _shifted(name, kind, delta=1000):
    deck, kw = read(name)
    ids.remap_ids(deck.keywords, ids.offset(delta), kinds=[kind])
    return kw.write()[1:]


def test_ids_of_lists_follow_a_renumbering() -> None:
    out = _shifted("*CONTROL_FORMING_AUTO_NET", ids.PART)
    assert col(out[0], 3) == "1005" and col(out[2], 3) == "1005"
    out = _shifted("*CONTROL_FORMING_AUTO_NET", ids.VECTOR)
    assert col(out[0], 2) == "1089" and col(out[2], 2) == "1089"
    out = _shifted("*CONTROL_FORMING_AUTOPOSITION_PARAMETER_SET_POSITIVE", ids.PART_SET)
    assert [col(ln, 0) for ln in out] == ["1001", "1003"]
    out = _shifted("*CONTROL_FORMING_AUTOPOSITION_PARAMETER_SET_POSITIVE", ids.VECTOR)
    assert col(out[1], 1) == "-1007"
    out = _shifted("*CONTROL_FORMING_OUTPUT_INTFOR", ids.CURVE)
    assert [col(out[0], 0), col(out[0], 4)] == ["2113", "-4213"]
    assert col(out[1], 4) == "10.0" and col(out[1], 5) == "-4214"
    out = _shifted("*CONTROL_FORMING_TRAVEL", ids.VECTOR)
    assert [col(ln, 1) for ln in out] == ["1001", "1001"]
    out = _shifted("*CONTROL_FORMING_TRAVEL", ids.PART)
    assert col(out[0], 0) == "1003" and col(out[1], 0) == "1002"


def test_tipping_ids_by_set_and_the_point_cards_stay_put() -> None:
    out = _shifted("*CONTROL_FORMING_TIPPING", ids.PART)
    assert col(out[0], 0) == "1001"           # ITYPE 1: a part
    assert col(out[3], 0) == "2"              # ITYPE 2: a part set, not touched
    assert out[4:10] == DECKS["*CONTROL_FORMING_TIPPING"][4:10]
    assert col(out[10], 0) == "1003"          # ITYPE 0 reads as a part
    out = _shifted("*CONTROL_FORMING_TIPPING", ids.PART_SET)
    assert col(out[3], 0) == "1002" and col(out[0], 0) == "1"


@pytest.mark.parametrize("name, kind, field, first", [
    ("*CONTROL_FORMING_BESTFIT_VECTOR", ids.NODE_SET, "nsets", 5),
    ("*CONTROL_FORMING_HOME_GAP", ids.PART_SET, "psidu", 3),
    ("*CONTROL_FORMING_INITIAL_THICKNESS", ids.CURVE, "lcid", 1012),
    ("*CONTROL_FORMING_MAXID", ids.PART, "pid", 4),
    ("*CONTROL_FORMING_ONESTEP_QUAD2", ids.CURVE, "lcsdg", 90),
    ("*CONTROL_FORMING_ONESTEP_AUTO_CONSTRAINT", ids.NODE, "node2", 12),
    ("*CONTROL_FORMING_ONESTEP_DRAWBEAD", ids.NODE_SET, "ndset", 22),
    ("*CONTROL_FORMING_ONESTEP_ORTHO", ids.PART, "pid", 1),
    ("*CONTROL_FORMING_PRE_BENDING_LOCAL", ids.COORDINATE, "cid", 8),
    ("*CONTROL_FORMING_PROJECTION", ids.PART, "pidt", 2),
    ("*CONTROL_FORMING_REMOVE_ADAPTIVE_CONSTRAINTS", ids.PART, "pid", 1),
    ("*CONTROL_FORMING_STONING", ids.NODE, "node1", 101),
    ("*CONTROL_FORMING_STONING", ids.SHELL_SET, "sid", 5),
    ("*CONTROL_FORMING_TEMPLATE", ids.PART_SET, "blkid", 10),
    ("*CONTROL_FORMING_TEMPLATE", ids.CURVE, "lcss", 92),
    ("*CONTROL_FORMING_TRIMMING", ids.PART_SET, "psid", 11),
    ("*CONTROL_FORMING_UNFLANGING", ids.NODE, "ndouter", 24),
    ("*CONTROL_FORMING_USER", ids.PART, "blank", 1),
])
def test_scalar_ids_are_found_and_renumbered(name, kind, field, first) -> None:
    deck, kw, found = _refs(name, kind)
    assert found.references, name
    ids.remap_ids(deck.keywords, ids.offset(100_000), kinds=[kind])
    value = getattr(kw, field)
    assert abs(value) == first + 100_000


def test_scrap_fall_sets_are_one_or_three_cards() -> None:
    deck, kw = read("*CONTROL_FORMING_SCRAP_FALL")
    assert [len(dict(r)) for r in kw.rows] == [17, 8]
    assert kw.rows[0]["newid"] == 9 and kw.rows[1]["pid"] == 10
    report = ids.remap_ids(deck.keywords, ids.offset(10), kinds=[ids.PART])
    assert report.complete
    assert kw.rows[0]["pid"] == 11 and kw.rows[0]["idrgd"] == 15 and kw.rows[0]["newid"] == 19
    assert kw.rows[1]["pid"] == 20


def test_template_type_selects_part_sets() -> None:
    deck = DynaParser.read_string("\n".join(
        ["*KEYWORD", "*CONTROL_FORMING_TEMPLATE", row(1, 10, 11, 12, 13, 14, 1, 0.0),
         "", "", "", "", "*END"]))
    ids.remap_ids(deck.keywords, ids.offset(5), kinds=[ids.PART_SET])
    assert deck.keywords[1].blkid == 15 and deck.keywords[1].bndl == 19


def test_tipping_move_cards_are_named_by_move() -> None:
    _d, kw = read("*CONTROL_FORMING_TIPPING_MOVES")
    row0 = kw.rows[0]
    assert (row0["nmove"], row0["rot_tran1"], row0["v12"], row0["x01"], row0["z01"],
            row0["dista1"]) == (3, 1, 1.0, 10.0, 30.0, 12.5)
    assert (row0["rot_tran2"], row0["dx2"], row0["dz2"]) == (2, 100.0, -5.0)
    assert (row0["rot_tran3"], row0["x03"], row0["dista3"]) == (1, 1.0, -4.0)
    row0["dx2"] = 50.0
    assert kw.write()[3] == row(2, 50.0, 0.0, -5.0)


def test_tipping_point_cards_are_named() -> None:
    _d, kw = read("*CONTROL_FORMING_TIPPING")
    point_set = kw.rows[1]
    assert (point_set["p1"], point_set["x1"], point_set["z3"], point_set["p6"]) == (
        4, 20.1878, -33.6276, 3)


def test_forming_fields_have_units() -> None:
    from HBMToolbox.DynaParser.core.registry import registered_classes
    from HBMToolbox.Tools.units.catalog import FIELD_DIMENSIONS, dimensional_fields

    for cls in registered_classes().values():
        if cls.keyword.startswith("*CONTROL_FORMING"):
            missing = set(dimensional_fields(cls)) - set(FIELD_DIMENSIONS.get(cls.keyword, {}))
            assert not missing, (cls.keyword, missing)
