"""*SENSOR_DEFINE_FORCE parsing, the _UPDATE option, and multiple definitions."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_sensor_define_force_multiple() -> None:
    src = (
        "*KEYWORD\n*SENSOR_DEFINE_FORCE\n"
        "         1CONTACT            5X                  0\n"
        "         2JOINT              7M                  0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    sensors = deck.filter("*SENSOR_DEFINE_FORCE")
    assert [s["sensid"] for s in sensors] == [1, 2]
    # FTYPE/VID are alphanumeric and kept as strings.
    assert (sensors[0]["ftype"], sensors[0]["vid"]) == ("CONTACT", "X")
    assert sensors[1]["ftype"] == "JOINT"
    assert deck.unsupported_names == []
    # Both definitions re-group under one keyword line on write.
    assert deck.write_string() == src


def test_sensor_define_force_update_option() -> None:
    src = (
        "*KEYWORD\n*SENSOR_DEFINE_FORCE_UPDATE\n"
        "         3SPC               11XL                 0\n"
        "       0.0     1e+20       0.1\n*END\n"
    )
    deck = DynaParser.read_string(src)
    sensor = deck.filter("*SENSOR_DEFINE_FORCE")[0]
    assert sensor.name == "*SENSOR_DEFINE_FORCE_UPDATE"
    assert sensor.is_update
    assert sensor["sensid"] == 3
    assert (sensor["birth"], sensor["dtupd"]) == (0.0, 0.1)   # the UPDATE card is parsed
    assert deck.write_string() == src


def _curves(*ids: int) -> str:
    return "".join(f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"
                   for i in ids)


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)

_SENSOR_TARGETS = {
    "X-SECTION": "cross_section", "RWALL": "rigidwall", "JOINTSTIF": "joint_stiffness",
    "AIRBAG": "airbag", "CONTACT": "contact",
}


def _sensor(ftype, typeid, crd=0) -> str:
    return ("*KEYWORD\n*SENSOR_DEFINE_FORCE\n"
            f"{1:>10}{ftype:<10}{typeid:>10}{'X':<10}{crd:>10}\n*END\n")


def test_sensor_force_typeid_kind_follows_ftype() -> None:
    from HBMToolbox.DynaParser.model import ids
    for ftype, kind in _SENSOR_TARGETS.items():
        deck = DynaParser.read_string(_sensor(ftype, 5))
        kw = deck.filter("*SENSOR_DEFINE_FORCE")[0]
        deck.renumber_references(kind, 5, 50)
        assert kw["typeid"] == 50, ftype
        other = DynaParser.read_string(_sensor(ftype, 5))
        other.renumber_references("part", 5, 50)       # a different kind: untouched
        assert other.filter("*SENSOR_DEFINE_FORCE")[0]["typeid"] == 5, ftype
        kw = DynaParser.read_string(_sensor(ftype, 5)).filter("*SENSOR_DEFINE_FORCE")[0]
        ids.remap_ids([kw], ids.offset(100), kinds=[getattr(ids, kind.upper())])
        assert kw["typeid"] == 105, ftype


def test_sensor_force_typeid_is_validated_where_the_kind_is_known() -> None:
    assert _missing(_sensor("X-SECTION", 9), "cross_section") == [9]
    assert _missing(_sensor("X-SECTION", 0), "cross_section") == []
    # A CONTACT sensor names a contact, not a cross section.
    deck = DynaParser.read_string(_sensor("CONTACT", 9))
    deck.renumber_references("cross_section", 9, 90)
    assert deck.filter("*SENSOR_DEFINE_FORCE")[0]["typeid"] == 9
    assert _missing(_sensor("CONTACT", 9), "contact") == [9]


def test_sensor_force_crd_is_a_coordinate_reference() -> None:
    deck = DynaParser.read_string(_sensor("X-SECTION", 0, 6))
    deck.renumber_references("coordinate", 6, 60)
    assert deck.filter("*SENSOR_DEFINE_FORCE")[0]["crd"] == 60
    assert _missing(_sensor("X-SECTION", 0, 77), "coordinate") == [77]
    assert _missing(_sensor("X-SECTION", 0, 0), "coordinate") == []


_CONTACT_ID = ("*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n"
               + _card(5) + _card(0, 0, 0, 0) + _card(0.1, 0.1) + _card())


def test_sensor_force_contact_follows_the_contact_id() -> None:
    from HBMToolbox.DynaParser.model import ids
    text = _sensor("CONTACT", 5).replace("*END", _CONTACT_ID + "*END")
    assert _missing(text, "contact") == []
    assert _missing(_sensor("CONTACT", 5), "contact") == [5]
    deck = DynaParser.read_string(text)
    contact = deck.filter("*CONTACT")[0]
    deck.renumber_references("contact", 5, 50)
    assert deck.filter("*SENSOR_DEFINE_FORCE")[0]["typeid"] == 50
    assert contact.cid == 5, "the defining card is the caller's"
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.CONTACT])
    assert contact.cid == 105 and deck.filter("*SENSOR_DEFINE_FORCE")[0]["typeid"] == 150


def _vector_sensor(vid: str) -> str:
    return ("*KEYWORD\n*DEFINE_VECTOR\n" + _card(7, "0.0", "0.0", "0.0", "0.0", "0.0", "1.0")
            + "*SENSOR_DEFINE_FORCE\n"
            f"{1:>10}{'AIRBAG':<10}{0:>10}{vid:<10}{0:>10}\n*END\n")


def test_sensor_force_vid_is_a_vector_when_numeric_and_a_word_otherwise() -> None:
    assert _missing(_vector_sensor("7"), "vector") == []
    assert _missing(_vector_sensor("8"), "vector") == [8]
    assert _missing(_vector_sensor("XMOMENT"), "vector") == []
    deck = DynaParser.read_string(_vector_sensor("7"))
    deck.renumber_references("vector", 7, 70)
    assert deck.filter("*SENSOR_DEFINE_FORCE")[0]["vid"] == "70"
    assert "70" in deck.write_string()
    word = DynaParser.read_string(_vector_sensor("XMOMENT"))
    word.renumber_references("vector", 7, 70)
    assert word.write_string() == _vector_sensor("XMOMENT")
    same = _vector_sensor("7")
    assert DynaParser.read_string(same).write_string() == same
