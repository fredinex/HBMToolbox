"""*CONTROL_MPP_* keywords (control_mpp.py): parse, round trip, fields, options, ids."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids


def _row(*values, width=10) -> str:
    return "".join("" if v is None else str(v).rjust(width) for v in values)


def _read(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + "\n".join(blocks) + "\n*END\n")


def _lines(deck) -> list[str]:
    return [ln for kw in deck.keywords if kw.name not in ("*KEYWORD", "*END")
            for ln in kw.write()]


def _kw(deck, name):
    return next(k for k in deck.keywords if k.name.upper() == name)


#: keyword line -> (card lines, {field: value} of the first card)
CASES = {
    "*CONTROL_MPP_CONTACT_GROUPABLE": ([_row(5)], {"grp": 5}),
    "*CONTROL_MPP_DECOMPOSITION_ADJUST_MTYPE_COST":
        ([_row(24, 2.0, 5.0), _row(1, 1.5)], {"typeid": 24, "a": 2.0, "b": 5.0}),
    "*CONTROL_MPP_DECOMPOSITION_ADJUST_PART_COST":
        ([_row(7, 2.0, 0.5)], {"pid": 7, "a": 2.0, "b": 0.5}),
    "*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS":
        ([_row(7, 0, 4, 2, 16), _row(3, 11)],
         {"id": 7, "type": 0, "nproc": 4, "frstp": 2, "nptot": 16}),
    "*CONTROL_MPP_DECOMPOSITION_BAGREF": ([_row(1, 2, 3, 4, 5, 6, 7, 8), _row(9)],
                                          {"bagid1": 1, "bagid8": 8}),
    "*CONTROL_MPP_DECOMPOSITION_CONTACT_DISTRIBUTE": ([_row(3, 4, 5)],
                                                      {"id1": 3, "id3": 5}),
    "*CONTROL_MPP_DECOMPOSITION_CONTACT_ISOLATE": ([_row(3, 4)], {"id2": 4}),
    "*CONTROL_MPP_DECOMPOSITION_DEFORMED_GEOMETRY": ([_row(1)], {"sph": 1}),
    "*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_ALE_ELEMENTS": ([_row(1)], {"overlap": 1}),
    "*CONTROL_MPP_DECOMPOSITION_ELCOST": ([_row(3)], {"itype": 3}),
    "*CONTROL_MPP_DECOMPOSITION_NUMPROC": ([_row(48)], {"n": 48}),
    "*CONTROL_MPP_DECOMPOSITION_OUTDECOMP": ([_row(2)], {"itype": 2}),
    "*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE":
        ([_row(1, 2, -3), _row(4)], {"id1": 1, "id3": -3}),
    "*CONTROL_MPP_DECOMPOSITION_PARTSET_DISTRIBUTE": ([_row(11, 12)], {"id2": 12}),
    "*CONTROL_MPP_DECOMPOSITION_REDECOMPOSITION":
        ([_row(0.5, 2, 1.5, 1, 0.1, -0.2)],
         {"freq": 0.5, "defgeo": 2, "weight": 1.5, "remsph": 1, "stime": 0.1,
          "sampt": -0.2}),
    "*CONTROL_MPP_DECOMPOSITION_SCALE_CONTACT_COST":
        ([_row(2.5, 1, 2, 3, 4, 5, 6, 7), _row(8, 9)], {"sf": 2.5, "id7": 7}),
    "*CONTROL_MPP_DECOMPOSITION_SCALE_FACTOR_SPH": ([_row(1.2)], {"sf": 1.2}),
    "*CONTROL_MPP_REBALANCE": ([_row(100, 1, 1, 5)],
                               {"ncycle": 100, "icoor": 1, "icost": 1, "thres": 5}),
    "*CONTROL_REFINE_MPP_DISTRIBUTION":
        ([_row(-2, 0.1, 0.2, 0.3, 1.5, 1.6, 1.7)],
         {"id": -2, "dx": 0.1, "dz": 0.3, "ex": 1.5, "ez": 1.7}),
}

TEXT = {
    "*CONTROL_MPP_DECOMPOSITION_FILE": ("decomp.bin", "name"),
    "*CONTROL_MPP_DECOMPOSITION_METHOD": ("GREEDY", "name"),
    "*CONTROL_MPP_DECOMPOSITION_RCBLOG": ("rcb.log", "filename"),
}

FLAGS = [
    "*CONTROL_MPP_DECOMPOSITION_AUTOMATIC", "*CONTROL_MPP_DECOMPOSITION_CHECK_SPEED",
    "*CONTROL_MPP_DECOMPOSITION_DISABLE_UNREF_CURVES",
    "*CONTROL_MPP_DECOMPOSITION_DISTRIBUTE_SPH_ELEMENTS",
    "*CONTROL_MPP_DECOMPOSITION_FLAG_STRESS_STRAIN_CURVE",
    "*CONTROL_MPP_DECOMPOSITION_NODISTRIBUTE_DES_ELEMENTS",
    "*CONTROL_MPP_DECOMPOSITION_SHOW", "*CONTROL_MPP_IO_NOTIEDIO",
    "*CONTROL_MPP_IO_SWAPBYTES", "*CONTROL_MPP_MATERIAL_MODEL_DRIVER",
]


@pytest.mark.parametrize("name", CASES)
def test_cards_round_trip_and_fields(name) -> None:
    cards, expected = CASES[name]
    deck = _read(name, *cards)
    kw = _kw(deck, name)
    assert type(kw).__module__.endswith("control_mpp")
    assert _lines(deck) == [name, *cards]
    for field, value in expected.items():
        if type(kw).HAS_ROWS and not type(kw).CARDS:        # a list: the first set
            assert kw.rows[0][field] == value
            continue
        assert kw.values[field] == value
        assert getattr(kw, field) == value


@pytest.mark.parametrize("name", FLAGS)
def test_flags(name) -> None:
    deck = _read(name)
    assert type(_kw(deck, name)).__module__.endswith("control_mpp")
    assert _lines(deck) == [name]


@pytest.mark.parametrize("name", TEXT)
def test_text_cards(name) -> None:
    text, field = TEXT[name]
    deck = _read(name, text)
    kw = _kw(deck, name)
    assert _lines(deck) == [name, text]
    assert kw.values[field] == text
    kw.values[field] = "other.dat"
    assert kw.write() == [name, "other.dat"]


def test_pfile_lines_stay_verbatim() -> None:
    body = ["decomposition { method rcb }", "  $ a comment", "", "nobeamout"]
    deck = _read("*CONTROL_MPP_PFILE", *body)
    assert _lines(deck) == ["*CONTROL_MPP_PFILE", *body]


@pytest.mark.parametrize("name,options", [
    ("*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS", ["_LOCAL"]),
    ("*CONTROL_MPP_DECOMPOSITION_CONTACT_DISTRIBUTE", ["_LOCAL"]),
    ("*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE", ["_LOCAL"]),
    ("*CONTROL_MPP_DECOMPOSITION_PARTSET_DISTRIBUTE", ["_LOCAL"]),
    ("*CONTROL_MPP_DECOMPOSITION_FILE", ["_READ", "_WRITE"]),
    ("*CONTROL_MPP_DECOMPOSITION_REDECOMPOSITION", ["_ONCE"]),
])
def test_options_are_accepted(name, options) -> None:
    for option in options:
        full = name + option
        card = _row(7, 0, 4) if "ARRANGE" in name else (
            "decomp.bin" if "FILE" in name else _row(1, 2))
        deck = _read(full, card)
        kw = _kw(deck, full)
        assert type(kw).keyword == name
        assert _lines(deck) == [full, card]
    assert type(kw).option_suffixes() == options


def _remap(deck, kind, add):
    ids.remap_ids(deck.keywords, ids.offset(add), kinds=[kind])


def test_part_ids_of_the_lists_are_renumbered() -> None:
    deck = _read("*CONTROL_MPP_DECOMPOSITION_ADJUST_PART_COST", _row(7, 2.0, 0.5),
                 _row(8, 1.5),
                 "*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE_LOCAL",
                 _row(1, 2, -3, -4), _row(5))
    _remap(deck, ids.PART, 100)
    out = _lines(deck)
    assert out[1] == _row(107, 2.0, 0.5)
    assert out[2] == _row(108, 1.5)
    assert out[4] == _row(101, 102, -3, -4)      # the negative ones are part sets
    assert out[5] == _row(105)


def test_part_set_ids_are_renumbered_with_their_sign() -> None:
    deck = _read("*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE", _row(1, -3, -4),
                 "*CONTROL_MPP_DECOMPOSITION_PARTSET_DISTRIBUTE", _row(11, 12),
                 _row(13))
    _remap(deck, ids.PART_SET, 50)
    out = _lines(deck)
    assert out[1] == _row(1, -53, -54)
    assert out[3] == _row(61, 62)
    assert out[4] == _row(63)


def test_arrange_parts_type_chooses_part_or_part_set() -> None:
    deck = _read("*CONTROL_MPP_DECOMPOSITION_ARRANGE_PARTS",
                 _row(7, 0, 4), _row(3, 11), _row(9, 20), _row(2, 1))
    _remap(deck, ids.PART, 100)
    assert _lines(deck)[1:] == [_row(107, 0, 4), _row(3, 11), _row(109, 20), _row(2, 1)]
    _remap(deck, ids.PART_SET, 10)
    assert _lines(deck)[1:] == [_row(107, 0, 4), _row(13, 11), _row(109, 20), _row(12, 1)]


def test_contact_ids_of_the_lists_are_renumbered() -> None:
    deck = _read("*CONTROL_MPP_DECOMPOSITION_CONTACT_DISTRIBUTE", _row(3, 4),
                 "*CONTROL_MPP_DECOMPOSITION_CONTACT_ISOLATE", _row(5),
                 "*CONTROL_MPP_DECOMPOSITION_SCALE_CONTACT_COST",
                 _row(2.5, 1, 2), _row(8, 9))
    _remap(deck, ids.CONTACT, 1000)
    out = _lines(deck)
    assert out[1] == _row(1003, 1004)
    assert out[3] == _row(1005)
    assert out[5] == _row(2.5, 1001, 1002)       # SF stays
    assert out[6] == _row(1008, 1009)


def test_find_references() -> None:
    deck = _read("*CONTROL_MPP_DECOMPOSITION_PARTS_DISTRIBUTE", _row(1, -3))

    def found(kind, number):
        return ids.find_references(deck.keywords, kind, [number]).references

    assert found(ids.PART, 1)
    assert not found(ids.PART, 3)
    assert found(ids.PART_SET, 3)


def _unnamed(deck, name):
    from HBMToolbox.DynaParser.keywords.control_protocol import unnamed_cards
    return unnamed_cards(_kw(deck, name))


@pytest.mark.parametrize("name", CASES)
def test_no_card_is_left_unnamed(name) -> None:
    cards, _ = CASES[name]
    assert _unnamed(_read(name, *cards), name) == []


def test_every_form_of_the_text_and_option_cards_is_named() -> None:
    for name, (text, _field) in TEXT.items():
        assert _unnamed(_read(name, text), name) == []
    for name in ("*CONTROL_MPP_DECOMPOSITION_FILE_READ",
                 "*CONTROL_MPP_DECOMPOSITION_FILE_WRITE"):
        assert _unnamed(_read(name, "decomp.bin"), name) == []
    name = "*CONTROL_MPP_DECOMPOSITION_REDECOMPOSITION_ONCE"
    assert _unnamed(_read(name, _row(1.0, 2)), name) == []


def test_transformation_two_card_types_are_named() -> None:
    name = "*CONTROL_MPP_DECOMPOSITION_TRANSFORMATION"
    deck = _read(name, "RX".ljust(10) + _row(45.0),
                 "MAT".ljust(10) + _row(1, 2, 3, 4, 5, 6), _row(7, 8, 9))
    kw = _kw(deck, name)
    assert _unnamed(deck, name) == []
    assert kw.rows[1]["v9"] == 9 and "v7" not in kw.rows[0]
