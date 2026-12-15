"""*DAMPING_* keywords."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_damping_part_stiffness_and_set() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DAMPING_PART_STIFFNESS\n         3      0.05\n"
        "*DAMPING_PART_STIFFNESS_SET\n        10       0.1\n*END\n"
    )
    assert deck.unsupported_names == []
    part = deck.filter("*DAMPING_PART_STIFFNESS")[0]
    assert (part["pid"], part["coef"]) == (3, 0.05)
    assert not part.is_set
    pset = deck.filter("*DAMPING_PART_STIFFNESS_SET")[0]
    assert pset.is_set and pset["pid"] == 10


def test_damping_global_fields_round_trip() -> None:
    src = (
        "*KEYWORD\n*DAMPING_GLOBAL\n"
        "         0       0.5       1.0       1.0       1.0       0.0       0.0       0.0\n"
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    dg = deck.filter("*DAMPING_GLOBAL")[0]
    assert dg["lcid"] == 0 and isinstance(dg["lcid"], int)
    assert (dg["valdmp"], dg["stx"], dg["sty"], dg["stz"]) == (0.5, 1.0, 1.0, 1.0)
    assert (dg["srx"], dg["sry"], dg["srz"]) == (0.0, 0.0, 0.0)
    assert deck.write_string() == src


def test_damping_global_load_curve_form() -> None:
    # LCID > 0 selects the curve form; VALDMP is bypassed. Trailing zeros trim.
    src = "*KEYWORD\n*DAMPING_GLOBAL\n         7       0.0       2.0\n*END\n"
    deck = DynaParser.read_string(src)
    dg = deck.filter("*DAMPING_GLOBAL")[0]
    assert dg["lcid"] == 7 and dg["stx"] == 2.0
    assert deck.write_string() == src


def test_damping_part_mass_struct_flag() -> None:
    src = ("*KEYWORD\n*DAMPING_PART_MASS\n"
           "         5       100       1.0         1         1\n"
           "       1.0       1.0       0.0\n*END\n")
    deck = DynaParser.read_string(src)
    kw = deck.filter("*DAMPING_PART_MASS")[0]
    assert (kw["flag"], kw["struct"], kw["stx"]) == (1, 1, 1.0)
    assert deck.write_string() == src
