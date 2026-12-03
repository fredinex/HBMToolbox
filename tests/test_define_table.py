"""*DEFINE_TABLE coupling to *DEFINE_CURVE (planning §6b)."""

from __future__ import annotations

from HBMToolbox import DynaParser

_SRC = (
    "*KEYWORD\n"
    "*DEFINE_TABLE\n"
    "         9       1.0       0.0\n"
    "                 0.0\n"
    "                 1.0\n"
    "*DEFINE_CURVE\n"        # owned by the table (value 0.0)
    "       100\n"
    "                 0.0                 1.0\n"
    "*DEFINE_CURVE\n"        # owned by the table (value 1.0)
    "       200\n"
    "                 0.0                 2.0\n"
    "*DEFINE_CURVE\n"        # free curve, not owned
    "       999\n"
    "                 0.0                 9.0\n"
    "*END\n"
)


def test_entries_pair_value_with_curve_id() -> None:
    deck = DynaParser.read_string(_SRC)
    table = deck.filter("*DEFINE_TABLE")[0]
    assert table.entries == [(0.0, 100), (1.0, 200)]
    assert [c.lcid for c in table.curves] == [100, 200]


def test_owned_curves_leave_the_global_curve_list() -> None:
    deck = DynaParser.read_string(_SRC)
    # Only the free curve remains in the deck's curve list.
    assert [c.lcid for c in deck.filter("*DEFINE_CURVE")] == [999]


def test_owned_curves_emitted_after_table() -> None:
    out = DynaParser.read_string(_SRC).write_string()
    lines = out.splitlines()
    table_at = lines.index("*DEFINE_TABLE")
    curve_positions = [i for i, ln in enumerate(lines) if ln == "*DEFINE_CURVE"]
    # The table is written first; its two owned curves (100, 200) immediately
    # after it, then the free curve (999) in the general *DEFINE_CURVE slot --
    # so every *DEFINE_CURVE is after the table, owned ones first.
    assert all(p > table_at for p in curve_positions)
    assert [lines[p + 1].strip() for p in curve_positions] == ["100", "200", "999"]


def test_add_entry() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*DEFINE_TABLE\n         9\n*END\n")
    table = deck.filter("*DEFINE_TABLE")[0]
    curve = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE\n         5\n                 0.0                 1.0\n*END\n"
    ).filter("*DEFINE_CURVE")[0]
    table.add_entry(2.5, curve)
    assert table.entries == [(2.5, 5)]


# --------------------------------------------------------------------------- #
# The rest of the family: ids instead of position
# --------------------------------------------------------------------------- #

_2D = (
    "*KEYWORD\n"
    "*DEFINE_TABLE_2D_TITLE\n"
    "rate table\n"
    "       900       1.0       0.0\n"
    "                 0.0                 100\n"
    "               100.0                 200\n"
    "*DEFINE_CURVE\n"
    "       100\n"
    "                 0.0               300.0\n"
    "*DEFINE_CURVE\n"
    "       200\n"
    "                 0.0               350.0\n"
    "*END\n"
)


def test_a_2d_table_names_its_curves_and_owns_none() -> None:
    deck = DynaParser.read_string(_2D)
    table = deck.filter("*DEFINE_TABLE_2D")[0]
    assert table.tbid == 900
    assert table.title == "rate table"
    assert table.entries == [(0.0, 100), (100.0, 200)]
    # The curves after it are *not* consumed the way a plain *DEFINE_TABLE's are:
    # they are named by id, may be shared, and stay where the deck put them.
    assert [c.lcid for c in deck.filter("*DEFINE_CURVE")] == [100, 200]
    assert not hasattr(table, "curves")


def test_a_2d_table_round_trips() -> None:
    out = DynaParser.read_string(_2D).write_string()
    assert "*DEFINE_TABLE_2D_TITLE" in out
    assert "                 0.0                 100" in out
    assert DynaParser.read_string(out).write_string() == out


def test_add_entry_appends_a_row_from_a_curve_or_an_id() -> None:
    deck = DynaParser.read_string(_2D)
    table = deck.filter("*DEFINE_TABLE_2D")[0]
    table.add_entry(200.0, deck.filter("*DEFINE_CURVE")[0])
    table.add_entry(300.0, 999)
    assert table.entries[-2:] == [(200.0, 100), (300.0, 999)]


def test_the_xd_forms_share_one_class_and_keep_their_dimension() -> None:
    # *DEFINE_TABLE_{X}D is one card -- "the same way as *DEFINE_TABLE_3D, but
    # with a higher dimensionality" -- so the name carries the only difference.
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DEFINE_TABLE_4D\n"
        "     10000\n"
        "                80.0                1000\n"
        "               200.0                2000\n"
        "*END\n")
    table = deck.filter("*DEFINE_TABLE_4D")[0]
    assert type(table).__name__ == "DefineTable3DKeyword"
    assert table.dimension == 4
    assert table.curve_refs == [1000, 2000]
    assert deck.write_string().splitlines()[1] == "*DEFINE_TABLE_4D"


def test_table_ids_are_indexed_and_their_rows_checked() -> None:
    # Tables share the curve id space, so a *MAT naming one must not read as
    # dangling -- and a row naming a table that is not there must.
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DEFINE_TABLE_3D\n"
        "      1000\n"
        "                20.0                 900\n"
        "               400.0                 901\n"
        "*DEFINE_TABLE_2D\n"
        "       900       1.0       0.0\n"
        "                 0.0                 100\n"
        "*DEFINE_CURVE\n"
        "       100\n"
        "                 0.0               300.0\n"
        "*END\n")
    graph = deck.graph
    assert sorted(graph.curves) == [100, 900, 1000]
    assert [(d.category, d.referrer, d.missing_id)
            for d in graph.dangling_references()] == [("define_table_3d", 1000, 901)]
    # ... and the table a row names is reachable, which is what a reduce follows.
    table_3d = deck.filter("*DEFINE_TABLE_3D")[0]
    assert [k.tbid for k in graph.referenced_curves(table_3d)] == [900]


def test_an_offset_moves_a_table_id_with_the_rows_that_name_it() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DEFINE_TABLE_2D\n"
        "       900       1.0       0.0\n"
        "                 0.0                 100\n"
        "*DEFINE_CURVE\n"
        "       100\n"
        "                 0.0               300.0\n"
        "*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert report.complete
    table = deck.filter("*DEFINE_TABLE_2D")[0]
    assert table.tbid == 1900
    assert table.curve_refs == [1100]                      # followed the curve
    assert deck.filter("*DEFINE_CURVE")[0].lcid == 1100


def _c10(*values) -> str:
    """One card of ten-column fields; an empty string leaves a column blank."""
    return "".join(f"{value:>10}" for value in values) + "\n"


def test_a_compact_table_reads_its_optional_cards_and_keeps_blanks() -> None:
    # MATHIS and ISCALE each add a card; the third variable is left undefined on
    # purpose (the manual's "empty columns"), and writing a zero there would
    # file every row under a history-variable value of zero.
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_TABLE_COMPACT\n"
        + _c10(10000, 4, 201, 1, 0, 1)              # tbid nvar lcint mathis . iscale
        + _c10("", 0, 1, 6, 7)                      # his1..his4
        + _c10(1.0, 1.0, 1.0, 1.0, 1.0)             # sfo, sfa1..sfa4
        + _c10(360.0, 0.0, 0.0, "", 80.0)           # o, a1, a2, (blank), a4
        + _c10(570.0, 0.3, 0.0, "", 80.0)
        + "*END\n")
    table = deck.filter("*DEFINE_TABLE_COMPACT")[0]
    assert (table.tbid, table.nvar, table.lcint) == (10000, 4, 201)
    assert (table.mathis, table.iscale, table.is_wide) == (1, 1, False)
    assert table.his3 == 6 and table.sfo == 1.0
    assert table.points.column("o").tolist() == [360.0, 570.0]
    assert table.points.column("a3").tolist() == [None, None]     # kept blank
    assert table.points.column("a4").tolist() == [80.0, 80.0]
    out = deck.write_string()
    assert _c10(360.0, 0.0, 0.0, "", 80.0).rstrip() in out        # still blank
    assert DynaParser.read_string(out).write_string() == out


def test_a_compact_table_of_nine_variables_is_read_two_cards_per_row() -> None:
    # Above seven variables every card is continued on a second one, points
    # included -- so a row is two lines and the table is not twice as long.
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_TABLE_COMPACT\n"
        + _c10(10000, 9, 0, 0, 0, 1)
        + _c10(2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)            # sfo, sfa1..sfa7
        + _c10("", 1.0, 1.0)                                       # sfa8, sfa9
        + _c10(360.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)           # o, a1..a7
        + _c10("", 0.8, 0.9)                                       # a8, a9
        + "*END\n")
    table = deck.filter("*DEFINE_TABLE_COMPACT")[0]
    assert table.is_wide
    assert table.sfo == 2.0 and table.sfa9 == 1.0
    assert len(table.points) == 1
    assert table.points.column("a9").tolist() == [0.9]
    out = deck.write_string()
    assert DynaParser.read_string(out).write_string() == out


def test_a_matrix_table_carries_the_file_rather_than_reading_it() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_TABLE_MATRIX\n      1000,file.txt\n        -4,5\n*END\n")
    table = deck.filter("*DEFINE_TABLE_MATRIX")[0]
    assert (table.tbid, table.filename) == (1000, "file.txt")
    assert (table.nrow, table.ncol) == (-4, 5)
    assert table.transposed                      # a negative NROW swaps the axes
    assert "file.txt" in deck.write_string()


def test_a_2d_tables_curves_are_converted_through_the_table() -> None:
    # The use travels down: the material states what the *table* holds, and the
    # curves it names are reached by nothing else in the deck.
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        "         1  7.85e-09  210000.0       0.3     300.0\n"
        "       0.0       0.0       900\n"
        "*DEFINE_TABLE_2D\n"
        "       900       1.0       0.0\n"
        "                 0.0                 100\n"
        "*DEFINE_CURVE\n"
        "       100\n"
        "                 0.0               300.0\n"
        "*END\n")
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    assert report.skipped == []
    # The table's own column is a strain rate (1/time) and the curve's ordinate a
    # stress; both are folded into the scale factors, never into the points.
    assert deck.filter("*DEFINE_TABLE_2D")[0].header["sfa"] == 0.001
    assert deck.filter("*DEFINE_CURVE")[0].header["sfo"] == 0.001


def _c10(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _mat024(lcss: int, vp: int = 0) -> str:
    return ("*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + _c10(1, "7.85e-09", 210000.0, 0.3, 300.0)
            + _c10(0.0, 0.0, lcss, 0, vp))


def _convert(*blocks: str):
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string("*KEYWORD\n" + "".join(blocks) + "*END\n")
    return deck, convert_deck(deck, "t-mm-s", "kg-mm-ms")


_CURVE_100 = "*DEFINE_CURVE\n       100\n                 0.0               300.0\n"


def test_a_table_nothing_references_is_reported_not_guessed() -> None:
    deck, report = _convert(
        "*DEFINE_TABLE_3D\n      1000\n                20.0                 900\n",
        "*DEFINE_TABLE_COMPACT\n     10000         2\n     360.0       0.0\n",
        "*DEFINE_TABLE_MATRIX\n      2000file.txt\n         4         5\n")
    assert [s.what for s in report.skipped] == [
        "*DEFINE_TABLE_3D 1000", "*DEFINE_TABLE_COMPACT 10000",
        "*DEFINE_TABLE_MATRIX 2000"]
    assert all("referenced by nothing" in s.why for s in report.skipped)
    assert deck.filter("*DEFINE_TABLE_COMPACT")[0].points.column("o").tolist() == [360.0]


def test_a_3d_table_converts_level_by_level() -> None:
    """FU_CHANG PATH_DEPENDENT: 1 - J (TABLE_3D), strain rate (TABLE), strain (CURVE)."""
    deck, report = _convert(
        "*MAT_FU_CHANG_FOAM_PATH_DEPENDENT\n" + _c10(1, "1.0e-10", 10.0, 0, 0, 0, 0, 1000)
        + _c10(0, 0, 0, 0, 0) + _c10(0) + _c10(0),
        "*DEFINE_TABLE_3D\n      1000\n"
        "                 0.0                 900\n"
        "                 0.5                 900\n",
        "*DEFINE_TABLE_2D\n       900\n                 1.0                 100\n",
        _CURVE_100)
    assert report.skipped == [] and report.conflicts == []
    assert deck.filter("*DEFINE_TABLE_3D")[0].header["sfa"] is None      # 1 - J: a ratio
    assert deck.filter("*DEFINE_TABLE_2D")[0].header["sfa"] == 0.001     # 1/s -> 1/ms
    curve = deck.filter("*DEFINE_CURVE")[0]
    assert curve.header["sfo"] == 0.001 and curve.header["sfa"] is None  # MPa -> GPa


def test_a_4d_table_takes_the_levels_of_its_own_depth() -> None:
    """GISSMO LCSDG as a 4D table: strain rate, temperature, Lode, triaxiality."""
    deck, report = _convert(
        "*MAT_ADD_DAMAGE_GISSMO\n" + _c10(1, "", 0) + _c10(-4000),
        "*DEFINE_TABLE_4D\n      4000\n                10.0                3000\n",
        "*DEFINE_TABLE_3D\n      3000\n               293.0                 900\n",
        "*DEFINE_TABLE_2D\n       900\n                 0.0                 100\n",
        _CURVE_100)
    assert report.skipped == [] and report.conflicts == []
    from HBMToolbox.DynaParser.keywords.define_table import DefineTable3DKeyword

    by_id = {kw.tbid: kw for kw in deck.keywords if isinstance(kw, DefineTable3DKeyword)}
    assert by_id[4000].header["sfa"] == 0.001        # strain rate
    assert by_id[3000].header["sfa"] is None         # temperature: K in both
    assert deck.filter("*DEFINE_TABLE_2D")[0].header["sfa"] is None   # Lode


def test_a_nest_whose_levels_are_history_variables_is_left_whole() -> None:
    """MAT_024 VP = 3: the levels above the rate are the user's own variables."""
    deck, report = _convert(
        _mat024(1000, vp=3),
        "*DEFINE_TABLE_3D\n      1000\n                 1.0                 900\n",
        "*DEFINE_TABLE_2D\n       900\n                 0.0                 100\n",
        _CURVE_100)
    assert sorted(s.what for s in report.skipped) == [
        "*DEFINE_CURVE 100", "*DEFINE_TABLE_2D 900", "*DEFINE_TABLE_3D 1000"]
    assert all("does not settle" in s.why for s in report.skipped)
    assert deck.filter("*DEFINE_TABLE_2D")[0].header["sfa"] is None
    assert deck.filter("*DEFINE_CURVE")[0].header["sfo"] is None


def test_a_field_that_states_no_levels_for_a_3d_table_leaves_it_alone() -> None:
    deck, report = _convert(
        "*MAT_ADD_DAMAGE_GISSMO\n" + _c10(1, "", 0) + _c10(0, 0, 0, 0, 0, -900),
        "*DEFINE_TABLE_3D\n      900\n                 1.0                 800\n",
        "*DEFINE_TABLE_2D\n       800\n                 0.0                 100\n",
        _CURVE_100)
    assert {s.why for s in report.skipped} == {
        "a multi-dimensional table -- the referencing field does not state what "
        "each of its levels holds"}
    assert len(report.skipped) == 3


def test_a_3d_row_naming_a_curve_is_a_malformed_nest() -> None:
    _deck, report = _convert(
        "*MAT_FU_CHANG_FOAM_PATH_DEPENDENT\n" + _c10(1, "1.0e-10", 10.0, 0, 0, 0, 0, 1000)
        + _c10(0, 0, 0, 0, 0) + _c10(0) + _c10(0),
        "*DEFINE_TABLE_3D\n      1000\n                 0.0                 100\n",
        _CURVE_100)
    assert sorted(s.what for s in report.skipped) == [
        "*DEFINE_CURVE 100", "*DEFINE_TABLE_3D 1000"]
    assert all("do not match its dimension" in s.why for s in report.skipped)


def test_a_compact_table_converts_through_its_scale_card() -> None:
    deck, report = _convert(
        _mat024(10000),
        "*DEFINE_TABLE_COMPACT\n     10000         2\n"
        "     360.0       0.0       0.0\n"
        "     470.0       0.0     100.0\n")
    assert report.skipped == []
    table = deck.filter("*DEFINE_TABLE_COMPACT")[0]
    assert table.values["iscale"] == 1
    assert table.values["sfo"] == 0.001 and table.values["sfa2"] == 0.001
    assert table.values.get("sfa1") is None                # plastic strain
    assert table.points.column("o").tolist() == [360.0, 470.0]   # the data stays
    text = "\n".join(table.write())
    reread = DynaParser.read_string("*KEYWORD\n" + text + "\n*END\n")
    again = reread.filter("*DEFINE_TABLE_COMPACT")[0]
    assert again.values["sfo"] == 0.001 and len(again.points) == 2


def test_a_matrix_table_converts_the_file_it_never_opens() -> None:
    deck, report = _convert(
        _mat024(2000),
        "*DEFINE_TABLE_MATRIX\n      2000file.txt\n         4         5\n")
    assert report.skipped == []
    matrix = deck.filter("*DEFINE_TABLE_MATRIX")[0]
    # columns: the table's strain rates; rows: plastic strain; values: stress
    assert matrix.values["scol"] == 0.001 and matrix.values["sval"] == 0.001
    assert matrix.values.get("srow") is None


def test_a_transposed_matrix_puts_the_rates_on_its_rows() -> None:
    deck, _report = _convert(
        _mat024(2000),
        "*DEFINE_TABLE_MATRIX\n      2000file.txt\n        -4         5\n")
    matrix = deck.filter("*DEFINE_TABLE_MATRIX")[0]
    assert matrix.values["srow"] == 0.001 and matrix.values.get("scol") is None
