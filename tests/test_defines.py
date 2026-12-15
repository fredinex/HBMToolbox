"""*DEFINE_CURVE / _CURVE_FUNCTION / _FUNCTION / _COORDINATE_SYSTEM parsing."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser


def test_define_curve_points() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE\n         1\n"
        "                 0.0                 0.0\n"
        "                 1.0               100.0\n*END\n"
    )
    curve = deck.filter("*DEFINE_CURVE")[0]
    assert curve.lcid == 1
    assert curve.abscissa.tolist() == [0.0, 1.0]
    assert curve.ordinate.tolist() == [0.0, 100.0]


def test_define_curve_empty_writes() -> None:
    """A freshly created *DEFINE_CURVE with no points writes without crashing.

    Regression: writing a zero-row point table hit ``np.char.rjust`` on an empty
    column ("zero-size array to reduction operation maximum which has no identity").
    """
    deck = DynaParser.read_string("*KEYWORD\n*DEFINE_CURVE\n*END\n")
    curve = deck.filter("*DEFINE_CURVE")[0]
    assert curve.abscissa.tolist() == []
    assert curve.points.write() == []
    assert curve.write() == ["*DEFINE_CURVE", ""]


def test_define_curve_point_editing() -> None:
    """add_point / insert_point / remove_point / set_points edit the point table."""
    deck = DynaParser.read_string("*KEYWORD\n*DEFINE_CURVE\n         1\n*END\n")
    curve = deck.filter("*DEFINE_CURVE")[0]
    curve.add_point(0.0, 0.0)
    curve.add_point(2.0, 200.0)
    curve.insert_point(1, 1.0, 100.0)
    assert curve.points_list == [(0.0, 0.0), (1.0, 100.0), (2.0, 200.0)]
    curve.remove_point(0)
    assert curve.points_list == [(1.0, 100.0), (2.0, 200.0)]
    curve.set_points([(0.0, 1.0), (5.0, 6.0)])
    assert curve.abscissa.tolist() == [0.0, 5.0]
    assert curve.ordinate.tolist() == [1.0, 6.0]


def test_define_curve_scaling() -> None:
    """scale_x/scale_y/offset_* get and set the header factors; scaled_* apply them."""
    deck = DynaParser.read_string("*KEYWORD\n*DEFINE_CURVE\n         1\n*END\n")
    curve = deck.filter("*DEFINE_CURVE")[0]
    curve.set_points([(1.0, 10.0), (2.0, 20.0)])
    curve.scale_x(2.0)
    curve.offset_x(1.0)
    curve.scale_y(3.0)
    curve.offset_y(-5.0)
    assert curve.scale_x() == 2.0 and curve.offset_x() == 1.0
    assert curve.scale_y() == 3.0 and curve.offset_y() == -5.0
    assert curve.scaled_abscissa().tolist() == [3.0, 5.0]     # 2*x + 1
    assert curve.scaled_ordinate().tolist() == [25.0, 55.0]   # 3*y - 5
    assert curve.header["sfa"] == 2.0                          # written through header
    curve.scale_x(0.0)
    curve.scale_y(0.0)
    assert curve.scaled_abscissa().tolist() == [2.0, 3.0]     # SFA 0.0 means 1.0
    assert curve.scaled_ordinate().tolist() == [5.0, 15.0]    # SFO 0.0 means 1.0


def test_add_define_curve_helper() -> None:
    """Deck.add_define_curve creates a *DEFINE_CURVE and returns the editable curve."""
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    curve = deck.add_define_curve(3, title="stress-strain",
                                points=[(0.0, 0.0), (0.001, 5.0), (0.15, 5.0)],
                                header={"sfo": 2.0})
    assert curve.name == "*DEFINE_CURVE_TITLE"
    assert curve.title == "stress-strain"
    assert curve.lcid == 3
    assert curve.scale_y() == 2.0
    assert curve.points_list == [(0.0, 0.0), (0.001, 5.0), (0.15, 5.0)]
    # The returned object is live in the deck and still editable.
    assert deck.filter("*DEFINE_CURVE")[0] is curve
    curve.add_point(0.2, 5.0)
    assert curve.points_list[-1] == (0.2, 5.0)
    # The lcid argument wins over an lcid in the header mapping.
    other = deck.add_define_curve(7, header={"lcid": 999})
    assert other.lcid == 7 and other.name == "*DEFINE_CURVE"
    assert other.points_list == []
    out = deck.write_string()
    assert DynaParser.read_string(out).write_string() == out          # round-trips


def test_define_curve_function_is_verbatim() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE_FUNCTION\n        10\nsin(2.0*TIME)+a*b\n*END\n"
    )
    fn = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    # The function is stored as text and not evaluated or parameter-resolved.
    assert fn.function == "sin(2.0*TIME)+a*b"
    assert "sin(2.0*TIME)+a*b" in deck.write_string()


def test_define_curve_function_curve_refs() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE_FUNCTION\n        10\n"
        "pidctl(LC&HC601301, TC42) + LC7 - FUNC3*sin(TIME)\n*END\n"
    )
    fn = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    refs = fn.curve_refs
    # &HC601301 -> ParameterRef; the rest -> ints, in textual order. FUNC must not
    # match the keyword word "FUNCTION" itself (no digit/& follows it there).
    assert [str(r) for r in refs] == ["&HC601301", "42", "7", "3"]


def test_define_curve_function_parameter_refs() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE_FUNCTION\n        10\n"
        "&gain*pidctl(LC&HC601301, ...) + &offset\n*END\n"
    )
    fn = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    # Free-standing operands and the &name inside LC&name, in textual order.
    assert [r.name for r in fn.parameter_refs] == ["gain", "HC601301", "offset"]


def test_define_curve_function_sensor_refs() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_CURVE_FUNCTION\n        10\n"
        "SENSORD(7,0.0) + 2.0*SENSORD(&sid, 1.0)\n*END\n"
    )
    fn = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    # The first argument of each SENSORD(...) -- a number or a &name parameter.
    assert [str(r) for r in fn.sensor_refs] == ["7", "&sid"]


def test_define_curve_function_referenced_in_graph() -> None:
    # A function curve referencing load curve 7 via LC7 resolves to that curve.
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DEFINE_CURVE\n         7\n"
        "                 0.0                 0.0\n"
        "                 1.0               100.0\n"
        "*DEFINE_CURVE_FUNCTION\n        10\nLC7*2.0\n*END\n"
    )
    fn = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    referenced = deck.graph.referenced_curves(fn)
    assert [c.lcid for c in referenced] == [7]


def test_define_coordinate_system_fields() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_COORDINATE_SYSTEM\n"
        "         1       0.0       0.0       0.0       1.0       0.0       0.0\n"
        "       0.0       1.0       0.0\n*END\n"
    )
    cs = deck.filter("*DEFINE_COORDINATE_SYSTEM")[0]
    assert cs["cid"] == 1
    assert cs["xl"] == 1.0
    assert cs["yp"] == 1.0


def test_define_curve_smooth() -> None:
    text = ("*KEYWORD\n*DEFINE_CURVE_SMOOTH\n"
            "         9         0     100.0       0.0       0.0      0.01\n*END\n")
    deck = DynaParser.read_string(text)
    kw = deck.filter("*DEFINE_CURVE_SMOOTH")[0]
    assert kw.lcid == 9 and kw.dist == 100.0 and kw.trise == 0.01
    assert deck.write_string() == text


def test_each_define_curve_smooth_is_written_under_its_own_keyword() -> None:
    """LS-DYNA reads one curve per *DEFINE_CURVE_SMOOTH: two curves gathered
    under one keyword line would lose the second."""
    one = "         1         0     100.0       0.0       0.0      0.01      50.0\n"
    two = "         2         0     200.0       0.0       0.0      0.02      40.0\n"
    text = ("*KEYWORD\n*DEFINE_CURVE_SMOOTH\n" + one
            + "*DEFINE_CURVE_SMOOTH\n" + two + "*END\n")
    deck = DynaParser.read_string(text)
    assert [kw.lcid for kw in deck.filter("*DEFINE_CURVE_SMOOTH")] == [1, 2]
    assert deck.write_string() == text

    # a block that does hold both is still read as two, and written as two
    gathered = DynaParser.read_string("*KEYWORD\n*DEFINE_CURVE_SMOOTH\n" + one + two
                                      + "*END\n")
    assert [kw.lcid for kw in gathered.filter("*DEFINE_CURVE_SMOOTH")] == [1, 2]
    assert gathered.write_string() == text


_SMOOTH = """*KEYWORD
*DEFINE_CURVE_FUNCTION
       900         0       1.0       1.0       0.0       0.0
LC9 * 2.0
*DEFINE_CURVE_SMOOTH_TITLE
tool velocity
         9         0     100.0       0.0       0.0      0.01      50.0
*END
"""


def test_define_curve_smooth_takes_the_title_option() -> None:
    """Every *DEFINE takes _TITLE unless the manual says otherwise; this one
    was kept verbatim with it."""
    deck = DynaParser.read_string(_SMOOTH)
    assert not deck.unsupported
    kw = deck.filter("*DEFINE_CURVE_SMOOTH")[0]
    assert kw.name == "*DEFINE_CURVE_SMOOTH_TITLE" and kw.title == "tool velocity"
    assert kw.lcid == 9 and kw.vmax == 50.0
    assert deck.write_string() == _SMOOTH


def test_define_curve_smooth_is_a_curve_a_reference_can_name() -> None:
    """Its LCID is in the one curve id space: an LC9 elsewhere is not dangling."""
    deck = DynaParser.read_string(_SMOOTH)
    smooth = deck.filter("*DEFINE_CURVE_SMOOTH")[0]
    assert deck.graph.curves[9] is smooth
    assert deck.get_curves()[9] is smooth
    assert deck.graph.dangling_references() == []


def _smooth(dist=100.0, tstart=0.0, tend=0.0, trise=0.01, vmax=0.0):
    from HBMToolbox.DynaParser.keywords.define import DefineCurveSmoothKeyword

    line = "".join(f"{v:>10}" for v in (9, 0, dist, tstart, tend, trise, vmax))
    return DefineCurveSmoothKeyword.from_block(
        "*DEFINE_CURVE_SMOOTH", "*DEFINE_CURVE_SMOOTH", [line])


def test_define_curve_smooth_works_out_whichever_of_tend_and_vmax_is_blank() -> None:
    """DIST = VMAX * (TEND - TSTART - TRISE): the two ramps together cover
    VMAX * TRISE. Either way round gives the other back."""
    end, peak = _smooth(tstart=1.0, vmax=50.0).tend_and_vmax()
    assert (end, peak) == (1.0 + 0.01 + 2.0, 50.0)
    end2, peak2 = _smooth(tstart=1.0, tend=end).tend_and_vmax()
    assert end2 == end and abs(peak2 - 50.0) < 1e-9


def test_define_curve_smooth_says_none_where_it_cannot_tell() -> None:
    assert _smooth().tend_and_vmax() is None                       # neither
    assert _smooth(tend=3.0, vmax=50.0).tend_and_vmax() is None    # both
    assert _smooth(tend=0.005).tend_and_vmax() is None             # no time to ramp


def test_define_curve_smooth_title_form_converts_its_units() -> None:
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string(_SMOOTH)
    convert_deck(deck, "kg-mm-ms", "t-mm-s")
    kw = deck.filter("*DEFINE_CURVE_SMOOTH")[0]
    assert kw.trise == 1e-5 and kw.vmax == 50000.0 and kw.dist == 100.0


# -- *DEFINE_FUNCTION and the references out of function text -----------------

_FUNCTIONS = """*KEYWORD
*DEFINE_CURVE
       601         0       1.0       1.0       0.0       0.0
                 0.0                 0.0
                 1.0                 1.0
*DEFINE_CURVE_FUNCTION
       900         0       1.0       1.0       0.0       0.0
LC601 + FUNC101
*DEFINE_FUNCTION
       101my force
f(t)=100.0*t
*END
"""


def test_define_function_round_trips() -> None:
    deck = DynaParser.read_string(_FUNCTIONS)
    fn = deck.filter("*DEFINE_FUNCTION")[0]
    assert fn.fid == 101
    assert fn.header["heading"] == "my force"
    assert fn.function == "f(t)=100.0*t"
    assert deck.write_string() == _FUNCTIONS


def test_define_function_tabulated_stays_unsupported() -> None:
    # A different card: the class declares no options, so the registry must not
    # resolve the longer name onto it.
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_FUNCTION_TABULATED\n       201\n       0.0       0.0\n*END\n")
    assert deck.filter("*DEFINE_FUNCTION") == []


def test_a_function_id_is_indexed_with_the_curves() -> None:
    # LS-DYNA gives functions, tables and load curves one id space, which is what
    # lets an LCxxx and a FUNCxxx out of the same function text be resolved alike.
    graph = DynaParser.read_string(_FUNCTIONS).graph
    assert sorted(graph.curves) == [101, 601, 900]
    assert type(graph.curves[101]).__name__ == "DefineFunctionKeyword"


def test_function_text_references_are_followed_to_their_keywords() -> None:
    deck = DynaParser.read_string(_FUNCTIONS)
    cf = deck.filter("*DEFINE_CURVE_FUNCTION")[0]
    assert cf.curve_refs == [601, 101]
    assert [type(k).__name__ for k in deck.graph.referenced_curves(cf)] == [
        "DefineCurveKeyword", "DefineFunctionKeyword"]


def test_a_function_naming_an_undefined_id_is_dangling() -> None:
    # The references are in the expression, not in a card field, so nothing else
    # in dangling_references() would ever see them.
    deck = DynaParser.read_string(_FUNCTIONS.replace(
        "LC601 + FUNC101", "LC601 + FUNC101 + LC999 + TC42"))
    issues = deck.graph.dangling_references()
    assert {(d.category, d.referrer, d.missing_id) for d in issues} == {
        ("define_curve_function", 900, 999), ("define_curve_function", 900, 42)}


def test_a_defined_function_reference_is_not_reported_dangling() -> None:
    # The whole reason *DEFINE_FUNCTION* is indexed: FUNC101 resolves, so checking
    # it does not cost a false positive on every deck that uses one.
    assert DynaParser.read_string(_FUNCTIONS).graph.dangling_references() == []


def test_a_function_of_its_own_text_is_checked_too() -> None:
    deck = DynaParser.read_string(_FUNCTIONS.replace(
        "f(t)=100.0*t", "f(t)=100.0*t*LC777"))
    issues = deck.graph.dangling_references()
    assert [(d.category, d.referrer, d.missing_id) for d in issues] == [
        ("define_function", 101, 777)]


# --------------------------------------------------------------------------- #
# Vectors, staged construction and the friction options
# --------------------------------------------------------------------------- #

_VECTORS = (
    "*KEYWORD\n"
    "*DEFINE_VECTOR\n"
    "         7       0.0       0.0       0.0       0.0       0.0     100.0\n"
    "         8       1.0       0.0       0.0       2.0       0.0       0.0         3\n"
    "*DEFINE_VECTOR_NODES\n"
    "        11       101       205\n"
    "*END\n"
)


def _vectors(deck) -> list:
    """The ``*DEFINE_VECTOR`` keywords only -- ``filter`` matches by prefix, and
    ``*DEFINE_VECTOR_NODES`` is a different card."""
    return [kw for kw in deck.keywords if kw.name == "*DEFINE_VECTOR"]


def test_several_vectors_share_one_block() -> None:
    deck = DynaParser.read_string(_VECTORS)
    vectors = _vectors(deck)
    assert [v.vid for v in vectors] == [7, 8]
    assert vectors[0].zh == 100.0
    assert vectors[1].cid == 3               # read in a local system, not global
    nodes = deck.filter("*DEFINE_VECTOR_NODES")[0]
    assert (nodes.vid, nodes.nodet, nodes.nodeh) == (11, 101, 205)
    # read from one block, written one per keyword line (R16 gives the card once)
    written = DynaParser.read_string(_VECTORS).write_string()
    assert _headers(written, "*DEFINE_VECTOR") == 2
    assert [(v.vid, v.cid) for v in _vectors(DynaParser.read_string(written))] \
        == [(7, None), (8, 3)]                # a blank CID stays blank


def test_a_vector_defines_an_id_and_follows_its_coordinate_system() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(_VECTORS)
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert report.complete
    assert [v.vid for v in _vectors(deck)] == [107, 108]
    assert _vectors(deck)[1].cid == 103
    nodes = deck.filter("*DEFINE_VECTOR_NODES")[0]
    assert (nodes.vid, nodes.nodet, nodes.nodeh) == (111, 201, 305)


def test_staged_construction_rows_and_the_set_option() -> None:
    src = (
        "*KEYWORD\n"
        "*DEFINE_STAGED_CONSTRUCTION_PART\n"
        "        17         0         3\n"          # there at the start, removed at 3
        "        18         3         0\n"          # added at 3, there at the end
        "*DEFINE_STAGED_CONSTRUCTION_PART_SET\n"
        "        99         1         0\n"
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    parts, part_sets = deck.filter("*DEFINE_STAGED_CONSTRUCTION_PART")
    assert parts.rows.column("pid").tolist() == [17, 18]
    assert parts.rows.column("stga").tolist() == [0, 3]
    assert (parts.is_set, part_sets.is_set) == (False, True)
    assert DynaParser.read_string(src).write_string() == src


def test_a_staged_construction_row_is_a_part_or_a_part_set_by_its_option() -> None:
    # One field, two kinds: offsetting parts must not move a part-set id, which
    # is what the _SET option in the name -- and nothing on the card -- decides.
    from HBMToolbox.DynaParser.model import ids

    src = (
        "*KEYWORD\n"
        "*DEFINE_STAGED_CONSTRUCTION_PART\n"
        "        17         0         3\n"
        "*DEFINE_STAGED_CONSTRUCTION_PART_SET\n"
        "        99         1         0\n"
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART])
    parts, part_sets = deck.filter("*DEFINE_STAGED_CONSTRUCTION_PART")
    assert parts.rows.column("pid").tolist() == [117]
    assert part_sets.rows.column("pid").tolist() == [99]          # untouched


def test_the_friction_options_are_keywords_of_their_own() -> None:
    # _ORIENTATION and _SCALING are separate keywords rather than options on
    # *DEFINE_FRICTION: each has its own card and neither carries its pair list.
    src = (
        "*KEYWORD\n"
        "*DEFINE_FRICTION_ORIENTATION\n"
        "         1        15        16       1.0       0.0       0.0\n"
        "*DEFINE_FRICTION_SCALING\n"
        "         3         0        12       1.0       0.6\n"
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    orientation = deck.filter("*DEFINE_FRICTION_ORIENTATION")[0]
    scaling = deck.filter("*DEFINE_FRICTION_SCALING")[0]
    assert (orientation.pid, orientation.lcid, orientation.lcidp) == (1, 15, 16)
    assert (orientation.v1, orientation.v2, orientation.v3) == (1.0, 0.0, 0.0)
    assert (scaling.fsid, scaling.psid) == (3, 12)
    assert (scaling.scalei, scaling.scaleo) == (1.0, 0.6)
    assert DynaParser.read_string(src).write_string() == src


def test_an_orientation_curve_is_followed_and_converted_from_its_use() -> None:
    from HBMToolbox.Tools.units import convert_deck

    src = (
        "*KEYWORD\n"
        "*DEFINE_FRICTION_ORIENTATION\n"
        "         1        15        16       1.0       0.0       0.0\n"
        "*DEFINE_CURVE\n"                     # coefficient vs angle: no dimension
        "        15\n"
        "                 0.0                 0.3\n"
        "*DEFINE_CURVE\n"                     # scale factor vs pressure: a stress
        "        16\n"
        "                 0.1                 0.3\n"
        "*END\n"
    )
    deck = DynaParser.read_string(src)
    curves = {c.lcid: c for c in deck.filter("*DEFINE_CURVE")}
    assert [type(k).__name__ for k in
            deck.graph.referenced_curves(deck.filter("*DEFINE_FRICTION_ORIENTATION")[0])] \
        == ["DefineCurveKeyword", "DefineCurveKeyword"]
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    assert report.skipped == []
    assert curves[15].header.get("sfa") is None        # degrees convert to degrees
    assert curves[16].header["sfa"] == 0.001           # ... a pressure does not


# One definition per keyword line, except where the R16 manual says the card
# repeats (the note at the top of keywords/define.py). Each entry: the keyword
# and two definitions, each its card lines.
_ONE_PER_KEYWORD = {
    "*DEFINE_COORDINATE_SYSTEM": (
        [f"{1:10d}" + "".join(f"{v:10.1f}" for v in (0, 0, 0, 1, 0, 0)),
         "".join(f"{v:10.1f}" for v in (0, 1, 0))],
        [f"{2:10d}" + "".join(f"{v:10.1f}" for v in (0, 0, 0, 0, 1, 0)),
         "".join(f"{v:10.1f}" for v in (1, 0, 0))]),
    "*DEFINE_COORDINATE_NODES": ([f"{1:10d}{1:10d}{2:10d}{3:10d}"],
                                 [f"{2:10d}{1:10d}{3:10d}{2:10d}"]),
    "*DEFINE_COORDINATE_VECTOR": (
        [f"{1:10d}" + "".join(f"{v:10.1f}" for v in (1, 0, 0, 0, 1, 0))],
        [f"{2:10d}" + "".join(f"{v:10.1f}" for v in (0, 1, 0, 1, 0, 0))]),
    "*DEFINE_VECTOR": ([f"{1:10d}" + "".join(f"{v:10.1f}" for v in (0, 0, 0, 1, 0, 0))],
                       [f"{2:10d}" + "".join(f"{v:10.1f}" for v in (0, 0, 0, 0, 1, 0))]),
    "*DEFINE_VECTOR_NODES": ([f"{1:10d}{1:10d}{2:10d}"], [f"{2:10d}{1:10d}{3:10d}"]),
    "*DEFINE_FRICTION_ORIENTATION": ([f"{1:10d}{5:10d}"], [f"{2:10d}{6:10d}"]),
    "*DEFINE_TABLE_MATRIX": ([f"{1000:10d}a.csv", f"{4:10d}{5:10d}"],
                             [f"{1001:10d}b.csv", f"{4:10d}{5:10d}"]),
    "*DEFINE_CURVE_SMOOTH": (
        [f"{1:10d}{0:10d}" + "".join(f"{v:10.1f}" for v in (100, 0, 0, 1))],
        [f"{2:10d}{0:10d}" + "".join(f"{v:10.1f}" for v in (200, 0, 0, 1))]),
}


def _headers(text: str, name: str) -> int:
    return sum(line.rstrip() == name for line in text.splitlines())


@pytest.mark.parametrize("name", sorted(_ONE_PER_KEYWORD))
def test_these_defines_are_written_one_per_keyword_line(name: str) -> None:
    first, second = _ONE_PER_KEYWORD[name]
    gathered = "\n".join(["*KEYWORD", name, *first, *second, "*END"]) + "\n"
    deck = DynaParser.read_string(gathered)
    assert not deck.unsupported
    assert len(deck.filter(name)) == 2                 # read as two, leniently
    written = deck.write_string()
    assert _headers(written, name) == 2                # written as two
    assert len(DynaParser.read_string(written).filter(name)) == 2


def test_friction_scaling_may_share_its_keyword_line() -> None:
    """R16: "Include as many of Card 1 as desired" -- the one that may."""
    rows = [f"{1:10d}{0:10d}{2:10d}{0.5:10.1f}{1.0:10.1f}",
            f"{2:10d}{0:10d}{3:10d}{0.8:10.1f}{1.0:10.1f}"]
    deck = DynaParser.read_string(
        "\n".join(["*KEYWORD", "*DEFINE_FRICTION_SCALING", *rows, "*END"]) + "\n")
    assert len(deck.filter("*DEFINE_FRICTION_SCALING")) == 2
    assert _headers(deck.write_string(), "*DEFINE_FRICTION_SCALING") == 1


def test_define_coordinate_type_columns_of_the_draft_manual() -> None:
    src = ("*KEYWORD\n*DEFINE_COORDINATE_SYSTEM\n"
           "         1       0.0       0.0       0.0       1.0       0.0       0.0\n"
           "       0.0       1.0       0.0         2\n"
           "*DEFINE_COORDINATE_NODES\n"
           "         2        11        12        13         0X                  1\n*END\n")
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    assert deck.filter("*DEFINE_COORDINATE_SYSTEM")[0]["type"] == 2
    nodes = deck.filter("*DEFINE_COORDINATE_NODES")[0]
    assert (nodes["dir"], nodes["type"]) == ("X", 1)
    assert deck.write_string() == src
