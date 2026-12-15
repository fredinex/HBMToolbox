"""The id-reference registry and remap engine (model.ids).

The engine's contract is not "it did not raise" but "it accounted for every id
it walked past": a keyword family it does not know about is *reported*, never
silently left holding a stale reference. Most of these tests are about that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model import ids

DATA = Path(__file__).parent / "data"

_MESH = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*ELEMENT_SHELL
       1       7       1       2       3       4
*PART
shell part
         7         3         5         0         0         0
*SECTION_SHELL
         3         2       1.0
*MAT_ELASTIC
         5  7.85E-9  210000.0       0.3
*SET_NODE_LIST
         9
         1         2
*END
"""


def _mesh():
    return DynaParser.read_string(_MESH)


# -- transforms --------------------------------------------------------------
def test_offset_skips_zero_and_keeps_sign() -> None:
    # 0 means "none" in nearly every LS-DYNA id field; a negated curve id keeps
    # its sign and offsets its magnitude.
    out = ids.offset(1000)(np.array([1, 0, -2, 5], dtype=np.int64))
    assert out.tolist() == [1001, 0, -1002, 1005]


def test_substitute_maps_only_listed_ids() -> None:
    out = ids.substitute({5: 3})(np.array([4, 5, 0, -5], dtype=np.int64))
    assert out.tolist() == [4, 3, 0, -3]


def test_substitute_of_nothing_is_identity() -> None:
    values = np.array([1, 2, 3], dtype=np.int64)
    assert ids.substitute({})(values).tolist() == [1, 2, 3]


# -- the engine --------------------------------------------------------------
def test_offset_follows_every_reference() -> None:
    deck = _mesh()
    report = ids.remap_ids(deck.keywords, ids.offset(1_000_000))
    shell = deck.filter("*ELEMENT_SHELL")[0]
    assert deck.filter("*NODE")[0].ids.tolist() == [1000001, 1000002, 1000003, 1000004]
    assert shell.table.column("n1").tolist() == [1000001]      # connectivity followed
    assert shell.table.column("pid").tolist() == [1000007]     # part reference followed
    assert deck.filter("*PART")[0].values["pid"] == 1000007    # ...and its definition
    assert deck.filter("*PART")[0].values["secid"] == 1000003
    assert deck.filter("*SECTION_SHELL")[0].values["secid"] == 1000003
    assert deck.filter("*MAT_ELASTIC")[0].values["mid"] == 1000005
    assert deck.filter("*SET_NODE")[0].ids.tolist() == [1000001, 1000002]
    assert report.complete, report.summary()


def test_offset_is_exactly_invertible() -> None:
    deck = _mesh()
    ids.remap_ids(deck.keywords, ids.offset(10_000_000))
    ids.remap_ids(deck.keywords, ids.offset(-10_000_000))
    assert deck.write_string() == _mesh().write_string()


def test_kinds_restricts_what_moves() -> None:
    deck = _mesh()
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.NODE])
    assert deck.filter("*NODE")[0].ids.tolist() == [101, 102, 103, 104]
    assert deck.filter("*ELEMENT_SHELL")[0].table.column("n1").tolist() == [101]
    assert deck.filter("*PART")[0].values["pid"] == 7          # untouched


def test_roles_separates_definitions_from_references() -> None:
    # A merge rewrites references and drops definitions, so the two must be
    # addressable apart.
    deck = _mesh()
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART],
                  roles=[ids.REFERENCES])
    assert deck.filter("*ELEMENT_SHELL")[0].table.column("pid").tolist() == [107]
    assert deck.filter("*PART")[0].values["pid"] == 7          # the definition stayed


def test_substitute_repoints_references_onto_a_survivor() -> None:
    # The node-equivalencing shape: node 2 merges into node 1.
    deck = _mesh()
    ids.remap_ids(deck.keywords, ids.substitute({2: 1}), kinds=[ids.NODE],
                  roles=[ids.REFERENCES])
    assert deck.filter("*ELEMENT_SHELL")[0].table.column("n2").tolist() == [1]
    assert deck.filter("*SET_NODE")[0].ids.tolist() == [1, 1]
    assert deck.filter("*NODE")[0].ids.tolist() == [1, 2, 3, 4]   # definitions kept


def test_report_counts_what_changed() -> None:
    deck = _mesh()
    report = ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.NODE])
    assert report.rewritten[ids.NODE] == 4 + 4 + 2    # *NODE, connectivity, the set
    assert report.total == report.rewritten[ids.NODE]
    assert "rewrote" in report.summary()


# -- the completeness contract ----------------------------------------------
def test_an_undeclared_keyword_is_reported_not_skipped_silently() -> None:
    """The contract every declaration exists to keep.

    Every keyword class in the tree is declared now, so this builds one that is
    not: the guarantee is about what the engine does with a class it has never
    been told about, and it has to keep holding for the next keyword added.
    """
    from HBMToolbox.DynaParser.core.keyword import Keyword

    class UndeclaredKeyword(Keyword):        # deliberately not in the registry
        keyword = "*NOT_IN_THE_REGISTRY"

    report = ids.remap_ids([UndeclaredKeyword("*NOT_IN_THE_REGISTRY")], ids.offset(10))
    assert not report.complete
    assert any("NOT_IN_THE_REGISTRY" in s.what for s in report.skipped)
    assert any("no id-reference declaration" in s.why for s in report.skipped)


def test_general_set_operands_move_with_their_own_kind() -> None:
    # A *SET_*_GENERAL holds its members in option cards, and the kind belongs to
    # the option rather than to the keyword: on a node set, NODE names nodes while
    # PART beside it names parts. Each card is remapped as what it actually holds.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_GENERAL\n         9\n"
        "      NODE         1         2\n      PART         7\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.NODE])
    assert report.complete
    general = deck.filter("*SET_NODE_GENERAL")[0]
    assert general.options == [("NODE", [101, 102]), ("PART", [7])]  # parts untouched
    assert general.header["sid"] == 9                     # a node_set id, not a node
    # The remapped card is re-rendered; the untouched one keeps the deck's own
    # column style, so only what actually moved is rewritten.
    assert general.cards[1] == "      PART         7"

    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART])
    assert general.options == [("NODE", [101, 102]), ("PART", [107])]


def test_an_option_whose_operands_are_not_ids_is_still_a_gap() -> None:
    # SALECPT's operands are an S-ALE mesh id followed by nodal indices along each
    # direction. Offsetting those would corrupt the set rather than move it, so
    # the card is reported instead of rewritten -- the set's own id still moves.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_SOLID_GENERAL\n         9\n"
        "   SALECPT         1         1        10         1        10\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert deck.filter("*SET_SOLID_GENERAL")[0].header["sid"] == 109
    assert not report.complete
    assert any("'SALECPT' operands" in s.what for s in report.skipped)
    assert any("not entity ids" in s.why for s in report.skipped)


def test_option_kinds_are_kinds_the_registry_knows() -> None:
    """Every ``OPTION_KINDS`` value must be a real id kind.

    The map is declared on the keyword classes (which cannot import this module --
    it imports them), so the two sides are joined by a bare string. This is the
    check that keeps them joined.
    """
    from HBMToolbox.DynaParser.keywords import set as set_kw

    known = {value for name, value in vars(ids).items()
             if name.isupper() and isinstance(value, str)}
    for cls in (set_kw.SetNodeGeneralKeyword, set_kw.SetPartGeneralKeyword,
                set_kw.SetShellGeneralKeyword, set_kw.SetSolidGeneralKeyword):
        assert cls.OPTION_KINDS, f"{cls.__name__} declares no option kinds"
        for option, kind in cls.OPTION_KINDS.items():
            assert kind in known, f"{cls.__name__}.{option} -> unknown kind {kind!r}"


def test_complete_report_on_a_deck_the_registry_fully_covers() -> None:
    assert ids.remap_ids(_mesh().keywords, ids.offset(1)).complete


def test_every_registered_class_declares_its_references() -> None:
    """The audit behind ``IdRemapReport.complete``, and now a closed one.

    Every registered keyword class either lists the ids it carries or is on
    record as carrying none -- so a remap that reports itself complete has
    walked past nothing. A new keyword class must be declared (even as "no
    ids"); until it is, it shows up here.
    """
    undeclared = [c.__name__ for c in ids.undeclared_classes()]
    assert undeclared == [], f"newly undeclared: {sorted(undeclared)}"


def test_a_parameter_reference_is_reported_not_mangled() -> None:
    # An id written as &name cannot be offset arithmetically.
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nI pid         7\n*PART\np\n     &pid         3         5\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert any("&parameter" in s.why for s in report.skipped)
    assert "&pid" in deck.write_string()


# -- dynamic kinds -----------------------------------------------------------
@pytest.mark.parametrize("surfatyp,kind", [(3, ids.PART), (2, ids.PART_SET),
                                        (4, ids.NODE_SET)])
def test_contact_surface_kind_follows_its_type_code(surfatyp: int, kind: str) -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTACT_AUTOMATIC_SINGLE_SURFACE\n"
        f"         4         0{surfatyp:10d}         0\n*END\n")
    contact = deck.filter("*CONTACT")[0]
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[kind])
    assert contact.values["surfa"] == 104
    # ...and a remap of any other kind leaves it alone
    other = ids.PART if kind != ids.PART else ids.NODE_SET
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[other])
    assert contact.values["surfa"] == 104


_FRICTION = (
    "*KEYWORD\n*DEFINE_FRICTION\n"
    "         1       0.3       0.2       0.0       0.0         0\n"
    "         5         6       0.4       0.3       0.0       0.0PART      PSET\n"
    "         7         8       0.4       0.3       0.0       0.0PSET      \n"
    "*END\n"
)


def test_friction_pair_kinds_follow_their_ptype_row_by_row() -> None:
    # One column, two kinds, decided per card: PIDi is a part on the first pair
    # and a part set on the second. Declared as one kind it came out right only
    # when parts and part sets moved together, which a whole-deck offset does
    # and nothing else does.
    deck = DynaParser.read_string(_FRICTION)
    friction = deck.filter("*DEFINE_FRICTION")[0]
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART])
    assert [(p["pidi"], p["pidj"]) for p in friction.pairs] == [(105, 6), (7, 108)]
    ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.PART_SET])
    assert [(p["pidi"], p["pidj"]) for p in friction.pairs] == [(105, 1006), (1007, 108)]


def test_a_whole_deck_offset_still_moves_every_friction_pair() -> None:
    deck = DynaParser.read_string(_FRICTION)
    friction = deck.filter("*DEFINE_FRICTION")[0]
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert report.complete
    assert [(p["pidi"], p["pidj"]) for p in friction.pairs] == [(105, 106), (107, 108)]


def test_an_unknown_ptype_is_reported_rather_than_taken_for_a_part() -> None:
    deck = DynaParser.read_string(_FRICTION.replace("PART      PSET", "SEGMENT   PSET"))
    friction = deck.filter("*DEFINE_FRICTION")[0]
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert friction.pairs[0]["pidi"] == 5                      # left alone
    assert not report.complete
    assert any("is not a part type" in s.why for s in report.skipped)


def test_generate_ranges_follow_an_offset() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_GENERATE\n         9\n         1        10\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.NODE])
    assert deck.filter("*SET_NODE")[0].ranges == [(101, 110)]
    assert report.complete


def test_generate_ranges_refuse_a_non_uniform_remap() -> None:
    # Substituting one id inside a range would need the range expanded into a
    # list; the engine reports that rather than silently mangling the ends.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_GENERATE\n         9\n         1        10\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.substitute({5: 3}), kinds=[ids.NODE])
    assert deck.filter("*SET_NODE")[0].ranges == [(1, 10)]      # untouched
    assert any("generated id range" in s.why for s in report.skipped)


# -- against the corpus ------------------------------------------------------
@pytest.mark.parametrize("path", sorted(DATA.rglob("*.k")),
                         ids=lambda p: str(p.relative_to(DATA)))
def test_offset_round_trips_every_corpus_deck(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    deck = DynaParser.read_string(text)
    ids.remap_ids(deck.keywords, ids.offset(5_000_000))
    ids.remap_ids(deck.keywords, ids.offset(-5_000_000))
    assert deck.write_string() == DynaParser.read_string(text).write_string()


@pytest.mark.parametrize("path", sorted(DATA.rglob("*.k")),
                         ids=lambda p: str(p.relative_to(DATA)))
def test_offset_leaves_no_new_dangling_reference(path: Path) -> None:
    # If a family were rewritten but the entity it names were not (or vice
    # versa), the offset would strand the reference.
    deck = DynaParser.read_string(path.read_text(encoding="utf-8"))
    before = len(deck.validate().dangling)
    ids.remap_ids(deck.keywords, ids.offset(5_000_000))
    assert len(deck.validate().dangling) == before


@pytest.mark.parametrize("path", sorted(DATA.rglob("*.k")),
                         ids=lambda p: str(p.relative_to(DATA)))
def test_no_declaration_has_drifted_from_its_class(path: Path) -> None:
    # A declared field the keyword does not actually carry means the registry has
    # drifted from the keyword definition -- caught here rather than by a remap
    # that quietly does nothing.
    deck = DynaParser.read_string(path.read_text(encoding="utf-8"))
    report = ids.remap_ids(deck.keywords, ids.offset(0))
    drifted = [s for s in report.skipped if "not on this keyword" in s.why]
    assert not drifted, f"{path.name}: {[str(s) for s in drifted]}"


def test_generate_ranges_are_silent_when_the_remap_misses_them() -> None:
    # A substitution outside the range changes nothing about it, so it is not a
    # gap and must not be reported.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_GENERATE\n         9\n         1        10\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.substitute({99: 98}), kinds=[ids.NODE])
    assert deck.filter("*SET_NODE")[0].ranges == [(1, 10)]
    assert report.complete, report.summary()


def test_generate_range_reports_an_id_merged_inside_it() -> None:
    # The end points do not move, but node 5 -- which the range covers -- did.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SET_NODE_GENERATE\n         9\n         1        10\n*END\n")
    report = ids.remap_ids(deck.keywords, ids.substitute({5: 3}), kinds=[ids.NODE])
    assert not report.complete
    assert any("generated id range" in s.why for s in report.skipped)


# -- the scalar and array forms of a transform must agree --------------------
#
# A card field holds one id, and building a 1-element array to run four
# vectorised passes over it costs far more than the arithmetic, so scalar
# references take Transform.one() instead. That is a second implementation of
# the same rule, and these pin the two together.

_TRANSFORM_CASES = [
    ("offset-positive", lambda: ids.offset(1000)),
    ("offset-negative", lambda: ids.offset(-1000)),
    ("offset-zero", lambda: ids.offset(0)),
    ("substitute", lambda: ids.substitute({5: 3, 7: 3})),
    ("substitute-empty", lambda: ids.substitute({})),
    # 0 means "none" in an LS-DYNA id field, so a map keyed on it must still
    # leave the field alone -- the case where the two forms first diverged.
    ("substitute-zero-key", lambda: ids.substitute({0: 9})),
]


@pytest.mark.parametrize("name,build", _TRANSFORM_CASES, ids=[c[0] for c in _TRANSFORM_CASES])
@pytest.mark.parametrize("value", [0, 1, -1, 5, -5, 7, -7, 12345678, -12345678])
def test_scalar_and_array_transform_agree(name: str, build, value: int) -> None:
    transform = build()
    array_form = int(transform(np.array([value], dtype=np.int64))[0])
    assert transform.one(value) == array_form


def test_scalar_and_array_reference_paths_agree() -> None:
    # And the same at the reference level: a scalar card rewritten through
    # read_one/write_one must land where the array path would have put it.
    transform = ids.offset(1234)
    deck_scalar, deck_array = _mesh(), _mesh()
    ids.remap_ids(deck_scalar.keywords, transform)
    # the same walk, but every reference forced through the array form
    for kw in deck_array.keywords:
        for ref in ids.refs_for(kw) or ():
            if isinstance(ref, ids.UnknownRef):
                continue
            values = ref.read(kw)
            if values is not None:
                ref.write(kw, transform(values))
    assert deck_scalar.write_string() == deck_array.write_string()


# -- the PRIMER dummy tree -------------------------------------------------- #
#
# Its cards are free-format and hand-tokenised, so each field is an attribute
# rather than an entry in ``values`` -- which is what ``AttrRef`` is for. What
# the tree points at in the deck (nodes, coordinate systems) is declared; what
# is PRIMER's own numbering (assembly labels) deliberately is not.

_TREE = """*KEYWORD
*END
*DUMMY_START
         1 Hybrid III
*AXES
         7
*DYNA_POSITION
       100       200
*POINT_NODE
neck
         3       100         0         7
*POINT_LOCATION
hip
         3       1.0       2.0       3.0         0         7
*DUMMY_END
"""


def test_a_tree_file_s_nodes_and_systems_are_remapped() -> None:
    deck = DynaParser.read_string(_TREE)

    report = ids.remap_ids(deck.keywords, ids.offset(1000), kinds=[ids.NODE])
    assert report.complete
    assert report.rewritten[ids.NODE] == 3     # *DYNA_POSITION x2, *POINT_NODE x1

    report = ids.remap_ids(deck.keywords, ids.offset(5), kinds=[ids.COORDINATE])
    assert report.complete
    assert report.rewritten[ids.COORDINATE] == 3   # *AXES + both point cards

    written = deck.write_string()
    assert "      1100      1200" in written     # *DYNA_POSITION
    assert "*AXES\n        12" in written


def test_primer_s_own_labels_are_left_where_they_are() -> None:
    """An assembly label names nothing in the deck, so nothing may move it.

    It is the tree's internal numbering (Primer23UsersManual 20.2). An
    ``*INCLUDE_TRANSFORM`` offsetting it would leave the tree pointing at
    assemblies the dummy never had -- and the restraint code and H-point flag
    beside it are not ids at all, though they read like them.
    """
    deck = DynaParser.read_string(_TREE)
    ids.remap_ids(deck.keywords, ids.offset(1000))

    point = deck.filter("*POINT_NODE")[0]
    assert point.assembly_id == 3                # untouched
    assert point.dofs == 0                       # a restraint code, not an id
    assert deck.filter("*DUMMY_START")[0].label == 1


def test_an_attribute_declaration_that_drifts_is_reported() -> None:
    """A declared attribute the class no longer has is a gap, not a blank.

    The distinction ``AttrRef`` has to draw: present and ``None`` is an omitted
    optional column and says nothing, while absent means the registry and the
    keyword class have come apart.
    """
    deck = DynaParser.read_string(_TREE)
    axes = deck.filter("*AXES")[0]

    # Present but blank: silent.
    axes.csys = None
    assert ids.remap_ids([axes], ids.offset(1)).complete

    # Gone: reported.
    del axes.csys
    report = ids.remap_ids([axes], ids.offset(1))
    assert not report.complete
    assert any("not on this keyword" in skip.why for skip in report.skipped)


# -- the two classes that needed more than a field list --------------------- #


def _airbag(area="0.7") -> str:
    """A ``*AIRBAG_SIMPLE_AIRBAG_MODEL_ID`` with RBID = 0, so cards 3/4 are read.

    SIDTYP = 1 makes SID a part set; LCID and LOU are curves; AREA is a real
    that names a curve when it is written negative.
    """
    def c10(*values):
        return "".join(f"{v:>10}" for v in values) + "\n"

    return ("*KEYWORD\n*AIRBAG_SIMPLE_AIRBAG_MODEL_ID\n"
            + f"{77:>10} bag\n"
            + c10(500, 1, -300, 1.0, 1.0, 0.0, 0.0, 0.0)
            + c10(0.0, 0.0, 0.0, 0.0)                      # the three sensor cards
            + c10(0.0, 0.0, 0.0, 0.0)                      # RBID < 0 asks for
            + c10(0.0, 0.0, 0.0, 0.0)
            + c10(0.0, 0.0, 0.0, 900, 0.7, area, 0.0, 0.0)  # LCID = 900, AREA
            + c10(902, 0.0, 0.0, 0.0, 0.0, 0.0)             # CV = 0 -> card 4a
            + "*END\n")


def test_an_airbag_s_overloaded_columns_each_follow_their_own_rule() -> None:
    deck = DynaParser.read_string(_airbag())
    bag = deck.filter("*AIRBAG_SIMPLE")[0]

    # SIDTYP = 1: "NE.0: part set ID", so SID is not a segment set.
    assert ids.remap_ids([bag], ids.offset(10), kinds=[ids.PART_SET]).rewritten[
        ids.PART_SET] == 1
    assert bag["sid"] == 510
    assert not ids.remap_ids([bag], ids.offset(10), kinds=[ids.SEGMENT_SET]).rewritten

    # RBID is a part id either way; the sign picks the sensor subroutine and
    # must survive the move.
    ids.remap_ids([bag], ids.offset(10), kinds=[ids.PART])
    assert bag["rbid"] == -310

    # ABID rides its own kind, and only exists under the _ID option.
    ids.remap_ids([bag], ids.offset(5), kinds=[ids.AIRBAG])
    assert bag.abid == 82


def test_a_curve_id_hidden_in_a_real_column_follows_the_remap() -> None:
    """AREA is an exit area, or -- written negative -- a curve number.

    The curve moves with the remap, and the column stays what it was: a
    negative real, so LS-DYNA still reads it as the curve and not the area.
    """
    bag = DynaParser.read_string(_airbag(area="-901.0")).filter("*AIRBAG_SIMPLE")[0]

    report = ids.remap_ids([bag], ids.offset(1000), kinds=[ids.CURVE])
    assert report.rewritten[ids.CURVE] == 3          # LCID, LOU and AREA
    assert report.complete
    assert bag["area"] == -1901.0
    assert isinstance(bag["area"], float)


def test_a_positive_area_is_a_quantity_and_reports_nothing() -> None:
    bag = DynaParser.read_string(_airbag(area="0.7")).filter("*AIRBAG_SIMPLE")[0]
    assert ids.remap_ids([bag], ids.offset(1000), kinds=[ids.CURVE]).complete


_ASSEMBLY = (
    "*KEYWORD\n*END\n*DUMMY_START\n         1 H3\n"
    "*ASSEMBLY\n         1Neck, Thorax\n         3         0         2\n"
    "        21        22        23\n"
    "         2         9     20589       123\n"
    "         9         4     10597       123\n"
    "*DUMMY_END\n"
)


def test_an_assembly_s_rows_are_remapped_by_field() -> None:
    """Each child row holds three ids of three kinds; each moves on its own."""
    deck = DynaParser.read_string(_ASSEMBLY)
    assembly = deck.filter("*ASSEMBLY")[0]

    assert ids.remap_ids([assembly], ids.offset(1000),
                         kinds=[ids.PART_SET]).rewritten[ids.PART_SET] == 3
    assert assembly.set_parts == [1021, 1022, 1023]

    assert ids.remap_ids([assembly], ids.offset(1000),
                         kinds=[ids.NODE]).rewritten[ids.NODE] == 2
    assert [c.node_a for c in assembly.children] == [21589, 11597]

    # JSTF names a *CONSTRAINED_JOINT_STIFFNESS -- not a joint.
    assert ids.remap_ids([assembly], ids.offset(1000),
                         kinds=[ids.JOINT_STIFFNESS]).rewritten[ids.JOINT_STIFFNESS] == 2
    assert [c.jstf for c in assembly.children] == [1009, 1004]


def test_an_assembly_keeps_primer_s_own_numbering_and_its_blanks() -> None:
    deck = DynaParser.read_string(_ASSEMBLY)
    assembly = deck.filter("*ASSEMBLY")[0]
    ids.remap_ids([assembly], ids.offset(1000))

    assert assembly.label == 1                          # PRIMER's, not the deck's
    assert [c.child for c in assembly.children] == [2, 9]
    assert [c.dofs for c in assembly.children] == [123, 123]   # a dof code
    # A row that named no second node still names none.
    assert [c.node_b for c in assembly.children] == [None, None]

    # And the block still writes.
    assert DynaParser.read_string(deck.write_string()).unsupported_names == []
