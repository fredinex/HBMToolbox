"""PRIMER "tree file" keywords (post-*END dummy positioning) and PrimerTreeFile.

The tree is framed by *DUMMY_START ... *DUMMY_END and carries *H_POINT, *UNITS,
*DYNA_POSITION, *ASSEMBLY and *POINT_LOCATION cards. Every card is field-modelled
(so ids can be read/remapped for positioning/mirroring); writing regenerates the
cards in canonical fixed format, is idempotent, stays after *END and keeps its
*DUMMY_START..*DUMMY_END framing across dummies.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser

_TREE = (
    "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n"
    "*DUMMY_START\n         1This is a test DUMMY definiton\n"
    "*H_POINT\n       0.0       0.0       0.0\n"
    "*UNITS\n        te        mm         s\n"
    "*DYNA_POSITION\n     20589     10597\n"
    "*ASSEMBLY\n         1Neck, Thorax, Torso\n         3         0         5\n"
    "        21        22        23\n"
    "         2         9     20589       123\n         9         4     10597       123\n"
    "        10         5     14963       123\n         3        16      2252       123\n"
    "         4        17      2044       123\n"
    "*ASSEMBLY\n         2Head\n         1\n        20\n"
    "*POINT_LOCATION\nhip target\n         1       1.5       2.5       3.5         7\n"
    "*DUMMY_END\n"
)


def test_treefile_supported_and_write_is_idempotent() -> None:
    deck = DynaParser.read_string(_TREE)
    assert deck.unsupported_names == []
    w1 = deck.write_string()
    assert DynaParser.read_string(w1).write_string() == w1     # stable regeneration


def test_treefile_emitted_after_end_in_order() -> None:
    deck = DynaParser.read_string(_TREE)
    names = [kw.name for kw in deck.keywords]
    tail = names[names.index("*END"):]
    assert tail[0] == "*END"
    assert tail[1] == "*DUMMY_START" and tail[-1] == "*DUMMY_END"


def test_get_and_have_primer_treefile() -> None:
    deck = DynaParser.read_string(_TREE)
    assert deck.have_primer_treefile()
    tf = deck.get_primer_treefile()
    assert len(tf) == 1
    d = tf.dummy(1)
    assert (d.label, d.title) == (1, "This is a test DUMMY definiton")
    assert d.h_point.coordinates == (0.0, 0.0, 0.0)
    assert d.units.units == ("te", "mm", "s")
    assert d.dyna_position.nodes == (20589, 10597)

    a1 = d.assembly(1)
    assert (a1.label, a1.title) == (1, "Neck, Thorax, Torso")
    assert a1.set_parts == [21, 22, 23] and a1.parts == []
    assert [(c.child, c.jstf, c.node_a, c.dofs) for c in a1.children] == [
        (2, 9, 20589, 123), (9, 4, 10597, 123), (10, 5, 14963, 123),
        (3, 16, 2252, 123), (4, 17, 2044, 123)]
    assert d.assembly(2).set_parts == [20]

    pt = d.points[0]
    assert pt.title == "hip target"
    assert pt.location == {"assembly_id": 1, "px": 1.5, "py": 2.5, "pz": 3.5, "dofs": 7}


def test_full_assembly_grammar_round_trips() -> None:
    # set_parts / parts / set_nodes / a contact / a child with second node + soft
    # angles / dyna-position nodes -- the whole *ASSEMBLY card.
    src = (
        "*KEYWORD\n*END\n"
        "*DUMMY_START\n         5Legs\n"
        "*ASSEMBLY\n         5Legs\n"
        "         1         2         1         1         0         0         1         1\n"
        "        30\n"
        "        41        42\n"
        "        50\n"
        "       100         0       1.0         1\n"
        "         7         9       500       123       501         1\n"
        "     -10.0      10.0     -20.0      20.0     -30.0      30.0\n"
        "      9001      9002      9003\n"
        "*DUMMY_END\n"
    )
    deck = DynaParser.read_string(src)
    a = deck.get_primer_treefile().dummy(5).assembly(5)
    assert a.set_parts == [30] and a.parts == [41, 42] and a.set_nodes == [50]
    assert len(a.contacts) == 1
    assert (a.contacts[0].part_set, a.contacts[0].tk_factor, a.contacts[0].active) == (100, 1.0, 1)
    assert len(a.children) == 1
    ch = a.children[0]
    assert (ch.child, ch.jstf, ch.node_a, ch.dofs, ch.node_b) == (7, 9, 500, 123, 501)
    assert ch.soft == (-10.0, 10.0, -20.0, 20.0, -30.0, 30.0)
    assert a.dyna_pos == 1 and a.dyna_pos_nodes == [9001, 9002, 9003]
    # regeneration is stable
    w = deck.write_string()
    assert DynaParser.read_string(w).write_string() == w


def test_assembly_ids_are_mutable_for_remapping() -> None:
    deck = DynaParser.read_string(_TREE)
    a = deck.get_primer_treefile().dummy(1).assembly(1)
    a.set_parts = [p + 1000 for p in a.set_parts]
    a.children[0].node_a = 999999
    text = deck.write_string()
    reparsed = DynaParser.read_string(text).get_primer_treefile().dummy(1).assembly(1)
    assert reparsed.set_parts == [1021, 1022, 1023]
    assert reparsed.children[0].node_a == 999999


def test_assembly_wrapper_api() -> None:
    tree = (
        "*KEYWORD\n*END\n"
        "*DUMMY_START\n         1Dummy\n"
        "*ASSEMBLY\n         1Neck\n         1         0         1\n        21\n"
        "         2         9     20589       123\n"
        "*ASSEMBLY\n         2Head\n         1\n        20\n"
        "*DUMMY_END\n")
    deck = DynaParser.read_string(tree)
    tf = deck.get_primer_treefile()

    assert sorted(tf.getAssemblies()) == [1, 2]
    a = tf.getAssembly(1)
    assert a.getID() == 1 and a._label == 1 and a._title == "Neck"
    assert a._set_parts == {21} and a._parts == set()
    ch = a._children[0]
    assert (ch._child, ch._jstf, ch._node1, ch._node2) == (2, 9, 20589, None)

    # edits write through to the *ASSEMBLY card
    a._set_parts = {1021}
    a._children[0]._node1 = 999999
    a._dynapos = 1
    a._dpnode1 = 5000

    reparsed = DynaParser.read_string(deck.write_string()).get_primer_treefile()
    assert reparsed.getAssembly(1)._set_parts == {1021}
    assert reparsed.getAssembly(1)._children[0]._node1 == 999999


def test_add_assembly_inserts_in_frame() -> None:
    tree = (
        "*KEYWORD\n*END\n"
        "*DUMMY_START\n         1Dummy\n"
        "*ASSEMBLY\n         1Neck\n         1\n        21\n"
        "*DUMMY_END\n")
    deck = DynaParser.read_string(tree)
    tf = deck.get_primer_treefile()

    b = tf.addAssembly(3, "Left arm")
    b._set_parts = {30}
    b.add_child(child=9, jstf=4, node1=10597, node2=0, dofs=123)

    names = [k.name for k in deck.keywords]
    # the new *ASSEMBLY stays inside the frame (before *DUMMY_END)
    assert names[names.index("*DUMMY_START"):] == [
        "*DUMMY_START", "*ASSEMBLY", "*ASSEMBLY", "*DUMMY_END"]

    text = deck.write_string()
    assert DynaParser.read_string(text).write_string() == text
    reparsed = DynaParser.read_string(text).get_primer_treefile()
    assert sorted(reparsed.getAssemblies()) == [1, 3]
    a3 = reparsed.getAssembly(3)
    assert a3._set_parts == {30}
    assert [(c._child, c._node1) for c in a3._children] == [(9, 10597)]


def test_no_treefile_returns_none() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    assert not deck.have_primer_treefile()
    assert deck.get_primer_treefile() is None


def test_multiple_dummies_keep_framing() -> None:
    src = (
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n"
        "*GROUP\noccupant\n1\nPART 1:9\n"
        "*DUMMY_START\n         1First\n*UNITS\n        kg         m         s\n"
        "*DUMMY_END\n"
        "*DUMMY_START\n         2Second\n*H_POINT\n       1.0       2.0       3.0\n"
        "*DUMMY_END\n"
    )
    deck = DynaParser.read_string(src)
    tf = deck.get_primer_treefile()
    assert [d.label for d in tf] == [1, 2]
    assert tf.dummy(2).h_point.coordinates == (1.0, 2.0, 3.0)
    # *GROUP then both dummy frames, all after *END, in order
    names = [kw.name for kw in deck.keywords]
    assert names[names.index("*END"):] == [
        "*END", "*GROUP", "*DUMMY_START", "*UNITS", "*DUMMY_END",
        "*DUMMY_START", "*H_POINT", "*DUMMY_END"]


# -- *POSITION: a stored posture, field-modelled ----------------------------

def _position(title: str, *entries: tuple) -> str:
    """A *POSITION card. Each entry is ``(label, centroid, (row, row, row))``."""
    lines = ["*POSITION", title]
    for label, centroid, cosines in entries:
        lines.append(f"{label:10d}")
        for row in (centroid, *cosines):
            lines.append("".join(f"{v:20.10f}" for v in row))
    return "\n".join(lines) + "\n"


_IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_TURNED = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))

_POSITIONS = (
    "*KEYWORD\n*END\n*DUMMY_START\n         7Positions\n"
    + _position("Reference", (1, (0.0, 0.0, 0.0), _IDENTITY))
    + _position("Seated", (1, (10.0, 0.0, 5.0), _IDENTITY),
                (2, (10.0, 0.0, 400.0), _TURNED))
    + "*DUMMY_END\n")


def test_position_is_read_as_centroid_and_cosines() -> None:
    deck = DynaParser.read_string(_POSITIONS)
    assert deck.unsupported_names == []
    dummy = deck.get_primer_treefile().dummy(7)

    seated = dummy.position("Seated")
    assert [p.label for p in seated.positions] == [1, 2]
    assert seated.positions[0].centroid == (10.0, 0.0, 5.0)
    assert seated.positions[1].cosines == list(_TURNED)
    assert not seated.verbatim

    assert seated.position_of(2).centroid == (10.0, 0.0, 400.0)
    assert seated.position_of(99) is None


def test_the_first_position_is_the_reference_one() -> None:
    dummy = DynaParser.read_string(_POSITIONS).get_primer_treefile().dummy(7)
    assert dummy.reference_position.title == "Reference"
    assert dummy.position("  Seated ").title == "Seated"     # matched by name
    assert dummy.position("nowhere") is None


def test_position_write_is_idempotent_and_stays_in_the_frame() -> None:
    deck = DynaParser.read_string(_POSITIONS)
    first = deck.write_string()
    assert DynaParser.read_string(first).write_string() == first

    names = [kw.name for kw in DynaParser.read_string(first).keywords]
    tail = names[names.index("*END"):]
    assert tail == ["*END", "*DUMMY_START", "*POSITION", "*POSITION", "*DUMMY_END"]


def test_an_edited_position_is_written_back() -> None:
    deck = DynaParser.read_string(_POSITIONS)
    seated = deck.get_primer_treefile().dummy(7).position("Seated")
    seated.positions[0].centroid = (1.5, -2.5, 3.5)
    seated.title = "Reclined"

    again = DynaParser.read_string(deck.write_string())
    edited = again.get_primer_treefile().dummy(7).position("Reclined")
    assert edited.positions[0].centroid == (1.5, -2.5, 3.5)


def test_a_position_that_does_not_parse_is_kept_verbatim() -> None:
    # a block PRIMER never wrote: four lines per assembly instead of five
    odd = ("*KEYWORD\n*END\n*DUMMY_START\n         7P\n"
           "*POSITION\nOdd\n         1\n"
           "       1.0       2.0       3.0\n       1.0       0.0       0.0\n"
           "*DUMMY_END\n")
    deck = DynaParser.read_string(odd)
    stored = deck.get_primer_treefile().dummy(7).positions[0]
    assert stored.verbatim and stored.positions == []
    assert deck.write_string() == odd                       # byte for byte


def test_a_position_survives_values_that_need_scientific_notation() -> None:
    # values a fixed-point 20-column field cannot hold: the writer must fall back
    # to scientific notation rather than overflow the column, and read back.
    deck = DynaParser.read_string(_POSITIONS)
    stored = deck.get_primer_treefile().dummy(7).position("Seated")
    stored.positions[0].centroid = (1.2345678901234e-17, -9.87654321e18, 0.0)

    written = deck.write_string()
    for line in written.splitlines():
        if line.startswith(" " * 10) and "." in line:
            assert len(line) == 60                          # three 20-column fields

    back = DynaParser.read_string(written).get_primer_treefile().dummy(7)
    centroid = back.position("Seated").positions[0].centroid
    assert centroid[0] == pytest.approx(1.2345678901234e-17, rel=1e-9)
    assert centroid[1] == pytest.approx(-9.87654321e18, rel=1e-9)


def test_a_position_written_in_fortran_d_format_is_read() -> None:
    # the manual's own format for these columns is 3D20.0, and a Fortran D edit
    # descriptor prints its exponent as "D" -- which float() will not take.
    d_format = ("*KEYWORD\n*END\n*DUMMY_START\n         7P\n*POSITION\nD form\n"
                "         1\n"
                "  0.10000000000D+01  -0.2500000000D+03   0.0000000000D+00\n"
                "  0.10000000000D+01   0.0000000000D+00   0.0000000000D+00\n"
                "  0.00000000000D+00   0.1000000000D+01   0.0000000000D+00\n"
                "  0.00000000000D+00   0.0000000000D+00   0.1000000000D+01\n"
                "*DUMMY_END\n")
    stored = DynaParser.read_string(d_format).get_primer_treefile().dummy(7).positions[0]
    assert not stored.verbatim
    assert stored.positions[0].centroid == (1.0, -250.0, 0.0)
    assert stored.positions[0].cosines[1] == (0.0, 1.0, 0.0)


def test_a_position_with_no_assemblies_keeps_its_title_and_adds_no_line() -> None:
    # a title and nothing else is a well-formed (if empty) position, and one with
    # no body at all must not gain a blank line on the way out -- a stray empty
    # line is exactly what lint.find_stray_empty_lines exists to catch
    for body, title in (("", ""), ("Empty\n", "Empty")):
        src = (f"*KEYWORD\n*END\n*DUMMY_START\n{7:10d}P\n*POSITION\n{body}"
               "*DUMMY_END\n")
        deck = DynaParser.read_string(src)
        stored = deck.get_primer_treefile().dummy(7).positions[0]
        assert not stored.verbatim and stored.title == title and stored.positions == []
        assert deck.write_string() == src


# -- building and editing a tree (the editing API behind the tree editor) ----

def _empty_deck():
    """A deck with nothing in it but the markers -- the state THUMS arrives in."""
    return DynaParser.read_string("*KEYWORD\n*END\n")


def test_a_tree_can_be_built_from_nothing() -> None:
    deck = _empty_deck()
    assert deck.get_primer_treefile() is None            # no view to add to

    dummy = deck.add_primer_dummy(1, "THUMS AM50")
    dummy.set_h_point((0.0, 0.0, 940.0))
    dummy.set_units("te", "mm", "s")
    pelvis = dummy.add_assembly(10, "Pelvis")
    pelvis._parts = {5, 6}
    femur = dummy.add_assembly(11, "Femur left")
    femur._set_parts = {21}
    pelvis.add_child(child=11, node1=20589, dofs=123)

    text = deck.write_string()
    assert DynaParser.read_string(text).write_string() == text     # stable

    back = DynaParser.read_string(text).get_primer_treefile().dummy(1)
    assert back.title == "THUMS AM50"
    assert back.h_point.coordinates == (0.0, 0.0, 940.0)
    assert back.units.units == ("te", "mm", "s")
    assert [a.label for a in back.assemblies] == [10, 11]
    assert back.assembly(11).set_parts == [21]
    child = back.assembly(10).children[0]
    assert (child.child, child.node_a, child.dofs) == (11, 20589, 123)


def test_everything_added_lands_inside_the_frame() -> None:
    deck = _empty_deck()
    dummy = deck.add_primer_dummy(1)
    dummy.add_assembly(10)
    dummy.set_units("te", "mm", "s")                      # after the frame exists
    dummy.set_h_point((1.0, 2.0, 3.0))
    dummy.add_assembly(11)

    names = [kw.name for kw in deck.keywords]
    frame = names[names.index("*DUMMY_START"):]
    assert frame[0] == "*DUMMY_START" and frame[-1] == "*DUMMY_END"
    # the head cards lead, the assemblies follow, and nothing escaped the frame
    assert frame == ["*DUMMY_START", "*H_POINT", "*UNITS",
                     "*ASSEMBLY", "*ASSEMBLY", "*DUMMY_END"]


def test_a_tree_reaches_the_master_include() -> None:
    deck = _empty_deck()
    dummy = deck.add_primer_dummy(1)
    dummy.add_assembly(10)
    master = deck.includes.master
    assert [kw.name for kw in master.keywords if kw.name.startswith(("*DUMMY", "*ASSEM"))] \
        == ["*DUMMY_START", "*ASSEMBLY", "*DUMMY_END"]


def test_labels_are_unique_where_the_manual_says_they_are() -> None:
    deck = _empty_deck()
    one = deck.add_primer_dummy(1)
    one.add_assembly(10)
    with pytest.raises(ValueError, match="already has an assembly 10"):
        one.add_assembly(10)

    tree = deck.get_primer_treefile()
    with pytest.raises(ValueError, match="already has a dummy 1"):
        tree.add_dummy(1)

    # ...but two dummies may each hold the same assembly label
    two = tree.add_dummy(2, "Second")
    assert two.add_assembly(10, "also ten").getID() == 10


def test_removing_an_assembly_unhooks_every_hinge_that_named_it() -> None:
    deck = _empty_deck()
    dummy = deck.add_primer_dummy(1)
    for label in (10, 11, 12):
        dummy.add_assembly(label)
    tree = deck.get_primer_treefile()
    tree.getAssembly(10).add_child(child=12, node1=500, dofs=123)
    tree.getAssembly(11).add_child(child=12, node1=501, dofs=13)

    assert dummy.remove_assembly(12) == []                # no points named it
    assert dummy.assembly(12) is None
    assert [c.child for c in dummy.assembly(10).children] == []
    assert [c.child for c in dummy.assembly(11).children] == []
    assert "*ASSEMBLY" in [kw.name for kw in deck.keywords]   # the other two remain
    assert len(dummy.assemblies) == 2

    with pytest.raises(KeyError, match="no assembly 99"):
        dummy.remove_assembly(99)


def test_removing_an_assembly_reports_the_points_that_named_it() -> None:
    src = ("*KEYWORD\n*END\n*DUMMY_START\n         1D\n"
           "*ASSEMBLY\n        10Pelvis\n"
           "*POINT_LOCATION\nhip target\n"
           f"{10:10d}{1.5:10.1f}{2.5:10.1f}{3.5:10.1f}{7:10d}\n"
           "*DUMMY_END\n")
    deck = DynaParser.read_string(src)
    dummy = deck.get_primer_treefile().dummy(1)

    orphaned = dummy.remove_assembly(10)
    # the point is handed back, not deleted: it is the user's, and it is still
    # in the deck for them to re-attach or remove
    assert [p.title for p in orphaned] == ["hip target"]
    assert "*POINT_LOCATION" in [kw.name for kw in deck.keywords]


def test_a_whole_dummy_can_be_removed() -> None:
    deck = _empty_deck()
    deck.add_primer_dummy(1).add_assembly(10)
    deck.get_primer_treefile().add_dummy(2).add_assembly(20)

    tree = deck.get_primer_treefile()
    tree.remove_dummy(1)
    assert [d.label for d in tree.dummies] == [2]
    assert [kw.name for kw in deck.keywords if kw.name.startswith(("*DUMMY", "*ASSEM"))] \
        == ["*DUMMY_START", "*ASSEMBLY", "*DUMMY_END"]
    assert deck.get_primer_treefile().dummy(1) is None
    with pytest.raises(KeyError, match="no dummy 1"):
        tree.remove_dummy(1)


def test_the_head_cards_are_set_or_created_as_needed() -> None:
    deck = _empty_deck()
    dummy = deck.add_primer_dummy(1)
    first = dummy.set_h_point((1.0, 2.0, 3.0))
    again = dummy.set_h_point((4.0, 5.0, 6.0), root=10)
    assert first is again                                 # updated, not duplicated
    assert again.coordinates == (4.0, 5.0, 6.0) and again.root_assembly == 10
    assert [kw.name for kw in deck.keywords].count("*H_POINT") == 1

    dummy.set_units("kg", "mm", "ms")
    assert dummy.units.units == ("kg", "mm", "ms")
    dummy.set_units("te", "mm", "s")
    assert dummy.units.units == ("te", "mm", "s")
    assert [kw.name for kw in deck.keywords].count("*UNITS") == 1


def test_a_hinge_can_be_re_coded_without_touching_its_other_fields() -> None:
    deck = _empty_deck()
    dummy = deck.add_primer_dummy(1)
    parent = dummy.add_assembly(10)
    dummy.add_assembly(11)
    parent.add_child(child=11, jstf=9, node1=500, node2=501, dofs=123)

    parent.set_child(11, dofs=13)
    row = parent._children[0]
    assert (row._child, row._jstf, row._node1, row._node2, row._dofs) == (11, 9, 500, 501, 13)

    parent.set_child(11, soft=(-30.0, 30.0, 0.0, 0.0, -5.0, 5.0), jstf=None)
    row = parent._children[0]
    assert row._jstf is None and row._soft == (-30.0, 30.0, 0.0, 0.0, -5.0, 5.0)
    assert row._node1 == 500                              # untouched throughout

    with pytest.raises(KeyError, match="no child 99"):
        parent.set_child(99, dofs=1)
    assert parent.remove_child(99) is None
    assert parent.remove_child(11)._child == 11
    assert parent._children == []


def test_editing_an_assembly_keeps_what_the_card_carries_beside_it() -> None:
    """The rule the tree editor's dialogs have to keep: set the fields you own on
    the card that is already there. A PRIMER assembly holds contact rows and
    LS-DYNA positioning nodes no editor of ours shows, and building a replacement
    card out of a dialog drops them silently.
    """
    src = (
        "*KEYWORD\n*END\n"
        "*DUMMY_START\n         5Legs\n"
        "*AXES\n         3\n"
        "*ASSEMBLY\n         5Legs\n"
        "         1         2         1         1         1         4         1         1\n"
        "        30\n"
        "        41        42\n"
        "        50\n"
        "       100         0       1.0         1\n"
        "         7         9       500       123       501         1\n"
        "     -10.0      10.0     -20.0      20.0     -30.0      30.0\n"
        "      9001      9002      9003\n"
        "*DUMMY_END\n")
    before = DynaParser.read_string(src).write_string()

    deck = DynaParser.read_string(src)
    assembly = deck.get_primer_treefile().getAssembly(5)
    assembly._title = "Legs, renamed"                     # the one field we change

    after = deck.write_string()
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines(), strict=True)
               if a != b]
    assert len(changed) == 1 and "Legs, renamed" in changed[0][1]

    # and the rest is still there to be read back
    kept = DynaParser.read_string(after).get_primer_treefile().dummy(5)
    card = kept.assembly(5)
    assert len(card.contacts) == 1 and card.contacts[0].part_set == 100
    assert card.dyna_pos_nodes == [9001, 9002, 9003]
    assert card.locked == 1 and card.csys == 4
    assert kept.axes.csys == 3


def test_editing_needs_a_deck_behind_it() -> None:
    from HBMToolbox.DynaParser.model.primer import PrimerDummy, PrimerTreeFile

    loose = PrimerDummy([])
    with pytest.raises(ValueError, match="not attached to a deck"):
        loose.add_assembly(1)
    with pytest.raises(ValueError, match="not attached to a deck"):
        PrimerTreeFile([]).add_dummy(1)


def test_renumbering_an_assembly_takes_everything_that_names_it_along() -> None:
    src = ("*KEYWORD\n*END\n*DUMMY_START\n         1D\n"
           f"*H_POINT\n{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}{10:10d}\n"
           "*ASSEMBLY\n        10Pelvis\n"
           f"{0:10d}{0:10d}{1:10d}\n{11:10d}{0:10d}{500:10d}{123:10d}\n"
           "*ASSEMBLY\n        11Femur\n"
           "*POINT_NODE\nhip\n"
           f"{11:10d}{20589:10d}{7:10d}\n"
           "*DUMMY_END\n")
    dummy = DynaParser.read_string(src).get_primer_treefile().dummy(1)

    dummy.relabel_assembly(11, 42)
    assert dummy.assembly(11) is None and dummy.assembly(42) is not None
    assert [c.child for c in dummy.assembly(10).children] == [42]   # the hinge follows
    assert dummy.points[0].assembly_id == 42                        # the point follows

    dummy.relabel_assembly(10, 7)
    assert dummy.h_point.root_assembly == 7                         # and the root

    dummy.relabel_assembly(7, 7)                                    # a no-op is fine
    assert dummy.assembly(7) is not None
    with pytest.raises(ValueError, match="already has an assembly 42"):
        dummy.relabel_assembly(7, 42)
    with pytest.raises(KeyError, match="no assembly 99"):
        dummy.relabel_assembly(99, 100)


def test_a_tree_goes_into_the_include_it_is_told_to(tmp_path) -> None:
    """A frame is read as one thing, so it goes into one file -- and everything
    added to it follows, rather than landing wherever the caller happens to be."""
    (tmp_path / "parts.k").write_text("*PART\nblock\n         1         1         1\n")
    master = tmp_path / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE\nparts.k\n*END\n")
    deck = DynaParser.read(master)
    parts = next(inc for inc in deck.includes if not inc.is_master)

    dummy = deck.add_primer_dummy(1, "In the include", include=parts)
    assert dummy.include is parts
    dummy.set_units("te", "mm", "s")
    dummy.add_assembly(10, "Pelvis")

    # every card of the frame is in that one file, and none of them in the master
    names = [kw.name for kw in parts.keywords]
    assert names == ["*PART", "*DUMMY_START", "*UNITS", "*ASSEMBLY", "*DUMMY_END"]
    assert not any(kw.name.startswith(("*DUMMY", "*ASSEM", "*UNITS"))
                   for kw in deck.includes.master.keywords)
    assert all(kw.source_include is parts
               for kw in parts.keywords if kw.name != "*PART")

    # A structured export puts them in that file and not in the master -- and at
    # the *end* of it, after the solver keywords, which is how a post-*END keyword
    # rides along in an include. Their export rank already does that for the deck
    # as a whole; this is the same sort inside one file.
    out = tmp_path / "out"
    deck.write_structured(out)
    written = (out / "parts.k").read_text()
    assert "*DUMMY_START" not in (out / "main.k").read_text()
    assert written.index("*PART") < written.index("*DUMMY_START")
    assert written.rstrip().endswith("*DUMMY_END")


def test_without_being_told_a_tree_goes_where_primer_puts_it(tmp_path) -> None:
    (tmp_path / "parts.k").write_text("*PART\nblock\n         1         1         1\n")
    master = tmp_path / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE\nparts.k\n*END\n")
    deck = DynaParser.read(master)
    assert deck.add_primer_dummy(1).include is deck.includes.master


def test_a_frame_can_adopt_cards_from_elsewhere() -> None:
    """What an import is made of: the cards of another deck's tree, taken into a
    frame of this one."""
    other = DynaParser.read_string(
        "*KEYWORD\n*END\n*DUMMY_START\n         1Other\n"
        f"*H_POINT\n{1.0:10.1f}{2.0:10.1f}{3.0:10.1f}\n"
        "*ASSEMBLY\n        10Pelvis\n*DUMMY_END\n")
    source = other.get_primer_treefile().dummy(1)

    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    dummy = deck.add_primer_dummy(7, "Imported")
    for keyword in source.keywords:
        if keyword.name not in ("*DUMMY_START", "*DUMMY_END"):
            dummy.adopt(keyword)

    assert [kw.name for kw in dummy.keywords] == [
        "*DUMMY_START", "*H_POINT", "*ASSEMBLY", "*DUMMY_END"]
    assert dummy.h_point.coordinates == (1.0, 2.0, 3.0)
    assert dummy.assembly(10).title == "Pelvis"
    text = deck.write_string()
    assert DynaParser.read_string(text).write_string() == text


# -- the tree follows the model ---------------------------------------------

import warnings  # noqa: E402

import numpy as np  # noqa: E402
from HBMToolbox.DynaParser.model.primer import move_tree  # noqa: E402
from HBMToolbox.Tools.orientation import orient, rotation, translation  # noqa: E402
from HBMToolbox.Tools.units import convert_deck  # noqa: E402

_Z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _moving_deck(cosines: bool = False, verbatim: bool = False) -> DynaParser.Deck:
    h = "*H_POINT\n       100.0     200.0     300.0\n"
    if cosines:
        h += "".join("".join(f"{v:20.10f}" for v in row) + "\n" for row in _TURNED)
    if verbatim:
        pos = "*POSITION\nmade up\nnot a number\n"
    else:
        pos = (_position("Reference", (1, (10.0, 20.0, 30.0), _IDENTITY))
               + _position("Seated", (1, (11.0, 22.0, 33.0), _TURNED)))
    return DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1          1000.0             0.0             0.0\n"
        "*END\n*DUMMY_START\n         1Dummy\n" + h
        + "*POINT_LOCATION\nhip\n         1       1.5       2.5       3.5         7\n"
        + pos + "*DUMMY_END\n")


def _tree(deck):
    kws = {type(k).__name__: k for k in deck.keywords}
    return (kws["HPointKeyword"], kws["PointLocationKeyword"],
            [k for k in deck.keywords if type(k).__name__ == "PositionKeyword"])


def test_translation_moves_points_and_keeps_cosines() -> None:
    deck = _moving_deck(cosines=True)
    deck.translate([1.0, 2.0, 3.0])
    h, loc, (ref, seated) = _tree(deck)
    assert h.coordinates == (101.0, 202.0, 303.0) and h.cosines == list(_TURNED)
    assert (loc.px, loc.py, loc.pz) == (2.5, 4.5, 6.5)
    assert ref.positions[0].centroid == (11.0, 22.0, 33.0)
    assert seated.positions[0].cosines == list(_TURNED)


def test_rotation_turns_points_and_cosines() -> None:
    deck = _moving_deck()
    deck.rotate(matrix=_Z90)
    h, loc, (ref, seated) = _tree(deck)
    assert np.allclose(h.coordinates, (-200.0, 100.0, 300.0))
    assert np.allclose(h.cosines, _Z90.T)                 # unit rows @ Q.T
    assert np.allclose((loc.px, loc.py, loc.pz), (-2.5, 1.5, 3.5))
    assert np.allclose(ref.positions[0].centroid, (-20.0, 10.0, 30.0))
    assert np.allclose(ref.positions[0].cosines, _Z90.T)
    assert np.allclose(seated.positions[0].cosines, np.array(_TURNED) @ _Z90.T)


def test_rotation_about_a_centre_uses_the_whole_affine() -> None:
    deck = _moving_deck()
    deck.rotate(matrix=_Z90, center=(10.0, 0.0, 0.0))
    h, *_ = _tree(deck)
    expect = _Z90 @ (np.array([100.0, 200, 300]) - [10, 0, 0]) + [10, 0, 0]
    assert np.allclose(h.coordinates, expect)


def test_uniform_scale_leaves_cosines() -> None:
    deck = _moving_deck(cosines=True)
    deck.scale(2.0)
    h, loc, (ref, seated) = _tree(deck)
    assert h.coordinates == (200.0, 400.0, 600.0) and h.cosines == list(_TURNED)
    assert seated.positions[0].cosines == list(_TURNED)
    assert ref.positions[0].centroid == (20.0, 40.0, 60.0)


def test_mirror_reflects_points_and_keeps_positions_proper() -> None:
    deck = _moving_deck(cosines=True)
    deck.mirror("y", plane=1.0)
    h, loc, (ref, seated) = _tree(deck)
    assert np.allclose(h.coordinates, (100.0, -198.0, 300.0))
    q = np.diag([1.0, -1.0, 1.0])
    assert np.allclose(h.cosines, np.array(_TURNED) @ q.T)
    assert np.isclose(loc.py, -0.5)
    rows = np.array(seated.positions[0].cosines)
    assert np.allclose(rows, q @ np.array(_TURNED) @ q.T)
    assert np.isclose(np.linalg.det(rows), 1.0)           # still a proper rotation


def test_nonuniform_scale_moves_points_and_warns_about_cosines() -> None:
    deck = _moving_deck(cosines=True)
    with pytest.warns(UserWarning, match="direction cosines were left"):
        deck.scale([1.0, 2.0, 1.0])
    h, loc, (ref, seated) = _tree(deck)
    assert h.coordinates == (100.0, 400.0, 300.0) and h.cosines == list(_TURNED)
    assert seated.positions[0].cosines == list(_TURNED)
    assert ref.positions[0].centroid == (10.0, 40.0, 30.0)


def test_node_ids_given_leaves_the_tree() -> None:
    deck = _moving_deck(cosines=True)
    before = deck.write_string()
    deck.translate([5.0, 0.0, 0.0], node_ids=[1])
    deck.rotate(matrix=_Z90, node_ids=[1])
    deck.scale(2.0, node_ids=[1])
    deck.transform(np.eye(4), node_ids=[1])
    deck.mirror("x", node_ids=[1])
    assert deck.write_string().split("*END", 1)[1] == before.split("*END", 1)[1]


def test_mirror_keep_original_leaves_the_tree() -> None:
    deck = _moving_deck(cosines=True)
    before = deck.write_string().split("*END", 1)[1]
    deck.mirror("x", keep_original=True, id_offset=10)
    assert deck.write_string().split("*END", 1)[1] == before


def test_h_cosines_become_none_on_return_to_unit() -> None:
    deck = _moving_deck(cosines=True)
    h, *_ = _tree(deck)
    inverse = np.array(_TURNED).T          # rows @ Q.T == identity for Q = rows
    deck.rotate(matrix=np.array(_TURNED))
    assert h.cosines is None
    assert "-1.0" not in deck.write_string().split("*H_POINT")[1].split("*POINT")[0]
    del inverse


@pytest.mark.parametrize("reflect", [False, True])
def test_retrieving_a_position_in_the_moved_model_matches(reflect) -> None:
    def retrieve(ref, stored, x):
        # rows are the assembly's axes in model coordinates
        r_ref, r_s = np.array(ref.cosines), np.array(stored.cosines)
        return r_s.T @ r_ref @ (x - np.array(ref.centroid)) + np.array(stored.centroid)

    deck = _moving_deck()
    x = np.array([14.0, -3.0, 8.0])
    ref0, st0 = (kw.positions[0] for kw in _tree(deck)[2])
    was = retrieve(ref0, st0, x)
    if reflect:
        deck.mirror("y", plane=2.0)
        linear, shift = np.diag([1.0, -1.0, 1.0]), np.array([0.0, 4.0, 0.0])
    else:
        deck.rotate(matrix=_Z90, center=(3.0, 4.0, 5.0))
        linear, shift = _Z90, np.array([3.0, 4.0, 5.0]) - _Z90 @ [3.0, 4.0, 5.0]
    ref1, st1 = (kw.positions[0] for kw in _tree(deck)[2])
    assert np.allclose(retrieve(ref1, st1, linear @ x + shift), linear @ was + shift)


def test_verbatim_position_warns_and_stays() -> None:
    deck = _moving_deck(verbatim=True)
    with pytest.warns(UserWarning, match="could not be modelled"):
        deck.translate([1.0, 0.0, 0.0])
    h, loc, (pos,) = _tree(deck)
    assert pos.verbatim and h.hx == 101.0


def test_no_tree_is_a_no_op() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             1.0             0.0             0.0\n*END\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deck.rotate(matrix=_Z90)
        deck.scale([1.0, 2.0, 3.0])
    assert move_tree(deck, np.eye(3)).cards == 0


def test_moved_values_survive_a_write_read_round_trip() -> None:
    deck = _moving_deck(cosines=True)
    deck.translate([1.0, 2.0, 3.0])
    again = DynaParser.read_string(deck.write_string())
    h, loc, (ref, seated) = _tree(again)
    assert h.coordinates == (101.0, 202.0, 303.0) and h.cosines == list(_TURNED)
    assert ref.positions[0].centroid == (11.0, 22.0, 33.0)
    assert (loc.px, loc.py, loc.pz) == (2.5, 4.5, 6.5)


def test_orient_with_systems_moves_the_tree_and_restores_it() -> None:
    deck = _moving_deck(cosines=True)
    before = deck.write_string()
    report = orient(deck, rotation((0, 0, 90)), [1], systems=True)
    h, loc, (ref, seated) = _tree(deck)
    assert report.tree_cards == 4 and "PRIMER tree" in report.summary()
    assert np.allclose(h.coordinates, (-200.0, 100.0, 300.0))
    assert np.allclose(ref.positions[0].centroid, (-20.0, 10.0, 30.0))
    assert report.undo()
    assert deck.write_string() == before


def test_orient_without_systems_leaves_the_tree() -> None:
    deck = _moving_deck(cosines=True)
    before = deck.write_string().split("*END", 1)[1]
    report = orient(deck, translation((5, 0, 0)), [1])
    assert report.tree_cards == 0 and "PRIMER tree" not in report.summary()
    assert deck.write_string().split("*END", 1)[1] == before


def test_unit_conversion_scales_the_tree_lengths() -> None:
    deck = _moving_deck(cosines=True)
    report = convert_deck(deck, "kg-mm-ms", "kg-m-s")
    h, loc, (ref, seated) = _tree(deck)
    assert np.allclose(h.coordinates, (0.1, 0.2, 0.3)) and h.cosines == list(_TURNED)
    assert np.allclose((loc.px, loc.py, loc.pz), (0.0015, 0.0025, 0.0035))
    assert np.allclose(ref.positions[0].centroid, (0.01, 0.02, 0.03))
    assert seated.positions[0].cosines == list(_TURNED)
    assert report.keywords["*H_POINT"] == 1 and report.keywords["*POSITION"] == 2
    assert report.complete


def test_unit_conversion_with_a_verbatim_position_is_incomplete() -> None:
    deck = _moving_deck(verbatim=True)
    report = convert_deck(deck, "kg-mm-ms", "kg-m-s")
    assert not report.complete


# -- a blank title line is a title, not nothing ------------------------------

_NODE_ROW = "         1        10         7"
_LOC_ROW = "         1       1.5       2.5       3.5         7"


def _framed(*cards: str) -> str:
    return "*KEYWORD\n*END\n*DUMMY_START\n         7P\n" + "".join(cards) + "*DUMMY_END\n"


def _first(deck, name):
    return next(k for k in deck.keywords if k.name == name)


@pytest.mark.parametrize("body", [
    "\n" + _NODE_ROW + "\n",
    "$ about\n\n" + _NODE_ROW + "\n",
    "\n$ between\n" + _NODE_ROW + "\n",
])
def test_a_blank_titled_point_node_round_trips(body) -> None:
    deck = DynaParser.read_string(_framed("*POINT_NODE\n" + body))
    kw = _first(deck, "*POINT_NODE")
    assert (kw.title, kw.assembly_id, kw.node_id, kw.dofs) == ("", 1, 10, 7)
    again = DynaParser.read_string(deck.write_string())
    kw = _first(again, "*POINT_NODE")
    assert (kw.title, kw.assembly_id, kw.node_id, kw.dofs) == ("", 1, 10, 7)
    assert again.write_string() == deck.write_string()


def test_a_blank_titled_point_location_round_trips() -> None:
    deck = DynaParser.read_string(_framed("*POINT_LOCATION\n\n" + _LOC_ROW + "\n"))
    kw = _first(deck, "*POINT_LOCATION")
    assert (kw.title, kw.assembly_id, kw.px, kw.dofs) == ("", 1, 1.5, 7)
    again = DynaParser.read_string(deck.write_string())
    kw = _first(again, "*POINT_LOCATION")
    assert (kw.title, kw.assembly_id, kw.pz, kw.dofs) == ("", 1, 3.5, 7)


def test_a_constructed_point_with_an_empty_title_survives_its_write() -> None:
    from HBMToolbox.DynaParser.keywords.primer import PointLocationKeyword, PointNodeKeyword

    node = PointNodeKeyword("*POINT_NODE", title="", assembly_id=2, node_id=30, dofs=3)
    loc = PointLocationKeyword("*POINT_LOCATION", title="", assembly_id=2, px=1.0,
                               py=2.0, pz=3.0, dofs=3)
    for kw in (node, loc):
        text = "\n".join(kw.write()) + "\n"
        back = DynaParser.read_string(_framed(text))
        got = _first(back, kw.name)
        assert got.title == "" and got.assembly_id == 2 and got.dofs == 3
    assert _first(DynaParser.read_string(_framed("\n".join(node.write()) + "\n")),
                  "*POINT_NODE").node_id == 30


def test_a_title_that_looks_like_a_number_stays_a_title() -> None:
    deck = DynaParser.read_string(_framed("*POINT_NODE\n123\n" + _NODE_ROW + "\n"))
    kw = _first(deck, "*POINT_NODE")
    assert (kw.title, kw.assembly_id, kw.node_id) == ("123", 1, 10)
    alone = _first(DynaParser.read_string(_framed("*POINT_NODE\nhip\n")), "*POINT_NODE")
    assert alone.title == "hip" and alone.assembly_id is None


def test_a_blank_titled_position_keeps_its_assemblies() -> None:
    from HBMToolbox.DynaParser.keywords.primer import AssemblyPosition, PositionKeyword

    src = _framed(_position("", (1, (10.0, 20.0, 30.0), _TURNED)))
    deck = DynaParser.read_string(src)
    kw = _first(deck, "*POSITION")
    assert not kw.verbatim and kw.title == ""
    assert kw.positions[0].centroid == (10.0, 20.0, 30.0)
    assert kw.positions[0].cosines == list(_TURNED)
    again = DynaParser.read_string(deck.write_string())
    assert _first(again, "*POSITION").positions[0].cosines == list(_TURNED)
    assert again.write_string() == deck.write_string()

    built = PositionKeyword("*POSITION", "", [AssemblyPosition(1)])
    back = _first(DynaParser.read_string(_framed("\n".join(built.write()) + "\n")),
                  "*POSITION")
    assert not back.verbatim and [p.label for p in back.positions] == [1]


def test_comments_around_a_blank_position_title_are_ignored() -> None:
    plain = _position("", (1, (1.0, 2.0, 3.0), _IDENTITY))
    for src in (plain.replace("*POSITION\n", "*POSITION\n$ note\n", 1),
                plain.replace("*POSITION\n\n", "*POSITION\n\n$ note\n", 1)):
        kw = _first(DynaParser.read_string(_framed(src)), "*POSITION")
        assert not kw.verbatim and kw.title == "" and kw.positions[0].label == 1


def test_a_titled_position_with_a_stray_blank_line_still_has_its_title() -> None:
    src = _position("Seated", (1, (1.0, 2.0, 3.0), _IDENTITY)).replace(
        "Seated\n", "Seated\n\n", 1)
    kw = _first(DynaParser.read_string(_framed(src)), "*POSITION")
    assert kw.title == "Seated" and len(kw.positions) == 1


def test_a_blank_titled_position_follows_the_tree_moves() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1          1000.0             0.0             0.0\n*END\n"
        "*DUMMY_START\n         1D\n" + _position("", (1, (10.0, 20.0, 30.0), _IDENTITY))
        + "*DUMMY_END\n")
    deck.translate([1.0, 0.0, 0.0])
    kw = _first(deck, "*POSITION")
    assert kw.positions[0].centroid == (11.0, 20.0, 30.0)
    report = convert_deck(deck, "kg-mm-ms", "kg-m-s")
    assert np.allclose(kw.positions[0].centroid, (0.011, 0.02, 0.03)) and report.complete


# -- dyna_pos_nodes: three nodes, or one node set when bit 8 is set -----------

def _assembly_deck(flag: int, nodes=(7,)):
    ids_text = "".join(f"{n:10d}" for n in nodes)
    return DynaParser.read_string(
        "*KEYWORD\n*NODE\n       7             0.0             0.0             0.0\n"
        "*SET_NODE_LIST\n         7\n         7\n*END\n*DUMMY_START\n         1D\n"
        "*ASSEMBLY\n         1Neck\n" + "         0" * 7
        + f"{flag:10d}\n{ids_text}\n*DUMMY_END\n")


def _asm(deck):
    return next(k for k in deck.keywords if k.name == "*ASSEMBLY")


@pytest.mark.parametrize("flag, as_set", [(1, False), (3, False), (9, True), (8, True),
                                          (25, True)])
def test_dyna_pos_bit_8_decides_nodes_or_node_set(flag, as_set) -> None:
    deck = _assembly_deck(flag)
    asm = _asm(deck)
    assert asm.dyna_pos == flag and asm.dyna_pos_nodes == [7]
    assert asm.dyna_pos_is_node_set is as_set
    deck.renumber_references("node", 7, 77)
    assert asm.dyna_pos_nodes == ([7] if as_set else [77])
    deck.renumber_references("node_set", 7, 70)
    assert asm.dyna_pos_nodes == ([70] if as_set else [77])


def test_dyna_pos_nodes_offset_by_kind() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = _assembly_deck(9)
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.NODE])
    assert _asm(deck).dyna_pos_nodes == [7]
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.NODE_SET])
    assert _asm(deck).dyna_pos_nodes == [107]
    plain = _assembly_deck(1, nodes=(7, 8, 9))
    ids.remap_ids(plain.keywords, ids.offset(100), kinds=[ids.NODE])
    assert _asm(plain).dyna_pos_nodes == [107, 108, 109]


def test_dyna_pos_card_is_written_even_without_nodes() -> None:
    from HBMToolbox.DynaParser.keywords.primer import AssemblyKeyword

    asm = AssemblyKeyword("*ASSEMBLY", 1, "Neck")
    assert len(asm.write()) == 3                       # dyna_pos 0: no card
    asm.dyna_pos = 1
    lines = asm.write()
    assert lines[-1] == "         0"                   # read whenever dyna_pos != 0
    back = AssemblyKeyword.from_block(lines[0], lines[0], lines[1:])
    assert back.dyna_pos == 1 and back.dyna_pos_nodes == []
    deck = _assembly_deck(1, nodes=(0, 0, 0))
    assert _asm(deck).dyna_pos_nodes == []


def test_a_node_set_named_only_by_dyna_pos_is_found_as_a_reference() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = _assembly_deck(9)
    asm = _asm(deck)
    def kinds():
        return [r.kind for r in ids.refs_for(asm) if getattr(r, "name", "") == "dyna_pos_nodes"]

    assert kinds() == ["node_set"]
    asm.dyna_pos = 1
    assert kinds() == ["node"]


# -- one card parser: columns where the line is in columns -------------------

from HBMToolbox.DynaParser.keywords.primer import _fields  # noqa: E402

_FIELD_CASES = [
    # (line, count, width, text, expected)
    ("         1         2         3", 3, 10, False, ["1", "2", "3"]),            # fixed
    ("         1                   3", 3, 10, False, ["1", None, "3"]),         # blank
    ("-1234.5678-2345.6789-3456.7891", 3, 10, False,
     ["-1234.5678", "-2345.6789", "-3456.7891"]),                              # packed
    ("12345678901234567890", None, 10, False, ["1234567890", "1234567890"]),
    ("1 2 3", 3, 10, False, ["1", "2", "3"]),                                  # free
    ("1 2", 4, 10, False, ["1", "2", None, None]),                             # padded
    ("1,,3", 3, 10, False, ["1", None, "3"]),                                  # comma
    (" 1 , 2 ,", 3, 10, False, ["1", "2", None]),
    ("         1         2$ a comment", 2, 10, False, ["1", "2"]),             # inline
    # the manual's own examples: not on 10-column boundaries, so free form
    ("         3          0           5", 3, 10, False, ["3", "0", "5"]),
    ("       0.0        0.0        0.0", 3, 10, False, ["0.0", "0.0", "0.0"]),
    ("         7", 3, 10, False, ["7", None, None]),                            # right-justified
    ("7", 3, 10, False, ["7", None, None]),                                    # left-justified
    ("1.5 2.5 3.5", 3, 10, False, ["1.5", "2.5", "3.5"]),                      # left-justified
    ("                 1.0                 2.0", 2, 20, False, ["1.0", "2.0"]),
    ("", 2, 10, False, [None, None]),
    ("        te        mm         s", 3, 10, True, ["te", "mm", "s"]),
    ("                  mm         s", 3, 10, True, [None, "mm", "s"]),
    ("te mm s", 3, 10, True, ["te", "mm", "s"]),
    ("te        mm         s", 3, 10, True, ["te", "mm", "s"]),
]


@pytest.mark.parametrize("line, count, width, text, expected", _FIELD_CASES)
def test_fields_reads_columns_only_where_the_line_is_in_columns(
        line, count, width, text, expected) -> None:
    assert _fields(line, count, width, text) == expected


def _roundtrip(body: str):
    """Read ``body`` inside a dummy, write, read again; both decks."""
    first = DynaParser.read_string(_framed(body))
    second = DynaParser.read_string(first.write_string())
    return first, second


def _same(first, second, name, *attrs):
    a, b = _first(first, name), _first(second, name)
    for attr in attrs:
        assert getattr(a, attr) == getattr(b, attr), attr
    return a


def _c(*values, w=10):
    return "".join(f"{v:>{w}}" if v is not None else " " * w for v in values) + "\n"


@pytest.mark.parametrize("card, expect", [
    ("-1234.5678-2345.6789-3456.7891\n",
     dict(hx=-1234.5678, hy=-2345.6789, hz=-3456.7891, root_assembly=None, angles=None)),
    (_c("1.0", "2.0", "3.0", None, "10.0", "20.0", "30.0"),
     dict(hx=1.0, hy=2.0, hz=3.0, root_assembly=None, angles=(10.0, 20.0, 30.0))),
    (_c("1.0", None, "3.0"), dict(hx=1.0, hy=0.0, hz=3.0)),
    (_c("1.0", "2.0", "3.0", "4", "10.0", "20.0"),
     dict(root_assembly=4, angles=(10.0, 20.0, 0.0))),
    ("1.0, 2.0, 3.0 , 4,,5.0\n", dict(root_assembly=4, angles=(0.0, 5.0, 0.0))),
])
def test_h_point_fields(card, expect) -> None:
    first, second = _roundtrip("*H_POINT\n" + card)
    kw = _same(first, second, "*H_POINT", "hx", "hy", "hz", "root_assembly", "angles")
    for key, value in expect.items():
        assert getattr(kw, key) == (pytest.approx(value) if isinstance(value, float)
                                    else value), key


def test_h_point_with_one_or_two_cosine_rows_warns() -> None:
    row = _c("1.0", "0.0", "0.0", w=20)
    with pytest.warns(UserWarning, match="direction cosines"):
        deck = DynaParser.read_string(_framed("*H_POINT\n" + _c("1", "2", "3") + row + row))
    assert _first(deck, "*H_POINT").cosines is None


def test_units_with_a_blank_name() -> None:
    first, second = _roundtrip("*UNITS\n" + _c(None, "mm", "s"))
    kw = _same(first, second, "*UNITS", "mass", "length", "time")
    assert kw.units == ("", "mm", "s")


def test_dyna_position_with_a_blank_node() -> None:
    first, second = _roundtrip("*DYNA_POSITION\n" + _c(None, "20589"))
    assert _same(first, second, "*DYNA_POSITION", "node1", "node2").nodes == (None, 20589)
    assert _first(DynaParser.read_string(_framed("*AXES\n")), "*AXES").csys is None


def test_empty_axes_and_dyna_position_write_no_blank_row() -> None:
    from HBMToolbox.DynaParser.keywords.primer import AxesKeyword, DynaPositionKeyword

    assert AxesKeyword("*AXES").write() == ["*AXES"]
    assert DynaPositionKeyword("*DYNA_POSITION").write() == ["*DYNA_POSITION"]
    assert AxesKeyword("*AXES", 0).write() == ["*AXES", _c("0").rstrip("\n")]


def _assembly(counts, *rows) -> str:
    return "*ASSEMBLY\n         1Part\n" + counts + "".join(rows)


def test_assembly_child_rows_with_blank_fields() -> None:
    body = _assembly(_c(None, None, 4, None),
                     _c("2", None, "20589", "123"),                    # blank jstf
                     _c("9", "5", None, "123"),                        # blank node_a
                     _c("10", None, "3", "123", None, "1"),            # blank node_b, soft
                     _c(None, None, "-10", "10"),                      # blank soft angles
                     _c("11", None, None, None))
    first, second = _roundtrip(body)
    a = _same(first, second, "*ASSEMBLY", "children")
    rows = a.children
    assert (rows[0].child, rows[0].jstf, rows[0].node_a, rows[0].dofs) == (2, None, 20589, 123)
    assert (rows[1].jstf, rows[1].node_a) == (5, None)
    assert rows[2].node_b is None and rows[2].soft == (0.0, 0.0, -10.0, 10.0, 0.0, 0.0)
    assert (rows[3].child, rows[3].jstf, rows[3].node_a, rows[3].dofs) == (11, None, None, None)
    assert len(rows) == 4


def test_assembly_contact_rows_and_header_blanks() -> None:
    body = _assembly(_c(None, None, None, None, None, None, 2),
                     _c("7", None, "1.5", "1"), _c(None, "3"))
    first, second = _roundtrip(body)
    a = _same(first, second, "*ASSEMBLY", "contacts")
    assert (a.contacts[0].part_set, a.contacts[0].box, a.contacts[0].tk_factor,
            a.contacts[0].active) == (7, None, 1.5, 1)
    assert (a.contacts[1].part_set, a.contacts[1].box) == (None, 3)


def test_assembly_ids_may_be_packed_and_counts_may_be_blank() -> None:
    body = _assembly(_c("2", "2"), "12345678901234567890\n", _c("5", "6"))
    first, second = _roundtrip(body)
    a = _same(first, second, "*ASSEMBLY", "set_parts", "parts")
    assert a.set_parts == [1234567890, 1234567890] and a.parts == [5, 6]
    blank = _first(DynaParser.read_string(_framed(_assembly(_c(None, 1, 0) + _c("9")))),
                   "*ASSEMBLY")
    assert blank.parts == [9] and blank.set_parts == []


def test_a_wholly_blank_child_row_survives_as_a_zero() -> None:
    from HBMToolbox.DynaParser.keywords.primer import AssemblyChild, AssemblyKeyword

    a = AssemblyKeyword("*ASSEMBLY", 1, "x")
    a.children.append(AssemblyChild())
    back = _first(DynaParser.read_string(_framed("\n".join(a.write()) + "\n")), "*ASSEMBLY")
    assert len(back.children) == 1


def test_assembly_counts_above_the_rows_warn() -> None:
    with pytest.warns(UserWarning, match="announced"):
        deck = DynaParser.read_string(_framed(_assembly(_c(3), _c("1", "2"))))
    assert _first(deck, "*ASSEMBLY").set_parts == [1, 2]
    with pytest.warns(UserWarning, match="child rows announced"):
        DynaParser.read_string(_framed(_assembly(_c(None, None, 2), _c("1"))))


def test_assembly_with_an_unparseable_value_still_raises() -> None:
    with pytest.raises(ValueError):
        DynaParser.read_string(_framed(_assembly(_c(None, None, 1), _c("abc"))))


@pytest.mark.parametrize("card, expect", [
    (_c("3", "1.5", None, "3.5", "7") , (3, 1.5, 0.0, 3.5, 7, None, None)),
    (_c(None, "1.5", "2.5", "3.5"), (None, 1.5, 2.5, 3.5, None, None, None)),
    (_c("3", "1.5", "2.5", "3.5", None, "4"), (3, 1.5, 2.5, 3.5, None, 4, None)),
    (_c("3", "1.5", "2.5", "3.5", "7", None, "1"), (3, 1.5, 2.5, 3.5, 7, None, 1)),
    (_c("3") + "", (3, 0.0, 0.0, 0.0, None, None, None)),
])
def test_point_location_fields(card, expect) -> None:
    first, second = _roundtrip("*POINT_LOCATION\nhip\n" + card)
    kw = _same(first, second, "*POINT_LOCATION", "assembly_id", "px", "py", "pz", "dofs",
               "csys", "h_pt")
    assert (kw.assembly_id, kw.px, kw.py, kw.pz, kw.dofs, kw.csys, kw.h_pt) == expect


def test_point_location_packed_coordinates() -> None:
    packed = "         3-1234.5678-2345.6789-3456.7891\n"
    first, second = _roundtrip("*POINT_LOCATION\nhip\n" + packed)
    kw = _same(first, second, "*POINT_LOCATION", "px", "py", "pz")
    assert (kw.assembly_id, kw.px, kw.pz) == (3, -1234.5678, -3456.7891)


@pytest.mark.parametrize("card, expect", [
    (_c("3", "10", "7"), (3, 10, 7, None, None)),
    (_c("3", "10", None, None, "1"), (3, 10, None, None, 1)),
    (_c("3", "10", None, "4"), (3, 10, None, 4, None)),
    (_c(None, "10"), (None, 10, None, None, None)),
])
def test_point_node_fields(card, expect) -> None:
    first, second = _roundtrip("*POINT_NODE\nn\n" + card)
    kw = _same(first, second, "*POINT_NODE", "assembly_id", "node_id", "dofs", "csys", "h_pt")
    assert (kw.assembly_id, kw.node_id, kw.dofs, kw.csys, kw.h_pt) == expect


def test_bare_points_write_no_blank_rows() -> None:
    from HBMToolbox.DynaParser.keywords.primer import PointLocationKeyword, PointNodeKeyword

    assert PointNodeKeyword("*POINT_NODE").write() == ["*POINT_NODE"]
    assert PointLocationKeyword("*POINT_LOCATION").write() == ["*POINT_LOCATION"]
    assert PointNodeKeyword("*POINT_NODE", "named").write() == ["*POINT_NODE", "named"]


def test_dummy_start_flag_line_with_an_inline_comment() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*END\n*DUMMY_START\n         7P\n         1$ move xsec\n*DUMMY_END\n")
    assert _first(deck, "*DUMMY_START").move_xsec == 1


def test_a_zero_stays_zero_and_a_blank_stays_blank_on_write() -> None:
    from HBMToolbox.DynaParser.keywords.primer import PointNodeKeyword

    zero = PointNodeKeyword("*POINT_NODE", "t", 0, 5, 0).write()[-1]
    again = _first(DynaParser.read_string(_framed("\n".join(
        PointNodeKeyword("*POINT_NODE", "t", 0, 5, 0).write()) + "\n")), "*POINT_NODE")
    assert (again.assembly_id, again.dofs) == (0, 0) and zero.strip().startswith("0")


def test_a_tree_with_omitted_hinge_fields_builds_and_renumbers() -> None:
    from HBMToolbox.Tools.positioning import AssemblyTree
    from tests.test_positioning_kinematics import _kin
    from tests.test_positioning_tree import _assembly, _tree

    # the child row names the child and nothing else: jstf, node_a, dofs omitted
    chain = (_assembly(1, "A", parts=(1,), children=((2, 0, 0, 0), (3, 0, 3, 123))).replace(
                 "         2         0         0         0\n", "         2\n")
             + _assembly(2, "B", parts=(2,)) + _assembly(3, "C", parts=(3,)))
    deck = DynaParser.read_string(_tree(chain))
    row = _first(deck, "*ASSEMBLY").children[0]
    assert (row.child, row.jstf, row.node_a, row.dofs, row.node_b) == (2, None,) + (None,) * 3

    link = AssemblyTree(deck).link_to(2)
    assert (link.jstf, link.pivot_node, link.dofs) == (None, None, None)
    _, kin = _kin(chain, free_root=False)
    assert kin.joints[2].pivot.tolist() == [0.0, 0.0, 0.0]        # the H-point

    report = deck.renumber_references("node", 3, 33)
    assert report is not None and row.node_a is None
    assert _first(deck, "*ASSEMBLY").children[1].node_a == 33
    again = DynaParser.read_string(deck.write_string())
    assert _first(again, "*ASSEMBLY").children[0].jstf is None


def test_a_label_in_column_one_is_read_as_the_manual_prints_it() -> None:
    # Primer23UsersManual's example tree: "1This is a test DUMMY definiton"
    deck = DynaParser.read_string(
        "*KEYWORD\n*END\n*DUMMY_START\n1This is a test\n"
        "*ASSEMBLY\n2Head\n*DUMMY_END\n")
    dummy = deck.get_primer_treefile().dummy(1)
    assert dummy.title == "This is a test"
    assert dummy.assembly(2).title == "Head"
    again = DynaParser.read_string(deck.write_string())
    assert again.get_primer_treefile().dummy(1).assembly(2).title == "Head"


def test_a_title_starting_with_digits_stays_whole_in_columns() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*END\n*DUMMY_START\n         150th percentile\n*DUMMY_END\n")
    dummy = deck.get_primer_treefile().dummies[0]
    assert (dummy.label, dummy.title) == (1, "50th percentile")
