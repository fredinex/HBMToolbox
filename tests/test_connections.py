"""HBMToolbox.Tools.ConnectionAudit: contacts, ties and rigid bodies that connect nothing."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools import ConnectionAudit, tied_node_links


def _c10(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _node(nid, x, y, z) -> str:
    return f"{nid:>8}{x:>16}{y:>16}{z:>16}\n"


def _plates(gap: float, thickness: float = 0.1) -> str:
    """Two unit squares, part 1 at z = 0 and part 2 at z = gap, shells of ``thickness``."""
    return ("*NODE\n"
            + _node(1, 0.0, 0.0, 0.0) + _node(2, 1.0, 0.0, 0.0)
            + _node(3, 1.0, 1.0, 0.0) + _node(4, 0.0, 1.0, 0.0)
            + _node(5, 0.0, 0.0, gap) + _node(6, 1.0, 0.0, gap)
            + _node(7, 1.0, 1.0, gap) + _node(8, 0.0, 1.0, gap)
            + "*SECTION_SHELL\n" + _c10(1, 2) + _c10(*[thickness] * 4)
            + "*MAT_ELASTIC\n" + _c10(1, "7.8e-06", 210.0, 0.3)
            + "*PART\nbase\n" + _c10(1, 1, 1) + "*PART\nskin\n" + _c10(2, 1, 1)
            + "*ELEMENT_SHELL\n"
            + f"{10:>8}{1:>8}{1:>8}{2:>8}{3:>8}{4:>8}\n"
            + f"{20:>8}{2:>8}{5:>8}{6:>8}{7:>8}{8:>8}\n")


def _deck(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + "".join(blocks) + "*END\n")


def _tie(sast="", sbst="", name="*CONTACT_TIED_SURFACE_TO_SURFACE") -> str:
    # SURFA part 2 (tracked), SURFB part 1 (reference)
    return (f"{name}\n" + _c10(2, 1, 3, 3) + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)
            + _c10(1.0, 1.0, sast, sbst))


# -- ties ------------------------------------------------------------------------------
def test_a_tie_within_the_tying_distance_is_clean() -> None:
    """d1 = 0.6 x (0.1 + 0.1) = 0.12, d2 = 0.05 x sqrt(2) -- a 0.1 gap ties."""
    report = ConnectionAudit(_deck(_plates(0.1), _tie())).run()
    assert report.ties_checked == 1
    assert report.ok and report.complete


def test_a_tie_beyond_the_tying_distance_is_loose() -> None:
    report = ConnectionAudit(_deck(_plates(0.2), _tie())).run()
    [issue] = report.by_kind("loose_tie")
    assert issue.nodes == (5, 6, 7, 8)
    assert issue.value == pytest.approx(0.2 - 0.12)


def test_tied_node_links_pair_each_tied_node_with_its_segment_corners() -> None:
    pairs = tied_node_links(_deck(_plates(0.1), _tie()))
    assert sorted(map(tuple, pairs.tolist())) == [
        (a, b) for a in (5, 6, 7, 8) for b in (1, 2, 3, 4)]
    assert not len(tied_node_links(_deck(_plates(0.2), _tie())))       # loose: not tied
    assert not len(tied_node_links(_deck(_plates(0.1))))               # no tie at all


def test_tied_node_links_take_a_tiebreak_unless_told_not_to() -> None:
    deck = _deck(_plates(0.1), _tie(name="*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK"))
    assert len(tied_node_links(deck)) == 16
    assert not len(tied_node_links(deck, tiebreak=False))


def test_negative_contact_thicknesses_set_the_tying_distance_alone() -> None:
    """SAST / SBST negative: tied within 0.6 x (|SAST| + |SBST|), whatever the shells."""
    assert ConnectionAudit(_deck(_plates(0.2), _tie(-0.2, -0.2))).run().ok   # 0.24
    assert not ConnectionAudit(_deck(_plates(0.2), _tie(-0.1, -0.1))).run().ok


def test_a_reference_segment_on_nothing_is_reported_not_guessed() -> None:
    """A segment on neither a shell nor a solid has no thickness this can know."""
    deck = _deck(_plates(0.2).replace("*ELEMENT_SHELL\n"
                                      f"{10:>8}{1:>8}{1:>8}{2:>8}{3:>8}{4:>8}\n",
                                      "*ELEMENT_SHELL\n"),
                 "*SET_SEGMENT\n" + _c10(40) + _c10(1, 2, 3, 4),
                 "*CONTACT_TIED_NODES_TO_SURFACE\n" + _c10(2, 40, 3, 0)
                 + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0) + _c10(1.0, 1.0))
    report = ConnectionAudit(deck).run()
    assert report.ok                     # nothing claimed loose ...
    assert not report.complete           # ... but the nodes were not evaluated
    assert "solid face" in report.skipped[0].why


def _block_under_plate(gap: float) -> str:
    """A unit hex (part 1, z in [-1, 0]) under a 0.1 shell plate (part 2) at z = gap."""
    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return ("*NODE\n"
            + "".join(_node(101 + i, x, y, -1.0) for i, (x, y) in enumerate(corners))
            + "".join(_node(105 + i, x, y, 0.0) for i, (x, y) in enumerate(corners))
            + "".join(_node(5 + i, x, y, gap) for i, (x, y) in enumerate(corners))
            + "*SECTION_SHELL\n" + _c10(1, 2) + _c10(*[0.1] * 4)
            + "*SECTION_SOLID\n" + _c10(2, 1)
            + "*MAT_ELASTIC\n" + _c10(1, "7.8e-06", 210.0, 0.3)
            + "*PART\nblock\n" + _c10(1, 2, 1) + "*PART\nskin\n" + _c10(2, 1, 1)
            + "*ELEMENT_SOLID\n"
            + f"{30:>8}{1:>8}" + "".join(f"{n:>8}" for n in range(101, 109)) + "\n"
            + "*ELEMENT_SHELL\n" + f"{20:>8}{2:>8}{5:>8}{6:>8}{7:>8}{8:>8}\n")


def test_a_solid_reference_part_ties_by_volume_over_area() -> None:
    """Segment thickness 1 / 1 = 1: d1 = 0.6 x (0.1 + 1.0) = 0.66."""
    report = ConnectionAudit(_deck(_block_under_plate(0.5), _tie())).run()
    assert report.ties_checked == 1 and report.ok and report.complete
    [issue] = ConnectionAudit(_deck(_block_under_plate(0.8), _tie())).run() \
        .by_kind("loose_tie")
    assert issue.nodes == (5, 6, 7, 8)
    assert issue.value == pytest.approx(0.8 - 0.66)


def test_a_segment_set_on_a_solid_face_takes_that_solids_thickness() -> None:
    tie = ("*SET_SEGMENT\n" + _c10(40) + _c10(105, 106, 107, 108)
           + "*CONTACT_TIED_SURFACE_TO_SURFACE\n" + _c10(2, 40, 3, 0)
           + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0) + _c10(1.0, 1.0))
    report = ConnectionAudit(_deck(_block_under_plate(0.5), tie)).run()
    assert report.ok and report.complete
    assert not ConnectionAudit(_deck(_block_under_plate(0.8), tie)).run().ok


def test_the_tying_distance_takes_a_skewed_quads_shorter_diagonal() -> None:
    """Diagonals sqrt(10) and sqrt(2): d2 = 0.05 x sqrt(2) = 0.071, not 0.158."""
    skewed = (_plates(0.1, thickness=0.001)
              .replace(_node(2, 1.0, 0.0, 0.0), _node(2, 2.0, 0.0, 0.0))
              .replace(_node(3, 1.0, 1.0, 0.0), _node(3, 3.0, 1.0, 0.0))
              .replace(_node(4, 0.0, 1.0, 0.0), _node(4, 1.0, 1.0, 0.0)))
    tie = ("*SET_NODE_LIST\n" + _c10(30) + _c10(9)
           + "*NODE\n" + _node(9, 1.5, 0.5, 0.1)
           + "*CONTACT_TIED_NODES_TO_SURFACE\n" + _c10(30, 1, 4, 3)
           + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0) + _c10(1.0, 1.0))
    [issue] = ConnectionAudit(_deck(skewed, tie)).run().by_kind("loose_tie")
    assert issue.nodes == (9,)
    assert issue.value == pytest.approx(0.1 - 0.05 * 2 ** 0.5)


# -- spot welds -------------------------------------------------------------------------
def _weld(top: float) -> str:
    """A beam weld from node 9 on part 1 (z = 0) to node 10 at z = ``top``."""
    return ("*NODE\n" + _node(9, 0.5, 0.5, 0.0) + _node(10, 0.5, 0.5, top)
            + "*PART\nweld\n" + _c10(3, 1, 1)
            + "*ELEMENT_BEAM\n" + f"{50:>8}{3:>8}{9:>8}{10:>8}\n"
            + "*SET_NODE_LIST\n" + _c10(30) + _c10(9, 10)
            + "*SET_PART_LIST\n" + _c10(31) + _c10(1, 2)
            + "*CONTACT_SPOTWELD\n" + _c10(30, 31, 4, 2)
            + _c10(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0) + _c10(1.0, 1.0))


def test_a_spot_weld_between_two_sheets_is_clean() -> None:
    report = ConnectionAudit(_deck(_plates(1.0), _weld(1.0))).run()
    assert report.ties_checked == 1 and report.ok


def test_a_spot_weld_whose_ends_reach_one_sheet_is_one_sided() -> None:
    # both ends within the tying distance (0.06) of part 1; part 2 is 1.0 away
    [issue] = ConnectionAudit(_deck(_plates(1.0), _weld(0.05))).run() \
        .by_kind("one_sided_weld")
    assert issue.nodes == (50,)
    assert "1 of 1 weld element(s)" in issue.detail


# -- empty surfaces ------------------------------------------------------------------------
def test_a_contact_side_whose_parts_carry_no_elements_is_empty() -> None:
    deck = _deck(_plates(0.1), "*PART\nghost\n" + _c10(5, 1, 1),
                 "*SET_PART_LIST\n" + _c10(9) + _c10(5),
                 "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + _c10(9, 1, 2, 3))
    [issue] = ConnectionAudit(deck).run().by_kind("empty_surface")
    assert "SURFA part set 9" in issue.detail


def test_a_part_tree_side_is_empty_when_no_part_below_it_has_elements() -> None:
    tree = ("*PART\nghost\n" + _c10(5, 1, 1)
            + "*SET_PART_TREE\n" + _c10(7) + "ghosts\n" + _c10(-5))
    contact = "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + _c10(7, 1, 7, 3)
    [issue] = ConnectionAudit(_deck(_plates(0.1), tree, contact)).run() \
        .by_kind("empty_surface")
    assert "SURFA branch 7" in issue.detail
    full = tree.replace(_c10(-5), _c10(-5, -2))
    assert ConnectionAudit(_deck(_plates(0.1), full, contact)).run().ok


def test_a_part_tree_side_that_does_not_resolve_is_skipped_not_empty() -> None:
    tree = ("*PART\nghost\n" + _c10(5, 1, 1)
            + "*SET_PART_TREE\n" + _c10(7) + "ghosts\n" + _c10(-5, 9))
    contact = "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + _c10(7, 1, 7, 3)
    report = ConnectionAudit(_deck(_plates(0.1), tree, contact)).run()
    assert report.ok and not report.complete
    assert "branch 9 (undefined)" in report.skipped[0].why


def test_an_all_but_exempted_side_is_empty_when_everything_is_exempted() -> None:
    exempt = "*SET_PART_LIST\n" + _c10(9) + _c10(1, 2)
    contact = "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n" + _c10(9, 0, 6, 0)
    [issue] = ConnectionAudit(_deck(_plates(0.1), exempt, contact)).run() \
        .by_kind("empty_surface")
    assert "all parts but part set 9" in issue.detail
    some = exempt.replace(_c10(1, 2), _c10(1))
    assert ConnectionAudit(_deck(_plates(0.1), some, contact)).run().ok


def test_an_include_all_side_counts_every_part_but_the_spot_welds() -> None:
    contact = "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n" + _c10(0, 0, 5, 0)
    assert ConnectionAudit(_deck(_plates(0.1), contact)).run().ok
    welds_only = ("*MAT_SPOTWELD\n" + _c10(2, "7.8e-06", 210.0, 0.3)
                  + "*PART\nweld\n" + _c10(3, 1, 2)
                  + "*NODE\n" + _node(9, 0.0, 0.0, 0.0) + _node(10, 0.0, 0.0, 1.0)
                  + "*ELEMENT_BEAM\n" + f"{50:>8}{3:>8}{9:>8}{10:>8}\n")
    [issue] = ConnectionAudit(_deck(welds_only, contact)).run().by_kind("empty_surface")
    assert "(all parts)" in issue.detail


def test_a_contact_side_that_is_not_defined_is_left_to_validate() -> None:
    deck = _deck(_plates(0.1), "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + _c10(9, 1, 2, 3))
    assert ConnectionAudit(deck).run().ok
    assert [d.missing_id for d in deck.validate().dangling] == [9]


# -- rigid bodies ----------------------------------------------------------------------------
def _nrbs(*merge: str) -> str:
    return ("*SET_NODE_LIST\n" + _c10(20) + _c10(1, 2)
            + "*SET_NODE_LIST\n" + _c10(21) + _c10(2, 3)
            + "*CONSTRAINED_NODAL_RIGID_BODY\n" + _c10(100, 0, 20)
            + "*CONSTRAINED_NODAL_RIGID_BODY\n" + _c10(101, 0, 21) + "".join(merge))


def test_a_node_in_two_nodal_rigid_bodies_is_doubly_constrained() -> None:
    report = ConnectionAudit(_deck(_plates(0.1), _nrbs())).run()
    [issue] = report.by_kind("doubly_constrained")
    assert issue.nodes == (2,)
    assert report.rigid_bodies == 2


def test_merged_rigid_bodies_may_share_nodes() -> None:
    merge = "*CONSTRAINED_RIGID_BODIES\n" + _c10(100, 101)
    report = ConnectionAudit(_deck(_plates(0.1), _nrbs(merge))).run()
    assert report.ok
    assert report.rigid_bodies == 1


def test_a_nodal_rigid_body_on_a_rigid_part_is_doubly_constrained() -> None:
    rigid = _plates(0.1).replace("*MAT_ELASTIC\n" + _c10(1, "7.8e-06", 210.0, 0.3),
                                 "*MAT_RIGID\n" + _c10(1, "7.8e-06", 210.0, 0.3)
                                 + _c10(0) + _c10(0))
    deck = _deck(rigid, "*SET_NODE_LIST\n" + _c10(20) + _c10(4),
                 "*CONSTRAINED_NODAL_RIGID_BODY\n" + _c10(100, 0, 20))
    [issue] = ConnectionAudit(deck).run().by_kind("doubly_constrained")
    assert issue.nodes == (4,)
    assert "rigid part" in issue.where and "nodal rigid body 100" in issue.where


def test_extra_nodes_already_on_their_own_body_are_fine() -> None:
    deck = _deck(_plates(0.1), "*SET_NODE_LIST\n" + _c10(20) + _c10(1, 2),
                 "*CONSTRAINED_NODAL_RIGID_BODY\n" + _c10(100, 0, 20),
                 "*CONSTRAINED_EXTRA_NODES_NODE\n" + _c10(100, 2))
    assert ConnectionAudit(deck).run().ok


def test_a_shell_thickness_override_leaves_a_solid_segments_thickness_alone() -> None:
    """SBST = 0.01 is the shells'; the solid face keeps 1 / 1: d1 = 0.6 x (0.1 + 1)."""
    tie = _tie(sbst=0.01)
    report = ConnectionAudit(_deck(_block_under_plate(0.5), tie)).run()
    assert report.ok and report.complete


def test_a_positive_sast_does_not_thicken_a_node_off_the_shells() -> None:
    """Tracked beam nodes 0.5 over a 0.1 plate: d1 = 0.6 x (0 + 0.1) = 0.06, loose
    -- a SAST of 2.0 is the shells' and would have read them as tied."""
    text = _weld(0.05).replace("*CONTACT_SPOTWELD\n" + _c10(30, 31, 4, 2),
                               "*CONTACT_SPOTWELD\n" + _c10(30, 31, 4, 2)) \
        .replace(_c10(1.0, 1.0), _c10(1.0, 1.0, 2.0))
    deck = _deck(_plates(1.0), text.replace(_node(10, 0.5, 0.5, 0.05),
                                            _node(10, 0.5, 0.5, 0.5)))
    [issue] = ConnectionAudit(deck).run().by_kind("loose_tie")
    assert 10 in issue.nodes
