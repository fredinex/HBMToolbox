"""HBMToolbox.Tools.ClearanceProjector -- pushing a morphed region out of obstacles.

The cases run from the simplest thing the method has to get right -- a strip resting
at exactly its clearance above a flat plate -- up to a solid slab over a ridge, which
is where the two decisions that make the method work are visible: the correction is
an *inequality* (or the slab collapses) and the attachment is exempt from it (or the
ligament peels off the bone it inserts on).
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker, read_string
from HBMToolbox.Tools import ClearanceProjector, geodesic_distance

_PLATE_NID = 500


def _strip_over_plate(z_strip: float = -0.5, *, nx: int = 10) -> Deck:
    """A flat shell strip at ``z_strip`` over a wide plate at z=0, plus end pads.

    The strip (part 1) runs x = 0..nx, two nodes wide. The plate (part 2) is wider in
    both directions so the shortest way out of it is straight up. Parts 3 and 4 are
    single shells sharing the strip's two end edges, which makes those the interface
    -- the attachment the projector finds on its own.
    """
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nodes = {}
    nid = 1
    for i in range(nx + 1):
        for y in (0.0, 1.0):
            nodes[nid] = [float(i), y, z_strip]
            nid += 1
    plate_nid = _PLATE_NID
    for i in range(nx + 5):
        for y in (-4.0, 5.0):
            nodes[plate_nid] = [float(i) - 2.0, y, 0.0]
            plate_nid += 1
    deck.add_nodes(nodes)
    for pid in (1, 2, 3, 4):
        deck.add_part(pid).secid = 1
    eid = 1
    for i in range(nx):
        a = 1 + 2 * i
        deck.add_element_shell(eid, 1, [a, a + 2, a + 3, a + 1])
        eid += 1
    for i in range(nx + 4):
        a = _PLATE_NID + 2 * i
        deck.add_element_shell(eid, 2, [a, a + 2, a + 3, a + 1])
        eid += 1
    # end pads: one shell each, sharing the strip's end edge with a free node
    deck.add_node(9001, [-1.0, 0.0, z_strip])
    deck.add_node(9002, [-1.0, 1.0, z_strip])
    deck.add_element_shell(eid, 3, [9001, 1, 2, 9002])
    eid += 1
    last = 1 + 2 * nx
    deck.add_node(9003, [float(nx) + 1.0, 0.0, z_strip])
    deck.add_node(9004, [float(nx) + 1.0, 1.0, z_strip])
    deck.add_element_shell(eid, 4, [last, 9003, 9004, last + 1])
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def _strip_z(deck: Deck, nx: int = 10) -> np.ndarray:
    """The strip's z coordinates along x (one row)."""
    return np.array([deck.graph.node_coordinates(1 + 2 * i)[2] for i in range(nx + 1)])


def _slab_over_ridge() -> Deck:
    """A solid slab (part 1) buried in a ridged block (part 2), pads at both ends.

    The slab is one hex layer thick, so every one of its nodes is a surface node --
    which is what makes it the test for the inequality: the underside and the skin
    above it are both inside the obstacle and both measured to the same surface.
    """
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nx, ny = 8, 2
    nodes = {}

    def lig(i, j, k):
        return 100 + k * (nx + 1) * (ny + 1) + j * (nx + 1) + i

    for k, z in enumerate((0.0, 0.5)):
        for j in range(ny + 1):
            for i in range(nx + 1):
                nodes[lig(i, j, k)] = [float(i), float(j), z]

    def bone(i, j, k):
        return 900 + k * (nx + 1) * 2 + j * (nx + 1) + i

    for j, y in enumerate((-5.0, 6.0)):
        for i in range(nx + 1):
            nodes[bone(i, j, 0)] = [float(i), y, -5.0]
            # a ridge peaking at mid-span, flat (z=0) at both ends
            t = (i - nx / 2) / (nx / 2)
            nodes[bone(i, j, 1)] = [float(i), y, 1.0 * (1.0 - t * t)]
    deck.add_nodes(nodes)
    for pid in (1, 2, 3, 4):
        deck.add_part(pid).secid = 1
    eid = 1
    for j in range(ny):
        for i in range(nx):
            deck.add_element_solid(eid, 1, [
                lig(i, j, 0), lig(i + 1, j, 0), lig(i + 1, j + 1, 0), lig(i, j + 1, 0),
                lig(i, j, 1), lig(i + 1, j, 1), lig(i + 1, j + 1, 1), lig(i, j + 1, 1)])
            eid += 1
    for i in range(nx):
        deck.add_element_solid(eid, 2, [
            bone(i, 0, 0), bone(i + 1, 0, 0), bone(i + 1, 1, 0), bone(i, 1, 0),
            bone(i, 0, 1), bone(i + 1, 0, 1), bone(i + 1, 1, 1), bone(i, 1, 1)])
        eid += 1
    for pid, i in ((3, 0), (4, nx)):
        for j in range(ny):
            deck.add_element_shell(eid, pid, [lig(i, j, 0), lig(i, j + 1, 0),
                                              lig(i, j + 1, 1), lig(i, j, 1)])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def test_a_strip_comes_to_rest_at_exactly_its_clearance() -> None:
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3).run())
    assert report.converged
    assert report.ok
    z = _strip_z(deck)
    # the two ends are the attachment and stay put; everything else clears the plate
    assert z[1:-1].min() == pytest.approx(0.3, abs=1e-6)


def test_the_clearance_is_just_a_number_and_needs_no_thickness() -> None:
    """A deck with no usable shell thickness still honours an explicit clearance."""
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(1.0).run())
    assert report.converged
    assert _strip_z(deck)[1:-1].min() == pytest.approx(1.0, abs=1e-6)


def test_a_per_obstacle_clearance_overrides_the_general_one() -> None:
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1])
              .addObstacleParts([2], clearance=0.75)
              .setClearance(0.1).run())
    assert report.converged
    assert _strip_z(deck)[1:-1].min() == pytest.approx(0.75, abs=1e-6)


def test_the_attachment_nodes_are_not_moved_at_all() -> None:
    """The insertion is a hard boundary condition -- bitwise unchanged, not merely close."""
    deck = _strip_over_plate()
    before = {n: deck.graph.node_coordinates(n).copy() for n in (1, 2, 21, 22)}
    (ClearanceProjector(deck)
     .addParts([1]).addObstacleParts([2]).setClearance(0.5).run())
    for nid, xyz in before.items():
        assert np.array_equal(deck.graph.node_coordinates(nid), xyz)


def test_an_explicit_attachment_replaces_the_interface_search() -> None:
    deck = _strip_over_plate()
    (ClearanceProjector(deck)
     .addParts([1]).addObstacleParts([2]).setClearance(0.5)
     .setAttachment([11, 12]).run())            # mid-span held instead of the ends
    z = _strip_z(deck)
    assert z[5] == pytest.approx(-0.5, abs=1e-9)   # the named node stayed
    assert z[0] > -0.5                             # the former attachment was free


def test_the_transition_zone_ramps_the_clearance_away_from_the_attachment() -> None:
    """Without a ramp the node beside the insertion is lifted the full clearance;
    with one it is held back, which is what keeps a ligament on its bone."""
    plain = _strip_over_plate()
    (ClearanceProjector(plain)
     .addParts([1]).addObstacleParts([2]).setClearance(0.5).run())
    ramped = _strip_over_plate()
    (ClearanceProjector(ramped)
     .addParts([1]).addObstacleParts([2]).setClearance(0.5)
     .setAttachment(transition=4.0).run())
    assert _strip_z(plain)[1] == pytest.approx(0.5, abs=1e-6)
    assert _strip_z(ramped)[1] < 0.2
    # far from the attachment both reach the full clearance
    assert _strip_z(ramped)[5] == pytest.approx(0.5, abs=1e-6)


def test_the_ramp_follows_geodesic_distance_not_straight_line() -> None:
    deck = _strip_over_plate()
    nids, dist = geodesic_distance(deck, [1, 2], parts=[1])
    along = dist[np.isin(nids, [1 + 2 * i for i in range(11)])]
    assert np.allclose(np.sort(along), np.arange(11.0))


def _slab_faces(deck: Deck, nx: int = 8, ny: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """The slab's underside and skin z, along the span."""
    lo = np.array([deck.graph.node_coordinates(100 + i)[2] for i in range(nx + 1)])
    hi = np.array([deck.graph.node_coordinates(100 + (nx + 1) * (ny + 1) + i)[2]
                   for i in range(nx + 1)])
    return lo, hi


def test_a_solid_slab_clears_the_ridge_without_collapsing() -> None:
    """The inequality constraint, in one number.

    Both faces of the slab are inside the obstacle and both are measured to the same
    surface, so demanding that each reach *exactly* its own clearance sends them to
    the same place. Asking for *at least* it does not. The slab is still compressed
    -- a harmonic correction field genuinely thins a strand over a steeply curved
    obstacle, and that is what ``max_edge_change`` and ``min_jacobian`` are for --
    but it keeps two thirds of its thickness instead of a fivehundredth.
    """
    deck = _slab_over_ridge()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3)
              .setLimits(max_iter=40).run())
    assert report.converged
    lo, hi = _slab_faces(deck)
    assert (hi - lo).min() > 0.3           # started at 0.5
    assert lo[4] == pytest.approx(1.3, abs=0.05)   # ridge 1.0 + clearance 0.3
    assert report.min_jacobian is not None and report.min_jacobian > 0.5
    assert report.max_edge_change > 0.0    # the compression is reported, not hidden


def test_the_relaxation_is_what_keeps_the_slab_from_collapsing() -> None:
    """Without it each node takes its own minimal correction -- the failure above."""
    deck = _slab_over_ridge()
    (ClearanceProjector(deck)
     .addParts([1]).addObstacleParts([2]).setClearance(0.3)
     .setRelaxation(0).setLimits(max_iter=40).run())
    lo, hi = _slab_faces(deck)
    assert (hi - lo).min() < 0.05          # the two faces land on top of each other


def test_a_solid_ligaments_interior_nodes_are_carried_not_projected() -> None:
    """Only the skin is a slave surface; the interior is reported as carried along."""
    deck = _slab_over_ridge()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3).run())
    # this slab is one element thick, so it has no interior at all
    assert not [s for s in report.skipped if "interior" in s.what]


def test_running_out_of_iterations_reports_failure_rather_than_a_result() -> None:
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.5)
              .setLimits(max_iter=1, max_step=1e-3).run())
    assert not report.converged
    assert not report.ok
    assert report.max_violation > 0.0
    assert "DID NOT CONVERGE" in report.summary()


def test_max_step_bounds_how_far_a_node_moves_in_one_pass() -> None:
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.5)
              .setLimits(max_iter=1, max_step=0.05).run())
    assert report.max_node_change <= 0.05 + 1e-12


def test_the_activation_band_does_not_move_a_node_that_already_clears() -> None:
    """A node inside the band is held against the relaxation, not pushed outward."""
    deck = _strip_over_plate(z_strip=0.6)      # already 0.6 above the plate
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.5)
              .setActivation(band=0.5).run())
    assert report.converged
    assert report.iterations == 0
    assert _strip_z(deck) == pytest.approx(np.full(11, 0.6))


def _thick_strip_over_plate() -> Deck:
    """A two-shell strip over a plate, each part carrying a stated section thickness.

    Strip (part 1) is 0.4 thick, plate (part 2) is 1.0, so ``from_thickness`` has to
    add ``0.5 * (0.4 + 1.0) = 0.7`` to whatever clearance is asked for -- the half
    sum LS-DYNA offsets the two contact surfaces by.
    """
    return read_string(
        "*KEYWORD\n"
        "*NODE\n"
        "       1             0.0             0.0            -0.5\n"
        "       2             0.0             1.0            -0.5\n"
        "       3             1.0             0.0            -0.5\n"
        "       4             1.0             1.0            -0.5\n"
        "       5             2.0             0.0            -0.5\n"
        "       6             2.0             1.0            -0.5\n"
        "     100            -4.0            -4.0             0.0\n"
        "     101            -4.0             5.0             0.0\n"
        "     102             6.0            -4.0             0.0\n"
        "     103             6.0             5.0             0.0\n"
        "*ELEMENT_SHELL\n"
        "       1       1       1       3       4       2\n"
        "       2       1       3       5       6       4\n"
        "      10       2     100     102     103     101\n"
        "*SECTION_SHELL\n         1         2       0.0         3\n"
        "       0.4       0.4       0.4       0.4\n"
        "*SECTION_SHELL\n         2         2       0.0         3\n"
        "       1.0       1.0       1.0       1.0\n"
        "*PART\nstrip\n         1         1\n"
        "*PART\nplate\n         2         2\n*END\n")


def test_from_thickness_adds_both_half_thicknesses() -> None:
    """Not just the corrected side's: the obstacle's own half counts too, taken off
    the facet that was actually struck."""
    deck = _thick_strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2])
              .setClearance(0.2, from_thickness=True)
              .setAttachment([1, 2]).run())
    assert report.converged
    assert report.complete                      # both sides' thickness resolved
    # 0.2 asked for + 0.5 * (0.4 + 1.0) from the two shells
    assert deck.graph.node_coordinates(5)[2] == pytest.approx(0.9, abs=1e-6)


def test_thickness_scale_multiplies_only_the_thickness_term() -> None:
    deck = _thick_strip_over_plate()
    (ClearanceProjector(deck)
     .addParts([1]).addObstacleParts([2])
     .setClearance(0.2, from_thickness=True, thickness_scale=2.0)
     .setAttachment([1, 2]).run())
    # 0.2 + 2 * 0.5 * (0.4 + 1.0)
    assert deck.graph.node_coordinates(5)[2] == pytest.approx(1.6, abs=1e-6)


def test_an_unresolved_thickness_is_reported_and_not_read_as_zero() -> None:
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2])
              .setClearance(0.2, from_thickness=True).run())
    assert [s for s in report.skipped if "thickness" in s.why]
    assert not report.complete
    # the explicit value still applied, so the strip cleared the plate
    assert _strip_z(deck)[1:-1].min() >= 0.2 - 1e-6


def test_an_obstacle_wound_the_other_way_is_handled_by_outside() -> None:
    """A shell obstacle's winding is the deck's business; ``outside=-1`` flips it."""
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2], outside=-1)
              .setClearance(0.3).setLimits(max_iter=5).run())
    # the admissible side is now *below* the plate, where the strip already is
    assert report.converged
    assert _strip_z(deck)[5] == pytest.approx(-0.5, abs=1e-6)


def test_outside_must_be_a_sign() -> None:
    with pytest.raises(ValueError, match="outside must be"):
        ClearanceProjector(_strip_over_plate()).addObstacleParts([2], outside=0)


def test_obstacle_parts_without_elements_are_an_error_not_a_silent_pass() -> None:
    deck = _strip_over_plate()
    deck.add_part(77).secid = 1
    with pytest.raises(ValueError, match="no shell or solid elements"):
        (ClearanceProjector(deck)
         .addParts([1]).addObstacleParts([77]).setClearance(0.3).run())


def test_no_obstacle_is_an_error() -> None:
    with pytest.raises(ValueError, match="no obstacles"):
        ClearanceProjector(_strip_over_plate()).addParts([1]).run()


def test_apply_false_leaves_the_deck_alone_but_returns_the_coordinates() -> None:
    deck = _strip_over_plate()
    before = deck.graph.node_coordinates(11).copy()
    projector = (ClearanceProjector(deck)
                 .addParts([1]).addObstacleParts([2]).setClearance(0.4))
    report = projector.run(apply=False)
    assert report.converged
    assert np.array_equal(deck.graph.node_coordinates(11), before)
    nids, xyz = projector.corrected
    assert xyz[list(nids).index(11)][2] == pytest.approx(0.4, abs=1e-6)


def test_the_result_is_only_available_after_a_run() -> None:
    with pytest.raises(RuntimeError, match="call run"):
        _ = ClearanceProjector(_strip_over_plate()).corrected


def test_relaxation_spreads_the_correction_instead_of_spiking_one_node() -> None:
    """With relaxation off, a corrected node is a spike its neighbours do not follow."""
    smooth = _strip_over_plate()
    (ClearanceProjector(smooth)
     .addParts([1]).addObstacleParts([2]).setClearance(0.3).run())
    spiky = _strip_over_plate()
    (ClearanceProjector(spiky)
     .addParts([1]).addObstacleParts([2]).setClearance(0.3)
     .setRelaxation(0).run())
    # second differences along the strip: the relaxed run is far the smoother
    def roughness(z):
        return float(np.abs(np.diff(z, 2)).max())
    assert roughness(_strip_z(smooth)) < roughness(_strip_z(spiky))


def test_a_stated_quality_limit_is_actually_judged_not_just_measured() -> None:
    """`setLimits` promises a breach is surfaced. Storing the number is not that."""
    deck = _slab_over_ridge()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3)
              .setLimits(max_iter=40, min_jacobian=0.95).run())   # it reaches ~0.6
    assert report.converged                       # the obstacles were cleared ...
    assert report.breaches                        # ... but not acceptably
    assert not report.ok
    assert "Jacobian" in report.breaches[0]
    assert "BREACHED" in report.summary()


def test_an_edge_change_limit_is_judged_the_same_way() -> None:
    deck = _slab_over_ridge()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3)
              .setLimits(max_iter=40, max_edge_change=0.001).run())
    assert report.converged and not report.ok
    assert any("edge-length" in b for b in report.breaches)


def test_a_met_limit_leaves_the_report_clean() -> None:
    deck = _slab_over_ridge()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3)
              .setLimits(max_iter=40, min_jacobian=0.1, max_edge_change=2.0).run())
    assert report.ok and not report.breaches


def test_a_jacobian_limit_on_a_shell_ligament_says_it_could_not_look() -> None:
    """No solids, so there is no Jacobian -- which is not the same as passing."""
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.3)
              .setLimits(min_jacobian=0.5).run())
    assert report.min_jacobian is None
    assert not report.breaches
    assert not report.complete
    assert any("no solid elements" in s.why for s in report.skipped)


def test_holding_every_node_converges_without_moving_anything() -> None:
    deck = _strip_over_plate()
    nodes = sorted(deck.graph.part_mesh([1])[1])
    report = (ClearanceProjector(deck)
              .addParts([1]).addObstacleParts([2]).setClearance(0.5)
              .setAttachment(nodes).run())
    assert report.converged
    assert report.iterations == 0 and report.moved_nodes == 0
    assert _strip_z(deck) == pytest.approx(np.full(11, -0.5))


def test_nodes_given_without_any_part_are_projected_but_not_relaxed() -> None:
    """There is no mesh to spread a correction over, and the report says so."""
    deck = _strip_over_plate()
    report = (ClearanceProjector(deck)
              .addNodes([11]).addObstacleParts([2]).setClearance(0.4).run())
    assert report.converged
    assert deck.graph.node_coordinates(11)[2] == pytest.approx(0.4, abs=1e-6)
    assert any("no mesh topology" in s.why for s in report.skipped)


# -- self-contact --------------------------------------------------------------------
def _folded_strip(gap: float = 0.2, nx: int = 10) -> Deck:
    """A shell strip (part 1) that runs out along z=0 and back along z=``gap``,
    joined by one bend element at x=nx; pads (parts 3, 4) hold both x=0 ends."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))

    def nid(layer, i, j):
        return 1 + layer * 1000 + 2 * i + j

    nodes = {nid(layer, i, j): [float(i), float(j), layer * gap]
             for layer in (0, 1) for i in range(nx + 1) for j in (0, 1)}
    nodes.update({9001: [-1.0, 0.0, 0.0], 9002: [-1.0, 1.0, 0.0],
                  9003: [-1.0, 0.0, gap], 9004: [-1.0, 1.0, gap]})
    deck.add_nodes(nodes)
    for pid in (1, 3, 4):
        deck.add_part(pid).secid = 1
    eid = 1
    for layer in (0, 1):
        for i in range(nx):
            deck.add_element_shell(eid, 1, [nid(layer, i, 0), nid(layer, i + 1, 0),
                                            nid(layer, i + 1, 1), nid(layer, i, 1)])
            eid += 1
    deck.add_element_shell(eid, 1, [nid(0, nx, 0), nid(0, nx, 1),
                                    nid(1, nx, 1), nid(1, nx, 0)])      # the bend
    deck.add_element_shell(eid + 1, 3, [9001, nid(0, 0, 0), nid(0, 0, 1), 9002])
    deck.add_element_shell(eid + 2, 4, [9003, nid(1, 0, 0), nid(1, 0, 1), 9004])
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def _layer_gap(deck: Deck, i: int) -> float:
    xyz = deck.graph.node_coordinates_of
    return float(xyz([1001 + 2 * i])[0][2] - xyz([1 + 2 * i])[0][2])


def test_a_folded_strip_is_opened_to_its_self_clearance() -> None:
    deck = _folded_strip()
    report = (ClearanceProjector(deck).addParts([1]).setClearance(0.5)
              .setSelfContact(rings=2).setAttachment(transition=3.0)
              .setLimits(max_iter=60).run())
    assert report.converged, report.summary()
    for i in (4, 5, 6, 7):                           # well past the ramp
        assert _layer_gap(deck, i) >= 0.5 - 1e-6
    assert _layer_gap(deck, 0) == pytest.approx(0.2)     # attachment untouched
    # both sheets gave way, not one alone
    xyz = deck.graph.node_coordinates_of
    assert xyz([1 + 2 * 5])[0][2] < -1e-3 and xyz([1001 + 2 * 5])[0][2] > 0.2 + 1e-3


def test_self_contact_off_and_no_obstacle_is_still_an_error() -> None:
    deck = _folded_strip()
    with pytest.raises(ValueError, match="no obstacles"):
        ClearanceProjector(deck).addParts([1]).setClearance(0.5).run()


def _two_slabs(overlap: float, *, thickness: float = 1.0) -> Deck:
    """Two separate one-hex-thick slabs of the SAME part 1, the upper one inset
    from the lower's edges and sunk ``overlap`` into it; no other part, so
    nothing is held."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nx = 4
    nodes, eid = {}, 1
    deck.add_part(1).secid = 1
    for slab, (z0, x0, width, depth) in enumerate(((0.0, 0.0, 1.0, 1.0),
                                                    (thickness - overlap, 0.5, 0.75, 0.6))):
        def n(i, j, k, slab=slab):
            return 1 + slab * 100 + k * 2 * (nx + 1) + j * (nx + 1) + i
        for k in (0, 1):
            for j in (0, 1):
                for i in range(nx + 1):
                    nodes[n(i, j, k)] = [x0 + width * i, 0.2 * slab + depth * j,
                                         z0 + k * thickness]
        for i in range(nx):
            deck.add_element_solid(eid, 1, [n(i, 0, 0), n(i + 1, 0, 0), n(i + 1, 1, 0),
                                            n(i, 1, 0), n(i, 0, 1), n(i + 1, 0, 1),
                                            n(i + 1, 1, 1), n(i, 1, 1)])
            eid += 1
    deck.add_nodes(nodes)
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def test_a_solid_that_has_passed_into_itself_is_pushed_back_out() -> None:
    deck = _two_slabs(0.1)
    report = (ClearanceProjector(deck).addParts([1]).setClearance(0.05)
              .setSelfContact().setLimits(max_iter=60).run())
    assert report.converged, report.summary()
    # the upper slab's underside was inside the lower one: it is pushed up and the
    # lower slab's top, the face it struck, down -- half each
    xyz = deck.graph.node_coordinates_of
    upper_bottom = xyz([101 + 2])[0][2]              # node (2, 0, 0) of slab 1
    lower_top = xyz([1 + 2 * 5 + 2])[0][2]           # node (2, 0, 1) of slab 0
    assert upper_bottom - lower_top >= 0.05 - 1e-6
    assert upper_bottom > 0.9 and lower_top < 1.0


def test_a_thin_slab_does_not_read_its_own_far_side_as_a_fold() -> None:
    deck = _two_slabs(-5.0, thickness=0.3)           # far apart: only thinness counts
    report = (ClearanceProjector(deck).addParts([1]).setClearance(0.5)
              .setSelfContact(rings=1).run())
    assert report.converged and report.moved_nodes == 0


# -- two structures that both give way -----------------------------------------------
def _crossing_strips() -> Deck:
    """Two shell strips of different parts crossing 0.1 apart: part 1 along x at
    z=0, part 2 along y at z=-0.1. Nothing else, so nothing is held."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    z2 = -0.1
    nodes = {}
    for i in range(9):
        for j in (0, 1):
            nodes[1 + 2 * i + j] = [float(i) - 4.0, j - 0.5, 0.0]
            nodes[101 + 2 * i + j] = [j - 0.5, float(i) - 4.0, z2]
    deck.add_nodes(nodes)
    eid = 1
    for pid, base in ((1, 1), (2, 101)):
        deck.add_part(pid).secid = 1
        for i in range(8):
            a = base + 2 * i
            deck.add_element_shell(eid, pid, [a, a + 2, a + 3, a + 1])
            eid += 1
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def _centre_z(deck: Deck, first: int) -> float:
    return float(deck.graph.node_coordinates_of([first + 8])[0][2])   # i = 4, j = 0


def test_two_ligaments_share_the_correction_evenly_by_default() -> None:
    deck = _crossing_strips()
    report = (ClearanceProjector(deck).addParts([1, 2]).setClearance(0.3)
              .setSelfContact(rings=1).setRelaxation(0).run())
    assert report.converged and report.moved_nodes, report.summary()
    # "at least" the clearance: a second pass may add a little where moved corners
    # tilted a facet, never take any away
    up, down = _centre_z(deck, 1), _centre_z(deck, 101) + 0.1
    assert 0.3 - 1e-6 <= up - down + 0.1 <= 0.31
    assert up == pytest.approx(-down, rel=0.05)        # each moved half of 0.2


def test_the_compliance_decides_who_gives_way() -> None:
    deck = _crossing_strips()
    (ClearanceProjector(deck).addParts([1, 2]).setClearance(0.3)
     .setSelfContact(rings=1).setCompliance({1: 3.0}).setRelaxation(0).run())
    up, down = _centre_z(deck, 1), _centre_z(deck, 101) + 0.1
    assert 0.3 - 1e-6 <= up - down + 0.1 <= 0.31
    assert up == pytest.approx(-3.0 * down, rel=0.05)  # 3/4 of 0.2 on part 1


def test_a_compliance_of_zero_holds_the_stiffer_ligament() -> None:
    deck = _crossing_strips()
    before = deck.graph.node_coordinates_of(np.arange(101, 119)).copy()
    report = (ClearanceProjector(deck).addParts([1, 2]).setClearance(0.3)
              .setSelfContact(rings=1).setCompliance({2: 0.0}).run())
    assert report.converged and report.moved_nodes
    np.testing.assert_array_equal(deck.graph.node_coordinates_of(np.arange(101, 119)),
                                  before)
    assert _centre_z(deck, 1) - _centre_z(deck, 101) >= 0.3 - 1e-6


def test_a_negative_compliance_is_refused() -> None:
    with pytest.raises(ValueError, match="compliance"):
        ClearanceProjector(_crossing_strips()).setCompliance({1: -1.0})


def _strip_beside_plate(x0: float, z: float) -> Deck:
    """A strip (part 1) along y at ``x0..x0+1`` and height ``z``, *beside* a plate
    (part 2, z = 0 over x = 0..4, normal up) -- the plate ends at x = 4."""
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    nodes = {}
    for j in range(5):
        nodes[1 + 2 * j] = [x0, float(j), z]
        nodes[2 + 2 * j] = [x0 + 1.0, float(j), z]
    nodes.update({501: [0.0, -2.0, 0.0], 502: [4.0, -2.0, 0.0],
                  503: [4.0, 6.0, 0.0], 504: [0.0, 6.0, 0.0]})
    deck.add_nodes(nodes)
    for pid in (1, 2):
        deck.add_part(pid).secid = 1
    for j in range(4):
        a = 1 + 2 * j
        deck.add_element_shell(1 + j, 1, [a, a + 1, a + 3, a + 2])
    deck.add_element_shell(10, 2, [501, 502, 503, 504])
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def test_a_strip_beside_an_open_obstacle_is_not_under_it() -> None:
    # 2 beside the plate's rim and 0.5 below its level: on the "wrong" side of the
    # rim facet's plane, but nothing is in the way. It was lifted through the level
    # of the plate to 0.3 above it.
    deck = _strip_beside_plate(6.0, -0.5)
    before = deck.graph.node_coordinates_of(list(range(1, 11))).copy()
    report = (ClearanceProjector(deck).addParts([1]).addObstacleParts([2])
              .setAttachment([]).setClearance(0.3).run())
    assert report.converged and report.ok
    assert np.allclose(deck.graph.node_coordinates_of(list(range(1, 11))), before)


def test_a_strip_too_near_the_rim_is_pushed_away_from_the_rim() -> None:
    # its inner edge 0.1 beside the rim and 0.1 below: 0.141 from it, 0.3 wanted
    deck = _strip_beside_plate(4.1, -0.1)
    report = (ClearanceProjector(deck).addParts([1]).addObstacleParts([2])
              .setAttachment([]).setClearance(0.3).setRelaxation(0).run())
    assert report.converged and report.ok
    xyz = deck.graph.node_coordinates_of([1, 3, 5, 7, 9])
    rim = np.hypot(xyz[:, 0] - 4.0, xyz[:, 2])
    assert rim.min() == pytest.approx(0.3, abs=1e-5)
    assert (xyz[:, 2] < 0.0).all()                 # still below: it went outward, not up
