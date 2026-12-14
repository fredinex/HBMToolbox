"""Tools.morph_to_target -- the kriging workflow as one library call.

The command-line coverage (contact enforcement, clearance, writing) is in
``test_interpolateByKriging.py``; this pins the call and its report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import TargetMorph, morph_to_target

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def decks():
    return (read(_EXAMPLES / "kriging_contact" / "model.k"),
            read(_EXAMPLES / "kriging_contact" / "target.k"))


def test_the_interface_lands_on_the_target_and_the_report_says_so(decks):
    deck, target = decks
    interface = sorted(set(deck.graph.part_mesh([1])[1]) & set(deck.graph.part_mesh([3])[1]))
    report = morph_to_target(deck, target, [1])
    assert isinstance(report, TargetMorph) and report.ok and report.complete
    assert [s.parts for s in report.steps] == [[1]]
    assert report.steps[0].interface == len(interface) == 41
    assert report.surrounding > 0
    assert np.allclose(deck.graph.node_coordinates_of(interface),
                       target.graph.node_coordinates_of(interface), atol=1e-6)
    assert report.summary().startswith(f"morphed {report.steps[0].nodes} node(s) in 1 ")
    assert "41 interface" in report.text()


def test_a_flat_list_is_one_group_and_nested_lists_are_several(decks):
    deck, target = decks
    assert [s.parts for s in morph_to_target(deck, target, [[1]]).steps] == [[1]]


def test_bad_calls_are_refused(decks):
    deck, target = decks
    with pytest.raises(ValueError, match="anchor one field"):
        morph_to_target(deck, target, [[1], [3]], control_nodes=[1])
    with pytest.raises(ValueError, match="non-empty group"):
        morph_to_target(deck, target, [])


def test_a_failed_clearance_makes_the_report_not_ok():
    deck = read(_EXAMPLES / "ligament_clearance" / "model.k")
    report = morph_to_target(deck, read(_EXAMPLES / "ligament_clearance" / "model.k"), [1],
                             obstacles=[[2]], clearance=0.3, clearance_max_iter=1,
                             max_step=0.001)
    assert not report.ok and not report.clearance.converged
    assert "DID NOT CONVERGE" in report.summary()


def _plate_over_master(master_z: float) -> str:
    """A plate (part 5, z=1, 5x5 nodes) whose corners are shared with a frame shell
    (part 6), over a flat master (part 4) at ``master_z``."""
    from test_kriging import _f8i, _f10i, _f16f, _slave_grid_lines

    nodes, shells = _slave_grid_lines(1.0)
    for nid, (x, y) in zip(range(101, 105), [(-1, -1), (5, -1), (5, 5), (-1, 5)],
                           strict=True):
        nodes.append(_f8i(nid) + _f16f(x) + _f16f(y) + _f16f(master_z))
    shells.append("".join(_f8i(v) for v in (100, 4, 101, 102, 103, 104)))
    shells.append("".join(_f8i(v) for v in (101, 6, 1, 5, 25, 21)))
    return "\n".join(
        ["*KEYWORD", *nodes, *shells, "*SECTION_SHELL", _f10i(1) + _f10i(2),
         "*PART", "plate", _f10i(5) + _f10i(1), "*PART", "master", _f10i(4) + _f10i(1),
         "*PART", "frame", _f10i(6) + _f10i(1),
         "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
         _f10i(5) + _f10i(4) + _f10i(3) + _f10i(3), "", "*END", ""])


def test_the_side_is_judged_against_the_master_before_the_target_moved_it():
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_plate_over_master(0.0))
    target = read_string(_plate_over_master(2.0))          # the target lifts the master
    report = morph_to_target(deck, target, [5], enforce_contacts=True, substeps=4)
    assert report.ok and report.complete
    corners = {1, 5, 21, 25}            # shared with the frame: prescribed by the target
    z = [float(deck.graph.node_coordinates(n)[2]) for n in range(1, 26) if n not in corners]
    assert min(z) > 2.0 - 1e-2          # pushed along by the master, not left below it


def test_penetrating_contacts_make_the_report_not_ok():
    from HBMToolbox.Tools.morph import KrigingStep

    report = TargetMorph(steps=[KrigingStep(parts=[1])])
    assert report.ok
    # substeps that hit max_iter are reported, but the final check decides
    report.steps[0].contacts_unconverged = 2
    assert report.ok and "max_iter" in report.summary()
    report.steps[0].contacts_unconverged = 0
    report.steps[0].contacts_penetrating = 3
    assert not report.ok and "penetrat" in report.summary()


# -- the verdict on the contacts is PenetrationChecker's (ContactChange) ----- #

def _tilted_target():
    """The plate over its master, and a target that tilts the master through it
    (the far edge lifted to z = 2: it crosses the plate's plane z = 1 at y = 2)."""
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_plate_over_master(0.0))
    target = read_string(_plate_over_master(0.0))
    target.geometry.overlay([103, 104], [[5.0, 5.0, 2.0], [-1.0, 5.0, 2.0]])
    return deck, target


def test_an_enforced_morph_is_judged_by_the_penetration_checker():
    from HBMToolbox.DynaParser import read_string

    deck = read_string(_plate_over_master(0.0))
    report = morph_to_target(deck, read_string(_plate_over_master(2.0)), [5],
                             enforce_contacts=True, substeps=4)
    assert report.contacts is not None and report.contacts.ok and report.ok
    assert report.contacts.before == report.contacts.after == (0, 0)
    assert "contact check: nothing new" in report.summary()


def test_a_morph_without_enforcement_can_be_checked_and_fails_on_crossed_edges():
    deck, target = _tilted_target()
    report = morph_to_target(deck, target, [5], check_contacts=True)
    change = report.contacts
    assert change.before == (0, 0) and change.crossed and not change.ok
    assert not report.ok and report.contacts_ok is False
    assert "CONTACTS VIOLATED" in report.summary() and "new crossed edge" in report.summary()
    # every one of them is the plate's: an edge or the facet has a plate node
    plate = set(range(1, 26))
    assert all(plate & (set(x.edge) | set(x.facet)) for x in change.crossed)


def test_the_contact_check_follows_enforcement_unless_told():
    deck, target = _tilted_target()
    assert morph_to_target(deck, target, [5]).contacts is None
    deck, target = _tilted_target()
    report = morph_to_target(deck, target, [5], enforce_contacts=True, substeps=4,
                             check_contacts=False)
    assert report.contacts is None


def test_the_checkers_verdict_goes_before_the_enforcements_own_count():
    from HBMToolbox.Tools.morph import ContactChange, KrigingStep

    step = KrigingStep(parts=[1], contacts_penetrating=3)
    report = TargetMorph(steps=[step], contacts=ContactChange(before=(2, 0), after=(2, 0)))
    assert report.ok                         # the checker found nothing new
    assert "own count: 3" in report.summary() and "could not free 3" in step.line()
    report.contacts.deeper.append(type("P", (), {"depth": 0.4})())
    assert not report.ok and "1 deeper" in report.summary()
    assert "deepest 0.4" in report.summary()


def test_a_penetration_that_was_there_and_did_not_grow_is_not_new():
    from HBMToolbox.Tools.morph import _contact_change
    from HBMToolbox.Tools.penetration import Penetration

    def pen(node, depth):
        return Penetration("c", node, depth, 1.0 - depth, 1.0, 1.0, contact_index=0)

    key = lambda p: (p.contact_index, p.node, p.edge)        # noqa: E731
    was = [pen(1, 0.30), pen(2, 0.30), pen(3, 0.30)]
    now = [pen(1, 0.30), pen(2, 0.3005), pen(3, 0.50), pen(4, 0.10)]
    change = _contact_change(({key(p): p for p in was}, {}, {}),
                             ({key(p): p for p in now}, {}, {}))
    assert [p.node for p in change.new] == [4]
    assert [p.node for p in change.deeper] == [3]            # 2 grew by under 0.1 %
    assert change.before == (3, 0) and change.after == (4, 0)
