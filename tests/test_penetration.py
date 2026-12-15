"""HBMToolbox.Tools.PenetrationChecker -- initial contact penetration detection."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.Tools import PenetrationChecker
from HBMToolbox.Tools.penetration import _solid_faces


def _two_shells(gap: float, t: float = 1.0, *, contact_card3: str = "",
                tied: bool = False) -> str:
    """Two 1x1 flat shells (part 5 at z=0, part 7 at z=gap) with a part-to-part
    contact; section thickness ``t`` on both. ``contact_card3`` is an optional third
    contact card (sfsa sfsb sast sbst sfsat sfsbt)."""
    kind = "*CONTACT_TIED_SURFACE_TO_SURFACE" if tied \
        else "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"
    # a third contact card must be preceded by card 2; emit a default (blank) one
    card23 = ("       0.0       0.0       0.0       0.0       0.0         0\n" + contact_card3
              if contact_card3 else "")
    return f"""*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
      11             0.0             0.0{gap:16}
      12             1.0             0.0{gap:16}
      13             1.0             1.0{gap:16}
      14             0.0             1.0{gap:16}
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       7      11      12      13      14
*SECTION_SHELL
         2         2       0.0         3
{t:10}{t:10}{t:10}{t:10}
*PART
slave
         5         2
*PART
master
         7         2
{kind}
         5         7         3         3
{card23}*END
"""


def test_penetration_flagged_when_gap_below_thickness_sum() -> None:
    # section t=1.0 on both -> threshold (1+1)/2 = 1.0; gap 0.4 -> depth 0.6
    report = PenetrationChecker(read_string(_two_shells(0.4, t=1.0))).run()
    assert report.contacts_checked == 1
    assert not report.ok
    assert len(report.penetrations) == 8                # 4 slave + 4 master nodes
    assert np.isclose(report.worst(1)[0].depth, 0.6)


def test_clean_when_gap_exceeds_thickness_sum() -> None:
    report = PenetrationChecker(read_string(_two_shells(1.2, t=1.0))).run()
    assert report.contacts_checked == 1 and report.ok
    assert "none" in report.summary()


def test_thickness_drives_the_result() -> None:
    # same 0.4 gap, but thin shells (t=0.2 -> threshold 0.2) -> no penetration
    report = PenetrationChecker(read_string(_two_shells(0.4, t=0.2))).run()
    assert report.ok


def test_contact_card_sst_mst_override() -> None:
    # section t=1.0 would flag at gap 0.4, but SAST=SBST=0.2 override -> threshold 0.2
    card3 = "       0.0       0.0       0.2       0.2       1.0       1.0\n"
    report = PenetrationChecker(
        read_string(_two_shells(0.4, t=1.0, contact_card3=card3))).run()
    assert report.ok


def test_sfst_sfmt_scale_factor() -> None:
    # true t=1.0 but scaled by 0.1 both sides -> threshold 0.1 -> clean at gap 0.4
    card3 = "       0.0       0.0       0.0       0.0       0.1       0.1\n"
    report = PenetrationChecker(
        read_string(_two_shells(0.4, t=1.0, contact_card3=card3))).run()
    assert report.ok


def test_tied_contact_is_skipped() -> None:
    report = PenetrationChecker(read_string(_two_shells(0.4, t=1.0, tied=True))).run()
    assert report.contacts_checked == 0 and report.ok


def _single_surface(elems: dict, side: str, *, t: float = 1.0, extra_sets: str = "") -> str:
    """Build a single-surface (self) contact deck. ``elems`` maps eid -> (pid, [nodes]);
    nodes are auto-emitted from a shared coordinate table keyed below by the caller via
    the module-level `_SS_NODES`. ``side`` is the contact SURFA+SURFATYP card body."""
    lines = ["*KEYWORD", "*NODE"]
    for nid, (x, y, z) in _SS_NODES.items():
        lines.append(f"{nid:8d}{x:16}{y:16}{z:16}")
    lines.append("*ELEMENT_SHELL")
    for eid, (pid, ns) in elems.items():
        lines.append("".join(f"{v:8d}" for v in (eid, pid, *ns)))
    lines += ["*SECTION_SHELL", "         2         2       0.0         3",
              f"{t:10}{t:10}{t:10}{t:10}"]
    for pid in sorted({p for p, _ in elems.values()}):
        lines += ["*PART", f"p{pid}", f"{pid:10d}         2"]
    lines.append(extra_sets.rstrip("\n"))
    lines += ["*CONTACT_AUTOMATIC_SINGLE_SURFACE", side, "*END", ""]
    return "\n".join(line for line in lines if line != "")


# a flat 2x2 grid of nodes at z=0 (ids 1-4) and a parallel one at z=0.4 (ids 5-8);
# 10 x 10 quads, so the single-surface cap of 40% of the edge (4.0) stays above t
_SS_NODES = {1: (0, 0, 0), 2: (10, 0, 0), 3: (10, 10, 0), 4: (0, 10, 0),
             5: (0, 0, 0.4), 6: (10, 0, 0.4), 7: (10, 10, 0.4), 8: (0, 10, 0.4)}


def test_single_surface_flat_sheet_is_clean() -> None:
    # one connected flat quad in a single-surface contact must not self-flag
    txt = _single_surface({1: (5, [1, 2, 3, 4])}, "         5                   3")
    assert PenetrationChecker(read_string(txt)).run().ok


def test_single_surface_self_fold_is_flagged() -> None:
    # two disconnected sheets of the SAME part 0.4 apart (t=1.0) -> self-penetration
    txt = _single_surface({1: (5, [1, 2, 3, 4]), 2: (5, [5, 6, 7, 8])},
                          "         5                   3")
    report = PenetrationChecker(read_string(txt)).run()
    assert report.contacts_checked == 1
    assert len(report.penetrations) == 8
    assert np.isclose(report.worst(1)[0].depth, 0.6)


def test_single_surface_cross_part_set_is_flagged() -> None:
    # two parts in a *SET_PART single surface, 0.4 apart (t=1.0) -> penetration
    sets = "*SET_PART\n        20\n         5         7\n"
    txt = _single_surface({1: (5, [1, 2, 3, 4]), 2: (7, [5, 6, 7, 8])},
                          "        20                   2", extra_sets=sets)
    report = PenetrationChecker(read_string(txt)).run()
    assert report.contacts_checked == 1 and len(report.penetrations) == 8


def test_single_surface_thin_shells_stay_clean() -> None:
    # same fold geometry but thin shells (t=0.2 -> threshold 0.2 < gap 0.4) -> clean
    txt = _single_surface({1: (5, [1, 2, 3, 4]), 2: (5, [5, 6, 7, 8])},
                          "         5                   3", t=0.2)
    assert PenetrationChecker(read_string(txt)).run().ok


def test_shared_boundary_nodes_are_not_penetrations() -> None:
    # slave and master share all nodes (coincident) -> gap 0 everywhere but no
    # penetration should be reported (merged topology, not an overlap)
    txt = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       7       1       2       3       4
*SECTION_SHELL
         2         2       0.0         3
       1.0       1.0       1.0       1.0
*PART
slave
         5         2
*PART
master
         7         2
*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE
         5         7         3         3
*END
"""
    report = PenetrationChecker(read_string(txt)).run()
    assert report.contacts_checked == 1 and report.ok


def _shell_vs_nodeset(gap: float = 0.2, t: float = 1.0) -> str:
    """Two sheets of the SAME part ``gap`` apart, in a *two-sided* contact whose
    master side is a node set (no shell facets: nothing this checker can test)."""
    return f"""*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
       5             0.0             0.0{gap:16}
       6             1.0             0.0{gap:16}
       7             1.0             1.0{gap:16}
       8             0.0             1.0{gap:16}
      99           100.0           100.0           100.0
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       5       5       6       7       8
*SECTION_SHELL
         2         2       0.0         3
{t:10}{t:10}{t:10}{t:10}
*PART
slave
         5         2
*SET_NODE_LIST
         9
        99
*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE
         5         9         3         4
*END
"""


def test_two_sided_contact_without_master_facets_is_skipped_not_self_checked() -> None:
    # the master side is a node set, so the contact cannot be checked. It must be
    # reported as skipped -- not re-read as a self-contact of the slave part, whose
    # two sheets would then be flagged for a contact they have nothing to do with.
    report = PenetrationChecker(read_string(_shell_vs_nodeset())).run()
    assert report.contacts_checked == 0
    assert report.penetrations == []
    assert len(report.skipped) == 1
    assert report.skipped[0].why == "no facets on a side"
    assert report.ok and not report.complete         # found nothing; read nothing
    assert "skipped" in report.summary()


# The global contact: R16 names the whole-model surface by what it *excludes*, not
# by a set -- SURFA "EQ.0: Includes all parts in the case of single surface contact
# types", SURFATYP "EQ.5: Include all non-spot-weld parts (SURFA field is ignored)"
# and "EQ.6: Part set ID for exempted parts. All non-exempted parts ... are
# included". Each names the same surface as the explicit part form.

_NO_SUCH_PART = "*SET_PART\n        30\n         9\n"


def _pens(report):
    return [(p.node, round(p.depth, 9), round(p.gap, 9)) for p in report.penetrations]


_BRANCH = "*SET_PART_TREE\n        40\nbody\n        -5\n"


def test_global_single_surface_forms_find_the_same_fold() -> None:
    elems = {1: (5, [1, 2, 3, 4]), 2: (5, [5, 6, 7, 8])}     # a self-fold, 0.4 apart
    explicit = PenetrationChecker(
        read_string(_single_surface(elems, "         5                   3"))).run()
    assert len(explicit.penetrations) == 8                   # the reference form
    for side in ("         0                   5",           # include all
                 "                              ",           # SURFA blank -> all parts
                 "        30                   6",           # all but the exempted set
                 "        40                   7"):          # a part tree branch
        rep = PenetrationChecker(read_string(
            _single_surface(elems, side, extra_sets=_NO_SUCH_PART + _BRANCH))).run()
        assert rep.contacts_checked == 1, side
        assert not rep.skipped, side
        assert _pens(rep) == _pens(explicit), side


def test_exempted_part_set_is_honoured() -> None:
    # two sheets 0.4 apart, one part each, in an SURFATYP=6 (all-but-exempted) surface
    elems = {1: (5, [1, 2, 3, 4]), 2: (7, [5, 6, 7, 8])}
    both = PenetrationChecker(read_string(
        _single_surface(elems, "        30                   6",
                        extra_sets=_NO_SUCH_PART))).run()
    assert both.contacts_checked == 1 and len(both.penetrations) == 8

    # exempt part 7 and only the flat sheet of part 5 is left -- nothing to hit
    rep = PenetrationChecker(read_string(
        _single_surface(elems, "        30                   6",
                        extra_sets="*SET_PART\n        30\n         7\n"))).run()
    assert rep.contacts_checked == 1 and rep.ok


def test_unresolvable_single_surface_side_is_skipped_not_called_clean() -> None:
    # SURFATYP=7 names a *SET_PART_TREE branch, here one the deck does not define.
    # It must show up as skipped: "0 contact(s) checked -- none" would read as a
    # clean model.
    rep = PenetrationChecker(read_string(_single_surface(
        {1: (5, [1, 2, 3, 4]), 2: (5, [5, 6, 7, 8])}, "        40                   7"))).run()
    assert rep.contacts_checked == 0 and len(rep.skipped) == 1
    assert rep.penetrations == [] and "skipped" in rep.summary()
    assert not rep.complete                          # ok, but nothing was looked at
    assert rep.skipped[0].why == "a side could not be resolved"


def _mismatched_sections(gap: float, *, card3: str = "") -> str:
    """Two 1x1 flat shells as in :func:`_two_shells`, but part 7's section carries
    no usable thickness -- so its nodes have no resolved thickness at all, while it
    still triangulates and is checked."""
    card23 = ("       0.0       0.0       0.0       0.0       0.0         0\n" + card3
              if card3 else "")
    return f"""*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
      11             0.0             0.0{gap:16}
      12             1.0             0.0{gap:16}
      13             1.0             1.0{gap:16}
      14             0.0             1.0{gap:16}
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       7      11      12      13      14
*SECTION_SHELL
         2         2       0.0         3
       1.0       1.0       1.0       1.0
*SECTION_SHELL
         3         2       0.0         3
       0.0       0.0       0.0       0.0
*PART
slave
         5         2
*PART
master
         7         3
*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE
         5         7         3         3
{card23}*END
"""


def test_a_side_with_no_resolved_thickness_is_reported_not_called_clean() -> None:
    # Same geometry both ways: with t=1.0 on both parts the gap of 0.6 is inside
    # the (1+1)/2 threshold and is flagged.
    assert PenetrationChecker(read_string(_two_shells(0.6, t=1.0))).run().penetrations

    # With part 7's section carrying no thickness its nodes resolve to nothing,
    # the threshold collapses to (1+0)/2 and the same overlap goes unreported --
    # so "no penetrations" here must not read as a clean model.
    report = PenetrationChecker(read_string(_mismatched_sections(0.6))).run()
    assert report.contacts_checked == 1
    assert report.ok and not report.complete
    assert {s.why for s in report.skipped} == {"no resolved contact thickness"}
    # once per direction: as the tested side, and as the surface looked at
    assert {s.what.rsplit(", ", 1)[1] for s in report.skipped} == {
        "tested side", "opposing surface"}
    assert "skipped" in report.summary()


def test_a_contact_thickness_override_is_not_a_coverage_gap() -> None:
    # SAST/SBST replace the true thickness outright, so the unresolved nodes cost
    # the check nothing -- reporting them anyway would teach a caller to ignore
    # the list. Card 3 is SFSA, SFSB, SAST, SBST.
    card3 = "       0.0       0.0       1.0       1.0\n"
    report = PenetrationChecker(read_string(_mismatched_sections(0.6, card3=card3))).run()
    assert report.contacts_checked == 1 and report.complete
    assert report.penetrations                      # and the check now finds it


# -- focused: a deck that differs only in where some nodes are ------------------------ #

def _sheet_pairs(gaps, *, single: bool) -> str:
    """One pair of unit sheets per gap, 10 apart in x: part 100 + k at z=0, part
    200 + k at z=gap, t=1.0 (penetrating below a gap of 1.0). ``single``: one global
    single-surface contact; else bottoms (set 1) against tops (set 2)."""
    nodes, elems, parts = [], [], []
    for k, gap in enumerate(gaps):
        for level, z, pid in ((0, 0.0, 100 + k), (1, gap, 200 + k)):
            base = 1000 * k + 10 * level
            for i, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)), start=1):
                nodes.append(f"{base + i:8d}{10.0 * k + x:16}{float(y):16}{z:16}")
            elems.append("".join(f"{v:8d}" for v in (base + 1, pid, *(base + i
                                                                      for i in range(1, 5)))))
            parts += ["*PART", f"p{pid}", f"{pid:10d}         2"]
    bottoms = "".join(f"{100 + k:10d}" for k in range(len(gaps)))
    tops = "".join(f"{200 + k:10d}" for k in range(len(gaps)))
    contact = ("*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         0                   5\n" if single
               else "*SET_PART\n         1\n" + bottoms + "\n*SET_PART\n         2\n" + tops
               + "\n*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         1         2         2"
               "         2\n")
    body = "\n".join(["*KEYWORD", "*NODE", *nodes, "*ELEMENT_SHELL", *elems,
                      "*SECTION_SHELL", "         2         2       0.0         3",
                      "       1.0       1.0       1.0       1.0", *parts])
    return body + "\n" + contact + "*END\n"


def _move_top(deck, k: int, dz: float) -> np.ndarray:
    """Lift the top sheet of pair ``k``; its nodes' coordinates before and after."""
    nids = np.arange(1000 * k + 11, 1000 * k + 15)
    before = deck.graph.node_coordinates_of(nids).copy()
    node = next(kw for kw in deck.keywords if kw.name == "*NODE")
    moved = np.isin(node.table.columns["nid"], nids)
    node.table.columns["z"] = node.table.columns["z"] + dz * moved
    deck.invalidate_graph()
    return np.vstack([before, deck.graph.node_coordinates_of(nids)])


def _key(report):
    return sorted((p.contact, p.node, round(p.depth, 9)) for p in report.penetrations)




@pytest.mark.parametrize("single", [True, False])
def test_a_focused_check_finds_what_a_full_one_does(single) -> None:
    text = _sheet_pairs([0.4, 0.5, 0.6, 2.0], single=single)
    baseline = PenetrationChecker(read_string(text)).run()
    for k, dz in ((0, 1.0), (3, -1.8), (1, 0.2)):         # out of, into, deeper in reach
        deck = read_string(text)
        focus = _move_top(deck, k, dz)
        full = PenetrationChecker(deck).run()
        checker = PenetrationChecker(deck)
        focused = checker.run(focus=focus, baseline=baseline)
        assert _key(focused) == _key(full), (single, k)
        assert focused.skipped == full.skipped
        measured = set().union(*checker._measured.values())
        assert measured and all(1000 * k <= n < 1000 * (k + 1) for n in measured)


def test_nothing_moved_is_the_baseline() -> None:
    deck = read_string(_sheet_pairs([0.4, 2.0], single=True))
    baseline = PenetrationChecker(deck).run()
    again = PenetrationChecker(deck).run(focus=np.empty((0, 3)), baseline=baseline)
    assert _key(again) == _key(baseline)


def test_a_check_with_a_baseline_reports_what_one_without_does() -> None:
    from HBMToolbox.Tools import ChangeCheck

    text = _sheet_pairs([0.4, 0.5, 2.0], single=True)
    before = read_string(text)
    baseline: dict = {}
    for k, dz in ((0, 1.0), (2, -1.8)):
        after = read_string(text)
        _move_top(after, k, dz)
        plain = ChangeCheck(before, after).run()
        cached = ChangeCheck(before, after, baseline=baseline).run()
        assert cached.text() == plain.text().replace(
            "every contact", "every contact, measured near the moved nodes")
        assert "penetration" in baseline and "validation" in baseline


# -- solids ------------------------------------------------------------------------
def _cube(first_node: int, eid: int, pid: int, origin, size: float = 1.0) -> str:
    """One hex of edge ``size`` at ``origin``: its nodes and its element."""
    x0, y0, z0 = origin
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    nodes = "".join(f"{first_node + i:8d}{x0 + size * a:16.6f}{y0 + size * b:16.6f}"
                    f"{z0 + size * c:16.6f}\n" for i, (a, b, c) in enumerate(corners))
    element = f"{eid:8d}{pid:8d}" + "".join(f"{first_node + i:8d}" for i in range(8))
    return nodes, element + "\n"


def _solids(*cubes, contact: str) -> str:
    nodes, elements = zip(*cubes, strict=True)
    pids = sorted({int(e.split()[1]) for e in elements})
    parts = "".join(f"*PART\np{p}\n{p:10d}         1         1\n" for p in pids)
    return ("*KEYWORD\n*NODE\n" + "".join(nodes) + "*ELEMENT_SOLID\n" + "".join(elements)
            + "*SECTION_SOLID\n         1         1\n"
            + "*MAT_ELASTIC\n         1   7.8e-06     210.0       0.3\n"
            + parts + contact + "*END\n")


_PART_TO_PART = "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         1         2         3         3\n"
_GLOBAL = "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         0         0         5\n"
_INSET = _cube(11, 2, 2, (0.25, 0.25, 0.8), size=0.5)


def test_a_solid_inside_another_solid_is_a_penetration() -> None:
    # part 2's bottom face sits 0.2 inside part 1 (0.25 in from its sides)
    deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), _INSET, contact=_PART_TO_PART))
    report = PenetrationChecker(deck).run()
    assert report.contacts_checked == 1 and report.complete
    by_node = {p.node: p for p in report.penetrations}
    assert set(by_node) == {11, 12, 13, 14}         # part 1's corners are outside 2
    for node in (11, 12, 13, 14):
        assert by_node[node].depth == pytest.approx(0.2)
        assert by_node[node].gap == pytest.approx(-0.2)


def test_solids_apart_or_touching_are_clean() -> None:
    for z in (1.1, 1.0):
        deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)),
                                   _cube(11, 2, 2, (0, 0, z)), contact=_PART_TO_PART))
        report = PenetrationChecker(deck).run()
        assert report.contacts_checked == 1 and report.ok and report.complete, z


def test_a_node_off_a_solids_edge_or_corner_is_not_inside_it() -> None:
    # part 2 sits diagonally off part 1's top edge and corner: every nearest point
    # on part 1 is an edge or a corner, where the facet normal alone is ambiguous
    for origin in ((1.05, 0.0, 1.05), (1.05, 1.05, 1.05), (-1.05, -1.05, 1.05)):
        deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)),
                                   _cube(11, 2, 2, origin), contact=_PART_TO_PART))
        assert PenetrationChecker(deck).run().ok, origin
    # and one pushed in past the corner is inside
    deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)),
                               _cube(11, 2, 2, (0.9, 0.9, 0.9)), contact=_PART_TO_PART))
    [pen] = PenetrationChecker(deck).run().penetrations[:1]
    assert pen.depth == pytest.approx(0.1)


def test_the_global_contact_finds_overlapping_solids_and_not_a_solid_alone() -> None:
    alone = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), contact=_GLOBAL))
    report = PenetrationChecker(alone).run()
    assert report.contacts_checked == 1 and report.ok and report.complete
    overlap = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), _INSET, contact=_GLOBAL))
    assert {p.node for p in PenetrationChecker(overlap).run().penetrations} == \
        {11, 12, 13, 14}


def test_solid_parts_that_share_a_face_do_not_penetrate_each_other() -> None:
    # part 2 is stacked on part 1 through part 1's own top nodes
    nodes, _ = _cube(11, 2, 2, (0, 0, 1))
    top = "".join(line for line in nodes.splitlines(keepends=True)
                  if int(line[:8]) >= 15)
    element = f"{2:8d}{2:8d}{5:8d}{6:8d}{7:8d}{8:8d}{15:8d}{16:8d}{17:8d}{18:8d}\n"
    report = PenetrationChecker(read_string(_solids(
        _cube(1, 1, 1, (0, 0, 0)), (top, element), contact=_GLOBAL))).run()
    assert report.ok and report.complete


def test_a_shell_inside_a_solid_penetrates_by_its_half_thickness_and_depth() -> None:
    nodes, element = _cube(1, 1, 1, (0, 0, 0))
    plate = ("*NODE\n" + "".join(f"{21 + i:8d}{x:16.6f}{y:16.6f}{0.9:16.6f}\n"
                                 for i, (x, y) in enumerate(
                                     [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]))
             + "*SECTION_SHELL\n         2         2\n       0.1       0.1       0.1       0.1\n"
             + "*PART\nplate\n         2         2         1\n"
             + "*ELEMENT_SHELL\n       5       2      21      22      23      24\n")
    deck = read_string("*KEYWORD\n*NODE\n" + nodes + "*ELEMENT_SOLID\n" + element
                       + "*SECTION_SOLID\n         1         1\n"
                       + "*MAT_ELASTIC\n         1   7.8e-06     210.0       0.3\n"
                       + "*PART\nblock\n         1         1         1\n"
                       + plate + _PART_TO_PART + "*END\n")
    report = PenetrationChecker(deck).run()
    depth = {p.node: p.depth for p in report.penetrations}
    for node in (21, 22, 23, 24):                   # 0.1 deep + half of 0.1
        assert depth[node] == pytest.approx(0.15)
    assert report.complete


def test_a_tetrahedron_has_a_closed_surface_too() -> None:
    # N1 N2 N3 N4 N4 N4 N4 N4, as LS-DYNA writes a tet: faces collapse to triangles
    tet = ("".join(f"{1 + i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for i, (x, y, z) in
                   enumerate([(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)])),
           f"{1:8d}{1:8d}" + "".join(f"{n:8d}" for n in (1, 2, 3, 4, 4, 4, 4, 4)) + "\n")
    inside = _cube(11, 2, 2, (0.2, 0.2, -0.9), size=1.0)     # top face at z = 0.1
    report = PenetrationChecker(read_string(_solids(tet, inside,
                                                    contact=_PART_TO_PART))).run()
    depth = {p.node: p.depth for p in report.penetrations}
    assert set(depth) == {15, 16, 18}          # (1.2, 1.2, 0.1) is past the slope
    assert depth[15] == pytest.approx(0.1)


def test_a_shell_thickness_override_does_not_thicken_a_solid() -> None:
    # SAST / SBST "apply only to contact with shell elements": two solids 0.1 apart
    # stay clean under a contact thickness of 1.0 that would close the gap on shells
    contact = (_PART_TO_PART + "       0.0       0.0       0.0       0.0       0.0         0\n"
               "       1.0       1.0       1.0       1.0       2.0       2.0\n")
    deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), _cube(11, 2, 2, (0, 0, 1.1)),
                               contact=contact))
    report = PenetrationChecker(deck).run()
    assert report.contacts_checked == 1 and report.ok and report.complete


def _tet(layout) -> tuple[str, str]:
    """A tet over (0,0,0), (2,0,0), (0,2,0), (0,0,2), written in ``layout``."""
    nodes = "".join(f"{1 + i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for i, (x, y, z) in
                    enumerate([(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)]))
    return nodes, f"{1:8d}{1:8d}" + "".join(f"{n:8d}" for n in layout) + "\n"


def test_both_tetrahedron_layouts_give_its_four_faces() -> None:
    for layout in ((1, 2, 3, 4, 4, 4, 4, 4), (1, 2, 3, 3, 4, 4, 4, 4)):
        checker = PenetrationChecker(read_string(_solids(_tet(layout), contact=_GLOBAL)))
        skin = checker._solid_skins([1])[1]
        assert sorted(map(sorted, skin.tris.tolist())) == \
            [[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]], layout


def test_a_ten_node_tet_is_a_tet_not_a_hex() -> None:
    # n1..n4 corners, n5..n10 mid-side: its surface is its four corner triangles
    corners = [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (0, 1, 1)]
    nodes = "".join(f"{1 + i:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n"
                    for i, (x, y, z) in enumerate(corners))
    element = f"{1:8d}{1:8d}\n" + "".join(f"{n:8d}" for n in range(1, 11)) + "\n"
    deck = read_string(_solids((nodes, element), contact=_GLOBAL))
    skin = PenetrationChecker(deck)._solid_skins([1])[1]
    assert sorted(map(sorted, skin.tris.tolist())) == \
        [[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]]
    assert bool(skin.closed.all())
    faces = _solid_faces(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]))
    assert sorted(map(sorted, faces[:, :3].tolist())) == \
        [[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]]


def test_a_hex_under_two_tets_has_no_inner_double_layer() -> None:
    # A pyramid roof of two tets on the hex's top quad, no pyramid element between:
    # the quad and the two triangles cover one patch and none of them is surface.
    hex_nodes, hex_element = _cube(1, 1, 1, (0, 0, 0))
    apex = f"{9:8d}{0.5:16.6f}{0.5:16.6f}{1.5:16.6f}\n"
    tets = "".join(f"{eid:8d}{1:8d}" + "".join(f"{n:8d}" for n in (a, b, c, 9, 9, 9, 9, 9))
                   + "\n" for eid, (a, b, c) in ((2, (5, 6, 7)), (3, (5, 7, 8))))
    probe = _cube(11, 4, 2, (0.3, 0.3, 1.02), size=0.05)
    deck = read_string(_solids((hex_nodes + apex, hex_element + tets), probe,
                               contact=_PART_TO_PART))
    checker = PenetrationChecker(deck)
    assert len(checker._solid_skins([1])[1].tris) == 5 * 2 + 4
    inside = {p.node for p in checker.run().penetrations if p.gap < 0}
    assert {11, 12, 13, 14} <= inside                # the probe's bottom, in the roof


# -- beams -------------------------------------------------------------------------
def _beam_over_plate(height: float, section: str) -> str:
    """A 0.2 shell plate (part 1, z = 0) and a beam (part 2) at z = ``height``,
    in a *CONTACT_AUTOMATIC_BEAMS_TO_SURFACE (beams SURFA, plate SURFB)."""
    return ("*KEYWORD\n*NODE\n"
            + "".join(f"{1 + i:8d}{x:16.6f}{y:16.6f}{0.0:16.6f}\n" for i, (x, y) in
                      enumerate([(0, 0), (4, 0), (4, 4), (0, 4)]))
            + f"{11:8d}{1.0:16.6f}{2.0:16.6f}{height:16.6f}\n"
            + f"{12:8d}{3.0:16.6f}{2.0:16.6f}{height:16.6f}\n"
            + "*SECTION_SHELL\n         1         2\n       0.2       0.2       0.2       0.2\n"
            + "*SECTION_BEAM\n" + section
            + "*MAT_ELASTIC\n         1   7.8e-06     210.0       0.3\n"
            + "*PART\nplate\n         1         1         1\n"
            + "*PART\nbeam\n         2         2         1\n"
            + "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
            + "*ELEMENT_BEAM\n       5       2      11      12\n"
            + "*CONTACT_AUTOMATIC_BEAMS_TO_SURFACE\n         2         1         3         3\n"
            + "*END\n")


_RESULTANT = "         2         2\n" + f"{4.0:10.6f}\n"      # A = 4: diameter 2


def test_a_beam_is_as_thick_as_its_contact_cylinder() -> None:
    # R16 theory 30.22: diameter sqrt(A) = 2, radius 1: in contact below 1 + 0.2/2
    clean = PenetrationChecker(read_string(_beam_over_plate(1.2, _RESULTANT))).run()
    assert clean.contacts_checked == 1 and clean.ok and clean.complete
    report = PenetrationChecker(read_string(_beam_over_plate(0.9, _RESULTANT))).run()
    assert {p.node for p in report.penetrations} == {11, 12}
    assert report.penetrations[0].depth == pytest.approx(0.2)
    assert report.penetrations[0].slave_thickness == pytest.approx(2.0)


def test_the_contact_cylinder_fills_the_box_round_the_section() -> None:
    from HBMToolbox.Tools.penetration import beam_contact_radius

    def radius(card1: str, card2: str) -> float:
        deck = read_string(f"*KEYWORD\n*SECTION_BEAM\n{card1}\n{card2}\n*END\n")
        return beam_contact_radius(deck.filter("*SECTION_BEAM")[0])

    assert radius("         1         1       0.0       0.0       0.0",
                  "       2.0       2.0       1.0       1.0") == \
        pytest.approx(0.5 * np.sqrt(2.0))                     # a 2 x 1 rectangle
    assert radius("         1         1       0.0       0.0       1.0",
                  "       3.0       3.0       2.0       2.0") == pytest.approx(1.5)
    assert radius("         1         6",                    # discrete: sqrt(CA)
                  "       1.0       0.0         0       9.0") == pytest.approx(1.5)
    assert np.isnan(radius("         1         6", "       1.0"))   # no CA


def test_a_beam_without_a_radius_is_reported_not_taken_as_thin() -> None:
    discrete = "         2         6\n       1.0\n"
    report = PenetrationChecker(read_string(_beam_over_plate(0.9, discrete))).run()
    assert report.contacts_checked == 1 and not report.complete
    assert {s.why for s in report.skipped} == {"no resolved contact thickness"}


def test_a_one_way_contact_checks_only_surfa_nodes() -> None:
    # The plate (SURFB) has no nodes near the beam's surface anyway; what matters
    # is that the contact is checked at all with a SURFA that has no facets.
    report = PenetrationChecker(read_string(_beam_over_plate(0.9, _RESULTANT))).run()
    assert report.contacts_checked == 1 and not report.skipped


def test_the_answer_does_not_depend_on_how_the_pairs_are_batched(monkeypatch) -> None:
    # Batches are sized on the pairs per node the previous one found; one node per
    # batch and a cap of one pair must give the same penetrations as one batch.
    from HBMToolbox.Tools import penetration

    deck_text = _solids(_cube(1, 1, 1, (0, 0, 0)), _INSET, contact=_GLOBAL)
    whole = _pens(PenetrationChecker(read_string(deck_text)).run())
    monkeypatch.setattr(penetration, "_FIRST_BATCH", 1)
    monkeypatch.setattr(penetration, "_PAIR_CAP", 1)
    monkeypatch.setattr(penetration, "_SELF_NODE_BATCH", 1)
    assert _pens(PenetrationChecker(read_string(deck_text)).run()) == whole
    assert whole


# -- segment-set sides ---------------------------------------------------------------
def _segment_side(segment, *, extra: str = "") -> str:
    """The inset cube (part 2) against a segment set on part 1's top face."""
    contact = ("*SET_SEGMENT\n        40\n" + "".join(f"{n:10d}" for n in segment) + "\n"
               + "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         2        40         3"
               "         0\n")
    return _solids(_cube(1, 1, 1, (0, 0, 0)), _INSET, contact=contact + extra)


def test_a_segment_on_a_solid_face_is_that_face_whichever_way_it_is_listed() -> None:
    for segment in ((5, 6, 7, 8), (8, 7, 6, 5)):
        report = PenetrationChecker(read_string(_segment_side(segment))).run()
        assert report.contacts_checked == 1 and report.complete, segment
        inside = {p.node for p in report.penetrations if p.gap < 0}
        assert inside == {11, 12, 13, 14}, segment


def test_a_segment_on_nothing_is_reported_not_taken_as_thin() -> None:
    text = _segment_side((5, 6, 7, 8)).replace(
        "        40\n         5         6         7         8\n",
        "        40\n         5         6         7        99\n")
    text = text.replace("*ELEMENT_SOLID", f"*NODE\n{99:8d}{0.0:16.6f}{1.0:16.6f}{1.0:16.6f}\n"
                        "*ELEMENT_SOLID", 1)
    report = PenetrationChecker(read_string(text)).run()
    assert report.contacts_checked == 1 and not report.complete
    assert {s.why for s in report.skipped} == {"no resolved contact thickness"}


# -- edges -------------------------------------------------------------------------
def _deck(nodes: dict, shells=(), beams=(), contact: str = "") -> str:
    """Parts: 1 shell (t 0.2), 2 and 3 beams of A = 1 (contact diameter 1)."""
    text = "*KEYWORD\n*NODE\n" + "".join(
        f"{n:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for n, (x, y, z) in nodes.items())
    text += ("*SECTION_SHELL\n         1         2\n       0.2       0.2       0.2       0.2\n"
             "*SECTION_BEAM\n         2         2\n       1.0\n"
             "*MAT_ELASTIC\n         1   7.8e-06     210.0       0.3\n"
             "*PART\nplate\n         1         1         1\n"
             "*PART\nbeamA\n         2         2         1\n"
             "*PART\nbeamB\n         3         2         1\n")
    if shells:
        text += "*ELEMENT_SHELL\n" + "".join(
            f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn) + "\n"
            for eid, pid, conn in shells)
    if beams:
        text += "*ELEMENT_BEAM\n" + "".join(
            f"{eid:8d}{pid:8d}{a:8d}{b:8d}\n" for eid, pid, a, b in beams)
    return text + contact + "*END\n"


_GENERAL = "*CONTACT_AUTOMATIC_GENERAL\n         0         0         5\n"
_SINGLE = "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         0         0         5\n"
_EDGE = "*CONTACT_SINGLE_EDGE\n         0         0         5\n"


def _crossing_beams(height: float, contact: str) -> str:
    nodes = {1: (-2, 0, 0), 2: (2, 0, 0), 3: (0, -2, height), 4: (0, 2, height)}
    return _deck(nodes, beams=((1, 2, 1, 2), (2, 3, 3, 4)), contact=contact)


def test_crossing_beams_are_found_along_their_length() -> None:
    # radii 0.5 + 0.5; every node is 2 away from the other beam
    report = PenetrationChecker(read_string(_crossing_beams(0.8, _GENERAL))).run()
    assert report.contacts_checked == 1
    edges = {p.edge: p for p in report.penetrations}
    assert set(edges) == {(1, 2), (3, 4)}
    assert edges[(1, 2)].depth == pytest.approx(0.2)
    assert edges[(1, 2)].against == (3, 4)
    assert "1 edge(s)" not in report.summary() and "2 edge(s)" in report.summary()
    assert PenetrationChecker(read_string(_crossing_beams(1.2, _GENERAL))).run().ok


def test_a_contact_without_edge_treatment_does_not_look_along_edges() -> None:
    # AUTOMATIC_SINGLE_SURFACE checks nodes against faces, and beams have none:
    # the contact is named as not checked, and nothing is found along the edges
    report = PenetrationChecker(read_string(_crossing_beams(0.8, _SINGLE))).run()
    assert not report.penetrations and not report.complete
    assert report.skipped[0].why == "no facets on a side"


def test_a_beam_through_a_shell_is_an_intersection_not_a_penetration() -> None:
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (4, 4, 0), 4: (0, 4, 0),
             11: (2, 2, -1), 12: (2, 2, 1)}
    text = _deck(nodes, shells=((1, 1, (1, 2, 3, 4)),), beams=((5, 2, 11, 12),),
                 contact=_GENERAL)
    report = PenetrationChecker(read_string(text)).run()
    [crossing] = report.intersections
    assert crossing.edge == (11, 12) and set(crossing.facet) <= {1, 2, 3, 4}
    assert crossing.point == pytest.approx((2.0, 2.0, 0.0))
    # the nodes are 1 from the plate, and the crossing is not counted twice
    assert not report.penetrations
    assert "1 edge intersection(s)" in report.summary() and not report.ok


def _crossing_plates(height: float) -> str:
    """Plate 1 flat at z=0; plate 2 upright in the plane y=0.5, its lower edge
    at z=``height`` -- through plate 1 when negative."""
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
             5: (0.2, 0.5, height), 6: (0.8, 0.5, height), 7: (0.8, 0.5, height + 1),
             8: (0.2, 0.5, height + 1)}
    contact = ("*PART\nupright\n         4         1         1\n"
               "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         1         4         3"
               "         3\n")
    return _deck(nodes, shells=((1, 1, (1, 2, 3, 4)), (2, 4, (5, 6, 7, 8))),
                 contact=contact)


def test_plates_that_cross_are_reported_in_any_contact() -> None:
    report = PenetrationChecker(read_string(_crossing_plates(-0.3))).run()
    # plate 2's two upright edges pass through plate 1
    assert {frozenset(x.edge) for x in report.intersections} >= {
        frozenset((5, 8)), frozenset((6, 7))}
    assert all(x.point[2] == pytest.approx(0.0) for x in report.intersections)


def test_an_edge_that_only_reaches_the_surface_is_not_an_intersection() -> None:
    touching = PenetrationChecker(read_string(_crossing_plates(0.0))).run()
    assert not touching.intersections              # ends on it: a penetration matter
    clear = PenetrationChecker(read_string(_crossing_plates(0.5))).run()
    assert not clear.intersections


def _roof_and_probe(end, far) -> str:
    """A roof (part 5) ridged along x=0, z=-|x|, and a triangle (part 7) in the
    plane y=0.5 whose edge 11-12 runs from ``end`` to ``far`` (x, z)."""
    (x1, z1), (x2, z2) = end, far
    return f"""*KEYWORD
*NODE
       1            -1.0             0.0            -1.0
       2             0.0             0.0             0.0
       3             0.0             1.0             0.0
       4            -1.0             1.0            -1.0
       5             1.0             0.0            -1.0
       6             1.0             1.0            -1.0
      11{x1:16}             0.5{z1:16}
      12{x2:16}             0.5{z2:16}
      13             0.0             0.5             3.0
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       5       2       5       6       3
       3       7      11      12      13      13
*SECTION_SHELL
         2         2       0.0         3
      0.01      0.01      0.01      0.01
*PART
roof
         5         2
*PART
probe
         7         2
*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE
         5         7         3         3
*END
"""


def test_an_edge_that_grazes_a_ridge_is_not_an_intersection() -> None:
    # 11-12 meets the roof only at its ridge, from above: both facets there
    # report a hit on their border, and neither is a crossing
    report = PenetrationChecker(read_string(_roof_and_probe((-1.0, 0.5),
                                                            (1.0, -0.5)))).run()
    assert frozenset((11, 12)) not in {frozenset(x.edge) for x in report.intersections}


def test_an_edge_through_a_ridge_is_one_intersection() -> None:
    # 11-12 goes through the ridge point from above the roof to below it
    report = PenetrationChecker(read_string(_roof_and_probe((-0.5, 1.0),
                                                            (0.5, -1.0)))).run()
    [through] = [x for x in report.intersections if frozenset(x.edge) == {11, 12}]
    assert through.point == pytest.approx((0.0, 0.5, 0.0))
    assert set(through.facet) <= {1, 2, 3, 5, 6}


def test_single_edge_finds_shell_edges_that_face_each_other() -> None:
    def plates(gap):
        nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
                 5: (1 + gap, 0, 0), 6: (2 + gap, 0, 0), 7: (2 + gap, 1, 0),
                 8: (1 + gap, 1, 0)}
        return _deck(nodes, shells=((1, 1, (1, 2, 3, 4)), (2, 1, (5, 6, 7, 8))),
                     contact=_EDGE)
    report = PenetrationChecker(read_string(plates(0.05))).run()
    edges = {frozenset(p.edge): p.depth for p in report.penetrations}
    assert edges == {frozenset((2, 3)): pytest.approx(0.15),
                     frozenset((5, 8)): pytest.approx(0.15)}
    assert PenetrationChecker(read_string(plates(0.25))).run().ok


def test_single_edge_skips_edges_that_do_not_face_each_other() -> None:
    # two plates stacked 0.05 apart: their edges are near, but point the same way
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
             5: (0, 0, 0.05), 6: (1, 0, 0.05), 7: (1, 1, 0.05), 8: (0, 1, 0.05)}
    text = _deck(nodes, shells=((1, 1, (1, 2, 3, 4)), (2, 1, (5, 6, 7, 8))),
                 contact=_EDGE)
    assert PenetrationChecker(read_string(text)).run().ok


def test_a_focused_run_checks_edges_whole_and_keeps_none_from_the_baseline() -> None:
    deck = read_string(_crossing_beams(0.8, _GENERAL))
    baseline = PenetrationChecker(deck).run()
    focused = PenetrationChecker(deck).run(focus=np.zeros((0, 3)), baseline=baseline)
    key = sorted((p.node, p.edge, round(p.depth, 9)) for p in baseline.penetrations)
    assert sorted((p.node, p.edge, round(p.depth, 9))
                  for p in focused.penetrations) == key


def test_a_single_surface_caps_the_shell_thickness_at_40_percent_of_the_edge() -> None:
    # R16 *CONTROL_CONTACT: single-surface default thickness = min(t, 0.4 x shortest
    # edge). 1 x 1 quads of t = 1.0, 0.4 apart: capped at 0.4, they only touch.
    small = {n: (x / 10.0, y / 10.0, z) for n, (x, y, z) in _SS_NODES.items()}
    elems = {1: (5, [1, 2, 3, 4]), 2: (5, [5, 6, 7, 8])}
    text = _single_surface(elems, "         5                   3")
    for n, (x, y, z) in _SS_NODES.items():
        text = text.replace(f"{n:8d}{x:16}{y:16}{z:16}",
                            f"{n:8d}{small[n][0]:16}{small[n][1]:16}{small[n][2]:16}")
    assert PenetrationChecker(read_string(text)).run().ok
    # a stated SAST replaces the default, and is not capped
    sst = text.replace("*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         5                   3",
                       "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n         5                   3\n"
                       "       0.0       0.0       0.0       0.0       0.0         0\n"
                       "       1.0       1.0       1.0       1.0")
    assert len(PenetrationChecker(read_string(sst)).run().penetrations) == 8
    # and SSTHK = 1 turns the cap off
    ssthk = text.replace("*END", "*CONTROL_CONTACT\n       0.1       0.0         2"
                         "         0         0         0         0         0\n"
                         "         0         0         0         0       0.0         1"
                         "         0         0\n*END")                   # SSTHK is 6th
    assert len(PenetrationChecker(read_string(ssthk)).run().penetrations) == 8


def test_an_edge_that_ends_on_a_surface_is_a_penetration() -> None:
    # A beam standing on a plate: it touches (gap 0) and does not pass through,
    # so it is neither dropped nor an intersection -- it penetrates by r + t/2.
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (4, 4, 0), 4: (0, 4, 0),
             11: (2, 2, 0), 12: (2, 2, 3)}
    text = _deck(nodes, shells=((1, 1, (1, 2, 3, 4)),), beams=((5, 2, 11, 12),),
                 contact=_GENERAL)
    report = PenetrationChecker(read_string(text)).run()
    assert not report.intersections
    [edge] = [p for p in report.penetrations if p.edge == (11, 12)]
    assert edge.gap == pytest.approx(0.0) and edge.depth == pytest.approx(0.6)


def test_a_parameter_in_a_beam_section_gives_no_radius_rather_than_an_error() -> None:
    from HBMToolbox.Tools.penetration import beam_contact_radius

    deck = read_string("*KEYWORD\n*PARAMETER\nR   W   2.0\n*SECTION_BEAM\n"
                       "         1         1       0.0       0.0       0.0\n"
                       "      &W         2.0       1.0       1.0\n*END\n")
    # TS1 stays a parameter reference, which has no number to take the root of
    assert np.isnan(beam_contact_radius(deck.filter("*SECTION_BEAM")[0]))


def test_surfb_of_all_parts_with_a_blank_id_is_still_two_sided() -> None:
    # SURFBTYP 5: "Include all non-spot-weld parts (SURFB field is ignored)" --
    # blank SURFB then must not read as a single-surface contact of SURFA alone
    two = _two_shells(0.6, t=1.0).replace(
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         7         3         3",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         0         3         5")
    report = PenetrationChecker(read_string(two)).run()
    assert report.contacts_checked == 1
    assert {p.node for p in report.penetrations} >= {11, 12, 13, 14}


def test_a_focused_run_finds_the_same_intersections_as_a_full_one() -> None:
    deck = read_string(_crossing_plates(-0.3))
    baseline = PenetrationChecker(deck).run()
    assert baseline.intersections

    def key(report):
        found = [(tuple(sorted(x.edge)), x.facet) for x in report.intersections]
        assert len(found) == len(set(found))            # none twice
        return set(found)

    def moved(nodes, dz):
        before = deck.graph.node_coordinates_of(nodes).copy()
        after = before + np.array([0.0, 0.0, dz])
        deck.geometry.overlay(np.asarray(nodes), after)
        return np.vstack([before, after])

    # a node far from the crossing moves: the crossings are the baseline's
    focus = moved([3], 0.01)
    focused = PenetrationChecker(deck).run(focus=focus, baseline=baseline)
    assert key(focused) == key(PenetrationChecker(deck).run()) == key(baseline)
    # the upright plate is lifted clear: the crossings go, focused as in full
    focus = moved([5, 6, 7, 8], 0.8)
    focused = PenetrationChecker(deck).run(focus=focus, baseline=baseline)
    assert key(focused) == key(PenetrationChecker(deck).run()) == set()


def test_ids_and_thicknesses_given_as_parameters() -> None:
    # An HBM numbers parts, sections and contact sides through *PARAMETER: the
    # check read "&sec" as a section id and failed (float() of a ParameterRef).
    text = _two_shells(0.5, contact_card3=f"{'':40}{'&sf':>10}{'&sf':>10}\n")
    text = text.replace("*NODE", "*PARAMETER\nIps,5\nIpm,7\nIsec,2\nRthk,1.0\nRsf,2.0\n*NODE", 1)
    text = text.replace("         5         2\n", "&ps,&sec\n")
    text = text.replace("         7         2\n", "&pm,&sec\n")
    text = text.replace("         2         2       0.0         3\n", "&sec,2,0.0,3\n")
    text = text.replace(f"{1.0:10}" * 4 + "\n", "&thk,&thk,&thk,&thk\n")
    text = text.replace("         5         7         3         3\n", "&ps,&pm,3,3\n")
    deck = read_string(text)
    assert deck.graph.parts.get(5) is deck.graph.parts[deck.part(5)["pid"]]
    report = PenetrationChecker(deck).run()
    assert report.contacts_checked == 1 and not report.skipped
    # thickness 1.0 scaled by SFSAT = SFSBT = 2: 2.0 apart is needed, 0.5 is there
    assert report.penetrations
    assert all(p.slave_thickness == pytest.approx(2.0) for p in report.penetrations)


# -- reported bugs: containment, borders, identity, overlap, scale, N4 = 0 -------------
@pytest.mark.parametrize("far", [0, 3])
def test_a_solid_enclosed_in_another_is_found_whatever_else_is_in_the_part(far) -> None:
    # part 2's cube lies 4 deep inside part 1's; small solids of part 1 far away
    # must not shorten the search that finds it (it was a global median of facets)
    cubes = [_cube(1, 1, 1, (0, 0, 0), size=10.0),
             _cube(11, 2, 2, (4.0, 4.0, 4.0), size=1.0)]
    cubes += [_cube(21 + 10 * k, 3 + k, 1, (100.0 + 5 * k, 0, 0), size=0.2)
              for k in range(far)]
    report = PenetrationChecker(read_string(_solids(*cubes, contact=_PART_TO_PART))).run()
    assert {p.node for p in report.penetrations} == set(range(11, 19))
    assert not report.ok and report.complete
    assert all(p.depth == pytest.approx(4.0) for p in report.penetrations if p.node == 11)


def _beam_over_quad() -> str:
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (4, 4, 0), 4: (0, 4, 0),
             11: (2, 2, -1), 12: (2, 2, 1)}
    return _deck(nodes, shells=((1, 1, (1, 2, 3, 4)),), beams=((5, 2, 11, 12),),
                 contact=_GENERAL)


@pytest.mark.parametrize("corner, to", [(2, (5.0, -1.0, 0.0)), (4, (-1.0, 5.0, 0.0))])
def test_a_focused_run_decides_a_crossing_on_a_shared_border_as_a_full_one(corner, to) -> None:
    # the beam pierces the quad exactly on its fan diagonal 1-3; another corner moves
    # within the plane, so only one of the two triangles has a moved node
    deck = read_string(_beam_over_quad())
    baseline = PenetrationChecker(deck).run()
    assert len(baseline.intersections) == 1
    before = deck.graph.node_coordinates_of([corner]).copy()
    deck.geometry.overlay(np.array([corner]), np.array([to]))
    focus = np.vstack([before, [to]])
    full = PenetrationChecker(deck).run()
    focused = PenetrationChecker(deck).run(focus=focus, baseline=baseline)
    assert len(full.intersections) == 1
    assert [x.edge for x in focused.intersections] == [x.edge for x in full.intersections]


def _same_name_contacts() -> str:
    """Slave sheet 5 (z=0); a big master 7 above it, a small thin master 8 below its
    corner. Two untitled contacts of one kind, with the one slave side."""
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
             11: (-1.5, -1.5, 0.4), 12: (2.5, -1.5, 0.4), 13: (2.5, 2.5, 0.4),
             14: (-1.5, 2.5, 0.4),
             21: (0, 0, -0.4), 22: (0.2, 0, -0.4), 23: (0.2, 0.2, -0.4),
             24: (0, 0.2, -0.4)}
    text = "*KEYWORD\n*NODE\n" + "".join(
        f"{n:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for n, (x, y, z) in nodes.items())
    text += ("*ELEMENT_SHELL\n       1       5       1       2       3       4\n"
             "       2       7      11      12      13      14\n"
             "       3       8      21      22      23      24\n"
             "*SECTION_SHELL\n         1         2\n       1.0       1.0       1.0       1.0\n"
             "*SECTION_SHELL\n         2         2\n       0.1       0.1       0.1       0.1\n"
             "*PART\nslave\n         5         1\n*PART\nbig\n         7         1\n"
             "*PART\nsmall\n         8         2\n")
    for master in (7, 8):
        text += ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
                 f"         5{master:10d}         3         3\n")
    return text + "*END\n"


def test_untitled_contacts_of_one_kind_keep_their_results_in_a_focused_run() -> None:
    deck = read_string(_same_name_contacts())
    baseline = PenetrationChecker(deck).run()
    assert baseline.contacts_checked == 2
    assert len({p.contact for p in baseline.penetrations}) == 1       # one display name
    before = deck.graph.node_coordinates_of([13]).copy()
    to = np.array([[2.5, 2.5, 2.4]])
    deck.geometry.overlay(np.array([13]), to)
    focus = np.vstack([before, to])
    full = PenetrationChecker(deck).run()
    focused = PenetrationChecker(deck).run(focus=focus, baseline=baseline)

    def key(report):
        return sorted((p.contact_index, p.node, round(p.depth, 9))
                      for p in report.penetrations)
    assert key(focused) == key(full)
    assert {p.contact_index for p in baseline.penetrations} == {0, 1}
    assert full.penetrations


def test_a_node_on_both_sides_is_still_checked_against_the_other_parts() -> None:
    # SURFB is every part, SURFA's own among them: part 5's nodes are on both sides
    # and part 7 lies within thickness of them; its own part does not count
    base = _two_shells(0.4, t=1.0)
    one_way = base.replace(
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         7         3         3",
        "*CONTACT_AUTOMATIC_NODES_TO_SURFACE\n         5         0         3         5")
    report = PenetrationChecker(read_string(one_way)).run()
    assert {p.node for p in report.penetrations} == {1, 2, 3, 4}
    two_way = base.replace(
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         7         3         3",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         0         3         5")
    report = PenetrationChecker(read_string(two_way)).run()
    assert {p.node for p in report.penetrations} == {1, 2, 3, 4, 11, 12, 13, 14}


def test_crossings_of_one_edge_stay_apart_beside_a_huge_facet() -> None:
    # a beam through two stacked quads, each on its fan diagonal: two crossings,
    # however large another facet of the surface is
    def deck(huge: bool) -> str:
        nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (4, 4, 0), 4: (0, 4, 0),
                 5: (0, 0, 0.5), 6: (4, 0, 0.5), 7: (4, 4, 0.5), 8: (0, 4, 0.5),
                 11: (2, 2, -1), 12: (2, 2, 2)}
        shells = [(1, 1, (1, 2, 3, 4)), (2, 1, (5, 6, 7, 8))]
        if huge:
            nodes.update({21: (0, 0, 50), 22: (2e6, 0, 50), 23: (0, 2e6, 50)})
            shells.append((3, 1, (21, 22, 23, 23)))
        return _deck(nodes, shells=shells, beams=((9, 2, 11, 12),), contact=_GENERAL)
    for huge in (False, True):
        report = PenetrationChecker(read_string(deck(huge))).run()
        assert [x.point[2] for x in sorted(report.intersections,
                                           key=lambda x: x.point[2])] == \
            pytest.approx([0.0, 0.5]), huge


def test_a_triangle_written_with_n4_zero_works_under_automatic_general() -> None:
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (0, 4, 0), 11: (0, 0, 0.1), 12: (4, 0, 0.1),
             13: (0, 4, 0.1)}
    full = {}
    for n4 in (0, 3):
        shells = ((1, 1, (1, 2, 3, n4)), (2, 4, (11, 12, 13, 13 if n4 else 0)))
        text = _deck(nodes, shells=shells, contact=_GENERAL)
        text = text.replace("*PART\nbeamA", "*PART\nplate2\n         4         1         1\n"
                            "*PART\nbeamA")
        full[n4] = PenetrationChecker(read_string(text)).run()
    assert full[0].contacts_checked == 1
    def key(report):
        return sorted((p.node, p.edge or (), round(p.depth, 9)) for p in report.penetrations)
    assert key(full[0]) == key(full[3]) and any(p.edge for p in full[0].penetrations)


@pytest.mark.parametrize("moved", [range(1, 9), range(11, 19)])
def test_a_focused_run_follows_a_solid_that_moves_off_or_onto_a_node(moved) -> None:
    # the enclosing cube (nodes 1-8) or the enclosed one (11-18) moves away
    cubes = [_cube(1, 1, 1, (0, 0, 0), size=10.0), _cube(11, 2, 2, (4.0, 4.0, 4.0)),
             _cube(21, 3, 1, (100.0, 0, 0), size=0.2)]
    text = _solids(*cubes, contact=_PART_TO_PART)
    baseline = PenetrationChecker(read_string(text)).run()
    assert len(baseline.penetrations) == 8
    deck = read_string(text)
    nodes = np.array(list(moved))
    before = deck.graph.node_coordinates_of(nodes).copy()
    after = before + np.array([30.0, 0.0, 0.0])
    deck.geometry.overlay(nodes, after)
    full = PenetrationChecker(deck).run()
    focused = PenetrationChecker(deck).run(focus=np.vstack([before, after]),
                                           baseline=baseline)
    assert _key(focused) == _key(full) and not full.penetrations


def _beam_over_quad_with_neighbour() -> str:
    """The beam of ``_beam_over_quad`` through part 1's quad (SURFA); part 4, a
    triangle that touches the quad at node 1 only, is on SURFB (every part) with
    part 1 -- so the two sides overlap in the quad."""
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (4, 4, 0), 4: (0, 4, 0),
             11: (2, 2, -1), 12: (2, 2, 1), 21: (-5, -5, 3), 22: (-5, -6, 3)}
    text = _deck(nodes, shells=((1, 1, (1, 2, 3, 4)), (6, 4, (1, 21, 22, 22))),
                 beams=((5, 2, 11, 12),),
                 contact="*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
                         "         1         0         3         5\n")
    return text.replace("*PART\nbeamA", "*PART\nside\n         4         1         1\n"
                        "*PART\nbeamA")


def test_a_focused_run_re_tests_what_it_drops_when_the_sides_overlap() -> None:
    # the beam (SURFB's) crosses the quad (both sides') on its diagonal; only part 4,
    # on SURFB alone, has a node that moves, and it shares node 1 with the quad
    deck = read_string(_beam_over_quad_with_neighbour())
    baseline = PenetrationChecker(deck).run()
    assert len(baseline.intersections) == 1
    before = deck.graph.node_coordinates_of([22]).copy()
    to = np.array([[-5.0, -8.0, 3.0]])
    deck.geometry.overlay(np.array([22]), to)
    full = PenetrationChecker(deck).run()
    focused = PenetrationChecker(deck).run(focus=np.vstack([before, to]),
                                           baseline=baseline)
    assert len(full.intersections) == 1
    assert [x.edge for x in focused.intersections] == [x.edge for x in full.intersections]


# -- diagonals, limited rules ----------------------------------------------------------
def test_crossed_element_edges_are_told_from_triangulation_diagonals() -> None:
    report = PenetrationChecker(read_string(_crossing_plates(-0.3))).run()
    # plate 2's two upright sides through plate 1, and the two quads' fan diagonals
    assert len(report.intersections) == 4
    assert {frozenset(x.edge) for x in report.crossed_edges} == {
        frozenset((5, 8)), frozenset((6, 7))}
    assert {frozenset(x.edge) for x in report.intersections if x.diagonal} == {
        frozenset((1, 3)), frozenset((5, 7))}
    text = report.summary()
    assert "2 edge intersection(s)" in text and "2 more via triangulation diagonal(s)" in text
    assert "triangulation diagonal" in str([x for x in report.intersections if x.diagonal][0])
    assert not report.ok


def test_a_fan_diagonal_that_is_an_element_side_is_a_crossed_edge() -> None:
    # plate 1 as two triangle elements: 1-3 is the side of both, not a diagonal
    text = _crossing_plates(-0.3).replace("       1       1       1       2       3       4",
                                          "       1       1       1       2       3       3")
    text = text.replace("*SECTION_SHELL", "*ELEMENT_SHELL\n       3       1       1       3"
                        "       4       4\n*SECTION_SHELL", 1)
    report = PenetrationChecker(read_string(text)).run()
    assert frozenset((1, 3)) in {frozenset(x.edge) for x in report.crossed_edges}
    assert {frozenset(x.edge) for x in report.intersections if x.diagonal} == {
        frozenset((5, 7))}


def test_a_mortar_contact_is_checked_but_its_rules_are_reported_as_not_applied() -> None:
    plain = PenetrationChecker(read_string(_two_shells(0.4))).run()
    assert plain.rules_complete and not plain.limited and "rules" not in plain.summary()
    text = _two_shells(0.4).replace("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
                                    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_MORTAR")
    report = PenetrationChecker(read_string(text)).run()
    assert report.complete and report.contacts_checked == 1 and report.penetrations
    assert not report.rules_complete
    [limit] = report.limited
    assert limit.contact_index == 0 and "mortar" in limit.reason
    assert "rules not fully applied in 1 contact(s): mortar" in report.summary()
    boxed = _two_shells(0.4).replace("         5         7         3         3\n",
                                     "         5         7         3         3         1\n")
    assert any("box" in x.reason for x in PenetrationChecker(read_string(boxed)).run().limited)


# -- focused == full over several decks --------------------------------------------------
def _findings(report):
    pens = sorted((p.contact_index, p.node, p.edge or (), round(p.depth, 9))
                  for p in report.penetrations)
    crossings = sorted((x.contact_index, tuple(sorted(x.edge)), x.diagonal,
                        tuple(round(c, 9) for c in x.point)) for x in report.intersections)
    return pens, crossings


def _overlap_all() -> str:
    return _two_shells(0.4, t=1.0).replace(
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         7         3         3",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         0         3         5")


_CUBES = [_cube(1, 1, 1, (0, 0, 0), size=10.0), _cube(11, 2, 2, (4.0, 4.0, 4.0)),
          _cube(21, 3, 1, (100.0, 0, 0), size=0.2)]
_FOCUS_CASES = {
    "sheets, single surface": (_sheet_pairs([0.4, 0.5, 0.6, 2.0], single=True),
                               [11, 12, 13, 14], (0, 0, 1.0)),
    "sheets, single surface, into": (_sheet_pairs([0.4, 0.5, 0.6, 2.0], single=True),
                                     [3011, 3012, 3013, 3014], (0, 0, -1.8)),
    "sheets, two-sided": (_sheet_pairs([0.4, 0.5, 0.6, 2.0], single=False),
                          [2011, 2012, 2013, 2014], (0, 0, 0.2)),
    "beam through a quad's diagonal": (_beam_over_quad(), [2], (1.0, -1.0, 0.0)),
    "beam moved": (_beam_over_quad(), [11], (0.5, 0.0, 0.2)),
    "crossing plates": (_crossing_plates(-0.3), [5, 6, 7, 8], (0.0, 0.0, 0.8)),
    "crossing plates, a far corner": (_crossing_plates(-0.3), [3], (0.0, 0.0, 0.01)),
    # The far corner moves outside the small cube's local search. Its eight
    # shallow penetrations still lie in the enclosing skin's bounding box.
    "far corner of enclosing solid": (_solids(
        _cube(1, 1, 1, (0, 0, 0), 10), _cube(11, 2, 2, (0.04, 0.04, 0.04), 0.03),
        _cube(21, 3, 1, (30, 0, 0), 0.1), _cube(31, 4, 1, (40, 0, 0), 0.1),
        contact=_PART_TO_PART), [7], (0.1, 0, 0)),
    "enclosed solid moves": (_solids(*_CUBES, contact=_PART_TO_PART),
                             list(range(11, 19)), (0.0, 0.0, 1.0)),
    "enclosing solid moves": (_solids(*_CUBES, contact=_PART_TO_PART),
                              list(range(1, 9)), (30.0, 0.0, 0.0)),
    "overlapping sides": (_beam_over_quad_with_neighbour(), [22], (0.0, -3.0, 0.0)),
    "all parts on SURFB": (_overlap_all(), [11], (0.0, 0.0, 0.5)),
    "same names": (_same_name_contacts(), [13], (0.0, 0.0, 2.0)),
    "crossing beams": (_crossing_beams(0.8, _GENERAL), [3], (0.0, 0.0, 0.5)),
}


@pytest.mark.parametrize("case", list(_FOCUS_CASES))
def test_a_focused_run_gives_exactly_the_full_runs_findings(case) -> None:
    text, nodes, delta = _FOCUS_CASES[case]
    baseline = PenetrationChecker(read_string(text)).run()
    deck = read_string(text)
    nodes = np.array(nodes)
    before = deck.graph.node_coordinates_of(nodes).copy()
    after = before + np.array(delta)
    deck.geometry.overlay(nodes, after)
    full = PenetrationChecker(deck).run()
    focused = PenetrationChecker(deck).run(focus=np.vstack([before, after]),
                                           baseline=baseline)
    assert _findings(focused) == _findings(full)


def test_three_untitled_contacts_of_one_kind_keep_their_own_results_when_focused() -> None:
    text = _same_name_contacts().replace(
        "*END\n", "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         5         8         3"
        "         3\n*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n         7         8         3"
        "         3\n*END\n")
    baseline = PenetrationChecker(read_string(text)).run()
    assert baseline.contacts_checked == 4
    assert len({p.contact for p in baseline.penetrations}) == 1
    for node, delta in ((13, (0, 0, 2.0)), (22, (0, 0, 0.3)), (1, (0.1, 0, 0.0))):
        deck = read_string(text)
        before = deck.graph.node_coordinates_of([node]).copy()
        after = before + np.array(delta)
        deck.geometry.overlay(np.array([node]), after)
        focused = PenetrationChecker(deck).run(focus=np.vstack([before, after]),
                                               baseline=baseline)
        assert _findings(focused) == _findings(PenetrationChecker(deck).run()), node


# -- one triangle, three ways of writing it ---------------------------------------------
@pytest.mark.parametrize("contact", [_GENERAL, _SINGLE])
def test_a_triangle_is_the_same_whichever_way_it_is_written(contact) -> None:
    nodes = {1: (0, 0, 0), 2: (4, 0, 0), 3: (0, 4, 0), 11: (0, 0, 0.1), 12: (4, 0, 0.1),
             13: (0, 4, 0.1), 21: (1, 1, -1), 22: (1, 1, 1)}
    reports = {}
    for kind, tail in (("n4=0", (0,)), ("n4=n3", None), ("3 nodes", ())):
        low = (1, 2, 3, *(tail if tail is not None else (3,)))
        high = (11, 12, 13, *(tail if tail is not None else (13,)))
        text = _deck(nodes, shells=((1, 1, low), (2, 4, high)), beams=((5, 2, 21, 22),),
                     contact=contact)
        text = text.replace("*PART\nbeamA", "*PART\nplate2\n         4         1         1\n"
                            "*PART\nbeamA")
        reports[kind] = PenetrationChecker(read_string(text)).run()
    first = _findings(reports["n4=n3"])
    assert first[0] or first[1]
    assert _findings(reports["n4=0"]) == first and _findings(reports["3 nodes"]) == first
    assert reports["n4=0"].summary() == reports["n4=n3"].summary()


# -- far-away geometry changes nothing nearby ---------------------------------------------
def _far_shells(text: str, pid: int) -> str:
    extra = ("*NODE\n" + "".join(f"{n:8d}{x:16}{y:16}{z:16}\n" for n, (x, y, z) in {
        901: (500.0, 500.0, 500.0), 902: (501.0, 500.0, 500.0), 903: (501.0, 501.0, 500.0),
        904: (500.0, 501.0, 500.0), 911: (0.0, 0.0, 50.0), 912: (3e6, 0.0, 50.0),
        913: (0.0, 3e6, 50.0)}.items())
        + f"*ELEMENT_SHELL\n{901:8d}{pid:8d}{901:8d}{902:8d}{903:8d}{904:8d}\n"
        f"{902:8d}{pid:8d}{911:8d}{912:8d}{913:8d}{913:8d}\n")
    return text.replace("*SECTION_SHELL", extra + "*SECTION_SHELL", 1)


def _far_solids(text: str, pid: int) -> str:
    cubes = [_cube(801 + 10 * k, 800 + k, pid, (900.0 + 5 * k, 0, 0), size=0.1)
             for k in range(3)]
    nodes = "".join(n for n, _e in cubes)
    elements = "".join(e for _n, e in cubes)
    return text.replace("*ELEMENT_SOLID\n", f"*NODE\n{nodes}*ELEMENT_SOLID\n{elements}", 1)


@pytest.mark.parametrize("case", ["shells apart", "shells overlapping", "beam through quad",
                                  "solid inside solid", "enclosed solid"])
def test_geometry_far_away_leaves_the_local_findings_as_they_are(case) -> None:
    base, far = {
        "shells apart": (_two_shells(0.4), lambda t: _far_shells(t, 7)),
        "shells overlapping": (_overlap_all(), lambda t: _far_shells(t, 7)),
        "beam through quad": (_beam_over_quad(), lambda t: _far_shells(
            t.replace("*PART\nbeamA", "*PART\nfar\n         4         1         1\n*PART\nbeamA"),
            4)),
        "solid inside solid": (_solids(_cube(1, 1, 1, (0, 0, 0)), _INSET,
                                       contact=_PART_TO_PART),
                               lambda t: _far_solids(t, 1)),
        "enclosed solid": (_solids(_cube(1, 1, 1, (0, 0, 0), size=10.0),
                                   _cube(11, 2, 2, (4.0, 4.0, 4.0)),
                                   contact=_PART_TO_PART), lambda t: _far_solids(t, 1)),
    }[case]
    clean = PenetrationChecker(read_string(base)).run()
    more = PenetrationChecker(read_string(far(base))).run()
    assert clean.penetrations or clean.intersections
    assert _findings(more) == _findings(clean)


_CONTROL_SHLTHK = """*CONTROL_CONTACT
       0.1       0.0         0{shlthk:10d}
"""


def _plain_contact(deck_text: str, kind: str, *, control: str = "", card_b: str = "") -> str:
    """:func:`_two_shells` under a non-automatic contact ``kind``, with an optional
    ``*CONTROL_CONTACT`` and optional cards A and B (B carries THKOPT)."""
    text = deck_text.replace("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", f"*CONTACT_{kind}")
    if card_b:
        blank = "       0.0       0.0       0.0       0.0       0.0         0\n"
        ones = "       1.0       1.0       0.0       0.0       1.0       1.0\n"
        text = text.replace("*END", blank + ones + "\n" + card_b + "*END")
    return text.replace("*CONTACT_", control + "*CONTACT_")


@pytest.mark.parametrize("kind", ["SURFACE_TO_SURFACE", "NODES_TO_SURFACE",
                                  "ONE_WAY_SURFACE_TO_SURFACE", "SURFACE_TO_SURFACE_ID"])
def test_a_non_automatic_contact_has_no_thickness_offsets_by_default(kind) -> None:
    # gap 0.4 under t = 1.0 penetrates an automatic contact; R16 *CONTROL_CONTACT
    # SHLTHK "EQ.0: Thickness is not considered" for the non-automatic types
    text = _plain_contact(_two_shells(0.4, t=1.0), kind)
    if kind.endswith("_ID"):
        text = text.replace(f"*CONTACT_{kind}\n", f"*CONTACT_{kind}\n         9 plain\n")
    report = PenetrationChecker(read_string(text)).run()
    assert report.contacts_checked == 1 and not report.penetrations
    # ... and the check says what it did not look at: which way the segments face
    assert not report.rules_complete
    assert "no shell thickness offsets" in report.limited[0].reason


@pytest.mark.parametrize("shlthk, found", [(0, False), (1, True), (2, True)])
def test_shlthk_gives_a_non_automatic_contact_its_offsets(shlthk, found) -> None:
    text = _plain_contact(_two_shells(0.4, t=1.0), "SURFACE_TO_SURFACE",
                          control=_CONTROL_SHLTHK.format(shlthk=shlthk))
    report = PenetrationChecker(read_string(text)).run()
    assert bool(report.penetrations) is found
    if found:
        assert np.isclose(report.worst(1)[0].depth, 0.6)


@pytest.mark.parametrize("thkopt, shlthk, found", [(1, 0, True), (2, 2, False), (0, 2, True)])
def test_thkopt_of_the_contact_goes_before_shlthk(thkopt, shlthk, found) -> None:
    card_b = f"       0.0{thkopt:10d}\n"
    text = _plain_contact(_two_shells(0.4, t=1.0), "SURFACE_TO_SURFACE",
                          control=_CONTROL_SHLTHK.format(shlthk=shlthk), card_b=card_b)
    report = PenetrationChecker(read_string(text)).run()
    assert bool(report.penetrations) is found


def test_shlthk_does_not_take_the_offsets_from_an_automatic_contact() -> None:
    text = _two_shells(0.4, t=1.0).replace(
        "*CONTACT_", _CONTROL_SHLTHK.format(shlthk=0) + "*CONTACT_")
    report = PenetrationChecker(read_string(text)).run()
    assert len(report.penetrations) == 8 and report.rules_complete


def test_a_contact_without_offsets_still_finds_crossed_shells() -> None:
    deck = read_string(_crossing_plates(-0.3).replace(
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", "*CONTACT_SURFACE_TO_SURFACE"))
    assert PenetrationChecker(deck).run().intersections


def test_node_tolerance_is_applied_before_picking_the_deepest_facet() -> None:
    # Node 1 sees a thick and a thin sheet. The larger depth (0.0008)
    # falls below its own tolerance (0.001), the smaller clears 0.00055.
    text = _same_name_contacts().split("*CONTACT")[0] + """*SET_PART_LIST
        10
         7         8
*CONTACT_AUTOMATIC_ONE_WAY_SURFACE_TO_SURFACE
         5        10         3         2
*END
"""
    deck = read_string(text)
    for start, z in [(11, 0.9992), (21, -0.5493)]:
        ids = np.arange(start, start + 4)
        xyz = deck.graph.node_coordinates_of(ids).copy()
        xyz[:, 2] = z
        deck.geometry.overlay(ids, xyz)
    checker = PenetrationChecker(deck)
    assert checker.run(rel_tol=0).worst(1)[0].depth == pytest.approx(0.0008)
    hit, = checker.run().penetrations
    assert hit.node == 1 and hit.depth == pytest.approx(0.0007)


def test_edge_tolerance_is_applied_before_picking_the_deepest_pair() -> None:
    # The horizontal beam has one crossing beam above it and a thinner one below.
    nodes = {1: (-2, 0, 0), 2: (2, 0, 0), 3: (0, -2, 0.9992), 4: (0, 2, 0.9992),
             5: (0, -2, -0.5493), 6: (0, 2, -0.5493)}
    text = _deck(nodes, beams=((1, 2, 1, 2), (2, 2, 3, 4), (3, 3, 5, 6)),
                 contact=_GENERAL).replace("beamB\n         3         2", """beamB
         3         3""").replace("*MAT_ELASTIC", """*SECTION_BEAM
         3         2
      0.01
*MAT_ELASTIC""")
    checker = PenetrationChecker(read_string(text))
    hits = {p.edge: p for p in checker.run().penetrations}
    assert hits[1, 2].depth == pytest.approx(0.0007)
    assert hits[1, 2].against == (5, 6)
    assert (3, 4) not in hits


@pytest.mark.parametrize("unit", [1.0, 1e-3])
def test_a_penetration_below_a_thousandth_of_the_contact_thickness_is_rounding(unit) -> None:
    # t = 1.0 on both: the surfaces touch at a gap of 1.0. 0.9995 is 0.05 % in,
    # 0.998 is 0.2 % -- in millimetres and in metres alike
    def found(gap, **kw):
        deck = read_string(_two_shells(round(gap * unit, 9), t=unit))
        return len(PenetrationChecker(deck).run(tol=1e-9, **kw).penetrations)

    assert found(0.9995) == 0
    assert found(0.998) == 8
    assert found(0.9995, rel_tol=0.0) == 8         # the absolute floor alone
    assert found(0.998, rel_tol=0.01) == 0


@pytest.mark.parametrize("contact", [_PART_TO_PART, _GLOBAL])
def test_a_thick_shell_is_a_solid_to_a_contact(contact) -> None:
    # the inset cube as a *ELEMENT_TSHELL part: its free faces are a surface of
    # thickness zero, and its bottom nodes are 0.2 inside part 1 -- as a solid's are
    solid = _solids(_cube(1, 1, 1, (0, 0, 0)), _INSET, contact=contact)
    inset = _INSET[1]
    assert solid.count(inset) == 1
    tshell = solid.replace(inset, "").replace(
        "*SECTION_SOLID", "*ELEMENT_TSHELL\n" + inset + "*SECTION_SOLID")
    as_solid = PenetrationChecker(read_string(solid)).run()
    report = PenetrationChecker(read_string(tshell)).run()
    assert report.contacts_checked == 1 and report.complete
    assert as_solid.penetrations
    assert ({(p.node, round(p.depth, 9)) for p in report.penetrations}
            == {(p.node, round(p.depth, 9)) for p in as_solid.penetrations})
    assert {p.node for p in report.penetrations} == {11, 12, 13, 14}


# -- two groups of parts, as if a contact joined them (run_parts) ----------- #

def _no_contact(text: str) -> str:
    """``text`` with its contact cards taken out: the parts share no contact."""
    head, _sep, _tail = text.partition("*CONTACT_")
    return head + "*END\n"


def _key_of(report):
    return sorted((p.node, round(p.depth, 9)) for p in report.penetrations)


def test_two_parts_with_no_contact_between_them_are_checked_as_if_one_joined_them() -> None:
    joined = read_string(_two_shells(0.4, t=1.0))
    alone = read_string(_no_contact(_two_shells(0.4, t=1.0)))
    assert PenetrationChecker(alone).run().contacts_checked == 0
    pair = PenetrationChecker(alone).run_parts([5], [7])
    assert pair.contacts_checked == 1
    assert _key_of(pair) == _key_of(PenetrationChecker(joined).run())
    assert {p.contact for p in pair.penetrations} == {"5 <-> 7"}
    assert PenetrationChecker(alone).run_parts([7], [5]).penetrations
    assert PenetrationChecker(read_string(_two_shells(1.2))).run_parts([5], [7]).ok


def test_a_pair_takes_a_thickness_override_for_both_sides() -> None:
    deck = read_string(_no_contact(_two_shells(0.4, t=1.0)))
    assert PenetrationChecker(deck).run_parts([5], [7], thickness=0.3).ok
    assert np.isclose(PenetrationChecker(deck).run_parts(
        [5], [7], thickness=2.0).worst(1)[0].depth, 1.6)


def test_one_group_alone_is_checked_against_itself() -> None:
    folded = read_string(_single_surface({1: (5, [1, 2, 3, 4]), 2: (5, [5, 6, 7, 8])},
                                         "         5                   3"))
    report = PenetrationChecker(folded).run_parts([5])
    assert _key_of(report) == _key_of(PenetrationChecker(folded).run())
    assert _key_of(PenetrationChecker(folded).run_parts([5], [5])) == _key_of(report)
    flat = read_string(_single_surface({1: (5, [1, 2, 3, 4])},
                                       "         5                   3"))
    assert PenetrationChecker(flat).run_parts([5]).ok


def test_a_pair_of_unknown_parts_is_refused() -> None:
    deck = read_string(_two_shells(0.4))
    with pytest.raises(KeyError, match="99"):
        PenetrationChecker(deck).run_parts([5], [99])
    with pytest.raises(ValueError):
        PenetrationChecker(deck).run_parts([])


def test_the_contacts_that_join_two_parts_are_named() -> None:
    deck = read_string(_two_shells(0.4))
    checker = PenetrationChecker(deck)
    assert [kw.name for kw in checker.contacts_between([5], [7])] == [
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"]
    assert len(checker.contacts_between([7], [5])) == 1
    assert checker.contacts_between([5], [5]) == []        # one side holds both: no
    assert checker.contacts_between([5]) == []             # no single-surface contact
    assert PenetrationChecker(read_string(_two_shells(0.4, tied=True))
                              ).contacts_between([5], [7]) == []
    sets = "*SET_PART\n        20\n         5         7\n"
    single = read_string(_single_surface({1: (5, [1, 2, 3, 4]), 2: (7, [5, 6, 7, 8])},
                                         "        20                   2",
                                         extra_sets=sets))
    assert len(PenetrationChecker(single).contacts_between([5], [7])) == 1
    assert len(PenetrationChecker(single).contacts_between([5])) == 1
    glob = read_string(_single_surface({1: (5, [1, 2, 3, 4]), 2: (7, [5, 6, 7, 8])},
                                       "         0                   5"))
    assert len(PenetrationChecker(glob).contacts_between([5], [7])) == 1


def test_progress_is_told_each_contact_and_can_stop_the_check() -> None:
    sets = "*SET_PART\n        20\n         5         7\n"
    text = _two_shells(0.4).replace("*END\n", "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n"
                                    "        20         0         2\n" + sets + "*END\n")
    seen = []
    report = PenetrationChecker(read_string(text)).run(
        progress=lambda done, total, name: seen.append((done, total)))
    assert report.contacts_checked == 2
    assert seen == [(0, 2), (1, 2), (2, 2)]

    class Stop(Exception):
        pass

    def stop(done, _total, _name):
        if done == 1:
            raise Stop

    with pytest.raises(Stop):
        PenetrationChecker(read_string(text)).run(progress=stop)


@pytest.mark.parametrize("contact", [_PART_TO_PART, _GLOBAL])
def test_coincident_solids_with_distinct_nodes_are_reported(contact) -> None:
    a = _cube(1, 1, 1, (0, 0, 0))
    nodes, _ = _cube(11, 2, 2, (0, 0, 0))
    # Rotate the second element's connectivity about its vertical axis.
    element = f"{2:8d}{2:8d}" + "".join(f"{n:8d}" for n in (12, 13, 14, 11, 16, 17, 18, 15))
    checker = PenetrationChecker(read_string(_solids(a, (nodes, element + "\n"), contact=contact)))
    report = checker.run()
    assert report.contacts_checked == 1 and report.complete and not report.ok
    assert not report.penetrations and not report.intersections
    [hit] = report.coincident_solids
    assert hit.contact_index == 0
    assert hit.elements == (1, 2) and hit.parts == (1, 2)
    assert hit.nodes == (tuple(range(1, 9)), tuple(range(11, 19)))
    assert "1 coincident solid pair" in report.summary()
    assert checker.run_parts([1]).ok
    for report in (checker.run_parts([2], [1]), checker.run_parts([1, 2])):
        [hit] = report.coincident_solids
        assert set(hit.elements) == {1, 2} and hit.contact_index == -1


def test_coincident_elements_in_one_part() -> None:
    deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), _cube(11, 2, 1, (0, 0, 0)),
                               contact=_GLOBAL))
    [hit] = PenetrationChecker(deck).run_parts([1]).coincident_solids
    assert hit.elements == (1, 2) and hit.parts == (1, 1)


def test_coincident_solid_results_follow_node_edits() -> None:
    deck = read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), _cube(11, 2, 2, (0, 0, 0)),
                               contact=_PART_TO_PART))
    checker = PenetrationChecker(deck)
    original = checker.run()
    assert len(original.coincident_solids) == 1
    nodes = np.arange(11, 19)
    before = deck.graph.node_coordinates_of(nodes)
    after = before + [0.0, 0.0, 1.0]
    focus = np.vstack((before, after))
    deck.geometry.overlay(nodes, after)
    touching = checker.run(focus=focus, baseline=original)
    assert touching.ok
    deck.geometry.overlay(nodes, before)
    restored = checker.run(focus=focus, baseline=touching)
    assert restored.coincident_solids == original.coincident_solids


@pytest.mark.parametrize("coincident", [True, False])
def test_tetrahedra_with_equal_bounds_are_compared_by_faces(coincident) -> None:
    def tet(first, eid, nodes):
        text, _ = _cube(first, eid, eid, (0, 0, 0))
        conn = "".join(f"{first + n:8d}" for n in (*nodes, *([nodes[-1]] * 4)))
        return text, f"{eid:8d}{eid:8d}{conn}\n"

    a = (0, 2, 5, 7)
    b = a if coincident else (1, 3, 4, 6)
    deck = read_string(_solids(tet(1, 1, a), tet(11, 2, b), contact=_PART_TO_PART))
    assert bool(PenetrationChecker(deck).run().coincident_solids) is coincident


def test_new_coincident_solids_fail_change_and_morph_checks() -> None:
    from HBMToolbox.Tools.change import ChangeCheck
    from HBMToolbox.Tools.morph import _contact_change, _touching

    def model(z):
        return read_string(_solids(_cube(1, 1, 1, (0, 0, 0)), _cube(11, 2, 2, (0, 0, z)),
                                   contact=_PART_TO_PART))

    before, after = model(1), model(0)
    report = ChangeCheck(before, after, audits=["penetration"]).run()
    audit = next(a for a in report.audits if a.name == "penetration")
    pair, = audit.new
    assert pair.elements == (1, 2)
    nodes = np.arange(11, 19)
    start, end = (d.graph.node_coordinates_of(nodes) for d in (before, after))
    old = _touching(before, nodes, start)
    new = _touching(after, nodes, np.vstack([start, end]))
    change = _contact_change(old, new)
    assert not change.ok and change.coincident_solids == [pair]
    assert _contact_change(new, new).ok
