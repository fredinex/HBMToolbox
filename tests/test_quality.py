"""HBMToolbox.Tools.MeshQuality -- element quality / negative-volume checks."""

from __future__ import annotations

import numpy as np
from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker, read_string
from HBMToolbox.Tools import MeshQuality, QualityReport


def _deck() -> Deck:
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    return deck


def _hex(deck: Deck, base: int, z0: float) -> list[int]:
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    ids = []
    for i, (x, y, z) in enumerate(corners):
        deck.add_node(base + i, [float(x), float(y), z0 + z])
        ids.append(base + i)
    return ids


def test_hex_signed_volume_sign_and_magnitude() -> None:
    cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)[None]
    assert np.isclose(MeshQuality._hex_volume(cube)[0], 1.0)         # LS-DYNA order -> +1
    assert np.isclose(MeshQuality._hex_volume(cube[:, [4, 5, 6, 7, 0, 1, 2, 3]])[0], -1.0)
    tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] + [[0, 0, 1]] * 4,
                   float)[None]                                       # tet as collapsed hex
    assert np.isclose(MeshQuality._hex_volume(tet)[0], 1 / 6)


def test_scaled_jacobian_cube_and_corner_inversion() -> None:
    cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)[None]
    assert np.isclose(MeshQuality._hex_scaled_jacobian(cube)[0], 1.0)  # perfect cube
    # push one corner inward: net volume stays positive but that corner inverts
    concave = cube.copy()
    concave[0, 6] = [0.3, 0.3, 0.7]
    assert MeshQuality._hex_volume(concave)[0] > 0                    # not net-negative
    assert MeshQuality._hex_scaled_jacobian(concave)[0] < 0           # a corner flipped


def test_jacobian_flags_corner_inversion_not_negative_volume() -> None:
    deck = _deck()
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (0.3, 0.3, 0.7), (0, 1, 1)]   # node 7 (index 6) pulled in
    for i, c in enumerate(corners):
        deck.add_node(i + 1, [float(v) for v in c])
    deck.add_part(5).secid = 1
    deck.add_element_solid(1, 5, [1, 2, 3, 4, 5, 6, 7, 8])
    deck.add(EndMarker.from_block("*END", "*END", []))
    report = MeshQuality(deck).run()
    assert {i.kind for i in report.issues} == {"jacobian"}           # not negative_volume
    assert report.by_kind("jacobian")[0].value < 0


def test_good_mesh_is_ok() -> None:
    deck = _deck()
    ids = _hex(deck, 1, 0.0)
    for nid, c in ((100, (0, 0, 5)), (101, (1, 0, 5)), (102, (1, 1, 5)), (103, (0, 1, 5))):
        deck.add_node(nid, [float(v) for v in c])
    part = deck.add_part(5)
    part.secid = 1
    deck.add_element_solid(1, 5, ids)
    deck.add_element_shell(2, 5, [100, 101, 102, 103])
    deck.add(EndMarker.from_block("*END", "*END", []))
    report = MeshQuality(deck).run()
    assert report.ok
    assert report.solids_checked == 1 and report.shells_checked == 1
    assert "OK" in report.summary()


def test_inverted_solid_is_flagged_negative_volume() -> None:
    deck = _deck()
    ids = _hex(deck, 1, 0.0)
    part = deck.add_part(5)
    part.secid = 1
    inverted = ids[4:] + ids[:4]                     # swap top/bottom -> negative volume
    deck.add_element_solid(1, 5, inverted)
    deck.add(EndMarker.from_block("*END", "*END", []))
    report = MeshQuality(deck).run()
    neg = report.by_kind("negative_volume")
    assert len(neg) == 1
    assert neg[0].element == 1 and neg[0].value < 0
    assert not report.ok


def test_shell_warpage_aspect_and_angle() -> None:
    deck = _deck()
    coords = {
        # warped quad: corner lifted out of plane
        200: (0, 0, 0), 201: (1, 0, 0), 202: (1, 1, 0), 203: (0, 1, 1),
        # long thin quad: 20:1 aspect
        210: (0, 0, 0), 211: (20, 0, 0), 212: (20, 1, 0), 213: (0, 1, 0),
        # needle triangle: a tiny apex angle
        220: (0, 0, 0), 221: (10, 0, 0), 222: (10, 0.1, 0),
    }
    for nid, c in coords.items():
        deck.add_node(nid, [float(v) for v in c])
    part = deck.add_part(7)
    part.secid = 1
    deck.add_element_shell(1, 7, [200, 201, 202, 203])
    deck.add_element_shell(2, 7, [210, 211, 212, 213])
    deck.add_element_shell(3, 7, [220, 221, 222])       # tri (3 nodes)
    deck.add(EndMarker.from_block("*END", "*END", []))
    report = MeshQuality(deck).run()
    assert {i.element for i in report.by_kind("warpage")} == {1}
    assert 2 in {i.element for i in report.by_kind("aspect_ratio")}
    assert 3 in {i.element for i in report.by_kind("angle")}   # needle: small apex angle


def test_quad_warpage_does_not_depend_on_the_starting_node() -> None:
    """Both diagonals are measured, so rotating the connectivity changes nothing."""
    deck = _deck()
    # a twisted quad, not symmetric between its diagonals
    coords = {300: (0, 0, 0), 301: (2, 0, 0), 302: (2, 1, 0.8), 303: (0, 1, 0.1)}
    for nid, c in coords.items():
        deck.add_node(nid, [float(v) for v in c])
    part = deck.add_part(7)
    part.secid = 1
    ring = [300, 301, 302, 303]
    for k in range(4):
        deck.add_element_shell(k + 1, 7, ring[k:] + ring[:k])
    deck.add(EndMarker.from_block("*END", "*END", []))
    issues = MeshQuality(deck).run(max_warpage=1.0).by_kind("warpage")
    assert {i.element for i in issues} == {1, 2, 3, 4}
    values = [i.value for i in issues]
    assert np.allclose(values, values[0])


def test_degenerate_shell_zero_area() -> None:
    deck = _deck()
    for nid, c in ((300, (0, 0, 0)), (301, (1, 0, 0)), (302, (2, 0, 0)), (303, (3, 0, 0))):
        deck.add_node(nid, [float(v) for v in c])     # all colinear -> zero area
    part = deck.add_part(7)
    part.secid = 1
    deck.add_element_shell(1, 7, [300, 301, 302, 303])
    deck.add(EndMarker.from_block("*END", "*END", []))
    report = MeshQuality(deck).run()
    assert {i.element for i in report.by_kind("degenerate")} == {1}


def _block_of_two_hexes() -> Deck:
    deck = _deck()
    g = {}
    nid = 1
    for x in range(3):
        for y in range(2):
            for z in range(2):
                g[(x, y, z)] = nid
                deck.add_node(nid, [float(x), float(y), float(z)])
                nid += 1
    deck.add_part(5).secid = 1

    def hexn(x):
        return [g[(x, 0, 0)], g[(x + 1, 0, 0)], g[(x + 1, 1, 0)], g[(x, 1, 0)],
                g[(x, 0, 1)], g[(x + 1, 0, 1)], g[(x + 1, 1, 1)], g[(x, 1, 1)]]
    deck.add_element_solid(1, 5, hexn(0))
    deck.add_element_solid(2, 5, hexn(1))
    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def test_kriging_check_quality_hook(capsys) -> None:
    import numpy as np
    from HBMToolbox.Tools import KrigingInterpolator

    deck = _block_of_two_hexes()
    init = np.array([[0, 0.5, 0.5], [2, 0.5, 0.5]], float)
    cur = np.array([[0, 0.5, 0.5], [-3, 0.5, 0.5]], float)     # fold the block onto itself
    krig = (KrigingInterpolator(deck).add_part(5)
            .addControlPoints(init, cur).checkQuality())
    krig.run()
    assert krig.quality_report is not None and not krig.quality_report.ok
    assert krig.quality_report.by_kind("negative_volume")
    assert "WARNING" in capsys.readouterr().out          # auto-reported

    # without the hook: no report, no warning
    deck2 = _block_of_two_hexes()
    k2 = KrigingInterpolator(deck2).add_part(5).addControlPoints(init, cur)
    k2.run()
    assert k2.quality_report is None
    assert capsys.readouterr().out == ""


def test_smoother_check_quality_hook() -> None:
    from HBMToolbox.Tools import MeshSmoother

    deck = _block_of_two_hexes()
    sm = MeshSmoother(deck, parts=[5])
    sm.run(iterations=1, check=True)
    assert sm.quality_report is not None
    assert sm.quality_report.ok                          # a gentle smooth stays valid


def test_parts_filter_and_worst_ordering() -> None:
    deck = _deck()
    a = _hex(deck, 1, 0.0)
    b = _hex(deck, 20, 10.0)
    for pid in (5, 8):
        deck.add_part(pid).secid = 1
    deck.add_element_solid(1, 5, a[4:] + a[:4])         # inverted, part 5
    deck.add_element_solid(2, 8, b[4:] + b[:4])         # inverted, part 8
    deck.add(EndMarker.from_block("*END", "*END", []))
    # restricting to part 5 only checks that element
    only5 = MeshQuality(deck, parts=[5]).run()
    assert {i.element for i in only5.by_kind("negative_volume")} == {1}
    assert only5.solids_checked == 1
    # worst() returns most-negative first
    both = MeshQuality(deck).run()
    worst = both.worst("negative_volume", 2)
    assert worst[0].value <= worst[1].value


# a degenerate element read back from a deck may carry either form of padding: the
# last node repeated, or the free slots left blank. Both must be checked alike.

_PADDING_DECK = """*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             0.5      0.00000001             0.0
       4             0.0             5.0             0.0
       5             1.0             5.0             0.0
       6             0.5      5.00000001             0.0
       7             0.0            10.0             0.0
       8             1.0            10.0             0.0
       9             0.0            11.0             0.0
      10             0.0            10.0            -1.0
*ELEMENT_SHELL
       1       5       1       2       3       3
       2       5       4       5       6       0
*ELEMENT_SOLID
      11       6       7       8       9      10      10      10      10      10
      12       6       7       8       9      10
*SECTION_SHELL
         2         2       0.0         3
       1.0       1.0       1.0       1.0
*PART
shells
         5         2
*PART
solids
         6         3
*SECTION_SOLID
         3         1
*END
"""


def test_blank_padding_is_checked_like_repeated_padding() -> None:
    # element 1/11 pad with the last node, 2/12 leave the slots blank -- same sliver
    # triangle and same inverted tet, so both forms must be flagged identically
    report = MeshQuality(read_string(_PADDING_DECK)).run()
    assert {i.element for i in report.by_kind("negative_volume")} == {11, 12}
    assert {i.element for i in report.by_kind("angle")} == {1, 2}
    for kind in ("negative_volume", "angle"):
        values = {i.element: round(i.value, 9) for i in report.by_kind(kind)}
        assert len(set(values.values())) == 1, f"{kind}: {values}"


def test_fill_padding_leaves_a_malformed_row_alone() -> None:
    # a zero *followed* by a real node is not padding: leave it undefined (skipped)
    conn = np.array([[1, 2, 3, 0], [1, 0, 3, 4], [1, 2, 3, 4]], dtype=np.int64)
    assert MeshQuality._fill_padding(conn).tolist() == [[1, 2, 3, 3], [1, 0, 3, 4],
                                                        [1, 2, 3, 4]]


def test_element_with_an_undefined_node_is_reported_not_dropped() -> None:
    # element 2 references node 999, which the deck does not define: it cannot be
    # measured. It must not be counted as checked, and "OK" must not cover it.
    report = MeshQuality(read_string("""*KEYWORD
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
       3             1.0             1.0             0.0
       4             0.0             1.0             0.0
*ELEMENT_SHELL
       1       5       1       2       3       4
       2       5       1       2       3     999
*SECTION_SHELL
         2         2       0.0         3
       1.0       1.0       1.0       1.0
*PART
p
         5         2
*END
""")).run()
    assert report.shells_checked == 1                  # one, not two
    assert report.ok                                   # nothing *found* ...
    assert not report.complete                         # ... but not everything read
    assert [s.what for s in report.skipped] == ["shell element 2"]
    assert report.skipped[0].why == "undefined node"
    assert "skipped" in report.summary()


def test_warn_fires_on_an_incomplete_but_unflagged_report() -> None:
    # the morph tools' hook: "I could not check what I moved" is worth a warning
    report = QualityReport()
    assert report.warn(log=lambda _: None) is False    # clean and complete: silent
    report.skip("solid element 3", "undefined node")
    said: list[str] = []
    assert report.warn(log=said.append) is True
    assert "skipped" in said[0]


_NODELESS = ("*KEYWORD\n*PART\np\n         1         1         1\n"
             "*ELEMENT_SHELL\n       1       1       1       2       3       4\n*END\n")


def test_elements_without_any_node_are_reported_not_crashed() -> None:
    # A deck read without *NODE (a partial GUI read, or an include whose nodes sit
    # in another file) used to raise a bare IndexError out of the id lookup --
    # from the very check that exists to report a malformed deck.
    report = MeshQuality(read_string(_NODELESS)).run()

    assert [skip.why for skip in report.skipped] == ["undefined node"]
    assert report.shells_checked == 0 and report.solids_checked == 0


def test_flagged_elements_as_review_sets():
    from HBMToolbox import DynaParser
    from HBMToolbox.Tools import MeshQuality

    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2            10.0             0.0             0.0\n"
        "       3            10.0            10.0             8.0\n"
        "       4             0.0            10.0             0.0\n"
        "*PART\np\n         1         1\n*SECTION_SHELL\n         1         2\n       1.0\n"
        "*ELEMENT_SHELL\n       7       1       1       2       3       4\n*END\n")
    report = MeshQuality(deck).run()
    assert not report.ok
    sets = report.as_sets(first_sid=50)
    back = DynaParser.read_string(sets.write_string())
    (only,) = back.filter("*SET_SHELL")
    assert only.header["sid"] == 50 and list(only.ids) == [7]
    assert only.title == "warpage (1 shells)"


def test_a_sound_ten_node_tet_is_no_quality_issue() -> None:
    """Measured as a hexahedron its scaled Jacobian was -0.577: every tet10 failed."""
    from test_mass import _straight_tet10_deck

    report = MeshQuality(_straight_tet10_deck()).run()
    assert report.ok and report.solids_checked == 1 and not report.issues


def test_findings_come_block_by_block_as_the_blocks_stand() -> None:
    # shells, then solids, then shells again: each block's findings in its turn,
    # in check order, as a check block by block gives them
    nodes = "".join(f"{i + 1:8d}{x:16.1f}{y:16.1f}{z:16.1f}\n" for i, (x, y, z) in enumerate(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1),
         (0, 1, 1)]))
    deck = read_string(
        "*KEYWORD\n*NODE\n" + nodes
        + "*ELEMENT_SHELL\n       1       1       1       2       2       1\n"
        + "*ELEMENT_SOLID\n       2       2       5       6       7       8"
          "       1       2       3       4\n"
        + "*ELEMENT_SHELL\n       3       3       3       4       4       3\n*END\n")
    issues = MeshQuality(deck).run().issues
    assert [(i.element, i.kind) for i in issues] == [
        (1, "degenerate"), (2, "negative_volume"), (3, "degenerate")]
