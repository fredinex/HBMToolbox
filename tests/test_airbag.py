"""*AIRBAG_* keywords."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_airbag_simple_model_reads_the_gas_card() -> None:
    """Card 3 is the gas, and most of what a unit conversion has to reach.

    Kept verbatim it was silently left in the units the deck came in -- the
    ambient pressure and density above all, which convert by a thousand and a
    thousandth between the two HBM systems.
    """
    text = ("*KEYWORD\n*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
            "         5         0         0       1.0       1.0       0.0       0.0       0.0\n"
            "     700.0    1000.0     293.0        10       1.0      0.01  101325.0       1.2\n"
            "         0\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    bag = deck.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]
    assert bag["sid"] == 5 and bag["vsca"] == 1.0
    assert (bag["cv"], bag["cp"], bag["t"]) == (700.0, 1000.0, 293.0)
    assert bag["lcid"] == 10 and isinstance(bag["lcid"], int)
    assert (bag["mu"], bag["area"]) == (1.0, 0.01)
    assert (bag["pe"], bag["ro"]) == (101325.0, 1.2)
    # CV is set, so card 4 is the short one: LOU alone.
    assert bag["lou"] == 0
    assert list(bag.extra) == []
    assert deck.write_string() == text


def test_airbag_simple_model_card_four_follows_cv() -> None:
    """CV = 0 means the gas is given by its molar constants instead."""
    text = ("*KEYWORD\n*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
            "         5         0         0       1.0       1.0       0.0       0.0       0.0\n"
            "       0.0       0.0     293.0        10       1.0      0.01  101325.0       1.2\n"
            "         0     293.0      29.0       0.0     0.028     8.314\n*END\n")
    deck = DynaParser.read_string(text)
    bag = deck.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]
    assert bag["t_ext"] == 293.0 and bag["mw"] == 0.028 and bag["gasc"] == 8.314
    assert deck.write_string() == text


def test_airbag_reference_geometry_plain_round_trips() -> None:
    text = ("*KEYWORD\n*AIRBAG_REFERENCE_GEOMETRY\n"
            "       1             1.0             2.0             3.0\n"
            "       2             4.0             5.0             6.0\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    rg = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    assert (rg.is_id, rg.is_birth, rg.is_rdt) == (False, False, False)
    assert rg.reference_nodes() == [(1, 1.0, 2.0, 3.0), (2, 4.0, 5.0, 6.0)]
    assert deck.write_string() == text


def test_airbag_reference_geometry_birth_and_rdt_options() -> None:
    # _BIRTH adds a leading card; _RDT is a flag only and adds none.
    text = ("*KEYWORD\n*AIRBAG_REFERENCE_GEOMETRY_BIRTH_RDT\n"
            "     0.005\n"
            "       1             1.0             2.0             3.0\n*END\n")
    deck = DynaParser.read_string(text)
    rg = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    assert (rg.is_birth, rg.is_rdt, rg.is_id) == (True, True, False)
    assert rg.birth == 0.005
    assert rg.reference_nodes() == [(1, 1.0, 2.0, 3.0)]
    assert deck.write_string() == text


def test_airbag_reference_geometry_id_option_card() -> None:
    text = ("*KEYWORD\n*AIRBAG_REFERENCE_GEOMETRY_ID\n"
            "        10       2.0       3.0       4.0       500         1\n"
            "       1             1.0             2.0             3.0\n*END\n")
    deck = DynaParser.read_string(text)
    rg = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    assert rg.is_id
    assert rg["id"] == 10
    assert (rg["sx"], rg["sy"], rg["sz"]) == (2.0, 3.0, 4.0)
    assert (rg["nido"], rg["iout"]) == (500, 1)
    assert deck.write_string() == text


def test_airbag_reference_geometry_id_card_defaults() -> None:
    # Manual: SX/SY/SZ default to 1.0, IOUT to 0; a blank NIDO means "first NID".
    deck = DynaParser.read_string(
        "*KEYWORD\n*AIRBAG_REFERENCE_GEOMETRY_ID\n"
        "        10\n"
        "       1             1.0             2.0             3.0\n*END\n")
    rg = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    assert (rg["sx"], rg["sy"], rg["sz"]) == (1.0, 1.0, 1.0)
    assert rg["iout"] == 0
    assert rg["nido"] is None


def test_airbag_reference_geometry_all_options_card_order() -> None:
    # With both options the ID card precedes the birth card (manual card order).
    text = ("*KEYWORD\n*AIRBAG_REFERENCE_GEOMETRY_BIRTH_RDT_ID\n"
            "        10       1.5       1.0       1.0       500         1\n"
            "     0.002\n"
            "       1             1.0             2.0             3.0\n*END\n")
    deck = DynaParser.read_string(text)
    rg = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    assert (rg.is_id, rg.is_birth, rg.is_rdt) == (True, True, True)
    assert rg["id"] == 10 and rg.birth == 0.002
    assert deck.write_string() == text


def test_add_airbag_reference_geometry_builder() -> None:
    deck = DynaParser.Deck()
    plain = deck.add_airbag_reference_geometry()
    plain.add_reference_node(1, 1.0, 2.0, 3.0).add_reference_node(2, 4.0, 5.0, 6.0)
    assert plain.name == "*AIRBAG_REFERENCE_GEOMETRY"
    assert plain.reference_nodes() == [(1, 1.0, 2.0, 3.0), (2, 4.0, 5.0, 6.0)]

    opts = deck.add_airbag_reference_geometry(birth=0.003, rdt=True, id=7, sx=2.0, nido=99)
    opts.add_reference_node(5, 0.1, 0.2, 0.3)
    assert opts.name == "*AIRBAG_REFERENCE_GEOMETRY_BIRTH_RDT_ID"

    # what was built re-reads to the same thing, and the writer is idempotent
    out = deck.write_string()
    again = DynaParser.read_string(out)
    assert again.write_string() == out
    assert [kw.name for kw in again.filter("*AIRBAG_REFERENCE_GEOMETRY")] == [
        "*AIRBAG_REFERENCE_GEOMETRY", "*AIRBAG_REFERENCE_GEOMETRY_BIRTH_RDT_ID"]


def test_airbag_reference_geometry_bulk_append_matches_single() -> None:
    # add_reference_node grows the columns per call (quadratic in a loop);
    # add_reference_nodes appends once. Both must produce the same table.
    deck = DynaParser.Deck()
    one = deck.add_airbag_reference_geometry()
    many = deck.add_airbag_reference_geometry()
    rows = [(i, float(i), 2.0 * i, 3.0 * i) for i in range(1, 6)]
    for nid, x, y, z in rows:
        one.add_reference_node(nid, x, y, z)
    many.add_reference_nodes([r[0] for r in rows], [r[1] for r in rows],
                             [r[2] for r in rows], [r[3] for r in rows])
    assert one.reference_nodes() == rows
    assert many.reference_nodes() == rows
    assert one.write() == many.write()
    # appending again extends rather than replaces
    many.add_reference_nodes([99], [1.0], [2.0], [3.0])
    assert len(many.rows) == 6 and many.reference_nodes()[-1] == (99, 1.0, 2.0, 3.0)


def test_airbag_reference_geometry_bulk_append_empty_is_a_no_op() -> None:
    deck = DynaParser.Deck()
    rg = deck.add_airbag_reference_geometry().add_reference_nodes([1], [1.0], [2.0], [3.0])
    rg.add_reference_nodes([], [], [], [])
    assert rg.reference_nodes() == [(1, 1.0, 2.0, 3.0)]


def test_airbag_sensor_cards_are_read_when_rbid_is_negative() -> None:
    """The trigger: what the inflator waits for, and for how long.

    Every field on the three cards carries a unit -- accelerations, a
    duration, a velocity change, a displacement increment -- so kept verbatim
    they went through a unit conversion in the old system, and a bag at the
    wrong threshold does not fire late, it fires or it does not.
    """
    text = ("*KEYWORD\n*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
            "         5         0        -7       1.0       1.0       0.0       0.0       0.0\n"
            "       0.0       0.0       0.0      0.02       2.0\n"
            "       0.0       0.0       0.0       5.0\n"
            "       0.0       0.0       0.0       3.0\n"
            "     700.0    1000.0     293.0        10       1.0      0.01  101325.0   1.2e-09\n"
            "         0\n*END\n")
    deck = DynaParser.read_string(text)
    bag = deck.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]

    assert (bag["amag"], bag["tdur"]) == (0.02, 2.0)
    assert bag["dvmag"] == 5.0
    assert bag["umag"] == 3.0
    assert list(bag.inflator) == []          # they are fields, not verbatim
    assert bag["pe"] == 101325.0             # ... and card 3 is still found
    assert deck.write_string() == text


def test_a_subroutine_inflator_is_still_counted_and_kept() -> None:
    """RBID > 0 is a user subroutine's constants: unnameable, but countable.

    Their number varies and nothing here can say what any of them means; what
    it can do is find card 3 on the other side of them.
    """
    text = ("*KEYWORD\n*AIRBAG_SIMPLE_AIRBAG_MODEL\n"
            "         5         0         3       1.0       1.0       0.0       0.0       0.0\n"
            "         7\n"
            "       1.0       2.0       3.0       4.0       5.0\n"
            "       6.0       7.0\n"
            "     700.0    1000.0     293.0        10       1.0      0.01  101325.0       1.2\n"
            "         0\n*END\n")
    deck = DynaParser.read_string(text)
    bag = deck.filter("*AIRBAG_SIMPLE_AIRBAG_MODEL")[0]

    assert len(list(bag.inflator)) == 3
    assert bag.values.get("amag") is None    # no sensor cards under RBID > 0
    assert bag["pe"] == 101325.0
    assert deck.write_string() == text


_SHELL_ROWS = ("       1       0       1       2       3       4\n"
               "       2       7       2       3       5       4\n")


def test_airbag_shell_reference_geometry_round_trips_in_every_option_form() -> None:
    """Plain, _RDT, _ID, and both option orders read back and write identically."""
    id_card = "        10       2.0       3.0       4.0       500         1\n"
    for suffix, card in (("", ""), ("_RDT", ""), ("_ID", id_card),
                         ("_ID_RDT", id_card), ("_RDT_ID", id_card)):
        text = (f"*KEYWORD\n*AIRBAG_SHELL_REFERENCE_GEOMETRY{suffix}\n"
                + card + _SHELL_ROWS + "*END\n")
        deck = DynaParser.read_string(text)
        assert deck.unsupported_names == [], suffix
        kw = deck.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0]
        assert (kw.is_id, kw.is_rdt) == ("_ID" in suffix, "_RDT" in suffix)
        assert kw.reference_shells() == [(1, 0, 1, 2, 3, 4), (2, 7, 2, 3, 5, 4)]
        assert deck.write_string() == text, suffix
        if kw.is_id:
            assert kw["id"] == 10 and (kw["sx"], kw["sy"], kw["sz"]) == (2.0, 3.0, 4.0)
            assert (kw["nido"], kw["iout"]) == (500, 1)


def test_airbag_shell_reference_geometry_id_defaults_and_blank_pid() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*AIRBAG_SHELL_REFERENCE_GEOMETRY_ID\n"
        "        10\n"
        "       1               1       2       3       4\n*END\n")
    kw = deck.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0]
    assert (kw["sx"], kw["sy"], kw["sz"], kw["iout"]) == (1.0, 1.0, 1.0, 0)
    assert kw["nido"] is None
    assert kw.reference_shells() == [(1, 0, 1, 2, 3, 4)]


def test_airbag_shell_reference_geometry_free_format_comments_and_blanks() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*AIRBAG_SHELL_REFERENCE_GEOMETRY\n"
        "$ eid pid n1 n2 n3 n4\n"
        "1, 0, 1, 2, 3, 4\n"
        "\n"
        "2,7,2,3,5,4\n*END\n")
    kw = deck.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0]
    assert kw.reference_shells() == [(1, 0, 1, 2, 3, 4), (2, 7, 2, 3, 5, 4)]


def test_airbag_shell_reference_geometry_builder() -> None:
    kw = DynaParser.keywords.airbag.AirbagShellReferenceGeometryKeyword(
        "*AIRBAG_SHELL_REFERENCE_GEOMETRY")
    kw.add_reference_shell(1, 0, 1, 2, 3, 4).add_reference_shells(
        [2, 3], [0, 0], [2, 3], [3, 4], [4, 5], [5, 6])
    deck = DynaParser.Deck()
    deck.keywords.append(kw)
    again = DynaParser.read_string(deck.write_string())
    assert again.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0].reference_shells() == [
        (1, 0, 1, 2, 3, 4), (2, 0, 2, 3, 4, 5), (3, 0, 3, 4, 5, 6)]


def test_airbag_reference_geometry_families_do_not_swallow_each_other() -> None:
    from HBMToolbox.DynaParser.core.registry import resolve
    from HBMToolbox.DynaParser.keywords.airbag import AirbagReferenceGeometryKeyword as Nodes
    from HBMToolbox.DynaParser.keywords.airbag import AirbagShellReferenceGeometryKeyword as Shells
    for suffix in ("", "_RDT", "_ID", "_ID_RDT", "_RDT_ID"):
        assert resolve(f"*AIRBAG_SHELL_REFERENCE_GEOMETRY{suffix}")[0] is Shells, suffix
    for suffix in ("", "_BIRTH", "_RDT", "_ID", "_BIRTH_RDT_ID"):
        assert resolve(f"*AIRBAG_REFERENCE_GEOMETRY{suffix}")[0] is Nodes, suffix


def test_airbag_shell_reference_geometry_follows_renumbering() -> None:
    from HBMToolbox.DynaParser.model import ids
    deck = DynaParser.read_string(
        "*KEYWORD\n*AIRBAG_SHELL_REFERENCE_GEOMETRY_ID\n"
        "        10       1.0       1.0       1.0         1         0\n"
        + _SHELL_ROWS + "*END\n")
    kw = deck.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0]
    ids.remap_ids([kw], ids.offset(100), kinds=[ids.NODE])
    assert kw["nido"] == 101
    assert kw.reference_shells() == [(1, 0, 101, 102, 103, 104),
                                     (2, 7, 102, 103, 105, 104)]
    ids.remap_ids([kw], ids.offset(1000), kinds=[ids.ELEMENT])
    ids.remap_ids([kw], ids.offset(50), kinds=[ids.PART])
    assert kw.reference_shells() == [(1001, 0, 101, 102, 103, 104),
                                     (1002, 57, 102, 103, 105, 104)]
    assert kw["id"] == 10                      # the keyword's own id is not an entity


def test_airbag_shell_reference_geometry_is_not_an_element_and_is_reported_on_removal() -> None:
    """The rows reference shells: no element of their own, and a removed part's
    id left in PID is reported as still named, not edited away."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART\none\n         1         1         1\n"
        "*PART\ntwo\n         2         1         1\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "       4             0.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n       1       1       1       2       3       4\n"
        "       2       2       1       2       3       4\n"
        "*AIRBAG_SHELL_REFERENCE_GEOMETRY\n"
        "       1       1       1       2       3       4\n"
        "       2       2       1       2       3       4\n*END\n")
    assert deck.unsupported_names == []
    assert sum(len(kw.table) for kw in deck.filter("*ELEMENT_SHELL")) == 2
    removal = deck.remove_parts([1])
    assert removal.elements == 1 and not removal.complete
    assert [r.owner for r in removal.remaining] == ["*AIRBAG_SHELL_REFERENCE_GEOMETRY"]
    kw = deck.filter("*AIRBAG_SHELL_REFERENCE_GEOMETRY")[0]
    assert len(kw.reference_shells()) == 2           # left for a person to decide


_NODE_GEOMETRY = ("*NODE\n"
                  "       1             0.0             0.0             0.0\n"
                  "       2             1.0             0.0             0.0\n"
                  "       3             1.0             1.0             0.0\n")


def test_airbag_reference_geometry_nido_follows_renumbering() -> None:
    from HBMToolbox.DynaParser.model import ids
    deck = DynaParser.read_string(
        "*KEYWORD\n" + _NODE_GEOMETRY + "*AIRBAG_REFERENCE_GEOMETRY_ID\n"
        "        10       1.0       1.0       1.0         2         0\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n*END\n")
    kw = deck.filter("*AIRBAG_REFERENCE_GEOMETRY")[0]
    deck.renumber_references("node", 2, 200)
    assert kw["nido"] == 200
    assert kw["id"] == 10
    ids.remap_ids([kw], ids.offset(100), kinds=[ids.NODE])
    assert kw["nido"] == 300


def test_airbag_reference_geometry_nido_is_validated() -> None:
    def missing_nodes(text: str) -> list[int]:
        report = DynaParser.read_string(text).validate()
        return [d.missing_id for d in report.dangling if d.kind == "node"]
    head = "*KEYWORD\n" + _NODE_GEOMETRY
    card = ("*AIRBAG_REFERENCE_GEOMETRY_ID\n"
            "        10       1.0       1.0       1.0{:>10}         0\n")
    rows = "       1             0.0             0.0             0.0\n*END\n"
    assert missing_nodes(head + card.format("99") + rows) == [99]
    assert missing_nodes(head + card.format("2") + rows) == []
    assert missing_nodes(head + card.format("") + rows) == []
    assert missing_nodes(head + "*AIRBAG_REFERENCE_GEOMETRY\n" + rows) == []
