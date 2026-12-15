"""deck.validate(): dangling references and duplicate ids."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_clean_model_validates_ok() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*PART\np\n         1         5         0\n"
        "*SECTION_SHELL\n         5         2\n*END\n"
    )
    report = deck.validate()
    assert report.ok
    assert bool(report) is True


def test_reports_duplicate_and_dangling() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       1             1.0             0.0             0.0\n"
        "*PART\np\n         1         9         0\n*END\n"
    )
    report = deck.validate()
    assert not report.ok
    assert any(d.category == "node" and d.id == 1 and d.count == 2 for d in report.duplicates)
    assert any(d.kind == "section" and d.missing_id == 9 for d in report.dangling)


def test_dangling_element_nodes_reported_once_per_pair() -> None:
    # elements referencing undefined nodes: one ref per (element, missing node),
    # and a degenerate element that repeats a missing node is reported only once
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             1.0             1.0             0.0\n"
        "*ELEMENT_SHELL\n"
        "       1       5       1       2      99     100\n"       # 99, 100 missing
        "       2       5       1       2       3\n"               # all defined
        "*ELEMENT_SOLID\n"
        "       3       5       1      99      99      99\n"        # 99 repeated
        "*END\n"
    )
    node_refs = sorted((d.referrer, d.missing_id)
                       for d in deck.graph.dangling_references() if d.kind == "node")
    assert node_refs == [(1, 99), (1, 100), (3, 99)]


def test_validate_resolves_parameter_id_fields() -> None:
    # an entity id given as a &name parameter reference must be resolved, not
    # int()-ed as a raw ParameterRef (which used to crash duplicate_ids)
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nI pid          7\n"
        "*NODE\n       1             0.0             0.0             0.0\n"
        "*PART\na\n         7         5         0\n"
        "*PART\nb\n     &pid         5         0\n"
        "*SECTION_SHELL\n         5         2\n*END\n"
    )
    report = deck.validate()                    # no longer raises TypeError
    # the &pid part resolves to 7, colliding with the literal-7 part
    assert any(d.category == "part" and d.id == 7 and d.count == 2
               for d in report.duplicates)


def test_element_ids_are_duplicates_only_within_a_family() -> None:
    # An element's identity is (family, id): a shell and a solid may both be
    # element 5, so numbering each family from 1 is legal and must not report.
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "*ELEMENT_SHELL\n"
        "       1       1       1       1       1       1\n"
        "*ELEMENT_SOLID\n"
        "       1       1       1       1       1       1       1       1       1       1\n"
        "*END\n"
    )
    assert deck.validate().duplicates == []


def test_duplicate_element_id_within_one_family_names_that_family() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "*ELEMENT_SHELL\n"
        "       5       1       1       1       1       1\n"
        "       5       1       1       1       1       1\n"
        "*ELEMENT_SOLID\n"
        "       5       1       1       1       1       1       1       1       1       1\n"
        "*END\n"
    )
    duplicates = deck.validate().duplicates
    assert [(d.category, d.id, d.count) for d in duplicates] == [("element_shell", 5, 2)]


def test_ok_and_complete_are_separate_answers() -> None:
    """A deck read in full, with nothing wrong in it, answers both."""
    report = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*PART\np\n         1         5         0\n"
        "*SECTION_SHELL\n         5         2\n*END\n"
    ).validate()
    assert report.ok and report.complete
    assert report.unresolved_includes == []


def test_bool_still_means_ok_alone() -> None:
    """``bool(report)`` is what the deck contains, not whether all of it arrived.

    Callers have asked it that way since before ``complete`` existed (see
    tests/test_reduce.py), so folding coverage in would change their answer.
    """
    from HBMToolbox.DynaParser.model.graph import ValidationReport
    from HBMToolbox.DynaParser.model.includes import UnresolvedInclude

    report = ValidationReport([], [], [UnresolvedInclude("gone.k", "main.k")])
    assert bool(report) is True
    assert report.ok and not report.complete


# -- references off the id registry: contacts, constraints, and the rest ----------
def _c10(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


_MESH = ("*NODE\n"
         "       1             0.0             0.0             0.0\n"
         "       2             1.0             0.0             0.0\n"
         "       3             1.0             1.0             0.0\n"
         "       4             0.0             1.0             0.0\n"
         "*PART\np\n" + _c10(3, 5, 0) + "*SECTION_SHELL\n" + _c10(5, 2)
         + "*ELEMENT_SHELL\n      10       3       1       2       3       4\n")


def _deck(*blocks: str):
    return DynaParser.read_string("*KEYWORD\n" + _MESH + "".join(blocks) + "*END\n")


def test_a_contact_naming_an_undefined_part_set_is_dangling() -> None:
    """SURFATYP = 2: SURFA is a part set, and part set 7 is not in the deck."""
    report = _deck("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + _c10(7, 3, 2, 3)).validate()
    assert [(d.category, d.referrer, d.kind, d.missing_id) for d in report.dangling] == [
        ("contact_automatic_surface_to_surface", "#1", "part_set", 7)]


def test_a_contact_whose_surfaces_exist_is_clean() -> None:
    report = _deck("*SET_PART_LIST\n" + _c10(7) + _c10(3),
                   "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + _c10(7, 3, 2, 3)).validate()
    assert report.ok and report.complete


def test_a_nodal_rigid_body_naming_an_undefined_node_set_is_dangling() -> None:
    report = _deck("*CONSTRAINED_NODAL_RIGID_BODY\n" + _c10(9, 0, 50)).validate()
    assert [(d.kind, d.missing_id) for d in report.dangling] == [("node_set", 50)]


def test_an_id_a_verbatim_block_may_define_is_unverified_not_dangling() -> None:
    """*DEFINE_COORDINATE_IGES is kept verbatim: coordinate system 4 may be in it."""
    report = _deck("*CONSTRAINED_NODAL_RIGID_BODY\n" + _c10(9, 4, 0),
                   "*DEFINE_COORDINATE_IGES\n" + _c10(4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
                   ).validate()
    assert report.ok                       # nothing contradicts itself ...
    assert not report.complete             # ... but not everything could be checked
    [unverified] = report.unverified
    assert (unverified.kind, unverified.missing_id) == ("coordinate", 4)
    assert unverified.because == ("*DEFINE_COORDINATE_IGES",)


def test_damping_part_stiffness_set_names_a_part_set() -> None:
    deck = _deck("*SET_PART_LIST\n" + _c10(80) + _c10(3),
                 "*DAMPING_PART_STIFFNESS_SET\n" + _c10(80, 0.25))
    assert deck.validate().ok


def test_a_beam_part_has_its_section() -> None:
    """The section index held only solid / shell forms: a beam part's was 'missing'."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART\nmuscle\n" + _c10(4, 6, 0) + "*SECTION_BEAM\n"
        + _c10(6, 3) + _c10(0.0) + "*END\n")
    assert deck.graph.section_of_part(4) is not None
    assert not [d for d in deck.validate().dangling if d.kind == "section"]


def test_an_untitled_part_survives_its_own_round_trip() -> None:
    """add_part(1) writes a blank heading; read back, it was the PID card."""
    deck = DynaParser.Deck()
    deck.add_part(1)
    again = DynaParser.read_string(deck.write_string())
    assert list(again.graph.parts) == [1]
