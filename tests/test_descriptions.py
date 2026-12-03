"""The documented field descriptions (``HBMToolbox/DynaParser/defaults``)."""

from __future__ import annotations

import json

from HBMToolbox.DynaParser.core import registry
from HBMToolbox.DynaParser.defaults import (
    _DESCRIPTIONS_FILE,
    documented_description,
    extract_descriptions,
)


def _all_texts() -> list[str]:
    data = json.loads(_DESCRIPTIONS_FILE.read_text(encoding="utf8"))["keywords"]
    return [text for fields in data.values() for text in fields.values()]


def test_known_fields() -> None:
    assert documented_description("*SECTION_SHELL", "elform") == "Element formulation options"
    assert documented_description("*SECTION_SHELL", "t1").startswith("Shell thickness at node")
    assert documented_description("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", "fs") == (
        "Static coefficient of friction")
    assert documented_description("*MAT_ELASTIC", "ro") == "Mass density"
    assert documented_description("*PART", "secid").startswith("Section identification")


def test_materials_by_name_and_number() -> None:
    assert documented_description("*MAT_024", "etan") == documented_description(
        "*MAT_PIECEWISE_LINEAR_PLASTICITY", "etan") == "Tangent modulus"


def test_whole_keyword_and_unknowns() -> None:
    fields = documented_description("*SECTION_SHELL")
    assert fields["elform"] and "t1" in fields
    assert documented_description("*NO_SUCH_KEYWORD") == {}
    assert documented_description("*NO_SUCH_KEYWORD", "x") == ""
    assert documented_description("*SECTION_SHELL", "nosuchfield") == ""


def test_class_name_and_case_agree() -> None:
    cls, _ = registry.resolve("*SECTION_SHELL")
    assert documented_description(cls) == documented_description("*SECTION_SHELL")
    assert documented_description(cls, "ELFORM") == documented_description(cls, "elform")


def test_every_text_is_short_and_clean() -> None:
    texts = _all_texts()
    assert len(texts) > 1500
    assert all(t and len(t) <= extract_descriptions.MAX_DESCRIPTION for t in texts)
    assert not [t for t in texts if "VARIABLE" in t or "LS-DYNA R" in t or "EQ." in t]
    assert not [t for t in texts if t.endswith((",", ":", "(", "-"))]


def test_describe_cleans_the_manual_text() -> None:
    describe = extract_descriptions.describe
    assert describe("Static coeﬃcient of friction. If FS is > 0 EQ.2: a table") == (
        "Static coefficient of friction")
    assert describe("GT.0: Load curve ID") == ""
    assert describe("Load curve ID (see *DEFINE_- CURVE) defining the force") == (
        "Load curve ID defining the force")
    cut = describe("word " * 60)
    assert len(cut) <= extract_descriptions.MAX_DESCRIPTION and cut.endswith("…")


def test_a_heading_or_the_next_row_run_into_the_text_is_cut():
    from HBMToolbox.DynaParser.defaults.extract_descriptions import describe

    assert describe("Izz , zz component of the inertia tensor Inertia Card 3") == \
        "Izz , zz component of the inertia tensor"
    assert describe("Set ID Beam Element ID Cards") == "Set ID"
    assert describe("Effective plastic strain HISVn Define the nth history variable "
                    "Optional Local Axes Cards for NAXES") == "Effective plastic strain"
    assert describe("Load curve ID or Table ID Load Curve") == "Load curve ID or Table ID"
    # "on Card 2" is the text's own
    assert "Card 2" in describe("Flag to check for non-existing parts on Card 2")


def test_nodes_and_elements_read_as_columns_have_descriptions_too():
    from HBMToolbox.DynaParser.defaults import documented_description

    assert documented_description("*NODE", "x") == "x coordinate"
    assert documented_description("*NODE", "tc") == "Translational Constraint"
    assert documented_description("*ELEMENT_SHELL", "thic1") == "Shell thickness at node 1"
    assert documented_description("*ELEMENT_SHELL", "pid") == "Part ID"
    assert documented_description("*ELEMENT_BEAM", "n3") == "Nodal point 3 for orientation"
    assert documented_description("*ELEMENT_SHELL", "ns4") == "Scalar node 4"


def test_a_bulk_class_offers_its_columns_and_a_run_variable_its_members():
    from types import SimpleNamespace

    from HBMToolbox.DynaParser.defaults import extract_descriptions as ed
    from HBMToolbox.DynaParser.keywords.element import ElementShellKeyword
    from HBMToolbox.DynaParser.keywords.node import NodeKeyword

    assert {"nid", "x", "y", "z", "tc", "rc"} <= set(ed._fields_of(NodeKeyword))
    shell = ed._fields_of(ElementShellKeyword)
    assert {"eid", "pid", "n1", "thic1", "offset"} <= set(shell)
    assert not any(name.startswith("blank") for name in shell)
    fields = {k: SimpleNamespace(name=k) for k in ("n1", "n2", "n10", "pid")}
    assert ed._keys_for("Ni", fields, None) == ["n1", "n2", "n10"]
    assert ed._keys_for("PID", fields, None) == ["pid"]
    assert ed._keys_for("XYZ", fields, None) == []


def test_a_variable_row_run_into_the_text_is_cut():
    from HBMToolbox.DynaParser.defaults.extract_descriptions import describe

    assert describe("Nodal point 4 N5 - N8 Mid-side nodes for eight node shell") == \
        "Nodal point 4"
    assert describe("Scalar node 4 MIDi Material ID of integration point i") == \
        "Scalar node 4"
