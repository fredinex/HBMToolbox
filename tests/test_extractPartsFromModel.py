"""The part-dependency report used by scripts/extractPartsFromModel.py.

The reduced-model construction lives in the library and is tested in
``test_reduce.py``; this file covers the script's reporting / CLI surface.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from HBMToolbox import DynaParser

# Load the example script as a module (it lives in scripts/, not the package).
_spec = importlib.util.spec_from_file_location(
    "extractPartsFromModel",
    Path(__file__).resolve().parent.parent / "scripts" / "extractPartsFromModel.py",
)
pdep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pdep)

_MODEL = (
    "*KEYWORD\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*SECTION_SOLID\n        13         1\n"
    "*HOURGLASS\n         1         6\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\nrib cortical\n         3        12         7         0         1\n"
    "*PART\nrib trabecular\n         5        13         7\n"
    "*PART\nother\n         9        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             0.0             1.0             0.0\n"
    "       4             0.0             1.0             0.0\n"
    "       5             2.0             0.0             0.0\n"
    "*ELEMENT_SHELL\n"
    "      10       3       1       2       3       4\n"
    "      20       3       2       5       3       4\n"
    "*ELEMENT_SOLID\n"
    "     100       5       1       2       3       4       1       2       3       4\n"
    "*ELEMENT_SHELL\n     200       9       1       2       3       4\n"
    "*SET_PART_LIST\n       100\n         3         5\n"
    "*SET_SHELL_LIST\n       200\n        10        20\n"
    "*SET_NODE_LIST\n       300\n         1         2\n"
    "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID\n         1contact on rib\n"
    "         3         0         3         0\n"
    "*DAMPING_PART_STIFFNESS\n         3       0.1\n"
    "*CONSTRAINED_RIGID_BODIES\n         5         3\n"
    "*END\n"
)


def _deck():
    return DynaParser.read_string(_MODEL)


def test_part_mesh_collects_elements_and_nodes() -> None:
    deck = _deck()
    eids, nids, by_type = pdep.part_mesh(deck, {3, 5})
    assert sorted(eids) == [10, 20, 100]       # part 9's shell 200 excluded
    assert nids == [1, 2, 3, 4, 5]
    assert by_type == {"*ELEMENT_SHELL": 2, "*ELEMENT_SOLID": 1}


def test_downward_attributes() -> None:
    deck = _deck()
    attrs = pdep.part_attributes(deck, 3)
    joined = " ".join(attrs)
    assert "section   12  (*SECTION_SHELL)" in joined
    assert "material  7  (*MAT_ELASTIC)" in joined
    assert "hourglass 1  (*HOURGLASS)" in joined


def test_main_reports_what_references_the_parts(tmp_path, capsys) -> None:
    # The upward half is Tools.part_references (tested in test_references.py);
    # this checks the script prints it.
    model = tmp_path / "m.k"
    model.write_text(_MODEL, encoding="utf-8")
    assert pdep.main([str(model), "--part", "3,5"]) == 0
    out = capsys.readouterr().out
    assert "sets      *SET_PART_LIST 100 ids: 3, 5" in out
    assert "sets      *SET_SHELL_LIST 200 ids: 10, 20" in out
    assert "sets      *SET_NODE_LIST 300 ids: 1, 2" in out
    assert "direct    *CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID 'contact on rib' field 'surfa': 3" \
        in out
    assert "*DAMPING_PART_STIFFNESS 3 field 'pid': 3" in out
    assert "*CONSTRAINED_RIGID_BODIES field 'pidl': 5" in out
    assert "part 9" not in out and "not searched" not in out


def test_parts_in_set_resolves_members() -> None:
    deck = _deck()
    assert pdep.parts_in_set(deck, 100) == [3, 5]


def test_parts_in_set_unknown_raises() -> None:
    import pytest

    deck = _deck()
    with pytest.raises(SystemExit):
        pdep.parts_in_set(deck, 999)


def test_main_part_set_expands_to_members(tmp_path) -> None:
    model = tmp_path / "m.k"
    model.write_text(_MODEL, encoding="utf-8")
    out = tmp_path / "reduced.k"
    rc = pdep.main([str(model), "--part-set", "100", "-o", str(out)])
    assert rc == 0
    reduced = DynaParser.read(out)
    assert sorted(p["pid"] for p in reduced.parts) == [3, 5]


def test_main_element_seed_writes_reduced_model(tmp_path) -> None:
    model = tmp_path / "m.k"
    model.write_text(_MODEL, encoding="utf-8")
    out = tmp_path / "reduced.k"
    rc = pdep.main([str(model), "--element", "10,20", "-o", str(out)])
    assert rc == 0
    reduced = DynaParser.read(out)
    # Element seed keeps part 3's definition; the contact (whole part 3) comes in.
    assert sorted(p["pid"] for p in reduced.parts) == [3]
    assert len(reduced.filter("*CONTACT")) == 1


def test_main_requires_a_seed(tmp_path) -> None:
    import pytest

    model = tmp_path / "m.k"
    model.write_text(_MODEL, encoding="utf-8")
    with pytest.raises(SystemExit):
        pdep.main([str(model)])      # no --part / --part-set / --element
