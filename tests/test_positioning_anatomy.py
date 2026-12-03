"""Anatomy discovery (Tools.positioning.anatomy) on a synthetic leg (tests/_anatomy_model.py)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.Tools.positioning import AnatomySpec, PartSelector, discover

sys.path.insert(0, str(Path(__file__).parent))
import _anatomy_model as M  # noqa: E402


@pytest.fixture(scope="module")
def deck():
    return DynaParser.read_string(M.build_model())


@pytest.fixture(scope="module")
def anatomy(deck):
    return discover(deck, AnatomySpec.from_dict(M.SPEC))


def _why(an, what: str) -> list[str]:
    return [w.why for w in an.warnings if what in w.what]


# -- selectors ------------------------------------------------------------------

def test_selector_regex_ids_and_excludes(deck) -> None:
    assert PartSelector(titles=["^Femur"]).select(deck) == [1, 2]
    assert PartSelector(titles=["tendon$"], ids=["1-2", 14]).select(deck) == [1, 2, 12, 13, 14, 15]
    assert PartSelector(titles=["^Femur"], exclude_ids=[2]).select(deck) == [1]
    assert PartSelector(ids=["10-16"], exclude_titles=["tendon"]).select(deck) == [10, 11, 14, 16]
    assert PartSelector(ids=["5-9"]).select(deck) == []
    assert PartSelector().select(deck) == []


def test_selector_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="runs backwards"):
        PartSelector(ids=["9-3"])
    with pytest.raises(ValueError, match="not an id"):
        PartSelector(ids=["abc"])
    with pytest.raises(ValueError, match="regular expression"):
        PartSelector(titles=["("])
    with pytest.raises(ValueError, match="bogus"):
        PartSelector.from_dict({"bogus": 1})


# -- the spec ----------------------------------------------------------------------

def test_toml_roundtrip_and_relative_tree(tmp_path) -> None:
    f = tmp_path / "a.toml"
    f.write_text('[classify]\nbone = {titles = ["^Femur"]}\n'
                 'muscle = {ids = ["10-11"]}\n[bones]\nfemur = {titles = ["Femur"]}\n'
                 '[tree]\nfile = "tree.key"\ndummy = 1\n'
                 '[[joint]]\nname = "knee"\n[[joint]]\nname = "hip"\n[pose]\nknee = 30.0\n')
    spec = AnatomySpec.from_toml(f)
    assert set(spec.classify) == {"bone", "muscle"}
    assert set(spec.bones) == {"femur"}
    assert spec.tree == {"file": str(tmp_path / "tree.key"), "dummy": 1}
    assert [j["name"] for j in spec.joints] == ["knee", "hip"]
    assert spec.pose == {"knee": 30.0}


@pytest.mark.parametrize("bad, match", [
    ({"classify": {"bone": {}, "bones": {}, "joints": {}}}, r"bones.*joints"),
    ({}, "missing"),
    ({"classify": {}, "extra": {}}, "extra"),
    ({"classify": {"bone": {"title": ["x"]}}}, "title"),
    ({"classify": {}, "tree": "x"}, "tree"),
    ({"classify": {}, "joint": [1]}, "joint"),
    ({"classify": {}, "pose": 3}, "pose"),
])
def test_spec_errors(bad, match) -> None:
    with pytest.raises(ValueError, match=match):
        AnatomySpec.from_dict(bad)


def test_toml_syntax_error_names_file(tmp_path) -> None:
    f = tmp_path / "bad.toml"
    f.write_text("[classify\n")
    with pytest.raises(ValueError, match="bad.toml"):
        AnatomySpec.from_toml(f)


# -- classification -------------------------------------------------------------------

def test_classes_and_unclassified(anatomy) -> None:
    assert anatomy.classes[1] == "bone" and anatomy.classes[12] == "tendon"
    assert anatomy.classes[14] == "muscle" and anatomy.classes[20] == "ligament"
    assert anatomy.classes[30] == "fibre"
    assert anatomy.unclassified == [40, 41]
    assert anatomy.unclassified_touching == [40]
    assert any("Skin patch" in w.what for w in anatomy.warnings)


def test_class_conflict_reported_not_guessed(deck) -> None:
    d = copy.deepcopy(M.SPEC)
    d["classify"]["other"] = {"ids": [10]}
    an = discover(deck, AnatomySpec.from_dict(d))
    assert an.conflicts == {10: ["muscle", "other"]}
    assert 10 not in an.classes
    assert _why(an, "Rectus")
    assert an.unit_of_part(10) is None


# -- bones --------------------------------------------------------------------------------

def test_auto_bone_groups(anatomy) -> None:
    assert anatomy.bones == {"Femur cortical": [1, 2], "Tibia cortical": [3, 4]}


def test_named_bone_groups(deck) -> None:
    d = copy.deepcopy(M.SPEC)
    d["bones"] = {"femur": {"ids": [1, 2]}, "tibia": {"ids": [3]}}
    an = discover(deck, AnatomySpec.from_dict(d))
    assert an.bones == {"femur": [1, 2], "tibia": [3]}
    assert any("Tibia trabecular" in w.what for w in an.warnings)      # in no group
    assert an.unit("Rectus femoris").bones == ["femur", "tibia"]


# -- units ----------------------------------------------------------------------------------

def test_shared_tendon_makes_one_unit(anatomy) -> None:
    assert [u.name for u in anatomy.units] == ["Rectus femoris", "Soleus", "Biceps"]
    rect = anatomy.unit("Rectus femoris")
    assert rect.muscle_parts == [10, 11] and rect.tendon_parts == [12, 13]
    assert anatomy.unit_of_part(11) is rect


def test_junction_nodes(anatomy) -> None:
    rect = anatomy.unit("Rectus femoris")
    expect = set(M.plane_nodes(12, 0, 6)) | set(M.plane_nodes(13, 0, 14))
    assert set(rect.junction_nodes) == expect and len(expect) == 12
    assert anatomy.unit("Soleus").junction_nodes == []


def test_attachments_by_tied_contact(anatomy) -> None:
    rect = anatomy.unit("Rectus femoris")
    by = {(a.part, a.bone): a for a in rect.attachments}
    q = by[(12, "Femur cortical")]
    assert q.contact == "tie quad tendon to femur"
    assert q.nodes == M.plane_nodes(12, 0, 4)
    p = by[(13, "Tibia cortical")]                        # master is a part set
    assert p.contact == "tie patellar tendon" and p.nodes == M.plane_nodes(13, 0, 16)
    assert len(rect.attachments) == 2
    assert anatomy.bones_of(rect) == ["Femur cortical", "Tibia cortical"]
    assert anatomy.bones_of("Rectus femoris") == rect.bones


def test_attachments_by_shared_nodes(anatomy) -> None:
    bic = anatomy.unit("Biceps")
    (a,) = bic.attachments
    assert a.part == 15 and a.bone == "Tibia cortical" and a.contact is None
    assert a.nodes == M.plane_nodes(15, 0, 13)


def test_ligament_bones(anatomy) -> None:
    assert anatomy.ligaments == {20: ["Femur cortical", "Tibia cortical"]}
    assert {a.contact for a in anatomy.attachments if a.part == 20} == {
        "tie ligament to femur", "tie ligament to tibia"}


def test_unresolvable_side_is_skipped(anatomy) -> None:
    (s,) = anatomy.skipped
    assert s.what == "tie unresolvable" and "not resolved" in s.why


# -- fibres --------------------------------------------------------------------------------

def test_fibres_assigned_to_unit(anatomy) -> None:
    rect = anatomy.unit("Rectus femoris")
    assert rect.fibre_count == 12 and rect.fibre_parts == [30, 31]
    assert rect.fibre_length == pytest.approx(12.0)
    assert anatomy.unit("Biceps").fibre_count == 0


def test_fibre_element_on_no_unit_reported(anatomy) -> None:
    assert anatomy.fibre_unassigned == [13]
    assert "no muscle or tendon" in _why(anatomy, "Fibre rectus")[0]


# -- warnings ---------------------------------------------------------------------------------

def test_warnings(anatomy) -> None:
    assert "has no tendon" in _why(anatomy, "Soleus")
    assert any("0 bone" in w for w in _why(anatomy, "Soleus"))
    assert any("1 bone" in w for w in _why(anatomy, "Biceps"))
    assert not _why(anatomy, "Rectus")


def test_tendon_without_attachment(deck) -> None:
    an = discover(DynaParser.read_string(M.build_model(contacts=False)),
                  AnatomySpec.from_dict(M.SPEC))
    for name in ("Quadriceps tendon", "Patellar tendon"):
        assert "is not attached to any bone" in _why(an, name)
    assert not _why(an, "Biceps tendon")                    # attached by shared nodes
    assert an.skipped == [] and an.ligaments[20] == []


# -- output --------------------------------------------------------------------------------------

def test_to_dict_is_json(anatomy) -> None:
    d = json.loads(json.dumps(anatomy.to_dict()))
    assert d["bones"]["Femur cortical"] == [1, 2]
    unit = next(u for u in d["units"] if u["name"] == "Rectus femoris")
    assert unit["fibre_count"] == 12 and unit["bones"] == ["Femur cortical", "Tibia cortical"]
    assert d["skipped"][0]["what"] == "tie unresolvable"
    assert d["ligaments"]["20"] == ["Femur cortical", "Tibia cortical"]


def test_summary_mentions_the_findings(anatomy) -> None:
    text = anatomy.summary()
    for s in ("Rectus femoris", "tie quad tendon to femur", "shared nodes", "Skipped (1)",
              "Collateral ligament", "Skin patch"):
        assert s in text


def test_one_tied_contact_gives_each_tendon_its_own_bone() -> None:
    """One contact, two tendons on its slave side, both bones on its master side: a
    soft node goes to the bone nearest to it, not to every bone of the master side."""
    deck = DynaParser.read_string(M.build_model(pair=True))
    an = discover(deck, AnatomySpec.from_dict(M.SPEC))
    by_part = {p: sorted({a.bone for a in an.attachments if a.part == p}) for p in (50, 51)}
    assert by_part == {50: ["Femur cortical"], 51: ["Tibia cortical"]}
    for a in an.attachments:
        if a.part in (50, 51):
            assert a.contact == "tie both tendons"
            assert a.nodes == M.plane_nodes(a.part, 1, 10)
