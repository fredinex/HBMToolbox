"""Deck comparison: identity from the id registry, the ``_ID`` option, collections.

``test_compare.py`` pins the value-level contract; this file pins what the
comparison pairs keywords *by* (the id registry's namespaces), the contact that
gained an ``_ID``, the semantics declared for every collection a keyword holds
and the comparison of a deck read in the long format.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.cards import Cards
from HBMToolbox.DynaParser.core.generic import EncryptedBlock, RawBlockKeyword
from HBMToolbox.DynaParser.core.registry import registered_classes
from HBMToolbox.DynaParser.core.table import TableBody
from HBMToolbox.DynaParser.keywords.element import _ElementKeyword
from HBMToolbox.DynaParser.keywords.node import NodeKeyword
from HBMToolbox.DynaParser.keywords.parameter import _ParameterBase
from HBMToolbox.DynaParser.model import ids

compare_module = importlib.import_module("HBMToolbox.DynaParser.compare")

_EXACT = {"eps": 0.0, "rtol": 0.0, "atol": 0.0}


def _deck(text: str):
    return DynaParser.read_string("*KEYWORD\n" + text + "*END\n")


def _diffs(a: str, b: str, **kw):
    return DynaParser.compare(_deck(a), _deck(b), **kw)


def _fields(report) -> list:
    return [(d.kind, d.entity, d.field) for d in report.differences]


def _samples():
    """One empty-bodied instance of every registered keyword class."""
    for cls in sorted(set(registered_classes().values()), key=lambda c: c.__name__):
        yield cls, cls.read_block(cls.keyword or "*X", cls.keyword or "*X", [])[0]


# -- identity from the id registry -------------------------------------------- #

_MATERIAL = "*{kind}\n         7   7.85e-9  210000.0       0.3\n"


def test_a_material_whose_type_changed_is_one_entity() -> None:
    report = _diffs(_MATERIAL.format(kind="MAT_ELASTIC"), _MATERIAL.format(kind="MAT_RIGID"))
    # not removed + added: material ids are unique across the types
    assert _fields(report) == [("changed", "*MAT_RIGID 7", "keyword")]
    difference = report.differences[0]
    assert (difference.old, difference.new) == ("*MAT_ELASTIC", "*MAT_RIGID")


def test_a_material_that_changed_type_and_value_reports_both() -> None:
    new = _MATERIAL.format(kind="MAT_RIGID").replace("210000.0", "200000.0")
    report = _diffs(_MATERIAL.format(kind="MAT_ELASTIC"), new)
    assert ("changed", "*MAT_RIGID 7", "keyword") in _fields(report)
    assert any(d.field == "values.e" and (d.old, d.new) == (210000.0, 200000.0)
               for d in report.differences)
    assert not [d for d in report.differences if d.kind in ("added", "removed")]


def test_set_kinds_are_namespaces_of_their_own() -> None:
    node = "*SET_NODE_LIST\n         1\n         1         2\n"
    part = "*SET_PART_LIST\n         1\n         1         2\n"
    report = _diffs(node, part)
    assert _fields(report) == [("removed", "*SET_NODE_LIST 1", None),
                               ("added", "*SET_PART_LIST 1", None)]
    assert _diffs(node, node).equal


def test_curves_tables_and_functions_share_one_namespace() -> None:
    curve = "*DEFINE_CURVE\n         5\n                 0.0                 0.0\n"
    function = "*DEFINE_FUNCTION\n         5\nf(a)=a\n"
    report = _diffs(curve, function)
    assert not [d for d in report.differences if d.kind in ("added", "removed")
                and d.field is None]
    assert any(d.field == "keyword" for d in report.differences)


def test_an_add_card_does_not_collide_with_the_material_it_extends() -> None:
    both = (_MATERIAL.format(kind="MAT_ELASTIC")
            + "*MAT_ADD_EROSION\n         7\n")
    report = _diffs(both, both)
    assert report.equal and report.diagnostics == []


def test_a_material_is_identified_by_its_own_id_not_a_curve_it_names() -> None:
    # the old heuristic took the first id-like field, an ``lcid`` before ``mid``
    keyword = DynaParser.read_string(
        "*KEYWORD\n*MAT_LOW_DENSITY_FOAM\n         7   1.0e-9       1.0\n*END\n").keywords
    material = next(k for k in keyword if k.name.startswith("*MAT_"))
    assert compare_module._identity(material) == ("material", 7)


@pytest.mark.parametrize("cls_sample", list(_samples()), ids=lambda cs: cs[0].__name__)
def test_every_registered_class_has_its_identity_from_the_registry_or_a_declaration(
        cls_sample, monkeypatch) -> None:
    cls, sample = cls_sample

    def heuristic(*args, **kwargs):
        raise AssertionError(f"{cls.__name__} would be identified by the heuristic")

    monkeypatch.setattr(compare_module, "_heuristic_identity", heuristic)
    refs = ids.refs_for(sample)
    assert refs is not None or cls.identity_fields is not None, cls.__name__
    compare_module._resolve_identity(sample)          # never reaches the heuristic


def test_a_declared_identity_agrees_with_the_registry() -> None:
    # where a class declares its identity AND the registry says which field
    # defines its id, the declaration names a field the registry defines --
    # otherwise the declaration overrides the registry, which has to be meant
    overrides = []
    for cls, sample in _samples():
        declared = cls.identity_fields
        if not declared:
            continue
        refs = ids.refs_for(sample) or ()
        defined = {r.name for r in refs if r.role == ids.DEFINES and r.scalar}
        if defined and not defined & set(declared):
            overrides.append(cls.__name__)
    assert overrides == []


def test_the_heuristic_remains_for_a_keyword_the_registry_has_no_declaration_for() -> None:
    class Undeclared:
        identity_fields = None
        name = "*FOO"
        canonical_name = "*FOO"
        values = {"lcid": 4, "pid": 9}

    assert compare_module._identity(Undeclared()) == ("*FOO", 9)


# -- *CONTACT_..._ID --------------------------------------------------------------- #

_CONTACT = ("*CONTACT_AUTOMATIC_SINGLE_SURFACE{option}\n{heading}"
            "{surfa:>10}         0         0         0         0         0         0         0\n"
            "         0         0         0         0         0         0         0         0\n")


def _contact(option: str = "", cid: int | None = None, surfa: int = 3,
             heading: str = "") -> str:
    head = "" if cid is None else f"{cid:>10}{heading}\n"
    return _CONTACT.format(option=option, heading=head, surfa=surfa)


def test_a_contact_that_gained_the_id_option_is_one_entity() -> None:
    report = _diffs(_contact(), _contact("_ID", 7))
    assert _fields(report) == [("changed", "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID 7", "cid")]
    assert (report.differences[0].old, report.differences[0].new) == (None, 7)
    assert any("_ID" in d for d in report.diagnostics)


def test_a_contact_that_lost_the_id_option_is_one_entity() -> None:
    report = _diffs(_contact("_ID", 7), _contact())
    assert _fields(report) == [("changed", "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID 7", "cid")]
    assert (report.differences[0].old, report.differences[0].new) == (7, None)


def test_a_contact_that_gained_an_id_and_changed_a_field() -> None:
    report = _diffs(_contact(surfa=3), _contact("_ID", 7, surfa=4))
    fields = _fields(report)
    assert ("changed", "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID 7", "cid") in fields
    assert any(d.field == "values.surfa" and (d.old, d.new) == (3, 4)
               for d in report.differences)
    assert not [d for d in report.differences if d.kind in ("added", "removed")]


def test_contacts_gaining_the_id_in_another_order_meet_their_counterparts() -> None:
    old = _contact(surfa=3) + _contact(surfa=4)
    new = _contact("_ID", 8, surfa=4) + _contact("_ID", 7, surfa=3)
    report = _diffs(old, new)
    assert sorted(_fields(report)) == [
        ("changed", "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID 7", "cid"),
        ("changed", "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID 8", "cid")]


def test_a_contact_of_another_family_is_never_paired_across_the_id_option() -> None:
    other = _contact("_ID", 7).replace("SINGLE_SURFACE", "NODES_TO_SURFACE")
    report = _diffs(_contact(), other)
    assert sorted(d.kind for d in report.differences) == ["added", "removed"]


def test_a_changed_contact_id_is_a_new_contact() -> None:
    report = _diffs(_contact("_ID", 7), _contact("_ID", 8))
    assert sorted(d.kind for d in report.differences) == ["added", "removed"]


# -- collections: every class decides ------------------------------------------- #

def _is_collection(attr: str, value) -> bool:
    if attr.startswith("_") or attr in compare_module._SKIP_ATTRS:
        return False
    if isinstance(value, (TableBody, list, tuple, np.ndarray)):
        return True
    # the cards after the modelled ones: a variable number of rows
    return isinstance(value, Cards) and attr == "extra"


def test_every_registered_class_declares_the_collections_it_holds() -> None:
    missing = []
    for cls, sample in _samples():
        if isinstance(sample, (RawBlockKeyword, EncryptedBlock, NodeKeyword,
                               _ElementKeyword, _ParameterBase)):
            continue                    # raw text, or compared as bulk columns
        declared = cls.compare_collections
        for attr, value in vars(sample).items():
            if _is_collection(attr, value) and attr not in declared:
                missing.append(f"{cls.__name__}.{attr}")
    assert missing == []


def test_every_declared_semantics_is_known() -> None:
    known = {"set", "ranges", "sequence", "position"}
    for cls, _ in _samples():
        for attr, mode in cls.compare_collections.items():
            assert mode in known or mode.startswith("keyed:"), (cls.__name__, attr, mode)


def test_segments_are_a_set_of_oriented_node_tuples() -> None:
    rows = ["         1         2         3         4\n",
            "         2         3         4         5\n",
            "         5         6         7         0       0.5\n"]
    head = "*SET_SEGMENT\n         5\n"
    old = head + "".join(rows)
    assert _diffs(old, head + "".join(reversed(rows)), **_EXACT).equal      # order is layout
    reversed_segment = head + rows[0] + "         4         3         2         1\n" + rows[2]
    report = _diffs(old, reversed_segment, **_EXACT)                        # orientation counts
    assert sorted(d.kind for d in report.differences) == ["added", "removed"]
    attribute = _diffs(old, old.replace("0.5", "0.6"), **_EXACT)
    assert [(d.kind, d.field) for d in attribute.differences] == [("changed", "a1")]
    assert attribute.differences[0].entity.startswith("*SET_SEGMENT 5 n1=5")


def test_the_nodes_of_a_final_geometry_are_rows_of_their_own() -> None:
    head = "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY\n         1         7\n"
    a = "     101             1.5             2.5             0.0\n"
    b = "     102             1.5             2.5             0.0\n"
    assert _diffs(head + a + b, head + b + a, **_EXACT).equal
    report = _diffs(head + a + b, head + b + a.replace("0.0", "0.1"), **_EXACT)
    assert [(d.kind, d.entity, d.field) for d in report.differences] == [
        ("changed", "*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY 1 nid=101", "z")]


def test_staged_construction_rows_and_foam_reference_nodes_are_keyed() -> None:
    head = "*DEFINE_STAGED_CONSTRUCTION_PART\n"
    staged = head + "        17         0         3\n        18         3         0\n"
    swapped = head + "        18         3         0\n        17         0         3\n"
    assert _diffs(staged, swapped, **_EXACT).equal
    report = _diffs(staged, swapped.replace("0         3\n", "0         4\n"), **_EXACT)
    assert [(d.entity, d.field) for d in report.differences] == [
        ("*DEFINE_STAGED_CONSTRUCTION_PART pid=17", "stgr")]
    foam = ("*INITIAL_FOAM_REFERENCE_GEOMETRY\n"
            "       1             1.0             0.0             0.0\n"
            "       2             1.0             0.0             0.0\n")
    reordered = ("*INITIAL_FOAM_REFERENCE_GEOMETRY\n"
                 "       2             1.0             0.0             0.0\n"
                 "       1             1.0             0.0             0.0\n")
    assert _diffs(foam, reordered, **_EXACT).equal
    moved = _diffs(foam, reordered.replace("1             1.0", "1             1.5"), **_EXACT)
    assert [(d.entity, d.field) for d in moved.differences] == [
        ("*INITIAL_FOAM_REFERENCE_GEOMETRY nid=1", "x")]


_CURVE = ("*DEFINE_CURVE\n{lcid:>10}\n"
          "                 0.0                 0.0\n"
          "                 1.0{y:>20}\n")


def _table(rows: list) -> str:
    """A ``*DEFINE_TABLE`` 100 whose ``(value, curve id, y)`` rows are given."""
    text = "*DEFINE_TABLE\n       100\n" + "".join(f"{v:>20}\n" for v, _, _ in rows)
    return text + "".join(_CURVE.format(lcid=i, y=y) for _, i, y in rows)


def test_table_rows_are_aligned_so_an_inserted_row_is_one_difference() -> None:
    old = _table([(1.0, 101, 1.0), (2.0, 102, 2.0)])
    assert _diffs(old, old, **_EXACT).equal
    changed = _diffs(old, _table([(1.0, 101, 1.0), (2.0, 102, 2.5)]), **_EXACT)
    assert [(d.kind, d.entity) for d in changed.differences] == [("changed", "*DEFINE_TABLE 100")]
    assert changed.differences[0].field.startswith("curves[1].")
    inserted = _diffs(old, _table([(0.5, 103, 0.5), (1.0, 101, 1.0), (2.0, 102, 2.0)]),
                      **_EXACT)
    assert sorted((d.kind, d.field.split("[")[0]) for d in inserted.differences) == [
        ("added", "curves"), ("added", "values")]


def test_a_value_id_table_and_history_lists_are_sequences() -> None:
    table = ("*DEFINE_TABLE_2D\n       100\n"
             "                 1.0                 101\n                 2.0                 102\n")
    inserted = table.replace("                 2.0", "                 1.5                 103\n"
                             "                 2.0")
    report = _diffs(table, inserted, **_EXACT)
    assert [d.kind for d in report.differences] == ["added"]
    history = "*DATABASE_HISTORY_NODE\n         1         2         3\n"
    report = _diffs(history, history.replace("         2", "         9         2"), **_EXACT)
    assert [(d.kind, d.new) for d in report.differences] == [("added", 9)]


def test_a_position_collection_is_compared_by_position() -> None:
    # section angles are one per integration point: the index is the meaning
    import copy

    deck = _deck("*SECTION_SHELL\n" + f"{12:>10}{2:>10}{1.0:>10}{5:>10}\n")
    section = next(k for k in deck.keywords if k.name == "*SECTION_SHELL")
    section.angles = [0.0, 30.0, 60.0]
    other = copy.deepcopy(deck)
    other.filter("*SECTION_SHELL")[0].angles = [0.0, 60.0]
    report = deck.compare(other, **_EXACT)
    assert [(d.kind, d.field) for d in report.differences] == [
        ("changed", "angles[1]"), ("changed", "angles[2]")]


# -- the include format ---------------------------------------------------------------- #

_STD = ("*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
        "*SECTION_SHELL\n" + f"{12:>10}{2:>10}{1.0:>10}{5:>10}\n"
        + "".join(f"{1.5:>10}" for _ in range(4)) + "\n")
_LONG = ("*MAT_ELASTIC{plus}\n" + f"{7:>20}{7.85e-9:>20}{210000.0:>20}{0.3:>20}\n"
         "*SECTION_SHELL{plus}\n" + f"{12:>20}{2:>20}{1.0:>20}{5:>20}\n"
         + "".join(f"{1.5:>20}" for _ in range(4)) + "\n")


def _read_with_include(tmp_path, name: str, master: str, include: str):
    (tmp_path / f"{name}_inc.k").write_text(include)
    path = tmp_path / f"{name}.k"
    path.write_text(master.format(inc=f"{name}_inc.k"))
    return DynaParser.read(str(path))


def test_keywords_read_from_an_include_in_the_long_format_compare_equal(tmp_path) -> None:
    plain_master = "*KEYWORD\n*INCLUDE\n{inc}\n*END\n"
    standard = _read_with_include(tmp_path, "std", plain_master,
                                  "*KEYWORD\n" + _STD + "*END\n")
    # a ``+`` after each keyword name
    suffixed = _read_with_include(tmp_path, "plus", plain_master,
                                  "*KEYWORD\n" + _LONG.format(plus=" +") + "*END\n")
    # ``*INCLUDE +``: the whole included file is long
    carried = _read_with_include(tmp_path, "carry", "*KEYWORD\n*INCLUDE +\n{inc}\n*END\n",
                                 "*KEYWORD\n" + _LONG.format(plus="") + "*END\n")
    # a master ``*KEYWORD LONG=Y``: its includes are long too
    master_long = _read_with_include(tmp_path, "mlong", "*KEYWORD LONG=Y\n*INCLUDE\n{inc}\n*END\n",
                                     "*KEYWORD\n" + _LONG.format(plus="") + "*END\n")
    for deck in (suffixed, carried, master_long):
        material = next(k for k in deck.keywords if k.name.startswith("*MAT_ELASTIC"))
        assert material.values["mid"] == 7 and material.values["e"] == 210000.0
        assert standard.compare(deck).equal
        assert deck.compare(standard).equal


def test_a_value_changed_in_a_long_format_include_is_detected(tmp_path) -> None:
    master = "*KEYWORD\n*INCLUDE\n{inc}\n*END\n"
    standard = _read_with_include(tmp_path, "std", master, "*KEYWORD\n" + _STD + "*END\n")
    long_text = _LONG.format(plus=" +")
    changed_mat = _read_with_include(
        tmp_path, "chg", master,
        "*KEYWORD\n" + long_text.replace(f"{210000.0:>20}", f"{200000.0:>20}") + "*END\n")
    report = standard.compare(changed_mat)
    assert [(d.entity, d.field) for d in report.differences] == [("*MAT_ELASTIC 7", "values.e")]
    changed_section = _read_with_include(
        tmp_path, "chgs", master,
        "*KEYWORD\n" + long_text.replace(f"{1.5:>20}", f"{1.6:>20}", 1) + "*END\n")
    assert standard.compare(changed_section).status == "different"
