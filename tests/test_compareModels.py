"""scripts/compareModels.py -- the CLI over Tools.ChangeCheck's report.

The value-level comparison lives in ``DynaParser.compare`` (``test_compare.py``)
and the report in ``Tools.change`` (``test_change.py``); this file pins what the
command line shows of them: a pure reformat is not a difference, elements of
different families sharing an id are not conflated, ``--only`` scopes, and a
difference is located by part, include file and ``file:line``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from HBMToolbox.DynaParser import Deck, EndMarker, KeywordMarker

# Load the script as a module (it lives in scripts/, not the package).
_spec = importlib.util.spec_from_file_location(
    "compareModels",
    Path(__file__).resolve().parent.parent / "scripts" / "compareModels.py",
)
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def _write(tmp_path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text)
    return str(path)


# A deck with a MAT (a real value), a shell 1 and a solid 1 (colliding id), a
# contact (an "other" keyword), and nodes.
_A = (
    "*KEYWORD\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*PART\nshell\n         3        12         7\n"
    "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n         1self\n"
    "         3                   3\n"
    "*NODE\n"
    + "".join(f"{i:8d}{float(i):16.6f}{0.0:16.6f}{0.0:16.6f}\n" for i in range(1, 9))
    + "*ELEMENT_SHELL\n       1       3       1       2       3       4\n"
    "*ELEMENT_SOLID\n       1       3       1       2       3       4"
        "       5       6       7       8\n"
    "*END\n"
)


def test_identical_models_are_equivalent(tmp_path, capsys) -> None:
    a = _write(tmp_path, "a.k", _A)
    assert cm.main([a, a]) == 0
    assert "equivalent" in capsys.readouterr().out


def test_a_pure_reformat_is_not_a_difference(tmp_path, capsys) -> None:
    # 210000.0 re-emitted as 2.10E+5 is the same value -> no material difference
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace("210000.0", " 2.10E+5"))
    assert cm.main([a, b, "--only", "materials"]) == 0
    out = capsys.readouterr().out
    assert "materials" not in out            # the category prints only when it differs
    assert "equivalent" in out


def test_colliding_element_ids_are_not_conflated(tmp_path, capsys) -> None:
    # drop the solid; the shared shell 1 must be untouched, only solid 1 removed
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace(
        "*ELEMENT_SOLID\n       1       3       1       2       3       4"
        "       5       6       7       8\n",
        ""))
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    assert "solid (1 -> 0): 1 removed" in out
    assert "removed: solid 1" in out
    assert "shell:" not in out               # the shell was not disturbed


def test_contact_field_changes_are_now_compared(tmp_path, capsys) -> None:
    # a *CONTACT field change -- invisible to the old category-only script
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace("         3                   3\n",
                                           "         3                   2\n"))
    assert cm.main([a, b, "-v"]) == 1
    out = capsys.readouterr().out
    assert "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID (1): 1 changed [surfatyp]" in out
    assert "surfatyp: 3 -> 2" in out            # the exact field, from -v


def test_only_scopes_the_keyword_tally_too(tmp_path, capsys) -> None:
    # B differs from A *only* by dropping the solid (a solids-category change).
    # --only materials must then report equivalent: the solid count change must not
    # leak in through the keyword tally.
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace(
        "*ELEMENT_SOLID\n       1       3       1       2       3       4"
        "       5       6       7       8\n",
        ""))
    assert cm.main([a, b, "--only", "materials"]) == 0
    out = capsys.readouterr().out
    assert "ELEMENT_SOLID" not in out         # the tally is scoped, no leak
    assert "equivalent" in out
    # ... but --only solids still sees it (both the bucket and its tally row)
    assert cm.main([a, b, "--only", "solids"]) == 1
    out = capsys.readouterr().out
    assert "*ELEMENT_SOLID       1 ->      0" in out and "solid 1" in out


def test_classification_maps_entities_to_kinds() -> None:
    from HBMToolbox.Tools._changedetail import entity_kind

    assert entity_kind("node 5") == "nodes"
    assert entity_kind("shell 12") == "shells"
    assert entity_kind("solid 12") == "solids"
    assert entity_kind("parameter fac") == "parameters"
    assert entity_kind("*MAT_ELASTIC 7") == "materials"
    assert entity_kind("*SECTION_SHELL 12") == "sections"
    assert entity_kind("*SET_NODE_LIST 5") == "sets"
    assert entity_kind("*DEFINE_CURVE 2") == "curves"
    assert entity_kind("*CONTACT_TIED 1") == "contacts"


# -- --only scopes ------------------------------------------------------------- #


def test_only_scopes_expand_to_their_kinds() -> None:
    from HBMToolbox.Tools._changedetail import ENTITY_KINDS

    def cats(group):
        return cm.parse_args(["a", "b", "--only", group]).scope

    assert cats("mesh") == ["nodes", "shells", "solids", "beams", "discretes", "masses"]
    assert cats("materials") == ["materials", "curves"]
    assert cats("parts") == ["parts", "materials", "sections", "hourglasses"]
    assert cats("contacts") == ["sets", "contacts"]
    assert cats("all") == list(ENTITY_KINDS)
    # a bare kind still works alongside the bundles
    assert cats("nodes") == ["nodes"]
    # unknown token is rejected
    import pytest
    with pytest.raises(SystemExit):
        cm.parse_args(["a", "b", "--only", "frobnik"])


def _grouped_deck(*, curve_y=100.0, sect_t=1.0, node2_x=1.0, set_member=2):
    """A deck touching every group: material + curve, part + section, mesh, set + contact."""
    d = Deck()
    d.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    mat = d.add_material_elastic(7)
    mat.ro, mat.e, mat.pr = 7.85e-9, 210000.0, 0.3
    d.add_define_curve(9).set_points([(0.0, 0.0), (1.0, curve_y)])
    d.add_shell_section(12).t1 = sect_t
    part = d.add_part(3, "shell")
    part.secid, part.mid = 12, 7
    d.add_set_node(5, node_ids=[1, set_member])
    d.add_nodes({1: [0.0, 0.0, 0.0], 2: [node2_x, 0.0, 0.0],
                 3: [1.0, 1.0, 0.0], 4: [0.0, 1.0, 0.0]})
    d.add_element_shell(1, 3, [1, 2, 3, 4])
    d.add(EndMarker.from_block("*END", "*END", []))
    return d


def _grouped_file(tmp_path, name, deck, *, contact_styp=2) -> str:
    # the contact (with a referenced node set 5) has no builder -- splice it in
    text = deck.write_string().replace(
        "*END",
        "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n         1self\n"
        f"         5                   {contact_styp}\n*END")
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def test_materials_group_includes_the_referred_curves(tmp_path, capsys) -> None:
    a = _grouped_file(tmp_path, "a.k", _grouped_deck(curve_y=100.0))
    b = _grouped_file(tmp_path, "b.k", _grouped_deck(curve_y=150.0))   # only the curve
    assert cm.main([a, b, "--only", "materials"]) == 1
    assert "*DEFINE_CURVE (1): 1 changed" in capsys.readouterr().out
    # the curve is not mesh, so --only mesh sees nothing
    assert cm.main([a, b, "--only", "mesh"]) == 0


def test_parts_group_covers_the_associated_cards(tmp_path, capsys) -> None:
    # only the section thickness changes; the *PART card itself is untouched
    a = _grouped_file(tmp_path, "a.k", _grouped_deck(sect_t=1.0))
    b = _grouped_file(tmp_path, "b.k", _grouped_deck(sect_t=1.5))
    assert cm.main([a, b, "--only", "parts"]) == 1
    out = capsys.readouterr().out
    assert "*SECTION_SHELL (1): 1 changed" in out and "*PART (" not in out   # the part card did not
    assert cm.main([a, b, "--only", "mesh"]) == 0


def test_contacts_group_covers_the_referred_sets(tmp_path, capsys) -> None:
    a = _grouped_file(tmp_path, "a.k", _grouped_deck(set_member=2))
    b = _grouped_file(tmp_path, "b.k", _grouped_deck(set_member=3))   # a set member
    assert cm.main([a, b, "--only", "contacts"]) == 1
    assert "*SET_NODE_LIST (1): 1 changed [ids x2]" in capsys.readouterr().out
    assert cm.main([a, b, "--only", "materials"]) == 0


_NODES_A = ("*KEYWORD\n*NODE\n"
            "       1             0.0             0.0             0.0\n"
            "       2             1.0             0.0             0.0\n"
            "       3             2.0             0.0             0.0\n*END\n")
_NODES_B = ("*KEYWORD\n*NODE\n"
            "       1             0.0             0.0             0.0\n"
            "       2             1.5             0.0             0.0\n"   # moved 0.5
            "       3             2.0             4.0             3.0\n*END\n")  # moved 5.0


def test_families_list_only_what_changed_with_their_size(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_B)
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    assert "node (3): 2 changed [x, y, z]; largest 3.y: 0 -> 4" in out
    assert "shell" not in out                      # nothing else changed


def test_moved_nodes_report_their_displacement(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_B)
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    # node 2 moved 0.5 in x; node 3 moved sqrt(4^2+3^2) = 5
    assert "displacement:" in out
    assert "max 5" in out and "min 0.5" in out


def test_changed_fields_are_tallied(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_B)
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    # node 2 moved in x only, node 3 in y and z only -- one entity each
    fields_line = next(ln for ln in out.splitlines() if ln.strip().startswith("node ("))
    assert "[x, y, z]" in fields_line
    assert "tc" not in fields_line and "rc" not in fields_line   # unchanged, not listed


def test_equivalent_decks_print_no_summary_table(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    assert cm.main([a, a]) == 0
    out = capsys.readouterr().out
    assert "no change" in out and "equivalent" in out


def test_marker_only_difference_is_not_a_difference(tmp_path, capsys):
    # The count tally must skip *KEYWORD/*END too, or a deck split across
    # includes trips the regression gate on file structure alone.
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_A.replace("*END\n", "*END\n*KEYWORD\n*END\n"))
    assert cm.main([a, b]) == 0
    out = capsys.readouterr().out
    assert "equivalent" in out
    assert "*END" not in out and "*KEYWORD" not in out
    # the header counts comparable keywords, so it does not contradict the verdict
    old_line = next(ln for ln in out.splitlines() if ln.startswith("OLD"))
    new_line = next(ln for ln in out.splitlines() if ln.startswith("NEW"))
    assert old_line.split("(")[1] == new_line.split("(")[1]


# -- locating a difference in the input files ---------------------------------- #

def test_a_moved_node_is_reported_with_its_part_and_source_lines(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace(
        "       3        3.000000", "       3        3.500000"))
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    # the element using the node names the part it belongs to
    assert "node 3  [part 3 shell]" in out
    assert "part 3 'shell': 1 node(s) moved, up to 0.5" in out
    # and each deck is quoted with the file, the line and the line itself
    assert "  detail:" in out
    old = next(ln for ln in out.splitlines() if ln.strip().startswith("old "))
    new = next(ln for ln in out.splitlines() if ln.strip().startswith("new "))
    assert "a.k:" in old and "3.000000" in old
    assert "b.k:" in new and "3.500000" in new
    # one file a side: the header names it, no file tally per family
    assert "files" not in out.split("difference(s)", 1)[1]


def test_a_changed_card_shows_the_differing_card_lines(tmp_path, capsys):
    # the changed value sits on the material card itself -- but the point is that
    # the card is rendered from the deck, so a field several lines below the id
    # would show up just the same
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace("210000.0", "220000.0"))
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    assert "*MAT_ELASTIC 7" in out
    assert "old  a.k:3" in out and "new  b.k:3" in out
    card_old = next(ln for ln in out.splitlines() if ln.strip().startswith("old |"))
    card_new = next(ln for ln in out.splitlines() if ln.strip().startswith("new |"))
    assert "210000" in card_old and "220000" in card_new


def test_a_removed_card_is_shown_whole_with_its_title(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _A)
    b = _write(tmp_path, "b.k", _A.replace("*PART\nshell\n         3        12         7\n", ""))
    assert cm.main([a, b, "--only", "parts"]) == 1
    out = capsys.readouterr().out
    assert "removed: *PART 3 (shell)" in out          # the id list carries the title
    assert "old  a.k:" in out                          # located in the old deck only
    assert "new " not in out
    assert "old | *PART" in out and "old | shell" in out


def test_detail_is_capped_and_ordered_by_how_far_a_node_moved(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_B)
    assert cm.main([a, b, "--detail", "1"]) == 1
    out = capsys.readouterr().out
    assert "detail (1 of 2):" in out
    # node 3 moved 5.0 and node 2 only 0.5, so node 3 is the one worth showing
    detail = out.split("detail (1 of 2):", 1)[1]
    assert "node 3" in detail and "node 2" not in detail


def test_detail_can_be_switched_off_and_located_lines_skipped(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_B)
    assert cm.main([a, b, "--detail", "0"]) == 1
    out = capsys.readouterr().out
    body = out.split("difference(s)", 1)[1]           # the tmp path may say "detail"
    assert "detail" not in body and "node (3): 2 changed" in body
    # --no-locate keeps the detail block but drops the file:line lookup
    assert cm.main([a, b, "--no-locate"]) == 1
    out = capsys.readouterr().out
    body = out.split("difference(s)", 1)[1]
    assert "detail" in body and "a.k:" not in body


def test_verbose_spells_out_every_entity(tmp_path, capsys):
    a = _write(tmp_path, "a.k", _NODES_A)
    b = _write(tmp_path, "b.k", _NODES_B)
    assert cm.main([a, b, "-v"]) == 1
    out = capsys.readouterr().out
    body = out.split("difference(s)", 1)[1]
    assert "detail:" in body and "(1 of" not in body
    detail = out.split("detail:", 1)[1]
    assert "node 2" in detail and "node 3" in detail
    assert "x: 1.0 -> 1.5" in detail                   # the field diffs, as before


def test_a_parameter_is_located_by_its_name(tmp_path, capsys):
    deck = ("*KEYWORD\n*PARAMETER\nRfac            1.0\n"
            "*NODE\n       1             0.0             0.0             0.0\n*END\n")
    a = _write(tmp_path, "a.k", deck)
    b = _write(tmp_path, "b.k", deck.replace("1.0", "2.0"))
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    assert "parameter fac" in out
    assert "old  a.k:3 | Rfac" in out and "new  b.k:3 | Rfac" in out


# -- order and block layout are file shape, not model content ------------------ #

def test_reordered_id_less_keywords_are_not_reported(tmp_path, capsys) -> None:
    spc_a = "*BOUNDARY_SPC_NODE\n         1         0         1         1         1\n"
    spc_b = "*BOUNDARY_SPC_NODE\n         2         0         0         1         0\n"
    term = "*CONTROL_TERMINATION\n       1.0\n"
    a = _write(tmp_path, "a.k", "*KEYWORD\n" + spc_a + term + spc_b + "*END\n")
    b = _write(tmp_path, "b.k", "*KEYWORD\n" + spc_b + spc_a + term + "*END\n")
    assert cm.main([a, b]) == 0
    out = capsys.readouterr().out
    assert "equivalent" in out and "Keyword blocks" not in out


def test_a_moved_and_edited_block_is_matched_with_its_counterpart(tmp_path, capsys):
    spc_a = "*BOUNDARY_SPC_NODE\n         1         0         1         1         1\n"
    spc_b = "*BOUNDARY_SPC_NODE\n         2         0         0         1         0\n"
    edited = spc_b.replace("         1         0\n", "         1         1\n")
    a = _write(tmp_path, "a.k", "*KEYWORD\n" + spc_a + spc_b + "*END\n")
    b = _write(tmp_path, "b.k", "*KEYWORD\n" + edited + spc_a + "*END\n")
    assert cm.main([a, b]) == 1
    out = capsys.readouterr().out
    # one row changed, matched with its own counterpart by node id (the table's
    # rows carry their id; where the block sits is layout)
    assert "*BOUNDARY_SPC_NODE (2): 1 changed [dofz]" in out and "nid=2" in out
    assert "nid=1" not in out


def test_definitions_grouped_under_one_keyword_compare_equal(tmp_path, capsys) -> None:
    # two sections in one *SECTION_SHELL block vs one block each: the reader gives
    # a keyword per definition either way, so neither the tally nor the comparison
    # may see a difference
    one = ("*KEYWORD\n*SECTION_SHELL\n         1         2\n       1.5\n"
           "         2         2\n       2.5\n*END\n")
    split = ("*KEYWORD\n*SECTION_SHELL\n         1         2\n       1.5\n"
             "*SECTION_SHELL\n         2         2\n       2.5\n*END\n")
    a = _write(tmp_path, "a.k", one)
    b = _write(tmp_path, "b.k", split)
    assert cm.main([a, b]) == 0
    out = capsys.readouterr().out
    assert "Keyword blocks" not in out and "equivalent" in out
    # a real change inside one definition is still reported, whatever the layout
    thicker = _write(tmp_path, "c.k", split.replace("       2.5", "       2.8"))
    assert cm.main([a, thicker]) == 1
    assert "*SECTION_SHELL 2" in capsys.readouterr().out
