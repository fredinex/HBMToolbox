"""Value-level deck comparison (DynaParser.compare / deck.compare)."""

from __future__ import annotations

from HBMToolbox import DynaParser

_MODEL = (
    "*KEYWORD\n"
    "*PARAMETER\n"
    "Remod     210000.0\n"
    "*SECTION_SHELL\n        12         2       1.0\n"
    "*MAT_ELASTIC\n         7   7.85e-9  210000.0       0.3\n"
    "*PART\nshell\n         3        12         7\n"
    "*NODE\n"
    "       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n"
    "*ELEMENT_SHELL\n      10       3       1       2       3       1\n"
    "*END\n"
)


def test_identical_decks_compare_equal() -> None:
    a, b = DynaParser.read_string(_MODEL), DynaParser.read_string(_MODEL)
    report = a.compare(b)
    assert report.equal
    assert report                   # truthy when equal
    assert "equal" in str(report)


def test_roundtrip_is_value_equal() -> None:
    # Read -> write -> read must be value-equal even though floats reformat.
    a = DynaParser.read_string(_MODEL)
    b = DynaParser.read_string(a.write_string())
    assert a.compare(b).equal


def test_float_within_eps_is_equal_beyond_is_changed() -> None:
    a = DynaParser.read_string(_MODEL)
    b = DynaParser.read_string(_MODEL)
    b.materials[0].values["pr"] = 0.3 + 5e-7      # tweak Poisson ratio slightly
    assert a.compare(b, rtol=1e-5).equal          # within tolerance
    assert a.compare(b, rtol=0.0, atol=1e-6).equal
    report = a.compare(b, rtol=1e-9)              # tighter tolerance -> a change
    assert not report.equal
    assert any(d.field and d.field.endswith("pr") for d in report.differences)


def test_node_coordinate_tolerance() -> None:
    a = DynaParser.read_string(_MODEL)
    b = DynaParser.read_string(_MODEL)
    nodes = b.filter("*NODE")[0]
    xyz = nodes.coordinates
    xyz[0, 0] += 1e-8                             # nudge node 1's x
    nodes.set_coordinates(xyz)
    assert a.compare(b, eps=1e-6).equal
    assert not a.compare(b, eps=1e-12).equal


def test_changed_field_reported() -> None:
    a = DynaParser.read_string(_MODEL)
    b = DynaParser.read_string(_MODEL)
    b.part(3).values["secid"] = 99
    report = a.compare(b)
    assert not report.equal
    changed = [d for d in report.differences if d.entity == "*PART 3"]
    assert changed and changed[0].old == 12 and changed[0].new == 99


def test_added_and_removed_keywords() -> None:
    a = DynaParser.read_string(_MODEL)
    b = DynaParser.read_string(_MODEL)
    b.add_part(id=8, title="extra").secid = 12     # add a part to b
    report = a.compare(b)
    kinds = {(d.kind, d.entity) for d in report.differences}
    assert ("added", "*PART 8") in kinds

    report2 = b.compare(a)                        # symmetric: now removed
    assert ("removed", "*PART 8") in {(d.kind, d.entity) for d in report2.differences}


def test_added_node_detected() -> None:
    a = DynaParser.read_string(_MODEL)
    b = DynaParser.read_string(_MODEL)
    b.add_node(99, [5.0, 5.0, 5.0])
    report = a.compare(b)
    assert ("added", "node 99") in {(d.kind, d.entity) for d in report.differences}


def test_module_level_compare_matches_method() -> None:
    a, b = DynaParser.read_string(_MODEL), DynaParser.read_string(_MODEL)
    assert DynaParser.compare(a, b).equal


def _collision_deck(*, with_solid: bool):
    """A deck where shell 1 and (optionally) solid 1 share the element id 1."""
    deck = DynaParser.Deck()
    deck.add(DynaParser.KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    deck.add_nodes({i: [float(i), 0.0, 0.0] for i in range(1, 9)})
    deck.add_element_shell(1, 10, [1, 2, 3, 4])
    if with_solid:
        deck.add_element_solid(1, 20, [1, 2, 3, 4, 5, 6, 7, 8])
    deck.add(DynaParser.EndMarker.from_block("*END", "*END", []))
    return deck


def test_elements_are_keyed_by_family_not_id() -> None:
    # A shell and a solid may share an element id. Keying the comparison by id alone
    # collided them -- one silently overwriting the other -- so a real difference was
    # both missed and mangled. Keyed by (family, id), the diff is exact.
    report = DynaParser.compare(_collision_deck(with_solid=True),
                                _collision_deck(with_solid=False))
    assert not report.equal
    assert {d.entity for d in report.differences} == {"solid 1"}
    assert {d.kind for d in report.differences} == {"removed"}   # not "changed"


def test_colliding_ids_compare_equal_when_unchanged() -> None:
    assert DynaParser.compare(_collision_deck(with_solid=True),
                              _collision_deck(with_solid=True)).equal


def test_duplicate_node_id_keeps_the_last_definition() -> None:
    # Two *NODE rows with the same id: the later one wins, as the record map did.
    a = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       1             9.0             0.0             0.0\n*END\n")
    b = DynaParser.read_string(
        "*KEYWORD\n*NODE\n"
        "       1             9.0             0.0             0.0\n*END\n")
    assert DynaParser.compare(a, b).equal          # the 0.0 row is shadowed


def test_thickness_and_plain_shells_do_not_leak_fields() -> None:
    # A plain shell must not gain the thic.* fields of a *_THICKNESS block that
    # happens to sit in the same deck, and a beam must not gain a shell's n4..n8.
    src = ("*KEYWORD\n*ELEMENT_SHELL\n"
           "       1       1       1       2       3       4\n"
           "*ELEMENT_SHELL_THICKNESS\n"
           "       2       1       1       2       3       4\n"
           "             1.0             1.0             1.0             1.0\n"
           "*ELEMENT_BEAM\n"
           "       3       1       1       2       0\n*END\n")
    a, b = DynaParser.read_string(src), DynaParser.read_string(src)
    assert DynaParser.compare(a, b).equal
    # the plain shell's payload carries no thickness keys
    only_plain = DynaParser.read_string("*KEYWORD\n*ELEMENT_SHELL\n"
                                        "       9       1       1       2       3       4\n*END\n")
    removed = [d for d in DynaParser.compare(only_plain, a).differences
               if d.kind == "removed" and d.entity == "shell 9"]
    assert removed and not [k for k in removed[0].old if k.startswith("thic.")]
    assert "n5" not in removed[0].old or removed[0].old.get("n5") is not None


def test_elements_of_different_families_keep_their_own_fields() -> None:
    a = DynaParser.read_string("*KEYWORD\n*ELEMENT_BEAM\n"
                               "       7       1       1       2       0\n*END\n")
    b = DynaParser.read_string("*KEYWORD\n*END\n")
    removed = [d for d in DynaParser.compare(a, b).differences if d.kind == "removed"]
    assert len(removed) == 1 and removed[0].entity == "beam 7"
    # a beam's record has no shell columns
    assert set(removed[0].old) >= {"*type", "eid", "pid", "n1", "n2", "n3"}
    assert not [k for k in removed[0].old if k in ("n5", "n6", "n7", "n8")]


def test_structural_markers_are_not_compared() -> None:
    # An included deck carries a *KEYWORD/*END pair per file, so their number
    # follows how the model is split across files, not its content. They have no
    # id either, so they would be matched by order of appearance and the surplus
    # ones would surface as added/removed entities.
    one_file = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n")
    split = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n"
        "*END\n*KEYWORD\n*END\n")
    report = DynaParser.compare(one_file, split)
    assert report.equal, [str(d) for d in report.differences]
    # a real difference alongside the extra markers is still reported
    moved = DynaParser.read_string(
        "*KEYWORD\n*NODE\n       1             9.0             0.0             0.0\n"
        "*END\n*KEYWORD\n*END\n")
    diffs = DynaParser.compare(one_file, moved).differences
    assert [d.entity for d in diffs] == ["node 1"]


# -- keywords with no id: matched by content, not by position ------------------ #

# a keyword that declares no identity (PID names the rigid body, shared by many)
_SPC_A = "*CONSTRAINED_EXTRA_NODES_NODE\n         1       101         0\n"
_SPC_B = "*CONSTRAINED_EXTRA_NODES_NODE\n         1       102         0\n"


def test_reordering_id_less_keywords_is_not_a_difference() -> None:
    # *CONSTRAINED_EXTRA_NODES_NODE has no id to be matched by, so the two blocks used to be
    # paired by position -- and swapping them reported both as changed, although
    # the order of two independent blocks is not part of the model.
    a = DynaParser.read_string("*KEYWORD\n" + _SPC_A + _SPC_B + "*END\n")
    b = DynaParser.read_string("*KEYWORD\n" + _SPC_B + _SPC_A + "*END\n")
    report = DynaParser.compare(a, b)
    assert report.equal, [str(d) for d in report.differences]


def test_an_id_less_keyword_that_moved_and_changed_reports_only_its_change() -> None:
    # the edited block is no longer identical to any of the other side's, so it is
    # paired by similarity -- with its own counterpart, not with the block that
    # happens to sit in its old position
    edited = _SPC_B.replace("       102", "       103")
    a = DynaParser.read_string("*KEYWORD\n" + _SPC_A + _SPC_B + "*END\n")
    b = DynaParser.read_string("*KEYWORD\n" + edited + _SPC_A + "*END\n")
    diffs = DynaParser.compare(a, b).differences
    assert [(d.kind, d.field, d.old, d.new) for d in diffs] == \
        [("changed", "values.nid", 102, 103)]


def test_an_added_or_removed_id_less_keyword_is_still_reported_once() -> None:
    extra = "*CONSTRAINED_EXTRA_NODES_NODE\n         1       103         0\n"
    a = DynaParser.read_string("*KEYWORD\n" + _SPC_A + _SPC_B + "*END\n")
    b = DynaParser.read_string("*KEYWORD\n" + extra + _SPC_A + _SPC_B + "*END\n")
    # the two shared blocks pair up by content wherever they sit, leaving the
    # surplus one -- numbered after the old deck's blocks when only the new deck
    # has it, and by its own position when it is the old deck that has it
    added = DynaParser.compare(a, b).differences
    assert [(d.kind, d.entity) for d in added] == [("added", "*CONSTRAINED_EXTRA_NODES_NODE #2")]
    removed = DynaParser.compare(b, a).differences
    assert [(d.kind, d.entity) for d in removed] == \
        [("removed", "*CONSTRAINED_EXTRA_NODES_NODE #0")]


def test_a_changed_id_less_keyword_still_reports_its_field() -> None:
    # the everyday case -- one block of that name per deck, its value edited
    a = DynaParser.read_string("*KEYWORD\n*CONTROL_TERMINATION\n       1.0\n*END\n")
    b = DynaParser.read_string("*KEYWORD\n*CONTROL_TERMINATION\n       2.5\n*END\n")
    diffs = DynaParser.compare(a, b).differences
    assert len(diffs) == 1
    assert diffs[0].kind == "changed" and diffs[0].entity == "*CONTROL_TERMINATION #0"
    assert (diffs[0].old, diffs[0].new) == (1.0, 2.5)


def test_definitions_in_one_block_equal_a_block_per_definition() -> None:
    # A card keyword may hold any number of definitions; the reader splits a block
    # into one keyword per definition, so how they are grouped under *SECTION_SHELL
    # is file layout, not content -- only the definitions themselves compare.
    one = DynaParser.read_string("*KEYWORD\n*SECTION_SHELL\n         1         2\n"
                                 "       1.5\n         2         2\n       2.5\n*END\n")
    split = DynaParser.read_string("*KEYWORD\n*SECTION_SHELL\n         1         2\n"
                                   "       1.5\n*SECTION_SHELL\n         2         2\n"
                                   "       2.5\n*END\n")
    report = DynaParser.compare(one, split)
    assert report.equal, [str(d) for d in report.differences]
    # and a real change inside one of the definitions is still found
    thicker = DynaParser.read_string("*KEYWORD\n*SECTION_SHELL\n         1         2\n"
                                     "       1.5\n*SECTION_SHELL\n         2         2\n"
                                     "       2.8\n*END\n")
    diffs = DynaParser.compare(one, thicker).differences
    assert [d.entity for d in diffs] == ["*SECTION_SHELL 2"]


def test_the_report_orders_ids_by_their_text_as_it_always_has() -> None:
    """Nodes first, then elements; for each, removed, then added, then changed;
    within each, ids by their *string* form (``10`` before ``100`` before
    ``9``). The matching behind it is numpy's now, over id arrays -- the order
    is the report's contract and must not move with it."""
    def deck(node_ids, moved=(), beams=()):
        lines = ["*KEYWORD", "*NODE"]
        for nid in node_ids:
            x = 1.0 if nid in moved else 0.0
            lines.append(f"{nid:>8d}{x:>16.1f}{0.0:>16.1f}{0.0:>16.1f}")
        lines.append("*ELEMENT_BEAM")
        lines += [f"{eid:>8d}{1:>8d}{9:>8d}{10:>8d}" for eid in beams]
        lines.append("*END")
        return DynaParser.read_string("\n".join(lines) + "\n")

    old = deck([9, 10, 100, 1000, 2, 20], beams=[9, 10])
    new = deck([9, 10, 100, 3, 30], moved=(9, 100, 10), beams=[10, 100])
    report = old.compare(new)
    got = [(d.kind, d.entity) for d in report.differences if d.field in (None, "x")]
    assert got == [
        ("removed", "node 1000"), ("removed", "node 2"), ("removed", "node 20"),
        ("added", "node 3"), ("added", "node 30"),
        ("changed", "node 10"), ("changed", "node 100"), ("changed", "node 9"),
        ("removed", "beam 9"),
        ("added", "beam 100"),
    ]


# -- what a deck's own output must compare equal to ------------------------------------
def _deck(body: str):
    return DynaParser.read_string("*KEYWORD\n" + body + "*END\n")


def test_a_reserved_column_is_not_compared() -> None:
    # *MAT_FABRIC's unused columns hold 0.0 in THUMS and come back blank; a
    # column that means something still does.
    fabric = ("*MAT_FABRIC\n{}\n       0.0                           1.0       0.0"
              "       0.0       0.0       0.5\n"
              "       0.0       0.0       0.0       0.0       0.0       1.0       0.0         0\n"
              "                                    0.0       0.0       0.0       0.0       0.0\n"
              "       0.0       0.0       0.0{}       0.0       0.0\n")
    card1 = "   7547090    1.0E-9    1100.0       0.0                 0.2"
    a = _deck(fabric.format(card1, "       0.0       0.0       0.0"))
    b = _deck(fabric.format(card1, "                              "))
    assert a.compare(b).equal
    c = _deck(fabric.format(card1.replace("1100.0", "1200.0"),
                            "                              "))
    assert [d.field for d in a.compare(c).differences] == ["values.ea"]


def test_an_optional_card_of_zeros_is_the_card_left_out() -> None:
    full = ("*CONTROL_SHELL\n      60.0         1        -1         1\n"
            "       0.0         0         0         0         0\n")
    short = "*CONTROL_SHELL\n      60.0         1        -1         1\n"
    # the card is left out: what a blank stands for is not known, so it is not
    # proven equal -- but nothing is known to differ
    report = _deck(full).compare(_deck(short))
    assert report.status == "indeterminate" and not report.differences
    changed = full.replace("       0.0         0         0         0         0",
                           "       0.0         1         0         0         0")
    assert not _deck(changed).compare(_deck(short)).equal


def test_blank_and_zero_stay_different_where_both_sides_have_the_field() -> None:
    # LTIME's default is 1e20: a blank there is not a 0.0.
    ring = "*ELEMENT_SEATBELT_SLIPRING\n         1       100       101       0.3       500{}\n"
    assert not _deck(ring.format("")).compare(_deck(ring.format("       0.0"))).equal


def test_a_contact_is_the_same_whichever_place_its_id_option_has() -> None:
    body = ("         5\n         1         2         0         0\n"
            "       0.1\n\n")
    a = _deck("*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID_BEAM_OFFSET\n" + body)
    b = _deck("*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_BEAM_OFFSET_ID\n" + body)
    assert a.compare(b).equal


# -- changed_files: which files, which kinds ------------------------------------ #

def _copy(deck):
    import copy

    return copy.deepcopy(deck)


def test_changed_files_of_a_copy_is_nothing() -> None:
    deck = DynaParser.read_string(_MODEL)
    assert DynaParser.changed_files(deck, _copy(deck)).equal


def test_changed_files_is_exact_and_names_the_kind() -> None:
    deck = DynaParser.read_string(_MODEL)
    moved = _copy(deck)
    node = next(k for k in moved.keywords if k.name == "*NODE")
    node.table.columns["x"][1] += 1e-12                   # below compare's eps
    changes = DynaParser.changed_files(deck, moved)
    assert len(changes.files) == 1 and changes.kinds == {"node"}
    assert changes.nodes and not changes.geometry

    titled = _copy(deck)
    titled.part(3).title = "renamed"
    assert DynaParser.changed_files(deck, titled).kinds == {"*PART"}

    stiffer = _copy(deck)
    next(k for k in stiffer.keywords if k.name == "*MAT_ELASTIC").values["e"] = 1.0
    assert DynaParser.changed_files(deck, stiffer).kinds == {"*MAT_ELASTIC"}

    fewer = _copy(deck)
    fewer.remove(next(k for k in fewer.keywords if k.name == "*ELEMENT_SHELL"))
    assert DynaParser.changed_files(deck, fewer).geometry


def test_changed_files_names_the_include_files(tmp_path) -> None:
    (tmp_path / "mesh.k").write_text(_MODEL.replace("*PARAMETER\nRemod     210000.0\n", ""))
    (tmp_path / "main.k").write_text("*KEYWORD\n*PARAMETER\nRemod     210000.0\n"
                                     "*INCLUDE\nmesh.k\n*END\n")
    deck = DynaParser.read(str(tmp_path / "main.k"))
    titled = _copy(deck)
    titled.part(3).title = "renamed"
    assert DynaParser.changed_files(deck, titled).files == {"mesh.k"}
    # read back from what was written: the same files, nothing changed
    deck.write_structured(tmp_path / "out")
    assert DynaParser.changed_files(deck, DynaParser.read(str(tmp_path / "out" / "main.k"))).equal


# -- share_unchanged: versions side by side cost what changed ---------------------- #

def test_equal_columns_become_one_read_only_array() -> None:
    import copy

    old = DynaParser.read_string(_MODEL)
    new = copy.deepcopy(old)
    node_new = next(k for k in new.keywords if k.name == "*NODE")
    node_new.table.columns["x"] = node_new.table.columns["x"] + 1.0     # x changed
    saved = DynaParser.share_unchanged(old, new)
    node_old = next(k for k in old.keywords if k.name == "*NODE")
    assert saved > 0
    assert node_new.table.columns["y"] is node_old.table.columns["y"]
    assert node_new.table.columns["x"] is not node_old.table.columns["x"]
    assert not node_old.table.columns["y"].flags.writeable
    import pytest

    with pytest.raises(ValueError):                    # neither may change it in place
        node_new.table.columns["y"][0] = 5.0
    again = copy.deepcopy(new)                         # ... a copy may
    next(k for k in again.keywords if k.name == "*NODE").table.columns["y"][0] = 5.0
    assert node_old.table.columns["y"][0] == 0.0


# -- complex keywords: raw text, sets, keyed rows, sequences, formal ------------- #

def _diffs(a: str, b: str, **kw):
    return DynaParser.compare(_deck(a), _deck(b), **kw)


def test_an_unsupported_keyword_is_compared_by_its_tokens() -> None:
    # it lives in deck.unsupported, which the comparison used to skip: any change
    # to it was "equal"
    changed = _diffs("*FOO_BAR\n         1       2.0\n", "*FOO_BAR\n1,3.\n")
    assert not changed.equal
    assert [(d.kind, d.entity, d.old, d.new) for d in changed.differences] == \
        [("changed", "*FOO_BAR #0", 2.0, 3.0)]
    # the same card in another layout is the same
    assert _diffs("*FOO_BAR\n         1       2.0\n", "*FOO_BAR\n1,2.\n").equal
    # a comment and a trailing blank line are layout
    assert _diffs("*FOO_BAR\n         1       2.0\n",
                  "*FOO_BAR\n$ note\n         1       2.0\n\n").equal


def test_an_unsupported_keyword_added_or_removed_is_reported() -> None:
    report = _diffs("*FOO_BAR\n1,2.\n", "*FOO_BAR\n1,2.\n*FOO_BAZ\n5\n")
    assert [(d.kind, d.entity) for d in report.differences] == [("added", "*FOO_BAZ #0")]


def test_a_verbatim_contact_is_compared_by_its_tokens() -> None:
    a = _deck("*CONTACT_INTERIOR\n         7\n")
    b = _deck("*CONTACT_INTERIOR\n         8\n")
    assert not DynaParser.compare(a, b).equal
    assert DynaParser.compare(a, _deck("*CONTACT_INTERIOR\n7\n")).equal


def test_encrypted_blocks_are_compared_as_text() -> None:
    block = "-----BEGIN PGP MESSAGE-----\n{}\n-----END PGP MESSAGE-----\n"
    assert _diffs(block.format("hQEMA1"), block.format("hQEMA1")).equal
    assert not _diffs(block.format("hQEMA1"), block.format("hQEMA2")).equal


def test_a_set_is_unordered() -> None:
    a = "*SET_NODE_LIST\n         1\n         1         2         3\n"
    b = "*SET_NODE_LIST\n         1\n         3         2         1\n"
    assert _diffs(a, b).equal
    # a repeated id means nothing either
    repeated = "*SET_NODE_LIST\n         1\n         1         2         3         3\n"
    assert _diffs(a, repeated).equal


def test_an_inserted_set_member_is_one_difference() -> None:
    a = "*SET_NODE_LIST\n         1\n         1         2         3         4\n"
    b = "*SET_NODE_LIST\n         1\n         1         9         2         3         4\n"
    diffs = _diffs(a, b).differences
    assert [(d.kind, d.entity, d.field, d.old, d.new) for d in diffs] == \
        [("added", "*SET_NODE_LIST 1", "ids", None, [9])]
    assert "+ *SET_NODE_LIST 1.ids: [9]" in str(_diffs(a, b))
    gone = _diffs(b, a).differences
    assert [(d.kind, d.field, d.old) for d in gone] == [("removed", "ids", [9])]


def test_a_long_id_list_is_counted_in_the_report_text() -> None:
    ids = "\n".join(f"{i:10d}" for i in range(1, 41))
    text = str(_diffs("*SET_NODE_LIST\n         1\n", f"*SET_NODE_LIST\n         1\n{ids}\n"))
    assert "(40 in all)" in text


def test_generated_ranges_compare_as_the_ids_they_cover() -> None:
    a = "*SET_NODE_GENERATE\n         1\n         1        10\n"
    b = "*SET_NODE_GENERATE\n         1\n         6        10         1         5\n"
    assert _diffs(a, b).equal
    diffs = _diffs(a, "*SET_NODE_GENERATE\n         1\n         1        12\n").differences
    # the ids only one side covers, as ranges
    assert [(d.kind, d.field, d.old, d.new) for d in diffs] == \
        [("added", "ranges", None, [(11, 12)])]
    diffs = _diffs(a, "*SET_NODE_GENERATE\n         1\n         1         4         6        12\n"
                   ).differences
    assert [(d.kind, d.old, d.new) for d in diffs] == \
        [("removed", [(5, 5)], None), ("added", None, [(11, 12)])]


def test_a_listed_and_a_generated_set_compare_by_their_members() -> None:
    listed = "*SET_NODE_LIST\n         1\n         1         2         3         7\n"
    generated = "*SET_NODE_LIST_GENERATE\n         1\n         1         3         7         7\n"
    report = _diffs(listed, generated)
    assert report.equal
    assert [(d.field, d.old, d.new) for d in report.formal] == \
        [("keyword", "*SET_NODE_LIST", "*SET_NODE_LIST_GENERATE")]
    other = "*SET_NODE_LIST_GENERATE\n         1\n         1         5\n"
    assert [(d.kind, d.field, d.old, d.new) for d in _diffs(listed, other).differences] == [
        ("removed", "ranges", [(7, 7)], None), ("added", "ranges", None, [(4, 5)])]


def test_collect_blocks_of_one_set_are_one_set() -> None:
    split = ("*SET_NODE_LIST_COLLECT\n         1\n         1         2\n"
             "*SET_NODE_LIST_COLLECT\n         1\n         3\n")
    assert _diffs(split, "*SET_NODE_LIST\n         1\n         1         2         3\n").equal
    other = ("*SET_NODE_LIST_COLLECT\n         1\n         1\n"
             "*SET_NODE_LIST_COLLECT\n         1\n         3         2\n")
    report = _diffs(split, other)
    assert report.equal and not report.diagnostics
    more = _diffs(split, "*SET_NODE_LIST\n         1\n         1         2         3         4\n")
    assert [(d.kind, d.new) for d in more.differences] == [("added", [4])]


def test_history_blocks_are_one_list() -> None:
    one = "*DATABASE_HISTORY_NODE\n         1         2         3\n"
    split = "*DATABASE_HISTORY_NODE\n         1         2\n*DATABASE_HISTORY_NODE\n         3\n"
    assert _diffs(one, split).equal
    # the order is the output's: still counted
    swapped = "*DATABASE_HISTORY_NODE\n         3\n*DATABASE_HISTORY_NODE\n         1         2\n"
    assert not _diffs(one, swapped).equal


def test_general_set_entries_are_a_sequence() -> None:
    a = "*SET_PART_GENERAL\n         1\nPART               3         5\nDSET               2\n"
    b = "*SET_PART_GENERAL\n         1\nDSET               2\nPART               3         5\n"
    assert not _diffs(a, b).equal             # PART then DSET is not DSET then PART
    assert _diffs(a, a).equal


_SPC = ("*BOUNDARY_SPC_NODE\n1,0,1,1,1\n2,0,1,0,0\n")


def test_keyed_rows_reordered_or_split_over_blocks_are_equal() -> None:
    reordered = "*BOUNDARY_SPC_NODE\n2,0,1,0,0\n1,0,1,1,1\n"
    split = "*BOUNDARY_SPC_NODE\n1,0,1,1,1\n*BOUNDARY_SPC_NODE\n2,0,1,0,0\n"
    assert _diffs(_SPC, reordered).equal
    assert _diffs(_SPC, split).equal


def test_a_changed_keyed_row_is_labelled_by_its_key() -> None:
    changed = "*BOUNDARY_SPC_NODE\n1,0,1,1,1\n2,0,1,1,0\n"
    diffs = _diffs(_SPC, changed).differences
    assert [(d.kind, d.entity, d.field, d.old, d.new) for d in diffs] == \
        [("changed", "*BOUNDARY_SPC_NODE nid=2", "dofy", 0, 1)]


def test_keyed_rows_added_and_removed_are_entities() -> None:
    more = _SPC + "3,0,1,1,1\n"
    diffs = _diffs(_SPC, more).differences
    assert [(d.kind, d.entity) for d in diffs] == [("added", "*BOUNDARY_SPC_NODE nid=3")]
    assert [(d.kind, d.entity) for d in _diffs(more, _SPC).differences] == \
        [("removed", "*BOUNDARY_SPC_NODE nid=3")]


def test_a_repeated_key_keeps_both_rows() -> None:
    twice = "*BOUNDARY_SPC_NODE\n1,0,1,1,1\n1,0,0,0,1\n"
    assert _diffs(twice, twice).equal
    other = "*BOUNDARY_SPC_NODE\n1,0,1,1,1\n1,0,0,1,1\n"
    diffs = _diffs(twice, other).differences
    # the rows of a repeated key are paired in the order of their content
    assert [(d.entity, d.field) for d in diffs] == [("*BOUNDARY_SPC_NODE nid=1", "dofy")]


def test_the_rows_of_a_repeated_key_may_be_written_in_any_order() -> None:
    assert _diffs("*BOUNDARY_SPC_NODE\n1,0,1,0,0\n1,0,0,1,0\n",
                  "*BOUNDARY_SPC_NODE\n1,0,0,1,0\n1,0,1,0,0\n").equal


def test_composite_keyed_rows_pair_by_node_and_direction() -> None:
    a = "*LOAD_NODE_POINT\n5,1,9,1.0\n5,2,9,1.0\n"
    assert _diffs(a, "*LOAD_NODE_POINT\n5,2,9,1.0\n5,1,9,1.0\n").equal
    diffs = _diffs(a, "*LOAD_NODE_POINT\n5,2,9,2.0\n5,1,9,1.0\n").differences
    assert [(d.entity, d.field) for d in diffs] == [("*LOAD_NODE_POINT nid=5,dof=2", "sf")]


def test_a_million_keyed_rows_take_the_column_path() -> None:
    import numpy as np
    from HBMToolbox.DynaParser.keywords.initial import InitialVelocityNodeKeyword

    n = 200_000
    deck = DynaParser.Deck()
    kw = InitialVelocityNodeKeyword.from_block("*INITIAL_VELOCITY_NODE",
                                               "*INITIAL_VELOCITY_NODE", [])
    kw.rows = kw.rows.appended({"nid": np.arange(1, n + 1), "vx": np.ones(n)})
    deck.add(kw)
    import copy
    other = copy.deepcopy(deck)
    assert DynaParser.compare(deck, other).equal
    other.keywords[0].rows.columns["vx"][7] = 2.0
    diffs = DynaParser.compare(deck, other).differences
    assert [(d.entity, d.field) for d in diffs] == [("*INITIAL_VELOCITY_NODE nid=8", "vx")]


_CURVE = "*DEFINE_CURVE\n         5\n0,0\n1,1\n2,2\n"


def test_an_inserted_curve_point_is_one_difference() -> None:
    inserted = "*DEFINE_CURVE\n         5\n0,0\n0.5,0.5\n1,1\n2,2\n"
    diffs = _diffs(_CURVE, inserted).differences
    assert [(d.kind, d.entity, d.field, d.new) for d in diffs] == \
        [("added", "*DEFINE_CURVE 5", "points[1]", {"a": 0.5, "o": 0.5})]
    removed = _diffs(inserted, _CURVE).differences
    assert [(d.kind, d.field) for d in removed] == [("removed", "points[1]")]


def test_a_changed_curve_ordinate_stays_a_field_change() -> None:
    changed = "*DEFINE_CURVE\n         5\n0,0\n1,1\n2,3\n"
    diffs = _diffs(_CURVE, changed).differences
    assert [(d.kind, d.field, d.old, d.new) for d in diffs] == \
        [("changed", "points.o[2]", 2.0, 3.0)]
    assert _diffs(_CURVE, "*DEFINE_CURVE\n         5\n0,0\n1,1\n2,2.0000000001\n").equal


def test_a_long_curve_is_compared_by_position() -> None:
    from HBMToolbox.DynaParser.compare import _SEQUENCE_LIMIT

    n = _SEQUENCE_LIMIT + 10
    body = "\n".join(f"{i},{i}" for i in range(n))
    a = "*DEFINE_CURVE\n         5\n" + body + "\n"
    b = "*DEFINE_CURVE\n         5\n" + body.replace("7,7", "7,8", 1) + "\n"
    diffs = _diffs(a, b).differences
    assert [(d.kind, d.field) for d in diffs] == [("changed", "points.o[7]")]


def test_function_text_is_a_sequence_of_lines() -> None:
    fn = "*DEFINE_CURVE_FUNCTION\n         5\n{}\n"
    a = fn.format("f(a)=a*2\ng(b)=b")
    assert _diffs(a, a).equal
    diffs = _diffs(a, fn.format("f(a)=a*2\nh(c)=c\ng(b)=b")).differences
    assert [(d.kind, d.field) for d in diffs] == [("added", "function_lines[1]")]


def test_curves_nested_in_a_table_still_compare_by_position() -> None:
    # a nested keyword is flattened whole -- its collections are not dropped
    table = "*DEFINE_TABLE\n         9\n       0.0\n*DEFINE_CURVE\n         1\n0,0\n1,{}\n"
    assert not _diffs(table.format(1), table.format(2)).equal


_CONTACT = "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n1,0,2,2\n0,0\n1,1\n"


def test_an_all_zero_optional_card_is_no_difference() -> None:
    zero_card = "0,0,0,0,0,0,0,0\n"
    # Optional card A is documented field by field: SOFT and LCIDAB default to 0
    # (formal); SOFSCL defaults to 0.1, MAXPAR to 1.025, ... -- a 0 there is what a
    # blank reads as, which LS-DYNA usually replaces by the default, but not
    # provably (undecided); BSORT's default is no plain number (undecided).
    report = _diffs(_CONTACT, _CONTACT + zero_card)
    assert report.status == "indeterminate"
    assert sorted(d.field.rsplit(".", 1)[1] for d in report.formal) == ["lcidab", "soft"]
    assert sorted(d.field.rsplit(".", 1)[1] for d in report.indeterminate) == \
        ["bsort", "depth", "frcfrq", "maxpar", "sbopt", "sofscl"]
    documented = "0,0.1,0,1.025,2,2,,1\n"
    only_defaults = _diffs(_CONTACT, _CONTACT + documented)
    assert only_defaults.status == "equal" and len(only_defaults.formal) == 7
    report = _diffs(_CONTACT, _CONTACT + "0,0.5,0,1.025,2,2,,1\n")
    assert [(d.kind, d.field) for d in report.differences] == [("changed", "values.sofscl")]


def test_an_all_zero_material_tail_equals_no_tail() -> None:
    mat = "*MAT_PIECEWISE_LINEAR_PLASTICITY\n1,1e-6,210.,0.3,0.5\n0,0,0,0\n"
    report = _diffs(mat, mat + "0,0,0,0,0,0,0,0\n0,0,0,0,0,0,0,0\n")
    # EPS1..8 and ES1..8 are documented as 0.0: the zero cards are formal
    assert report.status == "equal" and report.indeterminate == []
    assert sorted(d.field.rsplit(".", 1)[1] for d in report.formal) == \
        [f"eps{i}" for i in range(1, 9)] + [f"es{i}" for i in range(1, 9)]
    assert _diffs(mat, mat).formal == [] and _diffs(mat, mat).indeterminate == []


def test_a_numeric_material_alias_is_the_long_name() -> None:
    cards = "1,1e-6,210.,0.3,0.5\n0,0,0,0\n"
    assert _diffs("*MAT_024\n" + cards, "*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + cards).equal
    assert _diffs("*MAT_024_MIDFAIL_2D\n" + cards,
                  "*MAT_PIECEWISE_LINEAR_PLASTICITY_2D_MIDFAIL\n" + cards).equal
    assert not _diffs("*MAT_024\n" + cards,
                      "*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + cards.replace("210.", "200.")).equal


def test_a_title_added_is_one_difference_not_a_removal_and_an_addition() -> None:
    plain = "*MAT_ELASTIC\n7,7.85e-9,210000.,0.3\n"
    titled = "*MAT_ELASTIC_TITLE\nbone\n7,7.85e-9,210000.,0.3\n"
    diffs = _diffs(plain, titled).differences
    assert [(d.kind, d.entity, d.field, d.old, d.new) for d in diffs] == \
        [("changed", "*MAT_ELASTIC 7", "title", None, "bone")]


def test_a_blank_against_its_documented_default_is_formal() -> None:
    blank = "*SECTION_SHELL\n         1         2\n       1.5\n"
    explicit = "*SECTION_SHELL\n         1         2       1.0\n       1.5\n"
    report = _diffs(blank, explicit)
    assert report.equal and bool(report)
    assert [(d.kind, d.field, d.old, d.new) for d in report.formal] == \
        [("formal", "values.shrf", None, 1.0)]
    other = "*SECTION_SHELL\n         1         2       0.5\n       1.5\n"
    real = _diffs(blank, other)
    assert not real.equal and real.formal == []


def test_a_referenced_curve_is_not_a_material_identity() -> None:
    # two materials naming the same load curve used to collide on "lcid"
    foam = ("*MAT_CRUSHABLE_FOAM\n{mid},1e-9,1.,0.0,0.,0.,{lc}\n"
            "*DEFINE_CURVE\n{lc}\n0,0\n1,1\n")
    a = _deck(foam.format(mid=1, lc=9) + foam.format(mid=2, lc=9).split("*DEFINE_CURVE")[0])
    b = _deck(foam.format(mid=1, lc=9) + foam.format(mid=2, lc=9).split("*DEFINE_CURVE")[0])
    assert DynaParser.compare(a, b).equal
    from HBMToolbox.DynaParser.compare import _identity
    assert sorted(_identity(k)[1] for k in a.keywords if k.name.startswith("*MAT")) == [1, 2]


def test_colliding_identities_drop_no_keyword() -> None:
    # two curves with one id (an invalid deck, but a deck): the second was
    # overwritten in the index and its changes never looked at
    one = "*DEFINE_CURVE\n         5\n0,0\n1,1\n*DEFINE_CURVE\n         5\n0,0\n9,9\n"
    two = "*DEFINE_CURVE\n         5\n0,0\n1,1\n*DEFINE_CURVE\n         5\n0,0\n9,10\n"
    assert _diffs(one, one).equal
    diffs = _diffs(one, two).differences
    assert len(diffs) == 1 and diffs[0].field == "points.o[1]"
    # ... and a constraint whose PID names a rigid body shared with another
    shared = ("*CONSTRAINED_EXTRA_NODES_NODE\n4,101,0\n"
              "*CONSTRAINED_EXTRA_NODES_NODE\n4,{},0\n")
    assert _diffs(shared.format(102), shared.format(102)).equal
    assert len(_diffs(shared.format(102), shared.format(103)).differences) == 1


def test_a_formal_difference_is_listed_but_does_not_count() -> None:
    blank = "*SECTION_SHELL\n         1         2\n       1.5\n"
    explicit = "*SECTION_SHELL\n         1         2       1.0\n       1.5\n"
    report = _diffs(blank, explicit)
    text = str(report)
    assert text.startswith("decks are equal") and "values.shrf" in text
    assert report.status == "equal" and bool(report)
    # a blank against zero, no default known: not equal, not a difference either
    undecided = _diffs("*MAT_ELASTIC\n7,,210000.,0.3\n", "*MAT_ELASTIC\n7,0,210000.,0.3\n")
    assert undecided.status == "indeterminate" and not undecided
    assert str(undecided).startswith("indeterminate") and "values.ro" in str(undecided)


def test_hex_colour_text_is_not_a_number() -> None:
    # PRIMER's colour codes ("7e665560") read as float infinity; inf - inf is nan,
    # which made every part with a colour differ from its own copy
    from HBMToolbox.DynaParser.compare import Tolerance, _scalar_equal

    tol = Tolerance()
    assert _scalar_equal("7e665560", "7e665560", tol)
    assert not _scalar_equal("7e665560", "7e665561", tol)
    assert _scalar_equal(float("inf"), float("inf"), tol)
    assert _scalar_equal(float("nan"), float("nan"), tol)
    assert not _scalar_equal(float("inf"), 1e300, tol)


def test_an_unparsed_general_set_card_is_still_compared() -> None:
    # "&p" is no integer, so the card is kept as text; a different one is a change
    a = "*SET_PART_GENERAL\n         1\nPART             &p\n"
    assert _diffs(a, a).equal
    assert not _diffs(a, a.replace("&p", "&q")).equal


# -- the comparison contract: typed values, tolerance profile, three outcomes ----- #

_EXACT = {"eps": 0.0, "rtol": 0.0, "atol": 0.0}


def test_an_extra_field_of_an_unsupported_keyword_is_indeterminate() -> None:
    report = _diffs("*FOO_BAR\n1,2\n", "*FOO_BAR\n1,2,0\n", **_EXACT)
    assert report.status == "indeterminate" and not report
    assert [d.field for d in report.indeterminate] == ["body[0][2]"]
    assert not report.differences
    # ... and a non-zero one is a plain change
    assert _diffs("*FOO_BAR\n1,2\n", "*FOO_BAR\n1,2,3\n", **_EXACT).status == "different"


def test_an_extra_card_of_zeros_in_an_unsupported_keyword_is_indeterminate() -> None:
    report = _diffs("*FOO_BAR\n1,2\n", "*FOO_BAR\n1,2\n0,0\n", **_EXACT)
    assert report.status == "indeterminate" and not report
    assert {d.field for d in report.indeterminate} == {"body[1][0]", "body[1][1]"}


def test_a_density_that_doubles_is_a_change_with_the_default_profile() -> None:
    old = "*MAT_ELASTIC\n7,7.85e-9,210000.,0.3\n"
    report = _diffs(old, old.replace("7.85e-9", "1.57e-8"))
    assert report.status == "different"
    assert [(d.kind, d.field) for d in report.differences] == [("changed", "values.ro")]
    # a rounding error in the last digit is none
    assert _diffs(old, old.replace("7.85e-9", "7.850000000001e-9")).equal


def test_text_is_never_read_as_a_number() -> None:
    old = "*MAT_ELASTIC_TITLE\n001\n7,7.85e-9,210000.,0.3\n"
    report = _diffs(old, old.replace("001", "1"), **_EXACT)
    assert [(d.kind, d.field, d.old, d.new) for d in report.differences] == \
        [("changed", "title", "001", "1")]


def test_a_blank_against_an_explicit_zero_without_a_known_default() -> None:
    # RO has no documented default (the manual says "none")
    old = "*MAT_ELASTIC\n7,,210000.,0.3\n"
    new = "*MAT_ELASTIC\n7,0,210000.,0.3\n"
    report = _diffs(old, new, **_EXACT)
    assert report.status == "indeterminate"
    assert [(d.kind, d.field) for d in report.indeterminate] == [("indeterminate", "values.ro")]
    assert report.formal == [] and report.differences == []
    # the other way round, and an explicit non-zero value
    assert _diffs(new, old, **_EXACT).status == "indeterminate"
    assert _diffs(old, new.replace("7,0,", "7,1,"), **_EXACT).status == "different"
    # DA is documented as 0.0: blank against zero is formal, against 1 a change
    da = "*MAT_ELASTIC\n7,7.85e-9,210000.,0.3\n"
    assert _diffs(da, da.replace("0.3\n", "0.3,0\n"), **_EXACT).status == "equal"
    assert _diffs(da, da.replace("0.3\n", "0.3,1\n"), **_EXACT).status == "different"


def test_a_blank_against_a_non_default_value_or_a_nonzero_default() -> None:
    blank = "*SECTION_SHELL\n         1         2\n       1.5\n"
    # shrf's documented default is 1.0: an explicit 0 is what a blank reads as,
    # usually replaced by the default -- undecided, not a proven change
    zero = "*SECTION_SHELL\n         1         2       0.0\n       1.5\n"
    assert _diffs(blank, zero).status == "indeterminate"
    one = "*SECTION_SHELL\n         1         2       1.0\n       1.5\n"
    assert _diffs(zero, one).status == "indeterminate"           # 0 against the default
    other = "*SECTION_SHELL\n         1         2       0.8\n       1.5\n"
    assert _diffs(blank, other).status == "different"


def test_a_field_present_on_one_side_only_is_blank_on_the_other() -> None:
    # nothing is dropped for being zero any more, and nothing is made of a blank
    a = "*CONTROL_SHELL\n      60.0         1        -1         1\n"
    b = a + "       0.0         0         0         0         0\n"
    assert _diffs(a, b).status == "indeterminate"
    assert _diffs(a, a + "\n").status == "equal"                # an empty card: all blank
    c = a + "       0.0         7         0         0         0\n"
    assert _diffs(a, c).status == "different"


def test_the_signature_of_a_collection_does_not_depend_on_the_hash_seed() -> None:
    import os
    import subprocess
    import sys

    code = (
        "from HBMToolbox import DynaParser\n"
        "from HBMToolbox.DynaParser.compare import _field_view, _signature\n"
        "d = DynaParser.read_string('*KEYWORD\\n*DEFINE_FUNCTION\\n7,f\\nfloat f(a)\\n"
        "{return a*2.;}\\n*END\\n')\n"
        "kw = [k for k in d.keywords if k.name == '*DEFINE_FUNCTION'][0]\n"
        "print(_signature(_field_view(kw), kw))\n")
    outputs = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                              capture_output=True, text=True)
        outputs.add(done.stdout.strip())
    assert len(outputs) == 1 and "~" in outputs.copy().pop()


def test_the_tolerance_profile() -> None:
    nodes = "*NODE\n1,0.0,0.0,0.0\n"
    moved = "*NODE\n1,0.0000005,0.0,0.0\n"
    # coordinates follow eps, absolute
    assert _diffs(nodes, moved, eps=1e-6, rtol=0.0).equal
    assert _diffs(nodes, moved, eps=1e-7, rtol=0.0).status == "different"
    assert _diffs(nodes, moved, eps=0.0, rtol=1.0, atol=1.0).status == "different"
    # everything else follows rtol / atol, not eps
    mat = "*MAT_ELASTIC\n7,{},210000.,0.3\n"
    a, b = mat.format("7.85e-9"), mat.format("7.9e-9")
    assert _diffs(a, b, eps=1.0, rtol=0.0).status == "different"
    assert _diffs(a, b, rtol=1e-2).equal
    assert _diffs(a, b, rtol=0.0, atol=1e-10).equal
    assert _diffs(a, b, **_EXACT).status == "different"
    assert _diffs(a, a, **_EXACT).equal
    # an integer is exact whatever the tolerance
    assert _diffs(mat.format("7.85e-9"), mat.format("7.85e-9").replace("7,", "8,"),
                  rtol=1.0, atol=1.0).status == "different"


def test_scalars_are_typed() -> None:
    import numpy as np
    from HBMToolbox.DynaParser.compare import Tolerance, _scalar_equal

    tol = Tolerance(0.0, 0.0, 0.0)
    assert not _scalar_equal("1", 1, tol) and not _scalar_equal(1, "1", tol)
    assert not _scalar_equal("1.0", "1", tol)
    assert _scalar_equal(np.float64(0.5), 0.5, tol) and _scalar_equal(np.int32(3), 3, tol)
    assert _scalar_equal(2, 2.0, tol)
    assert not _scalar_equal(2**60, 2**60 + 1, Tolerance(1.0, 1.0, 1.0))      # int vs int
    ref = DynaParser.read_string("*KEYWORD\n*PARAMETER\nRx 1.\n*END\n")
    assert ref is not None
    from HBMToolbox.DynaParser.core.field import ParameterRef
    assert _scalar_equal(ParameterRef("x", "&x"), ParameterRef("x", "&x"), tol)
    assert not _scalar_equal(ParameterRef("x", "&x"), ParameterRef("y", "&y"), tol)


def test_a_parameter_value_is_a_number_when_declared_one() -> None:
    a = "*PARAMETER\nRrho         7.85e-9\n"
    assert _diffs(a, a.replace("  7.85e-9", "7.850e-9"), **_EXACT).equal
    assert _diffs(a, a.replace("7.85e-9", "7.9e-9"), **_EXACT).status == "different"


def test_a_long_deck_unsupported_keyword_is_split_in_its_own_format() -> None:
    standard = "*KEYWORD\n*FOO_BAR\n         1       2.5\n*END\n"
    long = "*KEYWORD LONG=Y\n*FOO_BAR\n                   1                 2.5\n*END\n"
    a, b = DynaParser.read_string(standard), DynaParser.read_string(long)
    assert a.unsupported[0].read_mode == "standard" and b.unsupported[0].read_mode == "long"
    assert a.compare(b, **_EXACT).equal and b.compare(a, **_EXACT).equal
    changed = DynaParser.read_string(long.replace("2.5", "2.6"))
    report = a.compare(changed, **_EXACT)
    assert [d.kind for d in report.differences] == ["changed"]
    # a keyword with a suffix inside a standard deck
    suffixed = "*KEYWORD\n*FOO_BAR +\n                   1                 2.5\n*END\n"
    assert a.compare(DynaParser.read_string(suffixed), **_EXACT).equal


def test_keyed_blocks_with_different_headers_are_pools_of_their_own() -> None:
    one = "*BOUNDARY_SPC_NODE_ID\n         5     first\n1,0,1,1,1\n"
    two = "*BOUNDARY_SPC_NODE_ID\n         5    second\n2,0,1,1,1\n"
    both = one + two
    assert _diffs(both, both).equal
    assert _diffs(both, two + one).equal                    # the pools are in any order
    changed = one + two.replace("second", "other")
    report = _diffs(both, changed)
    heading = [d for d in report.differences if d.field and "heading" in d.field]
    assert len(heading) == 1
    assert (heading[0].old.strip(), heading[0].new.strip()) == ("second", "other")
    assert [d for d in report.differences if d not in heading] == []
    assert any("different headers" in line for line in report.diagnostics)


def test_a_set_variant_is_labelled_by_its_set_id() -> None:
    old = "*BOUNDARY_SPC_SET\n9,0,1,1,1\n"
    diffs = _diffs(old, old.replace("1,1,1", "1,0,1")).differences
    assert [d.entity for d in diffs] == ["*BOUNDARY_SPC_SET nsid=9"]
    node = _diffs("*BOUNDARY_SPC_NODE\n9,0,1,1,1\n", "*BOUNDARY_SPC_NODE\n9,0,1,0,1\n")
    assert [d.entity for d in node.differences] == ["*BOUNDARY_SPC_NODE nid=9"]
    load = _diffs("*LOAD_NODE_SET\n9,1,5,1.0\n", "*LOAD_NODE_SET\n9,1,5,2.0\n")
    assert [d.entity for d in load.differences] == ["*LOAD_NODE_SET nsid=9,dof=1"]
    shell = _diffs("*LOAD_SHELL_SET\n9,5,1.0\n", "*LOAD_SHELL_SET\n9,5,2.0\n")
    assert [d.entity for d in shell.differences] == ["*LOAD_SHELL_SET esid=9"]


def test_the_report_text_has_a_block_per_outcome() -> None:
    mat = "*MAT_ELASTIC\n7,7.85e-9,210000.,0.3\n"
    sec = "*SECTION_SHELL\n         1         2\n       1.5\n"
    sec_explicit = "*SECTION_SHELL\n         1         2       1.0\n       1.5\n"
    report = _diffs(mat + sec + "*FOO_BAR\n1\n",
                    mat.replace("210000.", "190000.") + sec_explicit + "*FOO_BAR\n1,0\n")
    text = str(report)
    assert text.startswith("different:")
    positions = [text.index(marker) for marker in
                 ("~ *MAT_ELASTIC 7.values.e", "indeterminate (", "formal difference(s)")]
    assert positions == sorted(positions)
    assert report.status == "different" and not report
    assert "? *FOO_BAR" in text


def test_diagnostics_name_identities_given_up_and_guessed_pairings() -> None:
    one = "*DEFINE_CURVE\n         5\n0,0\n1,1\n*DEFINE_CURVE\n         5\n0,0\n9,9\n"
    report = _diffs(one, one)
    assert report.status == "equal" and any("more than once" in d for d in report.diagnostics)
    a = "*FOO_BAR\n1,2,3\n*FOO_BAR\n4,5,6\n"
    assert _diffs(a, a).diagnostics == []
    edited = _diffs(a, a.replace("5", "7"))
    assert any("by similarity" in d or "by position" in d for d in edited.diagnostics)
    assert edited.status == "different"


def test_a_control_keyword_defined_twice_is_its_last_definition() -> None:
    twice = "*CONTROL_TERMINATION\n0.2\n*CONTROL_TERMINATION\n0.1\n"
    report = _diffs(twice, "*CONTROL_TERMINATION\n0.1\n")
    assert report.equal
    assert report.diagnostics == [
        "old deck: *CONTROL_TERMINATION: defined 2 times, the last one counts"]
    assert not _diffs(twice, "*CONTROL_TERMINATION\n0.2\n").equal


def test_collections_of_keywords_of_different_classes_are_still_compared() -> None:
    # Paired by name, read into different classes: the collections are compared by
    # position instead of not at all.
    import numpy as np
    from HBMToolbox.DynaParser.compare import Tolerance, _diff_collections
    from HBMToolbox.DynaParser.keywords.set import SetNodeKeyword

    class Other(SetNodeKeyword):
        compare_collections = {"ids": "ranges"}     # another meaning: no shared semantics

    class Same(SetNodeKeyword):
        pass                                # declares what SetNodeKeyword does

    a = SetNodeKeyword("*SET_NODE_LIST", {"sid": 1}, np.array([1, 2, 3]))
    b = Other("*SET_NODE_LIST", {"sid": 1}, np.array([1, 2, 4]))
    out: list = []
    _diff_collections(a, b, "*SET_NODE_LIST 1", Tolerance(0.0, 0.0, 0.0), out)
    assert [(d.field, d.old, d.new) for d in out] == [("ids[2]", 3, 4)]
    # what both declare alike is compared by that semantics, not by position
    c = Same("*SET_NODE_LIST", {"sid": 1}, np.array([4, 3, 2]))
    out = []
    _diff_collections(a, c, "*SET_NODE_LIST 1", Tolerance(0.0, 0.0, 0.0), out)
    assert [(d.kind, d.field, d.old, d.new) for d in out] == [
        ("removed", "ids", [1], None), ("added", "ids", None, [4])]


def test_a_single_block_paired_by_similarity_needs_no_diagnostic() -> None:
    report = _diffs("*FOO_BAR\n1,2\n", "*FOO_BAR\n1,3\n")
    assert not report.diagnostics


# -- defaults read by name, from other keywords, and blocks read together --------- #

def test_control_keywords_compare_their_fields_by_name() -> None:
    # *CONTROL_* keep their cards verbatim; the fields are named by CARDS, so a
    # blank meets its documented default (ENDMAS 1e8) instead of "changed".
    blank = "*CONTROL_TERMINATION\n       0.1\n"
    explicit = ("*CONTROL_TERMINATION\n"
                "       0.1         0       0.0       0.0 1.000E+08         0\n")
    report = _diffs(blank, explicit)
    assert report.equal
    assert {d.field for d in report.formal} >= {"cards.endmas", "cards.dtmin"}
    changed = _diffs(blank, "*CONTROL_TERMINATION\n       0.2\n").differences
    assert [(d.field, d.old, d.new) for d in changed] == [("cards.endtim", 0.1, 0.2)]


def test_parameters_are_case_insensitive_and_the_first_definition_counts() -> None:
    assert _diffs("*PARAMETER\nRTend     0.1\n", "*PARAMETER\nRTEND     0.1\n").equal
    twice = "*PARAMETER\nRa        1.0\n*PARAMETER\nRa        2.0\n"
    report = _diffs(twice, "*PARAMETER\nRa        1.0\n")
    assert report.equal
    assert report.diagnostics == ["old deck: parameter a: defined 2 times, the first one counts"]
    accepted = "*PARAMETER_DUPLICATION\n         2\n" + twice
    report = _diffs(accepted, "*PARAMETER_DUPLICATION\n         2\n*PARAMETER\nRa        2.0\n")
    assert report.equal


_SHELL_MODEL = (
    "*SECTION_SHELL\n         1         2\n       1.5\n"
    "*PART\np\n         3         1         7\n"
    "*NODE\n       1             0.0             0.0             0.0\n"
    "       2             1.0             0.0             0.0\n"
    "       3             1.0             1.0             0.0\n")


def test_a_blank_shell_thickness_is_the_sections() -> None:
    plain = _SHELL_MODEL + "*ELEMENT_SHELL\n      10       3       1       2       3       1\n"
    thick = (_SHELL_MODEL + "*ELEMENT_SHELL_THICKNESS\n      10       3       1       2       3"
             "       1\n             1.5             1.5             0.0             1.5\n")
    report = _diffs(plain, thick)
    assert report.equal
    assert {d.field for d in report.formal} == {
        "*type", "thic.beta", "thic.thic1", "thic.thic2", "thic.thic3", "thic.thic4"}
    other = thick.replace("             1.5             1.5             0.0",
                          "             2.0             1.5             0.0")
    assert [(d.field, d.new) for d in _diffs(plain, other).differences] == [("thic.thic1", 2.0)]


def test_a_blank_shell_formulation_is_theory_of_control_shell() -> None:
    blank = "*SECTION_SHELL\n         1\n       1.0\n"
    assert _diffs(blank, "*SECTION_SHELL\n         1         2\n       1.0\n").equal
    assert _diffs("*SECTION_SHELL\n         1         0\n       1.0\n",
                  "*SECTION_SHELL\n         1         2\n       1.0\n").equal
    theory = "*CONTROL_SHELL\n      20.0         0        -1         0        16\n"
    assert _diffs(theory + blank,
                  theory + "*SECTION_SHELL\n         1        16\n       1.0\n").equal
    assert not _diffs(blank, "*SECTION_SHELL\n         1        16\n       1.0\n").equal


def test_a_blank_hourglass_type_is_that_of_control_hourglass() -> None:
    control = "*CONTROL_HOURGLASS\n         4\n"
    assert _diffs(control + "*HOURGLASS\n         1\n",
                  control + "*HOURGLASS\n         1         4\n").equal
    # without one the default depends on the element: nothing is claimed
    assert not _diffs("*HOURGLASS\n         1\n", "*HOURGLASS\n         1         4\n").equal


def test_keyed_blocks_whose_headers_are_equal_values_are_one_pool() -> None:
    one = ("*AIRBAG_REFERENCE_GEOMETRY_BIRTH\n       0.1\n"
           "       1             1.0             0.0             0.0\n"
           "       2             2.0             0.0             0.0\n")
    split = ("*AIRBAG_REFERENCE_GEOMETRY_BIRTH\n       0.1\n"
             "       1             1.0             0.0             0.0\n"
             "*AIRBAG_REFERENCE_GEOMETRY_BIRTH\n0.10000000000001\n"
             "       2             2.0             0.0             0.0\n")
    report = _diffs(one, split)
    assert report.equal and not report.diagnostics


def test_a_collection_one_side_lacks_is_empty() -> None:
    import numpy as np
    from HBMToolbox.DynaParser.compare import Tolerance, _diff_collections
    from HBMToolbox.DynaParser.keywords.set import SetNodeKeyword

    a = SetNodeKeyword("*SET_NODE_LIST", {"sid": 1}, np.array([1, 2]))
    b = SetNodeKeyword("*SET_NODE_LIST", {"sid": 1}, None)
    out: list = []
    _diff_collections(a, b, "*SET_NODE_LIST 1", Tolerance(), out)
    assert [(d.kind, d.old) for d in out] == [("removed", [1, 2])]


def test_a_repeated_node_id_is_reported() -> None:
    node = "*NODE\n       1             0.0             0.0             0.0\n"
    report = _diffs(node + node, node)
    assert report.equal
    assert report.diagnostics == [
        "old deck: node: 1 row(s) dropped for a repeated id, the last one counts"]
