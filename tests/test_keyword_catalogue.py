"""HBMToolbox.DynaParser.model.keyword_catalogue: the keywords by family, and a deck's."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model.keyword_catalogue import (
    FRAMING,
    catalogue,
    columns,
    creatable,
    deck_rows,
    entries,
    family_of,
    known_rows,
    own_id,
    row_name,
)

DECK = """*KEYWORD
*TITLE
catalogue test
*PART
body
         7         2         3
*PART
head
         2         2         3
*SECTION_SHELL
         2
*MAT_001
         3      7.85     210.0       0.3
*SET_NODE_LIST_TITLE
nodes
         5
         1         2
*SET_NODE_LIST
         4
         1
*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID
         9
         1         2         3         3
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
*ELEMENT_BEAM
       1       7       1       2
*FOO_UNKNOWN
         1
*END
"""


@pytest.fixture(scope="module")
def deck():
    return DynaParser.read_string(DECK)


def test_the_families_are_the_first_token_and_hold_the_known_keywords():
    rows = known_rows()
    for fam in ("CONTROL", "DATABASE", "ELEMENT", "CONTACT", "INITIAL", "LOAD", "MAT",
                "SET", "PART", "SECTION", "DEFINE", "BOUNDARY", "CONSTRAINED", "NODE"):
        assert rows[fam], fam
    assert {"*ELEMENT_SOLID", "*ELEMENT_SHELL", "*ELEMENT_BEAM"} <= set(rows["ELEMENT"])
    assert "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE" in rows["CONTACT"]     # an open family
    assert all(family_of(r) == fam for fam, rs in rows.items() for r in rs)
    assert not FRAMING & {r for rs in rows.values() for r in rs}
    assert list(rows) == sorted(rows)


def test_a_row_drops_what_names_the_same_keyword():
    assert row_name("*SET_NODE_LIST_TITLE") == "*SET_NODE"          # a set: its kind
    assert row_name("*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE") == \
        "*CONSTRAINED_SPOTWELD_FILTERED_FORCE"
    # Read into the class of a keyword its name begins with, it is that
    # keyword with options -- set in its editor, not a row of their own; every
    # order of the options is the same row.
    from HBMToolbox.DynaParser.core.registry import resolve
    assert row_name("*PART_INERTIA_CONTACT", resolve("*PART_INERTIA_CONTACT")[0]) == \
        row_name("*PART_CONTACT_INERTIA", resolve("*PART_CONTACT_INERTIA")[0])
    for name, row in (("*NODE_THICKNESS_SET_GENERATE", "*NODE_THICKNESS"),
                      ("*PART_INERTIA_CONTACT", "*PART"),
                      ("*ELEMENT_SHELL_THICKNESS", "*ELEMENT_SHELL"),
                      ("*SET_NODE_LIST_TITLE", "*SET_NODE"),
                      ("*SET_NODE", "*SET_NODE")):
        assert row_name(name, resolve(name)[0]) == row, name
    assert known_rows()["NODE"] == ("*NODE", "*NODE_THICKNESS", "*NODE_TRANSFORM")
    assert "*PART_CONTACT_INERTIA" not in known_rows()["PART"]
    # One class, keywords that share only their family: rows of their own.
    for name in ("*DATABASE_GLSTAT", "*DATABASE_ELOUT", "*DEFINE_TABLE_3D"):
        assert row_name(name, resolve(name)[0]) == name, name
    # ... sharing more, they are one keyword with its variants: one row.
    for name, row in (("*CONSTRAINED_JOINT_REVOLUTE", "*CONSTRAINED_JOINT"),
                      ("*CONSTRAINED_JOINT_LOCKING", "*CONSTRAINED_JOINT"),
                      ("*BOUNDARY_SPC_SET_ID", "*BOUNDARY_SPC"),
                      ("*BOUNDARY_PRESCRIBED_MOTION_RIGID_LOCAL", "*BOUNDARY_PRESCRIBED_MOTION"),
                      ("*CONSTRAINED_EXTRA_NODES_SET", "*CONSTRAINED_EXTRA_NODES"),
                      ("*CONSTRAINED_EXTRA_NODES_NODE", "*CONSTRAINED_EXTRA_NODES")):
        assert row_name(name, resolve(name)[0]) == row, name
    # A family read by prefix keeps its types (only _ID / _TITLE go).
    name = "*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID"
    assert row_name(name, resolve(name)[0]) == "*CONTACT_AUTOMATIC_SINGLE_SURFACE"
    # A material by number is the material by name.
    from HBMToolbox.DynaParser.keywords.mat import MaterialKeyword
    # Materials and sections are one row each: a type is an option of *MAT.
    assert known_rows()["MAT"] == ("*MAT", "*MAT_ADD_DAMAGE_GISSMO", "*MAT_ADD_EROSION")
    assert known_rows()["SECTION"] == ("*SECTION",)
    assert row_name("*ELEMENT_SEATBELT_SLIPRING") == "*ELEMENT_SEATBELT_SLIPRING"
    assert issubclass(type(DynaParser.read_string(
        "*KEYWORD\n*MAT_001\n         3      7.85     210.0       0.3\n*END\n").keywords[1]),
        MaterialKeyword)


def test_the_catalogue_counts_the_decks_keywords_in_their_rows(deck):
    table = catalogue(deck)
    assert table["PART"]["*PART"] == 2
    assert "*PART_CONTACT_INERTIA" not in table["PART"]               # an option of *PART
    assert table["SET"]["*SET_NODE"] == 2                            # _LIST, _TITLE: options
    assert table["MAT"]["*MAT"] == 1                            # *MAT_001: a material
    assert table["CONTACT"]["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"] == 1   # _ID dropped
    assert table["ELEMENT"]["*ELEMENT_BEAM"] == 1 and table["ELEMENT"]["*ELEMENT_SOLID"] == 0
    assert table["FOO"] == {"*FOO_UNKNOWN": 1}                  # unknown: still listed
    assert "KEYWORD" not in table and "END" not in table
    assert catalogue()["PART"]["*PART"] == 0                     # no deck: the rows alone


def test_entries_are_sorted_by_their_own_id_and_blocks_come_last(deck):
    rows = deck_rows(deck)
    sets = entries(rows["*SET_NODE"])
    # _TITLE is the title column, no option; the set's form is its type.
    assert [(e.id, e.title, e.options) for e in sets] == [(4, "", "_LIST"),
                                                          (5, "nodes", "_LIST")]
    assert all(e.file and e.rows is None for e in sets)
    node, = entries(rows["*NODE"])
    assert node.id is None and node.rows == 2
    assert [(e.id, e.title) for e in entries(rows["*PART"])] == [(2, "head"), (7, "body")]
    assert [(e.id, e.options) for e in entries(rows["*SECTION"])] == [(2, "_SHELL")]
    # A material by its number shows its type by name.
    assert [(e.id, e.options) for e in entries(rows["*MAT"])] == [(3, "_ELASTIC")]
    assert own_id(rows["*MAT"][0]) == 3
    assert own_id(rows["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"][0]) in (9, None)


def test_the_catalogue_takes_the_rows_it_was_given_and_says_what_can_be_made(deck):
    rows = deck_rows(deck)
    assert catalogue(deck, rows) == catalogue(deck)
    assert creatable("*PART") and creatable("*CONTACT_TIED_SURFACE_TO_SURFACE")
    assert not creatable("*FOO_UNKNOWN")


def test_sets_are_one_row_per_kind_of_member_whichever_form() -> None:
    """Every form of a node set (_LIST, _LIST_GENERATE, _ADD, _GENERAL, the
    bare *SET_NODE) is the row *SET_NODE, its form the entry's type; a new
    one is made under the _LIST name LS-DYNA asks for."""
    rows = known_rows()["SET"]
    assert {"*SET_BEAM", "*SET_NODE", "*SET_PART", "*SET_SEGMENT", "*SET_SHELL",
            "*SET_SOLID"} == set(rows)
    assert all(creatable(r) for r in rows)
    deck = DynaParser.read_string("*KEYWORD\n*SET_PART_LIST\n         1\n         1         2\n"
                                  "*SET_PART_TITLE\nx\n         2\n         3\n"
                                  "*SET_PART_ADD\n         6\n         1         2\n"
                                  "*SET_SOLID\n         4\n         5\n"
                                  "*SET_NODE_LIST_GENERATE\n         3\n        10        20\n"
                                  "*SET_NODE_GENERAL\n         8\n      PART         1\n*END\n")
    found = deck_rows(deck)
    assert [(e.id, e.title, e.options) for e in entries(found["*SET_PART"])] == [
        (1, "", "_LIST"), (2, "x", "_LIST"), (6, "", "_ADD")]
    assert [(e.id, e.options) for e in entries(found["*SET_SOLID"])] == [(4, "_LIST")]
    assert [(e.id, e.options) for e in entries(found["*SET_NODE"])] == [
        (3, "_LIST_GENERATE"), (8, "_GENERAL")]
    assert "Type" in [c.label for c in columns("*SET_NODE", entries(found["*SET_NODE"]))]
    # A spelling read is written as read: *SET_SOLID stays *SET_SOLID.
    assert [k.write()[0] for k in deck.keywords[1:-1]][:4] == [
        "*SET_PART_LIST", "*SET_PART_TITLE", "*SET_PART_ADD", "*SET_SOLID"]
    # Others that share a class are keywords of their own, not spellings.
    from HBMToolbox.DynaParser.core.registry import resolve
    assert row_name("*DATABASE_GLSTAT", resolve("*DATABASE_GLSTAT")[0]) == "*DATABASE_GLSTAT"


def test_a_new_node_set_is_made_with_its_list() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    assert deck.add_set_node(7, node_ids=[1]).write()[0] == "*SET_NODE_LIST"
    assert DynaParser.read_string("*KEYWORD\n*SET_NODE\n         5\n         1\n*END\n"
                                  ).keywords[1].write()[0] == "*SET_NODE"   # as read


def test_block_markers_are_no_rows_and_their_keywords_still_are() -> None:
    """*HASH flags the keywords it encloses (the writer puts them back between
    *HASH and *HASH_END); it is no keyword to list, what it holds is."""
    rows = known_rows()
    assert "HASH" not in rows and "VENDOR" not in rows
    deck = DynaParser.read_string("*KEYWORD\n*HASH\n*PART\nhead\n         2         1"
                                  "         1\n*HASH_END\n*END\n")
    table = catalogue(deck)
    assert "HASH" not in table and table["PART"]["*PART"] == 1


def test_every_primer_tree_keyword_is_in_a_tree_family() -> None:
    """A keyword of the PRIMER tree module that is not named here would turn up
    in a keyword overview -- as *AXES, *ASSEMBLY, *POSITION and *UNITS did."""
    from HBMToolbox.DynaParser.core import registry
    from HBMToolbox.DynaParser.model.keyword_catalogue import PRIMER_TREE_FAMILIES, family_of

    tree = {family_of(name) for name, cls in registry._REGISTRY.items()
            if cls.__module__.endswith("keywords.primer")}
    assert tree <= PRIMER_TREE_FAMILIES, tree - PRIMER_TREE_FAMILIES


def test_a_row_of_variants_names_them_and_is_creatable() -> None:
    from HBMToolbox.DynaParser.model.keyword_catalogue import creatable, entries, row_variants

    assert row_variants("*CONSTRAINED_EXTRA_NODES") == (
        "*CONSTRAINED_EXTRA_NODES_NODE", "*CONSTRAINED_EXTRA_NODES_SET")
    assert "*CONSTRAINED_JOINT_REVOLUTE" in row_variants("*CONSTRAINED_JOINT")
    assert row_variants("*PART") == () and row_variants("*DATABASE") == ()
    # a name its class files under another of its names is a variant too
    assert "*DEFINE_ELEMENT_DEATH_SOLID_SET" in row_variants("*DEFINE_ELEMENT_DEATH")
    assert "*BOUNDARY_SPC_SET_ID" not in row_variants("*BOUNDARY_SPC")
    assert creatable("*CONSTRAINED_JOINT") and creatable("*CONSTRAINED_EXTRA_NODES")
    assert "*CONSTRAINED_JOINT" in known_rows()["CONSTRAINED"]
    assert "*CONSTRAINED_JOINT_REVOLUTE" not in known_rows()["CONSTRAINED"]
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONSTRAINED_EXTRA_NODES_SET\n         5         7\n"
        "*CONSTRAINED_EXTRA_NODES_NODE\n         5         3\n*END\n")
    rows = deck_rows(deck)
    assert len(rows["*CONSTRAINED_EXTRA_NODES"]) == 2
    assert sorted(e.options for e in entries(rows["*CONSTRAINED_EXTRA_NODES"])) == [
        "_NODE", "_SET"]
    from HBMToolbox.DynaParser.model.keyword_catalogue import columns

    assert "Values" in [c.label for c in columns("*CONSTRAINED_EXTRA_NODES", [])]


def test_a_variant_s_options_are_all_its_name_says() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DEFINE_ELEMENT_DEATH_SOLID_SET\n         5\n*END\n")
    found = entries(deck_rows(deck)["*DEFINE_ELEMENT_DEATH"])
    assert [e.options for e in found] == ["_SOLID_SET"]


_PARAMETER_IDS = """*KEYWORD
*PARAMETER
I pbody   7
*PART
body
    &pbody         2         3
*PART
head
         2         2         3
*END
"""


def test_an_id_written_as_a_parameter_is_listed_by_its_number_and_name() -> None:
    from HBMToolbox.DynaParser.model.keyword_catalogue import cells, columns

    deck = DynaParser.read_string(_PARAMETER_IDS)
    body = deck.parts[0]
    assert own_id(body) is None                        # nothing to resolve it with
    assert own_id(body, deck.resolve_id) == 7
    found = entries(deck.parts, deck.resolve_id)
    assert [(e.id, e.ref) for e in found] == [(2, ""), (7, "&pbody")]
    cols = columns("*PART", found)
    assert [cells(e, cols)[0] for e in found] == ["2", "7 (&pbody)"]
    # Unresolved: the name alone, and no row count taken for a bulk block.
    plain = entries(deck.parts)
    assert [(e.id, e.ref, e.rows) for e in plain] == [(2, "", None), (None, "&pbody", None)]
    assert cells(plain[1], cols)[0] == "&pbody"
