"""*DATABASE_* ASCII-output keywords and *DATABASE_FORMAT."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_database_ascii_options_share_one_card() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DATABASE_GLSTAT\n     0.001\n"
        "*DATABASE_SECFORC\n     0.001         0         0         1\n*END\n"
    )
    assert deck.unsupported_names == []
    glstat = deck.filter("*DATABASE_GLSTAT")[0]
    assert glstat.name == "*DATABASE_GLSTAT"   # alias preserved on the instance
    assert glstat["dt"] == 0.001
    secforc = deck.filter("*DATABASE_SECFORC")[0]
    assert secforc["ioopt"] == 1


def test_database_option1_keeps_int_or_real() -> None:
    # OPTION1 is F/I, so the written form is preserved.
    src = (
        "*KEYWORD\n*DATABASE_ELOUT\n"
        "     0.001         0         0         0       1.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    elout = deck.filter("*DATABASE_ELOUT")[0]
    assert elout["option1"] == 1.0
    assert isinstance(elout["option1"], float)
    assert deck.write_string() == src


def test_database_cross_section_plane_and_set_id() -> None:
    src = (
        "*KEYWORD\n"
        "*DATABASE_CROSS_SECTION_PLANE\n"
        "         0       1.0       0.0       0.0       1.0       0.0       0.0       0.0\n"
        "       0.0       1.0       0.0       0.0       0.0\n"
        "*DATABASE_CROSS_SECTION_SET_ID\n"
        "         5 midsection\n"
        "        10        11         0         0         0         0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    plane = deck.filter("*DATABASE_CROSS_SECTION_PLANE")[0]
    assert plane["xct"] == 1.0 and not plane.is_id
    sset = deck.filter("*DATABASE_CROSS_SECTION_SET")[0]
    assert sset.name == "*DATABASE_CROSS_SECTION_SET_ID"
    assert sset.is_id and sset.csid == 5 and sset.heading == " midsection"
    assert (sset["nsid"], sset["hsid"]) == (10, 11)
    assert deck.write_string() == src


def test_database_binary_and_extent() -> None:
    src = (
        "*KEYWORD\n"
        "*DATABASE_BINARY_D3PLOT\n     0.001\n"
        "*DATABASE_EXTENT_BINARY\n         0         0         3         1\n"
        "*DATABASE_EXTENT_D3PART\n         0         0         3\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    assert deck.filter("*DATABASE_BINARY_D3PLOT")[0]["dt"] == 0.001
    assert deck.filter("*DATABASE_EXTENT_BINARY")[0]["strflg"] == 1
    assert deck.filter("*DATABASE_EXTENT_D3PART")[0]["maxint"] == 3
    assert deck.write_string() == src


def test_database_format() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*DATABASE_FORMAT\n         0         1\n*END\n")
    fmt = deck.filter("*DATABASE_FORMAT")[0]
    assert (fmt["iform"], fmt["ibinary"]) == (0, 1)
    assert deck.unsupported_names == []


def test_database_history_node_id_entries() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DATABASE_HISTORY_NODE_ID\n"
        "        10node group A\n        20node group B\n*END\n"
    )
    assert deck.unsupported_names == []
    kw = deck.filter("*DATABASE_HISTORY_NODE_ID")[0]
    assert kw.entries == [(10, "node group A"), (20, "node group B")]


def test_find_history_node_id_by_label() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DATABASE_HISTORY_NODE_ID\n"
        "        10node group A\n        20node group B\n*END\n"
    )
    assert deck.find_history_node_id("node group B") == 20
    assert deck.find_history_node_id("  NODE GROUP A  ") == 10   # trimmed, case-insensitive
    assert deck.find_history_node_id("missing") is None


def test_get_database_cards_by_family() -> None:
    src = (
        "*KEYWORD\n"
        "*DATABASE_HISTORY_NODE_ID\n        10node A\n"
        "*DATABASE_HISTORY_SHELL_SET\n         1         2\n"
        "*DATABASE_CROSS_SECTION_PLANE\n"
        "         0       1.0       0.0       0.0       1.0       0.0       0.0       0.0\n"
        "       0.0       1.0       0.0       0.0       0.0\n"
        "*DATABASE_CROSS_SECTION_SET_ID\n         5 mid\n"
        "        10        11         0         0         0         0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert [k.name for k in deck.get_database_cards("HISTORY")] == [
        "*DATABASE_HISTORY_NODE_ID", "*DATABASE_HISTORY_SHELL_SET"]
    # every CROSS_SECTION variant (incl. _SET_ID) is returned, leading * optional
    assert [k.name for k in deck.get_database_cards("*DATABASE_CROSS_SECTION")] == [
        "*DATABASE_CROSS_SECTION_PLANE", "*DATABASE_CROSS_SECTION_SET_ID"]
    assert deck.get_database_cards("EXTENT") == []


def test_database_history_set_ids() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DATABASE_HISTORY_SHELL_SET\n         1         2         3\n"
        "*DATABASE_HISTORY_SOLID_SET\n         5         6\n*END\n"
    )
    assert deck.unsupported_names == []
    assert deck.filter("*DATABASE_HISTORY_SHELL_SET")[0].ids == [1, 2, 3]
    assert deck.filter("*DATABASE_HISTORY_SOLID_SET")[0].ids == [5, 6]


# -- *DATABASE_HISTORY_OPTION: the NODE / SHELL / SOLID / BEAM / DISCRETE options ---------------
#: One card of every *DATABASE_HISTORY_ form the parser models, in export order.
_HISTORY_DECK = (
    "*KEYWORD\n"
    "*DATABASE_HISTORY_NODE\n       100       101       102\n"
    "*DATABASE_HISTORY_NODE_ID\n       100head cg\n"
    "*DATABASE_HISTORY_NODE_LOCAL\n       100         5         1         0\n"
    "*DATABASE_HISTORY_NODE_LOCAL_ID\n       101         5         2         1\nleft femur\n"
    "*DATABASE_HISTORY_NODE_SET\n         1         2\n"
    "*DATABASE_HISTORY_NODE_SET_LOCAL\n         3         5         0         0\n"
    "*DATABASE_HISTORY_SHELL\n       200       201\n"
    "*DATABASE_HISTORY_SHELL_ID\n       200rib 3\n"
    "*DATABASE_HISTORY_SHELL_SET\n         4\n"
    "*DATABASE_HISTORY_SOLID\n       300\n"
    "*DATABASE_HISTORY_SOLID_ID\n       300brain\n"
    "*DATABASE_HISTORY_SOLID_SET\n         6\n"
    "*DATABASE_HISTORY_BEAM\n       400       401\n"
    "*DATABASE_HISTORY_BEAM_ID\n       400belt\n"
    "*DATABASE_HISTORY_BEAM_SET\n         7\n"
    "*DATABASE_HISTORY_DISCRETE\n       500\n"
    "*DATABASE_HISTORY_DISCRETE_ID\n       500ligament\n"
    "*DATABASE_HISTORY_DISCRETE_SET\n         8         9\n"
    "*END\n"
)


def _one(deck, name: str):
    """The single keyword named exactly ``name``.

    ``deck.filter`` matches by *prefix*, and this family is full of names that
    are prefixes of each other -- ``filter("*DATABASE_HISTORY_NODE")`` returns
    all six NODE forms. Taking ``[0]`` of that would assert against whichever
    one export order happens to put first, so these tests select exactly.
    """
    matches = [kw for kw in deck.keywords if kw.name == name]
    assert len(matches) == 1, f"{name}: got {[kw.name for kw in matches]}"
    return matches[0]


def test_every_node_shell_solid_history_option_round_trips() -> None:
    deck = DynaParser.read_string(_HISTORY_DECK)
    assert deck.unsupported_names == []          # none falls back to a raw block
    assert deck.write_string() == _HISTORY_DECK


def test_database_history_plain_and_id_options() -> None:
    deck = DynaParser.read_string(_HISTORY_DECK)
    assert _one(deck, "*DATABASE_HISTORY_NODE").ids == [100, 101, 102]
    assert _one(deck, "*DATABASE_HISTORY_SHELL").ids == [200, 201]
    assert _one(deck, "*DATABASE_HISTORY_SOLID").ids == [300]
    assert _one(deck, "*DATABASE_HISTORY_NODE_SET").ids == [1, 2]
    assert _one(deck, "*DATABASE_HISTORY_SHELL_ID").entries == [(200, "rib 3")]
    assert _one(deck, "*DATABASE_HISTORY_SOLID_ID").entries == [(300, "brain")]
    assert _one(deck, "*DATABASE_HISTORY_BEAM").ids == [400, 401]
    assert _one(deck, "*DATABASE_HISTORY_BEAM_ID").entries == [(400, "belt")]
    assert _one(deck, "*DATABASE_HISTORY_BEAM_SET").ids == [7]
    assert _one(deck, "*DATABASE_HISTORY_DISCRETE").ids == [500]
    assert _one(deck, "*DATABASE_HISTORY_DISCRETE_ID").entries == [(500, "ligament")]
    assert _one(deck, "*DATABASE_HISTORY_DISCRETE_SET").ids == [8, 9]


def test_beam_and_discrete_history_name_their_elements_and_sets() -> None:
    """Their ids are element ids (the _SET forms beam / discrete set ids), so a
    renumbering of those reaches them."""
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(_HISTORY_DECK)
    elements = ids.find_references(deck.keywords, ids.ELEMENT, [400, 401, 500])
    assert {(ref.keyword.name, tuple(ref.ids)) for ref in elements.references
            if "BEAM" in ref.keyword.name or "DISCRETE" in ref.keyword.name} == {
        ("*DATABASE_HISTORY_BEAM", (400, 401)), ("*DATABASE_HISTORY_BEAM_ID", (400,)),
        ("*DATABASE_HISTORY_DISCRETE", (500,)),
        ("*DATABASE_HISTORY_DISCRETE_ID", (500,))}
    beam_sets = ids.find_references(deck.keywords, ids.BEAM_SET, [7])
    assert [ref.keyword.name for ref in beam_sets.references] == [
        "*DATABASE_HISTORY_BEAM_SET"]
    discrete_sets = ids.find_references(deck.keywords, ids.DISCRETE_SET, [8, 9])
    assert [ref.keyword.name for ref in discrete_sets.references] == [
        "*DATABASE_HISTORY_DISCRETE_SET"]


def test_database_history_local_holds_the_coordinate_system() -> None:
    # Card 1c is ID, CID, REF, HFO -- the local system nodout is written in.
    deck = DynaParser.read_string(_HISTORY_DECK)
    assert _one(deck, "*DATABASE_HISTORY_NODE_LOCAL").entries == [(100, 5, 1, 0)]
    assert _one(deck, "*DATABASE_HISTORY_NODE_SET_LOCAL").entries == [(3, 5, 0, 0)]


def test_database_history_local_id_reads_a_pair_of_cards() -> None:
    # The ID option makes each node card 1c *plus* a lone A70 heading card.
    kw = DynaParser.read_string(_HISTORY_DECK).filter(
        "*DATABASE_HISTORY_NODE_LOCAL_ID")[0]
    assert kw.entries == [(101, 5, 2, 1, "left femur")]


def test_database_history_local_id_reads_several_pairs() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*DATABASE_HISTORY_NODE_LOCAL_ID\n"
        "       100         5         2         1\nleft femur\n"
        "$ a comment between the two cards of a pair is not a card\n"
        "       101         6         0         0\nright femur\n*END\n"
    )
    kw = _one(deck, "*DATABASE_HISTORY_NODE_LOCAL_ID")
    assert kw.entries == [(100, 5, 2, 1, "left femur"),
                          (101, 6, 0, 0, "right femur")]


def test_database_history_local_id_keeps_an_empty_heading_card() -> None:
    """A blank heading card must survive the write, or the pairing slips.

    The heading is a whole card, so an empty one is an empty *line*. Filtering
    blank lines out of the block the way the other layouts do would drop it and
    pair every following card 1c with the next record's heading -- shifting the
    headings by one and running an id parse into heading text.
    """
    from HBMToolbox.DynaParser.keywords.database import DatabaseHistoryNodeLocalId

    entries = [(100, 5, 2, 1, ""), (101, 6, 0, 0, "femur")]
    deck = DynaParser.Deck()
    deck.add(DynaParser.KeywordMarker("*KEYWORD", "*KEYWORD", []))
    deck.add(DatabaseHistoryNodeLocalId("*DATABASE_HISTORY_NODE_LOCAL_ID", entries))
    deck.add(DynaParser.EndMarker("*END", "*END", []))

    reread = DynaParser.read_string(deck.write_string())
    assert _one(reread, "*DATABASE_HISTORY_NODE_LOCAL_ID").entries == entries


def test_database_history_local_id_reads_a_headless_trailing_card() -> None:
    # An odd number of cards leaves the last node without its heading card. Keep
    # the node (with an empty heading) rather than dropping the id on the floor.
    src = ("*KEYWORD\n*DATABASE_HISTORY_NODE_LOCAL_ID\n"
           "       100         5         2         1\nfemur\n"
           "       101         6         0         0\n*END\n")
    deck = DynaParser.read_string(src)
    kw = _one(deck, "*DATABASE_HISTORY_NODE_LOCAL_ID")
    assert kw.entries == [(100, 5, 2, 1, "femur"), (101, 6, 0, 0, "")]
    # and the write stays readable: re-reading it gives the same records back
    assert DynaParser.read_string(deck.write_string()).filter(
        "*DATABASE_HISTORY_NODE_LOCAL_ID")[0].entries == kw.entries


def test_database_history_local_short_card_defaults_to_zero() -> None:
    # CID/REF/HFO left off the card read 0, and are written back explicitly.
    deck = DynaParser.read_string(
        "*KEYWORD\n*DATABASE_HISTORY_NODE_LOCAL\n       100\n*END\n")
    assert _one(deck, "*DATABASE_HISTORY_NODE_LOCAL").entries == [(100, 0, 0, 0)]
    assert deck.write_string() == (
        "*KEYWORD\n*DATABASE_HISTORY_NODE_LOCAL\n"
        "       100         0         0         0\n*END\n")


def test_find_history_node_id_also_searches_the_local_id_form() -> None:
    deck = DynaParser.read_string(_HISTORY_DECK)
    assert deck.find_history_node_id("left femur") == 101   # from _LOCAL_ID
    assert deck.find_history_node_id("head cg") == 100      # from _ID


def test_database_history_ids_are_remapped() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(_HISTORY_DECK)
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert report.complete                       # no history form is walked past
    # The entity id and the CID both move; REF/HFO are flags and stay put, and a
    # CID of 0 ("no local system") is not an id, so it stays 0 too.
    assert _one(deck, "*DATABASE_HISTORY_NODE").ids == [1100, 1101, 1102]
    assert _one(deck, "*DATABASE_HISTORY_NODE_LOCAL").entries == [(1100, 1005, 1, 0)]
    assert _one(deck, "*DATABASE_HISTORY_NODE_LOCAL_ID").entries == [
        (1101, 1005, 2, 1, "left femur")]
    assert _one(deck, "*DATABASE_HISTORY_NODE_SET_LOCAL").entries == [(1003, 1005, 0, 0)]


def test_database_history_node_set_local_pulls_its_set_along() -> None:
    # A set must be written under the card that names it, the _SET forms included.
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*DATABASE_HISTORY_NODE_SET_LOCAL\n         7         5         1         0\n"
        "*SET_NODE_LIST\n         7\n       100       101\n*END\n"
    )
    blocks = [line for line in deck.write_string().splitlines() if line.startswith("*")]
    assert blocks.index("*SET_NODE_LIST") == \
        blocks.index("*DATABASE_HISTORY_NODE_SET_LOCAL") + 1


def test_local_is_a_node_only_option() -> None:
    # The manual gives LOCAL to NODE alone: it picks a system for *nodal* output.
    # A *DATABASE_HISTORY_SHELL_LOCAL is not a keyword, so it stays unsupported
    # rather than being read as a shell list with three stray flag columns.
    deck = DynaParser.read_string(
        "*KEYWORD\n*DATABASE_HISTORY_SHELL_LOCAL\n       200         5\n*END\n")
    assert deck.unsupported_names == ["*DATABASE_HISTORY_SHELL_LOCAL"]


def _curves(*ids: int) -> str:
    return "".join(f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"
                   for i in ids)


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)

def test_database_binary_lcdt_and_psetid_are_references() -> None:
    from HBMToolbox.DynaParser.model import ids

    def build(keyword, lcdt, psetid) -> str:
        return ("*KEYWORD\n" + _curves(7) + "*SET_PART_LIST\n" + _card(4) + _card(1)
                + f"*DATABASE_BINARY_{keyword}\n" + _card(0.1, lcdt, 0, 0, psetid)
                + "*END\n")
    deck = DynaParser.read_string(build("D3PLOT", 7, 4))
    kw = deck.filter("*DATABASE_BINARY_D3PLOT")[0]
    deck.renumber_references("curve", 7, 70)
    deck.renumber_references("part_set", 4, 40)
    assert (kw["lcdt"], kw["psetid"]) == (70, 40)
    ids.remap_ids([kw], ids.offset(100), kinds=[ids.CURVE, ids.PART_SET])
    assert (kw["lcdt"], kw["psetid"]) == (170, 140)
    assert _missing(build("D3PLOT", 99, 0), "curve") == [99]
    assert _missing(build("D3PLOT", 0, 98), "part_set") == [98]
    assert _missing(build("D3PLOT", 0, 0), "curve") == []
    assert _missing(build("D3PLOT", 0, 0), "part_set") == []
    # INTFOR has LCDT, but PSETID is D3PART / D3PLOT only.
    assert _missing(build("INTFOR", 99, 0), "curve") == [99]
    assert _missing(build("INTFOR", 0, 98), "part_set") == []


# The OVTO load cases name their history nodes by parameter (``&N_ClL``): the
# HBM's node ids are set in the master deck. Read as ``int``, the file did not
# load at all.
_PARAMETER_HISTORY = (
    "*KEYWORD\n"
    "*PARAMETER\nIN_ClL          101\n"
    "*DATABASE_HISTORY_NODE_ID\n"
    " &N_ClL   Clavicle left\n"
    "       102Clavicle right\n"
    "*DATABASE_HISTORY_NODE\n"
    "       200    &N_ClL       201\n"
    "*END\n")


def test_a_parameter_history_id_reads_and_writes_as_written() -> None:
    from HBMToolbox.DynaParser.core.field import ParameterRef

    deck = DynaParser.read_string(_PARAMETER_HISTORY)
    entries = _one(deck, "*DATABASE_HISTORY_NODE_ID").entries
    assert entries == [(ParameterRef("N_ClL", "&N_ClL"), "Clavicle left"),
                       (102, "Clavicle right")]
    assert _one(deck, "*DATABASE_HISTORY_NODE").ids[1] == ParameterRef("N_ClL", "&N_ClL")
    again = DynaParser.read_string(deck.write_string())
    assert again.compare(deck)
    written = deck.write_string()
    assert "&N_ClL    Clavicle left" in written         # left-justified
    assert "       200&N_ClL           201" in written


def test_a_renumbering_moves_the_numbers_and_names_the_parameters() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(_PARAMETER_HISTORY)
    report = ids.remap_ids(deck.keywords, ids.offset(1000))
    assert _one(deck, "*DATABASE_HISTORY_NODE").ids[::2] == [1200, 1201]
    assert _one(deck, "*DATABASE_HISTORY_NODE_ID").entries[1] == (1102, "Clavicle right")
    assert str(_one(deck, "*DATABASE_HISTORY_NODE_ID").entries[0][0]) == "&N_ClL"
    assert not report.complete                      # the &N_ClL ids are a gap, named
    assert sum("&parameter" in s.why for s in report.skipped) == 2
