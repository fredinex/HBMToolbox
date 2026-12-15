"""The raw-text keyword index (DynaParser.textindex)."""

from HBMToolbox.DynaParser.textindex import (
    BlockLabel,
    align_card,
    block_fields,
    block_label,
    field_at,
    find_references,
    header_line,
    keyword_index,
    label_blocks,
)

DECK = (b"$ a header comment\n"
        b"*KEYWORD\n"
        b"*PARAMETER\n"
        b"Rmat           7.0\n"
        b"*PART\n"
        b"Femur left\n"
        b"      1000         1         1\n"
        b"Femur right\n"
        b"      1001         1         1\n"
        b"*MAT_ELASTIC_TITLE\n"
        b"steel\n"
        b"&mat           7.8-9     210.0       0.3\n"
        b"*NODE\n"
        b"$#   nid               x               y               z\n"
        b"       1             0.0             0.0             0.0\n"
        b"       2             1.0             0.0             0.0\n"
        b"*SECTION_SHELL\n"
        b"         5         2\n"
        b"       1.0       1.0       1.0       1.0\n"
        b"*MAT_ELASTIC\n"
        b"         x  garbage\n"
        b"*END\n")


def test_the_index_finds_every_keyword_line() -> None:
    index = keyword_index(DECK)
    assert index.names == ["*KEYWORD", "*PARAMETER", "*PART", "*MAT_ELASTIC_TITLE",
                           "*NODE", "*SECTION_SHELL", "*MAT_ELASTIC", "*END"]
    lines = DECK.split(b"\n")
    for i, line in enumerate(index.lines.tolist()):
        assert lines[line].startswith(b"*")
        assert DECK[index.offsets[i]:].startswith(lines[line])
    assert index.at_line(0) == -1                   # the comment before *KEYWORD
    assert index.at_line(7) == 2                    # inside the *PART block
    assert index.block(DECK, 7) == b"*END\n"
    assert index.span(0) == (19, 28)


def test_crlf_and_an_unterminated_last_line() -> None:
    text = DECK.replace(b"\n", b"\r\n").rstrip(b"\r\n")
    index = keyword_index(text)
    assert index.names == keyword_index(DECK).names
    assert index.lines.tolist() == keyword_index(DECK).lines.tolist()
    assert index.block(text, len(index) - 1) == b"*END"


def test_no_keyword_at_all() -> None:
    index = keyword_index(b"$ just a comment\n")
    assert len(index) == 0 and index.at_line(5) == -1


def test_labels_name_what_each_block_defines() -> None:
    index = keyword_index(DECK)
    labels = dict(label_blocks(DECK, index))
    assert labels[0] == BlockLabel()                            # *KEYWORD
    assert labels[2].entries == ((1000, "Femur left"), (1001, "Femur right"))
    assert labels[3].entries == (("&mat", "steel"),)            # a parameter as written
    assert labels[4].entries == () and labels[4].rows == 2      # a list: counted only
    assert labels[5].entries == ((5, None),)
    assert labels[7] == BlockLabel()                            # *END


def test_a_broken_block_reports_instead_of_raising() -> None:
    label = block_label(keyword_index(DECK).block(DECK, 6))
    assert label.entries == ()
    assert label.error


def test_a_large_block_is_only_counted() -> None:
    block = b"*SET_NODE_LIST\n       100\n" + b"         1         2\n" * 10
    assert block_label(block).entries == ((100, None),)
    assert block_label(block, max_bytes=50).entries == ((100, None),)   # not a mesh list
    nodes = b"*NODE\n" + b"       1       0.0       0.0       0.0\n" * 10
    assert block_label(nodes, max_bytes=50) == BlockLabel(rows=10)
    sections = b"*SECTION_BEAM\n" + b"".join(
        b"%10d         3\n     210.0\n" % i for i in range(1, 3001))
    assert len(sections) > 64 * 1024
    assert len(block_label(sections).entries) == 3000


def test_a_table_keyword_names_its_id() -> None:
    # *DEFINE_TABLE keeps its values as a list, not a dict
    block = (b"*DEFINE_TABLE\n"
             b"       700\n"
             b"                 0.0\n"
             b"                 1.0\n")
    label = block_label(block)
    assert label.error is None
    assert label.entries == ((700, None),)


def test_labels_say_what_kind_of_id_a_block_defines() -> None:
    index = keyword_index(DECK)
    labels = dict(label_blocks(DECK, index))
    assert labels[2].kind == "part" and labels[3].kind == "material"
    assert labels[4].kind is None                               # *NODE: a list


def test_fields_of_a_material_and_a_part() -> None:
    block = keyword_index(DECK).block(DECK, 2)                  # *PART, two parts
    fields = block_fields(block)
    assert 1 not in fields and 3 not in fields                  # the title lines
    names = [f.name for f in fields[2]]
    assert names[:4] == ["pid", "secid", "mid", "eosid"]
    assert fields[4][0].card == 4 and fields[2][0].card == 2
    mid = field_at(block, 4, 25)
    assert (mid.name, mid.ref, mid.defines) == ("mid", "material", False)
    assert (mid.start, mid.width) == (20, 10)
    assert field_at(block, 2, 3).defines                        # the part's own id
    assert field_at(block, 2, 95) is None                       # past the card
    assert field_at(block, 0, 0) is None                        # the keyword line


def test_set_members_name_what_the_set_holds() -> None:
    block = (b"*SET_NODE_LIST\n"
             b"        77\n"
             b"         9         3         5\n"
             b"$ a comment between\n"
             b"         4\n")
    fields = block_fields(block)
    sid = field_at(block, 1, 5, fields=fields)
    assert (sid.name, sid.ref, sid.defines) == ("sid", "node_set", True)
    member = field_at(block, 2, 15, fields=fields)
    assert (member.name, member.ref, member.defines) == ("id2", "node", False)
    assert field_at(block, 3, 2, fields=fields) is None        # the comment
    assert field_at(block, 4, 5, fields=fields).name == "id1"


def test_a_list_past_the_lines_read_keeps_its_pattern() -> None:
    # two cards per element: the pattern goes on past the lines read
    element = (b"       1       1       1       2       3       4\n"
               b"             1.0             1.0             1.0             1.0\n")
    block = b"*ELEMENT_SHELL_THICKNESS\n" + element * 50
    fields = block_fields(block, max_rows=6)
    assert max(fields) == 6
    assert field_at(block, 99, 20, fields=fields).name == "n1"       # an element line
    assert field_at(block, 100, 20, fields=fields).name == "thic2"   # a thickness line
    assert field_at(block, 100, 20, fields=fields).card == 100
    nodes = b"*NODE\n" + b"       1             0.0             0.0             0.0\n" * 30
    x = field_at(nodes, 25, 20)
    assert (x.name, x.start, x.width, x.card) == ("x", 8, 16, 25)


def test_free_format_and_long_format() -> None:
    free = b"*MAT_ELASTIC\n1,7.8e-9,210.0,0.3\n"
    assert field_at(free, 1, 10).name == "e"                    # the third value
    assert field_at(free, 1, 0).name == "mid"
    long = (b"*MAT_ELASTIC\n"
            b"                   1              7.8e-9               210.0\n")
    e = field_at(long, 1, 45, long=True)
    assert (e.name, e.start, e.width) == ("e", 40, 20)


def test_a_contact_id_card_and_a_broken_block() -> None:
    block = (b"*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n"
             b"        12 skin contact\n"
             b"         5         0         2\n"
             b"\n\n")
    assert field_at(block, 1, 4).name == "cid"
    assert field_at(block, 2, 4).name == "surfa"
    assert block_fields(b"*MAT_ELASTIC\n         x  garbage\n") == {}


def test_a_header_line_names_the_columns() -> None:
    fields = block_fields(b"*NODE\n       1             0.0             0.0             0.0\n")
    # TC and RC are written only when set, so the card shows four columns
    assert header_line(fields[1]) == "$#   nid               x               y               z"


def test_align_card_puts_values_into_their_columns() -> None:
    fields = block_fields(b"*PART\nx\n         1         2         3\n")[2]
    # out of place, a parameter, free format
    assert align_card(b"  10  2 &mat", fields) == (
        b"        10         2&mat", [])
    assert align_card(b"10,2,3", fields)[0] == b"        10         2         3"
    line, problems = align_card(b"10,2,3,0,0,0,0,0,99", fields)
    assert problems == ["values past the last field: 99"]
    assert line.endswith(b" 99")
    # already aligned: unchanged
    aligned = b"        10         2         3"
    assert align_card(aligned, fields) == (aligned, [])


def test_find_references_by_kind_and_sign() -> None:
    text = (b"*KEYWORD\n"
            b"*PART\nskin\n        10         2         7\n"
            b"*MAT_MUSCLE\n         7       1.0       1.0       1.0      0.55\n"
            b"       0.0       1.0       -12        12\n"
            b"*ELEMENT_SHELL\n"
            b"       1      10       1       2       3       4\n"
            b"       2      10      10      11      12      13\n"
            b"*SET_PART_LIST\n         5\n         3        10\n"
            b"*END\n")
    index = keyword_index(text)
    parts, cut = find_references(text, index, "part", 10)
    where = [(r.line, r.field.keyword, r.field.name) for r in parts]
    assert where == [(8, "*ELEMENT_SHELL", "pid"), (9, "*ELEMENT_SHELL", "pid"),
                     (12, "*SET_PART_LIST", "id2")]
    assert not cut
    nodes = [(r.line, r.field.name) for r in find_references(text, index, "node", 10)[0]]
    assert nodes == [(9, "n1")]                     # not the PIDs, not the part itself
    curves = find_references(text, index, "curve", 12)[0]
    assert [(r.line, r.field.name, r.field.ref_sign) for r in curves] == [(6, "svs", "negative")]
    assert find_references(text, index, "part", 10, limit=2)[1]       # cut short


def test_block_fields_kept_per_head_and_given_as_a_copy():
    block = b"*MAT_ELASTIC\n         1    7.8e-9     210.0       0.3\n"
    first = block_fields(block)
    first[1] = ()                                   # the caller's copy only
    again = block_fields(block)
    assert [f.name for f in again[1]][:2] == ["mid", "ro"]
    # the same card under a comment line stands one line lower
    commented = b"*MAT_ELASTIC\n$ mid\n         1    7.8e-9     210.0       0.3\n"
    assert sorted(block_fields(commented)) == [2]


def test_rows_past_the_read_ones_count_their_cards_on():
    rows = b"".join(b"%8d%8d%8d%8d%8d%8d\n" % (k, 1, k, k + 1, k + 2, k + 3)
                    for k in range(1, 30))
    block = b"*ELEMENT_SHELL\n" + rows
    info = field_at(block, 25, 0)
    assert (info.name, info.card) == ("eid", 25)
    assert field_at(block, 25, 0) == info           # made alike each time
