"""The raw-text keyword index (DynaParser.textindex)."""

from HBMToolbox.DynaParser.textindex import BlockLabel, block_label, keyword_index, label_blocks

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
    assert block_label(block, max_bytes=50) == BlockLabel(rows=11)


def test_a_table_keyword_names_its_id() -> None:
    # *DEFINE_TABLE keeps its values as a list, not a dict
    block = (b"*DEFINE_TABLE\n"
             b"       700\n"
             b"                 0.0\n"
             b"                 1.0\n")
    label = block_label(block)
    assert label.error is None
    assert label.entries == ((700, None),)
