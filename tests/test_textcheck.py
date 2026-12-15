"""textcheck: block_problems, keyword_template, keyword_names."""

from __future__ import annotations

import pytest
from HBMToolbox.DynaParser.textcheck import (
    BULK_BYTES,
    block_problems,
    id_problems,
    keyword_names,
    keyword_template,
)
from HBMToolbox.DynaParser.textindex import _parse_block, block_fields

MAT = b"*MAT_ELASTIC\n         1  7.8e-06       210       0.3\n"


def _one(block, **kw):
    found = block_problems(block, **kw)
    assert len(found) == 1, found
    return found[0]


def test_clean_block_has_no_problems():
    assert block_problems(MAT) == []
    assert block_problems(b"*PART\nfemur\n         1         1         1\n") == []
    assert block_problems(b"*MAT_ELASTIC\n$#  comment\n         1,7.8e-06,210,0.3\n") == []


def test_unknown_keyword_is_a_warning():
    p = _one(b"*FOO_BAR\n         1\n")
    assert (p.line, p.column, p.width, p.severity) == (0, 0, 8, "warning")
    assert "FOO_BAR" in p.message


def test_text_in_a_number_field():
    p = _one(b"*MAT_ELASTIC\n         1  7.8e-06       abc       0.3\n")
    assert (p.line, p.column, p.width, p.severity) == (1, 26, 3, "error")


def test_real_in_an_integer_field_is_a_warning():
    p = _one(b"*PART\nx\n      1.5         1         1\n")
    assert (p.line, p.column, p.width, p.severity) == (2, 6, 3, "warning")


def test_value_across_a_field_boundary():
    p = _one(b"*MAT_ELASTIC\n         1-7.737452E-05       210       0.3\n")
    assert (p.line, p.severity) == (1, "error") and "boundary" in p.message
    assert p.column == 9


def test_full_width_neighbours_are_not_a_boundary_problem():
    block = b"*ELEMENT_SHELL\n 7547091 754709085002975 7549097 7549094\n"
    assert block_problems(block) == []


def test_too_many_values_and_two_in_a_field():
    p = _one(MAT.rstrip() + b"       0.3       0.3       0.3       0.3       0.3\n")
    assert p.severity == "warning" and p.column >= 80
    p = _one(b"*PART\nx\n   1    2         1         1\n")
    assert "more than one" in p.message


def test_blank_line_in_a_list():
    p = _one(b"*SET_PART_LIST\n         1\n         1         2\n\n         3\n")
    assert (p.line, p.severity) == (3, "error") and "blank" in p.message
    assert block_problems(b"*PART\n\n\n") == []     # blank cards of a fixed keyword are fine


def test_unreadable_block_names_its_line():
    p = _one(b"*NODE\n       1             0.0             0.0             0.0\n"
             b"       2             0.0   xx             0.0\n")
    assert p.severity == "error" and p.line == 2


def test_undefined_parameter():
    block = b"*MAT_ELASTIC\n         1  7.8e-06        &e       0.3\n"
    assert block_problems(block) == []
    assert block_problems(block, parameters={"e"}) == []
    p = _one(block, parameters={"other"})
    assert (p.line, p.column) == (1, 27) and "'e'" in p.message


def test_free_format_checked_by_value():
    p = _one(b"*MAT_ELASTIC\n1,7.8e-06,abc,0.3\n")
    assert (p.line, p.column) == (1, 10)


def test_long_format():
    row = "".join(f"{v:>20}" for v in ("1", "7.8e-06", "210", "0.3"))
    assert block_problems(f"*MAT_ELASTIC\n{row}\n".encode(), long=True) == []


def test_speed_of_a_small_block():
    import time
    block = MAT * 1
    block_problems(block)
    t = time.perf_counter()
    for _ in range(50):
        block_problems(block)
    assert (time.perf_counter() - t) / 50 < 0.002


def _nodes(n, bad_row=None, blank_row=None):
    rows = []
    for i in range(1, n + 1):
        row = f"{i:8d}{i * 0.5:16.5f}{i * 0.25:16.5f}{1.0:16.5f}"
        if i == bad_row:
            row = row[:10] + "x" + row[11:]
        rows.append(row)
        if i == blank_row:
            rows.append("")
    return ("*NODE\n" + "\n".join(rows) + "\n").encode()


def test_bulk_block_clean_and_with_problems():
    block = _nodes(6000)
    assert len(block) > BULK_BYTES
    assert block_problems(block) == []
    p = _one(_nodes(6000, bad_row=3000))
    assert p.line == 3000 and p.severity == "error"
    p = _one(_nodes(6000, blank_row=10))
    assert p.line == 11 and "blank" in p.message
    crlf = block.replace(b"\n", b"\r\n")
    assert block_problems(crlf) == []


def test_bulk_matches_the_small_path():
    small = _nodes(50, bad_row=7)
    big = _nodes(6000, bad_row=7)
    assert [p.line for p in block_problems(small)] == [p.line for p in block_problems(big)]


def test_problem_limit():
    lines = _nodes(6000).split(b"\n")
    for k in range(100, 6000, 500):
        lines[k] = lines[k][:10] + b"x" + lines[k][11:]
    block = b"\n".join(lines)
    assert len(block_problems(block)) == 12
    assert len(block_problems(block, max_problems=5)) == 5


def test_template_basics():
    text = keyword_template("*MAT_ELASTIC", ident=7).decode().split("\n")
    assert text[0] == "*MAT_ELASTIC" and text[1].startswith("$#") and "mid" in text[1]
    assert text[2].split()[0] == "7"
    part = keyword_template("*PART").decode().split("\n")
    assert part[1].startswith("$#") and part[1].endswith("title") and part[2] == ""
    assert keyword_template("*PART", ident=3).decode().split("\n")[4].strip() == "3"
    assert keyword_template("*SET_PART_LIST", ident=9).decode().split("\n")[2].strip() == "9"
    with pytest.raises(ValueError):
        keyword_template("*NO_SUCH_KEYWORD")


def test_template_long():
    block = keyword_template("*MAT_ELASTIC", long=True, ident=7)
    assert block_problems(block, long=True) == []
    assert any(len(line) > 80 for line in block.decode().split("\n"))


def test_names():
    names = dict(keyword_names())
    for name in ("*SET_PART_LIST", "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID", "*PART",
                 "*MAT_ELASTIC", "*MAT_ELASTIC_TITLE", "*DEFINE_CURVE"):
        assert name in names
    assert names["*MAT_ELASTIC"]
    assert list(names) == sorted(names)


def test_every_template_reads_back_without_problems():
    for name, _ in keyword_names():
        block = keyword_template(name, ident=12)
        assert block_problems(block) == [], name
        _parse_block(block)
        assert block_fields(block) is not None


def test_id_problems():
    defined = {"material": {1}, "section": {1, 5}, "part": set(), "curve": set()}
    block = b"*PART\nx\n         1         5         9\n"
    p = id_problems(block, defined)
    assert [(q.line, q.column, q.width, q.severity) for q in p] == [(2, 29, 1, "warning")]
    assert "material 9" in p[0].message
    assert id_problems(block, {**defined, "material": {9}}) == []
    # a curve of a material may carry a sign; zero and parameters are no ids
    mat = b"*MAT_ELASTIC\n         1       0.0       0.0       0.0\n"
    assert id_problems(mat, defined) == []
    # E may be a number or -LCID: only the negative value names a curve
    e = b"*MAT_ELASTIC\n         1   7.8e-06       210       0.3\n"
    assert id_problems(e, defined) == []
    assert id_problems(b"*PART\nx\n         1        &s         0\n", defined) == []


def test_an_include_block_is_not_read():
    assert block_problems(b"*INCLUDE\nno/such/file.k\n") == []


def _thickness_block(n: int) -> bytes:
    rows = []
    for i in range(1, n + 1):
        rows.append(b"%8d%8d%8d%8d%8d%8d" % (i, 1, i, i + 1, i + 2, i + 3))
        rows.append(b"%16.4f%16.4f%16.4f%16.4f%16.4f" % (0.5, 0.5, 0.5, 0.5, 0.0))
    return b"*ELEMENT_SHELL_THICKNESS\n" + b"\n".join(rows) + b"\n"


def test_a_long_list_of_two_card_records_is_checked_by_column() -> None:
    block = _thickness_block(5000)
    assert len(block) > BULK_BYTES
    assert block_problems(block) == []                # no record cut at a chunk end
    lines = block.split(b"\n")
    lines[4001] = lines[4001][:20] + b"x" + lines[4001][21:]          # a thickness card
    found = block_problems(b"\n".join(lines))
    assert [(p.line, p.severity) for p in found] == [(4001, "error")]
    short = b"\n".join(block.split(b"\n")[:-2]) + b"\n"           # the last thickness card lost
    assert [p.message for p in block_problems(short)] == ["the last record has 1 of its 2 cards"]


def test_a_block_parsed_alone_does_not_log_its_includes(caplog) -> None:
    import logging

    from HBMToolbox.DynaParser.textindex import block_label
    with caplog.at_level(logging.INFO):
        block_label(b"*INCLUDE\nsub/missing.k\n")
        block_problems(b"*INCLUDE\nsub/missing.k\n")
    assert not [r for r in caplog.records if "could not be found" in r.getMessage()]


def test_keyword_descriptions_do_not_begin_with_a_comma():
    from HBMToolbox.DynaParser.textcheck import keyword_names

    names = dict(keyword_names())
    assert not [n for n, d in names.items() if d.startswith((",", ";", ":"))]
    assert names["*MAT_ELASTIC"].startswith("with the _FLUID option")
