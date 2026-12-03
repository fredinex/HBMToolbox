"""``$`` comments written *after* a card's fields, not only on their own line.

LS-DYNA's own convention is a ``$`` in column one, and that is what marks a
comment *line*. Preprocessors (PRIMER, LS-PrePost) also annotate a card by
appending ``$ ...`` to its data line -- often with no space, which glues the
marker to the last value ("1$"). The reader has to cut those, or a deck that
every preprocessor reads happily fails to parse; text that is not a card --
titles, headings, include paths -- keeps its ``$``.
"""

from __future__ import annotations

import pytest
from HBMToolbox.DynaParser import read_string
from HBMToolbox.DynaParser.io import formats

BACKENDS = ["python", "rust"]


def _kw(deck, name):
    return next(k for k in deck.keywords if k.name == name)


def test_strip_comment_helper() -> None:
    assert formats.strip_comment("       1       2$ two ids") == "       1       2"
    assert formats.strip_comment("       1$") == "       1"
    assert formats.strip_comment("       1       2") == "       1       2"
    assert formats.split_tokens("   1   2 $ note") == ["1", "2"]
    assert formats.split_tokens("$ nothing but a comment") == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_bulk_table_row_with_a_trailing_comment(backend) -> None:
    deck = read_string(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             1.0             2.0$ hip node\n"
        "       2             3.0             4.0             5.0\n*END\n",
        backend=backend)
    node = _kw(deck, "*NODE")
    assert node.ids.tolist() == [1, 2]
    assert node.coordinates.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_comment_starting_inside_a_field(backend) -> None:
    # The comment begins in the middle of a column, so cutting per field is not
    # enough: everything after it must go, including the columns it spills into.
    deck = read_string("*KEYWORD\n*NODE\n       1             0.0$c\n*END\n",
                       backend=backend)
    assert _kw(deck, "*NODE").coordinates.tolist() == [[0.0, 0.0, 0.0]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_card_comment_containing_a_comma_is_not_free_format(backend) -> None:
    # A comma in the comment used to make the card look comma-separated.
    deck = read_string("*KEYWORD\n*PART\ntitle\n"
                       "         1         2         3$ pelvis, left\n*END\n",
                       backend=backend)
    part = _kw(deck, "*PART")
    assert (part.values["pid"], part.values["secid"], part.values["mid"]) == (1, 2, 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_free_format_row_with_a_trailing_comment(backend) -> None:
    deck = read_string("*KEYWORD\n*NODE\n1, 0.0, 1.0, 2.0 $ hip\n*END\n", backend=backend)
    assert _kw(deck, "*NODE").coordinates.tolist() == [[0.0, 1.0, 2.0]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_primer_assembly_with_comments_after_its_fields(backend) -> None:
    # The reported failure: "invalid literal for int() with base 10: '1$'".
    deck = read_string(
        "*KEYWORD\n*END\n"
        "*DUMMY_START\n         1AM50\n"
        "*ASSEMBLY\n"
        "         1Torso\n"
        "         1         0         1$ nsetp npart nchild\n"
        "        21$ the part set\n"
        "         2         0         0         0$ child row\n"
        "*DUMMY_END\n", backend=backend)
    asm = _kw(deck, "*ASSEMBLY")
    assert asm.label == 1
    assert asm.title == "Torso"
    assert asm.set_parts == [21]
    assert [c.child for c in asm.children] == [2]


@pytest.mark.parametrize("backend", BACKENDS)
def test_primer_cards_with_comments(backend) -> None:
    deck = read_string(
        "*KEYWORD\n*END\n"
        "*DUMMY_START\n         1AM50\n"
        "*UNITS\n        kg         m         s$ units\n"
        "*AXES\n        77$ csys\n"
        "*DYNA_POSITION\n       101       202$ neck, hip\n"
        "*H_POINT\n       1.0       2.0       3.0$ h-point\n"
        "*DUMMY_END\n", backend=backend)
    assert _kw(deck, "*UNITS").units == ("kg", "m", "s")
    assert _kw(deck, "*AXES").csys == 77
    assert _kw(deck, "*DYNA_POSITION").nodes == (101, 202)
    assert _kw(deck, "*H_POINT").coordinates == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_group_id_and_part_range_with_comments(backend) -> None:
    deck = read_string("*KEYWORD\n*END\n*GROUP\nlegs\n        12$ group id\n"
                       "PART 100:199$ the legs\n", backend=backend)
    group = _kw(deck, "*GROUP")
    assert group.gid == 12
    assert group.part_ranges == [(100, 199)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_titles_and_headings_keep_their_dollar(backend) -> None:
    deck = read_string("*KEYWORD\n*PART\ncost $ per unit\n"
                       "         1         1         1\n*END\n", backend=backend)
    assert _kw(deck, "*PART").title == "cost $ per unit"


@pytest.mark.parametrize("backend", BACKENDS)
def test_include_path_keeps_its_dollar(backend, tmp_path) -> None:
    child = tmp_path / "inc$dir"
    child.mkdir()
    (child / "mesh.k").write_text(
        "*KEYWORD\n*NODE\n       9             1.0             2.0             3.0\n*END\n")
    master = tmp_path / "master.k"
    master.write_text("*KEYWORD\n*INCLUDE\ninc$dir/mesh.k\n*END\n")

    from HBMToolbox.DynaParser import read
    deck = read(master, backend=backend)
    assert [f.filename for f in deck.includes] == ["master.k", "inc$dir/mesh.k"]
    assert _kw(deck, "*NODE").ids.tolist() == [9]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_commented_out_card_still_writes_without_the_comment(backend) -> None:
    # The comment is not preserved (it is not data); what matters is that the
    # values survive the round trip.
    deck = read_string("*KEYWORD\n*NODE\n"
                       "       1             0.0             1.0             2.0$ hip\n*END\n",
                       backend=backend)
    assert _kw(deck, "*NODE").write()[1].rstrip() == (
        "       1             0.0             1.0             2.0")
