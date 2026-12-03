"""HBMToolbox.DynaParser.lint -- stray blank-line detection."""

from __future__ import annotations

from HBMToolbox.DynaParser import find_stray_empty_lines


def test_flags_blank_inside_a_node_list() -> None:
    text = (
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "\n"                                          # line 5: stray blank
        "       3             2.0             0.0             0.0\n"
        "       4             3.0             0.0             0.0\n"
        "*END\n"
    )
    (stray,) = find_stray_empty_lines(text, filename="m.k")
    assert stray.filename == "m.k"
    assert stray.lineno == 5
    assert stray.keyword == "*NODE"
    assert stray.ignored == 2                         # nodes 3 and 4 dropped
    assert "*NODE" in str(stray)


def test_flags_element_and_set_and_curve_lists() -> None:
    for keyword, body_before, body_after in (
        ("*ELEMENT_SHELL", "       1       5       1       2       3       4",
         "       2       5       3       4       5       6"),
        ("*SET_NODE_LIST", "         1\n         5         6",
         "         7         8"),
        ("*DEFINE_CURVE", "         1\n             0.0             0.0",
         "             1.0             1.0"),
    ):
        text = f"*KEYWORD\n{keyword}\n{body_before}\n\n{body_after}\n*END\n"
        found = find_stray_empty_lines(text)
        assert len(found) == 1 and found[0].keyword == keyword, keyword


def test_blank_card_in_a_fixed_card_keyword_is_not_flagged() -> None:
    # a blank card inside a card keyword means "use the defaults" -- legitimate
    text = (
        "*KEYWORD\n*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
        "         1  7.85E-9    210000       0.3\n"
        "\n"                                          # blank card = defaults
        "       100\n"
        "*END\n"
    )
    assert find_stray_empty_lines(text) == []


def test_trailing_blank_before_next_keyword_is_not_flagged() -> None:
    # nothing but the next keyword follows the blank -> no record is lost
    text = (
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "\n"
        "*END\n"
    )
    assert find_stray_empty_lines(text) == []


def test_blank_followed_only_by_comment_is_not_flagged() -> None:
    text = (
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "\n"
        "$ only a comment after the blank\n"
        "*END\n"
    )
    assert find_stray_empty_lines(text) == []


def test_blank_in_preamble_is_not_flagged() -> None:
    text = (
        "header comment\n"
        "\n"                                          # before the first keyword
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "*END\n"
    )
    assert find_stray_empty_lines(text) == []


def test_one_finding_per_block_even_with_several_blanks() -> None:
    # LS-DYNA stops at the first blank, so only that one is reported
    text = (
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "\n"
        "       2             1.0             0.0             0.0\n"
        "\n"
        "       3             2.0             0.0             0.0\n"
        "*END\n"
    )
    (stray,) = find_stray_empty_lines(text)
    assert stray.lineno == 4 and stray.ignored == 2      # first blank; nodes 2 and 3
