"""The writer reorders supported keywords into the canonical export order."""

from __future__ import annotations

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.registry import export_rank


def test_reorders_to_canonical_order() -> None:
    # Scrambled input order; *KEYWORD must come first and *END last on export.
    # (An *END first would end the file: what follows it is not read.)
    out = DynaParser.read_string("*TITLE\nmodel\n*KEYWORD\n").write_string()
    assert out == "*KEYWORD\n*TITLE\nmodel\n"


def test_unknown_keyword_ranks_before_end() -> None:
    assert export_rank("*FOO_UNKNOWN") < export_rank("*END")
    assert export_rank("*KEYWORD") < export_rank("*FOO_UNKNOWN")


def test_define_curve_function_after_define_curve() -> None:
    assert export_rank("*DEFINE_CURVE_FUNCTION") > export_rank("*DEFINE_CURVE")


def test_single_keyword_and_end_when_includes_merge_markers(tmp_path) -> None:
    # Flattening files that each carried their own markers must not stack them.
    (tmp_path / "a.k").write_text("*KEYWORD\n*END\n")
    (tmp_path / "main.k").write_text(
        "*KEYWORD LONG=Y\n*TITLE\nmodel\n*INCLUDE\na.k\n*END\n")
    out = DynaParser.read(tmp_path / "main.k").write_string()
    assert out.count("*KEYWORD") == 1
    assert out.count("*END") == 1
    assert "LONG=Y" in out  # the master's *KEYWORD (with options) is the one kept
    assert out.startswith("*KEYWORD")
    assert out.rstrip().endswith("*END")


def test_section_comments_are_opt_in() -> None:
    src = "*KEYWORD\n*PART\nmy part\n         1         2         3\n*END\n"
    deck = DynaParser.read_string(src)
    # default: no banners
    assert "$ parts" not in deck.write_string()
    # opt-in: a $ banner introduces the parts section
    out = deck.write_string(section_comments=True)
    assert "$ parts" in out
    rule = "$" + "*" * 70
    # banner is an empty $ line, the rule, the title, the rule, an empty $ line
    assert f"$\n{rule}\n$ parts\n{rule}\n$\n" in out
    # markers (*KEYWORD/*END) do not get a banner
    assert out.startswith("*KEYWORD")


def test_part_color_comment_roundtrips() -> None:
    src = ("*KEYWORD\n*PART\n$PR_PART_COL 1 78045570\n"
           "my part\n         1         2         3\n*END\n")
    deck = DynaParser.read_string(src)
    (part,) = deck.filter("*PART")
    assert part.color == "78045570"   # kept as a raw token
    out = deck.write_string()
    assert "$PR_PART_COL 1 78045570" in out
    # idempotent: re-reading keeps the colour
    assert DynaParser.read_string(out).filter("*PART")[0].color == "78045570"


def test_part_color_hex_code_roundtrips() -> None:
    # LS-PrePost writes the colour code in hex (letters allowed); it must survive.
    src = ("*KEYWORD\n*PART\n$PR_PART_COL 10000000 7dddd570\n"
           "part 1\n  10000000         1         1\n*END\n")
    deck = DynaParser.read_string(src)
    assert deck.filter("*PART")[0].color == "7dddd570"
    assert "$PR_PART_COL 10000000 7dddd570" in deck.write_string()


def test_part_color_anywhere_no_duplication() -> None:
    # colour comments may sit anywhere (here: before one part, after another);
    # each is captured by pid and re-emitted exactly once after its *PART.
    src = ("*KEYWORD\n"
           "$PR_PART_COL 1 111\n"
           "*PART\np1\n         1         1         1\n"
           "*PART\np2\n         2         1         1\n"
           "$PR_PART_COL 2 222\n"
           "*END\n")
    out = DynaParser.read_string(src).write_string()
    assert out.count("$PR_PART_COL 1 111") == 1
    assert out.count("$PR_PART_COL 2 222") == 1
    # the colour line sits right after its *PART keyword
    assert "*PART\n$PR_PART_COL 1 111\np1\n" in out
    assert "*PART\n$PR_PART_COL 2 222\np2\n" in out


def _row(*vals) -> str:
    return "".join(str(v).rjust(10) for v in vals)


def test_each_material_gets_its_own_keyword_header() -> None:
    # LS-DYNA needs a separate *MAT_* line per material; they must not be merged.
    deck = "\n".join([
        "*KEYWORD",
        "*MAT_ELASTIC", _row(1, 7.8e-9, 210000.0, 0.3),
        "*MAT_ELASTIC", _row(2, 2.7e-9, 70000.0, 0.33),
        "*END", "",
    ])
    out = DynaParser.read_string(deck).write_string()
    assert out.count("*MAT_ELASTIC") == 2


def test_each_part_gets_its_own_keyword_header() -> None:
    deck = "\n".join([
        "*KEYWORD",
        "*PART", "part one", _row(1, 1, 1),
        "*PART", "part two", _row(2, 1, 2),
        "*END", "",
    ])
    out = DynaParser.read_string(deck).write_string()
    assert out.count("*PART") == 2
    # both headings preserved, one per part
    assert "part one" in out and "part two" in out


def test_history_set_referenced_set_written_under_card() -> None:
    # A *SET_SHELL referenced by *DATABASE_HISTORY_SHELL_SET is relocated to sit
    # directly under that card (not left in the far-off set section).
    src = ("*KEYWORD\n"
           "*DATABASE_HISTORY_SHELL_SET\n       700\n"
           "*SET_SHELL_LIST_TITLE\nshells\n       700\n       100       101\n"
           "*SET_PART_LIST_TITLE\nunrelated\n       999\n        10\n"
           "*END\n")
    out = DynaParser.read_string(src).write_string()
    lines = out.splitlines()
    assert lines[lines.index("*DATABASE_HISTORY_SHELL_SET") + 2] == "*SET_SHELL_LIST_TITLE"
    # the set appears exactly once (moved, not duplicated)
    assert out.count("*SET_SHELL_LIST_TITLE") == 1
    # the unrelated part set stays in the set section
    assert "*SET_PART_LIST_TITLE" in out


def test_cross_section_set_references_written_under_card() -> None:
    # *DATABASE_CROSS_SECTION_SET_ID names a node set (nsid) and a solid set
    # (hsid); both are relocated under the card, in field order (nsid, hsid).
    src = ("*KEYWORD\n"
           "*DATABASE_CROSS_SECTION_SET_ID\n         5 mid\n"
           "       900       800         0         0         0         0\n"
           "*SET_SOLID_LIST_TITLE\nsolids\n       800\n       200\n"
           "*SET_NODE_LIST_TITLE\nnodes\n       900\n         1         2\n"
           "*END\n")
    out = DynaParser.read_string(src).write_string()
    lines = out.splitlines()
    card = lines.index("*DATABASE_CROSS_SECTION_SET_ID")
    # the two body lines are followed by the node set, then the solid set
    assert lines[card + 3] == "*SET_NODE_LIST_TITLE"
    node_end = lines.index("*SET_NODE_LIST_TITLE")
    assert "*SET_SOLID_LIST_TITLE" in lines[node_end:node_end + 6]
    assert out.count("*SET_NODE_LIST_TITLE") == 1
    assert out.count("*SET_SOLID_LIST_TITLE") == 1


def test_referenced_set_shared_only_relocated_once() -> None:
    # A set named by two referrers can be defined only once -> it is placed under
    # the first referrer (in export order), and not duplicated.
    src = ("*KEYWORD\n"
           "*DATABASE_HISTORY_SHELL_SET\n       700\n"
           "*DATABASE_CROSS_SECTION_SET_ID\n         5 x\n"
           "         0         0         0       700         0         0\n"
           "*SET_SHELL_LIST_TITLE\nshells\n       700\n       100\n"
           "*END\n")
    out = DynaParser.read_string(src).write_string()
    assert out.count("*SET_SHELL_LIST_TITLE") == 1
    lines = out.splitlines()
    # under the history card (the first referrer in canonical order)
    assert lines[lines.index("*DATABASE_HISTORY_SHELL_SET") + 2] == "*SET_SHELL_LIST_TITLE"


def test_a_definition_with_a_blank_card_keeps_its_own_keyword_line() -> None:
    """The reader skips blank lines: merged under one *SECTION_SHELL, a section
    without its thickness card would take the next one's id card for it."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*SECTION_SHELL\n         1         2\n"
        "*SECTION_SHELL\n         2         2\n       0.1       0.2       0.3       0.4\n"
        "*SECTION_SHELL\n         3         2\n       0.5       0.5       0.5       0.5\n*END\n")
    out = deck.write_string()
    assert out.count("*SECTION_SHELL") == 2              # 2 and 3 still share one
    again = DynaParser.read_string(out)
    assert sorted((kw.secid, kw.values.get("t1")) for kw in again.keywords
                  if kw.name == "*SECTION_SHELL") == [(1, None), (2, 0.1), (3, 0.5)]
