"""Parameter table aggregation, resolution, and reference handling."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.field import Field
from HBMToolbox.DynaParser.params.expression import ExpressionError


def _deck() -> DynaParser.Deck:
    return DynaParser.read_string(
        "*KEYWORD\n"
        "*PARAMETER\n"
        "Rrho         7.85e-9\n"
        "Inip               5\n"
        "*PARAMETER_EXPRESSION\n"
        "Rrho2        rho*2.0\n"
        "*END\n"
    )


def test_parameter_resolution() -> None:
    params = _deck().parameters
    assert params.resolve("rho") == pytest.approx(7.85e-9)
    assert params.resolve("nip") == 5
    assert isinstance(params.resolve("nip"), int)
    assert params.resolve("rho2") == pytest.approx(1.57e-8)


def test_resolve_reference_against_deck() -> None:
    deck = _deck()
    ref = Field("rho", float).parse("&rho")
    assert deck.resolve(ref) == pytest.approx(7.85e-9)
    # A plain value passes through unchanged.
    assert deck.resolve(2.5) == 2.5


def test_expression_accepts_ampersand_sigil() -> None:
    # An expression may reference another parameter with the &name sigil, just
    # as a card field does; it resolves the same as the bare name.
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PARAMETER\n"
        "Ibase            100\n"
        "*PARAMETER_EXPRESSION\n"
        "Icrvid    &base + 200\n"
        "*END\n"
    )
    assert deck.parameters.resolve("crvid") == 300
    assert isinstance(deck.parameters.resolve("crvid"), int)


def test_cyclic_parameters_raise() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*PARAMETER_EXPRESSION\n"
        "Ra           b+1\n"
        "Rb           a+1\n"
        "*END\n"
    )
    with pytest.raises(ExpressionError):
        deck.parameters.resolve("a")


def test_set_parameter_updates_existing_case_insensitively() -> None:
    deck = _deck()
    kw = deck.set_parameter("RHO", 2.7e-9)            # matches 'rho' regardless of case
    assert kw.name == "*PARAMETER"
    assert deck.parameters.resolve("rho") == pytest.approx(2.7e-9)
    # The type flag of the matched entry is kept when ptype is not given.
    entry = next(e for e in kw.entries if e.name == "rho")
    assert entry.ptype == "R"
    # No new entry was appended (2 literal + 1 expression, unchanged).
    assert sum(len(k.entries) for k in deck.filter("*PARAMETER")) == 3


def test_set_parameter_creates_and_infers_type() -> None:
    deck = _deck()
    deck.set_parameter("young", 210000.0)             # float -> R
    deck.set_parameter("count", 5)                    # int   -> I
    deck.set_parameter("mat", "steel")                # str   -> C
    assert deck.parameters.resolve("young") == pytest.approx(210000.0)
    assert deck.parameters.resolve("count") == 5
    assert isinstance(deck.parameters.resolve("count"), int)
    assert deck.parameters.resolve("mat") == "steel"


def test_set_parameter_explicit_type_and_no_create() -> None:
    deck = _deck()
    deck.set_parameter("flag", 1, "R")                # explicit real, not int
    assert isinstance(deck.parameters.resolve("flag"), float)
    # An undefined name with create=False leaves the deck untouched.
    assert deck.set_parameter("missing", 1, create=False) is None
    assert "missing" not in deck.parameters


def test_set_parameter_creates_keyword_when_none_exists() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*TITLE\ntest\n*END\n")
    assert deck.filter("*PARAMETER") == []
    deck.set_parameter("dens", 1.0e-9)
    assert deck.parameters.resolve("dens") == pytest.approx(1.0e-9)
    out = deck.write_string()
    assert DynaParser.read_string(out).write_string() == out   # round-trips


def test_set_parameter_expression_lands_under_expression_keyword() -> None:
    # An expression value must go under *PARAMETER_EXPRESSION, never mixed into
    # a *PARAMETER block (which is invalid LS-DYNA) -- the mirror routine builds
    # mirrored id offsets this way.
    deck = _deck()
    kw = deck.set_parameter_expression("hf2", "&HMATOFF + 1230", "I")
    assert kw.name == "*PARAMETER_EXPRESSION"
    out = deck.write_string()
    # the new expression is written under *PARAMETER_EXPRESSION, not *PARAMETER
    before_expr = out.split("*PARAMETER_EXPRESSION")[0]
    assert "HMATOFF" not in before_expr
    assert "IHF2" in out or "Ihf2" in out
    # round-trips and re-parses without error
    assert DynaParser.read_string(out).write_string() == out


def test_set_parameter_expression_creates_block_when_none_exists() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nRrho         7.85e-9\n*END\n")
    assert deck.filter("*PARAMETER_EXPRESSION") == []
    deck.set_parameter_expression("hc60050", "&HCRVOFF + 1230", "I")
    exprs = deck.filter("*PARAMETER_EXPRESSION")
    assert len(exprs) == 1 and exprs[0].entries[0].is_expression
    # the literal *PARAMETER block is left untouched (no expression leaked in)
    lit = deck.filter("*PARAMETER")[0]
    assert all(not e.is_expression for e in lit.entries)


def test_multiple_blocks_merge_into_one_of_each_kind() -> None:
    # A deck that carries several *PARAMETER / *PARAMETER_EXPRESSION blocks (as a
    # model spread over include files does) must emit a single block of each on
    # flat output -- literals under one *PARAMETER, expressions under one
    # *PARAMETER_EXPRESSION, with no mixing (mixing is invalid LS-DYNA).
    src = (
        "*KEYWORD\n"
        "*PARAMETER\nRrho         7.85e-9\n"
        "*PARAMETER_EXPRESSION\nRhf1     rho*2.0\n"
        "*PARAMETER\nIe                 5\n"
        "*PARAMETER_EXPRESSION\nRhf2     rho*3.0\n"
        "*END\n"
    )
    lines = DynaParser.read_string(src).write_string().splitlines()
    assert lines.count("*PARAMETER") == 1
    assert lines.count("*PARAMETER_EXPRESSION") == 1
    # both literals sit under the one *PARAMETER block ...
    lit = lines.index("*PARAMETER")
    expr = lines.index("*PARAMETER_EXPRESSION")
    literal_body = lines[lit + 1:expr]
    assert any("rho" in ln for ln in literal_body)
    assert any(ln.strip().startswith("Ie") for ln in literal_body)
    # ... and both expressions under the one *PARAMETER_EXPRESSION block
    expr_body = lines[expr + 1:lines.index("*END")]
    assert [ln.split()[0] for ln in expr_body] == ["Rhf1", "Rhf2"]


def test_set_parameter_expression_updates_existing_in_place() -> None:
    deck = _deck()
    kw = deck.set_parameter_expression("rho2", "rho*4.0")
    assert kw.name == "*PARAMETER_EXPRESSION"
    # updated in place, not duplicated
    assert len(deck.filter("*PARAMETER_EXPRESSION")) == 1
    entries = [e for e in kw.entries if e.name.lower() == "rho2"]
    assert len(entries) == 1 and entries[0].raw == "rho*4.0"


def test_a_reference_too_wide_for_its_column_is_refused() -> None:
    # The reference was right-justified into the column whatever its length, so an
    # over-long &name pushed every following field of the line out of place -- the
    # same silent misalignment an over-wide integer is already refused for.
    from HBMToolbox.DynaParser.core.field import ParameterRef
    from HBMToolbox.DynaParser.io.formats import FieldOverflowError

    field = Field("lcid", int, 8)

    assert field.format(ParameterRef("lc", "&lc")) == "&lc     "            # left-justified
    assert field.format(ParameterRef("curveid", "&curveid")) == "&curveid"   # exactly 8
    with pytest.raises(FieldOverflowError, match="needs 10 columns"):
        field.format(ParameterRef("very_long", "&very_long"))


def test_an_over_wide_reference_in_a_bulk_table_names_its_row() -> None:
    # The bulk (numpy) path formats object columns through Field.format, so the
    # new refusal has to arrive with the row attached, like every other one.
    from HBMToolbox.DynaParser.core.field import ParameterRef
    from HBMToolbox.DynaParser.core.table import TableBody
    from HBMToolbox.DynaParser.io.formats import FieldOverflowError

    fields = [Field("nid", int, 8), Field("x", float, 8)]
    body = TableBody.from_columns(fields, {
        "nid": [1, 2],
        "x": [0.0, ParameterRef("very_long", "&very_long")]})

    with pytest.raises(FieldOverflowError) as excinfo:
        body.write()
    assert excinfo.value.row == 1 and excinfo.value.field == "x"


def test_a_negated_reference_resolves_to_the_negated_value() -> None:
    # "-&a" kept its sign in the reference's text only, and was resolved by
    # name: a = 5 came back as +5.
    deck = DynaParser.read_string("*KEYWORD\n*PARAMETER\nRa,5.0\nIn,3\n*END\n")
    assert deck.resolve(Field("x", float).parse("-&a")) == -5.0
    assert deck.resolve(Field("x", float).parse("&a")) == 5.0
    assert deck.resolve(Field("x", float).parse("+&a")) == 5.0
    assert deck.resolve(Field("lc", int).parse("-&n")) == -3


def test_a_negated_reference_moves_a_transform_the_other_way(tmp_path) -> None:
    # The *DEFINE_TRANSFORMATION operands go through the same resolution.
    (tmp_path / "part.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n",
        encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*PARAMETER\nRdx,10.0\n"
        "*DEFINE_TRANSFORMATION\n         7\n"
        "    TRANSL      -&dx       0.0       0.0\n"
        "*INCLUDE_TRANSFORM\npart.k\n"
        "         0         0         0         0         0         0         0         0\n"
        "\n       0.0       0.0       0.0\n         7\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    assert deck.graph.node_coordinates(1).tolist() == [-10.0, 0.0, 0.0]


@pytest.mark.parametrize("value", ["1.0D-3", "1.0d-3", "1.0-3"])
def test_a_real_parameter_takes_lsdyna_number_syntax(value: str) -> None:
    deck = DynaParser.read_string(f"*KEYWORD\n*PARAMETER\nRa,{value}\n*END\n")
    assert deck.parameters.resolve("a") == pytest.approx(1.0e-3)


def test_an_integer_parameter_in_float_form_is_truncated() -> None:
    deck = DynaParser.read_string("*KEYWORD\n*PARAMETER\nIn,3.0D0\n*END\n")
    assert deck.parameters.resolve("n") == 3


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("line", ["Ra        max(1,2)", "Ra,max(1,2)",
                                  "Ra,  max(1, min(5,2))"])
def test_an_expression_keeps_the_commas_of_its_functions(backend: str,
                                                         line: str) -> None:
    # A comma anywhere made the line free format and every comma a separator:
    # the name became "a        max(1" and the expression "2)".
    if backend == "rust" and not DynaParser.rust_available():
        pytest.skip("Rust backend not built")
    deck = DynaParser.read_string(f"*KEYWORD\n*PARAMETER_EXPRESSION\n{line}\n*END\n",
                                  backend=backend)
    (entry,) = deck.filter("*PARAMETER_EXPRESSION")[0].entries
    assert (entry.ptype, entry.name) == ("R", "a")
    assert deck.parameters.resolve("a") == 2


def test_a_name_defined_twice_takes_the_later_definition_in_the_deck() -> None:
    # The table is built from the type index, which keeps *PARAMETER and
    # *PARAMETER_EXPRESSION apart; across the two, only the deck says which
    # definition comes last.
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nRa,1.0\n*PARAMETER_EXPRESSION\nRa,2.0*3\n"
        "*PARAMETER\nRb,7.0\n*END\n")
    assert deck.parameters.resolve("a") == 6.0
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER_EXPRESSION\nRa,2.0*3\n*PARAMETER\nRa,1.0\n*END\n")
    assert deck.parameters.resolve("a") == 1.0


def test_the_table_follows_keywords_added_and_removed() -> None:
    from HBMToolbox.DynaParser.keywords.parameter import ParameterKeyword
    from HBMToolbox.DynaParser.params.table import Parameter

    deck = DynaParser.read_string("*KEYWORD\n*PARAMETER\nRa,1.0\n*END\n")
    added = ParameterKeyword("*PARAMETER", [Parameter("b", "R", "4.0")])
    deck.add(added)
    assert deck.parameters.resolve("b") == 4.0
    deck.remove(added)
    assert "b" not in deck.parameters
    deck.filter("*PARAMETER")[0].entries[0].raw = "9.0"       # edited in place
    assert deck.parameters.resolve("a") == 9.0


def test_nested_integer_powers_and_products_are_bounded() -> None:
    from HBMToolbox.DynaParser.params.expression import safe_eval

    for text in ("(2**1024)**1024", "(2**1000)**5", "(2**3000)*(2**3000)"):
        with pytest.raises(ExpressionError):
            safe_eval(text)
    assert safe_eval("2**100 * 2**100") == 2**200


def test_an_expression_operand_must_be_a_number() -> None:
    from HBMToolbox.DynaParser.params.expression import safe_eval

    for text in ("s*3", "s*10**12", "abs(s)", "-s", "b+1"):
        with pytest.raises(ExpressionError):
            safe_eval(text, {"s": "ab", "b": True})
    assert safe_eval("x*3", {"x": 2.5}) == 7.5


def test_an_expression_continued_on_the_next_lines_is_one_expression() -> None:
    """A long expression broken after an operator, the name field of the next
    lines blank (the OVTO hub velocity). Read line by line it was cut after
    the first, ``10 + (&a * 1) +``, and failed to evaluate."""
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nRa              2.0\nRb              3.0\n"
        "*PARAMETER_EXPRESSION\n"
        "R TID     10 + (&a * 1) +\n"
        "          (&b * 2)\n"
        "Rhalf     &a/2\n*END\n")
    assert deck.parameters.resolve("TID") == pytest.approx(18.0)
    assert deck.parameters.resolve("half") == pytest.approx(1.0)
    again = DynaParser.read_string(deck.write_string())
    assert again.parameters.resolve("TID") == pytest.approx(18.0)


def test_an_expression_too_long_for_its_card_is_written_on_continuation_lines() -> None:
    from HBMToolbox.DynaParser.keywords.parameter import ParameterExpressionKeyword
    from HBMToolbox.DynaParser.params.table import Parameter

    long = " + ".join(f"&p{i}" for i in range(30))
    lines = ParameterExpressionKeyword("*PARAMETER_EXPRESSION",
                                       [Parameter("s", "R", long, True)]).write()
    assert len(lines) > 2 and all(len(line) <= 80 for line in lines)
    assert all(line.startswith(" " * 10) for line in lines[2:])
    back = ParameterExpressionKeyword.from_block(lines[0], lines[0], lines[1:])
    assert back.entries[0].raw == long
