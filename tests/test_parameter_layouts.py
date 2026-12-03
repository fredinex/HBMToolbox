"""``&parameters`` everywhere a number goes -- above all in the fields that
decide which cards follow (FORM, NIP / ICOMP, FLAG, IRCS, NSIDEX).

LS-DYNA reads the cards a parametrized count asks for; read without its value
the next card was taken for a second definition, silently. The reader, the
writer and the unit conversion resolve such a field against the parameters
the deck holds (read in order, as LS-DYNA reads them).
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.core.field import ParameterRef
from HBMToolbox.Tools.units import convert_deck

BACKENDS = ["python"] + (["rust:strict"] if DynaParser.rust_available() else [])

FABRIC = """*KEYWORD
*PARAMETER
Rform     -14.0
Recoat       0.5
*MAT_FABRIC
         1    1.0E-9    1100.0       0.0                 0.2
       0.0                           1.0       0.0       0.0       0.0       0.5
       0.0       0.0       0.0       0.0       0.0     &form       0.0         0
                                     0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0                                     0.0
       101       102       103
       201       202       1.0       0.0              &ecoat       0.0       0.0
*END
"""

LAYOUTS = [
    # (what, deck body after *PARAMETER, check on the read deck)
    ("section: NIP and ICOMP", "In,2\nIc,1", """*SECTION_SHELL
         1         2       0.0        &n       1.0       0.0        &c
       1.0       1.0       1.0       1.0
      30.0      45.0
""", lambda d: _one(d, "*SECTION_SHELL").angles == [30.0, 45.0]),
    ("damping by mass: FLAG", "Ig,1", """*DAMPING_PART_MASS
         5       100       1.0        &g
       1.0       1.0       0.5
""", lambda d: _one(d, "*DAMPING_PART_MASS")["stz"] == 0.5),
    ("part inertia: IRCS", "Ir,1", """*PART_INERTIA
part
         1         1         1
       1.0       2.0       3.0       0.5        &r
       1.0       0.0       0.0       1.0       0.0       1.0
       0.0       0.0       0.0       0.0       0.0       0.0
       1.0       0.0       0.0       0.0       1.0       0.0
""", lambda d: _one(d, "*PART_INERTIA")["xl"] == 1.0),
    ("beam section: ELFORM", "Ie,2", """*SECTION_BEAM
         1        &e       0.0         2       0.0       0.0
      1E-6     1E-12     1E-12     1E-12      1E-6       0.0
""", lambda d: _one(d, "*SECTION_BEAM")["a"] == 1e-6),
    ("prescribed motion: VAD", "Iv,4", """*BOUNDARY_PRESCRIBED_MOTION_RIGID
         1         1        &v         1       1.0         0       0.0       0.0
       0.0       0.0         7         8         9
""", lambda d: _one(d, "*BOUNDARY_PRESCRIBED_MOTION").values["node1"] == 8),
    ("initial velocity: NSIDEX", "Ix,7", """*INITIAL_VELOCITY
         5        &x
       1.0       0.0       0.0
       9.0       0.0       0.0
""", lambda d: _one(d, "*INITIAL_VELOCITY").values["vxe"] == 9.0),
]


def _one(deck, prefix):
    found = [k for k in deck.keywords if k.name.upper().startswith(prefix)]
    assert len(found) == 1, [k.name for k in deck.keywords]   # no card read as a 2nd one
    return found[0]


def _text(params: str, body: str) -> str:
    lines = [f"{p[0]}{p[1:].split(',')[0]},{p.split(',')[1]}" for p in params.split("\n")]
    return "*KEYWORD\n*PARAMETER\n" + "\n".join(lines) + "\n" + body + "*END\n"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("what, params, body, check", LAYOUTS, ids=[c[0] for c in LAYOUTS])
def test_a_parametrized_layout_field_reads_the_cards_it_asks_for(backend, what, params,
                                                                 body, check) -> None:
    deck = DynaParser.read_string(_text(params, body), backend=backend)
    assert check(deck)
    again = DynaParser.read_string(deck.write_string(), backend=backend)
    assert check(again) and again.compare(deck)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_parametrized_form_keeps_its_cards_through_a_rewrite(backend) -> None:
    deck = DynaParser.read_string(FABRIC, backend=backend)
    fabric = _one(deck, "*MAT_FABRIC")
    assert fabric["form"] == ParameterRef("form", "&form")
    assert (fabric["lca"], fabric["lcaa"]) == (101, 201)
    text = deck.write_string()
    assert "&form" in text and "&ecoat" in text
    assert _one(DynaParser.read_string(text, backend=backend), "*MAT_FABRIC")["lcaa"] == 201


def test_the_unit_conversion_reaches_a_card_a_parameter_switched_on() -> None:
    """ECOAT sits on the FORM = -14 card: converted, as its parameter."""
    deck = DynaParser.read_string(FABRIC)
    report = convert_deck(deck, "t-mm-s", "kg-mm-ms")
    assert report.ok
    assert deck.parameters.resolve("ecoat") == pytest.approx(0.5e-3)       # MPa -> GPa
    assert _one(deck, "*MAT_FABRIC")["ecoat"] == ParameterRef("ecoat", "&ecoat")


def test_an_unresolved_elform_keeps_card_2_in_the_generic_layout() -> None:
    """Without its value ELFORM cannot say what card 2 holds: kept as eight
    plain columns, not read as a Hughes-Liu beam's six (which dropped two)."""
    deck = DynaParser.read_string("*KEYWORD\n*SECTION_BEAM\n"
                                  "         1        &e\n"
                                  "       0.0       1.0       0.0       1.0"
                                  "       0.0       0.0       0.0       0.5\n*END\n")
    beam = _one(deck, "*SECTION_BEAM")
    assert beam["p8"] == 0.5 and "       0.5" in deck.write_string()


def test_a_parameter_defined_later_is_not_guessed() -> None:
    """LS-DYNA wants a parameter defined before it is used; one defined below
    reads the way it did before (no card), not as a wrong count."""
    text = _text("In,2\nIc,1", LAYOUTS[0][2]).replace("*PARAMETER\nIn,2\nIc,1\n", "")
    text = text.replace("*END\n", "*PARAMETER\nIn,2\nIc,1\n*END\n")
    deck = DynaParser.read_string(text)
    assert all(k.name != "*SECTION_SHELL" or k.angles == [] for k in deck.keywords)


def test_a_long_parameter_value_is_written_whole() -> None:
    """A value wider than its ten columns came back cut (``-7.737452E``)."""
    deck = DynaParser.read_string("*KEYWORD\n*PARAMETER\nRx,-7.737452E-05\n"
                                  "Rlong_name_here,1.5\n*END\n")
    again = DynaParser.read_string(deck.write_string())
    assert again.parameters.resolve("x") == pytest.approx(-7.737452e-05)
    assert again.parameters.resolve("long_name_here") == pytest.approx(1.5)


def test_a_table_value_may_be_a_parameter() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nRrate,100.\n*DEFINE_TABLE\n         5\n"
        "               &rate\n*DEFINE_CURVE\n         6\n"
        "                 0.0                 1.0\n*END\n")
    table = next(k for k in deck.keywords if k.name == "*DEFINE_TABLE")
    assert table.values == [ParameterRef("rate", "&rate")]
    assert "&rate" in deck.write_string()
