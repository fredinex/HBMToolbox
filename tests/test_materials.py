"""*MAT_* parsing, numeric aliases, _TITLE, and graph material resolution."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_mat_elastic_fields_and_title() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC_TITLE\nsteel\n"
        "         1   7.85E-9   2.10E+5      0.30\n*END\n"
    )
    mat = deck.filter("*MAT_ELASTIC")[0]
    assert mat.name == "*MAT_ELASTIC_TITLE"
    assert mat.title == "steel"
    assert mat.mid == 1
    assert mat["e"] == 210000.0
    assert mat["pr"] == 0.3


def test_numeric_alias() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_024\n         3   7.85E-9   2.10E+5      0.30     250.0\n*END\n"
    )
    mat = deck.filter("*MAT_024")[0]
    # Numeric alias resolves to the piecewise-plasticity class, name preserved.
    assert type(mat).__name__ == "MatPiecewiseLinearPlasticity"
    assert mat.name == "*MAT_024"
    assert mat["sigy"] == 250.0


def test_stress_strain_cards_modelled() -> None:
    src = (
        "*KEYWORD\n*MAT_024\n"
        "         3   7.85E-9   2.10E+5       0.3     250.0\n"
        "       0.0       0.0\n"
        "       0.0      0.01      0.02\n"   # EPS1..EPS3 (rest blank)
        "     250.0     260.0     270.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    mat = deck.filter("*MAT_024")[0]
    # The stress/strain cards are modelled as named fields (EPS1.., ES1..).
    assert (mat["eps1"], mat["eps2"], mat["eps3"]) == (0.0, 0.01, 0.02)
    assert (mat["es1"], mat["es2"], mat["es3"]) == (250.0, 260.0, 270.0)
    out = deck.write_string()
    assert "       0.0      0.01      0.02" in out
    # ...and the writer is idempotent on its own output.
    assert DynaParser.read_string(out).write_string() == out


def test_mat_elastic_fluid_option() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC_FLUID\n"
        "         8   1.00E-9    2200.0\n"
        "      0.01       0.0\n*END\n"
    )
    mat = deck.filter("*MAT_ELASTIC")[0]
    assert mat.name == "*MAT_ELASTIC_FLUID"
    assert mat.is_fluid
    assert mat.mid == 8
    assert mat["vc"] == 0.01      # fluid card parsed
    assert deck.unsupported_names == []


def test_simplified_rubber_optional_and_failure_cards() -> None:
    # The R16 layout (Vol. II, *MAT_181): cards 1-2 always; card 3 (K, GAMA1,
    # GAMA2, EH) only with _WITH_FAILURE; card 4 the unloading parameters; card
    # 5 up to twelve relaxation pairs. Optional cards are written only when
    # filled, so a deck that omits them round-trips unchanged.
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_SIMPLIFIED_RUBBER\n"
        "         1   1.0e-9     100.0\n"
        "      10.0       0.0       0.0         5\n*END\n"
    ).filter("*MAT_SIMPLIFIED_RUBBER")[0]
    assert len(plain.write()) == 3                     # name + card 1 + card 2
    assert plain.values.get("lctbid") == 5

    wf = DynaParser.read_string(
        "*KEYWORD\n*MAT_SIMPLIFIED_RUBBER_WITH_FAILURE\n"
        "         2   1.0e-9     100.0\n"
        "      10.0       0.0       0.0         5\n"
        "         7       0.1       0.2      0.05\n*END\n"
    ).filter("*MAT_SIMPLIFIED_RUBBER")[0]
    assert wf.name == "*MAT_SIMPLIFIED_RUBBER_WITH_FAILURE"
    # Card 3 is the failure surface, not a set of load-curve ids.
    assert (wf.values.get("k"), wf.values.get("gama1"),
            wf.values.get("gama2"), wf.values.get("eh")) == (7, 0.1, 0.2, 0.05)
    assert len(wf.write()) == 4                        # name + card 1 + card 2 + failure

    plain.values["hu"] = 0.85                          # fill card 4
    assert len(plain.write()) == 4                     # ... now it is emitted


def test_simplified_rubber_reads_its_unloading_card() -> None:
    # Card 4 was missing from the layout, so a deck carrying it read LCUNLD, HU
    # and SHAPE into GI1, BETAI1 and GI2 -- invisibly, because the values stay
    # in their columns on a round trip. It surfaced as a unit conversion: HU (a
    # factor between 0 and 1) scaled as a decay rate, SHAPE as a stress.
    text = ("*KEYWORD\n*MAT_SIMPLIFIED_RUBBER\n"
            "         1   1.0e-9     100.0\n"
            "       0.0       0.0       0.0        10       0.0       0.0"
            "       0.0       0.3\n"
            "        20      0.85       5.0       0.0       0.0\n*END\n")
    deck = DynaParser.read_string(text)
    mat = deck.filter("*MAT_SIMPLIFIED_RUBBER")[0]

    assert mat.values.get("lcunld") == 20
    assert mat.values.get("hu") == 0.85
    assert mat.values.get("shape") == 5.0
    assert mat.values.get("gi1") is None               # not a relaxation pair
    assert mat.values.get("betai1") is None
    # the card is written back exactly as it came in
    assert deck.write_string().splitlines()[4] == text.splitlines()[4]


def test_simplified_rubber_unloading_parameters_are_not_converted() -> None:
    # HU, SHAPE and STOL are ratios and LCUNLD is a curve id: none of them
    # scales with a unit system.
    from HBMToolbox.Tools.units import convert_deck

    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_SIMPLIFIED_RUBBER\n"
        "         1   1.0e-9     100.0\n"
        "       0.0       0.0       0.0        10       0.0       0.0"
        "       0.0       0.3\n"
        "        20      0.85       5.0      0.01       1.0\n*END\n")
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    values = deck.filter("*MAT_SIMPLIFIED_RUBBER")[0].values

    assert (values["lcunld"], values["hu"], values["shape"],
            values["stol"], values["visco"]) == (20, 0.85, 5.0, 0.01, 1.0)
    assert report.complete                             # and nothing unclassified


def test_plasticity_compression_tension_reads_srfilt_and_k() -> None:
    # Cards 3 and 4 were guessed: card 3 ran PCUTF/SCUTF/IDAM/DGTYP over what
    # the manual gives as two blank columns and SRFILT, and card 4 was STINIT
    # plus seven A terms where the manual has one bulk modulus. A deck setting
    # either read it under another name -- and PCUTF, a flag, was classified as
    # a stress and converted.
    from HBMToolbox.Tools.units import convert_deck

    card3 = f"{-50.0:>10}{40.0:>10}{10.0:>10}{20.0:>10}{1.0:>10}{'':>10}{'':>10}{0.9:>10}"
    text = ("*KEYWORD\n*MAT_PLASTICITY_COMPRESSION_TENSION\n"
            "         6  7.85e-09  210000.0       0.3\n"
            "         1         2         0         0         0         0"
            "  180000.0       0.5\n"
            f"{card3}\n  160000.0\n$\n*END\n")
    deck = DynaParser.read_string(text)
    mat = deck.filter("*MAT_PLASTICITY_COMPRESSION_TENSION")[0]

    assert mat.values.get("srfilt") == 0.9        # not "dgtyp"
    assert mat.values.get("k") == 160000.0        # not "stinit"
    assert mat.values.get("pcutf") == 1.0
    assert deck.write_string() == text            # and the cards come back as written

    convert_deck(deck, "kg-mm-ms", "t-mm-s")
    after = deck.filter("*MAT_PLASTICITY_COMPRESSION_TENSION")[0].values
    assert after["pcutf"] == 1.0                  # a flag: not a stress
    assert after["srfilt"] == 0.9                 # a weight between 0 and 1
    assert after["k"] == 160000.0 * 1e3           # a bulk modulus: a stress


def test_simplified_rubber_log_log_interpolation_option() -> None:
    # A documented option of *MAT_181 that adds no card -- it only has to be
    # recognised, rather than falling through as an unsupported keyword.
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_SIMPLIFIED_RUBBER_LOG_LOG_INTERPOLATION\n"
        "         1   1.0e-9     100.0\n"
        "      10.0       0.0       0.0         5\n*END\n")
    mat = deck.filter("*MAT_SIMPLIFIED_RUBBER")[0]

    assert mat.name == "*MAT_SIMPLIFIED_RUBBER_LOG_LOG_INTERPOLATION"
    assert mat.values.get("lctbid") == 5
    assert deck.unsupported_names == []


def test_plasticity_compression_tension_cards() -> None:
    # Four required cards are always written; the optional (Gi, BETAi) pairs only
    # when filled.
    mat = DynaParser.read_string(
        "*KEYWORD\n*MAT_PLASTICITY_COMPRESSION_TENSION\n"
        "         6  7.85e-09  210000.0       0.3\n"
        "         1         2\n*END\n"
    ).filter("*MAT_PLASTICITY_COMPRESSION_TENSION")[0]
    assert len(mat.write()) == 5                       # name + 4 required cards
    assert mat.values.get("lcidc") == 1 and mat.values.get("lcidt") == 2
    mat.values["gi1"] = 0.5                             # fill one viscoelastic pair
    assert len(mat.write()) == 6                        # ... now one optional card too


def test_mat_elastic_plain_has_no_fluid_card() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC\n         1   7.8E-9   2.1E+5      0.3\n*END\n"
    )
    mat = deck.filter("*MAT_ELASTIC")[0]
    assert not mat.is_fluid
    # Only the keyword line + one card (no extra fluid card emitted).
    assert len(mat.write()) == 2


def test_mat_rigid_card3_first_field_keeps_int_or_real() -> None:
    # Card 3 field 1 is "LCO or A1": an integer coord-system id OR a real axis
    # component. Both forms must round-trip in their original representation.
    head = ("*KEYWORD\n*MAT_RIGID\n         5  7.85e-09  210000.0       0.3\n"
            "       1.0         7         7\n")
    int_form = head + "         3       0.0       0.0       0.0       0.0       0.0\n$\n*END\n"
    real_form = head + "       1.5       0.0       0.0       0.0       0.0       0.0\n$\n*END\n"

    di = DynaParser.read_string(int_form)
    assert di.filter("*MAT_RIGID")[0]["a1"] == 3
    assert isinstance(di.filter("*MAT_RIGID")[0]["a1"], int)
    assert di.write_string() == int_form

    dr = DynaParser.read_string(real_form)
    assert dr.filter("*MAT_RIGID")[0]["a1"] == 1.5
    assert isinstance(dr.filter("*MAT_RIGID")[0]["a1"], float)
    assert dr.write_string() == real_form


def test_mat_rigid_alias_column_accepts_text_or_number() -> None:
    # Card 1 field 8 is "ALIAS or RE": a rigid-body alias *name* or a number. It
    # must not be parsed as a float (that raised ValueError on a text alias), and
    # either form must round-trip. The alias is a character field, so it is written
    # left-justified in its column (cols 71-80).
    base = ("*KEYWORD\n*MAT_RIGID_TITLE\nrigid part\n"
            "         5  7.85e-09  210000.0       0.3" + " " * 30 + "{alias}\n"
            "       1.0         7         7\n"
            "         0       0.0       0.0       0.0       0.0       0.0\n$\n*END\n")
    text_form = base.format(alias="an")       # a name, left-justified in the last field
    num_form = base.format(alias="1.5")       # a number in the same field

    dt = DynaParser.read_string(text_form)
    assert dt.filter("*MAT_RIGID_TITLE")[0]["alias"] == "an"
    assert dt.write_string() == text_form

    dn = DynaParser.read_string(num_form)
    assert dn.filter("*MAT_RIGID_TITLE")[0]["alias"] == "1.5"   # kept verbatim as text
    assert dn.write_string() == num_form


def test_mat_rigid_card2_con_fields_keep_int_or_real() -> None:
    # CMO/CON1/CON2 are integer codes in the manual but are also accepted (and
    # written) as reals; both forms must round-trip unchanged.
    base = ("*KEYWORD\n*MAT_RIGID\n         5  7.85e-09  210000.0       0.3\n"
            "{card2}\n         0\n$\n*END\n")
    int_form = base.format(card2="       1.0         7         7")
    real_form = base.format(card2="       1.0       7.0       7.0")

    di = DynaParser.read_string(int_form)
    rigid = di.filter("*MAT_RIGID")[0]
    assert [type(rigid[k]).__name__ for k in ("con1", "con2")] == ["int", "int"]
    assert di.write_string() == int_form

    dr = DynaParser.read_string(real_form)
    assert dr.filter("*MAT_RIGID")[0]["con1"] == 7.0
    assert isinstance(dr.filter("*MAT_RIGID")[0]["con1"], float)
    assert dr.write_string() == real_form


def test_new_materials_and_aliases() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*MAT_PLASTIC_KINEMATIC\n         3  7.85e-09  210000.0       0.3     250.0\n"
        "*MAT_061\n         4     1e-09    2200.0      10.0\n"
        "*MAT_SPRING_MUSCLE\n         7       1.0     100.0\n*END\n"
    )
    assert deck.unsupported_names == []
    pk = deck.filter("*MAT_PLASTIC_KINEMATIC")[0]
    assert (pk.mid, pk["sigy"]) == (3, 250.0)
    # numeric alias resolves to the Kelvin-Maxwell class, name preserved.
    km = next(k for k in deck if k.name == "*MAT_061")
    assert type(km).__name__ == "MatKelvinMaxwellViscoelastic"
    assert km["bulk"] == 2200.0
    muscle = deck.filter("*MAT_SPRING_MUSCLE")[0]
    assert (muscle.mid, muscle["vmax"]) == (7, 100.0)


def test_spring_muscle_loadcurve_fields() -> None:
    # SV/A/TL/TV/FPE are dual-typed: positive real, negative integer load-curve
    # id, or a (possibly signed) parameter reference.
    src = (
        "*KEYWORD\n*MAT_SPRING_MUSCLE\n"
        "         7       1.0     100.0       0.0-&act          500.0        -5       1.0\n"
        "       0.0       1.5       0.0\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    m = deck.filter("*MAT_SPRING_MUSCLE")[0]
    assert str(m["a"]) == "-&act"                 # signed parameter reference kept
    assert m["tl"] == -5 and isinstance(m["tl"], int)   # negative -> int load-curve id
    assert m["tv"] == 1.0 and isinstance(m["tv"], float)
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_graph_material_of_part() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART\np\n         7         5         3\n"
        "*MAT_ELASTIC\n         3   7.85E-9   2.10E+5      0.30\n*END\n"
    )
    assert deck.graph.material_of_part(7).mid == 3


def test_mat_add_erosion_parses_two_cards_drops_rest() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ADD_EROSION\n"
        "         1       0.0       0.0       0.0       0.0       0.0       1.0       1.0\n"
        "      -0.5       0.0     350.0       0.0       0.0       0.0       0.0       0.0\n"
        "         0       0.0\n*END\n"   # optional Card 3 -> dropped (verbatim read off)
    )
    assert deck.unsupported_names == []
    kw = deck.filter("*MAT_ADD_EROSION")[0]
    assert kw.mid == 1
    assert kw["ncs"] == 1.0              # card 1: number of criteria to satisfy
    assert kw["mnpres"] == -0.5         # card 2: minimum pressure at failure
    assert kw["sigvm"] == 350.0         # card 2: equivalent stress at failure
    assert kw.extra.rows == []          # unmodelled Card 3 dropped


def _gissmo_row(*vals) -> str:
    return "".join(str(v).rjust(10) for v in vals)


_EROSION_HEAD = ("*KEYWORD\n*MAT_ADD_EROSION\n"
                 + _gissmo_row(1, "0.0", "0.0", "0.0", 0.3) + "\n"
                 + _gissmo_row(*["0.0"] * 8) + "\n")


def test_mat_add_erosion_reads_the_r9_gissmo_cards_for_idam_positive() -> None:
    # R9 manual: card 3 IDAM DMGTYP LCSDG ECRIT DMGEXP DCRIT FADEXP LCREGD, for
    # IDAM > 0 the card SIZFLG REFSZ NAHSV LCSRS SHRF BIAXF, then cards 4 and 5.
    src = (_EROSION_HEAD
           + _gissmo_row(1, 1, 100, -200, "2.0", "0.5", -300, 7) + "\n"
           + _gissmo_row(0, "1.5", 8, -400, "0.6", "0.7") + "\n"
           + _gissmo_row(5, "", "0.1") + "\n$\n*END\n")
    deck = DynaParser.read_string(src)
    kw = deck.filter("*MAT_ADD_EROSION")[0]
    assert (kw["idam"], kw["dmgtyp"], kw["lcsdg"], kw["ecrit"], kw["dmgexp"], kw["dcrit"],
            kw["fadexp"], kw["lcregd"]) == (1, 1, 100, -200, 2.0, 0.5, -300, 7)
    assert (kw["refsz"], kw["nahsv"], kw["lcsrs"], kw["shrf"], kw["biaxf"]) == \
        (1.5, 8, -400, 0.6, 0.7)
    assert kw["lcfld"] == 5 and kw["epsthin"] == 0.1     # card 4 after the GISSMO card
    assert deck.write_string() == src
    from HBMToolbox.DynaParser.model.ids import refs_for
    curves = {r.name for r in refs_for(kw) if hasattr(r, "applies")
              and kw.values.get(r.name) is not None and r.applies(kw)}
    assert {"lcsdg", "ecrit", "fadexp", "lcsrs", "lcregd", "lcfld"} <= curves


def test_mat_add_erosion_reads_the_r9_diem_pairs_for_idam_negative() -> None:
    src = (_EROSION_HEAD
           + _gissmo_row(-2, 0) + "\n"
           + _gissmo_row(0, 500, "", "1.0") + "\n" + _gissmo_row(0, 1, -600, "1.0") + "\n"
           + _gissmo_row(1, "0.2", "1.0") + "\n" + _gissmo_row(1, 0, "25.0") + "\n"
           + _gissmo_row(1, "", "0.1") + "\n$\n*END\n")
    deck = DynaParser.read_string(src)
    kw = deck.filter("*MAT_ADD_EROSION")[0]
    assert (kw["dityp_1"], kw["p1_1"], kw["p3_1"]) == (0, 500, 1.0)
    assert (kw["detyp_1"], kw["dctyp_1"], kw["q1_1"], kw["q2_1"]) == (0, 1, -600, 1.0)
    assert (kw["dityp_2"], kw["p1_2"], kw["p2_2"]) == (1, 0.2, 1.0)
    assert (kw["detyp_2"], kw["q1_2"]) == (1, 25.0)     # a fracture energy, no table
    assert kw["lcfld"] == 1 and kw["epsthin"] == 0.1
    assert deck.write_string() == src
    from HBMToolbox.DynaParser.model.ids import refs_for
    named = {r.name for r in refs_for(kw) if hasattr(r, "applies") and r.applies(kw)}
    assert {"p1_1", "q1_1", "p1_2"} <= named and "q1_2" not in named


def test_mat_add_erosion_blank_card3_before_card4_is_written_as_before() -> None:
    # A card 3 held only for its place: IDAM and LCREGD zero, the old GISSMO
    # columns blank (DMGEXP / FADEXP default to 1.0, a zero would contradict).
    src = (_EROSION_HEAD + "\n" + _gissmo_row(5, "0.0", "0.1") + "\n*END\n")
    out = DynaParser.read_string(src).write_string()
    assert out.splitlines()[4] == _gissmo_row(0, *[""] * 6, 0)
    assert DynaParser.read_string(out).write_string() == out


def test_mat_add_damage_gissmo_required_cards_modelled() -> None:
    # Cards 1-2 only: id + damage-driver / softening parameters, fully field-modelled.
    # Card 1's second column is unused in the manual, so DTYP is the third.
    src = (
        "*KEYWORD\n*MAT_ADD_DAMAGE_GISSMO\n"
        + _gissmo_row(5, "", 1, 1.0, 1, 0.5) + "\n"
        + _gissmo_row(100, 0.1, 2.0, 0.5, 1.0, 200, 0, 300) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    g = deck.filter("*MAT_ADD_DAMAGE_GISSMO")[0]
    assert g.mid == 5 and isinstance(g["dtyp"], int)
    assert (g["refsz"], g["numfip"], g["volfrac"]) == (1.0, 1, 0.5)
    assert (g["lcsdg"], g["dmgexp"], g["dcrit"]) == (100, 2.0, 0.5)
    assert (g["lcregd"], g["lcsoft"]) == (200, 300) and isinstance(g["lcsoft"], int)
    assert not g.is_stochastic
    assert deck.write_string() == src


def test_mat_add_damage_gissmo_optional_cards_and_signed_ids() -> None:
    # Optional cards 3-4 present; ECRIT/FADEXP given as negative load-curve ids
    # (number type -> the int id round-trips, not reformatted to a float).
    src = (
        "*KEYWORD\n*MAT_ADD_DAMAGE_GISSMO\n"
        + _gissmo_row(5, "", 11, 2.5, -0.5, 0.5) + "\n"
        + _gissmo_row(100, -101, 2.0, 0.5, -102, 200, 1, 300) + "\n"
        + _gissmo_row(400, 0.9, 0.8, 401, 1, 3, 0.7, 0.0) + "\n"
        + _gissmo_row(0.1, 0.9) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    g = deck.filter("*MAT_ADD_DAMAGE_GISSMO")[0]
    assert (g["ecrit"], g["fadexp"]) == (-101, -102)
    assert (g["lcsrs"], g["midfail"], g["hisvn"]) == (400, 1, 3)   # card 3
    assert (g["rgtr1"], g["rgtr2"]) == (0.1, 0.9)                  # card 4
    assert deck.write_string() == src


def test_mat_add_damage_gissmo_stochastic_option() -> None:
    src = (
        "*KEYWORD\n*MAT_ADD_DAMAGE_GISSMO_STOCHASTIC\n"
        + _gissmo_row(5, "", 1, 1.0, 1, 0.5) + "\n"
        + _gissmo_row(100, 0.1, 2.0, 0.5, 1.0, 200, 0, 300) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    g = deck.filter("*MAT_ADD_DAMAGE_GISSMO_STOCHASTIC")[0]
    assert type(g).__name__ == "MatAddDamageGissmo" and g.is_stochastic
    assert g.mid == 5
    assert deck.write_string() == src


# ---------------------------------------------------------------------------
# New materials: MAT_006, MAT_062, MAT_063, MAT_071, MAT_076, MAT_081
# ---------------------------------------------------------------------------

def test_mat_viscoelastic_fields_and_title() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_VISCOELASTIC_TITLE\nbrain tissue\n"
        "         2   1.04E-9    2190.0    1040.0     208.0     35.71\n*END\n"
    )
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_VISCOELASTIC")[0]
    assert mat.name == "*MAT_VISCOELASTIC_TITLE"
    assert mat.title == "brain tissue"
    assert mat.mid == 2
    assert mat["bulk"] == 2190.0
    assert mat["g0"] == 1040.0
    assert mat["gi"] == 208.0
    assert mat["beta"] == 35.71
    out = deck.write_string()
    assert "*MAT_VISCOELASTIC_TITLE" in out
    assert "brain tissue" in out
    assert DynaParser.read_string(out).write_string() == out


def test_mat_viscoelastic_numeric_alias() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_006\n         5   1.04E-9    2190.0    1040.0     208.0     35.71\n*END\n"
    )
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_006")[0]
    assert type(mat).__name__ == "MatViscoelastic"
    assert mat.name == "*MAT_006"
    assert mat["g0"] == 1040.0


def test_mat_viscous_foam_fields_and_alias() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_062\n"
        "        10   1.20E-7    5000.0      0.05\n*END\n"
    )
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_062")[0]
    assert type(mat).__name__ == "MatViscousFoam"
    assert mat.mid == 10
    assert mat["e1"] == 5000.0
    assert mat["n1"] == 0.05
    assert mat["v2"] is None


def test_mat_viscous_foam_title_round_trip() -> None:
    src = (
        "*KEYWORD\n*MAT_VISCOUS_FOAM_TITLE\nfacial fat\n"
        "        10   1.2e-07    5000.0      0.05\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_VISCOUS_FOAM")[0]
    assert mat.title == "facial fat"
    assert deck.write_string() == src


def test_mat_crushable_foam_fields_and_alias() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_CRUSHABLE_FOAM\n"
        "        15   5.00E-8    1000.0       0.0        42     -0.05      0.10\n*END\n"
    )
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_CRUSHABLE_FOAM")[0]
    assert mat.mid == 15
    assert mat["e"] == 1000.0
    assert mat["lcid"] == 42
    assert isinstance(mat["lcid"], int)
    assert mat["tsc"] == -0.05
    assert mat["damp"] == 0.10
    # numeric alias
    deck2 = DynaParser.read_string(
        "*KEYWORD\n*MAT_063\n"
        "        15   5.00E-8    1000.0       0.0        42     -0.05      0.10\n*END\n"
    )
    assert type(deck2.filter("*MAT_063")[0]).__name__ == "MatCrushableFoam"


def test_mat_cable_discrete_beam_fields_and_alias() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_CABLE_DISCRETE_BEAM\n"
        "        20   1.00E-9   5000.0        15      50.0\n*END\n"
    )
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_CABLE_DISCRETE_BEAM")[0]
    assert mat.mid == 20
    assert mat["e"] == 5000.0
    assert mat["lcid"] == 15
    assert isinstance(mat["lcid"], int)
    assert mat["f0"] == 50.0
    # numeric alias
    deck2 = DynaParser.read_string(
        "*KEYWORD\n*MAT_071\n"
        "        20   1.00E-9   5000.0        15      50.0\n*END\n"
    )
    assert type(deck2.filter("*MAT_071")[0]).__name__ == "MatCableDiscreteBeam"


def test_mat_cable_discrete_beam_title_round_trip() -> None:
    src = (
        "*KEYWORD\n*MAT_CABLE_DISCRETE_BEAM_TITLE\nACL ligament\n"
        "        20     1e-09    5000.0        15      50.0       0.0       0.0         0\n"
        "$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    assert deck.filter("*MAT_CABLE_DISCRETE_BEAM")[0].title == "ACL ligament"
    assert deck.write_string() == src


def test_mat_general_viscoelastic_prony_modeled() -> None:
    # Card 1, a blank relaxation Card 2 (Prony cards used instead), then three
    # Prony-series term cards -- all fully modelled as named fields.
    src = (
        "*KEYWORD\n*MAT_GENERAL_VISCOELASTIC\n"
        "        30    7.8e-9    2190.0       0.0       0.0       0.0       0.0       0.0\n"
        "         0         0       0.0       0.0         0         0       0.0       0.0\n"
        "     600.0      50.0\n"
        "     300.0      20.0\n"
        "     140.0       5.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_GENERAL_VISCOELASTIC")[0]
    assert mat.mid == 30
    assert mat["bulk"] == 2190.0
    assert mat["gi1"] == 600.0 and mat["betai1"] == 50.0
    assert mat["gi2"] == 300.0 and mat["betai2"] == 20.0
    assert mat["gi3"] == 140.0 and mat["betai3"] == 5.0
    out = deck.write_string()
    assert "600.0" in out and "140.0" in out
    assert DynaParser.read_string(out).write_string() == out          # idempotent


def test_mat_general_viscoelastic_alias() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_076\n"
        "        30   1.04E-9    2190.0    1040.0     208.0       0.0\n*END\n"
    )
    assert type(deck.filter("*MAT_076")[0]).__name__ == "MatGeneralViscoelastic"


def test_mat_plasticity_with_damage_two_cards() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_PLASTICITY_WITH_DAMAGE\n"
        "        40   7.85E-9  210000.0       0.3     160.0    1500.0\n"
        "       0.0       0.0         0         0       0.0\n*END\n"
    )
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_PLASTICITY_WITH_DAMAGE")[0]
    assert mat.mid == 40
    assert mat["sigy"] == 160.0
    assert mat["etan"] == 1500.0
    assert mat["lcss"] == 0
    assert isinstance(mat["lcss"], int)


def test_mat_plasticity_with_damage_title_and_alias() -> None:
    src = (
        "*KEYWORD\n*MAT_PLASTICITY_WITH_DAMAGE_TITLE\nrib cortical bone\n"
        "        40  7.85e-09  210000.0       0.3     160.0    1500.0       0.0       0.0\n"
        "       0.0       0.0         0         0       0.0       0.0         0         0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_PLASTICITY_WITH_DAMAGE")[0]
    assert mat.title == "rib cortical bone"
    assert mat["sigy"] == 160.0 and mat["eppf"] == 0.0
    assert deck.write_string() == src
    # numeric alias
    deck2 = DynaParser.read_string(
        "*KEYWORD\n*MAT_081\n"
        "        40   7.85E-9  210000.0       0.3     160.0    1500.0\n$\n*END\n"
    )
    assert type(deck2.filter("*MAT_081")[0]).__name__ == "MatPlasticityWithDamage"


def _ogden_row(*vals) -> str:
    return "".join(str(v).rjust(10) for v in vals)


def test_ogden_rubber_fit_card_when_n_positive() -> None:
    # N > 0 -> the least-squares fit card 3a (SGL..TRAMP); PR >= 0 so no card 2.
    src = (
        "*KEYWORD\n*MAT_OGDEN_RUBBER\n"
        + _ogden_row(1, 0.0011, 0.4, 2, 6, 1000.0, 1.0, 0.0) + "\n"
        + _ogden_row(1.0, 1.0, 1.0, 50, 1.0, 51, 0.0, 0.0) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_OGDEN_RUBBER")[0]
    assert (mat.mid, mat["n"], mat["nv"]) == (1, 2, 6)
    assert isinstance(mat["n"], int)
    assert (mat["sgl"], mat["lcid1"], mat["lcid2"]) == (1.0, 50, 51)   # card 3a present
    assert "mu1" not in mat.values                                     # not the 3b form
    assert deck.write_string() == src


def test_ogden_rubber_direct_parameters_when_n_zero() -> None:
    # N = 0 -> the direct material-parameter cards 3b.1 (MU) and 3b.2 (ALPHA),
    # not the fit card; _TITLE option carried.
    src = (
        "*KEYWORD\n*MAT_OGDEN_RUBBER_TITLE\nogden solid\n"
        + _ogden_row(2, 0.0011, 0.0, 0, 6, 500.0, 5.0, 0.0) + "\n"
        + _ogden_row(1500.0, -500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) + "\n"
        + _ogden_row(2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_OGDEN_RUBBER")[0]
    assert mat.name == "*MAT_OGDEN_RUBBER_TITLE" and mat.title == "ogden solid"
    assert (mat["mu1"], mat["mu2"]) == (1500.0, -500.0)
    assert (mat["alpha1"], mat["alpha2"]) == (2.0, -2.0)
    assert "sgl" not in mat.values                                     # no fit card
    assert deck.write_string() == src


def test_ogden_rubber_hysteresis_card_when_pr_negative() -> None:
    # PR < 0 -> card 2 (TBHYS, LCBI, LCPL, WBI, WPL, D1, D2, D3) is inserted
    # before the parameter cards.
    src = (
        "*KEYWORD\n*MAT_OGDEN_RUBBER\n"
        + _ogden_row(3, 0.0011, -0.4, 0, 6, 1000.0, 1.0, 0.0) + "\n"
        + _ogden_row(99, 50, 51, 1.0, 1.0, 0.0, 0.0, 0.0) + "\n"
        + _ogden_row(1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) + "\n"
        + _ogden_row(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_OGDEN_RUBBER")[0]
    assert (mat["tbhys"], mat["lcbi"], mat["lcpl"]) == (99, 50, 51)    # card 2 present
    assert (mat["wbi"], mat["wpl"]) == (1.0, 1.0)
    assert mat["mu1"] == 1000.0
    assert deck.write_string() == src


def test_ogden_rubber_viscoelastic_tail_and_alias() -> None:
    # Optional (Gi, BETAi) tail with VFLAG on the first card only; *MAT_077_O alias.
    src = (
        "*KEYWORD\n*MAT_077_O\n"
        + _ogden_row(5, 0.0011, 0.4, 2, 0, 1000.0, 1.0, 0.0) + "\n"
        + _ogden_row(1.0, 1.0, 1.0, 50, 1.0, 0, 0.0, 0.0) + "\n"
        + _ogden_row(100000.0, 1.0, 1) + "\n"
        + _ogden_row(200000.0, 10.0) + "\n$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_077_O")[0]
    assert type(mat).__name__ == "MatOgdenRubber"                      # alias -> class
    assert (mat["gi1"], mat["betai1"], mat["vflag"]) == (100000.0, 1.0, 1)
    assert (mat["gi2"], mat["betai2"]) == (200000.0, 10.0)
    assert isinstance(mat["vflag"], int)
    assert deck.write_string() == src


# ---------------------------------------------------------------------------
# Extended card-layout mechanism: value-conditional, name-variant, repeat cards
# ---------------------------------------------------------------------------

def _roundtrips(src: str) -> str:
    out = DynaParser.read_string(src).write_string()
    assert DynaParser.read_string(out).write_string() == out          # idempotent
    return out


def test_fabric_conditional_cards_present_by_field_value() -> None:
    # FORM = -14 (field 6 of card 3) and FVOPT = -1 (field 7) switch on the
    # value-conditional cards 4, 7 and 8.
    src = (
        "*KEYWORD\n*MAT_FABRIC\n"
        "         8     1e-09     100.0      80.0                 0.3       0.3\n"
        "      50.0                           0.0       0.0       0.0       0.0      0.05\n"
        "       0.0       1.0       2.0       0.0       0.0     -14.0      -1.0       0.0\n"
        "       1.0       2.0       3.0       4.0       5.0\n"
        "                 0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       1.0       0.0       0.0                                     0.0       0.0\n"
        "     100.0     101.0     102.0     103.0     104.0     105.0     106.0\n"
        "     200.0     201.0       1.0       0.1                 1.0       2.0       3.0\n"
        "$\n*END\n"
    )
    deck = DynaParser.read_string(src)
    mat = deck.filter("*MAT_FABRIC")[0]
    assert mat["form"] == -14.0 and mat["fvopt"] == -1.0
    assert mat["l"] == 1.0 and mat["lca"] == 100.0 and mat["lcaa"] == 200.0
    assert _roundtrips(src) == src


def test_fabric_conditional_cards_absent_when_value_zero() -> None:
    # FORM = 0 and FVOPT = 0: cards 4, 7, 8 are omitted -- only 1,2,3,5,6 remain.
    src = (
        "*KEYWORD\n*MAT_FABRIC\n"
        "         8     1e-09     100.0      80.0                 0.3       0.3\n"
        "      50.0                           0.0       0.0       0.0       0.0      0.05\n"
        "       0.0       1.0       2.0       0.0       0.0       0.0       0.0       0.0\n"
        "                 0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       1.0       0.0       0.0                                     0.0       0.0\n"
        "$\n*END\n"
    )
    out = _roundtrips(src)
    assert out == src
    assert out.count("\n") == src.count("\n")          # no extra (conditional) cards


def test_reserved_columns_are_written_blank() -> None:
    # The unused gaps of a card layout (*MAT_FABRIC: card 1 field 5, card 2
    # fields 2-3, card 5 field 1, card 6 fields 4-6) carry no value, so they are
    # written blank even when the source deck zero-filled them.
    src = (
        "*KEYWORD\n*MAT_FABRIC\n"
        "         8     1e-09     100.0      80.0       0.0       0.3       0.3\n"
        "      50.0       0.0       0.0       0.0       0.0       0.0       0.0      0.05\n"
        "       0.0       1.0       2.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       1.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "$\n*END\n"
    )
    assert _roundtrips(src) == (
        "*KEYWORD\n*MAT_FABRIC\n"
        "         8     1e-09     100.0      80.0                 0.3       0.3\n"
        "      50.0                           0.0       0.0       0.0       0.0      0.05\n"
        "       0.0       1.0       2.0       0.0       0.0       0.0       0.0       0.0\n"
        "                 0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       1.0       0.0       0.0                                     0.0       0.0\n"
        "$\n*END\n"
    )


def test_blank_required_card_zero_fill_skips_reserved_columns() -> None:
    # A required card that is blank end to end is written as zeros (LS-DYNA needs
    # the card), but its reserved columns still stay blank.
    src = (
        "*KEYWORD\n*MAT_FABRIC\n"
        "         8     1e-09     100.0      80.0                 0.3       0.3\n"
        "      50.0                           0.0       0.0       0.0       0.0      0.05\n"
        "       0.0       1.0       2.0       0.0       0.0       0.0       0.0       0.0\n"
        "                 0.0       0.0\n"
        "\n"
        "$\n*END\n"
    )
    card6 = _roundtrips(src).splitlines()[-3]
    assert card6 == ("       0.0       0.0       0.0"
                     "                                     0.0         0")


def test_fu_chang_damage_decay_variant_replaces_card3() -> None:
    # Without _DAMAGE_DECAY: cards 1, 2, 3b, 4 (+ optional 5).
    base = (
        "*KEYWORD\n*MAT_FU_CHANG_FOAM\n"
        "         5     2e-10      50.0       0.0       0.0       0.0      0.05       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       1.0       2.0       3.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "$\n*END\n"
    )
    mat = DynaParser.read_string(base).materials[0]
    assert mat["d0"] == 1.0 and mat["n0"] == 2.0        # card 3b fields
    assert _roundtrips(base) == base
    # With _DAMAGE_DECAY: card 3a replaces 3b + 4.
    dd = (
        "*KEYWORD\n*MAT_FU_CHANG_FOAM_DAMAGE_DECAY\n"
        "         5     2e-10      50.0       0.0       0.0       0.0      0.05       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.1       0.9       2.0       1.0       1.0\n"
        "$\n*END\n"
    )
    mat2 = DynaParser.read_string(dd).materials[0]
    assert mat2["minr"] == 0.1 and mat2["betat"] == 1.0  # card 3a fields
    assert "d0" not in mat2.values                        # card 3b not parsed
    assert _roundtrips(dd) == dd


# ---------------------------------------------------------------------------
# Deck.material lookup: numeric id, parameter name, and resolved value
# ---------------------------------------------------------------------------

def _param_material_deck():
    return DynaParser.read_string(
        "*KEYWORD\n"
        "*PARAMETER\n"
        "Ihm10050          5\n"
        "*MAT_ELASTIC\n"
        "         3   7.85e-9  210000.0       0.3\n"
        "*MAT_ELASTIC\n"
        "&hm10050   1.0e-9    1000.0       0.3\n"
        "*END\n"
    )


def test_material_lookup_by_numeric_id_and_parameter() -> None:
    from HBMToolbox.DynaParser.core.field import Field

    deck = _param_material_deck()
    numeric = deck.material(3)
    param = deck.material("hm10050")
    assert numeric is not None and numeric["e"] == 210000.0
    assert param is not None and param["e"] == 1000.0
    assert numeric is not param
    # a parameter id is found by bare name, sigil name, the ParameterRef, and the
    # value it resolves to
    assert deck.material("&hm10050") is param
    assert deck.material(Field("mid", int).parse("&hm10050")) is param
    assert deck.material(5) is param                       # &hm10050 resolves to 5
    assert deck.material("5") is param                     # numeric string form
    # undefined lookups return None
    assert deck.material(999) is None
    assert deck.material("nope") is None


def test_mat_spring_elastic() -> None:
    src = "*KEYWORD\n*MAT_SPRING_ELASTIC\n         5     100.0\n$\n*END\n"
    deck = DynaParser.read_string(src)
    mat = deck.material(5)
    assert mat is not None and mat.name == "*MAT_SPRING_ELASTIC"
    assert mat["k"] == 100.0
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_mat_spring_general_nonlinear_title_and_alias() -> None:
    src = ("*KEYWORD\n*MAT_SPRING_GENERAL_NONLINEAR_TITLE\nnonlinear spring\n"
           "         6        10        11       0.0       1.0      -1.0\n$\n*END\n")
    deck = DynaParser.read_string(src)
    mat = deck.material(6)
    assert mat.title == "nonlinear spring"
    assert (mat["lcdl"], mat["lcdu"], mat["tyi"], mat["cyi"]) == (10, 11, 1.0, -1.0)
    assert deck.write_string() == src
    # the S06 numeric alias resolves to the same class
    alias = DynaParser.read_string(
        "*KEYWORD\n*MAT_S06\n         6        10        11       0.0       1.0      -1.0\n"
        "$\n*END\n")
    assert type(alias.material(6)) is type(mat)


def test_mat_spring_nonlinear_elastic() -> None:
    src = "*KEYWORD\n*MAT_SPRING_NONLINEAR_ELASTIC\n         4        20        21\n$\n*END\n"
    deck = DynaParser.read_string(src)
    mat = deck.material(4)
    assert mat.name == "*MAT_SPRING_NONLINEAR_ELASTIC"
    assert (mat["lcd"], mat["lcr"]) == (20, 21)
    assert deck.unsupported_names == [] and deck.write_string() == src


def test_mat_seatbelt_bending_card_only_when_e_positive() -> None:
    # E = 0: no bending card. Second material has E > 0, pulling in card 2.
    flat = ("*KEYWORD\n*MAT_SEATBELT\n"
            "         7     0.001        10        11       0.0       0.0       0.1       0.0\n"
            "$\n*END\n")
    deck = DynaParser.read_string(flat)
    mat = deck.material(7)
    assert (mat["mpul"], mat["llcid"], mat["ulcid"]) == (0.001, 10, 11)
    assert mat.get("a") is None                      # bending card not read (E = 0)
    assert deck.write_string() == flat               # and not written

    bend = ("*KEYWORD\n*MAT_SEATBELT_TITLE\nbelt\n"
            "         7     0.001        10        11       0.0       0.0       0.1    1000.0\n"
            "       1.0       2.0       4.0       1.0    1020.0    1020.0      0.05\n$\n*END\n")
    deck2 = DynaParser.read_string(bend)
    assert deck2.material(7)["a"] == 1.0             # bending card read (E > 0)
    assert deck2.write_string() == bend


def test_mat_spotweld_and_alias() -> None:
    src = ("*KEYWORD\n*MAT_SPOTWELD\n"
           "         8  7.85e-09  210000.0       0.3     300.0       0.0       0.0       0.0\n"
           "       0.1       0.0       0.0       0.0       0.0       0.0       0.0         0\n"
           "$\n*END\n")
    deck = DynaParser.read_string(src)
    mat = deck.material(8)
    assert (mat["e"], mat["sigy"], mat["efail"]) == (210000.0, 300.0, 0.1)
    assert deck.unsupported_names == [] and deck.write_string() == src
    alias = DynaParser.read_string(src.replace("*MAT_SPOTWELD", "*MAT_100"))
    assert type(alias.material(8)) is type(mat)


def test_mat_nonlinear_elastic_discrete_beam_optional_failure() -> None:
    # Cards 1-3 required; cards 4-5 (failure) optional and omitted here.
    src = ("*KEYWORD\n*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM\n"
           "         9     1e-09        10        11        12         0         0         0\n"
           "        13        14        15         0         0         0\n"
           "       0.0       0.0       0.0       0.0       0.0       0.0\n$\n*END\n")
    deck = DynaParser.read_string(src)
    mat = deck.material(9)
    assert (mat["lcidtr"], mat["lcidts"], mat["lcidtt"]) == (10, 11, 12)
    assert mat.get("ffailr") is None                 # failure cards omitted
    assert deck.unsupported_names == [] and deck.write_string() == src


def test_mat_modified_piecewise_linear_plasticity() -> None:
    src = ("*KEYWORD\n*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY_TITLE\nmod plas\n"
           "        12  7.85e-09  210000.0       0.3     300.0       0.0       0.1       0.0\n"
           "       0.0       0.0         0         0       0.0       0.5       0.3         4\n"
           "       0.0       0.1       0.2       0.0       0.0       0.0       0.0       0.0\n"
           "     300.0     350.0     400.0       0.0       0.0       0.0       0.0       0.0\n"
           "$\n*END\n")
    deck = DynaParser.read_string(src)
    mat = deck.material(12)
    assert mat.title == "mod plas"
    assert (mat["epsthin"], mat["epsmaj"], mat["numint"]) == (0.5, 0.3, 4)
    assert (mat["eps2"], mat["es1"]) == (0.1, 300.0)
    assert deck.unsupported_names == [] and deck.write_string() == src


def test_mat_modified_piecewise_lcss_lcsr_numint_accept_real_form() -> None:
    # LCSS / LCSR / NUMINT are typed F in the manual; a deck may write them as a
    # real ("0.0" for no curve). They must parse without an int() error and keep
    # whichever form was written (real here, integer ids elsewhere).
    src = ("*KEYWORD\n*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY\n"
           "        12  7.85e-09  210000.0       0.3     300.0       0.0       0.1       0.0\n"
           "       0.0       0.0       0.0       0.0       0.0       0.5       0.3       0.0\n"
           "       0.0       0.1       0.2       0.0       0.0       0.0       0.0       0.0\n"
           "     300.0     350.0     400.0       0.0       0.0       0.0       0.0       0.0\n"
           "$\n*END\n")
    deck = DynaParser.read_string(src)                 # no ValueError on '0.0'
    mat = deck.material(12)
    assert mat["lcss"] == 0.0 and mat["numint"] == 0.0
    assert deck.write_string() == src                  # real form preserved


def test_new_discrete_and_foam_materials() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        "*MAT_DAMPER_VISCOUS\n         2      50.0\n"
        "*MAT_S02\n         3      75.0\n*END\n")
    assert deck.material(2).name == "*MAT_DAMPER_VISCOUS" and deck.material(2)["dc"] == 50.0
    assert type(deck.material(3)) is type(deck.material(2))     # S02 alias
    foam = DynaParser.read_string(
        "*KEYWORD\n*MAT_057\n"
        "         5   3.2e-11      10.0        20       0.0       0.0       0.0       0.1\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n*END\n")
    assert foam.material(5).name == "*MAT_057" and foam.material(5)["lcid"] == 20


def test_mat_damage_2_all_five_cards() -> None:
    # MAT_105: *MAT_024's elastoplastic cards plus the CDM card 3 (EPSD/S/DC);
    # card 2 has no VP column here.
    text = ("*KEYWORD\n*MAT_DAMAGE_2\n"
            "         1  7.85e-09  210000.0       0.3     300.0     500.0      0.15       0.0\n"
            "      40.0       5.0       900       901\n"
            "      0.05       1.5       0.4\n"
            "       0.0      0.02      0.05       0.1       0.2       0.3       0.5       1.0\n"
            "     300.0     350.0     400.0     450.0     500.0     550.0     600.0     650.0\n"
            "$\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_DAMAGE_2")[0]
    assert mat.mid == 1
    assert (mat["e"], mat["pr"], mat["sigy"]) == (210000.0, 0.3, 300.0)
    assert (mat["lcss"], mat["lcsr"]) == (900, 901)      # curve ids stay integers
    assert (mat["epsd"], mat["s"], mat["dc"]) == (0.05, 1.5, 0.4)   # the CDM card
    assert mat["eps8"] == 1.0 and mat["es8"] == 650.0
    assert deck.write_string() == text


def test_mat_damage_2_numeric_alias_and_title() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_105_TITLE\nrib cortical\n"
        "         7  7.85e-09  210000.0       0.3     300.0       0.0       0.0       0.0\n"
        "       0.0       0.0         0         0\n"
        "       0.0       0.0       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n*END\n")
    mat = deck.filter("*MAT_105")[0]
    assert mat.title == "rib cortical"
    assert mat.mid == 7


def test_mat_isotropic_elastic_plastic_single_card() -> None:
    # MAT_012 is parameterised by G and BULK, not the usual E/PR pair.
    text = ("*KEYWORD\n*MAT_ISOTROPIC_ELASTIC_PLASTIC\n"
            "         2  7.85e-09   80769.0     250.0    1000.0  175000.0\n$\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_ISOTROPIC_ELASTIC_PLASTIC")[0]
    assert mat.mid == 2
    assert (mat["g"], mat["sigy"], mat["etan"], mat["bulk"]) == (
        80769.0, 250.0, 1000.0, 175000.0)
    assert "e" not in mat.values and "pr" not in mat.values
    assert deck.write_string() == text
    # the numeric alias resolves to the same class, keeping the written name
    alias = DynaParser.read_string(
        "*KEYWORD\n*MAT_012\n         2  7.85e-09   80769.0     250.0\n$\n*END\n")
    mat012 = alias.filter("*MAT_012")[0]
    assert type(mat012).__name__ == "MatIsotropicElasticPlastic"
    assert mat012.name == "*MAT_012"
    assert mat012["sigy"] == 250.0


def test_mat_muscle_two_cards_and_curve_id_form() -> None:
    # MAT_156 card 2: a negative value is |value| = a load-curve id, a non-negative
    # one a constant -- so the written int/real form has to survive the round trip.
    text = ("*KEYWORD\n*MAT_MUSCLE\n"
            "         3  1.06e-09       1.0      10.0       0.5       0.3       5.0      0.01\n"
            "      -100       1.0      -101      -102       0.0\n$\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_MUSCLE")[0]
    assert mat.mid == 3
    assert (mat["sno"], mat["srm"], mat["pis"]) == (1.0, 10.0, 0.5)
    assert (mat["ssm"], mat["cer"], mat["dmp"]) == (0.3, 5.0, 0.01)
    # curve ids keep their integer form, the constant stays real
    assert mat["alm"] == -100 and isinstance(mat["alm"], int)
    assert mat["sfr"] == 1.0 and isinstance(mat["sfr"], float)
    assert (mat["svs"], mat["svr"], mat["ssp"]) == (-101, -102, 0.0)
    assert deck.write_string() == text


# ---------------------------------------------------------------------------
# Cards and options read from the R16 manual (Vol. II)
# ---------------------------------------------------------------------------

def test_mat_elastic_reads_its_modulus_curve_card() -> None:
    # Card 1.1 (manual: "additional card for E < 0"): a negative E makes |E| a
    # load curve of the modulus against the element variable EFUNC names. The
    # card was missing, so a deck carrying it lost EFUNC, CNVT and ITERLM.
    text = ("*KEYWORD\n*MAT_ELASTIC\n"
            "         1  7.85e-09    -900.0       0.3\n"
            "P              0.001         5\n$\n*END\n")
    deck = DynaParser.read_string(text)
    mat = deck.filter("*MAT_ELASTIC")[0]
    assert mat["efunc"] == "P"                # a label, kept verbatim
    assert (mat["cnvt"], mat["iterlm"]) == (0.001, 5)
    assert deck.write_string() == text
    # ... and a positive E leaves the card out again
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC\n         1  7.85e-09  210000.0       0.3\n$\n*END\n"
    ).filter("*MAT_ELASTIC")[0]
    assert len(plain.write()) == 2            # name + card 1


def test_mat_rigid_reads_the_constraint_point() -> None:
    # Card 2 runs to ZSPC: for |CMO| = 2 the constraints act at a point, given
    # by XSPC/YSPC/ZSPC or by the node SPCNID. Those four columns were dropped.
    text = ("*KEYWORD\n*MAT_RIGID\n"
            "         1  7.85e-09  210000.0       0.3\n"
            "       2.0         7         7      1234      10.0      20.0      30.0\n"
            "       0.0       0.0       0.0       0.0       0.0       0.0\n$\n*END\n")
    deck = DynaParser.read_string(text)
    mat = deck.filter("*MAT_RIGID")[0]
    assert mat["spcnid"] == 1234
    assert (mat["xspc"], mat["yspc"], mat["zspc"]) == (10.0, 20.0, 30.0)
    assert deck.write_string() == text


def test_mat_gissmo_card_one_has_an_unused_second_column() -> None:
    # The manual runs MID, --, DTYP, REFSZ, NUMFIP, VOLFRAC. Modelled without
    # the gap, DTYP read what is DTYP's *neighbour* and VOLFRAC fell off the end.
    text = ("*KEYWORD\n*MAT_ADD_DAMAGE_GISSMO\n"
            "         9                   1       2.5         4       0.8\n"
            "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
            "$\n*END\n")
    deck = DynaParser.read_string(text)
    g = deck.filter("*MAT_ADD_DAMAGE_GISSMO")[0]
    assert g["dtyp"] == 1
    assert (g["refsz"], g["numfip"], g["volfrac"]) == (2.5, 4, 0.8)
    assert deck.write_string() == text


def test_mat_seatbelt_2d_option_reads_its_fabric_cards() -> None:
    # The 2D option models the belt with shells, which LS-DYNA turns into a
    # *MAT_FABRIC: card 3 comes with the option, card 4 (GAB) is optional after.
    text = ("*KEYWORD\n*MAT_SEATBELT_2D\n"
            "         1     0.001       100       101       0.0       0.0       0.1       0.0\n"
            "     10000         0     500.0       0.5     100.0      -0.1       0.3       0.3\n"
            "     200.0\n$\n*END\n")
    deck = DynaParser.read_string(text)
    belt = deck.filter("*MAT_SEATBELT")[0]
    assert belt.name == "*MAT_SEATBELT_2D"
    assert (belt["p1doff"], belt["ecoat"], belt["tcoat"]) == (10000, 500.0, 0.5)
    assert (belt["eb"], belt["prba"], belt["gab"]) == (-0.1, 0.3, 200.0)
    assert deck.write_string() == text
    # Without the option neither card exists, and E = 0 leaves card 2 out too.
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_B01\n         1     0.001       100       101\n$\n*END\n"
    ).filter("*MAT_B01")[0]
    assert len(plain.write()) == 2                     # name + card 1


def test_mat_spotweld_damage_failure_cards() -> None:
    # The option adds card 3; DMGOPT = -1 there adds card 3.1, and OPT = 12
    # adds the two user-variable cards. Card 3.1 restates DMGOPT, so the two
    # columns are separate fields -- sharing one would overwrite the -1 flag.
    text = ("*KEYWORD\n*MAT_SPOTWELD_DAMAGE-FAILURE\n"
            "         1  7.85e-09  210000.0       0.3     400.0       0.0       0.0       0.0\n"
            "       0.0    1000.0    1000.0    1000.0   10000.0   10000.0   10000.0        10\n"
            "      0.05        12       0.0       2.5         1       1.0                  -1\n"
            "        11       0.5       0.9         2\n"
            "       1.0       2.0       3.0       4.0       5.0       6.0       7.0       8.0\n"
            "       9.0      10.0      11.0      12.0      13.0      14.0      15.0      16.0\n"
            "$\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    weld = deck.filter("*MAT_SPOTWELD")[0]
    assert (weld["rs"], weld["opt"], weld["dmgopt"]) == (0.05, 12, -1)
    assert (weld["dmgopt31"], weld["fmode"], weld["ttopt"]) == (11, 0.5, 2)
    assert (weld["usrv7"], weld["usrv22"]) == (1.0, 16.0)
    assert deck.write_string() == text


def test_mat_spotweld_without_the_option_stops_at_card_two() -> None:
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_100\n"
        "         1  7.85e-09  210000.0       0.3     400.0\n"
        "       0.0    1000.0\n*END\n"
    ).filter("*MAT_100")[0]
    assert len(plain.write()) == 3                     # name + cards 1-2
    assert "dmgopt" not in plain.values


def test_mat_123_rtcl_card_follows_its_options() -> None:
    # Card 5 is read for PRESTRAIN, RATE and RTCL -- once, however many are on.
    body = ("         1  7.85e-09  210000.0       0.3     250.0       0.0       0.0       0.0\n"
            "       0.0       0.0       900         0       0.0       0.0       0.0         0\n"
            "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
            "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n")
    card5 = "       901       0.1       0.3         2       902       0.5       0.9\n"
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY_RATE_RTCL\n"
        + body + card5 + "*END\n")
    mat = deck.filter("*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY")[0]
    assert (mat["lctsrf"], mat["eps0"], mat["ips"]) == (901, 0.1, 2)
    assert (mat["lcemod"], mat["rfiltf"]) == (902, 0.9)
    assert len(mat.write()) == 6                       # name + 4 cards + card 5
    # ... and no card 5 without one of the three options
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_123\n" + body + "*END\n"
    ).filter("*MAT_123")[0]
    assert len(plain.write()) == 5


def test_mat_081_rcdc_card_belongs_to_the_rcdc_options() -> None:
    # The Wilkins damage card is read for ORTHO_RCDC and ORTHO_RCDC1980 only;
    # it used to be a trailing optional, so a plain *MAT_081 appeared to have it.
    body = ("         1  7.85e-09  210000.0       0.3     250.0       0.0       0.1       0.0\n"
            "       0.0       0.0       900         0       0.2       0.0         0         0\n"
            "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
            "       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n")
    card5 = "       1.0       2.0       3.0       0.1       4.0       5.0       6.0       7.0\n"
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_082_RCDC1980\n" + body + card5 + "$\n*END\n")
    assert deck.unsupported_names == []
    mat = deck.filter("*MAT_082_RCDC1980")[0]
    assert type(mat).__name__ == "MatPlasticityWithDamage"
    assert (mat["alpha"], mat["d0"], mat["l"]) == (1.0, 0.1, 7.0)
    assert deck.write_string().splitlines()[-3] == card5.rstrip("\n")
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_081\n" + body + "*END\n"
    ).filter("*MAT_081")[0]
    assert len(plain.write()) == 5                     # name + 4 cards, no card 5


def test_mat_cable_second_card_follows_iread() -> None:
    # IREAD is the flag that says card 2 follows, so an all-default card 2 under
    # IREAD = 1 is still written -- LS-DYNA would otherwise read the next
    # keyword line in its place.
    text = ("*KEYWORD\n*MAT_CABLE_DISCRETE_BEAM\n"
            "        20     1e-09    5000.0        15      50.0       0.0       0.0         1\n"
            "       0.0       0.0       0.0       0.0       0.0\n$\n*END\n")
    deck = DynaParser.read_string(text)
    mat = deck.filter("*MAT_CABLE_DISCRETE_BEAM")[0]
    assert mat["iread"] == 1
    assert len(mat.write()) == 3
    assert deck.write_string() == text
    plain = DynaParser.read_string(
        "*KEYWORD\n*MAT_071\n        20   1.00E-9    5000.0        15\n$\n*END\n"
    ).filter("*MAT_071")[0]
    assert len(plain.write()) == 2


def test_keyword_options_combine_in_any_order() -> None:
    # LS-DYNA lets a material carry several options at once, in any order, so
    # the registry matches combinations of the declared OPTIONS rather than
    # registering every permutation.
    card = "         1  7.85e-09  210000.0       0.3     250.0\n"
    for name in ("*MAT_PIECEWISE_LINEAR_PLASTICITY_MIDFAIL_2D",
                 "*MAT_PIECEWISE_LINEAR_PLASTICITY_2D_MIDFAIL",
                 "*MAT_024_STOCHASTIC",
                 "*MAT_024_LOG_INTERPOLATION_MIDFAIL_2D"):
        deck = DynaParser.read_string(f"*KEYWORD\n{name}\n{card}*END\n")
        assert deck.unsupported_names == [], name
        mat = deck.filter(name)[0]
        assert type(mat).__name__ == "MatPiecewiseLinearPlasticity", name
        assert mat.name == name                        # the written name is kept
        assert mat["sigy"] == 250.0
    # _TITLE still comes last, after the options
    titled = DynaParser.read_string(
        "*KEYWORD\n*MAT_024_MIDFAIL_TITLE\nfloor pan\n" + card + "*END\n")
    assert titled.filter("*MAT_024_MIDFAIL_TITLE")[0].title == "floor pan"


def test_an_unmodelled_relative_stays_unsupported() -> None:
    # Option matching must not swallow a different material whose name happens
    # to start with a supported one: *MAT_004 is not *MAT_ELASTIC with options.
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC_PLASTIC_THERMAL\n"
        "         1  7.85e-09\n*END\n")
    assert deck.unsupported_names == ["*MAT_ELASTIC_PLASTIC_THERMAL"]


def test_every_material_of_a_block_is_read() -> None:
    # A keyword's data may come in block form; the second material used to be
    # dropped without a word.
    deck = DynaParser.read_string(
        "*KEYWORD\n*MAT_ELASTIC_TITLE\nsteel\n"
        "         1   7.85E-9   2.10E+5      0.30\n"
        "alu\n"
        "         2   2.70E-9   7.00E+4      0.33\n*END\n")
    mats = deck.filter("*MAT_ELASTIC")
    assert [(m.mid, m.title) for m in mats] == [(1, "steel"), (2, "alu")]
    back = DynaParser.read_string(deck.write_string())
    assert [m.mid for m in back.filter("*MAT_ELASTIC")] == [1, 2]
