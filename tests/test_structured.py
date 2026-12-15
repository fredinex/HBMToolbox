"""*PART / *SECTION_* / *HOURGLASS structured-card parsing and options."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_part_heading_and_fields() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART\nfemur cortical\n"
        "         5         2         7\n*END\n"
    )
    part = deck.filter("*PART")[0]
    assert part.title == "femur cortical"
    assert (part["pid"], part["secid"], part["mid"]) == (5, 2, 7)
    # Unspecified trailing fields stay blank (not zero-filled).
    assert part["eosid"] is None


def test_section_shell_title_option() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SECTION_SHELL_TITLE\nskin\n"
        "         2         2       1.0         3\n"
        "       1.5       1.5       1.5       1.5\n*END\n"
    )
    section = deck.filter("*SECTION_SHELL")[0]
    assert section.name == "*SECTION_SHELL_TITLE"   # option preserved on the name
    assert section.title == "skin"
    assert section["elform"] == 2
    assert section["shrf"] == 1.0
    assert section["nip"] == 3
    assert section["t1"] == 1.5
    # Round-trips with the _TITLE option intact.
    assert "*SECTION_SHELL_TITLE" in deck.write_string()


def test_part_contact_option() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART_CONTACT\ncontact part\n"
        "         5         2         3\n"
        "       0.2       0.2\n*END\n"
    )
    part = deck.filter("*PART")[0]
    assert part.name == "*PART_CONTACT"
    assert part.is_contact
    assert part["pid"] == 5
    assert part["fs"] == 0.2          # contact card parsed
    assert deck.unsupported_names == []


def test_part_plain_has_no_contact_card() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*PART\np\n         5         2         3\n*END\n"
    )
    part = deck.filter("*PART")[0]
    assert not part.is_contact
    assert part.write() == ["*PART", "p", "         5         2         3"]


def test_part_inertia_option_cards() -> None:
    # IRCS = 1 pulls in the fourth (local-system) inertia card.
    src = (
        "*KEYWORD\n*PART_INERTIA\nrigid body\n"
        "         1         2         3         0         0         0         0         0\n"
        "       0.0       0.0       0.0       1.0         1       999\n"
        "       3.0       0.0       0.0       2.0       0.0       1.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0        99\n*END\n"
    )
    deck = DynaParser.read_string(src)
    part = deck.filter("*PART")[0]
    assert part.is_inertia and not part.is_contact and not part.is_print
    assert (part["tm"], part["ircs"], part["nodeid"]) == (1.0, 1, 999)
    assert part["ixx"] == 3.0 and part["izz"] == 1.0
    assert part["cid"] == 99                    # local-system card read (IRCS = 1)
    assert deck.unsupported_names == []
    assert deck.write_string() == src           # exact round-trip


def test_part_inertia_without_local_card_when_ircs_zero() -> None:
    # IRCS = 0: only the three inertia cards, no local-system card.
    src = (
        "*KEYWORD\n*PART_INERTIA\nbody\n"
        "         1         2         3         0         0         0         0         0\n"
        "       5.0       0.0       0.0       1.0         0         0\n"
        "       3.0       0.0       0.0       2.0       0.0       1.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    part = deck.filter("*PART")[0]
    assert part["xc"] == 5.0 and part.get("cid") is None
    assert deck.write_string() == src


def test_part_print_option() -> None:
    src = (
        "*KEYWORD\n*PART_PRINT\nprinted part\n"
        "         5         2         3         0         0         0         0         0\n"
        "         1\n*END\n"
    )
    deck = DynaParser.read_string(src)
    part = deck.filter("*PART")[0]
    assert part.is_print and part["prbf"] == 1
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_part_inertia_contact_combined() -> None:
    # Combined options read in card order (INERTIA then CONTACT), name-order aside.
    src = (
        "*KEYWORD\n*PART_INERTIA_CONTACT\ncombo\n"
        "         1         2         3         0         0         0         0         0\n"
        "       5.0       0.0       0.0       1.0         0         0\n"
        "       3.0       0.0       0.0       2.0       0.0       1.0\n"
        "       0.0       0.0       0.0       0.0       0.0       0.0\n"
        "       0.1       0.1       0.0       0.0       0.0       0.0       0.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    part = deck.filter("*PART")[0]
    assert part.is_inertia and part.is_contact
    assert part["tm"] == 1.0 and part["fs"] == 0.1
    assert deck.write_string() == src


def test_multiple_sections_under_one_keyword() -> None:
    src = (
        "*KEYWORD\n*SECTION_SHELL\n"
        "         2         2       1.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "         3         2       1.0         5\n"
        "       2.0       2.0       2.0       2.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    sections = deck.filter("*SECTION_SHELL")
    # Both definitions are parsed (not lost)...
    assert [s["secid"] for s in sections] == [2, 3]
    assert sections[1]["nip"] == 5
    # ...and re-grouped under one keyword line on write.
    assert deck.write_string() == src
    assert deck.write_string().count("*SECTION_SHELL") == 1


def test_section_shell_misc_option() -> None:
    src = (
        "*KEYWORD\n*SECTION_SHELL_MISC\n"
        "         2         2       1.0         3\n"
        "       1.5       1.5       1.5       1.5\n"
        "       0.9\n*END\n"
    )
    deck = DynaParser.read_string(src)
    section = deck.filter("*SECTION_SHELL")[0]
    assert section.name == "*SECTION_SHELL_MISC"   # option preserved on the name
    assert section.is_misc
    assert section["thkscl"] == 0.9                # the extra MISC card is parsed
    assert deck.unsupported_names == []
    # The THKSCL card round-trips, and a plain *SECTION_SHELL does not gain it.
    assert deck.write_string() == src
    plain = DynaParser.read_string(
        "*KEYWORD\n*SECTION_SHELL\n         2         2       1.0         3\n"
        "       1.5       1.5       1.5       1.5\n*END\n"
    ).filter("*SECTION_SHELL")[0]
    assert not plain.is_misc
    assert len(plain.write()) == 3                 # keyword + 2 cards only


def test_section_shell_icomp_angle_cards() -> None:
    # ICOMP=1 adds ceil(NIP/8) angle cards (material angle per integration point).
    src = (
        "*KEYWORD\n*SECTION_SHELL\n"
        "         2         2       1.0         3       0.0       0.0         1\n"
        "       1.5       1.5       1.5       1.5\n"
        "       0.0      45.0      90.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    section = deck.filter("*SECTION_SHELL")[0]
    assert section["icomp"] == 1
    assert section.angles == [0.0, 45.0, 90.0]   # one angle per integration point
    assert deck.unsupported_names == []
    assert deck.write_string() == src            # angle cards round-trip


def test_section_shell_icomp_multiple_angle_cards() -> None:
    # NIP=10 -> ceil(10/8) = 2 angle cards (8 values, then 2).
    src = (
        "*KEYWORD\n*SECTION_SHELL\n"
        "         5         2       1.0        10       0.0       0.0         1\n"
        "       1.0       1.0       1.0       1.0\n"
        "       0.0      10.0      20.0      30.0      40.0      50.0      60.0      70.0\n"
        "      80.0      90.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    assert deck.filter("*SECTION_SHELL")[0].angles == [float(x) for x in range(0, 100, 10)]
    assert deck.write_string() == src


def test_section_shell_icomp_nip_zero_defaults_to_two() -> None:
    # NIP=0 (or blank) means 2 integration points, so ICOMP=1 still has one
    # angle card carrying two values.
    src = (
        "*KEYWORD\n*SECTION_SHELL\n"
        "         4         9       1.0         0       1.0       0.0         1         0\n"
        "       3.0       3.0       3.0       3.0\n"
        "       0.0      90.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    section = deck.filter("*SECTION_SHELL")[0]
    assert section["nip"] == 0
    assert section.angles == [0.0, 90.0]
    assert deck.write_string() == src


def test_section_shell_mixed_icomp_under_one_keyword() -> None:
    # A composite section (variable-length) followed by a plain one must split
    # correctly despite the angle cards making definitions differ in length.
    src = (
        "*KEYWORD\n*SECTION_SHELL\n"
        "         2         2       1.0         3       0.0       0.0         1\n"
        "       1.5       1.5       1.5       1.5\n"
        "       0.0      45.0      90.0\n"
        "         3         2       1.0         3\n"
        "       2.0       2.0       2.0       2.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    sections = deck.filter("*SECTION_SHELL")
    assert [s["secid"] for s in sections] == [2, 3]
    assert sections[0].angles == [0.0, 45.0, 90.0]
    assert sections[1].angles == []
    assert deck.write_string() == src


def test_section_discrete() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*SECTION_DISCRETE\n         9         0     100.0\n       0.0       0.0\n*END\n"
    )
    section = deck.filter("*SECTION_DISCRETE")[0]
    assert section["secid"] == 9
    assert section["kd"] == 100.0
    assert deck.unsupported_names == []


def test_section_beam_integrated() -> None:
    # ELFORM = 1 (default Hughes-Liu): card 2 holds the nodal thicknesses.
    src = (
        "*KEYWORD\n*SECTION_BEAM\n"
        "         1         1       1.0       2.0\n"
        "       2.0       2.0       3.0       3.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    section = deck.filter("*SECTION_BEAM")[0]
    assert (section["secid"], section["elform"]) == (1, 1)
    assert (section["ts1"], section["tt1"]) == (2.0, 3.0)
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_section_beam_resultant() -> None:
    # ELFORM = 2 (Belytschko-Schwer resultant): card 2 is A ISS ITT J SA IST ITORM.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SECTION_BEAM\n"
        "         5         2       1.0       2.0\n"
        "      10.0       1.0       2.0       0.5       3.0\n*END\n"
    )
    section = deck.filter("*SECTION_BEAM")[0]
    assert section["elform"] == 2
    assert (section["a"], section["iss"], section["sas"]) == (10.0, 1.0, 3.0)
    assert deck.unsupported_names == []


def test_section_beam_warped_has_third_card() -> None:
    # ELFORM = 12 adds a third card (YS ZS IYR IZR IRR IW IWR).
    src = (
        "*KEYWORD\n*SECTION_BEAM\n"
        "         7        12       1.0       2.0\n"
        "       1.0       2.0       3.0       4.0       5.0\n"
        "      10.0      20.0      30.0      40.0      50.0      60.0      70.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    section = deck.filter("*SECTION_BEAM")[0]
    assert section["a"] == 1.0
    assert (section["ys"], section["iwr"]) == (10.0, 70.0)
    assert deck.write_string() == src


def test_section_beam_title_option() -> None:
    src = (
        "*KEYWORD\n*SECTION_BEAM_TITLE\nrib beam\n"
        "         1         1       1.0       2.0\n"
        "       2.0       2.0       3.0       3.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    section = deck.filter("*SECTION_BEAM")[0]
    assert section.name == "*SECTION_BEAM_TITLE"
    assert section.title == "rib beam"
    assert deck.write_string() == src


def test_section_beam_mixed_elforms_under_one_keyword() -> None:
    # Definitions with different card counts (ELFORM 1 = 2 cards, ELFORM 12 =
    # 3 cards) must be split correctly under one keyword block.
    deck = DynaParser.read_string(
        "*KEYWORD\n*SECTION_BEAM\n"
        "         1         1       1.0       2.0\n"
        "       2.0       2.0       3.0       3.0\n"
        "         7        12       1.0       2.0\n"
        "       1.0       2.0       3.0       4.0       5.0\n"
        "      10.0      20.0      30.0      40.0      50.0      60.0      70.0\n*END\n"
    )
    sections = deck.filter("*SECTION_BEAM")
    assert [s["secid"] for s in sections] == [1, 7]
    assert sections[1]["ys"] == 10.0
    assert deck.write_string().count("*SECTION_BEAM") == 1


def test_hourglass_fields() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*HOURGLASS\n         3         4       0.1\n*END\n"
    )
    hg = deck.filter("*HOURGLASS")[0]
    assert (hg["hgid"], hg["ihq"], hg["qm"]) == (3, 4, 0.1)


def test_constrained_spotweld_options() -> None:
    # Base weld: one card. _ID prepends WID; _FILTERED_FORCE appends NF/TW.
    base = ("*KEYWORD\n*CONSTRAINED_SPOTWELD\n"
            "       100       200       0.0       0.0       0.0       0.0       0.0       0.0\n"
            "*END\n")
    deck = DynaParser.read_string(base)
    sw = deck.filter("*CONSTRAINED_SPOTWELD")[0]
    assert (sw["n1"], sw["n2"]) == (100, 200)
    assert not sw.is_id and not sw.is_filtered
    assert deck.write_string() == base

    combo = ("*KEYWORD\n*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE\n"
             "         5\n"
             "       300       400    1000.0     500.0       0.0       0.0       0.0       0.0\n"
             "        10       1.5\n*END\n")
    d2 = DynaParser.read_string(combo)
    sw2 = d2.filter("*CONSTRAINED_SPOTWELD")[0]
    assert sw2.is_id and sw2.is_filtered
    assert (sw2["wid"], sw2["sn"], sw2["nf"], sw2["tw"]) == (5, 1000.0, 10, 1.5)
    assert d2.unsupported_names == [] and d2.write_string() == combo


def test_rigidwall_planar_and_id() -> None:
    src = ("*KEYWORD\n*RIGIDWALL_PLANAR_ID\n"
           "        42\n"
           "         3         0         0       0.0       0.0       0.0       0.0\n"
           "       0.0       0.0       0.0     100.0       0.0       0.0       0.1       0.0\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    wall = deck.filter("*RIGIDWALL_PLANAR")[0]
    assert wall.is_id and wall["rwid"] == 42
    assert (wall["nsid"], wall["xh"], wall["fric"]) == (3, 100.0, 0.1)
    assert deck.unsupported_names == [] and deck.write_string() == src


def test_rigidwall_planar_options_carry_their_cards() -> None:
    """Every option was an unsupported keyword, and so dropped on write.

    A moving wall left the deck entirely. The cards come in the manual's
    order whatever order the options appear in the name -- the manual says so
    outright -- so a wall written MOVING_FINITE reads its FINITE card first.
    """
    src = ("*KEYWORD\n*RIGIDWALL_PLANAR_MOVING_FINITE_ID\n"
           "         7\n"
           "         0         0         0       0.0       0.0       0.0       1.0\n"
           "       0.0       0.0       0.0       0.0       0.0       1.0       0.2      -5.0\n"
           "     100.0     200.0       0.0     500.0     300.0\n"
           "      75.0     -15.0\n*END\n")
    deck = DynaParser.read_string(src)
    assert deck.unsupported_names == []

    wall = deck.filter("*RIGIDWALL_PLANAR_MOVING_FINITE_ID")[0]
    assert wall["rwid"] == 7
    assert (wall["lenl"], wall["lenm"]) == (500.0, 300.0)     # the FINITE card
    assert (wall["mass"], wall["v0"]) == (75.0, -15.0)        # ... then MOVING
    assert wall.extra == []
    assert deck.write_string() == src


def test_rigidwall_planar_option_order_in_the_name_does_not_matter() -> None:
    """"The ordering of the options in the keyword name is unimportant"."""
    cards = ("         0         0         0       0.0       0.0       0.0       1.0\n"
             "       0.0       0.0       0.0       0.0       0.0       1.0       0.2       0.0\n"
             "     100.0     200.0       0.0     500.0     300.0\n"
             "      75.0     -15.0\n")
    walls = [DynaParser.read_string(f"*KEYWORD\n{name}\n{cards}*END\n")
             .filter(name)[0]
             for name in ("*RIGIDWALL_PLANAR_FINITE_MOVING",
                          "*RIGIDWALL_PLANAR_MOVING_FINITE")]
    assert walls[0].values == walls[1].values


def test_a_rigidwall_with_no_options_is_unchanged() -> None:
    """The two base cards, and nothing read after them."""
    src = ("*KEYWORD\n*RIGIDWALL_PLANAR\n"
           "         3         0         0       0.0       0.0       0.0       0.0\n"
           "       0.0       0.0       0.0     100.0       0.0       0.0       0.1       0.0\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    wall = deck.filter("*RIGIDWALL_PLANAR")[0]
    assert wall.values.get("mass") is None and wall.values.get("lenl") is None
    assert deck.write_string() == src


def test_element_seatbelt_slipring_optional_card2() -> None:
    # A plain slip ring is one card; the friction card 2 round-trips only when present.
    one = ("*KEYWORD\n*ELEMENT_SEATBELT_SLIPRING\n"
           "         1       100       101       0.3       500       0.0       0.0         0\n"
           "*END\n")
    deck = DynaParser.read_string(one)
    sr = deck.filter("*ELEMENT_SEATBELT_SLIPRING")[0]
    assert (sr["sbsrid"], sr["sbid1"], sr["fc"]) == (1, 100, 0.3)
    assert len(sr.write()) == 2                         # name + card 1 only
    assert deck.write_string() == one


def test_define_friction_pairs() -> None:
    src = ("*KEYWORD\n*DEFINE_FRICTION\n"
           "         1       0.3       0.2       0.0       0.0         0\n"
           "         5         6       0.4       0.3       0.0       0.0PART      PART\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    fr = deck.filter("*DEFINE_FRICTION")[0]
    assert fr.id == 1 and fr.header["fs_d"] == 0.3
    assert len(fr.pairs) == 1
    assert (fr.pairs[0]["pidi"], fr.pairs[0]["ptypei"]) == (5, "PART")
    assert deck.unsupported_names == [] and deck.write_string() == src


def test_define_friction_float_icnep() -> None:
    # Some preprocessors write the integer ICNEP flag in float form ("0.0");
    # LS-DYNA accepts it, so we read it as int and write it back as int.
    src = ("*KEYWORD\n*DEFINE_FRICTION\n"
           "         1       0.3       0.2       0.0       0.0       0.0\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    fr = deck.filter("*DEFINE_FRICTION")[0]
    assert fr.header["icnep"] == 0 and isinstance(fr.header["icnep"], int)
    assert deck.unsupported_names == []
    assert deck.write_string().splitlines()[2].split()[-1] == "0"


def test_part_averaged_option_is_a_flag_without_a_card() -> None:
    # OPTION5 AVERAGED adds no card (manual Vol. I, *PART card summary lists cards
    # only for INERTIA/REPOSITION/CONTACT/PRINT/ATTACHMENT_NODES/FIELD): the block
    # is a plain part, with the option carried in the name.
    text = ("*KEYWORD\n*PART_AVERAGED\ncable part\n"
            "         5         2         3\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    part = deck.filter("*PART")[0]
    assert part.name == "*PART_AVERAGED"
    assert part.is_averaged
    assert not (part.is_contact or part.is_inertia or part.is_print)
    assert part["pid"] == 5
    assert part.write() == ["*PART_AVERAGED", "cable part",
                            "         5         2         3"]
    assert deck.write_string() == text


def test_part_options_resolve_in_any_order() -> None:
    # The manual allows the options in any order on the *PART card, so
    # *PART_CONTACT_INERTIA is the same keyword as *PART_INERTIA_CONTACT. The
    # cards are always read/written in LS-DYNA card order (inertia before contact)
    # whatever order the name uses.
    cards = ("         5         2         3\n"
             "       0.0       0.0       0.0      1.05         0         0\n"
             "       1.0       0.0       0.0       2.0       0.0       3.0\n"
             "       0.0       0.0       0.0       0.0       0.0       0.0\n"
             "       0.3       0.3       0.0       0.0       0.0       1.0       1.0\n")
    for name in ("*PART_INERTIA_CONTACT", "*PART_CONTACT_INERTIA"):
        text = f"*KEYWORD\n{name}\np\n{cards}*END\n"
        deck = DynaParser.read_string(text)
        assert deck.unsupported_names == [], name
        part = deck.filter("*PART")[0]
        assert part.is_inertia and part.is_contact, name
        assert part["tm"] == 1.05 and part["fs"] == 0.3, name   # both cards parsed
        assert deck.write_string() == text, name


def test_part_averaged_combines_with_the_other_options() -> None:
    text = ("*KEYWORD\n*PART_PRINT_AVERAGED\np\n"
            "         5         2         3\n"
            "         1\n*END\n")
    deck = DynaParser.read_string(text)
    assert deck.unsupported_names == []
    part = deck.filter("*PART")[0]
    assert part.is_averaged and part.is_print
    assert part["prbf"] == 1
    assert deck.write_string() == text


def test_a_block_of_spot_welds_keeps_every_weld() -> None:
    """A spot weld is a nodal pair and a deck has thousands of them.

    LS-DYNA reads card sets until the next keyword, and a pre-processor writes
    them under one keyword line. Read as a single weld, every one after the
    first was dropped on read and gone from the written deck -- silently,
    because nothing about a block of welds says how many there should be.
    """
    src = ("*KEYWORD\n*CONSTRAINED_SPOTWELD\n"
           "       100       200\n"
           "       101       201\n"
           "       102       202\n*END\n")
    deck = DynaParser.read_string(src)

    welds = deck.filter("*CONSTRAINED_SPOTWELD")
    assert len(welds) == 3
    assert [w["n1"] for w in welds] == [100, 101, 102]
    assert deck.write_string() == src


def test_a_block_of_spot_welds_counts_the_option_cards_per_weld() -> None:
    """With _ID and _FILTERED_FORCE a weld is three lines, not one."""
    src = ("*KEYWORD\n*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE\n"
           "         5\n"
           "       300       400\n"
           "        10       1.5\n"
           "         6\n"
           "       301       401\n"
           "        11       2.5\n*END\n")
    deck = DynaParser.read_string(src)

    welds = deck.filter("*CONSTRAINED_SPOTWELD_ID_FILTERED_FORCE")
    assert [(w["wid"], w["n1"], w["nf"]) for w in welds] == [(5, 300, 10), (6, 301, 11)]
    assert deck.write_string() == src


def test_a_block_of_cross_sections_keeps_every_section() -> None:
    """Without _ID a section *is* its position among them.

    That is what secforc reports it under, and what a *MAT_SPOTWELD or a Tibia
    Index names to find it -- so dropping the second section does not only lose
    it, it moves every section after it into an id that is not its own.
    """
    src = ("*KEYWORD\n*DATABASE_CROSS_SECTION_PLANE\n"
           "         1       0.0       0.0       0.0       1.0       0.0       0.0\n"
           "       0.0       1.0       0.0       0.0       0.0       0.0\n"
           "         2       0.0       0.0       0.0       1.0       0.0       0.0\n"
           "       0.0       1.0       0.0       0.0       0.0       0.0\n*END\n")
    deck = DynaParser.read_string(src)

    planes = deck.filter("*DATABASE_CROSS_SECTION_PLANE")
    assert [p["psid"] for p in planes] == [1, 2]
    assert deck.write_string() == src

    sets = ("*KEYWORD\n*DATABASE_CROSS_SECTION_SET\n"
            "         1         2         3         4         5         6\n"
            "         7         8         9        10        11        12\n*END\n")
    deck = DynaParser.read_string(sets)
    assert len(deck.filter("*DATABASE_CROSS_SECTION_SET")) == 2
    assert deck.write_string() == sets


def test_a_block_of_parts_keeps_every_part() -> None:
    """LS-DYNA reads *PART card sets until the next keyword; so does this.

    Read as a single part, the rest never entered the model -- not in
    ``deck.parts``, not in the graph, not renumbered with the others -- while
    their text sat in the first part's unmodelled cards and came back
    re-indented.
    """
    src = ("*KEYWORD\n*PART\n"
           "femur cortical\n         1         1         1\n"
           "femur trabecular\n         2         2         2\n"
           "patella\n         3         3         3\n*END\n")
    deck = DynaParser.read_string(src)

    parts = deck.filter("*PART")
    assert [p["pid"] for p in parts] == [1, 2, 3]
    assert [p.title for p in parts] == ["femur cortical", "femur trabecular",
                                        "patella"]
    # In the model, not merely in the text: every one is reachable by its id.
    assert [deck.part(pid)["secid"] for pid in (1, 2, 3)] == [1, 2, 3]
    # A part carries a mandatory heading, so they are written one per keyword
    # line rather than merged back into the block they arrived in.
    written = deck.write_string()
    assert written.count("*PART") == 3
    assert "femur trabecular" in written.splitlines()


def test_a_block_of_parts_counts_the_cards_each_option_adds() -> None:
    # Where one part ends and the next begins depends on the options: _INERTIA
    # adds three cards and a fourth when IRCS = 1, _CONTACT one more.
    src = ("*KEYWORD\n*PART_INERTIA_CONTACT\n"
           "first\n         1         2         3\n"
           "       0.0       0.0       0.0       1.0         1       999\n"
           "       3.0       0.0       0.0       2.0       0.0       1.0\n"
           "       0.0       0.0       0.0       0.0       0.0       0.0\n"
           "       0.0       0.0       0.0       0.0       0.0       0.0        99\n"
           "       0.1       0.1       0.0       0.0       0.0       0.0       0.0\n"
           "second\n         4         5         6\n"
           "       0.0       0.0       0.0       2.0         0         0\n"
           "       9.0       0.0       0.0       8.0       0.0       7.0\n"
           "       0.0       0.0       0.0       0.0       0.0       0.0\n"
           "       0.2       0.2       0.0       0.0       0.0       0.0       0.0\n"
           "*END\n")
    deck = DynaParser.read_string(src)

    first, second = deck.filter("*PART")
    assert (first["pid"], first["cid"], first["fs"]) == (1, 99, 0.1)
    # The second part has IRCS = 0, so it has no local-system card to skip.
    assert (second["pid"], second["tm"], second["ixx"]) == (4, 2.0, 9.0)
    assert second.get("cid") is None and second["fs"] == 0.2
    assert deck.unsupported_names == []


def test_a_cards_trailing_a_part_stay_with_it() -> None:
    # A line the class does not model is not a heading: without a part card
    # under it, it belongs to the part it follows (where it has always gone),
    # not to a part of its own.
    src = ("*KEYWORD\n*PART\n"
           "solitary\n         1         1         1\n"
           "       0.0       0.0       0.0       0.0       0.0       0.0       0.0\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    parts = deck.filter("*PART")
    assert len(parts) == 1
    assert deck.write_string() == src


def test_the_part_contact_card_keeps_its_eighth_column() -> None:
    # CPARM8 is column 8 of the manual's card 8; a seven-column card dropped it
    # on write, and it is what turns beam-to-beam contact off for the part.
    src = ("*KEYWORD\n*PART_CONTACT\ncontact part\n"
           "         1         1         1\n"
           "       0.3       0.2       0.0       0.0       1.5       1.0       1.0"
           "         2\n*END\n")
    deck = DynaParser.read_string(src)
    part = deck.filter("*PART")[0]
    assert part["cparm8"] == 2
    assert deck.write_string() == src


# --------------------------------------------------------------------------- #
# Integration rules, part moves and perturbations
# --------------------------------------------------------------------------- #

def _c10(*values) -> str:
    """One card of ten-column fields; an empty string leaves a column blank."""
    return "".join(f"{value:>10}" for value in values).rstrip() + "\n"


def test_an_integration_shell_rule_reads_one_card_per_point() -> None:
    src = ("*KEYWORD\n*INTEGRATION_SHELL\n" + _c10(7, 3)
           + _c10(-1.0, 0.25, 11) + _c10(0.0, 0.5, 12) + _c10(1.0, 0.25, 11)
           + "*END\n")
    deck = DynaParser.read_string(src)
    rule = deck.filter("*INTEGRATION_SHELL")[0]
    assert (rule.irid, rule.nip) == (7, 3)
    assert [row["wf"] for row in rule.rows("point")] == [0.25, 0.5, 0.25]
    assert deck.write_string() == src


def test_equally_spaced_points_have_no_cards_to_read() -> None:
    # ESOP = 1 asks LS-DYNA to space them itself, so the next keyword follows
    # card 1 directly -- and a reader that expected NIP cards would eat it.
    src = ("*KEYWORD\n*INTEGRATION_SHELL\n" + _c10(7, 5, 1)
           + "*INTEGRATION_SHELL\n" + _c10(8, 2, 1) + "*END\n")
    deck = DynaParser.read_string(src)
    assert [rule.irid for rule in deck.filter("*INTEGRATION_SHELL")] == [7, 8]
    # Written back the two share one keyword line, as consecutive definitions of
    # a groupable keyword do; what matters is that they are still two rules.
    out = deck.write_string()
    assert out.count("*INTEGRATION_SHELL") == 1
    assert [rule.irid for rule in
            DynaParser.read_string(out).filter("*INTEGRATION_SHELL")] == [7, 8]


def test_a_standard_beam_section_replaces_the_point_cards() -> None:
    src = ("*KEYWORD\n*INTEGRATION_BEAM\n" + _c10(8, 0, 0.0, 1, 2)
           + _c10(10.0, 5.0, 1.0, 1.0) + "*END\n")
    deck = DynaParser.read_string(src)
    rule = deck.filter("*INTEGRATION_BEAM")[0]
    assert rule.icst == 1 and rule.rows("point") == []
    assert rule.rows("section")[0]["d2"] == 5.0
    assert deck.write_string() == src


def test_a_section_reaches_its_integration_rule_by_a_negative_qr() -> None:
    # The one place a *SECTION_ card holds an id that is not its own, and the
    # sign is what says so: 3.0 is a quadrature rule, -7 is a rule id.
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n*INTEGRATION_SHELL\n" + _c10(7, 1) + _c10(0.0, 1.0)
        + "*SECTION_SHELL\n" + _c10(3, 2, 0.0, 3, 0.0, -7) + _c10(1.0, 1.0, 1.0, 1.0)
        + "*END\n")
    section = deck.filter("*SECTION_SHELL")[0]
    assert section.values["qr"] == -7
    report = ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.INTEGRATION])
    assert report.complete
    assert deck.filter("*INTEGRATION_SHELL")[0].irid == 107
    assert section.values["qr"] == -107                  # the sign is kept
    # ... and a positive QR is a rule number, which no remap may touch.
    plain = DynaParser.read_string(
        "*KEYWORD\n*SECTION_SHELL\n" + _c10(3, 2, 0.0, 3, 0.0, 3)
        + _c10(1.0, 1.0, 1.0, 1.0) + "*END\n")
    ids.remap_ids(plain.keywords, ids.offset(100), kinds=[ids.INTEGRATION])
    assert plain.filter("*SECTION_SHELL")[0].values["qr"] == 3


def test_part_move_names_a_part_or_a_part_set_by_its_flag() -> None:
    from HBMToolbox.DynaParser.model import ids

    src = ("*KEYWORD\n*PART_MOVE\n"
           "       7             0.0             0.0            25.0\n"
           "       9             0.0             0.0            25.0               1\n"
           "*END\n")
    deck = DynaParser.read_string(src)
    by_part, by_set = deck.filter("*PART_MOVE")
    assert (by_part.pid, by_part.zmov) == (7, 25.0)
    assert by_set.ifset == 1
    assert deck.write_string() == src
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.PART])
    assert (by_part.pid, by_set.pid) == (107, 9)         # the set id stayed put


def test_a_negative_part_move_cid_is_a_vector_not_a_coordinate_system() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n*PART_MOVE\n"
        "       7             0.0             0.0            25.0      -4\n*END\n")
    move = deck.filter("*PART_MOVE")[0]
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.COORDINATE])
    assert move.cid == -4                                # not a coordinate system
    ids.remap_ids(deck.keywords, ids.offset(100), kinds=[ids.VECTOR])
    assert move.cid == -104                              # ... a vector, sign kept


def test_a_perturbation_reads_the_card_its_type_asks_for() -> None:
    # TYPE, not the keyword name, decides what follows -- and a harmonic field
    # takes as many cards as the deck wrote.
    src = ("*KEYWORD\n*PERTURBATION_NODE\n" + _c10(1, 9, 1.0, 7)
           + _c10(0.1, 10.0, 0.0, 10.0, 0.0, 0.0, 0.0)
           + _c10(0.2, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0)
           + "*PERTURBATION_MAT\n" + _c10(4, 7, 1.0, 5, 0, 0)
           + _c10(2, 1.0, 1.0, 0)
           + _c10(1, 0.5, 0.0, 0.0) + _c10(1, 0.5, 0.0, 0.0) + _c10(1, 0.5, 0.0, 0.0)
           + "*END\n")
    deck = DynaParser.read_string(src)
    node = deck.filter("*PERTURBATION_NODE")[0]
    material = deck.filter("*PERTURBATION_MAT")[0]
    assert [row["ampl"] for row in node.rows("harmonic")] == [0.1, 0.2]
    # A 3D product field describes each axis with a correlation function of
    # its own, so CSTYPE = 2 asks for three cards where CSTYPE = 1 asks for one.
    assert material.cstype == 2 and len(material.rows("correlation")) == 3
    assert deck.write_string() == src


def test_two_perturbations_in_one_block_are_both_read() -> None:
    # A block holds as many definitions as the deck wrote, except for the
    # harmonic form, whose cards run to the next keyword and so cannot be
    # followed by another definition at all. Reading only the first dropped the
    # second on write.
    src = ("*KEYWORD\n*PERTURBATION_NODE\n" + _c10(2, 9) + _c10(1.0)
           + _c10(2, 11) + _c10(2.0) + "*END\n")
    deck = DynaParser.read_string(src)
    assert [kw.nsid for kw in deck.filter("*PERTURBATION_NODE")] == [9, 11]
    # Written back they take a keyword line each -- one block could not be read
    # back as two definitions for every type.
    out = deck.write_string()
    assert out.count("*PERTURBATION_NODE") == 2
    assert [kw.nsid for kw in
            DynaParser.read_string(out).filter("*PERTURBATION_NODE")] == [9, 11]


def test_a_harmonic_perturbation_takes_the_rest_of_its_block() -> None:
    src = ("*KEYWORD\n*PERTURBATION_NODE\n" + _c10(1, 9, 1.0, 7)
           + _c10(0.1, 10.0) + _c10(0.2, 20.0) + _c10(0.3, 30.0) + "*END\n")
    deck = DynaParser.read_string(src)
    (node,) = deck.filter("*PERTURBATION_NODE")
    assert [row["ampl"] for row in node.rows("harmonic")] == [0.1, 0.2, 0.3]
    assert deck.write_string() == src


def test_a_perturbed_node_set_and_shell_set_follow_a_renumber() -> None:
    from HBMToolbox.DynaParser.model import ids

    deck = DynaParser.read_string(
        "*KEYWORD\n*PERTURBATION_NODE\n" + _c10(2, 9) + _c10(1.0)
        + "*PERTURBATION_SHELL_THICKNESS\n" + _c10(2, 5) + _c10(1.0) + "*END\n")
    report = ids.remap_ids(deck.keywords, ids.offset(100))
    assert report.complete
    assert deck.filter("*PERTURBATION_NODE")[0].nsid == 109
    assert deck.filter("*PERTURBATION_SHELL_THICKNESS")[0].eid == 105


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)


_INERTIA_NODES = ("*NODE\n"
                  "       1             0.0             0.0             0.0\n"
                  "       7             1.0             0.0             0.0\n")
_INERTIA_CSYS = ("*DEFINE_COORDINATE_SYSTEM\n" + _card(5)
                 + _card(0.0, 0.0, 0.0, 1.0, 0.0, 0.0) + _card(0.0, 1.0, 0.0))


def _part_inertia(nodeid, cid) -> str:
    return ("*KEYWORD\n" + _INERTIA_NODES + _INERTIA_CSYS
            + "*PART_INERTIA\nbody\n" + _card(1, 2, 3) + _card(0.0, 0.0, 0.0, 1.0, 1, nodeid)
            + _card(3.0, 0.0, 0.0, 2.0, 0.0, 1.0) + _card(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            + _card(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cid) + "*END\n")


def test_part_inertia_nodeid_and_cid_follow_renumbering() -> None:
    deck = DynaParser.read_string(_part_inertia(7, 5))
    part = deck.filter("*PART")[0]
    deck.renumber_references("node", 7, 70)
    deck.renumber_references("coordinate", 5, 50)
    assert (part["nodeid"], part["cid"], part["pid"]) == (70, 50, 1)


def test_part_inertia_nodeid_and_cid_are_validated() -> None:
    assert _missing(_part_inertia(99, 0), "node") == [99]
    assert _missing(_part_inertia(0, 98), "coordinate") == [98]
    assert _missing(_part_inertia(7, 5), "node") == []
    assert _missing(_part_inertia(7, 5), "coordinate") == []
    assert _missing(_part_inertia(0, 0), "node") == []
    assert _missing(_part_inertia(0, 0), "coordinate") == []


def _forces_wall(ssid, n1, node1=0) -> str:
    return ("*KEYWORD\n" + _INERTIA_NODES + "*SET_SEGMENT\n" + _card(4)
            + _card(1, 7, 1, 7) + "*RIGIDWALL_PLANAR_ORTHO_FORCES\n" + _card(0, 0, 0)
            + _card(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            + _card(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            + _card(node1, 0, 0.0, 0.0, 1.0)
            + _card(0, ssid, n1, 0, 0, 0) + "*END\n")


def test_rigidwall_planar_forces_card_ids_follow_renumbering() -> None:
    deck = DynaParser.read_string(_forces_wall(4, 7, 1))
    wall = deck.filter("*RIGIDWALL_PLANAR")[0]
    deck.renumber_references("segment_set", 4, 40)
    deck.renumber_references("node", 7, 70)
    deck.renumber_references("node", 1, 10)
    assert (wall["ssid"], wall["n1"], wall["node1"]) == (40, 70, 10)


def test_rigidwall_planar_forces_card_ids_are_validated() -> None:
    assert _missing(_forces_wall(99, 0), "segment_set") == [99]
    assert _missing(_forces_wall(0, 98), "node") == [98]
    assert _missing(_forces_wall(0, 0, 97), "node") == [97]
    assert _missing(_forces_wall(4, 7, 1), "segment_set") == []
    assert _missing(_forces_wall(4, 7, 1), "node") == []
    assert _missing(_forces_wall(0, 0), "segment_set") == []
    assert _missing(_forces_wall(0, 0), "node") == []
