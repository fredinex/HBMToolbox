"""*CONTACT_* family resolution, options, and verbatim extra cards."""

from __future__ import annotations

from HBMToolbox import DynaParser


def test_contact_family_resolution() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTACT_TIED_NODES_TO_SURFACE\n         5         6\n*END\n"
    )
    contact = deck.filter("*CONTACT")[0]
    assert contact.name == "*CONTACT_TIED_NODES_TO_SURFACE"
    assert contact["surfa"] == 5
    assert contact["surfb"] == 6
    # Not collected as unsupported despite the specific variant name.
    assert deck.unsupported_names == []


def test_contact_id_option() -> None:
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID\n"
        "         7my contact\n"
        "         1         2\n"
        "       0.2       0.2\n*END\n"
    )
    contact = deck.filter("*CONTACT")[0]
    assert contact.cid == 7
    assert contact.title == "my contact"
    assert contact["fs"] == 0.2


def test_contact_id_option_order_independent() -> None:
    # _ID may appear anywhere in the name (option order is free in LS-DYNA);
    # it is read the same and rewritten with _ID moved to the end.
    deck = DynaParser.read_string(
        "*KEYWORD\n*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_ID_BEAM_OFFSET_MPP\n"
        "         7my contact\n"
        "         0\n"
        "         1         2         3         3\n"
        "       0.1       0.2\n"
        "       1.0       1.0\n*END\n"
    )
    contact = deck.filter("*CONTACT")[0]
    assert contact.cid == 7
    assert contact.title == "my contact"
    assert contact.is_mpp
    assert (contact["surfa"], contact["surfb"]) == (1, 2)
    # On write the _ID option is the last token of the keyword name.
    written = deck.write_string()
    assert "*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_BEAM_OFFSET_MPP_ID\n" in written
    assert "_ID_BEAM" not in written


def test_contact_mpp_option_card() -> None:
    # _MPP inserts MPP Card 1 between the _ID card and the standard cards.
    src = (
        "*KEYWORD\n*CONTACT_TIED_SHELL_EDGE_TO_SURFACE_BEAM_OFFSET_MPP_ID\n"
        "         1 complex contact\n"
        "         0         0         0         0         2       1.8                   0\n"
        "         5         6         4         2         0         0         1         1\n"
        "       0.0       0.0       0.0       0.0      20.0         0       0.0       0.0\n"
        "       0.0       0.0      -2.0      -2.0       0.0       0.0       0.0       0.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    contact = deck.filter("*CONTACT")[0]
    assert contact.is_mpp
    assert contact.cid == 1
    assert contact.title == " complex contact"   # HEADING (A70) kept verbatim
    # The MPP card is consumed, so the standard Card 1 is read correctly.
    assert (contact["surfa"], contact["surfb"], contact["surfatyp"]) == (5, 6, 4)
    assert contact["vdc"] == 20.0
    assert len(contact.mpp) == 1
    assert deck.unsupported_names == []
    assert deck.write_string() == src


def test_contact_mpp_card2_read_when_ampersand() -> None:
    # MPP Card 2 is read only when the following line's first column is '&'.
    src = (
        "*KEYWORD\n*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_MPP\n"
        "         0       200         0         3         2                         0\n"
        "&         0       1.0         0                 0.0\n"
        "         1         2\n"
        "       0.2       0.2\n"
        "       1.0       1.0\n*END\n"
    )
    deck = DynaParser.read_string(src)
    contact = deck.filter("*CONTACT")[0]
    assert len(contact.mpp) == 2          # both MPP cards consumed
    assert (contact["surfa"], contact["surfb"]) == (1, 2)
    assert contact["fs"] == 0.2
    assert deck.write_string() == src


def test_contact_optional_cards_are_read_in_order() -> None:
    """A, B, C ... are positional and cumulative, so the count is the order.

    The manual's note on each is "if using Optional Card C, you must define
    Optional Card B", and a card with nothing to say is written blank rather
    than left out -- so which card a line *is* follows from how many came
    before it, and nothing else.
    """
    src = (
        "*KEYWORD\n*CONTACT_AUTOMATIC_SINGLE_SURFACE\n"
        "         1\n"
        "       0.1\n"
        "       1.0\n"
        "         2       0.1\n"
        "       0.0         0         0         0         0         0       2.5       1.5\n"
        "         1         0       0.0       1.5\n*END\n"
    )
    deck = DynaParser.read_string(src)
    contact = deck.filter("*CONTACT")[0]

    assert contact.optional == 3
    assert contact["soft"] == 2                    # card A
    assert contact["sldthk"] == 2.5                # card B
    assert contact["sldstf"] == 1.5
    assert contact["dtstif"] == 1.5                # card C -- the time step
    assert list(contact.extra) == []
    assert deck.write_string() == src


def test_a_blank_optional_card_is_kept_so_the_next_one_stays_itself() -> None:
    """Card A may be blank, and dropping it would make card B into card A.

    Every option after it would then be read as a different one -- silently,
    because a contact card of the wrong kind is still a contact card.
    """
    src = (
        "*KEYWORD\n*CONTACT_AUTOMATIC_SINGLE_SURFACE\n"
        "         1\n"
        "       0.1\n"
        "       1.0\n"
        "\n"                                    # a blank Optional Card A
        "       0.0         0         0         0         0         0       2.5\n*END\n"
    )
    deck = DynaParser.read_string(src)
    contact = deck.filter("*CONTACT")[0]

    # Two cards: a blank A, then B -- so SLDTHK is on B, where the deck put it.
    assert contact.optional == 2
    assert contact["soft"] is None
    assert contact["sldthk"] == 2.5
    assert deck.write_string() == src


def test_contact_extra_cards_beyond_the_documented_ones_are_kept() -> None:
    """Seven optional cards are modelled; an eighth line is still preserved."""
    src = (
        "*KEYWORD\n*CONTACT_AUTOMATIC_SINGLE_SURFACE\n"
        "         1\n       0.1\n       1.0\n"
        + "       0.0\n" * 7
        + "       9.9       8.8\n*END\n"
    )
    deck = DynaParser.read_string(src)
    contact = deck.filter("*CONTACT")[0]
    assert contact.optional == 7
    assert contact.extra.rows == [[9.9, 8.8]]
    assert deck.write_string() == src


def test_a_contact_that_is_not_an_interface_is_kept_verbatim() -> None:
    """*CONTACT_INTERIOR's cards are part-set ids, not an interface.

    Read as one, its second card of ids landed in FS, FD, DC, VC, BT and DT --
    and was then written back as reals and converted, because the unit catalog
    knows what a contact's DC and BT are.
    """
    from HBMToolbox.Tools.units import convert_deck

    src = ("*KEYWORD\n*CONTACT_INTERIOR\n"
           "       101       102       103       104       105       106\n"
           "       201       202       203       204       205       206\n*END\n")
    deck = DynaParser.read_string(src)

    assert deck.unsupported_names == []          # supported, so it is exported
    assert deck.write_string() == src
    report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
    assert deck.write_string() == src            # nothing was scaled
    # And it is named as unread rather than passed over: several of these hold
    # real quantities, so silence would be a report calling the deck complete.
    assert not report.complete
    assert [skip.what for skip in report.skipped] == ["*CONTACT_INTERIOR"]


def test_the_narrower_contact_families_win_over_the_wide_one() -> None:
    from HBMToolbox.DynaParser.core.registry import resolve
    from HBMToolbox.DynaParser.keywords.contact import (
        ContactKeyword,
        ContactVerbatimKeyword,
    )

    # The options and sub-families come with the prefix...
    for name in ("*CONTACT_INTERIOR", "*CONTACT_INTERIOR_ID", "*CONTACT_ENTITY_TITLE",
                 "*CONTACT_2D_AUTOMATIC_SINGLE_SURFACE", "*CONTACT_GEBOD_HEAD",
                 "*CONTACT_1D", "*CONTACT_GUIDED_CABLE_SET"):
        assert resolve(name)[0] is ContactVerbatimKeyword, name
    # ...and every actual interface still reads as one.
    for name in ("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", "*CONTACT_TIED_NODES_TO_SURFACE",
                 "*CONTACT_AUTOMATIC_GENERAL_INTERIOR_MPP", "*CONTACT_DRAWBEAD",
                 "*CONTACT_FORCE_TRANSDUCER_PENALTY_ID"):
        assert resolve(name)[0] is ContactKeyword, name


def _curves(*ids: int) -> str:
    return "".join(f"*DEFINE_CURVE\n{i:10d}\n{0.0:20}{0.0:20}\n{1.0:20}{1.0:20}\n"
                   for i in ids)


def _card(*values) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def _missing(deck_text: str, kind: str) -> list[int]:
    report = DynaParser.read_string(deck_text).validate()
    return sorted(d.missing_id for d in report.dangling if d.kind == kind)

def _contact_with_optional_cards(lcidab, cid_rcf) -> str:
    return ("*KEYWORD\n" + _curves(7) + "*DEFINE_COORDINATE_SYSTEM\n"
            + _card(5) + _card(0.0, 0.0, 0.0, 1.0, 0.0, 0.0) + _card(0.0, 1.0, 0.0)
            + "*CONTACT_AUTOMATIC_SINGLE_SURFACE\n"
            + _card(0, 0, 0, 0) + _card(0.1, 0.1) + _card()
            + _card(0, 0, lcidab) + _card() + _card(0, 0, 0, 0, 0, 0, 0, cid_rcf)
            + "*END\n")


def test_contact_lcidab_and_cid_rcf_follow_renumbering() -> None:
    deck = DynaParser.read_string(_contact_with_optional_cards(7, 5))
    kw = deck.filter("*CONTACT")[0]
    assert (kw["lcidab"], kw["cid_rcf"]) == (7, 5)
    deck.renumber_references("curve", 7, 70)
    deck.renumber_references("coordinate", 5, 50)
    assert (kw["lcidab"], kw["cid_rcf"]) == (70, 50)


def test_contact_lcidab_and_cid_rcf_are_validated() -> None:
    assert _missing(_contact_with_optional_cards(99, 0), "curve") == [99]
    assert _missing(_contact_with_optional_cards(0, 98), "coordinate") == [98]
    assert _missing(_contact_with_optional_cards(7, 5), "curve") == []
    assert _missing(_contact_with_optional_cards(7, 5), "coordinate") == []
    assert _missing(_contact_with_optional_cards(0, 0), "curve") == []
    assert _missing(_contact_with_optional_cards(0, 0), "coordinate") == []


_ID_CONTACT = ("*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n" + _card(5) + _card(0, 0, 0, 0)
               + _card(0.1, 0.1) + _card())
_SCALING = "*DEFINE_FRICTION_SCALING\n" + _card(3, 5, 0) .rstrip("\n") + "       1.0       1.0\n"


def test_an_id_contact_defines_a_contact_id_and_a_plain_one_defines_none() -> None:
    from HBMToolbox.DynaParser.model import ids
    deck = DynaParser.read_string("*KEYWORD\n" + _ID_CONTACT + "*END\n")
    found = ids.find_references(deck.keywords, ids.CONTACT, [5], roles=(ids.DEFINES,))
    assert [r.ids for r in found.references] == [(5,)]
    plain = DynaParser.read_string(
        "*KEYWORD\n*CONTACT_AUTOMATIC_SINGLE_SURFACE\n" + _card(0, 0, 0, 0)
        + _card(0.1, 0.1) + _card() + "*END\n")
    assert not ids.find_references(plain.keywords, ids.CONTACT, [0],
                                   roles=(ids.DEFINES,)).references


def test_friction_scaling_cid_is_a_contact_reference() -> None:
    ok = "*KEYWORD\n" + _ID_CONTACT + _SCALING + "*END\n"
    assert _missing(ok, "contact") == []
    assert _missing("*KEYWORD\n" + _SCALING + "*END\n", "contact") == [5]
    deck = DynaParser.read_string(ok)
    deck.renumber_references("contact", 5, 50)
    assert deck.filter("*DEFINE_FRICTION_SCALING")[0].cid == 50
    zero = _SCALING.replace(_card(3, 5, 0).rstrip("\n"), _card(3, 0, 0).rstrip("\n"))
    assert _missing("*KEYWORD\n" + zero + "*END\n", "contact") == []
