"""``ContactKeyword`` field access (attribute / item / get) and optional cards."""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.compare import compare
from HBMToolbox.DynaParser.keywords.contact import (
    _CARDS,
    _OPTIONAL_CARDS,
    TYPE_CARDS,
    ContactKeyword,
)

BACKENDS = ["python", pytest.param(
    None, id="rust", marks=pytest.mark.skipif(
        not DynaParser.rust_available(), reason="Rust backend not built"))]

C1 = "         1         2         3         3"
C2 = "       0.2       0.1       0.0       0.0       0.0         0       0.0       0.0"
C3 = "       1.0       1.0       0.0       0.0       0.0       0.0       0.0       0.0"
NAME = "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"


def _deck(body: str, name: str = NAME, backend=None):
    return DynaParser.read_string(f"*KEYWORD\n{name}\n{body}\n*END\n", backend=backend)


def _cnt(deck):
    return deck.filter("*CONTACT")[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_set_attribute_writes_dt_column(backend) -> None:
    deck = _deck("\n".join([C1, C2, C3]), backend=backend)
    cnt = _cnt(deck)
    assert cnt.dt == 0.0
    cnt.dt = 0.5
    assert cnt["dt"] == 0.5 and cnt.values["dt"] == 0.5
    assert "dt" not in cnt.__dict__
    line = cnt.write()[2]
    assert line[70:80].strip() == "0.5"
    assert DynaParser.read_string(deck.write_string(), backend=backend
                                  ).filter("*CONTACT")[0].dt == 0.5


@pytest.mark.parametrize("backend", BACKENDS)
def test_blank_dt_reads_none_and_item_get(backend) -> None:
    deck = _deck("\n".join([C1, "       0.2       0.1", C3]), backend=backend)
    cnt = _cnt(deck)
    assert cnt.dt is None
    assert cnt["fs"] == 0.2 and cnt.get("fs") == 0.2
    assert cnt.get("nosuch") is None and cnt.get("nosuch", 7) == 7
    cnt["dt"] = 1.5
    assert cnt.dt == 1.5
    cnt.dt = None
    assert cnt.write()[2].rstrip() == "       0.2       0.1"


@pytest.mark.parametrize("backend", BACKENDS)
def test_unrelated_attribute_stays_plain(backend) -> None:
    cnt = _cnt(_deck("\n".join([C1, C2, C3]), backend=backend))
    cnt.my_note = 3
    assert cnt.__dict__["my_note"] == 3 and "my_note" not in cnt.values
    with pytest.raises(AttributeError):
        _ = cnt.nosuchfield


@pytest.mark.parametrize("route", ["attr", "item", "values"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_soft_without_optional_cards_writes_card_a(backend, route) -> None:
    cnt = _cnt(_deck("\n".join([C1, C2, C3]), backend=backend))
    assert cnt.optional == 0 and len(cnt.write()) == 4
    if route == "attr":
        cnt.soft = 1
    elif route == "item":
        cnt["soft"] = 1
    else:
        cnt.values["soft"] = 1
    out = cnt.write()
    assert len(out) == 5
    assert out[4].strip() == "1" and out[4][:10].strip() == "1"
    assert cnt.optional == 0            # write() does not mutate


@pytest.mark.parametrize("route", ["attr", "values"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_pstiff_writes_blank_cards_before(backend, route) -> None:
    deck = _deck("\n".join([C1, C2, C3]), backend=backend)
    cnt = _cnt(deck)
    if route == "attr":
        cnt.pstiff = 1
    else:
        cnt.values["pstiff"] = 1
    out = cnt.write()
    assert len(out) == 4 + 6
    assert out[4:9] == [""] * 5
    assert out[9].strip() == "1"
    again = _cnt(DynaParser.read_string(deck.write_string(), backend=backend))
    assert again.pstiff == 1 and again.optional == 6
    assert again.write() == out


@pytest.mark.parametrize("backend", BACKENDS)
def test_round_trip_is_byte_identical(backend) -> None:
    blank_a = "\n".join([C1, C2, C3, "", "       0.5"])
    text = f"*KEYWORD\n{NAME}\n{blank_a}\n*END\n"
    assert DynaParser.read_string(text, backend=backend).write_string() == text

    mpp = ("*KEYWORD\n*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_MPP_ID\n"
           "         7my contact\n         1         0\n"
           f"{C1}\n{C2}\n{C3}\n         1\n*END\n")
    assert DynaParser.read_string(mpp, backend=backend).write_string() == mpp


def test_contacts_property() -> None:
    assert DynaParser.read_string("*KEYWORD\n*END\n").contacts == []
    deck = DynaParser.read_string(
        "*KEYWORD\n"
        f"{NAME}\n{C1}\n{C2}\n{C3}\n"
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID\n         4a\n"
        f"{C1}\n{C2}\n{C3}\n"
        "*CONTACT_INTERIOR\n         1\n         2\n"
        "*END\n")
    assert [c.name for c in deck.contacts] == [
        NAME, NAME + "_ID"]
    assert all(isinstance(c, ContactKeyword) for c in deck.contacts)


def test_changed_value_is_reported_by_compare() -> None:
    old = _deck("\n".join([C1, C2, C3]))
    new = DynaParser.read_string(old.write_string())
    _cnt(new).soft = 2
    diffs = compare(old, new).differences
    assert [(d.kind, d.old, d.new) for d in diffs] == [("changed", None, 2)]
    assert "soft" in str(diffs[0])
    same = DynaParser.read_string(old.write_string())
    assert not compare(old, same).differences


def test_no_field_name_collides_with_keyword_attributes() -> None:
    fields = {f.name for c in (*_CARDS, *TYPE_CARDS, *_OPTIONAL_CARDS) for f in c.fields}
    taken = {n for n in fields
             if any(n in vars(k) for k in ContactKeyword.__mro__
                    if k.__name__ != "ContactKeyword")
             or n in {"title", "cid", "mpp", "extra", "optional", "typed", "values",
                      "name", "keyword", "get", "type_cards"}}
    assert not taken, taken


# -- find_contacts / get_contact / have_contact -------------------------------

_ID_PRE = "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID"
_BODY = f"{C1}\n{C2}\n{C3}\n"


def _finddeck(backend):
    text = (
        "*KEYWORD\n"
        f"{_ID_PRE}\n         7  spaced title\n{_BODY}"
        f"{NAME}_TITLE\nTitled One\n{_BODY}"
        f"{_ID_PRE}\n        12\n{_BODY}"
        "*CONTACT_AUTOMATIC_SINGLE_SURFACE_MPP_ID\n        21mpp one\n         1         0\n"
        f"{_BODY}"
        "*CONTACT_INTERIOR\n         7\n         2\n"
        "*END\n")
    return DynaParser.read_string(text, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_find_by_id_and_title(backend) -> None:
    import numpy as np
    deck = _finddeck(backend)
    assert deck.get_contact(7).cid == 7
    assert deck.get_contact(np.int64(7)) is deck.get_contact(7)
    assert deck.get_contact("SPACED  title".replace("  ", " ")).cid == 7
    assert deck.get_contact("  titled ONE ").name == NAME + "_TITLE"
    assert deck.get_contact(21).name.endswith("_MPP_ID")
    assert deck.get_contact("mpp one").cid == 21
    assert deck.have_contact(7) and deck.have_contact("titled one")


@pytest.mark.parametrize("backend", BACKENDS)
def test_digit_string_is_a_title_and_misses(backend) -> None:
    deck = _finddeck(backend)
    assert deck.find_contacts("7") == []
    assert deck.get_contact("7") is None and not deck.have_contact("7")
    assert deck.find_contacts(99) == [] and deck.get_contact(99) is None
    assert not deck.have_contact(99)


@pytest.mark.parametrize("backend", BACKENDS)
def test_blank_title_not_matched(backend) -> None:
    deck = _finddeck(backend)       # contact 12 has a blank heading
    assert deck.find_contacts("") == [] and deck.find_contacts("   ") == []
    assert not deck.have_contact("") and not deck.have_contact("  ")
    assert deck.get_contact(12).cid == 12


@pytest.mark.parametrize("backend", BACKENDS)
def test_duplicates(backend) -> None:
    text = ("*KEYWORD\n"
            f"{_ID_PRE}\n         3same\n{_BODY}"
            f"{_ID_PRE}\n         4 SAME\n{_BODY}"
            f"{_ID_PRE}\n         4other\n{_BODY}*END\n")
    deck = DynaParser.read_string(text, backend=backend)
    assert [c.cid for c in deck.find_contacts("same")] == [3, 4]
    assert [c.cid for c in deck.find_contacts(4)] == [4, 4]
    with pytest.raises(ValueError, match="2 contacts match 'same'"):
        deck.get_contact("same")
    with pytest.raises(ValueError, match="2 contacts match 4"):
        deck.get_contact(4)
    assert deck.have_contact("same") and deck.have_contact(4)


@pytest.mark.parametrize("bad", [True, 1.0, None, b"x"])
def test_bad_key_types(bad) -> None:
    deck = _finddeck(None)
    for fn in (deck.find_contacts, deck.get_contact, deck.have_contact):
        with pytest.raises(TypeError):
            fn(bad)


@pytest.mark.parametrize("backend", BACKENDS)
def test_interior_never_returned_and_object_is_live(backend) -> None:
    deck = _finddeck(backend)
    assert all("INTERIOR" not in c.name for c in deck.contacts)
    cnt = deck.get_contact(7)
    assert cnt is deck.find_contacts(7)[0]
    cnt.fs = 0.9
    assert "       0.9" in deck.write_string()


@pytest.mark.parametrize("backend", BACKENDS)
def test_contact_in_include_file_is_found(tmp_path, backend) -> None:
    (tmp_path / "inc.k").write_text(
        f"*KEYWORD\n{_ID_PRE}\n        33inc contact\n{_BODY}*END\n")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\ninc.k\n*END\n")
    deck = DynaParser.read(tmp_path / "main.k", backend=backend)
    assert deck.get_contact(33).title == "inc contact"
    assert deck.have_contact("INC contact")


# -- compare: DT = 0.0 is the default ----------------------------------------

def _dt_report(old_dt, new_dt, field: str = "dt"):
    def mk(value):
        deck = _deck("\n".join([C1, C2, C3]))
        _cnt(deck).values[field] = value
        return DynaParser.read_string(deck.write_string())
    return compare(mk(old_dt), mk(new_dt))


@pytest.mark.parametrize(("old", "new"), [(None, 0.0), (0.0, 1e20), (None, 1e20)])
def test_dt_zero_is_the_default(old, new) -> None:
    report = _dt_report(old, new)
    assert report.status == "equal"
    assert not report.differences and not report.indeterminate  # formal is fine


@pytest.mark.parametrize(("old", "new"), [(None, 1e-3), (0.0, 1e-3)])
def test_dt_real_value_still_differs(old, new) -> None:
    report = _dt_report(old, new)
    assert report.status == "different"
    assert [d.kind for d in report.differences] == ["changed"]


def test_bt_blank_vs_zero_is_unchanged() -> None:
    # Equal with a formal difference, as before the DT declaration (BT's
    # documented default is 0.0).
    report = _dt_report(None, 0.0, "bt")
    assert report.status == "equal" and not report.indeterminate
