"""Deck writes replace the destination whole or not at all."""

from __future__ import annotations

import os

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.io import writer

DECK = "*KEYWORD\n*TITLE\nx\n*END\n"


def _deck():
    return DynaParser.read_string(DECK)


def test_failed_write_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch) -> None:
    target = tmp_path / "deck.k"
    target.write_text("old", encoding="utf-8")

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(writer.os, "fsync", broken)
    with pytest.raises(OSError):
        writer.write(_deck(), target)
    assert target.read_text(encoding="utf-8") == "old"
    assert os.listdir(tmp_path) == ["deck.k"]


def test_failed_rename_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch) -> None:
    target = tmp_path / "deck.k"
    target.write_text("old", encoding="utf-8")

    def broken(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(writer.os, "replace", broken)
    with pytest.raises(OSError):
        writer.write(_deck(), target)
    assert target.read_text(encoding="utf-8") == "old"
    assert os.listdir(tmp_path) == ["deck.k"]


def test_write_replaces_and_keeps_mode(tmp_path) -> None:
    target = tmp_path / "deck.k"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o640)
    writer.write(_deck(), target)
    assert "*TITLE" in target.read_text(encoding="utf-8")
    assert target.stat().st_mode & 0o777 == 0o640
    assert os.listdir(tmp_path) == ["deck.k"]


def test_structured_export_is_all_or_nothing(tmp_path, monkeypatch) -> None:
    (tmp_path / "inc.k").write_text("*KEYWORD\n*NODE\n1,0,0,0\n*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\ninc.k\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    out = tmp_path / "out"
    writer.write_structured(deck, out)
    before = {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}
    assert set(before) == {"main.k", "inc.k"}

    real = writer._stage
    calls = []

    def second_fails(path, text):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(path, text)

    monkeypatch.setattr(writer, "_stage", second_fails)
    with pytest.raises(OSError):
        writer.write_structured(deck, out)
    assert {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()} == before


def test_a_write_through_a_symlink_lands_in_the_file_it_points_to(tmp_path) -> None:
    real = tmp_path / "real.k"
    real.write_text("old", encoding="utf-8")
    link = tmp_path / "link.k"
    link.symlink_to(real)
    writer.write(_deck(), link)
    assert link.is_symlink()
    assert "*TITLE" in real.read_text(encoding="utf-8")


def test_a_new_file_gets_the_umask_mode_and_the_umask_is_untouched(tmp_path) -> None:
    old = os.umask(0o027)
    try:
        writer.write(_deck(), tmp_path / "new.k")
        assert os.umask(0o027) == 0o027
    finally:
        os.umask(old)
    assert (tmp_path / "new.k").stat().st_mode & 0o777 == 0o640


def _two_file_deck(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "x.k").write_text(
        "*KEYWORD\n*PART\np1\n         1         1         1\n*END\n", encoding="utf-8")
    (src / "main.k").write_text("*KEYWORD\n*INCLUDE\nsub/x.k\n*END\n", encoding="utf-8")
    return src, DynaParser.read(src / "main.k")


def test_structured_export_refuses_a_symlinked_directory_out_of_out_dir(tmp_path) -> None:
    src, deck = _two_file_deck(tmp_path)
    before = (src / "sub" / "x.k").read_text(encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    os.symlink(src / "sub", out / "sub")
    with pytest.raises(ValueError, match="outside"):
        deck.write_structured(out)
    assert (src / "sub" / "x.k").read_text(encoding="utf-8") == before
    assert not (out / "main.k").exists()
    assert sorted(os.listdir(src / "sub")) == ["x.k"]


def test_keywords_assigned_away_do_not_come_back_in_a_structured_export(tmp_path) -> None:
    from HBMToolbox.DynaParser.keywords.part import PartKeyword

    src, deck = _two_file_deck(tmp_path)
    deck.keywords = [k for k in deck.keywords if not isinstance(k, PartKeyword)]
    deck.write_structured(tmp_path / "out")
    assert len(DynaParser.read(tmp_path / "out" / "main.k").parts) == 0
