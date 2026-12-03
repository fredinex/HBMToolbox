"""``Deck.write_in_place``: include files written back over the files they were
read from, the ``*INCLUDE`` tree on disk unchanged."""

from __future__ import annotations

import os

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.keywords.include import IncludeKeyword
from HBMToolbox.DynaParser.model.includes import IncludeFile

NODE = "*NODE\n{id:8d}{x:16.5f}{y:16.5f}{z:16.5f}\n"


def _tree(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "main.k").write_text(
        "$ the master's preamble\n*KEYWORD\n*INCLUDE\nchild.k\n*TITLE\nmain\n*END\n")
    (tmp_path / "child.k").write_text(
        NODE.format(id=1, x=0.0, y=0.0, z=0.0) + "*INCLUDE\nsub/grand.k\n")
    (tmp_path / "sub" / "grand.k").write_text(NODE.format(id=2, x=1.0, y=0.0, z=0.0))
    return DynaParser.read(str(tmp_path / "main.k"))


def _file(deck, name):
    return next(inc for inc in deck.includes if inc.filename == name)


def _move_node(deck, nid, x):
    node = next(kw for kw in deck.keywords if kw.name == "*NODE" and nid in kw.ids)
    node.table.columns["x"][list(node.ids).index(nid)] = x


def test_only_the_given_file_is_written(tmp_path) -> None:
    deck = _tree(tmp_path)
    master_text = (tmp_path / "main.k").read_text()
    grand_text = (tmp_path / "sub" / "grand.k").read_text()
    stamp = os.stat(tmp_path / "main.k").st_mtime_ns
    _move_node(deck, 1, 5.0)
    done = deck.write_in_place([_file(deck, "child.k")])
    assert [(inc.filename, path) for inc, path in done] == [
        ("child.k", (tmp_path / "child.k").resolve())]
    assert (tmp_path / "main.k").read_text() == master_text
    assert os.stat(tmp_path / "main.k").st_mtime_ns == stamp
    assert (tmp_path / "sub" / "grand.k").read_text() == grand_text
    again = DynaParser.read(str(tmp_path / "main.k"))
    node = next(kw for kw in again.keywords if kw.name == "*NODE" and 1 in kw.ids)
    assert node.table.columns["x"][0] == 5.0
    assert "sub/grand.k" in (tmp_path / "child.k").read_text()      # *INCLUDE unchanged


def test_the_master_keeps_its_preamble(tmp_path) -> None:
    deck = _tree(tmp_path)
    deck.write_in_place([deck.includes.master])
    text = (tmp_path / "main.k").read_text()
    assert text.startswith("$ the master's preamble")
    assert "child.k" in text


def test_every_file_by_default(tmp_path) -> None:
    deck = _tree(tmp_path)
    done = deck.write_in_place()
    assert {inc.filename for inc, _p in done} == {"main.k", "child.k", "sub/grand.k"}
    assert len(DynaParser.read(str(tmp_path / "main.k")).includes) == 3


def test_a_file_added_in_memory_lands_beside_the_master(tmp_path) -> None:
    deck = _tree(tmp_path)
    master = deck.includes.master
    new = IncludeFile(filename="new.k", parent=master, keywords=[], is_master=False)
    marker = IncludeKeyword("*INCLUDE", "new.k")
    marker.child = new
    deck.add(marker)
    deck.move(marker, master)
    deck.includes.add(new)
    assert new.resolved is None
    deck.write_in_place([master, new])
    assert new.resolved == (tmp_path / "new.k").resolve()
    assert (tmp_path / "new.k").is_file()
    assert "new.k" in (tmp_path / "main.k").read_text()


def test_a_deck_without_a_file_on_disk_raises_and_writes_nothing(tmp_path) -> None:
    deck = DynaParser.read_string("*KEYWORD\n*TITLE\nx\n*END\n")
    before = set(os.listdir(tmp_path))
    with pytest.raises(ValueError):
        deck.write_in_place()
    assert set(os.listdir(tmp_path)) == before


def test_one_homeless_file_stops_the_whole_write(tmp_path) -> None:
    deck = _tree(tmp_path)
    deck.includes.master.resolved = None
    child_text = (tmp_path / "child.k").read_text()
    _move_node(deck, 1, 9.0)
    with pytest.raises(ValueError, match="main.k"):
        deck.write_in_place([deck.includes.master, _file(deck, "child.k")])
    assert (tmp_path / "child.k").read_text() == child_text


def test_write_structured_returns_the_paths(tmp_path) -> None:
    deck = _tree(tmp_path)
    out = tmp_path / "out"
    done = deck.write_structured(out)
    assert {inc.filename: path for inc, path in done} == {
        "main.k": out / "main.k", "child.k": out / "child.k",
        "sub/grand.k": out / "sub" / "grand.k"}
    assert all(path.is_file() for _inc, path in done)


def test_a_file_that_takes_in_a_stray_keyword_is_written_too(tmp_path) -> None:
    # A keyword added to the deck but listed by no file goes into the master
    # (as for a structured write); writing only the child must not leave it
    # in no file on disk.
    deck = _tree(tmp_path)
    extra = DynaParser.read_string("*KEYWORD\n*NODE\n" + NODE.format(
        id=9, x=9.0, y=0.0, z=0.0).split("\n", 1)[1] + "*END\n")
    stray = next(kw for kw in extra.keywords if kw.name == "*NODE")
    stray.source_include = None
    deck.add(stray)                      # in the deck, in no file's list
    assert not any(stray in inc.keywords for inc in deck.includes)
    written = deck.write_in_place([_file(deck, "child.k")])
    assert {inc.filename for inc, _path in written} == {"child.k", "main.k"}
    again = DynaParser.read(str(tmp_path / "main.k"))
    assert 9 in again.geometry.node_coordinate_table()[0]
