"""Include-tree reading, provenance, and structured / flat export."""

from __future__ import annotations

from pathlib import Path

import pytest
from HBMToolbox import DynaParser


def _write_model(root: Path) -> Path:
    """Create a two-file model (master + one include) and return the master path.

    The include file holds unique content (a parameter) so there is no ambiguity
    from same-type keywords appearing in multiple files.
    """
    (root / "sub.k").write_text(
        "*PARAMETER\nRrho         7.85e-9\n", encoding="utf-8"
    )
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*TITLE\nmaster title\n*INCLUDE\nsub.k\n*END\n", encoding="utf-8"
    )
    return master


def test_include_resolved_with_provenance(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))

    # Two files in the tree: master + sub.k.
    filenames = sorted(f.filename for f in deck.includes)
    assert filenames == ["main.k", "sub.k"]

    # Keywords carry the source-include they were read from.
    assert deck.filter("*TITLE")[0].source_include.filename == "main.k"
    assert deck.filter("*PARAMETER")[0].source_include.filename == "sub.k"


def test_flat_export_inlines_and_drops_include(tmp_path: Path) -> None:
    flat = DynaParser.read(_write_model(tmp_path)).write_string()
    assert "*INCLUDE" not in flat          # include marker dropped
    assert "Rrho" in flat                  # child content inlined
    assert "master title" in flat


def test_write_include_exports_a_single_file(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))

    # By filename: only sub.k's keywords are written (its parameter, not the title).
    by_name = tmp_path / "sub_only.k"
    deck.write_include("sub.k", by_name)
    text = by_name.read_text()
    assert "Rrho" in text and "master title" not in text

    # An IncludeFile object works too, and matches the by-name output.
    sub = next(f for f in deck.includes if f.filename == "sub.k")
    by_obj = tmp_path / "sub_obj.k"
    deck.write_include(sub, by_obj)
    assert by_obj.read_text() == text


def test_write_include_unknown_name_raises(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    try:
        deck.write_include("nope.k", tmp_path / "x.k")
    except KeyError as exc:
        assert "nope.k" in str(exc)
    else:
        raise AssertionError("expected KeyError for unknown include name")


def test_rename_includes_rewrites_references(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))

    applied = deck.rename_includes({"sub.k": "renamed.k"})
    assert applied == {"sub.k": "renamed.k"}
    assert sorted(f.filename for f in deck.includes) == ["main.k", "renamed.k"]
    # the master's *INCLUDE marker now points at the new name
    inc = next(kw for kw in deck.includes.master.keywords
               if kw.name.upper() == "*INCLUDE")
    assert inc.path_text == "renamed.k"


def test_rename_refreshes_name_index(tmp_path: Path) -> None:
    # after a rename the O(1) name index must resolve the new name (and not the
    # old one) -- otherwise add_keyword_to_file would target a stale/missing file.
    deck = DynaParser.read(_write_model(tmp_path))
    deck.rename_includes({"sub.k": "renamed.k"})

    assert deck.includes.by_name("renamed.k") is not None
    assert deck.includes.by_name("sub.k") is None

    from HBMToolbox.DynaParser.keywords.mat import MatElastic
    mat = MatElastic("*MAT_ELASTIC", {"mid": 99})
    target = deck.add_keyword_to_file(mat, "renamed.k")
    assert target.filename == "renamed.k"
    assert mat in target.keywords


def test_write_structured_rename_in_one_step(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    out = tmp_path / "out"
    deck.write_structured(out, rename={"sub.k": "geometry/mesh.k"})

    # the child is written under the new (nested) name; the master references it
    assert (out / "geometry" / "mesh.k").read_text().find("Rrho") != -1
    assert not (out / "sub.k").exists()
    assert "geometry/mesh.k" in (out / "main.k").read_text()
    # and the renamed structure re-reads to the same flat model
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_rename_includes_rejects_name_collision(tmp_path: Path) -> None:
    (tmp_path / "a.k").write_text("*PARAMETER\nRa              1.0\n")
    (tmp_path / "b.k").write_text("*PARAMETER\nRb              2.0\n")
    master = tmp_path / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE\na.k\n*INCLUDE\nb.k\n*END\n")
    deck = DynaParser.read(master)
    try:
        deck.rename_includes({"a.k": "b.k"})
    except ValueError as exc:
        assert "collapse" in str(exc)
    else:
        raise AssertionError("expected a collision ValueError")


def _write_three_file_model(root: Path) -> Path:
    (root / "a.k").write_text("*PARAMETER\nRa               1.0\n", encoding="utf-8")
    (root / "b.k").write_text("*PARAMETER\nRb               2.0\n", encoding="utf-8")
    (root / "incl").mkdir()
    (root / "incl" / "c.k").write_text("*PARAMETER\nRc               3.0\n",
                                       encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*INCLUDE\na.k\n*INCLUDE\nb.k\n*INCLUDE\nincl/c.k\n*END\n",
        encoding="utf-8")
    return master


def test_read_exclude_skips_named_includes(tmp_path: Path) -> None:
    master = _write_three_file_model(tmp_path)
    # exclude by bare name -- "c.k" matches the "incl/c.k" reference too
    deck = DynaParser.read(master, exclude={"b.k", "c.k"})
    assert sorted(p.name for p in deck.get_parameters().values()) == ["a"]
    # the excluded files are not added to the tree ...
    assert sorted(f.filename for f in deck.includes) == ["a.k", "main.k"]
    # ... but their *INCLUDE markers stay, so structured export re-emits them
    out = tmp_path / "out"
    deck.write_structured(out)
    assert "b.k" in (out / "main.k").read_text()
    assert not (out / "b.k").exists()


def test_read_without_exclude_reads_all(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_three_file_model(tmp_path))
    assert sorted(p.name for p in deck.get_parameters().values()) == ["a", "b", "c"]


def test_add_from_file_merges_keywords(tmp_path: Path) -> None:
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*TITLE\nmain model\n"
        "*NODE\n       1             0.0             0.0             0.0\n*END\n")
    (tmp_path / "extra.k").write_text(
        "*KEYWORD\n*MAT_ELASTIC\n         1   7.85e-9  210000.0       0.3\n"
        "*PART\nrib\n         1         1         1\n*END\n")

    deck = DynaParser.read(tmp_path / "main.k")
    added = deck.add_from_file(tmp_path / "extra.k")

    assert [k.name for k in added] == ["*MAT_ELASTIC", "*PART"]
    assert [m.mid for m in deck.materials] == [1]
    # markers are not duplicated
    assert sum(k.name in ("*KEYWORD", "*END") for k in deck.keywords) == 2
    # merged keywords are attributed to the master (so structured export keeps them)
    assert deck.get_file_of_keyword(added[0]).filename == "main.k"

    flat = deck.write_string()
    assert "*MAT_ELASTIC" in flat and "*PART" in flat
    assert DynaParser.read_string(flat).write_string() == flat

    out = tmp_path / "out"
    deck.write_structured(out)
    assert "*MAT_ELASTIC" in (out / "main.k").read_text()


def test_add_from_file_resolves_relative_to_base_dir(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "master.k").write_text(
        "*KEYWORD\n*NODE\n       1             0.0             0.0             0.0\n*END\n")
    (model / "extra.k").write_text(
        "*KEYWORD\n*NODE\n       2             1.0             0.0             0.0\n*END\n")

    deck = DynaParser.read(model / "master.k")
    assert deck.base_dir == model.resolve()

    # run from an unrelated cwd: the relative path must resolve against base_dir,
    # not the process working directory
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    added = deck.add_from_file("extra.k")

    assert [k.name for k in added] == ["*NODE"]
    assert sorted(deck.get_nodes()) == [1, 2]


def test_base_dir_is_none_for_string_deck() -> None:
    assert DynaParser.read_string("*KEYWORD\n*END\n").base_dir is None


def test_get_file_of_keyword(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    title = deck.filter("*TITLE")[0]
    param = deck.filter("*PARAMETER")[0]
    assert deck.get_file_of_keyword(title).filename == "main.k"
    assert deck.get_file_of_keyword(param).filename == "sub.k"
    # a keyword added via a factory helper is untracked until assigned to a file
    mat = deck.add_material_elastic(1)
    assert deck.get_file_of_keyword(mat) is None


def test_add_keyword_to_existing_file(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    mat = deck.add_material_elastic(1)
    deck.add_keyword_to_file(mat, "sub.k")
    assert deck.get_file_of_keyword(mat).filename == "sub.k"

    out = tmp_path / "out"
    deck.write_structured(out)
    assert "*MAT_ELASTIC" in (out / "sub.k").read_text()
    assert "*MAT_ELASTIC" not in (out / "main.k").read_text()


def test_add_keyword_to_new_file_creates_and_wires_include(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    curve = deck.add_define_curve(99, points=[(0.0, 0.0), (1.0, 2.0)])
    deck.add_keyword_to_file(curve, "curves.k")

    assert deck.get_file_of_keyword(curve).filename == "curves.k"
    assert sorted(f.filename for f in deck.includes) == ["curves.k", "main.k", "sub.k"]

    out = tmp_path / "out"
    deck.write_structured(out)
    assert "*DEFINE_CURVE" in (out / "curves.k").read_text()
    assert "curves.k" in (out / "main.k").read_text()          # master references it
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_add_keyword_to_file_unknown_name_without_create(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    mat = deck.add_material_elastic(1)
    with pytest.raises(KeyError):
        deck.add_keyword_to_file(mat, "missing.k", create=False)


def test_structured_export_roundtrips(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    out = tmp_path / "out"
    deck.write_structured(out)

    # The master still references the include, and the child file exists.
    assert "*INCLUDE" in (out / "main.k").read_text()
    assert "Rrho" in (out / "sub.k").read_text()

    # Re-reading the structured output yields the same flat model.
    assert DynaParser.read(out / "main.k").write_string() == deck.write_string()


def test_move_keyword_between_includes(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    master = deck.includes.master
    sub = next(f for f in deck.includes if f.filename == "sub.k")

    # Move the parameter from the include into the master file.
    moved = deck.filter("*PARAMETER")[0]
    assert moved.source_include is sub
    deck.move(moved, master)

    assert moved.source_include is master
    assert moved in master.keywords
    assert moved not in sub.keywords


def _two_node_files(root: Path, sub_nodes: str = "") -> Path:
    (root / "sub.k").write_text("*KEYWORD\n" + sub_nodes + "*END\n", encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*NODE\n"
        "       1             0.0             0.0             0.0\n"
        "       2             1.0             0.0             0.0\n"
        "       3             2.0             0.0             0.0\n"
        "*INCLUDE\nsub.k\n*END\n", encoding="utf-8")
    return master


def test_move_row_to_an_include_without_a_block_of_its_kind(tmp_path: Path) -> None:
    deck = DynaParser.read(_two_node_files(tmp_path))
    sub = next(f for f in deck.includes if f.filename == "sub.k")
    block = deck.filter("*NODE")[0]
    deck.set_node_coordinate(3, x=2.0)                       # the node index is built
    dest = deck.move_row(block, 1, sub)
    assert dest is not block and dest.source_include is sub and dest in sub.keywords
    assert dest.table.columns["nid"].tolist() == [2]
    assert block.table.columns["nid"].tolist() == [1, 3]
    deck.set_node_coordinate(3, x=5.0)                       # rows shifted: index rebuilt
    deck.set_node_coordinate(2, x=7.0)
    assert block.table.columns["x"].tolist() == [0.0, 5.0]
    assert dest.table.columns["x"].tolist() == [7.0]


def test_move_row_joins_the_block_there_and_drops_an_emptied_one(tmp_path: Path) -> None:
    deck = DynaParser.read(_two_node_files(
        tmp_path, "*NODE\n       9             9.0             0.0             0.0\n"))
    master = deck.includes.master
    block = next(k for k in deck.filter("*NODE") if k.source_include is not master)
    there = next(k for k in deck.filter("*NODE") if k.source_include is master)
    dest = deck.move_row(block, 0, master)
    assert dest is there and there.table.columns["nid"].tolist() == [1, 2, 3, 9]
    assert not deck.contains(block)                          # its last row went
    deck.set_node_coordinate(9, y=1.0)
    assert there.table.columns["y"].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_move_row_refuses_what_it_cannot_move(tmp_path: Path) -> None:
    deck = DynaParser.read(_two_node_files(tmp_path))
    master = deck.includes.master
    block = deck.filter("*NODE")[0]
    with pytest.raises(ValueError, match="in that file already"):
        deck.move_row(block, 0, master)
    sub = next(f for f in deck.includes if f.filename == "sub.k")
    with pytest.raises(ValueError, match="out of range"):
        deck.move_row(block, 3, sub)
    block.original_coords = block.table.columns["x"].copy()   # a transform's snapshot
    assert not deck.row_movable(block)
    with pytest.raises(ValueError, match="cannot be moved"):
        deck.move_row(block, 0, sub)


def test_deck_membership_index_tracks_add_remove_and_replace(tmp_path: Path) -> None:
    # Deck.contains is an O(1) identity index; it has to agree with the list it
    # indexes through every mutation the deck offers.
    deck = DynaParser.read(_write_model(tmp_path))
    mat = deck.add_material_elastic(1)
    assert deck.contains(mat) and mat in deck.keywords

    other = deck.add_material_elastic(2)

    deck.remove(mat)
    assert not deck.contains(mat) and mat not in deck.keywords
    # ...and the by-type index used by the typed getters dropped it too
    assert mat not in deck._by_type.get(type(mat), [])
    assert deck.contains(other)

    # wholesale reassignment (how scripts split a deck) rebuilds both indexes
    deck.keywords = [kw for kw in deck.keywords if kw is not other]
    assert not deck.contains(other)
    assert other not in deck._by_type.get(type(other), [])


def test_deck_replace_keeps_position_and_include(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_model(tmp_path))
    old = deck.filter("*PARAMETER")[0]
    sub = old.source_include
    position = deck.keywords.index(old)

    new = DynaParser.read_string(
        "*KEYWORD\n*PARAMETER\nRrho         2.70e-9\n*END\n").filter("*PARAMETER")[0]
    deck.replace(old, new)

    assert deck.keywords[position] is new
    assert deck.contains(new) and not deck.contains(old)
    assert new.source_include is sub and sub.contains(new)
    assert not sub.contains(old)


def test_add_keyword_to_file_appends_a_copy_sharing_source_include(tmp_path: Path) -> None:
    # Keyword.__deepcopy__ deliberately shares the original's source_include
    # without putting the copy in that file's list, so "already recorded against
    # this file" does not mean "already in it" -- the copy must still be appended.
    import copy

    deck = DynaParser.read(_write_model(tmp_path))
    original = deck.filter("*PARAMETER")[0]
    sub = original.source_include

    twin = copy.deepcopy(original)
    assert twin.source_include is sub          # shared, but not in sub.keywords
    assert not sub.contains(twin)

    deck.add(twin)
    deck.add_keyword_to_file(twin, sub.filename)

    assert sub.contains(twin) and sub.keywords.count(twin) == 1
    assert sub.keywords.count(original) == 1   # the original is untouched


def test_include_membership_index_survives_direct_list_mutation(tmp_path: Path) -> None:
    # The reader appends to IncludeFile.keywords directly, so the index must
    # notice a list it did not update itself.
    deck = DynaParser.read(_write_model(tmp_path))
    sub = next(f for f in deck.includes if f.filename == "sub.k")
    mat = deck.add_material_elastic(1)

    assert not sub.contains(mat)
    sub.keywords.append(mat)                   # behind the index's back
    assert sub.contains(mat)
    sub.keywords.remove(mat)
    assert not sub.contains(mat)

    # append() is idempotent, so a repeated add_keyword_to_file cannot duplicate
    sub.append(mat)
    sub.append(mat)
    assert sub.keywords.count(mat) == 1


def test_a_cyclic_include_is_reported_not_recursed(tmp_path: Path, caplog) -> None:
    # a.k -> b.k -> a.k used to recurse until the stack gave out (twice over, since
    # the Rust backend's RecursionError is retried under Python).
    (tmp_path / "a.k").write_text("*KEYWORD\n*INCLUDE\nb.k\n*END\n", encoding="utf-8")
    (tmp_path / "b.k").write_text("*INCLUDE\na.k\n", encoding="utf-8")

    with caplog.at_level("WARNING"):
        deck = DynaParser.read(tmp_path / "a.k")

    assert [inc.filename for inc in deck.includes] == ["a.k", "b.k"]
    assert "cycle" in caplog.text


def test_the_same_include_from_two_parents_is_not_a_cycle(tmp_path: Path) -> None:
    # Only the chain is checked: a file reached twice by different routes is
    # ordinary deck structure and must still be read both times.
    (tmp_path / "shared.k").write_text("*PARAMETER\nRrho         7.85e-9\n",
                                       encoding="utf-8")
    (tmp_path / "left.k").write_text("*INCLUDE\nshared.k\n", encoding="utf-8")
    (tmp_path / "right.k").write_text("*INCLUDE\nshared.k\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE\nleft.k\n*INCLUDE\nright.k\n*END\n", encoding="utf-8")

    deck = DynaParser.read(tmp_path / "main.k")

    assert [inc.filename for inc in deck.includes].count("shared.k") == 2


def test_a_latin_1_deck_is_read_rather_than_refused(tmp_path: Path) -> None:
    # A title written on a Latin-1 workstation is not valid UTF-8; decoding it
    # strictly used to abort the read of an otherwise good model.
    master = tmp_path / "main.k"
    master.write_bytes(
        "*KEYWORD\n*PART\nR\xfcckenlehne\n         1         1         1\n*END\n"
        .encode("latin-1"))

    deck = DynaParser.read(master)

    assert deck.filter("*PART")[0].title == "Rückenlehne"


def test_structured_export_of_an_absolute_include_stays_in_the_output_dir(
        tmp_path: Path) -> None:
    # "out_dir / absolute path" is the absolute path, so this used to write the
    # edited model straight back over the file it was read from.
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    child = src / "child.k"
    child.write_text("*NODE\n       1             1.5             0.0             0.0\n",
                     encoding="utf-8")
    (src / "main.k").write_text(f"*KEYWORD\n*INCLUDE\n{child}\n*END\n", encoding="utf-8")
    deck = DynaParser.read(src / "main.k")
    original = child.read_text(encoding="utf-8")
    deck.geometry.overlay({1: [9.0, 9.0, 9.0]})

    deck.write_structured(out)

    assert child.read_text(encoding="utf-8") == original       # source untouched
    assert (out / "child.k").is_file()                         # written here instead
    assert "9.0" in (out / "child.k").read_text(encoding="utf-8")
    assert DynaParser.read(out / "main.k").get_nodes() == {1: [9.0, 9.0, 9.0]}
    # Export must not rewrite the live deck's source references.
    assert deck.includes.master.keywords[1].path_text == str(child)


def test_structured_export_does_not_collide_flattened_names(tmp_path: Path) -> None:
    # Two absolute includes with the same bare name flatten onto one path; the
    # second must not overwrite the first.
    src, out = tmp_path / "src", tmp_path / "out"
    (src / "a").mkdir(parents=True)
    (src / "b").mkdir(parents=True)
    for sub, nid in (("a", 1), ("b", 2)):
        (src / sub / "part.k").write_text(
            f"*NODE\n{nid:8d}             0.0             0.0             0.0\n",
            encoding="utf-8")
    (src / "main.k").write_text(
        f"*KEYWORD\n*INCLUDE\n{src / 'a' / 'part.k'}\n"
        f"*INCLUDE\n{src / 'b' / 'part.k'}\n*END\n", encoding="utf-8")
    deck = DynaParser.read(src / "main.k")

    deck.write_structured(out)

    assert (out / "part.k").is_file() and (out / "part_2.k").is_file()
    # Neither exported reference may lead back to the original files.
    (src / "a" / "part.k").unlink()
    (src / "b" / "part.k").unlink()
    again = DynaParser.read(out / "main.k")
    assert not again.unresolved_includes
    assert set(again.get_nodes()) == {1, 2}


@pytest.mark.parametrize("absolute", [False, True])
def test_structured_export_relocates_nested_transformed_include(
        tmp_path: Path, absolute: bool) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    (src / "assembly").mkdir(parents=True)
    (src / "nodes.k").write_text("*NODE\n1,2,3,4\n")
    parent = src / "assembly" / "parent.k"
    child_path = str(src / "nodes.k") if absolute else "../nodes.k"
    parent_text = f"*INCLUDE_TRANSFORM\n{child_path}\n100,0,0,0,0,0,0,0\n"
    parent.write_text(parent_text)
    master = src / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE\nassembly/parent.k\n*END\n")
    deck = DynaParser.read(master)
    before = deck.write_string()

    deck.write_structured(out)
    assert deck.write_string() == before
    assert parent.read_text() == parent_text
    (src / "nodes.k").unlink()
    again = DynaParser.read(out / "main.k")
    assert not again.unresolved_includes
    assert again.get_nodes() == {101: [2.0, 3.0, 4.0]}


def test_a_child_file_keeps_its_own_header_lines(tmp_path: Path) -> None:
    # A child's leading lines were skipped outright, so a structured re-export
    # dropped the file's header comment -- provenance, units, a tool stamp.
    (tmp_path / "sub.k").write_text(
        "$ generated by the mesher\n$ units: kg-mm-ms\n"
        "*NODE\n       1             1.5             0.0             0.0\n",
        encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "$ master header\n*KEYWORD\n*INCLUDE\nsub.k\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")

    child = deck.includes.by_name("sub.k")
    assert child.preamble == ["$ generated by the mesher", "$ units: kg-mm-ms"]
    assert deck.preamble == ["$ master header"]        # the master's stays the deck's

    deck.write_structured(tmp_path / "out")

    written = (tmp_path / "out" / "sub.k").read_text(encoding="utf-8")
    assert written.startswith("$ generated by the mesher\n$ units: kg-mm-ms\n*NODE")
    assert (tmp_path / "out" / "main.k").read_text(
        encoding="utf-8").startswith("$ master header\n*KEYWORD")


def test_write_include_carries_the_file_s_header_too(tmp_path: Path) -> None:
    (tmp_path / "sub.k").write_text(
        "$ generated by the mesher\n*NODE\n"
        "       1             1.5             0.0             0.0\n", encoding="utf-8")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nsub.k\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")

    deck.write_include(deck.includes.by_name("sub.k"), tmp_path / "one.k")

    assert (tmp_path / "one.k").read_text(
        encoding="utf-8").startswith("$ generated by the mesher\n*NODE")


# -- a file that could not be found ----------------------------------------- #

def _write_missing_include(root: Path) -> Path:
    """A master naming one include that resolves and one that does not."""
    (root / "there.k").write_text("*PARAMETER\nRrho         7.85e-9\n", encoding="utf-8")
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n*INCLUDE\nthere.k\n*INCLUDE\nnowhere.k\n*END\n", encoding="utf-8"
    )
    return master


def test_missing_include_is_recorded_on_the_deck(tmp_path: Path) -> None:
    deck = DynaParser.read(_write_missing_include(tmp_path))

    # The one that resolved was read; the one that did not is named, with the
    # file that asked for it -- a miss deep in a tree has to say where it was.
    assert [f.filename for f in deck.includes] == ["main.k", "there.k"]
    assert [(u.path_text, u.parent) for u in deck.unresolved_includes] == [
        ("nowhere.k", "main.k")
    ]

    # The marker stays, so a structured export still round-trips the reference
    # (the flat export inlines includes and drops every marker, by design).
    out = tmp_path / "out"
    deck.write_structured(out)
    assert "nowhere.k" in (out / "main.k").read_text()


def test_missing_include_warns(tmp_path: Path, caplog) -> None:
    with caplog.at_level("WARNING", logger="HBMToolbox.DynaParser.io.reader"):
        DynaParser.read(_write_missing_include(tmp_path))
    assert any("nowhere.k" in record.message for record in caplog.records)


def test_missing_include_makes_the_deck_incomplete_not_invalid(tmp_path: Path) -> None:
    """The distinction the report exists to draw.

    A deck short of a file is routinely consistent with itself -- nothing in it
    points at what was never read. Reporting only ``ok`` would call it clean,
    which is the failure this guards against.
    """
    master = tmp_path / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE\nnowhere.k\n*END\n", encoding="utf-8")

    report = DynaParser.read(master).validate()
    assert report.ok                      # nothing contradicts itself ...
    assert not report.complete            # ... and it is still not the whole deck


def test_excluded_and_cyclic_includes_are_not_gaps(tmp_path: Path) -> None:
    """Neither is a file the reader failed to find: both are decisions.

    An ``exclude=`` was asked for, and a cycle is a file already open further up
    the chain -- recording either would make ``complete`` useless by reporting
    intent as loss.
    """
    (tmp_path / "sub.k").write_text("*PARAMETER\nRrho         1.0\n", encoding="utf-8")
    master = tmp_path / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE\nsub.k\n*END\n", encoding="utf-8")
    assert DynaParser.read(master, exclude=["sub.k"]).validate().complete

    (tmp_path / "a.k").write_text("*KEYWORD\n*INCLUDE\nb.k\n*END\n", encoding="utf-8")
    (tmp_path / "b.k").write_text("*INCLUDE\na.k\n", encoding="utf-8")
    assert DynaParser.read(tmp_path / "a.k").validate().complete


def test_deck_with_no_includes_is_complete() -> None:
    assert DynaParser.read_string("*KEYWORD\n*END\n").validate().complete


def test_structured_export_keeps_keywords_added_after_reading(tmp_path: Path) -> None:
    # A keyword added through the deck is in no file's list; the structured
    # writer used to drop it without a word.
    deck = DynaParser.read(_write_model(tmp_path))
    deck.add_part(9, "fresh")
    deck.write_structured(tmp_path / "out")
    back = DynaParser.read(tmp_path / "out" / "main.k")
    assert back.part(9) is not None and back.part(9).title == "fresh"
    assert back.part(9).source_include.filename == "main.k"


def test_structured_export_puts_a_copied_card_beside_its_original(tmp_path: Path) -> None:
    import copy

    (tmp_path / "sub.k").write_text(
        "*SECTION_SHELL\n         2         2\n       2.0\n", encoding="utf-8")
    (tmp_path / "main.k").write_text("*KEYWORD\n*INCLUDE\nsub.k\n*END\n", encoding="utf-8")
    deck = DynaParser.read(tmp_path / "main.k")
    new = copy.deepcopy(deck.section(2))
    new.secid = 7
    deck.add(new)
    deck.write_structured(tmp_path / "out")
    back = DynaParser.read(tmp_path / "out" / "main.k")
    assert back.section(7).source_include.filename == "sub.k"
    assert back.section(2).t1 == back.section(7).t1 == 2.0


def test_an_exclude_with_a_directory_matches_only_that_path(tmp_path) -> None:
    for sub, nid in (("a", 1), ("b", 2)):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "common.k").write_text(
            f"*KEYWORD\n*NODE\n{nid},0,0,0\n*END\n", encoding="utf-8")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE\na/common.k\n*INCLUDE\nb/common.k\n*END\n", encoding="utf-8")

    def nodes(exclude):
        return sorted(DynaParser.read(tmp_path / "main.k", exclude=exclude).get_nodes())

    assert nodes({"a/common.k"}) == [2]
    assert nodes({"a\\common.k"}) == [2]
    assert nodes({"./b/common.k"}) == [1]
    assert nodes({"common.k"}) == []                            # a bare name: any directory


def test_an_exclude_entry_is_a_bare_name_after_normalizing(tmp_path) -> None:
    from HBMToolbox.DynaParser.io.reader import _excluded

    assert _excluded("sub/common.k", {"./common.k"})
    assert _excluded("sub/common.k", {"a/../common.k"})
    assert _excluded("common.k", {".\\common.k"})
    assert not _excluded("b/common.k", {"./a/common.k"})
    assert not _excluded("b/common.k", {"a/common.k"})
    assert _excluded("a/common.k", {"a/./common.k"})
