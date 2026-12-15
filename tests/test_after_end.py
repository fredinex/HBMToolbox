"""``*END`` ends the file it is in, and what follows it is not model content.

LS-DYNA (Manual Vol. I, ``*END`` and ``*INCLUDE``): data in a keyword file beyond
``*END`` is not read, and ``*END`` in an include file terminates that file -- the
parent goes on after its ``*INCLUDE``. The reader keeps such blocks verbatim,
flagged ``after_end``, and the writer puts them back after the ``*END``. A verbatim
block before the ``*END`` is written back after the keyword it followed.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser

BACKENDS = ["python", pytest.param(
    "rust:strict", marks=pytest.mark.skipif(
        not DynaParser.rust_available(), reason="Rust backend not built"))]

_PART = "*PART\n{title}\n{pid:>10}{pid:>10}{pid:>10}\n"


def _part(pid: int, title: str) -> str:
    return f"*PART\n{title}\n{pid:>10}         1         1\n"


@pytest.fixture
def tree(tmp_path):
    """main.k -> a.k, b.k; a.k and main.k carry junk and a part after their *END."""
    (tmp_path / "a.k").write_text(
        "*KEYWORD\n" + _part(1, "from_a") + "*END\n"
        "*FOO_A\n  junk after a end\n" + _part(9, "ghost_after_a_end"))
    (tmp_path / "b.k").write_text("*KEYWORD\n" + _part(3, "from_b") + "*END\n")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE\na.k\n" + _part(2, "master_after_include")
        + "*INCLUDE\nb.k\n*END\n*FOO_MASTER\n  junk after master end\n")
    return tmp_path / "main.k"


def _pids(deck) -> set[int]:
    return {kw.pid for kw in deck.keywords if kw.name == "*PART"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_include_s_end_ends_that_file_only(tree, backend) -> None:
    deck = DynaParser.read(tree, backend=backend)

    # part 9 stands after a.k's *END: LS-DYNA never sees it. The master goes on
    # after the *INCLUDE, and its second include is read.
    assert _pids(deck) == {1, 2, 3}
    assert {kw.name: kw.source_include.filename for kw in deck.after_end_blocks
            if kw.name != "*PART"} == {"*FOO_A": "a.k", "*FOO_MASTER": "main.k"}
    ghost = [kw for kw in deck.after_end_blocks if kw.name == "*PART"]
    assert len(ghost) == 1 and ghost[0].source_include.filename == "a.k"
    assert all(kw.after_end for kw in deck.after_end_blocks)
    assert deck.unsupported_names == []          # not model content


@pytest.mark.parametrize("backend", BACKENDS)
def test_blocks_after_end_do_not_warn_as_unsupported(tree, backend, caplog) -> None:
    with caplog.at_level("WARNING", logger="HBMToolbox.DynaParser.io.reader"):
        DynaParser.read(tree, backend=backend)
    assert not [r for r in caplog.records if "not support" in r.getMessage()]


def test_both_backends_read_the_same(tree) -> None:
    if not DynaParser.rust_available():
        pytest.skip("Rust backend not built")
    py = DynaParser.read(tree, backend="python")
    rs = DynaParser.read(tree, backend="rust:strict")
    assert py.write_string() == rs.write_string()
    for a, b in zip(py.includes, rs.includes, strict=True):
        assert [k.name for k in a.source_order] == [k.name for k in b.source_order]
        assert ([k.write() for k in a.source_order] == [k.write() for k in b.source_order])


@pytest.mark.parametrize("backend", BACKENDS)
def test_flat_write_keeps_everything_after_the_one_end(tree, backend) -> None:
    deck = DynaParser.read(tree, backend=backend)
    text = deck.write_string()

    head, _, tail = text.partition("*END\n")
    assert "*FOO" not in head and "ghost_after_a_end" not in head
    assert tail.index("*FOO_A") < tail.index("ghost_after_a_end") < tail.index("*FOO_MASTER")
    assert text.count("*END") == 1

    again = DynaParser.read_string(text, backend=backend)
    assert _pids(again) == {1, 2, 3}
    assert [kw.name for kw in again.after_end_blocks] == ["*FOO_A", "*PART", "*FOO_MASTER"]
    assert again.write_string() == text


@pytest.mark.parametrize("backend", BACKENDS)
def test_structured_write_keeps_each_file_s_blocks_after_its_own_end(
        tree, tmp_path, backend) -> None:
    deck = DynaParser.read(tree, backend=backend)
    out = tmp_path / "out"
    deck.write_structured(out)

    a = (out / "a.k").read_text()
    assert a.index("*END") < a.index("*FOO_A") < a.index("ghost_after_a_end")
    main = (out / "main.k").read_text()
    assert main.index("*END") < main.index("*FOO_MASTER")
    assert "*FOO" not in (out / "b.k").read_text()

    again = DynaParser.read(out / "main.k", backend=backend)
    assert _pids(again) == {1, 2, 3}
    assert [(kw.name, kw.source_include.filename) for kw in again.after_end_blocks] == [
        (kw.name, kw.source_include.filename) for kw in deck.after_end_blocks]
    for name in ("a.k", "main.k"):
        again.write_structured(tmp_path / "out2")
        assert (tmp_path / "out2" / name).read_text() == (out / name).read_text()


def test_in_place_write_keeps_blocks_after_end(tree) -> None:
    deck = DynaParser.read(tree)
    before = (tree.parent / "a.k").read_text()
    deck.write_in_place()
    after = (tree.parent / "a.k").read_text()
    assert after.index("*END") < after.index("*FOO_A") < after.index("ghost_after_a_end")
    again = DynaParser.read(tree)
    assert _pids(again) == {1, 2, 3}
    assert [kw.name for kw in again.after_end_blocks] == ["*FOO_A", "*PART", "*FOO_MASTER"]
    assert "ghost_after_a_end" in before


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_include_after_end_is_not_followed(tmp_path, backend) -> None:
    (tmp_path / "late.k").write_text("*KEYWORD\n" + _part(7, "late") + "*END\n")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n" + _part(1, "one") + "*END\n*INCLUDE\nlate.k\n")
    deck = DynaParser.read(tmp_path / "main.k", backend=backend)

    assert _pids(deck) == {1}
    assert [kw.name for kw in deck.after_end_blocks] == ["*INCLUDE"]
    assert [inc.filename for inc in deck.includes] == ["main.k"]
    assert deck.write_string().endswith("*END\n*INCLUDE\nlate.k\n")


@pytest.mark.parametrize("backend", BACKENDS)
def test_after_end_drop_discards_them_but_keeps_group(tmp_path, backend) -> None:
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n" + _part(1, "one") + "*END\n" + _part(9, "ghost")
        + "*FOO\nx\n*GROUP\noccupant\n1\nPART 100:199\n")
    deck = DynaParser.read(tmp_path / "main.k", backend=backend, after_end="drop")

    assert _pids(deck) == {1}
    assert deck.unsupported == []
    assert [kw.name for kw in deck.keywords].count("*GROUP") == 1
    assert deck.write_string() == (
        "*KEYWORD\n" + _part(1, "one") + "*END\n*GROUP\noccupant\n1\nPART 100:199\n")

    kept = DynaParser.read(tmp_path / "main.k", backend=backend)
    assert [kw.name for kw in kept.after_end_blocks] == ["*PART", "*FOO"]
    with pytest.raises(ValueError, match="after_end"):
        DynaParser.read(tmp_path / "main.k", after_end="maybe")
    with pytest.raises(ValueError, match="after_end"):
        DynaParser.read_string("*KEYWORD\n*END\n", after_end="")


@pytest.mark.parametrize("backend", BACKENDS)
def test_group_and_primer_tree_after_end_stay_structured(backend) -> None:
    text = ("*KEYWORD\n*END\n*GROUP\noccupant\n1\nPART 100:199\n"
            "*DUMMY_START\n         1a dummy\n*DUMMY_END\n")
    deck = DynaParser.read_string(text, backend=backend)

    assert deck.unsupported == []
    group, start = (kw for kw in deck.keywords if kw.name in ("*GROUP", "*DUMMY_START"))
    assert group.after_end and start.after_end
    assert not next(kw for kw in deck.keywords if kw.name == "*KEYWORD").after_end
    assert deck.write_string() == deck.write_string(keep_unsupported=False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_partial_read_keeps_post_end_group_raw_after_the_end(backend) -> None:
    text = "*KEYWORD\n*END\n*GROUP\noccupant\n1\nPART 100:199\n"
    deck = DynaParser.read_string(text, backend=backend, keywords={"*PART"})
    assert [kw.name for kw in deck.after_end_blocks] == ["*GROUP"]
    assert deck.write_string() == text


@pytest.mark.parametrize("backend", BACKENDS)
def test_source_order_is_the_file_as_read(tree, backend) -> None:
    deck = DynaParser.read(tree, backend=backend)
    by_name = {inc.filename: inc for inc in deck.includes}

    assert [kw.name for kw in by_name["a.k"].source_order] == [
        "*KEYWORD", "*PART", "*END", "*FOO_A", "*PART"]
    assert [kw.name for kw in by_name["main.k"].source_order] == [
        "*KEYWORD", "*INCLUDE", "*PART", "*INCLUDE", "*END", "*FOO_MASTER"]
    # a snapshot: an edit does not reorder it, but a removed keyword drops out
    # (the read order must not keep it alive)
    deck.remove(deck.parts[0])
    assert [kw.name for kw in by_name["a.k"].source_order] == [
        "*KEYWORD", "*END", "*FOO_A", "*PART"]


_ANCHORED = (
    "*KEYWORD\n"
    + _part(1, "one")
    + "*EM_CONTROL\n         1\n"
    + "*MAT_ELASTIC\n         1  1.00E-06     200.0       0.3\n"
    + "*EM_MAT\n         2\n"
    + "*END\n")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_verbatim_block_is_written_after_the_keyword_it_followed(backend) -> None:
    deck = DynaParser.read_string(_ANCHORED, backend=backend)
    text = deck.write_string()

    names = [line for line in text.splitlines() if line.startswith("*")]
    # the writer sorts *MAT_ before *PART; each block goes where its anchor does
    assert names == ["*KEYWORD", "*MAT_ELASTIC", "*EM_MAT", "*PART", "*EM_CONTROL", "*END"]
    em_control, em_mat = deck.unsupported
    assert em_control.anchor.name == "*PART" and em_mat.anchor.name == "*MAT_ELASTIC"
    assert DynaParser.read_string(text, backend=backend).write_string() == text


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_blocks_after_one_keyword_keep_their_order(backend) -> None:
    text = "*KEYWORD\n" + _part(1, "one") + "*EM_A\n1\n*EM_B\n2\n" + _part(2, "two") + "*END\n"
    assert DynaParser.read_string(text, backend=backend).write_string() == text


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_block_whose_anchor_is_gone_goes_before_the_end(backend) -> None:
    deck = DynaParser.read_string(_ANCHORED, backend=backend)
    deck.remove(deck.parts[0])
    names = [line for line in deck.write_string().splitlines() if line.startswith("*")]
    assert names == ["*KEYWORD", "*MAT_ELASTIC", "*EM_MAT", "*EM_CONTROL", "*END"]
    # a block read first in its file follows the *KEYWORD line
    text = "*KEYWORD\n*EM_FIRST\n1\n" + _part(1, "one") + "*END\n"
    first = DynaParser.read_string(text, backend=backend)
    assert first.unsupported[0].anchor.name == "*KEYWORD"
    assert first.write_string() == text


def _elastic(mid: int) -> str:
    return f"*MAT_ELASTIC\n{mid:>10}  1.00E-06     200.0       0.3\n"


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_verbatim_mat_add_goes_after_its_material(backend) -> None:
    """An extension of a material card is written right after that material --
    and after the extensions of it the reader knows -- wherever it stood."""
    text = ("*KEYWORD\n"
            "*MAT_ADD_THERMAL_EXPANSION\n         1         5       1.0\n"  # first: no anchor
            + _elastic(2)
            + "*MAT_ADD_DAMAGE_DIEM_TITLE\ndiem\n$ mid\n         2         1\n"
            + _part(1, "one")
            + "*MAT_ADD_EROSION\n         1\n" + " " * 80 + "\n"
            + "*MAT_ADD_FATIGUE\n1, 2, 3\n"                                   # free format
            + "*MAT_ADD_PORE_AIR\n         7\n"                                # no material 7
            + _elastic(1)
            + "*END\n")
    deck = DynaParser.read_string(text, backend=backend)
    out = deck.write_string()
    names = [line for line in out.splitlines() if line.startswith("*")]
    assert names == ["*KEYWORD",
                     "*MAT_ELASTIC", "*MAT_ADD_EROSION",
                     "*MAT_ADD_THERMAL_EXPANSION", "*MAT_ADD_FATIGUE",
                     "*MAT_ADD_PORE_AIR",  # no material 7: after what it followed
                     "*MAT_ELASTIC", "*MAT_ADD_DAMAGE_DIEM_TITLE",
                     "*PART", "*END"]
    assert DynaParser.read_string(out, backend=backend).write_string() == out


def test_a_verbatim_mat_add_reads_its_mid_in_long_format() -> None:
    text = ("*KEYWORD LONG=Y\n"
            "*MAT_ADD_THERMAL_EXPANSION\n" + f"{1:>20}{5:>20}\n"
            + "*MAT_ELASTIC\n" + "".join(f"{v:>20}" for v in (2, 1e-6, 200.0, 0.3)) + "\n"
            + "*MAT_ELASTIC\n" + "".join(f"{v:>20}" for v in (1, 1e-6, 200.0, 0.3)) + "\n"
            + "*END\n")
    names = [line for line in DynaParser.read_string(text).write_string().splitlines()
             if line.startswith("*")]
    assert names[1:4] == ["*MAT_ELASTIC", "*MAT_ADD_THERMAL_EXPANSION", "*MAT_ELASTIC"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_removed_keyword_is_not_kept_alive_by_the_read_order(backend) -> None:
    import gc
    import weakref

    deck = DynaParser.read_string(_ANCHORED, backend=backend)
    part = deck.parts[0]
    gone = weakref.ref(part)
    deck.remove(part)
    del part
    gc.collect()
    assert gone() is None
    names = [line for line in deck.write_string().splitlines() if line.startswith("*")]
    assert names == ["*KEYWORD", "*MAT_ELASTIC", "*EM_MAT", "*EM_CONTROL", "*END"]


def test_keep_unsupported_false_drops_every_verbatim_block(tree, tmp_path) -> None:
    deck = DynaParser.read(tree)
    assert "*FOO" not in deck.write_string(keep_unsupported=False)
    deck.write_structured(tmp_path / "out", keep_unsupported=False)
    assert "*FOO" not in (tmp_path / "out" / "a.k").read_text()
    assert "ghost" not in (tmp_path / "out" / "a.k").read_text()


def test_a_copied_deck_writes_the_same() -> None:
    import copy

    deck = DynaParser.read_string(_ANCHORED)
    assert copy.deepcopy(deck).write_string() == deck.write_string()


def test_merging_a_deck_carries_its_blocks_after_end() -> None:
    master = DynaParser.read_string("*KEYWORD\n" + _part(1, "one") + "*END\n")
    other = DynaParser.read_string("*KEYWORD\n" + _part(2, "two") + "*END\n*FOO\nx\n")
    master.add_deck(other)
    text = master.write_string()
    assert _pids(master) == {1, 2} and text.endswith("*END\n*FOO\nx\n")


@pytest.mark.parametrize("backend", BACKENDS)
def test_replace_gives_the_read_slot_and_the_blocks_to_the_new_keyword(backend) -> None:
    import copy
    import gc
    import weakref

    deck = DynaParser.read_string(_ANCHORED, backend=backend)
    part = deck.parts[0]
    new = copy.deepcopy(part)
    gone = weakref.ref(part)
    deck.replace(part, new)
    del part
    gc.collect()
    assert gone() is None
    em_control = next(kw for kw in deck.unsupported if kw.name == "*EM_CONTROL")
    assert em_control.anchor is new
    order = [kw.name for kw in deck.includes.master.source_order]
    assert order.index("*PART") + 1 == order.index("*EM_CONTROL")
    names = [line for line in deck.write_string().splitlines() if line.startswith("*")]
    assert names.index("*EM_CONTROL") == names.index("*PART") + 1
    # a later removal of the new keyword still releases it and frees the block
    deck.remove(new)
    assert em_control.anchor is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_removal_stays_correct_on_a_copied_deck(backend) -> None:
    import copy
    import pickle

    deck = DynaParser.read_string(_ANCHORED, backend=backend)
    deck.remove(deck.parts[0])           # builds the indexes on the original
    # a deck holds locks and is not pickled, but its include files can be
    master_copy = pickle.loads(pickle.dumps(deck.includes.master))
    assert [k.name for k in master_copy.source_order] == [
        k.name for k in deck.includes.master.source_order]
    master_copy.discard(master_copy.keywords[0])
    assert len(master_copy.source_order) == len(deck.includes.master.source_order) - 1
    clone = copy.deepcopy(deck)
    master = clone.includes.master
    kw = next(k for k in clone.keywords if k.name == "*MAT_ELASTIC")
    before = len(master.source_order)
    clone.remove(kw)
    assert len(master.source_order) == before - 1
    em_mat = next(b for b in clone.unsupported if b.name == "*EM_MAT")
    assert em_mat.anchor is None
    # the original is untouched by what is done to its copy
    assert len(deck.includes.master.source_order) == before
    original = next(b for b in deck.unsupported if b.name == "*EM_MAT")
    assert original.anchor is not None and original.anchor.name == "*MAT_ELASTIC"


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_removed_verbatim_block_leaves_the_read_order(backend) -> None:
    import gc
    import weakref

    deck = DynaParser.read_string(_ANCHORED, backend=backend)
    block = next(b for b in deck.unsupported if b.name == "*EM_MAT")
    gone = weakref.ref(block)
    deck.remove(block)
    del block
    gc.collect()
    assert gone() is None
    assert "*EM_MAT" not in [kw.name for kw in deck.includes.master.source_order]


def test_removing_many_keywords_is_not_quadratic() -> None:
    import time

    n = 3000
    deck = DynaParser.read_string(
        "*KEYWORD\n" + "".join(_part(i, f"p{i}") for i in range(1, n + 1)) + "*END\n")
    start = time.perf_counter()
    deck.remove_parts(list(range(1, n + 1)))
    assert time.perf_counter() - start < 0.5
    assert deck.includes.master.source_order[0].name == "*KEYWORD"


def test_replacing_every_keyword_of_a_file_is_not_quadratic() -> None:
    import copy
    import time

    n = 3000
    deck = DynaParser.read_string(
        "*KEYWORD\n" + "".join(_part(i, f"p{i}") for i in range(1, n + 1)) + "*END\n")
    parts = list(deck.parts)
    fresh = [copy.copy(part) for part in parts]
    start = time.perf_counter()
    for old, new in zip(parts, fresh, strict=True):
        deck.replace(old, new)
    assert time.perf_counter() - start < 0.5
    master = deck.includes.master
    assert all(master.contains(new) for new in fresh)
    assert not any(master.contains(old) for old in parts)


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_material_is_followed_by_an_empty_comment_line(backend) -> None:
    """A ``$`` closes each material's group -- after its ``*MAT_ADD_*`` cards,
    known or verbatim -- and a file written again comes out the same."""
    text = ("*KEYWORD\n" + _elastic(1)
            + "*MAT_ADD_THERMAL_EXPANSION\n         1         5       1.0\n"
            + "*MAT_FOO\n         3\n" + _elastic(2) + _part(1, "one") + "*END\n")
    out = DynaParser.read_string(text, backend=backend).write_string()
    marks = [line for line in out.splitlines() if line[:1] in "*$"]
    assert marks == ["*KEYWORD", "*MAT_ELASTIC", "*MAT_ADD_THERMAL_EXPANSION", "$",
                     "*MAT_FOO", "$", "*MAT_ELASTIC", "$", "*PART", "*END"]
    assert DynaParser.read_string(out, backend=backend).write_string() == out


def test_no_material_separator_inside_a_hash_block() -> None:
    text = ("*KEYWORD\n*HASH_BEGIN\n" + _elastic(1) + "*HASH_END\nabc\n"
            + _elastic(2) + "*END\n")
    deck = DynaParser.read_string(text)
    lines = deck.write_string().splitlines()
    inside = lines[lines.index("*HASH_BEGIN"):lines.index("*HASH_END")]
    assert "$" not in inside
    assert lines[-2] == "$"                       # the material outside gets one


def _p(name: str) -> str:
    return f"{name:<10}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_mat_add_card_with_a_parameter_id_follows_its_material(backend) -> None:
    """A ``*MAT_ADD_*`` card naming its material by ``&parameter`` is written
    right under it: matched by the value where the deck defines the parameter
    (so a numbered material and a parametrized extension go together, sorted
    by that value), else by the name."""
    text = ("*KEYWORD\n*PARAMETER\nIHM000100       100\nIHM000050        50\n"
            "*MAT_ADD_EROSION\n" + _p("&HM000100") + "       0.0       0.0       0.0       0.3\n"
            + "       0.0" * 8 + "\n"
            "*MAT_ADD_DAMAGE_GISSMO\n" + _p("&HM000050") + "                   1       1.0\n"
            "       100\n"
            "*MAT_ADD_EROSION\n" + _p("&NOPE") + "       0.0       0.0       0.0       0.2\n"
            + "       0.0" * 8 + "\n"
            "*MAT_ADD_THERMAL_EXPANSION\n" + _p("&HM000100") + "         5       1.0\n"
            "*MAT_ELASTIC\n" + _p("&NOPE") + "     1e-06     200.0       0.3\n"
            "*MAT_ELASTIC\n" + _p("&HM000100") + "     1e-06     200.0       0.3\n"
            + _elastic(70) + _elastic(50) + "*END\n")
    out = DynaParser.read_string(text, backend=backend).write_string()
    lines = out.splitlines()
    # each material card with the id it was written with, and the separators
    marks = [f"{line} {lines[i + 1][:10].strip()}" if line.startswith("*MAT") else line
             for i, line in enumerate(lines) if line.startswith("*MAT") or line == "$"]
    assert marks == ["*MAT_ELASTIC 50", "*MAT_ADD_DAMAGE_GISSMO &HM000050", "$",
                     "*MAT_ELASTIC 70", "$",
                     "*MAT_ELASTIC &HM000100", "*MAT_ADD_EROSION &HM000100",
                     "*MAT_ADD_THERMAL_EXPANSION &HM000100", "$",
                     "*MAT_ELASTIC &NOPE", "*MAT_ADD_EROSION &NOPE", "$"]
    assert DynaParser.read_string(out, backend=backend).write_string() == out
