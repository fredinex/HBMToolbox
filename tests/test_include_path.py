"""``*INCLUDE_PATH``: declaring where include files live, and finding them there.

An ``*INCLUDE`` is looked for beside its parent first and on the deck's search
path after -- the directories its ``*INCLUDE_PATH`` keywords declare, plus any
the caller passed. These tests pin the search order, what happens when nothing
matches, and that a deck which needs a search path still writes one out.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.model.includes import SearchPath

BACKENDS = ["python"] + (["rust:strict"] if DynaParser.rust_available() else [])


def _card(value: str) -> str:
    """The ``*PARAMETER`` card ``Rrho = value``, in its 10-column fields."""
    return f"R{'rho':<9}{value:>10}"


def _library(root: Path, name: str = "lib", value: str = "7.85e-9") -> Path:
    """A component directory holding one include file (a *PARAMETER as content)."""
    library = root / name
    library.mkdir()
    (library / "part.k").write_text(f"*PARAMETER\n{_card(value)}\n", encoding="utf-8")
    return library


def _master(root: Path, *path_lines: str, include: str = "part.k") -> Path:
    """A master file declaring ``path_lines`` as its search path, then an *INCLUDE."""
    master = root / "main.k"
    master.write_text(
        "*KEYWORD\n" + "".join(path_lines) + f"*INCLUDE\n{include}\n*END\n",
        encoding="utf-8",
    )
    return master


def _rho(deck: DynaParser.Deck) -> str | None:
    """The value of the parameter the include file carries, or None if unread."""
    parameter = deck.get_parameters().get("rho")
    return parameter.raw if parameter is not None else None


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_include_is_found_on_a_declared_path(tmp_path: Path, backend: str) -> None:
    library = _library(tmp_path)
    master = _master(tmp_path, f"*INCLUDE_PATH\n{library}\n")

    deck = DynaParser.read(master, backend=backend)

    # The child was found in the library directory and its content is in the deck.
    assert _rho(deck) == "7.85e-9"
    assert sorted(f.filename for f in deck.includes) == ["main.k", "part.k"]
    assert deck.includes.by_name("part.k").resolved == (library / "part.k").resolve()


def test_the_declared_directories_are_kept_on_the_deck(tmp_path: Path) -> None:
    library = _library(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    master = _master(tmp_path, f"*INCLUDE_PATH\n{library}\n{other}\n{library}\n")

    deck = DynaParser.read(master)

    # In declaration order, and the repeated directory is on it once.
    assert list(deck.include_paths) == [library, other]


def test_beside_the_parent_wins_over_the_search_path(tmp_path: Path) -> None:
    _library(tmp_path, value="1.0")
    (tmp_path / "part.k").write_text(f"*PARAMETER\n{_card('2.0')}\n", encoding="utf-8")
    master = _master(tmp_path, f"*INCLUDE_PATH\n{tmp_path / 'lib'}\n")

    # The file next to the master is the one the deck means; the path is a fallback.
    assert _rho(DynaParser.read(master)) == "2.0"


def test_the_first_matching_directory_on_the_path_wins(tmp_path: Path) -> None:
    first = _library(tmp_path, "first", value="1.0")
    second = _library(tmp_path, "second", value="2.0")
    master = _master(tmp_path, f"*INCLUDE_PATH\n{first}\n{second}\n")

    assert _rho(DynaParser.read(master)) == "1.0"


def test_caller_paths_are_searched_before_the_deck_s_own(tmp_path: Path) -> None:
    declared = _library(tmp_path, "declared", value="1.0")
    override = _library(tmp_path, "override", value="2.0")
    master = _master(tmp_path, f"*INCLUDE_PATH\n{declared}\n")

    # Passing a directory in is pointing the reader at where the files actually
    # are, which overrides what the deck claims -- so it is searched first.
    deck = DynaParser.read(master, include_paths=[override])
    assert _rho(deck) == "2.0"
    assert list(deck.include_paths) == [override, declared]


def test_a_caller_path_finds_what_the_deck_cannot(tmp_path: Path) -> None:
    library = _library(tmp_path)
    master = _master(tmp_path)  # no *INCLUDE_PATH at all

    assert _rho(DynaParser.read(master)) is None
    assert _rho(DynaParser.read(master, include_paths=[library])) == "7.85e-9"


def test_a_relative_directory_resolves_against_the_declaring_file(tmp_path: Path) -> None:
    # The deck sits in a subdirectory and names the library relative to itself.
    _library(tmp_path, "lib")
    deck_dir = tmp_path / "run"
    deck_dir.mkdir()
    master = _master(deck_dir, "*INCLUDE_PATH\n../lib\n")

    deck = DynaParser.read(master)
    assert _rho(deck) == "7.85e-9"
    assert list(deck.include_paths) == [deck_dir / ".." / "lib"]


def test_a_path_declared_in_the_master_serves_a_nested_include(tmp_path: Path) -> None:
    library = _library(tmp_path)
    (tmp_path / "mid.k").write_text("*INCLUDE\npart.k\n", encoding="utf-8")
    master = _master(tmp_path, f"*INCLUDE_PATH\n{library}\n", include="mid.k")

    # part.k is named by mid.k, which is beside the master; neither directory
    # holds it, so it is found on the path the master declared.
    deck = DynaParser.read(master)
    assert _rho(deck) == "7.85e-9"
    assert deck.includes.by_name("part.k").parent.filename == "mid.k"


def test_a_path_declared_below_the_include_does_not_serve_it(tmp_path: Path) -> None:
    library = _library(tmp_path)
    master = tmp_path / "main.k"
    master.write_text(
        f"*KEYWORD\n*INCLUDE\npart.k\n*INCLUDE_PATH\n{library}\n*END\n",
        encoding="utf-8",
    )

    # Read in order, exactly as the solver does: the include is resolved before
    # the path exists. This is why the writer emits *INCLUDE_PATH above *INCLUDE.
    assert _rho(DynaParser.read(master)) is None


def test_the_writer_puts_the_search_path_above_the_includes(tmp_path: Path) -> None:
    library = _library(tmp_path)
    master = _master(tmp_path, f"*INCLUDE_PATH\n{library}\n")
    deck = DynaParser.read(master)

    out = tmp_path / "out"
    deck.write_structured(out)
    written = (out / "main.k").read_text()
    assert written.index("*INCLUDE_PATH") < written.index("\n*INCLUDE\n")

    # And the exported model reads back with its child resolved -- here beside the
    # master, since a structured export writes every file into one directory.
    assert _rho(DynaParser.read(out / "main.k")) == "7.85e-9"


def test_include_path_relative_is_supported_and_round_trips(tmp_path: Path) -> None:
    _library(tmp_path, "lib")
    deck_dir = tmp_path / "run"
    deck_dir.mkdir()
    master = _master(deck_dir, "*INCLUDE_PATH_RELATIVE\n../lib\n")

    deck = DynaParser.read(master)
    assert _rho(deck) == "7.85e-9"

    keyword = deck.filter("*INCLUDE_PATH")[0]
    assert keyword.relative and keyword.paths == ["../lib"]
    # Written back verbatim, option and all -- it used to be unsupported, which
    # meant a deck that needed a search path lost it on the way out.
    assert "*INCLUDE_PATH_RELATIVE\n../lib\n" in deck.write_string()


def test_plain_and_relative_declare_the_same_directories(tmp_path: Path) -> None:
    _library(tmp_path, "lib")
    deck_dir = tmp_path / "run"
    deck_dir.mkdir()

    plain = DynaParser.read(_master(deck_dir, "*INCLUDE_PATH\n../lib\n"))
    (deck_dir / "main.k").unlink()
    relative = DynaParser.read(_master(deck_dir, "*INCLUDE_PATH_RELATIVE\n../lib\n"))

    # The reader has no working directory to distinguish them by: both anchor on
    # the file that declared them, so both find the file.
    assert list(plain.include_paths) == list(relative.include_paths)
    assert _rho(plain) == _rho(relative) == "7.85e-9"


def test_comments_in_the_block_are_not_directories(tmp_path: Path) -> None:
    library = _library(tmp_path)
    master = _master(tmp_path, f"*INCLUDE_PATH\n$ the shared component library\n{library}\n")

    deck = DynaParser.read(master)
    assert deck.filter("*INCLUDE_PATH")[0].paths == [str(library)]
    assert _rho(deck) == "7.85e-9"


def test_a_missing_absolute_include_is_not_matched_by_name(tmp_path: Path) -> None:
    library = _library(tmp_path)
    master = _master(tmp_path, f"*INCLUDE_PATH\n{library}\n",
                     include="/models/from/another/machine/part.k")

    # There is a part.k on the path, but it is not the file this deck asked for.
    # The include stays unresolved rather than binding to a namesake.
    deck = DynaParser.read(master)
    assert _rho(deck) is None
    assert [f.filename for f in deck.includes] == ["main.k"]


def test_a_string_deck_follows_an_include_only_when_given_a_path(tmp_path: Path) -> None:
    library = _library(tmp_path)
    text = "*KEYWORD\n*INCLUDE\npart.k\n*END\n"

    assert _rho(DynaParser.read_string(text)) is None
    assert _rho(DynaParser.read_string(text, include_paths=[library])) == "7.85e-9"


def test_search_path_locate_rejects_an_empty_reference(tmp_path: Path) -> None:
    assert SearchPath([tmp_path]).locate("   ", tmp_path) is None


def test_search_path_add_reports_whether_it_was_new(tmp_path: Path) -> None:
    path = SearchPath()
    assert path.add(tmp_path) is True
    assert path.add(tmp_path) is False
    assert len(path) == 1 and bool(path)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_windows_search_path_and_include_name_are_found(tmp_path: Path, backend) -> None:
    """A deck made on Windows (the OVTO load cases): ``.\\_env`` on the search
    path, ``sub\\part.k`` as an include name. On Linux a backslash is part of a
    file name; tried as written first, then with ``/``."""
    _library(tmp_path, "_env")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "more.k").write_text(f"*PARAMETER\n{_card('2.0').replace('rho', 'two')}\n",
                                encoding="utf-8")
    master = tmp_path / "main.k"
    master.write_text("*KEYWORD\n*INCLUDE_PATH_RELATIVE\n.\\_env\n"
                      "*INCLUDE\npart.k\n*INCLUDE\nsub\\more.k\n*END\n", encoding="utf-8")
    deck = DynaParser.read(master, backend=backend)
    assert not deck.unresolved_includes
    assert deck.parameters.resolve("rho") == pytest.approx(7.85e-9)
    assert deck.parameters.resolve("two") == pytest.approx(2.0)
