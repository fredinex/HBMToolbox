"""The export plan of ``write_structured``: one function decides where each
include file lands, and the writer and any preview use it."""

from __future__ import annotations

from pathlib import Path

from HBMToolbox import DynaParser
from HBMToolbox.DynaParser.io.writer import structured_paths


def _deck_with_same_names(tmp_path):
    for sub in ("p", "q"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "same.k").write_text("*KEYWORD\n*END\n")
    (tmp_path / "keep.k").write_text("*KEYWORD\n*END\n")
    (tmp_path / "main.k").write_text(
        f"*KEYWORD\n*INCLUDE\n{tmp_path / 'p' / 'same.k'}\n"
        f"*INCLUDE\n{tmp_path / 'q' / 'same.k'}\n*INCLUDE\nkeep.k\n*END\n")
    return DynaParser.read(tmp_path / "main.k")


def test_plan_dedupes_flattens_and_matches_the_writer(tmp_path) -> None:
    deck = _deck_with_same_names(tmp_path)
    out = tmp_path / "out"
    plan = structured_paths(deck.includes, out)
    assert [p.relative_to(out).as_posix() for _inc, p in plan] == [
        "main.k", "same.k", "same_2.k", "keep.k"]
    assert not out.exists()                      # a plan touches nothing
    written = deck.write_structured(out)
    assert [p for _i, p in plan] == [Path(p) for _i, p in written]
    assert all(p.is_file() for _i, p in plan)
