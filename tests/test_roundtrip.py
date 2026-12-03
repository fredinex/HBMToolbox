"""Data-driven round-trip tests over the keyword corpus.

Every ``.k`` file under ``tests/data/`` becomes a test case automatically -- drop
a new keyfile in and it is exercised with no code changes (planning.txt
section 10).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from roundtrip import normalize, roundtrip_text

DATA = Path(__file__).parent / "data"
CASES = sorted(DATA.rglob("*.k"))


@pytest.mark.parametrize("path", CASES, ids=lambda p: str(p.relative_to(DATA)))
def test_roundtrip_fidelity(path: Path) -> None:
    """Read -> write preserves the model (normalized comparison)."""
    source = path.read_text(encoding="utf-8")
    exported = roundtrip_text(source)
    assert normalize(exported) == normalize(source)


@pytest.mark.parametrize("path", CASES, ids=lambda p: str(p.relative_to(DATA)))
def test_writer_idempotent(path: Path) -> None:
    """Re-exporting the writer's own output is byte-identical."""
    once = roundtrip_text(path.read_text(encoding="utf-8"))
    twice = roundtrip_text(once)
    assert twice == once
