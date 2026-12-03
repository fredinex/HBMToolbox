"""Parser backend selection facade.

These tests do not require the Rust extension to be built: they assert the
default selection and the graceful-degradation logic. When the extension IS
built, they additionally check that 'rust' resolves and the module loads.
"""

from __future__ import annotations

import pytest
from HBMToolbox import DynaParser
from HBMToolbox.DynaParser import _backend


def test_default_resolves_and_read_still_works(monkeypatch) -> None:
    monkeypatch.delenv("HBMTOOLBOX_BACKEND", raising=False)
    DynaParser.set_backend(None)
    try:
        # READ defaults to rust (P2), degrading to python when not built.
        assert DynaParser.get_backend() == "rust"
        expected = "rust" if DynaParser.rust_available() else "python"
        assert _backend.resolve()[0] == expected
    finally:
        DynaParser.set_backend(None)
    assert _backend.resolve("python") == ("python", False)
    # the public API is unchanged regardless of backend
    deck = DynaParser.read_string("*KEYWORD\n*END\n")
    assert deck.write_string() == "*KEYWORD\n*END\n"


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError):
        _backend.resolve("c++")
    with pytest.raises(ValueError):
        DynaParser.set_backend("java")


def test_set_backend_override_roundtrips(monkeypatch) -> None:
    monkeypatch.delenv("HBMTOOLBOX_BACKEND", raising=False)
    try:
        DynaParser.set_backend("python")
        assert DynaParser.get_backend() == "python"
        # env var is consulted only when no explicit override is set
        DynaParser.set_backend(None)
        monkeypatch.setenv("HBMTOOLBOX_BACKEND", "python")
        assert DynaParser.get_backend() == "python"
    finally:
        DynaParser.set_backend(None)


def test_rust_version_tracks_version_file() -> None:
    # The Rust backend's version is injected from the repo-root VERSION file by
    # _rust/build.rs (not the crate's own Cargo version -- that was the bug). The
    # built .so can lag the VERSION file by a patch bump (VERSION auto-increments
    # per commit; the .so is only rebuilt by build.sh), so compare major.minor and
    # require it follow VERSION, not the crate scaffold. Skips if not built.
    if not DynaParser.rust_available():
        pytest.skip("Rust backend not built")
    from pathlib import Path

    version = (Path(__file__).resolve().parent.parent / "VERSION").read_text().strip()
    reported = _backend.rust_module().version()
    assert reported.startswith("dynaparser_rs ")
    rust_ver = reported.split(" ", 1)[1]
    assert rust_ver.split(".")[:2] == version.split(".")[:2], (rust_ver, version)


def test_python_backend_accepts_float_form_integers() -> None:
    # A preprocessor may write an integer column in float form ("1.0"). The scalar
    # Field.parse and the Rust backend both truncate it (as LS-DYNA does); the
    # Python bulk-table path used to raise ValueError instead, so the SAME deck
    # parsed under rust and crashed once it degraded to python (no extension
    # built, or the reader falling back after a Rust failure).
    text = ("*KEYWORD\n*ELEMENT_SHELL\n"
            "       1     1.0       1       2       3       4\n"
            "       2    -1.9       2       3       4       5\n*END\n")
    deck = DynaParser.read_string(text, backend="python")
    pid = deck.filter("*ELEMENT_SHELL")[0].table.column("pid").tolist()
    assert pid == [1, -1]              # truncated toward zero, as Field.parse does

    if DynaParser.rust_available():    # and the two backends must agree
        rust = DynaParser.read_string(text, backend="rust:strict")
        assert rust.filter("*ELEMENT_SHELL")[0].table.column("pid").tolist() == pid


def test_rust_request_degrades_or_loads() -> None:
    name, strict = _backend.resolve("rust")
    if DynaParser.rust_available():
        assert (name, strict) == ("rust", False)
        # the compiled module is real and runnable
        assert "dynaparser_rs" in _backend.rust_module().version()
    else:
        # no extension built -> graceful fallback to python
        assert (name, strict) == ("python", False)
        with pytest.raises(RuntimeError):
            _backend.resolve("rust:strict")
