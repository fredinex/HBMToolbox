"""Single source of the library version.

The whole library shares ONE version -- the repo-root ``VERSION`` file -- and
every module (DynaParser, InjuryExtractor, Tools, ...) exposes it as
``__version__`` by reading it here, so the number is never duplicated or out of
sync. The Rust backend embeds the same number at build time (see
``HBMToolbox/DynaParser/_rust/build.rs``); ``build.sh`` refreshes it there.
"""

from __future__ import annotations

from pathlib import Path


def _read_version() -> str:
    # dev / editable install: the VERSION file at the repo root (this package
    # sits one level below it).
    version_file = Path(__file__).resolve().parent.parent / "VERSION"
    if version_file.is_file():
        return version_file.read_text().strip()
    # installed wheel: VERSION is not shipped next to the package, so fall back to
    # the installed package metadata, which maturin sets from pyproject
    # [project].version (kept equal to VERSION).
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("HBMToolbox")
        except PackageNotFoundError:
            return "0+unknown"
    except Exception:  # pragma: no cover - importlib.metadata always present on 3.10+
        return "0+unknown"


#: The library version (e.g. ``"0.3.94"``), read from the VERSION file.
__version__ = _read_version()
