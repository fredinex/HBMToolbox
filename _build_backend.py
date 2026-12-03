"""PEP 517 build backend: pin every version literal to the VERSION file, then
delegate to maturin.

VERSION is the single version of the whole library, but two build literals are
copies of it -- ``pyproject.toml`` ``[project].version`` (the wheel/package
version) and ``HBMToolbox/DynaParser/_rust/Cargo.toml`` ``[package].version``
(cargo's "Compiling dynaparser_rs vX" line). They drift when VERSION is bumped
without re-syncing. This shim re-writes both from VERSION at the start of every
build hook, so any build that goes through pip / ``python -m build`` (pip install,
pip install -e ., build) produces a wheel, a crate and a runtime version all
equal to VERSION. (``build.sh`` syncs Cargo.toml the same way for the direct
``cargo``/``maturin`` dev path; ``build.rs`` injects VERSION as the runtime value.)
"""

from __future__ import annotations

import re
from pathlib import Path

# maturin is the real backend (declared in [build-system].requires).
import maturin as _maturin

_ROOT = Path(__file__).resolve().parent
_VERSION_FILE = _ROOT / "VERSION"
_VERSIONED = (
    _ROOT / "pyproject.toml",
    _ROOT / "HBMToolbox" / "DynaParser" / "_rust" / "Cargo.toml",
)
# A top-level ``version = "..."`` line (the [project]/[package] version); the
# pyo3 dependency's inline ``version =`` is not at the start of a line, so it is
# left untouched.
_VERSION_LINE = re.compile(r'(?m)^(version = ")[^"]*(")')


def _sync_versions() -> None:
    if not _VERSION_FILE.is_file():
        return
    version = _VERSION_FILE.read_text().strip()
    for path in _VERSIONED:
        if not path.is_file():
            continue
        text = path.read_text()
        new = _VERSION_LINE.sub(rf"\g<1>{version}\g<2>", text, count=1)
        if new != text:
            path.write_text(new)


# --- PEP 517 / PEP 660 hooks: sync, then delegate to maturin -----------------
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _sync_versions()
    return _maturin.build_wheel(wheel_directory, config_settings, metadata_directory)


def build_sdist(sdist_directory, config_settings=None):
    _sync_versions()
    return _maturin.build_sdist(sdist_directory, config_settings)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    _sync_versions()
    return _maturin.build_editable(wheel_directory, config_settings, metadata_directory)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    _sync_versions()
    return _maturin.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    _sync_versions()
    return _maturin.prepare_metadata_for_build_editable(metadata_directory, config_settings)


def get_requires_for_build_wheel(config_settings=None):
    return _maturin.get_requires_for_build_wheel(config_settings)


def get_requires_for_build_sdist(config_settings=None):
    return _maturin.get_requires_for_build_sdist(config_settings)


def get_requires_for_build_editable(config_settings=None):
    return _maturin.get_requires_for_build_editable(config_settings)
