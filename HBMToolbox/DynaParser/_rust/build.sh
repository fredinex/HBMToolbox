#!/usr/bin/env bash
# DEV helper: build the Rust DynaParser backend and drop the .so into the source
# tree so the pythonpath="." workflow (pytest, repo scripts) can import it. The
# in-tree .so is a gitignored build artifact; the Python package works without it
# -- it then degrades to the pure-Python parser (with the .so, "rust" is the
# default backend and the reader/writer fall back to Python on any failure).
#
# NOTE on installs: maturin is the build-backend, so the PROPER dev install is
#   pip install -e .            (maturin compiles + exposes the extension)
# and the distribution build is
#   maturin build --release     (ONE abi3 wheel per platform, CPython >=3.11).
# This script is just a fast in-tree rebuild for the pythonpath="." workflow.
# WATCH OUT: a *plain* (pre-maturin) editable install only puts the repo root on
# sys.path and does NOT build the extension -- then the package imports from the
# source tree and rust is available ONLY if this script has dropped the .so here.
# A non-editable `pip install .` is also shadowed by such a leftover editable
# .pth. If rust shows as unavailable: re-run `pip install -e .`, or run this.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"       # HBMToolbox/DynaParser/_rust
root="$(cd "$here/../../.." && pwd)"          # repo root
# the virtual environment: ./.venv, or ../.venv in a working folder that holds this checkout
venv="$root/.venv"; [ -x "$venv/bin/python" ] || venv="$root/../.venv"
py="${PYO3_PYTHON:-$venv/bin/python}"
pkg="$here/.."                                # HBMToolbox/DynaParser
dest="$pkg/_dynaparser_rs.abi3.so"

# The whole library shares one version (the repo-root VERSION file). Sync the
# crate's Cargo.toml version to it so cargo's "Compiling dynaparser_rs vX" line
# matches the library version. (build.rs separately injects VERSION as the
# module's runtime version; the python modules read VERSION via HBMToolbox._version.)
version="$(tr -d ' \n' < "$root/VERSION")"
sed -i -E "s/^version = \".*\"/version = \"$version\"/" "$here/Cargo.toml"

# abi3 (stable ABI, py3.11+) with forward-compat so one .so works on Python 3.14.
PYO3_PYTHON="$py" PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 \
    cargo build --release --manifest-path "$here/Cargo.toml"

# Copy beside it, then rename over it: a new inode, so a process that has the
# old library mapped keeps reading the old one (cp would write into the mapped
# file and crash it at its next call into the extension).
tmp="$dest.tmp.$$"
cp "$here/target/release/lib_dynaparser_rs.so" "$tmp"
mv -f "$tmp" "$dest"
echo "installed $(basename "$dest") into HBMToolbox/DynaParser/"

# Smoke test: import the freshly built module and check it exposes the backend
# entry points (the reader scan/parse, the writer, the tet refinement). Catches an ABI/build
# mismatch here rather than at first use.
PYTHONPATH="$root" "$py" - <<'PY'
from HBMToolbox.DynaParser import _dynaparser_rs as m

required = ("version", "scan_blocks", "parse_block", "format_table_rows", "refine_tets",
            "remesh_surface", "recover_tets", "GridSmoother", "GridSurface")
missing = [name for name in required if not hasattr(m, name)]
if missing:
    raise SystemExit(f"build is missing entry points: {missing}")
print(f"smoke test OK: {m.version()} [{', '.join(required)}]")
PY
