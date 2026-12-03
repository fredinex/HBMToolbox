#!/usr/bin/env bash
#
# build.sh — project tasks for HBMToolbox
#
# Two build pipelines for the Rust parser backend:
#
#   ./build.sh --release      Compile the Rust backend, dropping the .so into the
#                             source tree, so the library runs straight from the
#                             checkout (set PYTHONPATH=<repo> to use it). No install.
#                             Also byte-compiles the tree so users importing it
#                             don't leave their own __pycache__ dirs behind.
#   ./build.sh --wheel        Build a wheel that bundles the compiled Rust .so
#                             (maturin), into dist/. Nothing is installed.
#   ./build.sh --install      Build that wheel and pip-install it (force-reinstall).
#
# Other tasks:
#   ./build.sh --readonly     Freeze a deployed checkout: byte-compile it and drop
#                             write permission (use with --release when deploying a
#                             shared checkout; NOT for a development checkout)
#   ./build.sh --test         Run the test suite (pytest)
#   ./build.sh --doc          Build the API documentation (sphinx-build)
#   ./build.sh --doc-serve    Serve the docs locally with live reload
#   ./build.sh --clear        Remove build-generated files (dist, docs, caches)
#   ./build.sh --changelog    Move the changelog.d/ fragments into CHANGELOG.md
#   ./build.sh --test --doc   Run several tasks in one invocation
#   ./build.sh --help         Show this help
#
# Honors an active virtualenv; otherwise uses ./.venv, then ../.venv, else python3.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The trees other users import from a shared checkout: precompiled by --release,
# frozen by --readonly, given back by --clear. scripts-mcp/ is the MCP server,
# which puts its own directory on sys.path, so its modules are imported in place.
SHARED_DIRS=("$ROOT/HBMToolbox" "$ROOT/scripts" "$ROOT/scripts-mcp")
cd "$ROOT"

# Prefer an explicitly activated venv, then a local .venv, else system python.
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    # ./.venv, else ../.venv: one environment shared with other checkouts
    # in the same working folder.
    for venv in "$ROOT/.venv" "$ROOT/../.venv"; do
        if [[ -d "$venv" ]]; then
            venv="$(cd "$venv" && pwd)"   # no "..": Python warns at a prefix with one
            # shellcheck disable=SC1091
            source "$venv/bin/activate"
            break
        fi
    done
fi
PY="${PYTHON:-python3}"

usage() {
    cat <<'EOF'
build.sh — project tasks for pyHBMToolbox

Rust-backend build pipelines:
  --release      Compile the Rust backend into the source tree
                 (PYTHONPATH workflow); no install.
  --wheel        Build a wheel bundling the compiled Rust .so into dist/; no install.
  --install      Build that wheel and pip-install it (force-reinstall).

Other tasks:
  --readonly     Freeze a deployed checkout: byte-compile + drop write permission
  --test         Run the test suite (pytest)
  --doc          Build the API documentation (sphinx-build)
  --doc-serve    Serve the docs locally with live reload
  --clear        Remove build-generated files (dist, docs, caches)
  --changelog    Move the changelog.d/ fragments into CHANGELOG.md
  --help         Show this help

Tasks can be combined, e.g. ./build.sh --test --doc
Honors an active virtualenv; otherwise uses ./.venv, then ../.venv, else python3.
EOF
}

sync_version() {
    # Propagate the VERSION file into the source files that carry the number.
    local version
    version="$(tr -d '[:space:]' < "$ROOT/VERSION")"
    if [[ -z "$version" ]]; then
        echo "error: VERSION file is empty" >&2
        exit 1
    fi
    # pyproject.toml is the only literal copy this script owns. The python
    # packages do NOT carry one: every __init__ does `from .._version import
    # __version__`, and HBMToolbox/_version.py reads this VERSION file at import
    # time, so there is nothing to patch there. (This used to sed a
    # `__version__ = "..."` line in DynaParser/__init__.py; that literal is long
    # gone, so the sed silently did nothing.) The crate's Cargo.toml is synced by
    # HBMToolbox/DynaParser/_rust/build.sh, which run_release calls next, and by
    # _build_backend.py on the pip/`python -m build` path.
    echo ">> Setting version to $version (pyproject.toml)"
    sed -i -E "s/^version = \".*\"/version = \"$version\"/" "$ROOT/pyproject.toml"
}

precompile() {
    # Byte-compile the importable trees so END USERS never write __pycache__ into a
    # shared checkout: an import that finds an up-to-date .pyc writes nothing. Without
    # this, whoever imports a module first leaves cache dirs owned by their account,
    # and every user after them hits the permission mess.
    #
    # The invalidation mode is the load-bearing part. The default (timestamp) records
    # the source mtime, which rsync/tar/git-clone deploys routinely change -- every
    # .pyc then looks stale and users recompile (and rewrite) anyway. checked-hash
    # keys on a hash of the source instead, so the cache survives a deploy and STILL
    # picks up genuine edits: safe to leave in a working checkout.
    local mode="${1:-checked-hash}"
    echo ">> Byte-compiling HBMToolbox/, scripts/, scripts-mcp/ (invalidation: $mode)"
    # -f is required, not an optimisation: without it compileall leaves any .pyc it
    # considers up to date alone, including the timestamp-mode ones the Rust build's
    # own smoke-test import just wrote. Those would survive the deploy in the wrong
    # mode -- and timestamp mode is exactly what a deploy invalidates.
    # -x skips the Rust crate dir; a compile error here fails the build, which is
    # what we want -- it means a source file is broken for this interpreter.
    "$PY" -m compileall -q -f -j 0 --invalidation-mode "$mode" \
        -x '/_rust/' "${SHARED_DIRS[@]}"
}

run_readonly() {
    # DEPLOY step for a shared checkout that many users import over PYTHONPATH.
    # Precompiles with unchecked-hash (Python trusts the .pyc without even reading the
    # source -- fastest, and correct for a tree that is about to be frozen), then drops
    # write permission so a stray import can never create a cache dir. CPython silently
    # ignores a .pyc it cannot write, so users see no error, just the cached bytecode.
    #
    # This makes the checkout unusable for development: edits, git pull/checkout and
    # further builds all need write access back -- either the undo line printed below,
    # or --clear, which restores it before cleaning (it has to). And
    # because unchecked-hash means Python will NOT notice changed sources, re-run
    # ./build.sh --release --readonly after every update of a deployed checkout.
    precompile unchecked-hash
    echo ">> Making HBMToolbox/, scripts/, scripts-mcp/ read-only"
    chmod -R a-w "${SHARED_DIRS[@]}"
    echo ">> Frozen. To make the checkout writable again:"
    echo "     chmod -R u+w$(printf ' "%s"' "${SHARED_DIRS[@]}")"
}

run_release() {
    # DEV pipeline: build the Rust .so in place so `PYTHONPATH=$ROOT python ...`
    # (running straight from the checkout) uses the Rust backend. Delegates to the
    # crate's in-tree build helper, which compiles + copies the .so + smoke-tests it.
    echo ">> Building the Rust backend into the source tree (PYTHONPATH workflow)"
    sync_version
    PYO3_PYTHON="$(command -v "$PY")" bash "$ROOT/HBMToolbox/DynaParser/_rust/build.sh"
    # --readonly recompiles the whole tree in a stricter invalidation mode straight
    # after this, so don't do the work twice when the two are combined.
    if [[ $READONLY -eq 0 ]]; then
        precompile checked-hash
    fi
    echo ">> Done. Run from the checkout with the Rust backend, e.g.:"
    echo "     PYTHONPATH=\"$ROOT\" $PY -c 'from HBMToolbox.DynaParser import _backend; print(_backend.active())'"
    if [[ $READONLY -eq 0 ]]; then
        echo ">> Deploying this checkout for other users? Add --readonly to freeze it."
    fi
}

run_wheel() {
    # DISTRIBUTION pipeline: maturin (via the pyproject build backend) compiles the
    # crate and bundles the .so into an abi3 wheel, so the installed package carries
    # the Rust backend with no source tree needed.
    sync_version
    echo ">> Building a wheel (with the compiled Rust .so) into dist/"
    rm -rf "$ROOT/dist"
    "$PY" -m build --wheel
    echo ">> Built:"
    ls -1 "$ROOT"/dist/*.whl
}

run_install() {
    # Build the wheel, then install it (so pip uses the bundled .so rather than the
    # source tree). --force-reinstall replaces any previous install of this version.
    run_wheel
    local wheel
    wheel="$(ls -t "$ROOT"/dist/*.whl 2>/dev/null | head -1)"
    if [[ -z "$wheel" ]]; then
        echo "error: no wheel was produced in dist/" >&2
        exit 1
    fi
    echo ">> Installing $wheel"
    "$PY" -m pip install --force-reinstall "$wheel"
    echo ">> Installed. Verify the Rust backend from OUTSIDE the repo dir:"
    echo "     (cd /tmp && $PY -c 'from HBMToolbox.DynaParser import _backend; print(_backend.active())')"
}

run_test() {
    # Four workers when pytest-xdist is there (the dev extra): 200 s -> 70 s.
    local workers=()
    if "$PY" -c "import xdist" 2>/dev/null; then
        workers=(-n 4)
    fi
    echo ">> Running tests (pytest ${workers[*]})"
    "$PY" -m pytest "${workers[@]}" "$@"
}

run_doc() {
    echo ">> Building API documentation (sphinx-build)"
    "$PY" -m sphinx -b html -W --keep-going "$ROOT/docs" "$ROOT/docs/_build/html"
}

run_doc_serve() {
    echo ">> Serving documentation (sphinx-autobuild) on http://127.0.0.1:8000"
    "$PY" -m sphinx_autobuild "$ROOT/docs" "$ROOT/docs/_build/html"
}

run_changelog() {
    echo ">> Moving the changelog.d/ fragments into CHANGELOG.md"
    "$PY" "$ROOT/changelog.d/collect.py"
}

run_clear() {
    # A checkout frozen by --readonly cannot be cleaned as-is: unlinking a file needs
    # write permission on its PARENT directory, so every rm below would fail. Hand the
    # permission back first -- but only when the tree really is frozen, so a normal
    # checkout keeps whatever permissions it has.
    local frozen=0 dir
    for dir in "${SHARED_DIRS[@]}"; do
        [[ -d "$dir" && ! -w "$dir" ]] && frozen=1
    done
    if [[ $frozen -eq 1 ]]; then
        echo ">> Restoring write permission (checkout was frozen by --readonly)"
        if ! chmod -R u+w "${SHARED_DIRS[@]}"; then
            echo "error: cannot restore write permission on $ROOT" >&2
            echo "       (deployed checkout owned by another user? re-run as that user)" >&2
            exit 1
        fi
    fi
    echo ">> Removing build-generated files"
    rm -rf "$ROOT/dist" "$ROOT/build" "$ROOT/docs/_build" \
           "$ROOT/.pytest_cache" "$ROOT/.ruff_cache" "$ROOT/.mypy_cache" \
           "$ROOT/.coverage" "$ROOT/htmlcov"
    find "${SHARED_DIRS[@]}" "$ROOT/tests" \
         -name "__pycache__" -type d -prune -exec rm -rf {} +
    find "$ROOT" -path "$ROOT/.venv" -prune -o -name "*.egg-info" -type d -exec rm -rf {} +
}

if [[ $# -eq 0 ]]; then
    usage
    exit 1
fi

# Collect tasks first so flag order doesn't matter and unknown flags fail early.
# --readonly is kept out of the task list: freezing the tree has to happen after
# every task that writes to it, whatever order the flags were given in.
declare -a TASKS=()
READONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --release)   TASKS+=("release") ;;
        --wheel)     TASKS+=("wheel") ;;
        --build)     TASKS+=("wheel") ;;   # back-compat alias for --wheel
        --install)   TASKS+=("install") ;;
        --test)      TASKS+=("test") ;;
        --doc)       TASKS+=("doc") ;;
        --doc-serve) TASKS+=("doc-serve") ;;
        --clear)     TASKS+=("clear") ;;
        --changelog) TASKS+=("changelog") ;;
        --readonly)  READONLY=1 ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "error: unknown option '$1'" >&2; usage; exit 2 ;;
    esac
    shift
done

if [[ ${#TASKS[@]} -gt 0 ]]; then
    for task in "${TASKS[@]}"; do
        case "$task" in
            release)   run_release ;;
            wheel)     run_wheel ;;
            install)   run_install ;;
            test)      run_test ;;
            doc)       run_doc ;;
            doc-serve) run_doc_serve ;;
            clear)     run_clear ;;
            changelog) run_changelog ;;
        esac
    done
fi

# Always last: everything above needs the tree writable.
if [[ $READONLY -eq 1 ]]; then
    run_readonly
fi
