# HBMToolbox

Python library (plus a Rust parser backend) for LS-DYNA keyword decks of human
body models: read / edit / write decks, checks, morphing, positioning, injury
criteria, an OpenGL viewer, an MCP server.

## Where things are

- `HBMToolbox/DynaParser/` -- the deck itself
  - `core/` fields, cards, keyword base, registry, columnar tables
  - `keywords/` one module per keyword family (`*SET_` -> `set.py`, `*MAT_` -> `mat.py`, ...)
  - `io/` reader, writer, fixed-width formats
  - `model/deck/` the `Deck` class, one mixin per topic (see its `__init__` docstring):
    `_control` title/`*CONTROL_`/`*PARAMETER`, `_lookup` parts/sections/materials/elements,
    `_sets`, `_build` add items/remove parts/PRIMER, `_mesh` nodes+elements+transforms,
    `_ids` new ids/label ranges, `_files` includes/write/merge/compare
  - `model/` also: `graph.py` id indices + cross-refs, `ids.py` where ids live + renumbering,
    `labels.py` label ranges, `reduce.py`, `merge.py`, `geometry.py`, `primer.py`
- `HBMToolbox/Tools/` model and result utilities (checks, mass, kriging/morph, units,
  binout/d3plot, positioning/, runner + memory_workspace for the MCP server).
  `reference.py` is the API reference the MCP server hands to models.
- `HBMToolbox/GlView/` toolkit-free OpenGL rendering (no wx); `InjuryExtractor/` (criteria,
  occupants, rib IRF, cross sections; names loaded lazily); `Curves/` (binout/CSV/deck
  curve sources and operations); `Results/` (a run's files, d3plot on a mesh, fringe);
  `ObjectiveRatings/`; `Validation/` (catalogue load cases: general code, one TOML per
  case in `cases/`; the cases themselves live outside the repo, e.g. untracked `Loadcases/`)
- The library is general and public; what an application shows and decides is not in it
  (the windowed applications are a separate, private repository, usually the sibling
  checkout `../HBMApps`; nothing of theirs -- names, paths, internals -- goes in here)
- `scripts/` demos of library use (logic belongs in the library)
- `scripts-mcp/` MCP server (`server.py`) and its reviewed `recipes/`
- `docs/guide/*.rst` user guide, `docs/api/` autodoc; `tests/`

## A library change usually touches

1. the code (for `Deck`: the mixin of its topic)
2. `tests/`
3. `HBMToolbox/Tools/reference.py` if models should know the name
4. `docs/guide/<topic>.rst`
5. a recipe in `scripts-mcp/recipes/` if it is a recurring MCP task
6. a changelog fragment in `changelog.d/<Section>/` (see `changelog.d/README.md`)

## Commands

`$VENV` is the virtual environment: `../.venv` in the working folder that holds
this checkout and the applications' (`./.venv` works too; `build.sh` tries both).


- tests: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 -- $VENV/bin/python -m pytest -q -n 4`
  (pytest-xdist, the dev extra: ~70 s; while developing run only the touched areas' files)
  The GL tests draw offscreen (EGL) in that run; there are no window tests here.
- lint: `ruff check <files>` (the pre-commit hook runs it on staged files)
- docs: `$VENV/bin/python -m sphinx -b html -W --keep-going -q docs docs/_build/html`

## Conventions

- Commit straight to `main`. Never edit `VERSION`: the pre-commit hook bumps it.
- The repo is meant to go public: certain company and model names (the list is
  `.githooks/names.sh`, kept encoded) never enter it -- not in code, comments,
  docs, changelog, file names or commit messages, even when a prompt or a pasted
  text uses them. Write neutrally ("the reference model", "a body model");
  LS-DYNA, LS-PrePost, THUMS and GHBMC are fine. The pre-commit and commit-msg
  hooks refuse a commit that has one.
- Every commit adds a changelog fragment. Do not read or edit `CHANGELOG.md` (800 KB);
  `./build.sh --changelog` folds the fragments in.
- Big modules (`ids.py`, `graph.py`, `kriging.py`, `criteria.py`, `units/catalog.py`):
  grep for the name, then read only that range.
