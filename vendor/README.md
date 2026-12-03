# vendor/

Scratch space for third-party sources kept **only on the development machine**.
Everything here except this README is gitignored (`vendor/*` with a
`!vendor/README.md` exception), so nothing in it is committed or distributed.

`vendor/` is also excluded from `ruff` (`extend-exclude` + `force-exclude` in
`pyproject.toml`) — vendored code is not ours to restyle, and linting it buried
our own findings. It was never in pytest's collection scope: `testpaths` limits
that to `tests/` and `HBMToolbox/`.

## d3plot-origin.py

lasso-python's d3plot / FEMZIP reader (BSD-3-Clause, Copyright 2022
lasso-open-source), flattened into one file — a concatenation of the lasso
modules `dyna/d3plot.py`, `dyna/d3plot_header.py`, `dyna/array_type.py`,
`dyna/femzip_mapper.py`, `femzip/femzip_api.py`, `femzip/fz_config.py`,
`io/binary_buffer.py`, `io/files.py` and `logging.py`, which it reproduces at
97–100% of each module's lines (checked against `lasso_python` 2.0.4).

Kept as a local reference while working on `HBMToolbox/Tools/d3plot.py`. If it
is missing, re-fetch it with `pip download lasso-python`.

`HBMToolbox/Tools/d3plot.py` is an independent reimplementation, not derived
from it: measured against upstream it shares 8 of its 534 substantive lines
(1.5%) — all one-line dataclass declarations of LS-DYNA header flags named after
the format manual — with no run of three consecutive lines in common. The two
differ in scale (957 vs 19318 lines) and approach: `numpy.frombuffer` over a
stitched buffer here, `struct`/`ctypes` plus a FEMZIP path upstream.

**Do not commit this file.** It was purged from the repository's history on
2026-08-13 (it had been present in 185 commits, at both `d3plot.py` and
`d3plot-origin.py`), which is what removed the BSD-3-Clause redistribution
obligation and cut the repo from 6.30 to 2.59 MiB. Committing it again would
reinstate both. The gitignore entry is the guard; keep it.
