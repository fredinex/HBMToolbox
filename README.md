# HBMToolbox

A Python library, with an optional Rust backend, to **read, edit, check and write
LS-DYNA keyword decks**, aimed at large human body models (HBM): millions of
nodes, dozens of include files, PRIMER trees. Around it are model tools
(positioning, morphing, unit conversion, mesh checks), injury criteria and
objective ratings from simulation results, and desktop applications to view,
edit and post-process models.

> **Use at your own risk.** This is a private, unvalidated project provided
> without any warranty or liability -- see the [Disclaimer](#disclaimer).

## Contents

- [What is in it](#what-is-in-it)
- [Install](#install)
- [Quick start](#quick-start)
- [Applications](#applications)
- [MCP server](#mcp-server)
- [Documentation](#documentation)
- [Parser backend](#parser-backend)
- [Development](#development)
- [Disclaimer](#disclaimer)
- [License](#license)

## What is in it

**The deck** (`HBMToolbox.DynaParser`)

- **One class per keyword**, on a shared field/card engine; field layouts follow
  the LS-DYNA R16 manual.
- **Round trip**: a deck is written back as it was read. Keywords the parser has
  no class for are kept verbatim and written back (a warning lists them; they
  are carried, not interpreted -- a transform or a renumbering does not reach
  into them).
- **Include-aware**: every keyword knows its file; write the deck back as its
  include tree or flat, move keywords between files, respect label ranges.
- **Parameters** (`*PARAMETER`, `*PARAMETER_EXPRESSION`) are resolved for lookups
  and kept in place on write.
- **Fast on large models**: `*NODE` and `*ELEMENT_*` are columnar numpy tables,
  and the optional Rust backend reads and writes them.
- **Editing**: add, remove and renumber items with every reference following,
  merge decks, extract parts into a model of their own, transform nodes
  (translate, rotate, scale, mirror), id indices and cross-references through
  `deck.graph`.

**Model tools** (`HBMToolbox.Tools`)

- **Checks**: element quality, initial penetrations, the deck's references and
  duplicate ids, label ranges; mass, centre of gravity and inertia.
- **Positioning**: re-pose a model by articulating the `*ASSEMBLY` bodies of its
  PRIMER tree towards target points, within the tree's stop angles; the mesh
  moves rigidly per assembly and is kriging-blended in between.
- **Morphing**: kriging fields to a target geometry, with a **clearance
  projection** that pushes a morphed region back out of named obstacle parts
  (a ligament routed through a bone, say) while it keeps its attachments.
- **Unit conversion**: a whole model between unit systems (`kg-mm-ms`,
  `t-mm-s`, ...), driven by a per-field dimension catalogue, load curves
  included.
- **Mesh utilities**: smoothing, projecting nodes onto shells, shell thickness,
  skin shells on solid faces, export to surface formats, USD and Blender.

**Results** (`HBMToolbox.InjuryExtractor`, `ObjectiveRatings`, `Tools.SolverHealth`)

- **Injury criteria** from LS-DYNA results: HIC, BrIC, DAMAGE, CSDM, MPS,
  PVP, rib fracture risk, section forces, Tibia Index.
- **Objective ratings**: ISO/TS 18571 (corridor, phase, magnitude and slope
  scores), checked against the 15 signal pairs of the standard's Annex A.
- **Solver health**: whether a finished run is worth reading -- energy balance,
  hourglass, contact energy, added mass, time step, erosion; a channel the deck
  did not request is reported as not looked at, never as passed.
- **Reports**: HTML, PowerPoint, CSV and Sphinx.

## Install

Python 3.11 or later; developed and tested on Linux.

```bash
git clone https://github.com/privDirkFressmann/HBMToolbox.git
cd HBMToolbox
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[tools,gl,dev,docs]"
```

The parser needs only numpy; everything else is an extra
(`requirements.txt` explains each one):

| Extra | For |
|---|---|
| `tools` | `Tools`, `InjuryExtractor` (pandas, h5py, scipy, matplotlib, usd-core) |
| `gl` | the OpenGL 3D views (PyOpenGL) |
| `validation` | the dynamic-time-warping score of the validation cases |
| `mcp` | the MCP server |
| `dev` / `docs` | tests, lint, the Sphinx build |

The install compiles the Rust backend with [maturin](https://www.maturin.rs/)
when a Rust toolchain (`rustc`, `cargo` from <https://rustup.rs>) is present;
without one it installs anyway and uses the pure-Python parser.

## Quick start

```python
import numpy as np
from HBMToolbox import DynaParser

deck = DynaParser.read("model.k")              # follows *INCLUDE
for part in deck.parts[:5]:
    print(part.pid, part.title, len(deck.get_part_elements(part.pid)))

deck.translate([10.0, 0.0, 0.0])               # every node, or node_ids=...
deck.rotate(angle=np.pi / 2, axis=[0, 0, 1])   # radians, about the origin
print(deck.validate().ok)

deck.write("model_out.k")                      # one file
deck.write_structured("out/")                  # the include tree
```

```python
from HBMToolbox.Tools.units import convert_deck

report = convert_deck(deck, "kg-mm-ms", "t-mm-s")
```

The scripts in [`scripts/`](scripts/) are runnable examples of the library, for
instance:

```bash
python scripts/readWriteDeck.py -m model.k -o model_out.k   # read, report, validate, write
python scripts/convertUnits.py --help
python scripts/positionModel.py --help
python scripts/interpolateByKriging.py --help
```

Small example models are in [`examples/`](examples/).

## MCP server

[`scripts-mcp/`](scripts-mcp/) holds a [Model Context Protocol](https://modelcontextprotocol.io)
server through which a language model inspects and edits a deck with this
library -- with reviewed, parameterised recipes for recurring tasks -- and can
drive a live 3D window, given a viewer that speaks `HBMToolbox.GlView.remote`
(none is part of the library). The deck stays on the local machine. See
[`scripts-mcp/README.md`](scripts-mcp/README.md).

## Documentation

```bash
./build.sh --doc         # user guide + API reference into docs/_build/html
./build.sh --doc-serve   # the same, served with live reload
```

The guide covers the deck, the tools, the checks, mass properties, solver
health, injury criteria, objective ratings, validation cases and the scripts.

## Parser backend

Two interchangeable backends give **identical** results: pure Python, and the
optional Rust extension (`HBMToolbox.DynaParser._dynaparser_rs`), which is the
default when it is built and speeds up splitting a file into keywords and the
bulk `*NODE` / `*ELEMENT_*` tables.

```python
from HBMToolbox import DynaParser

DynaParser.rust_available()                          # is the extension importable?
DynaParser.active_backend()                          # "rust" or "python"
deck = DynaParser.read("model.k", backend="python")  # per call
DynaParser.set_backend("python")                     # process-wide (None = default)
```

Precedence: the `backend=` argument, `set_backend`, the `HBMTOOLBOX_BACKEND`
environment variable, the default. `"rust"` falls back to Python when the
extension is missing or a parse fails; `"rust:strict"` raises instead.

If the backend shows as `python` although Rust is installed, the source tree is
probably imported without the in-tree extension: run `./build.sh --release`, or
install the wheel and run from elsewhere.

## Development

```bash
./build.sh --release    # compile the Rust extension into the source tree
./build.sh --wheel      # a wheel bundling it (into dist/)
./build.sh --install    # build that wheel and pip-install it
./build.sh --test       # the test suite
./build.sh --clear      # remove build output
```

Enable the repository's git hooks once per clone:

```bash
git config core.hooksPath .githooks
```

They lint the staged Python files with ruff, check every commit for names that
must not enter the repository, and bump `VERSION`. That file is the single
version of the whole library: every module reads it at runtime, and the Rust
crate and the wheel are pinned to it at build time. Each commit adds a
changelog fragment under `changelog.d/` (see its README); `./build.sh
--changelog` folds them into `CHANGELOG.md`.

**A checkout shared by several users** through `PYTHONPATH`: build it with
`./build.sh --release --readonly`, which byte-compiles the tree and removes
write permission, so no user's import writes a `__pycache__` the others cannot
use. Re-run it after every update (the frozen bytecode is not checked against
the sources), and `./build.sh --clear` gives the permission back. Simpler where
possible: give each user the wheel in their own virtual environment.

## Disclaimer

This software is a private project, provided **"as is", without warranty of any
kind**, express or implied -- including, but not limited to, correctness,
completeness, fitness for a particular purpose and non-infringement.

- **No liability.** To the fullest extent permitted by applicable law, the
  author accepts no responsibility or liability for any damage, loss or claim
  -- direct, indirect, incidental or consequential -- arising from the use of,
  or the inability to use, this software, its documentation or its results.
- **Not validated.** Nothing here is certified, verified or validated for any
  engineering, safety, medical, regulatory, legal or consumer-protection
  purpose. Results -- modified or written keyword decks, injury criteria and
  assessments, positioned, morphed or meshed models, converted units, plots and
  reports -- may be wrong and must be checked independently by the user before
  they are relied on. The user alone is responsible for every decision made
  with them.
- **No support.** There is no obligation to provide support, maintenance,
  updates or fixes.
- **No affiliation.** This project is not affiliated with, endorsed by or
  supported by any software vendor or developer of a human body model. Product
  and model names (LS-DYNA, LS-PrePost, PRIMER, THUMS, GHBMC, ...) are
  trademarks of their respective owners and are used only to name the formats
  and models the software works with. Using a model with this software is
  subject to that model's own licence.

The [MIT License](LICENSE) applies in full; this section restates and does not
narrow its disclaimer of warranty and liability.

## License

[MIT](LICENSE)
