- **Deck comparison: defaults by field name, blocks read together, defaults
  from other keywords.** A review of `compare` with small decks found blanks
  that were reported as changes and blocks that LS-DYNA reads as one.
  - `*CONTROL_*` keywords are compared by field name (`cards.endmas`), not by
    card position: their documented defaults now apply (a blank ENDMAS against
    `1.0E+08` was a change).
  - A keyword defined once per model (`compare_singleton`, all `*CONTROL_*`) is
    its last block; the blocks of a `*DATABASE_HISTORY_*` with the same name and
    header are one list, the `_COLLECT` blocks of one set id one set
    (`compare_pool`).
  - The column-wise path (elements, keyed rows with unique keys) uses the
    defaults as the row-by-row path did; `*ELEMENT_SHELL` BETA/MCID/OFFSET have
    their manual defaults.
  - Defaults another keyword decides: `*SECTION_SHELL` ELFORM blank/0 is THEORY
    of `*CONTROL_SHELL`, `*HOURGLASS` IHQ that of `*CONTROL_HOURGLASS`, a shell's
    THIC blank/0 its section's thickness; `_THICKNESS`/`_OFFSET` alone is a
    formal keyword difference.
  - `*PARAMETER` names are case insensitive; a repeated one is its first
    definition (or the last under `*PARAMETER_DUPLICATION` 2/4). Repeated node and
    element ids are named in the diagnostics.
  - A listed and a generated set compare by their members, reported as ranges;
    keyed-row headers are the same when their values are; a collection one side
    lacks is empty.
  - Tests in `tests/test_compare.py`; the full suite passes but for the Rust
    version check (the built extension is older than `VERSION`).
