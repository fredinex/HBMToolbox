# Changelog fragments

Every commit adds its changelog entry here as a small file of its own, instead
of editing [`CHANGELOG.md`](../CHANGELOG.md): that file is large, and a new
entry then needs none of it read.

    changelog.d/<Section>/<YYYYMMDD-HHMM>-<slug>.md

- `<Section>` is the `### ` heading under `## [Unreleased]` the entry belongs
  to: `Library`, `DynaParser`, `Viewer`, `Scripts`, `Docs`, `Packaging`,
  `Repo-wide`, ... A new name makes a new heading.
- The file holds the entry as it will appear: a `- **Bold lead sentence.**`
  bullet, then the why and what was verified. Several bullets are fine.
- The timestamp prefix orders the entries: newest first, as in the changelog.

`./build.sh --changelog` moves the fragments into `CHANGELOG.md` (each at the
top of its section under `## [Unreleased]`) and deletes them.
