- **`textcheck`: long lists of several cards per record, no log noise from a
  block read alone.** The column screen of `block_problems` now handles lists
  whose records repeat several cards (`*ELEMENT_SHELL_THICKNESS`: connectivity
  and thickness) over the whole block, and reports a last record short of its
  cards; before, such a block was read only for its first 100 KB, cut in the
  middle of a record, which gave a false "missing its thickness card" error.
  Parsing a block alone (labels, fields, the check) no longer logs the
  reader's notes about it -- an `*INCLUDE` not followed, a parser fallback.
