- **`textindex.field_at`: the field at a line and column of a block.** For an
  editor's status bar and tooltips: name, columns, type, the manual's
  description and default, the kind of id the field names (`mid` a material,
  a set's member columns `id1`..`id8` the set's kind) and whether the block
  defines it. The block is parsed alone and written back under the new
  `core.card.trace_cards()`, which notes which card wrote each line
  (`Card.format`, `TableBody.write`, and via `note_lines` the set id lists,
  the `*CONSTRAINED_INTERPOLATION` node cards and a contact's `_ID` card);
  the block's lines are then paired with the written cards of the same values
  (a defaults-only card the writer adds, sorted set ids and table column
  groups written one after the other are all allowed for). Only the first
  lines of a mesh block are read, rows past them continue the pattern; on the
  full body model every data line of every block gets its fields, titles
  excepted, 20 ms for the slowest block (a 139 MB `*ELEMENT_SOLID`).
  `block_fields`, `header_line` (a `$#` comment naming a card's columns),
  `BlockLabel.kind`. The trace check costs `Card.format` under 1 %. Tests in
  `tests/test_textindex.py`; full suite green.
