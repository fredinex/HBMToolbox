- **`&parameter` references are written left-justified.** Every reference in a
  card column (`&name`, also signed `-&name`) is now written at the left of its
  column instead of the right, in fixed-format cards, tables and the ids of
  `*DATABASE_HISTORY_*`; numbers stay right-justified. LS-DYNA reads the column
  either way. A reference read right-justified comes back left-justified, so the
  `mat.k` fixture and three tests were updated; full suite green.
