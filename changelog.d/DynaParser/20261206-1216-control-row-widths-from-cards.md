- **A `*CONTROL_*` keyword built from ready `Cards` keeps its card widths.**
  `ROW_WIDTHS` was applied only when the cards were parsed from text, so a
  `ControlSolid` built with a `Cards` object wrote card 2 (PM1..PM10) 10 wide
  again. The keyword now always sets its widths on the cards. `Cards.write()`
  works out the column width once per row instead of once per field.
