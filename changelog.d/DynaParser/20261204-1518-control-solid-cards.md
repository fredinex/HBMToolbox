- **`*CONTROL_SOLID` keeps card 2 in place and in its 8-wide columns.** A
  blank line inside a `*CONTROL_*` keyword is a card of defaults to LS-DYNA,
  but the reader dropped it, so a blank card 2 vanished and card 3 (TET13V,
  RINRT, COHEQC) was written as card 2 -- seen after a unit conversion. Blank
  lines are now kept as cards (trailing ones are none). Card 2 (PM1..PM10) is
  ten 8-wide fields per the manual; it was split at 10 columns, running values
  together and writing them back 10-wide. `Cards` takes a width per row for
  this (`_ControlKeyword.ROW_WIDTHS`); LONG and I10 widen it as usual.
