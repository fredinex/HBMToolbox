- **A `*MAT_ADD_*` card is written right after its material.** It extends the
  material card, but the kinds the reader keeps verbatim
  (`*MAT_ADD_THERMAL_EXPANSION`, `*MAT_ADD_DAMAGE_DIEM`, `*MAT_ADD_FATIGUE`, ...)
  were written after whatever keyword they had followed in the file -- often
  another material's. The writer now reads their MID (fixed, LONG or free
  format, after a `_TITLE` line) and puts them behind that material and its
  known extensions (`*MAT_ADD_EROSION`, `*MAT_ADD_DAMAGE_GISSMO`, which were
  already sorted there), in flat, per-file and in-place export alike. A block
  whose material is not written alongside keeps the old placement. Tested in
  `tests/test_after_end.py` on both backends.
