- **A `*MAT_ADD_*` card with a `&parameter` MID follows its material.** The
  writer sorts materials by id with their extensions right after them, but an
  id written as a `&parameter` counted as no id: such a material and its
  `*MAT_ADD_EROSION` / `*MAT_ADD_DAMAGE_GISSMO` cards were written apart, at
  the end of the block in the order read. Now a parametrized MID sorts by its
  value where the deck defines the parameter (so `&HM000100` = 100 sits among
  the numbered materials, and a numbered material takes a parametrized
  extension of the same value), else by the parameter's name; verbatim
  `*MAT_ADD_*` blocks and the `$` line after each material go by the same key.
  Tested on both backends in `tests/test_after_end.py`.
