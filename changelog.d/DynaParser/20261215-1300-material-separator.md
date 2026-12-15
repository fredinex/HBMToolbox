- **An empty comment line after each material.** The writer puts a `$` line
  after every material, behind the `*MAT_ADD_*` cards extending it, so the
  materials stand apart in a written file; never inside a `*HASH` or `*VENDOR`
  block. Rewriting a written file gives the same text (a verbatim block that
  already ends in a bare `$` gets none more). A verbatim block that followed a
  material now goes behind that material's extensions instead of between the
  material and them. Round-trip tests and the `mat.k` fixture expect the new
  lines; tested on both backends in `tests/test_after_end.py`, full suite green.
