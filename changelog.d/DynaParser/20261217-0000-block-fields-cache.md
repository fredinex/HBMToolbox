- **`textindex`: field layouts kept, a syntax check a third faster.** `block_fields`
  keeps the last 512 layouts it worked out, by keyword line and the lines read (a check
  asks twice per block -- `block_problems` and `id_problems` -- and the blocks of a list
  look alike); the caller gets its own copy of the dict. The blank width of a field is
  looked up once per format instead of formatted for every line, the rows past the ones
  read are made without `dataclasses.replace`, and the keyword line of a big block is
  found without copying the block. A whole-file check of a 230 MB body model: 11.9 s ->
  8.5 s, the same results.
