- **`textindex.align_card` and `textindex.find_references`.** `align_card`
  puts the values of a card line into their fields' columns (numbers right-,
  `&parameter` and text left-justified), reading them by columns or -- where a
  value was typed across a column boundary -- by blanks, and free format by
  commas; it reports values wider than their field and values past the last
  one. `find_references(data, index, kind, id)` lists the fields that name an
  id of a kind: every occurrence of the digits is checked against the field
  there (so packed 8-column ids are found too), 0.2-0.4 s on a 230 MB deck.
  `FieldInfo.ref_sign` says when a field names an id only by its sign (a
  material's curve as `-LCID`); such fields (`NumberRef`) now carry their
  `ref` -- before, `*MAT_MUSCLE`'s curve columns had none. Tests added.
