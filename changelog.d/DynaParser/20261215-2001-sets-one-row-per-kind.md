- **The keyword catalogue lists sets by kind of member.** `*SET_NODE_LIST`, `_LIST_GENERATE`,
  `_ADD` and `_GENERAL` are all in the row `*SET_NODE`, and likewise for `*SET_PART`,
  `*SET_SHELL`, `*SET_SOLID`, `*SET_BEAM` and `*SET_SEGMENT`. Each entry's form is its type,
  for example `_LIST_GENERATE`.
- **Section option cards are a `{suffix: [cards]}` dict, as on the other keywords.** The
  R16 check had made them pairs. `*SECTION_SOLID` declares its `_MISC` card the same way.
