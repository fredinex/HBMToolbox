- **A keyword that was only added counts as a change (`changed_files`).** One added with
  `Deck.add` is in no include file yet and was not looked at, so a recipe that only added a
  card (a material, a curve) to a `MemoryWorkspace` reported "deck unchanged" and its result
  was lost. It now counts as the master's, where the writer puts it.
- **A solid given by six nodes is written as a pentahedron**, `N1 N2 N3 N4 N5 N5 N6 N6`. The
  last node was repeated three times instead, which is no pentahedron.
- **Solids can be added to a block of ten-node tetrahedra** (it raised `KeyError: 'n9'`).
- `Deck.add_nodes`, `add_element_solids` and `add_element_arrays` take `include=`, as
  `add_element_shells` does.
