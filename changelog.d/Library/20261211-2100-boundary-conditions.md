- **`Tools.boundary`: what the boundary and initial conditions of a deck act on,
  and along which global directions.** `conditions(deck)` covers
  `*BOUNDARY_SPC`, `*BOUNDARY_PRESCRIBED_MOTION` (DOF 1-11, `_RIGID`,
  `_RIGID_LOCAL`), `*BOUNDARY_PRESCRIBED_FINAL_GEOMETRY`, the
  `*INITIAL_VELOCITY` family (exempted nodes and `_GENERATION`'s spin included),
  foam reference geometry and the initial stresses and strains: sets expanded,
  local systems and `*DEFINE_VECTOR` applied, parameters resolved.
  `conditions_of(deck, keyword)` reads a card that is not in the deck, for an
  editor. What cannot be worked out is said in the condition's notes.
- **`GlView.symbols`: arrows, cones, turning arrows and rings as triangles**, at
  a place and along a direction each, with `spread` to thin out crowded places
  and `symbol_length` for a size that fits the mesh.
