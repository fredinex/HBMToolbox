- **The hex mesher's smoothing is compiled.** The sweeps of `gridmesh` (the cells' scaled
  Jacobians, the closest points on the surface, the shaping of the outer quads) run in the Rust
  extension when it is built. The closest-point structure over the surface triangles is the
  extension's own. Same algorithm and acceptance rules as the Python reference; the nodes of a
  colour group are worked on in parallel and written back in order, so the result does not
  depend on the thread count. An organ surface of 2926 triangles meshed at size 3 (20271
  hexahedra) takes 4.7 s instead of 34.8 s, with the same smallest and median scaled Jacobian
  (0.59 / 0.99) and a volume within 0.001 %. Cancel and `max_seconds` act as before (the
  extension asks about every 0.1 s). New `backend=` argument of `compute_body` / `compute_fill`
  / `fill_hull` as for the tet refinement: `None` (compiled when available), `"python"`,
  `"rust"`, `"rust:strict"`; a fault of the compiled code is logged and the step is done again
  in Python. The meshes are alike, not bit-identical.
