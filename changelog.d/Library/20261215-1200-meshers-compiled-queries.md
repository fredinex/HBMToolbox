- **The meshers' closest-point and seed queries run compiled.** `SurfaceLocator.nearest` asks the
  bounding-volume hierarchy of the hexahedral smoother when the extension is built (same
  point-triangle test and lowest-index tie rule; `backend="python"` keeps the NumPy search),
  and the tet mesher's seed lattice decides inside/outside (ray parity) and skin distance in
  Rust too (`backend=` of `mesh_hull`, `seed_points`, `offset_seeds`), with the cheap filters
  first. A femur at 4 mm: tets 5.7 s to 3.3 s, hexes 4.3 s to 2.3 s (profiled). Tests compare
  both backends on random, tied and degenerate input.
