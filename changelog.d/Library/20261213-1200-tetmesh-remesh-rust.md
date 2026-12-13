- **The tet mesher's surface remeshing is compiled.** `tetmesh.remesh_surface` (split, collapse,
  flip and smooth with kept features) runs in the Rust extension when it is built, with the same
  acceptance rules as the Python reference: a 2926-triangle organ surface meshed to size 3
  (9762 triangles) takes 0.3 s instead of 3.8 s. It still honours `max_seconds` and reports to
  `progress`. New `backend=` argument as for `refine`: `None` (compiled when available),
  `"python"`, `"rust"`, `"rust:strict"`. The meshes are alike but not identical (the random
  shake of the nodes uses another generator).
