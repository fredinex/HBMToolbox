- **A region on the overlay grid may have several cuts.** When a body is meshed by
  regions, a region whose cuts meet at an angle, such as a branch or a bend, is now meshed
  on one warped grid. The warp makes every cut a plane of that grid, and the nodes on
  each cut are shared with the neighbouring region as before. A region between two cuts
  that cannot be swept falls back to the overlay grid, unless `methods` asked for a
  sweep. `cut_across` now finds the narrowest section round the middle of the body at the
  picked point in any direction, so it cuts across a femoral neck as well as across the
  shaft. A femur from a body model cut at the neck, below the trochanters and above the
  condyles meshes at 3 mm in 26 s: 29 282 hexahedra, smallest scaled Jacobian 0.39.
  Corners where a cut passes exactly through nodes no longer produce flat triangles.
