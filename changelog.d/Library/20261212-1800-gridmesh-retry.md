- **Hex mesher: a second grid where elements fold.** `gridmesh.compute_body` meshes the body
  again on the grid shifted by half a cell when elements stay poor (scaled Jacobian below 0.2),
  along x, then y, then z, and keeps the best mesh (`retry=True`, the default; not with
  `origin` given). Where pillow elements fold at a sharp border or a notch depends on where the
  grid's nodes fall, not on the element size: an organ surface that folded seven elements at
  4 mm is meshed in hexahedra alone on the first shifted grid.
