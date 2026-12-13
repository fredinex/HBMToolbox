- **The hex mesher meshes a body by regions.** `gridmesh.compute_body`, `compute_fill`
  and `repart.compute_remesh` take `cuts=[(point, normal), ...]`. The planes cut the hull
  into closed regions. A region between two cuts is swept, and a branched end gets the
  overlay grid. Both regions at a cut use the same nodes, so the result is one mesh
  without tied contacts. On the grid side, the core keeps to the cut's core for a few
  layers and then widens by a cell per layer. Several grid positions are tried at each
  cut. `cut_across` puts a cut across the body at a picked point, and `hull_surface`
  gives a shell hull's triangles. A femur from a body model at 3 mm, with the shaft swept
  and both ends on the grid, meshes in 17 s: 31 680 hexahedra, smallest scaled Jacobian
  0.46, 224 shared nodes. The overlay grid alone gives 23 479 hexahedra (smallest 0.60),
  with an irregular surface along the shaft.
