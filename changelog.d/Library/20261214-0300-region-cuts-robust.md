- **Meshing by regions copes better with real bones.**
  - `gridmesh.cut_regions` lists the regions that a set of cuts leaves, before any
    meshing: the cuts each region touches, its closed hull and its default method. Use it
    to show the regions or to choose `methods` for them.
  - An end region whose cut section is triangular or flat now also tries the grid on the
    region stretched so that the cut's core cells are square, then maps it back and
    smooths again. Before, cuts on the humerus, radius and fibula of a body model failed
    as "too thin", and the tibia got folded elements at 3 mm. Cut across the shaft, all
    six long bones now mesh at 3 and 5 mm with a smallest scaled Jacobian of 0.31 to 0.44.
  - A region with several cuts also tries the grid aligned with each smaller cut. A femur
    cut at the neck is now clean at 5 mm (smallest 0.40, before −0.02).
