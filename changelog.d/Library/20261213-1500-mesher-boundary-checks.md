- **The hex mesher counts ray crossings consistently along triangle seams.**
  Sloping faces are intersected at the sampled ray. A byte per lattice entry
  holds the crossing parity, and unused input points no longer enlarge the grid.
  Core topology repair now handles cells with unbounded depth and respects frozen
  cells when several repairs tie.
- **The tet mesher checks boundary nodes against the input hull.** Face matching
  also works beyond the packed-index range. Volume verification reuses the
  signed determinants, and out-of-range surface indices raise a fill error.
