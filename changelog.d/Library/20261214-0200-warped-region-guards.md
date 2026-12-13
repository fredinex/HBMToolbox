- **A region with several cuts now fails with a clear error.** When the tetrahedra for
  its warp cannot be made, meshing by regions now reports a mesher error rather than
  failing as the tet mesher did. For each further cut, only the three nearest right-angle
  turns are tried, so a branch with many cuts stays quick.
