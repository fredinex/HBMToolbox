- **The tet mesher's boundary recovery is compiled.** `tetmesh.tetrahedralize` (after the Delaunay
  start, which stays with scipy: orienting the start, repairing flat tets, recovering the hull
  triangles with Steiner points, filling cavities, classifying inside and outside) runs in the
  Rust extension when it is built; `mesh_hull` hands its `backend` on. The compiled recovery
  gives the very points and tets of the Python one, in the same order (a test holds them
  `array_equal` on five hulls; also on an organ with 182 000 tets), so the refinement after it
  ends the same way. For that the Python recovery now fixes the order of its cavity front from
  the tet ids alone (it had followed the history of a Python set), draws its random fill order
  from its own xorshift generator, and computes heights, areas and the Steiner point with
  explicit component formulas instead of BLAS calls whose rounding can reorder near ties. Its
  results on the test hulls are unchanged except the U prism at 12 deg, now 14.8 instead of
  14.0 deg. The organ's recovery takes 0.8 s instead of 4.7 s; a 52-triangle hull with four
  Steiner points 0.15 s instead of 5.3 s. Errors keep their types and contents
  (`RecoveryError` with its shells, `OutOfTime`); cancel and the time limit act as before.
  Same `backend=` choices as the refinement.
- **Organ fill with tets, all compiled stages together:** an organ surface remeshed at size 3 and
  filled with 179 000 tets takes 5.9 s instead of 16.8 s.
