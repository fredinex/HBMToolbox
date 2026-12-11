- **Tet mesher: a fault in the compiled refinement no longer ends the run.** It is logged, and the
  run is done again in Python. A Rust panic reaches Python as a `BaseException`, so it used to
  get past every `except Exception`. `backend="rust:strict"` still raises it. The compiled
  refinement now rejects bad input with a `ValueError` before it starts: an index outside the
  point list, or a coordinate that is not finite. Both used to make it panic.
- **Offset seeds scale with the hull.** The body thickness under each hull node used to test
  every ray against every triangle, so the time grew with the square of the hull size. It now
  tries only the triangles near the ray, as far as the thickness can change a decision. The
  seeds are identical, and a sphere of 9 600 triangles takes 0.25 s instead of 1.65 s.
