- **Hex mesher: principal axes that do not hang on the triangulation, a volume far from the
  origin, the inside test on a turned grid, sooner cancels.** The principal axes come from
  the surface's second moments of area integrated exactly per triangle (a cube of 12
  triangles had a grid axis on its diagonal and lost 10 % of its volume; of 48 it kept the
  model's). The enclosed volume is summed from a point on the surface: 10^7 units off the
  origin it was negative and the suggested size jumped from 1.2 to 600. `inside=` is asked in
  model coordinates when the grid is turned (it was handed grid coordinates and found no node
  inside). A volume off by more than 5 % also meshes the body again on a shifted grid. The
  mesher asks `progress` inside each smoothing sweep and in the repairs, so a cancel lands
  within moments (was: once a sweep, 7 s and more on a large body).
