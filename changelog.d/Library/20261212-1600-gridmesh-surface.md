- `gridmesh.compute_body`: the outer quads are evened out on the surface afterwards
  (`shape=10` sweeps): surface nodes move towards the place that makes their quads
  parallelograms, a move taken only when the quads' worst corner gets better and no cell
  falls below a scaled Jacobian of 0.4. On an organ surface the quads more than 45 degrees
  off square drop by about two thirds; the smallest scaled Jacobian rises a little.
- `gridmesh.compute_body`: the grid follows the surface's principal axes by default
  (`frame="principal"`), so a long body such as a muscle is meshed along its length; `frame`
  also takes a direction (e.g. a fibre direction) for one grid axis, the other two then follow
  the cross-section's axes; `frame=None` keeps the model's axes. Recipe `hex_fill`: `axis`.
- `gridmesh`: no pyramids any more. A merged outer edge makes the next pillow element along it a
  pentahedron too; runs of merged edges that end somewhere (which left a seven-node element,
  cut into two pyramids) are taken back, only closed rings stay. The mesh is hexahedra and
  pentahedra only.
