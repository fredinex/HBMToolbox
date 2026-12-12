- **Hex mesher: a size suggestion, an earlier give-up, a remesh to watch.**
  `gridmesh.suggest_size` proposes an element size (about six elements across the body's
  typical `gridmesh.thickness`, four times volume over area). Split cells for thin parts are
  given up after the first smoothing stage when more than 0.5 % of the elements are still
  folded (a knife-edged flange: 54 s instead of 214 s). Shifted-grid retries keep the split
  cells and also run when they were given up; a mesh that keeps them wins over one that
  fell back. `repart.compute_remesh` takes
  `progress`; `PartRemesh` carries the hexahedra's `grid`, `min_jacobian`,
  `scaled_jacobians()` and `stale(deck)`; `repart.part_surface` is the surface a part is
  meshed from. A mesher's `progress=None` inside another's `reporting` no longer silences
  the outer one.
