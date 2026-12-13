- **`KrigingInterpolator.enforceContacts` now gives the checker's verdict.** Until
  now a direct call reported only the enforcement's own figures. That count is
  measured against the enforcement's own gap and tests nodes only. On a plate
  pressed onto a master with a sharp ridge (synthetic, 6 cases per variant), it
  reported 0–12 nodes, while 0–37 edges of the plate cut through the ridge between
  two nodes held outside it. It also counted nodes that only fell short of
  `offset` (5 where the checker found nothing). The morph now measures with
  `PenetrationChecker` round the kriged nodes before and after, as
  `morph_to_target` does, and keeps the result in `contacts_change` (a
  `ContactChange`: new and deeper penetrations, newly crossed edges). A
  `UserWarning` follows when that is not ok. Findings within `tol` of the surface
  are not counted, in both `enforceContacts` and `morph_to_target` (with
  enforcement): a node the enforcement rests on a facet is that close, and the
  checker looks closer (2e-5 deep, 4 grazing edges on the punch test). `run()`
  puts the morphed coordinates into the input deck for the check and takes them
  out again, bit for bit and keeping an `*INCLUDE_TRANSFORM` snapshot.
  `check=False` restores the old behaviour, and `morph_to_target` passes it,
  since it checks all groups at once. Unsettled substeps alone no longer warn
  when the check finds nothing; they stay counted in `contacts_unconverged`.
