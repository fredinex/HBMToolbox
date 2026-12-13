- **Contact enforcement solves the prescribed-only field once.** The field the
  release test and the free motion read is linear in the prescribed motion, so
  `enforceContacts` solves it once for all of it and each substep takes its share,
  instead of a solve and an evaluation of every node per substep. What stood in the
  way was a tie: a node held at no gap that slides onto a T-junction edge is as near
  to the web hanging from it as to the sheet it is on, and 1e-15 of rounding made
  the web its master, down which it slid. A tie no longer changes a node's sheet
  (`_MasterSurface.keep_sheet`): only a facet nearer by more than the tolerance does.
