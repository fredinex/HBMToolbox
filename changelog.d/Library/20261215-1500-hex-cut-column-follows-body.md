- **Hex mesher by regions: the column over a cut keeps to the body.** The core column of an
  overlay region at a cut ended the attempt as soon as one cell of its footprint lay outside
  the body in any of its layers; a body that leans or narrows behind the cut (the flaring
  end of a long bone cut at 15 % of its length) left only the one-layer column to try, and
  that one gave folded elements. The column now ends below the first layer that leaves the
  body (the cut's own ring layers still must fit), and a region at a cut stops after eight
  grids in a row that do not better the mesh. Verified: humerus and radius cut at 15 % and
  85 % of their length are clean at 3 and 5 mm (smallest scaled Jacobian 0.28 to 0.41, none
  folded; before 5 to 20 elements below 0.3 and 1 to 4 not positive); a synthetic shaft with an
  eccentric bulb is meshed on the first grid. Tibia and femur at 3 mm keep a few poor
  elements in the first layer over the cut's ring (see TODO.md).
