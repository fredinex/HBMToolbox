- **A guided O-grid sweep meshes elongated bodies in hexahedra.** Choose the two
  planar end caps of a closed surface by triangle rows or shell element IDs. The
  mesh follows intermediate cross-sections, and the preview reports element
  quality, volume and surface deviation before insertion into the deck.
  The widest section gets edges of about the size round its outline and as many
  ring layers as its thickness holds; each section is smoothed (the exact
  Laplacian solution with the outline fixed). Along the body the layers close up
  where the sections narrow, so a thin end gets no flat elements, and near a cap
  that leans against the centreline the cutting planes turn into its plane. On a
  femur shaft cut from a body model, 3 mm: smallest scaled Jacobian 0.71, quad
  corners on the surface 1.6° from square on average (7.2° with the overlay grid).
