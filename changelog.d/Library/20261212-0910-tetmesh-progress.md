- **`tetmesh.compute_fill` and `compute_body` take `progress=`**, called with the stage the
  mesher is in, many times a second. Raising from it cancels the run; the deck is untouched.
