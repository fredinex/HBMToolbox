- **The tet mesher's cavity order no longer hangs on CPython's set layout.** The boundary
  recovery orders a cavity's removed tets, and with them its front, by a fixed shuffle of the
  sorted ids. Python and the compiled recovery use the same xorshift permutation. The Rust
  code no longer emulates how CPython lays out a small set of ints, so a Python release that
  changes that layout cannot make the two backends differ.
  - On the gap hull, shuffled orders reach 7 deg with either refinement; seeds 1, 2, 3 and 7
    give the same mesh. A plainly sorted order leaves the Python refinement at 6.7 deg.
  - All four recovery/refinement backend pairs agree.
  - The six long-bone surfaces mesh to the same tets as before.
