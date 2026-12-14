- **`enforceContacts` keeps partner nodes out of facets that move only in part.** A
  node that the kriged parts share with a neighbouring part, and that no control
  point holds, drags that part's facets along with it. Such a facet was neither a
  fixed master nor a kriged facet, so nothing held it off. It is now treated as a
  kriged facet whose other corners are fixed: its kriged corners give way, its
  fixed corners stay put, and its own corners are not counted as partners of it.
  On THUMS AM50 v4.1 (two organ groups, 3 mm in six directions) this removes the
  two findings that came from such facets: 0.33 and 0.12 deep, in 2 of 12 cases.
  The check finds no new penetrations or crossed edges, and run time is unchanged
  (the new surfaces are a few dozen facets). The kriged nodes are still not kept
  out of such facets, and the rest of the neighbouring part does not follow the
  morph, so anchoring the shared nodes (`addMeshedPoints`) remains the clean way.
  The warning says so.
