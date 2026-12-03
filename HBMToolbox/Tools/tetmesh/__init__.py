"""A tetrahedral mesher for closed shell hulls.

Stages, each a module of its own:

- :mod:`.hull` -- read the shell parts that bound a body, diagnose the hull
  (open or non-manifold edges, duplicates, self-intersections, several shells)
  and prepare it: triangles only, wound consistently, normals outward.
- :mod:`.verify` -- the independent check of a tetrahedral mesh against its
  prepared hull: boundary fidelity, connectivity, orientation (LS-DYNA's: the
  fourth node on the side the first three's right-hand normal points to),
  volume.

- :mod:`.recover` -- the boundary-conforming Delaunay start (``tetrahedralize``)
  and :mod:`.refine` -- size and quality (``refine``, and ``mesh_hull`` for the
  whole run with the offset seeds under the skin of :mod:`._offset_seed`).
  These are the Python prototype; the plan's decision point comes after it.
"""

from .hull import Finding, Hull, HullError, HullReport, PreparedHull, diagnose, prepare, read_hull
from .verify import CheckResult, TetReport, overlapping_tets, verify_tets

__all__ = ["CheckResult", "Finding", "Hull", "HullError", "HullReport", "PreparedHull",
           "TetReport", "diagnose", "overlapping_tets", "prepare", "read_hull",
           "verify_tets"]
