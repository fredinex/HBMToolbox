"""A tetrahedral mesher for closed shell hulls.

Stages, each a module of its own:

- :mod:`.hull` -- read the shell parts that bound a body, diagnose the hull
  (open or non-manifold edges, duplicates, self-intersections, several shells)
  and prepare it: triangles only, wound consistently, normals outward.
- :mod:`.verify` -- the independent check of a tetrahedral mesh against its
  prepared hull: boundary fidelity, connectivity, orientation (LS-DYNA's: the
  fourth node on the side the first three's right-hand normal points to),
  volume.

- :mod:`.remesh` -- the hull's surface meshed anew in triangles of a given size, for
  tets of that size.
- :mod:`.recover` -- the boundary-conforming Delaunay start (``tetrahedralize``)
  and :mod:`.refine` -- size and quality (``refine``, and ``mesh_hull`` for the
  whole run with the offset seeds under the skin of :mod:`._offset_seed`).
  The recovery is a Python prototype; the refinement is also compiled (the Rust extension,
  ``backend=`` of ``refine`` / ``mesh_hull``), the Python version stays as reference and fall-back.
- :mod:`.fill` -- from a deck to the mesher and back: ``compute_fill`` /
  ``TetFill.apply``, or ``fill_hull`` for both; ``compute_body`` for a surface that is in
  no deck.
"""

from .fill import FillError, TetFill, compute_body, compute_fill, fill_hull
from .hull import Finding, Hull, HullError, HullReport, PreparedHull, diagnose, prepare, read_hull
from .remesh import SurfaceMesh, remesh_surface
from .verify import CheckResult, TetReport, overlapping_tets, verify_tets

__all__ = ["CheckResult", "FillError", "Finding", "Hull", "HullError", "HullReport", "PreparedHull",
           "SurfaceMesh", "TetFill", "TetReport", "compute_body", "compute_fill", "diagnose",
           "fill_hull", "overlapping_tets", "prepare", "read_hull", "remesh_surface",
           "verify_tets"]
