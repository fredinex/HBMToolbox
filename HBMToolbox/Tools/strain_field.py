"""Nodal maximum-principal-strain field from a d3plot, for colour-mapped export.

Couples a :class:`~HBMToolbox.Tools.SurfaceMesh` (the display surface) with a
:class:`~HBMToolbox.Tools.D3plot` result: every surface face carries its source
element's strain tensor, those tensors are averaged onto the mesh vertices
(incidence-weighted) and the maximum principal strain is taken *per vertex per
state* -- a smooth nodal field ready to drive a ``vertex``-interpolation colour
primvar in the USD (or Blender) exporter.

The reduction is deliberate:

* the strain **tensor** is averaged onto the nodes first, then the principal
  value is computed at each node -- the standard "nodal strain" behaviour of an
  FE post-processor, and smoother than averaging a per-element scalar;
* a **shell** contributes the mean of its two output surfaces (a membrane-like
  strain); a **solid** the mean over its integration-point layers.

Faces map to result rows by element user id (via :attr:`D3plot.element_shell_ids`
/ ``element_solid_ids``); a face whose element is missing from the result does
not contribute to its nodes, and a node no face gives a value to reads 0.0 --
the same number as an unstrained node. ``with_coverage=True`` returns the mask
that tells them apart (a thick shell's faces, for one, have no strain here).

The d3plot strain-tensor shear convention (tensor vs engineering) is exposed as
``engineering_shear`` because it scales the principal values -- see
:meth:`D3plot.max_principal_strain`.
"""

from __future__ import annotations

import numpy as np

from .d3plot import D3plot, D3plotError
from .surface import SurfaceMesh


def _element_strain(d3: D3plot, kind: str) -> tuple[np.ndarray, np.ndarray] | None:
    """``(strain (S, N, 6), element_ids (N,))`` for one family, or ``None``.

    Shell strain is averaged over its two surfaces, solid strain over its
    layers, so each element reduces to one ``(S, 6)`` tensor history. Returns
    ``None`` when the family is empty; raises :class:`D3plotError` when the
    family is present but its strain was not written.
    """
    if kind == "shell":
        if d3.header.n_shells == 0:
            return None
        eps = d3.shell_strain()                 # (S, n_state_shells, 2, 6)
        # rigid shells have no row: the rows are the shells with state data
        return eps.mean(axis=2), d3.element_shell_ids[d3.element_shell_has_state]
    if d3.header.n_solids == 0:
        return None
    eps = d3.solid_strain()                     # (S, n_solids, n_layers, 6)
    return eps.mean(axis=2), d3.element_solid_ids


def _rows_for(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Row of each ``wanted`` id within ``ids`` (``-1`` when absent)."""
    if not len(ids):                              # nothing to find them in
        return np.full(len(wanted), -1, dtype=np.int64)
    order = np.argsort(ids)
    pos = np.clip(np.searchsorted(ids[order], wanted), 0, len(ids) - 1)
    row = order[pos]
    row[ids[row] != wanted] = -1
    return row


def nodal_max_principal_strain(mesh: SurfaceMesh, d3: D3plot, *,
                               engineering_shear: bool = False,
                               with_coverage: bool = False):
    """Per-state nodal maximum principal strain aligned to ``mesh.vertices``.

    Returns a list of ``(n_vertices,)`` arrays, one per d3plot state, index-for-
    index with :attr:`D3plot.times`. Each is the first (largest) principal strain
    of the incidence-averaged nodal strain tensor. With ``with_coverage`` the
    return is ``(fields, covered)``, ``covered`` the ``(n_vertices,)`` mask of
    vertices that had a result; the others hold 0.0, which is not a measurement.
    """
    n_states, n_faces, n_verts = d3.n_states, mesh.n_faces, mesh.n_vertices
    if n_faces == 0 or n_verts == 0:
        fields = [np.zeros(n_verts) for _ in range(n_states)]
        return (fields, np.zeros(n_verts, dtype=bool)) if with_coverage else fields

    # per-face strain tensor history + a validity mask (element found in results)
    face_tensor = np.zeros((n_states, n_faces, 6))
    face_valid = np.zeros(n_faces, dtype=bool)
    for code, kind in ((SurfaceMesh.SHELL, "shell"), (SurfaceMesh.SOLID, "solid")):
        sel = np.flatnonzero(mesh.face_kind == code)
        if not len(sel):
            continue
        res = _element_strain(d3, kind)
        if res is None:
            raise D3plotError(
                f"surface has {kind} faces but the d3plot holds no {kind} elements")
        strain, ids = res                       # (S, N, 6), (N,)
        rows = _rows_for(ids, mesh.face_eid[sel])
        found = rows >= 0
        face_tensor[:, sel[found]] = strain[:, rows[found]]
        face_valid[sel[found]] = True

    # flatten the face->vertex incidence once (valid faces only)
    lengths = np.fromiter((len(f) for f in mesh.faces), dtype=np.int64, count=n_faces)
    flat_v = np.concatenate([np.asarray(f, dtype=np.int64) for f in mesh.faces])
    flat_f = np.repeat(np.arange(n_faces), lengths)
    keep = face_valid[flat_f]
    flat_v, flat_f = flat_v[keep], flat_f[keep]

    count = np.bincount(flat_v, minlength=n_verts).astype(np.float64)
    inv = np.divide(1.0, count, out=np.zeros_like(count), where=count > 0)

    out: list[np.ndarray] = []
    for s in range(n_states):
        nodal = np.zeros((n_verts, 6))
        np.add.at(nodal, flat_v, face_tensor[s, flat_f])
        nodal *= inv[:, None]
        out.append(D3plot.max_principal_strain(nodal, engineering_shear=engineering_shear))
    return (out, count > 0) if with_coverage else out
