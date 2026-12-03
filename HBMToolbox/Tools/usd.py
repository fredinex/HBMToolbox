"""Export a model surface to OpenUSD (for NVIDIA Omniverse).

Writes a USD stage via ``pxr`` (``usd-core``). The file format follows the output
extension: ``.usdc`` / ``.usd`` for binary (the default -- compact and fast to
open, the right choice for a full d3plot animation) and ``.usda`` for ASCII.
Each part is a ``UsdGeomMesh`` with a constant ``displayColor`` from its PRIMER
colour, and parts are nested under an ``Xform`` per collection (from the deck's
``*GROUP`` definitions, or one per part when there are none) so the stage tree
mirrors the model structure.

A ``d3plot`` deformation is written as **time-sampled point positions**
(``points`` time samples) -- USD's native animated-geometry mechanism -- so the FE
motion plays back on the Omniverse timeline.

Time codes are **frame indices**: state *i* is authored at time code *i*, and the
stage's ``timeCodesPerSecond`` (``fps``) sets the playback rate. This matters for
referencing. ``startTimeCode`` / ``endTimeCode`` / ``timeCodesPerSecond`` are
root-layer-only metadata -- USD does *not* compose them through a reference -- so a
stage that pulls this one in via *Add Reference* supplies its own timeline. Frame
indices land on that host's integer frames and only need its range to cover
``0..n_states-1``; physical d3plot times (often a 0..0.1 s crash window) would
instead collapse into a fraction of one frame and appear not to animate. The
physical times are preserved on the root prim as ``stateTimes``, which *does*
survive referencing.

Built on :class:`HBMToolbox.Tools.SurfaceMesh` (the shared surface layer), so it
accepts either a parsed keyword deck or a ready ``SurfaceMesh``.

Examples
--------
    >>> from HBMToolbox.DynaParser import read_string
    >>> deck = read_string(
    ...     "*KEYWORD\\n*NODE\\n"
    ...     "       1             0.0             0.0             0.0\\n"
    ...     "       2             1.0             0.0             0.0\\n"
    ...     "       3             1.0             1.0             0.0\\n"
    ...     "       4             0.0             1.0             0.0\\n"
    ...     "*PART\\nplate\\n         7         1         1\\n"
    ...     "*ELEMENT_SHELL\\n       1       7       1       2       3       4\\n*END\\n")
    >>> import tempfile, os
    >>> path = export_usd(deck, os.path.join(tempfile.mkdtemp(), "plate.usda"))
    >>> path.read_text().splitlines()[0]
    '#usda 1.0'
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .surface import SurfaceMesh, part_collections, state_part_vertices

_INVALID = re.compile(r"[^A-Za-z0-9_]")


def _ident(name: str, used: set[str], fallback: str) -> str:
    """A valid, unique USD prim name derived from ``name``."""
    ident = _INVALID.sub("_", name or "").strip("_") or fallback
    if ident[0].isdigit():
        ident = "_" + ident
    base, n = ident, 1
    while ident in used:
        ident = f"{base}_{n}"
        n += 1
    used.add(ident)
    return ident


def export_usd(source, path, *, states: Sequence[tuple] | None = None,
               times: Sequence[float] | None = None,
               parts: Sequence[int] | None = None,
               collections: Sequence[tuple] | None = None,
               mesh: SurfaceMesh | None = None,
               vertex_values: Sequence[np.ndarray] | None = None,
               value_name: str = "value",
               value_range: tuple[float, float] | None = None,
               name: str = "model", up_axis: str = "Z", fps: float = 24.0,
               progress=None) -> Path:
    """Write ``source`` (a deck or :class:`SurfaceMesh`) to a USD stage.

    Parameters mirror :func:`HBMToolbox.Tools.export_blender`: ``states`` is a
    sequence of ``(node_ids, coordinates)`` frames written as time samples,
    ``parts`` restricts the export (deck input only), ``collections`` overrides the
    ``*GROUP`` grouping, and ``up_axis`` / ``fps`` set the stage metadata. The
    output format follows ``path``'s extension (``.usdc`` binary, ``.usda`` ASCII).

    Each state is authored at its **frame index**, and ``times`` (the physical
    d3plot state times) only rides along on the root prim's ``stateTimes``
    attribute -- see the module docstring for why time codes are not physical time.
    ``fps`` becomes ``timeCodesPerSecond``, so playback runs at ``fps`` states per
    second regardless of the simulated time window.

    ``vertex_values`` colours the surface by a nodal scalar field (e.g. nodal
    maximum principal strain from :func:`~HBMToolbox.Tools.strain_field.
    nodal_max_principal_strain`): one ``(n_vertices,)`` array per state, aligned to
    ``mesh.vertices``. The scalar is written verbatim as a ``vertex``-interpolation
    ``primvars:<value_name>`` (time-sampled) and, additionally, a jet colour map of
    it as ``primvars:displayColor`` so it renders in any viewer. ``value_range``
    fixes the ``(lo, hi)`` colour scale (auto from the data when ``None``). Pass the
    prebuilt ``mesh`` when supplying ``vertex_values`` so the vertex indexing lines
    up with the array you computed.

    A ``NaN`` in ``vertex_values`` means *no value* -- a vertex the result did not
    cover (``nodal_max_principal_strain(..., with_coverage=True)`` says which). It
    is coloured grey rather than as the bottom of the scale, left out of the
    automatic range, and written as ``NaN`` in the raw primvar, so neither the
    picture nor the data passes it off as a measurement.

    ``progress`` optionally reports the per-part authoring: pass ``True`` for a
    stderr progress bar (:func:`~HBMToolbox.Tools.projection.stderr_progress`), or
    any ``f(iterable, total, label) -> iterable`` wrapper.
    """
    from pxr import Usd, UsdGeom

    path = Path(path)
    if isinstance(source, SurfaceMesh):
        deck, mesh = None, source
    else:
        deck = source
        if mesh is None:
            mesh = SurfaceMesh.from_deck(source, parts=parts)

    base_parts = list(mesh.by_part())
    part_index = {info.pid: i for i, (info, *_ ) in enumerate(base_parts)}
    part_keep = {pid: keep for pid, keep, _ in mesh._partition()}
    state_parts = state_part_vertices(mesh, states) if states else []

    value_frames = None
    if vertex_values is not None:
        value_frames = [np.asarray(v, dtype=np.float64).ravel() for v in vertex_values]
        if value_range is None:
            allv = np.concatenate(value_frames) if value_frames else np.zeros(0)
            allv = allv[np.isfinite(allv)]
            value_range = ((float(allv.min()), float(allv.max())) if len(allv)
                           else (0.0, 1.0))

    n_time = len(state_parts) or (len(value_frames) if value_frames else 0)

    # CreateNew refuses an existing file; the exporter's contract is to overwrite.
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))

    root = _ident(name, set(), "model")
    root_xform = UsdGeom.Xform.Define(stage, f"/{root}")
    stage.SetDefaultPrim(root_xform.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up_axis.upper() == "Z"
                           else UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    _author_time(stage, root_xform, n_time, times, fps)

    # Author one Mesh prim per part. The collection Xforms are created lazily by
    # the generator (just before their parts), so wrapping the flat part stream in
    # a progress bar reports true per-part progress across all collections.
    groups = list(part_collections(deck, mesh, collections))
    total_parts = sum(len(pids) for _, pids in groups)

    def _parts():
        used_cols: set[str] = set()
        for cname, pids in groups:
            col = _ident(cname, used_cols, "collection")
            col_path = root_xform.GetPath().AppendChild(col)
            UsdGeom.Xform.Define(stage, col_path)
            used_parts: set[str] = set()
            for pid in pids:
                yield col_path, used_parts, pid

    from .projection import resolve_progress
    wrap = resolve_progress(progress)
    for col_path, used_parts, pid in wrap(_parts(), total_parts, "writing parts"):
        info, verts, _nids, faces = base_parts[part_index[pid]]
        frames = [state_parts[f][part_index[pid]] for f in range(len(state_parts))]
        vframes = ([vf[part_keep[pid]] for vf in value_frames]
                   if value_frames is not None else None)
        _mesh_prim(stage, col_path, info, verts, faces, frames, used_parts,
                   vframes, value_range, value_name)

    stage.GetRootLayer().Save()
    return path


def _author_time(stage, root_xform, n_time: int, times, fps: float) -> None:
    """Stage timeline metadata, plus the physical state times on the root prim.

    The metadata is root-layer-only and is lost when this stage is *referenced*;
    ``stateTimes`` is a prim attribute and survives, so the physical time of each
    frame remains recoverable downstream.
    """
    from pxr import Sdf, Vt

    if not n_time:
        return
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_time - 1)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    if times is not None and len(times) == n_time:
        attr = root_xform.GetPrim().CreateAttribute(
            "stateTimes", Sdf.ValueTypeNames.DoubleArray, custom=True)
        attr.Set(Vt.DoubleArray([float(t) for t in times]))


def _vec3(a: np.ndarray):
    from pxr import Vt
    return Vt.Vec3fArray.FromNumpy(
        np.ascontiguousarray(a, dtype=np.float32).reshape(-1, 3))


def _floats(a: np.ndarray):
    from pxr import Vt
    return Vt.FloatArray.FromNumpy(
        np.ascontiguousarray(a, dtype=np.float32).ravel())


def _extent(points_sets: Sequence[np.ndarray]):
    """Axis-aligned bounds over one or more vertex arrays, as a USD ``extent``."""
    usable = [p for p in points_sets if len(p)]
    allv = np.concatenate(usable) if usable else None
    if allv is None or not len(allv):
        return _vec3(np.zeros((2, 3)))
    return _vec3(np.stack([allv.min(axis=0), allv.max(axis=0)]))


def _mesh_prim(stage, parent, info, verts: np.ndarray, faces, frames, used: set[str],
               value_frames=None, value_range=None, value_name: str = "value"):
    """Define the ``Mesh`` prim for one part under its collection Xform."""
    from pxr import UsdGeom

    prim = _ident(info.name, used, f"part_{info.pid}")
    m = UsdGeom.Mesh.Define(stage, parent.AppendChild(prim))
    m.CreateFaceVertexCountsAttr(_ints([len(f) for f in faces]))
    m.CreateFaceVertexIndicesAttr(_ints([v for f in faces for v in f]))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    # always author a default so the mesh is visible at the default time code
    # (Omniverse's initial display), not only while scrubbing.
    points = m.CreatePointsAttr(_vec3(verts))
    # extent keeps the mesh boundable -- Omniverse needs it to frame and cull. The
    # default is the union over every frame, so it is valid at any time code.
    extent = m.CreateExtentAttr(_extent([verts, *frames]))
    for i, fverts in enumerate(frames):
        points.Set(_vec3(fverts), i)
        extent.Set(_extent([fverts]), i)

    _color_block(m, info, value_frames, value_range, value_name)
    return m


def _ints(vals):
    from pxr import Vt
    return Vt.IntArray([int(v) for v in vals])


def _color_block(m, info, value_frames, value_range, value_name: str) -> None:
    """displayColor: a constant part colour, or a nodal-field colour map.

    Without ``value_frames`` this is the part's single PRIMER colour. With them the
    scalar is written twice: verbatim as ``primvars:<value_name>`` (so the data
    survives) and as a jet-mapped ``primvars:displayColor`` (so it renders) -- both
    ``vertex``-interpolated and time-sampled so the field animates and shades
    smoothly across each face.
    """
    from pxr import Gf, Sdf, UsdGeom, Vt

    api = UsdGeom.PrimvarsAPI(m)
    if not value_frames:
        r, g, b = ((c / 255.0 for c in info.rgb) if info.rgb else (0.5, 0.5, 0.5))
        pv = api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                               UsdGeom.Tokens.constant)
        pv.Set(Vt.Vec3fArray([Gf.Vec3f(r, g, b)]))
        return

    lo, hi = value_range
    ident = _INVALID.sub("_", value_name).strip("_") or "value"
    raw = api.CreatePrimvar(ident, Sdf.ValueTypeNames.FloatArray,
                            UsdGeom.Tokens.vertex)
    col = api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                            UsdGeom.Tokens.vertex)
    raw.Set(_floats(value_frames[0]))
    col.Set(_vec3(_colormap(value_frames[0], lo, hi)))
    for i, vals in enumerate(value_frames):
        raw.Set(_floats(vals), i)
        col.Set(_vec3(_colormap(vals, lo, hi)), i)


#: The colour of a vertex without a value (``NaN``): outside the jet map, which
#: has no grey in it, so it cannot be read as a small value.
NO_VALUE_RGB = (0.5, 0.5, 0.5)


def _colormap(vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map ``vals`` to ``(N, 3)`` RGB over ``[lo, hi]`` with a jet colour map.

    ``NaN`` (no value) maps to :data:`NO_VALUE_RGB`.
    """
    vals = np.asarray(vals, dtype=np.float64)
    missing = np.isnan(vals)
    span = hi - lo
    with np.errstate(invalid="ignore"):
        t = (np.clip((vals - lo) / span, 0.0, 1.0) if span > 0
             else np.zeros_like(vals))
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[missing] = NO_VALUE_RGB
    return rgb
