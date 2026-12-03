#!/usr/bin/env python3
"""Smooth shell and solid mesh surfaces to remove wrinkles and distortion.

Uses Taubin's two-pass λ/μ algorithm: a forward Laplacian pass (smoothing) is
immediately followed by a backward pass (anti-shrink), so the smoothed surface
stays close to the original volume without the collapse that plain Laplacian
smoothing produces.

A **shell** part is smoothed whole by default: only its border (the nodes it shares
with the rest of the model) is held, and nothing inside it is pinned -- so the mesh
cannot come back with kinks in it.  A **solid** part keeps a 50° feature angle,
because the free surface of a solid body is closed: it has no border, so with no
crease to hold them the body would round its own edges off.

Pass ``-a / --angle`` to preserve sharp features on both: an edge whose dihedral
angle exceeds it is then a crease candidate.  Note that a wrinkle raises the
dihedral angle too, so a feature angle chosen too small preserves the very
distortion you are smoothing away.  Creases are therefore only honoured where the
steep edges form a coherent line across the surface (see
:mod:`HBMToolbox.Tools.smoother`): nodes *on* a crease line slide along it, its
corners are held, and an isolated cluster of steep edges is treated as noise.

For shell parts the elements are smoothed directly.  For solid parts the outer
boundary faces (those shared by only one solid element) are extracted as a
virtual shell surface, smoothed, and the new coordinates are written back.

By default the whole smoothed model is written to the output file (``-o``): only
the node coordinates of the specified parts change, all other topology and cards
are preserved unchanged.

With ``--onlySmoothed`` the output instead holds *just* the smoothed parts, via
:meth:`Deck.reduce`: a self-contained sub-deck of their elements and nodes
(carrying the new coordinates) plus the ``*PART`` / ``*SECTION`` / ``*MAT`` / ...
cards those need.  Compact and runnable on its own -- handy to review just the
smoothed region.  Either way the input model is left untouched.

Usage examples
--------------
Smooth a single shell part, whole surface, no features preserved::

    python scripts/smoothMesh.py model.key -p 10 -o smoothed.key

Smooth several parts (the list may be comma- and/or space-separated), 30 iterations::

    python scripts/smoothMesh.py model.key -p 10,11,12 -i 30 -o out.key

Keep sharp edges ≥ 45° while smoothing::

    python scripts/smoothMesh.py model.key -p 10,11,12 -a 45 -o out.key

Write only the smoothed parts (their elements + nodes) instead of the full model::

    python scripts/smoothMesh.py model.key -p 10 -o parts.key --onlySmoothed

Smooth only the connected region around node 50001, bounded by 30° feature edges::

    python scripts/smoothMesh.py model.key -p 10 -n 50001 -a 30 -o out.key

Adjust Taubin λ/μ parameters explicitly::

    python scripts/smoothMesh.py model.key -p 5 -o out.key --lam 0.4 --mu -0.44

Put back nodes pushed out of an angular surface, then even out skewed elements
(keeping edges sharper than 45°)::

    python scripts/smoothMesh.py model.key -p 10 -a 45 --spikes 0.1 --tangential 10 \
        -i 0 -o out.key

Remove kinks shorter than 6 mm, keep longer shape::

    python scripts/smoothMesh.py model.key -p 10 --length 6 -i 20 -o out.key

Let the calibration choose (optionally against a reference mesh with the same ids)::

    python scripts/smoothMesh.py model.key -p 10 -a 45 --calibrate -o out.key
    python scripts/smoothMesh.py model.key -p 10 --calibrate --reference ref.key -o out.key

The smoothing and the calibration live in the library
(:func:`HBMToolbox.Tools.smooth_surface`, :func:`~HBMToolbox.Tools.calibrate_smoothing`,
:class:`~HBMToolbox.Tools.MeshSmoother`); this is a command line over them, plus
:func:`create_cylinder` / :func:`add_wrinkles` to make demo input.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

# Allow running from the repo root without installing the package.
_here = Path(__file__).resolve().parent   # scripts/
_root = _here.parent                      # pyHBMToolbox/
for _p in (_here, _root):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from HBMToolbox.DynaParser import read
from HBMToolbox.DynaParser.keywords.control import EndMarker, KeywordMarker
from HBMToolbox.DynaParser.model.deck import Deck
from HBMToolbox.Tools import MeshSmoother
from HBMToolbox.Tools.report import skip_lines
from HBMToolbox.Tools.smoother import SOLID_FEATURE_ANGLE


def _part_ids(values: list[str]) -> list[int]:
    """Flatten the ``--parts`` tokens into one de-duplicated part-id list.

    Accepts comma- and/or space-separated ids: ``-p 10,11,12``, ``-p 10 11 12``
    and ``-p 10,11 12`` all give ``[10, 11, 12]``.
    """
    return sorted({int(tok) for value in values for tok in value.split(",") if tok})


# ---------------------------------------------------------------------------
# Cylinder mesh generator  +  wrinkle adder
# ---------------------------------------------------------------------------

def create_cylinder(
    radius: float = 50.0,
    height: float = 200.0,
    n_circ: int = 32,
    n_axial: int = 20,
    thickness: float = 1.0,
    pid: int = 1,
    start_nid: int = 1,
    start_eid: int = 1,
) -> Deck:
    """Create a closed-loop shell cylinder mesh and return it as a :class:`Deck`.

    The cylinder is axis-aligned along Z, centred at the origin, with the base
    at ``z = 0`` and the cap at ``z = height``.  The lateral surface is tiled
    with quadrilateral shell elements; no top or bottom cap is added.

    Parameters
    ----------
    radius
        Cylinder radius in mm (default ``50.0``).
    height
        Cylinder height in mm (default ``200.0``).
    n_circ
        Number of elements around the circumference (default ``32``).
    n_axial
        Number of elements along the height (default ``20``).
    thickness
        Shell element thickness in mm (default ``1.0``).
    pid
        Part id to assign to all elements (default ``1``).
    start_nid
        First node id (default ``1``).
    start_eid
        First element id (default ``1``).

    Returns
    -------
    Deck
        A fully self-contained deck with ``*KEYWORD``, ``*PART``,
        ``*SECTION_SHELL``, ``*MAT_ELASTIC``, ``*NODE``,
        ``*ELEMENT_SHELL``, and ``*END``.

    Examples
    --------
    >>> deck = create_cylinder()
    >>> len(deck.graph.parts)
    1
    >>> sum(len(kw.table) for kw in deck.keywords
    ...     if kw.name == '*ELEMENT_SHELL')
    640
    """
    deck = Deck()
    deck.add(KeywordMarker.from_block("*KEYWORD", "*KEYWORD", []))
    deck.set_title(f"Shell cylinder  R={radius:.0f} mm  H={height:.0f} mm")

    # *PART
    part = deck.add_part(pid, "cylinder")
    part.secid = pid
    part.mid   = pid

    # *SECTION_SHELL — Belytschko-Tsay (elform 2), single integration point,
    # 5 integration points through thickness
    sec = deck.add_shell_section(pid, title="cylinder shell")
    sec.elform = 2
    sec.nip    = 5
    sec.t1     = thickness
    sec.t2     = thickness
    sec.t3     = thickness
    sec.t4     = thickness

    # *MAT_ELASTIC — steel-like defaults so the deck is immediately runnable
    mat = deck.add_material_elastic(pid, title="steel")
    mat.ro = 7.85e-9   # t/mm³
    mat.e  = 210_000.0 # MPa
    mat.pr = 0.3

    # Nodes  ----------------------------------------------------------------
    # Row i (axial, 0 … n_axial), column j (circumferential, 0 … n_circ-1).
    # Node id: start_nid + i * n_circ + j
    dtheta = 2.0 * math.pi / n_circ
    dz     = height / n_axial
    nodes: dict[int, list[float]] = {}
    nid    = start_nid
    for i in range(n_axial + 1):
        z = i * dz
        for j in range(n_circ):
            theta      = j * dtheta
            nodes[nid] = [radius * math.cos(theta),
                          radius * math.sin(theta),
                          z]
            nid += 1
    deck.add_nodes(nodes)

    # Elements  -------------------------------------------------------------
    # Quad connectivity (counter-clockwise from outside = outward normal):
    #   n1 = (i,   j)      n2 = (i,   j+1)
    #   n4 = (i+1, j)      n3 = (i+1, j+1)
    def _nid(i: int, j: int) -> int:
        return start_nid + i * n_circ + (j % n_circ)

    # Collected first and added in one batch, like the nodes above: the per-element
    # add_element_shell() grows the table's columns on every call, which makes a
    # loop over it quadratic (51k shells took ~30s that way, against ~60ms here).
    shells: dict[int, tuple[int, list[int]]] = {}
    eid = start_eid
    for i in range(n_axial):
        for j in range(n_circ):
            shells[eid] = (pid, [_nid(i, j), _nid(i, j + 1),
                                 _nid(i + 1, j + 1), _nid(i + 1, j)])
            eid += 1
    deck.add_element_shells(shells)

    deck.add(EndMarker.from_block("*END", "*END", []))
    return deck


def add_wrinkles(
    deck: Deck,
    pid: int = 1,
    amplitude: float = 5.0,
    n_modes: int = 8,
    seed: int | None = None,
    output: Path | str | None = None,
) -> int:
    """Add random sinusoidal wrinkles to a shell cylinder part's surface.

    Displaces each surface node radially (outward from the Z axis) by a
    superposition of random sinusoidal modes — combinations of circumferential
    and axial sine waves with random wavenumbers, phases and amplitudes.  The
    resulting deformation resembles realistic buckling / wrinkling and is a
    useful demonstrator input for :class:`~HBMToolbox.Tools.MeshSmoother`.

    The displacement of a node at angle θ and normalised axial position ẑ
    is::

        u(θ, ẑ) = amplitude · Σ_k  a_k · sin(m_k · θ + φ_k) · sin(n_k · π · ẑ + ψ_k)

    where the wavenumbers *m_k*, *n_k*, phases *φ_k*, *ψ_k* and weights *a_k*
    are drawn at random.  The sum is normalised so the peak displacement equals
    exactly *amplitude*.

    Parameters
    ----------
    deck
        Deck containing the part (modified **in-place**).
    pid
        Part id of the cylinder shell (default ``1``).
    amplitude
        Peak wrinkle amplitude in the same unit as the mesh (default ``5.0``
        mm).  Use a negative value to invert the pattern.
    n_modes
        Number of independent sinusoidal modes to superimpose (default ``8``).
        More modes give more complex wrinkle patterns.
    seed
        Integer seed for the random-number generator.  Pass the same seed to
        reproduce an identical wrinkle pattern (default ``None`` = random).
    output
        If given, write the wrinkled deck to this file path after applying the
        displacements (default ``None`` = do not write).

    Returns
    -------
    int
        Number of nodes displaced.

    Examples
    --------
    >>> deck = create_cylinder()
    >>> n = add_wrinkles(deck, amplitude=5.0, seed=42)
    >>> n
    672
    """
    # The part's nodes, and their coordinates -- both straight from the library.
    part_node_ids = deck.graph.part_mesh([pid])[1]
    if not len(part_node_ids):
        raise ValueError(f"no shell elements found for part {pid}")
    part_arr = np.array(sorted(part_node_ids), dtype=np.int64)
    xyz = deck.geometry.coordinates_of(part_arr)      # raises if any is undefined

    # Radial unit vectors in the XY plane (outward from Z axis)
    r_xy  = np.hypot(xyz[:, 0], xyz[:, 1])
    r_xy  = np.where(r_xy < 1e-12, 1.0, r_xy)
    radial_x = xyz[:, 0] / r_xy   # (N,)
    radial_y = xyz[:, 1] / r_xy   # (N,)

    # Angular and normalised axial positions
    theta = np.arctan2(xyz[:, 1], xyz[:, 0])          # (N,)
    z_min, z_max = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    z_span = z_max - z_min if z_max > z_min else 1.0
    z_norm = (xyz[:, 2] - z_min) / z_span             # 0 … 1

    # Random mode parameters
    rng       = np.random.default_rng(seed)
    m_circ    = rng.integers(2, 9,  size=n_modes)     # circumferential wavenumber
    m_axial   = rng.integers(1, 5,  size=n_modes)     # axial half-wavenumber
    phi_circ  = rng.uniform(0.0, 2.0 * np.pi, size=n_modes)
    phi_axial = rng.uniform(0.0, np.pi,        size=n_modes)
    a_mode    = rng.uniform(0.5, 1.0,          size=n_modes)
    a_mode   /= a_mode.sum()                           # normalise weights

    # Superimpose modes → scalar radial displacement field
    disp = np.zeros(len(part_arr))
    for k in range(n_modes):
        disp += (a_mode[k]
                 * np.sin(m_circ[k]  * theta    + phi_circ[k])
                 * np.sin(m_axial[k] * np.pi * z_norm + phi_axial[k]))

    # Scale so the peak absolute displacement equals `amplitude`
    peak = float(np.abs(disp).max())
    if peak > 1e-12:
        disp *= amplitude / peak

    # Apply radial displacement
    xyz[:, 0] += disp * radial_x
    xyz[:, 1] += disp * radial_y

    # Write back to the deck
    deck.geometry.overlay(part_arr, xyz)

    if output is not None:
        deck.write(Path(output), section_comments=True)

    return int(len(part_arr))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smooth shell/solid mesh surfaces (Taubin algorithm)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage examples")[1],
    )
    parser.add_argument("model", type=Path,
                        help="input LS-DYNA keyword deck")
    parser.add_argument("-p", "--parts", required=True, nargs="+",
                        metavar="PIDS",
                        help="the *PART ids to smooth, comma-separated and/or "
                             "space-separated (e.g. -p 10,11,12 or -p 10 11 12)")
    parser.add_argument("-n", "--node", type=int, default=None, metavar="NID",
                        help="seed node id: restrict smoothing to the connected "
                             "smooth region reachable from this node via "
                             "non-feature edges (default: smooth all elements)")
    parser.add_argument("-a", "--angle", type=float, default=None,
                        metavar="DEG",
                        help="preserve sharp features: edges whose dihedral angle "
                             "exceeds DEG are treated as creases and hold their nodes. "
                             "Default: off for shell parts (the whole part is smoothed, "
                             "only its border is held, so nothing inside it is pinned), "
                             f"{SOLID_FEATURE_ANGLE:.0f}° for solid parts (whose free "
                             "surface is closed and would otherwise round its own edges "
                             "off)")
    parser.add_argument("-o", "--output", required=True, type=Path,
                        help="output keyword file")
    parser.add_argument("--onlySmoothed", action="store_true",
                        help="write only the smoothed parts (their elements plus the "
                             "nodes they reference, with the new coordinates) instead "
                             "of the full model")
    parser.add_argument("-i", "--iterations", type=int, default=20,
                        metavar="N",
                        help="number of Taubin λ/μ iteration pairs (default: 20)")
    parser.add_argument("--lam", type=float, default=0.5,
                        metavar="L",
                        help="forward (smoothing) factor λ ∈ (0, 1) (default: 0.5)")
    parser.add_argument("--mu", type=float, default=None,
                        metavar="M",
                        help="backward (anti-shrink) factor μ < 0 with |μ| > λ "
                             "(default: derived from λ)")
    parser.add_argument("--length", type=float, default=None, metavar="L",
                        help="remove unevenness shorter than L (model units), keep longer "
                             "shape (sets the Taubin pass band; instead of --mu)")
    parser.add_argument("--spikes", type=float, default=None, metavar="T",
                        help="first put back nodes standing out of the surface by more "
                             "than T edge lengths beyond their neighbours (e.g. 0.1)")
    parser.add_argument("--tangential", type=int, default=0, metavar="N",
                        help="last, N in-surface passes that even out distorted elements "
                             "without changing the shape")
    parser.add_argument("--calibrate", action="store_true",
                        help="try smoothing plans and use the best; overrides -i / --lam "
                             "/ --length / --spikes / --tangential")
    parser.add_argument("--reference", type=Path, default=None, metavar="REF",
                        help="with --calibrate: the plan closest to this mesh (same "
                             "node ids) wins")
    parser.add_argument("--tolerance", type=float, default=None, metavar="D",
                        help="with --calibrate: how far a node that is not a spike may "
                             "move off the surface (default a tenth of the edge length)")
    args = parser.parse_args(argv)
    try:
        args.parts = _part_ids(args.parts)
    except ValueError:
        parser.error(f"-p/--parts expects part ids, got {' '.join(args.parts)!r}")
    if not args.parts:
        parser.error("-p/--parts needs at least one part id")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from HBMToolbox.Tools import calibrate_smoothing, smooth_surface

    if args.node is not None and args.angle is None:
        print("warning: -n/--node bounds its region by feature edges, so without "
              "-a/--angle it grows over the whole connected surface", file=sys.stderr)

    print(f"reading {args.model} …")
    deck = read(args.model)

    if args.calibrate:
        reference = read(args.reference) if args.reference is not None else None
        fit = calibrate_smoothing(deck, args.parts, angle=args.angle, reference=reference,
                                  tolerance=args.tolerance)
        print(fit.text())
        if fit.result is None:
            return 1
        report = smooth_surface(deck, args.parts, **fit.plan)
        print(report.text())
    elif args.node is not None or args.mu is not None:
        # a seed region or an explicit mu: the plain smoother, as before
        smoother = MeshSmoother(deck, parts=args.parts, angle=args.angle,
                                seed_node=args.node, verbose=True)
        if args.spikes is not None:
            print(f"put back {smoother.remove_spikes(args.spikes)} spike node(s)")
        try:
            smoother.run(iterations=args.iterations, lam=args.lam, mu=args.mu,
                         length=args.length if args.mu is None else None)
            if args.tangential:
                smoother.run(iterations=args.tangential, lam=args.lam, tangential=True)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for line in skip_lines(smoother.skipped):
            print(line)
    else:
        try:
            report = smooth_surface(deck, args.parts, angle=args.angle, spikes=args.spikes,
                                    length=args.length, iterations=args.iterations,
                                    tangential=args.tangential, lam=args.lam)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(report.text())

    if args.onlySmoothed:
        # a self-contained sub-deck of just the smoothed parts: their elements +
        # nodes (with the new coordinates) and the cards those need.
        out = deck.reduce(parts=args.parts)
        out.write(args.output, section_comments=True)
        print(f"wrote {args.output}: part(s) {args.parts} only — "
              f"{len(out.get_nodes())} node(s)")
    else:
        deck.write(args.output, section_comments=True)
        print(f"wrote {args.output} (full model)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
