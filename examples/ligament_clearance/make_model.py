#!/usr/bin/env python3
"""Generate the clearance-projection example model (``model.k``).

A ligament strand running over a domed bone, in the state a kriging morph leaves it:
the two bony insertions are placed correctly and the strand between them is routed
straight through the bone::

    z=1.2                  ____                     <- the bone's domed top, highest
                        _--    --_                     at mid-span
    z=0.4  ############################             <- ligament (part 1), solid hexes,
    z=0.0  ##########################|##                a flat slab from x=0 to x=10
           ------__               __-----          <- bone (part 2), flat at the ends,
    z=-6.0 ############################               so the insertions rest *on* it

The insertions (x=0 and x=10) are shared with two small shell pads (parts 3 and 4),
which is what makes them the *interface* -- the nodes a kriging morph is anchored on,
and the ones :class:`~HBMToolbox.Tools.ClearanceProjector` finds by itself and holds.

Two things the example is built to show:

* **the middle has to lift.** Between x=1 and x=9 the bone's top rises to z=1.2 while
  the ligament slab sits at z=0..0.4, so most of the strand is *inside* the bone.
* **the insertion must not.** At x=0 and x=10 the bone's top is exactly z=0, so the
  ligament rests on it -- as an insertion should. Demanding a clearance there would
  peel the ligament off the bone it attaches to, which is what
  ``--attachmentTransition`` exists to prevent. Run it without one to see the
  difference: the second row of nodes lifts off too.

Run::

    python examples/ligament_clearance/make_model.py [OUTDIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

NX = 20                  # ligament elements along the strand (x = 0 .. 10)
NY = 2                   # ligament elements across it (y = 0 .. 2)
LENGTH = 10.0
WIDTH = 2.0
THICK = 0.4              # ligament slab thickness (z = 0 .. 0.4)

NBX, NBY = 24, 6         # bone elements (x = -1 .. 11, y = -6 .. 8)
BONE_Y0, BONE_Y1 = -6.0, 8.0
BONE_Z0 = -6.0           # the bone's flat underside
DOME = 1.2               # how high the bone's top rises at mid-span
SPAN = 4.0               # half-width of the dome; it is flat beyond x = 5 +/- SPAN

LIG_NID, BONE_NID = 1000, 5000


def bone_top(x: float) -> float:
    """The bone's top surface: a dome over mid-span, flat (z=0) at the insertions."""
    t = (x - LENGTH / 2.0) / SPAN
    return DOME * (1.0 - t * t) if abs(t) < 1.0 else 0.0


def _ligament():
    """The ligament slab: nodes ``{nid: xyz}`` and an ``(i, j, k) -> nid`` lookup."""
    nodes = {}

    def nid(i, j, k):
        return LIG_NID + k * (NX + 1) * (NY + 1) + j * (NX + 1) + i

    for k, z in enumerate((0.0, THICK)):
        for j in range(NY + 1):
            for i in range(NX + 1):
                nodes[nid(i, j, k)] = (LENGTH * i / NX, WIDTH * j / NY, z)
    return nodes, nid


def _bone():
    """The bone block: a flat underside and the domed top of :func:`bone_top`.

    Deliberately much wider and deeper than the ligament: the projection moves a
    node the *shortest* way out, and on a thin obstacle that route can be sideways
    out of a flank rather than up over the ridge. A real bone is a large body, and
    the example has to be one too or it would demonstrate an artefact.
    """
    nodes = {}

    def nid(i, j, k):
        return BONE_NID + k * (NBX + 1) * (NBY + 1) + j * (NBX + 1) + i

    for j in range(NBY + 1):
        for i in range(NBX + 1):
            x = -1.0 + 12.0 * i / NBX
            y = BONE_Y0 + (BONE_Y1 - BONE_Y0) * j / NBY
            nodes[nid(i, j, 0)] = (x, y, BONE_Z0)
            nodes[nid(i, j, 1)] = (x, y, bone_top(x))
    return nodes, nid


def _hexes(nid, nx, ny, nz, eid0, pid):
    """Hex elements filling an ``nx * ny * nz`` block of a node lookup."""
    els, eid = [], eid0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                els.append((eid, pid, [
                    nid(i, j, k), nid(i + 1, j, k),
                    nid(i + 1, j + 1, k), nid(i, j + 1, k),
                    nid(i, j, k + 1), nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]))
                eid += 1
    return els


def _pads(nid, eid0):
    """Shell pads on the ligament's two end faces (parts 3 and 4).

    They share the end nodes, which is the whole point: a node used by the ligament
    *and* by another part is on the interface, so the projector picks the insertions
    up on its own -- the same rule a kriging morph uses to choose its control points.
    """
    els, eid = [], eid0
    for pid, i in ((3, 0), (4, NX)):
        for j in range(NY):
            els.append((eid, pid, [nid(i, j, 0), nid(i, j + 1, 0),
                                   nid(i, j + 1, 1), nid(i, j, 1)]))
            eid += 1
    return els


LIG_NODES, _ln = _ligament()
BONE_NODES, _bn = _bone()
SOLIDS = _hexes(_ln, NX, NY, 1, 1, 1) + _hexes(_bn, NBX, NBY, 1, 1000, 2)
SHELLS = _pads(_ln, 5000)


def _i8(v):
    return f"{int(v):>8d}"


def _i10(v):
    return f"{int(v):>10d}"


def _f16(v):
    return f"{float(v):>16.6f}"


def deck_text(nodes: dict) -> str:
    """The keyword deck for the given nodal coordinates (mesh and parts are fixed)."""
    lines = ["*KEYWORD", "$ ligament clearance example -- see make_model.py", "*NODE"]
    for nid in sorted(nodes):
        x, y, z = nodes[nid]
        lines.append(_i8(nid) + _f16(x) + _f16(y) + _f16(z))
    lines.append("*ELEMENT_SOLID")
    for eid, pid, conn in SOLIDS:
        lines.append(_i8(eid) + _i8(pid) + "".join(_i8(n) for n in conn))
    lines.append("*ELEMENT_SHELL")
    for eid, pid, conn in SHELLS:
        lines.append(_i8(eid) + _i8(pid) + "".join(_i8(n) for n in conn))
    lines += [
        "*SECTION_SOLID", _i10(1) + _i10(1),
        "*SECTION_SHELL", _i10(2) + _i10(2), f"{0.5:>10.3f}" * 4,
        "*MAT_ELASTIC",
        _i10(1) + f"{1.0e-09:>10.3g}" + f"{1.0:>10.3f}" + f"{0.3:>10.3f}",
        "*PART", "ligament (corrected)", _i10(1) + _i10(1) + _i10(1),
        "*PART", "bone (obstacle)", _i10(2) + _i10(1) + _i10(1),
        "*PART", "insertion pad, proximal", _i10(3) + _i10(2) + _i10(1),
        "*PART", "insertion pad, distal", _i10(4) + _i10(2) + _i10(1),
        "*END", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.k").write_text(deck_text({**LIG_NODES, **BONE_NODES}))
    print(f"wrote {out / 'model.k'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
