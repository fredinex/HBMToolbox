#!/usr/bin/env python3
"""Generate the ``--enforceContacts`` example model/target pair (``model.k`` / ``target.k``).

The example is the smallest setup that exercises every ingredient the contact-aware
kriging morph needs -- an interface that anchors the morph, free nodes that are *not*
anchored, and a master surface those free nodes are driven into::

    z=4  +-----------+   <- driver skin (part 3), shares the flesh block's nodes:
    z=3  +-----------+      its top face and the top layer of the four sides.
         |           |         Those shared nodes are the kriging control points.
    z=2  |  flesh    |   <- part 1, the kriged block (3 hex layers), its lower
    z=1  +-----------+      part free of any control point
                              (gap)
    z=0  +===========+   <- bone (part 2), the fixed master block, wider in x/y
    z=-1 +===========+

``target.k`` is the same mesh with the flesh block and its skin translated down by 2.5
and the bone lifted by 0.5. So the driver skin ends at z=0.5..1.5, still clear of the
bone (whose top face is now z=0.5), while the flesh block's free underside would land
at z=-1.5 -- a full unit *inside* the bone. A ``*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE``
(slave part 1, master part 2) is what ``--enforceContacts`` must resolve: the block has
to compress and rest on the bone at z=0.5 instead of passing through it.

The bone moves on purpose: the morph has to be measured against the master surface
where the *target* puts it, not where it started.

Run::

    python examples/kriging_contact/make_model.py [OUTDIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

NX = NY = 4                       # elements per side of both blocks
DROP = 2.5                        # how far the target pulls the flesh block down
LIFT = 0.5                        # how far the target lifts the bone (the master)


def _grid(nid0: int, zs, x0, x1, y0, y1):
    """A structured node grid; returns ``(nodes {nid: xyz}, nid(i, j, k))``."""
    nodes = {}

    def nid(i, j, k):
        return nid0 + k * (NX + 1) * (NY + 1) + j * (NX + 1) + i

    for k, z in enumerate(zs):
        for j in range(NY + 1):
            for i in range(NX + 1):
                nodes[nid(i, j, k)] = (x0 + (x1 - x0) * i / NX,
                                       y0 + (y1 - y0) * j / NY, z)
    return nodes, nid


def _hexes(nid, nz: int, eid0: int, pid: int):
    """Hex elements filling ``nz`` layers of a ``_grid``."""
    els, eid = [], eid0
    for k in range(nz):
        for j in range(NY):
            for i in range(NX):
                els.append((eid, pid, [
                    nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                    nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1)]))
                eid += 1
    return els


def _skin(nid, top: int, eid0: int, pid: int):
    """Shell skin over the top face and the topmost layer of the four sides.

    Wrapping the sides as well keeps the control points off a single plane: a purely
    planar control set leaves the affine drift rank-deficient, and the min-norm solve
    then picks an arbitrary field normal to that plane.
    """
    els, eid = [], eid0
    for j in range(NY):
        for i in range(NX):
            els.append((eid, pid, [nid(i, j, top), nid(i + 1, j, top),
                                   nid(i + 1, j + 1, top), nid(i, j + 1, top)]))
            eid += 1
    lo = top - 1
    for i in range(NX):
        els.append((eid, pid, [nid(i, 0, lo), nid(i + 1, 0, lo),
                               nid(i + 1, 0, top), nid(i, 0, top)]))
        eid += 1
        els.append((eid, pid, [nid(i, NY, lo), nid(i + 1, NY, lo),
                               nid(i + 1, NY, top), nid(i, NY, top)]))
        eid += 1
    for j in range(NY):
        els.append((eid, pid, [nid(0, j, lo), nid(0, j + 1, lo),
                               nid(0, j + 1, top), nid(0, j, top)]))
        eid += 1
        els.append((eid, pid, [nid(NX, j, lo), nid(NX, j + 1, lo),
                               nid(NX, j + 1, top), nid(NX, j, top)]))
        eid += 1
    return els


FLESH_NODES, _fn = _grid(1000, [1.0, 2.0, 3.0, 4.0], 0, 4, 0, 4)
BONE_NODES, _bn = _grid(2000, [-1.0, 0.0], -1, 5, -1, 5)
SOLIDS = _hexes(_fn, 3, 1, 1) + _hexes(_bn, 1, 100, 2)
SHELLS = _skin(_fn, 3, 200, 3)


def _i8(v):
    return f"{int(v):>8d}"


def _i10(v):
    return f"{int(v):>10d}"


def _f16(v):
    return f"{float(v):>16.6f}"


def deck_text(nodes: dict) -> str:
    """The keyword deck for the given nodal coordinates (mesh/parts are fixed)."""
    lines = ["*KEYWORD", "$ kriging contact example -- see make_model.py", "*NODE"]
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
        "*SECTION_SHELL", _i10(2) + _i10(2), f"{1.0:>10.3f}" * 4,
        "*MAT_ELASTIC",
        _i10(1) + f"{1.0e-09:>10.3g}" + f"{1.0:>10.3f}" + f"{0.3:>10.3f}",
        "*PART", "flesh (kriged)", _i10(1) + _i10(1) + _i10(1),
        "*PART", "bone (contact master)", _i10(2) + _i10(1) + _i10(1),
        "*PART", "driver skin", _i10(3) + _i10(2) + _i10(1),
        "$ slave = part 1, master = part 2, both by part id (STYP/MTYP = 3)",
        "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
        _i10(1) + _i10(2) + _i10(3) + _i10(3), "", "",
        "*END", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)

    model = {**FLESH_NODES, **BONE_NODES}
    # the target drops the flesh block and lifts the bone (node ids >= 2000)
    target = {nid: (x, y, z - DROP) if nid < 2000 else (x, y, z + LIFT)
              for nid, (x, y, z) in model.items()}

    (out / "model.k").write_text(deck_text(model))
    (out / "target.k").write_text(deck_text(target))
    print(f"wrote {out / 'model.k'} and {out / 'target.k'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
