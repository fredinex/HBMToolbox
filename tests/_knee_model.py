"""A synthetic knee with anatomically plausible soft tissue (a test helper, not a test file).

Units mm. The leg lies along +X (femur at x < 0, tibia at x > 0), the knee axis is the
global Y axis through the origin, and knee flexion (positive Tibia angle) swings the
tibia towards +Z: **+Z is posterior, -Z anterior**. So the extensors (quadriceps,
patella, patellar tendon) lie on the convex side of a flexed knee, the hamstring on
the concave side -- unlike ``tests/_anatomy_model.py``, whose patellar tendon and rectus
lie on the flexor side.

Parts (id: title)::

    1  Femur          shaft + condyles + two origin bumps (anterior, posterior)
    2  Tibia          plateau + shaft + tuberosity (anterior) + a posterior bump
    3  Patella        in front of the condyles
    10 Quadriceps proximal tendon   tied to the femur's anterior bump
    11 Quadriceps                   the belly (fibres: part 30)
    12 Quadriceps tendon            tied to the patella's upper face
    13 Patellar tendon              patella's lower face -> tibial tuberosity (tied)
    20 Hamstring proximal tendon    tied to the femur's posterior bump
    21 Hamstring                    the belly (fibres: part 31)
    22 Hamstring distal tendon      tied to the tibia's posterior bump

Every part has nodes of its own, except that a muscle and its tendons share their
junction faces (node-coincident); every attachment to a bone is a
``*CONTACT_TIED_NODES_TO_SURFACE_ID`` from the tendon's end face (a node set) to the
bone part, with the two faces coincident.

The tree: Femur (1, root), Tibia (2) and Patella (3) each hinge on the femur about a
Y-parallel axis. The patella's pivot (``PATELLA_PIVOT``, 5 mm proximal of the knee
axis) makes the follower turn it by about 0.9 of the knee angle, its tendon turning less
than 7 degrees against either bone up to 90 degrees of flexion. (A pivot further back
or distal makes the follower's root jump to the other branch at 90 degrees -- the
tendon then turns ~100 degrees and inverts, as in ``tests/_anatomy_model.py``.)
"""

from __future__ import annotations

import math
from itertools import product

TITLES = {1: "Femur", 2: "Tibia", 3: "Patella",
          10: "Quadriceps proximal tendon", 11: "Quadriceps", 12: "Quadriceps tendon",
          13: "Patellar tendon",
          20: "Hamstring proximal tendon", 21: "Hamstring", 22: "Hamstring distal tendon",
          30: "Fibre quadriceps", 31: "Fibre hamstring"}

#: anatomy spec (the TOML as a dict)
SPEC = {"classify": {"bone": {"titles": ["^Femur$", "^Tibia$", "^Patella$"]},
                     "muscle": {"titles": ["^Quadriceps$", "^Hamstring$"]},
                     "tendon": {"titles": ["tendon$"]},
                     "fibre": {"titles": ["^Fibre"]}}}

#: the follower that places the patella
FOLLOWER = [{"assembly": "Patella", "keep_length": "Patellar tendon"}]

KNEE_AXIS = ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
PATELLA_PIVOT = (-5.0, 0.0, 0.0)

_AXIS_NODES = {990001: KNEE_AXIS[0], 990002: KNEE_AXIS[1],
               990003: (PATELLA_PIVOT[0], -1.0, PATELLA_PIVOT[2]),
               990004: (PATELLA_PIVOT[0], 1.0, PATELLA_PIVOT[2])}


def _box(x0, x1, y0, y1, z0, z1):
    return lambda u, v, w: (x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, z0 + (z1 - z0) * w)


def _loft(x0, x1, zc0, zc1, h0, h1, b0, b1, bulge_h=0.0, bulge_b=0.0):
    """Along x from ``x0`` to ``x1``: centre z ``zc``, half-thickness ``h`` (z) and
    half-width ``b`` (y), each linear, plus a sine bulge (zero at both ends)."""
    def f(u, v, w):
        s = math.sin(math.pi * u)
        h = h0 + (h1 - h0) * u + bulge_h * s
        b = b0 + (b1 - b0) * u + bulge_b * s
        zc = zc0 + (zc1 - zc0) * u
        return x0 + (x1 - x0) * u, -b + 2 * b * v, zc - h + 2 * h * w
    return f


#: pid: (group, (nu, nv, nw), map). Parts of one group share coincident nodes.
_PARTS = {
    # bones
    1: [("femur", (8, 2, 2), _box(-250, -25, -12, 12, -12, 12)),
        ("femur", (2, 3, 3), _box(-25, -3, -30, 30, -25, 25)),
        ("femur", (1, 2, 2), _box(-275, -260, -10, 10, -46, -12)),
        ("femur", (1, 2, 2), _box(-245, -230, -10, 10, 12, 46))],
    2: [("tibia", (2, 3, 3), _box(3, 25, -30, 30, -25, 25)),
        ("tibia", (8, 2, 2), _box(25, 250, -12, 12, -12, 12)),
        ("tibia", (1, 2, 2), _box(45, 60, -12, 12, -33, -12)),
        ("tibia", (1, 2, 2), _box(50, 65, -10, 10, 12, 46))],
    3: [("patella", (3, 3, 2), _box(-45, -10, -20, 20, -45, -30))],
    # quadriceps unit: proximal tendon - belly - quadriceps tendon (on the patella)
    10: [("quad", (3, 2, 2), _loft(-260, -230, -38, -38, 4, 4, 10, 10))],
    11: [("quad", (12, 2, 2), _loft(-230, -80, -38, -38, 4, 4, 10, 10, bulge_h=8, bulge_b=6))],
    12: [("quad", (4, 2, 2), _loft(-80, -45, -38, -38, 4, 4, 10, 10))],
    # patellar tendon: patella's lower face to the tuberosity's proximal face
    13: [("ptendon", (8, 2, 2), _loft(-10, 45, -38, -29, 4, 4, 10, 10))],
    # hamstring unit, posterior
    20: [("ham", (2, 2, 2), _loft(-230, -200, 29, 38, 4, 4, 8, 8))],
    21: [("ham", (12, 2, 2), _loft(-200, -40, 38, 38, 4, 4, 8, 8, bulge_h=8, bulge_b=5))],
    22: [("ham", (8, 2, 2), _loft(-40, 50, 38, 29, 4, 4, 8, 8))],
}

#: tied contacts: (title, cid, tendon part, end (0: u = 0, 1: u = 1), bone part)
_TIES = [("tie quadriceps to femur", 1, 10, 0, 1),
         ("tie quadriceps tendon to patella", 2, 12, 1, 3),
         ("tie patellar tendon to patella", 3, 13, 0, 3),
         ("tie patellar tendon to tibia", 4, 13, 1, 2),
         ("tie hamstring to femur", 5, 20, 0, 1),
         ("tie hamstring to tibia", 6, 22, 1, 2)]


def _set(keyword: str, sid: int, ids) -> str:
    ids = list(ids)
    rows = ["".join(f"{v:10d}" for v in ids[s:s + 8]) for s in range(0, len(ids), 8)]
    return f"*{keyword}\n{sid:10d}\n" + "\n".join(rows) + "\n"


class _Mesh:
    def __init__(self) -> None:
        self.xyz: dict[int, tuple[float, float, float]] = {}
        self.key: dict[tuple, int] = {}
        self.elems: list[tuple[int, int, list[int]]] = []
        self.ends: dict[tuple[int, int], list[int]] = {}       # (pid, 0/1) -> node ids
        self.lines: dict[int, list[int]] = {}                 # pid -> nodes along the top
        self.part_elems: dict[int, list[int]] = {}

    def node(self, group: str, p) -> int:
        k = (group, *(round(c, 6) for c in p))
        if k not in self.key:
            nid = len(self.xyz) + 1
            self.key[k] = nid
            self.xyz[nid] = p
        return self.key[k]

    def block(self, pid: int, group: str, n, f) -> None:
        nu, nv, nw = n
        ids = {}
        for i, j, k in product(range(nu + 1), range(nv + 1), range(nw + 1)):
            ids[i, j, k] = self.node(group, f(i / nu, j / nv, k / nw))
        for i, j, k in product(range(nu), range(nv), range(nw)):
            conn = [ids[i, j, k], ids[i + 1, j, k], ids[i + 1, j + 1, k], ids[i, j + 1, k],
                    ids[i, j, k + 1], ids[i + 1, j, k + 1], ids[i + 1, j + 1, k + 1],
                    ids[i, j + 1, k + 1]]
            eid = len(self.elems) + 1
            self.elems.append((eid, pid, conn))
            self.part_elems.setdefault(pid, []).append(eid)
        for end, i in ((0, 0), (1, nu)):
            self.ends[pid, end] = sorted({ids[i, j, k] for j in range(nv + 1)
                                          for k in range(nw + 1)})
        # the surface line the fibres run on: mid-width, on the face away from the bone
        kk = nw if group == "ham" else 0
        self.lines[pid] = [ids[i, nv // 2, kk] for i in range(nu + 1)]


def mesh() -> _Mesh:
    m = _Mesh()
    for pid, blocks in _PARTS.items():
        for group, n, f in blocks:
            m.block(pid, group, n, f)
    return m


def build_model() -> str:
    """The deck text (nodes, hexes, fibres, parts, tied contacts, the axis nodes)."""
    m = mesh()
    nodes = dict(m.xyz)
    nodes.update(_AXIS_NODES)
    discrete = []
    for fid, belly in ((30, 11), (31, 21)):
        line = m.lines[belly]
        for a, b in zip(line, line[1:], strict=False):
            discrete.append(f"{len(discrete) + 1:8d}{fid:8d}{a:8d}{b:8d}")
    text = ["*KEYWORD", "*NODE"]
    text += [f"{n:8d}{x:16.6f}{y:16.6f}{z:16.6f}" for n, (x, y, z) in sorted(nodes.items())]
    text.append("*ELEMENT_SOLID")
    text += [f"{e:8d}{p:8d}" + "".join(f"{n:8d}" for n in c) for e, p, c in m.elems]
    text.append("*ELEMENT_DISCRETE")
    text += discrete
    out = "\n".join(text) + "\n"
    out += "".join(f"*PART\n{t}\n{pid:10d}{2 if pid >= 30 else 1:10d}{1:10d}\n"
                   for pid, t in TITLES.items())
    out += ("*SECTION_SOLID\n         1         1\n*SECTION_DISCRETE\n         2         0\n"
            "*MAT_ELASTIC\n         1   1.0e-9  1000.0       0.3\n")
    for title, cid, pid, end, bone in _TIES:
        sid = 100 + cid
        out += _set("SET_NODE_LIST", sid, m.ends[pid, end])
        out += (f"*CONTACT_TIED_NODES_TO_SURFACE_ID\n{cid:10d}{title}\n"
                f"{sid:10d}{bone:10d}{4:10d}{3:10d}\n")
    return out + "*END\n"


def tree_text() -> str:
    """The PRIMER tree (the text of a separate tree file)."""
    from tests.test_positioning_tree import _assembly
    return ("*DUMMY_START\n         1Knee\n*H_POINT\n" + f"{0.0:10.1f}" * 3 + "\n"
            + _assembly(1, "Femur", parts=(1,),
                        children=((2, 0, 990001, -2, 990002), (3, 0, 990003, -2, 990004)))
            + _assembly(2, "Tibia", parts=(2,))
            + _assembly(3, "Patella", parts=(3,))
            + "*DUMMY_END\n")
