"""A synthetic leg for the anatomy discovery tests (a test helper, not a test file).

Everything lies on a lattice of unit cubes, node id ``1 + i + 100 j + 10000 k``, so
blocks that touch share nodes by construction. The leg axis is X.

Parts (id: title)::

    1  Femur cortical      2  Femur trabecular     (one bone: they share nodes)
    3  Tibia cortical      4  Tibia trabecular     (one bone)
    10 Rectus femoris      11 Vastus lateralis     two heads ...
    12 Quadriceps tendon                           ... on one shared tendon
    13 Patellar tendon                             at the far end of the rectus
    14 Soleus              a lone muscle: no tendon, no attachment
    15 Biceps tendon       shares nodes with the tibia (no contact)
    16 Biceps              the muscle of that tendon
    20 Collateral ligament tied to both bones
    30 Fibre rectus        discrete elements on the rectus (+ one stray element)
    31 Fibre vastus        discrete elements on the vastus
    40 Skin patch          unclassified, shares nodes with the rectus
    41 Foam                unclassified, far away

Tied contacts (``_ID`` cards titled as below)::

    tie quad tendon to femur   node set 101 -> part 1
    tie patellar tendon        node set 102 -> part set 201 (parts 3, 4)
    tie ligament to femur      node set 103 -> part 1
    tie ligament to tibia      node set 104 -> part 3
    tie unresolvable           SURFATYP 5 (all) -> part 1 (cannot be resolved)

``build_model(patella=True)`` adds the knee for the bone-positioning tests: part 5,
*Patella* (a bone floating above the patellar tendon), tied to the tendon's x = 15
plane (node set 105), and four axis nodes 95001-95004 (see ``KNEE_NODES``). The
tendon's attachments are then the patella (x = 15) and the tibia (x = 16).
The patella model also takes the knee-crossing soft tissue of the soft-tissue tests:
the rectus ends at x = 13 and is tied to the patella (node set 106, so the patellar
tendon is a tendon-only unit between patella and tibia), and a *Hamstring* (part 6) with
a proximal tendon (7, tied to the femur at x = 3, set 107) and a distal one (8, tied to
the tibia at x = 17, set 108) runs along y = 4..5, z = 2..3 past the knee axis
(fibres: part 32). ``TREE_TEXT`` is the matching PRIMER tree (a separate file's text).

``build_model(shared=True)`` adds (with the patella) a *Gracilis tendon* (part 9) that
shares its end planes with the femur (x = 6) and the tibia (x = 8) and so crosses the knee
without a contact. ``build_model(pair=True)`` adds two tendons far from the bones, *Alpha
tendon* (50, above the femur) and *Beta tendon* (51, above the tibia), and ONE tied
contact (node set 110, their y = 10 planes) to a part set (202) of both bones.
"""

from __future__ import annotations

from itertools import product

TITLES = {1: "Femur cortical", 2: "Femur trabecular", 3: "Tibia cortical",
          4: "Tibia trabecular", 10: "Rectus femoris", 11: "Vastus lateralis",
          12: "Quadriceps tendon", 13: "Patellar tendon", 14: "Soleus",
          15: "Biceps tendon", 16: "Biceps", 20: "Collateral ligament",
          30: "Fibre rectus", 31: "Fibre vastus", 40: "Skin patch", 41: "Foam"}

#: (x cells, y cells, z cells) of each solid part.
BLOCKS = {1: (range(0, 6), range(0, 1), range(0, 2)),
          2: (range(0, 6), range(1, 2), range(0, 1)),
          3: (range(8, 13), range(0, 1), range(0, 2)),
          4: (range(8, 13), range(1, 2), range(0, 1)),
          10: (range(6, 14), range(0, 1), range(3, 4)),
          11: (range(6, 10), range(2, 3), range(3, 4)),
          12: (range(4, 6), range(0, 3), range(3, 4)),
          13: (range(14, 16), range(0, 1), range(3, 4)),
          14: (range(40, 44), range(0, 1), range(3, 4)),
          15: (range(13, 15), range(0, 1), range(0, 2)),
          16: (range(15, 20), range(0, 1), range(0, 2)),
          20: (range(6, 8), range(6, 7), range(0, 1)),
          40: (range(8, 10), range(0, 1), range(4, 5)),
          41: (range(50, 52), range(0, 1), range(0, 1))}


#: Free nodes carrying the knee axes (patella=True): node_a/node_b of the two hinges.
KNEE_NODES = {95001: (7.0, 0.0, 1.0), 95002: (7.0, 1.0, 1.0),     # tibia: axis -Y at x=7
              95003: (6.0, 0.0, 2.0), 95004: (6.0, 1.0, 2.0)}     # patella: parallel, at x=6
PATELLA_BLOCK = (range(14, 16), range(0, 1), range(5, 6))
#: What ``patella=True`` adds or changes: the hamstring and its tendons, a shorter rectus.
HAMSTRING_BLOCKS = {6: (range(5, 15), range(4, 5), range(2, 3)),
                    7: (range(3, 5), range(4, 5), range(2, 3)),
                    8: (range(15, 17), range(4, 5), range(2, 3))}
HAMSTRING_TITLES = {6: "Hamstring", 7: "Proximal hamstring tendon",
                    8: "Distal hamstring tendon", 32: "Fibre hamstring"}


SHARED_BLOCKS = {9: (range(6, 8), range(0, 1), range(0, 2))}
PAIR_BLOCKS = {50: (range(2, 3), range(10, 11), range(0, 1)),
               51: (range(10, 11), range(10, 11), range(0, 1))}


def nid(i: int, j: int, k: int) -> int:
    return 1 + i + 100 * j + 10000 * k


def _hex(i: int, j: int, k: int) -> list[int]:
    return [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
            nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
            nid(i, j + 1, k + 1)]


def plane_nodes(part: int, axis: int, index: int) -> list[int]:
    """Node ids of the lattice plane ``index`` (``axis`` 0/1/2) of a block part."""
    xs, ys, zs = {**BLOCKS, **HAMSTRING_BLOCKS, **SHARED_BLOCKS, **PAIR_BLOCKS}[part]
    ranges = [list(xs), list(ys), list(zs)]
    ranges = [[*r, r[-1] + 1] for r in ranges]
    ranges[axis] = [index]
    return sorted(nid(i, j, k) for i, j, k in product(*ranges))


def _set(keyword: str, sid: int, ids) -> str:
    ids = list(ids)
    rows = ["".join(f"{v:10d}" for v in ids[s:s + 8]) for s in range(0, len(ids), 8)]
    return f"*{keyword}\n{sid:10d}\n" + "\n".join(rows) + "\n"


def _tie(title: str, cid: int, surfa: int, surfb: int, surfatyp: int, surfbtyp: int) -> str:
    return (f"*CONTACT_TIED_NODES_TO_SURFACE_ID\n{cid:10d}{title}\n"
            f"{surfa:10d}{surfb:10d}{surfatyp:10d}{surfbtyp:10d}\n")


def build_model(*, contacts: bool = True, patella: bool = False, shared: bool = False,
                pair: bool = False) -> str:
    """The deck text. ``contacts=False`` leaves the tied contacts out; ``patella=True``
    adds the knee (part 5 and the axis nodes)."""
    nodes: set[int] = set()
    elems: list[str] = []
    eid = 0
    blocks = dict(BLOCKS)
    titles = dict(TITLES)
    if patella:
        blocks[5] = PATELLA_BLOCK
        titles[5] = "Patella"
        blocks[10] = (range(6, 13), range(0, 1), range(3, 4))
        blocks.update(HAMSTRING_BLOCKS)
        titles.update(HAMSTRING_TITLES)
    if shared:
        blocks.update(SHARED_BLOCKS)
        titles[9] = "Gracilis tendon"
    if pair:
        blocks.update(PAIR_BLOCKS)
        titles.update({50: "Alpha tendon", 51: "Beta tendon"})
    for pid, (xs, ys, zs) in blocks.items():
        for i, j, k in product(xs, ys, zs):
            eid += 1
            conn = _hex(i, j, k)
            nodes.update(conn)
            elems.append(f"{eid:8d}{pid:8d}" + "".join(f"{n:8d}" for n in conn))
    # discrete elements on the muscle surface (top, z = 4) and a stray one
    discrete = []
    eid_d = 0

    def line(pid: int, a: int, b: int) -> None:
        nonlocal eid_d
        eid_d += 1
        discrete.append(f"{eid_d:8d}{pid:8d}{a:8d}{b:8d}")

    for i in range(6, 13 if patella else 14):
        line(30, nid(i, 0, 4), nid(i + 1, 0, 4))
    if patella:
        for i in range(5, 15):
            line(32, nid(i, 4, 3), nid(i + 1, 4, 3))
    for i in range(6, 10):
        line(31, nid(i, 2, 4), nid(i + 1, 2, 4))
    nodes.update({90001, 90002})
    if patella:
        nodes.update(KNEE_NODES)
    line(30, 90001, 90002)                                   # on no muscle

    def xyz(n: int) -> tuple[float, float, float]:
        n -= 1
        return float(n % 100), float((n // 100) % 100), float(n // 10000)

    node_lines = []
    for n in sorted(nodes):
        x, y, z = KNEE_NODES[n] if n in KNEE_NODES else \
            ((100.0, 100.0, 100.0) if n >= 90001 else xyz(n))
        node_lines.append(f"{n:8d}{x:16.6f}{y:16.6f}{z:16.6f}")
    parts = "".join(f"*PART\n{t}\n{pid:10d}{2 if pid in (30, 31, 32) else 1:10d}{1:10d}\n"
                    for pid, t in titles.items())
    text = ("*KEYWORD\n*NODE\n" + "\n".join(node_lines)
            + "\n*ELEMENT_SOLID\n" + "\n".join(elems)
            + "\n*ELEMENT_DISCRETE\n" + "\n".join(discrete) + "\n"
            + parts
            + "*SECTION_SOLID\n         1         1\n"
            + "*SECTION_DISCRETE\n         2         0\n"
            + "*MAT_ELASTIC\n         1   1.0e-9  1000.0       0.3\n")
    if contacts:
        text += _set("SET_NODE_LIST", 101, plane_nodes(12, 0, 4))
        text += _set("SET_NODE_LIST", 102, plane_nodes(13, 0, 16))
        text += _set("SET_NODE_LIST", 103, plane_nodes(20, 0, 6))
        text += _set("SET_NODE_LIST", 104, plane_nodes(20, 0, 8))
        text += _set("SET_PART_LIST", 201, [3, 4])
        text += _tie("tie quad tendon to femur", 1, 101, 1, 4, 3)
        text += _tie("tie patellar tendon", 2, 102, 201, 4, 2)
        text += _tie("tie ligament to femur", 3, 103, 1, 4, 3)
        text += _tie("tie ligament to tibia", 4, 104, 3, 4, 3)
        text += _tie("tie unresolvable", 5, 1, 1, 5, 3)
        if patella:
            text += _set("SET_NODE_LIST", 105, plane_nodes(13, 0, 15))
            text += _tie("tie patellar tendon to patella", 6, 105, 5, 4, 3)
            text += _set("SET_NODE_LIST", 106, plane_nodes(10, 0, 13))
            text += _tie("tie rectus to patella", 7, 106, 5, 4, 3)
            text += _set("SET_NODE_LIST", 107, plane_nodes(7, 0, 3))
            text += _tie("tie hamstring to femur", 8, 107, 1, 4, 3)
            text += _set("SET_NODE_LIST", 108, plane_nodes(8, 0, 17))
            text += _tie("tie hamstring to tibia", 9, 108, 3, 4, 3)
    if pair and contacts:
        text += _set("SET_NODE_LIST", 110, plane_nodes(50, 1, 10) + plane_nodes(51, 1, 10))
        text += _set("SET_PART_LIST", 202, [1, 3])
        text += _tie("tie both tendons", 10, 110, 202, 4, 2)
    return text + "*END\n"


#: A spec dictionary (the TOML of the same content) for the synthetic leg.
SPEC = {"classify": {"bone": {"titles": ["^Femur", "^Tibia"]},
                     "muscle": {"ids": ["10-11", 14, 16]},
                     "tendon": {"titles": ["tendon$"]},
                     "ligament": {"titles": ["ligament"]},
                     "fibre": {"titles": ["^Fibre"]}},
        # the ties of this lattice leg bridge gaps of 1 to 3 cells (schematic, not
        # coincident faces): accept them (tests/_knee_model.py has coincident ones)
        "attachments": {"max_distance": 10.0}}


#: The spec of the leg with the patella: ``SPEC`` plus the patella as a bone.
SPEC_PATELLA = {"classify": {**SPEC["classify"],
                             "muscle": {"ids": ["10-11", 14, 16, 6]},
                             "bone": {"titles": ["^Femur", "^Tibia", "^Patella$"]}},
                "attachments": dict(SPEC["attachments"])}


def tree_text(*, patella_pivot: tuple[int, int] = (95003, 95004)) -> str:
    """A PRIMER tree for the knee (the text of a separate tree file).

    Femur (1, root) carries parts 1 and 2; Tibia (2) hinges on the Femur about the
    axis 95001 -> 95002 (-Y through (7, 0, 1)); Patella (3, part 5) hinges on the
    Femur about the parallel axis through (6, 0, 2).
    """
    from tests.test_positioning_tree import _assembly

    a, b = patella_pivot
    return ("*DUMMY_START\n         1Leg\n*H_POINT\n" + f"{0.0:10.1f}" * 3 + "\n"
            + _assembly(1, "Femur", parts=(1, 2),
                        children=((2, 0, 95001, -2, 95002), (3, 0, a, -2, b)))
            + _assembly(2, "Tibia", parts=(3, 4))
            + _assembly(3, "Patella", parts=(5,))
            + "*DUMMY_END\n")
