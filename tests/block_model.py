"""A small LS-DYNA deck tests share.

One 3x3x3 hex block (part 1) plus a detached 2x2 shell plate (part 2) -- big
enough to have an interior element, a surface and two parts, small enough to
build actors for in milliseconds.
"""

from __future__ import annotations


def deck_text(*, tree: bool = False, shift: float = 0.0) -> str:
    """The deck as keyword text (27 hexes in part 1, 4 quads in part 2).

    With ``tree=True`` it also carries a PRIMER tree: one dummy, part 1 as the
    root assembly and part 2 hinged to it, which is the smallest thing the tree
    window has something to show for. ``shift`` moves every node that far in x:
    another model with the same ids.
    """
    lines = ["*KEYWORD", "*NODE"]
    nid = {}
    n = 1
    for i in range(4):                                   # 4x4x4 nodes -> 27 hexes
        for j in range(4):
            for k in range(4):
                nid[(i, j, k)] = n
                lines.append(f"{n:8d}{i + shift:16.1f}{float(j):16.1f}{float(k):16.1f}")
                n += 1
    plate = {}
    for i in range(3):                                   # 3x3 nodes -> 4 quads
        for j in range(3):
            plate[(i, j)] = n
            lines.append(f"{n:8d}{i + shift:16.1f}{float(j):16.1f}{10.0:16.1f}")
            n += 1

    lines.append("*ELEMENT_SOLID")
    eid = 1
    for i in range(3):
        for j in range(3):
            for k in range(3):
                c = [nid[(i, j, k)], nid[(i + 1, j, k)], nid[(i + 1, j + 1, k)],
                     nid[(i, j + 1, k)], nid[(i, j, k + 1)], nid[(i + 1, j, k + 1)],
                     nid[(i + 1, j + 1, k + 1)], nid[(i, j + 1, k + 1)]]
                lines.append(f"{eid:8d}{1:8d}" + "".join(f"{v:8d}" for v in c))
                eid += 1

    lines.append("*ELEMENT_SHELL")
    eid = 100
    for i in range(2):
        for j in range(2):
            c = [plate[(i, j)], plate[(i + 1, j)], plate[(i + 1, j + 1)], plate[(i, j + 1)]]
            lines.append(f"{eid:8d}{2:8d}" + "".join(f"{v:8d}" for v in c))
            eid += 1

    lines += ["*PART", "block", f"{1:10d}{1:10d}{1:10d}",
              "*PART", "plate", f"{2:10d}{2:10d}{1:10d}",
              "*SECTION_SOLID", f"{1:10d}{1:10d}",
              "*SECTION_SHELL", f"{2:10d}{2:10d}",
              "*MAT_ELASTIC", f"{1:10d}{7.8e-9:10.3g}{210000.0:10.6g}{0.3:10.3g}",
              "*END"]
    if tree:
        lines += ["*DUMMY_START", f"{1:10d}Test dummy",
                  "*H_POINT", f"{0.0:10.1f}{0.0:10.1f}{0.0:10.1f}",
                  "*UNITS", f"{'te':>10}{'mm':>10}{'s':>10}",
                  # the block, with the plate hinged to it about node 1
                  "*ASSEMBLY", f"{1:10d}Block",
                  f"{0:10d}{1:10d}{1:10d}",
                  f"{1:10d}",
                  f"{2:10d}{0:10d}{1:10d}{123:10d}",
                  "*ASSEMBLY", f"{2:10d}Plate",
                  f"{0:10d}{1:10d}",
                  f"{2:10d}",
                  "*DUMMY_END"]
    return "\n".join(lines) + "\n"


def broken_deck_text() -> str:
    """The deck with two things for a model check to find: part 2 names a
    section that is not defined (9), and node 1 is pulled through the block,
    which turns solid 1 inside out."""
    text = deck_text()
    node = f"{1:8d}{0.0:16.1f}{0.0:16.1f}{0.0:16.1f}"
    part = f"{2:10d}{2:10d}{1:10d}"
    assert text.count(node) == 1 and text.count(part) == 1
    return (text.replace(node, f"{1:8d}{2.0:16.1f}{2.0:16.1f}{2.0:16.1f}")
                .replace(part, f"{2:10d}{9:10d}{1:10d}"))
