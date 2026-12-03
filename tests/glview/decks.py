"""Small decks written inline, and the one call that turns them into a model.

Inline rather than fixture files: every deck here is short enough to read
beside the assertion it serves, and a test that says what it draws is worth
more than one that names a file.
"""

from __future__ import annotations

from HBMToolbox.GlView import model as M


def deck_from(text: str) -> M.Model:
    """Parse *text* as a keyword deck and build its :class:`~.model.Model`."""
    from HBMToolbox import DynaParser

    return M.build(DynaParser.read_string(text), name="inline")


def nodes(*coords) -> str:
    """``*NODE`` lines for *coords*, numbered from 1."""
    lines = ["*NODE"]
    for n, (x, y, z) in enumerate(coords, start=1):
        lines.append(f"{n:8d}{x:16.7g}{y:16.7g}{z:16.7g}")
    return "\n".join(lines)


#: Two hexahedra sharing the face 5-6-7-8: ten quadrilaterals on the outside,
#: one in the middle that must not be drawn.
TWO_HEXES = f"""\
*KEYWORD
{nodes((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
       (0, 0, 2), (1, 0, 2), (1, 1, 2), (0, 1, 2))}
*PART
stack
       1       1       1
*ELEMENT_SOLID
       1       1       1       2       3       4       5       6       7       8
       2       1       5       6       7       8       9      10      11      12
*END
"""

#: The same two hexahedra, but in two parts. The face between them is now a
#: part boundary and belongs to both -- blanking either must expose the other.
TWO_HEXES_TWO_PARTS = TWO_HEXES.replace(
    """\
*PART
stack
       1       1       1
""",
    """\
*PART
lower
       1       1       1
*PART
upper
       2       1       1
""",
).replace(
    "       2       1       5       6       7       8       9      10      11      12",
    "       2       2       5       6       7       8       9      10      11      12",
)
