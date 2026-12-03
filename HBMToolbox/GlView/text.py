"""Numbers drawn without a font stack, for the one place that needs them.

A core-profile OpenGL has no text, and a legend's labels are not three fixed
glyphs the way the orientation triad's are -- they change with every range, so
there is no atlas an application can bake once and hand over. The choices were
to pull in a font stack, to make every application draw the numbers itself, or
to carry the fifteen glyphs a number is made of. This is the third.

**Eighteen glyphs, three by five pixels**, scaled up by whole numbers so the
edges stay square: digits, a point, a minus, a plus, an ``e`` for an exponent,
and a space -- and X, Y, Z for the triad. That is the whole alphabet of
``%.3f`` and of ``%.3g``, which are the two formats a fringe is labelled in,
and it is enough. Anything outside it is drawn as a space rather than as a
box, because a legend with a gap in it is better than one with a tofu in it.

It is numpy in and numpy out -- an RGBA array -- so what a label says can be
asserted in a test, and an application that would rather use its own font
still can (:meth:`.overlay.Legend.set_labels` takes any image).
"""

from __future__ import annotations

import numpy as np

#: The glyphs, as rows of a 3x5 grid. Written out rather than packed, because
#: the one thing anybody will ever do to this file is look at a digit and ask
#: whether it is the right shape.
_GLYPHS: dict[str, tuple[str, ...]] = {
    "0": ("###", "# #", "# #", "# #", "###"),
    "1": (" # ", "## ", " # ", " # ", "###"),
    "2": ("###", "  #", "###", "#  ", "###"),
    "3": ("###", "  #", "###", "  #", "###"),
    "4": ("# #", "# #", "###", "  #", "  #"),
    "5": ("###", "#  ", "###", "  #", "###"),
    "6": ("###", "#  ", "###", "# #", "###"),
    "7": ("###", "  #", "  #", "  #", "  #"),
    "8": ("###", "# #", "###", "# #", "###"),
    "9": ("###", "# #", "###", "  #", "###"),
    ".": ("   ", "   ", "   ", "   ", " # "),
    "-": ("   ", "   ", "###", "   ", "   "),
    "+": ("   ", " # ", "###", " # ", "   "),
    "e": ("   ", "###", "# #", "## ", " ##"),
    " ": ("   ", "   ", "   ", "   ", "   "),
    # The orientation triad's three letters (:func:`.axes.axis_labels`).
    "X": ("# #", "# #", " # ", "# #", "# #"),
    "Y": ("# #", "# #", " # ", " # ", " # "),
    "Z": ("###", "  #", " # ", "#  ", "###"),
}

#: The letters and marks a caption needs (a model's name, ``state 3/40``):
#: capitals only -- :func:`render` with ``alphabet=FULL`` draws lower case in
#: capitals -- on top of the numbers' glyphs. Kept apart from them so a legend's
#: labels keep the eighteen glyphs they have always had.
_LETTERS: dict[str, tuple[str, ...]] = {
    "A": (" # ", "# #", "###", "# #", "# #"),
    "B": ("## ", "# #", "## ", "# #", "## "),
    "C": (" ##", "#  ", "#  ", "#  ", " ##"),
    "D": ("## ", "# #", "# #", "# #", "## "),
    "E": ("###", "#  ", "## ", "#  ", "###"),
    "F": ("###", "#  ", "## ", "#  ", "#  "),
    "G": (" ##", "#  ", "# #", "# #", " ##"),
    "H": ("# #", "# #", "###", "# #", "# #"),
    "I": ("###", " # ", " # ", " # ", "###"),
    "J": ("  #", "  #", "  #", "# #", " # "),
    "K": ("# #", "# #", "## ", "# #", "# #"),
    "L": ("#  ", "#  ", "#  ", "#  ", "###"),
    "M": ("# #", "###", "###", "# #", "# #"),
    "N": ("## ", "# #", "# #", "# #", "# #"),
    "O": ("###", "# #", "# #", "# #", "###"),
    "P": ("###", "# #", "###", "#  ", "#  "),
    "Q": ("###", "# #", "# #", "###", "  #"),
    "R": ("## ", "# #", "## ", "# #", "# #"),
    "S": (" ##", "#  ", " # ", "  #", "## "),
    "T": ("###", " # ", " # ", " # ", " # "),
    "U": ("# #", "# #", "# #", "# #", "###"),
    "V": ("# #", "# #", "# #", "# #", " # "),
    "W": ("# #", "# #", "###", "###", "# #"),
    "_": ("   ", "   ", "   ", "   ", "###"),
    ":": ("   ", " # ", "   ", " # ", "   "),
    "/": ("  #", "  #", " # ", "#  ", "#  "),
    "(": (" ##", "#  ", "#  ", "#  ", " ##"),
    ")": ("## ", "  #", "  #", "  #", "## "),
    "=": ("   ", "###", "   ", "###", "   "),
    ",": ("   ", "   ", "   ", " # ", "#  "),
    "[": ("## ", "#  ", "#  ", "#  ", "## "),
    "]": (" ##", "  #", "  #", "  #", " ##"),
    "%": ("# #", "  #", " # ", "#  ", "# #"),
    "²": ("## ", " # ", "## ", "   ", "   "),
    "·": ("   ", "   ", " # ", "   ", "   "),
}

#: Lower case, in the same 3x5 grid: the body three or four rows high, the
#: ascenders the full five, and the letters that go below the line in another
#: font (g, j, p, q, y) drawn within it. A unit (``ms``, ``mm/ms²``, ``GPa``)
#: and a run's label read as they are written, not in capitals (user,
#: 2026-11-22). ``e`` is the numbers' own (an exponent's).
_LOWER: dict[str, tuple[str, ...]] = {
    "a": ("   ", " ##", "# #", "# #", " ##"),
    "b": ("#  ", "## ", "# #", "# #", "## "),
    "c": ("   ", " ##", "#  ", "#  ", " ##"),
    "d": ("  #", " ##", "# #", "# #", " ##"),
    "f": (" ##", "#  ", "## ", "#  ", "#  "),
    "g": (" ##", "# #", " ##", "  #", "## "),
    "h": ("#  ", "## ", "# #", "# #", "# #"),
    "i": (" # ", "   ", " # ", " # ", " # "),
    "j": ("  #", "   ", "  #", "# #", " # "),
    "k": ("#  ", "# #", "## ", "# #", "# #"),
    "l": ("## ", " # ", " # ", " # ", "###"),
    "m": ("   ", "## ", "###", "# #", "# #"),
    "n": ("   ", "## ", "# #", "# #", "# #"),
    "o": ("   ", " # ", "# #", "# #", " # "),
    "p": ("   ", "## ", "# #", "## ", "#  "),
    "q": ("   ", " ##", "# #", " ##", "  #"),
    "r": ("   ", "# #", "## ", "#  ", "#  "),
    "s": ("   ", " ##", "## ", "  #", "## "),
    "t": (" # ", "###", " # ", " # ", " ##"),
    "u": ("   ", "# #", "# #", "# #", " ##"),
    "v": ("   ", "# #", "# #", "# #", " # "),
    "w": ("   ", "# #", "# #", "###", "# #"),
    "x": ("   ", "# #", " # ", " # ", "# #"),
    "y": ("   ", "# #", " ##", "  #", "## "),
    "z": ("   ", "###", " ##", "#  ", "###"),
}
#: The alphabet of captions: the numbers' glyphs, the capitals, the lower case
#: and the marks a unit needs (``FULL``).
FULL: dict[str, tuple[str, ...]] = {**_GLYPHS, **_LETTERS, **_LOWER}

GLYPH_WIDTH = 3
GLYPH_HEIGHT = 5
#: Blank columns between glyphs, before scaling.
SPACING = 1

#: What a label is drawn in by default: an ink dark enough to
#: read on the white ground this renderer draws on.
INK = (53, 53, 53)


def measure(lines, scale: int = 2) -> tuple[int, int]:
    """``(height, width)`` in pixels of what :func:`render` would draw.

    >>> measure(["1.0"], scale=1)
    (5, 11)
    """
    lines = list(lines)
    if not lines:
        return (0, 0)
    longest = max(len(line) for line in lines)
    width = (longest * GLYPH_WIDTH + max(longest - 1, 0) * SPACING) * scale
    height = (len(lines) * GLYPH_HEIGHT + max(len(lines) - 1, 0)
              * (GLYPH_HEIGHT - 1)) * scale
    return (height, width)


def render(lines, *, scale: int = 2, colour=INK, align: str = "right",
           height: int | None = None, alphabet=None) -> np.ndarray:
    """``(h, w, 4)`` uint8 RGBA of *lines*, one line per row of the image.

    The lines are spread evenly down the image, which is what a legend's
    labels want: each one sits beside the height its value is at, and the
    first and last sit at the very top and the very bottom. *height* stretches
    that spread to a given number of pixels -- a bar's -- without stretching
    the glyphs, which would blur them. *alphabet* is the glyphs to draw with
    (default: the numbers'; :data:`FULL` adds the letters, upper and lower
    case, and the marks of a unit). A character the alphabet lacks is drawn
    as its capital where that is there, else as a space.

    >>> image = render(["0", "1"], scale=1)
    >>> image.shape[2], image.dtype
    (4, dtype('uint8'))
    >>> bool(image[..., 3].any())          # something was drawn
    True
    """
    lines = [str(line) for line in lines]
    glyphs = _GLYPHS if alphabet is None else alphabet
    if not lines:
        return np.zeros((0, 0, 4), np.uint8)
    block_h, width = measure(lines, scale)
    height = max(int(height or block_h), GLYPH_HEIGHT * scale)
    out = np.zeros((height, width, 4), np.uint8)
    glyph_h = GLYPH_HEIGHT * scale

    for n, line in enumerate(lines):
        # Evenly down the image, first at the top and last at the bottom.
        top = 0 if len(lines) == 1 else round(n * (height - glyph_h)
                                              / (len(lines) - 1))
        _draw_line(out, line, top, width, scale, colour, align, glyphs)
    return out


def _draw_line(out, line, top, width, scale, colour, align, glyphs) -> None:
    line_w = measure([line], scale)[1]
    left = {"right": width - line_w, "centre": (width - line_w) // 2}.get(align, 0)
    rgba = (*(int(c) for c in colour), 255)
    for index, character in enumerate(line):
        glyph = glyphs.get(character) or glyphs.get(character.upper(), glyphs[" "])
        x = left + index * (GLYPH_WIDTH + SPACING) * scale
        for row, pattern in enumerate(glyph):
            for column, pixel in enumerate(pattern):
                if pixel == " ":
                    continue
                y0 = top + row * scale
                x0 = x + column * scale
                out[y0:y0 + scale, x0:x0 + scale] = rgba


def labels(low: float, high: float, count: int = 6, fmt: str = "%.3f") -> list[str]:
    """*count* evenly spaced labels from *high* down to *low*.

    Top first, because that is the order they are drawn down the image and the
    order a vertical bar reads in -- the high end of a fringe is at the top.

    >>> labels(0.0, 1.0, 3)
    ['1.000', '0.500', '0.000']
    """
    if count < 2:
        return [fmt % high]
    return [fmt % (high - (high - low) * n / (count - 1)) for n in range(count)]
