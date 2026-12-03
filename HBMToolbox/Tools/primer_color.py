"""HBMToolbox.Tools.primer_color -- Oasys PRIMER part-colour code <-> RGB.

PRIMER (and LS-PrePost) store a part's display colour in a ``$PR_PART_COL``
comment written next to each ``*PART`` (see
:func:`HBMToolbox.DynaParser.keywords.part.extract_part_colors`). The colour is a
bitwise-encoded 32-bit integer in hexadecimal, e.g. ``7b3cd560``. Its bit fields
are (bit numbers per PRIMER's manual, "Saving PART colours to keyword files"):

    ====== ============ =================================================
    bits   field        meaning
    ====== ============ =================================================
    31     sign         if set, the indexed bits take a special meaning
                        (colour by model / include / part / section / ...
                        label) -- i.e. not an explicit RGB colour
    30-27  alpha        transparency, 0 (transparent) .. 15 (opaque)
    26-23  blue         0 .. 15
    22-19  green        0 .. 15
    18-15  red          0 .. 15
    14-11  brightness   0 .. 15 (unused by PRIMER; constant, written as 10)
    10-7   shininess    0 .. 15 (unused by PRIMER; constant, written as 10)
    6-5    mode         0 wireframe, 1 hidden, 2 shaded, 3 current
    4      fixed        item carries a "fixed" colour
    3-0    indexed      indexed basic colour 0 .. 15 (special if sign set)
    ====== ============ =================================================

A non-zero RGB field supersedes the indexed colour. PRIMER keeps only the top
four bits of each 8-bit channel (it "divides by 16 and truncates"), so the RGB is
4-bit quantised: encoding an 8-bit channel keeps its high nibble and decoding a
nibble ``n`` gives ``n * 16``. Re-encoding a code is therefore exact, but a round
trip of an arbitrary 8-bit RGB drops the low four bits of each channel (e.g.
``156 -> 9 -> 144``); this is PRIMER's documented behaviour.

Typical use::

    from HBMToolbox.Tools import PrimerColor, primer_color_to_rgb, rgb_to_primer_color

    primer_color_to_rgb("7b3cd560")        # -> (144, 112, 96)
    rgb_to_primer_color(156, 127, 98)      # -> '7b3cd560'
    PrimerColor.from_code("f8005564")      # the default part-colour scheme
    colour_parts(deck, [1001, 1002], "grey")   # sets their $PR_PART_COL
"""

from __future__ import annotations

from dataclasses import dataclass, replace

#: Display modes (bits 5-6).
MODE_WIREFRAME, MODE_HIDDEN, MODE_SHADED, MODE_CURRENT = 0, 1, 2, 3

#: The constant value PRIMER writes for the unused brightness/shininess fields.
_CONSTANT_LEVEL = 10


def _parse(code: str | int) -> int:
    """A ``$PR_PART_COL`` token (hex string, optional ``0x``) or int -> uint32."""
    if isinstance(code, str):
        code = int(code.strip(), 16)
    return int(code) & 0xFFFFFFFF


def _to_nibble(value: int) -> int:
    """An 8-bit channel (0-255) to its 4-bit PRIMER nibble (divide by 16, trunc)."""
    return max(0, min(255, int(value))) >> 4


@dataclass(frozen=True)
class PrimerColor:
    """A decoded PRIMER part colour. All fields are the raw 4-bit (0-15) values
    except ``mode`` (0-3), ``fixed`` and ``sign`` (booleans). Build one from a code
    with :meth:`from_code`, from an RGB triple with :meth:`from_rgb`, and get the
    code back with :meth:`to_code`."""

    red: int = 0
    green: int = 0
    blue: int = 0
    alpha: int = 15
    brightness: int = _CONSTANT_LEVEL
    shininess: int = _CONSTANT_LEVEL
    mode: int = MODE_CURRENT
    fixed: bool = False
    indexed: int = 0
    sign: bool = False

    def __post_init__(self) -> None:
        for name in ("red", "green", "blue", "alpha", "brightness",
                     "shininess", "indexed"):
            v = getattr(self, name)
            if not 0 <= v <= 15:
                raise ValueError(f"{name} must be in 0..15 (got {v})")
        if not MODE_WIREFRAME <= self.mode <= MODE_CURRENT:
            raise ValueError(f"mode must be in 0..3 (got {self.mode})")

    @classmethod
    def from_code(cls, code: str | int) -> PrimerColor:
        """Decode a ``$PR_PART_COL`` colour code (hex string or integer)."""
        v = _parse(code)
        nib = lambda shift: (v >> shift) & 0xF                # noqa: E731
        return cls(
            indexed=nib(0),
            fixed=bool((v >> 4) & 1),
            mode=(v >> 5) & 0b11,
            shininess=nib(7),
            brightness=nib(11),
            red=nib(15),
            green=nib(19),
            blue=nib(23),
            alpha=nib(27),
            sign=bool((v >> 31) & 1),
        )

    @classmethod
    def from_rgb(cls, r: int, g: int, b: int, *, alpha: int = 255,
                 mode: int = MODE_CURRENT) -> PrimerColor:
        """Build an explicit-RGB colour from 8-bit channels (0-255, 4-bit quantised).

        ``alpha`` is also 8-bit (255 = opaque). ``brightness``/``shininess`` get
        PRIMER's constant level and the sign/indexed/fixed bits stay clear, matching
        a user-set colour written by PRIMER."""
        return cls(red=_to_nibble(r), green=_to_nibble(g), blue=_to_nibble(b),
                   alpha=_to_nibble(alpha), mode=mode)

    def to_int(self) -> int:
        """The 32-bit integer encoding of this colour."""
        return ((self.indexed & 0xF)
                | (int(self.fixed) & 1) << 4
                | (self.mode & 0b11) << 5
                | (self.shininess & 0xF) << 7
                | (self.brightness & 0xF) << 11
                | (self.red & 0xF) << 15
                | (self.green & 0xF) << 19
                | (self.blue & 0xF) << 23
                | (self.alpha & 0xF) << 27
                | (int(self.sign) & 1) << 31)

    def to_code(self) -> str:
        """The 8-digit lowercase hexadecimal ``$PR_PART_COL`` token."""
        return f"{self.to_int():08x}"

    @property
    def has_explicit_rgb(self) -> bool:
        """True if this code carries an explicit RGB colour (sign clear and at least
        one RGB nibble non-zero); otherwise it is an indexed/by-label colour."""
        return not self.sign and bool(self.red or self.green or self.blue)

    @property
    def rgb(self) -> tuple[int, int, int]:
        """The 8-bit ``(r, g, b)`` triple (each nibble expanded by ``* 16``)."""
        return (self.red * 16, self.green * 16, self.blue * 16)

    @property
    def rgba(self) -> tuple[int, int, int, int]:
        """The 8-bit ``(r, g, b, a)`` tuple."""
        return (*self.rgb, self.alpha * 16)


def primer_color_to_rgb(code: str | int) -> tuple[int, int, int]:
    """A ``$PR_PART_COL`` colour code to an 8-bit ``(r, g, b)`` triple.

    Raises :class:`ValueError` if the code carries no explicit RGB colour (an
    indexed or colour-by-label code); check :attr:`PrimerColor.has_explicit_rgb`
    first, or use :meth:`PrimerColor.from_code` for the full decode.
    """
    colour = PrimerColor.from_code(code)
    if not colour.has_explicit_rgb:
        raise ValueError(
            f"colour code {colour.to_code()!r} has no explicit RGB "
            "(indexed or colour-by-label); inspect PrimerColor.from_code(...) instead")
    return colour.rgb


def rgb_to_primer_color(r: int, g: int, b: int, *, alpha: int = 255) -> str:
    """An 8-bit ``(r, g, b)`` colour (plus optional 8-bit ``alpha``) to a
    ``$PR_PART_COL`` colour-code token. The low four bits of each channel are
    dropped (PRIMER stores 4-bit colour)."""
    return PrimerColor.from_rgb(r, g, b, alpha=alpha).to_code()


def primer_transparency(code: str | int | None) -> float:
    """How transparent a ``$PR_PART_COL`` code draws its part, per cent:
    its alpha field turned round (15, opaque: 0 %; 0: 100 %). No code is 0.

    >>> primer_transparency("7b3cd560"), round(primer_transparency("3b3cd560"))
    (0.0, 53)
    """
    if code is None:
        return 0.0
    return (15 - PrimerColor.from_code(code).alpha) / 15 * 100


def with_primer_transparency(code: str | int, percent: float) -> str:
    """``code`` with its alpha set for ``percent`` (0..100) transparency --
    the nearest of PRIMER's 16 levels -- and every other field as it was, an
    indexed or by-label code too.

    >>> with_primer_transparency("7b3cd560", 50)
    '433cd560'
    >>> round(primer_transparency(with_primer_transparency("7b3cd560", 30)), -1)
    30.0
    """
    alpha = round((1 - max(0.0, min(float(percent), 100.0)) / 100) * 15)
    return replace(PrimerColor.from_code(code), alpha=alpha).to_code()


#: Colour names :func:`parse_colour` takes (8-bit RGB); anything else is spelt
#: as ``#rrggbb`` or an ``(r, g, b)`` triple.
COLOUR_NAMES = {
    "black": (0, 0, 0), "white": (255, 255, 255),
    "grey": (128, 128, 128), "gray": (128, 128, 128),
    "lightgrey": (192, 192, 192), "lightgray": (192, 192, 192),
    "darkgrey": (64, 64, 64), "darkgray": (64, 64, 64),
    "red": (255, 0, 0), "green": (0, 160, 0), "blue": (0, 0, 255),
    "yellow": (255, 255, 0), "orange": (255, 128, 0), "cyan": (0, 255, 255),
    "magenta": (255, 0, 255), "purple": (128, 0, 128), "brown": (144, 80, 32),
    "pink": (255, 176, 192), "bone": (192, 192, 192), "skin": (224, 208, 176),
    "muscle": (176, 80, 80), "tendon": (240, 224, 208),
}


def parse_colour(colour) -> tuple[int, int, int]:
    """A colour name (:data:`COLOUR_NAMES`), ``"#rrggbb"`` or ``(r, g, b)`` (0-255)
    to an 8-bit RGB triple."""
    if isinstance(colour, str):
        text = colour.strip().lower().replace(" ", "").replace("_", "")
        if text in COLOUR_NAMES:
            return COLOUR_NAMES[text]
        if text.startswith("#") and len(text) == 7:
            try:
                return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
            except ValueError:
                pass
        raise ValueError(f"unknown colour {colour!r}: use a name "
                         f"({', '.join(sorted(COLOUR_NAMES))}), '#rrggbb' or (r, g, b)")
    rgb = tuple(int(c) for c in colour)
    if len(rgb) != 3 or not all(0 <= c <= 255 for c in rgb):
        raise ValueError(f"an RGB colour is three values 0..255, not {colour!r}")
    return rgb


def colour_parts(deck, parts, colour, *, alpha: int = 255) -> dict[int, str]:
    """Give the ``*PART`` s *parts* (ids) the display colour *colour* (see
    :func:`parse_colour`), written as their ``$PR_PART_COL`` comment.

    Returns ``{pid: code}``. Raises :class:`KeyError` naming every id the deck
    has no part for, before any part is changed.
    """
    code = rgb_to_primer_color(*parse_colour(colour), alpha=alpha)
    pids = [int(p) for p in parts]
    missing = [p for p in pids if deck.part(p) is None]
    if missing:
        raise KeyError(f"no *PART with id {', '.join(map(str, missing))}")
    for pid in pids:
        deck.part(pid).color = code
    return {pid: code for pid in pids}
