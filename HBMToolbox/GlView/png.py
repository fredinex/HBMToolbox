"""An image as PNG bytes, with nothing but the standard library.

A report wants the picture, and the two ways to get one are a dependency that
can encode PNG or the forty lines below. PNG's uncompressed-with-zlib form is
small enough to write out plainly, and carrying it here keeps a snapshot from
being the reason an installation needs Pillow.

Takes what :func:`.gl.read_pixels` hands back -- ``(h, w, 3)`` uint8, top row
first -- and also ``(h, w, 4)`` for an image with alpha, and ``(h, w)`` for
grey. No interlacing, no palette, no ancillary chunks: this exists to put a
render in a document, not to be an image library.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

#: Colour type by channel count, from the PNG specification's table.
_COLOUR_TYPE = {1: 0, 2: 4, 3: 2, 4: 6}


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))


def encode(image, *, level: int = 6) -> bytes:
    """*image* as the bytes of a PNG file.

    >>> import numpy as np
    >>> data = encode(np.zeros((2, 3, 3), np.uint8))
    >>> data[:8] == b'\\x89PNG\\r\\n\\x1a\\n'
    True
    """
    image = np.ascontiguousarray(image, np.uint8)
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim != 3 or image.shape[2] not in _COLOUR_TYPE:
        raise ValueError(f"cannot write an image of shape {image.shape} as PNG")
    height, width, channels = image.shape

    # Filter type 0 (none) in front of every scanline. The rows are already
    # contiguous, so this is one insert rather than a loop over rows.
    raw = np.zeros((height, width * channels + 1), np.uint8)
    raw[:, 1:] = image.reshape(height, -1)

    header = struct.pack(">IIBBBBB", width, height, 8,
                         _COLOUR_TYPE[channels], 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(raw.tobytes(), level))
            + _chunk(b"IEND", b""))
