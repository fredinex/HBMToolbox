"""The two things the library carries so an application needs no font and no
image library: the glyphs a legend's numbers are drawn from, and a PNG writer.

Both are numpy in and bytes or numpy out, so both can be held to what they
produce without a graphics card anywhere near them.
"""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest
from HBMToolbox.GlView import png, text

# --------------------------------------------------------------------------- #
# The glyphs
# --------------------------------------------------------------------------- #

def test_every_character_a_label_can_contain_has_a_glyph():
    # The alphabet of "%.3f" and "%.3g" over any value, which is what a fringe
    # is labelled in.
    used = set()
    for value in (0.0, -1.5, 1e-9, 1.2345e12, -3.75e-4):
        for fmt in ("%.3f", "%.3g"):
            used |= set(fmt % value)
    assert used <= set(text._GLYPHS), f"no glyph for {used - set(text._GLYPHS)}"


def test_a_character_with_no_glyph_leaves_a_gap_rather_than_a_box():
    # A legend with a gap in it is better than one with a tofu in it.
    assert np.array_equal(text.render(["?"], scale=1), text.render([" "], scale=1))


def test_measure_says_what_render_draws():
    for lines, scale in ((["0.000"], 1), (["1", "22", "333"], 3), (["-1.5e-4"], 2)):
        assert text.measure(lines, scale)[1] == text.render(lines, scale=scale).shape[1]


def test_a_digit_is_drawn_as_its_own_shape():
    # Against the table rather than against a picture: the one thing anybody
    # will do to that file is change a digit, and this says which one broke.
    image = text.render(["8"], scale=1)
    drawn = image[:text.GLYPH_HEIGHT, :text.GLYPH_WIDTH, 3] > 0
    wanted = np.array([[c == "#" for c in row] for row in text._GLYPHS["8"]])
    assert np.array_equal(drawn, wanted)


def test_scaling_keeps_the_edges_square():
    one = text.render(["5"], scale=1)[:5, :3, 3] > 0
    three = text.render(["5"], scale=3)[:15, :9, 3] > 0
    assert np.array_equal(np.repeat(np.repeat(one, 3, axis=0), 3, axis=1), three)


def test_labels_run_from_the_high_end_down():
    # The order they are drawn down the image, and the order a vertical bar
    # reads in: the high end of a fringe is at the top.
    assert text.labels(0.0, 1.0, 5) == ["1.000", "0.750", "0.500", "0.250", "0.000"]


def test_one_label_is_the_high_end():
    assert text.labels(2.0, 9.0, 1) == ["9.000"]


def test_the_first_and_last_label_sit_at_the_very_top_and_bottom():
    image = text.render(["1", "2", "3"], scale=2, height=200)
    rows = np.where((image[..., 3] > 0).any(axis=1))[0]
    assert rows.min() == 0
    assert rows.max() == 199


def test_a_stretched_image_does_not_stretch_the_glyphs():
    short = text.render(["1", "2"], scale=2)
    tall = text.render(["1", "2"], scale=2, height=300)
    assert tall.shape[0] == 300 and tall.shape[1] == short.shape[1]
    # The top glyph is the same pixels in both.
    glyph = text.GLYPH_HEIGHT * 2
    assert np.array_equal(short[:glyph], tall[:glyph])


def test_labels_are_right_aligned_so_the_points_line_up():
    # A short label and a long one have to end in the same column, or a
    # column of numbers reads as a ragged edge rather than as a scale.
    image = text.render(["1", "1000"], scale=1, align="right")
    lit = image[..., 3] > 0
    glyph = text.GLYPH_HEIGHT
    short = np.where(lit[:glyph].any(axis=0))[0]
    long = np.where(lit[-glyph:].any(axis=0))[0]
    assert short.max() == long.max() == image.shape[1] - 1
    assert short.min() > long.min(), "and the short one starts further right"


def test_nothing_to_draw_is_an_empty_image_rather_than_an_error():
    assert text.render([]).shape == (0, 0, 4)
    assert text.measure([]) == (0, 0)


# --------------------------------------------------------------------------- #
# PNG
# --------------------------------------------------------------------------- #

def _decode(data: bytes):
    """A reader written apart from the writer, so the two can disagree."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    at, chunks = 8, {}
    while at < len(data):
        length = struct.unpack(">I", data[at:at + 4])[0]
        kind, payload = data[at + 4:at + 8], data[at + 8:at + 8 + length]
        assert struct.unpack(">I", data[at + 8 + length:at + 12 + length])[0] == \
            zlib.crc32(kind + payload) & 0xFFFFFFFF, f"{kind!r} has a bad CRC"
        chunks[kind] = chunks.get(kind, b"") + payload
        at += 12 + length
    width, height, depth, colour = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert depth == 8
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[colour]
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8)
    raw = raw.reshape(height, width * channels + 1)
    assert (raw[:, 0] == 0).all(), "every scanline is filter type 0"
    return raw[:, 1:].reshape(height, width, channels)


@pytest.mark.parametrize("shape", [(7, 11, 3), (7, 11, 4), (5, 9), (1, 1, 3)])
def test_an_image_survives_being_written_and_read_back(shape):
    image = np.random.default_rng(1).integers(0, 256, shape).astype(np.uint8)
    wanted = image if image.ndim == 3 else image[:, :, None]
    assert np.array_equal(_decode(png.encode(image)), wanted)


def test_the_bytes_are_a_png_an_image_library_also_reads():
    # The reading that matters: something written apart from this project.
    Image = pytest.importorskip("PIL.Image", reason="an independent decoder")
    image = np.random.default_rng(2).integers(0, 256, (9, 13, 3)).astype(np.uint8)
    back = np.array(Image.open(io.BytesIO(png.encode(image))))
    assert np.array_equal(back, image)


def test_an_image_it_cannot_write_is_refused_rather_than_written_wrong():
    with pytest.raises(ValueError, match="as PNG"):
        png.encode(np.zeros((2, 2, 5), np.uint8))
    with pytest.raises(ValueError, match="as PNG"):
        png.encode(np.zeros((2, 2, 2, 2), np.uint8))
