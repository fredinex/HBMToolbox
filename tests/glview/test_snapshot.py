"""GlView.snapshot -- a deck drawn offscreen to a PNG, the way a viewer shows it."""

from __future__ import annotations

import zlib

import numpy as np
import pytest
from HBMToolbox import DynaParser
from HBMToolbox.GlView import offscreen

from .decks import TWO_HEXES_TWO_PARTS


@pytest.fixture(scope="module")
def gl():
    if not offscreen.available():
        pytest.skip("no offscreen GL here")


def _pixels(png: bytes) -> np.ndarray:
    """Decode the library's own PNG (8-bit RGB, filter 0 on every row)."""
    pos, chunks = 8, {}
    while pos < len(png):
        length = int.from_bytes(png[pos:pos + 4], "big")
        kind = png[pos + 4:pos + 8]
        chunks.setdefault(kind, b"")
        chunks[kind] += png[pos + 8:pos + 8 + length]
        pos += 12 + length
    width = int.from_bytes(chunks[b"IHDR"][:4], "big")
    height = int.from_bytes(chunks[b"IHDR"][4:8], "big")
    raw = zlib.decompress(chunks[b"IDAT"])
    stride = 1 + width * 3
    rows = [raw[i * stride + 1:(i + 1) * stride] for i in range(height)]
    return np.frombuffer(b"".join(rows), np.uint8).reshape(height, width, 3)


def _deck():
    return DynaParser.read_string(TWO_HEXES_TWO_PARTS)


def test_a_part_is_drawn_and_the_legend_names_it(gl):
    from HBMToolbox.GlView.snapshot import render

    shot = render(_deck(), parts=[2], view="front", width=160, height=120, labels=False)
    assert shot.png[:8] == b"\x89PNG\r\n\x1a\n"
    image = _pixels(shot.png)
    assert image.shape == (120, 160, 3)
    assert (image.min(axis=2) < 240).any()             # not a blank picture
    assert [pid for pid, _, _ in shot.shown] == [2] and shot.ghosted == 1
    assert "2 upper #" in shot.legend() and "1 other part(s) ghosted" in shot.legend()


def test_left_out_parts_are_not_drawn_and_missing_ones_are_named(gl):
    from HBMToolbox.GlView.snapshot import render

    shot = render(_deck(), parts=[1, 99], ghost_rest=False, width=160, height=120)
    assert shot.ghosted == 0 and shot.missing == [99]
    assert "not in the deck: 99" in shot.legend()
    with pytest.raises(ValueError, match="none of the parts"):
        render(_deck(), parts=[99])
    with pytest.raises(ValueError, match="unknown view"):
        render(_deck(), view="sideways")


def test_labels_are_written_into_the_picture(gl):
    from HBMToolbox.GlView.snapshot import render

    plain = _pixels(render(_deck(), view="front", width=160, height=120, labels=False).png)
    labelled = _pixels(render(_deck(), view="front", width=160, height=120, labels=True).png)
    assert (plain != labelled).any()


def test_a_fringe_is_drawn_with_its_range_and_cells_without_a_value_ghosted(gl):
    from HBMToolbox.GlView.snapshot import render
    from HBMToolbox.Tools import ElementField

    deck = _deck()
    solids = [kw for kw in deck.keywords if kw.name.startswith("*ELEMENT_SOLID")]
    eids = np.concatenate([np.asarray(kw.table.column("eid")) for kw in solids])
    field = ElementField("test value", "mm", {"solid": (eids[:1], [2.0])})
    shot = render(deck, fringe=field, fringe_range=(0.0, 4.0), view="front",
                  width=160, height=120, labels=False)
    assert "fringe: test value [mm] from 0 (blue) to 4 (red) on 1 element(s)" in shot.legend()
    image = _pixels(shot.png).astype(int)
    # 2.0 in 0..4 is the middle of the blue-to-red ramp: green, not a part colour.
    green = (image[..., 1] > 150) & (image[..., 0] < 120) & (image[..., 2] < 120)
    assert green.any()
