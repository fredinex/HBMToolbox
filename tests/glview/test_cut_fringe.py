"""A fringe on the cut faces: the section reads the cells' colours, so a cut through
solids shows each element's value where the plane meets it (asked 2026-11-22:
it already held -- this keeps it so)."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import offscreen
from HBMToolbox.GlView import scene as scene_mod
from HBMToolbox.GlView import surface as surface_mod

from .decks import TWO_HEXES, deck_from

SIZE = 200


@pytest.fixture
def context():
    try:
        with offscreen.OffscreenContext(SIZE, SIZE) as ctx:
            yield ctx
    except offscreen.OffscreenError as exc:
        pytest.skip(f"no offscreen GL here: {exc}")


def test_the_cut_faces_wear_the_fringe(context):
    model = deck_from(TWO_HEXES)                    # two hexahedra stacked in z
    scene = scene_mod.Scene(picking=False)
    scene.initialise()
    try:
        scene.set_model(model, surface_mod.extract(model))
        scene.set_field(np.array([0.0, 1.0]), 0.0, 1.0)     # the lower low, the upper high
        scene.set_section(0, 0.5, "+")                       # x = 0.5, the +x side kept
        scene.camera.set_standard_view("-yz")                # looking at the cut face
        scene.camera.frame(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 2.0]]), aspect=1.0)
        context.bind()
        scene.draw(SIZE, SIZE)
        image = context.read().astype(int)
    finally:
        scene.delete()
    # the face's middle column: the upper half red-ish, the lower blue-ish --
    # the fringe's two ends, not the part's one colour
    column = image[:, SIZE // 2]
    lit = column[(column.sum(axis=1) < 600)]            # off the white ground
    upper, lower = lit[: len(lit) // 3], lit[-len(lit) // 3:]
    assert upper[:, 0].mean() > upper[:, 2].mean() + 80     # red over blue
    assert lower[:, 2].mean() > lower[:, 0].mean() + 80     # blue over red
