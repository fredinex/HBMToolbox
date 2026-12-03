"""That a GL context can be had, and that what it draws through it is there.

EGL's surfaceless platform needs no display, so a plain ``pytest`` gets a real
driver, real shaders and a real framebuffer rather than a stand-in -- which is
what lets the renderer itself, and not a model of it, be held to what it draws.

The other half of this question -- whether what was rendered reaches a *widget*
-- cannot be asked without a window, and lives with the applications that
have one.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import offscreen, probe

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def context():
    try:
        with offscreen.OffscreenContext(200, 150) as ctx:
            yield ctx
    except offscreen.OffscreenError as exc:
        pytest.skip(f"no offscreen GL here: {exc}")


def test_an_offscreen_context_reports_a_core_profile(context):
    from HBMToolbox.GlView import gl

    caps = gl.capabilities()
    assert caps["renderer"] != "unknown"
    # 3.3 is the floor the shaders are written to; anything less and the
    # vertex array objects and samplerBuffers below would not compile.
    major, minor = (int(part) for part in caps["version"].split()[0].split(".")[:2])
    assert (major, minor) >= (3, 3), caps["version"]


def test_the_probe_draws_through_an_offscreen_context(context):
    probe.draw(context.width, context.height)
    image = context.read()
    assert image.shape == (context.height, context.width, 3)
    assert probe.verdict(image) == "drawn"


def test_the_probe_reads_top_row_first(context):
    # The triangle sits below centre and points up, so the bottom half of the
    # picture carries more of it than the top. GL hands back the bottom row
    # first and the flip is what makes every reading above this line agree
    # with the direction pictures are written in.
    probe.draw(context.width, context.height)
    image = context.read()
    half = context.height // 2
    red = (image[:, :, 0].astype(int) - image[:, :, 1]) > 60
    assert red[half:].sum() > red[:half].sum()


def test_a_context_that_was_stopped_can_be_started_again():
    ctx = offscreen.OffscreenContext(64, 64)
    try:
        ctx.start()
    except offscreen.OffscreenError as exc:
        pytest.skip(f"no offscreen GL here: {exc}")
    probe.draw(ctx.width, ctx.height)
    assert probe.verdict(ctx.read()) == "drawn"
    ctx.stop()
    ctx.start()
    probe.draw(ctx.width, ctx.height)
    assert probe.verdict(ctx.read()) == "drawn"
    ctx.stop()


def test_an_empty_reading_is_reported_rather_than_guessed_at():
    assert probe.verdict(None) == "not read"
    assert probe.verdict(np.zeros((4, 4, 3), np.uint8)).startswith("black")
    assert probe.verdict(np.full((4, 4, 3), 255, np.uint8)) == "cleared but not drawn"


# --------------------------------------------------------------------------- #
# With a window


def test_no_display_at_all_is_an_offscreen_error(monkeypatch):
    # What a CI runner with no EGL vendor answers: a caller that skips on
    # OffscreenError must not be handed PyOpenGL's own exception instead.
    monkeypatch.setattr(offscreen, "_displays", lambda _egl: iter(()))
    with pytest.raises(offscreen.OffscreenError, match="none was offered"):
        offscreen.OffscreenContext(8, 8).start()


def test_any_failure_on_the_way_is_an_offscreen_error_and_leaves_nothing(monkeypatch):
    if not offscreen.available():
        pytest.skip("no offscreen GL here")

    def broken(self):
        raise RuntimeError("the driver said no")

    monkeypatch.setattr(offscreen.OffscreenContext, "_make_framebuffer", broken)
    ctx = offscreen.OffscreenContext(8, 8)
    with pytest.raises(offscreen.OffscreenError, match="the driver said no"):
        ctx.start()
    assert ctx._display is None and ctx._context is None      # cleaned up


def test_a_display_that_fails_after_initialising_hands_over_to_the_next(monkeypatch):
    # The default display may initialise and still have no core-profile
    # context to give; surfaceless is then worth asking, not skipped.
    tried = []

    def start_on(self, _egl, display):
        tried.append(display)
        if display == "first":
            raise offscreen.OffscreenError("no core profile here")

    monkeypatch.setattr(offscreen, "_displays", lambda _egl: iter(("first", "second")))
    monkeypatch.setattr(offscreen.OffscreenContext, "_start_on", start_on)
    monkeypatch.setattr(offscreen.OffscreenContext, "stop", lambda self: None)
    offscreen.OffscreenContext(8, 8).start()
    assert tried == ["first", "second"]


def test_every_display_failing_names_each_reason(monkeypatch):
    def start_on(self, _egl, display):
        raise offscreen.OffscreenError(f"{display} said no")

    monkeypatch.setattr(offscreen, "_displays", lambda _egl: iter(("a", "b")))
    monkeypatch.setattr(offscreen.OffscreenContext, "_start_on", start_on)
    with pytest.raises(offscreen.OffscreenError, match="a said no; b said no"):
        offscreen.OffscreenContext(8, 8).start()
