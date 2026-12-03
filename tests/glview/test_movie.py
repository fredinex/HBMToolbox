"""Stamps, state ranges and the frame writers of ``GlView.movie`` -- no display."""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import movie, text

needs_ffmpeg = pytest.mark.skipif(movie.ffmpeg_path() is None, reason="no ffmpeg")


def _frames(count=4, size=(18, 14)):
    width, height = size
    out = []
    for n in range(count):
        frame = np.full((height, width, 3), 40, np.uint8)
        frame[:, n * 3:n * 3 + 3] = (250, 30, 30)
        out.append(frame)
    return out


def test_state_range():
    assert movie.state_range(10, 2, 8, 3) == [2, 5, 8]
    assert movie.state_range(4) == [0, 1, 2, 3]
    assert movie.state_range(4, 1, 99) == [1, 2, 3]
    assert movie.state_range(0) == []


def test_even_size_and_fit_frame():
    assert movie.even_size(17, 9) == (16, 8)
    frame = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    assert movie.fit_frame(frame, (7, 5)) is frame
    assert movie.fit_frame(frame, (14, 10)).shape == (10, 14, 3)
    assert movie.fit_frame(frame, (3, 2)).shape == (2, 3, 3)


def test_letters_are_drawn_only_with_the_full_alphabet():
    plain = text.render(["ab"], scale=1)
    full = text.render(["ab"], scale=1, alphabet=text.FULL)
    assert not plain[..., 3].any()               # the numbers' glyphs: a space
    assert full[..., 3].any()
    # lower case is its own now (a unit reads "ms", not "MS"); a character with
    # no glyph of its own is drawn as its capital
    assert not np.array_equal(full, text.render(["AB"], scale=1, alphabet=text.FULL))
    assert text.render(["mm/ms²"], scale=1, alphabet=text.FULL)[..., 3].any()


def test_stamp_marks_the_lower_left_and_leaves_the_input():
    image = np.zeros((120, 400, 3), np.uint8)
    out = movie.stamp(image, ["Model A", "state 3/40  t = 0.01"], scale=1)
    assert not image.any()
    changed = np.argwhere((out != image).any(axis=2))
    assert changed[:, 0].min() > 60 and changed[:, 1].max() < 200
    assert np.array_equal(movie.stamp(image, []), image)
    assert movie.stamp(np.zeros((6, 8, 3), np.uint8), ["A VERY LONG CAPTION"]).shape == (6, 8, 3)
    # the upper left, away from the triad
    top = np.argwhere((movie.stamp(image, ["Model A"], scale=1, corner="upper left")
                       != image).any(axis=2))
    assert top[:, 0].max() < 30 and top[:, 1].max() < 200
    with pytest.raises(ValueError):
        movie.stamp(image, ["A"], corner="middle")


def test_png_sequence_and_cancel_keeps_written_frames(tmp_path):
    sink = movie.open_sink("png", tmp_path / "run.png", (18, 14))
    frames = _frames(3)
    for frame in frames:
        sink.write(frame)
    sink.write(np.zeros((7, 9, 3), np.uint8))          # a resized frame: fitted
    sink.abort()
    names = sorted(p.name for p in (tmp_path / "run").iterdir())
    assert names == [f"run_{n:04d}.png" for n in range(4)]
    assert (tmp_path / "run" / "run_0000.png").read_bytes()[:4] == b"\x89PNG"


@needs_ffmpeg
def test_the_frames_of_an_earlier_sequence_are_found_cleared_or_left_beside(tmp_path):
    frame = np.zeros((4, 6, 3), np.uint8)
    target = tmp_path / "anim.png"
    assert movie.sequence_frames(target) == [] and movie.free_sequence_path(target) == target
    sink = movie.open_sink("png", target, (6, 4), 10.0)
    for _ in range(2):
        sink.write(frame)
    sink.close()
    (tmp_path / "anim" / "notes.txt").write_text("mine")
    (tmp_path / "anim" / "anim_final.png").write_bytes(b"")      # not a frame of it
    assert [p.name for p in movie.sequence_frames(target)] == ["anim_0000.png", "anim_0001.png"]
    assert movie.free_sequence_path(target) == tmp_path / "anim_2.png"
    assert movie.clear_sequence(target) == 2 and movie.sequence_frames(target) == []
    assert (tmp_path / "anim" / "notes.txt").exists()


def test_mp4_even_size_and_no_part_file(tmp_path):
    reason = movie.unavailable("mp4")
    if reason:
        pytest.skip(reason)
    sink = movie.open_sink("mp4", tmp_path / "m.mp4", (17, 15), fps=5)
    assert sink.size == (16, 14)
    for frame in _frames(4, (17, 15)):
        sink.write(frame)
    sink.write(np.zeros((8, 8, 3), np.uint8))
    sink.close()
    assert (tmp_path / "m.mp4").stat().st_size > 0
    assert not (tmp_path / "m.mp4.part").exists()


@needs_ffmpeg
def test_cancelled_movie_leaves_nothing(tmp_path):
    sink = movie.open_sink("gif", tmp_path / "g.gif", (18, 14))
    sink.write(_frames(1)[0])
    sink.abort()
    assert list(tmp_path.iterdir()) == []


@needs_ffmpeg
def test_gif_through_ffmpeg(tmp_path):
    sink = movie.open_sink("gif", tmp_path / "g.gif", (18, 14), fps=5)
    for frame in _frames(4):
        sink.write(frame)
    sink.close()
    assert (tmp_path / "g.gif").read_bytes()[:3] == b"GIF"


@pytest.mark.skipif(not movie.have_pillow(), reason="no Pillow")
def test_gif_through_pillow(tmp_path, monkeypatch):
    monkeypatch.setattr(movie, "ffmpeg_path", lambda: None)
    assert movie.unavailable("gif") == ""
    assert movie.unavailable("mp4")
    sink = movie.open_sink("gif", tmp_path / "p.gif", (18, 14), fps=5)
    for frame in _frames(3):
        sink.write(frame)
    sink.close()
    from PIL import Image
    with Image.open(tmp_path / "p.gif") as image:
        assert image.n_frames == 3 and image.size == (18, 14)
    assert not (tmp_path / "p.gif.part").exists()


def test_missing_tools_are_reasons(monkeypatch, tmp_path):
    monkeypatch.setattr(movie, "ffmpeg_path", lambda: None)
    monkeypatch.setattr(movie, "have_pillow", lambda: False)
    assert "ffmpeg" in movie.unavailable("mp4")
    assert "Pillow" in movie.unavailable("gif")
    assert movie.unavailable("png") == ""
    with pytest.raises(movie.MovieError):
        movie.open_sink("mp4", tmp_path / "x.mp4", (16, 16))
