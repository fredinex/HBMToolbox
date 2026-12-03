"""Pictures out of a view: a caption stamped into one, and a run of them written
as a movie -- with nothing that needs a window.

A frame is what the canvas hands back, ``(h, w, 3)`` uint8, top row first. The
application renders each one (it has the GL context); this module is what is
done with them:

* :func:`stamp` -- a caption drawn into the image (the model's name, the state
  and its time), in the built-in pixel font (:mod:`.text`).
* :func:`state_range` -- which states a recording takes: from, to, every n-th.
* sinks, one per output (:func:`open_sink`): a **PNG sequence** (always there),
  **MP4** and **GIF** through ``ffmpeg`` when it is on the path -- raw frames
  piped to its stdin, so no file of frames is made on the way -- and a **GIF**
  through Pillow when there is no ffmpeg. Both tools are optional;
  :func:`unavailable` says why a format cannot be had.

A movie has one size, the first frame's (made even for H.264, which cannot
have an odd side). A later frame of another size -- the window was resized
mid-recording -- is scaled to it (:func:`fit_frame`) rather than breaking the
pipe. A movie is written to ``<name>.part`` and renamed when it is complete, so
a cancelled recording leaves no half file under the name asked for; a PNG
sequence goes into a folder of its own, and a cancel keeps the frames already
written (each is a whole image).
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import png, text

#: The formats: ``(key, label, extension)``.
FORMATS = (("mp4", "MP4 (H.264)", ".mp4"),
           ("gif", "GIF", ".gif"),
           ("png", "PNG sequence", ".png"))


@dataclass
class RecordOptions:
    """What a recording takes: the file, its format (:data:`FORMATS`), the states
    (*first* and *last* 0-based, every *every*-th), frames per second, and
    whether a caption is stamped into the frames."""

    path: str
    fmt: str = "mp4"
    first: int = 0
    last: int | None = None
    every: int = 1
    fps: float = 10.0
    with_stamp: bool = False

    def check(self, n_states: int) -> str:
        """Why this cannot be recorded, or ``""``."""
        if not self.path:
            return "No file named."
        reason = unavailable(self.fmt)
        if reason:
            return f"{self.fmt}: {reason}."
        if self.fps <= 0:
            return "The frame rate must be above zero."
        if not state_range(n_states, self.first, self.last, self.every):
            return "No state lies in that range."
        return ""


#: What a recording's step answers: a frame was written, or it is complete.
FRAME, DONE = "frame", "done"


class MovieError(RuntimeError):
    """A recording that could not be written (the tool's own message in it)."""


# -- the tools -------------------------------------------------------------------- #

def ffmpeg_path() -> str | None:
    """The ``ffmpeg`` executable, or ``None``."""
    return shutil.which("ffmpeg")


def have_pillow() -> bool:
    """Whether Pillow can be imported (it is there through matplotlib, not by us)."""
    try:
        import PIL.Image  # noqa: F401
    except ImportError:
        return False
    return True


@functools.lru_cache(maxsize=4)
def _encoders(ffmpeg: str) -> str:
    try:
        done = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                              text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout


def unavailable(fmt: str) -> str:
    """Why *fmt* (``"mp4"``, ``"gif"``, ``"png"``) cannot be written here, or ``""``."""
    if fmt == "png":
        return ""
    ffmpeg = ffmpeg_path()
    if fmt == "mp4":
        if ffmpeg is None:
            return "ffmpeg is not installed"
        encoders = _encoders(ffmpeg)
        if " libx264 " not in encoders and " mpeg4 " not in encoders:
            return "this ffmpeg has no H.264 (or MPEG-4) encoder"
        return ""
    if fmt == "gif":
        if ffmpeg is None and not have_pillow():
            return "needs ffmpeg or Pillow, and neither is installed"
        return ""
    raise ValueError(f"unknown movie format {fmt!r}")


def extension(fmt: str) -> str:
    """The file extension of *fmt* (``".mp4"``)."""
    return next(ext for key, _label, ext in FORMATS if key == fmt)


# -- frames ------------------------------------------------------------------------ #

def state_range(n_states: int, first: int = 0, last: int | None = None,
                every: int = 1) -> list[int]:
    """The states from *first* to *last* (inclusive, 0-based; the end of the run
    when ``None``), every *every*-th, clamped to the run.

    >>> state_range(10, 2, 8, 3)
    [2, 5, 8]
    >>> state_range(4)
    [0, 1, 2, 3]
    """
    if n_states <= 0:
        return []
    last = n_states - 1 if last is None else min(int(last), n_states - 1)
    first = max(int(first), 0)
    return list(range(first, last + 1, max(int(every), 1)))


def even_size(width: int, height: int) -> tuple[int, int]:
    """*width* x *height* with both made even (down, but never below 2)."""
    return (max(int(width) // 2 * 2, 2), max(int(height) // 2 * 2, 2))


def fit_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """*frame* at ``(width, height)`` *size*: as it is when it has it, otherwise
    scaled to it (nearest pixel -- a frame this far from the others is the
    window's resize caught mid-recording, not a picture to be proud of)."""
    width, height = size
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    rows = np.minimum(np.arange(height) * frame.shape[0] // height, frame.shape[0] - 1)
    cols = np.minimum(np.arange(width) * frame.shape[1] // width, frame.shape[1] - 1)
    return frame[rows][:, cols]


def stamp(image: np.ndarray, lines, *, scale: int | None = None,
          corner: str = "lower left") -> np.ndarray:
    """A copy of *image* with *lines* of text on a pale box in its lower left
    -- or *corner* ``"upper left"``, where the orientation triad (lower left)
    is not.

    *scale* is the pixel size of the glyphs; by default one that keeps the
    caption in proportion to the picture (about 2 on a 800 pixel width).

    >>> import numpy as np
    >>> out = stamp(np.zeros((40, 100, 3), np.uint8), ["MODEL"], scale=1)
    >>> out.shape, bool(out.any())
    ((40, 100, 3), True)
    """
    lines = [str(line) for line in lines if str(line)]
    out = np.array(image, np.uint8, copy=True)
    if not lines:
        return out
    height, width = out.shape[:2]
    if scale is None:
        scale = max(1, width // 400)
    glyphs = text.render(lines, scale=scale, align="left", alphabet=text.FULL)
    pad = 2 * scale
    box_h, box_w = glyphs.shape[0] + 2 * pad, glyphs.shape[1] + 2 * pad
    box_w, box_h = min(box_w, width), min(box_h, height)
    if corner not in ("lower left", "upper left"):
        raise ValueError(f"corner is 'lower left' or 'upper left', not {corner!r}")
    top = pad if corner == "upper left" else height - box_h - pad
    left = pad
    top, left = max(top, 0), max(min(left, width - box_w), 0)
    region = out[top:top + box_h, left:left + box_w].astype(np.float32)
    region[:] = region * 0.3 + 255.0 * 0.7             # a pale box the ink reads on
    mark = glyphs[:box_h - pad, :box_w - pad]
    ink = region[pad:pad + mark.shape[0], pad:pad + mark.shape[1]]
    alpha = mark[..., 3:4].astype(np.float32) / 255.0
    ink[:] = ink * (1.0 - alpha) + mark[..., :3] * alpha
    out[top:top + box_h, left:left + box_w] = region.astype(np.uint8)
    return out


# -- sinks ------------------------------------------------------------------------- #

class _Sink:
    """What a recording writes frames to: :meth:`write` each, then :meth:`close`
    (the file is complete) or :meth:`abort` (nothing under the name asked for)."""

    size: tuple[int, int] = (0, 0)
    frames = 0

    def write(self, frame: np.ndarray) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def abort(self) -> None:
        raise NotImplementedError

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        frame = np.ascontiguousarray(frame, np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("a frame is (h, w, 3) uint8")
        return fit_frame(frame, self.size)


class PngSequence(_Sink):
    """``<folder>/<stem>_0000.png``, ``_0001``, ... -- the folder made if need be."""

    def __init__(self, folder, stem: str, size=None) -> None:
        self.folder = Path(folder)
        self.stem = stem
        self.folder.mkdir(parents=True, exist_ok=True)
        self.size = size or (0, 0)
        self.files: list[Path] = []

    def write(self, frame: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame, np.uint8)
        if self.size == (0, 0):
            self.size = (frame.shape[1], frame.shape[0])
        path = self.folder / f"{self.stem}_{self.frames:04d}.png"
        path.write_bytes(png.encode(self._fit(frame)))
        self.files.append(path)
        self.frames += 1

    def close(self) -> None:
        pass

    def abort(self) -> None:
        pass                    # each frame is a whole image: the ones written stay


def sequence_frames(path) -> list[Path]:
    """The frames a PNG sequence recorded to *path* finds there already
    (``<folder>/<stem>_NNNN.png``, the folder ``path`` without its suffix): a
    new recording overwrites only as many of them as it writes."""
    path = Path(path)
    folder = path.parent / path.stem
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob(f"{path.stem}_*.png")
                  if p.stem[len(path.stem) + 1:].isdigit())


def clear_sequence(path) -> int:
    """Delete the frames :func:`sequence_frames` finds for *path*; how many."""
    found = sequence_frames(path)
    for frame in found:
        frame.unlink()
    return len(found)


def free_sequence_path(path) -> Path:
    """*path*, or ``<stem>_2``, ``_3``, ... beside it: the first whose sequence
    folder holds no frames (for a recording that keeps the old one)."""
    path = Path(path)
    candidate, n = path, 1
    while sequence_frames(candidate):
        n += 1
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
    return candidate


class _FfmpegSink(_Sink):
    def __init__(self, path, fmt: str, size, fps: float) -> None:
        ffmpeg = ffmpeg_path()
        if ffmpeg is None:
            raise MovieError("ffmpeg is not installed")
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")
        self.size = even_size(*size) if fmt == "mp4" else (int(size[0]), int(size[1]))
        width, height = self.size
        command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                   "-framerate", f"{fps:g}", "-i", "-"]
        if fmt == "mp4":
            codec = ("libx264" if " libx264 " in _encoders(ffmpeg) else "mpeg4")
            command += ["-c:v", codec, "-pix_fmt", "yuv420p"]
            command += (["-crf", "18", "-preset", "medium"] if codec == "libx264"
                        else ["-q:v", "2"])
            command += ["-movflags", "+faststart", "-f", "mp4"]
        else:
            command += ["-vf", "split[a][b];[a]palettegen=stats_mode=diff[p];"
                               "[b][p]paletteuse=dither=bayer:bayer_scale=5",
                        "-loop", "0", "-f", "gif"]
        command.append(str(self.part))
        self._errors = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                             stdout=subprocess.DEVNULL, stderr=self._errors)
        except OSError as error:
            self._errors.close()
            raise MovieError(f"ffmpeg could not be started: {error}") from error

    def _message(self) -> str:
        self._errors.seek(0)
        return self._errors.read().decode(errors="replace").strip()[-400:]

    def write(self, frame: np.ndarray) -> None:
        try:
            self._process.stdin.write(self._fit(frame).tobytes())
        except (BrokenPipeError, OSError) as error:
            self._process.wait()
            message = self._message()
            self._cleanup()
            raise MovieError(f"ffmpeg stopped: {message or error}") from error
        self.frames += 1

    def close(self) -> None:
        try:
            self._process.stdin.close()
        except OSError:
            pass
        code = self._process.wait()
        message = self._message()
        self._errors.close()
        if code != 0 or not self.part.exists():
            self._remove_part()
            raise MovieError(f"ffmpeg failed: {message or code}")
        self.part.replace(self.path)

    def abort(self) -> None:
        self._process.kill()
        try:
            self._process.stdin.close()
        except OSError:
            pass
        self._cleanup()

    def _cleanup(self) -> None:
        self._process.wait()
        self._errors.close()
        self._remove_part()

    def _remove_part(self) -> None:
        try:
            self.part.unlink()
        except FileNotFoundError:
            pass


class _PillowGif(_Sink):
    def __init__(self, path, size, fps: float) -> None:
        if not have_pillow():
            raise MovieError("Pillow is not installed")
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")
        self.size = (int(size[0]), int(size[1]))
        self.fps = float(fps)
        self._images: list = []

    def write(self, frame: np.ndarray) -> None:
        from PIL import Image
        image = Image.fromarray(self._fit(frame), "RGB")
        self._images.append(image.quantize(colors=255, dither=Image.Dither.NONE))
        self.frames += 1

    def close(self) -> None:
        if not self._images:
            raise MovieError("no frames written")
        first, rest = self._images[0], self._images[1:]
        try:
            first.save(self.part, format="GIF", save_all=True, append_images=rest,
                       duration=max(int(round(1000.0 / self.fps)), 20), loop=0)
        except OSError as error:
            self.abort()
            raise MovieError(f"the GIF could not be written: {error}") from error
        self._images = []
        self.part.replace(self.path)

    def abort(self) -> None:
        self._images = []
        try:
            self.part.unlink()
        except FileNotFoundError:
            pass


def open_sink(fmt: str, path, size: tuple[int, int], fps: float = 10.0):
    """A sink writing *fmt* to *path*, for frames of ``(width, height)`` *size*.

    For ``"png"`` *path* names the sequence: its parent is where the folder
    ``<stem>`` of ``<stem>_0000.png`` ... goes. Raises :class:`MovieError` when
    the format cannot be had (:func:`unavailable`).
    """
    reason = unavailable(fmt)
    if reason:
        raise MovieError(f"{fmt}: {reason}")
    path = Path(path)
    if fmt == "png":
        return PngSequence(path.parent / path.stem, path.stem, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "gif" and ffmpeg_path() is None:
        return _PillowGif(path, size, fps)
    return _FfmpegSink(path, fmt, size, fps)
