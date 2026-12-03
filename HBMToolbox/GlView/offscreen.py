"""A GL context with no window and no display, for tests and snapshots.

EGL's surfaceless platform: a real driver, a real context, real shaders, and
nothing on screen. Measured on this machine it answers ``OpenGL 4.6 (Core
Profile), Mesa`` with no ``DISPLAY`` set at all, which is what lets the
renderer -- not a stand-in for it -- be tested in a plain ``pytest`` run.

Drawing goes to a framebuffer object rather than a window surface, so the same
code path serves a snapshot from the running application later: the scene does
not know whether it is drawing into a canvas or into this.
"""

from __future__ import annotations

import ctypes
import logging

import numpy as np

log = logging.getLogger(__name__)


class OffscreenError(RuntimeError):
    """No offscreen context could be made here."""


#: ``EGL_PLATFORM_SURFACELESS_MESA`` -- not among PyOpenGL's named constants.
_PLATFORM_SURFACELESS_MESA = 0x31DD


def _displays(EGL):
    """The EGL displays worth trying, best first.

    The default display first: it is the machine's own driver -- the NVIDIA
    one on the reference machine, where a test on Mesa's software rasteriser
    instead would pass things the real driver refuses. Mesa's surfaceless
    platform second, for where there is no window system at all (a headless CI
    runner): asked for the default display there, an older Mesa goes looking
    for X11 or Wayland, finds neither and gives up.
    """
    yield EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    try:
        from OpenGL.EGL.EXT.platform_base import eglGetPlatformDisplayEXT

        yield eglGetPlatformDisplayEXT(_PLATFORM_SURFACELESS_MESA,
                                       EGL.EGL_DEFAULT_DISPLAY, None)
    except Exception as exc:                  # noqa: BLE001 -- nothing left to try
        log.debug("no surfaceless EGL display: %s", exc)


class OffscreenContext:
    """An EGL context and an RGBA8 + depth24 framebuffer of a fixed size.

    Use it as a context manager; the GL context is current inside the block::

        with OffscreenContext(320, 240) as ctx:
            ...draw...
            image = ctx.read()
    """

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = int(width)
        self.height = int(height)
        self._display = None
        self._context = None
        self._fbo = None
        self._color = None
        self._depth = None

    # -- the context ------------------------------------------------------ #

    def __enter__(self) -> OffscreenContext:
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def start(self) -> None:
        """Make the context and its framebuffer, or leave nothing behind.

        Raises :class:`OffscreenError` whatever went wrong -- PyOpenGL reports a
        failed EGL call by raising its own ``EGLError`` rather than returning
        false, and a caller deciding whether to skip should need to know one
        exception, not two.

        Every failure below raises after something has already been made --
        an initialised display, a context, half a framebuffer -- and
        ``__enter__`` raising means ``__exit__`` never runs to clean it up.
        A probe like :func:`available` would then leak an EGL display per
        call on exactly the machines where it is worth probing.
        """
        try:
            self._start()
        except OffscreenError:
            self.stop()
            raise
        except Exception as exc:
            self.stop()
            raise OffscreenError(f"no offscreen GL context: {exc}") from exc

    def _start(self) -> None:
        """The whole context on the first display that gives one.

        Each display is tried to the end -- configuration, context, current,
        framebuffer -- and not only as far as initialising: a display that
        initialises and then offers no core-profile context is no better than
        one that does not initialise, and the next may.
        """
        from OpenGL import EGL

        reasons = []
        for display in _displays(EGL):
            if not display:
                continue
            try:
                self._start_on(EGL, display)
                return
            except Exception as exc:          # noqa: BLE001 -- the next one is tried
                reasons.append(str(exc))
                self.stop()
        raise OffscreenError("no EGL display gave a context: "
                             + ("; ".join(reasons) or "none was offered"))

    def _start_on(self, EGL, display) -> None:
        major, minor = ctypes.c_long(), ctypes.c_long()
        if not EGL.eglInitialize(display, major, minor):
            raise OffscreenError("EGL would not initialise")
        self._display = display

        configs = (EGL.EGLConfig * 1)()
        found = ctypes.c_long()
        config_attrs = EGL.arrays.GLintArray.asArray([
            EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT,
            EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT,
            EGL.EGL_RED_SIZE, 8, EGL.EGL_GREEN_SIZE, 8, EGL.EGL_BLUE_SIZE, 8,
            EGL.EGL_ALPHA_SIZE, 8, EGL.EGL_DEPTH_SIZE, 24,
            EGL.EGL_NONE])
        if not EGL.eglChooseConfig(display, config_attrs, configs, 1, found) \
                or found.value < 1:
            raise OffscreenError("EGL offers no configuration with depth and RGBA8")

        if not EGL.eglBindAPI(EGL.EGL_OPENGL_API):
            raise OffscreenError("this EGL has no desktop OpenGL, only GLES")
        # The same core profile 3.3 the window asks for, so that a shader
        # which compiles in a test compiles in the application.
        context_attrs = EGL.arrays.GLintArray.asArray([
            EGL.EGL_CONTEXT_MAJOR_VERSION, 3,
            EGL.EGL_CONTEXT_MINOR_VERSION, 3,
            EGL.EGL_CONTEXT_OPENGL_PROFILE_MASK,
            EGL.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL.EGL_NONE])
        context = EGL.eglCreateContext(display, configs[0], EGL.EGL_NO_CONTEXT,
                                       context_attrs)
        if not context:
            raise OffscreenError("EGL would not create a core-profile 3.3 context")
        self._context = context
        if not EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE,
                                  EGL.EGL_NO_SURFACE, context):
            raise OffscreenError("the EGL context would not go current "
                                 "(no surfaceless support?)")
        self._make_framebuffer()

    def stop(self) -> None:
        from OpenGL import EGL

        if self._display is None:
            return
        self._delete_framebuffer()
        EGL.eglMakeCurrent(self._display, EGL.EGL_NO_SURFACE,
                           EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
        if self._context is not None:
            EGL.eglDestroyContext(self._display, self._context)
        EGL.eglTerminate(self._display)
        self._display = self._context = None

    # -- the framebuffer -------------------------------------------------- #

    def _make_framebuffer(self) -> None:
        from OpenGL import GL

        self._fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        self._color = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._color)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8,
                                 self.width, self.height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0,
                                     GL.GL_RENDERBUFFER, self._color)
        self._depth = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._depth)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24,
                                 self.width, self.height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT,
                                     GL.GL_RENDERBUFFER, self._depth)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise OffscreenError(f"the offscreen framebuffer is incomplete ({status})")
        GL.glViewport(0, 0, self.width, self.height)

    def _delete_framebuffer(self) -> None:
        from OpenGL import GL

        for name, delete in ((self._color, GL.glDeleteRenderbuffers),
                             (self._depth, GL.glDeleteRenderbuffers)):
            if name:
                delete(1, [name])
        if self._fbo:
            GL.glDeleteFramebuffers(1, [self._fbo])
        self._fbo = self._color = self._depth = None

    def bind(self) -> None:
        """Make this the draw target again after something else bound one."""
        from OpenGL import GL

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        GL.glViewport(0, 0, self.width, self.height)

    def read(self) -> np.ndarray:
        """``(height, width, 3)`` uint8 of what has been drawn, top row first."""
        from . import gl

        self.bind()
        return gl.read_pixels(self.width, self.height)


def available() -> bool:
    """Whether an offscreen context can be made here, without keeping it."""
    try:
        with OffscreenContext(8, 8):
            return True
    except Exception as exc:                  # noqa: BLE001 -- a probe
        log.debug("no offscreen GL: %s", exc)
        return False
