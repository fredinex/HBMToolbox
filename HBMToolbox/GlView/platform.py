"""Making PyOpenGL agree with the toolkit that made the GL context.

**This is the one that bites, and it fails as a blank 3D view, naming
neither side.** PyOpenGL picks its platform at *import* and never revisits
it, from the *session* rather than from the toolkit (``PYOPENGL_PLATFORM``,
then ``XDG_SESSION_TYPE``, then ``WAYLAND_DISPLAY``/``DISPLAY``). A toolkit
picks its own, earlier and differently: wx at *compile* time
(``wxUSE_GLCANVAS_EGL``). So on an ordinary X11 desktop PyOpenGL may ask GLX
for the current context while wx made an EGL one -- modern wxGTK3 defaults to
EGL -- and ``glXGetCurrentContext()`` answers null although the toolkit has
just said the context is current.

Nothing raises at that point. The first PyOpenGL call that wants per-context
storage raises ``Attempt to retrieve context when no valid context``, out of
the middle of building the scene, and what the reader sees is a page with no
picture on it and an error naming neither side. Found on a Rocky 9
workstation (``XDG_SESSION_TYPE=x11``) under wx. (Qt has the same seam, at
*run* time from its platform plugin; a reader of it, ``qt_backend``, lived
here until 2026-10-01.)

:func:`wx_backend` reads what wx is actually using, and :func:`align` does
something about it. An application hands the one's answer to the other
**before anything imports** ``OpenGL`` -- PyOpenGL fixes its platform at that
import and does not revisit it, so this only works ahead of it, and
``system_packages.borrow("OpenGL")`` is such an import. A wx application does
this at start-up, before its GL canvas is imported.
"""

from __future__ import annotations

import logging
import os
import re
import sys

log = logging.getLogger(__name__)

#: What :func:`align` last set ``PYOPENGL_PLATFORM`` to, or ``None`` where it
#: left the environment alone -- read by a ``--check-gl``-style diagnostic
#: that wants to say whether this process chose the variable or inherited it.
applied: str | None = None


def wx_backend() -> str | None:
    """Which context API **wx** builds its ``GLCanvas`` on: ``"egl"``,
    ``"glx"``, or ``None`` where it cannot be told.

    Read off the wx GL library that ``import wx.glcanvas`` has just loaded
    into this process -- its dynamic dependencies name one or the other, and a
    build carries exactly one because the choice is made at *compile* time.
    Cheaper and steadier than the alternative, which is to open a window, make
    a context current and ask both libraries which of them has it: that
    answer is definitive but needs a realised window, and this is wanted
    *before* PyOpenGL is imported.

    Linux only, through ``/proc/self/maps``. Anywhere else there is no
    disagreement to settle -- wxMSW is WGL and wxOSX is NSOpenGL, and PyOpenGL
    picks the same on both.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        import wx.glcanvas  # noqa: F401 -- loads the library this reads

        with open("/proc/self/maps") as maps:
            paths = set(re.findall(r"(/\S*libwx\S*gl\S*\.so\S*)", maps.read()))
        for path in paths:
            with open(path, "rb") as lib:
                blob = lib.read()
            if b"libEGL.so" in blob:
                return "egl"
            if b"libGLX.so" in blob or b"glXMakeCurrent" in blob:
                return "glx"
    except Exception:                                     # noqa: BLE001
        return None
    return None


def align(backend: str | None) -> str | None:
    """Make PyOpenGL ask for *backend* (``"egl"`` / ``"glx"``), if it still can.

    *backend* is the caller's own toolkit's answer -- :func:`wx_backend`, or
    a hand-written one in a test. Returns what was set,
    or ``None`` when the environment was left alone, which happens when:

    * the caller has already chosen (an explicit ``PYOPENGL_PLATFORM`` wins,
      always);
    * *backend* could not be told (``None`` in);
    * PyOpenGL has already been imported, so the decision is already made.
      Loud only when the two actually disagree -- naming neither side is
      exactly the failure this function exists to head off, so the one
      wrinkle left once it is too late gets a line saying which environment
      variable would have fixed it.

    **Call before anything imports** ``OpenGL``; every import of it in this
    module is inside a function for that reason.
    """
    global applied
    if os.environ.get("PYOPENGL_PLATFORM"):
        return None
    if "OpenGL" in sys.modules:
        from OpenGL import platform as gl_platform

        chose = type(gl_platform.PLATFORM).__module__.rsplit(".", 1)[-1]
        if backend and chose != backend:
            log.warning(
                "PyOpenGL was imported before its platform could be aligned "
                "and came up on %s, while the toolkit makes %s contexts -- "
                "the 3D view will be blank. Run with PYOPENGL_PLATFORM=%s, "
                "or align before importing OpenGL.", chose, backend, backend)
        else:
            log.debug("OpenGL was imported before the platform was aligned, "
                      "and agrees with the toolkit (%s)", chose)
        return None
    if backend is None:
        return None
    os.environ["PYOPENGL_PLATFORM"] = backend
    applied = backend
    return backend
