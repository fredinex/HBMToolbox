"""The test process's display and GL settings, set before any test module loads.

Two things a GUI run needs settled before wx or PyOpenGL is first imported --
both are read once, at that import, and never again.

"""

from __future__ import annotations

import os

# One GL context API for the whole test process. PyOpenGL settles on one the
# first time it is imported, and a GUI run holds two kinds of context: the
# library's offscreen ones and wx's GLCanvas, both EGL. PyOpenGL is told
# before the first test module imports it. An application aligns itself
# (GlView.platform) -- this is the suite's own choice, and a caller's explicit
# setting still wins.
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

# What pyproject's ``pythonpath`` puts on this process's sys.path, for the
# processes a test starts too (``sys.executable -c "..."``), which inherit
# PYTHONPATH and nothing else.
_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_ROOT, os.path.join(_ROOT, "scripts")]
    + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

# The windows on X11, the display xvfb-run gives. xvfb-run sets DISPLAY and
# nothing else, and on a Wayland desktop GTK prefers the session's compositor
# -- it finds its socket even without WAYLAND_DISPLAY, and a desktop may export
# GDK_BACKEND=wayland -- so a run "under Xvfb" put its windows on the live
# desktop, in that desktop's sizes: a wx test's 3D view came out 59 px high and
# a label meant for under the pointer was put above it. Set outright, not by
# default: the session's own setting is the one this overrides, and the suite
# is run under Xvfb (without it, X11 is Xwayland).
if os.environ.get("DISPLAY"):
    os.environ["GDK_BACKEND"] = "x11"

    # No input method. The session's XMODIFIERS=@im=ibus reaches a window under
    # Xvfb as well: GTK loads im-ibus.so and connects to the *desktop's*
    # ibus-daemon over the session bus, whatever display the window is on. A test
    # process coming and going crashed that daemon (ibus 1.5.34, SIGSEGV, about
    # 20 times in a week of test runs), and typing on the desktop glitches each
    # time. No test types through an input method. Set here, before GTK starts,
    # so subprocesses a test starts inherit it too.
    os.environ["GTK_IM_MODULE"] = "gtk-im-context-simple"
    os.environ["XMODIFIERS"] = "@im=none"
