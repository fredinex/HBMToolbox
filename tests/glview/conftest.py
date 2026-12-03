"""Borrow the distribution's PyOpenGL, so these run in the project's venv.

The GL half of :mod:`HBMToolbox.GlView` needs PyOpenGL, which is an extra and
not a dependency -- and on this stack the working build of it is the
distribution's rather than PyPI's. The library will not touch ``sys.path`` on
import (:mod:`HBMToolbox.GlView.system_packages` says why); its tests are an
application of it like any other, so they ask here.

Where there is no PyOpenGL to be had, the GL tests skip on the context fixture
they all take, and the numpy-only ones -- model, surface, camera -- run
regardless. That is the point of the split: most of this suite needs no
graphics card at all.
"""

from __future__ import annotations

from HBMToolbox.GlView import system_packages

system_packages.borrow("OpenGL")
