"""Aligning PyOpenGL's platform with wx's, without a window at all.

:func:`~HBMToolbox.GlView.platform.align`'s "already imported" branch is
tested against this session's own state -- ``tests/glview/conftest.py``
borrows PyOpenGL for the whole run, so it is *always* already imported by the
time this file's tests execute, which is the scenario worth pinning here. The
other branch -- caught before the very first import -- is what an
application's start-up tests in a subprocess; a unit test reaches it by
removing ``OpenGL`` from ``sys.modules`` for the duration of one test only.
"""

from __future__ import annotations

import sys

import pytest
from HBMToolbox.GlView import platform

# --------------------------------------------------------------------------- #
# Reading a toolkit's own answer
# --------------------------------------------------------------------------- #

def test_wx_backend_never_raises_whether_or_not_wx_is_here():
    # Answers a real "egl"/"glx" where wx.glcanvas is importable and there is
    # a build to read, None otherwise -- either way, not an exception.
    assert platform.wx_backend() in (None, "egl", "glx")


# --------------------------------------------------------------------------- #
# Acting on it
# --------------------------------------------------------------------------- #

@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """Every test starts with no ``PYOPENGL_PLATFORM`` and nothing remembered."""
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.setattr(platform, "applied", None)


def test_an_explicit_override_is_left_alone():
    """The one already in the environment outranks every guess, always -- it
    is the way round a machine this reads wrongly, and a guess that cannot be
    overridden is worse than no guess."""
    import os

    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    assert platform.align("glx") is None
    assert os.environ["PYOPENGL_PLATFORM"] == "osmesa"
    assert platform.applied is None


def test_a_backend_that_cannot_be_told_leaves_the_environment_alone():
    import os

    assert platform.align(None) is None
    assert "PYOPENGL_PLATFORM" not in os.environ


def test_aligning_sets_the_variable_and_remembers_it(monkeypatch):
    # As below: reaching the branch this pins needs OpenGL not yet imported,
    # which this session's own conftest has already made untrue.
    monkeypatch.delitem(sys.modules, "OpenGL", raising=False)
    import os

    assert platform.align("egl") == "egl"
    assert os.environ["PYOPENGL_PLATFORM"] == "egl"
    assert platform.applied == "egl"


def test_aligning_after_opengl_is_already_imported_is_a_no_op():
    # This session's own conftest borrows PyOpenGL for the whole run, so by
    # the time this test executes "OpenGL" is always already in sys.modules
    # -- which is exactly the state worth pinning here.
    assert "OpenGL" in sys.modules
    import os

    assert platform.align("egl") is None
    assert "PYOPENGL_PLATFORM" not in os.environ
    assert platform.applied is None


def test_aligning_before_opengl_is_imported_reaches_the_early_branch(monkeypatch):
    # The one PyOpenGL actually needs this ahead of: caught here by removing
    # it from sys.modules for the duration of this test alone, since this
    # session has genuinely imported it already.
    monkeypatch.delitem(sys.modules, "OpenGL", raising=False)
    import os

    assert platform.align("glx") == "glx"
    assert os.environ["PYOPENGL_PLATFORM"] == "glx"


def test_a_mismatch_after_the_fact_is_logged_and_not_raised(caplog):
    from OpenGL import platform as gl_platform

    chose = type(gl_platform.PLATFORM).__module__.rsplit(".", 1)[-1]
    other = "glx" if chose != "glx" else "egl"
    with caplog.at_level("WARNING"):
        assert platform.align(other) is None       # never raises
    assert "blank" in caplog.text


def test_an_agreement_after_the_fact_is_quiet(caplog):
    from OpenGL import platform as gl_platform

    chose = type(gl_platform.PLATFORM).__module__.rsplit(".", 1)[-1]
    with caplog.at_level("WARNING"):
        assert platform.align(chose) is None
    assert not any(record.levelname == "WARNING" for record in caplog.records)
