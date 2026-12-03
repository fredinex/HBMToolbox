"""Borrowing a compiled extension from the distribution's own Python.

wxPython publishes no Linux wheels on PyPI and a distribution's PyOpenGL is
often the only one built against the local GL stack, so neither is reliably in
a project's virtual environment -- while the distribution's interpreter carries
both. Where the two are the same CPython minor version, which is what makes
borrowing a compiled extension work at all, putting that ``site-packages`` on
``sys.path`` is enough.

**Nothing here runs on import.** A library that rearranges ``sys.path`` when it
is imported does it to every program that imports it, including ones that had
their own answer; an application knows whether it wants this and says so. The
applications in ``scripts/`` call it before they build a window, and the
library's own tests call it before they ask for a context.
"""

from __future__ import annotations

import sys
from pathlib import Path


def missing(*names: str) -> list[str]:
    """Which of *names* will not import here.

    Every exception, not only :class:`ImportError`: a wx that finds no display
    raises something else entirely, and a caller asking what is missing wants
    an answer rather than that exception.
    """
    absent = []
    for name in names:
        try:
            __import__(name)
        except Exception:                     # noqa: BLE001 -- reported
            absent.append(name)
    return absent


def borrow(*names: str) -> str | None:
    """Make *names* importable from the distribution's ``site-packages``.

    Returns the path that was added, or ``None`` -- both when nothing was
    missing and when no candidate directory supplied what was. The path is
    taken back off again if it did not: a directory that carries wx but not
    PyOpenGL is not the answer to a missing PyOpenGL, and reporting it as one
    sends the next reader looking in the wrong place.
    """
    if not names or not missing(*names):
        return None

    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for candidate in (Path("/usr/lib") / version / "site-packages",
                      Path("/usr/lib64") / version / "site-packages"):
        if not candidate.is_dir() or str(candidate) in sys.path:
            continue
        sys.path.append(str(candidate))
        if not missing(*names):
            return str(candidate)
        sys.path.remove(str(candidate))
    return None
