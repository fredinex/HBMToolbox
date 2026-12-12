"""The time a meshing may take, and who hears how far it is.

Every long loop of the mesher asks :func:`over` now and then whether its time is up. The same
question tells the caller's ``progress`` what is being done (:func:`phase`), so a program that
shows it -- or ends the run by raising from it -- needs nothing handed through the stages.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

_run = threading.local()                       # each thread meshes for a caller of its own


@contextmanager
def reporting(progress):
    """``progress(text)`` hears of everything meshed inside, in this thread; ``None``: the
    one of an outer :func:`reporting` goes on hearing it (a mesher called by another)."""
    before = getattr(_run, "progress", None), getattr(_run, "text", "")
    if progress is not None:
        _run.progress = progress
    try:
        yield
    finally:
        _run.progress, _run.text = before


def phase(text: str) -> None:
    """What is done from here on."""
    _run.text = text
    over(None)


def over(deadline: float | None) -> bool:
    """Whether ``deadline`` (of :func:`time.perf_counter`; None: no limit) has passed."""
    progress = getattr(_run, "progress", None)
    if progress is not None:
        progress(getattr(_run, "text", ""))
    return deadline is not None and time.perf_counter() > deadline
