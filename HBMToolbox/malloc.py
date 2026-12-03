"""HBMToolbox.malloc -- give freed model memory back to the system.

A body model lives in numpy arrays of a few hundred kB to tens of MB, and
glibc's allocator keeps what they free instead of returning it:

* its mmap threshold is dynamic -- once an array allocated by ``mmap`` is
  freed, the threshold rises to that array's size (up to 32 MB), and every
  later array below it comes from the heap, where freeing it leaves a hole
  the process keeps;
* each thread that allocates gets an arena of its own (up to eight per
  core), and a load read in a worker thread leaves its arena behind.

A viewer holding THUMS, re-read three times, then four chat versions, a check,
two comparisons and an undo: 3.3 GB resident with the defaults, 1.3 GB with
:func:`tune_malloc` -- the live objects are the same, the difference was all
freed memory glibc kept. Closing the window: 3.0 GB left, 0.6 GB with it. The
cost is a page fault per large array, about 5 % on that run.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys

#: ``mallopt`` parameters (glibc ``malloc.h``).
_M_MMAP_THRESHOLD = -3
_M_ARENA_MAX = -8

#: Arrays from this size on get pages of their own, returned when freed. Setting
#: it at all switches the dynamic threshold off.
MMAP_THRESHOLD = 1 << 20
#: Arenas: one for the main thread, one shared by the workers.
ARENA_MAX = 2


def tune_malloc() -> bool:
    """Set glibc's allocator up for a long-running process that holds models.

    Call it first thing in ``main``, before threads start: an arena made
    before the call stays. Whether it took effect -- ``False`` off glibc
    (another libc, macOS, Windows), where it does nothing.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        mallopt = libc.mallopt
    except (OSError, AttributeError):
        return False
    mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    return bool(mallopt(_M_MMAP_THRESHOLD, MMAP_THRESHOLD)) and bool(
        mallopt(_M_ARENA_MAX, ARENA_MAX))


def trim() -> bool:
    """Give the free memory at the top and in the holes of glibc's heaps back to the system
    (``malloc_trim``), in every arena. For after a large transient job made of many small
    objects -- the lines of a big text file -- which the mmap threshold of
    :func:`tune_malloc` does not catch: a 380 MB CSV left 370 MB behind without it.
    Whether it ran; ``False`` off glibc, where it does nothing."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        malloc_trim = libc.malloc_trim
    except (OSError, AttributeError):
        return False
    malloc_trim.argtypes = (ctypes.c_size_t,)
    malloc_trim(0)
    return True
