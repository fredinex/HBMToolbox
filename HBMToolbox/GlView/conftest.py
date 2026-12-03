"""Do not collect the GL modules where there is no PyOpenGL to import them.

``--doctest-modules`` imports every module under ``testpaths``, and this
package's upper half imports PyOpenGL at module level -- deliberately, because
a module that pretends to work without its graphics library only fails later
and further away. PyOpenGL is an extra rather than a dependency, so a fresh
clone has none, and without this the whole suite fails to *collect* rather than
skipping four files.

The numpy-only half -- model, surface, camera, picking -- is collected as
usual, and it is most of the package.
"""

from __future__ import annotations

#: The modules that cannot be imported without PyOpenGL. Named rather than
#: discovered, so that a new module has to say which half it is in.
_NEEDS_GL = ("axes.py", "gl.py", "marker.py", "overlay.py", "probe.py",
             "scene.py")
collect_ignore: list[str] = []


def _importable(name: str) -> bool:
    try:
        __import__(name)
    except Exception:                         # noqa: BLE001 -- a probe
        return False
    return True


if not _importable("OpenGL"):
    collect_ignore += list(_NEEDS_GL)
