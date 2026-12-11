"""HBMToolbox.GlView -- drawing an LS-DYNA mesh with plain OpenGL.

A renderer with no toolkit in it, for whichever window or offscreen context draws. It turns a
parsed deck into flat numpy arrays, works out the surface those cells actually
show, and draws that surface through a core-profile 3.3 context that somebody
else owns -- a ``wx.glcanvas``, an offscreen EGL context in a test, whatever
the application has. **This package never makes a window and never imports a
toolkit.** What to draw is here; where to put it is the application's.

Why it is not VTK, shortly: VTK
embedded in a wx window failed four different ways on this stack, every one of
them at the handover of a window and a GL context that belong to the toolkit.
A renderer drawing into a context the toolkit made for itself has nothing to
hand over.

The layering, outermost first::

    scene     GL buffers, shaders, the draw passes, the id pass
    picking   which cell, element, part or node is there
    axes      the orientation triad in the corner
    overlay   things drawn in the plane of the screen
    gl        shaders, buffers and vertex arrays, over PyOpenGL
    interaction  what the mouse means: camera gesture, click, box (no GL)
    camera    a parallel camera, orbit / pan / spin / zoom, standard views
    surface   cell soup -> the triangles that are actually visible
    model     a parsed deck -> flat numpy arrays

The cross section is split the same way: :mod:`.section` cuts a model with a
plane (numpy), :mod:`.section_layer` draws the cut.

Beside the layers, two more modules with no GL in them: :mod:`.diff` puts a
working copy and its original into one model to draw (what moved, by how
much, what is new, what went), and :mod:`.remote` is the wire over which
another process -- the MCP server -- drives a running viewer.

**The bottom three are numpy and nothing else**, which is what lets them be
tested without a display, run in a worker thread, and be imported by a program
that has no GL at all. Everything above them needs PyOpenGL, which is an extra
(``pip install 'HBMToolbox[gl]'``) rather than a dependency -- so the names in
this module are resolved lazily, and asking for :class:`Model` on a machine
with no GL is not an error.

No window toolkit is imported here. The widget that owns a GL context is the
application's; :mod:`~HBMToolbox.GlView.interaction` is the mouse rule a canvas
drives a camera with, and has no toolkit in it, so any toolkit's canvas can use
it.

Using it, in the order an application does::

    from HBMToolbox.GlView import Model, Scene, read

    model = read("model.k")            # or read(..., part_ids=[...])
    scene = Scene(picking=False)       # picking costs a pass; ask for it
    scene.initialise()                 # with a GL context current
    scene.set_model(model)
    scene.set_field(values_per_cell)   # CSDM, MPS, PVP: a fringe and a legend
    scene.draw(width, height)

Where PyOpenGL is the distribution's rather than the environment's, an
application says so before any of this::

    from HBMToolbox.GlView import system_packages
    system_packages.borrow("OpenGL")

And where wx makes its context on a different windowing API than PyOpenGL
guesses from the session (wx decides at compile time),
:mod:`~HBMToolbox.GlView.platform` settles it -- before ``OpenGL`` is
imported, and ``borrow`` imports what it checks for, so in this order::

    from HBMToolbox.GlView import platform, system_packages
    system_packages.borrow("wx")
    platform.align(platform.wx_backend())
    system_packages.borrow("OpenGL")
"""

from __future__ import annotations

from .._version import __version__  # the one library version (repo-root VERSION)

#: What each lazily-imported name lives in. Kept as data rather than as
#: imports so that this package can be imported -- and :class:`Model` used --
#: where PyOpenGL is not installed.
_LAZY = {
    "Axes": "axes",
    "Badge": "overlay",
    "Legend": "overlay",
    "Marker": "marker",
    "marker": None,
    "OffscreenContext": "offscreen",
    "OffscreenError": "offscreen",
    "RubberBand": "overlay",
    "Scene": "scene",
    "ShaderError": "gl",
    "axes": None,
    "gl": None,
    "offscreen": None,
    "overlay": None,
    "platform": None,
    "probe": None,
    "scene": None,
    "SectionLayer": "section_layer",
    "section_layer": None,
    "symbols": None,
}

# Toolkit-free and GL-free: eager, because they cost nothing and because a
# caller that only wants the arrays should not have to know this file exists.
from . import field, interaction, platform, png, text  # noqa: E402
from .camera import STANDARD_VIEWS, Camera  # noqa: E402
from .interaction import Gestures  # noqa: E402
from .model import Builder, Model, build, concat, read  # noqa: E402
from .picking import TARGETS, Hit, Picker  # noqa: E402
from .section import Cutter, LagrangeSection, Section, cut  # noqa: E402
from .surface import Surface, extract  # noqa: E402

__all__ = [
    "Axes", "Badge", "Builder", "Camera", "Gestures", "Hit", "Legend", "Model",
    "OffscreenContext",
    "OffscreenError", "Picker", "RubberBand", "STANDARD_VIEWS", "Scene",
    "Cutter", "LagrangeSection", "Marker", "Section",
    "SectionLayer",
    "ShaderError", "Surface", "cut",
    "TARGETS", "__version__", "build", "concat", "extract", "field", "interaction",
    "platform", "png", "read",
    "system_packages", "text",
]


def __getattr__(name: str):
    """Resolve the GL-side names on first use.

    So that ``import HBMToolbox.GlView`` works without PyOpenGL, and the
    ImportError -- when it comes -- names the thing that was asked for rather
    than arriving at the import of a package the caller wanted for its arrays.
    """
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f".{_LAZY[name] or name}", __name__)
    return module if _LAZY[name] is None else getattr(module, name)


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LAZY))
