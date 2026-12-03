"""HBMToolbox -- tools for Human Body Models.

Modules are imported from this package, e.g.::

    from HBMToolbox import DynaParser

* :mod:`HBMToolbox.DynaParser` -- read, evaluate and write LS-DYNA keyword decks.
* :mod:`HBMToolbox.Tools` -- post-processing (the ``binout`` reader).
* :mod:`HBMToolbox.InjuryExtractor` -- brain-injury criteria (HIC, BrIC, CSDM).
* :mod:`HBMToolbox.malloc` -- :func:`~HBMToolbox.malloc.tune_malloc` for a long-running process.
"""

from __future__ import annotations

from ._version import __version__

__all__ = ["__version__"]
