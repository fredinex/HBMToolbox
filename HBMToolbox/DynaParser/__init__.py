"""HBMToolbox.DynaParser — read, evaluate, and write LS-DYNA keyword input decks.

Quickstart
----------
>>> from HBMToolbox import DynaParser
>>> deck = DynaParser.read_string("*KEYWORD\\n*END\\n")
>>> deck.write_string()
'*KEYWORD\\n*END\\n'
"""

from __future__ import annotations

from .._version import __version__  # the one library version (repo-root VERSION)
from . import keywords as _keywords  # noqa: F401  (registers keyword classes)
from ._backend import active as active_backend
from ._backend import get_backend, rust_available, set_backend
from .compare import ComparisonReport, FileChanges, changed_files, compare, share_unchanged
from .core.registry import registered_classes as _registered_classes
from .io.reader import read, read_string, read_text
from .io.stamp import merge_coordinates, merge_coordinates_text
from .lint import StrayEmptyLine, find_stray_empty_lines
from .model.deck import Deck, Element

# Re-export every concrete keyword class (e.g. NodeKeyword, SectionShellKeyword,
# MatElastic, GroupKeyword) at the top level, so decks can be built without
# importing from the internal ...keywords.* modules. Generated from the registry
# so the public surface tracks the implemented keywords automatically.
_keyword_classes = _registered_classes()
globals().update(_keyword_classes)

__all__ = ["Deck", "Element", "read", "read_string", "read_text", "compare", "ComparisonReport",
           "changed_files", "FileChanges", "share_unchanged",
           "merge_coordinates", "merge_coordinates_text",
           "set_backend", "get_backend", "rust_available", "active_backend",
           "find_stray_empty_lines", "StrayEmptyLine",
           "__version__", *sorted(_keyword_classes)]
