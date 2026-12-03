"""Sphinx configuration for the HBMToolbox documentation.

API pages are generated from the source docstrings (NumPy style) via autodoc +
napoleon. The package is imported directly from the repo root (no install
needed), mirroring the project's ``pythonpath = ["."]`` test setup.
"""

from __future__ import annotations

import os
import sys
from datetime import date

# Make the package importable (repo root holds the HBMToolbox/ package).
sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------
project = "HBMToolbox"
author = "Dirk Fressmann"
copyright = f"{date.today().year}, {author}"

try:
    from HBMToolbox import __version__ as release  # the single library version
except Exception:  # noqa: BLE001 -- docs must build even if import is partial
    release = ""
version = release

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",       # pull docstrings from the source
    "sphinx.ext.autosummary",   # generate per-module summary tables
    "sphinx.ext.napoleon",      # understand NumPy-style docstrings
    "sphinx.ext.viewcode",      # add "[source]" links to the rendered API
    "sphinx.ext.intersphinx",   # cross-link to numpy / python docs
    "sphinx.ext.doctest",       # the docstring examples are doctests
    "sphinx.ext.mathjax",       # render the criteria formulas as maths
]

# MathJax is fetched from its CDN when a page is *viewed*, so the built HTML needs
# a network connection to typeset the formulas. To render them into the pages at
# build time instead, install a LaTeX toolchain (latex + dvisvgm) and swap
# "sphinx.ext.mathjax" above for "sphinx.ext.imgmath".

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"  # render type hints in the parameter list
napoleon_numpy_docstring = True
napoleon_google_docstring = False
# Render "Attributes" sections as :ivar: field lists rather than separate
# attribute objects, so they don't collide with the autodoc-generated ones.
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# Deck is re-exported at both HBMToolbox.DynaParser.Deck and
# HBMToolbox.DynaParser.model.deck.Deck; suppress the ambiguous-ref warning.
suppress_warnings = ["ref.python"]

# -- HTML output -------------------------------------------------------------
html_theme = "furo"
html_title = "HBMToolbox"
html_static_path = ["_static"]
