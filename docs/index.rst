pyHBMToolbox
============

A Python library to **read, evaluate, and write LS-DYNA keyword input decks**,
with a focus on large Human Body Models (HBM).

Status
------

Active development. The core engine (reader, writer, registry, round-trip test
harness) is in place, with bulk keywords (``*NODE`` / ``*ELEMENT_*``) stored
columnar in numpy and an optional Rust backend accelerating read and write;
keyword families are being added phase by phase per
``HBMToolbox/DynaParser/planning.txt``.

The library has four parts:

:doc:`DynaParser <guide/dynaparser>`
    Read, query, edit and write LS-DYNA keyword decks.

:doc:`Tools <guide/tools>`
    Work on a model: result readers (``binout``, ``d3plot``), mesh smoothing,
    kriging morphing, mirroring, projection, :doc:`quality and penetration checks
    <guide/checks>`, :doc:`solver health <guide/health>`,
    :doc:`mass properties <guide/mass>`, and export to STL / OBJ /
    USD / Blender.

:doc:`InjuryExtractor <guide/injury>`
    Injury criteria from the results: HIC, BrIC, CSDM, MPS, PVP, rib fracture,
    section forces and the Tibia Index.

:doc:`ObjectiveRatings <guide/ratings>`
    How well a simulated curve matches a measured one: ISO/TS 18571, the rating a
    Euro NCAP virtual-testing dossier is graded on, and the ellipse score of the
    OpenVT / HBM4VT catalogue.

:doc:`Validation <guide/validation>`
    The load cases of a validation catalogue, one general evaluation configured
    per case by a TOML file -- Bouquet 1994 first: the case's files, objects,
    tests and settling time, rated with its own score.

``Tools``, ``InjuryExtractor`` and ``ObjectiveRatings`` build on ``DynaParser``,
never the other way round. The :doc:`command-line scripts <guide/scripts>` are thin front-ends over
all three, and the :doc:`agentic workflow <guide/agent>` lets a language model
drive the library through an MCP server: change a model by asking for it.

Quickstart
----------

.. code-block:: python

   from HBMToolbox import DynaParser

   deck = DynaParser.read("model.k")
   print(deck.unsupported_names)   # keywords not yet supported
   deck.write("model_out.k")       # written in canonical keyword order

Design
------

See the :doc:`guide/overview` and the project plan in
``HBMToolbox/DynaParser/planning.txt``:

- one class per keyword, backed by a shared field/card engine;
- only supported keywords are read and exported; unsupported keywords are
  collected for later implementation;
- bulk keywords stored columnar (typed numpy arrays); nodal coordinates exposed
  as numpy arrays with geometric operators;
- two interchangeable parser backends (pure-Python and an optional Rust
  extension) that produce identical decks; see :doc:`guide/overview`;
- include-structure aware (structured and flat export);
- a data-driven, per-keyword round-trip test corpus.

Contents
--------

.. toctree::
   :maxdepth: 2

   guide/overview
   guide/dynaparser
   guide/tools
   guide/checks
   guide/health
   guide/mass
   guide/injury
   guide/ratings
   guide/validation
   guide/scripts
   guide/agent
   api/index
   references

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
