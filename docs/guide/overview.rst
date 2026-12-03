Overview
========

Reading and writing
-------------------

``DynaParser.read(path)`` (or ``DynaParser.read_string(text)``) parses a deck
into a :class:`~HBMToolbox.DynaParser.model.deck.Deck`. The reader splits the
input into keyword blocks and resolves each to a keyword class via the registry.

Only **supported** keywords are kept and exported. Unsupported keywords are
collected on ``deck.unsupported`` (summarised by ``deck.unsupported_names``) so
they can be implemented later, and are otherwise ignored by the writer.

Export order
------------

The writer emits keywords in a fixed **canonical order** (see
``HBMToolbox/DynaParser/planning.txt`` section 6), not their input order. The
sort is stable, so keywords of the same type retain their relative (insertion)
order. Each ``*MAT_*`` and each ``*PART`` is written under its own keyword line.
Optionally, a ``$`` comment banner can be emitted before each section
(``Deck.write(path, section_comments=True)``).

Parser backend
--------------

The parser has two interchangeable backends that produce **identical** decks: the
pure-Python implementation and an optional Rust extension
(``HBMToolbox.DynaParser._dynaparser_rs``, built with maturin). The Rust backend
is the default when the compiled extension is available; it accelerates the hot
path -- splitting the file into keyword blocks and parsing/formatting the bulk
``*NODE`` / ``*ELEMENT_*`` tables -- while the shared object model, keyword
classes and everything non-bulk stay in Python.

The backend is resolved per call in this priority order: an explicit ``backend=``
argument, then :func:`~HBMToolbox.DynaParser.set_backend`, then the
``HBMTOOLBOX_BACKEND`` environment variable, then the built-in default. Accepted
values are ``"python"``, ``"rust"`` and ``"rust:strict"``. Plain ``"rust"`` (and
the default) **fall back to Python** when the extension is not built or a parse
fails; ``"rust:strict"`` raises instead (used in tests to force the Rust path).

.. code-block:: python

   from HBMToolbox import DynaParser

   DynaParser.rust_available()        # is the compiled extension importable?
   DynaParser.active_backend()        # "rust" or "python" -- what will be used
   deck = DynaParser.read("model.k", backend="python")   # per-call override
   DynaParser.set_backend("python")   # process-wide override (None = default)

Both ``read``/``read_string`` and ``Deck.write``/``write_string`` honour the
selected backend, and the Rust read/write is byte-for-byte identical to the
Python path (enforced by a conformance test suite).

Round-trip testing
------------------

The parser's fidelity rests on a data-driven corpus under ``tests/data/`` -- one
``.k`` file per keyword family (``tests/data/keywords/``) plus whole decks
(``tests/data/decks/``). The suite discovers them by glob and parametrizes a test
per file, so **dropping a keyfile in adds its tests with no code changes**
(``planning.txt`` section 10). Each file is held to two invariants:

**Fidelity** -- read then write must reproduce the source. The comparison is a
*normalized text* one (trailing whitespace, line endings and trailing blank lines
ignored), not byte-exact, because a faithful parser may legitimately re-pad a
field to its canonical width or regenerate a comment banner -- cosmetic
reformatting that is not a change to the model. Keyword *order* does count, so the
corpus files are kept in the writer's canonical order; where the order itself may
differ, the value-level
:meth:`~HBMToolbox.DynaParser.model.deck.Deck.compare` is the order-independent
counterpart (it matches entities by identity, see :doc:`dynaparser`).

**Idempotency** -- the writer's output must be a fixed point: write a deck, read
it back, write it again, and the text is **byte-identical**. This is what pins the
canonical form down; once through the writer, nothing cosmetic is left to drift.

On top of these, a **backend-conformance** suite runs the same corpus through the
Rust reader in ``rust:strict`` mode and requires its ``write_string()`` to be
byte-identical to the Python read, with the bulk ``*NODE`` / ``*ELEMENT_*`` arrays
equal element-by-element (dtypes included). That equivalence is what earns the
Rust backend its place as the default (see `Parser backend`_ above).
