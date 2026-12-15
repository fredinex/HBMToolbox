DynaParser
==========

.. automodule:: HBMToolbox.DynaParser
   :members:

Comparing and linting
---------------------

.. The package re-exports compare() as ``HBMToolbox.DynaParser.compare``, which
   collides with this module's own name -- so the module is rendered without an
   index entry and its members are documented one by one under it.

.. automodule:: HBMToolbox.DynaParser.compare
   :no-index:

.. currentmodule:: HBMToolbox.DynaParser.compare

.. autofunction:: compare

.. autoclass:: ComparisonReport
   :members:

.. autoclass:: Difference
   :members:

.. autodata:: DEFAULT_EPS

.. automodule:: HBMToolbox.DynaParser.lint
   :members: find_stray_empty_lines, StrayEmptyLine, stray_blank

.. automodule:: HBMToolbox.DynaParser.textindex
   :members: keyword_index, KeywordIndex, block_label, BlockLabel, label_blocks, label_limit,
             block_fields, field_at, FieldInfo, header_line, align_card,
             find_references, Reference

.. automodule:: HBMToolbox.DynaParser.textcheck
   :members: block_problems, id_problems, Problem, keyword_template, keyword_names, BULK_BYTES,
             MAX_PROBLEMS
