"""HBMToolbox.Curves -- curves out of LS-DYNA results and files, and what is done with them.

Sources, each offered as a tree of branches, variables and entities:

* :mod:`~HBMToolbox.Curves.tree` -- an opened binout as a lazily built tree
  (branch, result variable, entity) and the reading of one curve from it;
* :mod:`~HBMToolbox.Curves.csvfile` -- a CSV or text file of columns, offered the
  same way;
* :mod:`~HBMToolbox.Curves.keyword` -- the ``*DEFINE_CURVE`` / ``*DEFINE_TABLE``
  cards of a keyword deck.

Operations on curves (numpy only):

* :mod:`~HBMToolbox.Curves.crossplot` -- two curves on common sampling points,
  and one plotted against the other;
* :mod:`~HBMToolbox.Curves.calculate` -- resultant, sum, difference, product,
  derivative, integral;
* :mod:`~HBMToolbox.Curves.processing` -- a time range, explicit resampling,
  amplitude spectra;
* :mod:`~HBMToolbox.Curves.unitconv` -- a curve restated in another unit system;
* :mod:`~HBMToolbox.Curves.criteria` -- HIC and BrIC of curves, by
  :mod:`HBMToolbox.InjuryExtractor`;
* :mod:`~HBMToolbox.Curves.rating` -- a simulation curve rated against a test
  curve (ISO/TS 18571), by :mod:`HBMToolbox.ObjectiveRatings`.

Most operations take plain arrays; the few that take a curve (``rating``,
``criteria.hic_of``, ``unitconv.convert_curve``) want anything with ``shown_x`` /
``shown_y`` arrays -- the data as shown: filtered, scaled, shifted. Imported by module
(``from HBMToolbox.Curves import tree``); nothing is re-exported, and importing
the package imports no plotting or window toolkit.
"""
