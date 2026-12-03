"""HBMToolbox.Results -- a simulation's result files: found, read once, put on a mesh.

LS-DYNA writes a run into one directory; this package finds what is in it and
reads it for whoever shows it, without a window:

* :mod:`~HBMToolbox.Results.run` -- :func:`~HBMToolbox.Results.run.discover`
  finds a run's files (deck, d3plot and binout families, d3hsp, messag, curve
  files); :class:`~HBMToolbox.Results.run.Run` carries its unit system, time
  shift, id offset and occupant and turns its times into seconds.
* :mod:`~HBMToolbox.Results.detect` -- what a run's files suggest about its
  unit system before anyone states it.
* :mod:`~HBMToolbox.Results.states` -- a run's state times (the d3plot's, else
  the binout's ``glstat``).
* :mod:`~HBMToolbox.Results.store` -- :class:`~HBMToolbox.Results.store.Results`
  opens each run's d3plot once and shares the reader;
  :class:`~HBMToolbox.Results.store.RunGeometry` is a run's mesh as a
  :class:`HBMToolbox.GlView.model.Model` with its states mapped onto it, read
  ahead.
* :mod:`~HBMToolbox.Results.fringe` -- one quantity per element in a chosen
  unit system, and the elements the solver deleted.
* :mod:`~HBMToolbox.Results.links` -- the element and node ids of some parts,
  so a binout's ``elout`` / ``nodout`` / ``matsum`` entities can be told as
  theirs.

Imported by module (``from HBMToolbox.Results import run``); nothing is
re-exported, and importing the package imports nothing.
"""
