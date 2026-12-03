"""A load case of the validation catalogue, as data.

:class:`LoadCase` is one setup of one case -- Bouquet 1994's low-speed sternum
impact, say: where its master deck and its files are, what it evaluates (the
objects by role and name), against which tests, and the few numbers its notebook
sets by hand (evaluation time, contact-force threshold). Nothing in it is
specific to a case: a case's configuration file (:mod:`.config`) fills it in.
It reads the case's files lazily; it runs nothing.

What a case is evaluated *with* -- the HBM -- is a separate choice: the same
setup is run with THUMS or VIVA+, each with its own ID file named in its
``HBM_characteristics_<HBM>.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .catalogue import (
    CatalogueObject,
    HbmCharacteristics,
    MasterInfo,
    read_hbm_characteristics,
    read_master,
    read_objects,
)


@dataclass(frozen=True)
class ExperimentCurves:
    """Where a setup's test curves are and how the notebook scales them.

    The catalogue's raw force curves are column pairs without a header; the
    notebooks multiply time and value by fixed factors to get ms and kN
    (Bouquet: 1000 and 0.01, set in its case file), and so does
    :meth:`LoadCase.tests`. *count* is
    how many pairs are used (a file may carry more columns).
    """

    file: str
    count: int
    time_scale: float = 1.0
    value_scale: float = 1.0
    time_unit: str = "ms"
    value_unit: str = ""


@dataclass(frozen=True)
class LoadCase:
    """One setup of a catalogue load case.

    Attributes
    ----------
    name : str
        The setup, as the case's folders call it (``"Sternum_LS"``).
    root : Path
        The case's directory (the one holding the master decks).
    master : str
        The master deck of this setup, relative to *root*.
    hbm : str
        Which HBM it is evaluated with -- the ``<HBM>`` of
        ``data/metadata/HBM_characteristics_<HBM>.csv``.
    tests_spec : ExperimentCurves
        The test curves the score is made against (:meth:`tests` reads them).
    arcgen : str
        The ARCGen result for this setup, relative to ``data/experiment``.
    t_max : float
        Evaluation end, in the tests' time unit (Bouquet: 57 ms sternum, 36 ms
        pelvis), after the curves are aligned on the contact onset.
    force_threshold : float
        Contact-force level that marks the onset, in the tests' value unit
        (Bouquet: 0.01 kN).
    id_files : tuple of str
        The case's own definition files (environment, impactor), relative to
        ``data/metadata``; the HBM's comes from its characteristics.
    criteria : tuple of str
        What the setup evaluates beyond the force score (``"ribs"``,
        ``"chest_deflection"``).
    min_loading : float
        How long, in ms, the run must go on after settling (Bouquet: 50).
    case : str
        The name of the case it belongs to (``"bouquet_1994"``).
    roles : dict
        Role -> object name, the case's ``[objects]`` (``"contact"`` ->
        ``"HBM-to-hub-m"``); :meth:`role` resolves one.
    parameters : dict
        The setup's own values from its configuration (``region``, ``speed``).
    signals : dict
        Name -> :class:`~.signals.SignalSpec`, the case's ``[signals]``.
    evaluation : dict
        The case's ``[score]``, ``[levels]`` and ``[checks]`` tables, by name
        (see :func:`~.run.evaluate_run`).
    """

    name: str
    root: Path
    master: str
    hbm: str
    tests_spec: ExperimentCurves
    arcgen: str
    t_max: float
    force_threshold: float
    id_files: tuple[str, ...] = ()
    criteria: tuple[str, ...] = ()
    min_loading: float = 50.0
    case: str = ""
    roles: dict = field(default_factory=dict, compare=False)
    parameters: dict = field(default_factory=dict, compare=False)
    signals: dict = field(default_factory=dict, compare=False)
    evaluation: dict = field(default_factory=dict, compare=False)

    # -- paths ---------------------------------------------------------------- #

    @property
    def metadata_dir(self) -> Path:
        return Path(self.root) / "data" / "metadata"

    @property
    def experiment_dir(self) -> Path:
        return Path(self.root) / "data" / "experiment"

    @property
    def master_path(self) -> Path:
        return Path(self.root) / self.master

    @property
    def arcgen_path(self) -> Path:
        return self.experiment_dir / self.arcgen

    @property
    def results_dir(self) -> Path:
        """Where the case expects this setup's binouts (``sim_results/<name>``)."""
        return Path(self.root) / "sim_results" / self.name

    def binouts(self) -> list[Path]:
        """The binout files present for this setup, sorted (may be empty)."""
        return sorted(p for p in self.results_dir.glob("binout*") if p.is_file())

    # -- what the files say --------------------------------------------------- #

    @cached_property
    def master_info(self) -> MasterInfo:
        return read_master(self.master_path)

    @property
    def version(self) -> str | None:
        """The case version its master deck states (``"v1.1.3"``)."""
        return self.master_info.version

    @property
    def settling_ms(self) -> float:
        """The settling phase, in ms (the master deck's ``SetHBM``)."""
        try:
            return float(self.master_info.parameters["SetHBM"])
        except KeyError:
            raise ValueError(f"{self.master_path}: no SetHBM parameter") from None

    @cached_property
    def characteristics(self) -> HbmCharacteristics:
        return read_hbm_characteristics(
            self.metadata_dir / f"HBM_characteristics_{self.hbm}.csv")

    @property
    def settling_time(self) -> float:
        """The settling phase in the model's own time unit."""
        return self.settling_ms * 1e-3 / self.characteristics.time_unit

    @property
    def min_duration(self) -> float:
        """The shortest run that counts, in model time: settling + loading."""
        return (self.settling_ms + self.min_loading) * 1e-3 / self.characteristics.time_unit

    @cached_property
    def objects(self) -> dict[str, CatalogueObject]:
        """Every object the setup refers to, by name: the case's and the HBM's."""
        files = [self.metadata_dir / f for f in self.id_files]
        files.append(self.metadata_dir / self.characteristics.id_file)
        return read_objects(*files)

    def object(self, name: str) -> CatalogueObject:
        try:
            return self.objects[name]
        except KeyError:
            raise KeyError(f"{self.name}: no object {name!r}; defined: "
                           f"{', '.join(sorted(self.objects))}") from None

    def role(self, role: str) -> CatalogueObject:
        """The object the case's configuration gives *role* (``"contact"``)."""
        try:
            name = self.roles[role]
        except KeyError:
            raise KeyError(f"{self.case or self.name}: no object for role {role!r}; "
                           f"roles: {', '.join(sorted(self.roles)) or '(none)'}") from None
        return self.object(name)

    # -- the tests ------------------------------------------------------------ #

    def tests(self) -> list[np.ndarray]:
        """The test curves, ``(n, 2)`` each, scaled as the notebook scales them.

        NaN rows are dropped; nothing is cut (the score does that, at
        :attr:`t_max`).
        """
        import pandas as pd

        spec = self.tests_spec
        raw = pd.read_csv(self.experiment_dir / spec.file, header=None)
        if raw.shape[1] < 2 * spec.count:
            raise ValueError(f"{spec.file}: {raw.shape[1]} columns, "
                             f"{spec.count} curves need {2 * spec.count}")
        curves = []
        for i in range(spec.count):
            data = np.column_stack((raw[2 * i].to_numpy(float) * spec.time_scale,
                                    raw[2 * i + 1].to_numpy(float) * spec.value_scale))
            curves.append(data[~np.isnan(data).any(axis=1)])
        return curves

    def evaluate_run(self, binout=None):
        """Read and prepare a run of this setup -- see :func:`.run.evaluate_run`."""
        from .run import evaluate_run

        return evaluate_run(self, binout)

    def evaluate(self, binout=None, *, dtw: bool = True):
        """Evaluate a run completely -- see :func:`.report.evaluate`."""
        from .report import evaluate

        return evaluate(self, binout, dtw=dtw)

    def rate(self, cae, *, dtw: bool = True):
        """The catalogue's ellipse score of *cae* against this setup's tests.

        *cae* is the simulated curve, ``(time, value)`` or ``(n, 2)``, aligned
        on the contact onset and in the tests' units. See
        :func:`HBMToolbox.ObjectiveRatings.arcgen_ellipse.arc_length_ellipse`.
        """
        from ..ObjectiveRatings.arcgen_ellipse import arc_length_ellipse

        return arc_length_ellipse(self.tests(), cae, arcgen=self.arcgen_path,
                                  score_code=self.root, t_max=self.t_max, dtw=dtw)

    def check_files(self) -> list[str]:
        """What the setup needs and cannot find -- empty when all is there."""
        missing = []
        needed = [self.master_path, self.arcgen_path, self.experiment_dir / self.tests_spec.file,
                  self.metadata_dir / f"HBM_characteristics_{self.hbm}.csv",
                  self.metadata_dir / "score_calculation.py"]
        needed += [self.metadata_dir / f for f in self.id_files]
        for path in needed:
            if not path.is_file():
                missing.append(str(path))
        if not missing:
            id_file = self.metadata_dir / self.characteristics.id_file
            if not id_file.is_file():
                missing.append(str(id_file))
        if not missing:
            for role, name in self.roles.items():
                if name not in self.objects:
                    missing.append(f"object {name!r} (role {role!r})")
        return missing
