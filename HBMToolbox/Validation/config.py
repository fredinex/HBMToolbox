"""A catalogue load case described by a configuration file.

The evaluation is general; what makes it *one* case is a TOML file. The library
ships one per case it knows (``HBMToolbox/Validation/cases/<name>.toml``, see
:func:`builtin_cases`); a case not shipped is described by a file of the same
form anywhere, passed by path.

The format
----------

``[case]``
    ``name`` (required), ``title``, ``catalogue``, ``default_hbm`` (the
    ``<HBM>`` of ``HBM_characteristics_<HBM>.csv`` used when none is asked for),
    ``id_files`` (the case's own Dynasaur definition files under
    ``data/metadata``), ``min_loading_ms`` (how long a run must go on after
    settling; default 50).
``[objects]``
    Roles the evaluation needs, mapped to object names of the definition files
    (``contact = "HBM-to-hub-m"``). Any role name is allowed; the evaluation
    asks for the ones it uses.
``[defaults]``
    Setup values every setup takes unless it sets its own; tables (``tests``)
    are merged key by key.
``[signals.<name>]``
    What to read from a run's binout and how to make a curve of it -- see
    :mod:`.signals` (``branch``, ``object`` / ``objects`` by role,
    ``components``, ``combine``, ``quantity``, ``zero``, ``sign``, ``filter =
    { cfc, method }``, ``when``).
``[score]``
    ``signal`` rated against the tests, ``onset`` the signal whose crossing of
    the setup's ``force_threshold`` aligns it.
``[levels]``
    ``signal``, ``unit``, ``top``, ``step``, ``count`` (the levels), ``start``
    (the signal whose first non-zero sample starts every window), ``when``.
``[checks]``
    ``duration_signal`` and ``duration_tolerance_ms``; ``added_mass = { signal,
    at = "first" | "last" | "max", limit_percent }``.
``[strains.<name>]``, ``[risk.<name>]``
    How a part group's shell strains become one value per part, and the risk
    function on them -- see :mod:`.strains`.
``[reference]``
    ``file`` (Dynasaur's output CSV of a run, braces as below plus ``{hbm}``)
    and ``<signal> = "group/name/column"`` per signal to compare -- see
    :mod:`.reference`.
``[setup.<name>]``, one per setup
    ``master`` (the master deck, relative to the case directory), ``arcgen``
    (under ``data/experiment``), ``tests`` (a table: ``file`` under
    ``data/experiment``, ``count`` curves, ``time_scale``, ``value_scale``,
    ``time_unit``, ``value_unit``), ``t_max`` (evaluation end, tests' time
    unit), ``force_threshold`` (contact onset, tests' value unit), ``criteria``
    (what the setup evaluates beyond the score), ``min_loading_ms``. Other keys
    are the setup's own parameters (``region = "Sternum"``), kept in
    :attr:`~.LoadCase.parameters`.

Strings may name any key of the setup -- its own parameters, or ``setup`` for
its name -- in braces: ``"00_Master_Hub_{setup}.k"``. Unknown keys in
``[case]`` and in a setup's ``tests`` table are errors, so a typo does not pass
silently.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .loadcase import ExperimentCurves, LoadCase
from .signals import SignalSpec, signal_spec
from .strains import risk_spec, strain_spec

#: Where the shipped case files are.
CASES_DIR = Path(__file__).resolve().parent / "cases"

_CASE_KEYS = {"name", "title", "catalogue", "default_hbm", "id_files", "min_loading_ms"}
_SETUP_KEYS = {"master", "arcgen", "tests", "t_max", "force_threshold", "criteria",
               "min_loading_ms"}
_REQUIRED = ("master", "arcgen", "tests", "t_max", "force_threshold")
_TEST_KEYS = {"file", "count", "time_scale", "value_scale", "time_unit", "value_unit"}


class CaseConfigError(ValueError):
    """A case file that cannot be used; the message names the file and the key."""


def builtin_cases() -> tuple[str, ...]:
    """The names of the case files shipped with the library."""
    return tuple(sorted(p.stem for p in CASES_DIR.glob("*.toml")))


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _fill(value, params: dict, where: str):
    if isinstance(value, str):
        try:
            return value.format_map(params)
        except KeyError as exc:
            raise CaseConfigError(f"{where}: {{{exc.args[0]}}} names no key of the setup") from None
    if isinstance(value, dict):
        return {k: _fill(v, params, where) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, params, where) for v in value]
    return value


@dataclass(frozen=True)
class CaseConfig:
    """A load case as its configuration file describes it.

    Attributes
    ----------
    name, title, catalogue : str
        From ``[case]``.
    source : Path
        The file it was read from.
    default_hbm : str or None
        The HBM a setup is evaluated with when none is asked for.
    id_files : tuple of str
        The case's own definition files.
    min_loading_ms : float
        Case default of the setups' minimum loading time.
    objects : dict
        Role -> object name (``[objects]``).
    setups : dict
        Setup name -> its values, defaults merged in and braces filled.
    """

    name: str
    source: Path
    title: str = ""
    catalogue: str = ""
    default_hbm: str | None = None
    id_files: tuple[str, ...] = ()
    min_loading_ms: float = 50.0
    objects: dict = field(default_factory=dict)
    setups: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)

    def setup(self, root, name: str, hbm: str | None = None) -> LoadCase:
        """Setup *name* of the case unpacked at *root*, evaluated with *hbm*.

        Raises
        ------
        KeyError
            If the case has no such setup.
        CaseConfigError
            If no HBM is given and the case names no ``default_hbm``.
        """
        try:
            values = self.setups[name]
        except KeyError:
            raise KeyError(f"{self.name}: no setup {name!r}; there are "
                           f"{', '.join(sorted(self.setups))}") from None
        hbm = hbm or self.default_hbm
        if not hbm:
            raise CaseConfigError(f"{self.source}: no HBM given and no default_hbm")
        t = values["tests"]
        tests = ExperimentCurves(t["file"], int(t["count"]), float(t.get("time_scale", 1.0)),
                                 float(t.get("value_scale", 1.0)), str(t.get("time_unit", "")),
                                 str(t.get("value_unit", "")))
        params = {k: v for k, v in values.items() if k not in _SETUP_KEYS}
        return LoadCase(name, Path(root), values["master"], hbm, tests, values["arcgen"],
                        float(values["t_max"]), float(values["force_threshold"]),
                        tuple(self.id_files), tuple(values.get("criteria", ())),
                        float(values.get("min_loading_ms", self.min_loading_ms)),
                        case=self.name, roles=dict(self.objects), parameters=params,
                        signals=dict(self.signals), evaluation=dict(self.evaluation))

    def load(self, root, hbm: str | None = None) -> dict[str, LoadCase]:
        """Every setup of the case unpacked at *root*, by name."""
        return {name: self.setup(root, name, hbm) for name in self.setups}


def read_config(case) -> CaseConfig:
    """Read a case file: a path, or the name of a shipped one (:func:`builtin_cases`)."""
    path = Path(case)
    if not path.suffix and not path.exists():
        path = CASES_DIR / f"{case}.toml"
        if not path.is_file():
            raise FileNotFoundError(f"no case file {case!r}; shipped: "
                                    f"{', '.join(builtin_cases()) or '(none)'}")
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise CaseConfigError(f"{path}: {exc}") from None

    case_table = data.get("case", {})
    unknown = set(case_table) - _CASE_KEYS
    if unknown:
        raise CaseConfigError(f"{path}: unknown key(s) in [case]: {', '.join(sorted(unknown))}")
    if "name" not in case_table:
        raise CaseConfigError(f"{path}: [case] needs a name")
    extra = set(data) - {"case", "objects", "defaults", "setup", "signals", "score",
                         "levels", "checks", "reference", "strains", "risk"}
    if extra:
        raise CaseConfigError(f"{path}: unknown table(s): {', '.join(sorted(extra))}")
    objects = {str(k): str(v) for k, v in data.get("objects", {}).items()}
    signals: dict[str, SignalSpec] = {}
    for name, table in data.get("signals", {}).items():
        try:
            spec = signal_spec(name, table, f"{path}: [signals.{name}]")
        except ValueError as exc:
            raise CaseConfigError(str(exc)) from None
        missing = [o for o in spec.objects if o not in objects]
        if missing:
            raise CaseConfigError(f"{path}: [signals.{name}] names role(s) "
                                  f"{', '.join(missing)} that [objects] does not")
        signals[name] = spec
    evaluation = {k: data[k] for k in ("score", "levels", "checks", "reference") if k in data}
    _check_evaluation(evaluation, signals, path)
    try:
        strains = {n: strain_spec(n, t, f"{path}: [strains.{n}]")
                   for n, t in data.get("strains", {}).items()}
        risks = {n: risk_spec(n, t, f"{path}: [risk.{n}]")
                 for n, t in data.get("risk", {}).items()}
    except ValueError as exc:
        raise CaseConfigError(str(exc)) from None
    for spec in strains.values():
        if spec.object not in objects:
            raise CaseConfigError(f"{path}: [strains.{spec.name}] names role {spec.object!r} "
                                  "that [objects] does not")
    for spec in risks.values():
        if spec.strain not in strains:
            raise CaseConfigError(f"{path}: [risk.{spec.name}] strain = {spec.strain!r} "
                                  "is no [strains] table")
        if "levels" in spec.windows and "levels" not in evaluation:
            raise CaseConfigError(f"{path}: [risk.{spec.name}] wants level windows "
                                  "and there is no [levels]")
    evaluation["strains"], evaluation["risk"] = strains, risks
    defaults = data.get("defaults", {})
    raw_setups = data.get("setup", {})
    if not raw_setups:
        raise CaseConfigError(f"{path}: no [setup.<name>] table")

    setups = {}
    for name, own in raw_setups.items():
        where = f"{path}: setup {name!r}"
        values = _merge(defaults, own)
        missing = [k for k in _REQUIRED if k not in values]
        if missing:
            raise CaseConfigError(f"{where} lacks {', '.join(missing)}")
        if not isinstance(values["tests"], dict):
            raise CaseConfigError(f"{where}: tests must be a table")
        bad = set(values["tests"]) - _TEST_KEYS
        if bad:
            raise CaseConfigError(f"{where}: unknown key(s) in tests: {', '.join(sorted(bad))}")
        for key in ("file", "count"):
            if key not in values["tests"]:
                raise CaseConfigError(f"{where}: tests needs {key}")
        params = {"setup": name, **{k: v for k, v in values.items()
                                    if isinstance(v, (str, int, float))}}
        setups[name] = _fill(values, params, where)

    return CaseConfig(str(case_table["name"]), path, str(case_table.get("title", "")),
                      str(case_table.get("catalogue", "")), case_table.get("default_hbm"),
                      tuple(case_table.get("id_files", ())),
                      float(case_table.get("min_loading_ms", 50.0)), objects, setups,
                      signals, evaluation)


_EVAL_KEYS = {"score": {"signal", "onset"},
              "levels": {"signal", "unit", "top", "step", "count", "start", "when"},
              "checks": {"duration_signal", "duration_tolerance_ms", "added_mass"}}


def _check_evaluation(evaluation: dict, signals: dict, path: Path) -> None:
    for table, keys in _EVAL_KEYS.items():
        values = evaluation.get(table, {})
        unknown = set(values) - keys
        if unknown:
            raise CaseConfigError(f"{path}: unknown key(s) in [{table}]: "
                                  f"{', '.join(sorted(unknown))}")
    named = [("score", "signal"), ("score", "onset"), ("levels", "signal"), ("levels", "start"),
             ("checks", "duration_signal")]
    for table, key in named:
        name = evaluation.get(table, {}).get(key)
        if name is not None and name not in signals:
            raise CaseConfigError(f"{path}: [{table}] {key} = {name!r} is no [signals] table")
    if "levels" in evaluation:
        missing = {"signal", "top", "step", "count"} - set(evaluation["levels"])
        if missing:
            raise CaseConfigError(f"{path}: [levels] lacks {', '.join(sorted(missing))}")
    for key, value in evaluation.get("reference", {}).items():
        if key == "file":
            continue
        if key not in signals:
            raise CaseConfigError(f"{path}: [reference] {key} is no [signals] table")
        if not isinstance(value, str) or value.count("/") != 2:
            raise CaseConfigError(f"{path}: [reference] {key} must be 'group/name/column'")
    added = evaluation.get("checks", {}).get("added_mass")
    if added is not None:
        if not isinstance(added, dict) or added.get("signal") not in signals:
            raise CaseConfigError(f"{path}: [checks] added_mass needs a signal of [signals]")
        if added.get("at", "max") not in ("first", "last", "max"):
            raise CaseConfigError(f"{path}: [checks] added_mass at must be first, last or max")


def load_case(case, root, hbm: str | None = None) -> dict[str, LoadCase]:
    """The setups of *case* (a shipped name or a file) unpacked at *root*.

    >>> sorted(read_config("bouquet_1994").setups)
    ['Pelvis_HS', 'Pelvis_LS', 'Sternum_HS', 'Sternum_LS']
    """
    return read_config(case).load(root, hbm)
