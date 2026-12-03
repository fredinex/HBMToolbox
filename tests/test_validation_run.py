"""HBMToolbox.Validation: a run of a load case -- signals, alignment, levels, checks.

The end-to-end tests write a synthetic binout for a synthetic case evaluated
with the shipped Bouquet 1994 case file; no binout of the real case exists on
the development machine. The pieces that can be checked against the case's
shipped Dynasaur results (the CFC180 filter, the deflection levels and their
windows) are, when the case is under ``Loadcases/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox.Tools.binout import Lsda
from HBMToolbox.Validation import read_config, units
from HBMToolbox.Validation.signals import (
    catalogue_cfc,
    first_nonzero_time,
    level_values,
    levels_reached,
    onset_index,
    signal_spec,
)

pytest.importorskip("scipy")

BOUQUET = Path(__file__).resolve().parents[1] / "Loadcases" / "bouquet_1994-main"
REFERENCE = BOUQUET / "data" / "processed" / "sim_results"
needs_case = pytest.mark.skipif(not BOUQUET.is_dir(),
                                reason="the Bouquet 1994 case is not under Loadcases/")


@pytest.fixture(params=[True, False], ids=["dtw", "no-dtw"])
def dtw_installed(request, monkeypatch) -> bool:
    """Both ways the score runs: with ``dtwalign`` (the validation extra) and without."""
    if request.param:
        pytest.importorskip("dtwalign")
    else:
        monkeypatch.setitem(sys.modules, "dtwalign", None)    # import raises ImportError
    return request.param


# -- pieces ----------------------------------------------------------------------- #

def test_units() -> None:
    assert units.convert(2000.0, "force", "N", "kN") == pytest.approx(2.0)
    assert units.convert(0.35, "time", "s", "ms") == pytest.approx(350.0)
    assert units.convert(1.885e-4, "mass", "t", "kg") == pytest.approx(0.1885)
    assert units.model_unit("s_mm_ton", "energy") == "mJ"
    with pytest.raises(ValueError, match="unit system"):
        units.model_unit("in_lbf_s", "force")
    with pytest.raises(ValueError, match="unknown force unit"):
        units.factor("force", "N", "lbf")


def test_onset_levels_and_first_nonzero() -> None:
    v = np.array([0.0, 0.0, 0.005, 0.02, 0.5])
    assert onset_index(v, 0.01) == 2            # the sample before the crossing
    assert onset_index(np.array([0.5, 1.0]), 0.01) == -1
    assert onset_index(v, 9.0) == -1
    t = np.arange(6) * 0.1
    reached = levels_reached(t, np.array([0.0, 10, 20, 30, 40, 50]), [15.0, 35.0, 45.0, 60.0])
    assert [(r.level, r.index) for r in reached] == [(15.0, 2), (35.0, 4)]
    assert reached[0].t_end == pytest.approx(0.3)   # the sample after it closes the window
    assert first_nonzero_time(t, [0.0, 0.0, 1.0, 0, 0, 0]) == pytest.approx(0.2)
    assert level_values(10.0, 5.0, 4) == [5.0, 10.0]


def test_the_catalogue_filter_is_the_extended_j211_one_sample_early() -> None:
    from HBMToolbox.Validation.signals import _j211_coefficients
    from scipy.signal import filtfilt

    dt = 1e-4
    t = np.arange(0.0, 0.05, dt)
    x = np.where(t > 0.02, 1000.0 * np.sin((t - 0.02) * 150.0) ** 2, 0.0)
    y = catalogue_cfc(t, x, 180)
    s = int(np.nonzero(t > 0.010)[0][0])
    b, a = _j211_coefficients(180, dt)
    aligned = filtfilt(b, a, np.r_[-x[1:s][::-1], x, (2 * x[-1] - x[-(s + 1):-1])[::-1]])
    aligned = aligned[s - 1:s - 1 + len(t)]
    assert np.allclose(y[:-1], aligned[1:])
    # time in ms gives the same with time_unit=1e-3
    assert np.allclose(catalogue_cfc(t * 1e3, x, 180, time_unit=1e-3), y)
    with pytest.raises(ValueError, match="shorter than"):
        catalogue_cfc(t[:50], x[:50], 180)


@pytest.mark.parametrize("table, message", [
    ({"branch": "rcforc", "object": "c"}, "no components"),
    ({"branch": "nope", "components": ["a"]}, "branch must be"),
    ({"branch": "rcforc", "object": "c", "components": ["a", "b"]}, "takes one component"),
    ({"branch": "nodout", "object": "n", "components": ["a"], "combine": "distance"},
     "two objects"),
    ({"branch": "rcforc", "components": ["a"]}, "needs an object"),
    ({"branch": "glstat", "components": ["a"], "filter": {"method": "x"}}, "with cfc"),
    ({"branch": "glstat", "components": ["a"], "colour": 1}, "unknown key"),
])
def test_a_bad_signal_table_says_what_is_wrong(table, message) -> None:
    with pytest.raises(ValueError, match=message):
        signal_spec("s", table, "here")


# -- against the case's own results ---------------------------------------------- #

def _reference(setup):
    pd = pytest.importorskip("pandas")
    return pd.read_csv(REFERENCE / setup / "Dynasaur_diagram_output_THUMS_v4.1_50M.csv",
                       delimiter=";", na_values="-", header=[0, 1, 2, 3]).sort_index(axis=1)


@needs_case
@pytest.mark.parametrize("setup", ["Sternum_LS", "Sternum_HS", "Pelvis_LS", "Pelvis_HS"])
def test_the_catalogue_filter_gives_the_cases_cfc180_force(setup) -> None:
    c = _reference(setup)["CONTACT"]
    t = c["Contactforce_HBM_to_hub"]["time"].dropna().to_numpy()[:, 0]
    raw = c["Contactforce_HBM_to_hub"]["force"].dropna().to_numpy()[:, 0]
    ref = c["Contactforce_HBM_to_hub_CFC180"]["force"].dropna().to_numpy()[:, 0]
    assert np.abs(catalogue_cfc(t, raw, 180) - ref).max() < 1e-9 * np.abs(ref).max()


@needs_case
@pytest.mark.parametrize("setup", ["Sternum_LS", "Sternum_HS"])
def test_the_levels_and_windows_are_the_cases(setup) -> None:
    df = _reference(setup)
    t = df["HBM"]["N_VERT_Bouquet_1994_dx"]["time"].dropna().to_numpy()[:, 0]
    hub = np.column_stack([df["LOAD"][f"Hub_d{a}"]["coordinate"].dropna().to_numpy()[:, 0]
                           for a in "xyz"])
    spine = np.column_stack([df["HBM"][f"N_VERT_Bouquet_1994_d{a}"]["coordinate"]
                             .dropna().to_numpy()[:, 0] for a in "xyz"])
    d = np.linalg.norm(hub - spine, axis=1)
    reached = levels_reached(t, -(d - d[0]), level_values(80.0, 5.0, 10))
    settings = json.loads((REFERENCE / setup / "settings_THUMS_v4.1_50M.txt").read_text())
    assert len(reached) == len(settings["defl_string"].split(","))
    c = df["CONTACT"]["Contactforce_HBM_to_hub"]
    start = first_nonzero_time(c["time"].dropna().to_numpy()[:, 0],
                               c["force"].dropna().to_numpy()[:, 0])
    for k, level in enumerate(reached, 1):
        column = df["LOAD"].get(f"Hub_displ_over_time_Step{k}")
        if column is None:            # the CSV does not carry every step
            continue
        window = column["time"].dropna().to_numpy()[:, 0]
        assert len(window) == np.count_nonzero((t >= start - 1e-12) & (t < level.t_end - 1e-12))


# -- a whole run, synthetic --------------------------------------------------------- #

DT, T_END, T_HIT = 1e-4, 0.42, 0.3524
HUB, SPINE, CONTACT = 21001764, 89062085, 21000000
RIB_PARTS = [89004101, 89004201]
ELEMENTS, ELEMENT_PARTS = [1, 2, 3], [89004101, 89004201, 21000005]   # the third: the hub
RIB_STRAIN = 0.03


def _write_binout(path: Path, *, t_end=T_END, hub_parts_mass=(1.0e-4, 0.885e-4)) -> None:
    t = np.arange(0.0, t_end, DT)
    after = np.clip(t - T_HIT, 0.0, None)
    gap = 200.0 - np.minimum(after / 0.03, 1.0) * 70.0       # 70 mm compression over 30 ms
    force = np.where(t >= T_HIT, np.minimum(after / 0.01, 1.0) * 2000.0, 0.0)  # N
    lsda = Lsda(str(path), "w")
    lsda.cd("/rcforc/metadata", 1)
    lsda.write("ids", Lsda.I4, [CONTACT, CONTACT])
    lsda.write("side", Lsda.I4, [0, 1])                      # slave, master
    lsda.cd("/nodout/metadata", 1)
    lsda.write("ids", Lsda.I4, [HUB, SPINE])
    lsda.cd("/matsum/metadata", 1)
    lsda.write("ids", Lsda.I4, [81000001, 89000002, 21000001])
    lsda.cd("/glstat/metadata", 1)
    lsda.write("ids", Lsda.I4, [1])
    lsda.cd("/elout/shell/metadata", 1)
    lsda.write("title", Lsda.I1, list(b"elout"))
    share = np.minimum(after / 0.03, 1.0)                     # 0 -> 1 with the compression
    for k, tk in enumerate(t):
        name = f"d{k + 1:06d}"
        lsda.cd(f"/rcforc/{name}", 1)
        lsda.write("time", Lsda.R8, [tk])
        lsda.write("x_force", Lsda.R8, [-force[k], 0.6 * force[k]])
        lsda.write("y_force", Lsda.R8, [0.0, 0.8 * force[k]])
        lsda.write("z_force", Lsda.R8, [0.0, 0.0])
        lsda.cd(f"/nodout/{name}", 1)
        lsda.write("time", Lsda.R8, [tk])
        lsda.write("x_coordinate", Lsda.R8, [gap[k], 0.0])
        lsda.write("y_coordinate", Lsda.R8, [0.0, 0.0])
        lsda.write("z_coordinate", Lsda.R8, [10.0, 10.0])
        lsda.cd(f"/matsum/{name}", 1)
        lsda.write("time", Lsda.R8, [tk])
        lsda.write("mass", Lsda.R8, [hub_parts_mass[0], hub_parts_mass[1] + 1e-9 * k, 1.0])
        lsda.cd(f"/elout/shell/{name}", 1)
        lsda.write("time", Lsda.R8, [tk])
        lsda.write("ids", Lsda.I4, ELEMENTS)
        lsda.write("mat", Lsda.I4, ELEMENT_PARTS)
        for side, scale in (("lower", 1.0), ("upper", 0.5)):
            for comp in ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx"):
                if comp == "eps_xx":            # tension, growing; rib 2 at a third
                    row = [scale * RIB_STRAIN * share[k], scale * RIB_STRAIN / 3 * share[k], 0.5]
                elif comp == "eps_yy":          # compression, larger on the upper side
                    row = [-0.2 * scale * RIB_STRAIN * share[k] / 0.5 * (scale == 0.5) - 0.001,
                           0.0, 0.0]
                else:
                    row = [0.0, 0.0, 0.0]
                lsda.write(f"{side}_{comp}", Lsda.R8, row)
        lsda.cd(f"/glstat/{name}", 1)
        lsda.write("time", Lsda.R8, [tk])
        for channel in ("added_mass", "kinetic_energy", "internal_energy",
                        "hourglass_energy", "total_energy"):
            lsda.write(channel, Lsda.R8, [1.0])
    lsda.close()


def _synthetic_case(tmp_path) -> Path:
    root = tmp_path / "bouquet"
    meta = root / "data" / "metadata"
    meta.mkdir(parents=True)
    for setup in ("Sternum_LS", "Pelvis_LS"):
        (root / f"00_Master_Hub_{setup}.k").write_text(
            "*KEYWORD\n*PARAMETER\nR SetHBM        350.\n*END\n")
    (meta / "HBM_characteristics_SYN.csv").write_text(
        "Organisation;HBM_ID;ID_file;Unit_system;Solver;HBM_mass\n"
        "O;SYN;00_SYN_IDs.def;s_mm_ton;S;77\n")

    def defs(name, objects):
        (meta / name).write_text(json.dumps({"OBJECTS": objects}))

    defs("00_Bouquet_env_ID.def", [{"type": "CONTACT", "name": "HBM-to-hub-m",
                                    "id": [f"{CONTACT}m"]}])
    defs("00_Bouquet_hub_ID.def", [{"type": "NODE", "name": "Hub", "id": [HUB]}])
    defs("00_SYN_IDs.def", [
        {"type": "ENERGY_PART", "name": "HBM_all", "id_range": [81000000, 90000013]},
        {"type": "NODE", "name": "N_VERT_Bouquet_1994", "id": [SPINE]},
        {"type": "OBJECT", "name": "Ribs_Cort", "id": RIB_PARTS}])
    return root


def _setup(tmp_path, name="Sternum_LS"):
    return read_config("bouquet_1994").setup(_synthetic_case(tmp_path), name, hbm="SYN")


def test_a_run_is_read_as_the_case_file_says(tmp_path) -> None:
    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    assert run.notes == []
    # the master side of the contact: |(0.6, 0.8)| x force; filtered, so close to it
    t, f = run.signals["force"]
    assert np.abs(f - np.linalg.norm([0.6, 0.8]) * np.where(
        t >= T_HIT, np.minimum((t - T_HIT) / 0.01, 1.0) * 2000.0, 0.0)).max() < 60.0
    # aligned at the sample before the CFC180 force reaches 0.01 kN, in ms and kN
    curve = run.score_curve
    assert curve[0].tolist() == [0.0, 0.0]
    assert curve[-1, 1] == pytest.approx(2.0, abs=0.05)
    assert run.onset_time == pytest.approx(T_HIT, abs=2e-3)
    assert np.allclose(np.diff(curve[:, 0]), 0.1)
    # compression 0 -> 70 mm: levels 35 ... 70 (75 and 80 not reached), the window
    # starts at the first force
    assert [lv.level for lv in run.levels] == [35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0]
    assert run.window_start == pytest.approx(T_HIT + DT, abs=DT)
    assert run.levels[0].t_end == pytest.approx(T_HIT + 0.015 + DT, abs=2 * DT)
    checks = {c.name: c for c in run.checks}
    assert checks["duration"].ok and checks["duration"].value == pytest.approx(0.4199)
    # the HBM's parts only (the hub's 1 t is not one of them), at the first state
    assert checks["added_mass"].value == pytest.approx(100 * 0.1885 / 77)
    assert checks["added_mass"].ok and run.ok
    assert run.units["force"] == "N" and run.units["compression"] == "mm"


def test_a_pelvis_setup_reads_no_compression_and_no_levels(tmp_path) -> None:
    lc = _setup(tmp_path, "Pelvis_LS")
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    assert "compression" not in run.signals and run.levels == [] and run.notes == []
    assert run.score_curve is not None


def test_a_short_run_or_too_much_added_mass_fails_its_check(tmp_path) -> None:
    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout, t_end=0.39, hub_parts_mass=(4.0e-3, 0.0))
    run = lc.evaluate_run(binout)
    checks = {c.name: c for c in run.checks}
    assert not checks["duration"].ok and not checks["added_mass"].ok and not run.ok
    assert "FAILED" in str(checks["added_mass"])


def test_a_signal_whose_object_is_not_in_the_binout_is_noted(tmp_path) -> None:
    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    meta = lc.metadata_dir
    (meta / "00_Bouquet_hub_ID.def").write_text(json.dumps(
        {"OBJECTS": [{"type": "NODE", "name": "Hub", "id": [12345]}]}))
    lc = read_config("bouquet_1994").setup(lc.root, "Sternum_LS", hbm="SYN")
    run = lc.evaluate_run(binout)
    assert any("compression" in n and "not in nodout" in n for n in run.notes)
    assert not run.ok


# -- against Dynasaur's evaluation of the same run ---------------------------------- #

def _dynasaur_csv(path: Path, run, columns: dict, *, scale=1.0, shift=0.0,
                  samples=None, risks_of=None) -> Path:
    """A CSV in the layout the case notebooks write, from *run*'s own signals
    (values times *scale*, times plus *shift*, the first *samples* only) and,
    with *risks_of* (the setup), its risks in the columns the case file names."""
    pd = pytest.importorskip("pandas")
    from HBMToolbox.Validation.reference import _age_text

    frame = {}
    specs = risks_of.evaluation.get("risk", {}) if risks_of is not None else {}
    for r in run.risks:
        template = getattr(specs.get(r.risk), "reference", None)
        if template:
            column = template.format(age=_age_text(r.age),
                                     step="" if r.step == 0 else f"_Step{r.step}")
            group, name, col = column.split("/")
            frame[(group, name, col, "dimensionless")] = pd.Series(r.counts)
    for signal, spec in columns.items():
        group, name, column = spec.split("/")
        t, v = run.signals[signal]
        frame[(group, name, "time", "second")] = pd.Series(t[:samples] + shift)
        frame[(group, name, column, "unit")] = pd.Series(v[:samples] * scale)
    pd.DataFrame(frame).to_csv(path, sep=";", index=False, na_rep="-")
    return path


def test_the_run_is_compared_with_dynasaurs_csv(tmp_path) -> None:
    from HBMToolbox.Validation.reference import compare_reference

    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    columns = {k: v for k, v in lc.evaluation["reference"].items() if k != "file"}
    same = compare_reference(lc, run, _dynasaur_csv(tmp_path / "same.csv", run, columns))
    assert {row.signal for row in same} == set(columns)
    assert all(row.ok() and row.time_offset == 0.0 for row in same)
    off = compare_reference(lc, run, _dynasaur_csv(tmp_path / "off.csv", run,
                                                   {"force": columns["force"]}, scale=1.01))
    off = [r for r in off if r.signal == "force"]
    assert not off[0].ok() and off[0].relative == pytest.approx(0.01 / 1.01)


def test_a_comparison_asked_for_and_not_made_fails(tmp_path) -> None:
    from HBMToolbox.Validation.reference import compare_reference

    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    columns = {k: v for k, v in lc.evaluation["reference"].items() if k != "file"}
    # a file without one of the columns: every mapping still gives a row, none passes
    other = _dynasaur_csv(tmp_path / "other.csv", run,
                          {"force": "MODEL/Something_else/value"})
    rows = compare_reference(lc, run, other)
    assert {r.signal for r in rows} == set(columns)
    assert not any(r.ok() for r in rows)
    assert all("no such column" in r.problem for r in rows)
    # a signal the run lacks
    del run.signals["force_raw"]
    same = _dynasaur_csv(tmp_path / "same.csv", run, {"force": columns["force"]})
    raw = [r for r in compare_reference(lc, run, same) if r.signal == "force_raw"]
    assert raw[0].problem == "not in the run" and not raw[0].ok()


@pytest.mark.parametrize("change", [{"shift": 100.0}, {"shift": 1e-3}, {"samples": 1}])
def test_a_shifted_or_cut_reference_does_not_agree(tmp_path, change) -> None:
    from HBMToolbox.Validation.reference import compare_reference

    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    columns = {k: v for k, v in lc.evaluation["reference"].items() if k != "file"}
    rows = compare_reference(lc, run, _dynasaur_csv(tmp_path / "ref.csv", run, columns,
                                                    **change))
    assert rows and not any(r.ok() for r in rows), [str(r) for r in rows]
    # the run cut short, the reference whole: no agreement either
    run.signals = {k: (t[:5], v[:5]) for k, (t, v) in run.signals.items()}
    whole = _dynasaur_csv(tmp_path / "whole.csv", lc.evaluate_run(binout), columns)
    assert not any(r.ok() for r in compare_reference(lc, run, whole))


def test_the_script_evaluates_and_compares(tmp_path, capsys, dtw_installed) -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "evalValidationCase.py"
    spec = importlib.util.spec_from_file_location("evalValidationCase", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    columns = {k: v for k, v in lc.evaluation["reference"].items() if k != "file"}
    csv = _dynasaur_csv(tmp_path / "same.csv", run, columns, risks_of=lc)
    # no experiment files in the synthetic case: the score is skipped by check_files,
    # so give the run's setup the files check_files wants
    exp = lc.experiment_dir
    exp.mkdir(parents=True)
    (exp / "ARCGen_Data_Sternum_LS.csv").write_text("char_avg_x\n")
    (exp / "Test_data_Sternum_LS_Force_Curves.csv").write_text("0,0,0,0,0,0,0,0\n")
    (lc.metadata_dir / "score_calculation.py").write_text(
        "class ArcLengthEllipseScore:\n"
        "    def __init__(self, *a, **k): self.num_resample_points = 5; "
        "self.mean_bounding_box = [1.0, 1.0]\n"
        "    def arc_length_score_for_simulation_data(self): "
        "self.scores_simulation_list = [0.5]; self.scores_dtw_simulation_list = [0.6]\n")
    argv = ["bouquet_1994", str(lc.root), "--setup", "Sternum_LS", "--hbm", "SYN",
            "--binout", str(binout), "--reference"]
    code = module.main([*argv, str(csv)])
    out = capsys.readouterr().out
    assert "duration: ok" in out and "score 0.50" in out and "levels reached: 35" in out
    assert "ok  force " in out and "ok  force_raw" in out
    assert "DIFF" not in out
    # without dtwalign the DTW score is asked for and not computed: the run is not ok
    assert code == (0 if dtw_installed else 1), out
    # a file that holds none of the columns: the comparisons fail, so does the script
    wrong = _dynasaur_csv(tmp_path / "wrong.csv", run, {"force": "MODEL/Other/value"})
    assert module.main([*argv, str(wrong)]) == 1
    out = capsys.readouterr().out
    assert "DIFF" in out and "no such column" in out


@pytest.mark.parametrize("change, message", [
    (('[score]\nsignal = "force"', '[score]\nsignal = "forse"'), "is no \\[signals\\] table"),
    (('object = "hbm_parts"', 'object = "nobody"'), "names role"),
    (("top = 80.0\n", ""), "lacks top"),
    (('force_raw = "CONTACT', 'forse_raw = "CONTACT'), "is no \\[signals\\] table"),
    (('force = "CONTACT/Contactforce_HBM_to_hub_CFC180/force"', 'force = "CONTACT"'),
     "group/name/column"),
    (('at = "first"', 'at = "middle"'), "first, last or max"),
    (("duration_tolerance_ms = 1.0", "duration_tolerance = 1.0"), "unknown key"),
    (('strain = "ribs_abs95"', 'strain = "ribs_abs"'), "is no \\[strains\\] table"),
    (('measure = "overall"', 'measure = "absolute"'), "measure must be one of"),
    (("beta_1 = -0.0179\n", ""), "all of alpha, beta_0, beta_1"),
    (('function = "larsson"', 'function = "logistic"'), "function must be one of"),
    (('percentile = 0.95', 'percentile = 95'), "a fraction"),
])
def test_a_bad_evaluation_table_says_what_is_wrong(tmp_path, change, message) -> None:
    from HBMToolbox.Validation import CaseConfigError
    from HBMToolbox.Validation.config import CASES_DIR

    text = (CASES_DIR / "bouquet_1994.toml").read_text()
    old, new = change
    assert text.count(old) == 1, old
    path = tmp_path / "bad.toml"
    path.write_text(text.replace(old, new))
    with pytest.raises(CaseConfigError, match=message):
        read_config(path)


# -- rib strains and risk ---------------------------------------------------------- #

def test_the_catalogue_percentile_and_window() -> None:
    from HBMToolbox.Validation.strains import catalogue_percentile, window_slice

    assert catalogue_percentile(list(range(20)), 0.95) == 19
    assert catalogue_percentile(list(range(57)), 0.95) == 55     # ceil(54.15)
    assert catalogue_percentile([np.nan, 1.0, 2.0], 0.95) == 2.0
    t = np.arange(10) * 0.1
    assert window_slice(t, 0.2, 0.5) == slice(2, 5)      # 0.2 .. 0.4: 0.5 left out
    assert window_slice(t, None, None) == slice(0, 9)    # the whole run, less its last


def test_fracture_counts_are_the_catalogues_sum_over_combinations() -> None:
    import itertools

    from HBMToolbox.Validation.strains import fracture_counts

    rng = np.random.default_rng(3)
    p = rng.uniform(0.0, 0.6, 24)
    direct = []
    for k in range(3):
        direct.append(sum(np.prod(p[list(c)]) * np.prod(1 - np.delete(p, list(c)))
                          for c in itertools.combinations(range(24), k)))
    direct.append(1 - sum(direct))
    assert np.allclose(fracture_counts(p, 3), direct, atol=1e-15)


def test_overall_takes_the_surfaces_first() -> None:
    from HBMToolbox.Validation.strains import StrainSpec, _measure

    def comps(xx, yy):
        z = np.zeros(1)
        return [np.array([xx]), np.array([yy]), z, z, z, z]

    # lower +0.010 / -0.030, upper +0.004 / -0.002
    lower, upper = comps(0.010, -0.030), comps(0.004, -0.002)
    overall = _measure(lower, upper, StrainSpec("s", "r", measure="overall"))
    tension = _measure(lower, upper, StrainSpec("s", "r"))
    assert overall[0] == pytest.approx(0.010) and tension[0] == pytest.approx(0.010)
    mean = _measure(lower, upper, StrainSpec("s", "r", integration_point="mean",
                                             measure="overall"))
    assert mean[0] == pytest.approx(0.016)


def test_the_rib_risk_is_read_per_rib_window_and_age(tmp_path) -> None:
    from HBMToolbox.InjuryExtractor.criteria import larsson_rib_risk
    from HBMToolbox.Validation.strains import fracture_counts

    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    assert run.notes == []
    whole = run.risk("larsson2021", 50.0)
    # the lower surface, the whole run: the plateau of 0.03, a third of it on rib 2
    assert whole.part_strain.tolist() == pytest.approx([RIB_STRAIN, RIB_STRAIN / 3])
    assert np.allclose(whole.counts,
                       fracture_counts(larsson_rib_risk(whole.part_strain, 50.0), 3))
    # level windows: the strain where the compression first reached the level
    first = run.risk("larsson2021", 50.0, step=1)
    assert first.window == "level 35"
    assert first.part_strain[0] == pytest.approx(RIB_STRAIN * 0.5, abs=RIB_STRAIN * 0.01)
    steps = [run.risk("larsson2021", 25.0, step=k).part_strain[0]
             for k in range(1, len(run.levels) + 1)]
    assert np.all(np.diff(steps) > 0)
    # older ribs break sooner
    assert (run.risk("larsson2021", 75.0).part_risk > whole.part_risk).all()
    # Forman's 'overall': the compression enters only at the less compressed surface
    forman = run.risk("forman2022_3plus", 50.0)
    assert forman.part_strain[0] == pytest.approx(RIB_STRAIN)
    assert len(run.risks) == 2 * 3 * (1 + len(run.levels))


def test_a_rib_without_strain_gives_no_risk_and_a_note(tmp_path) -> None:
    lc = _setup(tmp_path)
    meta = lc.metadata_dir
    defs = json.loads((meta / "00_SYN_IDs.def").read_text())
    for obj in defs["OBJECTS"]:
        if obj["name"] == "Ribs_Cort":
            obj["id"] = [*RIB_PARTS, 89004301]           # a rib not in elout
    (meta / "00_SYN_IDs.def").write_text(json.dumps(defs))
    lc = read_config("bouquet_1994").setup(lc.root, "Sternum_LS", hbm="SYN")
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    assert run.risks == [] and not run.ok
    assert any("risk 'larsson2021' run: no strain of part(s) 89004301" in n for n in run.notes)


def test_a_pelvis_setup_reads_no_rib_risk(tmp_path) -> None:
    lc = _setup(tmp_path, "Pelvis_LS")
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    assert lc.evaluate_run(binout).risks == []


def test_the_risks_are_compared_with_dynasaurs_csv(tmp_path) -> None:
    pd = pytest.importorskip("pandas")
    from HBMToolbox.Validation.reference import compare_risks

    lc = _setup(tmp_path)
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    run = lc.evaluate_run(binout)
    frame = {}
    for r in run.risks:
        if r.risk != "larsson2021":
            continue
        step = "" if r.step == 0 else f"_Step{r.step}"
        name = f"Overall_Rib_Risk_{int(r.age)}YO_Larsson2021{step}"
        frame[("RIBS", name, "number of fractured ribs", "dimensionless")] = [0, 1, 2, 3]
        frame[("RIBS", name, "risk", "dimensionless")] = list(r.counts)
    path = tmp_path / "risks.csv"
    pd.DataFrame(frame).to_csv(path, sep=";", index=False)
    rows = compare_risks(lc, run, path)
    larsson = [r for r in rows if r.risk == "larsson2021"]
    assert len(larsson) == 3 * (1 + len(run.levels)) and all(r.ok() for r in larsson)
    # Forman's risk names columns the file does not have: asked for, not made
    forman = [r for r in rows if r.risk == "forman2022_3plus"]
    assert forman and all("no such column" in r.problem and not r.ok() for r in forman)
    # a result the run lacks, and a level the reference reached and the run did not
    run.risks = [r for r in run.risks if not (r.risk == "larsson2021" and r.step == 1)]
    k = len(run.levels) + 1
    for age in (25, 50, 75):
        name = f"Overall_Rib_Risk_{age}YO_Larsson2021_Step{k}"
        frame[("RIBS", name, "risk", "dimensionless")] = [1.0, 0.0, 0.0, 0.0]
    pd.DataFrame(frame).to_csv(path, sep=";", index=False)
    rows = [r for r in compare_risks(lc, run, path) if r.risk == "larsson2021"]
    problems = {r.problem for r in rows if not r.ok()}
    assert problems == {"not in the run", "the reference reached a level the run did not"}


# -- the report ------------------------------------------------------------------- #

_STUB_SCORE = (
    "class ArcLengthEllipseScore:\n"
    "    def __init__(self, tests, sims, *a, **k):\n"
    "        self.num_resample_points = 5; self.mean_bounding_box = [1.0, 1.0]\n"
    "        self.sims = sims\n"
    "    def arc_length_score_for_simulation_data(self):\n"
    "        self.scores_simulation_list = [0.25]; self.scores_dtw_simulation_list = [0.5]\n")


def _with_experiment(lc):
    exp = lc.experiment_dir
    exp.mkdir(parents=True, exist_ok=True)
    (exp / f"ARCGen_Data_{lc.name}.csv").write_text(
        "char_avg_x,char_avg_y,std_dev_x,std_dev_y,corridor_inner_1_x,corridor_inner_1_y\n"
        "0,0,0,0,0,0\n30,2,1,0.1,30,2.1\n")
    n = lc.tests_spec.count                    # pairs of (s, force / 10 N) columns
    rows = "\n".join(",".join(f"{t / 1000},{(200 - 5 * i) * t / 30}" for i in range(n))
                      for t in range(0, 60, 5))
    (exp / lc.tests_spec.file).write_text(rows + "\n")
    (lc.metadata_dir / "score_calculation.py").write_text(_STUB_SCORE)
    return lc


def test_evaluate_reports_everything_and_writes_it(tmp_path, dtw_installed) -> None:
    from HBMToolbox.ObjectiveRatings.arcgen_ellipse import NO_DTW

    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    lc = _with_experiment(_setup(tmp_path))
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    if not dtw_installed:                      # the plain score only; asked for DTW: not ok
        report = lc.evaluate(binout)
        assert (report.score, report.score_dtw) == (0.25, None)
        assert not report.ok and NO_DTW in report.rating.notes
        report = lc.evaluate(binout, dtw=False)
        assert report.ok and report.score_dtw is None
        return
    report = lc.evaluate(binout)
    assert report.ok, report.summary()
    assert (report.score, report.score_dtw) == (0.25, 0.5)
    data = report.to_dict()
    assert data["ok"] and data["setup"] == "Sternum_LS" and data["hbm"] == "SYN"
    assert {c["name"] for c in data["checks"]} == {"duration", "added_mass"}
    assert [lv["level"] for lv in data["levels"]][:2] == [35.0, 40.0]
    assert {(r["risk"], r["step"]) for r in data["risks"]} >= {("larsson2021", 0),
                                                              ("forman2022_3plus", 1)}
    assert data["signals"]["force"]["unit"] == "N"
    written = report.write(tmp_path / "out")
    assert sorted(p.name for p in written) == ["energies.png", "report.json", "risks.png",
                                               "score.png"]
    assert json.loads((tmp_path / "out" / "report.json").read_text()) == data
    assert "score 0.25, DTW 0.50" in report.summary()


def test_a_pelvis_report_has_no_risk_figure(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    lc = _with_experiment(_setup(tmp_path, "Pelvis_LS"))
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    written = lc.evaluate(binout).write(tmp_path / "out")
    assert "risks.png" not in {p.name for p in written}


def test_a_score_that_cannot_be_computed_is_noted(tmp_path) -> None:
    lc = _setup(tmp_path)                      # no experiment files, no score code
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    report = lc.evaluate(binout)
    assert report.rating is None and not report.ok
    assert any(n.startswith("score:") for n in report.notes)
    assert report.to_dict()["score"]["ES"] is None
    written = report.write(tmp_path / "out", figures=False)
    assert [p.name for p in written] == ["report.json"]


def test_a_failed_report_is_written_with_its_figures(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    lc = _setup(tmp_path)                      # no experiment files: the score figure fails
    binout = tmp_path / "binout0000"
    _write_binout(binout)
    report = lc.evaluate(binout)
    assert report.run.score_curve is not None and not report.ok
    written = report.write(tmp_path / "out")
    names = [p.name for p in written]
    assert names[0] == "report.json" and "score.png" not in names and "energies.png" in names
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert "score" in data["figure_errors"] and not data["ok"]
