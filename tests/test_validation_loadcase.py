"""HBMToolbox.Validation: a catalogue load case as data.

Unit tests on small files written here; the Bouquet 1994 tests need the case
under ``Loadcases/`` (not in the repository) and are skipped without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox.Validation import (
    CaseConfigError,
    ExperimentCurves,
    LoadCase,
    builtin_cases,
    load_case,
    read_config,
    read_hbm_characteristics,
    read_master,
    read_objects,
)

BOUQUET = Path(__file__).resolve().parents[1] / "Loadcases" / "bouquet_1994-main"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _defs(tmp_path, objects, name="ids.def") -> Path:
    return _write(tmp_path / name, json.dumps({"OBJECTS": objects}))


# -- catalogue files ----------------------------------------------------------- #

def test_objects_by_name_with_ranges_and_contact_sides(tmp_path) -> None:
    objs = read_objects(_defs(tmp_path, [
        {"type": "NODE", "name": "Hub", "id": [21001764]},
        {"type": "CONTACT", "name": "HBM-to-hub-m", "id": ["21000000m"]},
        {"type": "ENERGY_PART", "name": "HBM_all", "id_range": [81000000, 90000013]},
        {"type": "OBJECT", "name": "Ribs", "id": [1, 2, 3]},
    ]))
    assert objs["Hub"].id == 21001764 and objs["Hub"].kind == "NODE"
    assert (objs["HBM-to-hub-m"].id, objs["HBM-to-hub-m"].side) == (21000000, "m")
    assert objs["HBM_all"].contains(85000000) and not objs["HBM_all"].contains(9)
    with pytest.raises(ValueError, match="range"):
        _ = objs["HBM_all"].id
    with pytest.raises(ValueError, match="3 ids"):
        _ = objs["Ribs"].id


def test_an_object_defined_twice_is_refused(tmp_path) -> None:
    a = _defs(tmp_path, [{"type": "NODE", "name": "Hub", "id": [1]}], "a.def")
    b = _defs(tmp_path, [{"type": "NODE", "name": "Hub", "id": [2]}], "b.def")
    with pytest.raises(ValueError, match="defined twice"):
        read_objects(a, b)
    with pytest.raises(ValueError, match="contact 'C' has id"):
        read_objects(_defs(tmp_path, [{"type": "CONTACT", "name": "C", "id": ["12x"]}]))


def test_hbm_characteristics(tmp_path) -> None:
    path = _write(tmp_path / "HBM_characteristics_X.csv",
                  "Organisation;HBM_ID;ID_file;Unit_system;Solver;HBM_mass;Chest_depth\n"
                  "Org;X;00_X_IDs.def;ms_mm_kg;LS-Dyna;68.5;217\n")
    hbm = read_hbm_characteristics(path)
    assert (hbm.hbm, hbm.id_file, hbm.mass, hbm.time_unit) == ("X", "00_X_IDs.def", 68.5, 1e-3)
    assert hbm.measures == {"Chest_depth": 217.0}
    bad = _write(tmp_path / "bad.csv", "HBM_ID;Unit_system\nX;s_mm_ton\n")
    with pytest.raises(ValueError, match="missing column"):
        read_hbm_characteristics(bad)


def test_master_deck_version_and_fixed_width_parameters(tmp_path) -> None:
    path = _write(tmp_path / "master.k", "\n".join([
        "*KEYWORD", "*COMMENT", "Version: v9.9.9", "*PARAMETER",
        "$ a comment",
        "R SetHBM        350.",
        f"{'I N_VERT':<10}{'89062085':>10}{'RLongName9':<10}{'0.2':>10}",   # two pairs
        "C label   abc",
        "*PARAMETER_EXPRESSION",
        "R later   1.0+SetHBM",
        "*END"]))
    info = read_master(path)
    assert info.version == "v9.9.9"
    assert info.parameters == {"SetHBM": 350.0, "N_VERT": 89062085, "LongName9": 0.2,
                               "label": "abc"}


# -- a load case ------------------------------------------------------------------ #

def _case(tmp_path, unit_system="s_mm_ton") -> LoadCase:
    root = tmp_path / "case"
    meta, exp = root / "data" / "metadata", root / "data" / "experiment"
    _write(root / "00_Master_A.k", "*PARAMETER\nR SetHBM        200.\n")
    _write(meta / "HBM_characteristics_M.csv",
           "Organisation;HBM_ID;ID_file;Unit_system;Solver;HBM_mass\n"
           f"O;M;00_M_IDs.def;{unit_system};S;70\n")
    _defs(meta, [{"type": "NODE", "name": "Hub", "id": [7]}], "env.def")
    _defs(meta, [{"type": "NODE", "name": "Vert", "id": [8]}], "00_M_IDs.def")
    _write(meta / "score_calculation.py", "")
    _write(exp / "arc.csv", "char_avg_x,char_avg_y\n")
    _write(exp / "forces.csv", "0,0,0,0\n0.001,100,0.002,200\n0.002,,0.004,300\n")
    return LoadCase("A", root, "00_Master_A.k", "M", ExperimentCurves("forces.csv", 2, 1000, 0.01),
                    "arc.csv", 10.0, 0.01, ("env.def",))


def test_a_load_case_reads_its_files(tmp_path) -> None:
    lc = _case(tmp_path)
    assert lc.check_files() == []
    assert lc.settling_ms == 200.0 and lc.settling_time == pytest.approx(0.2)
    assert lc.min_duration == pytest.approx(0.25)
    assert set(lc.objects) == {"Hub", "Vert"} and lc.object("Vert").id == 8
    with pytest.raises(KeyError, match="defined: Hub, Vert"):
        lc.object("Nope")
    first, second = lc.tests()
    assert first.tolist() == [[0.0, 0.0], [1.0, 1.0]]          # the NaN row dropped
    assert second.tolist() == [[0.0, 0.0], [2.0, 2.0], [4.0, 3.0]]
    assert lc.binouts() == []


def test_the_model_time_unit_follows_the_hbm(tmp_path) -> None:
    lc = _case(tmp_path, "ms_mm_kg")
    assert lc.settling_time == pytest.approx(200.0) and lc.min_duration == pytest.approx(250.0)


def test_missing_files_are_listed(tmp_path) -> None:
    lc = _case(tmp_path)
    (lc.metadata_dir / "score_calculation.py").unlink()
    (lc.experiment_dir / "arc.csv").unlink()
    missing = lc.check_files()
    assert len(missing) == 2 and any(m.endswith("arc.csv") for m in missing)


# -- case files ------------------------------------------------------------------ #

_TOML = '''
[case]
name = "demo"
id_files = ["env.def"]
default_hbm = "M"

[objects]
impactor_node = "Hub"

[defaults]
master = "00_Master_{setup}.k"
force_threshold = 0.01
[defaults.tests]
file = "forces_{speed}.csv"
time_scale = 1000.0

[setup.A_LS]
speed = "LS"
arcgen = "arc.csv"
tests = { count = 2, value_scale = 0.01 }
t_max = 10.0
'''


def test_a_case_file_merges_defaults_and_fills_braces(tmp_path) -> None:
    cfg = read_config(_write(tmp_path / "demo.toml", _TOML))
    values = cfg.setups["A_LS"]
    assert values["master"] == "00_Master_A_LS.k"
    assert values["tests"] == {"file": "forces_LS.csv", "time_scale": 1000.0,
                               "count": 2, "value_scale": 0.01}
    lc = cfg.setup(tmp_path / "case", "A_LS")
    assert (lc.case, lc.hbm, lc.parameters) == ("demo", "M", {"speed": "LS"})
    assert lc.tests_spec.count == 2 and lc.roles == {"impactor_node": "Hub"}
    with pytest.raises(KeyError, match="no setup 'B'"):
        cfg.setup(tmp_path, "B")


def test_a_case_file_drives_a_whole_case(tmp_path) -> None:
    """The synthetic case of :func:`_case`, described by a file instead."""
    lc0 = _case(tmp_path)
    toml = _TOML.replace("00_Master_{setup}.k", "00_Master_A.k").replace(
        "forces_{speed}.csv", "forces.csv").replace('impactor_node = "Hub"',
                                                    'impactor_node = "Hub"\nspine = "Vert"')
    lc = read_config(_write(tmp_path / "demo.toml", toml)).setup(lc0.root, "A_LS")
    assert lc.check_files() == []
    assert lc.role("spine").id == 8
    assert [t.tolist() for t in lc.tests()] == [t.tolist() for t in lc0.tests()]
    with pytest.raises(KeyError, match="no object for role 'x'"):
        lc.role("x")


@pytest.mark.parametrize("change, message", [
    (('name = "demo"', 'name = "demo"\ntypo = 1'), "unknown key"),
    (('[case]\nname = "demo"', '[case]'), "needs a name"),
    (("t_max = 10.0", ""), "lacks t_max"),
    (("count = 2,", "count = 2, colour = 1,"), "unknown key.*tests"),
    (('master = "00_Master_{setup}.k"', 'master = "{nowhere}.k"'), "names no key"),
    (("[objects]", "[object]"), "unknown table"),
])
def test_a_bad_case_file_says_what_is_wrong(tmp_path, change, message) -> None:
    old, new = change
    assert old in _TOML
    with pytest.raises(CaseConfigError, match=message):
        read_config(_write(tmp_path / "bad.toml", _TOML.replace(old, new)))


def test_an_unknown_case_name_lists_the_shipped_ones() -> None:
    with pytest.raises(FileNotFoundError, match="bouquet_1994"):
        read_config("no_such_case")


def test_a_role_pointing_nowhere_is_a_missing_file(tmp_path) -> None:
    lc0 = _case(tmp_path)
    lc = LoadCase(lc0.name, lc0.root, lc0.master, lc0.hbm, lc0.tests_spec, lc0.arcgen,
                  lc0.t_max, lc0.force_threshold, lc0.id_files, roles={"contact": "Nope"})
    assert lc.check_files() == ["object 'Nope' (role 'contact')"]


# -- Bouquet 1994 ----------------------------------------------------------------- #

needs_case = pytest.mark.skipif(not BOUQUET.is_dir(),
                                reason="the Bouquet 1994 case is not under Loadcases/")


BOUQUET_SETUPS = {"Sternum_LS": 4, "Sternum_HS": 4, "Pelvis_LS": 7, "Pelvis_HS": 6}


def test_the_bouquet_case_file_is_shipped_and_complete() -> None:
    assert "bouquet_1994" in builtin_cases()
    cfg = read_config("bouquet_1994")
    assert cfg.default_hbm == "THUMS_v4.1_50M"
    assert {k: v["tests"]["count"] for k, v in cfg.setups.items()} == BOUQUET_SETUPS
    sternum = cfg.setups["Sternum_LS"]
    assert sternum["master"] == "00_Master_Hub_Sternum_LS.k"
    assert sternum["tests"]["file"] == "Test_data_Sternum_LS_Force_Curves.csv"
    assert sternum["tests"]["value_scale"] == 0.01 and sternum["t_max"] == 57.0
    assert cfg.setups["Pelvis_HS"]["t_max"] == 36.0
    assert set(cfg.objects) == {"contact", "impactor_node", "spine_node", "ribs", "hbm_parts"}
    assert {"force", "force_raw", "compression", "hbm_added_mass"} <= set(cfg.signals)
    assert cfg.signals["force"].cfc == 180 and cfg.signals["compression"].when == "chest_deflection"
    assert cfg.evaluation["score"] == {"signal": "force", "onset": "force"}


@needs_case
@pytest.mark.parametrize("name", sorted(BOUQUET_SETUPS))
def test_bouquet_setups_find_everything(name) -> None:
    lc = load_case("bouquet_1994", BOUQUET)[name]
    assert lc.check_files() == []
    assert lc.version and lc.settling_ms == 350.0
    assert lc.settling_time == pytest.approx(0.35)             # THUMS: s, mm, t
    contact = lc.role("contact")
    assert contact.kind == "CONTACT" and contact.side == "m"
    assert lc.role("impactor_node").kind == "NODE"
    assert lc.role("spine_node").kind == "NODE"
    assert len(lc.role("ribs").ids) == 24
    assert len(lc.tests()) == BOUQUET_SETUPS[name]
    assert lc.parameters["region"] == name.split("_")[0]


@needs_case
@pytest.mark.parametrize("name", sorted(BOUQUET_SETUPS))
def test_bouquet_setups_rate_the_shipped_result_as_the_case_did(name) -> None:
    """The shipped THUMS v4.1 force, aligned as the notebook aligns it, rated
    through the load case: the scores in the case's settings file."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("dtwalign")
    lc = load_case("bouquet_1994", BOUQUET)[name]
    result = BOUQUET / "data" / "processed" / "sim_results" / name
    table = pd.read_csv(result / "Dynasaur_diagram_output_THUMS_v4.1_50M.csv",
                        delimiter=";", na_values="-", header=[0, 1, 2, 3]).sort_index(axis=1)
    force = table["CONTACT"]["Contactforce_HBM_to_hub_CFC180"]
    t = force["time"].dropna().to_numpy()[:, 0] * 1e3
    f = force["force"].dropna().to_numpy()[:, 0] * 1e-3
    onset = np.argmax(t >= t[np.argmax(f >= lc.force_threshold)]) - 1
    r = lc.rate(np.column_stack((t[onset:] - t[onset], f[onset:] - f[onset])))
    settings = json.loads((result / "settings_THUMS_v4.1_50M.txt").read_text())
    assert round(r.value, 2) == settings["score_ES"]
    assert round(r["ellipse_dtw"].value, 2) == settings["score_DALW"]
