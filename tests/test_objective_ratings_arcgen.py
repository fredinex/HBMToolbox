"""The arc-length ellipse score: the catalogue case's own code, called through
:mod:`HBMToolbox.ObjectiveRatings.arcgen_ellipse`.

The unit tests load a small stand-in for the case's ``score_calculation.py``.
The reference test needs the Bouquet 1994 case under ``Loadcases/`` (not in the
repository) and is skipped without it.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import ObjectiveRatings
from HBMToolbox.ObjectiveRatings import arcgen_ellipse

pd = pytest.importorskip("pandas")

BOUQUET = Path(__file__).resolve().parents[1] / "Loadcases" / "bouquet_1994-main"

# A stand-in with the interface of the case's code: the "score" is the mean of
# the simulation's values, the DTW score twice that, so the wrapper's plumbing
# shows in the numbers. It imports dtwalign at the top, as the real one does.
FAKE = textwrap.dedent("""
    import numpy as np
    from dtwalign import dtw_low
    from dtwalign.step_pattern import UserStepPattern
    from dtwalign.window import SakoechibaWindow

    STACK = np.row_stack

    class ArcLengthEllipseScore:
        def __init__(self, tests, sims, cut, arcgen, factor_std_dev_inner=1.0,
                     factor_std_dev_outer=2.0, factor_start_evaluation=None,
                     use_dtw=False):
            self.tests, self.sims, self.use_dtw = tests, sims, use_dtw
            self.inner, self.outer = factor_std_dev_inner, factor_std_dev_outer
            self.num_resample_points = 7
            self.mean_bounding_box = np.mean(
                np.row_stack([t.max(0) - t.min(0) for t in tests]), axis=0)

        def arc_length_score_for_simulation_data(self):
            self.scores_simulation_list = [float(np.mean(s[:, 1])) for s in self.sims]
            if self.use_dtw:
                assert dtw_low is not None
                self.scores_dtw_simulation_list = [2 * v for v in self.scores_simulation_list]
""")


@pytest.fixture
def case(tmp_path, monkeypatch):
    metadata = tmp_path / "data" / "metadata"
    metadata.mkdir(parents=True)
    (metadata / "score_calculation.py").write_text(FAKE)
    arcgen = tmp_path / "arcgen.csv"
    arcgen.write_text("char_avg_x,char_avg_y,std_dev_x,std_dev_y\n0,0,0,0\n")
    monkeypatch.setattr(arcgen_ellipse, "_loaded", {})
    return tmp_path, arcgen


def _with_dtwalign(monkeypatch):
    for name in ("dtwalign", "dtwalign.step_pattern", "dtwalign.window"):
        mod = type(sys)(name)
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["dtwalign"].dtw_low = object()
    sys.modules["dtwalign.step_pattern"].UserStepPattern = object()
    sys.modules["dtwalign.window"].SakoechibaWindow = object()


def test_cut_at_interpolates_the_end_and_drops_nan_rows() -> None:
    curve = [[0.0, 0.0], [1.0, np.nan], [2.0, 4.0], [3.0, 6.0]]
    assert arcgen_ellipse.cut_at(curve, 2.5).tolist() == [[0.0, 0.0], [2.0, 4.0], [2.5, 5.0]]
    assert arcgen_ellipse.cut_at(curve, 2.0).tolist() == [[0.0, 0.0], [2.0, 4.0]]
    assert arcgen_ellipse.cut_at(curve, None).shape == (3, 2)
    assert arcgen_ellipse.cut_at(curve, 9.0).shape == (3, 2)
    with pytest.raises(ValueError, match="time/value"):
        arcgen_ellipse.cut_at([1.0, 2.0], 1.0)


def test_the_score_file_is_found_from_the_case_or_its_metadata(case) -> None:
    root, _arcgen = case
    file = root / "data" / "metadata" / "score_calculation.py"
    for where in (root, root / "data" / "metadata", file):
        assert arcgen_ellipse.score_file(where) == file.resolve()
    with pytest.raises(FileNotFoundError):
        arcgen_ellipse.score_file(root / "nowhere")


def test_the_case_code_is_called_on_the_cut_curves(case, monkeypatch) -> None:
    _with_dtwalign(monkeypatch)
    root, arcgen = case
    tests = [(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0]))]
    cae = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 100.0]])
    r = ObjectiveRatings.rate(tests, cae, method="arcgen_ellipse", arcgen=arcgen,
                              score_code=root, t_max=1.5)
    # cut at 1.5: values 1, 3 and the interpolated 51.5
    assert r.value == pytest.approx((1.0 + 3.0 + 51.5) / 3)
    assert r["ellipse_dtw"].value == pytest.approx(2 * r.value)
    assert r["ellipse_dtw"].weight == 0.0 and r.complete
    assert r.interval == (0.0, 1.5) and r.n_samples == 7
    # the tests are cut too: x 0..1.5, y 0..1
    assert r["ellipse"].detail["mean_bounding_box"] == [1.5, 1.0]


def test_without_dtwalign_the_plain_score_is_given_and_the_rest_noted(case, monkeypatch) -> None:
    for name in ("dtwalign", "dtwalign.step_pattern", "dtwalign.window"):
        monkeypatch.setitem(sys.modules, name, None)          # import fails
    root, arcgen = case
    r = arcgen_ellipse.arc_length_ellipse([np.array([[0.0, 0.0], [1.0, 1.0]])],
                                          np.array([[0.0, 2.0], [1.0, 4.0]]),
                                          arcgen=arcgen, score_code=root)
    assert r.value == pytest.approx(3.0)
    assert arcgen_ellipse.NO_DTW in r.notes and not r.complete
    with pytest.raises(KeyError):
        r["ellipse_dtw"]
    # the placeholders did not stay behind
    assert sys.modules["dtwalign"] is None


def test_no_test_curves_is_an_error(case, monkeypatch) -> None:
    _with_dtwalign(monkeypatch)
    root, arcgen = case
    with pytest.raises(ValueError, match="no test curves"):
        arcgen_ellipse.arc_length_ellipse([], np.zeros((2, 2)), arcgen=arcgen, score_code=root)


# -- the reference values of the Bouquet 1994 case ------------------------------ #

#: setup: (cut time in ms, number of test curves)
_SETUPS = {"Sternum_LS": (57, 4), "Sternum_HS": (57, 4), "Pelvis_LS": (36, 7), "Pelvis_HS": (36, 6)}


def _bouquet(setup: str):
    """The tests and the shipped THUMS v4.1 result of one setup, as the
    notebook prepares them: ms and kN, the simulation shifted to the sample
    before the CFC180 force first reaches 0.01 kN."""
    t_cut, n_tests = _SETUPS[setup]
    region, speed = setup.split("_")
    result = BOUQUET / "data" / "processed" / "sim_results" / setup
    table = pd.read_csv(result / "Dynasaur_diagram_output_THUMS_v4.1_50M.csv",
                        delimiter=";", na_values="-", header=[0, 1, 2, 3]).sort_index(axis=1)
    force = table["CONTACT"]["Contactforce_HBM_to_hub_CFC180"]
    t = force["time"].dropna().to_numpy()[:, 0] * 1e3          # s -> ms
    f = force["force"].dropna().to_numpy()[:, 0] * 1e-3        # N -> kN
    onset = np.argmax(t >= t[np.argmax(f >= 0.01)]) - 1
    cae = np.column_stack((t[onset:] - t[onset], f[onset:] - f[onset]))
    experiment = BOUQUET / "data" / "experiment"
    raw = pd.read_csv(experiment / f"Test_data_{region}_{speed}_Force_Curves.csv", header=None)
    tests = [np.column_stack((raw[2 * i] * 1000, raw[2 * i + 1] * 0.01)) for i in range(n_tests)]
    settings = json.loads((result / "settings_THUMS_v4.1_50M.txt").read_text())
    arcgen = BOUQUET / "data" / "experiment" / f"ARCGen_Data_{setup}.csv"
    return tests, cae, arcgen, t_cut, settings


@pytest.mark.skipif(not BOUQUET.is_dir(), reason="the Bouquet 1994 case is not under Loadcases/")
@pytest.mark.parametrize("setup", sorted(_SETUPS))
def test_the_bouquet_reference_scores(setup) -> None:
    pytest.importorskip("dtwalign")
    tests, cae, arcgen, t_cut, settings = _bouquet(setup)
    r = ObjectiveRatings.rate(tests, cae, method="arcgen_ellipse", arcgen=arcgen,
                              score_code=BOUQUET, t_max=t_cut)
    assert r.complete, r.notes
    assert round(r.value, 2) == settings["score_ES"]
    assert round(r["ellipse_dtw"].value, 2) == settings["score_DALW"]
