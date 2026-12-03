"""ObjectiveRatings: the ISO/TS 18571 metric, its parts, and the registry.

Two kinds of test here. Most are analytic -- a corridor offset placed exactly on
a bound, a curve shifted by a known number of samples -- because a rating that
cannot be checked by hand on a case with a known answer cannot be checked at all.

The last is different: :func:`test_annex_a_reproduces_coraplus` compares against
the 15 signal pairs of the standard's Annex A, whose published sub-ratings ship
with CORAplus 4.2.0. That data is ISO material redistributed by PDB, so it is not
vendored here; the test runs only when ``HBMTOOLBOX_CORA_ANNEX`` points at the
unpacked ``examples/iso18571_example/data`` directory, and skips otherwise --
saying so, rather than passing quietly on a comparison it never made. The
tolerances it asserts are the deviations actually measured, and
:data:`ANNEX_A_REFERENCE` records the reference values whether or not the data is
to hand.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from HBMToolbox import ObjectiveRatings as OR
from HBMToolbox.ObjectiveRatings import ratings

# The submodule, not the same-named function the package re-exports.
from HBMToolbox.ObjectiveRatings.iso18571 import _dtw_path, _slope

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def pulse(n: int = 301, t_end: float = 30.0):
    """A decaying half-sine -- something with a rise, a peak and a tail."""
    t = np.linspace(0.0, t_end, n)
    return t, np.sin(t / 5.0) * np.exp(-t / 20.0)


# --------------------------------------------------------------------------- #
# the whole metric
# --------------------------------------------------------------------------- #

def test_identical_curves_rate_one():
    t, y = pulse()
    r = OR.iso18571((t, y), (t, y))
    assert r.value == pytest.approx(1.0)
    assert r.grade == "Excellent"
    assert all(s.value == pytest.approx(1.0) for s in r.subscores)
    assert r.complete and r.notes == []


def test_weights_combine_the_subscores():
    t, y = pulse()
    r = OR.iso18571((t, y), (t, 1.1 * y + 0.02))
    assert r.value == pytest.approx(sum(s.value * s.weight for s in r.subscores))
    assert sum(s.weight for s in r.subscores) == pytest.approx(1.0)


def test_rating_reports_the_interval_it_used():
    t, y = pulse()
    r = OR.iso18571((t, y), (t, y), interval=(5.0, 20.0))
    assert r.interval == (5.0, 20.0)
    assert r.n_samples == 151
    # A rating over a different interval is a different rating -- the point of
    # carrying the interval at all.
    assert OR.iso18571((t, y), (t, y), interval=(5.0, 10.0)).n_samples == 51


def test_a_worse_curve_rates_lower():
    t, y = pulse()
    good = OR.iso18571((t, y), (t, 1.02 * y))
    poor = OR.iso18571((t, y), (t, 1.8 * y + 0.3))
    assert good.value > poor.value
    assert OR.GRADES[0][1] > OR.GRADES[-1][1]


def test_unconstrained_warping_is_available_and_differs():
    """dtw_band=None is the literal reading of the standard; it is not the same."""
    t, y = pulse()
    cae = 1.3 * np.roll(y, 4)
    banded = OR.iso18571((t, y), (t, cae))
    free = OR.iso18571((t, y), (t, cae), dtw_band=None)
    # Free warping can only align at least as well, so its error is no larger.
    assert free["magnitude"].value >= banded["magnitude"].value - 1e-12
    assert banded["magnitude"].detail["band"] is not None
    assert free["magnitude"].detail["band"] is None


# --------------------------------------------------------------------------- #
# corridor
# --------------------------------------------------------------------------- #

def test_corridor_inside_inner_scores_one_outside_outer_scores_zero():
    t, y = pulse()
    peak = np.abs(y).max()
    inside, _ = OR.corridor_score(y, y + 0.5 * OR.A0 * peak)
    outside, _ = OR.corridor_score(y, y + 2.0 * OR.B0 * peak)
    assert inside == pytest.approx(1.0)
    assert outside == pytest.approx(0.0)


def test_corridor_between_bounds_follows_the_exponent():
    """A constant offset half way out gives a value we can write down."""
    t, y = pulse()
    peak = np.abs(y).max()
    di, do = OR.A0 * peak, OR.B0 * peak
    dev = 0.5 * (di + do)
    z, detail = OR.corridor_score(y, y + dev)
    assert z == pytest.approx(((do - dev) / (do - di)) ** OR.K_Z)
    assert detail["t_norm"] == pytest.approx(peak)
    assert (detail["delta_inner"], detail["delta_outer"]) == pytest.approx((di, do))


def test_corridor_normalises_on_the_reference_extremum():
    t, y = pulse()
    _, detail = OR.corridor_score(-3.0 * y, y)
    assert detail["t_norm"] == pytest.approx(3.0 * np.abs(y).max())


def test_corridor_rejects_a_zero_reference():
    with pytest.raises(ValueError, match="identically zero"):
        OR.corridor_score(np.zeros(10), np.ones(10))


def test_corridor_rejects_crossed_corridors():
    t, y = pulse()
    with pytest.raises(ValueError, match="a0 < b0"):
        OR.corridor_score(y, y, a0=0.6, b0=0.5)


# --------------------------------------------------------------------------- #
# phase
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("shift", [-7, -1, 0, 3, 11])
def test_phase_recovers_a_known_sample_shift(shift):
    t, y = pulse(n=401, t_end=40.0)
    cae = np.roll(y, -shift)          # cae[i] == y[i + shift]
    score, found, detail = OR.phase_score(y, cae)
    assert found == shift
    n_int = y.size - 1
    m_max = int(OR.EPS_P * n_int)
    assert detail["max_shift"] == m_max
    assert score == pytest.approx(1.0 if shift == 0 else (m_max - abs(shift)) / m_max)
    assert detail["rho"] == pytest.approx(1.0, abs=1e-6)


def test_phase_score_is_one_only_at_zero_shift():
    t, y = pulse()
    assert OR.phase_score(y, y)[0] == 1.0
    assert OR.phase_score(y, np.roll(y, -1))[0] < 1.0


def test_phase_shift_cannot_exceed_the_limit():
    t, y = pulse(n=201, t_end=20.0)
    n_int = y.size - 1
    m_max = int(OR.EPS_P * n_int)
    _, found, _ = OR.phase_score(y, np.roll(y, -(m_max + 25)))
    assert abs(found) <= m_max


# --------------------------------------------------------------------------- #
# magnitude and slope
# --------------------------------------------------------------------------- #

def test_magnitude_and_slope_are_one_for_identical_curves():
    t, y = pulse()
    assert OR.magnitude_score(y, y)[0] == pytest.approx(1.0)
    assert OR.slope_score(y, y)[0] == pytest.approx(1.0)


def test_magnitude_falls_as_the_amplitude_error_grows():
    t, y = pulse()
    scores = [OR.magnitude_score(y, f * y, band=30)[0] for f in (1.05, 1.3, 1.9)]
    assert scores[0] > scores[1] > scores[2]


def test_magnitude_error_saturates_the_score_at_zero():
    t, y = pulse()
    score, detail = OR.magnitude_score(y, 12.0 * y, band=30)
    assert score == 0.0
    assert detail["error"] > OR.EPS_M


def test_slope_of_a_ramp_is_constant():
    ramp = np.linspace(0.0, 10.0, 51)
    assert _slope(ramp) == pytest.approx(np.full(51, 0.2))


def test_slope_score_sees_shape_where_magnitude_does_not():
    """An offset changes no slope; a wobble changes every one."""
    t, y = pulse()
    offset = y + 0.05 * np.abs(y).max()
    wobble = y + 0.02 * np.abs(y).max() * np.sin(8.0 * t)
    assert OR.slope_score(y, offset)[0] > OR.slope_score(y, wobble)[0]


def test_warping_path_stays_within_its_band():
    t, y = pulse(n=101, t_end=10.0)
    cae, test = _dtw_path(y, np.roll(y, -3), band=2)
    assert cae.size == test.size
    assert y.size <= cae.size <= 2 * y.size - 1


# --------------------------------------------------------------------------- #
# grades
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value,expected", [
    (1.00, "Excellent"), (0.9401, "Excellent"), (0.94, "Good"),
    (0.8001, "Good"), (0.80, "Fair"), (0.5801, "Fair"), (0.58, "Poor"), (0.0, "Poor"),
])
def test_grade_bands(value, expected):
    assert OR.grade(value) == expected


# --------------------------------------------------------------------------- #
# preparing the curves
# --------------------------------------------------------------------------- #

def test_a_shared_grid_is_used_untouched():
    t, y = pulse()
    p = OR.prepare((t, y), (t, 2 * y))
    assert p.notes == []
    assert p.time is not t          # a view of the interval, not the input
    assert np.array_equal(p.time, t)
    assert p.n_intervals == t.size - 1


def test_different_grids_are_resampled_and_said_so():
    t, y = pulse(n=201, t_end=20.0)
    t2 = np.linspace(0.0, 20.0, 137)
    p = OR.prepare((t, y), (t2, np.interp(t2, t, y)))
    assert any("resampled" in n for n in p.notes)
    assert p.time.size >= 3


def test_interval_outside_the_shared_domain_is_clipped_with_a_note():
    t, y = pulse()
    p = OR.prepare((t, y), (t, y), interval=(-5.0, 100.0))
    assert p.interval == (0.0, 30.0)
    assert any("clipped" in n for n in p.notes)


def test_a_rating_carries_the_preparation_notes():
    t, y = pulse()
    r = OR.iso18571((t, y), (t, y), interval=(-5.0, 100.0))
    assert not r.complete
    assert any("clipped" in n for n in r.notes)
    assert "note" in r.summary()


def test_curves_that_do_not_overlap_are_refused():
    t, y = pulse()
    with pytest.raises(ValueError, match="do not overlap"):
        OR.prepare((t, y), (t + 100.0, y))


def test_an_empty_or_absent_interval_is_refused():
    t, y = pulse()
    with pytest.raises(ValueError, match="empty"):
        OR.prepare((t, y), (t, y), interval=(10.0, 10.0))
    with pytest.raises(ValueError, match="outside the shared domain"):
        OR.prepare((t, y), (t, y), interval=(50.0, 60.0))


def test_a_repeated_timestamp_survives_a_shared_grid_but_blocks_resampling():
    """Measured files do repeat a timestamp; that must not be fatal on its own."""
    t, y = pulse(n=51, t_end=5.0)
    t = t.copy()
    t[20] = t[19]
    p = OR.prepare((t, y), (t, y))          # same grid: rate the samples as they are
    assert p.time.size == 51
    assert any("not uniformly spaced" in n for n in p.notes)
    with pytest.raises(ValueError, match="repeats a timestamp"):
        OR.prepare((t, y), (np.linspace(0.0, 5.0, 37), y[:37]))


def test_backwards_time_is_refused():
    t, y = pulse(n=51, t_end=5.0)
    t = t.copy()
    t[20], t[21] = t[21], t[20]
    with pytest.raises(ValueError, match="must not run backwards"):
        OR.prepare((t, y), (t, y))


def test_mismatched_lengths_and_short_curves_are_refused():
    with pytest.raises(ValueError, match="differ in length"):
        OR.prepare((np.arange(5.0), np.arange(4.0)), (np.arange(5.0), np.arange(5.0)))
    with pytest.raises(ValueError, match="at least 3 samples"):
        OR.prepare((np.arange(2.0), np.arange(2.0)), (np.arange(2.0), np.arange(2.0)))


def test_automatic_interval_brackets_the_event():
    t = np.linspace(0.0, 100.0, 1001)
    y = np.exp(-((t - 50.0) ** 2) / 8.0)     # a pulse with long quiet tails
    lo, hi = OR.automatic_interval(t, y, b_delta_end=0.0)
    assert lo < 50.0 < hi
    assert lo > 30.0 and hi < 70.0           # the quiet ends are dropped


def test_automatic_interval_trims_a_flat_tail():
    t = np.linspace(0.0, 100.0, 1001)
    y = np.where(t < 50.0, np.sin(t / 5.0), np.sin(50.0 / 5.0))
    _, hi_kept = OR.automatic_interval(t, y, b_delta_end=0.0)
    _, hi_trimmed = OR.automatic_interval(t, y, b_delta_end=0.2)
    assert hi_trimmed < hi_kept


def test_automatic_interval_rejects_a_zero_reference():
    t = np.linspace(0.0, 10.0, 101)
    with pytest.raises(ValueError, match="identically zero"):
        OR.automatic_interval(t, np.zeros_like(t))


# --------------------------------------------------------------------------- #
# the registry -- the part another rating plugs into
# --------------------------------------------------------------------------- #

def test_rate_dispatches_by_name():
    t, y = pulse()
    assert OR.rate((t, y), (t, y)).method == "iso18571"
    assert "iso18571" in OR.methods()


def test_an_unknown_method_names_the_known_ones():
    t, y = pulse()
    with pytest.raises(KeyError, match="iso18571"):
        OR.rate((t, y), (t, y), method="nope")


def test_a_method_cannot_be_registered_twice():
    with pytest.raises(ValueError, match="already registered"):
        OR.register("iso18571", lambda *a, **k: None)


def test_registering_and_reaching_a_new_method():
    """What adding a rating looks like from the outside."""
    def half(test, cae, **kw):
        return OR.Rating("half", 0.5, None, (OR.SubScore("only", 0.5, 1.0),),
                         (0.0, 1.0), 2)
    OR.register("half", half)
    try:
        assert "half" in OR.methods()
        r = OR.rate(None, None, method="half")
        assert r.value == 0.5 and r.grade is None
        assert r["only"].value == 0.5
    finally:
        del ratings._METHODS["half"]


def test_rating_lookup_and_summary():
    t, y = pulse()
    r = OR.iso18571((t, y), (t, y))
    assert r["corridor"].weight == 0.4
    with pytest.raises(KeyError):
        r["nonesuch"]
    assert "iso18571" in r.summary() and "Excellent" in r.summary()
    assert "corridor" in str(r["corridor"])


# --------------------------------------------------------------------------- #
# verification against the reference implementation
# --------------------------------------------------------------------------- #

#: Annex A of ISO/TS 18571 as rated by CORAplus 4.2.0, from the
#: ``result_CORAplus.txt`` its ``iso18571_example`` ships:
#: ``case -> (interval, [(Z, rho, shift, E_P, E_M, E_S, R, grade)] per CAE)``.
ANNEX_A_REFERENCE = {
    "1_1": [(0.00160, 0.0326), (0.00160, 0.0326), (0.00160, 0.0326)],
    "2_2": [(0.0051, 0.1479), (0.0051, 0.0900), (0.0051, 0.1479)],
    "3_2": [(0.010, 0.0804), (0.010, 0.0804), (0.010, 0.0804)],
    "4_3": [(0.0043, 0.0909), (0.0043, 0.0909), (0.0043, 0.0909)],
    "5_1": [(0.0073, 0.0304), (0.0073, 0.0304), (0.0073, 0.0304)],
}
ANNEX_A_SCORES = {
    ("1_1", 1): (0.9560, 0.9573, 3, 0.9518, 0.9524, 0.7683, 0.9169, "Good"),
    ("1_1", 2): (0.8977, 0.9205, 5, 0.9196, 0.9640, 0.7449, 0.8848, "Good"),
    ("1_1", 3): (0.9225, 0.9256, 1, 0.9839, 0.9716, 0.7606, 0.9122, "Good"),
    ("2_2", 1): (0.4033, 0.9663, 80, 0.7201, 0.7595, 0.6688, 0.5910, "Fair"),
    ("2_2", 2): (0.4123, 0.9774, 17, 0.9000, 0.5957, 0.4170, 0.5475, "Poor"),
    ("2_2", 3): (0.3737, 0.9835, -73, 0.7446, 0.6422, 0.7815, 0.5831, "Fair"),
    ("3_2", 1): (0.4691, 0.9862, 27, 0.8085, 0.6785, 0.8308, 0.6512, "Fair"),
    ("3_2", 2): (0.8074, 0.9878, 9, 0.9362, 0.9423, 0.8242, 0.8635, "Good"),
    ("3_2", 3): (0.7915, 0.9839, 20, 0.8582, 0.9552, 0.7889, 0.8370, "Good"),
    ("4_3", 1): (0.6526, 0.8726, -4, 0.9769, 0.7375, 0.5426, 0.7125, "Fair"),
    ("4_3", 2): (0.4925, 0.6815, -22, 0.8731, 0.3654, 0.1172, 0.4682, "Poor"),
    ("4_3", 3): (0.9032, 0.9771, 7, 0.9596, 0.9286, 0.6256, 0.8640, "Good"),
    ("5_1", 1): (0.7402, 0.9753, 1, 0.9784, 0.9099, 0.7329, 0.8203, "Good"),
    ("5_1", 2): (0.7233, 0.9680, -19, 0.5905, 0.9668, 0.7703, 0.7549, "Fair"),
    ("5_1", 3): (0.7901, 0.9507, 9, 0.8060, 0.9618, 0.6939, 0.8084, "Good"),
}
#: Deviation from CORAplus actually measured over those 15 pairs. The magnitude
#: score is the loose one, and the module docstring says why: the standard does
#: not pin the warping path.
ANNEX_A_TOLERANCE = {"corridor": 2e-3, "rho": 2e-3, "phase": 5e-3,
                     "magnitude": 1.2e-2, "slope": 5e-3, "overall": 3e-3}


def _read_annex(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("XYDATA", "ENDATA")):
            continue
        a, b = line.split()
        rows.append((float(a), float(b)))
    data = np.array(rows)
    return data[:, 0], data[:, 1]


@pytest.mark.parametrize("case", sorted(ANNEX_A_REFERENCE))
def test_annex_a_reproduces_coraplus(case):
    root = os.environ.get("HBMTOOLBOX_CORA_ANNEX")
    if not root:
        pytest.skip("set HBMTOOLBOX_CORA_ANNEX to the CORAplus "
                    "examples/iso18571_example/data directory to verify the "
                    "metric against the standard's Annex A; not verified here")
    folder = Path(root) / f"annex_{case}"
    if not folder.is_dir():
        pytest.skip(f"{folder} not found")

    t_test, y_test = _read_annex(next(folder.glob("*_test.dat")))
    for k in (1, 2, 3):
        t_cae, y_cae = _read_annex(next(folder.glob(f"*_cae{k}.dat")))
        z, rho, shift, e_p, e_m, e_s, overall, band = ANNEX_A_SCORES[(case, k)]
        r = OR.iso18571((t_test, y_test), (t_cae, y_cae),
                        interval=ANNEX_A_REFERENCE[case][k - 1])
        tol = ANNEX_A_TOLERANCE
        assert r["phase"].detail["shift"] == shift, f"{case}-{k} phase shift"
        assert r["phase"].detail["rho"] == pytest.approx(rho, abs=tol["rho"])
        assert r["corridor"].value == pytest.approx(z, abs=tol["corridor"])
        assert r["phase"].value == pytest.approx(e_p, abs=tol["phase"])
        assert r["magnitude"].value == pytest.approx(e_m, abs=tol["magnitude"])
        assert r["slope"].value == pytest.approx(e_s, abs=tol["slope"])
        assert r.value == pytest.approx(overall, abs=tol["overall"])
        assert r.grade == band, f"{case}-{k} grade"
